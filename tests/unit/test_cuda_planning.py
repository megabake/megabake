"""CUDA backend hardware tree, cost model, persistent scheduler, and config tests."""

from __future__ import annotations

import torch
from torch import nn

from megabake import (
    assign_storage,
    canonicalize_graph,
    derive_dependencies,
    form_regions,
    import_fx,
    lower_semantics,
    make_backend,
    make_phase_schedule,
    select_bodies,
)
from megabake.backends import SelectionPolicy, backend_for_architecture
from megabake.backends.cuda.config import env_bool, env_int
from megabake.backends.cuda.hardware.device import (
    load_spec,
    spec_for_architecture,
    spec_names,
    tree_for_target,
)
from megabake.backends.cuda.planning.costmodel import (
    plan_bounds,
    plan_intervals,
)
from megabake.backends.cuda.planning.scheduler import plan_cuda_execution


def test_cuda_device_specs_cover_ampere_hopper_blackwell() -> None:
    names = set(spec_names())
    assert {"a100", "h100", "b200"} <= names

    h100 = load_spec("h100")
    assert h100.family == "hopper"
    assert "sm90a" in h100.architectures

    assert spec_for_architecture("sm80").family == "ampere"
    assert spec_for_architecture("sm90a").family == "hopper"
    assert spec_for_architecture("sm100").family == "blackwell"

    target = backend_for_architecture("sm90a").target_facts_for("sm90a")
    assert tree_for_target(target).family == "hopper"


def test_cuda_config_helpers(monkeypatch) -> None:
    monkeypatch.setenv("MEGABAKE_TEST_FLAG", "1")
    monkeypatch.setenv("MEGABAKE_TEST_INT", "42")
    assert env_bool("MEGABAKE_TEST_FLAG", False) is True
    assert env_int("MEGABAKE_TEST_INT", 0) == 42
    monkeypatch.delenv("MEGABAKE_TEST_FLAG")
    assert env_bool("MEGABAKE_TEST_FLAG", False) is False


def test_cuda_scheduler_and_costmodel_on_mlp() -> None:
    class _GatedMlp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(128, 256, bias=False)
            self.up = nn.Linear(128, 256, bias=False)
            self.down = nn.Linear(256, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))

    torch.manual_seed(2)
    model = _GatedMlp().to(torch.bfloat16).eval()
    x = torch.randn(1, 128, dtype=torch.bfloat16)
    torch._dynamo.reset()
    cap = make_backend(mode="decode", compile_kernel=False, cache=False)
    with torch.no_grad():
        torch.compile(model, backend=cap, fullgraph=True, dynamic=False)(x)
    prepared = cap.megabake_last_prepared
    regions = form_regions(
        canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
    )
    target = backend_for_architecture("sm90a").target_facts_for("sm90a")
    selection = select_bodies(regions, target=target, policy=SelectionPolicy(mode="decode"))
    schedule = make_phase_schedule(selection, derive_dependencies(selection))
    plan = assign_storage(schedule)

    exec_plan = plan_cuda_execution(plan)
    assert len(exec_plan.phases) > 0
    assert exec_plan.launch.worker_count > 0
    assert exec_plan.launch.threads_per_worker > 0

    tree = tree_for_target(target)
    intervals = plan_intervals(exec_plan, tree)
    bounds = plan_bounds([pi.interval for pi in intervals], tree)
    assert len(intervals) > 0
    assert bounds.b0 > 0.0
    assert bounds.b3 >= bounds.b0


def test_cuda_quack_turnstile_gemm_to_gemm_on_batched_mlp() -> None:
    from megabake.backends.cuda.bodies.sm90.gemm import HopperLaunchOptions

    class _TwoLayerLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up = nn.Linear(128, 256, bias=False)
            self.down = nn.Linear(256, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down(self.up(x))

    torch.manual_seed(2)
    model = _TwoLayerLinear().to(torch.bfloat16).eval()
    x = torch.randn(32, 128, dtype=torch.bfloat16)
    torch._dynamo.reset()
    cap = make_backend(mode="decode", compile_kernel=False, cache=False)
    with torch.no_grad():
        torch.compile(model, backend=cap, fullgraph=True, dynamic=False)(x)
    prepared = cap.megabake_last_prepared
    regions = form_regions(
        canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
    )
    target = backend_for_architecture("sm90a").target_facts_for("sm90a")
    opts = HopperLaunchOptions(swap_ab=True, swap_ab_rows=32)
    selection = select_bodies(
        regions, target=target, policy=SelectionPolicy(mode="decode", target_options=opts)
    )
    schedule = make_phase_schedule(selection, derive_dependencies(selection))
    plan = assign_storage(schedule)

    exec_plan = plan_cuda_execution(plan)
    ex = exec_plan.target_execution
    assert ex is not None
    assert ex.has_gemm
    assert ex.sync.count >= 1
    up_pos = next(
        pos for pos, p in enumerate(exec_plan.phases) if p.index in ex.gemm_decisions
    )
    down_idx = next(
        p.index
        for pos, p in enumerate(exec_plan.phases)
        if pos > up_pos and p.index in ex.gemm_decisions
    )
    assert up_pos in ex.sync.cleared_barriers
    assert down_idx in ex.sync.waits


def test_cuda_contraction_geometry_and_guarded_direct_ldg() -> None:
    import ast

    from megabake.backends.cuda.bodies.contraction.emit import emit_warp_row_body
    from megabake.backends.cuda.bodies.contraction.provider import (
        plan_grouped_warp_row_body,
        plan_warp_row_body,
    )

    target = backend_for_architecture("sm90a").target_facts_for("sm90a")

    def _program_for(module: nn.Module, x: torch.Tensor):
        torch._dynamo.reset()
        cap = make_backend(mode="decode", compile_kernel=False, cache=False)
        with torch.no_grad():
            torch.compile(module, backend=cap, fullgraph=True, dynamic=False)(x)
        prepared = cap.megabake_last_prepared
        regions = form_regions(
            canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
        )
        selection = select_bodies(regions, target=target, policy=SelectionPolicy(mode="decode"))
        return [s for s in selection.selections if s.body.provider == "contraction"]

    # 1. direct_ldg row-guarding activates within register budget (<=12 regs/vectors)
    # and stays unguarded on high-pressure 24-vector bodies to avoid stack spills.
    class _SingleLinear(nn.Module):
        def __init__(self, k: int, n: int) -> None:
            super().__init__()
            self.fc = nn.Linear(k, n, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    sel_sm = _program_for(_SingleLinear(576, 576).to(torch.bfloat16).eval(), torch.randn(1, 576, dtype=torch.bfloat16))[0]
    p_sm = plan_warp_row_body(sel_sm.program, sel_sm.body, workers=123, wait_block=8, target=target)
    assert p_sm.mode == "balanced_1wave" and p_sm.direct_ldg and p_sm.rows_per_warp == 1
    gen_sm = emit_warp_row_body(sel_sm.program, sel_sm.body, workers=123, wait_block=8, target=target)
    ast.parse(gen_sm.source)
    load_section_sm = gen_sm.source.split("acc0_0 = cutlass.Float32(0.0)")[0]
    assert "if 0 < r_cnt:" in load_section_sm

    sel_o = _program_for(_SingleLinear(2048, 2048).to(torch.bfloat16).eval(), torch.randn(1, 2048, dtype=torch.bfloat16))[0]
    p_o = plan_warp_row_body(sel_o.program, sel_o.body, workers=100, wait_block=8, target=target)
    assert p_o.mode == "balanced_1wave" and p_o.direct_ldg and p_o.rows_per_warp == 3
    gen_o = emit_warp_row_body(sel_o.program, sel_o.body, workers=100, wait_block=8, target=target)
    ast.parse(gen_o.source)
    load_section = gen_o.source.split("acc0_0 = cutlass.Float32(0.0)")[0]
    assert "if 2 < r_cnt:" not in load_section

    # 2. Grouped warp-row enables direct_ldg even when k_tail=True (K=576).
    class _QKV(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = nn.Linear(576, 576, bias=False)
            self.k = nn.Linear(576, 192, bias=False)
            self.v = nn.Linear(576, 192, bias=False)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return self.q(x), self.k(x), self.v(x)

    qkv_sels = _program_for(_QKV().to(torch.bfloat16).eval(), torch.randn(1, 576, dtype=torch.bfloat16))
    p_qkv = plan_grouped_warp_row_body(
        [s.program for s in qkv_sels], qkv_sels[0].body, 132, target=target
    )
    assert p_qkv.k_tail is True
    assert p_qkv.direct_ldg is True

    # 3. Under-subscribed paired contraction distributes across all workers via static_drain.
    class _GateUp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = nn.Linear(576, 1536, bias=False)
            self.up = nn.Linear(576, 1536, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.silu(self.gate(x)) * self.up(x)

    sel_gu = _program_for(_GateUp().to(torch.bfloat16).eval(), torch.randn(1, 576, dtype=torch.bfloat16))[0]
    p_gu = plan_warp_row_body(sel_gu.program, sel_gu.body, workers=132, target=target)
    assert p_gu.mode == "balanced_multipass"
    assert p_gu.n_ctas == 132
    assert p_gu.num_passes == 1
    gen_gu = emit_warp_row_body(sel_gu.program, sel_gu.body, workers=132, target=target)
    ast.parse(gen_gu.source)
    assert "for p_idx in cutlass.range" not in gen_gu.source

    # 4. Analytical Split-K triggers for small-N large-K, not full-grid DownProj.
    sel_sk = _program_for(_SingleLinear(4096, 64).to(torch.bfloat16).eval(), torch.randn(1, 4096, dtype=torch.bfloat16))[0]
    p_sk = plan_warp_row_body(sel_sk.program, sel_sk.body, workers=132, target=target)
    assert p_sk.eff_split_k == 2
    assert p_sk.n_ctas == 66

    sel_down = _program_for(_SingleLinear(8192, 2048).to(torch.bfloat16).eval(), torch.randn(1, 8192, dtype=torch.bfloat16))[0]
    p_down = plan_warp_row_body(sel_down.program, sel_down.body, workers=132, target=target)
    assert p_down.eff_split_k == 1


def test_cuda_table_rebind_workspace_alias_and_ring_output_reconstruct() -> None:
    from types import SimpleNamespace

    import torch.utils._pytree as pytree

    from megabake.backends.cuda.runtime.cudagraphs import _reconstruct_ring_outputs
    from megabake.backends.cuda.runtime.session import CudaRuntimeSession, DirectGraphRingSpec
    from megabake.backends.interface import TensorLayout
    from megabake.graph import StorageRelation

    # 1. _prepare_table_rebind recognizes internal views aliasing workspace_base storage
    # even when root_storage_id is not directly listed in ws_ids.
    ws_base = torch.empty(16, dtype=torch.float32)
    ws_view = ws_base[4:12]
    out_t = torch.empty(4, dtype=torch.float32)
    inp_t = torch.empty(4, dtype=torch.float32)
    layout_4 = TensorLayout(
        dtype="torch.float32", axes=("o0",), strides=(1,), alignment_bytes=4, shape=(4,)
    )
    layout_8 = TensorLayout(
        dtype="torch.float32", axes=("o0",), strides=(1,), alignment_bytes=4, shape=(8,)
    )

    session = object.__new__(CudaRuntimeSession)
    session.plan = SimpleNamespace(
        graph=SimpleNamespace(
            inputs=("inp",),
            outputs=("out",),
            values={
                "inp": SimpleNamespace(storage_relation=StorageRelation(storage_id="inp")),
                "out": SimpleNamespace(storage_relation=StorageRelation(storage_id="out")),
                "ws_alias": SimpleNamespace(storage_relation=StorageRelation(storage_id="ext_root")),
            },
        ),
        storage=SimpleNamespace(
            bindings=(SimpleNamespace(value_id="ws_root", storage_id="ws"),)
        ),
    )
    session.generated = SimpleNamespace(
        launch=SimpleNamespace(
            tensors=(
                SimpleNamespace(value_id="inp", layout=layout_4),
                SimpleNamespace(value_id="ws_alias", layout=layout_8),
                SimpleNamespace(value_id="out", layout=layout_4),
            )
        )
    )
    session.workspace = {"ws": ws_base}
    session.workspace_base = ws_base
    session.input_tensors = {"inp": inp_t}
    session._allocated_outputs = {"out": layout_4}
    session._values = {"inp": inp_t, "ws_alias": ws_view, "out": out_t}
    session._values_stale = False
    session._table_rebind = None
    session._slot_addresses = None

    session._prepare_table_rebind()
    assert session._table_rebind is not None
    assert session._slot_addresses is not None
    assert int(session._slot_addresses[1]) == ws_view.data_ptr()

    # 2. _reconstruct_ring_outputs returns fresh 1-tuple matching output_tree_spec.
    spec = DirectGraphRingSpec(
        ring=torch.empty((1, 2), dtype=torch.int64),
        rows=torch.empty((1, 2), dtype=torch.int64).numpy(),
        ring_size=1,
        input_updates=(None,),
        required_alignments=(1,),
        max_zero_copy_bytes=64,
        output_layouts=(layout_4,),
        output_updates=(((1, 0),),),
        output_graph_map=((2, (4,), (1,), 0, True),),
        output_num_inputs=1,
        output_device=torch.device("cpu"),
        workspace_base=ws_base,
        allocate_output=lambda layout, dev: torch.empty(layout.shape, device=dev),
    )
    tree_spec = pytree.tree_flatten((None,))[1]
    fresh = torch.arange(4, dtype=torch.float32)
    rebuilt = _reconstruct_ring_outputs(spec, [fresh], (inp_t,), tree_spec)
    assert isinstance(rebuilt, tuple) and len(rebuilt) == 1
    assert rebuilt[0].data_ptr() == fresh.data_ptr()


def test_cuda_quack_turnstile_gemm_to_norm_to_gemm_chain() -> None:
    from megabake.backends.cuda.bodies.sm90.gemm import HopperLaunchOptions

    class _LinearNormLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(256))
            self.up = nn.Linear(128, 256, bias=False)
            self.down = nn.Linear(256, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.up(x)
            hf = h.float()
            n = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(h.dtype) * self.w
            return self.down(n)

    torch.manual_seed(2)
    model = _LinearNormLinear().to(torch.bfloat16).eval()
    x = torch.randn(32, 128, dtype=torch.bfloat16)
    torch._dynamo.reset()
    cap = make_backend(mode="decode", compile_kernel=False, cache=False)
    with torch.no_grad():
        torch.compile(model, backend=cap, fullgraph=True, dynamic=False)(x)
    prepared = cap.megabake_last_prepared
    regions = form_regions(
        canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
    )
    target = backend_for_architecture("sm90a").target_facts_for("sm90a")
    opts = HopperLaunchOptions(swap_ab=True, swap_ab_rows=32)
    selection = select_bodies(
        regions, target=target, policy=SelectionPolicy(mode="decode", target_options=opts)
    )
    schedule = make_phase_schedule(selection, derive_dependencies(selection))
    plan = assign_storage(schedule)

    exec_plan = plan_cuda_execution(plan)
    ex = exec_plan.target_execution
    assert ex is not None
    up_pos = next(pos for pos, p in enumerate(exec_plan.phases) if p.index in ex.gemm_decisions)
    norm_pos, norm_p = next(
        (pos, p)
        for pos, p in enumerate(exec_plan.phases)
        if pos > up_pos and p.body.provider == "generic" and ex.phase_units.get(p.index, 0) > 0
    )
    down_p = next(
        p
        for pos, p in enumerate(exec_plan.phases)
        if pos > norm_pos and p.index in ex.gemm_decisions
    )
    assert up_pos in ex.sync.cleared_barriers
    assert norm_pos in ex.sync.cleared_barriers
    assert norm_p.index in ex.sync.waits
    assert norm_p.index in ex.sync.pre_body_wait_phases
    assert down_p.index in ex.sync.waits
    assert down_p.index not in ex.sync.pre_body_wait_phases


def test_cuda_warp_row_dynamic_tail_planning_and_emission() -> None:
    import ast

    import torch.nn.functional as F

    from megabake.backends.cuda.bodies.contraction.emit import emit_warp_row_body
    from megabake.backends.cuda.bodies.contraction.provider import plan_warp_row_body

    class _Linear(nn.Module):
        def __init__(self, k: int, n: int, paired: bool = False) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(n, k))
            self.w2 = nn.Parameter(torch.randn(n, k)) if paired else None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.w2 is not None:
                return F.silu(F.linear(x, self.w1)) * F.linear(x, self.w2)
            return F.linear(x, self.w1)

    target = backend_for_architecture("sm90a").target_facts_for("sm90a")

    def _program_for(k: int, n: int, paired: bool = False):
        m = _Linear(k, n, paired=paired).to(torch.bfloat16).eval()
        x = torch.randn(1, k, dtype=torch.bfloat16)
        torch._dynamo.reset()
        cap = make_backend(mode="decode", compile_kernel=False, cache=False)
        with torch.no_grad():
            torch.compile(m, backend=cap, fullgraph=True, dynamic=False)(x)
        prepared = cap.megabake_last_prepared
        regions = form_regions(
            canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
        )
        sel = select_bodies(
            regions, target=target, policy=SelectionPolicy(mode="decode")
        )
        rsel = next(r for r in sel.selections if r.body.provider == "contraction")
        return rsel.program, rsel.body

    # 1. Exact-multiple deep multi-pass projection (N=49152, K=2048, workers=132 -> 1536 tiles)
    prog, cfg = _program_for(2048, 49152, paired=False)
    plan = plan_warp_row_body(prog, cfg, workers=132, target=target)
    assert plan.mode == "balanced_multipass"
    assert plan.dynamic_tail_bulk_waves == 9
    assert plan.phase_counters == 2
    body = emit_warp_row_body(prog, cfg, workers=132, target=target)
    ast.parse(body.source)
    assert "atomic_add" in body.source
    assert "split_arrive_is_last" in body.source
    assert "split_reset_counter" in body.source
    assert "valid_" not in body.source

    # 2. Non-multiple-of-tile deep multi-pass N retains valid_0 guards
    prog_odd, cfg_odd = _program_for(2048, 49154, paired=False)
    plan_odd = plan_warp_row_body(prog_odd, cfg_odd, workers=132, target=target)
    assert plan_odd.mode == "balanced_multipass"
    assert plan_odd.dynamic_tail_bulk_waves == 9
    assert plan_odd.phase_counters == 2
    body_odd = emit_warp_row_body(prog_odd, cfg_odd, workers=132, target=target)
    ast.parse(body_odd.source)
    assert "valid_0" in body_odd.source

    # 3. Coarse 4-wave Gate/Up and small 1-wave projection keep dynamic tail disabled
    prog_gu, cfg_gu = _program_for(2048, 8192, paired=True)
    plan_gu = plan_warp_row_body(prog_gu, cfg_gu, workers=132, target=target)
    assert plan_gu.dynamic_tail_bulk_waves == 0
    assert plan_gu.phase_counters == 0

    prog_sm, cfg_sm = _program_for(2048, 2048, paired=False)
    plan_sm = plan_warp_row_body(prog_sm, cfg_sm, workers=132, target=target)
    assert plan_sm.dynamic_tail_bulk_waves == 0
    assert plan_sm.phase_counters == 0


def test_cuda_quack_wave_fill_choices_and_turnstile_stride() -> None:
    from megabake.backends.cuda.bodies.sm90.gemm import (
        HopperLaunchOptions,
        QuackShapeChoice,
        legal_quack_choices,
    )

    # 1. residual_add GEMM exposes stream_k and never illegal split_k.
    res_choices = legal_quack_choices(32, 32, 132, residual_add=True, token_rows=32)
    assert any(c.mode == "stream_k" for c in res_choices)
    assert all(c.mode != "split_k" for c in res_choices)

    # 2. Grouped sibling QKV exposes tile_n halving (tile_n=16 -> 96 CTAs on B=32).
    sib_choices = legal_quack_choices(48, 32, 132, is_sibling_group=True, token_rows=32)
    assert QuackShapeChoice("grouped", 1, strided_ctas=False, tile_n=16) in sib_choices

    # 3. Turnstile-cleared standalone under-subscribed GEMM still gets strided placement.
    class _NormGemmNormGemm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.ones(128))
            self.w2 = nn.Parameter(torch.ones(2048))
            self.p1 = nn.Linear(128, 2048, bias=False)
            self.p2 = nn.Linear(2048, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.p1(x)
            hf = h.float()
            n = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(h.dtype) * self.w2
            return self.p2(n)

    torch.manual_seed(3)
    model = _NormGemmNormGemm().to(torch.bfloat16).eval()
    x = torch.randn(32, 128, dtype=torch.bfloat16)
    torch._dynamo.reset()
    cap = make_backend(mode="decode", compile_kernel=False, cache=False)
    with torch.no_grad():
        torch.compile(model, backend=cap, fullgraph=True, dynamic=False)(x)
    prepared = cap.megabake_last_prepared
    regions = form_regions(
        canonicalize_graph(lower_semantics(import_fx(prepared.graph, prepared.context)))
    )
    target = backend_for_architecture("sm90a").target_facts_for("sm90a")
    opts = HopperLaunchOptions(
        swap_ab=True,
        swap_ab_rows=32,
        quack_choices=(
            ((32, 2, False, False, False), QuackShapeChoice("unsplit", 1, strided_ctas=True)),
        ),
    )
    selection = select_bodies(
        regions, target=target, policy=SelectionPolicy(mode="decode", target_options=opts)
    )
    plan = assign_storage(make_phase_schedule(selection, derive_dependencies(selection)))
    exec_plan = plan_cuda_execution(plan)
    ex = exec_plan.target_execution
    assert ex is not None
    p1_phase = next(
        p for p in exec_plan.phases if p.index in ex.gemm_decisions and ex.phase_units[p.index] == 32
    )
    p2_phase = next(
        p for p in exec_plan.phases if p.index in ex.gemm_decisions and ex.phase_units[p.index] == 2
    )
    assert ex.strides.get(p2_phase.index) == exec_plan.launch.worker_count // 2
    assert p1_phase.index in ex.gemm_decisions






