"""Direct-ring CUDAGraph capture and zero-copy replay (``TargetBackend.wrap_execution``).

Single canonical CUDA graph replay engine for table-launched megakernels:
captures one ``torch.cuda.CUDAGraph`` and patches non-aliased small dynamic
inputs and freshly allocated outputs straight into the 64-slot pinned
host-mapped ring with amortized per-slot CUDA event guards, guaranteeing
non-aliased output safety and PyTorch mutation contracts with clean
non-graphed fallback to ``forward``.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.utils._pytree as pytree

from ....binding import is_capturable_table_launch
from .session import DirectGraphRingSpec

_SINGLE_TUPLE_SPEC = pytree.tree_flatten((None,))[1]
_get_raw_stream = torch._C._cuda_getCurrentRawStream
_is_capturing = torch._C._cuda_isCurrentStreamCapturing


class _GraphToggle:
    """Mutable flag allowing callers to disable CUDAGraph replay at runtime."""

    def __init__(self, enabled: bool = True) -> None:
        self.val = enabled

    def disable(self) -> None:
        self.val = False

    def __bool__(self) -> bool:
        return self.val


@dataclass
class _DirectGraphState:
    ready: bool = False
    failed: bool = False
    warmed: bool = False
    device_index: int = 0
    stream_id: int = 0
    stream_obj: torch.cuda.Stream | None = None
    captured_uploads: int = 0
    static_ptrs: tuple[int, ...] = ()
    state_storage_ptrs: frozenset[int] = frozenset()
    copy_meta: tuple[tuple[torch.Size, torch.dtype], ...] = ()
    copy_strides: tuple[tuple[int, ...], ...] = ()
    copy_bufs: tuple[torch.Tensor, ...] = ()
    copy_buf_ptrs: tuple[int, ...] = ()
    copy_specs: tuple[
        tuple[
            int,
            torch.Size,
            torch.dtype,
            tuple[int, ...],
            tuple[tuple[int, int], ...] | None,
            int,
            torch.Tensor,
            int,
        ],
        ...,
    ] = ()
    ring_spec: DirectGraphRingSpec | None = None
    ring_mv: memoryview | None = None
    ring_stride: int = 0
    output_alloc_specs: tuple[
        tuple[tuple[int, ...], tuple[int, ...], torch.dtype, tuple[tuple[int, int], ...]], ...
    ] | None = None
    single_out_view: tuple[tuple[int, ...], tuple[int, ...], int, bool] | None = None
    graph: torch.cuda.CUDAGraph | None = None
    outputs: Any = None


def _clone_non_state_outputs(outputs: Any, state_storage_ptrs: frozenset[int]) -> Any:
    return pytree.tree_map_only(
        torch.Tensor,
        lambda t: t if t.untyped_storage().data_ptr() in state_storage_ptrs else t.clone(),
        outputs,
    )


def _reconstruct_ring_outputs(
    ring_spec: DirectGraphRingSpec,
    fresh_outs: list[torch.Tensor],
    args: tuple[Any, ...],
    output_tree_spec: Any,
) -> Any:
    out_map = ring_spec.output_graph_map
    assert out_map is not None
    first_out = ring_spec.output_num_inputs + 1
    if len(out_map) == 1 and out_map[0][4] and out_map[0][0] == first_out:
        return pytree.tree_unflatten((fresh_outs[0],), output_tree_spec)
    ws_base = ring_spec.workspace_base
    built = []
    for pos_r, shape, stride, elem_off, is_root in out_map:
        root = (
            fresh_outs[pos_r - first_out]
            if pos_r >= first_out
            else (ws_base if pos_r == first_out - 1 else args[pos_r])
        )
        built.append(
            root if is_root else root.as_strided(shape, stride, root.storage_offset() + elem_off)
        )
    return pytree.tree_unflatten(tuple(built), output_tree_spec)


def wrap_direct_cudagraph(
    forward: Callable[..., Any],
    inner_compiled: Callable[..., Any],
    dynamo_graph: Any,
    original_context: Any,
    original_inputs: Sequence[Any],
    compiled_kernel: Any,
) -> Callable[..., Any]:
    """Wrap a table-launched megakernel callable in direct-ring CUDAGraph replay."""
    if not is_capturable_table_launch(compiled_kernel):
        return forward
    input_count = len(original_context.input_order)
    placeholders = [node for node in dynamo_graph.graph.nodes if node.op == "placeholder"]
    if len(placeholders) != input_count or len(original_inputs) != input_count:
        return forward

    param_positions = {
        i for i, name in enumerate(original_context.input_order)
        if name in original_context.parameter_names
    }
    state_ids = {b.value_id for b in compiled_kernel.plan.storage.bindings if b.kind == "state"}
    graph_inputs = compiled_kernel.plan.graph.inputs if compiled_kernel.plan.graph is not None else ()
    state_positions = {i for i, vid in enumerate(graph_inputs[:input_count]) if vid in state_ids}
    static_set = param_positions | state_positions
    static_idxs = tuple(sorted(static_set))
    copy_idxs = tuple(i for i in range(input_count) if i not in static_set)
    all_idxs = (*static_idxs, *copy_idxs)
    static_getter = operator.itemgetter(*static_idxs) if len(static_idxs) >= 2 else None
    tensor_data_ptr = torch.Tensor.data_ptr
    output_tree_spec = original_context.runtime_output_tree_spec or original_context.output_tree_spec
    enabled = _GraphToggle(True)
    cg = _DirectGraphState()

    def _replay_ring(state: Any, args: tuple[Any, ...], stream: torch.cuda.Stream) -> Any:
        ring_spec = cg.ring_spec
        ring_mv = cg.ring_mv
        assert ring_spec is not None and ring_mv is not None and cg.graph is not None
        call_index, entry = state.next_ring_slot()
        row_base = entry * cg.ring_stride
        max_zc = ring_spec.max_zero_copy_bytes
        keep: list[torch.Tensor] = []
        for idx, _shape, _dtype, stride, upd, req_align, buf, buf_ptr in cg.copy_specs:
            t = args[idx]
            t_ptr = t.data_ptr()
            if upd is not None and t.stride() == stride and t.nbytes <= max_zc and (t_ptr % req_align) == 0:
                for col, off in upd:
                    ring_mv[row_base + col] = t_ptr + off
                keep.append(t)
            else:
                if t_ptr != buf_ptr:
                    buf.copy_(t, non_blocking=True)
                if upd is not None:
                    for col, off in upd:
                        ring_mv[row_base + col] = buf_ptr + off
        fresh_outs: list[torch.Tensor] | None = None
        out_specs = cg.output_alloc_specs
        if out_specs is not None:
            dev = ring_spec.output_device
            fresh_outs = []
            for shape, strides, dtype, upd in out_specs:
                out_t = torch.empty_strided(shape, strides, dtype=dtype, device=dev)
                out_ptr = out_t.data_ptr()
                for col, off in upd:
                    ring_mv[row_base + col] = out_ptr + off
                fresh_outs.append(out_t)
            keep.extend(fresh_outs)
        ring_mv[row_base] = call_index
        cg.graph.replay()
        state.record_ring_event(call_index, entry, stream, keep)
        if fresh_outs is not None:
            single_view = cg.single_out_view
            if single_view is not None:
                shape, stride, elem_off, is_root = single_view
                root = fresh_outs[0]
                return (
                    (root,)
                    if is_root
                    else (root.as_strided(shape, stride, root.storage_offset() + elem_off),)
                )
            return _reconstruct_ring_outputs(ring_spec, fresh_outs, args, output_tree_spec)
        return _clone_non_state_outputs(cg.outputs, cg.state_storage_ptrs)

    def _capture_and_run(state: Any, args: tuple[Any, ...], stream: torch.cuda.Stream) -> Any:
        copy_bufs = tuple(args[i].detach().clone() for i in copy_idxs)
        cap_args = list(args)
        for pos, idx in enumerate(copy_idxs):
            cap_args[idx] = copy_bufs[pos]
        rings_before = state.captured_ring_count
        cap_stream = torch.cuda.Stream()
        cap_stream.wait_stream(stream)
        with torch.cuda.stream(cap_stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                cap_out = forward(*cap_args)
        stream.wait_stream(cap_stream)
        ring_spec = (
            state.direct_graph_ring_spec(copy_idxs, max_direct_input_count=input_count)
            if state.captured_ring_count == rings_before + 1
            else None
        )
        cg.device_index = stream.device_index
        cg.stream_id = stream.cuda_stream
        cg.stream_obj = stream
        cg.captured_uploads = state.address_table_uploads
        cg.static_ptrs = tuple(args[i].data_ptr() for i in static_idxs)
        cg.state_storage_ptrs = frozenset(
            args[i].untyped_storage().data_ptr() for i in static_idxs if isinstance(args[i], torch.Tensor)
        )
        cg.copy_meta = tuple((args[i].shape, args[i].dtype) for i in copy_idxs)
        cg.copy_strides = tuple(buf.stride() for buf in copy_bufs)
        cg.copy_bufs = copy_bufs
        cg.copy_buf_ptrs = tuple(buf.data_ptr() for buf in copy_bufs)
        cg.ring_spec = ring_spec
        if ring_spec is not None:
            cg.ring_mv = memoryview(ring_spec.rows.ravel())
            cg.ring_stride = ring_spec.rows.shape[1]
            cg.copy_specs = tuple(
                (
                    idx,
                    cg.copy_meta[pos][0],
                    cg.copy_meta[pos][1],
                    cg.copy_strides[pos],
                    ring_spec.input_updates[pos],
                    ring_spec.required_alignments[pos],
                    copy_bufs[pos],
                    cg.copy_buf_ptrs[pos],
                )
                for pos, idx in enumerate(copy_idxs)
            )
            if ring_spec.output_updates is not None and ring_spec.output_layouts is not None:
                cg.output_alloc_specs = tuple(
                    (
                        layout.shape,
                        layout.strides,
                        getattr(torch, layout.dtype.removeprefix("torch.")),
                        upd,
                    )
                    for layout, upd in zip(
                        ring_spec.output_layouts, ring_spec.output_updates, strict=True
                    )
                )
                out_map = ring_spec.output_graph_map
                if (
                    output_tree_spec == _SINGLE_TUPLE_SPEC
                    and out_map is not None
                    and len(out_map) == 1
                    and out_map[0][0] == ring_spec.output_num_inputs + 1
                ):
                    cg.single_out_view = (out_map[0][1], out_map[0][2], out_map[0][3], out_map[0][4])
                else:
                    cg.single_out_view = None
            else:
                cg.output_alloc_specs = None
                cg.single_out_view = None
        else:
            cg.ring_mv = None
            cg.ring_stride = 0
            cg.copy_specs = ()
            cg.output_alloc_specs = None
            cg.single_out_view = None
        cg.graph = graph
        cg.outputs = None if (ring_spec is not None and ring_spec.output_updates is not None) else cap_out
        cg.ready = True
        if ring_spec is not None:
            call_index, entry = state.next_ring_slot()
            graph.replay()
            cap_tensors = [x for x in pytree.tree_flatten(cap_out)[0] if isinstance(x, torch.Tensor)]
            state.record_ring_event(call_index, entry, stream, cap_tensors)
        else:
            calls_before = state.begin_external_call()
            graph.replay()
            state.end_external_call(calls_before)
        return _clone_non_state_outputs(cap_out, cg.state_storage_ptrs)

    def wrapped(*args: Any) -> Any:
        if not enabled or len(args) != input_count:
            return forward(*args)
        state = getattr(inner_compiled, "megabake_runtime_state", None)
        if state is None:
            forward.megabake_prepare_runtime(*args)
            state = inner_compiled.megabake_runtime_state
        if cg.ready and not _is_capturing() and _get_raw_stream(cg.device_index) == cg.stream_id:
            s_ptrs = (
                tuple(map(tensor_data_ptr, static_getter(args)))
                if static_getter is not None
                else tuple(args[i].data_ptr() for i in static_idxs)
            )
            if s_ptrs == cg.static_ptrs:
                if cg.ring_spec is not None:
                    inputs_ok = all(
                        isinstance((t := args[idx]), torch.Tensor)
                        and t.is_cuda
                        and t.shape == shape
                        and t.dtype == dtype
                        for idx, shape, dtype, *_ in cg.copy_specs
                    )
                else:
                    inputs_ok = all(
                        isinstance(args[idx], torch.Tensor)
                        and args[idx].is_cuda
                        and (args[idx].shape, args[idx].dtype) == cg.copy_meta[pos]
                        for pos, idx in enumerate(copy_idxs)
                    )
                if inputs_ok:
                    if state.address_table_uploads != cg.captured_uploads:
                        forward.megabake_prepare_runtime(*args)
                        cg.captured_uploads = state.address_table_uploads
                    if cg.ring_spec is not None:
                        assert cg.stream_obj is not None
                        return _replay_ring(state, args, cg.stream_obj)
                    for pos, idx in enumerate(copy_idxs):
                        if args[idx].data_ptr() != cg.copy_buf_ptrs[pos]:
                            cg.copy_bufs[pos].copy_(args[idx], non_blocking=True)
                    calls_before = state.begin_external_call()
                    assert cg.graph is not None
                    cg.graph.replay()
                    state.end_external_call(calls_before)
                    return _clone_non_state_outputs(cg.outputs, cg.state_storage_ptrs)
        stream = torch.cuda.current_stream()
        if (
            not cg.ready
            and not cg.failed
            and not _is_capturing()
            and all(isinstance(args[i], torch.Tensor) and args[i].is_cuda for i in all_idxs)
        ):
            if not cg.warmed:
                cg.warmed = True
                return forward(*args)
            try:
                return _capture_and_run(state, args, stream)
            except Exception:  # noqa: BLE001 - fall back cleanly to non-graphed forward
                cg.failed = True
        return forward(*args)

    wrapped.megabake_cudagraphs = True
    wrapped.megabake_disable_cudagraphs = enabled
    wrapped.megabake_eager_callable = forward
    for attr in (
        "megabake_compiled", "megabake_trace", "megabake_context",
        "megabake_compile_us", "megabake_cache_hit", "megabake_hoisted",
    ):
        if hasattr(forward, attr):
            setattr(wrapped, attr, getattr(forward, attr))
    return wrapped


__all__ = ["wrap_direct_cudagraph"]
