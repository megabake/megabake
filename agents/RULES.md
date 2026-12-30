# MegaBake Architecture & Engineering Rules (`agents/RULES.md`)

**Mandatory rules for all contributors and coding agents working in `/workspace/megabake`.**
Every rule below preserves MegaBake's three-tier compiler architecture (see [docs/architecture.md](../docs/architecture.md)), locks in the structural/soundness/compile-time wins of the recent refactors, and prevents drift back into dead-code sprawl, shadow compilers, or agentic slop.

---

## Core Architecture Mindset (3-Tier Compiler)

Hitting pure Speed-of-Light (SOL) requires deep hardware-specific optimizations; core compilation must stay completely hardware-agnostic. MegaBake therefore enforces a strict three-tier split:

1. **Target-Agnostic Core Frontend & Mid-End** (`src/megabake/` outside `backends/<target>/`, plus contract modules `backends/{__init__,interface,base,registry}.py`): owns FX capture & hoisting (`frontend.py`, `hoist.py`), typed IR (`ir.py`), structural verification (`ir_verify.py`), algebraic canonicalization (`canonicalize.py`), semantic matchers (`ops/*`), exact weighted DAG covering + structural memoization (`planner.py`), dependency DAG (`schedule.py`), multi-space sweep-line memory allocation (`memory.py`), physical barrier-elision verification (`safety.py`), driver, caching, and verification.
2. **Hardware-Specific Optimizing Backend** (`src/megabake/backends/<target>/`): owns **all** hardware-dependent optimizations required to hit pure SOL—device specs & calibration, cost models, autotuners, target-specific execution scheduling (`CudaExecutionPlan`, persistent-CTA turnstiles, norm/argmax folds, horizontal sibling grouping, free-CTA co-scheduling, CTA rotations), SMEM/scratch planning, mechanical codegen, and device runtimes (`CudaRuntimeSession`, direct-ring CUDAGraphs). Deep target-specific optimizations belong here by design—never leaked into core and never smuggled into core behind hollow-core inversions.
3. **Pure Target DSL Kernel Bodies** (`src/megabake/backends/<target>/bodies/`): stores the actual target DSL kernel bodies (`generic.py`, `tile_block.py`, `contraction/`, `attention/`, `sm80/`, `sm90/`, `sm100/`).

---

## 1. Strict Core-vs-Backend Isolation ("The TPU Test") & Internal Backend Layering

Adding a radically different accelerator (e.g., a TPU under `backends/tpu/` with systolic MXUs, persistent 2D-tiled VMEM, and async DMA semaphores) must require **zero changes** outside `backends/<target>/`.

1. **100% of hardware-specific code lives under `backends/<target>/`.**
   - Vendor toolchains (`cuda`, `cutlass`, `triton`, `quack`, `flash_attn`, `jax`, `pallas`), `torch.cuda`, SM/chip strings (`sm80`, `sm90a`, `sm100`, etc.), provider names (`quack_sm90`, `g0_range`, `flash_decode`), hardware YAML specs (`backends/cuda/hardware/devices/*.yaml`), calibration microbenchmarks, cost models, autotuners, target-specific execution schedulers, codegen, and device runtimes are **strictly forbidden** outside `backends/<target>/`.
   - `backends/__init__.py`, `backends/interface.py`, `backends/base.py`, and `backends/registry.py` are **target-agnostic contract modules** subject to the exact same zero-hardware-leak rule.
   - `backends/registry.py` is a pure lazy dynamic registry (`register_backend` / `unregister_backend`); never eagerly import CUDA, `cutlass`, or `quack` when compiling for non-CUDA backends.
2. **Keep a clean downward DAG inside `backends/<target>/`.**
   - Backend infrastructure (`backend.py`, `hardware/`, `planning/`, `codegen/`, `runtime/`) is expected to own deep target-specific optimizations, **without tangled cycles**:
     - `bodies/` is a leaf DSL-body layer. Do **not** introduce new circular imports between `bodies/` and `planning/`/`codegen/`/`runtime/`. Shared low-level device PTX/CuTe intrinsics and codegen helpers belong in a leaf DSL helper module rather than host runtime orchestration, and cost-model inputs should be pure data descriptors rather than bodies importing `planning/costmodel.py`.
     - Arch-specific bodies (`bodies/sm80/`, `bodies/sm90/`, `bodies/sm100/`) integrate through typed adapters and protocols (`Generation`, `TableGemmAdapter`, `FlashDecodeAdapter`, `BodyCodegenHooks`, `BodyPlan`)—never by hard-importing `bodies/sm90/*` from generic planning/codegen/autotune infrastructure or branching on provider string literals.
     - **Never string-parse `body.name` / `config.name`** with substrings or regexes (`re.search`, `"_paired" in ...`, `.endswith("_epilogue")`) to recover traits; carry traits as typed fields on `BodyConfig` / `BodyPlan`.
   - Every isolation invariant promised in `tests/unit/test_hardware_isolation.py` must be backed by an actual AST test (no docstring-only guarantees).
3. **Program against target-neutral contracts—never GPU concepts or hollow-core inversions.**
   - Core modules and `backends/{interface,base}.py` use target-neutral primary field names (`worker_count`, `threads_per_worker`, `worker_tile_shape`, `group_shape`, `accelerator_op_family`, `participant_roles`, `private_state_per_thread`, `dynamic_scratch_bytes`, `max_active_workers_per_unit`, `recurring_device_operations`)—never GPU names (`grid_size`, `threads_per_block`, `cta_shape`, `mma_family`, `warp_roles`, `registers_per_thread`, `dynamic_shared_memory_bytes`, `active_blocks_per_sm`, `cudagraphs`).
   - Core owns only genuinely target-agnostic scheduling and safety primitives (`BarrierInterval`, `PhysicalWorkspaceAnalyzer`, `verify_barrier_elisions`); target backends own their typed execution schedulers and submit a `BarrierElisionSpec` to core for verification. Never smuggle a target scheduler into core via untyped `dict[str, Any]` bags or secret target keys.
4. **Preserve multi-space memory semantics in `memory.py`.**
   - Never assume inter-op intermediates live in flat HBM. Respect `MemoryContract.preferred_output_space` and `TargetDescriptor.persistent_on_chip_spaces()` (e.g., persistent TPU `vmem` with automatic spill to `hbm`).

---

## 2. Zero `os.environ` in Core, Disciplined Backend Knobs & Cache Integrity

1. **Zero `os.environ` / `os.getenv` outside `backends/<target>/config.py`.**
   - Everything outside `backends/<target>/` is forbidden from reading environment variables (enforced by `test_hardware_isolation.py`).
   - Inside `backends/<target>/`, **all** environment reads must go through `backends/<target>/config.py`.
   - User-facing knobs belong as validated explicit options on `make_backend(...)` / `SelectionPolicy` (e.g., `mode`, `autotune`, `capture_graph`, `hoist_params`, `fallback`).
2. **Zero hardcoded hardware or model-specific numbers in core.**
   - Never hardcode CUDA limits (`24_000`), warpgroup sizes (`+ 128`), SM counts (`60`, `132`), or small-batch/tile thresholds (`M <= 16`, `cta_shape <= 64`) in core. Derive decisions from `TargetDescriptor`, `MemorySpace`, calibrated device profiles, and target-owned cost models / autotuning / `rank_body_config`.
3. **Do not accumulate permanent `=0` legacy ablation switches.**
   - Inside `backends/<target>/config.py`, prefer hardware-derived formulas and autotuning over persistent environment toggles that keep dead fallback codepaths alive forever.
   - Any knob that alters body selection, scheduling, or generated kernel code must be registered once in `config.py` with its **exact actual default** and included in `TargetBackend.cache_key_data()`. Non-semantic filesystem paths (`affects_cache=False`) must **not** bust `PlanCache`.
4. **Keep autotune disk-cache digests complete.**
   - Any new or split codegen, body, or tuning source file under `backends/<target>/` that affects generated code or SMEM layout must be covered by `implementation_digest()` so stale autotune cache entries never survive refactors.

---

## 3. Single Canonical Path, YAGNI & Anti-Slop Guardrails

1. **No shadow compilers.**
   - Every schedule transformation happens in typed execution IR (`CudaExecutionPlan`) and passes `safety.verify_barrier_elisions` and `verify_cuda_schedule` **before** emission. `codegen/emitter.py` must remain a mechanical syntax printer with zero schedule mutations.
2. **Single source of truth for body geometry (`BodyPlan`).**
   - Never add shadow `predict_*` or `estimate_smem*` functions that duplicate emitter tiling/staging logic. Every `BodyProvider.plan_body(...) -> BodyPlan` drives scheduling, costing, SMEM planning, and emission identically.
3. **No parallel superseded engines or copy-pasted emitters.**
   - When a new kernel body, matcher, or tuning layer supersedes an older one, parameterize the existing implementation or delete the superseded path in the same change. Never copy-paste 200+ line emitters for slight variants.
4. **Structured codegen — zero string/AST surgery or hidden global state.**
   - Zero `ast.parse` source rewrites, zero `__PLACEHOLDER__` string tokens, zero `# MEGABAKE_ROLE_SPLIT` slicing, and zero global `ContextVar` mutation (`_HOISTED_LOADS`).
   - Prefer parameterized `@cute.jit` callables (`cutlass.Constexpr` traits) for fixed-structure kernels. Where dynamic expression/dispatch emission is required, use a structured `CodeWriter` with explicit `load_exprs`.
5. **No dead code, untyped bags, god functions, or giant mutable state structs.**
   - Never leave unused functions, dead fields, single-value dead options, or write-only descriptors.
   - Avoid untyped `dict[str, Any]` tunnels and overloaded integer scratch fields (`aux0`/`aux1`) where a small frozen dataclass belongs.
   - Keep functions focused and self-documenting (aim `< 300 LOC`; avoid 400+ LOC god functions) and context/state structs compact (never 50+ field context objects).
   - Keep `tools/` (`dump_megakernels.py`, `diff_intermediates.py`, `phase_profile.py`, `plan_report.py`, `calibrate.py`) working whenever core plan/storage dataclasses change.
   - Organize unit tests strictly by compiler domain (`tests/unit/test_<domain>.py`); never create session- or milestone-named test dumps (`test_bucket_*`, `test_wave*`, `test_fixes*`).

---

## 4. Compile-Time Scaling Invariants (No `O(L²)` Regressions)

A 48–64 layer model repeats 1–2 unique block structures dozens of times. Preserve the linear/memoized scaling invariants already won:

1. **Structural memoization & exact weighted DAG cover (`planner.py`).**
   - Keep value-ID-agnostic structural region memoization and `O(|R| + |C|)` connected-component exact weighted DAG covering. Never regress to bounded Cartesian-product search or greedy op-count covering.
2. **No quadratic graph/memory/schedule passes.**
   - Preserve `O(W log W)` sweep-line workspace allocation and non-overlap verification (`memory.py`), indexed `O(R + E)` dependency lookups (`schedule.py`), `O(1)` tensor-arg lookup tables (`codegen/passes.py`), and streaming SHA-256 plan hashing (`cache.py`).
3. **Bound MLIR/CuTe compilation blowup.**
   - Prefer reusable parameterized `@cute.jit` callables (`cutlass.Constexpr`) over emitting unique Python source strings per minor shape variant so compile times stay bounded across large models and shape buckets.

---

## 5. Memory Safety, Numerics & Verification Invariants

1. **Never delete or elide a barrier without core physical workspace verification.**
   - `memory.py` reuses physical byte ranges `[offset_bytes, offset_bytes + size_bytes)` at `lifetime.end_phase`.
   - Any target optimization that replaces or elides a barrier (L0 atomic turnstiles, async DMA semaphores) **must** submit a `BarrierElisionSpec` to core `safety.verify_barrier_elisions(plan, spec)` (`PhysicalWorkspaceAnalyzer`), verifying physical byte-range WAR/RAW/WAW safety across every `MemorySpace`—including `TileBlockProgram.inplace_targets`, `absorbed_scatters`, grouped followers, and aliased residual writes.
2. **Never silently alias returned outputs across calls.**
   - Any fast-path execution wrapper (e.g., direct-ring CUDAGraph replay) must guarantee input/output buffer safety and respect PyTorch's mutation and alias contracts.
3. **Preserve exact numerics and explicit casts.**
   - Explicit source casts in the FX graph are rounding points and must be preserved. Never silently downgrade accumulation or probability dtypes or leave `int8` contraction accumulators unpromoted.
   - Profiling instrumentation (`MEGABAKE_PHASE_TIMER`) must never corrupt phase-table indexing or masquerade as production timings.
4. **Account for `_TeacherForcedCheck`'s blind spot.**
   - `_TeacherForcedCheck` skips `folded_regions` and `aliased_values` (their HBM intermediates are elided or overwritten in place). Never disable the FP32 `decode_check` gate in `benchmarks/backend_compare.py`, and investigate elevated `vs_eager_rel_l2` (e.g., `> 0.10`) with `tools/diff_intermediates.py` even when greedy tokens match.

---

## 6. Frontend, IR, Canonicalization & Semantic Matcher Rules

1. **Unmodified models only.**
   - Never monkeypatch Hugging Face or user model classes. Capture unmodified `nn.Module`s via `torch.compile(..., backend="megabake")`.
2. **Preserve the verified lowering pipeline.**
   - Keep `lowering.py` (`online_softmax=False`) → `ir_verify.py` → `canonicalize.py` → `regions.py`.
   - Keep IR semantics target-independent: express padding/masking explicitly with `Where`, and keep cost-model accounting (`compulsory_bytes`, `saved_bytes`) out of IR nodes.
   - Put target-specific FX graph rewrites (e.g., detaching Triton `BlockMask` tables on CUDA) inside `TargetBackend.prepare_fx_graph()`, never unconditionally in `frontend.py`.
3. **Match on canonicalized IR—stop adding raw ATen checks in `ops/*`.**
   - Do **not** introduce new raw `aten.*`/`prims.*` string matches or FX arg-position peeking inside `ops/*`; match on canonicalized `TensorProgram` forms instead.
   - Reuse **one** canonical view/slice/cast module (`ops/views.py`), **one** canonical `ScalarExpression` bound solver (`ops/bounds.py`), and **one** canonical mutation/storage-root analyzer (`graph.py`: `OpEffects`, `storage_roots`, `op_written_storages`).
   - Every matcher that absorbs in-place mutations must verify DAG convexity and absence of intervening external reads/writes.

---

## 7. Performance Generalization & Runtime Specialization Rules

1. **No single-model sweet spots.**
   - Derive geometry (CTA thread sizing for small `K`, activation staging chunks, GQA packing, split-KV/free-CTA thresholds) dynamically from problem shape + `TargetDescriptor` / `DeviceTree` capacity so performance generalizes across model scales (135M, 1B, 4B, 8B, 14B, 27B, 30B, 70B) and model families.
   - Never hardcode an autotuner threshold that disagrees with the body's `BodyPlan` eligibility check.
2. **Do not silently lock runtime tensor values into static-shape plans.**
   - Static-shape graphs do not guard on runtime tensor values (such as `kv_valid_length`). Prefer device-side runtime regime dispatch (or explicit guards) over unguarded host `.item()` specialization that causes cliffs or forfeits fast paths across decode trajectories.
3. **Measure cold-L2 and full-model end-to-end.**
   - Benchmark full models with `benchmarks/backend_compare.py` (including multi-step FP32 `decode_check`), not just L2-hot microbenchmarks.
   - Any performance claim must state: model, batch size, context length, dtype, GPU/accelerator, `kernel_time_us`, `pipelined_call_us`, `% SOL`, and `decode_check.passed == true`.

---

## 8. Mandatory Verification Checklist Before Finishing Any Change

1. **Hardware Isolation & Strict Zero-CUDA TPU Gate (Every change):**
   ```bash
   OMP_NUM_THREADS=1 .venv/bin/pytest tests/unit/test_hardware_isolation.py tests/unit/test_tpu_backend_isolation.py -q
   ```
2. **Full Unit Test Suite (Every change — 0 failures allowed):**
   ```bash
   OMP_NUM_THREADS=1 .venv/bin/pytest tests/unit -q
   ```
3. **Lint Gate (Every change — 0 errors allowed):**
   ```bash
   RAYON_NUM_THREADS=2 .venv/bin/ruff check src/ tests/ tools/
   ```
4. **Live GPU Verification (Required when touching `backends/cuda/`, `schedule.py`, `memory.py`, `safety.py`, `ops/`, `canonicalize.py`, or `lowering.py`):**
   - Run relevant tests in `tests/gpu/`.
   - Run `benchmarks/backend_compare.py` on `meta-llama/Llama-3.2-1B-Instruct` (`--modes decode --attentions sdpa --batch 1 --contexts 1024 --backends megabake`) and verify **`decode_check.passed == true`** and **zero SOL regression**.
5. **Documentation Sync:**
   - Update [docs/architecture.md](../docs/architecture.md) and [docs/roadmap.md](../docs/roadmap.md) whenever a pipeline stage, `TargetBackend` contract, or module layout changes; never leave stale references to deleted or moved files.
