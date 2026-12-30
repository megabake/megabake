# MegaBake North Star

MegaBake compiles unmodified PyTorch inference graphs into a single persistent megakernel—eliminating kernel-launch overhead, intermediate off-chip round-trips, and idle compute units—while keeping the core compiler completely hardware-agnostic.

## Three-Tier Architecture

1. **Target-agnostic core frontend & mid-end** (`src/megabake/` outside `backends/<target>/`, plus `backends/{__init__,interface,base,registry}.py`): owns FX capture, parameter hoisting, lowered and canonicalized IR, semantic region recognition, exact weighted DAG covering, dependency scheduling, multi-space memory allocation, and physical barrier-elision safety verification.
2. **Hardware-specific optimizing backends** (`src/megabake/backends/<target>/`): own all target-dependent optimizations required to reach Speed-of-Light (SOL)—device profiles, calibration, cost models, autotuners, target execution schedulers, scratch planning, code generation, and device runtimes. Adding a new accelerator (such as a TPU under `backends/tpu/`) requires zero changes outside `backends/<target>/`.
3. **Target DSL kernel bodies** (`src/megabake/backends/<target>/bodies/`): hold the actual device-callable kernel bodies composed by the backend (CuTe DSL on CUDA today; Pallas/Mosaic on a future TPU backend).

## Compilation Path

1. TorchDynamo captures the unmodified model invocation via `torch.compile(..., backend="megabake")` as an FX graph with specialization guards.
2. AOT/post-grad FX normalization (`online_softmax=False`) and parameter-only hoisting (`frontend.py`, `hoist.py`) produce a clean static graph.
3. `lowering.py`, `ir_verify.py`, and `canonicalize.py` lower every core ATen op into verified, target-independent `TensorProgram`, `TileBlockProgram`, `SdpaProgram`, `FlexAttentionProgram`, and `AttributeProgram` IR.
4. `regions.py` and `ops/*` fuse semantic regions (`RMSNorm`, `Rope`, `Attention`, `GemmEpilogue`, `TileBlock`, `ScalarChain`) with explicit inputs, outputs, state effects, layouts, and numerical policies.
5. `planner.py`, `schedule.py`, `memory.py`, and `safety.py` select bodies via structural memoization and exact weighted DAG covering, build the dependency DAG, allocate lifetimes across declared `MemorySpace`s, and verify physical barrier-elision safety.
6. The selected `TargetBackend` runs its target execution scheduler, compiles composable device bodies into one persistent kernel where legal, and binds a low-overhead runtime session.

## Composition Rule

A region describes tensor work; it is not itself a kernel launch. A region joins the megakernel only when its target body exposes composable device-side work that satisfies the enclosing plan's data ownership, synchronization, memory-space, and resource contracts. Separately launched kernel wrappers do not become composable merely because they were generated from a DSL.

## Correctness and Performance

The original captured PyTorch graph remains the semantic reference. MegaBake preserves graph guards, outputs, mutation and state updates, aliasing, and explicit rounding/cast semantics through every fusion. Every compiled megakernel must pass complete-step correctness checks (including FP32 `decode_check` when measuring models) and be benchmarked end to end against `torch.compile` / Inductor for the same model, inputs, precision, and hardware. Support and SOL figures are reported only for explicit, measured workloads and targets.
