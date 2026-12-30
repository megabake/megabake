# MegaBake Roadmap

**Updated 2026-12-30.** Reflects the current three-tier architecture ([architecture.md](architecture.md), [agents/RULES.md](../agents/RULES.md)) and verified full 132-SM NVIDIA H200 measurements in `artifacts/backend_compare/sol_sweep_*.json`.

---

## Where We Are

MegaBake compiles unmodified Hugging Face / PyTorch decode graphs across **135M → 30B** dense and hybrid linear-attention models into **1 persistent megakernel per token**, with zero CUDA leaks outside `src/megabake/backends/cuda/`.

### Verified H200 Decode Sweep (`B=1` unless noted, BF16, 132 SMs)

Measured with `benchmarks/backend_compare.py` (all MegaBake rows execute `1` kernel per call). Artifacts live under `artifacts/backend_compare/`.

| Model | Config (`B`, `ctx`, attn) | SOL Floor | Inductor Best (Pipe / % SOL / Kernels) | MegaBake (Pipe / Kern / % Pipe SOL / % Kern SOL) | Speedup | `relL2` | Artifact |
| --- | --- | ---: | --- | --- | ---: | ---: | --- |
| SmolLM-135M | `B=1, ctx=1024, sdpa` | `64.7 µs` | `907.8 µs` (`7.1%`, `453` k) | `657.8 µs` / `599.1 µs` (`9.8%` / `10.8%`) | `1.38×` | `0.097` | `sol_sweep_smollm_135m_b1.json` |
| SmolLM-135M | `B=1, ctx=1024, flex_attention` | `64.7 µs` | `1,125.3 µs` (`5.7%`, `462` k) | `758.3 µs` / `622.5 µs` (`8.5%` / `10.4%`) | `1.48×` | `0.105` | `sol_sweep_smollm_135m_b1.json` |
| Llama-3.2-1B-Instruct | `B=1, ctx=1024, sdpa` | `553.8 µs` | `1,115.2 µs` (`49.7%`, `243` k) | `865.4 µs` / `827.4 µs` (`64.0%` / `66.9%`) | `1.29×` | `0.019` | `sol_sweep_llama32_1b_b1.json` |
| Llama-3.2-1B-Instruct | `B=1, ctx=4096, flex_attention` | `576.1 µs` | `1,219.2 µs` (`47.3%`, `220` k) | `919.4 µs` / `884.0 µs` (`62.7%` / `65.2%`) | `1.33×` | `0.015` | `sol_sweep_llama32_1b_b1.json` |
| Llama-3.2-1B-Instruct | `B=1, ctx=4096, sdpa` | `576.1 µs` | `1,423.6 µs` (`40.5%`, `243` k) | `909.5 µs` / `880.9 µs` (`63.3%` / `65.4%`) | `1.57×` | `0.023` | `sol_sweep_llama32_1b_b1.json` |
| Llama-3.2-1B-Instruct | `B=32, ctx=1024, flex_attention` | `784.0 µs` | `1,743.6 µs` (`45.0%`, `284` k) | `1,396.3 µs` / `1,360.4 µs` (`56.1%` / `57.6%`) | `1.25×` | `0.020` | `sol_sweep_llama32_1b_b32.json` |
| Qwen/Qwen3-4B | `B=1, ctx=1024, sdpa` | `1,811.9 µs` | `3,377.2 µs` (`53.7%`, `543` k) | `2,617.2 µs` / `2,570.2 µs` (`69.2%` / `70.5%`) | `1.29×` | `0.007` | `sol_sweep_qwen3_4b_b1.json` |
| Qwen/Qwen3-4B | `B=1, ctx=4096, sdpa` | `1,912.0 µs` | `4,759.3 µs` (`40.2%`, `543` k) | `2,794.1 µs` / `2,741.7 µs` (`68.4%` / `69.7%`) | `1.70×` | `0.015` | `sol_sweep_qwen3_4b_b1.json` |
| Llama-3.1-8B-Instruct | `B=1, ctx=1024, sdpa` | `3,580.1 µs` | `5,049.1 µs` (`70.9%`, `483` k) | `4,063.8 µs` / `4,028.9 µs` (`88.1%` / `88.9%`) | `1.24×` | `0.029` | `sol_sweep_llama31_8b_b1.json` |
| Llama-3.1-8B-Instruct | `B=1, ctx=4096, flex_attention` | `3,669.1 µs` | `4,946.4 µs` (`74.2%`, `428` k) | `4,263.7 µs` / `4,217.7 µs` (`86.1%` / `87.0%`) | `1.16×` | `0.027` | `sol_sweep_llama31_8b_b1.json` |
| Qwen/Qwen3-8B | `B=1, ctx=1024, sdpa` | `3,654.8 µs` | `5,222.2 µs` (`70.0%`, `543` k) | `4,132.0 µs` / `4,065.7 µs` (`88.5%` / `89.9%`) | `1.26×` | `0.055` | `sol_sweep_qwen3_8b_b1.json` |
| Qwen/Qwen3-8B | `B=1, ctx=4096, sdpa` | `3,754.9 µs` | `6,183.3 µs` (`60.7%`, `543` k) | `4,310.7 µs` / `4,251.5 µs` (`87.1%` / `88.3%`) | `1.43×` | `0.038` | `sol_sweep_qwen3_8b_b1.json` |
| Qwen/Qwen3-14B | `B=1, ctx=1024, sdpa` | `6,566.7 µs` | `8,449.1 µs` (`77.7%`, `603` k) | `7,366.7 µs` / `7,301.6 µs` (`89.1%` / `89.9%`) | `1.15×` | `0.051` | `sol_sweep_qwen3_14b_b1.json` |
| Qwen/Qwen3-14B | `B=1, ctx=4096, sdpa` | `6,677.9 µs` | `9,820.2 µs` (`68.0%`, `603` k) | `7,687.3 µs` / `7,628.8 µs` (`86.9%` / `87.5%`) | `1.28×` | `0.042` | `sol_sweep_qwen3_14b_b1.json` |
| Qwen/Qwen3.8-27B | `B=1, ctx=1024, sdpa` | `11,906.4 µs` | `14,851.1 µs` (`80.2%`, `1,028` k) | `14,379.2 µs` / `14,302.8 µs` (`82.8%` / `83.2%`) | `1.03×` | `0.244` | `sol_sweep_qwen38_27b_b1.json` |
| Qwen/Qwen3.8-27B | `B=1, ctx=4096, sdpa` | `11,950.9 µs` | `16,047.4 µs` (`74.5%`, `1,028` k) | `14,839.8 µs` / `14,768.9 µs` (`80.5%` / `80.9%`) | `1.08×` | `0.260` | `sol_sweep_qwen38_27b_b1.json` |
| huggyllama/llama-30b | `B=1, ctx=1024, sdpa` | `14,744.1 µs` | `16,910.6 µs` (`87.2%`, `663` k) | `17,240.3 µs` / `17,151.2 µs` (`85.5%` / `86.0%`) | `0.98×` | `0.072` | `sol_sweep_llama_30b_b1.json` |
| huggyllama/llama-30b | `B=1, ctx=1920, flex_attention` | `15,060.5 µs` | `17,969.9 µs` (`83.8%`, `672` k) | `17,499.8 µs` / `17,429.7 µs` (`86.1%` / `86.4%`) | `1.03×` | `0.071` | `sol_sweep_llama_30b_b1.json` |

---

## Already Built & Verified

| Area | Status | Key Modules |
| --- | --- | --- |
| **3-tier core / backend / bodies isolation** | Done; enforced by `tests/unit/test_hardware_isolation.py` and end-to-end mock TPU test `tests/unit/test_tpu_backend_isolation.py`. | `backends/{interface,base,registry}.py`, `backends/cuda/` |
| **Verified IR lowering & canonicalization** | Done; `online_softmax=False`, explicit casts, `Where`-guarded padding/masking, algebraic canonicalization & DCE. | `lowering.py`, `ir_verify.py`, `canonicalize.py` |
| **Semantic fusion & exact DAG covering** | Done; `RMSNorm`, `Rope`, `Attention` (SDPA/Flex/eager + absorbed KV scatters + prologues), `GemmEpilogue` (paired `gate+up`, residual add), `TileBlock` (hybrid linear-attention/SSM), structural memoization, `O(|R| + |C|)` weighted DAG cover. | `regions.py`, `ops/*`, `planner.py` |
| **Scheduling, multi-space memory & safety** | Done; `O(R + E)` dependency DAG, `O(W log W)` sweep-line allocator & verifier across `MemorySpace`s, physical WAR/RAW/WAW barrier-elision verification (`verify_barrier_elisions`). | `schedule.py`, `memory.py`, `safety.py` |
| **CUDA persistent-CTA scheduler & codegen** | Done; frozen `CudaExecutionPlan`, L0 atomic turnstiles, folded RMSNorm & argmax, horizontal sibling grouping, free-CTA co-scheduling, unified SMEM planner, `CodeWriter`-based emitter (`verify_cuda_schedule` runs before emission), zero `ast.parse` surgery, single `os.environ` read in `config.py`. | `backends/cuda/config.py`, `backends/cuda/planning/`, `backends/cuda/codegen/` |
| **Hopper decode & batched bodies** | Done; `B=1` warp-row GEMV (`cp.async`, `direct_ldg`, intra-CTA warp-split-K, inter-CTA Split-K, counted preloading), `B=2..64` `QuackGemmSm90` (`stream_k`, hybrid tail Split-K, TMA reduce-add residual aliasing), `fast_short` + unified 8-warp `swap_qk` `FlashDecodeSm90` + fused `[norm +] rotate_half` RoPE, tri-mode `TileBlock`. | `backends/cuda/bodies/{contraction,attention,sm90,generic,tile_block}` |
| **Low-overhead runtime & caching** | Done; static device address table + 64-slot pinned dynamic ring, direct-ring `CUDAGraph` replay, streaming SHA-256 `PlanCache`, per-kind Hopper autotune disk cache. | `cache.py`, `backends/cuda/runtime/{session,cudagraphs,primitives,state}.py` |

---

## Prioritized Roadmap

| Priority | Item | Why It Matters | Target Modules |
| --- | --- | --- | --- |
| **P0** | **Numerics & verification hardening** | Audit `Qwen/Qwen3.8-27B` `vs_eager_rel_l2` (`0.244–0.260`, 4–5× higher than 14B/30B) using `tools/diff_intermediates.py` to distinguish benign 64-layer DeltaNet BF16 drift from any folded-region rounding/state bug. Harden checks around `_TeacherForcedCheck`'s blind spot on `folded_regions` and `aliased_values`. | `verification.py`, `tools/diff_intermediates.py` |
| **P1** | **Internal `backends/cuda/` layering hygiene** | Break the circular `bodies/sm90/` ↔ `planning/autotune/` import, split low-level device PTX/CuTe helpers (`mbarrier_*`, `warp_wait_*`, `format_jit_body`, `CUTLASS_TYPES`) out of `runtime/primitives.py` into a leaf `backends/cuda/dsl/` module, move pure cost descriptors out of `planning/costmodel.py`, remove the remaining `body.name`/`config.name` string/regex parses, and add internal CUDA DAG assertions to `tests/unit/test_hardware_isolation.py`. | `backends/cuda/{runtime,planning,bodies,interface.py}`, `tests/unit/test_hardware_isolation.py` |
| **P2** | **Close decode SOL outliers (`SmolLM-135M` & `llama-30b`)** | Derive small-`K` warp-row CTA thread count dynamically (`min(256, max(64, round_up_32(K // 8)))`) instead of fixed `WARP_ROW_THREADS = 256` (leaving ~72% of lanes idle at `K=576`). Investigate the `flex` host/pipe gap on `SmolLM-135M` (`136 µs` vs. `58 µs` on `sdpa`). Profile `llama-30b` (60-layer 52-head MHA, `K=17920`) with `tools/phase_profile.py` to close the ~2% gap vs. Inductor. | `backends/cuda/bodies/contraction/provider.py`, `backends/cuda/planning/scheduler.py`, `backends/cuda/runtime/cudagraphs.py` |
| **P3** | **Cut cold compile time (`165–264 s` on 14B–30B)** | Python graph planning is already fast; remaining compile time lives in MLIR/CuTe/ptxas compilation of generated switch-dispatch modules, sequential autotune micro-probes, and cold `_TeacherForcedCheck` FX re-evaluation. Convert fixed-structure string bodies (`contraction/emit.py`, `attention/decode.py`) into reusable parameterized `@cute.jit` callables (`cutlass.Constexpr`), retire redundant `decode.py` fallback paths and dead `=0` env knobs in `config.py`, and parallelize/cache micro-probes. | `backends/cuda/bodies/{contraction/emit.py,attention/decode.py}`, `backends/cuda/config.py`, `backends/cuda/planning/autotune/` |
| **P4** | **True serving generality** | Replace compile-time `.cpu().item()` `kv_valid_length` inspection and trajectory-horizon lifting with device-side runtime regime dispatch (`fast_short` ↔ `FlashDecodeSm90` inside one CUDAGraph). Add dynamic/bucketed shapes, Paged KV cache, and ragged continuous batching. | `compiler.py`, `backends/cuda/bodies/sm90/flash_attention.py`, `backends/cuda/bodies/sm90/flash_decode.py` |
| **P5** | **High-SOL prefill & hybrid prefill** | Upgrade Hopper prefill from `cp.async` FA2 to TMA/WGMMA FA3/FA4 attention, add `128×256` 2-WG pingpong WGMMA GEMMs, and support chunked linear-attention/SSM prefill (`ScanRegion` / `cumsum`). | `backends/cuda/bodies/attention/prefill.py`, `backends/cuda/bodies/sm90/quack_gemm.py`, `lowering.py` |
| **P6** | **Production scale & multi-target portability** | Quantized weights (`FP8`/`INT4`), MoE (`_grouped_mm`, `topk`), multi-GPU Tensor Parallelism (`all_reduce`), full SM100/Blackwell (`tcgen05` paired GEMM + Blackwell attention), and non-CUDA target backends (e.g., `backends/tpu/`). | `backends/cuda/bodies/sm100/`, `backends/tpu/`, `ops/*` |

---

## Measured & Rejected / Architectural Anti-Goals

- **Barrier-time L2 weight prefetch (`cp.async.bulk.prefetch.L2`)**: measured slower when issued from either all CTAs or idle CTAs alone.
- **Blocking TMA weight streaming without isolated producer-warp state**: issuing extra stages at the barrier stalls warp 0 on the TMA queue and yields no real gain over an inert-code control.
- **Generic on-GPU opcode interpreter**: forces every op into one union register budget and sacrifices SOL.
- **Host-side per-call counter resets & exact-equality counter waits**: monotonic epoch ordinals with `>=` waits avoid both.
- **Per-lane `llvm.intr_trap()`**: triggers ptxas `wgmma` serialization (C7519); always route device traps through warp-uniform `trap_if`.
- **Hand-written per-model megakernels**: optimizations must generalize via problem shape + `TargetDescriptor` / `DeviceTree` capacity.
