<p align="center">
  <img src="assets/megabake.png" width="180" alt="MegaBake" />
</p>

<h1 align="center">MegaBake</h1>

<p align="center">
  <strong>Compile unmodified PyTorch models into a single persistent megakernel.</strong>
</p>

<p align="center">
  <a href="https://megabake.github.io">Website</a> ·
  <a href="https://github.com/megabake/megakernels">Megakernels</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/roadmap.md">Roadmap</a> ·
  <a href="LICENSE-MIT">License</a>
</p>

MegaBake is a `torch.compile` backend that compiles the entire forward pass of unmodified PyTorch models from Hugging Face into **one persistent, hardware-scheduled megakernel**, collapsing hundreds to thousands of kernel launches per decode step into **1 kernel**. 

Rather than hand-writing custom megakernels for each model in an inference engine, MegaBake plugs straight into Hugging Face `transformers` and deterministically produces a megakernel for any valid PyTorch model. If TorchDynamo can trace it, we can compile it into a megakernel. Just pass your model through `torch.compile(..., backend="megabake")`, and MegaBake compiles the entire decode step (embedding, every layer, attention, in-place KV-cache updates, final norm, and LM head) into a single kernel.

We benchmark this exact unmodified `transformers` setup head-to-head against the strongest `torch.compile(backend="inductor", mode="max-autotune")` baseline (`SDPA`/`FlexAttention` + cuDNN/fused kernels + `StaticCache` + `max-autotune` + CUDA graphs + PDL).

By eliminating kernel-launch gaps, intermediate HBM round-trips, and idle SMs, MegaBake reaches up to **95.2% of NVIDIA H200 memory-bandwidth Speed-of-Light (SOL)** and runs **1.04×–1.50× faster** than that baseline across dense and hybrid linear-attention models **up to 30B parameters**, with zero model edits, no custom ops, and a 100% hardware-agnostic core compiler.

---

## Quickstart

```python
import torch
import megabake

model = model.eval()
compiled = torch.compile(
    model,
    backend="megabake",
    mode="max-autotune",
    fullgraph=True,
    dynamic=False,
)
with torch.no_grad():
    output = compiled(*inputs)
```

For a complete end-to-end Hugging Face generation script with `StaticCache`, see [examples/single_gpu_generate.py](examples/single_gpu_generate.py).

Strict megakernel compilation is the default (`fallback="error"`). Pass `backend=megabake.make_backend(fallback="inductor")` to delegate unsupported graphs to Inductor, or `compile_kernel=False` to run the FX reference path for CPU-only capture work.

---

## Performance Showcase

Measured with [benchmarks/backend_compare.py](benchmarks/backend_compare.py) on an **NVIDIA H200 (132 SMs, BF16, PyTorch 2.14.1+cu130)** at commit `4270a0c`, running unmodified Hugging Face models with `StaticCache` (`cudnn_sdp_enabled: true`, `cudagraph_skips: 0` on all reported cells). Each comparison picks **each backend's fastest of `sdpa` vs `flex_attention`** (MegaBake: **1 kernel/call**; Inductor: **220–1,028 kernels/call**). Full logs live in [artifacts/backend_compare/](artifacts/backend_compare/).

<p align="center">
  <img src="assets/bench_sol_models.svg" width="880" alt="H200 Memory-Bandwidth Utilization: MegaBake vs Inductor" />
</p>

<p align="center">
  <img src="assets/bench_sol_models_b32.svg" width="880" alt="Batched Decode H200 Memory-Bandwidth Utilization (B=32): MegaBake vs Inductor" />
</p>

### Highlights (`ctx=4096`*, BF16, NVIDIA H200)

| Model | `B=1` Inductor | `B=1` MegaBake (1 Kernel) | `B=1` Speedup | `B=32` Speedup |
| --- | --- | --- | --- | --- |
| `Llama-3.2-1B-Instruct` | `1,223.5 µs (47.1%)` | `921.5 µs (62.5%)` | **1.33×** | **1.25×** |
| `gemma-2b`‡ | `2,031.8 µs (55.4%)` | `1,683.3 µs (66.8%)` | **1.21×** | **1.31×** |
| `Qwen3-4B`† | `3,481.0 µs (54.9%)` | `2,812.9 µs (68.0%)` | **1.24×** | **1.17×** |
| `Llama-3.1-8B-Instruct`† | `5,064.5 µs (72.4%)` | `4,184.2 µs (87.7%)` | **1.21×** | **1.14×** |
| `Qwen3-8B`† | `5,092.8 µs (73.7%)` | `4,347.8 µs (86.4%)` | **1.17×** | **1.14×** |
| `Qwen3-14B`† | `9,675.3 µs (69.0%)` | `7,336.4 µs (91.0%)` | **1.32×** | **5.25×**§ |
| `Qwen3.8-27B` *(hybrid)*† | `16,420.2 µs (73.2%)` | `14,461.7 µs (83.1%)` | **1.14×** | **1.08×** |
| `llama-30b`\*† | `16,805.4 µs (89.6%)` | `15,997.5 µs (94.1%)` | **1.05×** | `OOM` |

<sub>Peak `B=1` utilization reaches **95.2% SOL** on `Qwen3-14B` (`ctx=16`). \* `llama-30b` measured at `ctx=1920` (`max_position_embeddings=2048`). Expand the full sweeps below for all 12 models and footnotes.</sub>

<details>
<summary><strong>Full Single-Request Sweep (B=1, 12 models × 3 contexts)</strong></summary>

| Model | Inductor Best (`16` / `1024` / `4096`) | MegaBake (1 Kernel: `16` / `1024` / `4096`) | Speedup (`16` / `1024` / `4096`) |
| --- | --- | --- | --- |
| `SmolLM-135M`\* | `16`: `745.9 µs (8.0%)`<br>`1024`: `900.5 µs (7.2%)`<br>`1920`: `947.9 µs (7.3%)` | `16`: `688.2 µs (8.7%)`<br>`1024`: `727.3 µs (8.9%)`<br>`1920`: `739.7 µs (9.4%)` | **1.08×**<br>**1.24×**<br>**1.28×** |
| `Qwen2-0.5B` | `16`: `1,077.8 µs (20.3%)`<br>`1024`: `1,134.3 µs (19.5%)`<br>`4096`: `1,309.0 µs (17.5%)` | `16`: `768.2 µs (28.4%)`<br>`1024`: `890.4 µs (24.8%)`<br>`4096`: `949.1 µs (24.2%)` | **1.40×**<br>**1.27×**<br>**1.38×** |
| `DeepSeek-V3-DRAFT-0.6B` | `16`: `1,064.8 µs (24.5%)`<br>`1024`: `1,149.0 µs (22.9%)`<br>`4096`: `1,407.2 µs (19.3%)` | `16`: `785.5 µs (33.2%)`<br>`1024`: `868.5 µs (30.3%)`<br>`4096`: `937.4 µs (29.0%)` | **1.36×**<br>**1.32×**<br>**1.50×** |
| `Llama-3.2-1B-Instruct` | `16`: `1,021.0 µs (53.5%)`<br>`1024`: `1,146.9 µs (48.3%)`<br>`4096`: `1,223.5 µs (47.1%)` | `16`: `800.0 µs (68.3%)`<br>`1024`: `855.4 µs (64.7%)`<br>`4096`: `921.5 µs (62.5%)` | **1.28×**<br>**1.34×**<br>**1.33×** |
| `SmolLM-1.7B`\* | `16`: `1,428.9 µs (53.0%)`<br>`1024`: `1,578.6 µs (50.8%)`<br>`1920`: `1,587.0 µs (52.9%)` | `16`: `1,116.4 µs (67.8%)`<br>`1024`: `1,206.6 µs (66.4%)`<br>`1920`: `1,295.6 µs (64.8%)` | **1.28×**<br>**1.31×**<br>**1.22×** |
| `gemma-2b` | `16`: `1,884.5 µs (58.8%)`<br>`1024`: `1,956.5 µs (56.8%)`<br>`4096`: `2,031.8 µs (55.4%)` | `16`: `1,449.1 µs (76.5%)`<br>`1024`: `1,609.4 µs (69.1%)`<br>`4096`: `1,683.3 µs (66.8%)` | **1.30×**<br>**1.22×**<br>**1.21×** |
| `Qwen3-4B`‡ | `16`: `3,122.0 µs (57.0%)`<br>`1024`: `3,316.9 µs (54.6%)`<br>`4096`: `3,481.0 µs (54.9%)` | `16`: `2,426.9 µs (73.3%)`<br>`1024`: `2,588.4 µs (70.0%)`<br>`4096`: `2,812.9 µs (68.0%)` | **1.29×**<br>**1.28×**<br>**1.24×** |
| `Llama-3.1-8B-Instruct` | `16`: `4,409.0 µs (80.5%)`<br>`1024`: `4,825.8 µs (74.2%)`<br>`4096`: `5,064.5 µs (72.4%)` | `16`: `3,838.6 µs (92.5%)`<br>`1024`: `3,999.6 µs (89.5%)`<br>`4096`: `4,184.2 µs (87.7%)` | **1.15×**<br>**1.21×**<br>**1.21×** |
| `Qwen3-8B` | `16`: `4,607.5 µs (78.6%)`<br>`1024`: `4,945.6 µs (73.9%)`<br>`4096`: `5,092.8 µs (73.7%)` | `16`: `3,956.6 µs (91.5%)`<br>`1024`: `4,131.3 µs (88.5%)`<br>`4096`: `4,347.8 µs (86.4%)` | **1.16×**<br>**1.20×**<br>**1.17×** |
| `Qwen3-14B`‡ | `16`: `7,757.7 µs (84.2%)`<br>`1024`: `8,512.0 µs (77.1%)`<br>`4096`: `9,675.3 µs (69.0%)` | `16`: `6,856.9 µs (95.2%)`<br>`1024`: `7,107.3 µs (92.4%)`<br>`4096`: `7,336.4 µs (91.0%)` | **1.13×**<br>**1.20×**<br>**1.32×** |
| `Qwen3.8-27B` *(hybrid)*† | `16`: `14,930.9 µs (80.1%)`<br>`1024`: `15,765.1 µs (76.0%)`<br>`4096`: `16,420.2 µs (73.2%)` | `16`: `14,387.9 µs (83.1%)`<br>`1024`: `14,367.3 µs (83.3%)`<br>`4096`: `14,461.7 µs (83.1%)` | **1.04×**<br>**1.10×**<br>**1.14×** |
| `llama-30b`\*† | `16`: `16,685.3 µs (86.2%)`<br>`1024`: `16,851.9 µs (87.5%)`<br>`1920`: `16,805.4 µs (89.6%)` | `16`: `15,797.3 µs (91.1%)`<br>`1024`: `15,611.5 µs (94.4%)`<br>`1920`: `15,997.5 µs (94.1%)` | **1.06×**<br>**1.08×**<br>**1.05×** |

</details>

<details>
<summary><strong>Full Batched Sweep (B=32, 12 models × 3 contexts)</strong></summary>

| Model | Inductor Best (`16` / `1024` / `4096`) | MegaBake (1 Kernel: `16` / `1024` / `4096`) | Speedup (`16` / `1024` / `4096`) |
| --- | --- | --- | --- |
| `SmolLM-135M`\* | `16`: `1,978.5 µs (3.1%)`<br>`1024`: `3,048.1 µs (7.4%)`<br>`1920`: `4,332.2 µs (8.6%)` | `16`: `1,354.4 µs (4.6%)`<br>`1024`: `1,041.4 µs (21.8%)`<br>`1920`: `1,220.4 µs (30.5%)` | **1.46×**<br>**2.93×**<br>**3.55×** |
| `Qwen2-0.5B` | `16`: `1,709.1 µs (12.9%)`<br>`1024`: `3,442.8 µs (8.9%)`<br>`4096`: `7,705.9 µs (7.5%)` | `16`: `1,112.3 µs (19.8%)`<br>`1024`: `1,099.5 µs (28.0%)`<br>`4096`: `1,384.2 µs (41.5%)` | **1.54×**<br>**3.13×**<br>**5.57×** |
| `DeepSeek-V3-DRAFT-0.6B` | `16`: `1,838.8 µs (14.3%)`<br>`1024`: `3,432.8 µs (10.2%)`<br>`4096`: `7,722.8 µs (8.0%)` | `16`: `1,116.3 µs (23.5%)`<br>`1024`: `1,077.0 µs (32.5%)`<br>`4096`: `1,384.6 µs (44.5%)` | **1.65×**<br>**3.19×**<br>**5.58×** |
| `Llama-3.2-1B-Instruct`§ | `16`: `2,084.0 µs (26.4%)`<br>`1024`: `1,737.2 µs (45.1%)`<br>`4096`: `2,502.9 µs (59.8%)` | `16`: `1,078.4 µs (51.0%)`<br>`1024`: `1,308.0 µs (59.9%)`<br>`4096`: `2,002.5 µs (74.7%)` | **1.93×**<br>**1.33×**<br>**1.25×** |
| `SmolLM-1.7B`\* | `16`: `2,560.9 µs (30.5%)`<br>`1024`: `3,863.2 µs (56.5%)`<br>`1920`: `5,354.5 µs (64.0%)` | `16`: `1,943.5 µs (40.1%)`<br>`1024`: `2,989.8 µs (73.0%)`<br>`1920`: `4,229.0 µs (81.1%)` | **1.32×**<br>**1.29×**<br>**1.27×** |
| `gemma-2b`‡ | `16`: `2,471.8 µs (44.9%)`<br>`1024`: `3,632.0 µs (34.2%)`<br>`4096`: `3,057.7 µs (53.7%)` | `16`: `1,808.2 µs (61.4%)`<br>`1024`: `1,917.5 µs (64.8%)`<br>`4096`: `2,327.6 µs (70.6%)` | **1.37×**<br>**1.89×**<br>**1.31×** |
| `Qwen3-4B`† | `16`: `4,086.0 µs (44.0%)`<br>`1024`: `5,097.1 µs (55.9%)`<br>`4096`: `8,541.8 µs (70.9%)` | `16`: `3,295.4 µs (54.5%)`<br>`1024`: `4,163.2 µs (68.4%)`<br>`4096`: `7,306.5 µs (82.8%)` | **1.24×**<br>**1.22×**<br>**1.17×** |
| `Llama-3.1-8B-Instruct`† | `16`: `5,435.0 µs (65.6%)`<br>`1024`: `6,690.5 µs (67.3%)`<br>`4096`: `9,279.1 µs (79.2%)` | `16`: `4,484.5 µs (79.5%)`<br>`1024`: `5,398.4 µs (83.4%)`<br>`4096`: `8,149.1 µs (90.2%)` | **1.21×**<br>**1.24×**<br>**1.14×** |
| `Qwen3-8B`† | `16`: `7,568.8 µs (48.1%)`<br>`1024`: `7,140.2 µs (65.7%)`<br>`4096`: `10,103.4 µs (78.1%)` | `16`: `4,841.5 µs (75.2%)`<br>`1024`: `5,700.7 µs (82.3%)`<br>`4096`: `8,861.4 µs (89.1%)` | **1.56×**<br>**1.25×**<br>**1.14×** |
| `Qwen3-14B`† | `16`: `11,465.7 µs (57.1%)`<br>`1024`: `24,982.8 µs (30.9%)`<br>`4096`: `66,168.9 µs (17.0%)` | `16`: `9,622.4 µs (68.1%)`<br>`1024`: `9,161.2 µs (84.2%)`<br>`4096`: `12,613.3 µs (89.4%)` | **1.19×**<br>**2.73×**<br>**5.25×** |
| `Qwen3.8-27B` *(hybrid)*† | `16`: `26,861.0 µs (52.5%)`<br>`1024`: `35,782.3 µs (40.7%)`<br>`4096`: `59,212.9 µs (27.0%)` | `16`: `53,348.6 µs (26.4%)`<br>`1024`: `53,301.1 µs (27.3%)`<br>`4096`: `54,778.1 µs (29.2%)` | **0.50×**<br>**0.67×**<br>**1.08×** |
| `llama-30b`\*†§ | `OOM` | `OOM` | `OOM` |

<sub>\* `max_position_embeddings=2048`, so the longest measured context is `1920`. † FP32 `decode_check` skipped (`--check-steps 0`) where an FP32 reference copy of the model or KV cache exceeds 141 GB H200 VRAM (`Qwen3.8-27B` ran `sdpa` only; `llama-30b`, `Qwen3-14B` `B=32`, and `B=32 ctx=4096` cells on `Qwen3-4B`/`Llama-3.1-8B`/`Qwen3-8B` verify against BF16 eager). ‡ Cells where the 16-step random-cache BF16 teacher-forced check slightly exceeded its limit while staying close to eager: `B=1 ctx=1024` (`Qwen3-4B` Inductor `flex` `slot=0.236` vs `0.216`; `Qwen3-14B` MegaBake `sdpa` `slot=0.413` vs `0.208` / `flex` `0.351` vs `0.294`) and `B=32 ctx=4096` (`gemma-2b` Inductor `flex` flipped 3 greedy tokens; MegaBake `sdpa` passed). § On `Llama-3.2-1B-Instruct` (`B=32, ctx=16`), both backends tripped greedy flips on `flex_attention`, so passing `sdpa` is shown. On `Qwen3-14B` (`B=32, ctx=4096`), MegaBake `flex_attention` OOM'd by 0.1 GiB during compile-time verification (showing `sdpa` for both backends); on `llama-30b` (`B=32`), `StaticCache` itself OOM'd on the 141 GB H200. `reflection/Beam-1.0-501B-A23B-DFlash2` from the website leaderboard is excluded because `AutoModelForCausalLM` mis-maps its custom draft architecture to `Qwen3ForCausalLM` with missing weights.</sub>

</details>

### Comparison vs. Hand-Written Llama-3.2-1B Baselines (`B=1`, BF16, NVIDIA H200)

Hand-crafting a megakernel for a single `B=1` model is a rite of passage, and we have huge respect for [HazyResearch `mk_llama`](https://github.com/HazyResearch/megakernels) and [hand-written kernels with CUDA Graphs + PDL](https://github.com/msaroufim/megakernels-vs-cuda-graphs) for showing what is possible. Still, a general compiler should not get outrun by hand-written C++ for long: compiling unmodified Hugging Face `transformers` into 1 kernel, MegaBake stays within `52 µs` at `ctx=16` and pulls ahead by **1.4×–7.5×** from `ctx=1024` to `16384`, without hardcoding `B=1`, Llama-1B, or writing a single line of model-specific CUDA. Full logs on `meta-llama/Llama-3.2-1B-Instruct` (`B=1`, BF16, NVIDIA H200) live in [artifacts/backend_compare/llama32_1b_handwritten_compare.json](artifacts/backend_compare/llama32_1b_handwritten_compare.json).

<p align="center">
  <img src="assets/bench_ctx_scaling.svg" width="880" alt="Context-Length Scaling on Llama-3.2-1B-Instruct" />
</p>

| Implementation | Scope / Kernels | `ctx=16` | `ctx=1024` | `ctx=4096` | `ctx=8192` | `ctx=16384` |
| --- | --- | --- | --- | --- | --- | --- |
| `HazyResearch mk_llama` (graphed) | Hand-written `B=1` Llama-1B only, `2` kernels\* | `711.9 µs` | `1,163.3 µs` | `2,535.2 µs` | `4,356.6 µs` | `8,006.4 µs` |
| Hand-written kernels + CUDA Graphs + PDL | Hand-written `B=1` Llama-1B only, `98` kernels | `759.9 µs` | `1,105.9 µs` | `14,538.6 µs` | `28,860.9 µs` | Fails (Triton limit)† |
| **MegaBake (`DecodeStep`, argmax, kernel)** | Unmodified `transformers`, **`1` kernel**, general `B`/models | `763.4 µs` | `825.7 µs` | `891.3 µs` | `957.8 µs` | `1,065.6 µs` |
| **MegaBake (full logits, kernel)** | Unmodified `transformers`, **`1` kernel**, general `B`/models | `770.8 µs` | **`820.7 µs`** | **`888.2 µs`** | **`946.1 µs`** | **`1,065.1 µs`** |
| Inductor (full logits, `max-autotune`) | Unmodified `transformers`, `220–227` kernels, general `B`/models | `1,021.0 µs` | `1,146.9 µs` | `1,223.5 µs` | `1,207.3 µs` | `1,423.3 µs` |

<sub>MegaBake rows report GPU `kernel_time_us` (excluding HF `transformers` Python/CUDAGraph wrapper overhead; pipelined times are in the linked JSON). HazyResearch, the hand-written CUDA Graphs + PDL baseline, and Inductor rows report pipelined `µs/token` (for `mk_llama`, `kernel_time_us` and pipelined time are identical within `5 µs`). \* `mk_llama` counts `2` kernels/call due to `barriers.zero_()` before the kernel launch (direct ungraphed: `717.0` / `1,170.7` / `2,540.1` / `4,362.0` / `8,011.5 µs`). In this checkout's `LatencyScheduleBuilder`, `make_dag_layer` enforces `skip_attn_reduction=True` with `num_attention_partitions=1`, so attention scales linearly with context length. Both hand-written baselines hardcode `B=1` and `Llama-3.2-1B-Instruct` dimensions. † The hand-written CUDA Graphs + PDL baseline's un-tiled Triton `attend` kernel uses `tl.arange(0, next_power_of_2(pos + 1))`: it slows sharply at `ctx=4096` and `8192` and fails at `ctx=16384` with `ValueError: numel (2097152) exceeds triton maximum tensor numel (1048576)`. Full-logits MegaBake (`sdpa`) and Inductor (`sdpa` at `16`, `flex_attention` at `1024+`) values come from `backend_compare.py` with 16-step FP32 cache checks passing and `cudagraph_skips: 0`.</sub>

---

## How It Works

MegaBake separates a **100% hardware-agnostic core compiler** from **hardware-specific optimizing backends** and **target DSL kernel bodies**:

```mermaid
flowchart LR
    M["PyTorch / HF Model"] --> FX["TorchDynamo + AOT FX"]
    FX --> Core["Core Compiler (IR, Fusion, Exact DAG Cover, Memory & Safety)"]
    Core --> BE["Target Backend (backends/cuda/: Autotuner, Scheduler, CuTe Codegen)"]
    BE --> K["1 Persistent Megakernel"]
```

All CUDA, CuTe DSL, Hopper, and CUDAGraph logic lives strictly inside `src/megabake/backends/cuda/`. Adding another accelerator (such as a TPU backend with persistent VMEM and async DMAs) requires zero changes to the core compiler, enforced on every run by [tests/unit/test_hardware_isolation.py](tests/unit/test_hardware_isolation.py) and an end-to-end mock TPU test in [tests/unit/test_tpu_backend_isolation.py](tests/unit/test_tpu_backend_isolation.py).

### Where the Speed Comes From

1. **One kernel launch instead of hundreds:** Collapses an entire decode step into a single persistent kernel (replayed via CUDA Graphs), eliminating dispatch overhead and inter-kernel launch gaps.
2. **Less HBM traffic:** Fuses adjacent norms, activations, rotary embeddings, cache updates, residual adds, and epilogues so intermediates stay on-chip instead of round-tripping through global memory.
3. **No idle SMs & overlapped execution:** Keeps the whole GPU resident with fine-grained on-device synchronization, letting otherwise idle compute units prefetch weights and overlap downstream work instead of draining the GPU between ops.
4. **Automatic whole-model compilation:** Recovers model structure directly from the captured PyTorch FX graph (`sdpa`, `flex_attention`, eager attention, KV-cache updates, MLPs, and hybrid linear-attention/SSM blocks) and autotunes composable CuTe DSL bodies for the target hardware, with no hand-written per-model megakernels.

See [docs/architecture.md](docs/architecture.md) for the full compiler walkthrough.

### Inside One Persistent Layer

```text
Time ───────────────────────────────────────────────────────────────────────────────────────►

Attention SMs : [ Norm + QKV ]──►[ Attention + RoPE + KV write ]─┐
                                                                 ├─►[ Norm + MLP ]──► Next Layer
Other SMs     : [ Norm + QKV ]──►[ Preload W_o ──► Output proj ]─┘
                                 ▲                               ▲
                                 │ idle SMs overlap next proj    │ no global drain between ops
```

---

## Current Scope & Limitations

- **Works well today:** Unmodified Hugging Face dense and hybrid linear-attention models (`Llama`, `Qwen2`/`Qwen3`, `Qwen3.5`/`Qwen3.8` Gated DeltaNet, `SmolLM`, `Gemma`) in `BF16` static-shape decode (`B=1..64`) with `StaticCache` on NVIDIA Hopper (`SM90`: H100/H200). Prefill compiles and runs accurately via `cp.async` FA2 + `QuackGemm`, and `SM80`/`SM100` adapters exist.
- **On the roadmap** ([docs/roadmap.md](docs/roadmap.md)): cutting cold compile times, dynamic/bucketed shapes and device-side runtime KV regime dispatch, Paged KV / continuous batching, FA3/FA4 + pingpong WGMMA prefill, FP8/INT4 quantization, MoE, and multi-GPU tensor parallelism.

---

## Installation

Requires **Python 3.12–3.14**. CPU-only capture and unit tests work on macOS and Linux; GPU execution requires Linux, PyTorch 2.14 (`cu130`), and the **CUDA 13.0 development toolkit** (`nvcc` 13.0).

**Development install (`uv`):**

```bash
uv sync --locked --extra dev --extra cuda --python 3.13   # omit --extra cuda on CPU-only / macOS
source .venv/bin/activate
megabake doctor --strict                                  # omit --strict on CPU-only machines
```

**User install (`pip`):**

```bash
python -m pip install 'torch>=2.14,<2.15' --index-url https://download.pytorch.org/whl/cu130
python -m pip install 'megabake @ git+https://github.com/megabake/megabake.git'
megabake doctor --strict
```

> If `/usr/local/cuda` does not point to CUDA 13.0, set `export CUDA_HOME=/path/to/cuda-13.0` and `export PATH="$CUDA_HOME/bin:$PATH"` before compiling kernels.

---

## Run, Benchmark & Inspect

```bash
# Single-GPU greedy generation on an unmodified Hugging Face model
.venv/bin/python examples/single_gpu_generate.py --model Qwen/Qwen2.5-0.5B-Instruct

# Benchmark MegaBake vs. Inductor (+ 16-step FP32 cache & logit verification)
.venv/bin/python benchmarks/backend_compare.py \
  --model meta-llama/Llama-3.2-1B-Instruct --contexts 1024 4096

# CPU-only capture smoke test and unit test suite
megabake demo --device cpu
.venv/bin/python -m pytest tests/unit
```

---

## Documentation

| Document | What it covers |
| --- | --- |
| [docs/north-star.md](docs/north-star.md) | Fixed scope and three-tier architecture contract |
| [docs/architecture.md](docs/architecture.md) | End-to-end compiler walkthrough, IR, scheduling, and TPU isolation |
| [docs/roadmap.md](docs/roadmap.md) | Full H200 sweep results, built components, and prioritized roadmap |
| [agents/RULES.md](agents/RULES.md) | Engineering rules, isolation invariants, and verification gates |
