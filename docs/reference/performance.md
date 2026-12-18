# Performance & Verified Benchmark Reference

All figures below were measured directly on real hardware (`NVIDIA Tesla T4` Linux Vulkan, `2× NVIDIA Tesla T4` Kaggle Linux Vulkan, and `Intel UHD Graphics 620` Windows DX12 / Vulkan / Mesa Lavapipe). See [HARDWARE.md](../../HARDWARE.md) for the community leaderboard.

---

## 1. Environment A: 1× NVIDIA Tesla T4 — `hc4x` Vulkan-Fast vs. `llama.cpp` Vulkan (`b13171`)

Hardware: NVIDIA Tesla T4 (`15.2 GiB` GDDR6, `subgroups=32..32`, `dp4a=true`, `shader_f16=true`, `coopmat_f16_f32=true(16x16x16)`, zero CUDA runtime in `hc4x`).

**Exact `llama.cpp` Reproduction Command:**
```bash
llama-bench -ngl 99 -sm none -mg 0 -p 128 -n 64 -r 3 -m <model.gguf>
```
**Equivalent `hc4x` Command (`--warmup --profile`):**
```bash
hc4x run <model.gguf> --kv-dtype f16 --max-tokens 64 --warmup --profile --prompt "<113-token prompt>"
```

### End-to-End `Q4_K_M` LLM Parity (`F16` KV Cache — Honest `a530cdb` Baseline)

> [!NOTE]
> These tables reflect the honest non-zero race-free `a530cdb` baseline on 1× Tesla T4. Milestone X1 Tesla T4 numbers will replace them right after Colab verification.

| Model | Stage | `hc4x` Vulkan-Fast (Wall / GPU-Only) | `llama.cpp` Vulkan (`b13171`) | `hc4x` / `llama.cpp` | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Qwen2.5-1.5B-Q4_K_M`** (`1,116 MiB` VRAM) | **Decode (TG)** | **`133.8–140.9 tok/s`** (`6.55 ms/tok` GPU = `152.7 tok/s`, `cpu_enc=0.51 ms`) | `144.3 tok/s` | `0.93×–0.98×` | Static descriptor sets + `Q8_1 × Q4_K`/`Q6_K` `OpSDot` + fused `res_next_norm` |
| **`Qwen3-4B-Q4_K_M`** (`2,664 MiB` VRAM) | **Decode (TG)** | **`66.1 tok/s`** (`14.21 ms/tok` GPU = `70.4 tok/s`, `cpu_enc=0.73 ms`) | `61.1 tok/s` | **`1.08×` (+8% Faster)** | Coalesced warp-per-token `gqa_decode_attn` + `dp4a` GEMV + coalesced barriers |
| **`Qwen2.5-1.5B-Q4_K_M`** (`S = 113` warm) | **Prefill (PP)** | **`2,490.8 tok/s`** (GPU `0.33 ms/tok` = `3,030 tok/s`) | `3,040.1 tok/s` | `0.82×` wall / `1.00×` GPU | Pure-Rust SPIR-V 1.6 `VK_KHR_cooperative_matrix` fused `Q4_K` (`coopmat_gemm_q4k`) |
| **`Qwen3-4B-Q4_K_M`** (`S = 113` warm) | **Prefill (PP)** | **`958.4–967.2 tok/s`** (GPU `0.94 ms/tok`) | `1,729.7 tok/s` | `0.56×` wall | `llama.cpp` uses NVIDIA-specific `VK_NV_cooperative_matrix2` on Turing+ |

### Tensor Core A/B Ablation (`HC4X_DISABLE_COOPMAT`)

| Model | Prefill (`HC4X_DISABLE_COOPMAT=1`, WGSL Tiled) | Prefill (`VK_KHR_cooperative_matrix` Fused `Q4_K`) | Speedup |
| :--- | :---: | :---: | :---: |
| **`Qwen2.5-1.5B-Q4_K_M`** (`S = 113`) | `473.8 tok/s` | **`2,490.8 tok/s`** | **`5.3×` faster** |

### Bare-Metal `ash` (`vulkan_fast`) Micro-Benchmarks (1× Tesla T4, Honest Non-Zero `a530cdb` Baseline)

| Kernel | Shape / Configuration | Latency | Bandwidth / Compute |
| :--- | :--- | :---: | :---: |
| `vulkan_fast` `F16` GEMV (`1×4096×4096`) | Coalesced `vec2<u32>` loads | `0.169 ms` | `198.75 GB/s` (`wgpu` `216.1–227.6 GB/s`) |
| `vulkan_fast` `Q8_0` `dp4a` GEMV | `Q8_1` × `Q8_0` `OpSDot` | — | **`172.4 GB/s`** |
| `vulkan_fast` `Q4_K` `dp4a` GEMV | `WG_SIZE=64, N_ROWS=4`, `vec4<u32>` loads | — | **`159.9 GB/s`** |
| `vulkan_fast` `Q6_K` `dp4a` GEMV | `16` lanes/super-block, `0x01010101u` trick | — | **`126.6 GB/s`** |
| `vulkan_fast` `Q4_0` `dp4a` GEMV | `WG_SIZE=128, N_ROWS=2`, `OpSDot` | — | **`149.5 GB/s`** |
| `vulkan_fast` CoopMat `F16` GEMM | `2048×2048×2048`, double-buffered SMEM | `1.86 ms` | **`9.25 TFLOP/s`** |
| `vulkan_fast` CoopMat `Q4_K` GEMM | `128×4096×4096`, direct `Q4_K` → `sh_b` | `0.30 ms` | **`14.14 TFLOP/s` (`41.4 GB/s`)** |

---

## 2. Environment B: 2× NVIDIA Tesla T4 (Kaggle Linux, Virtualized PCIe, Zero CUDA)

- **Device Probes (Warm Median):** NVIDIA Tesla T4 (`15.2 GiB` VRAM, `227–238 GB/s` VRAM BW, `2.65–3.98 TFLOP/s` FP32 FMA, dedicated DMA transfer queue `compute_qf=0, send_qf=1`).
- **Critical Caveats (Methodology):**
  1. Virtualized PCIe (`device_groups: 2`, `sizes=[1, 1]`) blocks cross-GPU P2P: NVIDIA's `OPAQUE_FD` export/import succeeded without Vulkan API errors, yet returned corrupted data (`idx=0, got=-1, expected=7.5`). `hc4x`'s sentinel check rejected Tier 1 automatically and selected **Tier 1.5 `HOST_SHARED_DMA`** (`4.9–5.0 GB/s`, `~700–875 us`). Consequently, **both NCCL SHM and `hc4x` transfer across host shared memory here (`~4–5 GB/s`), not hardware NVLink/PCIe P2P**.
  2. PyTorch LLM numbers below are **uncompiled eager Hugging Face Transformers FP16**, compared against the portable `wgpu` FP16 engine before `vulkan_fast`.

### Multi-GPU Ring AllReduce BusBW (`N = 2`) vs. NVIDIA CUDA NCCL

| Payload | NCCL Default | NCCL SHM | `hc4x` Direct | `hc4x` Copy (`HOST_SHARED_DMA`) | `hc4x` Staged (Tier 2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1 MiB` | `0.43 ms` (`2.45 GB/s`) | `0.38 ms` (`2.75 GB/s`) | `0.49 ms` (`2.14 GB/s`) | `0.51 ms` (`2.05 GB/s`) | `0.78 ms` (`1.35 GB/s`) |
| `4 MiB` | `1.14 ms` (`3.67 GB/s`) | `1.14 ms` (`3.69 GB/s`) | — | `1.52 ms` (`2.77 GB/s`) | `2.63 ms` (`1.60 GB/s`) |
| `16 MiB` | `4.31 ms` (`3.89 GB/s`) | `4.23 ms` (`3.96 GB/s`) | — | `5.27 ms` (`3.18 GB/s`) | `9.23 ms` (`1.82 GB/s`) |
| `64 MiB` (`slices=4`) | `16.78 ms` (`4.00 GB/s`) | `16.67 ms` (`4.03 GB/s`) | `15.93 ms` (`4.21 GB/s`) | **`14.71 ms` (`4.56 GB/s`, +13.3% vs NCCL)** | `32.15 ms` (`2.09 GB/s`, `2.18×` slower) |

### 1-GPU FP32 GEMM, `wgpu` F16 GEMV, & 2-GPU TP GEMM + AllReduce

| Benchmark | CUDA / cuBLAS / NCCL | `hc4x` (`wgpu` / `HOST_SHARED_DMA`) | Verdict / Error |
| :--- | :---: | :---: | :--- |
| FP32 GEMM (`1024³` / `2048³` / `4096³`) | `0.65` / `4.02` / `33.18 ms` (`4.14 TF`) | `1.07` / `6.73` / `41.31 ms` (`3.33 TF`) | **`80.3%` of cuBLAS** (`max_err=0.00e+00`) |
| Qwen1.5B LM Head GEMV (`1536 → 151936`, F16) | `3,393 us` (`137.6 GB/s`) | **`1,970 us` (`236.9 GB/s`)** | **`1.72×` faster than PyTorch eager** |
| TP GEMM + AllReduce (`512×4096²` / `1024×4096²`) | `5.38 ms` / `9.98 ms` | **`4.98 ms` / `8.37 ms`** | **`+8%` / `+19%` end-to-end** (`max_abs_err = 3.43e-07`) |
| TP GEMM + AllReduce (`2048×4096²` / `4096×4096²`) | `13.78 ms` / `27.64 ms` | `15.10 ms` / `29.07 ms` | AllReduce sync `1.00×` / **`1.11×` faster** than NCCL SHM |
| Qwen2.5-1.5B FP16 (`S=39` / `S=126`, Java 25 `hc4j`) | Eager HF PT Decode `26.10` / `25.60 tok/s` | **`39.15`** / **`38.65 tok/s`** | **`+50%` / `+51%` faster Decode** (`236.55` / `431.66 tok/s` PP) |

---

## 3. Environment C: Intel UHD Graphics 620 (Windows `x86_64`, DX12 & Vulkan `1.3.215`, `coopmat=false`)

- **Standalone `hc4x` (`vulkan_fast` over `ash`, `dp4a=true`, `coopmat=false`):**
  - `SmolLM2-135M-Instruct` (`301 MiB` VRAM, `F16` KV): Prefill **`213.6–234.8 tok/s`**, Decode **`43.1 tok/s`** (`1.81×` faster than the `wgpu` `23.8 tok/s` baseline; `21.72 ms/tok` GPU total, `norm=0.86 ms/tok`, `attn=3.91 ms/tok`).
  - `hc4x bench --quick`: FP32 GEMM (`512³`) `3.58 ms` (`0.075 TF`), `Vulkan-Fast F16` `0.141 ms` (`14.84 GB/s`), `Vulkan-Fast Q4_K` `0.113 ms` (`5.24 GB/s`, `1.08×` vs F16), `PEER_TO_PEER` loopback `1.24–2.60 GB/s` (`463–1286 us`).
- **Portable `wgpu` Fallback (`Qwen2.5-0.5B-Instruct`, `F16`, `1,027 MiB` VRAM):** Prefill **`14.19 tok/s`**, Decode **`15.63 tok/s`** (`hc4x.exe` CLI: **`12.7 tok/s`**).
- **Heterogeneous Cross-Vendor (Intel UHD 620 + Mesa Lavapipe `llvmpipe`):** `HOST_SHARED_DMA` (`VK_EXT_external_memory_host`, zero CPU memcpy) measured **`1.7–2.1 GB/s`** (`loopback=false`) vs `0.3 GB/s` `HOST_STAGED` (`6×` faster); 4-rank mixed ring auto-clustered into 2 islands (`[0,3]@P2P`, `[1,2]@HOST_SHARED_DMA`).

---

## 4. Reproducing Benchmarks & JMH Suite

```bash
# Native quick / full hardware benchmark & Markdown row generator
./native/target/release/hc4x bench --quick
./native/target/release/hc4x bench --include-cpu --model ./model.gguf

# Native LLM profiling with 16-token CoopMat warmup & VkQueryPool stage timestamps
./native/target/release/hc4x run ./model.gguf --prompt "..." --max-tokens 64 --warmup --profile

# Java JMH microbenchmark suite (21 @Benchmark methods, 25 parameterized cases)
./gradlew :benchmarks:jmh
```
JMH outputs JSON results to `benchmarks/build/reports/jmh/results.json` (`2` warmup, `5` measurement iterations, `1` fork, calling `Engine.synchronize()` inside each timed op).
