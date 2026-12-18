# Hardware Leaderboard (`HARDWARE.md`)

Verified real-hardware measurements collected with `hc4x bench` and the `hc4x` LLM suite. Every figure below was observed directly on physical hardware (zero extrapolated or synthetic claims).

## Submit Your Hardware in 3 Steps

1. **Install `hc4x`** (prebuilt binary from [Releases](https://github.com/CH-Abhinav/HC4X/releases) or `cargo build --manifest-path native/Cargo.toml --release -p hc4x-cli`).
2. **Run the built-in benchmark:**
   ```bash
   hc4x bench
   # Optionally include end-to-end 16-token greedy generation on a GGUF checkpoint:
   hc4x bench --model ./path/to/model.gguf --warmup
   # Optionally enable the host CPU worker in the convex role planner:
   hc4x bench --include-cpu
   ```
3. **Submit your row:** Copy the emitted Markdown table row + `hc4x info` output and either open a PR updating this file or use the [Hardware Benchmark Issue template](.github/ISSUE_TEMPLATE/hardware_benchmark.md).

---

## 1. Single-GPU Compute, `dp4a` Quantization & Tensor Core GEMM

| Device & OS | Backend & Capabilities | FP32 / CoopMat GEMM | F16 GEMV (`M=1`) | Q4_K / Q6_K GEMV (`M=1`) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **NVIDIA Tesla T4 (`15.2 GiB`)** · Linux Vulkan (`ash` `vulkan-fast` + `wgpu`) | Vulkan `1.3` · `dp4a=true`, `f16=true`, `subgroups=32..32`, `coopmat=16x16x16` | FP32 `4096³`: `41.31 ms` (`3.33 TF`) · CoopMat F16 `2048³`: `1.86 ms` (`9.25 TF`) · **CoopMat Q4_K `128×4096²`: `0.30 ms` (`14.14 TF`, `41.4 GB/s`)** | `198.75 GB/s` (`vulkan_fast`, `0.169 ms`) / `216.1–236.9 GB/s` (`wgpu`) | **`159.9 GB/s`** (`Q4_K`) / **`126.6 GB/s`** (`Q6_K`) | Honest non-zero `a530cdb` baseline (`Q8_0`: `172.4 GB/s`; `Q4_0`: `149.5 GB/s`); X1 T4 numbers pending Colab run |
| **Intel UHD Graphics 620** · Windows `x86_64` | DX12 / Vulkan `1.3.215` (`ash` `dp4a=true`, `subgroups=false` on DX12, `coopmat=false`) | `512³`: `3.58 ms` (`0.075 TF`, `hc4x bench --quick`) | `14.84 GB/s` (`0.141 ms` `vulkan_fast`) / `17.21 GB/s` (`wgpu`) | `5.24 GB/s` (`Q4_K`, `0.113 ms`, `1.08×` vs F16) / `4.84 GB/s` (`Q6_K`, `0.178 ms`) | Zero `shader_f16` on DX12; `dp4a=true` over `ash` Vulkan-Fast |

---

## 2. Heterogeneous Multi-Device & Collective Interconnect

| Hardware Topology & OS | Probed Tier Selection | Peak AllReduce / Hop BW | Topology & Integrity Notes |
| :--- | :--- | :---: | :--- |
| **2× NVIDIA Tesla T4** · Kaggle Linux (`device_groups: 2`, `sizes=[1, 1]`) | **Tier 1.5 `HOST_SHARED_DMA`** (live verifier rejected silent-corrupt Tier 1 `OPAQUE_FD`) | **`4.56 GB/s` BusBW at `64 MiB` (`14.71 ms`, `+13.3%` vs CUDA NCCL SHM `4.03 GB/s`)**; `16 MiB` `3.18 GB/s`; `4 MiB` `2.77 GB/s`; `1 MiB` `2.14 GB/s` | Hypervisor blocks hardware PCIe P2P so both NCCL SHM and `hc4x` traverse host SHM; Tier 1 verifier caught silent corrupt `OPAQUE_FD` (`idx=0, got=-1, expected=7.5`); Tier 2 staged = `2.09 GB/s` at `64 MiB` |
| **2× NVIDIA Tesla T4 — TP GEMM + AllReduce (`Y = A0@B0 + A1@B1`, FP32)** | Tier 1.5 `HOST_SHARED_DMA` | `512×4096²`: **`4.98 ms`** (vs PT+NCCL `5.38 ms`); `1024×4096²`: **`8.37 ms`** (`+19%` vs `9.98 ms`) | `2048×4096²`: `15.10 ms` (sync `1.00×`); `4096×4096²`: `29.07 ms` (sync `1.11×` faster than NCCL SHM); `max_abs_err=3.43e-07` |
| **Intel UHD 620 + Mesa Lavapipe (`llvmpipe`)** · Windows `x86_64` | Cross-vendor `HOST_SHARED_DMA` (`VK_EXT_external_memory_host`, `loopback=false`) | **`1.7–2.1 GB/s`** vs `0.3 GB/s` staged (`6×` faster) | 4-rank mixed ring auto-clustered into 2 fast islands: `[0, 3]@P2P` + `[1, 2]@HOST_SHARED_DMA` |
| **Intel UHD 620 (2-rank loopback)** · Windows `x86_64` | `PEER_TO_PEER` loopback (`hc4x bench --quick`) | `1.24–2.60 GB/s` (`463–1286 us`) | Validated via `VK_KHR_external_memory_win32` |

---

## 3. End-to-End LLM Inference

| Hardware & Backend | Runtime & Model | Prompt / Context | Prefill Speed | Decode Speed | Comparison / Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1× NVIDIA Tesla T4** · Linux Vulkan (`ash` `vulkan-fast`) | `hc4x` · **`Qwen2.5-1.5B-Instruct` `Q4_K_M`** (`1,116 MiB`, `F16` KV) | Warm (`S=113`) | **`2,490.8 tok/s`** (GPU `0.33 ms/tok` = `3,030 tok/s`) | **`133.8–140.9 tok/s`** (GPU `6.55 ms/tok` = `152.7 tok/s`, `cpu_enc=0.51 ms`) | `a530cdb` baseline: `0.93×–0.98×` vs `llama.cpp` Vulkan Decode (`144.3 tok/s`), `0.82×` wall / `1.00×` GPU PP (`3,040.1 tok/s`); X1 T4 pending |
| **1× NVIDIA Tesla T4** · Linux Vulkan (`ash` `vulkan-fast`) | `hc4x` · **`Qwen3-4B-Instruct` `Q4_K_M`** (`2,664 MiB`, `F16` KV) | Warm (`S=113`) | **`958.4–967.2 tok/s`** (GPU `0.94 ms/tok`) | **`66.1 tok/s`** (GPU `14.21 ms/tok` = `70.4 tok/s`, `cpu_enc=0.73 ms`) | `a530cdb` baseline: **`1.08×` (+8% faster)** vs `llama.cpp` Vulkan Decode (`61.1 tok/s`), `0.56×` vs `llama.cpp` `NV_coopmat2` PP (`1,729.7 tok/s`); X1 T4 pending |
| **1× NVIDIA Tesla T4** · Kaggle Linux Vulkan (`wgpu`) | `hc4j` (Java 25) · `Qwen2.5-1.5B-Instruct` FP16 (`3,098 MiB` VRAM) | Short (`S=39`) / Long (`S=126`) | `236.55` / `431.66 tok/s` | **`39.15`** / **`38.65 tok/s`** | `+50–51%` faster Decode than uncompiled eager HF PyTorch CUDA FP16 (`26.10` / `25.60 tok/s`) |
| **Intel UHD Graphics 620** · Windows Vulkan (`ash` `vulkan-fast`) | `hc4x.exe` · **`SmolLM2-135M-Instruct`** (`301 MiB`, `F16` KV) | Warm (`--warmup --profile`) | **`213.6–234.8 tok/s`** | **`43.1 tok/s`** (`21.72 ms/tok` GPU) | `1.81×` faster Decode than earlier `wgpu` baseline (`23.8 tok/s`); `dp4a=true`, `coopmat=false` |
| **Intel UHD Graphics 620** · Windows DX12 (`wgpu`) | Rust `hc4x-llm` / `hc4x.exe` · `Qwen2.5-0.5B-Instruct` FP16 (`1,027 MiB`) | Interactive / Warm | `14.19 tok/s` | `15.63 tok/s` (`12.7 tok/s` CLI) | Portable `wgpu` fallback (`shader_f16=false`) |

---

## Most Wanted Community Submissions

We actively welcome PRs adding verified rows from:
- **Discrete NVIDIA GPUs:** RTX 3090 / 4090 / 5090 (single-GPU `coopmat_gemm_q4k` & dual-GPU NVLink / PCIe Vulkan P2P).
- **AMD RDNA3 / RDNA4 GPUs:** RX 7900 XTX / RX 9070 XT (Linux RADV `dma_buf` + `VK_KHR_cooperative_matrix` & Windows Vulkan).
- **Intel Arc Discrete GPUs:** Arc B580 / A770 (`subgroups=true`, `shader_f16=true`, cooperative matrix support).
- **Apple Silicon:** M1 / M2 / M3 / M4 unified-memory Metal measurements (`hc4x bench`).
- **Heterogeneous Hybrid Laptops / Workstations:** Mixed dGPU + iGPU + CPU configs reporting `reclaimedGpus=1` from `hc4x bench --include-cpu`.
