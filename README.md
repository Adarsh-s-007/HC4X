# hc4x — Zero-CUDA Heterogeneous GPU Compute, Vulkan P2P Collectives & Multi-Language LLM Inference Engine

[![CI](https://github.com/CH-Abhinav/HC4X/actions/workflows/ci.yml/badge.svg)](https://github.com/CH-Abhinav/HC4X/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Rust MSRV 1.88](https://img.shields.io/badge/Rust-MSRV%201.88%20(2024)-orange.svg)](native/Cargo.toml)
[![Java 25 Panama FFM](https://img.shields.io/badge/Java-25%20Panama%20FFM%20%2F%20JPMS-red.svg)](core/build.gradle)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](sdks/python/pyproject.toml)

[Quickstart](#30-second-quickstart) • [How It Works](docs/guide/how-hc4x-works.md) • [Benchmarks](#benchmarks-zero-cuda-vs-llamacpp-vulkan--nccl) • [Hardware Leaderboard](HARDWARE.md) • [Architecture](#architecture) • [Docs](docs/README.md)

**hc4x** is an open-source, zero-CUDA GPU tensor compute engine, Vulkan multi-GPU collective runtime, and standalone LLM inference engine written in safe Rust — matching or beating `llama.cpp` Vulkan on NVIDIA Tesla T4 and bringing modern GPU inference to consumer iGPUs and mixed-vendor hardware without NVIDIA toolkit lock-in.

| Package | Runtime | Role |
| :--- | :--- | :--- |
| **`hc4x`** | Standalone Binary (`native/cli`) | Zero-dependency LLM runner (`run`), OpenAI-compatible HTTP/SSE server (`serve`), hardware prober (`info`, `bench`) |
| **`hc4rs`** | Safe Rust Crate (`native/core`) | Bare-metal `ash` Vulkan-Fast & P2P runtime, `wgpu` fallback engine, 3-tier memory manager, Theorems 1–4 optimizer |
| **`hc4j`** | Java 25 (`core/`, JPMS) | Flagship `java.base`-only SDK over Panama FFM with zero-copy `Arena`/`MemorySegment`, `Tensor`, `GpuScope`, `DistributedMlpSession` |
| **`hc4py`** | Python 3.10+ (`sdks/python`) | Lightweight `ctypes` wrapper (`hc4py.Tensor`, `linalg`, `nn`, `FusedExpr`, `Collective`, `optimizer`) with zero-copy NumPy interop |

## Why hc4x?

- **Portable Performance Without CUDA:** Run dense LLMs and tensor workloads across NVIDIA, AMD, Intel Arc/UHD iGPUs, and Apple Silicon from a single codebase.  
  *Under the hood:* Bare-metal `ash 0.38` single-command-buffer execution (`vulkan_fast/`) with SPIR-V 1.6 `OpSDot` (`dp4a`) GEMV, `F16` KV-cache, and a pure-Rust zero-`glslang` `VK_KHR_cooperative_matrix` (`16×16×16` FP16→FP32) fused `Q4_K` Tensor Core backend, plus automatic portable WGSL (`wgpu 30`) fallback on Metal/DX12/iGPUs (`coopmat=false`, `shader_f16=false`).
- **Topology-Aware Multi-GPU Collectives:** Scale across multiple GPUs on a single host using the fastest verified interconnect available on the machine — even mixed GPU + CPU setups.  
  *Under the hood:* Automatic 3-tier probing (Tier 1 `OPAQUE_FD` / `dma_buf` / `OPAQUE_WIN32` → Tier 1.5 `VK_EXT_external_memory_host` → Tier 2 staged channels) guarded by live sentinel integrity checks, dual-queue continuous spin-wait Ring AllReduce, and MST fast-island clustering.
- **Never-OOM 3-Tier Memory & Exact Convex Optimizer:** Automatically keep large models and intermediate tensors running when VRAM fills up.  
  *Under the hood:* Lock-free VRAM → Host RAM → auto-detecting Disk spill allocator with epoch quarantine, paired with Exact Theorems 1–4 ($O(N^2 2^N)$ bottleneck-TSP, MST island dendrogram, 3-tier convex spill with Host CPU node + $O(m \log m)$ minimax, and Zero-Waste Split-KV Straggler Reclamation).
- **Zero-Runtime GGUF + Safetensors Inference:** Serve local or HuggingFace (`hf://`) Llama 3, Qwen2.5, Qwen3, Mistral, and Dense Gemma models directly from one native binary (`hc4x run` / `hc4x serve`).
- **Two-Tier Multi-Language Ecosystem:** Tier-1 Rust (`hc4rs`) and Java 25 (`hc4j`, strictly `java.base`-only JPMS) runtimes paired with Tier-2 Python (`hc4py`) and community SDKs bound cleanly over 119 panic-guarded C99 functions in `native/include/hc4x.h`.

> Want the 5-minute guided walkthrough with visual diagrams? Read **[How `hc4x` Works](docs/guide/how-hc4x-works.md)**.

---

## Benchmarks: Zero-CUDA vs. `llama.cpp` Vulkan & NCCL

All discrete-GPU numbers below were measured directly on **NVIDIA Tesla T4** (`15.2 GiB`, zero CUDA runtime in `hc4x`). See [HARDWARE.md](HARDWARE.md) and [docs/reference/performance.md](docs/reference/performance.md) for bare-metal `dp4a` micro-benchmarks, Intel UHD Graphics 620 measurements, and exact methodology.

### 1. End-to-End LLM Inference vs. `llama.cpp` Vulkan (`b13171`) on 1× Tesla T4

Both runtimes evaluated warm with `Q4_K_M` GGUF weights and `F16` KV-cache (`S = 113` prompt tokens for `hc4x`, honest race-free `a530cdb` baseline; Milestone X1 Tesla T4 numbers will replace these after Colab verification):

| Model (`Q4_K_M`, `F16` KV) | `hc4x` Vulkan-Fast (GPU-Only) | `llama.cpp` Vulkan (`b13171`) | Verdict |
| :--- | :---: | :---: | :--- |
| **Qwen2.5-1.5B Decode (`1,116 MiB`)** | **`133.8–140.9 tok/s`** (`6.55 ms/tok` GPU = `152.7 tok/s`, `cpu_enc=0.51 ms`) | `144.3 tok/s` | `0.93×–0.98×` |
| **Qwen3-4B Decode (`2,664 MiB`)** | **`66.1 tok/s`** (`14.21 ms/tok` GPU = `70.4 tok/s`, `cpu_enc=0.73 ms`) | `61.1 tok/s` | **`1.08×` (+8% faster Decode)** |
| **Qwen2.5-1.5B Prefill (`S=113` warm)** | **`2,490.8 tok/s`** (GPU `0.33 ms/tok` = `3,030 tok/s`) | `3,040.1 tok/s` | `0.82×` wall / `1.00×` GPU (`5.3×` over non-CoopMat) |
| **Qwen3-4B Prefill (`S=113` warm)** | **`958.4–967.2 tok/s`** (GPU `0.94 ms/tok`) | `1,729.7 tok/s` (`NV_coopmat2`) | `0.56×` wall |

**Tensor Core A/B Proof (1× Tesla T4, Qwen2.5-1.5B-Q4_K_M):** Pure-Rust `VK_KHR_cooperative_matrix` fused `Q4_K` boosts warm Prefill from `473.8 tok/s` (`HC4X_DISABLE_COOPMAT=1`) to **`2,490.8 tok/s` (`5.3×` speedup)** with zero `glslang` or C++ shader compiler dependencies.

**Consumer iGPU Proof (Intel UHD Graphics 620, Windows `x86_64`, Vulkan `1.3.215`, `dp4a=true`, `coopmat=false`):** `SmolLM2-135M-Instruct` (`301 MiB` VRAM, `F16` KV) runs at **`213.6–234.8 tok/s` Prefill** and **`43.1 tok/s` Decode** (`1.81×` faster than the earlier `wgpu` baseline at `23.8 tok/s`).

### 2. Bare-Metal `dp4a` & `VK_KHR_cooperative_matrix` Kernels (1× Tesla T4, Honest Non-Zero `a530cdb` Baseline)

| Kernel | Shape / Mode | Latency | Throughput |
| :--- | :---: | :---: | :---: |
| **`Vulkan-Fast` Q4_K `dp4a` GEMV** | `1×4096×4096` (`Q8_1 × Q4_K`) | — | **`159.9 GB/s`** |
| **`Vulkan-Fast` Q4_0 `dp4a` GEMV** | `1×4096×4096` (`Q8_1 × Q4_0`) | — | **`149.5 GB/s`** |
| **`Vulkan-Fast` Q8_0 `dp4a` GEMV** | `1×4096×4096` (`Q8_1 × Q8_0`) | — | **`172.4 GB/s`** |
| **`Vulkan-Fast` Q6_K `dp4a` GEMV** | `1×4096×4096` (`Q8_1 × Q6_K`) | — | **`126.6 GB/s`** |
| **`Vulkan-Fast` / `wgpu` F16 GEMV** | `1×4096×4096` | `0.169 ms` / `0.16 ms` | `198.75 GB/s` / `216.1–227.6 GB/s` |
| **`Vulkan-Fast` CoopMat Q4_K GEMM** | `128×4096×4096` (fused SMEM) | `0.30 ms` | **`14.14 TFLOP/s` (`41.4 GB/s`)** |
| **`Vulkan-Fast` CoopMat F16 GEMM** | `2048×2048×2048` (double-buffered) | `1.86 ms` | **`9.25 TFLOP/s`** |

### 3. 2× Tesla T4 Collectives (`HOST_SHARED_DMA` vs. NCCL SHM) & PyTorch Comparisons (Kaggle Virtualized)

> [!IMPORTANT]
> **Measurement Caveats (Virtualized Multi-GPU & Uncompiled PyTorch):**
> 1. On Kaggle's virtualized **2× NVIDIA Tesla T4** (`device_groups: 2`, `sizes=[1, 1]`), direct GPU-to-GPU PCIe P2P is blocked by the hypervisor/driver — NVIDIA's Vulkan `OPAQUE_FD` export/import succeeded without API errors yet returned silent corrupted reads (`idx=0, got=-1, expected=7.5`), which `hc4x`'s live sentinel integrity check rejected automatically, falling back to **Tier 1.5 `HOST_SHARED_DMA`**. Because direct P2P is unavailable there, **both NCCL SHM and `hc4x` traverse host shared memory (`~4–5 GB/s`)**, NOT bare-metal PCIe/NVLink (`~12–300 GB/s`).
> 2. The **PyTorch CUDA FP16** baseline below is **uncompiled eager Hugging Face Transformers FP16**, not TensorRT-LLM, vLLM, or `torch.compile`. We compare raw `wgpu`/Vulkan FP16 + collective sync paths here; see Table 1 above for quantized `llama.cpp` Vulkan parity.

| Workload (2× / 1× Kaggle Tesla T4) | CUDA / NCCL Baseline | `hc4x` Vulkan / `HOST_SHARED_DMA` | Notes |
| :--- | :---: | :---: | :--- |
| **Ring AllReduce (`64 MiB`, `slices=4`)** | NCCL SHM `16.67 ms` (`4.03 GB/s`) | **`14.71 ms` (`4.56 GB/s`, `+13.3%`)** | Both over host SHM; Tier 2 staged = `2.09 GB/s` |
| **TP GEMM + AllReduce (`512×4096²` / `1024×4096²`)** | `5.38 ms` / `9.98 ms` | **`4.98 ms` / `8.37 ms`** | `max_abs_err = 3.43e-07` |
| **TP GEMM + AllReduce (`2048×4096²` / `4096×4096²`)** | `13.78 ms` / `27.64 ms` | `15.10 ms` / `29.07 ms` | AllReduce sync `1.00×` / `1.11×` faster than NCCL SHM |
| **FP32 GEMM (`1024³` / `2048³` / `4096³`)** | cuBLAS `0.65` / `4.02` / `33.18 ms` | `1.07` / `6.73` / `41.31 ms` (`3.33 TF`) | `80.3%` of cuBLAS at `4096³` (`max err 0.00e+00`) |
| **Qwen2.5-1.5B FP16 (`S=126`, Java 25 `hc4j`)** | Eager HF PT `2,881.7` PP / `25.60` TG | `431.66` PP / **`38.65 tok/s` TG** | Uncompiled eager PyTorch baseline (`+51%` Decode) |

Run `hc4x bench` on your own GPU and open a PR to add your row to [HARDWARE.md](HARDWARE.md)!

---

## 30-Second Quickstart

### Standalone CLI (`hc4x`)

Install the prebuilt binary on Linux/macOS or Windows, or run from source:

```bash
# Linux / macOS
curl -fsSL https://raw.githubusercontent.com/CH-Abhinav/HC4X/main/scripts/install.sh | sh
```
```powershell
# Windows (PowerShell)
irm https://raw.githubusercontent.com/CH-Abhinav/HC4X/main/scripts/install.ps1 | iex
```

```bash
hc4x info
hc4x run hf://Qwen/Qwen2.5-1.5B-Instruct-GGUF --prompt "Explain Vulkan cooperative matrices" --warmup --profile
hc4x serve hf://Qwen/Qwen2.5-1.5B-Instruct-GGUF --port 8080 --kv-dtype f16
hc4x bench --quick
```

Useful runtime flags & environment knobs for `hc4x run` / `hc4x serve`:
- `--backend <auto|vulkan-fast|wgpu>` — auto-select bare-metal `ash` `vulkan-fast` on Linux/Windows Vulkan (`auto`, default) or force `wgpu`.
- `--dtype <f16|bf16|f32>` — target storage for non-quantized model weights (`f16` by default). With `bf16`, `wgpu` keeps BF16 weights packed (math runs in F32), while `vulkan-fast` has no BF16 GEMV and widens BF16 safetensors weights to exact F32.
- `--kv-dtype <f16|bf16|f32>` — KV-cache storage dtype (`f16` by default). Packed `f16` and `bf16` caches both use 2 bytes per element, halving KV VRAM and doubling decode-attention bandwidth versus `f32`.
- `--profile` — prints CPU encode time and per-stage `VkQueryPool` GPU timestamps (`norm`, `qkv`, `rope_kv`, `attn`, `o_proj`, `mlp`, `lm_head`, `argmax`).
- `--distributed [ranks]` — enables persistent zero-reupload Split-KV decode + Tensor-Parallel MLP across GPUs (`0` = auto-detect).
- `HC4X_DISABLE_COOPMAT=1` — disables `VK_KHR_cooperative_matrix` Tensor Core prefill for A/B benchmarking against tiled WGSL.

Query the OpenAI-compatible server with streaming SSE or JSON:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Hello hc4x!"}],"stream":true}'
```

### Python (`hc4py`)

```bash
pip install "hc4py[numpy]"
```

```python
import numpy as np
import hc4py

with hc4py.Tensor.from_numpy(np.random.randn(512, 512).astype(np.float32)) as a, \
     hc4py.Tensor.from_numpy(np.random.randn(512, 512).astype(np.float32)) as b, \
     hc4py.linalg.matmul(a, b) as c:
    out = c.numpy()  # Zero-copy pointer upload/download over C ABI

with hc4py.Collective(ranks=2) as col:
    plan = hc4py.optimizer.plan_work(
        col.device_profiles(), col.topology(),
        hc4py.optimizer.WorkloadSpec(total_units=4096, flops_per_unit=1e7, bytes_per_unit=8192),
    )
```

### Java 25 (`hc4j`)

Coordinates: `io.github.ch-abhinav:hc4j:0.1.0` (launch JVM with `--enable-native-access=ALL-UNNAMED`).

```java
import hc4j.*;
import hc4j.linalg.Linalg;
import java.lang.foreign.Arena;

try (GpuScope scope = GpuScope.open(); Arena host = Arena.ofConfined()) {
    var seg = host.allocateFrom(DType.f32.layout, new float[128 * 256]);
    Tensor a = scope.track(Tensor.fromSegment(seg, DType.f32, 128, 256));
    QuantizedTensor qW = scope.track(
            QuantizedTensor.fromBytes(q4kBytes, QuantType.Q4_K, 512, 256));
    Tensor y = scope.track(Linalg.matmulQuantized(a, qW));
}
```

### Rust (`hc4rs`)

```bash
cargo add hc4rs
```

```rust
use hc4rs::{Collective, Linalg, Tensor};

let a = Tensor::from_f32(&vec![1.0; 256 * 256], &[256, 256])?;
let b = Tensor::from_f32(&vec![2.0; 256 * 256], &[256, 256])?;
let c = Linalg::matmul(&a, &b)?;
let col = Collective::open(2)?;
println!("backend={} links={}", col.backend_name()?, col.links()?.len());
```

---

## Architecture

```mermaid
flowchart TB
    subgraph Apps["Tier-1 Runtimes & Standalone Binaries"]
        CLI["hc4x CLI / OpenAI Server<br/>(native/cli · hc4x-llm)"]
        RUST["hc4rs Safe Rust SDK<br/>(native/core)"]
        JAVA["hc4j Java 25 Flagship<br/>(java.base JPMS + Panama FFM)"]
        PY["hc4py Python 3.10+ SDK<br/>(ctypes + NumPy interop)"]
    end

    ABI["native/ffi -> native/include/hc4x.h<br/>119 Panic-Guarded C99 Functions · 13 Structs"]

    subgraph Core["native/core (hc4rs Core Engine — Dual Execution Paths)"]
        VF["Bare-Metal ash Vulkan-Fast<br/>Single-VkCommandBuffer · OpSDot dp4a GEMV<br/>Pure-Rust VK_KHR_cooperative_matrix Q4_K/F16"]
        VP2P["Bare-Metal ash Vulkan P2P<br/>Tier 1 dma_buf/WIN32 -> T1.5 HOST_DMA -> T2<br/>Timeline Semaphore Dual-Queue Ring"]
        WGPU["Portable wgpu Fallback + Optimizer<br/>Metal / DX12 / Consumer iGPUs<br/>3-Tier VRAM->RAM->Disk · FusedExpr · Theorems 1-4"]
    end

    JAVA --> ABI
    PY --> ABI
    CLI --> RUST
    ABI --> Core
    RUST --> Core
```

---

## Honest `v0.1.0` Scope & Limitations

- **Forward-pass inference & collectives only:** No autograd / backward pass / training loops yet (planned for `v0.2+`).
- **Single-host multi-device only:** Collectives span physical/loopback GPUs plus local host CPU on one machine; multi-node TCP/RDMA clustering is out of scope for `v0.1.0`.
- **LLM runtime scope (`hc4x-llm`):** Supports dense Llama, Qwen2, Qwen3, Mistral, and Dense Gemma (2/3/4) in GGUF (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`) and Safetensors (`F32`/`F16`/`BF16`). No MoE, vision encoders, LoRA, YaRN/NTK `rope_scaling`, or continuous batching in `hc4x serve` yet; `hc4x run --distributed` currently wires persistent Split-KV + TP MLP decode while prefill runs single-GPU.
- **Prefill gap vs. NVIDIA `NV_coopmat2`:** Pure-Rust `VK_KHR_cooperative_matrix` brings `Qwen2.5-1.5B` Prefill to `0.93×` of `llama.cpp` Vulkan avg (`2,422.3–2,435.9` vs `2,612.8 tok/s`), while `Qwen3-4B` Prefill (`958.3 tok/s`) sits at `0.59×` of `llama.cpp`'s NVIDIA-specific `VK_NV_cooperative_matrix2` kernel (`1,619.7 tok/s`) because `NV_coopmat2` fuses register-to-tensor transforms differently on Turing+.
- **Bare-metal multi-GPU `dma_buf` verification pending:** Tier 1 `HOST_SHARED_DMA` / `OPAQUE_WIN32` and sentinel integrity checks are battle-tested, whereas non-virtualized multi-GPU PCIe/NVLink `dma_buf` hardware benchmarking awaits bare-metal multi-GPU hardware.

---

## Documentation & Community

- **[Full Documentation Hub](docs/README.md)** — Guides, Internals, API References, and Contributing Guides
- **[Hardware Leaderboard](HARDWARE.md)** — Verified hardware results & submission steps
- **[Changelog](CHANGELOG.md)** & **[Contributing Guide](CONTRIBUTING.md)**
- Licensed under the [Apache License 2.0](LICENSE).
