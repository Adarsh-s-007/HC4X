# How `hc4x` Works: A 5-Minute Tour

**`hc4x`** is a zero-CUDA GPU compute stack written in safe Rust that powers a standalone LLM binary (`hc4x`), a Rust crate (`hc4rs`), a `java.base`-only Java 25 SDK (`hc4j`), and a lightweight Python SDK (`hc4py`).

---

## 1. Dual-Path Engine: Bare-Metal `ash` + Portable `wgpu` Fallback

One GPU API cannot be optimal for every workload. General tensor ops need broad portability (Vulkan, Metal, DX12) and automatic memory spilling, while LLM token generation needs near-zero CPU encoding overhead and direct access to hardware integer dot products (`OpSDot`) and Tensor Cores (`VK_KHR_cooperative_matrix`).

```mermaid
flowchart LR
    API["hc4x CLI / hc4rs / hc4j / hc4py"] --> Dispatch{"Execution Mode"}
    Dispatch -->|"Single-GPU LLM<br/>(Linux / Windows Vulkan)"| VF["Bare-Metal ash (vulkan_fast)<br/>Single-VkCommandBuffer · Static Descriptors<br/>OpSDot dp4a GEMV + CoopMat Q4_K Prefill"]
    Dispatch -->|"Multi-GPU Collectives"| VP2P["Bare-Metal ash (Vulkan P2P)<br/>Tier 1 dma_buf/WIN32 · Tier 1.5 HOST_DMA<br/>Tier 2 Staged + Dual-Queue Ring"]
    Dispatch -->|"macOS Metal · DX12 · General Ops"| WGPU["Portable Engine (wgpu 30 / naga 30)<br/>3-Tier VRAM->RAM->Disk Spilling<br/>FusedExpr DAG · Exact Theorems 1-4"]
```

- On Linux and Windows Vulkan GPUs, **`vulkan_fast`** bypasses driver/HAL abstractions during LLM inference: every layer's descriptor sets are bound once at model load time and recorded into one reusable `VkCommandBuffer` with `vkCmdPushConstants`.
- On Apple Silicon (Metal), DX12, or unsupported model/distributed paths, `hc4x` falls back cleanly to **`wgpu 30`** WGSL compute kernels with zero manual config.

---

## 2. Never-OOM 3-Tier Memory (`VRAM -> Host RAM -> Disk`)

General `Tensor` allocations (`hc4rs`, `hc4j`, `hc4py`) use a lock-free atomic budget allocator (`native/core/src/memory/`) across three tiers:

```mermaid
flowchart LR
    VRAM["Tier 0: GPU VRAM<br/>(Best-Fit Slab + Epoch Quarantine)"] -->|"Pressure / Evict LRU"| RAM["Tier 1: Host System RAM<br/>(HC4J_HOST_BUDGET_MB)"]
    RAM -->|"Pressure / Evict LRU"| DISK["Tier 2: Temporary Disk Spill<br/>(HC4J_SPILL_DIR, auto-deleted on drop)"]
```

- Small buffers reuse sub-allocated best-fit slabs with epoch quarantine so GPU command submission lifetimes stay memory-safe without stalling on every `free`.
- Contiguous elementwise, unary, binary, `where`, and matmul kernels automatically tile across `max_storage_buffer_binding_size` and stream out-of-core chunks through ring staging buffers when operands reside in Host RAM or on Disk.

---

## 3. `dp4a` Decode & Pure-Rust `VK_KHR_cooperative_matrix` Tensor Cores

Rather than requiring `glslang`, `nvcc`, or C++ build toolchains at runtime, `hc4x` emits SPIR-V 1.6 bytecode directly in pure Rust (`native/core/src/vulkan_fast/coopmat.rs` + WGSL/naga pipelines in `shaders.rs`/`shaders_ops.rs`):

- **Autoregressive Decode (`M = 1`):** Activations are dynamically quantized on-GPU to `Q8_1` (`quantize_q8_1`), then multiplied against packed `Q4_K` / `Q6_K` / `Q8_0` / `Q4_0` weights using 1-instruction `OpSDot` (`dp4a`) integer inner products — reaching up to `189.8 GB/s` on `Q4_K` (`3.07x` faster than `F16` on Tesla T4).
- **Attention & Norms:** `gqa_decode_attn` uses coalesced warp-per-token `K`/`V` reads with optional packed `F16` or `BF16` KV caches, plus a single-barrier warp reduction; `rms_norm` / `residual_rms_norm` vectorize `vec4<f32>` loads with `subgroupAdd`.
- **Prompt Prefill (`M >= 16`):** When `VK_KHR_cooperative_matrix` (`16x16x16` FP16->FP32) is present, `coopmat_gemm_q4k` loads packed `Q4_K` super-blocks straight from VRAM, unpacks in registers into padded shared memory `sh_b`, and feeds Tensor Cores directly without allocating an intermediate F16 weight buffer in VRAM (5.1x faster Prefill on Tesla T4).

---

## 4. Exact Convex Optimizer + Split-KV Straggler Reclamation

Heterogeneous workstations (fast dGPU + slower iGPU + Host CPU) break naive equal-split sharding because the slowest device stalls every AllReduce barrier. `hc4x`'s optimizer solves this mathematically with zero magic tuning knobs:

1. **Theorem 1 & 2 (Topology Graph):** Discovers interconnect tiers (`dma_buf` / `OPAQUE_WIN32` / `HOST_SHARED_DMA` / staged) gated by live sentinel reads, finds the bottleneck-optimal ring order ($O(N^2 2^N)$ Held-Karp DP), and builds an MST fast-island hierarchy for parallel intra-island transfers.
2. **Theorem 3 (Convex Sharding):** Water-fills compute units proportionally to speed and communication latency, accounting for 3-tier spill penalties and an explicit Host CPU worker (`AVX2 + FMA + F16C` / lock-free `WorkerPool`).
3. **Theorem 4 (Zero-Waste Split-KV Reclamation):** Pruned slower GPUs with zero Tensor-Parallel MLP units are automatically reclaimed as KV-cache attention workers (`PersistentSplitKv` / `SplitKvSession`), executing online softmax locally and merging partials losslessly (`merge_split_kv_f32`).

---

## 5. One C99 ABI Powering CLI, Rust, Java 25, and Python

`native/ffi` (`hc4x-ffi`) exposes **119 panic-guarded C99 functions** and **13 structs** in `native/include/hc4x.h`:

- **`hc4rs` / `hc4x-llm` / `hc4x`**: Native safe Rust crates & standalone executable — zero JVM or Python needed.
- **`hc4j` (Java 25)**: Strictly `java.base`-only JPMS module binding `hc4x-ffi` directly via Java 25 Panama Foreign Function & Memory (`MemorySegment`, `Arena`, `NativeCleaner`).
- **`hc4py` (Python 3.10+)**: Thin `ctypes` wrapper binding all 119 prototypes with zero-copy NumPy pointer interop.
