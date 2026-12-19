# Changelog

All notable changes to **hc4x** (`CH-Abhinav/HC4X`, including the `hc4rs` Rust core, `hc4x` CLI, `hc4x-llm` inference runtime, `hc4j` Java 25 SDK, and `hc4py` Python SDK) are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added
- `DType::BF16` packed bfloat16 tensors across `hc4rs`, the C ABI (`HC4J_DTYPE_BF16`, `dispatch_cast_f32_to_bf16`, `dispatch_cast_bf16_to_f32`, `dispatch_copy_packed`), `hc4j` (`DType.bf16`, `Tensor.fromBFloatBits`, `toBFloatBitsArray`), and `hc4py` bindings, with round-to-nearest-even `f32 -> bf16` casts.
- BF16 model weights (`--dtype bf16`) for HF safetensors and BF16 GGUF tensors on the `wgpu` `LlmRunner`.
- Packed BF16 KV caches (`--kv-dtype bf16`) on both `LlmRunner` and `VulkanFastRunner`, including the fused RoPE+KV append, FlashPrefill, decode attention, and pre-recorded decode-graph (`*_dyn`) pipelines.

---

## [0.1.0] — Unreleased

First unified release of the `hc4x` heterogeneous GPU compute, bare-metal Vulkan LLM engine, Vulkan P2P collective, exact scheduling, and multi-language SDK ecosystem.

### Core Rust Engine (`hc4rs`), Bare-Metal `vulkan_fast` & 3-Tier Memory Manager
- Added bare-metal `ash 0.38` direct-compute Vulkan engine (`vulkan_fast`: `device.rs`, `memory.rs`, `pipeline.rs`, `shaders.rs`, `shaders_ops.rs`, `coopmat.rs`) with single-`VkCommandBuffer` execution, static pre-bound descriptor pools, `64 B` push constants, pipeline/descriptor-set bind deduplication, and `FAST_QUERY_POOL_SIZE = 4096` `VkQueryPool` GPU stage profiling.
- Added SPIR-V 1.6 `OpSDot` (`dp4a`) quantized Decode GEMV (`Q8_1` × `Q4_K` `WG_SIZE=64, N_ROWS=4`, 16-lane `Q6_K` using `dot4I8Packed(0x01010101u, x)` without sign-extension hacks, `Q8_0`, `Q4_0`) plus `subgroupMax`/`subgroupAdd`/`subgroupShuffleXor` `quantize_q8_1` (`Q4_K` hit `156.8 GB/s` / `2.58×` vs F16 on Tesla T4).
- Added coalesced warp-cooperative online-softmax GQA Decode & FlashPrefill attention (`FixedWave32`, `DynamicSubgroup`, `PortableFallback`), `vec4<f32>` + `subgroupAdd` `rms_norm` / `residual_rms_norm`, and vectorized `vec4<u32>` `dequant_to_f16`.
- Added pure-Rust zero-`glslang` SPIR-V 1.6 `VK_KHR_cooperative_matrix` (`16×16×16` FP16→FP32) Tensor Core prefill kernels (`BM=64, BN=128, BK=32`, packed-`u32` SMEM `stride=20 u32s`, direct global `OpCooperativeMatrixStoreKHR` interior epilogue): double-buffered `build_coopmat_gemm_f16_spv` (`31.0 KiB` SMEM) and fused `build_coopmat_gemm_q4k_spv` reading `Q4_K` super-blocks directly into `sh_b` (`16.0 KiB` SMEM, `5.1×` Prefill speedup on Tesla T4).
- Added lock-free `wgpu 30.0.0` command streaming (`CommandStream`, `Recorder`, `BatchGuard`) sharing persistent compute passes (`MAX_BATCH_PASSES = 1024`, `256 KiB` uniform ring, deferred `PendingClear`, epoch tracking) across Vulkan, Direct3D 12, Metal, and Mesa Lavapipe.
- Added adapter ranking (`DiscreteGpu > IntegratedGpu > VirtualGpu > Other > Cpu`; DX12 preferred over Vulkan on Windows, plus `HC4J_BACKEND`, `HC4J_ADAPTER`, and WDDM `for_resource_creation = Some(90)` paging guard).
- Added 3-tier memory manager (`VRAM -> Host RAM -> auto-deleting Disk spill`) with lock-free atomic `Budget` enforcement, dual `BTreeMap` LRU eviction, `BTreeMap`/`BTreeSet` best-fit slab sub-allocator with epoch quarantine, `on_driver_oom` clamping, `2 x 32 MiB` `ReadbackRing`, and out-of-core streaming for contiguous elementwise ops, `fusion`, and 2-D `f32` `matmul`.
- Added portable WGSL kernel families (`elementwise`/`math`, `fusion` SSA `vec4<f32>` compiler, `linalg`, `nn`, `reduce`) validated via `naga 30.0.0` at build & test time with D3D12 FXC workarounds (`zero_initialize_workgroup_memory: false`, GELU `[-10, 10]` clamp).

### Quantization (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`), Portable `f16` & GGUF v2/v3 Reader
- Added packed IEEE-754 `f16` support via `unpack2x16float` / `pack2x16float` inside WGSL 1.0 (works even on GPUs reporting `shader_f16=false`).
- Added `QuantizedTensor` (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) with fused dequant-in-registers GEMV/GEMM (`dispatch_matmul_f32_quant`), fused quantized embedding gather (`dispatch_embedding_quant`), and full tensor dequantizer (`dispatch_dequantize_f32`).
- Added GGUF v2/v3 reader and GGUF v3 writer (`hc4rs::io::gguf`) alongside `F32`/`F16`/`BF16` tensor conversion.

### Multi-GPU Vulkan P2P Collectives & Exact Zero-Parameter Optimizer
- Added raw Vulkan 1.2 (`ash 0.38`) collective transport with 3-tier probing: Tier 1 (`OPAQUE_FD` / `VK_EXT_external_memory_dma_buf` / `OPAQUE_WIN32`), Tier 1.5 (`VK_EXT_external_memory_host` with `2 MiB` Linux hugepages or `VirtualAlloc`), and persistent double-buffered Tier 2 host staging (`probe_latency_us` using timeline semaphores; `wgpu` fallback on macOS).
- Added live sentinel payload corruption checks (`-1.0` pre-clear + head/tail sentinel verification) automatically rejecting silent broken P2P driver imports (verified on Kaggle 2× Tesla T4).
- Added dual-queue continuous spin-wait Ring AllReduce (`hc4j_collective_allreduce_sum[_subset]`), hierarchical multi-island AllReduce, `gemm_bias_act` (with build-time SPIR-V `reg64`/`reg128`), `split_kv_attn`, `elem_mul`, `HC4J_TOPO_V5` disk topology cache, and `AVX2+FMA+F16C` CPU kernels (`hc4j_cpu_*`).
- Implemented Exact Theorems 1–4 planner (`ring_tsp`, `mst_islands`, `convex_spill`, `role_planner`) supporting `O(N^2 2^N)` bottleneck-TSP, zero-parameter MST islands, 3-tier spill LP with explicit Host CPU worker (`rank = -1`), and Zero-Waste Split-KV straggler reclamation.

### Native Rust LLM Engine (`hc4x-llm`) & Standalone `hc4x` CLI
- Added `VulkanFastRunner` (`vulkan_runner.rs`) with `F16` / `F32` KV-cache, fused cross-layer `RESIDUAL_RMS_NORM_VEC4`, barrier coalescing, and 4-byte greedy GPU argmax — hitting `llama.cpp` Vulkan parity on `Qwen2.5-1.5B-Q4_K_M` (`138.2 tok/s`) and `1.12×` faster Decode on `Qwen3-4B-Q4_K_M` (`64.5` vs `57.6 tok/s`) on Tesla T4.
- Added `DistributedRuntime` (`distributed.rs`) wiring persistent zero-reupload `PersistentSplitKv` + super-block-aligned `DistributedTpMlp` (`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`/`F16`/`F32`).
- Added `UnifiedLlmRunner` + portable `wgpu` `LlmRunner` supporting `Llama`, `Qwen2`, `Qwen3`, `Mistral`, and `Gemma` (2/3/4), GGUF & HF Safetensors loaders, BPE/SentencePiece tokenizers, sampler, 16-token CoopMat warmup, and chat templates (`ChatMl`, `Llama3`, `Gemma`, `Mistral`, `Raw`).
- Added `hc4x` CLI (`hc4x-cli`) with `info`, `run` (`--backend`, `--kv-dtype`, `--warmup`, `--profile`, `--distributed`, `hf://` OS `curl` downloader with resume), `serve` (OpenAI-compatible `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` JSON + SSE), and `bench` (`--quick`, `--json`, `--include-cpu`, `--model`, `Vulkan-Fast` GEMV & CoopMat rows).

### Java 25 Flagship SDK (`hc4j`) & Examples / Benchmarks
- Delivered strict JPMS (`requires java.base`) Java 25 SDK over Panama Foreign Function & Memory API (`112/116` C symbols bound) with 5-stage SHA-256-verified `NativeLoader`, atomic ref-counted `VramHandle`, `GpuScope`, `GpuBatch`, `Tensor` (rank-8 views, slices, broadcasting), `QuantizedTensor`, `FusedExpr`, `DistributedExecutor`, `DistributedMlpSession`, and `SplitKvSession`.
- Added `:examples` (`LlamaRunner` + mmap `SafetensorsReader`) and `:benchmarks` (21 JMH microbenchmarks across 25 parameterized cases).

### Thin Python SDK (`hc4py`) & C99 ABI (`hc4x.h`, 116 Symbols)
- Stabilized panic-guarded `native/ffi` (`hc4x-ffi`) & `native/include/hc4x.h` exposing `116` C functions and `13` `#[repr(C)]` structs (`MemStats`, `EngineStats`, `AdapterInfoC`, `LinkInfo`, `DeviceProfileC`, `IslandHeaderC`, `HostCpuProfileC`, `WorkloadSpecC`, `ShardAllocationC`, `WorkloadPlanHeaderC`, `SplitKvSpecC`, `SplitKvAssignmentC`, `RolePlanHeaderC`).
- Added zero-required-dependency Python 3.10+ `ctypes` SDK (`hc4py`) binding all `116` symbols and `13` structs with optional zero-copy NumPy bridge and custom PEP 427 wheel builder (`scripts/build_hc4py_wheel.py`).

### Cross-OS CI/CD & Prebuilt Distribution Packaging
- Configured `.github/workflows/ci.yml` (3-OS MSRV 1.88 + `-D warnings` Clippy, full Linux Lavapipe end-to-end GPU test stack, Windows/macOS cross-OS builds, strict JPMS checks, installer dry-runs) and `.github/workflows/release.yml` (5-platform release artifacts, PyPI, `crates.io`, and Maven Central Portal automation).
- Rebranded repository URLs and release metadata to `CH-Abhinav/HC4X` while keeping binary/package/module identifiers (`hc4j`, `hc4rs`, `hc4py`, `hc4x`) 100% backwards-compatible.
- Verified suite: `464` tests passing (`239` Rust + `209` Java + `16` Python) with `0` warnings.

---

## [0.0.1] — 2026-08-02

- Initial proof-of-concept: WGSL trigonometric kernels bound into Java Panama FFM over `wgpu`.
