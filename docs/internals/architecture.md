# `hc4x` System Architecture

`hc4x` centralizes GPU memory management, WGSL/SPIR-V kernels, bare-metal Vulkan inference (`vulkan_fast`), Vulkan P2P collectives, exact heterogeneous scheduling, and native LLM inference inside a **4-crate Rust workspace** (`native/`), exposed through a panic-guarded C99 ABI (`native/include/hc4x.h`, 119 functions, 13 structs).

---

## 1. 4-Crate Rust Workspace (`native/`)

| Crate | Path | Type & Key Dependencies | Responsibility |
| :--- | :--- | :--- | :--- |
| **`hc4rs`** | [`native/core/`](../../native/core/) | Library (`edition = "2024"`, MSRV `1.88`); `wgpu 30.0.0`, `ash 0.38`, `pollster`, `bytemuck`, `naga 30.0.0` | Dual compute runtimes (`wgpu` + bare-metal `vulkan_fast`), 3-tier memory manager, WGSL/SPIR-V kernels, GGUF I/O, Vulkan P2P + `wgpu` collectives, CPU AVX2 kernels, Theorems 1–4 planner, safe Rust SDK |
| **`hc4x-ffi`** | [`native/ffi/`](../../native/ffi/) | `cdylib` -> `hc4j.dll` / `libhc4j.so` / `libhc4j.dylib` | `ffi_guard`-wrapped `#[unsafe(no_mangle)] extern "C"` surface implementing all 119 exports of `hc4x.h` |
| **`hc4x-llm`** | [`native/llm/`](../../native/llm/) | Library; depends strictly on `hc4rs` | Dual-backend transformer inference (`VulkanFastRunner` + portable `wgpu` `LlmRunner` + `DistributedRuntime`), `Llama`/`Qwen2`/`Qwen3`/`Mistral`/`Gemma`, GGUF & Safetensors loaders, BPE/SentencePiece tokenizers, F16/BF16/F32 KV caches, sampler, chat templates |
| **`hc4x-cli`** | [`native/cli/`](../../native/cli/) | Binary `hc4x`; depends on `hc4rs`, `hc4x-llm` | `info`, `run`, OpenAI HTTP `serve`, `bench` (including `Vulkan-Fast` GEMV & CoopMat rows), and `hf://` OS `curl` downloader |

---

## 2. Language Runtime Tiers

- **Tier 1 (Zero C-ABI Overhead / First-Class Runtimes):**
  - **Rust (`hc4rs`, `hc4x-llm`, `hc4x-cli`):** Native Rust ownership over `Tensor`, `Engine`, `VulkanFastDevice`, `UnifiedLlmRunner`, `Collective`, and `Optimizer`.
  - **Java 25 (`core/` → `hc4j`, JPMS `requires java.base`):** Binds `115/119` C-ABI symbols via static final Panama `MethodHandle`s (`NativeBindings.java`) with 5-stage SHA-256-verified `NativeLoader`, atomic ref-counted `VramHandle`, `GpuScope`, `DistributedExecutor`, `DistributedMlpSession`, and `SplitKvSession`.
- **Tier 2 (Thin Zero-Logic Wrappers):**
  - **Python (`sdks/python/` → `hc4py`):** Standard-library `ctypes.CDLL` binding all `119` C symbols and `13` structs with optional zero-copy `numpy` interop.
  - **Community Bundles:** Path A (native C-ABI: C/C++, Go, TypeScript/Bun, C#, Swift) and Path B (JVM over `hc4j`: Kotlin, Scala, Clojure). See [sdk-authoring-guide.md](../contributing/sdk-authoring-guide.md).

---

## 3. Bare-Metal `vulkan_fast` Engine & `VulkanFastRunner` (`native/core/src/vulkan_fast/`, `native/llm/`)

On Linux and Windows systems exposing a compute-capable Vulkan queue, `UnifiedLlmRunner` defaults (`LlmBackend::Auto`) to the bare-metal `ash 0.38` execution engine (`native/core/src/vulkan_fast/`), bypassing `wgpu-core` lock and descriptor allocation overhead:

| Module | Responsibility |
| :--- | :--- |
| **`device.rs`** | Probing Vulkan 1.1–1.3 physical devices (`supports_dp4a`, `supports_f16`, `supports_int8`, subgroup min/max sizes, `VK_KHR_cooperative_matrix` `16x16x16` F16→F32 capability), single-queue context, persistent `RESET_COMMAND_BUFFER` command pool, and `FAST_QUERY_POOL_SIZE = 4096` hardware timestamp pool. |
| **`memory.rs`** | Direct `DEVICE_LOCAL` VRAM & persistently mapped `HOST_VISIBLE \| HOST_COHERENT` buffers with `64 B` alignment and lifetime tracking (`vram_allocated_bytes`, `live_buffer_count`). |
| **`pipeline.rs`** | Static pre-allocated descriptor pools (zero per-token `vkUpdateDescriptorSets` in decode), transient resettable prefill pool, `MAX_PUSH_BYTES = 64` immediate push-constant layouts, `FastPipeline` handles, pipeline/descriptor-set bind deduplication in `BatchState`, and `FastOpProfiler`. |
| **`shaders.rs`** | `naga 30.0.0` WGSL → SPIR-V 1.6 compiler enabling `ShaderIntegerDotProduct` (`OpSDot`) & subgroups; `WG_SIZE=256` `subgroupMax`/`subgroupAdd`/`subgroupShuffleXor` `quantize_q8_1`; multi-row `dp4a` GEMV (`Q4_K` `WG_SIZE=64, N_ROWS=4`, 16-lane `Q6_K` with `dot4I8Packed(0x01010101u, x)` trick, `Q8_0`, `Q4_0`) + non-`dp4a` fallbacks; vectorized `vec4<u32>` `dequant_to_f16`; tiled Prefill GEMMs. |
| **`shaders_ops.rs`** | Coalesced warp-cooperative online-softmax GQA Decode (`FixedWave32` 8-warp/256-thread zero-barrier token loop, `DynamicSubgroup` variable-wave Intel fallback, `PortableFallback`) & FlashPrefill attention (packed `F16`/`BF16` `u32` and `F32` KV caches, sliding window, logit softcap); `vec4<f32>` + `subgroupAdd` `rms_norm` & `residual_rms_norm`; `rope`, `kv_append`, `gated_act_mul`, `split_qkv`, 2-stage GPU `argmax`. |
| **`coopmat.rs`** | Pure-Rust zero-`glslang` SPIR-V 1.6 binary emitters (`BM=64, BN=128, BK=32`, 4 warps, packed-`u32` SMEM `stride=20 u32s`, direct global `OpCooperativeMatrixStoreKHR` interior epilogue + 1 KiB cooperative fallback): (1) double-buffered `build_coopmat_gemm_f16_spv` (`31.0 KiB` SMEM, 1 barrier/step), (2) fused `build_coopmat_gemm_q4k_spv` reading `144 B` `Q4_K` super-blocks straight into `sh_b` (`16.0 KiB` SMEM, zero `dequant_to_f16`). |

### LLM Runtimes (`native/llm/src/`)

- **`vulkan_runner.rs` (`VulkanFastRunner`):** Records the full forward pass (all 28–36 layers + LM head + 2-stage argmax with 4-byte host readback) into a single `VkCommandBuffer` + single `vkQueueSubmit`, fusing cross-layer `add_in_place` + next-layer `attn_norm` / `output_norm` into `RESIDUAL_RMS_NORM_VEC4` and coalescing barriers across independent Q/K/V, `qk_norm`, `rope`, and Gate/Up dispatches. Stores persistent KV caches in packed `F16` (`pack2x16float`) or `BF16` pairs (both 50% VRAM savings), or `F32`.
- **`distributed.rs` (`DistributedRuntime`):** Persistent zero-reupload multi-GPU + Host CPU runtime pairing **`PersistentSplitKv`** (pre-allocated per-worker KV shards, $O(1)$ single-token append, concurrent single-pass `split_kv_attn_strided`) with **`DistributedTpMlp`** (GGML super-block-aligned weight sharding for `F32`/`F16`/`Q4_0`/`Q8_0`/`Q4_K`/`Q6_K` and concurrent `allreduce_sum_subset`).

---

## 4. Portable `wgpu` Command Stream & Kernel Pipeline (`native/core/src/engine/`)

Used automatically on macOS Metal, DX12 (`--backend wgpu`), and all general-purpose tensor ops across `hc4rs`, `hc4j`, and `hc4py`:

- **Adapter Selection (`adapter.rs`):** Ranks `(device_rank, backend_rank, Reverse(index))` preferring `DiscreteGpu > IntegratedGpu > VirtualGpu > Other > Cpu` and `Dx12` on Windows vs `Vulkan`/`Metal` elsewhere (`GL` excluded by default). Applies `for_resource_creation = Some(90)` on Windows to prevent silent WDDM host-RAM paging and overrides WebGPU storage binding / buffer size defaults up to `adapter.limits()`.
- **Persistent Compute Pass (`stream.rs`):** `CommandStream` keeps one active `ComputePass<'static>` open across consecutive compute ops (`MAX_BATCH_PASSES = 1024`), rotates a `256 KiB` `"HC4J Uniform Ring"` (`1024 x 256 B` slots) uploaded once per flush, defers `PendingClear`s, and tracks monotonically increasing `submitted_epoch` / `completed_epoch` completion callbacks.
- **Shader Compilation & D3D12/Vulkan Workarounds:**
  - `native/core/build.rs` compiles `reduce`, `elem_mul`, `split_kv_attn`, `gemm_bias_act`, `bench_fma`, `bench_vram_bw`, `reg64`, and `reg128` via `naga 30.0.0` to SPIR-V 1.2 for raw Vulkan collectives.
  - Core compute uses runtime-cached WGSL keyed by `"{shader_name}::{entry_point}"` with `zero_initialize_workgroup_memory: false` (eliminating D3D12 FXC compile hangs), `var<storage, read_write>` across every storage binding (wgpu slab aliasing rule), 2-D/3-D grid folding (`65535` workgroup cap), and `"hc4j-warmup"` background matmul precompilation (`HC4J_WARMUP=0` disables).
