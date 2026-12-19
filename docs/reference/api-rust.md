# Rust API Reference (`hc4rs` & `hc4x-llm`)

Safe Rust crates in [`native/`](../../native/): `hc4rs` (core GPU engine, memory, kernels, collectives, optimizer) and `hc4x-llm` (standalone transformer inference engine).

---

## 1. Engine, Tensors & Quantization (`hc4rs`)

- **`Engine` (`native/core/src/lib.rs`):**
  `Engine::init()`, `adapter_info()`, `stats()`, `memory_stats()`, `configure_memory(vram, host)`, `batch(|...| ...)`, `open_batch()` (`BatchGuard::finish`), `synchronize()`.
- **`DType`:** `DType::I32`, `DType::F32`, `DType::F16`.
- **`Tensor`:**
  - Constructors: `zeros`, `uninit`, `from_f32`, `from_i32`, `from_slice_f16_bits`.
  - Metadata & views: `id`, `shape`, `strides`, `offset`, `numel`, `dtype`, `is_contiguous`, `contiguous`, `reshape`, `permute`, `unsqueeze`, `broadcast_to`, `slice_ranges`.
  - Transfers & casts: `residency`, `to_f32_vec` / `to_vec_f32`, `to_i32_vec` / `to_vec_i32`, `to_f16`, `to_f32`.
  - Arithmetic & unary: `add`, `sub`, `mul`, `div`, `add_in_place`, `mul_in_place`, `add_scalar`, `mul_scalar`, `mul_scalar_in_place`, `tanh`.
- **`QuantizedTensor` & `QuantType`:** `QuantType::{Q4_0, Q8_0, Q4_K, Q6_K}`; `from_bytes`, `quantize_from_f32`, `dequantize`, `id`, `shape`, `numel`, `quant_type`, `byte_size`, `residency`.

---

## 2. Linear Algebra, NN & GGUF (`hc4rs`)

- **`Linalg`:** `matmul`, `matmul_transposed_b`, `matmul_ex`, `matmul_batched`, `transpose`, `matmul_quantized`.
- **`Nn`:** `rms_norm`, `layer_norm`, `softmax`, `log_softmax`, `relu`, `gelu`, `silu`, `sigmoid`, `tanh`, `embedding`, `embedding_quantized`, `rope`, `rope_with_mode`, `rope_in_place_with_mode`, `linear_transposed`, `kv_cache_append`, `kv_cache_append_f16`, `kv_cache_append_bf16`, `kv_cache_unpack_f16`, `kv_cache_unpack_bf16`, `fused_gqa_decode_attn`, `fused_gqa_decode_attn_f16_kv`, `fused_gqa_decode_attn_bf16_kv`, `flash_prefill_attn`, `argmax_rows`, `add_row_bias`.
- **GGUF (`hc4rs::io::gguf`):** `GgufFile`, `GgufTensorInfo`, `GgufValue`, `GgmlType`, `GgufWriter`.
- **Submodules (`hc4rs::kernels::*`):** Direct kernel dispatchers for trig, exp/log, unary, compare/`where`, cast, fusion, and reductions (`reduce`, `reduce_rows`, `reduce_axis`).

---

## 3. Collectives, CPU Kernels & Optimizer (`hc4rs`)

- **`Collective`:** `open(ranks)`, `handle`, `ranks`, `backend_name`, `device_name`, `device_profile`, `device_profiles`, `links`, `ring_order`, `islands`, `alloc`, `free`, `write`, `read`, `allreduce_sum`, `allreduce_sum_subset`, `gemm_bias_act`, `split_kv_attn`, `merge_split_kv_f32`, `elem_mul`.
- **`Cpu`:** `gemm_f32`, `gemm_f32_f16`, `mlp_slice_f32`, `split_kv_attn_f32` (backed by `x86_64` `AVX2+FMA+F16C` + `WorkerPool`).
- **`Optimizer`:** `plan_work`, `plan_roles`, `precompute_all_subsets_ring`.

---

## 4. Native LLM Runtime (`hc4x-llm`)

Exports from `native/llm/src/lib.rs`:
- **`LlmBackend` & `UnifiedLlmRunner`:** `LlmBackend::{Auto, VulkanFast, Wgpu}` (`LlmBackend::from_env()`), `UnifiedLlmRunner::load_with_dtype(path, target_dtype, max_seq_len, kv_dtype, requested, distributed_ranks)` — automatically selects bare-metal `VulkanFastRunner` on supported Linux/Windows Vulkan hosts (with packed `F16`/`BF16` KV caches, `dp4a`, and `VK_KHR_cooperative_matrix`), falling back gracefully to portable `LlmRunner` (`wgpu`) for `--distributed`, macOS Metal, or DX12. Supports `warmup`, `generate_stream`, `reset_kv_cache`, `live_vram_bytes`, `config`, and `max_seq_len`.
- **`VulkanFastRunner` (`vulkan_runner.rs`, Linux/Windows):** `load_with_dtype`, `prefill_last`, `decode_step`, `generate_stream`, `reset_kv_cache`, `kv_dtype`, `kv_cache_bytes`, `live_vram_bytes`, `last_profiler`, `backend_label`.
- **`Model::load(path)` / `Model::load_with_dtype(path, dtype)`:** Auto-detects `.gguf`, `.safetensors`, `*.safetensors.index.json`, or HF model directory; consumes config, weights, tokenizer, and chat template. Call `model.into_runner(max_seq_len)` or `into_runner_with_kv_dtype(max_seq_len, kv_dtype)` to obtain `(LlmRunner, Tokenizer, ChatTemplate)`.
- **`ModelArch` (`config.rs`):** `Llama`, `Qwen2`, `Qwen3`, `Mistral`, `Gemma` (covers `gemma`, `gemma2`, `gemma3[_text]`, `gemma4[_text]`).
- **`LlmRunner` (`runner.rs`) & `GenerationConfig`:** `new`, `new_with_kv_dtype`, `kv_dtype`, `kv_cache_bytes`, `attach_distributed`, `distributed_stats`, `generate`, `generate_stream`, `reset`, `reset_kv_cache`, `forward_token`, `forward_batch`, `forward_prefill_last`.
- **`DistributedRuntime`, `PersistentSplitKv` & `DistributedTpMlp` (`distributed.rs`):** Persistent zero-reupload multi-worker KV shards (`PersistentSplitKv::from_role_plan`) and GGML-aligned Tensor-Parallel SwiGLU/GeGLU MLP sharding (`DistributedTpMlp::from_role_plan`, `forward_layer`) attached to `LlmRunner`.
- **`generate_text(runner, tokenizer, prompt, add_special_tokens, cfg, on_text)`:** End-to-end streaming UTF-8 helper.
- **`Tokenizer` / `StreamDecoder` / `ChatTemplate` / `Sampler` / `SafetensorsReader` / `JsonValue`:** Zero-dependency BPE + SentencePiece tokenizers, template formatters (`ChatMl`, `Llama3`, `Gemma`, `Mistral`, `Raw`), SplitMix64 + top-k/top-p/repeat-penalty sampler, and Safetensors reader/writer.
