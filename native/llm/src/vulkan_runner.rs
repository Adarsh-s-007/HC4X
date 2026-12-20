//! Bare-metal `ash` Vulkan direct-compute LLM inference engine (`VulkanFastRunner`).
//!
//! Executes the full transformer graph (Llama 3 / SmolLM2, Qwen2.5, Qwen3, Mistral,
//! Dense Gemma 2/3/4; GGUF & HF Safetensors; F16, BF16 & F32 KV caches) in a single
//! `VkCommandBuffer` per forward step with pre-allocated static descriptor sets,
//! push constants, SPIR-V 1.6 hardware `OpSDot` (`dp4a`) quantized GEMV, and 4-byte
//! GPU greedy argmax readback — completely bypassing `wgpu-core`.

use std::path::Path;
use std::time::Instant;

use hc4rs::io::gguf::{GgmlType, GgufFile, GgufValue};
use hc4rs::kernels::quant::types::{QuantType, bf16_bits_to_f32, f16_bits_to_f32, f32_to_f16_bits};
use hc4rs::vulkan_fast::{
    CachedCommandBuffer, CoopMatTile, FastBuf, FastDescriptorSet, FastOpProfiler, FastPipeline,
    ProfileStage, VulkanFastDevice, dequant_dispatch_x, gemv_dp4a_rows_per_wg, pipe_names,
    push_words, quantize_q8_1_dispatch_x, rope_kv_append_dispatch_x, select_coopmat_tile,
};
use hc4rs::{DType, Hc4jError, Hc4jResult};

use crate::chat::ChatTemplate;
use crate::config::{ModelArch, ModelConfig};
use crate::prefix_cache::KvPrefixSnapshot;
use crate::runner::{GenerationConfig, GenerationStats};
use crate::safetensors::{SafetensorsDType, SafetensorsReader};
use crate::sampler::Sampler;
use crate::tokenizer::{StreamDecoder, Tokenizer};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WeightKind {
    F32,
    F16,
    Quant(QuantType),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EmbedKind {
    F32 = 0,
    F16 = 1,
    Q4_0 = 3,
    Q8_0 = 4,
    Q4K = 5,
    Q6K = 6,
}

impl EmbedKind {
    fn from_weight_kind(w: WeightKind) -> Self {
        match w {
            WeightKind::F32 => Self::F32,
            WeightKind::F16 => Self::F16,
            WeightKind::Quant(QuantType::Q4_0) => Self::Q4_0,
            WeightKind::Quant(QuantType::Q8_0) => Self::Q8_0,
            WeightKind::Quant(QuantType::Q4_K) => Self::Q4K,
            WeightKind::Quant(QuantType::Q6_K) => Self::Q6K,
        }
    }
}

struct LoadedLinear {
    raw_bytes: Vec<u8>,
    bias_f32: Option<Vec<f32>>,
    kind: WeightKind,
    rows: usize,
    cols: usize,
}

struct GpuLinear {
    buf: FastBuf,
    bias: Option<FastBuf>,
    kind: WeightKind,
    rows: usize,
    cols: usize,
}

fn weight_gemv_gx(kind: WeightKind, rows: usize, use_dp4a: bool) -> u32 {
    let rows_per_wg = if use_dp4a && matches!(kind, WeightKind::Quant(_)) {
        gemv_dp4a_rows_per_wg()
    } else {
        4
    };
    (rows as u32).div_ceil(rows_per_wg)
}

impl GpuLinear {
    fn from_loaded(dev: &VulkanFastDevice, l: LoadedLinear) -> Hc4jResult<Self> {
        let padded = ((l.raw_bytes.len() + 3) & !3) + 4;
        let mut padded_bytes = l.raw_bytes;
        padded_bytes.resize(padded, 0);
        let buf = dev.alloc_device(padded_bytes.len() as u64)?;
        dev.upload_buf_bytes(&buf, &padded_bytes)?;

        let bias = match l.bias_f32 {
            Some(b) => {
                let bb = dev.alloc_device((b.len() * 4) as u64)?;
                dev.upload_f32(&bb, &b)?;
                Some(bb)
            }
            None => None,
        };
        Ok(Self {
            buf,
            bias,
            kind: l.kind,
            rows: l.rows,
            cols: l.cols,
        })
    }

    fn gemv_pipeline(&self, use_dp4a: bool) -> &'static str {
        match self.kind {
            WeightKind::F32 => pipe_names::GEMV_F32,
            WeightKind::F16 => pipe_names::GEMV_F16,
            WeightKind::Quant(qt) => {
                if use_dp4a {
                    pipe_names::gemv_dp4a(qt)
                } else {
                    pipe_names::gemv_f32_fb(qt)
                }
            }
        }
    }

    fn needs_q8_1(&self, use_dp4a: bool) -> bool {
        use_dp4a && matches!(self.kind, WeightKind::Quant(_))
    }

    fn gemv_gx(&self, use_dp4a: bool) -> u32 {
        weight_gemv_gx(self.kind, self.rows, use_dp4a)
    }
}

struct GpuLayer {
    attn_norm: FastBuf,
    post_attn_norm: Option<FastBuf>,
    qkv_proj: Option<GpuLinear>,
    q_proj: Option<GpuLinear>,
    k_proj: Option<GpuLinear>,
    v_proj: Option<GpuLinear>,
    o_proj: GpuLinear,
    q_norm: Option<FastBuf>,
    k_norm: Option<FastBuf>,
    ffn_norm: FastBuf,
    post_ffn_norm: Option<FastBuf>,
    gate_up_proj: Option<GpuLinear>,
    gate_proj: Option<GpuLinear>,
    up_proj: Option<GpuLinear>,
    down_proj: GpuLinear,
}

#[derive(Clone, Copy)]
enum DecodePosPatch {
    None,
    /// Patch push-constant word `4` (`pos`) — used by `rope` and `kv_append`.
    Word4,
    /// Patch push-constant word `5` (`pos`) — used by `rope_kv_append` and `attn`.
    Word5,
}

#[derive(Clone, Copy)]
struct DecodeOp {
    pipe: FastPipeline,
    set: FastDescriptorSet,
    pc: [u32; 9],
    pc_len: u8,
    gx: u32,
    stage: ProfileStage,
    barrier_before: bool,
    pos_patch: DecodePosPatch,
}

impl DecodeOp {
    #[allow(clippy::too_many_arguments)]
    fn new(
        pipe: FastPipeline,
        set: FastDescriptorSet,
        words: &[u32],
        gx: u32,
        stage: ProfileStage,
        barrier_before: bool,
        pos_patch: DecodePosPatch,
    ) -> Self {
        let mut pc = [0u32; 9];
        pc[..words.len()].copy_from_slice(words);
        Self {
            pipe,
            set,
            pc,
            pc_len: words.len() as u8,
            gx,
            stage,
            barrier_before,
            pos_patch,
        }
    }
}

#[derive(Clone, Copy)]
struct DecodePipes {
    quantize_q8_1: Option<FastPipeline>,
    softcap_tanh: FastPipeline,
    argmax_stage1: FastPipeline,
    argmax_stage2: FastPipeline,
    lm_head: FastPipeline,
}

struct DecodeScratch {
    decode_state_buf: FastBuf,
    x: FastBuf,
    logits: FastBuf,
    argmax_out: FastBuf,
    _keepalive: Vec<FastBuf>,
    // Global static descriptor sets (zero per-token alloc)
    set_quant_x_norm: FastDescriptorSet,
    set_final_norm: FastDescriptorSet,
    set_lm_head: FastDescriptorSet,
    set_softcap_logits: FastDescriptorSet,
    set_argmax1: FastDescriptorSet,
    set_argmax2: FastDescriptorSet,
}

/// Complete bare-metal `ash` Vulkan transformer runner with 100% static decode execution.
pub struct VulkanFastRunner {
    dev: VulkanFastDevice,
    config: ModelConfig,
    kv_dtype: DType,
    max_seq_len: usize,
    cur_pos: usize,
    cached_tokens: Vec<i32>,

    // Weights
    embed_kind: EmbedKind,
    embed_buf: FastBuf,
    _weight_keepalive: Vec<FastBuf>,
    lm_head_separate: Option<GpuLinear>,
    lm_head_kind: WeightKind,
    layers: Vec<GpuLayer>,
    has_any_quant_layer: bool,
    max_quant_dequant_u32_elems: usize,

    // Persistent VRAM KV-cache (packed `F16`/`BF16` u32 pairs or `F32`)
    k_caches: Vec<FastBuf>,
    v_caches: Vec<FastBuf>,

    // Decode scratch, pre-resolved pipelines, flat command plans, & cached reusable CBs
    scratch: DecodeScratch,
    decode_pipes: DecodePipes,
    decode_ops: Vec<DecodeOp>,
    decode_ops_dyn: Vec<DecodeOp>,
    disable_decode_graph: bool,
    decode_cmd_greedy: Option<CachedCommandBuffer>,
    decode_cmd_greedy_profiled: Option<CachedCommandBuffer>,
    last_profiler: Option<FastOpProfiler>,
}

/// `vulkan_fast` pipeline names for one KV-cache storage format (`F16`, `BF16`, or `F32`).
#[derive(Clone, Copy)]
struct KvPipes {
    kv_append: &'static str,
    kv_append_dyn: &'static str,
    rope_kv_append: &'static str,
    rope_kv_append_dyn: &'static str,
    prefill_attn: &'static str,
    decode_attn: &'static str,
    decode_attn_dyn: &'static str,
}

impl KvPipes {
    fn for_kv(kv_dtype: DType, head_dim: usize) -> Hc4jResult<Self> {
        use pipe_names as p;
        let hd128 = head_dim <= 128;
        Ok(match kv_dtype {
            DType::F16 => Self {
                kv_append: p::KV_APPEND_F16,
                kv_append_dyn: p::KV_APPEND_F16_DYN,
                rope_kv_append: p::ROPE_KV_APPEND_F16,
                rope_kv_append_dyn: p::ROPE_KV_APPEND_F16_DYN,
                prefill_attn: if hd128 { p::ATTN_F16_128 } else { p::ATTN_F16 },
                decode_attn: if hd128 { p::DECODE_ATTN_F16_128 } else { p::DECODE_ATTN_F16 },
                decode_attn_dyn: if hd128 { p::DECODE_ATTN_F16_128_DYN } else { p::DECODE_ATTN_F16_DYN },
            },
            DType::BF16 => Self {
                kv_append: p::KV_APPEND_BF16,
                kv_append_dyn: p::KV_APPEND_BF16_DYN,
                rope_kv_append: p::ROPE_KV_APPEND_BF16,
                rope_kv_append_dyn: p::ROPE_KV_APPEND_BF16_DYN,
                prefill_attn: if hd128 { p::ATTN_BF16_128 } else { p::ATTN_BF16 },
                decode_attn: if hd128 { p::DECODE_ATTN_BF16_128 } else { p::DECODE_ATTN_BF16 },
                decode_attn_dyn: if hd128 { p::DECODE_ATTN_BF16_128_DYN } else { p::DECODE_ATTN_BF16_DYN },
            },
            DType::F32 => Self {
                kv_append: p::KV_APPEND_F32,
                kv_append_dyn: p::KV_APPEND_F32_DYN,
                rope_kv_append: p::ROPE_KV_APPEND_F32,
                rope_kv_append_dyn: p::ROPE_KV_APPEND_F32_DYN,
                prefill_attn: if hd128 { p::ATTN_F32_128 } else { p::ATTN_F32 },
                decode_attn: if hd128 { p::DECODE_ATTN_F32_128 } else { p::DECODE_ATTN_F32 },
                decode_attn_dyn: if hd128 { p::DECODE_ATTN_F32_128_DYN } else { p::DECODE_ATTN_F32_DYN },
            },
            DType::I32 => return Err(Hc4jError::InvalidParam("KV cache dtype must be F16, BF16, or F32")),
        })
    }
}

/// Packed KV caches (`F16`/`BF16`) store two values per `u32`; fused NeoX RoPE+append then needs
/// an even number of rotary pairs per half.
fn can_fuse_rope_kv_append(kv_dtype: DType, config: &ModelConfig) -> bool {
    !is_packed_kv(kv_dtype) || config.rope_interleaved || (config.head_dim / 2).is_multiple_of(2)
}

fn is_packed_kv(kv_dtype: DType) -> bool {
    matches!(kv_dtype, DType::F16 | DType::BF16)
}

fn ggml_to_weight_kind(t: GgmlType) -> Hc4jResult<WeightKind> {
    if let Some(qt) = t.to_quant_type() {
        return Ok(WeightKind::Quant(qt));
    }
    match t {
        GgmlType::F32 => Ok(WeightKind::F32),
        GgmlType::F16 | GgmlType::BF16 => Ok(WeightKind::F16),
        _ => Err(Hc4jError::Unsupported("unsupported GGUF weight dtype in vulkan_fast")),
    }
}

fn try_merge_loaded(mats: &[&LoadedLinear], total_rows: usize) -> Option<LoadedLinear> {
    if mats.len() < 2 {
        return None;
    }
    let cols = mats[0].cols;
    let kind = mats[0].kind;
    if mats.iter().any(|m| m.cols != cols || m.kind != kind) {
        return None;
    }
    let biases_compatible = mats.iter().all(|m| m.bias_f32.is_some())
        || mats.iter().all(|m| m.bias_f32.is_none());
    if !biases_compatible {
        return None;
    }
    let total_bytes: usize = mats.iter().map(|m| m.raw_bytes.len()).sum();
    let mut raw_bytes = Vec::with_capacity(total_bytes);
    for m in mats {
        raw_bytes.extend_from_slice(&m.raw_bytes);
    }
    let bias_f32 = if mats[0].bias_f32.is_some() {
        let mut b = Vec::with_capacity(total_rows);
        for m in mats {
            b.extend_from_slice(m.bias_f32.as_ref()?);
        }
        Some(b)
    } else {
        None
    };
    Some(LoadedLinear {
        raw_bytes,
        bias_f32,
        kind,
        rows: total_rows,
        cols,
    })
}

fn read_gguf_matrix(gguf: &GgufFile, name: &str, bias_name: Option<&str>) -> Hc4jResult<LoadedLinear> {
    let info = gguf.tensor_info(name).ok_or(Hc4jError::NotFound)?;
    if info.logical_shape.len() != 2 {
        return Err(Hc4jError::InvalidParam("expected 2D matrix tensor in GGUF"));
    }
    let rows = info.logical_shape[0] as usize;
    let cols = info.logical_shape[1] as usize;
    let kind = ggml_to_weight_kind(info.ggml_type)?;
    let raw_bytes = if info.ggml_type == GgmlType::BF16 {
        let src = gguf.read_tensor_bytes(name)?;
        let mut out = Vec::with_capacity(src.len());
        for c in src.as_chunks::<2>().0 {
            let f = bf16_bits_to_f32(u16::from_le_bytes(*c));
            out.extend_from_slice(&f32_to_f16_bits(f).to_le_bytes());
        }
        out
    } else {
        gguf.read_tensor_bytes(name)?
    };
    let bias_f32 = match bias_name {
        Some(bn) if gguf.tensor_info(bn).is_some() => Some(read_gguf_f32_vec(gguf, bn)?),
        _ => None,
    };
    Ok(LoadedLinear {
        raw_bytes,
        bias_f32,
        kind,
        rows,
        cols,
    })
}

fn read_gguf_f32_vec(gguf: &GgufFile, name: &str) -> Hc4jResult<Vec<f32>> {
    let info = gguf.tensor_info(name).ok_or(Hc4jError::NotFound)?;
    let raw = gguf.read_tensor_bytes(name)?;
    match info.ggml_type {
        GgmlType::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        GgmlType::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect()),
        GgmlType::BF16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect()),
        _ => Err(Hc4jError::Unsupported("expected float vector in GGUF")),
    }
}

fn read_sf_matrix(
    reader: &SafetensorsReader,
    name: &str,
    bias_name: Option<&str>,
    target_dtype: DType,
) -> Hc4jResult<LoadedLinear> {
    // vulkan_fast has no BF16 GEMV: an explicit BF16 weight request is widened to exact F32.
    let target_dtype = if target_dtype == DType::BF16 { DType::F32 } else { target_dtype };
    let info = reader.tensor_info(name).ok_or(Hc4jError::NotFound)?;
    if info.shape.len() != 2 {
        return Err(Hc4jError::InvalidParam("expected 2D matrix tensor in safetensors"));
    }
    let rows = info.shape[0];
    let cols = info.shape[1];
    let raw = reader.read_raw_bytes(name)?;
    let (kind, raw_bytes) = match (info.dtype, target_dtype) {
        (SafetensorsDType::F32, DType::F32) => (WeightKind::F32, raw),
        (SafetensorsDType::F16, DType::F16) => (WeightKind::F16, raw),
        (SafetensorsDType::F32, DType::F16) => {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for c in raw.as_chunks::<4>().0 {
                let b = f32_to_f16_bits(f32::from_le_bytes(*c));
                out.extend_from_slice(&b.to_le_bytes());
            }
            (WeightKind::F16, out)
        }
        (SafetensorsDType::F16, DType::F32) => {
            let mut out = Vec::with_capacity(rows * cols * 4);
            for c in raw.as_chunks::<2>().0 {
                let f = f16_bits_to_f32(u16::from_le_bytes(*c));
                out.extend_from_slice(&f.to_le_bytes());
            }
            (WeightKind::F32, out)
        }
        (SafetensorsDType::BF16, DType::F16) => {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for c in raw.as_chunks::<2>().0 {
                let b = f32_to_f16_bits(bf16_bits_to_f32(u16::from_le_bytes(*c)));
                out.extend_from_slice(&b.to_le_bytes());
            }
            (WeightKind::F16, out)
        }
        (SafetensorsDType::BF16, DType::F32) => {
            let mut out = Vec::with_capacity(rows * cols * 4);
            for c in raw.as_chunks::<2>().0 {
                let f = bf16_bits_to_f32(u16::from_le_bytes(*c));
                out.extend_from_slice(&f.to_le_bytes());
            }
            (WeightKind::F32, out)
        }
        _ => return Err(Hc4jError::Unsupported("unsupported safetensors weight dtype")),
    };
    let bias_f32 = match bias_name {
        Some(bn) if reader.has_tensor(bn) => Some(read_sf_f32_vec(reader, bn, 0.0)?),
        _ => None,
    };
    Ok(LoadedLinear {
        raw_bytes,
        bias_f32,
        kind,
        rows,
        cols,
    })
}

fn read_sf_f32_vec(reader: &SafetensorsReader, name: &str, offset: f32) -> Hc4jResult<Vec<f32>> {
    let info = reader.tensor_info(name).ok_or(Hc4jError::NotFound)?;
    let raw = reader.read_raw_bytes(name)?;
    let mut vals: Vec<f32> = match info.dtype {
        SafetensorsDType::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        SafetensorsDType::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        SafetensorsDType::BF16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect(),
    };
    if offset != 0.0 {
        for v in &mut vals {
            *v += offset;
        }
    }
    Ok(vals)
}

fn upload_f32_vec(dev: &VulkanFastDevice, vals: &[f32]) -> Hc4jResult<FastBuf> {
    let b = dev.alloc_device((vals.len() * 4) as u64)?;
    dev.upload_f32(&b, vals)?;
    Ok(b)
}

impl VulkanFastRunner {
    /// Loads a model (GGUF or HF Safetensors) directly into `VulkanFastDevice` `DEVICE_LOCAL`
    /// VRAM with zero `wgpu` allocation and returns `(runner, tokenizer, chat_template)`.
    pub fn load_with_dtype(
        path: impl AsRef<Path>,
        target_float_dtype: DType,
        max_seq_len: usize,
        kv_dtype: DType,
    ) -> Hc4jResult<(Self, Tokenizer, ChatTemplate)> {
        let mut dev = VulkanFastDevice::new()?;
        let p = path.as_ref();
        let is_hf = p.is_dir()
            || p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("json"));

        let (config, tokenizer, template, embed_loaded, out_norm_f32, lm_loaded, loaded_layers) =
            if is_hf {
                let dir = if p.is_dir() {
                    p
                } else {
                    p.parent()
                        .ok_or(Hc4jError::InvalidParam("safetensors file has no parent dir"))?
                };
                let config = ModelConfig::from_hf_json_file(dir.join("config.json"))?;
                let reader = SafetensorsReader::open(p)?;
                let mut tokenizer = Tokenizer::from_hf_json_file(&dir.join("tokenizer.json"))?;
                if tokenizer.bos_token_id.is_none() {
                    tokenizer.bos_token_id = config.bos_token_id;
                }
                if tokenizer.eos_token_id.is_none() {
                    tokenizer.eos_token_id = config.eos_token_ids.first().copied();
                }
                let tmpl_hint = std::fs::read_to_string(dir.join("tokenizer_config.json"))
                    .ok()
                    .and_then(|raw| {
                        crate::json::JsonValue::parse(&raw)
                            .ok()
                            .and_then(|v| v.get("chat_template").and_then(|c| c.as_str()).map(str::to_owned))
                    });
                let template = ChatTemplate::detect(config.arch, tmpl_hint.as_deref());

                let gemma_off = if config.arch == ModelArch::Gemma && !config.from_gguf {
                    1.0f32
                } else {
                    0.0f32
                };
                let has_4_norms = reader.has_tensor("model.layers.0.pre_feedforward_layernorm.weight");

                let embed = read_sf_matrix(&reader, "model.embed_tokens.weight", None, target_float_dtype)?;
                let out_norm = read_sf_f32_vec(&reader, "model.norm.weight", gemma_off)?;
                let lm_head = if !config.tie_word_embeddings && reader.has_tensor("lm_head.weight") {
                    Some(read_sf_matrix(&reader, "lm_head.weight", None, target_float_dtype)?)
                } else {
                    None
                };

                let mut ll = Vec::with_capacity(config.num_hidden_layers);
                for l in 0..config.num_hidden_layers {
                    let prefix = format!("model.layers.{l}");
                    let attn_norm = read_sf_f32_vec(&reader, &format!("{prefix}.input_layernorm.weight"), gemma_off)?;
                    let (post_attn, ffn_norm, post_ffn) = if has_4_norms {
                        (
                            if reader.has_tensor(&format!("{prefix}.post_attention_layernorm.weight")) {
                                Some(read_sf_f32_vec(&reader, &format!("{prefix}.post_attention_layernorm.weight"), gemma_off)?)
                            } else { None },
                            read_sf_f32_vec(&reader, &format!("{prefix}.pre_feedforward_layernorm.weight"), gemma_off)?,
                            if reader.has_tensor(&format!("{prefix}.post_feedforward_layernorm.weight")) {
                                Some(read_sf_f32_vec(&reader, &format!("{prefix}.post_feedforward_layernorm.weight"), gemma_off)?)
                            } else { None },
                        )
                    } else {
                        (
                            None,
                            read_sf_f32_vec(&reader, &format!("{prefix}.post_attention_layernorm.weight"), gemma_off)?,
                            None,
                        )
                    };
                    let q = read_sf_matrix(
                        &reader,
                        &format!("{prefix}.self_attn.q_proj.weight"),
                        Some(&format!("{prefix}.self_attn.q_proj.bias")),
                        target_float_dtype,
                    )?;
                    let k = read_sf_matrix(
                        &reader,
                        &format!("{prefix}.self_attn.k_proj.weight"),
                        Some(&format!("{prefix}.self_attn.k_proj.bias")),
                        target_float_dtype,
                    )?;
                    let v = read_sf_matrix(
                        &reader,
                        &format!("{prefix}.self_attn.v_proj.weight"),
                        Some(&format!("{prefix}.self_attn.v_proj.bias")),
                        target_float_dtype,
                    )?;
                    let o = read_sf_matrix(
                        &reader,
                        &format!("{prefix}.self_attn.o_proj.weight"),
                        Some(&format!("{prefix}.self_attn.o_proj.bias")),
                        target_float_dtype,
                    )?;
                    let q_norm = if reader.has_tensor(&format!("{prefix}.self_attn.q_norm.weight")) {
                        Some(read_sf_f32_vec(&reader, &format!("{prefix}.self_attn.q_norm.weight"), gemma_off)?)
                    } else { None };
                    let k_norm = if reader.has_tensor(&format!("{prefix}.self_attn.k_norm.weight")) {
                        Some(read_sf_f32_vec(&reader, &format!("{prefix}.self_attn.k_norm.weight"), gemma_off)?)
                    } else { None };
                    let gate = read_sf_matrix(&reader, &format!("{prefix}.mlp.gate_proj.weight"), None, target_float_dtype)?;
                    let up = read_sf_matrix(&reader, &format!("{prefix}.mlp.up_proj.weight"), None, target_float_dtype)?;
                    let down = read_sf_matrix(&reader, &format!("{prefix}.mlp.down_proj.weight"), None, target_float_dtype)?;

                    ll.push((attn_norm, post_attn, q, k, v, o, q_norm, k_norm, ffn_norm, post_ffn, gate, up, down));
                }

                (config, tokenizer, template, embed, out_norm, lm_head, ll)
            } else {
                let gguf = GgufFile::open(p)?;
                let config = ModelConfig::from_gguf(&gguf)?;
                let mut tokenizer = Tokenizer::from_gguf(&gguf)?;
                if tokenizer.bos_token_id.is_none() {
                    tokenizer.bos_token_id = config.bos_token_id;
                }
                if tokenizer.eos_token_id.is_none() {
                    tokenizer.eos_token_id = config.eos_token_ids.first().copied();
                }
                let tmpl_hint = gguf.metadata().get("tokenizer.chat_template").and_then(GgufValue::as_str);
                let template = ChatTemplate::detect(config.arch, tmpl_hint);

                let embed = read_gguf_matrix(&gguf, "token_embd.weight", None)?;
                let out_norm = read_gguf_f32_vec(&gguf, "output_norm.weight")?;
                let lm_head = if gguf.tensor_info("output.weight").is_some() {
                    Some(read_gguf_matrix(&gguf, "output.weight", None)?)
                } else {
                    None
                };

                let mut ll = Vec::with_capacity(config.num_hidden_layers);
                for l in 0..config.num_hidden_layers {
                    let attn_norm = read_gguf_f32_vec(&gguf, &format!("blk.{l}.attn_norm.weight"))?;
                    let post_attn = if gguf.tensor_info(&format!("blk.{l}.post_attention_norm.weight")).is_some() {
                        Some(read_gguf_f32_vec(&gguf, &format!("blk.{l}.post_attention_norm.weight"))?)
                    } else if gguf.tensor_info(&format!("blk.{l}.post_attn_norm.weight")).is_some() {
                        Some(read_gguf_f32_vec(&gguf, &format!("blk.{l}.post_attn_norm.weight"))?)
                    } else { None };
                    let q = read_gguf_matrix(&gguf, &format!("blk.{l}.attn_q.weight"), Some(&format!("blk.{l}.attn_q.bias")))?;
                    let k = read_gguf_matrix(&gguf, &format!("blk.{l}.attn_k.weight"), Some(&format!("blk.{l}.attn_k.bias")))?;
                    let v = read_gguf_matrix(&gguf, &format!("blk.{l}.attn_v.weight"), Some(&format!("blk.{l}.attn_v.bias")))?;
                    let o = read_gguf_matrix(&gguf, &format!("blk.{l}.attn_output.weight"), Some(&format!("blk.{l}.attn_output.bias")))?;
                    let q_norm = if gguf.tensor_info(&format!("blk.{l}.attn_q_norm.weight")).is_some() {
                        Some(read_gguf_f32_vec(&gguf, &format!("blk.{l}.attn_q_norm.weight"))?)
                    } else { None };
                    let k_norm = if gguf.tensor_info(&format!("blk.{l}.attn_k_norm.weight")).is_some() {
                        Some(read_gguf_f32_vec(&gguf, &format!("blk.{l}.attn_k_norm.weight"))?)
                    } else { None };
                    let ffn_norm = read_gguf_f32_vec(&gguf, &format!("blk.{l}.ffn_norm.weight"))?;
                    let post_ffn = if gguf.tensor_info(&format!("blk.{l}.post_ffw_norm.weight")).is_some() {
                        Some(read_gguf_f32_vec(&gguf, &format!("blk.{l}.post_ffw_norm.weight"))?)
                    } else if gguf.tensor_info(&format!("blk.{l}.post_ffn_norm.weight")).is_some() {
                        Some(read_gguf_f32_vec(&gguf, &format!("blk.{l}.post_ffn_norm.weight"))?)
                    } else { None };
                    let gate = read_gguf_matrix(&gguf, &format!("blk.{l}.ffn_gate.weight"), None)?;
                    let up = read_gguf_matrix(&gguf, &format!("blk.{l}.ffn_up.weight"), None)?;
                    let down = read_gguf_matrix(&gguf, &format!("blk.{l}.ffn_down.weight"), None)?;
                    ll.push((attn_norm, post_attn, q, k, v, o, q_norm, k_norm, ffn_norm, post_ffn, gate, up, down));
                }

                (config, tokenizer, template, embed, out_norm, lm_head, ll)
            };

        let eff_kv = match kv_dtype {
            DType::F16 | DType::BF16 if config.head_dim.is_multiple_of(2) => kv_dtype,
            DType::F16 | DType::BF16 | DType::F32 => DType::F32,
            DType::I32 => return Err(Hc4jError::InvalidParam("KV cache dtype must be F16, BF16, or F32")),
        };
        if eff_kv == DType::BF16 {
            dev.precompile_bf16_kv_pipelines()?;
        }
        let cap = max_seq_len.max(1).min(config.max_position_embeddings.max(1));

        let embed_kind = EmbedKind::from_weight_kind(embed_loaded.kind);
        let embed_tied_kind = embed_loaded.kind;
        let embed_gpu = GpuLinear::from_loaded(&dev, embed_loaded)?;
        let embed_buf = embed_gpu.buf;

        let output_norm = upload_f32_vec(&dev, &out_norm_f32)?;
        let (lm_head_separate, lm_head_kind) = match lm_loaded {
            Some(lm) => {
                let k = lm.kind;
                (Some(GpuLinear::from_loaded(&dev, lm)?), k)
            }
            None => (None, embed_tied_kind),
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut has_any_quant_layer = false;
        let mut max_quant_dequant_u32_elems = 0usize;

        for (attn_norm_v, post_attn_v, q, k, v, o, q_norm_v, k_norm_v, ffn_norm_v, post_ffn_v, gate, up, down) in loaded_layers {
            let mut track_mat = |rows: usize, cols: usize, kind: WeightKind| {
                if matches!(kind, WeightKind::Quant(_)) {
                    has_any_quant_layer = true;
                    max_quant_dequant_u32_elems = max_quant_dequant_u32_elems.max((rows * cols) / 2);
                }
            };

            let qkv_merged = try_merge_loaded(&[&q, &k, &v], q.rows + k.rows + v.rows);
            let (qkv_proj, q_proj, k_proj, v_proj) = if let Some(merged) = qkv_merged {
                track_mat(merged.rows, merged.cols, merged.kind);
                (Some(GpuLinear::from_loaded(&dev, merged)?), None, None, None)
            } else {
                track_mat(q.rows, q.cols, q.kind);
                track_mat(k.rows, k.cols, k.kind);
                track_mat(v.rows, v.cols, v.kind);
                (
                    None,
                    Some(GpuLinear::from_loaded(&dev, q)?),
                    Some(GpuLinear::from_loaded(&dev, k)?),
                    Some(GpuLinear::from_loaded(&dev, v)?),
                )
            };
            track_mat(o.rows, o.cols, o.kind);
            let o_proj = GpuLinear::from_loaded(&dev, o)?;

            let gu_merged = try_merge_loaded(&[&gate, &up], gate.rows + up.rows);
            let (gate_up_proj, gate_proj, up_proj) = if let Some(merged) = gu_merged {
                track_mat(merged.rows, merged.cols, merged.kind);
                (Some(GpuLinear::from_loaded(&dev, merged)?), None, None)
            } else {
                track_mat(gate.rows, gate.cols, gate.kind);
                track_mat(up.rows, up.cols, up.kind);
                (
                    None,
                    Some(GpuLinear::from_loaded(&dev, gate)?),
                    Some(GpuLinear::from_loaded(&dev, up)?),
                )
            };
            track_mat(down.rows, down.cols, down.kind);
            let down_proj = GpuLinear::from_loaded(&dev, down)?;

            layers.push(GpuLayer {
                attn_norm: upload_f32_vec(&dev, &attn_norm_v)?,
                post_attn_norm: post_attn_v.as_deref().map(|v| upload_f32_vec(&dev, v)).transpose()?,
                qkv_proj,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm: q_norm_v.as_deref().map(|v| upload_f32_vec(&dev, v)).transpose()?,
                k_norm: k_norm_v.as_deref().map(|v| upload_f32_vec(&dev, v)).transpose()?,
                ffn_norm: upload_f32_vec(&dev, &ffn_norm_v)?,
                post_ffn_norm: post_ffn_v.as_deref().map(|v| upload_f32_vec(&dev, v)).transpose()?,
                gate_up_proj,
                gate_proj,
                up_proj,
                down_proj,
            });
        }

        // Allocate persistent KV caches
        let kv_per_layer_bytes = if is_packed_kv(eff_kv) {
            (config.num_key_value_heads * cap * (config.head_dim / 2) * 4) as u64
        } else {
            (config.num_key_value_heads * cap * config.head_dim * 4) as u64
        };
        let mut k_caches = Vec::with_capacity(config.num_hidden_layers);
        let mut v_caches = Vec::with_capacity(config.num_hidden_layers);
        for _ in 0..config.num_hidden_layers {
            k_caches.push(dev.alloc_device(kv_per_layer_bytes)?);
            v_caches.push(dev.alloc_device(kv_per_layer_bytes)?);
        }

        // Allocate Decode M=1 scratch + pre-bake ALL static descriptor sets
        let h = config.hidden_size;
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let inter = config.intermediate_size;
        let vocab = config.vocab_size;

        let decode_state_buf = dev.alloc_host_mapped(16)?;
        let x = dev.alloc_device((h * 4) as u64)?;
        let x_norm = dev.alloc_device((h * 4) as u64)?;
        let max_q8_k = h.max(q_dim).max(inter).max(kv_dim).div_ceil(32);
        let q8_1 = dev.alloc_device((max_q8_k * 9 * 4) as u64)?;
        let qkv = dev.alloc_device(((q_dim + 2 * kv_dim) * 4) as u64)?;
        let q_buf = dev.alloc_device((q_dim * 4) as u64)?;
        let k_buf = dev.alloc_device((kv_dim * 4) as u64)?;
        let v_buf = dev.alloc_device((kv_dim * 4) as u64)?;
        let attn_out = dev.alloc_device((q_dim * 4) as u64)?;
        let o_out = dev.alloc_device((h * 4) as u64)?;
        let gate_up = dev.alloc_device((2 * inter * 4) as u64)?;
        let gate = dev.alloc_device((inter * 4) as u64)?;
        let up = dev.alloc_device((inter * 4) as u64)?;
        let mlp_act = dev.alloc_device((inter * 4) as u64)?;
        let down_out = dev.alloc_device((h * 4) as u64)?;
        let logits = dev.alloc_device((vocab * 4) as u64)?;
        let pvals = dev.alloc_device((256 * 4) as u64)?;
        let pidxs = dev.alloc_device((256 * 4) as u64)?;
        let argmax_out = dev.alloc_device(16)?;

        let use_dp4a = dev.caps().supports_dp4a;

        let set_embed = dev.alloc_descriptor_set(&[&decode_state_buf, &embed_buf, &x])?;
        let set_quant_x_norm = dev.alloc_descriptor_set(&[&x_norm, &q8_1])?;
        let set_quant_attn_out = dev.alloc_descriptor_set(&[&attn_out, &q8_1])?;
        let set_quant_mlp_act = dev.alloc_descriptor_set(&[&mlp_act, &q8_1])?;
        let set_split_qkv = dev.alloc_descriptor_set(&[&qkv, &q_buf, &k_buf, &v_buf])?;
        let set_rope_q = dev.alloc_descriptor_set(&[&q_buf])?;
        let set_rope_k = dev.alloc_descriptor_set(&[&k_buf])?;
        let set_rope_q_dyn = dev.alloc_descriptor_set(&[&q_buf, &decode_state_buf])?;
        let set_rope_k_dyn = dev.alloc_descriptor_set(&[&k_buf, &decode_state_buf])?;
        let set_final_norm = dev.alloc_descriptor_set(&[&x, &output_norm, &x_norm])?;
        let set_lm_head = {
            let a_src = if use_dp4a && matches!(lm_head_kind, WeightKind::Quant(_)) {
                &q8_1
            } else {
                &x_norm
            };
            match &lm_head_separate {
                Some(lm) => dev.alloc_linear_descriptor_set(
                    a_src,
                    &lm.buf,
                    lm.bias.as_ref(),
                    &logits,
                    false,
                )?,
                None => dev.alloc_linear_descriptor_set(a_src, &embed_buf, None, &logits, false)?,
            }
        };
        let set_softcap_logits = dev.alloc_descriptor_set(&[&logits])?;
        let set_argmax1 = dev.alloc_descriptor_set(&[&logits, &pvals, &pidxs])?;
        let set_argmax2 = dev.alloc_descriptor_set(&[&pvals, &pidxs, &argmax_out])?;

        let kv_pipes = KvPipes::for_kv(eff_kv, config.head_dim)?;
        let can_fuse_rope_kv = can_fuse_rope_kv_append(eff_kv, &config);
        let pipe_embed = dev.pipeline_handle(pipe_names::EMBEDDING)?;
        let pipe_quant_q8 = if use_dp4a {
            Some(dev.pipeline_handle(pipe_names::QUANTIZE_Q8_1)?)
        } else {
            None
        };
        let pipe_rms_norm = dev.pipeline_handle(if h.is_multiple_of(4) {
            pipe_names::RMS_NORM_VEC4
        } else {
            pipe_names::RMS_NORM
        })?;
        let pipe_res_rms_norm = dev.pipeline_handle(if h.is_multiple_of(4) {
            pipe_names::RESIDUAL_RMS_NORM_VEC4
        } else {
            pipe_names::RESIDUAL_RMS_NORM
        })?;
        let pipe_qk_rms_norm = dev.pipeline_handle(if config.head_dim.is_multiple_of(4) {
            pipe_names::RMS_NORM_VEC4
        } else {
            pipe_names::RMS_NORM
        })?;
        let pipe_split_qkv = dev.pipeline_handle(pipe_names::SPLIT_QKV)?;
        let pipe_rope = dev.pipeline_handle(pipe_names::ROPE)?;
        let pipe_rope_dyn = dev.pipeline_handle(pipe_names::ROPE_DYN)?;
        let pipe_kv_append = dev.pipeline_handle(kv_pipes.kv_append)?;
        let pipe_kv_append_dyn = dev.pipeline_handle(kv_pipes.kv_append_dyn)?;
        let pipe_rope_kv_append = dev.pipeline_handle(kv_pipes.rope_kv_append)?;
        let pipe_rope_kv_append_dyn = dev.pipeline_handle(kv_pipes.rope_kv_append_dyn)?;
        let pipe_attn = dev.pipeline_handle(kv_pipes.decode_attn)?;
        let pipe_attn_dyn = dev.pipeline_handle(kv_pipes.decode_attn_dyn)?;
        let pipe_gated_split = dev.pipeline_handle(pipe_names::GATED_SPLIT)?;
        let pipe_gated_sep = dev.pipeline_handle(pipe_names::GATED_SEP)?;

        let eps = config.rms_norm_eps;
        let interleaved = u32::from(config.rope_interleaved);
        let is_geglu = u32::from(config.use_geglu);
        let scale = 1.0f32 / (config.head_dim as f32).sqrt();
        let attn_softcap = config.attn_logit_softcap.unwrap_or(0.0);
        let norm_pc = [1u32, h as u32, eps.to_bits(), 0.0f32.to_bits()];
        let qk_norm_pc_q = [
            config.num_attention_heads as u32,
            config.head_dim as u32,
            eps.to_bits(),
            0.0f32.to_bits(),
        ];
        let qk_norm_pc_k = [
            config.num_key_value_heads as u32,
            config.head_dim as u32,
            eps.to_bits(),
            0.0f32.to_bits(),
        ];
        let q8_h_gx = quantize_q8_1_dispatch_x(h, dev.is_sg32_exact());
        let q8_q_gx = quantize_q8_1_dispatch_x(q_dim, dev.is_sg32_exact());
        let q8_i_gx = quantize_q8_1_dispatch_x(inter, dev.is_sg32_exact());
        let rope_q_gx = ((config.num_attention_heads * (config.head_dim / 2)) as u32).div_ceil(256);
        let rope_k_gx = ((config.num_key_value_heads * (config.head_dim / 2)) as u32).div_ceil(256);
        let kv_gx = rope_kv_append_dispatch_x(is_packed_kv(eff_kv), 1, config.num_key_value_heads, config.head_dim);
        let gated_gx = (inter as u32).div_ceil(256);

        let mut decode_ops = Vec::with_capacity(1 + layers.len() * 18 + 1);
        let mut dyn_overrides: Vec<(usize, DecodeOp)> = Vec::with_capacity(layers.len() * 4);
        decode_ops.push(DecodeOp::new(
            pipe_embed,
            set_embed,
            &[1, h as u32, embed_kind as u32, config.embed_scale.to_bits()],
            (h as u32).div_ceil(256),
            ProfileStage::Other,
            false,
            DecodePosPatch::None,
        ));

        for (l_idx, layer) in layers.iter().enumerate() {
            let alloc_linear_set = |dev: &mut VulkanFastDevice,
                                    w: &GpuLinear,
                                    in_f32: &FastBuf,
                                    out_f32: &FastBuf|
             -> Hc4jResult<FastDescriptorSet> {
                let a = if w.needs_q8_1(use_dp4a) { &q8_1 } else { in_f32 };
                dev.alloc_linear_descriptor_set(a, &w.buf, w.bias.as_ref(), out_f32, false)
            };

            if l_idx == 0 {
                let attn_norm = dev.alloc_descriptor_set(&[&x, &layer.attn_norm, &x_norm])?;
                decode_ops.push(DecodeOp::new(
                    pipe_rms_norm,
                    attn_norm,
                    &norm_pc,
                    1,
                    ProfileStage::Norm,
                    true,
                    DecodePosPatch::None,
                ));
            }

            // QKV Projections (attn_norm already materialized into `x_norm`)
            if let Some(ref w) = layer.qkv_proj {
                if w.needs_q8_1(use_dp4a) {
                    decode_ops.push(DecodeOp::new(
                        pipe_quant_q8.expect("q8"),
                        set_quant_x_norm,
                        &[h as u32, 1],
                        q8_h_gx,
                        ProfileStage::QkvProj,
                        true,
                        DecodePosPatch::None,
                    ));
                }
                let qkv_set = alloc_linear_set(&mut dev, w, &x_norm, &qkv)?;
                let qkv_pipe = dev.pipeline_handle(w.gemv_pipeline(use_dp4a))?;
                decode_ops.push(DecodeOp::new(
                    qkv_pipe,
                    qkv_set,
                    &[w.rows as u32, w.cols as u32, u32::from(w.bias.is_some())],
                    w.gemv_gx(use_dp4a),
                    ProfileStage::QkvProj,
                    true,
                    DecodePosPatch::None,
                ));
                let total_qkv = q_dim + 2 * kv_dim;
                decode_ops.push(DecodeOp::new(
                    pipe_split_qkv,
                    set_split_qkv,
                    &[1, q_dim as u32, kv_dim as u32],
                    (total_qkv as u32).div_ceil(256),
                    ProfileStage::QkvProj,
                    true,
                    DecodePosPatch::None,
                ));
            } else {
                let q = layer.q_proj.as_ref().expect("q_proj");
                let k = layer.k_proj.as_ref().expect("k_proj");
                let v = layer.v_proj.as_ref().expect("v_proj");
                if q.needs_q8_1(use_dp4a) || k.needs_q8_1(use_dp4a) || v.needs_q8_1(use_dp4a) {
                    decode_ops.push(DecodeOp::new(
                        pipe_quant_q8.expect("q8"),
                        set_quant_x_norm,
                        &[h as u32, 1],
                        q8_h_gx,
                        ProfileStage::QkvProj,
                        true,
                        DecodePosPatch::None,
                    ));
                }
                for (proj, out_b, first) in [(q, &q_buf, true), (k, &k_buf, false), (v, &v_buf, false)] {
                    let set = alloc_linear_set(&mut dev, proj, &x_norm, out_b)?;
                    let pipe = dev.pipeline_handle(proj.gemv_pipeline(use_dp4a))?;
                    decode_ops.push(DecodeOp::new(
                        pipe,
                        set,
                        &[proj.rows as u32, proj.cols as u32, u32::from(proj.bias.is_some())],
                        proj.gemv_gx(use_dp4a),
                        ProfileStage::QkvProj,
                        first,
                        DecodePosPatch::None,
                    ));
                }
            }

            // Optional QK per-head RMSNorm
            let has_q_norm = layer.q_norm.is_some();
            if let Some(ref qn) = layer.q_norm {
                let qn_set = dev.alloc_descriptor_set(&[&q_buf, qn, &q_buf])?;
                decode_ops.push(DecodeOp::new(
                    pipe_qk_rms_norm,
                    qn_set,
                    &qk_norm_pc_q,
                    config.num_attention_heads as u32,
                    ProfileStage::RopeKv,
                    true,
                    DecodePosPatch::None,
                ));
            }
            if let Some(ref kn) = layer.k_norm {
                let kn_set = dev.alloc_descriptor_set(&[&k_buf, kn, &k_buf])?;
                decode_ops.push(DecodeOp::new(
                    pipe_qk_rms_norm,
                    kn_set,
                    &qk_norm_pc_k,
                    config.num_key_value_heads as u32,
                    ProfileStage::RopeKv,
                    !has_q_norm,
                    DecodePosPatch::None,
                ));
            }

            // RoPE Q + fused rope_kv_append(K, V) (falls back cleanly when F16 NeoX has odd half_dim)
            let theta = config.layer_rope_theta(l_idx);
            let rq_pc = [
                1,
                config.num_attention_heads as u32,
                config.head_dim as u32,
                config.head_dim as u32,
                0,
                theta.to_bits(),
                interleaved,
            ];
            dyn_overrides.push((
                decode_ops.len(),
                DecodeOp::new(
                    pipe_rope_dyn,
                    set_rope_q_dyn,
                    &rq_pc,
                    rope_q_gx,
                    ProfileStage::RopeKv,
                    true,
                    DecodePosPatch::None,
                ),
            ));
            decode_ops.push(DecodeOp::new(
                pipe_rope,
                set_rope_q,
                &rq_pc,
                rope_q_gx,
                ProfileStage::RopeKv,
                true,
                DecodePosPatch::Word4,
            ));
            let kv_append_set = dev.alloc_descriptor_set(&[
                &k_buf,
                &v_buf,
                &k_caches[l_idx],
                &v_caches[l_idx],
            ])?;
            let kv_append_set_dyn = dev.alloc_descriptor_set(&[
                &k_buf,
                &v_buf,
                &k_caches[l_idx],
                &v_caches[l_idx],
                &decode_state_buf,
            ])?;
            if can_fuse_rope_kv {
                let rkva_pc = [
                    1,
                    config.num_key_value_heads as u32,
                    config.head_dim as u32,
                    config.head_dim as u32,
                    cap as u32,
                    0,
                    theta.to_bits(),
                    interleaved,
                ];
                dyn_overrides.push((
                    decode_ops.len(),
                    DecodeOp::new(
                        pipe_rope_kv_append_dyn,
                        kv_append_set_dyn,
                        &rkva_pc,
                        kv_gx,
                        ProfileStage::RopeKv,
                        false,
                        DecodePosPatch::None,
                    ),
                ));
                decode_ops.push(DecodeOp::new(
                    pipe_rope_kv_append,
                    kv_append_set,
                    &rkva_pc,
                    kv_gx,
                    ProfileStage::RopeKv,
                    false,
                    DecodePosPatch::Word5,
                ));
            } else {
                let rk_pc = [
                    1,
                    config.num_key_value_heads as u32,
                    config.head_dim as u32,
                    config.head_dim as u32,
                    0,
                    theta.to_bits(),
                    interleaved,
                ];
                dyn_overrides.push((
                    decode_ops.len(),
                    DecodeOp::new(
                        pipe_rope_dyn,
                        set_rope_k_dyn,
                        &rk_pc,
                        rope_k_gx,
                        ProfileStage::RopeKv,
                        false,
                        DecodePosPatch::None,
                    ),
                ));
                decode_ops.push(DecodeOp::new(
                    pipe_rope,
                    set_rope_k,
                    &rk_pc,
                    rope_k_gx,
                    ProfileStage::RopeKv,
                    false,
                    DecodePosPatch::Word4,
                ));
                let kva_pc = [1, config.num_key_value_heads as u32, config.head_dim as u32, cap as u32, 0];
                dyn_overrides.push((
                    decode_ops.len(),
                    DecodeOp::new(
                        pipe_kv_append_dyn,
                        kv_append_set_dyn,
                        &kva_pc,
                        kv_gx,
                        ProfileStage::RopeKv,
                        true,
                        DecodePosPatch::None,
                    ),
                ));
                decode_ops.push(DecodeOp::new(
                    pipe_kv_append,
                    kv_append_set,
                    &kva_pc,
                    kv_gx,
                    ProfileStage::RopeKv,
                    true,
                    DecodePosPatch::Word4,
                ));
            }

            // Single-pass coalesced warp-cooperative GQA decode attention
            let attn_set = dev.alloc_descriptor_set(&[
                &q_buf,
                &k_caches[l_idx],
                &v_caches[l_idx],
                &attn_out,
            ])?;
            let attn_set_dyn = dev.alloc_descriptor_set(&[
                &q_buf,
                &k_caches[l_idx],
                &v_caches[l_idx],
                &attn_out,
                &decode_state_buf,
            ])?;
            let sliding_w = if config.is_sliding_layer(l_idx) {
                config.sliding_window.unwrap_or(0)
            } else {
                0
            };
            let attn_pc = [
                1,
                config.num_attention_heads as u32,
                config.num_key_value_heads as u32,
                config.head_dim as u32,
                cap as u32,
                0,
                sliding_w as u32,
                scale.to_bits(),
                attn_softcap.to_bits(),
            ];
            dyn_overrides.push((
                decode_ops.len(),
                DecodeOp::new(
                    pipe_attn_dyn,
                    attn_set_dyn,
                    &attn_pc,
                    config.num_attention_heads as u32,
                    ProfileStage::Attention,
                    true,
                    DecodePosPatch::None,
                ),
            ));
            decode_ops.push(DecodeOp::new(
                pipe_attn,
                attn_set,
                &attn_pc,
                config.num_attention_heads as u32,
                ProfileStage::Attention,
                true,
                DecodePosPatch::Word5,
            ));

            // O projection
            if layer.o_proj.needs_q8_1(use_dp4a) {
                decode_ops.push(DecodeOp::new(
                    pipe_quant_q8.expect("q8"),
                    set_quant_attn_out,
                    &[q_dim as u32, 1],
                    q8_q_gx,
                    ProfileStage::OProj,
                    true,
                    DecodePosPatch::None,
                ));
            }
            let o_proj_set = alloc_linear_set(&mut dev, &layer.o_proj, &attn_out, &o_out)?;
            let o_proj_pipe = dev.pipeline_handle(layer.o_proj.gemv_pipeline(use_dp4a))?;
            decode_ops.push(DecodeOp::new(
                o_proj_pipe,
                o_proj_set,
                &[
                    layer.o_proj.rows as u32,
                    layer.o_proj.cols as u32,
                    u32::from(layer.o_proj.bias.is_some()),
                ],
                layer.o_proj.gemv_gx(use_dp4a),
                ProfileStage::OProj,
                true,
                DecodePosPatch::None,
            ));

            if let Some(ref pn) = layer.post_attn_norm {
                let pa_set = dev.alloc_descriptor_set(&[&o_out, pn, &o_out])?;
                decode_ops.push(DecodeOp::new(
                    pipe_rms_norm,
                    pa_set,
                    &norm_pc,
                    1,
                    ProfileStage::Norm,
                    true,
                    DecodePosPatch::None,
                ));
            }

            // Fused Residual Add + FFN RMSNorm
            let res_ffn_norm = dev.alloc_descriptor_set(&[&x, &o_out, &layer.ffn_norm, &x_norm])?;
            decode_ops.push(DecodeOp::new(
                pipe_res_rms_norm,
                res_ffn_norm,
                &norm_pc,
                1,
                ProfileStage::Norm,
                true,
                DecodePosPatch::None,
            ));

            // MLP Gate + Up + Gated Activation
            if let Some(ref gu) = layer.gate_up_proj {
                if gu.needs_q8_1(use_dp4a) {
                    decode_ops.push(DecodeOp::new(
                        pipe_quant_q8.expect("q8"),
                        set_quant_x_norm,
                        &[h as u32, 1],
                        q8_h_gx,
                        ProfileStage::Mlp,
                        true,
                        DecodePosPatch::None,
                    ));
                }
                let gu_set = alloc_linear_set(&mut dev, gu, &x_norm, &gate_up)?;
                let gu_pipe = dev.pipeline_handle(gu.gemv_pipeline(use_dp4a))?;
                decode_ops.push(DecodeOp::new(
                    gu_pipe,
                    gu_set,
                    &[gu.rows as u32, gu.cols as u32, 0],
                    gu.gemv_gx(use_dp4a),
                    ProfileStage::Mlp,
                    true,
                    DecodePosPatch::None,
                ));
                let gated_act = dev.alloc_descriptor_set(&[&gate_up, &mlp_act])?;
                decode_ops.push(DecodeOp::new(
                    pipe_gated_split,
                    gated_act,
                    &[1, inter as u32, is_geglu],
                    gated_gx,
                    ProfileStage::Mlp,
                    true,
                    DecodePosPatch::None,
                ));
            } else {
                let g = layer.gate_proj.as_ref().expect("gate");
                let u = layer.up_proj.as_ref().expect("up");
                if g.needs_q8_1(use_dp4a) || u.needs_q8_1(use_dp4a) {
                    decode_ops.push(DecodeOp::new(
                        pipe_quant_q8.expect("q8"),
                        set_quant_x_norm,
                        &[h as u32, 1],
                        q8_h_gx,
                        ProfileStage::Mlp,
                        true,
                        DecodePosPatch::None,
                    ));
                }
                let g_set = alloc_linear_set(&mut dev, g, &x_norm, &gate)?;
                let g_pipe = dev.pipeline_handle(g.gemv_pipeline(use_dp4a))?;
                decode_ops.push(DecodeOp::new(
                    g_pipe,
                    g_set,
                    &[g.rows as u32, g.cols as u32, 0],
                    g.gemv_gx(use_dp4a),
                    ProfileStage::Mlp,
                    true,
                    DecodePosPatch::None,
                ));
                let u_set = alloc_linear_set(&mut dev, u, &x_norm, &up)?;
                let u_pipe = dev.pipeline_handle(u.gemv_pipeline(use_dp4a))?;
                decode_ops.push(DecodeOp::new(
                    u_pipe,
                    u_set,
                    &[u.rows as u32, u.cols as u32, 0],
                    u.gemv_gx(use_dp4a),
                    ProfileStage::Mlp,
                    false,
                    DecodePosPatch::None,
                ));
                let gated_act = dev.alloc_descriptor_set(&[&gate, &up, &mlp_act])?;
                decode_ops.push(DecodeOp::new(
                    pipe_gated_sep,
                    gated_act,
                    &[1, inter as u32, is_geglu],
                    gated_gx,
                    ProfileStage::Mlp,
                    true,
                    DecodePosPatch::None,
                ));
            }

            // Down projection
            if layer.down_proj.needs_q8_1(use_dp4a) {
                decode_ops.push(DecodeOp::new(
                    pipe_quant_q8.expect("q8"),
                    set_quant_mlp_act,
                    &[inter as u32, 1],
                    q8_i_gx,
                    ProfileStage::Mlp,
                    true,
                    DecodePosPatch::None,
                ));
            }
            let down_set = alloc_linear_set(&mut dev, &layer.down_proj, &mlp_act, &down_out)?;
            let down_pipe = dev.pipeline_handle(layer.down_proj.gemv_pipeline(use_dp4a))?;
            decode_ops.push(DecodeOp::new(
                down_pipe,
                down_set,
                &[layer.down_proj.rows as u32, layer.down_proj.cols as u32, 0],
                layer.down_proj.gemv_gx(use_dp4a),
                ProfileStage::Mlp,
                true,
                DecodePosPatch::None,
            ));

            if let Some(ref pn) = layer.post_ffn_norm {
                let pf_set = dev.alloc_descriptor_set(&[&down_out, pn, &down_out])?;
                decode_ops.push(DecodeOp::new(
                    pipe_rms_norm,
                    pf_set,
                    &norm_pc,
                    1,
                    ProfileStage::Norm,
                    true,
                    DecodePosPatch::None,
                ));
            }

            // Fused Residual Add + Next Attn RMSNorm (or Output RMSNorm on last layer)
            let next_norm_w = if l_idx + 1 < layers.len() {
                &layers[l_idx + 1].attn_norm
            } else {
                &output_norm
            };
            let res_next_norm = dev.alloc_descriptor_set(&[&x, &down_out, next_norm_w, &x_norm])?;
            decode_ops.push(DecodeOp::new(
                pipe_res_rms_norm,
                res_next_norm,
                &norm_pc,
                1,
                ProfileStage::Norm,
                true,
                DecodePosPatch::None,
            ));
        }

        if layers.is_empty() {
            decode_ops.push(DecodeOp::new(
                pipe_rms_norm,
                set_final_norm,
                &norm_pc,
                1,
                ProfileStage::Norm,
                true,
                DecodePosPatch::None,
            ));
        }

        let lm_pipe_name = match lm_head_kind {
            WeightKind::F32 => pipe_names::GEMV_F32,
            WeightKind::F16 => pipe_names::GEMV_F16,
            WeightKind::Quant(qt) => {
                if use_dp4a {
                    pipe_names::gemv_dp4a(qt)
                } else {
                    pipe_names::gemv_f32_fb(qt)
                }
            }
        };
        let decode_pipes = DecodePipes {
            quantize_q8_1: pipe_quant_q8,
            softcap_tanh: dev.pipeline_handle(pipe_names::SOFTCAP_TANH)?,
            argmax_stage1: dev.pipeline_handle(pipe_names::ARGMAX_STAGE1)?,
            argmax_stage2: dev.pipeline_handle(pipe_names::ARGMAX_STAGE2)?,
            lm_head: dev.pipeline_handle(lm_pipe_name)?,
        };

        let mut decode_ops_dyn = decode_ops.clone();
        for (idx, op_dyn) in dyn_overrides {
            decode_ops_dyn[idx] = op_dyn;
        }
        let disable_decode_graph =
            std::env::var("HC4X_DISABLE_DECODE_GRAPH").ok().as_deref() == Some("1");

        let runner = Self {
            dev,
            config,
            kv_dtype: eff_kv,
            max_seq_len: cap,
            cur_pos: 0,
            cached_tokens: Vec::new(),
            embed_kind,
            embed_buf,
            _weight_keepalive: vec![output_norm],
            lm_head_separate,
            lm_head_kind,
            layers,
            has_any_quant_layer,
            max_quant_dequant_u32_elems,
            k_caches,
            v_caches,
            scratch: DecodeScratch {
                decode_state_buf,
                x,
                logits,
                argmax_out,
                _keepalive: vec![
                    x_norm, q8_1, qkv, q_buf, k_buf, v_buf, attn_out, o_out, gate_up, gate, up,
                    mlp_act, down_out, pvals, pidxs,
                ],
                set_quant_x_norm,
                set_final_norm,
                set_lm_head,
                set_softcap_logits,
                set_argmax1,
                set_argmax2,
            },
            decode_pipes,
            decode_ops,
            decode_ops_dyn,
            disable_decode_graph,
            decode_cmd_greedy: None,
            decode_cmd_greedy_profiled: None,
            last_profiler: None,
        };

        Ok((runner, tokenizer, template))
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn device_name(&self) -> &str {
        &self.dev.caps().device_name
    }

    pub fn backend_label(&self) -> String {
        format!(
            "Vulkan {}.{}.{} (ash direct{})",
            self.dev.caps().api_version_major,
            self.dev.caps().api_version_minor,
            self.dev.caps().api_version_patch,
            if self.dev.caps().supports_dp4a { ", dp4a" } else { "" }
        )
    }

    pub fn kv_dtype(&self) -> DType {
        self.kv_dtype
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn current_pos(&self) -> usize {
        self.cur_pos
    }

    pub fn cached_tokens(&self) -> &[i32] {
        &self.cached_tokens
    }

    pub fn uses_coopmat(&self) -> bool {
        self.dev.has_coopmat_gemm()
    }

    /// Truncates the active KV-cache cursor in $O(1)$ without reallocating or copying VRAM.
    pub fn truncate_kv_cache(&mut self, new_len: usize) {
        let clamped = new_len.min(self.cur_pos);
        self.cur_pos = clamped;
        self.cached_tokens.truncate(clamped);
    }

    /// Exports a tightly packed host-RAM snapshot of KV prefix `[0..prefix_len]`
    /// (reading strictly the active head slices without copying unused `max_seq_len` tail).
    pub fn export_kv_snapshot(&self, prefix_len: usize) -> Hc4jResult<KvPrefixSnapshot> {
        if prefix_len > self.cur_pos || prefix_len > self.cached_tokens.len() {
            return Err(Hc4jError::InvalidParam(
                "export_kv_snapshot prefix_len exceeds populated KV cache",
            ));
        }
        let elem_bytes = self.kv_dtype.byte_size();
        let nkv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let head_pitch = self.max_seq_len * hd * elem_bytes;
        let slice_bytes = prefix_len * hd * elem_bytes;

        let mut k_layers = Vec::with_capacity(self.k_caches.len());
        let mut v_layers = Vec::with_capacity(self.v_caches.len());
        for (k_buf, v_buf) in self.k_caches.iter().zip(self.v_caches.iter()) {
            let mut k_packed = Vec::with_capacity(nkv * slice_bytes);
            let mut v_packed = Vec::with_capacity(nkv * slice_bytes);
            for h in 0..nkv {
                let off = (h * head_pitch) as u64;
                if slice_bytes > 0 {
                    k_packed.extend_from_slice(&self.dev.download_bytes_at(k_buf, off, slice_bytes)?);
                    v_packed.extend_from_slice(&self.dev.download_bytes_at(v_buf, off, slice_bytes)?);
                }
            }
            k_layers.push(k_packed);
            v_layers.push(v_packed);
        }

        Ok(KvPrefixSnapshot {
            tokens: self.cached_tokens[..prefix_len].to_vec(),
            kv_dtype: self.kv_dtype,
            num_kv_heads: nkv,
            head_dim: hd,
            k_layers,
            v_layers,
        })
    }

    /// Restores a packed [`KvPrefixSnapshot`] directly into each KV head's `[0..prefix_len]`
    /// VRAM region and updates `cur_pos` / `cached_tokens`.
    pub fn restore_kv_snapshot(&mut self, snap: &KvPrefixSnapshot) -> Hc4jResult<()> {
        let prefix_len = snap.tokens.len();
        if snap.kv_dtype != self.kv_dtype
            || snap.num_kv_heads != self.config.num_key_value_heads
            || snap.head_dim != self.config.head_dim
            || snap.k_layers.len() != self.k_caches.len()
            || snap.v_layers.len() != self.v_caches.len()
            || prefix_len > self.max_seq_len
        {
            return Err(Hc4jError::InvalidParam(
                "KvPrefixSnapshot geometry or dtype mismatch",
            ));
        }
        let elem_bytes = self.kv_dtype.byte_size();
        let nkv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let head_pitch = self.max_seq_len * hd * elem_bytes;
        let slice_bytes = prefix_len * hd * elem_bytes;

        for i in 0..self.k_caches.len() {
            if snap.k_layers[i].len() != nkv * slice_bytes
                || snap.v_layers[i].len() != nkv * slice_bytes
            {
                return Err(Hc4jError::InvalidParam(
                    "KvPrefixSnapshot layer byte size mismatch",
                ));
            }
            for h in 0..nkv {
                let src_off = h * slice_bytes;
                let dst_off = (h * head_pitch) as u64;
                if slice_bytes > 0 {
                    self.dev.upload_buf_bytes_at(
                        &self.k_caches[i],
                        dst_off,
                        &snap.k_layers[i][src_off..src_off + slice_bytes],
                    )?;
                    self.dev.upload_buf_bytes_at(
                        &self.v_caches[i],
                        dst_off,
                        &snap.v_layers[i][src_off..src_off + slice_bytes],
                    )?;
                }
            }
        }
        self.cur_pos = prefix_len;
        self.cached_tokens = snap.tokens.clone();
        Ok(())
    }

    pub fn live_vram_bytes(&self) -> u64 {
        self.dev.vram_allocated_bytes()
    }

    pub fn kv_cache_bytes(&self) -> u64 {
        (self.config.num_hidden_layers as u64)
            * 2
            * (self.config.num_key_value_heads as u64)
            * (self.max_seq_len as u64)
            * (self.config.head_dim as u64)
            * (self.kv_dtype.byte_size() as u64)
    }

    pub fn last_profiler(&self) -> Option<&FastOpProfiler> {
        self.last_profiler.as_ref()
    }

    pub fn reset(&mut self) {
        self.cur_pos = 0;
        self.cached_tokens.clear();
    }

    pub fn reset_kv_cache(&mut self) {
        self.cur_pos = 0;
        self.cached_tokens.clear();
    }

    /// Toggles the pre-recorded reusable Decode `VkCommandBuffer` (default: enabled unless
    /// `HC4X_DISABLE_DECODE_GRAPH=1`). Useful for A/B profiling and exact parity verification.
    pub fn set_disable_decode_graph(&mut self, disable: bool) {
        self.disable_decode_graph = disable;
    }

    fn record_lm_head_ops(&mut self, greedy: bool, need_q8_1_quant: bool) -> Hc4jResult<()> {
        let h = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let use_dp4a = self.dev.caps().supports_dp4a;
        let sg32_exact = self.dev.is_sg32_exact();
        let pipes = self.decode_pipes;

        if need_q8_1_quant && use_dp4a && matches!(self.lm_head_kind, WeightKind::Quant(_)) {
            self.dev.dispatch_fast(
                pipes.quantize_q8_1.expect("q8"),
                self.scratch.set_quant_x_norm,
                &[h as u32, 1],
                quantize_q8_1_dispatch_x(h, sg32_exact),
                1,
                1,
                ProfileStage::LmHead,
                true,
            )?;
        }
        let has_bias = u32::from(self.lm_head_separate.as_ref().is_some_and(|w| w.bias.is_some()));
        self.dev.dispatch_fast(
            pipes.lm_head,
            self.scratch.set_lm_head,
            &[vocab as u32, h as u32, has_bias],
            weight_gemv_gx(self.lm_head_kind, vocab, use_dp4a),
            1,
            1,
            ProfileStage::LmHead,
            true,
        )?;
        if let Some(sc) = self.config.final_logit_softcap
            && sc > 0.0
        {
            self.dev.dispatch_fast(
                pipes.softcap_tanh,
                self.scratch.set_softcap_logits,
                &[vocab as u32, sc.to_bits()],
                (vocab as u32).div_ceil(256),
                1,
                1,
                ProfileStage::LmHead,
                true,
            )?;
        }
        if greedy {
            let num_groups = vocab.div_ceil(256).min(256);
            self.dev.dispatch_fast(
                pipes.argmax_stage1,
                self.scratch.set_argmax1,
                &[vocab as u32, num_groups as u32],
                num_groups as u32,
                1,
                1,
                ProfileStage::Argmax,
                true,
            )?;
            self.dev.dispatch_fast(
                pipes.argmax_stage2,
                self.scratch.set_argmax2,
                &[num_groups as u32],
                1,
                1,
                1,
                ProfileStage::Argmax,
                true,
            )?;
        }
        Ok(())
    }

    fn record_decode_graph_greedy(&mut self, profile: bool) -> Hc4jResult<CachedCommandBuffer> {
        self.dev.begin_record_reusable(profile)?;
        for op in &self.decode_ops_dyn {
            self.dev.dispatch_fast(
                op.pipe,
                op.set,
                &op.pc[..op.pc_len as usize],
                op.gx,
                1,
                1,
                op.stage,
                op.barrier_before,
            )?;
        }
        self.record_lm_head_ops(true, true)?;
        self.dev.end_record_reusable(Some((&self.scratch.argmax_out, 4)))
    }

    /// Runs a single decode step `pos` (`M = 1`) in ONE single `vkQueueSubmit`.
    /// For greedy decode (default), replays a pre-recorded reusable `VkCommandBuffer` reading
    /// `[token_id, pos_offset, total_len, 0]` from the 16-byte persistently mapped
    /// `decode_state_buf` (`< 0.05 ms` host submit overhead, zero per-token recording!).
    pub fn decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
        greedy: bool,
        profile: bool,
    ) -> Hc4jResult<(Option<u32>, Option<Vec<f32>>, FastOpProfiler)> {
        if pos >= self.max_seq_len {
            return Err(Hc4jError::InvalidParam("KV cache position exceeds max_seq_len"));
        }
        self.scratch
            .decode_state_buf
            .write_decode_state(token_id, pos as u32)?;

        if greedy && !self.disable_decode_graph {
            let slot = if profile {
                if self.decode_cmd_greedy_profiled.is_none() {
                    let cb = self.record_decode_graph_greedy(true)?;
                    self.decode_cmd_greedy_profiled = Some(cb);
                }
                self.decode_cmd_greedy_profiled.take().expect("cached cb")
            } else {
                if self.decode_cmd_greedy.is_none() {
                    let cb = self.record_decode_graph_greedy(false)?;
                    self.decode_cmd_greedy = Some(cb);
                }
                self.decode_cmd_greedy.take().expect("cached cb")
            };
            let res = self.dev.submit_reusable_read_u32(&slot);
            if profile {
                self.decode_cmd_greedy_profiled = Some(slot);
            } else {
                self.decode_cmd_greedy = Some(slot);
            }
            let (tok, prof) = res?;
            self.cur_pos = pos + 1;
            self.cached_tokens.truncate(pos);
            self.cached_tokens.push(token_id as i32);
            self.last_profiler = Some(prof.clone());
            return Ok((Some(tok), None, prof));
        }

        let pos_u32 = pos as u32;
        self.dev.begin_batch(profile)?;
        for op in &self.decode_ops {
            let mut pc_tmp;
            let pc_slice = match op.pos_patch {
                DecodePosPatch::None => &op.pc[..op.pc_len as usize],
                DecodePosPatch::Word4 => {
                    pc_tmp = op.pc;
                    pc_tmp[4] = pos_u32;
                    &pc_tmp[..op.pc_len as usize]
                }
                DecodePosPatch::Word5 => {
                    pc_tmp = op.pc;
                    pc_tmp[5] = pos_u32;
                    &pc_tmp[..op.pc_len as usize]
                }
            };
            self.dev.dispatch_fast(
                op.pipe,
                op.set,
                pc_slice,
                op.gx,
                1,
                1,
                op.stage,
                op.barrier_before,
            )?;
        }
        let (tok, logits, prof) = self.record_lm_head_and_finish(pos + 1, greedy, true)?;
        self.cached_tokens.truncate(pos);
        self.cached_tokens.push(token_id as i32);
        Ok((tok, logits, prof))
    }

    fn record_lm_head_and_finish(
        &mut self,
        new_cur_pos: usize,
        greedy: bool,
        need_q8_1_quant: bool,
    ) -> Hc4jResult<(Option<u32>, Option<Vec<f32>>, FastOpProfiler)> {
        let vocab = self.config.vocab_size;
        self.record_lm_head_ops(greedy, need_q8_1_quant)?;
        if greedy {
            let (tok, prof) = self.dev.submit_batch_read_u32(&self.scratch.argmax_out)?;
            self.cur_pos = new_cur_pos;
            self.last_profiler = Some(prof.clone());
            Ok((Some(tok), None, prof))
        } else {
            let prof = self.dev.submit_batch_sync()?;
            self.cur_pos = new_cur_pos;
            let logits = self.dev.download_f32(&self.scratch.logits, vocab)?;
            self.last_profiler = Some(prof.clone());
            Ok((None, Some(logits), prof))
        }
    }

    /// Runs Prompt Prefill for `tokens` starting at `start_pos` in bounded `CHUNK=128`
    /// batches using single-`VkCommandBuffer` execution, `dequant_to_f16 + matmul_f32_f16_tiled`
    /// Prefill GEMM, and FlashAttention online-softmax, returning the final token's prediction!
    pub fn prefill_last(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        greedy: bool,
        profile: bool,
    ) -> Hc4jResult<(Option<u32>, Option<Vec<f32>>, FastOpProfiler)> {
        if tokens.is_empty() {
            return Err(Hc4jError::InvalidParam("prefill requires at least 1 token"));
        }
        if start_pos + tokens.len() > self.max_seq_len {
            return Err(Hc4jError::InvalidParam("prefill exceeds max_seq_len KV cache"));
        }
        if tokens.len() == 1 {
            return self.decode_step(tokens[0], start_pos, greedy, profile);
        }

        const CHUNK: usize = 128;
        let max_m = tokens.len().min(CHUNK);
        let h = self.config.hidden_size;
        let q_dim = self.config.num_attention_heads * self.config.head_dim;
        let kv_dim = self.config.num_key_value_heads * self.config.head_dim;
        let inter = self.config.intermediate_size;
        let eps = self.config.rms_norm_eps;
        let is_packed = is_packed_kv(self.kv_dtype);
        let can_fuse_rope_kv = can_fuse_rope_kv_append(self.kv_dtype, &self.config);
        let kv_pipes = KvPipes::for_kv(self.kv_dtype, self.config.head_dim)?;
        let kv_append_pipe = kv_pipes.kv_append;
        let rope_kv_append_pipe = kv_pipes.rope_kv_append;
        let attn_pipe = kv_pipes.prefill_attn;
        let is_geglu = u32::from(self.config.use_geglu);
        let interleaved = u32::from(self.config.rope_interleaved);
        let scale = 1.0f32 / (self.config.head_dim as f32).sqrt();
        let attn_softcap = self.config.attn_logit_softcap.unwrap_or(0.0);

        let tok_buf = self.dev.alloc_device((max_m * 4) as u64)?;
        let xp = self.dev.alloc_device((max_m * h * 4) as u64)?;
        let xnp = self.dev.alloc_device((max_m * h * 4) as u64)?;
        let qkvp = self.dev.alloc_device((max_m * (q_dim + 2 * kv_dim) * 4) as u64)?;
        let qp = self.dev.alloc_device((max_m * q_dim * 4) as u64)?;
        let kp = self.dev.alloc_device((max_m * kv_dim * 4) as u64)?;
        let vp = self.dev.alloc_device((max_m * kv_dim * 4) as u64)?;
        let attnp = self.dev.alloc_device((max_m * q_dim * 4) as u64)?;
        let op = self.dev.alloc_device((max_m * h * 4) as u64)?;
        let gup = self.dev.alloc_device((max_m * 2 * inter * 4) as u64)?;
        let gp = self.dev.alloc_device((max_m * inter * 4) as u64)?;
        let up = self.dev.alloc_device((max_m * inter * 4) as u64)?;
        let actp = self.dev.alloc_device((max_m * inter * 4) as u64)?;
        let downp = self.dev.alloc_device((max_m * h * 4) as u64)?;
        let deq_scratch = if self.has_any_quant_layer && self.max_quant_dequant_u32_elems > 0 {
            Some(self.dev.alloc_device((self.max_quant_dequant_u32_elems * 4) as u64)?)
        } else {
            None
        };
        let use_coopmat_chunk = self.dev.has_coopmat_gemm() && CHUNK >= 16;
        let xnp_f16 = if use_coopmat_chunk {
            Some(self.dev.alloc_device((max_m * h * 2).max(16) as u64)?)
        } else {
            None
        };
        let attnp_f16 = if use_coopmat_chunk {
            Some(self.dev.alloc_device((max_m * q_dim * 2).max(16) as u64)?)
        } else {
            None
        };
        let actp_f16 = if use_coopmat_chunk {
            Some(self.dev.alloc_device((max_m * inter * 2).max(16) as u64)?)
        } else {
            None
        };

        let mut total_prof = FastOpProfiler::default();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk = &tokens[offset..tokens.len().min(offset + CHUNK)];
            let m = chunk.len();
            let pos = start_pos + offset;
            let is_last_chunk = offset + m == tokens.len();
            let use_coopmat = use_coopmat_chunk && m >= 16;
            let use_coopmat_q4k = self.dev.has_coopmat_q4k_gemm() && use_coopmat;
            let use_coopmat_q6k = self.dev.has_coopmat_q6k_gemm() && use_coopmat;
            let pick_f16_tile = |dev: &VulkanFastDevice, n: usize| -> (&'static str, u32, u32) {
                match select_coopmat_tile(m as u32, n as u32) {
                    CoopMatTile::Tile64x64 if dev.has_coopmat_f16_64x64() => {
                        (pipe_names::COOPMAT_GEMM_F16_64X64, 64, 64)
                    }
                    CoopMatTile::Tile64x64 | CoopMatTile::Tile64x128 if dev.has_coopmat_f16_bm64() => {
                        (pipe_names::COOPMAT_GEMM_F16_64, 64, 128)
                    }
                    _ => (pipe_names::COOPMAT_GEMM_F16, 128, 128),
                }
            };
            let pick_q4k_tile = |dev: &VulkanFastDevice, n: usize| -> (&'static str, u32, u32) {
                match select_coopmat_tile(m as u32, n as u32) {
                    CoopMatTile::Tile64x64 if dev.has_coopmat_q4k_64x64() => {
                        (pipe_names::COOPMAT_GEMM_Q4K_64X64, 64, 64)
                    }
                    CoopMatTile::Tile64x64 | CoopMatTile::Tile64x128 if dev.has_coopmat_q4k_bm64() => {
                        (pipe_names::COOPMAT_GEMM_Q4K_64, 64, 128)
                    }
                    _ => (pipe_names::COOPMAT_GEMM_Q4K, 128, 128),
                }
            };
            let pick_q6k_tile = |dev: &VulkanFastDevice, n: usize| -> (&'static str, u32, u32) {
                match select_coopmat_tile(m as u32, n as u32) {
                    CoopMatTile::Tile64x64 if dev.has_coopmat_q6k_64x64() => {
                        (pipe_names::COOPMAT_GEMM_Q6K_64X64, 64, 64)
                    }
                    CoopMatTile::Tile64x64 | CoopMatTile::Tile64x128 if dev.has_coopmat_q6k_bm64() => {
                        (pipe_names::COOPMAT_GEMM_Q6K_64, 64, 128)
                    }
                    _ => (pipe_names::COOPMAT_GEMM_Q6K, 128, 128),
                }
            };

            self.dev.upload_u32(&tok_buf, chunk)?;
            self.dev.begin_batch(profile)?;

            let set_embed = self.dev.alloc_transient_descriptor_set(&[&tok_buf, &self.embed_buf, &xp])?;
            self.dev.dispatch(
                pipe_names::EMBEDDING,
                set_embed,
                &push_words(&[
                    m as u32,
                    h as u32,
                    self.embed_kind as u32,
                    self.config.embed_scale.to_bits(),
                ]),
                ((m * h) as u32).div_ceil(256),
                1,
                1,
                ProfileStage::Other,
                false,
            )?;

            let norm_h_pipe = if h.is_multiple_of(4) {
                pipe_names::RMS_NORM_VEC4
            } else {
                pipe_names::RMS_NORM
            };
            let res_norm_h_pipe = if h.is_multiple_of(4) {
                pipe_names::RESIDUAL_RMS_NORM_VEC4
            } else {
                pipe_names::RESIDUAL_RMS_NORM
            };
            let norm_qk_pipe = if self.config.head_dim.is_multiple_of(4) {
                pipe_names::RMS_NORM_VEC4
            } else {
                pipe_names::RMS_NORM
            };

            for l in 0..self.layers.len() {
                if l == 0 {
                    let set_an = self.dev.alloc_transient_descriptor_set(&[&xp, &self.layers[l].attn_norm, &xnp])?;
                    self.dev.dispatch(
                        norm_h_pipe,
                        set_an,
                        &push_words(&[m as u32, h as u32, eps.to_bits(), 0.0f32.to_bits()]),
                        m as u32,
                        1,
                        1,
                        ProfileStage::Norm,
                        true,
                    )?;
                }

                let dispatch_cast_f16 = |dev: &mut VulkanFastDevice,
                                         in_f32: &FastBuf,
                                         out_f16: &FastBuf,
                                         elems: usize,
                                         stage: ProfileStage|
                 -> Hc4jResult<()> {
                    let n_pairs = elems / 2;
                    let set_cast = dev.alloc_transient_descriptor_set(&[in_f32, out_f16])?;
                    dev.dispatch(
                        pipe_names::CAST_F32_TO_F16,
                        set_cast,
                        &push_words(&[n_pairs as u32]),
                        (n_pairs as u32).div_ceil(256),
                        1,
                        1,
                        stage,
                        true,
                    )
                };

                let uses_deq_scratch = |w: &GpuLinear, has_f16_in: bool| -> bool {
                    let use_cm = use_coopmat && has_f16_in && w.cols.is_multiple_of(8);
                    match w.kind {
                        WeightKind::Quant(QuantType::Q4_K)
                            if use_cm && use_coopmat_q4k && w.cols.is_multiple_of(256) =>
                        {
                            false
                        }
                        WeightKind::Quant(QuantType::Q6_K)
                            if use_cm && use_coopmat_q6k && w.cols.is_multiple_of(256) =>
                        {
                            false
                        }
                        WeightKind::Quant(_) => true,
                        WeightKind::F16 | WeightKind::F32 => false,
                    }
                };

                let dispatch_prefill_linear = |dev: &mut VulkanFastDevice,
                                               w: &GpuLinear,
                                               in_b: &FastBuf,
                                               in_f16: Option<&FastBuf>,
                                               out_b: &FastBuf,
                                               stage: ProfileStage,
                                               barrier_before: bool|
                 -> Hc4jResult<()> {
                    let has_bias = u32::from(w.bias.is_some());
                    let use_cm = use_coopmat && in_f16.is_some() && w.cols.is_multiple_of(8);
                    match w.kind {
                        WeightKind::F32 => {
                            let set = dev.alloc_linear_descriptor_set(in_b, &w.buf, w.bias.as_ref(), out_b, true)?;
                            dev.dispatch(
                                pipe_names::MATMUL_F32_F32,
                                set,
                                &push_words(&[m as u32, w.cols as u32, w.rows as u32, has_bias]),
                                (w.rows as u32).div_ceil(64),
                                (m as u32).div_ceil(64),
                                1,
                                stage,
                                barrier_before,
                            )
                        }
                        WeightKind::F16 => {
                            if use_cm {
                                let a16 = in_f16.expect("in_f16");
                                let (pipe, bm, bn) = pick_f16_tile(dev, w.rows);
                                let set = dev.alloc_linear_descriptor_set(a16, &w.buf, w.bias.as_ref(), out_b, true)?;
                                dev.dispatch(
                                    pipe,
                                    set,
                                    &push_words(&[m as u32, w.cols as u32, w.rows as u32, has_bias]),
                                    (w.rows as u32).div_ceil(bn),
                                    (m as u32).div_ceil(bm),
                                    1,
                                    stage,
                                    barrier_before,
                                )
                            } else {
                                let set = dev.alloc_linear_descriptor_set(in_b, &w.buf, w.bias.as_ref(), out_b, true)?;
                                dev.dispatch(
                                    pipe_names::MATMUL_F32_F16,
                                    set,
                                    &push_words(&[m as u32, w.cols as u32, w.rows as u32, has_bias]),
                                    (w.rows as u32).div_ceil(64),
                                    (m as u32).div_ceil(32),
                                    1,
                                    stage,
                                    barrier_before,
                                )
                            }
                        }
                        WeightKind::Quant(QuantType::Q4_K)
                            if use_cm && use_coopmat_q4k && w.cols.is_multiple_of(256) =>
                        {
                            let a16 = in_f16.expect("in_f16");
                            let (pipe, bm, bn) = pick_q4k_tile(dev, w.rows);
                            let set_mm = dev.alloc_linear_descriptor_set(a16, &w.buf, w.bias.as_ref(), out_b, true)?;
                            dev.dispatch(
                                pipe,
                                set_mm,
                                &push_words(&[m as u32, w.cols as u32, w.rows as u32, has_bias]),
                                (w.rows as u32).div_ceil(bn),
                                (m as u32).div_ceil(bm),
                                1,
                                stage,
                                barrier_before,
                            )
                        }
                        WeightKind::Quant(QuantType::Q6_K)
                            if use_cm && use_coopmat_q6k && w.cols.is_multiple_of(256) =>
                        {
                            let a16 = in_f16.expect("in_f16");
                            let (pipe, bm, bn) = pick_q6k_tile(dev, w.rows);
                            let set_mm = dev.alloc_linear_descriptor_set(a16, &w.buf, w.bias.as_ref(), out_b, true)?;
                            dev.dispatch(
                                pipe,
                                set_mm,
                                &push_words(&[m as u32, w.cols as u32, w.rows as u32, has_bias]),
                                (w.rows as u32).div_ceil(bn),
                                (m as u32).div_ceil(bm),
                                1,
                                stage,
                                barrier_before,
                            )
                        }
                        WeightKind::Quant(qt) => {
                            let dq = deq_scratch.as_ref().expect("deq_scratch");
                            let set_dq = dev.alloc_transient_descriptor_set(&[&w.buf, dq])?;
                            dev.dispatch(
                                pipe_names::dequant_f16(qt),
                                set_dq,
                                &push_words(&[w.rows as u32, w.cols as u32]),
                                dequant_dispatch_x(qt, w.rows, w.cols),
                                1,
                                1,
                                stage,
                                barrier_before,
                            )?;
                            if use_cm {
                                let a16 = in_f16.expect("in_f16");
                                let (pipe, bm, bn) = pick_f16_tile(dev, w.rows);
                                let set_mm = dev.alloc_linear_descriptor_set(a16, dq, w.bias.as_ref(), out_b, true)?;
                                dev.dispatch(
                                    pipe,
                                    set_mm,
                                    &push_words(&[m as u32, w.cols as u32, w.rows as u32, has_bias]),
                                    (w.rows as u32).div_ceil(bn),
                                    (m as u32).div_ceil(bm),
                                    1,
                                    stage,
                                    true,
                                )
                            } else {
                                let set_mm = dev.alloc_linear_descriptor_set(in_b, dq, w.bias.as_ref(), out_b, true)?;
                                dev.dispatch(
                                    pipe_names::MATMUL_F32_F16,
                                    set_mm,
                                    &push_words(&[m as u32, w.cols as u32, w.rows as u32, has_bias]),
                                    (w.rows as u32).div_ceil(64),
                                    (m as u32).div_ceil(32),
                                    1,
                                    stage,
                                    true,
                                )
                            }
                        }
                    }
                };

                if use_coopmat && (m * h).is_multiple_of(2) {
                    let xf16 = xnp_f16.as_ref().expect("xnp_f16");
                    dispatch_cast_f16(&mut self.dev, &xnp, xf16, m * h, ProfileStage::QkvProj)?;
                }

                if let Some(ref w_qkv) = self.layers[l].qkv_proj {
                    dispatch_prefill_linear(
                        &mut self.dev,
                        w_qkv,
                        &xnp,
                        xnp_f16.as_ref(),
                        &qkvp,
                        ProfileStage::QkvProj,
                        true,
                    )?;
                    let set_split = self.dev.alloc_transient_descriptor_set(&[&qkvp, &qp, &kp, &vp])?;
                    let total_qkv = m * (q_dim + 2 * kv_dim);
                    self.dev.dispatch(
                        pipe_names::SPLIT_QKV,
                        set_split,
                        &push_words(&[m as u32, q_dim as u32, kv_dim as u32]),
                        (total_qkv as u32).div_ceil(256),
                        1,
                        1,
                        ProfileStage::QkvProj,
                        true,
                    )?;
                } else {
                    let q_w = self.layers[l].q_proj.as_ref().expect("q");
                    let k_w = self.layers[l].k_proj.as_ref().expect("k");
                    let v_w = self.layers[l].v_proj.as_ref().expect("v");
                    let has_f16 = xnp_f16.is_some();
                    let mut deq_busy = uses_deq_scratch(q_w, has_f16);
                    dispatch_prefill_linear(&mut self.dev, q_w, &xnp, xnp_f16.as_ref(), &qp, ProfileStage::QkvProj, true)?;
                    let k_bar = deq_busy && uses_deq_scratch(k_w, has_f16);
                    deq_busy = deq_busy || uses_deq_scratch(k_w, has_f16);
                    dispatch_prefill_linear(&mut self.dev, k_w, &xnp, xnp_f16.as_ref(), &kp, ProfileStage::QkvProj, k_bar)?;
                    let v_bar = deq_busy && uses_deq_scratch(v_w, has_f16);
                    dispatch_prefill_linear(&mut self.dev, v_w, &xnp, xnp_f16.as_ref(), &vp, ProfileStage::QkvProj, v_bar)?;
                }

                if let Some(ref qn) = self.layers[l].q_norm {
                    let s_qn = self.dev.alloc_transient_descriptor_set(&[&qp, qn, &qp])?;
                    self.dev.dispatch(
                        norm_qk_pipe,
                        s_qn,
                        &push_words(&[
                            (m * self.config.num_attention_heads) as u32,
                            self.config.head_dim as u32,
                            eps.to_bits(),
                            0.0f32.to_bits(),
                        ]),
                        (m * self.config.num_attention_heads) as u32,
                        1,
                        1,
                        ProfileStage::RopeKv,
                        true,
                    )?;
                }
                if let Some(ref kn) = self.layers[l].k_norm {
                    let s_kn = self.dev.alloc_transient_descriptor_set(&[&kp, kn, &kp])?;
                    self.dev.dispatch(
                        norm_qk_pipe,
                        s_kn,
                        &push_words(&[
                            (m * self.config.num_key_value_heads) as u32,
                            self.config.head_dim as u32,
                            eps.to_bits(),
                            0.0f32.to_bits(),
                        ]),
                        (m * self.config.num_key_value_heads) as u32,
                        1,
                        1,
                        ProfileStage::RopeKv,
                        self.layers[l].q_norm.is_none(),
                    )?;
                }

                let theta = self.config.layer_rope_theta(l);
                let s_rq = self.dev.alloc_transient_descriptor_set(&[&qp])?;
                let rq_pairs = m * self.config.num_attention_heads * (self.config.head_dim / 2);
                self.dev.dispatch(
                    pipe_names::ROPE,
                    s_rq,
                    &push_words(&[
                        m as u32,
                        self.config.num_attention_heads as u32,
                        self.config.head_dim as u32,
                        self.config.head_dim as u32,
                        pos as u32,
                        theta.to_bits(),
                        interleaved,
                    ]),
                    (rq_pairs as u32).div_ceil(256),
                    1,
                    1,
                    ProfileStage::RopeKv,
                    true,
                )?;
                let s_kva = self.dev.alloc_transient_descriptor_set(&[
                    &kp,
                    &vp,
                    &self.k_caches[l],
                    &self.v_caches[l],
                ])?;
                let kv_gx = rope_kv_append_dispatch_x(
                    is_packed,
                    m,
                    self.config.num_key_value_heads,
                    self.config.head_dim,
                );
                if can_fuse_rope_kv {
                    self.dev.dispatch(
                        rope_kv_append_pipe,
                        s_kva,
                        &push_words(&[
                            m as u32,
                            self.config.num_key_value_heads as u32,
                            self.config.head_dim as u32,
                            self.config.head_dim as u32,
                            self.max_seq_len as u32,
                            pos as u32,
                            theta.to_bits(),
                            interleaved,
                        ]),
                        kv_gx,
                        1,
                        1,
                        ProfileStage::RopeKv,
                        false,
                    )?;
                } else {
                    let s_rk = self.dev.alloc_transient_descriptor_set(&[&kp])?;
                    let rk_pairs = m * self.config.num_key_value_heads * (self.config.head_dim / 2);
                    self.dev.dispatch(
                        pipe_names::ROPE,
                        s_rk,
                        &push_words(&[
                            m as u32,
                            self.config.num_key_value_heads as u32,
                            self.config.head_dim as u32,
                            self.config.head_dim as u32,
                            pos as u32,
                            theta.to_bits(),
                            interleaved,
                        ]),
                        (rk_pairs as u32).div_ceil(256),
                        1,
                        1,
                        ProfileStage::RopeKv,
                        false,
                    )?;
                    self.dev.dispatch(
                        kv_append_pipe,
                        s_kva,
                        &push_words(&[
                            m as u32,
                            self.config.num_key_value_heads as u32,
                            self.config.head_dim as u32,
                            self.max_seq_len as u32,
                            pos as u32,
                        ]),
                        kv_gx,
                        1,
                        1,
                        ProfileStage::RopeKv,
                        true,
                    )?;
                }

                let sliding_w = if self.config.is_sliding_layer(l) {
                    self.config.sliding_window.unwrap_or(0)
                } else {
                    0
                };
                let s_attn = self.dev.alloc_transient_descriptor_set(&[
                    &qp,
                    &self.k_caches[l],
                    &self.v_caches[l],
                    &attnp,
                ])?;
                self.dev.dispatch(
                    attn_pipe,
                    s_attn,
                    &push_words(&[
                        m as u32,
                        self.config.num_attention_heads as u32,
                        self.config.num_key_value_heads as u32,
                        self.config.head_dim as u32,
                        self.max_seq_len as u32,
                        pos as u32,
                        sliding_w as u32,
                        scale.to_bits(),
                        attn_softcap.to_bits(),
                    ]),
                    self.config.num_attention_heads as u32,
                    m as u32,
                    1,
                    ProfileStage::Attention,
                    true,
                )?;

                if use_coopmat && (m * q_dim).is_multiple_of(2) {
                    let af16 = attnp_f16.as_ref().expect("attnp_f16");
                    dispatch_cast_f16(&mut self.dev, &attnp, af16, m * q_dim, ProfileStage::OProj)?;
                }
                dispatch_prefill_linear(
                    &mut self.dev,
                    &self.layers[l].o_proj,
                    &attnp,
                    attnp_f16.as_ref(),
                    &op,
                    ProfileStage::OProj,
                    true,
                )?;
                if let Some(ref pa) = self.layers[l].post_attn_norm {
                    let s_pa = self.dev.alloc_transient_descriptor_set(&[&op, pa, &op])?;
                    self.dev.dispatch(
                        norm_h_pipe,
                        s_pa,
                        &push_words(&[m as u32, h as u32, eps.to_bits(), 0.0f32.to_bits()]),
                        m as u32,
                        1,
                        1,
                        ProfileStage::Norm,
                        true,
                    )?;
                }

                let s_rfn = self.dev.alloc_transient_descriptor_set(&[
                    &xp,
                    &op,
                    &self.layers[l].ffn_norm,
                    &xnp,
                ])?;
                self.dev.dispatch(
                    res_norm_h_pipe,
                    s_rfn,
                    &push_words(&[m as u32, h as u32, eps.to_bits(), 0.0f32.to_bits()]),
                    m as u32,
                    1,
                    1,
                    ProfileStage::Norm,
                    true,
                )?;

                if use_coopmat && (m * h).is_multiple_of(2) {
                    let xf16 = xnp_f16.as_ref().expect("xnp_f16");
                    dispatch_cast_f16(&mut self.dev, &xnp, xf16, m * h, ProfileStage::Mlp)?;
                }

                if let Some(ref w_gu) = self.layers[l].gate_up_proj {
                    dispatch_prefill_linear(
                        &mut self.dev,
                        w_gu,
                        &xnp,
                        xnp_f16.as_ref(),
                        &gup,
                        ProfileStage::Mlp,
                        true,
                    )?;
                    let s_act = self.dev.alloc_transient_descriptor_set(&[&gup, &actp])?;
                    self.dev.dispatch(
                        pipe_names::GATED_SPLIT,
                        s_act,
                        &push_words(&[m as u32, inter as u32, is_geglu]),
                        ((m * inter) as u32).div_ceil(256),
                        1,
                        1,
                        ProfileStage::Mlp,
                        true,
                    )?;
                } else {
                    let g_w = self.layers[l].gate_proj.as_ref().expect("g");
                    let u_w = self.layers[l].up_proj.as_ref().expect("u");
                    let has_f16 = xnp_f16.is_some();
                    let u_bar = uses_deq_scratch(g_w, has_f16) && uses_deq_scratch(u_w, has_f16);
                    dispatch_prefill_linear(&mut self.dev, g_w, &xnp, xnp_f16.as_ref(), &gp, ProfileStage::Mlp, true)?;
                    dispatch_prefill_linear(&mut self.dev, u_w, &xnp, xnp_f16.as_ref(), &up, ProfileStage::Mlp, u_bar)?;
                    let s_act = self.dev.alloc_transient_descriptor_set(&[&gp, &up, &actp])?;
                    self.dev.dispatch(
                        pipe_names::GATED_SEP,
                        s_act,
                        &push_words(&[m as u32, inter as u32, is_geglu]),
                        ((m * inter) as u32).div_ceil(256),
                        1,
                        1,
                        ProfileStage::Mlp,
                        true,
                    )?;
                }

                if use_coopmat && (m * inter).is_multiple_of(2) {
                    let mf16 = actp_f16.as_ref().expect("actp_f16");
                    dispatch_cast_f16(&mut self.dev, &actp, mf16, m * inter, ProfileStage::Mlp)?;
                }
                dispatch_prefill_linear(
                    &mut self.dev,
                    &self.layers[l].down_proj,
                    &actp,
                    actp_f16.as_ref(),
                    &downp,
                    ProfileStage::Mlp,
                    true,
                )?;
                if let Some(ref pf) = self.layers[l].post_ffn_norm {
                    let s_pf = self.dev.alloc_transient_descriptor_set(&[&downp, pf, &downp])?;
                    self.dev.dispatch(
                        norm_h_pipe,
                        s_pf,
                        &push_words(&[m as u32, h as u32, eps.to_bits(), 0.0f32.to_bits()]),
                        m as u32,
                        1,
                        1,
                        ProfileStage::Norm,
                        true,
                    )?;
                }
                if l + 1 < self.layers.len() {
                    let s_rnn = self.dev.alloc_transient_descriptor_set(&[
                        &xp,
                        &downp,
                        &self.layers[l + 1].attn_norm,
                        &xnp,
                    ])?;
                    self.dev.dispatch(
                        res_norm_h_pipe,
                        s_rnn,
                        &push_words(&[m as u32, h as u32, eps.to_bits(), 0.0f32.to_bits()]),
                        m as u32,
                        1,
                        1,
                        ProfileStage::Norm,
                        true,
                    )?;
                } else {
                    let s_add = self.dev.alloc_transient_descriptor_set(&[&xp, &downp])?;
                    self.dev.dispatch(
                        pipe_names::ADD_IN_PLACE,
                        s_add,
                        &push_words(&[(m * h) as u32]),
                        ((m * h) as u32).div_ceil(256),
                        1,
                        1,
                        ProfileStage::Norm,
                        true,
                    )?;
                }
            }

            if is_last_chunk {
                // Copy ONLY last row [m - 1] into decode `self.scratch.x` so lm_head runs M=1!
                let last_row_byte = ((m - 1) * h * 4) as u64;
                self.dev
                    .cmd_copy_region_in_batch(&xp, last_row_byte, &self.scratch.x, 0, (h * 4) as u64)?;
                self.dev.dispatch(
                    norm_h_pipe,
                    self.scratch.set_final_norm,
                    &push_words(&[1, h as u32, eps.to_bits(), 0.0f32.to_bits()]),
                    1,
                    1,
                    1,
                    ProfileStage::Norm,
                    false,
                )?;
                let (tok, logits, prof) =
                    self.record_lm_head_and_finish(pos + m, greedy, true)?;
                self.dev.reset_transient_pool()?;
                self.cached_tokens.truncate(start_pos);
                self.cached_tokens.extend(tokens.iter().map(|&t| t as i32));
                total_prof.merge(&prof);
                self.last_profiler = Some(total_prof.clone());
                return Ok((tok, logits, total_prof));
            } else {
                let prof = self.dev.submit_batch_sync()?;
                self.dev.reset_transient_pool()?;
                total_prof.merge(&prof);
                offset += m;
            }
        }

        unreachable!("prefill loop always returns on last chunk");
    }

    /// Generates `max_new_tokens` streaming valid UTF-8 chunks via [`StreamDecoder`].
    pub fn generate_stream<F>(
        &mut self,
        tokenizer: &Tokenizer,
        prompt_tokens: &[u32],
        cfg: &GenerationConfig,
        stop_sequences: &[String],
        on_text: F,
    ) -> Hc4jResult<(String, GenerationStats)>
    where
        F: FnMut(&str) -> bool,
    {
        self.reset_kv_cache();
        self.generate_stream_from_cached(tokenizer, prompt_tokens, 0, cfg, stop_sequences, on_text)
    }

    /// Generates `max_new_tokens` reusing an already-populated KV prefix `[0..cached_prefix_len]`,
    /// prefilling ONLY `prompt_tokens[cached_prefix_len..]`.
    pub fn generate_stream_from_cached<F>(
        &mut self,
        tokenizer: &Tokenizer,
        prompt_tokens: &[u32],
        cached_prefix_len: usize,
        cfg: &GenerationConfig,
        stop_sequences: &[String],
        mut on_text: F,
    ) -> Hc4jResult<(String, GenerationStats)>
    where
        F: FnMut(&str) -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err(Hc4jError::InvalidParam("prompt_tokens must not be empty"));
        }
        if cached_prefix_len >= prompt_tokens.len() || cached_prefix_len > self.cur_pos {
            return Err(Hc4jError::InvalidParam(
                "cached_prefix_len must be < prompt_tokens.len() and <= cur_pos",
            ));
        }
        let suffix = &prompt_tokens[cached_prefix_len..];
        let greedy = cfg.sampler.temperature <= 0.0 && (cfg.sampler.repeat_penalty - 1.0).abs() < 1e-6;
        let stop_ids: Vec<u32> = if cfg.stop_token_ids.is_empty() {
            self.config.eos_token_ids.clone()
        } else {
            cfg.stop_token_ids.clone()
        };

        let mut sampler = Sampler::new(cfg.sampler);
        let mut history = prompt_tokens.to_vec();
        let mut generated = Vec::new();
        let mut finish_reason = "length".to_owned();

        let t_prefill = Instant::now();
        let (prefill_tok, prefill_logits, prefill_prof) =
            self.prefill_last(suffix, cached_prefix_len, greedy, cfg.profile)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut next_tok = if let Some(t) = prefill_tok {
            t
        } else {
            let logits = prefill_logits.as_deref().expect("logits");
            sampler.sample(logits, &history)
        };

        let mut decoder = StreamDecoder::new();
        let mut text_out = String::new();
        let mut decode_prof = FastOpProfiler::default();
        let t_decode = Instant::now();

        for step in 0..cfg.max_new_tokens {
            if stop_ids.contains(&next_tok) {
                finish_reason = "stop".to_owned();
                break;
            }
            generated.push(next_tok);
            history.push(next_tok);

            let mut stop_hit = false;
            let chunk = decoder.push(tokenizer, next_tok, true);
            if !chunk.is_empty() {
                text_out.push_str(&chunk);
                for seq in stop_sequences {
                    if !seq.is_empty() && text_out.ends_with(seq.as_str()) {
                        let new_len = text_out.len() - seq.len();
                        text_out.truncate(new_len);
                        stop_hit = true;
                        break;
                    }
                }
                if !stop_hit && !on_text(&chunk) {
                    stop_hit = true;
                }
            }
            if stop_hit {
                finish_reason = "stop".to_owned();
                break;
            }
            if step + 1 >= cfg.max_new_tokens || self.cur_pos >= self.max_seq_len {
                finish_reason = "length".to_owned();
                break;
            }

            let (dtok, dlogits, prof) =
                self.decode_step(next_tok, self.cur_pos, greedy, cfg.profile)?;
            decode_prof.merge(&prof);
            next_tok = if let Some(t) = dtok {
                t
            } else {
                sampler.sample(dlogits.as_deref().expect("logits"), &history)
            };
        }

        let tail = decoder.flush();
        if !tail.is_empty() && finish_reason != "stop" {
            text_out.push_str(&tail);
            let _ = on_text(&tail);
        }

        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let prefill_tok_per_sec = if prefill_ms > 0.0 {
            (suffix.len() as f64) * 1000.0 / prefill_ms
        } else {
            0.0
        };
        let decode_tok_per_sec = if decode_ms > 0.0 && !generated.is_empty() {
            (generated.len() as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };

        let profile_summary = if cfg.profile {
            let mut msg = format!("prefill: {}", prefill_prof.format_summary(suffix.len()));
            if !generated.is_empty() {
                msg.push_str(&format!(
                    " | decode: {}",
                    decode_prof.format_summary(generated.len())
                ));
            }
            Some(msg)
        } else {
            None
        };

        let stats = GenerationStats {
            tokens: generated.clone(),
            prompt_tokens: prompt_tokens.len(),
            cached_prompt_tokens: cached_prefix_len,
            prefill_new_tokens: suffix.len(),
            generated_tokens: generated.len(),
            prefill_ms,
            decode_ms,
            prefill_tok_per_sec,
            decode_tok_per_sec,
            prefill_regime: "VULKAN_FAST".to_owned(),
            decode_regime: "VULKAN_FAST".to_owned(),
            reclaimed_kv_gpus: 0,
            finish_reason,
            live_vram_bytes: self.live_vram_bytes(),
            morph_trace: Vec::new(),
            tp_mlp_ranks: Vec::new(),
            tp_allreduce_count: 0,
            split_kv_workers: 0,
            split_kv_uploaded_bytes: 0,
            kv_dtype: self.kv_dtype,
            backend_name: self.backend_label(),
            profile_summary,
        };

        Ok((text_out, stats))
    }
}
