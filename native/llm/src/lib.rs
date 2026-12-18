//! Standalone zero-JVM, zero-new-dependency Rust LLM inference engine (`hc4x-llm`)
//! built on top of `hc4rs`.

pub mod chat;
pub mod config;
pub mod distributed;
pub mod json;
pub mod runner;
pub mod safetensors;
pub mod sampler;
pub mod tokenizer;
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub mod vulkan_runner;
pub mod weights;

use std::fs;
use std::path::Path;

use hc4rs::io::gguf::{GgufFile, GgufValue};
use hc4rs::{DType, Engine, Hc4jError, Hc4jResult};

pub use chat::{ChatMessage, ChatRole, ChatTemplate};
pub use config::{ModelArch, ModelConfig};
pub use distributed::{DistributedRuntime, DistributedTpMlp, PersistentSplitKv};
pub use json::{JsonValue, escape_json_str};
pub use runner::{GenerationConfig, GenerationStats, LlmRunner};
pub use safetensors::{SafetensorsDType, SafetensorsReader, SafetensorsTensorInfo, SafetensorsWriter};
pub use sampler::{Sampler, SamplerConfig};
pub use tokenizer::{StreamDecoder, Tokenizer};
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub use vulkan_runner::VulkanFastRunner;
pub use weights::{LayerWeights, ModelWeights, WeightMatrix};

/// Runtime execution backend selector for single-GPU / distributed LLM inference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LlmBackend {
    /// Automatically uses bare-metal `vulkan-fast` (`ash`) on supported single-GPU Vulkan hosts,
    /// falling back to `wgpu` for `--distributed` multi-GPU collectives, macOS Metal, or DX12-only.
    #[default]
    Auto,
    /// Forces bare-metal `ash` Vulkan direct-compute (`vulkan-fast`).
    VulkanFast,
    /// Forces the portable `wgpu` compute backend.
    Wgpu,
}

impl LlmBackend {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "vulkan-fast" | "vulkan_fast" | "ash" | "fast" => Ok(Self::VulkanFast),
            "wgpu" => Ok(Self::Wgpu),
            other => Err(format!(
                "unsupported --backend '{other}' (expected auto, vulkan-fast, or wgpu)"
            )),
        }
    }

    pub fn from_env() -> Self {
        std::env::var("HC4X_BACKEND")
            .ok()
            .and_then(|v| Self::parse(&v).ok())
            .unwrap_or(Self::Auto)
    }
}

/// Unified inference runner wrapping either bare-metal [`VulkanFastRunner`] or portable [`LlmRunner`].
pub enum UnifiedLlmRunner {
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    VulkanFast(Box<VulkanFastRunner>),
    Wgpu(Box<LlmRunner>),
}

impl UnifiedLlmRunner {
    /// Loads a model cleanly onto the selected backend without initializing `wgpu` when
    /// `vulkan-fast` is selected. Returns `(runner, tokenizer, chat_template, adapter_name, backend_name)`.
    pub fn load_with_dtype(
        path: impl AsRef<Path>,
        target_dtype: DType,
        max_seq_len: usize,
        kv_dtype: DType,
        requested: LlmBackend,
        distributed_ranks: Option<u32>,
    ) -> Hc4jResult<(Self, Tokenizer, ChatTemplate, String, String)> {
        let path_ref = path.as_ref();
        if requested == LlmBackend::VulkanFast && target_dtype == DType::BF16 {
            return Err(Hc4jError::Unsupported(
                "BF16 weight storage currently requires the wgpu backend",
            ));
        }
        if distributed_ranks.is_some() && requested == LlmBackend::VulkanFast {
            return Err(Hc4jError::InvalidParam(
                "--distributed currently requires --backend wgpu (or auto)",
            ));
        }

        let try_vulkan_fast = distributed_ranks.is_none()
            && target_dtype != DType::BF16
            && matches!(requested, LlmBackend::Auto | LlmBackend::VulkanFast)
            && hc4rs::vulkan_fast::is_available();

        if requested == LlmBackend::VulkanFast && !hc4rs::vulkan_fast::is_available() {
            return Err(Hc4jError::Device(
                "bare-metal vulkan-fast backend is unavailable on this host".to_owned(),
            ));
        }

        #[cfg(any(target_os = "windows", target_os = "linux"))]
        if try_vulkan_fast {
            match VulkanFastRunner::load_with_dtype(path_ref, target_dtype, max_seq_len, kv_dtype) {
                Ok((runner, tokenizer, template)) => {
                    let adapter = runner.device_name().to_owned();
                    let backend = runner.backend_label();
                    return Ok((
                        Self::VulkanFast(Box::new(runner)),
                        tokenizer,
                        template,
                        adapter,
                        backend,
                    ));
                }
                Err(e) if requested == LlmBackend::VulkanFast => return Err(e),
                Err(err) => {
                    eprintln!("[hc4x] vulkan-fast unavailable ({err}); falling back to wgpu");
                }
            }
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        let _ = try_vulkan_fast;

        let model = Model::load_with_dtype(path_ref, target_dtype)?;
        let eff_kv = if !model.config.head_dim.is_multiple_of(2) && kv_dtype == DType::F16 {
            DType::F32
        } else {
            kv_dtype
        };
        let (runner, tokenizer, template) = model.into_runner_with_kv_dtype(max_seq_len, eff_kv)?;
        let info = runner.engine().adapter_info()?;
        let stats = runner.engine().stats()?;
        let backend_str = match stats.backend {
            1 => "Vulkan",
            2 => "Metal",
            3 => "Dx12",
            4 => "OpenGL",
            5 => "WebGPU",
            _ => "wgpu",
        }
        .to_owned();
        Ok((
            Self::Wgpu(Box::new(runner)),
            tokenizer,
            template,
            info.name,
            backend_str,
        ))
    }

    pub fn config(&self) -> &ModelConfig {
        match self {
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            Self::VulkanFast(r) => r.config(),
            Self::Wgpu(r) => r.config(),
        }
    }

    pub fn max_seq_len(&self) -> usize {
        match self {
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            Self::VulkanFast(r) => r.max_seq_len(),
            Self::Wgpu(r) => r.max_seq_len(),
        }
    }

    pub fn live_vram_bytes(&self) -> u64 {
        match self {
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            Self::VulkanFast(r) => r.live_vram_bytes(),
            Self::Wgpu(r) => r.engine().memory_stats().map(|m| m.vram_used).unwrap_or(0),
        }
    }

    pub fn reset_kv_cache(&mut self) {
        match self {
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            Self::VulkanFast(r) => r.reset_kv_cache(),
            Self::Wgpu(r) => r.reset_kv_cache(),
        }
    }

    /// Warms up compute pipelines (including `m >= 16` CoopMat Prefill kernels) and GPU P0 boost
    /// clocks via 2 short 16-token Prefill passes + 2 Decode tokens, then resets KV cache state.
    pub fn warmup(&mut self, bos_token: u32) -> Hc4jResult<()> {
        let warm_len = 16.min(self.max_seq_len()).max(1);
        let warm_prompt = vec![bos_token; warm_len];
        let decode_steps = 2.min(self.max_seq_len());
        match self {
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            Self::VulkanFast(r) => {
                if warm_len > 1 {
                    for _ in 0..2 {
                        let _ = r.prefill_last(&warm_prompt, 0, true, false)?;
                        r.reset_kv_cache();
                    }
                }
                for pos in 0..decode_steps {
                    let _ = r.decode_step(bos_token, pos, true, false)?;
                }
                r.reset_kv_cache();
                Ok(())
            }
            Self::Wgpu(r) => {
                if warm_len > 1 {
                    for _ in 0..2 {
                        let _ = r.forward_prefill_last(&warm_prompt, 0);
                        r.reset_kv_cache();
                    }
                }
                for pos in 0..decode_steps {
                    let _ = r.forward_token(bos_token, pos);
                }
                r.reset_kv_cache();
                r.engine().synchronize()
            }
        }
    }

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
        match self {
            #[cfg(any(target_os = "windows", target_os = "linux"))]
            Self::VulkanFast(r) => r.generate_stream(tokenizer, prompt_tokens, cfg, stop_sequences, on_text),
            Self::Wgpu(r) => r.generate_stream(tokenizer, prompt_tokens, cfg, stop_sequences, on_text),
        }
    }
}

/// Loaded LLM bundle containing config, tokenizer, chat template, and VRAM weights.
pub struct Model {
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    pub chat_template: ChatTemplate,
    pub weights: ModelWeights,
}

impl Model {
    /// Loads a model from a `.gguf` file, a `.safetensors` file, an index JSON, or a HuggingFace model directory.
    /// Floating-point checkpoint weights default to packed `F16`; `F32` and `BF16` are also supported.
    pub fn load(path: impl AsRef<Path>) -> Hc4jResult<Self> {
        Self::load_with_dtype(path, DType::F16)
    }

    /// Loads a model with an explicit target dtype (`F16` or `F32`) for non-quantized checkpoints.
    pub fn load_with_dtype(path: impl AsRef<Path>, target_dtype: DType) -> Hc4jResult<Self> {
        Engine::init()?;
        let p = path.as_ref();
        let is_hf = p.is_dir()
            || p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("json"));

        if is_hf {
            let dir = if p.is_dir() {
                p
            } else {
                p.parent()
                    .ok_or(Hc4jError::InvalidParam("safetensors file has no parent directory"))?
            };
            let config = ModelConfig::from_hf_json_file(dir.join("config.json"))?;
            let weights = ModelWeights::load(p, &config, target_dtype)?;
            let mut tokenizer = Tokenizer::from_hf_json_file(&dir.join("tokenizer.json"))?;
            if tokenizer.bos_token_id.is_none() {
                tokenizer.bos_token_id = config.bos_token_id;
            }
            if tokenizer.eos_token_id.is_none() {
                tokenizer.eos_token_id = config.eos_token_ids.first().copied();
            }
            let tmpl_hint = read_hf_chat_template_hint(dir);
            let chat_template = ChatTemplate::detect(config.arch, tmpl_hint.as_deref());
            Ok(Self {
                config,
                tokenizer,
                chat_template,
                weights,
            })
        } else {
            let gguf = GgufFile::open(p)?;
            let config = ModelConfig::from_gguf(&gguf)?;
            let weights = ModelWeights::from_gguf_with_dtype(&gguf, &config, target_dtype)?;
            let mut tokenizer = Tokenizer::from_gguf(&gguf)?;
            if tokenizer.bos_token_id.is_none() {
                tokenizer.bos_token_id = config.bos_token_id;
            }
            if tokenizer.eos_token_id.is_none() {
                tokenizer.eos_token_id = config.eos_token_ids.first().copied();
            }
            let tmpl_hint = gguf.metadata().get("tokenizer.chat_template").and_then(GgufValue::as_str);
            let chat_template = ChatTemplate::detect(config.arch, tmpl_hint);
            Ok(Self {
                config,
                tokenizer,
                chat_template,
                weights,
            })
        }
    }

    /// Consumes the weights and builds a stateful [`LlmRunner`] paired with its [`Tokenizer`] and [`ChatTemplate`]
    /// (defaulting KV cache dtype to `F16` when `head_dim % 2 == 0`).
    pub fn into_runner(self, max_seq_len: usize) -> Hc4jResult<(LlmRunner, Tokenizer, ChatTemplate)> {
        let runner = LlmRunner::new(self.config, self.weights, max_seq_len)?;
        Ok((runner, self.tokenizer, self.chat_template))
    }

    /// Consumes the weights and builds a stateful [`LlmRunner`] with explicit KV cache dtype (`DType::F16` or `DType::F32`).
    pub fn into_runner_with_kv_dtype(
        self,
        max_seq_len: usize,
        kv_dtype: DType,
    ) -> Hc4jResult<(LlmRunner, Tokenizer, ChatTemplate)> {
        let runner = LlmRunner::new_with_kv_dtype(self.config, self.weights, max_seq_len, kv_dtype)?;
        Ok((runner, self.tokenizer, self.chat_template))
    }
}

/// Runs end-to-end tokenized generation and streams UTF-8 decoded chunks through `on_text`.
pub fn generate_text<F>(
    runner: &mut LlmRunner,
    tokenizer: &Tokenizer,
    prompt: &str,
    add_special_tokens: bool,
    cfg: &GenerationConfig,
    on_text: F,
) -> Hc4jResult<(String, GenerationStats)>
where
    F: FnMut(&str) -> bool,
{
    let prompt_tokens = tokenizer.encode(prompt, add_special_tokens);
    runner.generate_stream(tokenizer, &prompt_tokens, cfg, &[], on_text)
}

fn read_hf_chat_template_hint(dir: &Path) -> Option<String> {
    let raw = fs::read_to_string(dir.join("tokenizer_config.json")).ok()?;
    let json = JsonValue::parse(&raw).ok()?;
    json.get("chat_template")
        .and_then(JsonValue::as_str)
        .map(str::to_owned)
}
