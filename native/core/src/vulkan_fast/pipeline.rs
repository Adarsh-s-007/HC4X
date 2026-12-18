//! Static descriptor pools, push-constant pipeline layouts, single-`VkCommandBuffer`
//! batch recorder, and `VkQueryPool` GPU stage profiler for `vulkan_fast`.

use std::collections::HashMap;
use std::sync::Arc;

use ash::vk;

use crate::{Hc4jError, Hc4jResult};

use super::device::VulkanFastContext;
use super::memory::FastBuf;

/// Maximum storage buffer bindings supported per static descriptor set (`0..MAX_BINDINGS`).
pub const MAX_BINDINGS: usize = 6;

/// Push-constant byte window exposed on every `vulkan_fast` pipeline layout.
pub const MAX_PUSH_BYTES: u32 = 64;

/// High-level decoder/prefill stage buckets for `--profile` GPU timestamp breakdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProfileStage {
    Norm,
    QkvProj,
    RopeKv,
    Attention,
    OProj,
    Mlp,
    LmHead,
    Argmax,
    Other,
}

impl ProfileStage {
    pub fn label(self) -> &'static str {
        match self {
            Self::Norm => "rms_norm",
            Self::QkvProj => "qkv_proj",
            Self::RopeKv => "rope_kv",
            Self::Attention => "attention",
            Self::OProj => "o_proj",
            Self::Mlp => "mlp",
            Self::LmHead => "lm_head",
            Self::Argmax => "argmax",
            Self::Other => "other",
        }
    }
}

/// Accumulated GPU execution times measured via Vulkan `TIMESTAMP` queries plus
/// host command-buffer encoding latency (`cpu_encode_ms`).
#[derive(Clone, Debug, Default)]
pub struct FastOpProfiler {
    pub total_gpu_ms: f64,
    pub cpu_encode_ms: f64,
    pub calls: u64,
    pub norm_ms: f64,
    pub qkv_proj_ms: f64,
    pub rope_kv_ms: f64,
    pub attention_ms: f64,
    pub o_proj_ms: f64,
    pub mlp_ms: f64,
    pub lm_head_ms: f64,
    pub argmax_ms: f64,
    pub other_ms: f64,
    pub recorded_intervals: u64,
    pub dropped_intervals: u64,
}

impl FastOpProfiler {
    pub fn add_sample(&mut self, stage: ProfileStage, ms: f64) {
        self.total_gpu_ms += ms;
        self.recorded_intervals += 1;
        match stage {
            ProfileStage::Norm => self.norm_ms += ms,
            ProfileStage::QkvProj => self.qkv_proj_ms += ms,
            ProfileStage::RopeKv => self.rope_kv_ms += ms,
            ProfileStage::Attention => self.attention_ms += ms,
            ProfileStage::OProj => self.o_proj_ms += ms,
            ProfileStage::Mlp => self.mlp_ms += ms,
            ProfileStage::LmHead => self.lm_head_ms += ms,
            ProfileStage::Argmax => self.argmax_ms += ms,
            ProfileStage::Other => self.other_ms += ms,
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.total_gpu_ms += other.total_gpu_ms;
        self.cpu_encode_ms += other.cpu_encode_ms;
        self.calls += other.calls;
        self.norm_ms += other.norm_ms;
        self.qkv_proj_ms += other.qkv_proj_ms;
        self.rope_kv_ms += other.rope_kv_ms;
        self.attention_ms += other.attention_ms;
        self.o_proj_ms += other.o_proj_ms;
        self.mlp_ms += other.mlp_ms;
        self.lm_head_ms += other.lm_head_ms;
        self.argmax_ms += other.argmax_ms;
        self.other_ms += other.other_ms;
        self.recorded_intervals += other.recorded_intervals;
        self.dropped_intervals += other.dropped_intervals;
    }

    /// Formats a compact per-token stage breakdown when `--profile` is enabled.
    pub fn format_summary(&self, tokens: usize) -> String {
        let denom = tokens.max(1) as f64;
        let trunc = if self.dropped_intervals > 0 {
            format!(" dropped={}", self.dropped_intervals)
        } else {
            String::new()
        };
        format!(
            "GPU timestamps ({} tok): total={:.2}ms/tok cpu_enc={:.2}ms/tok [norm={:.2} qkv={:.2} rope_kv={:.2} attn={:.2} o_proj={:.2} mlp={:.2} lm_head={:.2} argmax={:.2} other={:.2}{}]",
            tokens,
            self.total_gpu_ms / denom,
            self.cpu_encode_ms / denom,
            self.norm_ms / denom,
            self.qkv_proj_ms / denom,
            self.rope_kv_ms / denom,
            self.attention_ms / denom,
            self.o_proj_ms / denom,
            self.mlp_ms / denom,
            self.lm_head_ms / denom,
            self.argmax_ms / denom,
            self.other_ms / denom,
            trunc,
        )
    }
}

/// Pre-resolved Vulkan compute pipeline + layout pair for zero-lookup decode dispatches.
#[derive(Clone, Copy, Debug)]
pub struct FastPipeline {
    pub(crate) pipeline: vk::Pipeline,
    pub(crate) layout: vk::PipelineLayout,
}

// SAFETY: Opaque Vulkan handles synchronized externally by `&mut VulkanFastDevice`.
unsafe impl Send for FastPipeline {}
unsafe impl Sync for FastPipeline {}

struct CachedPipeline {
    pipeline: vk::Pipeline,
    arity: usize,
}

/// Manages descriptor set layouts, pipeline layouts, descriptor pools, and
/// compiled compute pipelines for a `VulkanFastContext`.
pub struct VulkanFastPipelines {
    ctx: Arc<VulkanFastContext>,
    set_layouts: [vk::DescriptorSetLayout; MAX_BINDINGS + 1],
    pipe_layouts: [vk::PipelineLayout; MAX_BINDINGS + 1],
    pools: Vec<vk::DescriptorPool>,
    remaining_sets_in_top_pool: u32,
    transient_pool: vk::DescriptorPool,
    pipelines: HashMap<String, CachedPipeline>,
}

// SAFETY: Synchronized externally by `&mut VulkanFastDevice` / single owner.
unsafe impl Send for VulkanFastPipelines {}
unsafe impl Sync for VulkanFastPipelines {}

impl Drop for VulkanFastPipelines {
    fn drop(&mut self) {
        // SAFETY: Wait for device idle before destroying pipelines, descriptor pools,
        // pipeline layouts, and descriptor set layouts in strict reverse dependency order.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            for (_, p) in self.pipelines.drain() {
                self.ctx.device.destroy_pipeline(p.pipeline, None);
            }
            for pool in self.pools.drain(..) {
                self.ctx.device.destroy_descriptor_pool(pool, None);
            }
            if self.transient_pool != vk::DescriptorPool::null() {
                self.ctx.device.destroy_descriptor_pool(self.transient_pool, None);
            }
            for layout in self.pipe_layouts.iter().copied() {
                if layout != vk::PipelineLayout::null() {
                    self.ctx.device.destroy_pipeline_layout(layout, None);
                }
            }
            for set_layout in self.set_layouts.iter().copied() {
                if set_layout != vk::DescriptorSetLayout::null() {
                    self.ctx.device.destroy_descriptor_set_layout(set_layout, None);
                }
            }
        }
    }
}

impl VulkanFastPipelines {
    pub fn new(ctx: Arc<VulkanFastContext>) -> Hc4jResult<Self> {
        let mut set_layouts = [vk::DescriptorSetLayout::null(); MAX_BINDINGS + 1];
        let mut pipe_layouts = [vk::PipelineLayout::null(); MAX_BINDINGS + 1];

        for arity in 1..=MAX_BINDINGS {
            let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = (0..arity)
                .map(|idx| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(idx as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let dsl = unsafe { ctx.device.create_descriptor_set_layout(&dsl_info, None) }
                .map_err(|e| Hc4jError::Device(format!("create_descriptor_set_layout({arity}): {e:?}")))?;
            set_layouts[arity] = dsl;

            let pc_range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(MAX_PUSH_BYTES)];
            let dsls = [dsl];
            let pl_info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&dsls)
                .push_constant_ranges(&pc_range);
            let pl = unsafe { ctx.device.create_pipeline_layout(&pl_info, None) }
                .map_err(|e| Hc4jError::Device(format!("create_pipeline_layout({arity}): {e:?}")))?;
            pipe_layouts[arity] = pl;
        }

        let trans_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(4096 * MAX_BINDINGS as u32)];
        let trans_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(4096)
            .pool_sizes(&trans_sizes);
        let transient_pool = unsafe { ctx.device.create_descriptor_pool(&trans_info, None) }
            .map_err(|e| Hc4jError::Device(format!("create transient descriptor pool: {e:?}")))?;

        Ok(Self {
            ctx,
            set_layouts,
            pipe_layouts,
            pools: Vec::new(),
            remaining_sets_in_top_pool: 0,
            transient_pool,
            pipelines: HashMap::new(),
        })
    }

    fn push_new_pool(&mut self) -> Hc4jResult<()> {
        const SETS_PER_POOL: u32 = 1024;
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(SETS_PER_POOL * MAX_BINDINGS as u32)];
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(SETS_PER_POOL)
            .pool_sizes(&pool_sizes);
        let pool = unsafe { self.ctx.device.create_descriptor_pool(&info, None) }
            .map_err(|e| Hc4jError::Device(format!("create_descriptor_pool: {e:?}")))?;
        self.pools.push(pool);
        self.remaining_sets_in_top_pool = SETS_PER_POOL;
        Ok(())
    }

    /// Allocates and permanently writes one static descriptor set binding `buffers[0..N]`
    /// to storage buffer bindings `0..N-1`. Zero per-token updates required afterward.
    pub fn alloc_static_descriptor_set(&mut self, buffers: &[&FastBuf]) -> Hc4jResult<vk::DescriptorSet> {
        let arity = buffers.len();
        if arity == 0 || arity > MAX_BINDINGS {
            return Err(Hc4jError::InvalidParam("descriptor arity must be 1..=6"));
        }
        if self.remaining_sets_in_top_pool == 0 {
            self.push_new_pool()?;
        }
        let pool = *self.pools.last().ok_or(Hc4jError::Device("missing descriptor pool".to_owned()))?;
        let dsl = [self.set_layouts[arity]];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&dsl);
        let set = unsafe { self.ctx.device.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| Hc4jError::Device(format!("allocate_descriptor_sets: {e:?}")))?
            .remove(0);
        self.remaining_sets_in_top_pool -= 1;
        self.write_descriptor_set(set, buffers);
        Ok(set)
    }

    /// Allocates a transient descriptor set from the resettable prefill pool.
    pub fn alloc_transient_descriptor_set(&mut self, buffers: &[&FastBuf]) -> Hc4jResult<vk::DescriptorSet> {
        let arity = buffers.len();
        if arity == 0 || arity > MAX_BINDINGS {
            return Err(Hc4jError::InvalidParam("descriptor arity must be 1..=6"));
        }
        let dsl = [self.set_layouts[arity]];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.transient_pool)
            .set_layouts(&dsl);
        let set = unsafe { self.ctx.device.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| Hc4jError::Device(format!("allocate transient descriptor set: {e:?}")))?
            .remove(0);
        self.write_descriptor_set(set, buffers);
        Ok(set)
    }

    /// Resets the transient descriptor pool in O(1) after GPU work completes.
    pub fn reset_transient_pool(&mut self) -> Hc4jResult<()> {
        unsafe {
            self.ctx
                .device
                .reset_descriptor_pool(self.transient_pool, vk::DescriptorPoolResetFlags::empty())
                .map_err(|e| Hc4jError::Device(format!("reset_descriptor_pool: {e:?}")))
        }
    }

    fn write_descriptor_set(&self, set: vk::DescriptorSet, buffers: &[&FastBuf]) {
        let buf_infos: Vec<vk::DescriptorBufferInfo> = buffers
            .iter()
            .map(|b| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b.buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet<'_>> = buf_infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
    }

    /// Compiles and caches a compute pipeline for `key` if not already cached.
    pub fn ensure_pipeline(
        &mut self,
        key: &str,
        arity: usize,
        entry_point: &str,
        spv_words: &[u32],
    ) -> Hc4jResult<()> {
        if self.pipelines.contains_key(key) {
            return Ok(());
        }
        if arity == 0 || arity > MAX_BINDINGS {
            return Err(Hc4jError::InvalidParam("pipeline arity must be 1..=6"));
        }

        let sm_info = vk::ShaderModuleCreateInfo::default().code(spv_words);
        let shader_module = unsafe { self.ctx.device.create_shader_module(&sm_info, None) }
            .map_err(|e| Hc4jError::GpuValidation(format!("create_shader_module({key}): {e:?}")))?;

        let entry_cstr = std::ffi::CString::new(entry_point)
            .map_err(|_| Hc4jError::InvalidParam("invalid entry point name"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(&entry_cstr);
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.pipe_layouts[arity]);

        let pipe_res = unsafe {
            self.ctx.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[pipe_info],
                None,
            )
        };
        // Destroy temporary ShaderModule regardless of pipeline compile outcome.
        unsafe { self.ctx.device.destroy_shader_module(shader_module, None) };

        let pipeline = pipe_res
            .map_err(|(_, e)| Hc4jError::GpuValidation(format!("create_compute_pipelines({key}): {e:?}")))?
            .remove(0);

        self.pipelines
            .insert(key.to_owned(), CachedPipeline { pipeline, arity });
        Ok(())
    }

    pub fn has_pipeline(&self, key: &str) -> bool {
        self.pipelines.contains_key(key)
    }

    pub fn pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    pub(crate) fn get(&self, key: &str) -> Hc4jResult<(vk::Pipeline, vk::PipelineLayout)> {
        let p = self
            .pipelines
            .get(key)
            .ok_or_else(|| Hc4jError::GpuValidation(format!("missing vulkan_fast pipeline: {key}")))?;
        Ok((p.pipeline, self.pipe_layouts[p.arity]))
    }

    pub(crate) fn get_handle(&self, key: &str) -> Hc4jResult<FastPipeline> {
        let (pipeline, layout) = self.get(key)?;
        Ok(FastPipeline { pipeline, layout })
    }
}

/// Active single-`VkCommandBuffer` batch state tracking barriers, CPU encode time,
/// and optional timestamp queries.
pub(crate) struct BatchState {
    pub cmd_buf: vk::CommandBuffer,
    pub profile: bool,
    pub has_prior_compute: bool,
    pub last_pipeline: vk::Pipeline,
    pub last_layout: vk::PipelineLayout,
    pub last_set: vk::DescriptorSet,
    pub active_stage: Option<(ProfileStage, u32)>,
    pub stage_ranges: Vec<(ProfileStage, u32, u32)>,
    pub next_query: u32,
    pub dropped_intervals: u64,
    pub encode_start: std::time::Instant,
}

impl BatchState {
    pub fn new(
        cmd_buf: vk::CommandBuffer,
        profile: bool,
        mut stage_ranges: Vec<(ProfileStage, u32, u32)>,
    ) -> Self {
        stage_ranges.clear();
        Self {
            cmd_buf,
            profile,
            has_prior_compute: false,
            last_pipeline: vk::Pipeline::null(),
            last_layout: vk::PipelineLayout::null(),
            last_set: vk::DescriptorSet::null(),
            active_stage: None,
            stage_ranges,
            next_query: 0,
            dropped_intervals: 0,
            encode_start: std::time::Instant::now(),
        }
    }
}
