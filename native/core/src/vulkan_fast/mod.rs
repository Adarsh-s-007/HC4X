//! Bare-metal `ash` Vulkan 1.3 / 1.2 direct-compute backend for ultra-low-overhead
//! LLM inference and quantized GEMV/GEMM.

pub mod coopmat;
pub mod device;
pub mod memory;
pub mod pipeline;
pub mod shaders;
pub mod shaders_ops;

use std::sync::Arc;

use ash::vk;

use crate::kernels::quant::types::QuantType;
use crate::{Hc4jError, Hc4jResult};

pub use coopmat::{CoopMatTile, select_coopmat_tile};
pub use device::{
    FAST_QUERY_POOL_SIZE, VulkanFastCaps, VulkanFastContext, create_context, probe_caps,
};
pub use memory::{FastBuf, copy_buffer_region_sync, copy_buffer_sync};
pub use pipeline::{FastOpProfiler, FastPipeline, MAX_PUSH_BYTES, ProfileStage, VulkanFastPipelines};
pub use shaders::{dequant_dispatch_x, gemv_dp4a_rows_per_wg, quantize_q8_1_dispatch_x};
pub use shaders_ops::rope_kv_append_dispatch_x;

/// Opaque Vulkan descriptor set handle re-exported so downstream crates (`hc4x-llm`)
/// do not need a direct dependency on `ash`.
pub type FastDescriptorSet = vk::DescriptorSet;

/// Pre-recorded reusable primary `VkCommandBuffer` (recorded without `ONE_TIME_SUBMIT`)
/// for sub-50µs single-`vkQueueSubmit` autoregressive Decode replay.
pub struct CachedCommandBuffer {
    ctx: Arc<VulkanFastContext>,
    cmd: vk::CommandBuffer,
    profiled: bool,
    next_query: u32,
    dropped_intervals: u64,
    stage_ranges: Vec<(ProfileStage, u32, u32)>,
}

// SAFETY: Opaque Vulkan command buffer synchronized externally by `&mut VulkanFastDevice`.
unsafe impl Send for CachedCommandBuffer {}
unsafe impl Sync for CachedCommandBuffer {}

impl Drop for CachedCommandBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.cmd` was allocated from `self.ctx.cmd_pool` and is idle when dropped
        // (all submits wait on the device fence before returning).
        unsafe {
            self.ctx.device.free_command_buffers(self.ctx.cmd_pool, &[self.cmd]);
        }
    }
}

use coopmat::{
    build_coopmat_gemm_f16_spv_tile, build_coopmat_gemm_q4k_spv_tile,
    build_coopmat_gemm_q6k_spv_tile,
};
use pipeline::BatchState;
use shaders::{
    CompileFlags, compile_wgsl_to_spv, wgsl_dequant_to_f16, wgsl_gemv_float,
    wgsl_gemv_quant_dp4a, wgsl_gemv_quant_f32_fallback, wgsl_matmul_f32_f16_tiled,
    wgsl_matmul_f32_f32_tiled, wgsl_quantize_q8_1_opt,
};
use shaders_ops::{
    AttnSubgroupMode, wgsl_add_in_place, wgsl_argmax_stage1, wgsl_argmax_stage2,
    wgsl_attention_online_softmax_dyn, wgsl_attention_online_softmax_hd, wgsl_cast_f32_to_f16,
    wgsl_embedding, wgsl_gated_act_mul_sep, wgsl_gated_act_mul_split, wgsl_kv_append,
    wgsl_kv_append_dyn, wgsl_packed_kv_to_bf16, wgsl_residual_rms_norm_opt, wgsl_rms_norm_opt, wgsl_rope, wgsl_rope_dyn,
    wgsl_rope_kv_append, wgsl_rope_kv_append_dyn, wgsl_softcap_tanh, wgsl_split_qkv,
};

const STAGING_CHUNK_BYTES: usize = 32 * 1024 * 1024;

/// Pipeline registry names for built-in `vulkan_fast` compute kernels.
pub mod pipe_names {
    use crate::kernels::quant::types::QuantType;

    pub const QUANTIZE_Q8_1: &str = "quantize_q8_1";
    pub const GEMV_F16: &str = "gemv_f16";
    pub const GEMV_F32: &str = "gemv_f32";
    pub const MATMUL_F32_F16: &str = "matmul_f32_f16";
    pub const MATMUL_F32_F32: &str = "matmul_f32_f32";
    pub const CAST_F32_TO_F16: &str = "cast_f32_to_f16";
    pub const COOPMAT_GEMM_F16: &str = "coopmat_gemm_f16";
    pub const COOPMAT_GEMM_F16_64: &str = "coopmat_gemm_f16_64";
    pub const COOPMAT_GEMM_F16_64X64: &str = "coopmat_gemm_f16_64x64";
    pub const COOPMAT_GEMM_Q4K: &str = "coopmat_gemm_q4k";
    pub const COOPMAT_GEMM_Q4K_64: &str = "coopmat_gemm_q4k_64";
    pub const COOPMAT_GEMM_Q4K_64X64: &str = "coopmat_gemm_q4k_64x64";
    pub const COOPMAT_GEMM_Q6K: &str = "coopmat_gemm_q6k";
    pub const COOPMAT_GEMM_Q6K_64: &str = "coopmat_gemm_q6k_64";
    pub const COOPMAT_GEMM_Q6K_64X64: &str = "coopmat_gemm_q6k_64x64";
    pub const EMBEDDING: &str = "embedding";
    pub const RMS_NORM: &str = "rms_norm";
    pub const RMS_NORM_VEC4: &str = "rms_norm_vec4";
    pub const RESIDUAL_RMS_NORM: &str = "residual_rms_norm";
    pub const RESIDUAL_RMS_NORM_VEC4: &str = "residual_rms_norm_vec4";
    pub const ROPE: &str = "rope";
    pub const ROPE_DYN: &str = "rope_dyn";
    pub const KV_APPEND_F16: &str = "kv_append_f16";
    pub const KV_APPEND_F32: &str = "kv_append_f32";
    pub const KV_APPEND_F16_DYN: &str = "kv_append_f16_dyn";
    pub const KV_APPEND_F32_DYN: &str = "kv_append_f32_dyn";
    pub const ROPE_KV_APPEND_F16: &str = "rope_kv_append_f16";
    pub const ROPE_KV_APPEND_F32: &str = "rope_kv_append_f32";
    pub const ROPE_KV_APPEND_F16_DYN: &str = "rope_kv_append_f16_dyn";
    pub const ROPE_KV_APPEND_F32_DYN: &str = "rope_kv_append_f32_dyn";
    pub const ATTN_F16: &str = "attn_f16";
    pub const ATTN_F32: &str = "attn_f32";
    pub const ATTN_F16_128: &str = "attn_f16_128";
    pub const ATTN_F32_128: &str = "attn_f32_128";
    pub const DECODE_ATTN_F16: &str = "decode_attn_f16";
    pub const DECODE_ATTN_F32: &str = "decode_attn_f32";
    pub const DECODE_ATTN_F16_128: &str = "decode_attn_f16_128";
    pub const DECODE_ATTN_F32_128: &str = "decode_attn_f32_128";
    pub const DECODE_ATTN_F16_DYN: &str = "decode_attn_f16_dyn";
    pub const DECODE_ATTN_F32_DYN: &str = "decode_attn_f32_dyn";
    pub const DECODE_ATTN_F16_128_DYN: &str = "decode_attn_f16_128_dyn";
    pub const DECODE_ATTN_F32_128_DYN: &str = "decode_attn_f32_128_dyn";
    // Packed BF16 KV-cache twins, compiled on demand by `precompile_bf16_kv_pipelines`.
    pub const KV_APPEND_BF16: &str = "kv_append_bf16";
    pub const KV_APPEND_BF16_DYN: &str = "kv_append_bf16_dyn";
    pub const ROPE_KV_APPEND_BF16: &str = "rope_kv_append_bf16";
    pub const ROPE_KV_APPEND_BF16_DYN: &str = "rope_kv_append_bf16_dyn";
    pub const ATTN_BF16: &str = "attn_bf16";
    pub const ATTN_BF16_128: &str = "attn_bf16_128";
    pub const DECODE_ATTN_BF16: &str = "decode_attn_bf16";
    pub const DECODE_ATTN_BF16_128: &str = "decode_attn_bf16_128";
    pub const DECODE_ATTN_BF16_DYN: &str = "decode_attn_bf16_dyn";
    pub const DECODE_ATTN_BF16_128_DYN: &str = "decode_attn_bf16_128_dyn";
    pub const GATED_SPLIT: &str = "gated_act_mul_split";
    pub const GATED_SEP: &str = "gated_act_mul_sep";
    pub const SPLIT_QKV: &str = "split_qkv";
    pub const ADD_IN_PLACE: &str = "add_in_place";
    pub const SOFTCAP_TANH: &str = "softcap_tanh";
    pub const ARGMAX_STAGE1: &str = "argmax_stage1";
    pub const ARGMAX_STAGE2: &str = "argmax_stage2";

    pub fn gemv_dp4a(q: QuantType) -> &'static str {
        match q {
            QuantType::Q4_0 => "gemv_dp4a_q4_0",
            QuantType::Q8_0 => "gemv_dp4a_q8_0",
            QuantType::Q4_K => "gemv_dp4a_q4_k",
            QuantType::Q6_K => "gemv_dp4a_q6_k",
        }
    }

    pub fn gemv_f32_fb(q: QuantType) -> &'static str {
        match q {
            QuantType::Q4_0 => "gemv_fb_q4_0",
            QuantType::Q8_0 => "gemv_fb_q8_0",
            QuantType::Q4_K => "gemv_fb_q4_k",
            QuantType::Q6_K => "gemv_fb_q6_k",
        }
    }

    pub fn dequant_f16(q: QuantType) -> &'static str {
        match q {
            QuantType::Q4_0 => "dequant_f16_q4_0",
            QuantType::Q8_0 => "dequant_f16_q8_0",
            QuantType::Q4_K => "dequant_f16_q4_k",
            QuantType::Q6_K => "dequant_f16_q6_k",
        }
    }
}

/// Returns `true` if the bare-metal `ash` Vulkan direct-compute backend can initialize on this host.
pub fn is_available() -> bool {
    probe_caps().is_ok()
}

/// High-level bare-metal Vulkan compute runtime holding one queue, reusable single
/// command buffer, persistently mapped host staging & 4-byte argmax buffers, and cached
/// SPIR-V compute pipelines.
pub struct VulkanFastDevice {
    ctx: Arc<VulkanFastContext>,
    pipelines: VulkanFastPipelines,
    staging_host: FastBuf,
    argmax_host: FastBuf,
    dummy_bias: FastBuf,
    active_batch: Option<BatchState>,
    stage_ranges_scratch: Vec<(ProfileStage, u32, u32)>,
    stamps_scratch: Vec<u64>,
    pending_query_resets: u32,
    compute_barrier: [vk::MemoryBarrier<'static>; 1],
}

impl VulkanFastDevice {
    /// Initializes a bare-metal Vulkan device, staging/readback buffers, and compiles the
    /// default compute pipelines gated by actual device capabilities.
    pub fn new() -> Hc4jResult<Self> {
        let ctx = create_context()?;
        let pipelines = VulkanFastPipelines::new(Arc::clone(&ctx))?;
        let staging_host = FastBuf::new_host_mapped(&ctx, STAGING_CHUNK_BYTES as u64)?;
        let argmax_host = FastBuf::new_host_mapped(&ctx, 16)?;
        let dummy_bias = FastBuf::new_device(&ctx, 16)?;
        let compute_barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];

        let mut dev = Self {
            ctx,
            pipelines,
            staging_host,
            argmax_host,
            dummy_bias,
            active_batch: None,
            stage_ranges_scratch: Vec::with_capacity(512),
            stamps_scratch: Vec::with_capacity(1024),
            pending_query_resets: FAST_QUERY_POOL_SIZE,
            compute_barrier,
        };
        let zeros = [0u8; 16];
        dev.upload_bytes(dev.dummy_bias.buffer, dev.dummy_bias.size, &zeros)?;
        dev.precompile_llm_pipelines()?;
        Ok(dev)
    }

    /// Initializes the device with precompiled pipelines without redundant upload helper calls.
    pub fn init() -> Hc4jResult<Self> {
        Self::new()
    }

    pub fn caps(&self) -> &VulkanFastCaps {
        &self.ctx.caps
    }

    /// Returns `true` when fixed 32-lane subgroup arithmetic is guaranteed (NVIDIA / RDNA wave32).
    pub fn is_sg32_exact(&self) -> bool {
        self.ctx.caps.supports_subgroup_arithmetic
            && self.ctx.caps.min_subgroup_size == 32
            && self.ctx.caps.max_subgroup_size == 32
    }

    /// Returns `true` when fixed 64-lane subgroup arithmetic is guaranteed (AMD RDNA/CDNA wave64).
    pub fn is_sg64_exact(&self) -> bool {
        self.ctx.caps.supports_subgroup_arithmetic
            && self.ctx.caps.min_subgroup_size == 64
            && self.ctx.caps.max_subgroup_size == 64
    }

    /// Resolves a precompiled [`FastPipeline`] handle for zero-lookup decode dispatches.
    pub fn pipeline_handle(&self, key: &str) -> Hc4jResult<FastPipeline> {
        self.pipelines.get_handle(key)
    }

    pub fn context(&self) -> &Arc<VulkanFastContext> {
        &self.ctx
    }

    pub fn dummy_bias(&self) -> &FastBuf {
        &self.dummy_bias
    }

    pub fn vram_allocated_bytes(&self) -> u64 {
        self.ctx.vram_allocated_bytes()
    }

    pub fn host_allocated_bytes(&self) -> u64 {
        self.ctx.host_allocated_bytes()
    }

    pub fn live_buffer_count(&self) -> u64 {
        self.ctx.live_buffer_count()
    }

    pub fn pipeline_count(&self) -> usize {
        self.pipelines.pipeline_count()
    }

    /// Returns `true` when the `VK_KHR_cooperative_matrix` (`16x16x16 F16->F32`) Tensor Core
    /// GEMM pipeline (`BM=128`) is compiled and ready (and not disabled by `HC4X_DISABLE_COOPMAT=1`).
    pub fn has_coopmat_gemm(&self) -> bool {
        self.pipelines.has_pipeline(pipe_names::COOPMAT_GEMM_F16)
    }

    /// Returns `true` when the compact `BM=64` `F16` CoopMat Tensor Core GEMM is compiled.
    pub fn has_coopmat_f16_bm64(&self) -> bool {
        self.pipelines.has_pipeline(pipe_names::COOPMAT_GEMM_F16_64)
    }

    /// Returns `true` when the compact `BM=64, BN=64` `F16` CoopMat GEMM is compiled.
    pub fn has_coopmat_f16_64x64(&self) -> bool {
        self.pipelines.has_pipeline(pipe_names::COOPMAT_GEMM_F16_64X64)
    }

    /// Returns `true` when fused `Q4_K` direct-to-shared-memory `VK_KHR_cooperative_matrix`
    /// Tensor Core GEMM (`coopmat_gemm_q4k`, `BM=128`) is compiled and ready.
    pub fn has_coopmat_q4k_gemm(&self) -> bool {
        self.pipelines.has_pipeline(pipe_names::COOPMAT_GEMM_Q4K)
    }

    /// Returns `true` when the compact `BM=64` fused `Q4_K` CoopMat GEMM is compiled.
    pub fn has_coopmat_q4k_bm64(&self) -> bool {
        self.pipelines.has_pipeline(pipe_names::COOPMAT_GEMM_Q4K_64)
    }

    /// Returns `true` when the compact `BM=64, BN=64` fused `Q4_K` CoopMat GEMM is compiled.
    pub fn has_coopmat_q4k_64x64(&self) -> bool {
        self.pipelines.has_pipeline(pipe_names::COOPMAT_GEMM_Q4K_64X64)
    }

    /// Returns `true` when fused `Q6_K` direct-to-shared-memory `VK_KHR_cooperative_matrix`
    /// Tensor Core GEMM (`coopmat_gemm_q6k`, `BM=128`) is compiled and ready.
    pub fn has_coopmat_q6k_gemm(&self) -> bool {
        self.pipelines.has_pipeline(pipe_names::COOPMAT_GEMM_Q6K)
    }

    /// Returns `true` when the compact `BM=64` fused `Q6_K` CoopMat GEMM is compiled.
    pub fn has_coopmat_q6k_bm64(&self) -> bool {
        self.pipelines.has_pipeline(pipe_names::COOPMAT_GEMM_Q6K_64)
    }

    /// Returns `true` when the compact `BM=64, BN=64` fused `Q6_K` CoopMat GEMM is compiled.
    pub fn has_coopmat_q6k_64x64(&self) -> bool {
        self.pipelines.has_pipeline(pipe_names::COOPMAT_GEMM_Q6K_64X64)
    }

    /// Allocates a `DEVICE_LOCAL` storage buffer of at least `bytes` bytes (rounded up to >= 16).
    pub fn alloc_device(&self, bytes: u64) -> Hc4jResult<FastBuf> {
        FastBuf::new_device(&self.ctx, bytes)
    }

    /// Allocates a persistently mapped `HOST_VISIBLE | HOST_COHERENT` buffer usable as storage/transfer.
    pub fn alloc_host_mapped(&self, bytes: u64) -> Hc4jResult<FastBuf> {
        FastBuf::new_host_mapped(&self.ctx, bytes)
    }

    /// Allocates and permanently writes a static descriptor set for `buffers` (bindings `0..N-1`).
    pub fn alloc_descriptor_set(&mut self, buffers: &[&FastBuf]) -> Hc4jResult<vk::DescriptorSet> {
        self.pipelines.alloc_static_descriptor_set(buffers)
    }

    /// Allocates a descriptor set for linear ops (`[A, W, Bias_or_Dummy, Out]`),
    /// avoiding borrow-checker conflicts with `self.dummy_bias`.
    pub fn alloc_linear_descriptor_set(
        &mut self,
        a: &FastBuf,
        w: &FastBuf,
        opt_bias: Option<&FastBuf>,
        out: &FastBuf,
        transient: bool,
    ) -> Hc4jResult<vk::DescriptorSet> {
        let bias = opt_bias.unwrap_or(&self.dummy_bias);
        if transient {
            self.pipelines.alloc_transient_descriptor_set(&[a, w, bias, out])
        } else {
            self.pipelines.alloc_static_descriptor_set(&[a, w, bias, out])
        }
    }

    /// Allocates a transient descriptor set from the O(1)-resettable prefill pool.
    pub fn alloc_transient_descriptor_set(&mut self, buffers: &[&FastBuf]) -> Hc4jResult<vk::DescriptorSet> {
        self.pipelines.alloc_transient_descriptor_set(buffers)
    }

    /// Resets the transient prefill descriptor pool cleanly after fence completion.
    pub fn reset_transient_pool(&mut self) -> Hc4jResult<()> {
        self.pipelines.reset_transient_pool()
    }

    fn upload_bytes(&self, dst_buf: vk::Buffer, dst_size: u64, data: &[u8]) -> Hc4jResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        if (data.len() as u64) > dst_size {
            return Err(Hc4jError::InvalidParam("upload_bytes exceeds destination buffer"));
        }
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(STAGING_CHUNK_BYTES);
            self.staging_host.write_host_bytes(&data[off..off + chunk])?;
            self.submit_copy_raw(
                self.staging_host.buffer,
                0,
                dst_buf,
                off as u64,
                chunk as u64,
            )?;
            off += chunk;
        }
        Ok(())
    }

    /// Uploads raw bytes into a `DEVICE_LOCAL` `FastBuf` in streaming `32 MiB` staging chunks.
    pub fn upload_buf_bytes(&self, dst: &FastBuf, data: &[u8]) -> Hc4jResult<()> {
        self.upload_bytes(dst.buffer, dst.size, data)
    }

    /// Uploads `f32` slice contents into `dst`.
    pub fn upload_f32(&self, dst: &FastBuf, data: &[f32]) -> Hc4jResult<()> {
        self.upload_buf_bytes(dst, bytemuck::cast_slice(data))
    }

    /// Uploads `u32` slice contents into `dst`.
    pub fn upload_u32(&self, dst: &FastBuf, data: &[u32]) -> Hc4jResult<()> {
        self.upload_buf_bytes(dst, bytemuck::cast_slice(data))
    }

    /// Uploads raw bytes into a `DEVICE_LOCAL` `FastBuf` starting at `dst_offset`.
    pub fn upload_buf_bytes_at(&self, dst: &FastBuf, dst_offset: u64, data: &[u8]) -> Hc4jResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        if dst_offset.saturating_add(data.len() as u64) > dst.size {
            return Err(Hc4jError::InvalidParam("upload_buf_bytes_at exceeds destination buffer"));
        }
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(STAGING_CHUNK_BYTES);
            self.staging_host.write_host_bytes(&data[off..off + chunk])?;
            self.submit_copy_raw(
                self.staging_host.buffer,
                0,
                dst.buffer,
                dst_offset + off as u64,
                chunk as u64,
            )?;
            off += chunk;
        }
        Ok(())
    }

    /// Downloads `byte_len` bytes starting at `src_offset` from `src` to a host `Vec<u8>`.
    pub fn download_bytes_at(&self, src: &FastBuf, src_offset: u64, byte_len: usize) -> Hc4jResult<Vec<u8>> {
        if src_offset.saturating_add(byte_len as u64) > src.size {
            return Err(Hc4jError::InvalidParam("download_bytes_at exceeds source buffer"));
        }
        let mut out = vec![0u8; byte_len];
        let mut off = 0usize;
        while off < byte_len {
            let chunk = (byte_len - off).min(STAGING_CHUNK_BYTES);
            self.submit_copy_raw(
                src.buffer,
                src_offset + off as u64,
                self.staging_host.buffer,
                0,
                chunk as u64,
            )?;
            self.staging_host.read_host_bytes(&mut out[off..off + chunk])?;
            off += chunk;
        }
        Ok(out)
    }

    /// Downloads `byte_len` bytes from `src` to a host `Vec<u8>`.
    pub fn download_bytes(&self, src: &FastBuf, byte_len: usize) -> Hc4jResult<Vec<u8>> {
        self.download_bytes_at(src, 0, byte_len)
    }

    /// Downloads `count` `f32` elements from `src`.
    pub fn download_f32(&self, src: &FastBuf, count: usize) -> Hc4jResult<Vec<f32>> {
        let bytes = self.download_bytes(src, count * 4)?;
        let mut out = vec![0.0f32; count];
        bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(&bytes);
        Ok(out)
    }

    /// Downloads `count` `u32` elements from `src`.
    pub fn download_u32(&self, src: &FastBuf, count: usize) -> Hc4jResult<Vec<u32>> {
        let bytes = self.download_bytes(src, count * 4)?;
        let mut out = vec![0u32; count];
        bytemuck::cast_slice_mut::<u32, u8>(&mut out).copy_from_slice(&bytes);
        Ok(out)
    }

    fn submit_copy_raw(
        &self,
        src: vk::Buffer,
        src_off: u64,
        dst: vk::Buffer,
        dst_off: u64,
        size: u64,
    ) -> Hc4jResult<()> {
        if self.active_batch.is_some() {
            return Err(Hc4jError::InvalidParam(
                "cannot run synchronous copy while a compute batch is open",
            ));
        }
        unsafe {
            self.ctx
                .device
                .reset_command_buffer(self.ctx.cmd_buf, vk::CommandBufferResetFlags::empty())
                .map_err(|e| Hc4jError::Device(format!("reset_command_buffer: {e:?}")))?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.ctx
                .device
                .begin_command_buffer(self.ctx.cmd_buf, &begin)
                .map_err(|e| Hc4jError::Device(format!("begin_command_buffer: {e:?}")))?;
            let region = vk::BufferCopy::default()
                .src_offset(src_off)
                .dst_offset(dst_off)
                .size(size);
            self.ctx
                .device
                .cmd_copy_buffer(self.ctx.cmd_buf, src, dst, &[region]);
            self.ctx
                .device
                .end_command_buffer(self.ctx.cmd_buf)
                .map_err(|e| Hc4jError::Device(format!("end_command_buffer: {e:?}")))?;

            let cbs = [self.ctx.cmd_buf];
            let submit = vk::SubmitInfo::default().command_buffers(&cbs);
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], self.ctx.fence)
                .map_err(|e| Hc4jError::Device(format!("queue_submit: {e:?}")))?;
            self.ctx
                .device
                .wait_for_fences(&[self.ctx.fence], true, u64::MAX)
                .map_err(|e| Hc4jError::Device(format!("wait_for_fences: {e:?}")))?;
            self.ctx
                .device
                .reset_fences(&[self.ctx.fence])
                .map_err(|e| Hc4jError::Device(format!("reset_fences: {e:?}")))?;
        }
        Ok(())
    }

    /// Precompiles all LLM compute pipelines up front so token #0 incurs zero JIT delay.
    pub fn precompile_llm_pipelines(&mut self) -> Hc4jResult<()> {
        let base_flags = CompileFlags {
            spirv_1_6: self.ctx.caps.spirv_1_6_supported,
            ..Default::default()
        };

        // Always compile non-dp4a direct-u32 quant fallbacks + dequantizers + float GEMV/GEMM.
        for q in [QuantType::Q4_0, QuantType::Q8_0, QuantType::Q4_K, QuantType::Q6_K] {
            let fb_key = pipe_names::gemv_f32_fb(q);
            if !self.pipelines.has_pipeline(fb_key) {
                let spv = compile_wgsl_to_spv(
                    fb_key,
                    &wgsl_gemv_quant_f32_fallback(q),
                    "main",
                    base_flags,
                )?;
                self.pipelines.ensure_pipeline(fb_key, 4, "main", &spv)?;
            }

            let deq_key = pipe_names::dequant_f16(q);
            if !self.pipelines.has_pipeline(deq_key) {
                let spv = compile_wgsl_to_spv(deq_key, &wgsl_dequant_to_f16(q), "main", base_flags)?;
                self.pipelines.ensure_pipeline(deq_key, 2, "main", &spv)?;
            }
        }

        // Hardware dp4a (`OpSDot`) quant GEMV + Q8_1 activator quantizer when supported.
        // Enable warp-native `subgroupAdd` only on uniform `subgroup_size == 32` hardware
        // (NVIDIA/AMD wave32); Intel UHD variable-subgroup (8..32) uses clean smem reduction.
        let sg32_exact = self.is_sg32_exact();
        if self.ctx.caps.supports_dp4a {
            let q8_flags = CompileFlags {
                spirv_1_6: self.ctx.caps.spirv_1_6_supported,
                subgroups: sg32_exact,
                ..Default::default()
            };
            let q8_spv = compile_wgsl_to_spv(
                pipe_names::QUANTIZE_Q8_1,
                wgsl_quantize_q8_1_opt(sg32_exact),
                "main",
                q8_flags,
            )?;
            self.pipelines
                .ensure_pipeline(pipe_names::QUANTIZE_Q8_1, 2, "main", &q8_spv)?;

            let dp4a_flags = CompileFlags {
                spirv_1_6: self.ctx.caps.spirv_1_6_supported,
                dp4a: true,
                subgroups: sg32_exact,
                ..Default::default()
            };
            for q in [QuantType::Q4_0, QuantType::Q8_0, QuantType::Q4_K, QuantType::Q6_K] {
                let key = pipe_names::gemv_dp4a(q);
                let spv = compile_wgsl_to_spv(
                    key,
                    &wgsl_gemv_quant_dp4a(q, sg32_exact),
                    "main",
                    dp4a_flags,
                )?;
                self.pipelines.ensure_pipeline(key, 4, "main", &spv)?;
            }
        }

        // Float Decode GEMV (`F16` + `F32`)
        let gemv_f16_spv = compile_wgsl_to_spv(
            pipe_names::GEMV_F16,
            wgsl_gemv_float(true),
            "main",
            base_flags,
        )?;
        self.pipelines
            .ensure_pipeline(pipe_names::GEMV_F16, 4, "main", &gemv_f16_spv)?;
        let gemv_f32_spv = compile_wgsl_to_spv(
            pipe_names::GEMV_F32,
            wgsl_gemv_float(false),
            "main",
            base_flags,
        )?;
        self.pipelines
            .ensure_pipeline(pipe_names::GEMV_F32, 4, "main", &gemv_f32_spv)?;

        // Prefill Tiled GEMM (`native f16` when supported, else portable packed F16) + F32
        let f16_gemm_flags = CompileFlags {
            spirv_1_6: self.ctx.caps.spirv_1_6_supported,
            f16: self.ctx.caps.supports_f16,
            ..Default::default()
        };
        let mm_f16_spv = compile_wgsl_to_spv(
            pipe_names::MATMUL_F32_F16,
            wgsl_matmul_f32_f16_tiled(self.ctx.caps.supports_f16),
            "main",
            f16_gemm_flags,
        )?;
        self.pipelines
            .ensure_pipeline(pipe_names::MATMUL_F32_F16, 4, "main", &mm_f16_spv)?;
        let mm_f32_spv = compile_wgsl_to_spv(
            pipe_names::MATMUL_F32_F32,
            wgsl_matmul_f32_f32_tiled(),
            "main",
            base_flags,
        )?;
        self.pipelines
            .ensure_pipeline(pipe_names::MATMUL_F32_F32, 4, "main", &mm_f32_spv)?;

        // Subgroup-accelerated & vec4-vectorized RMSNorm / Residual-RMSNorm
        let use_norm_sg = self.use_norm_subgroups();
        let norm_flags = CompileFlags {
            spirv_1_6: self.ctx.caps.spirv_1_6_supported,
            subgroups: use_norm_sg,
            ..Default::default()
        };
        for (name, arity, src) in [
            (pipe_names::RMS_NORM, 3usize, wgsl_rms_norm_opt(use_norm_sg, false)),
            (pipe_names::RMS_NORM_VEC4, 3, wgsl_rms_norm_opt(use_norm_sg, true)),
            (pipe_names::RESIDUAL_RMS_NORM, 4, wgsl_residual_rms_norm_opt(use_norm_sg, false)),
            (pipe_names::RESIDUAL_RMS_NORM_VEC4, 4, wgsl_residual_rms_norm_opt(use_norm_sg, true)),
        ] {
            let spv = compile_wgsl_to_spv(name, &src, "main", norm_flags)?;
            self.pipelines.ensure_pipeline(name, arity, "main", &spv)?;
        }

        // Core LLM ops
        let ops: &[(&str, usize, &str)] = &[
            (pipe_names::EMBEDDING, 3, wgsl_embedding()),
            (pipe_names::ROPE, 1, wgsl_rope()),
            (pipe_names::KV_APPEND_F16, 4, wgsl_kv_append(true)),
            (pipe_names::KV_APPEND_F32, 4, wgsl_kv_append(false)),
            (pipe_names::ROPE_KV_APPEND_F16, 4, wgsl_rope_kv_append(true)),
            (pipe_names::ROPE_KV_APPEND_F32, 4, wgsl_rope_kv_append(false)),
            (pipe_names::GATED_SPLIT, 2, wgsl_gated_act_mul_split()),
            (pipe_names::GATED_SEP, 3, wgsl_gated_act_mul_sep()),
            (pipe_names::SPLIT_QKV, 4, wgsl_split_qkv()),
            (pipe_names::ADD_IN_PLACE, 2, wgsl_add_in_place()),
            (pipe_names::SOFTCAP_TANH, 1, wgsl_softcap_tanh()),
            (pipe_names::CAST_F32_TO_F16, 2, wgsl_cast_f32_to_f16()),
            (pipe_names::ARGMAX_STAGE1, 3, wgsl_argmax_stage1()),
            (pipe_names::ARGMAX_STAGE2, 3, wgsl_argmax_stage2()),
        ];
        for &(name, arity, wgsl) in ops {
            let spv = compile_wgsl_to_spv(name, wgsl, "main", base_flags)?;
            self.pipelines.ensure_pipeline(name, arity, "main", &spv)?;
        }

        // Dynamic-position Decode ops reading `DECODE_STATE[1u] = pos_offset` from a 16B mapped buffer.
        for (name, arity, src) in [
            (pipe_names::ROPE_DYN, 2usize, wgsl_rope_dyn()),
            (pipe_names::KV_APPEND_F16_DYN, 5, wgsl_kv_append_dyn(true)),
            (pipe_names::KV_APPEND_F32_DYN, 5, wgsl_kv_append_dyn(false)),
            (pipe_names::ROPE_KV_APPEND_F16_DYN, 5, wgsl_rope_kv_append_dyn(true)),
            (pipe_names::ROPE_KV_APPEND_F32_DYN, 5, wgsl_rope_kv_append_dyn(false)),
        ] {
            let spv = compile_wgsl_to_spv(name, &src, "main", base_flags)?;
            self.pipelines.ensure_pipeline(name, arity, "main", &spv)?;
        }

        // Hardware Tensor Cores (`VK_KHR_cooperative_matrix`, 16x16x16 F16->F32)
        // Cross-vendor wave32 & wave64: 128x128 (21 KiB), 64x128 (16 KiB), and SM-saturating 64x64 (11 KiB).
        // Strict graceful fallback: skip when unsupported, disabled via HC4X_DISABLE_COOPMAT=1,
        // or if pipeline compilation fails on an idiosyncratic driver.
        let disable_coopmat = std::env::var("HC4X_DISABLE_COOPMAT").ok().as_deref() == Some("1");
        if self.ctx.caps.coopmat_16x16x16_f16_f32 && !disable_coopmat {
            let sg_size = self.ctx.caps.subgroup_size;
            for (name, label, spv) in [
                (pipe_names::COOPMAT_GEMM_F16, "F16 128x128", build_coopmat_gemm_f16_spv_tile(128, 128, sg_size)),
                (pipe_names::COOPMAT_GEMM_F16_64, "F16 64x128", build_coopmat_gemm_f16_spv_tile(64, 128, sg_size)),
                (pipe_names::COOPMAT_GEMM_F16_64X64, "F16 64x64", build_coopmat_gemm_f16_spv_tile(64, 64, sg_size)),
                (pipe_names::COOPMAT_GEMM_Q4K, "Q4_K 128x128", build_coopmat_gemm_q4k_spv_tile(128, 128, sg_size)),
                (pipe_names::COOPMAT_GEMM_Q4K_64, "Q4_K 64x128", build_coopmat_gemm_q4k_spv_tile(64, 128, sg_size)),
                (pipe_names::COOPMAT_GEMM_Q4K_64X64, "Q4_K 64x64", build_coopmat_gemm_q4k_spv_tile(64, 64, sg_size)),
                (pipe_names::COOPMAT_GEMM_Q6K, "Q6_K 128x128", build_coopmat_gemm_q6k_spv_tile(128, 128, sg_size)),
                (pipe_names::COOPMAT_GEMM_Q6K_64, "Q6_K 64x128", build_coopmat_gemm_q6k_spv_tile(64, 128, sg_size)),
                (pipe_names::COOPMAT_GEMM_Q6K_64X64, "Q6_K 64x64", build_coopmat_gemm_q6k_spv_tile(64, 64, sg_size)),
            ] {
                if let Err(err) = self.pipelines.ensure_pipeline(name, 4, "main", &spv) {
                    eprintln!(
                        "[hc4rs] VK_KHR_cooperative_matrix {label} (sg={sg_size}) unavailable ({err}); using fallback GEMM"
                    );
                }
            }
        }

        let (sg_mode, attn_flags) = self.attn_compile_config();
        for (name, is_f16, is_dec, max_hd) in [
            (pipe_names::ATTN_F16, true, false, 256u32),
            (pipe_names::ATTN_F32, false, false, 256),
            (pipe_names::ATTN_F16_128, true, false, 128),
            (pipe_names::ATTN_F32_128, false, false, 128),
            (pipe_names::DECODE_ATTN_F16, true, true, 256),
            (pipe_names::DECODE_ATTN_F32, false, true, 256),
            (pipe_names::DECODE_ATTN_F16_128, true, true, 128),
            (pipe_names::DECODE_ATTN_F32_128, false, true, 128),
        ] {
            let src = wgsl_attention_online_softmax_hd(is_f16, sg_mode, is_dec, max_hd);
            let spv = compile_wgsl_to_spv(name, &src, "main", attn_flags)?;
            self.pipelines.ensure_pipeline(name, 4, "main", &spv)?;
        }
        for (name, is_f16, max_hd) in [
            (pipe_names::DECODE_ATTN_F16_DYN, true, 256u32),
            (pipe_names::DECODE_ATTN_F32_DYN, false, 256),
            (pipe_names::DECODE_ATTN_F16_128_DYN, true, 128),
            (pipe_names::DECODE_ATTN_F32_128_DYN, false, 128),
        ] {
            let src = wgsl_attention_online_softmax_dyn(is_f16, sg_mode, true, max_hd);
            let spv = compile_wgsl_to_spv(name, &src, "main", attn_flags)?;
            self.pipelines.ensure_pipeline(name, 5, "main", &spv)?;
        }

        Ok(())
    }

    /// Compiles the packed `BF16` KV-cache pipelines (`kv_append`, fused `rope_kv_append`, prefill
    /// and decode attention, plus their dynamic-position decode-graph variants).
    ///
    /// They are BF16 twins of the packed-`F16` kernels and are only built when a runner actually
    /// uses a BF16 KV cache, so F16/F32 users pay no extra startup cost. Idempotent.
    pub fn precompile_bf16_kv_pipelines(&mut self) -> Hc4jResult<()> {
        if self.pipelines.has_pipeline(pipe_names::DECODE_ATTN_BF16_128_DYN) {
            return Ok(());
        }
        let base_flags = CompileFlags {
            spirv_1_6: self.ctx.caps.spirv_1_6_supported,
            ..Default::default()
        };
        for (name, arity, f16_src) in [
            (pipe_names::KV_APPEND_BF16, 4usize, wgsl_kv_append(true).to_owned()),
            (pipe_names::KV_APPEND_BF16_DYN, 5, wgsl_kv_append_dyn(true)),
            (pipe_names::ROPE_KV_APPEND_BF16, 4, wgsl_rope_kv_append(true).to_owned()),
            (pipe_names::ROPE_KV_APPEND_BF16_DYN, 5, wgsl_rope_kv_append_dyn(true)),
        ] {
            let spv = compile_wgsl_to_spv(name, &wgsl_packed_kv_to_bf16(&f16_src), "main", base_flags)?;
            self.pipelines.ensure_pipeline(name, arity, "main", &spv)?;
        }

        let (sg_mode, attn_flags) = self.attn_compile_config();
        for (name, is_dec, max_hd) in [
            (pipe_names::ATTN_BF16, false, 256u32),
            (pipe_names::ATTN_BF16_128, false, 128),
            (pipe_names::DECODE_ATTN_BF16, true, 256),
            (pipe_names::DECODE_ATTN_BF16_128, true, 128),
        ] {
            let f16_src = wgsl_attention_online_softmax_hd(true, sg_mode, is_dec, max_hd);
            let spv = compile_wgsl_to_spv(name, &wgsl_packed_kv_to_bf16(&f16_src), "main", attn_flags)?;
            self.pipelines.ensure_pipeline(name, 4, "main", &spv)?;
        }
        for (name, max_hd) in [
            (pipe_names::DECODE_ATTN_BF16_DYN, 256u32),
            (pipe_names::DECODE_ATTN_BF16_128_DYN, 128),
        ] {
            let f16_src = wgsl_attention_online_softmax_dyn(true, sg_mode, true, max_hd);
            let spv = compile_wgsl_to_spv(name, &wgsl_packed_kv_to_bf16(&f16_src), "main", attn_flags)?;
            self.pipelines.ensure_pipeline(name, 5, "main", &spv)?;
        }
        Ok(())
    }

    /// Whether RMSNorm (and the dynamic-subgroup attention path) may use subgroup arithmetic.
    fn use_norm_subgroups(&self) -> bool {
        (self.ctx.caps.supports_subgroup_arithmetic
            && self.ctx.caps.min_subgroup_size >= 8
            && self.ctx.caps.max_subgroup_size <= 32)
            || self.is_sg64_exact()
    }

    /// Subgroup strategy and compile flags shared by every online-softmax attention kernel.
    fn attn_compile_config(&self) -> (AttnSubgroupMode, CompileFlags) {
        let sg_mode = if self.is_sg32_exact() {
            AttnSubgroupMode::FixedWave32
        } else if self.is_sg64_exact() {
            AttnSubgroupMode::FixedWave64
        } else if self.use_norm_subgroups() {
            AttnSubgroupMode::DynamicSubgroup
        } else {
            AttnSubgroupMode::PortableFallback
        };
        let attn_flags = CompileFlags {
            spirv_1_6: self.ctx.caps.spirv_1_6_supported,
            subgroups: sg_mode != AttnSubgroupMode::PortableFallback,
            ..Default::default()
        };
        (sg_mode, attn_flags)
    }

    /// Opens the single reusable `VkCommandBuffer` for recording a full forward pass
    /// (e.g., all 28-36 transformer layers + `lm_head` + `argmax` with zero intermediate submits).
    pub fn begin_batch(&mut self, profile: bool) -> Hc4jResult<()> {
        if self.active_batch.is_some() {
            return Err(Hc4jError::InvalidParam("begin_batch called while batch already open"));
        }
        let want_profile = profile && self.ctx.query_pool.is_some();
        unsafe {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.ctx
                .device
                .begin_command_buffer(self.ctx.cmd_buf, &begin)
                .map_err(|e| Hc4jError::Device(format!("begin_command_buffer: {e:?}")))?;
            if want_profile
                && self.pending_query_resets > 0
                && let Some(qp) = self.ctx.query_pool
            {
                self.ctx.device.cmd_reset_query_pool(
                    self.ctx.cmd_buf,
                    qp,
                    0,
                    self.pending_query_resets,
                );
            }
        }
        let scratch = std::mem::take(&mut self.stage_ranges_scratch);
        self.active_batch = Some(BatchState::new(self.ctx.cmd_buf, want_profile, scratch));
        Ok(())
    }

    /// Allocates and begins recording a reusable primary `VkCommandBuffer` (without
    /// `ONE_TIME_SUBMIT`) suitable for repeated single-`vkQueueSubmit` replay.
    pub fn begin_record_reusable(&mut self, profile: bool) -> Hc4jResult<()> {
        if self.active_batch.is_some() {
            return Err(Hc4jError::InvalidParam(
                "begin_record_reusable called while batch already open",
            ));
        }
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.ctx.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe {
            self.ctx
                .device
                .allocate_command_buffers(&alloc_info)
                .map_err(|e| Hc4jError::Device(format!("vkAllocateCommandBuffers(reusable): {e:?}")))?
                .remove(0)
        };
        let want_profile = profile && self.ctx.query_pool.is_some();
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::empty());
        if let Err(e) = unsafe { self.ctx.device.begin_command_buffer(cmd, &begin) } {
            unsafe { self.ctx.device.free_command_buffers(self.ctx.cmd_pool, &[cmd]) };
            return Err(Hc4jError::Device(format!("begin_command_buffer(reusable): {e:?}")));
        }
        if want_profile && let Some(qp) = self.ctx.query_pool {
            unsafe {
                self.ctx
                    .device
                    .cmd_reset_query_pool(cmd, qp, 0, FAST_QUERY_POOL_SIZE);
            }
        }
        self.active_batch = Some(BatchState::new(cmd, want_profile, Vec::with_capacity(512)));
        Ok(())
    }

    /// Zero-allocation, zero-lookup fast dispatch using a pre-resolved [`FastPipeline`]
    /// and a borrowed `&[u32]` push-constant slice.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_fast(
        &mut self,
        pipe: FastPipeline,
        set: vk::DescriptorSet,
        push_words_slice: &[u32],
        gx: u32,
        gy: u32,
        gz: u32,
        stage: ProfileStage,
        barrier_before: bool,
    ) -> Hc4jResult<()> {
        let push_bytes: &[u8] = bytemuck::cast_slice(push_words_slice);
        self.dispatch_bytes_raw(pipe, set, push_bytes, gx, gy, gz, stage, barrier_before)
    }

    /// Records a compute dispatch into the active `VkCommandBuffer` with push constants and
    /// an optional compute-to-compute memory barrier before the dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(
        &mut self,
        pipeline_name: &str,
        set: vk::DescriptorSet,
        push_bytes: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
        stage: ProfileStage,
        barrier_before: bool,
    ) -> Hc4jResult<()> {
        let pipe = self.pipelines.get_handle(pipeline_name)?;
        self.dispatch_bytes_raw(pipe, set, push_bytes, gx, gy, gz, stage, barrier_before)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_bytes_raw(
        &mut self,
        pipe: FastPipeline,
        set: vk::DescriptorSet,
        push_bytes: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
        stage: ProfileStage,
        barrier_before: bool,
    ) -> Hc4jResult<()> {
        if gx == 0 || gy == 0 || gz == 0 {
            return Ok(());
        }
        if push_bytes.len() > MAX_PUSH_BYTES as usize || !push_bytes.len().is_multiple_of(4) {
            return Err(Hc4jError::InvalidParam(
                "push_bytes must be <= 64 bytes and 4-byte aligned",
            ));
        }

        let batch = self
            .active_batch
            .as_mut()
            .ok_or(Hc4jError::InvalidParam("dispatch called without open batch"))?;

        unsafe {
            let cmd = batch.cmd_buf;
            if barrier_before && batch.has_prior_compute {
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &self.compute_barrier,
                    &[],
                    &[],
                );
            }

            if batch.profile && let Some(qp) = self.ctx.query_pool {
                match batch.active_stage {
                    Some((prev_stage, start_q)) if prev_stage != stage => {
                        if batch.next_query + 2 <= FAST_QUERY_POOL_SIZE {
                            let end_q = batch.next_query;
                            batch.next_query += 1;
                            self.ctx.device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                qp,
                                end_q,
                            );
                            batch.stage_ranges.push((prev_stage, start_q, end_q));
                            let new_start = batch.next_query;
                            batch.next_query += 1;
                            self.ctx.device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                qp,
                                new_start,
                            );
                            batch.active_stage = Some((stage, new_start));
                        } else if batch.next_query < FAST_QUERY_POOL_SIZE {
                            // Query pool full: close prev_stage cleanly instead of dumping later stages into it.
                            let end_q = batch.next_query;
                            batch.next_query += 1;
                            self.ctx.device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                qp,
                                end_q,
                            );
                            batch.stage_ranges.push((prev_stage, start_q, end_q));
                            batch.active_stage = None;
                            batch.dropped_intervals += 1;
                        } else {
                            batch.active_stage = None;
                            batch.dropped_intervals += 1;
                        }
                    }
                    Some((prev_stage, _)) if prev_stage == stage => {}
                    None => {
                        if batch.next_query + 2 <= FAST_QUERY_POOL_SIZE {
                            let q = batch.next_query;
                            batch.next_query += 1;
                            self.ctx.device.cmd_write_timestamp(
                                cmd,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                qp,
                                q,
                            );
                            batch.active_stage = Some((stage, q));
                        } else {
                            batch.dropped_intervals += 1;
                        }
                    }
                    _ => {}
                }
            }

            if batch.last_pipeline != pipe.pipeline {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe.pipeline,
                );
                batch.last_pipeline = pipe.pipeline;
            }
            if batch.last_layout != pipe.layout || batch.last_set != set {
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipe.layout,
                    0,
                    &[set],
                    &[],
                );
                batch.last_layout = pipe.layout;
                batch.last_set = set;
            }
            if !push_bytes.is_empty() {
                self.ctx.device.cmd_push_constants(
                    cmd,
                    pipe.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_bytes,
                );
            }
            self.ctx.device.cmd_dispatch(cmd, gx, gy, gz);
        }

        batch.has_prior_compute = true;
        Ok(())
    }

    /// Records a region copy inside the open batch (e.g., copying only the last prompt row
    /// `[H]` into decode `buf_x` at the end of prefill without an extra queue submit).
    pub fn cmd_copy_in_batch(&mut self, src: &FastBuf, dst: &FastBuf, size: u64) -> Hc4jResult<()> {
        self.cmd_copy_region_in_batch(src, 0, dst, 0, size)
    }

    /// Records a byte-offset buffer copy inside the open batch.
    pub fn cmd_copy_region_in_batch(
        &mut self,
        src: &FastBuf,
        src_offset: u64,
        dst: &FastBuf,
        dst_offset: u64,
        size: u64,
    ) -> Hc4jResult<()> {
        if size == 0 {
            return Ok(());
        }
        if src_offset.saturating_add(size) > src.size || dst_offset.saturating_add(size) > dst.size {
            return Err(Hc4jError::InvalidParam("cmd_copy_region_in_batch exceeds buffer bounds"));
        }
        let batch = self
            .active_batch
            .as_mut()
            .ok_or(Hc4jError::InvalidParam("cmd_copy_region_in_batch without open batch"))?;
        unsafe {
            let cmd = batch.cmd_buf;
            if batch.has_prior_compute {
                let mb = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
            let region = vk::BufferCopy::default()
                .src_offset(src_offset)
                .dst_offset(dst_offset)
                .size(size);
            self.ctx
                .device
                .cmd_copy_buffer(cmd, src.buffer, dst.buffer, &[region]);
            let mb2 = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            self.ctx.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[mb2],
                &[],
                &[],
            );
        }
        batch.has_prior_compute = false;
        Ok(())
    }

    /// Finalizes the currently open batch into a reusable [`CachedCommandBuffer`] without
    /// submitting it, optionally appending a 4-byte trailing copy into `argmax_host`.
    pub fn end_record_reusable(
        &mut self,
        trailing_readback: Option<(&FastBuf, u64)>,
    ) -> Hc4jResult<CachedCommandBuffer> {
        let mut batch = self
            .active_batch
            .take()
            .ok_or(Hc4jError::InvalidParam("end_record_reusable without open batch"))?;
        let cmd = batch.cmd_buf;
        if cmd == self.ctx.cmd_buf {
            return Err(Hc4jError::InvalidParam(
                "end_record_reusable called on one-shot batch command buffer",
            ));
        }

        let res: Hc4jResult<()> = (|| unsafe {
            if batch.profile
                && let (Some(qp), Some((stage, start_q))) =
                    (self.ctx.query_pool, batch.active_stage.take())
            {
                if batch.next_query < FAST_QUERY_POOL_SIZE {
                    let end_q = batch.next_query;
                    batch.next_query += 1;
                    self.ctx.device.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        qp,
                        end_q,
                    );
                    batch.stage_ranges.push((stage, start_q, end_q));
                } else {
                    batch.dropped_intervals += 1;
                }
            }
            if let Some((src, bytes)) = trailing_readback {
                if bytes > src.size || bytes > self.argmax_host.size {
                    return Err(Hc4jError::InvalidParam("trailing readback exceeds buffer"));
                }
                let mb_pre = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[mb_pre],
                    &[],
                    &[],
                );
                let region = vk::BufferCopy::default().size(bytes);
                self.ctx
                    .device
                    .cmd_copy_buffer(cmd, src.buffer, self.argmax_host.buffer, &[region]);
                let mb_post = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                self.ctx.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[mb_post],
                    &[],
                    &[],
                );
            }
            self.ctx
                .device
                .end_command_buffer(cmd)
                .map_err(|e| Hc4jError::Device(format!("end_command_buffer(reusable): {e:?}")))
        })();

        if let Err(e) = res {
            unsafe { self.ctx.device.free_command_buffers(self.ctx.cmd_pool, &[cmd]) };
            return Err(e);
        }

        Ok(CachedCommandBuffer {
            ctx: Arc::clone(&self.ctx),
            cmd,
            profiled: batch.profile,
            next_query: batch.next_query,
            dropped_intervals: batch.dropped_intervals,
            stage_ranges: batch.stage_ranges,
        })
    }

    fn collect_query_profiler(
        &mut self,
        cpu_encode_ms: f64,
        profiled: bool,
        next_query: u32,
        dropped_intervals: u64,
        stage_ranges: &[(ProfileStage, u32, u32)],
    ) -> FastOpProfiler {
        let mut profiler = FastOpProfiler::default();
        if profiled {
            profiler.cpu_encode_ms = cpu_encode_ms;
            profiler.dropped_intervals = dropped_intervals;
        }
        if profiled && next_query > 1 && let Some(qp) = self.ctx.query_pool {
            let count = next_query as usize;
            self.stamps_scratch.resize(count, 0);
            let res = unsafe {
                self.ctx.device.get_query_pool_results(
                    qp,
                    0,
                    &mut self.stamps_scratch,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            };
            if res.is_ok() {
                let ns_per_tick = f64::from(self.ctx.caps.timestamp_period_ns);
                for &(stage, sq, eq) in stage_ranges {
                    let t0 = self.stamps_scratch[sq as usize];
                    let t1 = self.stamps_scratch[eq as usize];
                    let dt_ms = (t1.saturating_sub(t0) as f64) * ns_per_tick / 1_000_000.0;
                    profiler.add_sample(stage, dt_ms);
                }
                profiler.calls = 1;
            }
        }
        profiler
    }

    /// Replays a pre-recorded [`CachedCommandBuffer`] via ONE `vkQueueSubmit` + fence wait,
    /// measuring `cpu_encode_ms` strictly up to the return of `vkQueueSubmit`.
    pub fn submit_reusable_sync(
        &mut self,
        cached: &CachedCommandBuffer,
    ) -> Hc4jResult<FastOpProfiler> {
        let t_submit = std::time::Instant::now();
        let cbs = [cached.cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cbs);
        unsafe {
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], self.ctx.fence)
                .map_err(|e| Hc4jError::Device(format!("queue_submit(reusable): {e:?}")))?;
        }
        let cpu_submit_ms = t_submit.elapsed().as_secs_f64() * 1000.0;
        unsafe {
            self.ctx
                .device
                .wait_for_fences(&[self.ctx.fence], true, u64::MAX)
                .map_err(|e| Hc4jError::Device(format!("wait_for_fences(reusable): {e:?}")))?;
            self.ctx
                .device
                .reset_fences(&[self.ctx.fence])
                .map_err(|e| Hc4jError::Device(format!("reset_fences(reusable): {e:?}")))?;
        }
        let mut ranges = std::mem::take(&mut self.stage_ranges_scratch);
        ranges.clear();
        ranges.extend_from_slice(&cached.stage_ranges);
        let profiler = self.collect_query_profiler(
            cpu_submit_ms,
            cached.profiled,
            cached.next_query,
            cached.dropped_intervals,
            &ranges,
        );
        self.stage_ranges_scratch = ranges;
        if cached.profiled {
            self.pending_query_resets = cached.next_query;
        }
        Ok(profiler)
    }

    /// Replays a pre-recorded [`CachedCommandBuffer`] ending in a 4-byte copy into `argmax_host`,
    /// returning `(winner_u32, profiler)` with zero per-token command recording.
    pub fn submit_reusable_read_u32(
        &mut self,
        cached: &CachedCommandBuffer,
    ) -> Hc4jResult<(u32, FastOpProfiler)> {
        let profiler = self.submit_reusable_sync(cached)?;
        let mut raw = [0u8; 4];
        self.argmax_host.read_host_bytes(&mut raw)?;
        Ok((u32::from_le_bytes(raw), profiler))
    }

    fn finish_and_submit(&mut self, trailing_readback: Option<(&FastBuf, u64)>) -> Hc4jResult<FastOpProfiler> {
        let mut batch = self
            .active_batch
            .take()
            .ok_or(Hc4jError::InvalidParam("submit_batch without open batch"))?;

        unsafe {
            if batch.profile && let (Some(qp), Some((stage, start_q))) = (self.ctx.query_pool, batch.active_stage.take()) {
                if batch.next_query < FAST_QUERY_POOL_SIZE {
                    let end_q = batch.next_query;
                    batch.next_query += 1;
                    self.ctx.device.cmd_write_timestamp(
                        self.ctx.cmd_buf,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        qp,
                        end_q,
                    );
                    batch.stage_ranges.push((stage, start_q, end_q));
                } else {
                    batch.dropped_intervals += 1;
                }
            }

            if let Some((src, bytes)) = trailing_readback {
                if bytes > src.size || bytes > self.argmax_host.size {
                    return Err(Hc4jError::InvalidParam("trailing readback exceeds buffer"));
                }
                let mb_pre = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.ctx.device.cmd_pipeline_barrier(
                    self.ctx.cmd_buf,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[mb_pre],
                    &[],
                    &[],
                );
                let region = vk::BufferCopy::default().size(bytes);
                self.ctx.device.cmd_copy_buffer(
                    self.ctx.cmd_buf,
                    src.buffer,
                    self.argmax_host.buffer,
                    &[region],
                );
                let mb_post = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                self.ctx.device.cmd_pipeline_barrier(
                    self.ctx.cmd_buf,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[mb_post],
                    &[],
                    &[],
                );
            }

            self.ctx
                .device
                .end_command_buffer(self.ctx.cmd_buf)
                .map_err(|e| Hc4jError::Device(format!("end_command_buffer: {e:?}")))?;

            let cpu_encode_ms = batch.encode_start.elapsed().as_secs_f64() * 1000.0;
            let cbs = [self.ctx.cmd_buf];
            let submit = vk::SubmitInfo::default().command_buffers(&cbs);
            self.ctx
                .device
                .queue_submit(self.ctx.queue, &[submit], self.ctx.fence)
                .map_err(|e| Hc4jError::Device(format!("queue_submit: {e:?}")))?;
            self.ctx
                .device
                .wait_for_fences(&[self.ctx.fence], true, u64::MAX)
                .map_err(|e| Hc4jError::Device(format!("wait_for_fences: {e:?}")))?;
            self.ctx
                .device
                .reset_fences(&[self.ctx.fence])
                .map_err(|e| Hc4jError::Device(format!("reset_fences: {e:?}")))?;

            let mut profiler = FastOpProfiler::default();
            if batch.profile {
                profiler.cpu_encode_ms = cpu_encode_ms;
                profiler.dropped_intervals = batch.dropped_intervals;
            }
            if batch.profile && batch.next_query > 1 && let Some(qp) = self.ctx.query_pool {
                let count = batch.next_query as usize;
                self.stamps_scratch.resize(count, 0);
                let res = self.ctx.device.get_query_pool_results(
                    qp,
                    0,
                    &mut self.stamps_scratch,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                );
                if res.is_ok() {
                    let ns_per_tick = f64::from(self.ctx.caps.timestamp_period_ns);
                    for &(stage, sq, eq) in &batch.stage_ranges {
                        let t0 = self.stamps_scratch[sq as usize];
                        let t1 = self.stamps_scratch[eq as usize];
                        let dt_ms = (t1.saturating_sub(t0) as f64) * ns_per_tick / 1_000_000.0;
                        profiler.add_sample(stage, dt_ms);
                    }
                    profiler.calls = 1;
                }
            }

            if batch.profile {
                self.pending_query_resets = batch.next_query;
            }
            self.stage_ranges_scratch = batch.stage_ranges;
            Ok(profiler)
        }
    }

    /// Closes the command buffer, copies 4 bytes from `src_u32` into the persistently mapped
    /// host argmax buffer, submits once, waits once, and returns the winning `u32` + GPU timings.
    pub fn submit_batch_read_u32(&mut self, src_u32: &FastBuf) -> Hc4jResult<(u32, FastOpProfiler)> {
        let profiler = self.finish_and_submit(Some((src_u32, 4)))?;
        let mut raw = [0u8; 4];
        self.argmax_host.read_host_bytes(&mut raw)?;
        Ok((u32::from_le_bytes(raw), profiler))
    }

    /// Closes the command buffer, submits once, waits once, and returns GPU timings.
    pub fn submit_batch_sync(&mut self) -> Hc4jResult<FastOpProfiler> {
        self.finish_and_submit(None)
    }
}

/// Encodes `[u32]` / `[f32]` push constants into a compact 4-byte aligned stack array.
#[inline]
pub fn push_words(words: &[u32]) -> Vec<u8> {
    bytemuck::cast_slice(words).to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::quant::types::{
        QuantType, bf16_bits_to_f32, dequantize_row_cpu, f32_to_bf16_bits, f32_to_f16_bits, quantize_row_cpu,
    };

    fn cpu_f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let mant = (bits & 0x03FF) as u32;
        if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let val = (mant as f32) * f32::from_bits(0x3380_0000);
                if sign != 0 { -val } else { val }
            }
        } else if exp == 31 {
            f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
        }
    }

    #[test]
    fn vulkan_fast_probe_device_and_vram_lifecycle() {
        if !is_available() {
            return;
        }
        let caps = probe_caps().expect("probe_caps");
        eprintln!("vulkan_fast probe: {}", caps.summary_line());

        let dev = VulkanFastDevice::new().expect("VulkanFastDevice::new");
        let baseline = dev.vram_allocated_bytes();
        {
            let buf = dev.alloc_device(1024 * 1024).expect("alloc 1 MiB");
            assert!(dev.vram_allocated_bytes() >= baseline + 1024 * 1024);
            let data: Vec<f32> = (0..1024).map(|i| i as f32 * 0.5).collect();
            dev.upload_f32(&buf, &data).expect("upload");
            let back = dev.download_f32(&buf, 1024).expect("download");
            assert_eq!(back, data);
        }
        assert_eq!(dev.vram_allocated_bytes(), baseline);
    }

    #[test]
    fn vulkan_fast_argmax_151936_parity() {
        if !is_available() {
            return;
        }
        let mut dev = VulkanFastDevice::new().expect("VulkanFastDevice::new");
        let n = 151_936usize;
        let num_groups = n.div_ceil(256).min(256);
        let mut logits = vec![-5.0f32; n];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = ((i % 997) as f32) * 0.01 - 2.0;
        }
        let winner = 148_777usize;
        logits[winner] = 19.875;

        let b_logits = dev.alloc_device((n * 4) as u64).unwrap();
        let b_pvals = dev.alloc_device((num_groups * 4) as u64).unwrap();
        let b_pidxs = dev.alloc_device((num_groups * 4) as u64).unwrap();
        let b_out = dev.alloc_device(16).unwrap();
        dev.upload_f32(&b_logits, &logits).unwrap();

        let s1 = dev.alloc_descriptor_set(&[&b_logits, &b_pvals, &b_pidxs]).unwrap();
        let s2 = dev.alloc_descriptor_set(&[&b_pvals, &b_pidxs, &b_out]).unwrap();

        dev.begin_batch(true).unwrap();
        dev.dispatch(
            pipe_names::ARGMAX_STAGE1,
            s1,
            &push_words(&[n as u32, num_groups as u32]),
            num_groups as u32,
            1,
            1,
            ProfileStage::Argmax,
            false,
        )
        .unwrap();
        dev.dispatch(
            pipe_names::ARGMAX_STAGE2,
            s2,
            &push_words(&[num_groups as u32]),
            1,
            1,
            1,
            ProfileStage::Argmax,
            true,
        )
        .unwrap();
        let (got, profiler) = dev.submit_batch_read_u32(&b_out).unwrap();
        assert_eq!(got, winner as u32);
        eprintln!("argmax 151936 profiler: {}", profiler.format_summary(1));
    }

    #[test]
    fn profiler_records_balanced_intervals_across_40_layers() {
        if !is_available() {
            return;
        }
        let mut dev = VulkanFastDevice::new().expect("VulkanFastDevice::new");
        let a = dev.alloc_device(256 * 4).unwrap();
        let b = dev.alloc_device(256 * 4).unwrap();
        dev.upload_f32(&a, &vec![1.0f32; 256]).unwrap();
        dev.upload_f32(&b, &vec![0.5f32; 256]).unwrap();
        let set_add = dev.alloc_descriptor_set(&[&a, &b]).unwrap();
        let set_rope = dev.alloc_descriptor_set(&[&a]).unwrap();
        let pc_add = push_words(&[256u32]);
        let pc_rope = push_words(&[1u32, 1u32, 4u32, 64u32, 0u32, 0u32, 10000.0f32.to_bits(), 1.0f32.to_bits()]);

        dev.begin_batch(true).unwrap();
        for _layer in 0..40 {
            for stage in [
                ProfileStage::Norm,
                ProfileStage::QkvProj,
                ProfileStage::RopeKv,
                ProfileStage::Attention,
                ProfileStage::OProj,
                ProfileStage::Mlp,
            ] {
                if stage == ProfileStage::RopeKv {
                    dev.dispatch(pipe_names::ROPE, set_rope, &pc_rope, 1, 1, 1, stage, true)
                        .unwrap();
                } else {
                    dev.dispatch(pipe_names::ADD_IN_PLACE, set_add, &pc_add, 1, 1, 1, stage, true)
                        .unwrap();
                }
            }
        }
        dev.dispatch(
            pipe_names::ADD_IN_PLACE,
            set_add,
            &pc_add,
            1,
            1,
            1,
            ProfileStage::LmHead,
            true,
        )
        .unwrap();
        dev.dispatch(
            pipe_names::ADD_IN_PLACE,
            set_add,
            &pc_add,
            1,
            1,
            1,
            ProfileStage::Argmax,
            true,
        )
        .unwrap();
        let prof = dev.submit_batch_sync().unwrap();
        assert_eq!(prof.dropped_intervals, 0, "profiler should not overflow 4096-query pool");
        assert!(
            prof.recorded_intervals >= 242,
            "expected >= 242 intervals across 40 layers, got {}",
            prof.recorded_intervals
        );
        if dev.caps().timestamp_period_ns > 0.0 {
            assert!(prof.total_gpu_ms > 0.0, "total GPU ms should be > 0");
            assert!(prof.cpu_encode_ms > 0.0, "cpu_encode_ms should be > 0");
            assert!(
                prof.rope_kv_ms < prof.total_gpu_ms * 0.5,
                "rope_kv_ms ({}) must not absorb the rest of the 40-layer batch (total {})",
                prof.rope_kv_ms,
                prof.total_gpu_ms
            );
        }
    }

    #[test]
    fn vulkan_fast_quant_gemv_and_prefill_gemm_parity() {
        if !is_available() {
            return;
        }
        let mut dev = VulkanFastDevice::new().expect("VulkanFastDevice::new");
        let n = 65usize;
        let k = 512usize; // Divisible by 256 (2 K-blocks)
        let a: Vec<f32> = (0..k).map(|i| (((i * 17) % 101) as f32 - 50.0) * 0.03).collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.125 - 2.0).collect();

        let b_a = dev.alloc_device((k * 4) as u64).unwrap();
        let b_q8_1 = dev.alloc_device(((k / 32) * 9 * 4) as u64).unwrap();
        let b_bias = dev.alloc_device((n * 4) as u64).unwrap();
        let b_out = dev.alloc_device((n * 4) as u64).unwrap();
        dev.upload_f32(&b_a, &a).unwrap();
        dev.upload_f32(&b_bias, &bias).unwrap();

        for q in [QuantType::Q4_0, QuantType::Q8_0, QuantType::Q4_K, QuantType::Q6_K] {
            let mut w_raw = Vec::new();
            let mut ref_out = vec![0.0f32; n];
            for row in 0..n {
                let wf: Vec<f32> = (0..k)
                    .map(|c| {
                        let v = ((row * 31 + c * 13) % 89) as f32 - 44.0;
                        v * 0.025
                    })
                    .collect();
                let mut qb = quantize_row_cpu(q, &wf).unwrap();
                let mut dq = vec![0.0f32; k];
                dequantize_row_cpu(q, &qb, &mut dq).unwrap();
                ref_out[row] = dq.iter().zip(&a).map(|(x, y)| x * y).sum::<f32>() + bias[row];
                w_raw.append(&mut qb);
            }
            let padded_len = (w_raw.len() + 3) & !3;
            w_raw.resize(padded_len, 0);
            let b_w = dev.alloc_device(w_raw.len() as u64).unwrap();
            dev.upload_buf_bytes(&b_w, &w_raw).unwrap();

            // 1. Test non-dp4a fallback GEMV with bias
            let set_fb = dev.alloc_descriptor_set(&[&b_a, &b_w, &b_bias, &b_out]).unwrap();
            dev.begin_batch(false).unwrap();
            dev.dispatch(
                pipe_names::gemv_f32_fb(q),
                set_fb,
                &push_words(&[n as u32, k as u32, 1]),
                n.div_ceil(4) as u32,
                1,
                1,
                ProfileStage::Mlp,
                false,
            )
            .unwrap();
            dev.submit_batch_sync().unwrap();
            let got_fb = dev.download_f32(&b_out, n).unwrap();
            for i in 0..n {
                let err = (got_fb[i] - ref_out[i]).abs();
                assert!(err < 1e-2, "{q:?} fb row {i}: got {} vs ref {}", got_fb[i], ref_out[i]);
            }

            // 2. Test hardware dp4a GEMV when supported
            if dev.caps().supports_dp4a {
                let set_q8 = dev.alloc_descriptor_set(&[&b_a, &b_q8_1]).unwrap();
                let set_dp4a = dev.alloc_descriptor_set(&[&b_q8_1, &b_w, &b_bias, &b_out]).unwrap();
                dev.begin_batch(false).unwrap();
                dev.dispatch(
                    pipe_names::QUANTIZE_Q8_1,
                    set_q8,
                    &push_words(&[k as u32, 1]),
                    quantize_q8_1_dispatch_x(k, dev.is_sg32_exact()),
                    1,
                    1,
                    ProfileStage::Mlp,
                    false,
                )
                .unwrap();
                dev.dispatch(
                    pipe_names::gemv_dp4a(q),
                    set_dp4a,
                    &push_words(&[n as u32, k as u32, 1]),
                    n.div_ceil(gemv_dp4a_rows_per_wg() as usize) as u32,
                    1,
                    1,
                    ProfileStage::Mlp,
                    true,
                )
                .unwrap();
                dev.submit_batch_sync().unwrap();
                let got_dp4a = dev.download_f32(&b_out, n).unwrap();
                for i in 0..n {
                    let tol = (ref_out[i].abs() * 0.03).max(0.15);
                    let err = (got_dp4a[i] - ref_out[i]).abs();
                    assert!(
                        err < tol,
                        "{q:?} dp4a row {i}: got {} vs ref {} (err {err}, tol {tol})",
                        got_dp4a[i],
                        ref_out[i]
                    );
                }
            }

            // 3. Test dequant_to_f16 + matmul_f32_f16_tiled (M=4)
            let m = 4usize;
            let mut a_mat = vec![0.0f32; m * k];
            for r in 0..m {
                for c in 0..k {
                    a_mat[r * k + c] = if r == 0 {
                        a[c]
                    } else {
                        ((r * 7 + c * 3) % 31) as f32 * 0.05 - 0.7
                    };
                }
            }
            let b_am = dev.alloc_device((m * k * 4) as u64).unwrap();
            let b_wf16 = dev.alloc_device((n * (k / 2) * 4) as u64).unwrap();
            let b_cm = dev.alloc_device((m * n * 4) as u64).unwrap();
            dev.upload_f32(&b_am, &a_mat).unwrap();
            let set_deq = dev.alloc_descriptor_set(&[&b_w, &b_wf16]).unwrap();
            let set_mm = dev.alloc_descriptor_set(&[&b_am, &b_wf16, &b_bias, &b_cm]).unwrap();
            dev.begin_batch(false).unwrap();
            dev.dispatch(
                pipe_names::dequant_f16(q),
                set_deq,
                &push_words(&[n as u32, k as u32]),
                dequant_dispatch_x(q, n, k),
                1,
                1,
                ProfileStage::Mlp,
                false,
            )
            .unwrap();
            dev.dispatch(
                pipe_names::MATMUL_F32_F16,
                set_mm,
                &push_words(&[m as u32, k as u32, n as u32, 1]),
                n.div_ceil(64) as u32,
                m.div_ceil(32) as u32,
                1,
                ProfileStage::Mlp,
                true,
            )
            .unwrap();
            dev.submit_batch_sync().unwrap();
            let got_mm = dev.download_f32(&b_cm, m * n).unwrap();
            for col in 0..n {
                let err = (got_mm[col] - ref_out[col]).abs();
                assert!(
                    err < 0.05,
                    "{q:?} prefill mm row 0 col {col}: got {} vs ref {}",
                    got_mm[col],
                    ref_out[col]
                );
            }
        }
    }

    #[test]
    fn vulkan_fast_attention_norm_rope_parity() {
        if !is_available() {
            return;
        }
        let mut dev = VulkanFastDevice::new().expect("VulkanFastDevice::new");

        // Test RMSNorm + Residual
        let d = 64usize;
        let x: Vec<f32> = (0..d).map(|i| (i as f32) * 0.03 - 0.8).collect();
        let res: Vec<f32> = (0..d).map(|i| (i as f32) * 0.01 + 0.2).collect();
        let w: Vec<f32> = (0..d).map(|i| 1.0 + (i as f32) * 0.005).collect();
        let eps = 1e-5f32;
        let sum_vec: Vec<f32> = x.iter().zip(&res).map(|(a, b)| a + b).collect();
        let rms = (sum_vec.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt();
        let ref_norm: Vec<f32> = sum_vec.iter().zip(&w).map(|(v, wi)| v / rms * wi).collect();

        let b_x = dev.alloc_device((d * 4) as u64).unwrap();
        let b_r = dev.alloc_device((d * 4) as u64).unwrap();
        let b_w = dev.alloc_device((d * 4) as u64).unwrap();
        let b_o = dev.alloc_device((d * 4) as u64).unwrap();
        dev.upload_f32(&b_x, &x).unwrap();
        dev.upload_f32(&b_r, &res).unwrap();
        dev.upload_f32(&b_w, &w).unwrap();
        let set_norm = dev.alloc_descriptor_set(&[&b_x, &b_r, &b_w, &b_o]).unwrap();
        let set_rms_v4 = dev.alloc_descriptor_set(&[&b_x, &b_w, &b_o]).unwrap();
        for pipe in [pipe_names::RESIDUAL_RMS_NORM, pipe_names::RESIDUAL_RMS_NORM_VEC4] {
            dev.upload_f32(&b_x, &x).unwrap();
            dev.begin_batch(false).unwrap();
            dev.dispatch(
                pipe,
                set_norm,
                &push_words(&[1, d as u32, eps.to_bits(), 0.0f32.to_bits()]),
                1,
                1,
                1,
                ProfileStage::Norm,
                false,
            )
            .unwrap();
            dev.submit_batch_sync().unwrap();
            let got_norm = dev.download_f32(&b_o, d).unwrap();
            for i in 0..d {
                assert!((got_norm[i] - ref_norm[i]).abs() < 1e-5, "{pipe} idx {i}");
            }
        }
        // b_x now holds x + res in-place; test RMS_NORM_VEC4 against ref_norm too
        dev.begin_batch(false).unwrap();
        dev.dispatch(
            pipe_names::RMS_NORM_VEC4,
            set_rms_v4,
            &push_words(&[1, d as u32, eps.to_bits(), 0.0f32.to_bits()]),
            1,
            1,
            1,
            ProfileStage::Norm,
            false,
        )
        .unwrap();
        dev.submit_batch_sync().unwrap();
        let got_rms_v4 = dev.download_f32(&b_o, d).unwrap();
        for i in 0..d {
            assert!((got_rms_v4[i] - ref_norm[i]).abs() < 1e-5, "rms_norm_vec4 idx {i}");
        }

        // Test single-pass F16, BF16, and F32 KV GQA Attention parity (H_q=4, H_kv=2, D_h=64, seq=3)
        let h_q = 4usize;
        let h_kv = 2usize;
        let head_dim = 64usize;
        let max_seq = 8usize;
        let seq = 3usize;
        let q: Vec<f32> = (0..h_q * head_dim).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        let k_in: Vec<f32> = (0..seq * h_kv * head_dim)
            .map(|i| ((i * 3 % 31) as f32 - 15.0) * 0.04)
            .collect();
        let v_in: Vec<f32> = (0..seq * h_kv * head_dim)
            .map(|i| ((i * 5 % 23) as f32 - 11.0) * 0.06)
            .collect();

        // CPU references at last token (m=1, kv_end=3) for F16, BF16, and F32 KV
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let round_f16 = |x: f32| cpu_f16_to_f32(f32_to_f16_bits(x));
        let round_bf16 = |x: f32| bf16_bits_to_f32(f32_to_bf16_bits(x));
        let round_none = |x: f32| x;
        let compute_attn_ref = |round: &dyn Fn(f32) -> f32| -> Vec<f32> {
            let mut out = vec![0.0f32; h_q * head_dim];
            for qh in 0..h_q {
                let kvh = qh / (h_q / h_kv);
                let mut scores = vec![0.0f32; seq];
                for t in 0..seq {
                    let mut dot = 0.0f32;
                    for d_i in 0..head_dim {
                        let kf = round(k_in[(t * h_kv + kvh) * head_dim + d_i]);
                        dot += q[qh * head_dim + d_i] * kf;
                    }
                    scores[t] = dot * scale;
                }
                let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let sum_e: f32 = exps.iter().sum();
                for d_i in 0..head_dim {
                    let mut acc = 0.0f32;
                    for t in 0..seq {
                        let vf = round(v_in[(t * h_kv + kvh) * head_dim + d_i]);
                        acc += (exps[t] / sum_e) * vf;
                    }
                    out[qh * head_dim + d_i] = acc;
                }
            }
            out
        };
        let cpu_ref_f16 = compute_attn_ref(&round_f16);
        let cpu_ref_bf16 = compute_attn_ref(&round_bf16);
        let cpu_ref_f32 = compute_attn_ref(&round_none);
        dev.precompile_bf16_kv_pipelines().unwrap();

        let b_q = dev.alloc_device((h_q * head_dim * 4) as u64).unwrap();
        let b_kin = dev.alloc_device((seq * h_kv * head_dim * 4) as u64).unwrap();
        let b_vin = dev.alloc_device((seq * h_kv * head_dim * 4) as u64).unwrap();
        let kv_u32_elems = h_kv * max_seq * (head_dim / 2);
        let b_kc_f16 = dev.alloc_device((kv_u32_elems * 4) as u64).unwrap();
        let b_vc_f16 = dev.alloc_device((kv_u32_elems * 4) as u64).unwrap();
        let b_kc_bf16 = dev.alloc_device((kv_u32_elems * 4) as u64).unwrap();
        let b_vc_bf16 = dev.alloc_device((kv_u32_elems * 4) as u64).unwrap();
        let kv_f32_elems = h_kv * max_seq * head_dim;
        let b_kc_f32 = dev.alloc_device((kv_f32_elems * 4) as u64).unwrap();
        let b_vc_f32 = dev.alloc_device((kv_f32_elems * 4) as u64).unwrap();
        let b_aout = dev.alloc_device((h_q * head_dim * 4) as u64).unwrap();
        dev.upload_f32(&b_q, &q).unwrap();
        dev.upload_f32(&b_kin, &k_in).unwrap();
        dev.upload_f32(&b_vin, &v_in).unwrap();

        let s_kv16 = dev.alloc_descriptor_set(&[&b_kin, &b_vin, &b_kc_f16, &b_vc_f16]).unwrap();
        let s_attn16 = dev.alloc_descriptor_set(&[&b_q, &b_kc_f16, &b_vc_f16, &b_aout]).unwrap();
        let s_kvbf16 = dev.alloc_descriptor_set(&[&b_kin, &b_vin, &b_kc_bf16, &b_vc_bf16]).unwrap();
        let s_attnbf16 = dev.alloc_descriptor_set(&[&b_q, &b_kc_bf16, &b_vc_bf16, &b_aout]).unwrap();
        let s_kv32 = dev.alloc_descriptor_set(&[&b_kin, &b_vin, &b_kc_f32, &b_vc_f32]).unwrap();
        let s_attn32 = dev.alloc_descriptor_set(&[&b_q, &b_kc_f32, &b_vc_f32, &b_aout]).unwrap();

        dev.begin_batch(false).unwrap();
        let pairs = seq * h_kv * (head_dim / 2);
        for (pipe, set) in [(pipe_names::KV_APPEND_F16, s_kv16), (pipe_names::KV_APPEND_BF16, s_kvbf16)] {
            dev.dispatch(
                pipe,
                set,
                &push_words(&[seq as u32, h_kv as u32, head_dim as u32, max_seq as u32, 0]),
                pairs.div_ceil(256) as u32,
                1,
                1,
                ProfileStage::RopeKv,
                false,
            )
            .unwrap();
        }
        dev.dispatch(
            pipe_names::KV_APPEND_F32,
            s_kv32,
            &push_words(&[seq as u32, h_kv as u32, head_dim as u32, max_seq as u32, 0]),
            (seq * h_kv * head_dim).div_ceil(256) as u32,
            1,
            1,
            ProfileStage::RopeKv,
            false,
        )
        .unwrap();
        dev.submit_batch_sync().unwrap();

        let attn_pc = push_words(&[
            1,
            h_q as u32,
            h_kv as u32,
            head_dim as u32,
            max_seq as u32,
            (seq - 1) as u32,
            0,
            scale.to_bits(),
            0.0f32.to_bits(),
        ]);
        for (pipe, set, cpu_ref, tol) in [
            (pipe_names::ATTN_F16, s_attn16, &cpu_ref_f16, 2e-3f32),
            (pipe_names::DECODE_ATTN_F16, s_attn16, &cpu_ref_f16, 2e-3f32),
            (pipe_names::ATTN_BF16, s_attnbf16, &cpu_ref_bf16, 2e-3f32),
            (pipe_names::ATTN_BF16_128, s_attnbf16, &cpu_ref_bf16, 2e-3f32),
            (pipe_names::DECODE_ATTN_BF16, s_attnbf16, &cpu_ref_bf16, 2e-3f32),
            (pipe_names::DECODE_ATTN_BF16_128, s_attnbf16, &cpu_ref_bf16, 2e-3f32),
            (pipe_names::ATTN_F32, s_attn32, &cpu_ref_f32, 1e-4f32),
            (pipe_names::DECODE_ATTN_F32, s_attn32, &cpu_ref_f32, 1e-4f32),
        ] {
            dev.begin_batch(false).unwrap();
            dev.dispatch(pipe, set, &attn_pc, h_q as u32, 1, 1, ProfileStage::Attention, false)
                .unwrap();
            dev.submit_batch_sync().unwrap();
            let got_attn = dev.download_f32(&b_aout, h_q * head_dim).unwrap();
            for i in 0..h_q * head_dim {
                assert!(
                    (got_attn[i] - cpu_ref[i]).abs() < tol,
                    "{pipe} idx {i}: {} vs {} (tol {tol})",
                    got_attn[i],
                    cpu_ref[i]
                );
            }
        }
    }

    #[test]
    fn coopmat_gemm_f16_parity_if_supported() {
        if !is_available() {
            return;
        }
        let mut dev = VulkanFastDevice::new().expect("VulkanFastDevice::new");
        if !dev.has_coopmat_gemm() {
            eprintln!("coopmat_gemm_f16 skipped (coopmat_16x16x16_f16_f32=false on this GPU)");
            return;
        }

        for &(pipe, tile_m, tile_n, m, k, n, with_bias) in &[
            (pipe_names::COOPMAT_GEMM_F16_64X64, 64usize, 64usize, 64usize, 64usize, 64usize, false),
            (pipe_names::COOPMAT_GEMM_F16_64X64, 64, 64, 113, 256, 131, true),
            (pipe_names::COOPMAT_GEMM_F16_64, 64, 128, 48, 64, 64, false),
            (pipe_names::COOPMAT_GEMM_F16_64, 64, 128, 48, 256, 131, true),
            (pipe_names::COOPMAT_GEMM_F16, 128, 128, 128, 256, 256, false),
            (pipe_names::COOPMAT_GEMM_F16, 128, 128, 113, 256, 131, true),
        ] {
            let a_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.04)
                .collect();
            let b_f32: Vec<f32> = (0..n * k)
                .map(|i| (((i * 13 + 3) % 37) as f32 - 18.0) * 0.03)
                .collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.05 - 1.5).collect();

            let mut a_f16_bytes = Vec::with_capacity(m * k * 2);
            let mut a_q = vec![0.0f32; m * k];
            for (i, &x) in a_f32.iter().enumerate() {
                let bits = f32_to_f16_bits(x);
                a_f16_bytes.extend_from_slice(&bits.to_le_bytes());
                a_q[i] = cpu_f16_to_f32(bits);
            }
            let mut b_f16_bytes = Vec::with_capacity(n * k * 2);
            let mut b_q = vec![0.0f32; n * k];
            for (i, &x) in b_f32.iter().enumerate() {
                let bits = f32_to_f16_bits(x);
                b_f16_bytes.extend_from_slice(&bits.to_le_bytes());
                b_q[i] = cpu_f16_to_f32(bits);
            }

            let mut cpu_ref = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut sum = 0.0f32;
                    for kk in 0..k {
                        sum += a_q[r * k + kk] * b_q[c * k + kk];
                    }
                    if with_bias {
                        sum += bias[c];
                    }
                    cpu_ref[r * n + c] = sum;
                }
            }

            let b_af32 = dev.alloc_device((m * k * 4) as u64).unwrap();
            let b_af16 = dev.alloc_device((m * k * 2).max(16) as u64).unwrap();
            let b_bf16 = dev.alloc_device((n * k * 2).max(16) as u64).unwrap();
            let b_bias = dev.alloc_device((n * 4) as u64).unwrap();
            let b_out = dev.alloc_device((m * n * 4) as u64).unwrap();
            dev.upload_f32(&b_af32, &a_f32).unwrap();
            dev.upload_buf_bytes(&b_bf16, &b_f16_bytes).unwrap();
            dev.upload_f32(&b_bias, &bias).unwrap();

            let set_cast = dev.alloc_descriptor_set(&[&b_af32, &b_af16]).unwrap();
            let set_mm = dev
                .alloc_linear_descriptor_set(
                    &b_af16,
                    &b_bf16,
                    if with_bias { Some(&b_bias) } else { None },
                    &b_out,
                    false,
                )
                .unwrap();

            dev.begin_batch(false).unwrap();
            let n_pairs = (m * k) / 2;
            dev.dispatch(
                pipe_names::CAST_F32_TO_F16,
                set_cast,
                &push_words(&[n_pairs as u32]),
                n_pairs.div_ceil(256) as u32,
                1,
                1,
                ProfileStage::Mlp,
                false,
            )
            .unwrap();
            dev.dispatch(
                pipe,
                set_mm,
                &push_words(&[m as u32, k as u32, n as u32, u32::from(with_bias)]),
                n.div_ceil(tile_n) as u32,
                m.div_ceil(tile_m) as u32,
                1,
                ProfileStage::Mlp,
                true,
            )
            .unwrap();
            dev.submit_batch_sync().unwrap();
            let got = dev.download_f32(&b_out, m * n).unwrap();
            for i in 0..m * n {
                let err = (got[i] - cpu_ref[i]).abs();
                assert!(
                    err < 0.05,
                    "{pipe} ({m}x{k}x{n}, bias={with_bias}) idx {i}: got {} vs ref {}",
                    got[i],
                    cpu_ref[i]
                );
            }
        }
    }

    #[test]
    fn coopmat_gemm_q4k_parity_if_supported() {
        if !is_available() {
            return;
        }
        let mut dev = VulkanFastDevice::new().expect("VulkanFastDevice::new");
        if !dev.has_coopmat_q4k_gemm() {
            eprintln!("coopmat_gemm_q4k skipped (coopmat_16x16x16_f16_f32=false on this GPU)");
            return;
        }

        for &(pipe, tile_m, tile_n, m, k, n, with_bias) in &[
            (pipe_names::COOPMAT_GEMM_Q4K_64X64, 64usize, 64usize, 64usize, 256usize, 64usize, false),
            (pipe_names::COOPMAT_GEMM_Q4K_64X64, 64, 64, 113, 512, 131, true),
            (pipe_names::COOPMAT_GEMM_Q4K_64, 64, 128, 64, 256, 128, false),
            (pipe_names::COOPMAT_GEMM_Q4K_64, 64, 128, 48, 512, 131, true),
            (pipe_names::COOPMAT_GEMM_Q4K, 128, 128, 128, 256, 128, false),
            (pipe_names::COOPMAT_GEMM_Q4K, 128, 128, 113, 512, 131, true),
        ] {
            let a_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.03)
                .collect();
            let b_src: Vec<f32> = (0..n * k)
                .map(|i| (((i * 17 + 5) % 37) as f32 - 18.0) * 0.025)
                .collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.02 - 1.0).collect();

            let mut a_q = vec![0.0f32; m * k];
            for (i, &x) in a_f32.iter().enumerate() {
                a_q[i] = cpu_f16_to_f32(f32_to_f16_bits(x));
            }
            let b_q4k_bytes = quantize_row_cpu(QuantType::Q4_K, &b_src).unwrap();
            let mut b_deq = vec![0.0f32; n * k];
            dequantize_row_cpu(QuantType::Q4_K, &b_q4k_bytes, &mut b_deq).unwrap();

            let mut cpu_ref = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut sum = 0.0f64;
                    for kk in 0..k {
                        sum += f64::from(a_q[r * k + kk]) * f64::from(b_deq[c * k + kk]);
                    }
                    if with_bias {
                        sum += f64::from(bias[c]);
                    }
                    cpu_ref[r * n + c] = sum;
                }
            }

            let b_af32 = dev.alloc_device((m * k * 4) as u64).unwrap();
            let b_af16 = dev.alloc_device((m * k * 2).max(16) as u64).unwrap();
            let b_bq4k = dev.alloc_device((b_q4k_bytes.len() as u64).max(16)).unwrap();
            let b_bias = dev.alloc_device((n * 4) as u64).unwrap();
            let b_out = dev.alloc_device((m * n * 4) as u64).unwrap();
            dev.upload_f32(&b_af32, &a_f32).unwrap();
            dev.upload_buf_bytes(&b_bq4k, &b_q4k_bytes).unwrap();
            dev.upload_f32(&b_bias, &bias).unwrap();

            let set_cast = dev.alloc_descriptor_set(&[&b_af32, &b_af16]).unwrap();
            let set_mm = dev
                .alloc_linear_descriptor_set(
                    &b_af16,
                    &b_bq4k,
                    if with_bias { Some(&b_bias) } else { None },
                    &b_out,
                    false,
                )
                .unwrap();

            dev.begin_batch(false).unwrap();
            let n_pairs = (m * k) / 2;
            dev.dispatch(
                pipe_names::CAST_F32_TO_F16,
                set_cast,
                &push_words(&[n_pairs as u32]),
                n_pairs.div_ceil(256) as u32,
                1,
                1,
                ProfileStage::Mlp,
                false,
            )
            .unwrap();
            dev.dispatch(
                pipe,
                set_mm,
                &push_words(&[m as u32, k as u32, n as u32, u32::from(with_bias)]),
                n.div_ceil(tile_n) as u32,
                m.div_ceil(tile_m) as u32,
                1,
                ProfileStage::Mlp,
                true,
            )
            .unwrap();
            dev.submit_batch_sync().unwrap();
            let got = dev.download_f32(&b_out, m * n).unwrap();
            for i in 0..m * n {
                let err = (f64::from(got[i]) - cpu_ref[i]).abs();
                assert!(
                    err <= 3e-2,
                    "{pipe} ({m}x{k}x{n}, bias={with_bias}) idx {i}: got {} vs ref {} (err {err})",
                    got[i],
                    cpu_ref[i]
                );
            }
        }
    }

    #[test]
    fn coopmat_gemm_q6k_parity_if_supported() {
        if !is_available() {
            return;
        }
        let mut dev = VulkanFastDevice::new().expect("VulkanFastDevice::new");
        if !dev.has_coopmat_q6k_gemm() {
            eprintln!("coopmat_gemm_q6k skipped (coopmat_16x16x16_f16_f32=false on this GPU)");
            return;
        }

        for &(pipe, tile_m, tile_n, m, k, n, with_bias) in &[
            (pipe_names::COOPMAT_GEMM_Q6K_64X64, 64usize, 64usize, 64usize, 256usize, 64usize, false),
            (pipe_names::COOPMAT_GEMM_Q6K_64X64, 64, 64, 113, 512, 131, true),
            (pipe_names::COOPMAT_GEMM_Q6K_64, 64, 128, 64, 256, 128, false),
            (pipe_names::COOPMAT_GEMM_Q6K_64, 64, 128, 48, 512, 131, true),
            (pipe_names::COOPMAT_GEMM_Q6K, 128, 128, 128, 256, 128, false),
            (pipe_names::COOPMAT_GEMM_Q6K, 128, 128, 113, 512, 131, false),
            (pipe_names::COOPMAT_GEMM_Q6K, 128, 128, 113, 512, 131, true),
        ] {
            let a_f32: Vec<f32> = (0..m * k)
                .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.03)
                .collect();
            let b_src: Vec<f32> = (0..n * k)
                .map(|i| (((i * 17 + 5) % 37) as f32 - 18.0) * 0.025)
                .collect();
            let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.02 - 1.0).collect();

            let mut a_q = vec![0.0f32; m * k];
            for (i, &x) in a_f32.iter().enumerate() {
                a_q[i] = cpu_f16_to_f32(f32_to_f16_bits(x));
            }
            let b_q6k_bytes = quantize_row_cpu(QuantType::Q6_K, &b_src).unwrap();
            let mut b_deq = vec![0.0f32; n * k];
            dequantize_row_cpu(QuantType::Q6_K, &b_q6k_bytes, &mut b_deq).unwrap();

            let mut cpu_ref = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut sum = 0.0f64;
                    for kk in 0..k {
                        sum += f64::from(a_q[r * k + kk]) * f64::from(b_deq[c * k + kk]);
                    }
                    if with_bias {
                        sum += f64::from(bias[c]);
                    }
                    cpu_ref[r * n + c] = sum;
                }
            }

            let padded_len = ((b_q6k_bytes.len() + 3) & !3) + 4;
            let b_af32 = dev.alloc_device((m * k * 4) as u64).unwrap();
            let b_af16 = dev.alloc_device((m * k * 2).max(16) as u64).unwrap();
            let b_bq6k = dev.alloc_device((padded_len as u64).max(16)).unwrap();
            let b_bias = dev.alloc_device((n * 4) as u64).unwrap();
            let b_out = dev.alloc_device((m * n * 4) as u64).unwrap();
            dev.upload_f32(&b_af32, &a_f32).unwrap();
            dev.upload_buf_bytes(&b_bq6k, &b_q6k_bytes).unwrap();
            dev.upload_f32(&b_bias, &bias).unwrap();

            let set_cast = dev.alloc_descriptor_set(&[&b_af32, &b_af16]).unwrap();
            let set_mm = dev
                .alloc_linear_descriptor_set(
                    &b_af16,
                    &b_bq6k,
                    if with_bias { Some(&b_bias) } else { None },
                    &b_out,
                    false,
                )
                .unwrap();

            dev.begin_batch(false).unwrap();
            let n_pairs = (m * k) / 2;
            dev.dispatch(
                pipe_names::CAST_F32_TO_F16,
                set_cast,
                &push_words(&[n_pairs as u32]),
                n_pairs.div_ceil(256) as u32,
                1,
                1,
                ProfileStage::Mlp,
                false,
            )
            .unwrap();
            dev.dispatch(
                pipe,
                set_mm,
                &push_words(&[m as u32, k as u32, n as u32, u32::from(with_bias)]),
                n.div_ceil(tile_n) as u32,
                m.div_ceil(tile_m) as u32,
                1,
                ProfileStage::Mlp,
                true,
            )
            .unwrap();
            dev.submit_batch_sync().unwrap();
            let got = dev.download_f32(&b_out, m * n).unwrap();
            for i in 0..m * n {
                let err = (f64::from(got[i]) - cpu_ref[i]).abs();
                assert!(
                    err <= 3e-2,
                    "{pipe} ({m}x{k}x{n}, bias={with_bias}) idx {i}: got {} vs ref {} (err {err})",
                    got[i],
                    cpu_ref[i]
                );
            }
        }
    }

    #[test]
    fn vulkan_fast_rope_kv_append_parity() {
        if !is_available() {
            return;
        }
        let mut dev = VulkanFastDevice::new().expect("VulkanFastDevice::new");
        let h_kv = 4usize;
        let head_dim = 64usize;
        let rope_dim = 64usize;
        let max_seq = 32usize;
        let pos_offset = 7usize;
        let theta = 10_000.0f32;

        for &is_f16 in &[true, false] {
            for &interleaved in &[false, true] {
                for &seq_len in &[1usize, 19usize] {
                    let count = seq_len * h_kv * head_dim;
                    let k_in: Vec<f32> = (0..count)
                        .map(|i| (((i * 17 + 3) % 43) as f32 - 21.0) * 0.05)
                        .collect();
                    let v_in: Vec<f32> = (0..count)
                        .map(|i| (((i * 13 + 9) % 37) as f32 - 18.0) * 0.04)
                        .collect();

                    let b_k_ref = dev.alloc_device((count * 4) as u64).unwrap();
                    let b_k_fused = dev.alloc_device((count * 4) as u64).unwrap();
                    let b_v = dev.alloc_device((count * 4) as u64).unwrap();
                    let cache_u32_len = if is_f16 {
                        h_kv * max_seq * (head_dim / 2)
                    } else {
                        h_kv * max_seq * head_dim
                    };
                    let b_kc_ref = dev.alloc_device((cache_u32_len * 4) as u64).unwrap();
                    let b_vc_ref = dev.alloc_device((cache_u32_len * 4) as u64).unwrap();
                    let b_kc_fused = dev.alloc_device((cache_u32_len * 4) as u64).unwrap();
                    let b_vc_fused = dev.alloc_device((cache_u32_len * 4) as u64).unwrap();

                    let zeros = vec![0u32; cache_u32_len];
                    dev.upload_f32(&b_k_ref, &k_in).unwrap();
                    dev.upload_f32(&b_k_fused, &k_in).unwrap();
                    dev.upload_f32(&b_v, &v_in).unwrap();
                    dev.upload_u32(&b_kc_ref, &zeros).unwrap();
                    dev.upload_u32(&b_vc_ref, &zeros).unwrap();
                    dev.upload_u32(&b_kc_fused, &zeros).unwrap();
                    dev.upload_u32(&b_vc_fused, &zeros).unwrap();

                    let set_rope = dev.alloc_descriptor_set(&[&b_k_ref]).unwrap();
                    let set_kv_ref =
                        dev.alloc_descriptor_set(&[&b_k_ref, &b_v, &b_kc_ref, &b_vc_ref]).unwrap();
                    let set_fused = dev
                        .alloc_descriptor_set(&[&b_k_fused, &b_v, &b_kc_fused, &b_vc_fused])
                        .unwrap();

                    let il_flag = u32::from(interleaved);
                    let rope_gx = (seq_len * h_kv * (rope_dim / 2)).div_ceil(256) as u32;
                    let kv_gx = rope_kv_append_dispatch_x(is_f16, seq_len, h_kv, head_dim);
                    let kv_pipe = if is_f16 {
                        pipe_names::KV_APPEND_F16
                    } else {
                        pipe_names::KV_APPEND_F32
                    };
                    let fused_pipe = if is_f16 {
                        pipe_names::ROPE_KV_APPEND_F16
                    } else {
                        pipe_names::ROPE_KV_APPEND_F32
                    };

                    dev.begin_batch(false).unwrap();
                    dev.dispatch(
                        pipe_names::ROPE,
                        set_rope,
                        &push_words(&[
                            seq_len as u32,
                            h_kv as u32,
                            head_dim as u32,
                            rope_dim as u32,
                            pos_offset as u32,
                            theta.to_bits(),
                            il_flag,
                        ]),
                        rope_gx,
                        1,
                        1,
                        ProfileStage::RopeKv,
                        false,
                    )
                    .unwrap();
                    dev.dispatch(
                        kv_pipe,
                        set_kv_ref,
                        &push_words(&[
                            seq_len as u32,
                            h_kv as u32,
                            head_dim as u32,
                            max_seq as u32,
                            pos_offset as u32,
                        ]),
                        kv_gx,
                        1,
                        1,
                        ProfileStage::RopeKv,
                        true,
                    )
                    .unwrap();
                    dev.dispatch(
                        fused_pipe,
                        set_fused,
                        &push_words(&[
                            seq_len as u32,
                            h_kv as u32,
                            head_dim as u32,
                            rope_dim as u32,
                            max_seq as u32,
                            pos_offset as u32,
                            theta.to_bits(),
                            il_flag,
                        ]),
                        kv_gx,
                        1,
                        1,
                        ProfileStage::RopeKv,
                        false,
                    )
                    .unwrap();
                    dev.submit_batch_sync().unwrap();

                    let tol = if is_f16 { 1e-3f32 } else { 1e-5f32 };
                    if is_f16 {
                        let k_ref = dev.download_u32(&b_kc_ref, cache_u32_len).unwrap();
                        let k_fus = dev.download_u32(&b_kc_fused, cache_u32_len).unwrap();
                        let v_ref = dev.download_u32(&b_vc_ref, cache_u32_len).unwrap();
                        let v_fus = dev.download_u32(&b_vc_fused, cache_u32_len).unwrap();
                        for i in 0..cache_u32_len {
                            for sh in [0u32, 16u32] {
                                let kr = cpu_f16_to_f32(((k_ref[i] >> sh) & 0xFFFF) as u16);
                                let kf = cpu_f16_to_f32(((k_fus[i] >> sh) & 0xFFFF) as u16);
                                assert!(
                                    (kr - kf).abs() <= tol,
                                    "rope_kv_append_f16 K (il={interleaved}, s={seq_len}) u32[{i}] sh={sh}: {kf} vs {kr}"
                                );
                                let vr = cpu_f16_to_f32(((v_ref[i] >> sh) & 0xFFFF) as u16);
                                let vf = cpu_f16_to_f32(((v_fus[i] >> sh) & 0xFFFF) as u16);
                                assert!(
                                    (vr - vf).abs() <= tol,
                                    "rope_kv_append_f16 V (il={interleaved}, s={seq_len}) u32[{i}] sh={sh}: {vf} vs {vr}"
                                );
                            }
                        }
                    } else {
                        let k_ref = dev.download_f32(&b_kc_ref, cache_u32_len).unwrap();
                        let k_fus = dev.download_f32(&b_kc_fused, cache_u32_len).unwrap();
                        let v_ref = dev.download_f32(&b_vc_ref, cache_u32_len).unwrap();
                        let v_fus = dev.download_f32(&b_vc_fused, cache_u32_len).unwrap();
                        for i in 0..cache_u32_len {
                            assert!(
                                (k_ref[i] - k_fus[i]).abs() <= tol,
                                "rope_kv_append_f32 K (il={interleaved}, s={seq_len}) idx {i}: {} vs {}",
                                k_fus[i],
                                k_ref[i]
                            );
                            assert!(
                                (v_ref[i] - v_fus[i]).abs() <= tol,
                                "rope_kv_append_f32 V (il={interleaved}, s={seq_len}) idx {i}: {} vs {}",
                                v_fus[i],
                                v_ref[i]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn vulkan_fast_flash_prefill_long_parity() {
        if !is_available() {
            return;
        }
        let mut dev = VulkanFastDevice::new().expect("VulkanFastDevice::new");

        let seq_len = 257usize;
        let pos_offset = 17usize;
        let total_kv = pos_offset + seq_len;
        let max_seq = 288usize;
        let h_q = 4usize;
        let h_kv = 2usize;
        let head_dim = 64usize;
        let sliding_window = 64usize;
        let softcap = 30.0f32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q: Vec<f32> = (0..seq_len * h_q * head_dim)
            .map(|i| (((i * 11 + 3) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let k_all: Vec<f32> = (0..total_kv * h_kv * head_dim)
            .map(|i| (((i * 7 + 5) % 29) as f32 - 14.0) * 0.04)
            .collect();
        let v_all: Vec<f32> = (0..total_kv * h_kv * head_dim)
            .map(|i| (((i * 13 + 1) % 23) as f32 - 11.0) * 0.05)
            .collect();

        let compute_ref = |round_f16: bool| -> Vec<f32> {
            let mut out = vec![0.0f32; seq_len * h_q * head_dim];
            let gqa = h_q / h_kv;
            for s in 0..seq_len {
                let kv_end = pos_offset + s + 1;
                let kv_start = kv_end.saturating_sub(sliding_window);
                for qh in 0..h_q {
                    let kvh = qh / gqa;
                    let q_off = (s * h_q + qh) * head_dim;
                    let mut scores = Vec::with_capacity(kv_end - kv_start);
                    let mut max_s = f64::NEG_INFINITY;
                    for t in kv_start..kv_end {
                        let mut dot = 0.0f64;
                        let kv_off = (t * h_kv + kvh) * head_dim;
                        for d_i in 0..head_dim {
                            let raw_k = k_all[kv_off + d_i];
                            let kf = if round_f16 {
                                cpu_f16_to_f32(f32_to_f16_bits(raw_k))
                            } else {
                                raw_k
                            };
                            dot += f64::from(q[q_off + d_i]) * f64::from(kf);
                        }
                        let mut sc = dot * f64::from(scale);
                        if softcap > 0.0 {
                            sc = f64::from(softcap) * (sc / f64::from(softcap)).tanh();
                        }
                        if sc > max_s {
                            max_s = sc;
                        }
                        scores.push(sc);
                    }
                    let mut sum_e = 0.0f64;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    for d_i in 0..head_dim {
                        let mut acc = 0.0f64;
                        for (idx, t) in (kv_start..kv_end).enumerate() {
                            let raw_v = v_all[(t * h_kv + kvh) * head_dim + d_i];
                            let vf = if round_f16 {
                                cpu_f16_to_f32(f32_to_f16_bits(raw_v))
                            } else {
                                raw_v
                            };
                            acc += (scores[idx] / sum_e) * f64::from(vf);
                        }
                        out[q_off + d_i] = acc as f32;
                    }
                }
            }
            out
        };
        let ref_f16 = compute_ref(true);
        let ref_f32 = compute_ref(false);

        let b_q = dev.alloc_device((q.len() * 4) as u64).unwrap();
        let b_kin = dev.alloc_device((k_all.len() * 4) as u64).unwrap();
        let b_vin = dev.alloc_device((v_all.len() * 4) as u64).unwrap();
        let kv_u32 = h_kv * max_seq * (head_dim / 2);
        let kv_f32 = h_kv * max_seq * head_dim;
        let b_kc16 = dev.alloc_device((kv_u32 * 4) as u64).unwrap();
        let b_vc16 = dev.alloc_device((kv_u32 * 4) as u64).unwrap();
        let b_kc32 = dev.alloc_device((kv_f32 * 4) as u64).unwrap();
        let b_vc32 = dev.alloc_device((kv_f32 * 4) as u64).unwrap();
        let b_out = dev.alloc_device((q.len() * 4) as u64).unwrap();
        dev.upload_f32(&b_q, &q).unwrap();
        dev.upload_f32(&b_kin, &k_all).unwrap();
        dev.upload_f32(&b_vin, &v_all).unwrap();

        let s_kv16 = dev.alloc_descriptor_set(&[&b_kin, &b_vin, &b_kc16, &b_vc16]).unwrap();
        let s_kv32 = dev.alloc_descriptor_set(&[&b_kin, &b_vin, &b_kc32, &b_vc32]).unwrap();
        let s_attn16 = dev.alloc_descriptor_set(&[&b_q, &b_kc16, &b_vc16, &b_out]).unwrap();
        let s_attn32 = dev.alloc_descriptor_set(&[&b_q, &b_kc32, &b_vc32, &b_out]).unwrap();

        dev.begin_batch(false).unwrap();
        dev.dispatch(
            pipe_names::KV_APPEND_F16,
            s_kv16,
            &push_words(&[total_kv as u32, h_kv as u32, head_dim as u32, max_seq as u32, 0]),
            rope_kv_append_dispatch_x(true, total_kv, h_kv, head_dim),
            1,
            1,
            ProfileStage::RopeKv,
            false,
        )
        .unwrap();
        dev.dispatch(
            pipe_names::KV_APPEND_F32,
            s_kv32,
            &push_words(&[total_kv as u32, h_kv as u32, head_dim as u32, max_seq as u32, 0]),
            rope_kv_append_dispatch_x(false, total_kv, h_kv, head_dim),
            1,
            1,
            ProfileStage::RopeKv,
            false,
        )
        .unwrap();
        dev.submit_batch_sync().unwrap();

        let attn_pc = push_words(&[
            seq_len as u32,
            h_q as u32,
            h_kv as u32,
            head_dim as u32,
            max_seq as u32,
            pos_offset as u32,
            sliding_window as u32,
            scale.to_bits(),
            softcap.to_bits(),
        ]);
        for (pipe, set, cpu_ref, tol) in [
            (pipe_names::ATTN_F16, s_attn16, &ref_f16, 2e-3f32),
            (pipe_names::ATTN_F16_128, s_attn16, &ref_f16, 2e-3f32),
            (pipe_names::ATTN_F32, s_attn32, &ref_f32, 1e-4f32),
            (pipe_names::ATTN_F32_128, s_attn32, &ref_f32, 1e-4f32),
        ] {
            dev.begin_batch(false).unwrap();
            dev.dispatch(
                pipe,
                set,
                &attn_pc,
                h_q as u32,
                seq_len as u32,
                1,
                ProfileStage::Attention,
                false,
            )
            .unwrap();
            dev.submit_batch_sync().unwrap();
            let got = dev.download_f32(&b_out, q.len()).unwrap();
            for i in 0..q.len() {
                let err = (got[i] - cpu_ref[i]).abs();
                assert!(
                    err <= tol,
                    "{pipe} (S={seq_len}, pos={pos_offset}) idx {i}: got {} vs ref {} (err {err}, tol {tol})",
                    got[i],
                    cpu_ref[i]
                );
            }
        }
    }

    #[test]
    fn reusable_decode_state_ops_parity() {
        if !is_available() {
            return;
        }
        let mut dev = VulkanFastDevice::new().expect("VulkanFastDevice::new");
        let h_q = 4usize;
        let h_kv = 2usize;
        let head_dim = 64usize;
        let max_seq = 16usize;
        let theta = 10_000.0f32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let q_init: Vec<f32> = (0..h_q * head_dim)
            .map(|i| (((i * 19 + 5) % 37) as f32 - 18.0) * 0.04)
            .collect();
        let k_init: Vec<f32> = (0..h_kv * head_dim)
            .map(|i| (((i * 13 + 7) % 29) as f32 - 14.0) * 0.05)
            .collect();
        let v_init: Vec<f32> = (0..h_kv * head_dim)
            .map(|i| (((i * 11 + 3) % 31) as f32 - 15.0) * 0.04)
            .collect();

        for &is_f16 in &[true, false] {
            for &interleaved in &[false, true] {
                let decode_state = dev.alloc_host_mapped(16).unwrap();
                let b_q_dyn = dev.alloc_device((q_init.len() * 4) as u64).unwrap();
                let b_q_ref = dev.alloc_device((q_init.len() * 4) as u64).unwrap();
                let b_k_in = dev.alloc_device((k_init.len() * 4) as u64).unwrap();
                let b_k_ref = dev.alloc_device((k_init.len() * 4) as u64).unwrap();
                let b_v_in = dev.alloc_device((v_init.len() * 4) as u64).unwrap();

                let kv_words = if is_f16 {
                    h_kv * max_seq * (head_dim / 2)
                } else {
                    h_kv * max_seq * head_dim
                };
                let b_kc_dyn = dev.alloc_device((kv_words * 4) as u64).unwrap();
                let b_vc_dyn = dev.alloc_device((kv_words * 4) as u64).unwrap();
                let b_kc_ref = dev.alloc_device((kv_words * 4) as u64).unwrap();
                let b_vc_ref = dev.alloc_device((kv_words * 4) as u64).unwrap();
                let b_out_dyn = dev.alloc_device((q_init.len() * 4) as u64).unwrap();
                let b_out_ref = dev.alloc_device((q_init.len() * 4) as u64).unwrap();

                let zeros = vec![0u32; kv_words];
                dev.upload_u32(&b_kc_dyn, &zeros).unwrap();
                dev.upload_u32(&b_vc_dyn, &zeros).unwrap();
                dev.upload_u32(&b_kc_ref, &zeros).unwrap();
                dev.upload_u32(&b_vc_ref, &zeros).unwrap();

                let s_rope_dyn = dev.alloc_descriptor_set(&[&b_q_dyn, &decode_state]).unwrap();
                let s_rkva_dyn = dev
                    .alloc_descriptor_set(&[&b_k_in, &b_v_in, &b_kc_dyn, &b_vc_dyn, &decode_state])
                    .unwrap();
                let s_attn_dyn = dev
                    .alloc_descriptor_set(&[&b_q_dyn, &b_kc_dyn, &b_vc_dyn, &b_out_dyn, &decode_state])
                    .unwrap();

                let s_rope_ref = dev.alloc_descriptor_set(&[&b_q_ref]).unwrap();
                let s_rkva_ref = dev
                    .alloc_descriptor_set(&[&b_k_ref, &b_v_in, &b_kc_ref, &b_vc_ref])
                    .unwrap();
                let s_attn_ref = dev
                    .alloc_descriptor_set(&[&b_q_ref, &b_kc_ref, &b_vc_ref, &b_out_ref])
                    .unwrap();

                let il = u32::from(interleaved);
                let rq_gx = (h_q * (head_dim / 2)).div_ceil(256) as u32;
                let kv_gx = rope_kv_append_dispatch_x(is_f16, 1, h_kv, head_dim);
                let rkva_dyn_pipe = if is_f16 {
                    pipe_names::ROPE_KV_APPEND_F16_DYN
                } else {
                    pipe_names::ROPE_KV_APPEND_F32_DYN
                };
                let rkva_ref_pipe = if is_f16 {
                    pipe_names::ROPE_KV_APPEND_F16
                } else {
                    pipe_names::ROPE_KV_APPEND_F32
                };
                let attn_dyn_pipe = if is_f16 {
                    pipe_names::DECODE_ATTN_F16_128_DYN
                } else {
                    pipe_names::DECODE_ATTN_F32_128_DYN
                };
                let attn_ref_pipe = if is_f16 {
                    pipe_names::DECODE_ATTN_F16_128
                } else {
                    pipe_names::DECODE_ATTN_F32_128
                };

                // Record ONE reusable command buffer and replay it 5 times with only decode_state changing!
                dev.begin_record_reusable(false).unwrap();
                dev.dispatch(
                    pipe_names::ROPE_DYN,
                    s_rope_dyn,
                    &push_words(&[1, h_q as u32, head_dim as u32, head_dim as u32, 0, theta.to_bits(), il]),
                    rq_gx,
                    1,
                    1,
                    ProfileStage::RopeKv,
                    false,
                )
                .unwrap();
                dev.dispatch(
                    rkva_dyn_pipe,
                    s_rkva_dyn,
                    &push_words(&[
                        1,
                        h_kv as u32,
                        head_dim as u32,
                        head_dim as u32,
                        max_seq as u32,
                        0,
                        theta.to_bits(),
                        il,
                    ]),
                    kv_gx,
                    1,
                    1,
                    ProfileStage::RopeKv,
                    false,
                )
                .unwrap();
                dev.dispatch(
                    attn_dyn_pipe,
                    s_attn_dyn,
                    &push_words(&[
                        1,
                        h_q as u32,
                        h_kv as u32,
                        head_dim as u32,
                        max_seq as u32,
                        0,
                        0,
                        scale.to_bits(),
                        0.0f32.to_bits(),
                    ]),
                    h_q as u32,
                    1,
                    1,
                    ProfileStage::Attention,
                    true,
                )
                .unwrap();
                let cached = dev.end_record_reusable(None).unwrap();

                for pos in 0..5u32 {
                    let shift = pos as f32 * 0.03;
                    let q_step: Vec<f32> = q_init.iter().map(|&v| v + shift).collect();
                    let k_step: Vec<f32> = k_init.iter().map(|&v| v - shift * 0.5).collect();
                    let v_step: Vec<f32> = v_init.iter().map(|&v| v + shift * 0.25).collect();
                    dev.upload_f32(&b_q_dyn, &q_step).unwrap();
                    dev.upload_f32(&b_q_ref, &q_step).unwrap();
                    dev.upload_f32(&b_k_in, &k_step).unwrap();
                    dev.upload_f32(&b_k_ref, &k_step).unwrap();
                    dev.upload_f32(&b_v_in, &v_step).unwrap();

                    decode_state.write_decode_state(0, pos).unwrap();
                    dev.submit_reusable_sync(&cached).unwrap();

                    dev.begin_batch(false).unwrap();
                    dev.dispatch(
                        pipe_names::ROPE,
                        s_rope_ref,
                        &push_words(&[1, h_q as u32, head_dim as u32, head_dim as u32, pos, theta.to_bits(), il]),
                        rq_gx,
                        1,
                        1,
                        ProfileStage::RopeKv,
                        false,
                    )
                    .unwrap();
                    dev.dispatch(
                        rkva_ref_pipe,
                        s_rkva_ref,
                        &push_words(&[
                            1,
                            h_kv as u32,
                            head_dim as u32,
                            head_dim as u32,
                            max_seq as u32,
                            pos,
                            theta.to_bits(),
                            il,
                        ]),
                        kv_gx,
                        1,
                        1,
                        ProfileStage::RopeKv,
                        false,
                    )
                    .unwrap();
                    dev.dispatch(
                        attn_ref_pipe,
                        s_attn_ref,
                        &push_words(&[
                            1,
                            h_q as u32,
                            h_kv as u32,
                            head_dim as u32,
                            max_seq as u32,
                            pos,
                            0,
                            scale.to_bits(),
                            0.0f32.to_bits(),
                        ]),
                        h_q as u32,
                        1,
                        1,
                        ProfileStage::Attention,
                        true,
                    )
                    .unwrap();
                    dev.submit_batch_sync().unwrap();

                    let got = dev.download_f32(&b_out_dyn, q_init.len()).unwrap();
                    let want = dev.download_f32(&b_out_ref, q_init.len()).unwrap();
                    for i in 0..got.len() {
                        assert_eq!(
                            got[i].to_bits(),
                            want[i].to_bits(),
                            "reusable_decode_state (f16={is_f16}, il={interleaved}, pos={pos}) idx {i}: {} vs {}",
                            got[i],
                            want[i]
                        );
                    }
                }
            }
        }
    }
}
