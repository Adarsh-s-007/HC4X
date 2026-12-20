//! Custom WGSL & raw SPIR-V compute shader validation, compilation, pipeline caching,
//! and zero-copy dispatch on Vulkan collective ranks.

use std::collections::HashMap;
use std::ffi::CString;
use std::hash::{Hash, Hasher};

use ash::vk;

use crate::collective::backend::SpirvParamMode;
use crate::collective::vulkan::device::{BufMem, GpuNode, alloc_staging, destroy_buf, one_shot_submit};
use crate::engine::error::{Hc4jError, Hc4jResult};

/// Maximum number of `CollectiveBuffer` storage bindings per custom BYOK dispatch.
pub(crate) const MAX_CUSTOM_BUFFERS: usize = 8;
/// Maximum parameter byte length for `UniformBinding` mode.
pub(crate) const MAX_UNIFORM_PARAMS_BYTES: usize = 256;
/// Maximum parameter byte length for `PushConstants` mode.
pub(crate) const MAX_PUSH_PARAMS_BYTES: usize = 128;

fn hash_u64<T: Hash + ?Sized>(val: &T) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    val.hash(&mut h);
    h.finish()
}

/// Validates basic structural integrity of a user-supplied SPIR-V word stream before
/// passing it to `vkCreateShaderModule`, rejecting malformed or truncated binaries safely.
pub(crate) fn validate_spirv_words(words: &[u32]) -> Hc4jResult<()> {
    if words.len() < 5 {
        return Err(Hc4jError::InvalidParam(
            "custom SPIR-V must contain at least the 5-word header",
        ));
    }
    if words[0] != 0x0723_0203 {
        return Err(Hc4jError::InvalidParam(
            "custom SPIR-V magic number mismatch (expected 0x07230203)",
        ));
    }
    let mut pc = 5usize;
    while pc < words.len() {
        let wc = (words[pc] >> 16) as usize;
        if wc == 0 || pc + wc > words.len() {
            return Err(Hc4jError::InvalidParam(
                "custom SPIR-V instruction word count is zero or extends past EOF",
            ));
        }
        pc += wc;
    }
    Ok(())
}

/// Parses, validates, and compiles a custom WGSL compute shader to SPIR-V words via `naga`.
pub(crate) fn compile_custom_wgsl_to_spv(
    wgsl_source: &str,
    entry_point: &str,
    allow_subgroups: bool,
) -> Hc4jResult<Vec<u32>> {
    if wgsl_source.trim().is_empty() {
        return Err(Hc4jError::InvalidParam("custom WGSL source must not be empty"));
    }
    if entry_point.trim().is_empty() {
        return Err(Hc4jError::InvalidParam("custom WGSL entry point must not be empty"));
    }
    let wants_subgroups = wgsl_source.contains("enable subgroups");
    if wants_subgroups && !allow_subgroups {
        return Err(Hc4jError::Unsupported(
            "custom WGSL uses subgroups but this device lacks compute subgroup arithmetic",
        ));
    }

    let module = naga::front::wgsl::parse_str(wgsl_source).map_err(|e| {
        eprintln!("[HC4J] custom WGSL parse error: {e}");
        Hc4jError::InvalidParam("custom WGSL parse error")
    })?;
    let caps = if wants_subgroups {
        naga::valid::Capabilities::SUBGROUP
    } else {
        naga::valid::Capabilities::empty()
    };
    let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
    let info = validator.validate(&module).map_err(|e| {
        eprintln!("[HC4J] custom WGSL validation error: {e}");
        Hc4jError::InvalidParam("custom WGSL validation error")
    })?;

    let spv_opts = naga::back::spv::Options {
        lang_version: if wants_subgroups { (1, 5) } else { (1, 3) },
        ..Default::default()
    };
    let pipe_opts = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: entry_point.to_string(),
    };
    let words = naga::back::spv::write_vec(&module, &info, &spv_opts, Some(&pipe_opts)).map_err(
        |e| {
            eprintln!("[HC4J] custom WGSL SPIR-V emit error: {e}");
            Hc4jError::InvalidParam("custom WGSL SPIR-V emit error")
        },
    )?;
    validate_spirv_words(&words)?;
    Ok(words)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct CustomPipelineKey {
    shader_hash: u64,
    entry_hash: u64,
    buf_count: usize,
    has_params: bool,
    param_mode: SpirvParamMode,
    push_bytes: u32,
}

struct CachedCustomPipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    desc_set_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    shader_module: vk::ShaderModule,
    uniform_buf: Option<BufMem>,
}

/// Per-rank cache of compiled custom WGSL/SPIR-V compute pipelines and descriptor resources.
pub(crate) struct CustomPipelineCache {
    entries: HashMap<CustomPipelineKey, CachedCustomPipeline>,
}

impl CustomPipelineCache {
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    pub fn destroy(&mut self, node: &GpuNode) {
        for (_, item) in self.entries.drain() {
            if let Some(ub) = item.uniform_buf {
                destroy_buf(node, &ub);
            }
            unsafe {
                node.device.destroy_pipeline(item.pipeline, None);
                node.device.destroy_pipeline_layout(item.layout, None);
                node.device.destroy_descriptor_pool(item.desc_pool, None);
                node.device
                    .destroy_descriptor_set_layout(item.desc_set_layout, None);
                node.device.destroy_shader_module(item.shader_module, None);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_spirv(
        &mut self,
        node: &GpuNode,
        spirv_words: &[u32],
        entry_point: &str,
        raw_buffers: &[vk::Buffer],
        params: &[u8],
        param_mode: SpirvParamMode,
        grid: [u32; 3],
    ) -> Hc4jResult<()> {
        if raw_buffers.is_empty() || raw_buffers.len() > MAX_CUSTOM_BUFFERS {
            return Err(Hc4jError::InvalidParam(
                "custom dispatch requires 1..=8 buffers",
            ));
        }
        if entry_point.is_empty() {
            return Err(Hc4jError::InvalidParam(
                "custom dispatch entry point must not be empty",
            ));
        }
        if grid[0] == 0 || grid[1] == 0 || grid[2] == 0 {
            return Err(Hc4jError::InvalidParam(
                "custom dispatch grid dimensions must all be >= 1",
            ));
        }
        let max_wg = node.props.limits.max_compute_work_group_count;
        if grid[0] > max_wg[0] || grid[1] > max_wg[1] || grid[2] > max_wg[2] {
            return Err(Hc4jError::InvalidParam(
                "custom dispatch grid exceeds device maxComputeWorkGroupCount",
            ));
        }
        match param_mode {
            SpirvParamMode::UniformBinding => {
                if params.len() > MAX_UNIFORM_PARAMS_BYTES {
                    return Err(Hc4jError::InvalidParam(
                        "custom uniform params exceed 256 bytes",
                    ));
                }
            }
            SpirvParamMode::PushConstants => {
                if params.len() > MAX_PUSH_PARAMS_BYTES {
                    return Err(Hc4jError::InvalidParam(
                        "custom push-constant params exceed 128 bytes",
                    ));
                }
                let max_push = node.props.limits.max_push_constants_size as usize;
                if params.len() > max_push {
                    return Err(Hc4jError::Unsupported(
                        "custom push-constant params exceed device maxPushConstantsSize",
                    ));
                }
            }
        }

        validate_spirv_words(spirv_words)?;

        let has_params = !params.is_empty();
        let push_bytes = if param_mode == SpirvParamMode::PushConstants && has_params {
            params.len().next_multiple_of(4) as u32
        } else {
            0
        };
        let key = CustomPipelineKey {
            shader_hash: hash_u64(spirv_words),
            entry_hash: hash_u64(entry_point),
            buf_count: raw_buffers.len(),
            has_params,
            param_mode,
            push_bytes,
        };

        let item = match self.entries.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let built = build_custom_pipeline(
                    node,
                    spirv_words,
                    entry_point,
                    raw_buffers.len(),
                    has_params,
                    param_mode,
                    push_bytes,
                )?;
                e.insert(built)
            }
        };

        // Upload uniform bytes (padded to 16B) when UniformBinding mode is active.
        if param_mode == SpirvParamMode::UniformBinding
            && let Some(ub) = item.uniform_buf
        {
            let padded_len = params.len().next_multiple_of(16).max(16);
            unsafe {
                let ptr = node
                    .device
                    .map_memory(ub.memory, 0, ub.size, vk::MemoryMapFlags::empty())
                    .map_err(|e| Hc4jError::Device(format!("map custom uniform failed: {e}")))?
                    as *mut u8;
                std::ptr::write_bytes(ptr, 0, padded_len);
                std::ptr::copy_nonoverlapping(params.as_ptr(), ptr, params.len());
                node.device.unmap_memory(ub.memory);
            }
        }

        // Update descriptor bindings for this invocation's exact VkBuffer handles.
        let mut buf_infos: Vec<vk::DescriptorBufferInfo> = raw_buffers
            .iter()
            .map(|&b| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)
            })
            .collect();
        let uniform_info = if param_mode == SpirvParamMode::UniformBinding {
            item.uniform_buf.map(|ub| {
                vk::DescriptorBufferInfo::default()
                    .buffer(ub.buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)
            })
        } else {
            None
        };
        if let Some(ui) = uniform_info {
            buf_infos.push(ui);
        }

        let mut writes = Vec::with_capacity(buf_infos.len());
        for (i, bi) in buf_infos.iter().enumerate() {
            let desc_type = if i < raw_buffers.len() {
                vk::DescriptorType::STORAGE_BUFFER
            } else {
                vk::DescriptorType::UNIFORM_BUFFER
            };
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(item.desc_set)
                    .dst_binding(i as u32)
                    .descriptor_type(desc_type)
                    .buffer_info(std::slice::from_ref(bi)),
            );
        }
        unsafe {
            node.device.update_descriptor_sets(&writes, &[]);
        }

        let mut push_padded = [0u8; MAX_PUSH_PARAMS_BYTES];
        let use_push = param_mode == SpirvParamMode::PushConstants && has_params;
        if use_push {
            push_padded[..params.len()].copy_from_slice(params);
        }

        one_shot_submit(node, |cb| unsafe {
            node.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, item.pipeline);
            node.device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                item.layout,
                0,
                std::slice::from_ref(&item.desc_set),
                &[],
            );
            if use_push {
                node.device.cmd_push_constants(
                    cb,
                    item.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push_padded[..push_bytes as usize],
                );
            }
            node.device.cmd_dispatch(cb, grid[0], grid[1], grid[2]);
        })
    }
}

fn build_custom_pipeline(
    node: &GpuNode,
    spirv_words: &[u32],
    entry_point: &str,
    buf_count: usize,
    has_params: bool,
    param_mode: SpirvParamMode,
    push_bytes: u32,
) -> Hc4jResult<CachedCustomPipeline> {
    let entry_c = CString::new(entry_point)
        .map_err(|_| Hc4jError::InvalidParam("entry point contains NUL byte"))?;

    let module_ci = vk::ShaderModuleCreateInfo::default().code(spirv_words);
    let shader_module = unsafe { node.device.create_shader_module(&module_ci, None) }
        .map_err(|e| Hc4jError::Device(format!("custom create_shader_module failed: {e}")))?;

    let mut bindings = Vec::with_capacity(buf_count + 1);
    for i in 0..buf_count {
        bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        );
    }
    let has_uniform = has_params && param_mode == SpirvParamMode::UniformBinding;
    if has_uniform {
        bindings.push(
            vk::DescriptorSetLayoutBinding::default()
                .binding(buf_count as u32)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        );
    }

    let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    let desc_set_layout = match unsafe { node.device.create_descriptor_set_layout(&dsl_ci, None) } {
        Ok(d) => d,
        Err(e) => {
            unsafe { node.device.destroy_shader_module(shader_module, None) };
            return Err(Hc4jError::Device(format!(
                "custom create_descriptor_set_layout failed: {e}"
            )));
        }
    };

    let push_ranges = if param_mode == SpirvParamMode::PushConstants && push_bytes > 0 {
        vec![
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(push_bytes),
        ]
    } else {
        Vec::new()
    };

    let mut layout_ci =
        vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&desc_set_layout));
    if !push_ranges.is_empty() {
        layout_ci = layout_ci.push_constant_ranges(&push_ranges);
    }
    let layout = match unsafe { node.device.create_pipeline_layout(&layout_ci, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe {
                node.device.destroy_descriptor_set_layout(desc_set_layout, None);
                node.device.destroy_shader_module(shader_module, None);
            }
            return Err(Hc4jError::Device(format!(
                "custom create_pipeline_layout failed: {e}"
            )));
        }
    };

    let mut pool_sizes = vec![
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(buf_count as u32),
    ];
    if has_uniform {
        pool_sizes.push(
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1),
        );
    }
    let pool_ci = vk::DescriptorPoolCreateInfo::default()
        .max_sets(1)
        .pool_sizes(&pool_sizes);
    let desc_pool = match unsafe { node.device.create_descriptor_pool(&pool_ci, None) } {
        Ok(p) => p,
        Err(e) => {
            unsafe {
                node.device.destroy_pipeline_layout(layout, None);
                node.device.destroy_descriptor_set_layout(desc_set_layout, None);
                node.device.destroy_shader_module(shader_module, None);
            }
            return Err(Hc4jError::Device(format!(
                "custom create_descriptor_pool failed: {e}"
            )));
        }
    };

    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(desc_pool)
        .set_layouts(std::slice::from_ref(&desc_set_layout));
    let desc_set = match unsafe { node.device.allocate_descriptor_sets(&alloc_info) } {
        Ok(mut sets) => sets.remove(0),
        Err(e) => {
            unsafe {
                node.device.destroy_descriptor_pool(desc_pool, None);
                node.device.destroy_pipeline_layout(layout, None);
                node.device.destroy_descriptor_set_layout(desc_set_layout, None);
                node.device.destroy_shader_module(shader_module, None);
            }
            return Err(Hc4jError::Device(format!(
                "custom allocate_descriptor_sets failed: {e}"
            )));
        }
    };

    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader_module)
        .name(&entry_c);
    let pipe_ci = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let pipeline = match unsafe {
        node.device
            .create_compute_pipelines(vk::PipelineCache::null(), &[pipe_ci], None)
    } {
        Ok(mut ps) => ps.remove(0),
        Err((_, e)) => {
            unsafe {
                node.device.destroy_descriptor_pool(desc_pool, None);
                node.device.destroy_pipeline_layout(layout, None);
                node.device.destroy_descriptor_set_layout(desc_set_layout, None);
                node.device.destroy_shader_module(shader_module, None);
            }
            return Err(Hc4jError::Device(format!(
                "custom create_compute_pipelines failed: {e}"
            )));
        }
    };

    let uniform_buf = if has_uniform {
        match alloc_staging(
            node,
            MAX_UNIFORM_PARAMS_BYTES as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        ) {
            Ok(ub) => Some(ub),
            Err(e) => {
                unsafe {
                    node.device.destroy_pipeline(pipeline, None);
                    node.device.destroy_descriptor_pool(desc_pool, None);
                    node.device.destroy_pipeline_layout(layout, None);
                    node.device.destroy_descriptor_set_layout(desc_set_layout, None);
                    node.device.destroy_shader_module(shader_module, None);
                }
                return Err(e);
            }
        }
    } else {
        None
    };

    Ok(CachedCustomPipeline {
        pipeline,
        layout,
        desc_set_layout,
        desc_pool,
        desc_set,
        shader_module,
        uniform_buf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_spirv_rejects_malformed_streams() {
        assert!(validate_spirv_words(&[]).is_err());
        assert!(validate_spirv_words(&[0x0723_0203, 0, 0, 0]).is_err());
        assert!(validate_spirv_words(&[0xDEADBEEF, 0, 0, 0, 0]).is_err());
        // Zero word count instruction
        assert!(validate_spirv_words(&[0x0723_0203, 0x0001_0300, 0, 1, 0, 0]).is_err());
        // Truncated instruction claiming word count 4 when only 2 words remain
        assert!(validate_spirv_words(&[0x0723_0203, 0x0001_0300, 0, 1, 0, 4 << 16, 0]).is_err());
        // Valid 5-word header + 1-word OpNop
        assert!(validate_spirv_words(&[0x0723_0203, 0x0001_0300, 0, 1, 0, 1 << 16]).is_ok());
    }
}
