//! Vulkan 1.3 / 1.2 device probing, context management, and timestamp query pool
//! for `vulkan_fast`.

use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ash::vk;

use crate::{Hc4jError, Hc4jResult};

/// Keeps `vulkan-1.dll` / `libvulkan.so.1` loaded cleanly for the process lifetime.
static FAST_VULKAN_ENTRY: OnceLock<Result<ash::Entry, String>> = OnceLock::new();

pub(crate) fn shared_entry() -> Hc4jResult<&'static ash::Entry> {
    let res = FAST_VULKAN_ENTRY.get_or_init(|| {
        // SAFETY: Loads the system Vulkan loader once via `libloading` inside `ash`.
        unsafe { ash::Entry::load() }.map_err(|e| format!("failed to load Vulkan loader: {e}"))
    });
    match res {
        Ok(entry) => Ok(entry),
        Err(msg) => Err(Hc4jError::Device(msg.clone())),
    }
}

/// Maximum hardware TIMESTAMP queries per command buffer (`4096` = 2048 intervals,
/// covering 100+ layer models without silent truncation).
pub const FAST_QUERY_POOL_SIZE: u32 = 4096;

/// Hardware capabilities probed for a `vulkan_fast` physical device.
#[derive(Clone, Debug)]
pub struct VulkanFastCaps {
    pub adapter_index: usize,
    pub device_name: String,
    pub driver_info: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version_major: u32,
    pub api_version_minor: u32,
    pub api_version_patch: u32,
    pub device_type: String,
    pub vram_total_bytes: u64,
    pub max_push_constants_size: u32,
    pub max_storage_buffer_range: u32,
    pub max_compute_shared_memory_size: u32,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub supports_subgroup_arithmetic: bool,
    pub supports_subgroup_shuffle: bool,
    pub supports_f16: bool,
    pub supports_int8: bool,
    pub supports_dp4a: bool,
    pub supports_coopmat: bool,
    pub coopmat_16x16x16_f16_f32: bool,
    pub coopmat_k_sizes: Vec<u32>,
    pub timestamp_period_ns: f32,
    pub supports_timestamps: bool,
    pub spirv_1_6_supported: bool,
}

impl VulkanFastCaps {
    /// Human-readable one-line capability summary for `hc4x info`.
    pub fn summary_line(&self) -> String {
        let coop = if self.coopmat_16x16x16_f16_f32 {
            "true(16x16x16)".to_owned()
        } else if self.supports_coopmat {
            if self.coopmat_k_sizes.is_empty() {
                "true".to_owned()
            } else {
                let ks: Vec<String> = self.coopmat_k_sizes.iter().map(ToString::to_string).collect();
                format!("true(K={})", ks.join(","))
            }
        } else {
            "false".to_owned()
        };
        format!(
            "Vulkan {}.{}.{} [{}], dp4a={}, f16={}, int8={}, subgroups={}-{} (arith={}, shuffle={}), push_const={}B, coopmat_f16_f32={}",
            self.api_version_major,
            self.api_version_minor,
            self.api_version_patch,
            self.device_name,
            self.supports_dp4a,
            self.supports_f16,
            self.supports_int8,
            self.min_subgroup_size,
            self.max_subgroup_size,
            self.supports_subgroup_arithmetic,
            self.supports_subgroup_shuffle,
            self.max_push_constants_size,
            coop,
        )
    }
}

/// Core Vulkan device state shared via `Arc` with buffers and pipelines so every
/// GPU object is guaranteed to drop strictly before `vkDestroyDevice`.
pub struct VulkanFastContext {
    pub(crate) _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) device: ash::Device,
    pub(crate) queue: vk::Queue,
    pub(crate) cmd_pool: vk::CommandPool,
    pub(crate) cmd_buf: vk::CommandBuffer,
    pub(crate) fence: vk::Fence,
    pub(crate) query_pool: Option<vk::QueryPool>,
    pub(crate) mem_props: vk::PhysicalDeviceMemoryProperties,
    pub caps: VulkanFastCaps,
    pub(crate) vram_allocated: AtomicU64,
    pub(crate) host_allocated: AtomicU64,
    pub(crate) buffer_count: AtomicU64,
}

// SAFETY: Vulkan device, queue, and pools are synchronized externally by queue submission
// and fences; `VulkanFastContext` coordinates single-owner execution on `cmd_buf`.
unsafe impl Send for VulkanFastContext {}
unsafe impl Sync for VulkanFastContext {}

impl Drop for VulkanFastContext {
    fn drop(&mut self) {
        // SAFETY: All dependent buffers and pipelines hold an `Arc<VulkanFastContext>`, so when
        // this `Drop` runs there are zero live child buffers or pipelines. Wait idle then destroy
        // Vulkan objects in strict reverse creation order.
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(qp) = self.query_pool.take() {
                self.device.destroy_query_pool(qp, None);
            }
            if self.fence != vk::Fence::null() {
                self.device.destroy_fence(self.fence, None);
            }
            if self.cmd_pool != vk::CommandPool::null() {
                self.device.free_command_buffers(self.cmd_pool, &[self.cmd_buf]);
                self.device.destroy_command_pool(self.cmd_pool, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

impl VulkanFastContext {
    /// Total currently live `DEVICE_LOCAL` buffer bytes tracked by this context.
    pub fn vram_allocated_bytes(&self) -> u64 {
        self.vram_allocated.load(Ordering::Relaxed)
    }

    /// Total currently live host-visible staging/readback buffer bytes tracked by this context.
    pub fn host_allocated_bytes(&self) -> u64 {
        self.host_allocated.load(Ordering::Relaxed)
    }

    /// Total currently live `FastBuf` allocations on this context.
    pub fn live_buffer_count(&self) -> u64 {
        self.buffer_count.load(Ordering::Relaxed)
    }

    /// Finds a Vulkan memory type matching `type_bits` and all `required` flags, preferring
    /// any `preferred` flags when available.
    pub(crate) fn find_memory_type(
        &self,
        type_bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Hc4jResult<u32> {
        let count = self.mem_props.memory_type_count as usize;
        for (i, mem_type) in self.mem_props.memory_types.iter().enumerate().take(count) {
            if (type_bits & (1u32 << i)) == 0 {
                continue;
            }
            if mem_type.property_flags.contains(required | preferred) {
                return Ok(i as u32);
            }
        }
        for (i, mem_type) in self.mem_props.memory_types.iter().enumerate().take(count) {
            if (type_bits & (1u32 << i)) == 0 {
                continue;
            }
            if mem_type.property_flags.contains(required) {
                return Ok(i as u32);
            }
        }
        Err(Hc4jError::OutOfMemory)
    }
}

fn cstr_to_string(buf: &[c_char]) -> String {
    // SAFETY: Vulkan device property arrays are null-terminated ASCII/UTF-8 strings.
    let s = unsafe { CStr::from_ptr(buf.as_ptr()) };
    s.to_string_lossy().trim().to_owned()
}

fn create_vulkan_instance(entry: &ash::Entry) -> Hc4jResult<(ash::Instance, u32)> {
    let loader_api = unsafe { entry.try_enumerate_instance_version() }
        .ok()
        .flatten()
        .unwrap_or_else(|| vk::make_api_version(0, 1, 1, 0));

    let try_versions = [
        vk::make_api_version(0, 1, 3, 0),
        vk::make_api_version(0, 1, 2, 0),
        vk::make_api_version(0, 1, 1, 0),
    ];

    let app_name = c"hc4x";
    let engine_name = c"hc4rs-vulkan-fast";
    let mut last_err = String::new();

    for &api_version in &try_versions {
        if api_version > loader_api && loader_api >= vk::make_api_version(0, 1, 1, 0) {
            continue;
        }
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .application_version(1)
            .engine_name(engine_name)
            .engine_version(1)
            .api_version(api_version);
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        match unsafe { entry.create_instance(&create_info, None) } {
            Ok(inst) => return Ok((inst, api_version)),
            Err(e) => last_err = format!("{e:?}"),
        }
    }

    Err(Hc4jError::Device(format!(
        "failed to create Vulkan 1.1/1.2/1.3 instance: {last_err}"
    )))
}

struct ProbedPhysical {
    physical_device: vk::PhysicalDevice,
    queue_family_index: u32,
    timestamp_valid_bits: u32,
    caps: VulkanFastCaps,
    ext_dp4a_name: bool,
    ext_f16_int8_name: bool,
    ext_8bit_storage_name: bool,
    supports_subgroup_dynamic_id: bool,
    supports_16bit_storage: bool,
}

fn probe_physical_device(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    adapter_index: usize,
    instance_api: u32,
) -> Option<ProbedPhysical> {
    // Queue family check: compute capable, preferring compute-capable queue with timestamps.
    let q_families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    let mut best_qf: Option<(u32, u32, i32)> = None; // (index, ts_bits, priority)
    for (idx, qf) in q_families.iter().enumerate() {
        if qf.queue_count == 0 || !qf.queue_flags.contains(vk::QueueFlags::COMPUTE) {
            continue;
        }
        // Prefer dedicated compute queue if it supports timestamps, else any compute+timestamps.
        let dedicated = !qf.queue_flags.contains(vk::QueueFlags::GRAPHICS);
        let has_ts = qf.timestamp_valid_bits > 0;
        let prio = (if has_ts { 10 } else { 0 }) + (if dedicated { 2 } else { 1 });
        if best_qf.is_none_or(|b| prio > b.2) {
            best_qf = Some((idx as u32, qf.timestamp_valid_bits, prio));
        }
    }
    let (queue_family_index, timestamp_valid_bits, _) = best_qf?;

    let basic_props = unsafe { instance.get_physical_device_properties(pd) };
    let api_raw = basic_props.api_version;
    let api_major = vk::api_version_major(api_raw);
    let api_minor = vk::api_version_minor(api_raw);
    let api_patch = vk::api_version_patch(api_raw);

    let effective_api = api_raw.min(instance_api);
    let eff_major = vk::api_version_major(effective_api);
    let eff_minor = vk::api_version_minor(effective_api);
    if eff_major < 1 || (eff_major == 1 && eff_minor < 1) {
        return None;
    }

    let device_type = match basic_props.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => "DiscreteGpu",
        vk::PhysicalDeviceType::INTEGRATED_GPU => "IntegratedGpu",
        vk::PhysicalDeviceType::VIRTUAL_GPU => "VirtualGpu",
        vk::PhysicalDeviceType::CPU => "Cpu",
        _ => "Other",
    }
    .to_owned();

    let device_name = cstr_to_string(&basic_props.device_name);

    // Enumerate device extensions.
    let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
    let has_ext = |target: &CStr| -> bool {
        exts.iter().any(|e| {
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == target
        })
    };

    let ext_dp4a_name = has_ext(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME);
    let ext_f16_int8_name = has_ext(vk::KHR_SHADER_FLOAT16_INT8_NAME);
    let ext_8bit_storage_name = has_ext(vk::KHR_8BIT_STORAGE_NAME);
    let ext_driver_props = has_ext(vk::KHR_DRIVER_PROPERTIES_NAME);
    let ext_coopmat = has_ext(vk::KHR_COOPERATIVE_MATRIX_NAME);
    let ext_subgroup_size_ctrl = has_ext(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME);

    // Query properties2 chain.
    let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
    let mut subgroup_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
    if eff_minor >= 3 || ext_subgroup_size_ctrl {
        props2 = props2.push_next(&mut subgroup_ctrl_props);
    }
    if eff_minor >= 2 || ext_driver_props {
        props2 = props2.push_next(&mut driver_props);
    }
    unsafe { instance.get_physical_device_properties2(pd, &mut props2) };

    let driver_info = if eff_minor >= 2 || ext_driver_props {
        let dn = cstr_to_string(&driver_props.driver_name);
        let di = cstr_to_string(&driver_props.driver_info);
        if di.is_empty() { dn } else { format!("{dn} {di}") }
    } else {
        format!(
            "driver {}",
            basic_props.driver_version
        )
    };

    // Query features2 chain.
    let mut storage_16 = vk::PhysicalDevice16BitStorageFeatures::default();
    let mut vk12_feats = vk::PhysicalDeviceVulkan12Features::default();
    let mut vk13_feats = vk::PhysicalDeviceVulkan13Features::default();
    let mut f16_int8_feats = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut storage_8_feats = vk::PhysicalDevice8BitStorageFeatures::default();
    let mut dp4a_feats = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
    let mut coopmat_feats = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();

    let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut storage_16);
    if eff_minor >= 2 {
        feats2 = feats2.push_next(&mut vk12_feats);
        if eff_minor >= 3 {
            feats2 = feats2.push_next(&mut vk13_feats);
        } else if ext_dp4a_name {
            feats2 = feats2.push_next(&mut dp4a_feats);
        }
    } else {
        if ext_f16_int8_name {
            feats2 = feats2.push_next(&mut f16_int8_feats);
        }
        if ext_8bit_storage_name {
            feats2 = feats2.push_next(&mut storage_8_feats);
        }
        if ext_dp4a_name {
            feats2 = feats2.push_next(&mut dp4a_feats);
        }
    }
    if ext_coopmat {
        feats2 = feats2.push_next(&mut coopmat_feats);
    }
    unsafe { instance.get_physical_device_features2(pd, &mut feats2) };

    let supports_16bit_storage = storage_16.storage_buffer16_bit_access == vk::TRUE;
    let (supports_f16_shader, supports_int8_shader, supports_8bit_storage, supports_subgroup_dynamic_id) =
        if eff_minor >= 2 {
            (
                vk12_feats.shader_float16 == vk::TRUE,
                vk12_feats.shader_int8 == vk::TRUE,
                vk12_feats.storage_buffer8_bit_access == vk::TRUE,
                vk12_feats.subgroup_broadcast_dynamic_id == vk::TRUE,
            )
        } else {
            (
                f16_int8_feats.shader_float16 == vk::TRUE,
                f16_int8_feats.shader_int8 == vk::TRUE,
                storage_8_feats.storage_buffer8_bit_access == vk::TRUE,
                false,
            )
        };

    let supports_dp4a = if eff_minor >= 3 {
        vk13_feats.shader_integer_dot_product == vk::TRUE
    } else if ext_dp4a_name {
        dp4a_feats.shader_integer_dot_product == vk::TRUE
    } else {
        false
    };

    let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
    let vram_total_bytes: u64 = mem_props.memory_heaps
        [..mem_props.memory_heap_count as usize]
        .iter()
        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| h.size)
        .sum();

    let subgroup_size = subgroup_props.subgroup_size.max(1);
    let min_sg = if eff_minor >= 3 || ext_subgroup_size_ctrl {
        subgroup_ctrl_props.min_subgroup_size.max(1)
    } else {
        subgroup_size
    };
    let max_sg = if eff_minor >= 3 || ext_subgroup_size_ctrl {
        subgroup_ctrl_props.max_subgroup_size.max(subgroup_size)
    } else {
        subgroup_size
    };
    let sg_in_compute = subgroup_props
        .supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE);
    let supports_subgroup_arithmetic = sg_in_compute
        && subgroup_props
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::ARITHMETIC);
    let supports_subgroup_shuffle = sg_in_compute
        && subgroup_props
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::SHUFFLE);

    // Probe VK_KHR_cooperative_matrix capability cleanly for `hc4x info` and Tensor Core prefill.
    let mut coopmat_k_sizes = Vec::new();
    let mut supports_coopmat = false;
    let mut coopmat_16x16x16_f16_f32 = false;
    let coopmat_hw_enabled = ext_coopmat && coopmat_feats.cooperative_matrix == vk::TRUE;
    if ext_coopmat {
        let cm_ext = ash::khr::cooperative_matrix::Instance::new(
            shared_entry().ok()?,
            instance,
        );
        // SAFETY: Query-only Vulkan extension call on valid physical device.
        if let Ok(props) =
            unsafe { cm_ext.get_physical_device_cooperative_matrix_properties(pd) }
        {
            for p in props {
                if p.a_type == vk::ComponentTypeKHR::FLOAT16
                    && p.b_type == vk::ComponentTypeKHR::FLOAT16
                    && (p.c_type == vk::ComponentTypeKHR::FLOAT32
                        || p.c_type == vk::ComponentTypeKHR::FLOAT16)
                    && p.scope == vk::ScopeKHR::SUBGROUP
                {
                    supports_coopmat = true;
                    if !coopmat_k_sizes.contains(&p.k_size) {
                        coopmat_k_sizes.push(p.k_size);
                    }
                    if coopmat_hw_enabled
                        && supports_f16_shader
                        && supports_16bit_storage
                        && (subgroup_size == 32 || subgroup_size == 64)
                        && p.m_size == 16
                        && p.n_size == 16
                        && p.k_size == 16
                        && p.c_type == vk::ComponentTypeKHR::FLOAT32
                        && p.result_type == vk::ComponentTypeKHR::FLOAT32
                    {
                        coopmat_16x16x16_f16_f32 = true;
                    }
                }
            }
            coopmat_k_sizes.sort_unstable();
        }
    }

    let caps = VulkanFastCaps {
        adapter_index,
        device_name,
        driver_info,
        vendor_id: basic_props.vendor_id,
        device_id: basic_props.device_id,
        api_version_major: api_major,
        api_version_minor: api_minor,
        api_version_patch: api_patch,
        device_type,
        vram_total_bytes,
        max_push_constants_size: basic_props.limits.max_push_constants_size,
        max_storage_buffer_range: basic_props.limits.max_storage_buffer_range,
        max_compute_shared_memory_size: basic_props.limits.max_compute_shared_memory_size,
        subgroup_size,
        min_subgroup_size: min_sg,
        max_subgroup_size: max_sg,
        supports_subgroup_arithmetic,
        supports_subgroup_shuffle,
        supports_f16: supports_f16_shader && supports_16bit_storage,
        supports_int8: supports_int8_shader && supports_8bit_storage,
        supports_dp4a,
        supports_coopmat,
        coopmat_16x16x16_f16_f32,
        coopmat_k_sizes,
        timestamp_period_ns: basic_props.limits.timestamp_period,
        supports_timestamps: timestamp_valid_bits > 0 && basic_props.limits.timestamp_period > 0.0,
        spirv_1_6_supported: eff_major > 1 || (eff_major == 1 && eff_minor >= 3),
    };

    Some(ProbedPhysical {
        physical_device: pd,
        queue_family_index,
        timestamp_valid_bits,
        caps,
        ext_dp4a_name,
        ext_f16_int8_name,
        ext_8bit_storage_name,
        supports_subgroup_dynamic_id,
        supports_16bit_storage,
    })
}

fn select_physical_device(
    instance: &ash::Instance,
    instance_api: u32,
) -> Hc4jResult<ProbedPhysical> {
    let pds = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| Hc4jError::Device(format!("vkEnumeratePhysicalDevices failed: {e:?}")))?;
    if pds.is_empty() {
        return Err(Hc4jError::Device("no Vulkan physical devices found".to_owned()));
    }

    let include_cpu = crate::env_alias("HC4X_COLLECTIVE_INCLUDE_CPU", "HC4J_COLLECTIVE_INCLUDE_CPU")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let candidates: Vec<ProbedPhysical> = pds
        .into_iter()
        .enumerate()
        .filter_map(|(i, pd)| probe_physical_device(instance, pd, i, instance_api))
        .filter(|p| include_cpu || p.caps.device_type != "Cpu")
        .collect();

    if candidates.is_empty() {
        return Err(Hc4jError::Device(
            "no suitable compute-capable Vulkan GPU device found".to_owned(),
        ));
    }

    if let Some(raw) = crate::env_alias("HC4X_GPU_INDEX", "HC4J_GPU_INDEX")
        && let Ok(wanted) = raw.trim().parse::<usize>()
    {
        return candidates
            .into_iter()
            .nth(wanted)
            .ok_or(Hc4jError::InvalidParam(
                "HC4J_GPU_INDEX out of range for Vulkan devices",
            ));
    }

    let best = candidates
        .into_iter()
        .max_by_key(|c| {
            let tier: u64 = match c.caps.device_type.as_str() {
                "DiscreteGpu" => 4,
                "IntegratedGpu" => 3,
                "VirtualGpu" => 2,
                _ => 1,
            };
            (tier, u64::from(c.caps.supports_dp4a), c.caps.vram_total_bytes)
        })
        .ok_or(Hc4jError::Device("no Vulkan physical device selected".to_owned()))?;

    Ok(best)
}

/// Probes hardware capabilities of the primary Vulkan device without creating a logical device.
pub fn probe_caps() -> Hc4jResult<VulkanFastCaps> {
    let entry = shared_entry()?;
    let (instance, instance_api) = create_vulkan_instance(entry)?;
    let res = select_physical_device(&instance, instance_api).map(|p| p.caps);
    unsafe {
        instance.destroy_instance(None);
    }
    res
}

/// Initializes a bare-metal Vulkan direct-compute device, queue, command pool/buffer,
/// fence, and optional timestamp query pool.
pub fn create_context() -> Hc4jResult<Arc<VulkanFastContext>> {
    let entry = shared_entry()?.clone();
    let (instance, instance_api) = create_vulkan_instance(&entry)?;
    let chosen = match select_physical_device(&instance, instance_api) {
        Ok(c) => c,
        Err(e) => {
            unsafe {
                instance.destroy_instance(None);
            }
            return Err(e);
        }
    };

    let eff_api = vk::make_api_version(
        0,
        chosen.caps.api_version_major,
        chosen.caps.api_version_minor,
        chosen.caps.api_version_patch,
    )
    .min(instance_api);
    let eff_minor = vk::api_version_minor(eff_api);

    let queue_prio = [1.0f32];
    let queue_infos = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(chosen.queue_family_index)
        .queue_priorities(&queue_prio)];

    let mut ext_ptrs: Vec<*const c_char> = Vec::new();
    let mut storage_16 = vk::PhysicalDevice16BitStorageFeatures::default()
        .storage_buffer16_bit_access(chosen.supports_16bit_storage);
    let mut vk12 = vk::PhysicalDeviceVulkan12Features::default()
        .shader_float16(chosen.caps.supports_f16)
        .shader_int8(chosen.caps.supports_int8)
        .storage_buffer8_bit_access(chosen.caps.supports_int8)
        .subgroup_broadcast_dynamic_id(chosen.supports_subgroup_dynamic_id);
    let mut vk13 = vk::PhysicalDeviceVulkan13Features::default()
        .shader_integer_dot_product(chosen.caps.supports_dp4a);
    let mut f16_int8_khr = vk::PhysicalDeviceShaderFloat16Int8Features::default()
        .shader_float16(chosen.caps.supports_f16)
        .shader_int8(chosen.caps.supports_int8);
    let mut storage_8_khr = vk::PhysicalDevice8BitStorageFeatures::default()
        .storage_buffer8_bit_access(chosen.caps.supports_int8);
    let mut dp4a_khr = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
        .shader_integer_dot_product(chosen.caps.supports_dp4a);
    let mut coopmat_enable = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
        .cooperative_matrix(chosen.caps.coopmat_16x16x16_f16_f32);

    let mut feats2 = vk::PhysicalDeviceFeatures2::default();
    if chosen.supports_16bit_storage {
        feats2 = feats2.push_next(&mut storage_16);
    }
    if eff_minor >= 2 {
        feats2 = feats2.push_next(&mut vk12);
        if eff_minor >= 3 {
            feats2 = feats2.push_next(&mut vk13);
        } else if chosen.caps.supports_dp4a && chosen.ext_dp4a_name {
            ext_ptrs.push(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME.as_ptr());
            feats2 = feats2.push_next(&mut dp4a_khr);
        }
    } else {
        if (chosen.caps.supports_f16 || chosen.caps.supports_int8) && chosen.ext_f16_int8_name {
            ext_ptrs.push(vk::KHR_SHADER_FLOAT16_INT8_NAME.as_ptr());
            feats2 = feats2.push_next(&mut f16_int8_khr);
        }
        if chosen.caps.supports_int8 && chosen.ext_8bit_storage_name {
            ext_ptrs.push(vk::KHR_8BIT_STORAGE_NAME.as_ptr());
            feats2 = feats2.push_next(&mut storage_8_khr);
        }
        if chosen.caps.supports_dp4a && chosen.ext_dp4a_name {
            ext_ptrs.push(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME.as_ptr());
            feats2 = feats2.push_next(&mut dp4a_khr);
        }
    }
    if chosen.caps.coopmat_16x16x16_f16_f32 {
        ext_ptrs.push(vk::KHR_COOPERATIVE_MATRIX_NAME.as_ptr());
        feats2 = feats2.push_next(&mut coopmat_enable);
    }

    let dev_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&ext_ptrs)
        .push_next(&mut feats2);

    let device = match unsafe { instance.create_device(chosen.physical_device, &dev_info, None) } {
        Ok(d) => d,
        Err(e) => {
            unsafe {
                instance.destroy_instance(None);
            }
            return Err(Hc4jError::Device(format!("vkCreateDevice failed: {e:?}")));
        }
    };

    let queue = unsafe { device.get_device_queue(chosen.queue_family_index, 0) };
    let mem_props = unsafe { instance.get_physical_device_memory_properties(chosen.physical_device) };

    let pool_info = vk::CommandPoolCreateInfo::default()
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
        .queue_family_index(chosen.queue_family_index);
    let cmd_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
        Ok(p) => p,
        Err(e) => {
            unsafe {
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            return Err(Hc4jError::Device(format!("vkCreateCommandPool failed: {e:?}")));
        }
    };

    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd_buf = match unsafe { device.allocate_command_buffers(&alloc_info) } {
        Ok(mut v) => v.remove(0),
        Err(e) => {
            unsafe {
                device.destroy_command_pool(cmd_pool, None);
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            return Err(Hc4jError::Device(format!("vkAllocateCommandBuffers failed: {e:?}")));
        }
    };

    let fence_info = vk::FenceCreateInfo::default();
    let fence = match unsafe { device.create_fence(&fence_info, None) } {
        Ok(f) => f,
        Err(e) => {
            unsafe {
                device.free_command_buffers(cmd_pool, &[cmd_buf]);
                device.destroy_command_pool(cmd_pool, None);
                device.destroy_device(None);
                instance.destroy_instance(None);
            }
            return Err(Hc4jError::Device(format!("vkCreateFence failed: {e:?}")));
        }
    };

    let query_pool = if chosen.timestamp_valid_bits > 0 && chosen.caps.timestamp_period_ns > 0.0 {
        let qp_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(FAST_QUERY_POOL_SIZE);
        unsafe { device.create_query_pool(&qp_info, None) }.ok()
    } else {
        None
    };

    Ok(Arc::new(VulkanFastContext {
        _entry: entry,
        instance,
        device,
        queue,
        cmd_pool,
        cmd_buf,
        fence,
        query_pool,
        mem_props,
        caps: chosen.caps,
        vram_allocated: AtomicU64::new(0),
        host_allocated: AtomicU64::new(0),
        buffer_count: AtomicU64::new(0),
    }))
}
