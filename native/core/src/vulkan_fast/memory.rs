//! Static `DEVICE_LOCAL` VRAM buffer allocator and persistent host-coherent
//! staging/readback buffers for `vulkan_fast`.

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use ash::vk;

use crate::{Hc4jError, Hc4jResult};

use super::device::VulkanFastContext;

/// GPU buffer owned cleanly via `Arc<VulkanFastContext>` with RAII deallocation
/// and exact byte tracking.
pub struct FastBuf {
    pub(crate) ctx: Arc<VulkanFastContext>,
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub size: u64,
    pub device_local: bool,
    mapped: Option<NonNull<u8>>,
}

// SAFETY: Host-coherent mapped pointers are only accessed when the owning command
// submission has completed and the caller synchronizes access through `&VulkanFastDevice`.
unsafe impl Send for FastBuf {}
unsafe impl Sync for FastBuf {}

impl Drop for FastBuf {
    fn drop(&mut self) {
        if self.mapped.is_some() {
            // SAFETY: Memory was mapped for the full lifetime of this `FastBuf`.
            unsafe { self.ctx.device.unmap_memory(self.memory) };
            self.mapped = None;
        }
        // SAFETY: Buffer and memory were allocated from `self.ctx.device` and are no
        // longer in flight when dropped (callers wait on fences after every submit).
        unsafe {
            self.ctx.device.destroy_buffer(self.buffer, None);
            self.ctx.device.free_memory(self.memory, None);
        }
        if self.device_local {
            self.ctx.vram_allocated.fetch_sub(self.size, Ordering::Relaxed);
        } else {
            self.ctx.host_allocated.fetch_sub(self.size, Ordering::Relaxed);
        }
        self.ctx.buffer_count.fetch_sub(1, Ordering::Relaxed);
    }
}

impl FastBuf {
    /// Allocates a static `DEVICE_LOCAL` storage + transfer buffer.
    pub fn new_device(ctx: &Arc<VulkanFastContext>, bytes: u64) -> Hc4jResult<Self> {
        let alloc_bytes = bytes.max(16);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let info = vk::BufferCreateInfo::default()
            .size(alloc_bytes)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { ctx.device.create_buffer(&info, None) }
            .map_err(|_| Hc4jError::OutOfMemory)?;
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let mem_type = match ctx.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        ) {
            Ok(idx) => idx,
            Err(e) => {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { ctx.device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(_) => {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(Hc4jError::OutOfMemory);
            }
        };
        if unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            unsafe {
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_buffer(buffer, None);
            }
            return Err(Hc4jError::OutOfMemory);
        }

        ctx.vram_allocated.fetch_add(alloc_bytes, Ordering::Relaxed);
        ctx.buffer_count.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            ctx: Arc::clone(ctx),
            buffer,
            memory,
            size: alloc_bytes,
            device_local: true,
            mapped: None,
        })
    }

    /// Allocates a persistently mapped `HOST_VISIBLE | HOST_COHERENT` staging/readback buffer
    /// (also usable as `STORAGE_BUFFER` so zero-copy host readbacks work cleanly if needed).
    pub fn new_host_mapped(ctx: &Arc<VulkanFastContext>, bytes: u64) -> Hc4jResult<Self> {
        let alloc_bytes = bytes.max(16);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let info = vk::BufferCreateInfo::default()
            .size(alloc_bytes)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { ctx.device.create_buffer(&info, None) }
            .map_err(|_| Hc4jError::OutOfMemory)?;
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let mem_type = match ctx.find_memory_type(
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_CACHED,
        ) {
            Ok(idx) => idx,
            Err(e) => {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { ctx.device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(_) => {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(Hc4jError::OutOfMemory);
            }
        };
        if unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            unsafe {
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_buffer(buffer, None);
            }
            return Err(Hc4jError::OutOfMemory);
        }
        let ptr = match unsafe {
            ctx.device
                .map_memory(memory, 0, alloc_bytes, vk::MemoryMapFlags::empty())
        } {
            Ok(p) => NonNull::new(p.cast::<u8>()),
            Err(_) => {
                unsafe {
                    ctx.device.free_memory(memory, None);
                    ctx.device.destroy_buffer(buffer, None);
                }
                return Err(Hc4jError::Device("vkMapMemory failed".to_owned()));
            }
        };
        let Some(ptr) = ptr else {
            unsafe {
                ctx.device.unmap_memory(memory);
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_buffer(buffer, None);
            }
            return Err(Hc4jError::Device("vkMapMemory returned null".to_owned()));
        };

        ctx.host_allocated.fetch_add(alloc_bytes, Ordering::Relaxed);
        ctx.buffer_count.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            ctx: Arc::clone(ctx),
            buffer,
            memory,
            size: alloc_bytes,
            device_local: false,
            mapped: Some(ptr),
        })
    }

    /// Writes `data` into a persistently mapped host buffer at `offset = 0`.
    pub fn write_host_bytes(&self, data: &[u8]) -> Hc4jResult<()> {
        let Some(ptr) = self.mapped else {
            return Err(Hc4jError::InvalidParam("write_host_bytes on unmapped buffer"));
        };
        if (data.len() as u64) > self.size {
            return Err(Hc4jError::InvalidParam("host write exceeds buffer capacity"));
        }
        // SAFETY: `ptr` points to a mapped `HOST_COHERENT` allocation of at least `self.size` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.as_ptr(), data.len());
        }
        Ok(())
    }

    /// Writes `[token_id, pos_offset, pos_offset + 1, 0]` into a `16`-byte persistently mapped
    /// `HOST_COHERENT` decode-state buffer via volatile 32-bit writes (zero staging submit).
    #[inline]
    pub fn write_decode_state(&self, token_id: u32, pos_offset: u32) -> Hc4jResult<()> {
        let Some(ptr) = self.mapped else {
            return Err(Hc4jError::InvalidParam("write_decode_state on unmapped buffer"));
        };
        if self.size < 16 {
            return Err(Hc4jError::InvalidParam("decode_state buffer must be >= 16 bytes"));
        }
        let words = [token_id, pos_offset, pos_offset.saturating_add(1), 0u32];
        // SAFETY: `ptr` points to a mapped `HOST_COHERENT` allocation of at least 16 bytes.
        let p = ptr.as_ptr().cast::<u32>();
        for (i, &w) in words.iter().enumerate() {
            unsafe { std::ptr::write_volatile(p.add(i), w) };
        }
        Ok(())
    }

    /// Reads `out.len()` bytes from a persistently mapped host buffer starting at `offset = 0`.
    pub fn read_host_bytes(&self, out: &mut [u8]) -> Hc4jResult<()> {
        let Some(ptr) = self.mapped else {
            return Err(Hc4jError::InvalidParam("read_host_bytes on unmapped buffer"));
        };
        if (out.len() as u64) > self.size {
            return Err(Hc4jError::InvalidParam("host read exceeds buffer capacity"));
        }
        // SAFETY: `ptr` points to a mapped `HOST_COHERENT` allocation of at least `self.size` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.as_ptr(), out.as_mut_ptr(), out.len());
        }
        Ok(())
    }
}

/// Submits a single synchronous buffer-to-buffer copy on `ctx`'s command buffer.
pub fn copy_buffer_sync(
    ctx: &VulkanFastContext,
    src: &FastBuf,
    dst: &FastBuf,
    size: u64,
) -> Hc4jResult<()> {
    copy_buffer_region_sync(ctx, src, 0, dst, 0, size)
}

/// Submits a single synchronous buffer-to-buffer region copy with explicit offsets.
pub fn copy_buffer_region_sync(
    ctx: &VulkanFastContext,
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
        return Err(Hc4jError::InvalidParam("copy_buffer_region_sync exceeds buffer bounds"));
    }
    unsafe {
        ctx.device
            .reset_command_buffer(ctx.cmd_buf, vk::CommandBufferResetFlags::empty())
            .map_err(|e| Hc4jError::Device(format!("reset_command_buffer: {e:?}")))?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        ctx.device
            .begin_command_buffer(ctx.cmd_buf, &begin)
            .map_err(|e| Hc4jError::Device(format!("begin_command_buffer: {e:?}")))?;
        let region = vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(dst_offset)
            .size(size);
        ctx.device
            .cmd_copy_buffer(ctx.cmd_buf, src.buffer, dst.buffer, &[region]);
        ctx.device
            .end_command_buffer(ctx.cmd_buf)
            .map_err(|e| Hc4jError::Device(format!("end_command_buffer: {e:?}")))?;

        let cmd_bufs = [ctx.cmd_buf];
        let submit = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
        ctx.device
            .queue_submit(ctx.queue, &[submit], ctx.fence)
            .map_err(|e| Hc4jError::Device(format!("queue_submit: {e:?}")))?;
        ctx.device
            .wait_for_fences(&[ctx.fence], true, u64::MAX)
            .map_err(|e| Hc4jError::Device(format!("wait_for_fences: {e:?}")))?;
        ctx.device
            .reset_fences(&[ctx.fence])
            .map_err(|e| Hc4jError::Device(format!("reset_fences: {e:?}")))?;
    }
    Ok(())
}
