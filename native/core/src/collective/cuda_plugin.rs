//! Zero-dependency dynamic `libcuda.so.1` / `nvcuda.dll` PTX plugin for zero-copy
//! Vulkan↔CUDA external memory interop.
//!
//! No build-time CUDA SDK or headers are required. On machines without an NVIDIA
//! driver (`libcuda.so.1` / `nvcuda.dll`), [`is_available`] returns `false` cleanly
//! and [`execute_ptx`] returns [`Hc4jError::Unsupported`].

use crate::collective::backend::ExportedMemoryHandle;
use crate::engine::error::Hc4jResult;

/// `CUDA_EXTERNAL_MEMORY_HANDLE_DESC` — exact 64-bit C ABI layout from `cuda.h` (104 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CudaExternalMemoryHandleDesc {
    /// `1` = `CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD`,
    /// `2` = `CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32`.
    pub type_: u32,
    pub _pad0: u32,
    /// Union:
    /// - For `OPAQUE_FD`: low 32 bits of `handle_union[0]` hold `fd: i32`.
    /// - For `OPAQUE_WIN32`: `handle_union[0]` holds `HANDLE`, `handle_union[1]` holds `name` (`NULL`).
    pub handle_union: [u64; 2],
    pub size: u64,
    /// `1` = `CUDA_EXTERNAL_MEMORY_DEDICATED`, `0` otherwise.
    pub flags: u32,
    pub _reserved: [u32; 16],
}

/// `CUDA_EXTERNAL_MEMORY_BUFFER_DESC` — exact 64-bit C ABI layout from `cuda.h` (88 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CudaExternalMemoryBufferDesc {
    pub offset: u64,
    pub size: u64,
    pub flags: u32,
    pub _reserved: [u32; 16],
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod imp {
    use std::collections::HashMap;
    use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
    use std::hash::{Hash, Hasher};
    use std::ptr;
    use std::sync::{Mutex, OnceLock};

    use super::{CudaExternalMemoryBufferDesc, CudaExternalMemoryHandleDesc};
    use crate::collective::backend::{ExportedMemoryHandle, ExternalHandleKind};
    use crate::engine::error::{Hc4jError, Hc4jResult};

    type CuResult = c_int;
    type CuDevice = c_int;
    type CuContext = *mut c_void;
    type CuModule = *mut c_void;
    type CuFunction = *mut c_void;
    type CuExternalMemory = *mut c_void;
    type CuDevicePtr = u64;
    type CuStream = *mut c_void;

    const CUDA_SUCCESS: CuResult = 0;
    const CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD: u32 = 1;
    const CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32: u32 = 2;
    const CUDA_EXTERNAL_MEMORY_DEDICATED: u32 = 1;

    #[repr(C)]
    #[derive(Copy, Clone, Default)]
    struct CuUuid {
        bytes: [u8; 16],
    }

    type FnCuInit = unsafe extern "system" fn(c_uint) -> CuResult;
    type FnCuDeviceGetCount = unsafe extern "system" fn(*mut c_int) -> CuResult;
    type FnCuDeviceGet = unsafe extern "system" fn(*mut CuDevice, c_int) -> CuResult;
    type FnCuDeviceGetUuid = unsafe extern "system" fn(*mut CuUuid, CuDevice) -> CuResult;
    type FnCuDevicePrimaryCtxRetain = unsafe extern "system" fn(*mut CuContext, CuDevice) -> CuResult;
    type FnCuDevicePrimaryCtxRelease = unsafe extern "system" fn(CuDevice) -> CuResult;
    type FnCuCtxSetCurrent = unsafe extern "system" fn(CuContext) -> CuResult;
    type FnCuImportExternalMemory =
        unsafe extern "system" fn(*mut CuExternalMemory, *const CudaExternalMemoryHandleDesc) -> CuResult;
    type FnCuExternalMemoryGetMappedBuffer = unsafe extern "system" fn(
        *mut CuDevicePtr,
        CuExternalMemory,
        *const CudaExternalMemoryBufferDesc,
    ) -> CuResult;
    type FnCuDestroyExternalMemory = unsafe extern "system" fn(CuExternalMemory) -> CuResult;
    type FnCuMemAlloc = unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult;
    type FnCuMemFree = unsafe extern "system" fn(CuDevicePtr) -> CuResult;
    type FnCuMemcpyHtoD = unsafe extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
    type FnCuModuleLoadData = unsafe extern "system" fn(*mut CuModule, *const c_void) -> CuResult;
    type FnCuModuleGetFunction =
        unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
    type FnCuModuleUnload = unsafe extern "system" fn(CuModule) -> CuResult;
    type FnCuLaunchKernel = unsafe extern "system" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult;
    type FnCuCtxSynchronize = unsafe extern "system" fn() -> CuResult;
    type FnCuGetErrorName = unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult;

    #[cfg(target_os = "windows")]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> c_int;
    }

    struct DynLib(*mut c_void);
    unsafe impl Send for DynLib {}
    unsafe impl Sync for DynLib {}

    impl DynLib {
        fn open_cuda() -> Option<Self> {
            #[cfg(target_os = "linux")]
            unsafe {
                let h = libc::dlopen(c"libcuda.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if !h.is_null() {
                    return Some(Self(h));
                }
                let h = libc::dlopen(c"libcuda.so".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if !h.is_null() {
                    return Some(Self(h));
                }
                None
            }
            #[cfg(target_os = "windows")]
            unsafe {
                let h = LoadLibraryA(c"nvcuda.dll".as_ptr());
                if !h.is_null() {
                    Some(Self(h))
                } else {
                    None
                }
            }
        }

        fn sym(&self, name: &CStr) -> Option<*mut c_void> {
            #[cfg(target_os = "linux")]
            let p = unsafe { libc::dlsym(self.0, name.as_ptr()) };
            #[cfg(target_os = "windows")]
            let p = unsafe { GetProcAddress(self.0, name.as_ptr()) };
            (!p.is_null()).then_some(p)
        }
    }

    impl Drop for DynLib {
        fn drop(&mut self) {
            if !self.0.is_null() {
                #[cfg(target_os = "linux")]
                unsafe {
                    libc::dlclose(self.0);
                }
                #[cfg(target_os = "windows")]
                unsafe {
                    FreeLibrary(self.0);
                }
                self.0 = ptr::null_mut();
            }
        }
    }

    type ModuleKey = (i32, u64, String);
    type ModuleEntry = (usize, usize);

    struct CudaDriverApi {
        _lib: DynLib,
        cu_device_get_count: FnCuDeviceGetCount,
        cu_device_get: FnCuDeviceGet,
        cu_device_get_uuid: FnCuDeviceGetUuid,
        cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
        #[allow(dead_code)]
        cu_device_primary_ctx_release: FnCuDevicePrimaryCtxRelease,
        cu_ctx_set_current: FnCuCtxSetCurrent,
        cu_import_external_memory: FnCuImportExternalMemory,
        cu_external_memory_get_mapped_buffer: FnCuExternalMemoryGetMappedBuffer,
        cu_destroy_external_memory: FnCuDestroyExternalMemory,
        cu_mem_alloc: FnCuMemAlloc,
        cu_mem_free: FnCuMemFree,
        cu_memcpy_htod: FnCuMemcpyHtoD,
        cu_module_load_data: FnCuModuleLoadData,
        cu_module_get_function: FnCuModuleGetFunction,
        cu_module_unload: FnCuModuleUnload,
        cu_launch_kernel: FnCuLaunchKernel,
        cu_ctx_synchronize: FnCuCtxSynchronize,
        cu_get_error_name: FnCuGetErrorName,
        modules: Mutex<HashMap<ModuleKey, ModuleEntry>>,
    }

    unsafe impl Send for CudaDriverApi {}
    unsafe impl Sync for CudaDriverApi {}

    impl Drop for CudaDriverApi {
        fn drop(&mut self) {
            if let Ok(mut mods) = self.modules.lock() {
                for (_, (m, _)) in mods.drain() {
                    unsafe {
                        (self.cu_module_unload)(m as CuModule);
                    }
                }
            }
        }
    }

    macro_rules! load_sym {
        ($lib:expr, $name:literal, $ty:ty) => {{
            let ptr = $lib
                .sym($name)
                .ok_or_else(|| format!("missing CUDA driver symbol {:?}", $name))?;
            unsafe { std::mem::transmute_copy::<*mut c_void, $ty>(&ptr) }
        }};
    }

    static CUDA_API: OnceLock<Result<CudaDriverApi, String>> = OnceLock::new();

    fn get_api() -> Result<&'static CudaDriverApi, &'static str> {
        CUDA_API
            .get_or_init(|| {
                let lib = DynLib::open_cuda()
                    .ok_or_else(|| "CUDA driver library unavailable".to_string())?;
                let cu_init: FnCuInit = load_sym!(lib, c"cuInit", FnCuInit);
                let init_rc = unsafe { cu_init(0) };
                if init_rc != CUDA_SUCCESS {
                    return Err(format!("cuInit(0) failed with code {init_rc}"));
                }
                let cu_device_get_count: FnCuDeviceGetCount =
                    load_sym!(lib, c"cuDeviceGetCount", FnCuDeviceGetCount);
                let mut count: c_int = 0;
                let count_rc = unsafe { cu_device_get_count(&mut count) };
                if count_rc != CUDA_SUCCESS || count <= 0 {
                    return Err("no CUDA devices reported".to_string());
                }
                let cu_device_get = load_sym!(lib, c"cuDeviceGet", FnCuDeviceGet);
                let cu_device_get_uuid = load_sym!(lib, c"cuDeviceGetUuid", FnCuDeviceGetUuid);
                let cu_device_primary_ctx_retain =
                    load_sym!(lib, c"cuDevicePrimaryCtxRetain", FnCuDevicePrimaryCtxRetain);
                let cu_device_primary_ctx_release = match lib.sym(c"cuDevicePrimaryCtxRelease_v2") {
                    Some(ptr) => unsafe {
                        std::mem::transmute_copy::<*mut c_void, FnCuDevicePrimaryCtxRelease>(&ptr)
                    },
                    None => load_sym!(
                        lib,
                        c"cuDevicePrimaryCtxRelease",
                        FnCuDevicePrimaryCtxRelease
                    ),
                };
                let cu_ctx_set_current = load_sym!(lib, c"cuCtxSetCurrent", FnCuCtxSetCurrent);
                let cu_import_external_memory =
                    load_sym!(lib, c"cuImportExternalMemory", FnCuImportExternalMemory);
                let cu_external_memory_get_mapped_buffer = load_sym!(
                    lib,
                    c"cuExternalMemoryGetMappedBuffer",
                    FnCuExternalMemoryGetMappedBuffer
                );
                let cu_destroy_external_memory =
                    load_sym!(lib, c"cuDestroyExternalMemory", FnCuDestroyExternalMemory);
                let cu_mem_alloc = load_sym!(lib, c"cuMemAlloc_v2", FnCuMemAlloc);
                let cu_mem_free = load_sym!(lib, c"cuMemFree_v2", FnCuMemFree);
                let cu_memcpy_htod = load_sym!(lib, c"cuMemcpyHtoD_v2", FnCuMemcpyHtoD);
                let cu_module_load_data = load_sym!(lib, c"cuModuleLoadData", FnCuModuleLoadData);
                let cu_module_get_function =
                    load_sym!(lib, c"cuModuleGetFunction", FnCuModuleGetFunction);
                let cu_module_unload = load_sym!(lib, c"cuModuleUnload", FnCuModuleUnload);
                let cu_launch_kernel = load_sym!(lib, c"cuLaunchKernel", FnCuLaunchKernel);
                let cu_ctx_synchronize = load_sym!(lib, c"cuCtxSynchronize", FnCuCtxSynchronize);
                let cu_get_error_name = load_sym!(lib, c"cuGetErrorName", FnCuGetErrorName);

                Ok(CudaDriverApi {
                    _lib: lib,
                    cu_device_get_count,
                    cu_device_get,
                    cu_device_get_uuid,
                    cu_device_primary_ctx_retain,
                    cu_device_primary_ctx_release,
                    cu_ctx_set_current,
                    cu_import_external_memory,
                    cu_external_memory_get_mapped_buffer,
                    cu_destroy_external_memory,
                    cu_mem_alloc,
                    cu_mem_free,
                    cu_memcpy_htod,
                    cu_module_load_data,
                    cu_module_get_function,
                    cu_module_unload,
                    cu_launch_kernel,
                    cu_ctx_synchronize,
                    cu_get_error_name,
                    modules: Mutex::new(HashMap::new()),
                })
            })
            .as_ref()
            .map_err(|s| s.as_str())
    }

    fn cuda_err(api: &CudaDriverApi, op: &str, code: CuResult) -> Hc4jError {
        let mut name_ptr: *const c_char = ptr::null();
        let name = unsafe {
            if (api.cu_get_error_name)(code, &mut name_ptr) == CUDA_SUCCESS && !name_ptr.is_null() {
                CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
            } else {
                "CUDA_ERROR_UNKNOWN".to_string()
            }
        };
        Hc4jError::Device(format!("CUDA {op} failed: {name} ({code})"))
    }

    fn hash_str(s: &str) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        s.hash(&mut h);
        h.finish()
    }

    struct MappedCudaBuf<'a> {
        api: &'a CudaDriverApi,
        ext_mem: CuExternalMemory,
        dev_ptr: CuDevicePtr,
    }

    impl Drop for MappedCudaBuf<'_> {
        fn drop(&mut self) {
            if self.dev_ptr != 0 {
                unsafe {
                    (self.api.cu_mem_free)(self.dev_ptr);
                }
            }
            if !self.ext_mem.is_null() {
                unsafe {
                    (self.api.cu_destroy_external_memory)(self.ext_mem);
                }
            }
        }
    }

    struct CudaDeviceBuf<'a> {
        api: &'a CudaDriverApi,
        dev_ptr: CuDevicePtr,
    }

    impl Drop for CudaDeviceBuf<'_> {
        fn drop(&mut self) {
            if self.dev_ptr != 0 {
                unsafe {
                    (self.api.cu_mem_free)(self.dev_ptr);
                }
            }
        }
    }

    pub fn is_available() -> bool {
        get_api().is_ok()
    }

    pub fn execute_ptx(
        handles: Vec<ExportedMemoryHandle>,
        params: &[u8],
        ptx_source: &str,
        entry_name: &str,
        grid: [u32; 3],
        block: [u32; 3],
    ) -> Hc4jResult<()> {
        if handles.is_empty() {
            return Err(Hc4jError::InvalidParam(
                "CUDA PTX dispatch requires at least 1 buffer handle",
            ));
        }
        if grid[0] == 0 || grid[1] == 0 || grid[2] == 0 {
            return Err(Hc4jError::InvalidParam("CUDA grid dimensions must be >= 1"));
        }
        let block_threads = u64::from(block[0]) * u64::from(block[1]) * u64::from(block[2]);
        if block_threads == 0 || block_threads > 1024 {
            return Err(Hc4jError::InvalidParam(
                "CUDA block dimensions must have 1..=1024 threads",
            ));
        }

        let api = get_api().map_err(|msg| {
            eprintln!("[HC4J] CUDA driver unavailable: {msg}");
            Hc4jError::Unsupported("CUDA driver unavailable")
        })?;

        // Match Vulkan physical device UUID to exact CUDA device (never guess on multi-GPU).
        let target_uuid = handles[0].device_uuid;
        let mut dev_count: c_int = 0;
        let rc = unsafe { (api.cu_device_get_count)(&mut dev_count) };
        if rc != CUDA_SUCCESS {
            return Err(cuda_err(api, "cuDeviceGetCount", rc));
        }
        let mut matched_dev: Option<CuDevice> = None;
        for i in 0..dev_count {
            let mut dev: CuDevice = 0;
            if unsafe { (api.cu_device_get)(&mut dev, i) } != CUDA_SUCCESS {
                continue;
            }
            let mut uuid = CuUuid::default();
            if unsafe { (api.cu_device_get_uuid)(&mut uuid, dev) } != CUDA_SUCCESS {
                continue;
            }
            if uuid.bytes == target_uuid {
                matched_dev = Some(dev);
                break;
            }
        }
        let cu_dev = matched_dev.ok_or(Hc4jError::Unsupported(
            "no CUDA physical device matches the Vulkan rank device_uuid",
        ))?;

        let mut ctx: CuContext = ptr::null_mut();
        let rc = unsafe { (api.cu_device_primary_ctx_retain)(&mut ctx, cu_dev) };
        if rc != CUDA_SUCCESS {
            return Err(cuda_err(api, "cuDevicePrimaryCtxRetain", rc));
        }
        let rc = unsafe { (api.cu_ctx_set_current)(ctx) };
        if rc != CUDA_SUCCESS {
            return Err(cuda_err(api, "cuCtxSetCurrent", rc));
        }

        // Look up or JIT-compile & cache the PTX module/function for (cu_dev, ptx_hash, entry).
        let ptx_hash = hash_str(ptx_source);
        let cache_key = (cu_dev, ptx_hash, entry_name.to_string());
        let cu_func: CuFunction = {
            let mut mods = api.modules.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(&(_, f)) = mods.get(&cache_key) {
                f as CuFunction
            } else {
                let ptx_c = CString::new(ptx_source)
                    .map_err(|_| Hc4jError::InvalidParam("PTX source contains NUL byte"))?;
                let entry_c = CString::new(entry_name)
                    .map_err(|_| Hc4jError::InvalidParam("PTX entry name contains NUL byte"))?;
                let mut module: CuModule = ptr::null_mut();
                let rc = unsafe {
                    (api.cu_module_load_data)(&mut module, ptx_c.as_ptr() as *const c_void)
                };
                if rc != CUDA_SUCCESS {
                    return Err(cuda_err(api, "cuModuleLoadData", rc));
                }
                let mut func: CuFunction = ptr::null_mut();
                let rc =
                    unsafe { (api.cu_module_get_function)(&mut func, module, entry_c.as_ptr()) };
                if rc != CUDA_SUCCESS {
                    unsafe {
                        (api.cu_module_unload)(module);
                    }
                    return Err(cuda_err(api, "cuModuleGetFunction", rc));
                }
                mods.insert(cache_key, (module as usize, func as usize));
                func
            }
        };

        // Import every exported Vulkan buffer handle zero-copy into CUDA address space.
        let mut mapped: Vec<MappedCudaBuf<'_>> = Vec::with_capacity(handles.len());
        for handle in handles {
            let (desc_type, handle_union) = match handle.kind {
                ExternalHandleKind::OpaqueFd => (
                    CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
                    [u64::from(handle.raw_handle as u32), 0],
                ),
                ExternalHandleKind::OpaqueWin32 => (
                    CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32,
                    [handle.raw_handle, 0],
                ),
                ExternalHandleKind::DmaBufFd => {
                    return Err(Hc4jError::Unsupported(
                        "CUDA cuImportExternalMemory requires OPAQUE_FD or OPAQUE_WIN32 handle",
                    ));
                }
            };
            let desc = CudaExternalMemoryHandleDesc {
                type_: desc_type,
                _pad0: 0,
                handle_union,
                size: handle.alloc_size,
                flags: if handle.dedicated {
                    CUDA_EXTERNAL_MEMORY_DEDICATED
                } else {
                    0
                },
                _reserved: [0u32; 16],
            };
            let mut ext_mem: CuExternalMemory = ptr::null_mut();
            let rc = unsafe { (api.cu_import_external_memory)(&mut ext_mem, &desc) };
            if rc != CUDA_SUCCESS {
                // On failure, `handle` drops cleanly and closes the fd / Win32 HANDLE.
                return Err(cuda_err(api, "cuImportExternalMemory", rc));
            }
            // CRITICAL per CUDA spec:
            // - Linux OPAQUE_FD: CUDA assumes ownership of the fd upon successful import.
            // - Windows OPAQUE_WIN32: CUDA does NOT assume ownership; Drop closes the HANDLE.
            let is_opaque_fd = handle.kind == ExternalHandleKind::OpaqueFd;
            let alloc_size = handle.alloc_size;
            if is_opaque_fd {
                let _ = handle.into_raw();
            } else {
                drop(handle);
            }

            let buf_desc = CudaExternalMemoryBufferDesc {
                offset: 0,
                size: alloc_size,
                flags: 0,
                _reserved: [0u32; 16],
            };
            let mut dev_ptr: CuDevicePtr = 0;
            let rc = unsafe {
                (api.cu_external_memory_get_mapped_buffer)(&mut dev_ptr, ext_mem, &buf_desc)
            };
            if rc != CUDA_SUCCESS {
                unsafe {
                    (api.cu_destroy_external_memory)(ext_mem);
                }
                return Err(cuda_err(api, "cuExternalMemoryGetMappedBuffer", rc));
            }
            mapped.push(MappedCudaBuf {
                api,
                ext_mem,
                dev_ptr,
            });
        }

        // Optional parameters buffer (<= 256 B) appended as final kernel argument.
        let param_buf: Option<CudaDeviceBuf<'_>> = if !params.is_empty() {
            let mut dp: CuDevicePtr = 0;
            let rc = unsafe { (api.cu_mem_alloc)(&mut dp, params.len()) };
            if rc != CUDA_SUCCESS {
                return Err(cuda_err(api, "cuMemAlloc_v2", rc));
            }
            let buf = CudaDeviceBuf { api, dev_ptr: dp };
            let rc = unsafe {
                (api.cu_memcpy_htod)(dp, params.as_ptr() as *const c_void, params.len())
            };
            if rc != CUDA_SUCCESS {
                return Err(cuda_err(api, "cuMemcpyHtoD_v2", rc));
            }
            Some(buf)
        } else {
            None
        };

        let mut dev_ptrs: Vec<CuDevicePtr> = mapped.iter().map(|m| m.dev_ptr).collect();
        if let Some(ref pb) = param_buf {
            dev_ptrs.push(pb.dev_ptr);
        }
        let mut kernel_params: Vec<*mut c_void> = dev_ptrs
            .iter_mut()
            .map(|p| p as *mut CuDevicePtr as *mut c_void)
            .collect();

        let rc = unsafe {
            (api.cu_launch_kernel)(
                cu_func,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                ptr::null_mut(),
                kernel_params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(cuda_err(api, "cuLaunchKernel", rc));
        }
        let rc = unsafe { (api.cu_ctx_synchronize)() };
        if rc != CUDA_SUCCESS {
            return Err(cuda_err(api, "cuCtxSynchronize", rc));
        }
        Ok(())
    }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
mod imp {
    use super::*;

    pub fn is_available() -> bool {
        false
    }

    pub fn execute_ptx(
        _handles: Vec<ExportedMemoryHandle>,
        _params: &[u8],
        _ptx_source: &str,
        _entry_name: &str,
        _grid: [u32; 3],
        _block: [u32; 3],
    ) -> Hc4jResult<()> {
        Err(crate::engine::error::Hc4jError::Unsupported(
            "dynamic CUDA PTX plugin is only supported on Linux and Windows",
        ))
    }
}

/// Returns `true` when `libcuda.so.1` / `nvcuda.dll` loaded cleanly and reports >= 1 CUDA device.
pub fn is_available() -> bool {
    imp::is_available()
}

/// Imports exported Vulkan buffer handles zero-copy into CUDA, JIT-compiles (cached) `ptx_source`,
/// launches `entry_name`, and synchronizes the CUDA context.
pub fn execute_ptx(
    handles: Vec<ExportedMemoryHandle>,
    params: &[u8],
    ptx_source: &str,
    entry_name: &str,
    grid: [u32; 3],
    block: [u32; 3],
) -> Hc4jResult<()> {
    imp::execute_ptx(handles, params, ptx_source, entry_name, grid, block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn cuda_external_memory_desc_layouts_match_cuda_h() {
        assert_eq!(size_of::<CudaExternalMemoryHandleDesc>(), 104);
        assert_eq!(offset_of!(CudaExternalMemoryHandleDesc, type_), 0);
        assert_eq!(offset_of!(CudaExternalMemoryHandleDesc, handle_union), 8);
        assert_eq!(offset_of!(CudaExternalMemoryHandleDesc, size), 24);
        assert_eq!(offset_of!(CudaExternalMemoryHandleDesc, flags), 32);
        assert_eq!(offset_of!(CudaExternalMemoryHandleDesc, _reserved), 36);

        assert_eq!(size_of::<CudaExternalMemoryBufferDesc>(), 88);
        assert_eq!(offset_of!(CudaExternalMemoryBufferDesc, offset), 0);
        assert_eq!(offset_of!(CudaExternalMemoryBufferDesc, size), 8);
        assert_eq!(offset_of!(CudaExternalMemoryBufferDesc, flags), 16);
        assert_eq!(offset_of!(CudaExternalMemoryBufferDesc, _reserved), 20);
    }
}
