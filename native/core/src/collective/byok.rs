//! Polymorphic Bring-Your-Own-Kernel (`ClusterKernel`) builder, per-rank target resolution,
//! parallel multi-vendor dispatch, and per-kernel auto-profiling into Theorems 1–4.

use std::time::Instant;

use crate::collective::backend::{DeviceProfileC, SpirvParamMode};
use crate::collective::cuda_plugin;
use crate::collective::planner::{self, WorkloadPlan, WorkloadSpec};
use crate::collective::CollectiveBackend;
use crate::engine::error::{Hc4jError, Hc4jResult};

/// Backend execution target selected for a [`ClusterKernel`] on a given rank.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelTarget {
    /// Zero-copy NVIDIA CUDA PTX imported from Vulkan external memory.
    CudaPtx = 0,
    /// Raw SPIR-V compute shader executed directly on the Vulkan rank.
    VulkanSpirv = 1,
    /// Portable WGSL compute shader executed on any Vulkan/wgpu rank.
    PortableWgsl = 2,
}

impl KernelTarget {
    pub fn from_code(code: u32) -> Hc4jResult<Self> {
        match code {
            0 => Ok(Self::CudaPtx),
            1 => Ok(Self::VulkanSpirv),
            2 => Ok(Self::PortableWgsl),
            _ => Err(Hc4jError::InvalidParam("unknown KernelTarget code")),
        }
    }
}

/// Polymorphic multi-vendor compute kernel carrying optional vendor-specialized binaries
/// alongside a portable WGSL fallback.
#[derive(Clone, Debug)]
pub struct ClusterKernel {
    pub name: String,
    /// `(ptx_source, entry_name)` for NVIDIA ranks with `libcuda` + external memory export.
    pub nvidia_ptx: Option<(String, String)>,
    /// `(spirv_words, entry_name, param_mode)` for Vulkan ranks.
    pub vulkan_spirv: Option<(Vec<u32>, String, SpirvParamMode)>,
    /// `(wgsl_source, entry_name)` universal fallback (Vulkan, AMD, Intel, Metal, Lavapipe).
    pub fallback_wgsl: Option<(String, String)>,
    /// CUDA block dimensions `(bx, by, bz)`, defaulting to `[256, 1, 1]`.
    pub cuda_block_dim: [u32; 3],
}

impl ClusterKernel {
    /// Starts building a named polymorphic [`ClusterKernel`].
    pub fn builder(name: impl Into<String>) -> ClusterKernelBuilder {
        ClusterKernelBuilder {
            name: name.into(),
            nvidia_ptx: None,
            vulkan_spirv: None,
            fallback_wgsl: None,
            cuda_block_dim: [256, 1, 1],
        }
    }
}

/// Fluent builder for [`ClusterKernel`].
pub struct ClusterKernelBuilder {
    name: String,
    nvidia_ptx: Option<(String, String)>,
    vulkan_spirv: Option<(Vec<u32>, String, SpirvParamMode)>,
    fallback_wgsl: Option<(String, String)>,
    cuda_block_dim: [u32; 3],
}

impl ClusterKernelBuilder {
    /// Attaches an NVIDIA PTX kernel source and entry symbol.
    pub fn on_nvidia_ptx(
        mut self,
        ptx: impl Into<String>,
        entry: impl Into<String>,
    ) -> Self {
        self.nvidia_ptx = Some((ptx.into(), entry.into()));
        self
    }

    /// Overrides the CUDA thread-block dimensions `(bx, by, bz)` (default `256, 1, 1`).
    pub fn cuda_block_dim(mut self, bx: u32, by: u32, bz: u32) -> Self {
        self.cuda_block_dim = [bx, by, bz];
        self
    }

    /// Attaches a raw SPIR-V compute shader, entry name, and parameter passing convention.
    pub fn on_vulkan_spirv(
        mut self,
        words: Vec<u32>,
        entry: impl Into<String>,
        mode: SpirvParamMode,
    ) -> Self {
        self.vulkan_spirv = Some((words, entry.into(), mode));
        self
    }

    /// Attaches a portable WGSL compute shader and entry name.
    pub fn fallback_wgsl(
        mut self,
        wgsl: impl Into<String>,
        entry: impl Into<String>,
    ) -> Self {
        self.fallback_wgsl = Some((wgsl.into(), entry.into()));
        self
    }

    /// Validates and constructs the [`ClusterKernel`].
    pub fn build(self) -> Hc4jResult<ClusterKernel> {
        if self.name.trim().is_empty() {
            return Err(Hc4jError::InvalidParam("ClusterKernel name must not be empty"));
        }
        if self.nvidia_ptx.is_none()
            && self.vulkan_spirv.is_none()
            && self.fallback_wgsl.is_none()
        {
            return Err(Hc4jError::InvalidParam(
                "ClusterKernel requires at least one target (PTX, SPIR-V, or WGSL)",
            ));
        }
        let [bx, by, bz] = self.cuda_block_dim;
        let threads = u64::from(bx) * u64::from(by) * u64::from(bz);
        if threads == 0 || threads > 1024 {
            return Err(Hc4jError::InvalidParam(
                "ClusterKernel cuda_block_dim must have 1..=1024 threads",
            ));
        }
        if let Some((ref ptx, ref entry)) = self.nvidia_ptx
            && (ptx.trim().is_empty() || entry.trim().is_empty())
        {
            return Err(Hc4jError::InvalidParam(
                "ClusterKernel PTX source and entry point must not be empty",
            ));
        }
        if let Some((ref words, ref entry, _)) = self.vulkan_spirv
            && (words.is_empty() || entry.trim().is_empty())
        {
            return Err(Hc4jError::InvalidParam(
                "ClusterKernel SPIR-V words and entry point must not be empty",
            ));
        }
        if let Some((ref wgsl, ref entry)) = self.fallback_wgsl
            && (wgsl.trim().is_empty() || entry.trim().is_empty())
        {
            return Err(Hc4jError::InvalidParam(
                "ClusterKernel WGSL source and entry point must not be empty",
            ));
        }
        Ok(ClusterKernel {
            name: self.name,
            nvidia_ptx: self.nvidia_ptx,
            vulkan_spirv: self.vulkan_spirv,
            fallback_wgsl: self.fallback_wgsl,
            cuda_block_dim: self.cuda_block_dim,
        })
    }
}

/// Resolves the best execution target for `kernel` on `rank`, respecting `HC4X_BYOK_FORCE_TARGET`.
pub fn resolve_target_for_backend(
    backend: &dyn CollectiveBackend,
    rank: usize,
    kernel: &ClusterKernel,
) -> Hc4jResult<KernelTarget> {
    let profiles = backend.device_profiles();
    let profile = profiles
        .get(rank)
        .ok_or(Hc4jError::InvalidParam("rank out of range"))?;

    let is_vulkan_p2p = backend.backend_name() == "vulkan-p2p";
    let can_cuda_ptx = kernel.nvidia_ptx.is_some()
        && profile.vendor_id == 0x10DE
        && is_vulkan_p2p
        && cuda_plugin::is_available()
        && backend.device_supports_external_export(rank);
    let can_spirv = kernel.vulkan_spirv.is_some() && is_vulkan_p2p;
    let can_wgsl = kernel.fallback_wgsl.is_some();

    let force = std::env::var("HC4X_BYOK_FORCE_TARGET")
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();

    resolve_target_pure(&force, can_cuda_ptx, can_spirv, can_wgsl)
}

fn resolve_target_pure(
    force: &str,
    can_cuda_ptx: bool,
    can_spirv: bool,
    can_wgsl: bool,
) -> Hc4jResult<KernelTarget> {
    match force {
        "cuda_ptx" | "ptx" => {
            if can_cuda_ptx {
                Ok(KernelTarget::CudaPtx)
            } else {
                Err(Hc4jError::Unsupported(
                    "HC4X_BYOK_FORCE_TARGET=cuda_ptx requested but rank cannot run zero-copy CUDA PTX",
                ))
            }
        }
        "spirv" | "vulkan_spirv" => {
            if can_spirv {
                Ok(KernelTarget::VulkanSpirv)
            } else {
                Err(Hc4jError::Unsupported(
                    "HC4X_BYOK_FORCE_TARGET=spirv requested but rank cannot run raw SPIR-V",
                ))
            }
        }
        "wgsl" | "portable_wgsl" => {
            if can_wgsl {
                Ok(KernelTarget::PortableWgsl)
            } else {
                Err(Hc4jError::Unsupported(
                    "HC4X_BYOK_FORCE_TARGET=wgsl requested but kernel has no fallback_wgsl",
                ))
            }
        }
        "" | "auto" => {
            if can_cuda_ptx {
                Ok(KernelTarget::CudaPtx)
            } else if can_spirv {
                Ok(KernelTarget::VulkanSpirv)
            } else if can_wgsl {
                Ok(KernelTarget::PortableWgsl)
            } else {
                Err(Hc4jError::Unsupported(
                    "no compatible BYOK kernel target available for this rank",
                ))
            }
        }
        _ => Err(Hc4jError::InvalidParam(
            "unknown HC4X_BYOK_FORCE_TARGET value (expected auto|cuda_ptx|spirv|wgsl)",
        )),
    }
}

/// Dispatches `kernel` on `rank` using the resolved target and returns which target executed.
pub fn execute_kernel_on_backend(
    backend: &dyn CollectiveBackend,
    rank: usize,
    kernel: &ClusterKernel,
    buffers: &[u64],
    params: &[u8],
    grid: [u32; 3],
) -> Hc4jResult<KernelTarget> {
    let target = resolve_target_for_backend(backend, rank, kernel)?;
    match target {
        KernelTarget::CudaPtx => {
            let (ptx, entry) = kernel
                .nvidia_ptx
                .as_ref()
                .ok_or(Hc4jError::Unsupported("kernel missing nvidia_ptx target"))?;
            let mut handles = Vec::with_capacity(buffers.len());
            for &buf_id in buffers {
                handles.push(backend.export_buffer_handle(buf_id, None)?);
            }
            cuda_plugin::execute_ptx(
                handles,
                params,
                ptx,
                entry,
                grid,
                kernel.cuda_block_dim,
            )?;
            Ok(KernelTarget::CudaPtx)
        }
        KernelTarget::VulkanSpirv => {
            let (words, entry, mode) = kernel
                .vulkan_spirv
                .as_ref()
                .ok_or(Hc4jError::Unsupported("kernel missing vulkan_spirv target"))?;
            backend.dispatch_custom_spirv(rank, words, entry, buffers, params, *mode, grid)?;
            Ok(KernelTarget::VulkanSpirv)
        }
        KernelTarget::PortableWgsl => {
            let (wgsl, entry) = kernel
                .fallback_wgsl
                .as_ref()
                .ok_or(Hc4jError::Unsupported("kernel missing fallback_wgsl target"))?;
            backend.dispatch_custom_wgsl(rank, wgsl, entry, buffers, params, grid)?;
            Ok(KernelTarget::PortableWgsl)
        }
    }
}

/// Dispatches `kernel` concurrently across multiple `(rank, buffers, grid)` tuples.
pub fn execute_kernel_parallel_on_backend(
    backend: &dyn CollectiveBackend,
    kernel: &ClusterKernel,
    invocations: &[(usize, &[u64], [u32; 3])],
    params: &[u8],
) -> Hc4jResult<Vec<KernelTarget>> {
    let results: Vec<Hc4jResult<KernelTarget>> = std::thread::scope(|scope| {
        let handles: Vec<_> = invocations
            .iter()
            .map(|&(rank, bufs, grid)| {
                scope.spawn(move || {
                    execute_kernel_on_backend(backend, rank, kernel, bufs, params, grid)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| Hc4jError::Device("parallel BYOK worker panicked".to_string()))?
            })
            .collect()
    });
    results.into_iter().collect()
}

/// Profiles `kernel` on each rank (1 warmup + 5 timed iterations) and returns cloned
/// [`DeviceProfileC`] entries whose `compute_gflops` reflects the actual custom-kernel rate.
pub fn profile_kernel_on_backend(
    backend: &dyn CollectiveBackend,
    kernel: &ClusterKernel,
    sample_buffers_per_rank: &[&[u64]],
    params: &[u8],
    grid: [u32; 3],
    sample_flops: f64,
) -> Hc4jResult<(Vec<DeviceProfileC>, Vec<KernelTarget>)> {
    let ranks = backend.ranks();
    if sample_buffers_per_rank.len() != ranks {
        return Err(Hc4jError::InvalidParam(
            "sample_buffers_per_rank length must match collective ranks",
        ));
    }
    if !(sample_flops.is_finite() && sample_flops > 0.0) {
        return Err(Hc4jError::InvalidParam("sample_flops must be finite and > 0"));
    }

    let base_profiles = backend.device_profiles();
    let mut calibrated = Vec::with_capacity(ranks);
    let mut targets = Vec::with_capacity(ranks);

    for (rank, &bufs) in sample_buffers_per_rank.iter().enumerate() {
        // Warmup (includes JIT/pipeline compilation so timed loop reflects steady state).
        let target = execute_kernel_on_backend(backend, rank, kernel, bufs, params, grid)?;
        let iters = 5u32;
        let t0 = Instant::now();
        for _ in 0..iters {
            execute_kernel_on_backend(backend, rank, kernel, bufs, params, grid)?;
        }
        let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
        let effective_gflops = (sample_flops * f64::from(iters)) / elapsed_s / 1e9;
        let mut p = base_profiles[rank];
        p.compute_gflops = effective_gflops;
        calibrated.push(p);
        targets.push(target);
    }

    Ok((calibrated, targets))
}

/// Profiles `kernel` across all ranks and feeds the measured rates straight into Theorems 1–4.
pub fn plan_work_for_kernel_on_backend(
    backend: &dyn CollectiveBackend,
    kernel: &ClusterKernel,
    sample_buffers_per_rank: &[&[u64]],
    params: &[u8],
    grid: [u32; 3],
    sample_flops: f64,
    spec: &WorkloadSpec,
) -> Hc4jResult<(WorkloadPlan, Vec<KernelTarget>)> {
    let (profiles, targets) = profile_kernel_on_backend(
        backend,
        kernel,
        sample_buffers_per_rank,
        params,
        grid,
        sample_flops,
    )?;
    let plan = planner::plan_work(&profiles, backend.links(), spec)?;
    Ok((plan, targets))
}

/// Self-contained PTX 7.0 (`sm_70` — Turing, Ampere, Ada, Hopper, Blackwell) SAXPY kernel:
/// `out[i] = a[i] * params->alpha + b[i]`.
pub const BYOK_TEST_SAXPY_PTX: &str = r#".version 7.0
.target sm_70
.address_size 64

.visible .entry hc4x_ptx_saxpy(
    .param .u64 ptr_a,
    .param .u64 ptr_b,
    .param .u64 ptr_out,
    .param .u64 ptr_params
)
{
    .reg .pred  %p<2>;
    .reg .f32   %f<5>;
    .reg .b32   %r<5>;
    .reg .b64   %rd<11>;

    ld.param.u64 %rd1, [ptr_a];
    ld.param.u64 %rd2, [ptr_b];
    ld.param.u64 %rd3, [ptr_out];
    ld.param.u64 %rd4, [ptr_params];

    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.s32 %r4, %r1, %r2, %r3;

    ld.global.u32 %r1, [%rd4+4];
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra DONE;

    mul.wide.u32 %rd5, %r4, 4;
    add.s64 %rd6, %rd1, %rd5;
    add.s64 %rd7, %rd2, %rd5;
    add.s64 %rd8, %rd3, %rd5;

    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f3, [%rd4];
    fma.rn.f32 %f4, %f1, %f3, %f2;
    st.global.f32 [%rd8], %f4;

DONE:
    ret;
}
"#;

/// Matching portable WGSL SAXPY kernel following the standardized BYOK binding contract.
pub const BYOK_TEST_SAXPY_WGSL: &str = r#"struct Params {
    alpha: f32,
    count: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<storage, read_write> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.count) { return; }
    out[i] = a[i] * p.alpha + b[i];
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Collective;

    #[test]
    fn builder_validation_and_priority_resolution() {
        assert!(ClusterKernel::builder("").fallback_wgsl("x", "main").build().is_err());
        assert!(ClusterKernel::builder("empty").build().is_err());
        assert!(
            ClusterKernel::builder("bad_block")
                .fallback_wgsl(BYOK_TEST_SAXPY_WGSL, "main")
                .cuda_block_dim(0, 1, 1)
                .build()
                .is_err()
        );
        assert!(
            ClusterKernel::builder("too_big_block")
                .fallback_wgsl(BYOK_TEST_SAXPY_WGSL, "main")
                .cuda_block_dim(1024, 2, 1)
                .build()
                .is_err()
        );

        let k = ClusterKernel::builder("saxpy")
            .on_nvidia_ptx(BYOK_TEST_SAXPY_PTX, "hc4x_ptx_saxpy")
            .on_vulkan_spirv(vec![0x0723_0203, 0, 0, 1, 0], "main", SpirvParamMode::UniformBinding)
            .fallback_wgsl(BYOK_TEST_SAXPY_WGSL, "main")
            .build()
            .unwrap();
        assert_eq!(k.cuda_block_dim, [256, 1, 1]);

        assert_eq!(resolve_target_pure("", true, true, true).unwrap(), KernelTarget::CudaPtx);
        assert_eq!(resolve_target_pure("", false, true, true).unwrap(), KernelTarget::VulkanSpirv);
        assert_eq!(resolve_target_pure("", false, false, true).unwrap(), KernelTarget::PortableWgsl);
        assert!(resolve_target_pure("", false, false, false).is_err());
        assert_eq!(resolve_target_pure("wgsl", true, true, true).unwrap(), KernelTarget::PortableWgsl);
        assert_eq!(resolve_target_pure("spirv", true, true, true).unwrap(), KernelTarget::VulkanSpirv);
        assert!(resolve_target_pure("cuda_ptx", false, true, true).is_err());
        assert!(resolve_target_pure("bogus", true, true, true).is_err());
    }

    #[test]
    fn cuda_ptx_zero_copy_plus_vulkan_allreduce_if_nvidia() {
        let collective = match Collective::open(2) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Skipping BYOK GPU test (no GPU): {e}");
                return;
            }
        };

        let n = 1024usize;
        let alpha = 2.5f32;
        let a0: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 + 1.0).collect();
        let b0: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 3.0).collect();
        let a1: Vec<f32> = (0..n).map(|i| (i as f32) * 0.125 - 2.0).collect();
        let b1: Vec<f32> = (0..n).map(|i| (i as f32) * 0.75 + 4.0).collect();

        let ba0 = collective.alloc(0, n as u64).unwrap();
        let bb0 = collective.alloc(0, n as u64).unwrap();
        let bo0 = collective.alloc(0, n as u64).unwrap();
        let ba1 = collective.alloc(1, n as u64).unwrap();
        let bb1 = collective.alloc(1, n as u64).unwrap();
        let bo1 = collective.alloc(1, n as u64).unwrap();
        collective.write(ba0, &a0).unwrap();
        collective.write(bb0, &b0).unwrap();
        collective.write(ba1, &a1).unwrap();
        collective.write(bb1, &b1).unwrap();

        let mut params = [0u8; 16];
        params[0..4].copy_from_slice(&alpha.to_le_bytes());
        params[4..8].copy_from_slice(&(n as u32).to_le_bytes());

        let kernel = ClusterKernel::builder("saxpy_byok")
            .on_nvidia_ptx(BYOK_TEST_SAXPY_PTX, "hc4x_ptx_saxpy")
            .cuda_block_dim(256, 1, 1)
            .fallback_wgsl(BYOK_TEST_SAXPY_WGSL, "main")
            .build()
            .unwrap();

        let bufs0 = [ba0, bb0, bo0];
        let bufs1 = [ba1, bb1, bo1];
        let grid = [(n as u32).div_ceil(256), 1, 1];
        let targets = collective
            .execute_kernel_parallel(&kernel, &[(0, &bufs0, grid), (1, &bufs1, grid)], &params)
            .unwrap();
        assert_eq!(targets.len(), 2);

        let profiles = collective.device_profiles().unwrap();
        let expect_ptx = profiles[0].vendor_id == 0x10DE
            && collective.backend_name().unwrap() == "vulkan-p2p"
            && cuda_plugin::is_available();
        if expect_ptx {
            assert_eq!(targets[0], KernelTarget::CudaPtx);
            assert_eq!(targets[1], KernelTarget::CudaPtx);
        } else {
            assert_eq!(targets[0], KernelTarget::PortableWgsl);
            assert_eq!(targets[1], KernelTarget::PortableWgsl);
        }

        // Compose custom BYOK outputs directly into HC4X AllReduce with zero host copies.
        collective.allreduce_sum(&[bo0, bo1]).unwrap();

        let mut got0 = vec![0.0f32; n];
        let mut got1 = vec![0.0f32; n];
        collective.read(bo0, &mut got0).unwrap();
        collective.read(bo1, &mut got1).unwrap();

        for i in 0..n {
            let exp0 = a0[i] as f64 * alpha as f64 + b0[i] as f64;
            let exp1 = a1[i] as f64 * alpha as f64 + b1[i] as f64;
            let exp = exp0 + exp1;
            assert!(
                (got0[i] as f64 - exp).abs() <= 1e-4 && (got1[i] as f64 - exp).abs() <= 1e-4,
                "BYOK + AllReduce mismatch at {i}: got=({}, {}), exp={exp}",
                got0[i],
                got1[i]
            );
        }

        for id in [ba0, bb0, bo0, ba1, bb1, bo1] {
            collective.free(id).unwrap();
        }
    }

    #[test]
    fn plan_work_for_kernel_calibrates_theorems() {
        let collective = match Collective::open(2) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Skipping BYOK planner test (no GPU): {e}");
                return;
            }
        };

        let n = 4096usize;
        let ba0 = collective.alloc(0, n as u64).unwrap();
        let bb0 = collective.alloc(0, n as u64).unwrap();
        let bo0 = collective.alloc(0, n as u64).unwrap();
        let ba1 = collective.alloc(1, n as u64).unwrap();
        let bb1 = collective.alloc(1, n as u64).unwrap();
        let bo1 = collective.alloc(1, n as u64).unwrap();
        let zeros = vec![1.0f32; n];
        for id in [ba0, bb0, ba1, bb1] {
            collective.write(id, &zeros).unwrap();
        }
        let mut params = [0u8; 16];
        params[0..4].copy_from_slice(&2.0f32.to_le_bytes());
        params[4..8].copy_from_slice(&(n as u32).to_le_bytes());

        let kernel = ClusterKernel::builder("saxpy_prof")
            .on_nvidia_ptx(BYOK_TEST_SAXPY_PTX, "hc4x_ptx_saxpy")
            .fallback_wgsl(BYOK_TEST_SAXPY_WGSL, "main")
            .build()
            .unwrap();
        let b0 = [ba0, bb0, bo0];
        let b1 = [ba1, bb1, bo1];
        let grid = [(n as u32).div_ceil(256), 1, 1];
        let spec = WorkloadSpec::new(
            128,
            2.0 * n as f64,
            3 * (n * 4) as u64,
            (n * 4) as u64,
        );
        let (profiles, _targets) = collective
            .profile_kernel_profiles(&kernel, &[&b0, &b1], &params, grid, 2.0 * n as f64)
            .unwrap();
        assert!(profiles[0].compute_gflops > 0.0 && profiles[1].compute_gflops > 0.0);

        let (plan, _t2) = collective
            .plan_work_for_kernel(&kernel, &[&b0, &b1], &params, grid, 2.0 * n as f64, &spec)
            .unwrap();
        assert!(!plan.active_ranks.is_empty());
        let sum_units: u64 = plan.allocations.iter().map(|a| a.units).sum();
        assert_eq!(sum_units, spec.total_units);

        for id in [ba0, bb0, bo0, ba1, bb1, bo1] {
            collective.free(id).unwrap();
        }
    }
}
