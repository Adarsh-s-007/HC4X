# Copyright 2026 Abhinav Chinnala (chinnala.abhinav5@gmail.com)
# SPDX-License-Identifier: Apache-2.0

"""Live GPU test for polymorphic BYOK ClusterKernel + collective AllReduce."""

import struct
import unittest

from hc4py import ClusterKernel, Collective, KernelTarget

SAXPY_PTX = """.version 7.0
.target sm_70
.address_size 64
.visible .entry hc4x_ptx_saxpy(
    .param .u64 ptr_a,
    .param .u64 ptr_b,
    .param .u64 ptr_out,
    .param .u64 ptr_params
)
{
    .reg .pred %p<2>;
    .reg .f32 %f<5>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<11>;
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
"""

SAXPY_WGSL = """struct Params {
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
"""


class ByokKernelTest(unittest.TestCase):
    def test_cluster_kernel_and_allreduce_live(self) -> None:
        n = 512
        alpha = 2.5
        a0 = [i * 0.25 + 1.0 for i in range(n)]
        b0 = [i * 0.5 - 3.0 for i in range(n)]
        a1 = [i * 0.125 - 2.0 for i in range(n)]
        b1 = [i * 0.75 + 4.0 for i in range(n)]
        params = struct.pack("<fIII", alpha, n, 0, 0)
        grid = ((n + 255) // 256, 1, 1)

        kernel = (
            ClusterKernel("saxpy_py")
            .on_nvidia_ptx(SAXPY_PTX, "hc4x_ptx_saxpy")
            .cuda_block_dim(256, 1, 1)
            .fallback_wgsl(SAXPY_WGSL, "main")
        )

        with Collective(2) as coll:
            ba0 = coll.allocate(0, n)
            bb0 = coll.allocate(0, n)
            bo0 = coll.allocate(0, n)
            ba1 = coll.allocate(1, n)
            bb1 = coll.allocate(1, n)
            bo1 = coll.allocate(1, n)
            try:
                ba0.write(a0)
                bb0.write(b0)
                ba1.write(a1)
                bb1.write(b1)

                t0 = coll.execute_kernel(0, kernel, [ba0, bb0, bo0], params, grid)
                t1 = coll.execute_kernel(1, kernel, [ba1, bb1, bo1], params, grid)
                self.assertIn(t0, (KernelTarget.CUDA_PTX, KernelTarget.VULKAN_SPIRV, KernelTarget.PORTABLE_WGSL))
                self.assertEqual(t0, t1)

                coll.allreduce_sum([bo0, bo1])
                r0 = bo0.read_list()
                r1 = bo1.read_list()
                for i in range(n):
                    exp = (a0[i] * alpha + b0[i]) + (a1[i] * alpha + b1[i])
                    self.assertAlmostEqual(r0[i], exp, delta=1e-3)
                    self.assertAlmostEqual(r1[i], exp, delta=1e-3)
            finally:
                for buf in (ba0, bb0, bo0, ba1, bb1, bo1):
                    buf.close()


if __name__ == "__main__":
    unittest.main()
