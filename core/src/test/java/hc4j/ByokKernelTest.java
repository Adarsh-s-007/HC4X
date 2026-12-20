/*
 * Copyright © 2026 Abhinav Chinnala (chinnala.abhinav5@gmail.com)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package hc4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import hc4j.collective.ClusterKernel;
import hc4j.collective.Collective;
import hc4j.collective.CollectiveBuffer;
import hc4j.collective.KernelTarget;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import org.junit.jupiter.api.Test;

class ByokKernelTest {

    private static final String SAXPY_PTX = """
            .version 7.0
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
            """;

    private static final String SAXPY_WGSL = """
            struct Params {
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
            """;

    @Test
    void clusterKernelBuilderValidation() {
        assertThrows(IllegalArgumentException.class, () -> ClusterKernel.builder(" "));
        assertThrows(IllegalStateException.class, () -> ClusterKernel.builder("empty").build());
        assertThrows(IllegalArgumentException.class, () ->
                ClusterKernel.builder("bad").cudaBlockDim(0, 1, 1));
        assertThrows(IllegalArgumentException.class, () ->
                ClusterKernel.builder("too_large").cudaBlockDim(1024, 2, 1));

        ClusterKernel kernel = ClusterKernel.builder("saxpy")
                .onNvidiaPtx(SAXPY_PTX, "hc4x_ptx_saxpy")
                .cudaBlockDim(256, 1, 1)
                .fallbackWgsl(SAXPY_WGSL, "main")
                .build();
        assertEquals("saxpy", kernel.name());
        assertEquals(KernelTarget.CUDA_PTX, KernelTarget.fromCode(0));
        assertEquals(KernelTarget.VULKAN_SPIRV, KernelTarget.fromCode(1));
        assertEquals(KernelTarget.PORTABLE_WGSL, KernelTarget.fromCode(2));
    }

    @Test
    void dispatchWgslExecuteKernelAndAllReduceEndToEnd() {
        int n = 512;
        float alpha = 2.5f;
        float[] a0 = new float[n];
        float[] b0 = new float[n];
        float[] a1 = new float[n];
        float[] b1 = new float[n];
        for (int i = 0; i < n; i++) {
            a0[i] = i * 0.25f + 1.0f;
            b0[i] = i * 0.5f - 3.0f;
            a1[i] = i * 0.125f - 2.0f;
            b1[i] = i * 0.75f + 4.0f;
        }
        byte[] params = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
                .putFloat(alpha)
                .putInt(n)
                .putInt(0)
                .putInt(0)
                .array();
        int gx = (n + 255) / 256;

        ClusterKernel kernel = ClusterKernel.builder("saxpy_byok")
                .onNvidiaPtx(SAXPY_PTX, "hc4x_ptx_saxpy")
                .cudaBlockDim(256, 1, 1)
                .fallbackWgsl(SAXPY_WGSL, "main")
                .build();

        try (Collective coll = Collective.open(2);
             CollectiveBuffer ba0 = coll.allocate(0, n);
             CollectiveBuffer bb0 = coll.allocate(0, n);
             CollectiveBuffer bo0 = coll.allocate(0, n);
             CollectiveBuffer ba1 = coll.allocate(1, n);
             CollectiveBuffer bb1 = coll.allocate(1, n);
             CollectiveBuffer bo1 = coll.allocate(1, n)) {
            ba0.write(a0);
            bb0.write(b0);
            ba1.write(a1);
            bb1.write(b1);

            coll.dispatchWgsl(0, SAXPY_WGSL, "main", List.of(ba0, bb0, bo0), params, gx, 1, 1);
            float[] wgslOut = bo0.read();
            for (int i = 0; i < n; i++) {
                float exp = a0[i] * alpha + b0[i];
                assertTrue(Math.abs(wgslOut[i] - exp) <= 1e-4f, "WGSL mismatch at " + i);
            }

            KernelTarget t0 = coll.executeKernel(0, kernel, List.of(ba0, bb0, bo0), params, gx, 1, 1);
            KernelTarget t1 = coll.executeKernel(1, kernel, List.of(ba1, bb1, bo1), params, gx, 1, 1);
            assertEquals(t0, t1);

            coll.allReduceSum(bo0, bo1);
            float[] r0 = bo0.read();
            float[] r1 = bo1.read();
            for (int i = 0; i < n; i++) {
                float exp = (a0[i] * alpha + b0[i]) + (a1[i] * alpha + b1[i]);
                assertTrue(Math.abs(r0[i] - exp) <= 1e-3f && Math.abs(r1[i] - exp) <= 1e-3f,
                        "BYOK + AllReduce mismatch at " + i);
            }
        }
    }
}
