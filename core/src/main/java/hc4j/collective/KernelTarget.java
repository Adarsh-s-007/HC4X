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

package hc4j.collective;

/**
 * Execution target chosen for a polymorphic {@link ClusterKernel} on a collective rank.
 */
public enum KernelTarget {
    /** Zero-copy NVIDIA CUDA PTX imported from Vulkan external memory. */
    CUDA_PTX(0),
    /** Raw SPIR-V compute shader executed directly on a Vulkan rank. */
    VULKAN_SPIRV(1),
    /** Portable WGSL compute shader executed on any Vulkan or WebGPU rank. */
    PORTABLE_WGSL(2);

    private final int code;

    KernelTarget(int code) {
        this.code = code;
    }

    /**
     * Returns the stable C-ABI code matching {@code HC4X_KERNEL_TARGET_*}.
     *
     * @return numeric target code
     */
    public int code() {
        return code;
    }

    /**
     * Decodes a numeric C-ABI target code into a {@link KernelTarget}.
     *
     * @param code numeric target code returned by native execution
     * @return matching target enum constant
     * @throws IllegalArgumentException if {@code code} is unrecognized
     */
    public static KernelTarget fromCode(int code) {
        return switch (code) {
            case 0 -> CUDA_PTX;
            case 1 -> VULKAN_SPIRV;
            case 2 -> PORTABLE_WGSL;
            default -> throw new IllegalArgumentException("Unknown KernelTarget code: " + code);
        };
    }
}
