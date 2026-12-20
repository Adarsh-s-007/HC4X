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

import java.util.Objects;

/**
 * Polymorphic Bring-Your-Own-Kernel descriptor bundling optional vendor-specialized binaries
 * (NVIDIA CUDA PTX and raw Vulkan SPIR-V) alongside a portable WGSL fallback.
 */
public final class ClusterKernel {

    private final String name;
    private final String ptxSource;
    private final String ptxEntry;
    private final int[] spirvWords;
    private final String spirvEntry;
    private final SpirvParamMode spirvParamMode;
    private final String wgslSource;
    private final String wgslEntry;
    private final int cudaBlockX;
    private final int cudaBlockY;
    private final int cudaBlockZ;

    private ClusterKernel(Builder b) {
        this.name = b.name;
        this.ptxSource = b.ptxSource;
        this.ptxEntry = b.ptxEntry;
        this.spirvWords = b.spirvWords == null ? null : b.spirvWords.clone();
        this.spirvEntry = b.spirvEntry;
        this.spirvParamMode = b.spirvParamMode;
        this.wgslSource = b.wgslSource;
        this.wgslEntry = b.wgslEntry;
        this.cudaBlockX = b.cudaBlockX;
        this.cudaBlockY = b.cudaBlockY;
        this.cudaBlockZ = b.cudaBlockZ;
    }

    /**
     * Starts building a named polymorphic {@link ClusterKernel}.
     *
     * @param name human-readable kernel identifier
     * @return new fluent builder
     */
    public static Builder builder(String name) {
        return new Builder(name);
    }

    /** @return kernel name */
    public String name() {
        return name;
    }

    /** @return NVIDIA PTX source text, or {@code null} if not attached */
    public String ptxSource() {
        return ptxSource;
    }

    /** @return NVIDIA PTX entry symbol, or {@code null} if not attached */
    public String ptxEntry() {
        return ptxEntry;
    }

    /** @return defensive copy of raw SPIR-V words, or {@code null} if not attached */
    public int[] spirvWords() {
        return spirvWords == null ? null : spirvWords.clone();
    }

    /** @return raw SPIR-V entry symbol, or {@code null} if not attached */
    public String spirvEntry() {
        return spirvEntry;
    }

    /** @return SPIR-V parameter-passing convention */
    public SpirvParamMode spirvParamMode() {
        return spirvParamMode;
    }

    /** @return portable WGSL source text, or {@code null} if not attached */
    public String wgslSource() {
        return wgslSource;
    }

    /** @return portable WGSL entry symbol, or {@code null} if not attached */
    public String wgslEntry() {
        return wgslEntry;
    }

    /** @return CUDA thread-block X dimension */
    public int cudaBlockX() {
        return cudaBlockX;
    }

    /** @return CUDA thread-block Y dimension */
    public int cudaBlockY() {
        return cudaBlockY;
    }

    /** @return CUDA thread-block Z dimension */
    public int cudaBlockZ() {
        return cudaBlockZ;
    }

    /**
     * Fluent builder for {@link ClusterKernel}.
     */
    public static final class Builder {
        private final String name;
        private String ptxSource;
        private String ptxEntry;
        private int[] spirvWords;
        private String spirvEntry;
        private SpirvParamMode spirvParamMode = SpirvParamMode.UNIFORM_BINDING;
        private String wgslSource;
        private String wgslEntry;
        private int cudaBlockX = 256;
        private int cudaBlockY = 1;
        private int cudaBlockZ = 1;

        private Builder(String name) {
            if (name == null || name.isBlank()) {
                throw new IllegalArgumentException("ClusterKernel name must not be blank");
            }
            this.name = name;
        }

        /**
         * Attaches an NVIDIA CUDA PTX kernel source and entry symbol.
         *
         * @param ptxSource PTX source text
         * @param entryPoint kernel entry symbol name
         * @return this builder
         */
        public Builder onNvidiaPtx(String ptxSource, String entryPoint) {
            if (ptxSource == null || ptxSource.isBlank()) {
                throw new IllegalArgumentException("ptxSource must not be blank");
            }
            if (entryPoint == null || entryPoint.isBlank()) {
                throw new IllegalArgumentException("ptx entryPoint must not be blank");
            }
            this.ptxSource = ptxSource;
            this.ptxEntry = entryPoint;
            return this;
        }

        /**
         * Overrides CUDA thread-block dimensions (default {@code 256, 1, 1}).
         *
         * @param x block X dimension
         * @param y block Y dimension
         * @param z block Z dimension
         * @return this builder
         */
        public Builder cudaBlockDim(int x, int y, int z) {
            long total = (long) x * y * z;
            if (x <= 0 || y <= 0 || z <= 0 || total > 1024L) {
                throw new IllegalArgumentException(
                        "cudaBlockDim must be positive with total threads <= 1024, got (" + x + ", " + y + ", " + z + ")");
            }
            this.cudaBlockX = x;
            this.cudaBlockY = y;
            this.cudaBlockZ = z;
            return this;
        }

        /**
         * Attaches a raw SPIR-V compute shader binary, entry symbol, and parameter convention.
         *
         * @param spirvWords raw 32-bit SPIR-V words
         * @param entryPoint shader entry symbol name
         * @param mode parameter-passing convention
         * @return this builder
         */
        public Builder onVulkanSpirv(int[] spirvWords, String entryPoint, SpirvParamMode mode) {
            if (spirvWords == null || spirvWords.length == 0) {
                throw new IllegalArgumentException("spirvWords must be non-null and non-empty");
            }
            if (entryPoint == null || entryPoint.isBlank()) {
                throw new IllegalArgumentException("spirv entryPoint must not be blank");
            }
            this.spirvWords = spirvWords.clone();
            this.spirvEntry = entryPoint;
            this.spirvParamMode = Objects.requireNonNull(mode, "mode must not be null");
            return this;
        }

        /**
         * Attaches a portable WGSL compute shader fallback.
         *
         * @param wgslSource WGSL source text
         * @param entryPoint shader entry symbol name
         * @return this builder
         */
        public Builder fallbackWgsl(String wgslSource, String entryPoint) {
            if (wgslSource == null || wgslSource.isBlank()) {
                throw new IllegalArgumentException("wgslSource must not be blank");
            }
            if (entryPoint == null || entryPoint.isBlank()) {
                throw new IllegalArgumentException("wgsl entryPoint must not be blank");
            }
            this.wgslSource = wgslSource;
            this.wgslEntry = entryPoint;
            return this;
        }

        /**
         * Validates and constructs an immutable {@link ClusterKernel}.
         *
         * @return validated kernel descriptor
         * @throws IllegalStateException if no execution target was attached
         */
        public ClusterKernel build() {
            if (ptxSource == null && spirvWords == null && wgslSource == null) {
                throw new IllegalStateException(
                        "ClusterKernel requires at least one target (PTX, SPIR-V, or WGSL)");
            }
            return new ClusterKernel(this);
        }
    }
}
