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
 * Parameter-passing convention for raw SPIR-V compute shaders dispatched on a collective rank.
 */
public enum SpirvParamMode {
    /** Uniform buffer bound at {@code @binding(bufferCount)}, matching the WGSL BYOK convention. */
    UNIFORM_BINDING(0),
    /** Push constants passed via {@code vkCmdPushConstants} (up to 128 bytes). */
    PUSH_CONSTANTS(1);

    private final int code;

    SpirvParamMode(int code) {
        this.code = code;
    }

    /**
     * Returns the stable C-ABI code matching {@code HC4X_SPIRV_PARAM_*}.
     *
     * @return numeric parameter mode code
     */
    public int code() {
        return code;
    }
}
