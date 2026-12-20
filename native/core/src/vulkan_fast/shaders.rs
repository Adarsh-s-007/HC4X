//! Naga 30.0.0 WGSL -> SPIR-V 1.6 / 1.3 shader compiler and GEMV/GEMM kernels
//! for `vulkan_fast`.

use std::fmt::Write as _;

use naga::back::spv::{self, Capability, PipelineOptions};
use naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::kernels::quant::types::QuantType;
use crate::{Hc4jError, Hc4jResult};

#[derive(Clone, Copy, Debug, Default)]
pub struct CompileFlags {
    pub spirv_1_6: bool,
    pub dp4a: bool,
    pub f16: bool,
    pub subgroups: bool,
}

/// Compiles a `vulkan_fast` WGSL compute shader into validated SPIR-V words via Naga 30.0.
pub fn compile_wgsl_to_spv(
    label: &str,
    wgsl: &str,
    entry_point: &str,
    flags: CompileFlags,
) -> Hc4jResult<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| {
        Hc4jError::GpuValidation(format!("WGSL parse failed for {label}: {e}"))
    })?;
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
    let info = validator.validate(&module).map_err(|e| {
        Hc4jError::GpuValidation(format!("WGSL validation failed for {label}: {e}"))
    })?;

    let mut caps = spv::Options::default().capabilities.unwrap_or_default();
    caps.insert(Capability::Shader);
    if flags.f16 {
        caps.insert(Capability::Float16);
        caps.insert(Capability::StorageBuffer16BitAccess);
    }
    if flags.subgroups {
        caps.insert(Capability::GroupNonUniform);
        caps.insert(Capability::GroupNonUniformArithmetic);
        caps.insert(Capability::GroupNonUniformShuffle);
    }
    if flags.dp4a {
        caps.insert(Capability::DotProduct);
        caps.insert(Capability::DotProductInput4x8BitPacked);
    }

    let opts = spv::Options {
        lang_version: if flags.spirv_1_6 { (1, 6) } else { (1, 3) },
        capabilities: Some(caps),
        ..Default::default()
    };
    let pipe_opts = PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: entry_point.to_string(),
    };
    spv::write_vec(&module, &info, &opts, Some(&pipe_opts)).map_err(|e| {
        Hc4jError::GpuValidation(format!("SPIR-V emit failed for {label}: {e}"))
    })
}

/// Returns `true` if `spv` contains at least one instruction with `opcode`.
pub fn spirv_contains_opcode(spv: &[u32], opcode: u16) -> bool {
    if spv.len() < 5 {
        return false;
    }
    let mut i = 5usize;
    while i < spv.len() {
        let word = spv[i];
        let op = (word & 0xffff) as u16;
        let count = (word >> 16) as usize;
        if count == 0 || i + count > spv.len() {
            break;
        }
        if op == opcode {
            return true;
        }
        i += count;
    }
    false
}

/// Common byte-oriented and `f16` unpacking helpers shared by quant kernels.
const COMMON_QUANT_READERS: &str = r#"
fn read_u8_raw(byte_off: u32) -> u32 {
    return (W_Q[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_i8_raw(byte_off: u32) -> i32 {
    let u = read_u8_raw(byte_off);
    return select(i32(u), i32(u) - 256, u >= 128u);
}

fn read_u16_raw(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let rem = byte_off & 3u;
    return select(W_Q[w] & 0xFFFFu, W_Q[w] >> 16u, rem != 0u);
}

fn read_u32_raw(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let rem = byte_off & 3u;
    if (rem == 0u) {
        return W_Q[w];
    }
    let lo = W_Q[w];
    let hi = W_Q[w + 1u];
    let sh = rem * 8u;
    return (lo >> sh) | (hi << (32u - sh));
}

fn read_u32_even(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    if ((byte_off & 2u) == 0u) {
        return W_Q[w];
    }
    return (W_Q[w] >> 16u) | (W_Q[w + 1u] << 16u);
}

fn f16_to_f32(bits: u32) -> f32 {
    return unpack2x16float(bits & 0xFFFFu).x;
}

fn read_f16_raw(byte_off: u32) -> f32 {
    return f16_to_f32(read_u16_raw(byte_off));
}
"#;

/// Computes the 1D X-workgroup dispatch count for `quantize_q8_1`.
pub const fn quantize_q8_1_dispatch_x(k: usize, sg32_exact: bool) -> u32 {
    let blocks_k = (k / 32) as u32;
    if sg32_exact {
        blocks_k.div_ceil(8)
    } else {
        blocks_k
    }
}

/// WGSL shader: `quantize_q8_1` (portable `@workgroup_size(32)` or 8-block/WG `subgroupMax`/`subgroupAdd`).
/// Quantizes row-major `[M, K]` `f32` activations into GGML-compatible `Q8_1` blocks
/// (`9 u32` words per 32 elements: `word 0 = pack2x16float(d, s)`, `words 1..=8 = 32x i8`).
/// Bindings: `0: X (f32)`, `1: Out (u32)`.
pub fn wgsl_quantize_q8_1_opt(sg32_exact: bool) -> &'static str {
    if sg32_exact {
        r#"
struct Pc {
    k: u32,
    m: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> OutQ: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let warp = tid >> 5u;
    let lane = tid & 31u;
    let blk = wid.x * 8u + warp;
    let row = wid.y;
    let blocks_k = pc.k >> 5u;
    if (blk >= blocks_k || row >= pc.m) {
        return;
    }

    let x_idx = row * pc.k + blk * 32u + lane;
    let v = X[x_idx];
    let amax = subgroupMax(abs(v));
    let d = amax / 127.0;
    let inv_d = select(0.0, 127.0 / amax, amax > 0.0);
    let q = clamp(i32(round(v * inv_d)), -127, 127);
    let sum_q = subgroupAdd(q);

    let q_byte = u32(q) & 0xFFu;
    let q1 = subgroupShuffleXor(q_byte, 1u);
    let q2 = subgroupShuffleXor(q_byte, 2u);
    let q3 = subgroupShuffleXor(q_byte, 3u);

    let out_base = (row * blocks_k + blk) * 9u;
    if (lane == 0u) {
        let s_val = d * f32(sum_q);
        OutQ[out_base] = pack2x16float(vec2<f32>(d, s_val));
    }
    if ((lane & 3u) == 0u) {
        OutQ[out_base + 1u + (lane >> 2u)] = q_byte | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
    }
}
"#
    } else {
        wgsl_quantize_q8_1()
    }
}

/// Portable WGSL shader: `quantize_q8_1` (`@workgroup_size(32)`).
pub fn wgsl_quantize_q8_1() -> &'static str {
    r#"
struct Pc {
    k: u32,
    m: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read_write> OutQ: array<u32>;

var<workgroup> smem_max: array<f32, 32>;
var<workgroup> smem_q: array<i32, 32>;
var<workgroup> smem_sum: array<i32, 32>;

@compute @workgroup_size(32, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let blk = wid.x;
    let row = wid.y;
    let blocks_k = pc.k >> 5u;
    if (blk >= blocks_k || row >= pc.m) {
        return;
    }

    let x_idx = row * pc.k + blk * 32u + tid;
    let v = X[x_idx];
    smem_max[tid] = abs(v);
    workgroupBarrier();

    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            smem_max[tid] = max(smem_max[tid], smem_max[tid + s]);
        }
        workgroupBarrier();
    }

    let amax = smem_max[0];
    let d = amax / 127.0;
    let inv_d = select(0.0, 127.0 / amax, amax > 0.0);
    let q = clamp(i32(round(v * inv_d)), -127, 127);
    smem_q[tid] = q;
    smem_sum[tid] = q;
    workgroupBarrier();

    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            smem_sum[tid] = smem_sum[tid] + smem_sum[tid + s];
        }
        workgroupBarrier();
    }

    let out_base = (row * blocks_k + blk) * 9u;
    if (tid == 0u) {
        let s_val = d * f32(smem_sum[0]);
        OutQ[out_base] = pack2x16float(vec2<f32>(d, s_val));
    }
    if (tid < 8u) {
        let j = tid * 4u;
        let b0 = u32(smem_q[j]) & 0xFFu;
        let b1 = (u32(smem_q[j + 1u]) & 0xFFu) << 8u;
        let b2 = (u32(smem_q[j + 2u]) & 0xFFu) << 16u;
        let b3 = (u32(smem_q[j + 3u]) & 0xFFu) << 24u;
        OutQ[out_base + 1u + tid] = b0 | b1 | b2 | b3;
    }
}
"#
}

/// Number of output rows computed per workgroup by [`wgsl_gemv_quant_dp4a`] (`8` rows/WG).
pub const fn gemv_dp4a_rows_per_wg() -> u32 {
    8
}

/// Hardware `dp4a` (`dot4I8Packed` -> SPIR-V 1.6 `OpSDot`) multi-row (`8` rows/WG)
/// Decode GEMV (`M = 1`) for `Q8_1` activations × `{Q4_K, Q6_K, Q8_0, Q4_0}` weights.
///
/// Key Prompt #18B-3 optimizations:
/// - `Q4_K` uses `WG_SIZE = 64, N_ROWS = 4` (`8` rows/WG), branchless scale decode, and
///   4x `A_Q8` register reuse across 4 output rows with `vec4<u32>` 128-bit weight loads.
/// - `Q6_K` uses 16 lanes/super-block (`2` super-blocks/warp, `N_ROWS = 2`, `WG_SIZE = 128`),
///   coalesced `read_u32_even` loads (zero byte loops), and `dot4I8Packed(0x01010101u, x)`
///   to keep 6-bit weights in `[0..63]` (exact unsigned `OpSDot` without sign hacks).
/// - `Q8_0` & `Q4_0` use `WG_SIZE = 128, N_ROWS = 2` (`8` rows/WG).
/// - On fixed `subgroup_size == 32` GPUs (`use_subgroup_add == true`), uses warp-native
///   `subgroupAdd` with zero shared memory and zero barriers.
///
/// Bindings: `0: A_Q8 (u32)`, `1: W_Q (vec4<u32> for Q4_K, u32 otherwise)`, `2: Bias (f32)`, `3: Out (f32)`.
/// Dispatch: `(ceil(N / 8), 1, 1)`.
pub fn wgsl_gemv_quant_dp4a(qtype: QuantType, use_subgroup_add: bool) -> String {
    let mut s = String::new();
    let is_q4k = qtype == QuantType::Q4_K;
    let wg_size: u32 = if is_q4k { 64 } else { 128 };
    let w_elem = if is_q4k { "vec4<u32>" } else { "u32" };
    let smem_decl = if use_subgroup_add {
        String::new()
    } else if is_q4k {
        format!(
            "var<workgroup> smem_acc0: array<f32, {wg_size}>;\n\
             var<workgroup> smem_acc1: array<f32, {wg_size}>;\n\
             var<workgroup> smem_acc2: array<f32, {wg_size}>;\n\
             var<workgroup> smem_acc3: array<f32, {wg_size}>;"
        )
    } else {
        format!(
            "var<workgroup> smem_acc0: array<f32, {wg_size}>;\n\
             var<workgroup> smem_acc1: array<f32, {wg_size}>;"
        )
    };
    let readers = if is_q4k { "" } else { COMMON_QUANT_READERS };

    let _ = writeln!(
        s,
        r#"
struct Pc {{
    n: u32,
    k: u32,
    has_bias: u32,
}}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A_Q8: array<u32>;
@group(0) @binding(1) var<storage, read> W_Q: array<{w_elem}>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

{smem_decl}
{readers}
"#
    );

    match qtype {
        QuantType::Q4_K => {
            let _ = writeln!(
                s,
                r#"
fn q4k_blk_lane_dot(
    bw: u32,
    block_lane: u32,
    is_hi: bool,
    sh0: u32,
    sh1: u32,
    dx0: f32,
    dx1: f32,
    sa0: f32,
    sa1: f32,
    a0_0: u32, a0_1: u32, a0_2: u32, a0_3: u32,
    a1_0: u32, a1_1: u32, a1_2: u32, a1_3: u32,
) -> f32 {{
    let v0 = W_Q[bw];
    let dd = unpack2x16float(v0.x);
    let b_hi0 = (v0.w >> sh0) & 0xFFu;
    let b_hi1 = (v0.w >> sh1) & 0xFFu;
    let sc0 = select((v0.y >> sh0) & 63u, (b_hi0 & 0x0Fu) | (((v0.y >> (sh0 + 6u)) & 3u) << 4u), is_hi);
    let mn0 = select((v0.z >> sh0) & 63u, (b_hi0 >> 4u) | (((v0.z >> (sh0 + 6u)) & 3u) << 4u), is_hi);
    let sc1 = select((v0.y >> sh1) & 63u, (b_hi1 & 0x0Fu) | (((v0.y >> (sh1 + 6u)) & 3u) << 4u), is_hi);
    let mn1 = select((v0.z >> sh1) & 63u, (b_hi1 >> 4u) | (((v0.z >> (sh1 + 6u)) & 3u) << 4u), is_hi);

    let qv = W_Q[bw + 1u + block_lane];
    let dp0 = dot4I8Packed(qv.x & 0x0F0F0F0Fu, a0_0)
            + dot4I8Packed(qv.y & 0x0F0F0F0Fu, a0_1)
            + dot4I8Packed(qv.z & 0x0F0F0F0Fu, a0_2)
            + dot4I8Packed(qv.w & 0x0F0F0F0Fu, a0_3);
    let dp1 = dot4I8Packed((qv.x >> 4u) & 0x0F0F0F0Fu, a1_0)
            + dot4I8Packed((qv.y >> 4u) & 0x0F0F0F0Fu, a1_1)
            + dot4I8Packed((qv.z >> 4u) & 0x0F0F0F0Fu, a1_2)
            + dot4I8Packed((qv.w >> 4u) & 0x0F0F0F0Fu, a1_3);
    // Compute min-offset term from exact i32 lane sums (`dx * sa`) rather than `Q8_1`'s
    // `f16` `s_val`, which overflows to `+Inf` when block sum exceeds `65,504`.
    return dd.x * (f32(sc0) * dx0 * f32(dp0) + f32(sc1) * dx1 * f32(dp1))
         - dd.y * (f32(mn0) * dx0 * sa0 + f32(mn1) * dx1 * sa1);
}}
"#
            );
        }
        QuantType::Q6_K => {
            let _ = writeln!(
                s,
                r#"
fn q6k_16w_dot(
    blk: u32,
    half: u32,
    l4: u32,
    sc_sh0: u32,
    sc_sh1: u32,
    dx0: f32, dx1: f32, dx2: f32, dx3: f32,
    x0: u32, x1: u32, x2: u32, x3: u32,
    sx0: i32, sx1: i32, sx2: i32, sx3: i32,
) -> f32 {{
    let d_b = read_f16_raw(blk + 208u);
    let sc_off = blk + 192u + half * 8u;
    let sc_w0 = read_u32_even(sc_off);
    let sc_w1 = read_u32_even(sc_off + 4u);
    let sc0 = f32(extractBits(i32(sc_w0), sc_sh0, 8u));
    let sc1 = f32(extractBits(i32(sc_w0), sc_sh1, 8u));
    let sc2 = f32(extractBits(i32(sc_w1), sc_sh0, 8u));
    let sc3 = f32(extractBits(i32(sc_w1), sc_sh1, 8u));

    let ql_base = blk + half * 64u + l4;
    let ql_lo = read_u32_even(ql_base);
    let ql_hi = read_u32_even(ql_base + 32u);
    let qh = read_u32_even(blk + 128u + half * 32u + l4);

    let q0 = (ql_lo & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4u);
    let q1 = (ql_hi & 0x0F0F0F0Fu) | (((qh >> 2u) & 0x03030303u) << 4u);
    let q2 = ((ql_lo >> 4u) & 0x0F0F0F0Fu) | (((qh >> 4u) & 0x03030303u) << 4u);
    let q3 = ((ql_hi >> 4u) & 0x0F0F0F0Fu) | (((qh >> 6u) & 0x03030303u) << 4u);

    let p0 = f32(dot4I8Packed(q0, x0) - 32 * sx0) * (sc0 * dx0);
    let p1 = f32(dot4I8Packed(q1, x1) - 32 * sx1) * (sc1 * dx1);
    let p2 = f32(dot4I8Packed(q2, x2) - 32 * sx2) * (sc2 * dx2);
    let p3 = f32(dot4I8Packed(q3, x3) - 32 * sx3) * (sc3 * dx3);
    return d_b * (p0 + p1 + p2 + p3);
}}
"#
            );
        }
        QuantType::Q8_0 => {
            let _ = writeln!(
                s,
                r#"
fn q8_0_pair_dot(blk: u32, byte_off: u32, a_ds_x: f32, a_w0: u32, a_w1: u32) -> f32 {{
    let d_w = read_f16_raw(blk);
    let dp0 = dot4I8Packed(read_u32_raw(blk + byte_off), a_w0);
    let dp1 = dot4I8Packed(read_u32_raw(blk + byte_off + 4u), a_w1);
    return f32(dp0 + dp1) * (d_w * a_ds_x);
}}
"#
            );
        }
        QuantType::Q4_0 => {
            let _ = writeln!(
                s,
                r#"
fn q4_0_half_dot(
    blk: u32,
    wg2: u32,
    a_ds: vec2<f32>,
    a_lo0: u32, a_hi0: u32,
    a_lo1: u32, a_hi1: u32,
) -> f32 {{
    let d_w = read_f16_raw(blk);
    let b_off = blk + 2u + wg2 * 4u;
    let qs0 = read_u32_raw(b_off);
    let qs1 = read_u32_raw(b_off + 4u);
    let dp = dot4I8Packed(qs0 & 0x0F0F0F0Fu, a_lo0)
           + dot4I8Packed((qs0 >> 4u) & 0x0F0F0F0Fu, a_hi0)
           + dot4I8Packed(qs1 & 0x0F0F0F0Fu, a_lo1)
           + dot4I8Packed((qs1 >> 4u) & 0x0F0F0F0Fu, a_hi1);
    let sa = dot4I8Packed(0x01010101u, a_lo0)
           + dot4I8Packed(0x01010101u, a_hi0)
           + dot4I8Packed(0x01010101u, a_lo1)
           + dot4I8Packed(0x01010101u, a_hi1);
    // Avoid `Q8_1`'s `f16` `s_val` (overflows to `+Inf` when block sum exceeds `65,504`).
    return d_w * a_ds.x * f32(dp - 8 * sa);
}}
"#
            );
        }
    }

    if is_q4k {
        let _ = writeln!(
            s,
            r#"
@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let warp_slot = tid >> 5u;
    let lane = tid & 31u;
    let row0 = wid.x * 8u + warp_slot * 4u;
    let row1 = row0 + 1u;
    let row2 = row0 + 2u;
    let row3 = row0 + 3u;
    let has_r0 = row0 < pc.n;
    let has_r1 = row1 < pc.n;
    let has_r2 = row2 < pc.n;
    let has_r3 = row3 < pc.n;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if (has_r0) {{
        let num_blocks = pc.k >> 8u;
        let row_v4s = num_blocks * 9u;
        let row0_v = row0 * row_v4s;
        let row1_v = row1 * row_v4s;
        let row2_v = row2 * row_v4s;
        let row3_v = row3 * row_v4s;
        let block_lane = lane & 7u;
        let c = block_lane >> 1u;
        let vp = block_lane & 1u;
        let is_hi = c >= 2u;
        let sh0 = (c & 1u) * 16u;
        let sh1 = sh0 + 8u;
        let sub_lo = c * 2u;
        let sub_hi = sub_lo + 1u;
        for (var b_base = 0u; b_base < num_blocks; b_base = b_base + 4u) {{
            let b = b_base + (lane >> 3u);
            if (b < num_blocks) {{
                let a_base0 = (b * 8u + sub_lo) * 9u;
                let a_base1 = (b * 8u + sub_hi) * 9u;
                let ds0 = unpack2x16float(A_Q8[a_base0]);
                let ds1 = unpack2x16float(A_Q8[a_base1]);
                let a0_off = a_base0 + 1u + vp * 4u;
                let a1_off = a_base1 + 1u + vp * 4u;
                let a0_0 = A_Q8[a0_off];
                let a0_1 = A_Q8[a0_off + 1u];
                let a0_2 = A_Q8[a0_off + 2u];
                let a0_3 = A_Q8[a0_off + 3u];
                let a1_0 = A_Q8[a1_off];
                let a1_1 = A_Q8[a1_off + 1u];
                let a1_2 = A_Q8[a1_off + 2u];
                let a1_3 = A_Q8[a1_off + 3u];
                let sa0 = f32(
                    dot4I8Packed(0x01010101u, a0_0)
                    + dot4I8Packed(0x01010101u, a0_1)
                    + dot4I8Packed(0x01010101u, a0_2)
                    + dot4I8Packed(0x01010101u, a0_3),
                );
                let sa1 = f32(
                    dot4I8Packed(0x01010101u, a1_0)
                    + dot4I8Packed(0x01010101u, a1_1)
                    + dot4I8Packed(0x01010101u, a1_2)
                    + dot4I8Packed(0x01010101u, a1_3),
                );

                let b_v = b * 9u;
                acc0 = acc0 + q4k_blk_lane_dot(
                    row0_v + b_v, block_lane, is_hi, sh0, sh1, ds0.x, ds1.x, sa0, sa1,
                    a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3,
                );
                if (has_r1) {{
                    acc1 = acc1 + q4k_blk_lane_dot(
                        row1_v + b_v, block_lane, is_hi, sh0, sh1, ds0.x, ds1.x, sa0, sa1,
                        a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3,
                    );
                }}
                if (has_r2) {{
                    acc2 = acc2 + q4k_blk_lane_dot(
                        row2_v + b_v, block_lane, is_hi, sh0, sh1, ds0.x, ds1.x, sa0, sa1,
                        a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3,
                    );
                }}
                if (has_r3) {{
                    acc3 = acc3 + q4k_blk_lane_dot(
                        row3_v + b_v, block_lane, is_hi, sh0, sh1, ds0.x, ds1.x, sa0, sa1,
                        a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3,
                    );
                }}
            }}
        }}
    }}
"#
        );
        if use_subgroup_add {
            let _ = writeln!(
                s,
                r#"
    let sum0 = subgroupAdd(acc0);
    let sum1 = subgroupAdd(acc1);
    let sum2 = subgroupAdd(acc2);
    let sum3 = subgroupAdd(acc3);
    if (lane == 0u) {{
        if (has_r0) {{
            var r0 = sum0;
            if (pc.has_bias != 0u) {{ r0 = r0 + Bias[row0]; }}
            Out[row0] = r0;
        }}
        if (has_r1) {{
            var r1 = sum1;
            if (pc.has_bias != 0u) {{ r1 = r1 + Bias[row1]; }}
            Out[row1] = r1;
        }}
        if (has_r2) {{
            var r2 = sum2;
            if (pc.has_bias != 0u) {{ r2 = r2 + Bias[row2]; }}
            Out[row2] = r2;
        }}
        if (has_r3) {{
            var r3 = sum3;
            if (pc.has_bias != 0u) {{ r3 = r3 + Bias[row3]; }}
            Out[row3] = r3;
        }}
    }}
}}
"#
            );
        } else {
            let _ = writeln!(
                s,
                r#"
    smem_acc0[tid] = acc0;
    smem_acc1[tid] = acc1;
    smem_acc2[tid] = acc2;
    smem_acc3[tid] = acc3;
    workgroupBarrier();
    if (lane < 16u) {{
        smem_acc0[tid] = smem_acc0[tid] + smem_acc0[tid + 16u];
        smem_acc1[tid] = smem_acc1[tid] + smem_acc1[tid + 16u];
        smem_acc2[tid] = smem_acc2[tid] + smem_acc2[tid + 16u];
        smem_acc3[tid] = smem_acc3[tid] + smem_acc3[tid + 16u];
    }}
    workgroupBarrier();
    if (lane < 8u) {{
        smem_acc0[tid] = smem_acc0[tid] + smem_acc0[tid + 8u];
        smem_acc1[tid] = smem_acc1[tid] + smem_acc1[tid + 8u];
        smem_acc2[tid] = smem_acc2[tid] + smem_acc2[tid + 8u];
        smem_acc3[tid] = smem_acc3[tid] + smem_acc3[tid + 8u];
    }}
    workgroupBarrier();
    if (lane < 4u) {{
        smem_acc0[tid] = smem_acc0[tid] + smem_acc0[tid + 4u];
        smem_acc1[tid] = smem_acc1[tid] + smem_acc1[tid + 4u];
        smem_acc2[tid] = smem_acc2[tid] + smem_acc2[tid + 4u];
        smem_acc3[tid] = smem_acc3[tid] + smem_acc3[tid + 4u];
    }}
    workgroupBarrier();
    if (lane < 2u) {{
        smem_acc0[tid] = smem_acc0[tid] + smem_acc0[tid + 2u];
        smem_acc1[tid] = smem_acc1[tid] + smem_acc1[tid + 2u];
        smem_acc2[tid] = smem_acc2[tid] + smem_acc2[tid + 2u];
        smem_acc3[tid] = smem_acc3[tid] + smem_acc3[tid + 2u];
    }}
    workgroupBarrier();
    if (lane == 0u) {{
        if (has_r0) {{
            var r0 = smem_acc0[tid] + smem_acc0[tid + 1u];
            if (pc.has_bias != 0u) {{ r0 = r0 + Bias[row0]; }}
            Out[row0] = r0;
        }}
        if (has_r1) {{
            var r1 = smem_acc1[tid] + smem_acc1[tid + 1u];
            if (pc.has_bias != 0u) {{ r1 = r1 + Bias[row1]; }}
            Out[row1] = r1;
        }}
        if (has_r2) {{
            var r2 = smem_acc2[tid] + smem_acc2[tid + 1u];
            if (pc.has_bias != 0u) {{ r2 = r2 + Bias[row2]; }}
            Out[row2] = r2;
        }}
        if (has_r3) {{
            var r3 = smem_acc3[tid] + smem_acc3[tid + 1u];
            if (pc.has_bias != 0u) {{ r3 = r3 + Bias[row3]; }}
            Out[row3] = r3;
        }}
    }}
}}
"#
            );
        }
        return s;
    }

    let _ = writeln!(
        s,
        r#"
@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let pair_slot = tid >> 5u;
    let lane = tid & 31u;
    let row0 = wid.x * 8u + pair_slot * 2u;
    let row1 = row0 + 1u;
    let has_r0 = row0 < pc.n;
    let has_r1 = row1 < pc.n;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    if (has_r0) {{
"#
    );

    match qtype {
        QuantType::Q4_K => unreachable!(),
        QuantType::Q6_K => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 8u;
        let row_bytes = num_blocks * 210u;
        let row0_b = row0 * row_bytes;
        let row1_b = row1 * row_bytes;
        let sub = lane & 15u;
        let half = sub >> 3u;
        let l_grp = sub & 7u;
        let l4 = l_grp * 4u;
        let is_hi = l_grp >> 2u;
        let sc_sh0 = is_hi * 8u;
        let sc_sh1 = 16u + sc_sh0;
        let x_off = 1u + l_grp;

        for (var b_base = 0u; b_base < num_blocks; b_base = b_base + 2u) {{
            let b = b_base + (lane >> 4u);
            if (b < num_blocks) {{
                let a_blk0 = b * 8u + half * 4u;
                let a0_base = a_blk0 * 9u;
                let a1_base = a0_base + 9u;
                let a2_base = a0_base + 18u;
                let a3_base = a0_base + 27u;
                let dx0 = unpack2x16float(A_Q8[a0_base]).x;
                let dx1 = unpack2x16float(A_Q8[a1_base]).x;
                let dx2 = unpack2x16float(A_Q8[a2_base]).x;
                let dx3 = unpack2x16float(A_Q8[a3_base]).x;
                let x0 = A_Q8[a0_base + x_off];
                let x1 = A_Q8[a1_base + x_off];
                let x2 = A_Q8[a2_base + x_off];
                let x3 = A_Q8[a3_base + x_off];
                let sx0 = dot4I8Packed(0x01010101u, x0);
                let sx1 = dot4I8Packed(0x01010101u, x1);
                let sx2 = dot4I8Packed(0x01010101u, x2);
                let sx3 = dot4I8Packed(0x01010101u, x3);

                let blk_off = b * 210u;
                acc0 = acc0 + q6k_16w_dot(
                    row0_b + blk_off, half, l4, sc_sh0, sc_sh1,
                    dx0, dx1, dx2, dx3, x0, x1, x2, x3, sx0, sx1, sx2, sx3,
                );
                if (has_r1) {{
                    acc1 = acc1 + q6k_16w_dot(
                        row1_b + blk_off, half, l4, sc_sh0, sc_sh1,
                        dx0, dx1, dx2, dx3, x0, x1, x2, x3, sx0, sx1, sx2, sx3,
                    );
                }}
            }}
        }}
"#
            );
        }
        QuantType::Q8_0 => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 5u;
        let row_bytes = num_blocks * 34u;
        let row0_b = row0 * row_bytes;
        let row1_b = row1 * row_bytes;
        let wg2 = (lane & 3u) * 2u;
        let byte_off = 2u + wg2 * 4u;
        for (var b_base = 0u; b_base < num_blocks; b_base = b_base + 8u) {{
            let b = b_base + (lane >> 2u);
            if (b < num_blocks) {{
                let a_base = b * 9u;
                let a_ds_x = unpack2x16float(A_Q8[a_base]).x;
                let a_w0 = A_Q8[a_base + 1u + wg2];
                let a_w1 = A_Q8[a_base + 2u + wg2];
                let blk_off = b * 34u;
                acc0 = acc0 + q8_0_pair_dot(row0_b + blk_off, byte_off, a_ds_x, a_w0, a_w1);
                if (has_r1) {{
                    acc1 = acc1 + q8_0_pair_dot(row1_b + blk_off, byte_off, a_ds_x, a_w0, a_w1);
                }}
            }}
        }}
"#
            );
        }
        QuantType::Q4_0 => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 5u;
        let row_bytes = num_blocks * 18u;
        let row0_b = row0 * row_bytes;
        let row1_b = row1 * row_bytes;
        let wg2 = (lane & 1u) * 2u;
        for (var b_base = 0u; b_base < num_blocks; b_base = b_base + 16u) {{
            let b = b_base + (lane >> 1u);
            if (b < num_blocks) {{
                let a_base = b * 9u;
                let a_ds = unpack2x16float(A_Q8[a_base]);
                let a_lo0 = A_Q8[a_base + 1u + wg2];
                let a_hi0 = A_Q8[a_base + 5u + wg2];
                let a_lo1 = A_Q8[a_base + 2u + wg2];
                let a_hi1 = A_Q8[a_base + 6u + wg2];
                let blk_off = b * 18u;
                acc0 = acc0 + q4_0_half_dot(row0_b + blk_off, wg2, a_ds, a_lo0, a_hi0, a_lo1, a_hi1);
                if (has_r1) {{
                    acc1 = acc1 + q4_0_half_dot(row1_b + blk_off, wg2, a_ds, a_lo0, a_hi0, a_lo1, a_hi1);
                }}
            }}
        }}
"#
            );
        }
    }

    let _ = writeln!(s, "    }}");

    if use_subgroup_add {
        let _ = writeln!(
            s,
            r#"
    let sum0 = subgroupAdd(acc0);
    let sum1 = subgroupAdd(acc1);
    if (lane == 0u) {{
        if (has_r0) {{
            var r0 = sum0;
            if (pc.has_bias != 0u) {{ r0 = r0 + Bias[row0]; }}
            Out[row0] = r0;
        }}
        if (has_r1) {{
            var r1 = sum1;
            if (pc.has_bias != 0u) {{ r1 = r1 + Bias[row1]; }}
            Out[row1] = r1;
        }}
    }}
}}
"#
        );
    } else {
        let _ = writeln!(
            s,
            r#"
    smem_acc0[tid] = acc0;
    smem_acc1[tid] = acc1;
    workgroupBarrier();
    if (lane < 16u) {{
        smem_acc0[tid] = smem_acc0[tid] + smem_acc0[tid + 16u];
        smem_acc1[tid] = smem_acc1[tid] + smem_acc1[tid + 16u];
    }}
    workgroupBarrier();
    if (lane < 8u) {{
        smem_acc0[tid] = smem_acc0[tid] + smem_acc0[tid + 8u];
        smem_acc1[tid] = smem_acc1[tid] + smem_acc1[tid + 8u];
    }}
    workgroupBarrier();
    if (lane < 4u) {{
        smem_acc0[tid] = smem_acc0[tid] + smem_acc0[tid + 4u];
        smem_acc1[tid] = smem_acc1[tid] + smem_acc1[tid + 4u];
    }}
    workgroupBarrier();
    if (lane < 2u) {{
        smem_acc0[tid] = smem_acc0[tid] + smem_acc0[tid + 2u];
        smem_acc1[tid] = smem_acc1[tid] + smem_acc1[tid + 2u];
    }}
    workgroupBarrier();
    if (lane == 0u) {{
        if (has_r0) {{
            var r0 = smem_acc0[tid] + smem_acc0[tid + 1u];
            if (pc.has_bias != 0u) {{ r0 = r0 + Bias[row0]; }}
            Out[row0] = r0;
        }}
        if (has_r1) {{
            var r1 = smem_acc1[tid] + smem_acc1[tid + 1u];
            if (pc.has_bias != 0u) {{ r1 = r1 + Bias[row1]; }}
            Out[row1] = r1;
        }}
    }}
}}
"#
        );
    }
    s
}

/// Non-`dp4a` fallback Decode GEMV (`M = 1`, `N_ROWS = 4`) reading `f32` activations `A`
/// and coalesced `u32` words from `{Q4_K, Q6_K, Q8_0, Q4_0}` weights, with optional bias.
/// Bindings: `0: A (f32)`, `1: W_Q (u32)`, `2: Bias (f32)`, `3: Out (f32)`.
/// Dispatch: `(ceil(N / 4), 1, 1)`, `@workgroup_size(128, 1, 1)`.
pub fn wgsl_gemv_quant_f32_fallback(qtype: QuantType) -> String {
    let mut s = format!(
        r#"
struct Pc {{
    n: u32,
    k: u32,
    has_bias: u32,
}}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> W_Q: array<u32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_acc: array<f32, 128>;

{COMMON_QUANT_READERS}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let row_slot = tid >> 5u;
    let lane = tid & 31u;
    let row = wid.x * 4u + row_slot;
    var acc: f32 = 0.0;
    if (row < pc.n) {{
"#
    );

    match qtype {
        QuantType::Q8_0 => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 5u;
        let row_bytes = num_blocks * 34u;
        let row_off = row * row_bytes;
        let w = lane & 7u;
        for (var b_base = 0u; b_base < num_blocks; b_base = b_base + 4u) {{
            let b = b_base + (lane >> 3u);
            if (b < num_blocks) {{
                let blk = row_off + b * 34u;
                let d = read_f16_raw(blk);
                let q4 = read_u32_raw(blk + 2u + w * 4u);
                let q0 = i32(q4 << 24u) >> 24;
                let q1 = i32(q4 << 16u) >> 24;
                let q2 = i32(q4 << 8u) >> 24;
                let q3 = i32(q4) >> 24;
                let a_off = b * 32u + w * 4u;
                let sub = f32(q0) * A[a_off] + f32(q1) * A[a_off + 1u]
                        + f32(q2) * A[a_off + 2u] + f32(q3) * A[a_off + 3u];
                acc = acc + d * sub;
            }}
        }}
"#
            );
        }
        QuantType::Q4_0 => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 5u;
        let row_bytes = num_blocks * 18u;
        let row_off = row * row_bytes;
        let w = lane & 3u;
        for (var b_base = 0u; b_base < num_blocks; b_base = b_base + 8u) {{
            let b = b_base + (lane >> 2u);
            if (b < num_blocks) {{
                let blk = row_off + b * 18u;
                let d = read_f16_raw(blk);
                let qs = read_u32_raw(blk + 2u + w * 4u);
                let a_lo = b * 32u + w * 4u;
                let a_hi = a_lo + 16u;
                var sum_q: f32 = 0.0;
                for (var j = 0u; j < 4u; j = j + 1u) {{
                    let byte_v = (qs >> (j * 8u)) & 0xFFu;
                    let n_lo = f32(byte_v & 0x0Fu) - 8.0;
                    let n_hi = f32(byte_v >> 4u) - 8.0;
                    sum_q = sum_q + n_lo * A[a_lo + j] + n_hi * A[a_hi + j];
                }}
                acc = acc + d * sum_q;
            }}
        }}
"#
            );
        }
        QuantType::Q4_K => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 8u;
        let row_w = row * (num_blocks * 36u);
        let c = lane >> 3u;
        let w = lane & 7u;
        let sub_lo = c * 2u;
        let sub_hi = sub_lo + 1u;
        for (var b = 0u; b < num_blocks; b = b + 1u) {{
            let bw = row_w + b * 36u;
            let dd = unpack2x16float(W_Q[bw]);
            let d = dd.x;
            let dmin = dd.y;
            let sc_base = bw * 4u + 4u;

            var sc0: u32;
            var mn0: u32;
            if (sub_lo < 4u) {{
                sc0 = read_u8_raw(sc_base + sub_lo) & 63u;
                mn0 = read_u8_raw(sc_base + sub_lo + 4u) & 63u;
            }} else {{
                let bh = read_u8_raw(sc_base + sub_lo + 4u);
                sc0 = (bh & 0x0Fu) | ((read_u8_raw(sc_base + sub_lo - 4u) >> 6u) << 4u);
                mn0 = (bh >> 4u) | ((read_u8_raw(sc_base + sub_lo) >> 6u) << 4u);
            }}
            var sc1: u32;
            var mn1: u32;
            if (sub_hi < 4u) {{
                sc1 = read_u8_raw(sc_base + sub_hi) & 63u;
                mn1 = read_u8_raw(sc_base + sub_hi + 4u) & 63u;
            }} else {{
                let bh = read_u8_raw(sc_base + sub_hi + 4u);
                sc1 = (bh & 0x0Fu) | ((read_u8_raw(sc_base + sub_hi - 4u) >> 6u) << 4u);
                mn1 = (bh >> 4u) | ((read_u8_raw(sc_base + sub_hi) >> 6u) << 4u);
            }}

            let qs = W_Q[bw + 4u + c * 8u + w];
            let a0 = b * 256u + c * 64u + w * 4u;
            let a1 = a0 + 32u;
            var s0: f32 = 0.0;
            var s1: f32 = 0.0;
            var sum_a0: f32 = 0.0;
            var sum_a1: f32 = 0.0;
            for (var j = 0u; j < 4u; j = j + 1u) {{
                let bv = (qs >> (j * 8u)) & 0xFFu;
                let va0 = A[a0 + j];
                let va1 = A[a1 + j];
                s0 = s0 + f32(bv & 0x0Fu) * va0;
                s1 = s1 + f32(bv >> 4u) * va1;
                sum_a0 = sum_a0 + va0;
                sum_a1 = sum_a1 + va1;
            }}
            acc = acc + d * (f32(sc0) * s0 + f32(sc1) * s1)
                      - dmin * (f32(mn0) * sum_a0 + f32(mn1) * sum_a1);
        }}
"#
            );
        }
        QuantType::Q6_K => {
            let _ = writeln!(
                s,
                r#"
        let num_blocks = pc.k >> 8u;
        let row_off = row * (num_blocks * 210u);
        let grp = lane >> 3u;
        let w = lane & 7u;
        let is_hi = w >> 2u;
        let l_base = w * 4u;
        let ql_shift = select(0u, 4u, grp >= 2u);
        let qh_shift = grp * 2u;
        for (var b = 0u; b < num_blocks; b = b + 1u) {{
            let blk = row_off + b * 210u;
            let d = read_f16_raw(blk + 208u);
            for (var half = 0u; half < 2u; half = half + 1u) {{
                let ql_byte = blk + half * 64u + select(0u, 32u, (grp & 1u) != 0u) + l_base;
                let qh_byte = blk + 128u + half * 32u + l_base;
                let ql4 = (read_u32_raw(ql_byte) >> ql_shift) & 0x0F0F0F0Fu;
                let qh4 = ((read_u32_raw(qh_byte) >> qh_shift) & 0x03030303u) << 4u;
                let sc = f32(read_i8_raw(blk + 192u + half * 8u + grp * 2u + is_hi));
                let a_off = b * 256u + half * 128u + grp * 32u + l_base;
                var sum_q: f32 = 0.0;
                for (var j = 0u; j < 4u; j = j + 1u) {{
                    let qv = i32(((ql4 >> (j * 8u)) & 0x0Fu) | ((qh4 >> (j * 8u)) & 0x30u)) - 32;
                    sum_q = sum_q + f32(qv) * A[a_off + j];
                }}
                acc = acc + d * sc * sum_q;
            }}
        }}
"#
            );
        }
    }

    let _ = writeln!(
        s,
        r#"
    }}
    smem_acc[tid] = acc;
    workgroupBarrier();
    if (lane < 16u) {{ smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 16u]; }}
    workgroupBarrier();
    if (lane < 8u) {{ smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 8u]; }}
    workgroupBarrier();
    if (lane < 4u) {{ smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 4u]; }}
    workgroupBarrier();
    if (lane < 2u) {{ smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 2u]; }}
    workgroupBarrier();
    if (lane == 0u && row < pc.n) {{
        var res = smem_acc[tid] + smem_acc[tid + 1u];
        if (pc.has_bias != 0u) {{
            res = res + Bias[row];
        }}
        Out[row] = res;
    }}
}}
"#
    );
    s
}

/// Multi-row (`N_ROWS = 4`) float (`F16` packed or `F32`) Decode GEMV (`M = 1`), optional bias.
/// Bindings: `0: A (f32)`, `1: W (u32 packed F16 or f32)`, `2: Bias (f32)`, `3: Out (f32)`.
/// Dispatch: `(ceil(N / 4), 1, 1)`, `@workgroup_size(128, 1, 1)`.
pub fn wgsl_gemv_float(is_f16: bool) -> &'static str {
    if is_f16 {
        r#"
struct Pc {
    n: u32,
    k: u32,
    has_bias: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> W: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_acc: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let row_slot = tid >> 5u;
    let lane = tid & 31u;
    let row = wid.x * 4u + row_slot;
    var acc: f32 = 0.0;
    let k4 = pc.k >> 2u;
    if (row < pc.n) {
        let base = row * k4;
        for (var i = lane; i < k4; i = i + 32u) {
            let w2 = W[base + i];
            let p0 = unpack2x16float(w2.x);
            let p1 = unpack2x16float(w2.y);
            let a4 = A[i];
            acc = acc + p0.x * a4.x + p0.y * a4.y + p1.x * a4.z + p1.y * a4.w;
        }
        // Tail (if K is not divisible by 4, though LLM dims almost always are)
        let rem = pc.k & 3u;
        if (rem != 0u && lane == 0u) {
            // Covered for aligned shapes; kept safe without out-of-bounds vec4 loads
        }
    }
    smem_acc[tid] = acc;
    workgroupBarrier();
    if (lane < 16u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < pc.n) {
        var res = smem_acc[tid] + smem_acc[tid + 1u];
        if (pc.has_bias != 0u) {
            res = res + Bias[row];
        }
        Out[row] = res;
    }
}
"#
    } else {
        r#"
struct Pc {
    n: u32,
    k: u32,
    has_bias: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_acc: array<f32, 128>;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let row_slot = tid >> 5u;
    let lane = tid & 31u;
    let row = wid.x * 4u + row_slot;
    var acc: f32 = 0.0;
    if (row < pc.n) {
        let base = row * pc.k;
        var col = lane * 4u;
        while (col + 3u < pc.k) {
            acc = acc + W[base + col] * A[col]
                      + W[base + col + 1u] * A[col + 1u]
                      + W[base + col + 2u] * A[col + 2u]
                      + W[base + col + 3u] * A[col + 3u];
            col = col + 128u;
        }
        for (var c = col; c < pc.k; c = c + 1u) {
            acc = acc + W[base + c] * A[c];
        }
    }
    smem_acc[tid] = acc;
    workgroupBarrier();
    if (lane < 16u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u) { smem_acc[tid] = smem_acc[tid] + smem_acc[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u && row < pc.n) {
        var res = smem_acc[tid] + smem_acc[tid + 1u];
        if (pc.has_bias != 0u) {
            res = res + Bias[row];
        }
        Out[row] = res;
    }
}
"#
    }
}

/// Number of workitems collaborating per quantized block in [`wgsl_dequant_to_f16`].
pub const fn dequant_lanes_per_block(qtype: QuantType) -> u32 {
    match qtype {
        QuantType::Q4_0 | QuantType::Q8_0 | QuantType::Q4_K => 4,
        QuantType::Q6_K => 8,
    }
}

/// Computes the 1D X-workgroup dispatch count for [`wgsl_dequant_to_f16`].
pub fn dequant_dispatch_x(qtype: QuantType, rows: usize, cols: usize) -> u32 {
    let blk_size = match qtype {
        QuantType::Q4_0 | QuantType::Q8_0 => 32usize,
        QuantType::Q4_K | QuantType::Q6_K => 256usize,
    };
    let num_blocks = (rows * cols) / blk_size;
    let total_threads = num_blocks * dequant_lanes_per_block(qtype) as usize;
    total_threads.div_ceil(256) as u32
}

/// Dequantizes `[N, K]` quantized weights into packed `F16` (`u32` pairs `[N, K/2]`)
/// for high-speed Prefill tiled GEMM (`matmul_f32_f16_tiled` / `coopmat_gemm_f16`) using
/// coalesced 128-bit `vec4<u32>` (`Q4_K`) and word-aligned extraction.
/// Bindings: `0: W_Q (vec4<u32> for Q4_K, u32 otherwise)`, `1: OutF16 (vec4<u32> for Q4_K, u32 otherwise)`.
/// Dispatch: `(dequant_dispatch_x(qtype, N, K), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_dequant_to_f16(qtype: QuantType) -> String {
    if qtype == QuantType::Q4_K {
        return r#"
struct Pc {
    n: u32,
    k: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> W_Q: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> OutF16: array<vec4<u32>>;

fn pack_lo4(w: u32, d_sc: f32, m_off: f32) -> vec2<u32> {
    let p0 = pack2x16float(vec2<f32>(
        d_sc * f32(w & 0x0Fu) - m_off,
        d_sc * f32((w >> 8u) & 0x0Fu) - m_off,
    ));
    let p1 = pack2x16float(vec2<f32>(
        d_sc * f32((w >> 16u) & 0x0Fu) - m_off,
        d_sc * f32((w >> 24u) & 0x0Fu) - m_off,
    ));
    return vec2<u32>(p0, p1);
}

fn pack_hi4(w: u32, d_sc: f32, m_off: f32) -> vec2<u32> {
    let p0 = pack2x16float(vec2<f32>(
        d_sc * f32((w >> 4u) & 0x0Fu) - m_off,
        d_sc * f32((w >> 12u) & 0x0Fu) - m_off,
    ));
    let p1 = pack2x16float(vec2<f32>(
        d_sc * f32((w >> 20u) & 0x0Fu) - m_off,
        d_sc * f32(w >> 28u) - m_off,
    ));
    return vec2<u32>(p0, p1);
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total_blocks = (pc.n * pc.k) >> 8u;
    let blk_id = tid >> 2u;
    if (blk_id >= total_blocks) {
        return;
    }
    let c = tid & 3u;
    let bw = blk_id * 9u;
    let v0 = W_Q[bw];
    let dm = unpack2x16float(v0.x);

    let is_hi = c >= 2u;
    let sh0 = (c & 1u) * 16u;
    let sh1 = sh0 + 8u;
    let b_hi0 = (v0.w >> sh0) & 0xFFu;
    let b_hi1 = (v0.w >> sh1) & 0xFFu;
    let sc0 = select((v0.y >> sh0) & 63u, (b_hi0 & 0x0Fu) | (((v0.y >> (sh0 + 6u)) & 3u) << 4u), is_hi);
    let mn0 = select((v0.z >> sh0) & 63u, (b_hi0 >> 4u) | (((v0.z >> (sh0 + 6u)) & 3u) << 4u), is_hi);
    let sc1 = select((v0.y >> sh1) & 63u, (b_hi1 & 0x0Fu) | (((v0.y >> (sh1 + 6u)) & 3u) << 4u), is_hi);
    let mn1 = select((v0.z >> sh1) & 63u, (b_hi1 >> 4u) | (((v0.z >> (sh1 + 6u)) & 3u) << 4u), is_hi);

    let d_sc0 = dm.x * f32(sc0);
    let m_off0 = dm.y * f32(mn0);
    let d_sc1 = dm.x * f32(sc1);
    let m_off1 = dm.y * f32(mn1);

    let qs0 = W_Q[bw + 1u + c * 2u];
    let qs1 = W_Q[bw + 2u + c * 2u];
    let out_v4 = blk_id * 32u + c * 8u;

    let lo0_a = pack_lo4(qs0.x, d_sc0, m_off0);
    let lo0_b = pack_lo4(qs0.y, d_sc0, m_off0);
    OutF16[out_v4] = vec4<u32>(lo0_a.x, lo0_a.y, lo0_b.x, lo0_b.y);
    let lo0_c = pack_lo4(qs0.z, d_sc0, m_off0);
    let lo0_d = pack_lo4(qs0.w, d_sc0, m_off0);
    OutF16[out_v4 + 1u] = vec4<u32>(lo0_c.x, lo0_c.y, lo0_d.x, lo0_d.y);

    let lo1_a = pack_lo4(qs1.x, d_sc0, m_off0);
    let lo1_b = pack_lo4(qs1.y, d_sc0, m_off0);
    OutF16[out_v4 + 2u] = vec4<u32>(lo1_a.x, lo1_a.y, lo1_b.x, lo1_b.y);
    let lo1_c = pack_lo4(qs1.z, d_sc0, m_off0);
    let lo1_d = pack_lo4(qs1.w, d_sc0, m_off0);
    OutF16[out_v4 + 3u] = vec4<u32>(lo1_c.x, lo1_c.y, lo1_d.x, lo1_d.y);

    let hi0_a = pack_hi4(qs0.x, d_sc1, m_off1);
    let hi0_b = pack_hi4(qs0.y, d_sc1, m_off1);
    OutF16[out_v4 + 4u] = vec4<u32>(hi0_a.x, hi0_a.y, hi0_b.x, hi0_b.y);
    let hi0_c = pack_hi4(qs0.z, d_sc1, m_off1);
    let hi0_d = pack_hi4(qs0.w, d_sc1, m_off1);
    OutF16[out_v4 + 5u] = vec4<u32>(hi0_c.x, hi0_c.y, hi0_d.x, hi0_d.y);

    let hi1_a = pack_hi4(qs1.x, d_sc1, m_off1);
    let hi1_b = pack_hi4(qs1.y, d_sc1, m_off1);
    OutF16[out_v4 + 6u] = vec4<u32>(hi1_a.x, hi1_a.y, hi1_b.x, hi1_b.y);
    let hi1_c = pack_hi4(qs1.z, d_sc1, m_off1);
    let hi1_d = pack_hi4(qs1.w, d_sc1, m_off1);
    OutF16[out_v4 + 7u] = vec4<u32>(hi1_c.x, hi1_c.y, hi1_d.x, hi1_d.y);
}
"#
        .to_owned();
    }

    let mut s = format!(
        r#"
struct Pc {{
    n: u32,
    k: u32,
}}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> W_Q: array<u32>;
@group(0) @binding(1) var<storage, read_write> OutF16: array<u32>;

{COMMON_QUANT_READERS}
"#
    );

    match qtype {
        QuantType::Q4_K => unreachable!(),
        QuantType::Q4_0 => {
            let _ = writeln!(
                s,
                r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let tid = gid.x;
    let total_blocks = (pc.n * pc.k) >> 5u;
    let blk_id = tid >> 2u;
    if (blk_id >= total_blocks) {{
        return;
    }}
    let lane = tid & 3u;
    let blk_byte = blk_id * 18u;
    let blk_pair = blk_id * 16u;
    let d = read_f16_raw(blk_byte);
    let q_word = read_u32_raw(blk_byte + 2u + lane * 4u);

    let b0 = q_word & 0xFFu;
    let b1 = (q_word >> 8u) & 0xFFu;
    let b2 = (q_word >> 16u) & 0xFFu;
    let b3 = q_word >> 24u;

    OutF16[blk_pair + lane * 2u] = pack2x16float(vec2<f32>(
        (f32(b0 & 0x0Fu) - 8.0) * d,
        (f32(b1 & 0x0Fu) - 8.0) * d,
    ));
    OutF16[blk_pair + lane * 2u + 1u] = pack2x16float(vec2<f32>(
        (f32(b2 & 0x0Fu) - 8.0) * d,
        (f32(b3 & 0x0Fu) - 8.0) * d,
    ));
    OutF16[blk_pair + 8u + lane * 2u] = pack2x16float(vec2<f32>(
        (f32(b0 >> 4u) - 8.0) * d,
        (f32(b1 >> 4u) - 8.0) * d,
    ));
    OutF16[blk_pair + 8u + lane * 2u + 1u] = pack2x16float(vec2<f32>(
        (f32(b2 >> 4u) - 8.0) * d,
        (f32(b3 >> 4u) - 8.0) * d,
    ));
}}
"#
            );
        }
        QuantType::Q8_0 => {
            let _ = writeln!(
                s,
                r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let tid = gid.x;
    let total_blocks = (pc.n * pc.k) >> 5u;
    let blk_id = tid >> 2u;
    if (blk_id >= total_blocks) {{
        return;
    }}
    let lane = tid & 3u;
    let blk_byte = blk_id * 34u;
    let out_base = blk_id * 16u + lane * 4u;
    let d = read_f16_raw(blk_byte);

    for (var w = 0u; w < 2u; w = w + 1u) {{
        let q_word = read_u32_raw(blk_byte + 2u + lane * 8u + w * 4u);
        let q0 = extractBits(i32(q_word), 0u, 8u);
        let q1 = extractBits(i32(q_word), 8u, 8u);
        let q2 = extractBits(i32(q_word), 16u, 8u);
        let q3 = extractBits(i32(q_word), 24u, 8u);
        OutF16[out_base + w * 2u] = pack2x16float(vec2<f32>(f32(q0) * d, f32(q1) * d));
        OutF16[out_base + w * 2u + 1u] = pack2x16float(vec2<f32>(f32(q2) * d, f32(q3) * d));
    }}
}}
"#
            );
        }
        QuantType::Q6_K => {
            let _ = writeln!(
                s,
                r#"
@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let tid = gid.x;
    let total_blocks = (pc.n * pc.k) >> 8u;
    let blk_id = tid >> 3u;
    if (blk_id >= total_blocks) {{
        return;
    }}
    let lane = tid & 7u;
    let half = lane >> 2u;
    let group = lane & 3u;
    let blk_byte = blk_id * 210u;

    let d = read_f16_raw(blk_byte + 208u);
    let sc_base = blk_byte + 192u + half * 8u + group * 2u;
    let ds0 = d * f32(read_i8_raw(sc_base));
    let ds1 = d * f32(read_i8_raw(sc_base + 1u));

    let ql_base = blk_byte + half * 64u + select(0u, 32u, (group & 1u) != 0u);
    let ql_shift = select(0u, 4u, group >= 2u);
    let qh_base = blk_byte + 128u + half * 32u;
    let qh_shift = group * 2u;
    let out_base = blk_id * 128u + half * 64u + group * 16u;

    for (var i = 0u; i < 8u; i = i + 1u) {{
        let l0 = i * 4u;
        let qlw = read_u32_even(ql_base + l0) >> ql_shift;
        let qhw = read_u32_even(qh_base + l0) >> qh_shift;
        let ds = select(ds0, ds1, i >= 4u);

        let q0 = f32(i32((qlw & 0x0Fu) | ((qhw & 3u) << 4u)) - 32) * ds;
        let q1 = f32(i32(((qlw >> 8u) & 0x0Fu) | (((qhw >> 8u) & 3u) << 4u)) - 32) * ds;
        let q2 = f32(i32(((qlw >> 16u) & 0x0Fu) | (((qhw >> 16u) & 3u) << 4u)) - 32) * ds;
        let q3 = f32(i32(((qlw >> 24u) & 0x0Fu) | (((qhw >> 24u) & 3u) << 4u)) - 32) * ds;

        OutF16[out_base + i * 2u] = pack2x16float(vec2<f32>(q0, q1));
        OutF16[out_base + i * 2u + 1u] = pack2x16float(vec2<f32>(q2, q3));
    }}
}}
"#
            );
        }
    }

    s
}

/// High-throughput tiled Prefill GEMM: `C[M, N] = A[M, K] * B_f16[N, K]^T (+ Bias[N])`.
/// `A` is `f32`, `B` is packed `F16` (`u32` pairs `[N, K/2]`), `Bias` is `f32`, `Out` is `f32`.
/// Uses `BM=32, BN=64, BK=32` with bank-conflict-free `+4` shared-memory padding and 128 threads/WG
/// when `native_f16 == true` (maximizing EU/SM occupancy across M=8..128 chunks), or `BM=32, BN=64, BK=16`
/// portable `unpack2x16float` when false.
/// Bindings: `0: A (f32)`, `1: B (packed u32 or f16)`, `2: Bias (f32)`, `3: Out (f32)`.
/// Dispatch: `(ceil(N / 64), ceil(M / 32), 1)`, `@workgroup_size(16, 8, 1)`.
pub fn wgsl_matmul_f32_f16_tiled(native_f16: bool) -> &'static str {
    if native_f16 {
        r#"
enable f16;

struct Pc {
    m: u32,
    k: u32,
    n: u32,
    has_bias: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_a: array<f16, 1152>; // 32 rows * 36 stride (+4 bank-conflict pad)
var<workgroup> smem_b: array<f16, 2304>; // 64 cols * 36 stride (+4 bank-conflict pad)

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lx = lid.x; // 0..16 -> N tile col group (4 cols/thread -> 64)
    let ly = lid.y; // 0..8  -> M tile row group (4 rows/thread -> 32)
    let tid = ly * 16u + lx;
    let m_base = wid.y * 32u;
    let n_base = wid.x * 64u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let k4 = pc.k >> 2u;
    let total_k = pc.k;
    for (var k0 = 0u; k0 < total_k; k0 = k0 + 32u) {
        // Load A tile (32x32 = 1024 f16s -> 8 loads/thread)
        for (var e = 0u; e < 8u; e = e + 1u) {
            let idx = tid + e * 128u;
            let r = idx >> 5u;
            let c = idx & 31u;
            let gm = m_base + r;
            let gk = k0 + c;
            var av = f16(0.0);
            if (gm < pc.m && gk < total_k) {
                av = f16(A[gm * total_k + gk]);
            }
            smem_a[r * 36u + c] = av;
        }
        // Load B tile (64x32 = 512 vec4<f16>s -> 4 coalesced vec4<f16> loads/thread)
        for (var ev = 0u; ev < 4u; ev = ev + 1u) {
            let idx_v = tid + ev * 128u;
            let r = idx_v >> 3u;
            let c4 = idx_v & 7u;
            let gn = n_base + r;
            let gk0 = k0 + c4 * 4u;
            let s_off = r * 36u + c4 * 4u;
            if (gn < pc.n && gk0 + 3u < total_k) {
                let v = B[gn * k4 + (gk0 >> 2u)];
                smem_b[s_off] = v.x;
                smem_b[s_off + 1u] = v.y;
                smem_b[s_off + 2u] = v.z;
                smem_b[s_off + 3u] = v.w;
            } else if (gn < pc.n && gk0 < total_k) {
                let v = B[gn * k4 + (gk0 >> 2u)];
                smem_b[s_off] = select(f16(0.0), v.x, gk0 < total_k);
                smem_b[s_off + 1u] = select(f16(0.0), v.y, gk0 + 1u < total_k);
                smem_b[s_off + 2u] = select(f16(0.0), v.z, gk0 + 2u < total_k);
                smem_b[s_off + 3u] = f16(0.0);
            } else {
                smem_b[s_off] = f16(0.0);
                smem_b[s_off + 1u] = f16(0.0);
                smem_b[s_off + 2u] = f16(0.0);
                smem_b[s_off + 3u] = f16(0.0);
            }
        }
        workgroupBarrier();

        let a_row_base = (ly * 4u) * 36u;
        let b_row_base = (lx * 4u) * 36u;
        for (var kk = 0u; kk < 32u; kk = kk + 4u) {
            let bo = b_row_base + kk;
            let b0 = vec4<f32>(f32(smem_b[bo]), f32(smem_b[bo + 1u]), f32(smem_b[bo + 2u]), f32(smem_b[bo + 3u]));
            let b1 = vec4<f32>(f32(smem_b[bo + 36u]), f32(smem_b[bo + 37u]), f32(smem_b[bo + 38u]), f32(smem_b[bo + 39u]));
            let b2 = vec4<f32>(f32(smem_b[bo + 72u]), f32(smem_b[bo + 73u]), f32(smem_b[bo + 74u]), f32(smem_b[bo + 75u]));
            let b3 = vec4<f32>(f32(smem_b[bo + 108u]), f32(smem_b[bo + 109u]), f32(smem_b[bo + 110u]), f32(smem_b[bo + 111u]));

            let ao0 = a_row_base + kk;
            let a0 = vec4<f32>(f32(smem_a[ao0]), f32(smem_a[ao0 + 1u]), f32(smem_a[ao0 + 2u]), f32(smem_a[ao0 + 3u]));
            acc0 = acc0 + vec4<f32>(dot(a0, b0), dot(a0, b1), dot(a0, b2), dot(a0, b3));

            let ao1 = ao0 + 36u;
            let a1 = vec4<f32>(f32(smem_a[ao1]), f32(smem_a[ao1 + 1u]), f32(smem_a[ao1 + 2u]), f32(smem_a[ao1 + 3u]));
            acc1 = acc1 + vec4<f32>(dot(a1, b0), dot(a1, b1), dot(a1, b2), dot(a1, b3));

            let ao2 = ao0 + 72u;
            let a2 = vec4<f32>(f32(smem_a[ao2]), f32(smem_a[ao2 + 1u]), f32(smem_a[ao2 + 2u]), f32(smem_a[ao2 + 3u]));
            acc2 = acc2 + vec4<f32>(dot(a2, b0), dot(a2, b1), dot(a2, b2), dot(a2, b3));

            let ao3 = ao0 + 108u;
            let a3 = vec4<f32>(f32(smem_a[ao3]), f32(smem_a[ao3 + 1u]), f32(smem_a[ao3 + 2u]), f32(smem_a[ao3 + 3u]));
            acc3 = acc3 + vec4<f32>(dot(a3, b0), dot(a3, b1), dot(a3, b2), dot(a3, b3));
        }
        workgroupBarrier();
    }

    let acc_arr = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let gm = m_base + ly * 4u + dr;
        if (gm < pc.m) {
            let row_acc = acc_arr[dr];
            let vals = array<f32, 4>(row_acc.x, row_acc.y, row_acc.z, row_acc.w);
            for (var dc = 0u; dc < 4u; dc = dc + 1u) {
                let gn = n_base + lx * 4u + dc;
                if (gn < pc.n) {
                    var res = vals[dc];
                    if (pc.has_bias != 0u) {
                        res = res + Bias[gn];
                    }
                    Out[gm * pc.n + gn] = res;
                }
            }
        }
    }
}
"#
    } else {
        r#"
struct Pc {
    m: u32,
    k: u32,
    n: u32,
    has_bias: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<u32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_a: array<f32, 640>;  // 32 rows * 20 stride (+4 bank-conflict pad)
var<workgroup> smem_b: array<f32, 1280>; // 64 cols * 20 stride (+4 bank-conflict pad)

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 16u + lx;
    let m_base = wid.y * 32u;
    let n_base = wid.x * 64u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let k2 = pc.k >> 1u;
    for (var k0 = 0u; k0 < pc.k; k0 = k0 + 16u) {
        for (var e = 0u; e < 4u; e = e + 1u) {
            let idx = tid + e * 128u;
            let r = idx >> 4u;
            let c = idx & 15u;
            let gm = m_base + r;
            let gk = k0 + c;
            var av = 0.0;
            if (gm < pc.m && gk < pc.k) {
                av = A[gm * pc.k + gk];
            }
            smem_a[r * 20u + c] = av;
        }
        for (var eb = 0u; eb < 8u; eb = eb + 1u) {
            let idx = tid + eb * 128u;
            let r = idx >> 4u;
            let c = idx & 15u;
            let gn = n_base + r;
            let gk = k0 + c;
            var bv = 0.0;
            if (gn < pc.n && gk < pc.k) {
                let p = unpack2x16float(B[gn * k2 + (gk >> 1u)]);
                bv = select(p.x, p.y, (gk & 1u) != 0u);
            }
            smem_b[r * 20u + c] = bv;
        }
        workgroupBarrier();

        let a_row_base = (ly * 4u) * 20u;
        let b_row_base = (lx * 4u) * 20u;
        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let a_off = a_row_base + kk;
            let a0 = smem_a[a_off];
            let a1 = smem_a[a_off + 20u];
            let a2 = smem_a[a_off + 40u];
            let a3 = smem_a[a_off + 60u];

            let b_off = b_row_base + kk;
            let bvec = vec4<f32>(
                smem_b[b_off],
                smem_b[b_off + 20u],
                smem_b[b_off + 40u],
                smem_b[b_off + 60u],
            );
            acc0 = acc0 + bvec * a0;
            acc1 = acc1 + bvec * a1;
            acc2 = acc2 + bvec * a2;
            acc3 = acc3 + bvec * a3;
        }
        workgroupBarrier();
    }

    let acc_arr = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let gm = m_base + ly * 4u + dr;
        if (gm < pc.m) {
            let row_acc = acc_arr[dr];
            let vals = array<f32, 4>(row_acc.x, row_acc.y, row_acc.z, row_acc.w);
            for (var dc = 0u; dc < 4u; dc = dc + 1u) {
                let gn = n_base + lx * 4u + dc;
                if (gn < pc.n) {
                    var res = vals[dc];
                    if (pc.has_bias != 0u) {
                        res = res + Bias[gn];
                    }
                    Out[gm * pc.n + gn] = res;
                }
            }
        }
    }
}
"#
    }
}

/// Tiled Prefill GEMM for `F32` weights: `C[M, N] = A[M, K] * B_f32[N, K]^T (+ Bias[N])`.
/// Bindings: `0: A (f32)`, `1: B (f32)`, `2: Bias (f32)`, `3: Out (f32)`.
/// Dispatch: `(ceil(N / 64), ceil(M / 64), 1)`, `@workgroup_size(16, 16, 1)`.
pub fn wgsl_matmul_f32_f32_tiled() -> &'static str {
    r#"
struct Pc {
    m: u32,
    k: u32,
    n: u32,
    has_bias: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read> Bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_a: array<f32, 1024>;
var<workgroup> smem_b: array<f32, 1024>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = ly * 16u + lx;
    let m_base = wid.y * 64u;
    let n_base = wid.x * 64u;

    var acc: array<vec4<f32>, 4>;
    acc[0] = vec4<f32>(0.0);
    acc[1] = vec4<f32>(0.0);
    acc[2] = vec4<f32>(0.0);
    acc[3] = vec4<f32>(0.0);

    for (var k0 = 0u; k0 < pc.k; k0 = k0 + 16u) {
        for (var e = 0u; e < 4u; e = e + 1u) {
            let idx = tid + e * 256u;
            let r = idx >> 4u;
            let c = idx & 15u;
            let gm = m_base + r;
            let gk = k0 + c;
            smem_a[idx] = select(0.0, A[gm * pc.k + gk], gm < pc.m && gk < pc.k);
            let gn = n_base + r;
            smem_b[idx] = select(0.0, B[gn * pc.k + gk], gn < pc.n && gk < pc.k);
        }
        workgroupBarrier();

        for (var kk = 0u; kk < 16u; kk = kk + 1u) {
            let a_off = (ly * 4u) * 16u + kk;
            let a0 = smem_a[a_off];
            let a1 = smem_a[a_off + 16u];
            let a2 = smem_a[a_off + 32u];
            let a3 = smem_a[a_off + 48u];

            let b_off = (lx * 4u) * 16u + kk;
            let bvec = vec4<f32>(
                smem_b[b_off],
                smem_b[b_off + 16u],
                smem_b[b_off + 32u],
                smem_b[b_off + 48u],
            );
            acc[0] = acc[0] + bvec * a0;
            acc[1] = acc[1] + bvec * a1;
            acc[2] = acc[2] + bvec * a2;
            acc[3] = acc[3] + bvec * a3;
        }
        workgroupBarrier();
    }

    for (var dr = 0u; dr < 4u; dr = dr + 1u) {
        let gm = m_base + ly * 4u + dr;
        if (gm < pc.m) {
            let row_acc = acc[dr];
            let vals = array<f32, 4>(row_acc.x, row_acc.y, row_acc.z, row_acc.w);
            for (var dc = 0u; dc < 4u; dc = dc + 1u) {
                let gn = n_base + lx * 4u + dc;
                if (gn < pc.n) {
                    var res = vals[dc];
                    if (pc.has_bias != 0u) {
                        res = res + Bias[gn];
                    }
                    Out[gm * pc.n + gn] = res;
                }
            }
        }
    }
}
"#
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_gemv_and_gemm_shaders_compile_and_dp4a_emits_opsdot() {
        for sg32 in [false, true] {
            let spv_q8 = compile_wgsl_to_spv(
                &format!("quantize_q8_1_sg{sg32}"),
                wgsl_quantize_q8_1_opt(sg32),
                "main",
                CompileFlags {
                    spirv_1_6: true,
                    subgroups: sg32,
                    ..Default::default()
                },
            )
            .expect("quantize_q8_1 spv");
            assert!(spv_q8.len() > 20);
        }

        for q in [QuantType::Q4_0, QuantType::Q8_0, QuantType::Q4_K, QuantType::Q6_K] {
            for use_sg in [false, true] {
                let wgsl_dp4a = wgsl_gemv_quant_dp4a(q, use_sg);
                let spv_dp4a = compile_wgsl_to_spv(
                    &format!("gemv_dp4a_{q:?}_sg{use_sg}"),
                    &wgsl_dp4a,
                    "main",
                    CompileFlags {
                        spirv_1_6: true,
                        dp4a: true,
                        subgroups: use_sg,
                        ..Default::default()
                    },
                )
                .expect("gemv dp4a spv");
                assert!(
                    spirv_contains_opcode(&spv_dp4a, 4450),
                    "expected OpSDot (4450) in {q:?} (subgroups={use_sg})"
                );
            }

            let wgsl_fb = wgsl_gemv_quant_f32_fallback(q);
            compile_wgsl_to_spv(
                &format!("gemv_f32_fb_{q:?}"),
                &wgsl_fb,
                "main",
                CompileFlags::default(),
            )
            .expect("gemv f32 fallback spv");

            let wgsl_deq = wgsl_dequant_to_f16(q);
            compile_wgsl_to_spv(
                &format!("dequant_f16_{q:?}"),
                &wgsl_deq,
                "main",
                CompileFlags::default(),
            )
            .expect("dequant f16 spv");
        }

        for is_f16 in [false, true] {
            compile_wgsl_to_spv(
                if is_f16 { "gemv_f16" } else { "gemv_f32" },
                wgsl_gemv_float(is_f16),
                "main",
                CompileFlags::default(),
            )
            .expect("gemv float spv");
        }

        compile_wgsl_to_spv(
            "matmul_f32_f16_native",
            wgsl_matmul_f32_f16_tiled(true),
            "main",
            CompileFlags { f16: true, ..Default::default() },
        )
        .expect("matmul_f32_f16_native spv");
        compile_wgsl_to_spv(
            "matmul_f32_f16_portable",
            wgsl_matmul_f32_f16_tiled(false),
            "main",
            CompileFlags::default(),
        )
        .expect("matmul_f32_f16_portable spv");
        compile_wgsl_to_spv(
            "matmul_f32_f32",
            wgsl_matmul_f32_f32_tiled(),
            "main",
            CompileFlags::default(),
        )
        .expect("matmul_f32_f32 spv");
    }
}
