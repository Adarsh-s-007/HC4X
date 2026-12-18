//! Bare-metal WGSL compute shaders for LLM tensor/attention/norm/argmax ops in `vulkan_fast`.

/// Token embedding lookup (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) with scale.
/// Format codes: `0=F32, 1=F16, 2=BF16, 3=Q4_0, 4=Q8_0, 5=Q4_K, 6=Q6_K`.
/// Bindings: `0: Tokens (u32)`, `1: Table (u32)`, `2: Out (f32)`.
/// Dispatch: `(ceil(M * hidden / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_embedding() -> &'static str {
    r#"
struct Pc {
    m: u32,
    hidden: u32,
    format: u32,
    scale: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Tokens: array<u32>;
@group(0) @binding(1) var<storage, read> Table: array<u32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;

fn read_u8_t(byte_off: u32) -> u32 {
    return (Table[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn read_i8_t(byte_off: u32) -> i32 {
    let u = read_u8_t(byte_off);
    return select(i32(u), i32(u) - 256, u >= 128u);
}

fn read_u16_t(byte_off: u32) -> u32 {
    let w = byte_off >> 2u;
    let rem = byte_off & 3u;
    return select(Table[w] & 0xFFFFu, Table[w] >> 16u, rem != 0u);
}

fn f16_bits(bits: u32) -> f32 {
    return unpack2x16float(bits & 0xFFFFu).x;
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = pc.m * pc.hidden;
    if (idx >= total) {
        return;
    }
    let m_idx = idx / pc.hidden;
    let col = idx - m_idx * pc.hidden;
    let tok = Tokens[m_idx];
    var val: f32 = 0.0;

    if (pc.format == 0u) {
        val = bitcast<f32>(Table[tok * pc.hidden + col]);
    } else if (pc.format == 1u) {
        let lin = tok * pc.hidden + col;
        let w = Table[lin >> 1u];
        let p = unpack2x16float(w);
        val = select(p.x, p.y, (lin & 1u) != 0u);
    } else if (pc.format == 2u) {
        let lin = tok * pc.hidden + col;
        let w = Table[lin >> 1u];
        let half = select(w & 0xFFFFu, w >> 16u, (lin & 1u) != 0u);
        val = bitcast<f32>(half << 16u);
    } else if (pc.format == 3u) {
        let blks = pc.hidden >> 5u;
        let blk = col >> 5u;
        let elem = col & 31u;
        let blk_byte = (tok * blks + blk) * 18u;
        let d = f16_bits(read_u16_t(blk_byte));
        let q_byte = read_u8_t(blk_byte + 2u + (elem & 15u));
        let nib = select(q_byte & 0x0Fu, q_byte >> 4u, elem >= 16u);
        val = (f32(nib) - 8.0) * d;
    } else if (pc.format == 4u) {
        let blks = pc.hidden >> 5u;
        let blk = col >> 5u;
        let elem = col & 31u;
        let blk_byte = (tok * blks + blk) * 34u;
        let d = f16_bits(read_u16_t(blk_byte));
        val = f32(read_i8_t(blk_byte + 2u + elem)) * d;
    } else if (pc.format == 5u) {
        let blks = pc.hidden >> 8u;
        let blk = col >> 8u;
        let elem = col & 255u;
        let blk_byte = (tok * blks + blk) * 144u;
        let d = f16_bits(read_u16_t(blk_byte));
        let dmin = f16_bits(read_u16_t(blk_byte + 2u));
        let c = elem >> 6u;
        let rem64 = elem & 63u;
        let hi_half = rem64 >> 5u;
        let l = rem64 & 31u;
        let sub = c * 2u + hi_half;
        let sc_base = blk_byte + 4u;
        var sc: u32;
        var mn: u32;
        if (sub < 4u) {
            sc = read_u8_t(sc_base + sub) & 63u;
            mn = read_u8_t(sc_base + sub + 4u) & 63u;
        } else {
            let bh = read_u8_t(sc_base + sub + 4u);
            sc = (bh & 0x0Fu) | ((read_u8_t(sc_base + sub - 4u) >> 6u) << 4u);
            mn = (bh >> 4u) | ((read_u8_t(sc_base + sub) >> 6u) << 4u);
        }
        let qb = read_u8_t(blk_byte + 16u + c * 32u + l);
        let q = select(qb & 0x0Fu, qb >> 4u, hi_half != 0u);
        val = d * f32(sc) * f32(q) - dmin * f32(mn);
    } else if (pc.format == 6u) {
        let blks = pc.hidden >> 8u;
        let blk = col >> 8u;
        let elem = col & 255u;
        let blk_byte = (tok * blks + blk) * 210u;
        let half = elem >> 7u;
        let in_half = elem & 127u;
        let group = in_half >> 5u;
        let l = in_half & 31u;
        let is_hi = l >> 4u;
        let ql_byte = read_u8_t(blk_byte + half * 64u + select(0u, 32u, (group & 1u) != 0u) + l);
        let ql_nib = select(ql_byte & 0x0Fu, ql_byte >> 4u, group >= 2u);
        let qh_byte = read_u8_t(blk_byte + 128u + half * 32u + l);
        let qh_bits = (qh_byte >> (group * 2u)) & 3u;
        let q = i32(ql_nib | (qh_bits << 4u)) - 32;
        let sc = read_i8_t(blk_byte + 192u + half * 8u + group * 2u + is_hi);
        let d = f16_bits(read_u16_t(blk_byte + 208u));
        val = d * f32(sc) * f32(q);
    }

    Out[idx] = val * pc.scale;
}
"#
}

/// Subgroup strategy for `vulkan_fast` attention & norm kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnSubgroupMode {
    /// Fixed 32-lane subgroups (`min == 32 && max == 32 && subgroup_arithmetic`).
    FixedWave32,
    /// Variable subgroup size (`min >= 8 && max <= 32 && subgroup_arithmetic`, e.g. Intel UHD 620).
    DynamicSubgroup,
    /// Portable non-subgroup fallback using shared-memory tree reductions.
    PortableFallback,
}

fn wgsl_rms_norm_impl(residual: bool, subgroups: bool, vec4: bool) -> String {
    let elem_ty = if vec4 { "vec4<f32>" } else { "f32" };
    let res_binding = if residual {
        "@group(0) @binding(1) var<storage, read> Res: array<ELEM>;\n@group(0) @binding(2) var<storage, read> W: array<ELEM>;\n@group(0) @binding(3) var<storage, read_write> Out: array<ELEM>;"
            .replace("ELEM", elem_ty)
    } else {
        "@group(0) @binding(1) var<storage, read> W: array<ELEM>;\n@group(0) @binding(2) var<storage, read_write> Out: array<ELEM>;"
            .replace("ELEM", elem_ty)
    };
    let x_access = if residual { "read_write" } else { "read" };
    let count_expr = if vec4 { "pc.d >> 2u" } else { "pc.d" };
    let sq_expr = if vec4 { "dot(v, v)" } else { "v * v" };
    let load_v = if residual {
        "let v = X[base + i] + Res[base + i];\n        X[base + i] = v;"
    } else {
        "let v = X[base + i];"
    };

    if subgroups {
        format!(
            r#"
struct Pc {{
    m: u32,
    d: u32,
    eps: f32,
    w_offset: f32,
}}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, {x_access}> X: array<{elem_ty}>;
{res_binding}

var<workgroup> smem_sg: array<f32, 32>;
var<workgroup> smem_inv_rms: f32;

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {{
    let tid = lid.x;
    let row = wid.x;
    if (row >= pc.m) {{
        return;
    }}
    let count = {count_expr};
    let base = row * count;
    var s2: f32 = 0.0;
    for (var i = tid; i < count; i = i + 128u) {{
        {load_v}
        s2 = s2 + {sq_expr};
    }}
    let sg_sum = subgroupAdd(s2);
    if (sg_lane == 0u) {{
        smem_sg[tid / sg_size] = sg_sum;
    }}
    workgroupBarrier();

    if (tid == 0u) {{
        let num_sgs = 128u / sg_size;
        var tot: f32 = 0.0;
        for (var s = 0u; s < num_sgs; s = s + 1u) {{
            tot = tot + smem_sg[s];
        }}
        smem_inv_rms = inverseSqrt(tot / f32(pc.d) + pc.eps);
    }}
    workgroupBarrier();

    let inv_rms = smem_inv_rms;
    for (var i = tid; i < count; i = i + 128u) {{
        Out[base + i] = X[base + i] * inv_rms * (W[i] + pc.w_offset);
    }}
}}
"#
        )
    } else {
        format!(
            r#"
struct Pc {{
    m: u32,
    d: u32,
    eps: f32,
    w_offset: f32,
}}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, {x_access}> X: array<{elem_ty}>;
{res_binding}

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let row = wid.x;
    if (row >= pc.m) {{
        return;
    }}
    let count = {count_expr};
    let base = row * count;
    var s2: f32 = 0.0;
    for (var i = tid; i < count; i = i + 256u) {{
        {load_v}
        s2 = s2 + {sq_expr};
    }}
    smem[tid] = s2;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {{
        if (tid < s) {{
            smem[tid] = smem[tid] + smem[tid + s];
        }}
        workgroupBarrier();
    }}

    let inv_rms = inverseSqrt(smem[0] / f32(pc.d) + pc.eps);
    for (var i = tid; i < count; i = i + 256u) {{
        Out[base + i] = X[base + i] * inv_rms * (W[i] + pc.w_offset);
    }}
}}
"#
        )
    }
}

/// RMSNorm across `[M, D]` (`Out[r, c] = X[r, c] * rsqrt(mean(X[r]^2) + eps) * (W[c] + w_offset)`).
/// Bindings: `0: X (f32)`, `1: W (f32)`, `2: Out (f32)`.
/// Dispatch: `(M, 1, 1)`.
pub fn wgsl_rms_norm() -> &'static str {
    r#"
struct Pc {
    m: u32,
    d: u32,
    eps: f32,
    w_offset: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let row = wid.x;
    if (row >= pc.m) {
        return;
    }
    let base = row * pc.d;
    var s2: f32 = 0.0;
    for (var i = tid; i < pc.d; i = i + 256u) {
        let v = X[base + i];
        s2 = s2 + v * v;
    }
    smem[tid] = s2;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        workgroupBarrier();
    }

    let inv_rms = inverseSqrt(smem[0] / f32(pc.d) + pc.eps);
    for (var i = tid; i < pc.d; i = i + 256u) {
        Out[base + i] = X[base + i] * inv_rms * (W[i] + pc.w_offset);
    }
}
"#
}

/// Configurable RMSNorm kernel supporting `subgroupAdd` and `vec4<f32>` 128-bit loads/stores.
pub fn wgsl_rms_norm_opt(subgroups: bool, vec4: bool) -> String {
    wgsl_rms_norm_impl(false, subgroups, vec4)
}

/// Fused Residual Add + RMSNorm: `X_inout[r, c] += Res[r, c]; Out[r, c] = rms_norm(X_inout, W)`.
/// Bindings: `0: X_inout (f32)`, `1: Res (f32)`, `2: W (f32)`, `3: Out (f32)`.
/// Dispatch: `(M, 1, 1)`.
pub fn wgsl_residual_rms_norm() -> &'static str {
    r#"
struct Pc {
    m: u32,
    d: u32,
    eps: f32,
    w_offset: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;
@group(0) @binding(1) var<storage, read> Res: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let row = wid.x;
    if (row >= pc.m) {
        return;
    }
    let base = row * pc.d;
    var s2: f32 = 0.0;
    for (var i = tid; i < pc.d; i = i + 256u) {
        let v = X[base + i] + Res[base + i];
        X[base + i] = v;
        s2 = s2 + v * v;
    }
    smem[tid] = s2;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            smem[tid] = smem[tid] + smem[tid + s];
        }
        workgroupBarrier();
    }

    let inv_rms = inverseSqrt(smem[0] / f32(pc.d) + pc.eps);
    for (var i = tid; i < pc.d; i = i + 256u) {
        Out[base + i] = X[base + i] * inv_rms * (W[i] + pc.w_offset);
    }
}
"#
}

/// Configurable Residual Add + RMSNorm kernel supporting `subgroupAdd` and `vec4<f32>`.
pub fn wgsl_residual_rms_norm_opt(subgroups: bool, vec4: bool) -> String {
    wgsl_rms_norm_impl(true, subgroups, vec4)
}

/// Rotary Position Embedding (in-place on `[M, H * D_h]`, supports NeoX & Interleaved pairs).
/// Bindings: `0: X (f32 read_write)`.
/// Dispatch: `(ceil(M * H * (rope_dim / 2) / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_rope() -> &'static str {
    r#"
struct Pc {
    m: u32,
    heads: u32,
    head_dim: u32,
    rope_dim: u32,
    pos_offset: u32,
    theta: f32,
    interleaved: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_rope = pc.rope_dim >> 1u;
    let total = pc.m * pc.heads * half_rope;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let per_tok = pc.heads * half_rope;
    let m_idx = idx / per_tok;
    let rem = idx - m_idx * per_tok;
    let h_idx = rem / half_rope;
    let p_idx = rem - h_idx * half_rope;

    let pos = f32(pc.pos_offset + m_idx);
    let freq = 1.0 / pow(pc.theta, f32(2u * p_idx) / f32(pc.rope_dim));
    let angle = pos * freq;
    let c = cos(angle);
    let s = sin(angle);

    let head_base = (m_idx * pc.heads + h_idx) * pc.head_dim;
    let i0 = head_base + select(p_idx, 2u * p_idx, pc.interleaved != 0u);
    let i1 = head_base + select(p_idx + half_rope, 2u * p_idx + 1u, pc.interleaved != 0u);

    let x0 = X[i0];
    let x1 = X[i1];
    X[i0] = x0 * c - x1 * s;
    X[i1] = x0 * s + x1 * c;
}
"#
}

/// Fused K & V append: copies `[M, H_kv * D_h]` into `[H_kv, max_seq, D_h]` starting at `pos`.
/// The base generator supports `F16` (`u32` pairs) and `F32` caches; the BF16 wrapper
/// below reuses the packed layout with BF16 conversion.
/// Bindings: `0: K_in (f32)`, `1: V_in (f32)`, `2: K_cache (u32 or f32)`, `3: V_cache (u32 or f32)`.
/// Dispatch:
/// - packed `F16`/`BF16`: `(ceil(M * H_kv * (D_h / 2) / 256), 1, 1)`
/// - `F32`: `(ceil(M * H_kv * D_h / 256), 1, 1)`
pub fn wgsl_kv_append(is_f16: bool) -> &'static str {
    if is_f16 {
        r#"
struct Pc {
    m: u32,
    h_kv: u32,
    head_dim: u32,
    max_seq: u32,
    pos_start: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> K_in: array<f32>;
@group(0) @binding(1) var<storage, read> V_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> K_cache: array<u32>;
@group(0) @binding(3) var<storage, read_write> V_cache: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let hd2 = pc.head_dim >> 1u;
    let total = pc.m * pc.h_kv * hd2;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let per_tok = pc.h_kv * hd2;
    let t = idx / per_tok;
    let rem = idx - t * per_tok;
    let h = rem / hd2;
    let p = rem - h * hd2;

    let src0 = (t * pc.h_kv + h) * pc.head_dim + p * 2u;
    let dst = (h * pc.max_seq + pc.pos_start + t) * hd2 + p;
    K_cache[dst] = pack2x16float(vec2<f32>(K_in[src0], K_in[src0 + 1u]));
    V_cache[dst] = pack2x16float(vec2<f32>(V_in[src0], V_in[src0 + 1u]));
}
"#
    } else {
        r#"
struct Pc {
    m: u32,
    h_kv: u32,
    head_dim: u32,
    max_seq: u32,
    pos_start: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> K_in: array<f32>;
@group(0) @binding(1) var<storage, read> V_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> K_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> V_cache: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = pc.m * pc.h_kv * pc.head_dim;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let per_tok = pc.h_kv * pc.head_dim;
    let t = idx / per_tok;
    let rem = idx - t * per_tok;
    let h = rem / pc.head_dim;
    let d = rem - h * pc.head_dim;

    let dst = (h * pc.max_seq + pc.pos_start + t) * pc.head_dim + d;
    K_cache[dst] = K_in[idx];
    V_cache[dst] = V_in[idx];
}
"#
    }
}

pub fn wgsl_kv_append_bf16() -> String {
    let source = wgsl_kv_append(true)
        .replace(
            "pack2x16float(vec2<f32>(K_in[src0], K_in[src0 + 1u]))",
            "pack2_bf16(vec2<f32>(K_in[src0], K_in[src0 + 1u]))",
        )
        .replace(
            "pack2x16float(vec2<f32>(V_in[src0], V_in[src0 + 1u]))",
            "pack2_bf16(vec2<f32>(V_in[src0], V_in[src0 + 1u]))",
        );
    source.replace(
        "@compute @workgroup_size(256, 1, 1)",
        r#"
fn f32_to_bf16_bits(val: f32) -> u32 {
    let bits = bitcast<u32>(val);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return ((bits >> 16u) & 0x8000u) | 0x7FC0u;
    }
    let lsb = (bits >> 16u) & 1u;
    return ((bits + 0x7FFFu + lsb) >> 16u) & 0xFFFFu;
}

fn pack2_bf16(v: vec2<f32>) -> u32 {
    return f32_to_bf16_bits(v.x) | (f32_to_bf16_bits(v.y) << 16u);
}

@compute @workgroup_size(256, 1, 1)"#,
    )
}

/// Single-pass online-softmax GQA Decode Attention (`M = 1`) and FlashAttention Prefill (`M >= 1`).
/// Bindings: `0: Q [M, H_q * D_h] (f32)`, `1: K_cache`, `2: V_cache`, `3: Out [M, H_q * D_h] (f32)`.
/// Dispatch: `(h_q, m, 1)`.
/// Supports `D_h <= 256`, packed `F16`/`BF16` (`u32`) or `F32` KV caches, `sliding_window`, `softcap`, and causal masking.
pub fn wgsl_attention_online_softmax(
    is_f16_kv: bool,
    sg_mode: AttnSubgroupMode,
    is_decode: bool,
) -> String {
    match sg_mode {
        AttnSubgroupMode::FixedWave32 => {
            let wg_size: u32 = if is_decode { 256 } else { 128 };
            let num_warps: u32 = wg_size / 32;
            let smem_out_len = num_warps * 256;
            if is_f16_kv {
                format!(
                    r#"
struct Pc {{
    m: u32,
    h_q: u32,
    h_kv: u32,
    head_dim: u32,
    max_seq: u32,
    kv_start_pos: u32,
    sliding_window: u32,
    scale: f32,
    softcap: f32,
}}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K_cache: array<u32>;
@group(0) @binding(2) var<storage, read> V_cache: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_m: array<f32, {num_warps}>;
var<workgroup> smem_l: array<f32, {num_warps}>;
var<workgroup> smem_out: array<f32, {smem_out_len}>;

@compute @workgroup_size({wg_size}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let q_head = wid.x;
    let q_row = wid.y;
    if (q_head >= pc.h_q || q_row >= pc.m) {{
        return;
    }}

    let warp = tid >> 5u;
    let lane = tid & 31u;
    let half_dim = pc.head_dim >> 1u;
    let ratio = pc.h_q / pc.h_kv;
    let kv_head = q_head / ratio;
    let kv_end = pc.kv_start_pos + q_row + 1u;
    var kv_begin: u32 = 0u;
    if (pc.sliding_window > 0u && kv_end > pc.sliding_window) {{
        kv_begin = kv_end - pc.sliding_window;
    }}

    let q_base = (q_row * pc.h_q + q_head) * pc.head_dim;
    var q0 = vec2<f32>(0.0);
    var q1 = vec2<f32>(0.0);
    var q2 = vec2<f32>(0.0);
    var q3 = vec2<f32>(0.0);
    if (lane < half_dim) {{
        let d = q_base + lane * 2u;
        q0 = vec2<f32>(Q[d], Q[d + 1u]);
    }}
    if (half_dim > 32u && lane + 32u < half_dim) {{
        let d = q_base + (lane + 32u) * 2u;
        q1 = vec2<f32>(Q[d], Q[d + 1u]);
    }}
    if (half_dim > 64u && lane + 64u < half_dim) {{
        let d = q_base + (lane + 64u) * 2u;
        q2 = vec2<f32>(Q[d], Q[d + 1u]);
    }}
    if (half_dim > 96u && lane + 96u < half_dim) {{
        let d = q_base + (lane + 96u) * 2u;
        q3 = vec2<f32>(Q[d], Q[d + 1u]);
    }}

    var m_w: f32 = -1.0e30;
    var l_w: f32 = 0.0;
    var acc0 = vec2<f32>(0.0);
    var acc1 = vec2<f32>(0.0);
    var acc2 = vec2<f32>(0.0);
    var acc3 = vec2<f32>(0.0);

    for (var t = kv_begin + warp; t < kv_end; t = t + {num_warps}u) {{
        let kv_row = (kv_head * pc.max_seq + t) * half_dim;
        var dot: f32 = 0.0;
        if (lane < half_dim) {{
            let kp = unpack2x16float(K_cache[kv_row + lane]);
            dot = dot + q0.x * kp.x + q0.y * kp.y;
        }}
        if (half_dim > 32u && lane + 32u < half_dim) {{
            let kp = unpack2x16float(K_cache[kv_row + lane + 32u]);
            dot = dot + q1.x * kp.x + q1.y * kp.y;
        }}
        if (half_dim > 64u && lane + 64u < half_dim) {{
            let kp = unpack2x16float(K_cache[kv_row + lane + 64u]);
            dot = dot + q2.x * kp.x + q2.y * kp.y;
        }}
        if (half_dim > 96u && lane + 96u < half_dim) {{
            let kp = unpack2x16float(K_cache[kv_row + lane + 96u]);
            dot = dot + q3.x * kp.x + q3.y * kp.y;
        }}

        var score = subgroupAdd(dot) * pc.scale;
        if (pc.softcap > 0.0) {{
            score = pc.softcap * tanh(score / pc.softcap);
        }}

        let m_new = max(m_w, score);
        let alpha = exp(m_w - m_new);
        let p = exp(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        if (lane < half_dim) {{
            let vp = unpack2x16float(V_cache[kv_row + lane]);
            acc0 = acc0 * alpha + p * vp;
        }}
        if (half_dim > 32u && lane + 32u < half_dim) {{
            let vp = unpack2x16float(V_cache[kv_row + lane + 32u]);
            acc1 = acc1 * alpha + p * vp;
        }}
        if (half_dim > 64u && lane + 64u < half_dim) {{
            let vp = unpack2x16float(V_cache[kv_row + lane + 64u]);
            acc2 = acc2 * alpha + p * vp;
        }}
        if (half_dim > 96u && lane + 96u < half_dim) {{
            let vp = unpack2x16float(V_cache[kv_row + lane + 96u]);
            acc3 = acc3 * alpha + p * vp;
        }}
    }}

    if (lane == 0u) {{
        smem_m[warp] = m_w;
        smem_l[warp] = l_w;
    }}
    let sm_base = warp * 256u;
    if (lane < half_dim) {{
        let idx = sm_base + lane * 2u;
        smem_out[idx] = acc0.x;
        smem_out[idx + 1u] = acc0.y;
    }}
    if (half_dim > 32u && lane + 32u < half_dim) {{
        let idx = sm_base + (lane + 32u) * 2u;
        smem_out[idx] = acc1.x;
        smem_out[idx + 1u] = acc1.y;
    }}
    if (half_dim > 64u && lane + 64u < half_dim) {{
        let idx = sm_base + (lane + 64u) * 2u;
        smem_out[idx] = acc2.x;
        smem_out[idx + 1u] = acc2.y;
    }}
    if (half_dim > 96u && lane + 96u < half_dim) {{
        let idx = sm_base + (lane + 96u) * 2u;
        smem_out[idx] = acc3.x;
        smem_out[idx + 1u] = acc3.y;
    }}
    workgroupBarrier();

    if (warp == 0u) {{
        var m_glob: f32 = -1.0e30;
        for (var w = 0u; w < {num_warps}u; w = w + 1u) {{
            if (smem_l[w] > 0.0) {{
                m_glob = max(m_glob, smem_m[w]);
            }}
        }}
        var l_glob: f32 = 0.0;
        var o0 = vec2<f32>(0.0);
        var o1 = vec2<f32>(0.0);
        var o2 = vec2<f32>(0.0);
        var o3 = vec2<f32>(0.0);
        for (var w = 0u; w < {num_warps}u; w = w + 1u) {{
            let lw = smem_l[w];
            if (lw > 0.0) {{
                let sw = exp(smem_m[w] - m_glob);
                l_glob = l_glob + lw * sw;
                let sb = w * 256u;
                if (lane < half_dim) {{
                    let idx = sb + lane * 2u;
                    o0 = o0 + sw * vec2<f32>(smem_out[idx], smem_out[idx + 1u]);
                }}
                if (half_dim > 32u && lane + 32u < half_dim) {{
                    let idx = sb + (lane + 32u) * 2u;
                    o1 = o1 + sw * vec2<f32>(smem_out[idx], smem_out[idx + 1u]);
                }}
                if (half_dim > 64u && lane + 64u < half_dim) {{
                    let idx = sb + (lane + 64u) * 2u;
                    o2 = o2 + sw * vec2<f32>(smem_out[idx], smem_out[idx + 1u]);
                }}
                if (half_dim > 96u && lane + 96u < half_dim) {{
                    let idx = sb + (lane + 96u) * 2u;
                    o3 = o3 + sw * vec2<f32>(smem_out[idx], smem_out[idx + 1u]);
                }}
            }}
        }}
        let inv_l = select(0.0, 1.0 / l_glob, l_glob > 0.0);
        if (lane < half_dim) {{
            let d = q_base + lane * 2u;
            Out[d] = o0.x * inv_l;
            Out[d + 1u] = o0.y * inv_l;
        }}
        if (half_dim > 32u && lane + 32u < half_dim) {{
            let d = q_base + (lane + 32u) * 2u;
            Out[d] = o1.x * inv_l;
            Out[d + 1u] = o1.y * inv_l;
        }}
        if (half_dim > 64u && lane + 64u < half_dim) {{
            let d = q_base + (lane + 64u) * 2u;
            Out[d] = o2.x * inv_l;
            Out[d + 1u] = o2.y * inv_l;
        }}
        if (half_dim > 96u && lane + 96u < half_dim) {{
            let d = q_base + (lane + 96u) * 2u;
            Out[d] = o3.x * inv_l;
            Out[d + 1u] = o3.y * inv_l;
        }}
    }}
}}
"#
                )
            } else {
                format!(
                    r#"
struct Pc {{
    m: u32,
    h_q: u32,
    h_kv: u32,
    head_dim: u32,
    max_seq: u32,
    kv_start_pos: u32,
    sliding_window: u32,
    scale: f32,
    softcap: f32,
}}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K_cache: array<f32>;
@group(0) @binding(2) var<storage, read> V_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_m: array<f32, {num_warps}>;
var<workgroup> smem_l: array<f32, {num_warps}>;
var<workgroup> smem_out: array<f32, {smem_out_len}>;

@compute @workgroup_size({wg_size}, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {{
    let tid = lid.x;
    let q_head = wid.x;
    let q_row = wid.y;
    if (q_head >= pc.h_q || q_row >= pc.m) {{
        return;
    }}

    let warp = tid >> 5u;
    let lane = tid & 31u;
    let hd = pc.head_dim;
    let ratio = pc.h_q / pc.h_kv;
    let kv_head = q_head / ratio;
    let kv_end = pc.kv_start_pos + q_row + 1u;
    var kv_begin: u32 = 0u;
    if (pc.sliding_window > 0u && kv_end > pc.sliding_window) {{
        kv_begin = kv_end - pc.sliding_window;
    }}

    let q_base = (q_row * pc.h_q + q_head) * hd;
    var q0: f32 = 0.0; var q1: f32 = 0.0; var q2: f32 = 0.0; var q3: f32 = 0.0;
    var q4: f32 = 0.0; var q5: f32 = 0.0; var q6: f32 = 0.0; var q7: f32 = 0.0;
    if (lane < hd) {{ q0 = Q[q_base + lane]; }}
    if (lane + 32u < hd) {{ q1 = Q[q_base + lane + 32u]; }}
    if (hd > 64u) {{
        if (lane + 64u < hd) {{ q2 = Q[q_base + lane + 64u]; }}
        if (lane + 96u < hd) {{ q3 = Q[q_base + lane + 96u]; }}
    }}
    if (hd > 128u) {{
        if (lane + 128u < hd) {{ q4 = Q[q_base + lane + 128u]; }}
        if (lane + 160u < hd) {{ q5 = Q[q_base + lane + 160u]; }}
        if (lane + 192u < hd) {{ q6 = Q[q_base + lane + 192u]; }}
        if (lane + 224u < hd) {{ q7 = Q[q_base + lane + 224u]; }}
    }}

    var m_w: f32 = -1.0e30;
    var l_w: f32 = 0.0;
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;

    for (var t = kv_begin + warp; t < kv_end; t = t + {num_warps}u) {{
        let kv_row = (kv_head * pc.max_seq + t) * hd;
        var dot: f32 = 0.0;
        if (lane < hd) {{ dot = dot + q0 * K_cache[kv_row + lane]; }}
        if (lane + 32u < hd) {{ dot = dot + q1 * K_cache[kv_row + lane + 32u]; }}
        if (hd > 64u) {{
            if (lane + 64u < hd) {{ dot = dot + q2 * K_cache[kv_row + lane + 64u]; }}
            if (lane + 96u < hd) {{ dot = dot + q3 * K_cache[kv_row + lane + 96u]; }}
        }}
        if (hd > 128u) {{
            if (lane + 128u < hd) {{ dot = dot + q4 * K_cache[kv_row + lane + 128u]; }}
            if (lane + 160u < hd) {{ dot = dot + q5 * K_cache[kv_row + lane + 160u]; }}
            if (lane + 192u < hd) {{ dot = dot + q6 * K_cache[kv_row + lane + 192u]; }}
            if (lane + 224u < hd) {{ dot = dot + q7 * K_cache[kv_row + lane + 224u]; }}
        }}

        var score = subgroupAdd(dot) * pc.scale;
        if (pc.softcap > 0.0) {{
            score = pc.softcap * tanh(score / pc.softcap);
        }}

        let m_new = max(m_w, score);
        let alpha = exp(m_w - m_new);
        let p = exp(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        if (lane < hd) {{ a0 = a0 * alpha + p * V_cache[kv_row + lane]; }}
        if (lane + 32u < hd) {{ a1 = a1 * alpha + p * V_cache[kv_row + lane + 32u]; }}
        if (hd > 64u) {{
            if (lane + 64u < hd) {{ a2 = a2 * alpha + p * V_cache[kv_row + lane + 64u]; }}
            if (lane + 96u < hd) {{ a3 = a3 * alpha + p * V_cache[kv_row + lane + 96u]; }}
        }}
        if (hd > 128u) {{
            if (lane + 128u < hd) {{ a4 = a4 * alpha + p * V_cache[kv_row + lane + 128u]; }}
            if (lane + 160u < hd) {{ a5 = a5 * alpha + p * V_cache[kv_row + lane + 160u]; }}
            if (lane + 192u < hd) {{ a6 = a6 * alpha + p * V_cache[kv_row + lane + 192u]; }}
            if (lane + 224u < hd) {{ a7 = a7 * alpha + p * V_cache[kv_row + lane + 224u]; }}
        }}
    }}

    if (lane == 0u) {{
        smem_m[warp] = m_w;
        smem_l[warp] = l_w;
    }}
    let sm_base = warp * 256u;
    if (lane < hd) {{ smem_out[sm_base + lane] = a0; }}
    if (lane + 32u < hd) {{ smem_out[sm_base + lane + 32u] = a1; }}
    if (hd > 64u) {{
        if (lane + 64u < hd) {{ smem_out[sm_base + lane + 64u] = a2; }}
        if (lane + 96u < hd) {{ smem_out[sm_base + lane + 96u] = a3; }}
    }}
    if (hd > 128u) {{
        if (lane + 128u < hd) {{ smem_out[sm_base + lane + 128u] = a4; }}
        if (lane + 160u < hd) {{ smem_out[sm_base + lane + 160u] = a5; }}
        if (lane + 192u < hd) {{ smem_out[sm_base + lane + 192u] = a6; }}
        if (lane + 224u < hd) {{ smem_out[sm_base + lane + 224u] = a7; }}
    }}
    workgroupBarrier();

    if (warp == 0u) {{
        var m_glob: f32 = -1.0e30;
        for (var w = 0u; w < {num_warps}u; w = w + 1u) {{
            if (smem_l[w] > 0.0) {{
                m_glob = max(m_glob, smem_m[w]);
            }}
        }}
        var l_glob: f32 = 0.0;
        var o0: f32 = 0.0; var o1: f32 = 0.0; var o2: f32 = 0.0; var o3: f32 = 0.0;
        var o4: f32 = 0.0; var o5: f32 = 0.0; var o6: f32 = 0.0; var o7: f32 = 0.0;
        for (var w = 0u; w < {num_warps}u; w = w + 1u) {{
            let lw = smem_l[w];
            if (lw > 0.0) {{
                let sw = exp(smem_m[w] - m_glob);
                l_glob = l_glob + lw * sw;
                let sb = w * 256u;
                if (lane < hd) {{ o0 = o0 + sw * smem_out[sb + lane]; }}
                if (lane + 32u < hd) {{ o1 = o1 + sw * smem_out[sb + lane + 32u]; }}
                if (hd > 64u) {{
                    if (lane + 64u < hd) {{ o2 = o2 + sw * smem_out[sb + lane + 64u]; }}
                    if (lane + 96u < hd) {{ o3 = o3 + sw * smem_out[sb + lane + 96u]; }}
                }}
                if (hd > 128u) {{
                    if (lane + 128u < hd) {{ o4 = o4 + sw * smem_out[sb + lane + 128u]; }}
                    if (lane + 160u < hd) {{ o5 = o5 + sw * smem_out[sb + lane + 160u]; }}
                    if (lane + 192u < hd) {{ o6 = o6 + sw * smem_out[sb + lane + 192u]; }}
                    if (lane + 224u < hd) {{ o7 = o7 + sw * smem_out[sb + lane + 224u]; }}
                }}
            }}
        }}
        let inv_l = select(0.0, 1.0 / l_glob, l_glob > 0.0);
        if (lane < hd) {{ Out[q_base + lane] = o0 * inv_l; }}
        if (lane + 32u < hd) {{ Out[q_base + lane + 32u] = o1 * inv_l; }}
        if (hd > 64u) {{
            if (lane + 64u < hd) {{ Out[q_base + lane + 64u] = o2 * inv_l; }}
            if (lane + 96u < hd) {{ Out[q_base + lane + 96u] = o3 * inv_l; }}
        }}
        if (hd > 128u) {{
            if (lane + 128u < hd) {{ Out[q_base + lane + 128u] = o4 * inv_l; }}
            if (lane + 160u < hd) {{ Out[q_base + lane + 160u] = o5 * inv_l; }}
            if (lane + 192u < hd) {{ Out[q_base + lane + 192u] = o6 * inv_l; }}
            if (lane + 224u < hd) {{ Out[q_base + lane + 224u] = o7 * inv_l; }}
        }}
    }}
}}
"#
                )
            }
        }
        AttnSubgroupMode::DynamicSubgroup => {
            if is_f16_kv {
                r#"
struct Pc {
    m: u32,
    h_q: u32,
    h_kv: u32,
    head_dim: u32,
    max_seq: u32,
    kv_start_pos: u32,
    sliding_window: u32,
    scale: f32,
    softcap: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K_cache: array<u32>;
@group(0) @binding(2) var<storage, read> V_cache: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_q: array<f32, 256>;
var<workgroup> smem_m: array<f32, 8>;
var<workgroup> smem_l: array<f32, 8>;
var<workgroup> smem_out: array<f32, 2048>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {
    let tid = lid.x;
    let q_head = wid.x;
    let q_row = wid.y;
    if (q_head >= pc.h_q || q_row >= pc.m) {
        return;
    }

    let half_dim = pc.head_dim >> 1u;
    let ratio = pc.h_q / pc.h_kv;
    let kv_head = q_head / ratio;
    let kv_end = pc.kv_start_pos + q_row + 1u;
    var kv_begin: u32 = 0u;
    if (pc.sliding_window > 0u && kv_end > pc.sliding_window) {
        kv_begin = kv_end - pc.sliding_window;
    }

    let q_base = (q_row * pc.h_q + q_head) * pc.head_dim;
    for (var d = tid; d < pc.head_dim; d = d + 64u) {
        smem_q[d] = Q[q_base + d];
    }
    workgroupBarrier();

    let sg_id = tid / sg_size;
    let num_sgs = 64u / sg_size;

    var m_sg: f32 = -1.0e30;
    var l_sg: f32 = 0.0;
    var acc = array<vec2<f32>, 16>();

    for (var t = kv_begin + sg_id; t < kv_end; t = t + num_sgs) {
        let kv_row = (kv_head * pc.max_seq + t) * half_dim;
        var dot: f32 = 0.0;
        for (var i = 0u; i < 16u; i = i + 1u) {
            let dp = sg_lane + i * sg_size;
            if (dp >= half_dim) { break; }
            let kp = unpack2x16float(K_cache[kv_row + dp]);
            dot = dot + smem_q[dp * 2u] * kp.x + smem_q[dp * 2u + 1u] * kp.y;
        }
        var score = subgroupAdd(dot) * pc.scale;
        if (pc.softcap > 0.0) {
            score = pc.softcap * tanh(score / pc.softcap);
        }
        let m_new = max(m_sg, score);
        let alpha = exp(m_sg - m_new);
        let p = exp(score - m_new);
        l_sg = l_sg * alpha + p;
        m_sg = m_new;

        for (var i = 0u; i < 16u; i = i + 1u) {
            let dp = sg_lane + i * sg_size;
            if (dp >= half_dim) { break; }
            let vp = unpack2x16float(V_cache[kv_row + dp]);
            acc[i] = acc[i] * alpha + p * vp;
        }
    }

    if (sg_lane == 0u) {
        smem_m[sg_id] = m_sg;
        smem_l[sg_id] = l_sg;
    }
    let sm_base = sg_id * 256u;
    for (var i = 0u; i < 16u; i = i + 1u) {
        let dp = sg_lane + i * sg_size;
        if (dp >= half_dim) { break; }
        smem_out[sm_base + dp * 2u] = acc[i].x;
        smem_out[sm_base + dp * 2u + 1u] = acc[i].y;
    }
    workgroupBarrier();

    var m_glob: f32 = -1.0e30;
    for (var s = 0u; s < num_sgs; s = s + 1u) {
        if (smem_l[s] > 0.0) {
            m_glob = max(m_glob, smem_m[s]);
        }
    }
    var l_glob: f32 = 0.0;
    for (var s = 0u; s < num_sgs; s = s + 1u) {
        let ls = smem_l[s];
        if (ls > 0.0) {
            l_glob = l_glob + ls * exp(smem_m[s] - m_glob);
        }
    }
    let inv_l = select(0.0, 1.0 / l_glob, l_glob > 0.0);
    for (var d = tid; d < pc.head_dim; d = d + 64u) {
        var o: f32 = 0.0;
        for (var s = 0u; s < num_sgs; s = s + 1u) {
            if (smem_l[s] > 0.0) {
                o = o + exp(smem_m[s] - m_glob) * smem_out[s * 256u + d];
            }
        }
        Out[q_base + d] = o * inv_l;
    }
}
"#
                .to_owned()
            } else {
                r#"
struct Pc {
    m: u32,
    h_q: u32,
    h_kv: u32,
    head_dim: u32,
    max_seq: u32,
    kv_start_pos: u32,
    sliding_window: u32,
    scale: f32,
    softcap: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K_cache: array<f32>;
@group(0) @binding(2) var<storage, read> V_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_q: array<f32, 256>;
var<workgroup> smem_m: array<f32, 8>;
var<workgroup> smem_l: array<f32, 8>;
var<workgroup> smem_out: array<f32, 2048>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {
    let tid = lid.x;
    let q_head = wid.x;
    let q_row = wid.y;
    if (q_head >= pc.h_q || q_row >= pc.m) {
        return;
    }

    let hd = pc.head_dim;
    let ratio = pc.h_q / pc.h_kv;
    let kv_head = q_head / ratio;
    let kv_end = pc.kv_start_pos + q_row + 1u;
    var kv_begin: u32 = 0u;
    if (pc.sliding_window > 0u && kv_end > pc.sliding_window) {
        kv_begin = kv_end - pc.sliding_window;
    }

    let q_base = (q_row * pc.h_q + q_head) * hd;
    for (var d = tid; d < hd; d = d + 64u) {
        smem_q[d] = Q[q_base + d];
    }
    workgroupBarrier();

    let sg_id = tid / sg_size;
    let num_sgs = 64u / sg_size;

    var m_sg: f32 = -1.0e30;
    var l_sg: f32 = 0.0;
    var acc = array<f32, 32>();

    for (var t = kv_begin + sg_id; t < kv_end; t = t + num_sgs) {
        let kv_row = (kv_head * pc.max_seq + t) * hd;
        var dot: f32 = 0.0;
        for (var i = 0u; i < 32u; i = i + 1u) {
            let d = sg_lane + i * sg_size;
            if (d >= hd) { break; }
            dot = dot + smem_q[d] * K_cache[kv_row + d];
        }
        var score = subgroupAdd(dot) * pc.scale;
        if (pc.softcap > 0.0) {
            score = pc.softcap * tanh(score / pc.softcap);
        }
        let m_new = max(m_sg, score);
        let alpha = exp(m_sg - m_new);
        let p = exp(score - m_new);
        l_sg = l_sg * alpha + p;
        m_sg = m_new;

        for (var i = 0u; i < 32u; i = i + 1u) {
            let d = sg_lane + i * sg_size;
            if (d >= hd) { break; }
            acc[i] = acc[i] * alpha + p * V_cache[kv_row + d];
        }
    }

    if (sg_lane == 0u) {
        smem_m[sg_id] = m_sg;
        smem_l[sg_id] = l_sg;
    }
    let sm_base = sg_id * 256u;
    for (var i = 0u; i < 32u; i = i + 1u) {
        let d = sg_lane + i * sg_size;
        if (d >= hd) { break; }
        smem_out[sm_base + d] = acc[i];
    }
    workgroupBarrier();

    var m_glob: f32 = -1.0e30;
    for (var s = 0u; s < num_sgs; s = s + 1u) {
        if (smem_l[s] > 0.0) {
            m_glob = max(m_glob, smem_m[s]);
        }
    }
    var l_glob: f32 = 0.0;
    for (var s = 0u; s < num_sgs; s = s + 1u) {
        let ls = smem_l[s];
        if (ls > 0.0) {
            l_glob = l_glob + ls * exp(smem_m[s] - m_glob);
        }
    }
    let inv_l = select(0.0, 1.0 / l_glob, l_glob > 0.0);
    for (var d = tid; d < hd; d = d + 64u) {
        var o: f32 = 0.0;
        for (var s = 0u; s < num_sgs; s = s + 1u) {
            if (smem_l[s] > 0.0) {
                o = o + exp(smem_m[s] - m_glob) * smem_out[s * 256u + d];
            }
        }
        Out[q_base + d] = o * inv_l;
    }
}
"#
                .to_owned()
            }
        }
        AttnSubgroupMode::PortableFallback => {
            if is_f16_kv {
                r#"
struct Pc {
    m: u32,
    h_q: u32,
    h_kv: u32,
    head_dim: u32,
    max_seq: u32,
    kv_start_pos: u32,
    sliding_window: u32,
    scale: f32,
    softcap: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K_cache: array<u32>;
@group(0) @binding(2) var<storage, read> V_cache: array<u32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_qk: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let q_head = wid.x;
    let q_row = wid.y;
    if (q_head >= pc.h_q || q_row >= pc.m) {
        return;
    }

    let half_dim = pc.head_dim >> 1u;
    let ratio = pc.h_q / pc.h_kv;
    let kv_head = q_head / ratio;
    let kv_end = pc.kv_start_pos + q_row + 1u;
    var kv_begin: u32 = 0u;
    if (pc.sliding_window > 0u && kv_end > pc.sliding_window) {
        kv_begin = kv_end - pc.sliding_window;
    }

    let q_base = (q_row * pc.h_q + q_head) * pc.head_dim;
    var q0 = vec2<f32>(0.0);
    var q1 = vec2<f32>(0.0);
    if (tid < half_dim) { q0 = vec2<f32>(Q[q_base + tid * 2u], Q[q_base + tid * 2u + 1u]); }
    if (tid + 64u < half_dim) { q1 = vec2<f32>(Q[q_base + (tid + 64u) * 2u], Q[q_base + (tid + 64u) * 2u + 1u]); }

    var m_state: f32 = -1.0e30;
    var l_state: f32 = 0.0;
    var acc0 = vec2<f32>(0.0);
    var acc1 = vec2<f32>(0.0);

    for (var t = kv_begin; t < kv_end; t = t + 1u) {
        let kv_row = (kv_head * pc.max_seq + t) * half_dim;
        var qk_part: f32 = 0.0;
        if (tid < half_dim) {
            let kp = unpack2x16float(K_cache[kv_row + tid]);
            qk_part = qk_part + q0.x * kp.x + q0.y * kp.y;
        }
        if (tid + 64u < half_dim) {
            let kp = unpack2x16float(K_cache[kv_row + tid + 64u]);
            qk_part = qk_part + q1.x * kp.x + q1.y * kp.y;
        }

        smem_qk[tid] = qk_part;
        workgroupBarrier();
        if (tid < 32u) { smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 32u]; }
        workgroupBarrier();
        if (tid < 16u) { smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 16u]; }
        workgroupBarrier();
        if (tid < 8u) { smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 8u]; }
        workgroupBarrier();
        if (tid < 4u) { smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 4u]; }
        workgroupBarrier();
        if (tid < 2u) { smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 2u]; }
        workgroupBarrier();

        var score = (smem_qk[0] + smem_qk[1]) * pc.scale;
        workgroupBarrier();
        if (pc.softcap > 0.0) {
            score = pc.softcap * tanh(score / pc.softcap);
        }

        let m_new = max(m_state, score);
        let alpha = exp(m_state - m_new);
        let p = exp(score - m_new);
        l_state = l_state * alpha + p;
        m_state = m_new;

        if (tid < half_dim) {
            let vp = unpack2x16float(V_cache[kv_row + tid]);
            acc0 = acc0 * alpha + p * vp;
        }
        if (tid + 64u < half_dim) {
            let vp = unpack2x16float(V_cache[kv_row + tid + 64u]);
            acc1 = acc1 * alpha + p * vp;
        }
    }

    let inv_l = select(0.0, 1.0 / l_state, l_state > 0.0);
    if (tid < half_dim) {
        Out[q_base + tid * 2u] = acc0.x * inv_l;
        Out[q_base + tid * 2u + 1u] = acc0.y * inv_l;
    }
    if (tid + 64u < half_dim) {
        Out[q_base + (tid + 64u) * 2u] = acc1.x * inv_l;
        Out[q_base + (tid + 64u) * 2u + 1u] = acc1.y * inv_l;
    }
}
"#
                .to_owned()
            } else {
                r#"
struct Pc {
    m: u32,
    h_q: u32,
    h_kv: u32,
    head_dim: u32,
    max_seq: u32,
    kv_start_pos: u32,
    sliding_window: u32,
    scale: f32,
    softcap: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K_cache: array<f32>;
@group(0) @binding(2) var<storage, read> V_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> Out: array<f32>;

var<workgroup> smem_qk: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let q_head = wid.x;
    let q_row = wid.y;
    if (q_head >= pc.h_q || q_row >= pc.m) {
        return;
    }

    let ratio = pc.h_q / pc.h_kv;
    let kv_head = q_head / ratio;
    let kv_end = pc.kv_start_pos + q_row + 1u;
    var kv_begin: u32 = 0u;
    if (pc.sliding_window > 0u && kv_end > pc.sliding_window) {
        kv_begin = kv_end - pc.sliding_window;
    }

    let q_base = (q_row * pc.h_q + q_head) * pc.head_dim;
    var q_reg = vec4<f32>(0.0);
    if (tid < pc.head_dim) { q_reg.x = Q[q_base + tid]; }
    if (tid + 64u < pc.head_dim) { q_reg.y = Q[q_base + tid + 64u]; }
    if (tid + 128u < pc.head_dim) { q_reg.z = Q[q_base + tid + 128u]; }
    if (tid + 192u < pc.head_dim) { q_reg.w = Q[q_base + tid + 192u]; }

    var m_state: f32 = -1.0e30;
    var l_state: f32 = 0.0;
    var acc = vec4<f32>(0.0);

    for (var t = kv_begin; t < kv_end; t = t + 1u) {
        let kv_row = (kv_head * pc.max_seq + t) * pc.head_dim;
        var qk_part: f32 = 0.0;
        if (tid < pc.head_dim) { qk_part = qk_part + q_reg.x * K_cache[kv_row + tid]; }
        if (tid + 64u < pc.head_dim) { qk_part = qk_part + q_reg.y * K_cache[kv_row + tid + 64u]; }
        if (tid + 128u < pc.head_dim) { qk_part = qk_part + q_reg.z * K_cache[kv_row + tid + 128u]; }
        if (tid + 192u < pc.head_dim) { qk_part = qk_part + q_reg.w * K_cache[kv_row + tid + 192u]; }

        smem_qk[tid] = qk_part;
        workgroupBarrier();
        if (tid < 32u) { smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 32u]; }
        workgroupBarrier();
        if (tid < 16u) { smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 16u]; }
        workgroupBarrier();
        if (tid < 8u) { smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 8u]; }
        workgroupBarrier();
        if (tid < 4u) { smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 4u]; }
        workgroupBarrier();
        if (tid < 2u) { smem_qk[tid] = smem_qk[tid] + smem_qk[tid + 2u]; }
        workgroupBarrier();

        var score = (smem_qk[0] + smem_qk[1]) * pc.scale;
        workgroupBarrier();
        if (pc.softcap > 0.0) {
            score = pc.softcap * tanh(score / pc.softcap);
        }

        let m_new = max(m_state, score);
        let alpha = exp(m_state - m_new);
        let p = exp(score - m_new);
        l_state = l_state * alpha + p;
        m_state = m_new;

        if (tid < pc.head_dim) { acc.x = acc.x * alpha + p * V_cache[kv_row + tid]; }
        if (tid + 64u < pc.head_dim) { acc.y = acc.y * alpha + p * V_cache[kv_row + tid + 64u]; }
        if (tid + 128u < pc.head_dim) { acc.z = acc.z * alpha + p * V_cache[kv_row + tid + 128u]; }
        if (tid + 192u < pc.head_dim) { acc.w = acc.w * alpha + p * V_cache[kv_row + tid + 192u]; }
    }

    let inv_l = select(0.0, 1.0 / l_state, l_state > 0.0);
    if (tid < pc.head_dim) { Out[q_base + tid] = acc.x * inv_l; }
    if (tid + 64u < pc.head_dim) { Out[q_base + tid + 64u] = acc.y * inv_l; }
    if (tid + 128u < pc.head_dim) { Out[q_base + tid + 128u] = acc.z * inv_l; }
    if (tid + 192u < pc.head_dim) { Out[q_base + tid + 192u] = acc.w * inv_l; }
}
"#
                .to_owned()
            }
        }
    }
}

/// BF16 KV-cache variant of [`wgsl_attention_online_softmax`]. The cache uses
/// the same two-values-per-`u32` layout as F16, but each half-word is a BF16
/// bit pattern rather than IEEE-754 binary16.
pub fn wgsl_attention_online_softmax_bf16(sg_mode: AttnSubgroupMode, is_decode: bool) -> String {
    let source = wgsl_attention_online_softmax(true, sg_mode, is_decode)
        .replace("unpack2x16float(K_cache[", "unpack2_bf16(K_cache[")
        .replace("unpack2x16float(V_cache[", "unpack2_bf16(V_cache[");
    source.replace(
        "var<immediate> pc: Pc;",
        r#"var<immediate> pc: Pc;

fn unpack2_bf16(bits: u32) -> vec2<f32> {
    return vec2<f32>(
        bitcast<f32>((bits & 0xFFFFu) << 16u),
        bitcast<f32>(bits & 0xFFFF0000u)
    );
}"#,
    )
}

/// Fused SwiGLU / GeGLU on a merged `[M, 2 * I]` Gate+Up buffer -> `Out[M, I]`.
/// Bindings: `0: GateUp (f32)`, `1: Out (f32)`.
/// Dispatch: `(ceil(M * I / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_gated_act_mul_split() -> &'static str {
    r#"
struct Pc {
    m: u32,
    inter: u32,
    is_geglu: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> GateUp: array<f32>;
@group(0) @binding(1) var<storage, read_write> Out: array<f32>;

fn act_fn(x: f32) -> f32 {
    if (pc.is_geglu != 0u) {
        let k = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + tanh(k));
    }
    return x / (1.0 + exp(-x));
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = pc.m * pc.inter;
    if (idx >= total) {
        return;
    }
    let row = idx / pc.inter;
    let col = idx - row * pc.inter;
    let base = row * (pc.inter * 2u);
    let g = GateUp[base + col];
    let u = GateUp[base + pc.inter + col];
    Out[idx] = act_fn(g) * u;
}
"#
}

/// Fused SwiGLU / GeGLU on separate `[M, I]` Gate and Up buffers -> `Out[M, I]`.
/// Bindings: `0: Gate (f32)`, `1: Up (f32)`, `2: Out (f32)`.
/// Dispatch: `(ceil(M * I / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_gated_act_mul_sep() -> &'static str {
    r#"
struct Pc {
    m: u32,
    inter: u32,
    is_geglu: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Gate: array<f32>;
@group(0) @binding(1) var<storage, read> Up: array<f32>;
@group(0) @binding(2) var<storage, read_write> Out: array<f32>;

fn act_fn(x: f32) -> f32 {
    if (pc.is_geglu != 0u) {
        let k = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + tanh(k));
    }
    return x / (1.0 + exp(-x));
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= pc.m * pc.inter) {
        return;
    }
    Out[idx] = act_fn(Gate[idx]) * Up[idx];
}
"#
}

/// Splits merged `[M, q_dim + 2 * kv_dim]` buffer into contiguous `Q`, `K`, `V`.
/// Bindings: `0: Qkv (f32)`, `1: Q (f32)`, `2: K (f32)`, `3: V (f32)`.
/// Dispatch: `(ceil(M * (q_dim + 2 * kv_dim) / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_split_qkv() -> &'static str {
    r#"
struct Pc {
    m: u32,
    q_dim: u32,
    kv_dim: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> Q: array<f32>;
@group(0) @binding(2) var<storage, read_write> K: array<f32>;
@group(0) @binding(3) var<storage, read_write> V: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_dim = pc.q_dim + 2u * pc.kv_dim;
    let idx = gid.x;
    if (idx >= pc.m * total_dim) {
        return;
    }
    let row = idx / total_dim;
    let col = idx - row * total_dim;
    let val = Qkv[idx];
    if (col < pc.q_dim) {
        Q[row * pc.q_dim + col] = val;
    } else if (col < pc.q_dim + pc.kv_dim) {
        K[row * pc.kv_dim + (col - pc.q_dim)] = val;
    } else {
        V[row * pc.kv_dim + (col - pc.q_dim - pc.kv_dim)] = val;
    }
}
"#
}

/// In-place residual add: `A[i] = A[i] + B[i]`.
/// Bindings: `0: A (f32 read_write)`, `1: B (f32 read)`.
/// Dispatch: `(ceil(n / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_add_in_place() -> &'static str {
    r#"
struct Pc {
    n: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read_write> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < pc.n) {
        A[i] = A[i] + B[i];
    }
}
"#
}

/// In-place logit softcapping: `X[i] = softcap * tanh(X[i] / softcap)`.
/// Bindings: `0: X (f32 read_write)`.
/// Dispatch: `(ceil(n / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_softcap_tanh() -> &'static str {
    r#"
struct Pc {
    n: u32,
    softcap: f32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read_write> X: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < pc.n) {
        X[i] = pc.softcap * tanh(X[i] / pc.softcap);
    }
}
"#
}

/// Converts `[n]` `f32` tensor into packed `F16` (`n / 2` `u32` words) for Tensor Core GEMM.
/// Bindings: `0: Src (f32)`, `1: DstF16 (u32)`.
/// Dispatch: `(ceil((n / 2) / 256), 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_cast_f32_to_f16() -> &'static str {
    r#"
struct Pc {
    n_pairs: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Src: array<f32>;
@group(0) @binding(1) var<storage, read_write> DstF16: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= pc.n_pairs) {
        return;
    }
    let idx = p * 2u;
    DstF16[p] = pack2x16float(vec2<f32>(Src[idx], Src[idx + 1u]));
}
"#
}

/// Parallel GPU Argmax Stage 1: reduces `[N]` `f32` logits into `num_groups` partial `(val, idx)`.
/// Bindings: `0: Logits (f32)`, `1: PartialVals (f32)`, `2: PartialIdxs (u32)`.
/// Dispatch: `(num_groups, 1, 1)`, `@workgroup_size(256, 1, 1)` where `num_groups <= 256`.
pub fn wgsl_argmax_stage1() -> &'static str {
    r#"
struct Pc {
    n: u32,
    num_groups: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> Logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> PartialVals: array<f32>;
@group(0) @binding(2) var<storage, read_write> PartialIdxs: array<u32>;

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.x;
    let stride = pc.num_groups * 256u;
    var best_v: f32 = -3.4028234e38;
    var best_i: u32 = 0u;
    var has_any: bool = false;

    for (var i = wid.x * 256u + tid; i < pc.n; i = i + stride) {
        let v = Logits[i];
        if (!has_any || v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
            has_any = true;
        }
    }

    smem_val[tid] = best_v;
    smem_idx[tid] = best_i;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            let rv = smem_val[tid + s];
            let ri = smem_idx[tid + s];
            let lv = smem_val[tid];
            let li = smem_idx[tid];
            if (rv > lv || (rv == lv && ri < li)) {
                smem_val[tid] = rv;
                smem_idx[tid] = ri;
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        PartialVals[wid.x] = smem_val[0];
        PartialIdxs[wid.x] = smem_idx[0];
    }
}
"#
}

/// Parallel GPU Argmax Stage 2: reduces `num_groups` partials into 1 `u32` token ID!
/// Bindings: `0: PartialVals (f32)`, `1: PartialIdxs (u32)`, `2: OutTokenId (u32)`.
/// Dispatch: `(1, 1, 1)`, `@workgroup_size(256, 1, 1)`.
pub fn wgsl_argmax_stage2() -> &'static str {
    r#"
struct Pc {
    num_groups: u32,
}
var<immediate> pc: Pc;

@group(0) @binding(0) var<storage, read> PartialVals: array<f32>;
@group(0) @binding(1) var<storage, read> PartialIdxs: array<u32>;
@group(0) @binding(2) var<storage, read_write> OutTokenId: array<u32>;

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    if (tid < pc.num_groups) {
        smem_val[tid] = PartialVals[tid];
        smem_idx[tid] = PartialIdxs[tid];
    } else {
        smem_val[tid] = -3.4028234e38;
        smem_idx[tid] = 0xFFFFFFFFu;
    }
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            let rv = smem_val[tid + s];
            let ri = smem_idx[tid + s];
            let lv = smem_val[tid];
            let li = smem_idx[tid];
            if (rv > lv || (rv == lv && ri < li)) {
                smem_val[tid] = rv;
                smem_idx[tid] = ri;
            }
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        OutTokenId[0] = smem_idx[0];
    }
}
"#
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan_fast::shaders::{CompileFlags, compile_wgsl_to_spv};

    #[test]
    fn all_llm_op_shaders_compile_cleanly() {
        let flags = CompileFlags::default();
        let kv_append_bf16 = wgsl_kv_append_bf16();
        let cases: &[(&str, &str)] = &[
            ("embedding", wgsl_embedding()),
            ("rms_norm", wgsl_rms_norm()),
            ("residual_rms_norm", wgsl_residual_rms_norm()),
            ("rope", wgsl_rope()),
            ("kv_append_f16", wgsl_kv_append(true)),
            ("kv_append_bf16", &kv_append_bf16),
            ("kv_append_f32", wgsl_kv_append(false)),
            ("gated_act_mul_split", wgsl_gated_act_mul_split()),
            ("gated_act_mul_sep", wgsl_gated_act_mul_sep()),
            ("split_qkv", wgsl_split_qkv()),
            ("add_in_place", wgsl_add_in_place()),
            ("softcap_tanh", wgsl_softcap_tanh()),
            ("cast_f32_to_f16", wgsl_cast_f32_to_f16()),
            ("argmax_stage1", wgsl_argmax_stage1()),
            ("argmax_stage2", wgsl_argmax_stage2()),
        ];
        for (name, src) in cases {
            compile_wgsl_to_spv(name, src, "main", flags)
                .unwrap_or_else(|e| panic!("failed {name}: {e}"));
        }
        for sub in [false, true] {
            for vec4 in [false, true] {
                let n1 = wgsl_rms_norm_opt(sub, vec4);
                let n2 = wgsl_residual_rms_norm_opt(sub, vec4);
                let f = CompileFlags {
                    spirv_1_6: sub,
                    subgroups: sub,
                    ..Default::default()
                };
                compile_wgsl_to_spv(&format!("rms_norm_sg{sub}_v4{vec4}"), &n1, "main", f)
                    .expect("rms_norm_opt");
                compile_wgsl_to_spv(&format!("res_rms_norm_sg{sub}_v4{vec4}"), &n2, "main", f)
                    .expect("res_rms_norm_opt");
            }
        }
        for is_f16 in [false, true] {
            for (mode, use_sg) in [
                (AttnSubgroupMode::PortableFallback, false),
                (AttnSubgroupMode::DynamicSubgroup, true),
                (AttnSubgroupMode::FixedWave32, true),
            ] {
                for is_dec in [false, true] {
                    let attn = wgsl_attention_online_softmax(is_f16, mode, is_dec);
                    let f = CompileFlags {
                        spirv_1_6: use_sg,
                        subgroups: use_sg,
                        ..Default::default()
                    };
                    compile_wgsl_to_spv(
                        &format!("attn_f16{is_f16}_{mode:?}_dec{is_dec}"),
                        &attn,
                        "main",
                        f,
                    )
                    .expect("attn spv");

                    if is_f16 {
                        let bf16 = wgsl_attention_online_softmax_bf16(mode, is_dec);
                        compile_wgsl_to_spv(
                            &format!("attn_bf16_{mode:?}_dec{is_dec}"),
                            &bf16,
                            "main",
                            f,
                        )
                        .expect("bf16 attn spv");
                    }
                }
            }
        }
    }
}
