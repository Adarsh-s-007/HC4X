//! Pure-Rust SPIR-V 1.6 binary generator for high-occupancy Tensor Core prefill GEMMs via
//! `VK_KHR_cooperative_matrix` (`M=16, N=16, K=16, A=F16, B=F16, C=F32, Result=F32`).
//!
//! All three kernels run `256` threads/workgroup (`8` warps on wave32, `4` warps on AMD wave64)
//! with bank-conflict-free packed-`u32` shared memory (`stride = 20 u32s = 40 f16s = 80 B`),
//! register-prefetched single-stage K-loops, and a zero-staging direct global
//! `OpCooperativeMatrixStoreKHR` interior epilogue (compact `1.0 KiB` `sh_c[256]` fallback for
//! ragged/biased tiles):
//!
//! - `BM = 64, BN = 128, BK = 32`: `sh_a = 5.0 KiB`, `sh_b = 10.0 KiB`, `sh_c = 1.0 KiB`
//!   (`16.0 KiB` total — `3` WGs/SM = `24` warps/SM = `75%` occupancy on Tesla T4).
//! - `BM = 128, BN = 128, BK = 32`: `sh_a = 10.0 KiB`, `sh_b = 10.0 KiB`, `sh_c = 1.0 KiB`
//!   (`21.0 KiB` total — `2` WGs/SM = `16` warps/SM = `50%` occupancy on Tesla T4).
//!
//! Kernels:
//! 1. [`build_coopmat_gemm_f16_spv_cfg`]: Register-prefetched `A_f16 @ B_f16^T (+ Bias)`.
//! 2. [`build_coopmat_gemm_q4k_spv_cfg`]: Fused `A_f16 @ B_Q4K^T (+ Bias)` (`2` threads/row
//!    unpacking `16` weights/thread straight to `sh_b`, overlapping next `A_f16` global loads).
//! 3. [`build_coopmat_gemm_q6k_spv_cfg`]: Fused `A_f16 @ B_Q6K^T (+ Bias)` (`2` threads/row
//!    reusing `ql_lo`/`ql_hi`/`qh` across all `4` quarters of each `128`-weight half, reading
//!    even-aligned `210`-byte blocks cleanly with zero intermediate `dequant_to_f16`).
//!
//! Bindings (descriptor set 0, matching `VulkanFastPipelines` arity `4`):
//! - `0`: `A_f16` (readonly `StorageBuffer` `vec4<u32>[]`, row-major `[M, K/8]`, `K % 8 == 0`)
//! - `1`: `B` (readonly `StorageBuffer`: `vec4<u32>[]` for `F16`/`Q4_K`, `u32[]` for `Q6_K`)
//! - `2`: `Bias` (readonly `StorageBuffer` `f32[]`, length `N` or dummy `16B`)
//! - `3`: `Out` (read-write `StorageBuffer` `f32[]`, row-major `[M, N]`)
//!
//! Push constants (16 bytes): `{ m: u32, k: u32, n: u32, has_bias: u32 }`.
//!
//! Dispatch: `(ceil(N / 128), ceil(M / BM), 1)`.

use std::collections::HashMap;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_6: u32 = 0x0001_0600;
const SPIRV_GENERATOR: u32 = 0x0007_0000;

// Capabilities & Execution
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_COOPERATIVE_MATRIX_KHR: u32 = 6022;

const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

// Storage Classes
const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_STORAGE_BUFFER: u32 = 12;

// Decorations
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;

// Cooperative Matrix KHR constants
const COOP_SCOPE_SUBGROUP: u32 = 3;
const COOP_SCOPE_WORKGROUP: u32 = 2;
const COOP_MEM_SEMANTICS_WG: u32 = 0x108; // AcquireRelease (0x8) | WorkgroupMemory (0x100)
const COOP_LAYOUT_ROW_MAJOR: u32 = 0;
const COOP_LAYOUT_COL_MAJOR: u32 = 1;
const COOP_USE_MATRIX_A: u32 = 0;
const COOP_USE_MATRIX_B: u32 = 1;
const COOP_USE_ACCUMULATOR: u32 = 2;

const SH_STRIDE_U32: u32 = 20; // 40 f16s = 80 bytes (zero 32-bank conflicts)

// Core SPIR-V Opcodes (verified against Khronos spirv-0.4.0+sdk-1.4.341.0)
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_NULL: u16 = 46;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_IADD: u16 = 128;
const OP_FADD: u16 = 129;
const OP_ISUB: u16 = 130;
const OP_FSUB: u16 = 131;
const OP_IMUL: u16 = 132;
const OP_FMUL: u16 = 133;
const OP_LOGICAL_AND: u16 = 167;
const OP_SELECT: u16 = 169;
const OP_IEQUAL: u16 = 170;
const OP_INOT_EQUAL: u16 = 171;
const OP_ULESS_THAN: u16 = 176;
const OP_ULESS_THAN_EQUAL: u16 = 177;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_XOR: u16 = 198;
const OP_BITWISE_AND: u16 = 199;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

// GLSL.std.450 Extended Instruction Opcodes
pub const GLSL_PACK_HALF2X16: u32 = 58;
pub const GLSL_UNPACK_HALF2X16: u32 = 62;

pub const OP_TYPE_COOPERATIVE_MATRIX_KHR: u16 = 4456;
pub const OP_COOPERATIVE_MATRIX_LOAD_KHR: u16 = 4457;
pub const OP_COOPERATIVE_MATRIX_STORE_KHR: u16 = 4458;
pub const OP_COOPERATIVE_MATRIX_MUL_ADD_KHR: u16 = 4459;

/// Precompiled `VK_KHR_cooperative_matrix` tile shape selected per matrix `(M, N)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CoopMatTile {
    /// `BM=64, BN=64, BK=32` (`128` threads, `11.0 KiB` SMEM, `4` WGs/SM on T4).
    Tile64x64,
    /// `BM=64, BN=128, BK=32` (`256` threads, `16.0 KiB` SMEM, `3` WGs/SM on T4).
    Tile64x128,
    /// `BM=128, BN=128, BK=32` (`256` threads, `21.0 KiB` SMEM, `2` WGs/SM on T4).
    Tile128x128,
}

impl CoopMatTile {
    pub const fn bm(self) -> u32 {
        match self {
            Self::Tile64x64 | Self::Tile64x128 => 64,
            Self::Tile128x128 => 128,
        }
    }

    pub const fn bn(self) -> u32 {
        match self {
            Self::Tile64x64 => 64,
            Self::Tile64x128 | Self::Tile128x128 => 128,
        }
    }
}

/// SM-aware tile selector avoiding 40-SM starvation on narrow LLM projections (`N = 1536..2560`)
/// while retaining `128×128` peak Tensor Core utilization on large GEMMs and merged `gate_up`.
pub fn select_coopmat_tile(m: u32, n: u32) -> CoopMatTile {
    let wgs_128x128 = m.div_ceil(128) * n.div_ceil(128);
    if m >= 96 && wgs_128x128 >= 80 {
        return CoopMatTile::Tile128x128;
    }
    let wgs_64x128 = m.div_ceil(64) * n.div_ceil(128);
    if wgs_64x128 >= 80 {
        return CoopMatTile::Tile64x128;
    }
    CoopMatTile::Tile64x64
}

/// Compile-time tile & subgroup geometry for a `VK_KHR_cooperative_matrix` kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoopConfig {
    pub bm: u32,
    pub bn: u32,
    pub local_size: u32,
    pub subgroup_size: u32,
    pub num_warps: u32,
    pub wm_tiles: u32,
    pub wn_tiles: u32,
    pub acc_m: u32,
    pub acc_n: u32,
}

impl CoopConfig {
    /// Constructs a validated config for `(bm, bn)` in `{(64, 64), (64, 128), (128, 128)}`
    /// and `subgroup_size` in `{32, 64}`.
    pub const fn new_tile(bm: u32, bn: u32, subgroup_size: u32) -> Self {
        let is_bm128 = bm >= 96;
        let is_bn64 = bn < 96;
        let eff_bn = if is_bn64 { 64 } else { 128 };
        let eff_bm = if is_bn64 || !is_bm128 { 64 } else { 128 };
        let local_size = if is_bn64 { 128 } else { 256 };
        let eff_sg = if subgroup_size == 64 { 64 } else { 32 };
        let num_warps = local_size / eff_sg;
        let (wm_tiles, wn_tiles) = match (eff_bm, eff_bn, eff_sg) {
            (64, 64, 32) => (2, 2),   // 4 warps -> 32x32/warp (2x2 = 4 accumulators/warp)
            (64, 64, 64) => (1, 2),   // 2 wave64 -> 64x32/warp (4x2 = 8 accumulators/warp)
            (128, 128, 32) => (4, 2), // 8 warps -> 32x64/warp (2x4 = 8 accumulators/warp)
            (64, 128, 32) => (2, 4),  // 8 warps -> 32x32/warp (2x2 = 4 accumulators/warp)
            (128, 128, 64) => (2, 2), // 4 wave64 -> 64x64/warp (4x4 = 16 accumulators/warp)
            _ => (2, 2),              // 4 wave64 -> 32x64/warp (2x4 = 8 accumulators/warp)
        };
        let acc_m = eff_bm / (wm_tiles * 16);
        let acc_n = eff_bn / (wn_tiles * 16);
        Self {
            bm: eff_bm,
            bn: eff_bn,
            local_size,
            subgroup_size: eff_sg,
            num_warps,
            wm_tiles,
            wn_tiles,
            acc_m,
            acc_n,
        }
    }

    /// Constructs a validated `256`-thread config for `bm` in `{64, 128}`, `bn = 128`,
    /// and `subgroup_size` in `{32, 64}`.
    pub const fn new(bm: u32, subgroup_size: u32) -> Self {
        Self::new_tile(bm, 128, subgroup_size)
    }

    /// Total workgroup shared memory bytes (`sh_a + sh_b + sh_c[256]`).
    pub const fn smem_bytes(self) -> u32 {
        (self.bm * SH_STRIDE_U32 + self.bn * SH_STRIDE_U32 + 256) * 4
    }

    const fn a_row_steps(self) -> &'static [u32] {
        if self.local_size == 128 {
            &[0, 32]
        } else if self.bm == 128 {
            &[0, 64]
        } else {
            &[0]
        }
    }

    const fn b_row_steps(self) -> &'static [u32] {
        if self.local_size == 128 {
            &[0, 32]
        } else {
            &[0, 64]
        }
    }
}

struct SpvBuilder {
    next_id: u32,
    caps: Vec<u32>,
    exts: Vec<u32>,
    ext_imports: Vec<u32>,
    entry_modes: Vec<u32>,
    decos: Vec<u32>,
    types_consts: Vec<u32>,
    func: Vec<u32>,
    u32_consts: HashMap<u32, u32>,
    f32_consts: HashMap<u32, u32>,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            next_id: 1,
            caps: Vec::new(),
            exts: Vec::new(),
            ext_imports: Vec::new(),
            entry_modes: Vec::new(),
            decos: Vec::new(),
            types_consts: Vec::new(),
            func: Vec::new(),
            u32_consts: HashMap::new(),
            f32_consts: HashMap::new(),
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit(buf: &mut Vec<u32>, op: u16, words: &[u32]) {
        let wc = (words.len() + 1) as u32;
        buf.push((wc << 16) | u32::from(op));
        buf.extend_from_slice(words);
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while !bytes.len().is_multiple_of(4) {
            bytes.push(0);
        }
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    fn finish(self) -> Vec<u32> {
        let mut out = Vec::with_capacity(
            5 + self.caps.len()
                + self.exts.len()
                + self.ext_imports.len()
                + 3
                + self.entry_modes.len()
                + self.decos.len()
                + self.types_consts.len()
                + self.func.len(),
        );
        out.extend_from_slice(&[SPIRV_MAGIC, SPIRV_VERSION_1_6, SPIRV_GENERATOR, self.next_id, 0]);
        out.extend_from_slice(&self.caps);
        out.extend_from_slice(&self.exts);
        out.extend_from_slice(&self.ext_imports);
        // OpMemoryModel Logical GLSL450
        Self::emit(&mut out, OP_MEMORY_MODEL, &[0, 1]);
        out.extend_from_slice(&self.entry_modes);
        out.extend_from_slice(&self.decos);
        out.extend_from_slice(&self.types_consts);
        out.extend_from_slice(&self.func);
        out
    }

    fn dec(&mut self, target: u32, decoration: u32, extra: &[u32]) {
        let mut w = Vec::with_capacity(2 + extra.len());
        w.push(target);
        w.push(decoration);
        w.extend_from_slice(extra);
        Self::emit(&mut self.decos, OP_DECORATE, &w);
    }

    fn member_dec(&mut self, target: u32, member: u32, decoration: u32, extra: &[u32]) {
        let mut w = Vec::with_capacity(3 + extra.len());
        w.push(target);
        w.push(member);
        w.push(decoration);
        w.extend_from_slice(extra);
        Self::emit(&mut self.decos, OP_MEMBER_DECORATE, &w);
    }

    fn c_u32(&mut self, ty_u32: u32, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.id();
        Self::emit(&mut self.types_consts, OP_CONSTANT, &[ty_u32, id, val]);
        self.u32_consts.insert(val, id);
        id
    }

    fn c_f32(&mut self, ty_f32: u32, val: f32) -> u32 {
        let bits = val.to_bits();
        if let Some(&id) = self.f32_consts.get(&bits) {
            return id;
        }
        let id = self.id();
        Self::emit(&mut self.types_consts, OP_CONSTANT, &[ty_f32, id, bits]);
        self.f32_consts.insert(bits, id);
        id
    }

    fn const_zero(&mut self, ty: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.types_consts, OP_CONSTANT_NULL, &[ty, id]);
        id
    }

    fn ptr_ty(&mut self, sc: u32, pointee: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.types_consts, OP_TYPE_POINTER, &[id, sc, pointee]);
        id
    }

    fn op1(&mut self, op: u16, res_ty: u32, a: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, op, &[res_ty, id, a]);
        id
    }

    fn op2(&mut self, op: u16, res_ty: u32, a: u32, b: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, op, &[res_ty, id, a, b]);
        id
    }

    fn op3(&mut self, op: u16, res_ty: u32, a: u32, b: u32, c: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, op, &[res_ty, id, a, b, c]);
        id
    }

    fn ext1(&mut self, ext_id: u32, inst: u32, res_ty: u32, a: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, OP_EXT_INST, &[res_ty, id, ext_id, inst, a]);
        id
    }

    fn extract(&mut self, res_ty: u32, composite: u32, idx: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, OP_COMPOSITE_EXTRACT, &[res_ty, id, composite, idx]);
        id
    }

    fn load(&mut self, res_ty: u32, ptr: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, OP_LOAD, &[res_ty, id, ptr]);
        id
    }

    fn store(&mut self, ptr: u32, obj: u32) {
        Self::emit(&mut self.func, OP_STORE, &[ptr, obj]);
    }

    fn access1(&mut self, ptr_ty: u32, base: u32, idx0: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, OP_ACCESS_CHAIN, &[ptr_ty, id, base, idx0]);
        id
    }

    fn access2(&mut self, ptr_ty: u32, base: u32, idx0: u32, idx1: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, OP_ACCESS_CHAIN, &[ptr_ty, id, base, idx0, idx1]);
        id
    }

    fn fn_var(&mut self, ptr_ty: u32) -> u32 {
        let id = self.id();
        Self::emit(&mut self.func, OP_VARIABLE, &[ptr_ty, id, SC_FUNCTION]);
        id
    }

    fn label(&mut self, lbl: u32) {
        Self::emit(&mut self.func, OP_LABEL, &[lbl]);
    }

    fn br(&mut self, target: u32) {
        Self::emit(&mut self.func, OP_BRANCH, &[target]);
    }

    fn br_cond(&mut self, cond: u32, t_lbl: u32, f_lbl: u32) {
        Self::emit(&mut self.func, OP_BRANCH_CONDITIONAL, &[cond, t_lbl, f_lbl]);
    }

    fn wg_barrier(&mut self, ty_u32: u32) {
        let sc = self.c_u32(ty_u32, COOP_SCOPE_WORKGROUP);
        let mem = self.c_u32(ty_u32, COOP_MEM_SEMANTICS_WG);
        Self::emit(&mut self.func, OP_CONTROL_BARRIER, &[sc, sc, mem]);
    }
}

struct CoopCommon {
    cfg: CoopConfig,
    ty_bool: u32,
    ty_u32: u32,
    ty_f32: u32,
    ty_v2f32: u32,
    ty_v3u32: u32,
    ty_v4u32: u32,
    ty_mat_a: u32,
    ty_mat_b: u32,
    ty_mat_c: u32,
    c_mat_c_zero: u32,
    c_v4u32_zero: u32,
    glsl_ext: u32,
    ptr_pc_u32: u32,
    ptr_sb_u32: u32,
    ptr_sb_v4u32: u32,
    ptr_sb_f32: u32,
    ptr_wg_u32: u32,
    ptr_wg_f32: u32,
    ptr_fn_u32: u32,
    ptr_fn_v4u32: u32,
    var_lid: u32,
    var_wid: u32,
    var_pc: u32,
    var_a: u32,
    var_b: u32,
    var_bias: u32,
    var_out: u32,
    var_sha: u32,
    var_shb: u32,
    var_shc: u32,
    fv_acc: Vec<Vec<u32>>,
    // Populated strictly AFTER all OpVariable(Function) declarations by `emit_coopmat_coords`:
    pc_m: u32,
    pc_k: u32,
    pc_n: u32,
    pc_hb: u32,
    has_bias_b: u32,
    k_v4: u32,
    tid: u32,
    m_base: u32,
    n_base: u32,
    warp_id: u32,
    wm_rows: Vec<u32>,
    wn_cols: Vec<u32>,
    wm_20: Vec<u32>,
    wn_20: Vec<u32>,
    r_base: u32,
    col_v4: u32,
    col_u32: u32,
}

fn init_coopmat_prelude(b: &mut SpvBuilder, cfg: CoopConfig, b_is_u32: bool) -> CoopCommon {
    for cap in [
        CAP_SHADER,
        CAP_FLOAT16,
        CAP_STORAGE_BUFFER_16BIT_ACCESS,
        CAP_COOPERATIVE_MATRIX_KHR,
    ] {
        SpvBuilder::emit(&mut b.caps, OP_CAPABILITY, &[cap]);
    }
    let ext_words = SpvBuilder::encode_str("SPV_KHR_cooperative_matrix");
    SpvBuilder::emit(&mut b.exts, OP_EXTENSION, &ext_words);

    let glsl_ext = b.id();
    SpvBuilder::emit(
        &mut b.ext_imports,
        OP_EXT_INST_IMPORT,
        &[&[glsl_ext][..], &SpvBuilder::encode_str("GLSL.std.450")].concat(),
    );

    let ty_void = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VOID, &[ty_void]);
    let ty_bool = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_BOOL, &[ty_bool]);
    let ty_u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_INT, &[ty_u32, 32, 0]);
    let ty_f16 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[ty_f16, 16]);
    let ty_f32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FLOAT, &[ty_f32, 32]);
    let ty_v2f32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v2f32, ty_f32, 2]);
    let ty_v3u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v3u32, ty_u32, 3]);
    let ty_v4u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_VECTOR, &[ty_v4u32, ty_u32, 4]);
    let ty_fn = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_FUNCTION, &[ty_fn, ty_void]);

    let c16 = b.c_u32(ty_u32, 16);
    let c_sha_len = b.c_u32(ty_u32, cfg.bm * SH_STRIDE_U32);
    let c_shb_len = b.c_u32(ty_u32, cfg.bn * SH_STRIDE_U32);
    let c_shc_len = b.c_u32(ty_u32, 256);

    let c_scope_sg = b.c_u32(ty_u32, COOP_SCOPE_SUBGROUP);
    let c_use_a = b.c_u32(ty_u32, COOP_USE_MATRIX_A);
    let c_use_b = b.c_u32(ty_u32, COOP_USE_MATRIX_B);
    let c_use_c = b.c_u32(ty_u32, COOP_USE_ACCUMULATOR);
    let c_v4u32_zero = b.const_zero(ty_v4u32);

    let ty_mat_a = b.id();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_COOPERATIVE_MATRIX_KHR,
        &[ty_mat_a, ty_f16, c_scope_sg, c16, c16, c_use_a],
    );
    let ty_mat_b = b.id();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_COOPERATIVE_MATRIX_KHR,
        &[ty_mat_b, ty_f16, c_scope_sg, c16, c16, c_use_b],
    );
    let ty_mat_c = b.id();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_COOPERATIVE_MATRIX_KHR,
        &[ty_mat_c, ty_f32, c_scope_sg, c16, c16, c_use_c],
    );
    let c_mat_c_zero = b.const_zero(ty_mat_c);

    // Storage buffer & push constant structs
    let ty_rta_v4u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_RUNTIME_ARRAY, &[ty_rta_v4u32, ty_v4u32]);
    b.dec(ty_rta_v4u32, DEC_ARRAY_STRIDE, &[16]);

    let ty_buf_v4u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &[ty_buf_v4u32, ty_rta_v4u32]);
    b.dec(ty_buf_v4u32, DEC_BLOCK, &[]);
    b.member_dec(ty_buf_v4u32, 0, DEC_OFFSET, &[0]);

    let ty_rta_u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_RUNTIME_ARRAY, &[ty_rta_u32, ty_u32]);
    b.dec(ty_rta_u32, DEC_ARRAY_STRIDE, &[4]);

    let ty_buf_u32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &[ty_buf_u32, ty_rta_u32]);
    b.dec(ty_buf_u32, DEC_BLOCK, &[]);
    b.member_dec(ty_buf_u32, 0, DEC_OFFSET, &[0]);

    let ty_rta_f32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_RUNTIME_ARRAY, &[ty_rta_f32, ty_f32]);
    b.dec(ty_rta_f32, DEC_ARRAY_STRIDE, &[4]);

    let ty_buf_f32 = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_STRUCT, &[ty_buf_f32, ty_rta_f32]);
    b.dec(ty_buf_f32, DEC_BLOCK, &[]);
    b.member_dec(ty_buf_f32, 0, DEC_OFFSET, &[0]);

    let ty_pc_struct = b.id();
    SpvBuilder::emit(
        &mut b.types_consts,
        OP_TYPE_STRUCT,
        &[ty_pc_struct, ty_u32, ty_u32, ty_u32, ty_u32],
    );
    b.dec(ty_pc_struct, DEC_BLOCK, &[]);
    for (idx, off) in [(0, 0), (1, 4), (2, 8), (3, 12)] {
        b.member_dec(ty_pc_struct, idx, DEC_OFFSET, &[off]);
    }

    let ty_arr_sha = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_ARRAY, &[ty_arr_sha, ty_u32, c_sha_len]);
    let ty_arr_shb = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_ARRAY, &[ty_arr_shb, ty_u32, c_shb_len]);
    let ty_arr_shc = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_TYPE_ARRAY, &[ty_arr_shc, ty_f32, c_shc_len]);

    let ptr_in_v3u32 = b.ptr_ty(SC_INPUT, ty_v3u32);
    let ptr_pc_struct = b.ptr_ty(SC_PUSH_CONSTANT, ty_pc_struct);
    let ptr_pc_u32 = b.ptr_ty(SC_PUSH_CONSTANT, ty_u32);
    let ptr_sb_buf_v4u32 = b.ptr_ty(SC_STORAGE_BUFFER, ty_buf_v4u32);
    let ptr_sb_buf_u32 = b.ptr_ty(SC_STORAGE_BUFFER, ty_buf_u32);
    let ptr_sb_u32 = b.ptr_ty(SC_STORAGE_BUFFER, ty_u32);
    let ptr_sb_v4u32 = b.ptr_ty(SC_STORAGE_BUFFER, ty_v4u32);
    let ptr_sb_buf_f32 = b.ptr_ty(SC_STORAGE_BUFFER, ty_buf_f32);
    let ptr_sb_f32 = b.ptr_ty(SC_STORAGE_BUFFER, ty_f32);
    let ptr_wg_arr_sha = b.ptr_ty(SC_WORKGROUP, ty_arr_sha);
    let ptr_wg_arr_shb = b.ptr_ty(SC_WORKGROUP, ty_arr_shb);
    let ptr_wg_u32 = b.ptr_ty(SC_WORKGROUP, ty_u32);
    let ptr_wg_arr_shc = b.ptr_ty(SC_WORKGROUP, ty_arr_shc);
    let ptr_wg_f32 = b.ptr_ty(SC_WORKGROUP, ty_f32);
    let ptr_fn_u32 = b.ptr_ty(SC_FUNCTION, ty_u32);
    let ptr_fn_v4u32 = b.ptr_ty(SC_FUNCTION, ty_v4u32);
    let ptr_fn_mat_c = b.ptr_ty(SC_FUNCTION, ty_mat_c);

    let var_lid = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_in_v3u32, var_lid, SC_INPUT]);
    b.dec(var_lid, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_ID]);

    let var_wid = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_in_v3u32, var_wid, SC_INPUT]);
    b.dec(var_wid, DEC_BUILTIN, &[BUILTIN_WORKGROUP_ID]);

    let var_pc = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_pc_struct, var_pc, SC_PUSH_CONSTANT]);

    let var_a = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_sb_buf_v4u32, var_a, SC_STORAGE_BUFFER]);
    b.dec(var_a, DEC_DESCRIPTOR_SET, &[0]);
    b.dec(var_a, DEC_BINDING, &[0]);
    b.dec(var_a, DEC_NON_WRITABLE, &[]);

    let var_b = b.id();
    let ptr_b = if b_is_u32 { ptr_sb_buf_u32 } else { ptr_sb_buf_v4u32 };
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_b, var_b, SC_STORAGE_BUFFER]);
    b.dec(var_b, DEC_DESCRIPTOR_SET, &[0]);
    b.dec(var_b, DEC_BINDING, &[1]);
    b.dec(var_b, DEC_NON_WRITABLE, &[]);

    let var_bias = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_sb_buf_f32, var_bias, SC_STORAGE_BUFFER]);
    b.dec(var_bias, DEC_DESCRIPTOR_SET, &[0]);
    b.dec(var_bias, DEC_BINDING, &[2]);
    b.dec(var_bias, DEC_NON_WRITABLE, &[]);

    let var_out = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_sb_buf_f32, var_out, SC_STORAGE_BUFFER]);
    b.dec(var_out, DEC_DESCRIPTOR_SET, &[0]);
    b.dec(var_out, DEC_BINDING, &[3]);

    let var_sha = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_wg_arr_sha, var_sha, SC_WORKGROUP]);
    let var_shb = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_wg_arr_shb, var_shb, SC_WORKGROUP]);
    let var_shc = b.id();
    SpvBuilder::emit(&mut b.types_consts, OP_VARIABLE, &[ptr_wg_arr_shc, var_shc, SC_WORKGROUP]);

    let fn_main = b.id();
    SpvBuilder::emit(
        &mut b.entry_modes,
        OP_ENTRY_POINT,
        &[
            &[EXEC_MODEL_GL_COMPUTE, fn_main][..],
            &SpvBuilder::encode_str("main"),
            &[
                var_lid, var_wid, var_pc, var_a, var_b, var_bias, var_out, var_sha, var_shb,
                var_shc,
            ],
        ]
        .concat(),
    );
    SpvBuilder::emit(
        &mut b.entry_modes,
        OP_EXECUTION_MODE,
        &[fn_main, EXEC_MODE_LOCAL_SIZE, cfg.local_size, 1, 1],
    );

    SpvBuilder::emit(&mut b.func, OP_FUNCTION, &[ty_void, fn_main, 0, ty_fn]);
    let lbl_entry = b.id();
    b.label(lbl_entry);

    let mut fv_acc = Vec::with_capacity(cfg.acc_m as usize);
    for _ in 0..cfg.acc_m {
        let mut row = Vec::with_capacity(cfg.acc_n as usize);
        for _ in 0..cfg.acc_n {
            row.push(b.fn_var(ptr_fn_mat_c));
        }
        fv_acc.push(row);
    }

    CoopCommon {
        cfg,
        ty_bool,
        ty_u32,
        ty_f32,
        ty_v2f32,
        ty_v3u32,
        ty_v4u32,
        ty_mat_a,
        ty_mat_b,
        ty_mat_c,
        c_mat_c_zero,
        c_v4u32_zero,
        glsl_ext,
        ptr_pc_u32,
        ptr_sb_u32,
        ptr_sb_v4u32,
        ptr_sb_f32,
        ptr_wg_u32,
        ptr_wg_f32,
        ptr_fn_u32,
        ptr_fn_v4u32,
        var_lid,
        var_wid,
        var_pc,
        var_a,
        var_b,
        var_bias,
        var_out,
        var_sha,
        var_shb,
        var_shc,
        fv_acc,
        pc_m: 0,
        pc_k: 0,
        pc_n: 0,
        pc_hb: 0,
        has_bias_b: 0,
        k_v4: 0,
        tid: 0,
        m_base: 0,
        n_base: 0,
        warp_id: 0,
        wm_rows: Vec::new(),
        wn_cols: Vec::new(),
        wm_20: Vec::new(),
        wn_20: Vec::new(),
        r_base: 0,
        col_v4: 0,
        col_u32: 0,
    }
}

/// Initializes accumulators, push constants, and workgroup/subgroup coordinates strictly
/// AFTER all `OpVariable(Function)` declarations in the entry block.
fn emit_coopmat_coords(b: &mut SpvBuilder, cc: &mut CoopCommon) {
    let cfg = cc.cfg;
    let c0 = b.c_u32(cc.ty_u32, 0);
    let c2 = b.c_u32(cc.ty_u32, 2);
    let c3 = b.c_u32(cc.ty_u32, 3);
    let c_sg_shift = b.c_u32(cc.ty_u32, cfg.subgroup_size.trailing_zeros());
    let c_wn_shift = b.c_u32(cc.ty_u32, cfg.wn_tiles.trailing_zeros());
    let c_wn_mask = b.c_u32(cc.ty_u32, cfg.wn_tiles - 1);
    let c_wm_tile_elems = b.c_u32(cc.ty_u32, cfg.acc_m * 16);
    let c_wn_tile_elems = b.c_u32(cc.ty_u32, cfg.acc_n * 16);
    let c_20 = b.c_u32(cc.ty_u32, SH_STRIDE_U32);
    let c_bm = b.c_u32(cc.ty_u32, cfg.bm);
    let c_bn = b.c_u32(cc.ty_u32, cfg.bn);

    for row_accs in &cc.fv_acc {
        for &fv in row_accs {
            b.store(fv, cc.c_mat_c_zero);
        }
    }

    let pm = b.access1(cc.ptr_pc_u32, cc.var_pc, c0);
    cc.pc_m = b.load(cc.ty_u32, pm);
    let c1 = b.c_u32(cc.ty_u32, 1);
    let pk = b.access1(cc.ptr_pc_u32, cc.var_pc, c1);
    cc.pc_k = b.load(cc.ty_u32, pk);
    let pn = b.access1(cc.ptr_pc_u32, cc.var_pc, c2);
    cc.pc_n = b.load(cc.ty_u32, pn);
    let phb = b.access1(cc.ptr_pc_u32, cc.var_pc, c3);
    cc.pc_hb = b.load(cc.ty_u32, phb);
    cc.has_bias_b = b.op2(OP_INOT_EQUAL, cc.ty_bool, cc.pc_hb, c0);
    cc.k_v4 = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, cc.pc_k, c3);

    let lid_v = b.load(cc.ty_v3u32, cc.var_lid);
    let wid_v = b.load(cc.ty_v3u32, cc.var_wid);
    cc.tid = b.extract(cc.ty_u32, lid_v, 0);
    let wid_x = b.extract(cc.ty_u32, wid_v, 0);
    let wid_y = b.extract(cc.ty_u32, wid_v, 1);

    cc.m_base = b.op2(OP_IMUL, cc.ty_u32, wid_y, c_bm);
    cc.n_base = b.op2(OP_IMUL, cc.ty_u32, wid_x, c_bn);

    cc.warp_id = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, cc.tid, c_sg_shift);
    let warp_m = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, cc.warp_id, c_wn_shift);
    let warp_n = b.op2(OP_BITWISE_AND, cc.ty_u32, cc.warp_id, c_wn_mask);
    let wm_base = b.op2(OP_IMUL, cc.ty_u32, warp_m, c_wm_tile_elems);
    let wn_base = b.op2(OP_IMUL, cc.ty_u32, warp_n, c_wn_tile_elems);

    cc.wm_rows = (0..cfg.acc_m)
        .map(|r| {
            if r == 0 {
                wm_base
            } else {
                let off = b.c_u32(cc.ty_u32, r * 16);
                b.op2(OP_IADD, cc.ty_u32, wm_base, off)
            }
        })
        .collect();
    cc.wn_cols = (0..cfg.acc_n)
        .map(|c| {
            if c == 0 {
                wn_base
            } else {
                let off = b.c_u32(cc.ty_u32, c * 16);
                b.op2(OP_IADD, cc.ty_u32, wn_base, off)
            }
        })
        .collect();
    cc.wm_20 = cc
        .wm_rows
        .iter()
        .map(|&mr| b.op2(OP_IMUL, cc.ty_u32, mr, c_20))
        .collect();
    cc.wn_20 = cc
        .wn_cols
        .iter()
        .map(|&nc| b.op2(OP_IMUL, cc.ty_u32, nc, c_20))
        .collect();

    cc.r_base = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, cc.tid, c2);
    cc.col_v4 = b.op2(OP_BITWISE_AND, cc.ty_u32, cc.tid, c3);
    cc.col_u32 = b.op2(OP_SHL, cc.ty_u32, cc.col_v4, c2);
}

/// Emits a 128-bit `vec4<u32>` global load with bounds guard into a `Function` variable `fv_dst`.
#[allow(clippy::too_many_arguments)]
fn emit_load_v4_guarded(
    b: &mut SpvBuilder,
    cc: &CoopCommon,
    var_src: u32,
    base_coord: u32,
    limit_coord: u32,
    row_step: u32,
    gk8: u32,
    gk_ok: u32,
    fv_dst: u32,
) {
    let c0 = b.c_u32(cc.ty_u32, 0);
    let r = if row_step == 0 {
        cc.r_base
    } else {
        let step_c = b.c_u32(cc.ty_u32, row_step);
        b.op2(OP_IADD, cc.ty_u32, cc.r_base, step_c)
    };
    let g_coord = b.op2(OP_IADD, cc.ty_u32, base_coord, r);
    let g_ok = b.op2(OP_ULESS_THAN, cc.ty_bool, g_coord, limit_coord);
    let all_ok = b.op2(OP_LOGICAL_AND, cc.ty_bool, g_ok, gk_ok);

    let lbl_then = b.id();
    let lbl_else = b.id();
    let lbl_merge = b.id();
    SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_merge, 0]);
    b.br_cond(all_ok, lbl_then, lbl_else);

    b.label(lbl_then);
    let row_v4_off = b.op2(OP_IMUL, cc.ty_u32, g_coord, cc.k_v4);
    let v4_off = b.op2(OP_IADD, cc.ty_u32, row_v4_off, gk8);
    let src_p = b.access2(cc.ptr_sb_v4u32, var_src, c0, v4_off);
    let v4_val = b.load(cc.ty_v4u32, src_p);
    b.store(fv_dst, v4_val);
    b.br(lbl_merge);

    b.label(lbl_else);
    b.store(fv_dst, cc.c_v4u32_zero);
    b.br(lbl_merge);

    b.label(lbl_merge);
}

/// Writes a `vec4<u32>` as `4` coalesced `32-bit` `OpStore`s into packed `array<u32>` SMEM.
fn emit_store_v4_sh_u32(
    b: &mut SpvBuilder,
    cc: &CoopCommon,
    var_sh: u32,
    row_step: u32,
    v4_val: u32,
) {
    let c20 = b.c_u32(cc.ty_u32, SH_STRIDE_U32);
    let r = if row_step == 0 {
        cc.r_base
    } else {
        let step_c = b.c_u32(cc.ty_u32, row_step);
        b.op2(OP_IADD, cc.ty_u32, cc.r_base, step_c)
    };
    let r_20 = b.op2(OP_IMUL, cc.ty_u32, r, c20);
    let base_idx = b.op2(OP_IADD, cc.ty_u32, r_20, cc.col_u32);
    for w in 0..4u32 {
        let word = b.extract(cc.ty_u32, v4_val, w);
        let idx = if w == 0 {
            base_idx
        } else {
            let w_c = b.c_u32(cc.ty_u32, w);
            b.op2(OP_IADD, cc.ty_u32, base_idx, w_c)
        };
        let dst_p = b.access1(cc.ptr_wg_u32, var_sh, idx);
        b.store(dst_p, word);
    }
}

/// Executes `kk = 0` and `kk = 16` (`8` `u32`s) `OpCooperativeMatrixMulAddKHR` steps
/// reading packed-`u32` shared memory with `Stride = 20 u32s`.
fn emit_mma_bk32(b: &mut SpvBuilder, cc: &CoopCommon) {
    let cfg = cc.cfg;
    let c8 = b.c_u32(cc.ty_u32, 8);
    let c20 = b.c_u32(cc.ty_u32, SH_STRIDE_U32);
    let c_layout_row = b.c_u32(cc.ty_u32, COOP_LAYOUT_ROW_MAJOR);
    let c_layout_col = b.c_u32(cc.ty_u32, COOP_LAYOUT_COL_MAJOR);

    for kk_u32 in [0u32, 8u32] {
        let mut ma = Vec::with_capacity(cfg.acc_m as usize);
        for r in 0..cfg.acc_m as usize {
            let idx = if kk_u32 == 0 {
                cc.wm_20[r]
            } else {
                b.op2(OP_IADD, cc.ty_u32, cc.wm_20[r], c8)
            };
            let pa = b.access1(cc.ptr_wg_u32, cc.var_sha, idx);
            let m_id = b.id();
            SpvBuilder::emit(
                &mut b.func,
                OP_COOPERATIVE_MATRIX_LOAD_KHR,
                &[cc.ty_mat_a, m_id, pa, c_layout_row, c20],
            );
            ma.push(m_id);
        }
        let mut mb = Vec::with_capacity(cfg.acc_n as usize);
        for c in 0..cfg.acc_n as usize {
            let idx = if kk_u32 == 0 {
                cc.wn_20[c]
            } else {
                b.op2(OP_IADD, cc.ty_u32, cc.wn_20[c], c8)
            };
            let pb = b.access1(cc.ptr_wg_u32, cc.var_shb, idx);
            let m_id = b.id();
            SpvBuilder::emit(
                &mut b.func,
                OP_COOPERATIVE_MATRIX_LOAD_KHR,
                &[cc.ty_mat_b, m_id, pb, c_layout_col, c20],
            );
            mb.push(m_id);
        }
        for r in 0..cfg.acc_m as usize {
            for c in 0..cfg.acc_n as usize {
                let cur = b.load(cc.ty_mat_c, cc.fv_acc[r][c]);
                let nxt = b.op3(
                    OP_COOPERATIVE_MATRIX_MUL_ADD_KHR,
                    cc.ty_mat_c,
                    ma[r],
                    mb[c],
                    cur,
                );
                b.store(cc.fv_acc[r][c], nxt);
            }
        }
    }
}

/// Shared direct interior epilogue + compact `sh_c[256]` (1.0 KiB) cooperative ragged/bias fallback.
fn emit_coopmat_epilogue(b: &mut SpvBuilder, cc: &CoopCommon) {
    let cfg = cc.cfg;
    let c0 = b.c_u32(cc.ty_u32, 0);
    let c3 = b.c_u32(cc.ty_u32, 3);
    let c4 = b.c_u32(cc.ty_u32, 4);
    let c15 = b.c_u32(cc.ty_u32, 15);
    let c16 = b.c_u32(cc.ty_u32, 16);
    let c_bm = b.c_u32(cc.ty_u32, cfg.bm);
    let c_bn = b.c_u32(cc.ty_u32, cfg.bn);
    let c_layout_row = b.c_u32(cc.ty_u32, COOP_LAYOUT_ROW_MAJOR);

    // Direct global OpCooperativeMatrixStoreKHR when tile is in-bounds, unbiased, and N % 4 == 0.
    let m_end = b.op2(OP_IADD, cc.ty_u32, cc.m_base, c_bm);
    let n_end = b.op2(OP_IADD, cc.ty_u32, cc.n_base, c_bn);
    let m_full = b.op2(OP_ULESS_THAN_EQUAL, cc.ty_bool, m_end, cc.pc_m);
    let n_full = b.op2(OP_ULESS_THAN_EQUAL, cc.ty_bool, n_end, cc.pc_n);
    let no_bias = b.op2(OP_IEQUAL, cc.ty_bool, cc.pc_hb, c0);
    let n_rem4 = b.op2(OP_BITWISE_AND, cc.ty_u32, cc.pc_n, c3);
    let n_al4 = b.op2(OP_IEQUAL, cc.ty_bool, n_rem4, c0);
    let mn_full = b.op2(OP_LOGICAL_AND, cc.ty_bool, m_full, n_full);
    let bn_ok = b.op2(OP_LOGICAL_AND, cc.ty_bool, no_bias, n_al4);
    let fast_ok = b.op2(OP_LOGICAL_AND, cc.ty_bool, mn_full, bn_ok);

    let lbl_fast_ep = b.id();
    let lbl_slow_ep = b.id();
    let lbl_ep_done = b.id();
    SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_ep_done, 0]);
    b.br_cond(fast_ok, lbl_fast_ep, lbl_slow_ep);

    b.label(lbl_fast_ep);
    for (r, &wm_r) in cc.wm_rows.iter().enumerate() {
        let gm_tile = b.op2(OP_IADD, cc.ty_u32, cc.m_base, wm_r);
        let row_off = b.op2(OP_IMUL, cc.ty_u32, gm_tile, cc.pc_n);
        for (c, &wn_c) in cc.wn_cols.iter().enumerate() {
            let gn_tile = b.op2(OP_IADD, cc.ty_u32, cc.n_base, wn_c);
            let out_off = b.op2(OP_IADD, cc.ty_u32, row_off, gn_tile);
            let out_p = b.access2(cc.ptr_sb_f32, cc.var_out, c0, out_off);
            let acc = b.load(cc.ty_mat_c, cc.fv_acc[r][c]);
            SpvBuilder::emit(
                &mut b.func,
                OP_COOPERATIVE_MATRIX_STORE_KHR,
                &[out_p, acc, c_layout_row, cc.pc_n],
            );
        }
    }
    b.br(lbl_ep_done);

    // Compact 1.0 KiB `sh_c[256]` sequential-per-warp store + cooperative scatter
    // (1 elem/thread for 256-thread tiles, 2 elems/thread for 128-thread `Tile64x64`).
    b.label(lbl_slow_ep);
    let shc_p0 = b.access1(cc.ptr_wg_f32, cc.var_shc, c0);
    let scatter_passes: &[u32] = if cfg.local_size == 128 {
        &[0, 128]
    } else {
        &[0]
    };

    for r in 0..cfg.acc_m as usize {
        for c in 0..cfg.acc_n as usize {
            for w_turn in 0..cfg.num_warps {
                let c_wt = b.c_u32(cc.ty_u32, w_turn);
                let is_wt = b.op2(OP_IEQUAL, cc.ty_bool, cc.warp_id, c_wt);
                let lbl_wt_then = b.id();
                let lbl_wt_merge = b.id();
                SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_wt_merge, 0]);
                b.br_cond(is_wt, lbl_wt_then, lbl_wt_merge);

                b.label(lbl_wt_then);
                let acc = b.load(cc.ty_mat_c, cc.fv_acc[r][c]);
                SpvBuilder::emit(
                    &mut b.func,
                    OP_COOPERATIVE_MATRIX_STORE_KHR,
                    &[shc_p0, acc, c_layout_row, c16],
                );
                b.br(lbl_wt_merge);

                b.label(lbl_wt_merge);
                b.wg_barrier(cc.ty_u32);

                let wm_turn = w_turn / cfg.wn_tiles;
                let wn_turn = w_turn % cfg.wn_tiles;
                let wm_off = wm_turn * (cfg.acc_m * 16) + (r as u32) * 16;
                let wn_off = wn_turn * (cfg.acc_n * 16) + (c as u32) * 16;
                let c_wm = b.c_u32(cc.ty_u32, wm_off);
                let c_wn = b.c_u32(cc.ty_u32, wn_off);
                let gm_tile = b.op2(OP_IADD, cc.ty_u32, cc.m_base, c_wm);
                let gn_tile = b.op2(OP_IADD, cc.ty_u32, cc.n_base, c_wn);

                for &base_off in scatter_passes {
                    let e_idx = if base_off == 0 {
                        cc.tid
                    } else {
                        let c_off = b.c_u32(cc.ty_u32, base_off);
                        b.op2(OP_IADD, cc.ty_u32, cc.tid, c_off)
                    };
                    let er = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, e_idx, c4);
                    let ec = b.op2(OP_BITWISE_AND, cc.ty_u32, e_idx, c15);
                    let shc_p = b.access1(cc.ptr_wg_f32, cc.var_shc, e_idx);

                    let gm = b.op2(OP_IADD, cc.ty_u32, gm_tile, er);
                    let gn = b.op2(OP_IADD, cc.ty_u32, gn_tile, ec);
                    let m_ok = b.op2(OP_ULESS_THAN, cc.ty_bool, gm, cc.pc_m);
                    let n_ok = b.op2(OP_ULESS_THAN, cc.ty_bool, gn, cc.pc_n);
                    let out_ok = b.op2(OP_LOGICAL_AND, cc.ty_bool, m_ok, n_ok);

                    let lbl_out_then = b.id();
                    let lbl_out_merge = b.id();
                    SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_out_merge, 0]);
                    b.br_cond(out_ok, lbl_out_then, lbl_out_merge);

                    b.label(lbl_out_then);
                    let val = b.load(cc.ty_f32, shc_p);
                    let gm_n = b.op2(OP_IMUL, cc.ty_u32, gm, cc.pc_n);
                    let out_off = b.op2(OP_IADD, cc.ty_u32, gm_n, gn);
                    let out_p = b.access2(cc.ptr_sb_f32, cc.var_out, c0, out_off);

                    let lbl_bs_then = b.id();
                    let lbl_bs_else = b.id();
                    let lbl_bs_merge = b.id();
                    SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_bs_merge, 0]);
                    b.br_cond(cc.has_bias_b, lbl_bs_then, lbl_bs_else);
                    b.label(lbl_bs_then);
                    let bias_p = b.access2(cc.ptr_sb_f32, cc.var_bias, c0, gn);
                    let bias_v = b.load(cc.ty_f32, bias_p);
                    let sum_v = b.op2(OP_FADD, cc.ty_f32, val, bias_v);
                    b.store(out_p, sum_v);
                    b.br(lbl_bs_merge);
                    b.label(lbl_bs_else);
                    b.store(out_p, val);
                    b.br(lbl_bs_merge);
                    b.label(lbl_bs_merge);
                    b.br(lbl_out_merge);

                    b.label(lbl_out_merge);
                }
                b.wg_barrier(cc.ty_u32);
            }
        }
    }
    b.br(lbl_ep_done);

    b.label(lbl_ep_done);
    SpvBuilder::emit(&mut b.func, OP_RETURN, &[]);
    SpvBuilder::emit(&mut b.func, OP_FUNCTION_END, &[]);
}

/// Builds the high-occupancy single-stage register-prefetched SPIR-V 1.6 compute binary for
/// `coopmat_gemm_f16` across `(BM, BN)` in `{(64, 64), (64, 128), (128, 128)}` (`BK=32`,
/// `11.0` / `16.0` / `21.0 KiB` SMEM) and `subgroup_size` in `{32, 64}`.
pub fn build_coopmat_gemm_f16_spv_tile(bm: u32, bn: u32, subgroup_size: u32) -> Vec<u32> {
    let cfg = CoopConfig::new_tile(bm, bn, subgroup_size);
    let a_steps = cfg.a_row_steps();
    let b_steps = cfg.b_row_steps();

    let mut b = SpvBuilder::new();
    let mut cc = init_coopmat_prelude(&mut b, cfg, false);

    let c0 = b.c_u32(cc.ty_u32, 0);
    let c3 = b.c_u32(cc.ty_u32, 3);
    let c32 = b.c_u32(cc.ty_u32, 32);

    let fv_k0 = b.fn_var(cc.ptr_fn_u32);
    let fv_pref_a: Vec<u32> = (0..a_steps.len()).map(|_| b.fn_var(cc.ptr_fn_v4u32)).collect();
    let fv_pref_b: Vec<u32> = (0..b_steps.len()).map(|_| b.fn_var(cc.ptr_fn_v4u32)).collect();
    emit_coopmat_coords(&mut b, &mut cc);

    // Prologue: load k0 = 0 into sh_a and sh_b
    let k_nonempty = b.op2(OP_ULESS_THAN, cc.ty_bool, c0, cc.pc_k);
    let lbl_pro_then = b.id();
    let lbl_pro_merge = b.id();
    SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_pro_merge, 0]);
    b.br_cond(k_nonempty, lbl_pro_then, lbl_pro_merge);

    b.label(lbl_pro_then);
    let gk0_ok = b.op2(OP_ULESS_THAN, cc.ty_bool, cc.col_v4, cc.k_v4);
    for (i, &step) in a_steps.iter().enumerate() {
        emit_load_v4_guarded(&mut b, &cc, cc.var_a, cc.m_base, cc.pc_m, step, cc.col_v4, gk0_ok, fv_pref_a[i]);
    }
    for (i, &step) in b_steps.iter().enumerate() {
        emit_load_v4_guarded(&mut b, &cc, cc.var_b, cc.n_base, cc.pc_n, step, cc.col_v4, gk0_ok, fv_pref_b[i]);
    }
    for (i, &step) in a_steps.iter().enumerate() {
        let v4 = b.load(cc.ty_v4u32, fv_pref_a[i]);
        emit_store_v4_sh_u32(&mut b, &cc, cc.var_sha, step, v4);
    }
    for (i, &step) in b_steps.iter().enumerate() {
        let v4 = b.load(cc.ty_v4u32, fv_pref_b[i]);
        emit_store_v4_sh_u32(&mut b, &cc, cc.var_shb, step, v4);
    }
    b.wg_barrier(cc.ty_u32);
    b.br(lbl_pro_merge);

    b.label(lbl_pro_merge);
    b.store(fv_k0, c0);

    // Register-prefetched single-stage K0 loop (hides DRAM latency without doubling SMEM!)
    let lbl_k_hdr = b.id();
    let lbl_k_body = b.id();
    let lbl_k_cont = b.id();
    let lbl_k_merge = b.id();
    b.br(lbl_k_hdr);

    b.label(lbl_k_hdr);
    let k0 = b.load(cc.ty_u32, fv_k0);
    let k_cond = b.op2(OP_ULESS_THAN, cc.ty_bool, k0, cc.pc_k);
    SpvBuilder::emit(&mut b.func, OP_LOOP_MERGE, &[lbl_k_merge, lbl_k_cont, 0]);
    b.br_cond(k_cond, lbl_k_body, lbl_k_merge);

    b.label(lbl_k_body);
    let k0_next = b.op2(OP_IADD, cc.ty_u32, k0, c32);
    let has_next = b.op2(OP_ULESS_THAN, cc.ty_bool, k0_next, cc.pc_k);

    // 1. Issue global loads for k0_next into registers ONLY (does NOT touch sh_a/sh_b)
    let lbl_pf_then = b.id();
    let lbl_pf_merge = b.id();
    SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_pf_merge, 0]);
    b.br_cond(has_next, lbl_pf_then, lbl_pf_merge);

    b.label(lbl_pf_then);
    let k0n_div8 = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, k0_next, c3);
    let gk8_n = b.op2(OP_IADD, cc.ty_u32, k0n_div8, cc.col_v4);
    let gk_n_ok = b.op2(OP_ULESS_THAN, cc.ty_bool, gk8_n, cc.k_v4);
    for (i, &step) in a_steps.iter().enumerate() {
        emit_load_v4_guarded(&mut b, &cc, cc.var_a, cc.m_base, cc.pc_m, step, gk8_n, gk_n_ok, fv_pref_a[i]);
    }
    for (i, &step) in b_steps.iter().enumerate() {
        emit_load_v4_guarded(&mut b, &cc, cc.var_b, cc.n_base, cc.pc_n, step, gk8_n, gk_n_ok, fv_pref_b[i]);
    }
    b.br(lbl_pf_merge);

    // 2. Execute all Tensor Core MMAs reading sh_a/sh_b while next global loads are in flight
    b.label(lbl_pf_merge);
    emit_mma_bk32(&mut b, &cc);

    // 3. Barrier -> commit next_a/next_b from registers into sh_a/sh_b -> Barrier
    let lbl_cm_then = b.id();
    let lbl_cm_merge = b.id();
    SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_cm_merge, 0]);
    b.br_cond(has_next, lbl_cm_then, lbl_cm_merge);

    b.label(lbl_cm_then);
    b.wg_barrier(cc.ty_u32);
    for (i, &step) in a_steps.iter().enumerate() {
        let v4 = b.load(cc.ty_v4u32, fv_pref_a[i]);
        emit_store_v4_sh_u32(&mut b, &cc, cc.var_sha, step, v4);
    }
    for (i, &step) in b_steps.iter().enumerate() {
        let v4 = b.load(cc.ty_v4u32, fv_pref_b[i]);
        emit_store_v4_sh_u32(&mut b, &cc, cc.var_shb, step, v4);
    }
    b.wg_barrier(cc.ty_u32);
    b.br(lbl_cm_merge);

    b.label(lbl_cm_merge);
    b.br(lbl_k_cont);

    b.label(lbl_k_cont);
    b.store(fv_k0, k0_next);
    b.br(lbl_k_hdr);

    b.label(lbl_k_merge);
    emit_coopmat_epilogue(&mut b, &cc);
    b.finish()
}

/// Builds the `BN=128` variant for `bm` in `{64, 128}` and `subgroup_size` in `{32, 64}`.
pub fn build_coopmat_gemm_f16_spv_cfg(bm: u32, subgroup_size: u32) -> Vec<u32> {
    build_coopmat_gemm_f16_spv_tile(bm, 128, subgroup_size)
}

/// Default `BM=128, BN=128, subgroup_size=32` builder preserved for call-site convenience.
pub fn build_coopmat_gemm_f16_spv() -> Vec<u32> {
    build_coopmat_gemm_f16_spv_tile(128, 128, 32)
}

#[allow(clippy::too_many_arguments)]
fn emit_q4k_unpack_4w(
    b: &mut SpvBuilder,
    cc: &CoopCommon,
    shb_row_u32: u32,
    w_id: u32,
    is_hi: bool,
    d_sc: u32,
    m_off: u32,
    dst_u32_idx: u32,
) {
    let c15 = b.c_u32(cc.ty_u32, 15);
    let shifts: [u32; 4] = if is_hi { [4, 12, 20, 28] } else { [0, 8, 16, 24] };
    let mut floats = [0u32; 4];
    for (i, &sh) in shifts.iter().enumerate() {
        let shifted = if sh == 0 {
            w_id
        } else {
            let sh_c = b.c_u32(cc.ty_u32, sh);
            b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, w_id, sh_c)
        };
        let nib = if sh == 28 {
            shifted
        } else {
            b.op2(OP_BITWISE_AND, cc.ty_u32, shifted, c15)
        };
        let nf = b.op1(OP_CONVERT_U_TO_F, cc.ty_f32, nib);
        let scaled = b.op2(OP_FMUL, cc.ty_f32, d_sc, nf);
        floats[i] = b.op2(OP_FSUB, cc.ty_f32, scaled, m_off);
    }
    for pair in 0..2u32 {
        let f_lo = floats[(pair * 2) as usize];
        let f_hi = floats[(pair * 2 + 1) as usize];
        let v2 = b.op2(OP_COMPOSITE_CONSTRUCT, cc.ty_v2f32, f_lo, f_hi);
        let packed = b.ext1(cc.glsl_ext, GLSL_PACK_HALF2X16, cc.ty_u32, v2);
        let idx = if dst_u32_idx + pair == 0 {
            shb_row_u32
        } else {
            let col_c = b.c_u32(cc.ty_u32, dst_u32_idx + pair);
            b.op2(OP_IADD, cc.ty_u32, shb_row_u32, col_c)
        };
        let dst_p = b.access1(cc.ptr_wg_u32, cc.var_shb, idx);
        b.store(dst_p, packed);
    }
}

fn decode_q4k_hi_sc_mn(
    b: &mut SpvBuilder,
    cc: &CoopCommon,
    hdr_y: u32,
    hdr_z: u32,
    hdr_w: u32,
    sh: u32,
) -> (u32, u32) {
    let c3 = b.c_u32(cc.ty_u32, 3);
    let c4 = b.c_u32(cc.ty_u32, 4);
    let c15 = b.c_u32(cc.ty_u32, 15);
    let c255 = b.c_u32(cc.ty_u32, 255);
    let b_hi = if sh == 0 {
        b.op2(OP_BITWISE_AND, cc.ty_u32, hdr_w, c255)
    } else {
        let c_sh = b.c_u32(cc.ty_u32, sh);
        let w_s = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, hdr_w, c_sh);
        b.op2(OP_BITWISE_AND, cc.ty_u32, w_s, c255)
    };
    let c_sh6 = b.c_u32(cc.ty_u32, sh + 6);
    let top_s_raw = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, hdr_y, c_sh6);
    let top_s_m = b.op2(OP_BITWISE_AND, cc.ty_u32, top_s_raw, c3);
    let top_s = b.op2(OP_SHL, cc.ty_u32, top_s_m, c4);
    let lo_s = b.op2(OP_BITWISE_AND, cc.ty_u32, b_hi, c15);
    let sc = b.op2(OP_BITWISE_OR, cc.ty_u32, lo_s, top_s);

    let top_m_raw = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, hdr_z, c_sh6);
    let top_m_m = b.op2(OP_BITWISE_AND, cc.ty_u32, top_m_raw, c3);
    let top_m = b.op2(OP_SHL, cc.ty_u32, top_m_m, c4);
    let lo_m = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, b_hi, c4);
    let mn = b.op2(OP_BITWISE_OR, cc.ty_u32, lo_m, top_m);
    (sc, mn)
}

/// Builds the high-occupancy fused SPIR-V 1.6 compute binary for `coopmat_gemm_q4k`
/// across `(BM, BN)` in `{(64, 64), (64, 128), (128, 128)}` (`2` threads/output row, each
/// unpacking `16` weights = `8` `OpPackHalf2x16` ops, `11.0`/`16.0`/`21.0 KiB` SMEM).
pub fn build_coopmat_gemm_q4k_spv_tile(bm: u32, bn: u32, subgroup_size: u32) -> Vec<u32> {
    let cfg = CoopConfig::new_tile(bm, bn, subgroup_size);
    let a_steps = cfg.a_row_steps();

    let mut b = SpvBuilder::new();
    let mut cc = init_coopmat_prelude(&mut b, cfg, false);

    let c0 = b.c_u32(cc.ty_u32, 0);
    let c1 = b.c_u32(cc.ty_u32, 1);
    let c3 = b.c_u32(cc.ty_u32, 3);
    let c4 = b.c_u32(cc.ty_u32, 4);
    let c8 = b.c_u32(cc.ty_u32, 8);
    let c9 = b.c_u32(cc.ty_u32, 9);
    let c20 = b.c_u32(cc.ty_u32, SH_STRIDE_U32);
    let c32 = b.c_u32(cc.ty_u32, 32);
    let c63 = b.c_u32(cc.ty_u32, 63);
    let f_zero = b.c_f32(cc.ty_f32, 0.0);

    let fv_blk = b.fn_var(cc.ptr_fn_u32);
    let fv_pref_a: Vec<u32> = (0..a_steps.len()).map(|_| b.fn_var(cc.ptr_fn_v4u32)).collect();
    emit_coopmat_coords(&mut b, &mut cc);

    // 2 threads per B output row: row_local = tid >> 1 (0..127), sub_half = tid & 1 (0 or 1)
    let blocks_per_row = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, cc.pc_k, c8);
    let row_stride_v4 = b.op2(OP_IMUL, cc.ty_u32, blocks_per_row, c9);
    let b_row_local = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, cc.tid, c1);
    let sub_half = b.op2(OP_BITWISE_AND, cc.ty_u32, cc.tid, c1);
    let sub_col_u32 = b.op2(OP_SHL, cc.ty_u32, sub_half, c3); // 0 or 8 u32s (0 or 16 f16s)

    let b_row_raw = b.op2(OP_IADD, cc.ty_u32, cc.n_base, b_row_local);
    let in_b = b.op2(OP_ULESS_THAN, cc.ty_bool, b_row_raw, cc.pc_n);
    let n_last = b.op2(OP_ISUB, cc.ty_u32, cc.pc_n, c1);
    let b_row_clamped = b.op3(OP_SELECT, cc.ty_u32, in_b, b_row_raw, n_last);
    let b_row_v4_base = b.op2(OP_IMUL, cc.ty_u32, b_row_clamped, row_stride_v4);
    let shb_row_base = b.op2(OP_IMUL, cc.ty_u32, b_row_local, c20);
    let shb_row_u32 = b.op2(OP_IADD, cc.ty_u32, shb_row_base, sub_col_u32);

    // Prologue: prefetch first A_f16 tile (k0 = 0) into registers
    let has_blk0 = b.op2(OP_ULESS_THAN, cc.ty_bool, c0, blocks_per_row);
    let lbl_pro_then = b.id();
    let lbl_pro_merge = b.id();
    SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_pro_merge, 0]);
    b.br_cond(has_blk0, lbl_pro_then, lbl_pro_merge);

    b.label(lbl_pro_then);
    let gk0_ok = b.op2(OP_ULESS_THAN, cc.ty_bool, cc.col_v4, cc.k_v4);
    for (i, &step) in a_steps.iter().enumerate() {
        emit_load_v4_guarded(&mut b, &cc, cc.var_a, cc.m_base, cc.pc_m, step, cc.col_v4, gk0_ok, fv_pref_a[i]);
    }
    b.br(lbl_pro_merge);

    b.label(lbl_pro_merge);
    b.store(fv_blk, c0);

    let lbl_blk_hdr = b.id();
    let lbl_blk_body = b.id();
    let lbl_blk_cont = b.id();
    let lbl_blk_merge = b.id();
    b.br(lbl_blk_hdr);

    b.label(lbl_blk_hdr);
    let blk = b.load(cc.ty_u32, fv_blk);
    let blk_cond = b.op2(OP_ULESS_THAN, cc.ty_bool, blk, blocks_per_row);
    SpvBuilder::emit(&mut b.func, OP_LOOP_MERGE, &[lbl_blk_merge, lbl_blk_cont, 0]);
    b.br_cond(blk_cond, lbl_blk_body, lbl_blk_merge);

    b.label(lbl_blk_body);
    let blk_off_v4 = b.op2(OP_IMUL, cc.ty_u32, blk, c9);
    let blk_v4_base = b.op2(OP_IADD, cc.ty_u32, b_row_v4_base, blk_off_v4);
    let hdr_p = b.access2(cc.ptr_sb_v4u32, cc.var_b, c0, blk_v4_base);
    let hdr = b.load(cc.ty_v4u32, hdr_p);
    let hdr_x = b.extract(cc.ty_u32, hdr, 0);
    let hdr_y = b.extract(cc.ty_u32, hdr, 1);
    let hdr_z = b.extract(cc.ty_u32, hdr, 2);
    let hdr_w = b.extract(cc.ty_u32, hdr, 3);

    let dm = b.ext1(cc.glsl_ext, GLSL_UNPACK_HALF2X16, cc.ty_v2f32, hdr_x);
    let d_raw = b.extract(cc.ty_f32, dm, 0);
    let dmin_raw = b.extract(cc.ty_f32, dm, 1);
    let d_eff = b.op3(OP_SELECT, cc.ty_f32, in_b, d_raw, f_zero);
    let dmin_eff = b.op3(OP_SELECT, cc.ty_f32, in_b, dmin_raw, f_zero);

    let blk_k0_v4 = b.op2(OP_IMUL, cc.ty_u32, blk, c32);

    for chunk in 0..4u32 {
        let sh0 = (chunk & 1) * 16;
        let sh1 = sh0 + 8;

        let decode_low_pair = |b: &mut SpvBuilder, reg: u32, sh: u32| -> u32 {
            let shifted = if sh == 0 {
                reg
            } else {
                let c_sh = b.c_u32(cc.ty_u32, sh);
                b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, reg, c_sh)
            };
            b.op2(OP_BITWISE_AND, cc.ty_u32, shifted, c63)
        };
        let (sc_lo, mn_lo, sc_hi, mn_hi) = if chunk < 2 {
            (
                decode_low_pair(&mut b, hdr_y, sh0),
                decode_low_pair(&mut b, hdr_z, sh0),
                decode_low_pair(&mut b, hdr_y, sh1),
                decode_low_pair(&mut b, hdr_z, sh1),
            )
        } else {
            let (s0, m0) = decode_q4k_hi_sc_mn(&mut b, &cc, hdr_y, hdr_z, hdr_w, sh0);
            let (s1, m1) = decode_q4k_hi_sc_mn(&mut b, &cc, hdr_y, hdr_z, hdr_w, sh1);
            (s0, m0, s1, m1)
        };

        let f_sc_lo = b.op1(OP_CONVERT_U_TO_F, cc.ty_f32, sc_lo);
        let d_sc_lo = b.op2(OP_FMUL, cc.ty_f32, d_eff, f_sc_lo);
        let f_mn_lo = b.op1(OP_CONVERT_U_TO_F, cc.ty_f32, mn_lo);
        let m_off_lo = b.op2(OP_FMUL, cc.ty_f32, dmin_eff, f_mn_lo);
        let f_sc_hi = b.op1(OP_CONVERT_U_TO_F, cc.ty_f32, sc_hi);
        let d_sc_hi = b.op2(OP_FMUL, cc.ty_f32, d_eff, f_sc_hi);
        let f_mn_hi = b.op1(OP_CONVERT_U_TO_F, cc.ty_f32, mn_hi);
        let m_off_hi = b.op2(OP_FMUL, cc.ty_f32, dmin_eff, f_mn_hi);

        // Each thread loads ONLY its 16-byte half (qs0 for sub_half=0, qs1 for sub_half=1)!
        let c_qbase = b.c_u32(cc.ty_u32, 1 + chunk * 2);
        let q_off = b.op2(OP_IADD, cc.ty_u32, c_qbase, sub_half);
        let qs_idx = b.op2(OP_IADD, cc.ty_u32, blk_v4_base, q_off);
        let qs_p = b.access2(cc.ptr_sb_v4u32, cc.var_b, c0, qs_idx);
        let qs = b.load(cc.ty_v4u32, qs_p);
        let qs_words = [
            b.extract(cc.ty_u32, qs, 0),
            b.extract(cc.ty_u32, qs, 1),
            b.extract(cc.ty_u32, qs, 2),
            b.extract(cc.ty_u32, qs, 3),
        ];

        for (half, (d_sc, m_off)) in [(false, (d_sc_lo, m_off_lo)), (true, (d_sc_hi, m_off_hi))] {
            // 1. Commit prefetched A_f16 from registers -> sh_a
            for (i, &step) in a_steps.iter().enumerate() {
                let v4 = b.load(cc.ty_v4u32, fv_pref_a[i]);
                emit_store_v4_sh_u32(&mut b, &cc, cc.var_sha, step, v4);
            }
            // 2. Unpack 16 Q4_K weights (8 PackHalf2x16 ops) -> sh_b
            for (wi, &qw) in qs_words.iter().enumerate() {
                emit_q4k_unpack_4w(&mut b, &cc, shb_row_u32, qw, half, d_sc, m_off, (wi as u32) * 2);
            }
            b.wg_barrier(cc.ty_u32);

            // 3. Overlap NEXT BK=32 A_f16 global load with Tensor Core MMAs
            let next_v4_off = chunk * 8 + u32::from(half) * 4 + 4;
            let c_nxt = b.c_u32(cc.ty_u32, next_v4_off);
            let k_nxt_v4 = b.op2(OP_IADD, cc.ty_u32, blk_k0_v4, c_nxt);
            let has_nxt_a = b.op2(OP_ULESS_THAN, cc.ty_bool, k_nxt_v4, cc.k_v4);
            let lbl_pa_then = b.id();
            let lbl_pa_merge = b.id();
            SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_pa_merge, 0]);
            b.br_cond(has_nxt_a, lbl_pa_then, lbl_pa_merge);

            b.label(lbl_pa_then);
            let gk8_n = b.op2(OP_IADD, cc.ty_u32, k_nxt_v4, cc.col_v4);
            let gk_n_ok = b.op2(OP_ULESS_THAN, cc.ty_bool, gk8_n, cc.k_v4);
            for (i, &step) in a_steps.iter().enumerate() {
                emit_load_v4_guarded(&mut b, &cc, cc.var_a, cc.m_base, cc.pc_m, step, gk8_n, gk_n_ok, fv_pref_a[i]);
            }
            b.br(lbl_pa_merge);

            b.label(lbl_pa_merge);
            emit_mma_bk32(&mut b, &cc);
            let _ = c4;
            b.wg_barrier(cc.ty_u32);
        }
    }

    b.br(lbl_blk_cont);
    b.label(lbl_blk_cont);
    let blk_next = b.op2(OP_IADD, cc.ty_u32, blk, c1);
    b.store(fv_blk, blk_next);
    b.br(lbl_blk_hdr);

    b.label(lbl_blk_merge);
    emit_coopmat_epilogue(&mut b, &cc);
    b.finish()
}

/// Builds the `BN=128` variant for `bm` in `{64, 128}` and `subgroup_size` in `{32, 64}`.
pub fn build_coopmat_gemm_q4k_spv_cfg(bm: u32, subgroup_size: u32) -> Vec<u32> {
    build_coopmat_gemm_q4k_spv_tile(bm, 128, subgroup_size)
}

/// Default `BM=128, BN=128, subgroup_size=32` builder preserved for call-site convenience.
pub fn build_coopmat_gemm_q4k_spv() -> Vec<u32> {
    build_coopmat_gemm_q4k_spv_tile(128, 128, 32)
}

/// Reads a `u32` from an even byte offset (`byte_off % 4 == 0` or `byte_off % 4 == 2`)
/// inside `array<u32>` storage buffer `cc.var_b`.
fn emit_read_u32_even_byte(b: &mut SpvBuilder, cc: &CoopCommon, byte_off: u32) -> u32 {
    let c0 = b.c_u32(cc.ty_u32, 0);
    let c1 = b.c_u32(cc.ty_u32, 1);
    let c2 = b.c_u32(cc.ty_u32, 2);
    let c16 = b.c_u32(cc.ty_u32, 16);

    let w_idx = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, byte_off, c2);
    let p0 = b.access2(cc.ptr_sb_u32, cc.var_b, c0, w_idx);
    let w0 = b.load(cc.ty_u32, p0);
    let rem = b.op2(OP_BITWISE_AND, cc.ty_u32, byte_off, c2);
    let is_odd = b.op2(OP_INOT_EQUAL, cc.ty_bool, rem, c0);

    let fv_res = b.id(); // avoided; use SelectionMerge + OpPhi? Simpler: pass fv or store in fn_var!
    let _ = fv_res;
    let lbl_odd = b.id();
    let lbl_even = b.id();
    let lbl_merge = b.id();
    SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_merge, 0]);
    b.br_cond(is_odd, lbl_odd, lbl_even);

    b.label(lbl_odd);
    let w_idx1 = b.op2(OP_IADD, cc.ty_u32, w_idx, c1);
    let p1 = b.access2(cc.ptr_sb_u32, cc.var_b, c0, w_idx1);
    let w1 = b.load(cc.ty_u32, p1);
    let lo = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, w0, c16);
    let hi = b.op2(OP_SHL, cc.ty_u32, w1, c16);
    let combined = b.op2(OP_BITWISE_OR, cc.ty_u32, lo, hi);
    b.br(lbl_merge);

    b.label(lbl_even);
    b.br(lbl_merge);

    b.label(lbl_merge);
    // OpPhi %u32 %res %combined %lbl_odd %w0 %lbl_even
    let res = b.id();
    SpvBuilder::emit(
        &mut b.func,
        245, // OpPhi
        &[cc.ty_u32, res, combined, lbl_odd, w0, lbl_even],
    );
    res
}

/// Branchlessly converts an `i8` byte stored in the low 8 bits of `u_byte` (`0..255`)
/// to `f32` (`-128.0..=127.0`) via `(u_byte ^ 128) as f32 - 128.0`.
fn emit_i8_word_to_f32(b: &mut SpvBuilder, cc: &CoopCommon, word: u32, shift: u32) -> u32 {
    let c128 = b.c_u32(cc.ty_u32, 128);
    let c255 = b.c_u32(cc.ty_u32, 255);
    let f128 = b.c_f32(cc.ty_f32, 128.0);
    let shifted = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, word, shift);
    let u_byte = b.op2(OP_BITWISE_AND, cc.ty_u32, shifted, c255);
    let xored = b.op2(OP_BITWISE_XOR, cc.ty_u32, u_byte, c128);
    let xf = b.op1(OP_CONVERT_U_TO_F, cc.ty_f32, xored);
    b.op2(OP_FSUB, cc.ty_f32, xf, f128)
}

#[allow(clippy::too_many_arguments)]
fn emit_q6k_unpack_4w(
    b: &mut SpvBuilder,
    cc: &CoopCommon,
    shb_row_u32: u32,
    ql_word: u32,
    qh_word: u32,
    ql_hi_nib: bool,
    qh_shift: u32,
    d_sc: u32,
    m_off: u32,
    dst_u32_idx: u32,
) {
    let c3 = b.c_u32(cc.ty_u32, 3);
    let c4 = b.c_u32(cc.ty_u32, 4);
    let c15 = b.c_u32(cc.ty_u32, 15);
    let ql_base_sh = if ql_hi_nib { 4u32 } else { 0u32 };
    let mut floats = [0u32; 4];
    for (i, f_out) in floats.iter_mut().enumerate() {
        let ql_sh = (i as u32) * 8 + ql_base_sh;
        let qh_sh = (i as u32) * 8 + qh_shift;
        let ql_s = if ql_sh == 0 {
            ql_word
        } else {
            let cs = b.c_u32(cc.ty_u32, ql_sh);
            b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, ql_word, cs)
        };
        let ql_nib = b.op2(OP_BITWISE_AND, cc.ty_u32, ql_s, c15);

        let qh_s = if qh_sh == 0 {
            qh_word
        } else {
            let cs = b.c_u32(cc.ty_u32, qh_sh);
            b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, qh_word, cs)
        };
        let qh_2 = b.op2(OP_BITWISE_AND, cc.ty_u32, qh_s, c3);
        let qh_hi = b.op2(OP_SHL, cc.ty_u32, qh_2, c4);
        let q6 = b.op2(OP_BITWISE_OR, cc.ty_u32, ql_nib, qh_hi);
        let qf = b.op1(OP_CONVERT_U_TO_F, cc.ty_f32, q6);
        let scaled = b.op2(OP_FMUL, cc.ty_f32, d_sc, qf);
        *f_out = b.op2(OP_FSUB, cc.ty_f32, scaled, m_off);
    }
    for pair in 0..2u32 {
        let v2 = b.op2(
            OP_COMPOSITE_CONSTRUCT,
            cc.ty_v2f32,
            floats[(pair * 2) as usize],
            floats[(pair * 2 + 1) as usize],
        );
        let packed = b.ext1(cc.glsl_ext, GLSL_PACK_HALF2X16, cc.ty_u32, v2);
        let idx = if dst_u32_idx + pair == 0 {
            shb_row_u32
        } else {
            let col_c = b.c_u32(cc.ty_u32, dst_u32_idx + pair);
            b.op2(OP_IADD, cc.ty_u32, shb_row_u32, col_c)
        };
        let dst_p = b.access1(cc.ptr_wg_u32, cc.var_shb, idx);
        b.store(dst_p, packed);
    }
}

/// Builds the fused SPIR-V 1.6 compute binary for `coopmat_gemm_q6k`
/// (`A_f16[M, K] @ B_Q6K[N, K]^T (+ Bias) -> C_f32[M, N]`) across `(BM, BN)` in
/// `{(64, 64), (64, 128), (128, 128)}` (`2` threads/output row, `11.0`/`16.0`/`21.0 KiB` SMEM).
pub fn build_coopmat_gemm_q6k_spv_tile(bm: u32, bn: u32, subgroup_size: u32) -> Vec<u32> {
    let cfg = CoopConfig::new_tile(bm, bn, subgroup_size);
    let a_steps = cfg.a_row_steps();

    let mut b = SpvBuilder::new();
    let mut cc = init_coopmat_prelude(&mut b, cfg, true);

    let c0 = b.c_u32(cc.ty_u32, 0);
    let c1 = b.c_u32(cc.ty_u32, 1);
    let c2 = b.c_u32(cc.ty_u32, 2);
    let c3 = b.c_u32(cc.ty_u32, 3);
    let c4 = b.c_u32(cc.ty_u32, 4);
    let c8 = b.c_u32(cc.ty_u32, 8);
    let c16 = b.c_u32(cc.ty_u32, 16);
    let c20 = b.c_u32(cc.ty_u32, SH_STRIDE_U32);
    let c32 = b.c_u32(cc.ty_u32, 32);
    let c210 = b.c_u32(cc.ty_u32, 210);
    let c_ffff = b.c_u32(cc.ty_u32, 0xFFFF);
    let f_zero = b.c_f32(cc.ty_f32, 0.0);
    let f_32 = b.c_f32(cc.ty_f32, 32.0);

    let fv_blk = b.fn_var(cc.ptr_fn_u32);
    let fv_pref_a: Vec<u32> = (0..a_steps.len()).map(|_| b.fn_var(cc.ptr_fn_v4u32)).collect();
    emit_coopmat_coords(&mut b, &mut cc);

    // 2 threads per output row: row_local = tid >> 1 (0..127), half16 = tid & 1 (0 or 1 == `is`!)
    let blocks_per_row = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, cc.pc_k, c8);
    let row_stride_bytes = b.op2(OP_IMUL, cc.ty_u32, blocks_per_row, c210);
    let b_row_local = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, cc.tid, c1);
    let half16 = b.op2(OP_BITWISE_AND, cc.ty_u32, cc.tid, c1);
    let sub_col_u32 = b.op2(OP_SHL, cc.ty_u32, half16, c3); // 0 or 8 u32s
    let l_off_bytes = b.op2(OP_SHL, cc.ty_u32, half16, c4); // 0 or 16 bytes
    let sh_sc_02 = b.op2(OP_SHL, cc.ty_u32, half16, c3); // 0 or 8 bits
    let sh_sc_13 = b.op2(OP_IADD, cc.ty_u32, sh_sc_02, c16); // 16 or 24 bits

    let b_row_raw = b.op2(OP_IADD, cc.ty_u32, cc.n_base, b_row_local);
    let in_b = b.op2(OP_ULESS_THAN, cc.ty_bool, b_row_raw, cc.pc_n);
    let n_last = b.op2(OP_ISUB, cc.ty_u32, cc.pc_n, c1);
    let b_row_clamped = b.op3(OP_SELECT, cc.ty_u32, in_b, b_row_raw, n_last);
    let b_row_byte_base = b.op2(OP_IMUL, cc.ty_u32, b_row_clamped, row_stride_bytes);
    let shb_row_base = b.op2(OP_IMUL, cc.ty_u32, b_row_local, c20);
    let shb_row_u32 = b.op2(OP_IADD, cc.ty_u32, shb_row_base, sub_col_u32);

    // Prologue: prefetch first A_f16 tile (k0 = 0) into registers
    let has_blk0 = b.op2(OP_ULESS_THAN, cc.ty_bool, c0, blocks_per_row);
    let lbl_pro_then = b.id();
    let lbl_pro_merge = b.id();
    SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_pro_merge, 0]);
    b.br_cond(has_blk0, lbl_pro_then, lbl_pro_merge);

    b.label(lbl_pro_then);
    let gk0_ok = b.op2(OP_ULESS_THAN, cc.ty_bool, cc.col_v4, cc.k_v4);
    for (i, &step) in a_steps.iter().enumerate() {
        emit_load_v4_guarded(&mut b, &cc, cc.var_a, cc.m_base, cc.pc_m, step, cc.col_v4, gk0_ok, fv_pref_a[i]);
    }
    b.br(lbl_pro_merge);

    b.label(lbl_pro_merge);
    b.store(fv_blk, c0);

    let lbl_blk_hdr = b.id();
    let lbl_blk_body = b.id();
    let lbl_blk_cont = b.id();
    let lbl_blk_merge = b.id();
    b.br(lbl_blk_hdr);

    b.label(lbl_blk_hdr);
    let blk = b.load(cc.ty_u32, fv_blk);
    let blk_cond = b.op2(OP_ULESS_THAN, cc.ty_bool, blk, blocks_per_row);
    SpvBuilder::emit(&mut b.func, OP_LOOP_MERGE, &[lbl_blk_merge, lbl_blk_cont, 0]);
    b.br_cond(blk_cond, lbl_blk_body, lbl_blk_merge);

    b.label(lbl_blk_body);
    let blk_byte_off = b.op2(OP_IMUL, cc.ty_u32, blk, c210);
    let blk_byte = b.op2(OP_IADD, cc.ty_u32, b_row_byte_base, blk_byte_off);
    let blk_k0_v4 = b.op2(OP_IMUL, cc.ty_u32, blk, c32);

    // Bounds-safe f16 `d` load at byte offset 208 (ZERO +1 word read!)
    let c_208 = b.c_u32(cc.ty_u32, 208);
    let d_byte = b.op2(OP_IADD, cc.ty_u32, blk_byte, c_208);
    let d_w_idx = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, d_byte, c2);
    let d_p = b.access2(cc.ptr_sb_u32, cc.var_b, c0, d_w_idx);
    let d_word = b.load(cc.ty_u32, d_p);
    let d_rem = b.op2(OP_BITWISE_AND, cc.ty_u32, d_byte, c2);
    let d_sh = b.op2(OP_SHL, cc.ty_u32, d_rem, c3); // 0 or 16
    let d_shifted = b.op2(OP_SHIFT_RIGHT_LOGICAL, cc.ty_u32, d_word, d_sh);
    let d_u16 = b.op2(OP_BITWISE_AND, cc.ty_u32, d_shifted, c_ffff);
    let d_pair = b.ext1(cc.glsl_ext, GLSL_UNPACK_HALF2X16, cc.ty_v2f32, d_u16);
    let d_raw = b.extract(cc.ty_f32, d_pair, 0);
    let d_eff = b.op3(OP_SELECT, cc.ty_f32, in_b, d_raw, f_zero);

    for half_128 in 0..2u32 {
        let c_ql_h = b.c_u32(cc.ty_u32, half_128 * 64);
        let c_qh_h = b.c_u32(cc.ty_u32, 128 + half_128 * 32);
        let c_sc_h = b.c_u32(cc.ty_u32, 192 + half_128 * 8);

        let ql_off = b.op2(OP_IADD, cc.ty_u32, blk_byte, c_ql_h);
        let qh_off = b.op2(OP_IADD, cc.ty_u32, blk_byte, c_qh_h);
        let sc_off = b.op2(OP_IADD, cc.ty_u32, blk_byte, c_sc_h);
        let sc_off4 = b.op2(OP_IADD, cc.ty_u32, sc_off, c4);

        let sc_w0 = emit_read_u32_even_byte(&mut b, &cc, sc_off);
        let sc_w1 = emit_read_u32_even_byte(&mut b, &cc, sc_off4);
        let sc_f = [
            emit_i8_word_to_f32(&mut b, &cc, sc_w0, sh_sc_02),
            emit_i8_word_to_f32(&mut b, &cc, sc_w0, sh_sc_13),
            emit_i8_word_to_f32(&mut b, &cc, sc_w1, sh_sc_02),
            emit_i8_word_to_f32(&mut b, &cc, sc_w1, sh_sc_13),
        ];

        // Load ql_lo[4], ql_hi[4], qh[4] ONCE per 128-weight half and reuse across all 4 quarters!
        let ql_base = b.op2(OP_IADD, cc.ty_u32, ql_off, l_off_bytes);
        let ql_hi_base = b.op2(OP_IADD, cc.ty_u32, ql_base, c32);
        let qh_base = b.op2(OP_IADD, cc.ty_u32, qh_off, l_off_bytes);

        let mut ql_lo = [0u32; 4];
        let mut ql_hi = [0u32; 4];
        let mut qh_w = [0u32; 4];
        for i in 0..4u32 {
            let add_i = |b: &mut SpvBuilder, base: u32| -> u32 {
                if i == 0 {
                    base
                } else {
                    let ci = b.c_u32(cc.ty_u32, i * 4);
                    b.op2(OP_IADD, cc.ty_u32, base, ci)
                }
            };
            let p_lo = add_i(&mut b, ql_base);
            let p_hi = add_i(&mut b, ql_hi_base);
            let p_qh = add_i(&mut b, qh_base);
            ql_lo[i as usize] = emit_read_u32_even_byte(&mut b, &cc, p_lo);
            ql_hi[i as usize] = emit_read_u32_even_byte(&mut b, &cc, p_hi);
            qh_w[i as usize] = emit_read_u32_even_byte(&mut b, &cc, p_qh);
        }

        for quarter in 0..4u32 {
            let d_sc = b.op2(OP_FMUL, cc.ty_f32, d_eff, sc_f[quarter as usize]);
            let m_off = b.op2(OP_FMUL, cc.ty_f32, d_sc, f_32);
            let ql_src = if (quarter & 1) == 0 { &ql_lo } else { &ql_hi };
            let ql_hi_nib = quarter >= 2;
            let qh_shift = quarter * 2;

            // 1. Commit prefetched A_f16 from registers -> sh_a
            for (i, &step) in a_steps.iter().enumerate() {
                let v4 = b.load(cc.ty_v4u32, fv_pref_a[i]);
                emit_store_v4_sh_u32(&mut b, &cc, cc.var_sha, step, v4);
            }
            // 2. Unpack 16 Q6_K weights (8 PackHalf2x16 ops) -> sh_b
            for i in 0..4usize {
                emit_q6k_unpack_4w(
                    &mut b,
                    &cc,
                    shb_row_u32,
                    ql_src[i],
                    qh_w[i],
                    ql_hi_nib,
                    qh_shift,
                    d_sc,
                    m_off,
                    (i as u32) * 2,
                );
            }
            b.wg_barrier(cc.ty_u32);

            // 3. Overlap NEXT BK=32 A_f16 global load with Tensor Core MMAs
            let next_v4_off = (half_128 * 4 + quarter + 1) * 4;
            let c_nxt = b.c_u32(cc.ty_u32, next_v4_off);
            let k_nxt_v4 = b.op2(OP_IADD, cc.ty_u32, blk_k0_v4, c_nxt);
            let has_nxt_a = b.op2(OP_ULESS_THAN, cc.ty_bool, k_nxt_v4, cc.k_v4);
            let lbl_pa_then = b.id();
            let lbl_pa_merge = b.id();
            SpvBuilder::emit(&mut b.func, OP_SELECTION_MERGE, &[lbl_pa_merge, 0]);
            b.br_cond(has_nxt_a, lbl_pa_then, lbl_pa_merge);

            b.label(lbl_pa_then);
            let gk8_n = b.op2(OP_IADD, cc.ty_u32, k_nxt_v4, cc.col_v4);
            let gk_n_ok = b.op2(OP_ULESS_THAN, cc.ty_bool, gk8_n, cc.k_v4);
            for (i, &step) in a_steps.iter().enumerate() {
                emit_load_v4_guarded(&mut b, &cc, cc.var_a, cc.m_base, cc.pc_m, step, gk8_n, gk_n_ok, fv_pref_a[i]);
            }
            b.br(lbl_pa_merge);

            b.label(lbl_pa_merge);
            emit_mma_bk32(&mut b, &cc);
            b.wg_barrier(cc.ty_u32);
        }
    }

    b.br(lbl_blk_cont);
    b.label(lbl_blk_cont);
    let blk_next = b.op2(OP_IADD, cc.ty_u32, blk, c1);
    b.store(fv_blk, blk_next);
    b.br(lbl_blk_hdr);

    b.label(lbl_blk_merge);
    emit_coopmat_epilogue(&mut b, &cc);
    b.finish()
}

/// Builds the `BN=128` variant for `bm` in `{64, 128}` and `subgroup_size` in `{32, 64}`.
pub fn build_coopmat_gemm_q6k_spv_cfg(bm: u32, subgroup_size: u32) -> Vec<u32> {
    build_coopmat_gemm_q6k_spv_tile(bm, 128, subgroup_size)
}

/// Default `BM=128, BN=128, subgroup_size=32` builder preserved for call-site convenience.
pub fn build_coopmat_gemm_q6k_spv() -> Vec<u32> {
    build_coopmat_gemm_q6k_spv_tile(128, 128, 32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan_fast::shaders::spirv_contains_opcode;

    fn assert_valid_coopmat_stream(spv: &[u32], require_pack: bool) {
        assert!(spv.len() > 100);
        assert_eq!(spv[0], SPIRV_MAGIC);
        assert_eq!(spv[1], SPIRV_VERSION_1_6);
        let bound = spv[3];
        assert!(bound > 20);

        // Walk instruction stream and verify word boundaries, entry OpVariable order, and ops.
        let mut i = 5usize;
        let mut cap_khr = false;
        let mut saw_muladd = false;
        let mut saw_load = false;
        let mut saw_store = false;
        let mut saw_pack = false;
        let mut in_func = false;
        let mut allow_fn_vars = false;
        while i < spv.len() {
            let word = spv[i];
            let op = (word & 0xffff) as u16;
            let count = (word >> 16) as usize;
            assert!(count >= 1 && i + count <= spv.len(), "bad instruction at {i}");
            if op == OP_CAPABILITY && spv[i + 1] == CAP_COOPERATIVE_MATRIX_KHR {
                cap_khr = true;
            } else if op == OP_COOPERATIVE_MATRIX_MUL_ADD_KHR {
                saw_muladd = true;
            } else if op == OP_COOPERATIVE_MATRIX_LOAD_KHR {
                saw_load = true;
            } else if op == OP_COOPERATIVE_MATRIX_STORE_KHR {
                saw_store = true;
            } else if op == OP_EXT_INST && count >= 5 && spv[i + 4] == GLSL_PACK_HALF2X16 {
                saw_pack = true;
            } else if op == OP_FUNCTION {
                in_func = true;
            } else if op == OP_FUNCTION_END {
                in_func = false;
                allow_fn_vars = false;
            } else if in_func && op == OP_LABEL {
                allow_fn_vars = !saw_load && !saw_store && !saw_muladd;
            } else if in_func && op == OP_VARIABLE {
                assert!(allow_fn_vars, "Function OpVariable emitted after non-variable instruction at {i}");
            } else if in_func {
                allow_fn_vars = false;
            }
            i += count;
        }
        assert_eq!(i, spv.len());
        assert!(cap_khr, "expected OpCapability CooperativeMatrixKHR (6022)");
        assert!(saw_load && saw_store && saw_muladd, "missing coopmat KHR instructions");
        if require_pack {
            assert!(saw_pack, "expected GLSL.std.450 PackHalf2x16 in fused quant kernel");
        }
        assert!(spirv_contains_opcode(spv, OP_TYPE_COOPERATIVE_MATRIX_KHR));
    }

    #[test]
    fn coopmat_smem_budgets_stay_under_22kib() {
        for sg in [32u32, 64u32] {
            assert_eq!(CoopConfig::new_tile(64, 64, sg).smem_bytes(), 11 * 1024);
            assert_eq!(CoopConfig::new_tile(64, 128, sg).smem_bytes(), 16 * 1024);
            assert_eq!(CoopConfig::new_tile(128, 128, sg).smem_bytes(), 21 * 1024);
        }
        assert_eq!(CoopConfig::new_tile(64, 64, 32).local_size, 128);
        assert_eq!(CoopConfig::new_tile(64, 64, 64).local_size, 128);
        assert_eq!(CoopConfig::new_tile(64, 64, 32).num_warps, 4);
        assert_eq!(CoopConfig::new_tile(64, 64, 64).num_warps, 2);
    }

    #[test]
    fn select_coopmat_tile_avoids_sm_starvation() {
        assert_eq!(select_coopmat_tile(2048, 2048), CoopMatTile::Tile128x128);
        assert_eq!(select_coopmat_tile(113, 19_456), CoopMatTile::Tile128x128);
        assert_eq!(select_coopmat_tile(113, 9_728), CoopMatTile::Tile64x128);
        assert_eq!(select_coopmat_tile(113, 8_960), CoopMatTile::Tile64x128);
        assert_eq!(select_coopmat_tile(113, 2_560), CoopMatTile::Tile64x64);
        assert_eq!(select_coopmat_tile(113, 1_536), CoopMatTile::Tile64x64);
        assert_eq!(select_coopmat_tile(64, 1_536), CoopMatTile::Tile64x64);
    }

    #[test]
    fn coopmat_gemm_f16_spirv_stream_is_structurally_valid() {
        for (bm, bn) in [(64u32, 64u32), (64, 128), (128, 128)] {
            for sg in [32u32, 64u32] {
                let spv = build_coopmat_gemm_f16_spv_tile(bm, bn, sg);
                assert_valid_coopmat_stream(&spv, false);
            }
        }
    }

    #[test]
    fn coopmat_gemm_q4k_spirv_stream_is_structurally_valid() {
        for (bm, bn) in [(64u32, 64u32), (64, 128), (128, 128)] {
            for sg in [32u32, 64u32] {
                let spv = build_coopmat_gemm_q4k_spv_tile(bm, bn, sg);
                assert_valid_coopmat_stream(&spv, true);
            }
        }
    }

    #[test]
    fn coopmat_gemm_q6k_spirv_stream_is_structurally_valid() {
        for (bm, bn) in [(64u32, 64u32), (64, 128), (128, 128)] {
            for sg in [32u32, 64u32] {
                let spv = build_coopmat_gemm_q6k_spv_tile(bm, bn, sg);
                assert_valid_coopmat_stream(&spv, true);
            }
        }
    }
}
