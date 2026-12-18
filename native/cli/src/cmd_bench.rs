//! `hc4x bench` — Single-GPU + Multi-GPU benchmarks, optional LLM tok/s,
//! JSON export, and copy-paste `HARDWARE.md` Markdown row generator.

use std::time::Instant;

use hc4rs::{
    Collective, DType, Engine, HostCpuProfile, Linalg, Optimizer, QuantType, QuantizedTensor, SplitKvSpec, Tensor,
    TRANSPORT_HOST_SHARED_DMA, TRANSPORT_PEER_TO_PEER, WorkloadSpec,
};
use hc4x_llm::{GenerationConfig, LlmBackend, SamplerConfig, UnifiedLlmRunner, escape_json_str};

use crate::args::BenchArgs;
use crate::cmd_info::{FEATURE_SHADER_F16, FEATURE_SUBGROUPS, backend_name, device_type_name, os_arch_label, probe_engine_snapshot};
use crate::hf;

#[derive(Clone, Debug)]
pub struct VulkanFastGemvEntry {
    pub label: String,
    pub ms: f64,
    pub gbps: f64,
    pub dp4a: bool,
}

#[derive(Clone, Debug)]
pub struct BenchReport {
    pub adapter: String,
    pub device_type: String,
    pub backend: String,
    pub os_arch: String,
    pub subgroups: bool,
    pub shader_f16: bool,
    pub quick: bool,
    pub fp32_gemm_dim: usize,
    pub fp32_gemm_ms: f64,
    pub fp32_gemm_tflops: f64,
    pub gemv_dim: usize,
    pub f16_gemv_ms: f64,
    pub f16_gemv_gbps: f64,
    pub q8_0_gemv_ms: f64,
    pub q8_0_gemv_gbps: f64,
    pub q8_0_speedup: f64,
    pub q4_k_gemv_ms: f64,
    pub q4_k_gemv_gbps: f64,
    pub q4_k_speedup: f64,
    pub q6_k_gemv_ms: f64,
    pub q6_k_gemv_gbps: f64,
    pub q6_k_speedup: f64,
    pub vulkan_fast_gemv: Vec<VulkanFastGemvEntry>,
    pub collective_ranks: u32,
    pub collective_transport: Option<String>,
    pub collective_link_gbps: Option<f64>,
    pub collective_latency_us: Option<f64>,
    pub allreduce_mib: usize,
    pub allreduce_busbw_gbps: Option<f64>,
    pub hetero_plan_regime: Option<String>,
    pub coopmat_dim: Option<usize>,
    pub coopmat_ms: Option<f64>,
    pub coopmat_tflops: Option<f64>,
    pub coopmat_q4k_shape: Option<[usize; 3]>,
    pub coopmat_q4k_ms: Option<f64>,
    pub coopmat_q4k_tflops: Option<f64>,
    pub coopmat_q4k_gbps: Option<f64>,
    pub coopmat_q6k_shape: Option<[usize; 3]>,
    pub coopmat_q6k_ms: Option<f64>,
    pub coopmat_q6k_tflops: Option<f64>,
    pub coopmat_q6k_gbps: Option<f64>,
    pub model_label: Option<String>,
    pub model_prefill_tok_s: Option<f64>,
    pub model_decode_tok_s: Option<f64>,
    pub model_vram_mib: Option<u64>,
}

impl BenchReport {
    pub fn to_markdown_row(&self) -> String {
        let coll_col = match (&self.collective_transport, self.collective_link_gbps, self.allreduce_busbw_gbps) {
            (Some(tr), Some(bw), Some(bus)) => format!("{tr} {bw:.1} GB/s (BusBW {bus:.1} GB/s)"),
            (Some(tr), Some(bw), None) => format!("{tr} {bw:.1} GB/s"),
            _ => "—".to_owned(),
        };
        let model_col = match (self.model_prefill_tok_s, self.model_decode_tok_s) {
            (Some(p), Some(d)) => format!("{p:.1} / {d:.1} tok/s"),
            _ => "—".to_owned(),
        };
        let vf_f16 = self.vulkan_fast_gemv.iter().find(|e| e.label == "F16");
        let vf_q4k = self.vulkan_fast_gemv.iter().find(|e| e.label == "Q4_K");
        let (best_f16_ms, best_f16_gbps) = match vf_f16 {
            Some(e) if e.gbps > self.f16_gemv_gbps => (e.ms, e.gbps),
            _ => (self.f16_gemv_ms, self.f16_gemv_gbps),
        };
        let (best_q4k_ms, best_q4k_gbps) = match vf_q4k {
            Some(e) if e.gbps > self.q4_k_gemv_gbps => (e.ms, e.gbps),
            _ => (self.q4_k_gemv_ms, self.q4_k_gemv_gbps),
        };
        let best_q4k_speedup = if best_q4k_ms > 0.0 {
            best_f16_ms / best_q4k_ms
        } else {
            self.q4_k_speedup
        };
        let backend_col = if !self.vulkan_fast_gemv.is_empty() {
            format!("{}/Vulkan-Fast", self.backend)
        } else {
            self.backend.clone()
        };
        let gemm_col = match self.coopmat_tflops {
            Some(tf) => format!("{:.2} TF (CoopMat {:.1} TF)", self.fp32_gemm_tflops, tf),
            None => format!("{:.2} TF", self.fp32_gemm_tflops),
        };
        format!(
            "| {} | {} | {} | {} | {:.1} GB/s | {:.1} GB/s ({:.2}x) | {} | {} |",
            self.adapter,
            backend_col,
            self.os_arch,
            gemm_col,
            best_f16_gbps,
            best_q4k_gbps,
            best_q4k_speedup,
            coll_col,
            model_col
        )
    }

    pub fn to_json_string(&self) -> String {
        let opt_f64 = |v: Option<f64>| match v {
            Some(x) => format!("{x:.4}"),
            None => "null".to_owned(),
        };
        let opt_u64 = |v: Option<u64>| match v {
            Some(x) => x.to_string(),
            None => "null".to_owned(),
        };
        let opt_str = |v: &Option<String>| match v {
            Some(s) => escape_json_str(s),
            None => "null".to_owned(),
        };

        let vfast_json: Vec<String> = self
            .vulkan_fast_gemv
            .iter()
            .map(|v| {
                format!(
                    "{{\"kind\":{},\"ms\":{:.3},\"gbps\":{:.2},\"dp4a\":{}}}",
                    escape_json_str(&v.label),
                    v.ms,
                    v.gbps,
                    v.dp4a
                )
            })
            .collect();

        format!(
            "{{\
             \"adapter\":{},\"device_type\":{},\"backend\":{},\"os_arch\":{},\
             \"subgroups\":{},\"shader_f16\":{},\"quick\":{},\
             \"fp32_gemm\":{{\"dim\":{},\"ms\":{:.3},\"tflops\":{:.4}}},\
             \"gemv_f16\":{{\"dim\":{},\"ms\":{:.3},\"gbps\":{:.2}}},\
             \"gemv_q8_0\":{{\"dim\":{},\"ms\":{:.3},\"gbps\":{:.2},\"speedup_vs_f16\":{:.2}}},\
             \"gemv_q4_k\":{{\"dim\":{},\"ms\":{:.3},\"gbps\":{:.2},\"speedup_vs_f16\":{:.2}}},\
             \"gemv_q6_k\":{{\"dim\":{},\"ms\":{:.3},\"gbps\":{:.2},\"speedup_vs_f16\":{:.2}}},\
             \"vulkan_fast_gemv\":[{}],\
             \"collective\":{{\"ranks\":{},\"transport\":{},\"link_gbps\":{},\"latency_us\":{},\"allreduce_mib\":{},\"allreduce_busbw_gbps\":{},\"hetero_regime\":{}}},\
             \"coopmat_gemm\":{{\"dim\":{},\"ms\":{},\"tflops\":{}}},\
             \"coopmat_q4k_gemm\":{{\"m\":{},\"k\":{},\"n\":{},\"ms\":{},\"tflops\":{},\"gbps\":{}}},\
             \"coopmat_q6k_gemm\":{{\"m\":{},\"k\":{},\"n\":{},\"ms\":{},\"tflops\":{},\"gbps\":{}}},\
             \"model\":{{\"name\":{},\"prefill_tok_s\":{},\"decode_tok_s\":{},\"vram_mib\":{}}},\
             \"markdown_row\":{}\
             }}",
            escape_json_str(&self.adapter),
            escape_json_str(&self.device_type),
            escape_json_str(&self.backend),
            escape_json_str(&self.os_arch),
            self.subgroups,
            self.shader_f16,
            self.quick,
            self.fp32_gemm_dim,
            self.fp32_gemm_ms,
            self.fp32_gemm_tflops,
            self.gemv_dim,
            self.f16_gemv_ms,
            self.f16_gemv_gbps,
            self.gemv_dim,
            self.q8_0_gemv_ms,
            self.q8_0_gemv_gbps,
            self.q8_0_speedup,
            self.gemv_dim,
            self.q4_k_gemv_ms,
            self.q4_k_gemv_gbps,
            self.q4_k_speedup,
            self.gemv_dim,
            self.q6_k_gemv_ms,
            self.q6_k_gemv_gbps,
            self.q6_k_speedup,
            vfast_json.join(","),
            self.collective_ranks,
            opt_str(&self.collective_transport),
            opt_f64(self.collective_link_gbps),
            opt_f64(self.collective_latency_us),
            self.allreduce_mib,
            opt_f64(self.allreduce_busbw_gbps),
            opt_str(&self.hetero_plan_regime),
            self.coopmat_dim
                .map(|d| d.to_string())
                .unwrap_or_else(|| "null".to_owned()),
            opt_f64(self.coopmat_ms),
            opt_f64(self.coopmat_tflops),
            self.coopmat_q4k_shape
                .map(|s| s[0].to_string())
                .unwrap_or_else(|| "null".to_owned()),
            self.coopmat_q4k_shape
                .map(|s| s[1].to_string())
                .unwrap_or_else(|| "null".to_owned()),
            self.coopmat_q4k_shape
                .map(|s| s[2].to_string())
                .unwrap_or_else(|| "null".to_owned()),
            opt_f64(self.coopmat_q4k_ms),
            opt_f64(self.coopmat_q4k_tflops),
            opt_f64(self.coopmat_q4k_gbps),
            self.coopmat_q6k_shape
                .map(|s| s[0].to_string())
                .unwrap_or_else(|| "null".to_owned()),
            self.coopmat_q6k_shape
                .map(|s| s[1].to_string())
                .unwrap_or_else(|| "null".to_owned()),
            self.coopmat_q6k_shape
                .map(|s| s[2].to_string())
                .unwrap_or_else(|| "null".to_owned()),
            opt_f64(self.coopmat_q6k_ms),
            opt_f64(self.coopmat_q6k_tflops),
            opt_f64(self.coopmat_q6k_gbps),
            opt_str(&self.model_label),
            opt_f64(self.model_prefill_tok_s),
            opt_f64(self.model_decode_tok_s),
            opt_u64(self.model_vram_mib),
            escape_json_str(&self.to_markdown_row())
        )
    }
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) && !samples.is_empty() {
        0.5 * (samples[mid - 1] + samples[mid])
    } else {
        samples.get(mid).copied().unwrap_or(0.0)
    }
}

fn transport_name(code: u32) -> &'static str {
    match code {
        TRANSPORT_PEER_TO_PEER => "PEER_TO_PEER",
        TRANSPORT_HOST_SHARED_DMA => "HOST_SHARED_DMA",
        _ => "HOST_STAGED",
    }
}

fn bench_op(engine: &Engine, iters: usize, mut op: impl FnMut() -> Result<(), String>) -> Result<f64, String> {
    // 3 warm-up dispatches so discrete GPUs ramp up to peak P0 clocks before timing.
    for _ in 0..3 {
        op()?;
    }
    engine
        .synchronize()
        .map_err(|e| format!("GPU sync failed during warmup: {e:?}"))?;

    let mut timings = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        op()?;
        engine
            .synchronize()
            .map_err(|e| format!("GPU sync failed during bench: {e:?}"))?;
        timings.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(median_ms(&mut timings))
}

fn bench_batched_gemv<T>(
    engine: &Engine,
    iters: usize,
    batch_dispatches: usize,
    mut op: impl FnMut() -> Result<T, String>,
) -> Result<f64, String> {
    let n = batch_dispatches.max(1);
    // 2 full batched warm-ups before measuring sustained memory bandwidth.
    for _ in 0..2 {
        let mut warm = Vec::with_capacity(n);
        {
            let _batch = engine
                .open_batch()
                .map_err(|e| format!("open_batch failed during GEMV warmup: {e:?}"))?;
            for _ in 0..n {
                warm.push(op()?);
            }
        }
        engine
            .synchronize()
            .map_err(|e| format!("GPU sync failed during GEMV warmup: {e:?}"))?;
    }

    let mut timings = Vec::with_capacity(iters);
    for _ in 0..iters {
        let mut kept = Vec::with_capacity(n);
        let t0 = Instant::now();
        {
            let _batch = engine
                .open_batch()
                .map_err(|e| format!("open_batch failed during GEMV bench: {e:?}"))?;
            for _ in 0..n {
                kept.push(op()?);
            }
        }
        engine
            .synchronize()
            .map_err(|e| format!("GPU sync failed during GEMV bench: {e:?}"))?;
        timings.push(t0.elapsed().as_secs_f64() * 1000.0 / (n as f64));
    }
    Ok(median_ms(&mut timings))
}

fn fill_nonzero_f32(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i.wrapping_mul(seed).wrapping_add(3)) % 17) as f32 - 8.0) * 0.0625 + 0.03125)
        .collect()
}

fn fill_nonzero_f16_bits(len: usize, rot: usize) -> Vec<u16> {
    const PAT: [u16; 4] = [0x3400, 0x3800, 0xB400, 0x3600];
    (0..len).map(|i| PAT[(i + rot) & 3]).collect()
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn fill_nonzero_f16_u32(words: usize, rot: usize) -> Vec<u32> {
    const PAT: [u32; 4] = [0x3800_3400, 0x3600_B400, 0xB800_3200, 0x3A00_3500];
    (0..words).map(|i| PAT[(i + rot) & 3]).collect()
}

fn fill_nonzero_quant_bytes(qt: QuantType, rows: usize, cols: usize) -> Result<Vec<u8>, String> {
    let row_len = qt
        .row_bytes(cols)
        .map_err(|e| format!("{qt:?} row_bytes failed: {e:?}"))?;
    let mut templates = Vec::with_capacity(4);
    for t in 0..4 {
        let row_f32 = fill_nonzero_f32(cols, t * 3 + 1);
        let q = hc4rs::kernels::quant::quantize_row_cpu(qt, &row_f32)
            .map_err(|e| format!("{qt:?} cpu quantize failed: {e:?}"))?;
        templates.push(q);
    }
    let mut out = vec![0u8; rows * row_len];
    for r in 0..rows {
        let dst = &mut out[r * row_len..(r + 1) * row_len];
        dst.copy_from_slice(&templates[r & 3]);
    }
    Ok(out)
}

pub fn run_bench(args: &BenchArgs) -> Result<BenchReport, String> {
    let engine = Engine::init().map_err(|e| format!("GPU engine init failed: {e:?}"))?;
    let (adapter, stats, _) = probe_engine_snapshot()?;

    let gemm_dim = if args.quick { 512 } else { 2048 };
    let gemv_dim = if args.quick { 1024 } else { 4096 };
    let gemm_iters = if args.quick { 2 } else { 3 };
    let gemv_iters = if args.quick { 3 } else { 5 };

    // 1. FP32 GEMM (deterministic non-zero operands to defeat zero/delta compression)
    let a_gemm_data = fill_nonzero_f32(gemm_dim * gemm_dim, 1);
    let b_gemm_data = fill_nonzero_f32(gemm_dim * gemm_dim, 5);
    let a_gemm = Tensor::from_f32(&a_gemm_data, &[gemm_dim, gemm_dim])
        .map_err(|e| format!("alloc gemm A failed: {e:?}"))?;
    let b_gemm = Tensor::from_f32(&b_gemm_data, &[gemm_dim, gemm_dim])
        .map_err(|e| format!("alloc gemm B failed: {e:?}"))?;
    // P8 idle-clock warmup before wgpu FP32 GEMM (>= 30 ms / >= 10 ms under --quick, max 16 passes).
    let wgpu_warm_ms = if args.quick { 10.0 } else { 30.0 };
    let warm_t0 = Instant::now();
    for pass in 0..16 {
        let _ = Linalg::matmul(&a_gemm, &b_gemm).map_err(|e| format!("FP32 GEMM warmup failed: {e:?}"))?;
        engine
            .synchronize()
            .map_err(|e| format!("GPU sync failed during FP32 warmup: {e:?}"))?;
        if pass >= 2 && warm_t0.elapsed().as_secs_f64() * 1000.0 >= wgpu_warm_ms {
            break;
        }
    }
    let fp32_gemm_ms = bench_op(&engine, gemm_iters, || {
        let _ = Linalg::matmul(&a_gemm, &b_gemm).map_err(|e| format!("FP32 GEMM failed: {e:?}"))?;
        Ok(())
    })?;
    drop(a_gemm);
    drop(b_gemm);
    let fp32_gemm_tflops =
        (2.0 * (gemm_dim as f64).powi(3)) / ((fp32_gemm_ms * 1e-3) * 1e12);

    // 2. Decode GEMV (F16, Q8_0, Q4_K) — batched (16x) to measure sustained GPU bandwidth
    const GEMV_BATCH: usize = 16;
    let x_vec = Tensor::from_f32(&fill_nonzero_f32(gemv_dim, 2), &[1, gemv_dim])
        .map_err(|e| format!("alloc gemv X failed: {e:?}"))?;
    let w_f16 = Tensor::from_slice_f16_bits(&fill_nonzero_f16_bits(gemv_dim * gemv_dim, 0), &[gemv_dim, gemv_dim])
        .map_err(|e| format!("alloc gemv F16 failed: {e:?}"))?;
    let warm_f16_t0 = Instant::now();
    for pass in 0..16 {
        let _ = Linalg::matmul_transposed_b(&x_vec, &w_f16)
            .map_err(|e| format!("F16 GEMV warmup failed: {e:?}"))?;
        engine
            .synchronize()
            .map_err(|e| format!("GPU sync failed during F16 warmup: {e:?}"))?;
        if pass >= 2 && warm_f16_t0.elapsed().as_secs_f64() * 1000.0 >= wgpu_warm_ms {
            break;
        }
    }
    let f16_gemv_ms = bench_batched_gemv(&engine, gemv_iters, GEMV_BATCH, || {
        Linalg::matmul_transposed_b(&x_vec, &w_f16).map_err(|e| format!("F16 GEMV failed: {e:?}"))
    })?;
    drop(w_f16);
    let f16_bytes = (gemv_dim as f64) * (gemv_dim as f64) * 2.0;
    let f16_gemv_gbps = f16_bytes / ((f16_gemv_ms * 1e-3) * 1e9);

    let q8_raw = fill_nonzero_quant_bytes(QuantType::Q8_0, gemv_dim, gemv_dim)?;
    let q8_bytes_len = q8_raw.len();
    let w_q8 = QuantizedTensor::from_bytes(&q8_raw, QuantType::Q8_0, &[gemv_dim, gemv_dim])
        .map_err(|e| format!("Q8_0 upload failed: {e:?}"))?;
    let q8_0_gemv_ms = bench_batched_gemv(&engine, gemv_iters, GEMV_BATCH, || {
        Linalg::matmul_quantized(&x_vec, &w_q8).map_err(|e| format!("Q8_0 GEMV failed: {e:?}"))
    })?;
    let q8_0_gemv_gbps = (q8_bytes_len as f64) / ((q8_0_gemv_ms * 1e-3) * 1e9);
    let q8_0_speedup = if q8_0_gemv_ms > 0.0 { f16_gemv_ms / q8_0_gemv_ms } else { 0.0 };
    drop(w_q8);

    let q4k_raw = fill_nonzero_quant_bytes(QuantType::Q4_K, gemv_dim, gemv_dim)?;
    let q4k_bytes_len = q4k_raw.len();
    let w_q4k = QuantizedTensor::from_bytes(&q4k_raw, QuantType::Q4_K, &[gemv_dim, gemv_dim])
        .map_err(|e| format!("Q4_K upload failed: {e:?}"))?;
    let q4_k_gemv_ms = bench_batched_gemv(&engine, gemv_iters, GEMV_BATCH, || {
        Linalg::matmul_quantized(&x_vec, &w_q4k).map_err(|e| format!("Q4_K GEMV failed: {e:?}"))
    })?;
    let q4_k_gemv_gbps = (q4k_bytes_len as f64) / ((q4_k_gemv_ms * 1e-3) * 1e9);
    let q4_k_speedup = if q4_k_gemv_ms > 0.0 { f16_gemv_ms / q4_k_gemv_ms } else { 0.0 };
    drop(w_q4k);

    let q6k_raw = fill_nonzero_quant_bytes(QuantType::Q6_K, gemv_dim, gemv_dim)?;
    let q6k_bytes_len = q6k_raw.len();
    let w_q6k = QuantizedTensor::from_bytes(&q6k_raw, QuantType::Q6_K, &[gemv_dim, gemv_dim])
        .map_err(|e| format!("Q6_K upload failed: {e:?}"))?;
    let q6_k_gemv_ms = bench_batched_gemv(&engine, gemv_iters, GEMV_BATCH, || {
        Linalg::matmul_quantized(&x_vec, &w_q6k).map_err(|e| format!("Q6_K GEMV failed: {e:?}"))
    })?;
    let q6_k_gemv_gbps = (q6k_bytes_len as f64) / ((q6_k_gemv_ms * 1e-3) * 1e9);
    let q6_k_speedup = if q6_k_gemv_ms > 0.0 { f16_gemv_ms / q6_k_gemv_ms } else { 0.0 };
    drop(w_q6k);
    drop(x_vec);

    let vulkan_fast_gemv = bench_vulkan_fast_gemv_suite(gemv_dim, gemv_iters, GEMV_BATCH, args.quick);
    let coopmat_dim_req = if args.quick { 1024 } else { 2048 };
    let coopmat_res = bench_vulkan_fast_coopmat_gemm(coopmat_dim_req, gemm_iters);
    let (coopmat_dim, coopmat_ms, coopmat_tflops) = match coopmat_res {
        Some((ms, tf)) => (Some(coopmat_dim_req), Some(ms), Some(tf)),
        None => (None, None, None),
    };
    let coopmat_q4k_req = if args.quick {
        [64usize, 1024usize, 1024usize]
    } else {
        [128usize, 4096usize, 4096usize]
    };
    let (coopmat_q4k_shape, coopmat_q4k_ms, coopmat_q4k_tflops, coopmat_q4k_gbps) =
        match bench_vulkan_fast_coopmat_q4k(coopmat_q4k_req[0], coopmat_q4k_req[1], coopmat_q4k_req[2], gemm_iters) {
            Some((ms, tf, gbps)) => (Some(coopmat_q4k_req), Some(ms), Some(tf), Some(gbps)),
            None => (None, None, None, None),
        };
    let coopmat_q6k_req = coopmat_q4k_req;
    let (coopmat_q6k_shape, coopmat_q6k_ms, coopmat_q6k_tflops, coopmat_q6k_gbps) =
        match bench_vulkan_fast_coopmat_q6k(coopmat_q6k_req[0], coopmat_q6k_req[1], coopmat_q6k_req[2], gemm_iters) {
            Some((ms, tf, gbps)) => (Some(coopmat_q6k_req), Some(ms), Some(tf), Some(gbps)),
            None => (None, None, None, None),
        };

    // 3. Multi-GPU Collective Probe + AllReduce BusBW
    let req_ranks = args.ranks.unwrap_or(2).max(1);
    let allreduce_mib = if args.quick { 2 } else { 16 };
    let mut collective_ranks = 0u32;
    let mut collective_transport = None;
    let mut collective_link_gbps = None;
    let mut collective_latency_us = None;
    let mut allreduce_busbw_gbps = None;
    let mut hetero_plan_regime = None;

    if let Ok(coll) = Collective::open(req_ranks) {
        collective_ranks = coll.ranks().unwrap_or(0);
        if let Ok(links) = coll.links()
            && let Some(best) = links
                .iter()
                .filter(|l| l.src_rank != l.dst_rank)
                .max_by(|a, b| a.bandwidth_gbps.total_cmp(&b.bandwidth_gbps))
        {
            collective_transport = Some(transport_name(best.transport).to_owned());
            collective_link_gbps = Some(best.bandwidth_gbps);
            collective_latency_us = Some(best.latency_us);
        }

        if args.include_cpu
            && let (Ok(profiles), Ok(links)) = (coll.device_profiles(), coll.links())
        {
            let cpu = HostCpuProfile {
                ram_bytes: 16 * 1024 * 1024 * 1024,
                compute_gflops: 250.0,
                ram_bandwidth_gbps: 45.0,
                aggregate_pcie_gbps: 16.0,
            };
            let mut spec = WorkloadSpec::new(1024, 1e6, 4096, 1024 * 1024);
            spec.host_cpu = cpu;
            let kv = SplitKvSpec::new(256, 4096, 2e5, 65536);
            if let Ok(plan) = Optimizer::plan_roles(&profiles, &links, &spec, &kv) {
                hetero_plan_regime = Some(plan.regime.to_owned());
            }
        }

        if req_ranks >= 2 {
            let elems = (allreduce_mib * 1024 * 1024) / 4;
            let payload = vec![0.25f32; elems];
            let mut bufs = Vec::with_capacity(req_ranks as usize);
            let mut alloc_ok = true;
            for r in 0..req_ranks {
                match coll.alloc(r, elems as u64) {
                    Ok(id) => {
                        if coll.write(id, &payload).is_err() {
                            alloc_ok = false;
                        }
                        bufs.push(id);
                    }
                    Err(_) => {
                        alloc_ok = false;
                        break;
                    }
                }
            }
            if alloc_ok && bufs.len() == req_ranks as usize && coll.allreduce_sum(&bufs).is_ok() {
                let iters = if args.quick { 2 } else { 3 };
                let mut times = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    if coll.allreduce_sum(&bufs).is_ok() {
                        times.push(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                if !times.is_empty() {
                    let med_ms = median_ms(&mut times);
                    let bytes = (elems * 4) as f64;
                    let n = req_ranks as f64;
                    let bus_bytes = bytes * 2.0 * (n - 1.0) / n;
                    allreduce_busbw_gbps = Some(bus_bytes / ((med_ms * 1e-3) * 1e9));
                }
            }
            for id in bufs {
                let _ = coll.free(id);
            }
        }
    }

    // 4. Optional End-to-End LLM Benchmark (--model)
    let mut model_label = None;
    let mut model_prefill_tok_s = None;
    let mut model_decode_tok_s = None;
    let mut model_vram_mib = None;

    if let Some(ref raw_model) = args.model {
        let resolved = hf::resolve_model_target(raw_model)?;
        model_label = Some(
            resolved
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| raw_model.clone()),
        );
        let backend = LlmBackend::from_env();
        let (mut runner, tokenizer, _, _, _) =
            UnifiedLlmRunner::load_with_dtype(&resolved, DType::F16, 256, DType::F16, backend, None)
                .map_err(|e| format!("failed to load benchmark model {}: {e:?}", resolved.display()))?;
        let bos = runner.config().bos_token_id.or(tokenizer.bos_token_id).unwrap_or(1);
        let _ = runner.warmup(bos);
        runner.reset_kv_cache();

        let prompt = vec![bos; 16];
        let cfg = GenerationConfig {
            max_new_tokens: 16,
            sampler: SamplerConfig::greedy(),
            stop_token_ids: Vec::new(),
            enable_auto_morph: true,
            ..GenerationConfig::default()
        };
        let (_, gen_stats) = runner
            .generate_stream(&tokenizer, &prompt, &cfg, &[], |_| true)
            .map_err(|e| format!("model benchmark failed: {e:?}"))?;
        model_prefill_tok_s = Some(gen_stats.prefill_tok_per_sec);
        model_decode_tok_s = Some(gen_stats.decode_tok_per_sec);
        model_vram_mib = Some(gen_stats.live_vram_bytes / (1024 * 1024));
    }

    Ok(BenchReport {
        adapter: adapter.name,
        device_type: device_type_name(adapter.device_type).to_owned(),
        backend: backend_name(stats.backend as u32).to_owned(),
        os_arch: os_arch_label(),
        subgroups: (stats.features & FEATURE_SUBGROUPS) != 0,
        shader_f16: (stats.features & FEATURE_SHADER_F16) != 0,
        quick: args.quick,
        fp32_gemm_dim: gemm_dim,
        fp32_gemm_ms,
        fp32_gemm_tflops,
        gemv_dim,
        f16_gemv_ms,
        f16_gemv_gbps,
        q8_0_gemv_ms,
        q8_0_gemv_gbps,
        q8_0_speedup,
        q4_k_gemv_ms,
        q4_k_gemv_gbps,
        q4_k_speedup,
        q6_k_gemv_ms,
        q6_k_gemv_gbps,
        q6_k_speedup,
        vulkan_fast_gemv,
        collective_ranks,
        collective_transport,
        collective_link_gbps,
        collective_latency_us,
        allreduce_mib,
        allreduce_busbw_gbps,
        hetero_plan_regime,
        coopmat_dim,
        coopmat_ms,
        coopmat_tflops,
        coopmat_q4k_shape,
        coopmat_q4k_ms,
        coopmat_q4k_tflops,
        coopmat_q4k_gbps,
        coopmat_q6k_shape,
        coopmat_q6k_ms,
        coopmat_q6k_tflops,
        coopmat_q6k_gbps,
        model_label,
        model_prefill_tok_s,
        model_decode_tok_s,
        model_vram_mib,
    })
}

fn bench_vulkan_fast_gemv_suite(
    dim: usize,
    iters: usize,
    batch: usize,
    quick: bool,
) -> Vec<VulkanFastGemvEntry> {
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = (dim, iters, batch, quick);
        Vec::new()
    }
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        use hc4rs::vulkan_fast::{
            ProfileStage, VulkanFastDevice, gemv_dp4a_rows_per_wg, pipe_names, push_words,
            quantize_q8_1_dispatch_x,
        };

        if !hc4rs::vulkan_fast::is_available() {
            return Vec::new();
        }
        let Ok(mut dev) = VulkanFastDevice::new() else {
            return Vec::new();
        };
        let use_dp4a = dev.caps().supports_dp4a;
        let sg32_exact = dev.is_sg32_exact();
        let Ok(buf_a) = dev.alloc_device((dim * 4) as u64) else {
            return Vec::new();
        };
        let Ok(buf_q8) = dev.alloc_device(((dim / 32) * 9 * 4) as u64) else {
            return Vec::new();
        };
        let Ok(buf_out) = dev.alloc_device((dim * 4) as u64) else {
            return Vec::new();
        };
        let Ok(set_q8) = dev.alloc_descriptor_set(&[&buf_a, &buf_q8]) else {
            return Vec::new();
        };
        let _ = dev.upload_f32(&buf_a, &fill_nonzero_f32(dim, 1));

        let mut out = Vec::new();

        // F16 GEMV on vulkan_fast
        let f16_bytes = dim * dim * 2;
        if let Ok(buf_w) = dev.alloc_device(f16_bytes as u64)
            && let Ok(set_w) = dev.alloc_linear_descriptor_set(&buf_a, &buf_w, None, &buf_out, false)
        {
            let _ = dev.upload_u32(&buf_w, &fill_nonzero_f16_u32(f16_bytes / 4, 0));
            // P8 idle-clock warmup burst (>= 60 ms wall time, >= 15 ms under --quick, max 32 batches)
            // so discrete GPUs ramp to P0 boost before timing F16 / Q8_0 / Q4_K / Q6_K / Q4_0.
            let target_warm_ms = if quick { 15.0 } else { 60.0 };
            let warm_pc = push_words(&[dim as u32, dim as u32, 0]);
            let warm_gx = (dim as u32).div_ceil(4);
            let warm_t0 = Instant::now();
            for _ in 0..32 {
                if dev.begin_batch(false).is_ok() {
                    for b_i in 0..batch {
                        let _ = dev.dispatch(
                            pipe_names::GEMV_F16,
                            set_w,
                            &warm_pc,
                            warm_gx,
                            1,
                            1,
                            ProfileStage::Mlp,
                            b_i > 0,
                        );
                    }
                    let _ = dev.submit_batch_sync();
                }
                if warm_t0.elapsed().as_secs_f64() * 1000.0 >= target_warm_ms {
                    break;
                }
            }
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                if dev.begin_batch(false).is_ok() {
                    for b_i in 0..batch {
                        let _ = dev.dispatch(
                            pipe_names::GEMV_F16,
                            set_w,
                            &push_words(&[dim as u32, dim as u32, 0]),
                            (dim as u32).div_ceil(4),
                            1,
                            1,
                            ProfileStage::Mlp,
                            b_i > 0,
                        );
                    }
                    if dev.submit_batch_sync().is_ok() {
                        times.push((t0.elapsed().as_secs_f64() * 1000.0) / batch as f64);
                    }
                }
            }
            if !times.is_empty() {
                let ms = median_ms(&mut times);
                let gbps = (f16_bytes as f64) / ((ms * 1e-3) * 1e9);
                out.push(VulkanFastGemvEntry {
                    label: "F16".to_owned(),
                    ms,
                    gbps,
                    dp4a: false,
                });
            }
        }

        // Quantized GEMV on vulkan_fast (`dp4a` Q8_1+OpSDot when supported, else direct-u32)
        for (q, label) in [
            (QuantType::Q8_0, "Q8_0"),
            (QuantType::Q4_K, "Q4_K"),
            (QuantType::Q6_K, "Q6_K"),
            (QuantType::Q4_0, "Q4_0"),
        ] {
            let Ok(bytes_len) = q.byte_size_for_elements((dim * dim) as u64) else {
                continue;
            };
            let alloc_len = (((bytes_len as usize) + 3) & !3) + 4;
            let Ok(buf_w) = dev.alloc_device(alloc_len as u64) else {
                continue;
            };
            if let Ok(q_bytes) = fill_nonzero_quant_bytes(q, dim, dim) {
                let _ = dev.upload_buf_bytes(&buf_w, &q_bytes);
            }
            let a_src = if use_dp4a { &buf_q8 } else { &buf_a };
            let Ok(set_w) = dev.alloc_linear_descriptor_set(a_src, &buf_w, None, &buf_out, false) else {
                continue;
            };
            let pipe = if use_dp4a {
                pipe_names::gemv_dp4a(q)
            } else {
                pipe_names::gemv_f32_fb(q)
            };

            let gemv_rows = if use_dp4a { gemv_dp4a_rows_per_wg() } else { 4 };
            // Warmup
            if dev.begin_batch(false).is_ok() {
                if use_dp4a {
                    let _ = dev.dispatch(
                        pipe_names::QUANTIZE_Q8_1,
                        set_q8,
                        &push_words(&[dim as u32, 1]),
                        quantize_q8_1_dispatch_x(dim, sg32_exact),
                        1,
                        1,
                        ProfileStage::Mlp,
                        false,
                    );
                }
                let _ = dev.dispatch(
                    pipe,
                    set_w,
                    &push_words(&[dim as u32, dim as u32, 0]),
                    (dim as u32).div_ceil(gemv_rows),
                    1,
                    1,
                    ProfileStage::Mlp,
                    use_dp4a,
                );
                let _ = dev.submit_batch_sync();
            }

            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                if dev.begin_batch(false).is_ok() {
                    if use_dp4a {
                        let _ = dev.dispatch(
                            pipe_names::QUANTIZE_Q8_1,
                            set_q8,
                            &push_words(&[dim as u32, 1]),
                            quantize_q8_1_dispatch_x(dim, sg32_exact),
                            1,
                            1,
                            ProfileStage::Mlp,
                            false,
                        );
                    }
                    for b_i in 0..batch {
                        let _ = dev.dispatch(
                            pipe,
                            set_w,
                            &push_words(&[dim as u32, dim as u32, 0]),
                            (dim as u32).div_ceil(gemv_rows),
                            1,
                            1,
                            ProfileStage::Mlp,
                            use_dp4a || b_i > 0,
                        );
                    }
                    if dev.submit_batch_sync().is_ok() {
                        times.push((t0.elapsed().as_secs_f64() * 1000.0) / batch as f64);
                    }
                }
            }
            if !times.is_empty() {
                let ms = median_ms(&mut times);
                let gbps = (bytes_len as f64) / ((ms * 1e-3) * 1e9);
                out.push(VulkanFastGemvEntry {
                    label: label.to_owned(),
                    ms,
                    gbps,
                    dp4a: use_dp4a,
                });
            }
        }
        out
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn run_coopmat_timed(
    dev: &mut hc4rs::vulkan_fast::VulkanFastDevice,
    pipe_name: &str,
    tile_m: usize,
    set: hc4rs::vulkan_fast::FastDescriptorSet,
    shape: [usize; 3],
    iters: usize,
) -> Option<f64> {
    use hc4rs::vulkan_fast::{ProfileStage, push_words};

    let [m, k, n] = shape;
    let pc = push_words(&[m as u32, k as u32, n as u32, 0]);
    let gx = (n as u32).div_ceil(128);
    let gy = (m as u32).div_ceil(tile_m as u32);
    const COOP_WARMUP: usize = 3;
    const COOP_BATCH: usize = 10;

    if dev.begin_batch(false).is_ok() {
        for b_i in 0..COOP_WARMUP {
            let _ = dev.dispatch(pipe_name, set, &pc, gx, gy, 1, ProfileStage::Mlp, b_i > 0);
        }
        let _ = dev.submit_batch_sync();
    }
    let mut times = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        let t0 = Instant::now();
        if dev.begin_batch(false).is_ok() {
            for b_i in 0..COOP_BATCH {
                let _ = dev.dispatch(pipe_name, set, &pc, gx, gy, 1, ProfileStage::Mlp, b_i > 0);
            }
            if dev.submit_batch_sync().is_ok() {
                times.push((t0.elapsed().as_secs_f64() * 1000.0) / COOP_BATCH as f64);
            }
        }
    }
    (!times.is_empty()).then(|| median_ms(&mut times))
}

fn bench_vulkan_fast_coopmat_gemm(dim: usize, iters: usize) -> Option<(f64, f64)> {
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = (dim, iters);
        None
    }
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        use hc4rs::vulkan_fast::{VulkanFastDevice, pipe_names};

        if !hc4rs::vulkan_fast::is_available() {
            return None;
        }
        let mut dev = VulkanFastDevice::new().ok()?;
        if !dev.has_coopmat_gemm() {
            return None;
        }
        let (pipe_name, tile_m) = if dim >= 96 || !dev.has_coopmat_f16_bm64() {
            (pipe_names::COOPMAT_GEMM_F16, 128usize)
        } else {
            (pipe_names::COOPMAT_GEMM_F16_64, 64usize)
        };
        let ab_bytes = (dim * dim * 2) as u64;
        let out_bytes = (dim * dim * 4) as u64;
        let buf_a = dev.alloc_device(ab_bytes).ok()?;
        let buf_b = dev.alloc_device(ab_bytes).ok()?;
        let buf_out = dev.alloc_device(out_bytes).ok()?;
        let _ = dev.upload_u32(&buf_a, &fill_nonzero_f16_u32((dim * dim) / 2, 0));
        let _ = dev.upload_u32(&buf_b, &fill_nonzero_f16_u32((dim * dim) / 2, 2));
        let set = dev
            .alloc_linear_descriptor_set(&buf_a, &buf_b, None, &buf_out, false)
            .ok()?;
        let ms = run_coopmat_timed(
            &mut dev,
            pipe_name,
            tile_m,
            set,
            [dim, dim, dim],
            iters,
        )?;
        let tflops = (2.0 * (dim as f64).powi(3)) / ((ms * 1e-3) * 1e12);
        Some((ms, tflops))
    }
}

fn bench_vulkan_fast_coopmat_q4k(
    m: usize,
    k: usize,
    n: usize,
    iters: usize,
) -> Option<(f64, f64, f64)> {
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = (m, k, n, iters);
        None
    }
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        use hc4rs::vulkan_fast::{VulkanFastDevice, pipe_names};

        if !hc4rs::vulkan_fast::is_available() {
            return None;
        }
        let mut dev = VulkanFastDevice::new().ok()?;
        if !dev.has_coopmat_q4k_gemm() {
            return None;
        }
        let (pipe_name, tile_m) = if m >= 96 || !dev.has_coopmat_q4k_bm64() {
            (pipe_names::COOPMAT_GEMM_Q4K, 128usize)
        } else {
            (pipe_names::COOPMAT_GEMM_Q4K_64, 64usize)
        };
        let a_bytes = (m * k * 2) as u64;
        let b_bytes = ((n * (k / 256) * 144) as u64).max(16);
        let out_bytes = (m * n * 4) as u64;
        let buf_a = dev.alloc_device(a_bytes).ok()?;
        let buf_b = dev.alloc_device(b_bytes).ok()?;
        let buf_out = dev.alloc_device(out_bytes).ok()?;
        let _ = dev.upload_u32(&buf_a, &fill_nonzero_f16_u32((m * k) / 2, 1));
        if let Ok(q4k_bytes) = fill_nonzero_quant_bytes(QuantType::Q4_K, n, k) {
            let _ = dev.upload_buf_bytes(&buf_b, &q4k_bytes);
        }
        let set = dev
            .alloc_linear_descriptor_set(&buf_a, &buf_b, None, &buf_out, false)
            .ok()?;
        let ms = run_coopmat_timed(
            &mut dev,
            pipe_name,
            tile_m,
            set,
            [m, k, n],
            iters,
        )?;
        let tflops = (2.0 * (m as f64) * (k as f64) * (n as f64)) / ((ms * 1e-3) * 1e12);
        let total_bytes = (a_bytes + b_bytes + out_bytes) as f64;
        let gbps = total_bytes / ((ms * 1e-3) * 1e9);
        Some((ms, tflops, gbps))
    }
}

fn bench_vulkan_fast_coopmat_q6k(
    m: usize,
    k: usize,
    n: usize,
    iters: usize,
) -> Option<(f64, f64, f64)> {
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = (m, k, n, iters);
        None
    }
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        use hc4rs::vulkan_fast::{VulkanFastDevice, pipe_names};

        if !hc4rs::vulkan_fast::is_available() {
            return None;
        }
        let mut dev = VulkanFastDevice::new().ok()?;
        if !dev.has_coopmat_q6k_gemm() {
            return None;
        }
        let (pipe_name, tile_m) = if m >= 96 || !dev.has_coopmat_q6k_bm64() {
            (pipe_names::COOPMAT_GEMM_Q6K, 128usize)
        } else {
            (pipe_names::COOPMAT_GEMM_Q6K_64, 64usize)
        };
        let a_bytes = (m * k * 2) as u64;
        let b_bytes_raw = n * (k / 256) * 210;
        let b_bytes_alloc = (((b_bytes_raw + 3) & !3) + 4).max(16) as u64;
        let out_bytes = (m * n * 4) as u64;
        let buf_a = dev.alloc_device(a_bytes).ok()?;
        let buf_b = dev.alloc_device(b_bytes_alloc).ok()?;
        let buf_out = dev.alloc_device(out_bytes).ok()?;
        let _ = dev.upload_u32(&buf_a, &fill_nonzero_f16_u32((m * k) / 2, 3));
        if let Ok(q6k_bytes) = fill_nonzero_quant_bytes(QuantType::Q6_K, n, k) {
            let _ = dev.upload_buf_bytes(&buf_b, &q6k_bytes);
        }
        let set = dev
            .alloc_linear_descriptor_set(&buf_a, &buf_b, None, &buf_out, false)
            .ok()?;
        let ms = run_coopmat_timed(
            &mut dev,
            pipe_name,
            tile_m,
            set,
            [m, k, n],
            iters,
        )?;
        let tflops = (2.0 * (m as f64) * (k as f64) * (n as f64)) / ((ms * 1e-3) * 1e12);
        let total_bytes = (a_bytes + (b_bytes_raw as u64) + out_bytes) as f64;
        let gbps = total_bytes / ((ms * 1e-3) * 1e9);
        Some((ms, tflops, gbps))
    }
}

pub fn execute_bench(args: &BenchArgs) -> Result<(), String> {
    let report = run_bench(args)?;
    if args.json {
        println!("{}", report.to_json_string());
        return Ok(());
    }

    println!("=== HC4X Hardware Benchmark ===");
    println!(
        "GPU       : {} ({}, {})",
        report.adapter, report.device_type, report.backend
    );
    println!(
        "OS / Arch : {} | subgroups={} | shader_f16={}",
        report.os_arch, report.subgroups, report.shader_f16
    );
    println!(
        "FP32 GEMM ({0}x{0}x{0}) : {1:.2} ms | {2:.3} TFLOP/s",
        report.fp32_gemm_dim, report.fp32_gemm_ms, report.fp32_gemm_tflops
    );
    println!(
        "F16  GEMV (1x{0}x{0})     : {1:.2} ms | {2:.2} GB/s",
        report.gemv_dim, report.f16_gemv_ms, report.f16_gemv_gbps
    );
    println!(
        "Q8_0 GEMV (1x{0}x{0})     : {1:.2} ms | {2:.2} GB/s ({3:.2}x vs F16)",
        report.gemv_dim, report.q8_0_gemv_ms, report.q8_0_gemv_gbps, report.q8_0_speedup
    );
    println!(
        "Q4_K GEMV (1x{0}x{0})     : {1:.2} ms | {2:.2} GB/s ({3:.2}x vs F16)",
        report.gemv_dim, report.q4_k_gemv_ms, report.q4_k_gemv_gbps, report.q4_k_speedup
    );
    println!(
        "Q6_K GEMV (1x{0}x{0})     : {1:.2} ms | {2:.2} GB/s ({3:.2}x vs F16)",
        report.gemv_dim, report.q6_k_gemv_ms, report.q6_k_gemv_gbps, report.q6_k_speedup
    );
    for vf in &report.vulkan_fast_gemv {
        println!(
            "Vulkan-Fast {label:<4} (1x{dim}x{dim}): {ms:.3} ms | {gbps:.2} GB/s (dp4a={dp4a})",
            label = vf.label,
            dim = report.gemv_dim,
            ms = vf.ms,
            gbps = vf.gbps,
            dp4a = vf.dp4a,
        );
    }
    if let (Some(cd), Some(cms), Some(ctf)) =
        (report.coopmat_dim, report.coopmat_ms, report.coopmat_tflops)
    {
        println!("Vulkan-Fast CoopMat F16  ({0}x{0}x{0}): {1:.2} ms | {2:.2} TFLOP/s", cd, cms, ctf);
    }
    if let (Some(sh), Some(ms), Some(tf), Some(gbps)) = (
        report.coopmat_q4k_shape,
        report.coopmat_q4k_ms,
        report.coopmat_q4k_tflops,
        report.coopmat_q4k_gbps,
    ) {
        println!(
            "Vulkan-Fast CoopMat Q4_K ({}x{}x{}): {ms:.2} ms | {tf:.2} TFLOP/s | {gbps:.1} GB/s",
            sh[0], sh[1], sh[2]
        );
    }
    if let (Some(sh), Some(ms), Some(tf), Some(gbps)) = (
        report.coopmat_q6k_shape,
        report.coopmat_q6k_ms,
        report.coopmat_q6k_tflops,
        report.coopmat_q6k_gbps,
    ) {
        println!(
            "Vulkan-Fast CoopMat Q6_K ({}x{}x{}): {ms:.2} ms | {tf:.2} TFLOP/s | {gbps:.1} GB/s",
            sh[0], sh[1], sh[2]
        );
    }
    if report.collective_ranks > 0 {
        println!(
            "Collective ({} ranks)    : transport={} | link={:.2} GB/s ({:.0} us) | {} MiB AllReduce BusBW={:.2} GB/s",
            report.collective_ranks,
            report.collective_transport.as_deref().unwrap_or("NONE"),
            report.collective_link_gbps.unwrap_or(0.0),
            report.collective_latency_us.unwrap_or(0.0),
            report.allreduce_mib,
            report.allreduce_busbw_gbps.unwrap_or(0.0)
        );
    }
    if let Some(ref reg) = report.hetero_plan_regime {
        println!("Hetero CPU Plan Regime   : {reg}");
    }
    if let (Some(name), Some(p), Some(d), Some(v)) = (
        report.model_label.as_ref(),
        report.model_prefill_tok_s,
        report.model_decode_tok_s,
        report.model_vram_mib,
    ) {
        println!("LLM ({name}) : prefill={p:.2} tok/s | decode={d:.2} tok/s | vram={v} MiB");
    }

    println!("\nCopy-paste this row into HARDWARE.md (PRs welcome!):");
    println!("{}", report.to_markdown_row());
    Ok(())
}
