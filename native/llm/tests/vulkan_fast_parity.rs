//! End-to-end architecture parity tests for `VulkanFastRunner` vs `LlmRunner`:
//! - Llama 3 / Qwen2.5-style (Q4_K + Q6_K, GQA, QKV bias, interleaved RoPE)
//! - Qwen3-style (per-head QK-RMSNorm, NeoX RoPE, Q8_0 + Q4_K)
//! - Dense Gemma-style (embed_scale, 4-norm, GeGLU, sliding window, attn & logit softcap)
//! - Streaming UTF-8 generation + `--profile` GPU timestamps verification.

#![cfg(any(target_os = "windows", target_os = "linux"))]

use std::fs;
use std::path::Path;

use hc4rs::QuantType;
use hc4rs::io::gguf::{GgufValue, GgufWriter};
use hc4rs::kernels::quant::types::quantize_row_cpu;
use hc4rs::vulkan_fast::is_available;
use hc4x_llm::{GenerationConfig, LlmBackend, Model, SamplerConfig, UnifiedLlmRunner, VulkanFastRunner};

const VOCAB: usize = 64;
const HIDDEN: usize = 256;
const INTER: usize = 256;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;

fn make_quant_matrix(qtype: QuantType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::new();
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng >> 32) % 101) as f32 - 50.0;
        u * 0.004
    };
    for _ in 0..rows {
        let row: Vec<f32> = (0..cols).map(|_| next_f()).collect();
        out.extend_from_slice(&quantize_row_cpu(qtype, &row).unwrap());
    }
    out
}

fn make_f32_vec(n: usize, base: f32, step: f32) -> Vec<f32> {
    (0..n).map(|i| base + ((i % 17) as f32) * step).collect()
}

fn write_test_gguf(
    path: &Path,
    arch: &str,
    qtype_proj: QuantType,
    qtype_v: QuantType,
    with_qkv_bias: bool,
    with_qk_norm: bool,
    with_4norm_geglu: bool,
) {
    let mut vocab: Vec<GgufValue> = Vec::with_capacity(VOCAB);
    vocab.push(GgufValue::String("<unk>".into()));
    vocab.push(GgufValue::String("<s>".into()));
    vocab.push(GgufValue::String("</s>".into()));
    let words = ["hello", "world", "Paris", "is", "the", "capital", "of", "France"];
    for i in 3..VOCAB {
        let w = if i - 3 < words.len() {
            format!(" {}", words[i - 3])
        } else {
            format!("tok{i}")
        };
        vocab.push(GgufValue::String(w));
    }
    let scores = vec![GgufValue::F32(0.0); VOCAB];
    let token_types = vec![GgufValue::I32(1); VOCAB];

    let mut w = GgufWriter::new();
    w.set_metadata("general.architecture", GgufValue::String(arch.to_owned()));
    w.set_metadata(format!("{arch}.vocab_size"), GgufValue::U32(VOCAB as u32));
    w.set_metadata(format!("{arch}.context_length"), GgufValue::U32(128));
    w.set_metadata(format!("{arch}.embedding_length"), GgufValue::U32(HIDDEN as u32));
    w.set_metadata(format!("{arch}.feed_forward_length"), GgufValue::U32(INTER as u32));
    w.set_metadata(format!("{arch}.block_count"), GgufValue::U32(2));
    w.set_metadata(format!("{arch}.attention.head_count"), GgufValue::U32(HEADS as u32));
    w.set_metadata(format!("{arch}.attention.head_count_kv"), GgufValue::U32(KV_HEADS as u32));
    w.set_metadata(format!("{arch}.attention.key_length"), GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata(format!("{arch}.attention.value_length"), GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata(format!("{arch}.attention.layer_norm_rms_epsilon"), GgufValue::F32(1e-5));
    w.set_metadata(format!("{arch}.rope.freq_base"), GgufValue::F32(10_000.0));
    if with_4norm_geglu {
        w.set_metadata(format!("{arch}.attention.sliding_window"), GgufValue::U32(64));
        w.set_metadata(format!("{arch}.attn_logit_softcapping"), GgufValue::F32(50.0));
        w.set_metadata(format!("{arch}.final_logit_softcapping"), GgufValue::F32(30.0));
    }
    w.set_metadata("tokenizer.ggml.model", GgufValue::String("llama".into()));
    w.set_metadata("tokenizer.ggml.tokens", GgufValue::Array(vocab));
    w.set_metadata("tokenizer.ggml.scores", GgufValue::Array(scores));
    w.set_metadata("tokenizer.ggml.token_type", GgufValue::Array(token_types));
    w.set_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
    w.set_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(2));

    let emb = make_quant_matrix(qtype_proj, VOCAB, HIDDEN, 1);
    w.add_quantized("token_embd.weight", &[VOCAB, HIDDEN], qtype_proj, emb).unwrap();
    w.add_f32("output_norm.weight", &[HIDDEN], &make_f32_vec(HIDDEN, 0.9, 0.01)).unwrap();
    let lm = make_quant_matrix(qtype_v, VOCAB, HIDDEN, 2);
    w.add_quantized("output.weight", &[VOCAB, HIDDEN], qtype_v, lm).unwrap();

    let kv_dim = KV_HEADS * HEAD_DIM;
    for l in 0..2 {
        let s = (l as u64 + 1) * 100;
        w.add_f32(format!("blk.{l}.attn_norm.weight"), &[HIDDEN], &make_f32_vec(HIDDEN, 1.0, 0.005)).unwrap();
        w.add_quantized(format!("blk.{l}.attn_q.weight"), &[HIDDEN, HIDDEN], qtype_proj, make_quant_matrix(qtype_proj, HIDDEN, HIDDEN, s + 1)).unwrap();
        w.add_quantized(format!("blk.{l}.attn_k.weight"), &[kv_dim, HIDDEN], qtype_proj, make_quant_matrix(qtype_proj, kv_dim, HIDDEN, s + 2)).unwrap();
        w.add_quantized(format!("blk.{l}.attn_v.weight"), &[kv_dim, HIDDEN], qtype_v, make_quant_matrix(qtype_v, kv_dim, HIDDEN, s + 3)).unwrap();
        w.add_quantized(format!("blk.{l}.attn_output.weight"), &[HIDDEN, HIDDEN], qtype_proj, make_quant_matrix(qtype_proj, HIDDEN, HIDDEN, s + 4)).unwrap();

        if with_qkv_bias {
            w.add_f32(format!("blk.{l}.attn_q.bias"), &[HIDDEN], &make_f32_vec(HIDDEN, -0.05, 0.01)).unwrap();
            w.add_f32(format!("blk.{l}.attn_k.bias"), &[kv_dim], &make_f32_vec(kv_dim, 0.02, 0.01)).unwrap();
            w.add_f32(format!("blk.{l}.attn_v.bias"), &[kv_dim], &make_f32_vec(kv_dim, -0.01, 0.01)).unwrap();
        }
        if with_qk_norm {
            w.add_f32(format!("blk.{l}.attn_q_norm.weight"), &[HEAD_DIM], &make_f32_vec(HEAD_DIM, 0.95, 0.01)).unwrap();
            w.add_f32(format!("blk.{l}.attn_k_norm.weight"), &[HEAD_DIM], &make_f32_vec(HEAD_DIM, 1.05, 0.01)).unwrap();
        }
        if with_4norm_geglu {
            w.add_f32(format!("blk.{l}.post_attention_norm.weight"), &[HIDDEN], &make_f32_vec(HIDDEN, 0.9, 0.01)).unwrap();
            w.add_f32(format!("blk.{l}.post_ffw_norm.weight"), &[HIDDEN], &make_f32_vec(HIDDEN, 1.0, 0.005)).unwrap();
        }

        w.add_f32(format!("blk.{l}.ffn_norm.weight"), &[HIDDEN], &make_f32_vec(HIDDEN, 1.0, 0.005)).unwrap();
        w.add_quantized(format!("blk.{l}.ffn_gate.weight"), &[INTER, HIDDEN], qtype_proj, make_quant_matrix(qtype_proj, INTER, HIDDEN, s + 5)).unwrap();
        w.add_quantized(format!("blk.{l}.ffn_up.weight"), &[INTER, HIDDEN], qtype_proj, make_quant_matrix(qtype_proj, INTER, HIDDEN, s + 6)).unwrap();
        w.add_quantized(format!("blk.{l}.ffn_down.weight"), &[HIDDEN, INTER], qtype_v, make_quant_matrix(qtype_v, HIDDEN, INTER, s + 7)).unwrap();
    }

    w.write_to_file(path).unwrap();
}

fn write_f16_test_gguf(path: &Path, arch: &str, with_qk_norm: bool, with_4norm_geglu: bool) {
    let mut vocab: Vec<GgufValue> = Vec::with_capacity(VOCAB);
    vocab.push(GgufValue::String("<unk>".into()));
    vocab.push(GgufValue::String("<s>".into()));
    vocab.push(GgufValue::String("</s>".into()));
    for i in 3..VOCAB {
        vocab.push(GgufValue::String(format!(" tok{i}")));
    }
    let mut w = GgufWriter::new();
    w.set_metadata("general.architecture", GgufValue::String(arch.to_owned()));
    w.set_metadata(format!("{arch}.vocab_size"), GgufValue::U32(VOCAB as u32));
    w.set_metadata(format!("{arch}.context_length"), GgufValue::U32(128));
    w.set_metadata(format!("{arch}.embedding_length"), GgufValue::U32(HIDDEN as u32));
    w.set_metadata(format!("{arch}.feed_forward_length"), GgufValue::U32(INTER as u32));
    w.set_metadata(format!("{arch}.block_count"), GgufValue::U32(2));
    w.set_metadata(format!("{arch}.attention.head_count"), GgufValue::U32(HEADS as u32));
    w.set_metadata(format!("{arch}.attention.head_count_kv"), GgufValue::U32(KV_HEADS as u32));
    w.set_metadata(format!("{arch}.attention.key_length"), GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata(format!("{arch}.attention.value_length"), GgufValue::U32(HEAD_DIM as u32));
    w.set_metadata(format!("{arch}.attention.layer_norm_rms_epsilon"), GgufValue::F32(1e-5));
    w.set_metadata(format!("{arch}.rope.freq_base"), GgufValue::F32(10_000.0));
    if with_4norm_geglu {
        w.set_metadata(format!("{arch}.attention.sliding_window"), GgufValue::U32(64));
        w.set_metadata(format!("{arch}.attn_logit_softcapping"), GgufValue::F32(50.0));
        w.set_metadata(format!("{arch}.final_logit_softcapping"), GgufValue::F32(30.0));
    }
    w.set_metadata("tokenizer.ggml.model", GgufValue::String("llama".into()));
    w.set_metadata("tokenizer.ggml.tokens", GgufValue::Array(vocab));
    w.set_metadata("tokenizer.ggml.scores", GgufValue::Array(vec![GgufValue::F32(0.0); VOCAB]));
    w.set_metadata("tokenizer.ggml.token_type", GgufValue::Array(vec![GgufValue::I32(1); VOCAB]));
    w.set_metadata("tokenizer.ggml.bos_token_id", GgufValue::U32(1));
    w.set_metadata("tokenizer.ggml.eos_token_id", GgufValue::U32(2));

    let make_mat = |r: usize, c: usize, seed: u64| -> Vec<f32> {
        let mut rng = seed ^ 0x517cc1b727220a95;
        (0..r * c)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((rng >> 32) % 81) as f32 - 40.0) * 0.004
            })
            .collect()
    };

    w.add_f32("token_embd.weight", &[VOCAB, HIDDEN], &make_mat(VOCAB, HIDDEN, 11)).unwrap();
    w.add_f32("output_norm.weight", &[HIDDEN], &make_f32_vec(HIDDEN, 0.9, 0.01)).unwrap();
    w.add_f32("output.weight", &[VOCAB, HIDDEN], &make_mat(VOCAB, HIDDEN, 12)).unwrap();

    let kv_dim = KV_HEADS * HEAD_DIM;
    for l in 0..2 {
        let s = (l as u64 + 1) * 300;
        w.add_f32(format!("blk.{l}.attn_norm.weight"), &[HIDDEN], &make_f32_vec(HIDDEN, 1.0, 0.005)).unwrap();
        w.add_f32(format!("blk.{l}.attn_q.weight"), &[HIDDEN, HIDDEN], &make_mat(HIDDEN, HIDDEN, s + 1)).unwrap();
        w.add_f32(format!("blk.{l}.attn_k.weight"), &[kv_dim, HIDDEN], &make_mat(kv_dim, HIDDEN, s + 2)).unwrap();
        w.add_f32(format!("blk.{l}.attn_v.weight"), &[kv_dim, HIDDEN], &make_mat(kv_dim, HIDDEN, s + 3)).unwrap();
        w.add_f32(format!("blk.{l}.attn_output.weight"), &[HIDDEN, HIDDEN], &make_mat(HIDDEN, HIDDEN, s + 4)).unwrap();
        if with_qk_norm {
            w.add_f32(format!("blk.{l}.attn_q_norm.weight"), &[HEAD_DIM], &make_f32_vec(HEAD_DIM, 0.95, 0.01)).unwrap();
            w.add_f32(format!("blk.{l}.attn_k_norm.weight"), &[HEAD_DIM], &make_f32_vec(HEAD_DIM, 1.05, 0.01)).unwrap();
        }
        if with_4norm_geglu {
            w.add_f32(format!("blk.{l}.post_attention_norm.weight"), &[HIDDEN], &make_f32_vec(HIDDEN, 0.9, 0.01)).unwrap();
            w.add_f32(format!("blk.{l}.post_ffw_norm.weight"), &[HIDDEN], &make_f32_vec(HIDDEN, 1.0, 0.005)).unwrap();
        }
        w.add_f32(format!("blk.{l}.ffn_norm.weight"), &[HIDDEN], &make_f32_vec(HIDDEN, 1.0, 0.005)).unwrap();
        w.add_f32(format!("blk.{l}.ffn_gate.weight"), &[INTER, HIDDEN], &make_mat(INTER, HIDDEN, s + 5)).unwrap();
        w.add_f32(format!("blk.{l}.ffn_up.weight"), &[INTER, HIDDEN], &make_mat(INTER, HIDDEN, s + 6)).unwrap();
        w.add_f32(format!("blk.{l}.ffn_down.weight"), &[HIDDEN, INTER], &make_mat(HIDDEN, INTER, s + 7)).unwrap();
    }
    w.write_to_file(path).unwrap();
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xd = f64::from(x);
        let yd = f64::from(y);
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn assert_arch_parity(
    tag: &str,
    arch: &str,
    qtype_proj: QuantType,
    qtype_v: QuantType,
    with_qkv_bias: bool,
    with_qk_norm: bool,
    with_4norm_geglu: bool,
) {
    if !is_available() {
        return;
    }
    let mut path = std::env::temp_dir();
    path.push(format!("hc4x_vfast_parity_{tag}.gguf"));
    write_test_gguf(
        &path,
        arch,
        qtype_proj,
        qtype_v,
        with_qkv_bias,
        with_qk_norm,
        with_4norm_geglu,
    );

    // 1. Reference via wgpu LlmRunner
    let model = Model::load(&path).unwrap();
    let (mut ref_runner, _, _) = model.into_runner(128).unwrap();
    let prompt = [1u32, 3, 4, 5, 6];
    let ref_logits_p = ref_runner.forward_prefill_last(&prompt, 0).unwrap().to_f32_vec().unwrap();
    let ref_logits_d = ref_runner.forward_token(7, prompt.len()).unwrap().to_f32_vec().unwrap();

    // 2. VulkanFastRunner parity (prefill + decode + logits + greedy + profile timestamps)
    let (mut vf_runner, tokenizer, _) =
        VulkanFastRunner::load_with_dtype(&path, hc4rs::DType::F16, 128, hc4rs::DType::F16).unwrap();

    let (_, opt_lp, prof_p) = vf_runner.prefill_last(&prompt, 0, false, true).unwrap();
    let vf_logits_p = opt_lp.unwrap();
    let max_diff_p = ref_logits_p
        .iter()
        .zip(&vf_logits_p)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_p < 0.05,
        "{tag} prefill max_diff={max_diff_p}"
    );

    let (_, opt_ld, prof_d) = vf_runner.decode_step(7, prompt.len(), false, true).unwrap();
    let vf_logits_d = opt_ld.unwrap();
    let max_diff_d = ref_logits_d
        .iter()
        .zip(&vf_logits_d)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let cos_d = cosine_sim(&ref_logits_d, &vf_logits_d);
    assert!(
        cos_d > 0.99 && max_diff_d < 0.25,
        "{tag} decode max_diff={max_diff_d}, cos={cos_d:.5}"
    );
    eprintln!(
        "{tag}: prefill_diff={max_diff_p:.4}, decode_diff={max_diff_d:.4} (cos={cos_d:.5}), {}",
        prof_p.format_summary(prompt.len())
    );
    let _ = prof_d;

    // 3. Verify pre-recorded reusable Decode graph produces bit-identical tokens to dynamic
    //    recording across 4 autoregressive steps AND after `reset_kv_cache()`.
    let run_greedy_seq = |runner: &mut VulkanFastRunner, first: u32, prof: bool| -> Vec<u32> {
        let mut out = Vec::with_capacity(4);
        let mut tok = first;
        for step in 0..4usize {
            let (next, _, _) = runner.decode_step(tok, prompt.len() + step, true, prof).unwrap();
            tok = next.unwrap();
            out.push(tok);
        }
        out
    };
    vf_runner.reset_kv_cache();
    let (opt_greedy_tok, _, _) = vf_runner.prefill_last(&prompt, 0, true, false).unwrap();
    let expected_argmax = vf_logits_p
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let first_tok = opt_greedy_tok.unwrap();
    assert_eq!(first_tok, expected_argmax);

    vf_runner.set_disable_decode_graph(false);
    let seq_graph_on = run_greedy_seq(&mut vf_runner, first_tok, true);

    vf_runner.reset_kv_cache();
    vf_runner.prefill_last(&prompt, 0, true, false).unwrap();
    vf_runner.set_disable_decode_graph(true);
    let seq_graph_off = run_greedy_seq(&mut vf_runner, first_tok, false);

    vf_runner.reset_kv_cache();
    vf_runner.prefill_last(&prompt, 0, true, false).unwrap();
    vf_runner.set_disable_decode_graph(false);
    let seq_graph_replay = run_greedy_seq(&mut vf_runner, first_tok, false);

    assert_eq!(
        seq_graph_on, seq_graph_off,
        "{tag}: reusable Decode graph diverged from dynamic recording"
    );
    assert_eq!(
        seq_graph_replay, seq_graph_off,
        "{tag}: reusable Decode graph diverged after reset_kv_cache()"
    );

    // 4. End-to-end streaming via UnifiedLlmRunner (LlmBackend::VulkanFast)

    let (mut unified, _, _, _, bname) = UnifiedLlmRunner::load_with_dtype(
        &path,
        hc4rs::DType::F16,
        128,
        hc4rs::DType::F16,
        LlmBackend::VulkanFast,
        None,
    )
    .unwrap();
    assert!(bname.contains("ash"));
    let cfg = GenerationConfig {
        max_new_tokens: 6,
        sampler: SamplerConfig::greedy(),
        profile: true,
        ..GenerationConfig::default()
    };
    let (_, stats) = unified
        .generate_stream(&tokenizer, &prompt, &cfg, &[], |_| true)
        .unwrap();
    assert_eq!(stats.generated_tokens, 6);
    assert!(stats.profile_summary.is_some());

    let _ = fs::remove_file(&path);
}

#[test]
fn vulkan_fast_llama_qwen2_qwen3_gemma_parity() {
    assert_arch_parity(
        "llama_q4k_q6k",
        "llama",
        QuantType::Q4_K,
        QuantType::Q6_K,
        false,
        false,
        false,
    );
    assert_arch_parity(
        "qwen2_bias_q4k_q6k",
        "qwen2",
        QuantType::Q4_K,
        QuantType::Q6_K,
        true,
        false,
        false,
    );
    assert_arch_parity(
        "qwen3_qknorm_q8_q4k",
        "qwen3",
        QuantType::Q8_0,
        QuantType::Q4_K,
        true,
        true,
        false,
    );
    assert_arch_parity(
        "gemma3_4norm_geglu_softcap",
        "gemma3",
        QuantType::Q4_K,
        QuantType::Q6_K,
        false,
        true,
        true,
    );

    if is_available() {
        let mut path = std::env::temp_dir();
        path.push("hc4x_vfast_f32_exact.gguf");
        write_f16_test_gguf(&path, "gemma3", true, true);
        let model = Model::load(&path).unwrap();
        let (mut ref_r, _, _) = model.into_runner(128).unwrap();
        let prompt = [1u32, 3, 4, 5, 6];
        let rp = ref_r.forward_prefill_last(&prompt, 0).unwrap().to_f32_vec().unwrap();
        let rd = ref_r.forward_token(7, prompt.len()).unwrap().to_f32_vec().unwrap();

        let (mut vf_r, _, _) =
            VulkanFastRunner::load_with_dtype(&path, hc4rs::DType::F32, 128, hc4rs::DType::F16).unwrap();
        let vp = vf_r.prefill_last(&prompt, 0, false, false).unwrap().1.unwrap();
        let vd = vf_r.decode_step(7, prompt.len(), false, false).unwrap().1.unwrap();
        let dp = rp.iter().zip(&vp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dd = rd.iter().zip(&vd).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("gemma3 F32 exact parity: prefill_diff={dp:.6}, decode_diff={dd:.6}");
        assert!(dp < 2e-3 && dd < 2e-3, "exact F32 diff too high: dp={dp}, dd={dd}");
        let _ = fs::remove_file(&path);
    }
}

#[test]
fn vulkan_fast_bf16_kv_prefill_decode_parity() {
    if !is_available() {
        return;
    }

    let mut path = std::env::temp_dir();
    path.push("hc4x_vfast_bf16_kv.gguf");
    write_f16_test_gguf(&path, "gemma3", true, true);
    let prompt = [1u32, 3, 4, 5, 6];

    let (mut f32_runner, _, _) =
        VulkanFastRunner::load_with_dtype(&path, hc4rs::DType::F32, 128, hc4rs::DType::F32).unwrap();
    let (mut bf16_runner, _, _) =
        VulkanFastRunner::load_with_dtype(&path, hc4rs::DType::F32, 128, hc4rs::DType::BF16).unwrap();
    assert_eq!(bf16_runner.kv_dtype(), hc4rs::DType::BF16);

    let f32_prefill = f32_runner.prefill_last(&prompt, 0, false, false).unwrap().1.unwrap();
    let bf16_prefill = bf16_runner.prefill_last(&prompt, 0, false, false).unwrap().1.unwrap();
    let f32_decode = f32_runner.decode_step(7, prompt.len(), false, false).unwrap().1.unwrap();
    let bf16_decode = bf16_runner.decode_step(7, prompt.len(), false, false).unwrap().1.unwrap();

    for (stage, reference, got) in [
        ("prefill", &f32_prefill, &bf16_prefill),
        ("decode", &f32_decode, &bf16_decode),
    ] {
        let max_diff = reference
            .iter()
            .zip(got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cosine_sim(reference, got) > 0.999 && max_diff < 0.05,
            "BF16 KV {stage} diverged: max_diff={max_diff}"
        );
    }

    // Greedy decode replays the pre-recorded decode graph (`*_dyn` BF16 pipelines); it must
    // match dynamic per-step recording token-for-token across several positions.
    let greedy_seq = |runner: &mut VulkanFastRunner, disable_graph: bool| -> Vec<u32> {
        runner.reset_kv_cache();
        runner.set_disable_decode_graph(disable_graph);
        let mut tok = runner.prefill_last(&prompt, 0, true, false).unwrap().0.unwrap();
        let mut out = vec![tok];
        for step in 0..4usize {
            tok = runner.decode_step(tok, prompt.len() + step, true, false).unwrap().0.unwrap();
            out.push(tok);
        }
        out
    };
    let graph_on = greedy_seq(&mut bf16_runner, false);
    let graph_off = greedy_seq(&mut bf16_runner, true);
    assert_eq!(graph_on, graph_off, "BF16 KV decode graph diverged from dynamic recording");

    let _ = fs::remove_file(&path);
}
