# Multi-GPU Collectives & Heterogeneous Scheduling

`hc4x` supports single-host multi-GPU collectives (`VulkanP2pBackend` on Linux/Windows via `ash 0.38`; `WgpuStagedBackend` fallback + macOS) paired with an exact zero-parameter heterogeneous planner.

---

## 1. Transport Tiers & Auto-Probing

When `Collective::open(ranks)` (`Collective.open(ranks)` in Java, `hc4py.Collective(ranks)` in Python) opens `N` ranks, it discovers physical adapters, opens queues (`dedicated-dma > dual-queue > shared-queue` in Vulkan), and probes every directed `(src, dst)` link:

1. **Tier 1 (`PEER_TO_PEER = 1`):**
   - Linux: `VK_KHR_external_memory_fd` (`OPAQUE_FD` when same vendor & `driver_uuid`, else `VK_EXT_external_memory_dma_buf`).
   - Windows: `VK_KHR_external_memory_win32` (`OPAQUE_WIN32`).
2. **Tier 1.5 (`HOST_SHARED_DMA = 2`):**
   - `VK_EXT_external_memory_host` importing pinned shared RAM (`VirtualAlloc` on Windows; `2 MiB` `posix_memalign` + `MADV_HUGEPAGE` + `mlock` on Linux) into both `VkDevice`s.
3. **Tier 2 (`HOST_STAGED = 0`):**
   - Persistent double-buffered `HOST_VISIBLE | HOST_COHERENT` mapped pointers (`VulkanP2pBackend`), or synchronous `wgpu` staging copies (`WgpuStagedBackend`).

**Live Integrity Gate:** Before trusting Tier 1 or Tier 1.5, the prober pre-clears destination buffers to `-1.0` and verifies 64 head + 64 tail `f32` sentinels. Silent corruption (such as Kaggle's virtualized 2× T4 `OPAQUE_FD` returning corrupt data) causes automatic rejection down to verified `HOST_SHARED_DMA`.

**Single-GPU Loopback:** If fewer than `ranks` physical GPUs exist, `VulkanP2pBackend` wraps `phds[i % num_physical]` and marks `link.loopback = true` so multi-rank pipelines and ring schedules still exercise locally.

---

## 2. Java High-Level Sessions & Split-KV vs `hc4x-llm`

- **Java (`hc4j.collective`):**
  - `DistributedExecutor.matmul`, `DistributedExecutor.transformerMlp`, `DistributedExecutor.splitKvAttention`.
  - Stateful persistent sessions: `DistributedMlpSession` (GeGLU & SwiGLU MLP sharding across GPUs + CPU via `hc4j_cpu_mlp_slice_f32`) and `SplitKvSession`.
- **Rust (`hc4x-llm`, `native/llm/src/distributed.rs`):**
  - `hc4x run --distributed` (and `hc4x serve --distributed`) invokes `Optimizer::plan_roles` to construct a `DistributedRuntime`:
    - **`PersistentSplitKv`:** Pre-allocates per-worker KV shards across GPU ranks + Host CPU RAM with incremental single-token append and concurrent single-pass online-softmax `split_kv_attn_strided`.
    - **`DistributedTpMlp`:** Shards MLP weights (`F32`, `F16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) aligned to GGML super-block boundaries across active GPU ranks with concurrent per-rank `linear_transposed_b` + `gated_act_mul` + `allreduce_sum_subset` (prefill runs single-GPU, decode runs distributed).

---

## 3. Collective & Optimizer Environment Variables

Primary `HC4X_*` environment variables (with backward-compatible `HC4J_*` fallbacks):

| Environment Variable | Values / Default | Purpose |
| :--- | :--- | :--- |
| `HC4X_COLLECTIVE_BACKEND` / `HC4J_COLLECTIVE_BACKEND` | `auto` \| `vulkan` \| `wgpu` | Select Vulkan P2P (with fallback) vs strict Vulkan vs `WgpuStagedBackend` |
| `HC4X_COLLECTIVE_FORCE_TIER` / `HC4J_COLLECTIVE_FORCE_TIER` | `auto` \| `p2p` \| `host_dma` \| `staged` | Force a specific transport tier (bypasses cache & `wgpu` fallback) |
| `HC4X_COLLECTIVE_INCLUDE_CPU` / `HC4J_COLLECTIVE_INCLUDE_CPU` | `1` \| `true` | Retain CPU Vulkan ICDs (e.g. Lavapipe) in adapter enumeration |
| `HC4X_COLLECTIVE_ALGO` / `HC4J_COLLECTIVE_ALGO` | `auto` \| `ring` \| `hierarchical` | Select flat ring vs island-hierarchical AllReduce |
| `HC4X_COLLECTIVE_REPROBE` / `HC4J_COLLECTIVE_REPROBE` | `1` \| `true` | Force fresh topology/transport probing |
| `HC4X_GPU_INDEX` / `HC4J_GPU_INDEX` | `0`, `1`, ... | Pin a specific Vulkan physical device index for `vulkan_fast` |
| `HC4J_COLLECTIVE_SLICES` | `1..=32` (auto `1`/`2`/`4`) | Sub-slice pipelining count for dual-queue ring overlap |
| `HC4J_COLLECTIVE_SPIN_US` | `200` | Adaptive fence spin duration (`us`) before `vkWaitForFences` |
| `HC4J_COLLECTIVE_DIRECT_REDUCE` | `1` \| `true` | Allow direct shader reads from Tier 1.5 imported host memory |
| `HC4J_CACHE_DIR` / `HC4J_COLLECTIVE_CACHE=0` | — | Topology cache path (`HC4J_TOPO_V5`) & cache disable toggle |
