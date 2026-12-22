<p align="center">
  <strong>English</strong> · <a href="ARCHITECTURE.ru.md">Русский</a>
</p>

# OffRAM Architecture

This document describes the architecture of open-source **OffRAM Community**: `4 KiB` direct NVMe KV-cache paging, `2-layer lookahead` prefetching, the unified CLI/HTTP runtime, and the source file map in `src/`.

For commercial **OffRAM Pro** capabilities and benchmarks, visit **[https://offram.io](https://offram.io)**.

---

## 1. Core Pipeline: 2-Layer Lookahead NVMe KV Paging

```mermaid
flowchart TD
    A["1. Long input context"] --> B["2. Quantize into 4096 B pages + [k_min, k_max] bounds"]
    B -->|"Cold pages"| C["NVMe SSD: direct write to .offram"]
    B -->|"Compact index"| D["RAM: flat k_minmax array + Hot Sink / Hot LRU"]
    D --> E["3. Layer L compute -> Predictor estimates Q_hat for layer L+2"]
    E --> F["4. Dual async DMA rings fetch Top-K pages for L+2"]
    C ==> F
    F --> G["5. Layer L+2 reads ready pages from RAM slot"]
    G -->|"New tokens exceed Hot LRU cap"| H["Pack & evict oldest 4 KiB page to SSD (O(1) RAM)"]
```

### Phase 1: `4 KiB` Page Packing & `Min-Max` Index
During prefill:
1. Key and value vectors are grouped into batches of `T = floor(2048 / kv_dim)` tokens, where `kv_dim = n_kv_heads * head_dim` may be any value in `[1, 2048]` (unused page slack is zero-filled). For DeepSeek MLA models a separate layout stores the compressed latent `[c_kv | k_pe]` per token instead of full K/V heads.
2. Each batch is symmetrically quantized to `INT8` (`[-127, +127]`) per KV head and packed into exactly **`4096` bytes** (`KvPage4K` in [src/kv_page.hpp](../src/kv_page.hpp)) — matching one physical NVMe block (zero read amplification).
3. Per-coordinate `[k_min, k_max]` bounding boxes are stored contiguously in `LayerPageIndex::k_minmax` in RAM so the CPU hardware prefetcher reads a single linear stream.
4. Full `4 KiB` pages are flushed once via direct I/O into `.offram` on SSD (legacy `.bvkv` archives remain readable). RAM keeps:
   - the first `4` pages (`Attention Sinks`);
   - the recent tail (`Hot Local LRU`);
   - the compact `k_minmax` index and per-head `scale_k` / `scale_v` scalars.

### Phase 2: 2-Layer Lookahead Prediction
Residual connections make hidden states evolve smoothly across adjacent layers (`h_{L+2} = h_L + delta_L + delta_{L+1}`). Using layer `L`'s query vector directly fails because `W_q^(L)` and `W_q^(L+2)` rotate the representation differently.

Instead, at layer `L` OffRAM projects `h_L` through **layer `L + 2`'s** RMSNorm and query weights, applies RoPE, and scores each cold page's `[k_min, k_max]` box with SIMD (`AVX2` / `ARM NEON`) upper-bound dot products (`score_minmax_box_precomp_simd` in [src/kv_page.hpp](../src/kv_page.hpp)). An L1 Top-K filter selects the highest-scoring pages across all attention heads and sorts their IDs by ascending LBA for efficient SSD reads.

### Phase 3: Dual Async Rings & 3-Slot Prefetch Buffer
- **2 independent I/O rings:** `Ring 0` for even layers, `Ring 1` for odd layers.
- **3 page-aligned RAM slots:** while compute runs on layer `L` using `Slot (L mod 3)`, direct DMA fills `Slot ((L + 1) mod 3)` and `Slot ((L + 2) mod 3)` in parallel.

### Phase 4: Sparse Attention Assembly
When layer `L` reaches attention, `rings[L % 2]->wait_batch()` collects the prefetched pages and GQA attention computes Softmax over:
1. `Hot Attention Sinks` (in RAM);
2. `Top-K` prefetched cold pages from `Slot (L mod 3)`;
3. `Hot Local LRU` (recent tokens in RAM).

### Phase 4b: Sliding-Window Cold Spill
Each cold page records its first token position (`LayerPageIndex::page_start_pos`). On sliding-window layers (Mistral, Gemma 2 even layers, Gemma 3 local layers) pages that end before `cur_pos - window` are skipped before prediction, so they cost zero SSD reads. After ring wraparound the remaining in-window pages are ranked by recency (`partial_sort`), and the per-token window mask is applied exactly on both CPU and Metal.

### Phase 5: `O(1)` Bounded RAM & SSD Quota
As generation progresses, whenever `Hot Local LRU` exceeds `hot_token_cap + T`, the oldest `T` tokens are packed into a `4 KiB` page and written once to `.offram`. Once `max_ssd_gb` (preserving `min_free_gb = 5 GiB`) is reached, disk slots are reused in place. Per-session write volume defaults to `max_session_tbw_gb = 16` (`SessionWriteLimitError` on exceed; `0` = explicit unlimited).

---

## 2. Runtime Layers & Compute Backends

1. **Model Catalog & Safe Downloader ([src/offram_models.hpp](../src/offram_models.hpp)):** built-in aliases, `hf://` and `https://` parsing, `curl` invoked directly without a shell (`--proto =https`), GGUF magic validation, and local discovery in `./models` and `~/.offram/models` (`OFFRAM_MODELS_DIR`).
2. **Paged Session & Server Engine ([src/offram_engine.hpp](../src/offram_engine.hpp)):**
   - `PagedKvSession`: `4 KiB` NVMe KV paging, 2-layer lookahead, SWA cold spill, batched prefill (`B=512`), asynchronous per-layer CPU/Metal pipeline, optional Apple Silicon `MetalLlmBackend`.
   - `ChatSession` & `ServeEngine`: single-slot (`concurrency=1`) interactive and HTTP serving engine with prefix reuse within the active conversation.
3. **Zero-Dependency HTTP Server ([src/offram_http.hpp](../src/offram_http.hpp) / [src/offram_http.cpp](../src/offram_http.cpp)):** POSIX sockets / WinSock2, loopback default (`127.0.0.1:11435`), opt-in `--cors-origin`, constant-time API key auth (`--api-key-file` / `OFFRAM_API_KEY_FILE` / `OFFRAM_API_KEY` / `--api-key`), Slowloris protection, OpenAI + Anthropic + Ollama + `llama-server` routes.
4. **Cross-Platform Direct I/O ([src/io_backend.hpp](../src/io_backend.hpp)):**
   - Linux: raw `<linux/io_uring.h>` + `O_DIRECT` with automatic fallback to `LinuxPosixPreadPoolEngine` (`OFFRAM_DISABLE_IO_URING=1` or unsupported kernels).
   - Windows: dynamic `IoRing` (`KernelBase.dll`) with Overlapped IOCP + `FILE_FLAG_NO_BUFFERING` fallback.
   - macOS: `F_NOCACHE` + `pread` for external `/Volumes/...` volumes, `mem://` RAM pool by default to protect the internal SSD.

5. **Model Execution ([src/gguf_model.cpp](../src/gguf_model.cpp)):**
   - Dense blocks: GQA/MQA/MHA with decoupled `head_dim`, QKV bias, per-head Q/K RMSNorm, GEGLU or SwiGLU, post-attention / post-FFN norms, attention and final logit soft-capping, `sqrt(d_model)` embedding scale.
   - RoPE: NeoX half-split and adjacent-pair layouts, linear and YaRN scaling (`beta_fast`, `beta_slow`, `ext_factor`, `log_multiplier`), `rope_freqs.weight`.
   - MoE (per layer): softmax or sigmoid router with optional bias, top-K, `expert_weights_norm` / `expert_weights_scale`, shared experts with scalar sigmoid gate; experts from stacked 3D tensors or split per-expert tensors.
   - DeepSeek MLA: low-rank `q_a`/`q_b` (or plain `wq`), `kv_a_mqa`, split `attn_k_b`/`attn_v_b` or fused `attn_kv_b`, decoupled RoPE on the `qk_rope` tail, matrix-absorbed latent attention, YaRN `mscale²` applied to logit scale.
6. **Metal Backend ([src/metal_llm.mm](../src/metal_llm.mm)):** all pipeline states and zero-copy weight pages are warmed in `init()`; tiled GEMM prefill (software-pipelined dequant, 8x8 block-packed `half` shared memory, fused SwiGLU), shift-free GEMV for decode, GQA attention with split-KV decode and Q-tiled `hd128` prefill, GPU top-K router with grouped MoE GEMM (`B >= 2`) and indexed GEMV (`B = 1`), MLA kernels with a single-pass online softmax. Weights are zero-copy when GGUF offsets are 4-byte aligned, otherwise copied into 256-byte aligned buffers.

### Weight Quantizations

`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `MXFP4` on CPU (NEON / AVX2 / scalar) and Metal. Codebooks (`iq2xxs/iq2xs/iq3xxs/iq3s_grid`, `ksigns_iq2xs`, `kvalues_mxfp4`) are bit-identical to `ggml`.

---

## 3. Source Code Map (`src/`)

| File | Responsibility |
| :--- | :--- |
| `src/offram_cli.cpp` | CLI entry point (`pull`, `list`/`ls`, `show`, `ps`, `rm`, `run`, `serve`, `storage`, `config`, `doctor`) and interactive REPL. |
| `src/offram_config.hpp` | Persistent `~/.offram/config.json` (`OFFRAM_CONFIG_PATH`), disk discovery, quota calculation, orphan `.offram` cleanup. |
| `src/offram_edition.hpp` | Edition, brand, and version constants (`0.3.0`, `Community`, `concurrency=1`, SPDX header). |
| `src/offram_models.hpp` | Model alias catalog, `hf://`/`https://` resolution, safe `curl` download, GGUF discovery. |
| `src/offram_engine.hpp` | `PagedKvSession`, `ChatSession`, and single-slot `ServeEngine`. |
| `src/offram_http.hpp` / `.cpp` | Cross-platform HTTP/1.1 + SSE/NDJSON server and OpenAI/Anthropic/Ollama handlers. |
| `src/offram_json.hpp` | Zero-dependency RFC 8259 JSON parser (depth/node limits, UTF-16 surrogates) and escaper. |
| `src/kv_page.hpp` | `KvPage4K`, dynamic `KvPageLayout`, `LayerPageIndex`, SIMD `Min-Max` & `Page-Outer` Top-K predictor. |
| `src/gguf_model.hpp` / `.cpp` | Safe `mmap` GGUF loader, BPE tokenizer + streaming UTF-8 decoder, chat templates, RoPE, SIMD matrix kernels. |
| `src/gguf_quants_extra.hpp` | Extended quantization kernels (`Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`, I-quants, `BF16`, `MXFP4`) with NEON / AVX2 / scalar paths. |
| `src/offram_parallel.hpp` | Cross-platform parallel loop helper (`OpenMP`, `dispatch_apply_f`, or `std::thread`). |
| `src/metal_llm.hpp` / `.mm` | Apple Silicon `Metal` GPU inference backend (GEMM/GEMV, GQA, MoE, MLA kernels). Compiled out with `OFFRAM_NO_METAL=1`. |
| `src/gpu_backend.hpp` / `src/gpu_metal.mm` / `src/compute_xplat.cpp` | Hardware probe helper used by `offram doctor`. |
| `src/io_backend.hpp` / `src/io_common.cpp` | `KvIoEngine` interface, `DirectPageWriter`, `ReadOnlyFileMapping`, `mem://` engine, SSD wear guards. |
| `src/io_linux_uring.cpp` | Linux `io_uring + O_DIRECT` engine and POSIX `pread` fallback. |
| `src/io_windows.cpp` | Windows `IoRing` and Overlapped IOCP `FILE_FLAG_NO_BUFFERING` engine. |
| `src/io_macos.cpp` | macOS `F_NOCACHE` + `pread` engine. |
| `src/main.cpp` | `offram-probe`: hardware, SIMD and direct I/O probe. |
| `src/bench_predictor.cpp` | `offram-predict`: page predictor recall, attention mass and NIAH checks. |
| `src/bench_pipeline.cpp` | `offram-bench`: end-to-end paging pipeline benchmark on a real `.offram` pool. |
| `src/unit_tests.cpp` | Unit, parity and integration test suite (`offram-test`, `make check` / `ctest`). |
| `scripts/verify_oracle_macos.py` | Token-for-token oracle against `llama.cpp` (`llama-completion`) for synthetic and real GGUF models, CPU and Metal. |

---

Related docs: [README.md](../README.md) · [QUICKSTART.md](../QUICKSTART.md) · [SECURITY.md](../SECURITY.md)
