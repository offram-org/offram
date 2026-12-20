<p align="center">
  <strong>English</strong> · <a href="ARCHITECTURE.ru.md">Русский</a>
</p>

# OffRAM Architecture

This document describes the architecture of open-source **OffRAM Community**: `4 KiB` direct NVMe KV-cache paging, `2-layer lookahead` prefetching, the unified CLI/HTTP runtime, and the source file map in `src/`.

For commercial **OffRAM Pro** capabilities and benchmarks, visit **[https://offram.org](https://offram.org)**.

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
1. Key and value vectors are grouped into batches of `T = 2048 / (n_kv_heads * head_dim)` tokens.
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

### Phase 5: `O(1)` Bounded RAM & SSD Quota
As generation progresses, whenever `Hot Local LRU` exceeds `hot_token_cap + T`, the oldest `T` tokens are packed into a `4 KiB` page and written once to `.offram`. Once `max_ssd_gb` (preserving `min_free_gb = 5 GiB`) is reached, disk slots are reused in place. Per-session write volume defaults to `max_session_tbw_gb = 16` (`SessionWriteLimitError` on exceed; `0` = explicit unlimited).

---

## 2. Runtime Layers & Compute Backends

1. **Model Catalog & Safe Downloader ([src/offram_models.hpp](../src/offram_models.hpp)):** built-in aliases, `hf://` and `https://` parsing, `curl` invoked directly without a shell (`--proto =https`), GGUF magic validation, and local discovery in `./models` and `~/.offram/models` (`OFFRAM_MODELS_DIR`).
2. **Paged Session & Server Engine ([src/offram_engine.hpp](../src/offram_engine.hpp)):**
   - `PagedKvSession`: `4 KiB` NVMe KV paging, 2-layer lookahead, batched prefill (`B=64`), optional Apple Silicon `MetalLlmBackend`.
   - `ChatSession` & `ServeEngine`: single-slot (`concurrency=1`) interactive and HTTP serving engine with prefix reuse within the active conversation.
3. **Zero-Dependency HTTP Server ([src/offram_http.hpp](../src/offram_http.hpp) / [src/offram_http.cpp](../src/offram_http.cpp)):** POSIX sockets / WinSock2, loopback default (`127.0.0.1:11435`), opt-in `--cors-origin`, constant-time API key auth (`--api-key-file` / `OFFRAM_API_KEY_FILE` / `OFFRAM_API_KEY` / `--api-key`), Slowloris protection, OpenAI + Anthropic + Ollama + `llama-server` routes.
4. **Cross-Platform Direct I/O ([src/io_backend.hpp](../src/io_backend.hpp)):**
   - Linux: raw `<linux/io_uring.h>` + `O_DIRECT` with automatic fallback to `LinuxPosixPreadPoolEngine` (`OFFRAM_DISABLE_IO_URING=1` or unsupported kernels).
   - Windows: dynamic `IoRing` (`KernelBase.dll`) with Overlapped IOCP + `FILE_FLAG_NO_BUFFERING` fallback.
   - macOS: `F_NOCACHE` + `pread` for external `/Volumes/...` volumes, `mem://` RAM pool by default to protect the internal SSD.

---

## 3. Source Code Map (`src/`)

| File | Responsibility |
| :--- | :--- |
| `src/offram_cli.cpp` | CLI entry point (`pull`, `list`/`ls`, `show`, `ps`, `rm`, `run`, `serve`, `storage`, `config`, `doctor`) and interactive REPL. |
| `src/offram_config.hpp` | Persistent `~/.offram/config.json` (`OFFRAM_CONFIG_PATH`), disk discovery, quota calculation, orphan `.offram` cleanup. |
| `src/offram_edition.hpp` | Edition, brand, and version constants (`0.1.0`, `Community`, `concurrency=1`, SPDX header). |
| `src/offram_models.hpp` | Model alias catalog, `hf://`/`https://` resolution, safe `curl` download, GGUF discovery. |
| `src/offram_engine.hpp` | `PagedKvSession`, `ChatSession`, and single-slot `ServeEngine`. |
| `src/offram_http.hpp` / `.cpp` | Cross-platform HTTP/1.1 + SSE/NDJSON server and OpenAI/Anthropic/Ollama handlers. |
| `src/offram_json.hpp` | Zero-dependency RFC 8259 JSON parser (depth/node limits, UTF-16 surrogates) and escaper. |
| `src/kv_page.hpp` | `KvPage4K`, dynamic `KvPageLayout`, `LayerPageIndex`, SIMD `Min-Max` & `Page-Outer` Top-K predictor. |
| `src/gguf_model.hpp` / `.cpp` | Safe `mmap` GGUF loader, BPE tokenizer + streaming UTF-8 decoder, chat templates, RoPE, SIMD matrix kernels. |
| `src/gguf_quants_extra.hpp` | Extended quantization kernels (`Q3_K`, `Q5_K`, `IQ4_NL`, `IQ4_XS`). |
| `src/offram_parallel.hpp` | Cross-platform parallel loop helper (`OpenMP`, `dispatch_apply_f`, or `std::thread`). |
| `src/metal_llm.hpp` / `.mm` | Apple Silicon `Metal` GPU inference backend (zero-copy Unified Memory weights, batched prefill, split-KV attention). |
| `src/gpu_backend.hpp` / `src/gpu_metal.mm` / `src/compute_xplat.cpp` | Hardware probe helper used by `offram doctor`. |
| `src/io_backend.hpp` / `src/io_common.cpp` | `KvIoEngine` interface, `DirectPageWriter`, `ReadOnlyFileMapping`, `mem://` engine, SSD wear guards. |
| `src/io_linux_uring.cpp` | Linux `io_uring + O_DIRECT` engine and POSIX `pread` fallback. |
| `src/io_windows.cpp` | Windows `IoRing` and Overlapped IOCP `FILE_FLAG_NO_BUFFERING` engine. |
| `src/io_macos.cpp` | macOS `F_NOCACHE` + `pread` engine. |
| `src/unit_tests.cpp` | Unit and integration test suite (`offram-test`, `make check` / `ctest`). |

---

Related docs: [README.md](../README.md) · [QUICKSTART.md](../QUICKSTART.md) · [SECURITY.md](../SECURITY.md)
