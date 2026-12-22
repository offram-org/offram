<p align="center">
  <strong>English</strong> · <a href="CHANGELOG.ru.md">Русский</a>
</p>

# Changelog

All notable changes to OffRAM Community will be documented in this file.

## [0.3.0] - 2026-12-22

### Added
- Architectures: `qwen3` (explicit key/value length, per-head Q/K norm), `gemma`/`gemma2`/`gemma3` (GEGLU, post-norms, logit soft-capping, sliding window), Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE, PhiMoE sparse MoE, and DeepSeek-V2/V3 `deepseek2` MLA with compressed latent KV pages.
- RoPE: linear and YaRN scaling, `rope_freqs.weight`, NeoX and adjacent-pair layouts for every architecture.
- Weight types: `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `BF16`, `MXFP4` (20 types in total) on CPU (NEON, AVX2, scalar) and Metal.
- Metal: grouped MoE GEMM and indexed GEMV, MLA kernels, Q-tiled prefill attention, split-KV decode, pipeline and residency warm-up in `init()`; prefill batch raised to `512`.
- Generic `KvPageLayout` for any `kv_dim` in `[1, 2048]`; sliding-window cold spill that skips out-of-window pages (zero SSD reads).
- Chat templates `GEMMA` and `MISTRAL`, `--raw` / `--raw-prompt`, catalog aliases `qwen3:4b`, `qwen3:8b`, `qwen3:30b-a3b`, `mixtral:8x7b`, `gemma3:4b`.
- `OFFRAM_NO_METAL=1` CPU-only macOS build; developer tools `offram-probe`, `offram-predict`, `offram-bench`.
- `scripts/verify_oracle_macos.py`: token-for-token oracle against `llama.cpp` on synthetic and real models, CPU and Metal.
- Dual licensing notice and Contributor License Agreement (`CLA.md`).

### Changed
- Pro-only flags (`--reasoning`, `-np N > 1`) now fail with a clear message instead of "Unknown flag".
- Project website is `https://offram.io`.

### Fixed
- DeepSeek MLA YaRN `mscale²` applied to the logit scale, not to RoPE.
- AVX2 integer dot products are safe for `-128` weights; `avx2_fmadd_ps` fallback without `-mfma`.
- Metal shared-memory alignment, FP16 overflow clamp in dequantization, NaN-safe MoE router, `-INFINITY`-safe softmax.
- Gemma 3 sliding-window schedule (global layers every 6th layer).
- `gemma3n` GGUF files now fail with an explicit error instead of producing wrong tokens.

## [0.1.0] - 2026-12-20

Initial open-source release under `AGPL-3.0-only`.

### Added
- Standalone zero-dependency C++20 LLM runtime (`offram`) with 2-layer lookahead `4 KiB` direct NVMe KV-cache paging (`.offram`, backward-compatible read of `.bvkv`).
- Cross-platform direct I/O backends: Linux `io_uring + O_DIRECT` (with POSIX `pread` fallback), macOS `F_NOCACHE` (internal SSD protected by default via `mem://`), and Windows `IoRing` / Overlapped IOCP `FILE_FLAG_NO_BUFFERING`.
- Apple Silicon `Metal` GPU inference backend (zero-copy Unified Memory weights, batched prefill, split-KV attention) and CPU SIMD kernels (`ARM NEON`, `AVX2 + F16C`, including `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `F16`, `F32`).
- Unified CLI (`pull`, `list`/`ls`, `show`, `ps`, `rm`, `run`, `serve`, `storage`, `config`, `doctor`) and interactive REPL with persistent config (`~/.offram/config.json`), SSD quota management, and TBW wear safety limits.
- HTTP/1.1 server supporting OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `tools`/`tool_calls`, SSE), Anthropic (`/v1/messages`), Ollama (`/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/show`, `/api/version`), and `llama-server` (`/props`, `/slots`, `/health`), with optional API key auth (`--api-key-file` / `OFFRAM_API_KEY_FILE` / `OFFRAM_API_KEY` / `--api-key`).
- Unit and integration test suite (`offram-test`, `make check` / `ctest`).
- GitHub Actions CI for Linux, macOS, and Windows (Make, CMake, ASan+UBSan) and tagged release packaging with `AVX2` enabled on Linux/Windows x86_64.
- Complete bilingual documentation (English and Russian): `README`, `QUICKSTART`, `docs/ARCHITECTURE`, `SECURITY`, `CONTRIBUTING`, and `CHANGELOG`.
