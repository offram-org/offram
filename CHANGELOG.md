<p align="center">
  <strong>English</strong> · <a href="CHANGELOG.ru.md">Русский</a>
</p>

# Changelog

All notable changes to OffRAM Community will be documented in this file.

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
