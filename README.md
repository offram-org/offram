<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logos/full-horizontal/logo-full-horizontal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logos/full-horizontal/logo-full-horizontal-light.svg">
    <img alt="OffRAM" src="assets/logos/full-horizontal/logo-full-horizontal-light.svg" width="340">
  </picture>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.ru.md">Русский</a>
</p>

# OffRAM (`https://offram.org`)

**Run long-context local LLMs on everyday laptops and workstations — zero external dependencies, direct NVMe KV-cache paging, and OpenAI / Anthropic / Ollama compatible APIs.**

OffRAM Community is a standalone C++20 inference runtime powered by **2-layer lookahead `4 KiB` direct NVMe KV-cache paging**. When your conversation or document context grows past free RAM or VRAM, OffRAM streams only the pages the next layers actually need in the background — bypassing the OS page cache instead of stalling on OS swap or `mmap`.

> **Just want to run a model in 30 seconds?** See **[QUICKSTART.md](QUICKSTART.md)** ([Русская версия](QUICKSTART.ru.md)).

---

## Why OffRAM

When running local LLMs on long contexts, **KV cache** — not model weights — eats your RAM and forces expensive hardware upgrades or sluggish OS swap stalls.

OffRAM fixes that with a minimal, hardware-native core:
1. **`4 KiB` cold archive on NVMe SSD (zero read amplification):** older context is quantized to `INT8` and packed into `4096`-byte pages (`2048 B Keys + 2048 B Values`) aligned to physical NVMe blocks (`.offram`, with backward-compatible reads of `.bvkv`).
2. **Compact index in RAM:** RAM keeps only a flat `Min-Max` page-bounds index plus the hot window (`Hot Sink + Hot LRU`).
3. **2-layer lookahead prefetch:** while layer `L` computes, OffRAM predicts which pages layer `L + 2` needs and launches asynchronous direct DMA (`Linux io_uring + O_DIRECT`, `Windows IoRing / FILE_FLAG_NO_BUFFERING`, `macOS F_NOCACHE`) so reads finish behind compute.
4. **Native compute acceleration:** Apple Silicon `Metal` GPU (zero-copy Unified Memory and batched prefill) and CPU SIMD (`AVX2 + F16C`, `ARM NEON`) with zero runtime dependencies.

---

## Quick Start

### Install pre-built binary (Linux / macOS)

Pre-built release archives ship for `linux-x86_64` (`AVX2`), `darwin-arm64`, and `windows-x86_64` (`AVX2`):

```bash
curl -fsSL https://raw.githubusercontent.com/offram-org/offram/main/scripts/install.sh | sh
offram doctor
```

### Build from source

```bash
make install     # compiles build/bin/offram -> ~/.local/bin/offram (no sudo)
offram doctor
```

CMake is also supported:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Pull and run a model

```bash
offram pull qwen2.5:3b
offram run qwen2.5:3b
```

Supported aliases include `qwen2.5` (`:0.5b`, `:1.5b`, `:3b`, `:7b`), `qwen2.5-coder` (`:7b`), and `llama3.2` (`:1b`, `:3b`), plus `hf://org/repo/path/file.gguf` and direct `https://...gguf` URLs. Any `.gguf` file in `./models/` or `~/.offram/models/` is detected automatically.

### Start the HTTP server

```bash
offram serve -m qwen2.5:3b --host 127.0.0.1 --port 11435
offram ps
```

Compatible with OpenAI SDKs, Cursor, Continue, Cline, OpenWebUI (`--cors-origin http://localhost:3000`), Claude Code (`POST /v1/messages`), and Ollama clients (`/api/*`).

---

## OffRAM Community vs OffRAM Pro

**OffRAM Community** (this open-source repository, `AGPL-3.0-only`) gives individual developers everything needed to run long-context GGUF models locally on laptops and workstations with minimal RAM and direct NVMe KV paging.

**OffRAM Pro** ([`https://offram.org`](https://offram.org)) is built for **teams, production inference servers, multi-agent products, and enterprises** where single-request local execution becomes a bottleneck:

- **High-throughput concurrent serving:** serve many users and parallel agent workflows simultaneously on the same hardware instead of queuing requests one by one.
- **Deep multi-step workloads in a fraction of the RAM:** run long reasoning chains and complex agent loops without ballooning memory footprint or degrading accuracy.
- **Instant warm-start for recurring contexts:** avoid repeating expensive prompt prefill on shared system prompts, large repositories, and recurring sessions across restarts.
- **Enterprise trust, commercial licensing & support:** stronger integrity guarantees for regulated/production workloads, commercial license options without AGPL copyleft obligations, and direct engineering support.

Compare Community vs Pro, explore live capabilities, and request commercial licensing at **[https://offram.org](https://offram.org)**.

---

## Benchmarks

Full reproducible benchmarks, hardware configurations, latency/memory charts, and cross-engine comparisons are published on **[https://offram.org](https://offram.org)**.

---

## Architecture Overview

```mermaid
flowchart LR
    subgraph SSD["NVMe SSD (Cold .offram archive)"]
        P["4 KiB INT8 KV pages (zero read amplification)"]
    end

    subgraph IO["Direct DMA (bypasses OS page cache)"]
        R0["Ring 0 (even layers)"]
        R1["Ring 1 (odd layers)"]
    end

    subgraph RAM["System RAM"]
        IDX["Flat Min-Max page index"]
        HOT["Hot Sink + Hot LRU window"]
        RING["3-slot prefetch ring buffer"]
    end

    subgraph COMP["Compute (Metal GPU / AVX2 / ARM NEON)"]
        PRED["2-Layer Lookahead predictor"]
        ATTN["Layer L attention & FFN"]
    end

    ATTN -->|"Hidden state h_L"| PRED
    IDX -->|"Bounds [k_min, k_max]"| PRED
    PRED -->|"Top-K page IDs for L+2"| IO
    SSD ==>|"Async direct read"| IO
    IO ==>|"Slot (L+2) mod 3"| RING
    HOT --> ATTN
    RING -->|"Ready slot L mod 3"| ATTN
```

See the full internals in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** ([Русская версия](docs/ARCHITECTURE.ru.md)).

---

## HTTP Endpoints & CLI Summary

| Endpoint | Format | Purpose |
| :--- | :--- | :--- |
| `POST /v1/chat/completions` | OpenAI Chat (JSON + SSE) | Chat completions, `tools`/`tool_choice`/`tool_calls`, `timings`. |
| `POST /v1/messages` | Anthropic Messages (JSON + SSE) | Messages API with `system`, `tool_use`, `tool_result`, `stop_sequences`. |
| `POST /v1/completions` | OpenAI / `llama-server` Text | Text completions with sampling + `timings`. |
| `POST /api/chat` · `/api/generate` | Native Ollama API (NDJSON) | Streaming (default) or sync generation. |
| `GET /v1/models` · `/api/tags` | Model listing | Local GGUF models. |
| `GET /health` · `/api/ps` · `/props` · `/slots` | Telemetry | Edition, backend, RAM/NVMe usage, hit rate, `tok/s`, TBW usage. |

> **Security note:** `offram serve` binds to `127.0.0.1` by default and has no built-in TLS. For network exposure, use `--api-key-file <path>` (or `OFFRAM_API_KEY_FILE` / `OFFRAM_API_KEY`) behind a TLS reverse proxy. See **[SECURITY.md](SECURITY.md)**.

### Key CLI Commands

- `offram doctor` — inspect OS, SIMD, Metal GPU, I/O backend, storage safety, and local models.
- `offram pull <alias|hf://|https://>` — download a GGUF model (`--local` saves to `./models/`).
- `offram list` (`ls`) / `show <model>` / `rm <model...>` — manage local GGUF models.
- `offram run <model> [prompt]` — one-shot or interactive REPL (`offram -m ... -p ...` also supported).
- `offram serve -m <model>` / `offram ps` — run and inspect the local HTTP server (`OFFRAM_HOST`).
- `offram storage [status|setup|set|clean]` — configure SSD/RAM target, quota, and orphan cleanup.
- `offram config [show|path|get|set|reset]` — inspect or update `~/.offram/config.json`.

### SSD Wear Safety (`TBW Safety`)

- **Default session cap:** `max_session_tbw_gb = 16` (`16 GiB`, throwing `SessionWriteLimitError` instead of aborting; `0` = explicit unlimited).
- **Disk quota & reserve:** active `.offram` cache stays bounded by `max_ssd_gb` while preserving `min_free_gb = 5 GiB` via slot reuse.
- **macOS internal SSD protection:** writes to `/` are blocked by default (`mem://`, `0 B` written) unless you explicitly opt in with `--allow-internal-ssd` or `offram storage setup` / `set`.

---

## Documentation

- Quick Start: [QUICKSTART.md](QUICKSTART.md) · [QUICKSTART.ru.md](QUICKSTART.ru.md)
- Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md)
- Security: [SECURITY.md](SECURITY.md) · [SECURITY.ru.md](SECURITY.ru.md)
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md) · [CONTRIBUTING.ru.md](CONTRIBUTING.ru.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md) · [CHANGELOG.ru.md](CHANGELOG.ru.md)

---

## License

Copyright (C) 2026 OffRAM Contributors. OffRAM Community is licensed under **AGPL-3.0-only**. See [LICENSE](LICENSE).

Commercial licensing and **OffRAM Pro** are available at **[https://offram.org](https://offram.org)**.
