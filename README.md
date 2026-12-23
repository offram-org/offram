<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logos/full-horizontal/logo-full-horizontal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logos/full-horizontal/logo-full-horizontal-light.svg">
    <img alt="OffRAM" src="assets/logos/full-horizontal/logo-full-horizontal-light.svg" width="360">
  </picture>
</p>

<p align="center">
  <strong>Long-context local LLM inference on ordinary laptops and workstations.</strong><br>
  Zero external dependencies · Direct <code>4 KiB</code> NVMe KV-cache paging · OpenAI / Anthropic / Ollama APIs
</p>

<p align="center">
  <a href="https://github.com/offram-org/offram/releases"><img alt="Release v0.3.0" src="https://img.shields.io/badge/release-v0.3.0-FF3B00?style=flat-square&labelColor=0B0F10"></a>
  <a href="LICENSE"><img alt="License AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-16181D?style=flat-square&labelColor=0B0F10"></a>
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-16181D?style=flat-square&labelColor=0B0F10">
  <img alt="Platforms" src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-16181D?style=flat-square&labelColor=0B0F10">
  <a href="https://offram.io"><img alt="Website offram.io" src="https://img.shields.io/badge/web-offram.io-FF3B00?style=flat-square&labelColor=0B0F10"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.ru.md">Русский</a> · <a href="QUICKSTART.md">Quick Start</a> · <a href="docs/ARCHITECTURE.md">Architecture</a> · <a href="https://offram.io">offram.io</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/metrics-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/metrics-light.svg">
    <img alt="OffRAM 32K metrics: -93.3% KV RAM, 11.37x faster vs OS mmap, 0.05% IO stall, 0 runtime dependencies" src="assets/readme/metrics-light.svg" width="960">
  </picture>
</p>

---

**OffRAM Community** is a standalone C++20 LLM runtime for long contexts (`32K`–`128K+` tokens). When the KV cache outgrows free RAM or VRAM, OffRAM pages it to NVMe in `4 KiB` blocks and prefetches the pages the next layers need with a **2-layer lookahead**, using direct I/O that bypasses the OS page cache. No OS swap, no `mmap` stalls, no Python, no external libraries.

## 30-Second Start

```bash
# macOS / Linux (pre-built binary; on minimal Ubuntu containers without GCC runtime: apt install libgomp1)
curl -fsSL https://raw.githubusercontent.com/offram-org/offram/main/scripts/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
offram doctor

# Auto-pull and run Qwen3-4B (--in-memory skips the first-run SSD setup prompt)
offram pull qwen3:4b
offram run qwen3:4b --in-memory
```

Pre-built release archives ship for `linux-x86_64` (`AVX2`), `darwin-arm64`, and `windows-x86_64` (`AVX2`).

<details>
<summary><strong>Build from source (Make / CMake)</strong></summary>

```bash
make install                     # build/bin/offram -> ~/.local/bin/offram (no sudo)
make -j8 all check               # offram, offram-probe, offram-predict, offram-bench, offram-test
OFFRAM_PORTABLE=1 make -j8 all   # no -mcpu/-march=native (redistributable binaries)
OFFRAM_NO_METAL=1 make -j8 all   # macOS CPU-only build, no Metal frameworks
make win64                       # MinGW-w64 cross build (x86_64-w64-mingw32-g++-posix)
```

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

</details>

---

## Supported Models

Any GGUF v2/v3 file with one of the architectures below loads directly from `./models/`, `~/.offram/models/`, or a catalog alias. Greedy output is checked token-for-token against `llama.cpp` by [`scripts/verify_oracle_macos.py`](scripts/verify_oracle_macos.py).

### Architectures

| Family | GGUF `general.architecture` | What is implemented | Oracle check |
| :--- | :--- | :--- | :--- |
| Llama 2 / 3.x, SmolLM, R1-Distill-Llama | `llama` | `rope_freqs.weight`, linear and YaRN RoPE scaling, GQA | real models |
| Mistral | `mistral` | sliding-window attention | synthetic |
| Qwen2 / Qwen2.5 (incl. `1M` context) | `qwen2` | QKV bias, NeoX RoPE, YaRN | real models |
| Qwen3 | `qwen3` | explicit `key_length` / `value_length`, `q_dim != d_model`, per-head Q/K RMSNorm | real + synthetic |
| Gemma / Gemma 2 / Gemma 3 | `gemma`, `gemma2`, `gemma3` | `sqrt(d_model)` embedding scale, GEGLU, post-attention and post-FFN norms, attention and final logit soft-capping; SWA on even layers (Gemma 2), `5:1` local:global (Gemma 3) | synthetic |
| InternLM2 | `internlm2` | standard Llama-style tensors | loads, not oracle-checked |
| Mixtral | `mixtral` (also `llama` with experts) | sparse MoE, top-K softmax router | synthetic |
| Qwen2-MoE | `qwen2moe` | MoE + shared expert with sigmoid gate | synthetic |
| Qwen3-MoE (e.g. 30B-A3B) | `qwen3moe` | MoE, normalized top-K weights | synthetic |
| OLMoE | `olmoe` | MoE with Q/K norm | real model |
| PhiMoE | `phimoe` | MoE | loads, not oracle-checked |
| DeepSeek-V2 / V3 family | `deepseek2` | MLA (low-rank Q and KV, decoupled RoPE, absorbed latent attention, YaRN `mscale²`), sigmoid router with bias, shared experts; compressed latent KV pages | experimental (synthetic only) |

MoE experts load from stacked 3D `ffn_{gate,up,down}_exps` or split per-expert tensors. Router math is NaN-safe on CPU and Metal.

Not supported yet: `gemma3n` (AltUp / LAuReL), `phi3` and other fused-QKV layouts, state-space and hybrid models (Mamba, Jamba, Qwen3-Next), vision/audio towers. Loading them fails with a clear error.

### Weight quantizations (CPU and Metal)

| Group | Types |
| :--- | :--- |
| Float | `F32`, `F16`, `BF16` |
| Legacy blocks | `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` |
| K-quants | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` |
| I-quants | `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` |
| Microscaling | `MXFP4` |

20 tensor types in total. Codebooks and sign tables are bit-identical to `ggml`. CPU kernels: ARM NEON (+DOTPROD), x86 AVX2 (+FMA/F16C), scalar fallback. Unsupported types (`IQ1_S`, `IQ1_M`, `IQ2_S`, `TQ1_0`, `TQ2_0`) fail with an explicit `Unsupported GGUF tensor quantization` error.

### Chat templates

| Template | Detected by | Typical models |
| :--- | :--- | :--- |
| `CHATML` | `<\|im_start\|>` | Qwen2/2.5/3, Qwen-MoE, OLMoE |
| `LLAMA3` | `<\|start_header_id\|>` / `<\|eot_id\|>` | Llama 3.x |
| `GEMMA` | `<start_of_turn>` | Gemma 1/2/3 |
| `MISTRAL` | `[INST]` | Mistral, Mixtral |
| `GENERIC` | fallback | everything else |

`offram run --raw "<prompt>"` sends the prompt without any template (not combinable with `--system`).

### Catalog aliases

| Alias | Model |
| :--- | :--- |
| `qwen3:4b`, `qwen3:8b` | Qwen3 dense |
| `qwen3:30b-a3b` | Qwen3-MoE 30B (3B active) |
| `mixtral:8x7b` | Mixtral 8x7B |
| `gemma3:4b` | Gemma 3 4B |
| `qwen2.5:0.5b`, `:1.5b`, `:3b`, `:7b`, `qwen2.5-coder:7b` | Qwen2.5 |
| `llama3.2:1b`, `llama3.2:3b` | Llama 3.2 |

Also accepted: `hf://org/repo/path/file.gguf`, direct `https://...gguf` URLs, and any local `.gguf` path.

---

## Benchmarks

### 32K direct NVMe paging

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/benchmarks-32k-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/benchmarks-32k-light.svg">
    <img alt="32K direct NVMe benchmark charts comparing decode latency and KV RAM footprint" src="assets/readme/benchmarks-32k-light.svg" width="960">
  </picture>
</p>

Measured on a `32K` Linux `x86_64` (`AVX2`, Dual `io_uring + O_DIRECT`) direct NVMe pool (`Qwen2.5-3B-Instruct Q4_0`, `36` layers, `GQA 16:2`, `head_dim = 128`, `576.0 MiB` `INT8` archive, `650.8 MiB` written once, `K = 32` prefetched pages/layer):

| Metric | Baseline | OffRAM | Delta |
| :--- | :--- | :--- | :--- |
| **Decode latency (`p50`)** | `546.7 ms/tok` (cold `OS mmap`) | **`48.1 ms/tok`** | **`11.37x` faster** (`46.3 ms` RAM ceiling, `+3.80%`) |
| **Resident KV RAM** | `1,152.0 MiB` (`FP16` full KV) | **`76.88 MiB`** (`76.9 MiB`) | **`-93.3%` RAM** |
| **NVMe IO stall** | OS page-fault stall | **`0.05%`** | Async `2-layer lookahead` DMA (`[PASS] 7942-OMEGA`) |

### Short-context speed vs `llama.cpp` (Apple M2 Max)

Measured sequentially on a cold Apple M2 Max (`Metal`, `-ngl 99`, zero-copy weights) with [`scripts/verify_oracle_macos.py`](scripts/verify_oracle_macos.py) (`--bench-long`, `22/22 EXACT` greedy token parity against `llama-completion` across 7 synthetic CPU/Metal architecture harnesses + 4 real models). Single-run timings on a laptop have roughly `±10%` thermal variance. When both weights and full FP16/Q8 KV fit comfortably in VRAM (`<= 8K` context), pure in-VRAM `llama.cpp` has faster prefill; OffRAM is built for the `32K–128K+` KV-spill regime.

| Model | Prompt | Prefill: OffRAM / `llama.cpp` | Decode: OffRAM / `llama.cpp` | Parity |
| :--- | :--- | :---: | :---: | :---: |
| `qwen3-4b-q4_0` | short | `302.0` / `388.7 tok/s` (`77.7%`) | `98.0` / `103.1 tok/s` (`95.1%`) | `EXACT` |
| `qwen3-4b-q4_0` | `~301` tok | `709.6` / `977.3 tok/s` (`72.6%`) | `91.5` / `97.8 tok/s` (`93.5%`) | `EXACT` |
| `qwen2.5-3b-instruct-q4_0` | short | `309.4` / `403.9 tok/s` (`76.6%`) | `120.8` / `126.4 tok/s` (`95.6%`) | `EXACT` |
| `qwen2.5-3b-instruct-q4_0` | `~301` tok | `923.6` / `1252.6 tok/s` (`73.7%`) | `113.5` / `123.5 tok/s` (`92.0%`) | `EXACT` |
| `qwen2.5-7b-instruct-1m-q4_0` | short | `172.4` / `229.1 tok/s` (`75.3%`) | `63.8` / `70.6 tok/s` (`90.3%`) | `EXACT` |
| `qwen2.5-7b-instruct-1m-q4_0` | `~301` tok | `436.5` / `574.8 tok/s` (`75.9%`) | `61.5` / `68.6 tok/s` (`89.7%`) | `EXACT` |
| `olmoe-1b-7b-0924-instruct-q4_k_m` | short | `546.0` / `684.6 tok/s` (`79.8%`) | `216.1` / `221.2 tok/s` (`97.7%`) | `EXACT` |
| `olmoe-1b-7b-0924-instruct-q4_k_m` | `~301` tok | `1805.7` / `2452.2 tok/s` (`73.6%`) | `196.9` / `217.0 tok/s` (`90.8%`) | `EXACT` |

Full charts, methodology, and long-context comparisons live on **[offram.io](https://offram.io)**.

---

## How It Works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/architecture-light.svg">
    <img alt="OffRAM 2-layer lookahead architecture diagram" src="assets/readme/architecture-light.svg" width="960">
  </picture>
</p>

1. **`4 KiB` cold NVMe archive (zero read amplification):** older context is quantized to `INT8` and packed into `4096`-byte pages (`2048 B` keys + `2048 B` values) aligned to physical NVMe blocks (`.offram`, legacy `.bvkv` readable). Any `n_kv_heads * head_dim` up to `2048` fits; MLA models store the compressed latent `[c_kv | k_pe]` instead.
2. **Tiny RAM footprint:** RAM holds a flat `Min-Max` page-bounds index, attention-sink pages, a hot ring of recent tokens, and a 3-slot prefetch buffer.
3. **2-layer lookahead direct DMA:** while layer `L` computes, OffRAM scores pages for layer `L + 2` and reads the top-K asynchronously (`Linux io_uring + O_DIRECT`, `macOS F_NOCACHE`, `Windows IoRing / FILE_FLAG_NO_BUFFERING`).
4. **Sliding-window cold spill:** for SWA layers, cold pages outside the window are never read (zero SSD I/O), and the token mask is exact on CPU and Metal.
5. **Native compute:** Apple Silicon `Metal` (zero-copy weights, tiled GEMM prefill, split-KV decode, grouped MoE GEMM, MLA kernels) and CPU SIMD (`AVX2 + F16C`, `ARM NEON`).

Deep dive: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** ([Русский](docs/ARCHITECTURE.ru.md)).

---

## Drop-in Local API Server

```bash
offram serve -m qwen3:4b --host 127.0.0.1 --port 11435
offram ps
```

Works with OpenAI SDKs, Cursor, Continue, Cline, OpenWebUI (`--cors-origin http://localhost:3000`), Claude Code (`POST /v1/messages`), and Ollama clients (`/api/*`). Community serves one request at a time (`concurrency = 1`); other requests wait in line.

| Endpoint | Format | Purpose |
| :--- | :--- | :--- |
| `POST /v1/chat/completions` | OpenAI Chat (JSON + SSE) | Chat completions, `tools`/`tool_choice`/`tool_calls`, `timings`. |
| `POST /v1/messages` | Anthropic Messages (JSON + SSE) | Messages API with `system`, `tool_use`, `tool_result`, `stop_sequences`. |
| `POST /v1/completions` | OpenAI / `llama-server` Text | Text completions with sampling + `timings`. |
| `POST /api/chat` · `/api/generate` | Native Ollama API (NDJSON) | Streaming (default) or sync generation. |
| `GET /v1/models` · `/api/tags` | Model listing | Local GGUF models. |
| `GET /health` · `/api/ps` · `/props` · `/slots` | Telemetry | Edition, backend, RAM/NVMe usage, hit rate, `tok/s`, TBW. |

> **Security:** `offram serve` binds to `127.0.0.1` by default without TLS. For network access, enable `--api-key-file <path>` (or `OFFRAM_API_KEY_FILE` / `OFFRAM_API_KEY`) behind a TLS reverse proxy. See **[SECURITY.md](SECURITY.md)**.

### Key CLI Commands

| Command | Action |
| :--- | :--- |
| `offram doctor` | Inspect OS, SIMD, Metal GPU, I/O backend, storage safety, and local models. |
| `offram pull <alias\|hf://\|https://>` | Download a GGUF model (`--local` saves to `./models/`). |
| `offram list` (`ls`) / `show` / `rm` | Manage local GGUF models. |
| `offram run <model> [prompt]` | One-shot prompt or interactive REPL (`--raw` skips the chat template). |
| `offram serve -m <model>` / `offram ps` | Run and inspect the local HTTP server. |
| `offram storage [status\|setup\|set\|clean]` | Configure SSD/RAM target, quota, and orphan cleanup. |
| `offram config [show\|path\|get\|set\|reset]` | Inspect or update `~/.offram/config.json`. |

Developer tools: `offram-probe` (hardware and I/O probe), `offram-predict` (page predictor recall and NIAH), `offram-bench` (end-to-end paging pipeline), `offram-test` (unit and parity suite).

### SSD Wear Safety (`TBW Safety`)

- **Default session cap:** `max_session_tbw_gb = 16` (`16 GiB` in `offram` CLI/server, `4 GiB` in standalone `offram-bench`/`offram-probe`; throws `SessionWriteLimitError`; `0` = explicit unlimited).
- **Quota & free reserve:** `.offram` cache stays bounded by `max_ssd_gb` while preserving `min_free_gb = 5 GiB` via slot reuse.
- **macOS internal SSD guard:** writes to `/` are blocked by default (`mem://`, `0 B` written) unless you opt in with `--allow-internal-ssd` or `offram storage setup` / `set`.

---

## Community vs Pro

| | OffRAM Community (`AGPL-3.0`) | OffRAM Pro (Commercial, [offram.io](https://offram.io)) |
| :--- | :--- | :--- |
| Direct `4 KiB` NVMe KV paging, 2-layer lookahead, SWA cold spill | Included | Included |
| All architectures, MoE, DeepSeek MLA, 20 quantizations, Metal + CPU SIMD | Included | Included |
| OpenAI / Anthropic / Ollama API server | Included (`concurrency = 1`) | Included |
| Continuous batching & multi-agent CoW prefix sharing | — | Included (`concurrency = 8+`) |
| Reasoning KV compression (`--reasoning`) | — | Included |
| Verifiable proof-of-inference (`"verifiable": true`) | — | Included |
| Enterprise licensing & support | `AGPL-3.0-only` | Commercial license (no copyleft) + direct support |

Pro-only flags in Community return a clear error that points to [offram.io](https://offram.io): `--reasoning` and `-np N > 1` on the CLI, `"verifiable": true` as HTTP `400`.

---

## Documentation

- Quick Start: [QUICKSTART.md](QUICKSTART.md) · [QUICKSTART.ru.md](QUICKSTART.ru.md)
- Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md)
- Security: [SECURITY.md](SECURITY.md) · [SECURITY.ru.md](SECURITY.ru.md)
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md) · [CONTRIBUTING.ru.md](CONTRIBUTING.ru.md) · [CLA.md](CLA.md)
- Changelog: [CHANGELOG.md](CHANGELOG.md) · [CHANGELOG.ru.md](CHANGELOG.ru.md)

## License (dual licensing)

Copyright (C) 2026 OffRAM Contributors.

- **OffRAM Community** (this repository) is licensed under **AGPL-3.0-only**. See [LICENSE](LICENSE).
- A **commercial license** without AGPL obligations (**OffRAM Pro**) is available at **[offram.io](https://offram.io)**.
- Contributions are accepted under the [Contributor License Agreement](CLA.md), which keeps dual licensing possible.
