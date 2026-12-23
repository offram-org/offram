<p align="center">
  <strong>English</strong> · <a href="QUICKSTART.ru.md">Русский</a>
</p>

# OffRAM Quick Start

Run local GGUF models with **2-layer lookahead NVMe KV-cache paging** using familiar `ollama` and `llama.cpp` CLI workflows.

## 1. Install

Pre-built release (Linux / macOS; `AVX2` enabled on x86_64):

```bash
curl -fsSL https://raw.githubusercontent.com/offram-org/offram/main/scripts/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
offram doctor
```

Or build from source (installs `build/bin/offram` into `~/.local/bin/offram`, no `sudo`):

```bash
make install
export PATH="$HOME/.local/bin:$PATH"
offram doctor
```

## 2. Models (`pull`, `list`, `show`, `rm`)

Built-in aliases: `qwen3` (`:4b`, `:8b`, `:30b-a3b`), `mixtral:8x7b`, `gemma3:4b`, `qwen2.5` (`:0.5b`, `:1.5b`, `:3b`, `:7b`), `qwen2.5-coder` (`:7b`), `llama3.2` (`:1b`, `:3b`). You can also pass `hf://org/repo/path/file.gguf` or direct `https://...gguf` URLs. Supported architectures and quantizations: see [README](README.md#supported-models).

```bash
offram pull qwen2.5:3b           # downloads to ~/.offram/models/ (--local -> ./models/)
offram list                      # alias: ls
offram show qwen2.5:3b
offram rm qwen2.5:3b             # aliases: remove, delete
```

`offram run` and `offram serve` automatically pull missing models if an alias or `hf://`/`https://` spec is provided.

## 3. Chat & One-Shot Inference (`offram run`)

```bash
# Instant non-blocking chat (auto-pulls Qwen3-4B; --in-memory skips first-run SSD prompt)
offram run qwen3:4b --in-memory

# Interactive REPL with persistent SSD setup wizard on first launch
offram run qwen3:4b

# llama-cli style one-shot prompt
offram -m qwen3:4b -p "Name the capital of France in one word." -n 32 --temp 0 --in-memory

# Pipe from stdin
echo "Explain io_uring in 3 short bullet points." | offram run qwen2.5:3b --in-memory
offram run --raw qwen2.5:3b "The capital of France is" --in-memory   # no chat template
```

REPL commands: `/?` / `/help`, `"""` multiline blocks, `Ctrl+C` (cancel active turn without exiting), `/set system|temperature|num_ctx|verbose`, `/show`, `/stats`, `/clear`, `/bye` (`/exit`, `/quit`, `Ctrl+D`).

## 4. Cold KV-Cache Storage & Config (`~/.offram/config.json`)

- **Interactive first run:** detects external SSDs, `RAM only (mem://)`, or internal SSD (with a wear warning on macOS). Default quota is `10%` of free space (`4..32 GiB`), preserving `min_free_gb = 5 GiB`. Non-interactive runs (`!isatty`) never block.
- **macOS safety:** internal SSD writes are blocked by default (`mem://`, `0 B` written) unless you pass `--allow-internal-ssd` or opt in via `offram storage setup` / `set`.

```bash
offram storage                                              # status, free space, quota
offram storage setup                                        # interactive wizard
offram storage set --dir /path/to/ssd/offram-cache --max-gb 24
offram storage set --ram                                    # RAM only (0 disk writes)
offram storage clean                                        # remove orphaned .offram files

offram config                                               # show ~/.offram/config.json
offram config set ctx_tokens 16384 temperature 0.3
offram config reset
```

## 5. HTTP Server (`offram serve` + `offram ps`)

One server at `http://127.0.0.1:11435` (override with `--host`, `--port`, or `OFFRAM_HOST`) supports OpenAI, Anthropic, Ollama, and `llama-server` routes:

```bash
offram serve -m qwen2.5:3b
offram ps
```

```bash
# OpenAI streaming chat
curl -N http://127.0.0.1:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5:3b","stream":true,"messages":[{"role":"user","content":"Hello!"}]}'

# Ollama native API
curl http://127.0.0.1:11435/api/chat \
  -d '{"model":"qwen2.5:3b","stream":false,"messages":[{"role":"user","content":"Hello!"}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="offram")
resp = client.chat.completions.create(
    model="qwen2.5:3b",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

For browser UIs (e.g. OpenWebUI), pass `--cors-origin http://localhost:3000`.

### Securing non-localhost deployments

```bash
printf '%s\n' 'long-random-secret' > ~/.offram/api.key
chmod 600 ~/.offram/api.key
offram serve -m qwen2.5:3b --host 0.0.0.0 --api-key-file ~/.offram/api.key
```

Clients send `Authorization: Bearer <key>` or `x-api-key: <key>`. `GET /health` and `OPTIONS` stay open. There is no built-in TLS — place Caddy/nginx in front of OffRAM for network access.

---

Need continuous batching for multi-agent serving, reasoning KV compression, verifiable inference, a commercial license, or support? See **OffRAM Pro** at **[https://offram.io](https://offram.io)**.
