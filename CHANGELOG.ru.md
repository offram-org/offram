<p align="center">
  <a href="CHANGELOG.md">English</a> · <strong>Русский</strong>
</p>

# История изменений

Все заметные изменения OffRAM Community фиксируются в этом файле.

## [0.1.0] - 2026-12-20

Первый open-source релиз под лицензией `AGPL-3.0-only`.

### Добавлено
- Автономный C++20 LLM-рантайм без внешних зависимостей (`offram`) с двухслойной опережающей подкачкой `4 KiB`-страниц KV-кэша с NVMe SSD (`.offram`, чтение старых `.bvkv`).
- Кроссплатформенные бэкенды прямого I/O: Linux `io_uring + O_DIRECT` (с fallback на POSIX `pread`), macOS `F_NOCACHE` (встроенный SSD защищён по умолчанию через `mem://`) и Windows `IoRing` / Overlapped IOCP `FILE_FLAG_NO_BUFFERING`.
- Бэкенд GPU `Metal` на Apple Silicon (zero-copy Unified Memory веса, батчевый prefill, split-KV внимание) и CPU SIMD-ядра (`ARM NEON`, `AVX2 + F16C`, включая `Q4_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `F16`, `F32`).
- Единый CLI (`pull`, `list`/`ls`, `show`, `ps`, `rm`, `run`, `serve`, `storage`, `config`, `doctor`) и интерактивный REPL с конфигом `~/.offram/config.json`, квотами SSD и защитой TBW.
- HTTP/1.1-сервер с поддержкой OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `tools`/`tool_calls`, SSE), Anthropic (`/v1/messages`), Ollama (`/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/show`, `/api/version`) и `llama-server` (`/props`, `/slots`, `/health`), плюс опциональная авторизация по API-ключу (`--api-key-file` / `OFFRAM_API_KEY_FILE` / `OFFRAM_API_KEY` / `--api-key`).
- Набор модульных и интеграционных автотестов (`offram-test`, `make check` / `ctest`).
- GitHub Actions CI для Linux, macOS и Windows (Make, CMake, ASan+UBSan) и автоматическая упаковка релизов с `AVX2` на Linux/Windows x86_64.
- Полная двуязычная документация (EN и RU): `README`, `QUICKSTART`, `docs/ARCHITECTURE`, `SECURITY`, `CONTRIBUTING` и `CHANGELOG`.
