<p align="center">
  <a href="CHANGELOG.md">English</a> · <strong>Русский</strong>
</p>

# История изменений

Все заметные изменения OffRAM Community фиксируются в этом файле.

## [0.3.0] - 2026-12-22

### Добавлено
- Архитектуры: `qwen3` (явные длины key/value, нормализация Q/K по головам), `gemma`/`gemma2`/`gemma3` (GEGLU, post-norm, soft-capping логитов, sliding window), разреженные MoE Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE, PhiMoE и DeepSeek-V2/V3 `deepseek2` с MLA и сжатыми латентными KV-страницами.
- RoPE: linear и YaRN, `rope_freqs.weight`, раскладки NeoX и соседних пар для всех архитектур.
- Типы весов: `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `BF16`, `MXFP4` (всего 20 типов) на CPU (NEON, AVX2, скалярно) и Metal.
- Metal: групповой GEMM и индексный GEMV для MoE, ядра MLA, attention для prefill с Q-тайлами, split-KV на декодировании, прогрев pipeline и residency в `init()`; батч prefill увеличен до `512`.
- Обобщённый `KvPageLayout` для любого `kv_dim` в `[1, 2048]`; холодный сброс для sliding window без чтения страниц вне окна (ноль I/O на SSD).
- Чат-шаблоны `GEMMA` и `MISTRAL`, `--raw` / `--raw-prompt`, алиасы `qwen3:4b`, `qwen3:8b`, `qwen3:30b-a3b`, `mixtral:8x7b`, `gemma3:4b`.
- Сборка macOS только на CPU `OFFRAM_NO_METAL=1`; инструменты `offram-probe`, `offram-predict`, `offram-bench`.
- `scripts/verify_oracle_macos.py`: оракул токен в токен против `llama.cpp` на синтетических и реальных моделях, CPU и Metal.
- Уведомление о двойном лицензировании и Contributor License Agreement (`CLA.md`).

### Изменено
- Pro-флаги (`--reasoning`, `-np N > 1`) дают понятное сообщение вместо «Unknown flag».
- Сайт проекта: `https://offram.io`.

### Исправлено
- DeepSeek MLA: YaRN `mscale²` применяется к масштабу логитов, а не к RoPE.
- AVX2: целочисленные скалярные произведения корректны для весов `-128`; запасной `avx2_fmadd_ps` без `-mfma`.
- Metal: выравнивание shared memory, ограничение переполнения FP16 при деквантизации, роутер MoE устойчив к NaN, softmax устойчив к `-INFINITY`.
- Gemma 3: расписание sliding window (глобальный каждый 6-й слой).
- Файлы `gemma3n` теперь дают явную ошибку вместо неверных токенов.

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
