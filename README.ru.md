<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logos/full-horizontal/logo-full-horizontal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logos/full-horizontal/logo-full-horizontal-light.svg">
    <img alt="OffRAM" src="assets/logos/full-horizontal/logo-full-horizontal-light.svg" width="360">
  </picture>
</p>

<p align="center">
  <strong>Локальный инференс LLM с длинным контекстом на обычных ноутбуках и рабочих станциях.</strong><br>
  Без внешних зависимостей · Прямой пейджинг KV-кэша на NVMe страницами <code>4 KiB</code> · API OpenAI / Anthropic / Ollama
</p>

<p align="center">
  <a href="https://github.com/offram-org/offram/releases"><img alt="Release v0.3.0" src="https://img.shields.io/badge/release-v0.3.0-FF3B00?style=flat-square&labelColor=0B0F10"></a>
  <a href="LICENSE"><img alt="License AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-16181D?style=flat-square&labelColor=0B0F10"></a>
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-16181D?style=flat-square&labelColor=0B0F10">
  <img alt="Platforms" src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-16181D?style=flat-square&labelColor=0B0F10">
  <a href="https://offram.io"><img alt="Website offram.io" src="https://img.shields.io/badge/web-offram.io-FF3B00?style=flat-square&labelColor=0B0F10"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>Русский</strong> · <a href="QUICKSTART.ru.md">Быстрый старт</a> · <a href="docs/ARCHITECTURE.ru.md">Архитектура</a> · <a href="https://offram.io">offram.io</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/metrics-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/metrics-light.svg">
    <img alt="Метрики OffRAM на 32K: -93.3% RAM под KV, в 11.37 раза быстрее OS mmap, 0.05% простоя на I/O, 0 зависимостей" src="assets/readme/metrics-light.svg" width="960">
  </picture>
</p>

---

**OffRAM Community** это самостоятельный рантайм LLM на C++20 для длинных контекстов (`32K`–`128K+` токенов). Когда KV-кэш не помещается в свободную RAM или VRAM, OffRAM выгружает его на NVMe блоками по `4 KiB` и заранее подгружает страницы, нужные следующим слоям, с **опережением на 2 слоя**. Ввод-вывод прямой, в обход страничного кэша ОС. Без свопа, без задержек `mmap`, без Python и сторонних библиотек.

## Старт за 30 секунд

```bash
# macOS / Linux (готовый бинарник; на минимальных Ubuntu без GCC runtime: apt install libgomp1)
curl -fsSL https://raw.githubusercontent.com/offram-org/offram/main/scripts/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
offram doctor

# Автоскачивание и запуск Qwen3-4B (--in-memory пропускает мастер выбора SSD на первом старте)
offram pull qwen3:4b
offram run qwen3:4b --in-memory
```

Готовые архивы релиза: `linux-x86_64` (`AVX2`), `darwin-arm64`, `windows-x86_64` (`AVX2`).

<details>
<summary><strong>Сборка из исходников (Make / CMake)</strong></summary>

```bash
make install                     # build/bin/offram -> ~/.local/bin/offram (без sudo)
make -j8 all check               # offram, offram-probe, offram-predict, offram-bench, offram-test
OFFRAM_PORTABLE=1 make -j8 all   # без -mcpu/-march=native (переносимые бинарники)
OFFRAM_NO_METAL=1 make -j8 all   # macOS только на CPU, без Metal
make win64                       # кросс-сборка MinGW-w64 (x86_64-w64-mingw32-g++-posix)
```

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

</details>

---

## Поддерживаемые модели

Любой GGUF v2/v3 с одной из архитектур ниже загружается напрямую из `./models/`, `~/.offram/models/` или по алиасу каталога. Жадная генерация сверяется токен в токен с `llama.cpp` скриптом [`scripts/verify_oracle_macos.py`](scripts/verify_oracle_macos.py).

### Архитектуры

| Семейство | `general.architecture` в GGUF | Что реализовано | Проверка оракулом |
| :--- | :--- | :--- | :--- |
| Llama 2 / 3.x, SmolLM, R1-Distill-Llama | `llama` | `rope_freqs.weight`, linear и YaRN RoPE, GQA | реальные модели |
| Mistral | `mistral` | sliding-window attention | синтетика |
| Qwen2 / Qwen2.5 (включая `1M` контекст) | `qwen2` | bias в QKV, NeoX RoPE, YaRN | реальные модели |
| Qwen3 | `qwen3` | явные `key_length` / `value_length`, `q_dim != d_model`, RMSNorm Q/K по головам | реальные + синтетика |
| Gemma / Gemma 2 / Gemma 3 | `gemma`, `gemma2`, `gemma3` | масштаб эмбеддингов `sqrt(d_model)`, GEGLU, post-norm после attention и FFN, soft-capping логитов; SWA на чётных слоях (Gemma 2), схема `5:1` local:global (Gemma 3) | синтетика |
| InternLM2 | `internlm2` | стандартные тензоры как у Llama | загружается, оракулом не проверена |
| Mixtral | `mixtral` (и `llama` с экспертами) | разреженный MoE, top-K softmax-роутер | синтетика |
| Qwen2-MoE | `qwen2moe` | MoE + shared expert с sigmoid-гейтом | синтетика |
| Qwen3-MoE (например 30B-A3B) | `qwen3moe` | MoE, нормированные веса top-K | синтетика |
| OLMoE | `olmoe` | MoE с нормализацией Q/K | реальная модель |
| PhiMoE | `phimoe` | MoE | загружается, оракулом не проверена |
| Семейство DeepSeek-V2 / V3 | `deepseek2` | MLA (низкоранговые Q и KV, отдельный RoPE, поглощённое латентное внимание, YaRN `mscale²`), sigmoid-роутер с bias, shared experts; сжатые латентные KV-страницы | экспериментально (только синтетика) |

Эксперты MoE читаются из сложенных 3D-тензоров `ffn_{gate,up,down}_exps` или из отдельных тензоров по экспертам. Роутер устойчив к NaN на CPU и Metal.

Пока не поддерживаются: `gemma3n` (AltUp / LAuReL), `phi3` и другие раскладки со слитым QKV, SSM и гибридные модели (Mamba, Jamba, Qwen3-Next), vision/audio-башни. При загрузке будет понятная ошибка.

### Квантизации весов (CPU и Metal)

| Группа | Типы |
| :--- | :--- |
| Float | `F32`, `F16`, `BF16` |
| Классические блоки | `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` |
| K-кванты | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` |
| I-кванты | `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` |
| Microscaling | `MXFP4` |

Всего 20 типов тензоров. Кодовые таблицы и таблицы знаков побитово совпадают с `ggml`. CPU-ядра: ARM NEON (+DOTPROD), x86 AVX2 (+FMA/F16C), скалярный путь. Неподдерживаемые типы (`IQ1_S`, `IQ1_M`, `IQ2_S`, `TQ1_0`, `TQ2_0`) дают явную ошибку `Unsupported GGUF tensor quantization`.

### Чат-шаблоны

| Шаблон | Как определяется | Типичные модели |
| :--- | :--- | :--- |
| `CHATML` | `<\|im_start\|>` | Qwen2/2.5/3, Qwen-MoE, OLMoE |
| `LLAMA3` | `<\|start_header_id\|>` / `<\|eot_id\|>` | Llama 3.x |
| `GEMMA` | `<start_of_turn>` | Gemma 1/2/3 |
| `MISTRAL` | `[INST]` | Mistral, Mixtral |
| `GENERIC` | запасной вариант | остальные |

`offram run --raw "<prompt>"` отправляет промпт без шаблона (несовместимо с `--system`).

### Алиасы каталога

| Алиас | Модель |
| :--- | :--- |
| `qwen3:4b`, `qwen3:8b` | Qwen3 dense |
| `qwen3:30b-a3b` | Qwen3-MoE 30B (3B активных) |
| `mixtral:8x7b` | Mixtral 8x7B |
| `gemma3:4b` | Gemma 3 4B |
| `qwen2.5:0.5b`, `:1.5b`, `:3b`, `:7b`, `qwen2.5-coder:7b` | Qwen2.5 |
| `llama3.2:1b`, `llama3.2:3b` | Llama 3.2 |

Также принимаются `hf://org/repo/path/file.gguf`, прямые ссылки `https://...gguf` и любой локальный путь к `.gguf`.

---

## Бенчмарки

### Прямой пейджинг на NVMe, 32K

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/benchmarks-32k-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/benchmarks-32k-light.svg">
    <img alt="Графики бенчмарка 32K: задержка декодирования и объём RAM под KV" src="assets/readme/benchmarks-32k-light.svg" width="960">
  </picture>
</p>

Замер на пуле `32K` Linux `x86_64` (`AVX2`, Dual `io_uring + O_DIRECT`) с прямым доступом к NVMe (`Qwen2.5-3B-Instruct Q4_0`, `36` слоёв, `GQA 16:2`, `head_dim = 128`, архив `INT8` на `576.0 MiB`, разовая запись `650.8 MiB`, `K = 32` страницы/слой):

| Метрика | База | OffRAM | Разница |
| :--- | :--- | :--- | :--- |
| **Задержка декодирования (`p50`)** | `546.7 ms/tok` (холодный `OS mmap`) | **`48.1 ms/tok`** | **в `11.37` раза быстрее** (потолок RAM `46.3 ms`, `+3.80%`) |
| **KV в RAM** | `1,152.0 MiB` (полный KV в `FP16`) | **`76.88 MiB`** (`76.9 MiB`) | **`-93.3%` RAM** |
| **Простой на NVMe I/O** | page fault ОС | **`0.05%`** | асинхронный DMA с опережением на 2 слоя (`[PASS] 7942-OMEGA`) |

### Скорость на коротком контексте против `llama.cpp` (Apple M2 Max)

Чистый последовательный замер на холодном Apple M2 Max (`Metal`, `-ngl 99`, веса без копирования) скриптом [`scripts/verify_oracle_macos.py`](scripts/verify_oracle_macos.py) (`--bench-long`, `22/22 EXACT` по жадной генерации против `llama-completion` на 7 синтетических архитектурах CPU/Metal и 4 реальных моделях). Одиночные прогоны на ноутбуке шумят в пределах `±10%` из-за термотроттлинга. Пока веса и весь FP16/Q8 KV свободно помещаются в VRAM (`<= 8K`), чистый in-VRAM `llama.cpp` быстрее на фазе prefill; OffRAM раскрывается за порогом нехватки памяти на `32K–128K+`.

| Модель | Промпт | Prefill: OffRAM / `llama.cpp` | Decode: OffRAM / `llama.cpp` | Паритет |
| :--- | :--- | :---: | :---: | :---: |
| `qwen3-4b-q4_0` | короткий | `302.0` / `388.7 tok/s` (`77.7%`) | `98.0` / `103.1 tok/s` (`95.1%`) | `EXACT` |
| `qwen3-4b-q4_0` | `~301` ток. | `709.6` / `977.3 tok/s` (`72.6%`) | `91.5` / `97.8 tok/s` (`93.5%`) | `EXACT` |
| `qwen2.5-3b-instruct-q4_0` | короткий | `309.4` / `403.9 tok/s` (`76.6%`) | `120.8` / `126.4 tok/s` (`95.6%`) | `EXACT` |
| `qwen2.5-3b-instruct-q4_0` | `~301` ток. | `923.6` / `1252.6 tok/s` (`73.7%`) | `113.5` / `123.5 tok/s` (`92.0%`) | `EXACT` |
| `qwen2.5-7b-instruct-1m-q4_0` | короткий | `172.4` / `229.1 tok/s` (`75.3%`) | `63.8` / `70.6 tok/s` (`90.3%`) | `EXACT` |
| `qwen2.5-7b-instruct-1m-q4_0` | `~301` ток. | `436.5` / `574.8 tok/s` (`75.9%`) | `61.5` / `68.6 tok/s` (`89.7%`) | `EXACT` |
| `olmoe-1b-7b-0924-instruct-q4_k_m` | короткий | `546.0` / `684.6 tok/s` (`79.8%`) | `216.1` / `221.2 tok/s` (`97.7%`) | `EXACT` |
| `olmoe-1b-7b-0924-instruct-q4_k_m` | `~301` ток. | `1805.7` / `2452.2 tok/s` (`73.6%`) | `196.9` / `217.0 tok/s` (`90.8%`) | `EXACT` |

Полные графики, методика и сравнения на длинных контекстах опубликованы на **[offram.io](https://offram.io)**.

---

## Как это работает

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/readme/architecture-light.svg">
    <img alt="Схема OffRAM с опережением на 2 слоя" src="assets/readme/architecture-light.svg" width="960">
  </picture>
</p>

1. **Холодный архив на NVMe страницами `4 KiB` (без read amplification):** старый контекст квантуется в `INT8` и упаковывается в страницы по `4096` байт (`2048 B` ключей + `2048 B` значений), выровненные по физическим блокам NVMe (`.offram`, старые `.bvkv` читаются). Подходит любой `n_kv_heads * head_dim` до `2048`; модели с MLA хранят сжатый латент `[c_kv | k_pe]`.
2. **Минимум RAM:** в памяти только плоский индекс границ страниц `Min-Max`, страницы attention sink, горячее кольцо свежих токенов и буфер предвыборки на 3 слота.
3. **Прямой DMA с опережением на 2 слоя:** пока считается слой `L`, OffRAM оценивает страницы для слоя `L + 2` и асинхронно читает top-K (`Linux io_uring + O_DIRECT`, `macOS F_NOCACHE`, `Windows IoRing / FILE_FLAG_NO_BUFFERING`).
4. **Холодный сброс для sliding window:** на SWA-слоях холодные страницы вне окна не читаются вообще (ноль I/O на SSD), маска токенов точная на CPU и Metal.
5. **Нативные вычисления:** Apple Silicon `Metal` (веса без копирования, тайловый GEMM для prefill, split-KV для декодирования, групповой GEMM для MoE, ядра MLA) и CPU SIMD (`AVX2 + F16C`, `ARM NEON`).

Подробно: **[docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md)** ([English](docs/ARCHITECTURE.md)).

---

## Локальный API-сервер

```bash
offram serve -m qwen3:4b --host 127.0.0.1 --port 11435
offram ps
```

Работает с OpenAI SDK, Cursor, Continue, Cline, OpenWebUI (`--cors-origin http://localhost:3000`), Claude Code (`POST /v1/messages`) и клиентами Ollama (`/api/*`). Community обслуживает один запрос за раз (`concurrency = 1`), остальные ждут в очереди.

| Эндпоинт | Формат | Назначение |
| :--- | :--- | :--- |
| `POST /v1/chat/completions` | OpenAI Chat (JSON + SSE) | Чат, `tools`/`tool_choice`/`tool_calls`, `timings`. |
| `POST /v1/messages` | Anthropic Messages (JSON + SSE) | Messages API с `system`, `tool_use`, `tool_result`, `stop_sequences`. |
| `POST /v1/completions` | OpenAI / `llama-server` Text | Текстовые completions с сэмплингом и `timings`. |
| `POST /api/chat` · `/api/generate` | Нативный API Ollama (NDJSON) | Потоковая (по умолчанию) или синхронная генерация. |
| `GET /v1/models` · `/api/tags` | Список моделей | Локальные GGUF. |
| `GET /health` · `/api/ps` · `/props` · `/slots` | Телеметрия | Редакция, бэкенд, RAM/NVMe, hit rate, `tok/s`, TBW. |

> **Безопасность:** `offram serve` по умолчанию слушает `127.0.0.1` без TLS. Для доступа по сети включите `--api-key-file <path>` (или `OFFRAM_API_KEY_FILE` / `OFFRAM_API_KEY`) за обратным прокси с TLS. См. **[SECURITY.ru.md](SECURITY.ru.md)**.

### Основные команды CLI

| Команда | Действие |
| :--- | :--- |
| `offram doctor` | Проверка ОС, SIMD, Metal, бэкенда I/O, защиты диска и локальных моделей. |
| `offram pull <alias\|hf://\|https://>` | Скачать GGUF (`--local` сохраняет в `./models/`). |
| `offram list` (`ls`) / `show` / `rm` | Управление локальными моделями. |
| `offram run <model> [prompt]` | Разовый запрос или интерактивный REPL (`--raw` без чат-шаблона). |
| `offram serve -m <model>` / `offram ps` | Запуск и просмотр локального HTTP-сервера. |
| `offram storage [status\|setup\|set\|clean]` | Диск/RAM для кэша, квота, очистка сирот. |
| `offram config [show\|path\|get\|set\|reset]` | Просмотр и изменение `~/.offram/config.json`. |

Инструменты разработчика: `offram-probe` (проверка железа и I/O), `offram-predict` (полнота предиктора страниц и NIAH), `offram-bench` (сквозной конвейер пейджинга), `offram-test` (юнит-тесты и проверка паритета).

### Защита ресурса SSD (`TBW Safety`)

- **Лимит на сессию:** `max_session_tbw_gb = 16` (`16 GiB` в CLI/сервере `offram`, `4 GiB` в автономных `offram-bench`/`offram-probe`; при превышении `SessionWriteLimitError`; `0` означает явный безлимит).
- **Квота и резерв:** кэш `.offram` ограничен `max_ssd_gb` и оставляет `min_free_gb = 5 GiB` за счёт переиспользования слотов.
- **Защита внутреннего SSD macOS:** запись на `/` по умолчанию заблокирована (`mem://`, `0 B` записано), пока вы явно не включите `--allow-internal-ssd` или `offram storage setup` / `set`.

---

## Community и Pro

| | OffRAM Community (`AGPL-3.0`) | OffRAM Pro (коммерческая, [offram.io](https://offram.io)) |
| :--- | :--- | :--- |
| Прямой пейджинг KV на NVMe по `4 KiB`, опережение на 2 слоя, SWA cold spill | Есть | Есть |
| Все архитектуры, MoE, DeepSeek MLA, 20 квантизаций, Metal + CPU SIMD | Есть | Есть |
| API-сервер OpenAI / Anthropic / Ollama | Есть (`concurrency = 1`) | Есть |
| Continuous batching и общий CoW-префикс для мультиагентов | — | Есть (`concurrency = 8+`) |
| Сжатие KV для рассуждений (`--reasoning`) | — | Есть |
| Проверяемое доказательство инференса (`"verifiable": true`) | — | Есть |
| Корпоративная лицензия и поддержка | `AGPL-3.0-only` | Коммерческая лицензия без копилефта + прямая поддержка |

Pro-флаги в Community возвращают понятную ошибку со ссылкой на [offram.io](https://offram.io): `--reasoning` и `-np N > 1` в CLI, `"verifiable": true` как HTTP `400`.

---

## Документация

- Быстрый старт: [QUICKSTART.ru.md](QUICKSTART.ru.md) · [QUICKSTART.md](QUICKSTART.md)
- Архитектура: [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Безопасность: [SECURITY.ru.md](SECURITY.ru.md) · [SECURITY.md](SECURITY.md)
- Участие: [CONTRIBUTING.ru.md](CONTRIBUTING.ru.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CLA.md](CLA.md)
- Изменения: [CHANGELOG.ru.md](CHANGELOG.ru.md) · [CHANGELOG.md](CHANGELOG.md)

## Лицензия (двойное лицензирование)

Copyright (C) 2026 OffRAM Contributors.

- **OffRAM Community** (этот репозиторий) распространяется под **AGPL-3.0-only**. См. [LICENSE](LICENSE).
- **Коммерческая лицензия** без обязательств AGPL (**OffRAM Pro**) доступна на **[offram.io](https://offram.io)**.
- Вклады принимаются по [Contributor License Agreement](CLA.md), чтобы двойное лицензирование оставалось возможным.
