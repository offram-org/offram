<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logos/full-horizontal/logo-full-horizontal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logos/full-horizontal/logo-full-horizontal-light.svg">
    <img alt="OffRAM" src="assets/logos/full-horizontal/logo-full-horizontal-light.svg" width="340">
  </picture>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>Русский</strong>
</p>

# OffRAM (`https://offram.org`)

**Запускайте локальные LLM с длинным контекстом на обычных ноутбуках и рабочих станциях — ноль внешних зависимостей, прямая подкачка KV-кэша с NVMe SSD и API в стиле OpenAI / Anthropic / Ollama.**

OffRAM Community — автономный C++20-рантайм на базе **двухслойной опережающей подкачки `4 KiB`-страниц KV-кэша с NVMe SSD**. Когда диалог или документ перестаёт помещаться в свободную RAM/VRAM, OffRAM заранее подтягивает только нужные страницы в обход кэша ОС, вместо того чтобы упираться в своп или `mmap`.

> **Нужно просто запустить модель за 30 секунд?** Откройте **[QUICKSTART.ru.md](QUICKSTART.ru.md)** ([English version](QUICKSTART.md)).

---

## Зачем нужен OffRAM

На длинном контексте локальный инференс упирается не в веса модели, а в **KV-кэш**: он съедает оперативную память и вынуждает либо покупать дорогое железо, либо терпеть зависания на системном свопе.

OffRAM решает это компактным нативным ядром:
1. **Холодный архив `4 KiB` на NVMe SSD (zero read amplification):** старый контекст квантуется в `INT8` и пакуется в страницы ровно по `4096` байт (`2048 Б Keys + 2048 Б Values`), выровненные под физический блок NVMe (`.offram`, с чтением старых `.bvkv`).
2. **Компактный индекс в RAM:** в оперативной памяти остаются только плоский `Min-Max` индекс границ страниц и горячее окно (`Hot Sink + Hot LRU`).
3. **Предсказание на 2 слоя вперёд:** пока считается слой `L`, OffRAM выбирает страницы для слоя `L + 2` и запускает асинхронный прямой DMA (`Linux io_uring + O_DIRECT`, `Windows IoRing / FILE_FLAG_NO_BUFFERING`, `macOS F_NOCACHE`), скрывая чтение за вычислениями.
4. **Нативное ускорение вычислений:** GPU `Metal` на Apple Silicon (zero-copy Unified Memory и батчевый prefill) и CPU SIMD (`AVX2 + F16C`, `ARM NEON`) без сторонних рантайм-зависимостей.

---

## Быстрый старт

### Установка готового бинарника (Linux / macOS)

Готовые архивы релизов публикуются для `linux-x86_64` (`AVX2`), `darwin-arm64` и `windows-x86_64` (`AVX2`):

```bash
curl -fsSL https://raw.githubusercontent.com/offram-org/offram/main/scripts/install.sh | sh
offram doctor
```

### Сборка из исходников

```bash
make install     # собирает build/bin/offram -> ~/.local/bin/offram (без sudo)
offram doctor
```

Поддерживается и CMake:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Загрузка и запуск модели

```bash
offram pull qwen2.5:3b
offram run qwen2.5:3b
```

Поддерживаются алиасы `qwen2.5` (`:0.5b`, `:1.5b`, `:3b`, `:7b`), `qwen2.5-coder` (`:7b`), `llama3.2` (`:1b`, `:3b`), адреса `hf://org/repo/path/file.gguf` и прямые `https://...gguf`. Любой `.gguf` в `./models/` или `~/.offram/models/` подхватывается автоматически.

### Запуск HTTP-сервера

```bash
offram serve -m qwen2.5:3b --host 127.0.0.1 --port 11435
offram ps
```

Совместим с OpenAI SDK, Cursor, Continue, Cline, OpenWebUI (`--cors-origin http://localhost:3000`), Claude Code (`POST /v1/messages`) и клиентами Ollama (`/api/*`).

---

## OffRAM Community и OffRAM Pro

**OffRAM Community** (этот open-source репозиторий под `AGPL-3.0-only`) даёт индивидуальным разработчикам всё необходимое для запуска GGUF-моделей с длинным контекстом локально на ноутбуках и рабочих станциях с минимальным потреблением RAM и прямой подкачкой KV-кэша с NVMe.

**OffRAM Pro** ([`https://offram.org`](https://offram.org)) создан для **команд, продакшен-серверов, мультиагентных продуктов и бизнеса**, когда одиночной локальной обработки запросов уже недостаточно:

- **Высокопроизводительный параллельный инференс:** обслуживайте множество пользователей и параллельных агентных потоков одновременно на том же железе вместо очереди из одного запроса за раз.
- **Глубокие многошаговые задачи при минимуме RAM:** запускайте длинные цепочки рассуждений и сложные сценарии без раздувания памяти и потери качества ответов.
- **Мгновенный старт на повторяющемся контексте:** не платите заново временем prefill за общие системные промпты, большие репозитории и повторяющиеся сессии даже после перезапуска.
- **Корпоративная надёжность, коммерческая лицензия и поддержка:** расширенные гарантии целостности выполнения, коммерческая лицензия без обязательств AGPL-копилефта и прямая инженерная поддержка.

Сравнить Community и Pro, посмотреть возможности и запросить коммерческую лицензию можно на **[https://offram.org](https://offram.org)**.

---

## Бенчмарки

Полные воспроизводимые бенчмарки, конфигурации стендов, графики задержки/памяти и сравнения с другими движками публикуются на **[https://offram.org](https://offram.org)**.

---

## Обзор архитектуры

```mermaid
flowchart LR
    subgraph SSD["NVMe SSD (Холодный архив .offram)"]
        P["4 KiB INT8 страницы KV (zero read amplification)"]
    end

    subgraph IO["Прямой DMA (в обход кэша ОС)"]
        R0["Кольцо 0 (чётные слои)"]
        R1["Кольцо 1 (нечётные слои)"]
    end

    subgraph RAM["Оперативная память RAM"]
        IDX["Плоский Min-Max индекс страниц"]
        HOT["Горячее окно: Hot Sink + Hot LRU"]
        RING["Кольцевой буфер предвыборки: 3 слота"]
    end

    subgraph COMP["Вычислитель (Metal GPU / AVX2 / ARM NEON)"]
        PRED["Предиктор L+2"]
        ATTN["Слой L: внимание и FFN"]
    end

    ATTN -->|"Скрытый вектор h_L"| PRED
    IDX -->|"Границы [k_min, k_max]"| PRED
    PRED -->|"Топ-K номеров страниц для L+2"| IO
    SSD ==>|"Асинхронное прямое чтение"| IO
    IO ==>|"Слот (L+2) mod 3"| RING
    HOT --> ATTN
    RING -->|"Готовый слот L mod 3"| ATTN
```

Подробности устройства ядра: **[docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md)** ([English](docs/ARCHITECTURE.md)).

---

## HTTP-эндпоинты и основные команды CLI

| Эндпоинт | Формат | Назначение |
| :--- | :--- | :--- |
| `POST /v1/chat/completions` | OpenAI Чат (JSON + SSE) | Чат, `tools`/`tool_choice`/`tool_calls`, `timings`. |
| `POST /v1/messages` | Anthropic Messages (JSON + SSE) | Messages API с `system`, `tool_use`, `tool_result`, `stop_sequences`. |
| `POST /v1/completions` | OpenAI / `llama-server` Text | Дополнение текста, сэмплинг + `timings`. |
| `POST /api/chat` · `/api/generate` | Native Ollama API (NDJSON) | Потоковый (по умолчанию) и синхронный режимы. |
| `GET /v1/models` · `/api/tags` | Список моделей | Локальные GGUF-модели. |
| `GET /health` · `/api/ps` · `/props` · `/slots` | Телеметрия | Редакция, бэкенд, расход RAM/NVMe, hit rate, `tok/s`, TBW. |

> **Безопасность:** `offram serve` по умолчанию слушает только `127.0.0.1` и не имеет встроенного TLS. Для доступа по сети задайте `--api-key-file <path>` (или `OFFRAM_API_KEY_FILE` / `OFFRAM_API_KEY`) и поставьте перед сервером TLS reverse proxy. Подробнее: **[SECURITY.ru.md](SECURITY.ru.md)**.

### Основные команды CLI

- `offram doctor` — проверка ОС, SIMD, Metal GPU, I/O-бэкенда, защиты SSD и локальных моделей.
- `offram pull <alias|hf://|https://>` — скачать GGUF-модель (`--local` сохраняет в `./models/`).
- `offram list` (`ls`) / `show <model>` / `rm <model...>` — управление локальными моделями.
- `offram run <model> [prompt]` — одиночный запрос или интерактивный REPL (`offram -m ... -p ...`).
- `offram serve -m <model>` / `offram ps` — запуск и статус HTTP-сервера (`OFFRAM_HOST`).
- `offram storage [status|setup|set|clean]` — выбор диска/RAM, квоты и очистка осиротевших файлов.
- `offram config [show|path|get|set|reset]` — просмотр и изменение `~/.offram/config.json`.

### Защита ресурса SSD (`TBW Safety`)

- **Лимит на сессию по умолчанию:** `max_session_tbw_gb = 16` (`16 GiB`, при превышении бросается `SessionWriteLimitError` без `abort()`; `0` = явный безлимит).
- **Квота и свободный резерв:** размер кэша `.offram` ограничен `max_ssd_gb` с сохранением минимум `min_free_gb = 5 GiB` за счёт переиспользования слотов.
- **Защита внутреннего SSD macOS:** запись в `/` заблокирована по умолчанию (`mem://`, `0 Б` записи), включается только явным `--allow-internal-ssd` или через `offram storage setup` / `set`.

---

## Документация

- Быстрый старт: [QUICKSTART.ru.md](QUICKSTART.ru.md) · [QUICKSTART.md](QUICKSTART.md)
- Архитектура: [docs/ARCHITECTURE.ru.md](docs/ARCHITECTURE.ru.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Безопасность: [SECURITY.ru.md](SECURITY.ru.md) · [SECURITY.md](SECURITY.md)
- Участие в разработке: [CONTRIBUTING.ru.md](CONTRIBUTING.ru.md) · [CONTRIBUTING.md](CONTRIBUTING.md)
- История изменений: [CHANGELOG.ru.md](CHANGELOG.ru.md) · [CHANGELOG.md](CHANGELOG.md)

---

## Лицензия

Copyright (C) 2026 OffRAM Contributors. OffRAM Community распространяется под лицензией **AGPL-3.0-only**. См. [LICENSE](LICENSE).

Коммерческая лицензия и **OffRAM Pro** доступны на **[https://offram.org](https://offram.org)**.
