<p align="center">
  <a href="ARCHITECTURE.md">English</a> · <strong>Русский</strong>
</p>

# Архитектура OffRAM

Документ описывает архитектуру open-source **OffRAM Community**: прямую подкачку `4 KiB`-страниц KV-кэша с NVMe SSD, предсказание на `2` слоя вперёд (`2-Layer Lookahead`), единый CLI/HTTP-рантайм и карту исходных файлов в `src/`.

Возможности коммерческой версии **OffRAM Pro** и бенчмарки доступны на **[https://offram.org](https://offram.org)**.

---

## 1. Базовый конвейер: 2-Layer Lookahead NVMe KV Paging

```mermaid
flowchart TD
    A["1. Длинный входной контекст"] --> B["2. Квантование в страницы 4096 Б + границы [k_min, k_max]"]
    B -->|"Холодные страницы"| C["NVMe SSD: прямая запись в .offram"]
    B -->|"Компактный индекс"| D["RAM: плоский массив k_minmax + Hot Sink / Hot LRU"]
    D --> E["3. Счёт слоя L -> Предиктор оценивает Q_hat для слоя L+2"]
    E --> F["4. Два асинхронных кольца DMA читают Top-K страниц для L+2"]
    C ==> F
    F --> G["5. Слой L+2 берёт готовые страницы из RAM-слота"]
    G -->|"Новые токены превысили лимит Hot LRU"| H["Упаковка и выгрузка старой 4 KiB страницы на SSD (O(1) RAM)"]
```

### Фаза 1: Упаковка в `4 KiB` страницы и `Min-Max` индекс
Во время prefill:
1. Векторы ключей и значений собираются батчами по `T = 2048 / (n_kv_heads * head_dim)` токенов.
2. Каждый батч симметрично квантуется в `INT8` (`[-127, +127]`) на KV-голову и укладывается ровно в **`4096` байт** (`KvPage4K` в [src/kv_page.hpp](../src/kv_page.hpp)) — размер одного физического блока NVMe (zero read amplification).
3. Покоординатные рамки `[k_min, k_max]` хранятся непрерывно в `LayerPageIndex::k_minmax` в RAM, чтобы аппаратный префетчер CPU читал линейный поток.
4. Полные `4 KiB`-страницы однократно записываются прямым I/O в `.offram` на SSD (устаревшие `.bvkv` поддерживаются на чтение). В RAM остаются:
   - первые `4` страницы (`Attention Sinks`);
   - свежий хвост (`Hot Local LRU`);
   - компактный индекс `k_minmax` и масштабы `scale_k` / `scale_v`.

### Фаза 2: Предсказание на 2 слоя вперёд
Остаточные связи делают скрытые состояния гладкими между соседними слоями (`h_{L+2} = h_L + delta_L + delta_{L+1}`). Наивно использовать запрос текущего слоя `Q_L` нельзя, так как матрицы `W_q^(L)` и `W_q^(L+2)` по-разному поворачивают пространство.

Поэтому на слое `L` OffRAM проецирует `h_L` через RMSNorm и матрицу запросов **будущего слоя `L + 2`**, применяет RoPE и оценивает рамки `[k_min, k_max]` всех холодных страниц SIMD-ядром (`AVX2` / `ARM NEON`, `score_minmax_box_precomp_simd` в [src/kv_page.hpp](../src/kv_page.hpp)). L1 Top-K отбирает лучшие страницы по всем головам внимания и сортирует их по возрастанию LBA.

### Фаза 3: Два асинхронных кольца и 3-слотовый буфер
- **2 независимых кольца I/O:** `Ring 0` для чётных слоёв, `Ring 1` для нечётных.
- **3 выровненных слота в RAM:** пока считается слой `L` из `Slot (L mod 3)`, прямой DMA параллельно загружает страницы в `Slot ((L + 1) mod 3)` и `Slot ((L + 2) mod 3)`.

### Фаза 4: Разреженное внимание
Перед расчётом внимания слоя `L` вызывается `rings[L % 2]->wait_batch()`, и GQA-внимание считает Softmax по:
1. `Hot Attention Sinks` (в RAM);
2. `Top-K` подкачанным холодным страницам из `Slot (L mod 3)`;
3. `Hot Local LRU` (свежие токены в RAM).

### Фаза 5: Ограниченная `O(1)` память и квота SSD
Когда `Hot Local LRU` превышает `hot_token_cap + T`, старейшие `T` токенов пакуются в `4 KiB`-страницу и записываются в `.offram`. При достижении `max_ssd_gb` (с резервом `min_free_gb = 5 GiB`) слоты переиспользуются на месте. Лимит записи на сессию по умолчанию `max_session_tbw_gb = 16` (`SessionWriteLimitError` при превышении; `0` = явный безлимит).

---

## 2. Слои рантайма и вычислительные бэкенды

1. **Каталог моделей и безопасная загрузка ([src/offram_models.hpp](../src/offram_models.hpp)):** встроенные алиасы, `hf://` и `https://`, вызов `curl` напрямую без shell (`--proto =https`), проверка GGUF magic, авто-поиск в `./models` и `~/.offram/models` (`OFFRAM_MODELS_DIR`).
2. **Сессия и серверный движок ([src/offram_engine.hpp](../src/offram_engine.hpp)):**
   - `PagedKvSession`: `4 KiB` NVMe KV-пейджинг, 2-слойный lookahead, батчевый prefill (`B=64`), опциональный `MetalLlmBackend` на Apple Silicon.
   - `ChatSession` и `ServeEngine`: однослотовый (`concurrency=1`) движок для REPL и HTTP с переиспользованием префикса внутри активного диалога.
3. **HTTP-сервер без зависимостей ([src/offram_http.hpp](../src/offram_http.hpp) / [src/offram_http.cpp](../src/offram_http.cpp)):** POSIX-сокеты / WinSock2, по умолчанию `127.0.0.1:11435`, opt-in `--cors-origin`, constant-time проверка API-ключа (`--api-key-file` / `OFFRAM_API_KEY_FILE` / `OFFRAM_API_KEY` / `--api-key`), защита от Slowloris, маршруты OpenAI + Anthropic + Ollama + `llama-server`.
4. **Кроссплатформенный прямой I/O ([src/io_backend.hpp](../src/io_backend.hpp)):**
   - Linux: нативный `<linux/io_uring.h>` + `O_DIRECT` с fallback на `LinuxPosixPreadPoolEngine` (`OFFRAM_DISABLE_IO_URING=1` или неподдерживаемые ядра).
   - Windows: динамический `IoRing` (`KernelBase.dll`) с fallback на Overlapped IOCP + `FILE_FLAG_NO_BUFFERING`.
   - macOS: `F_NOCACHE` + `pread` для внешних томов `/Volumes/...`, по умолчанию `mem://` для защиты встроенного SSD.

---

## 3. Карта исходного кода (`src/`)

| Файл | Назначение |
| :--- | :--- |
| `src/offram_cli.cpp` | Точка входа CLI (`pull`, `list`/`ls`, `show`, `ps`, `rm`, `run`, `serve`, `storage`, `config`, `doctor`) и интерактивный REPL. |
| `src/offram_config.hpp` | Конфиг `~/.offram/config.json` (`OFFRAM_CONFIG_PATH`), поиск дисков, расчёт квоты, очистка осиротевших `.offram`. |
| `src/offram_edition.hpp` | Константы редакции, бренда и версии (`0.1.0`, `Community`, `concurrency=1`, SPDX). |
| `src/offram_models.hpp` | Каталог алиасов, парсинг `hf://`/`https://`, безопасная загрузка через `curl`, поиск GGUF. |
| `src/offram_engine.hpp` | `PagedKvSession`, `ChatSession` и однослотовый `ServeEngine`. |
| `src/offram_http.hpp` / `.cpp` | Кроссплатформенный HTTP/1.1 + SSE/NDJSON сервер и хендлеры OpenAI/Anthropic/Ollama. |
| `src/offram_json.hpp` | Автономный RFC 8259 JSON-парсер (лимиты глубины/узлов, суррогаты UTF-16) и эскейпер. |
| `src/kv_page.hpp` | `KvPage4K`, динамическая геометрия `KvPageLayout`, `LayerPageIndex`, SIMD `Min-Max` и `Page-Outer` Top-K предиктор. |
| `src/gguf_model.hpp` / `.cpp` | Безопасный `mmap` загрузчик GGUF, BPE-токенизатор + потоковый UTF-8 декодер, чат-шаблоны, RoPE, SIMD-ядра матриц. |
| `src/gguf_quants_extra.hpp` | Дополнительные квантизации (`Q3_K`, `Q5_K`, `IQ4_NL`, `IQ4_XS`). |
| `src/offram_parallel.hpp` | Кроссплатформенный помощник параллельных циклов (`OpenMP`, `dispatch_apply_f`, `std::thread`). |
| `src/metal_llm.hpp` / `.mm` | Бэкенд GPU `Metal` для Apple Silicon (zero-copy веса, батчевый prefill, split-KV внимание). |
| `src/gpu_backend.hpp` / `src/gpu_metal.mm` / `src/compute_xplat.cpp` | Аппаратный зонд для `offram doctor`. |
| `src/io_backend.hpp` / `src/io_common.cpp` | Интерфейс `KvIoEngine`, `DirectPageWriter`, `ReadOnlyFileMapping`, `mem://` движок, защита ресурса SSD. |
| `src/io_linux_uring.cpp` | Linux `io_uring + O_DIRECT` и POSIX `pread` fallback. |
| `src/io_windows.cpp` | Windows `IoRing` и Overlapped IOCP `FILE_FLAG_NO_BUFFERING`. |
| `src/io_macos.cpp` | macOS `F_NOCACHE` + `pread`. |
| `src/unit_tests.cpp` | Модульные и интеграционные тесты (`offram-test`, `make check` / `ctest`). |

---

Другие документы: [README.ru.md](../README.ru.md) · [QUICKSTART.ru.md](../QUICKSTART.ru.md) · [SECURITY.ru.md](../SECURITY.ru.md)
