<p align="center">
  <a href="ARCHITECTURE.md">English</a> · <strong>Русский</strong>
</p>

# Архитектура OffRAM

Документ описывает архитектуру open-source **OffRAM Community**: прямую подкачку `4 KiB`-страниц KV-кэша с NVMe SSD, предсказание на `2` слоя вперёд (`2-Layer Lookahead`), единый CLI/HTTP-рантайм и карту исходных файлов в `src/`.

Возможности коммерческой версии **OffRAM Pro** и бенчмарки доступны на **[https://offram.io](https://offram.io)**.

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
1. Векторы ключей и значений собираются батчами по `T = floor(2048 / kv_dim)` токенов, где `kv_dim = n_kv_heads * head_dim` может быть любым в `[1, 2048]` (свободный хвост страницы заполняется нулями). Для моделей DeepSeek MLA отдельная раскладка хранит сжатый латент `[c_kv | k_pe]` вместо полных голов K/V.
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

### Фаза 4b: холодный сброс для sliding window
Каждая холодная страница хранит позицию первого токена (`LayerPageIndex::page_start_pos`). На SWA-слоях (Mistral, чётные слои Gemma 2, локальные слои Gemma 3) страницы, закончившиеся раньше `cur_pos - window`, отбрасываются до предсказания и не читаются с SSD. После оборота кольца оставшиеся страницы в окне ранжируются по свежести (`partial_sort`), маска окна по токенам точная на CPU и Metal.

### Фаза 5: Ограниченная `O(1)` память и квота SSD
Когда `Hot Local LRU` превышает `hot_token_cap + T`, старейшие `T` токенов пакуются в `4 KiB`-страницу и записываются в `.offram`. При достижении `max_ssd_gb` (с резервом `min_free_gb = 5 GiB`) слоты переиспользуются на месте. Лимит записи на сессию по умолчанию `max_session_tbw_gb = 16` (`SessionWriteLimitError` при превышении; `0` = явный безлимит).

---

## 2. Слои рантайма и вычислительные бэкенды

1. **Каталог моделей и безопасная загрузка ([src/offram_models.hpp](../src/offram_models.hpp)):** встроенные алиасы, `hf://` и `https://`, вызов `curl` напрямую без shell (`--proto =https`), проверка GGUF magic, авто-поиск в `./models` и `~/.offram/models` (`OFFRAM_MODELS_DIR`).
2. **Сессия и серверный движок ([src/offram_engine.hpp](../src/offram_engine.hpp)):**
   - `PagedKvSession`: `4 KiB` NVMe KV-пейджинг, 2-слойный lookahead, SWA cold spill, батчевый prefill (`B=512`), асинхронный послойный конвейер CPU/Metal, опциональный `MetalLlmBackend` на Apple Silicon.
   - `ChatSession` и `ServeEngine`: однослотовый (`concurrency=1`) движок для REPL и HTTP с переиспользованием префикса внутри активного диалога.
3. **HTTP-сервер без зависимостей ([src/offram_http.hpp](../src/offram_http.hpp) / [src/offram_http.cpp](../src/offram_http.cpp)):** POSIX-сокеты / WinSock2, по умолчанию `127.0.0.1:11435`, opt-in `--cors-origin`, constant-time проверка API-ключа (`--api-key-file` / `OFFRAM_API_KEY_FILE` / `OFFRAM_API_KEY` / `--api-key`), защита от Slowloris, маршруты OpenAI + Anthropic + Ollama + `llama-server`.
4. **Кроссплатформенный прямой I/O ([src/io_backend.hpp](../src/io_backend.hpp)):**
   - Linux: нативный `<linux/io_uring.h>` + `O_DIRECT` с fallback на `LinuxPosixPreadPoolEngine` (`OFFRAM_DISABLE_IO_URING=1` или неподдерживаемые ядра).
   - Windows: динамический `IoRing` (`KernelBase.dll`) с fallback на Overlapped IOCP + `FILE_FLAG_NO_BUFFERING`.
   - macOS: `F_NOCACHE` + `pread` для внешних томов `/Volumes/...`, по умолчанию `mem://` для защиты встроенного SSD.

---

5. **Исполнение модели ([src/gguf_model.cpp](../src/gguf_model.cpp)):**
   - Dense-блоки: GQA/MQA/MHA с отдельным `head_dim`, bias в QKV, RMSNorm Q/K по головам, GEGLU или SwiGLU, post-norm после attention и FFN, soft-capping логитов, масштаб эмбеддингов `sqrt(d_model)`.
   - RoPE: раскладки NeoX (половины) и соседние пары, linear и YaRN (`beta_fast`, `beta_slow`, `ext_factor`, `log_multiplier`), `rope_freqs.weight`.
   - MoE (по слоям): softmax или sigmoid-роутер с опциональным bias, top-K, `expert_weights_norm` / `expert_weights_scale`, shared experts со скалярным sigmoid-гейтом; эксперты из 3D-тензоров или отдельных тензоров.
   - DeepSeek MLA: низкоранговые `q_a`/`q_b` (или `wq`), `kv_a_mqa`, раздельные `attn_k_b`/`attn_v_b` или слитый `attn_kv_b`, отдельный RoPE на хвосте `qk_rope`, поглощённое латентное внимание, YaRN `mscale²` в масштабе логитов.
6. **Бэкенд Metal ([src/metal_llm.mm](../src/metal_llm.mm)):** все pipeline state и zero-copy страницы весов прогреваются в `init()`; тайловый GEMM для prefill (конвейерная деквантизация, `half` в shared memory блоками 8x8, слитый SwiGLU), GEMV без сдвигов для декодирования, GQA с split-KV на декодировании и Q-тайлами `hd128` на prefill, top-K роутер на GPU с групповым GEMM для MoE (`B >= 2`) и индексным GEMV (`B = 1`), ядра MLA с однопроходным online softmax. Веса без копирования, если смещения в GGUF выровнены на 4 байта, иначе копируются в буферы с выравниванием 256 байт.

### Квантизации весов

`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `MXFP4` на CPU (NEON / AVX2 / скалярно) и Metal. Кодовые таблицы побитово совпадают с `ggml`.

---

## 3. Карта исходного кода (`src/`)

| Файл | Назначение |
| :--- | :--- |
| `src/offram_cli.cpp` | Точка входа CLI (`pull`, `list`/`ls`, `show`, `ps`, `rm`, `run`, `serve`, `storage`, `config`, `doctor`) и интерактивный REPL. |
| `src/offram_config.hpp` | Конфиг `~/.offram/config.json` (`OFFRAM_CONFIG_PATH`), поиск дисков, расчёт квоты, очистка осиротевших `.offram`. |
| `src/offram_edition.hpp` | Константы редакции, бренда и версии (`0.3.0`, `Community`, `concurrency=1`, SPDX). |
| `src/offram_models.hpp` | Каталог алиасов, парсинг `hf://`/`https://`, безопасная загрузка через `curl`, поиск GGUF. |
| `src/offram_engine.hpp` | `PagedKvSession`, `ChatSession` и однослотовый `ServeEngine`. |
| `src/offram_http.hpp` / `.cpp` | Кроссплатформенный HTTP/1.1 + SSE/NDJSON сервер и хендлеры OpenAI/Anthropic/Ollama. |
| `src/offram_json.hpp` | Автономный RFC 8259 JSON-парсер (лимиты глубины/узлов, суррогаты UTF-16) и эскейпер. |
| `src/kv_page.hpp` | `KvPage4K`, динамическая геометрия `KvPageLayout`, `LayerPageIndex`, SIMD `Min-Max` и `Page-Outer` Top-K предиктор. |
| `src/gguf_model.hpp` / `.cpp` | Безопасный `mmap` загрузчик GGUF, BPE-токенизатор + потоковый UTF-8 декодер, чат-шаблоны, RoPE, SIMD-ядра матриц. |
| `src/gguf_quants_extra.hpp` | Дополнительные квантизации (`Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q5_K`, I-кванты, `BF16`, `MXFP4`) с путями NEON / AVX2 / скалярным. |
| `src/offram_parallel.hpp` | Кроссплатформенный помощник параллельных циклов (`OpenMP`, `dispatch_apply_f`, `std::thread`). |
| `src/metal_llm.hpp` / `.mm` | Бэкенд GPU `Metal` для Apple Silicon (GEMM/GEMV, GQA, ядра MoE и MLA). Отключается через `OFFRAM_NO_METAL=1`. |
| `src/gpu_backend.hpp` / `src/gpu_metal.mm` / `src/compute_xplat.cpp` | Аппаратный зонд для `offram doctor`. |
| `src/io_backend.hpp` / `src/io_common.cpp` | Интерфейс `KvIoEngine`, `DirectPageWriter`, `ReadOnlyFileMapping`, `mem://` движок, защита ресурса SSD. |
| `src/io_linux_uring.cpp` | Linux `io_uring + O_DIRECT` и POSIX `pread` fallback. |
| `src/io_windows.cpp` | Windows `IoRing` и Overlapped IOCP `FILE_FLAG_NO_BUFFERING`. |
| `src/io_macos.cpp` | macOS `F_NOCACHE` + `pread`. |
| `src/main.cpp` | `offram-probe`: проверка железа, SIMD и прямого I/O. |
| `src/bench_predictor.cpp` | `offram-predict`: полнота предиктора страниц, масса внимания, NIAH. |
| `src/bench_pipeline.cpp` | `offram-bench`: сквозной бенчмарк пейджинга на реальном пуле `.offram`. |
| `src/unit_tests.cpp` | Модульные, паритетные и интеграционные тесты (`offram-test`, `make check` / `ctest`). |
| `scripts/verify_oracle_macos.py` | Оракул токен в токен против `llama.cpp` (`llama-completion`) на синтетических и реальных GGUF, CPU и Metal. |

---

Другие документы: [README.ru.md](../README.ru.md) · [QUICKSTART.ru.md](../QUICKSTART.ru.md) · [SECURITY.ru.md](../SECURITY.ru.md)
