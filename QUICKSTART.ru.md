<p align="center">
  <a href="QUICKSTART.md">English</a> · <strong>Русский</strong>
</p>

# Быстрый старт OffRAM

Запускайте локальные GGUF-модели с **двухслойной опережающей подкачкой KV-кэша с NVMe SSD** в привычном стиле `ollama` и `llama.cpp`.

## 1. Установка

Готовый релиз (Linux / macOS; на x86_64 включён `AVX2`):

```bash
curl -fsSL https://raw.githubusercontent.com/offram-org/offram/main/scripts/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
offram doctor
```

Или сборка из исходников (ставит `build/bin/offram` в `~/.local/bin/offram`, без `sudo`):

```bash
make install
export PATH="$HOME/.local/bin:$PATH"
offram doctor
```

## 2. Модели (`pull`, `list`, `show`, `rm`)

Встроенные алиасы: `qwen3` (`:4b`, `:8b`, `:30b-a3b`), `mixtral:8x7b`, `gemma3:4b`, `qwen2.5` (`:0.5b`, `:1.5b`, `:3b`, `:7b`), `qwen2.5-coder` (`:7b`), `llama3.2` (`:1b`, `:3b`). Также можно передать `hf://org/repo/path/file.gguf` или прямую ссылку `https://...gguf`. Поддерживаемые архитектуры и квантизации: см. [README](README.ru.md#поддерживаемые-модели).

```bash
offram pull qwen2.5:3b           # сохраняет в ~/.offram/models/ (--local -> ./models/)
offram list                      # алиас: ls
offram show qwen2.5:3b
offram rm qwen2.5:3b             # алиасы: remove, delete
```

`offram run` и `offram serve` автоматически скачивают отсутствующую модель по алиасу или адресу `hf://`/`https://`.

## 3. Чат и одиночный запуск (`offram run`)

```bash
# Мгновенный запуск без блокирующих вопросов (auto-pull Qwen3-4B; --in-memory пропускает мастер SSD)
offram run qwen3:4b --in-memory

# Интерактивный REPL с выбором SSD/квоты на первом запуске
offram run qwen3:4b

# Одиночный запрос в стиле llama-cli
offram -m qwen3:4b -p "Назови столицу Франции одним словом." -n 32 --temp 0 --in-memory

# Через pipe
echo "Объясни io_uring в 3 коротких пунктах." | offram run qwen2.5:3b --in-memory
offram run --raw qwen2.5:3b "Столица Франции это" --in-memory   # без чат-шаблона
```

Команды REPL: `/?` / `/help`, многострочные блоки `"""`, `Ctrl+C` (прерывает ответ без выхода), `/set system|temperature|num_ctx|verbose`, `/show`, `/stats`, `/clear`, `/bye` (`/exit`, `/quit`, `Ctrl+D`).

## 4. Хранилище холодного KV-кэша и конфиг (`~/.offram/config.json`)

- **Первый запуск:** интерактивный мастер находит внешние SSD, `RAM only (mem://)` или встроенный SSD (с предупреждением об износе на macOS). Рекомендуемая квота — `10%` свободного места (`4..32 GiB`), резерв `min_free_gb = 5 GiB`. Скрипты (`!isatty`) не блокируются.
- **Безопасность macOS:** запись на встроенный SSD `/` заблокирована по умолчанию (`mem://`, `0 Б` записи), включается только через `--allow-internal-ssd` или `offram storage setup` / `set`.

```bash
offram storage                                              # статус, место, квота
offram storage setup                                        # интерактивный мастер
offram storage set --dir /path/to/ssd/offram-cache --max-gb 24
offram storage set --ram                                    # только RAM (0 записи на диск)
offram storage clean                                        # удалить осиротевшие .offram

offram config                                               # показать ~/.offram/config.json
offram config set ctx_tokens 16384 temperature 0.3
offram config reset
```

## 5. HTTP-сервер (`offram serve` + `offram ps`)

Один сервер на `http://127.0.0.1:11435` (переопределяется `--host`, `--port` или `OFFRAM_HOST`) понимает OpenAI, Anthropic, Ollama и `llama-server` маршруты:

```bash
offram serve -m qwen2.5:3b
offram ps
```

```bash
# OpenAI потоковый чат
curl -N http://127.0.0.1:11435/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5:3b","stream":true,"messages":[{"role":"user","content":"Привет!"}]}'

# Нативный Ollama API
curl http://127.0.0.1:11435/api/chat \
  -d '{"model":"qwen2.5:3b","stream":false,"messages":[{"role":"user","content":"Привет!"}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="offram")
resp = client.chat.completions.create(
    model="qwen2.5:3b",
    messages=[{"role": "user", "content": "Привет!"}],
)
print(resp.choices[0].message.content)
```

Для браузерных UI (например, OpenWebUI) передайте `--cors-origin http://localhost:3000`.

### Защита при доступе вне localhost

```bash
printf '%s\n' 'long-random-secret' > ~/.offram/api.key
chmod 600 ~/.offram/api.key
offram serve -m qwen2.5:3b --host 0.0.0.0 --api-key-file ~/.offram/api.key
```

Клиенты передают `Authorization: Bearer <key>` или `x-api-key: <key>`. `GET /health` и `OPTIONS` остаются открытыми. Встроенного TLS нет — ставьте Caddy/nginx перед OffRAM для сетевого доступа.

---

Нужны continuous batching для мультиагентов, сжатие KV для рассуждений, проверяемый инференс, коммерческая лицензия или поддержка? Смотрите **OffRAM Pro** на **[https://offram.io](https://offram.io)**.
