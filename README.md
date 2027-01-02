# Strata Manager: Strata + llamAmpere

## Что изменено

- Strata остаётся backend по умолчанию и сохраняет существующую реализацию запуска, профилей, refusal projection, system prompt и idle unload.
- llamAmpere запускается отдельным Docker-контейнером, которым управляет Manager через Docker Engine API.
- Общий каталог `/models` монтируется в контейнер llamAmpere только для чтения. Bind mount создаётся по `MODEL_HOST_PATH` (путь на Docker-хосте), а не по внутреннему пути `/models` из Manager-контейнера.
- Переключение доступно через `POST /engine` и панель `http://localhost:8080/manager`.
- Единый OpenAI-compatible API остаётся `http://localhost:8080/v1`.
- Встроенный Web UI llamAmpere доступен на `http://localhost:8081`.
- Выбранный движок и последняя модель сохраняются в `/data/state/strata-manager/state.json`.

## Установка / обновление

1. Распакуйте проект в каталог Manager.
2. Скопируйте `.env.example` в `.env` и укажите абсолютный `MODEL_HOST_PATH` на каталог GGUF.
3. Сохраните свои действующие значения Strata в `.env`; не заменяйте рабочий `.env` шаблоном без проверки.
4. Убедитесь, что Docker Engine и NVIDIA Container Toolkit работают на хосте.
5. Пересоберите Manager и запустите:

```bash
docker compose build --no-cache strata-manager
docker compose up -d
```

Manager использует `/var/run/docker.sock` для создания/остановки inference-контейнера. Доступ к Docker socket фактически даёт Manager полномочия управления Docker на хосте; не публикуйте Manager в недоверенную сеть.

## Переменные llamAmpere

| Переменная | Назначение |
|---|---|
| `DEFAULT_ENGINE` | Backend при первом запуске: `strata` (по умолчанию) или `llamampere` |
| `LLAMA_ENABLED` | Разрешить запуск llamAmpere |
| `LLAMA_IMAGE` | Docker image llamAmpere |
| `LLAMA_CONTAINER_NAME` | Имя динамически создаваемого контейнера |
| `LLAMA_HOST` | DNS-имя контейнера в сети Compose; Compose задаёт `llama-engine` |
| `LLAMA_PORT` | Порт публикации на хосте (Web UI/API backend напрямую) |
| `LLAMA_PUBLISH_HOST` | Адрес публикации; по умолчанию `127.0.0.1`, чтобы не открывать backend в LAN |
| `LLAMA_CONTAINER_PORT` | Порт llama-server внутри контейнера |
| `LLAMA_DOCKER_NETWORK` | Общая Docker-сеть Manager и backend |
| `LLAMA_PRESET` | `--preset`, если задано; указывать только профиль, соответствующий конкретному GGUF |
| `LLAMA_CONTEXT_SIZE` | `-c`, если задано |
| `LLAMA_GPU_LAYERS` | `-ngl`, если задано; пустое значение оставляет авто-подбор движка |
| `LLAMA_THREADS` | `-t`, если задано |
| `LLAMA_BATCH_SIZE` | `-b`, если задано |
| `LLAMA_UBATCH_SIZE` | `-ub`, если задано |
| `LLAMA_PARALLEL` | `--parallel`, если задано |
| `LLAMA_FLASH_ATTN` | `-fa on/off/auto` |
| `LLAMA_CACHE_TYPE_K`, `LLAMA_CACHE_TYPE_V` | `-ctk`, `-ctv`, если заданы |
| `LLAMA_MMPROJ_FILE` | Явный путь к mmproj внутри `/models`; если пусто, используется единственный `*mmproj*.gguf` рядом с выбранной моделью |
| `LLAMA_SHM_SIZE` | Shared memory контейнера, по умолчанию `2g` |

Неизвестные/неподдерживаемые параметры из старого standalone-скрипта не передаются. Дополнительные произвольные CLI-флаги намеренно не принимаются автоматически.

## Управление

- Откройте `http://localhost:8080/manager`.
- Выберите Strata или llamAmpere и GGUF-модель.
- Переключение сначала останавливает предыдущий backend, затем запускает выбранный и ждёт `/health`.
- Если запуск не прошёл health check, backend не объявляется активным; ошибка и хвост логов возвращаются в ответе `/load`.
- `GET /status` показывает `engine`, `backend_url`, модель и состояние.
- `GET /engine` показывает выбранный backend; `POST /engine` принимает `{"engine":"strata"}` или `{"engine":"llamampere"}`.
- `POST /unload` выгружает активный backend.

## Ограничения / примечания

- llamAmpere принимает GGUF. Файлы `.strata` остаются доступны только Strata.
- Vision включается при передаче `--mmproj`; Manager использует явно заданный `LLAMA_MMPROJ_FILE` либо автоматически выбирает единственный mmproj рядом с GGUF. Если рядом несколько файлов, укажите путь явно.
- Доступность конкретной архитектуры модели зависит от сборки llamAmpere; общий каталог не означает, что каждая модель совместима с обоими backend.
- Порт llamAmpere по умолчанию публикуется только на `127.0.0.1`; для доступа из LAN явно измените `LLAMA_PUBLISH_HOST` и предусмотрите API key/firewall.
- Автоматическое управление контейнером требует смонтированного Docker socket. При отсутствии доступа к Docker Engine запуск llamAmpere завершится явной ошибкой; Strata продолжит работать.

## Проверки, выполненные при подготовке архива

- Python compile check: все модули успешно компилируются.
- Docker Compose YAML: проверяется как YAML; `docker compose config` в среде подготовки не запускался, поскольку Docker CLI отсутствует.
- Полноценный GPU запуск, реальный pull образа, API streaming и vision требуют проверки на целевом хосте с NVIDIA GPU.
