# Лабораторная № 2 · Базовый и агентский RAG

Корпус — 13 страниц документации PostgreSQL 17. Запускать PostgreSQL для работы не требуется.

## Установка и запуск

Откройте папку проекта в VS Code или PyCharm. Если окружение ещё не создано, выполните команды установки в PowerShell.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Выберите `.venv\Scripts\python.exe` как интерпретатор IDE. Для первого запуска соберите корпус и индексы.

~~~powershell
.\.venv\Scripts\python.exe main.py prepare
.\.venv\Scripts\python.exe main.py index
~~~

Для команд с LLM заполните `OPENAI_API_KEY`, `MODEL_BASE_URL` и `OPENAI_MODEL` в корневом `.env`. Если файла нет, скопируйте `.env.example` в `.env`. Подключите VPN, если он нужен для доступа к API.

~~~powershell
.\.venv\Scripts\python.exe main.py ask --qid Q07 --mode both --trace
.\.venv\Scripts\python.exe main.py ask --qid Q10 --mode both
.\.venv\Scripts\python.exe main.py experiment
.\.venv\Scripts\python.exe main.py review
.\.venv\Scripts\python.exe main.py report
~~~

`Q07` показывает ответ из нескольких источников, `Q10` — ответ при нехватке данных. `experiment` сравнивает оба режима на 12 вопросах, `review` даёт предварительную оценку. Для ручной сверки используйте `data/results/review_packets.md`, заполните `data/results/manual_review.csv` и снова выполните `report`. Итоговый отчёт сохраняется в `data/report.md`.
но до шести вызовов инструментов на вопрос. Если подтверждена только часть ответа, модель указывает, каких сведений не хватает.
