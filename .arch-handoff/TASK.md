# Задача для кодового харнесса

Walking skeleton монорепозитория jev-slm (пакет 1): доказать сквозной срез «конфиг → модель → скоринг → конверт → аудит → отчёт» на skeleton-32m. Продакшн-качество не требуется; требуется эмпирическое доказательство архитектуры до массовой генерации кода.

ГРАНИЦЫ (ADR-011 / AD-18): код только в packages/*/src/, пакетные тесты — packages/*/tests/, интеграционные — tests/. НЕ править: ARCHITECTURE-SPINE.md, docs/**, specs/**, policies/**, model/**, CONSTRAINTS.yaml, configs/model/**, integrations/**, deploy/**, README.md. Импорт из research/** запрещён.

РЕАЛИЗОВАТЬ:
1) packages/slm/src/slm/model — сборка decoder-only строго по configs/model/*.yaml (pre-RMSNorm, RoPE, GQA, SwiGLU, tied embeddings, bias=false); CLI scripts/param_report.py: факт против expected_params ±2 % для всех 4 конфигов (AD-1).
2) packages/slm/src/slm/tokenizer — BPE с vocab_size из конфига, словарь + sha256, отчёт токенов/символ.
3) packages/slm/src/slm/train — pretrain по configs/train/skeleton-pretrain.yaml (гиперпараметры только из конфига, AD-8), seed, чекпойнты keep_last, manifest.json (weights/config/tokenizer/data sha256, build_stack=pytorch, AD-7/AD-17).
4) packages/jev/src/jev/scoring.py — ЕДИНСТВЕННАЯ функция score_options(state, question, options): позиция ответа явная, ренормализация softmax по множеству меток, temperature на ренормализованных логитах (AD-16); используется лоссом и сервингом (тест V-12, skew ≤ 1e-5). Головы choice/noul/score — jev/heads.py; калибровка — jev/calibration.py на calib-сплите (NFR-009).
5) packages/data/src/data — билдер по specs/decision-example.schema.json: редакция секретов, дедуп, однотокенность метки в канонической форме, нормировка soft_target ±1e-6, noul без метки, сплиты по family_id, отчёт rejected_examples.
6) packages/jev/src/jev/{guard,envelope,audit}.py — policy pre-check + монотонный post-guard (только abstain/escalate, AD-3), fail-safe unavailable без разрешающего дефолта (AD-4), append-only журнал с hash-цепочкой и state_digest (AD-6).
7) packages/mcp-server/src/mcp_server — stdio JSON-RPC: initialize/tools/list/tools/call; профиль advice (decide_next_step) и заглушки профиля arch (6 инструментов, валидаторы по specs/mcp/*.tool.json, provenance по specs/mcp/provenance.schema.json — AD-12/AD-13/AD-14). Все ответы валидируются схемой; status только ok|invalid.
8) packages/mcp-server/src/mcp_server/api — OpenAI-совместимая поверхность (/v1/models, /v1/chat/completions со SSE и tool_calls), конверт по specs/decision-envelope.schema.json.
9) packages/eval/src/eval — отчёты с полями строго по evals/README.md §2: evals/nfr-report.json, determinism-report.json, tokenizer-report.json, decision-training-report.json (кривые/ECE/Brier), arch-specialist-report.json.
10) Тесты: AD-1 бюджет ±2 %; V-12 skew ≤ 1e-5; V-5 латентность инструментов; V-7 согласие readout'ов и ECE; V-8 подмена модельного ответа не меняет route/verdict/total/escalate; V-9 noul в 100 % decision-ответов; V-10 noul на OOD; V-11 память; B-3 деградация; B-4 аудит/PII; идемпотентность ключа; batch-invariance 1e-5.

ОГРАНИЧЕНИЯ: данные вне репозитория (синтетический корпус в /tmp, в git — только манифест с sha256); версии только через uv.lock (в research/jev-jax — свой lock, не трогать); тесты без сети; CPU-путь обязан работать, CUDA — при доступности (RTX 4080 SUPER). Новые зависимости — через workspace-пакет, не в корень.

ФИНАЛИЗАЦИЯ: пакетные и интеграционные тесты зелёные, fitness_check PASS по корневому CONSTRAINTS.yaml, затем git commit с числами прогона.

## План отката

Откат = git reset --hard d203d97 (baseline после переименования в монорепозиторий) + удаление artifacts/ и синтетического корпуса в /tmp. Каталоги версий артефактов не перезаписываются (AD-7); откат в рантайме — смена указателя artifacts/current.yaml.
Решение об откате принимает архитектор. Сигналы: бюджет параметров вне ±2 %, guard-нарушения > 0, skew CE > 1e-5, fail-safe ниже 100 %, детерминизм ниже 100 %.

## Финализация (обязательно)

Результат забирается из git, поэтому перед финальным ответом зафиксируй работу коммитом:

```bash
git add -A -- . ':!.arch-handoff'
git commit -m "<кратко: что реализовано>"
git status --short   # пусто, кроме .arch-handoff/
```

- Коммитится код и тесты; служебный каталог `.arch-handoff/` в коммит не входит.
- Работа без коммита считается невыполненной: оркестратор увидит её только через git log.

## Контракт результата

Финальный ответ обязан завершаться JSON-объектом (после него — ни символа):

```json
{"status": "complete|partial|blocked", "assumptions": [], "open_questions": [], "conflicts_with_prior_decisions": []}
```

- `status`: `complete` — выполнено полностью; `partial` — частично; `blocked` — заблокировано.
- Для read-only аудита допускаются `ok` → `complete`, `concerns` → `partial`, `fail` → `blocked`.
- `assumptions`: допущения, принятые при реализации.
- `open_questions`: вопросы к архитектору.
- `conflicts_with_prior_decisions`: расхождения с принятыми ранее решениями (ADR, spine).

Архитектурный контекст — `ARCHITECTURE.md`, ограничения — `CONSTRAINTS.yaml`, рубрика приёмки — `RUBRIC.yaml` (при наличии).

## Чеклист перед финальным ответом

- [ ] `SPEC.md` (контракты интерфейсов: входы/выходы, структуры данных, границы ошибок, критерии верификации) заполнен архитектором — сверь реализацию с ним; расхождения фиксируй в `conflicts_with_prior_decisions`, а не молчаливым отступлением.
