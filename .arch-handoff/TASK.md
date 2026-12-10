# Задача для кодового харнесса

Walking skeleton репозитория slm-components: доказать сквозной срез «конфиг → модель → решение → конверт → аудит → отчёт» на модели skeleton-32m. Продакшн-качество не требуется; требуется эмпирическое доказательство архитектуры до массовой генерации кода. Инварианты — ARCHITECTURE-SPINE.md (AD-1…AD-9), решения — docs/adr/ADR-001…005.

РЕАЛИЗОВАТЬ (пакет src/slm_components/):
1) model/: сборка decoder-only строго по полям configs/model/*.yaml (pre-RMSNorm, RoPE, GQA, SwiGLU, tied embeddings, bias=false, без значений по умолчанию, влияющих на результат). Скрипт scripts/param_report.py: фактическое число параметров против expected_params с допуском ±2 % для ВСЕХ четырёх конфигов (cmp-240m, dec-340m, cmp-490m, skeleton-32m) — гейт AD-1.
2) tokenizer/: обучение BPE с vocab_size из конфига на срезе корпуса, сохранение словаря + sha256, отчёт токенов на символ.
3) train/: цикл pretrain по configs/train/skeleton-pretrain.yaml; гиперпараметры читаются ТОЛЬКО из конфига (AD-8); seed; чекпойнты с keep_last; manifest.json артефакта (weights_sha256, config_sha256, tokenizer_sha256, data_manifest_sha256[], stack.uv_lock_sha256) — AD-7.
4) decision/: скоринг choice условной лог-вероятностью через LM-голову с канонической сериализацией canonical_choice_v1 и нормировкой на длину; головы noul (бинарная) и score (регрессия); температура и пороги снимаются на calib-сплите.
5) decision/guard.py: policy pre-check (deny/escalate ⇒ модель не вызывается) и монотонный post-check (только abstain/escalate, повышающего пути нет) — AD-3; fail-safe status=unavailable без разрешающего дефолта — AD-4.
6) decision/audit.py: append-only журнал, hash-цепочка sha256, state_digest вместо содержимого, без персональных данных — AD-6.
7) api/: три поверхности — POST /v1/systemone (specs/systemone.schema.json), POST /v1/projects/{p}/decisions + GET по id (specs/decision-resource.schema.json, Idempotency-Key, etag), POST /v1/chat/completions с response_format json_schema. Все три отдают конверт, валидируемый specs/decision-envelope.schema.json (AD-2).
8) tests/: бюджет ±2 %; guard-монотонность (policy deny не пробивается моделью); fail-safe (таймаут/500/битый JSON ⇒ unavailable); детерминизм (200 повторов, mismatch 0 %); batch-invariance (batch 1 vs N, допуск 1e-5); hash-цепочка на 1000 записях; контрактные тесты трёх поверхностей; идемпотентность (повтор ключа ⇒ тот же decision_id и одна аудитовая запись).
9) evals/: реальные замеры (не заглушки) в evals/nfr-report.json, evals/determinism-report.json, evals/tokenizer-report.json, evals/decision-quality.json — поля строго по evals/README.md §2 (отчёт без обязательного поля = пробел).
10) docs/status-a4.md: сводка A4 — числа, команды прогона, файлы, что не удалось измерить и почему.

ОГРАНИЧЕНИЯ:
- Данные вне репозитория: сгенерировать синтетический корпус в /tmp (или ~/gb10-shared), в git — только манифест data/manifests/*.yaml с sha256 шардов; никакие веса и данные в коммит не попадают.
- НЕ править: ARCHITECTURE-SPINE.md, docs/adr/**, docs/spec/**, specs/**, policies/**, CONSTRAINTS.yaml, README.md, data/README.md, evals/README.md. Ослабление правил и инвариантов не делегируется.
- Версии зависимостей — только через uv.lock (ADR-005); pyproject.toml дополнять именами зависимостей, не пинами.
- Тесты и фикстуры без сетевых вызовов; ключи только из окружения.
- Устройство: CPU-путь должен работать; CUDA использовать при доступности (целевой стенд — RTX 4080 SUPER 16 GB).
- Любая новая зависимость, ломающая uv.lock, фиксируется в PR-сообщении с причиной.

ФИНАЛИЗАЦИЯ: тесты зелёные, fitness_check PASS, затем git commit (сообщение: что доказано, какие числа получены).

## План отката

Откат = git reset --hard 4594dac (baseline-коммит каркаса решения) + удаление каталога artifacts/ и синтетического корпуса в /tmp (вне репозитория, данные восстановимы генератором). Веса и отчёты предыдущих прогонов не перезаписываются: каталог версии неизменяем (AD-7), откат указателя artifacts/current.yaml.
Решение об откате принимает архитектор; сигналы: провал бюджета параметров > 2 %, guard-нарушения > 0, fail-safe не проходит, детерминизм < 100 %.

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
