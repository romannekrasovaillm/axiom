---
id: AD-16
type: ad
title: "Сериализация диалога одна для обучения, фасада, RL и эвалов"
status: "PROPOSED"
affects: [CMP-001, CMP-003, CMP-004, CMP-005]
verified_by: []
unverifiable: "поведенческий страж — тест идентичности env/tests/test_role_prompt.py и правило CONSTRAINTS (command_succeeds) ставятся пакетом offer-42 вместе с net/chat_format.py и правкой фасада; до коммита пакета действует проверка ревью; срок 2026-12-12 (ADR-083 AS-2)"
source: "docs/adr/ADR-083-edinaya-serializaciya-dialoga-dlya-obucheniya.md"
---

- **Binds**: путь SFT (`net/data.py`: `message_token_mask` + `pack_sequence_masked`) ↔ каноническая функция префикса (`env/role_prompt.build_prompt_ids`) ↔ OpenAI-фасад (`env/pocket_server.py`) ↔ роллауты RL (`tools/run_rl_smoke.py`, `tools/run_rl_roles.py`) ↔ механическая приёмка (`tools/eval_roles.py`) ↔ поле `prompt_version` вердикта роли (AD-15)
- **Prevents**: независимые исполнители данных, фасада и RL расходятся в раскладке промпта незаметно: обучение подаёт `BOS + <|role|> + content + <eos>` на ход, фасад — `\n`-разделители без BOS, RL — голый текст. Модель на чужой раскладке ведёт себя как база без SFT, и это выглядит как «модель не умеет роль». Факт 28.11: R9, train-loss 0,098, приёмка 0/50; зонд на одном чекпоинте — раскладка фасада 0/10 контрактных ответов, раскладка обучения 10/10 по форме
- **Rule**: токены префикса диалога строит только `env/role_prompt.build_prompt_ids` — ровно `[bos] + Σ_ход (encode("<|role|>") + encode(content) + [eos])`, маркер и содержимое кодируются отдельно, без `\n`; генерация начинается после `encode("<|assistant|>")` и заканчивается первым `<eos>`. Фасад (по умолчанию `--prompt-format tokens`), роллауты RL и путь обучения дают токен-в-токен одинаковый префикс; прежняя раскладка — только за флагом `text` и помечается в отчёте. `/health` фасада отдаёт `chat_layout` и идентичность чекпойнта; отчёт приёмки печатает `base_url`, эти поля и `prompt_version = "chat-v1"` — без них число справочное. Проверка: `pytest env/tests/test_role_prompt.py -q` (идентичность префикса фасада с путём обучения для ≥ 20 golden-записей каждой роли; регресс `legacy`).
- **Статус**: [PROPOSED]
