# Расхождения грамматики: spine 0.8.31 (бинарь) vs 0.8.10 (ветка release/0.8.10-pocket-r4, исходники)

- 0.8.31: spine 0.8.31, sha256 `f11d5761830b…` (полный — harness-facts.json), MCP tools/list = 103 инструментов (исполнено).
- 0.8.10: бинаря на хосте нет; каталог `fn tool_specs()` в `src/mcp_server/protocol.rs` = 27 инструментов (regex по исходникам, не исполнено). CLI 0.8.10 — не проверено; в 0.8.31 подкоманды `lint` нет (spine_lint — только MCP-инструмент).
- Общих инструментов: 25; различий properties/required у общих не найдено (args_changed после фильтра: []).
- Только в 0.8.10: ['design_propose', 'lessons_record'].
- Только в 0.8.31 (78): adr_registry agentsmd_lint arch_diff archify_validate architect_review asyncapi_lint audit_compare audit_quality_evaluate audit_run bank_discover bank_graph bank_validate change_impact constraints_harvest contract_diff cross_review decision_delta_preview decision_events decision_merge_proof decision_passport decision_start decision_status delegate_capabilities delegate_events delegate_result delegate_status delegate_wait delta_guard evidence_verify fleet_audit landscape_report mission_lift mission_list mission_show mode_resolve mode_status model_drift model_graph model_validate nfr_check openapi_lint openspec_coverage plugin_list quality_tree recover report rubric_accept rubric_handover rubric_list rule_template_list rule_template_show rules_for rules_report sa_agreements sa_b26_validate sa_budget sa_catalog sa_check sa_codecheck sa_confluence sa_context sa_cr_text sa_decisions sa_describe sa_export sa_gate sa_import_preview sa_index sa_openspec_config sa_pack_preview sa_page_preview sa_registry sa_review_package sa_sketch studio_challenge studio_status swarm_board_read swarm_peer_status.
- read_file/grep/glob/bash — инструменты агентного рантайма, в tools/list бинаря отсутствуют (rpc −32602).
- Контракты R4/R9 (axiom/docs/specs/role-sft-v1.schema.json) от версии бинаря не зависят; парсер pocket-ветки (`src/pocket_r4.rs`, `pocket_r5.rs`) — см. contracts_r4_r9 в json.

## Тег in_0.8.10 (правило: все инструменты задачи входят в каталог 0.8.10)

| Инструмент закрытого набора | в 0.8.31 | в 0.8.10 |
|---|---|---|
| spine_lint | да | да |
| fitness_check | да | да |
| adr_registry | да | **нет** |
| mode_status | да | **нет** |
| read_file | нет (рантайм) | **нет** |
| grep | нет (рантайм) | **нет** |
| recover | да | **нет** |
| model_query | да | да |
| significance_score | да | да |
| tool_search | нет (рантайм) | **нет** |

## Счётчики тега в archspine-sim/v1.1 (tasks/manifest.json)

- train: in_0.8.10=true 181, false 186 (из 367); sha256 сплита `e5e93c2337d4…`
- dev: in_0.8.10=true 60, false 62 (из 122); sha256 сплита `a2ebbde5aa99…`
- test: in_0.8.10=true 62, false 62 (из 124); sha256 сплита `986c2c2be2d4…`

Правило владельца (2026-12-14): целевая грамматика — 0.8.31; каждая задача и трасса несёт тег in_0.8.10; задачи с тегом false (adr_registry, mode_status, траектории A/B/C) под 0.8.10 невалидны.
Обновлено 2026-12-14T13:14:18+00:00.
