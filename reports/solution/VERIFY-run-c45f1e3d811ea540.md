# Верификация ограничений пакета решения run-c45f1e3d811ea540

- **Что заменяется:** колонка «Девиация» у девяти ограничений пакета, где стояло «не проверялось» без указания, чем и с каким результатом.
- **Когда:** 2026-11-30, после приведения пакета к ADR-072/073.
- **Основание:** дисциплина «evidence, а не отчёт задним числом»: результат проверки фиксируется вместе с командой, кодом возврата и тем, что именно правило доказывает.

## 1. Пнины входов

| вход | sha256 (16) | примечание |
|---|---|---|
| `.arch/solution/SOLUTION.json` | `90059d5be0806fd2` | источник истины пакета после правок |
| `.arch/solution/SOLUTION.md` | `b9f1f063f6a9e251` | генерируется механикой из JSON |
| `CONSTRAINTS.yaml` = `.arch-handoff/CONSTRAINTS.yaml` | `8d3662d11a65830e` | оба файла синхронны на момент проверки |
| вердикт гейта (комната, попытка 4) | `sha256:d73c63f6` | аттестация вердикта |
| базовый коммит | `c4930554` | база сравнения |

## 2. Результаты по ограничениям

| id | правило реестра (тип) | команда | код | что реально доказывает | статус |
|---|---|---|---|---|---|
| C-013 | `command_succeeds`, исполняет `--selftest` | `python3 tools/check_victory_axis.py` | 0 | `victory-axis: PASS` — путь `choice.victory_axis` непуст, единственен, спайн AD-1 и модель ссылаются на него. Отдельно `--selftest` → 5 сценариев (удаление поля, перенос на верхний уровень, пустая ось, потеря ссылки) краснеют | **PASS** (содержательная проверка выполнена вручную: правило исполняет только selftest, дрейф пакета им не ловится) |
| C-021 | `must_contain` по ADR-004 | `grep -c 'приватн' docs/adr/ADR-004-*.md` | 0 | 5 вхождений: запрет вывоза приватного корпуса записан в ADR. Поведение правило не проверяет | **PASS (документарный)** |
| C-022 | `must_contain` по ADR-004 | `grep -cE 'H800-час\|смет' docs/adr/ADR-004-*.md` | 0 | 4 вхождения: смета и H800-часы упомянуты. После ADR-072 бюджет стадии — GPU-часы GB10 и кВт·ч (NFR-003); формулировка осталась исторической | **PASS (документарный)** |
| C-032 | `command_succeeds` | `find . -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' \) -print -quit` → пусто | 0 | В рабочем дереве нет файлов весов: веса только симлинками на `~/gb10-shared` | **PASS** |
| C-033 | `command_succeeds` | `find . -type f -size +500M -not -path './.git/*' -print -quit` → пусто | 0 | Крупных копий датасетов в рабочем дереве нет | **PASS** |
| C-038 | `command_succeeds` | `python3 tools/a4_manifest.py --verify` | 0 | `верификация манифеста A4: PASS` (`evidence/a4-skeleton-run-manifest.json`, схема v2): манифест существует, валиден и покрывает конвейер | **PASS** |
| C-040 | `command_succeeds`, `requires: [stand]` | `python3 tools/check_gb10_single_load.py` | 1 | «НЕ ПРОВЕРЕНО: стенд GB10 недоступен — GPU RTX 4080 SUPER не DGX Spark». Проверка требует стендового чекаута `spark-44c3`; занятость чужой машины за проверку не считается | **НЕ ПРОВЕРЕНО** (место исполнения: стенд) |
| C-046 | `command_succeeds` | `python3 tools/check_performance_roofline.py --run kda-wyut-delta --metrics evidence/kda-wyut/metrics.jsonl --pins evidence/kpi-pins.json --quiet` | 0 | Код 0 при `verdict_class: unverified`: файла метрик нет, страж нейтрален. До прогона WY/UT правило покраснеть не может | **НЕЙТРАЛЬНО** (PASS не подтверждает KPI) |
| C-048 | правила в реестре нет | `ls tools/check_rental_block.py` | 2 | Файла нет; правило `C-048` снято коммитами `e272c4ba` и `54c81074`. Аренда запрещена ADR-072 — у гейта нет предмета | **СНЯТО** (заявление «активация INT-001 заблокирована стражем C-048» недействительно) |

Итого: 6 PASS, 1 НЕ ПРОВЕРЕНО (стенд), 1 НЕЙТРАЛЬНО (нет метрик), 1 СНЯТО. Ни одного «не проверялось».

## 3. Вердикт гейта, к которому относится это доказательство

| параметр | значение |
|---|---|
| попытка | 4 (2026-11-30, аттестация `sha256:d73c63f6`) |
| вердикт | FAIL, `exit_code: 1` |
| маршрут | Fast (auto, score 0) |
| обязательные составляющие | `fitness`, `spine_lint` |
| fitness | 70 правил, 586 нарушений (516 error, 70 warn); 33 правила `command_untrusted` (не исполнялись) |
| не-fitness составляющие | delta_guard PASS, control_plane PASS, spine_lint PASS, trace_check PASS, model_validate PASS, model_drift PASS, adr_drift PASS (62 warn) |
| блокеры решения | 7: гейт FAIL по fitness; `check_failed:gate:fitness`; evidence stale; `gate_failed`; `stale_merge_proof`; `untrusted_check:gate:delta_guard`; открыт finding |

**Честная граница:** FAIL даёт `fitness`, и ни одна из 586 находок не относится к этому решению (триаж — `reports/solution/CRITIC-run-c45f1e3d811ea540.md` §2): они в служебном рантайме `.arch/**` и в предсуществующем долге репозитория. Подпись решения при этом остаётся за человеком: `health = unsigned` до подписи.

## 4. Измеренный срок жизни доказательства

| момент | `workspace_hash` | свежесть evidence |
|---|---|---|
| сразу после прогона гейта (попытка 4) | `10cf30ad` | confirmed |
| через ~10 минут, без правок пакета | `bd636812` | stale |

Причина: доказательство пиннит хэш рабочего дерева, а в дереве параллельно пишут живые линии (журнал фактов, инструменты учителя). Вывод для приёмки: подпись возможна только на закреплённой ревизии — либо чистый коммит, либо отдельный worktree под приёмку; иначе evidence стареет быстрее, чем человек успевает прочитать.

## 5. Как воспроизвести

```
cd <корень кейса>
python3 tools/check_victory_axis.py && python3 tools/check_victory_axis.py --selftest
grep -c 'приватн' docs/adr/ADR-004-konveyer-pretreyna-dannye-arenda-gpu-i-stadiynost.md
grep -cE 'H800-час|смет' docs/adr/ADR-004-konveyer-pretreyna-dannye-arenda-gpu-i-stadiynost.md
test -z "$(find . -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' \) -print -quit)"
test -z "$(find . -type f -size +500M -not -path './.git/*' -print -quit)"
python3 tools/a4_manifest.py --verify
python3 tools/check_gb10_single_load.py ; echo "rc=$?  (ожидается 1 на не-GB10)"
python3 tools/check_performance_roofline.py --run kda-wyut-delta --metrics evidence/kda-wyut/metrics.jsonl --pins evidence/kpi-pins.json --quiet ; echo "rc=$? (0 = нейтрально)"
ls tools/check_rental_block.py ; echo "rc=$? (2 = стража нет)"
```

Ожидаемый итог: PASS ×7, rc=1 на C-040, rc=0 нейтрально на C-046, rc=2 на C-048.
