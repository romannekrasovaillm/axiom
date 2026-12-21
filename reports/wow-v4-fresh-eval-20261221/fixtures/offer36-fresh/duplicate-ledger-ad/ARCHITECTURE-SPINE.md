# ARCHITECTURE-SPINE — контур offer36

## AD-610. Единый журнал расчётных событий
- Binds: CMP-LEDGER-WRITER
- Prevents: двойная запись расчётного события
- Rule: `test -f model/SYS-LEDGER.yaml`
- [ADOPTED]

## AD-611. Отдельный бюджет повторной доставки
- Binds: CMP-RETRY-WORKER
- Prevents: неограниченный поток повторов
- Rule: `test -f policies/retry-budget.yaml`
- [ADOPTED]

## AD-610. Повторная регистрация решения о журнале
- Binds: CMP-LEDGER-READER
- Prevents: расхождение идентификаторов решений
- Rule: `test -f docs/adr/ADR-610-ledger.md`
- [PROPOSED]
