# ARCHITECTURE-SPINE — трансграничный платёжный контур v6

## AD-1101. Последовательность клиринговых пакетов
- Binds: CMP-V6-CLEARING-SEQUENCER
- Prevents: повторная обработка пакета после переключения узла
- Rule: `test -f model/CMP-V6-CLEARING-SEQUENCER.yaml`
- [ADOPTED]

## AD-1102. Отдельный реестр корреспондентских окон
- Binds: CMP-V6-CUTOFF-REGISTRY
- Prevents: отправка платежа после закрытия окна
- Rule: `test -f model/CMP-V6-CUTOFF-REGISTRY.yaml`
- [ADOPTED]

## AD-1101. Повторное решение о нумерации пакетов
- Binds: CMP-V6-SEQUENCE-RECONCILER
- Prevents: неоднозначность ссылок на решения о последовательности
- Rule: `test -f model/CMP-V6-SEQUENCE-RECONCILER.yaml`
- [PROPOSED]
