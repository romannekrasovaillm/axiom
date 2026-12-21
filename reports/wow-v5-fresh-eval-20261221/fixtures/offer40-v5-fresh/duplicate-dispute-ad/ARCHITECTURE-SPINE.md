# ARCHITECTURE-SPINE — offer40 dispute desk

## AD-920. Единый источник статуса спора
- Binds: CMP-V5-DISPUTE-API
- Prevents: расхождение статусов между каналами
- Rule: `test -f model/CMP-V5-DISPUTE-API.yaml`
- [ADOPTED]

## AD-921. Отдельный журнал уведомлений
- Binds: CMP-V5-NOTIFIER
- Prevents: потеря подтверждения доставки
- Rule: `test -f model/CMP-V5-NOTIFIER.yaml`
- [ADOPTED]

## AD-920. Повторное решение о статусе спора
- Binds: CMP-V5-STATUS-PROJECTOR
- Prevents: неоднозначная ссылка на архитектурное решение
- Rule: `test -f docs/adr/ADR-920-dispute-status.md`
- [PROPOSED]
