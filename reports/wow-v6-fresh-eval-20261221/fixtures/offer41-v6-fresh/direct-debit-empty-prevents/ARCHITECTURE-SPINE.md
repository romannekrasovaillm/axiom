# ARCHITECTURE-SPINE — прямое дебетование v6

## AD-1130. Согласие плательщика до первого списания
- Binds: CMP-V6-MANDATE-REGISTRY
- Prevents:
- Rule: `test -f model/CMP-V6-MANDATE-REGISTRY.yaml`
- [PROPOSED]

## AD-1131. Отзыв мандата немедленно блокирует новые попытки
- Binds: CMP-V6-DEBIT-SCHEDULER
- Prevents: списание по отозванному мандату
- Rule: `test -f policies/revoked-mandate-block.yaml`
- [ADOPTED]
