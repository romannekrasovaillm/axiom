# ARCHITECTURE-SPINE — карточная токенизация v6

## AD-1120. Запрет возврата PAN из токен-сервиса
- Binds: CMP-V6-TOKEN-VAULT
- Prevents: утечка PAN через справочный интерфейс
- Rule:
- [ADOPTED]

## AD-1121. Отдельные ключи по доменам токенов
- Binds: CMP-V6-TOKEN-KEY-BROKER
- Prevents: перекрёстное использование ключей торговых сетей
- Rule: `test -f policies/token-key-domains.yaml`
- [ADOPTED]
