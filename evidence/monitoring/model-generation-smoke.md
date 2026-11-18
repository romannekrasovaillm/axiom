# Первые запуски модели: генерация (18.11.2026)

**Метод.** Чекпоинты `step-00044100` и `step-00050000`, tokenizer v2 (160k),
`AXIOM_KDA_CC_IMPL=jax`, `chunk_size=32`, forward без KV-кэша.
Greedy (`temperature=0`) и сэмплирование (`T=0,8`, `top_p=0,9`), 32 новых токена.

## Короткие промпты (6–9 токенов) — вне распределения

| промпт | greedy (50 000) |
|---|---|
| `The history of science shows that` | `that that that that that that…` |
| `<\|code\|>def fibonacci(n):` | `):):):):):):…` |
| `Искусственный интеллект в ближайшие годы` | `…годыloggerloggerlogger…` |

## Реальный W-текст (120 токенов, про крючки и шляпы)

| | 44 100 | 50 000 |
|---|---|---|
| top-1 | `hook` p=0,440 | `puzzle` p=0,063 |
| top-5 | hook 0,440 · diagram 0,027 · hat 0,023 · stick 0,013 · equation 0,013 | puzzle 0,063 · equation 0,059 · coin 0,015 · road 0,013 · head 0,012 |
| greedy | `hook, you can use a hook to make a list of the things you want to do. A list of things you want to do: One way to` | `puzzle, you can use a very different set of instructions. If you want to use a very different set of instructions, you can use a very different set` |
| sample | `hook, you might want to use a Индекс hook. But a او hook may be a good idea to use a shimmering hook. When using aipheral hook,` | `proverbial hook. Put the right side of thePCR hook. Put the right side of the weapon. Put the right side of the projectile hook. Put the right` |

## Выводы

1. Модель рабочая, но недоученная: 0,82B токенов на 1,01B параметров (≈0,8 токена/параметр
   против ~20 по Chinchilla); PPL 70 на W, 56 на Q.
2. На реальном W-тексте 44 100 держит тему и уверен (p=0,44), 50 000 уходит в сторону
   (top-1 `puzzle`, p=0,063) — качественное подтверждение фиксированных батчей
   (W post 4,26 против 4,67).
3. Greedy усиливает повтор; сэмплирование даёт разнообразие, но не длинную связность.
4. Короткие промпты непригодны для суждения — модель обучена на окнах 8 192.
5. Для инференса нужен KV-кэш (32 токена ≈100 с после прогрева; первый вызов ≈15 мин JIT).
6. Для ассистента нужен SFT/RL — это base-чекпоинт.
