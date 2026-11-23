---
id: ADR-074
type: adr
title: "3-дневный срез AXIOM-arch: полезность раньше масштаба, геометрия 8 слоёв (поправка ADR-071)"
status: "proposed"
affects: [CMP-005, CMP-006]
source: "docs/adr/ADR-074-3-dnevnyy-srez-axiom-arch-poleznost-ranshe.md"
---

За 72 часа строится исполнимый срез ADR-071: 8 слоёв (6 KDA + 2 MLA, два целых блока [K,K,K,M]),
LatentMoE 64 routed top-1 + 1 shared, vocab 48K; замер — 199 464 819 total / 42 789 356 active
(`net/config-arch195m.json`, пин тестом). Геометрия ADR-071 (10 слоёв, 0 shared) неисполнима:
`net/config.py:409,423`. Протокол: S0-lite (180–200M токенов) → S1/S2 150M → SFT R9+R4 → приёмка
механикой → ArchSpine shadow. R2 — только golden-набор. Стоп-условия предрегистрированы.
