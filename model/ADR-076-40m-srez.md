---
id: ADR-076
type: adr
title: "40M-срез вместо 150M: календарь под измеренный G1 (402–411 ток/с)"
status: "accepted"
affects: [CMP-005, CMP-006]
source: "docs/adr/ADR-076-40m-srez-vmesto-150m-kalendar-pod-izmerennyy-g1.md"
---

G1 измерен: 402–411 ток/с (probe4/matrix-D4/s1-confirm), 0,105 TFLOP/s host-bound. 150M = 101–104 ч, в 72 ч не влезает. Владелец подтвердил 40M-срез: 1 221 шаг, ~27–29 ч, затем SFT/приёмка/Shadow. 150M отложен до профилирования шага (ADR-053) или смены стенда; чекпоинт 40M — база для resume.
