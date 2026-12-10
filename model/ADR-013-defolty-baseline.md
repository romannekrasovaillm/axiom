---
id: ADR-013
type: adr
title: "Дефолты обучения и чтения решения по итогам baseline-прогона на RTX 4080 SUPER"
status: "Proposed"
date: "2026-12-10"
affects: [CMP-003, CMP-004, CMP-006]
verified_by: [C-41, C-42, C-45]
---
Baseline снят и зафиксирован как floor: macro-F1 0,109, ECE 0,160, readout agreement 68,3 %, детерминизм 0 расхождений, fail-safe и smoke 15/15. Дефолт обучения остаётся cosine+AdamW (WSD/Muon/qk_norm/z_loss — только после E1); одно чтение — logprob; калибровка только temperature на calib и обязательна; числа baseline в policies не попадают; тест-срез — только real/frozen; каждый отчёт несёт provenance. Артефакт baseline непригоден к публикации (ECE 0,160 при пороге 0,05).
