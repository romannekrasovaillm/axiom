---
id: NFR-008
type: nfr
title: "Память рантайма"
status: "accepted"
quality: capacity
verification: "torch.cuda.max_memory_allocated и peak RSS контейнера; тест V-11"
affects: [CMP-004, CMP-007, INT-002]
---

DEC ≤ 4 GB VRAM в одиночном режиме; `embedded` с двумя моделями ≤ 3,5 GB RSS.
