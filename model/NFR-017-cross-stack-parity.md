---
id: NFR-017
type: Паритет между стеками — допусковый, не побитовый
title: "nfr"
status: "accepted"
quality: reliability
verification: "golden-logits harness: JAX пишет логиты (fp32, 8x512) в safetensors, torch пересчитывает; max|d|, cos, delta-argmax, delta-ECE" 
affects: [CMP-004, CMP-010]
---

fp32: max|Δlogit| ≤ 1e-3 и Δargmax = 0; bf16: top-1 agreement ≥ 99 %; ΔECE ≤ 0,01. Побитовый паритет между стеками не является целью и не проверяется.
