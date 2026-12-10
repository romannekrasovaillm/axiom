---
id: NFR-018
type: Метрика памяти на унифицированной памяти (DGX Spark)
title: "nfr"
status: "accepted"
quality: capacity
verification: "peak_rss_gb + cuda_mem_get_info_gb в evals/nfr-report.json; сверка с free -g на целевом узле"
affects: [CMP-004, CMP-007, NFR-008]
---

На UMA nvidia-smi Memory-Usage отсутствует, cudaMemGetInfo занижает: отчёт обязан содержать обе метрики, приёмка — по ним, а не по peak_vram_gb.
