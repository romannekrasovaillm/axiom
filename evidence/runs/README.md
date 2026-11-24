# Копии артефактов прогонов (C-066)

Сюда кладутся `journal.json` + `heartbeat.json` (и `metrics.jsonl`, если есть) с узла после прогона — чтобы страж `tools/check_run_heartbeat.py` мог проверить след локально, без доступа к GB10. Живой каталог прогона — `~/gb10-shared/runs/<run-ref>/`.
