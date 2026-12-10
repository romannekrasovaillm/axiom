# packages/eval

Метрики и отчёты: NFR-замеры, ECE/Brier/reliability, retention, option-order, отчёты в evals/*.json.

Стек: PyTorch (единый для всего workspace; артефакт собирается одним стеком — AD-17).
Код пакета добавляется пакетом кодовому харнессу (`.arch-handoff/TASK.md`); здесь — границы и контракт пакета.
Импорт из `research/**` запрещён: исследовательский трек в поставку не входит (ADR-011 D4).
