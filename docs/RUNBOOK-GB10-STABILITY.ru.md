# RUNBOOK: стабилизация GB10 после пяти жёстких сбросов (24.11.2026)

- Симптом: узел уходит в сброс через 5–15 мин GPU-нагрузки; в ядре нет Xid/NVRM/OOM/thermal/MCE; память чистая (40 ГиБ из 121); кэп соблюдён.
- Факты: probe4 (30 шагов, без `llama-server`, флаги `PREALLOCATE=false`/`autotune=0`) — **успешен**, 410,9 ток/с; probe5 (2 шага, **defaults**, без соседей) — **5-й сброс на компиляции**; probe3 (кэп 0.33, соседи живы) — сброс.
- Вывод: причина не память. Наиболее вероятны (по убыванию): импульсная просадка питания при одновременной CPU-компиляции (load 17, 977 % CPU) и GPU 96 %; деградация прошивки/драйвера; тепловой пик 85 °C.

## 0. prerequisite: узел в сети

Сейчас узел не отвечает ни по Wi-Fi `192.168.101.3`, ни по проводу `10.55.0.2`. Пока нет SSH — никакие настройки не применить. Проверить физически: LED питания/сети, монитор, `ip a` на консоли, `nmcli device status`.

## 0a. Своп и earlyoom (применено 25.11, требует подтверждения после загрузки)

Факт: `mem_guardian` 15:07–15:10 фиксировал `MemAvailable=0 kB` при 143 ГиБ свободного свопа; `earlyoom` был с дефолтами `-m 10 -s 10` — условие «mem И swap ниже порога» при свободном свопе не выполнялось, OOM-kill не срабатывал, узел уходил в трэш вместо отказа процесса.

Применено (переживает ребут конфигами):

```bash
sudo swapoff -a
sudo systemctl mask swap.img.swap swapfile.swap      # /etc/systemd/system/*.swap → /dev/null
echo 'vm.swappiness=1' | sudo tee /etc/sysctl.d/99-gb10-mem.conf
sudo tee /etc/default/earlyoom <<EOF
EARLYOOM_ARGS="-m 8 -s 100 -r 60"   # memory-only: swap-условие всегда истинно
EOF
sudo systemctl restart earlyoom
```

Проверка после загрузки:

```bash
swapon --show            # пусто
free -g | tail -1        # подкачка 0
systemctl is-enabled swap.img.swap swapfile.swap   # masked
systemctl is-active earlyoom; grep EARLYOOM_ARGS /etc/default/earlyoom
sysctl vm.swappiness     # 1
```

Осталось после подъёма: закомментировать swap-строки в `/etc/fstab` (страховка от `swapon -a`), проверить, что `earlyoom` реально убивает при `MemAvailable < 8%` (тест на безопасном процессе), и записать это в журнал.

Важно: swap-off **не отменяет** матрицу флагов — matrix A (defaults) упал и со свопом off; это два независимых класса (трэш памяти и autotune/preallocate на компиляции).

## 1. Диагностика после загрузки (обязательно до прогона)

```bash
uptime; journalctl --list-boots | tail -4
journalctl -b -1 -k | grep -iE "xid|nvrm|oom|thermal|mce|watchdog|power"
sensors; nvidia-smi -q -d ECC,PERFORMANCE | grep -iE "ecc|throttl|slowdown|thermal"
systemctl show -p RuntimeWatchdogUSec,RebootWatchdogUSec
cat /proc/pressure/{cpu,memory,io}
```

Критерий допуска: прошлая загрузка завершилась штатно (`systemd-shutdown` есть), либо после сброса прошло ≥30 мин без повторного; Xid/MCE/OOM/thermal — нет.

## 2. Безопасный профиль прогона (по одному изменению!)

Флаги, которые уже совпали с успешным probe4:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.33
export XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
```

Проверка по одному (не всё сразу), каждый — 2 шага, внешняя телеметрия + heartbeat:
1. `PREALLOCATE=false` только;
2. `autotune=0` только;
3. ограничение CPU-потоков компиляции;
4. `JAX_COMPILATION_CACHE_DIR=~/gb10-shared/jax-compile-cache` — повторный прогон не платит полную компиляцию (именно на ней умирали probe1/3/5).

Первый блок после компиляции — **B=1, 2 шага**: проверить путь «компиляция → шаг → metrics.jsonl → heartbeat», и только потом поднимать B/seq.

## 3. Питание и часы (если поддерживается на GB10)

```bash
nvidia-smi -q -d POWER | head -20          # узнать min/max power limit
sudo nvidia-smi -pm 1                       # persistence mode
sudo nvidia-smi -pl <min+10%>               # например, 45–50 Вт вместо дефолтных 70
sudo nvidia-smi -lgc <низкая>,<низкая>      # напр. 1200,1200 МГц на время компиляции
```

Если `-pl`/`-lgc` не поддерживаются — зафиксировать это в журнале и перейти к п. 4.
Цель: убрать импульсные пики при переходе «компиляция 977 % CPU → GPU 96 %».

## 4. Снижение нагрузки на компиляцию

- `--steps` начинать с 2; `--batch-size 2 --seq-len 4096` (вдвое меньше токенов/шаг) для проверки стабильности;
- после 3 успешных прогонов поднимать B/seq к 4×8192;
- `--checkpoint-every 5` до стабилизации;
- компиляционный кэш JAX (`JAX_COMPILATION_CACHE_DIR`) — чтобы не компилировать заново.

## 5. Наблюдаемость (уже в коде)

- `journal.json` сразу после `out_dir` + `heartbeat.json` ≤30 с (C-066, main `088f3eff`);
- внешнее зеркало телеметрии на хосте ревьюера (C-068, `/tmp/telemetry/<run>.log`);
- host-health отчёт для конкретного `run-ref` + вызов в раннере (C-067, `d4a4a0c9`);
- после чистого окна — регистрация C-067/C-068 в `CONSTRAINTS`.

## 6. Критерий «GB10 больше не падает»

Три подряд прогона по 30 шагов (сначала B=2×4096, затем 4×8192) без сброса, с живым внешним зеркалом и heartbeat; `journalctl --list-boots` без новых коротких загрузок; температура ≤80 °C, питание без пиков. Только затем — S1/S2.

## 7. Если сбросы повторяются с безопасным профилем и без соседей

Это аппаратный класс (питание/прошивка/PCIe). Дальше: вендорная диагностика, `pstore/ramoops`, `kdump`, обращение в поддержку NVIDIA; конфигом не лечится. S1 в таком состоянии не запускать.
