#!/usr/bin/env bash
# Контроль графика пересборки J и удаления старого потока (решение 2026-12-13).
# Только читает; ничего не удаляет и не собирает.
set -u
DS=/home/roman/gb10-shared/datasets/axiom-pretrain-domain-48k
DEADLINE=2026-12-21
WARN=2026-12-18
now=$(date +%F)
echo "== контроль графика J на $now (предупреждение с $WARN, предельный срок $DEADLINE)"
echo "-- старый поток:"
if [ -f "$DS/tokens/J/J-00000.bin" ]; then
  echo "   НА МЕСТЕ (PII, помечен): $(du -h "$DS/tokens/J/J-00000.bin" | cut -f1)"
else
  echo "   удалён"
fi
echo "-- аудит-файл с фрагментами PII:"
[ -f "$DS/raw/J/audit-100-windows.jsonl" ] && echo "   НА МЕСТЕ: $(wc -l < "$DS/raw/J/audit-100-windows.jsonl") окон" || echo "   удалён"
echo "-- новый (маскированный) поток:"
found=$(find "$DS" -maxdepth 3 -name "J-*.bin" -newer "$DS/tokens/J/J-00000.bin" 2>/dev/null | head -3)
[ -n "$found" ] && echo "$found" || echo "   ещё не собран"
echo "-- источник сессий:"
n=$(find /home/roman/.arch-harness /home/roman/archspine -name "session-2026*.jsonl" 2>/dev/null | wc -l)
echo "   журналов на этой машине: $n"
[ "$n" -eq 0 ] && echo "   ВНИМАНИЕ: источник сессий живёт на рабочей машине (roman-B550), не на gb10 — маскировать ДО передачи"
echo "-- тест маскировки:"
python3 /home/roman/gb10-shared/val-batches/test_mask_rules.py 2>/dev/null | tail -1
echo "-- место:"
df -h /home/roman/gb10-shared | tail -1
python3 - "$now" "$WARN" "$DEADLINE" <<'PY'
import sys, datetime
now, warn, dl = [datetime.date.fromisoformat(x) for x in sys.argv[1:]]
print("-- календарь: до предупреждения %d дн., до предельного срока %d дн." % ((warn-now).days, (dl-now).days))
if now > dl:
    print("   ПРОСРОЧКА: удаление не выполнено в срок — фиксируется как нарушение хранения")
elif now >= warn:
    print("   ВНИМАНИЕ: подошла контрольная точка — если пересборка не начата, нужна новая дата")
PY
