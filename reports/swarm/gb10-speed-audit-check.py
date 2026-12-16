#!/usr/bin/env python3
"""Проверка арифметики, цитат и протокола приёмки аудита кампании скорости GB10.

Запуск: python3 reports/swarm/gb10-speed-audit-check.py
Скрипт не импортирует код обучения; все числа пересчитываются из
зафиксированных в отчёте допущений и сверяются с цитатами docs/.
Блок 4 дополнительно проверяет нормативный протокол GB10-ACC-1 в §F1
отчёта reports/swarm/gb10-speed-audit.md (закрытие finding-28).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADR = ROOT / "docs/adr/ADR-019-pereobuchenie-chekpoynta-spark-arch195m-step.md"
SPEED = ROOT / "docs/plans/SPEED-PATH-20261214.md"
PLAN = ROOT / "docs/plans/PLAN-INTELLIGENCE-20261213.md"
REPORT = ROOT / "reports/swarm/gb10-speed-audit.md"


def line_of(path: Path, n: int) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not (1 <= n <= len(lines)):
        raise AssertionError(f"{path}:{n} вне файла ({len(lines)} строк)")
    return lines[n - 1]


def cite(path: Path, n: int, needle: str) -> None:
    line = line_of(path, n)
    if needle not in line:
        raise AssertionError(f"{path}:{n}: нет {needle!r} в {line!r}")


def check_citations() -> None:
    cite(ADR, 159, "~432 с")
    cite(ADR, 159, "596–609 ток/с")
    cite(ADR, 160, "212–230 с")
    cite(ADR, 160, "CPU ровно 100 %")
    cite(ADR, 163, "2463 из 3003 МГц")
    cite(ADR, 163, "61 Вт")
    cite(ADR, 164, "в 2 раза быстрее")
    cite(ADR, 181, "decay 1575→1658")
    cite(ADR, 187, "утрата ckpt1400")
    cite(ADR, 188, "keep-last 3")
    cite(ADR, 191, "копировать базовый чекпоинт вне run-каталога")
    cite(ADR, 233, "SW Thermal Slowdown")
    cite(ADR, 233, "97 °C")
    cite(ADR, 235, "--micro-batch 2")
    cite(ADR, 238, "B=4 ≈ 27–45 ГБ")
    cite(ADR, 251, "17:50 UTC")
    cite(ADR, 252, "cycle32-moebwd")
    cite(ADR, 252, "--micro-batch 4")
    cite(ADR, 252, "AXIOM_MASTER_DTYPE=bf16")
    cite(ADR, 252, "xla_gpu_autotune_level=1")
    cite(ADR, 252, "gpu_runs_since_boot=0")
    cite(ADR, 253, "AXIOM_MOE_BWD=fused")
    cite(ADR, 253, "MoeBwdKernelError")
    cite(ADR, 253, "fp32-мастер → bf16")
    cite(ADR, 254, "82,5 ГиБ")
    cite(ADR, 254, "87,6 ГиБ")
    cite(ADR, 255, "сравнить с 588")
    cite(ADR, 255, "Откат")
    cite(ADR, 256, "42,8M")
    cite(ADR, 256, "98,2 TFLOPS")
    cite(SPEED, 11, "1 650 ток/с")
    cite(SPEED, 11, "158,9 с/шаг")
    cite(SPEED, 10, "262 144 токена")
    cite(SPEED, 18, "отбрасываем первый шаг")
    cite(SPEED, 79, "1,3–1,6×")
    cite(SPEED, 98, "Не запускал профилировщик и свипы")
    cite(PLAN, 17, "262 144 (32 × 8192)")
    cite(PLAN, 19, "434,6 млн (1658 × 262 144)")
    cite(PLAN, 33, "199,46 M")
    cite(PLAN, 34, "36,86 M")
    cite(PLAN, 38, "42,8 M")
    cite(PLAN, 39, "80,25 M")


def check_acceptance_protocol() -> None:
    """§F1 отчёта должен задавать нормативное правило GB10-ACC-1 (finding-28)."""
    if not REPORT.exists():
        raise AssertionError(f"нет отчёта {REPORT}")
    text = REPORT.read_text(encoding="utf-8")
    if "### F1." not in text or "### F2." not in text:
        raise AssertionError("в отчёте нет секций F1/F2")
    f1 = text.split("### F1.", 1)[1].split("### F2.", 1)[0]
    required = {
        "идентификатор правила": "GB10-ACC-1",
        "отбрасывание compile-шага": "Шаг холодной компиляции",
        "прогрев W=5": "W = 5",
        "окно N=10": "N = 10",
        "медиана tok/s": "медиана пошаговых",
        "инвариант tokens_per_step": "262 144",
        "телеметрия clocks.sm": "clocks.sm",
        "телеметрия temperature.gpu": "temperature.gpu",
        "телеметрия temperature.soc": "temperature.soc",
        "телеметрия power.draw": "power.draw",
        "телеметрия throttle reasons": "clocks_throttle_reasons.active",
        "телеметрия вентиляторов EC": "вентиляторы EC",
        "burst vs steady": "Burst vs steady",
        "сравнение при одинаковом клоке/термике": "одинаковом тепловом/частотном классе",
        "запрет сравнения с 588 без условий": "сравнение «tok/s с 588» в одиночку запрещено",
        "отдельное решение по EC/охлаждению": "отдельное операционное решение",
        "вердикт INCONCLUSIVE без телеметрии/окна": "INCONCLUSIVE",
        "готовая правка ADR-019:255": "Готовая правка `ADR-019:255`",
    }
    missing = [f"{name} ({needle!r})" for name, needle in required.items() if needle not in f1]
    if missing:
        raise AssertionError("§F1 не содержит протокол GB10-ACC-1: " + "; ".join(missing))
    print(f"GB10-ACC-1: §F1 содержит все {len(required)} обязательных пунктов протокола")


def f(x: float) -> str:
    return f"{x:.3f}".replace(".", ",")


def main() -> int:
    check_citations()
    print("цитаты: OK")

    tokens_step = 262_144
    peak = 98.2
    step_tokens_seq = 8_192
    gflops_body = 6 * 42.8e6 / 1e9  # 0.2568 GFLOP/ток
    gflops_emb = 6 * 36.86e6 / 1e9  # 0.22116 GFLOP/ток (tied lm_head)
    gflops_body_emb = gflops_body + gflops_emb

    print("\n== 1. Конвенции FLOPs/токен и пороги ==")
    print(f"6N active body 42,8M      = {f(gflops_body)} GFLOP/ток")
    print(f"6N tied emb/lm_head 36,86M= {f(gflops_emb)} GFLOP/ток ({gflops_emb / gflops_body * 100:.1f}% от body)")
    print(f"6N body+emb 79,66M        = {f(gflops_body_emb)} GFLOP/ток")

    def tf(tok: float, g: float = gflops_body) -> float:
        return tok * g / 1e3

    rows = [
        ("588 ток/с (горячий 588; шаг 446 с)", 588, gflops_body),
        ("588 ток/с, body+lm_head", 588, gflops_body_emb),
        ("1654,9 ток/с (холодный замер)", 1654.9, gflops_body),
        ("1654,9 ток/с, body+lm_head", 1654.9, gflops_body_emb),
    ]
    for label, tok, g in rows:
        t = tf(tok, g)
        print(f"{label:42s}: {t:.4f} TFLOPS, MFU {t / peak * 100:.3f}%, шаг {tokens_step / tok:.2f} с")
    assert abs(tf(588, gflops_body) - 0.1509984) < 1e-5
    assert abs(tf(1654.9, gflops_body) - 0.42497832) < 1e-5
    assert abs(tf(1654.9, gflops_body_emb) - 0.79096) < 1e-4

    for target in (1.0, 100.0):
        for gname, g in (("body", gflops_body), ("body+emb", gflops_body_emb)):
            tok = target * 1e3 / g
            print(f"{target:g} TFLOPS ({gname}): {tok:.1f} ток/с, шаг {tokens_step / tok:.2f} с")
            assert tok > 0
    tok_1tf_body = 1e3 / gflops_body
    step_1tf_body = tokens_step / tok_1tf_body
    step_1tf_emb = tokens_step / (1e3 / gflops_body_emb)
    print(f"1 TFLOPS: body -> {tok_1tf_body:.1f} ток/с / {step_1tf_body:.1f} с/шаг; body+emb -> {1e3 / gflops_body_emb:.1f} ток/с / {step_1tf_emb:.1f} с/шаг")
    assert abs(tok_1tf_body - 3894.08) < 0.1
    assert abs(step_1tf_body - 67.32) < 0.05
    assert abs(step_1tf_emb - 125.34) < 0.05

    tok_peak = peak * 1e3 / gflops_body
    print(f"пик 98,2 TFLOPS (body): {tok_peak:.0f} ток/с, шаг {tokens_step / tok_peak:.4f} с")
    assert abs(tok_peak - 382398.75) < 1.0
    assert abs(tokens_step / tok_peak - 0.6855) < 0.001
    assert abs(100 * 1e3 / gflops_body - 389408.1) < 0.1

    print("\n== 2. Логированная метрика 0,146 TFLOPS @588 ==")
    g_logged = 0.146 * 1e3 / 588
    n_implied = g_logged / 6 * 1e3  # M
    print(f"0,146 TFLOPS / 588 = {g_logged:.4f} GFLOP/ток -> при 6N N={n_implied:.2f}M (не 42,8M и не 80,25M)")
    assert abs(g_logged - 0.248299) < 1e-5
    assert abs(n_implied - 41.383) < 0.01

    print("\n== 3. Лидер (ADR-019:256: 4,13 TFLOPS / 1370 ток/с / 1,01B) ==")
    g_leader_1370 = 4.13 * 1e3 / 1370
    g_leader_1389 = 4.13 * 1e3 / 1389.6
    print(f"4,13 / 1370 = {g_leader_1370:.4f} GFLOP/ток -> 6N N={g_leader_1370 / 6 * 1e3:.1f}M или 3N N={g_leader_1370 / 3 * 1e3:.1f}M")
    print(f"4,13 / 1389,6 = {g_leader_1389:.4f} GFLOP/ток -> 6N N={g_leader_1389 / 6 * 1e3:.1f}M или 3N N={g_leader_1389 / 3 * 1e3:.1f}M")
    print(f"6N×1,01B @1370 = {1370 * 6 * 1.01e9 / 1e12:.3f} TFLOPS; @1389,6 = {1389.6 * 6 * 1.01e9 / 1e12:.3f} TFLOPS")
    print(f"3N×1,01B @377 = {377 * 3 * 1.01e9 / 1e12:.3f} TFLOPS = {377 * 3 * 1.01e9 / 1e12 / peak * 100:.3f}% MFU (stack-tradeoffs:1,16%)")
    assert abs(4.13 / peak * 100 - 4.206) < 0.01
    assert abs(g_leader_1370 - 3.0146) < 0.0001
    assert abs(g_leader_1389 - 2.9721) < 0.0001
    assert abs(1370 * 6 * 1.01e9 / 1e12 - 8.3022) < 1e-3
    assert abs(377 * 3 * 1.01e9 / 1e12 / peak * 100 - 1.1632) < 0.001

    print("\n== 4. Термический конфаундер, протокол GB10-ACC-1 и разрыв с потолком ==")
    ratio_tok = 1654.9 / 588
    ratio_step = 446 / 158.9
    step_at_588 = tokens_step / 588
    print(f"1654,9 / 588 = {ratio_tok:.3f}×; 446 / 158,9 = {ratio_step:.3f}×; шаг при 588 = {step_at_588:.2f} с")
    assert abs(ratio_tok - 2.814) < 0.002
    assert abs(step_at_588 - 445.82) < 0.1
    flops_step_t = tokens_step * gflops_body / 1e3  # TFLOP
    ideal_s = flops_step_t / peak
    gap = 446 / ideal_s
    print(f"FLOPs/шаг = {flops_step_t:.2f} TFLOP; идеал 98,2 TF = {ideal_s:.3f} с; фактически 446 с -> разрыв {gap:.0f}×; холодный 158,9 с -> {158.9 / ideal_s:.0f}×")
    assert abs(flops_step_t - 67.3186) < 1e-3
    assert abs(ideal_s - 0.6855) < 1e-3
    assert abs(gap - 650.6) < 0.5
    # Арифметика нового протокола: compile-шаг + W=5 прогрева + N=10 окно.
    warmup, window = 5, 10
    first_measured_step = 1 + warmup + 1  # шаг 1 — compile, затем W прогретых, затем окно
    print(f"GB10-ACC-1: compile=шаг 1; W={warmup} прогретых; окно N={window}; первый измеряемый шаг = {first_measured_step}; tokens_per_step = {tokens_step}")
    assert warmup >= 3 and window >= 10
    assert tokens_step == 262_144
    check_acceptance_protocol()

    print("\n== 5. Токены на шаг при --micro-batch 4 ==")
    seq = 8_192
    micro = 4
    for accum in (8, 16, 32):
        tps = micro * seq * accum
        print(f"micro={micro} × seq={seq} × accum={accum} = {tps:,} ток/шаг".replace(",", " "))
    assert micro * seq * 8 == 262_144
    assert micro * seq * 16 == 524_288
    extra = (524_288 - 262_144) * 121
    planned = 1658 * 262_144
    print(f"если accum остался 16: 121 шаг добавит +{extra:,} токенов; итог {planned + extra:,} против плана {planned:,} (+{extra / planned * 100:.2f}%)".replace(",", " "))
    assert extra == 31_719_424
    assert planned == 434_634_752
    assert abs(extra / planned * 100 - 7.30) < 0.01

    print("\n== 6. Память B=4 ==")
    pool = 0.72 * 121.7
    peak_mem = 82.5
    print(f"0,72 × 121,7 = {pool:.1f} ГиБ; запас до пика 82,5 = {pool - peak_mem:.1f} ГиБ ({((pool - peak_mem) / pool * 100):.1f}%)")
    print(f"оценка из ADR-019:237: 27–45 ГБ -> фактический замер 82,5 ГиБ выше верхней оценки в {peak_mem / 45:.2f}×")
    assert abs(pool - 87.624) < 0.01
    assert abs(pool - peak_mem - 5.124) < 0.01

    print("\n== 7. Закономерности плана (SPEED-PATH) ==")
    print("SPEED-PATH:79 суммарная оценка 1,3–1,6×; :94 порядок начинается с профиля; :98 профиль не запускался.")
    print("Все проверки пройдены.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
