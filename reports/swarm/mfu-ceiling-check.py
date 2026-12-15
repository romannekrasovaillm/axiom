#!/usr/bin/env python3
"""Independent arithmetic check for reports/swarm/mfu-ceiling.md (offer-11).

Convention checked: FLOPs_token = 6 * N_active (fwd+bwd), MFU = TFLOPS / peak_bf16.
Inputs (facts from task/ADR-019, not re-read from GB10 host):
  our model: N_active=42.8M (43.39M per PLAN-INTELLIGENCE-20261213.md:38),
             total=199.46M, active+embedding=80.25M;
  base: 588 tok/s, reported tflops_achieved=0.146, mfu=None;
  leader: 1389.6 tok/s, 4.13 TFLOPS, mfu=0.042; peak_bf16=98.2 TFLOPS.
"""

PEAK = 98.2
N_ACTIVE = 42.8e6
N_ACTIVE_PLAN = 43.39e6
N_TOTAL = 199.46e6
N_ACTIVE_EMB = 80.25e6
TOK_S_BASE = 588.0
TOK_S_BEST = 1654.9
LEADER_TOK_S = 1389.6
LEADER_TFLOPS = 4.13
LEADER_MFU = 0.042
TOKENS_STEP = 262144


def gflop_per_token(n: float) -> float:
    return 6.0 * n / 1e9


def tflops(n: float, tok_s: float) -> float:
    return gflop_per_token(n) * tok_s / 1000.0


def mfu_pct(tf: float) -> float:
    return tf / PEAK * 100.0


def main() -> None:
    print(f"peak_bf16 = {PEAK} TFLOPS")
    print("\n== Our model: N variants ==")
    for name, n in [
        ("active 42.8M", N_ACTIVE),
        ("active 43.39M (plan)", N_ACTIVE_PLAN),
        ("active+emb 80.25M", N_ACTIVE_EMB),
        ("total 199.46M", N_TOTAL),
    ]:
        g = gflop_per_token(n)
        t588 = tflops(n, TOK_S_BASE)
        t1655 = tflops(n, TOK_S_BEST)
        print(
            f"{name:24s} 6N={g:.4f} GFLOP/tok | "
            f"@588={t588:.4f} TF ({mfu_pct(t588):.3f}%) | "
            f"@1655={t1655:.4f} TF ({mfu_pct(t1655):.3f}%) | "
            f"tok/s for 98.2={PEAK * 1000 / g:.0f}"
        )

    print("\n== Reported baseline 0.146 TFLOPS @ 588 tok/s ==")
    g_rep = 0.146e12 / TOK_S_BASE / 1e9
    n_rep = 0.146e12 / TOK_S_BASE / 6 / 1e6
    tok_implied = 0.146e12 / (6 * N_ACTIVE)
    print(f"implied GFLOP/tok = {g_rep:.4f}; implied N_active(6N) = {n_rep:.2f}M")
    print(f"if N=42.8M, implied tok/s = {tok_implied:.2f}; MFU(0.146/98.2)={0.146/PEAK*100:.3f}%")

    print("\n== Leader consistency ==")
    g_leader = LEADER_TFLOPS * 1e12 / LEADER_TOK_S / 1e9
    print(f"4.13 TFLOPS / 1389.6 tok/s = {g_leader:.3f} GFLOP/tok")
    print(f"  -> 6N active = {g_leader * 1e9 / 6 / 1e6:.1f}M")
    print(f"  -> 3N total  = {g_leader * 1e9 / 3 / 1e6:.1f}M")
    print(f"4.13 / 0.042 = {LEADER_TFLOPS / LEADER_MFU:.2f} TFLOPS (peak check)")
    g6_total = 6 * 1.01e9 / 1e9
    g3_total = 3 * 1.01e9 / 1e9
    print(f"6N total 1.01B = {g6_total:.3f} GFLOP/tok -> @1389.6 = {g6_total * LEADER_TOK_S / 1000:.3f} TF ({g6_total * LEADER_TOK_S / 1000 / PEAK * 100:.2f}% MFU)")
    print(f"3N total 1.01B = {g3_total:.3f} GFLOP/tok -> @1389.6 = {g3_total * LEADER_TOK_S / 1000:.3f} TF ({g3_total * LEADER_TOK_S / 1000 / PEAK * 100:.2f}% MFU)")
    print(f"6.257 GFLOP/tok @1389.6 = {6.257 * LEADER_TOK_S / 1000:.3f} TFLOPS; @4.13 TFLOPS needs {4.13 * 1000 / 6.257:.1f} tok/s")
    print(f"377 tok/s 1.01B: 6N={6 * 1.01e9 * 377 / 1e12:.3f} TF ({6 * 1.01e9 * 377 / 1e12 / PEAK * 100:.2f}% MFU); "
          f"3N={3 * 1.01e9 * 377 / 1e12:.3f} TF ({3 * 1.01e9 * 377 / 1e12 / PEAK * 100:.2f}% MFU)")

    print("\n== Targets for our model (N_active=42.8M, 0.2568 GFLOP/tok) ==")
    g = gflop_per_token(N_ACTIVE)
    for target in [4.13, 10.0, 98.2, 100.0]:
        tok_s = target * 1000 / g
        step_s = TOKENS_STEP / tok_s
        print(
            f"target {target:6.2f} TF -> {tok_s:10.0f} tok/s | "
            f"{step_s:7.3f} s/step | x{tok_s / TOK_S_BASE:6.1f} vs 588 | "
            f"x{tok_s / TOK_S_BEST:5.1f} vs 1655 | MFU {target / PEAK * 100:6.1f}%"
        )
    step_tflop = g * TOKENS_STEP / 1e3
    print(f"step work @42.8M: {step_tflop:.1f} TFLOP; 98.2 TF ideal step: {step_tflop / PEAK:.3f} s")
    print(f"actual step @588: {TOKENS_STEP / TOK_S_BASE:.1f} s (446 s); @1655: {TOKENS_STEP / TOK_S_BEST:.1f} s")
    print(f"1B tokens hours: @588={1e9 / TOK_S_BASE / 3600:.1f} h; @1655={1e9 / TOK_S_BEST / 3600:.1f} h; @2500={1e9 / 2500 / 3600:.1f} h")
    print(f"500M dense 6N=3.0 GFLOP/tok: @1650={3.0 * 1650 / 1000:.2f} TF ({3.0 * 1650 / 1000 / PEAK * 100:.2f}% MFU); "
          f"for 100 TF at 1650 tok/s need {100e12 / (6 * 1650) / 1e9:.1f}B active")


if __name__ == "__main__":
    main()
