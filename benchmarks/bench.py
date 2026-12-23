"""Benchmark tables for lpithresh-lab (all exact Fractions)."""

from fractions import Fraction as F

from lpithresh.core import (
    bayes_optimal, cond_appoint_time, ever_cross_single, ever_cross_team,
    fixed_time, fixed_time_from_dists, gains_of, magnitude_dists,
    rotation_scenarios, score_pmf, sequential, sequential_mixture,
    team_fixed_time, weighted_score_pmf,
)

GOOD = (F(3, 4), F(1, 2), F(1, 4))       # one suitable leader
NONE = (F(1, 2), F(2, 5), F(3, 10))      # nobody suitable
H, D = 12, 8                             # horizon / appoint deadline


def pc(x):
    return f"{float(x) * 100:6.2f}%"


def fl(x):
    return f"{float(x):7.4f}"


def table1():
    print("== 1. Aggregation at fixed time (GOOD team, always appoint) ==")
    print("  t   P(suitable) P(harmful) P(tie top) E[gain/episode]")
    for t in (1, 2, 3, 4, 6, 8, 10, 12):
        suit, harm, tie, gain = fixed_time(GOOD, t)
        print(f" {t:2d}   {pc(suit)}    {pc(harm)}   {pc(tie)}    {fl(gain)}")


def table2():
    print("\n== 2. Sequential policies, H=12 D=8: GOOD vs NONE ==")
    print("policy        | GOOD suit harm none gain E[t|app] |"
          " NONE harm none gain")
    pols = [("immediate", ("immediate", None, None)),
            ("aggregate@8", ("aggregate", None, None)),
            ("leaderless", ("leaderless", None, None))]
    pols += [(f"abs{tau}", ("threshold", tau, None)) for tau in range(1, 7)]
    pols += [(f"margin{tau}", ("threshold", None, tau)) for tau in (2, 4, 6)]
    pols += [(f"abs{tau}+m{tau}", ("threshold", tau, tau))
             for tau in range(1, 5)]
    for name, pol in pols:
        a = sequential(GOOD, gains_of(GOOD), pol, H, D)
        b = sequential(NONE, gains_of(NONE), pol, H, D)
        ct = cond_appoint_time(a)
        print(f"{name:13s} | {pc(a[0])} {pc(a[1])} {pc(a[2])} {fl(a[3])} "
              f"{fl(ct) if ct is not None else '      -'} | "
              f"{pc(b[1])} {pc(b[2])} {fl(b[3])}")


def table3():
    print("\n== 3. Bayes-optimal stopping vs threshold rules ==")
    print("prior: each agent best w.p. (1-pn)/3, nobody suitable w.p. pn")
    pols = [("immediate", ("immediate", None, None)),
            ("aggregate", ("aggregate", None, None))]
    pols += [(f"abs{tau}", ("threshold", tau, None)) for tau in range(1, 7)]
    pols += [(f"margin{tau}", ("threshold", None, tau)) for tau in (2, 4, 6)]
    pols += [(f"abs{tau}+m{tau}", ("threshold", tau, tau))
             for tau in range(1, 5)]
    for pn in (F(0), F(1, 4), F(1, 2), F(3, 4)):
        sc = rotation_scenarios(F(3, 4), F(1, 2), F(1, 4), NONE, pn)
        value, first = bayes_optimal(sc, H, D)
        scored = [(name, sequential_mixture(sc, pol, H, D)[3])
                  for name, pol in pols]
        best_name, best_gain = max(scored, key=lambda z: z[1])
        print(f"pn={float(pn):.2f} bayes={fl(value)} first={first} "
              f"best-rule={best_name} gain={fl(best_gain)} "
              f"ratio={float(best_gain / value) * 100:.1f}% "
              f"gap={fl(value - best_gain)}")
        for name, gain in scored:
            print(f"    {name:10s} {fl(gain)}")


def table4():
    print("\n== 4. Ability gap census: optimal absolute threshold ==")
    print("team (1/2+d, 1/2, 1/2-d); single scenario, H=12 D=8")
    for delta in (F(1, 20), F(1, 10), F(3, 20), F(1, 5), F(1, 4)):
        p = (F(1, 2) + delta, F(1, 2), F(1, 2) - delta)
        g = gains_of(p)
        vals = [(tau, sequential(p, g, ("threshold", tau, None), H, D)[3])
                for tau in range(1, 8)]
        best_tau, best_gain = max(vals, key=lambda z: z[1])
        print(f"d={float(delta):.2f} best abs tau={best_tau} gain={fl(best_gain)} "
              f"abs2={fl(vals[1][1])} margin2="
              f"{fl(sequential(p, g, ('threshold', None, 2), H, D)[3])} "
              f"aggregate={fl(sequential(p, g, ('aggregate', None, None), H, D)[3])} "
              f"immediate={fl(sequential(p, g, ('immediate', None, None), H, D)[3])}")
    print("evaluator flip noise e on GOOD team (observed p compressed):")
    for e in (F(0), F(1, 10), F(1, 5), F(3, 10), F(2, 5)):
        obs = tuple(p * (1 - e) + (1 - p) * e for p in GOOD)
        print(f"  e={float(e):.1f} obs={[float(x) for x in obs]} "
              f"fixed@8 suit={pc(fixed_time(obs, 8, gains_of(GOOD))[0])} "
              f"abs2 gain={fl(sequential(obs, gains_of(GOOD), ('threshold', 2, None), H, D)[3])}")


def table5():
    print("\n== 5. Evaluator bias on the middle agent (true GOOD) ==")
    g = gains_of(GOOD)
    for b in (F(0), F(1, 10), F(1, 5), F(1, 4), F(3, 10), F(2, 5)):
        obs = (GOOD[0], min(F(1), GOOD[1] + b), GOOD[2])
        a = sequential(obs, g, ("threshold", 2, None), H, D)
        print(f"bias={float(b):.2f} obs_mid={float(obs[1]):.2f} "
              f"fixed@8 suit={pc(fixed_time(obs, 8, g)[0])} "
              f"abs2 suit={pc(a[0])} harm={pc(a[1])} gain={fl(a[3])}")
    obs = (F(3, 4), F(4, 5), F(1, 4))
    print("bias 0.30 (observed mid beats true best): P(suitable) by t =",
          {t: pc(fixed_time(obs, t, g)[0]).strip()
           for t in (1, 4, 8, 16, 32)})


def table6():
    print("\n== 6. Drift: best agent swaps after episode 6, decide at 12 ==")
    sched = [(F(3, 4), F(1, 4), F(1, 2))] * 6 + \
            [(F(1, 4), F(3, 4), F(1, 2))] * 6
    g_final = gains_of(sched[-1])
    variants = [("cumulative", [F(1)] * 12),
                ("window6", [F(0)] * 6 + [F(1)] * 6),
                ("window3", [F(0)] * 9 + [F(1)] * 3),
                ("decay1/2", [F(1, 2) ** (11 - t) for t in range(12)]),
                ("last only", [F(0)] * 11 + [F(1)])]
    for name, weights in variants:
        dists = [weighted_score_pmf([s[i] for s in sched], weights)
                 for i in range(3)]
        suit, harm, _, gain = fixed_time_from_dists(dists, g_final)
        print(f"{name:11s} suit={pc(suit)} harm={pc(harm)} gain/ep={fl(gain)}")


def table7():
    print("\n== 7. Team size: pick accuracy and false threshold crossing ==")
    print("one best p=3/4, others p=1/2, fixed t=8; crossing tau=3 D=8 p=1/2")
    for n in range(2, 11):
        print(f"n={n:2d} P(pick best)={pc(team_fixed_time(n, F(3, 4), F(1, 2), 8))} "
              f"P(someone ever crosses)={pc(ever_cross_team(n, F(1, 2), 3, D))}")
    for tau in (2, 3, 4):
        ever = ever_cross_single(F(1, 2), tau, D)
        at_d = sum(pr for s, pr in score_pmf(D, F(1, 2)).items() if s >= tau)
        print(f"single p=1/2 tau={tau}: ever-by-8={pc(ever)} "
              f"at-8={pc(at_d)} inflation x{float(ever / at_d):.2f}")


def table8():
    print("\n== 8. Raw magnitude vs sign-only LPI summary ==")
    print("episode magnitude 2 w.p. 1/2 else 1; lab token constants: "
          "raw trajectory 2000 tok/episode, LPI summary 20 tok/agent")
    g = gains_of(GOOD)
    regimes = [("magnitude uninformative", F(1, 2)),
               ("magnitude ~ quality", (F(3, 4), F(1, 2), F(1, 4))),
               ("magnitude anti-quality", (F(1, 4), F(1, 2), F(3, 4)))]
    for label, p_big in regimes:
        for t in (4, 8):
            raw = fixed_time_from_dists(magnitude_dists(GOOD, t, p_big, True), g)
            sign = fixed_time_from_dists(
                magnitude_dists(GOOD, t, p_big, False), g)
            print(f"{label:26s} t={t} raw suit={pc(raw[0])} "
                  f"tokens={2000 * t} | sign suit={pc(sign[0])} "
                  f"tokens={20 * 3}")


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table4()
    table5()
    table6()
    table7()
    table8()
