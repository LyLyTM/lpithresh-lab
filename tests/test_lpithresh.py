import unittest
from fractions import Fraction as F

from lpithresh.core import (
    bayes_optimal, cond_appoint_time, ever_cross_single, ever_cross_team,
    fixed_time, fixed_time_from_dists, gains_of, magnitude_dists,
    rotation_scenarios, score_pmf, sequential, sequential_mixture,
    team_fixed_time, weighted_score_pmf,
)

GOOD = (F(3, 4), F(1, 2), F(1, 4))
NONE = (F(1, 2), F(2, 5), F(3, 10))
H, D = 12, 8


class TestBasics(unittest.TestCase):
    def test_score_pmf_sums_to_one_and_mean(self):
        dist = score_pmf(8, F(3, 4))
        self.assertEqual(sum(dist.values()), F(1))
        mean = sum(s * pr for s, pr in dist.items())
        self.assertEqual(mean, 8 * (2 * F(3, 4) - 1))

    def test_fixed_time_probabilities_sum_to_one(self):
        for t in (1, 2, 5, 8):
            suit, harm, tie, _ = fixed_time(GOOD, t)
            self.assertEqual(suit + harm, F(1))
            self.assertTrue(F(0) <= tie <= F(1))

    def test_aggregation_improves_suitable_pick(self):
        picks = [fixed_time(GOOD, t)[0] for t in (1, 2, 4, 8, 12)]
        self.assertEqual(picks, sorted(picks))
        self.assertGreater(picks[-1], F(4, 5))

    def test_weighted_pmf_sums_to_one(self):
        dist = weighted_score_pmf([F(3, 4)] * 6,
                                   [F(1, 2) ** k for k in range(6)])
        self.assertEqual(sum(dist.values()), F(1))


class TestSequential(unittest.TestCase):
    def test_metrics_probabilities_sum_to_one(self):
        policies = [("immediate", None, None), ("aggregate", None, None),
                    ("leaderless", None, None), ("threshold", 2, None),
                    ("threshold", None, 2), ("threshold", 2, 2)]
        for pol in policies:
            m = sequential(GOOD, gains_of(GOOD), pol, H, D)
            self.assertEqual(m[0] + m[1] + m[2], F(1), pol)

    def test_immediate_equals_fixed_time_1(self):
        m = sequential(GOOD, gains_of(GOOD), ("immediate", None, None), H, D)
        suit, harm, _, gain_ep = fixed_time(GOOD, 1)
        self.assertEqual(m[0], suit)
        self.assertEqual(m[1], harm)
        self.assertEqual(m[3], (H - 1) * gain_ep)
        self.assertEqual(cond_appoint_time(m), F(1))

    def test_aggregate_equals_fixed_time_deadline(self):
        m = sequential(GOOD, gains_of(GOOD), ("aggregate", None, None), H, D)
        suit, harm, _, gain_ep = fixed_time(GOOD, D)
        self.assertEqual(m[0], suit)
        self.assertEqual(m[1], harm)
        self.assertEqual(m[3], (H - D) * gain_ep)

    def test_unreachable_threshold_never_appoints(self):
        m = sequential(GOOD, gains_of(GOOD), ("threshold", D + 1, None), H, D)
        self.assertEqual(m[2], F(1))
        self.assertEqual(m[3], F(0))
        self.assertIsNone(cond_appoint_time(m))

    def test_margin_parity_identity(self):
        # All S_i share the parity of t, so margins are always even:
        # margin tau and tau+1 (tau odd) are the same policy.
        for odd in (1, 3, 5):
            a = sequential(GOOD, gains_of(GOOD), ("threshold", None, odd), H, D)
            b = sequential(GOOD, gains_of(GOOD),
                           ("threshold", None, odd + 1), H, D)
            self.assertEqual(a, b)

    def test_threshold_protects_when_nobody_suitable(self):
        agg = sequential(NONE, gains_of(NONE), ("aggregate", None, None), H, D)
        thr = sequential(NONE, gains_of(NONE), ("threshold", 3, None), H, D)
        self.assertEqual(agg[1], F(1))          # always appoints, always harmful
        self.assertLess(thr[1], agg[1])
        self.assertGreater(thr[3], agg[3])      # less negative total gain

    def test_earlier_appointment_can_beat_better_accuracy(self):
        # Aggregate@8 picks better but serves only H-D episodes.
        imm = sequential(GOOD, gains_of(GOOD), ("immediate", None, None), H, D)
        agg = sequential(GOOD, gains_of(GOOD), ("aggregate", None, None), H, D)
        self.assertLess(imm[0], agg[0])
        self.assertGreater(imm[3], agg[3])


class TestBayes(unittest.TestCase):
    def test_rotation_priors_sum_to_one(self):
        sc = rotation_scenarios(F(3, 4), F(1, 2), F(1, 4), NONE, F(1, 4))
        self.assertEqual(sum(s[0] for s in sc), F(1))

    def test_bayes_upper_bounds_threshold_policies(self):
        sc = rotation_scenarios(F(3, 4), F(1, 2), F(1, 4), NONE, F(1, 2))
        value, first = bayes_optimal(sc, H, D)
        self.assertEqual(first, "wait")
        for pol in [("immediate", None, None), ("aggregate", None, None),
                    ("threshold", 2, None), ("threshold", 3, None),
                    ("threshold", None, 2), ("threshold", 2, 2),
                    ("leaderless", None, None)]:
            m = sequential_mixture(sc, pol, H, D)
            self.assertGreaterEqual(value, m[3], pol)

    def test_bayes_value_falls_as_none_prior_rises(self):
        values = []
        for pn in (F(0), F(1, 2), F(3, 4)):
            sc = rotation_scenarios(F(3, 4), F(1, 2), F(1, 4), NONE, pn)
            values.append(bayes_optimal(sc, H, D)[0])
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertGreater(values[-1], F(0))


class TestBiasDriftTeam(unittest.TestCase):
    def test_evaluator_bias_amplified_by_aggregation(self):
        # Observed mid agent (4/5) beats the truly best (3/4): more
        # episodes make the wrong pick more certain, not less.
        obs = (F(3, 4), F(4, 5), F(1, 4))
        g = gains_of(GOOD)
        early = fixed_time(obs, 1, g)[0]
        late = fixed_time(obs, 16, g)[0]
        self.assertLess(late, early)

    def test_window_beats_cumulative_under_drift(self):
        sched = [(F(3, 4), F(1, 4), F(1, 2))] * 6 + \
                [(F(1, 4), F(3, 4), F(1, 2))] * 6
        g_final = gains_of(sched[-1])
        cum = fixed_time_from_dists(
            [weighted_score_pmf([s[i] for s in sched], [F(1)] * 12)
             for i in range(3)], g_final)
        win = fixed_time_from_dists(
            [weighted_score_pmf([s[i] for s in sched],
                                [F(0)] * 9 + [F(1)] * 3)
             for i in range(3)], g_final)
        self.assertGreater(win[0], cum[0])

    def test_team_fixed_time_matches_enumeration(self):
        p = (F(3, 4), F(1, 2), F(1, 2))
        self.assertEqual(team_fixed_time(3, F(3, 4), F(1, 2), 8),
                         fixed_time(p, 8)[0])

    def test_team_size_erodes_pick_and_inflates_crossing(self):
        accs = [team_fixed_time(n, F(3, 4), F(1, 2), 8) for n in (2, 4, 8)]
        self.assertEqual(accs, sorted(accs, reverse=True))
        crosses = [ever_cross_team(n, F(1, 2), 3, D) for n in (1, 3, 8)]
        self.assertEqual(crosses, sorted(crosses))
        self.assertEqual(crosses[0], ever_cross_single(F(1, 2), 3, D))

    def test_optional_stopping_inflates_crossing(self):
        ever = ever_cross_single(F(1, 2), 3, D)
        at_deadline = sum(pr for s, pr in score_pmf(D, F(1, 2)).items()
                          if s >= 3)
        self.assertGreater(ever, at_deadline)

    def test_sign_summary_vs_raw_magnitude(self):
        g = gains_of(GOOD)
        sign = fixed_time_from_dists(magnitude_dists(GOOD, 8, F(1, 2), False), g)
        # sign summary at t=8 is exactly the plain LPI model
        self.assertEqual(sign[0], fixed_time(GOOD, 8)[0])
        # magnitude independent of quality is pure noise: sign wins
        raw_noise = fixed_time_from_dists(
            magnitude_dists(GOOD, 8, F(1, 2), True), g)
        self.assertLess(raw_noise[0], sign[0])
        # magnitude correlated with quality carries signal: raw wins
        raw_info = fixed_time_from_dists(
            magnitude_dists(GOOD, 8, (F(3, 4), F(1, 2), F(1, 4)), True), g)
        self.assertGreater(raw_info[0], sign[0])


if __name__ == "__main__":
    unittest.main()
