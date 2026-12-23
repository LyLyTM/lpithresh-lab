"""Exact toy models of threshold-based leader selection.

Lab-defined model (not a reproduction of any paper): a team of agents,
each with a hidden leadership quality p_i.  After every episode an
evaluator emits a Leadership Performance Index (LPI) increment
x_i in {+1, -1} with P(x_i = +1) = p_i (observed).  The accumulated
LPI is S_i(t) = sum of increments.  Appointing agent i after episode t
earns gain g_i = p_i(true) - 1/2 per remaining episode of a horizon H;
staying leaderless earns 0.  An agent is *suitable* iff g_i > 0.

Policies compared: appoint immediately on episode 1, appoint the
cumulative argmax at a deadline (aggregation, no threshold), appoint
as soon as the top accumulated LPI crosses an absolute threshold,
as soon as the margin over the runner-up crosses a threshold, both,
or never.  A Bayes-optimal stopping DP over a prior of scenarios
(which agent is best / nobody suitable) upper-bounds every policy
that sees only the LPI history.

Every probability and expectation is a Fraction.  Standard library
only.
"""

from bisect import bisect_left
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb

F = Fraction
ZERO = F(0)
ONE = F(1)


# ---------------------------------------------------------------- basics

def binom_pmf(n, p, k):
    """P(K = k) for K ~ Binomial(n, p), exact."""
    if k < 0 or k > n:
        return ZERO
    return F(comb(n, k)) * p ** k * (ONE - p) ** (n - k)


def score_pmf(t, p):
    """Distribution of accumulated LPI S = 2K - t after t episodes."""
    return {2 * k - t: binom_pmf(t, p, k) for k in range(t + 1)}


def gains_of(p_true):
    return tuple(p - F(1, 2) for p in p_true)


def _argmax_credit(scores):
    """Uniform tie-split credit over argmax positions."""
    top = max(scores)
    winners = [i for i, s in enumerate(scores) if s == top]
    return {i: F(1, len(winners)) for i in winners}, len(winners) > 1


# ------------------------------------------------------- fixed-time choice

def fixed_time_from_dists(dists, gains):
    """Appoint argmax of independent per-agent score distributions.

    Returns (p_suitable, p_harmful, p_tie_at_top, expected gain/episode).
    Exact CDF form: for agent i at value v, each other agent is below
    v with prob a_j or tied at v with prob b_j; enumerating tie
    subsets gives the uniform tie-split credit without enumerating
    the joint distribution (which explodes for decay-weighted sums).
    """
    n = len(dists)
    # per agent: sorted values, probs, and prefix prob strictly below
    tables = []
    for dist in dists:
        values = sorted(dist)
        probs = [dist[v] for v in values]
        belows = []
        below = ZERO
        for pr in probs:
            belows.append(below)
            below += pr
        tables.append((values, probs, belows))

    def below_equal(j, v):
        values, probs, belows = tables[j]
        idx = bisect_left(values, v)
        if idx < len(values) and values[idx] == v:
            return belows[idx], probs[idx]
        if idx < len(values):
            return belows[idx], ZERO
        return ONE, ZERO

    credits = [ZERO] * n
    p_unique_top = ZERO
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for value, pr in zip(tables[i][0], tables[i][1]):
            if pr == 0:
                continue
            stats = [below_equal(j, value) for j in others]
            unique = pr
            for a_j, _ in stats:
                unique *= a_j
            p_unique_top += unique
            for mask in range(1 << len(others)):
                term = pr
                tied = 0
                for k, (a_j, b_j) in enumerate(stats):
                    if mask >> k & 1:
                        term *= b_j
                        tied += 1
                    else:
                        term *= a_j
                credits[i] += term / (tied + 1)
    p_suit = sum(c for c, g in zip(credits, gains) if g > 0)
    p_harm = sum(c for c, g in zip(credits, gains) if g <= 0)
    exp_gain = sum(c * g for c, g in zip(credits, gains))
    return p_suit, p_harm, ONE - p_unique_top, exp_gain


def fixed_time(p_obs, t, gains=None):
    """Cumulative-LPI argmax after exactly t episodes (always appoint)."""
    if gains is None:
        gains = gains_of(p_obs)
    return fixed_time_from_dists([score_pmf(t, p) for p in p_obs], gains)


def weighted_score_pmf(p_schedule, weights):
    """Distribution of sum_t w_t x_t for one agent.

    p_schedule[t] = P(x_t = +1); weights are Fractions.  Convolution.
    """
    dist = {ZERO: ONE}
    for p, w in zip(p_schedule, weights):
        nxt = {}
        for value, pr in dist.items():
            nxt[value + w] = nxt.get(value + w, ZERO) + pr * p
            nxt[value - w] = nxt.get(value - w, ZERO) + pr * (ONE - p)
        dist = nxt
    return dist


def magnitude_dists(p_obs, t, p_big, raw):
    """Per-agent score distribution when episodes carry magnitude.

    Each episode: sign +1 w.p. p_i, magnitude 2 w.p. p_big else 1.
    p_big may be a scalar (magnitude uninformative about quality) or a
    per-agent tuple (magnitude correlated with quality).  raw=True
    keeps magnitude; raw=False is the sign-only LPI summary.
    """
    if not isinstance(p_big, (tuple, list)):
        p_big = tuple([p_big] * len(p_obs))
    dists = []
    for p, p_big_i in zip(p_obs, p_big):
        step = {}
        for sign, ps in ((1, p), (-1, ONE - p)):
            for mag, pm in ((2, p_big_i), (1, ONE - p_big_i)):
                value = sign * mag if raw else sign
                step[value] = step.get(value, ZERO) + ps * pm
        dist = {0: ONE}
        for _ in range(t):
            nxt = {}
            for value, pr in dist.items():
                for dv, dp in step.items():
                    nxt[value + dv] = nxt.get(value + dv, ZERO) + pr * dp
            dist = nxt
        dists.append(dist)
    return dists


# ---------------------------------------------------- sequential policies
# Policy encoding: (kind, tau_abs, tau_margin)
#   kind "immediate": appoint argmax after episode 1
#   kind "aggregate": appoint argmax at deadline, whatever the LPI
#   kind "threshold": appoint argmax as soon as max S >= tau_abs
#                     (if tau_abs is not None) and margin >= tau_margin
#                     (if tau_margin is not None); if never triggered
#                     by the deadline, stay leaderless
#   kind "leaderless": never appoint
#
# Metrics tuple: (p_suitable, p_harmful, p_none, expected total gain,
#                 expected appoint time * P(appoint))

def _triggered(policy, scores):
    kind, tau_abs, tau_margin = policy
    if kind != "threshold":
        return False
    ordered = sorted(scores, reverse=True)
    if tau_abs is not None and ordered[0] < tau_abs:
        return False
    if tau_margin is not None and ordered[0] - ordered[1] < tau_margin:
        return False
    return True


@lru_cache(maxsize=None)
def sequential(p_obs, gains, policy, horizon, deadline):
    """Exact metrics of a sequential appointment policy in one scenario."""
    n = len(p_obs)
    kind = policy[0]
    outcomes = list(product((1, -1), repeat=n))
    outcome_prob = []
    for x in outcomes:
        pr = ONE
        for xi, p in zip(x, p_obs):
            pr *= p if xi == 1 else (ONE - p)
        outcome_prob.append(pr)

    def appoint_metrics(t, scores):
        credit, _ = _argmax_credit(scores)
        p_suit = sum(c for i, c in credit.items() if gains[i] > 0)
        p_harm = sum(c for i, c in credit.items() if gains[i] <= 0)
        exp_gain = (horizon - t) * sum(c * gains[i] for i, c in credit.items())
        return (p_suit, p_harm, ZERO, exp_gain, F(t))

    none_metrics = (ZERO, ZERO, ONE, ZERO, ZERO)

    @lru_cache(maxsize=None)
    def rec(t, scores):
        # t episodes already observed; decide before episode t+1
        if kind == "leaderless":
            return none_metrics
        if t >= 1 and (kind == "immediate" or _triggered(policy, scores)):
            return appoint_metrics(t, scores)
        if t >= deadline:
            if kind == "aggregate":
                return appoint_metrics(t, scores)
            return none_metrics
        acc = [ZERO] * 5
        for x, pr in zip(outcomes, outcome_prob):
            if pr == 0:
                continue
            nxt = tuple(s + xi for s, xi in zip(scores, x))
            sub = rec(t + 1, nxt)
            for j in range(5):
                acc[j] += pr * sub[j]
        return tuple(acc)

    return rec(0, tuple([0] * n))


def sequential_mixture(scenarios, policy, horizon, deadline):
    """Metrics averaged over scenarios [(prior, p_obs, gains), ...]."""
    acc = [ZERO] * 5
    for prior, p_obs, gains in scenarios:
        m = sequential(p_obs, gains, policy, horizon, deadline)
        for j in range(5):
            acc[j] += prior * m[j]
    return tuple(acc)


def cond_appoint_time(metrics):
    """E[appoint episode | appointed], or None if never appointed."""
    p_appoint = metrics[0] + metrics[1]
    if p_appoint == 0:
        return None
    return metrics[4] / p_appoint


# ------------------------------------------------- Bayes-optimal stopping

def bayes_optimal(scenarios, horizon, deadline):
    """Optimal expected total gain over a prior of scenarios.

    scenarios: [(prior, p_obs, gains), ...].  The decision maker sees
    only the LPI history, knows the prior, and at each episode may
    appoint any agent, declare leaderless forever, or wait.  This is
    an upper bound for every LPI-history policy, threshold rules
    included.  Also returns the optimal first action at t=0
    ("wait" / "never" / agent index).
    """
    n = len(scenarios[0][1])
    outcomes = list(product((1, -1), repeat=n))

    def posterior(t, scores):
        weights = []
        for prior, p_obs, _ in scenarios:
            w = prior
            for s, p in zip(scores, p_obs):
                k = (s + t) // 2
                w *= p ** k * (ONE - p) ** (t - k)
            weights.append(w)
        total = sum(weights)
        return [w / total for w in weights]

    @lru_cache(maxsize=None)
    def value(t, scores):
        post = posterior(t, scores)
        best = ZERO  # declare leaderless forever
        for i in range(n):
            exp_g = sum(post[s] * scenarios[s][2][i]
                        for s in range(len(scenarios)))
            best = max(best, (horizon - t) * exp_g)
        if t < deadline:
            wait = ZERO
            for x in outcomes:
                px = ZERO
                for s, (_, p_obs, _) in enumerate(scenarios):
                    pr = post[s]
                    for xi, p in zip(x, p_obs):
                        pr *= p if xi == 1 else (ONE - p)
                    px += pr
                if px == 0:
                    continue
                nxt = tuple(s_ + xi for s_, xi in zip(scores, x))
                wait += px * value(t + 1, nxt)
            best = max(best, wait)
        return best

    start = tuple([0] * n)
    v0 = value(0, start)
    # recover first action by recomputing the three options at t=0
    post = posterior(0, start)
    options = {"never": ZERO}
    for i in range(n):
        exp_g = sum(post[s] * scenarios[s][2][i]
                    for s in range(len(scenarios)))
        options[i] = horizon * exp_g
    wait = ZERO
    for x in outcomes:
        px = ZERO
        for s, (_, p_obs, _) in enumerate(scenarios):
            pr = post[s]
            for xi, p in zip(x, p_obs):
                pr *= p if xi == 1 else (ONE - p)
            px += pr
        if px:
            wait += px * value(1, x)
    options["wait"] = wait
    first = max(options, key=lambda k: options[k])
    return v0, first


# ------------------------------------------------------- team-size effects

def team_fixed_time(n, p_best, p_other, t):
    """P(argmax picks the one best agent) with n-1 identical others.

    Tie credit split uniformly.  Exact via the distribution of how
    many others tie at each level and how many fall below it.
    """
    dist_best = score_pmf(t, p_best)
    dist_other = score_pmf(t, p_other)
    levels = sorted(dist_other)
    cdf_below = {}
    running = ZERO
    for v in levels:
        cdf_below[v] = running
        running += dist_other[v]
    total = ZERO
    m = n - 1
    for s, ps in dist_best.items():
        # all others strictly below s
        below_s = sum(pr for v, pr in dist_other.items() if v < s)
        total += ps * below_s ** m
        # c others tie at s, the rest below s: credit 1/(c+1)
        if s in dist_other:
            q_tie = dist_other[s]
            q_below = cdf_below[s]
            for c in range(1, m + 1):
                total += (ps * F(comb(m, c)) * q_tie ** c
                          * q_below ** (m - c) / (c + 1))
    return total


def ever_cross_single(p, tau, deadline):
    """P(one agent's accumulated LPI reaches >= tau by the deadline)."""
    @lru_cache(maxsize=None)
    def rec(t, s):
        if s >= tau:
            return ONE
        if t >= deadline:
            return ZERO
        return p * rec(t + 1, s + 1) + (ONE - p) * rec(t + 1, s - 1)
    return rec(0, 0)


def ever_cross_team(n, p, tau, deadline):
    """P(at least one of n iid agents ever crosses tau by deadline)."""
    q = ever_cross_single(p, tau, deadline)
    return ONE - (ONE - q) ** n


# ------------------------------------------------------------- scenarios

def rotation_scenarios(p_best, p_mid, p_low, p_none_team, prior_none):
    """Prior: each of 3 agents equally likely best, or nobody suitable.

    p_none_team is the p tuple of the nobody-suitable scenario.
    Returns [(prior, p_obs, gains), ...] with gains from p_obs.
    """
    base = [p_best, p_mid, p_low]
    scenarios = []
    prior_each = (ONE - prior_none) / 3
    for rot in range(3):
        p = tuple(base[(i - rot) % 3] for i in range(3))
        scenarios.append((prior_each, p, gains_of(p)))
    scenarios.append((prior_none, tuple(p_none_team),
                      gains_of(tuple(p_none_team))))
    return scenarios
