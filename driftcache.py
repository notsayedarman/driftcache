# Copyright 2026 YOUR_LEGAL_NAME
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
driftcache.py -- DriftCache: value-priced, drift-aware cache eviction.

A single-file reference implementation of a cache retention policy that
prices active-tier slots by OBSERVED demand value instead of recency or
frequency heuristics, and re-arbitrates its demand model through Bayesian
online changepoint detection.

Zero dependencies. Stdlib only. One file. Self-running benchmark with
paired statistics and pre-registered acceptance criteria.

    slot_value(i) = demand_rate(i) * ( q_hat(i) * (1 - r_ghost) + c_retr )

USAGE
    python3 driftcache.py audit             # verify algebraic core
    python3 driftcache.py smoke             # 3 seeds, sanity check
    python3 driftcache.py base              # base world, 12 paired seeds
    python3 driftcache.py churn             # churn world, 12 paired seeds
    python3 driftcache.py scale 12          # T=30k, N=1000, 12 seeds
    python3 driftcache.py trace PATH.csv    # real-trace benchmark
    python3 driftcache.py all               # smoke + base + churn
"""

import math
import random
import sys
import time
from bisect import bisect_right
from collections import deque
from pathlib import Path


# ============================================================== configuration


class Config:
    # Workload
    T: int = 15_000
    N: int = 300
    M: int = 48
    s: int = 6
    q_lo: float = 0.2
    q_hi: float = 1.0
    mean_regime: float = 2000.0
    hot_frac: float = 5.0 / 48.0
    hot_mass: float = 0.85
    zipf_alpha: float = 1.3
    # Tiers
    C: int = 36
    G: int = 80
    r_ghost: float = 0.5
    # Costs
    c_retr: float = 0.04
    c_reacq: float = 0.15
    c_swap: float = 0.02
    c_active: float = 0.002
    c_ghost_store: float = 0.0002
    # Base tier
    promo_window: int = 250
    # TTL baseline
    T_ttl: int = 250
    E_ghost: int = 1200
    # Policy
    policy: str = "driftcache"
    # S3-FIFO
    s3_small_ratio: float = 0.10
    s3_ghost_ratio: float = 0.90
    s3_move_thr: int = 2
    # Oracle
    oracle_horizon: int = 250
    # Trace mode
    trace_mode: bool = False

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


RATE_ENSEMBLE_TAUS = (300, 1000, 3000)
STATIC_ENSEMBLE_TAUS = (100, 300, 1000, 3000)
HEDGE_LEARNING_RATE = 0.2
HEDGE_FIXED_SHARE = 0.005

CPD_HAZARD = 1.0 / 800.0
CPD_MAX_RUN_LENGTH = 600
CPD_DIRICHLET_ALPHA = 0.25
CPD_DISTRIBUTION_REFRESH_INTERVAL = 25
CPD_ALARM_RUN_LENGTH = 25
CPD_ALARM_THRESHOLD = 0.5
CPD_REFRACTORY_PERIOD = 100

UTILITY_PRIOR_ALPHA = 2.0
UTILITY_PRIOR_BETA = 1.0

DEMOTE_HORIZON_FACTOR = 4.0
DEMOTE_HORIZON_MIN = 120.0
DEMOTE_HORIZON_MAX = 1200.0
EXPIRE_HORIZON_FACTOR = 8.0
EXPIRE_HORIZON_MIN = 300.0
EXPIRE_HORIZON_MAX = 3000.0
RESTORE_SAFETY_MARGIN = 3.0

SWEEP_INTERVAL = 25
SWEEP_BATCH_SIZE = 4

RECENCY_TIMESCALE = 300.0
FREQUENCY_DECAY = 0.995
PROBABILITY_FLOOR = 1e-8

DRIFTCACHE_POLICIES = frozenset({"driftcache", "driftcache_static"})
GHOST_TIER_POLICIES = frozenset({"ttl", "driftcache", "driftcache_static",
                                  "oracle_mixture", "oracle_clairvoyant"})


# ============================================================== workload


def build_workload(cfg: Config, seed: int) -> dict:
    rng = random.Random(seed)
    N, M, s, T = cfg.N, cfg.M, cfg.s, cfg.T
    q = [rng.uniform(cfg.q_lo, cfg.q_hi) for _ in range(N)]
    topic_items: list[list[int]] = []
    item_topics: list[list[int]] = [[] for _ in range(N)]
    for z in range(M):
        members = rng.sample(range(N), s)
        topic_items.append(members)
        for i in members:
            item_topics[i].append(z)
    n_hot = max(1, int(round(cfg.hot_frac * M)))
    regime_starts = [0]
    if math.isfinite(cfg.mean_regime):
        clock = 0.0
        while True:
            clock += rng.expovariate(1.0 / cfg.mean_regime)
            if clock >= T:
                break
            regime_starts.append(int(clock))
    hot_sets: list[set[int]] = []
    previous: set[int] = set()
    for _ in range(len(regime_starts)):
        candidate: set[int] = set()
        for _try in range(50):
            candidate = set(rng.sample(range(M), n_hot))
            if len(candidate & previous) <= max(0, n_hot // 2):
                break
        hot_sets.append(candidate)
        previous = candidate
    cold_weights = [1.0 / (r + 1) ** cfg.zipf_alpha for r in range(M)]
    cold_total = sum(cold_weights)
    z_t = [0] * T
    pi_t: list[list[float] | None] = [None] * T
    for k in range(len(regime_starts)):
        lo = regime_starts[k]
        hi = regime_starts[k + 1] if k + 1 < len(regime_starts) else T
        mixture = [(w / cold_total) * (1.0 - cfg.hot_mass) for w in cold_weights]
        hot_share = cfg.hot_mass / len(hot_sets[k])
        for z in hot_sets[k]:
            mixture[z] += hot_share
        cumulative = []
        acc = 0.0
        for v in mixture:
            acc += v
            cumulative.append(acc)
        cumulative[-1] = 1.0
        for t in range(lo, hi):
            r = rng.random()
            z = 0
            while cumulative[z] < r:
                z += 1
            z_t[t] = z
            pi_t[t] = mixture
    need_times: list[list[int]] = [[] for _ in range(N)]
    for t in range(T):
        for i in topic_items[z_t[t]]:
            need_times[i].append(t)
    u_t = [rng.random() for _ in range(T)]
    return dict(
        q=q, topic_items=topic_items, item_topics=item_topics,
        z_t=z_t, pi_t=pi_t, switch_pts=regime_starts[1:],
        need_times=need_times, u_t=u_t, n_hot=n_hot,
    )


def load_trace(path: str) -> list[int]:
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"trace not found: {path}")
    id_map: dict[str, int] = {}
    sequence: list[int] = []
    with path_obj.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            if line_no == 0 and not line.split(",", 1)[0].strip().lstrip("-").isdigit():
                continue
            parts = line.split(",", 1)
            if len(parts) != 2:
                continue
            _timestamp, item_id = parts[0].strip(), parts[1].strip()
            if item_id not in id_map:
                id_map[item_id] = len(id_map)
            sequence.append(id_map[item_id])
    return sequence


def build_trace_world(cfg: Config, sequence: list[int]) -> dict:
    T = len(sequence)
    N = max(sequence) + 1 if sequence else 1
    z_t = list(sequence)
    topic_items = [[i] for i in range(N)]
    item_topics = [[i] for i in range(N)]
    need_times: list[list[int]] = [[] for _ in range(N)]
    for t, i in enumerate(sequence):
        need_times[i].append(t)
    q = [1.0] * N
    u_t = [0.5] * T
    pi_t = [None] * T
    for t, i in enumerate(sequence):
        row = [0.0] * N
        row[i] = 1.0
        pi_t[t] = row
    return dict(
        q=q, topic_items=topic_items, item_topics=item_topics,
        z_t=z_t, pi_t=pi_t, switch_pts=[],
        need_times=need_times, u_t=u_t, n_hot=0,
        trace_mode=True,
    )


# ============================================================== statistics


_TCRIT = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
    7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
    13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
    19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
    25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    31: 2.040, 32: 2.037, 33: 2.035, 34: 2.032, 35: 2.030, 36: 2.028,
    37: 2.026, 38: 2.024, 39: 2.023, 40: 2.021,
}


def _t_critical(df: int) -> float:
    if df in _TCRIT:
        return _TCRIT[df]
    return 1.96 if df > 120 else 2.021


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def ci95(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n < 2:
        return mean(values), 0.0
    mu = mean(values)
    var = sum((x - mu) ** 2 for x in values) / (n - 1)
    if var == 0:
        return mu, 0.0
    return mu, _t_critical(n - 1) * math.sqrt(var / n)


def wilcoxon_p(a: list[float], b: list[float]) -> float:
    diffs = [x - y for x, y in zip(a, b)]
    diffs = [d for d in diffs if d != 0.0]
    n = len(diffs)
    if n < 5:
        return float("nan")
    abs_diffs = [abs(d) for d in diffs]
    order = sorted(range(n), key=lambda k: abs_diffs[k])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs_diffs[order[j + 1]] == abs_diffs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w_plus = sum(ranks[k] for k in range(n) if diffs[k] > 0)
    mu = n * (n + 1) / 4.0
    s2 = n * (n + 1) * (2 * n + 1) / 24.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs_diffs[order[j + 1]] == abs_diffs[order[i]]:
            j += 1
        t = j - i + 1
        if t > 1:
            s2 -= (t ** 3 - t) / 48.0
        i = j + 1
    if s2 <= 0:
        return float("nan")
    z = (w_plus - mu) / math.sqrt(s2)
    return math.erfc(abs(z) / math.sqrt(2.0))


def cohens_d_paired(a: list[float], b: list[float]) -> float:
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mu = mean(diffs)
    var = sum((d - mu) ** 2 for d in diffs) / (n - 1)
    if var == 0:
        return float("nan")
    return mu / math.sqrt(var)


def holm_bonferroni(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m),
                   key=lambda k: pvalues[k] if not math.isnan(pvalues[k]) else 1.0)
    adjusted = [0.0] * m
    running = 0.0
    for rank, k in enumerate(order):
        p = pvalues[k] if not math.isnan(pvalues[k]) else 1.0
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[k] = running
    return adjusted


def oracle_gap_capture(arm: list[float], reference: list[float],
                       oracle: list[float], n_boot: int = 2000
                       ) -> tuple[float, float, float]:
    n = len(arm)
    point = (mean(arm) - mean(reference)) / (mean(oracle) - mean(reference))
    rng = random.Random(0)
    boots: list[float] = []
    for _ in range(n_boot):
        sa = sr = so = 0.0
        for _ in range(n):
            k = rng.randrange(n)
            sa += arm[k]
            sr += reference[k]
            so += oracle[k]
        denominator = so / n - sr / n
        if abs(denominator) > 1e-9:
            boots.append((sa / n - sr / n) / denominator)
    if not boots:
        return point, float("nan"), float("nan")
    boots.sort()
    return point, boots[int(0.025 * len(boots))], \
        boots[min(len(boots) - 1, int(0.975 * len(boots)))]


# ============================================================== estimator units


class ExponentialRateTracker:
    __slots__ = ("distribution", "decay_factor", "gain_factor")
    is_changepoint = False

    def __init__(self, tau: float, num_topics: int):
        self.distribution = [1.0 / num_topics] * num_topics
        self.decay_factor = 1.0 - 1.0 / tau
        self.gain_factor = 1.0 / tau

    def predictive(self, topic: int) -> float:
        p = self.distribution[topic]
        return p if p > PROBABILITY_FLOOR else PROBABILITY_FLOOR

    def observe(self, topic: int) -> None:
        dist = self.distribution
        decay = self.decay_factor
        gain = self.gain_factor
        for z in range(len(dist)):
            dist[z] *= decay
        dist[topic] += gain


class ChangepointDetector:
    __slots__ = (
        "hazard_rate", "compl_hazard_rate", "max_run_length",
        "dirichlet_alpha", "alpha_times_topics", "num_topics",
        "posterior", "predictive_buffer", "next_posterior",
        "likelihood_buffer", "history_ring", "ring_size",
        "distribution", "short_run_mass",
    )
    is_changepoint = True

    def __init__(self, hazard_rate: float, max_run_length: int,
                 dirichlet_alpha: float, num_topics: int):
        self.hazard_rate = hazard_rate
        self.compl_hazard_rate = 1.0 - hazard_rate
        self.max_run_length = max_run_length
        self.dirichlet_alpha = dirichlet_alpha
        self.alpha_times_topics = dirichlet_alpha * num_topics
        self.num_topics = num_topics
        posterior = [0.0] * (max_run_length + 1)
        posterior[0] = 1.0
        self.posterior = posterior
        self.next_posterior = [0.0] * (max_run_length + 1)
        self.predictive_buffer = [0.0] * (max_run_length + 1)
        self.likelihood_buffer = [0.0] * (max_run_length + 1)
        self.ring_size = max_run_length + 3
        self.history_ring = [-1] * self.ring_size
        self.distribution = [1.0 / num_topics] * num_topics
        self.short_run_mass = 0.0

    def observe(self, topic: int, t: int) -> tuple[float, float]:
        cap = self.max_run_length
        alpha = self.dirichlet_alpha
        alpha_m = self.alpha_times_topics
        predictive = self.predictive_buffer
        posterior = self.posterior
        ring = self.history_ring
        size = self.ring_size
        count = 0
        idx = t % size
        for r in range(cap + 1):
            predictive[r] = (alpha + count) / (alpha_m + r)
            if t - r >= 0 and ring[idx] == topic:
                count += 1
            idx -= 1
            if idx < 0:
                idx += size
        ring[(t + 1) % size] = topic
        likelihood = self.likelihood_buffer
        Z = 0.0
        for r in range(cap + 1):
            pr = posterior[r] * predictive[r]
            likelihood[r] = pr
            Z += pr
        if Z < 1e-300:
            Z = 1e-300
        inv_Z = 1.0 / Z
        hazard = self.hazard_rate
        compl_hazard = self.compl_hazard_rate
        next_post = self.next_posterior
        next_post[0] = hazard
        acc = hazard
        for r in range(cap):
            v = compl_hazard * likelihood[r] * inv_Z
            next_post[r + 1] = v
            acc += v
        v = compl_hazard * likelihood[cap] * inv_Z
        next_post[cap] += v
        acc += v
        if acc > 0.0:
            inv_acc = 1.0 / acc
            for r in range(cap + 1):
                next_post[r] *= inv_acc
        mass = 0.0
        for r in range(min(CPD_ALARM_RUN_LENGTH, cap) + 1):
            mass += next_post[r]
        self.short_run_mass = mass
        self.posterior, self.next_posterior = next_post, posterior
        return Z, mass

    def recompute_dist(self, t: int) -> None:
        cap = self.max_run_length
        alpha = self.dirichlet_alpha
        alpha_m = self.alpha_times_topics
        M = self.num_topics
        posterior = self.posterior
        ring = self.history_ring
        size = self.ring_size
        suffix = [0.0] * (cap + 3)
        for k in range(cap + 1, 0, -1):
            suffix[k] = suffix[k + 1] + posterior[k - 1] / (alpha_m + k)
        base = alpha * suffix[1]
        pi = [base] * M
        current_topic = ring[(t + 1) % size]
        if current_topic >= 0:
            pi[current_topic] += suffix[1]
        oldest_j = max(0, t + 1 - cap)
        for j in range(t, oldest_j - 1, -1):
            topic = ring[j % size]
            if topic >= 0:
                pi[topic] += suffix[t - j + 2]
        total = sum(pi)
        if total > 0:
            inv = 1.0 / total
            for k in range(M):
                pi[k] *= inv
        self.distribution = pi

    def recompute_dist_naive(self, t: int) -> list[float]:
        cap = self.max_run_length
        alpha = self.dirichlet_alpha
        alpha_m = self.alpha_times_topics
        M = self.num_topics
        posterior = self.posterior
        ring = self.history_ring
        size = self.ring_size
        pi = [0.0] * M
        counts = [0] * M
        current_topic = ring[(t + 1) % size]
        if current_topic >= 0:
            counts[current_topic] += 1
        for k in range(1, cap + 2):
            rk = posterior[k - 1]
            if rk > 1e-12:
                coef = rk / (alpha_m + k)
                for zz in range(M):
                    pi[zz] += coef * (counts[zz] + alpha)
            j = t + 1 - k
            if j >= 0:
                v = ring[j % size]
                if v >= 0:
                    counts[v] += 1
        total = sum(pi)
        if total > 0:
            inv = 1.0 / total
            for k in range(M):
                pi[k] *= inv
        return pi


class HedgeEnsemble:
    __slots__ = ("members", "weights", "learning_rate", "fixed_share",
                 "num_topics", "demand_distribution")

    def __init__(self, members: list, learning_rate: float,
                 fixed_share: float, num_topics: int):
        self.members = members
        self.weights = [1.0 / len(members)] * len(members)
        self.learning_rate = learning_rate
        self.fixed_share = fixed_share
        self.num_topics = num_topics
        self.demand_distribution = self._mixture()

    def _mixture(self) -> list[float]:
        M = self.num_topics
        mixture = [0.0] * M
        for weight, member in zip(self.weights, self.members):
            dist = member.distribution
            for z in range(M):
                mixture[z] += weight * dist[z]
        return mixture

    def refresh(self) -> None:
        self.demand_distribution = self._mixture()

    def update_weights(self, topic: int, changepoint_predictive: float | None = None) -> None:
        weights = self.weights
        eta = self.learning_rate
        log = math.log
        exp = math.exp
        for k, member in enumerate(self.members):
            if member.is_changepoint:
                p = changepoint_predictive if changepoint_predictive is not None \
                    else PROBABILITY_FLOOR
            else:
                p = member.predictive(topic)
            if p < PROBABILITY_FLOOR:
                p = PROBABILITY_FLOOR
            weights[k] *= exp(eta * log(p))
            if not member.is_changepoint:
                member.observe(topic)
        s = sum(weights)
        n = len(weights)
        if s < 1e-300:
            for k in range(n):
                weights[k] = 1.0 / n
        else:
            inv = 1.0 / s
            f = self.fixed_share
            onf = (1.0 - f) * inv
            ff = f / n
            for k in range(n):
                weights[k] = onf * weights[k] + ff
            s2 = sum(weights)
            inv2 = 1.0 / s2
            for k in range(n):
                weights[k] *= inv2
        self.demand_distribution = self._mixture()

    def reset_weights(self) -> None:
        n = len(self.weights)
        self.weights = [1.0 / n] * n
        self.demand_distribution = self._mixture()


# ============================================================== cache policies


class CachePolicyBase:
    def __init__(self, cfg: Config, seed: int, world: dict):
        self.cfg = cfg
        self.world = world
        self.rng = random.Random(seed + 50_000)
        N = cfg.N if not world.get("trace_mode") else len(world["q"])
        self.num_items = N
        self.active = bytearray(N)
        self.ghost = bytearray(N)
        self.active_set: set[int] = set()
        self.ghost_set: set[int] = set()
        self.last_accessed_at = [-10 ** 9] * N
        self.archived_at = [0] * N
        self.last_ghost_access_at = [-10 ** 9] * N
        self.frequency_score = [0.0] * N
        self.frequency_updated_at = [0] * N
        self.lecar_weight_lru = 0.5
        self.lecar_weight_lfu = 0.5
        self.sieve_queue: list[int] = []
        self.sieve_visited = bytearray(N)
        self.sieve_pointer: int | None = None
        self.s3fifo_small: deque[int] = deque()
        self.s3fifo_main: deque[int] = deque()
        self.s3fifo_ghost: deque[int] = deque()
        self.s3fifo_ghost_set: set[int] = set()
        self.s3fifo_frequency = [0] * N
        self.active_count = 0
        self.ghost_count = 0
        self.capacity_violations = 0
        self.cost_totals = dict(retr=0.0, reacq=0.0, store=0.0,
                                swap=0.0, gross=0.0)
        self.event_counts = dict(reacq_events=0, purge_miss=0, ghost_miss=0,
                                 restores=0, promotions=0, archives=0,
                                 ghost_purges=0)
        self.total_requests = 0
        self.total_misses = 0

    def _add_active(self, i: int) -> None:
        self.active[i] = 1
        self.active_set.add(i)
        self.active_count += 1

    def _remove_active(self, i: int) -> None:
        self.active[i] = 0
        self.active_set.discard(i)
        self.active_count -= 1

    def _add_ghost(self, i: int) -> None:
        self.ghost[i] = 1
        self.ghost_set.add(i)
        self.ghost_count += 1

    def _remove_ghost(self, i: int) -> None:
        self.ghost[i] = 0
        self.ghost_set.discard(i)
        self.ghost_count -= 1

    def active_items(self) -> list[int]:
        return list(self.active_set)

    def ghost_items(self) -> list[int]:
        return list(self.ghost_set)

    def count_needs_within(self, i: int, t: int, horizon: int | None = None) -> int:
        needs = self.world["need_times"][i]
        if not needs:
            return 0
        if horizon is None:
            horizon = self.cfg.oracle_horizon
        return bisect_right(needs, t + horizon) - bisect_right(needs, t)

    def evict_to_ghost(self, i: int, t: int) -> None:
        self._remove_active(i)
        if self.cfg.policy in GHOST_TIER_POLICIES:
            if self.ghost_count >= self.cfg.G:
                self.evict_lowest_value_ghost(t)
            self._add_ghost(i)
            self.archived_at[i] = t
        self.cost_totals["swap"] += self.cfg.c_swap

    def promote_to_active(self, i: int, t: int) -> None:
        cfg = self.cfg
        if self.ghost[i]:
            self._remove_ghost(i)
        self._add_active(i)
        self.cost_totals["swap"] += cfg.c_swap
        if cfg.policy == "sieve":
            self.sieve_queue.append(i)
            self.sieve_visited[i] = 0
        elif cfg.policy == "s3fifo":
            if i in self.s3fifo_ghost_set:
                self.s3fifo_ghost_set.discard(i)
                try:
                    self.s3fifo_ghost.remove(i)
                except ValueError:
                    pass
                self.s3fifo_main.append(i)
            else:
                self.s3fifo_small.append(i)
            self.s3fifo_frequency[i] = 0
        if self.active_count > cfg.C:
            victim = self.select_victim(t, exclude=i)
            if victim >= 0:
                self.evict_to_ghost(victim, t)
            if self.active_count > cfg.C:
                self.capacity_violations += 1

    def evict_lowest_value_ghost(self, t: int) -> None:
        ghosts = self.ghost_items()
        if not ghosts:
            return
        policy = self.cfg.policy
        if policy == "ttl":
            key = lambda g: self.archived_at[g]
        elif policy == "oracle_mixture":
            mixture = self.world["pi_t"][t]
            q = self.world["q"]
            key = lambda g: q[g] * sum(
                mixture[z] for z in self.world["item_topics"][g])
        else:
            q = self.world["q"]
            key = lambda g: q[g] * self.count_needs_within(g, t)
        victim = min(ghosts, key=key)
        self._remove_ghost(victim)
        self.event_counts["ghost_purges"] += 1

    def select_victim(self, t: int, exclude: int = -1) -> int:
        candidates = self.active_items()
        if exclude >= 0 and len(candidates) > 1:
            candidates = [i for i in candidates if i != exclude]
        if not candidates:
            return -1
        policy = self.cfg.policy
        if policy in ("lru", "ttl"):
            return min(candidates, key=lambda i: self.last_accessed_at[i])
        if policy == "lfu":
            decay = FREQUENCY_DECAY
            return min(candidates,
                       key=lambda i: self.frequency_score[i]
                       * decay ** (t - self.frequency_updated_at[i]))
        if policy == "er":
            return candidates[self.rng.randrange(len(candidates))]
        if policy == "lecar":
            tau = RECENCY_TIMESCALE
            wl, wf = self.lecar_weight_lru, self.lecar_weight_lfu
            decay = FREQUENCY_DECAY
            return min(candidates,
                       key=lambda i: wl * math.exp(
                           -(t - self.last_accessed_at[i]) / tau)
                       + wf * self.frequency_score[i]
                       * decay ** (t - self.frequency_updated_at[i]))
        if policy == "sieve":
            v = self._sieve_select_victim(exclude)
            return v if v is not None else candidates[0]
        if policy == "s3fifo":
            v = self._s3fifo_select_victim(exclude)
            return v if v is not None else candidates[0]
        if policy == "oracle_mixture":
            mixture = self.world["pi_t"][t]
            q = self.world["q"]
            return min(candidates,
                       key=lambda i: q[i] * sum(
                           mixture[z] for z in self.world["item_topics"][i]))
        if policy == "oracle_clairvoyant":
            q = self.world["q"]
            return min(candidates,
                       key=lambda i: q[i] * self.count_needs_within(i, t))
        return candidates[0]

    def _sieve_select_victim(self, exclude: int = -1) -> int | None:
        queue = self.sieve_queue
        visited = self.sieve_visited
        if not queue:
            return None
        idx = self.sieve_pointer \
            if (self.sieve_pointer is not None and self.sieve_pointer < len(queue)) \
            else 0
        for _ in range(2 * len(queue) + 2):
            obj = queue[idx]
            if visited[obj]:
                visited[obj] = 0
                idx = 0 if idx + 1 >= len(queue) else idx + 1
                continue
            if obj == exclude:
                idx = 0 if idx + 1 >= len(queue) else idx + 1
                continue
            victim = queue.pop(idx)
            self.sieve_pointer = idx if idx < len(queue) else None
            return victim
        return None

    def _s3fifo_select_victim(self, exclude: int = -1) -> int | None:
        cfg = self.cfg
        small_cap = max(1, int(cfg.C * cfg.s3_small_ratio))
        main_cap = cfg.C - small_cap
        ghost_cap = max(1, int(cfg.C * cfg.s3_ghost_ratio))
        for _ in range(20 * cfg.C + 8):
            if len(self.s3fifo_main) > main_cap or len(self.s3fifo_small) == 0:
                for _ in range(20 * cfg.C + 8):
                    if not self.s3fifo_main:
                        return None
                    obj = self.s3fifo_main[0]
                    if obj == exclude and len(self.s3fifo_main) == 1:
                        return None
                    if obj == exclude:
                        self.s3fifo_main.rotate(-1)
                        continue
                    if self.s3fifo_frequency[obj] >= 1:
                        self.s3fifo_main.rotate(-1)
                        self.s3fifo_frequency[obj] = min(
                            self.s3fifo_frequency[obj], 3) - 1
                        continue
                    self.s3fifo_main.popleft()
                    return obj
                return None
            obj = self.s3fifo_small[0]
            if obj == exclude and len(self.s3fifo_small) == 1:
                return None
            if self.s3fifo_frequency[obj] >= cfg.s3_move_thr and obj != exclude:
                self.s3fifo_small.popleft()
                self.s3fifo_main.append(obj)
                continue
            if obj == exclude:
                self.s3fifo_small.rotate(-1)
                continue
            self.s3fifo_small.popleft()
            if obj not in self.s3fifo_ghost_set:
                self.s3fifo_ghost.append(obj)
                self.s3fifo_ghost_set.add(obj)
                while len(self.s3fifo_ghost) > ghost_cap:
                    self.s3fifo_ghost_set.discard(self.s3fifo_ghost.popleft())
            return obj
        return None

    def demote_stale_ttl(self, t: int) -> None:
        candidates = [(t - self.last_accessed_at[i], i) for i in self.active_set
                      if t - self.last_accessed_at[i] > self.cfg.T_ttl]
        candidates.sort(reverse=True)
        for _, i in candidates[:SWEEP_BATCH_SIZE]:
            self.evict_to_ghost(i, t)
            self.event_counts["archives"] += 1

    def expire_old_ghosts(self, t: int) -> None:
        cfg = self.cfg
        policy = cfg.policy
        for g in list(self.ghost_set):
            if t - self.archived_at[g] <= cfg.E_ghost:
                continue
            keep = False
            if policy == "oracle_mixture":
                mixture = self.world["pi_t"][t]
                mass = sum(mixture[z] for z in self.world["item_topics"][g])
                keep = mass * (cfg.r_ghost * self.world["q"][g] / cfg.s
                               - cfg.c_retr + cfg.c_reacq) > 0
            elif policy == "oracle_clairvoyant":
                nh = self.count_needs_within(g, t)
                keep = nh * (cfg.r_ghost * self.world["q"][g] / cfg.s
                             - cfg.c_retr + cfg.c_reacq) \
                    > cfg.E_ghost * cfg.c_ghost_store
            if keep:
                self.archived_at[g] = t
            else:
                self._remove_ghost(g)
                self.event_counts["ghost_purges"] += 1

    def _lecar_update_weights(self, purge_misses: list[int], t: int) -> None:
        actives = self.active_items()
        if not actives:
            return
        lru_marginal = min(actives, key=lambda i: self.last_accessed_at[i])
        tau = RECENCY_TIMESCALE
        for i in purge_misses:
            if math.exp(-(t - self.last_accessed_at[i]) / tau) > \
                    math.exp(-(t - self.last_accessed_at[lru_marginal]) / tau):
                self.lecar_weight_lru = min(0.95, self.lecar_weight_lru + 0.05)
            else:
                self.lecar_weight_lfu = min(0.95, self.lecar_weight_lfu + 0.05)
        total = self.lecar_weight_lru + self.lecar_weight_lfu
        self.lecar_weight_lru /= total
        self.lecar_weight_lfu /= total


class DriftCachePolicy(CachePolicyBase):
    def __init__(self, cfg: Config, seed: int, world: dict):
        super().__init__(cfg, seed, world)
        M = self.num_items if world.get("trace_mode") else cfg.M
        if cfg.policy == "driftcache":
            self.changepoint_detector = ChangepointDetector(
                CPD_HAZARD, CPD_MAX_RUN_LENGTH, CPD_DIRICHLET_ALPHA, M)
            members = [self.changepoint_detector] + [
                ExponentialRateTracker(tau, M) for tau in RATE_ENSEMBLE_TAUS]
        else:
            self.changepoint_detector = None
            members = [ExponentialRateTracker(tau, M)
                       for tau in STATIC_ENSEMBLE_TAUS]
        self.ensemble = HedgeEnsemble(
            members, HEDGE_LEARNING_RATE, HEDGE_FIXED_SHARE, M)
        self.demand_distribution = self.ensemble.demand_distribution
        self.success_count = [0.0] * self.num_items
        self.failure_count = [0.0] * self.num_items
        self.item_topics = [tuple(topics) for topics in world["item_topics"]]
        self.last_alarm_at = -10 ** 9
        self.alarm_history: list[int] = []
        self.last_distribution_refresh = -10 ** 9

    def ingest_observation(self, topic: int, t: int) -> None:
        if self.changepoint_detector is None:
            self.ensemble.update_weights(topic, None)
            self.demand_distribution = self.ensemble.demand_distribution
            return
        changepoint_predictive, short_run_mass = self.changepoint_detector.observe(
            topic, t)
        alarm = (short_run_mass > CPD_ALARM_THRESHOLD
                 and t - self.last_alarm_at > CPD_REFRACTORY_PERIOD)
        if alarm:
            self.last_alarm_at = t
            self.alarm_history.append(t)
            self.ensemble.reset_weights()
            self.changepoint_detector.recompute_dist(t)
            self.last_distribution_refresh = t
            self.ensemble.refresh()
        self.ensemble.update_weights(topic, changepoint_predictive)
        if not alarm and t - self.last_distribution_refresh \
                >= CPD_DISTRIBUTION_REFRESH_INTERVAL:
            self.changepoint_detector.recompute_dist(t)
            self.last_distribution_refresh = t
            self.ensemble.refresh()
        self.demand_distribution = self.ensemble.demand_distribution

    def estimated_demand_rate(self, i: int) -> float:
        distribution = self.demand_distribution
        return sum(distribution[z] for z in self.item_topics[i])

    def slot_value(self, i: int) -> float:
        rate = self.estimated_demand_rate(i)
        q_hat = ((UTILITY_PRIOR_ALPHA + self.success_count[i])
                 / (UTILITY_PRIOR_ALPHA + UTILITY_PRIOR_BETA
                    + self.success_count[i] + self.failure_count[i]))
        return rate * (q_hat * (1.0 - self.cfg.r_ghost) + self.cfg.c_retr)

    def demote_stale_entries(self, t: int) -> None:
        cfg = self.cfg
        if not self.active_set:
            return
        storage_premium = cfg.c_active - cfg.c_ghost_store
        candidates: list[tuple[float, int]] = []
        for i in self.active_set:
            rate = self.estimated_demand_rate(i)
            horizon = min(max(DEMOTE_HORIZON_FACTOR / max(rate, 1e-4),
                              DEMOTE_HORIZON_MIN), DEMOTE_HORIZON_MAX)
            idle = t - self.last_accessed_at[i]
            value = self.slot_value(i)
            if value < storage_premium or idle > horizon:
                candidates.append((value, i))
        candidates.sort()
        for _, i in candidates[:SWEEP_BATCH_SIZE]:
            self.evict_to_ghost(i, t)
            self.event_counts["archives"] += 1

    def expire_stale_ghosts(self, t: int) -> None:
        for g in list(self.ghost_set):
            rate = self.estimated_demand_rate(g)
            horizon = min(max(EXPIRE_HORIZON_FACTOR / max(rate, 1e-4),
                              EXPIRE_HORIZON_MIN), EXPIRE_HORIZON_MAX)
            idle = t - max(self.archived_at[g], self.last_accessed_at[g])
            if idle > horizon:
                self._remove_ghost(g)
                self.event_counts["ghost_purges"] += 1

    def restore_orphaned_ghosts(self, t: int) -> None:
        cfg = self.cfg
        if not self.ghost_set or not self.active_set:
            return
        candidates = [g for g in self.ghost_set
                      if t - self.last_accessed_at[g] > cfg.promo_window]
        if not candidates:
            return
        ghost = max(candidates, key=self.slot_value)
        observations = self.success_count[ghost] + self.failure_count[ghost]
        if observations < 3:
            return
        victim = min(self.active_set, key=self.slot_value)
        victim_rate = self.estimated_demand_rate(victim)
        holding_period = min(cfg.promo_window, 2.0 / max(victim_rate, 1e-4))
        value_margin = (self.slot_value(ghost) - self.slot_value(victim)) \
            * holding_period
        if value_margin > RESTORE_SAFETY_MARGIN * 2.0 * cfg.c_swap:
            self.promote_to_active(ghost, t)
            self.event_counts["restores"] += 1

    def select_victim(self, t: int, exclude: int = -1) -> int:
        if not self.active_set:
            return -1
        if exclude >= 0 and len(self.active_set) > 1:
            return min((i for i in self.active_set if i != exclude),
                       key=self.slot_value)
        return min(self.active_set, key=self.slot_value)

    def evict_lowest_value_ghost(self, t: int) -> None:
        if not self.ghost_set:
            return
        victim = min(self.ghost_set, key=self.slot_value)
        self._remove_ghost(victim)
        self.event_counts["ghost_purges"] += 1


# ============================================================== episode runner


def run_episode(cfg: Config, seed: int, world: dict | None = None) -> dict:
    if world is None:
        world = build_workload(cfg, seed)
    policy_name = cfg.policy
    trace_mode = world.get("trace_mode", False)
    if policy_name in DRIFTCACHE_POLICIES:
        policy = DriftCachePolicy(cfg, seed, world)
    else:
        policy = CachePolicyBase(cfg, seed, world)
    uses_ghost_tier = policy_name in GHOST_TIER_POLICIES
    is_driftcache = policy_name in DRIFTCACHE_POLICIES
    q = world["q"]
    topic_items = world["topic_items"]
    z_t = world["z_t"]
    u_t = world["u_t"]
    T = len(z_t)
    if policy_name == "keep_all":
        for i in range(policy.num_items):
            policy._add_active(i)
    for t in range(T):
        z = z_t[t]
        if is_driftcache:
            policy.ingest_observation(z, t)
        if t > 0 and t % SWEEP_INTERVAL == 0 and uses_ghost_tier \
                and policy_name != "keep_all":
            if is_driftcache:
                policy.demote_stale_entries(t)
                policy.expire_stale_ghosts(t)
                policy.restore_orphaned_ghosts(t)
            else:
                policy.demote_stale_ttl(t)
                policy.expire_old_ghosts(t)
        members = topic_items[z]
        base = 0.0
        ghost_misses = 0
        purge_misses: list[int] = []
        for i in members:
            policy.last_accessed_at[i] = t
            if policy_name in ("lfu", "lecar"):
                policy.frequency_score[i] = (
                    policy.frequency_score[i]
                    * FREQUENCY_DECAY ** (t - policy.frequency_updated_at[i])
                    + (1.0 - FREQUENCY_DECAY))
                policy.frequency_updated_at[i] = t
            if policy.active[i]:
                base += q[i]
                if policy_name == "sieve":
                    policy.sieve_visited[i] = 1
                elif policy_name == "s3fifo":
                    policy.s3fifo_frequency[i] += 1
            elif policy.ghost[i]:
                base += q[i] * cfg.r_ghost
                ghost_misses += 1
            else:
                purge_misses.append(i)
        policy.total_requests += len(members)
        policy.total_misses += ghost_misses + len(purge_misses)
        p = base / len(members) if members else 0.0
        if trace_mode:
            success = p
        else:
            success = 1.0 if u_t[t] < p else 0.0
        if is_driftcache:
            for i in members:
                if policy.active[i] or policy.ghost[i]:
                    if success >= 0.5:
                        policy.success_count[i] += 1.0
                    else:
                        policy.failure_count[i] += 1.0
        if uses_ghost_tier:
            for i in members:
                if policy.ghost[i]:
                    policy.event_counts["ghost_miss"] += 1
                    if t - policy.last_ghost_access_at[i] <= cfg.promo_window:
                        policy.promote_to_active(i, t)
                        policy.event_counts["promotions"] += 1
                    policy.last_ghost_access_at[i] = t
        if purge_misses:
            policy.event_counts["reacq_events"] += 1
            policy.event_counts["purge_miss"] += len(purge_misses)
            if policy_name == "lecar":
                policy._lecar_update_weights(purge_misses, t)
            for i in purge_misses:
                policy.promote_to_active(i, t)
            policy.cost_totals["reacq"] += cfg.c_reacq * len(purge_misses)
        policy.cost_totals["retr"] += cfg.c_retr * ghost_misses
        policy.cost_totals["store"] += (
            cfg.c_active * policy.active_count
            + cfg.c_ghost_store * policy.ghost_count)
        policy.cost_totals["gross"] += success
    totals = policy.cost_totals
    net = (totals["gross"] - totals["retr"] - totals["reacq"]
           - totals["store"] - totals["swap"])
    miss_ratio = (policy.total_misses / policy.total_requests
                  if policy.total_requests else 0.0)
    metrics = dict(policy=policy_name, seed=seed, reward=float(net),
                   miss_ratio=miss_ratio,
                   total_requests=policy.total_requests,
                   total_misses=policy.total_misses)
    metrics["gross_success"] = totals["gross"]
    metrics["success_rate"] = totals["gross"] / T
    metrics["retr_cost"] = totals["retr"]
    metrics["reacq_cost"] = totals["reacq"]
    metrics["storage_cost"] = totals["store"]
    metrics["swap_cost"] = totals["swap"]
    metrics.update({k: v for k, v in policy.event_counts.items()})
    metrics["capacity_violations"] = policy.capacity_violations
    if is_driftcache:
        metrics["alarms"] = list(policy.alarm_history)
        metrics["alarm_frac"] = len(policy.alarm_history) / max(T, 1)
    return metrics


# ============================================================== audit


def audit_recompute_dist() -> None:
    print("=" * 100)
    print("AUDIT: recompute_dist (O(cap+M)) vs recompute_dist_naive (O(cap*M))")
    print("=" * 100)
    rng = random.Random(42)
    cap = 30
    M = 20
    det = ChangepointDetector(1.0 / 100.0, cap, 0.5, M)
    for t in range(200):
        topic = rng.randrange(M)
        det.observe(topic, t)
        if t % 40 == 0:
            det.posterior = [0.0] * (cap + 1)
            det.posterior[0] = 1.0
    det.recompute_dist(199)
    fast_copy = list(det.distribution)
    slow = det.recompute_dist_naive(199)
    max_abs = max(abs(a - b) for a, b in zip(fast_copy, slow))
    total_fast = sum(fast_copy)
    total_slow = sum(slow)
    print(f"  max |fast - naive|      = {max_abs:.3e}")
    print(f"  sum(fast)               = {total_fast:.6f}")
    print(f"  sum(naive)              = {total_slow:.6f}")
    if max_abs < 1e-10 and abs(total_fast - 1.0) < 1e-9:
        print("  RESULT: PASS")
    else:
        print("  RESULT: FAIL -- recompute_dist disagrees with naive form")
    return max_abs < 1e-10


# ============================================================== benchmark


POLICIES = {
    "keep_all_free": dict(policy="keep_all", c_active=0.0),
    "er": dict(policy="er"),
    "lfu": dict(policy="lfu"),
    "lru": dict(policy="lru"),
    "lecar": dict(policy="lecar"),
    "ttl": dict(policy="ttl"),
    "sieve": dict(policy="sieve"),
    "s3fifo": dict(policy="s3fifo"),
    "driftcache_static": dict(policy="driftcache_static"),
    "driftcache": dict(policy="driftcache"),
    "oracle_mixture": dict(policy="oracle_mixture"),
    "oracle_clairvoyant": dict(policy="oracle_clairvoyant"),
}

LABEL = {
    "keep_all_free": "Keep-All free [ref]",
    "er": "Random evict (ER)",
    "lfu": "LFU",
    "lru": "LRU",
    "lecar": "LeCaR-lite",
    "ttl": "TTL ghost tier [L0]",
    "sieve": "SIEVE [NSDI'24]",
    "s3fifo": "S3-FIFO [SOSP'23]",
    "driftcache_static": "DriftCache -detector (static ensemble)",
    "driftcache": "DriftCache (this file)",
    "oracle_mixture": "Oracle: true mixture",
    "oracle_clairvoyant": "Oracle: clairvoyant",
}

FIXED_BASELINES = ["er", "lfu", "lru", "lecar", "ttl", "sieve", "s3fifo"]
TRACE_BASELINES = ["lru", "lfu", "lecar", "ttl", "sieve", "s3fifo",
                    "driftcache_static", "driftcache"]


def print_comparison_table(world_cfg: dict, seeds: list[int],
                            policies: dict, title: str,
                            world_factory=None,
                            emit_latex: bool = False) -> dict:
    base_cfg = Config(**world_cfg)
    if world_factory is None:
        worlds = {s: build_workload(base_cfg, s) for s in seeds}
    else:
        worlds = {s: world_factory(s) for s in seeds}
    results: dict[str, list[dict]] = {name: [] for name in policies}
    timings: dict[str, list[float]] = {name: [] for name in policies}
    for s in seeds:
        world = worlds[s]
        for name, overrides in policies.items():
            cfg = Config(**{**world_cfg, **overrides})
            t0 = time.perf_counter()
            metrics = run_episode(cfg, s, world)
            elapsed = time.perf_counter() - t0
            metrics["switch_pts"] = world.get("switch_pts", [])
            metrics["wall_seconds"] = elapsed
            results[name].append(metrics)
            timings[name].append(elapsed)
    print("=" * 100)
    print(f"{title}   (T={world_cfg.get('T', len(worlds[seeds[0]]['z_t']))}, "
          f"{len(seeds)} seed(s))")
    print("=" * 100)
    trace_mode = worlds[seeds[0]].get("trace_mode", False)
    if trace_mode:
        print(f"{'policy':<32}{'miss_ratio':>14}{'misses':>12}"
              f"{'wall_s':>10}")
        for name in policies:
            metrics_list = results[name]
            mu_miss, ci_miss = ci95([m["miss_ratio"] for m in metrics_list])
            mean_misses = mean([m["total_misses"] for m in metrics_list])
            wall = mean([m["wall_seconds"] for m in metrics_list])
            print(f"{LABEL[name]:<32}{mu_miss:>9.4f} ±{ci_miss:<4.4f}"
                  f"{mean_misses:>12.0f}{wall:>10.2f}")
    else:
        print(f"{'policy':<32}{'reward':>16}{'restores':>10}"
              f"{'pmiss/1k':>10}{'alarms':>8}{'wall_s':>10}")
        for name in policies:
            metrics_list = results[name]
            mu, ci = ci95([m["reward"] for m in metrics_list])
            restores = mean([m["restores"] for m in metrics_list])
            T = len(worlds[seeds[0]]["z_t"])
            pmiss_per_k = mean([m["purge_miss"] for m in metrics_list]) / T * 1000
            alarms = mean([len(m.get("alarms", [])) for m in metrics_list])
            wall = mean([m["wall_seconds"] for m in metrics_list])
            print(f"{LABEL[name]:<32}{mu:>10.1f} ±{ci:<5.1f}"
                  f"{restores:>10.1f}{pmiss_per_k:>10.0f}"
                  f"{alarms:>8.1f}{wall:>10.2f}")
    if emit_latex:
        print()
        print(_latex_table(results, policies, trace_mode))
    return results


def _latex_table(results: dict, policies: dict, trace_mode: bool) -> str:
    lines = ["\\begin{tabular}{lr}", "\\toprule"]
    metric_header = "miss\\_ratio" if trace_mode else "reward"
    lines.append(f"policy & {metric_header} \\\\")
    lines.append("\\midrule")
    for name in policies:
        if trace_mode:
            val = mean([m["miss_ratio"] for m in results[name]])
            lines.append(f"{LABEL[name]} & {val:.4f} \\\\")
        else:
            val = mean([m["reward"] for m in results[name]])
            lines.append(f"{LABEL[name]} & {val:.1f} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def report_detection_quality(results: dict, seeds: list[int]) -> None:
    if "driftcache" not in results:
        return
    delays, missed, false_alarms = [], 0, 0
    for metrics in results["driftcache"]:
        switches = metrics.get("switch_pts", [])
        alarms = metrics.get("alarms", [])
        for sp in switches:
            hits = [a for a in alarms if 0 <= a - sp <= 300]
            if hits:
                delays.append(min(hits) - sp)
            else:
                missed += 1
        for a in alarms:
            if not any(0 <= a - sp <= 300 for sp in switches):
                false_alarms += 1
    n = len(seeds)
    if delays:
        median_delay = sorted(delays)[len(delays) // 2]
        print(f"  drift alarm: mean detection delay {mean(delays):.0f} steps "
              f"(median {median_delay}), missed {missed}/{missed + len(delays)} "
              f"shifts, false alarms {false_alarms / n:.1f}/run")
    elif missed:
        print(f"  drift alarm: no shifts detected (missed {missed})")


def check_base_acceptance_criteria(results: dict, seeds: list[int]) -> bool:
    print("\n-- bars (base world) --")
    driftcache_rewards = [m["reward"] for m in results["driftcache"]]
    comparisons = []
    for baseline in FIXED_BASELINES:
        baseline_rewards = [m["reward"] for m in results[baseline]]
        comparisons.append((
            baseline,
            mean(driftcache_rewards) - mean(baseline_rewards),
            wilcoxon_p(driftcache_rewards, baseline_rewards),
            cohens_d_paired(driftcache_rewards, baseline_rewards),
        ))
    adjusted = holm_bonferroni([c[2] for c in comparisons])
    all_significant = True
    for (baseline, diff, _, effect), p_adj in zip(comparisons, adjusted):
        sig = p_adj < 0.05 and diff > 0
        all_significant = all_significant and sig
        print(f"  vs {baseline:<8} diff={diff:+8.1f}  d={effect:+.2f}  "
              f"p_holm={p_adj:.2e}  {'sig' if sig else 'NS'}")
    best_fixed = max(FIXED_BASELINES,
                     key=lambda b: mean([m["reward"] for m in results[b]]))
    oracle_rewards = [
        max(results["oracle_mixture"][k]["reward"],
            results["oracle_clairvoyant"][k]["reward"])
        for k in range(len(seeds))
    ]
    reference_rewards = [m["reward"] for m in results[best_fixed]]
    capture, lo, hi = oracle_gap_capture(
        driftcache_rewards, reference_rewards, oracle_rewards)
    c1 = all_significant
    c2 = capture >= 0.20
    print(f"  C1 driftcache > all fixed (Holm a=.05): "
          f"{'PASS' if c1 else 'FAIL'}")
    print(f"  C2 oracle-gap capture {capture * 100:.1f}% "
          f"[{lo * 100:.1f},{hi * 100:.1f}%] vs {best_fixed} "
          f"(bar >= 20%): {'PASS' if c2 else 'FAIL'}")
    return c1 and c2


def check_churn_acceptance_criteria(results: dict, seeds: list[int]) -> bool:
    print("\n-- bars (churn world) --")
    driftcache_rewards = [m["reward"] for m in results["driftcache"]]
    ttl_rewards = [m["reward"] for m in results["ttl"]]
    static_rewards = [m["reward"] for m in results["driftcache_static"]]
    oracle_rewards = [
        max(results["oracle_mixture"][k]["reward"],
            results["oracle_clairvoyant"][k]["reward"])
        for k in range(len(seeds))
    ]
    advantage = mean(driftcache_rewards) - mean(ttl_rewards)
    capture, lo, hi = oracle_gap_capture(
        driftcache_rewards, ttl_rewards, oracle_rewards)
    detector_p = wilcoxon_p(driftcache_rewards, static_rewards)
    c4 = advantage >= -50.0
    c5 = detector_p < 0.05 and mean(driftcache_rewards) > mean(static_rewards)
    c6 = capture > 0
    print(f"  C4 mean(driftcache - ttl) = {advantage:+.1f} "
          f"(bar >= -50): {'PASS' if c4 else 'FAIL'}")
    print(f"  C5 driftcache vs driftcache_static: "
          f"diff={mean(driftcache_rewards) - mean(static_rewards):+.1f} "
          f"p={detector_p:.2e} (bar p<.05): {'PASS' if c5 else 'FAIL'}")
    print(f"  C6 oracle-gap capture {capture * 100:.1f}% "
          f"[{lo * 100:.1f},{hi * 100:.1f}%] (bar > 0): "
          f"{'PASS' if c6 else 'FAIL'}")
    return c4 and c5 and c6


def run_trace_benchmark(path: str, cfg_overrides: dict,
                         emit_latex: bool = False) -> dict:
    print(f"loading trace: {path}")
    sequence = load_trace(path)
    if not sequence:
        raise ValueError(f"trace is empty or unparseable: {path}")
    total_requests = len(sequence)
    num_items = max(sequence) + 1
    print(f"  requests: {total_requests}  distinct items: {num_items}")
    n_shards = 5
    shard_size = total_requests // n_shards
    shards: list[tuple[int, int]] = []
    for k in range(n_shards):
        lo = k * shard_size
        hi = total_requests if k == n_shards - 1 else (k + 1) * shard_size
        shards.append((lo, hi))
    policies = {name: POLICIES[name] for name in TRACE_BASELINES}
    subset_cfg = dict(cfg_overrides)
    subset_cfg["trace_mode"] = True
    results: dict[str, list[dict]] = {name: [] for name in policies}
    for shard_idx, (lo, hi) in enumerate(shards):
        sequence_shard = sequence[lo:hi]
        remap: dict[int, int] = {}
        remapped: list[int] = []
        for i in sequence_shard:
            if i not in remap:
                remap[i] = len(remap)
            remapped.append(remap[i])
        world = build_trace_world(Config(**subset_cfg), remapped)
        world_cfg = dict(subset_cfg)
        world_cfg["N"] = len(remap)
        for name, overrides in policies.items():
            cfg = Config(**{**world_cfg, **overrides, "trace_mode": True})
            t0 = time.perf_counter()
            metrics = run_episode(cfg, shard_idx, world)
            elapsed = time.perf_counter() - t0
            metrics["wall_seconds"] = elapsed
            metrics["switch_pts"] = []
            results[name].append(metrics)
    print("=" * 100)
    print(f"REAL TRACE: {path}   ({n_shards} paired shards, "
          f"C={subset_cfg.get('C', 36)})")
    print("=" * 100)
    print(f"{'policy':<32}{'miss_ratio':>14}{'misses':>12}{'wall_s':>10}")
    for name in policies:
        metrics_list = results[name]
        mu_miss, ci_miss = ci95([m["miss_ratio"] for m in metrics_list])
        mean_misses = mean([m["total_misses"] for m in metrics_list])
        wall = mean([m["wall_seconds"] for m in metrics_list])
        print(f"{LABEL[name]:<32}{mu_miss:>9.4f} ±{ci_miss:<4.4f}"
              f"{mean_misses:>12.0f}{wall:>10.2f}")
    print("\n-- bars (real trace) --")
    dc = [m["miss_ratio"] for m in results["driftcache"]]
    for baseline in TRACE_BASELINES:
        if baseline == "driftcache":
            continue
        br = [m["miss_ratio"] for m in results[baseline]]
        diff = mean(dc) - mean(br)
        p = wilcoxon_p(dc, br)
        print(f"  vs {baseline:<18} miss_diff={diff:+.4f}  p={p:.2e}  "
              f"{'better' if diff < 0 else 'worse'}")
    if emit_latex:
        print()
        print(_latex_table(results, policies, trace_mode=True))
    return results


# ============================================================== main


def main() -> None:
    argv = sys.argv[1:]
    if not argv:
        argv = ["all"]
    stage = argv[0]
    emit_latex = "--latex" in argv
    argv = [a for a in argv if not a.startswith("--")]
    if not argv:
        argv = [stage]
    if stage == "audit":
        ok = audit_recompute_dist()
        sys.exit(0 if ok else 1)
    if stage == "trace":
        if len(argv) < 2:
            print("usage: python3 driftcache.py trace PATH.csv [--latex]",
                  file=sys.stderr)
            sys.exit(1)
        trace_path = argv[1]
        run_trace_benchmark(trace_path, dict(), emit_latex=emit_latex)
        return
    n_seeds = 12
    if len(argv) > 1:
        try:
            n_seeds = int(argv[1])
        except ValueError:
            pass
    if stage in ("smoke", "all"):
        t0 = time.time()
        seeds = list(range(3))
        subset = {k: POLICIES[k] for k in
                  ("ttl", "sieve", "s3fifo", "driftcache_static",
                   "driftcache", "oracle_clairvoyant")}
        results = print_comparison_table(
            dict(T=4000), seeds, subset,
            "SMOKE TEST (sanity, not statistics)",
            emit_latex=emit_latex)
        report_detection_quality(results, seeds)
        print(f"[smoke done in {time.time() - t0:.0f}s]")
    if stage in ("base", "all"):
        t0 = time.time()
        seeds = list(range(n_seeds))
        results = print_comparison_table(
            dict(), seeds, POLICIES,
            "BASE WORLD: driftcache vs all baselines",
            emit_latex=emit_latex)
        report_detection_quality(results, seeds)
        check_base_acceptance_criteria(results, seeds)
        print(f"[base done in {time.time() - t0:.0f}s]")
    if stage in ("churn", "all"):
        t0 = time.time()
        seeds = list(range(n_seeds))
        results = print_comparison_table(
            dict(mean_regime=500.0), seeds, POLICIES,
            "EXTREME CHURN: regime shift every ~500 steps",
            emit_latex=emit_latex)
        report_detection_quality(results, seeds)
        check_churn_acceptance_criteria(results, seeds)
        print(f"[churn done in {time.time() - t0:.0f}s]")
    if stage == "scale":
        t0 = time.time()
        seeds = list(range(n_seeds))
        subset = {k: POLICIES[k] for k in
                  ("ttl", "sieve", "s3fifo", "driftcache_static",
                   "driftcache", "oracle_clairvoyant")}
        results = print_comparison_table(
            dict(T=30_000, N=1000, M=100, C=100, G=200, s=8),
            seeds, subset,
            "SCALE TEST (T=30k, N=1000, M=100, C=100, G=200)",
            emit_latex=emit_latex)
        report_detection_quality(results, seeds)
        print(f"[scale done in {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()