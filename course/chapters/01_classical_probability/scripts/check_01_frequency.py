"""check_01_frequency.py — частотный подход и ЗБЧ Бернулли (Th 1.8).

  * Лемма 1.1 (точно, Fraction): Σ_k k b(k) = np, Σ_k (k-np)^2 b(k) = npq
    для n = 1..30 и нескольких рациональных p;
  * хвост P(|ν_n - p| >= ε): точное значение (биномиальная сумма),
    оценка Чебышёва pq/(nε^2), оценка Хёффдинга 2exp(-2nε^2)
    (последняя в главе НЕ доказывается — только сверяется численно),
    Монте-Карло 10^5 повторов на каждое n;
  * траектории частоты ν_n для рисунка (200 траекторий длины 10^5);
  * «сколько бросков нужно» по Чебышёву и точно.
"""
import os
from fractions import Fraction
from math import comb

import numpy as np
from scipy import stats

from common import DATA, rng, save

R = rng(4)
out = {}

# ---------- Лемма: моменты биномиального распределения (точно) ---------
lemma_ok = True
for p in (Fraction(1, 2), Fraction(1, 3), Fraction(3, 10), Fraction(5, 7)):
    q = 1 - p
    for n in range(1, 31):
        b = [comb(n, k) * p**k * q ** (n - k) for k in range(n + 1)]
        s0 = sum(b)
        s1 = sum(k * b[k] for k in range(n + 1))
        s2 = sum((k - n * p) ** 2 * b[k] for k in range(n + 1))
        sff = sum(k * (k - 1) * b[k] for k in range(n + 1))
        lemma_ok &= (s0 == 1) and (s1 == n * p) and (s2 == n * p * q) and (sff == n * (n - 1) * p**2)
out["lemma_binomial_moments_exact"] = lemma_ok

# ---------- хвосты и оценки ---------------------------------------------
# Для p = 1/2 и ε = 1/m событие |k/n - 1/2| >= 1/m  <=>  |2mk - mn| >= 2n
# (целочисленное сравнение — без ошибок округления на границе).
def tail_exact_half(n, m):
    k = np.arange(n + 1)
    mask = np.abs(2 * m * k - m * n) >= 2 * n
    return float(stats.binom.pmf(k[mask], n, 0.5).sum())


def in_tail_half(counts, n, m):
    return np.abs(2 * m * counts - m * n) >= 2 * n


p, m_eps = 0.5, 20
eps = 1 / m_eps
REPS = 10**5
rows = []
for n in (10, 30, 100, 300, 1000, 3000, 10000):
    exact = tail_exact_half(n, m_eps)
    counts = R.binomial(n, p, size=REPS)
    mc = float(np.mean(in_tail_half(counts, n, m_eps)))
    cheb = p * (1 - p) / (n * eps**2)
    hoef = float(2 * np.exp(-2 * n * eps**2))
    rows.append({"n": n, "exact": exact, "mc": mc, "chebyshev": cheb, "hoeffding": hoef,
                 "cheb_holds": bool(exact <= cheb), "hoef_holds": bool(exact <= hoef)})
out["tails"] = {"p": p, "eps": eps, "reps": REPS, "rows": rows,
                "cheb_holds_all": all(r["cheb_holds"] for r in rows),
                "hoef_holds_all": all(r["hoef_holds"] for r in rows)}

# ---------- «сколько бросков нужно» -------------------------------------
# ε = 0.01 (m = 100), δ = 0.05, p = 1/2. Хвост немонотонен по n (чётность),
# поэтому полный перебор n = 1..n_cheb.
m2, delta = 100, 0.05
eps2 = 1 / m2
n_cheb_worst = int(np.ceil(1 / (4 * delta * eps2**2)))   # max pq = 1/4
ns = np.arange(1, n_cheb_worst + 1)
k_lo = (49 * ns) // 100                 # 100k <= 49n
k_hi = -((-51 * ns) // 100)             # 100k >= 51n  (ceil)
tails = stats.binom.cdf(k_lo, ns, 0.5) + stats.binom.sf(k_hi - 1, ns, 0.5)
ok = tails <= delta
n_first = int(ns[np.argmax(ok)])
bad = np.where(~ok)[0]
n_all_after = int(ns[bad[-1]] + 1) if len(bad) else 1
# контроль: точная функция поэлементно совпадает с векторной в окрестности
ctrl = {int(n): (tail_exact_half(int(n), m2), float(tails[n - 1])) for n in (n_first, n_first + 1, n_all_after - 1, n_all_after)}
assert all(abs(a - b) < 1e-12 for a, b in ctrl.values())
mc_at = float(np.mean(in_tail_half(R.binomial(n_all_after, 0.5, size=REPS), n_all_after, m2)))
out["sample_size"] = {"eps": eps2, "delta": delta, "n_chebyshev": n_cheb_worst,
                      "n_first": n_first, "tail_at_n_first": float(tails[n_first - 1]),
                      "tail_at_n_first_plus_1": float(tails[n_first]),
                      "n_all_after": n_all_after, "tail_at_n_all_after": float(tails[n_all_after - 1]),
                      "tail_at_n_all_after_minus_1": float(tails[n_all_after - 2]),
                      "mc_at_n_all_after": mc_at,
                      "n_normal_approx": int(np.ceil((stats.norm.ppf(1 - delta / 2) * 0.5 / eps2) ** 2)),
                      "ratio_cheb_to_exact": n_cheb_worst / n_all_after}

# ---------- траектории для рисунка --------------------------------------
NTRAJ, NLEN, PT = 200, 10**5, 0.3
traj_idx = np.unique(np.round(np.logspace(0, 5, 400)).astype(int))
nu = np.empty((NTRAJ, len(traj_idx)))
for i in range(NTRAJ):
    x = R.random(NLEN) < PT
    nu[i] = np.cumsum(x)[traj_idx - 1] / traj_idx
final = nu[:, -1]
eps_band = 0.01
out["trajectories"] = {
    "p": PT, "ntraj": NTRAJ, "len": NLEN,
    "final_mean": float(final.mean()), "final_sd": float(final.std(ddof=1)),
    "final_sd_theory": float(np.sqrt(PT * (1 - PT) / NLEN)),
    "share_outside_eps_at_end": float(np.mean(np.abs(final - PT) >= eps_band)),
    "cheb_bound_at_end": PT * (1 - PT) / (NLEN * eps_band**2),
    "max_abs_dev_at_end": float(np.max(np.abs(final - PT))),
}
np.savez_compressed(os.path.join(DATA, "frequency_trajectories.npz"), n=traj_idx, nu=nu, p=PT)

print(out["lemma_binomial_moments_exact"])
for r in rows:
    print(r)
print(out["sample_size"])
print(out["trajectories"])
save("frequency", out)
