"""check_09_theory.py — проверки теоретической части главы 09 (ЗБЧ).

  * Th. 9.5 (УЗБЧ при E X⁴ < ∞): E(S_n − nμ)⁴ = nμ₄ + 3n(n−1)σ⁴ — точно (Fraction, свёртка) для кости и
    Bern(1/3); хвостовые суммы границ Th. 9.5 и Хёффдинга для P(sup_{m≥N} |X̄_m − μ| > ε);
  * Лемма 9.4 (Хёффдинг): ψ(t) = ln E e^{t(X−μ)} ≤ t²(b−a)²/8 и дисперсия «наклонённого» закона ≤ (b−a)²/4
    для Bern(p) на сетке p и 500 случайных дискретных законов на [0, 1];
  * Лемма 9.2 (усечение в доказательстве Хинчина) для Pareto(α = 1.5): n P(X > n), E[X² 1{X ≤ n}]/n,
    смещение усечённого среднего — формулы против квадратуры; итоговая граница доказательства;
  * Лемма 9.3(b) (Борель–Кантелли II): P(ни одно A_k, N ≤ k ≤ M) = (N−1)/M при P(A_k) = 1/k — точно;
  * тождество s² = n/(n−1)·(mean(x²) − x̄²) — точно на рациональных данных.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, special

from common import rng, save

R = rng(1)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- четвёртый центральный момент суммы --------------------------------------------------------
def fourth_rows(values, probs, nmax):
    mu = sum(v * p for v, p in zip(values, probs))
    cen = [v - mu for v in values]
    s2 = sum(c**2 * p for c, p in zip(cen, probs))
    m4 = sum(c**4 * p for c, p in zip(cen, probs))
    dist = {Fr(0): Fr(1)}
    rows = []
    for n in range(1, nmax + 1):
        new = {}
        for s, w in dist.items():
            for c, p in zip(cen, probs):
                new[s + c] = new.get(s + c, 0) + w * p
        dist = new
        exact = sum(s**4 * w for s, w in dist.items())
        formula = n * m4 + 3 * n * (n - 1) * s2**2
        chk("fourth_moment", exact == formula)
        rows.append({"n": n, "exact": exact, "formula": formula})
    return {"sigma2": s2, "mu4": m4, "rows": rows}


out["fourth_die"] = fourth_rows([Fr(k) for k in range(1, 7)], [Fr(1, 6)] * 6, 6)
out["fourth_bern"] = fourth_rows([Fr(0), Fr(1)], [Fr(2, 3), Fr(1, 3)], 10)

# хвостовые суммы: P(sup_{m≥N} |X̄_m − μ| > ε) ≤ Σ_{m≥N} b_m (Bern(1/2), ε = 0.1)
EPS = 0.1
s2, m4 = 0.25, 0.0625
tails = []
for N in (100, 1000, 10**4):
    m = np.arange(N, 10**7, dtype=float)
    b4 = (m * m4 + 3 * m * (m - 1) * s2**2) / (m**4 * EPS**4)
    tail4 = float(b4.sum()) + 3 * s2**2 / EPS**4 / (10**7)          # остаток Σ_{m≥10⁷} 3σ⁴/(m²ε⁴) ≤ 3σ⁴/(ε⁴·10⁷)
    hoef = 2 * math.exp(-2 * N * EPS**2) / (1 - math.exp(-2 * EPS**2))
    tails.append({"N": N, "tail_fourth": tail4, "tail_hoeffding": hoef})
out["sup_tail_bounds"] = {"eps": EPS, "rows": tails}

# ---------- лемма Хёффдинга ---------------------------------------------------------------------------
T = np.linspace(-20, 20, 801)
T = T[T != 0]


def psi_and_tilt(x, w):
    """ψ(t) = ln E e^{t(X−μ)} и дисперсия наклонённого закона для дискретного X (атомы x, веса w)."""
    mu = float((x * w).sum())
    c = x - mu
    a = T[:, None] * c[None, :] + np.log(w)[None, :]
    psi = special.logsumexp(a, axis=1)
    q = np.exp(a - psi[:, None])
    m1 = (q * c).sum(axis=1)
    var = (q * c**2).sum(axis=1) - m1**2
    return psi, var


max_ratio, max_ratio_at, max_tvar = 0.0, None, 0.0
for p in np.linspace(0.01, 0.99, 99):
    psi, var = psi_and_tilt(np.array([0.0, 1.0]), np.array([1 - p, p]))
    r = psi / (T**2 / 8)
    chk("hoeffding_lemma", bool(np.all(psi <= T**2 / 8 + 1e-12)))
    chk("tilted_var", bool(np.all(var <= 0.25 + 1e-12)))
    if r.max() > max_ratio:
        max_ratio, max_ratio_at = float(r.max()), {"p": float(p), "t": float(T[r.argmax()])}
    max_tvar = max(max_tvar, float(var.max()))
for _ in range(500):
    k = int(R.integers(2, 12))
    x = np.sort(R.random(k))
    x[0], x[-1] = 0.0, 1.0
    w = R.dirichlet(np.ones(k))
    psi, var = psi_and_tilt(x, w)
    chk("hoeffding_lemma", bool(np.all(psi <= T**2 / 8 + 1e-12)))
    chk("tilted_var", bool(np.all(var <= 0.25 + 1e-12)))
    r = psi / (T**2 / 8)
    if r.max() > max_ratio:
        max_ratio, max_ratio_at = float(r.max()), {"p": None, "t": float(T[r.argmax()])}
    max_tvar = max(max_tvar, float(var.max()))
out["hoeffding_lemma"] = {"max_ratio": max_ratio, "argmax": max_ratio_at, "max_tilted_var": max_tvar,
                          "n_dists": 99 + 500, "t_grid": [float(T.min()), float(T.max()), int(T.size)]}

# ---------- усечение (Хинчин) для Pareto(α = 1.5) ------------------------------------------------------
A = 1.5
MU = A / (A - 1)
pdf = lambda x: A * x ** (-A - 1)
trunc = []
for n in (10, 100, 10**3, 10**4, 10**5, 10**6):
    tail = n * n ** (-A)                                         # n P(X > n)
    m2 = A / (2 - A) * (n ** (2 - A) - 1)                        # E[X² 1{X ≤ n}]
    bias = A / (A - 1) * n ** (1 - A)                            # μ − E[X 1{X ≤ n}]
    m2_q = integrate.quad(lambda x: x * x * pdf(x), 1, n, limit=200)[0]
    bias_q = MU - integrate.quad(lambda x: x * pdf(x), 1, n, limit=200)[0]
    chk("truncation_formulas", abs(m2_q / m2 - 1) < 1e-8 and abs(bias_q / bias - 1) < 1e-6)
    eps = 0.5
    bound = tail + (m2 / n) / (eps - bias) ** 2 if eps > bias else float("inf")
    trunc.append({"n": n, "nP_tail": tail, "m2_over_n": m2 / n, "bias": bias, "khinchin_bound": bound})
out["truncation"] = {"alpha": A, "mu": MU, "eps": 0.5, "rows": trunc}

# ---------- Борель–Кантелли II: P(A_k) = 1/k ----------------------------------------------------------
bc = []
for N, M in ((2, 10), (10, 20), (100, 200), (1000, 2000), (10, 10**4)):
    prod = Fr(1)
    for k in range(N, M + 1):
        prod *= 1 - Fr(1, k)
    chk("bc2_product", prod == Fr(N - 1, M))
    bc.append({"N": N, "M": M, "P_none": prod})
out["borel_cantelli"] = bc

# ---------- s² через средние ---------------------------------------------------------------------------
for _ in range(20):
    n = int(R.integers(2, 15))
    x = [Fr(int(v), int(d)) for v, d in zip(R.integers(-50, 50, n), R.integers(1, 9, n))]
    xb = sum(x) / n
    s2 = sum((v - xb) ** 2 for v in x) / (n - 1)
    alt = Fr(n, n - 1) * (sum(v * v for v in x) / n - xb**2)
    chk("s2_identity", s2 == alt)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print({k: v for k, v in out.items() if k not in ("fourth_die", "fourth_bern")})
save("theory", out)
