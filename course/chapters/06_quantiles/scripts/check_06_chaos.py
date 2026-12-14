"""check_06_chaos.py — квантили инвариантной меры логистического отображения f(x) = 4x(1 − x).

Инвариантная плотность ρ(x) = 1/(π√(x(1−x))), F(x) = (2/π)·arcsin √x (гл. 4), откуда
Q(u) = sin²(πu/2).
1) Q(u) против scipy.stats.arcsine.ppf; выборочные квантили орбиты длины 10⁷.
2) «Типичное» значение: медиана = среднее = 1/2, но там плотность минимальна;
   P(|X − 1/2| < 0.05) против P(X < 0.05 или X > 0.95).
3) Символическая динамика: I_n = 1{x_n < 1/2} — независимые честные монеты
   (сопряжение с «палаткой»). Проверка: частоты слов длины m = 1…10 по неперекрывающимся
   блокам орбиты 10⁷, критерий χ².
4) Ансамбль 20 000 орбит длины 50 со старта из ρ: число точек ниже медианы ~ Bin(50, 1/2),
   и свободный от распределения ДИ для медианы сохраняет покрытие; для квантиля 0.1
   индикаторы зависимы, дисперсия числа попаданий больше биномиальной, и
   «независимый» ДИ теряет покрытие.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(8)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


Q = lambda u: np.sin(np.pi * np.asarray(u) / 2) ** 2
F = lambda x: 2 / np.pi * np.arcsin(np.sqrt(x))
us = np.linspace(0.001, 0.999, 999)
err = float(np.max(np.abs(Q(us) - stats.arcsine.ppf(us))))
chk("Q_formula", err < 1e-12)
chk("F_Q_inverse", float(np.max(np.abs(F(Q(us)) - us))) < 1e-12)
out["Q_formula_max_err"] = err

# орбита
N = 10**7
x = 0.1234
for _ in range(1000):
    x = 4 * x * (1 - x)
orb = np.empty(N)
for i in range(N):
    x = 4 * x * (1 - x)
    orb[i] = x
qs = {}
for u in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
    qs[str(u)] = {"exact": float(Q(u)), "orbit": float(np.quantile(orb, u))}
out["orbit_quantiles"] = qs
out["orbit_N"] = N

# «типичное» значение
p_mid = float(F(0.55) - F(0.45))
p_edges = float(F(0.05) + (1 - F(0.95)))
out["typical"] = {"P_mid": p_mid, "P_edges": p_edges, "pdf_at_median": 2 / math.pi,
                  "P_mid_orbit": float(((orb > 0.45) & (orb < 0.55)).mean()),
                  "P_edges_orbit": float(((orb < 0.05) | (orb > 0.95)).mean()),
                  "iqr": float(Q(0.75) - Q(0.25))}

# зависимость попаданий ниже q₀.₁: P(x_{n+1} < q | x_n < q) = F(x*)/0.1, где f(x*) = q,
# x* = (1 − √(1 − q))/2 (при x < q образ f(x) < q ⇔ x < x*)
q10_ = float(Q(0.1))
xs_ = (1 - math.sqrt(1 - q10_)) / 2
cond_exact = float(F(xs_)) / 0.1
below = orb < q10_
out["cond_q10"] = {"exact": cond_exact, "orbit": float((below[1:] & below[:-1]).sum() / below[:-1].sum()),
                   "x_star": xs_, "unconditional": 0.1}
chk("cond_q10", abs(out["cond_q10"]["orbit"] - cond_exact) < 0.01)

# символическая динамика
I = (orb < 0.5).astype(np.int64)
words = []
for m in range(1, 11):
    nb = N // m
    blocks = I[: nb * m].reshape(nb, m)
    codes = blocks @ (1 << np.arange(m)[::-1])
    cnt = np.bincount(codes, minlength=2**m)
    chi = stats.chisquare(cnt)
    words.append({"m": m, "blocks": nb, "chi2": float(chi.statistic), "p": float(chi.pvalue),
                  "max_rel_dev": float(np.max(np.abs(cnt / nb * 2**m - 1)))})
out["words"] = words
out["words_min_p"] = min(w["p"] for w in words)

# ансамбль орбит
n_orb, n = 20000, 50
X = np.empty((n_orb, n))
xx = Q(R.random(n_orb))
for t in range(n):
    xx = 4 * xx * (1 - xx)
    X[:, t] = xx
B_med = (X < 0.5).sum(axis=1)
q10 = float(Q(0.1))
B_10 = (X < q10).sum(axis=1)
out["ensemble"] = {"n_orbits": n_orb, "n": n,
                   "B_med_mean": float(B_med.mean()), "B_med_var": float(B_med.var()), "binom_var_med": n * 0.25,
                   "B_10_mean": float(B_10.mean()), "B_10_var": float(B_10.var()), "binom_var_10": n * 0.09}
# χ² согласия числа точек ниже медианы с Bin(50, 1/2) (объединяем хвосты)
k = np.arange(n + 1)
pk = stats.binom(n, 0.5).pmf(k)
obs = np.bincount(B_med, minlength=n + 1)
lo, hi = 15, 35
o = np.concatenate([[obs[:lo].sum()], obs[lo:hi + 1], [obs[hi + 1:].sum()]])
e = n_orb * np.concatenate([[pk[:lo].sum()], pk[lo:hi + 1], [pk[hi + 1:].sum()]])
out["ensemble"]["chi2_med_p"] = float(stats.chisquare(o, e).pvalue)


def ci_bounds(n, u, level=0.95):
    B = stats.binom(n, u)
    best = None
    for j in range(1, n + 1):
        for kk in range(j + 1, n + 1):
            cov = B.cdf(kk - 1) - B.cdf(j - 1)
            if cov >= level and (best is None or kk - j < best[1] - best[0]):
                best = (j, kk, float(cov))
    return best


S = np.sort(X, axis=1)
def median_ci(n, level=0.95):
    """Симметричный интервал [X_(j), X_(n+1−j)] с наибольшим j (как в check_06_order_stats.py)."""
    B = stats.binom(n, 0.5)
    best = None
    for j in range(1, n // 2 + 1):
        cov = B.cdf(n - j) - B.cdf(j - 1)
        if cov >= level:
            best = (j, n + 1 - j, float(cov))
    return best


for name, u, qtrue in (("median", 0.5, 0.5), ("q10", 0.1, q10)):
    j, kk, cov = median_ci(n) if name == "median" else ci_bounds(n, u)
    hit = (S[:, j - 1] <= qtrue) & (qtrue <= S[:, kk - 1])
    out["ensemble"][f"ci_{name}"] = {"j": j, "k": kk, "nominal": cov, "coverage": float(hit.mean())}
    if name == "median":
        out["ensemble"]["ci_median"]["check"] = mc_check(int(hit.sum()), n_orb, cov)
# для сравнения — независимые выборки из ρ того же размера
Xi = np.sort(Q(R.random((n_orb, n))), axis=1)
j, kk, cov = ci_bounds(n, 0.1)
hit = (Xi[:, j - 1] <= q10) & (q10 <= Xi[:, kk - 1])
out["ensemble"]["ci_q10_iid"] = {"coverage": float(hit.mean()), "check": mc_check(int(hit.sum()), n_orb, cov)}

np.savez_compressed(f"{DATA}/chaos_quantiles.npz", u=us[::10], Q=Q(us[::10]),
                    emp=np.quantile(orb[::50], us[::10]), B_med=np.bincount(B_med, minlength=n + 1),
                    B_10=np.bincount(B_10, minlength=n + 1))

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print(qs, out["typical"])
for w in words:
    print(w)
print(out["ensemble"])
save("chaos", out)
