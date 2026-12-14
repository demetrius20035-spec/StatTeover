"""check_06_order_stats.py — порядковые статистики, доверительные интервалы для квантилей,
асимптотика выборочной медианы.

1) Th. 6.5 точно (Fraction): P(X_(k) ≤ x) = P(Bin(n, F(x)) ≥ k) — полный перебор выборок
   кости при n = 3, 4; Монте-Карло для Exp(1); X_(k) из U(0,1) ~ Beta(k, n+1−k) (KS, моменты).
2) Свободный от распределения ДИ для медианы [X_(j), X_(n+1−j)] (Следствие 6.1):
   точное покрытие P(j ≤ Bin(n, 1/2) ≤ n − j) и Монте-Карло для N(0,1), Exp(1), Коши;
   то же для квантиля уровня 0.9; дискретные данные (Пуассон).
3) Th. 6.6: n·Var(медианы) → 1/(4 f(m)²), n·Var(среднего) = σ²; асимптотическая
   относительная эффективность ARE = σ² · 4 f(m)² для 8 распределений; квантиль 0.9 Exp(1).
"""
import itertools
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(2)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- 1) распределение порядковых статистик ------------------------------------------
for n in (3, 4):
    counts = {}
    for s in itertools.product(range(1, 7), repeat=n):
        srt = sorted(s)
        for k in range(1, n + 1):
            for x in range(1, 7):
                if srt[k - 1] <= x:
                    counts[(k, x)] = counts.get((k, x), 0) + 1
    for k in range(1, n + 1):
        for x in range(1, 7):
            p_enum = Fr(counts.get((k, x), 0), 6**n)
            Fx = Fr(x, 6)
            p_formula = sum(math.comb(n, i) * Fx**i * (1 - Fx) ** (n - i) for i in range(k, n + 1))
            chk("th65_die_exact", p_enum == p_formula)
out["th65_example"] = {"n": 4, "k": 2, "x": 3,
                       "p": sum(math.comb(4, i) * Fr(1, 2) ** 4 for i in range(2, 5))}   # P(X_(2) ≤ 3)

# Монте-Карло: Exp(1), n = 10, k = 3, x = 0.3
n, k, x, reps = 10, 3, 0.3, 10**5
X = np.sort(R.exponential(size=(reps, n)), axis=1)
p_th = float(stats.binom(n, 1 - math.exp(-x)).sf(k - 1))
out["th65_exp_mc"] = mc_check(int((X[:, k - 1] <= x).sum()), reps, p_th)
# U(0,1): X_(3) из n = 10 ~ Beta(3, 8)
U3 = np.sort(R.random((reps, n)), axis=1)[:, 2]
out["beta_order_stat"] = {"ks_p": float(stats.kstest(U3, stats.beta(3, 8).cdf).pvalue),
                          "mean_mc": float(U3.mean()), "mean_exact": 3 / 11,
                          "mean_se": float(U3.std() / math.sqrt(reps))}

# ---------- 2) ДИ для медианы и квантилей ---------------------------------------------------
def median_ci_j(n, level=0.95):
    """Наибольшее j, при котором P(j ≤ Bin(n,1/2) ≤ n − j) ≥ level."""
    B = stats.binom(n, 0.5)
    best = None
    for j in range(1, n // 2 + 1):
        cov = B.cdf(n - j) - B.cdf(j - 1)
        if cov >= level:
            best = (j, float(cov))
    return best


ci_rows = []
for n in (10, 20, 30, 50, 100, 200, 1000):
    j, cov = median_ci_j(n)
    approx = n / 2 - 1.96 * math.sqrt(n) / 2
    ci_rows.append({"n": n, "j": j, "k": n + 1 - j, "coverage_exact": cov, "j_normal_approx": approx})
out["median_ci"] = ci_rows

mc_cov = {}
for n in (20, 100):
    j, cov = median_ci_j(n)
    reps = 10**4
    for name, d, med in (("N(0,1)", stats.norm(), 0.0), ("Exp(1)", stats.expon(), math.log(2)),
                         ("Коши", stats.cauchy(), 0.0)):
        S = np.sort(d.rvs(size=(reps, n), random_state=R), axis=1)
        hit = (S[:, j - 1] <= med) & (med <= S[:, n - j])
        mc_cov[f"{name}_n{n}"] = mc_check(int(hit.sum()), reps, cov)
out["median_ci_mc"] = mc_cov

# квантиль уровня 0.9 при n = 100: [X_(j), X_(k)] с покрытием P(j ≤ Bin(100, 0.9) ≤ k − 1)
n, u = 100, 0.9
B = stats.binom(n, u)
best = None
for j in range(1, n + 1):
    for kk in range(j + 1, n + 1):
        cov = B.cdf(kk - 1) - B.cdf(j - 1)
        if cov >= 0.95 and (best is None or kk - j < best[1] - best[0]
                            or (kk - j == best[1] - best[0] and abs(cov - 0.95) < abs(best[2] - 0.95))):
            best = (j, kk, float(cov))
j, kk, cov = best
reps = 10**4
S = np.sort(R.exponential(size=(reps, n)), axis=1)
q = -math.log(1 - u)
out["q90_ci"] = {"n": n, "j": j, "k": kk, "coverage_exact": cov,
                 "mc": mc_check(int(((S[:, j - 1] <= q) & (q <= S[:, kk - 1])).sum()), reps, cov)}

# дискретные данные: Пуассон(3.5), медиана 3; интервал с теми же j при n = 20 консервативен
n = 20
j, cov = median_ci_j(n)
S = np.sort(stats.poisson(3.5).rvs(size=(reps, n), random_state=R), axis=1)
hit = (S[:, j - 1] <= 3) & (3 <= S[:, n - j])
out["poisson_ci"] = {"n": n, "j": j, "nominal": cov, "coverage_mc": float(hit.mean()),
                     "se": float(math.sqrt(hit.mean() * (1 - hit.mean()) / reps))}
chk("poisson_conservative", hit.mean() >= cov)

# точное покрытие как функция n — для рисунка
cov_curve = []
for n in range(5, 201):
    jj = median_ci_j(n)
    cov_curve.append(jj[1] if jj else float("nan"))
np.savez_compressed(f"{DATA}/median_ci_coverage.npz", n=np.arange(5, 201), coverage=np.array(cov_curve))

# ---------- 3) асимптотическая дисперсия медианы, ARE -----------------------------------------
dists = [
    ("N(0,1)", stats.norm(), 0.0),
    ("Лаплас", stats.laplace(), 0.0),
    ("логистическое", stats.logistic(), 0.0),
    ("t(5)", stats.t(5), 0.0),
    ("t(3)", stats.t(3), 0.0),
    ("U(0,1)", stats.uniform(), 0.5),
    ("Exp(1)", stats.expon(), math.log(2)),
    ("Коши", stats.cauchy(), 0.0),
]
are_rows = []
hist = {}
bins = np.linspace(-0.6, 0.6, 61)
for name, d, med in dists:
    f2 = float(d.pdf(med)) ** 2
    th_med = 1 / (4 * f2)
    var = float(d.var())
    row = {"name": name, "nvar_median_theory": th_med, "var": var if math.isfinite(var) else None,
           "ARE_theory": var * 4 * f2 if math.isfinite(var) else None}
    for n, reps in ((101, 20000), (1001, 4000)):
        Xs = d.rvs(size=(reps, n), random_state=R)
        meds = np.median(Xs, axis=1)
        means = Xs.mean(axis=1)
        row[f"nvar_median_{n}"] = float(n * meds.var())
        row[f"nvar_mean_{n}"] = float(n * means.var()) if math.isfinite(var) else None
        row[f"ARE_mc_{n}"] = float(means.var() / meds.var()) if math.isfinite(var) else None
        if name in ("N(0,1)", "Коши") and n == 101:
            # плотность нормирована на ВСЕ значения (не только попавшие в окно ±0.6):
            # у среднего Коши большая часть массы вне окна
            w_ = bins[1] - bins[0]
            hist[f"{name}_median"] = np.histogram(meds - med, bins=bins)[0] / (reps * w_)
            hist[f"{name}_mean"] = np.histogram(means - med, bins=bins)[0] / (reps * w_)
            row["share_mean_in_window"] = float((np.abs(means - med) <= 0.6).mean())
            if name == "Коши":     # среднее n величин Коши — снова Коши: P(|C| ≤ 0.6) = (2/π)·arctg 0.6
                row["share_mean_in_window_theory"] = 2 / math.pi * math.atan(0.6)
            row["iqr_mean_101"] = float(np.subtract(*np.quantile(means, [0.75, 0.25])))
            row["iqr_median_101"] = float(np.subtract(*np.quantile(meds, [0.75, 0.25])))
        if name == "U(0,1)" and n == 101:
            # медиана — X_(51) ~ Beta(51, 51): точная дисперсия
            row["nvar_median_exact_101"] = 101 * float(stats.beta(51, 51).var())
    # конечная выборка сходится к асимптотике: расхождение < 6% при n = 1001
    chk("th66_asymptotic", abs(row["nvar_median_1001"] / th_med - 1) < 0.06)
    are_rows.append(row)
out["are"] = are_rows
np.savez_compressed(f"{DATA}/median_vs_mean.npz", bins=bins,
                    **{k.replace("(", "").replace(")", "").replace(",", ""): v for k, v in hist.items()})

# квантиль 0.9 для Exp(1): асимптотика u(1−u)/f(q)² = 0.09/0.01 = 9
n, reps = 1001, 4000
Q = np.quantile(R.exponential(size=(reps, n)), 0.9, axis=1)
out["q90_exp_var"] = {"n": n, "nvar_mc": float(n * Q.var()), "theory": 0.9 * 0.1 / 0.1**2,
                      "nvar_median_exp_theory": 1.0}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print(ci_rows)
print({k: (v["p_hat"], v["p_true"], v["covered"]) for k, v in mc_cov.items()})
print(out["q90_ci"], out["poisson_ci"], out["th65_exp_mc"], out["beta_order_stat"])
for r in are_rows:
    print(r)
print(out["q90_exp_var"])
save("order_stats", out)
