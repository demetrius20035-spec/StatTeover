"""check_04_transform.py — метод обратной функции, замена переменной, PIT.

1) Метод обратной функции (Th. 4.4) — собственные реализации X = Q(U):
   Exp(λ=2): −ln(1−U)/λ;  Коши: tan(π(U − 1/2));  дискретное распределение
   на {0,1,2,3} с вероятностями (0.1, 0.2, 0.3, 0.4): searchsorted по CDF.
   Сверка: KS-тест (непрерывные), частоты с CI и χ²-тест (дискретное).
2) Замена переменной (Th. 4.7): плотности, выведенные в главе, против scipy:
   Y = X², X ~ N(0,1)            → χ²(1);
   Y = e^X, X ~ N(0,1)           → логнормальное;
   Y = −ln U                     → Exp(1);
   Y = sin²(πΘ/2), Θ ~ U(0,1)    → арксинус-плотность 1/(π√(y(1−y)));
   Y = aX + b                    → (1/|a|) f((y−b)/a).
   Плюс KS-тест выборки 10^5 против CDF.
3) Преобразование интегральной вероятности (Th. 4.5): F(X) ~ U(0,1) для
   непрерывной F (KS); для Пуассона(3) — НЕ равномерно: P(F(X) ≤ 0.5) =
   P(X ≤ 2); рандомизированный PIT V = F(X−) + W·p(X) равномерен.
"""
import math

import numpy as np
from scipy import stats

from common import mc_check, rng, save

R = rng(3)
n = 10**5
out = {}

# ---------- 1) метод обратной функции ---------------------------------------------
U = R.random(n)
lam = 2.0
Xe = -np.log1p(-U) / lam
Xc = np.tan(np.pi * (R.random(n) - 0.5))
p = np.array([0.1, 0.2, 0.3, 0.4])
cdf = np.cumsum(p)
Xd = np.searchsorted(cdf, R.random(n), side="left")   # наименьшее k с F(k) ≥ u
cnt = np.bincount(Xd, minlength=4)
out["inverse"] = {
    "exp": {"ks_p": float(stats.kstest(Xe, stats.expon(scale=1 / lam).cdf).pvalue)},
    "cauchy": {"ks_p": float(stats.kstest(Xc, stats.cauchy.cdf).pvalue),
               "median_abs": float(np.median(np.abs(Xc))), "max_abs": float(np.max(np.abs(Xc)))},
    "discrete": {"p": p.tolist(), "counts": cnt.tolist(),
                 "checks": [mc_check(int(cnt[k]), n, float(p[k])) for k in range(4)],
                 "chi2_p": float(stats.chisquare(cnt, n * p).pvalue)},
}

# ---------- 2) замена переменной ------------------------------------------------------
y = np.linspace(0.01, 6, 400)
Z = R.standard_normal(n)
phi = stats.norm.pdf
f_sq = (phi(np.sqrt(y)) + phi(-np.sqrt(y))) / (2 * np.sqrt(y))      # Th. 4.7, две ветви
f_exp = phi(np.log(y)) / y
f_mlog = np.exp(-y)
ya = np.linspace(0.001, 0.999, 400)
f_arc = 1 / (np.pi * np.sqrt(ya * (1 - ya)))
a, b = -3.0, 1.0
yl = np.linspace(-8, 10, 400)
f_lin = phi((yl - b) / a) / abs(a)
th = R.random(n)
out["change_of_variables"] = {
    "square": {"max_abs_diff_vs_scipy": float(np.max(np.abs(f_sq - stats.chi2(1).pdf(y)))),
               "ks_p": float(stats.kstest(Z ** 2, stats.chi2(1).cdf).pvalue)},
    "exp": {"max_abs_diff_vs_scipy": float(np.max(np.abs(f_exp - stats.lognorm(1).pdf(y)))),
            "ks_p": float(stats.kstest(np.exp(R.standard_normal(n)), stats.lognorm(1).cdf).pvalue)},
    "minus_log_u": {"max_abs_diff_vs_scipy": float(np.max(np.abs(f_mlog - stats.expon.pdf(y)))),
                    "ks_p": float(stats.kstest(-np.log(R.random(n)), stats.expon.cdf).pvalue)},
    "arcsine": {"max_abs_diff_vs_scipy": float(np.max(np.abs(f_arc - stats.arcsine.pdf(ya)))),
                "ks_p": float(stats.kstest(np.sin(np.pi * th / 2) ** 2, stats.arcsine.cdf).pvalue)},
    "linear": {"max_abs_diff_vs_scipy": float(np.max(np.abs(f_lin - stats.norm(b, abs(a)).pdf(yl)))),
               "ks_p": float(stats.kstest(a * R.standard_normal(n) + b, stats.norm(b, abs(a)).cdf).pvalue)},
}
out["change_of_variables"]["max_abs_diff_all"] = max(v["max_abs_diff_vs_scipy"]
                                                     for v in out["change_of_variables"].values())

# ---------- 3) PIT -------------------------------------------------------------------
pit = {}
for name, d in (("N(0,1)", stats.norm()), ("Exp(1)", stats.expon()), ("Cauchy", stats.cauchy()),
                ("Beta(0.5,0.5)", stats.beta(0.5, 0.5))):
    X = d.ppf(R.random(n)) if name != "N(0,1)" else R.standard_normal(n)
    pit[name] = float(stats.kstest(d.cdf(X), "uniform").pvalue)
out["pit_continuous_ks_p"] = pit
lamP = 3.0
P = stats.poisson(lamP)
Xp = R.poisson(lamP, n)
Fp = P.cdf(Xp)
out["pit_discrete"] = {
    "lambda": lamP, "F2": float(P.cdf(2)), "F3": float(P.cdf(3)),
    "P_F_le_half_exact": float(P.cdf(2)),
    "check_F_le_half": mc_check(int((Fp <= 0.5).sum()), n, float(P.cdf(2))),
    "ks_p_naive": float(stats.kstest(Fp, "uniform").pvalue),
    "n_distinct_values": int(np.unique(Fp).size),
}
V = P.cdf(Xp - 1) + R.random(n) * P.pmf(Xp)
out["pit_discrete"]["ks_p_randomized"] = float(stats.kstest(V, "uniform").pvalue)
out["pit_discrete"]["check_V_le_half"] = mc_check(int((V <= 0.5).sum()), n, 0.5)
print(out)
save("transform", out)
