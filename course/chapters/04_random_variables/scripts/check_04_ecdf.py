"""check_04_ecdf.py — эмпирическая функция распределения и статистика Колмогорова.

1) Утв. 4.10: n F_n(x) ~ Bin(n, F(x)). n = 20, x = Q_N(0.3), 10^5 повторов.
2) Утв. 4.11: D_n = sup|F_n − F| при непрерывной F не зависит от F.
   (а) точное тождество: если X_i = Q(U_i) с одними и теми же U_i, то
       D_n совпадает для N(0,1), Exp(1), Коши и U(0,1) (с точностью float);
   (б) 10^4 повторов, n = 50: доля D_n > kstwo(50).ppf(0.95) ≈ 0.05 для каждого F;
   (в) дискретное F (Пуассон(3)): тест с теми же критическими значениями
       консервативен — доля отказов заметно меньше 0.05.
3) Иллюстрация теоремы Гливенко–Кантелли (без доказательства в главе):
   D_n и √n·D_n для n = 10 … 10^5, N(0,1).
4) Полоса DKW ε = √(ln(2/α)/(2n)): частота накрытия F полосой F_n ± ε.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(6)
out = {}


def ks_D(u_sorted):
    """D_n по отсортированным значениям F(X_(i)) (строки — повторы)."""
    n = u_sorted.shape[-1]
    i = np.arange(1, n + 1)
    return np.maximum(np.max(i / n - u_sorted, axis=-1), np.max(u_sorted - (i - 1) / n, axis=-1))


# ---------- 1) n F_n(x) ~ Bin ----------------------------------------------------------
n, reps = 20, 10**5
x0 = stats.norm.ppf(0.3)
cnt = (R.standard_normal((reps, n)) <= x0).sum(axis=1)
freq = np.bincount(cnt, minlength=n + 1)
pmf = stats.binom(n, 0.3).pmf(np.arange(n + 1))
mask = n * 0 + reps * pmf >= 5                              # χ² только по ячейкам с E ≥ 5
obs = np.append(freq[mask], freq[~mask].sum())
exp = np.append(reps * pmf[mask], reps * pmf[~mask].sum())
out["binomial"] = {
    "n": n, "F_x": 0.3, "reps": reps,
    "chi2_p": float(stats.chisquare(obs, exp).pvalue),
    "check_eq_6": mc_check(int(freq[6]), reps, float(pmf[6])),
    "check_le_3": mc_check(int(freq[:4].sum()), reps, float(stats.binom(n, 0.3).cdf(3))),
    "pmf_6": float(pmf[6]), "mean_count": float(cnt.mean()), "var_count": float(cnt.var()),
    "var_true": n * 0.3 * 0.7,
}

# ---------- 2) свобода от распределения -----------------------------------------------
n, reps = 50, 10**4
crit = float(stats.kstwo(n).ppf(0.95))
U = np.sort(R.random((reps, n)), axis=1)
dists = {"N(0,1)": stats.norm(), "Exp(1)": stats.expon(), "Cauchy": stats.cauchy(),
         "U(0,1)": stats.uniform()}
D_by = {}
for name, d in dists.items():
    X = d.ppf(U)                      # те же U → монотонно преобразованные выборки
    D_by[name] = ks_D(d.cdf(X))
base = D_by["U(0,1)"]
identity = {name: float(np.max(np.abs(D - base))) for name, D in D_by.items()}
# независимые выборки для оценки размера теста
size = {}
for name, d in dists.items():
    X = np.sort(d.rvs(size=(reps, n), random_state=R), axis=1)
    D = ks_D(d.cdf(X))
    size[name] = mc_check(int((D > crit).sum()), reps, 0.05)
    size[name]["q95_D"] = float(np.quantile(D, 0.95))
lam = 3.0
Xp = np.sort(R.poisson(lam, (reps, n)), axis=1)
# для дискретной F sup|F_n − F| считаем по точкам скачков, включая пределы слева
grid = np.arange(0, 30)
Fg = stats.poisson(lam).cdf(grid)
Fn = np.stack([np.searchsorted(row, grid, side="right") / n for row in Xp])
Fn_left = np.stack([np.searchsorted(row, grid, side="left") / n for row in Xp])
Fg_left = stats.poisson(lam).cdf(grid - 1)
Dp = np.maximum(np.max(np.abs(Fn - Fg), axis=1), np.max(np.abs(Fn_left - Fg_left), axis=1))
out["distribution_free"] = {
    "n": n, "reps": reps, "crit_95": crit,
    "max_diff_same_U": identity, "max_diff_same_U_all": max(identity.values()),
    "size": size,
    "poisson": {"lambda": lam, "reject_rate": float((Dp > crit).mean()),
                "reject_ci": [mc_check(int((Dp > crit).sum()), reps, 0.05)["ci_lo"],
                              mc_check(int((Dp > crit).sum()), reps, 0.05)["ci_hi"]],
                "q95_D": float(np.quantile(Dp, 0.95))},
}
np.savez_compressed(f"{DATA}/ks_null.npz", **{k.replace("(", "_").replace(")", "").replace(",", "_"): v
                                               for k, v in D_by.items()}, crit=crit)

# ---------- 2г) ошибка: параметры оценены по той же выборке -----------------------------
# X ~ N(μ, σ²), μ и σ оцениваются по выборке, затем KS против N(μ̂, σ̂²) с обычными
# критическими значениями kstwo(n): тест становится сильно консервативным
# (правильная поправка — критерий Лиллиефорса, гл. 16).
Xn = R.normal(10, 3, (reps, n))
mu_hat = Xn.mean(axis=1, keepdims=True)
sd_hat = Xn.std(axis=1, ddof=1, keepdims=True)
D_fit = ks_D(np.sort(stats.norm.cdf((Xn - mu_hat) / sd_hat), axis=1))
out["distribution_free"]["estimated_params"] = {
    "reject_rate": float((D_fit > crit).mean()),
    "reject_ci": [mc_check(int((D_fit > crit).sum()), reps, 0.05)["ci_lo"],
                  mc_check(int((D_fit > crit).sum()), reps, 0.05)["ci_hi"]],
    "q95_D": float(np.quantile(D_fit, 0.95))}

# ---------- 3) Гливенко–Кантелли ------------------------------------------------------------
gc = {}
for m in (10, 100, 1000, 10**4, 10**5):
    Ds = [float(ks_D(np.sort(stats.norm.cdf(R.standard_normal(m))))) for _ in range(20)]
    gc[str(m)] = {"mean_D": float(np.mean(Ds)), "mean_sqrt_n_D": float(np.mean(Ds) * math.sqrt(m))}
out["glivenko_cantelli"] = {"reps": 20, "by_n": gc,
                            "kolmogorov_mean": float(stats.kstwobign.mean())}

# ---------- 4) полоса DKW ---------------------------------------------------------------
dkw = {}
for m in (20, 100, 1000):
    eps = math.sqrt(math.log(2 / 0.05) / (2 * m))
    Us = np.sort(R.random((reps, m)), axis=1)
    D = ks_D(Us)
    k = int((D <= eps).sum())
    c = mc_check(k, reps, 0.95)
    dkw[str(m)] = {"eps": eps, "coverage": k / reps, "ci_lo": c["ci_lo"], "ci_hi": c["ci_hi"],
                   "ge_0.95": bool(c["ci_hi"] >= 0.95), "exact_coverage": float(stats.kstwo(m).cdf(eps)),
                   "check_vs_exact": mc_check(k, reps, float(stats.kstwo(m).cdf(eps)))}
out["dkw"] = dkw
print(out)
save("ecdf", out)
