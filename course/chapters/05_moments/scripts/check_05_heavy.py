"""check_05_heavy.py — что происходит, когда моментов нет.

1) Коши: среднее n независимых величин Коши снова имеет распределение Коши
   (10^4 повторов при n = 100, KS-тест); межквартильный размах среднего не
   убывает с n (для нормальных — убывает как 1/√n).
2) Бегущие средние одной последовательности длины 10^6: N(0,1), Коши,
   Парето(α = 1.5) (среднее 3, дисперсии нет), t(3) — для рисунка.
3) Парето(1.5): выборочная дисперсия растёт с n (дисперсия бесконечна);
   ошибка среднего убывает медленнее 1/√n.
4) Петербургский парадокс: выигрыш 2^K, P(K = k) = 2^{−k}. E = ∞,
   ожидание игры, оборванной после m бросков, равно m (точно, Fraction).
   Медиана среднего выигрыша n игр растёт примерно как log₂ n (Феллер).
"""
import math
from fractions import Fraction

import numpy as np
from scipy import stats

from common import DATA, rng, save

R = rng(2)
out = {}

# ---------- 1) Коши ---------------------------------------------------------------------
reps = 10**4
means100 = stats.cauchy.rvs(size=(reps, 100), random_state=R).mean(axis=1)
out["cauchy_mean_n100"] = {"reps": reps, "ks_p_vs_cauchy": float(stats.kstest(means100, stats.cauchy.cdf).pvalue),
                           "ks_p_vs_normal_se": float(stats.kstest(means100, stats.norm(0, 0.1).cdf).pvalue)}
iqr = {}
for n in (1, 10, 100, 1000):
    mc = stats.cauchy.rvs(size=(2000, n), random_state=R).mean(axis=1)
    mn = R.standard_normal((2000, n)).mean(axis=1)
    iqr[str(n)] = {"cauchy": float(np.subtract(*np.quantile(mc, [0.75, 0.25]))),
                   "normal": float(np.subtract(*np.quantile(mn, [0.75, 0.25]))),
                   "normal_theory": 2 * stats.norm.ppf(0.75) / math.sqrt(n)}
out["iqr_of_mean"] = iqr
out["cauchy_iqr_theory"] = 2.0

# ---------- 2) бегущие средние --------------------------------------------------------
N = 10**6
idx = np.unique(np.logspace(0, 6, 400).astype(int)) - 1
seqs = {"normal": R.standard_normal(N), "cauchy": stats.cauchy.rvs(size=N, random_state=R),
        "pareto15": stats.pareto(1.5).rvs(size=N, random_state=R), "t3": stats.t(3).rvs(size=N, random_state=R)}
run = {k: (np.cumsum(v) / np.arange(1, N + 1))[idx] for k, v in seqs.items()}
np.savez_compressed(f"{DATA}/running_means.npz", n=idx + 1, **run)
out["running_final"] = {k: float(v[-1]) for k, v in run.items()}

# ---------- 3) Парето(1.5) --------------------------------------------------------------
par = seqs["pareto15"]
out["pareto15"] = {"mean_true": 3.0,
                   "sample_var": {str(n): float(par[:n].var(ddof=1)) for n in (10**2, 10**3, 10**4, 10**5, 10**6)},
                   "mean_abs_err": {}}
for n in (10**2, 10**3, 10**4):
    m = stats.pareto(1.5).rvs(size=(500, n), random_state=R).mean(axis=1)
    out["pareto15"]["mean_abs_err"][str(n)] = float(np.median(np.abs(m - 3)))

# ---------- 4) Петербург -----------------------------------------------------------------
trunc = {}
for m in (1, 2, 5, 10, 20, 40):
    # игра обрывается после m бросков: если герб не выпал за m бросков, не платят ничего
    e = sum(Fraction(2**k, 2**k) for k in range(1, m + 1))      # Σ 2^k · 2^{−k} = m
    trunc[str(m)] = e
out["stpete_truncated"] = trunc
spb = {}
for n in (10**2, 10**3, 10**4, 10**5):
    K = R.geometric(0.5, size=(200, n))
    avg = (2.0**K).mean(axis=1)
    spb[str(n)] = {"median_avg": float(np.median(avg)), "log2n": math.log2(n),
                   "q10": float(np.quantile(avg, 0.1)), "q90": float(np.quantile(avg, 0.9))}
out["stpete_sim"] = spb
print(out)
save("heavy", out)
