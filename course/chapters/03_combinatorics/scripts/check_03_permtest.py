"""check_03_permtest.py — точный перестановочный тест как задача о сочетаниях.

Две группы по n1 = n2 = 8 наблюдений (синтетика: A ~ N(0,1), B ~ N(0.8,1);
данные сохраняются в data/permtest_data.csv). Статистика — разность средних.
При H0 «метки групп не важны» все C(16,8) = 12 870 разбиений равновероятны.
1) Точный p-value полным перебором разбиений; сверка со
   scipy.stats.permutation_test (n_resamples=inf -> точный перебор).
2) Монте-Карло-p-value по 10^4 случайным перестановкам; проверка, что его
   CI накрывает точный p-value.
3) Welch t-test на тех же данных — для сравнения (другая модель).
4) Размер теста при H0: 4000 наборов данных из N(0,1); доля p ≤ 0.05
   сверяется с точной величиной floor(0.05·6435)/6435 (p-value кратны 2/12870,
   т. к. разбиения разбиваются на пары с противоположной статистикой);
   распределение p-value под H0 — дискретно-равномерное (сверка по KS
   неприменима к дискретному, поэтому сверяем долю p ≤ α при трёх α).
"""
import itertools as it
import math

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(6)
n1 = n2 = 8
n = n1 + n2
NS = math.comb(n, n1)

a = R.normal(0.0, 1.0, n1)
b = R.normal(0.8, 1.0, n2)
x = np.concatenate([a, b])
np.savetxt(f"{DATA}/permtest_data.csv", np.column_stack([np.r_[np.zeros(n1), np.ones(n2)], x]),
           delimiter=",", header="group,value", comments="", fmt=["%d", "%.10f"])

# матрица всех разбиений: строка = индикатор «попал в группу B»
splits = np.zeros((NS, n), dtype=np.float64)
for i, idx in enumerate(it.combinations(range(n), n2)):
    splits[i, list(idx)] = 1.0
assert splits.shape[0] == NS


def diffs(xs):
    """Разность средних (B − A) для всех разбиений; xs — (n,) или (n, m)."""
    sb = splits @ xs
    tot = xs.sum(axis=0)
    return sb / n2 - (tot - sb) / n1


obs = b.mean() - a.mean()
D = diffs(x)
eps = 1e-12
p_exact = float(np.mean(np.abs(D) >= abs(obs) - eps))
k_exact = int(np.sum(np.abs(D) >= abs(obs) - eps))

res = stats.permutation_test((b, a), lambda u, v, axis: np.mean(u, axis=axis) - np.mean(v, axis=axis),
                             permutation_type="independent", alternative="two-sided",
                             n_resamples=np.inf, vectorized=True)
# Монте-Карло-версия
B = 10**4
kmc = 0
for _ in range(B):
    perm = R.permutation(x)
    kmc += abs(perm[n1:].mean() - perm[:n1].mean()) >= abs(obs) - eps
welch = stats.ttest_ind(b, a, equal_var=False)
out = {
    "n1": n1, "n2": n2, "n_splits": NS, "obs_diff": float(obs),
    "mean_a": float(a.mean()), "mean_b": float(b.mean()),
    "k_exact": k_exact, "p_exact": p_exact, "p_scipy": float(res.pvalue),
    "abs_diff_scipy": abs(float(res.pvalue) - p_exact),
    "mc": {"B": B, **mc_check(int(kmc), B, p_exact)},
    "welch_p": float(welch.pvalue), "welch_t": float(welch.statistic),
    "null_symmetric": bool(np.allclose(np.sort(D), np.sort(-D))),
}
np.savez(f"{DATA}/permtest_null.npz", D=D, obs=obs)

# ---------- размер теста при H0 -------------------------------------------------
NREP = 4000
X0 = R.normal(0, 1, size=(n, NREP))
D0 = diffs(X0)                                  # (NS, NREP)
obs0 = D0[0] * 0 + (X0[n1:].mean(axis=0) - X0[:n1].mean(axis=0))
p0 = (np.abs(D0) >= np.abs(obs0)[None, :] - eps).mean(axis=0)
size = {}
for alpha in (0.01, 0.05, 0.10):
    exact_level = math.floor(alpha * NS / 2) * 2 / NS        # p кратны 2/NS
    size[str(alpha)] = {"alpha": alpha, "exact_level": exact_level,
                        "check": mc_check(int((p0 <= alpha + 1e-12).sum()), NREP, exact_level)}
out["size"] = {"NREP": NREP, "rows": size, "p_min_possible": 2 / NS,
               "p_multiple_of_2_over_NS": bool(np.allclose(np.round(p0 * NS / 2), p0 * NS / 2))}
np.savez(f"{DATA}/permtest_p0.npz", p0=p0)
print(out)
save("permtest", out)
