"""check_09_ml.py — ЗБЧ в машинном обучении: тестовая выборка как оценка риска.

  * интервал Хёффдинга p̂ ± √(ln(2/δ)/(2n)) для accuracy против интервала Вальда: ТОЧНОЕ покрытие
    (сумма по k = 0..n) на сетке истинной accuracy p ∈ [0.50, 0.995]; минимальное покрытие и ширина;
  * «переобучение на тест»: K бесполезных моделей (истинная accuracy 0.5, независимые ошибки), выбираем лучшую
    по тесту из n объектов. Точный закон max: P(max ≤ k) = F(k)^K; 95%-я квантиль избытка max p̂ − 1/2 против
    границы объединения √(ln(K/δ)/(2n)); сверка Монте-Карло для K = 100;
  * равномерная сходимость для конечного класса: гарантия на разрыв train/test для всех K гипотез сразу.
"""
import math

import numpy as np
from scipy import stats

from common import mc_check, rng, save

R = rng(7)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


DELTA = 0.05
z = stats.norm.isf(DELTA / 2)
PS = np.round(np.arange(0.50, 0.9951, 0.005), 3)
cov = []
for n in (50, 100, 300, 1000, 3000, 10_000):
    k = np.arange(n + 1)
    ph = k / n
    hh = math.sqrt(math.log(2 / DELTA) / (2 * n))
    hw = z * np.sqrt(ph * (1 - ph) / n)
    ch, cw = [], []
    for p in PS:
        pmf = stats.binom.pmf(k, n, p)
        ch.append(float(pmf[np.abs(ph - p) <= hh].sum()))
        cw.append(float(pmf[np.abs(ph - p) <= hw].sum()))
    ch, cw = np.array(ch), np.array(cw)
    chk("hoeffding_coverage", bool(ch.min() >= 1 - DELTA))
    i09 = int(np.argmin(np.abs(PS - 0.9)))
    cov.append({"n": n, "hoef_half": hh, "wald_half_at_0.9": float(z * math.sqrt(0.09 / n)),
                "hoef_min_cov": float(ch.min()), "wald_min_cov": float(cw.min()),
                "wald_min_at": float(PS[np.argmin(cw)]), "hoef_cov_at_0.9": float(ch[i09]),
                "wald_cov_at_0.9": float(cw[i09]), "width_ratio_0.9": hh / float(z * math.sqrt(0.09 / n))})
out["test_interval"] = {"delta": DELTA, "p_grid": [float(PS[0]), float(PS[-1]), int(PS.size)], "rows": cov}

# ---------- лучшая из K бесполезных моделей -------------------------------------------------------------
N = 1000
k = np.arange(N + 1)
F = stats.binom.cdf(k, N, 0.5)
mx = []
for K in (1, 10, 100, 1000, 10_000, 100_000):
    Fk = F ** K
    q95 = int(k[np.argmax(Fk >= 0.95)])
    pmf_max = np.diff(np.concatenate([[0.0], Fk]))
    e_max = float((pmf_max * k).sum() / N)
    union = math.sqrt(math.log(K / DELTA) / (2 * N))
    chk("union_bound_ge_exact_q95", union >= q95 / N - 0.5 - 1e-12)
    mx.append({"K": K, "E_max_acc": e_max, "q95_excess": q95 / N - 0.5, "union_excess": union,
               "union_over_exact": union / (q95 / N - 0.5) if q95 / N > 0.5 else float("nan"),
               "P_max_ge_0.55": float(1 - F[int(0.55 * N) - 1] ** K)})
out["max_of_K"] = {"n": N, "delta": DELTA, "rows": mx}
# Монте-Карло для K = 100
K, M = 100, 20_000
best = np.empty(M)
for i in range(0, M, 1000):
    best[i:i + 1000] = R.binomial(N, 0.5, (1000, K)).max(axis=1) / N
thr = 0.53
p_true = float(1 - F[int(thr * N) - 1] ** K)                          # P(max ≥ 530)
out["max_mc"] = {"K": K, "M": M, "thr": thr, "check": mc_check(int((best >= thr).sum()), M, p_true),
                 "mc_mean": float(best.mean()), "mc_mean_se": float(best.std(ddof=1) / math.sqrt(M)),
                 "mean": [r for r in mx if r["K"] == K][0]["E_max_acc"]}

# ---------- конечный класс: объём для равномерной гарантии ------------------------------------------------
fc = []
for K in (1, 100, 10**4, 10**6):
    for eps in (0.05, 0.01):
        n_need = math.ceil(math.log(2 * K / DELTA) / (2 * eps**2))
        fc.append({"K": K, "eps": eps, "n": n_need})
out["finite_class"] = fc

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for r in cov:
    print(r)
for r in mx:
    print(r)
print(out["max_mc"], fc, viol)
save("ml", out)
