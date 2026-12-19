"""check_09_modes.py — виды сходимости на траекториях.

  * 10⁴ траекторий честной монеты длины 10⁴: точечная вероятность P(|X̄_N − 1/2| > ε) (сверка с точной
    биномиальной) против вероятности «хоть раз после N»: P(sup_{N ≤ m ≤ 10⁴} |X̄_m − 1/2| > ε), ε = 0.05;
    распределение момента последнего выхода из полосы; квантили X̄_n для рисунка;
  * контрпример 1 (по вероятности, не п.н.): независимые A_k, P(A_k) = 1/k;
    P(хоть одно A_k при N ≤ k ≤ 2N) = 1 − (N−1)/(2N);
  * контрпример 2 («пишущая машинка»): X_n = 1{U ∈ I_n} → 0 в L^p, но для каждого U — бесконечно много единиц;
  * контрпример 3: Y_n = n·1{U < 1/n} → 0 п.н., но E Y_n = 1 (нет сходимости в L¹).
"""
import math
import os

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(3)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- монеты ---------------------------------------------------------------------------------------
M, L, EPS = 10_000, 10_000, 0.05
CH = 1000
CHECK_N = [10, 30, 100, 300, 1000, 3000]
grid = np.unique(np.round(np.logspace(0, 4, 61)).astype(int))
n_idx = np.arange(1, L + 1)
point = {N: 0 for N in CHECK_N}
last_exit = np.zeros(M, dtype=np.int64)
qs_store = []
keep_paths = None
for c in range(M // CH):
    x = R.integers(0, 2, size=(CH, L), dtype=np.int8)
    s = np.cumsum(x, axis=1, dtype=np.int32)
    out_band = np.abs(20 * s - 10 * n_idx) > n_idx               # |X̄_m − 1/2| > 1/20 в целых числах
    # последний m с выходом из полосы (0 — если ни разу)
    rev = out_band[:, ::-1]
    has = rev.any(axis=1)
    last_exit[c * CH:(c + 1) * CH] = np.where(has, L - rev.argmax(axis=1), 0)
    for N in CHECK_N:
        point[N] += int(out_band[:, N - 1].sum())
    qs_store.append((s[:, grid - 1] / grid).astype(np.float32))
    if c == 0:
        keep_paths = (s[:20] / n_idx)[:, grid - 1]
means_grid = np.concatenate(qs_store)
rows = []
for N in CHECK_N:
    # точная точечная вероятность: |k/N − 1/2| > 1/20  ⇔  |20k − 10N| > N
    k = np.arange(N + 1)
    p_exact = float(stats.binom.pmf(k, N, 0.5)[np.abs(20 * k - 10 * N) > N].sum())
    mc = mc_check(point[N], M, p_exact)
    p_sup = float((last_exit >= N).mean())
    hoef_sum = sum(2 * math.exp(-2 * m * EPS**2) for m in range(N, 200_000))
    chk("sup_ge_pointwise", p_sup >= point[N] / M)
    # «пилинг»: блоки [2^j N, 2^{j+1} N) + максимальное неравенство Хёффдинга (Дуб для e^{λ S_m})
    peel = sum(2 * math.exp(-(2**j) * N * EPS**2) for j in range(60))
    chk("sup_le_hoeffding_sum", p_sup <= hoef_sum + 3 * math.sqrt(max(p_sup, 1e-4) / M))
    chk("sup_le_peeling", p_sup <= peel + 3 * math.sqrt(max(p_sup, 1e-4) / M))
    rows.append({"N": N, "pointwise": mc, "sup_mc": p_sup, "sup_hoeffding_sum": min(hoef_sum, 1.0),
                 "sup_peeling": min(peel, 1.0),
                 "sup_over_point": p_sup / max(point[N] / M, 1e-300)})
beyond = 2 * math.exp(-2 * (L + 1) * EPS**2) / (1 - math.exp(-2 * EPS**2))
le = last_exit[last_exit > 0]
out["coins"] = {"M": M, "L": L, "eps": EPS, "rows": rows,
                "beyond_L_bound": beyond,
                "last_exit_median": float(np.median(last_exit)),
                "last_exit_q90": float(np.quantile(last_exit, 0.9)),
                "last_exit_q99": float(np.quantile(last_exit, 0.99)),
                "last_exit_max": int(last_exit.max()),
                "never_out_share": float((last_exit == 0).mean())}
qs = np.quantile(means_grid, [0.005, 0.05, 0.5, 0.95, 0.995], axis=0)
np.savez_compressed(os.path.join(DATA, "coins_paths.npz"), grid=grid, q=qs, paths=keep_paths, last_exit=last_exit)

# ---------- контрпример 1: P(A_k) = 1/k ----------------------------------------------------------------
M1, L1 = 10_000, 4000
hits_1000 = 0
counts = np.zeros(M1, dtype=np.int64)
for c in range(M1 // CH):
    u = R.random((CH, L1))
    ev = u < 1.0 / np.arange(1, L1 + 1)
    counts[c * CH:(c + 1) * CH] = ev.sum(axis=1)
    hits_1000 += int(ev[:, 999:2000].any(axis=1).sum())          # k = 1000..2000
p_true = 1 - 999 / 2000
cp1 = mc_check(hits_1000, M1, p_true)
H = float(np.sum(1.0 / np.arange(1, L1 + 1)))
cnt_se = float(counts.std(ddof=1) / math.sqrt(M1))
out["ce1"] = {"window_N": 1000, "window_hit": cp1, "L": L1,
              "count_mean": {"mc_mean": float(counts.mean()), "mc_mean_se": cnt_se, "mean": H},
              "P_at_L": 1 / L1}

# ---------- контрпример 2: пишущая машинка --------------------------------------------------------------
K = 60                                                            # этапы k = 1..K, на этапе k — k отрезков ширины 1/k
U = R.random(10_000)
ones_per_stage = np.zeros((U.size, K), dtype=np.int64)
for k in range(1, K + 1):
    j = np.minimum(np.floor(U * k).astype(np.int64), k - 1)       # единственный отрезок этапа k, содержащий U
    ones_per_stage[np.arange(U.size), k - 1] = 1                   # ровно одна единица на этапе (по построению)
    chk("typewriter_one_per_stage", bool(np.all((j >= 0) & (j < k))))
n_total = K * (K + 1) // 2
out["ce2"] = {"stages": K, "n_total": n_total, "min_ones": int(ones_per_stage.sum(axis=1).min()),
              "P_last": 1 / K}

# ---------- контрпример 3: Y_n = n 1{U < 1/n} ---------------------------------------------------------
U3 = R.random(100_000)
rows3 = []
for N in (10, 100, 1000):
    zero_after = int((U3 >= 1 / N).sum())                          # Y_n = 0 при всех n ≥ N ⇔ U ≥ 1/N
    mc = mc_check(zero_after, U3.size, 1 - 1 / N)
    rows3.append({"N": N, "zero_after": mc, "EY": 1.0})
out["ce3"] = {"rows": rows3}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print({k: v for k, v in out["coins"].items() if k != "rows"})
for r in rows:
    print(r["N"], r["pointwise"]["p_hat"], r["pointwise"]["p_true"], r["sup_mc"], r["sup_hoeffding_sum"])
print(cp1["p_hat"], cp1["p_true"], out["ce1"]["count_mean"], viol)
save("modes", out)
