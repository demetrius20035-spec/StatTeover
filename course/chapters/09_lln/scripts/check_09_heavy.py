"""check_09_heavy.py — ЗБЧ при тяжёлых хвостах (Pareto с x_m = 1: P(X > x) = x^{−α}, x ≥ 1).

  * α = 1.5 (E X = 3, Var = ∞): P(|X̄_n − 3| > 0.5) убывает степенно, а не экспоненциально; сравнение
    с приближением «одного большого скачка» n·P(X > nε) = ε^{−α} n^{1−α};
  * α = 1 (E X = ∞): X̄_n − ln n = O_P(1) (медиана и МКР стабилизируются), т.е. X̄_n / ln n → 1;
    число k ≤ n с X_k > k (Борель–Кантелли II: ожидание H_n → ∞);
  * α = 0.8: X̄_n / n^{1/α − 1} = O_P(1);
  * s² при конечной дисперсии, но бесконечном 4-м моменте (Pareto 3 и 2.5) против Exp(1):
    P(|s²/σ² − 1| > 0.1) → 0 медленно; несмещённость s² для Exp — z-сверка.
"""
import math

import numpy as np

from common import mc_check, rng, save

R = rng(4)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def pareto(alpha, size):
    return R.random(size) ** (-1.0 / alpha)


def means(alpha, n, M, chunk_elems=10**7):
    res = np.empty(M)
    per = max(1, chunk_elems // n)
    for i in range(0, M, per):
        m = min(per, M - i)
        res[i:i + m] = pareto(alpha, (m, n)).mean(axis=1)
    return res


# ---------- α = 1.5 -----------------------------------------------------------------------------------
A, MU, EPS, M = 1.5, 3.0, 0.5, 10_000
rows = []
for n in (10, 100, 1000, 10_000):
    xb = means(A, n, M)
    up = float((xb > MU + EPS).mean())
    lo = float((xb < MU - EPS).mean())
    jump = EPS ** (-A) * n ** (1 - A)
    rows.append({"n": n, "P_two": up + lo, "P_up": up, "P_low": lo, "jump": jump, "ratio_up_jump": up / jump,
                 "se_up": math.sqrt(up * (1 - up) / M), "median": float(np.median(xb))})
out["pareto15"] = {"alpha": A, "mu": MU, "eps": EPS, "M": M, "rows": rows,
                   "slope_up": math.log(rows[-1]["P_up"] / rows[-2]["P_up"]) / math.log(10)}
chk("pareto15_decreasing", all(rows[i + 1]["P_two"] < rows[i]["P_two"] for i in range(3)))
chk("pareto15_jump_ratio", 0.5 < rows[-1]["ratio_up_jump"] < 2.0)
chk("pareto15_lower_faster", rows[-1]["P_low"] < 0.2 * rows[-1]["P_up"])

# ---------- α = 1 -------------------------------------------------------------------------------------
rows1 = []
for n in (10, 100, 1000, 10_000, 100_000):
    xb = means(1.0, n, 2000)
    d = xb - math.log(n)
    q25, q50, q75 = np.quantile(d, [0.25, 0.5, 0.75])
    rows1.append({"n": n, "lnn": math.log(n), "med_ratio": float(np.median(xb) / math.log(n)),
                  "med_diff": float(q50), "iqr_diff": float(q75 - q25)})
out["pareto1"] = {"M": 2000, "rows": rows1}
chk("pareto1_diff_stable", abs(rows1[-1]["med_diff"] - rows1[-2]["med_diff"]) < 0.3)
chk("pareto1_ratio_to_1", abs(rows1[-1]["med_ratio"] - 1) < abs(rows1[0]["med_ratio"] - 1))

# Борель–Кантелли II: число k ≤ n с X_k > k (P = 1/k)
NB, MB = 10_000, 4000
k = np.arange(1, NB + 1)
cnt = np.empty(MB)
for i in range(0, MB, 500):
    cnt[i:i + 500] = (pareto(1.0, (500, NB)) > k).sum(axis=1)
true_mean = float(np.sum(1.0 / k))                                 # E = Σ P(X_k > k) = Σ 1/k = H_n
var_true = float(np.sum((1.0 / k) * (1 - 1.0 / k)))
out["bc_jumps"] = {"n": NB, "M": MB,
                   "count": {"mc_mean": float(cnt.mean()), "mc_mean_se": math.sqrt(var_true / MB), "mean": true_mean}}

# ---------- α = 0.8 -----------------------------------------------------------------------------------
rows08 = []
for n in (10, 100, 1000, 10_000, 100_000):
    xb = means(0.8, n, 2000)
    sc = n ** (1 / 0.8 - 1)
    rows08.append({"n": n, "scale": sc, "med_mean": float(np.median(xb)), "med_scaled": float(np.median(xb) / sc)})
out["pareto08"] = {"alpha": 0.8, "M": 2000, "rows": rows08,
                   "growth_100k_over_10": rows08[-1]["med_mean"] / rows08[0]["med_mean"]}
chk("pareto08_grows", rows08[-1]["med_mean"] > 5 * rows08[0]["med_mean"])
chk("pareto08_scaled_stable", 0.5 < rows08[-1]["med_scaled"] / rows08[-2]["med_scaled"] < 2)

# ---------- s² без 4-го момента -------------------------------------------------------------------------
DISTS = {"exp": (lambda s: R.exponential(1.0, s), 1.0),
         "pareto3": (lambda s: pareto(3.0, s), 3.0 / 4.0),
         "pareto2.5": (lambda s: pareto(2.5, s), 2.5 / (1.5**2 * 0.5))}
s2tab = {}
for name, (gen, sig2) in DISTS.items():
    rows_s = []
    for n in (100, 1000, 10_000):
        Ms = 4000
        per = max(1, 10**7 // n)
        s2 = np.empty(Ms)
        for i in range(0, Ms, per):
            m = min(per, Ms - i)
            s2[i:i + m] = gen((m, n)).var(axis=1, ddof=1)
        r = s2 / sig2
        row = {"n": n, "P_dev10": float((np.abs(r - 1) > 0.1).mean()),
               "q05": float(np.quantile(r, 0.05)), "q50": float(np.median(r)), "q95": float(np.quantile(r, 0.95))}
        if name == "exp":
            row.update({"mean_s2": float(s2.mean()), "mean_s2_se": float(s2.std(ddof=1) / math.sqrt(Ms)), "sigma2": sig2})
        rows_s.append(row)
    s2tab[name] = {"sigma2": sig2, "rows": rows_s}
    chk("s2_consistent", rows_s[-1]["P_dev10"] < rows_s[0]["P_dev10"])
out["s2"] = s2tab
chk("s2_heavier_slower", s2tab["pareto2.5"]["rows"][-1]["P_dev10"] > s2tab["exp"]["rows"][-1]["P_dev10"])

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for kk in ("pareto15", "pareto1", "pareto08", "bc_jumps"):
    print(kk, out[kk])
for kk, v in s2tab.items():
    print(kk, [(r["n"], round(r["P_dev10"], 3), round(r["q05"], 3), round(r["q95"], 3)) for r in v["rows"]])
print(viol)
save("heavy", out)
