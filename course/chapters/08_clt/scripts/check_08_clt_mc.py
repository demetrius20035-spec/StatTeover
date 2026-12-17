"""check_08_clt_mc.py — ЦПТ «вживую»: стандартизованные средние пяти ненормальных распределений.

Для Exp(1), U(0,1), Bern(0.1), LogN(0,1), Pareto(α=3) и n ∈ {1, 2, 5, 10, 30, 100, 300, 1000}:
  * R = 10⁵ средних (Bern — через биномиальные, Exp — через Gamma(n), остальные — честные суммы);
  * выборочные асимметрия и эксцесс стандартизованных средних против γ1/√n и γ2/n (Утв. 8.4),
    стандартная ошибка — по 100 блокам (z-сверки для Exp, U, Bern);
  * расстояние Колмогорова D̂ = sup|F̂ − Φ| (для Exp и Bern сравнивается с точным D_n);
  * Шапиро–Уилк: доля отвержений на 500 группах по 200 средних и p-value по 5000 средним;
  * данные для рис. 8.1 (гистограммы) и 8.2 (QQ) → data/clt_hist.npz, data/clt_qq.npz.
"""
import math

import numpy as np
from scipy import special, stats

from common import DATA, rng, save

R = rng(3)
REPS = 10**5
NS = (1, 2, 5, 10, 30, 100, 300, 1000)
E = math.e
DISTS = {
    "Exp(1)": {"mu": 1.0, "sd": 1.0, "g1": 2.0, "g2": 6.0},
    "U(0,1)": {"mu": 0.5, "sd": math.sqrt(1 / 12), "g1": 0.0, "g2": -1.2},
    "Bern(0.1)": {"mu": 0.1, "sd": math.sqrt(0.09), "g1": 0.8 / 0.3, "g2": (1 - 6 * 0.09) / 0.09},
    "LogN(0,1)": {"mu": math.exp(0.5), "sd": math.sqrt((E - 1) * E), "g1": (E + 2) * math.sqrt(E - 1),
                  "g2": E**4 + 2 * E**3 + 3 * E**2 - 6},
    "Pareto(3)": {"mu": 1.5, "sd": math.sqrt(0.75), "g1": float("inf"), "g2": float("inf")},
}


def means(name, n):
    if name == "Exp(1)":
        return R.gamma(n, 1.0, REPS) / n
    if name == "Bern(0.1)":
        return R.binomial(n, 0.1, REPS) / n
    out = np.empty(REPS)
    block = max(1, min(REPS, 2 * 10**7 // n))
    for i in range(0, REPS, block):
        m = min(block, REPS - i)
        if name == "U(0,1)":
            x = R.random((m, n))
        elif name == "LogN(0,1)":
            x = np.exp(R.standard_normal((m, n)))
        else:   # Pareto(α=3, x_m=1): X = U^(−1/3)
            x = (1.0 - R.random((m, n))) ** (-1 / 3)
        out[i:i + m] = x.mean(axis=1)
    return out


def skew_kurt(z):
    zc = z - z.mean()
    m2 = (zc**2).mean()
    return float((zc**3).mean() / m2**1.5), float((zc**4).mean() / m2**2 - 3)


def kolm_mc(z):
    zs = np.sort(z)
    n = len(zs)
    G = special.ndtr(zs)
    i = np.arange(1, n + 1)
    return float(max((i / n - G).max(), (G - (i - 1) / n).max()))


def kolm_exact(name, n):
    """Точное D_n для Exp (Gamma) и Bern (бином) — для сверки MC."""
    if name == "Exp(1)":
        xs = np.linspace(-8, 12, 200001)
        return float(np.abs(stats.gamma.cdf(n + xs * math.sqrt(n), n) - special.ndtr(xs)).max())
    if name == "Bern(0.1)":
        k = np.arange(n + 1)
        x = (k - 0.1 * n) / math.sqrt(0.09 * n)
        F = stats.binom.cdf(k, n, 0.1)
        Fm = F - stats.binom.pmf(k, n, 0.1)
        return float(max(np.abs(F - special.ndtr(x)).max(), np.abs(Fm - special.ndtr(x)).max()))
    return None


rows = []
hist = {}
qq = {}
BINS = np.linspace(-4, 6, 101)
for name, d in DISTS.items():
    for n in NS:
        xbar = means(name, n)
        z = (xbar - d["mu"]) / (d["sd"] / math.sqrt(n))
        sk, ku = skew_kurt(z)
        # SE по 100 блокам
        bl = z.reshape(100, -1)
        bsk = np.array([skew_kurt(b) for b in bl])
        sk_se = float(bsk[:, 0].std(ddof=1) / math.sqrt(100))
        ku_se = float(bsk[:, 1].std(ddof=1) / math.sqrt(100))
        row = {"dist": name, "n": n, "mean_std": float(z.mean()), "var_std": float(z.var()),
               "skew": sk, "skew_se": sk_se, "skew_theory": d["g1"] / math.sqrt(n),
               "exkurt": ku, "exkurt_se": ku_se, "exkurt_theory": d["g2"] / n,
               "kolm_mc": kolm_mc(z), "kolm_exact": kolm_exact(name, n)}
        if name in ("Exp(1)", "U(0,1)", "Bern(0.1)"):
            row["skew_z"] = (sk - row["skew_theory"]) / sk_se
            row["exkurt_z"] = (ku - row["exkurt_theory"]) / ku_se
        # Шапиро–Уилк: 500 групп по 200 средних; p-value на 5000 средних
        g = z.reshape(500, 200)
        rej = sum(stats.shapiro(gr).pvalue < 0.05 for gr in g)
        row["sw_reject"] = rej / 500
        row["sw_reject_k"] = int(rej)
        row["sw_p_5000"] = float(stats.shapiro(z[:5000]).pvalue)
        # доли в хвостах за ±1.645 (при нормальности по 0.05): асимметрия хвостов
        row["P_right_1645"] = float((z > 1.6448536269514722).mean())
        row["P_left_1645"] = float((z < -1.6448536269514722).mean())
        rows.append(row)
        if n in (1, 5, 30):
            hist[f"{name}|{n}"] = np.histogram(z, bins=BINS)[0]
        if name in ("LogN(0,1)", "Exp(1)", "Pareto(3)") and n in (1, 5, 30, 300):
            qq[f"{name}|{n}"] = z[:3000].copy()
        print(name, n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "dist"})

np.savez_compressed(f"{DATA}/clt_hist.npz", bins=BINS, keys=np.array(list(hist.keys())),
                    **{f"h{i}": v for i, v in enumerate(hist.values())})
np.savez_compressed(f"{DATA}/clt_qq.npz", keys=np.array(list(qq.keys())),
                    **{f"q{i}": v for i, v in enumerate(qq.values())})

out = {"reps": REPS, "moments": {k: {kk: vv for kk, vv in v.items()} for k, v in DISTS.items()}}
# сверка MC-расстояния Колмогорова с точным: |D̂ − D| не больше «шумового пола» 1.36/√R
checked, viol = {}, {}
for r in rows:
    if r["kolm_exact"] is not None:
        checked["kolm_mc_vs_exact"] = checked.get("kolm_mc_vs_exact", 0) + 1
        if abs(r["kolm_mc"] - r["kolm_exact"]) > 1.36 / math.sqrt(REPS):
            viol["kolm_mc_vs_exact"] = viol.get("kolm_mc_vs_exact", 0) + 1
out["kolm_noise_floor"] = 1.36 / math.sqrt(REPS)
out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
# индекс по ключу для шаблона
out["by"] = {f"{r['dist']}@{r['n']}": r for r in rows}
print(checked, viol)
save("clt_mc", out)
