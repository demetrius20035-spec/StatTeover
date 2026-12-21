"""check_10_dependence.py — «корреляция ≠ зависимость»: галерея из 8 пар (X, Y).

Для каждой пары: популяционные Пирсон / Спирмен / Кендалл / η² там, где они известны точно; средние
выборочных Пирсона, Спирмена, Кендалла, η² (по 20 квантильным корзинам) и дистанционной корреляции
(Секей–Риццо) по 200 повторам n = 500; мощность тестов на независимость (Пирсон t, Спирмен, перестановочный
тест dCor с 99 перестановками) по 100 повторам n = 200. Уровень тестов при независимости сверяется с 0.05.
"""
import math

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


def gen(name, n):
    if name == "linear":
        x = R.standard_normal(n)
        return x, 0.8 * x + 0.6 * R.standard_normal(n)
    if name == "quad":
        x = R.standard_normal(n)
        return x, x**2 + 0.5 * R.standard_normal(n)
    if name == "exp":
        x = R.standard_normal(n)
        return x, np.exp(2 * x)
    if name == "circle":
        u = R.random(n) * 2 * np.pi
        return np.cos(u) + 0.05 * R.standard_normal(n), np.sin(u) + 0.05 * R.standard_normal(n)
    if name == "hetero":
        x = R.standard_normal(n)
        return x, x * R.standard_normal(n)
    if name == "logistic":
        x = np.sin(np.pi * R.random(n)) ** 2
        return x, 4 * x * (1 - x)
    if name == "indep":
        return R.standard_normal(n), R.standard_normal(n)
    if name == "outlier":
        x, y = R.standard_normal(n), R.standard_normal(n)
        x[0], y[0] = 15.0, 15.0
        return x, y
    raise KeyError(name)


def centered(x):
    a = np.abs(x[:, None] - x[None, :])
    return a - a.mean(axis=0) - a.mean(axis=1)[:, None] + a.mean()


def dcor_from(A, B):
    v = (A * B).mean()
    return math.sqrt(max(v, 0) / math.sqrt((A * A).mean() * (B * B).mean()))


def eta2_binned(x, y, k=20):
    q = np.quantile(x, np.linspace(0, 1, k + 1))
    idx = np.clip(np.searchsorted(q, x, side="right") - 1, 0, k - 1)
    m = np.array([y[idx == j].mean() for j in range(k)])
    return float(np.sum([(idx == j).sum() * (m[j] - y.mean()) ** 2 for j in range(k)]) / np.sum((y - y.mean()) ** 2))


NAMES = ["linear", "quad", "exp", "circle", "hetero", "logistic", "indep", "outlier"]
POP = {  # точные популяционные значения (где известны); None — не вычисляется
    "linear": {"pearson": 0.8, "spearman": 6 / math.pi * math.asin(0.4), "kendall": 2 / math.pi * math.asin(0.8), "eta2": 0.64},
    "quad": {"pearson": 0.0, "spearman": None, "kendall": None, "eta2": 2 / 2.25},
    "exp": {"pearson": 2 / math.sqrt(math.e**4 - 1), "spearman": 1.0, "kendall": 1.0, "eta2": 1.0},
    "circle": {"pearson": 0.0, "spearman": 0.0, "kendall": 0.0, "eta2": 0.0},
    "hetero": {"pearson": 0.0, "spearman": 0.0, "kendall": 0.0, "eta2": 0.0},
    "logistic": {"pearson": 0.0, "spearman": 0.0, "kendall": 0.0, "eta2": 1.0},
    "indep": {"pearson": 0.0, "spearman": 0.0, "kendall": 0.0, "eta2": 0.0},
    "outlier": {"pearson": None, "spearman": None, "kendall": None, "eta2": None},
}
gal = {}
samples = {}
for name in NAMES:
    M, n = 200, 500
    acc = {k: [] for k in ("pearson", "spearman", "kendall", "eta2", "dcor")}
    for i in range(M):
        x, y = gen(name, n)
        acc["pearson"].append(float(np.corrcoef(x, y)[0, 1]))
        acc["spearman"].append(float(stats.spearmanr(x, y).statistic))
        acc["kendall"].append(float(stats.kendalltau(x, y).statistic))
        acc["eta2"].append(eta2_binned(x, y))
        acc["dcor"].append(dcor_from(centered(x), centered(y)))
    row = {"pop": POP[name]}
    for k, v in acc.items():
        v = np.array(v)
        row[k] = {"avg": float(v.mean()), "sd": float(v.std(ddof=1))}
    gal[name] = row
    x, y = gen(name, 1000)
    samples[name] = np.stack([x, y])
out["gallery"] = gal
out["eta2_null_bias"] = 19 / 499                                    # E η̂² при независимости ≈ (k − 1)/(n − 1), k = 20, n = 500
np.savez_compressed(f"{DATA}/gallery.npz", **samples)

# строгая монотонность: выборочные ранговые корреляции равны 1 точно
x = R.standard_normal(1000)
y = np.exp(2 * x)
sp = float(stats.spearmanr(x, y).statistic)
kt = float(stats.kendalltau(x, y).statistic)
chk("monotone_ranks_exact", sp == 1.0 and kt == 1.0)
out["monotone"] = {"spearman": sp, "kendall": kt, "pearson": float(np.corrcoef(x, y)[0, 1]),
                   "pearson_pop": 2 / math.sqrt(math.e**4 - 1)}

# ---------- мощность тестов на независимость ----------------------------------------------------------
power = {}
Mp, npw, NPERM = 100, 200, 99
for name in NAMES:
    rej = {"pearson": 0, "spearman": 0, "dcor": 0}
    for i in range(Mp):
        x, y = gen(name, npw)
        rej["pearson"] += stats.pearsonr(x, y).pvalue <= 0.05
        rej["spearman"] += stats.spearmanr(x, y).pvalue <= 0.05
        A, B = centered(x), centered(y)
        obs = (A * B).mean()
        cnt = 0
        for _ in range(NPERM):
            p = R.permutation(npw)
            cnt += (A * B[np.ix_(p, p)]).mean() >= obs
        rej["dcor"] += (1 + cnt) / (NPERM + 1) <= 0.05
    power[name] = {k: int(v) / Mp for k, v in rej.items()}
    if name == "indep":
        power[name]["level_pearson"] = mc_check(int(rej["pearson"]), Mp, 0.05)
        power[name]["level_dcor"] = mc_check(int(rej["dcor"]), Mp, 0.05)
out["power"] = {"M": Mp, "n": npw, "nperm": NPERM, "rows": power}

# Асимптотический уровень t-теста Пирсона при ρ = 0, но зависимости: √n r → N(0, κ), κ = E[X̃²Ỹ²]
# (Утв. 10.13(c)); вероятность отказа ≈ 2·(1 − Φ(1.96/√κ)). Моменты — точные дроби.
from fractions import Fraction as Fr
kap = {
    "quad": (Fr(15) - 2 * 3 + 1 + Fr(1, 4)) / Fr(9, 4),     # E[X²(X²−1+ε/2)²] / (Var X · Var Y)
    "hetero": Fr(3),                                       # E[X⁴ε²] / (E X² · E X²ε²)
    "logistic": (Fr(1, 32) - 4 * Fr(3, 128) + 16 * Fr(5, 1024)) / Fr(1, 64),   # t = x − 1/2: E t², t⁴, t⁶ = 1/8, 3/128, 5/1024
    "indep": Fr(1),
}
s2 = 0.05**2
kap_circle = (1 / 8 + s2 * 1 + s2**2) / (0.5 + s2) ** 2      # E[(c+e₁)²(s+e₂)²] / (Var X · Var Y)
asym = {k: {"kappa": v, "reject": float(2 * stats.norm.sf(stats.norm.isf(0.025) / math.sqrt(float(v))))} for k, v in kap.items()}
asym["circle"] = {"kappa": kap_circle, "reject": float(2 * stats.norm.sf(stats.norm.isf(0.025) / math.sqrt(kap_circle)))}
chk("kappa_indep_one", kap["indep"] == 1 and kap["logistic"] == 1)
out["pearson_level"] = asym

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for name in NAMES:
    r = gal[name]
    print(f"{name:9s}", {k: round(r[k]["avg"], 3) for k in ("pearson", "spearman", "kendall", "eta2", "dcor")}, power[name])
print(out["monotone"], viol)
save("dependence", out)
