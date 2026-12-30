"""plot_15_figures.py — рисунки главы 15 по результатам check_15_*.py (results/*.json, data/*).

Новых случайных чисел нет: все кривые и точки взяты из results/*.json и data/*.
"""
import math

import numpy as np
from scipy import integrate, stats

from common import DATA, load, savefig, setup_mpl

plt = setup_mpl()
th = load("theory")
ex = load("examples")
ALPHA = 0.05
C = {"b": "#1f77b4", "o": "#ff7f0e", "g": "#2ca02c", "r": "#d62728", "p": "#9467bd", "k": "#333333",
     "br": "#8c564b", "gr": "#7f7f7f"}
DCOL = {"normal": C["k"], "uniform": C["b"], "t5": C["g"], "exp": C["o"], "lognormal": C["r"], "laplace": C["p"]}
DNAME = {"normal": "нормальный", "uniform": "равномерный", "t5": "t₅", "exp": "экспоненциальный",
         "lognormal": "логнормальный", "laplace": "Лаплас"}


def band(ax, M, x0, x1, p=ALPHA):
    s = 2 * math.sqrt(p * (1 - p) / M)
    ax.axhspan(p - s, p + s, color=C["gr"], alpha=0.15, lw=0)
    ax.axhline(p, color="k", lw=1, ls="--")


# ---------------------------------------------------------------- рис. 15.1 робастность t
rob = th["robust"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
band(ax[0], th["M"], 4, 600)
for d in rob["dists"]:
    rows = [r for r in rob["rows"] if r["dist"] == d]
    ax[0].plot([r["n"] for r in rows], [r["size"] for r in rows], "o-", color=DCOL[d], label=DNAME[d])
ax[0].set(xscale="log", xlabel="объём выборки n", ylabel="фактический размер (двусторонний)",
          title="одновыборочный t, номинал 0.05")
ax[0].set_xticks(rob["ns"], [str(n) for n in rob["ns"]])
ax[0].minorticks_off()
ax[0].legend()
for d, mk in [("exp", "o"), ("lognormal", "s")]:
    rows = [r for r in rob["rows"] if r["dist"] == d]
    ns = [r["n"] for r in rows]
    ax[1].plot(ns, [r["left"] for r in rows], mk + "-", color=C["r"] if d == "exp" else C["br"],
               label=f"{DNAME[d]}: левый хвост")
    ax[1].plot(ns, [r["right"] for r in rows], mk + "-", color=C["b"] if d == "exp" else C["p"],
               label=f"{DNAME[d]}: правый хвост")
    nn = np.geomspace(20, 500, 50)
    term = rob["skew"][d] * (2 * stats.norm.ppf(0.975) ** 2 + 1) * stats.norm.pdf(stats.norm.ppf(0.975)) / (6 * np.sqrt(nn))
    ax[1].plot(nn, 0.025 + term, ":", color=C["r"] if d == "exp" else C["br"])
    ax[1].plot(nn, np.maximum(0.025 - term, 0), ":", color=C["b"] if d == "exp" else C["p"])
ax[1].axhline(0.025, color="k", lw=1, ls="--")
ax[1].set(xscale="log", xlabel="объём выборки n", ylabel="вероятность отвергнуть в хвосте",
          title="хвосты по отдельности; пунктир — Эджворт (1-й порядок)", ylim=(0, 0.2))
ax[1].set_xticks(rob["ns"], [str(n) for n in rob["ns"]])
ax[1].minorticks_off()
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig01_t_robust.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 15.2 Беренс–Фишер
bf = th["behrens_fisher"]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for a, key in zip(ax, ["n10_10", "n10_40", "n40_10"]):
    cv = bf["curves"][key]
    n1, n2 = key[1:].split("_")
    a.plot(cv["ratio"], cv["pooled"], color=C["r"], lw=2, label="объединённая дисперсия (точно)")
    a.plot(cv["ratio"], cv["limit"], ":", color=C["r"], lw=1.5, label="предел Утв. 15.3")
    a.plot(cv["ratio"], cv["welch"], color=C["b"], lw=2, label="Уэлч (точно)")
    for m in bf["mc"]:
        if (m["n1"], m["n2"]) == (int(n1), int(n2)):
            a.plot(m["ratio"], m["pooled_mc"]["p_hat"], "x", color=C["r"], ms=9, mew=2)
            a.plot(m["ratio"], m["welch_mc"]["p_hat"], "x", color=C["b"], ms=9, mew=2)
    a.axhline(0.05, color="k", lw=1, ls="--")
    a.set(xscale="log", yscale="log", xlabel="σ₁/σ₂", title=f"n₁ = {n1}, n₂ = {n2}", ylim=(2e-4, 0.5))
    a.set_xticks([0.25, 0.5, 1, 2, 4], ["1/4", "1/2", "1", "2", "4"])
    a.minorticks_off()
ax[0].set_ylabel("фактический размер")
ax[0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
savefig(fig, "fig02_behrens_fisher.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 15.3 парный критерий
sl = np.loadtxt(f"{DATA}/sleep.csv", delimiter=",", skiprows=1)
s = ex["sleep"]
pr = th["paired"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for i in range(len(sl)):
    ax[0].plot([0, 1], sl[i], "-o", color=C["b"] if sl[i, 1] > sl[i, 0] else C["gr"], alpha=0.8)
ax[0].set_xticks([0, 1], ["препарат 1", "препарат 2"])
ax[0].set(ylabel="прибавка сна, ч", xlim=(-0.4, 1.4),
          title=f"Стьюдент (1908): парный p = {s['p_paired']:.4f}, Уэлч p = {s['p_welch']:.3f}")
rho = [r["rho"] for r in pr["rows"]]
ax[1].plot(rho, [r["paired_power_exact"] for r in pr["rows"]], "-", color=C["b"], lw=2, label="парный t: мощность (точно)")
ax[1].plot(rho, [r["paired_power_mc"] for r in pr["rows"]], "x", color=C["b"], ms=8, mew=2, label="парный t: Монте-Карло")
ax[1].plot(rho, [r["unpaired_power_mc"] for r in pr["rows"]], "s-", color=C["r"], label="Уэлч на тех же данных: мощность")
ax[1].plot(rho, [r["unpaired_size"] for r in pr["rows"]], "o--", color=C["r"], alpha=0.7, label="Уэлч: размер при H0")
ax[1].axhline(0.05, color="k", lw=1, ls="--")
ax[1].set(xlabel="корреляция пар ρ", ylabel="вероятность отвергнуть H0",
          title=f"n = {pr['n']} пар, сдвиг {pr['delta']}σ")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig03_paired.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 15.4 точный размер χ² согласия
exg = th["gof"]["exact"]["curve"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, key, title, pmin in [(ax[0], "k3_unif", "k = 3, p = (1/3, 1/3, 1/3)", 1 / 3),
                            (ax[1], "k3_skew", "k = 3, p = (0.8, 0.1, 0.1)", 0.1)]:
    cv = exg[key]
    a.plot(cv["n"], cv["x2"], "-", color=C["b"], lw=1.5, label="Пирсон X²")
    a.plot(cv["n"], cv["g"], "-", color=C["o"], lw=1.2, alpha=0.8, label="G (отношение правдоподобия)")
    a.axhline(0.05, color="k", lw=1, ls="--")
    a.axvline(5 / pmin, color=C["g"], lw=1, ls=":", label="мин. ожидаемая частота = 5")
    a.set(xlabel="объём выборки n", title=title)
    a.legend(fontsize=8)
ax[0].set_ylabel("точный размер (перебор исходов)")
fig.tight_layout()
savefig(fig, "fig04_gof_exact.png")
plt.close(fig)


# ---------------------------------------------------------------- рис. 15.5 оценённые параметры
def imhof_cdf(x, lam):
    lam = np.asarray(lam, float)

    def f(u):
        thh = 0.5 * np.sum(np.arctan(lam * u)) - 0.5 * x * u
        return np.sin(thh) / (u * np.prod((1 + lam ** 2 * u ** 2) ** 0.25))

    return 1 - (0.5 + integrate.quad(f, 0, np.inf, limit=2000)[0] / math.pi)


en = th["estimated"]["normal"]
q = np.array(th["estimated"]["normal_hist"]["x2"])
lev = np.linspace(0.001, 0.999, len(q))
xx = np.linspace(0.05, 22, 70)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(q, lev, color=C["k"], lw=2.5, alpha=0.5, label=f"Монте-Карло, n = {en['n']}")
ax[0].plot(xx, stats.chi2.cdf(xx, en["k"] - 3), "--", color=C["r"], label=f"χ²_{en['k'] - 3} (вычесть d = 2)")
ax[0].plot(xx, stats.chi2.cdf(xx, en["k"] - 1), "--", color=C["b"], label=f"χ²_{en['k'] - 1} (ничего не вычитать)")
ax[0].plot(xx, [imhof_cdf(v, en["eig"]) for v in xx], ":", color=C["g"], lw=2, label="предел Чернова–Лемана (Имхоф)")
ax[0].set(xlabel="X²", ylabel="функция распределения",
          title=f"нормальный закон, k = {en['k']} ячеек, (μ, σ) по ОМП из сырых данных")
ax[0].legend(fontsize=8)
po = th["estimated"]["poisson"]
labels = ["нормальный\ndf = k−3", "нормальный\ndf = k−1", "Пуассон\nгрупп. ОМП\ndf = k−2",
          "Пуассон\nсырая ОМП\ndf = k−2", "Пуассон\nсырая ОМП\ndf = k−1"]
vals = [en["size_km3"], en["size_km1"], po["grouped_km2"], po["raw_km2"], po["raw_km1"]]
lims = [en["lim_size_km3"], en["lim_size_km1"], 0.05, po["raw_limit_km2"], None]
xb = np.arange(len(vals))
ax[1].bar(xb, vals, color=[C["r"], C["b"], C["g"], C["o"], C["p"]], alpha=0.8)
for i, l in enumerate(lims):
    if l is not None:
        ax[1].plot([i - 0.4, i + 0.4], [l, l], color="k", lw=2)
ax[1].axhline(0.05, color="k", lw=1, ls="--")
ax[1].set_xticks(xb, labels, fontsize=8)
ax[1].set(ylabel="фактический размер", title="столбцы — Монте-Карло; черта — асимптотический предел")
fig.tight_layout()
savefig(fig, "fig05_estimated.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 15.6 таблицы 2×2
t2 = th["contingency"]["two2"]["curves"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for a, key in zip(ax, ["n20", "n50"]):
    cv = t2[key]
    a.plot(cv["p"], cv["pearson"], color=C["b"], lw=1.8, label="Пирсон X² (без поправки)")
    a.plot(cv["p"], cv["yates"], color=C["o"], lw=1.8, label="Йейтс")
    a.plot(cv["p"], cv["fisher"], "--", color=C["g"], lw=1.8, label="точный Фишера")
    a.axhline(0.05, color="k", lw=1, ls="--")
    a.set(xlabel="общая доля p при H0", title=f"две выборки по n = {key[1:]}")
ax[0].set_ylabel("точный размер")
ax[0].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig06_two_by_two.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 15.7 дисперсия
va = th["variance"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for d in va["kurt"]:
    rows = [r for r in va["rows"] if r["dist"] == d]
    ax[0].plot([r["n"] for r in rows], [r["size"] for r in rows], "o-", color=DCOL[d],
               label=f"{DNAME[d]} (γ₂ = {va['kurt'][d]:g})")
    ax[0].axhline(rows[0]["limit"], color=DCOL[d], ls=":", lw=1)
ax[0].axhline(0.05, color="k", lw=1, ls="--")
ax[0].set(xscale="log", yscale="log", xlabel="объём выборки n", ylabel="фактический размер",
          title="χ²-критерий H0: σ² = 1; пунктир — предел", ylim=(1e-3, 0.6))
ax[0].set_xticks([10, 30, 100, 1000], ["10", "30", "100", "1000"])
ax[0].minorticks_off()
ax[0].legend(fontsize=8)
fb = va["f_bf"]
xb = np.arange(len(fb))
ax[1].bar(xb - 0.2, [r["f_size"] for r in fb], 0.4, color=C["r"], label="F-критерий")
ax[1].bar(xb + 0.2, [r["bf_size"] for r in fb], 0.4, color=C["b"], label="Браун–Форсайт (Левен по медиане)")
ax[1].axhline(0.05, color="k", lw=1, ls="--")
ax[1].set_xticks(xb, [DNAME[r["dist"]] for r in fb], fontsize=8)
ax[1].set(ylabel="фактический размер", title="равенство двух дисперсий, n₁ = n₂ = 30")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig07_variance.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 15.8 A/B: выручка
rv = ex["revenue"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for share, col in [(0.5, C["b"]), (0.1, C["r"])]:
    rows = [r for r in rv["rows"] if r["share"] == share]
    lab = "50/50" if share == 0.5 else "90/10"
    ax[0].plot([r["N"] for r in rows], [r["size"] for r in rows], "o-", color=col, label=f"{lab}: размер")
    ax[0].plot([r["N"] for r in rows], [r["left"] for r in rows], "v:", color=col, label=f"{lab}: левый хвост")
band(ax[0], rv["M"], 0, 1)
ax[0].set(xscale="log", xlabel="всего пользователей N", ylabel="доля отвержений в A/A-тесте",
          title="критерий Уэлча, выручка: 5 % платят, траты LN(3, 1.5²)")
ax[0].set_xticks([2000, 10000, 50000], ["2 000", "10 000", "50 000"])
ax[0].minorticks_off()
ax[0].legend(fontsize=8)
t3 = rv["three"]
vals = [t3["raw_reject"], t3["log_reject"], t3["conv_reject"]]
ax[1].bar(range(3), vals, color=[C["b"], C["o"], C["g"]])
for i, v in enumerate(vals):
    ax[1].text(i, v + 0.01, f"{v:.3f}", ha="center")
ax[1].axhline(0.05, color="k", lw=1, ls="--")
ax[1].set_xticks(range(3), ["Уэлч на выручке\n(H0: средние равны)", "Уэлч на log(1+x)",
                            "χ² по конверсии\n(H0: доли равны)"], fontsize=8)
ax[1].set(ylabel="доля отвержений", ylim=(0, 0.75),
          title=f"средние равны, конверсия 5 % против 6 %, n = {t3['n']} в группе")
fig.tight_layout()
savefig(fig, "fig08_ab_revenue.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 15.9 временные ряды и хаос
mk = ex["markov"]
lg = ex["logistic"]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
ll = np.linspace(0, 0.92, 100)
kap = (1 + ll ** 2) / (1 - ll ** 2)
ax[0].plot(ll, 2 * stats.norm.sf(np.sqrt(stats.chi2.ppf(0.95, 1) / kap)), color=C["k"], label="предел Утв. 15.13")
ax[0].plot([r["lam"] for r in mk["rows"]], [r["size"] for r in mk["rows"]], "o", color=C["r"], label="χ² независимости (MC)")
ax[0].plot([r["lam"] for r in mk["rows"]], [r["corrected"] for r in mk["rows"]], "s", color=C["b"], label="X²/κ̂ (поправка)")
ax[0].axhline(0.05, color="k", lw=1, ls="--")
ax[0].set(xlabel="λ = 2·P(остаться) − 1", ylabel="фактический размер",
          title=f"две независимые цепи Маркова, n = {mk['n']}")
ax[0].legend(fontsize=8)
orb = np.load(f"{DATA}/logistic_orbit.npy")[: lg["n"]]
xs = np.linspace(0.002, 0.998, 400)
ax[1].hist(orb, bins=40, density=True, color=C["b"], alpha=0.6, label=f"орбита, {lg['n']} точек")
ax[1].plot(xs, 1 / (math.pi * np.sqrt(xs * (1 - xs))), color=C["k"], label="1/(π√(x(1−x)))")
ax[1].set(xlabel="x", ylabel="плотность", ylim=(0, 5), title="логистическое отображение, r = 4")
ax[1].legend(fontsize=8)
pv = np.load(f"{DATA}/logistic_pvalues.npz")
b = np.linspace(0, 1, 21)
ax[2].hist(pv["cons"], b, density=True, histtype="step", lw=2, color=C["r"], label=f"подряд: P(p ≤ 0.05) = {lg['cons_size']:.3f}")
ax[2].hist(pv["thin"], b, density=True, histtype="step", lw=2, color=C["b"], label=f"каждая {len(lg['eig'])}-я: {lg['thin_mc']['p_hat']:.3f}")
ax[2].axhline(1, color="k", ls="--", lw=1)
ax[2].set(xlabel="p-value χ²-критерия согласия", ylabel="плотность", title=f"{lg['M']} орбит, k = {lg['k']} ячеек")
ax[2].legend(fontsize=8, loc="upper right")
fig.tight_layout()
savefig(fig, "fig09_timeseries_chaos.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 15.10 ML
mc = ex["mcnemar"]
rs = ex["resampling"]
tt = np.load(f"{DATA}/resampling_t.npz")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
names = ["Макнемар χ²", "Макнемар точный", "«непарный» χ²\nдвух долей"]
keys = ["mcnemar_chi2", "mcnemar_exact", "naive_chi2"]
xb = np.arange(3)
ax[0].bar(xb - 0.2, [mc["size"][k] for k in keys], 0.4, color=C["gr"], label="размер (H0: точности равны)")
ax[0].bar(xb + 0.2, [mc["power"][k] for k in keys], 0.4, color=C["b"],
          label=f"мощность ({mc['acc_A1']:.2f} против {mc['acc_B1']:.2f})")
for i, k in enumerate(keys):
    ax[0].text(i + 0.2, mc["power"][k] + 0.01, f"{mc['power'][k]:.3f}", ha="center", fontsize=8)
    ax[0].text(i - 0.2, mc["size"][k] + 0.01, f"{mc['size'][k]:.3f}", ha="center", fontsize=8)
ax[0].axhline(0.05, color="k", lw=1, ls="--")
ax[0].set_xticks(xb, names, fontsize=8)
ax[0].set(ylabel="вероятность отвергнуть (точно)", title=f"два классификатора, одна тестовая выборка n = {mc['n']}")
ax[0].legend(fontsize=8)
b = np.linspace(-6, 6, 61)
ax[1].hist(tt["naive"], b, density=True, histtype="step", lw=2, color=C["r"],
           label=f"наивный t: размер {rs['naive_split_size']:.3f}")
ax[1].hist(tt["nb"], b, density=True, histtype="step", lw=2, color=C["b"],
           label=f"Надо–Бенжио: {rs['nb_size']:.3f}")
xx = np.linspace(-6, 6, 300)
ax[1].plot(xx, stats.t.pdf(xx, rs["J"] - 1), "k--", lw=1, label=f"t_{rs['J'] - 1}")
ax[1].set(xlabel="t-статистика", ylabel="плотность",
          title=f"{rs['J']} случайных разбиений {rs['n'] - rs['n_test']}/{rs['n_test']}, H0 верна")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig10_ml.png")
plt.close(fig)
