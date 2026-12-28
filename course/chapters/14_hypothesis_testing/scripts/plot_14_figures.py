"""plot_14_figures.py — рисунки главы 14 по результатам check_14_*.py (results/*.json, data/*).

Новые случайные числа нужны только для иллюстративных траекторий p-value на рис. 14.6
(поток 98); все контрольные числа на рисунках взяты из results/*.json.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, load, rng, savefig, setup_mpl

plt = setup_mpl()
th = load("theory")
mu = load("multiple")
ex = load("examples")
ALPHA = 0.05
Z975 = stats.norm.ppf(0.975)
C = {"b": "#1f77b4", "o": "#ff7f0e", "g": "#2ca02c", "r": "#d62728", "p": "#9467bd", "k": "#333333",
     "br": "#8c564b", "gr": "#7f7f7f"}

# ---------------------------------------------------------------- рис. 14.1 p-value
pv = np.load(f"{DATA}/pvalues.npz")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
bins = np.linspace(0, 1, 21)
ax[0].hist(pv["z_null"], bins, density=True, alpha=0.6, color=C["b"], label="z-тест, N(0,1)")
ax[0].hist(pv["t_exp_null"], bins, density=True, histtype="step", lw=2, color=C["r"], label="t-тест, Exp(1)−1")
ax[0].axhline(1, color="k", ls="--", lw=1)
ax[0].set(title=f"H0 верна, n = {th['pvalue']['n']}", xlabel="p-value", ylabel="плотность")
ax[0].legend(loc="upper center")
bn = th["pvalue"]["binom"]["p0_05"]
k = np.arange(21)
f = stats.binom.pmf(k, 20, 0.5)
pvals = np.array([f[f <= fx * (1 + 1e-7)].sum() for fx in f]).clip(max=1)
u = np.linspace(0, 1, 2001)
F = [(f[pvals <= uu + 1e-15]).sum() for uu in u]
bp = np.sort(np.load(f"{DATA}/binom_null_pvalues.npy"))
ax[1].plot(u, F, color=C["b"], lw=2, label="точно: P(p ≤ u)")
ax[1].plot(bp[::50], np.arange(1, len(bp) + 1)[::50] / len(bp), ".", ms=3, color=C["o"], label="Монте-Карло")
ax[1].plot([0, 1], [0, 1], "k--", lw=1, label="u")
ax[1].set(title="точный биномиальный тест, n = 20, p0 = 1/2", xlabel="u", ylabel="P(p ≤ u)")
ax[1].legend(loc="upper left")
ins = ax[1].inset_axes([0.55, 0.08, 0.42, 0.38])
ins.plot(u, F, color=C["b"])
ins.plot([0, 0.12], [0, 0.12], "k--", lw=1)
ins.set_xlim(0, 0.12)
ins.set_ylim(0, 0.12)
ins.axvline(0.05, color=C["r"], lw=0.8)
ins.tick_params(labelsize=7)
al = th["pvalue"]["alt"]
ax[2].hist(pv["z_alt"], bins, density=True, alpha=0.6, color=C["g"], label="Монте-Карло")
pp = np.linspace(0.001, 1, 400)
zz = stats.norm.isf(pp / 2)
dens = (stats.norm.pdf(zz - al["theta"]) + stats.norm.pdf(zz + al["theta"])) / (2 * stats.norm.pdf(zz))
ax[2].plot(pp, dens, color=C["k"], lw=1.5, label="точная плотность")
ax[2].axhline(1, color="k", ls="--", lw=1)
ax[2].set(title=f"H1: μ = {al['mu']}, n = 10 (P(p ≤ 0.05) = {al['P_le_05']['p_true']:.3f})", xlabel="p-value",
          ylabel="плотность", ylim=(0, 8))
ax[2].legend()
fig.tight_layout()
savefig(fig, "fig01_pvalues.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 14.2 НП и мощность
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
nm = th["np"]["normal"]
d = nm["delta"]
x = np.linspace(-4, 6, 600)
z95 = stats.norm.ppf(0.95)
ax[0].plot(x, stats.norm.pdf(x), color=C["b"], label="закон Z при H0")
ax[0].plot(x, stats.norm.pdf(x - d), color=C["r"], label=f"закон Z при H1 (δ = {d:.2f})")
ax[0].fill_between(x, stats.norm.pdf(x), where=x > z95, color=C["b"], alpha=0.35, label="α = 0.05")
ax[0].fill_between(x, stats.norm.pdf(x - d), where=x < z95, color=C["r"], alpha=0.2,
                   label=f"β = {1 - nm['power']['z_one']:.3f}")
ax[0].axvline(z95, color="k", lw=1)
ax[0].set(title="ошибки I и II рода (одностор. z-тест)", xlabel="z", ylabel="плотность")
ax[0].legend(fontsize=8, loc="upper left")
pf = th["power_function"]
ax[1].plot(pf["mu"], pf["right"], color=C["r"], label="правосторонний")
ax[1].plot(pf["mu"], pf["left"], color=C["b"], label="левосторонний")
ax[1].plot(pf["mu"], pf["two"], color=C["k"], lw=2, label="двусторонний")
ax[1].plot(pf["mu"], np.maximum(pf["right"], pf["left"]), color=C["gr"], ls=":", lw=2, label="огибающая")
ax[1].axhline(ALPHA, color="k", ls="--", lw=0.8)
ax[1].set(title=f"функции мощности, n = {pf['n']}, σ = 1", xlabel="μ", ylabel="P(отвергнуть H0)")
ax[1].legend(fontsize=8)
nb = th["np"]["binom"]
kk = np.arange(11)
P0 = stats.binom.pmf(kk, 10, nb["p0"])
P1 = stats.binom.pmf(kk, 10, nb["p1"])
masks = ((np.arange(2 ** 11)[:, None] >> kk) & 1).astype(float)
sz, pw = masks @ P0, masks @ P1
ax[2].scatter(sz, pw, s=3, color=C["gr"], alpha=0.5, label="все 2048 нерандом. областей")
ss = np.linspace(0, 1, 400)
# граница НП: рандомизированные тесты отношения правдоподобия
order = np.argsort(-(P1 / P0))
cs0, cs1 = np.concatenate([[0], np.cumsum(P0[order])]), np.concatenate([[0], np.cumsum(P1[order])])
ax[2].plot(cs0, cs1, color=C["r"], lw=1.5, label="тесты НП (рандомизация)")
ax[2].axvline(ALPHA, color="k", ls="--", lw=0.8)
ax[2].plot([ALPHA], [nb["power_np"]], "o", color=C["r"], ms=7)
ax[2].plot([nb["best_nonrand_size"]], [nb["best_nonrand_power"]], "s", color=C["b"], ms=6,
           label=f"лучшая нерандом.: {{0, 8, 10}}")
ax[2].set(title=f"Bin(10, p): H0 p = {nb['p0']} против p = {nb['p1']}", xlabel="размер α", ylabel="мощность",
          xlim=(0, 0.25), ylim=(0, 0.8))
ins = ax[2].inset_axes([0.5, 0.1, 0.45, 0.4])
ins.scatter(sz, pw, s=4, color=C["gr"])
ins.plot(cs0, cs1, color=C["r"])
ins.axvline(ALPHA, color="k", ls="--", lw=0.8)
ins.plot([ALPHA], [nb["power_np"]], "o", color=C["r"], ms=5)
ins.plot([nb["best_nonrand_size"]], [nb["best_nonrand_power"]], "s", color=C["b"], ms=4)
ins.set(xlim=(0, 0.07), ylim=(0, 0.45))
ins.tick_params(labelsize=7)
ax[2].legend(fontsize=8, loc="upper left")
fig.tight_layout()
savefig(fig, "fig02_np.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 14.3 мощность и объём
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
dg = np.linspace(0, 1.2, 121)
cols = [C["b"], C["o"], C["g"], C["r"]]
for (n, c) in zip((10, 20, 50, 100), cols):
    tq = stats.t.ppf(0.975, n - 1)
    ax[0].plot(dg, stats.nct.sf(tq, n - 1, dg * math.sqrt(n)) + stats.nct.sf(tq, n - 1, -dg * math.sqrt(n)),
               color=c, label=f"n = {n}")
for row in th["power"]["table"]:
    for kd, v in row.items():
        if isinstance(v, dict) and "mc" in v:
            ax[0].plot(int(kd[1:]) / 10, v["mc"]["p_hat"], "x", color="k", ms=6)
ax[0].axhline(0.8, color="k", ls=":", lw=0.8)
ax[0].set(title="двусторонний t-тест: мощность (× — MC)", xlabel="размер эффекта d = μ/σ",
          ylabel="мощность 1 − β")
ax[0].legend()
z80, z90 = stats.norm.ppf(0.8), stats.norm.ppf(0.9)
dg2 = np.linspace(0.1, 1.2, 200)
ax[1].plot(dg2, 2 * ((Z975 + z80) / dg2) ** 2, color=C["b"], label="мощность 0.8 (нормальное прибл.)")
ax[1].plot(dg2, 2 * ((Z975 + z90) / dg2) ** 2, color=C["r"], label="мощность 0.9 (нормальное прибл.)")
for s in th["power"]["sample_size"]:
    ax[1].plot(s["d"], s["n_exact"], "o", color=C["b"])
    ax[1].annotate(str(s["n_exact"]), (s["d"], s["n_exact"]), textcoords="offset points", xytext=(5, 5))
ax[1].set(yscale="log", title="две группы: объём на группу (● — точно)", xlabel="d", ylabel="n на группу")
ax[1].legend(fontsize=8)
lc = th["power"]["local"]
cs = th["power"]["consistency"]
ns = [r["n"] for r in lc["rows"]]
ax[2].plot(ns, [r["power"] for r in lc["rows"]], "o-", color=C["b"], label=f"μ = {lc['h']}/√n (локальная)")
ax[2].axhline(lc["limit"], color=C["b"], ls="--", lw=1)
ax[2].plot(ns, [r["power"] for r in cs["rows"]], "s-", color=C["r"], label=f"μ = {cs['d']} (фиксированная)")
ax[2].axhline(ALPHA, color="k", ls=":", lw=0.8)
ax[2].set(xscale="log", title="состоятельность и локальные альтернативы", xlabel="n", ylabel="мощность")
ax[2].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig03_power.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 14.4 размер биномиальных тестов
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
bt = th["binom_tests"]
names = {"wald": ("Вальд", C["r"]), "score": ("score", C["b"]), "lr": ("отношение правдоподобия", C["g"]),
         "exact": ("точный", C["k"]), "midp": ("mid-p", C["o"])}
for k, (lab, c) in names.items():
    ax[0].plot(bt["p0_grid"], bt["n50"]["curve"][k], color=c, lw=2 if k == "exact" else 1.2, label=lab)
ax[0].axhline(ALPHA, color="k", ls="--", lw=0.8)
ax[0].set(ylim=(0, 0.2), title="точный размер двусторонних тестов, n = 50", xlabel="p0",
          ylabel="P(отвергнуть H0 | p = p0)")
ax[0].legend(fontsize=8)
md = th["pvalue"]["midp"]["curve"]
ax[1].plot([r["n"] for r in md], [r["size_mid"] for r in md], color=C["o"], label="mid-p")
ax[1].plot([r["n"] for r in md], [r["size_exact"] for r in md], color=C["k"], label="точный")
ax[1].axhline(ALPHA, color="k", ls="--", lw=0.8)
ax[1].set(title="односторонний тест p = 1/2: размер при α = 0.05", xlabel="n", ylabel="размер")
ax[1].legend()
fig.tight_layout()
savefig(fig, "fig04_binom_size.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 14.5 множественность
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
p = np.sort(np.load(f"{DATA}/ml_pvalues.npy"))[:60]
m = ex["ml"]["m"]
i = np.arange(1, len(p) + 1)
ok = p <= ALPHA * i / m
kmax = int(np.max(np.flatnonzero(ok)) + 1) if ok.any() else 0
ax[0].plot(i, p, "o", ms=3, color=C["b"], label="упорядоченные p-value")
ax[0].plot(i, ALPHA * i / m, color=C["r"], label="BH: q·i/m")
ax[0].axhline(ALPHA / m, color=C["g"], ls="--", label="Бонферрони: q/m")
ax[0].axvline(kmax + 0.5, color="k", ls=":", lw=1)
ax[0].set(yscale="log", ylim=(1e-9, 1), title=f"пример 14.4, m = {m}: первые 60 p-value", xlabel="ранг i",
          ylabel="p-value")
ax[0].legend(fontsize=8)
pr = mu["procedures"]["indep"]
meths = ["naive", "bonferroni", "holm", "hochberg", "bh", "by"]
labs = ["без попр.", "Бонф.", "Холм", "Хохберг", "BH", "BY"]
xx = np.arange(len(meths))
wd = 0.27
ax[1].bar(xx - wd, [pr[k]["fwer"] for k in meths], wd, color=C["r"], label="FWER")
ax[1].bar(xx, [pr[k]["fdr_mc"] for k in meths], wd, color=C["o"], label="FDR")
ax[1].bar(xx + wd, [pr[k]["power"] for k in meths], wd, color=C["b"], label="мощность")
ax[1].axhline(ALPHA, color="k", ls="--", lw=0.8)
ax[1].set_xticks(xx, labs, fontsize=8)
ax[1].set(title=f"m = {mu['procedures']['m']}, m0 = {mu['procedures']['m0']}, независимо", ylabel="доля")
ax[1].legend(fontsize=8)
fk = mu["forking"]
for r, c in zip(fk["rho"], (C["r"], C["o"], C["b"])):
    ax[2].plot(fk["k"], fk["table"][f"rho{int(r * 10)}"], "o-", color=c, label=f"ρ = {r}")
ax[2].axhline(ALPHA, color="k", ls="--", lw=0.8)
ax[2].set(title="лучший из k анализов: P(min p ≤ 0.05)", xlabel="k", ylabel="вероятность ложной находки")
ax[2].legend()
fig.tight_layout()
savefig(fig, "fig05_multiple.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 14.6 подглядывание
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
Rg = rng(98)
nn = np.arange(1, 2001)
for j, c in enumerate((C["b"], C["o"], C["g"], C["p"])):
    S = np.cumsum(Rg.standard_normal(2000))
    pp = 2 * stats.norm.sf(np.abs(S) / np.sqrt(nn))
    ax[0].plot(nn[9:], pp[9:], color=c, lw=0.8)
ax[0].axhline(ALPHA, color=C["r"], lw=1.2)
ax[0].set(xscale="log", yscale="log", ylim=(1e-3, 1), title="траектории p-value при верной H0",
          xlabel="n (просмотр после каждого наблюдения)", ylabel="p-value")
ev = mu["sequential"]["every"]["rows"]
ge = mu["sequential"]["geometric"]["rows"]
ax[1].plot([r["N"] for r in ev], [r["size"] for r in ev], "o-", color=C["r"], label="после каждого наблюдения")
ax[1].plot([r["N"] for r in ge], [r["size"] for r in ge], "s--", color=C["b"], label="сетка ×1.02")
ax[1].axhline(ALPHA, color="k", ls="--", lw=0.8)
ax[1].set(xscale="log", ylim=(0, 1), title="вероятность хоть раз получить p ≤ 0.05", xlabel="горизонт N",
          ylabel="фактический размер")
ax[1].legend(fontsize=8)
kl = mu["sequential"]["K_looks"]["rows"]
Ks = [r["K"] for r in kl]
ax[2].plot(Ks, [r["size"] for r in kl], "o-", color=C["r"], label="наивно, порог 1.96")
ax[2].plot(Ks, [r["mc"]["p_hat"] for r in kl], "x", color="k", label="Монте-Карло")
ax[2].plot(Ks, [r["bonf_size"] for r in kl], "s-", color=C["b"], label="Бонферрони по просмотрам")
for j, (K, v) in enumerate(mu["sequential"]["pocock"].items()):
    ax[2].plot(int(K), ALPHA, "D", color=C["g"], ms=7, label="граница Покока" if j == 0 else None)
    ax[2].annotate(f"c = {v['c']:.3f}", (int(K), ALPHA), textcoords="offset points", xytext=(-18, 9 if j == 0 else -16),
                   fontsize=8, color=C["g"])
ax[2].axhline(ALPHA, color="k", ls="--", lw=0.8)
ax[2].set(title="K равномерных просмотров", xlabel="K", ylabel="размер")
ax[2].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig06_sequential.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 14.7 p-value и P(H0)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
pi = np.linspace(0.01, 0.99, 200)
for pwr, c in ((0.2, C["r"]), (0.5, C["o"]), (0.8, C["b"])):
    ax[0].plot(pi, pi * ALPHA / (pi * ALPHA + (1 - pi) * pwr), color=c, label=f"мощность {pwr}")
for key, v in mu["bayes"]["sim"].items():
    ax[0].plot(v["pi0"], v["h0_given_sig"]["p_hat"], "x", color="k", ms=7)
ax[0].axhline(ALPHA, color="k", ls="--", lw=0.8)
ax[0].set(title="P(H0 верна | p ≤ 0.05) (× — MC)", xlabel="априорная доля верных H0, π0", ylabel="вероятность")
ax[0].legend()
pg = np.logspace(-4, math.log10(0.3), 200)
Bm = -math.e * pg * np.log(pg)
ax[1].plot(pg, 1 / (1 + 1 / Bm), color=C["r"], lw=2, label="нижняя граница P(H0 | p), π0 = 1/2")
ax[1].plot(pg, pg, "k--", lw=1, label="«p = P(H0)» (неверно)")
for s in mu["bayes"]["sellke"]:
    ax[1].plot(s["p"], s["P_H0_min"], "o", color=C["r"])
ax[1].set(xscale="log", yscale="log", title="граница Селке–Байярри–Бергера", xlabel="p-value",
          ylabel="вероятность H0")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig07_bayes.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 14.8 чай и A/B
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
tp = ex["tea"]["power"]
dl = np.linspace(0, 3.5, 100)
from scipy import integrate


def power8(delta):
    f_ = lambda t: 4 * stats.norm.pdf(t) * stats.norm.cdf(t) ** 3 * stats.norm.sf(t - delta) ** 4
    return integrate.quad(f_, -10, 10 + delta)[0]


ax[0].plot(dl, [power8(v) for v in dl], color=C["b"], label="8 чашек, нужно 4 из 4 (α = 1/70)")
ax[0].plot([r["delta"] for r in tp], [r["mc8"]["p_hat"] for r in tp], "x", color="k")
ax[0].plot([r["delta"] for r in tp], [r["power12_mc"] for r in tp], "s-", color=C["r"],
           label="12 чашек, ≥ 5 из 6 (α = 37/924)")
ax[0].plot([r["delta"] for r in tp], [r["power12_all6_mc"] for r in tp], "^--", color=C["o"],
           label="12 чашек, 6 из 6 (α = 1/924)")
ax[0].set(title="леди и чай: мощность критерия Фишера", xlabel="различимость δ (сигнал/шум)", ylabel="мощность")
ax[0].legend(fontsize=8)
bl = ex["ab"]["peek"]["ab"]["by_look"]
ax[1].bar([r["look"] for r in bl], [100 * r["mean_lift"] for r in bl], color=C["o"], alpha=0.8,
          label="средний оценённый прирост при остановке")
ax[1].axhline(100 * ex["ab"]["true_lift"], color=C["r"], lw=2, label="истинный прирост 10%")
ax2 = ax[1].twinx()
ax2.plot([r["look"] for r in bl], [r["share"] for r in bl], "o-", color=C["b"], label="доля остановок")
ax2.set_ylabel("доля экспериментов, остановленных здесь", color=C["b"])
ax2.grid(False)
ax[1].set(title="A/B: остановка при первом p ≤ 0.05", xlabel="номер просмотра (по 3000 на группу)",
          ylabel="оценённый прирост, %")
h1, l1 = ax[1].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
fig.tight_layout()
savefig(fig, "fig08_tea_ab.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 14.9 ряды и хаос
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ar = ex["ar1"]["rows"]
ph = [r["phi"] for r in ar]
ax[0].plot(ph, [r["naive"] for r in ar], "o-", color=C["r"], label="наивный t-тест")
ax[0].plot(ph, [r["limit_naive"] for r in ar], "k:", label="предел наивного (n → ∞)")
ax[0].plot(ph, [r["nw"] for r in ar], "s-", color=C["b"], label="Ньюи–Уэст")
ax[0].plot(ph, [r["bm"] for r in ar], "^-", color=C["g"], label="батч-средние")
ax[0].axhline(ALPHA, color="k", ls="--", lw=0.8)
ax[0].set(title=f"AR(1), n = {ex['ar1']['n']}: размер теста H0: μ = 0", xlabel="φ", ylabel="P(отвергнуть верную H0)")
ax[0].legend(fontsize=8)
xo = np.load(f"{DATA}/logistic_orbit.npy")
ax[1].plot(xo[:-1], xo[1:], ".", ms=3, color=C["b"])
ax[1].set(title="логистическое отображение: (x_t, x_{t+1})", xlabel="x_t", ylabel="x_{t+1}")
r1 = np.corrcoef(xo[:-1], xo[1:])[0, 1]
ax[1].text(0.5, 0.08, f"выборочная r₁ = {r1:.3f}", ha="center", transform=ax[1].transAxes,
           bbox=dict(fc="white", alpha=0.8))
lr = ex["logistic"]["rows"]
nsl = [r["n"] for r in lr]
for k, lab, c in (("linear", "линейный (r₁)", C["r"]), ("sign", "смены знака", C["o"]), ("chi2", "χ² на парах", C["b"])):
    ax[2].plot(nsl, [r[k]["logistic"] for r in lr], "o-", color=c, label=f"{lab}: хаос")
    ax[2].plot(nsl, [r[k]["iid"] for r in lr], "x--", color=c, alpha=0.7, label=f"{lab}: н.о.р.")
ax[2].axhline(ALPHA, color="k", ls="--", lw=0.8)
ax[2].set(xscale="log", title="доля отвержений H0 «н.о.р.»", xlabel="n", ylabel="доля")
ax[2].set_xticks(nsl, [str(v) for v in nsl])
ax[2].minorticks_off()
ax[2].legend(fontsize=7, ncol=2, loc="center right")
fig.tight_layout()
savefig(fig, "fig09_timeseries.png")
plt.close(fig)

# ---------------------------------------------------------------- рис. 14.10 ML
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
mlr = ex["ml"]
meths = ["naive", "bonferroni", "holm", "fdr_bh"]
labs = ["без поправки", "Бонферрони", "Холм", "BH"]
xx = np.arange(4)
ax[0].bar(xx - 0.2, [mlr[k]["mean_S"] for k in meths], 0.4, color=C["b"], label="истинные находки")
ax[0].bar(xx + 0.2, [mlr[k]["mean_V"] for k in meths], 0.4, color=C["r"], label="ложные находки")
for j, k in enumerate(meths):
    ax[0].text(j, max(mlr[k]["mean_V"], mlr[k]["mean_S"]) + 1.2, f"FDR {mlr[k]['fdr_mc']:.2f}", ha="center", fontsize=8)
ax[0].set_xticks(xx, labs)
ax[0].set(title=f"отбор признаков: m = {mlr['m']}, из них {mlr['m1']} настоящих", ylabel="среднее число", ylim=(0, 55))
ax[0].legend()
dd = np.load(f"{DATA}/double_dip.npz")
b2 = np.linspace(0, 1, 21)
ax[1].hist(dd["split"], b2, density=True, alpha=0.6, color=C["b"], label="отбор и проверка на разных половинах")
ax[1].hist(dd["same"], b2, density=True, histtype="step", lw=2, color=C["r"],
           label=f"отбор и проверка на одних данных (max p = {ex['double_dip']['same_max_p']:.3f})")
ax[1].axhline(1, color="k", ls="--", lw=1)
ax[1].set(title="«двойное погружение»: все признаки — шум", xlabel="p-value отобранных признаков",
          ylabel="плотность")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig10_ml.png")
plt.close(fig)
