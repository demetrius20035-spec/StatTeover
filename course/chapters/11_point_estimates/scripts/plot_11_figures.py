"""plot_11_figures.py — все рисунки главы 11 (dpi = 300) по проверенным данным из results/ и data/.

  fig01_uniform     — U(0, θ): две несмещённые оценки θ, выборочные распределения и дисперсия против n;
  fig02_bessel      — s² и σ̂² для N(μ, σ²), n = 5; MSE оценки Σ(X − X̄)²/c как функция c;
  fig03_consistency — P(|θ̂_n − θ| > ε) против n: состоятельные и несостоятельные оценки;
  fig04_cramer_rao  — эффективность (граница Крамера–Рао / дисперсия) против n; нерегулярный случай U(0, θ);
  fig05_robust      — n·Var среднего, медианы и усечённого среднего; среднее Коши; асимптотика медианы;
  fig06_tanks       — задача о немецких танках: две несмещённые оценки N;
  fig07_ar1         — AR(1): траектории, рост Var X̄ и эффективный объём, покрытие наивного интервала;
  fig08_james_stein — риск оценки Джеймса–Стейна против |θ|²; эмпирический Байес.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, load, savefig, setup_mpl

plt = setup_mpl()
C = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

th = load("theory")
sm = load("sampling")
rb = load("robust")
cs = load("consistency")
ex = load("examples")
smp = np.load(f"{DATA}/sampling.npz")

# ---------- fig01 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
mom, adj = smp["unif_mom_n10"], smp["unif_adj_n10"]
bins = np.linspace(0.3, 1.6, 80)
ax[0].hist(mom, bins=bins, density=True, alpha=0.55, color=C[0], label=r"$2\bar X$")
ax[0].hist(adj, bins=bins, density=True, alpha=0.55, color=C[1], label=r"$\frac{n+1}{n}\max X_i$")
ax[0].axvline(1, color="k", ls="--", lw=1, label="θ = 1")
row = sm["families"]["uniform"]["rows"][1]
ax[0].set_title(f"U(0, 1), n = 10: sd {math.sqrt(row['mom']['var_mc']):.3f} против {math.sqrt(row['adj']['var_mc']):.3f}")
ax[0].set_xlabel("оценка θ")
ax[0].legend(fontsize=8)
ns = np.array([r["n"] for r in th["cramer_rao"]["uniform"]["rows"]])
ax[1].loglog(ns, [r["var_mom"]["float"] for r in th["cramer_rao"]["uniform"]["rows"]], "o-", color=C[0],
             label=r"Var $2\bar X=\theta^2/(3n)$")
ax[1].loglog(ns, [r["var_adj"]["float"] for r in th["cramer_rao"]["uniform"]["rows"]], "s-", color=C[1],
             label=r"Var $\frac{n+1}{n}\max=\theta^2/(n(n+2))$")
ax[1].loglog(ns, [r["formal_crlb"]["float"] for r in th["cramer_rao"]["uniform"]["rows"]], "k--",
             label=r"«граница» $\theta^2/n$ (условия не выполнены)")
mcn = [r["n"] for r in sm["families"]["uniform"]["rows"]]
ax[1].loglog(mcn, [r["mom"]["var_mc"] for r in sm["families"]["uniform"]["rows"]], "x", color="k", ms=8, label="MC")
ax[1].loglog(mcn, [r["adj"]["var_mc"] for r in sm["families"]["uniform"]["rows"]], "x", color="k", ms=8)
ax[1].set_xlabel("n")
ax[1].set_ylabel("дисперсия (θ = 1)")
ax[1].set_title("Скорость 1/n против 1/n²")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig01_uniform")

# ---------- fig02 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
s2, sh = smp["normal_s2_n5"], smp["normal_sh_n5"]
bins = np.linspace(0, 16, 90)
ax[0].hist(s2, bins=bins, density=True, alpha=0.55, color=C[0], label=f"$s^2$: среднее {s2.mean():.3f}")
ax[0].hist(sh, bins=bins, density=True, alpha=0.55, color=C[1], label=rf"$\hat\sigma^2$: среднее {sh.mean():.3f}")
ax[0].axvline(4, color="k", ls="--", lw=1, label="σ² = 4")
ax[0].set_xlabel("оценка σ²")
ax[0].set_title("N(10, 2²), n = 5: распределения $s^2$ и $\\hat\\sigma^2$")
ax[0].legend(fontsize=8)
for n, col in ((5, C[0]), (10, C[1]), (30, C[2])):
    cc = np.linspace(n - 1.6, n + 6, 200)
    mse = 2 * (n - 1) / cc**2 + ((n - 1) / cc - 1) ** 2
    ax[1].plot(cc - n, mse * n, color=col, label=f"n = {n}")
    for c, mk in ((n - 1, "o"), (n, "s"), (n + 1, "^")):
        ax[1].plot(c - n, (2 * (n - 1) / c**2 + ((n - 1) / c - 1) ** 2) * n, mk, color=col, ms=7)
ax[1].set_xlabel("c − n (делитель c в Σ(X − X̄)²/c)")
ax[1].set_ylabel("n · MSE / σ⁴")
ax[1].set_ylim(1.5, 3.6)
ax[1].set_title("Минимум MSE при c = n + 1 (○ n−1, □ n, △ n+1)")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig02_bessel")

# ---------- fig03 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4.6))
NS = cs["ns"]
lab = {"xbar": r"$\bar X$, N(0,1), ε = 0.1", "s2": r"$s^2$, N(0,1), ε = 0.1", "median": "медиана, N(0,1), ε = 0.1",
       "unif_max": r"$\frac{n+1}{n}\max$, U(0,1), ε = 0.01", "x1": r"$X_1$ (несмещённая!), ε = 0.1",
       "cauchy_mean": r"$\bar X$ для Коши, ε = 0.1"}
for i, key in enumerate(lab):
    y = np.maximum(cs["exact"][key], 1e-12)
    sty = {"x1": dict(ls=":", marker="D", ms=9, mfc="none"), "cauchy_mean": dict(ls="--", marker="s", ms=5)}.get(key, dict(ls="-", marker="o"))
    ax.loglog(NS, y, color=C[i], label=lab[key], **sty)
    for n in ("101", "1001"):
        v = cs["mc"][n][key]
        if v["p_hat"] > 0:
            ax.plot(int(n), v["p_hat"], "kx", ms=8)
ax.set_ylim(1e-12, 2)
ax.set_xlabel("n")
ax.set_ylabel(r"$P(|\hat\theta_n-\theta|>\varepsilon)$")
ax.set_title("Состоятельность: точные вероятности (линии) и MC (×)")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
savefig(fig, "fig03_consistency")

# ---------- fig04 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
nn = np.arange(5, 201)
lam = th["cramer_rao"]["poisson_exp"]["lam"]
ax[0].semilogx(nn, (nn - 2) / nn, color=C[0], label=r"Exp: $(n-1)/\sum X_i$ для λ")
ax[0].semilogx(nn, (lam / nn) / (np.exp(lam / nn) - 1), color=C[1], label=r"Poisson: $((n-1)/n)^S$ для $e^{-\lambda}$, λ = 2")
ax[0].semilogx(nn, (nn - 1) / nn, color=C[2], label=r"N: $s^2$ для σ² (μ неизвестно)")
ax[0].axhline(1, color="k", ls="--", lw=1, label="граница Крамера–Рао")
for r in sm["families"]["exponential"]["rows"]:
    ax[0].plot(r["n"], r["crlb"] / r["unbiased"]["var_mc"], "x", color=C[0], ms=8)
for r in sm["families"]["poisson"]["rows"]:
    ax[0].plot(r["n"], r["crlb"] / r["rb"]["var_mc"], "x", color=C[1], ms=8)
for r in sm["families"]["normal"]["rows"]:
    ax[0].plot(r["n"], (2 * 16 / r["n"]) / r["s2"]["var_mc"], "x", color=C[2], ms=8)
ax[0].set_ylim(0, 1.1)
ax[0].set_xlabel("n")
ax[0].set_ylabel("эффективность = граница / дисперсия")
ax[0].set_title("Несмещённые оценки с минимальной дисперсией (× — MC)")
ax[0].legend(fontsize=8, loc="lower right")
for key, col, lb in (("naive", C[3], r"$\mathbf{1}\{X_1=0\}$"), ("rb", C[1], "Рао–Блэкуэлл"), ("plugin", C[4], r"$e^{-\bar X}$ (MSE)")):
    rows = sm["families"]["poisson"]["rows"]
    yv = [r[key]["var_mc"] + (r[key]["mc_mean"] - sm["families"]["poisson"]["g"]) ** 2 for r in rows]
    ax[1].loglog([r["n"] for r in rows], yv, "o-", color=col, label=lb)
ax[1].loglog([r["n"] for r in sm["families"]["poisson"]["rows"]], [r["crlb"] for r in sm["families"]["poisson"]["rows"]],
             "k--", label="граница Крамера–Рао")
ax[1].set_xticks([5, 10, 20], ["5", "10", "20"])
ax[1].minorticks_off()
ax[1].set_xlabel("n")
ax[1].set_ylabel("MSE (MC)")
ax[1].set_title(r"Оценки $P(X=0)=e^{-\lambda}$, Пуассон, λ = 2")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig04_cramer_rao")

# ---------- fig05 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [1.6, 1, 1]})
names = ["normal", "laplace", "t3", "contam", "cauchy"]
tab = rb["table"]
w = 0.26
for j, (key, lb) in enumerate((("mean", "среднее"), ("median", "медиана"), ("trim", "10%-усечённое"))):
    vals = [min(tab[nm]["asym"][key], 6) if tab[nm]["asym"][key] is not None else 6 for nm in names]
    pos = np.arange(len(names)) + (j - 1) * w
    ax[0].bar(pos, vals, w, color=C[j], label=lb)
    mk = [(p_, tab[nm]["mc_1000"][key]["nvar"]) for p_, nm in zip(pos, names) if tab[nm]["mc_1000"][key]["nvar"] < 6]
    ax[0].plot([a for a, _ in mk], [b for _, b in mk], "k_", ms=12, mew=2)
ax[0].text(4 - w, 5.6, "∞", ha="center", fontsize=14)
ax[0].set_xticks(range(len(names)), [tab[nm]["label"] for nm in names], fontsize=8)
ax[0].set_ylim(0, 6.3)
ax[0].set_ylabel("n · Var (асимптотически; черта — MC, n = 1000)")
ax[0].set_title("Какая оценка центра лучше — зависит от хвостов")
ax[0].legend(fontsize=8, loc="upper left")
cm = np.load(f"{DATA}/cauchy_means.npy")
xx = np.linspace(-10, 10, 400)
inr = np.abs(cm) <= 10
bw = 20 / 80
ax[1].hist(cm[inr], bins=np.linspace(-10, 10, 81), weights=np.full(inr.sum(), 1 / (len(cm) * bw)), color=C[0],
           alpha=0.6, label=rf"$\bar X_{{1000}}$ (10⁴ выборок; вне окна {100 * (1 - inr.mean()):.1f}%)")
ax[1].plot(xx, stats.cauchy.pdf(xx), "k--", label="Коши(0, 1) = закон $X_1$")
ax[1].set_title("Среднее Коши не сходится")
ax[1].legend(fontsize=8)
mz = np.load(f"{DATA}/median_z.npy")
zz = np.linspace(-4, 4, 300)
ax[2].hist(mz, bins=60, density=True, color=C[2], alpha=0.6, label=r"$\sqrt{n}\,\mathrm{med}/\sqrt{\pi/2}$")
ax[2].plot(zz, stats.norm.pdf(zz), "k--", label="N(0, 1)")
ax[2].set_title(f"Медиана N(0,1), n = {rb['median_normality']['n']}: KS p = {rb['median_normality']['ks_pvalue']:.2f}")
ax[2].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig05_robust")

# ---------- fig06 --------------------------------------------------------------------------------------
tk = np.load(f"{DATA}/tanks.npz")
sim = ex["tanks"]["sim"]
fig, ax = plt.subplots(figsize=(9, 4.2))
bins = np.linspace(100, 500, 81)
ax.hist(tk["mom"], bins=bins, density=True, alpha=0.55, color=C[0],
        label=rf"$2\bar X-1$: sd {math.sqrt(sim['mom']['var_mc']):.1f}")
ax.hist(tk["T"], bins=bins, density=True, alpha=0.55, color=C[1],
        label=rf"$m(1+1/k)-1$: sd {math.sqrt(sim['T']['var_mc']):.1f}")
ax.axvline(sim["N"], color="k", ls="--", label=f"N = {sim['N']}")
ax.set_xlabel("оценка числа танков")
mstr = f"{sim['M']:,}".replace(",", " ")
ax.set_title(f"Немецкие танки: k = {sim['k']} номеров из N = {sim['N']}, {mstr} повторов")
ax.legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig06_tanks")

# ---------- fig07 --------------------------------------------------------------------------------------
ar = ex["ar1"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
for phi, col in ((0, C[0]), (95, C[1])):
    p_ = np.load(f"{DATA}/ar1_path_{phi}.npy")
    ax[0].plot(p_, color=col, lw=1, label=f"φ = {phi / 100:g}")
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set_xlabel("t")
ax[0].set_title("Траектории AR(1) с одинаковым средним 0")
ax[0].legend(fontsize=8)
ph = np.linspace(0, 0.97, 200)
n = 1000
ratio = [(1 + 2 * np.sum((1 - np.arange(1, n) / n) * p**np.arange(1, n))) for p in ph]
ax[1].semilogy(ph, ratio, color=C[0], label=r"точно, n = 1000")
ax[1].semilogy(ph, (1 + ph) / (1 - ph), "k--", lw=1, label=r"$(1+\varphi)/(1-\varphi)$")
ax[1].semilogy([r["phi"] for r in ar if r["n"] == 1000],
               [r["xbar"]["var_mc"] / r["naive_var"] for r in ar if r["n"] == 1000], "x", color="k", ms=8, label="MC")
ax[1].set_xlabel("φ")
ax[1].set_ylabel(r"Var $\bar X$ / ($\gamma_0/n$)")
ax[1].set_title("Во сколько раз дисперсия больше «iid»")
ax[1].legend(fontsize=8)
phis = sorted({r["phi"] for r in ar})
w = 0.35
for j, n in enumerate((100, 1000)):
    ax[2].bar(np.arange(len(phis)) + (j - 0.5) * w, [r["cover_naive"] for r in ar if r["n"] == n], w,
              color=C[j], label=f"наивный, n = {n}")
ax[2].axhline(0.95, color="k", ls="--", lw=1, label="номинал 0.95")
ax[2].set_xticks(range(len(phis)), [f"φ = {p:g}" for p in phis])
ax[2].set_ylim(0, 1.05)
ax[2].set_ylabel("покрытие")
ax[2].set_title(r"Интервал $\bar X\pm1.96\,s/\sqrt{n}$")
ax[2].legend(fontsize=8, loc="lower left")
fig.tight_layout()
savefig(fig, "fig07_ar1")

# ---------- fig08 --------------------------------------------------------------------------------------
js = ex["james_stein"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
g2 = np.array(js["grid_theta2"])
ax[0].plot(g2, js["risk_exact"], "o-", color=C[1], label="Джеймс–Стейн (точно)")
ax[0].axhline(js["risk_mle"], color=C[0], lw=2, label=f"X (ОМП): риск d = {js['d']}")
ax[0].plot([m["theta2"] for m in js["mc"]], [m["js"]["mc_mean"] for m in js["mc"]], "kx", ms=9, label="MC")
ax[0].plot([m["theta2"] for m in js["mc"]], [m["js_plus_mc"] for m in js["mc"]], "^", color=C[2], ms=8,
           label="положительная часть (MC)")
ax[0].set_xlabel(r"$|\theta|^2$")
ax[0].set_ylabel(r"риск $\mathbb{E}|\delta(X)-\theta|^2$")
ax[0].set_title(f"d = {js['d']}: сжатие выигрывает при любом θ")
ax[0].legend(fontsize=8, loc="lower right")
eb = js["empirical_bayes"]["rows"]
pos = np.arange(len(eb))
w = 0.27
ax[1].bar(pos - w, [r["risk_mle"] for r in eb], w, color=C[0], label="X (ОМП)")
ax[1].bar(pos, [r["risk_eb"] for r in eb], w, color=C[1], label="эмпирический Байес (JS к среднему)")
ax[1].bar(pos + w, [r["bayes_risk"] for r in eb], w, color=C[2], label=r"байесовский предел $\tau^2/(1+\tau^2)$")
ax[1].set_xticks(pos, [f"τ = {r['tau']:g}" for r in eb])
ax[1].set_ylabel("риск на одну группу")
ax[1].set_title(f"{js['empirical_bayes']['d']} групп: θᵢ ~ N(0, τ²), Xᵢ = θᵢ + N(0, 1)")
ax[1].legend(fontsize=8, loc="upper left")
ax[1].set_ylim(0, 1.3)
fig.tight_layout()
savefig(fig, "fig08_james_stein")
print("figures done")
