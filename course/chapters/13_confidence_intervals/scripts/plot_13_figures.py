"""plot_13_figures.py — рисунки главы 13 (figures/*.png, dpi = 300).

Все кривые и точки берутся из results/*.json; иллюстративные выборки рис. 13.1 и 13.5
генерируются здесь (поток rng(98)).
"""
import math
import os

import numpy as np
from scipy import stats

from common import DATA, load, rng, savefig, setup_mpl

plt = setup_mpl()
R = rng(98)
th = load("theory")
bi = load("binomial")
rb = load("robustness")
ex = load("examples")
Z = th["z_crit"]
C = {"wald": "#d62728", "wilson": "#1f77b4", "ac": "#9467bd", "cp": "#2ca02c", "jeffreys": "#ff7f0e",
     "lr": "#8c564b", "naive": "#d62728", "nw": "#9467bd", "bm": "#1f77b4", "known": "#2ca02c"}
LAB = {"wald": "Вальд", "wilson": "Уилсон", "ac": "Агрести–Коулл", "cp": "Клоппер–Пирсон",
       "jeffreys": "Джеффрис", "lr": "отношение правдоподобия"}

# ------------------------------------------------------------------ fig01
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
mu, sigma, n = 10.0, 2.0, 10
X = R.normal(mu, sigma, (100, n))
xb, s = X.mean(1), X.std(1, ddof=1)
tq = stats.t.ppf(0.975, n - 1)
lo, hi = xb - tq * s / math.sqrt(n), xb + tq * s / math.sqrt(n)
miss = (lo > mu) | (hi < mu)
for i in range(100):
    ax[0].plot([i, i], [lo[i], hi[i]], color="#d62728" if miss[i] else "#7f7f7f", lw=1.6 if miss[i] else 1)
    ax[0].plot(i, xb[i], ".", color="#d62728" if miss[i] else "#444444", ms=3)
ax[0].axhline(mu, color="k", lw=1.2, label=f"истинное μ = {mu:g}")
ax[0].set_xlabel("номер выборки")
ax[0].set_ylabel("95%-й t-интервал")
ax[0].set_title(f"100 выборок по n = {n}: промахов {int(miss.sum())}")
ax[0].legend(loc="upper right")
w = th["welch"]
mids = [(b["a"] + b["b"]) / 2 for b in w["bins"]]
ph = [b["check"]["p_hat"] for b in w["bins"]]
err = [[b["check"]["p_hat"] - b["check"]["ci_lo"] for b in w["bins"]],
       [b["check"]["ci_hi"] - b["check"]["p_hat"] for b in w["bins"]]]
rr = np.linspace(0, 0.999, 400)
ax[1].plot(rr, np.minimum(1, rr / (1 - rr)), "k-", label="точно: min(1, r/(1−r))")
ax[1].errorbar(mids, ph, yerr=err, fmt="o", color="#1f77b4", ms=4, label="Монте-Карло (95% CI)")
ax[1].axhline(0.5, color="#d62728", ls="--", label="безусловное покрытие 0.5")
ax[1].set_xlabel("размах r = max − min")
ax[1].set_ylabel("P(интервал накрыл θ | r)")
ax[1].set_title("Пример Уэлча: условное покрытие")
ax[1].legend(loc="lower right", fontsize=8)
savefig(fig, "fig01_ribbon.png")
plt.close(fig)

# ------------------------------------------------------------------ fig02
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
cv = th["pivots"]["curve"]
ax[0].plot(cv["n"], cv["exact_z_s"], "-", color="#d62728", label="z-интервал с s (точно)")
ax[0].axhline(0.95, color="#2ca02c", lw=1.2, label="t-интервал (точно 0.95)")
for r in th["pivots"]["rows"]:
    ax[0].plot(r["n"], r["cover_z_s"]["p_hat"], "x", color="#d62728", ms=7)
    ax[0].plot(r["n"], r["cover_t"]["p_hat"], "+", color="#2ca02c", ms=8)
ax[0].set_xlabel("n")
ax[0].set_ylabel("покрытие")
ax[0].set_ylim(0.6, 1.0)
ax[0].set_title("Нормальные данные: z против t (× + — Монте-Карло)")
ax[0].legend(loc="lower right")
oc = th["order_stat"]["curve"]
ns = np.array(oc["n"])
ex_cov = np.array([np.nan if v is None else v for v in oc["exact"]], float)
ax[1].step(ns, ex_cov, where="mid", color="k", lw=1, label="точно: P(j ≤ B ≤ n−j)")
mk = {"normal": ("o", "N(0, 1)"), "exponential": ("s", "Exp(1)"), "cauchy": ("^", "Коши")}
for dn, (m, lab) in mk.items():
    ax[1].plot([r["n"] for r in th["order_stat"]["rows"]], [r["mc"][dn]["p_hat"] for r in th["order_stat"]["rows"]],
               m, mfc="none", ms=7, label=f"MC, {lab}")
ax[1].axhline(0.95, color="#2ca02c", ls="--", lw=1)
ax[1].set_xlabel("n")
ax[1].set_ylabel("покрытие")
ax[1].set_title("Интервал [X₍ⱼ₎, X₍ₙ₊₁₋ⱼ₎] для медианы")
ax[1].legend(loc="upper right", fontsize=8)
savefig(fig, "fig02_pivot.png")
plt.close(fig)

# ------------------------------------------------------------------ fig03
fig = plt.figure(figsize=(12, 7.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
cn = bi["curve_n50"]
p = np.array(cn["p"])
groups = [("wald", "lr"), ("wilson", "jeffreys"), ("cp", "ac")]
for i, g in enumerate(groups):
    a = fig.add_subplot(gs[0, i])
    for m in g:
        a.plot(p, cn[m], color=C[m], lw=0.8, label=LAB[m])
    a.axhline(0.95, color="k", lw=0.8, ls="--")
    a.set_ylim(0.75 if i else 0.4, 1.0)
    a.set_xlabel("p")
    if i == 0:
        a.set_ylabel("точное покрытие, n = 50")
    a.legend(loc="lower center", fontsize=8)
a = fig.add_subplot(gs[1, :2])
osc = bi["oscillation_p02"]
for m in ("wald", "wilson", "cp"):
    a.plot(osc["n"], osc[m], color=C[m], lw=1, label=LAB[m])
a.axhline(0.95, color="k", lw=0.8, ls="--")
a.set_xlabel("n")
a.set_ylabel("точное покрытие при p = 0.2")
a.set_title("Покрытие не монотонно по n")
a.legend(loc="lower right", fontsize=8)
a = fig.add_subplot(gs[1, 2])
pc = bi["poisson_curve"]
for m, col, lab in (("wald", "#d62728", "Вальд"), ("score", "#1f77b4", "score"), ("garwood", "#2ca02c", "Гарвуд")):
    a.plot(pc["mu"], pc[m], color=col, lw=0.8, label=lab)
a.axhline(0.95, color="k", lw=0.8, ls="--")
a.set_xscale("log")
a.set_ylim(0.75, 1.0)
a.set_xlabel("μ")
a.set_title("Пуассон, один счёт")
a.legend(loc="lower right", fontsize=8)
fig.tight_layout()
savefig(fig, "fig03_binomial.png")
plt.close(fig)

# ------------------------------------------------------------------ fig04
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
cols = {"normal": "k", "uniform": "#17becf", "laplace": "#9467bd", "exponential": "#d62728",
        "t5": "#ff7f0e", "lognormal": "#8c564b", "t3": "#bcbd22"}
for name, rows in rb["t_interval"].items():
    ax[0].plot([r["n"] for r in rows], [r["cover"] for r in rows], "o-", color=cols[name], ms=4,
               label=rb["dists"][name]["label"])
ax[0].axhline(0.95, color="k", lw=0.8, ls="--")
ax[0].set_xscale("log")
ax[0].set_xlabel("n")
ax[0].set_ylabel("покрытие t-интервала для μ")
ax[0].legend(fontsize=7, ncol=2, loc="lower right")
for name, v in rb["var_interval"].items():
    ax[1].plot([r["n"] for r in v["rows"]], [r["cover"] for r in v["rows"]], "o-", color=cols[name], ms=4,
               label=rb["dists"][name]["label"])
    ax[1].axhline(v["limit"], color=cols[name], ls=":", lw=1)
ax[1].set_xscale("log")
ax[1].set_xlabel("n")
ax[1].set_ylabel("покрытие χ²-интервала для σ²")
ax[1].set_title("пунктир — предел при n → ∞")
ax[1].legend(fontsize=7, loc="center right")
lc = rb["var_limit_curve"]
ax[2].plot(lc["kurt"], lc["cover"], "k-", label="предел 2Φ(z√(2/(2+γ₂)))−1")
for name, v in rb["var_interval"].items():
    ax[2].plot(v["kurt"], v["rows"][-1]["cover"], "o", color=cols[name], ms=6,
               label=f"{rb['dists'][name]['label']}, n = {v['rows'][-1]['n']}")
ax[2].axhline(0.95, color="k", lw=0.8, ls="--")
ax[2].set_xlabel("эксцесс γ₂")
ax[2].set_ylabel("покрытие")
ax[2].legend(fontsize=7, loc="upper right")
fig.tight_layout()
savefig(fig, "fig06_robust.png")
plt.close(fig)

# ------------------------------------------------------------------ fig05
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
n = 20
k_tol = th["tolerance"]["normal"][0]["k"]
x = R.normal(0, 1, n)
xb, s = x.mean(), x.std(ddof=1)
tq = stats.t.ppf(0.975, n - 1)
ax[0].plot(x, np.zeros(n), "|", color="k", ms=18)
items = [("доверительный для μ (95%)", tq * s / math.sqrt(n), "#1f77b4", 3),
         ("предсказания для X₂₁ (95%)", tq * s * math.sqrt(1 + 1 / n), "#ff7f0e", 2),
         ("толерантный: ≥90% закона, уверенность 95%", k_tol * s, "#2ca02c", 1)]
for lab, h, col, yy in items:
    ax[0].plot([xb - h, xb + h], [yy, yy], color=col, lw=4, solid_capstyle="butt", label=lab)
gx = np.linspace(-3.5, 3.5, 300)
ax[0].fill_between(gx, -1.6, -1.6 + 2.2 * stats.norm.pdf(gx) / stats.norm.pdf(0), color="#cccccc", alpha=0.6)
ax[0].text(-3.4, -1.2, "закон данных N(0, 1)", fontsize=8)
ax[0].set_yticks([])
ax[0].set_ylim(-1.8, 4.6)
ax[0].set_xlabel("x")
ax[0].set_title(f"одна выборка, n = {n}")
ax[0].legend(loc="upper left", fontsize=8)
wd = th["prediction"]["widths"]
kc = th["tolerance"]["k_curve"]
ax[1].plot(wd["n"], wd["ci"], "o-", color="#1f77b4", label="доверительный (→ 0)")
ax[1].plot(wd["n"], wd["pi"], "s-", color="#ff7f0e", label="предсказания (→ 2·1.96)")
ax[1].plot(kc["n"], 2 * np.array(kc["k"]), "^-", color="#2ca02c", label="толерантный 90/95 (→ 2·1.645)")
ax[1].axhline(2 * Z, color="#ff7f0e", ls=":")
ax[1].axhline(2 * kc["limit"], color="#2ca02c", ls=":")
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xlabel("n")
ax[1].set_ylabel("ширина в единицах σ (при s = σ)")
ax[1].legend(fontsize=8)
savefig(fig, "fig04_prediction.png")
plt.close(fig)

# ------------------------------------------------------------------ fig06
fig, ax = plt.subplots(figsize=(6.5, 4.2))
sc = th["simultaneous"]["curve"]
ax.plot(sc["k"], sc["naive"], "-", color="#d62728", label="по 95% каждый: 0.95ᵏ")
ax.plot(sc["k"], sc["bonf"], "-", color="#1f77b4", label="Бонферрони: (1−0.05/k)ᵏ")
ax.axhline(0.95, color="k", ls="--", lw=0.8, label="Шидак: ровно 0.95")
rows = th["simultaneous"]["rows"]
ax.plot([r["k"] for r in rows], [r["naive"]["p_hat"] for r in rows], "o", color="#d62728", mfc="none")
ax.plot([r["k"] for r in rows], [r["bonf"]["p_hat"] for r in rows], "o", color="#1f77b4", mfc="none")
ax.plot([r["k"] for r in rows], [r["corr_naive"] for r in rows], "x", color="#d62728", label="MC, ρ = 0.5")
ax.plot([r["k"] for r in rows], [r["corr_bonf"] for r in rows], "x", color="#1f77b4")
ax.set_xlabel("число интервалов k")
ax.set_ylabel("P(все k накрыли свои параметры)")
ax.legend(fontsize=8, loc="lower left")
savefig(fig, "fig05_bonferroni.png")
plt.close(fig)

# ------------------------------------------------------------------ fig07
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
ar = ex["ar1"]
nl = ar["naive_limit_curve"]
ax[0].plot(nl["phi"], nl["cover"], "k-", lw=1, label="наивный, предел n → ∞")
for m, mk_, lab in (("naive", "o", "наивный s/√n"), ("nw", "s", "Ньюи–Уэст"), ("bm", "^", "батч-средние (20)")):
    for nn, fill in ((200, "none"), (1000, None)):
        rows = [r for r in ar["rows"] if r["n"] == nn]
        ax[0].plot([r["phi"] for r in rows], [r[m] for r in rows], mk_, color=C[m],
                   mfc=fill if fill else C[m], ms=7, label=f"{lab}, n = {nn}")
ax[0].axhline(0.95, color="k", ls="--", lw=0.8)
ax[0].set_xlabel("φ")
ax[0].set_ylabel("покрытие 95%-го интервала для μ")
ax[0].set_title("AR(1)")
ax[0].legend(fontsize=6.5, loc="lower left")
xo = np.load(os.path.join(DATA, "logistic_x.npy"))[0]
xf = np.empty(80)
xf[0] = xo[0]
for t in range(1, 80):
    xf[t] = 4 * xf[t - 1] * (1 - xf[t - 1])
ax[1].plot(np.arange(80), xo[:80], "k.-", lw=0.8, ms=3, label="точная орбита (двоичные цифры θ₀)")
ax[1].plot(np.arange(80), xf, "r.--", lw=0.8, ms=3, label="итерации в float64")
ax[1].set_xlabel("t")
ax[1].set_ylabel("xₜ")
ax[1].set_title("Логистическое отображение r = 4")
ax[1].legend(fontsize=7, loc="lower left")
lg = ex["logistic"]
obs = [("x", "x"), ("x2", "x²"), ("lyap", "ln|f′(x)|")]
wbar = 0.25
for i, m in enumerate(("naive", "nw", "bm")):
    ax[2].bar(np.arange(3) + (i - 1) * wbar, [lg[o][f"cover_{m}"] for o, _ in obs], wbar, color=C[m],
              label={"naive": "наивный", "nw": "Ньюи–Уэст", "bm": "батч-средние"}[m])
ax[2].axhline(0.95, color="k", ls="--", lw=0.8)
ax[2].set_xticks(range(3))
ax[2].set_xticklabels([l for _, l in obs])
ax[2].set_ylim(0.8, 1.02)
ax[2].set_ylabel("покрытие")
ax[2].set_title(f"средние по орбите, n = {lg['n']}")
ax[2].legend(fontsize=7, loc="lower left")
fig.tight_layout()
savefig(fig, "fig07_timeseries.png")
plt.close(fig)

# ------------------------------------------------------------------ fig08
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.4, 1, 1]})
ml = ex["ml"]
acc = ml["accA"]
ms = np.arange(20, 1001, 5)
alpha = 0.05


def cover_curve(m, method):
    k = np.arange(m + 1)
    ph = k / m
    if method == "wald":
        h = Z * np.sqrt(ph * (1 - ph) / m)
        lo, hi = ph - h, ph + h
    elif method == "wilson":
        c = ph + Z**2 / (2 * m)
        h = Z * np.sqrt(ph * (1 - ph) / m + Z**2 / (4 * m**2))
        lo, hi = (c - h) / (1 + Z**2 / m), (c + h) / (1 + Z**2 / m)
    else:
        lo = np.where(k > 0, stats.beta.ppf(alpha / 2, np.maximum(k, 1e-300), m - k + 1), 0)
        hi = np.where(k < m, stats.beta.ppf(1 - alpha / 2, k + 1, np.maximum(m - k, 1e-300)), 1)
    return float((stats.binom.pmf(k, m, acc) * ((lo <= acc) & (acc <= hi))).sum())


for m_ in ("wald", "wilson", "cp"):
    ax[0].plot(ms, [cover_curve(int(m), m_) for m in ms], color=C[m_], lw=0.8, label=LAB[m_])
    ax[0].plot([r["m"] for r in ml["rows"]], [r[m_]["p_hat"] for r in ml["rows"]], "o", color=C[m_], mfc="none")
ax[0].axhline(0.95, color="k", ls="--", lw=0.8)
ax[0].set_xscale("log")
ax[0].set_xlabel("размер тестовой выборки m")
ax[0].set_ylabel("покрытие истинной точности")
ax[0].set_title(f"точность модели A = {acc:.3f}: линии — точно, ○ — MC")
ax[0].legend(fontsize=8, loc="lower right")
xs = np.arange(len(ml["rows"]))
ax[1].bar(xs - 0.2, [r["paired_cover"] for r in ml["rows"]], 0.4, color="#1f77b4", label="парный")
ax[1].bar(xs + 0.2, [r["unpaired_cover"] for r in ml["rows"]], 0.4, color="#ff7f0e", label="непарный")
ax[1].axhline(0.95, color="k", ls="--", lw=0.8)
ax[1].set_ylim(0.9, 1.0)
ax[1].set_xticks(xs)
ax[1].set_xticklabels([f"m = {r['m']}" for r in ml["rows"]])
ax[1].set_ylabel("покрытие разности A − B")
ax[1].set_title(f"A − B = {ml['delta']:.3f}")
ax[1].legend(fontsize=8, loc="upper left")
ax[2].bar(xs - 0.2, [r["paired_excludes0"] for r in ml["rows"]], 0.4, color="#1f77b4", label="парный")
ax[2].bar(xs + 0.2, [r["unpaired_excludes0"] for r in ml["rows"]], 0.4, color="#ff7f0e", label="непарный")
ax[2].set_xticks(xs)
ax[2].set_xticklabels([f"m = {r['m']}" for r in ml["rows"]])
ax[2].set_ylim(0, 1.05)
ax[2].set_ylabel("доля интервалов, не содержащих 0")
ax[2].set_title("различие обнаружено")
ax[2].legend(fontsize=8, loc="upper left")
fig.tight_layout()
savefig(fig, "fig08_ml.png")
plt.close(fig)
