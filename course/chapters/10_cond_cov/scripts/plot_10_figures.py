"""plot_10_figures.py — все рисунки главы 10 (dpi = 300) по проверенным данным из results/ и data/.

  fig01_gallery     — восемь пар (X, Y): Пирсон, Спирмен, η², dCor (средние по 200 выборкам);
  fig02_conditional — срезы двумерной нормали и E[Y|X]; нелинейная E[Y|X] против лучшей прямой; кости: E[max | min];
  fig03_normal      — S·X: нормальные маргинали без совместной нормальности; ортант Шеппарда; τ и ρ_S как функции ρ;
  fig04_fisher      — распределение r при ρ = 0.9: √n(r − ρ) против z-преобразования Фишера;
  fig05_causal      — смешивающий фактор: наивный и скорректированный наклоны; отбор по коллайдеру (Берксон);
  fig06_simpson     — камни в почках (Charig 1986): доли успеха по группам; непрерывный парадокс Симпсона;
  fig07_regmean     — регрессия к среднему: лучшие 10% по первому замеру и их второй замер;
  fig08_spurious    — ложная регрессия двух независимых блужданий: траектории, распределение r, доля отказов;
  fig09_power       — мощность тестов независимости: Пирсон, Спирмен, перестановочный dCor.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, load, rng, savefig, setup_mpl

plt = setup_mpl()
C = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
RI = rng(98)                                                     # только для иллюстраций (fig02a, fig03a, fig06)

dep = load("dependence")
nor = load("normal")
cau = load("causal")
ex = load("examples")

NAMES = ["linear", "quad", "exp", "circle", "hetero", "logistic", "indep", "outlier"]
TITLE = {"linear": "линейная, ρ = 0.8", "quad": "Y = X² + шум", "exp": r"Y = e$^{2X}$", "circle": "окружность",
         "hetero": "Y = X·ε", "logistic": "логистическое: Y = 4X(1−X)", "indep": "независимые",
         "outlier": "независимые + 1 выброс"}

# ---------- fig01 --------------------------------------------------------------------------------------
gs = np.load(f"{DATA}/gallery.npz")
fig, axs = plt.subplots(2, 4, figsize=(15, 7.4))
for ax, name in zip(axs.ravel(), NAMES):
    x, y = gs[name]
    if name == "exp":
        ax.set_yscale("log")
    ax.plot(x, y, ".", ms=2, color=C[0], alpha=0.6)
    g = dep["gallery"][name]
    ax.set_title(TITLE[name], fontsize=10)
    f2 = lambda v: f"{v:.2f}".replace("-0.00", "0.00")
    txt = (f"r = {f2(g['pearson']['avg'])}   $r_S$ = {f2(g['spearman']['avg'])}\n"
           f"η² = {f2(g['eta2']['avg'])}   dCor = {f2(g['dcor']['avg'])}")
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
    ax.tick_params(labelsize=7)
    if name == "outlier":
        ax.annotate("(15, 15)", (15, 15), (9, 11), fontsize=8, arrowprops=dict(arrowstyle="->", color=C[1]))
axs[0, 2].text(0.98, 0.02, "ось Y — логарифмическая", transform=axs[0, 2].transAxes, ha="right", fontsize=7)
fig.suptitle("Одно число не описывает зависимость: средние статистик по 200 выборкам n = 500 (точки — одна выборка n = 1000)",
             fontsize=11)
fig.tight_layout()
savefig(fig, "fig01_gallery")

# ---------- fig02 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
rho = 0.7
x = RI.standard_normal(3000)
y = rho * x + math.sqrt(1 - rho**2) * RI.standard_normal(3000)
ax[0].plot(x, y, ".", ms=2, color="0.7")
xs = np.linspace(-3.2, 3.2, 2)
ax[0].plot(xs, rho * xs, color=C[1], lw=2, label=r"$E[Y\mid X=x]=\rho x$")
ax[0].plot(xs, xs, color="k", ls=":", lw=1, label="y = x")
yy = np.linspace(-3.5, 3.5, 300)
sd = math.sqrt(1 - rho**2)
for x0, col in ((-1.5, C[0]), (0.0, C[2]), (1.5, C[3])):
    dens = stats.norm.pdf(yy, rho * x0, sd)
    ax[0].plot(x0 + 0.9 * dens, yy, color=col, lw=1.5)
    ax[0].axvline(x0, color=col, lw=0.6, ls="--")
ax[0].set_xlim(-3.3, 3.3)
ax[0].set_ylim(-3.5, 3.5)
ax[0].set_xlabel("x")
ax[0].set_ylabel("y")
ax[0].set_title(r"Нормаль, $\rho=0.7$: срезы $Y\mid X=x$ ~ N($\rho x$, $1-\rho^2$)")
ax[0].legend(loc="upper left", fontsize=8)
xq, yq = gs["quad"]
ax[1].plot(xq, yq, ".", ms=2, color="0.7")
xx = np.linspace(-3.2, 3.2, 200)
ax[1].plot(xx, xx**2, color=C[1], lw=2, label=r"$E[Y\mid X]=X^2$ (η² = 0.89)")
ax[1].axhline(1.0, color=C[0], lw=2, ls="--", label="лучшая прямая: y = 1 (ρ = 0)")
ax[1].set_ylim(-2, 10)
ax[1].set_xlabel("x")
ax[1].set_ylabel("y")
ax[1].set_title(r"$Y=X^2+0.5\varepsilon$: прямая не видит зависимость")
ax[1].legend(loc="upper center", fontsize=8)
em = ex["dice"]["EM_given_m"]
ms = np.arange(1, 7)
vals = [em[str(k)]["float"] for k in ms]
EM, Em = ex["dice"]["EM"]["float"], ex["dice"]["Em"]["float"]
slope = ex["dice"]["CovMm"]["float"] / ex["dice"]["Varm"]["float"]
ax[2].plot(ms, vals, "o", ms=8, color=C[1], label=r"$E[M\mid m]$ (точно, дроби)")
ax[2].plot(ms, EM + slope * (ms - Em), "-", color=C[0], label="лучшая прямая")
ax[2].set_xlabel("m = min двух костей")
ax[2].set_ylabel("M = max")
ax[2].set_title(r"Кости: условное среднее почти линейно ($\rho^2$ ≈ η²)")
ax[2].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig02_conditional")

# ---------- fig03 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
xs_ = RI.standard_normal(4000)
s_ = RI.choice([-1.0, 1.0], 4000)
ax[0].plot(xs_, s_ * xs_, ".", ms=2, color=C[0], alpha=0.5)
ax[0].set_xlabel("X ~ N(0, 1)")
ax[0].set_ylabel("Y = S·X ~ N(0, 1)")
ax[0].set_title(f"Обе маргинали N(0,1), r = {nor['sign_flip']['r']:.3f}, но |Y| = |X|")
ax[0].set_aspect("equal")
sh = nor["sheppard"]
rr = np.linspace(-1, 1, 200)
ax[1].plot(rr, 0.25 + np.arcsin(rr) / (2 * math.pi), color=C[0], label=r"$\frac{1}{4}+\frac{\arcsin\rho}{2\pi}$")
ax[1].plot([r["rho"] for r in sh], [r["mvn_cdf"] for r in sh], "o", color=C[1], label="численно (scipy, mvn cdf)")
ax[1].set_xlabel("ρ")
ax[1].set_ylabel("P(X > 0, Y > 0)")
ax[1].set_title("Лемма Шеппарда")
ax[1].legend(fontsize=8)
rc = nor["rank_curves"]
ax[2].plot(rc["rho"], rc["rho"], "k:", lw=1, label="ρ")
ax[2].plot(rc["rho"], rc["rho_s"], color=C[2], lw=2, label=r"$\rho_S=\frac{6}{\pi}\arcsin\frac{\rho}{2}$")
ax[2].plot(rc["rho"], rc["tau"], color=C[3], lw=2, label=r"$\tau=\frac{2}{\pi}\arcsin\rho$")
rows = nor["ranks"]["rows"]
ax[2].plot([r["rho"] for r in rows], [r["tau_check"]["mc_mean"] for r in rows], "s", color=C[3], ms=6,
           label="τ̂, MC (n = 50)")
ax[2].plot([r["rho"] for r in rows], [r["rs_check"]["mc_mean"] for r in rows], "o", color=C[2], ms=6,
           label=r"$\hat\rho_S$, MC (n = 50)")
ax[2].set_xlabel("ρ (Пирсон)")
ax[2].set_ylabel("ранговая корреляция")
ax[2].set_title("Нормаль: ранговые корреляции через ρ")
ax[2].legend(fontsize=8, loc="upper left")
fig.tight_layout()
savefig(fig, "fig03_normal")

# ---------- fig04 --------------------------------------------------------------------------------------
fr = np.load(f"{DATA}/fisher_r.npz")
r0 = nor["fisher"]["r"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
zz = np.linspace(-5, 4, 300)
for n, col in ((20, C[1]), (100, C[0]), (1000, C[2])):
    r = fr[f"r_{n}"]
    ax[0].hist(math.sqrt(n) * (r - r0) / (1 - r0**2), bins=60, range=(-6, 4), density=True, histtype="step",
               color=col, lw=1.5, label=f"n = {n}")
    ax[1].hist(math.sqrt(n - 3) * (np.arctanh(r) - np.arctanh(r0)), bins=60, range=(-6, 4), density=True,
               histtype="step", color=col, lw=1.5, label=f"n = {n}")
for a in ax:
    a.plot(zz, stats.norm.pdf(zz), "k--", lw=1, label="N(0, 1)")
    a.legend(fontsize=8)
ax[0].set_title(r"$\sqrt{n}\,(r-\rho)/(1-\rho^2)$ при ρ = 0.9: скошено влево")
ax[1].set_title(r"$\sqrt{n-3}\,(\mathrm{arth}\,r-\mathrm{arth}\,\rho)$: почти N(0, 1) уже при n = 20")
fig.tight_layout()
savefig(fig, "fig04_fisher")

# ---------- fig06 --------------------------------------------------------------------------------------
k = ex["kidney"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
groups = ["small", "large", "total"]
lab = ["мелкие камни", "крупные камни", "всего"]
w = 0.36
pos = np.arange(3)
va = [k["A"][g]["float"] for g in groups]
vb = [k["B"][g]["float"] for g in groups]
ax[0].bar(pos - w / 2, va, w, color=C[0], label="A: открытая операция")
ax[0].bar(pos + w / 2, vb, w, color=C[3], label="B: PCNL")
for p_, a_, b_ in zip(pos, va, vb):
    ax[0].text(p_ - w / 2, a_ + 0.01, f"{a_:.3f}", ha="center", fontsize=8)
    ax[0].text(p_ + w / 2, b_ + 0.01, f"{b_:.3f}", ha="center", fontsize=8)
ax[0].set_xticks(pos, lab)
ax[0].set_ylim(0.5, 1.0)
ax[0].set_ylabel("доля успеха")
ax[0].set_title("A лучше в каждой группе, B — в сумме")
ax[0].legend(fontsize=8, loc="upper right")
sm = np.load(f"{DATA}/simpson.npy")
xs_, ys_, zs_ = sm
for j in range(3):
    mk = zs_ == j
    ax[1].plot(xs_[mk], ys_[mk], ".", ms=2, color=C[j], alpha=0.5)
    xx = np.linspace(xs_[mk].min(), xs_[mk].max(), 2)
    b_ = np.polyfit(xs_[mk], ys_[mk], 1)
    ax[1].plot(xx, np.polyval(b_, xx), color=C[j], lw=2, label=f"Z = {j}: наклон {cau['simpson_cont']['within'][j]:.2f}")
xx = np.linspace(xs_.min(), xs_.max(), 2)
b_ = np.polyfit(xs_, ys_, 1)
ax[1].plot(xx, np.polyval(b_, xx), "k--", lw=2, label=f"все вместе: наклон {cau['simpson_cont']['slope_mc']:.3f}")
ax[1].set_xlabel("x")
ax[1].set_ylabel("y")
ax[1].set_title("Непрерывный Симпсон: −1 в группах, +1/11 в целом")
ax[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
savefig(fig, "fig06_simpson")

# ---------- fig06 --------------------------------------------------------------------------------------
rm = ex["regression_to_mean"]
rho, q = rm["rho"], rm["q"]
n = 20000
x = RI.standard_normal(n)
y = rho * x + math.sqrt(1 - rho**2) * RI.standard_normal(n)
top = x > q
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(x[~top][:4500], y[~top][:4500], ".", ms=2, color="0.75")
ax[0].plot(x[top][:500], y[top][:500], ".", ms=2, color=C[1], label="лучшие 10% по 1-му замеру")
xx = np.linspace(-3.5, 3.5, 2)
ax[0].plot(xx, xx, "k:", lw=1, label="y = x")
ax[0].plot(xx, rho * xx, color=C[0], lw=2, label=r"$E[Y\mid X]=0.7x$")
ax[0].plot([rm["EX_top"]], [rm["EY_top"]], "*", ms=15, color="k", label="центр группы (точно)")
ax[0].set_xlabel("1-й замер (стандартизован)")
ax[0].set_ylabel("2-й замер")
ax[0].set_title("Регрессия к среднему, ρ = 0.7")
ax[0].legend(fontsize=8, loc="upper left")
bins = np.linspace(-2, 4.5, 60)
ax[1].hist(x[top], bins=bins, density=True, alpha=0.5, color=C[1], label="1-й замер (лучшие 10%)")
ax[1].hist(y[top], bins=bins, density=True, alpha=0.5, color=C[0], label="2-й замер тех же")
ax[1].axvline(rm["EX_top"], color=C[1], ls="--")
ax[1].axvline(rm["EY_top"], color=C[0], ls="--")
ax[1].axvline(q, color="k", ls=":", label="порог 90%")
ax[1].set_xlabel("значение")
ax[1].set_title(f"Среднее {rm['EX_top']:.2f} → {rm['EY_top']:.2f}; остались в топе {100 * rm['P_stay_top']:.1f}%")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig07_regmean")

# ---------- fig07 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
cf = cau["confounder"]
for i, sc in enumerate(cf):
    xpos = np.array([i * 3, i * 3 + 1])
    m_ = [sc["naive"]["mc_mean"], sc["adjusted"]["mc_mean"]]
    s_ = [2 * sc["sd_naive"], 2 * sc["sd_adj"]]
    ax[0].errorbar(xpos, m_, yerr=s_, fmt="o", ms=8, capsize=6, color=C[i])
    b0 = sc["beta"]["float"]
    ax[0].hlines(b0, xpos[0] - 0.5, xpos[1] + 0.5, color="k", ls="--", lw=1)
    ax[0].text(xpos[0] - 0.4, b0 + 0.05, f"истинный β = {b0:g}", fontsize=8)
ax[0].set_xticks([0, 1, 3, 4], ["Y на X\n(β = 0)", "Y на X, Z\n(β = 0)", "Y на X\n(β = −1/2)", "Y на X, Z\n(β = −1/2)"])
ax[0].set_ylabel("оценка наклона при X (среднее ± 2 sd)")
ax[0].set_title("Смешивающий фактор Z → X, Z → Y: наивный наклон смещён на 1")
xc, yc, cc = np.load(f"{DATA}/collider.npy")
sel = cc > 1
ax[1].plot(xc[~sel], yc[~sel], ".", ms=2, color="0.75", label="не отобраны")
ax[1].plot(xc[sel], yc[sel], ".", ms=2, color=C[1], label="отобраны: C = X + Y + ε > 1")
xx = np.linspace(-3.5, 3.5, 2)
b_ = np.polyfit(xc[sel], yc[sel], 1)
ax[1].plot(xx, np.polyval(b_, xx), color=C[1], lw=2)
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_xlabel("X")
ax[1].set_ylabel("Y")
ax[1].set_title(f"Коллайдер: r = {cau['collider']['r_all']:.3f} во всей выборке, {cau['collider']['r_selected']:.3f} среди отобранных")
ax[1].legend(fontsize=8, loc="upper right")
fig.tight_layout()
savefig(fig, "fig05_causal")

# ---------- fig08 --------------------------------------------------------------------------------------
sp = np.load(f"{DATA}/spurious.npz")
rows = cau["spurious"]["rows"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
pa, pb = sp["paths"]
ax[0].plot(pa, color=C[0], label="блуждание 1")
ax[0].plot(pb, color=C[3], label="блуждание 2")
ax[0].set_xlabel("t")
ax[0].set_title(f"Два независимых блуждания, r = {np.corrcoef(pa, pb)[0, 1]:.2f}")
ax[0].legend(fontsize=8)
rr = np.linspace(-0.999, 0.999, 400)
for n, col in ((50, C[1]), (5000, C[0])):
    ax[1].hist(sp[f"r_{n}"], bins=40, range=(-1, 1), density=True, histtype="step", lw=1.5, color=col,
               label=f"блуждания, n = {n}")
dens50 = (1 - rr**2) ** ((50 - 4) / 2)
dens50 /= np.trapezoid(dens50, rr)
ax[1].plot(rr, dens50, "k--", lw=1, label="iid шум, n = 50 (точно)")
ax[1].set_xlabel("выборочная корреляция r")
ax[1].set_title("Распределение r не сужается с ростом n")
ax[1].legend(fontsize=8, loc="upper left")
ns = [r["n"] for r in rows]
ax[2].semilogx(ns, [r["reject_rw"] for r in rows], "o-", color=C[1], label="уровни (блуждания)")
ax[2].semilogx(ns, [r["reject_diff"]["p_hat"] for r in rows], "s-", color=C[2], label="приращения")
ax[2].axhline(0.05, color="k", ls="--", lw=1, label="номинал 0.05")
ax[2].set_ylim(0, 1)
ax[2].set_xlabel("n")
ax[2].set_ylabel("доля отказов от H₀: ρ = 0")
ax[2].set_title("t-тест корреляции на уровне 5%")
ax[2].legend(fontsize=8, loc="center right")
fig.tight_layout()
savefig(fig, "fig08_spurious")

# ---------- fig09 --------------------------------------------------------------------------------------
pw = dep["power"]
fig, ax = plt.subplots(figsize=(12, 4))
pos = np.arange(len(NAMES))
w = 0.27
for j, (m_, lab_) in enumerate((("pearson", "Пирсон (t-тест)"), ("spearman", "Спирмен"), ("dcor", "dCor (перестановки)"))):
    ax.bar(pos + (j - 1) * w, [pw["rows"][nm][m_] for nm in NAMES], w, color=C[j], label=lab_)
ax.axhline(0.05, color="k", ls="--", lw=1)
ax.set_xticks(pos, [TITLE[nm] for nm in NAMES], fontsize=8, rotation=12)
ax.set_ylabel("доля отказов от независимости")
ax.set_title(f"Мощность при n = {pw['n']}, {pw['M']} повторов, уровень 0.05 (пунктир); «независимые» — это уровень")
ax.set_ylim(0, 1.2)
ax.legend(fontsize=8, loc="upper center", ncol=3)
fig.tight_layout()
savefig(fig, "fig09_power")
print("figures done")
