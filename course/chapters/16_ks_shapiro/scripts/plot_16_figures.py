"""plot_16_figures.py — рисунки главы 16 по результатам check_16_*.py (results/*.json, data/*).

Новых случайных чисел нет: все кривые и точки взяты из results/*.json и data/*.
"""
import math
import os

import numpy as np
from scipy import stats

from common import DATA, load, savefig, setup_mpl

plt = setup_mpl()
th = load("theory")
pw = load("power")
ex = load("examples")
pr = load("problems")
ALPHA = 0.05
C = {"b": "#1f77b4", "o": "#ff7f0e", "g": "#2ca02c", "r": "#d62728", "p": "#9467bd", "k": "#333333",
     "br": "#8c564b", "gr": "#7f7f7f", "c": "#17becf"}
TCOL = {"SW": C["r"], "AD": C["b"], "CvM": C["c"], "Lilliefors": C["o"], "JB": C["g"], "K2": C["p"], "chi2": C["gr"]}
TNAME = {"SW": "Шапиро–Уилк", "AD": "Андерсон–Дарлинг", "CvM": "Крамер–фон Мизес", "Lilliefors": "Лиллиефорс",
         "JB": "Харке–Бера", "K2": "Д'Агостино K²", "chi2": "χ² Пирсона"}


def band(ax, M, p=ALPHA):
    s = 2 * math.sqrt(p * (1 - p) / M)
    ax.axhspan(p - s, p + s, color=C["gr"], alpha=0.15, lw=0)
    ax.axhline(p, color="k", lw=1, ls="--")


# ---------------------------------------------------------------- рис. 16.1 ЭФР и закон D_n
x = np.sort(np.load(os.path.join(DATA, "ecdf_sample.npy")))
n = len(x)
eps = th["dkw"]["by"]["n20"]["eps"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
g = np.linspace(-3, 3, 400)
ax[0].plot(g, stats.norm.cdf(g), color=C["k"], label="$F_0=\\Phi$")
xs = np.concatenate([[-3], x, [3]])
Fn = np.concatenate([[0], np.arange(1, n + 1) / n, [1]])
ax[0].step(xs, Fn, where="post", color=C["b"], label="$F_n$, n = 20")
ax[0].fill_between(xs, np.clip(Fn - eps, 0, 1), np.clip(Fn + eps, 0, 1), step="post", color=C["b"], alpha=0.12,
                   label=f"полоса ДКВ ±{eps:.3f} (95 %)")
u = stats.norm.cdf(x)
i = np.arange(1, n + 1)
dp, dm = i / n - u, u - (i - 1) / n
if dp.max() >= dm.max():
    k = int(dp.argmax())
    y0, y1 = u[k], (k + 1) / n
else:
    k = int(dm.argmax())
    y0, y1 = k / n, u[k]
ax[0].annotate("", xy=(x[k], y1), xytext=(x[k], y0), arrowprops=dict(arrowstyle="<->", color=C["r"], lw=1.5))
ax[0].text(x[k] + 0.08, (y0 + y1) / 2, f"$D_n$ = {max(dp.max(), dm.max()):.3f}", color=C["r"])
ax[0].set(xlabel="x", ylabel="функция распределения", title="эмпирическая функция распределения")
ax[0].legend(loc="upper left")
s = np.linspace(0.2, 2.2, 400)
for nn, col in [(5, C["o"]), (20, C["g"]), (100, C["p"])]:
    ax[1].plot(s, stats.kstwo.cdf(s / math.sqrt(nn), nn), color=col, label=f"точный закон, n = {nn}")
ax[1].plot(s, stats.kstwobign.cdf(s), color=C["k"], ls="--", label="закон Колмогорова K(s)")
ax[1].axvline(th["exact_ks"]["k95"], color=C["gr"], lw=0.8, ls=":")
ax[1].set(xlabel="s", ylabel="$P(\\sqrt{n}\\,D_n\\leq s)$", title="закон $\\sqrt{n}\\,D_n$ при $H_0$")
ax[1].legend(loc="lower right")
savefig(fig, "fig01_ecdf.png")

# ---------------------------------------------------------------- рис. 16.2 асимптотика и ДКВ
ex_ = th["exact_ks"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ns = [r["n"] for r in ex_["asym"]]
ax[0].plot(ns, [r["size_asym"] for r in ex_["asym"]], "o-", color=C["b"], label="порог $1.358/\\sqrt{n}$ (Колмогоров)")
ax[0].plot(ns, [r["size_stephens"] for r in ex_["asym"]], "s-", color=C["g"], label="порог с поправкой Стефенса")
dk = th["dkw"]["rows"]
ax[0].plot([r["n"] for r in dk], [1 - r["coverage"] for r in dk], "^-", color=C["o"],
           label="1 − покрытие полосы ДКВ")
ax[0].axhline(ALPHA, color="k", ls="--", lw=1)
ax[0].set(xscale="log", xlabel="объём выборки n", ylabel="точная вероятность ошибки I рода",
          title="асимптотические пороги: точный размер (kstwo)")
ax[0].legend()
gc = th["dkw"]["gc"]
ax[1].plot([r["n"] for r in gc], [r["scaled"] for r in gc], "o-", color=C["p"], label="$\\sqrt{n}\\,\\mathbb{E}D_n$ (точно)")
ax[1].axhline(th["dkw"]["EK"], color="k", ls="--", lw=1, label="$\\mathbb{E}K=\\sqrt{\\pi/2}\\,\\ln 2$")
ax2 = ax[1].twinx()
ax2.plot([r["n"] for r in gc], [r["mean_D"] for r in gc], "s:", color=C["gr"], label="$\\mathbb{E}D_n$ (правая ось)")
ax2.set_yscale("log")
ax2.set_ylabel("$\\mathbb{E}D_n$")
ax2.grid(False)
ax[1].set(xscale="log", xlabel="объём выборки n", ylabel="$\\sqrt{n}\\,\\mathbb{E}D_n$",
          title="Гливенко–Кантелли: $D_n\\to0$ со скоростью $1/\\sqrt{n}$")
h1, l1 = ax[1].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax[1].legend(h1 + h2, l1 + l2, loc="center right")
savefig(fig, "fig02_asymptotics.png")

# ---------------------------------------------------------------- рис. 16.3 Лиллиефорс
Dk = np.load(os.path.join(DATA, "kolmogorov_D20.npy"))
Dl = np.load(os.path.join(DATA, "lilliefors_D20.npy"))
l20 = th["lilliefors"]["by"]["n20"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
bins = np.linspace(0, 0.5, 60)
ax[0].hist(Dk, bins=bins, density=True, alpha=0.5, color=C["b"], label="параметры известны (Колмогоров)")
ax[0].hist(Dl, bins=bins, density=True, alpha=0.5, color=C["o"], label="параметры оценены (Лиллиефорс)")
ax[0].axvline(l20["c_kolmogorov"], color=C["b"], ls="--", label=f"95 %: {l20['c_kolmogorov']:.3f}")
ax[0].axvline(l20["c_lilliefors_mc"], color=C["o"], ls="--", label=f"95 %: {l20['c_lilliefors_mc']:.3f}")
ax[0].set(xlabel="$D_n$", ylabel="плотность", title="закон $D_{20}$ при $H_0$: нормальная выборка")
ax[0].legend()
rows = th["lilliefors"]["rows"]
nl = [r["n"] for r in rows]
ax[1].plot(nl, [r["c_kolmogorov"] * math.sqrt(r["n"]) for r in rows], "o-", color=C["b"], label="Колмогоров (известные μ, σ)")
ax[1].plot(nl, [r["c_lilliefors_mc"] * math.sqrt(r["n"]) for r in rows], "s-", color=C["o"], label="Лиллиефорс (Монте-Карло)")
ax[1].set(xscale="log", xlabel="n", ylabel="$\\sqrt{n}\\cdot$ критическое значение",
          title="95%-критические значения, умноженные на $\\sqrt{n}$")
ax[1].set_xticks(nl, [str(v) for v in nl])
ax[1].minorticks_off()
ax[1].legend()
savefig(fig, "fig05_lilliefors.png")

# ---------------------------------------------------------------- рис. 16.4 Шапиро–Уилк
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
samples = [(np.load(os.path.join(DATA, "ecdf_sample.npy")), C["b"], "нормальная выборка (рис. 16.1)"),
           (np.array([2.1, 0.4, 0.9, 3.8, 1.2, 0.3, 0.7, 5.6, 1.5, 0.2, 1.1, 2.7, 0.6, 0.8, 4.3, 1.0, 0.5, 1.9, 0.35, 2.4]),
            C["r"], "интервалы между запросами (задача З5)")]
for data, col, lab in samples:
    nn = len(data)
    m = stats.norm.ppf((np.arange(1, nn + 1) - 0.375) / (nn + 0.25))
    zz = np.sort((data - data.mean()) / data.std(ddof=1))
    W = stats.shapiro(data).statistic
    ax[0].plot(m, zz, "o", color=col, ms=4, label=f"{lab}: W = {W:.3f}")
ax[0].plot([-2.3, 2.3], [-2.3, 2.3], color="k", lw=1)
ax[0].set(xlabel="ожидаемые нормальные порядковые статистики $m_i$", ylabel="стандартизованные $x_{(i)}$",
          title="квантильный график: W ≈ квадрат корреляции точек")
ax[0].legend(loc="upper left", fontsize=8)
W3 = np.load(os.path.join(DATA, "W3.npy"))
ax[1].hist(W3, bins=np.linspace(0.75, 1, 51), density=True, color=C["g"], alpha=0.6, label="Монте-Карло, 20 000 выборок")
w = np.linspace(0.7502, 0.9998, 400)
ax[1].plot(w, 3 / (math.pi * np.sqrt(w * (1 - w))), color="k", label="$3/(\\pi\\sqrt{w(1-w)})$ (Утв. 16.10)")
ax[1].set(xlabel="W", ylabel="плотность", title="закон W при n = 3, нормальная выборка", ylim=(0, 12))
ax[1].legend()
savefig(fig, "fig06_shapiro.png")

# ---------------------------------------------------------------- рис. 16.5 мощность критериев нормальности
P = pw["power"]
T = P["tests"]
alts = P["alts"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
wdt = 0.8 / len(T)
for j, t in enumerate(T):
    vals = [P["by"][f"{a['key']}_n50"][t] for a in alts]
    ax[0].bar(np.arange(len(alts)) + (j - len(T) / 2 + 0.5) * wdt, vals, wdt, color=TCOL[t], label=TNAME[t])
ax[0].axhline(ALPHA, color="k", ls="--", lw=1)
ALAB = {"t10": "t₁₀", "t5": "t₅", "laplace": "Лаплас", "contam": "загрязн.", "uniform": "равномерн.",
        "bimodal": "бимод.", "gamma4": "гамма(4)", "exp": "эксп.", "lognorm": "логнорм."}
ax[0].set_xticks(np.arange(len(alts)), [ALAB[a["key"]] for a in alts], rotation=30, ha="right")
ax[0].set(ylabel="мощность", title="мощность при n = 50 (уровень 0.05, пороги — Монте-Карло)", ylim=(0, 1.3))
ax[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax[0].legend(ncol=4, fontsize=8, loc="upper left")
for a, ls in [("uniform", "-"), ("contam", "--")]:
    for t in ["SW", "AD", "Lilliefors", "JB"]:
        ax[1].plot([20, 50, 100, 200], [P["by"][f"{a}_n{n}"][t] for n in [20, 50, 100, 200]], ls, marker="o",
                   ms=3, color=TCOL[t], label=TNAME[t] if a == "uniform" else None)
ax[1].set(xscale="log", xlabel="n", ylabel="мощность", title="сплошные — равномерное, штрих — загрязнённое")
ax[1].set_xticks([20, 50, 100, 200], ["20", "50", "100", "200"])
ax[1].minorticks_off()
ax[1].legend(fontsize=8)
savefig(fig, "fig07_power.png")

# ---------------------------------------------------------------- рис. 16.6 простая гипотеза
S = pw["simple"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for j, (key, xl, pname) in enumerate([("shift", "сдвиг μ (σ = 1)", "z-критерий (оптимален)"),
                                      ("scale", "масштаб σ (μ = 0)", "χ²-критерий для дисперсии")]):
    rows = [r for r in S["rows"] if r["alt"] == key]
    pp = [r["par"] for r in rows]
    for t, col in [("KS", C["o"]), ("CvM", C["c"]), ("AD", C["b"])]:
        ax[j].plot(pp, [r[t] for r in rows], "o-", color=col, label={"KS": "Колмогоров–Смирнов", "CvM": "Крамер–фон Мизес",
                                                                       "AD": "Андерсон–Дарлинг"}[t])
    ax[j].plot(pp, [r["param"] for r in rows], "k--", label=pname)
    ax[j].set(xlabel=xl, ylabel="мощность", title=f"$H_0$: N(0, 1), n = {S['n']}", ylim=(0, 1.02))
    ax[j].legend()
savefig(fig, "fig04_simple.png")

# ---------------------------------------------------------------- рис. 16.7 большие n
B = pw["big_n"]
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for j, (key, title) in enumerate([("t30", "$t_{30}$: эксцесс 0.23"), ("gamma100", "гамма(100): асимметрия 0.2")]):
    rows = [r for r in B["rows"] if r["alt"] == key]
    for t, col in [("AD", C["b"]), ("JB", C["g"]), ("SW", C["r"])]:
        rr = [r for r in rows if t in r]
        ax[j].plot([r["n"] for r in rr], [r[t] for r in rr], "o-", color=col, label=TNAME[t])
    ax[j].axhline(ALPHA, color="k", ls="--", lw=1)
    ax[j].set(xscale="log", xlabel="объём выборки n", ylabel="доля отвержений нормальности", title=title, ylim=(0, 1.02))
    ax[j].legend()
savefig(fig, "fig03_big_n.png")

# ---------------------------------------------------------------- рис. 16.8 RANDU и предварительная проверка
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
a3 = axs[0]
ur = np.load(os.path.join(DATA, "randu_triples.npy"))
# u_{k+2} = (6u_{k+1} − 9u_k) + целое: точки лежат на прямых наклона 1
a3.plot(6 * ur[1:-1] - 9 * ur[:-2], ur[2:], ".", ms=1.5, color=C["b"])
a3.set(xlabel="$6u_{k+1}-9u_k$", ylabel="$u_{k+2}$", xlim=(-9, 6), ylim=(0, 1),
       title=f"RANDU: тройки лежат на {ex['rng']['n_planes']} плоскостях")
ax = axs[1]
pre = ex["pretest"]["by"]
ds = ["normal", "uniform", "exp", "lognormal"]
dl = ["нормальное", "равномерное", "эксп.", "логнорм."]
xx = np.arange(len(ds))
ax.bar(xx - 0.2, [pre[d]["one"]["t_size"] for d in ds], 0.4, color=C["b"], label="t-критерий всегда")
ax.bar(xx + 0.2, [pre[d]["one"]["t_size_given_pass"] for d in ds], 0.4, color=C["r"],
       label="t, если Шапиро–Уилк «пропустил»")
band(ax, ex["pretest"]["M"])
ax.set_xticks(xx, dl)
ax.set(ylabel="фактический размер", title="одновыборочный t, n = 15: условный размер")
ax.legend()
savefig(fig, "fig08_rng_pretest.png")

# ---------------------------------------------------------------- рис. 16.9 зависимые наблюдения
A = ex["ar1"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ph = [r["phi"] for r in A["rows"]]
ax[0].plot(ph, [r["size_naive"] for r in A["rows"]], "o-", color=C["r"], label="КС как для н.о.р.")
ax[0].plot(ph, [r["size_neff"] for r in A["rows"]], "s-", color=C["o"], label="КС с $n_{эфф}=n/\\kappa$")
ax[0].plot(ph, [r["size_thin"] for r in A["rows"]], "^-", color=C["g"], label="КС по прореженному ряду")
band(ax[0], A["M"])
ax[0].set(xlabel="коэффициент AR(1) φ", ylabel="фактический размер", title=f"AR(1), n = {A['n']}, $F_0$ известна")
ax[0].legend()
xo = np.load(os.path.join(DATA, "logistic_orbit.npy"))
ax[1].hist(xo, bins=40, density=True, color=C["b"], alpha=0.6, label="орбита, 1000 точек")
gg = np.linspace(0.003, 0.997, 300)
ax[1].plot(gg, 1 / (math.pi * np.sqrt(gg * (1 - gg))), "k", label="плотность арксинуса")
ax[1].set(xlabel="x", ylabel="плотность", title="логистическое отображение r = 4", ylim=(0, 6))
ax[1].legend()
uu = 2 / math.pi * np.arcsin(np.sqrt(xo))
ax[2].plot(uu[:-1], uu[1:], ".", ms=2, color=C["p"])
ax[2].set(xlabel="$u_t=F(x_t)$", ylabel="$u_{t+1}$",
          title=f"пары соседей: корреляция {ex['logistic']['corr_lag1_u']:.3f}")
savefig(fig, "fig09_dependence.png")

# ---------------------------------------------------------------- рис. 16.10 ML: дрейф и PIT
dr = ex["drift"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
fig.subplots_adjust(wspace=0.45)
nd = [r["n"] for r in dr["rows"]]
ax[0].plot(nd, [r["reject"] for r in dr["rows"]], "o-", color=C["r"], label="доля «дрейф обнаружен» (p ≤ 0.05)")
ax[0].set(xscale="log", xlabel="объём каждой выборки n", ylabel="доля отвержений", ylim=(0, 1.05),
          title=f"сдвиг на {dr['delta']}σ: $D$ = {dr['D_true']:.4f}")
a2 = ax[0].twinx()
a2.plot(nd, [r["mean_D"] for r in dr["rows"]], "s--", color=C["b"], label="среднее D (правая ось)")
a2.axhline(dr["D_true"], color=C["b"], lw=0.8, ls=":")
a2.set_ylabel("D")
a2.grid(False)
h1, l1 = ax[0].get_legend_handles_labels()
h2, l2 = a2.get_legend_handles_labels()
ax[0].legend(h1 + h2, l1 + l2, loc="center left")
H = np.load(os.path.join(DATA, "pit_hist.npz"))
lab = {r["case"]: r for r in ex["pit"]["rows"]}
mids = np.arange(10) / 10 + 0.05
for key, col, mk in [("calibrated", C["k"], "o"), ("overconfident", C["r"], "s"), ("underconfident", C["b"], "^"),
                     ("biased", C["o"], "d")]:
    ax[1].plot(mids, H[key] / ex["pit"]["n"] * 10, mk + "-", color=col,
               label=f"{lab[key]['label'].replace('$', '').replace(chr(92) + 'hat' + chr(92) + 'sigma', 'σ̂').replace(chr(92) + 'sigma', 'σ')}: p = {lab[key]['ks_p']:.1g}")
ax[1].axhline(1, color=C["gr"], lw=1)
ax[1].set(xlabel="PIT = $\\hat F(y)$", ylabel="плотность гистограммы", title=f"калибровка прогноза, n = {ex['pit']['n']}")
ax[1].legend(fontsize=8)
savefig(fig, "fig10_ml.png")
