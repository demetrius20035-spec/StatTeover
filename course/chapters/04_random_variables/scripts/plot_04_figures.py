"""plot_04_figures.py — все рисунки главы 04 (PNG, dpi=300).

Строятся по results/*.json и data/*.npz, которые пишут check_04_*.py.
Иллюстративные выборки для рис. 4 генерируются здесь же (свой поток rng(99));
числа в тексте главы берутся только из results/*.json.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, load, rng, savefig, setup_mpl

plt = setup_mpl()
C = ["#2a6fbb", "#d9534f", "#2ca02c", "#8e44ad", "#e69f00", "#555555"]


def step_cdf(ax, xs, Fs, lo, hi, color, lw=2):
    """CDF ступенькой: закрашенная точка — значение F(x), пустая — F(x−)."""
    xs = list(xs)
    edges = [lo] + xs + [hi]
    vals = [0.0] + list(Fs)
    for a, b, v in zip(edges[:-1], edges[1:], vals):
        ax.hlines(v, a, b, color=color, lw=lw)
    prev = [0.0] + list(Fs[:-1])
    ax.plot(xs, Fs, "o", color=color, ms=5, zorder=3)
    ax.plot(xs, prev, "o", mfc="white", mec=color, ms=5, zorder=3)


# ---------------------------------------------------------------- fig01
def fig_dice():
    d = np.load(f"{DATA}/dice.npz")
    s, p = d["s"], d["p"]
    F = np.cumsum(p)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.vlines(s, 0, p, color=C[0], lw=3)
    ax.plot(s, p, "o", color=C[0])
    for x, v in zip(s, p):
        ax.text(x, v + 0.006, f"{round(v * 36)}/36", ha="center", fontsize=8)
    ax.set_xticks(s)
    ax.set_ylim(0, 0.2)
    ax.set_title("Функция вероятности p(k) = P(S = k)")
    ax.set_xlabel("k — сумма очков на двух кубиках")
    ax = axes[1]
    step_cdf(ax, s, F, 0.5, 13.5, C[0])
    ax.annotate("скачок в точке 7\nравен p(7) = 6/36", xy=(7, 18 / 36), xytext=(8.3, 0.25),
                arrowprops=dict(arrowstyle="->", color=C[1]), color=C[1], fontsize=9)
    ax.vlines(7, 15 / 36, 21 / 36, color=C[1], lw=3, alpha=0.6)
    ax.set_xticks(s)
    ax.set_xlim(0.5, 13.5)
    ax.set_title("CDF F(x) = P(S ≤ x): ступенчатая, непрерывна справа")
    ax.set_xlabel("x")
    savefig(fig, "fig05_dice_pmf_cdf.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig02
def fig_densities():
    dn = load("continuous")["density_not_prob"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    x = np.linspace(0, 5, 600)
    ax = axes[0]
    ax.plot(x, stats.expon.pdf(x), color=C[0], label="плотность f(x) = e⁻ˣ")
    ax.hlines(0, -0.5, 0, color=C[0])
    ax.plot([0], [0], "o", mfc="white", mec=C[0], ms=4)
    ax.plot(np.r_[-0.5, x], stats.expon.cdf(np.r_[-0.5, x]), color=C[1], label="CDF F(x) = 1 − e⁻ˣ")
    xx = np.linspace(1, 2, 100)
    ax.fill_between(xx, stats.expon.pdf(xx), color=C[0], alpha=0.25)
    ax.annotate("площадь = F(2) − F(1)", xy=(1.5, 0.12), xytext=(2.2, 0.35), fontsize=8,
                arrowprops=dict(arrowstyle="->", color=C[5]))
    ax.set_title("Exp(1): площадь под f — вероятность")
    ax.legend(loc="center right")
    ax = axes[1]
    x = np.linspace(-4, 4, 600)
    ax.plot(x, stats.norm.pdf(x), color=C[0], label="φ(x)")
    ax.plot(x, stats.norm.cdf(x), color=C[1], label="Φ(x)")
    ax.set_title("N(0, 1): f = F′, F = ∫ f")
    ax.legend()
    ax = axes[2]
    sig = dn["sigma"]
    x = np.linspace(-0.4, 0.4, 600)
    ax.plot(x, stats.norm(0, sig).pdf(x), color=C[0], label=f"N(0, {sig}²): f(0) ≈ {dn['f0']:.2f}")
    ax.plot(x, stats.norm(0, sig).cdf(x), color=C[1], label="CDF (≤ 1 всегда)")
    ax.axhline(1, color=C[5], ls="--", lw=1)
    ax.set_title("Плотность может быть > 1")
    ax.legend(loc="upper left", fontsize=8)
    savefig(fig, "fig01_densities.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig03
def Fm(x):
    x = np.asarray(x, float)
    return np.select([x < 0, x < 1, x < 2, x < 3], [0.0, x / 4, 0.5, 0.5 + (x - 2) / 2], 1.0)


def Qm(u):
    u = np.asarray(u, float)
    return np.select([u <= 0.25, u <= 0.5], [4 * u, 1.0], 2 + 2 * (u - 0.5))


def fig_quantile():
    xs = np.load(f"{DATA}/mixed_cdf_sample.npz")["x"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    ax = axes[0]
    for a, b in ((-0.5, 0.999), (1, 2.999), (3, 3.5)):
        x = np.linspace(a, b, 300)
        ax.plot(x, Fm(x), color=C[0], lw=2)
    ax.plot([1], [0.5], "o", color=C[0])
    ax.plot([1], [0.25], "o", mfc="white", mec=C[0])
    ax.annotate("атом: P(X = 1) = 1/4", xy=(1, 0.37), xytext=(1.3, 0.15), color=C[1],
                arrowprops=dict(arrowstyle="->", color=C[1]), fontsize=9)
    ax.annotate("плоский участок:\nP(1 < X < 2) = 0", xy=(1.5, 0.5), xytext=(0.2, 0.75), color=C[2],
                arrowprops=dict(arrowstyle="->", color=C[2]), fontsize=9)
    ax.set_title("CDF F со скачком и плоским участком")
    ax.set_xlabel("x")
    ax = axes[1]
    for a, b in ((0, 0.25), (0.2501, 0.5), (0.5001, 1)):
        u = np.linspace(a, b, 300)
        ax.plot(u, Qm(u), color=C[3], lw=2)
    ax.plot([0.5], [1], "o", color=C[3])
    ax.plot([0.5], [2], "o", mfc="white", mec=C[3])
    ax.text(0.27, 1.15, "Q = 1 на (1/4, 1/2]:\nатом → плоский участок Q", fontsize=8, color=C[1])
    ax.text(0.03, 2.3, "скачок Q в 1/2:\nплоский участок F →\nразрыв Q", fontsize=8, color=C[2])
    ax.set_title("Обобщённая обратная Q(u) = inf{x : F(x) ≥ u}")
    ax.set_xlabel("u")
    ax = axes[2]
    ax.hist(xs[xs != 1], bins=np.linspace(0, 3, 61), density=False, color=C[0], alpha=0.7,
            weights=np.full((xs != 1).sum(), 1 / xs.size / 0.05), label="непрерывная часть")
    ax.vlines(1, 0, np.mean(xs == 1), color=C[1], lw=2.5)
    ax.plot([1], [np.mean(xs == 1)], "^", color=C[1], ms=8,
            label=f"атом: доля X = 1 равна {np.mean(xs == 1):.3f}\n(масса, а не плотность)")
    ax.set_ylabel("плотность непрерывной части")
    ax.set_title(f"X = Q(U), n = {xs.size:,}".replace(",", " "))
    ax.legend(fontsize=8)
    ax.set_xlabel("x")
    savefig(fig, "fig02_quantile.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig04
def fig_change():
    R = rng(99)
    n = 200000
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    Z = R.standard_normal(n)
    cases = [
        ("Y = X², X ~ N(0,1)", Z**2, np.linspace(0.02, 5, 400), stats.chi2(1).pdf, (0, 5), "χ²(1)"),
        ("Y = e^X, X ~ N(0,1)", np.exp(R.standard_normal(n)), np.linspace(0.01, 6, 400),
         stats.lognorm(1).pdf, (0, 6), "логнормальная"),
        ("Y = −ln U, U ~ U(0,1)", -np.log(R.random(n)), np.linspace(0, 6, 400), stats.expon.pdf, (0, 6), "Exp(1)"),
        ("Y = sin²(πΘ/2), Θ ~ U(0,1)", np.sin(np.pi * R.random(n) / 2) ** 2, np.linspace(0.003, 0.997, 400),
         stats.arcsine.pdf, (0, 1), "арксинус"),
    ]
    for ax, (t, y, g, f, rg, lab), col in zip(axes, cases, C):
        ax.hist(y, bins=np.linspace(*rg, 61), density=True, color=col, alpha=0.45, label="выборка")
        ax.plot(g, f(g), color="k", lw=1.5, label=f"формула: {lab}")
        ax.set_title(t, fontsize=10)
        ax.set_ylim(0, min(ax.get_ylim()[1], 3.5))
        ax.legend(fontsize=7)
    savefig(fig, "fig03_change_of_variables.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig05
def fig_rain():
    r = load("mixed")["rain"]
    s = np.load(f"{DATA}/rain_sample.npz")["sample"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    x = np.linspace(0, 25, 500)
    F = r["p0"] + (1 - r["p0"]) * (1 - np.exp(-x / r["mean_wet"]))
    ax.plot(x, F, color=C[0], lw=2, label="модельная F")
    ax.hlines(0, -3, 0, color=C[0], lw=2)
    ax.plot([0], [r["p0"]], "o", color=C[0])
    ax.plot([0], [0], "o", mfc="white", mec=C[0])
    xs = np.sort(s)
    Fn = np.arange(1, xs.size + 1) / xs.size
    ax.step(np.r_[-3, xs], np.r_[0, Fn], where="post", color=C[1], lw=1, label=f"ЭФР, {r['n_days']} дней")
    e = r["dkw_eps"]
    ax.fill_between(x, np.clip(F - e, 0, 1), np.clip(F + e, 0, 1), color=C[0], alpha=0.15,
                    label=f"F ± ε (DKW, ε = {e:.3f})")
    ax.axhline(0.9, color=C[5], ls=":", lw=1)
    ax.axvline(r["q90"], color=C[5], ls=":", lw=1)
    ax.text(r["q90"] + 0.3, 0.5, f"Q(0.9) = 4 ln 4\n≈ {r['q90']:.2f} мм", fontsize=8)
    ax.set_xlim(-3, 25)
    ax.set_title(f"Осадки: скачок F в нуле = P(R = 0) = {r['p0']}")
    ax.set_xlabel("мм за сутки")
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    hs = r["hist_first_bin_height"]
    keys = sorted(hs, key=float, reverse=True)
    ax.bar(range(len(keys)), [hs[k] for k in keys], color=C[1], alpha=0.8)
    ax.set_xticks(range(len(keys)), [f"h = {k}" for k in keys])
    for i, k in enumerate(keys):
        ax.text(i, hs[k] * 1.05, f"{hs[k]:.1f}", ha="center")
    ax.set_yscale("log")
    ax.set_title("«Плотность» в первом столбце гистограммы\n= P(0 ≤ R < h)/h → ∞: плотности нет")
    savefig(fig, "fig06_rain.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig06
def fig_logistic():
    d = np.load(f"{DATA}/logistic_orbit.npz")
    o = load("chaos")["orbit"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    ax.plot(np.arange(100), d["orbit"][:100], "-o", ms=2.5, lw=0.8, color=C[0])
    ax.set_title("Логистическое отображение x ↦ 4x(1 − x): первые 100 шагов")
    ax.set_xlabel("n")
    ax = axes[1]
    e = d["edges"]
    ax.bar(e[:-1], d["counts"] / o["N"] / np.diff(e), width=np.diff(e), align="edge", color=C[0], alpha=0.5,
           label=f"доли времени, N = 10⁷")
    g = np.linspace(0.002, 0.998, 400)
    ax.plot(g, stats.arcsine.pdf(g), color="k", label="1/(π√(x(1−x)))")
    ax.set_ylim(0, 6)
    ax.set_title(f"Инвариантная плотность (sup|Fₙ − F| = {o['D']:.1e})")
    ax.legend(fontsize=8)
    savefig(fig, "fig07_logistic.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig07
def cantor_float(x, digits=40):
    x = np.asarray(x, float).copy()
    val = np.zeros_like(x)
    done = x >= 1
    val[done] = 1.0
    for k in range(1, digits + 1):
        t = 3 * x
        dd = np.floor(t)
        x = t - dd
        hit = (dd == 1) & ~done
        val[hit] += 0.5**k
        done |= hit
        val[(dd == 2) & ~done] += 0.5**k
    return val


def fig_cantor():
    xs = np.load(f"{DATA}/cantor_sample.npz")["x"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    g = np.linspace(0, 1, 6001)
    ax.plot(g, cantor_float(g), color=C[3], lw=1.5, label="функция Кантора F_C")
    srt = np.sort(xs[:2000])
    ax.step(srt, np.arange(1, srt.size + 1) / srt.size, where="post", color=C[4], lw=0.8,
            label="ЭФР выборки, n = 2000")
    ax.set_title("«Чёртова лестница»: F непрерывна, F′ = 0 почти всюду")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.hist(xs, bins=np.linspace(0, 1, 244), color=C[3], alpha=0.8)
    ax.set_title("Гистограмма 2·10⁵ точек: всё сидит на множестве Кантора\n(меры нуль), атомов нет")
    ax.set_xlabel("x")
    savefig(fig, "fig08_cantor.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig08
def fig_ks():
    d = np.load(f"{DATA}/ks_null.npz")
    ec = load("ecdf")["distribution_free"]
    R = rng(98)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    x = np.sort(R.standard_normal(20))
    g = np.linspace(-3, 3, 400)
    ax.plot(g, stats.norm.cdf(g), color=C[0], lw=2, label="F = Φ")
    ax.step(np.r_[-3, x, 3], np.r_[0, np.arange(1, 21) / 20, 1], where="post", color=C[1], label="ЭФР, n = 20")
    Fi = stats.norm.cdf(x)
    i = np.arange(1, 21)
    a = np.argmax(np.maximum(i / 20 - Fi, Fi - (i - 1) / 20))
    top = max(i[a] / 20, Fi[a])
    bot = min((i[a] - 1) / 20, Fi[a]) if Fi[a] - (i[a] - 1) / 20 > i[a] / 20 - Fi[a] else Fi[a]
    ax.vlines(x[a], bot, top, color="k", lw=3, label="Dₙ = sup|Fₙ − F|")
    ax.legend(fontsize=8)
    ax.set_title("ЭФР и расстояние Колмогорова")
    ax = axes[1]
    bins = np.linspace(0, 0.35, 50)
    for k, lab, col, lw in (("N_0_1", "N(0,1)", C[0], 5), ("Exp_1", "Exp(1)", C[1], 2.5),
                            ("Cauchy", "Коши", C[4], 1)):
        ax.hist(d[k], bins=bins, density=True, histtype="step", lw=lw, color=col, label=lab)
    g = np.linspace(0.01, 0.35, 300)
    ax.plot(g, stats.kstwo(ec["n"]).pdf(g), "k--", lw=1, label="kstwo(50) (scipy)")
    ax.axvline(ec["crit_95"], color=C[5], ls=":")
    ax.set_title("D₅₀ при одних и тех же U: гистограммы совпадают,\nи с теоретической kstwo(50)")
    ax.legend(fontsize=8)
    savefig(fig, "fig04_ks.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig09
def fig_pit():
    d = np.load(f"{DATA}/pit.npz")
    m = load("pit")["models"]
    names = {"correct": "верный N(0.8y, 1)", "overconfident": "самоуверенный σ = 0.5",
             "underconfident": "осторожный σ = 2", "climatological": "климатологический",
             "biased": "смещённый (+0.5)"}
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.3), sharey=True)
    for ax, (k, lab), col in zip(axes, names.items(), C):
        ax.hist(d[k], bins=np.linspace(0, 1, 11), density=True, color=col, alpha=0.75)
        ax.axhline(1, color="k", lw=1, ls="--")
        ax.set_title(f"{lab}\nKS p = {m[k]['ks_p']:.2g}", fontsize=9)
        ax.set_xlabel("u = F̂ₜ(yₜ)")
    axes[0].set_ylabel("плотность PIT")
    savefig(fig, "fig09_pit.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_dice()
    fig_densities()
    fig_quantile()
    fig_change()
    fig_rain()
    fig_logistic()
    fig_cantor()
    fig_ks()
    fig_pit()
