"""plot_06_figures.py — все рисунки главы 06 (PNG, dpi=300).

Строятся по results/*.json и data/*.npz, которые пишут check_06_*.py, и по точным
формулам распределений (scipy.stats). Числа в тексте главы берутся только из results/*.json.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, load, savefig, setup_mpl

plt = setup_mpl()
C = ["#2a6fbb", "#d9534f", "#2ca02c", "#8e44ad", "#e69f00", "#555555"]


# ---------------------------------------------------------------- fig01
def fig_typical():
    sm = load("skew_mode")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    x = np.linspace(-4, 4, 800)
    pdf = 0.5 * stats.norm.pdf(x, -2, 0.6) + 0.5 * stats.norm.pdf(x, 2, 0.6)
    ax.plot(x, pdf, color=C[0], lw=2)
    ax.axvline(0, color=C[1], ls="--", label="среднее = медиана = 0")
    m = sm["bimodal"]["mode"]
    for s in (-1, 1):
        ax.axvline(s * m, color=C[2], ls=":", label="моды ±%.2f" % m if s == 1 else None)
    ax.set_title("Бимодальная смесь: в среднем почти никого нет")
    ax.set_xlabel("x")
    ax.set_ylabel("плотность")
    ax.legend(fontsize=8)
    ax = axes[1]
    r = next(rr for rr in sm["income"] if abs(rr["sigma"] - 0.8) < 1e-9)
    d = stats.lognorm(0.8, scale=r["median"])
    xs = np.linspace(1, 250000, 2000)
    ax.plot(xs / 1000, d.pdf(xs) * 1000, color=C[0], lw=2)
    xm = xs[xs < r["mean"]]
    ax.fill_between(xm / 1000, d.pdf(xm) * 1000, color=C[0], alpha=0.15,
                    label=f"ниже среднего: {100 * r['P_below_mean']:.1f}%")
    for val, col, lab in ((r["mode"], C[2], "мода"), (r["median"], C[4], "медиана"), (r["mean"], C[1], "среднее")):
        ax.axvline(val / 1000, color=col, ls="--", label=f"{lab} {val / 1000:.1f} тыс.")
    ax.set_title("Логнормальные доходы (σ = 0.8): мода < медиана < среднее")
    ax.set_xlabel("доход, тыс. ден. ед.")
    ax.set_ylabel("плотность на 1 тыс.")
    ax.legend(fontsize=8)
    savefig(fig, "fig01_typical.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig02
def fig_quantile_sets():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    for k in range(0, 7):
        ax.hlines(k / 6, k, k + 1, color=C[0], lw=2)
        if 1 <= k <= 6:
            ax.plot(k, k / 6, "o", color=C[0], ms=5)
            ax.plot(k, (k - 1) / 6, "o", mfc="white", color=C[0], ms=5)
    ax.axhline(0.5, color=C[1], ls="--", lw=1)
    ax.hlines(0.5, 3, 4, color=C[1], lw=4, label="u = 1/2: медианы — весь отрезок [3, 4]")
    ax.set_xlim(0, 7)
    ax.set_title("Кость: F(x) и множество медиан")
    ax.set_xlabel("x")
    ax.set_ylabel("F(x)")
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    cs = np.linspace(0, 7, 701)
    vals = np.array([np.mean(np.abs(np.arange(1, 7) - c)) for c in cs])
    ax.plot(cs, vals, color=C[0], lw=2)
    ax.axvspan(3, 4, color=C[1], alpha=0.15, label="минимум 3/2 на [3, 4]")
    ax.set_title("Кость: E|X − c| — плоский минимум")
    ax.set_xlabel("c")
    ax.legend(fontsize=8)
    ax = axes[2]
    cs = np.linspace(0, 4, 401)
    for u, col in zip((0.1, 0.5, 0.9), C):
        # E ρ_u(X − c) для Exp(1) в замкнутом виде: c − u + e^{−c} − ... (численно)
        xs = np.linspace(0, 40, 40001)
        f = np.exp(-xs)
        h = []
        for c in cs:
            t = xs - c
            rho = np.where(t >= 0, u * t, (u - 1) * t)
            h.append(np.trapezoid(rho * f, xs))
        ax.plot(cs, h, color=col, lw=2, label=f"u = {u}")
        q = -math.log(1 - u)
        ax.axvline(q, color=col, ls=":", lw=1)
    ax.set_title("Exp(1): E ρ_u(X − c), минимум в Q(u)")
    ax.set_xlabel("c")
    ax.legend(fontsize=8)
    savefig(fig, "fig02_quantile_sets.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig03
def fig_ci():
    d = np.load(f"{DATA}/median_ci_coverage.npz")
    os_ = load("order_stats")
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.step(d["n"], d["coverage"], where="mid", color=C[0], lw=1.5, label="точное покрытие P(j ≤ Bin(n, ½) ≤ n − j)")
    ax.axhline(0.95, color="k", ls="--", lw=1)
    mk = {"N(0,1)": "o", "Exp(1)": "s", "Коши": "^"}
    for key, v in os_["median_ci_mc"].items():
        name, n = key.rsplit("_n", 1)
        ax.errorbar(int(n), v["p_hat"], yerr=[[v["p_hat"] - v["ci_lo"]], [v["ci_hi"] - v["p_hat"]]],
                    fmt=mk[name], color=C[1 + list(mk).index(name)], ms=5, capsize=3,
                    label=f"{name}, MC" if n == "20" else None)
    ax.set_xlabel("n")
    ax.set_ylabel("покрытие")
    ax.set_ylim(0.94, 1.0)
    ax.set_title("ДИ [X₍ⱼ₎, X₍ₙ₊₁₋ⱼ₎] для медианы: покрытие не зависит от распределения")
    ax.legend(fontsize=8)
    savefig(fig, "fig03_median_ci.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig04
def fig_median_vs_mean():
    d = np.load(f"{DATA}/median_vs_mean.npz")
    b = d["bins"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, title in ((axes[0], "N01", "N(0, 1), n = 101"), (axes[1], "Коши", "Коши, n = 101")):
        ax.stairs(d[f"{key}_mean"], b, color=C[0], lw=1.5, label="выборочное среднее")
        ax.stairs(d[f"{key}_median"], b, color=C[1], lw=1.5, label="выборочная медиана")
        ax.set_title(title)
        ax.set_xlabel("оценка − центр")
        ax.legend(fontsize=8)
    z = np.linspace(-0.6, 0.6, 400)
    axes[0].plot(z, stats.norm.pdf(z, 0, math.sqrt(math.pi / 2 / 101)), "k:", lw=1, label="N(0, π/(2n))")
    axes[0].legend(fontsize=8)
    axes[1].plot(z, stats.norm.pdf(z, 0, math.sqrt(math.pi**2 / 4 / 101)), "k:", lw=1, label="N(0, π²/(4n))")
    axes[1].legend(fontsize=8)
    savefig(fig, "fig04_median_vs_mean.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig05
def fig_robust():
    d = np.load(f"{DATA}/contamination.npz")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.plot(d["eps"], d["mean"], "o-", color=C[0], label="среднее")
    ax.plot(d["eps"], d["trim10"], "s-", color=C[4], label="усечённое 10%")
    ax.plot(d["eps"], d["median"], "^-", color=C[1], label="медиана")
    ax.plot(d["eps"], d["median_limit"], "k:", label="предел медианы m_ε")
    ax.set_xlabel("доля засорения ε")
    ax.set_ylabel("средняя оценка центра")
    ax.set_title("Центр: (1 − ε)N(0, 1) + εN(10, 1), n = 100")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(d["eps"], d["sd"], "o-", color=C[0], label="s")
    ax.plot(d["eps"], d["iqr"], "s-", color=C[4], label="IQR/1.349")
    ax.plot(d["eps"], d["mad"], "^-", color=C[1], label="1.4826·MAD")
    ax.axhline(1, color="k", ls=":", lw=1)
    ax.set_xlabel("доля засорения ε")
    ax.set_ylabel("средняя оценка масштаба")
    ax.set_title("Масштаб (истинный у «чистой» части — 1)")
    ax.legend(fontsize=8)
    savefig(fig, "fig05_robust.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig06
def fig_order():
    d = np.load(f"{DATA}/weibull_scan.npz")
    sm = load("skew_mode")
    w = sm["weibull"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.plot(d["k"], d["skew"], color=C[0], lw=2, label="γ₁")
    ax.plot(d["k"], 10 * d["mean_minus_median"], color=C[1], lw=2, label="10 · (среднее − медиана)")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvspan(w["k_mean_eq_median"], w["k_skew_zero"], color=C[4], alpha=0.25,
               label="γ₁ > 0, но среднее < медианы")
    ax.set_xlabel("параметр формы k")
    ax.set_title("Weibull(k): знак асимметрии ≠ порядок среднего и медианы")
    ax.legend(fontsize=8)
    ax = axes[1]
    g = sm["gamma_pearson"]
    ks = [r["k"] for r in g]
    ax.semilogx(ks, [r["ratio"] for r in g], "o-", color=C[0], label="(среднее − мода)/(среднее − медиана)")
    ax.axhline(3, color="k", ls=":", lw=1, label="правило Пирсона: 3")
    ax.set_xlabel("k (Gamma(k))")
    ax.set_title("Gamma(k): эмпирическое правило Пирсона")
    ax.legend(fontsize=8)
    savefig(fig, "fig06_order.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig07
def fig_quantreg():
    d = np.load(f"{DATA}/quantreg.npz")
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.scatter(d["x"], d["y"], s=5, color=C[5], alpha=0.4, label="600 точек обучающей выборки")
    xs = np.linspace(0, 2, 50)
    for key, col, lab in (("b05", C[0], "q̂₀.₀₅ и q̂₀.₉₅"), ("b50", C[1], "q̂₀.₅ (медианная регрессия)"), ("b95", C[0], "q̂₀.₉₅")):
        b = d[key]
        ax.plot(xs, b[0] + b[1] * xs, color=col, lw=2, label=lab if key != "b95" else None)
    bo = d["bols"]
    s = float(d["s_ols"])
    z = stats.norm.ppf(0.95)
    ax.plot(xs, bo[0] + bo[1] * xs, color=C[2], lw=1.5, label="МНК")
    ax.plot(xs, bo[0] + bo[1] * xs + z * s, color=C[2], ls="--", lw=1, label="МНК ± 1.645 s")
    ax.plot(xs, bo[0] + bo[1] * xs - z * s, color=C[2], ls="--", lw=1)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Квантильная регрессия на гетероскедастичных скошенных данных")
    ax.legend(fontsize=8, loc="upper left")
    savefig(fig, "fig07_quantreg.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig08
def fig_var():
    d = np.load(f"{DATA}/var_series.npz")
    fig, ax = plt.subplots(figsize=(12, 4))
    t = np.arange(len(d["r"]))
    ax.plot(t, d["r"], color=C[5], lw=0.5, label="доходность r_t")
    ax.plot(t, d["oracle_t"], color=C[1], lw=1, label="истинный 1%-квантиль σ_t q_z")
    ax.plot(t, d["hist_500"], color=C[0], lw=1, label="историческое моделирование (окно 500)")
    ax.plot(t, d["normal_500"], color=C[2], lw=1, ls="--", label="нормальный VaR (окно 500)")
    ex = d["r"] < d["hist_500"]
    ax.plot(t[ex], d["r"][ex], "v", color=C[0], ms=4, label="пробои исторического VaR")
    ax.set_xlabel("день (последние 2000 из 10 000)")
    ax.set_ylabel("доходность, %")
    ax.set_title("VaR 1% для GARCH(1,1) с t(5)-шоками: пробои группируются в периоды высокой волатильности")
    ax.legend(fontsize=7, ncol=3, loc="lower left")
    savefig(fig, "fig08_var.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig09
def fig_chaos():
    d = np.load(f"{DATA}/chaos_quantiles.npz")
    ch = load("chaos")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    u = np.linspace(0, 1, 400)
    ax.plot(u, np.sin(np.pi * u / 2) ** 2, color=C[0], lw=2, label="Q(u) = sin²(πu/2)")
    ax.plot(d["u"], d["emp"], "o", color=C[1], ms=3, label="выборочные квантили орбиты")
    ax.set_xlabel("u")
    ax.set_ylabel("Q(u)")
    ax.set_title("Квантильная функция инвариантной меры")
    ax.legend(fontsize=8)
    ax = axes[1]
    n = ch["ensemble"]["n"]
    k = np.arange(n + 1)
    tot = d["B_med"].sum()
    ax.bar(k - 0.2, d["B_med"] / tot, width=0.4, color=C[0], alpha=0.7, label="ниже медианы (орбиты)")
    ax.plot(k, stats.binom(n, 0.5).pmf(k), "-", color=C[0], lw=1, label="Bin(50, 0.5)")
    ax.bar(k + 0.2, d["B_10"] / tot, width=0.4, color=C[1], alpha=0.7, label="ниже Q(0.1) (орбиты)")
    ax.plot(k, stats.binom(n, 0.1).pmf(k), "-", color=C[1], lw=1, label="Bin(50, 0.1)")
    ax.set_xlim(-1, 40)
    ax.set_xlabel("число точек орбиты длины 50 ниже порога")
    ax.set_title("20 000 орбит: медиана — «монетка», квантиль 0.1 — нет")
    ax.legend(fontsize=8)
    savefig(fig, "fig09_chaos.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_typical()
    fig_quantile_sets()
    fig_ci()
    fig_median_vs_mean()
    fig_robust()
    fig_order()
    fig_quantreg()
    fig_var()
    fig_chaos()
