"""plot_05_figures.py — все рисунки главы 05 (PNG, dpi=300).

Строятся по results/*.json и data/*.npz, которые пишут check_05_*.py.
Иллюстративные выборки для рис. 5.5 генерируются здесь же (свой поток rng(97));
числа в тексте главы берутся только из results/*.json.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, load, rng, savefig, setup_mpl

plt = setup_mpl()
C = ["#2a6fbb", "#d9534f", "#2ca02c", "#8e44ad", "#e69f00", "#555555"]


# ---------------------------------------------------------------- fig01
def fig_tail():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    xs = np.arange(0, 8)
    F = np.clip(xs / 6, 0, 1)
    for k in range(0, 7):
        ax.fill_between([k, k + 1], [F[k], F[k]], [1, 1], color=C[0], alpha=0.25, step="pre", lw=0)
        ax.hlines(F[k], k, k + 1, color=C[0], lw=2)
    ax.axvline(3.5, color=C[1], ls="--")
    ax.text(3.6, 0.1, "E X = 7/2 =\nплощадь над F\n(при x ≥ 0)", color=C[1], fontsize=9)
    ax.set_xlim(0, 7.5)
    ax.set_title("Кость: E X = площадь между F и 1 при x ≥ 0 = Σ P(X ≥ k)")
    ax.set_xlabel("x")
    ax = axes[1]
    r = load("definitions")["rain"]
    x = np.linspace(0, 25, 500)
    F = 0.6 + 0.4 * (1 - np.exp(-x / 4))
    ax.plot(x, F, color=C[0], lw=2)
    ax.hlines(0, -3, 0, color=C[0], lw=2)
    ax.plot([0], [0.6], "o", color=C[0])
    ax.plot([0], [0], "o", mfc="white", mec=C[0])
    ax.fill_between(x, F, 1, color=C[0], alpha=0.25)
    ax.axvline(float(r["mean"]["float"]), color=C[1], ls="--")
    ax.text(2.0, 0.3, f"E R = площадь = {r['mean']['float']:.1f} мм\n(атом в 0 вклада не даёт)",
            color=C[1], fontsize=9)
    ax.set_xlim(-3, 25)
    ax.set_title("Осадки (атом + экспонента): та же формула")
    ax.set_xlabel("мм за сутки")
    savefig(fig, "fig01_tail_formula.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig02
def fig_shapes():
    rows = {r["name"]: r for r in load("distributions")["rows"]}
    x = np.linspace(-4, 5, 800)
    cases = [
        ("N(0, 1)", stats.norm(), C[0]),
        ("U(0, 1)", stats.uniform(), C[2]),
        ("Лаплас(0, 1)", stats.laplace(), C[3]),
        ("t(5)", stats.t(5), C[4]),
        ("Exp(1)", stats.expon(), C[1]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, d, col in cases:
        m, s = float(d.mean()), float(d.std())
        z = x
        y = d.pdf(m + s * z) * s                       # плотность стандартизованной величины
        r = rows[name]
        lab = f"{name}: γ₁ = {r['skew']:.2f}, γ₂ = {r['excess']:.2f}"
        axes[0].plot(z, y, color=col, lw=1.8, label=lab)
        axes[1].semilogy(z, np.maximum(y, 1e-12), color=col, lw=1.8)
    axes[0].set_title("Стандартизованные плотности: E = 0, Var = 1")
    axes[0].legend(fontsize=8)
    axes[0].set_xlim(-4, 5)
    axes[1].set_ylim(1e-5, 1)
    axes[1].set_xlim(-4, 5)
    axes[1].set_title("То же в логарифмическом масштабе: эксцесс — про хвосты")
    for ax in axes:
        ax.set_xlabel("z = (x − m)/σ")
    savefig(fig, "fig02_shapes.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig03
def fig_existence():
    d = np.load(f"{DATA}/running_means.npz")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    for k, lab, col, ref in (("normal", "N(0,1): E = 0", C[0], 0), ("t3", "t(3): E = 0, Var = 3", C[2], 0),
                             ("pareto15", "Парето(1.5): E = 3, Var = ∞", C[4], 3)):
        ax.semilogx(d["n"], d[k] - ref, color=col, label=lab)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylim(-1.5, 1.5)
    ax.set_title("Бегущее среднее минус E X")
    ax.set_xlabel("n")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.semilogx(d["n"], d["cauchy"], color=C[1], label="Коши: E X не существует")
    ax.semilogx(d["n"], d["normal"], color=C[0], label="N(0,1)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("Бегущее среднее Коши не сходится")
    ax.set_xlabel("n")
    ax.legend(fontsize=8)
    savefig(fig, "fig03_existence.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig04
def fig_sums():
    c = load("cumulants")["exp_sums"]["by_n"]
    d = np.load(f"{DATA}/exp_sums.npz")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ns = np.array([int(k) for k in c])
    g = np.logspace(0, math.log10(64), 100)
    ax.loglog(g, 2 / np.sqrt(g), color=C[0], label="γ₁ = 2/√n")
    ax.loglog(g, 6 / g, color=C[1], label="γ₂ = 6/n")
    ax.errorbar(ns, [c[str(n)]["skew_mc"] for n in ns], yerr=[2 * c[str(n)]["skew_mc_se"] for n in ns],
                fmt="o", color=C[0], ms=4, label="Монте-Карло ± 2 SE")
    ax.errorbar(ns, [c[str(n)]["excess_mc"] for n in ns], yerr=[2 * c[str(n)]["excess_mc_se"] for n in ns],
                fmt="s", color=C[1], ms=4)
    ax.set_xlabel("n — число слагаемых Exp(1)")
    ax.set_title("Асимметрия и эксцесс суммы убывают")
    ax.legend(fontsize=8)
    ax = axes[1]
    z = np.linspace(-3, 5, 400)
    for (k, col) in zip(("n1", "n4", "n16", "n64"), C):
        ax.stairs(d[k], d["bins"], color=col, lw=1.5, label=f"n = {k[1:]}")
    ax.plot(z, stats.norm.pdf(z), "k--", lw=1, label="N(0, 1)")
    ax.set_title("Стандартизованная сумма (S − n)/√n")
    ax.legend(fontsize=8)
    savefig(fig, "fig04_sums.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig05
def fig_sample_var():
    s = load("sample")["mc_var_s2"]
    R = rng(97)
    n = s["n"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for (name, d, col) in (("N(0,1)", stats.norm(), C[0]), ("Exp(1)", stats.expon(), C[1]),
                           ("t(5)", stats.t(5), C[4])):
        X = d.rvs(size=(100000, n), random_state=R)
        r = X.var(axis=1, ddof=1) / float(d.var())
        sd = s["rows"][name]["rel_sd_s2"]
        ax.hist(r, bins=np.linspace(0, 4, 121), density=True, histtype="step", lw=1.6, color=col,
                label=f"{name}: sd(s²/σ²) = {sd:.2f}")
    ax.axvline(1, color="k", lw=0.8)
    ax.set_title(f"Выборочная дисперсия s²/σ² при n = {n}: тяжёлые хвосты → большой разброс")
    ax.set_xlabel("s²/σ²")
    ax.legend(fontsize=8)
    savefig(fig, "fig05_sample_var.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig06
def fig_roulette():
    d = np.load(f"{DATA}/roulette.npz")
    r = load("roulette")
    fig, ax = plt.subplots(figsize=(9, 4))
    bins = np.arange(-100.5, 160, 2)
    ax.hist(d["red"], bins=bins, density=True, color=C[1], alpha=0.6,
            label=f"100 ставок на красное: P(в плюсе) = {r['red']['by_n']['100']['P_ahead']:.3f}")
    ax.hist(d["number"], bins=np.arange(-100.5, 160, 4), density=True, color=C[0], alpha=0.5,
            label=f"100 ставок на число: P(в плюсе) = {r['number']['by_n']['100']['P_ahead']:.3f}")
    ax.axvline(-100 / 37, color="k", ls="--", lw=1, label="E S₁₀₀ = −100/37 у обеих")
    ax.axvline(0, color=C[5], lw=0.8)
    ax.set_title("Рулетка: одно ожидание, разные дисперсия и асимметрия")
    ax.set_xlabel("выигрыш за вечер (100 ставок по 1)")
    ax.legend(fontsize=8)
    savefig(fig, "fig06_roulette.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig07
def fig_logistic():
    c = load("chaos")
    d = np.load(f"{DATA}/lyapunov_running.npz")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ks = np.arange(1, 7)
    ax.plot(ks, [c["moments"][str(k)]["exact"]["float"] for k in ks], "o-", color=C[0],
            label="C(2k, k)/4ᵏ (точно)")
    ax.plot(ks, [c["orbit"]["time_avg"][str(k)]["avg"] for k in ks], "x", color=C[1], ms=9,
            label="среднее по орбите 10⁷")
    ax.set_xlabel("k")
    ax.set_title("Моменты E Xᵏ инвариантной меры")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.loglog(d["n"], np.abs(d["run"] - math.log(2)) + 1e-17, color=C[0], label="|λ̂ₙ − ln 2| по орбите")
    g = d["n"].astype(float)
    ax.loglog(g, 1 / g, "k--", lw=1, label="1/n")
    ax.loglog(g, math.sqrt(math.pi**2 / 12) / np.sqrt(g), color=C[5], ls=":",
              label="√(π²/12)/√n (как для независимых)")
    ax.set_xlabel("n")
    ax.set_title("Показатель Ляпунова: ошибка среднего ~ 1/n")
    ax.legend(fontsize=8)
    savefig(fig, "fig07_logistic.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig08
def fig_ar():
    rows = load("ar")["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    g = np.linspace(0, 0.97, 200)
    for ax, key, g1, lab in ((axes[0], "skew", 2.0, "γ₁(y)"), (axes[1], "excess", None, "γ₂(y)")):
        for innov, col, gg in (("exp", C[1], (2.0, 6.0)), ("laplace", C[0], (0.0, 3.0)),
                               ("normal", C[2], (0.0, 0.0))):
            if key == "skew":
                f = gg[0] * (1 - g**2) ** 1.5 / (1 - g**3)
            else:
                f = gg[1] * (1 - g**2) ** 2 / (1 - g**4)
            ax.plot(g, f, color=col, label={"exp": "Exp − 1", "laplace": "Лаплас", "normal": "нормальные"}[innov])
            rr = [r for r in rows if r["innov"] == innov]
            ax.errorbar([r["phi"] for r in rr], [r[key] for r in rr], yerr=[2 * r[key + "_se"] for r in rr],
                        fmt="o", color=col, ms=4)
        ax.set_xlabel("φ")
        ax.set_title(f"{lab} стационарного AR(1): формула и ряд 2·10⁶")
        ax.legend(fontsize=8, title="инновации")
    savefig(fig, "fig08_ar.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig09
def fig_loss():
    d = np.load(f"{DATA}/rain_loss.npz")
    r = load("definitions")["rain_loss"]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.plot(d["c"], d["l2"], color=C[0], label="E(R − c)² (квадратичная потеря)")
    ax.plot(d["c"], d["l1"] * 5, color=C[1], label="5 · E|R − c| (абсолютная потеря, масштаб ×5)")
    ax.axvline(r["argmin_l2"], color=C[0], ls="--", lw=1)
    ax.axvline(r["argmin_l1"], color=C[1], ls="--", lw=1)
    ax.text(r["argmin_l2"] + 0.1, 25, "минимум: среднее 1.6", color=C[0], fontsize=9)
    ax.text(0.1, 30, "минимум: медиана 0", color=C[1], fontsize=9)
    ax.set_xlabel("константный прогноз c, мм")
    ax.set_title("Осадки: лучший константный прогноз зависит от функции потерь")
    ax.legend(fontsize=8, loc="lower right")
    savefig(fig, "fig09_loss.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_tail()
    fig_shapes()
    fig_existence()
    fig_sums()
    fig_sample_var()
    fig_roulette()
    fig_logistic()
    fig_ar()
    fig_loss()
