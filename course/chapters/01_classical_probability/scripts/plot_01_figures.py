"""plot_01_figures.py — все рисунки главы 01 (PNG, dpi=300).

Рисунки строятся по результатам check_*.py (results/*.json, data/*.npz).
Запускать после всех check-скриптов (см. run_all.py).
"""
import math
import os

import numpy as np
from matplotlib.patches import Circle, Rectangle
from scipy import stats

from common import DATA, load, rng, savefig, setup_mpl

plt = setup_mpl()
C = ["#2a6fbb", "#d9534f", "#2ca02c", "#8e44ad", "#e69f00", "#555555"]


# ---------------------------------------------------------------- fig01
def fig_dice():
    d = load("classical_examples")["dice_sum"]
    s = np.arange(2, 13)
    exact = np.array([d["exact"][str(k)]["float"] for k in s])
    mc = np.array([d["mc"][str(k)] for k in s])
    # «неправильная» модель: 21 неупорядоченный исход считается равновозможным
    from itertools import product
    unordered = sorted({tuple(sorted(w)) for w in product(range(1, 7), repeat=2)})
    wrong = np.array([sum(1 for w in unordered if sum(w) == k) / len(unordered) for k in s])

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.bar(s, exact, color=C[0], alpha=0.75, label="точно: $|A|/36$")
    ax.plot(s, mc, "o", color=C[1], ms=5, label=r"Монте-Карло, $n=10^6$")
    ax.set_xlabel("сумма очков на двух костях")
    ax.set_ylabel("вероятность")
    ax.set_xticks(s)
    ax.set_title("(a) Сумма двух костей: классическая модель")
    ax.legend()
    ax = axes[1]
    w = 0.38
    ax.bar(s - w / 2, exact, w, color=C[0], label="36 упорядоченных исходов (верно)")
    ax.bar(s + w / 2, wrong, w, color=C[4], label="21 неупорядоченный исход (ошибка)")
    ax.set_xticks(s)
    ax.set_xlabel("сумма очков")
    ax.set_ylabel("вероятность")
    ax.set_title("(b) Ошибка выбора «равновозможных» исходов")
    ax.legend(loc="upper right", fontsize=8)
    savefig(fig, "fig02_dice_sum.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig02
def fig_venn():
    fig, ax = plt.subplots(figsize=(5.4, 5))
    centers = {"A": (0.0, 0.35), "B": (-0.38, -0.3), "C": (0.38, -0.3)}
    cols = {"A": C[0], "B": C[1], "C": C[2]}
    for k, (x, y) in centers.items():
        ax.add_patch(Circle((x, y), 0.62, facecolor=cols[k], alpha=0.18, edgecolor=cols[k], lw=2))
    ax.text(0, 1.08, "A", ha="center", fontsize=14, color=cols["A"], weight="bold")
    ax.text(-1.08, -0.62, "B", ha="center", fontsize=14, color=cols["B"], weight="bold")
    ax.text(1.08, -0.62, "C", ha="center", fontsize=14, color=cols["C"], weight="bold")
    # подписи областей: сколько раз область учтена в S1, S2, S3 и итог
    labels = {
        (0.0, 0.62): "1",
        (-0.62, -0.48): "1", (0.62, -0.48): "1",
        (-0.33, 0.12): "2−1", (0.33, 0.12): "2−1", (0.0, -0.58): "2−1",
        (0.0, -0.08): "3−3+1",
    }
    for (x, y), t in labels.items():
        ax.text(x, y, t, ha="center", va="center", fontsize=10)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.15, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Включения–исключения для трёх событий:\n"
                 "каждая точка объединения учтена $S_1-S_2+S_3$ = 1 раз", fontsize=10)
    savefig(fig, "fig01_inclusion_exclusion.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig03
def fig_birthday():
    b = load("classical_examples")["birthday"]
    k = np.array(b["curve"]["k"])
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.plot(k, b["curve"]["exact"], color=C[0], lw=2, label="точно: $1-\\prod_{i<k}(1-i/365)$")
    ax.plot(k, b["curve"]["union"], "--", color=C[1], label="верхняя оценка Буля $\\binom{k}{2}/365$")
    ax.plot(k, b["curve"]["exp_lower"], ":", color=C[2], lw=2, label="нижняя оценка $1-e^{-k(k-1)/730}$")
    for kk, v in b["mc"].items():
        ax.errorbar(int(kk), v["p_hat"], yerr=[[v["p_hat"] - v["ci_lo"]], [v["ci_hi"] - v["p_hat"]]],
                    fmt="o", color="k", ms=4, capsize=3, label="Монте-Карло $10^6$ (95% CI)" if kk == "10" else None)
    ax.axhline(0.5, color="gray", lw=0.8)
    ax.axvline(b["k_half"], color="gray", lw=0.8)
    ax.annotate(f"k = {b['k_half']}: P = {b['p']['23']:.4f}", (b["k_half"], 0.5), xytext=(30, 0.25),
                arrowprops=dict(arrowstyle="->", color="gray"))
    ax.set_ylim(0, 1.05)
    ax.set_xlim(1, 80)
    ax.set_xlabel("число людей $k$")
    ax.set_ylabel("P(хотя бы одно совпадение дней рождения)")
    ax.set_title("Парадокс дней рождения (365 равновозможных дней)")
    ax.legend(loc="lower right", fontsize=8)
    savefig(fig, "fig04_birthday.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig04
def fig_geometric():
    g = load("geometric")
    s = np.load(os.path.join(DATA, "geometric_samples.npz"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.7))
    ax = axes[0]
    x, y = s["meet_x"][:3000], s["meet_y"][:3000]
    ok = np.abs(x - y) <= 15
    ax.scatter(x[ok], y[ok], s=2, color=C[0], label="встретились")
    ax.scatter(x[~ok], y[~ok], s=2, color=C[5], alpha=0.5, label="не встретились")
    ax.plot([0, 45], [15, 60], color="k", lw=1)
    ax.plot([15, 60], [0, 45], color="k", lw=1)
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 60)
    ax.set_aspect("equal")
    ax.set_xlabel("время прихода первого, мин")
    ax.set_ylabel("время прихода второго, мин")
    m = g["meeting"]["15"]
    ax.set_title(f"(a) Задача о встрече, τ=15 мин\nP = 7/16 = {m['exact']:.4f}; MC: {m['check']['p_hat']:.4f}")
    ax.legend(loc="upper left", markerscale=4, fontsize=8)

    ax = axes[1]
    r = rng(99)  # иллюстративная выборка игл (числа — из check_01_geometric.py)
    d, l = 2.0, 1.0
    for yl in np.arange(0, 8.1, d):
        ax.axhline(yl, color="k", lw=1)
    n = 45
    cx, cy = r.uniform(0.5, 9.5, n), r.uniform(0.3, 7.7, n)
    th = r.uniform(0, np.pi, n)
    dx, dy = (l / 2) * np.cos(th), (l / 2) * np.sin(th)
    for i in range(n):
        y0, y1 = cy[i] - dy[i], cy[i] + dy[i]
        crosses = np.floor(y0 / d) != np.floor(y1 / d)
        ax.plot([cx[i] - dx[i], cx[i] + dx[i]], [y0, y1], color=C[1] if crosses else C[0], lw=1.8)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    b = g["buffon"]
    ax.set_title(f"(b) Игла Бюффона, l=1, d=2: P = 1/π ≈ {b['exact']:.4f}\n"
                 f"MC $10^6$: {b['check']['p_hat']:.4f};  $10^7$: {g['buffon_rerun_1e7']['check']['p_hat']:.4f}")
    savefig(fig, "fig05_geometric.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig05
def fig_bertrand():
    g = load("geometric")["bertrand"]
    s = np.load(os.path.join(DATA, "geometric_samples.npz"))
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2), gridspec_kw={"height_ratios": [1, 0.8]})
    tt = np.linspace(0, 2 * np.pi, 400)
    side = math.sqrt(3)
    names = [("endpoints", "(a) два случайных конца"), ("radius", "(b) точка на случайном радиусе"),
             ("midpoint", "(c) случайная середина в круге")]
    chords = []
    th = s["th"]
    chords.append([(np.cos(a), np.sin(a), np.cos(b2), np.sin(b2)) for a, b2 in th])
    r2 = rng(98)
    phi = r2.uniform(0, 2 * np.pi, len(s["rho"]))
    cb = []
    for rho, ph in zip(s["rho"], phi):
        h = math.sqrt(1 - rho**2)
        mx, my = rho * np.cos(ph), rho * np.sin(ph)
        cb.append((mx - h * np.sin(ph), my + h * np.cos(ph), mx + h * np.sin(ph), my - h * np.cos(ph)))
    chords.append(cb)
    cc = []
    for mx, my in s["pts"]:
        rr = math.hypot(mx, my)
        h = math.sqrt(max(0.0, 1 - rr**2))
        nx, ny = (-my / rr, mx / rr) if rr > 0 else (1.0, 0.0)
        cc.append((mx - h * nx, my - h * ny, mx + h * nx, my + h * ny))
    chords.append(cc)
    L = np.linspace(1e-3, 2 - 1e-6, 500)
    dens = [2 / (np.pi * np.sqrt(4 - L**2)), L / (2 * np.sqrt(4 - L**2)), L / 2]
    lens = [s["len_a"], s["len_b"], s["len_c"]]
    for j, (key, title) in enumerate(names):
        ax = axes[0, j]
        ax.plot(np.cos(tt), np.sin(tt), color="k", lw=1)
        tri = np.array([[np.cos(a), np.sin(a)] for a in (np.pi / 2, np.pi / 2 + 2 * np.pi / 3, np.pi / 2 + 4 * np.pi / 3, np.pi / 2)])
        ax.plot(tri[:, 0], tri[:, 1], color="gray", lw=0.8, ls="--")
        for x0, y0, x1, y1 in chords[j]:
            long_ = math.hypot(x1 - x0, y1 - y0) > side
            ax.plot([x0, x1], [y0, y1], color=C[1] if long_ else C[0], lw=0.8, alpha=0.8)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{title}\nP(L > √3) = {g[key]['exact']:.4f};  MC: {g[key]['check']['p_hat']:.4f}", fontsize=9.5)
        ax = axes[1, j]
        ax.hist(lens[j], bins=80, range=(0, 2), density=True, color=C[0], alpha=0.55, label="MC, $2\\cdot10^5$ хорд")
        ax.plot(L, dens[j], color=C[1], lw=1.6, label="теоретическая плотность")
        ax.axvline(side, color="k", lw=0.8, ls="--")
        ax.set_xlabel("длина хорды $L$ (радиус = 1)")
        ax.set_ylabel("плотность")
        ax.set_ylim(0, 2.6 if j < 2 else 1.2)
        ax.legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Парадокс Бертрана: «случайная хорда» без указания способа выбора не определена", y=1.0)
    fig.tight_layout()
    savefig(fig, "fig06_bertrand.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig06
def fig_frequency():
    f = load("frequency")
    s = np.load(os.path.join(DATA, "frequency_trajectories.npz"))
    n, nu, p = s["n"], s["nu"], float(s["p"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    for i in range(nu.shape[0]):
        ax.plot(n, nu[i], color=C[0], lw=0.4, alpha=0.25)
    ax.plot(n, nu[0], color=C[0], lw=1.2, label="200 траекторий $\\nu_n$")
    q = p * (1 - p)
    ax.plot(n, p + np.sqrt(q / (n * 0.05)), color=C[1], lw=1.4, label="граница Чебышёва, δ=0.05")
    ax.plot(n, p - np.sqrt(q / (n * 0.05)), color=C[1], lw=1.4)
    ax.plot(n, p + 1.96 * np.sqrt(q / n), "--", color=C[2], lw=1.2, label="±1.96·√(pq/n) (норм. прибл.)")
    ax.plot(n, p - 1.96 * np.sqrt(q / n), "--", color=C[2], lw=1.2)
    ax.axhline(p, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("число испытаний $n$")
    ax.set_ylabel("частота успеха $\\nu_n$")
    ax.set_title(f"(a) Частота сходится к p = {p}")
    ax.legend(fontsize=8)
    ax = axes[1]
    rows = f["tails"]["rows"]
    nn = [r["n"] for r in rows]
    ax.semilogy(nn, [r["exact"] for r in rows], "o-", color=C[0], label="точно (биномиальная сумма)")
    mcs = [(r["n"], r["mc"]) for r in rows if r["mc"] > 0]
    ax.semilogy([a for a, _ in mcs], [b for _, b in mcs], "x", color="k", ms=8, label="Монте-Карло $10^5$")
    ax.semilogy(nn, [min(1, r["chebyshev"]) for r in rows], "s--", color=C[1], label="Чебышёв $pq/(n\\varepsilon^2)$")
    ax.semilogy(nn, [min(1, r["hoeffding"]) for r in rows], "^:", color=C[2], label="Хёффдинг $2e^{-2n\\varepsilon^2}$")
    ax.set_xscale("log")
    ax.set_xlabel("$n$")
    ax.set_ylabel("$P(|\\nu_n-p|\\geq\\varepsilon)$")
    ax.set_title(f"(b) Хвост при p = {f['tails']['p']}, ε = {f['tails']['eps']}")
    ax.legend(fontsize=8)
    savefig(fig, "fig09_frequency.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig07
def fig_logistic():
    lg = load("logistic")
    s = np.load(os.path.join(DATA, "logistic_samples.npz"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ax.hist(s["thin"], bins=100, range=(0, 1), density=True, color=C[0], alpha=0.6,
            label="орбита (каждый 100-й шаг, $10^5$ точек)")
    xx = np.linspace(0.002, 0.998, 500)
    ax.plot(xx, 1 / (np.pi * np.sqrt(xx * (1 - xx))), color=C[1], lw=1.6,
            label="$\\rho(x)=1/(\\pi\\sqrt{x(1-x)})$")
    ax.set_ylim(0, 6)
    ax.set_xlabel("$x$")
    ax.set_ylabel("плотность")
    ks = lg["ks_thinned"]
    ax.set_title(f"(a) Гистограмма орбиты vs инвариантная плотность\nKS: D = {ks['D']:.4f}")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    ax.semilogx(s["idx"], s["freq_curve"], color=C[0], lw=1.4, label="типичная $x_0$: частота попаданий в $A_1$")
    ax.axhline(float(s["mu_A1"]), color=C[1], lw=1.2, ls="--", label=f"$\\mu(A_1)$ = {float(s['mu_A1']):.4f}")
    ax.axhline(0, color=C[3], lw=2, label="$x_0=3/4$ (неподвижная точка): частота 0")
    ax.set_ylim(-0.02, 0.35)
    ax.set_xlabel("длина орбиты $n$")
    ax.set_ylabel("$\\nu_n(A_1)$, $A_1=[0,\\,0.1]$")
    ax.set_title("(b) Среднее по времени")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    t = np.arange(len(s["ens_inv_A1"]))
    ax.plot(t, s["ens_inv_A1"], "o-", color=C[0], ms=4, label="старт из инвариантной меры")
    ax.plot(t, s["ens_unif_A1"], "s-", color=C[4], ms=4, label="старт из U[0,1]")
    ax.axhline(float(s["mu_A1"]), color=C[1], ls="--", lw=1.2, label="$\\mu(A_1)$")
    ax.set_xlabel("шаг $t$")
    ax.set_ylabel("доля ансамбля в $A_1$")
    ax.set_title(f"(c) Среднее по ансамблю ($10^6$ начальных точек)")
    ax.set_xticks(t[::2])
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    bl = lg["symbolic"]["blocks"]["3"]["freqs"]
    labs = [format(i, "03b") for i in range(8)]
    ax.bar(labs, bl, color=C[2], alpha=0.75)
    ax.axhline(1 / 8, color=C[1], ls="--", lw=1.2, label="1/8")
    ax.set_ylim(0.12, 0.13)
    ax.set_xlabel("символьный блок $s_n s_{n+1} s_{n+2}$, $s=\\mathbb{1}\\{x\\geq 1/2\\}$")
    ax.set_ylabel("частота на орбите $10^7$")
    ax.set_title(f"(d) Символьная динамика: макс. откл. = {lg['symbolic']['blocks']['3']['max_abs_dev']:.1e}")
    ax.legend(fontsize=8)
    fig.suptitle("Логистическое отображение $x_{n+1}=4x_n(1-x_n)$: частотный подход на хаосе", y=1.0)
    fig.tight_layout()
    savefig(fig, "fig07_logistic.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig08
def fig_fwer():
    mt = load("multiple_testing")
    rows = mt["rows"]
    m = np.array([r["m"] for r in rows])
    mm = np.arange(1, 101)
    a = mt["alpha"]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.plot(mm, 1 - (1 - a) ** mm, color=C[0], lw=2, label="независимые: $1-(1-\\alpha)^m$")
    ax.plot(mm, np.minimum(1, mm * a), "--", color=C[1], label="оценка Буля $m\\alpha$")
    ax.plot(m, [r["mc_indep"]["p_hat"] for r in rows], "o", color=C[0], label="MC, независимые")
    ax.plot(m, [r["mc_dep_rho05"] for r in rows], "s-", color=C[4], label="MC, зависимые (ρ = 0.5)")
    ax.plot(m, [r["mc_indep_bonferroni"] for r in rows], "^-", color=C[2], label="Бонферрони α/m, независимые")
    ax.plot(m, [r["mc_dep_bonferroni"] for r in rows], "v-", color=C[3], label="Бонферрони α/m, зависимые")
    ax.axhline(a, color="gray", lw=0.8)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("число тестов $m$")
    ax.set_ylabel("P(хотя бы одно ложное срабатывание)")
    ax.set_title("Множественные сравнения под $H_0$ (α = 0.05, $10^5$ повторов)")
    ax.legend(fontsize=7.5, loc="center right")
    savefig(fig, "fig08_fwer.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig09
def fig_derangements():
    d = load("classical_examples")["derangements"]
    n = np.array(sorted(int(k) for k in d["table"]))
    p = np.array([d["table"][str(k)]["P_at_least_one_match"]["float"] for k in n])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.plot(n, p, "o-", color=C[0], label="перебор всех $n!$ перестановок")
    ax.axhline(d["limit"], color=C[1], ls="--", label=f"$1-1/e$ = {d['limit']:.4f}")
    ax.set_xlabel("$n$")
    ax.set_ylabel("P(хотя бы одно совпадение)")
    ax.set_title("(a) Задача о совпадениях")
    ax.legend()
    ax = axes[1]
    j = np.arange(6)
    w = 0.38
    ax.bar(j - w / 2, [d["fixed_points_hist_n100"][str(k)] for k in j], w, color=C[0], label="MC, n = 100, $10^6$ перестановок")
    ax.bar(j + w / 2, [d["poisson1_pmf"][str(k)] for k in j], w, color=C[4], label="Пуассон(1): $e^{-1}/j!$")
    ax.set_xlabel("число совпадений $j$")
    ax.set_ylabel("вероятность")
    ax.set_title("(b) Распределение числа совпадений")
    ax.legend(fontsize=8)
    savefig(fig, "fig03_derangements.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_dice()
    fig_venn()
    fig_birthday()
    fig_geometric()
    fig_bertrand()
    fig_frequency()
    fig_logistic()
    fig_fwer()
    fig_derangements()
