"""plot_02_figures.py — все рисунки главы 02 (PNG, dpi=300).

Строятся по results/*.json и data/*.npz, которые пишут check_02_*.py.
"""
import os

import numpy as np
from matplotlib.patches import Rectangle

from common import DATA, load, savefig, setup_mpl

plt = setup_mpl()
C = ["#2a6fbb", "#d9534f", "#2ca02c", "#8e44ad", "#e69f00", "#555555"]


def fr(x):
    return x["float"] if isinstance(x, dict) else float(x)


def fs(x):
    return f"{x['num']}/{x['den']}" if isinstance(x, dict) else str(x)


# ---------------------------------------------------------------- fig01
def fig_conditioning():
    d = load("measure")["dice"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for j, ax in enumerate(axes):
        for a in range(1, 7):
            for b in range(1, 7):
                inA, inB = a + b >= 9, a == 6
                if j == 0:
                    col = C[3] if (inA and inB) else (C[0] if inA else (C[1] if inB else "#eeeeee"))
                    alpha = 0.85
                else:
                    col = C[3] if (inA and inB) else (C[0] if inA else "#ffffff")
                    alpha = 0.85 if inA else 1.0
                ax.add_patch(Rectangle((a - 0.5, b - 0.5), 0.94, 0.94, facecolor=col, alpha=alpha,
                                       edgecolor="#bbbbbb" if not inA and j == 1 else "white"))
                if j == 1 and not inA:
                    ax.plot([a - 0.45, a + 0.4], [b - 0.45, b + 0.4], color="#cccccc", lw=0.8)
        ax.set_xlim(0.4, 6.6)
        ax.set_ylim(0.4, 6.6)
        ax.set_aspect("equal")
        ax.set_xticks(range(1, 7))
        ax.set_yticks(range(1, 7))
        ax.set_xlabel("первая кость")
        ax.set_ylabel("вторая кость")
        ax.grid(False)
    axes[0].set_title(f"(a) Ω: 36 исходов\nB = «первая 6»: P(B) = {fs(d['P_B'])};  "
                      f"A = «сумма ≥ 9»: P(A) = {fs(d['P_A'])}", fontsize=9.5)
    axes[1].set_title(f"(b) Условие A: новое Ω' = A ({d['n_A']} исходов)\n"
                      f"P(B | A) = |AB| / |A| = {d['n_AB']}/{d['n_A']} = {fs(d['P_B_given_A'])}", fontsize=9.5)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=C[0], label="A без B"), Patch(color=C[1], label="B без A"),
                            Patch(color=C[3], label="AB")], loc="upper center", bbox_to_anchor=(0.5, -0.16),
                   ncol=3, fontsize=8, frameon=False)
    savefig(fig, "fig01_conditioning.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig02
def fig_tree():
    b = load("medical")["base"]
    pi, se, sp = fr(b["pi"]), fr(b["se"]), fr(b["sp"])
    nat = b["natural"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axis("off")
    nodes = {"root": (0.05, 0.5), "D": (0.38, 0.8), "nD": (0.38, 0.2),
             "TP": (0.72, 0.93), "FN": (0.72, 0.67), "FP": (0.72, 0.33), "TN": (0.72, 0.07)}
    edges = [("root", "D", f"π = {pi:g}"), ("root", "nD", f"1−π = {1 - pi:g}"),
             ("D", "TP", f"se = {se:g}"), ("D", "FN", f"1−se = {1 - se:.2f}"),
             ("nD", "FP", f"1−sp = {1 - sp:.2f}"), ("nD", "TN", f"sp = {sp:g}")]
    for a, b_, lab in edges:
        (x0, y0), (x1, y1) = nodes[a], nodes[b_]
        ax.annotate("", xy=(x1 - 0.01, y1), xytext=(x0 + 0.06, y0),
                    arrowprops=dict(arrowstyle="->", color="#444", lw=1.2))
        ax.text((x0 + x1) / 2 + 0.02, (y0 + y1) / 2 + 0.03, lab, fontsize=9, ha="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    txt = {"root": "10 000\nчеловек", "D": f"больны\n{nat['sick']}", "nD": f"здоровы\n{nat['healthy']}",
           "TP": f"тест +  ({nat['TP']})", "FN": f"тест −  ({nat['FN']})",
           "FP": f"тест +  ({nat['FP']})", "TN": f"тест −  ({nat['TN']})"}
    cols = {"TP": C[1], "FP": C[4], "FN": C[5], "TN": C[2]}
    for k, (x, y) in nodes.items():
        ax.text(x, y, txt[k], ha="left" if k in cols else "center", va="center", fontsize=10,
                color=cols.get(k, "k"), weight="bold" if k in ("TP", "FP") else None,
                bbox=dict(boxstyle="round,pad=0.3", fc="#f6f6f6", ec="#999"))
    ax.text(0.86, 0.5, f"P(болен | +) =\n{nat['TP']} / ({nat['TP']} + {nat['FP']})\n= {fr(b['PPV']):.3f}",
            fontsize=11, ha="left", va="center", color=C[1],
            bbox=dict(boxstyle="round,pad=0.4", fc="#fff3f2", ec=C[1]))
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0, 1)
    ax.set_title("Дерево вероятностей и натуральные частоты: тест с se = sp = 0.95 при распространённости 1%")
    savefig(fig, "fig02_tree.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig03
def fig_icons():
    nat = load("medical")["base"]["natural"]
    # 0 TN, 1 FP, 2 TP, 3 FN; больные — блок 10×10 в углу, ложноположительные — рядом
    img = np.zeros((100, 100), dtype=int)
    sick = np.array([2] * nat["TP"] + [3] * nat["FN"])
    assert len(sick) == 100
    img[:10, :10] = sick.reshape(10, 10)
    fp_cells = [(r, c) for r in range(10) for c in range(10, 100)] + [(r, c) for r in range(10, 20) for c in range(100)]
    for r, c in fp_cells[: nat["FP"]]:
        img[r, c] = 1
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#e8f3e8", C[4], C[1], "#222222"])
    fig, ax = plt.subplots(figsize=(6.4, 6.8))
    ax.imshow(img, cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C[1], label=f"больны, тест + ({nat['TP']})"),
                       Patch(color="#222222", label=f"больны, тест − ({nat['FN']})"),
                       Patch(color=C[4], label=f"здоровы, тест + ({nat['FP']})"),
                       Patch(color="#e8f3e8", label=f"здоровы, тест − ({nat['TN']})")],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=9, frameon=False)
    ax.set_title(f"10 000 человек, каждая клетка — один человек\n"
                 f"из {nat['positives']} положительных больны только {nat['TP']}", fontsize=10.5)
    savefig(fig, "fig03_icons.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig04
def fig_ppv():
    m = load("medical")
    z = np.load(os.path.join(DATA, "ppv_curves.npz"))
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for j, s in enumerate([0.9, 0.95, 0.99, 0.999]):
        ax.semilogx(z["pis"], z[f"sp_{s}"], color=C[j], lw=1.8, label=f"sp = {s}")
    for pt in m["ppv_curve_mc"]:
        ch = pt["check"]
        col = C[1] if pt["sp"] == 0.95 else C[2]
        ax.errorbar(pt["pi"], ch["p_hat"], yerr=[[ch["p_hat"] - ch["ci_lo"]], [ch["ci_hi"] - ch["p_hat"]]],
                    fmt="o", color="k", mfc=col, ms=5, capsize=3)
    ax.plot([], [], "o", color="k", label="MC, $10^6$ человек (95% CI)")
    ax.axhline(0.5, color="gray", lw=0.7, ls=":")
    ax.set_xlabel("распространённость π (лог. шкала)")
    ax.set_ylabel("PPV = P(болен | тест +)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Прогностическая ценность положительного результата, se = 0.95")
    ax.legend(fontsize=8, loc="upper left")
    savefig(fig, "fig04_ppv.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig05
def fig_sequential():
    s = load("medical")["sequential"]
    rows = s["rows"]
    k = np.array([r["k"] for r in rows])
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.plot(k, [fr(r["post_independent"]) for r in rows], "o-", color=C[0], lw=2,
            label="ошибки условно независимы (точно)")
    ax.plot(k, [fr(r["post_correlated"]) for r in rows], "s-", color=C[1], lw=2,
            label="ошибки коррелированы через скрытый фактор (точно)")
    for r in rows[1:]:
        for key, col in (("mc_independent", C[0]), ("mc_correlated", C[1])):
            ch = r[key]
            ax.errorbar(r["k"] + (0.06 if key == "mc_correlated" else -0.06), ch["p_hat"],
                        yerr=[[ch["p_hat"] - ch["ci_lo"]], [ch["ci_hi"] - ch["p_hat"]]],
                        fmt="x", color=col, ms=7, capsize=3)
    ax.plot([], [], "x", color="k", label="MC, $2\\cdot10^6$ человек (95% CI)")
    ax.set_xticks(k)
    ax.set_xlabel("число положительных тестов подряд $k$")
    ax.set_ylabel("P(болен | k положительных)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Повторные тесты: «наивное» умножение отношений правдоподобия\n"
                 "верно только при условной независимости ошибок", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="lower right")
    savefig(fig, "fig05_sequential.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig06
def fig_monty():
    mo = load("paradoxes")["monty"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    labs = ["ведущий знает\n(стандарт)", "ведущий не знает\n(случайно открыл козу)"]
    sw = [fr(mo["standard"]), fr(mo["ignorant_exact"])]
    mcs = [mo["by_q"]["0.5"]["check"]["p_hat"], mo["ignorant_check"]["p_hat"]]
    x = np.arange(2)
    ax.bar(x - 0.18, sw, 0.36, color=C[0], label="сменить дверь (точно)")
    ax.bar(x + 0.18, [1 - v for v in sw], 0.36, color=C[5], alpha=0.6, label="остаться (точно)")
    ax.plot(x - 0.18, mcs, "o", color=C[1], label="MC, $10^6$ игр")
    ax.set_xticks(x)
    ax.set_xticklabels(labs)
    ax.set_ylabel("P(выигрыш | открыта дверь 3, там коза)")
    ax.set_ylim(0, 0.85)
    ax.set_title("(a) Одно и то же наблюдение, разные механизмы")
    ax.legend(fontsize=8)
    ax = axes[1]
    q = np.linspace(0, 1, 200)
    ax.plot(q, 1 / (1 + q), color=C[0], lw=2, label="точно: $1/(1+q)$")
    for v in mo["by_q"].values():
        ch = v["check"]
        ax.errorbar(fr(v["q"]), ch["p_hat"], yerr=[[ch["p_hat"] - ch["ci_lo"]], [ch["ci_hi"] - ch["p_hat"]]],
                    fmt="o", color=C[1], ms=5, capsize=3)
    ax.plot([], [], "o", color=C[1], label="MC, $10^6$ игр (95% CI)")
    ax.axhline(0.5, color="gray", lw=0.7, ls=":")
    ax.set_xlabel("$q$ = P(ведущий открывает дверь 3 | выбор есть)")
    ax.set_ylabel("P(смена выигрывает | открыл 3)")
    ax.set_title("(b) Ведущий с предпочтением двери 3")
    ax.legend(fontsize=8)
    savefig(fig, "fig06_monty.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig07
def fig_prosecutor():
    p = load("paradoxes")["prosecutor"]
    lam = np.array(p["curve"]["lambda"])
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.semilogx(lam, p["curve"]["identified"], color=C[0], lw=2,
                label="подозреваемый найден другими уликами: $1/(1+\\lambda)$")
    ax.semilogx(lam, p["curve"]["trawl"], color=C[4], lw=2,
                label="найден поиском по базе: $(1-e^{-\\lambda})/\\lambda$")
    ax.axhline(fr(p["fallacy_answer"]), color=C[1], ls="--", lw=1.2, label="«ошибка прокурора»: $1-p$")
    for key, col in (("mc_identified_N1000", C[0]), ("mc_trawl_N1e6", C[4])):
        ch = p[key]
        ax.errorbar(1.0, ch["p_hat"], yerr=[[ch["p_hat"] - ch["ci_lo"]], [ch["ci_hi"] - ch["p_hat"]]],
                    fmt="o", color="k", mfc=col, ms=6, capsize=3)
    ax.plot([], [], "o", color="k", label="MC при $\\lambda = 1$ (95% CI)")
    ax.set_xlabel("$\\lambda = N p$ — ожидаемое число случайных совпадений в популяции")
    ax.set_ylabel("P(виновен | совпадение ДНК)")
    ax.set_ylim(0, 1.08)
    ax.set_title("Ошибка прокурора: P(совпадение | невиновен) ≠ P(невиновен | совпадение)", fontsize=10.5)
    ax.legend(fontsize=8, loc="lower left")
    savefig(fig, "fig07_prosecutor.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig08
def fig_simpson():
    s = load("paradoxes")["simpson"]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    groups = ["лёгкие", "тяжёлые", "все вместе"]
    xa = [fr(s["rate"]["A"]["mild"]), fr(s["rate"]["A"]["severe"]), fr(s["overall"]["A"])]
    xb = [fr(s["rate"]["B"]["mild"]), fr(s["rate"]["B"]["severe"]), fr(s["overall"]["B"])]
    na = [s["table"]["A"]["mild"][1], s["table"]["A"]["severe"][1], sum(v[1] for v in s["table"]["A"].values())]
    nb = [s["table"]["B"]["mild"][1], s["table"]["B"]["severe"][1], sum(v[1] for v in s["table"]["B"].values())]
    x = np.arange(3)
    ba = ax.bar(x - 0.18, xa, 0.36, color=C[0], label="лечение A")
    bb = ax.bar(x + 0.18, xb, 0.36, color=C[4], label="лечение B")
    for bars, ns, vals in ((ba, na, xa), (bb, nb, xb)):
        for rect, n, v in zip(bars, ns, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.3f}\n(n={n})", ha="center", fontsize=8)
    ax.axvline(1.5, color="gray", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("доля выздоровевших")
    ax.set_ylim(0, 1.12)
    ax.set_title("Парадокс Симпсона: A лучше в каждой группе, B лучше в сумме\n"
                 f"(A лечили в основном тяжёлых: доля тяжёлых {fr(s['share_severe']['A']):.0%} против "
                 f"{fr(s['share_severe']['B']):.0%})", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right")
    savefig(fig, "fig08_simpson.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig09
def fig_symbolic():
    sy = load("symbolic")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    x = np.linspace(0, 1, 500)
    c, a = sy["r4_c03"]["c"], sy["r4_c03"]["a"]
    ax.plot(x, 4 * x * (1 - x), color="k", lw=1.5, label="$f(x)=4x(1-x)$")
    ax.axhspan(0, c, color=C[0], alpha=0.12, label=f"$x_{{n+1}} < {c}$")
    ax.axvspan(0, a, color=C[1], alpha=0.25, label=f"прообраз: $[0,a]\\cup[1-a,1]$, a = {a:.4f}")
    ax.axvspan(1 - a, 1, color=C[1], alpha=0.25)
    ax.axvspan(0, c, ymin=0, ymax=0.04, color=C[3], alpha=0.9, label=f"$x_n < {c}$")
    ax.set_xlabel("$x_n$")
    ax.set_ylabel("$x_{n+1}$")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("(a) Совместное событие {$x_n<c$, $x_{n+1}<c$} = {$x_n \\leq a$}")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    ax = axes[1]
    cases = [("r = 4, порог 1/2", sy["r4_half"]["orbit"]), (f"r = 4, $x<{c}$", sy["r4_c03"]["orbit"]),
             ("r = 3.8, порог 1/2", sy["r38_half"]["orbit"])]
    xx = np.arange(3)
    w = 0.26
    ax.bar(xx - w, [v["P1"] for _, v in cases], w, color=C[5], alpha=0.7, label="$P(s=1)$")
    ax.bar(xx, [v["P1_given_1"] for _, v in cases], w, color=C[0], label="$P(s_{n+1}=1 \\mid s_n=1)$")
    ax.bar(xx + w, [v["P1_given_0"] for _, v in cases], w, color=C[4], label="$P(s_{n+1}=1 \\mid s_n=0)$")
    ax.set_xticks(xx)
    ax.set_xticklabels([n for n, _ in cases])
    ax.set_ylabel("вероятность (частота по орбите $10^7$)")
    ax.set_ylim(0, 1.12)
    ax.set_title("(b) Независимы символы ⇔ три столбца одной высоты")
    ax.legend(fontsize=8, loc="upper left")
    savefig(fig, "fig09_symbolic.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig10
def fig_naive_bayes():
    nb = load("naive_bayes")
    lv = nb["levels"]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], color="gray", lw=1, ls="--", label="идеальная калибровка")
    n = np.array([l_["n"] for l_ in lv])
    sz = 30 + 400 * n / n.max()
    ax.scatter([l_["p_true"] for l_ in lv], [l_["frac_pos"] for l_ in lv], s=sz, color=C[0], alpha=0.8,
               label=f"3 признака (= точный Байес): Brier {nb['brier_true']:.4f}")
    ax.scatter([l_["p_naive"] for l_ in lv], [l_["frac_pos"] for l_ in lv], s=sz, color=C[1], alpha=0.8,
               marker="s", label=f"каждый признак ×{nb['params']['m']}: Brier {nb['brier_naive']:.4f}")
    for l_ in lv:
        ax.annotate("", xy=(l_["p_naive"], l_["frac_pos"]), xytext=(l_["p_true"], l_["frac_pos"]),
                    arrowprops=dict(arrowstyle="->", color="#999", lw=0.8))
        ax.text(l_["p_true"], l_["frac_pos"] + 0.04, f"k={l_['k']}", ha="center", fontsize=8)
    ax.set_xlabel("предсказанная P(Y=1 | X)")
    ax.set_ylabel("наблюдаемая доля Y=1 ($10^6$ объектов)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_title(f"Наивный Байес с дублированными признаками:\nпереуверенность при том же AUC = {nb['auc_true']:.4f}",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper left", markerscale=0.45)
    savefig(fig, "fig10_naive_bayes.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_conditioning()
    fig_tree()
    fig_icons()
    fig_ppv()
    fig_sequential()
    fig_monty()
    fig_prosecutor()
    fig_simpson()
    fig_symbolic()
    fig_naive_bayes()
