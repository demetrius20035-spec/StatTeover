"""plot_03_figures.py — все рисунки главы 03 (PNG, dpi=300).

Строятся по results/*.json и data/*.npz, которые пишут check_03_*.py.
"""
import math

import numpy as np
from matplotlib.patches import FancyBboxPatch

from common import DATA, load, savefig, setup_mpl

plt = setup_mpl()
C = ["#2a6fbb", "#d9534f", "#2ca02c", "#8e44ad", "#e69f00", "#555555"]


def fr(x):
    return x["float"] if isinstance(x, dict) else float(x)


# ---------------------------------------------------------------- fig01
def fig_schemes():
    L = load("formulas")["n3k2_lists"]
    t = load("formulas")["table_n5k3"]
    titles = {
        "ordered_with": ("упорядоченные,\nс возвращением", "nᵏ"),
        "ordered_without": ("упорядоченные,\nбез возвращения", "n!/(n−k)!"),
        "unordered_without": ("неупорядоченные,\nбез возвращения", "C(n,k)"),
        "unordered_with": ("неупорядоченные,\nс возвращением", "C(n+k−1,k)"),
    }
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.9))
    for ax, (key, (tt, fml)), col in zip(axes, titles.items(), C[:4]):
        words = L[key]
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 3)
        ax.set_aspect("equal")
        ax.axis("off")
        for i, w in enumerate(words):
            r, c = divmod(i, 3)
            ax.add_patch(FancyBboxPatch((c + 0.08, 2.08 - r), 0.84, 0.84, boxstyle="round,pad=0.02",
                                        fc=col, ec="white", alpha=0.85))
            ax.text(c + 0.5, 2.5 - r, w, ha="center", va="center", fontsize=15, color="white",
                    weight="bold", family="DejaVu Sans Mono")
        ax.set_title(f"{tt}\n{fml} = {len(words)} исходов\n(при n = 5, k = 3: {t[key]})", fontsize=10)
    fig.suptitle("Четыре схемы выбора k = 2 элементов из множества {a, b, c} (n = 3)", y=1.04)
    savefig(fig, "fig01_schemes.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig02
def fig_pascal():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    N = 10
    for n in range(N + 1):
        for k in range(n + 1):
            v = math.comb(n, k)
            x = k - n / 2
            y = -n
            ax.add_patch(FancyBboxPatch((x - 0.45, y - 0.4), 0.9, 0.8, boxstyle="round,pad=0.02",
                                        fc=plt.cm.Blues(0.15 + 0.75 * math.log(v + 1) / math.log(253)),
                                        ec="white"))
            ax.text(x, y, str(v), ha="center", va="center", fontsize=7.5 if v >= 100 else 9,
                    color="white" if v >= 20 else "black")
    ax.annotate("", xy=(0, -6), xytext=(0, -6))
    ax.set_xlim(-N / 2 - 0.7, N / 2 + 0.7)
    ax.set_ylim(-N - 0.8, 0.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) Треугольник Паскаля, n = 0…10:\nкаждое число = сумма двух над ним (Th. 3.5b)")
    ax = axes[1]
    for n, col, ms in zip((10, 40, 160), C, (9, 6, 3)):
        k = np.arange(n + 1)
        p = np.array([math.comb(n, int(j)) for j in k], dtype=float) / 2.0 ** n
        z = (k - n / 2) / math.sqrt(n / 4)
        ax.plot(z, p * math.sqrt(n / 4), "o", ms=ms, color=col, alpha=0.8, label=f"C(n,k)/2ⁿ·√(n/4), n = {n}")
    zz = np.linspace(-4, 4, 400)
    ax.plot(zz, np.exp(-zz ** 2 / 2) / math.sqrt(2 * math.pi), "k--", lw=1.2, label="φ(z) — нормальная плотность (гл. 7, 8)")
    ax.set_xlim(-4, 4)
    ax.set_xlabel("z = (k − n/2) / √(n/4)")
    ax.set_ylabel("масштабированная доля")
    ax.set_title("(b) Строка треугольника, нормированная на сумму 2ⁿ")
    ax.legend(loc="upper right", fontsize=8)
    savefig(fig, "fig02_pascal.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig03
def fig_growth():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    n = np.arange(1, 31)
    lf = np.array([math.lgamma(k + 1) for k in n]) / math.log(10)
    ax.plot(n, 2 * np.log10(n), "-", color=C[5], label="n²")
    ax.plot(n, n * math.log10(2), "-", color=C[2], label="2ⁿ")
    ax.plot(n, lf, "-", color=C[0], lw=2.2, label="n!")
    ax.plot(n, n * np.log10(n), "-", color=C[1], label="nⁿ")
    ax.axhline(math.log10(7.9e9), color="#999", ls=":", lw=1)
    ax.text(1.5, math.log10(7.9e9) + 0.6, "≈ 8·10⁹ (порядок населения Земли, для масштаба)", fontsize=8, color="#666")
    ax.set_xlabel("n")
    ax.set_ylabel("log₁₀ значения")
    ax.set_title("(a) Скорость роста: n² ≪ 2ⁿ ≪ n! ≪ nⁿ")
    ax.legend()
    ax = axes[1]
    z = np.load(f"{DATA}/stirling.npz")
    nn = z["n"]
    ax.semilogx(nn, 12 * nn * z["rel_err"], "o", ms=3, color=C[0], label="12n·(n!/(√(2πn)(n/e)ⁿ) − 1), точно")
    ax.semilogx(nn, 12 * nn * np.expm1(1 / (12 * nn)), "-", color=C[1], label="12n·(e^(1/(12n)) − 1): верхняя граница Th. 3.10")
    ax.semilogx(nn, 12 * nn * np.expm1(1 / (12 * nn + 1)), "--", color=C[2],
                label="12n·(e^(1/(12n+1)) − 1): нижняя граница Th. 3.10")
    ax.axhline(1, color="k", lw=0.8, ls=":")
    ax.set_xlabel("n")
    ax.set_ylabel("относительная ошибка × 12n")
    ax.set_title("(b) Стирлинг занижает n! в ≈ (1 + 1/(12n)) раз")
    ax.legend(fontsize=8)
    savefig(fig, "fig03_growth.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig04
def fig_entropy():
    z = np.load(f"{DATA}/entropy_bound.npz")
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for key, col in zip(("n10", "n100", "n1000"), C):
        v = z[key]
        nn = len(v) - 1
        ax.plot(np.arange(nn + 1) / nn, v, "o" if nn <= 100 else "-", ms=3, color=col,
                label=f"(1/n)·log₂ C(n,k), n = {nn}")
    p = np.linspace(1e-6, 1 - 1e-6, 500)
    H = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    ax.plot(p, H, "k--", lw=1.4, label="H(p) = −p log₂p − (1−p) log₂(1−p)")
    ax.set_xlabel("p = k/n")
    ax.set_ylabel("бит на символ")
    ax.set_title("Число двоичных слов длины n с k единицами ≈ 2^(n·H(k/n)) (Утв. 3.12)")
    ax.legend(fontsize=8, loc="lower center")
    savefig(fig, "fig04_entropy.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig05
RU = {"straight_flush": "стрит-флеш", "four_of_a_kind": "каре", "full_house": "фулл-хаус",
      "flush": "флеш", "straight": "стрит", "three_of_a_kind": "тройка", "two_pair": "две пары",
      "one_pair": "одна пара", "high_card": "старшая карта"}


def fig_cards():
    d = load("cards")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    rows = d["poker"]["rows"]
    y = np.arange(len(rows))
    cnt = np.array([r["count_formula"] for r in rows])
    ax.barh(y, cnt, color=C[0], alpha=0.85)
    for yi, r in zip(y, rows):
        ax.text(r["count_formula"] * 1.15, yi, f"{r['count_formula']:,}".replace(",", " ")
                + f"  (1 из {r['one_in']:,.0f})".replace(",", " "), va="center", fontsize=8)
    ax.set_yticks(y, [RU[r["name"]] for r in rows])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(10, 3e8)
    ax.set_xlabel("число рук из 2 598 960 (лог. шкала)")
    ax.set_title("(a) Покер: формула = полный перебор")
    ax = axes[1]
    lr = d["lottery"]["rows"]
    k = [r["k"] for r in lr]
    p = [fr(r["prob"]) for r in lr]
    ax.bar(k, p, color=C[4], alpha=0.9)
    for kk, pp, r in zip(k, p, lr):
        ax.text(kk, pp * 1.4, f"1 из {r['one_in']:,.0f}".replace(",", " "), ha="center", fontsize=8, rotation=0)
    ax.set_yscale("log")
    ax.set_ylim(3e-8, 3)
    ax.set_xlabel("число угаданных номеров k")
    ax.set_ylabel("P(k) = C(6,k)·C(43,6−k)/C(49,6)")
    ax.set_title("(b) Лотерея «6 из 49»: формула = перебор 13 983 816 билетов")
    savefig(fig, "fig05_cards.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig06
def fig_walk():
    d = load("random_walk")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    P = np.load(f"{DATA}/walk_demo.npz")["paths"]
    for i, col in enumerate(C[:5]):
        ax.plot(np.r_[0, np.arange(1, P.shape[1] + 1)], np.r_[0, P[i]], color=col, lw=1.1)
    t = np.arange(0, 201)
    ax.fill_between(t, -np.sqrt(t), np.sqrt(t), color="#999", alpha=0.15, label="±√t")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("шаг t")
    ax.set_ylabel("S_t")
    ax.set_title("(a) Пять траекторий простого случайного блуждания")
    ax.legend(loc="upper left")
    ax = axes[1]
    z = np.load(f"{DATA}/return_prob.npz")
    n = z["n"]
    ax.loglog(n, z["exact"], "-", color=C[0], lw=2, label="C(2n,n)/4ⁿ (точно)")
    ax.loglog(n, 1 / np.sqrt(np.pi * n), "--", color=C[1], label="1/√(πn) (Стирлинг)")
    ax.fill_between(n, 1 / (2 * np.sqrt(n)), 1 / np.sqrt(3 * n + 1), color=C[2], alpha=0.2,
                    label="границы Утв. 3.11")
    for r in d["return_prob"]:
        c = r["check"]
        ax.errorbar(r["n"], c["p_hat"], yerr=[[c["p_hat"] - c["ci_lo"]], [c["ci_hi"] - c["p_hat"]]],
                    fmt="o", color="k", ms=5, capsize=3)
    ax.plot([], [], "ok", label="MC (95% CI)")
    ax.set_xlabel("n (момент 2n)")
    ax.set_ylabel("P(S₂ₙ = 0)")
    ax.set_title("(b) Вероятность вернуться в 0 в момент 2n")
    ax.legend(fontsize=8)
    savefig(fig, "fig07_walk.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig07
def fig_ordinal():
    d = load("ordinal")
    fig = plt.figure(figsize=(12, 4.8))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.25, 3.2], hspace=0.6, wspace=0.35)
    row3 = next(r for r in d["rows"] if r["series"] == "logistic" and r["d"] == 3)
    pats = row3["patterns_d3_argsort"]
    import itertools as it
    perms = list(it.permutations(range(3)))
    for i, perm in enumerate(perms):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        # значения окна, для которого argsort = perm: значение на позиции perm[r] имеет ранг r
        vals = np.empty(3)
        vals[list(perm)] = np.arange(3)
        cnt = pats["".join(map(str, perm))]
        forb = cnt == 0
        ax.plot(range(3), vals, "-o", color=C[1] if forb else C[0], lw=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylim(-0.5, 2.5)
        ax.set_xlim(-0.4, 2.4)
        ax.set_title(("ЗАПРЕЩЁН" if forb else f"{cnt / 1e6:.2f}·10⁶"), fontsize=8,
                     color=C[1] if forb else "k")
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("#bbb")
    fig.text(0.21, 0.99, "(a) 3! = 6 паттернов длины 3 и их число\nна орбите логистического отображения (N = 10⁷)",
             ha="center", va="top", fontsize=10)
    ax = fig.add_subplot(gs[:, 4])
    ds = sorted({r["d"] for r in d["rows"]})
    ax.semilogy(ds, [math.factorial(k) for k in ds], "k--", lw=1, label="d! (все перестановки)")
    for name, lab, col, mk in (("noise", "белый шум", C[5], "s"), ("ar1", "AR(1), φ = 0.9", C[2], "^"),
                               ("logistic", "логистическое, r = 4", C[1], "o")):
        ax.semilogy(ds, [r["observed"] for r in d["rows"] if r["series"] == name], mk + "-", color=col,
                    label=lab, ms=6, alpha=0.85)
    for r in d["rows"]:
        if r["series"] == "logistic":
            ax.annotate(str(r["observed"]), (r["d"], r["observed"]), textcoords="offset points",
                        xytext=(6, -10), fontsize=8, color=C[1])
    ax.set_xticks(ds)
    ax.set_xlabel("длина окна d")
    ax.set_ylabel("число наблюдённых паттернов")
    ax.set_title("(b) Хаос «использует» лишь малую долю из d! паттернов")
    ax.legend(fontsize=8)
    savefig(fig, "fig08_ordinal.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig08
def fig_permtest():
    d = load("permtest")
    z = np.load(f"{DATA}/permtest_null.npz")
    p0 = np.load(f"{DATA}/permtest_p0.npz")["p0"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    D = z["D"]
    obs = float(z["obs"])
    bins = np.linspace(D.min(), D.max(), 60)
    ax.hist(D, bins=bins, color="#bbb", edgecolor="white")
    ext = np.abs(D) >= abs(obs) - 1e-12
    ax.hist(D[ext], bins=bins, color=C[1], alpha=0.85, edgecolor="white", label="|разность| ≥ наблюдённой")
    ax.axvline(obs, color="k", lw=1.5)
    ax.axvline(-obs, color="k", lw=1.5, ls="--")
    ax.set_xlabel("разность средних B − A по разбиению")
    ax.set_ylabel("число разбиений")
    ns = f"{d['n_splits']:,}".replace(",", " ")
    ax.set_title(f"(a) Все C(16,8) = {ns} разбиений; p = {d['k_exact']}/{d['n_splits']} = {d['p_exact']:.4f}")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.hist(p0, bins=np.linspace(0, 1, 21), color=C[0], alpha=0.85, edgecolor="white", density=True)
    ax.axhline(1, color="k", ls="--", lw=1)
    ax.set_xlabel("точный p-value")
    ax.set_ylabel("плотность")
    ax.set_title(f"(b) p-value при H₀: {d['size']['NREP']} наборов данных — равномерно")
    savefig(fig, "fig09_permtest.png")
    plt.close(fig)


# ---------------------------------------------------------------- fig09
def fig_passwords():
    d = load("passwords")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    L = np.arange(1, 21)
    for s, lab, col in ((10, "цифры (10)", C[5]), (26, "строчные (26)", C[2]), (62, "a–z, A–Z, 0–9 (62)", C[0]),
                        (94, "печатные ASCII (94)", C[3])):
        ax.plot(L, L * math.log2(s), "-", color=col, label=lab)
    for r in d["passphrase"]["rows"]:
        ax.axhline(r["bits"], color=C[4], lw=0.8, ls=":")
        ax.text(20.3, r["bits"], f"{r['k']} слов", va="center", fontsize=8, color=C[4])
    G = d["passwords"]["G"]
    yr = math.log2(G * 365.25 * 24 * 3600)
    ax.axhline(yr, color=C[1], lw=1.2)
    ax.text(1, yr + 2, "перебор за 1 год при 10¹⁰ попыток/с (параметр модели)", color=C[1], fontsize=8)
    ax.set_xlim(1, 22)
    ax.set_xlabel("длина пароля L (символов)")
    ax.set_ylabel("log₂(sᴸ), бит")
    ax.set_title("Размер пространства паролей: L·log₂ s бит (Th. 3.2)")
    ax.legend(fontsize=8, loc="upper left")
    savefig(fig, "fig06_passwords.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_schemes()
    fig_pascal()
    fig_growth()
    fig_entropy()
    fig_cards()
    fig_walk()
    fig_ordinal()
    fig_permtest()
    fig_passwords()
