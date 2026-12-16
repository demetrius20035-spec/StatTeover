"""plot_07_figures.py — все рисунки главы 07 (PNG, dpi=300).

Строятся по results/*.json и data/*.npz, которые пишут check_07_*.py, и по точным
формулам распределений (scipy.stats). Числа в тексте главы берутся только из results/*.json.
"""
import math

import numpy as np
from scipy import integrate, special, stats

from common import DATA, load, rng, savefig, setup_mpl

plt = setup_mpl()
C = ["#2a6fbb", "#d9534f", "#2ca02c", "#8e44ad", "#e69f00", "#555555"]


# ---------------------------------------------------------------- fig01
def fig_families():
    fam = {r["key"]: r for r in load("families")["families"]}
    H = np.load(f"{DATA}/families_hist.npz")
    N = load("families")["n_sample"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    specs = [("U", stats.uniform(2, 3), (1.5, 5.5), "U(2, 5)"),
             ("Exp", stats.expon(scale=2), (0, 14), "Exp(λ = 0.5)"),
             ("N", stats.norm(10, 2), (2, 18), "N(10, 2²)")]
    for ax, (key, d, xl, title) in zip(axes[0], specs):
        c, e = H[key + "_counts"], H[key + "_edges"]
        w = np.diff(e)
        ax.bar(e[:-1], c / (N * w), width=w, align="edge", color=C[0], alpha=0.35,
               label=f"гистограмма, n = 10⁶")
        x = np.linspace(*xl, 800)
        ax.plot(x, d.pdf(x), color=C[1], lw=2, label="плотность (формула)")
        r = fam[key]
        ax.set_title(f"{title}: {r['gof']} p = {r['gof_p']:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("плотность")
        ax.set_xlim(*xl)
        ax.set_ylim(0, d.pdf(np.linspace(*xl, 800)).max() * 1.35)
        ax.legend(fontsize=8, loc="upper right")
    for ax, (key, d, title) in zip(axes[1][:2], [("Bin", stats.binom(20, 0.3), "Bin(20, 0.3)"),
                                                ("Pois", stats.poisson(3.5), "Pois(3.5)")]):
        c = H[key + "_counts"]
        k = np.arange(len(c))
        ax.bar(k, c / N, color=C[0], alpha=0.35, label="частоты, n = 10⁶")
        kk = np.arange(0, 16)
        ax.plot(kk, d.pmf(kk), "o", color=C[1], ms=5, label="P(X = k) (формула)")
        ax.set_xlim(-0.7, 15.7)
        r = fam[key]
        ax.set_title(f"{title}: χ² p = {r['gof_p']:.2f}")
        ax.set_xlabel("k")
        ax.set_ylabel("вероятность")
        ax.legend(fontsize=8)
    ax = axes[1][2]
    kk = np.arange(0, 13)
    for n, col in [(5, C[2]), (10, C[3]), (50, C[4])]:
        ax.plot(kk, stats.binom.pmf(kk, n, 3.5 / n), "o-", color=col, ms=3, lw=1, label=f"Bin({n}, 3.5/{n})")
    ax.bar(kk, stats.poisson.pmf(kk, 3.5), color=C[0], alpha=0.3, label="Pois(3.5)")
    ax.set_title("Bin(n, λ/n) → Pois(λ)")
    ax.set_xlabel("k")
    ax.set_ylabel("вероятность")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig01_families.png")


# ---------------------------------------------------------------- fig02
def fig_limits():
    L = load("limits")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    for lam, col in [(1.0, C[0]), (3.0, C[1])]:
        r = [x for x in L["lecam"] if x["lam"] == lam]
        n = [x["n"] for x in r]
        ax.loglog(n, [x["tv"] for x in r], "o-", color=col, label=f"d_TV, λ = {lam:g}")
        ax.loglog(n, [x["bound"] for x in r], "--", color=col, label=f"граница λ²/n, λ = {lam:g}")
    ax.set_xlabel("n")
    ax.set_ylabel("расстояние по вариации")
    ax.set_title("Bin(n, λ/n) против Pois(λ): Ле Кам")
    ax.legend(fontsize=8)
    ax = axes[1]
    for p, col in [(0.5, C[0]), (0.1, C[1])]:
        r = [x for x in L["local_dml"] if x["p"] == p]
        ax.loglog([x["n"] for x in r], [x["max_rel_err"] for x in r], "o-", color=col,
                  label=f"p = {p}, наклон {L[f'local_slope_{p}']:.2f}")
    ax.set_xlabel("n")
    ax.set_ylabel("max |√(npq)·P(S = k)/φ(x_k) − 1|, |x_k| ≤ 3")
    ax.set_title("Локальная теорема Муавра–Лапласа")
    ax.legend(fontsize=8)
    ax = axes[2]
    g = L["galton"]
    k = np.arange(g["rows"] + 1)
    ax.bar(k, np.array(g["counts"]) / g["balls"], color=C[0], alpha=0.4, label=f"{g['balls']:,} шариков".replace(",", " "))
    ax.plot(k, np.array(g["expected"]) / g["balls"], "o", color=C[1], label="Bin(12, ½)")
    x = np.linspace(-0.5, 12.5, 400)
    ax.plot(x, stats.norm.pdf(x, 6, math.sqrt(3)), color=C[2], lw=2, label="N(6, 3)")
    ax.set_xlabel("номер ячейки (число отскоков вправо)")
    ax.set_ylabel("доля шариков")
    ax.set_title(f"Доска Гальтона, 12 рядов: χ² p = {g['chi2_p']:.2f}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig04_limits.png")


# ---------------------------------------------------------------- fig03
def fig_normal():
    Nn = load("normal")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    x = np.linspace(-4, 4, 800)
    ax.plot(x, stats.norm.pdf(x), color=C[0], lw=2)
    for k, alpha in [(3, 0.12), (2, 0.2), (1, 0.3)]:
        m = np.abs(x) <= k
        p = next(t for t in Nn["tails"] if t["k"] == k)["P_within"]
        ax.fill_between(x[m], stats.norm.pdf(x[m]), color=C[0], alpha=alpha, label=f"|z| ≤ {k}: {100 * p:.2f}%")
    ax.set_xlabel("z = (x − μ)/σ")
    ax.set_ylabel("φ(z)")
    ax.set_title("Правило 68–95–99.7")
    ax.legend(fontsize=8)
    ax = axes[1]
    x = np.linspace(0.5, 8, 400)
    ax.semilogy(x, special.ndtr(-x), color=C[0], lw=2, label="1 − Φ(x)")
    ax.semilogy(x, stats.norm.pdf(x) / x, "--", color=C[1], label="φ(x)/x (верхняя)")
    lo = stats.norm.pdf(x) * (1 / x - 1 / x**3)
    m = lo > 0
    ax.semilogy(x[m], lo[m], ":", color=C[2], lw=2, label="φ(x)(1/x − 1/x³) (нижняя)")
    ax.set_xlabel("x")
    ax.set_ylabel("вероятность (лог. шкала)")
    ax.set_title("Хвост нормального распределения и границы Миллса")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig02_normal.png")


# ---------------------------------------------------------------- fig04
def fig_clt():
    L = load("limits")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    z = np.linspace(-3.5, 3.5, 700)
    for k, col in [(1, C[1]), (2, C[4]), (3, C[2]), (12, C[3])]:
        sd = math.sqrt(k / 12)
        x = k / 2 + sd * z
        # плотность Ирвина–Холла: f(x) = 1/(k−1)! Σ_j (−1)^j C(k,j) (x − j)_+^{k−1}
        f = sum((-1) ** j * math.comb(k, j) * np.clip(x - j, 0, None) ** (k - 1) for j in range(k + 1)) / math.factorial(k - 1)
        if k == 1:
            f = ((x >= 0) & (x <= 1)).astype(float)
        ax.plot(z, f * sd, color=col, lw=1.5, label=f"сумма {k} равномерных")
    ax.plot(z, stats.norm.pdf(z), "k--", lw=1, label="N(0, 1)")
    ax.set_xlabel("стандартизованная сумма")
    ax.set_ylabel("плотность")
    ax.set_title("Суммы U(0,1) (Ирвин–Холл)")
    ax.legend(fontsize=8)
    ax = axes[1]
    for n, col in [(1, C[1]), (5, C[4]), (30, C[3])]:
        sd = 1 / math.sqrt(n)
        x = 1 + sd * z
        ax.plot(z, stats.gamma.pdf(x, n, scale=1 / n) * sd, color=col, lw=1.5, label=f"среднее {n} экспонент")
    ax.plot(z, stats.norm.pdf(z), "k--", lw=1, label="N(0, 1)")
    ax.set_ylim(0, 0.75)
    ax.set_xlabel("стандартизованное среднее")
    ax.set_ylabel("плотность")
    ax.set_title("Средние Exp(1): асимметрия 2/√n")
    ax.legend(fontsize=8)
    ax = axes[2]
    r = L["clt_exp"]
    ns = [x["n"] for x in r]
    ax.semilogx(ns, [x["sw_reject"] for x in r], "o-", color=C[0], label="доля отвержений SW (100 средних)")
    ax.semilogx(ns, [x["kolm"] * 10 for x in r], "s--", color=C[1], label="10 × расстояние Колмогорова до N")
    ax.axhline(0.05, color="k", ls=":", lw=1, label="уровень 0.05")
    ax.set_xlabel("n — число усредняемых экспонент")
    ax.set_ylabel("доля / расстояние")
    ax.set_title("Нормальность средних растёт с n")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig05_clt.png")


# ---------------------------------------------------------------- fig05
def fig_memoryless():
    S = load("sums")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    ax = axes[0]
    Rr = rng(97)
    t = np.cumsum(Rr.exponential(0.5, 30))
    t = t[t < 8]
    ax.step(np.concatenate([[0], t, [8]]), np.concatenate([[0], np.arange(1, len(t) + 1), [len(t)]]),
            where="post", color=C[0], lw=1.5, label="N(t)")
    ax.plot(t, np.zeros_like(t), "|", color=C[1], ms=12, mew=1.5, label="моменты событий")
    ax.plot([0, 8], [0, 16], "k--", lw=1, label="E N(t) = λt")
    ax.set_xlabel("время t")
    ax.set_ylabel("число событий")
    ax.set_title("Пуассоновский поток, λ = 2: интервалы ~ Exp(2)")
    ax.legend(fontsize=8)
    ax = axes[1]
    dists = {"Exp(1)": stats.expon(), "Weibull(2)": stats.weibull_min(2, scale=1 / math.gamma(1.5)),
             "Weibull(0.5)": stats.weibull_min(0.5, scale=1 / math.gamma(3.0)), "U(0,2)": stats.uniform(0, 2)}
    s_grid = np.concatenate([np.linspace(0, 0.1, 21), np.linspace(0.12, 1.95, 60)])
    for (name, d), col in zip(dists.items(), C):
        y = []
        for s in s_grid:
            sf = d.sf(s)
            y.append(integrate.quad(d.sf, s, d.support()[1], limit=200)[0] / sf if sf > 1e-12 else np.nan)
        ax.plot(s_grid, y, color=col, lw=2, label=name)
        row = next(r for r in S["mrl"] if r["name"] == name)
        pts = [(float(k), v) for k, v in row.items() if k in ("0.0", "0.5", "1.0", "1.5") and v is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=col, ms=5)
    ax.set_xlabel("уже прожито s")
    ax.set_ylabel("E[X − s | X > s]")
    ax.set_title("Средняя остаточная жизнь (все средние = 1)")
    ax.set_ylim(0, 3.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig03_memoryless.png")


# ---------------------------------------------------------------- fig06
def fig_qq():
    Q = np.load(f"{DATA}/qq_samples.npz")
    names = list(Q["names"])
    sw = load("normality")["qq_sw_p"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for i, (ax, name) in enumerate(zip(axes.ravel(), names)):
        x = np.sort(Q[f"s{i}"])
        n = len(x)
        if n > 5000:
            idx = np.unique(np.concatenate([np.linspace(0, n - 1, 2000).astype(int), np.arange(50), np.arange(n - 50, n)]))
        else:
            idx = np.arange(n)
        pp = (idx + 1 - 0.375) / (n + 0.25)                 # позиции Блома
        zq = stats.norm.ppf(pp)
        xs = (x - x.mean()) / x.std(ddof=1)
        ax.plot(zq, xs[idx], "o", ms=2.5, color=C[0], alpha=0.7)
        lim = max(abs(zq).max(), 3.5)
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=1)
        ax.set_title(f"{name}: SW p = {sw[name]:.2g}" + (" (по 5000)" if n > 5000 else ""))
        ax.set_xlabel("квантиль N(0, 1)")
        ax.set_ylabel("стандартизованная выборка")
    fig.tight_layout()
    savefig(fig, "fig06_qq.png")


# ---------------------------------------------------------------- fig07
def fig_tests():
    Nr = load("normality")
    P = np.load(f"{DATA}/pvalues_h0.npz")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    ax = axes[0]
    centers = (np.arange(20) + 0.5) / 20
    for (key, lab), col, off in zip([("SW", "Шапиро–Уилк"), ("JB", "Жарк–Бера"), ("KS_naive", "KS с оценёнными μ, σ")],
                                    C, (-0.015, 0, 0.015)):
        h = P[key] / P[key].sum() * 20
        ax.bar(centers + off, h, width=0.015, color=col, alpha=0.75, label=lab)
    ax.axhline(1, color="k", ls=":", lw=1)
    ax.set_xlabel("p-value")
    ax.set_ylabel("плотность")
    reps_txt = f"{Nr['size_reps']:,}".replace(",", " ")
    ax.set_title(f"p-value при H0, n = 50, {reps_txt} повторов")
    ax.legend(fontsize=8)
    ax = axes[1]
    alts = list(dict.fromkeys(r["alt"] for r in Nr["power"]))
    tests = ["SW", "K2", "JB", "AD", "Lilliefors"]
    labels = {"SW": "SW", "K2": "K² Д'Агостино", "JB": "JB", "AD": "AD", "Lilliefors": "Лиллиефорс"}
    w = 0.16
    for j, t in enumerate(tests):
        vals = [next(r for r in Nr["power"] if r["alt"] == a and r["n"] == 50)[t] for a in alts]
        ax.bar(np.arange(len(alts)) + (j - 2) * w, vals, width=w, color=C[j % len(C)], label=labels[t])
    ax.set_xticks(np.arange(len(alts)))
    ax.set_xticklabels(alts, fontsize=8)
    ax.set_ylabel("мощность при α = 0.05")
    ax.set_title("Мощность критериев нормальности, n = 50")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    savefig(fig, "fig07_tests.png")


# ---------------------------------------------------------------- fig08
def fig_inspection():
    E = load("examples")
    I = np.load(f"{DATA}/inspection.npz")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    ax = axes[0]
    bins = np.linspace(0, 80, 81)
    ax.hist(I["gaps"], bins=bins, density=True, histtype="step", color=C[0], lw=1.5, label="интервалы между автобусами")
    ax.hist(I["cover"], bins=bins, density=True, histtype="step", color=C[1], lw=1.5, label="интервал, в который попал пассажир")
    x = np.linspace(0, 80, 400)
    ax.plot(x, stats.expon.pdf(x, scale=10), "--", color=C[0], lw=1, label="Exp, среднее 10")
    ax.plot(x, stats.gamma.pdf(x, 2, scale=10), "--", color=C[1], lw=1, label="Gamma(2), среднее 20")
    ax.set_xlabel("минуты")
    ax.set_ylabel("плотность")
    ax.set_title("Пуассоновские автобусы: пассажир чаще попадает в длинные интервалы")
    ax.legend(fontsize=8)
    ax = axes[1]
    cv = np.linspace(0, 2.2, 50)
    ax.plot(cv, 10 * (1 + cv) / 2, color=C[0], lw=2, label="E W = m(1 + CV²)/2")
    for r in E["inspection"]:
        ax.plot(r["cv2"], r["wait_mc"], "o", color=C[1], ms=6)
        ax.annotate(r["name"], (r["cv2"], r["wait_mc"]), textcoords="offset points", xytext=(8, -4), fontsize=8)
    ax.set_xlabel("CV² интервалов (Var G / (E G)²)")
    ax.set_ylabel("среднее ожидание, мин")
    ax.set_title("Среднее ожидание при среднем интервале 10 мин")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig09_inspection.png")


# ---------------------------------------------------------------- fig09
def fig_poisson_data():
    E = load("examples")
    b = E["bortkiewicz"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    ax = axes[0]
    k = np.arange(len(b["counts"]))
    ax.bar(k - 0.2, b["counts"], width=0.4, color=C[0], label="наблюдено (корпус-лет)")
    ax.bar(k + 0.2, b["expected"], width=0.4, color=C[1], alpha=0.7, label=f"Pois({b['lam']:.2f}) × 200")
    ax.set_xticks(k)
    ax.set_xticklabels(["0", "1", "2", "3", "≥4"])
    ax.set_xlabel("погибших в корпусе за год")
    ax.set_ylabel("число корпус-лет")
    ax.set_title(f"Данные Борткевича: χ² p = {b['chi2_p']:.2f}, Var/E = {b['dispersion_index']:.3f}")
    ax.legend(fontsize=8)
    ax = axes[1]
    kk = np.arange(0, 9)
    ax.bar(kk - 0.2, stats.binom.pmf(kk, 100, 0.02), width=0.4, color=C[0], label="Bin(100, 0.02)")
    ax.bar(kk + 0.2, stats.poisson.pmf(kk, 2), width=0.4, color=C[2], alpha=0.8, label="Pois(2)")
    x = np.linspace(-1, 8.5, 400)
    ax.plot(x, stats.norm.pdf(x, 2, math.sqrt(1.96)), color=C[1], lw=2, label="N(2, 1.96)")
    ax.axvline(4.5, color="k", ls=":", lw=1)
    ax.set_xlabel("число бракованных в партии из 100")
    ax.set_ylabel("вероятность")
    ax.set_title("Контроль качества: нормальное приближение при np = 2 плохо")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig08_poisson_data.png")


# ---------------------------------------------------------------- fig10
def fig_chaos():
    Ch = load("chaos")
    D = np.load(f"{DATA}/chaos_clt.npz")
    Hh = np.load(f"{DATA}/chaos_hitting.npz")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    bins = np.linspace(-4.5, 4.5, 61)
    ax.hist(D["Z1"], bins=bins, density=True, histtype="step", color=C[0], lw=1.5, label="Σx, нормировка √(n/8)")
    ax.hist(D["Z2"], bins=bins, density=True, histtype="step", color=C[2], lw=1.5, label="Σx², нормировка √(9n/128)")
    ax.hist(D["Z2_naive"], bins=bins, density=True, histtype="step", color=C[1], lw=1.5,
            label="Σx², «как для независимых» √(17n/128)")
    z = np.linspace(-4.5, 4.5, 400)
    ax.plot(z, stats.norm.pdf(z), "k--", lw=1, label="N(0, 1)")
    ax.set_ylim(0, 0.72)
    ax.set_xlabel("нормированная сумма по орбите, n = 1000")
    ax.set_ylabel("плотность")
    ax.set_title(f"ЦПТ для логистического отображения ({Ch['birkhoff_clt']['M']:,} орбит)".replace(",", " "))
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    t = Hh["t"]
    labels = list(Hh["labels"])
    for i, (lab, col) in enumerate(zip(labels, [C[0], C[0], C[1], C[1]])):
        ls = "-" if "0.001" in lab else ":"
        ax.semilogy(t, np.clip(Hh[f"c{i}"], 1e-5, None), ls, color=col, lw=1.8, label=lab)
    ax.semilogy(t, np.exp(-t), "k--", lw=1, label="$e^{-t}$")
    ax.semilogy(t, np.exp(-t / 2), "k-.", lw=1, label="$e^{-t/2}$")
    ax.set_xlabel("t = τ·μ(A)")
    ax.set_ylabel("P(τ·μ(A) > t)")
    ax.set_title("Время попадания в малый отрезок A")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig10_chaos.png")


if __name__ == "__main__":
    fig_families()
    fig_limits()
    fig_normal()
    fig_clt()
    fig_memoryless()
    fig_qq()
    fig_tests()
    fig_inspection()
    fig_poisson_data()
    fig_chaos()
