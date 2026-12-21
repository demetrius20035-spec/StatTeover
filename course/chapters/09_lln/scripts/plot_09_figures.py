"""plot_09_figures.py — все рисунки главы 09 (dpi = 300) по проверенным данным из results/ и data/.

  fig01_modes     — контрпримеры: события 1/k, «пишущая машинка», n·1{U < 1/n};
  fig02_coins     — траектории X̄_n монеты; точечная вероятность против «хоть раз после N»; момент последнего выхода;
  fig03_heavy     — Pareto: степенное убывание, рост среднего при E X = ∞, s² без 4-го момента;
  fig04_gc        — эмпирическая функция распределения; D_n против n; DKW против точного;
  fig05_bounds    — точная P(|X̄ − p| ≥ ε) против Чебышёва, Хёффдинга, Чернова, Бернштейна; объёмы n(ε, δ);
  fig06_cramer    — функции скорости; −(1/n) ln P → I; казино: точная вероятность против приближений;
  fig07_ergodic   — AR(1) против iid; неэргодический ряд; средние Биркгофа логистического отображения.
  fig08_gambler   — «закон средних»: |S_n − n/2| растёт, частота сходится; закон арксинуса; частота шестёрок;
  fig09_ml        — точное покрытие интервалов Хёффдинга и Вальда; лучшая из K бесполезных моделей;
"""
import math

import numpy as np
from scipy import special, stats

from common import DATA, load, rng, savefig, setup_mpl

plt = setup_mpl()
C = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
RI = rng(98)                                                     # только для иллюстраций (fig04, fig06a)

md = load("modes")
bd = load("bounds")
hv = load("heavy")
gc = load("gc")
ex = load("examples")
ml = load("ml")
er = load("ergodic")

# ---------- fig01 --------------------------------------------------------------------------------------
cp = np.load(f"{DATA}/coins_paths.npz")
grid, q, paths, last = cp["grid"], cp["q"], cp["paths"], cp["last_exit"]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
for p in paths:
    ax[0].semilogx(grid, p, color="0.6", lw=0.6)
ax[0].fill_between(grid, q[0], q[4], color=C[0], alpha=0.15, label="99% траекторий")
ax[0].fill_between(grid, q[1], q[3], color=C[0], alpha=0.3, label="90% траекторий")
ax[0].axhline(0.55, color=C[1], ls="--", lw=1)
ax[0].axhline(0.45, color=C[1], ls="--", lw=1, label="полоса 1/2 ± 0.05")
ax[0].set_ylim(0.2, 0.8)
ax[0].set_xlabel("n")
ax[0].set_ylabel(r"$\bar X_n$")
ax[0].set_title("Частота орла: 20 траекторий и квантили")
ax[0].legend(loc="upper right", fontsize=8)
rows = md["coins"]["rows"]
N = [r["N"] for r in rows]
ax[1].loglog(N, [max(r["pointwise"]["p_true"], 1e-9) for r in rows], "o-", color=C[0], label="точечная (точно)")
pos = [r for r in rows if r["sup_mc"] > 0]
ax[1].loglog([r["N"] for r in pos], [r["sup_mc"] for r in pos], "s-", color=C[1], label="хоть раз при m ≥ N (MC)")
ax[1].loglog(N, [r["sup_peeling"] for r in rows], "^--", color=C[2], label="граница (пилинг + Хёффдинг)")
ax[1].set_ylim(1e-8, 2)
ax[1].set_xlabel("N")
ax[1].set_ylabel("вероятность")
ax[1].set_title("По вероятности против «почти наверное»")
ax[1].legend(loc="lower left", fontsize=8)
ax[2].hist(last, bins=np.arange(0, 2200, 50), color=C[0], alpha=0.8)
ax[2].axvline(md["coins"]["last_exit_q90"], color=C[1], ls="--", label="90%-я квантиль")
ax[2].set_xlabel("последний момент m, когда |X̄_m − 1/2| > 0.05")
ax[2].set_ylabel("число траекторий")
ax[2].set_title("Когда траектория навсегда входит в полосу")
ax[2].legend()
fig.tight_layout()
savefig(fig, "fig02_coins.png")
plt.close(fig)

# ---------- fig02 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
for a, key, ttl in ((ax[0], "1/2", "p = 1/2, ε = 0.05"), (ax[1], "1/100", "p = 1/100, ε = 0.01")):
    t = bd["bern_bounds"][key]["rows"]
    n = [r["n"] for r in t]
    for nm, lab, col, st in (("exact", "точно", "k", "o-"), ("chebyshev", "Чебышёв", C[3], "--"),
                             ("hoeffding", "Хёффдинг", C[0], "-"), ("bernstein", "Бернштейн", C[2], "-."),
                             ("chernoff", "Чернов (KL)", C[1], ":")):
        a.loglog(n, [min(r[nm], 1.0) for r in t], st, color=col, lw=1.6, label=lab)
    a.set_ylim(1e-25 if key == "1/2" else 1e-20, 2)
    a.set_xlabel("n")
    a.set_ylabel(r"$P(|\bar X_n-p|\geq\varepsilon)$")
    a.set_title(ttl)
    a.legend(loc="lower left", fontsize=8)
sz = bd["sample_sizes"]["rows"]
lab = [f"ε={r['eps']}, δ={r['delta']}" for r in sz]
xx = np.arange(len(sz))
w = 0.2
for i, (nm, ttl, col) in enumerate((("n_exact", "точно", "k"), ("n_clt", "ЦПТ", C[4]), ("n_hoeffding", "Хёффдинг", C[0]),
                                     ("n_chebyshev", "Чебышёв", C[3]))):
    ax[2].bar(xx + (i - 1.5) * w, [r[nm] for r in sz], w, color=col, label=ttl)
ax[2].set_yscale("log")
ax[2].set_xticks(xx, lab, fontsize=8)
ax[2].set_ylabel("n")
ax[2].set_title("Объём выборки n(ε, δ), p = 1/2")
ax[2].legend(fontsize=8, ncol=2, loc="upper left")
ax[2].set_ylim(100, 3e6)
fig.tight_layout()
savefig(fig, "fig05_bounds.png")
plt.close(fig)

# ---------- fig03 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
xs = np.array(bd["rate_curves"]["bern_x"])
ax[0].plot(xs, bd["rate_curves"]["bern_I"], color=C[0], lw=2, label="Bern(1/2): KL(x‖1/2)")
xe = np.linspace(0.05, 3, 300)
ax[0].plot(xe, xe - 1 - np.log(xe), color=C[1], lw=2, label="Exp(1): x − 1 − ln x")
xn = np.linspace(-1.5, 1.5, 300)
ax[0].plot(xn, xn**2 / 2, color=C[2], lw=2, label="N(0,1): x²/2")
ax[0].set_ylim(0, 1.2)
ax[0].set_xlabel("x")
ax[0].set_ylabel("I(x)")
ax[0].set_title("Функции скорости Крамера")
ax[0].legend(fontsize=8)
for key, col, lab in (("bern", C[0], "Bern(1/2), x = 0.6"), ("exp", C[1], "Exp(1), x = 1.5"), ("norm", C[2], "N(0,1), x = 0.5")):
    c = bd["cramer"][key]
    nn = [r["n"] for r in c["rows"]]
    ax[1].semilogx(nn, [r["rate"] / c["I"] for r in c["rows"]], "o-", color=col, label=lab)
ax[1].axhline(1, color="k", lw=1)
ax[1].set_xlabel("n")
ax[1].set_ylabel(r"$-\frac{1}{n}\ln P(\bar X_n\geq x)\;/\;I(x)$")
ax[1].set_title("Скорость убывания → I(x)")
ax[1].legend(fontsize=8)
cr = ex["casino"]["rows"]
nn = [r["n"] for r in cr]
for nm, lab, col, st in (("log10_chernoff", "Чернов (граница)", C[1], "o--"),
                         ("log10_clt", "ЦПТ", C[4], "s:"), ("log10_br", "Бахадур–Рао", C[2], "^-.")):
    ax[2].loglog(nn, [10 ** (r[nm] - r["log10_exact"]) for r in cr], st, color=col, lw=1.6, label=lab)
ax[2].axhline(1, color="k", lw=1)
ax[2].set_xlabel("число ставок n")
ax[2].set_ylabel("приближение / точное")
ax[2].set_title("Рулетка: P(игрок в плюсе), отношения")
ax[2].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig06_cramer.png")
plt.close(fig)

# ---------- fig04 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
L = 4000
for i in range(15):
    ev = np.nonzero(RI.random(L) < 1 / np.arange(1, L + 1))[0] + 1
    ax[0].plot(ev, np.full(ev.size, i), "|", color=C[0], ms=7)
ax[0].set_xscale("log")
ax[0].set_xlabel("k")
ax[0].set_ylabel("траектория")
ax[0].set_title(r"События $A_k$, $P(A_k)=1/k$: не кончаются")
u = 0.37
nidx, vals = [], []
n = 0
for k in range(1, 21):
    for j in range(k):
        n += 1
        nidx.append(n)
        vals.append(1.0 if j / k <= u < (j + 1) / k else 0.0)
ax[1].step(nidx, vals, where="mid", color=C[1], lw=1)
ax[1].plot(nidx, [1 / k for k in range(1, 21) for _ in range(k)], color="k", lw=1.2, label="P(X_n = 1) = 1/k")
ax[1].set_xlabel("n")
ax[1].set_title(f"«Пишущая машинка», U = {u}")
ax[1].legend(loc="upper right", fontsize=8)
nn = np.arange(1, 201)
for uu, col in ((0.013, C[0]), (0.031, C[1]), (0.07, C[2])):
    ax[2].plot(nn, nn * (uu < 1 / nn), color=col, lw=1.2, label=f"U = {uu}")
ax[2].axhline(1, color="k", ls="--", lw=1, label=r"$EY_n=1$")
ax[2].set_xlabel("n")
ax[2].set_ylabel(r"$Y_n=n\,\mathbf{1}\{U<1/n\}$")
ax[2].set_title("Сходится п.н., но не в среднем")
ax[2].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig01_modes.png")
plt.close(fig)

# ---------- fig05 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
r15 = hv["pareto15"]["rows"]
nn = np.array([r["n"] for r in r15])
ax[0].loglog(nn, [r["P_two"] for r in r15], "o-", color=C[0], label="P(|X̄ − 3| > 0.5), MC")
ax[0].loglog(nn, [r["P_up"] for r in r15], "s-", color=C[1], label="P(X̄ > 3.5), MC")
ax[0].loglog(nn, [r["jump"] for r in r15], "k--", label=r"«один скачок»: $\varepsilon^{-1.5}n^{-1/2}$")
bern_like = [2 * math.exp(-2 * n * 0.05**2) for n in nn]
ax[0].set_xlabel("n")
ax[0].set_ylabel("вероятность")
ax[0].set_title("Pareto(1.5): медленное степенное убывание")
ax[0].legend(fontsize=8)
r1 = hv["pareto1"]["rows"]
r08 = hv["pareto08"]["rows"]
ax[1].semilogx([r["n"] for r in r1], [r["med_ratio"] for r in r1], "o-", color=C[0], label=r"Pareto(1): медиана $\bar X_n/\ln n$")
ax[1].semilogx([r["n"] for r in r08], [r["med_scaled"] for r in r08], "s-", color=C[1], label=r"Pareto(0.8): медиана $\bar X_n/n^{1/4}$")
ax[1].axhline(1, color="k", lw=0.8)
ax[1].set_xlabel("n")
ax[1].set_title(r"$E X=\infty$: среднее уходит в бесконечность")
ax[1].legend(fontsize=8)
for key, col, lab in (("exp", C[2], "Exp(1)"), ("pareto3", C[0], "Pareto(3)"), ("pareto2.5", C[1], "Pareto(2.5)")):
    rr = hv["s2"][key]["rows"]
    nn = np.array([r["n"] for r in rr]) * {"exp": 0.9, "pareto3": 1.0, "pareto2.5": 1.1}[key]
    med = np.array([r["q50"] for r in rr])
    ax[2].errorbar(nn, med, yerr=[med - [r["q05"] for r in rr], np.array([r["q95"] for r in rr]) - med],
                   fmt="o", color=col, capsize=4, label=lab)
ax[2].set_xscale("log")
ax[2].axhline(1, color="k", lw=0.8)
ax[2].set_xlabel("n")
ax[2].set_ylabel(r"$s^2/\sigma^2$: медиана и 5–95%")
ax[2].set_title(r"$s^2$ состоятельна и без $EX^4$, но медленно")
ax[2].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig03_heavy.png")
plt.close(fig)

# ---------- fig06 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
xg = np.linspace(-3.5, 3.5, 400)
ax[0].plot(xg, stats.norm.cdf(xg), "k-", lw=2, label="F = Φ")
for n, col in ((20, C[1]), (200, C[3]), (2000, C[0])):
    s = np.sort(RI.standard_normal(n))
    ax[0].step(np.concatenate([[-3.5], s, [3.5]]), np.concatenate([[0], np.arange(1, n + 1) / n, [1]]),
               where="post", color=col, lw=1.1, label=f"$F_n$, n = {n}")
ax[0].set_xlabel("x")
ax[0].set_title("Эмпирическая функция распределения")
ax[0].legend(fontsize=8)
for key, col, mk, lab in (("unif", C[0], "o", "U(0,1)"), ("exp", C[1], "s", "Exp(1)"), ("norm", C[2], "^", "N(0,1)")):
    rr = gc["gc"][key]
    ax[1].loglog([r["n"] for r in rr], [r["mean_D"] for r in rr], mk, color=col, ms=6, mfc="none", label=lab)
nn = np.array([10, 30, 100, 300, 1000, 3000, 10000])
ax[1].loglog(nn, [stats.kstwo.mean(int(n)) for n in nn], "k-", lw=1, label="точное E D_n (kstwo)")
ax[1].set_xlabel("n")
ax[1].set_ylabel(r"$E\,D_n$")
ax[1].set_title("Свобода от распределения: одна кривая")
ax[1].legend(fontsize=8)
ng = np.unique(np.round(np.logspace(1, 4, 25)).astype(int))
for eps, col in ((0.02, C[2]), (0.05, C[0]), (0.1, C[1])):
    ratio = [stats.kstwo.sf(eps, int(n)) / (2 * math.exp(-2 * n * eps**2)) for n in ng]
    ax[2].semilogx(ng, ratio, "o-", ms=3, color=col, label=f"ε = {eps}")
ax[2].axhline(1, color="k", lw=1)
ax[2].set_ylim(0, 1.05)
ax[2].set_xlabel("n")
ax[2].set_ylabel(r"$P(D_n>\varepsilon)\;/\;2e^{-2n\varepsilon^2}$")
ax[2].legend(fontsize=8, loc="lower right")
ax[2].set_title("Точная вероятность / граница DKW")
ax[2].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig04_gc.png")
plt.close(fig)

# ---------- fig07 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
g = ex["gambler"]["abs_dev"]
nn = [r["n"] for r in g]
ax[0].loglog(nn, [r["E_abs_dev"] for r in g], "o-", color=C[1], label=r"$E|S_n-n/2|$ (растёт)")
ax[0].loglog(nn, [r["E_abs_freq_dev"] for r in g], "s-", color=C[0], label=r"$E|S_n/n-1/2|$ (убывает)")
ax[0].loglog(nn, [r["asym"] for r in g], "k:", lw=1, label=r"$\sqrt{n/(2\pi)}$")
ax[0].set_xlabel("n")
ax[0].set_title("«Закон средних» ничего не выравнивает")
ax[0].legend(fontsize=8)
above = np.load(f"{DATA}/arcsine_above.npy") / ex["arcsine"]["steps"]
ax[1].hist(above, bins=np.linspace(0, 1, 26), density=True, color=C[0], alpha=0.6, label="MC, 2m = 1000")
tt = np.linspace(0.005, 0.995, 400)
ax[1].plot(tt, 1 / (math.pi * np.sqrt(tt * (1 - tt))), "k-", lw=1.5, label="арксинус")
ax[1].set_ylim(0, 4)
ax[1].set_xlabel("доля времени, когда орлов больше")
ax[1].set_ylabel("плотность")
ax[1].set_title("Закон арксинуса")
ax[1].legend(fontsize=8)
fr = np.load(f"{DATA}/die_freq.npy")
nn = np.arange(1, fr.size + 1)
ax[2].semilogx(nn, fr, color=C[0], lw=0.8, label="частота шестёрок")
ax[2].axhline(1 / 6, color="k", lw=1)
ax[2].fill_between(nn, 1 / 6 - 0.01, 1 / 6 + 0.01, color=C[1], alpha=0.15, label="1/6 ± 0.01")
ax[2].axvline(ex["die"]["n_exact"], color=C[2], ls="--", label=f"n = {ex['die']['n_exact']} (точно, δ = 0.05)")
ax[2].set_ylim(0, 0.4)
ax[2].set_xlabel("n бросков")
ax[2].set_title("Частота шестёрок")
ax[2].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig08_gambler.png")
plt.close(fig)

# ---------- fig08 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
n = 100
k = np.arange(n + 1)
ph = k / n
hh = math.sqrt(math.log(2 / 0.05) / (2 * n))
hw = stats.norm.isf(0.025) * np.sqrt(ph * (1 - ph) / n)
ps = np.linspace(0.5, 0.995, 400)
ch_ = [stats.binom.pmf(k, n, p)[np.abs(ph - p) <= hh].sum() for p in ps]
cw_ = [stats.binom.pmf(k, n, p)[np.abs(ph - p) <= hw].sum() for p in ps]
ax[0].plot(ps, ch_, color=C[0], lw=1.2, label=f"Хёффдинг: ±{hh:.3f}")
ax[0].plot(ps, cw_, color=C[1], lw=1.0, label="Вальд")
ax[0].axhline(0.95, color="k", ls="--", lw=1)
ax[0].set_ylim(0.3, 1.01)
ax[0].set_xlabel("истинная accuracy p")
ax[0].set_ylabel("точное покрытие")
ax[0].set_title("Тест из n = 100 объектов, δ = 0.05")
ax[0].legend(fontsize=8, loc="lower left")
mx = ml["max_of_K"]["rows"]
KK = [r["K"] for r in mx]
ax[1].semilogx(KK, [0.5 + r["q95_excess"] for r in mx], "o-", color="k", label="95%-я квантиль max p̂ (точно)")
ax[1].semilogx(KK, [r["E_max_acc"] for r in mx], "s-", color=C[0], label="E max p̂ (точно)")
ax[1].semilogx(KK, [0.5 + r["union_excess"] for r in mx], "--", color=C[1], label="граница объединения")
ax[1].axhline(0.5, color="0.5", lw=1)
ax[1].set_xlabel("число проверенных моделей K")
ax[1].set_ylabel("accuracy лучшей на тесте")
ax[1].set_title("Все модели угадывают (p = 0.5), тест n = 1000")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig09_ml.png")
plt.close(fig)

# ---------- fig09 --------------------------------------------------------------------------------------
ep = np.load(f"{DATA}/ergodic_paths.npz")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
nn = np.arange(1, ep["ar_means"].shape[1] + 1)
for i in range(5):
    ax[0].semilogx(nn, ep["ar_means"][i], color=C[0], lw=0.8, alpha=0.8)
g0 = er["ar1"]["gamma0"]
vv = np.array([g0 / n**2 * (n + 2 * np.sum((n - np.arange(1, n)) * 0.9 ** np.arange(1, n))) for n in nn[::10]])
ax[0].fill_between(nn[::10], -2 * np.sqrt(vv), 2 * np.sqrt(vv), color=C[0], alpha=0.15, label="±2 sd, AR(1) φ = 0.9")
ax[0].plot(nn, 2 * np.sqrt(g0 / nn), "k--", lw=1, label="±2 sd, если бы iid")
ax[0].plot(nn, -2 * np.sqrt(g0 / nn), "k--", lw=1)
ax[0].set_ylim(-3, 3)
ax[0].set_xlabel("n")
ax[0].set_ylabel(r"$\bar X_n$")
ax[0].set_title("AR(1): медленнее, но сходится")
ax[0].legend(fontsize=8)
ne = er["nonergodic"]["rows"]
rw = er["random_walk"]["rows"]
ar = er["ar1"]["rows"]
ax[1].semilogx([r["n"] for r in ne], [r["P_exact"] for r in ne], "o-", color=C[1], label="Z + ε_t: P(|X̄| > 0.5)")
ax[1].semilogx([r["n"] for r in rw], [r["P_exact"] for r in rw], "s-", color=C[3], label="блуждание: P(|X̄| > 1)")
ax[1].semilogx([r["n"] for r in ar], [r["P_exact"] for r in ar], "^-", color=C[0], label="AR(1): P(|X̄| > 0.1)")
ax[1].semilogx([r["n"] for r in ar], [r["P_iid"] for r in ar], "^:", color=C[2], label="iid с той же дисперсией")
ax[1].set_ylim(0, 1.05)
ax[1].set_xlabel("n")
ax[1].set_ylabel("вероятность отклонения")
ax[1].set_title("Без эргодичности среднее не сходится")
ax[1].legend(fontsize=8)
lm = ep["logi_means"]
nn = np.arange(1, lm.shape[1] + 1)
for i in range(4):
    ax[2].semilogx(nn, lm[i], color=C[0], lw=0.8)
ax[2].axhline(0.5, color="k", lw=1, label="E x = 1/2 (мера arcsin)")
ax[2].axhline(0.75, color=C[1], ls="--", lw=1, label="неподвижная точка 3/4")
ax[2].axhline(0.625, color=C[2], ls="--", lw=1, label="цикл периода 2: 5/8")
ax[2].set_ylim(0.2, 0.9)
ax[2].set_xlabel("n")
ax[2].set_ylabel("среднее по времени x")
ax[2].set_title("Логистическое отображение (точные орбиты)")
ax[2].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig07_ergodic.png")
plt.close(fig)
