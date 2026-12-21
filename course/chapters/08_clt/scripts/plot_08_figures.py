"""plot_08_figures.py — все рисунки главы 08 (dpi = 300) по проверенным данным из results/ и data/.

Рисунки пронумерованы в порядке появления в тексте:
  fig01_theory      — Лемма 8.2 (сглаженный индикатор), доминирующее слагаемое, взвешенные суммы;
  fig02_clt_hist    — стандартизованные средние пяти распределений при n = 1, 5, 30;
  fig03_qq          — QQ-графики средних LogN(0,1) при n = 1, 5, 30, 300 + Шапиро–Уилк;
  fig04_rates       — расстояние Колмогорова против n; поправка Эджворта;
  fig05_coverage    — покрытие t-интервала; асимметрия промахов;
  fig06_heavy       — скользящие средние при тяжёлых хвостах; межквартильный размах против n;
  fig07_delta       — дельта-метод для 1/X̄; стабилизация дисперсии arcsin√p̂;
  fig08_examples    — кости, рулетка, интервал Вальда;
  fig09_ar1         — AR(1): траектория и покрытие интервалов;
  fig10_chaos       — показатель Ляпунова: косая палатка и логистическое отображение.
"""
import math

import numpy as np
from scipy import special, stats

from common import DATA, load, rng, savefig, setup_mpl

plt = setup_mpl()
C = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
zz = np.linspace(-4, 4, 400)

th = load("theory")
rt = load("rates")
mc = load("clt_mc")
cv = load("coverage")
hv = load("heavy")
dl = load("delta")
ex = load("examples")
ch = load("chaos")

# ---------- fig01: теория -----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
x0, eps = 0.0, 0.5
y = np.linspace(-1, 1.5, 1001)
s = lambda u: 35 * u**4 - 84 * u**5 + 70 * u**6 - 20 * u**7
h = lambda yy, a: 1 - s(np.clip((yy - a) / eps, 0, 1))
ax[0].plot(y, (y <= x0).astype(float), "k-", lw=1.2, label=r"$\mathbf{1}\{y\leq x\}$")
ax[0].plot(y, h(y, x0), color=C[0], lw=2, label=r"$h$ (сдвиг $x$): верхняя")
ax[0].plot(y, h(y, x0 - eps), color=C[1], lw=2, label=r"$h$ (сдвиг $x-\varepsilon$): нижняя")
ax[0].set_xlabel("y  (x = 0, ε = 0.5)")
ax[0].set_ylabel("значение функции")
ax[0].set_title("Лемма 8.2: сглаживание индикатора")
ax[0].legend(loc="center right", fontsize=8)
w1 = th["dominant"]["w1"]
pdf_mix = 0.5 * stats.norm.pdf(zz, math.sqrt(w1), math.sqrt(1 - w1)) + 0.5 * stats.norm.pdf(zz, -math.sqrt(w1), math.sqrt(1 - w1))
ax[1].plot(zz, pdf_mix, color=C[1], lw=2, label=f"предел: ½N(±√{w1}, {1 - w1:.1f})")
ax[1].plot(zz, stats.norm.pdf(zz), "k--", lw=1.2, label="N(0, 1)")
ax[1].set_xlabel("x")
ax[1].set_ylabel("плотность")
ax[1].set_title("Без Линдеберга: одно слагаемое доминирует")
ax[1].set_ylim(0, 0.62)
ax[1].legend(loc="upper center", fontsize=8, ncol=2)
for wname, col in (("1/k", C[1]), ("1/sqrt(k)", C[0])):
    rr = [r for r in th["weighted"] if r["weights"] == wname]
    ax[2].semilogx([r["N"] for r in rr], [r["exkurt"] for r in rr], "o-", color=col,
                   label=r"$c_k=1/k$" if wname == "1/k" else r"$c_k=1/\sqrt{k}$")
ax[2].axhline(0, color="k", lw=0.8)
ax[2].axhline(-0.8, color=C[1], ls=":", lw=1)
ax[2].set_xlabel("число слагаемых N")
ax[2].set_ylabel(r"эксцесс $\sum c_k R_k/\|c\|$")
ax[2].set_title("Взвешенные суммы (Следствие 8.3)")
ax[2].legend()
savefig(fig, "fig01_theory.png")
plt.close(fig)

# ---------- fig02: гистограммы средних ---------------------------------------------------------------
H = np.load(f"{DATA}/clt_hist.npz")
keys = list(H["keys"])
bins = H["bins"]
dists = ["Exp(1)", "U(0,1)", "Bern(0.1)", "LogN(0,1)", "Pareto(3)"]
fig, ax = plt.subplots(len(dists), 3, figsize=(11, 12), sharex=True)
for i, dname in enumerate(dists):
    for j, n in enumerate((1, 5, 30)):
        cnt = H[f"h{keys.index(f'{dname}|{n}')}"]
        wdt = bins[1] - bins[0]
        dens = cnt / (cnt.sum() * wdt)
        a = ax[i, j]
        a.bar(bins[:-1], dens, width=wdt, align="edge", color=C[0], alpha=0.6, label="10⁵ средних")
        a.plot(zz, stats.norm.pdf(zz), "r-", lw=1.5, label="N(0, 1)")
        r = mc["by"][f"{dname}@{n}"]
        a.set_title(f"{dname}, n = {n}: D̂ = {r['kolm_mc']:.3f}", fontsize=9)
        a.set_xlim(-4, 6)
        if j == 0:
            a.set_ylabel("плотность")
        if i == len(dists) - 1:
            a.set_xlabel(r"$\sqrt{n}(\bar X_n-\mu)/\sigma$")
        if i == 0 and j == 2:
            a.legend(fontsize=8)
        if dname == "Bern(0.1)" and n == 1:
            a.set_ylim(0, 1.5)
fig.tight_layout()
savefig(fig, "fig02_clt_hist.png")
plt.close(fig)

# ---------- fig03: QQ ---------------------------------------------------------------------------------
Q = np.load(f"{DATA}/clt_qq.npz")
qk = list(Q["keys"])
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
for j, n in enumerate((1, 5, 30, 300)):
    z = np.sort(Q[f"q{qk.index(f'LogN(0,1)|{n}')}"])
    m = len(z)
    pp = (np.arange(1, m + 1) - 0.375) / (m + 0.25)
    t = stats.norm.ppf(pp)
    r = mc["by"][f"LogN(0,1)@{n}"]
    ax[j].plot(t, z, ".", ms=2, color=C[0])
    ax[j].plot([-4, 4], [-4, 4], "r--", lw=1)
    ax[j].set_xlim(-4, 4)
    ax[j].set_ylim(-4, max(8, float(z.max()) * 0.6) if n < 30 else 6)
    ax[j].set_title(f"LogN(0,1), n = {n}\nSW отвергает: {100 * r['sw_reject']:.0f}% групп по 200", fontsize=9)
    ax[j].set_xlabel("квантиль N(0, 1)")
    if j == 0:
        ax[j].set_ylabel("стандартизованное среднее")
savefig(fig, "fig03_qq.png")
plt.close(fig)

# ---------- fig04: скорости -------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
e = rt["exp"]
ax[0].loglog([r["n"] for r in e], [r["D"] for r in e], "o-", color=C[0], label="Exp(1), точно")
u = rt["unif"]
ax[0].loglog([r["n"] for r in u], [r["D"] for r in u], "s-", color=C[2], label="U(0,1), точно")
for name, col, mk in (("Bern(0.1)", C[1], "^"), ("LogN(0,1)", C[3], "v"), ("Pareto(3)", C[4], "d")):
    rows = [mc["by"][f"{name}@{n}"] for n in (1, 2, 5, 10, 30, 100, 300, 1000)]
    lab = f"{name}, Монте-Карло" if name != "Bern(0.1)" else "Bern(0.1), точно"
    key = "kolm_exact" if name == "Bern(0.1)" else "kolm_mc"
    ax[0].loglog([r["n"] for r in rows], [r[key] for r in rows], mk + "-", color=col, label=lab, ms=4)
nn = np.array([1, 1e5])
ax[0].loglog(nn, rt["C_upper"] * rt["exp_rho"] / np.sqrt(nn), "k--", lw=1, label="граница Берри–Эссеена, Exp")
ax[0].axhline(mc["kolm_noise_floor"], color="gray", ls=":", lw=1)
ax[0].text(20, mc["kolm_noise_floor"] * 1.15, "шум MC (10⁵)", fontsize=8, color="gray")
ax[0].set_xlabel("n")
ax[0].set_ylabel(r"$\sup_x|F_n(x)-\Phi(x)|$")
ax[0].set_title("Расстояние Колмогорова до N(0, 1)")
ax[0].legend(fontsize=7.5, loc="lower left")
ax[0].set_ylim(1e-6, 1)
n = 10
xs = np.linspace(-3.5, 4.5, 800)
Fn = stats.gamma.cdf(n + xs * math.sqrt(n), n)
ed = -2 / (6 * math.sqrt(n)) * (xs**2 - 1) * stats.norm.pdf(xs)
ax[1].plot(xs, Fn - special.ndtr(xs), color=C[0], lw=2, label=r"$F_{10}(x)-\Phi(x)$ (точно)")
ax[1].plot(xs, ed, "r--", lw=1.5, label=r"$-\frac{\gamma_1}{6\sqrt{n}}(x^2-1)\varphi(x)$")
ax[1].plot(xs, Fn - special.ndtr(xs) - ed, color=C[2], lw=1.5, label="остаток после поправки")
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xlabel("x")
ax[1].set_ylabel("разность CDF")
ax[1].set_title("Средние 10 экспонент: поправка Эджворта")
ax[1].legend(fontsize=8)
savefig(fig, "fig04_rates.png")
plt.close(fig)

# ---------- fig05: покрытие -------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
NS = (5, 10, 30, 100, 300, 1000)
for i, d in enumerate(("N(0,1)", "U(0,1)", "Exp(1)", "LogN(0,1)", "Pareto(3)")):
    ax[0].semilogx(NS, [cv["by"][f"{d}@{n}"]["coverage"] for n in NS], "o-", color=C[i], label=d)
ax[0].semilogx(NS, [cv["by"][f"Exp(1)@{n}"]["coverage_known_sigma"] for n in NS], "o--", color=C[2], mfc="white",
               label="Exp(1), σ известна")
ax[0].axhline(0.95, color="k", lw=0.8)
ax[0].fill_between([4, 1200], 0.95 - 1.96 * cv["mc_se_095"], 0.95 + 1.96 * cv["mc_se_095"], color="gray", alpha=0.2)
ax[0].set_xlim(4, 1200)
ax[0].set_xlabel("n")
ax[0].set_ylabel("доля интервалов, накрывших μ")
ax[0].set_title("Покрытие t-интервала 95% (2·10⁴ повторов)")
ax[0].legend(fontsize=8)
w = 0.38
xi = np.arange(len(NS))
ax[1].bar(xi - w / 2, [cv["by"][f"LogN(0,1)@{n}"]["miss_mu_above"] for n in NS], w, color=C[1],
          label="μ правее интервала")
ax[1].bar(xi + w / 2, [cv["by"][f"LogN(0,1)@{n}"]["miss_mu_below"] for n in NS], w, color=C[0],
          label="μ левее интервала")
ax[1].axhline(0.025, color="k", ls="--", lw=1, label="номинал 0.025")
ax[1].set_xticks(xi, [str(n) for n in NS])
ax[1].set_xlabel("n")
ax[1].set_ylabel("доля промахов")
ax[1].set_title("LogN(0,1): промахи несимметричны")
ax[1].legend(fontsize=8)
savefig(fig, "fig05_coverage.png")
plt.close(fig)

# ---------- fig06: тяжёлые хвосты ---------------------------------------------------------------------------
P = np.load(f"{DATA}/heavy_paths.npz")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for i, name in enumerate(P["names"]):
    ax[0].semilogx(P["n"], P[f"p{i}"], color=C[i], lw=1.2, label=str(name))
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set_ylim(-3, 3)
ax[0].set_xlabel("n")
ax[0].set_ylabel(r"$\bar X_n-\mu$ (у Коши — $\bar X_n$)")
ax[0].set_title("Скользящее среднее одной траектории")
ax[0].legend(fontsize=8, loc="upper right")
pr = hv["pareto"]["rows"]
er = hv["exp_iqr"]["rows"]
ax[1].loglog([r["n"] for r in pr], [r["iqr"] for r in pr], "o-", color=C[2], label="Pareto(1.5)")
ax[1].loglog([r["n"] for r in er], [r["iqr"] for r in er], "s-", color=C[1], label="Exp(1)")
nn = np.array([10, 1e4])
ax[1].loglog(nn, pr[-1]["iqr"] * (nn / 1e4) ** (-1 / 3), "k:", lw=1, label=r"$\propto n^{-1/3}$")
ax[1].loglog(nn, er[-1]["iqr"] * (nn / 1e4) ** (-1 / 2), "k--", lw=1, label=r"$\propto n^{-1/2}$")
cr = hv["cauchy"]
ax[1].loglog([r["n"] for r in cr if r["n"] >= 10], [r["iqr"] for r in cr if r["n"] >= 10], "^-", color=C[3],
             label="Коши (не убывает)")
ax[1].set_xlabel("n")
ax[1].set_ylabel(r"межквартильный размах $\bar X_n$")
ax[1].set_title("Скорость концентрации среднего")
ax[1].legend(fontsize=8)
savefig(fig, "fig06_heavy.png")
plt.close(fig)

# ---------- fig07: дельта-метод ------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
LAM = 2.0
for n, col in ((10, C[1]), (100, C[0])):
    lh = np.linspace(0.05, 6, 2000)
    # плотность λ̂ = 1/X̄, X̄ ~ Gamma(n, scale 1/(nλ)): f(λ̂) = g(1/λ̂)/λ̂²
    dens = stats.gamma.pdf(1 / lh, n, scale=1 / (n * LAM)) / lh**2
    ax[0].plot(lh, dens, color=col, lw=2, label=f"точная плотность, n = {n}")
    ax[0].plot(lh, stats.norm.pdf(lh, LAM, LAM / math.sqrt(n)), "--", color=col, lw=1.2,
               label=f"дельта-метод N(λ, λ²/n), n = {n}")
ax[0].axvline(LAM, color="k", lw=0.6)
ax[0].set_xlim(0, 5)
ax[0].set_xlabel(r"$\hat\lambda=1/\bar X$")
ax[0].set_ylabel("плотность")
ax[0].set_title("Оценка интенсивности Exp(λ = 2)")
ax[0].legend(fontsize=8)
for p, col in ((0.05, C[1]), (0.2, C[2]), (0.5, C[0])):
    rr = [r for r in dl["vst"] if r["p"] == p]
    ax[1].semilogx([r["n"] for r in rr], [r["n_var_arcsin"] for r in rr], "o-", color=col,
                   label=fr"$n\,\mathrm{{Var}}(\arcsin\sqrt{{\hat p}})$, p = {p}")
    ax[1].semilogx([20, 1000], [p * (1 - p)] * 2, ":", color=col, lw=1)
ax[1].axhline(0.25, color="k", lw=1, ls="--", label="1/4 (дельта-метод)")
ax[1].set_xlabel("n")
ax[1].set_ylabel("n · дисперсия")
ax[1].set_title("Стабилизация дисперсии (пунктир — n Var(p̂) = p(1−p))")
ax[1].legend(fontsize=8)
savefig(fig, "fig07_delta.png")
plt.close(fig)

# ---------- fig08: примеры -----------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
# кости n = 100: точное распределение
c = [1]
for _ in range(100):
    new = [0] * (len(c) + 6)
    for s_, w_ in enumerate(c):
        for k in range(1, 7):
            new[s_ + k] += w_
    c = new
tot = 6**100
sv = np.arange(100, 601)
pm = np.array([c[k] / tot for k in sv])
d = ex["dice"]["100"]
ax[0].bar(sv, pm, width=1, color=C[0], alpha=0.6, label="точно (свёртка)")
ax[0].plot(sv, stats.norm.pdf(sv, d["mu"], d["sd"]), "r-", lw=1.5, label="N(350, 291.7)")
ax[0].axvline(379.5, color="k", ls="--", lw=1)
ax[0].set_xlim(280, 420)
ax[0].set_xlabel("сумма очков 100 костей")
ax[0].set_ylabel("вероятность")
ax[0].set_title(f"P(S ≥ 380): точно {float(d['P_exact']['float']):.4f}, ЦПТ {d['P_cc']:.4f}")
ax[0].legend(fontsize=8)
rr = ex["roulette"]
ax[1].semilogx([r["n"] for r in rr[:4]], [r["P_ahead_exact"] for r in rr[:4]], "o-", color=C[0], label="точно (бином)")
ax[1].semilogx([r["n"] for r in rr[:4]], [r["P_ahead_clt"] for r in rr[:4]], "x--", color=C[1], label="ЦПТ")
ax[1].set_xlabel("число ставок n")
ax[1].set_ylabel("P(игрок в плюсе)")
ax[1].set_title("Рулетка, ставка на красное (p = 18/37)")
ax[1].legend(fontsize=8)
wd = [r for r in ex["wald"] if r["label"].startswith("accuracy")]
lab = [f"{r['p']}\nn={r['n']}" for r in wd]
ax[2].bar(range(len(wd)), [r["coverage"] for r in wd], color=C[2])
ax[2].axhline(0.95, color="k", ls="--", lw=1)
ax[2].set_xticks(range(len(wd)), lab, fontsize=8)
ax[2].set_ylim(0.5, 1)
ax[2].set_ylabel("точное покрытие")
ax[2].set_title("Интервал Вальда для accuracy модели")
savefig(fig, "fig08_examples.png")
plt.close(fig)

# ---------- fig09: AR(1) ---------------------------------------------------------------------------------------
RR = rng(98)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
T = 300
e_ = RR.exponential(1.0, T + 300) - 1
xa = np.zeros(T + 300)
for t in range(1, T + 300):
    xa[t] = 0.9 * xa[t - 1] + e_[t]
xa = xa[300:]
xi_ = RR.standard_normal(T) * math.sqrt(1 / (1 - 0.81))
ax[0].plot(xi_, color="gray", lw=0.8, label="i.i.d. с той же дисперсией")
ax[0].plot(xa, color=C[0], lw=1.2, label="AR(1), φ = 0.9")
ax[0].set_xlabel("t")
ax[0].set_ylabel(r"$X_t$")
ax[0].set_title("Иллюстрация (отдельный генератор)")
ax[0].legend(fontsize=8)
ar = [r for r in ex["ar1"] if r["n"] == 1000]
xi = np.arange(len(ar))
w = 0.27
ax[1].bar(xi - w, [r["cov_naive"] for r in ar], w, color=C[1], label="наивный t-интервал")
ax[1].bar(xi, [r["cov_batch"] for r in ar], w, color=C[2], label="групповые средние (20 групп)")
ax[1].bar(xi + w, [r["cov_oracle"]["p_hat"] if isinstance(r["cov_oracle"], dict) else r["cov_oracle"] for r in ar], w,
          color=C[0], label=r"известная $\sigma^2_{LR}$")
ax[1].axhline(0.95, color="k", ls="--", lw=1)
ax[1].set_xticks(xi, [f"φ = {r['phi']}" for r in ar])
ax[1].set_ylabel("покрытие (n = 1000, 10⁴ повторов)")
ax[1].set_title("Доверительный интервал для среднего AR(1)")
ax[1].set_ylim(0, 1.2)
ax[1].legend(fontsize=8, loc="upper center", ncol=3)
savefig(fig, "fig09_ar1.png")
plt.close(fig)

# ---------- fig10: хаос ----------------------------------------------------------------------------------------
L = np.load(f"{DATA}/chaos_lyap.npz")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
tz = L["tent_z"]
step = math.log((1 - ch["tent"]["p"]) / ch["tent"]["p"]) / (math.sqrt(1000) * ch["tent"]["sigma"])  # шаг решётки
tb = tz.min() - step / 2 + 2 * step * np.arange(int((tz.max() - tz.min()) / (2 * step)) + 2)
ax[0].hist(tz, bins=tb, density=True, color=C[0], alpha=0.6, label="10⁴ орбит, n = 1000")
ax[0].plot(zz, stats.norm.pdf(zz), "r-", lw=1.5, label="N(0, 1)")
ax[0].set_xlabel(r"$\sqrt{n}(\lambda_n-\lambda)/\sigma_\lambda$")
ax[0].set_ylabel("плотность")
ax[0].set_title("Косая палатка p = 0.3: ЦПТ, скорость 1/√n")
ax[0].legend(fontsize=8)
bins = np.linspace(-6, 6, 81)
ax[1].hist(L["log_dev"], bins=bins, density=True, color=C[2], alpha=0.6, label="точные орбиты, n = 1000")
ax[1].hist(L["ref"], bins=bins, density=True, histtype="step", color="k", lw=1.2, label="L′ − L (независимые)")
ax[1].plot(zz * 1.5, stats.norm.pdf(zz * 1.5, 0, ch["logistic"]["sd_limit"]), "r--", lw=1,
           label="N с той же дисперсией")
ax[1].set_xlabel(r"$n(\lambda_n-\ln 2)$")
ax[1].set_title("Логистическое: вырожденная ЦПТ, скорость 1/n")
ax[1].legend(fontsize=8)
tr = ch["tent"]["sd_rows"]
lr = ch["logistic"]["exact_rows"]
ax[2].loglog([r["n"] for r in tr], [r["sd"] for r in tr], "o-", color=C[0], label="палатка: σ/√n")
ax[2].loglog([r["n"] for r in lr], [r["sd_lam"] for r in lr], "s-", color=C[2], label="логистическое (точные орбиты)")
nn = np.array([10, 1e4])
ax[2].loglog(nn, ch["logistic"]["sd_limit"] / nn, "k:", lw=1, label=r"$\sqrt{\pi^2/6}/n$")
ax[2].set_xlabel("n")
ax[2].set_ylabel(r"sd$(\lambda_n)$")
ax[2].set_title("Разброс показателя Ляпунова")
ax[2].legend(fontsize=8)
savefig(fig, "fig10_chaos.png")
plt.close(fig)
