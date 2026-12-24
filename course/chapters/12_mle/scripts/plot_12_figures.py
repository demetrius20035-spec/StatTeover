"""plot_12_figures.py — рисунки главы 12 (dpi = 300) по данным из results/ и data/.

  fig01_likelihood  — правдоподобие: данные Борткевича (Вальд и отношение правдоподобия), сужение с ростом n;
  fig02_gibbs       — ожидаемое лог-правдоподобие и KL: максимум в истинном θ₀; выборочные кривые ℓ_n/n;
  fig03_asymptotic  — гамма: стандартизованная ОМП формы при n = 20, 100, 500; n·Var ОМП и метода моментов;
  fig04_wilks       — 2Δℓ против χ²; точное покрытие интервалов Вальда (λ и 1/λ) и отношения правдоподобия;
  fig05_nonregular  — U(0, θ): n(θ − M)/θ → Exp(1); Нейман–Скотт: σ̂² → σ²/2;
  fig06_misspec     — неверная модель: покрытие наивных и «сэндвич»-интервалов;
  fig07_poisson     — копыта и α-частицы: наблюдаемые и ожидаемые частоты;
  fig08_censoring   — цензурированные наработки: одна выборка и распределения оценок ресурса;
  fig09_em          — EM для смеси: подгонка, монотонность ℓ, неограниченность правдоподобия.
"""
import math

import numpy as np
from scipy import stats

from common import DATA, load, rng, savefig, setup_mpl

plt = setup_mpl()
C = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
R = rng(98)
th = load("theory")
asy = load("asymptotics")
ms = load("misspec")
ex = load("examples")
C95 = stats.chi2.ppf(0.95, 1)

# ---------- fig01 --------------------------------------------------------------------------------------
h = ex["horse"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
lam = np.linspace(0.4, 0.85, 400)
rel = h["S"] * np.log(lam / h["lam"]) - h["n"] * (lam - h["lam"])
quad = -0.5 * h["n"] / h["lam"] * (lam - h["lam"]) ** 2
ax[0].plot(lam, rel, color=C[0], lw=2, label=r"$\ell(\lambda)-\ell(\hat\lambda)$")
ax[0].plot(lam, quad, "--", color=C[1], label="квадратичное приближение (Вальд)")
ax[0].axhline(-C95 / 2, color="k", lw=0.8)
ax[0].text(0.405, -C95 / 2 + 0.1, r"$-\chi^2_{1;0.95}/2$", fontsize=8)
for (a, b), col, yy in ((h["lr"], C[0], -2.4), (h["wald"], C[1], -2.8)):
    ax[0].plot([a, b], [yy, yy], color=col, lw=3)
ax[0].text(h["lr"][1] + 0.01, -2.45, "LR", color=C[0], fontsize=8)
ax[0].text(h["wald"][1] + 0.01, -2.85, "Вальд", color=C[1], fontsize=8)
ax[0].set_ylim(-4, 0.3)
ax[0].set_xlabel("λ")
ax[0].set_title(f"Копыта: n = {h['n']}, S = {h['S']}, $\\hat\\lambda$ = {h['lam']:.2f}")
ax[0].legend(fontsize=8, loc="lower center")
lam0 = 2.0
ll = np.linspace(0.8, 4, 400)
for n, col in ((10, C[3]), (50, C[2]), (250, C[4])):
    x = R.exponential(1 / lam0, n)
    l = n * np.log(ll) - ll * x.sum()
    ax[1].plot(ll, (l - l.max()) / n, color=col, label=f"n = {n}: " + r"$\hat\lambda$" + f" = {1 / x.mean():.2f}")
ax[1].plot(ll, np.log(ll / lam0) - (ll - lam0) / lam0, "k--", lw=1, label=r"$-\mathrm{KL}(\lambda_0\Vert\lambda)$")
ax[1].axvline(lam0, color="k", lw=0.6)
ax[1].set_ylim(-0.6, 0.02)
ax[1].set_xlabel("λ")
ax[1].set_ylabel(r"$[\ell_n(\lambda)-\max\ell_n]/n$")
ax[1].set_title("Exp(λ₀ = 2): кривые ℓₙ/n сходятся к −KL")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig01_likelihood")

# ---------- fig02 --------------------------------------------------------------------------------------
g = th["gibbs"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.0))
ge = g["exponential"]
ax[0].plot(ge["grid"], ge["kl"], color=C[0], lw=2, label=r"KL(Exp(2) ‖ Exp(λ))")
gp = g["poisson"]
ax[0].plot(gp["grid"], gp["kl"], color=C[1], lw=2, label=r"KL(Poi(3) ‖ Poi(λ))")
ax[0].axvline(ge["lam0"], color=C[0], ls=":")
ax[0].axvline(gp["lam0"], color=C[1], ls=":")
ax[0].set_ylim(0, 1.5)
ax[0].set_xlabel("λ")
ax[0].set_title("Неравенство Гиббса: KL ≥ 0, ноль только в θ₀")
ax[0].legend(fontsize=8)
grid = np.array(ge["grid"])
E = np.array(ge["E_loglik"])
for n, col in ((20, C[3]), (200, C[2]), (2000, C[4])):
    for rep in range(5):
        x = R.exponential(1 / ge["lam0"], n)
        ax[1].plot(grid, np.log(grid) - grid * x.mean(), color=col, lw=0.8, alpha=0.7,
                   label=f"n = {n}" if rep == 0 else None)
ax[1].plot(grid, E, "k", lw=2, label=r"$\mathbb{E}\,\ln f(X;\lambda)$")
ax[1].axvline(ge["lam0"], color="k", ls=":")
ax[1].set_ylim(-2.5, 0.0)
ax[1].set_xlabel("λ")
ax[1].set_title(r"$\ell_n(\lambda)/n\to\mathbb{E}\ln f(X;\lambda)$ (по 5 выборок)")
ax[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
savefig(fig, "fig02_gibbs")

# ---------- fig03 --------------------------------------------------------------------------------------
gz = np.load(f"{DATA}/gamma_zk.npz")
ga = asy["gamma"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
zz = np.linspace(-4, 5, 300)
for (key, col), row in zip((("n20", C[3]), ("n100", C[2]), ("n500", C[4])), ga["rows"]):
    ax[0].hist(gz[key], bins=np.linspace(-4, 5, 91), density=True, histtype="step", lw=1.5, color=col,
               label=f"n = {row['n']}: асимметрия {row['z_skew']:.2f}")
ax[0].plot(zz, stats.norm.pdf(zz), "k--", label="N(0, 1)")
ax[0].set_xlabel(r"$(\hat k-k)\sqrt{n/(I^{-1})_{kk}}$")
ax[0].set_title("Gamma(k = 3, θ = 2): ОМП формы")
ax[0].legend(fontsize=8)
ns = [r_["n"] for r_ in ga["rows"]]
ax[1].semilogx(ns, [r_["ncov_kk"] for r_ in ga["rows"]], "o-", color=C[0], label=r"ОМП: $n\,\mathrm{Var}\,\hat k$ (MC)")
ax[1].semilogx(ns, [r_["nvar_mom"] for r_ in ga["rows"]], "s-", color=C[1], label=r"метод моментов: $n\,\mathrm{Var}\,\tilde k$ (MC)")
ax[1].axhline(ga["Iinv"][0][0], color=C[0], ls="--", label=f"$(I^{{-1}})_{{kk}}$ = {ga['Iinv'][0][0]:.2f}")
ax[1].axhline(ga["avar_mom_k"], color=C[1], ls="--", label=f"дельта-метод: 2k(k+1) = {ga['avar_mom_k']:.0f}")
ax[1].set_xticks(ns, [str(v) for v in ns])
ax[1].minorticks_off()
ax[1].set_xlabel("n")
ax[1].set_title(f"ARE метода моментов = {ga['are_mom_vs_mle']:.3f}")
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig03_asymptotic")

# ---------- fig04 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
we = np.sort(np.load(f"{DATA}/wilks_exp_n20.npy"))
wg = np.sort(np.load(f"{DATA}/wilks_gamma_n20.npy"))
xs = np.linspace(0, 10, 300)
ax[0].plot(we, np.arange(1, len(we) + 1) / len(we), color=C[0], lw=2, label="Exp, 1 параметр, n = 20")
ax[0].plot(xs, stats.chi2.cdf(xs, 1), "k--", lw=1, label=r"$\chi^2_1$")
ax[0].plot(wg, np.arange(1, len(wg) + 1) / len(wg), color=C[1], lw=2, label="Gamma, 2 параметра, n = 20")
ax[0].plot(xs, stats.chi2.cdf(xs, 2), "k:", lw=1, label=r"$\chi^2_2$")
ax[0].set_xlim(0, 10)
ax[0].set_xlabel(r"$2[\ell(\hat\theta)-\ell(\theta_0)]$")
ax[0].set_ylabel("функция распределения")
ax[0].set_title("Теорема Уилкса")
ax[0].legend(fontsize=8, loc="lower right")
cc = asy["exp_cover_curve"]
ax[1].semilogx(cc["n"], cc["wald"], color=C[0], label="Вальд для λ (= score)")
ax[1].semilogx(cc["n"], cc["wald_mean"], color=C[1], label="Вальд для 1/λ")
ax[1].semilogx(cc["n"], cc["lr"], color=C[2], label="отношение правдоподобия")
for r_ in asy["exponential"]["rows"]:
    for key, col in (("cover_wald", C[0]), ("cover_wald_mean", C[1]), ("cover_lr", C[2])):
        ax[1].plot(r_["n"], r_[key]["p_hat"], "x", color=col, ms=8)
ax[1].axhline(0.95, color="k", lw=0.8)
ax[1].set_xlabel("n")
ax[1].set_ylabel("точное покрытие (× — MC)")
ax[1].set_title("Exp(λ): 95%-е интервалы")
ax[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
savefig(fig, "fig04_wilks")

# ---------- fig05 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.0))
xx = np.linspace(0, 6, 400)
for n, col in ((3, C[3]), (10, C[2]), (50, C[4])):
    dens = np.where(xx < n, (1 - xx / n) ** (n - 1), 0)
    ax[0].plot(xx, dens, color=col, label=f"n = {n}")
ax[0].plot(xx, np.exp(-xx), "k--", label="Exp(1)")
ax[0].set_xlabel(r"$n(\theta-\hat\theta)/\theta$, $\hat\theta=\max X_i$")
ax[0].set_ylabel("плотность")
ax[0].set_title("U(0, θ): масштаб n, а не √n, и предел не нормальный")
ax[0].legend(fontsize=8)
nsr = ms["neyman_scott"]["rows"]
mm = [r_["m"] for r_ in nsr]
ax[1].semilogx(mm, [r_["mc_mean"] for r_ in nsr], "o-", color=C[1], label=r"ОМП $\hat\sigma^2$ (MC)")
ax[1].semilogx(mm, [r_["corrected_mean"] for r_ in nsr], "s-", color=C[2], label=r"$2\hat\sigma^2$ (MC)")
ax[1].axhline(1, color="k", ls="--", lw=1, label="σ² = 1")
ax[1].axhline(0.5, color=C[1], ls=":", lw=1, label="σ²/2")
ax[1].set_ylim(0, 1.3)
ax[1].set_xticks(mm, [str(v) for v in mm])
ax[1].minorticks_off()
ax[1].set_xlabel("число пар m (параметров m + 1)")
ax[1].set_title("Нейман–Скотт: ОМП несостоятельна")
ax[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
savefig(fig, "fig05_nonregular")

# ---------- fig06 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
cases = (("poisson_nb", "Пуассон для NB-данных:\nλ = среднее"), ("exp_gamma", "Exp для Gamma(2, 1):\nλ* = 1/E X"),
         ("normal_t5", "N(μ, σ²) для t₅:\nσ²* = 5/3"))
for a_, (key, title) in zip(ax, cases):
    rows = ms[key]["rows"]
    ns = [r_["n"] for r_ in rows]
    nv = [r_["cover_naive"]["p_hat"] if isinstance(r_["cover_naive"], dict) else r_["cover_naive"] for r_ in rows]
    sw = [r_["cover_sandwich"] for r_ in rows]
    pos = np.arange(len(ns))
    a_.bar(pos - 0.18, nv, 0.36, color=C[1], label="наивный 1/(nI)")
    a_.bar(pos + 0.18, sw, 0.36, color=C[2], label="сэндвич J⁻¹KJ⁻¹")
    a_.axhline(0.95, color="k", lw=0.8)
    a_.set_xticks(pos, [f"n = {v}" for v in ns])
    a_.set_ylim(0.5, 1.1)
    a_.set_title(title, fontsize=10)
ax[0].set_ylabel("покрытие 95%-го интервала")
ax[0].legend(fontsize=8, loc="upper left", ncol=2)
fig.tight_layout()
savefig(fig, "fig06_misspec")

# ---------- fig07 --------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.0))
for a_, key, title in ((ax[0], "horse", "Гибель от удара копытом"), (ax[1], "rutherford", "α-частицы за 7.5 с")):
    d = ex[key]
    k = np.arange(len(d["observed"]))
    a_.bar(k - 0.2, d["observed"], 0.4, color=C[0], label="наблюдено")
    a_.bar(k + 0.2, d["expected"], 0.4, color=C[3], label="Пуассон с ОМП")
    a_.set_xticks(k)
    a_.set_title(f"{title}: $\\hat\\lambda$ = {d['lam']:.3f}, χ² p = {d['pvalue']:.2f}")
    a_.set_xlabel("число событий" + (" (последний класс — «и больше»)" if key == "horse" else ""))
    a_.legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig07_poisson")

# ---------- fig08 --------------------------------------------------------------------------------------
cz = np.load(f"{DATA}/censor_one.npz")
cm = np.load(f"{DATA}/censor_mc.npz")
cen = ex["censoring"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
t = cz["t"]
T = float(cz["T"])
for i, ti in enumerate(t):
    if ti <= T:
        ax[0].plot([0, ti], [i, i], color=C[1], lw=1)
        ax[0].plot(ti, i, "x", color=C[1], ms=4)
    else:
        ax[0].plot([0, T], [i, i], color=C[0], lw=1)
        ax[0].plot(T, i, "o", mfc="none", color=C[0], ms=3)
ax[0].axvline(T, color="k", ls="--", lw=1)
ax[0].set_xlabel("часы")
ax[0].set_ylabel("прибор")
o = cen["one"]
ax[0].set_title(f"{o['d']} отказов (×), {cen['n'] - o['d']} цензурированы (○) в T = {T:.0f} ч")
bins = np.linspace(0, 2500, 101)
ax[1].hist(cm["mle_life"], bins=bins, density=True, alpha=0.55, color=C[2], label="ОМП: ΣT / d")
ax[1].hist(cm["naive_fail_life"], bins=bins, density=True, alpha=0.55, color=C[1], label="среднее только по отказам")
ax[1].hist(cm["naive_all_life"], bins=bins, density=True, alpha=0.55, color=C[0], label="цензурированные как отказы")
ax[1].axvline(cen["mean_life_true"], color="k", ls="--", label="истинный ресурс 1000 ч")
ax[1].set_xlabel("оценка среднего ресурса, ч")
ax[1].set_title(f"{cen['M']:,} повторов".replace(",", " "))
ax[1].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig08_censoring")

# ---------- fig09 --------------------------------------------------------------------------------------
mx = ex["mixture"]
x = np.load(f"{DATA}/mix_x.npy")
b = mx["best"]
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
xx = np.linspace(x.min() - 0.5, x.max() + 0.5, 400)
ax[0].hist(x, bins=40, density=True, color="0.8", label=f"данные, n = {mx['n']}")
comp = [w_ * stats.norm.pdf(xx, m_, s_) for w_, m_, s_ in zip(b["w"], b["m"], b["s"])]
ax[0].plot(xx, comp[0] + comp[1], color="k", lw=2, label="смесь (EM)")
ax[0].plot(xx, comp[0], color=C[0], ls="--", label="компоненты")
ax[0].plot(xx, comp[1], color=C[0], ls="--")
ax[0].set_title("Смесь 0.4·N(−1, 0.6²) + 0.6·N(2, 1)")
ax[0].legend(fontsize=8)
for i, r_ in enumerate(mx["runs"]):
    path = np.array(r_["loglik_path"])
    ax[1].semilogx(np.arange(1, len(path) + 1), path, color=C[i], lw=1.8 - 0.3 * i, label=f"старт {i + 1}")
ax[1].axhline(mx["best"]["loglik"], color="k", lw=0.6)
ax[1].set_ylim(mx["best"]["loglik"] - 120, mx["best"]["loglik"] + 8)
ax[1].set_xlabel("итерация EM (логарифмическая шкала)")
ax[1].set_ylabel(r"$\ell(\theta^{(t)})$")
ax[1].set_title("ℓ не убывает ни на одном шаге")
ax[1].legend(fontsize=8, loc="lower right")
sg = mx["singular"]
ax[2].plot([-math.log10(s_["sigma1"]) for s_ in sg], [s_["loglik"] for s_ in sg], "o-", color=C[1],
           label=r"компонента в точке $x_1$, вес 0.01")
ax[2].axhline(mx["best"]["loglik"], color="k", ls="--", label="локальный максимум EM")
ax[2].set_xlabel(r"$-\log_{10}\sigma_1$")
ax[2].set_ylabel("ℓ")
ax[2].set_title("Правдоподобие смеси не ограничено")
ax[2].legend(fontsize=8)
fig.tight_layout()
savefig(fig, "fig09_em")
print("figures done")
