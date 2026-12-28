"""check_14_multiple.py — множественные проверки, подглядывание, p-value и вероятность H0.

1. Групповая ошибка без поправок: 1-(1-α)^m; выбор лучшего из k коррелированных
   анализов («сад расходящихся тропок») — точный одномерный интеграл против Монте-Карло.
2. Процедуры Бонферрони, Холма (Th. 14.7), Хохберга, Бенджамини–Хохберга (Th. 14.8),
   Бенджамини–Иекутиели: FWER, FDR и мощность при независимости и при положительной
   корреляции; точные значения в «полностью нулевой» конфигурации.
3. Подглядывание (Утв. 14.10): размер при проверке после каждого наблюдения и при K
   равномерных просмотрах (многомерный нормальный интеграл против Монте-Карло);
   граница Покока (сверка с опубликованными значениями).
4. p-value и вероятность H0 (Утв. 14.9, Утв. 14.11): доля ложных среди значимых при
   разных априорных долях и мощностях; P(H0 | p ≈ 0.05); граница Селке–Байярри–Бергера.
"""
import math

import numpy as np
from scipy import integrate, optimize, stats

from common import SEED, mc_check, rng, save

R = rng(2)
ALPHA = 0.05
Z975 = stats.norm.ppf(1 - ALPHA / 2)
out = {"alpha": ALPHA}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True
        print("НАРУШЕНИЕ:", name)


# ===================================================================== 1. без поправок
fw = {"m": [1, 2, 5, 10, 20, 50, 100]}
fw["exact"] = [1 - (1 - ALPHA) ** m for m in fw["m"]]
M = 20000
U = R.random((M, 20))
fw["mc_m20"] = mc_check(int((U.min(1) <= ALPHA).sum()), M, 1 - (1 - ALPHA) ** 20)


def p_any_equicorr(k, rho, c=Z975):
    """P(max_j |Z_j| > c) для k равнокоррелированных N(0,1) с корреляцией rho >= 0."""
    if rho == 0:
        return 1 - (1 - 2 * stats.norm.sf(c)) ** k
    s, r = math.sqrt(rho), math.sqrt(1 - rho)
    f = lambda w: stats.norm.pdf(w) * (stats.norm.cdf((c - s * w) / r) - stats.norm.cdf((-c - s * w) / r)) ** k
    return 1 - integrate.quad(f, -12, 12, epsabs=1e-13, limit=200)[0]


fork = {"k": [1, 2, 5, 10, 20], "rho": [0.0, 0.5, 0.8]}
fork["table"] = {f"rho{int(r * 10)}": [p_any_equicorr(k, r) for k in fork["k"]] for r in fork["rho"]}
W = R.standard_normal((M, 1))
Zc = math.sqrt(0.5) * W + math.sqrt(0.5) * R.standard_normal((M, 5))
fork["mc_k5_rho05"] = mc_check(int((np.abs(Zc).max(1) > Z975).sum()), M, p_any_equicorr(5, 0.5))
out["fwer_naive"] = fw
out["forking"] = fork


# ===================================================================== 2. процедуры
def procedures(P, q=ALPHA):
    """Возвращает словарь масок отвержения (M×m) для шести процедур."""
    Mr, m = P.shape
    order = np.argsort(P, axis=1)
    Ps = np.take_along_axis(P, order, 1)
    i = np.arange(1, m + 1)
    res = {"naive": P <= q, "bonferroni": P <= q / m}
    # Холм: шаг вниз
    fail = Ps > q / (m - i + 1)
    first = np.where(fail.any(1), fail.argmax(1), m)
    holm = np.zeros_like(P, dtype=bool)
    np.put_along_axis(holm, order, i[None, :] <= first[:, None], 1)
    res["holm"] = holm

    def step_up(crit):
        ok = Ps <= crit
        kmax = np.where(ok.any(1), m - np.argmax(ok[:, ::-1], 1), 0)
        rej = np.zeros_like(P, dtype=bool)
        np.put_along_axis(rej, order, i[None, :] <= kmax[:, None], 1)
        return rej

    res["hochberg"] = step_up(q / (m - i + 1))
    res["bh"] = step_up(q * i / m)
    res["by"] = step_up(q * i / (m * np.sum(1.0 / i)))
    return res


def metrics(rej, null):
    V = (rej & null).sum(1)
    Rr = rej.sum(1)
    S = (rej & ~null).sum(1)
    fdp = V / np.maximum(Rr, 1)
    m1 = (~null).sum(1)
    return {
        "fwer": float((V >= 1).mean()), "fwer_k": int((V >= 1).sum()),
        "fdr_mc": float(fdp.mean()), "fdr_mc_se": float(fdp.std(ddof=1) / math.sqrt(len(fdp))),
        "power": float((S / np.maximum(m1, 1)).mean()) if m1.max() > 0 else 0.0,
        "mean_R": float(Rr.mean()),
    }


MP = 10000
m, m0, mu = 100, 80, 3.0
pr = {"m": m, "m0": m0, "mu": mu, "M": MP, "q": ALPHA}
null = np.zeros((MP, m), dtype=bool)
null[:, :m0] = True
shift = np.where(null, 0.0, mu)
for dep, rho in (("indep", 0.0), ("rho05", 0.5)):
    Zm = math.sqrt(rho) * R.standard_normal((MP, 1)) + math.sqrt(1 - rho) * R.standard_normal((MP, m)) + shift
    P = stats.norm.sf(Zm)
    rej = procedures(P)
    pr[dep] = {k: metrics(v, null) for k, v in rej.items()}
    if dep == "indep":
        from statsmodels.stats.multitest import multipletests
        agree = all(np.array_equal(rej[k][r], multipletests(P[r], alpha=ALPHA, method=mm)[0])
                    for r in range(300) for k, mm in (("bonferroni", "bonferroni"), ("holm", "holm"),
                                                      ("hochberg", "simes-hochberg"), ("bh", "fdr_bh"),
                                                      ("by", "fdr_by")))
        chk("statsmodels_agree", agree)
        pr["statsmodels_rows_compared"] = 300
pr["indep"]["bh"]["fdr_formula"] = ALPHA * m0 / m
pr["indep"]["by"]["fdr_bound"] = ALPHA * m0 / m
chk("holm_fwer_le", mc_check(pr["indep"]["holm"]["fwer_k"], MP, ALPHA)["ci_lo"] <= ALPHA)
chk("holm_fwer_le_rho", mc_check(pr["rho05"]["holm"]["fwer_k"], MP, ALPHA)["ci_lo"] <= ALPHA)
chk("bh_fdr_rho_le", pr["rho05"]["bh"]["fdr_mc"] - 2 * pr["rho05"]["bh"]["fdr_mc_se"] <= ALPHA * m0 / m)
chk("power_order", pr["indep"]["bh"]["power"] >= pr["indep"]["hochberg"]["power"]
    >= pr["indep"]["holm"]["power"] >= pr["indep"]["bonferroni"]["power"])

# все гипотезы нулевые: точные значения
Pn = R.random((MP, m))
rejn = procedures(Pn)
nulln = np.ones((MP, m), dtype=bool)
alln = {k: metrics(v, nulln) for k, v in rejn.items()}
bonf_exact = 1 - (1 - ALPHA / m) ** m
alln["exact"] = {"bonferroni": bonf_exact, "holm": bonf_exact, "bh": ALPHA}
alln["mc"] = {k: mc_check(alln[k]["fwer_k"], MP, alln["exact"][k]) for k in ("bonferroni", "holm", "bh")}
chk("holm_eq_bonf_any", np.array_equal(rejn["holm"].any(1), rejn["bonferroni"].any(1)))
pr["all_null"] = alln
out["procedures"] = pr

# ===================================================================== 3. подглядывание
sq = {}
NMAX, N0, MS, CH = 10000, 10, 20000, 1000
first = np.full(MS, np.inf)
for c in range(MS // CH):
    S = np.cumsum(R.standard_normal((CH, NMAX)), 1)
    nn = np.arange(1, NMAX + 1)
    hit = np.abs(S) / np.sqrt(nn) > Z975
    hit[:, : N0 - 1] = False
    f_ = np.where(hit.any(1), hit.argmax(1) + 1, np.inf)
    first[c * CH:(c + 1) * CH] = f_
sq["every"] = {"n0": N0, "M": MS, "rows": []}
for N in (10, 20, 50, 100, 1000, 10000):
    k_ = int((first <= N).sum())
    row = {"N": N, "size": k_ / MS}
    if N == N0:
        row["mc"] = mc_check(k_, MS, ALPHA)
    sq["every"]["rows"].append(row)
# длинный горизонт: просмотры на геометрической сетке (точно для гауссовского блуждания)
looks = np.unique(np.round(10 * 1.02 ** np.arange(0, 1200)).astype(np.int64))
looks = looks[looks <= 10 ** 9]
inc = np.diff(np.concatenate([[0], looks]))
ML = 20000
Sg = np.cumsum(R.standard_normal((ML, len(looks))) * np.sqrt(inc), 1)
hitg = np.abs(Sg) / np.sqrt(looks) > Z975
fg = np.where(hitg.any(1), looks[hitg.argmax(1)], np.inf)
sq["geometric"] = {"ratio": 1.02, "n_looks": int(len(looks)), "M": ML,
                   "rows": [{"N": int(N), "size": float((fg <= N).mean())} for N in (10 ** 3, 10 ** 5, 10 ** 7, 10 ** 9)]}

# K равномерных просмотров: точная рекурсия (свёртка плотности «ещё не остановились»
# с нормальным ядром на сетке, Симпсон, шаг 0.01) и сверка с многомерным нормальным интегралом
def _simpson_w(n, h):
    w = np.ones(n)
    w[1:-1:2], w[2:-1:2] = 4, 2
    return w * h / 3


def size_K(K, c, hh=0.01):
    """P(max_j |S_j|/sqrt(j) > c), j = 1..K, S_j — сумма j независимых N(0,1)."""
    prev = None
    for j in range(1, K + 1):
        b = c * math.sqrt(j)
        nh = max(int(math.ceil(b / hh)), 2)
        nh += nh % 2
        y = np.linspace(-b, b, 2 * nh + 1)
        if prev is None:
            f = stats.norm.pdf(y)
        else:
            x, fx, w = prev
            f = stats.norm.pdf(y[:, None] - x[None, :]) @ (fx * w)
        prev = (y, f, _simpson_w(len(y), y[1] - y[0]))
    y, f, w = prev
    return float(1 - f @ w)


def size_K_mvn(K, c):
    t = np.arange(1, K + 1) / K
    C = np.sqrt(np.minimum.outer(t, t) / np.maximum.outer(t, t))
    p_in = stats.multivariate_normal.cdf(np.full(K, c), mean=np.zeros(K), cov=C, lower_limit=np.full(K, -c),
                                         abseps=1e-6, releps=1e-6, maxpts=200000 * K,
                                         rng=np.random.default_rng([SEED, 50]))
    return float(1 - p_in)


def sim_K(K, c, Mk):
    inc_ = R.standard_normal((Mk, K))
    Sk = np.cumsum(inc_, 1) / np.sqrt(np.arange(1, K + 1))
    return int((np.abs(Sk) > c).any(1).sum())


MK = 40000
krows = []
for K in (1, 2, 3, 5, 10, 20):
    ex = size_K(K, Z975)
    krows.append({"K": K, "size": ex, "mc": mc_check(sim_K(K, Z975, MK), MK, ex),
                  "bonf_size": size_K(K, stats.norm.isf(ALPHA / (2 * K)))})
sq["K_looks"] = {"M": MK, "rows": krows,
                 "mvn_K5": size_K_mvn(5, Z975), "rec_K5_h002": size_K(5, Z975, 0.02),
                 "one_look_exact": float(2 * stats.norm.sf(Z975))}
chk("rec_vs_mvn", abs(sq["K_looks"]["mvn_K5"] - krows[3]["size"]) < 2e-5)
chk("rec_K1_exact", abs(krows[0]["size"] - ALPHA) < 1e-6)
pocock_pub = {"5": 2.413, "10": 2.555}
poc = {}
for K in (5, 10):
    cK = optimize.brentq(lambda c: size_K(K, c) - ALPHA, 1.9, 3.5, xtol=1e-6)
    poc[str(K)] = {"c": cK, "published": pocock_pub[str(K)], "nominal_p": float(2 * stats.norm.sf(cK)),
                   "mc": mc_check(sim_K(K, cK, MK), MK, ALPHA)}
    chk(f"pocock_{K}", abs(cK - pocock_pub[str(K)]) < 0.003)
sq["pocock"] = poc
out["sequential"] = sq

# ===================================================================== 4. p-value и P(H0)
bp = {}


def theta_for_power(pw):
    return optimize.brentq(lambda t: stats.norm.sf(Z975 - t) + stats.norm.cdf(-Z975 - t) - pw, 0, 10)


tab = []
for pi0 in (0.5, 0.8, 0.9):
    row = {"pi0": pi0}
    for pw in (0.2, 0.5, 0.8):
        row[f"pw{int(pw * 10)}"] = pi0 * ALPHA / (pi0 * ALPHA + (1 - pi0) * pw)
    tab.append(row)
bp["table"] = tab
NS = 10 ** 6
sim = {}
for pi0, pw in ((0.5, 0.8), (0.9, 0.5), (0.9, 0.2)):
    th = theta_for_power(pw)
    h0 = R.random(NS) < pi0
    Zs = R.standard_normal(NS) + np.where(h0, 0.0, th)
    p = 2 * stats.norm.sf(np.abs(Zs))
    sig = p <= ALPHA
    form = pi0 * ALPHA / (pi0 * ALPHA + (1 - pi0) * pw)
    win = (p > 0.04) & (p <= 0.05)
    p_win1 = (stats.norm.sf(stats.norm.isf(0.025) - th) + stats.norm.cdf(-stats.norm.isf(0.025) - th)
              - stats.norm.sf(stats.norm.isf(0.02) - th) - stats.norm.cdf(-stats.norm.isf(0.02) - th))
    form_win = pi0 * 0.01 / (pi0 * 0.01 + (1 - pi0) * p_win1)
    key = f"pi{int(pi0 * 10)}_pw{int(pw * 10)}"
    sim[key] = {"pi0": pi0, "power": pw, "theta": th,
                "h0_given_sig": mc_check(int((h0 & sig).sum()), int(sig.sum()), form),
                "h0_given_window": mc_check(int((h0 & win).sum()), int(win.sum()), form_win),
                "p_window_h1": float(p_win1)}
bp["sim"] = sim
sel = []
for p in (0.1, 0.05, 0.01, 0.005, 0.001):
    Bf = -math.e * p * math.log(p)
    opt = optimize.minimize_scalar(lambda xi: -xi * p ** (xi - 1), bounds=(1e-9, 1 - 1e-9), method="bounded",
                                   options={"xatol": 1e-12})
    sel.append({"p": p, "B_min": Bf, "B_numeric": 1 / (-opt.fun), "P_H0_min": 1 / (1 + 1 / Bf),
                "xi_star": -1 / math.log(p)})
    chk(f"sellke_{p}", abs(Bf - 1 / (-opt.fun)) < 1e-8)
bp["sellke"] = sel
# отношение плотностей p-value при H1 (мощность 0.8) к H0 в точке p = 0.05 и 0.005
th = theta_for_power(0.8)
lr = {}
for p in (0.05, 0.01, 0.005):
    z = stats.norm.isf(p / 2)
    lr[f"p{p}".replace(".", "")] = float((stats.norm.pdf(z - th) + stats.norm.pdf(z + th)) / (2 * stats.norm.pdf(z)))
bp["density_ratio_pw8"] = lr
bp["theta_pw8"] = th
out["bayes"] = bp

out["checked"] = checked
out["violations"] = viol
out["n_checked"] = len(checked)
out["n_violations"] = len(viol)
print(f"проверок {len(checked)}, нарушений {len(viol)}")
save("multiple", out)
