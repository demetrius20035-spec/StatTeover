"""check_14_examples.py — примеры 14.1–14.4.

14.1 Леди, пробующая чай (Фишер, 1935): гипергеометрический закон, точный критерий
     Фишера (сверка со scipy), мощность при модели «сигнал + шум», план 8 и 12 чашек;
     монета: 60 гербов из 100 — точный, нормальный, с поправкой на непрерывность, LR.
14.2 A/B-тест: объём выборки (формула и statsmodels), мощность Монте-Карло,
     подглядывание в A/A-тесте, граница Покока, «проклятие победителя».
14.3 Ряды и хаос: размер t-теста на AR(1) (наивный, Ньюи–Уэст, батч-средние, точный
     размер z-теста с известной дисперсией наблюдения); логистическое отображение —
     точные орбиты, линейный тест, тест знаков, χ²-тест на парах (x_t, x_{t+1}).
14.4 ML: отбор признаков (наивно, Бонферрони, Холм, BH; statsmodels) и «двойное
     погружение» — проверка на тех же данных, по которым отбирали, против разбиения.
"""
import math

import numpy as np
from scipy import integrate, stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from common import DATA, load, mc_check, rng, save

R = rng(4)
ALPHA = 0.05
Z975 = stats.norm.ppf(1 - ALPHA / 2)
out = {"alpha": ALPHA}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True
        print("НАРУШЕНИЕ:", name)


# ===================================================================== 14.1 чай и монета
tea = {}
pmf8 = stats.hypergeom.pmf(np.arange(5), 8, 4, 4)
tea["pmf8_x70"] = [round(v * 70) for v in pmf8]
tea["p4"] = float(pmf8[4])
tea["p3"] = float(pmf8[3:].sum())
tea["fisher_p"] = float(stats.fisher_exact([[4, 0], [0, 4]], alternative="greater").pvalue)
chk("tea_fisher", abs(tea["fisher_p"] - 1 / 70) < 1e-12)
pmf12 = stats.hypergeom.pmf(np.arange(7), 12, 6, 6)
tea["pmf12_x924"] = [round(v * 924) for v in pmf12]
tea["p12_6"] = float(pmf12[6])
tea["p12_5"] = float(pmf12[5:].sum())
tea["fisher12_p5"] = float(stats.fisher_exact([[5, 1], [1, 5]], alternative="greater").pvalue)
chk("tea12_fisher", abs(tea["fisher12_p5"] - 37 / 924) < 1e-12)


def power8(delta):
    """P(все 4 «молочные» чашки выше всех 4 «чайных»): сигналы N(delta,1) и N(0,1)."""
    f = lambda t: 4 * stats.norm.pdf(t) * stats.norm.cdf(t) ** 3 * stats.norm.sf(t - delta) ** 4
    return integrate.quad(f, -10, 10 + delta, epsabs=1e-13)[0]


MT = 20000
prow = []
for delta in (0.0, 1.0, 2.0, 3.0):
    s8 = R.standard_normal((MT, 8))
    s8[:, :4] += delta
    top8 = np.argsort(-s8, 1)[:, :4]
    k8 = (top8 < 4).sum(1)
    s12 = R.standard_normal((MT, 12))
    s12[:, :6] += delta
    top12 = np.argsort(-s12, 1)[:, :6]
    k12 = (top12 < 6).sum(1)
    row = {"delta": delta, "power8": power8(delta),
           "mc8": mc_check(int((k8 == 4).sum()), MT, power8(delta)),
           "power12_mc": float((k12 >= 5).mean()), "power12_all6_mc": float((k12 == 6).mean())}
    if delta == 0.0:
        row["mc12"] = mc_check(int((k12 >= 5).sum()), MT, 37 / 924)
    prow.append(row)
tea["power"] = prow
chk("tea_power0", abs(prow[0]["power8"] - 1 / 70) < 1e-10)
out["tea"] = tea

coin = {"n": 100, "x": 60}
coin["exact"] = float(stats.binomtest(60, 100, 0.5).pvalue)
coin["p_norm"] = float(2 * stats.norm.sf((60 - 50) / 5))
coin["p_norm_cc"] = float(2 * stats.norm.sf((59.5 - 50) / 5))
lam = 2 * (60 * math.log(0.6 / 0.5) + 40 * math.log(0.4 / 0.5))
coin["lr"] = float(stats.chi2.sf(lam, 1))
coin["lr_stat"] = lam
coin["exact_one"] = float(stats.binomtest(60, 100, 0.5, alternative="greater").pvalue)
out["coin"] = coin

# ===================================================================== 14.2 A/B-тест
ab = {}
pA, pB = 0.05, 0.055
zb = stats.norm.ppf(0.8)
pbar = (pA + pB) / 2
n_form = ((Z975 * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(pA * (1 - pA) + pB * (1 - pB))) / (pB - pA)) ** 2
h = proportion_effectsize(pB, pA)
n_sm = NormalIndPower().solve_power(effect_size=h, power=0.8, alpha=ALPHA)
nA = math.ceil(n_form)
ab.update({"pA": pA, "pB": pB, "n_formula": n_form, "n_ceil": nA, "cohen_h": h, "n_statsmodels": n_sm})
MA = 20000


def ztest(xa, xb, na, nb):
    pp = (xa + xb) / (na + nb)
    se = np.sqrt(pp * (1 - pp) * (1 / na + 1 / nb))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(se > 0, (xb / nb - xa / na) / se, 0.0)


xa = R.binomial(nA, pA, MA)
xb = R.binomial(nA, pB, MA)
zz = ztest(xa, xb, nA, nA)
ab["power_mc"] = float((np.abs(zz) > Z975).mean())
ab["power_mc_ci"] = [mc_check(int((np.abs(zz) > Z975).sum()), MA, 0.8)["ci_lo"],
                     mc_check(int((np.abs(zz) > Z975).sum()), MA, 0.8)["ci_hi"]]
sig = np.abs(zz) > Z975
lift = (xb / nA) / (xa / nA) - 1
ab["fixed_mean_lift_sig"] = float(lift[sig & (zz > 0)].mean())
ab["fixed_share_wrong_sign"] = float((sig & (zz < 0)).sum() / sig.sum())
ab["true_lift"] = pB / pA - 1

# подглядывание: K просмотров с равными порциями
seq = load("multiple")["sequential"]
naive_K = {r["K"]: r["size"] for r in seq["K_looks"]["rows"]}
cK = seq["pocock"]["10"]["c"]
K, per = 10, 3000
ab["peek"] = {"K": K, "per_look": per, "gauss_naive": naive_K[10], "pocock_c": cK}
for name, (p1, p2) in (("aa", (pA, pA)), ("ab", (pA, pB))):
    A = np.cumsum(R.binomial(per, p1, (MA, K)), 1)
    B = np.cumsum(R.binomial(per, p2, (MA, K)), 1)
    nn = per * np.arange(1, K + 1)
    Zk = ztest(A, B, nn, nn)
    hit = np.abs(Zk) > Z975
    hitp = np.abs(Zk) > cK
    first = np.where(hit.any(1), hit.argmax(1), -1)
    res = {"naive_reject": float(hit.any(1).mean()), "pocock_reject": float(hitp.any(1).mean()),
           "final_only_reject": float(hit[:, -1].mean())}
    if name == "aa":
        res["final_mc"] = mc_check(int(hit[:, -1].sum()), MA, ALPHA)
        res["naive_ci"] = [mc_check(int(hit.any(1).sum()), MA, naive_K[10])[k] for k in ("ci_lo", "ci_hi")]
        res["pocock_ci"] = [mc_check(int(hitp.any(1).sum()), MA, ALPHA)[k] for k in ("ci_lo", "ci_hi")]
    else:
        lifts = (B / nn) / (A / nn) - 1
        rows = []
        for j in range(K):
            sel = (first == j) & (Zk[np.arange(MA), np.maximum(first, 0)] > 0)
            if sel.sum() > 0:
                rows.append({"look": j + 1, "n_per_group": int(nn[j]), "share": float(sel.mean()),
                             "mean_lift": float(lifts[sel, j].mean())})
        res["by_look"] = rows
        stopped = first >= 0
        lift_stop = lifts[np.arange(MA), np.where(stopped, first, K - 1)]
        res["mean_lift_stopped_pos"] = float(lift_stop[stopped & (Zk[np.arange(MA), np.maximum(first, 0)] > 0)].mean())
    ab["peek"][name] = res
out["ab"] = ab

# ===================================================================== 14.3a AR(1)
ts = {"n": 200, "B": 20, "M": 10000}
n, M = 200, 10000
L = int(math.floor(4 * (n / 100) ** (2 / 9)))
ts["L"] = L
tq = stats.t.ppf(1 - ALPHA / 2, n - 1)
tb = stats.t.ppf(1 - ALPHA / 2, 19)


def nw_lrv(X, L):
    Xc = X - X.mean(1, keepdims=True)
    v = (Xc * Xc).mean(1)
    for hh in range(1, L + 1):
        v = v + 2 * (1 - hh / (L + 1)) * (Xc[:, hh:] * Xc[:, :-hh]).sum(1) / X.shape[1]
    return v


rows = []
for phi in (0.0, 0.3, 0.5, 0.7, 0.9):
    e = R.standard_normal((M, n))
    X = np.empty((M, n))
    X[:, 0] = e[:, 0] / math.sqrt(1 - phi ** 2)
    for t in range(1, n):
        X[:, t] = phi * X[:, t - 1] + e[:, t]
    m_ = X.mean(1)
    s = X.std(1, ddof=1)
    naive = np.abs(m_) / (s / math.sqrt(n)) > tq
    nw = np.abs(m_) / np.sqrt(np.maximum(nw_lrv(X, L), 1e-300) / n) > Z975
    bm = X.reshape(M, 20, n // 20).mean(2)
    bmt = np.abs(bm.mean(1)) / (bm.std(1, ddof=1) / math.sqrt(20)) > tb
    sig2 = 1 / (1 - phi ** 2)
    hh = np.arange(1, n)
    var_mean = sig2 / n * (1 + 2 * np.sum((1 - hh / n) * phi ** hh))
    zk = np.abs(m_) / math.sqrt(sig2 / n) > Z975
    exact_zk = float(2 * stats.norm.sf(Z975 * math.sqrt(sig2 / n / var_mean)))
    limit = float(2 * stats.norm.sf(Z975 * math.sqrt((1 - phi) / (1 + phi))))
    rows.append({"phi": phi, "naive": float(naive.mean()), "nw": float(nw.mean()), "bm": float(bmt.mean()),
                 "limit_naive": limit, "zknown_exact": exact_zk,
                 "zknown_mc": mc_check(int(zk.sum()), M, exact_zk), "var_ratio": float(var_mean * n / sig2)})
ts["rows"] = rows
chk("ar1_naive_inflated", rows[2]["naive"] > 0.2)
out["ar1"] = ts

# ===================================================================== 14.3b логистическое отображение
NB = 53
w = 2.0 ** -np.arange(1, NB + 1)


def logistic_orbits(Mo, n):
    bits = R.integers(0, 2, (Mo, n + NB), dtype=np.int8)
    th = np.zeros((Mo, n))
    for k in range(1, NB + 1):
        th += bits[:, k - 1: k - 1 + n] * w[k - 1]
    return np.sin(np.pi * th) ** 2


q_arc = np.sin(np.pi * np.array([0.125, 0.25, 0.375])) ** 2  # квартили закона арксинуса


def tests(x):
    """Три критерия H0: «наблюдения н.о.р.» для строк x. Возвращает маски отвержения."""
    Mo, n = x.shape
    xc = x - x.mean(1, keepdims=True)
    r1 = (xc[:, 1:] * xc[:, :-1]).sum(1) / (xc * xc).sum(1)
    lin = np.abs(r1 * math.sqrt(n)) > Z975
    s = x > 0.5
    ch = (s[:, 1:] != s[:, :-1]).sum(1)
    pmf = stats.binom.pmf(np.arange(n), n - 1, 0.5)
    pex = np.array([pmf[pmf <= pmf[c] * (1 + 1e-7)].sum() for c in range(n)])
    sign = pex[ch] <= ALPHA
    b = np.searchsorted(q_arc, x)
    cell = b[:, :-1] * 4 + b[:, 1:]
    cnt = np.stack([(cell == c).sum(1) for c in range(16)], 1).reshape(Mo, 4, 4).astype(float)
    exp_ = cnt.sum(2, keepdims=True) * cnt.sum(1, keepdims=True) / cnt.sum((1, 2), keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = np.nansum(np.where(exp_ > 0, (cnt - exp_) ** 2 / exp_, 0.0), (1, 2))
    nl = chi > stats.chi2.ppf(1 - ALPHA, 9)
    return {"linear": lin, "sign": sign, "chi2": nl}, pex, pmf


lg = {"M": 4000}
lrows = []
for n in (20, 50, 100, 500):
    x = logistic_orbits(lg["M"], n)
    u = np.sin(np.pi * R.random((lg["M"], n)) / 2) ** 2  # н.о.р. закон арксинуса: sin²(πU/2)
    rl, pex, pmf = tests(x)
    ru, _, _ = tests(u)
    size_sign = float(pmf[pex <= ALPHA].sum())
    row = {"n": n, "size_sign_exact": size_sign}
    for k in rl:
        row[k] = {"logistic": float(rl[k].mean()), "iid": float(ru[k].mean())}
    row["sign"]["mc"] = mc_check(int(rl["sign"].sum()), lg["M"], size_sign)
    row["sign"]["mc_iid"] = mc_check(int(ru["sign"].sum()), lg["M"], size_sign)
    lrows.append(row)
lg["rows"] = lrows
chk("logistic_chi2_power", lrows[-1]["chi2"]["logistic"] > 0.99)
x = logistic_orbits(1, 500)[0]
np.save(f"{DATA}/logistic_orbit.npy", x)
out["logistic"] = lg

# ===================================================================== 14.4 ML
ml = {"n": 200, "m": 1000, "m1": 20, "beta": 0.5, "reps": 300, "q": ALPHA}
n, m, m1, beta, reps = 200, 1000, 20, 0.5, 300
stats_ = {k: {"V": [], "S": [], "R": [], "fdp": []} for k in ("naive", "bonferroni", "holm", "fdr_bh")}
for r in range(reps):
    Xf = R.standard_normal((n, m))
    y = Xf[:, :m1].sum(1) * beta + R.standard_normal(n)
    Xc = Xf - Xf.mean(0)
    yc = y - y.mean()
    rr = (Xc * yc[:, None]).sum(0) / np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum())
    tt = rr * np.sqrt((n - 2) / (1 - rr ** 2))
    p = 2 * stats.t.sf(np.abs(tt), n - 2)
    if r == 0:
        chk("pearson_scipy", abs(stats.pearsonr(Xf[:, 0], y).pvalue - p[0]) < 1e-12)
        np.save(f"{DATA}/ml_pvalues.npy", p)
    for k in stats_:
        rej = p <= ALPHA if k == "naive" else multipletests(p, alpha=ALPHA, method=k)[0]
        V = int(rej[m1:].sum())
        Rr = int(rej.sum())
        stats_[k]["V"].append(V)
        stats_[k]["S"].append(int(rej[:m1].sum()))
        stats_[k]["R"].append(Rr)
        stats_[k]["fdp"].append(V / max(Rr, 1))
for k, v in stats_.items():
    fdp = np.array(v["fdp"])
    ml[k] = {"mean_V": float(np.mean(v["V"])), "mean_S": float(np.mean(v["S"])), "mean_R": float(np.mean(v["R"])),
             "fwer": float(np.mean(np.array(v["V"]) >= 1)), "fdr_mc": float(fdp.mean()),
             "fdr_mc_se": float(fdp.std(ddof=1) / math.sqrt(reps)), "power": float(np.mean(v["S"]) / m1)}
ml["fdr_bh"]["fdr_formula"] = ALPHA * (m - m1) / m
rho_true = beta / math.sqrt(m1 * beta ** 2 + 1)
ml["rho_true"] = rho_true
ml["power_single"] = float(stats.norm.sf(Z975 - math.atanh(rho_true) * math.sqrt(n - 3))
                           + stats.norm.cdf(-Z975 - math.atanh(rho_true) * math.sqrt(n - 3)))
out["ml"] = ml

# двойное погружение: шум, отбор 10 лучших признаков из 1000
dd = {"n": 100, "m": 1000, "top": 10, "reps": 1000}
n, m, top, reps = 100, 1000, 10, 1000
same_p, split_p = [], []
for r in range(reps):
    Xf = R.standard_normal((n, m))
    y = R.standard_normal(n)

    def pv(Xs, ys):
        Xc = Xs - Xs.mean(0)
        yc = ys - ys.mean()
        rr = (Xc * yc[:, None]).sum(0) / np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum())
        nn = len(ys)
        return 2 * stats.t.sf(np.abs(rr * np.sqrt((nn - 2) / (1 - rr ** 2))), nn - 2)

    p_all = pv(Xf, y)
    sel = np.argsort(p_all)[:top]
    same_p.append(p_all[sel])
    h = n // 2
    p1 = pv(Xf[:h], y[:h])
    sel2 = np.argsort(p1)[:top]
    split_p.append(pv(Xf[h:, sel2], y[h:]))
same_p = np.concatenate(same_p)
split_p = np.concatenate(split_p)
dd["same_reject"] = float((same_p <= ALPHA).mean())
dd["same_max_p"] = float(same_p.max())
dd["same_median_p"] = float(np.median(same_p))
dd["split"] = mc_check(int((split_p <= ALPHA).sum()), len(split_p), ALPHA)
dd["split_ks"] = float(stats.kstest(split_p, "uniform").pvalue)
np.savez(f"{DATA}/double_dip.npz", same=same_p, split=split_p)
out["double_dip"] = dd

out["checked"] = checked
out["violations"] = viol
out["n_checked"] = len(checked)
out["n_violations"] = len(viol)
print(f"проверок {len(checked)}, нарушений {len(viol)}")
save("examples", out)
