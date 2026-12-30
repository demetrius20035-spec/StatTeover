"""check_15_examples.py — примеры главы 15 (раздел 15.6).

1. Канонический: данные о сне Стьюдента (1908; набор sleep в R) — парный и непарный
   t-критерии; горох Менделя (9:3:3:1) — χ²-критерий согласия.
2. Из жизни: проверка разбиения трафика в A/B-тесте (SRM); выручка на пользователя
   (тяжёлый хвост и много нулей) — размер критерия Уэлча при разбиении 50/50 и 10/90;
   три критерия на одних данных проверяют три разные гипотезы.
3. Временные ряды и хаос: χ²-критерий независимости для двух независимых, но
   автокоррелированных марковских цепей (точный предел через собственное число цепи);
   χ²-критерий согласия для гистограммы хаотической орбиты логистического отображения
   (точная асимптотическая ковариация ячеек, формула Имхофа) против прореженной орбиты.
4. ML: критерий Макнемара против «непарного» χ² при сравнении двух классификаторов на
   одной тестовой выборке (точный перебор); парный t по повторным разбиениям и по
   фолдам кросс-валидации против поправки Надо–Бенжио.
"""
import itertools
import math

import numpy as np
from scipy import integrate, special, stats
from statsmodels.stats.contingency_tables import mcnemar

from common import DATA, mc_check, rng, save

R = rng(4)
ALPHA = 0.05
out = {"alpha": ALPHA}
checked, viol = {}, {}
C1 = stats.chi2.ppf(0.95, 1)


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True
        print("НАРУШЕНИЕ:", name)


def imhof_sf(x, lam):
    lam = np.asarray(lam, float)

    def f(u):
        th = 0.5 * np.sum(np.arctan(lam * u)) - 0.5 * x * u
        rho = np.prod((1 + lam ** 2 * u ** 2) ** 0.25)
        return np.sin(th) / (u * rho)

    return 0.5 + integrate.quad(f, 0, np.inf, limit=2000, epsabs=1e-11)[0] / math.pi


def welch(x, y):
    n1, n2 = x.shape[-1], y.shape[-1]
    a, b = x.var(-1, ddof=1) / n1, y.var(-1, ddof=1) / n2
    t = (x.mean(-1) - y.mean(-1)) / np.sqrt(a + b)
    df = (a + b) ** 2 / (a ** 2 / (n1 - 1) + b ** 2 / (n2 - 1))
    return t, df


# ------------------------------------------------------------------ 1. канонический
d1 = np.array([0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0])
d2 = np.array([1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4])
np.savetxt(DATA + "/sleep.csv", np.column_stack([d1, d2]), delimiter=",", header="drug1,drug2", comments="", fmt="%.1f")
diff = d2 - d1
n = len(diff)
tpair = diff.mean() / (diff.std(ddof=1) / math.sqrt(n))
rp = stats.ttest_rel(d2, d1)
rw = stats.ttest_ind(d2, d1, equal_var=False)
rpool = stats.ttest_ind(d2, d1)
tq = stats.t.ppf(0.975, n - 1)
se = diff.std(ddof=1) / math.sqrt(n)
sleep = {"n": n, "mean1": d1.mean(), "mean2": d2.mean(), "sd1": d1.std(ddof=1), "sd2": d2.std(ddof=1),
         "diff_mean": diff.mean(), "diff_sd": diff.std(ddof=1), "corr": float(np.corrcoef(d1, d2)[0, 1]),
         "t_paired": tpair, "p_paired": float(rp.pvalue), "scipy_paired_diff": abs(rp.statistic - tpair),
         "ci_paired": [diff.mean() - tq * se, diff.mean() + tq * se],
         "t_welch": float(rw.statistic), "p_welch": float(rw.pvalue), "df_welch": float(rw.df),
         "t_pooled": float(rpool.statistic), "p_pooled": float(rpool.pvalue),
         "var_ratio": (d1.var(ddof=1) + d2.var(ddof=1)) / diff.var(ddof=1),
         "n_pos": int((diff > 0).sum()), "n_zero": int((diff == 0).sum()),
         "sign_p": float(stats.binomtest(int((diff > 0).sum()), int((diff != 0).sum()), 0.5).pvalue)}
chk("sleep_scipy", sleep["scipy_paired_diff"] < 1e-12)
out["sleep"] = sleep

obs = np.array([315, 108, 101, 32])
p9331 = np.array([9, 3, 3, 1]) / 16
np.savetxt(DATA + "/mendel.csv", obs[None, :], delimiter=",", header="round_yellow,round_green,wrinkled_yellow,wrinkled_green", comments="", fmt="%d")
nm = obs.sum()
e = nm * p9331
x2 = float(((obs - e) ** 2 / e).sum())
g = float(2 * (obs * np.log(obs / e)).sum())
sc = stats.chisquare(obs, e)
out["mendel"] = {"n": int(nm), "expected": e, "x2": x2, "p": float(sc.pvalue), "g": g,
                 "p_g": float(stats.chi2.sf(g, 3)), "lower_tail": float(stats.chi2.cdf(x2, 3)),
                 "scipy_diff": abs(sc.statistic - x2)}
chk("mendel_scipy", out["mendel"]["scipy_diff"] < 1e-12)

# ------------------------------------------------------------------ 2. из жизни
srm = {}
for name, (a, b) in {"big": (50500, 49500), "small": (5050, 4950)}.items():
    r = stats.chisquare([a, b])
    srm[name] = {"a": a, "b": b, "x2": float(r.statistic), "p": float(r.pvalue),
                 "binom_p": float(stats.binomtest(a, a + b, 0.5).pvalue)}
out["srm"] = srm

# выручка: конверсия 5 %, траты логнормальные LN(3, 1.5²)
pc, mu, sg = 0.05, 3.0, 1.5
mean_rev = pc * math.exp(mu + sg ** 2 / 2)


def revenue(size, p=pc, m=mu):
    conv = R.random(size) < p
    return np.where(conv, np.exp(R.normal(m, sg, size)), 0.0)


Mr = 4000
rev = {"p": pc, "mu": mu, "sigma": sg, "mean": mean_rev, "M": Mr, "rows": []}
for N in [2000, 10000, 50000]:
    for share in [0.5, 0.1]:
        nB = int(N * share)
        nA = N - nB
        # по частям, чтобы не держать в памяти Mr × N чисел сразу
        tl, dl = [], []
        for _ in range(Mr // 500):
            tt_, dd_ = welch(revenue((500, nB)), revenue((500, nA)))
            tl.append(tt_)
            dl.append(dd_)
        t, df = np.concatenate(tl), np.concatenate(dl)
        c = stats.t.ppf(0.975, df)
        rev["rows"].append({"N": N, "share": share, "nB": nB, "size": float((np.abs(t) > c).mean()),
                            "left": float((t < -c).mean()), "right": float((t > c).mean())})
# одна выборка: асимметрия выручки
rev["skew"] = float((math.exp(sg ** 2) + 2) * math.sqrt(math.exp(sg ** 2) - 1))  # для логнормальной части
# три гипотезы: B — конверсия 6 %, средние траты ниже, среднее равно
pB = 0.06
muB = mu + math.log(pc / pB)
nh = 5000
A = revenue((Mr, nh))
Bv = revenue((Mr, nh), p=pB, m=muB)
t_raw, df_raw = welch(Bv, A)
t_log, df_log = welch(np.log1p(Bv), np.log1p(A))
ca, cb = (A > 0).sum(1), (Bv > 0).sum(1)
pp = (ca + cb) / (2 * nh)
zc = (cb / nh - ca / nh) / np.sqrt(pp * (1 - pp) * 2 / nh)
rev["three"] = {"n": nh, "pB": pB, "muB": muB, "mean_B": pB * math.exp(muB + sg ** 2 / 2),
                "raw_reject": float((np.abs(t_raw) > stats.t.ppf(0.975, df_raw)).mean()),
                "log_reject": float((np.abs(t_log) > stats.t.ppf(0.975, df_log)).mean()),
                "conv_reject": float((zc ** 2 > C1).mean()),
                "log_mean_diff": float((np.log1p(Bv).mean(1) - np.log1p(A).mean(1)).mean())}
chk("means_equal", abs(rev["three"]["mean_B"] - mean_rev) < 1e-9)
chk("log_test_rejects_more", rev["three"]["log_reject"] > 4 * rev["three"]["raw_reject"])
rev["by"] = {f"N{r['N']}_s{int(r['share'] * 100)}": r for r in rev["rows"]}
out["revenue"] = rev

# ------------------------------------------------------------------ 3a. марковские цепи
mk = {"n": 500, "M": 4000, "rows": []}
nM, MM = 500, 4000
for s in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    lam = 2 * s - 1
    def chain():
        flips = R.random((MM, nM)) > s
        start = R.random((MM, 1)) < 0.5
        return (np.cumsum(flips, 1) + start) % 2
    X, Y = chain(), chain()
    n11 = (X & Y).sum(1)
    px, py = X.mean(1), Y.mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (n11 / nM - px * py) / np.sqrt(px * (1 - px) * py * (1 - py))
    x2 = np.nan_to_num(nM * phi ** 2)
    kappa = (1 + lam ** 2) / (1 - lam ** 2)
    # поправка: оценка λ по лаг-1 автокорреляциям
    def r1(Z):
        Zc = Z - Z.mean(1, keepdims=True)
        return (Zc[:, 1:] * Zc[:, :-1]).sum(1) / (Zc ** 2).sum(1)
    lx, ly = r1(X), r1(Y)
    kap_hat = (1 + lx * ly) / (1 - lx * ly)
    mk["rows"].append({"stay": s, "lam": lam, "kappa": kappa,
                       "size": float((x2 > C1).mean()),
                       "limit": float(2 * stats.norm.sf(math.sqrt(C1 / kappa))),
                       "corrected": float((x2 / kap_hat > C1).mean())})
# сверка формулы X² = nφ² с scipy на нескольких таблицах
dd = 0.0
for i in range(50):
    tab = np.array([[np.sum(X[i] & Y[i]), np.sum(X[i] & (1 - Y[i]))], [np.sum((1 - X[i]) & Y[i]), np.sum((1 - X[i]) & (1 - Y[i]))]])
    dd = max(dd, abs(stats.chi2_contingency(tab, correction=False)[0] - x2[i]))
mk["scipy_diff"] = float(dd)
chk("markov_phi_identity", dd < 1e-8)
mk["by"] = {f"s{int(round(r['stay'] * 100))}": r for r in mk["rows"]}
out["markov"] = mk

# ------------------------------------------------------------------ 3b. логистическое отображение
J = 3            # 2^J = 8 равновероятных (по закону арксинуса) ячеек
kL = 2 ** J
W = J + 1        # ячейка c_t зависит от бит b_t..b_{t+J}


def cell_from_bits(win):
    """Ячейка по окну бит (b_t, ..., b_{t+J}): цифры тентовой координаты d_i = b_t xor b_{t+i}."""
    c = 0
    for i in range(1, J + 1):
        c = 2 * c + (win[..., 0] ^ win[..., i])
    return c


# точная асимптотическая ковариация частот ячеек
p = np.full(kL, 1 / kL)
Sig = np.zeros((kL, kL))
for h in range(W):
    L = W + h
    bits = np.array(list(itertools.product([0, 1], repeat=L)))
    ca = cell_from_bits(bits[:, :W])
    cb = cell_from_bits(bits[:, h:h + W])
    Ch = np.zeros((kL, kL))
    np.add.at(Ch, (ca, cb), 1.0 / len(bits))
    Ch -= np.outer(p, p)
    Sig += Ch if h == 0 else Ch + Ch.T
lamL = np.sort(np.linalg.eigvalsh(Sig / p[0]))[::-1]
lamL_pos = lamL[lamL > 1e-10]
cL = stats.chi2.ppf(0.95, kL - 1)
limL = imhof_sf(cL, lamL_pos)
nL, ML, CH = 2000, 6000, 1000
T = nL * W


def x2_cells(cc):
    cnt = np.stack([(cc == j).sum(1) for j in range(kL)], 1)
    e = cc.shape[1] / kL
    return ((cnt - e) ** 2 / e).sum(1)


x2c_l, x2t_l = [], []
mism, rec_err = 0, 0.0
for ch in range(ML // CH):
    B = R.integers(0, 2, (CH, T + 60), dtype=np.int8)
    # орбита: θ_t = 0.b_t b_{t+1} ... (53 бита), x_t = sin²(πθ_t) — точная орбита логистического отображения r = 4
    theta = np.zeros((CH, T))
    for i in range(53):
        theta += B[:, i:i + T] * 2.0 ** (-(i + 1))
    xo = np.sin(math.pi * theta) ** 2
    u = (2 / math.pi) * np.arcsin(np.sqrt(xo))
    cell_f = np.minimum((u * kL).astype(int), kL - 1)
    cell_b = np.zeros((CH, T), dtype=np.int64)
    for i in range(1, J + 1):
        cell_b = 2 * cell_b + (B[:, :T] ^ B[:, i:i + T])
    mism += int((cell_f != cell_b).sum())
    # проверка рекурсии: x_{t+1} = 4 x_t (1 − x_t)
    rec_err = max(rec_err, float(np.abs(xo[:, 1:200] - 4 * xo[:, :199] * (1 - xo[:, :199])).max()))
    if ch == 0:
        np.save(DATA + "/logistic_orbit.npy", xo[0, :5000])
        hist0 = np.bincount(cell_f[0, :nL], minlength=kL) / nL
    x2c_l.append(x2_cells(cell_f[:, :nL]))
    x2t_l.append(x2_cells(cell_f[:, ::W][:, :nL]))
chk("orbit_cells_exact", mism == 0)
x2c, x2t = np.concatenate(x2c_l), np.concatenate(x2t_l)
pc_ = stats.chi2.sf(x2c, kL - 1)
pt_ = stats.chi2.sf(x2t, kL - 1)
out["logistic"] = {"k": kL, "n": nL, "M": ML, "eig": lamL_pos, "limit_size": limL,
                   "mean_limit": float(lamL_pos.sum()),
                   "cons_size": float((x2c > cL).mean()), "cons_size_se": math.sqrt(limL * (1 - limL) / ML),
                   "cons_dev_in_se": float(((x2c > cL).mean() - limL) / math.sqrt(limL * (1 - limL) / ML)),
                   "thin_mc": mc_check(int((x2t > cL).sum()), ML, ALPHA),
                   "cons_mean": float(x2c.mean()), "thin_mean": float(x2t.mean()),
                   "ks_thin": float(stats.kstest(pt_, "uniform").pvalue),
                   "ks_cons": float(stats.kstest(pc_, "uniform").pvalue),
                   "mismatch": mism, "rec_err": rec_err,
                   "hist_freq": hist0}
np.savez(DATA + "/logistic_pvalues.npz", cons=pc_, thin=pt_)

# ------------------------------------------------------------------ 4a. Макнемар
nT = 200
H0 = {"both": 0.75, "a_only": 0.05, "b_only": 0.05, "none": 0.15}
H1 = {"both": 0.75, "a_only": 0.07, "b_only": 0.03, "none": 0.15}


BINP = {(b, m): stats.binomtest(b, m, 0.5).pvalue for m in range(1, nT + 1) for b in range(m + 1)}


def mcnemar_exact_rates(cells):
    """Точные вероятности отвержения критериев по полному перебору мультиномиальных исходов."""
    pr = np.array([cells["both"], cells["a_only"], cells["b_only"], cells["none"]])
    res = {"mcnemar_chi2": 0.0, "mcnemar_exact": 0.0, "naive_chi2": 0.0}
    nb_ = np.arange(nT + 1)
    # p-value точного Макнемара зависит только от (b, b + c)
    for nb in range(nT + 1):
        for nc in range(nT + 1 - nb):
            na = np.arange(nT + 1 - nb - nc)
            nd = nT - nb - nc - na
            lp = (special.gammaln(nT + 1) - special.gammaln(na + 1) - special.gammaln(nb + 1)
                  - special.gammaln(nc + 1) - special.gammaln(nd + 1)
                  + na * math.log(pr[0]) + nb * math.log(pr[1]) + nc * math.log(pr[2]) + nd * math.log(pr[3]))
            w = np.exp(lp)
            m = nb + nc
            if m > 0:
                if (nb - nc) ** 2 / m > C1:
                    res["mcnemar_chi2"] += w.sum()
                if BINP[(nb, m)] <= ALPHA:
                    res["mcnemar_exact"] += w.sum()
            kA, kB = na + nb, na + nc  # число верных ответов A и B
            pp = (kA + kB) / (2 * nT)
            with np.errstate(divide="ignore", invalid="ignore"):
                zz = (kA - kB) / nT / np.sqrt(pp * (1 - pp) * 2 / nT)
            res["naive_chi2"] += w[np.nan_to_num(zz) ** 2 > C1].sum()
    return {k: float(v) for k, v in res.items()}


mc0 = mcnemar_exact_rates(H0)
mc1 = mcnemar_exact_rates(H1)
# сверка статистики со statsmodels
tabs = [(80, 12, 3, 5), (150, 20, 9, 21), (100, 7, 7, 86)]
smd = 0.0
for a, b, c, d in tabs:
    r = mcnemar([[a, b], [c, d]], exact=False, correction=False)
    smd = max(smd, abs(r.statistic - (b - c) ** 2 / (b + c)))
    r2 = mcnemar([[a, b], [c, d]], exact=True)
    smd = max(smd, abs(r2.pvalue - stats.binomtest(b, b + c, 0.5).pvalue))
# мощность: Монте-Карло-сверка точного значения
MT = 20000
draw = R.multinomial(nT, [H1["both"], H1["a_only"], H1["b_only"], H1["none"]], size=MT)
nb_, nc_ = draw[:, 1], draw[:, 2]
mcs = np.where(nb_ + nc_ > 0, (nb_ - nc_) ** 2 / np.maximum(nb_ + nc_, 1), 0)
out["mcnemar"] = {"n": nT, "H0": H0, "H1": H1, "size": mc0, "power": mc1, "statsmodels_diff": smd,
                  "acc_A1": H1["both"] + H1["a_only"], "acc_B1": H1["both"] + H1["b_only"],
                  "power_mc": mc_check(int((mcs > C1).sum()), MT, mc1["mcnemar_chi2"]),
                  "ex_table": {"a": 150, "b": 20, "c": 9, "d": 21,
                               "stat": (20 - 9) ** 2 / 29, "p_chi2": float(stats.chi2.sf((20 - 9) ** 2 / 29, 1)),
                               "p_exact": float(stats.binomtest(20, 29, 0.5).pvalue),
                               "acc_A": 170 / 200, "acc_B": 159 / 200}}
ex_ = out["mcnemar"]["ex_table"]
kA, kB = 170, 159
pp = (kA + kB) / 400
ex_["naive_z2"] = float(((kA - kB) / 200) ** 2 / (pp * (1 - pp) * 2 / 200))
ex_["naive_p"] = float(stats.chi2.sf(ex_["naive_z2"], 1))
pA0 = H0["both"] + H0["a_only"]
disc = H0["a_only"] + H0["b_only"]
out["mcnemar"]["naive_limit"] = float(2 * stats.norm.sf(stats.norm.ppf(0.975) * math.sqrt(2 * pA0 * (1 - pA0) / disc)))
out["mcnemar"]["var_ratio"] = 2 * pA0 * (1 - pA0) / disc
chk("mcnemar_statsmodels", smd < 1e-10)
chk("naive_conservative", mc0["naive_chi2"] < 0.01)

# ------------------------------------------------------------------ 4b. повторные разбиения и CV
nD, Rr, Jr = 200, 2000, 15
ntest = 20


def fit_err(xtr, ytr, xte, yte):
    """Пороговый классификатор (одномерный LDA): порог — середина между средними классов."""
    m1 = (xtr * ytr).sum(-1) / ytr.sum(-1)
    m0 = (xtr * (1 - ytr)).sum(-1) / (1 - ytr).sum(-1)
    thr = (m0 + m1) / 2
    sgn = np.sign(m1 - m0)
    pred = (sgn[..., None] * (xte - thr[..., None]) > 0).astype(int)
    return (pred != yte).mean(-1)


y = (R.random((Rr, nD)) < 0.5).astype(int)
mu_ = np.where(y == 1, 0.5, -0.5)
x1 = mu_ + R.normal(0, 1, (Rr, nD))
x2 = mu_ + R.normal(0, 1, (Rr, nD))
dsplit = np.empty((Rr, Jr))
for j in range(Jr):
    perm = np.argsort(R.random((Rr, nD)), 1)
    te, tr = perm[:, :ntest], perm[:, ntest:]
    g = lambda a, idx: np.take_along_axis(a, idx, 1)
    e1 = fit_err(g(x1, tr), g(y, tr), g(x1, te), g(y, te))
    e2 = fit_err(g(x2, tr), g(y, tr), g(x2, te), g(y, te))
    dsplit[:, j] = e1 - e2
mbar = dsplit.mean(1)
s2 = dsplit.var(1, ddof=1)
t_naive = mbar / np.sqrt(s2 / Jr)
t_nb = mbar / np.sqrt(s2 * (1 / Jr + ntest / (nD - ntest)))
cJ = stats.t.ppf(0.975, Jr - 1)
# 10-кратная кросс-валидация
K = 10
perm = np.argsort(R.random((Rr, nD)), 1)
dcv = np.empty((Rr, K))
fold = nD // K
for f in range(K):
    te = perm[:, f * fold:(f + 1) * fold]
    tr = np.concatenate([perm[:, :f * fold], perm[:, (f + 1) * fold:]], 1)
    g = lambda a, idx: np.take_along_axis(a, idx, 1)
    dcv[:, f] = fit_err(g(x1, tr), g(y, tr), g(x1, te), g(y, te)) - fit_err(g(x2, tr), g(y, tr), g(x2, te), g(y, te))
t_cv = dcv.mean(1) / np.sqrt(dcv.var(1, ddof=1) / K)
cK = stats.t.ppf(0.975, K - 1)
ok_cv = np.isfinite(t_cv)
out["resampling"] = {"n": nD, "reps": Rr, "J": Jr, "n_test": ntest, "K": K,
                     "naive_split_size": float((np.abs(t_naive) > cJ).mean()),
                     "nb_size": float((np.abs(t_nb) > cJ).mean()),
                     "cv_size": float((np.abs(t_cv[ok_cv]) > cK).mean()),
                     "cv_degenerate": int((~ok_cv).sum()),
                     "nb_factor": float(math.sqrt((1 / Jr + ntest / (nD - ntest)) / (1 / Jr))),
                     "mean_d": float(mbar.mean()), "mean_d_se": float(mbar.std() / math.sqrt(Rr)),
                     "corr_splits": float(np.mean([np.corrcoef(dsplit[:, 0], dsplit[:, j])[0, 1] for j in range(1, Jr)]))}
np.savez(DATA + "/resampling_t.npz", naive=t_naive, nb=t_nb, cv=t_cv)
chk("naive_split_inflated", out["resampling"]["naive_split_size"] > 0.15)
chk("mean_d_zero", abs(out["resampling"]["mean_d"]) < 4 * out["resampling"]["mean_d_se"])

out["checked"] = checked
out["violations"] = viol
out["n_checked"] = len(checked)
out["n_violations"] = len(viol)
print(f"проверок {len(checked)}, нарушений {len(viol)}")
save("examples", out)
