"""check_13_examples.py — примеры 13.1–13.4.

13.1 Данные Стьюдента о снотворном (Cushny–Peebles, 1905; Student, 1908): t-интервал,
     z-интервал с s, χ²-интервал для σ, интервал для медианы по порядковым статистикам,
     интервал предсказания; сверка со scipy.
13.2 Опрос, A/B-тест и редкие события: интервалы для p и для разности двух долей
     (Вальд и Ньюкомб) с точным покрытием; сверка со statsmodels.
13.3 Временные ряды и хаос: интервал для среднего AR(1) (наивный, с известной долгосрочной
     дисперсией, батч-средние, Ньюи–Уэст); логистическое отображение (точные орбиты через
     двоичные цифры θ₀), наблюдаемые x, x² и показатель Ляпунова.
13.4 ML: интервал для точности классификатора и для разности точностей двух моделей
     (парный и непарный), Монте-Карло на большом пуле; реальные данные breast cancer.
"""
import math

import numpy as np
from scipy import stats

from common import mc_check, rng, save

R = rng(4)
ALPHA = 0.05
Z = stats.norm.ppf(1 - ALPHA / 2)
out = {"alpha": ALPHA}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True


def wilson(x, n):
    ph = x / n
    c = ph + Z**2 / (2 * n)
    h = Z * np.sqrt(ph * (1 - ph) / n + Z**2 / (4 * n**2))
    return (c - h) / (1 + Z**2 / n), (c + h) / (1 + Z**2 / n)


def wald(x, n):
    ph = x / n
    h = Z * np.sqrt(ph * (1 - ph) / n)
    return ph - h, ph + h


def cp(x, n):
    x = np.asarray(x)
    lo = np.where(x > 0, stats.beta.ppf(ALPHA / 2, np.maximum(x, 1e-300), n - x + 1), 0.0)
    hi = np.where(x < n, stats.beta.ppf(1 - ALPHA / 2, x + 1, np.maximum(n - x, 1e-300)), 1.0)
    return lo, hi


# ===================================================================== 13.1 sleep
g1 = np.array([0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0])
g2 = np.array([1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4])
d = g2 - g1
n = len(d)
xb, s = d.mean(), d.std(ddof=1)
tq = stats.t.ppf(1 - ALPHA / 2, n - 1)
sl = {"source": "Cushny & Peebles (1905), Student (1908); набор sleep в R",
      "g1": g1, "g2": g2, "d": d, "n": n, "mean": xb, "sd": s, "se": s / math.sqrt(n), "tq": tq,
      "t_ci": [xb - tq * s / math.sqrt(n), xb + tq * s / math.sqrt(n)],
      "z_ci": [xb - Z * s / math.sqrt(n), xb + Z * s / math.sqrt(n)],
      "z_s_exact_cover": 2 * stats.t.cdf(Z, n - 1) - 1}
tt = stats.ttest_rel(g2, g1)
ci = tt.confidence_interval(1 - ALPHA)
sl["scipy_ci"] = [float(ci.low), float(ci.high)]
sl["t_stat"] = float(tt.statistic)
sl["pvalue"] = float(tt.pvalue)
chk("sleep_scipy_ci", max(abs(sl["scipy_ci"][0] - sl["t_ci"][0]), abs(sl["scipy_ci"][1] - sl["t_ci"][1])) < 1e-12)
# опубликованный результат R: t.test(extra ~ group, data = sleep, paired = TRUE)
sl["r_published_ci"] = [0.7001142, 2.4598858]
chk("sleep_matches_published", max(abs(sl["t_ci"][0] - 0.7001142), abs(sl["t_ci"][1] - 2.4598858)) < 1e-6)
sl["sigma_ci"] = [math.sqrt((n - 1) * s**2 / stats.chi2.ppf(1 - ALPHA / 2, n - 1)),
                  math.sqrt((n - 1) * s**2 / stats.chi2.ppf(ALPHA / 2, n - 1))]
ds = np.sort(d)
sl["median"] = float(np.median(d))
sl["median_ci"] = [float(ds[1]), float(ds[8])]
sl["median_ci_cover"] = float(stats.binom.cdf(8, n, 0.5) - stats.binom.cdf(1, n, 0.5))
sl["pi"] = [xb - tq * s * math.sqrt(1 + 1 / n), xb + tq * s * math.sqrt(1 + 1 / n)]
sl["share_positive"] = float((d > 0).mean())
sl["n_zero"] = int((d == 0).sum())
out["sleep"] = sl

# ===================================================================== 13.2 polls, A/B
pl = {}
n, x = 1000, 520
pl["poll"] = {"n": n, "x": x, "p_hat": x / n,
              "wald": list(map(float, wald(x, n))), "wilson": list(map(float, wilson(x, n))),
              "cp": [float(v) for v in cp(x, n)]}


def newcombe(x1, n1, x2, n2):
    """разность p2 - p1, гибридный score-интервал Ньюкомба (метод 10)."""
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = wilson(x1, n1)
    l2, u2 = wilson(x2, n2)
    dlt = p2 - p1
    return dlt - np.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2), dlt + np.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)


def wald_diff(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return p2 - p1 - Z * se, p2 - p1 + Z * se


x1, n1, x2, n2 = 120, 2400, 150, 2400
ab = {"x1": x1, "n1": n1, "x2": x2, "n2": n2, "p1": x1 / n1, "p2": x2 / n2, "diff": x2 / n2 - x1 / n1,
      "wald": list(map(float, wald_diff(x1, n1, x2, n2))),
      "newcombe": list(map(float, newcombe(x1, n1, x2, n2))),
      "rel_lift": (x2 / n2) / (x1 / n1) - 1}
from statsmodels.stats.proportion import confint_proportions_2indep

lo, hi = confint_proportions_2indep(x2, n2, x1, n1, method="newcomb", compare="diff", alpha=ALPHA)
ab["statsmodels_newcombe"] = [float(lo), float(hi)]
chk("newcombe_statsmodels", max(abs(lo - ab["newcombe"][0]), abs(hi - ab["newcombe"][1])) < 1e-10)
lo, hi = confint_proportions_2indep(x2, n2, x1, n1, method="wald", compare="diff", alpha=ALPHA)
chk("wald_diff_statsmodels", max(abs(lo - ab["wald"][0]), abs(hi - ab["wald"][1])) < 1e-10)
cov_rows = []
for nn, pa, pb in ((2400, 0.05, 0.0625), (200, 0.05, 0.0625), (50, 0.05, 0.10), (20, 0.1, 0.2)):
    k = np.arange(nn + 1)
    P = np.outer(stats.binom.pmf(k, nn, pa), stats.binom.pmf(k, nn, pb))
    K1, K2 = np.meshgrid(k, k, indexing="ij")
    dl = pb - pa
    row = {"n": nn, "p1": pa, "p2": pb}
    for name, f in (("wald", wald_diff), ("newcombe", newcombe)):
        lo, hi = f(K1, nn, K2, nn)
        row[name] = float((P * ((lo <= dl) & (dl <= hi))).sum())
    cov_rows.append(row)
ab["coverage"] = cov_rows
pl["ab"] = ab
out["polls"] = pl

# ===================================================================== 13.3 AR(1)
M_TS = 10000
ts = {"M": M_TS, "rows": []}


def nw_lrv(X, L):
    """Ньюи–Уэст (ядро Бартлетта), строки X — ряды."""
    n = X.shape[1]
    Xc = X - X.mean(1, keepdims=True)
    v = (Xc * Xc).mean(1)
    for h in range(1, L + 1):
        v = v + 2 * (1 - h / (L + 1)) * (Xc[:, h:] * Xc[:, :-h]).sum(1) / n
    return v


def batch_se(X, b):
    n = X.shape[1]
    m = n // b
    bm = X[:, : m * b].reshape(X.shape[0], b, m).mean(2)
    return bm.std(1, ddof=1) / math.sqrt(b)


B = 20
for phi in (0.0, 0.5, 0.9):
    for n in (200, 1000):
        X = np.empty((M_TS, n))
        X[:, 0] = R.normal(0, 1 / math.sqrt(1 - phi**2), M_TS)
        E = R.normal(0, 1, (M_TS, n))
        for t in range(1, n):
            X[:, t] = phi * X[:, t - 1] + E[:, t]
        xb = X.mean(1)
        s = X.std(1, ddof=1)
        g0 = 1 / (1 - phi**2)
        hs = np.arange(1, n)
        var_exact = g0 / n * (1 + 2 * np.sum((1 - hs / n) * phi**hs))
        L = int(math.floor(4 * (n / 100) ** (2 / 9)))
        se_nw = np.sqrt(nw_lrv(X, L) / n)
        se_bm = batch_se(X, B)
        tb = stats.t.ppf(1 - ALPHA / 2, B - 1)
        tn = stats.t.ppf(1 - ALPHA / 2, n - 1)
        naive = np.abs(xb) <= tn * s / math.sqrt(n)
        known = np.abs(xb) <= Z * math.sqrt(var_exact)
        nw = np.abs(xb) <= Z * se_nw
        bm = np.abs(xb) <= tb * se_bm
        row = {"phi": phi, "n": n, "L_nw": L, "B": B,
               "inflation_exact": var_exact * n / g0,
               "naive": float(naive.mean()), "nw": float(nw.mean()), "bm": float(bm.mean()),
               "known": mc_check(int(known.sum()), M_TS, 1 - ALPHA),
               "naive_limit": float(2 * stats.norm.cdf(Z * math.sqrt((1 - phi) / (1 + phi))) - 1),
               "nw_se_ratio_median": float(np.median(se_nw) / math.sqrt(var_exact)),
               "bm_se_ratio_median": float(np.median(se_bm) / math.sqrt(var_exact))}
        if phi == 0.0:
            row["naive_check"] = mc_check(int(naive.sum()), M_TS, 1 - ALPHA)
        ts["rows"].append(row)
        if phi == 0.5 and n == 1000:
            # сверка Ньюи–Уэста со statsmodels на одном ряде
            import statsmodels.api as sm

            x0 = X[0]
            res = sm.OLS(x0, np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": False})
            ts["statsmodels_se"] = float(res.bse[0])
            ts["own_se"] = float(se_nw[0])
            chk("nw_statsmodels", abs(res.bse[0] - se_nw[0]) < 1e-10)
            np.save(__import__("os").path.join(__import__("common").DATA, "ar1_phi05.npy"), X[:3])
# кривая наивного предела
phis = np.linspace(-0.9, 0.95, 200)
ts["naive_limit_curve"] = {"phi": phis,
                           "cover": 2 * stats.norm.cdf(Z * np.sqrt((1 - phis) / (1 + phis))) - 1}
chk("naive_phi0_ok", ts["rows"][1]["naive_check"]["covered"])
out["ar1"] = ts

# ===================================================================== 13.3b logistic map
N_LOG, M_LOG, CHL = 2000, 10000, 2500
NB = 53
lg = {"n": N_LOG, "M": M_LOG, "B": B,
      "x": {"mean": 0.5, "gamma0": 1 / 8, "lrv": 1 / 8},
      "x2": {"mean": 3 / 8, "gamma0": 17 / 128, "gamma1": -1 / 32, "lrv": 9 / 128},
      "lyap": {"mean": math.log(2)}}
res = {k: {"naive": 0, "nw": 0, "bm": 0, "known": 0} for k in ("x", "x2", "lyap")}
g0_est, g1_est, gbar = [], [], []
float_res = {"naive": 0, "bm": 0}
w = 2.0 ** -np.arange(1, NB + 1)
L = int(math.floor(4 * (N_LOG / 100) ** (2 / 9)))
tb = stats.t.ppf(1 - ALPHA / 2, B - 1)
tn = stats.t.ppf(1 - ALPHA / 2, N_LOG - 1)
for c in range(M_LOG // CHL):
    bits = R.integers(0, 2, (CHL, N_LOG + NB), dtype=np.int8)
    th = np.zeros((CHL, N_LOG))
    for k in range(1, NB + 1):
        th += bits[:, k: k + N_LOG] * w[k - 1]
    x = np.sin(np.pi * th) ** 2
    obs = {"x": x, "x2": x**2, "lyap": np.log(np.abs(4 * np.cos(2 * np.pi * th)))}
    for k, Y in obs.items():
        mu = lg[k]["mean"]
        ym = Y.mean(1)
        s = Y.std(1, ddof=1)
        res[k]["naive"] += int((np.abs(ym - mu) <= tn * s / math.sqrt(N_LOG)).sum())
        res[k]["nw"] += int((np.abs(ym - mu) <= Z * np.sqrt(np.maximum(nw_lrv(Y, L), 0) / N_LOG)).sum())
        res[k]["bm"] += int((np.abs(ym - mu) <= tb * batch_se(Y, B)).sum())
        if k != "lyap":
            res[k]["known"] += int((np.abs(ym - mu) <= Z * math.sqrt(lg[k]["lrv"] / N_LOG)).sum())
    Yc = obs["x2"] - 3 / 8
    g0_est.append((Yc**2).mean(1))
    g1_est.append((Yc[:, 1:] * Yc[:, :-1]).mean(1))
    gbar.append(obs["x2"].mean(1))
    if c == 0:
        # те же стартовые точки, итерации в плавающей арифметике
        xf = np.empty((CHL, N_LOG))
        xf[:, 0] = x[:, 0]
        for t in range(1, N_LOG):
            xf[:, t] = 4 * xf[:, t - 1] * (1 - xf[:, t - 1])
        Yf = xf**2
        ym = Yf.mean(1)
        float_res["naive"] = float((np.abs(ym - 3 / 8) <= tn * Yf.std(1, ddof=1) / math.sqrt(N_LOG)).mean())
        float_res["bm"] = float((np.abs(ym - 3 / 8) <= tb * batch_se(Yf, B)).mean())
        float_res["M"] = CHL
        float_res["max_dev_t60"] = float(np.abs(xf[:, 60] - x[:, 60]).max())
        float_res["median_dev_t60"] = float(np.median(np.abs(xf[:, 60] - x[:, 60])))
        np.save(__import__("os").path.join(__import__("common").DATA, "logistic_x.npy"), x[:2])
g0_est, g1_est, gbar = map(np.concatenate, (g0_est, g1_est, gbar))
for k in res:
    for m in ("naive", "nw", "bm", "known"):
        if k == "lyap" and m == "known":
            continue
        lg[k][f"cover_{m}"] = res[k][m] / M_LOG
for k in ("x", "x2"):
    lg[k]["known_check"] = mc_check(res[k]["known"], M_LOG, 1 - ALPHA)
lg["x2"]["gamma0_est"] = {"mc_mean": float(g0_est.mean()), "mc_mean_se": float(g0_est.std(ddof=1) / math.sqrt(M_LOG)),
                          "mean": 17 / 128}
lg["x2"]["gamma1_est"] = {"mc_mean": float(g1_est.mean()), "mc_mean_se": float(g1_est.std(ddof=1) / math.sqrt(M_LOG)),
                          "mean": -1 / 32}
nvar = N_LOG * (gbar - 3 / 8) ** 2
lg["x2"]["nvar_mc"] = float(nvar.mean())
lg["x2"]["nvar_mc_se"] = float(nvar.std(ddof=1) / math.sqrt(M_LOG))
lg["x2"]["nvar_formula"] = 17 / 128 + 2 * (1 - 1 / N_LOG) * (-1 / 32)
lg["x2"]["naive_limit"] = float(2 * stats.norm.cdf(Z * math.sqrt(17 / 9)) - 1)
lg["float"] = float_res
out["logistic"] = lg

# ===================================================================== 13.4 ML
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ml = {}
NTR, NPOOL = 2000, 200000
Xall, yall = make_classification(n_samples=NTR + NPOOL, n_features=20, n_informative=6, n_redundant=4,
                                 flip_y=0.05, class_sep=0.8, random_state=int(R.integers(0, 2**31 - 1)))
Xtr, ytr, Xp, yp = Xall[:NTR], yall[:NTR], Xall[NTR:], yall[NTR:]
mA = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
mB = DecisionTreeClassifier(max_depth=6, random_state=0).fit(Xtr, ytr)
cA = (mA.predict(Xp) == yp).astype(np.int8)
cB = (mB.predict(Xp) == yp).astype(np.int8)
accA, accB = float(cA.mean()), float(cB.mean())
ml.update({"n_train": NTR, "n_pool": NPOOL, "accA": accA, "accB": accB, "delta": accA - accB,
           "corr_AB": float(np.corrcoef(cA, cB)[0, 1]),
           "p_disc_10": float(((cA == 1) & (cB == 0)).mean()), "p_disc_01": float(((cA == 0) & (cB == 1)).mean())})
M_ML = 10000
rows = []
for m in (50, 200, 1000):
    idx = R.integers(0, NPOOL, (M_ML, m))
    a, b = cA[idx], cB[idx]
    xa = a.sum(1)
    row = {"m": m}
    k = np.arange(m + 1)
    pm = stats.binom.pmf(k, m, accA)
    for name, f in (("wald", wald), ("wilson", wilson), ("cp", cp)):
        lo, hi = f(xa, m)
        lo_all, hi_all = f(k, m)
        exact = float((pm * ((lo_all <= accA) & (accA <= hi_all))).sum())
        row[name] = mc_check(int(((lo <= accA) & (accA <= hi)).sum()), M_ML, exact)
        row[f"{name}_width"] = float(np.mean(hi - lo))
    dd = (a - b).astype(float)
    dm = dd.mean(1)
    se_p = dd.std(1, ddof=1) / math.sqrt(m)
    pa, pb = a.mean(1), b.mean(1)
    se_u = np.sqrt(pa * (1 - pa) / m + pb * (1 - pb) / m)
    dlt = accA - accB
    row["paired_cover"] = float((np.abs(dm - dlt) <= Z * se_p).mean())
    row["unpaired_cover"] = float((np.abs(dm - dlt) <= Z * se_u).mean())
    row["paired_width"] = float(np.mean(2 * Z * se_p))
    row["unpaired_width"] = float(np.mean(2 * Z * se_u))
    row["paired_excludes0"] = float((np.abs(dm) > Z * se_p).mean())
    row["unpaired_excludes0"] = float((np.abs(dm) > Z * se_u).mean())
    rows.append(row)
ml["rows"] = rows
ml["M"] = M_ML
# реальные данные
Xb, yb = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(Xb, yb, test_size=0.3, random_state=int(R.integers(0, 2**31 - 1)),
                                      stratify=yb)
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(Xtr, ytr)
kk = int((clf.predict(Xte) == yte).sum())
mm = len(yte)
ml["bc"] = {"n_total": len(yb), "n_test": mm, "correct": kk, "acc": kk / mm,
            "wald": list(map(float, wald(kk, mm))), "wilson": list(map(float, wilson(kk, mm))),
            "cp": [float(v) for v in cp(kk, mm)]}
out["ml"] = ml

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = len(checked)
out["total_violations"] = len(viol)
print("checks:", len(checked), "violations:", viol)
save("examples", out)
