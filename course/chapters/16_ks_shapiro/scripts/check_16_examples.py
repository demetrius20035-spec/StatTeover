"""check_16_examples.py — примеры главы 16 (раздел 16.6).

16.1 (канонический) Проверка генератора случайных чисел: RANDU проходит одномерные КС и χ²,
     но проваливает КС для производной статистики троек; PCG64 — проходит обе.
16.2 (из жизни) Предварительная проверка нормальности перед t-критерием: размер двухэтапной
     процедуры «Шапиро–Уилк → t или Манн–Уитни» и условный размер t после «прошёл проверку».
16.3 (временные ряды и хаос) КС для зависимых наблюдений: AR(1) с известным маргинальным законом
     (инфляция дисперсии F_n в точке — формула через arcsin), орбита логистического отображения.
16.4 (ML) Дрейф данных: двухвыборочный КС при больших n и множестве признаков; калибровка
     вероятностного прогноза через PIT.
"""
import math
import os
import warnings

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

warnings.filterwarnings("ignore", category=RuntimeWarning)
R = rng(4)
ALPHA = 0.05
out = {"alpha": ALPHA}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = bool(ok)
    if not ok:
        viol[name] = True
        print("НАРУШЕНИЕ:", name)


def ks_stat(u):
    u = np.sort(u, -1)
    n = u.shape[-1]
    i = np.arange(1, n + 1)
    return np.maximum((i / n - u).max(-1), (u - (i - 1) / n).max(-1))


# ------------------------------------------------------------------ 16.1 RANDU
def randu(n, seed=1):
    x = np.empty(n, dtype=np.int64)
    v = seed
    for k in range(n):
        v = (65539 * v) % (1 << 31)
        x[k] = v
    return x


N = 30000
xr = randu(N)
ur = xr / 2 ** 31
# точное соотношение x_{k+2} = 6 x_{k+1} − 9 x_k (mod 2^31)
rel = (xr[2:] - 6 * xr[1:-1] + 9 * xr[:-2]) % (1 << 31)
up = rng(40).random(N)


def gen_tests(u):
    n1 = 10000
    v = np.mod(9 * u[:-2] - 6 * u[1:-1] + u[2:], 1.0)[:n1]
    v = np.where(v > 1 - 1e-9, 0.0, v)  # 1 − ε ≡ 0 по модулю 1
    cnt = np.bincount(np.minimum((u[:n1] * 20).astype(int), 19), minlength=20)
    return {"ks_1d": float(stats.kstest(u[:n1], "uniform").pvalue),
            "chi2_1d": float(stats.chisquare(cnt).pvalue),
            "ks_pairs_sum": float(stats.kstest(u[:n1:2] + u[1:n1:2], stats.triang(c=0.5, scale=2).cdf).pvalue),
            "ks_triples": float(stats.kstest(v, "uniform").pvalue),
            "D_triples": float(stats.kstest(v, "uniform").statistic),
            "v_max": float(v.max())}


ex1 = {"N": N, "relation_max": int(rel.max()), "randu": gen_tests(ur), "pcg64": gen_tests(up)}
chk("randu_relation", rel.max() == 0)
chk("randu_1d_passes", ex1["randu"]["ks_1d"] > 0.01 and ex1["randu"]["chi2_1d"] > 0.01)
chk("randu_triples_fail", ex1["randu"]["ks_triples"] < 1e-100)
chk("pcg_triples_pass", ex1["pcg64"]["ks_triples"] > 0.01)
# плоскости: 9u_k − 6u_{k+1} + u_{k+2} принимает лишь целые значения
ints = np.round(9 * ur[:-2] - 6 * ur[1:-1] + ur[2:]).astype(int)
ex1["n_planes"] = int(len(np.unique(ints)))
np.save(os.path.join(DATA, "randu_triples.npy"), ur[:3000])
out["rng"] = ex1

# ------------------------------------------------------------------ 16.2 предварительная проверка
pre = {"rows": [], "M": 20000}


def two_stage(gen, n, M):
    x = gen((M, n))
    y = gen((M, n))
    swx = stats.shapiro(x, axis=1).pvalue > ALPHA
    swy = stats.shapiro(y, axis=1).pvalue > ALPHA
    passed = swx & swy
    pt = stats.ttest_ind(x, y, axis=1).pvalue
    pu = stats.mannwhitneyu(x, y, axis=1, alternative="two-sided").pvalue
    pf = np.where(passed, pt, pu)
    return {"pass_rate": float(passed.mean()),
            "t_size": float((pt <= ALPHA).mean()),
            "mw_size": float((pu <= ALPHA).mean()),
            "two_stage_size": float((pf <= ALPHA).mean()),
            "t_size_given_pass": float((pt[passed] <= ALPHA).mean()) if passed.any() else None,
            "t_size_given_fail": float((pt[~passed] <= ALPHA).mean()) if (~passed).any() else None,
            "n_pass": int(passed.sum())}


def one_stage(gen, n, M):
    x = gen((M, n))
    passed = stats.shapiro(x, axis=1).pvalue > ALPHA
    mu = MEANS[gen]
    tt = stats.ttest_1samp(x, mu, axis=1)
    pt = tt.pvalue
    rej_pass = passed & (pt <= ALPHA)
    pw = stats.wilcoxon(x - mu, axis=1).pvalue
    return {"pass_rate": float(passed.mean()),
            "t_size": float((pt <= ALPHA).mean()),
            "wilcoxon_size": float((pw <= ALPHA).mean()),
            "two_stage_size": float((np.where(passed, pt, pw) <= ALPHA).mean()),
            "t_size_given_pass": float((pt[passed] <= ALPHA).mean()),
            "t_size_given_fail": float((pt[~passed] <= ALPHA).mean()) if (~passed).any() else None,
            "left_share_given_pass": float((tt.statistic[rej_pass] < 0).mean()) if rej_pass.any() else None,
            "mean_t_given_pass": float(tt.statistic[passed].mean()),
            "n_pass": int(passed.sum())}


g_norm = lambda s: R.normal(0, 1, s)  # noqa: E731
g_exp = lambda s: R.exponential(1.0, s)  # noqa: E731
g_ln = lambda s: R.lognormal(0, 1.0, s)  # noqa: E731
g_unif = lambda s: R.random(s)  # noqa: E731
MEANS = {g_norm: 0.0, g_exp: 1.0, g_ln: math.exp(0.5), g_unif: 0.5}
for name, g in [("normal", g_norm), ("exp", g_exp), ("lognormal", g_ln), ("uniform", g_unif)]:
    n = 15
    r1 = one_stage(g, n, pre["M"])
    r2 = two_stage(g, n, pre["M"])
    pre["rows"].append({"dist": name, "n": n, "one": r1, "two": r2})
pre["by"] = {r["dist"]: r for r in pre["rows"]}
# для нормальных данных W не зависит от (x̄, s) (теорема Басу), поэтому условный размер t равен номиналу
pre["normal_cond_mc"] = mc_check(int(round(pre["by"]["normal"]["one"]["t_size_given_pass"]
                                           * pre["by"]["normal"]["one"]["n_pass"])),
                                 pre["by"]["normal"]["one"]["n_pass"], ALPHA)
# независимость W и t при нормальных данных: корреляция рангов
xx = R.normal(0, 1, (20000, 15))
W = stats.shapiro(xx, axis=1).statistic
T = np.abs(stats.ttest_1samp(xx, 0, axis=1).statistic)
pre["basu_spearman"] = float(stats.spearmanr(W, T).statistic)
xe = R.exponential(1, (20000, 15))
We = stats.shapiro(xe, axis=1).statistic
Te = stats.ttest_1samp(xe, 1.0, axis=1).statistic
pre["exp_spearman_W_t"] = float(stats.spearmanr(We, Te).statistic)
chk("exp_cond_size_distorted", pre["by"]["exp"]["one"]["t_size_given_pass"] > 0.06)
out["pretest"] = pre

# ------------------------------------------------------------------ 16.3a AR(1)
ar = {"n": 200, "M": 10000, "rows": []}


def kappa_median(phi, H=2000):
    """Var(√n(F_n(0) − 1/2)) / (1/4) для гауссовского AR(1): 1 + (4/π) Σ arcsin(φ^h)."""
    h = np.arange(1, H + 1)
    return 1 + 4 / math.pi * np.arcsin(phi ** h).sum()


for phi in [0.0, 0.3, 0.5, 0.7, 0.9]:
    n, Ma = ar["n"], ar["M"]
    sd = 1 / math.sqrt(1 - phi ** 2)
    e = R.normal(0, 1, (Ma, n))
    x = np.empty((Ma, n))
    x[:, 0] = e[:, 0] * sd
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    u = stats.norm.cdf(x / sd)
    D = ks_stat(u)
    Fm = (x <= 0).mean(1)
    kap = kappa_median(phi)
    # формула конечного n для Var(F_n(0)): (1/n²)[n/4 + 2 Σ_{h<n} (n−h) arcsin(φ^h)/(2π)]
    h = np.arange(1, n)
    var_fin = (n / 4 + 2 * ((n - h) * np.arcsin(phi ** h) / (2 * math.pi)).sum()) / n ** 2
    c = stats.kstwo.ppf(0.95, n)
    neff = max(2, int(round(n / kap)))
    row = {"phi": phi, "kappa": kap, "var_formula": var_fin,
           "var_mc": float(Fm.var(ddof=1)),
           "var_mc_se": float(Fm.var(ddof=1) * math.sqrt(2 / (Ma - 1))),
           "size_naive": float((D > c).mean()),
           "n_eff": neff,
           "size_neff": float((D > stats.kstwo.ppf(0.95, neff)).mean()),
           "size_thin": None}
    k = max(1, int(math.ceil(math.log(0.05) / math.log(phi)))) if phi > 0 else 1
    ut = u[:, ::k]
    row["thin_step"] = k
    row["thin_n"] = int(ut.shape[1])
    row["size_thin"] = float((ks_stat(ut) > stats.kstwo.ppf(0.95, ut.shape[1])).mean())
    ar["rows"].append(row)
    if phi == 0.0:
        ar["size_phi0_mc"] = mc_check(int(round(row["size_naive"] * Ma)), Ma, ALPHA)
ar["by"] = {f"p{int(r['phi'] * 10)}": r for r in ar["rows"]}
for r in ar["rows"]:
    ar["by"][f"p{int(r['phi'] * 10)}"]["var_z"] = (r["var_mc"] - r["var_formula"]) / r["var_mc_se"]
ar["var_max_absz"] = float(max(abs(r["var_z"]) for r in ar["rows"]))
chk("ar_var_formula", ar["var_max_absz"] < 3.5)
chk("ar_size_inflated", ar["by"]["p9"]["size_naive"] > 0.3)
out["ar1"] = ar

# ------------------------------------------------------------------ 16.3b логистическое отображение
lg = {"n": 1000, "M": 4000}
n, Ml = lg["n"], lg["M"]
Ltot = n + 60
b = R.integers(0, 2, (Ml, Ltot)).astype(np.float64)
theta = np.empty((Ml, Ltot))
theta[:, -1] = R.random(Ml)
for t in range(Ltot - 2, -1, -1):
    theta[:, t] = (b[:, t] + theta[:, t + 1]) / 2  # θ_t = 0.b_t b_{t+1}… ; θ_{t+1} = 2θ_t mod 1
theta = theta[:, :n]
xo = np.sin(math.pi * theta) ** 2
# сверка с прямой итерацией x_{t+1} = 4x_t(1 − x_t) на первых 20 шагах
xf = xo[:, 0].copy()
err = 0.0
for t in range(1, 21):
    xf = 4 * xf * (1 - xf)
    err = max(err, float(np.abs(xf - xo[:, t]).max()))
lg["forward_err_20"] = err
chk("logistic_exact_orbit", err < 1e-6)
u = 2 / math.pi * np.arcsin(np.sqrt(xo))  # F(x) для закона арксинуса
lg["tent_identity_err"] = float(np.abs(u - (1 - np.abs(1 - 2 * theta))).max())
D = ks_stat(u)
c = stats.kstwo.ppf(0.95, n)
lg["size_consecutive"] = float((D > c).mean())
lg["size_consecutive_se"] = math.sqrt(lg["size_consecutive"] * (1 - lg["size_consecutive"]) / Ml)
lg["corr_lag1_u"] = float(np.mean([np.corrcoef(r[:-1], r[1:])[0, 1] for r in u[:500]]))
lg["corr_lag1_x"] = float(np.mean([np.corrcoef(r[:-1], r[1:])[0, 1] for r in xo[:500]]))
ut = u[:, ::20]
lg["thin_step"] = 20
lg["thin_n"] = int(ut.shape[1])
lg["thin_mc"] = mc_check(int((ks_stat(ut) > stats.kstwo.ppf(0.95, ut.shape[1])).sum()), Ml, ALPHA)
# пары (u_t, u_{t+1}) лежат на графике отображения «палатка»: двумерная проверка
lg["pairs_on_tent_err"] = float(np.abs(u[:, 1:] - (1 - np.abs(1 - 2 * u[:, :-1]))).max())
np.save(os.path.join(DATA, "logistic_orbit.npy"), xo[0])
np.save(os.path.join(DATA, "logistic_D.npy"), D)
out["logistic"] = lg

# ------------------------------------------------------------------ 16.4a дрейф данных
dr = {"delta": 0.02, "rows": []}
delta = dr["delta"]
dr["D_true"] = float(2 * stats.norm.cdf(delta / 2) - 1)
for n in [1000, 5000, 20000, 100000, 500000]:
    reps = 200 if n <= 100000 else 40
    rej, Ds = 0, []
    for _ in range(reps):
        a = R.normal(0, 1, n)
        bb = R.normal(delta, 1, n)
        r = stats.ks_2samp(a, bb, method="asymp")
        rej += r.pvalue <= ALPHA
        Ds.append(r.statistic)
    dr["rows"].append({"n": n, "reps": reps, "reject": rej / reps, "mean_D": float(np.mean(Ds))})
dr["by"] = {f"n{r['n']}": r for r in dr["rows"]}
# 40 признаков без дрейфа, n = 20000: сколько «тревог» при 5 % и с поправками
F, n = 40, 20000
reps = 200
alarms, bonf, bh = [], [], []
for _ in range(reps):
    p = np.array([stats.ks_2samp(R.normal(0, 1, n), R.normal(0, 1, n), method="asymp").pvalue for _ in range(F)])
    alarms.append(int((p <= ALPHA).sum()))
    bonf.append(int((p <= ALPHA / F).sum()))
    ps = np.sort(p)
    ok = ps <= ALPHA * np.arange(1, F + 1) / F
    bh.append(int(np.nonzero(ok)[0].max() + 1) if ok.any() else 0)
dr["multi"] = {"F": F, "n": n, "reps": reps,
               "mean_alarms": float(np.mean(alarms)), "expected": F * ALPHA,
               "p_any_alarm": float(np.mean(np.array(alarms) > 0)),
               "p_any_bonf": float(np.mean(np.array(bonf) > 0)),
               "p_any_bh": float(np.mean(np.array(bh) > 0)),
               "p_any_theory": 1 - (1 - ALPHA) ** F}
out["drift"] = dr

# ------------------------------------------------------------------ 16.4b PIT
pit = {"n": 500, "rows": []}
n = pit["n"]
mu = R.normal(0, 2, n)
y = mu + R.normal(0, 1, n)
cases = [("calibrated", "откалиброван", 0.0, 1.0), ("overconfident", "самоуверен ($\\hat\\sigma=0.7\\sigma$)", 0.0, 0.7),
         ("underconfident", "осторожен ($\\hat\\sigma=1.4\\sigma$)", 0.0, 1.4),
         ("biased", "смещён на $0.3\\sigma$", 0.3, 1.0)]
hist = {}
for key, lab, bias, s in cases:
    u = stats.norm.cdf((y - (mu + bias)) / s)
    ks = stats.kstest(u, "uniform")
    pit["rows"].append({"case": key, "label": lab, "ks_D": float(ks.statistic), "ks_p": float(ks.pvalue),
                        "cvm_p": float(stats.cramervonmises(u, "uniform").pvalue),
                        "share_tails": float(((u < 0.1) | (u > 0.9)).mean())})
    hist[key] = np.histogram(u, bins=10, range=(0, 1))[0]
pit["by"] = {r["case"]: r for r in pit["rows"]}
np.savez(os.path.join(DATA, "pit_hist.npz"), **hist)
# мощность КС и КфМ против самоуверенного прогноза разной степени (n = 200, 2000 повторов)
pw = []
for s in [0.8, 0.9, 1.1, 1.25]:
    rk, rc = 0, 0
    for _ in range(1000):
        u = stats.norm.cdf(R.normal(0, 1, 200) / s)
        rk += stats.kstest(u, "uniform").pvalue <= ALPHA
        rc += stats.cramervonmises(u, "uniform").pvalue <= ALPHA
    pw.append({"s": s, "ks": rk / 1000, "cvm": rc / 1000})
pit["power"] = pw
chk("pit_calibrated_ok", pit["by"]["calibrated"]["ks_p"] > 0.01)
chk("pit_miscal_detected", all(pit["by"][k]["ks_p"] < 1e-3 for k in ["overconfident", "underconfident", "biased"]))
out["pit"] = pit

# ------------------------------------------------------------------ 16.3c гауссовость инноваций AR(1)
# Проверяем нормальность не самого ряда, а остатков подогнанной модели (МНК с константой).
inn = {"phi": 0.9, "n": 200, "M": 4000, "rows": []}
phi, n, Mi = inn["phi"], inn["n"], inn["M"]
for key, gen in [("normal", lambda s: R.normal(0, 1, s)),
                 ("t5", lambda s: R.standard_t(5, s) / math.sqrt(5 / 3)),
                 ("laplace", lambda s: R.laplace(0, 1 / math.sqrt(2), s))]:
    e = gen((Mi, n + 200))
    x = np.empty_like(e)
    x[:, 0] = e[:, 0]
    for t in range(1, n + 200):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    x = x[:, 200:]  # отбрасываем разгон
    y0, y1 = x[:, :-1], x[:, 1:]
    m0, m1 = y0.mean(1, keepdims=True), y1.mean(1, keepdims=True)
    ph = ((y0 - m0) * (y1 - m1)).sum(1) / ((y0 - m0) ** 2).sum(1)
    res = (y1 - m1) - ph[:, None] * (y0 - m0)
    p_res = stats.shapiro(res, axis=1).pvalue
    p_raw = stats.shapiro(x, axis=1).pvalue
    p_true = stats.shapiro(e[:, 201:], axis=1).pvalue
    inn["rows"].append({"innov": key, "sw_residuals": float((p_res <= ALPHA).mean()),
                        "sw_series": float((p_raw <= ALPHA).mean()),
                        "sw_true_innov": float((p_true <= ALPHA).mean()),
                        "phi_hat_mean": float(ph.mean())})
inn["by"] = {r["innov"]: r for r in inn["rows"]}
inn["res_size_mc"] = mc_check(int(round(inn["by"]["normal"]["sw_true_innov"] * Mi)), Mi, ALPHA)
chk("innov_residual_size_ok", abs(inn["by"]["normal"]["sw_residuals"] - ALPHA) < 0.015)
out["innovations"] = inn

out["checked"] = checked
out["violations"] = viol
out["n_checked"] = len(checked)
out["n_violations"] = len(viol)
print(f"проверок {len(checked)}, нарушений {len(viol)}")
save("examples", out)
