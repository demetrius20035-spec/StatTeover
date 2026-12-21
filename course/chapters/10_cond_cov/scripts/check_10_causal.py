"""check_10_causal.py — линейная зависимость против причинной.

  * Утв. 10.14 (конфаундер): Z → X, Z → Y, X → Y с эффектом β. Точно (Fraction): наивный наклон
    Cov(X,Y)/Var X = β + ca/(a²+1), коэффициенты регрессии Y ~ X + Z = (β, c). MC (2000 × n = 1000):
    средние наклонов, эффект вмешательства E[Y | do(X=1)] − E[Y | do(X=0)];
  * Утв. 10.15 (коллайдер): X ⊥ Y, C = X + Y + ε: частная корреляция при фиксированном C равна −1/2 точно;
    отбор C > 1 (MC); бинарный парадокс Берксона — точно;
  * Утв. 10.16, Th. 10.5 в действии (Симпсон, непрерывный): внутригрупповой наклон −1, общий — 1/11 (точно и MC);
  * ложная регрессия: независимые случайные блуждания против независимых шумов; P(|r| > 0.5), частота
    отвержения «нуля корреляции» t-критерием на уровне 5%; разности рядов — уровень сверяется с 0.05.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(4)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- конфаундер ---------------------------------------------------------------------------------
def scm_exact(a, c, b):
    vx = a * a + 1
    cxy = b * vx + c * a
    vy = b * b * vx + c * c + 2 * b * c * a + 1
    # регрессия Y на (X, Z): решаем [[Var X, Cov XZ],[Cov XZ, Var Z]] (bx, bz) = (Cov XY, Cov ZY)
    cxz, vz, czy = a, Fr(1), b * a + c
    det = vx * vz - cxz * cxz
    bx = (cxy * vz - cxz * czy) / det
    bz = (vx * czy - cxz * cxy) / det
    return {"naive_slope": cxy / vx, "corr2": cxy * cxy / (vx * vy), "adj_bx": bx, "adj_bz": bz, "VarX": vx, "VarY": vy}


conf = []
for a, c, b in ((Fr(1), Fr(2), Fr(0)), (Fr(1), Fr(2), Fr(-1, 2))):
    ex = scm_exact(a, c, b)
    chk("adjusted_recovers_beta", ex["adj_bx"] == b and ex["adj_bz"] == c)
    chk("naive_formula", ex["naive_slope"] == b + c * a / (a * a + 1))
    M, n = 2000, 1000
    naive, adj, do_eff = np.empty(M), np.empty(M), np.empty(M)
    af, cf, bf = float(a), float(c), float(b)
    for i in range(M):
        Z = R.standard_normal(n)
        X = af * Z + R.standard_normal(n)
        Y = bf * X + cf * Z + R.standard_normal(n)
        naive[i] = np.cov(X, Y)[0, 1] / X.var(ddof=1)
        D = np.column_stack([np.ones(n), X, Z])
        adj[i] = np.linalg.lstsq(D, Y, rcond=None)[0][1]
        # вмешательство: X задаётся извне, уравнение для X «вырезано»
        Z2 = R.standard_normal(n)
        e2 = R.standard_normal(n)
        y1 = bf * 1.0 + cf * Z2 + e2
        y0 = bf * 0.0 + cf * Z2 + e2
        do_eff[i] = (y1 - y0).mean()
    conf.append({"a": a, "c": c, "beta": b, "exact": ex, "corr": math.sqrt(float(ex["corr2"])) * (1 if ex["naive_slope"] > 0 else -1),
                 "naive": {"mc_mean": float(naive.mean()), "mc_mean_se": float(naive.std(ddof=1) / math.sqrt(M)), "mean": float(ex["naive_slope"])},
                 "adjusted": {"mc_mean": float(adj.mean()), "mc_mean_se": float(adj.std(ddof=1) / math.sqrt(M)), "mean": float(b)},
                 "do_effect": float(do_eff.mean()), "sd_naive": float(naive.std(ddof=1)), "sd_adj": float(adj.std(ddof=1))})
    chk("do_effect_exact", abs(do_eff.mean() - float(b)) < 1e-12)
out["confounder"] = conf

# ---------- коллайдер -------------------------------------------------------------------------------
r_xc = r_yc = 1 / math.sqrt(3)
partial_exact = Fr(0 - 1, 3) / (1 - Fr(1, 3))                     # (ρ_XY − ρ_XC ρ_YC)/(1 − ρ²_XC), ρ²_XC = 1/3
chk("collider_partial", partial_exact == Fr(-1, 2))
n = 200_000
X = R.standard_normal(n)
Y = R.standard_normal(n)
C = X + Y + R.standard_normal(n)
D = np.column_stack([np.ones(n), C])
ex_ = X - D @ np.linalg.lstsq(D, X, rcond=None)[0]
ey_ = Y - D @ np.linalg.lstsq(D, Y, rcond=None)[0]
r_part = float(np.corrcoef(ex_, ey_)[0, 1])
sel = C > 1
r_sel = float(np.corrcoef(X[sel], Y[sel])[0, 1])
r_all = float(np.corrcoef(X, Y)[0, 1])
out["collider"] = {"partial_exact": partial_exact, "resid_corr": r_part,
                   "fisher_z": float((math.atanh(r_part) - math.atanh(-0.5)) * math.sqrt(n - 4)),
                   "r_all": r_all, "r_selected": r_sel, "share_selected": float(sel.mean()), "n": n}
sample = np.stack([X[:3000], Y[:3000], C[:3000]])
np.save(f"{DATA}/collider.npy", sample)
# бинарный Берксон: болезни A (0.1) и B (0.2) независимы; госпитализируют при A или B
pA, pB = Fr(1, 10), Fr(1, 5)
pH = 1 - (1 - pA) * (1 - pB)
pA_H = pA / pH
pA_HB = pA * pB / pB                                               # P(A | B, H) = P(A | B) = P(A)
pA_HnB = pA * (1 - pB) / (pA * (1 - pB))                            # P(A | не B, H) = 1
pB_H = pB / pH
pAB_H = pA * pB / pH
cov_H = pAB_H - pA_H * pB_H
corr_H = cov_H / ((pA_H * (1 - pA_H)) ** 0.5 * (pB_H * (1 - pB_H)) ** 0.5)
chk("berkson_negative", cov_H < 0 and pA_HB == pA and pA_HnB == 1)
out["berkson"] = {"pA": pA, "pB": pB, "pH": pH, "pA_given_H": pA_H, "pA_given_H_B": pA_HB, "pA_given_H_notB": pA_HnB,
                  "cov_given_H": cov_H, "corr_given_H": float(corr_H)}

# ---------- Симпсон, непрерывный ----------------------------------------------------------------------
# Z ∈ {0,1,2} равновероятно; X | Z ~ N(2Z, 1); Y = 3Z − X + ε, ε ~ N(0, 1)
VarZ = Fr(2, 3)
E_cov = Fr(-1)                                                      # Cov(X, Y | Z) = −Var(X | Z)
cov_E = 2 * 1 * VarZ                                                # Cov(2Z, Z)
cov_tot = E_cov + cov_E
VarX = 1 + 4 * VarZ
slope_tot = cov_tot / VarX
chk("simpson_slope", slope_tot == Fr(1, 11))
n = 300_000
Zs = R.integers(0, 3, n)
Xs = 2 * Zs + R.standard_normal(n)
Ys = 3 * Zs - Xs + R.standard_normal(n)
slope_mc = float(np.cov(Xs, Ys)[0, 1] / Xs.var(ddof=1))
within = [float(np.polyfit(Xs[Zs == k], Ys[Zs == k], 1)[0]) for k in range(3)]
# SE наклона МНК (асимптотически): sd(остатков)/ (sd(X) √n)
res = Ys - (Ys.mean() + slope_mc * (Xs - Xs.mean()))
se_slope = float(res.std() / (Xs.std() * math.sqrt(n)))
out["simpson_cont"] = {"E_cov": E_cov, "cov_E": cov_E, "cov_total": cov_tot, "VarX": VarX, "slope": slope_tot,
                       "slope_z": (slope_mc - float(slope_tot)) / se_slope, "slope_mc": slope_mc, "within": within}
np.save(f"{DATA}/simpson.npy", np.stack([Xs[:3000], Ys[:3000], Zs[:3000].astype(float)]))
chk("simpson_within_negative", all(w < -0.9 for w in within))

# ---------- ложная регрессия --------------------------------------------------------------------------
spur = []
store = {}
for n in (50, 200, 1000, 5000):
    M = 2000
    a = np.cumsum(R.standard_normal((M, n)), axis=1)
    b = np.cumsum(R.standard_normal((M, n)), axis=1)

    def rows_corr(u, v):
        u = u - u.mean(axis=1, keepdims=True)
        v = v - v.mean(axis=1, keepdims=True)
        return (u * v).sum(axis=1) / np.sqrt((u * u).sum(axis=1) * (v * v).sum(axis=1))

    r_rw = rows_corr(a, b)
    r_d = rows_corr(np.diff(a, axis=1), np.diff(b, axis=1))
    tcrit_r = lambda m: stats.t.isf(0.025, m - 2) / math.sqrt(m - 2 + stats.t.isf(0.025, m - 2) ** 2)
    rc = tcrit_r(n)
    rc_d = tcrit_r(n - 1)
    a5 = 0.5
    p_iid = float(2 * stats.t.sf(a5 * math.sqrt(n - 2) / math.sqrt(1 - a5**2), n - 2))
    spur.append({"n": n, "P_abs_gt05_rw": float((np.abs(r_rw) > a5).mean()), "P_abs_gt05_iid": p_iid,
                 "reject_rw": float((np.abs(r_rw) > rc).mean()), "sd_r_rw": float(r_rw.std(ddof=1)),
                 "reject_diff": mc_check(int((np.abs(r_d) > rc_d).sum()), M, 0.05), "r_crit": rc})
    store[f"r_{n}"] = r_rw
    if n == 1000:
        store["paths"] = np.stack([a[0], b[0]])
out["spurious"] = {"M": 2000, "rows": spur}
np.savez_compressed(f"{DATA}/spurious.npz", **store)
chk("spurious_not_shrinking", spur[-1]["sd_r_rw"] > 0.8 * spur[0]["sd_r_rw"])

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for r in conf:
    print({k: v for k, v in r.items() if k != "exact"}, {k: float(v) for k, v in r["exact"].items()})
print(out["collider"], out["berkson"])
print(out["simpson_cont"])
for r in spur:
    print({k: v for k, v in r.items() if k != "reject_diff"}, r["reject_diff"]["p_hat"])
print(viol)
save("causal", out)
