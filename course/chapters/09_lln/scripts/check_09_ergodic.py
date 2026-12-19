"""check_09_ergodic.py — ЗБЧ для зависимых рядов и эргодичность.

  * AR(1), φ = 0.9, гауссов, стационарный старт: Var X̄_n — точная формула (сумма ковариаций) против MC,
    граница Th. 9.2, эффективный объём n(1−φ)/(1+φ); P(|X̄_n| > 0.1) = 2Φ̄(0.1/sd) точно (X̄_n гауссово) против MC;
  * неэргодический ряд X_t = Z + ε_t: P(|X̄_n| > 0.5) = 2Φ̄(0.5/√(1 + 1/n)) не → 0;
  * случайное блуждание: Var X̄_n = (n+1)(2n+1)/(6n) → ∞;
  * логистическое отображение x ↦ 4x(1−x) на ТОЧНЫХ орбитах (x = sin²(πθ), θ — удвоение с подкачкой битов):
    средние Биркгофа для g = x, x², 1{x < 0.1}, ln|f'(x)| против средних по инвариантной мере;
    n·Var(среднего) против формулы Грина–Кубо (точно, Fraction: 1/8 и 9/128);
  * нетипичные орбиты: неподвижная точка 3/4, цикл (5 ∓ √5)/8 со средним 5/8; удвоение в float64 → 0 за ≤ 53 шага.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, special, stats

from common import DATA, mc_check, rng, save

R = rng(8)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- AR(1) ---------------------------------------------------------------------------------------
PHI = 0.9
G0 = 1 / (1 - PHI**2)


def var_mean_ar(n, phi=PHI):
    h = np.arange(1, n)
    g0 = 1 / (1 - phi**2)
    return g0 / n**2 * (n + 2 * np.sum((n - h) * phi**h))


def th92_bound(n, phi=PHI):
    h = np.arange(0, n)
    g0 = 1 / (1 - phi**2)
    return 2 / n * np.sum(g0 * phi**h)


M, NMAX = 4000, 10_000
x = R.standard_normal(M) * math.sqrt(G0)
S = np.zeros(M)
ar_rows = []
checkpoints = {100, 1000, 10_000}
path_keep = np.empty(NMAX)
run_mean_keep = np.empty((5, NMAX), dtype=np.float32)
for t in range(NMAX):
    if t > 0:
        x = PHI * x + R.standard_normal(M)
    S += x
    path_keep[t] = x[0]
    run_mean_keep[:, t] = S[:5] / (t + 1)
    n = t + 1
    if n in checkpoints:
        xb = S / n
        v = var_mean_ar(n)
        p_true = 2 * stats.norm.sf(0.1 / math.sqrt(v))
        p_iid = 2 * stats.norm.sf(0.1 / math.sqrt(G0 / n))
        var_mc = float(xb.var(ddof=1))
        ar_rows.append({"n": n, "var_exact": v, "var_mc": var_mc, "var_ratio": var_mc / v,
                        "nvar": n * v, "bound": th92_bound(n), "iid_var": G0 / n, "n_eff": G0 / v,
                        "P_exact": p_true, "P_iid": p_iid, "check": mc_check(int((np.abs(xb) > 0.1).sum()), M, p_true)})
        chk("th92_bound", th92_bound(n) >= v)
        chk("var_mc_close", abs(var_mc / v - 1) < 4 * math.sqrt(2 / M))
out["ar1"] = {"phi": PHI, "gamma0": G0, "long_run": 1 / (1 - PHI) ** 2, "ratio_lr_g0": (1 + PHI) / (1 - PHI),
              "M": M, "rows": ar_rows}

# ---------- неэргодический ряд и случайное блуждание -----------------------------------------------------
ne = []
for n in (10, 100, 1000):
    Z = R.standard_normal(20_000)
    xb = Z + R.standard_normal((20_000, n)).mean(axis=1)
    p_true = float(2 * stats.norm.sf(0.5 / math.sqrt(1 + 1 / n)))
    ne.append({"n": n, "P_exact": p_true, "check": mc_check(int((np.abs(xb) > 0.5).sum()), 20_000, p_true)})
out["nonergodic"] = {"rows": ne, "limit": float(2 * stats.norm.sf(0.5))}
rw = []
for n in (10, 100, 1000):
    steps = R.standard_normal((5000, n))
    xb = np.cumsum(steps, axis=1).mean(axis=1)
    v = (n + 1) * (2 * n + 1) / (6 * n)
    p_true = float(2 * stats.norm.sf(1 / math.sqrt(v)))
    rw.append({"n": n, "var_exact": v, "P_exact": p_true, "check": mc_check(int((np.abs(xb) > 1).sum()), 5000, p_true)})
out["random_walk"] = {"rows": rw}

# ---------- логистическое отображение: точные орбиты -----------------------------------------------------
MASK = (1 << 53) - 1
MO, NO = 2000, 10_000
kk = R.integers(0, 1 << 53, MO, dtype=np.int64)
acc = {g: np.zeros(MO) for g in ("x", "x2", "ind", "lyap")}
traj_keep = np.empty((4, NO), dtype=np.float32)
for t in range(NO):
    th = kk.astype(np.float64) * 2.0**-53
    xx = np.sin(np.pi * th) ** 2
    acc["x"] += xx
    acc["x2"] += xx * xx
    acc["ind"] += xx < 0.1
    acc["lyap"] += np.log(np.abs(4 - 8 * xx))
    traj_keep[:, t] = acc["x"][:4] / (t + 1)
    kk = ((kk << 1) & MASK) | R.integers(0, 2, MO, dtype=np.int64)
# Грина–Кубо: x = 1/2 − c₁/2, x² = 3/8 − c₁/2 + c₂/8, c_k = cos(2πkθ), E c_a c_b = δ_ab/2, сдвиг c_k → c_{2k}
gk_x = Fr(1, 4) * Fr(1, 2)
C0 = (Fr(1, 4) + Fr(1, 64)) * Fr(1, 2)
C1 = (Fr(1, 8) * Fr(-1, 2)) * Fr(1, 2)
gk_x2 = C0 + 2 * C1
chk("gk_x2_value", gk_x2 == Fr(9, 128))
truth = {"x": 0.5, "x2": 3 / 8, "ind": 2 / math.pi * math.asin(math.sqrt(0.1)), "lyap": math.log(2)}
nvar_exact = {"x": float(gk_x), "x2": float(C0 + 2 * C1 * (1 - Fr(1, NO)))}
logi = {}
for g, s in acc.items():
    a = s / NO
    row = {"mc_mean": float(a.mean()), "mc_mean_se": float(a.std(ddof=1) / math.sqrt(MO)), "mean": truth[g],
           "nvar_mc": float(NO * a.var(ddof=1)), "min_avg": float(a.min()), "max_avg": float(a.max())}
    if g in nvar_exact:
        row["nvar_exact"] = nvar_exact[g]
        row["nvar_ratio"] = row["nvar_mc"] / nvar_exact[g]
        chk("green_kubo", abs(row["nvar_ratio"] - 1) < 4 * math.sqrt(2 / MO))
    logi[g] = row
# ln|f'| — кограница: Σ ln|f'(x_t)| = n ln 2 + ln|sin 2πθ_n| − ln|sin 2πθ_0|, θ_n ⊥ θ_0 при n ≥ 53,
# Var ln|sin πU| = π²/12 ⇒ n²·Var(среднего) = π²/6
m1 = integrate.quad(lambda u: math.log(math.sin(math.pi * u)), 0, 1, points=[0.5], limit=200)[0]
m2 = integrate.quad(lambda u: math.log(math.sin(math.pi * u)) ** 2, 0, 1, points=[0.5], limit=200)[0]
chk("logsin_moments", abs(m1 + math.log(2)) < 1e-9 and abs(m2 - m1**2 - math.pi**2 / 12) < 1e-8)
logi["lyap"]["n2var_mc"] = logi["lyap"]["nvar_mc"] * NO
logi["lyap"]["n2var_exact"] = math.pi**2 / 6
logi["lyap"]["n2var_ratio"] = logi["lyap"]["n2var_mc"] / (math.pi**2 / 6)
chk("lyap_coboundary", abs(logi["lyap"]["n2var_ratio"] - 1) < 0.15)
out["logistic"] = {"M": MO, "n": NO, "stats": logi, "gk_x": gk_x, "gk_x2": gk_x2, "C0_x2": C0, "C1_x2": C1}
np.savez_compressed(f"{DATA}/ergodic_paths.npz", ar_path=path_keep[:500], ar_means=run_mean_keep,
                    logi_means=traj_keep)

# ---------- нетипичные орбиты ---------------------------------------------------------------------------
fix = math.sin(math.pi / 3) ** 2
cyc = [math.sin(math.pi * k / 5) ** 2 for k in (1, 2, 4, 3)]
chk("fixed_point", abs(fix - 0.75) < 1e-15 and abs(4 * fix * (1 - fix) - fix) < 1e-15)
chk("cycle_values", abs(cyc[0] - (5 - math.sqrt(5)) / 8) < 1e-15 and abs(cyc[1] - (5 + math.sqrt(5)) / 8) < 1e-15)
chk("cycle_period2", abs(4 * cyc[0] * (1 - cyc[0]) - cyc[1]) < 1e-14 and abs(4 * cyc[1] * (1 - cyc[1]) - cyc[0]) < 1e-14)
th = Fr(1, 5)
seq = []
for _ in range(4):
    seq.append(th)
    th = (2 * th) % 1
chk("theta_period4", th == Fr(1, 5))
# удвоение в float64: random() = k·2^{-53} ⇒ ноль не позже чем через 53 шага
u = R.random(10_000)
steps_to_zero = np.zeros(u.size, dtype=np.int64)
cur = u.copy()
for s in range(1, 70):
    cur = (2 * cur) % 1.0
    newly = (cur == 0) & (steps_to_zero == 0)
    steps_to_zero[newly] = s
chk("float_doubling_dies", bool(np.all((steps_to_zero > 0) & (steps_to_zero <= 53))))
# логистика в float64: средние по 10⁵ шагам от случайных стартов (теневой эффект — не доказывается)
fl = []
for x0 in R.random(5):
    xv = float(x0)
    s1 = 0.0
    for _ in range(100_000):
        xv = 4 * xv * (1 - xv)
        s1 += xv
    fl.append(s1 / 100_000)
out["atypical"] = {"fixed": 0.75, "cycle": [(5 - math.sqrt(5)) / 8, (5 + math.sqrt(5)) / 8], "cycle_mean": 5 / 8,
                   "float_doubling_max_steps": int(steps_to_zero.max()),
                   "float_doubling_median_steps": float(np.median(steps_to_zero)),
                   "float_logistic_means": fl, "float_logistic_max_dev": float(max(abs(v - 0.5) for v in fl))}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
for r in ar_rows:
    print({k: v for k, v in r.items() if k != "check"}, r["check"]["p_hat"], r["check"]["covered"])
print([(r["n"], r["P_exact"], r["check"]["p_hat"], r["check"]["covered"]) for r in ne])
print([(r["n"], r["P_exact"], r["check"]["p_hat"], r["check"]["covered"]) for r in rw])
for g, r in logi.items():
    print(g, r, (r["mc_mean"] - r["mean"]) / r["mc_mean_se"])
print(out["atypical"], viol)
save("ergodic", out)
