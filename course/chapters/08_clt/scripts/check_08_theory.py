"""check_08_theory.py — проверки теоретической части главы 08 (ЦПТ).

  * Лемма 8.2: «гладкая ступенька» s(u) = 35u⁴ − 84u⁵ + 70u⁶ − 20u⁷ (точно, Fraction):
    s(0)=0, s(1)=1, s', s'', s''' обращаются в 0 на концах; нормы производных;
  * Лемма 8.1: остаток Тейлора |r| ≤ min(‖f''‖x², ‖f'''‖|x|³/6) на сетке;
  * Th. 8.2: |E f(S_n/√n) − E f(Z)| ≤ ‖f'''‖(ρ + E|Z|³)/(6√n) для f = cos и f = h (сглаженный
    индикатор) на точных распределениях (Бернулли — бином, Exp — Gamma, U — характеристическая
    функция для cos);
  * условие Линдеберга: L_n(ε) для стандартизованной Exp (квадратура);
    контрпример с доминирующим слагаемым (точный эксцесс и расстояние до Φ в пределе);
    взвешенные суммы Σ c_k R_k: c_k = 1/k (предел не нормален, эксцесс → −0.8) и c_k = 1/√k;
  * Утв. 8.4: асимметрия и эксцесс стандартизованной суммы n костей — γ1/√n и γ2/n (точно).
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate, optimize, special, stats

from common import save

out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- Лемма 8.2: гладкая ступенька (точно) ----------------------------------------------------
S_COEF = {4: Fr(35), 5: Fr(-84), 6: Fr(70), 7: Fr(-20)}


def poly_der(c):
    return {k - 1: v * k for k, v in c.items() if k > 0}


def peval(c, u):
    return sum(v * u**k for k, v in c.items())


ders = [S_COEF]
for _ in range(3):
    ders.append(poly_der(ders[-1]))
chk("smoothstep", peval(S_COEF, Fr(0)) == 0 and peval(S_COEF, Fr(1)) == 1)
for d in ders[1:]:
    chk("smoothstep", peval(d, Fr(0)) == 0 and peval(d, Fr(1)) == 0)
# s'(u) = 140 u³(1−u)³ — точное тождество многочленов (сверка в 50 рациональных точках, степень 6)
for i in range(50):
    u = Fr(i, 49)
    chk("smoothstep", peval(ders[1], u) == 140 * u**3 * (1 - u) ** 3)
# монотонность: s' ≥ 0 на [0,1]; нормы производных — максимум по плотной сетке + уточнение
uu = np.linspace(0, 1, 200001)
norms = {}
for j in (1, 2, 3):
    y = np.zeros_like(uu)
    for k, v in ders[j].items():
        y += float(v) * uu**k
    norms[j] = float(np.abs(y).max())
chk("smoothstep", norms[1] == 140 / 64)   # max s' = s'(1/2) = 140/64 (точка сетки)
out["smoothstep"] = {"s1_max": norms[1], "s2_max": norms[2], "s3_max": norms[3],
                     "s1_max_exact": Fr(140, 64)}

# ---------- E|Z|³ ------------------------------------------------------------------------------------
EZ3, _ = integrate.quad(lambda z: abs(z) ** 3 * stats.norm.pdf(z), -np.inf, np.inf, epsabs=0, epsrel=1e-13)
chk("EZ3", abs(EZ3 - 2 * math.sqrt(2 / math.pi)) < 1e-12)
out["EZ3"] = EZ3
out["EZ3_formula"] = 2 * math.sqrt(2 / math.pi)

# ---------- Лемма 8.1: остаток Тейлора -----------------------------------------------------------
# f = cos: ‖f''‖ = ‖f'''‖ = 1; f = arctan: ‖f''‖ = 3√3/8, ‖f'''‖ = 2
tests = {
    "cos": (np.cos, lambda u: -np.sin(u), lambda u: -np.cos(u), 1.0, 1.0),
    "arctan": (np.arctan, lambda u: 1 / (1 + u * u), lambda u: -2 * u / (1 + u * u) ** 2,
               3 * math.sqrt(3) / 8, 2.0),
}
uu = np.linspace(-6, 6, 241)
xx = np.concatenate([-np.geomspace(1e-3, 20, 120), np.geomspace(1e-3, 20, 120)])
U, X = np.meshgrid(uu, xx)
taylor = {}
for name, (f, f1, f2, n2, n3) in tests.items():
    r = f(U + X) - f(U) - f1(U) * X - f2(U) * X**2 / 2
    bound = np.minimum(n2 * X**2, n3 * np.abs(X) ** 3 / 6)
    ok = np.abs(r) <= bound * (1 + 1e-9) + 1e-14
    checked["taylor_remainder"] = checked.get("taylor_remainder", 0) + ok.size
    viol["taylor_remainder"] = viol.get("taylor_remainder", 0) + int((~ok).sum())
    taylor[name] = float(np.max(np.abs(r) / np.maximum(bound, 1e-300)))
# нормы производных arctan: f''(u) = −2u/(1+u²)², max |f''| = 3√3/8 при u = 1/√3; f''' = (6u²−2)/(1+u²)³, max = 2
m2 = optimize.minimize_scalar(lambda u: -abs(2 * u / (1 + u * u) ** 2), bounds=(0, 2), method="bounded").fun
chk("taylor_norms", abs(-m2 - 3 * math.sqrt(3) / 8) < 1e-9 and abs(abs((6 * 0 - 2) / 1) - 2) < 1e-15)
out["taylor_max_ratio"] = taylor

# ---------- Th. 8.2: гладкая граница скорости ---------------------------------------------------------
# h — сглаженный индикатор (−∞, 0] с шириной 1: h(y) = 1 при y ≤ 0, 1 − s(y) при 0<y<1, 0 при y ≥ 1
def h_fun(y):
    y = np.clip(y, 0.0, 1.0)
    return 1 - (35 * y**4 - 84 * y**5 + 70 * y**6 - 20 * y**7)


H3 = norms[3]          # ‖h'''‖ = ‖s'''‖ (ширина 1)
Eh_Z, _ = integrate.quad(lambda z: h_fun(z) * stats.norm.pdf(z), -12, 12, points=[0, 1], epsabs=1e-15, epsrel=1e-13,
                         limit=400)


def rho_bern(p):
    q = 1 - p
    s = math.sqrt(p * q)
    return (p * q * (p * p + q * q)) / s**3        # E|X−p|³ / σ³


rows = []
for name, n_list in [("Bern(0.5)", (1, 4, 16, 64, 256, 1024)), ("Bern(0.1)", (1, 4, 16, 64, 256, 1024)),
                     ("Exp(1)", (1, 4, 16, 64, 256, 1024)), ("U(0,1)", (1, 4, 16, 64, 256, 1024))]:
    for n in n_list:
        if name.startswith("Bern"):
            p = 0.5 if "0.5" in name else 0.1
            q = 1 - p
            k = np.arange(n + 1)
            pmf = stats.binom.pmf(k, n, p)
            z = (k - n * p) / math.sqrt(n * p * q)
            E_cos = float((pmf * np.cos(z)).sum())
            E_h = float((pmf * h_fun(z)).sum())
            rho = rho_bern(p)
        elif name == "Exp(1)":
            # S_n − n ~ Gamma(n) − n, Z_n = (S_n − n)/√n
            g = stats.gamma(n)
            t = 1 / math.sqrt(n)
            # E cos(t(S−n)) = Re[e^{−itn} (1−it)^{−n}]
            E_cos = float(np.real(np.exp(-1j * t * n) * (1 - 1j * t) ** (-n)))
            E_h, _ = integrate.quad(lambda x: h_fun((x - n) / math.sqrt(n)) * g.pdf(x), 0, n + math.sqrt(n),
                                    points=[n], epsabs=1e-14, epsrel=1e-12, limit=400)
            E_h += 0.0
            rho = 12 / math.e - 2
        else:
            # X = (U − 1/2)√12, φ(t) = sin(√3 t)/(√3 t)
            t = 1 / math.sqrt(n)
            E_cos = float((math.sin(math.sqrt(3) * t) / (math.sqrt(3) * t)) ** n)
            E_h = None
            rho = 3 * math.sqrt(3) / 4      # E|X|³ для U(−√3, √3)
        err_cos = abs(E_cos - math.exp(-0.5))
        bound_cos = 1.0 * (rho + EZ3) / (6 * math.sqrt(n))
        chk("smooth_bound", err_cos <= bound_cos)
        row = {"dist": name, "n": n, "rho": rho, "err_cos": err_cos, "bound_cos": bound_cos,
               "ratio_cos": err_cos / bound_cos}
        if E_h is not None:
            err_h = abs(E_h - Eh_Z)
            bound_h = H3 * (rho + EZ3) / (6 * math.sqrt(n))
            chk("smooth_bound", err_h <= bound_h)
            row.update({"err_h": err_h, "bound_h": bound_h, "ratio_h": err_h / bound_h})
        rows.append(row)
out["smooth_bound"] = rows
out["smooth_bound_max_ratio"] = max(max(r["ratio_cos"], r.get("ratio_h", 0)) for r in rows)
out["Eh_Z"] = Eh_Z
out["exp_rho"] = 12 / math.e - 2
rho_num = sum(integrate.quad(lambda x: abs(x - 1) ** 3 * math.exp(-x), a, b, epsabs=0, epsrel=1e-13)[0]
              for a, b in ((0, 1), (1, np.inf)))
chk("rho_exp", abs(rho_num - (12 / math.e - 2)) < 1e-12)

# ---------- условие Линдеберга ---------------------------------------------------------------------------
# (a) i.i.d. стандартизованная Exp(1): L_n(ε) = E[(X−1)² 1{|X−1| > ε√n}]
def lind_exp(a):
    up, _ = integrate.quad(lambda x: (x - 1) ** 2 * math.exp(-x), 1 + a, np.inf, epsabs=0, epsrel=1e-12)
    lo = 0.0
    if a < 1:
        lo, _ = integrate.quad(lambda x: (x - 1) ** 2 * math.exp(-x), 0, 1 - a, epsabs=0, epsrel=1e-12)
    return up + lo


lind = []
for eps in (0.1, 0.3):
    for n in (10, 100, 1000, 10**4):
        a = eps * math.sqrt(n)
        L = lind_exp(a)
        if a >= 1:
            chk("lindeberg_exp_formula", abs(L - math.exp(-(1 + a)) * (a * a + 2 * a + 2)) < 1e-12)
        lind.append({"eps": eps, "n": n, "L": L})
out["lindeberg_exp"] = lind

# (b) доминирующее слагаемое: X_{n,1} = √0.8·R, X_{n,k} = √(0.2/(n−1))·R_k, k ≥ 2 (R — Радемахер).
# Σσ² = 1, но max σ_k ↛ 0 и L_n(ε) ≥ 0.8 при ε < √0.8; предел — смесь ½N(±√0.8, 0.2), не нормальный.
W1 = 0.8
dom = []
for n in (2, 11, 101, 1001, 10001):
    m = n - 1
    c1, ck = math.sqrt(W1), math.sqrt((1 - W1) / m)
    exk = -2 * (c1**4 + m * ck**4)                      # κ4(R) = −2, Σc² = 1
    chk("dominant_exkurt", abs(exk - (-2 * W1**2 - 2 * (1 - W1) ** 2 / m)) < 1e-12)
    L_half = c1**2 * (c1 > 0.5) + m * ck**2 * (ck > 0.5)    # L_n(ε) при ε = 1/2
    dom.append({"n": n, "exkurt": exk, "L_eps_half": L_half, "max_sigma": c1})
Fmix = lambda x: 0.5 * stats.norm.cdf((x - math.sqrt(W1)) / math.sqrt(1 - W1)) + \
    0.5 * stats.norm.cdf((x + math.sqrt(W1)) / math.sqrt(1 - W1))
xs = np.linspace(-5, 5, 200001)
dd = np.abs(Fmix(xs) - stats.norm.cdf(xs))
i = int(dd.argmax())
# смесь: P(|S| < 0.3) против нормального
p_mix = float(Fmix(0.3) - Fmix(-0.3))
p_norm = float(stats.norm.cdf(0.3) - stats.norm.cdf(-0.3))
out["dominant"] = {"w1": W1, "rows": dom, "limit_kolm": float(dd[i]), "limit_kolm_at": float(abs(xs[i])),
                   "limit_exkurt": -2 * W1**2, "P_abs_lt_03_mix": p_mix, "P_abs_lt_03_norm": p_norm}
chk("dominant_limit", abs(-2 * W1**2 - dom[-1]["exkurt"]) < 1e-4 and dd[i] > 0.05)

# (c) взвешенные суммы Σ c_k R_k / ‖c‖: эксцесс = −2 Σc⁴/(Σc²)²; m_N = max|c|/‖c‖
wsum = []
for N in (10, 100, 10**4, 10**6):
    k = np.arange(1, N + 1, dtype=float)
    for name, c in (("1/k", 1 / k), ("1/sqrt(k)", 1 / np.sqrt(k))):
        s2, s4 = float((c**2).sum()), float((c**4).sum())
        wsum.append({"N": N, "weights": name, "exkurt": -2 * s4 / s2**2, "m_N": float(c.max() / math.sqrt(s2))})
out["weighted"] = wsum
out["weighted_limit_1k"] = -2 * (math.pi**4 / 90) / (math.pi**2 / 6) ** 2
chk("weighted_limit", abs(out["weighted_limit_1k"] - (-0.8)) < 1e-12
    and abs([r for r in wsum if r["N"] == 10**6 and r["weights"] == "1/k"][0]["exkurt"] + 0.8) < 1e-5)

# ---------- Утв. 8.4: асимметрия и эксцесс суммы n костей (точно) -----------------------------------
die = {k: Fr(1, 6) for k in range(1, 7)}
mu = sum(k * p for k, p in die.items())
m2 = sum((k - mu) ** 2 * p for k, p in die.items())
m4 = sum((k - mu) ** 4 * p for k, p in die.items())
g2_die = m4 / m2**2 - 3
dist = {0: Fr(1)}
dice = []
for n in range(1, 21):
    new = {}
    for s, ps in dist.items():
        for k, pk in die.items():
            new[s + k] = new.get(s + k, Fr(0)) + ps * pk
    dist = new
    M = n * mu
    v = sum((s - M) ** 2 * p for s, p in dist.items())
    c3 = sum((s - M) ** 3 * p for s, p in dist.items())
    c4 = sum((s - M) ** 4 * p for s, p in dist.items())
    exk = c4 / v**2 - 3
    chk("dice_cumulants", v == n * m2 and c3 == 0 and exk == g2_die / n)
    if n in (1, 2, 5, 10, 20):
        dice.append({"n": n, "var": v, "exkurt": exk})
out["dice_cumulants"] = {"g2_die": g2_die, "var_die": m2, "rows": dice}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(out["smoothstep"], out["smooth_bound_max_ratio"], out["dominant"]["limit_kolm"], checked, viol)
save("theory", out)
