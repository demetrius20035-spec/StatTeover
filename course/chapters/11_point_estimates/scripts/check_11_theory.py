"""check_11_theory.py — точные проверки теории главы 11 (fractions.Fraction, ряды, квадратуры).

  * Th. 11.3 (через Лемму 11.2): E X̄ = μ, Var X̄ = σ²/n, E s² = σ², Var s² = μ₄/n − (n−3)σ⁴/(n(n−1)) — полный перебор
    всех выборок n = 2, 3, 4 из трёх дискретных законов (кость, Bernoulli(1/3), скошенный трёхточечный);
  * Лемма 11.5: E score = 0, E score² = −E ∂² ln f = I(θ) для шести семейств (ряды и квадратуры);
  * Th. 11.6: дисперсии несмещённых оценок против границы Крамера–Рао (точные формулы и квадратуры);
  * Th. 11.8, 11.9, Утв. 11.10: Рао–Блэкуэлл для p² (Bernoulli) и e^{−λ} (Poisson), равномерное U(0, θ);
  * MSE оценок дисперсии нормали с делителем c ∈ {n−1, n, n+1} (точно), константа c₄(n);
  * задача о немецких танках: перебор всех подвыборок (N = 30, k = 4 и N = 20, k = 3).
"""
import math
from fractions import Fraction as Fr
from itertools import combinations, product

import numpy as np
from scipy import integrate, special, stats

from common import save

out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- Th. 11.3: перебор всех выборок ---------------------------------------------------------------
LAWS = {
    "die": {Fr(k): Fr(1, 6) for k in range(1, 7)},
    "bern13": {Fr(0): Fr(2, 3), Fr(1): Fr(1, 3)},
    "skew": {Fr(0): Fr(1, 2), Fr(1): Fr(1, 3), Fr(5): Fr(1, 6)},
}
enum = {}
for name, law in LAWS.items():
    mu = sum(x * p for x, p in law.items())
    s2 = sum((x - mu) ** 2 * p for x, p in law.items())
    m4 = sum((x - mu) ** 4 * p for x, p in law.items())
    rows = []
    for n in (2, 3, 4):
        EX = EX2 = ES2 = ES2sq = Eb = Fr(0)
        for xs in product(law.items(), repeat=n):
            p = math.prod((q for _, q in xs), start=Fr(1))
            v = [x for x, _ in xs]
            xb = sum(v) / n
            ss = sum((x - xb) ** 2 for x in v)
            EX += p * xb
            EX2 += p * xb * xb
            ES2 += p * ss / (n - 1)
            ES2sq += p * (ss / (n - 1)) ** 2
            Eb += p * ss / n
        var_xbar = EX2 - EX**2
        var_s2 = ES2sq - ES2**2
        formula = m4 / n - Fr(n - 3, n * (n - 1)) * s2**2
        chk("mean_unbiased", EX == mu)
        chk("var_xbar", var_xbar == s2 / n)
        chk("s2_unbiased", ES2 == s2)
        chk("var_s2_formula", var_s2 == formula)
        chk("biased_var_mean", Eb == Fr(n - 1, n) * s2)
        rows.append({"n": n, "E_xbar": EX, "Var_xbar": var_xbar, "E_s2": ES2, "Var_s2": var_s2,
                     "Var_s2_formula": formula, "E_sigma2_hat": Eb})
    enum[name] = {"mu": mu, "sigma2": s2, "mu4": m4, "kurt_excess": m4 / s2**2 - 3, "rows": rows}
out["enumeration"] = enum

# ---------- Лемма 11.5: информация Фишера ----------------------------------------------------------------
fisher = {}
# Bernoulli(3/10): точно
p = Fr(3, 10)
sc = {0: -1 / (1 - p), 1: 1 / p}
E1 = p * sc[1] + (1 - p) * sc[0]
E2 = p * sc[1] ** 2 + (1 - p) * sc[0] ** 2
Ed2 = p * (-1 / p**2) + (1 - p) * (-1 / (1 - p) ** 2)
chk("fisher_bern", E1 == 0 and E2 == -Ed2 == 1 / (p * (1 - p)))
fisher["bernoulli"] = {"theta": p, "E_score": E1, "E_score2": E2, "minus_E_d2": -Ed2, "I_formula": 1 / (p * (1 - p))}
# Poisson(3): ряд
lam = 3.0
k = np.arange(0, 200)
pmf = stats.poisson.pmf(k, lam)
s = k / lam - 1
e1, e2, ed2 = float(pmf @ s), float(pmf @ s**2), float(pmf @ (-k / lam**2))
chk("fisher_poisson", abs(e1) < 1e-12 and abs(e2 - 1 / lam) < 1e-12 and abs(-ed2 - 1 / lam) < 1e-12)
fisher["poisson"] = {"theta": lam, "E_score": e1, "E_score2": e2, "minus_E_d2": -ed2, "I_formula": 1 / lam}


def quad_family(pdf, score, d2, lo, hi):
    f = lambda g: integrate.quad(lambda x: g(x) * pdf(x), lo, hi, limit=400, epsabs=1e-13, epsrel=1e-12)[0]
    return f(score), f(lambda x: score(x) ** 2), -f(d2)


fam = {
    "normal_mu": (lambda x: stats.norm.pdf(x, 1, 2), lambda x: (x - 1) / 4, lambda x: -0.25 + 0 * x,
                  -np.inf, np.inf, 1 / 4, "μ = 1, σ = 2"),
    "normal_var": (lambda x: stats.norm.pdf(x, 1, 2), lambda x: -1 / 8 + (x - 1) ** 2 / 32,
                   lambda x: 1 / 32 - (x - 1) ** 2 / 64, -np.inf, np.inf, 1 / 32, "σ² = 4"),
    "exp_rate": (lambda x: 2 * np.exp(-2 * x), lambda x: 0.5 - x, lambda x: -0.25 + 0 * x, 0, np.inf, 1 / 4, "λ = 2"),
    "gamma_shape": (lambda x: stats.gamma.pdf(x, 3), lambda x: np.log(x) - special.digamma(3),
                    lambda x: -special.polygamma(1, 3) + 0 * x, 0, np.inf, float(special.polygamma(1, 3)), "k = 3"),
}
for name, (pdf, score, d2, lo, hi, I, lab) in fam.items():
    e1, e2, md2 = quad_family(pdf, score, d2, lo, hi)
    chk("fisher_" + name, abs(e1) < 1e-9 and abs(e2 - I) < 1e-9 and abs(md2 - I) < 1e-9)
    fisher[name] = {"label": lab, "E_score": e1, "E_score2": e2, "minus_E_d2": md2, "I_formula": I}
out["fisher"] = fisher

# ---------- Th. 11.6: дисперсии против границы Крамера–Рао ----------------------------------------------
cr = {}
# экспоненциальное: S = ΣX ~ Gamma(n, rate λ); λ̂ = (n−1)/S несмещённая, n/S = 1/X̄ смещённая
lam = 2.0
exp_rows = []
for n in (5, 10, 20, 50):
    g = stats.gamma(n, scale=1 / lam)
    E_inv = integrate.quad(lambda x: g.pdf(x) / x, 0, np.inf, epsabs=1e-14)[0]
    E_inv2 = integrate.quad(lambda x: g.pdf(x) / x**2, 0, np.inf, epsabs=1e-14)[0]
    mean_unb = (n - 1) * E_inv
    var_unb = (n - 1) ** 2 * (E_inv2 - E_inv**2)
    mean_mle = n * E_inv
    mse_mle = n**2 * E_inv2 - 2 * n * lam * E_inv + lam**2
    chk("exp_unbiased", abs(mean_unb - lam) < 1e-10)
    chk("exp_var_formula", abs(var_unb - lam**2 / (n - 2)) < 1e-9)
    chk("exp_mle_bias", abs(mean_mle - n * lam / (n - 1)) < 1e-10)
    chk("exp_mle_mse", abs(mse_mle - lam**2 * (n + 2) / ((n - 1) * (n - 2))) < 1e-9)
    exp_rows.append({"n": n, "mean_unb": mean_unb, "var_unb": var_unb, "var_formula": lam**2 / (n - 2),
                     "crlb": lam**2 / n, "eff": (lam**2 / n) / var_unb, "mean_mle": mean_mle,
                     "mse_mle": mse_mle, "mse_mle_formula": lam**2 * (n + 2) / ((n - 1) * (n - 2))})
cr["exp_rate"] = {"lam": lam, "rows": exp_rows}

# Poisson: g(λ) = e^{−λ}; наивная 1{X₁ = 0}, Рао–Блэкуэлл ((n−1)/n)^S, подстановка e^{−X̄}
lam = 2.0
po_rows = []
for n in (5, 10, 20, 50):
    kk = np.arange(0, 2000)
    pm = stats.poisson.pmf(kk, n * lam)
    rb = ((n - 1) / n) ** kk
    E_rb, E_rb2 = float(pm @ rb), float(pm @ rb**2)
    var_rb = E_rb2 - E_rb**2
    var_rb_f = math.exp(-2 * lam) * (math.exp(lam / n) - 1)
    pl = np.exp(-kk / n)
    E_pl, E_pl2 = float(pm @ pl), float(pm @ pl**2)
    g0 = math.exp(-lam)
    chk("poisson_rb_unbiased", abs(E_rb - g0) < 1e-13)
    chk("poisson_rb_var", abs(var_rb - var_rb_f) < 1e-13)
    chk("poisson_plugin_mean", abs(E_pl - math.exp(n * lam * (math.exp(-1 / n) - 1))) < 1e-13)
    crlb = math.exp(-2 * lam) * lam / n
    chk("poisson_rb_above_crlb", var_rb > crlb)
    po_rows.append({"n": n, "g": g0, "var_naive": g0 * (1 - g0), "var_rb": var_rb, "var_rb_formula": var_rb_f,
                    "crlb": crlb, "eff_rb": crlb / var_rb, "mean_plugin": E_pl, "bias_plugin": E_pl - g0,
                    "mse_plugin": E_pl2 - 2 * g0 * E_pl + g0**2})
cr["poisson_exp"] = {"lam": lam, "rows": po_rows}

# Bernoulli p²: X₁X₂ против Рао–Блэкуэлла S(S−1)/(n(n−1)) (точно, дроби)
p = Fr(3, 10)
n = 10
pmf_b = {s: math.comb(n, s) * p**s * (1 - p) ** (n - s) for s in range(n + 1)}
U = {s: Fr(s * (s - 1), n * (n - 1)) for s in range(n + 1)}
EU = sum(pmf_b[s] * U[s] for s in pmf_b)
VU = sum(pmf_b[s] * U[s] ** 2 for s in pmf_b) - EU**2
Ep2 = sum(pmf_b[s] * Fr(s, n) ** 2 for s in pmf_b)
var_naive = p**2 * (1 - p**2)
crlb_p2 = (2 * p) ** 2 * p * (1 - p) / n
chk("bern_rb_unbiased", EU == p**2)
chk("bern_rb_smaller", VU < var_naive)
chk("bern_plugin_bias", Ep2 == p**2 + p * (1 - p) / n)
cr["bern_p2"] = {"p": p, "n": n, "var_naive": var_naive, "var_rb": VU, "crlb": crlb_p2, "E_plugin": Ep2,
                 "bias_plugin": Ep2 - p**2}

# U(0, θ): M = max, M/θ ~ Beta(n, 1), E M^k = n θ^k/(n+k) (θ = 1)
un_rows = []
for n in (5, 10, 20, 50, 100):
    EM, EM2 = Fr(n, n + 1), Fr(n, n + 2)
    VM = EM2 - EM**2
    var_adj = Fr(n + 1, n) ** 2 * VM
    var_mom = Fr(1, 3 * n)
    copt = Fr(n + 2, n + 1)
    mse_opt = copt**2 * EM2 - 2 * copt * EM + 1
    chk("unif_adj_var", var_adj == Fr(1, n * (n + 2)))
    chk("unif_opt_mse", mse_opt == Fr(1, (n + 1) ** 2))
    # MSE(c·M) минимально при c = (n+2)/(n+1): проверка на сетке c
    grid = [copt + Fr(j, 1000) for j in (-20, -5, -1, 1, 5, 20)]
    chk("unif_opt_grid", all(c * c * EM2 - 2 * c * EM + 1 > mse_opt for c in grid))
    un_rows.append({"n": n, "var_mom": var_mom, "var_adj": var_adj, "mse_opt": mse_opt, "ratio": var_mom / var_adj,
                    "formal_crlb": Fr(1, n)})
cr["uniform"] = {"rows": un_rows}
out["cramer_rao"] = cr

# ---------- MSE оценок дисперсии нормали: Σ(X−X̄)²/c --------------------------------------------------
div = []
for n in (2, 5, 10, 30, 100):
    def mse(c):
        return Fr(2 * (n - 1), c * c) + (Fr(n - 1, c) - 1) ** 2      # в единицах σ⁴

    vals = {c: mse(c) for c in range(max(1, n - 4), n + 7)}
    best = min(vals, key=vals.get)
    chk("divisor_best_n_plus_1", best == n + 1)
    div.append({"n": n, "mse_s2": mse(n - 1), "mse_mle": mse(n), "mse_n1": mse(n + 1), "best_c": best,
                "var_s2_over_crlb": Fr(2, n - 1) / Fr(2, n)})
out["divisors"] = div

# ---------- c₄(n): E s = c₄ σ для нормали -----------------------------------------------------------------
c4 = []
for n in (2, 3, 5, 10, 30, 100):
    formula = math.sqrt(2 / (n - 1)) * math.exp(special.gammaln(n / 2) - special.gammaln((n - 1) / 2))
    quad = integrate.quad(lambda x: math.sqrt(x / (n - 1)) * stats.chi2.pdf(x, n - 1), 0, np.inf, epsabs=1e-13)[0]
    chk("c4_quad", abs(formula - quad) < 1e-9)
    c4.append({"n": n, "c4": formula, "c4_quad": quad, "bias_rel": formula - 1})
out["c4"] = c4

# ---------- немецкие танки: перебор подвыборок ----------------------------------------------------------
tanks = []
for N, k in ((30, 4), (20, 3)):
    cnt = 0
    ET = ET2 = EMo = EMo2 = Fr(0)
    pmfT = {}
    for sub in combinations(range(1, N + 1), k):
        m = max(sub)
        T = Fr(m) * (1 + Fr(1, k)) - 1
        Mo = 2 * Fr(sum(sub), k) - 1
        ET += T
        ET2 += T * T
        EMo += Mo
        EMo2 += Mo * Mo
        cnt += 1
    ET, ET2, EMo, EMo2 = ET / cnt, ET2 / cnt, EMo / cnt, EMo2 / cnt
    VT, VMo = ET2 - ET**2, EMo2 - EMo**2
    chk("tank_unbiased", ET == N and EMo == N)
    chk("tank_var_max", VT == Fr((N - k) * (N + 1), k * (k + 2)))
    chk("tank_var_mean", VMo == Fr((N + 1) * (N - k), 3 * k))
    tanks.append({"N": N, "k": k, "n_subsets": cnt, "E_T": ET, "Var_T": VT, "E_mom": EMo, "Var_mom": VMo,
                  "ratio": VMo / VT})
out["tanks"] = tanks

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked)
print("violations:", viol)
save("theory", out)
