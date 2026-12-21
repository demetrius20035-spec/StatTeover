"""check_08_problems.py — ответы к вычислительным задачам З1–З5 главы 08.

З1: суммарная ошибка округления 1000 чисел (U(−½, ½)): ЦПТ, формула обращения Гиль-Пелаэса, Монте-Карло.
З2: батарейки Exp(среднее 100 ч): P(40 батареек проработают > 3500 ч) точно (Gamma) и по ЦПТ;
    сколько батареек нужно для P ≥ 0.99.
З3: страхование: 10⁴ полисов, P(страхового случая) = 0.01, выплата 1000: премия на полис,
    при которой P(выплаты > премий) ≤ 0.01 — по ЦПТ и точно (бином).
З4: дельта-метод для шансов p/(1−p) при p = 0.2, n = 400: SE формулой и Монте-Карло.
З5: AR(1), φ = 0.8, n = 500, σ_X = 1: наивная и верная SE среднего, эффективный объём.
"""
import math

import numpy as np
from scipy import integrate, special, stats

from common import mc_check, rng, save

R = rng(9)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- З1 ----------------------------------------------------------------------------------------
n = 1000
sd = math.sqrt(n / 12)
p_clt = float(2 * special.ndtr(-10 / sd))


def cdf_gp(x):
    """F(x) суммы n независимых U(−½, ½): φ(t) = (sin(t/2)/(t/2))^n."""
    f = lambda t: math.sin(t * x) * (math.sin(t / 2) / (t / 2)) ** n / t if t > 0 else x
    v, _ = integrate.quad(f, 0, 3.0, limit=2000, epsabs=1e-14, epsrel=1e-12)
    return 0.5 + v / math.pi


p_gp = 2 * (1 - cdf_gp(10.0))
S = np.empty(10**5)
for i in range(0, 10**5, 10**4):
    S[i:i + 10**4] = (R.random((10**4, n)) - 0.5).sum(axis=1)
out["z1"] = {"sd": sd, "P_clt": p_clt, "P_gp": p_gp, "mc": mc_check(int((np.abs(S) > 10).sum()), 10**5, p_gp)}
chk("z1", abs(p_clt - p_gp) < 1e-3)

# ---------- З2 ----------------------------------------------------------------------------------------
m, th = 40, 3500.0
p_exact = float(stats.gamma.sf(th, m, scale=100))
p_clt = float(special.ndtr((m * 100 - th) / (100 * math.sqrt(m))))
need_clt = next(k for k in range(1, 200) if special.ndtr((k * 100 - th) / (100 * math.sqrt(k))) >= 0.99)
need_exact = next(k for k in range(1, 200) if stats.gamma.sf(th, k, scale=100) >= 0.99)
out["z2"] = {"P_exact": p_exact, "P_clt": p_clt, "need_clt": need_clt, "need_exact": need_exact,
             "P_need_exact": float(stats.gamma.sf(th, need_exact, scale=100))}

# ---------- З3 ----------------------------------------------------------------------------------------
N, p, pay = 10**4, 0.01, 1000.0
mu, s = N * p, math.sqrt(N * p * (1 - p))
z99 = stats.norm.ppf(0.99)
prem_clt = pay * (mu + z99 * s) / N
c = int(stats.binom.ppf(0.99, N, p))          # наименьшее c: P(K ≤ c) ≥ 0.99
chk("z3_quantile", stats.binom.cdf(c, N, p) >= 0.99 > stats.binom.cdf(c - 1, N, p))
prem_exact = pay * c / N
out["z3"] = {"mu": mu, "sd": s, "z99": float(z99), "premium_clt": prem_clt, "c_exact": c, "premium_exact": prem_exact,
             "P_ruin_exact": float(stats.binom.sf(c, N, p))}

# ---------- З4 ----------------------------------------------------------------------------------------
p, n = 0.2, 400
se_delta = math.sqrt(p * (1 - p) / n) / (1 - p) ** 2
ph = R.binomial(n, p, 10**5) / n
odds = ph / (1 - ph)
out["z4"] = {"odds": p / (1 - p), "se_delta": se_delta, "sd_mc": float(odds.std(ddof=1)),
             "mean_mc": float(odds.mean())}
chk("z4", abs(odds.std(ddof=1) / se_delta - 1) < 0.03)

# ---------- З5 ----------------------------------------------------------------------------------------
phi, n = 0.8, 500
gamma0 = 1.0
se_naive = math.sqrt(gamma0 / n)
se_lr = math.sqrt(gamma0 * (1 + phi) / (1 - phi) / n)
nvar_exact = gamma0 * ((1 + phi) / (1 - phi) - 2 * phi * (1 - phi**n) / (n * (1 - phi) ** 2))
out["z5"] = {"se_naive": se_naive, "se_lr": se_lr, "se_exact": math.sqrt(nvar_exact / n), "ratio": se_lr / se_naive,
             "n_eff": n * (1 - phi) / (1 + phi)}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(out)
save("problems", out)
