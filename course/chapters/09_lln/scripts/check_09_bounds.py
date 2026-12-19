"""check_09_bounds.py — неасимптотические гарантии ЗБЧ против точных вероятностей.

  * Bernoulli(p), p ∈ {1/2, 1/6, 1/100}: точная P(|X̄_n − p| ≥ ε) (пороги — целочисленно через Fraction)
    против Чебышёва, Хёффдинга, Чернова (KL), Бернштейна и ЦПТ-приближения. Все границы обязаны быть ≥ точной;
  * объёмы n(ε, δ) при p = 1/2: точный (наименьшее n, начиная с которого P ≤ δ вплоть до n Хёффдинга),
    по Чебышёву, Хёффдингу и ЦПТ;
  * функция скорости Крамера: −(1/n) ln P(X̄_n ≥ x) → I(x) для Bern(1/2) (x = 0.6), Exp(1) (x = 1.5),
    N(0, 1) (x = 0.5); поправка Бахадура–Рао для непрерывных законов.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import special, stats

from common import save

out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def kl(q, p):
    return float(special.rel_entr(q, p) + special.rel_entr(1 - q, 1 - p))


def exact_two_sided(m, p, eps):
    """P(|X̄_m − p| ≥ ε) для Bin(m, p); m — массив; p, ε — Fraction."""
    m = np.asarray(m, dtype=np.int64)
    up, lo = p + eps, p - eps
    ku = -((-m * up.numerator) // up.denominator)                # ceil(m (p+ε))
    kl_ = (m * lo.numerator) // lo.denominator if lo >= 0 else np.full_like(m, -1)
    pf = float(p)
    return stats.binom.sf(ku - 1, m, pf) + np.where(kl_ >= 0, stats.binom.cdf(kl_, m, pf), 0.0)


NS = [10, 30, 100, 300, 1000, 3000, 10000]
CASES = [("1/2", Fr(1, 2), Fr(1, 20)), ("1/6", Fr(1, 6), Fr(1, 20)), ("1/100", Fr(1, 100), Fr(1, 100))]
tables = {}
for name, p, eps in CASES:
    pf, ef = float(p), float(eps)
    s2 = pf * (1 - pf)
    M = max(pf, 1 - pf)
    rows = []
    for n in NS:
        ex = float(exact_two_sided([n], p, eps)[0])
        cheb = s2 / (n * ef**2)
        hoef = 2 * math.exp(-2 * n * ef**2)
        cher = math.exp(-n * kl(pf + ef, pf)) + (math.exp(-n * kl(pf - ef, pf)) if pf - ef >= 0 else 0.0)
        bern = 2 * math.exp(-n * ef**2 / (2 * (s2 + M * ef / 3)))
        clt = 2 * stats.norm.sf(ef * math.sqrt(n) / math.sqrt(s2))
        for b, nm in ((cheb, "chebyshev"), (hoef, "hoeffding"), (cher, "chernoff"), (bern, "bernstein")):
            chk(f"bound_ge_exact_{nm}", b >= ex * (1 - 1e-12))
        chk("chernoff_le_hoeffding", cher <= hoef * (1 + 1e-12))
        rows.append({"n": n, "exact": ex, "chebyshev": cheb, "hoeffding": hoef, "chernoff": cher,
                     "bernstein": bern, "clt": clt})
    tables[name] = {"p": pf, "eps": ef, "rows": rows}
out["bern_bounds"] = tables

# ---------- объёмы выборки --------------------------------------------------------------------------------
P = Fr(1, 2)
sizes = []
for eps, delta in ((Fr(1, 20), Fr(1, 20)), (Fr(1, 100), Fr(1, 20)), (Fr(1, 100), Fr(1, 100))):
    ef, df = float(eps), float(delta)
    n_h = math.ceil(math.log(2 / df) / (2 * ef**2))
    n_c = math.ceil(0.25 / (ef**2 * df))
    n_clt = math.ceil((stats.norm.isf(df / 2) * 0.5 / ef) ** 2)
    m = np.arange(1, n_h + 1)
    pm = exact_two_sided(m, P, eps)
    bad = np.nonzero(pm > df)[0]
    n_ex = int(m[bad[-1]] + 1) if bad.size else 1
    # первое n, где P ≤ δ (без требования «и дальше тоже»)
    n_first = int(m[np.argmax(pm <= df)])
    chk("hoeffding_n_ok", bool(pm[-1] <= df))
    chk("exact_le_hoeffding_n", n_ex <= n_h)
    chk("exact_le_chebyshev_n", n_ex <= n_c)
    sizes.append({"eps": ef, "delta": df, "n_exact": n_ex, "n_first": n_first, "n_hoeffding": n_h,
                  "n_chebyshev": n_c, "n_clt": n_clt, "ratio_hoef_exact": n_h / n_ex, "ratio_cheb_exact": n_c / n_ex})
out["sample_sizes"] = {"p": 0.5, "rows": sizes}

# ---------- функция скорости Крамера ------------------------------------------------------------------
NC = [10, 30, 100, 300, 1000, 3000, 10000]
cr = {}
# Bern(1/2), x = 0.6: P(S_n ≥ 0.6 n)
x = 0.6
I = kl(x, 0.5)
rows = []
for n in NC:
    k = -((-n * 3) // 5)
    lp = float(stats.binom.logsf(k - 1, n, 0.5))
    rows.append({"n": n, "rate": -lp / n})
    chk("chernoff_rate_bound", -lp / n >= I - 1e-12)
cr["bern"] = {"x": x, "I": I, "rows": rows}
# Exp(1), x = 1.5: S_n ~ Gamma(n, 1)
x = 1.5
I = x - 1 - math.log(x)
rows = []
for n in NC:
    k = np.arange(n)                                             # P(Gamma(n,1) ≥ a) = P(Poisson(a) ≤ n − 1)
    lp = float(special.logsumexp(k * math.log(x * n) - x * n - special.gammaln(k + 1)))
    chk("gamma_tail_vs_scipy", n > 1000 or abs(lp - float(stats.gamma.logsf(x * n, n))) < 1e-9)
    br = -n * I - math.log((x - 1) * math.sqrt(2 * math.pi * n))
    rows.append({"n": n, "rate": -lp / n, "br_ratio": math.exp(lp - br)})
    chk("chernoff_rate_bound", -lp / n >= I - 1e-12)
cr["exp"] = {"x": x, "I": I, "rows": rows}
# N(0,1), x = 0.5
x = 0.5
I = x * x / 2
rows = []
for n in NC:
    lp = float(stats.norm.logsf(x * math.sqrt(n)))
    br = -n * I - math.log(x * math.sqrt(2 * math.pi * n))
    rows.append({"n": n, "rate": -lp / n, "br_ratio": math.exp(lp - br)})
    chk("chernoff_rate_bound", -lp / n >= I - 1e-12)
cr["norm"] = {"x": x, "I": I, "rows": rows}
for key in ("bern", "exp", "norm"):
    last = cr[key]["rows"][-1]["rate"]
    cr[key]["rel_gap_last"] = last / cr[key]["I"] - 1
    chk("cramer_converges", 0 <= cr[key]["rel_gap_last"] < 0.05)
for key in ("exp", "norm"):
    chk("bahadur_rao", abs(cr[key]["rows"][-1]["br_ratio"] - 1) < 0.01)
# I(x) на сетке для рисунка
xs = np.linspace(0.01, 0.99, 99)
out["rate_curves"] = {"bern_x": xs.tolist(), "bern_I": [kl(v, 0.5) for v in xs]}
out["cramer"] = cr

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(out["sample_sizes"], {k: (v["I"], v["rel_gap_last"]) for k, v in cr.items()})
for nm, t in tables.items():
    print(nm, [(r["n"], f'{r["exact"]:.3g}', f'{r["hoeffding"]:.3g}', f'{r["chernoff"]:.3g}', f'{r["bernstein"]:.3g}') for r in t["rows"]])
print(out["total_checked"], viol)
save("bounds", out)
