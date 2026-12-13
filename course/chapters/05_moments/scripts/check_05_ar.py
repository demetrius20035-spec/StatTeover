"""check_05_ar.py — моменты стационарного AR(1) с негауссовыми инновациями (пример 5.6).

y_t = φ y_{t−1} + ε_t, ε_t i.i.d., E ε = 0, Var ε = 1.
Утв. 5.12: κ_k(y) = κ_k(ε)/(1 − φ^k), откуда
  γ₁(y) = γ₁(ε)(1 − φ²)^{3/2}/(1 − φ³),  γ₂(y) = γ₂(ε)(1 − φ²)²/(1 − φ⁴).
Инновации: центрированная Exp(1) (γ₁ = 2, γ₂ = 6), Лаплас с дисперсией 1
(γ₁ = 0, γ₂ = 3), нормальные (контроль). φ = 0, 0.5, 0.8, 0.9, 0.95.
Ряд длины 2·10^6 после прогрева 10^4; СКО оценок — по 40 батчам.
Также: оценка φ̂ по МНК и выборочные асимметрия/эксцесс остатков
y_t − φ̂ y_{t−1} — они восстанавливают моменты инноваций.
"""
import math

import numpy as np
from scipy import signal, stats

from common import rng, save

R = rng(7)
T, burn = 2 * 10**6, 10**4
out = {"T": T, "rows": []}


def batch_se(x, f, nb=40):
    v = [f(b) for b in np.array_split(x, nb)]
    return float(np.std(v, ddof=1) / math.sqrt(nb))


innov = {
    "exp": (lambda n: R.exponential(1.0, n) - 1.0, 2.0, 6.0),
    "laplace": (lambda n: R.laplace(0.0, 1 / math.sqrt(2), n), 0.0, 3.0),
    "normal": (lambda n: R.standard_normal(n), 0.0, 0.0),
}
for name, (gen, g1, g2) in innov.items():
    for phi in (0.0, 0.5, 0.8, 0.9, 0.95):
        e = gen(T + burn)
        y = signal.lfilter([1.0], [1.0, -phi], e)[burn:]
        f1 = g1 * (1 - phi**2) ** 1.5 / (1 - phi**3)
        f2 = g2 * (1 - phi**2) ** 2 / (1 - phi**4)
        phi_hat = float(np.dot(y[1:], y[:-1]) / np.dot(y[:-1], y[:-1]))
        res = y[1:] - phi_hat * y[:-1]
        out["rows"].append({
            "innov": name, "phi": phi, "var_formula": 1 / (1 - phi**2), "var": float(y.var()),
            "skew_formula": f1, "skew": float(stats.skew(y)), "skew_se": batch_se(y, stats.skew),
            "excess_formula": f2, "excess": float(stats.kurtosis(y)), "excess_se": batch_se(y, stats.kurtosis),
            "phi_hat": phi_hat, "res_skew": float(stats.skew(res)), "res_excess": float(stats.kurtosis(res)),
        })
for r in out["rows"]:
    r["skew_z"] = (r["skew"] - r["skew_formula"]) / r["skew_se"]
    r["excess_z"] = (r["excess"] - r["excess_formula"]) / r["excess_se"]
out["max_abs_z"] = max(max(abs(r["skew_z"]), abs(r["excess_z"])) for r in out["rows"])
for r in out["rows"]:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
save("ar", out)
