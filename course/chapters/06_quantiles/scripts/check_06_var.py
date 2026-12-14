"""check_06_var.py — квантиль во временных рядах: Value-at-Risk доходностей GARCH(1,1).

Ряд: r_t = σ_t z_t,  σ_t² = ω + α r_{t−1}² + β σ_{t−1}²,  ω = 0.02, α = 0.08, β = 0.90
(безусловная дисперсия ω/(1 − α − β) = 1),  z_t — t(5), нормированное к дисперсии 1.
VaR_t(u) — прогноз u-квантиля r_t по информации до t − 1, u = 0.01 и 0.05. Методы:
  normal-500 — μ̂ + Φ⁻¹(u)·ŝ по скользящему окну 500;
  hist-500   — выборочный u-квантиль скользящего окна 500 («историческое моделирование»);
  oracle-N   — σ_t·Φ⁻¹(u) (истинная волатильность, но нормальные хвосты);
  oracle-t   — σ_t·q_z(u) (истинный условный квантиль).
Для каждого: доля пробоев r_t < VaR_t на 10 000 точках, тест Купика (LR_pof, χ²₁) и тест
независимости Кристофферсена (LR_ind, χ²₁). Пробои oracle-t — независимые Бернулли(u):
сверка частоты (mc_check).
"""
import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(7)
out = {}
omega, alpha, beta, nu = 0.02, 0.08, 0.90, 5
W, T_eval, burn = 500, 10000, 2000
T = burn + W + T_eval
scale_z = math.sqrt((nu - 2) / nu)
z = stats.t(nu).rvs(size=T, random_state=R) * scale_z
r = np.empty(T)
sig2 = np.empty(T)
s2 = omega / (1 - alpha - beta)
for t in range(T):
    sig2[t] = s2
    r[t] = math.sqrt(s2) * z[t]
    s2 = omega + alpha * r[t] ** 2 + beta * s2
r, sig = r[burn:], np.sqrt(sig2[burn:])
ev = slice(W, W + T_eval)
windows = sliding_window_view(r[:-1], W)[: T_eval]          # окно r[t−W .. t−1] для t = W …
assert windows.shape == (T_eval, W)
y = r[ev]
out["series"] = {"T_eval": T_eval, "window": W, "omega": omega, "alpha": alpha, "beta": beta, "nu": nu,
                 "excess_r": float(stats.kurtosis(r)), "excess_z_theory": 6 / (nu - 4),
                 "sd_r": float(r.std())}


def kupiec(I, u):
    n, x = len(I), int(I.sum())
    ph = x / n
    ll0 = x * math.log(u) + (n - x) * math.log(1 - u)
    ll1 = (x * math.log(ph) if x > 0 else 0) + ((n - x) * math.log(1 - ph) if x < n else 0)
    lr = -2 * (ll0 - ll1)
    return float(lr), float(stats.chi2(1).sf(lr))


def christoffersen(I):
    a, b = I[:-1], I[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p01 = n01 / (n00 + n01)
    p11 = n11 / (n10 + n11) if n10 + n11 > 0 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(pp, k1, k0):
        return (k1 * math.log(pp) if k1 > 0 else 0) + (k0 * math.log(1 - pp) if k0 > 0 else 0)

    lr = -2 * (ll(p, n01 + n11, n00 + n10) - ll(p01, n01, n00) - ll(p11, n11, n10))
    return float(lr), float(stats.chi2(1).sf(lr)), n11, p01, p11


res = {}
var_store = {}
for u in (0.01, 0.05):
    mu_w, sd_w = windows.mean(axis=1), windows.std(axis=1, ddof=1)
    methods = {"normal-500": mu_w + stats.norm.ppf(u) * sd_w,
               "hist-500": np.quantile(windows, u, axis=1),
               "oracle-N": sig[ev] * stats.norm.ppf(u),
               "oracle-t": sig[ev] * stats.t(nu).ppf(u) * scale_z}
    rr = {}
    for nm, v in methods.items():
        I = (y < v).astype(int)
        lr_p, p_p = kupiec(I, u)
        lr_i, p_i, n11, p01, p11 = christoffersen(I)
        rr[nm] = {"rate": float(I.mean()), "count": int(I.sum()), "kupiec_lr": lr_p, "kupiec_p": p_p,
                  "ind_lr": lr_i, "ind_p": p_i, "n11": n11, "p01": p01, "p11": p11,
                  "mean_var": float(v.mean())}
        if nm == "oracle-t":
            rr[nm]["check"] = mc_check(int(I.sum()), T_eval, u)
        if u == 0.01:
            var_store[nm] = v
    res[str(u)] = rr
out["var"] = res
# сколько раз нормальный квантиль занижает риск: отношение квантилей t(5)·√(3/5) и N(0,1)
out["tail_ratio"] = {str(u): float(stats.t(nu).ppf(u) * scale_z / stats.norm.ppf(u)) for u in (0.01, 0.05, 0.001)}

last = slice(T_eval - 2000, T_eval)
np.savez_compressed(f"{DATA}/var_series.npz", r=y[last], **{k.replace("-", "_"): v[last] for k, v in var_store.items()})
print(out["series"], out["tail_ratio"])
for u, rr in res.items():
    for nm, v in rr.items():
        print(u, nm, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k != "check"})
save("var", out)
