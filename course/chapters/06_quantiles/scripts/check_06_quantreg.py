"""check_06_quantreg.py — квантильная регрессия (ML-пример): пинбол-потеря вместо MSE.

Модель с гетероскедастичным скошенным шумом:
    x ~ U(0, 2),  y = 1 + 2x + (0.5 + x)·ε,  ε = E − 1,  E ~ Exp(1)  (E ε = 0, медиана ε = ln 2 − 1).
Истинный условный u-квантиль: q_u(x) = 1 + 2x + (0.5 + x)c_u,  c_u = −ln(1 − u) − 1, то есть
свободный член 1 + 0.5c_u и наклон 2 + c_u.

1) Линейная квантильная регрессия как задача ЛП (scipy.optimize.linprog, HiGHS):
   min Σ u r⁺ + (1 − u) r⁻,  Xβ + r⁺ − r⁻ = y,  r± ≥ 0; сверка значения целевой функции со
   sklearn QuantileRegressor и statsmodels QuantReg; свойство решения
   #{r < 0}/n ≤ u ≤ #{r ≤ 0}/n.
2) Покрытие интервала [q̂₀.₀₅(x), q̂₀.₉₅(x)] на тестовой выборке (10⁵) — в целом и по
   интервалам x; сравнение с интервалом МНК ± 1.645 s (постоянная ширина).
3) Средняя пинбол-потеря при u = 0.5 на тесте: медианная регрессия против МНК.
"""
import math

import numpy as np
import sklearn
import statsmodels
import statsmodels.api as sm
from scipy import optimize, stats
from sklearn.linear_model import QuantileRegressor

from common import DATA, mc_check, rng, save

R = rng(6)
out = {"versions": {"sklearn": sklearn.__version__, "statsmodels": statsmodels.__version__}}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def gen(n):
    x = R.uniform(0, 2, n)
    y = 1 + 2 * x + (0.5 + x) * (R.exponential(size=n) - 1)
    return x, y


def c_u(u):
    return -math.log(1 - u) - 1


def pinball(r, u):
    return np.where(r >= 0, u * r, (u - 1) * r)


def qr_lp(X, y, u):
    n, p = X.shape
    c = np.concatenate([np.zeros(p), u * np.ones(n), (1 - u) * np.ones(n)])
    A = np.hstack([X, np.eye(n), -np.eye(n)])
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    res = optimize.linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs")
    return res.x[:p], res.fun


n_tr, n_te = 2000, 100000
x, y = gen(n_tr)
X = np.column_stack([np.ones(n_tr), x])
xt, yt = gen(n_te)
Xt = np.column_stack([np.ones(n_te), xt])

fits = {}
for u in (0.05, 0.5, 0.95):
    beta, obj = qr_lp(X, y, u)
    sk = QuantileRegressor(quantile=u, alpha=0.0, solver="highs").fit(x[:, None], y)
    beta_sk = np.array([sk.intercept_, sk.coef_[0]])
    sm_fit = sm.QuantReg(y, X).fit(q=u, max_iter=5000)
    beta_sm = np.asarray(sm_fit.params)
    obj_sk = float(pinball(y - X @ beta_sk, u).sum())
    obj_sm = float(pinball(y - X @ beta_sm, u).sum())
    r = y - X @ beta
    below, at_or_below = float((r < -1e-9).mean()), float((r <= 1e-9).mean())
    chk("lp_vs_sklearn", abs(obj_sk - obj) <= 1e-7 * obj)
    chk("lp_vs_statsmodels", abs(obj_sm - obj) <= 1e-4 * obj)     # IRLS statsmodels — приближённый
    chk("residual_fraction", below <= u + 1e-12 and u <= at_or_below + 1e-12)
    fits[str(u)] = {"u": u, "beta": beta.tolist(), "beta_sklearn": beta_sk.tolist(), "beta_statsmodels": beta_sm.tolist(),
                    "obj": obj, "obj_sklearn": obj_sk, "obj_statsmodels": obj_sm,
                    "frac_below": below, "frac_at_or_below": at_or_below,
                    "beta_true": [1 + 0.5 * c_u(u), 2 + c_u(u)],
                    "test_frac_below": float((yt < Xt @ beta).mean())}
out["fits"] = fits

# МНК
b_ols, *_ = np.linalg.lstsq(X, y, rcond=None)
s_ols = float(np.sqrt(((y - X @ b_ols) ** 2).sum() / (n_tr - 2)))
out["ols"] = {"beta": b_ols.tolist(), "s": s_ols, "beta_true_mean": [1.0, 2.0]}

# покрытие 90% интервалов
lo_q = Xt @ np.array(fits["0.05"]["beta"])
hi_q = Xt @ np.array(fits["0.95"]["beta"])
z = stats.norm.ppf(0.95)
lo_o, hi_o = Xt @ b_ols - z * s_ols, Xt @ b_ols + z * s_ols
lo_t = 1 + 2 * xt + (0.5 + xt) * c_u(0.05)
hi_t = 1 + 2 * xt + (0.5 + xt) * c_u(0.95)
cov = {"overall": {"qr": float(((lo_q <= yt) & (yt <= hi_q)).mean()),
                   "ols": float(((lo_o <= yt) & (yt <= hi_o)).mean()),
                   "true": float(((lo_t <= yt) & (yt <= hi_t)).mean())}}
out["true_interval_check"] = mc_check(int(((lo_t <= yt) & (yt <= hi_t)).sum()), n_te, 0.9)
edges = [0, 0.5, 1.0, 1.5, 2.0]
by = []
for a, b in zip(edges[:-1], edges[1:]):
    m = (xt >= a) & (xt < b)
    by.append({"x_from": a, "x_to": b,
               "qr": float(((lo_q <= yt) & (yt <= hi_q))[m].mean()),
               "ols": float(((lo_o <= yt) & (yt <= hi_o))[m].mean()),
               "qr_width": float((hi_q - lo_q)[m].mean()), "ols_width": float((hi_o - lo_o)[m].mean())})
cov["by_x"] = by
out["coverage"] = cov
out["n_train"], out["n_test"] = n_tr, n_te

# пинбол-потеря при u = 0.5 и квадратичная потеря на тесте
med_pred = Xt @ np.array(fits["0.5"]["beta"])
ols_pred = Xt @ b_ols
out["test_loss"] = {"pinball05_median_reg": float(pinball(yt - med_pred, 0.5).mean()),
                    "pinball05_ols": float(pinball(yt - ols_pred, 0.5).mean()),
                    "mse_median_reg": float(((yt - med_pred) ** 2).mean()),
                    "mse_ols": float(((yt - ols_pred) ** 2).mean())}
chk("median_reg_wins_pinball", out["test_loss"]["pinball05_median_reg"] < out["test_loss"]["pinball05_ols"])
chk("ols_wins_mse", out["test_loss"]["mse_ols"] < out["test_loss"]["mse_median_reg"])

idx = R.choice(n_tr, 600, replace=False)
np.savez_compressed(f"{DATA}/quantreg.npz", x=x[idx], y=y[idx],
                    b05=np.array(fits["0.05"]["beta"]), b50=np.array(fits["0.5"]["beta"]),
                    b95=np.array(fits["0.95"]["beta"]), bols=b_ols, s_ols=s_ols)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
for k, v in fits.items():
    print(k, v)
print(out["ols"], out["coverage"], out["test_loss"], out["true_interval_check"])
save("quantreg", out)
