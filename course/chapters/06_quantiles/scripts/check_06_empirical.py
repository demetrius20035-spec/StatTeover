"""check_06_empirical.py — выборочные квантили: девять определений Хайндмана–Фэна.

1) Ручная реализация типов 1–9 (Hyndman & Fan, 1996) совпадает с numpy.quantile
   (method = inverted_cdf, averaged_inverted_cdf, closest_observation,
   interpolated_inverted_cdf, hazen, weibull, linear, median_unbiased, normal_unbiased)
   на 2000 случайных выборках и 19 уровнях u; numpy по умолчанию — тип 7.
2) Табл. 6.2: значения девяти определений на одной выборке n = 10.
3) Смещение оценок квантиля 0.9 распределения Exp(1) при n = 10 и 50
   (10⁵ повторений) — в шкале x и в шкале вероятностей E F(Q̂) − u.
"""
import math

import numpy as np
from scipy import stats

from common import rng, save

R = rng(3)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


METHODS = ["inverted_cdf", "averaged_inverted_cdf", "closest_observation", "interpolated_inverted_cdf",
           "hazen", "weibull", "linear", "median_unbiased", "normal_unbiased"]


def hf(x, p, t):
    """Квантиль типа t по Хайндману–Фэну (x отсортирован, индексы с 1)."""
    n = len(x)
    xs = lambda j: x[min(max(j, 1), n) - 1]
    if t == 1:                                   # обратная ЭФР: X_(⌈np⌉)
        return xs(math.ceil(n * p)) if n * p > 0 else xs(1)
    if t == 2:                                   # то же, но среднее при целом np
        h = n * p
        return (xs(int(h)) + xs(int(h) + 1)) / 2 if h == int(h) else xs(math.ceil(h))
    if t == 3:
        # H&F: j = ⌊np − 1/2⌋, g = np − 1/2 − j; X_(j) при g = 0 и чётном j, иначе X_(j+1)
        # (наблюдение с номером, ближайшим к np; ничья — к чётному номеру)
        h = n * p - 1 - 0.5                      # та же арифметика, что в numpy (индекс с 0)
        j0 = math.floor(h)
        g = h - j0
        return xs((j0 if (g == 0 and j0 % 2 == 1) else j0 + 1) + 1)
    m = {4: 0, 5: 0.5, 6: p, 7: 1 - p, 8: (p + 1) / 3, 9: p / 4 + 3 / 8}[t]
    h = n * p + m
    j = math.floor(h)
    g = h - j
    return xs(j) + g * (xs(j + 1) - xs(j))


us = np.round(np.linspace(0.05, 0.95, 19), 10)
for _ in range(2000):
    n = int(R.integers(2, 30))
    x = np.sort(np.round(R.normal(size=n), 3))
    for u in us:
        for t, meth in enumerate(METHODS, start=1):
            a = hf(x, float(u), t)
            b = float(np.quantile(x, u, method=meth))
            chk(f"type{t}", abs(a - b) < 1e-9)
    chk("numpy_default_is_type7", float(np.quantile(x, 0.37)) == float(np.quantile(x, 0.37, method="linear")))

# одна выборка n = 10
x10 = np.sort(np.round(R.exponential(10.0, size=10), 1))
tab = []
for t, meth in enumerate(METHODS, start=1):
    tab.append({"type": t, "method": meth, **{str(u): float(np.quantile(x10, u, method=meth)) for u in (0.1, 0.5, 0.9)}})
out["sample10"] = [float(v) for v in x10]
out["types_table"] = tab

# смещение для квантиля 0.9 экспоненты
q_true = -math.log(0.1)
bias = {}
for n in (10, 50):
    X = np.sort(R.exponential(size=(100000, n)), axis=1)
    rowd = {}
    for t, meth in enumerate(METHODS, start=1):
        Q = np.quantile(X, 0.9, axis=1, method=meth)
        rowd[meth] = {"bias_x": float(Q.mean() - q_true), "rmse": float(np.sqrt(((Q - q_true) ** 2).mean())),
                      "bias_p": float((1 - np.exp(-Q)).mean() - 0.9)}
    bias[str(n)] = rowd
out["bias_q90_exp"] = bias
out["q_true"] = q_true
# E F(X_(k)) = k/(n+1) — точное утверждение (бета-распределение), тип 6 опирается на него
out["beta_mean_example"] = {"n": 10, "k": 9, "EF": 9 / 11}
chk("beta_mean", abs(stats.beta(9, 2).mean() - 9 / 11) < 1e-15)

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print(out["sample10"])
for r in tab:
    print(r)
for n, rr in bias.items():
    for m, v in rr.items():
        print(n, m, v)
save("empirical", out)
