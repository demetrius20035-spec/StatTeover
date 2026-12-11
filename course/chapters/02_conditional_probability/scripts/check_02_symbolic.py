"""check_02_symbolic.py — независимость на детерминированном хаосе.

Логистическое отображение x_{n+1} = r x_n (1 - x_n), символ s_n = 1{x_n ∈ I}.
  * r = 4, I = [1/2, 1]: точно P(s_n=1, s_{n+1}=1) = 1/4 = P(s=1)^2 —
    символы независимы, хотя x_{n+1} — функция от x_n;
  * r = 4, I = [0, c], c = 0.3: точная формула через прообраз
    f^{-1}([0,c]) = [0,a] ∪ [1-a,1], a = (1-√(1-c))/2, и инвариантную меру
    μ([u,v]) = (2/π)(arcsin√v - arcsin√u): символы ЗАВИСИМЫ;
  * r = 3.8, I = [1/2, 1]: точной формулы нет; частоты по орбите 10^7;
  * сверка точных значений с частотами по орбите 10^7 (r = 4);
  * χ²-статистика независимости по таблице пар (ориентировочно: пары
    соседних символов одной орбиты зависимы между собой).
"""
import numpy as np
from scipy import stats

from common import rng, save

R = rng(4)


def mu(u, v):
    return (2 / np.pi) * (np.arcsin(np.sqrt(v)) - np.arcsin(np.sqrt(u)))


def orbit(r, x0, n, burn=1000):
    x = float(x0)
    for _ in range(burn):
        x = r * x * (1.0 - x)
    xs = np.empty(n)
    for i in range(n):
        x = r * x * (1.0 - x)
        xs[i] = x
    return xs


N = 10**7
out = {}


def pair_stats(s):
    a, b = s[:-1], s[1:]
    joint = np.array([[np.mean((a == i) & (b == j)) for j in (0, 1)] for i in (0, 1)])
    p1 = s.mean()
    cnt = np.array([[np.sum((a == i) & (b == j)) for j in (0, 1)] for i in (0, 1)])
    chi2 = stats.chi2_contingency(cnt, correction=False)
    return {"P1": float(p1), "joint": joint.tolist(),
            "P11": float(joint[1, 1]), "P1_sq": float(p1**2),
            "P1_given_1": float(joint[1, 1] / joint[1].sum()),
            "P1_given_0": float(joint[0, 1] / joint[0].sum()),
            "chi2": float(chi2.statistic), "chi2_pvalue": float(chi2.pvalue)}


x4 = orbit(4.0, R.uniform(0.01, 0.99), N)
# r = 4, порог 1/2
s_half = (x4 >= 0.5).astype(np.int8)
a_half = (1 - np.sqrt(0.5)) / 2
ex_half = {"P1": 0.5, "P11": float(mu(0.5, 1 - a_half)), "P1_sq": 0.25}
out["r4_half"] = {"exact": ex_half, "orbit": pair_stats(s_half)}

# r = 4, I = [0, c]
c = 0.3
a = (1 - np.sqrt(1 - c)) / 2
p1 = float(mu(0, c))
p11 = float(mu(0, min(a, c)) + (mu(1 - a, c) if c > 1 - a else 0.0))
s_c = (x4 < c).astype(np.int8)
out["r4_c03"] = {"c": c, "a": float(a),
                 "exact": {"P1": p1, "P11": p11, "P1_sq": p1**2, "P1_given_1": p11 / p1,
                           "P1_given_0": (p1 - p11) / (1 - p1)},
                 "orbit": pair_stats(s_c)}

# r = 3.8, порог 1/2
x38 = orbit(3.8, R.uniform(0.01, 0.99), N)
s38 = (x38 >= 0.5).astype(np.int8)
out["r38_half"] = {"orbit": pair_stats(s38)}

# сами x_n и x_{n+1} не независимы: P(x_n<c, x_{n+1}<c) != P(x<c)^2 уже видно выше;
# а для порога 1/2 независимы символы (функции), но не сами значения.
# Независимость через шаг для r=4, порог 1/2: P(s_n=1, s_{n+2}=1)
out["r4_half_lag2_P11"] = float(np.mean((s_half[:-2] == 1) & (s_half[2:] == 1)))

for k, v in out.items():
    print(k, v)
save("symbolic", out)
