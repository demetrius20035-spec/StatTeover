"""check_03_ordinal.py — порядковые паттерны (ordinal patterns) и хаос.

Окно (x_t, …, x_{t+d−1}) заменяется перестановкой, упорядочивающей его
значения (argsort): всего d! возможных паттернов (Th. 3.3).
Сравниваются три ряда длины N = 10^7:
  * белый шум (i.i.d. U(0,1));
  * AR(1): y_t = 0.9 y_{t−1} + ε_t, ε ~ N(0,1);
  * логистическое отображение x_{t+1} = 4 x_t (1 − x_t).
Для d = 3..7 считается число наблюдённых паттернов и энтропия
перестановок H_d = −Σ p log2 p (Бандт–Помпе), нормированная на log2 d!.
Для d = 3 доказывается (в главе), что паттерн x_t > x_{t+1} > x_{t+2}
у логистического отображения запрещён; здесь проверяется, что он не
встречается на орбите. Наблюдённое число паттернов — нижняя оценка
числа допустимых (не встретившийся паттерн мог бы появиться на более
длинной орбите) — так это и подаётся в тексте.
"""
import itertools as it
import math

import numpy as np

from common import DATA, rng, save

R = rng(5)
N = 10**7
DS = range(3, 8)


def series():
    from scipy.signal import lfilter

    noise = R.random(N)
    eps = R.standard_normal(N)
    y_prev = R.standard_normal() / math.sqrt(1 - 0.81)      # стационарное начальное состояние
    ar = lfilter([1.0], [1.0, -0.9], eps, zi=[0.9 * y_prev])[0]
    return noise, ar


def logistic_orbit(n, x0, burn=1000):
    out = np.empty(n)
    x = x0
    for _ in range(burn):
        x = 4.0 * x * (1.0 - x)
    for i in range(n):
        x = 4.0 * x * (1.0 - x)
        out[i] = x
    return out


def pattern_counts(x, d):
    """Счётчики паттернов: код перестановки argsort как число в системе с основанием d."""
    counts = np.zeros(d ** d, dtype=np.int64)
    w = d ** np.arange(d)
    CH = 2_000_000
    for s in range(0, len(x) - d + 1, CH):
        seg = x[s: min(len(x), s + CH + d - 1)]
        win = np.lib.stride_tricks.sliding_window_view(seg, d)
        perm = np.argsort(win, axis=1, kind="stable")
        counts += np.bincount(perm @ w, minlength=d ** d)
    return counts


def code_of(p, d):
    return int(sum(v * d ** i for i, v in enumerate(p)))


noise, ar = series()
logi = logistic_orbit(N, R.random())
out = {"N": N, "rows": []}
for name, x in (("noise", noise), ("ar1", ar), ("logistic", logi)):
    for d in DS:
        c = pattern_counts(x, d)
        nz = c[c > 0]
        p = nz / nz.sum()
        H = float(-(p * np.log2(p)).sum())
        row = {"series": name, "d": d, "d_fact": math.factorial(d), "observed": int((c > 0).sum()),
               "H": H, "H_norm": H / math.log2(math.factorial(d)),
               "min_count_observed": int(nz.min()), "windows": int(c.sum())}
        if d == 3:
            # все 6 паттернов d = 3 в виде «рангов»: ранги значений в окне
            pats = {}
            for perm in it.permutations(range(3)):
                pats["".join(map(str, perm))] = int(c[code_of(perm, 3)])
            row["patterns_d3_argsort"] = pats
            # окно строго убывает: x0 > x1 > x2  <=>  argsort = (2, 1, 0)
            row["decreasing_count"] = int(c[code_of((2, 1, 0), 3)])
        out["rows"].append(row)
        print(name, d, row["observed"], math.factorial(d), round(H, 4), round(row["H_norm"], 4))
# число перестановок, перебором
out["d_fact_enum"] = {str(d): sum(1 for _ in it.permutations(range(d))) for d in DS}
# частоты паттернов d = 3 у логистического отображения: точные значения
# P(x0 > 3/4) и т. п. в главе не выводятся; приводим только наблюдённые частоты
np.savez(f"{DATA}/ordinal.npz",
         d=np.array(list(DS)),
         **{f"{r['series']}_obs": np.array([q["observed"] for q in out["rows"] if q["series"] == r["series"]])
            for r in out["rows"] if r["d"] == 3},
         **{f"{r['series']}_Hn": np.array([q["H_norm"] for q in out["rows"] if q["series"] == r["series"]])
            for r in out["rows"] if r["d"] == 3},
         logistic_head=logi[:60])
save("ordinal", out)
