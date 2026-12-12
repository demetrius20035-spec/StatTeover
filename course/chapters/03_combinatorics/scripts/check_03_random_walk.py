"""check_03_random_walk.py — пути на решётке и простое случайное блуждание.

S_0 = 0, S_t = ξ_1 + … + ξ_t, ξ_i = ±1 независимы и равновероятны.
1) P(S_{2n} = 0) = C(2n,n)/4^n: точно (Fraction) + Монте-Карло, шаги
   моделируются напрямую (а не биномиальным генератором), n = 5, 50, 500;
   сравнение с асимптотикой 1/√(πn) и границами Утв. 3.11.
2) Ожидаемое число возвращений в 0 до момента 2n:
   E R_n = Σ_{k=1}^n C(2k,k)/4^k = (2n+1)C(2n,n)/4^n − 1 (Утв. 3.14):
   точная проверка тождества (n ≤ 500) и Монте-Карло-среднее при n = 50.
3) Принцип отражения и числа Каталана: число путей из 0 в 0 за 2n шагов,
   не опускающихся ниже 0, равно C(2n,n)/(n+1) (Th. 3.13); перебор всех
   C(2n,n) путей при n ≤ 10; число путей, касающихся уровня −1, равно
   C(2n,n+1) (биекция отражения) — тоже перебором.
4) Монте-Карло: P(S_t ≥ 0 при всех t ≤ 2n и S_{2n} = 0) = Cat_n/4^n, n = 5.
"""
import itertools as it
import math
from fractions import Fraction as F

import numpy as np

from common import DATA, mc_check, rng, save

R = rng(4)
C = math.comb
out = {"checked": {}, "violations": {}}


def chk(name, cond):
    out["checked"][name] = out["checked"].get(name, 0) + 1
    if not cond:
        out["violations"][name] = out["violations"].get(name, 0) + 1


def u(n):
    return F(C(2 * n, n), 4 ** n)


# ---------- 1) возвращение в ноль --------------------------------------------
ret = []
for n, M in ((5, 10**6), (50, 10**6), (500, 2 * 10**5)):
    hits = 0
    done = 0
    while done < M:
        b = min(50_000, M - done)
        steps = R.integers(0, 2, size=(b, 2 * n), dtype=np.int8)
        hits += int((steps.sum(axis=1, dtype=np.int32) == n).sum())   # n шагов «+1» из 2n
        done += b
    ret.append({"n": n, "M": M, "exact": u(n), "asym": 1 / math.sqrt(math.pi * n),
                "lower": 1 / (2 * math.sqrt(n)), "upper": 1 / math.sqrt(3 * n + 1),
                "check": mc_check(hits, M, float(u(n)))})
out["return_prob"] = ret
np.savez(f"{DATA}/return_prob.npz", n=np.arange(1, 1001),
         exact=np.array([float(u(n)) for n in range(1, 1001)]))

# ---------- 2) число возвращений ---------------------------------------------
acc = F(0)
for n in range(1, 501):
    acc += u(n)
    chk("returns_identity", acc == (2 * n + 1) * u(n) - 1)
n = 50
M = 200_000
steps = (2 * R.integers(0, 2, size=(M, 2 * n), dtype=np.int8) - 1).astype(np.int16)
paths = steps.cumsum(axis=1)
nret = (paths == 0).sum(axis=1)
ER = (2 * n + 1) * u(n) - 1
out["returns"] = {"n": n, "M": M, "exact": ER, "mc_mean": float(nret.mean()),
                  "mc_se": float(nret.std(ddof=1) / math.sqrt(M)),
                  "z": float((nret.mean() - float(ER)) / (nret.std(ddof=1) / math.sqrt(M))),
                  "asym": 2 * math.sqrt(n / math.pi) - 1}
out["returns"]["within_2se"] = abs(out["returns"]["z"]) < 1.96
del steps, paths

# ---------- 3) отражение и Каталан --------------------------------------------
cat_rows = []
for n in range(1, 11):
    nonneg = touch = 0
    for ups in it.combinations(range(2 * n), n):       # позиции шагов «+1»
        s = -np.ones(2 * n, dtype=np.int8)
        s[list(ups)] = 1
        mn = s.cumsum().min()
        if mn >= 0:
            nonneg += 1
        else:
            touch += 1
    cat = C(2 * n, n) // (n + 1)
    chk("catalan", nonneg == cat)
    chk("reflection_touch", touch == C(2 * n, n + 1))
    cat_rows.append({"n": n, "paths": C(2 * n, n), "nonneg_enum": nonneg, "catalan": cat,
                     "touch_enum": touch, "C_2n_n1": C(2 * n, n + 1)})
out["catalan"] = cat_rows

# ---------- 4) MC: «экскурсия» --------------------------------------------------
n, M = 5, 10**6
steps = (2 * R.integers(0, 2, size=(M, 2 * n), dtype=np.int8) - 1)
p = steps.cumsum(axis=1, dtype=np.int16)
ok = (p.min(axis=1) >= 0) & (p[:, -1] == 0)
out["excursion"] = {"n": n, "exact": F(C(2 * n, n) // (n + 1), 4 ** n),
                    "check": mc_check(int(ok.sum()), M, (C(2 * n, n) // (n + 1)) / 4 ** n)}
# несколько траекторий для рисунка
demo = (2 * R.integers(0, 2, size=(5, 200), dtype=np.int8) - 1).cumsum(axis=1)
np.savez(f"{DATA}/walk_demo.npz", paths=demo)

out["total_checked"] = sum(out["checked"].values())
out["total_violations"] = sum(out["violations"].values())
for r in ret:
    print(r["n"], float(r["exact"]), r["check"]["p_hat"], r["check"]["covered"], r["check"]["z"])
print(out["returns"], out["excursion"]["check"], out["total_checked"], out["total_violations"])
save("random_walk", out)
