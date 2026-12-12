"""check_03_problems.py — ответы к счётным задачам раздела 3.8 (формула + перебор).

З1 комитет: председатель, секретарь и 3 рядовых члена из 10 человек.
З2 число различных слов из букв слова «СТАТИСТИКА».
З3 решения x1+x2+x3+x4 = 10 в целых xi ≥ 0 и xi ≥ 1.
З4 бридж: вероятность ровно 5 пик в руке из 13 карт.
З5 пути на решётке из (0,0) в (6,4) шагами вправо/вверх; через точку (3,2).
З6 PIN из 4 цифр: вероятность, что все цифры разные; хотя бы две одинаковые.
"""
import itertools as it
import math
from collections import Counter
from fractions import Fraction as F

from scipy import stats

from common import save

C = math.comb
out = {}

# З1
brute = sum(1 for chair, sec in it.permutations(range(10), 2)
            for _ in it.combinations([p for p in range(10) if p not in (chair, sec)], 3))
out["z1"] = {"formula": 10 * 9 * C(8, 3), "brute": brute, "alt": C(10, 5) * 5 * 4}

# З2
word = "СТАТИСТИКА"
distinct = len(set(it.permutations(word)))
cnt = Counter(word)
mult = math.factorial(len(word))
for v in cnt.values():
    mult //= math.factorial(v)
out["z2"] = {"formula": mult, "brute": distinct, "letters": dict(cnt)}

# З3
s0 = sum(1 for xs in it.product(range(11), repeat=4) if sum(xs) == 10)
s1 = sum(1 for xs in it.product(range(1, 11), repeat=4) if sum(xs) == 10)
out["z3"] = {"nonneg": C(13, 3), "nonneg_brute": s0, "positive": C(9, 3), "positive_brute": s1}

# З4
p = F(C(13, 5) * C(39, 8), C(52, 13))
out["z4"] = {"P": p, "scipy": float(stats.hypergeom.pmf(5, 52, 13, 13)),
             "abs_diff": abs(float(p) - float(stats.hypergeom.pmf(5, 52, 13, 13)))}

# З5
paths = list(it.combinations(range(10), 4))      # позиции шагов «вверх»
through = 0
for ups in paths:
    xs = ys = 0
    hit = False
    for t in range(10):
        if t in ups:
            ys += 1
        else:
            xs += 1
        if (xs, ys) == (3, 2):
            hit = True
    through += hit
out["z5"] = {"all": C(10, 4), "all_brute": len(paths), "through": C(5, 2) * C(5, 2),
             "through_brute": through, "P_through": F(C(5, 2) * C(5, 2), C(10, 4))}

# З6
pins = list(it.product(range(10), repeat=4))
distinct_pins = sum(1 for p_ in pins if len(set(p_)) == 4)
out["z6"] = {"P_distinct": F(math.perm(10, 4), 10 ** 4), "brute": F(distinct_pins, len(pins)),
             "P_repeat": 1 - F(math.perm(10, 4), 10 ** 4)}
ok = (out["z1"]["formula"] == out["z1"]["brute"] == out["z1"]["alt"]
      and out["z2"]["formula"] == out["z2"]["brute"]
      and out["z3"]["nonneg"] == s0 and out["z3"]["positive"] == s1
      and out["z5"]["through"] == through and out["z5"]["all"] == len(paths)
      and out["z6"]["P_distinct"] == out["z6"]["brute"] and out["z4"]["abs_diff"] < 1e-15)
out["all_ok"] = ok
print(out)
assert ok
save("problems", out)
