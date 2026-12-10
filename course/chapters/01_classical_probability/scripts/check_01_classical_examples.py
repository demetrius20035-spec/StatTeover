"""check_01_classical_examples.py — классические примеры главы 01.

Каждый пример: (1) точное значение по формуле (Fraction),
(2) полный перебор пространства исходов там, где оно обозримо,
(3) Монте-Карло n = 10^6 с CI Клоппера–Пирсона и z-статистикой.

Примеры:
  * сумма двух кубиков (распределение, ошибка Лейбница 11 vs 12);
  * ошибка Даламбера (две монеты: «ровно один герб» = 1/2, а не 1/3);
  * задачи шевалье де Мере (4 броска одной кости vs 24 броска пары);
  * парадокс дней рождения (точная формула, перебор на малом «годе», MC,
    оценка Буля и экспоненциальная нижняя оценка);
  * задача о совпадениях (беспорядки): перебор n<=8, формула, MC;
  * формула умножения: три туза подряд из 52 карт (перебор упорядоченных троек);
  * задачи Галилея (три кубика: сумма 9 vs 10).
"""
import math
from fractions import Fraction
from itertools import permutations, product

import numpy as np

from common import mc_check, rng, save

R = rng(2)
NMC = 10**6
out = {}

# ---------- 1. сумма двух кубиков ---------------------------------------
omega2 = list(product(range(1, 7), repeat=2))
dist = {s: Fraction(sum(1 for w in omega2 if sum(w) == s), 36) for s in range(2, 13)}
rolls = R.integers(1, 7, size=(NMC, 2)).sum(axis=1)
mc_freq = {s: float(np.mean(rolls == s)) for s in range(2, 13)}
out["dice_sum"] = {
    "exact": dist,
    "mc": mc_freq,
    "mc_max_abs_dev": max(abs(mc_freq[s] - float(dist[s])) for s in dist),
    "check_p7": mc_check(int(np.sum(rolls == 7)), NMC, float(dist[7])),
    "check_p11": mc_check(int(np.sum(rolls == 11)), NMC, float(dist[11])),
    "check_p12": mc_check(int(np.sum(rolls == 12)), NMC, float(dist[12])),
    # ошибка Лейбница: «11 и 12 получаются одним способом» => считал их равновероятными
    "leibniz_wrong_ratio": 1,
    "true_ratio_11_to_12": dist[11] / dist[12],
}
# неправильная модель: неупорядоченные пары как равновозможные (21 исход)
unordered = sorted({tuple(sorted(w)) for w in omega2})
out["dice_sum"]["unordered_outcomes"] = len(unordered)
out["dice_sum"]["wrong_p7_unordered"] = Fraction(sum(1 for w in unordered if sum(w) == 7), len(unordered))

# ---------- 2. ошибка Даламбера -----------------------------------------
coins = R.integers(0, 2, size=(NMC, 2)).sum(axis=1)
out["dalembert"] = {
    "exact_exactly_one": Fraction(2, 4),
    "wrong": Fraction(1, 3),
    "check": mc_check(int(np.sum(coins == 1)), NMC, 0.5),
}

# ---------- 3. де Мере --------------------------------------------------
p1 = 1 - Fraction(5, 6) ** 4
p2 = 1 - Fraction(35, 36) ** 24
# перебор для первой задачи: 6^4 = 1296 исходов
brute1 = Fraction(sum(1 for w in product(range(1, 7), repeat=4) if 6 in w), 6**4)
# формулу 1-(35/36)^k проверяем перебором при k = 1, 2, 3 (36^3 = 46656 исходов)
pairs = list(product(range(1, 7), repeat=2))
brute2_small = {}
for k in (1, 2, 3):
    good = sum(1 for seq in product(pairs, repeat=k) if (6, 6) in seq)
    brute2_small[k] = {"brute": Fraction(good, 36**k), "formula": 1 - Fraction(35, 36) ** k}
s1 = R.integers(1, 7, size=(NMC, 4))
k1 = int(np.sum((s1 == 6).any(axis=1)))
# 24 броска пары: событие «пара шестёрок» в одном броске ~ Bernoulli(1/36);
# моделируем честно сами кости, батчами для экономии памяти
k2 = 0
batch = 200_000
for start in range(0, NMC, batch):
    d = R.integers(1, 7, size=(batch, 24, 2))
    k2 += int(np.sum(((d[:, :, 0] == 6) & (d[:, :, 1] == 6)).any(axis=1)))
# минимальное число бросков пары, при котором P >= 1/2
k_star = next(k for k in range(1, 100) if 1 - (35 / 36) ** k >= 0.5)
out["demere"] = {
    "p1_exact": p1, "p1_brute": brute1, "p1_check": mc_check(k1, NMC, float(p1)),
    "p2_exact": p2, "p2_brute_small_k": brute2_small, "p2_check": mc_check(k2, NMC, float(p2)),
    "naive_rule_p1": Fraction(4, 6), "naive_rule_p2": Fraction(24, 36),
    "k_star": k_star,
    "p_k_star_minus_1": 1 - (35 / 36) ** (k_star - 1),
    "p_k_star": 1 - (35 / 36) ** k_star,
}

# ---------- 4. дни рождения ---------------------------------------------
def birthday_exact(k, N=365):
    q = Fraction(1)
    for i in range(k):
        q *= Fraction(N - i, N)
    return 1 - q


# перебор на маленьком «годе» N = 10 дней, k <= 5 (10^5 исходов)
brute_bd = {}
for k in range(1, 6):
    good = sum(1 for w in product(range(10), repeat=k) if len(set(w)) < k)
    brute_bd[k] = {"brute": Fraction(good, 10**k), "formula": birthday_exact(k, 10)}
assert all(v["brute"] == v["formula"] for v in brute_bd.values())

ks = list(range(1, 81))
exact_curve = [float(birthday_exact(k)) for k in ks]
union_bound = [min(1.0, k * (k - 1) / 2 / 365) for k in ks]
exp_lower = [1 - math.exp(-k * (k - 1) / (2 * 365)) for k in ks]
k_half = next(k for k in ks if birthday_exact(k) >= Fraction(1, 2))

# MC для выбранных k
mc_bd = {}
for k in (10, 23, 30, 50, 70):
    hits = 0
    for start in range(0, NMC, 250_000):
        b = np.sort(R.integers(0, 365, size=(250_000, k)), axis=1)
        hits += int(np.sum((np.diff(b, axis=1) == 0).any(axis=1)))
    mc_bd[k] = mc_check(hits, NMC, float(birthday_exact(k)))
# проверка, что экспоненциальная оценка — НИЖНЯЯ граница для всех k <= 80,
# а оценка Буля — верхняя
lower_ok = all(e <= x + 1e-15 for e, x in zip(exp_lower, exact_curve))
upper_ok = all(x <= u + 1e-15 for x, u in zip(exact_curve, union_bound))
out["birthday"] = {
    "brute_small_year": brute_bd,
    "k_half": k_half,
    "p": {k: float(birthday_exact(k)) for k in (10, 22, 23, 30, 40, 50, 57, 70)},
    "union_bound": {k: k * (k - 1) / 2 / 365 for k in (10, 23, 30)},
    "exp_lower": {k: 1 - math.exp(-k * (k - 1) / 730) for k in (10, 23, 30, 50)},
    "mc": mc_bd,
    "exp_is_lower_bound_all_k": lower_ok,
    "union_is_upper_bound_all_k": upper_ok,
    "curve": {"k": ks, "exact": exact_curve, "union": union_bound, "exp_lower": exp_lower},
    # «хотя бы у кого-то день рождения совпадает с МОИМ» — другая задача
    "same_as_me_23": 1 - (364 / 365) ** 22,
    "same_as_me_k_half": next(k for k in range(1, 2000) if 1 - (364 / 365) ** (k - 1) >= 0.5),
}

# ---------- 5. совпадения (беспорядки) ----------------------------------
def derangement_formula(n):
    return math.factorial(n) * sum(Fraction((-1) ** k, math.factorial(k)) for k in range(n + 1))


der = {}
for n in range(1, 9):
    brute = sum(1 for p in permutations(range(n)) if all(p[i] != i for i in range(n)))
    f = derangement_formula(n)
    der[n] = {"D_brute": brute, "D_formula": int(f), "P_at_least_one_match": 1 - Fraction(brute, math.factorial(n))}
n_mc = 100
perm = np.argsort(R.random((NMC, n_mc)), axis=1)
has_fix = (perm == np.arange(n_mc)).any(axis=1)
n_fixed = (perm == np.arange(n_mc)).sum(axis=1)
out["derangements"] = {
    "table": der,
    "limit": 1 - math.exp(-1),
    "check_n100": mc_check(int(has_fix.sum()), NMC, float(1 - derangement_formula(100) / math.factorial(100))),
    "p_exact_n100": float(1 - derangement_formula(100) / math.factorial(100)),
    "abs_err_n8_vs_limit": abs(float(der[8]["P_at_least_one_match"]) - (1 - math.exp(-1))),
    "fixed_points_hist_n100": {int(j): float(np.mean(n_fixed == j)) for j in range(6)},
    "poisson1_pmf": {j: math.exp(-1) / math.factorial(j) for j in range(6)},
}

# ---------- 6. формула умножения: три туза подряд -----------------------
deck = [(r, s) for r in range(13) for s in range(4)]  # ранг 0 — туз
aces = {i for i, c in enumerate(deck) if c[0] == 0}
tot = good = 0
for a in range(52):
    for b in range(52):
        if b == a:
            continue
        for c in range(52):
            if c == a or c == b:
                continue
            tot += 1
            good += (a in aces) and (b in aces) and (c in aces)
p_aces = Fraction(4, 52) * Fraction(3, 51) * Fraction(2, 50)
# MC: тасуем колоду и смотрим первые три карты
sh = np.argsort(R.random((NMC, 52)), axis=1)[:, :3]
mc_aces = int(np.sum((sh < 4).all(axis=1)))  # карты 0..3 — тузы при сортировке deck
out["three_aces"] = {
    "ordered_triples": tot, "good": good, "brute": Fraction(good, tot),
    "formula": p_aces, "check": mc_check(mc_aces, NMC, float(p_aces)),
}

# ---------- 7. Галилей: три кубика -------------------------------------
om3 = list(product(range(1, 7), repeat=3))
c9 = sum(1 for w in om3 if sum(w) == 9)
c10 = sum(1 for w in om3 if sum(w) == 10)
partitions = lambda s: sorted({tuple(sorted(w)) for w in om3 if sum(w) == s})
out["galileo"] = {
    "count9": c9, "count10": c10, "P9": Fraction(c9, 216), "P10": Fraction(c10, 216),
    "n_partitions9": len(partitions(9)), "n_partitions10": len(partitions(10)),
}

# ---------- 8. 3 червы из колоды 36 карт без возвращения -----------------
p_hearts = Fraction(9, 36) * Fraction(8, 35) * Fraction(7, 34)
deck36 = np.arange(36)  # 0..8 — червы
sh36 = np.argsort(R.random((NMC, 36)), axis=1)[:, :3]
out["three_hearts36"] = {"formula": p_hearts,
                         "check": mc_check(int(np.sum((sh36 < 9).all(axis=1))), NMC, float(p_hearts))}

for k, v in out.items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ("curve", "table", "mc", "exact")} if isinstance(v, dict) else v)
save("classical_examples", out)
