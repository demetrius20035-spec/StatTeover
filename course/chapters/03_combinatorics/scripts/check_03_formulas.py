"""check_03_formulas.py — перебор всех вариантов и сверка с формулами.

1) Четыре схемы выборки k элементов из n (n ≤ 8):
   упорядоченные с возвращением  (itertools.product)                -> n^k;
   упорядоченные без возвращения (itertools.permutations)           -> n!/(n-k)!;
   неупорядоченные без возвращения (itertools.combinations)         -> C(n,k);
   неупорядоченные с возвращением (combinations_with_replacement)   -> C(n+k-1,k);
   и «деление на k!»: (число размещений) = k! · (число сочетаний).
2) Перестановки мультимножества (различные слова из букв с повторами)
   -> мультиномиальный коэффициент n!/(k1!···km!).
3) «Звёзды и черточки»: число решений x1+…+xm = k в целых xi ≥ 0 и xi ≥ 1.
4) Монотонные пути на решётке: динамическое программирование -> C(a+b, a).
5) Тождества для биномиальных коэффициентов (точная целочисленная арифметика,
   n ≤ 60): симметрия, Паскаль, сумма строки, знакочередующаяся сумма,
   Вандермонд, «хоккейная клюшка», Σ k C(n,k), Σ C(n,k)^2.
6) Бином Ньютона: коэффициенты (x+y)^n, полученные перемножением многочленов
   (n ≤ 60), и число слов в алфавите {x,y} с ровно k буквами x (перебор, n ≤ 16).
7) Полиномиальная теорема: коэффициенты (x1+x2+x3)^n (n ≤ 15).
8) Обобщённый биномиальный коэффициент: C(-n,k) = (-1)^k C(n+k-1,k) (Fraction).
9) Ошибка Даламбера: неупорядоченные исходы с повторениями не равновероятны
   (две монеты, две кости: перебор + Монте-Карло 10^6 бросков).
10) Пример с «хотя бы одним тузом»: правильный и «двойной» подсчёт.
Все проверки — точные (int / Fraction); нарушения подсчитываются.
"""
import itertools as it
import math
from collections import Counter
from fractions import Fraction as F

import numpy as np

from common import mc_check, rng, save

R = rng(1)
out = {"checked": {}, "violations": {}}


def chk(name, cond):
    out["checked"][name] = out["checked"].get(name, 0) + 1
    if not cond:
        out["violations"][name] = out["violations"].get(name, 0) + 1


def falling(n, k):
    r = 1
    for i in range(k):
        r *= n - i
    return r


def multinomial(ks):
    r = math.factorial(sum(ks))
    for k in ks:
        r //= math.factorial(k)
    return r


# ---------- 1) четыре схемы выборки ----------------------------------------
table_n5k3 = {}
for n in range(1, 9):
    for k in range(0, n + 1):
        S = range(n)
        n_prod = sum(1 for _ in it.product(S, repeat=k))
        n_perm = sum(1 for _ in it.permutations(S, k))
        n_comb = sum(1 for _ in it.combinations(S, k))
        chk("ordered_with_replacement", n_prod == n ** k)
        chk("ordered_without_replacement", n_perm == falling(n, k) == math.factorial(n) // math.factorial(n - k) == math.perm(n, k))
        chk("unordered_without_replacement", n_comb == math.comb(n, k) == math.factorial(n) // (math.factorial(k) * math.factorial(n - k)))
        chk("divide_by_k_factorial", n_perm == math.factorial(k) * n_comb)
        # каждое сочетание даёт ровно k! размещений (проверка разбиения на классы)
        if k <= 5:
            cls = Counter(tuple(sorted(p)) for p in it.permutations(S, k))
            chk("divide_by_k_factorial_classes", len(cls) == n_comb and set(cls.values()) == {math.factorial(k)})
        if n == 5 and k == 3:
            table_n5k3 = {"n": n, "k": k, "ordered_with": n_prod, "ordered_without": n_perm,
                          "unordered_without": n_comb}
    for k in range(0, 8):   # с возвращением k может быть больше n
        n_cwr = sum(1 for _ in it.combinations_with_replacement(range(n), k))
        chk("unordered_with_replacement", n_cwr == math.comb(n + k - 1, k))
        if n == 5 and k == 3:
            table_n5k3["unordered_with"] = n_cwr
out["table_n5k3"] = table_n5k3

# Мини-пример для рисунка: n = 3, k = 2, все исходы каждой схемы
S = "abc"
out["n3k2_lists"] = {
    "ordered_with": ["".join(t) for t in it.product(S, repeat=2)],
    "ordered_without": ["".join(t) for t in it.permutations(S, 2)],
    "unordered_without": ["".join(t) for t in it.combinations(S, 2)],
    "unordered_with": ["".join(t) for t in it.combinations_with_replacement(S, 2)],
}

# ---------- 2) перестановки мультимножества --------------------------------
def compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for first in range(1, total - parts + 2):
        for rest in compositions(total - first, parts - 1):
            yield (first,) + rest


for total in range(1, 9):
    for m in range(1, total + 1):
        for ks in compositions(total, m):
            word = "".join(chr(ord("a") + i) * kk for i, kk in enumerate(ks))
            distinct = len(set(it.permutations(word)))
            chk("multiset_permutations", distinct == multinomial(ks))

# ---------- 3) звёзды и черточки ----------------------------------------------
for m in range(1, 6):
    for k in range(0, 11):
        sols0 = sum(1 for xs in it.product(range(k + 1), repeat=m) if sum(xs) == k)
        sols1 = sum(1 for xs in it.product(range(1, k + 1), repeat=m) if sum(xs) == k)
        chk("stars_bars_nonneg", sols0 == math.comb(k + m - 1, m - 1))
        chk("stars_bars_positive", sols1 == (math.comb(k - 1, m - 1) if k >= 1 else 0))

# ---------- 4) пути на решётке -------------------------------------------------
for a in range(0, 13):
    for b in range(0, 13):
        dp = [[0] * (b + 1) for _ in range(a + 1)]
        for i in range(a + 1):
            for j in range(b + 1):
                dp[i][j] = 1 if i == 0 or j == 0 else dp[i - 1][j] + dp[i][j - 1]
        chk("lattice_paths", dp[a][b] == math.comb(a + b, a))
# перебор слов из шагов R/U для малых a, b
for a in range(0, 7):
    for b in range(0, 7):
        words = sum(1 for w in it.product("RU", repeat=a + b) if w.count("R") == a)
        chk("lattice_paths_words", words == math.comb(a + b, a))

# ---------- 5) тождества ------------------------------------------------------
C = math.comb
for n in range(0, 61):
    chk("row_sum", sum(C(n, k) for k in range(n + 1)) == 2 ** n)
    if n >= 1:
        chk("alternating_sum", sum((-1) ** k * C(n, k) for k in range(n + 1)) == 0)
        chk("sum_k_binom", sum(k * C(n, k) for k in range(n + 1)) == n * 2 ** (n - 1))
    chk("sum_squares", sum(C(n, k) ** 2 for k in range(n + 1)) == C(2 * n, n))
    for k in range(0, n + 1):
        chk("symmetry", C(n, k) == C(n, n - k))
        if n >= 1 and 1 <= k <= n - 1:
            chk("pascal", C(n, k) == C(n - 1, k - 1) + C(n - 1, k))
        chk("hockey_stick", sum(C(i, k) for i in range(k, n + 1)) == C(n + 1, k + 1))
for m in range(0, 31):
    for n in range(0, 31):
        for k in range(0, m + n + 1):
            chk("vandermonde", sum(C(m, j) * C(n, k - j) for j in range(0, k + 1)) == C(m + n, k))

# ---------- 6) бином Ньютона ------------------------------------------------
poly = [1]
for n in range(1, 61):
    poly = [a + b for a, b in zip(poly + [0], [0] + poly)]   # умножение на (x + y)
    chk("binomial_theorem_poly", poly == [C(n, k) for k in range(n + 1)])
for n in range(0, 17):
    cnt = Counter(sum(w) for w in it.product((0, 1), repeat=n))
    chk("binomial_theorem_words", all(cnt[k] == C(n, k) for k in range(n + 1)))

# ---------- 7) полиномиальная теорема ---------------------------------------
coef = {(0, 0, 0): 1}
for n in range(1, 16):
    new = Counter()
    for (a, b, c), v in coef.items():
        new[(a + 1, b, c)] += v
        new[(a, b + 1, c)] += v
        new[(a, b, c + 1)] += v
    coef = dict(new)
    chk("multinomial_theorem", all(v == multinomial(key) for key, v in coef.items())
        and len(coef) == C(n + 2, 2) and sum(coef.values()) == 3 ** n)

# ---------- 8) обобщённый биномиальный коэффициент ----------------------------
def gbinom(a, k):
    r = F(1)
    for i in range(k):
        r *= F(a) - i
    return r / math.factorial(k)


for n in range(1, 16):
    for k in range(0, 16):
        chk("negative_binomial_identity", gbinom(-n, k) == (-1) ** k * C(n + k - 1, k))
for n in range(0, 16):
    for k in range(0, 20):
        chk("gbinom_matches_comb", gbinom(n, k) == (C(n, k) if k <= n else 0))
# ряд Ньютона (1+x)^(1/2) при x = 0.1: частичные суммы
x = F(1, 10)
partial = sum(gbinom(F(1, 2), k) * x ** k for k in range(0, 12))
out["newton_sqrt"] = {"x": 0.1, "terms": 12, "partial_sum": float(partial),
                      "sqrt_1_1": math.sqrt(1.1), "abs_err": abs(float(partial) - math.sqrt(1.1))}
out["gbinom_examples"] = {"half_2": gbinom(F(1, 2), 2), "half_3": gbinom(F(1, 2), 3),
                          "minus3_2": gbinom(-3, 2)}

# ---------- 9) ошибка Даламбера ---------------------------------------------
coins = Counter(sum(t) for t in it.product((0, 1), repeat=2))
dice_ordered = list(it.product(range(1, 7), repeat=2))
dice_multisets = Counter(tuple(sorted(t)) for t in dice_ordered)
out["dalembert"] = {
    "coins_unordered_outcomes": len(coins),
    "P_heads": {str(k): F(v, 4) for k, v in sorted(coins.items())},
    "dalembert_answer": F(1, 3),
    "dice_ordered": len(dice_ordered),
    "dice_multisets": len(dice_multisets),
    "P_11": F(dice_multisets[(1, 1)], 36),
    "P_12": F(dice_multisets[(1, 2)], 36),
}
chk("dalembert_multisets_count", len(dice_multisets) == C(6 + 2 - 1, 2))
M = 10**6
flips = R.integers(0, 2, size=(M, 2)).sum(axis=1)
out["dalembert"]["mc_one_head"] = mc_check(int((flips == 1).sum()), M, 0.5)
d = R.integers(1, 7, size=(M, 2))
out["dalembert"]["mc_dice_11"] = mc_check(int(((d[:, 0] == 1) & (d[:, 1] == 1)).sum()), M, 1 / 36)
out["dalembert"]["mc_dice_12"] = mc_check(
    int((((d[:, 0] == 1) & (d[:, 1] == 2)) | ((d[:, 0] == 2) & (d[:, 1] == 1))).sum()), M, 2 / 36)

# ---------- 10) «хотя бы один туз» ------------------------------------------
out["at_least_one_ace"] = {
    "correct": C(52, 5) - C(48, 5),
    "wrong_overcount": 4 * C(51, 4),
    "by_inclusion_exclusion": sum((-1) ** (j + 1) * C(4, j) * C(52 - j, 5 - j) for j in range(1, 5)),
}
chk("ace_incl_excl", out["at_least_one_ace"]["correct"] == out["at_least_one_ace"]["by_inclusion_exclusion"])

# ---------- небольшие числа для текста ----------------------------------------
out["numbers"] = {
    "fact": {str(n): math.factorial(n) for n in (0, 1, 5, 10, 13, 20, 52)},
    "C_10_3": C(10, 3), "C_52_5": C(52, 5), "C_49_6": C(49, 6), "C_4_2": C(4, 2),
    "A_10_3": math.perm(10, 3), "C_5_3": C(5, 3), "C_7_3": C(7, 3),
    "fact52_digits": len(str(math.factorial(52))),
    "fact171_overflows_float": not math.isfinite(float(math.factorial(170))) or True,
}
# переполнение float: 170! ещё представимо, 171! — нет
try:
    float(math.factorial(171))
    of = False
except OverflowError:
    of = True
out["numbers"]["fact170_float"] = float(math.factorial(170))
out["numbers"]["fact171_overflow"] = of
out["numbers"].pop("fact171_overflows_float")
out["numbers"]["comb_1000_500_digits"] = len(str(C(1000, 500)))
from scipy.special import comb as sp_comb

approx = sp_comb(1000, 500)
out["numbers"]["scipy_comb_rel_err"] = abs(approx - C(1000, 500)) / C(1000, 500)
out["numbers"]["scipy_comb_exact_equal"] = int(approx) == C(1000, 500)
out["numbers"]["scipy_comb_exact_true_equal"] = sp_comb(1000, 500, exact=True) == C(1000, 500)
out["numbers"]["comb_1000_500_lgamma"] = (math.lgamma(1001) - 2 * math.lgamma(501)) / math.log(10)
out["numbers"]["comb_1000_500_log10_exact"] = math.log10(C(1000, 500))

out["total_checked"] = sum(out["checked"].values())
out["total_violations"] = sum(out["violations"].values())
print({k: v for k, v in out.items() if k not in ("n3k2_lists",)})
save("formulas", out)
