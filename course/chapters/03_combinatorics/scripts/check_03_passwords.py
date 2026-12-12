"""check_03_passwords.py — пример «на пальцах»: PIN-коды и пароли.

1) PIN из 4 цифр: перебор всех 10^4 кодов, классификация по «шаблону
   повторов» (все разные, одна пара, две пары, тройка, четыре одинаковых)
   и сверка с формулами размещений/сочетаний.
2) Пространство паролей: s^L для алфавитов s = 10, 26, 62, 94 и длин L;
   «вес» в битах L·log2 s; время полного перебора при ЗАДАННОЙ скорости
   G = 10^10 попыток/с (это параметр модели, а не измерение).
3) «Хотя бы одна цифра»: s^L − (s−10)^L; формула сверяется перебором на
   уменьшенной модели (алфавит из 3 букв и 2 цифр, длина 6).
4) Парольная фраза из k слов словаря 6^5 = 7776 слов (слово выбирается
   пятью бросками кости): 7776^k вариантов, k·log2 7776 бит.
Все числа точные (int); модель — равновероятный выбор, о чём сказано в главе.
"""
import itertools as it
import math
from collections import Counter

from common import save

C = math.comb
out = {}
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def human(sec):
    """Время в удобных единицах (строка для таблицы)."""
    for unit, size in (("лет", 365.25 * 24 * 3600), ("сут", 86400), ("ч", 3600), ("мин", 60), ("с", 1)):
        if sec >= size or unit == "с":
            v = sec / size
            if v >= 1e4 or v < 1e-2:
                m, e = f"{v:.1e}".split("e")
                return f"{m}·10{str(int(e)).translate(SUP)} {unit}"
            return f"{v:.3g} {unit}"

# ---------- 1) PIN -----------------------------------------------------------
patt = Counter()
for pin in it.product(range(10), repeat=4):
    m = tuple(sorted(Counter(pin).values(), reverse=True))
    patt[m] += 1
formula = {
    (1, 1, 1, 1): math.perm(10, 4),                          # все цифры разные
    (2, 1, 1): C(4, 2) * 10 * 9 * 8,                         # aabc
    (2, 2): C(10, 2) * (math.factorial(4) // (2 * 2)),       # aabb
    (3, 1): C(4, 3) * 10 * 9,                                # aaab
    (4,): 10,                                                # aaaa
}
names = {(1, 1, 1, 1): "all_distinct", (2, 1, 1): "one_pair", (2, 2): "two_pairs",
         (3, 1): "triple", (4,): "four_same"}
out["pin"] = {names[k]: {"enum": patt[k], "formula": v, "match": patt[k] == v} for k, v in formula.items()}
out["pin"]["total"] = sum(patt.values())
out["pin"]["sum_formulas"] = sum(formula.values())
out["pin"]["all_match"] = all(out["pin"][names[k]]["match"] for k in formula)
out["pin"]["P_all_distinct"] = math.perm(10, 4) / 10 ** 4

# ---------- 2) пароли -----------------------------------------------------------
G = 10 ** 10                       # попыток в секунду — параметр модели
YEAR = 365.25 * 24 * 3600
rows = []
for s, name in ((10, "цифры"), (26, "строчные латинские"), (62, "латиница + цифры"), (94, "печатные ASCII")):
    for L in (4, 6, 8, 12, 16):
        N = s ** L
        rows.append({"s": s, "alphabet": name, "L": L, "N": N, "bits": L * math.log2(s),
                     "seconds": N / G, "years": N / G / YEAR, "time_human": human(N / G)})
out["passwords"] = {"G": G, "rows": rows}
out["passwords"]["log2"] = {str(s): math.log2(s) for s in (10, 26, 62, 94, 7776)}

# ---------- 3) «хотя бы одна цифра» -------------------------------------------
alpha = "abc01"
L = 6
brute = sum(1 for w in it.product(alpha, repeat=L) if any(ch.isdigit() for ch in w))
out["at_least_one_digit_small"] = {"alphabet": alpha, "L": L, "brute": brute,
                                   "formula": 5 ** L - 3 ** L, "match": brute == 5 ** L - 3 ** L}
exact2 = sum(1 for w in it.product(alpha, repeat=L) if sum(ch.isdigit() for ch in w) == 2)
out["exactly_two_digits_small"] = {"brute": exact2, "formula": C(L, 2) * 2 ** 2 * 3 ** (L - 2),
                                   "match": exact2 == C(L, 2) * 2 ** 2 * 3 ** (L - 2)}
N62 = 62 ** 8
with_digit = 62 ** 8 - 52 ** 8
out["policy_62_8"] = {"N": N62, "with_digit": with_digit, "share_with_digit": with_digit / N62,
                      "bits_all": 8 * math.log2(62), "bits_with_digit": math.log2(with_digit)}

# ---------- 4) парольные фразы --------------------------------------------------
W = 6 ** 5
out["passphrase"] = {"W": W, "rows": [{"k": k, "N": W ** k, "bits": k * math.log2(W),
                                       "years": W ** k / G / YEAR, "time_human": human(W ** k / G)} for k in (3, 4, 5, 6, 7)]}
# какой длины пароль из 62 символов даёт столько же бит, сколько 6 слов
out["passphrase"]["equiv_len_62_for_6_words"] = 6 * math.log2(W) / math.log2(62)
print(out["pin"], out["at_least_one_digit_small"], out["exactly_two_digits_small"], out["policy_62_8"])
for r in rows:
    print(r["s"], r["L"], f"{r['bits']:.1f}", f"{r['years']:.3g}")
print(out["passphrase"])
save("passwords", out)
