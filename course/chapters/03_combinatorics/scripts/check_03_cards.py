"""check_03_cards.py — покер и лотерея: формулы против полного перебора.

1) Покер (5 карт из 52): перебираются ВСЕ C(52,5) = 2 598 960 рук,
   каждая классифицируется по комбинации; число рук каждой категории
   сверяется с комбинаторной формулой. Там же — «хотя бы один туз».
2) Лотерея «6 из 49»: перебираются ВСЕ C(49,6) = 13 983 816 билетов при
   фиксированном тираже; распределение числа совпадений сверяется с
   формулой C(6,k)C(43,6−k)/C(49,6) и со scipy.stats.hypergeom.
Перебор детерминирован (случайность не используется).
"""
import itertools as it
import math
from fractions import Fraction as F

import numpy as np
from scipy import stats

from common import DATA, save

C = math.comb
out = {}

# ---------- 1) покер ---------------------------------------------------------
NH = C(52, 5)
hands = np.fromiter(it.combinations(range(52), 5), dtype=np.dtype((np.int8, 5)), count=NH)
ranks = np.sort(hands // 4, axis=1)          # 0 = двойка, …, 12 = туз
suits = hands % 4
flush = (suits == suits[:, :1]).all(axis=1)
# кратности рангов: отсортированный по убыванию вектор кратностей
cnt = np.zeros((NH, 13), dtype=np.int8)
np.add.at(cnt, (np.repeat(np.arange(NH), 5), ranks.ravel()), 1)
mult = -np.sort(-cnt, axis=1)[:, :2]         # две наибольшие кратности
distinct5 = mult[:, 0] == 1
wheel = (ranks == np.array([0, 1, 2, 3, 12])).all(axis=1)
straight = distinct5 & ((ranks[:, 4] - ranks[:, 0] == 4) | wheel)
royal = straight & flush & (ranks[:, 0] == 8)

cat = np.full(NH, "", dtype=object)
labels = [
    ("straight_flush", straight & flush),
    ("four_of_a_kind", mult[:, 0] == 4),
    ("full_house", (mult[:, 0] == 3) & (mult[:, 1] == 2)),
    ("flush", flush & ~straight),
    ("straight", straight & ~flush),
    ("three_of_a_kind", (mult[:, 0] == 3) & (mult[:, 1] == 1)),
    ("two_pair", (mult[:, 0] == 2) & (mult[:, 1] == 2)),
    ("one_pair", (mult[:, 0] == 2) & (mult[:, 1] == 1)),
    ("high_card", distinct5 & ~straight & ~flush),
]
masks = np.stack([m for _, m in labels])
assert (masks.sum(axis=0) == 1).all(), "категории должны быть несовместны и покрывать всё"

formula = {
    "straight_flush": 10 * 4,
    "four_of_a_kind": 13 * 12 * 4,
    "full_house": 13 * C(4, 3) * 12 * C(4, 2),
    "flush": C(13, 5) * 4 - 40,
    "straight": 10 * 4 ** 5 - 40,
    "three_of_a_kind": 13 * C(4, 3) * C(12, 2) * 4 ** 2,
    "two_pair": C(13, 2) * C(4, 2) ** 2 * 11 * 4,
    "one_pair": 13 * C(4, 2) * C(12, 3) * 4 ** 3,
    "high_card": (C(13, 5) - 10) * (4 ** 5 - 4),
}
formula_text = {
    "straight_flush": "10·4",
    "four_of_a_kind": "13·12·4",
    "full_house": "13·C(4,3)·12·C(4,2)",
    "flush": "4·C(13,5) − 40",
    "straight": "10·4⁵ − 40",
    "three_of_a_kind": "13·C(4,3)·C(12,2)·4²",
    "two_pair": "C(13,2)·C(4,2)²·11·4",
    "one_pair": "13·C(4,2)·C(12,3)·4³",
    "high_card": "(C(13,5) − 10)(4⁵ − 4)",
}
poker = []
for (name, m) in labels:
    n_enum = int(m.sum())
    poker.append({"name": name, "formula": formula_text[name], "count_formula": formula[name],
                  "count_enum": n_enum, "match": n_enum == formula[name],
                  "prob": F(formula[name], NH), "one_in": NH / formula[name]})
out["poker"] = {
    "n_hands": NH, "rows": poker, "all_match": all(r["match"] for r in poker),
    "sum_formulas": sum(formula.values()), "royal_enum": int(royal.sum()),
}
# хотя бы один туз
has_ace = (ranks == 12).any(axis=1)
out["poker"]["at_least_one_ace_enum"] = int(has_ace.sum())
out["poker"]["at_least_one_ace_formula"] = NH - C(48, 5)
out["poker"]["at_least_one_ace_wrong"] = 4 * C(51, 4)
# «неправильный» подсчёт двух пар (упорядоченные ранги пар) — в 2 раза больше
out["poker"]["two_pair_wrong_ordered"] = 13 * 12 * C(4, 2) ** 2 * 11 * 4
del hands, cnt, masks

# ---------- 2) лотерея 6 из 49 ------------------------------------------------
NT = C(49, 6)
draw = np.array([3, 11, 17, 25, 38, 44])      # любой фиксированный тираж (в силу симметрии)
is_drawn = np.zeros(49, dtype=bool)
is_drawn[draw] = True
counts = np.zeros(7, dtype=np.int64)
BATCH = 2_000_000
gen = it.combinations(range(49), 6)
while True:
    chunk = np.fromiter(it.islice(gen, BATCH), dtype=np.dtype((np.int8, 6)))
    if chunk.size == 0:
        break
    counts += np.bincount(is_drawn[chunk].sum(axis=1), minlength=7)
lot = []
for k in range(7):
    f = C(6, k) * C(43, 6 - k)
    lot.append({"k": k, "count_formula": f, "count_enum": int(counts[k]), "match": f == int(counts[k]),
                "prob": F(f, NT), "scipy": float(stats.hypergeom.pmf(k, 49, 6, 6)),
                "abs_diff_scipy": abs(float(stats.hypergeom.pmf(k, 49, 6, 6)) - f / NT),
                "one_in": NT / f})
P_ge3 = sum(F(r["count_formula"], NT) for r in lot if r["k"] >= 3)
out["lottery"] = {"n_tickets": NT, "rows": lot, "all_match": all(r["match"] for r in lot),
                  "P_at_least_3": P_ge3, "mean_matches": sum(F(r["k"] * r["count_formula"], NT) for r in lot),
                  "mean_formula": F(6 * 6, 49)}
print(out["poker"]["all_match"], out["lottery"]["all_match"], out["poker"]["at_least_one_ace_enum"])
for r in poker:
    print(r["name"], r["count_formula"], r["count_enum"])
for r in lot:
    print(r["k"], r["count_formula"], r["count_enum"], r["abs_diff_scipy"])
np.savez(f"{DATA}/poker.npz", names=np.array([r["name"] for r in poker]),
         counts=np.array([r["count_formula"] for r in poker]))
save("cards", out)
