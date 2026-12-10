"""check_01_axioms.py — аксиомы Колмогорова и формулы сложения.

Проверяется ТОЧНО (fractions.Fraction, без плавающей точки):
  * Th 1.1: классическая вероятность на Ω = {два кубика} (36 исходов)
    удовлетворяет аксиомам (нормировка, неотрицательность, аддитивность);
  * Th 1.2: P(∅)=0, P(Ā)=1-P(A), монотонность, P(B\\A)=P(B)-P(A) при A⊆B;
  * Th 1.3: формула сложения для двух событий;
  * Th 1.4: формула включений-исключений для n = 2..6 событий;
  * Th 1.5: неравенства Буля и Бонферрони (S1-S2 <= P(∪) <= S1, P(∪) <= S1-S2+S3).
Всё — на случайно сгенерированных событиях (подмножествах Ω), плюс
повторная проверка на неравномерном конечном Ω (аксиоматическая вероятность
со случайными рациональными весами). Ожидаемое число нарушений — 0.
"""
from fractions import Fraction
from itertools import combinations, product

from common import rng, save

R = rng(1)

# --- Ω: два различимых кубика -------------------------------------------
OMEGA = list(product(range(1, 7), repeat=2))
N = len(OMEGA)
IDX = {w: i for i, w in enumerate(OMEGA)}


def make_P(weights):
    total = sum(weights)
    w = [Fraction(x) / total for x in weights]

    def P(A):  # A — frozenset индексов исходов
        return sum((w[i] for i in A), Fraction(0))

    return P


def random_event(p_incl=None):
    p = R.uniform(0.05, 0.95) if p_incl is None else p_incl
    return frozenset(int(i) for i in range(N) if R.random() < p)


def run_checks(P, n_trials=5000, label=""):
    full = frozenset(range(N))
    empty = frozenset()
    viol = {k: 0 for k in [
        "normalization", "nonnegativity", "additivity_disjoint", "empty",
        "complement", "monotone", "difference", "addition_2",
        "incl_excl", "boole", "bonferroni_lower_S1_S2", "bonferroni_upper_S1_S2_S3",
    ]}
    counts = {k: 0 for k in viol}

    counts["normalization"] += 1
    viol["normalization"] += P(full) != 1
    counts["empty"] += 1
    viol["empty"] += P(empty) != 0

    n_ie_by_n = {n: 0 for n in range(2, 7)}
    for t in range(n_trials):
        A, B = random_event(), random_event()
        counts["nonnegativity"] += 1
        viol["nonnegativity"] += P(A) < 0
        # аддитивность для несовместных: A и B \ A
        Bd = B - A
        counts["additivity_disjoint"] += 1
        viol["additivity_disjoint"] += P(A | Bd) != P(A) + P(Bd)
        counts["complement"] += 1
        viol["complement"] += P(full - A) != 1 - P(A)
        # монотонность и разность: A∩B ⊆ B
        C = A & B
        counts["monotone"] += 1
        viol["monotone"] += not (P(C) <= P(B))
        counts["difference"] += 1
        viol["difference"] += P(B - C) != P(B) - P(C)
        counts["addition_2"] += 1
        viol["addition_2"] += P(A | B) != P(A) + P(B) - P(A & B)

        # включения-исключения и Бонферрони для n событий
        n = 2 + t % 5
        events = [random_event() for _ in range(n)]
        union = frozenset().union(*events)
        S = []
        for k in range(1, n + 1):
            S.append(sum((P(frozenset.intersection(*c)) for c in combinations(events, k)), Fraction(0)))
        ie = sum(((-1) ** (k + 1)) * S[k - 1] for k in range(1, n + 1))
        counts["incl_excl"] += 1
        n_ie_by_n[n] += 1
        viol["incl_excl"] += P(union) != ie
        counts["boole"] += 1
        viol["boole"] += not (P(union) <= S[0])
        counts["bonferroni_lower_S1_S2"] += 1
        viol["bonferroni_lower_S1_S2"] += not (S[0] - S[1] <= P(union))
        if n >= 3:
            counts["bonferroni_upper_S1_S2_S3"] += 1
            viol["bonferroni_upper_S1_S2_S3"] += not (P(union) <= S[0] - S[1] + S[2])
    return {"label": label, "violations": viol, "checked": counts, "incl_excl_by_n": n_ie_by_n}


# 1) классическая (равновозможные исходы)
P_cl = make_P([1] * N)
res_classical = run_checks(P_cl, label="classical, two dice, |Ω|=36")

# 2) неравномерная (аксиоматическая) вероятность на том же Ω
weights = [int(x) for x in R.integers(1, 100, size=N)]
P_ax = make_P(weights)
res_axiomatic = run_checks(P_ax, label="random rational weights on |Ω|=36")

# 3) пример из текста: A = {сумма чётна}, B = {хотя бы одна шестёрка}
A = frozenset(IDX[w] for w in OMEGA if sum(w) % 2 == 0)
B = frozenset(IDX[w] for w in OMEGA if 6 in w)
ex = {
    "P_A": P_cl(A), "P_B": P_cl(B), "P_AB": P_cl(A & B), "P_AuB": P_cl(A | B),
    "P_AuB_formula": P_cl(A) + P_cl(B) - P_cl(A & B),
    "naive_sum": P_cl(A) + P_cl(B),
}

# 4) пример включений-исключений: делимость на 2, 3 или 5 среди 1..1000
nums = range(1, 1001)
cnt = sum(1 for x in nums if x % 2 == 0 or x % 3 == 0 or x % 5 == 0)
terms = {"d2": 1000 // 2, "d3": 1000 // 3, "d5": 1000 // 5, "d6": 1000 // 6,
         "d10": 1000 // 10, "d15": 1000 // 15, "d30": 1000 // 30}
ie_div = terms["d2"] + terms["d3"] + terms["d5"] - terms["d6"] - terms["d10"] - terms["d15"] + terms["d30"]

total_viol = sum(res_classical["violations"].values()) + sum(res_axiomatic["violations"].values())
total_checked = sum(res_classical["checked"].values()) + sum(res_axiomatic["checked"].values())
print(res_classical)
print(res_axiomatic)
print("example:", ex)
print("divisibility: brute", cnt, "IE", ie_div)
print("TOTAL violations:", total_viol, "of", total_checked)

save("axioms", {
    "classical": res_classical,
    "axiomatic": res_axiomatic,
    "total_violations": total_viol,
    "total_checked": total_checked,
    "example_even_six": ex,
    "divisibility": {"brute": cnt, "ie": ie_div, "terms": terms, "P": Fraction(cnt, 1000)},
})
