"""check_02_measure.py — точные проверки теорем главы 02 (fractions.Fraction).

  * Th 2.1: P(·|A) — вероятностная мера (нормировка, неотрицательность,
    аддитивность, дополнение) на случайных конечных пространствах
    со случайными рациональными весами;
  * Th 2.2: формула умножения для цепочек из 2..5 событий;
  * Th 2.3: формула полной вероятности для случайных разбиений (2..6 частей);
  * Th 2.4: формула Байеса; апостериорные вероятности по разбиению дают 1;
  * Th 2.5: форма шансов: O(H|B) = Λ · O(H);
  * Th 2.6: замена независимых в совокупности событий их дополнениями
    сохраняет независимость (произведение 3 неравномерных пространств,
    все 2^3 вариантов дополнений);
  * Утв. 2.7–2.9: контрпримеры (Бернштейн; тройное произведение без попарной
    независимости; условная независимость ≠ независимость и наоборот).
Ожидаемое число нарушений — 0.
"""
from fractions import Fraction
from fractions import Fraction as F
from itertools import combinations, product

from common import rng, save

R = rng(1)
viol = {}
checked = {}


def tick(name, ok):
    checked[name] = checked.get(name, 0) + 1
    viol[name] = viol.get(name, 0) + (not ok)


def random_space():
    n = int(R.integers(8, 41))
    w = [Fraction(int(x)) for x in R.integers(1, 50, size=n)]
    tot = sum(w)
    w = [x / tot for x in w]

    def P(A):
        return sum((w[i] for i in A), Fraction(0))

    return n, P


def rand_event(n, p=None):
    p = R.uniform(0.1, 0.9) if p is None else p
    return frozenset(i for i in range(n) if R.random() < p)


for trial in range(3000):
    n, P = random_space()
    full = frozenset(range(n))
    A = rand_event(n)
    if P(A) == 0:
        continue
    Pc = lambda B: P(B & A) / P(A)  # noqa: E731
    B, C = rand_event(n), rand_event(n)
    Cd = C - B
    tick("cond_normalization", Pc(full) == 1)
    tick("cond_nonneg", Pc(B) >= 0)
    tick("cond_additivity", Pc(B | Cd) == Pc(B) + Pc(Cd))
    tick("cond_complement", Pc(full - B) == 1 - Pc(B))
    tick("cond_of_A_is_1", Pc(A) == 1)

    # формула умножения: цепочка из m событий
    m = 2 + trial % 4
    ev = [rand_event(n, 0.7) for _ in range(m)]
    inter = full
    prod_ = Fraction(1)
    ok = True
    for E in ev:
        if P(inter) == 0:
            ok = None
            break
        prod_ *= P(inter & E) / P(inter)
        inter = inter & E
    if ok is not None:
        tick("multiplication", prod_ == P(inter))

    # разбиение на k частей
    k = 2 + trial % 5
    labels = R.integers(0, k, size=n)
    H = [frozenset(i for i in range(n) if labels[i] == j) for j in range(k)]
    tot = sum((P(B & h) / P(h) * P(h) for h in H if P(h) > 0), Fraction(0))
    tick("total_probability", tot == P(B))
    if P(B) > 0:
        post = [P(B & h) / P(h) * P(h) / tot for h in H if P(h) > 0]
        direct = [P(h & B) / P(B) for h in H if P(h) > 0]
        tick("bayes", post == direct)
        tick("posterior_sums_to_1", sum(post) == 1)
        # форма шансов для H0 против его дополнения
        h0 = H[0]
        if 0 < P(h0) < 1 and P(B & (full - h0)) > 0:
            lr = (P(B & h0) / P(h0)) / (P(B & (full - h0)) / P(full - h0))
            prior_odds = P(h0) / (1 - P(h0))
            post_odds = P(h0 & B) / P((full - h0) & B)
            tick("odds_form", post_odds == lr * prior_odds)

# ---------- Th 2.6: дополнения независимых событий -----------------------
for trial in range(300):
    sizes = [int(x) for x in R.integers(2, 6, size=3)]
    ws = []
    for s in sizes:
        w = [Fraction(int(x)) for x in R.integers(1, 20, size=s)]
        t = sum(w)
        ws.append([x / t for x in w])
    omega = list(product(*[range(s) for s in sizes]))

    def P3(E):
        return sum((ws[0][a] * ws[1][b] * ws[2][c] for (a, b, c) in E), Fraction(0))

    subsets = [frozenset(i for i in range(s) if R.random() < 0.5) for s in sizes]
    base = [frozenset(w for w in omega if w[j] in subsets[j]) for j in range(3)]
    full3 = frozenset(omega)
    for flips in product((0, 1), repeat=3):
        E = [full3 - base[j] if flips[j] else base[j] for j in range(3)]
        ok = True
        for r_ in (2, 3):
            for idx in combinations(range(3), r_):
                inter = full3
                prod_ = Fraction(1)
                for j in idx:
                    inter &= E[j]
                    prod_ *= P3(E[j])
                ok &= P3(inter) == prod_
        tick("complements_mutual_independence", ok)

# ---------- контрпримеры ------------------------------------------------
# Бернштейн: Ω={1,2,3,4}, A={1,4}, B={2,4}, C={3,4}
O4 = {1, 2, 3, 4}
p4 = lambda E: Fraction(len(E), 4)  # noqa: E731
A, B, C = {1, 4}, {2, 4}, {3, 4}
bern = {
    "P_A": p4(A), "P_AB": p4(A & B), "P_A_P_B": p4(A) * p4(B),
    "pairwise": all(p4(X & Y) == p4(X) * p4(Y) for X, Y in ((A, B), (A, C), (B, C))),
    "P_ABC": p4(A & B & C), "P_A_P_B_P_C": p4(A) * p4(B) * p4(C),
    "P_C_given_AB": p4(A & B & C) / p4(A & B),
}
# тройное произведение без попарной независимости: Ω={1..8}
p8 = lambda E: Fraction(len(E), 8)  # noqa: E731
A8, B8, C8 = {1, 2, 3, 4}, {1, 2, 3, 5}, {1, 6, 7, 8}
triple = {
    "P_ABC": p8(A8 & B8 & C8), "prod": p8(A8) * p8(B8) * p8(C8),
    "P_AB": p8(A8 & B8), "P_A_P_B": p8(A8) * p8(B8),
}
# условная независимость не влечёт независимость: монета «честная» или «кривая» (0.9)
half, q = Fraction(1, 2), Fraction(9, 10)
P_H1 = half * half + half * q
P_H1H2 = half * half * half + half * q * q
ci_not_ind = {"P_H1": P_H1, "P_H1H2": P_H1H2, "P_H1_sq": P_H1 * P_H1,
              "P_H2_given_H1": P_H1H2 / P_H1}
# независимость не влечёт условную: две честные монеты, C = «совпали»
om2 = list(product((0, 1), repeat=2))
pa = lambda E: Fraction(len(E), 4)  # noqa: E731
X = {w for w in om2 if w[0] == 1}
Y = {w for w in om2 if w[1] == 1}
Cs = {w for w in om2 if w[0] == w[1]}
ind_not_ci = {"P_XY": pa(X & Y), "P_X_P_Y": pa(X) * pa(Y),
              "P_XY_given_C": pa(X & Y & Cs) / pa(Cs),
              "P_X_given_C_P_Y_given_C": (pa(X & Cs) / pa(Cs)) * (pa(Y & Cs) / pa(Cs))}

# пример для рисунка: две кости, A = «сумма >= 9», B = «на первой 6»
om36 = list(product(range(1, 7), repeat=2))
Ad = {w for w in om36 if sum(w) >= 9}
Bd = {w for w in om36 if w[0] == 6}
dice = {"n_A": len(Ad), "n_B": len(Bd), "n_AB": len(Ad & Bd),
        "P_B": F(len(Bd), 36), "P_A": F(len(Ad), 36), "P_B_given_A": F(len(Ad & Bd), len(Ad)),
        "P_A_given_B": F(len(Ad & Bd), len(Bd))}

total_v = sum(viol.values())
total_c = sum(checked.values())
print("violations:", viol)
print("checked:", checked)
print("bernstein", bern, "\ntriple", triple, "\nci", ci_not_ind, "\nind", ind_not_ci)
save("measure", {"violations": viol, "checked": checked, "total_violations": total_v,
                 "total_checked": total_c, "bernstein": bern, "triple_no_pairwise": triple,
                 "cond_indep_not_indep": ci_not_ind, "indep_not_cond_indep": ind_not_ci, "dice": dice})
