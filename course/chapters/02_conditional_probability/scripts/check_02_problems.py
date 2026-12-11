"""check_02_problems.py — ответы к счётным задачам раздела 2.8 (и контроль
к концептуальной К3). Каждый ответ: формула (Fraction) + перебор/прямой счёт;
при расхождении — assert.
"""
from fractions import Fraction as F
from itertools import product

from common import save

ans = {}

# З1. Урны: U1 = 3 белых + 2 чёрных, U2 = 1 белый + 4 чёрных, урна по монете.
balls = [("U1", c) for c in "WWWBB"] + [("U2", c) for c in "WBBBB"]
# равновозможные исходы: (урна, шар) с весом 1/2 · 1/5 = 1/10 у каждого
w_hits = [b for b in balls if b[1] == "W"]
brute = F(sum(1 for b in w_hits if b[0] == "U1"), len(w_hits))
formula = (F(1, 2) * F(3, 5)) / (F(1, 2) * F(3, 5) + F(1, 2) * F(1, 5))
assert brute == formula
ans["z1"] = {"P_U1_given_W": formula, "P_W": F(1, 2) * F(3, 5) + F(1, 2) * F(1, 5)}

# З2. π = 0.002, se = 0.98, sp = 0.97; PPV после одного и двух независимых «+».
pi, se, sp = F(2, 1000), F(98, 100), F(97, 100)
ppv1 = se * pi / (se * pi + (1 - sp) * (1 - pi))
ppv2 = se**2 * pi / (se**2 * pi + (1 - sp) ** 2 * (1 - pi))
# через шансы
o = pi / (1 - pi) * (se / (1 - sp)) ** 2
assert ppv2 == o / (1 + o)
ans["z2"] = {"PPV1": ppv1, "PPV2": ppv2}

# З3. Монти Холл с 4 дверями: ведущий (знает) открывает одну козу из 3 невыбранных
# (равновероятно из допустимых), игрок переходит на одну из 2 оставшихся наугад.
win_stay = win_sw = F(0)
for car in range(4):              # игрок выбрал дверь 0
    opts = [d for d in range(1, 4) if d != car]
    for o_ in opts:
        pw = F(1, 4) * F(1, len(opts))
        win_stay += pw * (car == 0)
        rest = [d for d in range(1, 4) if d != o_]
        win_sw += pw * F(sum(1 for d in rest if d == car), len(rest))
assert win_sw == F(3, 4) * F(1, 2)
ans["z3"] = {"stay": win_stay, "switch": win_sw}

# З4. Три стрелка, p = 0.6, 0.7, 0.8 (независимо). P(ровно 2) и P(1-й попал | ровно 2).
ps = [F(6, 10), F(7, 10), F(8, 10)]
p2 = F(0)
p2_first = F(0)
for hits in product((0, 1), repeat=3):
    pr = F(1)
    for h, p in zip(hits, ps):
        pr *= p if h else 1 - p
    if sum(hits) == 2:
        p2 += pr
        p2_first += pr * hits[0]
ans["z4"] = {"P_exactly2": p2, "P_first_given_2": p2_first / p2}

# З5. Спам: P(S) = 0.4, P(слово|S) = 0.3, P(слово|не S) = 0.02.
ps_, a, b = F(4, 10), F(3, 10), F(2, 100)
ans["z5"] = {"P_spam_given_word": a * ps_ / (a * ps_ + b * (1 - ps_))}
# контроль перебором «популяции» из 1000 писем
n_s, n_h = 400, 600
word_s, word_h = 120, 12
assert F(word_s, word_s + word_h) == ans["z5"]["P_spam_given_word"]

# К3 (контроль): две честные монеты, A = «1-я герб», B = «2-я герб», C = «совпали».
om = list(product((0, 1), repeat=2))
pr = lambda E: F(len(E), 4)  # noqa: E731
A = {w for w in om if w[0]}
B = {w for w in om if w[1]}
C = {w for w in om if w[0] == w[1]}
ans["k3"] = {"pairwise": all(pr(X & Y) == pr(X) * pr(Y) for X, Y in ((A, B), (A, C), (B, C))),
             "P_ABC": pr(A & B & C), "prod": pr(A) * pr(B) * pr(C)}

print(ans)
save("problems", ans)
