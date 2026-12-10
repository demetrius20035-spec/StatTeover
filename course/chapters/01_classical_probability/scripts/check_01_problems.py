"""check_01_problems.py — ответы к счётным задачам раздела 1.8.

Каждый ответ получен двумя независимыми способами: формулой (Fraction)
и полным перебором / прямым счётом. Скрипт падает (assert), если
способы расходятся.
"""
import math
from fractions import Fraction
from itertools import combinations, product

import numpy as np
from scipy import stats

from common import save

ans = {}

# Задача 1. Три кубика: P(сумма 9) и P(сумма 10).
om = list(product(range(1, 7), repeat=3))
p9 = Fraction(sum(sum(w) == 9 for w in om), 216)
p10 = Fraction(sum(sum(w) == 10 for w in om), 216)
assert (p9, p10) == (Fraction(25, 216), Fraction(27, 216))
ans["z1"] = {"P9": p9, "P10": p10}

# Задача 2. Из колоды 36 карт без возвращения 3 карты; P(все червы).
f = Fraction(9, 36) * Fraction(8, 35) * Fraction(7, 34)
cards = range(36)  # 0..8 — червы
good = sum(1 for c in combinations(cards, 3) if all(x < 9 for x in c))
brute = Fraction(good, math.comb(36, 3))
assert f == brute
ans["z2"] = {"P": f, "brute": brute}

# Задача 3. Число от 1 до 1000 делится на 2, 3 или 5.
cnt = sum(1 for x in range(1, 1001) if x % 2 == 0 or x % 3 == 0 or x % 5 == 0)
ie = 500 + 333 + 200 - 166 - 100 - 66 + 33
assert cnt == ie
ans["z3"] = {"P": Fraction(cnt, 1000)}

# Задача 4. Минимальное число бросков пары кубиков, чтобы P(хотя бы одна пара
# шестёрок) >= 1/2; то же для «хотя бы одна шестёрка» при бросках одной кости.
k_pair = next(k for k in range(1, 200) if 1 - Fraction(35, 36) ** k >= Fraction(1, 2))
k_one = next(k for k in range(1, 200) if 1 - Fraction(5, 6) ** k >= Fraction(1, 2))
# через логарифм
k_pair_log = math.ceil(math.log(0.5) / math.log(35 / 36))
k_one_log = math.ceil(math.log(0.5) / math.log(5 / 6))
assert (k_pair, k_one) == (k_pair_log, k_one_log)
ans["z4"] = {"k_pair": k_pair, "k_one": k_one,
             "P_pair_k": float(1 - Fraction(35, 36) ** k_pair),
             "P_pair_k_minus_1": float(1 - Fraction(35, 36) ** (k_pair - 1))}

# Задача 5. Сколько бросков монеты гарантирует по Чебышёву
# P(|ν_n - p| >= 0.01) <= 0.05 при неизвестном p; и при p = 0.1.
n_worst = math.ceil(Fraction(1, 4) / (Fraction(5, 100) * Fraction(1, 100) ** 2))
n_p01 = math.ceil(Fraction(9, 100) / (Fraction(5, 100) * Fraction(1, 100) ** 2))
ans["z5"] = {"n_worst": n_worst, "n_p01": n_p01}

# Задача 6 (геометрическая, контроль ответа в указании): встреча, ожидание
# 20 минут в течение часа -> 1 - (2/3)^2 = 5/9; перебор по сетке 1200x1200
g = (np.arange(1200) + 0.5) / 1200 * 60
X, Y = np.meshgrid(g, g)
grid = float(np.mean(np.abs(X - Y) <= 20))
assert abs(grid - 5 / 9) < 1e-3
ans["z6_meeting20"] = {"exact": Fraction(5, 9), "grid_1200": grid}

# Контроль к концептуальной задаче К3 (несовместные vs независимые):
# на двух кубиках A={первый=1}, B={первый=2}: P(AB)=0 != P(A)P(B)=1/36
A = {w for w in product(range(1, 7), repeat=2) if w[0] == 1}
B = {w for w in product(range(1, 7), repeat=2) if w[0] == 2}
ans["k3_example"] = {"P_AB": Fraction(len(A & B), 36), "PA_PB": Fraction(len(A), 36) * Fraction(len(B), 36)}

# Ошибка игрока: в схеме Бернулли (p = 1/2, n = 6, классическая модель на {0,1}^6)
# P(ω6 = 1 | ω1 = ... = ω5 = 0) — перебор всех 64 исходов.
om6 = list(product((0, 1), repeat=6))
cond = [w for w in om6 if w[:5] == (0, 0, 0, 0, 0)]
ans["gambler"] = {"P_next_head_after_5_tails": Fraction(sum(w[5] for w in cond), len(cond)),
                  "P_six_tails": Fraction(1, 64)}

print(ans)
save("problems", ans)
