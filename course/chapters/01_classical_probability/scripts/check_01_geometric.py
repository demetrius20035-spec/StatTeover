"""check_01_geometric.py — геометрическая вероятность.

  * задача о встрече (ждут 15 и 20 минут в течение часа): 1-(1-τ/T)^2;
  * игла Бюффона (l=1, d=2): P = 2l/(πd) = 1/π. Чтобы не «подсовывать» π
    в моделирование, направление иглы получаем выбором точки, равномерной
    в единичном круге (отбор из квадрата), и нормировкой — без вызова π;
  * парадокс Бертрана: три «естественных» способа выбрать случайную хорду
    дают 1/3, 1/2, 1/4 для события «хорда длиннее стороны вписанного
    правильного треугольника».
Для каждого: точное значение, MC n=10^6, CI Клоппера–Пирсона.
Дополнительно сохраняются выборки для рисунков (data/geometric_samples.npz).
"""
import math
import os

import numpy as np

from common import DATA, mc_check, rng, save

R = rng(3)
NMC = 10**6
out = {}

# ---------- задача о встрече -------------------------------------------
T = 60.0
meet = {}
x = R.uniform(0, T, NMC)
y = R.uniform(0, T, NMC)
for tau in (15.0, 20.0):
    p = 1 - (1 - tau / T) ** 2
    k = int(np.sum(np.abs(x - y) <= tau))
    meet[int(tau)] = {"exact": p, "check": mc_check(k, NMC, p)}
out["meeting"] = meet

# ---------- игла Бюффона ------------------------------------------------
l, d = 1.0, 2.0


def random_unit_vectors(n, gen=None):
    """Равномерно распределённые направления без использования π."""
    gen = R if gen is None else gen
    res = np.empty((0, 2))
    while len(res) < n:
        v = gen.uniform(-1, 1, size=(2 * n, 2))
        r2 = (v**2).sum(axis=1)
        v = v[(r2 > 1e-12) & (r2 <= 1.0)]
        res = np.vstack([res, v / np.sqrt((v**2).sum(axis=1))[:, None]])
    return res[:n]


u = random_unit_vectors(NMC)
yc = R.uniform(0, d / 2, NMC)          # расстояние центра до ближайшей прямой
half_proj = (l / 2) * np.abs(u[:, 1])  # полупроекция иглы на нормаль к прямым
cross = yc <= half_proj
kb = int(cross.sum())
p_buffon = 2 * l / (math.pi * d)
pi_hat = 2 * l / (d * kb / NMC)
# 95% CI для π через CI для p (монотонное преобразование)
chk = mc_check(kb, NMC, p_buffon)
out["buffon"] = {
    "l": l, "d": d, "exact": p_buffon, "check": chk,
    "pi_hat": pi_hat,
    "pi_ci": [2 * l / (d * chk["ci_hi"]), 2 * l / (d * chk["ci_lo"])],
    "pi_true": math.pi,
}

# ---------- Бертран ------------------------------------------------------
side = math.sqrt(3.0)  # сторона вписанного треугольника при R = 1
# (a) два случайных конца на окружности
th = R.uniform(0, 2 * math.pi, size=(NMC, 2))
len_a = 2 * np.abs(np.sin((th[:, 0] - th[:, 1]) / 2))
# (b) случайный радиус и случайная точка на нём (расстояние от центра ~ U[0,1])
rho = R.uniform(0, 1, NMC)
len_b = 2 * np.sqrt(1 - rho**2)
# (c) случайная середина хорды, равномерная в круге
pts = random_unit_vectors(NMC) * np.sqrt(R.uniform(0, 1, NMC))[:, None]
rc = np.sqrt((pts**2).sum(axis=1))
len_c = 2 * np.sqrt(1 - rc**2)
bert = {}
for name, L, p in (("endpoints", len_a, 1 / 3), ("radius", len_b, 1 / 2), ("midpoint", len_c, 1 / 4)):
    bert[name] = {"exact": p, "check": mc_check(int(np.sum(L > side)), NMC, p),
                  "mean_length": float(L.mean())}
out["bertrand"] = bert

# --- независимая повторная проверка иглы Бюффона на 10^7 испытаний
# (заранее не планировалась: добавлена, когда основной прогон 10^6 дал z≈2;
# исходный результат НЕ перезаписывается — оба попадают в отчёт)
R2 = rng(33)
k_big, n_big = 0, 0
for _ in range(10):
    uu = random_unit_vectors(NMC, R2)
    yy = R2.uniform(0, d / 2, NMC)
    k_big += int(np.sum(yy <= (l / 2) * np.abs(uu[:, 1])))
    n_big += NMC
chk_big = mc_check(k_big, n_big, p_buffon)
out["buffon_rerun_1e7"] = {"check": chk_big, "pi_hat": 2 * l / (d * k_big / n_big)}

np.savez_compressed(
    os.path.join(DATA, "geometric_samples.npz"),
    meet_x=x[:4000], meet_y=y[:4000],
    len_a=len_a[:200_000], len_b=len_b[:200_000], len_c=len_c[:200_000],
    th=th[:60], rho=rho[:60], pts=pts[:60],
)

for k, v in out.items():
    print(k, v)
save("geometric", out)
