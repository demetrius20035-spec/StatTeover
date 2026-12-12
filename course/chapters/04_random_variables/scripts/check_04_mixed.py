"""check_04_mixed.py — смешанные и сингулярные распределения.

1) Модель суточных осадков (пример 4.4): R = 0 с вероятностью 0.6, иначе
   R ~ Exp со средним 4 мм. F(x) = 0.6 + 0.4(1 − e^{−x/4}) при x ≥ 0.
   Проверяется: скачок F в нуле, квантили (медиана = 0, Q(0.9) = 4 ln 4),
   среднее, разложение F = 0.6·F_d + 0.4·F_c (Th. 4.8), ЭФР выборки
   за 10 лет (3650 дней) и полоса DKW.
2) Распределение Кантора: точная функция Кантора для рациональных x
   (троичное разложение с поиском периода, Fraction), самоподобие
   F(x/3) = F(x)/2 и симметрия F(1 − x) = 1 − F(x); выборка
   X = Σ 2 d_k 3^{−k} (d_k — честные биты): нет атомов, нет точек в
   выброшенных интервалах, массы 2^{−k} у отрезков k-го уровня, KS.
   Среднее 1/2 и дисперсия 1/8.
"""
import math
from fractions import Fraction

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(4)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- 1) осадки -------------------------------------------------------------------
p0, mu = 0.6, 4.0


def F_rain(x):
    x = np.asarray(x, float)
    return np.where(x < 0, 0.0, p0 + (1 - p0) * (1 - np.exp(-np.maximum(x, 0) / mu)))


def Q_rain(u):
    u = np.asarray(u, float)
    return np.where(u <= p0, 0.0, -mu * np.log((1 - u) / (1 - p0)))


q90 = float(Q_rain(0.9))
chk("q90_formula", abs(q90 - 4 * math.log(4)) < 1e-12)
chk("q90_F", abs(float(F_rain(q90)) - 0.9) < 1e-12)
for u in np.linspace(0.001, 0.999, 999):               # Лемма 4.2: Q(u) ≤ x ⇔ u ≤ F(x)
    for x in (-1.0, 0.0, 0.5, 2.0, q90, 10.0):
        chk("galois", (Q_rain(u) <= x) == (u <= F_rain(x) + 1e-15))

n_days = 3650
B = R.random(n_days) < p0
sample = np.where(B, 0.0, R.exponential(mu, n_days))
xs = np.sort(sample)
grid = np.linspace(0, 30, 3001)
ecdf = np.searchsorted(xs, grid, side="right") / n_days
D_grid = float(np.max(np.abs(ecdf - F_rain(grid))))
# точная sup-норма |F_n − F|: обе функции кусочно-монотонны, поэтому sup достигается
# в точках скачков ЭФР — либо в самой точке, либо как предел слева. У F есть атом в 0,
# поэтому F(0−) = 0, а не F(0) (формула для непрерывной F здесь неверна).
u, c = np.unique(xs, return_counts=True)
Fn_at = np.cumsum(c) / n_days
Fn_left = Fn_at - c / n_days
F_at = F_rain(u)
F_left = np.where(u > 0, F_at, 0.0)
D = float(max(np.max(np.abs(Fn_at - F_at)), np.max(np.abs(Fn_left - F_left))))
eps = math.sqrt(math.log(2 / 0.05) / (2 * n_days))
# разложение: дискретная часть = скачок в нуле
big = 10**6
S = np.where(R.random(big) < p0, 0.0, R.exponential(mu, big))
out["rain"] = {
    "p0": p0, "mean_wet": mu, "F0": float(F_rain(0.0)), "F0_left": 0.0,
    "median": float(Q_rain(0.5)), "q75": float(Q_rain(0.75)), "q90": q90,
    "mean": p0 * 0 + (1 - p0) * mu,
    "P_gt_10": (1 - p0) * math.exp(-10 / mu),
    "P_le_2": float(F_rain(2.0)), "P_0_lt_R_le_2": float(F_rain(2.0) - F_rain(0.0)),
    "n_days": n_days, "share_dry_sample": float(B.mean()),
    "check_dry": mc_check(int((sample == 0).sum()), n_days, p0),
    "check_gt_10": mc_check(int((S > 10).sum()), big, (1 - p0) * math.exp(-10 / mu)),
    "check_le_2": mc_check(int((S <= 2).sum()), big, float(F_rain(2.0))),
    "check_eq_0": mc_check(int((S == 0).sum()), big, p0),
    "sample_mean_1e6": float(S.mean()), "sample_mean_se": float(S.std() / math.sqrt(big)),
    "sample_median_1e6": float(np.median(S)),
    "ecdf_D": D, "ecdf_D_grid": D_grid, "dkw_eps": eps, "inside_dkw": D <= eps,
    # «наивная» плотность: гистограмма с шагом h даёт в первом бине p0/h → ∞
    "hist_first_bin_height": {str(h): float(((S >= 0) & (S < h)).mean() / h) for h in (1.0, 0.1, 0.01)},
}
np.savez_compressed(f"{DATA}/rain_sample.npz", sample=sample)

# ---------- 2) Кантор ------------------------------------------------------------------


def cantor_exact(x: Fraction) -> Fraction:
    """Функция Кантора в рациональной точке x ∈ [0,1] — точно."""
    if x == 1:
        return Fraction(1)
    seen, bits = {}, []
    state = x
    while state not in seen:
        seen[state] = len(bits)
        t = state * 3
        d = t.numerator // t.denominator
        state = t - d
        if d == 1:                        # попали в выброшенный интервал: F постоянна
            val = sum(Fraction(b, 2 ** (j + 1)) for j, b in enumerate(bits))
            return val + Fraction(1, 2 ** (len(bits) + 1))
        bits.append(d // 2)
    i0 = seen[state]
    p = len(bits) - i0
    pre = sum(Fraction(b, 2 ** (j + 1)) for j, b in enumerate(bits[:i0]))
    per = sum(Fraction(b, 2 ** (j + 1)) for j, b in enumerate(bits[i0:]))
    return pre + Fraction(1, 2 ** i0) * per / (1 - Fraction(1, 2 ** p))


def cantor_float(x, digits=40):
    x = np.asarray(x, float).copy()
    val = np.zeros_like(x)
    done = x >= 1
    val[done] = 1.0
    for k in range(1, digits + 1):
        t = 3 * x
        d = np.floor(t)
        x = t - d
        hit1 = (d == 1) & ~done
        val[hit1] += 0.5 ** k
        done |= hit1
        two = (d == 2) & ~done
        val[two] += 0.5 ** k
    return val


known = {"1/4": Fraction(1, 3), "1/3": Fraction(1, 2), "2/3": Fraction(1, 2),
         "3/4": Fraction(2, 3), "1/10": Fraction(1, 5), "1/9": Fraction(1, 4), "1/2": Fraction(1, 2)}
cantor_vals = {}
for s, v in known.items():
    got = cantor_exact(Fraction(s))
    cantor_vals[s] = got
    chk("cantor_known", got == v)
float_err_max = 0.0
rats = sorted({Fraction(a, q) for q in range(1, 41) for a in range(0, q + 1)})
for x in rats:
    Fx = cantor_exact(x)
    chk("self_similar", cantor_exact(x / 3) == Fx / 2)
    chk("upper_branch", cantor_exact(Fraction(2, 3) + x / 3) == Fraction(1, 2) + Fx / 2)
    chk("symmetry", cantor_exact(1 - x) == 1 - Fx)
    # F_C гёльдерова с показателем log2/log3 ≈ 0.63: ошибка округления входа ~1e-16
    # даёт ошибку выхода до ~(1e-16)^0.63 ≈ 1e-10, поэтому допуск 1e-9
    err = abs(float(cantor_float(np.array([float(x)]))[0]) - float(Fx))
    float_err_max = max(float_err_max, err)
    chk("float_matches_exact", err < 1e-9)
for a, b in zip(rats, rats[1:]):
    chk("monotone", cantor_exact(a) <= cantor_exact(b))

nC, K = 10**6, 34
digs = R.integers(0, 2, size=(nC, K), dtype=np.int8)
w = 2.0 / 3.0 ** np.arange(1, K + 1)
XC = digs @ w
masses = {}
for k in range(1, 7):
    # номер отрезка k-го уровня = первые k бит
    idx = digs[:, :k] @ (2 ** np.arange(k - 1, -1, -1))
    cnt = np.bincount(idx, minlength=2 ** k)
    masses[str(k)] = {"n_intervals": 2 ** k, "mass_each": 2.0 ** -k,
                      "chi2_p": float(stats.chisquare(cnt).pvalue),
                      "max_rel_dev": float(np.max(np.abs(cnt / nC * 2 ** k - 1)))}
in_gap = int(((XC > 1 / 3 + 1e-12) & (XC < 2 / 3 - 1e-12)).sum())
for k in range(2, 5):                   # выброшенные интервалы второго — четвёртого уровня
    y = (XC * 3 ** (k - 1)) % 1
    in_gap += int(((y > 1 / 3 + 1e-9) & (y < 2 / 3 - 1e-9)).sum())
ks = stats.kstest(XC, cantor_float)
out["cantor"] = {
    "values": {s: v for s, v in cantor_vals.items()},
    "n_rationals": len(rats), "float_err_max": float_err_max,
    "n": nC, "digits": K,
    "n_unique": int(np.unique(XC).size),
    "points_in_removed_gaps": in_gap,
    "masses": masses,
    "ks_D": float(ks.statistic), "ks_p": float(ks.pvalue),
    "mean": float(XC.mean()), "mean_se": float(XC.std() / math.sqrt(nC)),
    "var": float(XC.var()), "var_true": 1 / 8,
    "check_le_third": mc_check(int((XC <= 1 / 3).sum()), nC, 0.5),
    "check_le_quarter": mc_check(int((XC <= 0.25).sum()), nC, 1 / 3),
    "check_le_tenth": mc_check(int((XC <= 0.1).sum()), nC, 0.2),
    "lebesgue_measure_level": {str(k): (2 / 3) ** k for k in (1, 5, 10, 20, 50)},
}
np.savez_compressed(f"{DATA}/cantor_sample.npz", x=XC[:200000])
out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(checked, viol)
print({k: v for k, v in out["cantor"].items() if k != "masses"})
print(out["rain"])
save("mixed", out)
