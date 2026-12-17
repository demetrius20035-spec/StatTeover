"""check_08_examples.py — разобранные примеры главы 08.

  * пример 8.1 (канонический): сумма n игральных костей — точное распределение (целочисленная свёртка)
    против нормального приближения с поправкой на непрерывность и без неё;
  * пример 8.2 (жизнь): европейская рулетка — P(игрок в плюсе после n ставок) и прибыль казино;
    точный бином против ЦПТ;
  * пример 8.2 (жизнь, ML): интервал Вальда p̂ ± 1.96√(p̂(1−p̂)/n) для опросов и для accuracy модели —
    точное покрытие (суммирование по биному);
  * пример 8.3 (ряды): среднее AR(1) с центрированными экспоненциальными шумами — наивный t-интервал,
    интервал с долгосрочной дисперсией (оракул) и метод групповых средних (batch means);
    точная формула n Var(X̄) против Монте-Карло.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import signal, special, stats

from common import mc_check, rng, save

R = rng(7)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- пример 8.1: кости ---------------------------------------------------------------------------
def dice_counts(n):
    c = [1]
    for _ in range(n):
        new = [0] * (len(c) + 6)
        for s, w in enumerate(c):
            for k in range(1, 7):
                new[s + k] += w
        c = new
    return c        # c[s] = число исходов с суммой s


dice = {}
for n, thr in ((10, 45), (100, 380)):
    c = dice_counts(n)
    tot = 6**n
    chk("dice_total", sum(c) == tot)
    p_exact = Fr(sum(c[thr:]), tot)
    mu, var = 3.5 * n, n * 35 / 12
    sd = math.sqrt(var)
    p_cc = float(special.ndtr(-(thr - 0.5 - mu) / sd))
    p_nocc = float(special.ndtr(-(thr - mu) / sd))
    # расстояние Колмогорова (атомы) с поправкой и без
    s = np.arange(n, 6 * n + 1)
    pm = np.array([c[k] / tot for k in s])
    F = np.cumsum(pm)
    Fm = F - pm
    G = special.ndtr((s - mu) / sd)
    D = float(max(np.abs(F - G).max(), np.abs(Fm - G).max()))
    Dcc = float(np.abs(F - special.ndtr((s + 0.5 - mu) / sd)).max())
    dice[str(n)] = {"n": n, "thr": thr, "mu": mu, "sd": sd, "P_exact": p_exact, "P_cc": p_cc, "P_nocc": p_nocc,
                    "kolm": D, "kolm_cc_atoms": Dcc}
out["dice"] = dice
print(dice)

# ---------- пример 8.2: рулетка --------------------------------------------------------------------------
P_WIN = 18 / 37
EV = 2 * P_WIN - 1            # = −1/37
VAR1 = 1 - EV**2
roul = []
for n in (10, 100, 1000, 10**4, 10**5):
    # игрок в плюсе: 2W − n > 0 ⇔ W > n/2, W ~ Bin(n, 18/37)
    k0 = n // 2 + 1
    p_exact = float(stats.binom.sf(k0 - 1, n, P_WIN))
    mu, sd = n * P_WIN, math.sqrt(n * P_WIN * (1 - P_WIN))
    p_clt = float(special.ndtr(-(k0 - 0.5 - mu) / sd))
    roul.append({"n": n, "P_ahead_exact": p_exact, "P_ahead_clt": p_clt, "mean_gain": n * EV,
                 "sd_gain": math.sqrt(n * VAR1)})
out["roulette"] = roul
# казино: 10⁶ ставок по 1 в день — прибыль = −(выигрыш игроков); 95% интервал и P(убыток)
n = 10**6
mu_w, sd_w = n * P_WIN, math.sqrt(n * P_WIN * (1 - P_WIN))
q_lo, q_hi = stats.binom.ppf([0.025, 0.975], n, P_WIN)
casino = {"n": n, "mean_profit": -n * EV, "sd_profit": math.sqrt(n * VAR1),
          "profit_lo_exact": float(n - 2 * q_hi), "profit_hi_exact": float(n - 2 * q_lo),
          "profit_lo_clt": -n * EV - 1.959963984540054 * math.sqrt(n * VAR1),
          "profit_hi_clt": -n * EV + 1.959963984540054 * math.sqrt(n * VAR1),
          "P_loss_exact": float(stats.binom.sf(n // 2, n, P_WIN)),
          "P_loss_clt": float(special.ndtr(-(n // 2 + 0.5 - mu_w) / sd_w))}
out["casino"] = casino
# Монте-Карло: 10⁵ игроков по 1000 ставок
W = R.binomial(1000, P_WIN, 10**5)
out["roulette_mc"] = mc_check(int((2 * W - 1000 > 0).sum()), 10**5, roul[2]["P_ahead_exact"])
print(roul, casino)

# ---------- интервал Вальда: точное покрытие ------------------------------------------------------------
def wald_coverage(p, n, z=1.959963984540054):
    k = np.arange(n + 1)
    ph = k / n
    half = z * np.sqrt(ph * (1 - ph) / n)
    inside = (ph - half <= p) & (p <= ph + half)
    return float(stats.binom.pmf(k, n, p)[inside].sum())


wald = []
for label, p, n in (("опрос, p = 0.5", 0.5, 1000), ("опрос, p = 0.2", 0.2, 1000), ("опрос, p = 0.05", 0.05, 1000),
                    ("опрос, p = 0.01", 0.01, 1000), ("опрос, p = 0.5, n = 100", 0.5, 100),
                    ("accuracy 0.9", 0.9, 100), ("accuracy 0.97", 0.97, 100), ("accuracy 0.99", 0.99, 100),
                    ("accuracy 0.99", 0.99, 500), ("accuracy 0.99", 0.99, 2000)):
    wald.append({"label": label, "p": p, "n": n, "coverage": wald_coverage(p, n),
                 "margin_at_p": 1.959963984540054 * math.sqrt(p * (1 - p) / n), "np_min": n * min(p, 1 - p),
                 "P_phat_1": float(stats.binom.pmf(n, n, p)) if p > 0.5 else None})
out["wald"] = wald
out["margin_1000"] = 1.959963984540054 * math.sqrt(0.25 / 1000)
# сверка Монте-Карло для одной ячейки (accuracy 0.99, n = 100)
kk = R.binomial(100, 0.99, 10**5)
ph = kk / 100
half = 1.959963984540054 * np.sqrt(ph * (1 - ph) / 100)
out["wald_mc"] = mc_check(int(((ph - half <= 0.99) & (0.99 <= ph + half)).sum()), 10**5, wald[7]["coverage"])
print(wald)

# ---------- пример 8.3: AR(1) ------------------------------------------------------------------------------
REPS = 10**4
BURN = 600
ar = []
for phi in (0.0, 0.5, 0.9):
    for n in (200, 1000):
        eps = R.exponential(1.0, (REPS, n + BURN)) - 1.0           # σ² = 1, асимметричные шумы
        x = signal.lfilter([1.0], [1.0, -phi], eps, axis=1)[:, BURN:]
        xb = x.mean(axis=1)
        gamma0 = 1 / (1 - phi**2)
        lrv = 1 / (1 - phi) ** 2                                     # σ²_LR = γ0 (1+φ)/(1−φ)
        nvar_formula = gamma0 * ((1 + phi) / (1 - phi) - 2 * phi * (1 - phi**n) / (n * (1 - phi) ** 2))
        nv = n * xb**2                                              # μ = 0
        blocks = nv.reshape(100, -1).mean(axis=1)
        s = x.std(axis=1, ddof=1)
        tq = stats.t.ppf(0.975, n - 1)
        cov_naive = int((np.abs(xb) <= tq * s / math.sqrt(n)).sum())
        cov_oracle = int((np.abs(xb) <= 1.959963984540054 * math.sqrt(lrv / n)).sum())
        b = 20
        bm = x.reshape(REPS, b, n // b).mean(axis=2)
        se_b = bm.std(axis=1, ddof=1) / math.sqrt(b)
        cov_batch = int((np.abs(xb) <= stats.t.ppf(0.975, b - 1) * se_b).sum())
        row = {"phi": phi, "n": n, "nvar_mc": float(nv.mean()), "nvar_mc_se": float(blocks.std(ddof=1) / 10),
               "nvar_formula": nvar_formula, "lrv": lrv, "gamma0": gamma0, "inflation": lrv / gamma0,
               "n_eff": n * (1 - phi) / (1 + phi),
               "cov_naive": cov_naive / REPS, "cov_oracle": mc_check(cov_oracle, REPS, 0.95) if phi == 0 else cov_oracle / REPS,
               "cov_batch": cov_batch / REPS}
        if phi != 0:
            row["cov_oracle"] = cov_oracle / REPS
        ar.append(row)
        print(row)
out["ar1"] = ar

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
save("examples", out)
