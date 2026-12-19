"""check_09_examples.py — примеры 9.1 и 9.2.

Пример 9.1 (канонический): частота шестёрок. Точный объём n, при котором P(|ν_n − 1/6| ≥ 0.01) ≤ 0.05,
  против Чебышёва, Хёффдинга, Бернштейна и ЦПТ; одна траектория частоты для рисунка.
Пример 9.2 (реальная жизнь):
  * «закон средних» игрока: частота → 1/2, но E|S_n − n/2| растёт как √(n/(2π)) (точно);
    P(ничьей при 2m бросках) = C(2m, m)/4^m (точно, против асимптотики 1/√(πm));
    закон арксинуса для доли времени лидерства — дискретный закон Чжуна–Феллера против MC;
    частота орла сразу после серии из трёх орлов (MC, 10⁶ бросков);
  * казино: P(убыток после n ставок на красное) точно, граница Чернова, ЦПТ и приближение Бахадура–Рао;
    сколько ставок нужно, чтобы P(убыток) ≤ 10⁻⁶.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import special, stats

from common import DATA, mc_check, rng, save

R = rng(6)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def kl(q, p):
    return float(special.rel_entr(q, p) + special.rel_entr(1 - q, 1 - p))


# ---------- 9.1: кость ---------------------------------------------------------------------------------
P, EPS, DELTA = Fr(1, 6), Fr(1, 100), 0.05
pf, ef = float(P), float(EPS)
s2 = pf * (1 - pf)
n_h = math.ceil(math.log(2 / DELTA) / (2 * ef**2))
m = np.arange(1, n_h + 1, dtype=np.int64)
up, lo = P + EPS, P - EPS
ku = -((-m * up.numerator) // up.denominator)
kl_ = (m * lo.numerator) // lo.denominator
pm = stats.binom.sf(ku - 1, m, pf) + stats.binom.cdf(kl_, m, pf)
bad = np.nonzero(pm > DELTA)[0]
n_ex = int(m[bad[-1]] + 1)
n_cheb = math.ceil(s2 / (ef**2 * DELTA))
n_clt = math.ceil((stats.norm.isf(DELTA / 2) * math.sqrt(s2) / ef) ** 2)
Mb = max(pf, 1 - pf)
n_bern = math.ceil(2 * (s2 + Mb * ef / 3) * math.log(2 / DELTA) / ef**2)
chk("die_hoeffding_ok", pm[-1] <= DELTA)
chk("die_order", n_clt <= n_ex <= n_bern <= n_h <= n_cheb)
rolls = R.integers(1, 7, 100_000)
freq = np.cumsum(rolls == 6) / np.arange(1, rolls.size + 1)
out["die"] = {"p": pf, "eps": ef, "delta": DELTA, "n_exact": n_ex, "n_chebyshev": n_cheb, "n_hoeffding": n_h,
              "n_bernstein": n_bern, "n_clt": n_clt, "P_at_exact": float(pm[n_ex - 1]),
              "freq_at": {str(k): float(freq[k - 1]) for k in (60, 600, 6000, 60000)},
              "freq_final": mc_check(int((rolls == 6).sum()), rolls.size, pf)}
np.save(f"{DATA}/die_freq.npy", freq.astype(np.float32))

# ---------- 9.2: монета, «закон средних» ---------------------------------------------------------------
gam = []
for n in (10, 100, 1000, 10_000, 100_000, 10**6):
    k = np.arange(n + 1)
    logpmf = stats.binom.logpmf(k, n, 0.5)
    ead = float(np.sum(np.abs(k - n / 2) * np.exp(logpmf)))
    asym = math.sqrt(n / (2 * math.pi))
    gam.append({"n": n, "E_abs_dev": ead, "asym": asym, "ratio": ead / asym, "E_abs_freq_dev": ead / n})
chk("abs_dev_grows", all(gam[i + 1]["E_abs_dev"] > gam[i]["E_abs_dev"] for i in range(len(gam) - 1)))
chk("abs_dev_asym", abs(gam[-1]["ratio"] - 1) < 1e-3)
ties = []
for m2 in (5, 50, 500, 5000):
    exact = Fr(math.comb(2 * m2, m2), 4**m2)
    ties.append({"m": m2, "P_tie": float(exact), "asym": 1 / math.sqrt(math.pi * m2)})
out["gambler"] = {"abs_dev": gam, "ties": ties}

# закон арксинуса: 2m шагов, доля шагов, на которых блуждание выше нуля (по отрезкам)
MM, STEPS = 10_000, 1000                                           # 2m = 1000
u = [Fr(math.comb(2 * j, j), 4**j) for j in range(STEPS // 2 + 1)]
p_time = [u[j] * u[STEPS // 2 - j] for j in range(STEPS // 2 + 1)]   # P(2j шагов из 2m выше нуля)
chk("chung_feller_sum", sum(p_time) == 1)
above = np.empty(MM, dtype=np.int64)
for i in range(0, MM, 2000):
    st = 2 * R.integers(0, 2, (2000, STEPS), dtype=np.int8) - 1
    w = np.cumsum(st, axis=1, dtype=np.int32)
    wprev = np.concatenate([np.zeros((2000, 1), np.int32), w[:, :-1]], axis=1)
    above[i:i + 2000] = ((w + wprev) > 0).sum(axis=1)
arc = {}
for name, (a, b) in {"le10": (0.0, 0.1), "mid": (0.4, 0.6), "ge90": (0.9, 1.0)}.items():
    js = [j for j in range(STEPS // 2 + 1) if a <= 2 * j / STEPS <= b]
    pt = float(sum(p_time[j] for j in js))
    frac = above / STEPS
    k = int(((frac >= a - 1e-12) & (frac <= b + 1e-12)).sum())
    arc[name] = {"interval": [a, b], "exact": pt, "arcsine": float(2 / math.pi * (math.asin(math.sqrt(b)) - math.asin(math.sqrt(a)))),
                 "mc": mc_check(k, MM, pt)}
out["arcsine"] = {"steps": STEPS, "M": MM, "probs": arc}
np.save(f"{DATA}/arcsine_above.npy", above)

# частота орла после HHH (по всем позициям сразу)
flips = R.integers(0, 2, 10**6, dtype=np.int8)
streak = (flips[:-3] == 1) & (flips[1:-2] == 1) & (flips[2:-1] == 1)
nxt = flips[3:][streak]
out["after_hhh"] = mc_check(int(nxt.sum()), int(nxt.size), 0.5)

# ---------- 9.2: казино ---------------------------------------------------------------------------------
PW = 18 / 37
I_half = kl(0.5, PW)
cas = []
for n in (100, 1000, 10_000, 100_000, 10**6):
    kth = n // 2 + 1                                                # игрок в плюсе ⇔ W ≥ n/2 + 1 (n чётное)
    lp_exact = float(stats.binom.logsf(kth - 1, n, PW))
    a = kth / n
    I_a = kl(a, PW)
    t = math.log(a * (1 - PW) / ((1 - a) * PW))
    lp_br = -n * I_a - math.log((1 - math.exp(-t)) * math.sqrt(2 * math.pi * n * a * (1 - a)))
    lp_chern = -n * I_a
    mu_w, sd_w = n * PW, math.sqrt(n * PW * (1 - PW))
    lp_clt = float(special.log_ndtr(-(kth - 0.5 - mu_w) / sd_w))
    chk("chernoff_ge_exact", lp_chern >= lp_exact - 1e-9)
    cas.append({"n": n, "log10_exact": lp_exact / math.log(10), "log10_chernoff": lp_chern / math.log(10),
                "log10_clt": lp_clt / math.log(10), "log10_br": lp_br / math.log(10),
                "br_ratio": math.exp(lp_exact - lp_br), "chern_ratio": math.exp(lp_chern - lp_exact),
                "clt_ratio": math.exp(lp_clt - lp_exact), "rate": -lp_exact / n})
chk("br_close", abs(cas[-1]["br_ratio"] - 1) < 0.01)
# сколько ставок, чтобы P(убыток казино) ≤ 1e-6 (по чётным n)
target = 1e-6
ns = np.arange(2, 60_002, 2)
lps = stats.binom.logsf(ns // 2, ns, PW)
okn = np.nonzero(lps > math.log(target))[0]
n_need = int(ns[okn[-1]] + 2)
n_ch = math.ceil(math.log(1 / target) / I_half)
n_hoef = math.ceil(math.log(1 / target) * 2 / (1 / 37) ** 2)        # выигрыш ±1: b − a = 2, отклонение среднего 1/37
n_clt_c = None
for n in ns:
    if special.ndtr(-(n // 2 + 0.5 - n * PW) / math.sqrt(n * PW * (1 - PW))) <= target:
        n_clt_c = int(n)
        break
chk("casino_need_le_chernoff", n_need <= n_ch)
out["casino"] = {"p_win": PW, "I_half": I_half, "rows": cas, "target": target, "n_exact": n_need,
                 "n_chernoff": n_ch, "n_hoeffding": n_hoef, "n_clt": n_clt_c}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(out["die"])
print(gam, ties)
print({k: (v["exact"], v["arcsine"], v["mc"]["p_hat"], v["mc"]["covered"]) for k, v in arc.items()})
print(out["after_hhh"])
print(out["casino"])
print(viol)
save("examples", out)
