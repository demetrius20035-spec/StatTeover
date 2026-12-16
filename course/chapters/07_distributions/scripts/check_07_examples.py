"""check_07_examples.py — разобранные примеры главы 7.

1) Контроль качества: P(X ≥ 5) для Bin(100, 0.02) точно, по Пуассону и по нормальному
   приближению (с поправкой на непрерывность и без); то же для Bin(1000, 0.02), P(X ≥ 25).
2) Данные Борткевича (гибель от удара копытом, 10 корпусов × 20 лет): λ̂, ожидаемые
   частоты, χ²-согласие, индекс дисперсии. Данные переписаны из литературы — data/bortkiewicz.csv.
3) Парадокс ожидания автобуса: E W = E G²/(2 E G), E(накрывающий интервал) = E G²/E G
   для пуассоновского потока и других распределений интервалов (моделирование, 10^6 мин).
4) Правило 3σ для поиска аномалий: доля ложных тревог при нормальных и ненормальных данных
   (точно по CDF и с параметрами, оценёнными по обучающей выборке).
"""
import math
import os

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(6)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


# ---------- 1) контроль качества ---------------------------------------------------------------------
qc = []
for n, p, k in [(100, 0.02, 5), (1000, 0.02, 25), (100, 0.02, 1)]:
    s = math.sqrt(n * p * (1 - p))
    row = {"n": n, "p": p, "k": k, "np": n * p,
           "exact": float(stats.binom.sf(k - 1, n, p)),
           "poisson": float(stats.poisson.sf(k - 1, n * p)),
           "normal_cc": float(stats.norm.sf((k - 0.5 - n * p) / s)),
           "normal_nocc": float(stats.norm.sf((k - n * p) / s))}
    qc.append(row)
    print(row)
x = R.binomial(100, 0.02, 10**6)
out["qc_mc"] = mc_check(int((x >= 5).sum()), len(x), qc[0]["exact"])
out["qc"] = qc

# ---------- 2) Борткевич ------------------------------------------------------------------------------
# Число погибших в корпусе за год: 0, 1, 2, 3, 4; число «корпус-лет» с таким исходом.
counts = np.array([109, 65, 22, 3, 1])
os.makedirs(DATA, exist_ok=True)
with open(os.path.join(DATA, "bortkiewicz.csv"), "w", encoding="utf-8") as f:
    f.write("# L. von Bortkiewicz, Das Gesetz der kleinen Zahlen (1898): гибель от удара копытом\n")
    f.write("# в 10 корпусах прусской кавалерии за 20 лет (200 корпус-лет). Переписано из литературы.\n")
    f.write("deaths,corps_years\n")
    for k, c in enumerate(counts):
        f.write(f"{k},{c}\n")
N = int(counts.sum())
k = np.arange(len(counts))
total = int((k * counts).sum())
lam = total / N
mean = lam
var = float(((k - mean) ** 2 * counts).sum() / (N - 1))
pmf = stats.poisson.pmf(k, lam)
expected = N * pmf
expected[-1] = N * stats.poisson.sf(len(counts) - 2, lam)        # «4 и больше»
# объединяем 3 и 4+ (ожидаемые < 5)
obs_p = np.concatenate([counts[:3], [counts[3:].sum()]])
exp_p = np.concatenate([expected[:3], [expected[3:].sum()]])
gof = stats.chisquare(obs_p, exp_p, ddof=1)                     # оценён один параметр
disp_stat = (N - 1) * var / mean
disp_p = float(2 * min(stats.chi2.cdf(disp_stat, N - 1), stats.chi2.sf(disp_stat, N - 1)))
chk("bortkiewicz_total", N == 200 and total == 122)
out["bortkiewicz"] = {"counts": counts.tolist(), "N": N, "total": total, "lam": lam, "var": var,
                      "dispersion_index": var / mean, "expected": expected.tolist(),
                      "chi2": float(gof.statistic), "chi2_p": float(gof.pvalue), "chi2_df": len(obs_p) - 2,
                      "disp_stat": disp_stat, "disp_p": disp_p}
print(out["bortkiewicz"])

# ---------- 3) парадокс ожидания ----------------------------------------------------------------------
m = 10.0
n_gaps = 10**6
gap_dists = {
    "пуассоновский поток (Exp)": (lambda s: R.exponential(m, s), 1.0),
    "по расписанию (const)": (lambda s: np.full(s, m), 0.0),
    "Gamma(4)": (lambda s: R.gamma(4, m / 4, s), 0.25),
    "Gamma(0.5)": (lambda s: R.gamma(0.5, m / 0.5, s), 2.0),
}
insp = []
for name, (gen, cv2) in gap_dists.items():
    gaps = gen(n_gaps)
    # среднее по времени: пассажир, пришедший в равномерно случайный момент, ждёт в среднем
    # Σ G_i²/2 / Σ G_i, а попадает в интервал средней длины Σ G_i² / Σ G_i (ЗБЧ, гл. 9)
    B = gaps.reshape(100, -1)
    w_b = (B**2).sum(axis=1) / (2 * B.sum(axis=1))
    row = {"name": name, "cv2": cv2, "mean_gap": float(gaps.mean()),
           "wait_mc": float((gaps**2).sum() / (2 * gaps.sum())),
           "wait_formula": m * (1 + cv2) / 2,
           "cover_time": float((gaps**2).sum() / gaps.sum()),
           "cover_formula": m * (1 + cv2)}
    if cv2 > 0:
        row["wait_mc_se"] = float(w_b.std(ddof=1) / math.sqrt(len(w_b)))
    else:
        chk("schedule_exact", row["wait_mc"] == 5.0 and row["cover_time"] == 10.0)
    insp.append(row)
    print(row)
# пассажиры на пуассоновском расписании: время ожидания ~ Exp(среднее 10)
gaps = R.exponential(m, 2 * 10**5)
times = np.cumsum(gaps)
arrivals = R.uniform(0, times[-1] - 200 * m, 10**5)
idx = np.searchsorted(times, arrivals)
wait = times[idx] - arrivals
cover = times[idx] - np.where(idx > 0, times[np.maximum(idx - 1, 0)], 0.0)
out["inspection_passengers"] = {"n": len(wait), "wait_mean": float(wait.mean()), "cover_mean": float(cover.mean()),
                                "wait_ks_p": float(stats.kstest(wait, stats.expon(scale=m).cdf).pvalue),
                                "cover_ks_gamma2_p": float(stats.kstest(cover, stats.gamma(2, scale=m).cdf).pvalue)}
np.savez_compressed(f"{DATA}/inspection.npz", wait=wait[:20000], cover=cover[:20000], gaps=gaps[:20000])
out["inspection"] = insp

# ---------- 4) правило 3σ ------------------------------------------------------------------------------
dists = {
    "N(0,1)": stats.norm(),
    "t(5)": stats.t(5),
    "Лаплас": stats.laplace(),
    "LogN(0,0.5)": stats.lognorm(0.5),
    "Exp(1)": stats.expon(),
    "U(0,1)": stats.uniform(),
}
anom = []
for name, d in dists.items():
    mu_, sd_ = float(d.mean()), float(d.std())
    rate = float(d.cdf(mu_ - 3 * sd_) + d.sf(mu_ + 3 * sd_))
    # оценка μ, σ по обучающей выборке n = 100; средняя доля ложных тревог на новых данных
    Rt = rng(60)
    rates = []
    for _ in range(2000):
        tr = d.rvs(size=100, random_state=Rt)
        mh, sh = tr.mean(), tr.std(ddof=1)
        rates.append(d.cdf(mh - 3 * sh) + d.sf(mh + 3 * sh))
    anom.append({"name": name, "rate_true": rate, "ratio_to_normal": rate / 0.0026997960632601866,
                 "rate_est100": float(np.mean(rates)), "upper_tail_share": float(d.sf(mu_ + 3 * sd_) / rate) if rate > 0 else None})
    print(anom[-1])
x = R.standard_t(5, 10**6) / math.sqrt(5 / 3)
out["anomaly_mc_t5"] = mc_check(int((np.abs(x) > 3).sum()), len(x), anom[1]["rate_true"])
out["anomaly"] = anom

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
save("examples", out)
