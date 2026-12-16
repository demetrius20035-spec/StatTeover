"""check_07_limits.py — предельные теоремы главы 7.

Th. 7.8   Ле Кам: d_TV(сумма Бернулли, Pois(Σp)) ≤ Σ p_i² — точный расчёт TV
          (Bin(n, λ/n) и неоднородные p_i через динамическое программирование);
          конструкция склейки (I, Y): P(I ≠ Y) = p(1 − e^{−p}) — Монте-Карло.
Лемма 7.1 Стирлинг: δ_n = (n+½)ln(1+1/n) − 1 ∈ (0, 1/(12n(n+1))); d_n → ln√(2π).
Th. 7.9   локальная теорема Муавра–Лапласа: max_{|x_k|≤3} |√(npq) P(S=k)/φ(x_k) − 1|.
Сл. 7.2   интегральная: расстояние Колмогорова Bin/Pois против нормального
          с поправкой на непрерывность и без неё.
Пример    доска Гальтона (12 рядов, 10^5 шариков); суммы равномерных (Ирвин–Холл,
          точно в Fraction); средние экспонент (Gamma) и Шапиро–Уилк на разных n.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import stats

from common import DATA, mc_check, rng, save

R = rng(3)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def tv_vs_poisson(pmf, lam):
    """d_TV между распределением на {0..len(pmf)-1} и Pois(λ) (хвост Пуассона учитывается)."""
    k = np.arange(len(pmf))
    pp = stats.poisson.pmf(k, lam)
    return 0.5 * (np.abs(pmf - pp).sum() + stats.poisson.sf(len(pmf) - 1, lam))


# ---------- Ле Кам ---------------------------------------------------------------------------------
lecam = []
for lam in (1.0, 3.0):
    for n in (10, 30, 100, 1000, 10000):
        pmf = stats.binom.pmf(np.arange(n + 1), n, lam / n)
        tv = float(tv_vs_poisson(pmf, lam))
        bound = lam**2 / n
        chk("lecam_bound", tv <= bound)
        lecam.append({"lam": lam, "n": n, "tv": tv, "bound": bound, "ratio": tv / bound})
out["lecam"] = lecam
# неоднородные вероятности
het = []
for trial in range(200):
    nn = int(R.integers(5, 200))
    p = R.uniform(0, R.uniform(0.01, 0.3), nn)
    pmf = np.array([1.0])
    for pi in p:
        pmf = np.convolve(pmf, [1 - pi, pi])
    tv = float(tv_vs_poisson(pmf, p.sum()))
    chk("lecam_hetero", tv <= (p**2).sum())
    het.append(tv / (p**2).sum())
out["lecam_hetero"] = {"trials": 200, "max_ratio": max(het), "min_ratio": min(het)}
# пример: 50 событий с вероятностями 0.01..0.05
p_ex = np.linspace(0.01, 0.05, 50)
pmf = np.array([1.0])
for pi in p_ex:
    pmf = np.convolve(pmf, [1 - pi, pi])
out["lecam_example"] = {"n": 50, "sum_p": float(p_ex.sum()), "sum_p2": float((p_ex**2).sum()),
                        "tv": float(tv_vs_poisson(pmf, p_ex.sum())),
                        "P0_exact": float(pmf[0]), "P0_pois": math.exp(-p_ex.sum())}

# склейка Бернулли–Пуассон по одному равномерному U
coup = {}
for p in (0.1, 0.3):
    U = R.uniform(size=10**6)
    I = (U >= 1 - p).astype(int)
    # Y: 0 при U < e^{-p}, далее k при попадании U в [F(k-1), F(k))
    Y = np.searchsorted(stats.poisson.cdf(np.arange(60), p), U, side="right")
    coup[str(p)] = {"neq": mc_check(int((I != Y).sum()), len(U), p * (1 - math.exp(-p))),
                    "Y_mean": float(Y.mean()), "Y_mean_mc_se": math.sqrt(p / len(U)),
                    "bound_p2": p**2}
    coup[str(p)]["Y_mean_mc"] = coup[str(p)].pop("Y_mean")
    coup[str(p)]["Y_mean_formula"] = p
    chk("coupling_algebra", p * (1 - math.exp(-p)) <= p**2)
out["coupling"] = coup

# ---------- Стирлинг ---------------------------------------------------------------------------------
# δ_n ≈ 1/(12 n²) — в double теряется точность, поэтому считаем в Decimal (50 знаков)
from decimal import Decimal, getcontext
getcontext().prec = 50
ratios = []
for n in list(range(1, 2001)) + [10**4, 10**5, 10**6, 10**8]:
    dn = Decimal(n)
    delta = (dn + Decimal("0.5")) * (Decimal(1) + 1 / dn).ln() - 1
    upper = 1 / (12 * dn * (dn + 1))
    chk("stirling_delta", Decimal(0) < delta < upper)
    ratios.append(float(delta / upper))
c = 0.5 * math.log(2 * math.pi)
stir = []
for n in (1, 2, 5, 10, 100, 1000):
    d_n = math.lgamma(n + 1) - (n + 0.5) * math.log(n) + n
    chk("stirling_dn", 0 < d_n - c < 1 / (12 * n))
    stir.append({"n": n, "d_n": d_n, "d_n_minus_c": d_n - c, "bound": 1 / (12 * n),
                 "ratio_exact": math.exp(math.lgamma(n + 1) - (0.5 * math.log(2 * math.pi * n) + n * math.log(n) - n))})
out["stirling"] = {"c": c, "rows": stir, "delta_ratio_min": min(ratios),
                   "delta_ratio_max": max(ratios)}

# ---------- локальная теорема Муавра–Лапласа ------------------------------------------------------
loc = []
for p in (0.5, 0.1):
    q = 1 - p
    for n in (10, 30, 100, 1000, 10**4, 10**5):
        s = math.sqrt(n * p * q)
        k = np.arange(n + 1)
        xk = (k - n * p) / s
        m = np.abs(xk) <= 3
        rel = np.abs(s * stats.binom.pmf(k[m], n, p) / stats.norm.pdf(xk[m]) - 1)
        loc.append({"p": p, "n": n, "max_rel_err": float(rel.max()), "n_points": int(m.sum())})
out["local_dml"] = loc
# наклон в лог-лог масштабе по n = 10^3..10^5
for p in (0.5, 0.1):
    r = [x for x in loc if x["p"] == p and x["n"] >= 1000]
    slope = (math.log(r[-1]["max_rel_err"]) - math.log(r[0]["max_rel_err"])) / (math.log(r[-1]["n"]) - math.log(r[0]["n"]))
    out[f"local_slope_{p}"] = slope

# ---------- интегральная: расстояние Колмогорова --------------------------------------------------
def kolm_binom(n, p, cc):
    k = np.arange(n + 1)
    F = stats.binom.cdf(k, n, p)
    s = math.sqrt(n * p * (1 - p))
    shift = 0.5 if cc else 0.0
    G = stats.norm.cdf((k + shift - n * p) / s)
    # sup по x: сравниваем в точках k (правый предел) и непосредственно перед k (левый предел)
    Gl = stats.norm.cdf((k - 1 + shift - n * p) / s) if cc else stats.norm.cdf((k - n * p) / s)
    Fl = np.concatenate([[0.0], F[:-1]])
    return float(max(np.abs(F - G).max(), np.abs(Fl - Gl).max()))


integ = []
for n, p in [(10, 0.5), (30, 0.5), (100, 0.5), (30, 0.1), (100, 0.1), (1000, 0.1),
             (100, 0.01), (1000, 0.01), (10000, 0.01)]:
    integ.append({"n": n, "p": p, "npq": n * p * (1 - p), "err_cc": kolm_binom(n, p, True),
                  "err_nocc": kolm_binom(n, p, False)})
out["integral_dml"] = integ
pois_norm = []
for lam in (1, 5, 20, 100):
    k = np.arange(int(lam + 20 * math.sqrt(lam) + 30))
    F = stats.poisson.cdf(k, lam)
    G = stats.norm.cdf((k + 0.5 - lam) / math.sqrt(lam))
    pois_norm.append({"lam": lam, "err_cc": float(np.abs(F - G).max())})
out["poisson_normal"] = pois_norm

# ---------- доска Гальтона ---------------------------------------------------------------------------
rows_g, balls = 12, 10**5
paths = R.integers(0, 2, (balls, rows_g), dtype=np.int8)
bins = paths.sum(axis=1).astype(int)
counts = np.bincount(bins, minlength=rows_g + 1)
expected = stats.binom.pmf(np.arange(rows_g + 1), rows_g, 0.5) * balls
# объединяем крайние ячейки (ожидаемые < 5)
obs_p = np.concatenate([[counts[:2].sum()], counts[2:-2], [counts[-2:].sum()]])
exp_p = np.concatenate([[expected[:2].sum()], expected[2:-2], [expected[-2:].sum()]])
gof = stats.chisquare(obs_p, exp_p)
s = math.sqrt(rows_g) / 2
norm_cc = (stats.norm.cdf((np.arange(rows_g + 1) + 0.5 - 6) / s) - stats.norm.cdf((np.arange(rows_g + 1) - 0.5 - 6) / s))
out["galton"] = {"rows": rows_g, "balls": balls, "counts": counts.tolist(), "expected": expected.tolist(),
                 "chi2_p": float(gof.pvalue), "P6_binom": float(stats.binom.pmf(6, 12, 0.5)),
                 "P6_normal": float(norm_cc[6]), "max_abs_diff_pmf": float(np.abs(norm_cc - expected / balls).max()),
                 "center": mc_check(int(counts[6]), balls, float(stats.binom.pmf(6, 12, 0.5)))}

# ---------- Ирвин–Холл: суммы k равномерных ----------------------------------------------------------
def ih_cdf(x: Fr, k: int) -> Fr:
    if x <= 0:
        return Fr(0)
    if x >= k:
        return Fr(1)
    tot = Fr(0)
    for j in range(0, math.floor(x) + 1):
        tot += (-1) ** j * math.comb(k, j) * (x - j) ** k
    return tot / math.factorial(k)


ih = []
for k in (1, 2, 3, 6, 12):
    grid = [Fr(i, 50) for i in range(0, 50 * k + 1)]
    mu_, sd_ = k / 2, math.sqrt(k / 12)
    dist = max(abs(float(ih_cdf(x, k)) - stats.norm.cdf((float(x) - mu_) / sd_)) for x in grid)
    row = {"k": k, "kolm": dist, "exkurt": -6 / (5 * k)}
    if k == 12:
        # хвосты генератора «сумма 12 равномерных минус 6»
        for t in (2, 3, 4, 5):
            row[f"tail_{t}"] = float(1 - ih_cdf(Fr(6 + t), 12))
            row[f"tail_norm_{t}"] = float(stats.norm.sf(t))
        row["tail_6"] = 0.0
        row["tail_norm_6"] = float(stats.norm.sf(6))
        chk("ih_symmetry", ih_cdf(Fr(6), 12) == Fr(1, 2))
    ih.append(row)
    print(row)
# сверка формулы Ирвина–Холла с выборкой
for k in (2, 3, 6):
    xs = R.uniform(size=(10**5, k)).sum(axis=1)
    pts = [Fr(i, 4) for i in range(1, 4 * k)]
    emp = [float((xs <= float(x)).mean()) for x in pts]
    chk("ih_vs_mc", max(abs(e - float(ih_cdf(x, k))) for e, x in zip(emp, pts)) < 0.006)
out["irwin_hall"] = ih

# ---------- ЦПТ-превью: средние экспонент ------------------------------------------------------------
clt = []
m_means, reps = 100, 2000
for n in (1, 2, 5, 10, 30, 100, 300):
    g = stats.gamma(n, scale=1 / n)                   # среднее n экспонент Exp(1)
    xs = np.linspace(max(1e-9, 1 - 8 / math.sqrt(n)), 1 + 8 / math.sqrt(n), 4001)
    kd = float(np.abs(g.cdf(xs) - stats.norm.cdf(xs, 1, 1 / math.sqrt(n))).max())
    means = R.gamma(n, 1 / n, size=(reps, m_means))
    pv = stats.shapiro(means, axis=1).pvalue
    rej = int((pv < 0.05).sum())
    clt.append({"n": n, "skew": 2 / math.sqrt(n), "exkurt": 6 / n, "kolm": kd,
                "sw_reject": rej / reps, "sw_reject_k": rej, "reps": reps, "m": m_means})
    print(clt[-1])
out["clt_exp"] = clt
np.savez_compressed(f"{DATA}/clt_exp_qq.npz",
                    **{f"n{n}": R.gamma(n, 1 / n, size=500) for n in (1, 5, 30)})

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print({k: v for k, v in checked.items()}, viol)
save("limits", out)
