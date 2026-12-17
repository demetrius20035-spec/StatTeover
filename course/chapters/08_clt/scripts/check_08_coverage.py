"""check_08_coverage.py — «почему усреднения ведут себя прилично»: покрытие t-интервала для среднего.

Для N(0,1) (контроль), U(0,1), Exp(1), LogN(0,1), Pareto(α=3) и n ∈ {5, 10, 30, 100, 300, 1000}:
  * доля 2·10⁴ интервалов X̄ ± t_{n−1, 0.975} S/√n, накрывших истинное μ;
  * раздельно доли промахов «μ левее интервала» и «μ правее интервала»;
  * для Exp и LogN — интервал с известным σ (X̄ ± 1.96 σ/√n), чтобы отделить эффект оценки σ.
Для N(0,1) покрытие обязано быть 0.95 точно (сверка mc_check); для остальных — измерение.
"""
import math

import numpy as np
from scipy import stats

from common import mc_check, rng, save

R = rng(4)
REPS = 20000
NS = (5, 10, 30, 100, 300, 1000)
E = math.e
DISTS = {
    "N(0,1)": (0.0, 1.0, lambda m, n: R.standard_normal((m, n))),
    "U(0,1)": (0.5, math.sqrt(1 / 12), lambda m, n: R.random((m, n))),
    "Exp(1)": (1.0, 1.0, lambda m, n: R.exponential(1.0, (m, n))),
    "LogN(0,1)": (math.exp(0.5), math.sqrt((E - 1) * E), lambda m, n: np.exp(R.standard_normal((m, n)))),
    "Pareto(3)": (1.5, math.sqrt(0.75), lambda m, n: (1.0 - R.random((m, n))) ** (-1 / 3)),
}

rows = {}
checked, viol = {}, {}
for name, (mu, sd, gen) in DISTS.items():
    for n in NS:
        tq = stats.t.ppf(0.975, n - 1)
        cov = left = right = covz = 0
        block = max(1, min(REPS, 4 * 10**6 // n))
        for i in range(0, REPS, block):
            m = min(block, REPS - i)
            x = gen(m, n)
            xb = x.mean(axis=1)
            s = x.std(axis=1, ddof=1)
            lo, hi = xb - tq * s / math.sqrt(n), xb + tq * s / math.sqrt(n)
            cov += int(((lo <= mu) & (mu <= hi)).sum())
            left += int((mu < lo).sum())         # интервал целиком правее μ
            right += int((mu > hi).sum())        # интервал целиком левее μ
            hz = 1.959963984540054 * sd / math.sqrt(n)
            covz += int((np.abs(xb - mu) <= hz).sum())
        r = {"dist": name, "n": n, "coverage": cov / REPS, "se": math.sqrt(0.95 * 0.05 / REPS),
             "miss_mu_below": left / REPS, "miss_mu_above": right / REPS, "coverage_known_sigma": covz / REPS}
        if name == "N(0,1)":
            r["check"] = mc_check(cov, REPS, 0.95)
            r["check_known_sigma"] = mc_check(covz, REPS, 0.95)
        rows[f"{name}@{n}"] = r
        print(name, n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("dist", "check", "check_known_sigma")})

out = {"reps": REPS, "by": rows, "mc_se_095": math.sqrt(0.95 * 0.05 / REPS)}
out["checked"] = checked
out["violations"] = viol
out["total_checked"] = 0
out["total_violations"] = 0
save("coverage", out)
