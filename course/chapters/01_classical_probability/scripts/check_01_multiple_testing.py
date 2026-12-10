"""check_01_multiple_testing.py — формула умножения, неравенство Буля и
множественные сравнения (ML/наука: «перебор признаков/моделей»).

m тестов, у каждого вероятность ложного срабатывания α = 0.05 под H0.
  * независимые тесты: P(хотя бы одно ложное) = 1 - (1-α)^m (формула умножения
    + переход к дополнению); оценка Буля mα; двусторонняя оценка Бонферрони
    mα - C(m,2)α^2 <= FWER <= mα;
  * зависимые тесты (эквикоррелированные нормальные статистики, ρ = 0.5):
    формула 1-(1-α)^m перестаёт быть верной, а оценка Буля — остаётся;
  * поправка Бонферрони α/m: FWER <= α в обоих случаях.
Монте-Карло: 10^5 повторов на каждое m.
"""
import numpy as np
from scipy import stats

from common import mc_check, rng, save

R = rng(6)
REPS = 10**5
alpha = 0.05
zcrit = stats.norm.ppf(1 - alpha / 2)
ms = [1, 2, 5, 10, 20, 50, 100]
rows = []
for m in ms:
    # независимые z-статистики под H0
    Z = R.standard_normal((REPS, m))
    # зависимые: Z_i = sqrt(ρ) W + sqrt(1-ρ) e_i, Corr(Z_i,Z_j)=ρ
    rho = 0.5
    W = R.standard_normal((REPS, 1))
    Zd = np.sqrt(rho) * W + np.sqrt(1 - rho) * R.standard_normal((REPS, m))
    k_ind = int(np.sum((np.abs(Z) > zcrit).any(axis=1)))
    k_dep = int(np.sum((np.abs(Zd) > zcrit).any(axis=1)))
    zb = stats.norm.ppf(1 - alpha / (2 * m))
    k_ind_b = int(np.sum((np.abs(Z) > zb).any(axis=1)))
    k_dep_b = int(np.sum((np.abs(Zd) > zb).any(axis=1)))
    exact_ind = 1 - (1 - alpha) ** m
    rows.append({
        "m": m,
        "exact_indep": exact_ind,
        "boole": m * alpha,
        "bonf_lower": m * alpha - m * (m - 1) / 2 * alpha**2,
        "mc_indep": mc_check(k_ind, REPS, exact_ind),
        "mc_dep_rho05": k_dep / REPS,
        "mc_indep_bonferroni": k_ind_b / REPS,
        "mc_dep_bonferroni": k_dep_b / REPS,
        "exact_indep_bonferroni": 1 - (1 - alpha / m) ** m,
    })
    print(m, rows[-1]["exact_indep"], rows[-1]["mc_indep"]["p_hat"], rows[-1]["mc_dep_rho05"],
          rows[-1]["mc_indep_bonferroni"], rows[-1]["mc_dep_bonferroni"])

save("multiple_testing", {
    "alpha": alpha, "reps": REPS, "rho": 0.5, "rows": rows,
    "boole_holds_indep": all(r["mc_indep"]["p_hat"] <= r["boole"] for r in rows),
    "boole_holds_dep": all(r["mc_dep_rho05"] <= r["boole"] for r in rows),
    "bonf_le_alpha_all": all(max(r["mc_indep_bonferroni"], r["mc_dep_bonferroni"]) <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / REPS) for r in rows),
    "all_covered_indep": all(r["mc_indep"]["covered"] for r in rows),
    "m_first_fwer_over_half": next(m for m in range(1, 1000) if 1 - (1 - alpha) ** m >= 0.5),
})
