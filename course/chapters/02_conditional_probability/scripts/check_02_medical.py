"""check_02_medical.py — Байес и ложные срабатывания.

Модель теста: распространённость π, чувствительность se = P(T+|D),
специфичность sp = P(T-|D̄).
  * PPV = P(D|T+), NPV = P(D̄|T-) по формуле Байеса (Fraction) и по
    симуляции популяции 10^6 человек;
  * «натуральные частоты» на 10 000 человек;
  * кривые PPV(π) для нескольких sp (данные для рисунка) + MC-точки;
  * повторные положительные тесты:
      (i)  ошибки условно независимы при данном статусе — точная формула
           O_k = O_0 · LR^k;
      (ii) ошибки коррелированы через скрытый фактор Z у здоровых
           (P(Z=1)=0.1; FP-частота 0.41 при Z=1 и 0.01 при Z=0;
           маргинальная FP-частота та же: 0.05) — точная формула по полной
           вероятности + MC (2·10^6 человек, 4 теста у каждого);
      «наивное» обновление (как будто независимы) против истины;
  * ML: precision/recall/accuracy классификатора (TPR, FPR фиксированы)
    при разной доле положительного класса.
"""
import os
from fractions import Fraction as F

import numpy as np

from common import DATA, mc_check, rng, save

R = rng(2)
out = {}

pi, se, sp = F(1, 100), F(95, 100), F(95, 100)


def ppv(pi, se, sp):
    return se * pi / (se * pi + (1 - sp) * (1 - pi))


def npv(pi, se, sp):
    return sp * (1 - pi) / (sp * (1 - pi) + (1 - se) * pi)


# ---------- базовый пример ---------------------------------------------
N = 10_000
nat = {
    "N": N, "sick": int(N * pi), "healthy": int(N * (1 - pi)),
    "TP": int(N * pi * se), "FN": int(N * pi * (1 - se)),
    "FP": int(N * (1 - pi) * (1 - sp)), "TN": int(N * (1 - pi) * sp),
}
nat["positives"] = nat["TP"] + nat["FP"]
assert F(nat["TP"], nat["positives"]) == ppv(pi, se, sp)
lr_pos = se / (1 - sp)
lr_neg = (1 - se) / sp
out["base"] = {
    "pi": pi, "se": se, "sp": sp, "PPV": ppv(pi, se, sp), "NPV": npv(pi, se, sp),
    "P_Tpos": se * pi + (1 - sp) * (1 - pi), "LR_pos": lr_pos, "LR_neg": lr_neg,
    "natural": nat, "typical_wrong_answer": se,
}
# «вес улики» в битах (Ф2): log2 LR+, log2 априорных и апостериорных шансов
import math

prior_odds = pi / (1 - pi)
post_odds = lr_pos * prior_odds
assert post_odds == ppv(pi, se, sp) / (1 - ppv(pi, se, sp))
out["base"]["bits"] = {
    "log2_LR_pos": math.log2(lr_pos), "log2_prior_odds": math.log2(prior_odds),
    "log2_post_odds": math.log2(post_odds), "prior_odds": prior_odds, "post_odds": post_odds,
    "post_odds_inverse": float(1 / post_odds),   # шансы 1 : x
}
out["base"]["fp_to_tp_ratio"] = nat["FP"] / nat["TP"]

# MC: популяция 10^6
M = 10**6
D = R.random(M) < float(pi)
T = np.where(D, R.random(M) < float(se), R.random(M) < 1 - float(sp))
out["base"]["mc_ppv"] = mc_check(int((D & T).sum()), int(T.sum()), float(ppv(pi, se, sp)))
out["base"]["mc_npv"] = mc_check(int((~D & ~T).sum()), int((~T).sum()), float(npv(pi, se, sp)))

# ---------- кривые PPV(π) ---------------------------------------------
pis = np.logspace(-4, np.log10(0.5), 200)
sps = [0.9, 0.95, 0.99, 0.999]
curves = {str(s): (0.95 * pis / (0.95 * pis + (1 - s) * (1 - pis))).tolist() for s in sps}
mc_pts = []
for s in (0.95, 0.99):
    for p in (0.001, 0.01, 0.1):
        D = R.random(M) < p
        T = np.where(D, R.random(M) < 0.95, R.random(M) < 1 - s)
        exact = float(ppv(F(p).limit_denominator(10**6), F(95, 100), F(s).limit_denominator(10**4)))
        mc_pts.append({"sp": s, "pi": p, "exact": exact, "check": mc_check(int((D & T).sum()), int(T.sum()), exact)})
out["ppv_curve_mc"] = mc_pts
# Диагностика (добавлена ПОСЛЕ того, как 3 из 6 точек выше не накрыли теорию;
# исходные точки не перезаписываются): калибровка самой процедуры —
# 300 независимых повторов с M = 10^5 на каждую конфигурацию; при
# отсутствии смещения z ~ N(0,1), доля |z| > 1.96 ≈ 0.05.
Rc = rng(21)
calib = []
for s in (0.95, 0.99):
    for p in (0.001, 0.01, 0.1):
        ex = 0.95 * p / (0.95 * p + (1 - s) * (1 - p))
        zs = []
        for _ in range(300):
            Dc = Rc.random(10**5) < p
            Tc = np.where(Dc, Rc.random(10**5) < 0.95, Rc.random(10**5) < 1 - s)
            n_, k_ = int(Tc.sum()), int((Dc & Tc).sum())
            zs.append((k_ / n_ - ex) / np.sqrt(ex * (1 - ex) / n_))
        zs = np.array(zs)
        calib.append({"sp": s, "pi": p, "z_mean": float(zs.mean()), "z_sd": float(zs.std(ddof=1)),
                      "share_abs_z_gt_1_96": float(np.mean(np.abs(zs) > 1.96))})
out["ppv_mc_calibration"] = {"reps": 300, "M": 10**5, "rows": calib,
                             "pooled_share_abs_z_gt_1_96": float(np.mean([c["share_abs_z_gt_1_96"] for c in calib])),
                             "max_abs_z_mean": float(max(abs(c["z_mean"]) for c in calib))}
out["ppv_pi_for_half"] = {str(s): float((1 - s) / (0.95 + (1 - s))) for s in sps}  # PPV=1/2 <=> se π = (1-sp)(1-π)
np.savez_compressed(os.path.join(DATA, "ppv_curves.npz"), pis=pis, **{f"sp_{s}": np.array(curves[str(s)]) for s in sps})

# ---------- повторные тесты ---------------------------------------------
pz, f1, f0 = F(1, 10), F(41, 100), F(1, 100)
assert pz * f1 + (1 - pz) * f0 == 1 - sp  # маргинальная FP-частота та же
seq = []
prior_odds = pi / (1 - pi)
for k in range(0, 5):
    p_pos_sick = se**k
    p_pos_healthy_ind = (1 - sp) ** k
    p_pos_healthy_cor = pz * f1**k + (1 - pz) * f0**k
    post_ind = pi * p_pos_sick / (pi * p_pos_sick + (1 - pi) * p_pos_healthy_ind)
    post_cor = pi * p_pos_sick / (pi * p_pos_sick + (1 - pi) * p_pos_healthy_cor)
    seq.append({"k": k, "post_independent": post_ind, "post_correlated": post_cor,
                "naive_odds_formula": float(prior_odds * lr_pos**k / (1 + prior_odds * lr_pos**k))})
# MC для коррелированной модели
M2 = 2 * 10**6
Dm = R.random(M2) < float(pi)
Z = R.random(M2) < float(pz)
fp = np.where(Z, float(f1), float(f0))
tests = np.where(Dm[:, None], R.random((M2, 4)) < float(se), R.random((M2, 4)) < fp[:, None])
for k in range(1, 5):
    allpos = tests[:, :k].all(axis=1)
    seq[k]["mc_correlated"] = mc_check(int((Dm & allpos).sum()), int(allpos.sum()), float(seq[k]["post_correlated"]))
# и для независимой модели
tests_i = np.where(Dm[:, None], R.random((M2, 4)) < float(se), R.random((M2, 4)) < 1 - float(sp))
for k in range(1, 5):
    allpos = tests_i[:, :k].all(axis=1)
    seq[k]["mc_independent"] = mc_check(int((Dm & allpos).sum()), int(allpos.sum()), float(seq[k]["post_independent"]))
# корреляция ошибок двух тестов у здоровых
h = ~Dm
e1, e2 = tests[h, 0].astype(float), tests[h, 1].astype(float)
out["sequential"] = {"pz": pz, "f1": f1, "f0": f0, "rows": seq,
                     "fp_corr_healthy": float(np.corrcoef(e1, e2)[0, 1]),
                     "fp_corr_theory": float((pz * f1**2 + (1 - pz) * f0**2 - (1 - sp) ** 2) / ((1 - sp) * sp))}

# ---------- ML: precision при редком классе -------------------------------
tpr, fpr = 0.90, 0.05
ml = []
for p in (0.5, 0.1, 0.01, 0.001):
    prec = tpr * p / (tpr * p + fpr * (1 - p))
    acc = tpr * p + (1 - fpr) * (1 - p)
    f1s = 2 * prec * tpr / (prec + tpr)
    ml.append({"prevalence": p, "precision": prec, "recall": tpr, "accuracy": acc, "f1": f1s,
               "accuracy_always_negative": 1 - p, "false_alarm_share": 1 - prec})
# сверка с sklearn на синтетике (p = 0.01, 10^6 объектов)
from sklearn.metrics import accuracy_score, precision_score

y = R.random(M) < 0.01
yhat = np.where(y, R.random(M) < tpr, R.random(M) < fpr)
out["ml"] = {"tpr": tpr, "fpr": fpr, "rows": ml,
             "sklearn_precision_p001": float(precision_score(y, yhat)),
             "sklearn_accuracy_p001": float(accuracy_score(y, yhat)),
             "manual_precision_p001": float((y & yhat).sum() / yhat.sum())}

print(out["base"])
for r in seq:
    print({k: (float(v) if isinstance(v, F) else v) for k, v in r.items() if not isinstance(v, dict)})
print(out["sequential"]["fp_corr_healthy"], out["sequential"]["fp_corr_theory"])
print(out["ml"])
save("medical", out)
