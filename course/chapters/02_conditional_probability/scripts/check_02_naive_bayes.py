"""check_02_naive_bayes.py — условная независимость в ML (наивный Байес).

Класс Y ∈ {0,1}, P(Y=1) = π = 0.3. Три «настоящих» бинарных признака,
условно независимых при данном Y: P(X_j=1|Y=1) = 0.7, P(X_j=1|Y=0) = 0.3.
  (a) модель видит 3 признака — наивный Байес = точный Байес;
  (b) каждый признак продублирован m = 3 раза (9 столбцов, 6 копий) —
      наивный Байес считает копии независимыми и возводит отношение
      правдоподобия в степень m: апостериорные вероятности завышены
      (переуверенность), хотя ранжирование (и ROC AUC) не меняется.
Проверяется: точные формулы, калибровка на 10^6 объектах (бины по
предсказанной вероятности), Brier score и log-loss, совпадение со
sklearn.naive_bayes.BernoulliNB (обучен на 10^6 объектах, alpha=1e-9).
"""
import os

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.naive_bayes import BernoulliNB

from common import DATA, mc_check, rng, save

R = rng(5)
pi, t1, t0, d, m = 0.3, 0.7, 0.3, 3, 3
N = 10**6


def sample(n):
    y = R.random(n) < pi
    p = np.where(y[:, None], t1, t0)
    X = (R.random((n, d)) < p).astype(np.int8)
    return X, y


def posterior(X, power=1):
    k = X.sum(axis=1)
    lr = (t1 / t0) ** k * ((1 - t1) / (1 - t0)) ** (X.shape[1] - k)
    lr = lr**power
    odds = pi / (1 - pi) * lr
    return odds / (1 + odds)


X, y = sample(N)
p_true = posterior(X)            # точный Байес (= наивный на 3 признаках)
p_naive = posterior(X, power=m)  # наивный Байес на 9 столбцах (копии)
Xdup = np.repeat(X, m, axis=1)

# калибровка: бины по предсказанной вероятности
bins = np.linspace(0, 1, 11)


def calib(p):
    idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    rows = []
    for b in range(10):
        msk = idx == b
        if msk.sum() > 0:
            rows.append({"bin": b, "n": int(msk.sum()), "mean_pred": float(p[msk].mean()),
                         "frac_pos": float(y[msk].mean())})
    return rows


# все различные значения апостериорной вероятности (по числу единиц k = 0..3)
levels = []
for k in range(d + 1):
    msk = X.sum(axis=1) == k
    levels.append({"k": k, "p_true": float(p_true[msk][0]), "p_naive": float(p_naive[msk][0]),
                   "frac_pos": float(y[msk].mean()), "n": int(msk.sum()),
                   "check": mc_check(int(y[msk].sum()), int(msk.sum()), float(p_true[msk][0]))})

# sklearn на дублированных признаках
nb = BernoulliNB(alpha=1e-9).fit(Xdup, y)
p_sk = nb.predict_proba(Xdup)[:, 1]
# наш наивный Байес с параметрами, оценёнными sklearn (для точного сравнения)
th1 = np.exp(nb.feature_log_prob_[1])
th0 = np.exp(nb.feature_log_prob_[0])
prior1 = np.exp(nb.class_log_prior_[1])
ll1 = (Xdup * np.log(th1) + (1 - Xdup) * np.log(1 - th1)).sum(axis=1) + np.log(prior1)
ll0 = (Xdup * np.log(th0) + (1 - Xdup) * np.log(1 - th0)).sum(axis=1) + np.log(1 - prior1)
p_manual = 1 / (1 + np.exp(ll0 - ll1))
nb3 = BernoulliNB(alpha=1e-9).fit(X, y)

out = {
    "params": {"pi": pi, "theta1": t1, "theta0": t0, "d": d, "m": m, "N": N},
    "levels": levels,
    "calibration_true": calib(p_true),
    "calibration_naive": calib(p_naive),
    "brier_true": float(brier_score_loss(y, p_true)),
    "brier_naive": float(brier_score_loss(y, p_naive)),
    "logloss_true": float(log_loss(y, p_true)),
    "logloss_naive": float(log_loss(y, p_naive)),
    "auc_true": float(roc_auc_score(y, p_true)),
    "auc_naive": float(roc_auc_score(y, p_naive)),
    "sklearn_vs_manual_max_abs": float(np.max(np.abs(p_sk - p_manual))),
    "sklearn_dup_vs_naive_formula_max_abs": float(np.max(np.abs(p_sk - p_naive))),
    "sklearn_3feat_vs_true_max_abs": float(np.max(np.abs(nb3.predict_proba(X)[:, 1] - p_true))),
}
np.savez_compressed(os.path.join(DATA, "naive_bayes_levels.npz"),
                    k=np.array([l_["k"] for l_ in levels]),
                    p_true=np.array([l_["p_true"] for l_ in levels]),
                    p_naive=np.array([l_["p_naive"] for l_ in levels]),
                    frac=np.array([l_["frac_pos"] for l_ in levels]),
                    n=np.array([l_["n"] for l_ in levels]))
for k, v in out.items():
    print(k, v)
save("naive_bayes", out)
