"""check_10_theory.py — точные (fractions.Fraction) проверки теории главы 10.

  * Th. 10.2, 10.4, 10.5: формулы полного ожидания, полной дисперсии и полной ковариации на 300 случайных
    рациональных совместных распределениях (X, Y, Z) на малых решётках;
  * Th. 10.3: E[Y|X] — лучший прогноз: E(Y − g(X))² = E(Y − m(X))² + E(m(X) − g(X))² для случайных g;
    ортогональность E[(Y − m(X)) h(X)] = 0;
  * Th. 10.7: ρ² ≤ η² ≤ 1 (корреляционное отношение), MSE лучшего линейного прогноза = Var Y·(1 − ρ²);
  * |ρ| = 1 для линейной связи (точно); ρ = 0 при зависимости: X ∈ {−1, 0, 1}, Y = X²;
  * Утв. 10.6(c): X симметрична относительно c, g(c+u) = g(c−u) ⇒ Cov(X, g(X)) = 0 — точно для U(0,1) и
    f(x) = 4x(1−x) (полиномиальные моменты), квадратурой — для меры арксинуса.
"""
import math
from fractions import Fraction as Fr

import numpy as np
from scipy import integrate

from common import rng, save

R = rng(1)
out = {}
checked, viol = {}, {}


def chk(name, ok):
    checked[name] = checked.get(name, 0) + 1
    if not ok:
        viol[name] = viol.get(name, 0) + 1


def rand_pmf(shape):
    w = R.integers(1, 20, size=shape)
    w = w * (R.random(shape) < 0.8)                                  # часть клеток нулевые
    if w.sum() == 0:
        w.flat[0] = 1
    tot = int(w.sum())
    return {idx: Fr(int(v), tot) for idx, v in np.ndenumerate(w) if v > 0}


def E(p, f):
    return sum(w * f(*k) for k, w in p.items())


def marg(p, axes):
    m = {}
    for k, w in p.items():
        kk = tuple(k[a] for a in axes)
        m[kk] = m.get(kk, 0) + w
    return m


def cond_mean(p, given, f):
    """m(z) = E[f | coords given = z] как словарь."""
    num, den = {}, {}
    for k, w in p.items():
        z = tuple(k[a] for a in given)
        num[z] = num.get(z, 0) + w * f(*k)
        den[z] = den.get(z, 0) + w
    return {z: num[z] / den[z] for z in num}


n_dist = 300
max_ratio_rho_eta = Fr(0)
for it in range(n_dist):
    shape = (int(R.integers(2, 5)), int(R.integers(2, 5)), int(R.integers(2, 4)))
    vx = [Fr(int(v)) for v in R.integers(-5, 6, shape[0])]
    vy = [Fr(int(v)) for v in R.integers(-5, 6, shape[1])]
    vz = [Fr(int(v)) for v in range(shape[2])]
    p = rand_pmf(shape)
    X = lambda i, j, k: vx[i]
    Y = lambda i, j, k: vy[j]
    EY = E(p, Y)
    EX = E(p, X)
    # Th. 10.2: E[E[Y|X]] = E Y
    m = cond_mean(p, (0,), Y)
    chk("tower", E(p, lambda i, j, k: m[(i,)]) == EY)
    # Th. 10.4: полная дисперсия
    VarY = E(p, lambda i, j, k: (vy[j] - EY) ** 2)
    m2 = cond_mean(p, (0,), lambda i, j, k: vy[j] ** 2)
    EVar = E(p, lambda i, j, k: m2[(i,)] - m[(i,)] ** 2)
    VarE = E(p, lambda i, j, k: (m[(i,)] - EY) ** 2)
    chk("total_variance", VarY == EVar + VarE)
    # Th. 10.5: полная ковариация по Z
    CovXY = E(p, lambda i, j, k: (vx[i] - EX) * (vy[j] - EY))
    mxz = cond_mean(p, (2,), X)
    myz = cond_mean(p, (2,), Y)
    mxyz = cond_mean(p, (2,), lambda i, j, k: vx[i] * vy[j])
    ECov = E(p, lambda i, j, k: mxyz[(k,)] - mxz[(k,)] * myz[(k,)])
    CovE = E(p, lambda i, j, k: (mxz[(k,)] - EX) * (myz[(k,)] - EY))
    chk("total_covariance", CovXY == ECov + CovE)
    # Th. 10.3: разложение MSE для случайной g и ортогональность
    g = {i: Fr(int(R.integers(-10, 11)), int(R.integers(1, 4))) for i in range(shape[0])}
    h = {i: Fr(int(R.integers(-10, 11))) for i in range(shape[0])}
    lhs = E(p, lambda i, j, k: (vy[j] - g[i]) ** 2)
    rhs = E(p, lambda i, j, k: (vy[j] - m[(i,)]) ** 2) + E(p, lambda i, j, k: (m[(i,)] - g[i]) ** 2)
    chk("best_predictor", lhs == rhs)
    chk("orthogonality", E(p, lambda i, j, k: (vy[j] - m[(i,)]) * h[i]) == 0)
    # Th. 10.7: ρ² ≤ η², MSE линейного прогноза
    VarX = E(p, lambda i, j, k: (vx[i] - EX) ** 2)
    if VarX > 0 and VarY > 0:
        rho2 = CovXY**2 / (VarX * VarY)
        eta2 = VarE / VarY
        chk("rho2_le_eta2", rho2 <= eta2 <= 1)
        b = CovXY / VarX
        a = EY - b * EX
        mse_lin = E(p, lambda i, j, k: (vy[j] - a - b * vx[i]) ** 2)
        chk("linear_mse", mse_lin == VarY * (1 - rho2))
        chk("linear_ge_best", mse_lin >= EVar)
        if eta2 > 0:
            max_ratio_rho_eta = max(max_ratio_rho_eta, rho2 / eta2)
out["random_dists"] = {"n": n_dist, "max_rho2_over_eta2": float(max_ratio_rho_eta)}

# |ρ| = 1 для линейной связи
for _ in range(50):
    k = int(R.integers(2, 7))
    xs = [Fr(int(v)) for v in R.integers(-9, 10, k)]
    if len(set(xs)) < 2:
        continue
    ws = [Fr(int(v)) for v in R.integers(1, 9, k)]
    ws = [w / sum(ws) for w in ws]
    a, b = Fr(int(R.integers(-5, 6))), Fr(int(R.integers(1, 6))) * (1 if R.random() < 0.5 else -1)
    ex = sum(w * x for w, x in zip(ws, xs))
    vx_ = sum(w * (x - ex) ** 2 for w, x in zip(ws, xs))
    if vx_ == 0:
        continue
    cov = sum(w * (x - ex) * (a + b * x - (a + b * ex)) for w, x in zip(ws, xs))
    vy_ = b * b * vx_
    chk("rho_pm1_linear", cov**2 == vx_ * vy_ and (cov > 0) == (b > 0))

# Y = X², X равномерна на {−1, 0, 1}
xs = [Fr(-1), Fr(0), Fr(1)]
w = Fr(1, 3)
cov = sum(w * x * x * x for x in xs) - sum(w * x for x in xs) * sum(w * x * x for x in xs)
p_y0 = Fr(1, 3)
p_y0_given_x0 = Fr(1)
chk("uncorrelated_dependent", cov == 0 and p_y0 != p_y0_given_x0)
out["x_sq"] = {"cov": cov, "P_Y0": p_y0, "P_Y0_given_X0": p_y0_given_x0}


# симметрия: Cov(X, 4X(1−X)) для X ~ U(0,1) точно, через моменты E X^k = 1/(k+1)
def mom_u(k):
    return Fr(1, k + 1)


Ex, Ex2, Ex3 = mom_u(1), mom_u(2), mom_u(3)
Ef = 4 * (Ex - Ex2)
Exf = 4 * (Ex2 - Ex3)
cov_u = Exf - Ex * Ef
chk("symmetric_cov_zero_uniform", cov_u == 0)


# мера арксинуса: моменты E X^k = C(2k, k)/4^k (Утв. 5.11)
def mom_a(k):
    return Fr(math.comb(2 * k, k), 4**k)


cov_a = 4 * (mom_a(2) - mom_a(3)) - mom_a(1) * 4 * (mom_a(1) - mom_a(2))
chk("symmetric_cov_zero_arcsine", cov_a == 0)
dens = lambda x: 1 / (math.pi * math.sqrt(x * (1 - x)))
qx = integrate.quad(lambda x: x * 4 * x * (1 - x) * dens(x), 0, 1, limit=200)[0]
qm = integrate.quad(lambda x: x * dens(x), 0, 1, limit=200)[0]
qf = integrate.quad(lambda x: 4 * x * (1 - x) * dens(x), 0, 1, limit=200)[0]
chk("symmetric_cov_quad", abs(qx - qm * qf) < 1e-9)
# дисперсии для η²: Var f(X) при арксинусе (f(X) снова арксинус ⇒ 1/8)
var_f = 16 * (mom_a(2) - 2 * mom_a(3) + mom_a(4)) - (4 * (mom_a(1) - mom_a(2))) ** 2
chk("f_preserves_arcsine_var", var_f == Fr(1, 8))
out["symmetric"] = {"cov_uniform": cov_u, "cov_arcsine": cov_a, "cov_arcsine_quad": qx - qm * qf,
                    "var_f_arcsine": var_f, "Ef_arcsine": 4 * (mom_a(1) - mom_a(2))}

out["checked"] = checked
out["violations"] = viol
out["total_checked"] = sum(checked.values())
out["total_violations"] = sum(viol.values())
print(out["random_dists"], checked, viol)
save("theory", out)
