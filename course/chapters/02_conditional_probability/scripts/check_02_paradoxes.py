"""check_02_paradoxes.py — условная вероятность зависит от того, КАК получена
информация. Для каждого сюжета: точный перебор/формула (Fraction) + MC.

  * Монти Холл: ведущий знает (открывает козу; при выборе — дверь 3 с вер. q),
    ведущий не знает (открыл случайно, оказалась коза); кривая 1/(1+q);
  * двое детей: «хотя бы один мальчик» (1/3), «старший мальчик» (1/2),
    «хотя бы один мальчик, родившийся во вторник» (13/27),
    «случайно встреченный ребёнок — мальчик» (1/2);
  * шкатулки Бертрана (2/3);
  * ошибка прокурора: (i) подозреваемый найден независимо от ДНК,
    (ii) найден поиском по базе из N человек; апостериорная вероятность вины;
  * парадокс Симпсона: синтетическая таблица + доля «разворотов» для случайных
    (Дирихле(1,…,1)) таблиц 2×2×2.
"""
from fractions import Fraction as F
from itertools import product

import numpy as np

from common import mc_check, rng, save

R = rng(3)
NMC = 10**6
out = {}

# ---------------- Монти Холл ----------------------------------------------
def monty_exact(q):
    """Игрок выбрал дверь 1; ведущий открыл дверь 3 (коза). P(смена выигрывает)."""
    # c = 1: ведущий открывает 3 с вер. q; c = 2: открывает 3 с вер. 1; c = 3: открыть 3 нельзя
    num = F(1, 3) * 1                    # машина за 2 -> смена выигрывает
    den = F(1, 3) * q + F(1, 3) * 1
    return num / den


def monty_ignorant_exact():
    # ведущий открывает 2 или 3 равновероятно, не зная; условие: открыл 3 и там коза
    num = F(1, 3) * F(1, 2)              # машина за 2, открыл 3
    den = F(1, 3) * F(1, 2) + F(1, 3) * F(1, 2)  # c=1 или c=2 и открыл 3 (c=3 => машина видна)
    return num / den


def monty_mc(q=None, ignorant=False, n=NMC):
    car = R.integers(1, 4, n)
    if ignorant:
        opened = np.where(R.random(n) < 0.5, 2, 3)
        valid = (opened == 3) & (car != 3)
    else:
        u = R.random(n)
        opened = np.where(car == 1, np.where(u < q, 3, 2), np.where(car == 2, 3, 2))
        valid = opened == 3
    win_switch = car == 2
    return int((win_switch & valid).sum()), int(valid.sum())


mh = {}
for q in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
    k, n = monty_mc(float(q))
    mh[str(float(q))] = {"q": q, "exact": monty_exact(q), "check": mc_check(k, n, float(monty_exact(q)))}
k, n = monty_mc(ignorant=True)
out["monty"] = {"by_q": mh, "standard": monty_exact(F(1, 2)),
                "ignorant_exact": monty_ignorant_exact(),
                "ignorant_check": mc_check(k, n, float(monty_ignorant_exact()))}
# безусловная вероятность выигрыша при смене (стандартный ведущий) = 2/3
car = R.integers(1, 4, NMC)
out["monty"]["unconditional_switch_check"] = mc_check(int((car != 1).sum()), NMC, 2 / 3)

# ---------------- двое детей ----------------------------------------------
sexes = ("B", "G")
om = list(product(sexes, repeat=2))  # (старший, младший)
p = lambda E: F(len(E), 4)  # noqa: E731
atleast = [w for w in om if "B" in w]
older = [w for w in om if w[0] == "B"]
bb = [w for w in om if w == ("B", "B")]
two = {"P_BB_given_atleast1": F(len([w for w in atleast if w in bb]), len(atleast)),
       "P_BB_given_older": F(len([w for w in older if w in bb]), len(older))}
# вторник: исход = (пол, день) для каждого из двоих, 14^2 = 196 равновозможных
kids = list(product(sexes, range(7)))
om14 = list(product(kids, repeat=2))
cond = [w for w in om14 if any(c == ("B", 1) for c in w)]
two["n_tuesday_condition"] = len(cond)
two["P_BB_given_boy_tuesday"] = F(sum(1 for w in cond if w[0][0] == "B" and w[1][0] == "B"), len(cond))
# MC
s = R.integers(0, 2, size=(NMC, 2))           # 0 = мальчик
d = R.integers(0, 7, size=(NMC, 2))
isbb = (s == 0).all(axis=1)
c1 = (s == 0).any(axis=1)
c2 = s[:, 0] == 0
c3 = ((s == 0) & (d == 1)).any(axis=1)
pick = R.integers(0, 2, NMC)                   # «случайно встреченный ребёнок»
c4 = s[np.arange(NMC), pick] == 0
two["mc_atleast1"] = mc_check(int((isbb & c1).sum()), int(c1.sum()), 1 / 3)
two["mc_older"] = mc_check(int((isbb & c2).sum()), int(c2.sum()), 1 / 2)
two["mc_tuesday"] = mc_check(int((isbb & c3).sum()), int(c3.sum()), float(two["P_BB_given_boy_tuesday"]))
two["mc_random_child"] = mc_check(int((isbb & c4).sum()), int(c4.sum()), 1 / 2)
out["two_children"] = two

# ---------------- шкатулки Бертрана ----------------------------------------
boxes = [("G", "G"), ("S", "S"), ("G", "S")]
draws = [(b, i) for b in range(3) for i in range(2)]   # 6 равновозможных (шкатулка, монета)
gold = [(b, i) for b, i in draws if boxes[b][i] == "G"]
other_gold = [(b, i) for b, i in gold if boxes[b][1 - i] == "G"]
bx = R.integers(0, 3, NMC)
ci = R.integers(0, 2, NMC)
arr = np.array(boxes)
seen_g = arr[bx, ci] == "G"
oth_g = arr[bx, 1 - ci] == "G"
out["bertrand_box"] = {"exact": F(len(other_gold), len(gold)),
                       "naive": F(1, 2),
                       "check": mc_check(int((seen_g & oth_g).sum()), int(seen_g.sum()), 2 / 3)}

# ---------------- ошибка прокурора ----------------------------------------
def post_identified(N, p):
    # априори виновен с вероятностью 1/N; P(совпадение | невиновен) = p
    return F(1, N) / (F(1, N) + (1 - F(1, N)) * p)


def post_trawl(N, p):
    # виновный в базе из N; совпадений среди N-1 невиновных K ~ Bin(N-1, p);
    # среди K+1 совпавших выбирают одного наугад: E[1/(K+1)] = (1-(1-p)^N)/(N p)
    return (1 - (1 - p) ** N) / (N * p)


N0, p0 = 10**6, F(1, 10**6)
pros = {"N": N0, "p": p0, "fallacy_answer": 1 - p0,
        "post_identified": float(post_identified(N0, p0)),
        "post_trawl": float((1 - (1 - 1e-6) ** N0) / (N0 * 1e-6)),
        "expected_innocent_matches": float((N0 - 1) * p0)}
# MC (i) в масштабе N = 1000, p = 1e-3 (то же N·p = 1): 10^7 «миров»
Ns, ps = 1000, 1e-3
W = 10**7
G = R.random(W) < 1 / Ns
match = G | (R.random(W) < ps)
pros["mc_identified_N1000"] = mc_check(int((G & match).sum()), int(match.sum()), float(post_identified(Ns, F(1, 1000))))
# MC (ii) N = 10^6, p = 1e-6: K ~ Bin(N-1, p), виновен ли выбранный наугад из K+1
K = R.binomial(N0 - 1, 1e-6, NMC)
chosen_guilty = R.random(NMC) < 1 / (K + 1)
pros["mc_trawl_N1e6"] = mc_check(int(chosen_guilty.sum()), NMC, pros["post_trawl"])
# кривые от λ = N p (N = 10^6)
lam = np.logspace(-3, 1.3, 120)
pros["curve"] = {"lambda": lam.tolist(),
                 "identified": (1 / (1 + lam)).tolist(),        # при N >> 1: 1/(1+(N-1)p) ≈ 1/(1+λ)
                 "trawl": ((1 - np.exp(-lam)) / lam).tolist()}  # (1-(1-p)^N)/(Np) ≈ (1-e^{-λ})/λ
out["prosecutor"] = pros

# ---------------- Симпсон ----------------------------------------------------
tab = {"A": {"mild": (95, 100), "severe": (400, 900)},
       "B": {"mild": (720, 800), "severe": (60, 200)}}
rate = {t: {s_: F(*tab[t][s_]) for s_ in tab[t]} for t in tab}
overall = {t: F(sum(v[0] for v in tab[t].values()), sum(v[1] for v in tab[t].values())) for t in tab}
share_severe = {t: F(tab[t]["severe"][1], sum(v[1] for v in tab[t].values())) for t in tab}
# формула полной вероятности: общий успех = взвешенное среднее по стратам
for t in tab:
    assert overall[t] == rate[t]["mild"] * (1 - share_severe[t]) + rate[t]["severe"] * share_severe[t]
# случайные таблицы 2x2x2: вероятности 8 ячеек ~ Dirichlet(1,...,1)
Pm = R.dirichlet(np.ones(8), size=NMC).reshape(NMC, 2, 2, 2)  # [лечение, страта, исход(1=успех)]
succ = Pm[..., 1]
tot = Pm.sum(axis=3)
r_strata = succ / tot                     # [n, лечение, страта]
r_all = succ.sum(axis=2) / tot.sum(axis=2)
a_better_strata = (r_strata[:, 0, 0] > r_strata[:, 1, 0]) & (r_strata[:, 0, 1] > r_strata[:, 1, 1])
b_better_strata = (r_strata[:, 0, 0] < r_strata[:, 1, 0]) & (r_strata[:, 0, 1] < r_strata[:, 1, 1])
reversal = (a_better_strata & (r_all[:, 0] < r_all[:, 1])) | (b_better_strata & (r_all[:, 0] > r_all[:, 1]))
out["simpson"] = {"table": tab, "rate": rate, "overall": overall, "share_severe": share_severe,
                  "random_reversal_share": float(reversal.mean()),
                  "random_reversal_se": float(np.sqrt(reversal.mean() * (1 - reversal.mean()) / NMC)),
                  "n_random": NMC}

# ---------------- постфактум-калибровка --------------------------------------
# Добавлена ПОСЛЕ того, как проверки monty q=0.75 и bertrand_box не накрыли
# теорию (исходные результаты выше не перезаписываются): 400 независимых
# повторов с n = 10^5; без смещения z ~ N(0,1), доля |z| > 1.96 ≈ 0.05.
Rc = rng(31)
calib = {}
zb, zm = [], []
for _ in range(400):
    bxc, cic = Rc.integers(0, 3, 10**5), Rc.integers(0, 2, 10**5)
    g_, o_ = arr[bxc, cic] == "G", arr[bxc, 1 - cic] == "G"
    zb.append(((g_ & o_).sum() / g_.sum() - 2 / 3) / np.sqrt(2 / 9 / g_.sum()))
    carc, uc = Rc.integers(1, 4, 10**5), Rc.random(10**5)
    opc = np.where(carc == 1, np.where(uc < 0.75, 3, 2), np.where(carc == 2, 3, 2))
    vc = opc == 3
    p47 = 4 / 7
    zm.append((((carc == 2) & vc).sum() / vc.sum() - p47) / np.sqrt(p47 * (1 - p47) / vc.sum()))
for name, zz in (("bertrand_box", zb), ("monty_q075", zm)):
    zz = np.array(zz)
    calib[name] = {"reps": 400, "n": 10**5, "z_mean": float(zz.mean()), "z_sd": float(zz.std(ddof=1)),
                   "share_abs_z_gt_1_96": float(np.mean(np.abs(zz) > 1.96))}
out["calibration"] = calib

for k_, v in out.items():
    print(k_, v if k_ != "prosecutor" else {kk: vv for kk, vv in v.items() if kk != "curve"})
save("paradoxes", out)
