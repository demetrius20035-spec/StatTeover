"""Общие утилиты для скриптов главы 16 «Критерии согласия: Колмогоров–Смирнов, Шапиро–Уилк».

- единый seed (каждый скрипт берёт свой независимый поток через offset);
- сохранение/загрузка результатов в results/*.json (именно из них
  render_chapter.py подставляет числа в текст главы);
- интервал Клоппера–Пирсона и z-статистика для сверки Монте-Карло
  с теоретическими вероятностями;
- единый стиль рисунков (dpi=300).
"""
from __future__ import annotations

import json
import os
import platform
import sys
from fractions import Fraction

import numpy as np

SEED = 20261210

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
CHAPTER = os.path.dirname(SCRIPTS)
RESULTS = os.path.join(CHAPTER, "results")
FIGURES = os.path.join(CHAPTER, "figures")
DATA = os.path.join(CHAPTER, "data")
for _d in (RESULTS, FIGURES, DATA):
    os.makedirs(_d, exist_ok=True)


def rng(offset: int) -> np.random.Generator:
    """Независимый воспроизводимый генератор для данного скрипта/эксперимента."""
    return np.random.default_rng([SEED, offset])


def _to_jsonable(x):
    if isinstance(x, Fraction):
        return {"num": x.numerator, "den": x.denominator, "float": float(x)}
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.ndarray):
        return [_to_jsonable(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    return x


def env_info() -> dict:
    import matplotlib
    import scipy

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "seed": SEED,
    }


def save(name: str, obj: dict) -> str:
    obj = dict(obj)
    obj["_env"] = env_info()
    path = os.path.join(RESULTS, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, ensure_ascii=False, indent=2)
    print(f"[saved] {os.path.relpath(path, CHAPTER)}")
    return path


def load(name: str) -> dict:
    with open(os.path.join(RESULTS, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def mc_check(k: int, n: int, p_true: float, alpha: float = 0.05) -> dict:
    """Сверка частоты k/n с теоретической вероятностью p_true.

    Возвращает оценку, CI Клоппера–Пирсона уровня 1-alpha, z-статистику
    (p̂ - p)/sqrt(p(1-p)/n) и двусторонний p-value биномиального теста.
    """
    from scipy import stats

    lo = stats.beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    phat = k / n
    se = np.sqrt(p_true * (1 - p_true) / n) if 0 < p_true < 1 else float("nan")
    z = (phat - p_true) / se if se == se and se > 0 else float("nan")
    pval = stats.binomtest(k, n, p_true).pvalue if 0 < p_true < 1 else float("nan")
    return {
        "k": int(k),
        "n": int(n),
        "p_hat": float(phat),
        "p_true": float(p_true),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "covered": bool(lo <= p_true <= hi),
        "z": float(z),
        "pvalue": float(pval),
    }


def setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt


def savefig(fig, name: str):
    path = os.path.join(FIGURES, name)
    fig.savefig(path)
    print(f"[figure] {os.path.relpath(path, CHAPTER)}")
