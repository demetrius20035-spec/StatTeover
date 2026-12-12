"""render_chapter.py — подставляет числа из results/*.json в chapter.template.md
и пишет chapter.md. Ни одно число в главе не набирается вручную.

Синтаксис подстановки:  {{файл:путь.к.ключу|формат}}
  файл   — имя results/<файл>.json;
  путь   — ключи словарей и индексы списков через точку;
  формат — спецификатор Python (.4f, .3e, d, ...) или
           frac  — дробь «a/b» (для Fraction);
           grp   — целое с пробелами-разделителями тысяч;
           sci   — a·10^b (unicode), 2 знака;
           pct   — проценты с 1 знаком;
           yesno — «да»/«нет».
Перед подстановкой собирается сводка всех MC-сверок (results/summary.json).
Если ключ не найден — скрипт падает: глава не может сослаться на
несуществующий результат.
"""
import json
import os
import re

from common import CHAPTER, RESULTS, save

SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def collect_checks(obj, path, acc):
    if isinstance(obj, dict):
        if {"p_hat", "p_true", "covered", "z"} <= obj.keys():
            acc.append({"where": path, **{k: obj[k] for k in ("p_hat", "p_true", "covered", "z", "n", "pvalue")}})
            return
        for k, v in obj.items():
            if k != "_env":
                collect_checks(v, f"{path}.{k}", acc)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            collect_checks(v, f"{path}.{i}", acc)


def build_summary():
    acc = []
    for fn in sorted(os.listdir(RESULTS)):
        if fn.endswith(".json") and fn != "summary.json":
            with open(os.path.join(RESULTS, fn), encoding="utf-8") as f:
                collect_checks(json.load(f), fn[:-5], acc)
    miss = [c for c in acc if not c["covered"]]
    from scipy import stats
    # P(X >= число промахов), X ~ Bin(n, 0.05): насколько необычно столько промахов,
    # если все сверки корректны (сверки считаются независимыми — приближение:
    # часть из них использует общие выборки)
    p_excess = float(stats.binom.sf(len(miss) - 1, len(acc), 0.05))
    save("summary", {
        "pvalue_excess_misses": p_excess,
        "n_mc_checks": len(acc),
        "n_not_covered": len(miss),
        "not_covered": miss,
        "expected_not_covered": 0.05 * len(acc),
        "max_abs_z": max(abs(c["z"]) for c in acc),
        "checks": acc,
    })


def get(data, path):
    """Ключи могут сами содержать точку (например "0.75"): если сегмент не
    найден, он склеивается со следующим."""
    cur = data
    parts = path.split(".")
    i = 0
    while i < len(parts):
        if isinstance(cur, list):
            cur = cur[int(parts[i])]
            i += 1
            continue
        for j in range(i + 1, len(parts) + 1):
            key = ".".join(parts[i:j])
            if key in cur:
                cur = cur[key]
                i = j
                break
        else:
            raise KeyError(f"{path}: нет ключа на сегменте {parts[i]!r}")
    return cur


def fmt(val, spec):
    if spec is None:
        if isinstance(val, dict) and "float" in val:
            return f"{val['num']}/{val['den']}"
        return str(val)
    if spec == "frac":
        return f"{val['num']}/{val['den']}" if val["den"] != 1 else str(val["num"])
    if isinstance(val, dict) and "float" in val:
        val = val["float"]
    if spec == "grp":
        return f"{round(val):,}".replace(",", " ")
    if spec == "sci":
        if val == 0:
            return "0"
        m, e = f"{val:.2e}".split("e")
        return f"{m}·10{str(int(e)).translate(SUP)}"
    if spec == "pct":
        return f"{100 * val:.1f}%"
    if spec == "yesno":
        return "да" if val else "нет"
    return format(val, spec)


def main():
    build_summary()
    cache = {}
    with open(os.path.join(CHAPTER, "chapter.template.md"), encoding="utf-8") as f:
        text = f.read()
    pat = re.compile(r"\{\{([a-z_0-9]+):([^}|]+)(?:\|([^}]+))?\}\}")
    n = 0

    def repl(m):
        nonlocal n
        name, path, spec = m.group(1), m.group(2).strip(), m.group(3)
        if name not in cache:
            with open(os.path.join(RESULTS, f"{name}.json"), encoding="utf-8") as f:
                cache[name] = json.load(f)
        n += 1
        return fmt(get(cache[name], path), spec.strip() if spec else None)

    out = pat.sub(repl, text)
    assert "{{" not in out, "остались неразрешённые подстановки"
    with open(os.path.join(CHAPTER, "chapter.md"), "w", encoding="utf-8") as f:
        f.write(out)
    print(f"[rendered] chapter.md: {n} подстановок")


if __name__ == "__main__":
    main()
