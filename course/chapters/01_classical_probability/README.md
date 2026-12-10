# Глава 1. Классическая вероятность

Тема из списка курса: *«Классическая вероятность — определения вероятности, частотный подход, условия и формулы сложения/умножения»*.

- `chapter.md` — глава (сгенерирована из `chapter.template.md`: все числа подставлены из `results/*.json`);
- `chapter.pdf` — та же глава в PDF (A4, 24 стр.);
- `scripts/` — проверки (`check_*.py`), рисунки (`plot_01_figures.py`), рендер (`render_chapter.py`), сборка PDF (`build_pdf.py`), полный прогон (`run_all.py`);
- `results/` — JSON с результатами каждой проверки и сводкой `summary.json`;
- `data/` — выборки, по которым строятся рисунки (`*.npz`);
- `figures/` — 9 рисунков PNG, dpi = 300;
- `build/` — стиль и скрипт печати PDF (KaTeX + Chromium).

## Запуск

```bash
pip install -r requirements.txt
```

```bash
python scripts/run_all.py
```

Без сборки PDF (нужен только Python):

```bash
python scripts/run_all.py --no-pdf
```

Отдельные шаги можно запускать по одному из папки `scripts/`, например `python check_01_logistic.py`. После изменения результатов нужно заново выполнить `plot_01_figures.py` и `render_chapter.py`.

Правка текста: редактируйте `chapter.template.md`, а не `chapter.md`. Числа вставляются подстановками вида `{{файл:путь.к.ключу|формат}}`. Если ключа нет, `render_chapter.py` падает, поэтому сослаться на непосчитанное число нельзя.

## Время выполнения

Измерено на 4 vCPU Intel Xeon, Linux 6.18, Python 3.13.18:

| Шаг | Время |
|---|---|
| check_01_axioms.py | 3.9 с |
| check_01_classical_examples.py | 5.1 с |
| check_01_geometric.py | 2.3 с |
| check_01_frequency.py | 0.9 с |
| check_01_logistic.py | 2.1 с |
| check_01_multiple_testing.py | 1.4 с |
| check_01_problems.py | 0.7 с |
| plot_01_figures.py | 4.5 с |
| render_chapter.py | 0.2 с |
| build_pdf.py | 2.7 с (+ однократный `npm install` KaTeX) |
| **всего** | **≈ 24 с** |

Пиковая память (измерено, `ru_maxrss`): `check_01_classical_examples.py` ≈ 2.0 ГБ (массивы 10⁶ × 100 в задаче о совпадениях), `check_01_logistic.py` ≈ 0.46 ГБ, остальные — меньше 0.4 ГБ. На машине с 2 ГБ ОЗУ уменьшите `n_mc` или обрабатывайте выборку батчами.

## Воспроизводимость

- Seed: `20261210` (`scripts/common.py`). Каждый скрипт берёт свой независимый поток `numpy.random.default_rng([SEED, offset])`.
- Два полных прогона с нуля дали побайтно одинаковые `results/*.json`, без учёта блока `_env` с версиями.
- Версии: `requirements.txt`; кроме того, они записываются в `_env` каждого JSON.
- На других версиях numpy поток случайных чисел `default_rng` может отличаться. Тогда Монте-Карло-оценки изменятся в пределах своих доверительных интервалов, а точные (рациональные) результаты не изменятся.
- PDF: pandoc 3.1.3 → HTML → KaTeX 0.16.47 → Chromium (playwright 1.63.0). Скрипт берёт `playwright` из глобальных node-модулей (`npm root -g`). Устанавливать его отдельно не нужно, если Chromium уже стоит вместе с ним.
