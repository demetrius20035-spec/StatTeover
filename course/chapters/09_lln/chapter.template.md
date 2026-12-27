---
title: "Глава 9. Закон больших чисел"
subtitle: "Что на самом деле гарантирует «сходимость по вероятности» и сколько данных для этого нужно"
lang: ru
---

> **Как читать эту главу.** Как и в гл. 1–8, каждое число в тексте, таблицах и подписях получено скриптом из `scripts/` и подставлено автоматически: `scripts/render_chapter.py` берёт значения из `results/*.json`. Где возможно, вероятности вычислены *точно*: биномиальные суммы с целочисленными порогами (`fractions.Fraction`), гамма-хвост через пуассоновскую сумму в логарифмах, точный закон статистики Колмогорова (`scipy.stats.kstwo`). Монте-Карло ($10^3$–$10^5$ повторов) используется там, где точной формулы нет, и всегда со стандартной ошибкой. Утверждения, приведённые без доказательства, помечены явно.

# 9.1 Цели обучения и пререквизиты

После этой главы вы сможете:

- различать сходимость по вероятности, почти наверное и в среднем; объяснять, что каждая из них обещает *одной* траектории наблюдений, и приводить контрпримеры, разделяющие эти виды;
- доказывать закон больших чисел (ЗБЧ) в форме Чебышёва, для зависимых рядов с затухающими ковариациями и в форме Хинчина (только $\mathbb E\lvert X\rvert<\infty$); доказывать усиленный ЗБЧ при конечном четвёртом моменте через лемму Бореля–Кантелли;
- превращать ЗБЧ в *гарантию* «$P(\lvert\bar X_n-\mu\rvert\ge\varepsilon)\le\delta$»: неравенства Чебышёва, Хёффдинга, Чернова и Бернштейна; рассчитывать объём выборки $n(\varepsilon,\delta)$ и сравнивать его с точным;
- доказывать теорему Гливенко–Кантелли и пользоваться неравенством DKW для равномерной точности эмпирической функции распределения;
- распознавать, когда ЗБЧ не помогает: тяжёлые хвосты (сходимость есть, но степенная), $\mathbb E\lvert X\rvert=\infty$, неэргодические ряды, «закон средних» в азартных играх, выбор лучшей модели по тесту;
- применять ЗБЧ к временным рядам и динамическим системам: эффективный объём выборки, эргодичность, средние Биркгофа для хаотического отображения.

**Пререквизиты:** гл. 2 — независимость, непрерывность вероятности; гл. 4 — CDF, обобщённая обратная функция; гл. 5 — неравенства Маркова и Чебышёва (Th. 5.5), дисперсия суммы (Th. 5.7), выборочная дисперсия (Th. 5.10), AR(1) (Утв. 5.12); гл. 6 — квантили; гл. 7 — распределения Бернулли, экспоненциальное, нормальное, Парето; логистическое отображение и мера арксинуса (Утв. 7.16); гл. 8 — сходимость по распределению и по вероятности (Опр. 8.1, 8.2), лемма Пойа (Лемма 8.3), ЦПТ, стьюдентизация (Th. 8.6), Коши (Th. 8.7), долгосрочная дисперсия (Опр. 8.6).

# 9.2 Мотивация

Любая практическая оценка — частота клика, средний чек, accuracy модели на тесте, интеграл методом Монте-Карло, средняя температура за год — это среднее по выборке. Мы молчаливо верим, что при большом $n$ это среднее близко к «истинному». Закон больших чисел превращает веру в теорему. Но формулировка «$\bar X_n\to\mu$ по вероятности» сама по себе ничего не говорит о *моём* $n=1000$. Практику нужны три ответа:

1. **Сколько данных нужно**, чтобы ошибка была меньше $\varepsilon$ с вероятностью не меньше $1-\delta$? Это вопрос о скорости, и на него отвечают неравенства концентрации. Например, для частоты события при $\varepsilon=0.01$ и $\delta=0.05$ неравенство Чебышёва требует {{bounds:sample_sizes.rows.1.n_chebyshev|grp}} наблюдений, неравенство Хёффдинга — {{bounds:sample_sizes.rows.1.n_hoeffding|grp}}, а точный ответ — {{bounds:sample_sizes.rows.1.n_exact|grp}} (табл. 9.10).
2. **Что именно гарантировано одной траектории?** Если я слежу за средним в реальном времени, будет ли оно *когда-нибудь навсегда* близко к $\mu$? Здесь различие между сходимостью по вероятности и почти наверное становится инженерным: «в момент $N$ отклонение маловероятно» и «после момента $N$ отклонений не будет ни разу» — разные утверждения с разными числами (табл. 9.3).
3. **Когда ЗБЧ не работает или работает обманчиво?** Тяжёлые хвосты (средний убыток страховой компании), зависимость (временные ряды), отсутствие эргодичности (одна траектория не видит всех состояний), «закон средних» игрока, многократная проверка гипотез на одном тесте.

Глава 8 описала *форму* распределения среднего около $\mu$. Эта глава — о том, *что* гарантирует сходимость к $\mu$ и *сколько* она стоит.

# 9.3 Определения

Везде ниже $X_1,X_2,\dots$ — случайные величины на одном вероятностном пространстве, $S_n=X_1+\dots+X_n$, $\bar X_n=S_n/n$. Сокращение «н.о.р.» — независимые одинаково распределённые.

> **Определение 9.1 (сходимость по вероятности).** $Y_n\xrightarrow{P}Y$, если для каждого $\varepsilon>0$
> $$P(\lvert Y_n-Y\rvert>\varepsilon)\xrightarrow[n\to\infty]{}0 .$$
> *Практический смысл:* для любых $\varepsilon,\delta>0$ найдётся $N(\varepsilon,\delta)$ такое, что при каждом *фиксированном* $n\ge N$ событие $\{\lvert Y_n-Y\rvert>\varepsilon\}$ имеет вероятность меньше $\delta$.

> **Определение 9.2 (сходимость почти наверное).** $Y_n\to Y$ *почти наверное* (п.н.), если $P\bigl(\{\omega:\ Y_n(\omega)\to Y(\omega)\}\bigr)=1$.
> *Практический смысл* (Th. 9.4(a)): для любых $\varepsilon,\delta>0$ найдётся $N$, после которого *вся оставшаяся траектория* с вероятностью не меньше $1-\delta$ остаётся в полосе: $P(\sup_{m\ge N}\lvert Y_m-Y\rvert>\varepsilon)<\delta$.

> **Определение 9.3 (сходимость в $L^p$).** При $p\ge1$: $Y_n\xrightarrow{L^p}Y$, если $\mathbb E\lvert Y_n-Y\rvert^p\to0$. При $p=2$ — *среднеквадратичная сходимость*.

> **Определение 9.4 (состоятельность).** Оценка $\hat\theta_n=\hat\theta_n(X_1,\dots,X_n)$ параметра $\theta$ *состоятельна*, если $\hat\theta_n\xrightarrow{P}\theta$ при каждом допустимом значении $\theta$; *сильно состоятельна*, если $\hat\theta_n\to\theta$ п.н.

> **Определение 9.5 ($(\varepsilon,\delta)$-гарантия и объём выборки).** Оценка $\hat\theta_n$ даёт *$(\varepsilon,\delta)$-гарантию* при объёме $n$, если $P(\lvert\hat\theta_n-\theta\rvert\ge\varepsilon)\le\delta$ для всех $\theta$ из рассматриваемого класса. Наименьшее $n_0$, при котором гарантия выполнена *для всех* $n\ge n_0$, — *точный объём выборки* $n(\varepsilon,\delta)$. Объём по неравенству — наименьшее $n$, при котором верхняя граница вероятности не больше $\delta$.

> **Определение 9.6 (эмпирическая функция распределения).** $F_n(x)=\frac1n\sum_{i=1}^n\mathbf 1\{X_i\le x\}$, и
> $$D_n=\sup_{x\in\mathbb R}\lvert F_n(x)-F(x)\rvert$$
> — *статистика Колмогорова* (ср. Опр. 8.3, где та же метрика применялась к CDF средних).

> **Определение 9.7 (среднее по времени и эргодичность по среднему).** Для стационарного в широком смысле ряда $X_t$ с $\mathbb EX_t=\mu$ и автоковариацией $\gamma(h)=\operatorname{Cov}(X_t,X_{t+h})$ *среднее по времени* — $\bar X_n=\frac1n\sum_{t=1}^nX_t$, *среднее по ансамблю* — $\mu$. Ряд *эргодичен по среднему*, если $\bar X_n\xrightarrow{L^2}\mu$.

> **Определение 9.8 (кумулянтная функция и функция скорости).** Для величины $X$ с $M(t)=\mathbb Ee^{tX}<\infty$ в окрестности нуля *кумулянтная функция* $\Lambda(t)=\ln M(t)$, *функция скорости Крамера*
> $$I(x)=\sup_{t\in\mathbb R}\bigl(tx-\Lambda(t)\bigr).$$
> $I\ge0$ (при $t=0$ выражение равно $0$), $I(\mu)=0$, и $I$ выпукла как супремум линейных функций.

**Табл. 9.1. Виды сходимости: что обещано одной траектории.**

| Вид | Утверждение | Что гарантировано наблюдателю |
|---|---|---|
| по вероятности | $P(\lvert Y_n-Y\rvert>\varepsilon)\to0$ | при *заранее выбранном* большом $n$ отклонение маловероятно |
| почти наверное | $P(\sup_{m\ge N}\lvert Y_m-Y\rvert>\varepsilon)\to0$ | после некоторого (случайного) момента отклонений нет вообще |
| в $L^2$ | $\mathbb E(Y_n-Y)^2\to0$ | малы *средние* потери, включая редкие большие отклонения |
| по распределению (гл. 8) | $F_{Y_n}(x)\to F_Y(x)$ | только форма закона; о близости самих $Y_n$ и $Y$ — ничего |

# 9.4 Теоремы и утверждения

## Инструменты

> **Лемма 9.1 (экспоненциальное неравенство Маркова).** Для любых $a\in\mathbb R$ и $t\ge0$: $P(Y\ge a)\le e^{-ta}\,\mathbb Ee^{tY}$.

*Доказательство.* При $t=0$ правая часть равна $1$. При $t>0$ события $\{Y\ge a\}$ и $\{e^{tY}\ge e^{ta}\}$ совпадают, так как $u\mapsto e^{tu}$ строго возрастает. Применяем неравенство Маркова (Th. 5.5(a)) к $e^{tY}\ge0$. $\blacksquare$

> **Лемма 9.2 (Борель–Кантелли).** Пусть $A_1,A_2,\dots$ — события, $\{A_k\ \text{б.ч.}\}=\bigcap_{N}\bigcup_{k\ge N}A_k$ — «происходит бесконечно часто».
>
> - **(a)** Если $\sum_kP(A_k)<\infty$, то $P(A_k\ \text{б.ч.})=0$.
> - **(b)** Если $A_k$ независимы и $\sum_kP(A_k)=\infty$, то $P(A_k\ \text{б.ч.})=1$.

*Доказательство.* **(a)** При каждом $N$: $P(A_k\ \text{б.ч.})\le P\bigl(\bigcup_{k\ge N}A_k\bigr)\le\sum_{k\ge N}P(A_k)$. Правая часть — хвост сходящегося ряда, она стремится к нулю.

**(b)** Дополнение: $\{A_k\ \text{б.ч.}\}^c=\bigcup_N\bigcap_{k\ge N}A_k^c$. Достаточно показать, что $P\bigl(\bigcap_{k\ge N}A_k^c\bigr)=0$ для каждого $N$. По независимости и неравенству $1-x\le e^{-x}$ при $M>N$
$$P\Bigl(\bigcap_{k=N}^{M}A_k^c\Bigr)=\prod_{k=N}^{M}\bigl(1-P(A_k)\bigr)\le\exp\Bigl(-\sum_{k=N}^{M}P(A_k)\Bigr)\xrightarrow[M\to\infty]{}0 .$$
По непрерывности вероятности $P\bigl(\bigcap_{k\ge N}A_k^c\bigr)=\lim_MP\bigl(\bigcap_{k=N}^{M}A_k^c\bigr)=0$. Объединение счётного числа событий нулевой вероятности имеет вероятность нуль. $\blacksquare$

Проверка (`check_09_theory.py`, точная арифметика). Для независимых $A_k$ с $P(A_k)=1/k$ произведение телескопируется: $\prod_{k=N}^{M}(1-\frac1k)=\frac{N-1}{M}$. Скрипт перемножил дроби для пяти пар $(N,M)$ и получил ровно это значение во всех случаях. Например, $P(\text{ни одного }A_k\text{ при }10\le k\le 10^4)={{theory:borel_cantelli.4.P_none|frac}}$. Сумма $\sum1/k$ расходится, и вероятность «больше событий не будет» стремится к нулю.

## Слабый закон больших чисел

> **Теорема 9.1 (ЗБЧ Чебышёва).** Пусть $X_1,X_2,\dots$ попарно некоррелированы, $\mathbb EX_k=\mu_k$ и $\operatorname{Var}X_k\le C<\infty$. Тогда для каждого $\varepsilon>0$
> $$P\Bigl(\bigl\lvert\bar X_n-\bar\mu_n\bigr\rvert\ge\varepsilon\Bigr)\le\frac{C}{n\varepsilon^2},\qquad \bar\mu_n=\frac1n\sum_{k\le n}\mu_k .$$
> В частности, при $\mu_k=\mu$ имеем $\bar X_n\xrightarrow{P}\mu$ и $\bar X_n\xrightarrow{L^2}\mu$.

*Доказательство.* По Th. 5.7 дисперсия суммы некоррелированных величин равна сумме дисперсий: $\operatorname{Var}\bar X_n=\frac1{n^2}\sum_k\operatorname{Var}X_k\le\frac Cn$. Неравенство Чебышёва (Th. 5.5(b)) с $k\sigma=\varepsilon$ даёт $P(\lvert\bar X_n-\bar\mu_n\rvert\ge\varepsilon)\le\operatorname{Var}\bar X_n/\varepsilon^2$. Сходимость в $L^2$: $\mathbb E(\bar X_n-\mu)^2=\operatorname{Var}\bar X_n\le C/n\to0$. $\blacksquare$

> **Теорема 9.2 (ЗБЧ для зависимых наблюдений).** Пусть $\mathbb EX_t=\mu$ и $\lvert\operatorname{Cov}(X_s,X_t)\rvert\le r(\lvert s-t\rvert)$ для некоторой функции $r\ge0$. Тогда
> $$\operatorname{Var}\bar X_n\le\frac2n\sum_{h=0}^{n-1}r(h).$$
> Если $\frac1n\sum_{h<n}r(h)\to0$ (в частности, если $r(h)\to0$), то $\bar X_n\xrightarrow{L^2}\mu$ и $\bar X_n\xrightarrow{P}\mu$.

*Доказательство.* Раскроем дисперсию суммы и сгруппируем пары по расстоянию $h=\lvert s-t\rvert$. Пар с $h=0$ ровно $n$, пар с данным $h\ge1$ — $2(n-h)$:
$$\operatorname{Var}S_n=\sum_{s,t\le n}\operatorname{Cov}(X_s,X_t)\le n\,r(0)+2\sum_{h=1}^{n-1}(n-h)\,r(h)\le 2n\sum_{h=0}^{n-1}r(h).$$
Делим на $n^2$. Если $r(h)\to0$, то и среднее арифметическое $\frac1n\sum_{h<n}r(h)\to0$: для $\eta>0$ выберем $H$ с $r(h)<\eta$ при $h\ge H$, тогда $\frac1n\sum_{h<n}r(h)\le\frac1n\sum_{h<H}r(h)+\eta\to\eta$. Сходимость по вероятности — по неравенству Чебышёва. $\blacksquare$

Для AR(1) из Утв. 5.12 $r(h)=\gamma(0)\varphi^{h}$, и граница Th. 9.2 даёт $\operatorname{Var}\bar X_n\le\frac{2\gamma(0)}{n(1-\varphi)}$. Проверка — табл. 9.17 и пример 9.4: граница выполнена при всех $n$, при $\varphi=0.9$ и $n=10^4$ она равна {{ergodic:ar1.rows.2.bound|.5f}} против точного {{ergodic:ar1.rows.2.var_exact|.5f}}.

> **Теорема 9.3 (ЗБЧ Хинчина).** Пусть $X_1,X_2,\dots$ н.о.р. и $\mathbb E\lvert X\rvert<\infty$, $\mu=\mathbb EX$. Тогда $\bar X_n\xrightarrow{P}\mu$. Дисперсия может быть бесконечной.

Доказательство опирается на усечение: большие значения отбрасываются, а для усечённых величин работает Th. 9.1.

> **Лемма 9.3 (усечение на уровне $n$).** Пусть $X$ интегрируема, $\mu=\mathbb EX$, $T^{(n)}=X\,\mathbf 1\{\lvert X\rvert\le n\}$. Тогда при $n\to\infty$
>
> - **(a)** $nP(\lvert X\rvert>n)\le\mathbb E\bigl[\lvert X\rvert\mathbf 1\{\lvert X\rvert>n\}\bigr]\to0$;
> - **(b)** $\lvert\mathbb ET^{(n)}-\mu\rvert\le\mathbb E\bigl[\lvert X\rvert\mathbf 1\{\lvert X\rvert>n\}\bigr]\to0$;
> - **(c)** $\frac1n\mathbb E\bigl(T^{(n)}\bigr)^2=\frac1n\mathbb E\bigl[X^2\mathbf 1\{\lvert X\rvert\le n\}\bigr]\to0$.

*Доказательство.* Положим $g(c)=\mathbb E[\lvert X\rvert\mathbf 1\{\lvert X\rvert>c\}]$. Величины $\lvert X\rvert\mathbf 1\{\lvert X\rvert>c\}$ мажорируются интегрируемой $\lvert X\rvert$ и поточечно стремятся к нулю при $c\to\infty$, поэтому $g(c)\to0$ по теореме о мажорируемой сходимости.

**(a)** На событии $\{\lvert X\rvert>n\}$ имеем $n<\lvert X\rvert$, поэтому $n\mathbf 1\{\lvert X\rvert>n\}\le\lvert X\rvert\mathbf 1\{\lvert X\rvert>n\}$. Берём ожидание.

**(b)** $\mu-\mathbb ET^{(n)}=\mathbb E[X\mathbf 1\{\lvert X\rvert>n\}]$, а модуль ожидания не больше ожидания модуля.

**(c)** Разобьём событие $\{\lvert X\rvert\le n\}$ на $\{\lvert X\rvert\le\sqrt n\}$ и $\{\sqrt n<\lvert X\rvert\le n\}$. На первом $X^2\le\sqrt n\lvert X\rvert$, на втором $X^2\le n\lvert X\rvert$. Поэтому
$$\frac1n\mathbb E\bigl[X^2\mathbf 1\{\lvert X\rvert\le n\}\bigr]\le\frac{\sqrt n\,\mathbb E\lvert X\rvert}{n}+\frac{n\,g(\sqrt n)}{n}=\frac{\mathbb E\lvert X\rvert}{\sqrt n}+g(\sqrt n)\to0.\ \blacksquare$$

*Доказательство Th. 9.3.* Зафиксируем $n$ и $\varepsilon>0$. Пусть $T_k=X_k\mathbf 1\{\lvert X_k\rvert\le n\}$, $k\le n$, $\bar T_n=\frac1n\sum_{k\le n}T_k$, $\mu_n=\mathbb ET_1$. Величины $T_k$ независимы и одинаково распределены. Событие $\{\bar X_n\ne\bar T_n\}$ влечёт $\lvert X_k\rvert>n$ хотя бы для одного $k\le n$. Поэтому
$$P(\lvert\bar X_n-\mu\rvert>\varepsilon)\le P(\bar X_n\ne\bar T_n)+P(\lvert\bar T_n-\mu\rvert>\varepsilon),$$
$$P(\bar X_n\ne\bar T_n)\le nP(\lvert X\rvert>n),\qquad P(\lvert\bar T_n-\mu\rvert>\varepsilon)\le P\bigl(\lvert\bar T_n-\mu_n\rvert>\varepsilon-\lvert\mu_n-\mu\rvert\bigr).$$
Первое слагаемое стремится к нулю по Лемме 9.3(a). По Лемме 9.3(b) при больших $n$ имеем $\lvert\mu_n-\mu\rvert<\varepsilon/2$. Тогда по неравенству Чебышёва второе слагаемое не больше $\frac{\operatorname{Var}\bar T_n}{(\varepsilon/2)^2}\le\frac{4\,\mathbb ET_1^2}{n\varepsilon^2}$, а это стремится к нулю по Лемме 9.3(c). $\blacksquare$

Доказательство даёт явную неасимптотическую границу $nP(\lvert X\rvert>n)+\frac{\mathbb ET^2/n}{(\varepsilon-\lvert\mu_n-\mu\rvert)^2}$. Для Парето с $\alpha=1.5$ (среднее $3$, дисперсия бесконечна) все три величины Леммы 9.3 имеют явные формулы; скрипт сверил их с квадратурой.

**Табл. 9.2. Усечение в доказательстве Хинчина: Pareto(1.5), $\varepsilon=0.5$** (`check_09_theory.py`; последний столбец — Монте-Карло из `check_09_heavy.py`, $10^4$ повторов).

| $n$ | $nP(X>n)$ | $\mathbb E[X^2\mathbf 1\{X\le n\}]/n$ | смещение $\mu-\mu_n$ | граница для $P(\lvert\bar X_n-3\rvert>0.5)$ | MC |
|---|---|---|---|---|---|
| $10^2$ | {{theory:truncation.rows.1.nP_tail|.4f}} | {{theory:truncation.rows.1.m2_over_n|.4f}} | {{theory:truncation.rows.1.bias|.4f}} | {{theory:truncation.rows.1.khinchin_bound|.3f}} | {{heavy:pareto15.rows.1.P_two|.4f}} |
| $10^3$ | {{theory:truncation.rows.2.nP_tail|.4f}} | {{theory:truncation.rows.2.m2_over_n|.4f}} | {{theory:truncation.rows.2.bias|.4f}} | {{theory:truncation.rows.2.khinchin_bound|.3f}} | {{heavy:pareto15.rows.2.P_two|.4f}} |
| $10^4$ | {{theory:truncation.rows.3.nP_tail|.4f}} | {{theory:truncation.rows.3.m2_over_n|.4f}} | {{theory:truncation.rows.3.bias|.4f}} | {{theory:truncation.rows.3.khinchin_bound|.3f}} | {{heavy:pareto15.rows.3.P_two|.4f}} |
| $10^5$ | {{theory:truncation.rows.4.nP_tail|.4f}} | {{theory:truncation.rows.4.m2_over_n|.4f}} | {{theory:truncation.rows.4.bias|.4f}} | {{theory:truncation.rows.4.khinchin_bound|.4f}} | — |
| $10^6$ | {{theory:truncation.rows.5.nP_tail|.4f}} | {{theory:truncation.rows.5.m2_over_n|.5f}} | {{theory:truncation.rows.5.bias|.5f}} | {{theory:truncation.rows.5.khinchin_bound|.4f}} | — |

Граница верна (она выше частоты Монте-Карло) и убывает как $n^{-1/2}$, а не экспоненциально. При $n=100$ она больше единицы, то есть бесполезна. Это не слабость доказательства: в разделе «Тяжёлые хвосты» показано, что сама вероятность убывает так же медленно.

## Виды сходимости: что сильнее

> **Теорема 9.4 (связи между видами сходимости).**
>
> - **(a)** $Y_n\to Y$ п.н. тогда и только тогда, когда $P\bigl(\sup_{m\ge N}\lvert Y_m-Y\rvert>\varepsilon\bigr)\to0$ при $N\to\infty$ для каждого $\varepsilon>0$.
> - **(b)** Сходимость п.н. влечёт сходимость по вероятности.
> - **(c)** Сходимость в $L^p$, $p\ge1$, влечёт сходимость по вероятности.
> - **(d)** Обратные утверждения неверны: существуют последовательности, сходящиеся по вероятности и в $L^p$, но не п.н.; и последовательности, сходящиеся п.н., но не в $L^1$.

*Доказательство.* **(a)** Пусть $B_N(\varepsilon)=\{\sup_{m\ge N}\lvert Y_m-Y\rvert>\varepsilon\}$. События $B_N(\varepsilon)$ убывают по $N$. Траектория не сходится тогда и только тогда, когда найдётся $\varepsilon=1/j$, для которого $\lvert Y_m-Y\rvert>\varepsilon$ при сколь угодно больших $m$:
$$\{Y_n\not\to Y\}=\bigcup_{j\ge1}\bigcap_{N\ge1}B_N(1/j).$$
Если $P(B_N(\varepsilon))\to0$ при каждом $\varepsilon$, то по непрерывности вероятности $P\bigl(\bigcap_NB_N(1/j)\bigr)=\lim_NP(B_N(1/j))=0$, и счётное объединение имеет вероятность $0$. Обратно, если $P(Y_n\not\to Y)=0$, то $P\bigl(\bigcap_NB_N(\varepsilon)\bigr)=0$ при каждом $\varepsilon$: из $\bigcap_NB_N(\varepsilon)$ следует несходимость. По непрерывности $P(B_N(\varepsilon))\to0$.

**(b)** $\{\lvert Y_N-Y\rvert>\varepsilon\}\subseteq B_N(\varepsilon)$; применяем (a).

**(c)** По неравенству Маркова $P(\lvert Y_n-Y\rvert>\varepsilon)\le\mathbb E\lvert Y_n-Y\rvert^p/\varepsilon^p\to0$.

**(d)** *Контрпример 1.* Пусть $A_k$ независимы, $P(A_k)=1/k$, $Y_k=\mathbf 1_{A_k}$. Тогда $P(\lvert Y_k\rvert>\varepsilon)\le1/k\to0$ и $\mathbb E\lvert Y_k\rvert^p=1/k\to0$. Но $\sum1/k=\infty$, и по Лемме 9.2(b) $Y_k=1$ бесконечно часто с вероятностью $1$. Следовательно, $Y_k\not\to0$ п.н.
*Контрпример 2.* Пусть $U\sim U(0,1)$, $Y_n=n\,\mathbf 1\{U<1/n\}$. Для каждого $U>0$ имеем $Y_n=0$ при $n>1/U$, то есть $Y_n\to0$ п.н. Но $\mathbb EY_n=n\cdot\frac1n=1$ при всех $n$, так что $\mathbb E\lvert Y_n-0\rvert\not\to0$. $\blacksquare$

Проверка контрпримеров (`check_09_modes.py`, $10^4$ траекторий). *Контрпример 1:* событие хотя бы одного $A_k$ при $1000\le k\le2000$ имеет точную вероятность $1-\frac{999}{2000}={{modes:ce1.window_hit.p_true|.4f}}$, частота {{modes:ce1.window_hit.p_hat|.4f}}. Среднее число событий при $k\le{{modes:ce1.L}}$ равно {{modes:ce1.count_mean.mc_mean|.3f}} ± {{modes:ce1.count_mean.mc_mean_se|.3f}} против гармонического числа $H_{4000}={{modes:ce1.count_mean.mean|.3f}}$. *Контрпример 2:* $Y_n=0$ при всех $n\ge1000$ в доле {{modes:ce3.rows.2.zero_after.p_hat|.4f}} траекторий против точной $1-\frac1{1000}$. Рис. 9.1 показывает ещё «пишущую машинку»: $Y_n=\mathbf 1\{U\in I_n\}$, где отрезки $I_n$ длины $1/k$ на $k$-м этапе пробегают $[0,1]$. Здесь $\mathbb EY_n^p=1/k\to0$, но каждая траектория получает единицу на каждом этапе. Эта сходимость в $L^p$ не превращается в сходимость п.н. даже без всякой независимости.

![](figures/fig01_modes.png)

*Рис. 9.1.* Контрпримеры к Th. 9.4(d). Слева — моменты наступления независимых событий $A_k$ с $P(A_k)=1/k$ на 15 траекториях: их становится реже, но не прекращаются. В центре — «пишущая машинка» для $U=0.37$: единица на каждом этапе, хотя $P(Y_n=1)\to0$. Справа — $Y_n=n\mathbf 1\{U<1/n\}$: каждая траектория в итоге обнуляется, а среднее равно 1.

**Что это значит на практике.** Утверждение (a) — рабочее определение сходимости п.н. Оно отвечает на вопрос «могу ли я *прекратить наблюдение* и быть уверенным, что дальше среднее не уйдёт из полосы». Для честной монеты различие между двумя видами сходимости количественное (табл. 9.3).

**Табл. 9.3. Монета, $\varepsilon=0.05$: «в момент $N$» против «хоть раз после $N$»** (`check_09_modes.py`, $10^4$ траекторий длины $10^4$; точная точечная вероятность — бином; граница — Утв. 9.17).

| $N$ | $P(\lvert\bar X_N-\frac12\rvert>\varepsilon)$ точно | то же, MC | $P(\sup_{N\le m\le10^4}\lvert\bar X_m-\frac12\rvert>\varepsilon)$, MC | граница Утв. 9.17 |
|---|---|---|---|---|
| 10 | {{modes:coins.rows.0.pointwise.p_true|.4f}} | {{modes:coins.rows.0.pointwise.p_hat|.4f}} | {{modes:coins.rows.0.sup_mc|.4f}} | {{modes:coins.rows.0.sup_peeling|.3f}} |
| 100 | {{modes:coins.rows.2.pointwise.p_true|.4f}} | {{modes:coins.rows.2.pointwise.p_hat|.4f}} | {{modes:coins.rows.2.sup_mc|.4f}} | {{modes:coins.rows.2.sup_peeling|.3f}} |
| 300 | {{modes:coins.rows.3.pointwise.p_true|.4f}} | {{modes:coins.rows.3.pointwise.p_hat|.4f}} | {{modes:coins.rows.3.sup_mc|.4f}} | {{modes:coins.rows.3.sup_peeling|.3f}} |
| 1000 | {{modes:coins.rows.4.pointwise.p_true|.5f}} | {{modes:coins.rows.4.pointwise.p_hat|.4f}} | {{modes:coins.rows.4.sup_mc|.4f}} | {{modes:coins.rows.4.sup_peeling|.3f}} |
| 3000 | {{modes:coins.rows.5.pointwise.p_true|sci}} | {{modes:coins.rows.5.pointwise.p_hat|.4f}} | {{modes:coins.rows.5.sup_mc|.4f}} | {{modes:coins.rows.5.sup_peeling|.4f}} |

Отклонения после $m=10^4$ на результат не влияют: их вероятность не больше {{modes:coins.beyond_L_bound|sci}} (Th. 9.13 и сумма геометрической прогрессии). Вероятность хоть раз выйти из полосы после $N$ в {{modes:coins.rows.4.sup_over_point|.1f}}–{{modes:coins.rows.2.sup_over_point|.1f}} раза больше точечной (при $N$ от 100 до 1000). Момент *последнего* выхода из полосы $\pm0.05$ имеет медиану {{modes:coins.last_exit_median|.0f}}, 90%-ю квантиль {{modes:coins.last_exit_q90|.0f}} и 99%-ю {{modes:coins.last_exit_q99|.0f}}. Максимум по $10^4$ траекториям — {{modes:coins.last_exit_max}}.

![](figures/fig02_coins.png)

*Рис. 9.2.* Честная монета. Слева — 20 траекторий $\bar X_n$ и полосы, содержащие 90% и 99% траекторий в каждый момент; полоса сужается как $1/\sqrt n$. В центре — вероятность отклонения больше 0.05 в момент $N$ (точно) и хоть раз после $N$ (Монте-Карло), вместе с границей Утв. 9.17. Справа — распределение момента, после которого траектория навсегда остаётся в полосе.

## Усиленный закон больших чисел

> **Лемма 9.4 (четвёртый момент суммы).** Пусть $X_i$ н.о.р., $\mathbb EX^4<\infty$, $\sigma^2=\operatorname{Var}X$, $\mu_4=\mathbb E(X-\mu)^4$. Тогда
> $$\mathbb E(S_n-n\mu)^4=n\mu_4+3n(n-1)\sigma^4 .$$

*Доказательство.* Пусть $Y_i=X_i-\mu$, так что $\mathbb EY_i=0$. Раскроем $(Y_1+\dots+Y_n)^4=\sum_{i,j,k,l}Y_iY_jY_kY_l$. Если какой-то индекс встречается ровно один раз, ожидание слагаемого равно нулю: по независимости оно содержит множитель $\mathbb EY_i=0$. Остаются слагаемые двух типов. Тип $i=j=k=l$ даёт $n$ слагаемых $\mathbb EY^4=\mu_4$. Тип «два разных индекса, каждый дважды» даёт $\binom n2$ неупорядоченных пар индексов. Каждая пара встречается в $\binom42=6$ упорядоченных расстановках, а ожидание слагаемого равно $\mathbb EY_i^2\,\mathbb EY_j^2=\sigma^4$. Итого $n\mu_4+6\binom n2\sigma^4=n\mu_4+3n(n-1)\sigma^4$. $\blacksquare$

Проверка (`check_09_theory.py`): точная свёртка в `Fraction` для игральной кости ($\sigma^2={{theory:fourth_die.sigma2|frac}}$, $\mu_4={{theory:fourth_die.mu4|frac}}$; $n\le6$) и Bern(1/3) ($n\le10$) совпала с формулой во всех {{theory:checked.fourth_moment}} случаях. Например, для шести костей $\mathbb E(S_6-21)^4={{theory:fourth_die.rows.5.exact|frac}}$.

> **Теорема 9.5 (усиленный ЗБЧ при конечном четвёртом моменте).** Если $X_i$ н.о.р. и $\mathbb EX^4<\infty$, то $\bar X_n\to\mu$ п.н.

*Доказательство.* По неравенству Маркова для $(\bar X_n-\mu)^4$ и Лемме 9.4
$$P(\lvert\bar X_n-\mu\rvert>\varepsilon)\le\frac{\mathbb E(S_n-n\mu)^4}{n^4\varepsilon^4}=\frac{n\mu_4+3n(n-1)\sigma^4}{n^4\varepsilon^4}\le\frac{\mu_4+3\sigma^4}{n^2\varepsilon^4}.$$
Ряд $\sum1/n^2$ сходится. По Лемме 9.2(a) с вероятностью $1$ событие $\{\lvert\bar X_n-\mu\rvert>\varepsilon\}$ происходит лишь конечное число раз. Возьмём $\varepsilon=1/j$, $j=1,2,\dots$: пересечение счётного числа событий вероятности $1$ имеет вероятность $1$, и на нём $\limsup\lvert\bar X_n-\mu\rvert\le1/j$ для всех $j$. $\blacksquare$

Доказательство тоже даёт число: $P(\sup_{m\ge N}\lvert\bar X_m-\mu\rvert>\varepsilon)\le\sum_{m\ge N}\frac{m\mu_4+3m(m-1)\sigma^4}{m^4\varepsilon^4}$. Для монеты при $\varepsilon=0.1$ эта сумма равна {{theory:sup_tail_bounds.rows.1.tail_fourth|.3f}} при $N=1000$ и {{theory:sup_tail_bounds.rows.2.tail_fourth|.3f}} при $N=10^4$. Сумма экспоненциальных границ Хёффдинга (Th. 9.13) даёт {{theory:sup_tail_bounds.rows.1.tail_hoeffding|sci}} и {{theory:sup_tail_bounds.rows.2.tail_hoeffding|sci}}. Четвёртый момент доказывает теорему, но для практических гарантий нужна экспоненциальная концентрация.

> **Утверждение 9.6 (УЗБЧ Колмогорова; без доказательства).** Если $X_i$ н.о.р. и $\mathbb E\lvert X\rvert<\infty$, то $\bar X_n\to\mu$ п.н. (Короткое доказательство Этемади использует только попарную независимость: усечение, как в Th. 9.3, и Лемму 9.2(a) вдоль геометрической подпоследовательности $n_k=\lfloor a^k\rfloor$.)

Обратное утверждение доказывается в две строки, и оно важно для практики.

> **Теорема 9.7 (без среднего нет сходимости).** Если $X_i$ н.о.р. и $\mathbb E\lvert X\rvert=\infty$, то с вероятностью $1$ последовательность $\bar X_n$ не имеет конечного предела.

*Доказательство.* По формуле хвостов (Th. 5.1) $\mathbb E\lvert X\rvert=\int_0^\infty P(\lvert X\rvert>x)\,dx\le1+\sum_{n\ge1}P(\lvert X\rvert>n)$, поэтому $\sum_nP(\lvert X_n\rvert>n)=\infty$. События $\{\lvert X_n\rvert>n\}$ независимы, и по Лемме 9.2(b) $\lvert X_n\rvert/n>1$ бесконечно часто п.н. Но если $\bar X_n\to c$ с конечным $c$, то
$$\frac{X_n}{n}=\bar X_n-\frac{n-1}{n}\bar X_{n-1}\to c-c=0 ,$$
и $\lvert X_n\rvert/n>1$ может выполняться лишь конечное число раз. Противоречие. $\blacksquare$

Проверка (`check_09_heavy.py`). Для Парето с $\alpha=1$ $P(X_k>k)=1/k$. Среднее число таких «скачков» при $k\le10^4$ равно {{heavy:bc_jumps.count.mc_mean|.3f}} ± {{heavy:bc_jumps.count.mc_mean_se|.3f}} против точного $H_{10^4}={{heavy:bc_jumps.count.mean|.3f}}$; это число растёт как $\ln n$ и не ограничено.

## Тяжёлые хвосты: сходимость есть, но какая

Th. 9.3 гарантирует $\bar X_n\to3$ для Парето(1.5), но ничего не говорит о скорости. Вклад одного гигантского наблюдения убывает медленно. Чтобы $\bar X_n$ превысило $\mu+\varepsilon$, достаточно одного $X_k>n\varepsilon$, а вероятность этого примерно $nP(X>n\varepsilon)=\varepsilon^{-\alpha}n^{1-\alpha}$. Это эвристика «одного большого скачка» (не доказывается; в табл. 9.4 сверяется с Монте-Карло).

**Табл. 9.4. Тяжёлые хвосты** (`check_09_heavy.py`; Pareto($\alpha$) с $P(X>x)=x^{-\alpha}$, $x\ge1$; $10^4$ повторов для $\alpha=1.5$, $2000$ — для остальных).

| $n$ | $\alpha=1.5$: $P(\bar X_n>3.5)$ | «один скачок» $\varepsilon^{-1.5}n^{-1/2}$ | $\alpha=1.5$: $P(\bar X_n<2.5)$ | $\alpha=1$: медиана $\bar X_n/\ln n$ | $\alpha=1$: медиана $\bar X_n-\ln n$ | $\alpha=0.8$: медиана $\bar X_n$ |
|---|---|---|---|---|---|---|
| 10 | {{heavy:pareto15.rows.0.P_up|.4f}} | {{heavy:pareto15.rows.0.jump|.4f}} | {{heavy:pareto15.rows.0.P_low|.4f}} | {{heavy:pareto1.rows.0.med_ratio|.3f}} | {{heavy:pareto1.rows.0.med_diff|.2f}} | {{heavy:pareto08.rows.0.med_mean|.1f}} |
| 100 | {{heavy:pareto15.rows.1.P_up|.4f}} | {{heavy:pareto15.rows.1.jump|.4f}} | {{heavy:pareto15.rows.1.P_low|.4f}} | {{heavy:pareto1.rows.1.med_ratio|.3f}} | {{heavy:pareto1.rows.1.med_diff|.2f}} | {{heavy:pareto08.rows.1.med_mean|.1f}} |
| 1000 | {{heavy:pareto15.rows.2.P_up|.4f}} | {{heavy:pareto15.rows.2.jump|.4f}} | {{heavy:pareto15.rows.2.P_low|.4f}} | {{heavy:pareto1.rows.2.med_ratio|.3f}} | {{heavy:pareto1.rows.2.med_diff|.2f}} | {{heavy:pareto08.rows.2.med_mean|.1f}} |
| $10^4$ | {{heavy:pareto15.rows.3.P_up|.4f}} | {{heavy:pareto15.rows.3.jump|.4f}} | {{heavy:pareto15.rows.3.P_low|.4f}} | {{heavy:pareto1.rows.3.med_ratio|.3f}} | {{heavy:pareto1.rows.3.med_diff|.2f}} | {{heavy:pareto08.rows.3.med_mean|.1f}} |
| $10^5$ | — | — | — | {{heavy:pareto1.rows.4.med_ratio|.3f}} | {{heavy:pareto1.rows.4.med_diff|.2f}} | {{heavy:pareto08.rows.4.med_mean|.1f}} |

Что видно из таблицы:

- **(1)** При $\alpha=1.5$ верхний хвост убывает примерно как $n^{-1/2}$: наклон между $n=10^3$ и $10^4$ равен {{heavy:pareto15.slope_up|.2f}} декады на декаду. При $n=10^4$ отношение к эвристике «одного скачка» составляет {{heavy:pareto15.rows.3.ratio_up_jump|.2f}}. Нижний хвост (лёгкий) уже исчез: {{heavy:pareto15.rows.3.P_low|.4f}}.
- **(2)** При $\alpha=1$ среднее бесконечно, и $\bar X_n$ растёт как $\ln n$. Разность $\bar X_n-\ln n$ стабилизируется (медиана около {{heavy:pareto1.rows.4.med_diff|.1f}}, межквартильный размах {{heavy:pareto1.rows.4.iqr_diff|.1f}} при $n=10^5$), а отношение к $\ln n$ приближается к $1$ очень медленно.
- **(3)** При $\alpha=0.8$ медиана $\bar X_n$ выросла в {{heavy:pareto08.growth_100k_over_10|.1f}} раза между $n=10$ и $n=10^5$; рост идёт как $n^{1/\alpha-1}=n^{1/4}$.

![](figures/fig03_heavy.png)

*Рис. 9.3.* Тяжёлые хвосты. Слева — Парето(1.5): вероятность отклонения среднего убывает степенно, верхний хвост выходит на эвристику «одного скачка». В центре — при $\mathbb EX=\infty$ среднее растёт ($\ln n$ при $\alpha=1$, $n^{1/4}$ при $\alpha=0.8$). Справа — $s^2/\sigma^2$ при конечной дисперсии, но бесконечном четвёртом моменте: состоятельна, но сходится медленно и смещена по медиане вниз.

## Состоятельность функций от средних

> **Теорема 9.8 (непрерывное отображение).** Если $Y_n\xrightarrow{P}a$ (константа), функция $g$ непрерывна в точке $a$, то $g(Y_n)\xrightarrow{P}g(a)$. То же верно для векторов $Y_n\in\mathbb R^k$ и функций $g:\mathbb R^k\to\mathbb R$.

*Доказательство.* Для $\varepsilon>0$ по непрерывности найдётся $\eta>0$ такое, что из $\lvert y-a\rvert\le\eta$ следует $\lvert g(y)-g(a)\rvert\le\varepsilon$. Значит, $\{\lvert g(Y_n)-g(a)\rvert>\varepsilon\}\subseteq\{\lvert Y_n-a\rvert>\eta\}$, а вероятность правого события стремится к нулю. Для векторов $\lvert\cdot\rvert$ — евклидова норма, и $P(\lvert Y_n-a\rvert>\eta)\le\sum_jP(\lvert Y_{n,j}-a_j\rvert>\eta/\sqrt k)\to0$. $\blacksquare$

> **Следствие 9.9 (состоятельность $s^2$ без четвёртого момента).** Если $X_i$ н.о.р. и $\mathbb EX^2<\infty$, то $s_n^2=\frac1{n-1}\sum(X_i-\bar X_n)^2\xrightarrow{P}\sigma^2$. В частности, в Th. 8.6 условие $\mathbb EX^4<\infty$ можно заменить на $\mathbb EX^2<\infty$: лемма Слуцкого требует лишь $s_n\xrightarrow{P}\sigma$.

*Доказательство.* Тождество $s_n^2=\frac n{n-1}\bigl(\overline{X^2}_n-\bar X_n^2\bigr)$, где $\overline{X^2}_n=\frac1n\sum X_i^2$, проверено скриптом в точной арифметике на 20 рациональных выборках. Величины $X_i^2$ н.о.р. и интегрируемы, поэтому по Th. 9.3 $\overline{X^2}_n\xrightarrow{P}\mathbb EX^2$ и $\bar X_n\xrightarrow{P}\mu$. Функция $g(u,v)=u-v^2$ непрерывна, и по Th. 9.8 $\overline{X^2}_n-\bar X_n^2\xrightarrow{P}\mathbb EX^2-\mu^2=\sigma^2$. Множитель $\frac n{n-1}\to1$. Наконец, $s_n=\sqrt{s_n^2}\xrightarrow{P}\sigma$ по Th. 9.8 с $g=\sqrt{\cdot}$. $\blacksquare$

**Табл. 9.5. Состоятельность $s^2$: $P(\lvert s^2/\sigma^2-1\rvert>0.1)$ и квантили $s^2/\sigma^2$** (`check_09_heavy.py`, 4000 повторов; Pareto(3): $\sigma^2={{heavy:s2.pareto3.sigma2|.2f}}$, Pareto(2.5): $\sigma^2={{heavy:s2.pareto2.5.sigma2|.3f}}$, у обоих $\mathbb EX^4=\infty$).

| $n$ | Exp(1) | 5–95% | Pareto(3) | 5–95% | Pareto(2.5) | 5–95% |
|---|---|---|---|---|---|---|
| 100 | {{heavy:s2.exp.rows.0.P_dev10|.3f}} | {{heavy:s2.exp.rows.0.q05|.2f}}–{{heavy:s2.exp.rows.0.q95|.2f}} | {{heavy:s2.pareto3.rows.0.P_dev10|.3f}} | {{heavy:s2.pareto3.rows.0.q05|.2f}}–{{heavy:s2.pareto3.rows.0.q95|.2f}} | {{heavy:s2.pareto2.5.rows.0.P_dev10|.3f}} | {{heavy:s2.pareto2.5.rows.0.q05|.2f}}–{{heavy:s2.pareto2.5.rows.0.q95|.2f}} |
| 1000 | {{heavy:s2.exp.rows.1.P_dev10|.3f}} | {{heavy:s2.exp.rows.1.q05|.2f}}–{{heavy:s2.exp.rows.1.q95|.2f}} | {{heavy:s2.pareto3.rows.1.P_dev10|.3f}} | {{heavy:s2.pareto3.rows.1.q05|.2f}}–{{heavy:s2.pareto3.rows.1.q95|.2f}} | {{heavy:s2.pareto2.5.rows.1.P_dev10|.3f}} | {{heavy:s2.pareto2.5.rows.1.q05|.2f}}–{{heavy:s2.pareto2.5.rows.1.q95|.2f}} |
| $10^4$ | {{heavy:s2.exp.rows.2.P_dev10|.3f}} | {{heavy:s2.exp.rows.2.q05|.2f}}–{{heavy:s2.exp.rows.2.q95|.2f}} | {{heavy:s2.pareto3.rows.2.P_dev10|.3f}} | {{heavy:s2.pareto3.rows.2.q05|.2f}}–{{heavy:s2.pareto3.rows.2.q95|.2f}} | {{heavy:s2.pareto2.5.rows.2.P_dev10|.3f}} | {{heavy:s2.pareto2.5.rows.2.q05|.2f}}–{{heavy:s2.pareto2.5.rows.2.q95|.2f}} |

Несмещённость $s^2$ для Exp(1) при $n=10^4$: среднее по повторам {{heavy:s2.exp.rows.2.mean_s2|.4f}} ± {{heavy:s2.exp.rows.2.mean_s2_se|.4f}}. Для Парето ошибка $s^2$ формально не определена ($\operatorname{Var}s^2=\infty$), поэтому указаны квантили. Следствие 9.9 гарантирует сходимость, но при $n=10^4$ дисперсия Pareto(2.5) ещё в {{heavy:s2.pareto2.5.rows.2.P_dev10|pct}} случаев ошибается больше чем на 10%. Медиана при этом ниже единицы: большая часть дисперсии сидит в редких гигантских наблюдениях, которых в типичной выборке нет.

## Равномерная сходимость: теорема Гливенко–Кантелли

> **Теорема 9.10 (Гливенко–Кантелли).** Если $X_i$ н.о.р. с произвольной CDF $F$, то $D_n=\sup_x\lvert F_n(x)-F(x)\rvert\to0$ п.н.

*Доказательство.* *Шаг 1 (фиксированная точка).* Для фиксированного $x$ величины $\mathbf 1\{X_i\le x\}$ н.о.р., ограничены и имеют среднее $F(x)$. По Th. 9.5 $F_n(x)\to F(x)$ п.н. Точно так же $F_n(x-)=\frac1n\sum\mathbf 1\{X_i<x\}\to F(x-)=P(X<x)$ п.н.

*Шаг 2 (сетка).* Зафиксируем $m$ и положим $x_j=\inf\{x:F(x)\ge j/m\}$ при $0<j<m$, $x_0=-\infty$, $x_m=+\infty$. По непрерывности справа $F(x_j)\ge j/m$, а по определению инфимума $F(x_j-)\le j/m$. Значит, $F(x_j-)-F(x_{j-1})\le\frac jm-\frac{j-1}m=\frac1m$.

*Шаг 3 (между узлами).* Пусть $x\in[x_{j-1},x_j)$. По монотонности $F_n$ и $F$
$$F_n(x)-F(x)\le F_n(x_j-)-F(x_{j-1})\le F_n(x_j-)-F(x_j-)+\tfrac1m,$$
$$F_n(x)-F(x)\ge F_n(x_{j-1})-F(x_j-)\ge F_n(x_{j-1})-F(x_{j-1})-\tfrac1m .$$
Поэтому $D_n\le\max_{j}\bigl(\lvert F_n(x_j)-F(x_j)\rvert,\lvert F_n(x_j-)-F(x_j-)\rvert\bigr)+\frac1m$. Максимум берётся по конечному числу точек, и по шагу 1 он стремится к нулю п.н. Значит, $\limsup D_n\le1/m$ п.н. Пересекая события по $m=1,2,\dots$, получаем $D_n\to0$ п.н. $\blacksquare$

Это «закон больших чисел для всего распределения сразу». Из него следует состоятельность любых непрерывных по $F$ характеристик: квантилей в точках строгого возрастания $F$ (гл. 6), долей, усечённых средних.

> **Утверждение 9.11 (свобода от распределения; доказательство — гл. 16).** Если $F$ непрерывна, закон $D_n$ один и тот же для всех $F$ — тот же, что для $U(0,1)$. При этом $\sqrt nD_n\Rightarrow K$, где $K$ — распределение Колмогорова.

> **Утверждение 9.12 (неравенство Дворецкого–Кифера–Вольфовица с константой Массара; без доказательства).** Для любой CDF $F$ и любых $n\ge1$, $\varepsilon>0$
> $$P(D_n>\varepsilon)\le2e^{-2n\varepsilon^2}.$$
> Для непрерывных $F$ — это теорема Массара (1990). Для произвольных $F$ закон $D_n$ стохастически не больше, чем для непрерывных.

Проверка (`check_09_gc.py`). *Свобода от распределения:* для U(0,1), Exp(1) и N(0,1) при $n$ от 10 до $10^4$ (2000 повторов) частота $\{D_n>q_{0.9}(n)\}$, где $q_{0.9}(n)$ — точная квантиль `kstwo`, сверялась с $0.1$. Все эти сверки учтены в сводке (приложение). *DKW:* точная $P(D_n>\varepsilon)$ (`kstwo`) не превышает $2e^{-2n\varepsilon^2}$ ни в одной из {{gc:checked.dkw_bound}} точек сетки. Наибольшее отношение точной вероятности к границе равно {{gc:dkw.max_exact_over_dkw|.3f}}, то есть граница почти точна. Для дискретного Poisson(3) при $n=1000$ частота $\{D_n>0.05\}$ равна {{gc:poisson.rows.2.P_gt_eps|.4f}} при границе {{gc:poisson.rows.2.dkw|.4f}}.

**Табл. 9.6. Объём выборки для $P(D_n>\varepsilon)\le0.05$** (`check_09_gc.py`).

| $\varepsilon$ | по DKW $\lceil\ln(2/\delta)/(2\varepsilon^2)\rceil$ | точно (`kstwo`) | по пределу Колмогорова |
|---|---|---|---|
| 0.05 | {{gc:dkw_sizes.0.n_dkw|grp}} | {{gc:dkw_sizes.0.n_exact|grp}} | {{gc:dkw_sizes.0.n_asympt|grp}} |
| 0.02 | {{gc:dkw_sizes.1.n_dkw|grp}} | {{gc:dkw_sizes.1.n_exact|grp}} | {{gc:dkw_sizes.1.n_asympt|grp}} |
| 0.01 | {{gc:dkw_sizes.2.n_dkw|grp}} | {{gc:dkw_sizes.2.n_exact|grp}} | {{gc:dkw_sizes.2.n_asympt|grp}} |

Чтобы эмпирическая CDF *всюду* была в пределах $\pm0.01$ от истинной с вероятностью 95%, нужно около {{gc:dkw_sizes.2.n_exact|grp}} наблюдений. Это столько же, сколько для одной частоты по Хёффдингу.

Почему граница DKW почти точна, но не точна: при фиксированном $\varepsilon$ и $n\to\infty$ точная вероятность убывает с показателем $\min_pKL(p+\varepsilon\,\Vert\,p)$, а не $2\varepsilon^2$. При $\varepsilon=0.1$ это {{gc:dkw_rate.kl_min|.6f}} против {{gc:dkw_rate.dkw_exponent|.6f}} (неравенство Пинскера). Показатель $-\frac1n\ln P(D_n>0.1)$ растёт от {{gc:dkw_rate.rows.0.rate|.5f}} при $n=1000$ до {{gc:dkw_rate.rows.3.rate|.5f}} при $n=3\cdot10^4$. Поэтому отношение «точно/DKW» при $n=10^4$ упало до {{gc:dkw_rate.ratio_exact_1e4|.2f}}; оценка $e^{-n(\min KL-2\varepsilon^2)}$ даёт {{gc:dkw_rate.ratio_pred_1e4|.2f}} (рис. 9.4 справа).

![](figures/fig04_gc.png)

*Рис. 9.4.* Гливенко–Кантелли. Слева — эмпирические функции распределения для $n=20,200,2000$ и $F=\Phi$. В центре — $\mathbb ED_n$ для трёх распределений по Монте-Карло совпадает с точной кривой `kstwo`: закон $D_n$ не зависит от $F$. Справа — отношение точной $P(D_n>\varepsilon)$ к границе DKW.

## Неасимптотические гарантии: неравенства концентрации

Неравенство Чебышёва использует только дисперсию и даёт полиномиальную оценку $\sigma^2/(n\varepsilon^2)$. Если величины ограничены или у них есть экспоненциальные моменты, вероятность большого отклонения убывает *экспоненциально*.

> **Лемма 9.5 (Хёффдинга).** Пусть $a\le X\le b$, $\mathbb EX=\mu$. Тогда для всех $t\in\mathbb R$
> $$\psi(t)=\ln\mathbb Ee^{t(X-\mu)}\le\frac{t^2(b-a)^2}{8}.$$

*Доказательство.* $X$ ограничена, поэтому $\psi$ определена и бесконечно дифференцируема (дифференцирование под знаком ожидания законно). $\psi(0)=0$, $\psi'(0)=\mathbb E(X-\mu)=0$. Вторая производная:
$$\psi''(t)=\frac{\mathbb E\bigl[(X-\mu)^2e^{t(X-\mu)}\bigr]}{\mathbb Ee^{t(X-\mu)}}-\Bigl(\frac{\mathbb E\bigl[(X-\mu)e^{t(X-\mu)}\bigr]}{\mathbb Ee^{t(X-\mu)}}\Bigr)^2 .$$
Это дисперсия величины $X$ при «наклонённом» законе $dQ_t=\frac{e^{t(X-\mu)}}{\mathbb Ee^{t(X-\mu)}}dP$. При $Q_t$ величина $X$ по-прежнему лежит в $[a,b]$. Для любой такой величины $\operatorname{Var}X\le\mathbb E\bigl(X-\frac{a+b}2\bigr)^2\le\bigl(\frac{b-a}2\bigr)^2$: дисперсия — минимум среднеквадратичного отклонения от константы. По формуле Тейлора с остатком в форме Лагранжа $\psi(t)=\psi(0)+\psi'(0)t+\frac12\psi''(\xi)t^2\le\frac{t^2}2\cdot\frac{(b-a)^2}4$. $\blacksquare$

Проверка (`check_09_theory.py`): $\psi(t)\le t^2(b-a)^2/8$ и $\operatorname{Var}_{Q_t}X\le(b-a)^2/4$ на сетке из {{theory:hoeffding_lemma.t_grid.2}} значений $t\in[-20,20]$ для {{theory:hoeffding_lemma.n_dists}} законов на $[0,1]$ (99 бернуллиевских и 500 случайных дискретных). Нарушений нет. Наибольшее отношение $\psi(t)/(t^2/8)$ равно {{theory:hoeffding_lemma.max_ratio|.5f}} (при $t\to0$ у законов с дисперсией, близкой к $1/4$: там $\psi(t)/(t^2/8)\to4\sigma^2$): константу $1/8$ уменьшить нельзя.

> **Теорема 9.13 (неравенство Хёффдинга).** Пусть $X_1,\dots,X_n$ независимы, $a_i\le X_i\le b_i$. Тогда для $\varepsilon>0$
> $$P\Bigl(\bar X_n-\mathbb E\bar X_n\ge\varepsilon\Bigr)\le\exp\Bigl(-\frac{2n^2\varepsilon^2}{\sum_i(b_i-a_i)^2}\Bigr).$$
> При $a_i=a$, $b_i=b$: $P(\lvert\bar X_n-\mu\rvert\ge\varepsilon)\le2\exp\bigl(-2n\varepsilon^2/(b-a)^2\bigr)$.

*Доказательство.* Пусть $Y=S_n-\mathbb ES_n$. По Лемме 9.1 при $t>0$ и независимости
$$P(Y\ge n\varepsilon)\le e^{-tn\varepsilon}\prod_{i=1}^n\mathbb Ee^{t(X_i-\mathbb EX_i)}\le\exp\Bigl(-tn\varepsilon+\frac{t^2}8\sum_i(b_i-a_i)^2\Bigr)$$
(Лемма 9.5 для каждого множителя). Показатель — квадратичная функция $t$. Минимум достигается при $t=4n\varepsilon/\sum(b_i-a_i)^2$ и равен $-2n^2\varepsilon^2/\sum(b_i-a_i)^2$. Нижний хвост — то же для $-X_i$; двусторонняя оценка — сумма двух. $\blacksquare$

> **Теорема 9.14 (граница Чернова).** Пусть $X_i$ н.о.р., $M(t)=\mathbb Ee^{tX}<\infty$ при $\lvert t\rvert<t_0$. Тогда при $x>\mu$
> $$P(\bar X_n\ge x)\le e^{-nI(x)},\qquad I(x)=\sup_{t\ge0}\bigl(tx-\Lambda(t)\bigr)$$
> (при $x>\mu$ супремум по $t\ge0$ совпадает с супремумом по всем $t$ из Опр. 9.8). Примеры: Bern($p$): $I(x)=x\ln\frac xp+(1-x)\ln\frac{1-x}{1-p}=KL(x\Vert p)$; Exp(1): $I(x)=x-1-\ln x$; N($\mu,\sigma^2$): $I(x)=(x-\mu)^2/(2\sigma^2)$.

*Доказательство.* По Лемме 9.1 и независимости при $t\ge0$: $P(S_n\ge nx)\le e^{-tnx}M(t)^n=e^{-n(tx-\Lambda(t))}$. Берём инфимум правой части по $t$. При $t<0$ и $x>\mu$ имеем $tx-\Lambda(t)\le tx-t\mu<0$, так как $\Lambda(t)\ge t\mu$ по неравенству Йенсена. Значит, отрицательные $t$ супремум не увеличивают.
*Примеры.* Бернулли: $\Lambda(t)=\ln(1-p+pe^t)$. Условие $\frac d{dt}(tx-\Lambda)=0$ даёт $\frac{pe^t}{1-p+pe^t}=x$, то есть $e^t=\frac{x(1-p)}{p(1-x)}$, и подстановка даёт $KL(x\Vert p)$. Экспонента: $\Lambda(t)=-\ln(1-t)$ при $t<1$, $t^*=1-1/x$, $I=x-1-\ln x$. Нормальное: $\Lambda(t)=\mu t+\sigma^2t^2/2$, $t^*=(x-\mu)/\sigma^2$. $\blacksquare$

> **Утверждение 9.15 (теорема Крамера и уточнение Бахадура–Рао; без доказательства).** В условиях Th. 9.14 при $x>\mu$ и $I(x)<\infty$
> $$-\frac1n\ln P(\bar X_n\ge x)\to I(x).$$
> Если закон $X$ нерешётчатый, то $P(\bar X_n\ge x)\sim\frac{e^{-nI(x)}}{t^*\sigma_{t^*}\sqrt{2\pi n}}$, где $t^*$ — точка супремума, а $\sigma^2_{t^*}=\Lambda''(t^*)$. Для решётчатого закона с шагом $1$ множитель $t^*$ заменяется на $1-e^{-t^*}$, а порог $x$ — на ближайшую точку решётки.

Иначе говоря, граница Чернова верна в показателе экспоненты, но теряет множитель порядка $\sqrt n$.

> **Утверждение 9.16 (неравенство Бернштейна; без доказательства).** Если $X_i$ н.о.р., $\lvert X-\mu\rvert\le M$, $\operatorname{Var}X=\sigma^2$, то
> $$P(\lvert\bar X_n-\mu\rvert\ge\varepsilon)\le2\exp\Bigl(-\frac{n\varepsilon^2}{2\sigma^2+2M\varepsilon/3}\Bigr).$$
> При малых $\varepsilon$ показатель $\approx n\varepsilon^2/(2\sigma^2)$, как в ЦПТ. Хёффдинг же заменяет $\sigma^2$ на худшее значение $(b-a)^2/4$.

> **Утверждение 9.17 (равномерная по времени гарантия).** В условиях Th. 9.13 с $a_i=a$, $b_i=b$
> $$P\Bigl(\exists\,m\ge N:\ \lvert\bar X_m-\mu\rvert\ge\varepsilon\Bigr)\le\sum_{j\ge0}2\exp\Bigl(-\frac{2^{j}N\varepsilon^2}{(b-a)^2}\Bigr).$$

*Доказательство (с опорой на неравенство Дуба, гл. 26).* Разобьём моменты $m\ge N$ на блоки $[2^jN,2^{j+1}N)$. Внутри блока $\lvert\bar X_m-\mu\rvert\ge\varepsilon$ влечёт $\lvert S_m-m\mu\rvert\ge2^jN\varepsilon$. Процесс $e^{t(S_m-m\mu)}$ — неотрицательный субмартингал, и по максимальному неравенству Дуба $P(\max_{m\le L}(S_m-m\mu)\ge c)\le e^{-tc}\mathbb Ee^{t(S_L-L\mu)}$. Это та же граница, что в Th. 9.13 для одного момента $L$. С $L=2^{j+1}N$ и $c=2^jN\varepsilon$ оптимизация по $t$ даёт $\exp\bigl(-2c^2/(L(b-a)^2)\bigr)=\exp\bigl(-2^jN\varepsilon^2/(b-a)^2\bigr)$ для каждой стороны. Суммируем по $j$. $\blacksquare$

Неравенство Дуба здесь приведено без доказательства; численная проверка — табл. 9.3 (граница выше частоты Монте-Карло во всех строках).

**Табл. 9.7. Точная $P(\lvert\bar X_n-p\rvert\ge\varepsilon)$ для Bernoulli против границ** (`check_09_bounds.py`; точные пороги — целочисленно; ЦПТ — приближение, не граница).

| $p$, $\varepsilon$ | $n$ | точно | Чебышёв | Хёффдинг | Бернштейн | Чернов (KL) | ЦПТ |
|---|---|---|---|---|---|---|---|
| 1/2, 0.05 | 100 | {{bounds:bern_bounds.1/2.rows.2.exact|.4f}} | {{bounds:bern_bounds.1/2.rows.2.chebyshev|.3f}} | {{bounds:bern_bounds.1/2.rows.2.hoeffding|.3f}} | {{bounds:bern_bounds.1/2.rows.2.bernstein|.3f}} | {{bounds:bern_bounds.1/2.rows.2.chernoff|.3f}} | {{bounds:bern_bounds.1/2.rows.2.clt|.4f}} |
| 1/2, 0.05 | 1000 | {{bounds:bern_bounds.1/2.rows.4.exact|sci}} | {{bounds:bern_bounds.1/2.rows.4.chebyshev|.3f}} | {{bounds:bern_bounds.1/2.rows.4.hoeffding|sci}} | {{bounds:bern_bounds.1/2.rows.4.bernstein|sci}} | {{bounds:bern_bounds.1/2.rows.4.chernoff|sci}} | {{bounds:bern_bounds.1/2.rows.4.clt|sci}} |
| 1/2, 0.05 | $10^4$ | {{bounds:bern_bounds.1/2.rows.6.exact|sci}} | {{bounds:bern_bounds.1/2.rows.6.chebyshev|.4f}} | {{bounds:bern_bounds.1/2.rows.6.hoeffding|sci}} | {{bounds:bern_bounds.1/2.rows.6.bernstein|sci}} | {{bounds:bern_bounds.1/2.rows.6.chernoff|sci}} | {{bounds:bern_bounds.1/2.rows.6.clt|sci}} |
| 1/6, 0.05 | 1000 | {{bounds:bern_bounds.1/6.rows.4.exact|sci}} | {{bounds:bern_bounds.1/6.rows.4.chebyshev|.3f}} | {{bounds:bern_bounds.1/6.rows.4.hoeffding|sci}} | {{bounds:bern_bounds.1/6.rows.4.bernstein|sci}} | {{bounds:bern_bounds.1/6.rows.4.chernoff|sci}} | {{bounds:bern_bounds.1/6.rows.4.clt|sci}} |
| 1/100, 0.01 | 1000 | {{bounds:bern_bounds.1/100.rows.4.exact|.4f}} | {{bounds:bern_bounds.1/100.rows.4.chebyshev|.3f}} | {{bounds:bern_bounds.1/100.rows.4.hoeffding|.3f}} | {{bounds:bern_bounds.1/100.rows.4.bernstein|.4f}} | {{bounds:bern_bounds.1/100.rows.4.chernoff|.4f}} | {{bounds:bern_bounds.1/100.rows.4.clt|.4f}} |
| 1/100, 0.01 | $10^4$ | {{bounds:bern_bounds.1/100.rows.6.exact|sci}} | {{bounds:bern_bounds.1/100.rows.6.chebyshev|.4f}} | {{bounds:bern_bounds.1/100.rows.6.hoeffding|.3f}} | {{bounds:bern_bounds.1/100.rows.6.bernstein|sci}} | {{bounds:bern_bounds.1/100.rows.6.chernoff|sci}} | {{bounds:bern_bounds.1/100.rows.6.clt|sci}} |

Все {{bounds:total_checked}} проверок скрипта пройдены: четыре границы выше точного значения при всех $p$ и $n$ из сетки, Чернов всегда не хуже Хёффдинга. Выводы:

- **(1)** При $p=1/2$ Хёффдинг, Бернштейн и Чернов близки. Дисперсия $1/4$ максимальна, и Хёффдинг ничего не теряет на замене $\sigma^2$ на $(b-a)^2/4$.
- **(2)** Для редкого события $p=1/100$ Хёффдинг при $n=10^4$ всё ещё даёт {{bounds:bern_bounds.1/100.rows.6.hoeffding|.3f}} — он «не знает», что дисперсия $p(1-p)$ много меньше худшего значения $1/4$. Бернштейн учитывает $\sigma^2$ и даёт {{bounds:bern_bounds.1/100.rows.6.bernstein|sci}}.
- **(3)** ЦПТ — приближение, а не граница. В далёком хвосте оно может ошибаться в разы в любую сторону.

![](figures/fig05_bounds.png)

*Рис. 9.5.* Точная вероятность отклонения частоты против неравенств концентрации: $p=1/2$ (слева) и редкое событие $p=1/100$ (в центре; линия Хёффдинга обрезана на 1). Справа — объём выборки $n(\varepsilon,\delta)$ при $p=1/2$: точно, по ЦПТ, Хёффдингу и Чебышёву.

**Табл. 9.8. Функция скорости: $-\frac1n\ln P(\bar X_n\ge x)$ сходится к $I(x)$** (`check_09_bounds.py`; точные хвосты: бином, гамма через пуассоновскую сумму в логарифмах, нормальный $\log\Phi$).

| $n$ | Bern(1/2), $x=0.6$ | Exp(1), $x=1.5$ | Бахадур–Рао, Exp | N(0,1), $x=0.5$ | Бахадур–Рао, N |
|---|---|---|---|---|---|
| 10 | {{bounds:cramer.bern.rows.0.rate|.5f}} | {{bounds:cramer.exp.rows.0.rate|.5f}} | {{bounds:cramer.exp.rows.0.br_ratio|.4f}} | {{bounds:cramer.norm.rows.0.rate|.5f}} | {{bounds:cramer.norm.rows.0.br_ratio|.4f}} |
| 100 | {{bounds:cramer.bern.rows.2.rate|.5f}} | {{bounds:cramer.exp.rows.2.rate|.5f}} | {{bounds:cramer.exp.rows.2.br_ratio|.4f}} | {{bounds:cramer.norm.rows.2.rate|.5f}} | {{bounds:cramer.norm.rows.2.br_ratio|.4f}} |
| 1000 | {{bounds:cramer.bern.rows.4.rate|.5f}} | {{bounds:cramer.exp.rows.4.rate|.5f}} | {{bounds:cramer.exp.rows.4.br_ratio|.4f}} | {{bounds:cramer.norm.rows.4.rate|.5f}} | {{bounds:cramer.norm.rows.4.br_ratio|.4f}} |
| $10^4$ | {{bounds:cramer.bern.rows.6.rate|.5f}} | {{bounds:cramer.exp.rows.6.rate|.5f}} | {{bounds:cramer.exp.rows.6.br_ratio|.4f}} | {{bounds:cramer.norm.rows.6.rate|.5f}} | {{bounds:cramer.norm.rows.6.br_ratio|.4f}} |
| $I(x)$ | {{bounds:cramer.bern.I|.5f}} | {{bounds:cramer.exp.I|.5f}} | — | {{bounds:cramer.norm.I|.5f}} | — |

В столбцах «Бахадур–Рао» — отношение точной вероятности к асимптотике из Утв. 9.15; оно стремится к 1. Скорость $-\frac1n\ln P$ всегда не меньше $I(x)$ (это граница Чернова) и приближается к ней сверху. При $n=10^4$ отставание составляет {{bounds:cramer.bern.rel_gap_last|pct}}, {{bounds:cramer.exp.rel_gap_last|pct}} и {{bounds:cramer.norm.rel_gap_last|pct}}. Оно убывает как $\frac{\ln n}{2n}$ — это и есть потерянный множитель $\sqrt n$.

![](figures/fig06_cramer.png)

*Рис. 9.6.* Большие уклонения. Слева — функции скорости трёх законов. В центре — $-\frac1n\ln P(\bar X_n\ge x)$, делённое на $I(x)$, стремится к 1. Справа — рулетка (пример 9.2): отношение приближений к точной вероятности того, что игрок в плюсе; Чернов теряет множитель $\sqrt n$, Бахадур–Рао точен.

## Зависимые наблюдения и эргодичность

Th. 9.2 даёт ЗБЧ для любого стационарного ряда с затухающей автоковариацией. Это *эргодичность по среднему* (Опр. 9.7). Для AR(1) с $\varphi=0.9$ точная дисперсия среднего $\operatorname{Var}\bar X_n=\frac{\gamma(0)}{n^2}\sum_{\lvert h\rvert<n}(n-\lvert h\rvert)\varphi^{\lvert h\rvert}$ асимптотически в {{ergodic:ar1.ratio_lr_g0|.0f}} раз больше, чем для независимых данных той же дисперсии (Опр. 8.6, Th. 8.10). Сходимость есть, но эффективный объём выборки в {{ergodic:ar1.ratio_lr_g0|.0f}} раз меньше (табл. 9.17).

> **Утверждение 9.18 (неэргодический ряд).** Пусть $X_t=Z+\varepsilon_t$, где $Z\sim N(0,1)$ не зависит от н.о.р. $\varepsilon_t\sim N(0,1)$. Ряд стационарен, $\mathbb EX_t=0$, но $\bar X_n\to Z$ п.н., а не к $0$, и
> $$P(\lvert\bar X_n\rvert>c)=2\bar\Phi\Bigl(\frac c{\sqrt{1+1/n}}\Bigr)\xrightarrow[n\to\infty]{}2\bar\Phi(c)>0 .$$

*Доказательство.* $\bar X_n=Z+\bar\varepsilon_n$, где $\bar\varepsilon_n\to0$ п.н. по Th. 9.5. Сумма независимых нормальных нормальна (Th. 7.4): $\bar X_n\sim N(0,1+1/n)$. Здесь $\operatorname{Cov}(X_s,X_t)=1$ при всех $s\ne t$, и условие Th. 9.2 нарушено. $\blacksquare$

*Случайное блуждание* $X_t=\varepsilon_1+\dots+\varepsilon_t$ нестационарно. Его среднее $\bar X_n=\frac1n\sum_{k=1}^n(n-k+1)\varepsilon_k$ имеет дисперсию $\frac1{n^2}\sum_{j=1}^nj^2=\frac{(n+1)(2n+1)}{6n}\to\infty$: оно не сходится вообще.

> **Утверждение 9.19 (эргодическая теорема Биркгофа; без доказательства, гл. 26).** Пусть $f$ сохраняет вероятностную меру $\pi$ и эргодична относительно неё (инвариантные множества имеют меру $0$ или $1$). Тогда для любой $g$ с $\int\lvert g\rvert d\pi<\infty$ при $\pi$-почти всех начальных точках $x_0$
> $$\frac1n\sum_{t=0}^{n-1}g\bigl(f^t(x_0)\bigr)\to\int g\,d\pi .$$

Для логистического отображения $f(x)=4x(1-x)$ инвариантная мера — арксинус с плотностью $\frac1{\pi\sqrt{x(1-x)}}$ (гл. 7). Эргодичность следует из сопряжения $x=\sin^2(\pi\theta)$ с удвоением $\theta\mapsto2\theta\bmod1$ (Утв. 4.12): удвоение — сдвиг двоичных цифр $\theta$, а цифры равномерного $\theta$ — н.о.р. Bern(1/2). Для двух функций ЗБЧ доказывается без Биркгофа, через Th. 9.2. Если $x_0$ распределено по арксинусу, то по Утв. 7.16 ковариации $x_t$ равны нулю при сдвиге $\ge1$, а ковариации $x_t^2$ — при сдвиге $\ge2$. Отсюда $\operatorname{Var}\bigl(\frac1n\sum x_t\bigr)=\frac1{8n}$ и (формула Грина–Кубо, конечная сумма) $n\operatorname{Var}\bigl(\frac1n\sum x_t^2\bigr)\to C_0+2C_1$, где $C_0=\operatorname{Var}x_0^2={{ergodic:logistic.C0_x2|frac}}$ и $C_1=\operatorname{Cov}(x_0^2,x_1^2)={{ergodic:logistic.C1_x2|frac}}$. Итого ${{ergodic:logistic.gk_x2|frac}}$ (точная арифметика в `check_09_ergodic.py`).

**Почему «почти всех» существенно.** Точка $x=3/4=\sin^2(\pi/3)$ неподвижна, и среднее по её орбите равно $3/4$, а не $1/2$. Цикл $\{(5-\sqrt5)/8,(5+\sqrt5)/8\}$ (это $\theta=1/5\to2/5\to4/5\to3/5$) даёт среднее $5/8$. Такие точки образуют множество меры нуль, но их бесконечно много. Хуже того, в арифметике с плавающей точкой *удвоение* $\theta\mapsto2\theta\bmod1$ сбрасывает младший бит. Любое число из `random()` (вида $k\cdot2^{-53}$) обращается в $0$ не позже чем за 53 шага; у {{ergodic:atypical.float_doubling_max_steps}} — максимум по $10^4$ стартам, медиана {{ergodic:atypical.float_doubling_median_steps|.0f}}. Поэтому в `check_09_ergodic.py` орбиты строятся *точно*: $\theta$ хранится как 53-битное целое, и на каждом шаге в младший разряд дописывается новый случайный бит. Это эквивалентно равномерному вещественному $\theta_0$, все цифры которого раскрываются по мере надобности.

**Табл. 9.9. Средние Биркгофа логистического отображения** (`check_09_ergodic.py`; 2000 точных орбит длины $10^4$).

| $g(x)$ | $\int g\,d\pi$ | среднее по орбитам ± SE | min–max по орбитам | $n\operatorname{Var}$ среднего: MC | точно |
|---|---|---|---|---|---|
| $x$ | 1/2 | {{ergodic:logistic.stats.x.mc_mean|.5f}} ± {{ergodic:logistic.stats.x.mc_mean_se|.5f}} | {{ergodic:logistic.stats.x.min_avg|.4f}}–{{ergodic:logistic.stats.x.max_avg|.4f}} | {{ergodic:logistic.stats.x.nvar_mc|.4f}} | {{ergodic:logistic.stats.x.nvar_exact|.4f}} |
| $x^2$ | 3/8 | {{ergodic:logistic.stats.x2.mc_mean|.5f}} ± {{ergodic:logistic.stats.x2.mc_mean_se|.5f}} | {{ergodic:logistic.stats.x2.min_avg|.4f}}–{{ergodic:logistic.stats.x2.max_avg|.4f}} | {{ergodic:logistic.stats.x2.nvar_mc|.4f}} | {{ergodic:logistic.stats.x2.nvar_exact|.4f}} |
| $\mathbf 1\{x<0.1\}$ | $\frac2\pi\arcsin\sqrt{0.1}={{ergodic:logistic.stats.ind.mean|.5f}}$ | {{ergodic:logistic.stats.ind.mc_mean|.5f}} ± {{ergodic:logistic.stats.ind.mc_mean_se|.5f}} | {{ergodic:logistic.stats.ind.min_avg|.4f}}–{{ergodic:logistic.stats.ind.max_avg|.4f}} | {{ergodic:logistic.stats.ind.nvar_mc|.3f}} | (не проверено вычислительно; см. отчёт) |
| $\ln\lvert f'(x)\rvert$ | $\ln2={{ergodic:logistic.stats.lyap.mean|.6f}}$ | {{ergodic:logistic.stats.lyap.mc_mean|.6f}} ± {{ergodic:logistic.stats.lyap.mc_mean_se|.6f}} | {{ergodic:logistic.stats.lyap.min_avg|.4f}}–{{ergodic:logistic.stats.lyap.max_avg|.4f}} | $n^2\operatorname{Var}$: {{ergodic:logistic.stats.lyap.n2var_mc|.3f}} | $\pi^2/6={{ergodic:logistic.stats.lyap.n2var_exact|.3f}}$ |

Точное значение для $x^2$ при конечном $n$ равно $C_0+2C_1(1-\frac1n)$. Последняя строка — *кограница* (ср. Th. 8.12): $\ln\lvert f'(x)\rvert=\ln4+\ln\lvert\cos2\pi\theta\rvert$ и $\sin4\pi\theta=2\sin2\pi\theta\cos2\pi\theta$, поэтому сумма телескопируется:
$$\sum_{t<n}\ln\lvert f'(x_t)\rvert=n\ln2+\ln\lvert\sin2\pi\theta_n\rvert-\ln\lvert\sin2\pi\theta_0\rvert .$$
При $n\ge53$ величины $\theta_n$ и $\theta_0$ независимы, $\operatorname{Var}\ln\lvert\sin\pi U\rvert=\pi^2/12$ (проверено квадратурой). Поэтому дисперсия среднего равна $\frac{\pi^2}{6n^2}$, а не $c/n$: среднее сходится со скоростью $1/n$. Отношение MC к теории — {{ergodic:logistic.stats.lyap.n2var_ratio|.3f}}. В float64 средние логистического отображения по $10^5$ шагам от пяти случайных стартов отличаются от $1/2$ не более чем на {{ergodic:atypical.float_logistic_max_dev|.4f}}. Это согласуется с «теневыми» орбитами, но здесь не доказывается (не проверено вычислительно; см. отчёт).

![](figures/fig07_ergodic.png)

*Рис. 9.7.* Эргодичность. Слева — бегущие средние AR(1) с $\varphi=0.9$: полоса $\pm2$sd (точная) шире полосы для независимых данных той же дисперсии, но сужается. В центре — вероятность отклонения среднего: у неэргодического ряда $Z+\varepsilon_t$ она не убывает, у случайного блуждания растёт, у AR(1) убывает, но гораздо медленнее, чем у независимых данных. Справа — средние по времени $x_t$ на четырёх точных орбитах логистического отображения и нетипичные значения $3/4$ и $5/8$.

# 9.5 Рабочие формулы

**Табл. 9.10. Объём выборки для $(\varepsilon,\delta)$-гарантии** (Опр. 9.5; числа при $p=1/2$ — `check_09_bounds.py`).

| Метод | Формула $n(\varepsilon,\delta)$ | Требования | $\varepsilon=\delta=0.05$ | $\varepsilon=0.01$, $\delta=0.05$ | $\varepsilon=\delta=0.01$ |
|---|---|---|---|---|---|
| Чебышёв (Th. 9.1) | $\dfrac{\sigma^2}{\varepsilon^2\delta}$ | $\sigma^2<\infty$, известна граница | {{bounds:sample_sizes.rows.0.n_chebyshev|grp}} | {{bounds:sample_sizes.rows.1.n_chebyshev|grp}} | {{bounds:sample_sizes.rows.2.n_chebyshev|grp}} |
| Хёффдинг (Th. 9.13) | $\dfrac{(b-a)^2\ln(2/\delta)}{2\varepsilon^2}$ | $X\in[a,b]$, независимость | {{bounds:sample_sizes.rows.0.n_hoeffding|grp}} | {{bounds:sample_sizes.rows.1.n_hoeffding|grp}} | {{bounds:sample_sizes.rows.2.n_hoeffding|grp}} |
| ЦПТ (приближение) | $\dfrac{z_{1-\delta/2}^2\sigma^2}{\varepsilon^2}$ | $n$ велико, не хвосты | {{bounds:sample_sizes.rows.0.n_clt|grp}} | {{bounds:sample_sizes.rows.1.n_clt|grp}} | {{bounds:sample_sizes.rows.2.n_clt|grp}} |
| точно (бином) | наименьшее $n_0$: $P\le\delta$ при всех $n\ge n_0$ | — | {{bounds:sample_sizes.rows.0.n_exact|grp}} | {{bounds:sample_sizes.rows.1.n_exact|grp}} | {{bounds:sample_sizes.rows.2.n_exact|grp}} |

Остальные рабочие формулы:

- **Бернштейн:** $n\ge\dfrac{2(\sigma^2+M\varepsilon/3)\ln(2/\delta)}{\varepsilon^2}$ при $\lvert X-\mu\rvert\le M$. Выгоден, когда $\sigma^2\ll(b-a)^2/4$ (редкие события).
- **DKW (вся CDF сразу):** $n\ge\dfrac{\ln(2/\delta)}{2\varepsilon^2}$ даёт $P(\sup_x\lvert F_n-F\rvert>\varepsilon)\le\delta$ для любой $F$.
- **$K$ величин одновременно** (union bound): замените $\delta$ на $\delta/K$, то есть $\ln(2/\delta)\to\ln(2K/\delta)$. Цена растёт лишь логарифмически по $K$.
- **Гарантия для всех $m\ge N$:** Утв. 9.17; при $(b-a)=1$ достаточно $N\varepsilon^2\ge\ln(4/\delta)$ (первый член суммы $\le\delta/2$, остальные убывают быстрее геометрической прогрессии со знаменателем $\frac12$, если $N\varepsilon^2\ge\ln2$).
- **Зависимые данные (AR(1)):** умножьте $n$ на $(1+\varphi)/(1-\varphi)$; в общем случае — на $\sigma^2_{LR}/\gamma(0)$ (Опр. 8.6).
- **Чернов для хвостов:** $P(\bar X_n\ge x)\le e^{-nI(x)}$; асимптотика $\approx e^{-nI(x)}/(t^*\sigma_{t^*}\sqrt{2\pi n})$.

## Границы применимости

**Табл. 9.11. Когда какая формула законна.**

| Ситуация | Что работает | Что ломается |
|---|---|---|
| н.о.р., $\mathbb E\lvert X\rvert<\infty$ | ЗБЧ (Th. 9.3, Утв. 9.6) | скорость не гарантирована: при $\operatorname{Var}=\infty$ убывание степенное (табл. 9.4) |
| $\operatorname{Var}X<\infty$ | Чебышёв | экспоненциальных гарантий нет без ограниченности или моментов $\mathbb Ee^{tX}$ |
| $X$ ограничена | Хёффдинг, Бернштейн, Чернов | границу $[a,b]$ нужно знать заранее; «эмпирический максимум» — не граница |
| $\mathbb E\lvert X\rvert=\infty$ | ничего: $\bar X_n$ не сходится (Th. 9.7) | среднее, $s^2$, $t$-интервал; используйте медиану, квантили, усечённые средние |
| зависимые наблюдения | Th. 9.2 при затухающих ковариациях | Хёффдинг для н.о.р.; нужен эффективный объём выборки |
| неэргодический ряд | ничего: среднее по времени $\ne$ среднему по ансамблю | всё, что опирается на одну траекторию |
| выбор лучшего из $K$ по тем же данным | union bound | наивная оценка качества лучшей модели смещена вверх (пример 9.3) |
| детерминированная динамика | Биркгоф для почти всех $x_0$ | орбиты в float могут быть нетипичными (удвоение → 0) |

# 9.6 Разобранные примеры

## Пример 9.1 (канонический): сколько раз бросать кость

*Задача.* Оценить вероятность шестёрки $p=1/6$ частотой $\nu_n$ так, чтобы $P(\lvert\nu_n-p\rvert\ge0.01)\le0.05$.

*Решение.* $\sigma^2=p(1-p)=5/36$. Чебышёв: $n=\frac{5/36}{10^{-4}\cdot0.05}$, то есть {{examples:die.n_chebyshev|grp}}. Хёффдинг не знает $\sigma^2$ и даёт {{examples:die.n_hoeffding|grp}}. Бернштейн с $M=5/6$ — {{examples:die.n_bernstein|grp}}. ЦПТ — {{examples:die.n_clt|grp}}. Точный ответ (скрипт перебирает все $n$ до границы Хёффдинга с целочисленными порогами $\lceil n(p+\varepsilon)\rceil$, $\lfloor n(p-\varepsilon)\rfloor$) — {{examples:die.n_exact|grp}} бросков; при нём $P={{examples:die.P_at_exact|.4f}}$.

**Табл. 9.12. Пример 9.1: объём выборки для частоты шестёрок** (`check_09_examples.py`).

| Метод | Чебышёв | Хёффдинг | Бернштейн | ЦПТ | точно |
|---|---|---|---|---|---|
| $n$ | {{examples:die.n_chebyshev|grp}} | {{examples:die.n_hoeffding|grp}} | {{examples:die.n_bernstein|grp}} | {{examples:die.n_clt|grp}} | {{examples:die.n_exact|grp}} |

Здесь ЦПТ даже немного *занижает* ответ: в решётчатом случае вероятность скачет с $n$, и точный объём — момент, после которого она *навсегда* ниже $\delta$. Моделирование $10^5$ бросков: частота шестёрок {{examples:die.freq_final.p_hat|.5f}}, 95%-й CI Клоппера–Пирсона [{{examples:die.freq_final.ci_lo|.4f}}; {{examples:die.freq_final.ci_hi|.4f}}] содержит $1/6$. Частота после 60, 600, 6000 бросков: {{examples:die.freq_at.60|.3f}}, {{examples:die.freq_at.600|.3f}}, {{examples:die.freq_at.6000|.4f}} (рис. 9.8 справа).

## Пример 9.2 (реальная жизнь): «закон средних» игрока и прибыль казино

**Заблуждение игрока.** «Орёл выпадал слишком часто — теперь должна пойти решка, ведь по закону больших чисел всё выровняется». ЗБЧ утверждает, что сходится *доля* $S_n/n\to\frac12$. Он ничего не говорит о *разности* $S_n-n/2$. Её типичная величина растёт как $\sqrt n$. Точный расчёт по биномиальному закону:

**Табл. 9.13. «Выравнивание» доли не выравнивает счёт** (`check_09_examples.py`, точно).

| $n$ | $\mathbb E\lvert S_n-n/2\rvert$ | $\sqrt{n/(2\pi)}$ | $\mathbb E\lvert S_n/n-1/2\rvert$ | $P(\text{ничья при }n=2m)$ | $1/\sqrt{\pi m}$ |
|---|---|---|---|---|---|
| 10 | {{examples:gambler.abs_dev.0.E_abs_dev|.3f}} | {{examples:gambler.abs_dev.0.asym|.3f}} | {{examples:gambler.abs_dev.0.E_abs_freq_dev|.4f}} | {{examples:gambler.ties.0.P_tie|.4f}} | {{examples:gambler.ties.0.asym|.4f}} |
| 100 | {{examples:gambler.abs_dev.1.E_abs_dev|.3f}} | {{examples:gambler.abs_dev.1.asym|.3f}} | {{examples:gambler.abs_dev.1.E_abs_freq_dev|.4f}} | {{examples:gambler.ties.1.P_tie|.4f}} | {{examples:gambler.ties.1.asym|.4f}} |
| 1000 | {{examples:gambler.abs_dev.2.E_abs_dev|.2f}} | {{examples:gambler.abs_dev.2.asym|.2f}} | {{examples:gambler.abs_dev.2.E_abs_freq_dev|.5f}} | {{examples:gambler.ties.2.P_tie|.5f}} | {{examples:gambler.ties.2.asym|.5f}} |
| $10^4$ | {{examples:gambler.abs_dev.3.E_abs_dev|.2f}} | {{examples:gambler.abs_dev.3.asym|.2f}} | {{examples:gambler.abs_dev.3.E_abs_freq_dev|.5f}} | {{examples:gambler.ties.3.P_tie|.6f}} | {{examples:gambler.ties.3.asym|.6f}} |
| $10^6$ | {{examples:gambler.abs_dev.5.E_abs_dev|.1f}} | {{examples:gambler.abs_dev.5.asym|.1f}} | {{examples:gambler.abs_dev.5.E_abs_freq_dev|.6f}} | — | — |

Доля выравнивается, потому что отклонение $\sim\sqrt n$ делится на $n$, а не потому, что монета что-то «компенсирует». Монета не помнит прошлого. Частота орла сразу после трёх орлов подряд в $10^6$ бросках равна {{examples:after_hhh.p_hat|.4f}} (по {{examples:after_hhh.n|grp}} таким случаям; 95%-й CI [{{examples:after_hhh.ci_lo|.4f}}; {{examples:after_hhh.ci_hi|.4f}}]).

*Закон арксинуса.* Доля времени, когда орлов больше, чем решек, не концентрируется около $1/2$, вопреки интуиции «ЗБЧ». При $2m$ шагах её закон дискретный: $P(\text{доля}=\frac{2j}{2m})=u_{2j}u_{2m-2j}$, где $u_{2k}=\binom{2k}k4^{-k}$ (Чжун–Феллер; скрипт проверил, что вероятности в сумме дают ровно $1$). При $2m=1000$ вероятность того, что орёл лидирует не более 10% времени, равна {{examples:arcsine.probs.le10.exact|.4f}} (точно; предел-арксинус {{examples:arcsine.probs.le10.arcsine|.4f}}; MC {{examples:arcsine.probs.le10.mc.p_hat|.4f}}). Вероятность того, что доля лидерства между 40% и 60%, — всего {{examples:arcsine.probs.mid.exact|.4f}} (MC {{examples:arcsine.probs.mid.mc.p_hat|.4f}}).

**Казино.** Ставка 1 на красное в европейской рулетке выигрывает с вероятностью $18/37$. Игрок в плюсе после $n$ (чётного) ставок, если число выигрышей $W\ge n/2+1$. Гл. 8 (пример 8.2) показала, что ЦПТ хорошо описывает центр, но о хвосте $10^{-160}$ говорит лишь «по порядку». Теория больших уклонений отвечает точно: $I(1/2)=KL(\tfrac12\Vert\tfrac{18}{37})={{examples:casino.I_half|.6f}}$.

**Табл. 9.14. Пример 9.2: вероятность того, что игрок в плюсе** (`check_09_examples.py`; точно — `binom.logsf`).

| $n$ | $\log_{10}P$ точно | Чернов / точно | ЦПТ / точно | Бахадур–Рао / точно | $-\frac1n\ln P$ |
|---|---|---|---|---|---|
| 100 | {{examples:casino.rows.0.log10_exact|.3f}} | {{examples:casino.rows.0.chern_ratio|.2f}} | {{examples:casino.rows.0.clt_ratio|.4f}} | {{examples:casino.rows.0.br_ratio|.3f}} | {{examples:casino.rows.0.rate|.6f}} |
| 1000 | {{examples:casino.rows.1.log10_exact|.3f}} | {{examples:casino.rows.1.chern_ratio|.2f}} | {{examples:casino.rows.1.clt_ratio|.4f}} | {{examples:casino.rows.1.br_ratio|.3f}} | {{examples:casino.rows.1.rate|.6f}} |
| $10^4$ | {{examples:casino.rows.2.log10_exact|.3f}} | {{examples:casino.rows.2.chern_ratio|.2f}} | {{examples:casino.rows.2.clt_ratio|.4f}} | {{examples:casino.rows.2.br_ratio|.3f}} | {{examples:casino.rows.2.rate|.6f}} |
| $10^5$ | {{examples:casino.rows.3.log10_exact|.2f}} | {{examples:casino.rows.3.chern_ratio|.1f}} | {{examples:casino.rows.3.clt_ratio|.4f}} | {{examples:casino.rows.3.br_ratio|.4f}} | {{examples:casino.rows.3.rate|.6f}} |
| $10^6$ | {{examples:casino.rows.4.log10_exact|.2f}} | {{examples:casino.rows.4.chern_ratio|.1f}} | {{examples:casino.rows.4.clt_ratio|.4f}} | {{examples:casino.rows.4.br_ratio|.4f}} | {{examples:casino.rows.4.rate|.6f}} |

*Выводы.* (1) Показатель $-\frac1n\ln P$ сходится к $I(1/2)$. (2) Граница Чернова завышает вероятность в растущее число раз — это потерянный $\sqrt n$. (3) Бахадур–Рао (решётчатая версия) при $n=10^6$ даёт отношение к точному {{examples:casino.rows.4.br_ratio|.4f}}. (4) ЦПТ с поправкой на непрерывность здесь неплоха, потому что отклонение $1/37$ мало и $nI$ лишь слегка отличается от гауссова показателя. Сколько ставок нужно казино, чтобы $P(\text{игрок в плюсе})\le10^{-6}$: точно {{examples:casino.n_exact|grp}}, по Чернову {{examples:casino.n_chernoff|grp}}, по Хёффдингу {{examples:casino.n_hoeffding|grp}}, по ЦПТ {{examples:casino.n_clt|grp}}.

![](figures/fig08_gambler.png)

*Рис. 9.8.* Слева — «закон средних»: ожидаемое отклонение счёта $\lvert S_n-n/2\rvert$ растёт как $\sqrt{n/(2\pi)}$, а отклонение доли убывает. В центре — закон арксинуса для доли времени лидерства (Монте-Карло, $2m=1000$). Справа — частота шестёрок и момент $n$, начиная с которого $P(\lvert\nu_n-1/6\rvert\ge0.01)\le0.05$.

## Пример 9.3 (ML): тестовая выборка и выбор лучшей модели

*Accuracy на тесте.* Accuracy классификатора на тесте из $n$ объектов — это частота: $\hat p=\frac1n\sum\mathbf 1\{\text{верно}\}$. При независимых тестовых объектах Хёффдинг даёт интервал $\hat p\pm\sqrt{\ln(2/\delta)/(2n)}$, который *гарантированно* накрывает $p$ с вероятностью $\ge1-\delta$ при любом $p$ и любом $n$. Интервал Вальда $\hat p\pm z\sqrt{\hat p(1-\hat p)/n}$ уже, но гарантии не даёт.

**Табл. 9.15. Точное покрытие 95%-х интервалов для accuracy** (`check_09_ml.py`; сумма по всем $k=0..n$; сетка $p\in[0.5,0.995]$ из {{ml:test_interval.p_grid.2}} точек).

| $n$ | полуширина Хёффдинга | полуширина Вальда при $p=0.9$ | min покрытия Хёффдинга | min покрытия Вальда (где) | Вальд при $p=0.9$ |
|---|---|---|---|---|---|
| 50 | {{ml:test_interval.rows.0.hoef_half|.4f}} | {{ml:test_interval.rows.0.wald_half_at_0.9|.4f}} | {{ml:test_interval.rows.0.hoef_min_cov|.4f}} | {{ml:test_interval.rows.0.wald_min_cov|.3f}} ($p={{ml:test_interval.rows.0.wald_min_at|.3f}}$) | {{ml:test_interval.rows.0.wald_cov_at_0.9|.4f}} |
| 100 | {{ml:test_interval.rows.1.hoef_half|.4f}} | {{ml:test_interval.rows.1.wald_half_at_0.9|.4f}} | {{ml:test_interval.rows.1.hoef_min_cov|.4f}} | {{ml:test_interval.rows.1.wald_min_cov|.3f}} ($p={{ml:test_interval.rows.1.wald_min_at|.3f}}$) | {{ml:test_interval.rows.1.wald_cov_at_0.9|.4f}} |
| 1000 | {{ml:test_interval.rows.3.hoef_half|.4f}} | {{ml:test_interval.rows.3.wald_half_at_0.9|.4f}} | {{ml:test_interval.rows.3.hoef_min_cov|.4f}} | {{ml:test_interval.rows.3.wald_min_cov|.3f}} ($p={{ml:test_interval.rows.3.wald_min_at|.3f}}$) | {{ml:test_interval.rows.3.wald_cov_at_0.9|.4f}} |
| $10^4$ | {{ml:test_interval.rows.5.hoef_half|.4f}} | {{ml:test_interval.rows.5.wald_half_at_0.9|.4f}} | {{ml:test_interval.rows.5.hoef_min_cov|.4f}} | {{ml:test_interval.rows.5.wald_min_cov|.3f}} ($p={{ml:test_interval.rows.5.wald_min_at|.3f}}$) | {{ml:test_interval.rows.5.wald_cov_at_0.9|.4f}} |

Хёффдинг накрывает с вероятностью не меньше 0.95 при всех $p$ и $n$ (проверено для всех {{ml:checked.hoeffding_coverage}} значений $n$), но при $p=0.9$ он в {{ml:test_interval.rows.0.width_ratio_0.9|.2f}} раза шире Вальда. Вальд разваливается у границы $p\to1$, то есть именно там, где обычно живут хорошие модели. Компромиссы — интервалы Уилсона и Клоппера–Пирсона (гл. 13).

*Переобучение на тест.* Проверили $K$ моделей, ни одна из которых ничего не умеет (истинная accuracy $0.5$, ошибки независимы), и выбрали лучшую по тесту из $n=1000$ объектов. Точный закон максимума: $P(\max_k\hat p_k\le x)=F(x)^K$, где $F$ — CDF Bin(1000, 1/2)/1000.

**Табл. 9.16. Accuracy лучшей из $K$ бесполезных моделей, $n=1000$** (`check_09_ml.py`, точно).

| $K$ | $\mathbb E\max\hat p$ | 95%-я квантиль избытка $\max\hat p-0.5$ | граница $\sqrt{\ln(K/\delta)/(2n)}$ | $P(\max\hat p\ge0.55)$ |
|---|---|---|---|---|
| 1 | {{ml:max_of_K.rows.0.E_max_acc|.4f}} | {{ml:max_of_K.rows.0.q95_excess|.3f}} | {{ml:max_of_K.rows.0.union_excess|.4f}} | {{ml:max_of_K.rows.0.P_max_ge_0.55|.4f}} |
| 10 | {{ml:max_of_K.rows.1.E_max_acc|.4f}} | {{ml:max_of_K.rows.1.q95_excess|.3f}} | {{ml:max_of_K.rows.1.union_excess|.4f}} | {{ml:max_of_K.rows.1.P_max_ge_0.55|.4f}} |
| 100 | {{ml:max_of_K.rows.2.E_max_acc|.4f}} | {{ml:max_of_K.rows.2.q95_excess|.3f}} | {{ml:max_of_K.rows.2.union_excess|.4f}} | {{ml:max_of_K.rows.2.P_max_ge_0.55|.4f}} |
| 1000 | {{ml:max_of_K.rows.3.E_max_acc|.4f}} | {{ml:max_of_K.rows.3.q95_excess|.3f}} | {{ml:max_of_K.rows.3.union_excess|.4f}} | {{ml:max_of_K.rows.3.P_max_ge_0.55|.4f}} |
| $10^4$ | {{ml:max_of_K.rows.4.E_max_acc|.4f}} | {{ml:max_of_K.rows.4.q95_excess|.3f}} | {{ml:max_of_K.rows.4.union_excess|.4f}} | {{ml:max_of_K.rows.4.P_max_ge_0.55|.4f}} |

Перебрав тысячу бесполезных конфигураций (обычный поиск гиперпараметров), с вероятностью {{ml:max_of_K.rows.3.P_max_ge_0.55|.2f}} получим «модель» с accuracy не ниже 55% на тесте. Граница объединения $\sqrt{\ln(K/\delta)/(2n)}$ растёт только как $\sqrt{\ln K}$ и при этом верна: она выше точной квантили при всех $K$ и лишь в {{ml:max_of_K.rows.3.union_over_exact|.2f}} раза шире при $K=1000$. Моделирование для $K=100$ ($2\cdot10^4$ повторов): $P(\max\hat p\ge0.53)$ — частота {{ml:max_mc.check.p_hat|.4f}} против точной {{ml:max_mc.check.p_true|.4f}}; среднее максимума {{ml:max_mc.mc_mean|.5f}} ± {{ml:max_mc.mc_mean_se|.5f}} против точного {{ml:max_mc.mean|.5f}}. Отсюда правило: тестовая выборка, по которой *выбирали*, больше не даёт несмещённой оценки качества. Нужна отдельная отложенная выборка (гл. 31–32).

*Равномерная сходимость.* Для конечного класса из $K$ гипотез разрыв между эмпирическим и истинным риском одновременно для всех гипотез не больше $\varepsilon$ с вероятностью $1-\delta$ при $n\ge\ln(2K/\delta)/(2\varepsilon^2)$: при $\varepsilon=0.01$ это {{ml:finite_class.1.n|grp}} для $K=1$ и {{ml:finite_class.7.n|grp}} для $K=10^6$. Бесконечные классы требуют теории Вапника–Червоненкиса (не рассматривается).

![](figures/fig09_ml.png)

*Рис. 9.9.* Слева — точное покрытие интервалов Хёффдинга и Вальда для accuracy на тесте из 100 объектов. Справа — accuracy лучшей по тесту из $K$ моделей, которые все угадывают наугад: точное среднее, 95%-я квантиль и граница объединения.

## Пример 9.4 (временные ряды и хаос): сколько наблюдений нужно зависимому ряду

**AR(1).** Ряд $X_t=0.9X_{t-1}+\varepsilon_t$ со стационарным стартом, $\gamma(0)={{ergodic:ar1.gamma0|.3f}}$. Нужна вероятность $P(\lvert\bar X_n\rvert>0.1)$. Ряд гауссов, поэтому $\bar X_n\sim N(0,\operatorname{Var}\bar X_n)$, и вероятность вычисляется точно.

**Табл. 9.17. Пример 9.4: AR(1), $\varphi=0.9$** (`check_09_ergodic.py`; MC — 4000 траекторий).

| $n$ | $\operatorname{Var}\bar X_n$ точно | MC / точно | граница Th. 9.2 | $n_{\text{eff}}=\gamma(0)/\operatorname{Var}\bar X_n$ | $P(\lvert\bar X_n\rvert>0.1)$ точно | MC | если бы iid |
|---|---|---|---|---|---|---|---|
| 100 | {{ergodic:ar1.rows.0.var_exact|.4f}} | {{ergodic:ar1.rows.0.var_ratio|.3f}} | {{ergodic:ar1.rows.0.bound|.4f}} | {{ergodic:ar1.rows.0.n_eff|.1f}} | {{ergodic:ar1.rows.0.P_exact|.4f}} | {{ergodic:ar1.rows.0.check.p_hat|.4f}} | {{ergodic:ar1.rows.0.P_iid|.4f}} |
| 1000 | {{ergodic:ar1.rows.1.var_exact|.5f}} | {{ergodic:ar1.rows.1.var_ratio|.3f}} | {{ergodic:ar1.rows.1.bound|.5f}} | {{ergodic:ar1.rows.1.n_eff|.1f}} | {{ergodic:ar1.rows.1.P_exact|.4f}} | {{ergodic:ar1.rows.1.check.p_hat|.4f}} | {{ergodic:ar1.rows.1.P_iid|.4f}} |
| $10^4$ | {{ergodic:ar1.rows.2.var_exact|.6f}} | {{ergodic:ar1.rows.2.var_ratio|.3f}} | {{ergodic:ar1.rows.2.bound|.6f}} | {{ergodic:ar1.rows.2.n_eff|.1f}} | {{ergodic:ar1.rows.2.P_exact|.4f}} | {{ergodic:ar1.rows.2.check.p_hat|.4f}} | {{ergodic:ar1.rows.2.P_iid|sci}} |

$10^4$ наблюдений AR(1) с $\varphi=0.9$ стоят около {{ergodic:ar1.rows.2.n_eff|.0f}} независимых. Требование «ошибка меньше $0.1$ с вероятностью 95%» не выполнено даже при $n=10^4$, хотя для независимых данных той же дисперсии вероятность нарушения была бы {{ergodic:ar1.rows.2.P_iid|sci}}.

**Неэргодический ряд и блуждание.** Для $X_t=Z+\varepsilon_t$ вероятность $P(\lvert\bar X_n\rvert>0.5)$ равна {{ergodic:nonergodic.rows.0.P_exact|.4f}}, {{ergodic:nonergodic.rows.1.P_exact|.4f}}, {{ergodic:nonergodic.rows.2.P_exact|.4f}} при $n=10,100,1000$ (MC: {{ergodic:nonergodic.rows.0.check.p_hat|.4f}}, {{ergodic:nonergodic.rows.1.check.p_hat|.4f}}, {{ergodic:nonergodic.rows.2.check.p_hat|.4f}}) и стремится к {{ergodic:nonergodic.limit|.4f}}, а не к нулю. Сколько ни наблюдай *одну* траекторию, о среднем по ансамблю она ничего не скажет. У случайного блуждания $P(\lvert\bar X_n\rvert>1)$ *растёт*: {{ergodic:random_walk.rows.0.P_exact|.4f}}, {{ergodic:random_walk.rows.1.P_exact|.4f}}, {{ergodic:random_walk.rows.2.P_exact|.4f}} (MC: {{ergodic:random_walk.rows.0.check.p_hat|.4f}}, {{ergodic:random_walk.rows.1.check.p_hat|.4f}}, {{ergodic:random_walk.rows.2.check.p_hat|.4f}}). Это классическая ловушка «средней цены акции за период».

**Хаос.** Табл. 9.9: для логистического отображения средние по времени сходятся к средним по мере арксинуса. Скорость зависит от наблюдаемой: $1/\sqrt n$ с константой $\sqrt{1/8}$ для $x$ и $\sqrt{9/128}$ для $x^2$; $1/n$ для показателя Ляпунова (кограница).

# 9.7 Типичные ошибки и заблуждения

1. **«По закону больших чисел всё выровняется».** Сходится доля, а не счёт: $\lvert S_n-n/2\rvert$ растёт как $\sqrt n$ (табл. 9.13). Монета не компенсирует прошлые серии.
2. **«ЗБЧ гарантирует, что при моём $n$ ошибка мала».** Сходимость по вероятности — утверждение о пределе. Число $n$ даёт только неравенство концентрации, и разные неравенства требуют в {{bounds:sample_sizes.rows.2.ratio_hoef_exact|.1f}}–{{bounds:sample_sizes.rows.2.ratio_cheb_exact|.0f}} раз больше данных, чем точный ответ (табл. 9.10).
3. **Путаница «по вероятности» и «п.н.» при мониторинге.** Если вы смотрите на бегущее среднее и останавливаетесь, когда оно «устоялось», нужна гарантия для $\sup_{m\ge N}$ (Утв. 9.17). Она хуже точечной (табл. 9.3). Остановка «когда результат значим» — та же ошибка (гл. 14).
4. **Хёффдинг для редких событий.** Для $p=0.01$ он требует столько же данных, сколько для $p=0.5$; Бернштейн или Чернов — в десятки раз меньше (табл. 9.7).
5. **ЗБЧ при тяжёлых хвостах.** Сходимость есть, но вероятность ошибки убывает как $n^{1-\alpha}$, а не экспоненциально (табл. 9.4). При $\alpha\le1$ среднего нет, и выборочное среднее растёт без предела (Th. 9.7).
6. **«$s^2$ нужен четвёртый момент».** Для *состоятельности* — нет (Следствие 9.9). Для *скорости* и доверительного интервала для $\sigma^2$ — да (табл. 9.5).
7. **Хёффдинг для зависимых данных.** Для AR(1) с $\varphi=0.9$ требуемый объём асимптотически в {{ergodic:ar1.ratio_lr_g0|.0f}} раз больше (табл. 9.17). Перемешивание тестовых данных не делает зависимые объекты независимыми.
8. **Среднее по времени вместо среднего по ансамблю без эргодичности.** Ряд $Z+\varepsilon_t$ стационарен, но его среднее сходится к случайному $Z$ (Утв. 9.18).
9. **Accuracy лучшей модели как оценка её качества.** При выборе из $K$ кандидатов по тому же тесту оценка смещена вверх на $\approx\sqrt{\ln K/(2n)}$ (табл. 9.16).
10. **Хаос в плавающей точке.** Удвоение в float64 сводит любую орбиту к нулю за 53 шага. Средние по такой «орбите» — не средние Биркгофа.
11. **«DKW — асимптотика».** Неравенство DKW верно при каждом $n$ и почти точно (табл. 9.6). Асимптотикой является распределение Колмогорова.

# 9.8 Задачи для самостоятельного решения

Ответы проверены скриптом `check_09_problems.py`.

**Вычислительные (с ответами)**

**З1.** Методом Монте-Карло оценивают вероятность $p$ (неизвестную). Сколько испытаний нужно, чтобы с вероятностью 0.99 ошибка была не больше 0.005? Сравните Чебышёва (худший случай $p=1/2$), Хёффдинга и ЦПТ.
*Ответ:* Чебышёв {{problems:Z1.n_chebyshev|grp}}, Хёффдинг {{problems:Z1.n_hoeffding|grp}}, ЦПТ {{problems:Z1.n_clt|grp}}.

**З2.** Опрос $n=1067$ респондентов. Какую точность $\varepsilon$ гарантирует Хёффдинг при $\delta=0.05$? Какую даёт ЦПТ при $p=1/2$? Найдите точное наименьшее $\varepsilon$ при $p=1/2$.
*Ответ:* Хёффдинг {{problems:Z2.eps_hoeffding|.4f}}; ЦПТ {{problems:Z2.eps_clt|.4f}}; точно {{problems:Z2.eps_exact|.4f}} (вероятность {{problems:Z2.P_at_exact|.4f}}).

**З3.** $X_i\sim\mathrm{Exp}(1)$, $n=100$. Найдите $P(\bar X_{100}\ge1.2)$ точно и сравните с ЦПТ, Черновым, Бахадуром–Рао, неравенствами Кантелли $\frac{\sigma^2/n}{\sigma^2/n+t^2}$ и Чебышёва.
*Ответ:* точно {{problems:Z3.exact|.5f}}; ЦПТ {{problems:Z3.clt|.5f}}; Чернов $e^{-100I(1.2)}={{problems:Z3.chernoff|.4f}}$ при $I={{problems:Z3.I|.5f}}$; Бахадур–Рао {{problems:Z3.br|.5f}}; Кантелли {{problems:Z3.cantelli|.3f}}; Чебышёв {{problems:Z3.chebyshev|.3f}}.

**З4.** Сколько наблюдений нужно, чтобы эмпирическая CDF всюду отличалась от истинной не больше чем на 0.02 с вероятностью 0.95? Сравните DKW и точный ответ для непрерывной $F$.
*Ответ:* DKW {{problems:Z4.n_dkw|grp}}, точно {{problems:Z4.n_exact|grp}}.

**З5.** Ряд AR(1) с $\varphi=0.95$. При какой длине $n$ стандартное отклонение $\bar X_n$ впервые не больше $0.1\cdot\mathrm{sd}(X_t)$? Для независимых данных хватило бы 100 наблюдений.
*Ответ:* точно {{problems:Z5.n_exact|grp}} (в {{problems:Z5.ratio|.1f}} раза больше); приближение $100\cdot\frac{1+\varphi}{1-\varphi}={{problems:Z5.n_approx|.0f}}$.

**Концептуальные (с указаниями)**

**К1.** Почему для частоты события важна сходимость п.н., если вы следите за ней в реальном времени и готовы остановиться в любой момент? Приведите числовой пример из табл. 9.3. *Указание:* Th. 9.4(a); сравните точечную вероятность и вероятность для $\sup$.

**К2.** Средние $n$ наблюдений Коши имеют тот же закон Коши (гл. 8). Почему это не противоречит ЗБЧ? *Указание:* какое условие Th. 9.3 нарушено; проверка — при $n=1000$ доля $\{\lvert\bar X_n\rvert>1\}$ равна {{problems:K2.check.p_hat|.4f}} против точной $1/2$.

**К3.** Дисперсия стационарного ряда равна 1, автокорреляция $\rho(h)=1/(1+h)$. Сходится ли $\bar X_n$? С какой скоростью убывает $\operatorname{Var}\bar X_n$? *Указание:* Th. 9.2; $\sum_{h<n}\frac1{1+h}\sim\ln n$.

**К4.** Почему неравенство Хёффдинга не применимо к Парето(1.5), а Чебышёва — к Парето(1.5) тоже нет? Что тогда даёт оценку скорости? *Указание:* граница из доказательства Th. 9.3 (табл. 9.2).

**К5.** Аналитик перебрал 200 вариантов признаков и выбрал лучший по accuracy на одном и том же тесте из 2000 объектов. Как оценить «премию за выбор»? *Указание:* union bound $\sqrt{\ln(K/\delta)/(2n)}$ (табл. 9.16); почему точный ответ меньше?

**Повышенной сложности (без ответов)**

**П1.** Докажите максимальное неравенство Колмогорова $P(\max_{m\le n}\lvert S_m-m\mu\rvert\ge c)\le n\sigma^2/c^2$ для н.о.р. с конечной дисперсией, разбив событие по первому моменту превышения. Выведите отсюда УЗБЧ при $\mathbb EX^2<\infty$ через подпоследовательность $n_k=2^k$.

**П2.** Пусть $X_i$ н.о.р. Pareto(1) ($P(X>x)=1/x$). Докажите, что $\bar X_n/\ln n\xrightarrow{P}1$, используя усечение на уровне $n\ln n$ и Th. 9.1 для усечённых величин. Объясните, почему сходимости п.н. здесь нет (рассмотрите $X_n/(n\ln n)$ и Лемму 9.2(b)).

**П3 (мини-проект).** Доказательство Этемади. Реализуйте численно: для Pareto(1.5) постройте $\max_{n_k\le m<n_{k+1}}\lvert\bar X_m-\mu\rvert$ вдоль $n_k=\lfloor1.1^k\rfloor$ и проверьте, что $\sum_kP(\lvert\bar T_{n_k}-\mu\rvert>\varepsilon)<\infty$ для усечённых величин. Сравните скорость с Парето(3).

# 9.9 Вопросы для самопроверки

1. Чем отличается сходимость по вероятности от сходимости почти наверное с точки зрения одной наблюдаемой траектории? Сформулируйте критерий Th. 9.4(a).
2. Приведите последовательность, которая сходится по вероятности, но не п.н., и объясните роль леммы Бореля–Кантелли.
3. Почему в теореме Хинчина достаточно $\mathbb E\lvert X\rvert<\infty$? Какие три величины контролирует усечение?
4. Почему четвёртый момент даёт УЗБЧ, а второй — только слабый ЗБЧ (в наших доказательствах)?
5. Что утверждает теорема Гливенко–Кантелли и чем она сильнее ЗБЧ для каждой точки $x$ по отдельности?
6. Выведите неравенство Хёффдинга из леммы Хёффдинга. Где используется независимость?
7. Почему граница Чернова точна в показателе, но не точна в множителе? Что такое функция скорости для Бернулли?
8. Когда Бернштейн лучше Хёффдинга и почему?
9. Что такое эргодичность по среднему? Приведите стационарный, но неэргодический ряд.
10. Почему средние по орбите логистического отображения сходятся «для почти всех» начальных точек, а не для всех?

# 9.10 Что дальше

- **Гл. 10** — условные распределения и ковариации; многомерный ЗБЧ для векторов и выборочной ковариационной матрицы.
- **Гл. 11–12** — состоятельность точечных оценок и ОМП: ЗБЧ для логарифма правдоподобия, равномерная сходимость.
- **Гл. 13** — интервалы Уилсона и Клоппера–Пирсона как точные альтернативы Вальду и Хёффдингу.
- **Гл. 14** — последовательные проверки и «подглядывание» (sup-гарантии из Утв. 9.17).
- **Гл. 16** — критерий Колмогорова–Смирнова как применение теоремы Гливенко–Кантелли и закона $D_n$.
- **Гл. 17** — бутстреп: подстановка $F_n$ вместо $F$ работает благодаря Th. 9.10.
- **Гл. 19–21, 26, 29** — стационарность, ACF, эргодичность и теорема Биркгофа с доказательством; мартингалы и неравенство Дуба.
- **Гл. 31–32** — переобучение и кросс-валидация как борьба с эффектом выбора из табл. 9.16.

# Приложение: воспроизводимость

**Табл. 9.18. Сводка проверок главы** (собирается `render_chapter.py` из `results/*.json`).

| Показатель | Значение |
|---|---|
| теория: 4-й момент, лемма Хёффдинга, усечение, Борель–Кантелли, $s^2$ (`check_09_theory.py`) | {{theory:total_checked|grp}}, нарушений {{theory:total_violations}} |
| границы против точных вероятностей, Крамер (`check_09_bounds.py`) | {{bounds:total_checked}}, нарушений {{bounds:total_violations}} |
| виды сходимости, контрпримеры (`check_09_modes.py`) | {{modes:total_checked}}, нарушений {{modes:total_violations}} |
| тяжёлые хвосты, $s^2$ (`check_09_heavy.py`) | {{heavy:total_checked}}, нарушений {{heavy:total_violations}} |
| Гливенко–Кантелли, DKW (`check_09_gc.py`) | {{gc:total_checked}}, нарушений {{gc:total_violations}} |
| примеры 9.1–9.2 (`check_09_examples.py`) | {{examples:total_checked}}, нарушений {{examples:total_violations}} |
| ML: покрытие, максимум из $K$ (`check_09_ml.py`) | {{ml:total_checked}}, нарушений {{ml:total_violations}} |
| эргодичность, AR(1), логистическое отображение (`check_09_ergodic.py`) | {{ergodic:total_checked}}, нарушений {{ergodic:total_violations}} |
| ответы к задачам (`check_09_problems.py`) | {{problems:total_checked}}, нарушений {{problems:total_violations}} |
| сверки «частота против точной вероятности» (MC) | {{summary:n_mc_checks}} |
| из них точное значение вне 95% CI | {{summary:n_not_covered}} (ожидаемо ≈ {{summary:expected_not_covered|.1f}}) |
| $P(\text{столько или больше промахов})$ при верных моделях | {{summary:pvalue_excess_misses|.2f}} |
| $z$-сверки средних | {{summary:n_z_checks}}, из них $\lvert z\rvert>1.96$: {{summary:n_z_outside}} (ожидаемо ≈ {{summary:expected_z_outside|.1f}}) |
| максимальный $\lvert z\rvert$ | {{summary:max_abs_z_moments|.2f}} |

Все промахи перечислены в `results/summary.json`. Промахи MC-сверок — $P(\lvert\bar X_n\rvert>0.1)$ для AR(1) при $n=10^4$ ($z={{summary:not_covered.0.z|.2f}}$), $P(\lvert\bar X_n\rvert>1)$ для случайного блуждания при $n=1000$ ($z={{summary:not_covered.1.z|.2f}}$) и хвост $D_n$ для U(0,1) при $n=300$ ($z={{summary:not_covered.2.z|.2f}}$). Их число согласуется со случайностью ($p={{summary:pvalue_excess_misses|.2f}}$). Единственный $\lvert z\rvert>1.96$ среди $z$-сверок — среднее число событий $A_k$ в контрпримере 1 ($z={{modes:ce1.count_mean.mc_mean|.3f}}$ против ${{modes:ce1.count_mean.mean|.3f}}$, $\lvert z\rvert={{summary:max_abs_z_moments|.2f}}$). Сиды не подбирались.

Окружение: Python {{theory:_env.python}}, numpy {{theory:_env.numpy}}, scipy {{theory:_env.scipy}}, matplotlib {{theory:_env.matplotlib}}; seed {{theory:_env.seed}}. Запуск: `python scripts/run_all.py` (см. `README.md`).
