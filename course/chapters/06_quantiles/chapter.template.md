---
title: "Глава 6. Квантили, медиана, мода"
subtitle: "…и почему среднее часто врёт про «типичное» значение"
lang: ru
---

> **Как читать эту главу.** Как и в гл. 1–5, каждое число в тексте, таблицах и подписях получено скриптом из `scripts/` и подставлено автоматически: `scripts/render_chapter.py` берёт значения из `results/*.json`. Утверждения о дискретных распределениях проверены точной арифметикой (`fractions.Fraction`) и полным перебором. Утверждения о непрерывных проверены численным интегрированием и минимизацией, а также сверкой с `scipy.stats`. Вероятности и покрытия интервалов сверены с Монте-Карло (95% интервал Клоппера–Пирсона, $z$-статистика). Теоремы, приведённые без доказательства, помечены явно.

# 6.1 Цели обучения и пререквизиты

После этой главы вы сможете:

- находить квантили, медиану и моду любого распределения — дискретного, непрерывного, смешанного — и понимать, когда медиана не единственна;
- объяснять, почему медиана минимизирует среднюю абсолютную ошибку, а $u$-квантиль — «пинбол»-потерю, и использовать это в квантильной регрессии;
- строить доверительный интервал для медианы и любого квантиля, не зависящий от распределения данных, по порядковым статистикам;
- сравнивать точность выборочной медианы и выборочного среднего (асимптотическая относительная эффективность) и выбирать между ними по хвостам данных;
- оценивать устойчивость статистик к выбросам (точка срыва) и пользоваться устойчивыми мерами разброса — MAD и IQR;
- распознавать ситуации, когда среднее не описывает «типичное» значение: асимметрия, многомодальность, атомы, тяжёлые хвосты;
- прогнозировать квантили во временных рядах (Value-at-Risk) и проверять такие прогнозы по частоте пробоев.

**Пререквизиты:** гл. 4 — функция распределения, квантильная функция $Q(u)=\inf\{x:F(x)\ge u\}$ (Опр. 4.7) и её главное свойство $Q(u)\le x\iff u\le F(x)$ (Лемма 4.2), инвариантная плотность логистического отображения; гл. 5 — математическое ожидание, дисперсия, неравенства Йенсена и Коши–Буняковского, Th. 5.4(d) о наилучшей константе под квадратичной потерей; гл. 3 — биномиальное распределение.

# 6.2 Мотивация

В гл. 5 мы видели, что ожидание — центр тяжести распределения и наилучший константный прогноз под квадратичной потерей. Но в обиходе «среднее» понимают как «типичное значение», а это совсем другое. На рис. 6.1 два примера.

- **Бимодальная смесь** $\frac12N(-2,0.6^2)+\frac12N(2,0.6^2)$. Среднее и медиана равны 0, но плотность там равна {{skew_mode:bimodal.pdf_at_mean|.4f}}, а в модах $\pm{{skew_mode:bimodal.mode|.2f}}$ — {{skew_mode:bimodal.pdf_at_mode|.4f}}. В окно $\pm0.5$ около среднего попадает {{skew_mode:bimodal.P_near_mean|.4f}} вероятности, а около моды — {{skew_mode:bimodal.P_near_mode|.4f}}.
- **Доходы** в логнормальной модели с медианой 50 000 и $\sigma=0.8$ (параметр модели, а не статистика реальной страны). Среднее равно {{skew_mode:income.1.mean|grp}}, мода — {{skew_mode:income.1.mode|grp}}, и ниже среднего зарабатывает {{skew_mode:income.1.P_below_mean|pct}} людей.

Ещё два примера из прошлых глав. В модели суточных осадков гл. 4–5 среднее равно 1.6 мм, медиана равна 0, и ниже среднего оказываются {{definitions:rain.P_below_mean|pct}} дней. У распределения Коши среднего нет вовсе, а медиана есть всегда.

Квантили — язык, на котором говорят о «типичном» и об «экстремальном»:

- медиана и межквартильный размах описывают центр и разброс устойчиво к выбросам;
- квантиль 0.99 — это «плохой день» в управлении рисками (VaR), «время ответа p99» в инженерии, граница нормы в медицине;
- в ML квантильная регрессия строит интервалы прогноза, а функция потерь решает, предсказываем ли мы среднее, медиану или квантиль;
- критерий Колмогорова (гл. 4, 16), $p$-value (гл. 14) и бутстреп-интервалы (гл. 17) — это всё квантили.

![](figures/fig01_typical.png)

*Рис. 6.1.* Слева: бимодальная смесь — среднее и медиана лежат там, где значений почти нет. Справа: логнормальная модель доходов ($\sigma=0.8$, медиана 50 000): мода, медиана и среднее разнесены, закрашена доля людей с доходом ниже среднего. Данные: `check_06_skew_mode.py`.

# 6.3 Определения

Всюду $X$ — случайная величина с функцией распределения $F$, $F(x-)=P(X<x)$ — левый предел, $u\in(0,1)$.

> **Определение 6.1 ($u$-квантиль).** Число $x$ называется *$u$-квантилем* (квантилем уровня $u$) распределения $X$, если
> $$P(X<x)\le u\le P(X\le x),\quad\text{то есть}\quad F(x-)\le u\le F(x).$$

Слова «не более доли $u$ строго левее и не менее доли $u$ левее или в точке» и есть смысл квантиля. Определение симметрично: $x$ — $u$-квантиль $X$ тогда и только тогда, когда $-x$ — $(1-u)$-квантиль $-X$.

> **Определение 6.2 (нижняя и верхняя квантильные функции).** $Q(u)=\inf\{x:F(x)\ge u\}$ (Опр. 4.7) и $Q^+(u)=\inf\{x:F(x)>u\}$.

> **Определение 6.3 (медиана, квартили, IQR).** *Медиана* — любой $\frac12$-квантиль; *квартили* — $\frac14$- и $\frac34$-квантили; *межквартильный размах* $\mathrm{IQR}=Q(3/4)-Q(1/4)$. Децили и процентили — квантили уровней $k/10$ и $k/100$. Если множество медиан — отрезок $[a,b]$, то по соглашению медианой часто называют его середину $(a+b)/2$.

> **Определение 6.4 (мода).** Для дискретной $X$ *мода* — любая точка $x$, в которой функция вероятности $p(x)$ максимальна. Для $X$ с плотностью $f$, непрерывной в окрестности рассматриваемых точек, мода — точка глобального максимума $f$. Распределение *унимодально*, если $f$ не убывает слева от некоторой точки и не возрастает справа от неё, и *многомодально*, если у $f$ несколько локальных максимумов.

Плотность определена с точностью до изменения на множестве нулевой длины (гл. 4), поэтому мода имеет смысл только для «естественной» (непрерывной) версии плотности. Моды может не быть: у плотности арксинуса $f(x)\to\infty$ на краях отрезка $[0,1]$.

> **Определение 6.5 (порядковые статистики и выборочные квантили).** Для выборки $X_1,\dots,X_n$ упорядоченные значения $X_{(1)}\le X_{(2)}\le\dots\le X_{(n)}$ называются *порядковыми статистиками*. *Выборочный $u$-квантиль* (простейшее определение) — $\hat Q_n(u)=X_{(\lceil nu\rceil)}$, то есть $Q$ для эмпирической функции распределения $\hat F_n$. *Выборочная медиана* — $X_{(r+1)}$ при $n=2r+1$ и $\frac12\bigl(X_{(r)}+X_{(r+1)}\bigr)$ при $n=2r$.

Есть по меньшей мере девять распространённых определений выборочного квантиля (Хайндман и Фэн, 1996). Они различаются интерполяцией между соседними порядковыми статистиками; раздел 6.5 и табл. 6.7.

> **Определение 6.6 (пинбол-потеря).** Для $u\in(0,1)$ функция $\rho_u(t)=t\,\bigl(u-\mathbf 1\{t<0\}\bigr)$, то есть $\rho_u(t)=ut$ при $t\ge0$ и $\rho_u(t)=(u-1)t$ при $t<0$. При $u=\frac12$: $\rho_{1/2}(t)=\lvert t\rvert/2$.

> **Определение 6.7 (устойчивые меры разброса, точка срыва).** *Медианное абсолютное отклонение* $\mathrm{MAD}=\operatorname{med}\lvert X-\operatorname{med}X\rvert$ (для выборки — то же с выборочными медианами). *Точка срыва* статистики $T$ на выборке $x_1,\dots,x_n$ — наименьшая доля $k/n$ наблюдений, заменив которые произвольными значениями, можно сделать $\lvert T\rvert$ сколь угодно большим.

# 6.4 Теоремы и утверждения

## Структура множества квантилей

> **Теорема 6.1.** Для любого $u\in(0,1)$ множество $u$-квантилей — непустой отрезок $[Q(u),Q^+(u)]$. Отрезок вырожден ($Q(u)=Q^+(u)$), если $F$ не имеет горизонтального участка на уровне $u$.

*Доказательство.* Обозначим $A=\{x:F(x)\ge u\}=[Q(u),\infty)$ (Лемма 4.2) и $B=\{x:F(x-)\le u\}$. Условие Опр. 6.1 — это $x\in A\cap B$. Покажем, что $B=(-\infty,Q^+(u)]$. Если $x\le Q^+(u)$, то для всех $y<x$ выполнено $y<Q^+(u)$, то есть $F(y)\le u$ (иначе $y$ лежал бы в множестве из определения $Q^+$), и $F(x-)=\lim_{y\uparrow x}F(y)\le u$. Если $x>Q^+(u)$, то найдётся $y\in(Q^+(u),x)$ с $F(y)>u$, и $F(x-)\ge F(y)>u$. Итак, множество квантилей равно $[Q(u),\infty)\cap(-\infty,Q^+(u)]$.

Осталось проверить $Q(u)\le Q^+(u)$: если $F(x)>u$, то $F(x)\ge u$, так что множество в определении $Q^+$ содержится в $A$, и его инфимум не меньше $Q(u)$. Конечность $Q^+(u)$ — так же, как в Опр. 4.7. Наконец, $Q(u)<Q^+(u)$ означает, что на $[Q(u),Q^+(u))$ выполнено $u\le F(x)\le u$, то есть $F\equiv u$ — горизонтальный участок. $\blacksquare$

**Табл. 6.1. Квантили игральной кости** (`check_06_definitions.py`, точно; характеризация Th. 6.1 проверена в каждой точке сетки $x$ с шагом $1/4$ для $u=k/12$).

| $u$ | 1/12 | 1/6 | 1/4 | 1/3 | 5/12 | 1/2 | 7/12 | 2/3 | 3/4 | 5/6 | 11/12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| $Q(u)$ | {{definitions:die_quantile_sets.1/12.lo}} | {{definitions:die_quantile_sets.1/6.lo}} | {{definitions:die_quantile_sets.1/4.lo}} | {{definitions:die_quantile_sets.1/3.lo}} | {{definitions:die_quantile_sets.5/12.lo}} | {{definitions:die_quantile_sets.1/2.lo}} | {{definitions:die_quantile_sets.7/12.lo}} | {{definitions:die_quantile_sets.2/3.lo}} | {{definitions:die_quantile_sets.3/4.lo}} | {{definitions:die_quantile_sets.5/6.lo}} | {{definitions:die_quantile_sets.11/12.lo}} |
| $Q^+(u)$ | {{definitions:die_quantile_sets.1/12.hi}} | {{definitions:die_quantile_sets.1/6.hi}} | {{definitions:die_quantile_sets.1/4.hi}} | {{definitions:die_quantile_sets.1/3.hi}} | {{definitions:die_quantile_sets.5/12.hi}} | {{definitions:die_quantile_sets.1/2.hi}} | {{definitions:die_quantile_sets.7/12.hi}} | {{definitions:die_quantile_sets.2/3.hi}} | {{definitions:die_quantile_sets.3/4.hi}} | {{definitions:die_quantile_sets.5/6.hi}} | {{definitions:die_quantile_sets.11/12.hi}} |

При $u=k/6$ функция $F$ кости имеет горизонтальный участок на уровне $u$, и квантилем служит любая точка отрезка: например, медиана кости — любое число из $[3,4]$.

## Эквивариантность

> **Теорема 6.2 (квантили коммутируют с монотонными преобразованиями).** Пусть $g$ непрерывна и строго возрастает на интервале, содержащем все значения $X$. Тогда $Q_{g(X)}(u)=g\bigl(Q_X(u)\bigr)$. Если $g$ непрерывна и строго убывает, а $F$ непрерывна, то $Q_{g(X)}(u)=g\bigl(Q_X(1-u)\bigr)$.

*Доказательство.* Для возрастающей $g$: $\{g(X)\le y\}=\{X\le g^{-1}(y)\}$, поэтому $F_{g(X)}(y)=F\bigl(g^{-1}(y)\bigr)$. По Лемме 4.2
$$F_{g(X)}(y)\ge u\iff g^{-1}(y)\ge Q_X(u)\iff y\ge g\bigl(Q_X(u)\bigr),$$
и инфимум таких $y$ равен $g(Q_X(u))$. Для убывающей $g$: $P(g(X)\le y)=P(X\ge g^{-1}(y))=1-F(g^{-1}(y))$ по непрерывности $F$. Условие $1-F(g^{-1}(y))\ge u$ равносильно $F(g^{-1}(y))\le1-u$. При непрерывной $F$ множество таких $g^{-1}(y)$ — луч $(-\infty,Q^+_X(1-u)]$, и для непрерывной $F$ точка $Q_X(1-u)$ лежит в нём; для строго возрастающей $F$ $Q^+=Q$. Общий случай с горизонтальным участком $F$ разобран в задаче П1. $\blacksquare$

Для среднего ничего подобного нет: $\mathbb E\,g(X)\ne g(\mathbb E X)$ (Йенсен, гл. 5). Например, для $Z\sim N(0,1)$ медиана $e^Z$ равна $e^0={{definitions:equivariance.lognormal_median|.0f}}$, а среднее — $e^{1/2}\approx{{definitions:equivariance.lognormal_mean|.4f}}$. Th. 6.2 проверена в `check_06_definitions.py` для $e^Z$, $Z^2$ (через $\lvert Z\rvert$), $\sqrt{E}$ с $E\sim\mathrm{Exp}(1)$ и $-X$ для распределения Гумбеля: максимальное расхождение с квантилями `scipy.stats` на сетке из 99 уровней — {{definitions:equivariance.square_of_abs_normal|sci}}. Практический смысл: медиана логарифмов цен — это логарифм медианной цены, а для средних это неверно. Квантили не зависят от выбора шкалы.

## Квантиль как минимизатор пинбол-потери

> **Теорема 6.3.** Пусть $\mathbb E\lvert X\rvert<\infty$, $h_u(c)=\mathbb E\,\rho_u(X-c)$. Тогда для любых $c_0,c$
> $$h_u(c)-h_u(c_0)=\int_{c_0}^{c}\bigl(F(s)-u\bigr)\,ds .$$
> Функция $h_u$ выпукла, и множество её минимумов совпадает с множеством $u$-квантилей $[Q(u),Q^+(u)]$. В частности ($u=\frac12$), $\mathbb E\lvert X-c\rvert$ минимально тогда и только тогда, когда $c$ — медиана.

*Доказательство.* Конечность: $\rho_u(t)\le\lvert t\rvert$, поэтому $h_u(c)\le\mathbb E\lvert X\rvert+\lvert c\rvert<\infty$. При фиксированном $x$ функция $c\mapsto\rho_u(x-c)$ кусочно-линейна: при $c<x$ она равна $u(x-c)$ с производной $-u$, при $c>x$ — $(u-1)(x-c)$ с производной $1-u$. Её производная почти всюду равна $\mathbf 1\{x<c\}-u$, и она абсолютно непрерывна, поэтому
$$\rho_u(x-c)-\rho_u(x-c_0)=\int_{c_0}^{c}\bigl(\mathbf 1\{x<s\}-u\bigr)\,ds .$$
Подынтегральная функция ограничена, а отрезок конечен, так что можно взять ожидание и поменять порядок (теорема Фубини):
$$h_u(c)-h_u(c_0)=\int_{c_0}^{c}\bigl(P(X<s)-u\bigr)\,ds=\int_{c_0}^{c}\bigl(F(s)-u\bigr)\,ds .$$
Последнее равенство — потому что $P(X<s)\ne F(s)$ лишь в счётном числе точек (атомах).

Функция $F(s)-u$ не убывает, а интеграл неубывающей функции выпукл, отсюда выпуклость $h_u$.

Точка $c$ — минимум тогда и только тогда, когда $h_u(c')\ge h_u(c)$ для всех $c'$. Возьмём $c'>c$: $h_u(c')-h_u(c)=\int_c^{c'}(F-u)$. Если $F(c)\ge u$, то $F\ge u$ на $[c,\infty)$, и приращение неотрицательно. Если $F(c)<u$, то по непрерывности справа $F<u$ на $[c,c+\delta)$, и при $c'=c+\delta$ приращение отрицательно. Итак, условие для $c'>c$ равносильно $F(c)\ge u$. Симметрично, при $c'<c$ имеем $h_u(c')-h_u(c)=\int_{c'}^{c}(u-F)$, и условие равносильно $F(c-)\le u$. Итак, $c$ — минимум тогда и только тогда, когда $F(c-)\le u\le F(c)$, то есть $c$ — $u$-квантиль (Опр. 6.1, Th. 6.1). Для $u=\frac12$: $\mathbb E\lvert X-c\rvert=2h_{1/2}(c)$. $\blacksquare$

Сравните с Th. 5.4(d): квадратичная потеря $\mathbb E(X-c)^2$ минимизируется средним, абсолютная — медианой, асимметричная $\rho_u$ — квантилем. Формула для $h_u$ показывает и геометрию: наклон $h_u$ в точке $c$ равен $F(c)-u$, и минимум там, где наклон меняет знак (рис. 6.2).

**Табл. 6.2. Минимум $\mathbb E\rho_u(X-c)$ против $Q(u)$** (`check_06_definitions.py`: $h_u(c)$ — численный интеграл, минимум — `scipy.optimize`; для кости тождество Th. 6.3 проверено точно в {{definitions:checked.th63_die_identity}} точках).

| Распределение | $u$ | $\arg\min_c h_u(c)$ | $Q(u)$ |
|---|---|---|---|
| Exp(1) | 0.1 | {{definitions:pinball_argmin.0.argmin|.6f}} | {{definitions:pinball_argmin.0.Q|.6f}} |
| Exp(1) | 0.5 | {{definitions:pinball_argmin.2.argmin|.6f}} | {{definitions:pinball_argmin.2.Q|.6f}} |
| Exp(1) | 0.9 | {{definitions:pinball_argmin.4.argmin|.6f}} | {{definitions:pinball_argmin.4.Q|.6f}} |
| $N(0,1)$ | 0.9 | {{definitions:pinball_argmin.9.argmin|.6f}} | {{definitions:pinball_argmin.9.Q|.6f}} |
| LogN(0, 1) | 0.25 | {{definitions:pinball_argmin.11.argmin|.6f}} | {{definitions:pinball_argmin.11.Q|.6f}} |
| Gamma(2) | 0.75 | {{definitions:pinball_argmin.18.argmin|.6f}} | {{definitions:pinball_argmin.18.Q|.6f}} |
| осадки | 0.5 | {{definitions:pinball_argmin.20.argmin|.6f}} | {{definitions:pinball_argmin.20.Q|.6f}} |
| осадки | 0.9 | {{definitions:pinball_argmin.22.argmin|.6f}} | {{definitions:pinball_argmin.22.Q|.6f}} |

Всего проверено 20 пар (распределение, $u$) для четырёх непрерывных распределений и три уровня для осадков; расхождение меньше $10^{-5}$ во всех случаях.

![](figures/fig02_quantile_sets.png)

*Рис. 6.2.* Слева: CDF кости; уровень $u=\frac12$ попадает на горизонтальный участок, и медианой служит весь отрезок $[3,4]$. В центре: $\mathbb E\lvert X-c\rvert$ для кости — минимум {{definitions:die_E_abs.3|frac}} достигается на всём отрезке $[3,4]$. Справа: $h_u(c)$ для Exp(1) при $u=0.1,0.5,0.9$; пунктир — $Q(u)$. Данные: формулы и `check_06_definitions.py`.

> **Теорема 6.4 (среднее и медиана).** Если $\operatorname{Var}X=\sigma^2<\infty$, $\mu=\mathbb E X$, а $m$ — любая медиана, то $\lvert\mu-m\rvert\le\sigma$.

*Доказательство.* По Йенсену (модуль выпукл), затем по Th. 6.3 (медиана минимизирует $\mathbb E\lvert X-c\rvert$) и по Коши–Буняковскому:
$$\lvert\mu-m\rvert=\lvert\mathbb E(X-m)\rvert\le\mathbb E\lvert X-m\rvert\le\mathbb E\lvert X-\mu\rvert\le\sqrt{\mathbb E(X-\mu)^2}=\sigma. \qquad\blacksquare$$

Граница почти достижима: на 2000 случайных распределениях на пяти целых точках (`check_06_definitions.py`, точно) наибольшее значение $(\mu-m)^2/\sigma^2$ равно {{definitions:th64_max_ratio_sq|frac}} $\approx{{definitions:th64_max_ratio_sq.float|.3f}}$. Оценка полезна как экспресс-проверка: если среднее и медиана выборки разошлись больше чем на одно стандартное отклонение, ошибка в данных или в расчёте.

## Порядковые статистики и доверительные интервалы для квантилей

> **Теорема 6.5 (распределение порядковой статистики).** Пусть $X_1,\dots,X_n$ независимы и имеют CDF $F$. Тогда для любых $k$ и $x$
> $$P\bigl(X_{(k)}\le x\bigr)=P\bigl(\mathrm{Bin}(n,F(x))\ge k\bigr)=\sum_{i=k}^{n}\binom ni F(x)^i\bigl(1-F(x)\bigr)^{n-i}.$$

*Доказательство.* $X_{(k)}\le x$ тогда и только тогда, когда хотя бы $k$ наблюдений не превосходят $x$. Число таких наблюдений $N_x=\sum_i\mathbf 1\{X_i\le x\}$ — сумма $n$ независимых индикаторов с вероятностью успеха $F(x)$, то есть $N_x\sim\mathrm{Bin}(n,F(x))$. $\blacksquare$

Формула проверена полным перебором всех выборок кости при $n=3,4$ для всех $k$ и $x$ — {{order_stats:checked.th65_die_exact}} точных равенств, например $P(X_{(2)}\le3)={{order_stats:th65_example.p|frac}}$ при $n=4$. Для Exp(1), $n=10$: $P(X_{(3)}\le0.3)$ по формуле {{order_stats:th65_exp_mc.p_true|.4f}}, по Монте-Карло {{order_stats:th65_exp_mc.p_hat|.4f}} ($z={{order_stats:th65_exp_mc.z|.2f}}$). Для $U(0,1)$ из Th. 6.5 следует $X_{(k)}\sim\mathrm{Beta}(k,n+1-k)$ и $\mathbb E X_{(k)}=k/(n+1)$; критерий Колмогорова для $X_{(3)}$ при $n=10$ против Beta(3, 8) даёт $p={{order_stats:beta_order_stat.ks_p|.3f}}$.

> **Следствие 6.1 (свободный от распределения ДИ для квантиля).** Пусть $F$ непрерывна, $q_u$ — $u$-квантиль, $j<k$. Тогда
> $$P\bigl(X_{(j)}\le q_u\le X_{(k)}\bigr)=P\bigl(j\le\mathrm{Bin}(n,u)\le k-1\bigr).$$
> В частности, для медианы интервал $[X_{(j)},X_{(n+1-j)}]$ имеет покрытие $P(j\le\mathrm{Bin}(n,\frac12)\le n-j)$ **при любом** непрерывном $F$. Для произвольной $F$ покрытие не меньше этого числа.

*Доказательство.* Пусть $B=\#\{i:X_i\le q_u\}$ и $B'=\#\{i:X_i<q_u\}$. Тогда $\{X_{(j)}\le q_u\}=\{B\ge j\}$ и $\{q_u\le X_{(k)}\}=\{B'\le k-1\}$. При непрерывной $F$ имеем $F(q_u)=u$ и $B=B'$ почти наверное, $B\sim\mathrm{Bin}(n,u)$, откуда равенство. В общем случае $B\sim\mathrm{Bin}(n,F(q_u))$ с $F(q_u)\ge u$ и $B'\sim\mathrm{Bin}(n,F(q_u-))$ с $F(q_u-)\le u$. Биномиальное распределение стохастически растёт с вероятностью успеха, поэтому $P(B\ge j)\ge P(\mathrm{Bin}(n,u)\ge j)$ и $P(B'\le k-1)\ge P(\mathrm{Bin}(n,u)\le k-1)$. Остаётся неравенство $P(A\cap C)\ge P(A)+P(C)-1$. $\blacksquare$

**Табл. 6.3. 95% ДИ $[X_{(j)},X_{(n+1-j)}]$ для медианы** (`check_06_order_stats.py`). $j$ — наибольшее, при котором точное покрытие не меньше 0.95; для сравнения — нормальное приближение $j\approx n/2-1.96\sqrt n/2$. Монте-Карло — $10^4$ выборок; в скобках $z$.

| $n$ | $j$ | $n+1-j$ | точное покрытие | $n/2-0.98\sqrt n$ | MC: $N(0,1)$ | MC: Exp(1) | MC: Коши |
|---|---|---|---|---|---|---|---|
| 10 | {{order_stats:median_ci.0.j}} | {{order_stats:median_ci.0.k}} | {{order_stats:median_ci.0.coverage_exact|.4f}} | {{order_stats:median_ci.0.j_normal_approx|.2f}} | | | |
| 20 | {{order_stats:median_ci.1.j}} | {{order_stats:median_ci.1.k}} | {{order_stats:median_ci.1.coverage_exact|.4f}} | {{order_stats:median_ci.1.j_normal_approx|.2f}} | {{order_stats:median_ci_mc.N(0,1)_n20.p_hat|.4f}} ({{order_stats:median_ci_mc.N(0,1)_n20.z|.2f}}) | {{order_stats:median_ci_mc.Exp(1)_n20.p_hat|.4f}} ({{order_stats:median_ci_mc.Exp(1)_n20.z|.2f}}) | {{order_stats:median_ci_mc.Коши_n20.p_hat|.4f}} ({{order_stats:median_ci_mc.Коши_n20.z|.2f}}) |
| 30 | {{order_stats:median_ci.2.j}} | {{order_stats:median_ci.2.k}} | {{order_stats:median_ci.2.coverage_exact|.4f}} | {{order_stats:median_ci.2.j_normal_approx|.2f}} | | | |
| 50 | {{order_stats:median_ci.3.j}} | {{order_stats:median_ci.3.k}} | {{order_stats:median_ci.3.coverage_exact|.4f}} | {{order_stats:median_ci.3.j_normal_approx|.2f}} | | | |
| 100 | {{order_stats:median_ci.4.j}} | {{order_stats:median_ci.4.k}} | {{order_stats:median_ci.4.coverage_exact|.4f}} | {{order_stats:median_ci.4.j_normal_approx|.2f}} | {{order_stats:median_ci_mc.N(0,1)_n100.p_hat|.4f}} ({{order_stats:median_ci_mc.N(0,1)_n100.z|.2f}}) | {{order_stats:median_ci_mc.Exp(1)_n100.p_hat|.4f}} ({{order_stats:median_ci_mc.Exp(1)_n100.z|.2f}}) | {{order_stats:median_ci_mc.Коши_n100.p_hat|.4f}} ({{order_stats:median_ci_mc.Коши_n100.z|.2f}}) |
| 200 | {{order_stats:median_ci.5.j}} | {{order_stats:median_ci.5.k}} | {{order_stats:median_ci.5.coverage_exact|.4f}} | {{order_stats:median_ci.5.j_normal_approx|.2f}} | | | |
| 1000 | {{order_stats:median_ci.6.j}} | {{order_stats:median_ci.6.k}} | {{order_stats:median_ci.6.coverage_exact|.4f}} | {{order_stats:median_ci.6.j_normal_approx|.2f}} | | | |

Покрытие ступенчато зависит от $n$ и всегда немного выше номинала, потому что биномиальное распределение дискретно (рис. 6.3). Для квантиля 0.9 при $n=100$ кратчайший интервал с покрытием не меньше 0.95 — $[X_{({{order_stats:q90_ci.j}})},X_{({{order_stats:q90_ci.k}})}]$ с точным покрытием {{order_stats:q90_ci.coverage_exact|.4f}}; на Exp(1) Монте-Карло даёт {{order_stats:q90_ci.mc.p_hat|.4f}}. Для дискретных данных (Пуассон(3.5), $n=20$, тот же интервал) покрытие {{order_stats:poisson_ci.coverage_mc|.3f}} больше номинального {{order_stats:poisson_ci.nominal|.4f}}, как и обещает Следствие 6.1.

![](figures/fig03_median_ci.png)

*Рис. 6.3.* Точное покрытие 95% ДИ для медианы $[X_{(j)},X_{(n+1-j)}]$ как функция $n$ (ступенчатая линия) и Монте-Карло для нормальных, экспоненциальных данных и данных Коши при $n=20$ и $100$ (95% интервалы Клоппера–Пирсона). Данные: `check_06_order_stats.py`.

## Асимптотика выборочной медианы и эффективность

> **Теорема 6.6 (асимптотическая нормальность выборочного квантиля).** Пусть $F$ дифференцируема в точке $q_u$, $F(q_u)=u$ и $f(q_u)=F'(q_u)>0$. Тогда
> $$\sqrt n\,\bigl(\hat Q_n(u)-q_u\bigr)\ \xrightarrow{d}\ N\Bigl(0,\ \frac{u(1-u)}{f(q_u)^2}\Bigr).$$
> Для медианы асимптотическая дисперсия равна $1/(4f(m)^2)$.

*Доказательство (сведение к биномиальному закону).* Положим $k_n=\lceil nu\rceil$ и $p_n=F(q_u+t/\sqrt n)$. По Th. 6.5
$$P\bigl(\sqrt n(\hat Q_n(u)-q_u)\le t\bigr)=P\bigl(X_{(k_n)}\le q_u+t/\sqrt n\bigr)=P\bigl(\mathrm{Bin}(n,p_n)\ge k_n\bigr).$$
По дифференцируемости $p_n=u+f(q_u)t/\sqrt n+o(1/\sqrt n)$. Стандартизуем: $S_n=\bigl(\mathrm{Bin}(n,p_n)-np_n\bigr)/\sqrt{np_n(1-p_n)}$, тогда событие $\{\mathrm{Bin}\ge k_n\}$ есть $\{S_n\ge(k_n-np_n)/\sqrt{np_n(1-p_n)}\}$, а
$$\frac{k_n-np_n}{\sqrt{np_n(1-p_n)}}=\frac{nu-nu-\sqrt n f(q_u)t+o(\sqrt n)}{\sqrt{n u(1-u)}+o(\sqrt n)}\ \to\ -\frac{f(q_u)\,t}{\sqrt{u(1-u)}} .$$
Если $S_n\xrightarrow{d}N(0,1)$, то вероятность стремится к $1-\Phi\bigl(-f(q_u)t/\sqrt{u(1-u)}\bigr)=\Phi\bigl(t/\sigma_u\bigr)$, $\sigma_u=\sqrt{u(1-u)}/f(q_u)$, что и требовалось. Сходимость $S_n$ к $N(0,1)$ при меняющемся $p_n\to u$ — теорема Муавра–Лапласа для схемы серий; она следует из неравенства Берри–Эссеена (гл. 8), которое здесь принимаем без доказательства. $\blacksquare$

Отсюда **асимптотическая относительная эффективность** медианы относительно среднего (при конечной дисперсии) — отношение асимптотических дисперсий:
$$\mathrm{ARE}(\text{медиана}:\text{среднее})=\frac{\sigma^2}{1/(4f(m)^2)}=4f(m)^2\sigma^2 .$$
Для нормального закона $f(m)=1/\sqrt{2\pi}$, $\sigma=1$, и ARE $=2/\pi$: медиане нужно в $\pi/2\approx1.57$ раза больше наблюдений для той же точности. Для лапласовского закона наоборот: ARE $=2$.

**Табл. 6.4. Выборочная медиана против выборочного среднего** (`check_06_order_stats.py`; $n=101$ — 20 000 повторений, $n=1001$ — 4000). $n\operatorname{Var}$ медианы сравнивается с $1/(4f(m)^2)$; ARE по Монте-Карло — $\operatorname{Var}\bar X/\operatorname{Var}(\text{медианы})$.

| Распределение | $1/(4f(m)^2)$ | $n\operatorname{Var}$ мед., $n=101$ | $n=1001$ | $\sigma^2$ | ARE теория | ARE MC, $n=1001$ |
|---|---|---|---|---|---|---|
| $N(0,1)$ | {{order_stats:are.0.nvar_median_theory|.4f}} | {{order_stats:are.0.nvar_median_101|.4f}} | {{order_stats:are.0.nvar_median_1001|.4f}} | {{order_stats:are.0.var|.4f}} | {{order_stats:are.0.ARE_theory|.4f}} | {{order_stats:are.0.ARE_mc_1001|.3f}} |
| Лаплас | {{order_stats:are.1.nvar_median_theory|.4f}} | {{order_stats:are.1.nvar_median_101|.4f}} | {{order_stats:are.1.nvar_median_1001|.4f}} | {{order_stats:are.1.var|.4f}} | {{order_stats:are.1.ARE_theory|.4f}} | {{order_stats:are.1.ARE_mc_1001|.3f}} |
| логистическое | {{order_stats:are.2.nvar_median_theory|.4f}} | {{order_stats:are.2.nvar_median_101|.4f}} | {{order_stats:are.2.nvar_median_1001|.4f}} | {{order_stats:are.2.var|.4f}} | {{order_stats:are.2.ARE_theory|.4f}} | {{order_stats:are.2.ARE_mc_1001|.3f}} |
| $t(5)$ | {{order_stats:are.3.nvar_median_theory|.4f}} | {{order_stats:are.3.nvar_median_101|.4f}} | {{order_stats:are.3.nvar_median_1001|.4f}} | {{order_stats:are.3.var|.4f}} | {{order_stats:are.3.ARE_theory|.4f}} | {{order_stats:are.3.ARE_mc_1001|.3f}} |
| $t(3)$ | {{order_stats:are.4.nvar_median_theory|.4f}} | {{order_stats:are.4.nvar_median_101|.4f}} | {{order_stats:are.4.nvar_median_1001|.4f}} | {{order_stats:are.4.var|.4f}} | {{order_stats:are.4.ARE_theory|.4f}} | {{order_stats:are.4.ARE_mc_1001|.3f}} |
| $U(0,1)$ | {{order_stats:are.5.nvar_median_theory|.4f}} | {{order_stats:are.5.nvar_median_101|.4f}} | {{order_stats:are.5.nvar_median_1001|.4f}} | {{order_stats:are.5.var|.4f}} | {{order_stats:are.5.ARE_theory|.4f}} | {{order_stats:are.5.ARE_mc_1001|.3f}} |
| Exp(1) | {{order_stats:are.6.nvar_median_theory|.4f}} | {{order_stats:are.6.nvar_median_101|.4f}} | {{order_stats:are.6.nvar_median_1001|.4f}} | {{order_stats:are.6.var|.4f}} | {{order_stats:are.6.ARE_theory|.4f}} | {{order_stats:are.6.ARE_mc_1001|.3f}} |
| Коши | {{order_stats:are.7.nvar_median_theory|.4f}} | {{order_stats:are.7.nvar_median_101|.4f}} | {{order_stats:are.7.nvar_median_1001|.4f}} | $\infty$ | $\infty$ | — |

Для $U(0,1)$ при $n=101$ медиана — это $X_{(51)}\sim\mathrm{Beta}(51,51)$, и точное значение $n\operatorname{Var}$ равно {{order_stats:are.5.nvar_median_exact_101|.4f}}. Для Лапласа сходимость медленная: у плотности в медиане излом. Для Коши среднее $n$ наблюдений снова имеет распределение Коши (гл. 5), и в окно $\pm0.6$ при $n=101$ оно попадает с вероятностью {{order_stats:are.7.share_mean_in_window|.4f}} (теория $\frac2\pi\operatorname{arctg}0.6={{order_stats:are.7.share_mean_in_window_theory|.4f}}$). Межквартильный размах медианы при этом {{order_stats:are.7.iqr_median_101|.3f}}, а среднего — {{order_stats:are.7.iqr_mean_101|.3f}} (рис. 6.4). Для квантиля 0.9 экспоненты при $n=1001$: $n\operatorname{Var}\hat Q={{order_stats:q90_exp_var.nvar_mc|.2f}}$ против асимптотического $0.9\cdot0.1/0.1^2={{order_stats:q90_exp_var.theory|.0f}}$.

**Вывод.** Медиана проигрывает среднему на нормальных данных около 36% эффективности ($1-2/\pi$), но выигрывает уже на $t(3)$ и на Лапласе, а на данных с тяжёлыми хвостами среднее бесполезно.

![](figures/fig04_median_vs_mean.png)

*Рис. 6.4.* Выборочные распределения среднего и медианы, $n=101$, 20 000 повторений. Слева: нормальные данные — среднее точнее, медиана близка к $N(0,\pi/(2n))$. Справа: данные Коши — медиана близка к $N(0,\pi^2/(4n))$, а среднее «размазано» по всей оси (в окно $\pm0.6$ попадает лишь треть средних). Данные: `check_06_order_stats.py` (`data/median_vs_mean.npz`).

## Устойчивость: точка срыва

> **Теорема 6.7 (точка срыва среднего и медианы).** Для выборки объёма $n=2r+1$ точка срыва среднего равна $1/n$, медианы — $(r+1)/n\to\frac12$. Точнее, если заменить любые $k\le r$ наблюдений произвольными значениями, медиана новой выборки останется в отрезке $[\min_ix_i,\max_ix_i]$ исходной выборки.

*Доказательство.* Среднее: замена одного наблюдения на $x_1+nA$ сдвигает среднее на $A$, и $A$ произвольно. Медиана — $(r+1)$-я порядковая статистика. После замены $k\le r$ наблюдений остаётся $n-k\ge r+1$ исходных. Среди новых значений не меньше $r+1$ исходных, а все они $\le\max x_i$; значит, не меньше $r+1$ значений не превосходят $\max x_i$, и $(r+1)$-я порядковая статистика $\le\max x_i$. Симметрично она $\ge\min x_i$. Если же заменить $r+1$ наименьших наблюдений на число $A$, больше всех исходных, то $r+1$ наибольших значений новой выборки равны $A$, и медиана равна $A$. $\blacksquare$

На выборке $n={{robust:breakdown.n}}$ (`check_06_robust.py`) минимальное число заменённых наблюдений, уводящее оценку за $\pm100$: среднее — {{robust:breakdown.mean}}, стандартное отклонение — {{robust:breakdown.sd}}, усечённое на 10% среднее — {{robust:breakdown.trim10}}, медиана — {{robust:breakdown.median}}, MAD — {{robust:breakdown.mad}}.

Точка срыва описывает худший случай. Типичное поведение при засорении показывает модель $(1-\varepsilon)N(0,1)+\varepsilon N(10,1)$: доля $\varepsilon$ наблюдений — грубые ошибки. Предел среднего равен $10\varepsilon$. Предел медианы $m_\varepsilon$ — корень уравнения $(1-\varepsilon)\Phi(m)+\varepsilon\Phi(m-10)=\frac12$, то есть приблизительно $\Phi^{-1}\bigl(1/(2(1-\varepsilon))\bigr)$.

**Табл. 6.5. Засорение $(1-\varepsilon)N(0,1)+\varepsilon N(10,1)$, $n=100$, 5000 повторений** (`check_06_robust.py`). Оценки центра — среднее значение оценки (цель — 0); оценки масштаба — среднее значение (цель — 1).

| $\varepsilon$ | среднее | усечённое 10% | медиана | предел $m_\varepsilon$ | $s$ | $1.4826\cdot$MAD | IQR/1.349 |
|---|---|---|---|---|---|---|---|
| 0 | {{robust:contamination.0.mean.avg|.4f}} | {{robust:contamination.0.trim10.avg|.4f}} | {{robust:contamination.0.median.avg|.4f}} | {{robust:contamination.0.median_limit|.4f}} | {{robust:contamination.0.sd|.3f}} | {{robust:contamination.0.mad|.3f}} | {{robust:contamination.0.iqr|.3f}} |
| 0.01 | {{robust:contamination.1.mean.avg|.4f}} | {{robust:contamination.1.trim10.avg|.4f}} | {{robust:contamination.1.median.avg|.4f}} | {{robust:contamination.1.median_limit|.4f}} | {{robust:contamination.1.sd|.3f}} | {{robust:contamination.1.mad|.3f}} | {{robust:contamination.1.iqr|.3f}} |
| 0.05 | {{robust:contamination.2.mean.avg|.4f}} | {{robust:contamination.2.trim10.avg|.4f}} | {{robust:contamination.2.median.avg|.4f}} | {{robust:contamination.2.median_limit|.4f}} | {{robust:contamination.2.sd|.3f}} | {{robust:contamination.2.mad|.3f}} | {{robust:contamination.2.iqr|.3f}} |
| 0.1 | {{robust:contamination.3.mean.avg|.4f}} | {{robust:contamination.3.trim10.avg|.4f}} | {{robust:contamination.3.median.avg|.4f}} | {{robust:contamination.3.median_limit|.4f}} | {{robust:contamination.3.sd|.3f}} | {{robust:contamination.3.mad|.3f}} | {{robust:contamination.3.iqr|.3f}} |
| 0.2 | {{robust:contamination.4.mean.avg|.4f}} | {{robust:contamination.4.trim10.avg|.4f}} | {{robust:contamination.4.median.avg|.4f}} | {{robust:contamination.4.median_limit|.4f}} | {{robust:contamination.4.sd|.3f}} | {{robust:contamination.4.mad|.3f}} | {{robust:contamination.4.iqr|.3f}} |
| 0.3 | {{robust:contamination.5.mean.avg|.4f}} | {{robust:contamination.5.trim10.avg|.4f}} | {{robust:contamination.5.median.avg|.4f}} | {{robust:contamination.5.median_limit|.4f}} | {{robust:contamination.5.sd|.3f}} | {{robust:contamination.5.mad|.3f}} | {{robust:contamination.5.iqr|.3f}} |

При $\varepsilon\le0.1$ медиана по Монте-Карло совпадает с пределом $m_\varepsilon$ в пределах погрешности. При $\varepsilon=0.2$ и $0.3$ она заметно выше предела ($z={{robust:contamination.4.median.z_vs_limit|.1f}}$ и ${{robust:contamination.5.median.z_vs_limit|.1f}}$): при $n=100$ сказывается конечная выборка, а $m_\varepsilon$ — лишь асимптотика. Цена устойчивости видна в строке $\varepsilon=0$: RMSE медианы {{robust:contamination.0.median.rmse|.4f}} против {{robust:contamination.0.mean.rmse|.4f}} у среднего (ср. ARE $=2/\pi$). Но уже при $\varepsilon=0.01$ RMSE среднего равна {{robust:contamination.1.mean.rmse|.4f}}, а медианы — {{robust:contamination.1.median.rmse|.4f}}. Усечённое среднее держится, пока доля выбросов меньше доли усечения, и ломается при $\varepsilon\ge0.2$. У IQR точка срыва 25%: при $\varepsilon=0.2$ он завышен вдвое, при $\varepsilon=0.3$ — в шесть раз. MAD (точка срыва 50%) растёт плавно.

![](figures/fig05_robust.png)

*Рис. 6.5.* Засорение $(1-\varepsilon)N(0,1)+\varepsilon N(10,1)$, $n=100$: средние значения оценок центра (слева) и масштаба (справа) в зависимости от $\varepsilon$. Пунктир слева — асимптотический предел медианы $m_\varepsilon$. Данные: `check_06_robust.py` (`data/contamination.npz`).

# 6.5 Вывод рабочих формул

## Квантили через обращение CDF

Если $F$ непрерывна и строго возрастает, $Q=F^{-1}$, и квантиль находится решением $F(x)=u$:

- экспоненциальное: $1-e^{-\lambda x}=u\Rightarrow Q(u)=-\ln(1-u)/\lambda$; медиана $\ln2/\lambda$ — это «период полураспада»;
- Вейбулла: $Q(u)=\lambda\bigl(-\ln(1-u)\bigr)^{1/k}$; Парето: $Q(u)=x_m(1-u)^{-1/\alpha}$; Коши: $Q(u)=\operatorname{tg}\bigl(\pi(u-\frac12)\bigr)$; арксинус: $Q(u)=\sin^2(\pi u/2)$;
- нормальное: $Q(u)=\mu+\sigma z_u$, где $z_u=\Phi^{-1}(u)$ считается численно ($z_{0.75}\approx0.6745$, поэтому IQR $\approx1.349\sigma$);
- логнормальное: по Th. 6.2 $Q(u)=e^{\mu+\sigma z_u}$, медиана $e^\mu$, а среднее $e^{\mu+\sigma^2/2}$ и мода $e^{\mu-\sigma^2}$ (максимум плотности, найденный дифференцированием $\ln f$).

**Сдвиг и масштаб:** $Q_{a+bX}(u)=a+bQ_X(u)$ при $b>0$ (Th. 6.2), так что IQR и MAD масштабируются как $\lvert b\rvert$. Для нормального закона $\mathrm{MAD}=z_{0.75}\sigma$, отсюда устойчивая оценка $\hat\sigma=\mathrm{MAD}/z_{0.75}={{robust:constants.c_mad|.4f}}\cdot\mathrm{MAD}$ и $\hat\sigma=\mathrm{IQR}/(2z_{0.75})=\mathrm{IQR}/{{robust:constants.c_iqr|.4f}}$ (`check_06_robust.py`).

**Табл. 6.6. Центр, разброс и «типичность» распределений** (`check_06_definitions.py`). Медиана: формула, `scipy.stats` и выборочная медиана $10^5$ наблюдений ($z$ — по асимптотике Th. 6.6, максимум по таблице $\lvert z\rvert={{definitions:max_abs_median_z|.2f}}$). Мода — формула, проверенная численной максимизацией плотности.

| Распределение | $\mathbb E X$ | медиана | выб. медиана | мода | $Q(1/4)$ | $Q(3/4)$ | $P(X<\mathbb E X)$ |
|---|---|---|---|---|---|---|---|
| $N(0,1)$ | 0 | {{definitions:table.0.median_scipy|.4f}} | {{definitions:table.0.median_mc|.4f}} | 0 | {{definitions:table.0.q25|.4f}} | {{definitions:table.0.q75|.4f}} | {{definitions:table.0.P_below_mean|.4f}} |
| Exp(1) | 1 | {{definitions:table.1.median_scipy|.4f}} | {{definitions:table.1.median_mc|.4f}} | 0 | {{definitions:table.1.q25|.4f}} | {{definitions:table.1.q75|.4f}} | {{definitions:table.1.P_below_mean|.4f}} |
| LogN(0, 1) | {{definitions:table.2.mean|.4f}} | {{definitions:table.2.median_scipy|.4f}} | {{definitions:table.2.median_mc|.4f}} | {{definitions:table.2.mode_numeric|.4f}} | {{definitions:table.2.q25|.4f}} | {{definitions:table.2.q75|.4f}} | {{definitions:table.2.P_below_mean|.4f}} |
| Gamma(2) | 2 | {{definitions:table.3.median_scipy|.4f}} | {{definitions:table.3.median_mc|.4f}} | {{definitions:table.3.mode_numeric|.4f}} | {{definitions:table.3.q25|.4f}} | {{definitions:table.3.q75|.4f}} | {{definitions:table.3.P_below_mean|.4f}} |
| Weibull(1.5) | {{definitions:table.4.mean|.4f}} | {{definitions:table.4.median_scipy|.4f}} | {{definitions:table.4.median_mc|.4f}} | {{definitions:table.4.mode_numeric|.4f}} | {{definitions:table.4.q25|.4f}} | {{definitions:table.4.q75|.4f}} | {{definitions:table.4.P_below_mean|.4f}} |
| Beta(2, 5) | {{definitions:table.5.mean|.4f}} | {{definitions:table.5.median_scipy|.4f}} | {{definitions:table.5.median_mc|.4f}} | {{definitions:table.5.mode_numeric|.4f}} | {{definitions:table.5.q25|.4f}} | {{definitions:table.5.q75|.4f}} | {{definitions:table.5.P_below_mean|.4f}} |
| $t(3)$ | 0 | {{definitions:table.6.median_scipy|.4f}} | {{definitions:table.6.median_mc|.4f}} | 0 | {{definitions:table.6.q25|.4f}} | {{definitions:table.6.q75|.4f}} | {{definitions:table.6.P_below_mean|.4f}} |
| Коши | нет | {{definitions:table.7.median_scipy|.4f}} | {{definitions:table.7.median_mc|.4f}} | 0 | {{definitions:table.7.q25|.4f}} | {{definitions:table.7.q75|.4f}} | — |
| Парето($\alpha=2$) | {{definitions:table.8.mean|.4f}} | {{definitions:table.8.median_scipy|.4f}} | {{definitions:table.8.median_mc|.4f}} | 1 | {{definitions:table.8.q25|.4f}} | {{definitions:table.8.q75|.4f}} | {{definitions:table.8.P_below_mean|.4f}} |
| арксинус | {{definitions:table.9.mean|.4f}} | {{definitions:table.9.median_scipy|.4f}} | {{definitions:table.9.median_mc|.4f}} | нет ($f\to\infty$ при $x\to0,1$) | {{definitions:table.9.q25|.4f}} | {{definitions:table.9.q75|.4f}} | {{definitions:table.9.P_below_mean|.4f}} |
| Пуассон(3.5) | {{definitions:table.10.mean|.1f}} | {{definitions:table.10.median_scipy|.0f}} | {{definitions:table.10.median_mc|.0f}} | {{definitions:table.10.mode_numeric|.0f}} | {{definitions:table.10.q25|.0f}} | {{definitions:table.10.q75|.0f}} | {{definitions:table.10.P_below_mean|.4f}} |

Последний столбец сверен с долей наблюдений ниже среднего в тех же выборках (95% интервалы Клоппера–Пирсона; все покрывают точное значение, см. приложение). У всех правоскошенных распределений таблицы ниже среднего оказывается больше половины значений: у LogN(0, 1) — {{definitions:table.2.P_below_mean|pct}}, у Парето — {{definitions:table.8.P_below_mean|pct}}. Неравенство Th. 6.4 проверено для всех строк с конечной дисперсией.

## Выборочные квантили: какое из девяти определений?

Все определения Хайндмана–Фэна имеют вид $\hat Q(u)=(1-\gamma)X_{(j)}+\gamma X_{(j+1)}$, где $j=\lfloor nu+m\rfloor$, $\gamma=nu+m-j$, а сдвиг $m$ зависит от типа: тип 4 — $m=0$, тип 5 — $\frac12$, тип 6 — $u$, тип 7 — $1-u$, тип 8 — $(u+1)/3$, тип 9 — $u/4+3/8$; типы 1–3 — ступенчатые варианты без интерполяции. Тип 7 — значение по умолчанию в `numpy.quantile` (`method="linear"`). Скрипт `check_06_empirical.py` реализует все девять формул вручную и сверяет с `numpy.quantile` на 2000 случайных выборках и 19 уровнях: {{empirical:total_checked|grp}} совпадений, расхождений {{empirical:total_violations}}.

**Табл. 6.7. Девять выборочных квантилей одной выборки** $n=10$: {{empirical:sample10.0}}, {{empirical:sample10.1}}, {{empirical:sample10.2}}, {{empirical:sample10.3}}, {{empirical:sample10.4}}, {{empirical:sample10.5}}, {{empirical:sample10.6}}, {{empirical:sample10.7}}, {{empirical:sample10.8}}, {{empirical:sample10.9}} (`check_06_empirical.py`).

| Тип | `method` в numpy | $u=0.1$ | $u=0.5$ | $u=0.9$ |
|---|---|---|---|---|
| 1 | `{{empirical:types_table.0.method}}` | {{empirical:types_table.0.0.1|.2f}} | {{empirical:types_table.0.0.5|.2f}} | {{empirical:types_table.0.0.9|.2f}} |
| 2 | `{{empirical:types_table.1.method}}` | {{empirical:types_table.1.0.1|.2f}} | {{empirical:types_table.1.0.5|.2f}} | {{empirical:types_table.1.0.9|.2f}} |
| 3 | `{{empirical:types_table.2.method}}` | {{empirical:types_table.2.0.1|.2f}} | {{empirical:types_table.2.0.5|.2f}} | {{empirical:types_table.2.0.9|.2f}} |
| 4 | `{{empirical:types_table.3.method}}` | {{empirical:types_table.3.0.1|.2f}} | {{empirical:types_table.3.0.5|.2f}} | {{empirical:types_table.3.0.9|.2f}} |
| 5 | `{{empirical:types_table.4.method}}` | {{empirical:types_table.4.0.1|.2f}} | {{empirical:types_table.4.0.5|.2f}} | {{empirical:types_table.4.0.9|.2f}} |
| 6 | `{{empirical:types_table.5.method}}` | {{empirical:types_table.5.0.1|.2f}} | {{empirical:types_table.5.0.5|.2f}} | {{empirical:types_table.5.0.9|.2f}} |
| 7 | `{{empirical:types_table.6.method}}` | {{empirical:types_table.6.0.1|.2f}} | {{empirical:types_table.6.0.5|.2f}} | {{empirical:types_table.6.0.9|.2f}} |
| 8 | `{{empirical:types_table.7.method}}` | {{empirical:types_table.7.0.1|.2f}} | {{empirical:types_table.7.0.5|.2f}} | {{empirical:types_table.7.0.9|.2f}} |
| 9 | `{{empirical:types_table.8.method}}` | {{empirical:types_table.8.0.1|.2f}} | {{empirical:types_table.8.0.5|.2f}} | {{empirical:types_table.8.0.9|.2f}} |

На малых выборках разные программы дают разные ответы: оценка квантиля 0.9 по этой выборке колеблется от {{empirical:types_table.0.0.9|.2f}} до {{empirical:types_table.5.0.9|.2f}}. При больших $n$ различия исчезают (все типы отличаются меньше чем на расстояние между соседними порядковыми статистиками).

**Табл. 6.8. Смещение оценок квантиля 0.9 для Exp(1)** ($q_{0.9}={{empirical:q_true|.4f}}$; $10^5$ выборок, `check_06_empirical.py`): смещение в шкале $x$ и в шкале вероятностей $\mathbb E F(\hat Q)-0.9$.

| Тип | смещение $x$, $n=10$ | $\mathbb E F(\hat Q)-0.9$, $n=10$ | RMSE, $n=10$ | смещение $x$, $n=50$ | $\mathbb E F(\hat Q)-0.9$, $n=50$ |
|---|---|---|---|---|---|
| 1 | {{empirical:bias_q90_exp.10.inverted_cdf.bias_x|.3f}} | {{empirical:bias_q90_exp.10.inverted_cdf.bias_p|.4f}} | {{empirical:bias_q90_exp.10.inverted_cdf.rmse|.3f}} | {{empirical:bias_q90_exp.50.inverted_cdf.bias_x|.3f}} | {{empirical:bias_q90_exp.50.inverted_cdf.bias_p|.4f}} |
| 5 | {{empirical:bias_q90_exp.10.hazen.bias_x|.3f}} | {{empirical:bias_q90_exp.10.hazen.bias_p|.4f}} | {{empirical:bias_q90_exp.10.hazen.rmse|.3f}} | {{empirical:bias_q90_exp.50.hazen.bias_x|.3f}} | {{empirical:bias_q90_exp.50.hazen.bias_p|.4f}} |
| 6 | {{empirical:bias_q90_exp.10.weibull.bias_x|.3f}} | {{empirical:bias_q90_exp.10.weibull.bias_p|.4f}} | {{empirical:bias_q90_exp.10.weibull.rmse|.3f}} | {{empirical:bias_q90_exp.50.weibull.bias_x|.3f}} | {{empirical:bias_q90_exp.50.weibull.bias_p|.4f}} |
| 7 | {{empirical:bias_q90_exp.10.linear.bias_x|.3f}} | {{empirical:bias_q90_exp.10.linear.bias_p|.4f}} | {{empirical:bias_q90_exp.10.linear.rmse|.3f}} | {{empirical:bias_q90_exp.50.linear.bias_x|.3f}} | {{empirical:bias_q90_exp.50.linear.bias_p|.4f}} |
| 8 | {{empirical:bias_q90_exp.10.median_unbiased.bias_x|.3f}} | {{empirical:bias_q90_exp.10.median_unbiased.bias_p|.4f}} | {{empirical:bias_q90_exp.10.median_unbiased.rmse|.3f}} | {{empirical:bias_q90_exp.50.median_unbiased.bias_x|.3f}} | {{empirical:bias_q90_exp.50.median_unbiased.bias_p|.4f}} |

Тип 6 почти несмещён в шкале вероятностей: он опирается на равенство $\mathbb E F(X_{(k)})=k/(n+1)$ (Th. 6.5 для $U(0,1)$). Тип 7, используемый по умолчанию, при $n=10$ занижает квантиль 0.9 экспоненты на {{empirical:bias_q90_exp.10.linear.bias_x|.3f}}, но имеет наименьшую RMSE. Ни один тип не лучший сразу во всех смыслах.

**Стандартная ошибка выборочного квантиля** по Th. 6.6 — $\sqrt{u(1-u)/n}/f(q_u)$. Она требует оценки плотности в квантиле, что само по себе ненадёжно. Поэтому для интервальной оценки лучше Следствие 6.1 (точное, без плотности) или бутстреп (гл. 17).

## Мода и порядок «мода — медиана — среднее»

**Оценка моды по выборке неустойчива.** По $10^4$ наблюдениям логнормальной модели доходов ($\sigma=0.8$, истинная мода {{skew_mode:mode_estimation.true_mode|grp}}) argmax ядерной оценки плотности даёт {{skew_mode:mode_estimation.kde.bw_0.5|grp}}, {{skew_mode:mode_estimation.kde.bw_1|grp}} и {{skew_mode:mode_estimation.kde.bw_2|grp}} при ширине окна $0.5$, $1$ и $2$ от правила Скотта. Argmax гистограммы даёт {{skew_mode:mode_estimation.hist.20|grp}}, {{skew_mode:mode_estimation.hist.50|grp}} и {{skew_mode:mode_estimation.hist.200|grp}} при 20, 50 и 200 бинах. Выборочная медиана тех же данных — {{skew_mode:mode_estimation.median_sample|grp}} при истинной 50 000. Кроме того, мода **не эквивариантна**: мода $\ln X$ равна $\mu$, и $e^{\mu}=$ 50 000, а мода самого $X$ — $e^{\mu-\sigma^2}$. Плотность меняется при замене переменной на множитель $\lvert dx/dy\rvert$ (гл. 4), и её максимум сдвигается.

**Правило Пирсона.** Для умеренно скошенных унимодальных распределений часто выполняется приближение «среднее − мода ≈ 3·(среднее − медиана)». Это эмпирика, а не теорема.

**Табл. 6.9. Gamma(k): мода $k-1$, медиана, среднее $k$** (`check_06_skew_mode.py`; медиана — `scipy.stats.gamma.ppf`; приближение $k-\frac13+\frac{8}{405k}$ проверено численно, принимаем без вывода).

| $k$ | $\gamma_1=2/\sqrt k$ | медиана | $k-\frac13+\frac8{405k}$ | (среднее − мода)/(среднее − медиана) |
|---|---|---|---|---|
| 1 | {{skew_mode:gamma_pearson.0.skew|.3f}} | {{skew_mode:gamma_pearson.0.median|.4f}} | {{skew_mode:gamma_pearson.0.median_approx|.4f}} | {{skew_mode:gamma_pearson.0.ratio|.3f}} |
| 2 | {{skew_mode:gamma_pearson.1.skew|.3f}} | {{skew_mode:gamma_pearson.1.median|.4f}} | {{skew_mode:gamma_pearson.1.median_approx|.4f}} | {{skew_mode:gamma_pearson.1.ratio|.3f}} |
| 5 | {{skew_mode:gamma_pearson.3.skew|.3f}} | {{skew_mode:gamma_pearson.3.median|.4f}} | {{skew_mode:gamma_pearson.3.median_approx|.4f}} | {{skew_mode:gamma_pearson.3.ratio|.3f}} |
| 10 | {{skew_mode:gamma_pearson.4.skew|.3f}} | {{skew_mode:gamma_pearson.4.median|.4f}} | {{skew_mode:gamma_pearson.4.median_approx|.4f}} | {{skew_mode:gamma_pearson.4.ratio|.3f}} |
| 100 | {{skew_mode:gamma_pearson.6.skew|.3f}} | {{skew_mode:gamma_pearson.6.median|.4f}} | {{skew_mode:gamma_pearson.6.median_approx|.4f}} | {{skew_mode:gamma_pearson.6.ratio|.3f}} |

**«Положительная асимметрия ⇒ мода < медиана < среднее» — неверно.** Два контрпримера (`check_06_skew_mode.py`):

- **(a)** Распределение Вейбулла с параметром формы $k$. Среднее равно медиане при $k={{skew_mode:weibull.k_mean_eq_median|.4f}}$, асимметрия обращается в ноль при $k={{skew_mode:weibull.k_skew_zero|.4f}}$. Между этими значениями $\gamma_1>0$, но среднее **меньше** медианы. При $k=3.5$: $\gamma_1={{skew_mode:weibull.skew|.4f}}$, среднее {{skew_mode:weibull.mean|.4f}}, медиана {{skew_mode:weibull.median|.4f}}, мода {{skew_mode:weibull.mode|.4f}} — порядок полностью обратный (рис. 6.6).
- **(b)** Дискретное: $P(X=0)={{skew_mode:discrete_counter.pmf.0|frac}}$, $P(X=1)={{skew_mode:discrete_counter.pmf.1|frac}}$, $P(X=2)=P(X=3)={{skew_mode:discrete_counter.pmf.2|frac}}$. Точно: $\mu_3={{skew_mode:discrete_counter.mu3|frac}}>0$ ($\gamma_1\approx{{skew_mode:discrete_counter.skew|.3f}}$), а среднее ${{skew_mode:discrete_counter.mean|frac}}$ меньше медианы {{skew_mode:discrete_counter.median}}.

Знак $\gamma_1$ — это знак $\mathbb E Z^3$, и он определяется хвостами, а порядок среднего и медианы — балансом масс около центра. Это разные свойства.

![](figures/fig06_order.png)

*Рис. 6.6.* Слева: Weibull($k$) — асимметрия $\gamma_1$ и разность «среднее − медиана» (×10); в закрашенной полосе $\gamma_1>0$, но среднее меньше медианы. Справа: отношение (среднее − мода)/(среднее − медиана) для Gamma($k$) стремится к 3 (правило Пирсона). Данные: `check_06_skew_mode.py`.

## Границы применимости

- **Медиана и квантили существуют всегда**, для любого распределения; среднее — только при $\mathbb E\lvert X\rvert<\infty$.
- **Единственность.** Квантиль может быть отрезком (Th. 6.1). Для дискретных данных и малых выборок разумно сообщать, какое соглашение использовано.
- **Th. 6.6** требует $f(q_u)>0$. Для дискретных данных, у которых квантиль попадает на атом, выборочный квантиль со временем просто совпадает с атомом, и нормального приближения нет.
- **Независимость.** Следствие 6.1 и Th. 6.6 используют независимость наблюдений. Для временных рядов число наблюдений ниже квантиля не биномиально, и интервалы теряют покрытие (пример 6.6).
- **Мода** имеет смысл для дискретных данных и для гладких плотностей; по выборке она оценивается плохо и зависит от параметризации.
- **Крайние квантили** ($u$ близко к 0 или 1) по выборке объёма $n$ оцениваются плохо, если $nu$ или $n(1-u)$ мало: за пределами $X_{(n)}$ выборка ничего не знает (задача К5; теория экстремальных значений — вне этой главы).

# 6.6 Разобранные примеры

## Пример 6.1 (канонический): кость, экспонента, нормальное распределение

**Кость.** $F(x)=\lfloor x\rfloor/6$ на $[0,6]$. Уровень $\frac12$ достигается на горизонтальном участке $[3,4)$, так что медиана — любое число из $[{{definitions:die_median_set.0}},{{definitions:die_median_set.1}}]$ (Th. 6.1, табл. 6.1), а $\mathbb E\lvert X-c\rvert$ равно {{definitions:die_E_abs.3|frac}} для всех $c\in[3,4]$ и {{definitions:die_E_abs.2|frac}} при $c=2$ или $c=5$ (Th. 6.3, рис. 6.2). Мода не единственна — все шесть граней.

**Экспонента.** Время до распада атома $T\sim\mathrm{Exp}(\lambda)$. Медиана $\ln2/\lambda$ — это период полураспада: половина атомов распадается раньше. Среднее время жизни $1/\lambda$ больше медианы, и до среднего не доживает $1-e^{-1}\approx{{definitions:table.1.P_below_mean|pct}}$ атомов. Квартили $\ln(4/3)/\lambda$ и $\ln4/\lambda$, IQR $=\ln3/\lambda$ (задача З1).

**Нормальное.** $Q(u)=\mu+\sigma z_u$. Квартили $\mu\pm{{definitions:table.0.q75|.4f}}\sigma$, IQR $={{definitions:table.0.iqr|.4f}}\sigma$. Среднее, медиана и мода совпадают — исключение, а не правило.

## Пример 6.2 (реальная жизнь): доходы и осадки — когда «средний» не типичен

**Доходы.** Распределение доходов скошено вправо; логнормальная модель — стандартное первое приближение. Модель: медиана 50 000, $\ln X\sim N(\ln50000,\sigma^2)$. По Th. 6.2 медиана — $e^\mu$; среднее $e^{\mu+\sigma^2/2}$; мода $e^{\mu-\sigma^2}$; доля людей ниже среднего $P(\ln X<\mu+\sigma^2/2)=\Phi(\sigma/2)$. Доля всего дохода у верхних 10%: $1-\Phi(z_{0.9}-\sigma)$ (выводится заменой $x=e^{\mu+\sigma z}$ в $\int_{q_{0.9}}^\infty xf(x)\,dx$, проверено квадратурой).

**Табл. 6.10. Логнормальная модель доходов, медиана 50 000** (`check_06_skew_mode.py`; Монте-Карло — $10^6$ человек).

| $\sigma$ | мода | медиана | среднее | ниже среднего: $\Phi(\sigma/2)$ | MC | доход верхних 10% | MC |
|---|---|---|---|---|---|---|---|
| 0.5 | {{skew_mode:income.0.mode|grp}} | {{skew_mode:income.0.median|grp}} | {{skew_mode:income.0.mean|grp}} | {{skew_mode:income.0.P_below_mean|.4f}} | {{skew_mode:income.0.P_below_mean_mc|.4f}} | {{skew_mode:income.0.top10_share|.4f}} | {{skew_mode:income.0.top10_share_mc|.4f}} |
| 0.8 | {{skew_mode:income.1.mode|grp}} | {{skew_mode:income.1.median|grp}} | {{skew_mode:income.1.mean|grp}} | {{skew_mode:income.1.P_below_mean|.4f}} | {{skew_mode:income.1.P_below_mean_mc|.4f}} | {{skew_mode:income.1.top10_share|.4f}} | {{skew_mode:income.1.top10_share_mc|.4f}} |
| 1.2 | {{skew_mode:income.2.mode|grp}} | {{skew_mode:income.2.median|grp}} | {{skew_mode:income.2.mean|grp}} | {{skew_mode:income.2.P_below_mean|.4f}} | {{skew_mode:income.2.P_below_mean_mc|.4f}} | {{skew_mode:income.2.top10_share|.4f}} | {{skew_mode:income.2.top10_share_mc|.4f}} |

Чем сильнее неравенство ($\sigma$), тем дальше среднее от типичного дохода. Поэтому статистические службы публикуют медианный доход, а фраза «средняя зарплата выросла» может означать, что выросли доходы верхних 10%. Числа таблицы относятся к модели с заданными параметрами, а не к конкретной стране.

**Осадки.** Модель гл. 4–5: сухо с вероятностью 0.6, во влажный день — Exp со средним 4 мм. CDF имеет скачок 0.6 в нуле, поэтому $Q(u)=0$ при $u\le0.6$ и $Q(u)=-4\ln\bigl((1-u)/0.4\bigr)$ при $u>0.6$:

- медиана {{definitions:rain.q50|.0f}} мм, среднее {{definitions:rain.mean|.1f}} мм, ниже среднего {{definitions:rain.P_below_mean|pct}} дней;
- $Q(0.75)={{definitions:rain.q75|.2f}}$, $Q(0.9)={{definitions:rain.q90|.2f}}$, $Q(0.99)={{definitions:rain.q99|.2f}}$ мм.

Для проектирования водостока нужен не средний, а «один раз в сто дней» уровень — квантиль. Значения проверены как минимумы пинбол-потери (табл. 6.2).

## Пример 6.3 (устойчивость): одна ошибка ввода

Пусть оператор ввёл 1 000 000 вместо 1.0 в выборке из 101 измерения. Среднее и стандартное отклонение ломаются от одной ошибки, медиана и MAD выдерживают до 50 (Th. 6.7). При случайных грубых ошибках с долей 1% RMSE среднего вырастает с {{robust:contamination.0.mean.rmse|.3f}} до {{robust:contamination.1.mean.rmse|.3f}}, а медианы — лишь с {{robust:contamination.0.median.rmse|.3f}} до {{robust:contamination.1.median.rmse|.3f}} (табл. 6.5). Практическое правило: считать и среднее, и медиану. Если они сильно расходятся (в единицах $1.4826\cdot$MAD), смотреть на данные, а не выбирать «удобную» цифру.

## Пример 6.4 (ML): квантильная регрессия и интервалы прогноза

Данные: $x\sim U(0,2)$, $y=1+2x+(0.5+x)\varepsilon$, где $\varepsilon=E-1$, $E\sim\mathrm{Exp}(1)$. Шум скошен и гетероскедастичен: разброс растёт с $x$. Истинный условный $u$-квантиль по Th. 6.2 равен $q_u(x)=1+2x+(0.5+x)c_u$, $c_u=-\ln(1-u)-1$; условное среднее — $1+2x$.

**Квантильная регрессия** ищет $\beta$, минимизирующие $\sum_i\rho_u(y_i-x_i^\top\beta)$ — выборочный аналог Th. 6.3 для условного распределения. Это задача линейного программирования: $\min\sum_i\bigl(ur_i^++(1-u)r_i^-\bigr)$ при $x_i^\top\beta+r_i^+-r_i^-=y_i$, $r^\pm\ge0$. Решение (`scipy.optimize.linprog`) совпадает по значению целевой функции с `sklearn.linear_model.QuantileRegressor` и `statsmodels` `QuantReg` (`check_06_quantreg.py`). Как и у выборочного квантиля, доля отрицательных остатков не больше $u$, а доля неположительных — не меньше $u$: при $u=0.5$ это {{quantreg:fits.0.5.frac_below|.4f}} и {{quantreg:fits.0.5.frac_at_or_below|.4f}}.

**Табл. 6.11. Квантильная регрессия, $n={{quantreg:n_train|grp}}$** (`check_06_quantreg.py`). Коэффициенты (свободный член, наклон) — оценка и истинное значение; покрытие 90% интервала — на тестовой выборке из {{quantreg:n_test|grp}} точек.

| | свободный член | истина | наклон | истина |
|---|---|---|---|---|
| $\hat q_{0.05}$ | {{quantreg:fits.0.05.beta.0|.3f}} | {{quantreg:fits.0.05.beta_true.0|.3f}} | {{quantreg:fits.0.05.beta.1|.3f}} | {{quantreg:fits.0.05.beta_true.1|.3f}} |
| $\hat q_{0.5}$ | {{quantreg:fits.0.5.beta.0|.3f}} | {{quantreg:fits.0.5.beta_true.0|.3f}} | {{quantreg:fits.0.5.beta.1|.3f}} | {{quantreg:fits.0.5.beta_true.1|.3f}} |
| $\hat q_{0.95}$ | {{quantreg:fits.0.95.beta.0|.3f}} | {{quantreg:fits.0.95.beta_true.0|.3f}} | {{quantreg:fits.0.95.beta.1|.3f}} | {{quantreg:fits.0.95.beta_true.1|.3f}} |
| МНК (среднее) | {{quantreg:ols.beta.0|.3f}} | 1 | {{quantreg:ols.beta.1|.3f}} | 2 |

| $x$ | покрытие $[\hat q_{0.05},\hat q_{0.95}]$ | ширина | покрытие МНК $\pm1.645s$ | ширина |
|---|---|---|---|---|
| $[0,0.5)$ | {{quantreg:coverage.by_x.0.qr|.3f}} | {{quantreg:coverage.by_x.0.qr_width|.2f}} | {{quantreg:coverage.by_x.0.ols|.3f}} | {{quantreg:coverage.by_x.0.ols_width|.2f}} |
| $[0.5,1)$ | {{quantreg:coverage.by_x.1.qr|.3f}} | {{quantreg:coverage.by_x.1.qr_width|.2f}} | {{quantreg:coverage.by_x.1.ols|.3f}} | {{quantreg:coverage.by_x.1.ols_width|.2f}} |
| $[1,1.5)$ | {{quantreg:coverage.by_x.2.qr|.3f}} | {{quantreg:coverage.by_x.2.qr_width|.2f}} | {{quantreg:coverage.by_x.2.ols|.3f}} | {{quantreg:coverage.by_x.2.ols_width|.2f}} |
| $[1.5,2]$ | {{quantreg:coverage.by_x.3.qr|.3f}} | {{quantreg:coverage.by_x.3.qr_width|.2f}} | {{quantreg:coverage.by_x.3.ols|.3f}} | {{quantreg:coverage.by_x.3.ols_width|.2f}} |
| всего | {{quantreg:coverage.overall.qr|.3f}} | | {{quantreg:coverage.overall.ols|.3f}} | |

Интервал МНК постоянной ширины в целом покрывает даже больше 90%, но условно — неверно: {{quantreg:coverage.by_x.0.ols|.3f}} там, где шум мал, и {{quantreg:coverage.by_x.3.ols|.3f}} там, где он велик. Квантильная регрессия даёт интервал, ширина которого растёт вместе с разбросом. Истинный интервал $[q_{0.05}(x),q_{0.95}(x)]$ покрывает на тесте {{quantreg:coverage.overall.true|.4f}} (сверка с 0.9: $z={{quantreg:true_interval_check.z|.2f}}$); недопокрытие квантильной регрессии (около 0.89) — цена оценивания по 2000 точкам.

Медианная регрессия и МНК оценивают **разные** функции: для скошенного шума условная медиана лежит ниже условного среднего на $(0.5+x)(1-\ln2)$. На тесте медианная регрессия выигрывает по средней абсолютной (пинбол) потере ({{quantreg:test_loss.pinball05_median_reg|.4f}} против {{quantreg:test_loss.pinball05_ols|.4f}}), а МНК — по квадратичной ({{quantreg:test_loss.mse_ols|.4f}} против {{quantreg:test_loss.mse_median_reg|.4f}}). Выбор потерь — это выбор того, что прогнозируем (ср. пример 5.7).

![](figures/fig07_quantreg.png)

*Рис. 6.7.* Квантильная регрессия ($u=0.05,0.5,0.95$) и МНК с интервалом $\pm1.645s$ на 600 точках обучающей выборки. Интервал МНК слишком широк слева и слишком узок справа. Данные: `check_06_quantreg.py` (`data/quantreg.npz`).

## Пример 6.5 (временные ряды): Value-at-Risk и проверка квантильного прогноза

В управлении рисками **VaR уровня $u$** — прогноз $u$-квантиля завтрашней доходности: «с вероятностью $1-u$ потери не превысят $-\mathrm{VaR}$». Моделируем доходности GARCH(1,1): $r_t=\sigma_tz_t$, $\sigma_t^2=\omega+\alpha r_{t-1}^2+\beta\sigma_{t-1}^2$ с $\omega=0.02$, $\alpha=0.08$, $\beta=0.9$. Шоки $z_t$ — $t(5)$, нормированные к единичной дисперсии. Эксцесс доходностей в выборке {{var:series.excess_r|.1f}} (у шоков — {{var:series.excess_z_theory|.0f}}): кластеры волатильности утяжеляют хвосты (гл. 19–20).

Квантильный прогноз проверяют по **пробоям** $I_t=\mathbf 1\{r_t<\mathrm{VaR}_t\}$. Если прогноз — истинный условный квантиль, то $I_t$ — независимые Бернулли($u$). Отсюда два теста: **Купика** (доля пробоев равна $u$; отношение правдоподобия $\chi^2_1$) и **Кристофферсена** (пробои не группируются; $\chi^2_1$ для марковской альтернативы).

**Табл. 6.12. VaR на 10 000 днях** (`check_06_var.py`; окно оценки 500 дней).

| Метод | доля пробоев, $u=0.01$ | $p$ Купика | $p$ независимости | доля пробоев, $u=0.05$ | $p$ Купика | $p$ независимости |
|---|---|---|---|---|---|---|
| нормальный, окно 500 | {{var:var.0.01.normal-500.rate|.4f}} | {{var:var.0.01.normal-500.kupiec_p|sci}} | {{var:var.0.01.normal-500.ind_p|.4f}} | {{var:var.0.05.normal-500.rate|.4f}} | {{var:var.0.05.normal-500.kupiec_p|.4f}} | {{var:var.0.05.normal-500.ind_p|.4f}} |
| историческое моделирование, 500 | {{var:var.0.01.hist-500.rate|.4f}} | {{var:var.0.01.hist-500.kupiec_p|.4f}} | {{var:var.0.01.hist-500.ind_p|.4f}} | {{var:var.0.05.hist-500.rate|.4f}} | {{var:var.0.05.hist-500.kupiec_p|.4f}} | {{var:var.0.05.hist-500.ind_p|.4f}} |
| истинная $\sigma_t$, нормальный квантиль | {{var:var.0.01.oracle-N.rate|.4f}} | {{var:var.0.01.oracle-N.kupiec_p|.4f}} | {{var:var.0.01.oracle-N.ind_p|.4f}} | {{var:var.0.05.oracle-N.rate|.4f}} | {{var:var.0.05.oracle-N.kupiec_p|sci}} | {{var:var.0.05.oracle-N.ind_p|.4f}} |
| истинный условный квантиль | {{var:var.0.01.oracle-t.rate|.4f}} | {{var:var.0.01.oracle-t.kupiec_p|.4f}} | {{var:var.0.01.oracle-t.ind_p|.4f}} | {{var:var.0.05.oracle-t.rate|.4f}} | {{var:var.0.05.oracle-t.kupiec_p|.4f}} | {{var:var.0.05.oracle-t.ind_p|.4f}} |

Что видно:

- **(a)** Только истинный условный квантиль проходит оба теста на обоих уровнях. Его доли пробоев {{var:var.0.01.oracle-t.rate|.4f}} и {{var:var.0.05.oracle-t.rate|.4f}} согласуются с 0.01 и 0.05 ($z={{var:var.0.01.oracle-t.check.z|.2f}}$ и ${{var:var.0.05.oracle-t.check.z|.2f}}$).
- **(b)** Нормальный квантиль даже при истинной волатильности ошибается **в разные стороны** на разных уровнях. Отношение квантилей нормированного $t(5)$ и нормального равно {{var:tail_ratio.0.01|.3f}} при $u=0.01$ и {{var:tail_ratio.0.05|.3f}} при $u=0.05$: тяжёлый хвост глубже на 1%, но мельче на 5%. Поэтому пробоев слишком много на 1% и слишком мало на 5%.
- **(c)** Историческое моделирование (выборочный квантиль окна) правильно по доле на 5%, но пробои группируются ($p$ независимости {{var:var.0.05.hist-500.ind_p|.4f}}). Окно 500 дней не успевает за волатильностью, и после пробоя вероятность следующего {{var:var.0.05.hist-500.p11|.3f}} вместо {{var:var.0.05.hist-500.p01|.3f}}.

![](figures/fig08_var.png)

*Рис. 6.8.* Последние 2000 дней: доходность, истинный условный 1%-квантиль, VaR исторического моделирования и нормальный VaR (окно 500); треугольники — пробои исторического VaR, они идут сериями в периоды высокой волатильности. Данные: `check_06_var.py` (`data/var_series.npz`).

## Пример 6.6 (хаос): квантили инвариантной меры и зависимость индикаторов

Орбита логистического отображения $x_{n+1}=4x_n(1-x_n)$ распределена по плотности арксинуса с CDF $F(x)=\frac2\pi\arcsin\sqrt x$ (гл. 4). Обращая, $Q(u)=\sin^2(\pi u/2)$ (проверено против `scipy.stats.arcsine.ppf`, максимальное расхождение {{chaos:Q_formula_max_err|sci}}).

**«Типичное» значение — самое редкое.** Медиана и среднее равны $\frac12$, но плотность там минимальна ($2/\pi$). Точно: $P(\lvert X-\frac12\rvert<0.05)={{chaos:typical.P_mid|.4f}}$, а $P(X<0.05\text{ или }X>0.95)={{chaos:typical.P_edges|.4f}}$; по орбите длины $10^7$ — {{chaos:typical.P_mid_orbit|.4f}} и {{chaos:typical.P_edges_orbit|.4f}}. IQR $=Q(3/4)-Q(1/4)={{chaos:typical.iqr|.4f}}$ — больше двух третей отрезка.

**Табл. 6.13. Квантили инвариантной меры и орбиты** (`check_06_chaos.py`, орбита $10^7$ шагов из $x_0=0.1234$).

| $u$ | 0.01 | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 | 0.99 |
|---|---|---|---|---|---|---|---|
| $\sin^2(\pi u/2)$ | {{chaos:orbit_quantiles.0.01.exact|.6f}} | {{chaos:orbit_quantiles.0.1.exact|.5f}} | {{chaos:orbit_quantiles.0.25.exact|.5f}} | {{chaos:orbit_quantiles.0.5.exact|.5f}} | {{chaos:orbit_quantiles.0.75.exact|.5f}} | {{chaos:orbit_quantiles.0.9.exact|.5f}} | {{chaos:orbit_quantiles.0.99.exact|.6f}} |
| орбита | {{chaos:orbit_quantiles.0.01.orbit|.6f}} | {{chaos:orbit_quantiles.0.1.orbit|.5f}} | {{chaos:orbit_quantiles.0.25.orbit|.5f}} | {{chaos:orbit_quantiles.0.5.orbit|.5f}} | {{chaos:orbit_quantiles.0.75.orbit|.5f}} | {{chaos:orbit_quantiles.0.9.orbit|.5f}} | {{chaos:orbit_quantiles.0.99.orbit|.6f}} |

**Медиана — «честная монетка».** Индикаторы $I_n=\mathbf 1\{x_n<\frac12\}$ при старте из инвариантной меры независимы и равновероятны. Это следует из сопряжения с отображением «палатка» $T(y)=2\min(y,1-y)$, сохраняющим равномерную меру: каждое из двух полуотрезков $T$ растягивает на весь $[0,1]$ вдвое, и набор первых $m$ значений $I_n$ задаёт отрезок длины $2^{-m}$. Полное доказательство — задача П2. Проверка по неперекрывающимся блокам орбиты: частоты всех $2^m$ слов длины $m=1,\dots,10$ согласуются с $2^{-m}$ (наименьший $p$-value критерия $\chi^2$ по десяти $m$ — {{chaos:words_min_p|.3f}}).

**Квантиль 0.1 — не монетка.** Если $x_n<q_{0.1}=Q(0.1)$, то $x_{n+1}=4x_n(1-x_n)<q_{0.1}$ тогда и только тогда, когда $x_n<x^*=(1-\sqrt{1-q_{0.1}})/2$. Поэтому
$$P(x_{n+1}<q_{0.1}\mid x_n<q_{0.1})=\frac{F(x^*)}{0.1}={{chaos:cond_q10.exact|.4f}}$$
(по орбите {{chaos:cond_q10.orbit|.4f}}) вместо безусловных 0.1: попав к краю, орбита задерживается там.

Последствие для статистики: на 20 000 орбитах длины 50 со старта из инвариантной меры число точек ниже медианы имеет среднее {{chaos:ensemble.B_med_mean|.2f}} и дисперсию {{chaos:ensemble.B_med_var|.2f}}, как у Bin(50, ½) (дисперсия {{chaos:ensemble.binom_var_med|.1f}}; согласие $\chi^2$: $p={{chaos:ensemble.chi2_med_p|.3f}}$). Число точек ниже $q_{0.1}$ имеет среднее {{chaos:ensemble.B_10_mean|.2f}}, но дисперсию {{chaos:ensemble.B_10_var|.2f}} вместо биномиальной {{chaos:ensemble.binom_var_10|.1f}}. Поэтому свободный от распределения ДИ для медианы $[X_{({{chaos:ensemble.ci_median.j}})},X_{({{chaos:ensemble.ci_median.k}})}]$ сохраняет покрытие ({{chaos:ensemble.ci_median.coverage|.4f}} при номинале {{chaos:ensemble.ci_median.nominal|.4f}}). ДИ для $q_{0.1}$, рассчитанный как для независимых данных ($[X_{({{chaos:ensemble.ci_q10.j}})},X_{({{chaos:ensemble.ci_q10.k}})}]$, номинал {{chaos:ensemble.ci_q10.nominal|.4f}}), на орбитах покрывает лишь {{chaos:ensemble.ci_q10.coverage|.4f}}. На независимых выборках из той же плотности его покрытие {{chaos:ensemble.ci_q10_iid.coverage|.4f}}. Формально это промах сверки ($z={{chaos:ensemble.ci_q10_iid.check.z|.2f}}$, номинал чуть выше 95% CI Монте-Карло); такие единичные промахи ожидаемы при десятках сверок (приложение), сид мы не подбирали.

![](figures/fig09_chaos.png)

*Рис. 6.9.* Слева: квантильная функция $\sin^2(\pi u/2)$ и выборочные квантили орбиты. Справа: распределение числа точек орбиты длины 50 ниже медианы (совпадает с Bin(50, ½)) и ниже $Q(0.1)$ (шире, чем Bin(50, 0.1)) по 20 000 орбитам. Данные: `check_06_chaos.py` (`data/chaos_quantiles.npz`).

# 6.7 Типичные ошибки и заблуждения

1. **«Среднее — это типичное значение».** Для скошенных и многомодальных распределений среднее может лежать там, где значений почти нет (рис. 6.1), а ниже среднего может оказаться большинство (табл. 6.6, 6.10).
2. **«При положительной асимметрии всегда мода < медиана < среднее».** Неверно: контрпримеры Вейбулла и дискретный (раздел 6.5).
3. **«Медиана всегда единственна».** Для дискретных распределений и выборок чётного объёма это отрезок (Th. 6.1); разные программы выбирают из него разные точки.
4. **«Выборочный квантиль определён однозначно».** Девять определений дают разные числа на малых выборках (табл. 6.7). В отчёте указывайте метод.
5. **«Медиана суммы — сумма медиан».** Неверно: для независимых $X,Y\sim\mathrm{Exp}(1)$ медиана $X+Y$ равна {{problems:k1.median_sum|.4f}}, а $2\ln2={{problems:k1.sum_of_medians|.4f}}$ (задача К1). Аддитивно только среднее.
6. **«Медиана всегда хуже среднего, потому что теряет информацию».** На нормальных данных — да (ARE $=2/\pi$). На данных с тяжёлыми хвостами или выбросами медиана точнее (табл. 6.4, 6.5).
7. **«Мода — устойчивая характеристика».** Оценка моды зависит от ширины окна и параметризации (раздел 6.5).
8. **Квантиль 99.9% по 500 наблюдениям.** Ожидаемое число наблюдений за этим квантилем — 0.5, и с вероятностью {{problems:k5.P_none_beyond|.3f}} их нет вовсе. Такой «выборочный квантиль» — это просто максимум выборки.
9. **ДИ для квантиля на зависимых данных.** Порядковые интервалы и формула Th. 6.6 предполагают независимость; для временных рядов покрытие падает (пример 6.6).
10. **Проверка VaR только по доле пробоев.** Правильная доля при группировке пробоев (табл. 6.12, историческое моделирование на 5%) — тоже провал прогноза.

# 6.8 Задачи для самостоятельного решения

Ответы проверены скриптом `check_06_problems.py`.

**Вычислительные (с ответами)**

**З1.** $X\sim$ Exp со средним 2. Найдите медиану, квартили, IQR и $P(X<\mathbb E X)$.
*Ответ:* медиана $2\ln2\approx{{problems:z1.median|.4f}}$; $Q(1/4)\approx{{problems:z1.q25|.4f}}$, $Q(3/4)\approx{{problems:z1.q75|.4f}}$; IQR $=2\ln3\approx{{problems:z1.iqr|.4f}}$; $P=1-e^{-1}\approx{{problems:z1.P_below_mean|.4f}}$.

**З2.** $S$ — сумма очков двух костей. Найдите множество медиан, моду и квартили $Q(1/4)$, $Q(3/4)$.
*Ответ:* $F(6)={{problems:z2.F6|frac}}$, $F(7)={{problems:z2.F7|frac}}$, медиана единственна и равна {{problems:z2.median_set.0}}; мода {{problems:z2.mode}}; $Q(1/4)={{problems:z2.q25}}$, $Q(3/4)={{problems:z2.q75}}$.

**З3.** В логнормальной модели медианный доход 40 000, средний 60 000. Найдите $\sigma$, моду и долю людей с доходом ниже среднего.
*Ответ:* $\sigma=\sqrt{2\ln1.5}\approx{{problems:z3.sigma|.4f}}$; мода $40000/2.25\approx$ {{problems:z3.mode|grp}}; доля $\Phi(\sigma/2)\approx{{problems:z3.P_below_mean|.4f}}$.

**З4.** Постройте свободный от распределения 95% ДИ для медианы при $n=25$: найдите наибольшее $j$, при котором $[X_{(j)},X_{(26-j)}]$ имеет покрытие не меньше 0.95, и само покрытие.
*Ответ:* $j={{problems:z4.j}}$, интервал $[X_{({{problems:z4.j}})},X_{({{problems:z4.k}})}]$, покрытие {{problems:z4.coverage|.4f}}. Монте-Карло на Gamma(3): {{problems:z4.check.p_hat|.4f}}.

**З5.** IQ имеет распределение $N(100,15^2)$. Найдите асимптотические стандартные ошибки выборочной медианы и выборочного среднего при $n=100$.
*Ответ:* медиана $15\sqrt{\pi/2}/10\approx{{problems:z5.se_median_asym|.3f}}$ (Монте-Карло {{problems:z5.se_median_mc|.3f}}); среднее $1.5$ (Монте-Карло {{problems:z5.se_mean_mc|.3f}}).

**Концептуальные (с указаниями)**

**К1.** Покажите на примере независимых $X,Y\sim\mathrm{Exp}(1)$, что медиана суммы не равна сумме медиан. *Указание:* $X+Y\sim$ Gamma(2), $P(X+Y\le t)=1-(1+t)e^{-t}$; решите уравнение численно.

**К2.** Для данных $\{1,2,3,10\}$ найдите все $c$, минимизирующие $\sum_i\lvert x_i-c\rvert$, и сравните со средним. *Указание:* Th. 6.3 для эмпирического распределения; наклон суммы равен $\#\{x_i<c\}-\#\{x_i>c\}$. (Скрипт: минимум {{problems:k2.min|frac}} на отрезке $[{{problems:k2.argmin_lo|frac}},{{problems:k2.argmin_hi|frac}}]$; в среднем {{problems:k2.mean|frac}} сумма равна {{problems:k2.sum_at_mean|frac}}.)

**К3.** Почему мода $\ln X$ не равна логарифму моды $X$, хотя медиана $\ln X$ равна логарифму медианы $X$? *Указание:* Th. 6.2 и формула плотности при замене переменной (гл. 4).

**К4.** Распределение $P(X=0)=4/9$, $P(X=1)=1/3$, $P(X=2)=P(X=3)=1/9$. Найдите среднее, медиану, моду и знак асимметрии. Как это согласуется с «правилом» о порядке моды, медианы и среднего? *Указание:* раздел 6.5.

**К5.** По 500 дневным доходностям нужно оценить 99.9%-квантиль потерь. Почему выборочный квантиль здесь почти бесполезен? *Указание:* найдите $P(\text{ни одного наблюдения за } q_{0.999})$ и ожидаемое число таких наблюдений; Th. 6.5.

**Повышенной сложности (без ответов)**

**П1.** Докажите Th. 6.2 для неубывающей непрерывной справа $g$ без предположения строгой монотонности (то есть с горизонтальными участками). Сформулируйте и докажите вариант для убывающей $g$ при разрывной $F$: что происходит с множеством квантилей?

**П2.** Докажите, что для логистического отображения со стартом из инвариантной меры индикаторы $\mathbf 1\{x_n<\frac12\}$ независимы и равновероятны. *План:* $x=\sin^2(\pi y/2)$ сопрягает $f$ с палаткой $T$; $T$ сохраняет меру Лебега; множество $y$ с заданными первыми $m$ символами — отрезок длины $2^{-m}$. Найдите условные вероятности $P(x_{n+1}<Q(u)\mid x_n<Q(u))$ для произвольного $u$ и проверьте результат по орбите.

**П3 (мини-проект).** Оцените квантильную регрессию для $u=0.05,0.1,\dots,0.95$ на данных примера 6.4 при $n=100$. Найдите, при каких $x$ оценённые квантильные линии пересекаются (нарушается монотонность по $u$), как часто это происходит при повторении эксперимента и как это исправить (перестановка Чернозукова, совместная оценка с ограничениями).

# 6.9 Вопросы для самопроверки

1. Дайте определение $u$-квантиля через $F(x-)$ и $F(x)$. Когда квантиль не единственен?
2. Почему медиана минимизирует $\mathbb E\lvert X-c\rvert$? Как выглядит производная $\mathbb E\rho_u(X-c)$ по $c$?
3. Почему квантили коммутируют с монотонными преобразованиями, а среднее и мода — нет?
4. Как построить ДИ для медианы, не зная распределения данных? Почему его покрытие не равно ровно 0.95?
5. От чего зависит асимптотическая дисперсия выборочной медианы? Когда медиана эффективнее среднего?
6. Что такое точка срыва? Чему она равна для среднего, медианы, усечённого среднего, MAD?
7. Верно ли, что при $\gamma_1>0$ среднее больше медианы? Приведите контрпример.
8. Почему среднее, медиану и моду нужно сообщать вместе для скошенных данных (доходы, осадки)?
9. Как проверить прогноз квантиля во временном ряду? Почему правильной доли пробоев недостаточно?
10. Почему ДИ для квантилей, построенные для независимых данных, теряют покрытие на зависимых, а для медианы орбиты логистического отображения — нет?

# 6.10 Что дальше

- **Гл. 7** — именные распределения: их квантильные функции (табл. 6.6) и генерация методом обратной функции (гл. 4).
- **Гл. 8 (ЦПТ)** — теорема Муавра–Лапласа в схеме серий, на которой держится Th. 6.6; неравенство Берри–Эссеена.
- **Гл. 9 (ЗБЧ)** — состоятельность выборочных квантилей (теорема Гливенко–Кантелли).
- **Гл. 11–13** — эффективность оценок (ARE из табл. 6.4), M-оценки, доверительные интервалы.
- **Гл. 14, 16** — $p$-value как квантиль; критерии на основе квантилей (QQ-график, Колмогоров–Смирнов, знаковый критерий для медианы).
- **Гл. 17 (бутстреп)** — интервалы для медианы и квантилей без асимптотики плотности.
- **Гл. 19–20** — зависимость наблюдений: почему порядковые интервалы и формула Th. 6.6 требуют поправок для рядов; модели волатильности (GARCH).
- **Гл. 26, 29** — символическая динамика и эргодичность: почему индикаторы $\mathbf 1\{x_n<\frac12\}$ независимы.
- **Гл. 30–32** — квантильная регрессия как альтернатива МНК; функции потерь и кросс-валидация интервалов прогноза.

# Приложение: воспроизводимость

**Табл. 6.14. Сводка проверок главы** (собирается `render_chapter.py` из `results/*.json`).

| Показатель | Значение |
|---|---|
| точные и численные проверки определений, Th. 6.1–6.4 (`check_06_definitions.py`) | {{definitions:total_checked|grp}}, нарушений {{definitions:total_violations}} |
| порядковые статистики, ДИ, асимптотика медианы (`check_06_order_stats.py`) | {{order_stats:total_checked}}, нарушений {{order_stats:total_violations}} |
| девять определений выборочного квантиля против numpy (`check_06_empirical.py`) | {{empirical:total_checked|grp}}, нарушений {{empirical:total_violations}} |
| точка срыва, Th. 6.7 (`check_06_robust.py`) | {{robust:total_checked}}, нарушений {{robust:total_violations}} |
| мода, доходы, контрпримеры (`check_06_skew_mode.py`) | {{skew_mode:total_checked}}, нарушений {{skew_mode:total_violations}} |
| квантильная регрессия: ЛП против sklearn и statsmodels (`check_06_quantreg.py`) | {{quantreg:total_checked}}, нарушений {{quantreg:total_violations}} |
| логистическое отображение (`check_06_chaos.py`) | {{chaos:total_checked}}, нарушений {{chaos:total_violations}} |
| ответы к задачам (`check_06_problems.py`) | {{problems:total_checked}}, нарушений {{problems:total_violations}} |
| сверки «частота против точной вероятности» (MC) | {{summary:n_mc_checks}} |
| из них точное значение вне 95% CI | {{summary:n_not_covered}} (ожидаемо ≈ {{summary:expected_not_covered|.1f}}) |
| $P(\text{столько или больше промахов})$ при верных моделях | {{summary:pvalue_excess_misses|.2f}} |
| максимальный $\lvert z\rvert$ (частоты) | {{summary:max_abs_z|.2f}} |
| $z$-сверки выборочных медиан (табл. 6.6) | {{summary:n_z_checks}}, из них $\lvert z\rvert>1.96$: {{summary:n_z_outside}} |

Промахи сверок частот перечислены в `results/summary.json`. Версии библиотек ML-примера: scikit-learn {{quantreg:versions.sklearn}}, statsmodels {{quantreg:versions.statsmodels}}.

Окружение: Python {{definitions:_env.python}}, numpy {{definitions:_env.numpy}}, scipy {{definitions:_env.scipy}}, matplotlib {{definitions:_env.matplotlib}}; seed {{definitions:_env.seed}}. Запуск: `python scripts/run_all.py` (см. `README.md`).
