---
title: "Глава 5. Математическое ожидание, дисперсия, моменты"
subtitle: "Среднее, разброс, асимметрия и эксцесс; моменты высших порядков и кумулянты"
lang: ru
---

> **Как читать эту главу.** Как и в гл. 1–4, каждое число в тексте, таблицах и подписях получено скриптом из `scripts/` и подставлено автоматически: `scripts/render_chapter.py` берёт значения из `results/*.json`. Точные моменты дискретных распределений посчитаны в рациональной арифметике (`fractions.Fraction`), выборочные тождества проверены полным перебором всех выборок. Моменты непрерывных распределений сверены по трём независимым путям: формула, `scipy.stats` и численный интеграл. Оценки по Монте-Карло приводятся со стандартной ошибкой (SE) и $z$-статистикой. Теоремы, приведённые без доказательства, помечены явно.

# 5.1 Цели обучения и пререквизиты

После этой главы вы сможете:

- определять математическое ожидание дискретных, непрерывных и смешанных величин одной формулой через хвосты распределения и понимать, когда ожидания **нет**;
- вычислять $\mathbb E\,g(X)$, не находя распределения $g(X)$ (LOTUS), и пользоваться линейностью ожидания для зависимых величин;
- считать дисперсию, ковариацию, асимметрию и эксцесс, переводить сырые моменты в центральные и не путать соглашения библиотек (эксцесс или куртозис);
- применять неравенства Маркова, Чебышёва, Йенсена, Коши–Буняковского и Ляпунова и понимать, насколько они точны;
- объяснять через аддитивность кумулянтов, почему у суммы $n$ независимых слагаемых асимметрия убывает как $1/\sqrt n$, а эксцесс — как $1/n$;
- доказывать несмещённость $s^2$ с делителем $n-1$ и оценивать, насколько точна выборочная дисперсия при тяжёлых хвостах;
- видеть моменты в хаосе (показатель Ляпунова — это ожидание), во временных рядах (асимметрия и эксцесс стационарного AR(1)) и в ML (функция потерь определяет, какое «среднее» предсказывать).

**Пререквизиты:** гл. 1 — вероятностное пространство (Опр. 1.3), свойства вероятности (Th. 1.2); гл. 2 — независимость событий; гл. 3 — биномиальные коэффициенты; гл. 4 — случайная величина, CDF, плотность, смешанные распределения (осадки), инвариантная плотность логистического отображения (Утв. 4.12). Из анализа — ряды, несобственные интегралы, перестановка порядка суммирования и интегрирования для неотрицательных функций.

# 5.2 Мотивация

Распределение — это функция, а сравнивать функции неудобно. Поэтому почти любой вопрос о случайной величине сначала сводят к нескольким числам: где центр, какой разброс, симметрично ли распределение, насколько тяжелы хвосты. Эти числа — моменты.

Но с моментами легко ошибиться:

- суточные осадки в модели гл. 4 (в 60% дней сухо, во влажный день — экспонента со средним 4 мм) имеют среднее {{definitions:rain.mean|frac}} мм, хотя в большинстве дней осадков нет совсем; асимметрия этого распределения равна {{definitions:rain.skew|.4f}};
- ставки в рулетке «на красное» и «на число» имеют одно и то же ожидание $-1/37$, но через 100 ставок игрок «на число» оказывается в плюсе с вероятностью {{roulette:number.by_n.100.P_ahead|.3f}}, а игрок «на красное» — с вероятностью {{roulette:red.by_n.100.P_ahead|.3f}};
- у распределения Коши ожидания нет, и среднее миллиона наблюдений Коши так же непредсказуемо, как одно наблюдение;
- в петербургской игре ожидание выигрыша бесконечно, но средний выигрыш за $10^5$ игр — около {{heavy:stpete_sim.100000.median_avg|.0f}}.

Без моментов дальше не работает ничего:

- закон больших чисел (гл. 9) и ЦПТ (гл. 8) — утверждения о выборочном среднем, и оба требуют существования моментов;
- оценки (гл. 11–13) сравнивают по смещению и дисперсии; доверительные интервалы строятся из $\bar X$ и $s$;
- стационарность временного ряда (гл. 19) определяется через постоянство среднего и ковариаций;
- обучение модели в ML — это минимизация ожидания функции потерь, и выбор потерь решает, оцениваем ли мы среднее, медиану или что-то третье;
- в хаосе (гл. 26, 29) показатель Ляпунова — ожидание $\ln\lvert f'(X)\rvert$ по инвариантной мере.

# 5.3 Определения

Всюду $(\Omega,\mathcal F,P)$ — вероятностное пространство, $X,Y$ — случайные величины на нём (Опр. 4.2), $F$ — функция распределения $X$.

> **Определение 5.1 (ожидание дискретной СВ).** Пусть $X$ дискретна с атомами $x_1,x_2,\dots$ и $p_i=P(X=x_i)$. Если $\sum_i \lvert x_i\rvert p_i<\infty$, то *математическим ожиданием* $X$ называется
> $$\mathbb E X=\sum_i x_i\,p_i .$$

> **Определение 5.2 (ожидание СВ с плотностью).** Пусть $X$ имеет плотность $f$. Если $\int_{-\infty}^{\infty}\lvert x\rvert f(x)\,dx<\infty$, то
> $$\mathbb E X=\int_{-\infty}^{\infty} x\,f(x)\,dx .$$

Требование **абсолютной** сходимости в обоих определениях существенно. Без него сумма ряда зависела бы от порядка суммирования атомов (теорема Римана о перестановке рядов), а у Коши «интеграл в смысле главного значения» $\lim_{L\to\infty}\int_{-L}^{L}x f(x)\,dx=0$ был бы произвольным выбором, а не свойством распределения.

Определения 5.1–5.2 не покрывают смешанные распределения (осадки гл. 4) и сингулярные (распределение Кантора). Общее определение опирается только на функцию распределения.

> **Определение 5.3 (общее определение ожидания).** Для $X\ge0$
> $$\mathbb E X=\int_0^\infty P(X>x)\,dx=\int_0^\infty\bigl(1-F(x)\bigr)\,dx\in[0,\infty].$$
> Для произвольной $X$ положим $X^+=\max(X,0)$, $X^-=\max(-X,0)$, так что $X=X^+-X^-$ и $\lvert X\rvert=X^++X^-$. Если хотя бы одно из $\mathbb E X^+$, $\mathbb E X^-$ конечно, то $\mathbb E X=\mathbb E X^+-\mathbb E X^-$; иначе ожидание **не определено**. Если $\mathbb E\lvert X\rvert<\infty$, $X$ называется *интегрируемой*. Эквивалентно,
> $$\mathbb E X=\int_0^\infty\bigl(1-F(x)\bigr)\,dx-\int_{-\infty}^0 F(x)\,dx .$$

Интеграл от монотонной функции $1-F$ существует как несобственный интеграл Римана, так что Опр. 5.3 не требует теории меры. Геометрически $\mathbb E X$ — площадь между графиком $F$ и прямой $y=1$ справа от нуля минус площадь под графиком $F$ слева от нуля (рис. 5.1). Th. 5.1 ниже показывает, что для дискретных величин и величин с плотностью Опр. 5.3 даёт то же, что Опр. 5.1–5.2.

![](figures/fig01_tail_formula.png)

*Рис. 5.1.* Ожидание как площадь. Слева: кость; площадь между $F$ и единицей складывается из столбиков высоты $P(X\ge k)$, $k=1,\dots,6$, и равна {{definitions:tail_discrete.die|frac}}. Справа: суточные осадки (атом $0.6$ в нуле плюс экспонента); площадь над $F$ равна {{definitions:rain.mean|frac}} мм, хотя ни Опр. 5.1, ни Опр. 5.2 к этому распределению не применимы. Данные: `check_05_definitions.py`.

> **Определение 5.4 (независимость СВ).** Случайные величины $X_1,\dots,X_n$ *независимы*, если для всех $x_1,\dots,x_n\in\mathbb R$
> $$P(X_1\le x_1,\dots,X_n\le x_n)=\prod_{i=1}^n P(X_i\le x_i).$$
> Бесконечная последовательность независима, если независим любой её конечный набор. Для дискретных величин это равносильно $P(X_1=a_1,\dots,X_n=a_n)=\prod_i P(X_i=a_i)$ для всех атомов.

Независимость СВ сводится к независимости событий гл. 2: события $\{X_i\le x_i\}$ независимы при любом выборе порогов. Отсюда следует (принимаем без доказательства; см. Ширяев, гл. II), что независимы и $\{X_i\in B_i\}$ для любых борелевских $B_i$, а значит, и функции $g_i(X_i)$ от независимых величин.

> **Определение 5.5 (моменты).** Пусть $k\ge1$ — целое.
>
> - *Сырой (начальный) момент* порядка $k$: $m_k=\mathbb E X^k$.
> - *Центральный момент*: $\mu_k=\mathbb E(X-\mathbb E X)^k$.
> - *Абсолютный момент*: $\mathbb E\lvert X\rvert^k$; для нецелого $r>0$ так же определяется $\mathbb E\lvert X\rvert^r$.
>
> Говорят, что *момент порядка $k$ существует*, если $\mathbb E\lvert X\rvert^k<\infty$.

> **Определение 5.6 (дисперсия, ковариация, корреляция).** Если $\mathbb E X^2<\infty$, то *дисперсия* $\operatorname{Var}X=\mu_2=\mathbb E(X-\mathbb E X)^2$, *стандартное отклонение* $\sigma=\sqrt{\operatorname{Var}X}$. Для $X,Y$ с конечными вторыми моментами *ковариация* $\operatorname{Cov}(X,Y)=\mathbb E\bigl[(X-\mathbb E X)(Y-\mathbb E Y)\bigr]$. При $\sigma_X,\sigma_Y>0$ *коэффициент корреляции* $\rho=\operatorname{Cov}(X,Y)/(\sigma_X\sigma_Y)$. Величины с $\operatorname{Cov}(X,Y)=0$ называются *некоррелированными*.

> **Определение 5.7 (асимметрия, куртозис, эксцесс).** Пусть $\mathbb E X^4<\infty$, $\sigma>0$, и $Z=(X-\mathbb E X)/\sigma$ — стандартизованная величина. Тогда
>
> - *коэффициент асимметрии* $\gamma_1=\mu_3/\sigma^3=\mathbb E Z^3$ (для него достаточно $\mathbb E\lvert X\rvert^3<\infty$);
> - *куртозис* $\beta_2=\mu_4/\sigma^4=\mathbb E Z^4$;
> - *коэффициент эксцесса* $\gamma_2=\beta_2-3$.

Все три числа не меняются при $X\mapsto a+bX$ с $b>0$; при $b<0$ меняет знак только $\gamma_1$. Вычитание тройки в $\gamma_2$ сделано так, чтобы у нормального распределения эксцесс был нулевым. **Соглашения библиотек различаются**: `scipy.stats.kurtosis` по умолчанию возвращает $\gamma_2$ (`fisher=True`), а с `fisher=False` — $\beta_2$; `scipy.stats.<dist>.stats(moments="k")`, `pandas.Series.kurt` и Excel `ЭКСЦЕСС`/`KURT` возвращают эксцесс (pandas и Excel — с поправкой на смещение). В части учебников «эксцессом» называют $\beta_2$. Разница в 3 — частая причина путаницы.

Положительная асимметрия означает длинный правый хвост: редкие большие значения тянут среднее вправо от «типичного» значения. Эксцесс сравнивает хвосты с нормальными: $\gamma_2>0$ — хвосты тяжелее, $\gamma_2<0$ — легче (рис. 5.2).

![](figures/fig02_shapes.png)

*Рис. 5.2.* Стандартизованные плотности ($\mathbb E=0$, $\operatorname{Var}=1$) с указанием $\gamma_1$ и $\gamma_2$. Справа — логарифмическая шкала: распределения с большим эксцессом отличаются не «острой вершиной», а хвостами. Значения моментов: `check_05_distributions.py`, табл. 5.8.

> **Определение 5.8 (кумулянты до четвёртого порядка).** При $\mathbb E X^4<\infty$
> $$\kappa_1=\mathbb E X,\qquad \kappa_2=\mu_2,\qquad \kappa_3=\mu_3,\qquad \kappa_4=\mu_4-3\mu_2^2 .$$
> Тогда $\gamma_1=\kappa_3/\kappa_2^{3/2}$ и $\gamma_2=\kappa_4/\kappa_2^{2}$.

В общем случае кумулянты — коэффициенты Тейлора логарифма производящей функции моментов $K(t)=\ln\mathbb E e^{tX}$ (если она конечна в окрестности нуля): $\kappa_k=K^{(k)}(0)$. Нам хватит первых четырёх. Их главное свойство — аддитивность для независимых слагаемых (Th. 5.9), которой у центральных моментов порядка 4 и выше нет.

> **Определение 5.9 (выборочные моменты).** Для наблюдений $X_1,\dots,X_n$:
>
> - выборочное среднее $\bar X=\frac1n\sum_i X_i$;
> - выборочные центральные моменты $\hat\mu_k=\frac1n\sum_i (X_i-\bar X)^k$;
> - несмещённая выборочная дисперсия $s^2=\frac{1}{n-1}\sum_i (X_i-\bar X)^2$ и смещённая $s_n^2=\hat\mu_2$;
> - выборочные асимметрия $g_1=\hat\mu_3/\hat\mu_2^{3/2}$ и эксцесс $g_2=\hat\mu_4/\hat\mu_2^2-3$.

# 5.4 Теоремы и утверждения

## Ожидание через хвосты

> **Теорема 5.1 (формула хвостов).**
>
> - **(a)** Если $X\ge0$ дискретна, то $\sum_i x_ip_i=\int_0^\infty P(X>x)\,dx$ (обе части одновременно конечны или бесконечны). Для $X$ с целыми неотрицательными значениями $\mathbb E X=\sum_{k\ge1}P(X\ge k)$.
> - **(b)** Если $X\ge0$ имеет плотность $f$, то $\int_0^\infty xf(x)\,dx=\int_0^\infty P(X>x)\,dx$.
> - **(c)** Для $X\ge0$ и $k\ge1$: $\mathbb E X^k=\int_0^\infty k\,x^{k-1}P(X>x)\,dx$.
> - **(d)** Для произвольной $X$ Опр. 5.3 совпадает с Опр. 5.1 (Опр. 5.2), когда последнее применимо.

*Доказательство.* **(a)** Запишем $x_i=\int_0^\infty \mathbf 1\{x<x_i\}\,dx$. Тогда
$$\sum_i x_ip_i=\sum_i p_i\int_0^\infty \mathbf 1\{x<x_i\}\,dx=\int_0^\infty\sum_i p_i\mathbf 1\{x_i>x\}\,dx=\int_0^\infty P(X>x)\,dx .$$
Перестановка суммы и интеграла законна, потому что все слагаемые неотрицательны (теорема Тонелли для рядов и интегралов). Если значения целые, то $P(X>x)=P(X\ge k)$ при $x\in[k-1,k)$, и интеграл распадается в сумму.

**(b)** Так же, с двойным интегралом от неотрицательной функции:
$$\int_0^\infty xf(x)\,dx=\int_0^\infty\!\!\int_0^\infty \mathbf 1\{t<x\}\,dt\,f(x)\,dx=\int_0^\infty\!\!\int_t^\infty f(x)\,dx\,dt=\int_0^\infty P(X>t)\,dt .$$

**(c)** Применяем ту же перестановку к $x^k=\int_0^x k t^{k-1}\,dt$: в дискретном случае $\sum_i x_i^kp_i=\int_0^\infty kt^{k-1}\sum_ip_i\mathbf 1\{x_i>t\}\,dt$, с плотностью — аналогично.

**(d)** Применяем (a) или (b) к $X^+$ и $X^-$: они тоже дискретны (имеют плотность на $(0,\infty)$ и, возможно, атом в нуле, который ничего не добавляет к ожиданию). Абсолютная сходимость в Опр. 5.1–5.2 означает конечность обоих $\mathbb E X^\pm$, и разность даёт $\sum_i x_ip_i$ (соответственно $\int xf$). Вторая формула Опр. 5.3 получается из равенств $P(X^+>x)=1-F(x)$ и $P(X^->x)=P(X<-x)=F(-x-)$ при $x>0$; замена $x\mapsto-x$ и то, что $F(-x-)\ne F(-x)$ лишь в счётном числе точек, дают $\int_0^\infty P(X^->x)\,dx=\int_{-\infty}^0F(x)\,dx$. $\blacksquare$

Для смешанных распределений (атомы плюс плотность) формула хвостов линейна по смеси, и доказательство складывается из (a) и (b). Совпадение Опр. 5.3 с интегралом Лебега $\int X\,dP$ для произвольных распределений принимаем без доказательства (Ширяев, гл. II, §6).

**Табл. 5.1. Формула хвостов против прямого определения** (`check_05_definitions.py`). Хвостовой интеграл $\int_0^\infty(1-F)-\int_{-\infty}^0F$ и прямой интеграл $\int xf$ взяты численно (`scipy.integrate.quad`); последний столбец — `scipy.stats.<dist>.mean()`.

| Распределение | формула хвостов | $\int x f(x)\,dx$ | scipy |
|---|---|---|---|
| {{definitions:tail_rows.0.name}} | {{definitions:tail_rows.0.tail|.10f}} | {{definitions:tail_rows.0.direct|.10f}} | {{definitions:tail_rows.0.scipy|.10f}} |
| {{definitions:tail_rows.1.name}} | {{definitions:tail_rows.1.tail|.10f}} | {{definitions:tail_rows.1.direct|.10f}} | {{definitions:tail_rows.1.scipy|.10f}} |
| {{definitions:tail_rows.2.name}} | {{definitions:tail_rows.2.tail|.10f}} | {{definitions:tail_rows.2.direct|.10f}} | {{definitions:tail_rows.2.scipy|.10f}} |
| {{definitions:tail_rows.3.name}} | {{definitions:tail_rows.3.tail|.10f}} | {{definitions:tail_rows.3.direct|.10f}} | {{definitions:tail_rows.3.scipy|.10f}} |
| {{definitions:tail_rows.4.name}} | {{definitions:tail_rows.4.tail|.10f}} | {{definitions:tail_rows.4.direct|.10f}} | {{definitions:tail_rows.4.scipy|.10f}} |
| {{definitions:tail_rows.5.name}} | {{definitions:tail_rows.5.tail|.10f}} | неприменимо (атом) | точно {{definitions:rain.mean|frac}} |

Для дискретных распределений проверка точная: $\sum_{k\ge1}P(X\ge k)$ равно {{definitions:tail_discrete.die|frac}} для кости и {{definitions:tail_discrete.geom|frac}} для числа бросков до первой шестёрки, как и $\sum_k k\,p_k$.

## Линейность и LOTUS

> **Теорема 5.2 (свойства ожидания).** Пусть $X,Y$ интегрируемы, $a,b,c\in\mathbb R$. Тогда
>
> - **(a)** $\mathbb E(aX+bY+c)=a\,\mathbb E X+b\,\mathbb E Y+c$ (линейность; независимость **не нужна**);
> - **(b)** если $X\le Y$, то $\mathbb E X\le\mathbb E Y$ (монотонность); в частности, $\lvert\mathbb E X\rvert\le\mathbb E\lvert X\rvert$;
> - **(c)** если $X\ge0$ и $\mathbb E X=0$, то $P(X=0)=1$.

*Доказательство.* **(b)** Из $X\le Y$ следуют $X^+\le Y^+$ и $X^-\ge Y^-$, а значит, $P(X^+>t)\le P(Y^+>t)$ и $P(X^->t)\ge P(Y^->t)$ для всех $t$; остаётся сравнить интегралы в Опр. 5.3. Неравенство $\pm X\le\lvert X\rvert$ даёт $\lvert\mathbb E X\rvert\le\mathbb E\lvert X\rvert$.

**(c)** $\int_0^\infty P(X>t)\,dt=0$, а подынтегральная функция неотрицательна и не возрастает по $t$. Если бы $P(X>t_0)>0$ при некотором $t_0>0$, то интеграл по $[0,t_0]$ был бы не меньше $t_0P(X>t_0)>0$. Значит, $P(X>t)=0$ при всех $t>0$, и $P(X>0)=\lim_{t\downarrow0}P(X>t)=0$.

**(a)** *Дискретный случай.* Пусть $p(x,y)=P(X=x,Y=y)$ — совместная функция вероятности. Величина $X+Y$ принимает значение $z$ с вероятностью $\sum_{x+y=z}p(x,y)$, поэтому
$$\mathbb E(X+Y)=\sum_z z\sum_{x+y=z}p(x,y)=\sum_{x,y}(x+y)\,p(x,y)=\sum_x x\,p_X(x)+\sum_y y\,p_Y(y).$$
Перегруппировка законна, потому что ряд $\sum\lvert x+y\rvert p(x,y)\le\sum\lvert x\rvert p+\sum\lvert y\rvert p$ сходится абсолютно. Равенства $\mathbb E(aX)=a\,\mathbb E X$ и $\mathbb E(X+c)=\mathbb E X+c$ очевидны.

*Общий случай* — аппроксимацией. Положим $X_n=\lfloor nX\rfloor/n$, $Y_n=\lfloor nY\rfloor/n$: это дискретные величины, $X_n\le X<X_n+1/n$, и поэтому
$$X_n+Y_n\le X+Y< X_n+Y_n+2/n .$$
Монотонность (b) и сдвиг на константу (который следует из Опр. 5.3 заменой переменной) дают $\mathbb E(X_n+Y_n)\le\mathbb E(X+Y)\le\mathbb E(X_n+Y_n)+2/n$. По дискретному случаю $\mathbb E(X_n+Y_n)=\mathbb E X_n+\mathbb E Y_n$, а $\mathbb E X\in[\mathbb E X_n,\mathbb E X_n+1/n]$. Остаётся устремить $n\to\infty$. $\blacksquare$

> **Теорема 5.3 (LOTUS — ожидание функции от СВ).** Пусть $g$ — борелевская функция.
>
> - **(a)** Если $X$ дискретна, то $\mathbb E\,g(X)=\sum_i g(x_i)\,p_i$ при условии $\sum_i\lvert g(x_i)\rvert p_i<\infty$.
> - **(b)** Если $X$ имеет плотность $f$, то $\mathbb E\,g(X)=\int g(x)f(x)\,dx$ при условии $\int\lvert g\rvert f<\infty$.
> - **(c)** То же для пар: $\mathbb E\,h(X,Y)=\sum_{x,y}h(x,y)p(x,y)$ или $\iint h(x,y)f(x,y)\,dx\,dy$.

*Доказательство.* **(a)** Величина $g(X)$ дискретна: значение $y$ она принимает с вероятностью $\sum_{i:\,g(x_i)=y}p_i$. По Опр. 5.1 $\mathbb E\,g(X)=\sum_y y\sum_{i:\,g(x_i)=y}p_i=\sum_i g(x_i)p_i$ — перегруппировка абсолютно сходящегося ряда.

**(b)** Сначала $g\ge0$. По формуле хвостов и Тонелли
$$\mathbb E\,g(X)=\int_0^\infty P\bigl(g(X)>t\bigr)\,dt=\int_0^\infty\!\!\int \mathbf 1\{g(x)>t\}f(x)\,dx\,dt$$
$$=\int f(x)\int_0^\infty\mathbf 1\{t<g(x)\}\,dt\,dx=\int g(x)f(x)\,dx .$$
Для произвольной $g$ применяем это к $g^+$ и $g^-$ и вычитаем. (c) доказывается так же. $\blacksquare$

LOTUS избавляет от необходимости искать распределение $g(X)$ — ту самую замену переменной гл. 4. Например, $\mathbb E X^2$ для $X\sim N(0,1)$ — это $\int x^2\varphi(x)\,dx$, и плотность $\chi^2_1$ для этого не нужна.

**Табл. 5.2. LOTUS: два независимых пути к $\mathbb E\,g(X)$** (`check_05_definitions.py`). «Через плотность $X$» — $\int g(x)f(x)\,dx$; «через хвост $g(X)$» — $\int_0^\infty P(g(X)>t)\,dt$, где $P(g(X)>t)$ найдена из CDF $X$.

| $\mathbb E\,g(X)$ | через плотность $X$ | через хвост $g(X)$ | точно |
|---|---|---|---|
| $\mathbb E X^2$, $X\sim N(0,1)$ | {{definitions:lotus.E X² (N(0,1)).via_density|.12f}} | {{definitions:lotus.E X² (N(0,1)).via_tail_of_g|.12f}} | 1 |
| $\mathbb E\lvert X\rvert$, $X\sim N(0,1)$ | {{definitions:lotus.E abs X (N(0,1)).via_density|.12f}} | {{definitions:lotus.E abs X (N(0,1)).via_tail_of_g|.12f}} | $\sqrt{2/\pi}={{definitions:lotus.E abs X (N(0,1)).exact|.12f}}$ |
| $\mathbb E e^{X}$, $X\sim N(0,1)$ | {{definitions:lotus.E e^X (N(0,1)).via_density|.12f}} | {{definitions:lotus.E e^X (N(0,1)).via_tail_of_g|.12f}} | $e^{1/2}={{definitions:lotus.E e^X (N(0,1)).exact|.12f}}$ |
| $\mathbb E X^2$, $X\sim\mathrm{Exp}(1)$ | {{definitions:lotus.E X² (Exp(1)).via_density|.12f}} | {{definitions:lotus.E X² (Exp(1)).via_tail_of_g|.12f}} | 2 |

## Дисперсия и ковариация

> **Теорема 5.4 (свойства дисперсии).** Пусть $\mathbb E X^2,\mathbb E Y^2<\infty$, $a,b,c\in\mathbb R$. Тогда
>
> - **(a)** $\operatorname{Var}X=\mathbb E X^2-(\mathbb E X)^2$, $\operatorname{Cov}(X,Y)=\mathbb E XY-\mathbb E X\,\mathbb E Y$;
> - **(b)** $\operatorname{Var}(aX+b)=a^2\operatorname{Var}X$;
> - **(c)** $\operatorname{Var}X=0$ тогда и только тогда, когда $P(X=\mathbb E X)=1$;
> - **(d)** для любой константы $c$: $\mathbb E(X-c)^2=\operatorname{Var}X+(\mathbb E X-c)^2$, так что минимум $\mathbb E(X-c)^2$ по $c$ достигается при $c=\mathbb E X$ и равен $\operatorname{Var}X$;
> - **(e)** $\operatorname{Var}(X+Y)=\operatorname{Var}X+\operatorname{Var}Y+2\operatorname{Cov}(X,Y)$.

*Доказательство.* Конечность $\mathbb E XY$ следует из $\lvert xy\rvert\le(x^2+y^2)/2$, конечность $\mathbb E X$ — из $\lvert x\rvert\le 1+x^2$. Обозначим $m=\mathbb E X$. (a) По линейности $\mathbb E(X-m)^2=\mathbb E X^2-2m\,\mathbb E X+m^2=\mathbb E X^2-m^2$; ковариация — так же. (b) $(aX+b)-\mathbb E(aX+b)=a(X-m)$. (c) Применяем Th. 5.2(c) к $(X-m)^2\ge0$. (d) $(X-c)^2=(X-m)^2+2(X-m)(m-c)+(m-c)^2$, а средний член имеет нулевое ожидание. (e) Раскрываем $\bigl((X-\mathbb E X)+(Y-\mathbb E Y)\bigr)^2$. $\blacksquare$

Пункт (d) — первое появление разложения «смещение–дисперсия»: квадратичная ошибка константного прогноза равна неустранимому разбросу плюс квадрат смещения. В ML это главный аргумент за то, что модель, обученная на MSE, предсказывает **условное среднее** (пример 5.7).

Th. 5.2–5.4 проверены скриптом `check_05_definitions.py` точно (Fraction) на {{definitions:random_joint.n}} случайных совместных распределениях на сетке $3\times3$: линейность, формула (e), формула ковариации и (d) на 71 значении $c$. Всего {{definitions:total_checked|grp}} проверок, нарушений {{definitions:total_violations}}.

## Неравенства

> **Теорема 5.5 (основные неравенства).**
>
> - **(a) Маркова.** Если $X\ge0$, $a>0$, то $P(X\ge a)\le\mathbb E X/a$.
> - **(b) Чебышёва.** Если $\operatorname{Var}X=\sigma^2<\infty$, $k>0$, то $P(\lvert X-\mathbb E X\rvert\ge k\sigma)\le1/k^2$.
> - **(c) Йенсена.** Если $\varphi$ выпукла, а $X$ и $\varphi(X)$ интегрируемы, то $\varphi(\mathbb E X)\le\mathbb E\,\varphi(X)$.
> - **(d) Коши–Буняковского.** $(\mathbb E XY)^2\le\mathbb E X^2\,\mathbb E Y^2$; в частности, $\lvert\rho\rvert\le1$.
> - **(e) Ляпунова.** Функция $r\mapsto(\mathbb E\lvert X\rvert^r)^{1/r}$ не убывает на $(0,\infty)$. Следовательно, если существует момент порядка $s$, то существуют все моменты порядка $r<s$.

*Доказательство.* **(a)** $a\,\mathbf 1\{X\ge a\}\le X$; берём ожидание (Th. 5.2(b)). (b) Применяем (a) к $(X-\mathbb E X)^2$ и порогу $k^2\sigma^2$.

**(c)** У выпуклой функции в точке $m=\mathbb E X$ есть опорная прямая: $\varphi(x)\ge\varphi(m)+c\,(x-m)$ для всех $x$ (в качестве $c$ годится односторонняя производная). Подставляем $X$ и берём ожидание: $\mathbb E\varphi(X)\ge\varphi(m)+c\cdot0$.

**(d)** Для любого $t$: $0\le\mathbb E(X-tY)^2=\mathbb E X^2-2t\,\mathbb E XY+t^2\,\mathbb E Y^2$. Если $\mathbb E Y^2>0$, квадратный трёхчлен по $t$ неотрицателен, и его дискриминант $4(\mathbb E XY)^2-4\mathbb E X^2\,\mathbb E Y^2\le0$. Если $\mathbb E Y^2=0$, то $Y=0$ почти наверное (Th. 5.2(c)), и обе части равны нулю. Равенство при $\mathbb E Y^2>0$ возможно, только если $X=t_0Y$ почти наверное для корня $t_0$.

**(e)** Пусть $0<r<s$ и $\mathbb E\lvert X\rvert^s<\infty$. Функция $\varphi(u)=u^{s/r}$ выпукла на $[0,\infty)$; по Йенсену для $U=\lvert X\rvert^r$: $(\mathbb E\lvert X\rvert^r)^{s/r}\le\mathbb E\lvert X\rvert^s$. Интегрируемость $U$ следует из $u\le1+u^{s/r}$. $\blacksquare$

**Неравенство Чебышёва неулучшаемо.** Величина $X\in\{-k,0,k\}$ с $P(X=\pm k)=1/(2k^2)$ имеет $\mathbb E X=0$, $\operatorname{Var}X=1$ и $P(\lvert X\rvert\ge k)=1/k^2$ — равенство. Скрипт `check_05_inequalities.py` проверяет это точно при $k=2,3,5$: например, при $k=3$ вероятность и граница равны {{inequalities:chebyshev_tight.3.P|frac}}. Для «обычных» распределений граница очень грубая.

**Табл. 5.3. $P(\lvert X-\mathbb E X\rvert\ge k\sigma)$ и граница Чебышёва $1/k^2$** (`check_05_inequalities.py`, точные значения через CDF `scipy.stats`).

| Распределение | $k=1.5$ | $k=2$ | $k=3$ |
|---|---|---|---|
| $N(0,1)$ | {{inequalities:chebyshev.N(0,1).1.5|.4f}} | {{inequalities:chebyshev.N(0,1).2|.4f}} | {{inequalities:chebyshev.N(0,1).3|.4f}} |
| Exp(1) | {{inequalities:chebyshev.Exp(1).1.5|.4f}} | {{inequalities:chebyshev.Exp(1).2|.4f}} | {{inequalities:chebyshev.Exp(1).3|.4f}} |
| $U(0,1)$ | {{inequalities:chebyshev.U(0,1).1.5|.4f}} | {{inequalities:chebyshev.U(0,1).2|.4f}} | {{inequalities:chebyshev.U(0,1).3|.4f}} |
| Лаплас | {{inequalities:chebyshev.Лаплас.1.5|.4f}} | {{inequalities:chebyshev.Лаплас.2|.4f}} | {{inequalities:chebyshev.Лаплас.3|.4f}} |
| $t(5)$ | {{inequalities:chebyshev.t(5).1.5|.4f}} | {{inequalities:chebyshev.t(5).2|.4f}} | {{inequalities:chebyshev.t(5).3|.4f}} |
| граница $1/k^2$ | {{inequalities:chebyshev_bound.1.5|.4f}} | {{inequalities:chebyshev_bound.2|.4f}} | {{inequalities:chebyshev_bound.3|.4f}} |

Неравенство Маркова для Exp(1) при $a=3$ даёт границу {{inequalities:markov_exp.3.bound|.4f}} при точной вероятности {{inequalities:markov_exp.3.exact|.4f}}. Обе границы ценны не точностью, а универсальностью: они не требуют знать распределение, и из Чебышёва в гл. 9 получится закон больших чисел. Йенсен проверен на Exp(1), $U(0,1)$, Gamma(2.5) и LogN(0, 0.5) для $\varphi(x)=x^2$, $-\ln x$, $1/x$, $e^x$; Ляпунов — на сетке $r=0.5,\dots,4$ для пяти распределений; Коши–Буняковский — на {{inequalities:cauchy_schwarz_n}} случайных совместных распределениях. Всего {{inequalities:total_checked|grp}} проверок, нарушений {{inequalities:total_violations}}.

## Когда моментов нет

> **Утверждение 5.6 (существование моментов у тяжелохвостых распределений).**
>
> - **(a)** Парето с параметрами $\alpha>0$, $x_m=1$ (плотность $\alpha x^{-\alpha-1}$ при $x\ge1$): $\mathbb E X^k<\infty$ тогда и только тогда, когда $k<\alpha$; при $\alpha>1$ $\mathbb E X=\alpha/(\alpha-1)$.
> - **(b)** Распределение Стьюдента $t(\nu)$: $\mathbb E\lvert X\rvert^k<\infty$ тогда и только тогда, когда $k<\nu$.
> - **(c)** Распределение Коши (плотность $1/(\pi(1+x^2))$): $\mathbb E X^+=\mathbb E X^-=\infty$, ожидание не определено.

*Доказательство.* **(a)** $\int_1^\infty x^k\alpha x^{-\alpha-1}\,dx=\alpha\int_1^\infty x^{k-\alpha-1}\,dx$ сходится ровно при $k-\alpha-1<-1$, и при $k=1$ равен $\alpha/(\alpha-1)$. (b) Плотность $t(\nu)$ пропорциональна $(1+x^2/\nu)^{-(\nu+1)/2}$ и при $\lvert x\rvert\to\infty$ эквивалентна $c\lvert x\rvert^{-\nu-1}$; по признаку сравнения $\int\lvert x\rvert^kf$ сходится ровно при $k<\nu$. (c) $\int_0^L \frac{x\,dx}{\pi(1+x^2)}=\frac{\ln(1+L^2)}{2\pi}\to\infty$; по симметрии то же для $X^-$. $\blacksquare$

Для Коши «по симметрии ожидание равно нулю» — ошибка: $\lim_{L\to\infty}\int_{-L}^{L}xf=0$, но $\lim\int_{-L}^{2L}xf=\ln 2/\pi$ — ответ зависит от способа обрезки, поэтому числа «ожидание» у распределения нет.

**Табл. 5.4. Обрезанные абсолютные моменты $\int_{-L}^{L}\lvert x\rvert^k f(x)\,dx$** (`check_05_distributions.py`, `scipy.integrate.quad`). Сходящийся момент стабилизируется, расходящийся растёт с $L$.

| Величина | $L=10^2$ | $L=10^4$ | $L=10^6$ | предел |
|---|---|---|---|---|
| $t(3)$, $k=1$ | {{distributions:existence.t3_k1.0|.4f}} | {{distributions:existence.t3_k1.1|.4f}} | {{distributions:existence.t3_k1.2|.4f}} | $2\sqrt3/\pi$ |
| $t(3)$, $k=2$ | {{distributions:existence.t3_k2.0|.4f}} | {{distributions:existence.t3_k2.1|.4f}} | {{distributions:existence.t3_k2.2|.5f}} | {{distributions:existence.t3_E_X2_exact|.0f}} |
| $t(3)$, $k=3$ | {{distributions:existence.t3_k3.0|.1f}} | {{distributions:existence.t3_k3.1|.1f}} | {{distributions:existence.t3_k3.2|.1f}} | $\infty$ (как $\ln L$) |
| $t(3)$, $k=4$ | {{distributions:existence.t3_k4.0|sci}} | {{distributions:existence.t3_k4.1|sci}} | {{distributions:existence.t3_k4.2|sci}} | $\infty$ (как $L$) |
| Коши, $k=1$ | {{distributions:existence.cauchy_k1.0|.3f}} | {{distributions:existence.cauchy_k1.1|.3f}} | {{distributions:existence.cauchy_k1.2|.3f}} | $\infty$; $=\ln(1+L^2)/\pi$ |
| Парето(1.5), $k=1$ | {{distributions:existence.pareto15_k1.0|.3f}} | {{distributions:existence.pareto15_k1.1|.3f}} | {{distributions:existence.pareto15_k1.2|.4f}} | {{distributions:existence.pareto15_mean_exact|.0f}} |
| Парето(1.5), $k=2$ | {{distributions:existence.pareto15_k2.0|.0f}} | {{distributions:existence.pareto15_k2.1|.0f}} | {{distributions:existence.pareto15_k2.2|.0f}} | $\infty$ (как $\sqrt L$) |

Что это значит для данных, видно на рис. 5.3. Если ожидание существует, бегущее среднее $\bar X_n$ стремится к нему (закон больших чисел, гл. 9), но скорость зависит от дисперсии: у Парето(1.5) дисперсии нет, и среднее сходится медленно и рывками. У Коши бегущее среднее не сходится вовсе: после $10^6$ наблюдений оно равно {{heavy:running_final.cauchy|.1f}}.

Причина — **среднее $n$ независимых величин Коши снова имеет распределение Коши** с теми же параметрами (принимаем без доказательства; доказывается через характеристические функции, гл. 8). Скрипт `check_05_heavy.py` проверяет это моделированием: для {{heavy:cauchy_mean_n100.reps|grp}} средних по $n=100$ критерий Колмогорова (гл. 4) против стандартного Коши даёт $p={{heavy:cauchy_mean_n100.ks_p_vs_cauchy|.3f}}$, а против «нормального с SE $=1/\sqrt n$» — $p<10^{-300}$.

**Табл. 5.5. Межквартильный размах $\bar X_n$: нормальное против Коши** (`check_05_heavy.py`, 2000 повторений на каждое $n$).

| $n$ | $N(0,1)$: IQR | теория $1.349/\sqrt n$ | Коши: IQR | теория |
|---|---|---|---|---|
| 1 | {{heavy:iqr_of_mean.1.normal|.4f}} | {{heavy:iqr_of_mean.1.normal_theory|.4f}} | {{heavy:iqr_of_mean.1.cauchy|.3f}} | {{heavy:cauchy_iqr_theory|.0f}} |
| 10 | {{heavy:iqr_of_mean.10.normal|.4f}} | {{heavy:iqr_of_mean.10.normal_theory|.4f}} | {{heavy:iqr_of_mean.10.cauchy|.3f}} | {{heavy:cauchy_iqr_theory|.0f}} |
| 100 | {{heavy:iqr_of_mean.100.normal|.4f}} | {{heavy:iqr_of_mean.100.normal_theory|.4f}} | {{heavy:iqr_of_mean.100.cauchy|.3f}} | {{heavy:cauchy_iqr_theory|.0f}} |
| 1000 | {{heavy:iqr_of_mean.1000.normal|.4f}} | {{heavy:iqr_of_mean.1000.normal_theory|.4f}} | {{heavy:iqr_of_mean.1000.cauchy|.3f}} | {{heavy:cauchy_iqr_theory|.0f}} |

Усреднение данных Коши не уменьшает разброс вообще. Промежуточный случай — Парето(1.5): среднее существует ({{heavy:pareto15.mean_true|.0f}}), но выборочная дисперсия не стабилизируется. По одной траектории при $n=10^2,10^3,10^4,10^5,10^6$ она равна {{heavy:pareto15.sample_var.100|.1f}}, {{heavy:pareto15.sample_var.1000|.0f}}, {{heavy:pareto15.sample_var.10000|.0f}}, {{heavy:pareto15.sample_var.100000|.0f}}, {{heavy:pareto15.sample_var.1000000|grp}}: она оценивает бесконечность. Средняя абсолютная ошибка $\bar X_n$ (500 повторений) при $n=10^2,10^3,10^4$ равна {{heavy:pareto15.mean_abs_err.100|.3f}}, {{heavy:pareto15.mean_abs_err.1000|.3f}}, {{heavy:pareto15.mean_abs_err.10000|.3f}}: она убывает медленнее, чем $1/\sqrt n$ (каждое удесятерение $n$ уменьшает её примерно вдвое, а не в $\sqrt{10}\approx3.16$ раза).

![](figures/fig03_existence.png)

*Рис. 5.3.* Слева: $\bar X_n-\mathbb E X$ для $N(0,1)$, $t(3)$ (дисперсия есть, четвёртого момента нет) и Парето(1.5) (дисперсии нет), $n$ до $10^6$. Справа: бегущее среднее Коши — скачки от отдельных огромных наблюдений не затухают. Данные: `check_05_heavy.py` (`data/running_means.npz`).

## Независимость и произведения

> **Теорема 5.6 (ожидание произведения независимых).** Если $X,Y$ независимы и интегрируемы, то $XY$ интегрируемо и $\mathbb E XY=\mathbb E X\cdot\mathbb E Y$.

*Доказательство.* *Дискретный случай.* По независимости $p(x,y)=p_X(x)p_Y(y)$, и по LOTUS
$$\sum_{x,y}\lvert xy\rvert\,p_X(x)p_Y(y)=\Bigl(\sum_x\lvert x\rvert p_X(x)\Bigr)\Bigl(\sum_y\lvert y\rvert p_Y(y)\Bigr)<\infty .$$
Тот же расчёт без модулей даёт $\mathbb E XY=\mathbb E X\,\mathbb E Y$.

*$X,Y\ge0$.* Положим $X_j=\min\bigl(\lfloor 2^jX\rfloor/2^j,\;j\bigr)$ и так же $Y_j$. Это функции от $X$ и от $Y$, поэтому $X_j$ и $Y_j$ независимы; они дискретны, и по уже доказанному $\mathbb E X_jY_j=\mathbb E X_j\,\mathbb E Y_j$. Последовательности $X_j$, $Y_j$, $X_jY_j$ не убывают по $j$ и сходятся к $X$, $Y$, $XY$. По теореме о монотонной сходимости (принимаем без доказательства; Ширяев, гл. II, §6) ожидания сходятся, откуда $\mathbb E XY=\mathbb E X\,\mathbb E Y$, в том числе конечность левой части.

*Общий случай.* $XY=X^+Y^+-X^+Y^--X^-Y^++X^-Y^-$; в каждом слагаемом сомножители — функции от $X$ и от $Y$, а значит, независимы. Применяем предыдущий шаг к каждому слагаемому и собираем. $\blacksquare$

**Обратное неверно.** Из $\operatorname{Cov}(X,Y)=0$ независимость не следует. Пример из хаоса: для точки $X$ с инвариантной плотностью логистического отображения (гл. 4) и её образа $f(X)=4X(1-X)$ имеем $\mathbb E\,Xf(X)=4(m_2-m_3)={{chaos:cov_x_fx.E_X_fX|frac}}$ и $\mathbb E X\cdot\mathbb E f(X)=\frac12\cdot{{chaos:cov_x_fx.E_fX|frac}}$, так что ковариация равна {{chaos:cov_x_fx.cov|frac}}. При этом $x_{n+1}$ — детерминированная функция $x_n$ (моменты $m_k$ — в примере 5.5; проверка: `check_05_chaos.py`).

> **Теорема 5.7 (дисперсия суммы).** Если $X_1,\dots,X_n$ попарно некоррелированы (в частности, независимы) и имеют конечные дисперсии, то $\operatorname{Var}\sum_iX_i=\sum_i\operatorname{Var}X_i$. Для независимых одинаково распределённых $\operatorname{Var}\bar X=\sigma^2/n$.

*Доказательство.* Th. 5.4(e) по индукции: $\operatorname{Var}\sum X_i=\sum_i\operatorname{Var}X_i+2\sum_{i<j}\operatorname{Cov}(X_i,X_j)$, а для независимых ковариации равны нулю по Th. 5.6. Наконец, $\operatorname{Var}(\frac1n\sum X_i)=\frac1{n^2}\cdot n\sigma^2$ по Th. 5.4(b). $\blacksquare$

Скрипт `check_05_definitions.py` проверяет Th. 5.6 точно для {{definitions:random_joint.n}} случайных пар независимых распределений и показывает, что для зависимых пар ковариация бывает ненулевой (максимум по модулю {{definitions:random_joint.max_abs_cov_dependent|.4f}}); для двух костей $\mathbb E(X_1X_2)={{definitions:two_dice.E_prod|frac}}=(7/2)^2$ и $\operatorname{Var}(X_1+X_2)={{definitions:two_dice.V_sum|frac}}=2\cdot35/12$, тогда как $\operatorname{Var}(2X_1)={{definitions:two_dice.V_2X|frac}}$.

## Асимметрия, эксцесс и кумулянты

> **Теорема 5.8 (неравенство Пирсона).** Если $\mathbb E X^4<\infty$ и $\sigma>0$, то $\beta_2\ge1+\gamma_1^2$. Равенство достигается тогда и только тогда, когда $X$ принимает ровно два значения. В частности, $\gamma_2\ge-2$ всегда.

*Доказательство.* Пусть $Z$ — стандартизованная $X$: $\mathbb E Z=0$, $\mathbb E Z^2=1$. Поскольку $\mathbb E Z=0$,
$$\gamma_1=\mathbb E Z^3=\mathbb E\bigl[Z\,(Z^2-1)\bigr].$$
По Коши–Буняковскому $\gamma_1^2\le\mathbb E Z^2\cdot\mathbb E(Z^2-1)^2=\mathbb E Z^4-2\,\mathbb E Z^2+1=\beta_2-1$.

Равенство в Коши–Буняковском (Th. 5.5(d)) означает, что $Z^2-1=cZ$ почти наверное при некотором $c$, то есть $Z$ сосредоточена на двух корнях уравнения $z^2-cz-1=0$; одного значения быть не может, так как $\operatorname{Var}Z=1$. Обратно, если $Z$ принимает два значения $a<b$, то по $\mathbb E Z=0$, $\mathbb E Z^2=1$ получаем $ab=-1$ (проверьте, задача П1). Тогда $z^2-(a+b)z-1=(z-a)(z-b)$ обращается в ноль на обоих значениях, и $Z^2-1=(a+b)Z$. $\blacksquare$

Неравенство Пирсона проверено в табл. 5.8: зазор $\beta_2-1-\gamma_1^2$ неотрицателен у всех 14 распределений и равен {{distributions:pearson_bernoulli_gap|.1f}} у Бернулли.

> **Теорема 5.9 (аддитивность кумулянтов).** Пусть $X,Y$ независимы и $\mathbb E X^4,\mathbb E Y^4<\infty$. Тогда $\kappa_k(X+Y)=\kappa_k(X)+\kappa_k(Y)$ при $k=1,2,3,4$. Кроме того, $\kappa_k(aX)=a^k\kappa_k(X)$ и $\kappa_k(X+c)=\kappa_k(X)$ при $k\ge2$.

*Доказательство.* Однородность и инвариантность к сдвигу следуют из Опр. 5.8. Для $k=1$ это линейность. Поэтому при $k\ge2$ можно считать $\mathbb E X=\mathbb E Y=0$. Все смешанные ожидания $\mathbb E X^aY^b$ при $a+b\le4$ распадаются в произведения по Th. 5.6, а $\mathbb E X=\mathbb E Y=0$ убивает члены с первой степенью:
$$\mathbb E(X+Y)^2=\mathbb E X^2+\mathbb E Y^2,\qquad \mathbb E(X+Y)^3=\mathbb E X^3+\mathbb E Y^3,$$
$$\mathbb E(X+Y)^4=\mathbb E X^4+6\,\mathbb E X^2\,\mathbb E Y^2+\mathbb E Y^4 .$$
Отсюда $\kappa_2,\kappa_3$ аддитивны сразу. Для $\kappa_4$, обозначив $a=\mathbb E X^2$, $b=\mathbb E Y^2$:
$$\kappa_4(X+Y)=\mathbb E X^4+\mathbb E Y^4+6ab-3(a+b)^2=(\mathbb E X^4-3a^2)+(\mathbb E Y^4-3b^2). \qquad\blacksquare$$

Смешанный член $6ab$ показывает, почему $\mu_4$ **не** аддитивен и почему из него вычитают $3\mu_2^2$.

> **Следствие 5.1.** Пусть $S_n=X_1+\dots+X_n$, где $X_i$ независимы и одинаково распределены, $\mathbb E X^4<\infty$, $\sigma>0$. Тогда
> $$\gamma_1(S_n)=\frac{\gamma_1(X)}{\sqrt n},\qquad \gamma_2(S_n)=\frac{\gamma_2(X)}{n}.$$
> То же верно для $\bar X_n=S_n/n$.

*Доказательство.* $\gamma_1(S_n)=n\kappa_3/(n\kappa_2)^{3/2}=n^{-1/2}\kappa_3/\kappa_2^{3/2}$; $\gamma_2(S_n)=n\kappa_4/(n\kappa_2)^2$. Асимметрия и эксцесс не меняются при умножении на $1/n>0$. $\blacksquare$

Это первый количественный взгляд на ЦПТ (гл. 8): форма распределения суммы приближается к нормальной, асимметрия уходит как $1/\sqrt n$, эксцесс — как $1/n$. Поэтому для скошенных данных нормальное приближение требует заметно больших $n$, чем для симметричных. Скрипт `check_05_cumulants.py` проверяет аддитивность точно (Fraction) для сумм до 12 костей и до 30 величин Бернулли(1/5); например, эксцесс суммы $k$ костей равен $-222/(175k)$. Для сумм экспонент — табл. 5.6 и рис. 5.4.

**Табл. 5.6. Асимметрия и эксцесс суммы $n$ величин Exp(1)** (`check_05_cumulants.py`). Формула — Следствие 5.1 ($\gamma_1=2$, $\gamma_2=6$); scipy — `gamma(n).stats`; MC — {{cumulants:exp_sums.reps|grp}} сумм, в скобках SE (батчевая оценка, 20 батчей).

| $n$ | $\gamma_1$: формула | scipy | MC (SE) | $\gamma_2$: формула | scipy | MC (SE) |
|---|---|---|---|---|---|---|
| 1 | {{cumulants:exp_sums.by_n.1.skew_formula|.4f}} | {{cumulants:exp_sums.by_n.1.skew_scipy|.4f}} | {{cumulants:exp_sums.by_n.1.skew_mc|.4f}} ({{cumulants:exp_sums.by_n.1.skew_mc_se|.4f}}) | {{cumulants:exp_sums.by_n.1.excess_formula|.4f}} | {{cumulants:exp_sums.by_n.1.excess_scipy|.4f}} | {{cumulants:exp_sums.by_n.1.excess_mc|.3f}} ({{cumulants:exp_sums.by_n.1.excess_mc_se|.3f}}) |
| 4 | {{cumulants:exp_sums.by_n.4.skew_formula|.4f}} | {{cumulants:exp_sums.by_n.4.skew_scipy|.4f}} | {{cumulants:exp_sums.by_n.4.skew_mc|.4f}} ({{cumulants:exp_sums.by_n.4.skew_mc_se|.4f}}) | {{cumulants:exp_sums.by_n.4.excess_formula|.4f}} | {{cumulants:exp_sums.by_n.4.excess_scipy|.4f}} | {{cumulants:exp_sums.by_n.4.excess_mc|.3f}} ({{cumulants:exp_sums.by_n.4.excess_mc_se|.3f}}) |
| 16 | {{cumulants:exp_sums.by_n.16.skew_formula|.4f}} | {{cumulants:exp_sums.by_n.16.skew_scipy|.4f}} | {{cumulants:exp_sums.by_n.16.skew_mc|.4f}} ({{cumulants:exp_sums.by_n.16.skew_mc_se|.4f}}) | {{cumulants:exp_sums.by_n.16.excess_formula|.4f}} | {{cumulants:exp_sums.by_n.16.excess_scipy|.4f}} | {{cumulants:exp_sums.by_n.16.excess_mc|.3f}} ({{cumulants:exp_sums.by_n.16.excess_mc_se|.3f}}) |
| 64 | {{cumulants:exp_sums.by_n.64.skew_formula|.4f}} | {{cumulants:exp_sums.by_n.64.skew_scipy|.4f}} | {{cumulants:exp_sums.by_n.64.skew_mc|.4f}} ({{cumulants:exp_sums.by_n.64.skew_mc_se|.4f}}) | {{cumulants:exp_sums.by_n.64.excess_formula|.4f}} | {{cumulants:exp_sums.by_n.64.excess_scipy|.4f}} | {{cumulants:exp_sums.by_n.64.excess_mc|.3f}} ({{cumulants:exp_sums.by_n.64.excess_mc_se|.3f}}) |

Строки $n=2,8,32$ есть в `results/cumulants.json` и на рис. 5.4. Худшее расхождение во всех семи строках — эксцесс при $n=16$: $z={{summary:max_abs_z_moments|.2f}}$ (см. приложение).

![](figures/fig04_sums.png)

*Рис. 5.4.* Слева: $\gamma_1(S_n)=2/\sqrt n$ и $\gamma_2(S_n)=6/n$ в двойном логарифмическом масштабе; точки — Монте-Карло с полосами $\pm2$ SE. Справа: гистограммы стандартизованной суммы $(S_n-n)/\sqrt n$ при $n=1,4,16,64$ и плотность $N(0,1)$. Данные: `check_05_cumulants.py` (`data/exp_sums.npz`).

## Выборочные моменты

> **Теорема 5.10 (выборочное среднее и выборочная дисперсия).** Пусть $X_1,\dots,X_n$ независимы, одинаково распределены, $\mathbb E X=\mu$, $\operatorname{Var}X=\sigma^2<\infty$, $n\ge2$.
>
> - **(a)** $\mathbb E\bar X=\mu$, $\operatorname{Var}\bar X=\sigma^2/n$.
> - **(b)** $\mathbb E s^2=\sigma^2$, тогда как $\mathbb E s_n^2=\frac{n-1}{n}\sigma^2$.
> - **(c)** Если $\mu_4<\infty$, то
> $$\operatorname{Var}s^2=\frac{\mu_4}{n}-\frac{(n-3)\,\sigma^4}{n(n-1)}.$$

*Доказательство.* **(a)** — линейность и Th. 5.7.

**(b)** Тождество $\sum_i(X_i-\bar X)^2=\sum_i(X_i-\mu)^2-n(\bar X-\mu)^2$ проверяется раскрытием скобок. Берём ожидание: $n\sigma^2-n\cdot\sigma^2/n=(n-1)\sigma^2$. Делитель $n-1$ возникает потому, что отклонения считаются от $\bar X$, а не от неизвестного $\mu$: $\bar X$ сама подогнана под данные, и сумма квадратов отклонений от неё в среднем меньше.

**(c)** **Лемма.** $\sum_{i<j}(X_i-X_j)^2=n\sum_i(X_i-\bar X)^2$. Действительно, $\sum_{i<j}(X_i-X_j)^2=\frac12\sum_{i,j}(X_i-X_j)^2=n\sum_iX_i^2-\bigl(\sum_iX_i\bigr)^2$, и то же даёт раскрытие правой части. Следовательно,
$$s^2=\binom n2^{-1}\sum_{i<j}h(X_i,X_j),\qquad h(x,y)=\tfrac12(x-y)^2,$$
— среднее по всем парам ($U$-статистика). Тогда $\operatorname{Var}s^2=\binom n2^{-2}\sum_{\{i,j\}}\sum_{\{k,l\}}\operatorname{Cov}(h_{ij},h_{kl})$. У непересекающихся пар ковариация равна нулю (независимость). Пар с одним общим индексом $\binom n2\cdot2(n-2)$, и для них ковариация равна $\zeta_1=\operatorname{Cov}(h_{12},h_{13})$; совпадающих пар $\binom n2$, для них $\zeta_2=\operatorname{Var}h_{12}$. Итак,
$$\operatorname{Var}s^2=\frac{2(n-2)\zeta_1+\zeta_2}{\binom n2}.$$
Считаем при $\mu=0$ (сдвиг не меняет $h$). $\mathbb E h_{12}=\sigma^2$. Раскрывая $h_{12}h_{13}=\frac14(X_1^2-2X_1X_2+X_2^2)(X_1^2-2X_1X_3+X_3^2)$, видим, что ненулевое ожидание имеют только члены $X_1^4$, $X_1^2X_3^2$, $X_2^2X_1^2$, $X_2^2X_3^2$: $\mathbb E h_{12}h_{13}=(\mu_4+3\sigma^4)/4$, откуда $\zeta_1=(\mu_4-\sigma^4)/4$. Далее $\mathbb E(X_1-X_2)^4=2\mu_4+6\sigma^4$, поэтому $\mathbb E h_{12}^2=(\mu_4+3\sigma^4)/2$ и $\zeta_2=(\mu_4+\sigma^4)/2$. Подставляем:
$$\operatorname{Var}s^2=\frac{(n-2)(\mu_4-\sigma^4)+(\mu_4+\sigma^4)}{n(n-1)}=\frac{(n-1)\mu_4-(n-3)\sigma^4}{n(n-1)} . \qquad\blacksquare$$

Для нормальных данных $\mu_4=3\sigma^4$, и формула даёт известное $\operatorname{Var}s^2=2\sigma^4/(n-1)$. В общем случае относительная дисперсия $\operatorname{Var}(s^2)/\sigma^4\approx(\beta_2-1)/n=(\gamma_2+2)/n$: **точность оценки дисперсии определяется эксцессом**. При $\gamma_2=6$ (экспонента) она в 4 раза хуже, чем для нормальных данных того же объёма.

**Табл. 5.7. Проверка Th. 5.10** (`check_05_sample.py`). Верхние строки — точный перебор всех $6^n$ выборок кости (Fraction); нижние — Монте-Карло, {{sample:mc_var_s2.reps|grp}} выборок объёма $n={{sample:mc_var_s2.n}}$.

| Случай | $\mathbb E s^2$ | $\operatorname{Var}s^2$ (перебор/MC) | формула (c) | $P(\lvert s/\sigma-1\rvert>0.3)$ |
|---|---|---|---|---|
| кость, $n=2$ | {{sample:die.0.E_s2|frac}} | {{sample:die.0.var_s2|frac}} | {{sample:die.0.var_s2_formula|frac}} | — |
| кость, $n=3$ | {{sample:die.1.E_s2|frac}} | {{sample:die.1.var_s2|frac}} | {{sample:die.1.var_s2_formula|frac}} | — |
| кость, $n=4$ | {{sample:die.2.E_s2|frac}} | {{sample:die.2.var_s2|frac}} | {{sample:die.2.var_s2_formula|frac}} | — |
| $N(0,1)$, $n=10$ | {{sample:mc_var_s2.rows.N(0,1).mean_s2|.4f}} | {{sample:mc_var_s2.rows.N(0,1).var_s2_mc|.4f}} | {{sample:mc_var_s2.rows.N(0,1).var_s2_formula|.4f}} | {{sample:mc_var_s2.rows.N(0,1).share_s_off_30pct|.3f}} |
| Exp(1), $n=10$ | {{sample:mc_var_s2.rows.Exp(1).mean_s2|.4f}} | {{sample:mc_var_s2.rows.Exp(1).var_s2_mc|.4f}} | {{sample:mc_var_s2.rows.Exp(1).var_s2_formula|.4f}} | {{sample:mc_var_s2.rows.Exp(1).share_s_off_30pct|.3f}} |
| $t(5)$, $n=10$ | {{sample:mc_var_s2.rows.t(5).mean_s2|.4f}} | {{sample:mc_var_s2.rows.t(5).var_s2_mc|.4f}} | {{sample:mc_var_s2.rows.t(5).var_s2_formula|.4f}} | {{sample:mc_var_s2.rows.t(5).share_s_off_30pct|.3f}} |

Дисперсия кости равна {{definitions:die.var|frac}}, у $t(5)$ $\sigma^2=5/3$. Перебор охватывает {{sample:n_samples_enumerated|grp}} выборок кости и Бернулли(1/3) при $n=2,\dots,10$; проверены (a), (b), (c) и лемма — {{sample:total_checked|grp}} проверок, нарушений {{sample:total_violations}}. Для $t(5)$ MC-оценка $\operatorname{Var}s^2$ сама неустойчива: её точность зависит от восьмого момента, а у $t(5)$ его нет. При $n=10$ у экспоненциальных данных $s$ ошибается больше чем на 30% почти в половине выборок.

![](figures/fig05_sample_var.png)

*Рис. 5.5.* Гистограммы $s^2/\sigma^2$ при $n=10$ для $N(0,1)$, Exp(1) и $t(5)$: среднее у всех равно 1 (несмещённость), но разброс и правый хвост определяются эксцессом. Выборки сгенерированы в `plot_05_figures.py` (отдельный поток генератора); числовая проверка — табл. 5.7.

# 5.5 Вывод рабочих формул

## Центральные моменты через сырые

Раскрывая $(X-m)^k$ по биному Ньютона, $m=m_1$:
$$\mu_2=m_2-m^2,\qquad \mu_3=m_3-3m\,m_2+2m^3,\qquad \mu_4=m_4-4m\,m_3+6m^2m_2-3m^4 .$$
Эти формулы точны, но **непригодны для вычислений с плавающей точкой** при большом среднем: вычитаются близкие большие числа. Пример (`check_05_sample.py`): для $n=10^5$ значений $x_i=10^9+i/n$ точная дисперсия равна {{sample:cancellation.exact|.6f}}, двухпроходная формула $\frac1n\sum(x_i-\bar x)^2$ даёт {{sample:cancellation.two_pass|.6f}} (относительная ошибка {{sample:cancellation.two_pass_rel_err|sci}}), а формула $\overline{x^2}-\bar x^2$ в float64 — {{sample:cancellation.naive|.1f}}. В коде используйте `np.var`, двухпроходный алгоритм или алгоритм Уэлфорда.

## Моменты смеси

Если распределение — смесь $\sum_jw_jP_j$ (с вероятностью $w_j$ величина берётся из $P_j$), то по формуле полной вероятности и LOTUS **сырые** моменты смешиваются линейно: $\mathbb E X^k=\sum_jw_j\,\mathbb E_jX^k$. Центральные моменты так не смешиваются; их получают из сырых по формулам выше.

Для осадков $R$ (атом $0.6$ в нуле, во влажный день Exp со средним 4) $\mathbb E R^k=0.4\cdot k!\,4^k$: {{definitions:rain.raw.1|frac}}, {{definitions:rain.raw.2|frac}}, {{definitions:rain.raw.3|frac}}, {{definitions:rain.raw.4|frac}} при $k=1,2,3,4$. Отсюда (точно, Fraction):

- $\mathbb E R={{definitions:rain.mean|frac}}$, $\operatorname{Var}R={{definitions:rain.var|frac}}$, $\sigma={{definitions:rain.sd|.1f}}$;
- $\mu_3={{definitions:rain.mu3|frac}}$, $\gamma_1={{definitions:rain.skew|.4f}}$;
- $\mu_4={{definitions:rain.mu4|frac}}$, $\gamma_2={{definitions:rain.excess|.2f}}$.

Только влажные дни (Exp) дают $\gamma_1={{definitions:rain.wet_skew|.0f}}$, $\gamma_2={{definitions:rain.wet_excess|.0f}}$: **атом в нуле увеличивает асимметрию и эксцесс**. Монте-Карло по $10^6$ дням: среднее {{definitions:rain.mc_mean|.4f}} (SE {{definitions:rain.mc_mean_se|.4f}}), $g_1={{definitions:rain.mc_skew|.3f}}$, $g_2={{definitions:rain.mc_excess|.2f}}$.

## Суммы и средние

Для независимых одинаково распределённых слагаемых с конечным четвёртым моментом:
$$\mathbb E S_n=n\mu,\quad \operatorname{Var}S_n=n\sigma^2,\quad \gamma_1(S_n)=\frac{\gamma_1}{\sqrt n},\quad \gamma_2(S_n)=\frac{\gamma_2}{n};\qquad \mathbb E\bar X=\mu,\quad \operatorname{Var}\bar X=\frac{\sigma^2}{n}.$$
Стандартная ошибка среднего $\sigma/\sqrt n$ — главная формула всей статистики (гл. 11–14).

## Справочник моментов

**Табл. 5.8. Моменты 14 распределений** (`check_05_distributions.py`). Каждое значение получено тремя путями: аналитическая формула, `scipy.stats.<dist>.stats(moments="mvsk")` и численное суммирование/интегрирование $\sum x^kp$ или $\int x^kf$. Максимальное расхождение по всем ячейкам — {{distributions:max_err_all|sci}}. Последний столбец — зазор в неравенстве Пирсона (Th. 5.8).

| Распределение | $\mathbb E X$ | $\operatorname{Var}X$ | $\gamma_1$ | $\gamma_2$ | $\beta_2-1-\gamma_1^2$ |
|---|---|---|---|---|---|
| {{distributions:rows.0.name}} | {{distributions:rows.0.mean|.4g}} | {{distributions:rows.0.var|.4g}} | {{distributions:rows.0.skew|.4f}} | {{distributions:rows.0.excess|.4f}} | {{distributions:rows.0.pearson_gap|.3f}} |
| {{distributions:rows.1.name}} | {{distributions:rows.1.mean|.4g}} | {{distributions:rows.1.var|.4g}} | {{distributions:rows.1.skew|.4f}} | {{distributions:rows.1.excess|.4f}} | {{distributions:rows.1.pearson_gap|.3f}} |
| {{distributions:rows.2.name}} | {{distributions:rows.2.mean|.4g}} | {{distributions:rows.2.var|.4g}} | {{distributions:rows.2.skew|.4f}} | {{distributions:rows.2.excess|.4f}} | {{distributions:rows.2.pearson_gap|.3f}} |
| {{distributions:rows.3.name}} | {{distributions:rows.3.mean|.4g}} | {{distributions:rows.3.var|.4g}} | {{distributions:rows.3.skew|.4f}} | {{distributions:rows.3.excess|.4f}} | {{distributions:rows.3.pearson_gap|.3f}} |
| {{distributions:rows.4.name}} | {{distributions:rows.4.mean|.4g}} | {{distributions:rows.4.var|.4g}} | {{distributions:rows.4.skew|.4f}} | {{distributions:rows.4.excess|.4f}} | {{distributions:rows.4.pearson_gap|.3f}} |
| {{distributions:rows.5.name}} | {{distributions:rows.5.mean|.4g}} | {{distributions:rows.5.var|.4g}} | {{distributions:rows.5.skew|.4f}} | {{distributions:rows.5.excess|.4f}} | {{distributions:rows.5.pearson_gap|.3f}} |
| {{distributions:rows.6.name}} | {{distributions:rows.6.mean|.4g}} | {{distributions:rows.6.var|.4g}} | {{distributions:rows.6.skew|.4f}} | {{distributions:rows.6.excess|.4f}} | {{distributions:rows.6.pearson_gap|.3f}} |
| {{distributions:rows.7.name}} | {{distributions:rows.7.mean|.4g}} | {{distributions:rows.7.var|.4g}} | {{distributions:rows.7.skew|.4f}} | {{distributions:rows.7.excess|.4f}} | {{distributions:rows.7.pearson_gap|.3f}} |
| {{distributions:rows.8.name}} | {{distributions:rows.8.mean|.4g}} | {{distributions:rows.8.var|.4g}} | {{distributions:rows.8.skew|.4f}} | {{distributions:rows.8.excess|.4f}} | {{distributions:rows.8.pearson_gap|.3f}} |
| {{distributions:rows.9.name}} | {{distributions:rows.9.mean|.4g}} | {{distributions:rows.9.var|.4g}} | {{distributions:rows.9.skew|.4f}} | {{distributions:rows.9.excess|.4f}} | {{distributions:rows.9.pearson_gap|.3f}} |
| {{distributions:rows.10.name}} | {{distributions:rows.10.mean|.4g}} | {{distributions:rows.10.var|.4g}} | {{distributions:rows.10.skew|.4f}} | {{distributions:rows.10.excess|.4f}} | {{distributions:rows.10.pearson_gap|.3f}} |
| {{distributions:rows.11.name}} | {{distributions:rows.11.mean|.4g}} | {{distributions:rows.11.var|.4g}} | {{distributions:rows.11.skew|.4f}} | {{distributions:rows.11.excess|.4f}} | {{distributions:rows.11.pearson_gap|.3f}} |
| {{distributions:rows.12.name}} | {{distributions:rows.12.mean|.4g}} | {{distributions:rows.12.var|.4g}} | {{distributions:rows.12.skew|.4f}} | {{distributions:rows.12.excess|.4f}} | {{distributions:rows.12.pearson_gap|.3f}} |
| {{distributions:rows.13.name}} | {{distributions:rows.13.mean|.4g}} | {{distributions:rows.13.var|.4g}} | {{distributions:rows.13.skew|.4f}} | {{distributions:rows.13.excess|.4f}} | {{distributions:rows.13.pearson_gap|.3f}} |

Полезные закономерности из таблицы: у симметричных распределений $\gamma_1=0$; у Бернулли зазор Пирсона нулевой (два значения); у равномерного и арксинуса эксцесс отрицателен (нет хвостов); экспонента и Пуассон с малым средним заметно скошены; у Парето(5) эксцесс велик, потому что у него существуют только моменты порядка меньше 5, и $\mu_4$ «чувствует» близость к расходимости.

## Выборочные асимметрия и эксцесс: смещение и разброс

Для нормальных данных $g_1$ и $g_2$ асимптотически нормальны со стандартными отклонениями $\sqrt{6/n}$ и $\sqrt{24/n}$ (принимаем без доказательства; на этом построен критерий Харке–Бера, гл. 16). Для ненормальных данных разброс больше, а при малых $n$ оценки сильно смещены вниз.

**Табл. 5.9. Выборочные $g_1$, $g_2$** (`check_05_sample.py`; $n=20$ и $100$ — 20 000 повторений, $n=1000$ — 4000 повторений; `scipy.stats.skew`/`kurtosis` со смещением).

| Данные, $n$ | среднее $g_1$ | СКО $g_1$ | $\sqrt{6/n}$ | среднее $g_2$ | СКО $g_2$ | $\sqrt{24/n}$ |
|---|---|---|---|---|---|---|
| $N(0,1)$, 20 | {{sample:higher_sample.N(0,1).20.mean_skew|.3f}} | {{sample:higher_sample.N(0,1).20.sd_skew|.3f}} | {{sample:higher_sample.N(0,1).20.asym_sd_skew|.3f}} | {{sample:higher_sample.N(0,1).20.mean_excess|.3f}} | {{sample:higher_sample.N(0,1).20.sd_excess|.3f}} | {{sample:higher_sample.N(0,1).20.asym_sd_excess|.3f}} |
| $N(0,1)$, 100 | {{sample:higher_sample.N(0,1).100.mean_skew|.3f}} | {{sample:higher_sample.N(0,1).100.sd_skew|.3f}} | {{sample:higher_sample.N(0,1).100.asym_sd_skew|.3f}} | {{sample:higher_sample.N(0,1).100.mean_excess|.3f}} | {{sample:higher_sample.N(0,1).100.sd_excess|.3f}} | {{sample:higher_sample.N(0,1).100.asym_sd_excess|.3f}} |
| $N(0,1)$, 1000 | {{sample:higher_sample.N(0,1).1000.mean_skew|.4f}} | {{sample:higher_sample.N(0,1).1000.sd_skew|.3f}} | {{sample:higher_sample.N(0,1).1000.asym_sd_skew|.3f}} | {{sample:higher_sample.N(0,1).1000.mean_excess|.4f}} | {{sample:higher_sample.N(0,1).1000.sd_excess|.3f}} | {{sample:higher_sample.N(0,1).1000.asym_sd_excess|.3f}} |
| Exp(1), 20 | {{sample:higher_sample.Exp(1).20.mean_skew|.3f}} | {{sample:higher_sample.Exp(1).20.sd_skew|.3f}} | — | {{sample:higher_sample.Exp(1).20.mean_excess|.3f}} | {{sample:higher_sample.Exp(1).20.sd_excess|.3f}} | — |
| Exp(1), 100 | {{sample:higher_sample.Exp(1).100.mean_skew|.3f}} | {{sample:higher_sample.Exp(1).100.sd_skew|.3f}} | — | {{sample:higher_sample.Exp(1).100.mean_excess|.3f}} | {{sample:higher_sample.Exp(1).100.sd_excess|.3f}} | — |
| Exp(1), 1000 | {{sample:higher_sample.Exp(1).1000.mean_skew|.3f}} | {{sample:higher_sample.Exp(1).1000.sd_skew|.3f}} | — | {{sample:higher_sample.Exp(1).1000.mean_excess|.3f}} | {{sample:higher_sample.Exp(1).1000.sd_excess|.3f}} | — |

Истинные значения для Exp(1): $\gamma_1=2$, $\gamma_2=6$. Даже при $n=1000$ средний $g_2$ равен {{sample:higher_sample.Exp(1).1000.mean_excess|.2f}}, а его разброс ({{sample:higher_sample.Exp(1).1000.sd_excess|.2f}}) в 15 раз больше нормальной асимптотики: точность $g_2$ зависит от восьмого момента данных.

## Границы применимости

- **Существование.** Каждая формула требует своего момента: $\mathbb E\bar X=\mu$ — первого; $\operatorname{Var}\bar X=\sigma^2/n$ и несмещённость $s^2$ — второго; $\operatorname{Var}s^2$ и Следствие 5.1 для $\gamma_2$ — четвёртого. Разброс оценки момента порядка $k$ определяется моментом порядка $2k$: для $g_1$ нужен шестой, для $g_2$ — восьмой.
- **Независимость.** Th. 5.7 и Th. 5.10 используют независимость. Для зависимых наблюдений (временные ряды) $\operatorname{Var}\bar X$ содержит сумму ковариаций и может быть во много раз больше $\sigma^2/n$; это тема гл. 19–20.
- **Тяжёлые хвосты.** Если хвост убывает как $x^{-\alpha}$, существуют только моменты порядка меньше $\alpha$. Выборочный момент порядка выше всегда конечен и **ничего не оценивает** (табл. 5.4, рис. 5.3). Проверяйте хвосты до того, как считать моменты: QQ-график (гл. 16), рост выборочного момента с $n$.
- **Моменты не определяют распределение.** Совпадение $\mu,\sigma,\gamma_1,\gamma_2$ не означает совпадения распределений (задача К3), и даже совпадение **всех** моментов не означает (задача П3).

# 5.6 Разобранные примеры

## Пример 5.1 (канонический): игральная кость

$X$ равновероятно принимает значения $1,\dots,6$. По Опр. 5.1 и LOTUS (`check_05_definitions.py`, Fraction):

- $\mathbb E X={{definitions:die.mean|frac}}$, $\mathbb E X^2={{definitions:die.m2|frac}}$, $\operatorname{Var}X={{definitions:die.m2|frac}}-(7/2)^2={{definitions:die.var|frac}}$;
- $\mu_3={{definitions:die.mu3|frac}}$ (симметрия), $\mu_4={{definitions:die.mu4|frac}}$;
- $\beta_2=\mu_4/\sigma^4={{definitions:die.beta2|frac}}$, $\gamma_2={{definitions:die.excess|frac}}\approx{{definitions:die.excess|.3f}}$.

Эксцесс отрицателен: хвостов нет, распределение «плоское». Формула хвостов: $\sum_{k=1}^6P(X\ge k)=(6+5+4+3+2+1)/6={{definitions:tail_discrete.die|frac}}$ (рис. 5.1). Для двух костей по линейности $\mathbb E(X_1+X_2)={{definitions:two_dice.E_sum|frac}}$, по независимости $\operatorname{Var}(X_1+X_2)={{definitions:two_dice.V_sum|frac}}$ и $\mathbb E X_1X_2={{definitions:two_dice.E_prod|frac}}$.

## Пример 5.2 (канонический): петербургский парадокс

Монету бросают до первого герба; если он выпал на броске $K$, игрок получает $2^K$. $P(K=k)=2^{-k}$, и
$$\mathbb E\,2^K=\sum_{k\ge1}2^k\cdot2^{-k}=1+1+1+\dots=\infty .$$
Если игра обрывается после $m$ бросков (без герба — выплаты нет), ожидание равно ровно $m$: `check_05_heavy.py` получает {{heavy:stpete_truncated.10|frac}} при $m=10$ и {{heavy:stpete_truncated.40|frac}} при $m=40$. Каждый «уровень» вносит одну единицу, и вклад редких огромных выигрышей не затухает.

Бесконечное ожидание не означает, что средний выигрыш будет огромным: закон больших чисел здесь не применим, а типичное среднее растёт лишь логарифмически.

**Табл. 5.10. Средний выигрыш за $n$ петербургских игр** (`check_05_heavy.py`, 200 повторений серии на каждое $n$).

| $n$ | медиана среднего | $\log_2n$ | 10%-квантиль | 90%-квантиль |
|---|---|---|---|---|
| $10^2$ | {{heavy:stpete_sim.100.median_avg|.2f}} | {{heavy:stpete_sim.100.log2n|.2f}} | {{heavy:stpete_sim.100.q10|.2f}} | {{heavy:stpete_sim.100.q90|.2f}} |
| $10^3$ | {{heavy:stpete_sim.1000.median_avg|.2f}} | {{heavy:stpete_sim.1000.log2n|.2f}} | {{heavy:stpete_sim.1000.q10|.2f}} | {{heavy:stpete_sim.1000.q90|.2f}} |
| $10^4$ | {{heavy:stpete_sim.10000.median_avg|.2f}} | {{heavy:stpete_sim.10000.log2n|.2f}} | {{heavy:stpete_sim.10000.q10|.2f}} | {{heavy:stpete_sim.10000.q90|.2f}} |
| $10^5$ | {{heavy:stpete_sim.100000.median_avg|.2f}} | {{heavy:stpete_sim.100000.log2n|.2f}} | {{heavy:stpete_sim.100000.q10|.2f}} | {{heavy:stpete_sim.100000.q90|.2f}} |

Медиана среднего идёт параллельно $\log_2n$ со сдвигом в 2–3 единицы. Теорема Феллера утверждает, что $\bar X_n/\log_2n\to1$ по вероятности (принимаем без доказательства; Феллер, т. 1, гл. X); при доступных $n$ поправка порядка константы ещё заметна. Честная цена входа в такую игру зависит от числа партий, а не равна «ожиданию».

## Пример 5.3 (реальная жизнь): рулетка — одно ожидание, разные риски

Европейская рулетка: 37 секторов. Ставка 1 на «красное» ($X_r$): $+1$ с вероятностью $18/37$, $-1$ с вероятностью $19/37$. Ставка 1 на число ($X_c$): $+35$ с вероятностью $1/37$, $-1$ с вероятностью $36/37$. Точно (`check_05_roulette.py`):

- $\mathbb E X_r=\mathbb E X_c={{roulette:red.mean|frac}}$;
- $\operatorname{Var}X_r={{roulette:red.var|frac}}$, $\operatorname{Var}X_c={{roulette:number.var|frac}}$ ($\sigma={{roulette:number.sd|.3f}}$);
- $\gamma_1(X_r)={{roulette:red.skew|.4f}}$, $\gamma_1(X_c)={{roulette:number.skew|.3f}}$;
- $\gamma_2(X_r)={{roulette:red.excess|.3f}}$, $\gamma_2(X_c)={{roulette:number.excess|.2f}}$.

После $n$ ставок $\mathbb E S_n=-n/37$ у обоих, но разброс и форма различны. Вероятность оказаться в плюсе $P(S_n>0)$ считается точно через биномиальное распределение числа выигрышей.

**Табл. 5.11. Вероятность быть в плюсе после $n$ ставок** (`check_05_roulette.py`, точно через `scipy.stats.binom`).

| $n$ | $\mathbb E S_n$ | $\sigma(S_n)$, красное | $P(S_n>0)$, красное | $\sigma(S_n)$, число | $P(S_n>0)$, число |
|---|---|---|---|---|---|
| 10 | {{roulette:red.by_n.10.mean|.3f}} | {{roulette:red.by_n.10.sd|.2f}} | {{roulette:red.by_n.10.P_ahead|.4f}} | {{roulette:number.by_n.10.sd|.2f}} | {{roulette:number.by_n.10.P_ahead|.4f}} |
| 100 | {{roulette:red.by_n.100.mean|.3f}} | {{roulette:red.by_n.100.sd|.2f}} | {{roulette:red.by_n.100.P_ahead|.4f}} | {{roulette:number.by_n.100.sd|.2f}} | {{roulette:number.by_n.100.P_ahead|.4f}} |
| 1000 | {{roulette:red.by_n.1000.mean|.2f}} | {{roulette:red.by_n.1000.sd|.2f}} | {{roulette:red.by_n.1000.P_ahead|.4f}} | {{roulette:number.by_n.1000.sd|.1f}} | {{roulette:number.by_n.1000.P_ahead|.4f}} |
| 10000 | {{roulette:red.by_n.10000.mean|.1f}} | {{roulette:red.by_n.10000.sd|.1f}} | {{roulette:red.by_n.10000.P_ahead|.4f}} | {{roulette:number.by_n.10000.sd|.1f}} | {{roulette:number.by_n.10000.P_ahead|.4f}} |

Моделирование {{roulette:red.mc_100.n|grp}} вечеров по 100 ставок даёт частоты {{roulette:red.mc_100.p_hat|.4f}} и {{roulette:number.mc_100.p_hat|.4f}}; обе точные вероятности лежат в 95% интервалах Клоппера–Пирсона ($z={{roulette:red.mc_100.z|.2f}}$ и {{roulette:number.mc_100.z|.2f}}).

Чебышёв объясняет, почему казино всё равно выигрывает: $P(S_n>0)\le P(\lvert S_n-n\mu\rvert\ge n\lvert\mu\rvert)\le\sigma^2/(n\mu^2)$. Граница становится меньше единицы, только когда $n>\sigma^2/\mu^2$: это {{roulette:red.var_over_mean2|frac}} ставок для красного и {{roulette:number.var_over_mean2|grp}} для числа. Большая дисперсия и асимметрия ставки на число дают игроку долгий шанс на «плюс» (обычно за счёт одного крупного выигрыша), но ожидание побеждает при любой стратегии ставок одинакового размера.

![](figures/fig06_roulette.png)

*Рис. 5.6.* Распределение выигрыша за 100 ставок по 1: красное (почти симметричное, узкое) и число (решётка с шагом 36, длинный правый хвост). Среднее у обоих $-100/37$. Данные: `check_05_roulette.py` (`data/roulette.npz`).

## Пример 5.4 (реальная жизнь): осадки за неделю, месяц, год

Суточные осадки — смешанное распределение гл. 4 с $\gamma_1={{definitions:rain.skew|.4f}}$ и $\gamma_2={{definitions:rain.excess|.2f}}$ (раздел 5.5). Гидролога интересуют суммы за период. В модели независимых дней по Следствию 5.1 асимметрия суммы за $n$ дней равна $\gamma_1/\sqrt n$, эксцесс — $\gamma_2/n$.

**Табл. 5.12. Суммарные осадки за $n$ дней** (`check_05_cumulants.py`; MC — 200 000 повторений при $n\le30$ и 40 000 при $n=365$).

| $n$ | $\mathbb E$, мм | $\sigma$, мм | $\gamma_1$: формула | MC (SE) | $\gamma_2$: формула | MC (SE) |
|---|---|---|---|---|---|---|
| 1 | {{cumulants:rain_sums.1.mean|.1f}} | {{cumulants:rain_sums.1.sd|.2f}} | {{cumulants:rain_sums.1.skew_formula|.3f}} | {{cumulants:rain_sums.1.skew_mc|.3f}} ({{cumulants:rain_sums.1.skew_mc_se|.3f}}) | {{cumulants:rain_sums.1.excess_formula|.3f}} | {{cumulants:rain_sums.1.excess_mc|.2f}} ({{cumulants:rain_sums.1.excess_mc_se|.2f}}) |
| 7 | {{cumulants:rain_sums.7.mean|.1f}} | {{cumulants:rain_sums.7.sd|.2f}} | {{cumulants:rain_sums.7.skew_formula|.3f}} | {{cumulants:rain_sums.7.skew_mc|.3f}} ({{cumulants:rain_sums.7.skew_mc_se|.3f}}) | {{cumulants:rain_sums.7.excess_formula|.3f}} | {{cumulants:rain_sums.7.excess_mc|.3f}} ({{cumulants:rain_sums.7.excess_mc_se|.3f}}) |
| 30 | {{cumulants:rain_sums.30.mean|.1f}} | {{cumulants:rain_sums.30.sd|.2f}} | {{cumulants:rain_sums.30.skew_formula|.3f}} | {{cumulants:rain_sums.30.skew_mc|.3f}} ({{cumulants:rain_sums.30.skew_mc_se|.3f}}) | {{cumulants:rain_sums.30.excess_formula|.3f}} | {{cumulants:rain_sums.30.excess_mc|.3f}} ({{cumulants:rain_sums.30.excess_mc_se|.3f}}) |
| 365 | {{cumulants:rain_sums.365.mean|.1f}} | {{cumulants:rain_sums.365.sd|.2f}} | {{cumulants:rain_sums.365.skew_formula|.3f}} | {{cumulants:rain_sums.365.skew_mc|.3f}} ({{cumulants:rain_sums.365.skew_mc_se|.3f}}) | {{cumulants:rain_sums.365.excess_formula|.4f}} | {{cumulants:rain_sums.365.excess_mc|.3f}} ({{cumulants:rain_sums.365.excess_mc_se|.3f}}) |

Недельная сумма всё ещё сильно скошена ($\gamma_1\approx{{cumulants:rain_sums.7.skew_formula|.2f}}$), месячная — заметно ({{cumulants:rain_sums.30.skew_formula|.2f}}), и даже годовая не вполне симметрична. Нормальное приближение для месячных сумм занижает вероятность очень дождливого месяца — это стоит помнить при расчёте ливневой канализации. В реальном климате дни зависимы (дождливые периоды), и асимметрия сумм убывает медленнее, чем в модели независимых дней; модель здесь — нижняя граница проблемы (не проверено вычислительно; см. отчёт).

## Пример 5.5 (хаос): моменты инвариантной меры и показатель Ляпунова

Орбита логистического отображения $x_{n+1}=f(x_n)=4x_n(1-x_n)$ распределена по плотности арксинуса $\rho(x)=1/(\pi\sqrt{x(1-x)})$ (гл. 4, Утв. 4.12).

> **Утверждение 5.11.** Для $X\sim\rho$: $\mathbb E X^k=\binom{2k}{k}4^{-k}$, $k=1,2,\dots$ Центральные моменты: $\mu_2=1/8$, $\mu_3=0$, $\mu_4=3/128$; эксцесс $\gamma_2=-3/2$.

*Доказательство.* Замена $x=\sin^2\theta$, $\theta\in(0,\pi/2)$: $dx=2\sin\theta\cos\theta\,d\theta$, $\sqrt{x(1-x)}=\sin\theta\cos\theta$, поэтому $\rho(x)\,dx=\frac2\pi\,d\theta$, то есть $\theta$ равномерна на $(0,\pi/2)$. Тогда $\mathbb E X^k=\frac2\pi\int_0^{\pi/2}\sin^{2k}\theta\,d\theta$. По формуле Валлиса (интегрирование по частям даёт $I_k=\frac{2k-1}{2k}I_{k-1}$, $I_0=\pi/2$) получаем $\frac{(2k-1)!!}{(2k)!!}=\binom{2k}{k}4^{-k}$. Далее $X-\frac12=-\frac12\cos2\theta$, где $2\theta$ равномерна на $(0,\pi)$: нечётные центральные моменты равны нулю, $\mu_2=\frac14\cdot\frac12$, $\mu_4=\frac1{16}\cdot\frac38$. Итак, $\gamma_2=\frac{3/128}{1/64}-3=-\frac32$. $\blacksquare$

Эксцесс $-3/2$ — у U-образного распределения масса сосредоточена у краёв, хвостов нет вовсе. Скрипт `check_05_chaos.py` сверяет моменты по формуле, `scipy.stats.arcsine` и интегралу при $k=1,\dots,8$, а затем сравнивает их с **временными** средними одной орбиты длины $10^7$ из $x_0={{chaos:orbit.x0}}$. Совпадение временных средних с пространственными — содержание эргодической теоремы Биркгофа (принимаем без доказательства; гл. 26, 29).

**Табл. 5.13. Моменты инвариантной меры и средние по орбите** (`check_05_chaos.py`; SE — батчевая, 100 батчей по $10^5$ шагов).

| $k$ | $\binom{2k}{k}4^{-k}$ | десятичное | среднее $x_n^k$ по орбите | $z$ |
|---|---|---|---|---|
| 1 | {{chaos:moments.1.exact|frac}} | {{chaos:moments.1.exact.float|.6f}} | {{chaos:orbit.time_avg.1.avg|.6f}} | {{chaos:orbit.time_avg.1.z|.2f}} |
| 2 | {{chaos:moments.2.exact|frac}} | {{chaos:moments.2.exact.float|.6f}} | {{chaos:orbit.time_avg.2.avg|.6f}} | {{chaos:orbit.time_avg.2.z|.2f}} |
| 3 | {{chaos:moments.3.exact|frac}} | {{chaos:moments.3.exact.float|.6f}} | {{chaos:orbit.time_avg.3.avg|.6f}} | {{chaos:orbit.time_avg.3.z|.2f}} |
| 4 | {{chaos:moments.4.exact|frac}} | {{chaos:moments.4.exact.float|.6f}} | {{chaos:orbit.time_avg.4.avg|.6f}} | {{chaos:orbit.time_avg.4.z|.2f}} |
| 5 | {{chaos:moments.5.exact|frac}} | {{chaos:moments.5.exact.float|.6f}} | {{chaos:orbit.time_avg.5.avg|.6f}} | {{chaos:orbit.time_avg.5.z|.2f}} |
| 6 | {{chaos:moments.6.exact|frac}} | {{chaos:moments.6.exact.float|.6f}} | {{chaos:orbit.time_avg.6.avg|.6f}} | {{chaos:orbit.time_avg.6.z|.2f}} |

Все шесть $z$ близки друг к другу, потому что это средние одной и той же траектории: ошибки сильно коррелированы. Эксцесс орбиты равен {{chaos:orbit.excess|.4f}}, дисперсия — {{chaos:orbit.var|.6f}} (точно $1/8$).

**Показатель Ляпунова как ожидание.** Скорость разбегания близких орбит — $\lambda=\lim_n\frac1n\sum_{i<n}\ln\lvert f'(x_i)\rvert$. По эргодической теореме это $\mathbb E\ln\lvert f'(X)\rvert$ по инвариантной мере. Для логистического отображения $f'(x)=4(1-2x)$, и в переменной $\theta$: $1-2x=\cos2\theta$, поэтому
$$\lambda=\ln4+\frac1\pi\int_0^\pi\ln\lvert\cos\varphi\rvert\,d\varphi=\ln4-\ln2=\ln2$$
(классический интеграл $\int_0^\pi\ln\lvert\cos\varphi\rvert\,d\varphi=-\pi\ln2$; проверен квадратурой: {{chaos:lyapunov.quad|.12f}} против $\ln2={{chaos:lyapunov.ln2|.12f}}$).

**Почему среднее по орбите сходится так быстро.** Для $g(x)=\frac12\ln\bigl(x(1-x)\bigr)$ верно тождество $f(x)\bigl(1-f(x)\bigr)=4x(1-x)(1-2x)^2$, откуда
$$\ln\lvert f'(x)\rvert=\ln2+g\bigl(f(x)\bigr)-g(x).$$
Сумма телескопируется: $\frac1n\sum_{i<n}\ln\lvert f'(x_i)\rvert=\ln2+\frac{g(x_n)-g(x_0)}{n}$. Ошибка убывает как $1/n$, а не как $1/\sqrt n$ у независимой выборки. По орбите длины $10^7$ среднее равно {{chaos:lyapunov.orbit_mean|.10f}}. Отклонение от $\ln2$, предсказанное тождеством, — {{chaos:lyapunov.telescoping.predicted_dev|sci}}, фактическое — {{chaos:lyapunov.telescoping.actual_dev|sci}} (относительное расхождение {{chaos:lyapunov.telescoping.rel_diff|sci}} — накопление ошибок округления). Для сравнения: среднее $10^6$ **независимых** точек из $\rho$ равно {{chaos:lyapunov.ensemble_mean|.5f}} (SE {{chaos:lyapunov.ensemble_se|.5f}}), а дисперсия $\ln\lvert f'(X)\rvert$ — {{chaos:lyapunov.var_ln_deriv|.4f}} против точной $\pi^2/12={{chaos:lyapunov.var_ln_deriv_exact|.5f}}$.

![](figures/fig07_logistic.png)

*Рис. 5.7.* Слева: моменты $\mathbb E X^k$ инвариантной меры (точно) и средние по орбите $10^7$ шагов. Справа: $\lvert\hat\lambda_n-\ln2\rvert$ по орбите убывает как $1/n$ (телескопирование), тогда как SE среднего независимой выборки $\sqrt{\pi^2/12}/\sqrt n$ — как $1/\sqrt n$. Данные: `check_05_chaos.py` (`data/lyapunov_running.npz`).

## Пример 5.6 (временные ряды): асимметрия и эксцесс стационарного AR(1)

Модель $y_t=\varphi y_{t-1}+\varepsilon_t$, $\lvert\varphi\rvert<1$, где $\varepsilon_t$ независимы, одинаково распределены, $\mathbb E\varepsilon=0$, $\operatorname{Var}\varepsilon=1$, с асимметрией $\gamma_1(\varepsilon)$ и эксцессом $\gamma_2(\varepsilon)$. Стационарное решение $y_t=\sum_{j\ge0}\varphi^j\varepsilon_{t-j}$ существует и имеет конечные моменты тех порядков, что и $\varepsilon$ (принимаем без доказательства; гл. 19).

> **Утверждение 5.12.** Для стационарного AR(1) с $\mathbb E\varepsilon^4<\infty$:
> $$\kappa_k(y)=\frac{\kappa_k(\varepsilon)}{1-\varphi^k},\quad k=2,3,4;\qquad \gamma_1(y)=\gamma_1(\varepsilon)\frac{(1-\varphi^2)^{3/2}}{1-\varphi^3},\qquad \gamma_2(y)=\gamma_2(\varepsilon)\frac{(1-\varphi^2)^2}{1-\varphi^4}.$$

*Доказательство.* $y_{t-1}$ — функция от $\varepsilon_{t-1},\varepsilon_{t-2},\dots$ и потому не зависит от $\varepsilon_t$. По Th. 5.9: $\kappa_k(y_t)=\varphi^k\kappa_k(y_{t-1})+\kappa_k(\varepsilon)$. По стационарности $\kappa_k(y_t)=\kappa_k(y_{t-1})$, откуда формула для $\kappa_k$. Далее $\gamma_1=\kappa_3/\kappa_2^{3/2}$, $\gamma_2=\kappa_4/\kappa_2^2$. $\blacksquare$

При $\varphi\to1$ оба множителя стремятся к нулю: **чем инерционнее ряд, тем «нормальнее» выглядит его маргинальное распределение**, хотя шоки остаются сильно ненормальными. Это частный случай ЦПТ: $y_t$ — взвешенная сумма многих шоков.

**Табл. 5.14. AR(1) с экспоненциальными шоками** ($\varepsilon=E-1$, $E\sim$ Exp(1): $\gamma_1(\varepsilon)=2$, $\gamma_2(\varepsilon)=6$). `check_05_ar.py`: ряд длины {{ar:T|grp}} после прогрева, SE — батчевая; «остатки» — $\hat\varepsilon_t=y_t-\hat\varphi y_{t-1}$ с МНК-оценкой $\hat\varphi$.

| $\varphi$ | $\operatorname{Var}y$: формула / ряд | $\gamma_1(y)$: формула | ряд (SE) | $\gamma_2(y)$: формула | ряд (SE) | $g_1$, $g_2$ остатков |
|---|---|---|---|---|---|---|
| {{ar:rows.0.phi|.2f}} | {{ar:rows.0.var_formula|.3f}} / {{ar:rows.0.var|.3f}} | {{ar:rows.0.skew_formula|.3f}} | {{ar:rows.0.skew|.3f}} ({{ar:rows.0.skew_se|.3f}}) | {{ar:rows.0.excess_formula|.3f}} | {{ar:rows.0.excess|.3f}} ({{ar:rows.0.excess_se|.3f}}) | {{ar:rows.0.res_skew|.2f}}, {{ar:rows.0.res_excess|.2f}} |
| {{ar:rows.1.phi|.2f}} | {{ar:rows.1.var_formula|.3f}} / {{ar:rows.1.var|.3f}} | {{ar:rows.1.skew_formula|.3f}} | {{ar:rows.1.skew|.3f}} ({{ar:rows.1.skew_se|.3f}}) | {{ar:rows.1.excess_formula|.3f}} | {{ar:rows.1.excess|.3f}} ({{ar:rows.1.excess_se|.3f}}) | {{ar:rows.1.res_skew|.2f}}, {{ar:rows.1.res_excess|.2f}} |
| {{ar:rows.2.phi|.2f}} | {{ar:rows.2.var_formula|.3f}} / {{ar:rows.2.var|.3f}} | {{ar:rows.2.skew_formula|.3f}} | {{ar:rows.2.skew|.3f}} ({{ar:rows.2.skew_se|.3f}}) | {{ar:rows.2.excess_formula|.3f}} | {{ar:rows.2.excess|.3f}} ({{ar:rows.2.excess_se|.3f}}) | {{ar:rows.2.res_skew|.2f}}, {{ar:rows.2.res_excess|.2f}} |
| {{ar:rows.3.phi|.2f}} | {{ar:rows.3.var_formula|.3f}} / {{ar:rows.3.var|.3f}} | {{ar:rows.3.skew_formula|.3f}} | {{ar:rows.3.skew|.3f}} ({{ar:rows.3.skew_se|.3f}}) | {{ar:rows.3.excess_formula|.3f}} | {{ar:rows.3.excess|.3f}} ({{ar:rows.3.excess_se|.3f}}) | {{ar:rows.3.res_skew|.2f}}, {{ar:rows.3.res_excess|.2f}} |
| {{ar:rows.4.phi|.2f}} | {{ar:rows.4.var_formula|.2f}} / {{ar:rows.4.var|.2f}} | {{ar:rows.4.skew_formula|.3f}} | {{ar:rows.4.skew|.3f}} ({{ar:rows.4.skew_se|.3f}}) | {{ar:rows.4.excess_formula|.3f}} | {{ar:rows.4.excess|.3f}} ({{ar:rows.4.excess_se|.3f}}) | {{ar:rows.4.res_skew|.2f}}, {{ar:rows.4.res_excess|.2f}} |

Для лапласовских шоков ($\gamma_2(\varepsilon)=3$) и нормальных (все кумулянты выше второго нулевые) результаты аналогичны: все 15 комбинаций шока и $\varphi$ — на рис. 5.8 и в `results/ar.json`; наибольший $\lvert z\rvert$ по 30 сверкам равен {{ar:max_abs_z|.2f}}.

**Практический вывод.** Проверять нормальность нужно у **остатков** модели, а не у самого ряда. При $\varphi=0.95$ маргинальный эксцесс ряда всего {{ar:rows.4.excess|.2f}}, и тест нормальности на коротком ряде легко его пропустит. Остатки же возвращают эксцесс шоков ({{ar:rows.4.res_excess|.2f}}), а именно он определяет вероятность экстремальных скачков, риск и интервалы прогноза.

![](figures/fig08_ar.png)

*Рис. 5.8.* Асимметрия (слева) и эксцесс (справа) стационарного AR(1) в зависимости от $\varphi$ для экспоненциальных, лапласовских и нормальных шоков: линии — Утв. 5.12, точки — ряд длины $2\cdot10^6$. Данные: `check_05_ar.py`.

## Пример 5.7 (ML): функция потерь выбирает «среднее»

Константный прогноз $c$ суточных осадков. Под квадратичными потерями риск равен $\mathbb E(R-c)^2=\operatorname{Var}R+(\mathbb E R-c)^2$ (Th. 5.4(d)). Минимум достигается при $c=\mathbb E R={{definitions:rain_loss.argmin_l2|.1f}}$ мм и равен $\operatorname{Var}R={{definitions:rain_loss.min_l2|.2f}}$. Под абсолютными потерями $\mathbb E\lvert R-c\rvert$ минимум достигается в медиане (гл. 6): здесь в $c={{definitions:rain_loss.argmin_l1|.0f}}$, с риском {{definitions:rain_loss.min_l1|.1f}} $=\mathbb E R$. Прогноз «среднее» под абсолютными потерями хуже: {{definitions:rain_loss.l1_at_mean|.4f}}. Прогноз «медиана» под квадратичными даёт $\mathbb E R^2={{definitions:rain_loss.l2_at_median|.1f}}$. Значения найдены по сетке из 601 точки на $[0,6]$ и сверены с аналитической формулой для $\mathbb E\lvert R-c\rvert$ (`check_05_definitions.py`).

Отсюда три вывода для ML:

- **(a)** Регрессия с MSE оценивает условное среднее $\mathbb E[Y\mid x]$, с MAE — условную медиану. Для скошенной цели (осадки, цены, время ожидания) это **разные** прогнозы, и выбор потерь — содержательное решение, а не техническое.
- **(b)** Разложение $\mathbb E(Y-c)^2=\operatorname{Var}Y+(\mathbb E Y-c)^2$ — простейшая форма разложения «смещение–дисперсия». Если $c=\bar Y_n$ оценено по независимой обучающей выборке, к риску добавляется $\operatorname{Var}\bar Y_n=\sigma^2/n$, и ожидаемая ошибка на новом наблюдении равна $\sigma^2(1+1/n)$ (Th. 5.7; гл. 31).
- **(c)** Стандартизация признаков $z=(x-\bar x)/s$ опирается на первые два момента. При тяжёлых хвостах (табл. 5.4, 5.7) $s$ нестабильно и определяется несколькими выбросами; устойчивые альтернативы (медиана и IQR) — гл. 6.

![](figures/fig09_loss.png)

*Рис. 5.9.* Осадки: риск константного прогноза $c$ под квадратичными потерями (минимум $\operatorname{Var}R$ в $c=\mathbb E R$) и под абсолютными (минимум в медиане $c=0$; для наглядности умножен на 5). Данные: `check_05_definitions.py` (`data/rain_loss.npz`).

# 5.7 Типичные ошибки и заблуждения

1. **«У любого распределения есть среднее».** У Коши нет, у Парето с $\alpha\le1$ оно бесконечно. Симметрия не даёт ожидания, равного центру: нужна абсолютная сходимость (Утв. 5.6).
2. **$\mathbb E\,g(X)=g(\mathbb E X)$.** Верно только для линейных $g$. Для выпуклых $g$ по Йенсену $\mathbb E\,g(X)\ge g(\mathbb E X)$: $\mathbb E(1/X)\ge1/\mathbb E X$ при $X>0$, $\mathbb E\ln X\le\ln\mathbb E X$. Типичный случай — среднее доходностей и среднее логарифмов цен.
3. **«Дисперсии складываются всегда».** Только для некоррелированных слагаемых. И $\operatorname{Var}(X-Y)=\operatorname{Var}X+\operatorname{Var}Y$ для независимых, а не разность.
4. **$\operatorname{Var}(aX)=a\operatorname{Var}X$ и «стандартные отклонения складываются».** Правильно: $a^2\operatorname{Var}X$, и для независимых складываются дисперсии, а $\sigma$ суммы $n$ одинаковых — это $\sqrt n\sigma$, а не $n\sigma$.
5. **«Некоррелированы — значит независимы».** Нет: $x_n$ и $x_{n+1}$ логистического отображения некоррелированы, но одно — функция другого (раздел 5.4).
6. **«Эксцесс измеряет остроту пика».** Эксцесс $=\mathbb E Z^4-3$ определяется в основном хвостами: у треугольного распределения острый пик, но $\gamma_2=-0.6$ (задача К5); у смеси с редкими выбросами пик может быть плоским, а эксцесс огромным.
7. **Путаница эксцесса и куртозиса.** `scipy.stats.kurtosis(x)` по умолчанию даёт $\gamma_2$, `kurtosis(x, fisher=False)` — $\beta_2$. Нормальное распределение: 0 или 3.
8. **Делитель $n$ вместо $n-1$** (или наоборот без понимания). $s_n^2$ смещена вниз на множитель $(n-1)/n$; это важно при малых $n$ и в формулах доверительных интервалов (гл. 13). При этом $s$ смещена вниз даже с делителем $n-1$: по Йенсену $\mathbb E s\le\sqrt{\mathbb E s^2}=\sigma$.
9. **Доверие выборочным $g_1$, $g_2$ при малых $n$.** При $n=20$ из Exp(1) средний $g_2$ равен {{sample:higher_sample.Exp(1).20.mean_excess|.2f}} вместо 6 (табл. 5.9). Выборочный эксцесс при тяжёлых хвостах — одна из самых ненадёжных статистик.
10. **Тест нормальности на ряде вместо остатков.** Автокорреляция «размывает» ненормальность (табл. 5.14).
11. **Формула $\overline{x^2}-\bar x^2$ в коде.** При большом среднем катастрофическая потеря точности (раздел 5.5); можно получить даже отрицательную «дисперсию».

# 5.8 Задачи для самостоятельного решения

Ответы к вычислительным задачам проверены скриптом `check_05_problems.py`.

**Вычислительные (с ответами)**

**З1.** $X$ равномерна на $\{1,2,\dots,10\}$. Найдите $\mathbb E X$ и $\operatorname{Var}X$.
*Ответ:* $\mathbb E X={{problems:z1.E|frac}}$, $\operatorname{Var}X={{problems:z1.Var|frac}}$.

**З2.** $X$ имеет плотность $2x$ на $[0,1]$. Найдите $\mathbb E X$, $\operatorname{Var}X$, $\mathbb E(1/X)$ и сравните последнее с $1/\mathbb E X$.
*Ответ:* $\mathbb E X={{problems:z2.E|frac}}$, $\operatorname{Var}X={{problems:z2.Var|frac}}$, $\mathbb E(1/X)={{problems:z2.E_inv|.0f}}$ $>$ $1/\mathbb E X={{problems:z2.inv_E|frac}}$ (Йенсен).

**З3.** В модели осадков (атом $0.6$ в нуле, во влажный день Exp со средним 4 мм, дни независимы) найдите среднее, дисперсию и стандартное отклонение суточной и недельной суммы.
*Ответ:* сутки — {{problems:z3.E_day|frac}}, {{problems:z3.Var_day|frac}}, {{problems:z3.sd_day|.1f}}; неделя — {{problems:z3.E_week|frac}}, {{problems:z3.Var_week|frac}}, {{problems:z3.sd_week|.3f}} мм.

**З4.** Ущерб $L\sim$ Exp со средним 1000. Страховка с франшизой 500 платит $Y=\max(L-500,0)$. Найдите $\mathbb E Y$ и $\sigma(Y)$. *Подсказка:* LOTUS или отсутствие памяти: $Y=0$ с вероятностью $1-e^{-1/2}$, иначе $Y\sim$ Exp со средним 1000.
*Ответ:* $\mathbb E Y=1000e^{-1/2}\approx{{problems:z4.E|.2f}}$, $\operatorname{Var}Y=2\cdot10^6e^{-1/2}-10^6e^{-1}\approx{{problems:z4.Var|.0f}}$, $\sigma(Y)\approx{{problems:z4.sd|.2f}}$. Монте-Карло ($10^6$): {{problems:z4.mc_mean|.2f}} (SE {{problems:z4.mc_mean_se|.2f}}).

**З5.** Сколько в среднем нужно бросков кости, чтобы выпали все шесть граней? Найдите и дисперсию. *Подсказка:* число бросков — сумма шести независимых геометрических величин с вероятностями успеха $6/6,5/6,\dots,1/6$.
*Ответ:* $\mathbb E={{problems:z5.E|frac}}$, $\operatorname{Var}={{problems:z5.Var|frac}}$, $\sigma\approx{{problems:z5.sd|.3f}}$. Монте-Карло (200 000): {{problems:z5.mc_mean|.3f}} (SE {{problems:z5.mc_mean_se|.3f}}).

**Концептуальные (с подсказками)**

**К1.** У Парето(1.5) среднее конечно, а дисперсия бесконечна. Что происходит с выборочной дисперсией при росте $n$? Можно ли построить для среднего такой выборки обычный интервал $\bar X\pm2s/\sqrt n$? *Подсказка:* табл. 5.4, рис. 5.3 и рост $s^2$ в разделе 5.4.

**К2.** Для положительной $X$ что больше: $\mathbb E(1/X)$ или $1/\mathbb E X$? Когда достигается равенство? Приведите пример, где $\mathbb E X<\infty$, а $\mathbb E(1/X)=\infty$. *Подсказка:* Йенсен для $1/x$; плотность у нуля.

**К3.** Постройте ненормальное распределение с $\gamma_1=\gamma_2=0$. *Подсказка:* симметричное на $\{-1,0,1\}$; у него $\beta_2=1/P(X\ne0)$. (Скрипт проверяет ответ $P(\pm1)=1/6$, $P(0)=2/3$: $\operatorname{Var}X={{problems:k3.var|frac}}$, $\mu_3={{problems:k3.mu3|frac}}$, $\gamma_2={{problems:k3.excess|frac}}$.)

**К4.** Объясните, почему в $s^2$ делят на $n-1$, двумя способами: через доказательство Th. 5.10(b) и через «число степеней свободы» вектора $(X_1-\bar X,\dots,X_n-\bar X)$. Почему $s$ всё равно смещена? *Подсказка:* сумма отклонений равна нулю; Йенсен для $\sqrt{\cdot}$.

**К5.** Треугольное распределение на $[0,1]$ с вершиной в $1/2$ имеет высоту плотности {{problems:k5.pdf_peak|.0f}} — пик острее, чем у равномерного. Найдите его эксцесс и объясните, почему «эксцесс — мера остроты пика» неверно. *Подсказка:* $\gamma_2={{problems:k5.excess_scipy|.1f}}$; посмотрите, какие $z$ дают основной вклад в $\mathbb E Z^4$.

**Продвинутые (без ответов)**

**П1.** Докажите, что $\gamma_2\ge-2$ для любого распределения с конечным четвёртым моментом, и найдите все распределения с $\gamma_2=-2$. Покажите, что двухточечная стандартизованная величина со значениями $a<b$ удовлетворяет $ab=-1$, и проверьте равенство в неравенстве Пирсона.

**П2.** Отображение «палатка» $T(x)=2\min(x,1-x)$ сохраняет равномерную меру на $[0,1]$. Найдите его показатель Ляпунова как $\mathbb E\ln\lvert T'(U)\rvert$. Докажите, что $h(y)=\sin^2(\pi y/2)$ сопрягает палатку и логистическое отображение: $f\circ h=h\circ T$. Объясните, почему показатели Ляпунова совпадают, хотя моменты инвариантных мер разные.

**П3 (пример Хейди).** Пусть $f$ — плотность логнормального распределения LogN(0, 1), $f_a(x)=f(x)\bigl(1+a\sin(2\pi\ln x)\bigr)$, $\lvert a\rvert\le1$. Докажите, что $f_a$ — плотность и что у всех $f_a$ одинаковые моменты всех порядков. *Указание:* замена $x=e^u$ сводит задачу к $\int e^{ku}\varphi(u)\sin(2\pi u)\,du=e^{k^2/2}\int\varphi(u-k)\sin(2\pi u)\,du$. (Скрипт вычисляет последний интеграл при $k=0,\dots,6$: все значения по модулю меньше $10^{-10}$.) Какой вывод следует о том, определяют ли моменты распределение?

# 5.9 Вопросы для самопроверки

1. Как определить ожидание величины, у которой есть и атомы, и плотность? Что означает формула хвостов геометрически?
2. Почему в определении ожидания требуется абсолютная сходимость? Что не так с утверждением «у Коши среднее 0 по симметрии»?
3. Почему линейность ожидания не требует независимости, а формула $\mathbb E XY=\mathbb E X\,\mathbb E Y$ требует? Приведите некоррелированные зависимые величины.
4. Насколько точно неравенство Чебышёва? Когда оно обращается в равенство?
5. Что измеряют асимметрия и эксцесс? Какие у них минимальные значения и почему эксцесс не мера остроты пика?
6. Почему кумулянты, а не центральные моменты, аддитивны для независимых слагаемых? Как отсюда следует, что асимметрия суммы убывает как $1/\sqrt n$?
7. Почему $s^2$ делят на $n-1$? От какого момента зависит точность $s^2$?
8. Почему по выборке из Коши нельзя оценить центр с помощью среднего, и что можно использовать вместо него?
9. Как связаны показатель Ляпунова и ожидание? Почему среднее по орбите логистического отображения сходится со скоростью $1/n$?
10. Почему остатки AR(1) информативнее для проверки нормальности, чем сам ряд?

# 5.10 Что дальше

- **Гл. 6 «Квантили, медиана, мода»** — медиана как минимизатор $\mathbb E\lvert X-c\rvert$ (пример 5.7), устойчивые к хвостам характеристики (медиана, IQR) вместо $\bar X$ и $s$.
- **Гл. 7** — именные распределения; табл. 5.8 станет их справочником.
- **Гл. 8 (ЦПТ)** — Следствие 5.1 — её количественный предвестник; поправки Эджворта через $\gamma_1$ и $\gamma_2$; устойчивость распределения Коши через характеристические функции.
- **Гл. 9 (ЗБЧ)** — из неравенства Чебышёва и $\operatorname{Var}\bar X=\sigma^2/n$; что происходит при бесконечной дисперсии и при отсутствии среднего.
- **Гл. 10** — условное ожидание, ковариационные матрицы, корреляция и её границы.
- **Гл. 11–13** — смещение, дисперсия и MSE оценок; доверительные интервалы через $\bar X$ и $s$.
- **Гл. 16** — критерии нормальности (Харке–Бера через $g_1$, $g_2$; Шапиро–Уилка).
- **Гл. 19–20** — стационарность в терминах моментов; $\operatorname{Var}\bar X$ для зависимых наблюдений.
- **Гл. 26, 29** — эргодическая теорема: почему временные средние орбиты равны ожиданиям по инвариантной мере.
- **Гл. 31** — разложение «смещение–дисперсия» в общем виде.

# Приложение: воспроизводимость

**Табл. 5.15. Сводка проверок главы** (собирается `render_chapter.py` из `results/*.json`).

| Показатель | Значение |
|---|---|
| точные проверки определений, линейности, LOTUS, ковариации (`check_05_definitions.py`) | {{definitions:total_checked|grp}}, нарушений {{definitions:total_violations}} |
| моменты 14 распределений: формула, scipy, интеграл; существование (`check_05_distributions.py`) | {{distributions:total_checked}}, нарушений {{distributions:total_violations}} |
| неравенства Маркова, Чебышёва, Йенсена, Ляпунова, Коши–Буняковского (`check_05_inequalities.py`) | {{inequalities:total_checked|grp}}, нарушений {{inequalities:total_violations}} |
| выборочные моменты: точный перебор (`check_05_sample.py`) | {{sample:total_checked|grp}}, нарушений {{sample:total_violations}} |
| аддитивность кумулянтов (`check_05_cumulants.py`) | {{cumulants:total_checked}}, нарушений {{cumulants:total_violations}} |
| моменты арксинуса, показатель Ляпунова, телескопирование (`check_05_chaos.py`) | {{chaos:total_checked|grp}}, нарушений {{chaos:total_violations}} |
| ответы к задачам (`check_05_problems.py`) | {{problems:total_checked}}, нарушений {{problems:total_violations}} |
| сверки «частота против точной вероятности» (MC) | {{summary:n_mc_checks}}, вне 95% CI: {{summary:n_not_covered}} |
| $z$-сверки оценок моментов (MC и орбиты) | {{summary:n_z_checks}} |
| из них $\lvert z\rvert>1.96$ | {{summary:n_z_outside}} (ожидаемо ≈ {{summary:expected_z_outside|.1f}}) |
| $P(\text{столько или больше})$ при верных формулах | {{summary:pvalue_excess_z|.2f}} |
| максимальный $\lvert z\rvert$ | {{summary:max_abs_z_moments|.2f}} (эксцесс суммы 16 экспонент) |

$z$-сверки собираются автоматически по всем результатам, где есть оценка, её SE и точное значение. SE для асимметрии и эксцесса — батчевые оценки (20–100 батчей), поэтому сами приближённы; часть сверок использует общие выборки (например, $\gamma_1$ и $\gamma_2$ одного ряда), и они не независимы. Расчёт $p$ в предпоследней строке предполагает независимость и потому ориентировочный.

Окружение: Python {{definitions:_env.python}}, numpy {{definitions:_env.numpy}}, scipy {{definitions:_env.scipy}}, matplotlib {{definitions:_env.matplotlib}}; seed {{definitions:_env.seed}}. Запуск: `python scripts/run_all.py` (см. `README.md`).
