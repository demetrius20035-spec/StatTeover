---
title: "Глава 11. Точечные оценки"
subtitle: "Выборочное среднее и дисперсия; несмещённость, состоятельность, эффективность"
lang: ru
---

> **Как читать эту главу.** Как и в гл. 1–10, каждое число в тексте, таблицах и подписях получено скриптом из `scripts/` и подставлено автоматически: `scripts/render_chapter.py` берёт значения из `results/*.json`. Где возможно, свойства оценок проверены *точно* — перебором всех выборок в дробях (`fractions.Fraction`), рядами и квадратурами. Монте-Карло ($10^4$–$2\cdot10^5$ повторов) используется для сверки и там, где точной формулы нет, и всегда со стандартной ошибкой. Утверждения, приведённые без доказательства, помечены явно.

# 11.1 Цели обучения и пререквизиты

После этой главы вы сможете:

- формулировать статистическую модель, отличать оценку (функцию выборки) от её значения и раскладывать среднеквадратичную ошибку на смещение и дисперсию;
- доказывать несмещённость $\bar X$ и $s^2$, выводить точную дисперсию $s^2$ для любого закона с конечным четвёртым моментом и объяснять, почему делитель $n-1$ не оптимален по MSE;
- проверять состоятельность и строить контрпримеры: несмещённая, но несостоятельная оценка; состоятельная, но смещённая;
- доказывать неравенство Крамера–Рао, теоремы Рао–Блэкуэлла и Лемана–Шеффе и находить несмещённые оценки с минимальной дисперсией; понимать, когда граница недостижима или неприменима;
- сравнивать оценки по асимптотической относительной эффективности: среднее, медиана, усечённое среднее при разных хвостах;
- учитывать зависимость наблюдений (эффективный объём выборки временного ряда) и понимать, почему сжатие (Джеймс–Стейн) и смещённые оценки бывают лучше несмещённых.

**Пререквизиты:** гл. 5 — математическое ожидание и дисперсия (Th. 5.2, Th. 5.4), неравенства Маркова, Чебышёва, Йенсена, Коши–Буняковского (Th. 5.5), дисперсия суммы (Th. 5.7), выборочные моменты (Th. 5.10), AR(1) (Утв. 5.12); гл. 7 — основные распределения; гл. 8 — ЦПТ, закон Коши (Th. 8.7), дельта-метод (Th. 8.9); гл. 9 — ЗБЧ Хинчина (Th. 9.3), непрерывные отображения (Th. 9.8); гл. 10 — условное среднее, формулы полного ожидания и полной дисперсии (Th. 10.2, 10.4), равенство $\lvert\rho\rvert=1$ (Утв. 10.6(b)); гл. 8–9 — среднее AR(1) (Th. 8.10, Th. 9.2).

# 11.2 Мотивация

Данные — это выборка, а интересует нас параметр: доля брака, средняя задержка ответа сервера, дисперсия шума, интенсивность отказов, число выпущенных танков. *Оценка* — правило, превращающее выборку в число. Правил всегда много, и они ведут себя по-разному.

Простой пример (рис. 11.1): наблюдения равномерны на $[0,\theta]$, нужно оценить $\theta$. Метод моментов даёт $2\bar X$ — среднее удвоенное, ведь $\mathbb EX=\theta/2$. Здравый смысл подсказывает максимум, слегка растянутый: $\frac{n+1}n\max X_i$. Обе оценки несмещённые. Но при $n=10$ и $\theta=1$ дисперсия первой равна $1/30\approx{{theory:cramer_rao.uniform.rows.1.var_mom|.4f}}$, второй — $1/120\approx{{theory:cramer_rao.uniform.rows.1.var_adj|.4f}}$ (Монте-Карло: {{sampling:families.uniform.rows.1.mom.var_mc|.4f}} и {{sampling:families.uniform.rows.1.adj.var_mc|.4f}}): дисперсии различаются в {{theory:cramer_rao.uniform.rows.1.ratio|.0f}} раза. При $n=100$ — в {{theory:cramer_rao.uniform.rows.4.ratio|.0f}} раз, потому что дисперсия первой убывает как $1/n$, а второй — как $1/n^2$.

Глава отвечает на вопросы, которые возникают при любом выборе правила:

1. **Систематическая ошибка.** Сдвинута ли оценка в среднем (смещение)? Почему в $s^2$ делят на $n-1$, и стоит ли это делать?
2. **Улучшение с данными.** Сходится ли оценка к истине при $n\to\infty$ (состоятельность) и с какой скоростью?
3. **Предел точности.** Можно ли сделать лучше? Какова минимальная дисперсия несмещённой оценки (граница Крамера–Рао), как её достигать (Рао–Блэкуэлл, Леман–Шеффе), и почему иногда её можно «побить»?
4. **Устойчивость.** Что происходит при тяжёлых хвостах, выбросах и зависимых наблюдениях — типичных для финансовых рядов, хаотических сигналов и логов?

![](figures/fig01_uniform.png)

*Рис. 11.1.* Равномерное распределение $U(0,\theta)$. Слева — выборочные распределения двух несмещённых оценок $\theta$ при $n=10$ ($2\cdot10^5$ повторов, `check_11_sampling.py`). Справа — их точные дисперсии против $n$ (`check_11_theory.py`) и формальная «граница» $\theta^2/n$ из неравенства Крамера–Рао, условия которого здесь не выполнены (Th. 11.6); крестики — Монте-Карло.

# 11.3 Определения

> **Определение 11.1 (статистическая модель и выборка).** *Статистическая модель* — семейство распределений $\{P_\theta:\theta\in\Theta\}$ на пространстве значений наблюдения. *Выборка объёма $n$* — случайные величины $X_1,\dots,X_n$, независимые и одинаково распределённые по $P_\theta$ при некотором неизвестном $\theta$. Математическое ожидание и вероятность при параметре $\theta$ обозначаем $\mathbb E_\theta$, $P_\theta$.

> **Определение 11.2 (статистика и оценка).** *Статистика* — измеримая функция $T=T(X_1,\dots,X_n)$, не зависящая от $\theta$. *Оценка* (estimator) величины $g(\theta)$ — статистика $\hat g_n$, значения которой интерпретируются как приближения к $g(\theta)$. Число $\hat g_n(x_1,\dots,x_n)$, вычисленное по конкретным данным, — *значение оценки* (estimate).

> **Определение 11.3 (смещение и среднеквадратичная ошибка).** При $\mathbb E_\theta\hat g^2<\infty$
> $$b_\theta(\hat g)=\mathbb E_\theta\hat g-g(\theta),\qquad \mathrm{MSE}_\theta(\hat g)=\mathbb E_\theta(\hat g-g(\theta))^2 .$$

> **Определение 11.4 (несмещённость).** Оценка *несмещённая*, если $b_\theta(\hat g)=0$ при всех $\theta\in\Theta$. Последовательность оценок *асимптотически несмещённая*, если $b_\theta(\hat g_n)\to0$ при каждом $\theta$.

Условие «при всех $\theta$» существенно. Константа $\hat g\equiv g(\theta_0)$ не смещена в одной точке $\theta_0$, но оценкой не является ни в каком полезном смысле.

> **Определение 11.5 (состоятельность).** Последовательность $\hat g_n$ *состоятельна*, если $\hat g_n\xrightarrow{P_\theta}g(\theta)$ при каждом $\theta$, и *сильно состоятельна*, если сходимость почти наверное (Опр. 9.1, 9.2).

> **Определение 11.6 (эффективность).** *Относительная эффективность* оценки $\hat g^{(1)}$ по отношению к $\hat g^{(2)}$ — отношение $\mathrm{MSE}(\hat g^{(2)})/\mathrm{MSE}(\hat g^{(1)})$; значение больше 1 означает, что $\hat g^{(1)}$ лучше. Если $\sqrt n(\hat g^{(j)}_n-g)\xrightarrow{d}N(0,v_j)$, то *асимптотическая относительная эффективность* (ARE) равна $v_2/v_1$. Это отношение объёмов выборок, которые дают одинаковую точность.

> **Определение 11.7 (метод моментов).** Если $\mathbb E_\theta X=m(\theta)$ и $m$ обратима, то *оценка метода моментов* — $\hat\theta=m^{-1}(\bar X)$. С несколькими параметрами решают систему $\mathbb E_\theta X^j=\overline{X^j}$, $j=1,\dots,k$.

> **Определение 11.8 (регулярная модель, вклад, информация Фишера).** Пусть $P_\theta$ имеет плотность (или функцию вероятности) $f(x;\theta)$, $\Theta\subset\mathbb R$ — открытый интервал. Модель *регулярна*, если: (R1) носитель $\{x:f(x;\theta)>0\}$ не зависит от $\theta$; (R2) $f$ дважды дифференцируема по $\theta$; (R3) $\int f\,dx$ можно дважды дифференцировать под знаком интеграла; (R4) $0<I(\theta)<\infty$ ниже. *Вклад* (score) одного наблюдения — $\ell'(\theta;X)=\partial_\theta\ln f(X;\theta)$, выборки — $U_n(\theta)=\sum_{i\le n}\ell'(\theta;X_i)$. *Информация Фишера* — $I(\theta)=\mathbb E_\theta\,\ell'(\theta;X)^2$.

> **Определение 11.9 (эффективная оценка, НОМД).** Несмещённая оценка $g(\theta)$ называется *несмещённой оценкой с минимальной дисперсией* (НОМД, UMVUE), если её дисперсия не больше дисперсии любой другой несмещённой оценки $g(\theta)$ при каждом $\theta$. Несмещённая оценка *эффективна*, если её дисперсия равна границе Крамера–Рао (Th. 11.6).

> **Определение 11.10 (достаточная статистика).** Статистика $S$ *достаточна* для $\theta$, если условное распределение выборки при данном $S$ не зависит от $\theta$.

> **Определение 11.11 (полная статистика).** Статистика $S$ *полна*, если из $\mathbb E_\theta\varphi(S)=0$ при всех $\theta$ следует $P_\theta(\varphi(S)=0)=1$ при всех $\theta$.

> **Определение 11.12 (медиана и усечённое среднее).** Пусть $X_{(1)}\le\dots\le X_{(n)}$ — вариационный ряд. *Выборочная медиана* — $X_{((n+1)/2)}$ при нечётном $n$ и $\frac12\bigl(X_{(n/2)}+X_{(n/2+1)}\bigr)$ при чётном. *$\alpha$-усечённое среднее* — среднее $X_{(g+1)},\dots,X_{(n-g)}$ при $g=\lfloor\alpha n\rfloor$.

# 11.4 Теоремы и доказательства

## Смещение, дисперсия, выборочные моменты

> **Теорема 11.1 (разложение MSE).** $\mathrm{MSE}_\theta(\hat g)=\operatorname{Var}_\theta\hat g+b_\theta(\hat g)^2$.

*Доказательство.* Положим $m=\mathbb E_\theta\hat g$. Тогда $(\hat g-g)^2=(\hat g-m)^2+2(\hat g-m)(m-g)+(m-g)^2$. Математическое ожидание среднего слагаемого равно $2(m-g)\,\mathbb E(\hat g-m)=0$, так как $m-g$ — число. $\blacksquare$

Смещённая оценка может иметь меньший MSE, чем несмещённая, — нужно только, чтобы выигрыш в дисперсии превысил квадрат смещения. Это первая форма компромисса «смещение — дисперсия» (гл. 31).

> **Лемма 11.2 (дисперсия U-статистики второго порядка).** Пусть $X_i$ н.о.р., $h(x,y)=h(y,x)$, $\mathbb Eh(X_1,X_2)^2<\infty$, $\vartheta=\mathbb Eh(X_1,X_2)$, $h_1(x)=\mathbb Eh(x,X_2)$, $\zeta_1=\operatorname{Var}h_1(X_1)$, $\zeta_2=\operatorname{Var}h(X_1,X_2)$. Тогда статистика $U=\binom n2^{-1}\sum_{i<j}h(X_i,X_j)$ несмещённо оценивает $\vartheta$ и
> $$\operatorname{Var}U=\binom n2^{-1}\bigl(2(n-2)\zeta_1+\zeta_2\bigr).$$

*Доказательство.* Несмещённость — линейность. $\operatorname{Var}U=\binom n2^{-2}\sum_{a,b}\operatorname{Cov}(h_a,h_b)$, где $a,b$ пробегают пары индексов, $h_a=h(X_i,X_j)$ при $a=\{i,j\}$. Если $a\cap b=\varnothing$, слагаемые независимы и ковариация равна нулю. Если $a=b$, она равна $\zeta_2$. Если пары имеют ровно один общий индекс, например $\{1,2\}$ и $\{1,3\}$, то по формуле полного ожидания (Th. 10.2) и условной независимости $X_2$ и $X_3$ при данном $X_1$
$$\mathbb E[h(X_1,X_2)h(X_1,X_3)]=\mathbb E\bigl[\mathbb E[h(X_1,X_2)\mid X_1]\,\mathbb E[h(X_1,X_3)\mid X_1]\bigr]=\mathbb Eh_1(X_1)^2,$$
поэтому ковариация равна $\mathbb Eh_1(X_1)^2-\vartheta^2=\zeta_1$. Для каждой из $\binom n2$ пар $a$ пар $b$ с одним общим индексом ровно $2(n-2)$. Итого $\operatorname{Var}U=\binom n2^{-2}\bigl[\binom n2\zeta_2+\binom n2\,2(n-2)\zeta_1\bigr]$. $\blacksquare$

> **Теорема 11.3 (выборочные среднее и дисперсия).** Пусть $X_i$ н.о.р., $\mu=\mathbb EX$, $\sigma^2=\operatorname{Var}X<\infty$, $s^2=\frac1{n-1}\sum(X_i-\bar X)^2$, $\hat\sigma^2=\frac{n-1}ns^2$.
> **(a)** $\mathbb E\bar X=\mu$, $\operatorname{Var}\bar X=\sigma^2/n$.
> **(b)** $\mathbb Es^2=\sigma^2$, а $\mathbb E\hat\sigma^2=\sigma^2-\sigma^2/n$.
> **(c)** Если $\mu_4=\mathbb E(X-\mu)^4<\infty$, то $\operatorname{Var}s^2=\dfrac{\mu_4}n-\dfrac{(n-3)\sigma^4}{n(n-1)}$; для нормального закона $\operatorname{Var}s^2=\dfrac{2\sigma^4}{n-1}$.
> **(d)** $\mathbb Es\le\sigma$ с равенством лишь при вырожденном $s^2$. Для нормального закона $\mathbb Es=c_4(n)\sigma$, где $c_4(n)=\sqrt{\frac2{n-1}}\,\Gamma(\frac n2)/\Gamma(\frac{n-1}2)$.

*Доказательство.* **(a)** Th. 5.2 и Th. 5.7.

**(b)** Сначала тождество:
$$\sum_{i<j}(X_i-X_j)^2=\frac12\sum_{i,j}(X_i-X_j)^2=n\sum_iX_i^2-\Bigl(\sum_iX_i\Bigr)^2=n\sum_i(X_i-\bar X)^2 .$$
Значит, $s^2=\binom n2^{-1}\sum_{i<j}h(X_i,X_j)$ с $h(x,y)=\frac12(x-y)^2$ — U-статистика, и $\mathbb Eh=\frac12\bigl(\operatorname{Var}X_1+\operatorname{Var}X_2\bigr)=\sigma^2$.

**(c)** Применим Лемму 11.2. Пусть $A=X_1-\mu$, $B=X_2-\mu$. Тогда $h_1(x)=\frac12\bigl((x-\mu)^2+\sigma^2\bigr)$ и $\zeta_1=\frac14(\mu_4-\sigma^4)$. Нечётные смешанные моменты независимых центрированных $A,B$ равны нулю, поэтому $\mathbb E(A-B)^4=2\mu_4+6\sigma^4$ и $\zeta_2=\frac14(2\mu_4+6\sigma^4)-\sigma^4=\frac12(\mu_4+\sigma^4)$. Подставляем:
$$\operatorname{Var}s^2=\frac{2}{n(n-1)}\Bigl[\frac{(n-2)(\mu_4-\sigma^4)}2+\frac{\mu_4+\sigma^4}2\Bigr]=\frac{(n-1)\mu_4-(n-3)\sigma^4}{n(n-1)} .$$
Для нормального закона $\mu_4=3\sigma^4$, и получается $2\sigma^4/(n-1)$.

**(d)** По неравенству Йенсена (Th. 5.5(c)) для вогнутого корня $\mathbb E\sqrt{s^2}\le\sqrt{\mathbb Es^2}=\sigma$. Для нормального закона используем факт, что $(n-1)s^2/\sigma^2\sim\chi^2_{n-1}$ (приводим без доказательства; доказывается в гл. 15). Тогда $\mathbb Es=\frac{\sigma}{\sqrt{n-1}}\mathbb E\sqrt{\chi^2_{n-1}}$, а $\mathbb E\sqrt{\chi^2_k}=\sqrt2\,\Gamma(\frac{k+1}2)/\Gamma(\frac k2)$ — интеграл от плотности $\chi^2$. $\blacksquare$

Th. 11.3(c) проверена *точно* перебором всех $6^n$, $2^n$ и $3^n$ выборок при $n=2,3,4$ (табл. 11.1). Формула работает для любого закона, и коэффициент эксцесса заметно влияет на точность $s^2$: при одинаковом $n$ дисперсия $s^2$ для скошенного закона с положительным эксцессом больше нормального значения $2\sigma^4/(n-1)$, а для кости с отрицательным эксцессом — меньше.

**Табл. 11.1. Точная проверка Th. 11.3 перебором всех выборок** (`check_11_theory.py`; все равенства — в дробях).

| Закон | $\mu$ | $\sigma^2$ | эксцесс $\mu_4/\sigma^4-3$ | $\operatorname{Var}s^2$ при $n=2$ | $n=3$ | $n=4$ | $\mathbb Es^2$ |
|---|---|---|---|---|---|---|---|
| кость $\{1,\dots,6\}$ | {{theory:enumeration.die.mu|frac}} | {{theory:enumeration.die.sigma2|frac}} | {{theory:enumeration.die.kurt_excess|.4f}} | {{theory:enumeration.die.rows.0.Var_s2|frac}} | {{theory:enumeration.die.rows.1.Var_s2|frac}} | {{theory:enumeration.die.rows.2.Var_s2|frac}} | $=\sigma^2$ при всех $n$ |
| Bernoulli(1/3) | {{theory:enumeration.bern13.mu|frac}} | {{theory:enumeration.bern13.sigma2|frac}} | {{theory:enumeration.bern13.kurt_excess|.4f}} | {{theory:enumeration.bern13.rows.0.Var_s2|frac}} | {{theory:enumeration.bern13.rows.1.Var_s2|frac}} | {{theory:enumeration.bern13.rows.2.Var_s2|frac}} | $=\sigma^2$ |
| $\{0,1,5\}$ с вер. $\frac12,\frac13,\frac16$ | {{theory:enumeration.skew.mu|frac}} | {{theory:enumeration.skew.sigma2|frac}} | {{theory:enumeration.skew.kurt_excess|.4f}} | {{theory:enumeration.skew.rows.0.Var_s2|frac}} | {{theory:enumeration.skew.rows.1.Var_s2|frac}} | {{theory:enumeration.skew.rows.2.Var_s2|frac}} | $=\sigma^2$ |

Во всех 9 случаях совпали также $\mathbb E\bar X=\mu$, $\operatorname{Var}\bar X=\sigma^2/n$ и $\mathbb E\hat\sigma^2=\frac{n-1}n\sigma^2$.

**Какой делитель лучше?** Для нормального закона $\sum(X_i-\bar X)^2/\sigma^2\sim\chi^2_{n-1}$ имеет среднее $n-1$ и дисперсию $2(n-1)$. По Th. 11.1 оценка $\sum(X_i-\bar X)^2/c$ имеет
$$\frac{\mathrm{MSE}}{\sigma^4}=\frac{2(n-1)}{c^2}+\Bigl(\frac{n-1}c-1\Bigr)^2 .$$
Производная по $c$ обращается в ноль при $c=n+1$. Несмещённый делитель $n-1$ — не лучший по MSE: при $n=10$ MSE равен ${{theory:divisors.2.mse_s2|frac}}\sigma^4$ для $c=n-1$, ${{theory:divisors.2.mse_mle|frac}}\sigma^4$ для $c=n$ и ${{theory:divisors.2.mse_n1|frac}}\sigma^4$ для $c=n+1$ (табл. 11.2, рис. 11.2). Перебор целых $c$ в `check_11_theory.py` подтверждает минимум при $c=n+1$ для всех $n$ из таблицы.

**Табл. 11.2. Оценки дисперсии нормального закона: MSE в единицах $\sigma^4$ и смещение $s$** (`check_11_theory.py`; $c_4$ — формула Th. 11.3(d), сверенная с квадратурой до $10^{-9}$).

| $n$ | MSE, $c=n-1$ ($s^2$) | MSE, $c=n$ ($\hat\sigma^2$) | MSE, $c=n+1$ | $\operatorname{Var}s^2$ / граница Крамера–Рао | $c_4(n)=\mathbb Es/\sigma$ |
|---|---|---|---|---|---|
| 2 | {{theory:divisors.0.mse_s2|frac}} | {{theory:divisors.0.mse_mle|frac}} | {{theory:divisors.0.mse_n1|frac}} | {{theory:divisors.0.var_s2_over_crlb|frac}} | {{theory:c4.0.c4|.4f}} |
| 5 | {{theory:divisors.1.mse_s2|frac}} | {{theory:divisors.1.mse_mle|frac}} | {{theory:divisors.1.mse_n1|frac}} | {{theory:divisors.1.var_s2_over_crlb|frac}} | {{theory:c4.2.c4|.4f}} |
| 10 | {{theory:divisors.2.mse_s2|frac}} | {{theory:divisors.2.mse_mle|frac}} | {{theory:divisors.2.mse_n1|frac}} | {{theory:divisors.2.var_s2_over_crlb|frac}} | {{theory:c4.3.c4|.4f}} |
| 30 | {{theory:divisors.3.mse_s2|frac}} | {{theory:divisors.3.mse_mle|frac}} | {{theory:divisors.3.mse_n1|frac}} | {{theory:divisors.3.var_s2_over_crlb|frac}} | {{theory:c4.4.c4|.4f}} |
| 100 | {{theory:divisors.4.mse_s2|frac}} | {{theory:divisors.4.mse_mle|frac}} | {{theory:divisors.4.mse_n1|frac}} | {{theory:divisors.4.var_s2_over_crlb|frac}} | {{theory:c4.5.c4|.4f}} |

![](figures/fig02_bessel.png)

*Рис. 11.2.* Слева — выборочные распределения $s^2$ и $\hat\sigma^2$ для $N(10,2^2)$ при $n=5$ ($5\cdot10^4$ значений из `data/sampling.npz`): среднее $s^2$ совпадает с $\sigma^2=4$, а $\hat\sigma^2$ сдвинуто на $\sigma^2/n$. Справа — точный MSE оценки $\sum(X_i-\bar X)^2/c$ как функция делителя $c$: минимум при $c=n+1$.

## Состоятельность

> **Теорема 11.4 (состоятельность).**
> **(a)** Если $b_\theta(\hat g_n)\to0$ и $\operatorname{Var}_\theta\hat g_n\to0$, то $\hat g_n$ состоятельна.
> **(b)** Если $\hat g_n\xrightarrow{P}g$ и функция $\psi$ непрерывна в точке $g$, то $\psi(\hat g_n)\xrightarrow{P}\psi(g)$.
> **(c)** При $\sigma^2<\infty$ оценки $\bar X$, $s^2$, $\hat\sigma^2$, $s$ состоятельны; $\bar X$ состоятельна и без конечной дисперсии, если $\mathbb E\lvert X\rvert<\infty$.
> **(d)** Несмещённость не влечёт состоятельности, а состоятельность — несмещённости.

*Доказательство.* **(a)** По неравенству Маркова для $(\hat g_n-g)^2$ (Th. 5.5(a)) и Th. 11.1: $P(\lvert\hat g_n-g\rvert>\varepsilon)\le\mathrm{MSE}/\varepsilon^2=(\operatorname{Var}+b^2)/\varepsilon^2\to0$. **(b)** Th. 9.8. **(c)** $\bar X\to\mu$ по Th. 9.3. Далее $s^2=\frac n{n-1}\bigl(\overline{X^2}-\bar X^2\bigr)$, $\overline{X^2}\to\mathbb EX^2$ по Th. 9.3, и применяем (b) к непрерывной функции $(a,b)\mapsto a-b^2$; для $s$ — к $\sqrt{\cdot}$. **(d)** $\hat g_n=X_1$ несмещённо оценивает $\mu$ при любом $n$, но $P(\lvert X_1-\mu\rvert>\varepsilon)$ от $n$ не зависит. Оценка $\hat\sigma^2$ смещена при каждом $n$, но состоятельна по (c). $\blacksquare$

Для закона Коши $\bar X_n$ распределено так же, как $X_1$ (Th. 8.7), поэтому среднее не состоятельно, хотя медиана — состоятельна (Th. 11.11). Табл. 11.3 и рис. 11.3 показывают, *как быстро* убывает $P(\lvert\hat g_n-g\rvert>\varepsilon)$ у разных оценок.

**Табл. 11.3. Точные вероятности $P(\lvert\hat\theta_n-\theta\rvert>\varepsilon)$ и Монте-Карло** (`check_11_consistency.py`; $\varepsilon=0.1$, для равномерного $\varepsilon=0.01$; MC — $10^4$ повторов, в скобках).

| Оценка | $n=11$ | $n=101$ (MC) | $n=1001$ (MC) | $n=10001$ |
|---|---|---|---|---|
| $\bar X$, $N(0,1)$ | {{consistency:exact.xbar.0|.3f}} | {{consistency:exact.xbar.2|.4f}} ({{consistency:mc.101.xbar.p_hat|.4f}}) | {{consistency:exact.xbar.4|sci}} ({{consistency:mc.1001.xbar.p_hat|.4f}}) | {{consistency:exact.xbar.6|sci}} |
| $s^2$, $N(0,1)$ | {{consistency:exact.s2.0|.3f}} | {{consistency:exact.s2.2|.4f}} ({{consistency:mc.101.s2.p_hat|.4f}}) | {{consistency:exact.s2.4|.4f}} ({{consistency:mc.1001.s2.p_hat|.4f}}) | {{consistency:exact.s2.6|sci}} |
| медиана, $N(0,1)$ | {{consistency:exact.median.0|.3f}} | {{consistency:exact.median.2|.4f}} ({{consistency:mc.101.median.p_hat|.4f}}) | {{consistency:exact.median.4|.4f}} ({{consistency:mc.1001.median.p_hat|.4f}}) | {{consistency:exact.median.6|sci}} |
| $\frac{n+1}n\max$, $U(0,1)$, $\varepsilon=0.01$ | {{consistency:exact.unif_max.0|.3f}} | {{consistency:exact.unif_max.2|.4f}} ({{consistency:mc.101.unif_max.p_hat|.4f}}) | {{consistency:exact.unif_max.4|sci}} ({{consistency:mc.1001.unif_max.p_hat|.4f}}) | {{consistency:exact.unif_max.6|sci}} |
| $X_1$ (несмещённая) | {{consistency:exact.x1.0|.3f}} | {{consistency:exact.x1.2|.4f}} ({{consistency:mc.101.x1.p_hat|.4f}}) | {{consistency:exact.x1.4|.4f}} ({{consistency:mc.1001.x1.p_hat|.4f}}) | {{consistency:exact.x1.6|.4f}} |
| $\bar X$, Коши | {{consistency:exact.cauchy_mean.0|.3f}} | {{consistency:exact.cauchy_mean.2|.4f}} ({{consistency:mc.101.cauchy_mean.p_hat|.4f}}) | {{consistency:exact.cauchy_mean.4|.4f}} ({{consistency:mc.1001.cauchy_mean.p_hat|.4f}}) | {{consistency:exact.cauchy_mean.6|.4f}} |

Точные значения: $2\Phi(-\varepsilon\sqrt n)$ для $\bar X$; хвосты $\chi^2_{n-1}$ для $s^2$; для медианы $P(\mathrm{med}\le a)=P\bigl(\mathrm{Bin}(n,\Phi(a))\ge\frac{n+1}2\bigr)$; для максимума $P(\max\le m)=m^n$; для Коши $1-\frac2\pi\operatorname{arctg}\varepsilon$. Все MC-частоты накрывают точные значения своими 95%-ми интервалами Клоппера–Пирсона. У $\frac{n+1}n\max$ вероятность убывает быстрее всех, хотя $\varepsilon$ в 10 раз меньше: её дисперсия $\theta^2/(n(n+2))$ убывает как $n^{-2}$ (наклон в логарифмическом масштабе {{consistency:rate.slope_unif|.3f}} на сетке $n$ табл. 11.3).

![](figures/fig03_consistency.png)

*Рис. 11.3.* Точные вероятности $P(\lvert\hat\theta_n-\theta\rvert>\varepsilon)$ (линии) и Монте-Карло при $n=101$ и $1001$ (крестики), `check_11_consistency.py`. Несмещённая $X_1$ и среднее Коши — горизонтальные линии: несостоятельные оценки не улучшаются с ростом $n$.

## Нижняя граница дисперсии

> **Лемма 11.5 (свойства вклада).** В регулярной модели (Опр. 11.8): **(a)** $\mathbb E_\theta\ell'(\theta;X)=0$; **(b)** $I(\theta)=\operatorname{Var}_\theta\ell'(\theta;X)=-\mathbb E_\theta\ell''(\theta;X)$; **(c)** $\mathbb E_\theta U_n=0$ и $\operatorname{Var}_\theta U_n=nI(\theta)$.

*Доказательство.* **(a)** Дифференцируем $\int f(x;\theta)\,dx=1$ (условие R3): $0=\int\partial_\theta f\,dx=\int\frac{\partial_\theta f}{f}f\,dx=\mathbb E\ell'$, интеграл берётся по носителю, который по R1 от $\theta$ не зависит. **(b)** $\ell''=\frac{\partial^2_\theta f}{f}-\bigl(\frac{\partial_\theta f}{f}\bigr)^2$. Математическое ожидание первого слагаемого равно $\int\partial^2_\theta f\,dx=0$ (снова R3). Значит, $\mathbb E\ell''=-\mathbb E\ell'^2=-I$, а по (a) $\mathbb E\ell'^2=\operatorname{Var}\ell'$. **(c)** Слагаемые $U_n$ независимы, одинаково распределены и центрированы; дисперсия суммы — Th. 5.7. $\blacksquare$

Лемма проверена для шести семейств (табл. 11.4): $\mathbb E\ell'$ равно нулю до $10^{-9}$, а $\mathbb E\ell'^2$ и $-\mathbb E\ell''$ совпадают с формулами.

**Табл. 11.4. Информация Фишера: две формулы Леммы 11.5 против явного выражения** (`check_11_theory.py`; Бернулли — точно в дробях, Пуассон — ряд, остальные — квадратуры).

| Семейство, параметр | $\mathbb E\ell'$ | $\mathbb E\ell'^2$ | $-\mathbb E\ell''$ | формула $I(\theta)$ |
|---|---|---|---|---|
| Бернулли, $p={{theory:fisher.bernoulli.theta|frac}}$ | {{theory:fisher.bernoulli.E_score|frac}} | {{theory:fisher.bernoulli.E_score2|frac}} | {{theory:fisher.bernoulli.minus_E_d2|frac}} | $1/(p(1-p))$ |
| Пуассон, $\lambda=3$ | {{theory:fisher.poisson.E_score|.1e}} | {{theory:fisher.poisson.E_score2|.6f}} | {{theory:fisher.poisson.minus_E_d2|.6f}} | $1/\lambda$ |
| нормальный, $\mu$ ($\sigma=2$) | {{theory:fisher.normal_mu.E_score|.1e}} | {{theory:fisher.normal_mu.E_score2|.6f}} | {{theory:fisher.normal_mu.minus_E_d2|.6f}} | $1/\sigma^2$ |
| нормальный, $\sigma^2=4$ | {{theory:fisher.normal_var.E_score|.1e}} | {{theory:fisher.normal_var.E_score2|.6f}} | {{theory:fisher.normal_var.minus_E_d2|.6f}} | $1/(2\sigma^4)$ |
| экспоненциальный, $\lambda=2$ | {{theory:fisher.exp_rate.E_score|.1e}} | {{theory:fisher.exp_rate.E_score2|.6f}} | {{theory:fisher.exp_rate.minus_E_d2|.6f}} | $1/\lambda^2$ |
| гамма, форма $k=3$ | {{theory:fisher.gamma_shape.E_score|.1e}} | {{theory:fisher.gamma_shape.E_score2|.6f}} | {{theory:fisher.gamma_shape.minus_E_d2|.6f}} | $\psi'(k)$ (тригамма) |

> **Теорема 11.6 (неравенство Крамера–Рао).** Пусть модель регулярна, $T$ — несмещённая оценка $g(\theta)$ с $\mathbb E_\theta T^2<\infty$, и производную $\frac{d}{d\theta}\int T(\mathbf x)f_n(\mathbf x;\theta)\,d\mathbf x$ можно вычислять под знаком интеграла ($f_n=\prod f(x_i;\theta)$). Тогда
> $$\operatorname{Var}_\theta T\ \ge\ \frac{g'(\theta)^2}{nI(\theta)} .$$
> Равенство при данном $\theta$ выполняется тогда и только тогда, когда $U_n(\theta)=a(\theta)\bigl(T-g(\theta)\bigr)$ почти наверное для некоторого числа $a(\theta)$.

*Доказательство.* Дифференцируя $g(\theta)=\int Tf_n\,d\mathbf x$, получаем
$$g'(\theta)=\int T\,\partial_\theta f_n\,d\mathbf x=\int T\,\frac{\partial_\theta f_n}{f_n}f_n\,d\mathbf x=\mathbb E[TU_n]=\operatorname{Cov}(T,U_n),$$
последнее равенство — по Лемме 11.5(c), $\mathbb EU_n=0$. По неравенству Коши–Буняковского (Th. 5.5(d)) $\operatorname{Cov}(T,U_n)^2\le\operatorname{Var}T\cdot\operatorname{Var}U_n=\operatorname{Var}T\cdot nI(\theta)$. Равенство в нём равносильно $\lvert\rho(T,U_n)\rvert=1$, то есть линейной связи почти наверное (Утв. 10.6(b)); так как $\mathbb EU_n=0$ и $\mathbb ET=g$, связь имеет вид $U_n=a(T-g)$. $\blacksquare$

**Когда граница достигается.** Если $f(x;\theta)=h(x)\exp\bigl(\eta(\theta)t(x)-A(\theta)\bigr)$ (экспоненциальное семейство), то $U_n=\eta'(\theta)\bigl(\sum t(X_i)-nA'(\theta)/\eta'(\theta)\bigr)$ линейно по $\bar t=\frac1n\sum t(X_i)$, и $\bar t$ — эффективная оценка своего среднего. Так эффективны $\bar X$ для $p$ Бернулли, $\lambda$ Пуассона, $\mu$ нормали и $1/\lambda$ экспоненциального закона, а $\frac1n\sum(X_i-\mu)^2$ — для $\sigma^2$ при известном $\mu$. Для любой другой функции параметра граница, как правило, недостижима (табл. 11.5).

**Когда граница неприменима.** Для $U(0,\theta)$ носитель $[0,\theta]$ зависит от $\theta$ — нарушено R1. Формальное выражение $I(\theta)=\mathbb E(\partial_\theta\ln\theta^{-1})^2=1/\theta^2$ дало бы «границу» $\theta^2/n$, а дисперсия $\frac{n+1}n\max X_i$ равна $\theta^2/(n(n+2))$ — меньше в $n+2$ раз (рис. 11.1). Противоречия нет: теорема к этой модели не применима.

## Достаточность и улучшение оценок

> **Теорема 11.7 (критерий факторизации).** Статистика $S$ достаточна тогда и только тогда, когда $f_n(\mathbf x;\theta)=G(S(\mathbf x);\theta)\,H(\mathbf x)$ для некоторых функций $G\ge0$, $H\ge0$.

*Доказательство (дискретный случай).* *Необходимость.* Если $S$ достаточна, то $P_\theta(\mathbf X=\mathbf x)=P_\theta(S=S(\mathbf x))\,P(\mathbf X=\mathbf x\mid S=S(\mathbf x))$, и второй множитель от $\theta$ не зависит: берём $G(s;\theta)=P_\theta(S=s)$, $H(\mathbf x)=P(\mathbf X=\mathbf x\mid S=S(\mathbf x))$. *Достаточность.* При $S(\mathbf x)=s$ и $P_\theta(S=s)>0$
$$P_\theta(\mathbf X=\mathbf x\mid S=s)=\frac{G(s;\theta)H(\mathbf x)}{\sum_{\mathbf y:\,S(\mathbf y)=s}G(s;\theta)H(\mathbf y)}=\frac{H(\mathbf x)}{\sum_{\mathbf y:\,S(\mathbf y)=s}H(\mathbf y)},$$
что от $\theta$ не зависит. Непрерывный случай доказывается теми же выкладками с условными плотностями при дополнительных условиях измеримости; приводим его без доказательства. $\blacksquare$

> **Теорема 11.8 (Рао–Блэкуэлл).** Пусть $S$ достаточна, $T$ — оценка $g(\theta)$ с $\mathbb ET^2<\infty$, и $T^*=\mathbb E[T\mid S]$. Тогда $T^*$ — статистика, $\mathbb E_\theta T^*=\mathbb E_\theta T$ и
> $$\mathrm{MSE}_\theta(T)=\mathrm{MSE}_\theta(T^*)+\mathbb E_\theta\operatorname{Var}(T\mid S)\ \ge\ \mathrm{MSE}_\theta(T^*),$$
> с равенством только если $T$ — функция от $S$ почти наверное.

*Доказательство.* Условное распределение выборки при данном $S$ не зависит от $\theta$ (достаточность), поэтому $\mathbb E[T\mid S]$ вычисляется без знания $\theta$ — это статистика. По Th. 10.2 $\mathbb ET^*=\mathbb ET$. Применим Th. 10.4 к $T-g(\theta)$ при условии $S$:
$$\mathbb E(T-g)^2=\mathbb E\operatorname{Var}(T\mid S)+\mathbb E\bigl(\mathbb E[T\mid S]-g\bigr)^2 .$$
Первое слагаемое неотрицательно и равно нулю, только если $T=\mathbb E[T\mid S]$ почти наверное. $\blacksquare$

> **Теорема 11.9 (Леман–Шеффе).** Если $S$ — полная достаточная статистика и $T^*=\varphi(S)$ — несмещённая оценка $g(\theta)$ с конечной дисперсией, то $T^*$ — единственная (почти наверное) НОМД для $g(\theta)$.

*Доказательство.* Пусть $T$ — любая несмещённая оценка $g$. По Th. 11.8 $\psi(S)=\mathbb E[T\mid S]$ несмещённая и $\operatorname{Var}\psi(S)\le\operatorname{Var}T$. Далее $\mathbb E_\theta[\varphi(S)-\psi(S)]=g-g=0$ при всех $\theta$, и по полноте $\varphi(S)=\psi(S)$ почти наверное. Значит, $\operatorname{Var}T^*\le\operatorname{Var}T$. Если $T$ тоже НОМД, то $\operatorname{Var}T=\operatorname{Var}T^*=\operatorname{Var}\psi(S)$, и по Th. 11.8 $\mathbb E\operatorname{Var}(T\mid S)=0$, то есть $T=\psi(S)=T^*$ почти наверное. $\blacksquare$

> **Утверждение 11.10 (полные достаточные статистики и НОМД).**
> **(a)** Пуассон($\lambda$): $S=\sum X_i$ полна и достаточна; НОМД для $e^{-\lambda}=P(X=0)$ — $\bigl(\frac{n-1}n\bigr)^S$.
> **(b)** Бернулли($p$): $S=\sum X_i$ полна и достаточна; НОМД для $p^2$ — $\dfrac{S(S-1)}{n(n-1)}$.
> **(c)** $U(0,\theta)$: $M=\max X_i$ полна и достаточна; НОМД для $\theta$ — $\frac{n+1}nM$.
> **(d)** $N(\mu,\sigma^2)$: $(\bar X,s^2)$ полна и достаточна (приводим без доказательства — теорема о полноте экспоненциальных семейств); $s^2$ — НОМД для $\sigma^2$, хотя $\operatorname{Var}s^2=\frac{2\sigma^4}{n-1}$ больше границы Крамера–Рао $\frac{2\sigma^4}n$.

*Доказательство.* **(a)** Факторизация: $\prod_i\frac{\lambda^{x_i}e^{-\lambda}}{x_i!}=\lambda^{S}e^{-n\lambda}\cdot\prod_i\frac1{x_i!}$. Полнота: $S\sim\text{Poisson}(n\lambda)$, и $\mathbb E\varphi(S)=e^{-n\lambda}\sum_s\varphi(s)\frac{(n\lambda)^s}{s!}=0$ при всех $\lambda>0$ означает, что степенной ряд тождественно равен нулю, то есть все его коэффициенты $\varphi(s)/s!$ равны нулю. Улучшаем $T=\mathbf 1\{X_1=0\}$: при $S=s$ величина $X_1$ распределена как $\mathrm{Bin}(s,1/n)$ (условное распределение пуассоновских слагаемых при данной сумме — полиномиальное), поэтому $\mathbb E[T\mid S=s]=(1-1/n)^s$. По Th. 11.9 это НОМД.
**(b)** Факторизация $p^S(1-p)^{n-S}$. Полнота: $\mathbb E\varphi(S)=(1-p)^n\sum_s\varphi(s)\binom ns t^s$, $t=p/(1-p)$; многочлен от $t$ равен нулю при всех $t>0$, поэтому коэффициенты равны нулю. Улучшаем $X_1X_2$: при $S=s$ все $\binom ns$ расстановок единиц равновероятны, и $P(X_1=X_2=1\mid S=s)=\binom{n-2}{s-2}/\binom ns=\frac{s(s-1)}{n(n-1)}$.
**(c)** $f_n=\theta^{-n}\mathbf 1\{M\le\theta\}\mathbf 1\{\min x_i\ge0\}$ — факторизация. $M$ имеет плотность $nm^{n-1}/\theta^n$ на $[0,\theta]$. Если $\int_0^\theta\varphi(m)m^{n-1}\,dm=0$ при всех $\theta>0$, то интеграл от $\varphi(m)m^{n-1}$ по любому отрезку $[a,b]\subset[0,\infty)$ равен нулю, и функция равна нулю почти всюду (теорема Лебега о дифференцировании интеграла; приводим без доказательства). Несмещённость: $\mathbb EM=\frac n{n+1}\theta$.
**(d)** Остаётся применить Th. 11.9 и Th. 11.3(b),(c). $\blacksquare$

**Табл. 11.5. Дисперсии несмещённых оценок против границы Крамера–Рао** (`check_11_theory.py`: формулы проверены квадратурами, рядами или в дробях; эффективность = граница / дисперсия).

| Модель, оценка | $n$ | дисперсия | граница КР | эффективность |
|---|---|---|---|---|
| Exp($\lambda=2$), $\hat\lambda=(n-1)/\sum X_i$ (НОМД) | 5 | {{theory:cramer_rao.exp_rate.rows.0.var_unb|.4f}} | {{theory:cramer_rao.exp_rate.rows.0.crlb|.4f}} | {{theory:cramer_rao.exp_rate.rows.0.eff|.3f}} |
| | 20 | {{theory:cramer_rao.exp_rate.rows.2.var_unb|.4f}} | {{theory:cramer_rao.exp_rate.rows.2.crlb|.4f}} | {{theory:cramer_rao.exp_rate.rows.2.eff|.3f}} |
| | 50 | {{theory:cramer_rao.exp_rate.rows.3.var_unb|.4f}} | {{theory:cramer_rao.exp_rate.rows.3.crlb|.4f}} | {{theory:cramer_rao.exp_rate.rows.3.eff|.3f}} |
| Poisson($\lambda=2$), $e^{-\lambda}$: $\bigl(\frac{n-1}n\bigr)^S$ (НОМД) | 5 | {{theory:cramer_rao.poisson_exp.rows.0.var_rb|.5f}} | {{theory:cramer_rao.poisson_exp.rows.0.crlb|.5f}} | {{theory:cramer_rao.poisson_exp.rows.0.eff_rb|.3f}} |
| | 20 | {{theory:cramer_rao.poisson_exp.rows.2.var_rb|.5f}} | {{theory:cramer_rao.poisson_exp.rows.2.crlb|.5f}} | {{theory:cramer_rao.poisson_exp.rows.2.eff_rb|.3f}} |
| то же, наивная $\mathbf 1\{X_1=0\}$ | любое | {{theory:cramer_rao.poisson_exp.rows.0.var_naive|.5f}} | — | — |
| Bernoulli($p=0.3$), $p^2$: $\frac{S(S-1)}{n(n-1)}$ (НОМД) | 10 | {{theory:cramer_rao.bern_p2.var_rb|.5f}} | {{theory:cramer_rao.bern_p2.crlb|.5f}} | — |
| то же, наивная $X_1X_2$ | 10 | {{theory:cramer_rao.bern_p2.var_naive|.5f}} | — | — |
| $N(\mu,\sigma^2)$, $s^2$ (НОМД), в единицах $\sigma^4$ | 10 | {{theory:divisors.2.mse_s2|frac}} | $2/n$ | $(n-1)/n$ |

Ни одна из НОМД в таблице не достигает границы при конечном $n$, но эффективность стремится к 1: $(n-2)/n$ для экспоненциального закона, $\frac{\lambda/n}{e^{\lambda/n}-1}$ для Пуассона (точные формулы проверены). Рао–Блэкуэлл уменьшает дисперсию наивной оценки $\mathbf 1\{X_1=0\}$ при $n=20$ с {{theory:cramer_rao.poisson_exp.rows.2.var_naive|.4f}} до {{theory:cramer_rao.poisson_exp.rows.2.var_rb|.5f}}. Смещённые подстановки бывают близки по MSE: $1/\bar X$ для $\lambda$ имеет смещение $\lambda/(n-1)$ и MSE $\frac{\lambda^2(n+2)}{(n-1)(n-2)}$, при $n=10$ это {{theory:cramer_rao.exp_rate.rows.1.mse_mle|.4f}} против дисперсии НОМД {{theory:cramer_rao.exp_rate.rows.1.var_unb|.4f}}.

![](figures/fig04_cramer_rao.png)

*Рис. 11.4.* Слева — эффективность НОМД (граница Крамера–Рао / дисперсия) как функция $n$ по точным формулам; крестики — Монте-Карло ($2\cdot10^5$ повторов, `check_11_sampling.py`). Справа — MSE трёх оценок $e^{-\lambda}$ для Пуассона при $\lambda=2$: наивная $\mathbf 1\{X_1=0\}$ не улучшается с ростом $n$, улучшенная по Рао–Блэкуэллу близка к границе, подстановка $e^{-\bar X}$ смещена, но её MSE сравним.

## Устойчивые оценки центра

> **Теорема 11.11 (асимптотическая нормальность медианы).** Пусть $F$ имеет единственную медиану $m$ ($F(m)=\frac12$), дифференцируема в $m$ и $f(m)=F'(m)>0$. Тогда для нечётных $n$
> $$\sqrt n\,(\mathrm{med}_n-m)\xrightarrow{d}N\Bigl(0,\frac1{4f(m)^2}\Bigr).$$

*Доказательство.* Пусть $n=2k+1$, $t\in\mathbb R$ фиксировано, $a_n=m+t/\sqrt n$. Медиана не превосходит $a_n$ тогда и только тогда, когда не меньше $k+1$ наблюдений не превосходят $a_n$:
$$P(\sqrt n(\mathrm{med}_n-m)\le t)=P(N_n\ge k+1),\qquad N_n\sim\mathrm{Bin}(n,p_n),\quad p_n=F(a_n)=\tfrac12+\tfrac{f(m)t}{\sqrt n}+o\bigl(\tfrac1{\sqrt n}\bigr).$$
Положим $\sigma_n=\sqrt{np_n(1-p_n)}=\frac{\sqrt n}2(1+o(1))$. Тогда
$$\frac{k+1-np_n}{\sigma_n}=\frac{\frac{n+1}2-\frac n2-f(m)t\sqrt n+o(\sqrt n)}{\frac{\sqrt n}2(1+o(1))}\longrightarrow-2f(m)t .$$
Стандартизованная биномиальная величина $Z_n=(N_n-np_n)/\sigma_n$ сходится к $N(0,1)$ равномерно по порогу: по неравенству Берри–Эссеена (приводим без доказательства) $\sup_z\lvert P(Z_n\le z)-\Phi(z)\rvert\le C/\sigma_n\to0$, так как $p_n\to\frac12$. Поэтому $P(N_n\ge k+1)\to1-\Phi(-2f(m)t)=\Phi(2f(m)t)$ — функция распределения $N(0,1/(4f(m)^2))$ в точке $t$. $\blacksquare$

Для $N(\mu,\sigma^2)$ $f(m)=1/(\sigma\sqrt{2\pi})$, и асимптотическая дисперсия медианы равна $\frac{\pi}2\frac{\sigma^2}n$. ARE медианы относительно среднего равна $2/\pi\approx{{robust:are_normal_median_exact|.4f}}$: медиане нужно примерно в $\pi/2$ раза больше наблюдений. Для закона Лапласа ARE равна {{robust:table.laplace.are_median_vs_mean|.0f}} — медиана вдвое лучше. Проверка нормальности при $n={{robust:median_normality.n}}$: стандартизованные медианы ({{robust:median_normality.M|grp}} повторов) имеют sd {{robust:median_normality.z_sd|.4f}}, критерий Колмогорова против $N(0,1)$ даёт $p={{robust:median_normality.ks_pvalue|.2f}}$ (рис. 11.5 справа).

> **Утверждение 11.12 (асимптотика усечённого среднего; приводится без доказательства).** Для симметричного относительно 0 закона с плотностью, положительной в окрестности $\pm q$, $q=F^{-1}(1-\alpha)$, $\alpha$-усечённое среднее асимптотически нормально с дисперсией
> $$\frac1n\cdot\frac{\int_{-q}^{q}x^2\,dF(x)+2\alpha q^2}{(1-2\alpha)^2}$$
> (Bickel, 1965; Stigler, 1973).

**Табл. 11.6. Асимптотическая дисперсия ($\times n$) оценок центра и Монте-Карло при $n=1000$** (`check_11_robust.py`; MC — 5000 выборок, в скобках; 10%-усечённое среднее).

| Закон | среднее | медиана | усечённое 10% | ARE медиана/среднее | ARE усечённое/среднее |
|---|---|---|---|---|---|
| {{robust:table.normal.label}} | {{robust:table.normal.asym.mean|.3f}} ({{robust:table.normal.mc_1000.mean.nvar|.3f}}) | {{robust:table.normal.asym.median|.3f}} ({{robust:table.normal.mc_1000.median.nvar|.3f}}) | {{robust:table.normal.asym.trim|.3f}} ({{robust:table.normal.mc_1000.trim.nvar|.3f}}) | {{robust:table.normal.are_median_vs_mean|.3f}} | {{robust:table.normal.are_trim_vs_mean|.3f}} |
| {{robust:table.laplace.label}} | {{robust:table.laplace.asym.mean|.3f}} ({{robust:table.laplace.mc_1000.mean.nvar|.3f}}) | {{robust:table.laplace.asym.median|.3f}} ({{robust:table.laplace.mc_1000.median.nvar|.3f}}) | {{robust:table.laplace.asym.trim|.3f}} ({{robust:table.laplace.mc_1000.trim.nvar|.3f}}) | {{robust:table.laplace.are_median_vs_mean|.3f}} | {{robust:table.laplace.are_trim_vs_mean|.3f}} |
| {{robust:table.t3.label}} | {{robust:table.t3.asym.mean|.3f}} ({{robust:table.t3.mc_1000.mean.nvar|.3f}}) | {{robust:table.t3.asym.median|.3f}} ({{robust:table.t3.mc_1000.median.nvar|.3f}}) | {{robust:table.t3.asym.trim|.3f}} ({{robust:table.t3.mc_1000.trim.nvar|.3f}}) | {{robust:table.t3.are_median_vs_mean|.3f}} | {{robust:table.t3.are_trim_vs_mean|.3f}} |
| {{robust:table.contam.label}} | {{robust:table.contam.asym.mean|.3f}} ({{robust:table.contam.mc_1000.mean.nvar|.3f}}) | {{robust:table.contam.asym.median|.3f}} ({{robust:table.contam.mc_1000.median.nvar|.3f}}) | {{robust:table.contam.asym.trim|.3f}} ({{robust:table.contam.mc_1000.trim.nvar|.3f}}) | {{robust:table.contam.are_median_vs_mean|.3f}} | {{robust:table.contam.are_trim_vs_mean|.3f}} |
| {{robust:table.cauchy.label}} | $\infty$ (несостоятельно) | {{robust:table.cauchy.asym.median|.3f}} ({{robust:table.cauchy.mc_1000.median.nvar|.3f}}) | {{robust:table.cauchy.asym.trim|.3f}} ({{robust:table.cauchy.mc_1000.trim.nvar|.3f}}) | $\infty$ | $\infty$ |

Медиана — не «лучшая оценка центра», а оценка с ARE $2/\pi\approx{{robust:are_normal_median_exact|.3f}}$ на нормальных данных и выигрывающая на тяжёлых хвостах. Усечённое среднее — компромисс: на нормали оно теряет лишь {{robust:table.normal.are_trim_vs_mean|.3f}} против 1, а при 10% загрязнения выигрывает у обеих альтернатив. Для закона Коши среднее $\bar X_{1000}$ распределено как одно наблюдение: критерий Колмогорова против Коши(0, 1) даёт $p={{robust:cauchy_mean.1000.ks_pvalue|.2f}}$, частота $\lvert\bar X\rvert>1$ равна {{robust:cauchy_mean.1000.abs_gt1.p_hat|.4f}} против $1/2$.

![](figures/fig05_robust.png)

*Рис. 11.5.* Слева — асимптотические $n\cdot\operatorname{Var}$ среднего, медианы и 10%-усечённого среднего для пяти законов (столбцы) и Монте-Карло при $n=1000$ (черты), `check_11_robust.py`. В центре — $10^4$ средних по $n=1000$ наблюдений Коши против плотности одного наблюдения. Справа — стандартизованная медиана нормальной выборки, $n=1001$, против $N(0,1)$ (Th. 11.11).

## Сжатие: несмещённость — не цель

> **Теорема 11.13 (Джеймс–Стейн).** Пусть $\mathbf X\sim N_d(\boldsymbol\theta,I)$, $d\ge3$, и
> $$\delta_{JS}(\mathbf X)=\Bigl(1-\frac{d-2}{\lvert\mathbf X\rvert^2}\Bigr)\mathbf X .$$
> Тогда $\mathbb E\lvert\delta_{JS}-\boldsymbol\theta\rvert^2=d-(d-2)^2\,\mathbb E\lvert\mathbf X\rvert^{-2}<d=\mathbb E\lvert\mathbf X-\boldsymbol\theta\rvert^2$ при всех $\boldsymbol\theta$.

*Доказательство.* **Шаг 1 (лемма Стейна).** Пусть $Z\sim N(\theta,1)$, $\varphi$ — плотность $N(0,1)$, $g$ абсолютно непрерывна и $\mathbb E\lvert g'(Z)\rvert<\infty$. Тогда $\mathbb E[(Z-\theta)g(Z)]=\mathbb Eg'(Z)$. Действительно, $\varphi(y-\theta)=\int_y^\infty(z-\theta)\varphi(z-\theta)\,dz$ при $y>\theta$ и $=-\int_{-\infty}^y(z-\theta)\varphi(z-\theta)\,dz$ при $y<\theta$. Подставим это в $\mathbb Eg'(Z)=\int g'(y)\varphi(y-\theta)\,dy$ и поменяем порядок интегрирования (теорема Фубини, законна в силу $\mathbb E\lvert g'\rvert<\infty$):
$$\begin{aligned}\mathbb Eg'(Z)&=\int_\theta^\infty(z-\theta)\varphi(z-\theta)\bigl(g(z)-g(\theta)\bigr)dz+\int_{-\infty}^\theta(z-\theta)\varphi(z-\theta)\bigl(g(z)-g(\theta)\bigr)dz\\&=\mathbb E[(Z-\theta)g(Z)],\end{aligned}$$
так как $\mathbb E[(Z-\theta)]g(\theta)=0$.

**Шаг 2 (многомерный случай).** Для $g_i(\mathbf x)=x_i/\lvert\mathbf x\rvert^2$ применим Шаг 1 по координате $x_i$ при фиксированных остальных (они не все нулевые с вероятностью 1) и усредним по остальным координатам (Th. 10.2). Получаем $\mathbb E[(X_i-\theta_i)g_i(\mathbf X)]=\mathbb E\,\partial_ig_i(\mathbf X)$. Здесь $\partial_ig_i=\lvert\mathbf x\rvert^{-2}-2x_i^2\lvert\mathbf x\rvert^{-4}$, поэтому $\sum_i\partial_ig_i=(d-2)\lvert\mathbf x\rvert^{-2}$. Интегрируемость: плотность $\lvert\mathbf X\rvert^2$ около нуля имеет порядок $r^{d/2-1}$, и $\mathbb E\lvert\mathbf X\rvert^{-2}<\infty$ при $d\ge3$.

**Шаг 3 (риск).** Раскроем квадрат:
$$\lvert\delta_{JS}-\boldsymbol\theta\rvert^2=\lvert\mathbf X-\boldsymbol\theta\rvert^2-2(d-2)\sum_i(X_i-\theta_i)g_i(\mathbf X)+\frac{(d-2)^2}{\lvert\mathbf X\rvert^2}.$$
По Шагу 2 математическое ожидание равно $d-2(d-2)^2\mathbb E\lvert\mathbf X\rvert^{-2}+(d-2)^2\mathbb E\lvert\mathbf X\rvert^{-2}$. $\blacksquare$

При $\boldsymbol\theta=0$ $\lvert\mathbf X\rvert^2\sim\chi^2_d$, $\mathbb E\lvert\mathbf X\rvert^{-2}=1/(d-2)$, и риск равен $2$ вместо $d$. В общем случае $\lvert\mathbf X\rvert^2$ — нецентральное $\chi^2_d(\lvert\boldsymbol\theta\rvert^2)$, пуассоновская смесь $\chi^2_{d+2K}$ с $K\sim\text{Poisson}(\lvert\boldsymbol\theta\rvert^2/2)$ (приводим без доказательства), что даёт точную формулу риска рядом. Она проверена Монте-Карло в примере 11.4. Оценка $\mathbf X$ (она же ОМП, гл. 12) *недопустима* при $d\ge3$: существует оценка, лучшая при каждом $\boldsymbol\theta$. Сжатие к нулю (или к общему среднему) — прообраз гребневой регрессии (L2-регуляризации, гл. 31) и байесовского усреднения (гл. 33).

## Зависимые наблюдения и поправка смещения

> **Утверждение 11.14 (среднее и дисперсия стационарного ряда).** Пусть $X_1,\dots,X_n$ — слабо стационарный ряд со средним $\mu$ и автоковариацией $\gamma(h)$. Тогда $\mathbb E\bar X=\mu$,
> $$\operatorname{Var}\bar X=\frac1n\sum_{\lvert h\rvert<n}\Bigl(1-\frac{\lvert h\rvert}n\Bigr)\gamma(h),\qquad \mathbb Es^2=\frac n{n-1}\bigl(\gamma(0)-\operatorname{Var}\bar X\bigr).$$
> Для AR(1) с $\gamma(h)=\gamma(0)\varphi^{\lvert h\rvert}$ отношение $n_{\text{eff}}=\gamma(0)/\operatorname{Var}\bar X$ (*эффективный объём*) ведёт себя как $n\frac{1-\varphi}{1+\varphi}$.

*Доказательство.* Первая формула — Th. 5.7 с группировкой пар по расстоянию $h$ (пар с расстоянием $h\ge1$ ровно $2(n-h)$, как в Th. 9.2). Для второй: $\sum(X_i-\bar X)^2=\sum(X_i-\mu)^2-n(\bar X-\mu)^2$, и математическое ожидание равно $n\gamma(0)-n\operatorname{Var}\bar X$. Для AR(1) $\sum_{\lvert h\rvert<n}(1-\lvert h\rvert/n)\varphi^{\lvert h\rvert}\to\sum_{h\in\mathbb Z}\varphi^{\lvert h\rvert}=\frac{1+\varphi}{1-\varphi}$ (мажорируемая сходимость ряда). $\blacksquare$

При положительной автокорреляции $s^2$ смещена *вниз*, а $s^2/n$ занижает $\operatorname{Var}\bar X$ в $\approx\frac{1+\varphi}{1-\varphi}$ раз — пример 11.3.

> **Утверждение 11.15 (складной нож).** Пусть $\hat\theta_m$ — оценка по выборке объёма $m$ и $\mathbb E\hat\theta_m=\theta+\frac am+\frac b{m^2}+O(m^{-3})$. Пусть $\hat\theta_{(-i)}$ — оценка по выборке без $i$-го наблюдения и $\bar\theta_{(\cdot)}=\frac1n\sum_i\hat\theta_{(-i)}$. Тогда *оценка складного ножа* $\hat\theta_J=n\hat\theta_n-(n-1)\bar\theta_{(\cdot)}$ имеет смещение $-\frac{b}{n(n-1)}+O(n^{-2})=O(n^{-2})$.

*Доказательство.* $\mathbb E\hat\theta_J=n\bigl(\theta+\frac an+\frac b{n^2}\bigr)-(n-1)\bigl(\theta+\frac a{n-1}+\frac b{(n-1)^2}\bigr)+O(n^{-2})=\theta+\frac bn-\frac b{n-1}+O(n^{-2})$, и $\frac bn-\frac b{n-1}=-\frac b{n(n-1)}$. $\blacksquare$

Для $\hat\lambda=1/\bar X$ экспоненциального закона это видно точно. $\mathbb E\frac m{S_m}=\frac{m\lambda}{m-1}$, поэтому
$$\mathbb E\hat\lambda_J=n\cdot\frac{n\lambda}{n-1}-(n-1)\cdot\frac{(n-1)\lambda}{n-2}=\lambda-\frac{\lambda}{(n-1)(n-2)} .$$
Смещение уменьшается с $\frac{\lambda}{n-1}$ до $-\frac{\lambda}{(n-1)(n-2)}$ (табл. 11.12).

# 11.5 Рабочие формулы

**Табл. 11.7. Свойства основных оценок** (несмещённость и дисперсии — `check_11_theory.py` точно и `check_11_sampling.py` Монте-Карло; состоятельность — `check_11_consistency.py`; эффективность — `check_11_theory.py`, `check_11_robust.py`).

| Оценка | Несмещённость | Состоятельность | Дисперсия / эффективность | Условия |
|---|---|---|---|---|
| $\bar X$ для $\mu$ | да | да (Th. 11.4(c)) | $\sigma^2/n$; эффективна для нормали, Пуассона, Бернулли | $\mathbb E\lvert X\rvert<\infty$ (для состоятельности) |
| $s^2$ для $\sigma^2$ | да | да | $\frac{\mu_4}n-\frac{(n-3)\sigma^4}{n(n-1)}$; для нормали НОМД, но не эффективна | $\mu_4<\infty$ для формулы дисперсии |
| $\hat\sigma^2=\frac{n-1}ns^2$ | нет, смещение $-\sigma^2/n$ | да | MSE меньше, чем у $s^2$, для нормали | ОМП для нормали (гл. 12) |
| $s$ для $\sigma$ | нет, $\mathbb Es=c_4\sigma<\sigma$ | да | $s/c_4$ несмещённа для нормали | $c_4$ зависит от закона |
| медиана для медианы $m$ | да для симметричных законов | да | $\frac1{4f(m)^2n}$; ARE к $\bar X$: $2/\pi$ (нормаль), 2 (Лаплас) | $f(m)>0$ |
| 10%-усечённое среднее | да для симметричных | да | ARE {{robust:table.normal.are_trim_vs_mean|.2f}} (нормаль), {{robust:table.t3.are_trim_vs_mean|.2f}} ($t_3$) | симметрия для несмещённости |
| $\frac{n+1}n\max$ для $\theta$ в $U(0,\theta)$ | да (НОМД) | да | $\frac{\theta^2}{n(n+2)}$ — скорость $n^{-2}$ | нерегулярная модель |
| ОМП в регулярной модели (гл. 12) | асимптотически | да | асимптотически эффективна: $\sqrt n(\hat\theta-\theta)\to N(0,1/I)$ | R1–R4 и условия гл. 12 |

Последняя строка — результат гл. 12, здесь не доказывается.

| Задача | Формула |
|---|---|
| стандартная ошибка среднего | $\mathrm{SE}(\bar X)=s/\sqrt n$ (н.о.р.); для ряда — $\sqrt{\widehat{\operatorname{Var}}\bar X}$ по Утв. 11.14 |
| точность дисперсии | $\operatorname{Var}s^2=\frac{\mu_4}n-\frac{(n-3)\sigma^4}{n(n-1)}$; для нормали $\frac{2\sigma^4}{n-1}$ |
| граница Крамера–Рао | $\operatorname{Var}T\ge\frac{g'(\theta)^2}{nI(\theta)}$, $I=\mathbb E\ell'^2=-\mathbb E\ell''$ |
| улучшение оценки | $T^*=\mathbb E[T\mid S]$, $S$ — достаточная (факторизация) |
| объём для медианы | $n_{\text{med}}\approx\frac{\pi}2n_{\text{mean}}$ для нормальных данных |
| эффективный объём AR(1) | $n_{\text{eff}}\approx n\frac{1-\varphi}{1+\varphi}$ |
| поправка смещения | складной нож $n\hat\theta-(n-1)\bar\theta_{(\cdot)}$ |

> **Когда это применимо.**
>
> - **Н.о.р. наблюдения.** Все формулы дисперсий выше предполагают независимость. Для временных рядов — Утв. 11.14 и гл. 19–21; наивная SE может занижать ошибку в разы (пример 11.3).
> - **Конечные моменты.** $\bar X$ требует $\mathbb E\lvert X\rvert<\infty$ для состоятельности и $\sigma^2<\infty$ для скорости $1/\sqrt n$. При тяжёлых хвостах ($t_3$, Коши, финансовые доходности) медиана и усечённое среднее надёжнее.
> - **Регулярность для Крамера–Рао.** Носитель не зависит от параметра, можно дифференцировать под интегралом. Для равномерного, сдвинутого экспоненциального и других законов с подвижной границей граница неприменима.
> - **Несмещённость — свойство при фиксированном $n$** и не инвариантна к преобразованиям: из несмещённости $s^2$ не следует несмещённость $s$. Для сравнения оценок обычно важнее MSE.
> - **Асимптотика не гарантирует малого $n$.** ARE описывает предел; при $n=5$–$20$ сравнивайте точные дисперсии (табл. 11.5, 11.8).

# 11.6 Примеры

## Пример 11.1 (канонический): нормальная выборка

$X_i\sim N(10,2^2)$, $n\in\{5,10,20\}$, по $2\cdot10^5$ выборок для каждого $n$ (`check_11_sampling.py`). Для каждой оценки среднее по повторам сверено с точным $\mathbb E$, а выборочная дисперсия оценок — с точной дисперсией. Отклонения выражены $z$-статистиками.

**Табл. 11.8. Нормальная выборка: точные моменты оценок против Монте-Карло** (`check_11_sampling.py`, $\sigma^2=4$).

| $n$ | оценка | точное $\mathbb E$ | MC среднее | точная дисперсия | MC дисперсия |
|---|---|---|---|---|---|
| 5 | $s^2$ | {{sampling:families.normal.rows.0.s2.mean|.4f}} | {{sampling:families.normal.rows.0.s2.mc_mean|.4f}} | {{sampling:families.normal.rows.0.s2.var_formula|.4f}} | {{sampling:families.normal.rows.0.s2.var_mc|.4f}} |
| 5 | $\hat\sigma^2$ | {{sampling:families.normal.rows.0.sigma2_hat.mean|.4f}} | {{sampling:families.normal.rows.0.sigma2_hat.mc_mean|.4f}} | {{sampling:families.normal.rows.0.sigma2_hat.var_formula|.4f}} | {{sampling:families.normal.rows.0.sigma2_hat.var_mc|.4f}} |
| 5 | $s$ | {{sampling:families.normal.rows.0.s.mean|.4f}} | {{sampling:families.normal.rows.0.s.mc_mean|.4f}} | {{sampling:families.normal.rows.0.s.var_formula|.4f}} | {{sampling:families.normal.rows.0.s.var_mc|.4f}} |
| 20 | $\bar X$ | {{sampling:families.normal.rows.2.xbar.mean|.4f}} | {{sampling:families.normal.rows.2.xbar.mc_mean|.4f}} | {{sampling:families.normal.rows.2.xbar.var_formula|.4f}} | {{sampling:families.normal.rows.2.xbar.var_mc|.4f}} |
| 20 | $s^2$ | {{sampling:families.normal.rows.2.s2.mean|.4f}} | {{sampling:families.normal.rows.2.s2.mc_mean|.4f}} | {{sampling:families.normal.rows.2.s2.var_formula|.4f}} | {{sampling:families.normal.rows.2.s2.var_mc|.4f}} |
| 20 | $\hat\sigma^2$ | {{sampling:families.normal.rows.2.sigma2_hat.mean|.4f}} | {{sampling:families.normal.rows.2.sigma2_hat.mc_mean|.4f}} | {{sampling:families.normal.rows.2.sigma2_hat.var_formula|.4f}} | {{sampling:families.normal.rows.2.sigma2_hat.var_mc|.4f}} |

MSE при $n=5$: у $s^2$ {{sampling:families.normal.rows.0.s2.mse_mc|.3f}} (точно {{sampling:families.normal.rows.0.mse_s2_formula|.3f}}), у $\hat\sigma^2$ {{sampling:families.normal.rows.0.sigma2_hat.mse_mc|.3f}} (точно {{sampling:families.normal.rows.0.mse_sigma2_hat_formula|.3f}}). Смещённая оценка точнее, как и предсказывает табл. 11.2. Всего в `check_11_sampling.py` {{sampling:n_zcount}} $z$-сверок по пяти семействам и трём $n$; их сводка — в приложении.

Итог примера: для нормальных данных $\bar X$ — эффективная оценка $\mu$; $s^2$ — НОМД для $\sigma^2$, но не эффективна и не минимизирует MSE; $s$ смещена вниз на $(1-c_4)\sigma$ — на {{theory:c4.2.bias_rel|.3f}}$\sigma$ при $n=5$. В контрольных картах (статистический контроль качества) поэтому используют именно $s/c_4$.

## Пример 11.2 (реальная жизнь): задача о немецких танках

Во Второй мировой войне союзники оценивали выпуск немецких танков по серийным номерам захваченных машин. Модель: номера $1,\dots,N$, наблюдаем $k$ различных номеров, выбранных случайно без возвращения; нужно оценить $N$. Максимум $m$ достаточен; несмещённая оценка на его основе —
$$\hat N=m\Bigl(1+\frac1k\Bigr)-1,\qquad\operatorname{Var}\hat N=\frac{(N-k)(N+1)}{k(k+2)} .$$
Метод моментов даёт $2\bar X-1$ (среднее номера равно $\frac{N+1}2$) с дисперсией $\frac{(N+1)(N-k)}{3k}$.

*Разбор.* Захвачены танки с номерами {{examples:tanks.serials.0}}, {{examples:tanks.serials.1}}, {{examples:tanks.serials.2}}, {{examples:tanks.serials.3}}. Тогда $\hat N={{examples:tanks.T|.0f}}$, а $2\bar X-1={{examples:tanks.mom|.1f}}$. Подстановочная оценка стандартной ошибки $\hat N$ (с $m$ вместо $N$) около {{examples:tanks.sd_T_plugin|.0f}}.

*Проверка.* Полным перебором всех $\binom{30}4={{theory:tanks.0.n_subsets|grp}}$ подвыборок при $N=30$, $k=4$ (`check_11_theory.py`) обе оценки несмещённые точно, $\operatorname{Var}\hat N={{theory:tanks.0.Var_T|frac}}$ и $\operatorname{Var}(2\bar X-1)={{theory:tanks.0.Var_mom|frac}}$ — ровно по формулам. Монте-Карло при $N=300$, $k=15$ (табл. 11.9, рис. 11.6): $\hat N$ попадает в $\pm10\%$ от $N$ в {{examples:tanks.sim.P_T_within_10pct|pct}} случаев, оценка метода моментов — лишь в {{examples:tanks.sim.P_mom_within_10pct|pct}}.

**Табл. 11.9. Немецкие танки: $N=300$, $k=15$** (`check_11_examples.py`, {{examples:tanks.sim.M|grp}} повторов).

| Оценка | точное $\mathbb E$ | MC среднее | точная sd | MC sd |
|---|---|---|---|---|
| $m(1+1/k)-1$ | {{examples:tanks.sim.T.mean|.0f}} | {{examples:tanks.sim.T.mc_mean|.2f}} ± {{examples:tanks.sim.T.mc_mean_se|.2f}} | {{examples:tanks.sim.sd_T_exact|.2f}} | {{examples:tanks.sim.sd_T|.2f}} |
| $2\bar X-1$ | {{examples:tanks.sim.mom.mean|.0f}} | {{examples:tanks.sim.mom.mc_mean|.2f}} ± {{examples:tanks.sim.mom.mc_mean_se|.2f}} | {{examples:tanks.sim.sd_mom_exact|.2f}} | {{examples:tanks.sim.sd_mom|.2f}} |

*Исторические данные* (Ruggles, Brodie, 1947; приводятся как опубликованы, вычислительно не проверялись — см. отчёт). Ежемесячный выпуск: статистическая оценка / оценка разведки / данные немецких архивов после войны — {{examples:tanks.history.0.month}}: {{examples:tanks.history.0.statistical}} / {{examples:tanks.history.0.intelligence}} / {{examples:tanks.history.0.records}}; {{examples:tanks.history.1.month}}: {{examples:tanks.history.1.statistical}} / {{examples:tanks.history.1.intelligence}} / {{examples:tanks.history.1.records}}; {{examples:tanks.history.2.month}}: {{examples:tanks.history.2.statistical}} / {{examples:tanks.history.2.intelligence}} / {{examples:tanks.history.2.records}}. Оценка по номерам оказалась на порядок точнее разведывательной.

![](figures/fig06_tanks.png)

*Рис. 11.6.* Немецкие танки: выборочные распределения двух несмещённых оценок $N=300$ по $k=15$ номерам (`check_11_examples.py`, `data/tanks.npz`). Оценка по максимуму заметно точнее (sd в легенде) и обрезана справа: $\hat N\le N(1+1/k)-1$.

## Пример 11.3 (временные ряды): среднее автокоррелированного ряда

Стационарный AR(1) $X_t=\varphi X_{t-1}+\varepsilon_t$, $\varepsilon_t\sim N(0,1)$, старт из стационарного закона. Точные $\operatorname{Var}\bar X$ и $\mathbb Es^2$ — Утв. 11.14; Монте-Карло — 20 000 траекторий (`check_11_examples.py`).

**Табл. 11.10. AR(1): во сколько раз «iid-формула» занижает дисперсию среднего** (`check_11_examples.py`).

| $\varphi$ | $n$ | $\operatorname{Var}\bar X$ / $(\gamma_0/n)$ | $n_{\text{eff}}$ точно | $n\frac{1-\varphi}{1+\varphi}$ | $\mathbb Es^2/\gamma_0$ | покрытие $\bar X\pm1.96s/\sqrt n$ | покрытие с верной дисперсией |
|---|---|---|---|---|---|---|---|
| {{examples:ar1.0.phi}} | {{examples:ar1.0.n}} | {{examples:ar1.0.ratio|.2f}} | {{examples:ar1.0.n_eff|.1f}} | {{examples:ar1.0.n_eff_asym|.1f}} | {{examples:ar1.0.Es2_over_g0|.4f}} | {{examples:ar1.0.cover_naive|.3f}} | {{examples:ar1.0.cover_right.p_hat|.3f}} |
| {{examples:ar1.2.phi}} | {{examples:ar1.2.n}} | {{examples:ar1.2.ratio|.2f}} | {{examples:ar1.2.n_eff|.1f}} | {{examples:ar1.2.n_eff_asym|.1f}} | {{examples:ar1.2.Es2_over_g0|.4f}} | {{examples:ar1.2.cover_naive|.3f}} | {{examples:ar1.2.cover_right.p_hat|.3f}} |
| {{examples:ar1.4.phi}} | {{examples:ar1.4.n}} | {{examples:ar1.4.ratio|.2f}} | {{examples:ar1.4.n_eff|.1f}} | {{examples:ar1.4.n_eff_asym|.1f}} | {{examples:ar1.4.Es2_over_g0|.4f}} | {{examples:ar1.4.cover_naive|.3f}} | {{examples:ar1.4.cover_right.p_hat|.3f}} |
| {{examples:ar1.5.phi}} | {{examples:ar1.5.n}} | {{examples:ar1.5.ratio|.2f}} | {{examples:ar1.5.n_eff|.1f}} | {{examples:ar1.5.n_eff_asym|.1f}} | {{examples:ar1.5.Es2_over_g0|.4f}} | {{examples:ar1.5.cover_naive|.3f}} | {{examples:ar1.5.cover_right.p_hat|.3f}} |
| {{examples:ar1.6.phi}} | {{examples:ar1.6.n}} | {{examples:ar1.6.ratio|.2f}} | {{examples:ar1.6.n_eff|.1f}} | {{examples:ar1.6.n_eff_asym|.1f}} | {{examples:ar1.6.Es2_over_g0|.4f}} | {{examples:ar1.6.cover_naive|.3f}} | {{examples:ar1.6.cover_right.p_hat|.3f}} |
| {{examples:ar1.7.phi}} | {{examples:ar1.7.n}} | {{examples:ar1.7.ratio|.2f}} | {{examples:ar1.7.n_eff|.1f}} | {{examples:ar1.7.n_eff_asym|.1f}} | {{examples:ar1.7.Es2_over_g0|.4f}} | {{examples:ar1.7.cover_naive|.3f}} | {{examples:ar1.7.cover_right.p_hat|.3f}} |

При $\varphi=0.95$ и $n=1000$ ряд содержит информацию о среднем как {{examples:ar1.7.n_eff|.0f}} независимых наблюдений. Наивный интервал накрывает истинное среднее лишь в {{examples:ar1.7.cover_naive|pct}} случаев. Интервал с точной дисперсией $\operatorname{Var}\bar X$ даёт номинальные 95% (все частоты накрывают 0.95 своими доверительными интервалами); на практике $\gamma(h)$ неизвестны и оцениваются (долгосрочная дисперсия, гл. 8 и гл. 20). При $n=100$, $\varphi=0.95$ даже $s^2$ смещена: $\mathbb Es^2\approx{{examples:ar1.6.Es2_over_g0|.3f}}\,\gamma_0$. MC-среднее $s^2$ сверено с этой формулой ($z$-сверки в приложении).

Для хаотических сигналов (логистическое отображение, гл. 7, 9) та же проблема: оценки по одной траектории — средние Биркгофа — сходятся, но их точность определяется не длиной ряда, а скоростью затухания корреляций.

![](figures/fig07_ar1.png)

*Рис. 11.7.* AR(1). Слева — траектории с одинаковым средним 0 при $\varphi=0$ и $0.95$. В центре — отношение $\operatorname{Var}\bar X$ к «iid-дисперсии» $\gamma_0/n$ при $n=1000$ (точная формула Утв. 11.14, асимптотика $(1+\varphi)/(1-\varphi)$ и Монте-Карло). Справа — фактическое покрытие наивного 95%-го интервала (`check_11_examples.py`).

## Пример 11.4 (ML): сжатие оценок многих средних

В A/B-платформе, рекомендательной системе или при оценке качества модели по многим срезам данных приходится оценивать сразу много средних $\theta_1,\dots,\theta_d$ по шумным измерениям $X_i=\theta_i+\varepsilon_i$. Естественная оценка $\hat\theta_i=X_i$ несмещённая и покомпонентно оптимальная. Но по суммарной ошибке её обыгрывает сжатие (Th. 11.13).

**Табл. 11.11. Риск оценки Джеймса–Стейна, $d={{examples:james_stein.d}}$** (`check_11_examples.py`; точно — ряд Пуассона для нецентрального $\chi^2$, MC — $10^5$ повторов).

| $\lvert\boldsymbol\theta\rvert^2$ | риск $\mathbf X$ (MC) | риск JS: точно | риск JS: MC | положительная часть JS (MC) |
|---|---|---|---|---|
| {{examples:james_stein.mc.0.theta2}} | {{examples:james_stein.mc.0.mle.mc_mean|.3f}} | {{examples:james_stein.mc.0.js.mean|.3f}} | {{examples:james_stein.mc.0.js.mc_mean|.3f}} | {{examples:james_stein.mc.0.js_plus_mc|.3f}} |
| {{examples:james_stein.mc.1.theta2}} | {{examples:james_stein.mc.1.mle.mc_mean|.3f}} | {{examples:james_stein.mc.1.js.mean|.3f}} | {{examples:james_stein.mc.1.js.mc_mean|.3f}} | {{examples:james_stein.mc.1.js_plus_mc|.3f}} |
| {{examples:james_stein.mc.2.theta2}} | {{examples:james_stein.mc.2.mle.mc_mean|.3f}} | {{examples:james_stein.mc.2.js.mean|.3f}} | {{examples:james_stein.mc.2.js.mc_mean|.3f}} | {{examples:james_stein.mc.2.js_plus_mc|.3f}} |
| {{examples:james_stein.mc.3.theta2}} | {{examples:james_stein.mc.3.mle.mc_mean|.3f}} | {{examples:james_stein.mc.3.js.mean|.3f}} | {{examples:james_stein.mc.3.js.mc_mean|.3f}} | {{examples:james_stein.mc.3.js_plus_mc|.3f}} |

Выигрыш максимален при малых $\lvert\boldsymbol\theta\rvert$ и исчезает при больших, но риск JS никогда не превосходит $d$. Положительная часть $\bigl(1-\frac{d-2}{\lvert\mathbf X\rvert^2}\bigr)_+\mathbf X$ ещё лучше: при $\boldsymbol\theta=0$ её риск {{examples:james_stein.mc.0.js_plus_mc|.3f}}.

*Эмпирический Байес.* Пусть $d={{examples:james_stein.empirical_bayes.d}}$ групп, $\theta_i\sim N(0,\tau^2)$, $X_i=\theta_i+N(0,1)$. Сжатие к общему среднему $\bar X+\bigl(1-\frac{d-3}{\sum(X_i-\bar X)^2}\bigr)_+(X_i-\bar X)$ даёт средний риск на группу {{examples:james_stein.empirical_bayes.rows.0.risk_eb|.3f}}, {{examples:james_stein.empirical_bayes.rows.1.risk_eb|.3f}}, {{examples:james_stein.empirical_bayes.rows.2.risk_eb|.3f}} при $\tau=0.5,1,2$ против 1 у $\mathbf X$. Это близко к байесовскому пределу $\tau^2/(1+\tau^2)$ = {{examples:james_stein.empirical_bayes.rows.0.bayes_risk|.2f}}, {{examples:james_stein.empirical_bayes.rows.1.bayes_risk|.2f}}, {{examples:james_stein.empirical_bayes.rows.2.bayes_risk|.2f}}, который требует знания $\tau$. Сжатие выигрывает сильнее всего, когда группы похожи ($\tau$ мало).

![](figures/fig08_james_stein.png)

*Рис. 11.8.* Слева — точный риск оценки Джеймса–Стейна при $d=10$ как функция $\lvert\boldsymbol\theta\rvert^2$, Монте-Карло и положительная часть; горизонталь — риск $\mathbf X$. Справа — эмпирический Байес для 50 групп: риск на группу против байесовского предела (`check_11_examples.py`).

## Пример 11.5 (ML и бутстреп): поправка смещения складным ножом

Нелинейные функции средних смещены: $1/\bar X$, $\ln\bar X$, $\bar X^2$, отношения метрик. Складной нож убирает главный член смещения, не зная его формулы (Утв. 11.15). Для $\hat\lambda=1/\bar X$ экспоненциального закона, $\lambda=2$:

**Табл. 11.12. Складной нож для $1/\bar X$, $\lambda=2$** (`check_11_examples.py`, $10^5$ повторов).

| $n$ | смещение $1/\bar X$: точно / MC | смещение $\hat\lambda_J$: точно / MC | RMSE $1/\bar X$ | RMSE $\hat\lambda_J$ | RMSE НОМД $\frac{n-1}{\sum X_i}$ (точно) |
|---|---|---|---|---|---|
| {{examples:jackknife.rows.0.n}} | {{examples:jackknife.rows.0.bias_plugin|.4f}} / {{examples:jackknife.rows.0.bias_plugin_mc|.4f}} | {{examples:jackknife.rows.0.bias_jack|.4f}} / {{examples:jackknife.rows.0.bias_jack_mc|.4f}} | {{examples:jackknife.rows.0.rmse_plugin|.3f}} | {{examples:jackknife.rows.0.rmse_jack|.3f}} | {{examples:jackknife.rows.0.rmse_unbiased|.3f}} |
| {{examples:jackknife.rows.1.n}} | {{examples:jackknife.rows.1.bias_plugin|.4f}} / {{examples:jackknife.rows.1.bias_plugin_mc|.4f}} | {{examples:jackknife.rows.1.bias_jack|.4f}} / {{examples:jackknife.rows.1.bias_jack_mc|.4f}} | {{examples:jackknife.rows.1.rmse_plugin|.3f}} | {{examples:jackknife.rows.1.rmse_jack|.3f}} | {{examples:jackknife.rows.1.rmse_unbiased|.3f}} |
| {{examples:jackknife.rows.2.n}} | {{examples:jackknife.rows.2.bias_plugin|.4f}} / {{examples:jackknife.rows.2.bias_plugin_mc|.4f}} | {{examples:jackknife.rows.2.bias_jack|.4f}} / {{examples:jackknife.rows.2.bias_jack_mc|.4f}} | {{examples:jackknife.rows.2.rmse_plugin|.3f}} | {{examples:jackknife.rows.2.rmse_jack|.3f}} | {{examples:jackknife.rows.2.rmse_unbiased|.3f}} |

Средние по Монте-Карло сверены с точными $\mathbb E$ через $z$-статистики (приложение). Складной нож почти полностью убирает смещение и уменьшает RMSE, но при малых $n$ уступает НОМД, построенной по достаточной статистике; при $n=20$ они почти сравниваются. Тот же приём — основа бутстреп-оценки смещения (гл. 17).

# 11.7 Типичные ошибки

1. **«Несмещённая — значит, хорошая».** $X_1$ несмещённая, но несостоятельная; $s^2$ несмещённая, но $\hat\sigma^2$ и $\sum(X_i-\bar X)^2/(n+1)$ имеют меньший MSE (табл. 11.2); Джеймс–Стейн смещён и лучше при всех $\boldsymbol\theta$ (Th. 11.13).
2. **«$s$ несмещённо оценивает $\sigma$».** Нет: $\mathbb Es=c_4\sigma<\sigma$ (Th. 11.3(d)). Несмещённость не сохраняется при нелинейных преобразованиях; состоятельность — сохраняется (Th. 11.4(b)).
3. **«Делить на $n-1$ нужно всегда».** Делитель $n-1$ даёт несмещённость, но не минимум MSE. Для ОМП (гл. 12) делитель $n$.
4. **«Граница Крамера–Рао — абсолютный предел точности».** Только для несмещённых оценок в регулярных моделях. В $U(0,\theta)$ дисперсия $\frac{n+1}n\max$ в $n+2$ раз меньше формальной «границы»; смещённые оценки тоже могут быть точнее.
5. **«НОМД всегда достигает границы».** $s^2$ для нормали — НОМД, но $\operatorname{Var}s^2=\frac{2\sigma^4}{n-1}>\frac{2\sigma^4}n$.
6. **«Медиана всегда надёжнее среднего».** На нормальных данных её ARE равна $2/\pi\approx{{robust:are_normal_median_exact|.3f}}$; выбор зависит от хвостов (табл. 11.6).
7. **«Среднее всегда сходится, нужно лишь больше данных».** Для закона Коши $\bar X_n$ распределено как одно наблюдение при любом $n$.
8. **$s/\sqrt n$ для автокоррелированных данных.** Занижает ошибку в $\sqrt{(1+\varphi)/(1-\varphi)}$ раз; при $\varphi=0.95$ покрытие 95%-го интервала — около {{examples:ar1.7.cover_naive|pct}} (табл. 11.10).
9. **Путать оценку (случайную величину) и её значение (число).** «Несмещённость значения оценки» не имеет смысла: смещение — свойство *правила* по всем возможным выборкам.

# 11.8 Задачи

**Вычислительные (с ответами; проверка — `check_11_problems.py`).**

**З1.** Сколько наблюдений нужно выборочной медиане нормальной выборки, чтобы её дисперсия (асимптотически) сравнялась с дисперсией $\bar X$ при $n=100$?
*Ответ.* $100\cdot\pi/2\approx{{problems:Z1.n_median|.1f}}$, то есть {{problems:Z1.n_median_int}} наблюдений.

**З2.** Выборка из $U(0,\theta)$: {{problems:Z2.data.0}}, {{problems:Z2.data.1}}, {{problems:Z2.data.2}}, {{problems:Z2.data.3}}, {{problems:Z2.data.4}}. Найдите $2\bar X$ и $\frac{n+1}n\max$ и их стандартные ошибки (подставив оценку вместо $\theta$).
*Ответ.* $2\bar X={{problems:Z2.mom|.2f}}$, SE $\approx{{problems:Z2.se_mom|.2f}}$; $\frac{n+1}n\max={{problems:Z2.adj|.2f}}$, SE $\approx{{problems:Z2.se_adj|.2f}}$.

**З3.** За $n={{problems:Z3.n}}$ дней зафиксировано $S={{problems:Z3.S}}$ отказов (пуассоновская модель). Оцените вероятность дня без отказов: подстановкой и несмещённо.
*Ответ.* $e^{-\bar X}={{problems:Z3.plugin|.4f}}$; НОМД $(19/20)^{30}={{problems:Z3.umvue|.4f}}$. MC-проверка несмещённости при $\lambda=1.5$: {{problems:Z3.mc.mc_mean|.5f}} ± {{problems:Z3.mc.mc_mean_se|.5f}} против $e^{-1.5}={{problems:Z3.mc.mean|.5f}}$.

**З4.** Бернулли, $n=100$, $p=0.2$. Найдите границу Крамера–Рао для несмещённых оценок $p$ и $p^2$.
*Ответ.* $p(1-p)/n={{problems:Z4.crlb_p|frac}}$ (SE {{problems:Z4.se_p|.2f}}); для $p^2$: $(2p)^2p(1-p)/n={{problems:Z4.crlb_p2|frac}}$.

**З5.** AR(1), $\varphi=0.8$, $n=1000$. Каков эффективный объём выборки для оценки среднего?
*Ответ.* Точно {{problems:Z5.n_eff|.1f}}; асимптотически $n\frac{1-\varphi}{1+\varphi}={{problems:Z5.n_eff_asym|.1f}}$; дисперсия $\bar X$ в {{problems:Z5.ratio|.2f}} раза больше «iid».

**З6.** $X_i\sim N(\mu,\sigma^2)$, $n=10$. Найдите MSE$/\sigma^4$ оценок $\sum(X_i-\bar X)^2/c$ при $c=9,10,11$.
*Ответ.* ${{problems:Z6.9|frac}}$, ${{problems:Z6.10|frac}}$, ${{problems:Z6.11|frac}}$.

**Концептуальные (с указаниями).**

**К1.** Покажите, что для $U(0,\theta)$ несмещённой оценки $\theta^{-1}$, основанной только на $M$, не существует при $n=1$. *Указание:* $\mathbb E\varphi(M)=\theta^{-1}\int_0^\theta\varphi(m)\,dm=\theta^{-1}$ требует $\int_0^\theta\varphi=1$ при всех $\theta$.

**К2.** Приведите пример параметра, для которого несмещённой оценки не существует вовсе. *Указание:* Бернулли, $g(p)=1/p$: $\mathbb E\varphi(S)$ — многочлен от $p$ степени не выше $n$.

**К3.** Почему в Th. 11.8 важна достаточность $S$? Что пойдёт не так, если взять $\mathbb E[T\mid R]$ для недостаточной $R$? *Указание:* условное среднее будет зависеть от неизвестного $\theta$.

**К4.** Почему для закона Коши медиана состоятельна, а среднее — нет, хотя оба — «центр» распределения? *Указание:* Th. 11.11 требует только $f(m)>0$; Th. 9.3 требует $\mathbb E\lvert X\rvert<\infty$.

**К5.** Объясните, почему оценка Джеймса–Стейна не противоречит тому, что $X_i$ — наилучшая несмещённая оценка каждого $\theta_i$ по отдельности. *Указание:* JS смещена; выигрыш — в *суммарном* риске; каждая компонента в отдельности может ухудшиться.

**Продвинутые (без ответов).**

**П1.** Выведите точную дисперсию выборочного коэффициента асимметрии или эксцесса для нормальной выборки (через U-статистики или моменты) и проверьте её Монте-Карло.

**П2.** Докажите, что для гамма-распределения с известной формой оценка метода моментов масштаба совпадает с ОМП и эффективна; для неизвестной формы найдите ARE метода моментов по отношению к ОМП (численно).

**П3 (мини-проект).** Оценка долгосрочной дисперсии. Для AR(1) и для логистического отображения сравните оценки $\operatorname{Var}\bar X$: наивную $s^2/n$, по батчам (batch means) и Ньюи–Уэста с разными окнами. Постройте покрытие соответствующих интервалов как функцию $n$.

# 11.9 Вопросы для самопроверки

1. Чем оценка отличается от значения оценки? Почему смещение — свойство оценки, а не числа?
2. Выведите разложение MSE и приведите пример, где смещённая оценка лучше несмещённой.
3. Докажите, что $s^2$ несмещённа. Зачем в доказательстве удобно представить её как U-статистику?
4. Приведите несмещённую несостоятельную оценку и смещённую состоятельную.
5. Сформулируйте условия регулярности и неравенство Крамера–Рао. Почему для $U(0,\theta)$ его «нарушение» не противоречие?
6. Как Рао–Блэкуэлл следует из формулы полной дисперсии? Зачем нужна полнота в теореме Лемана–Шеффе?
7. Что такое ARE? Чему она равна для медианы и среднего при нормальном законе и при законе Лапласа?
8. Почему $s/\sqrt n$ не годится для автокоррелированных данных? Что такое эффективный объём выборки?
9. Почему оценка Джеймса–Стейна лучше $\mathbf X$ при $d\ge3$? Какую роль играет лемма Стейна?

# 11.10 Что дальше

- **Гл. 12** — метод максимального правдоподобия: состоятельность и асимптотическая эффективность ОМП, $\sqrt n(\hat\theta-\theta)\to N(0,1/I(\theta))$; информация Фишера из Лем. 11.5 в роли асимптотической дисперсии.
- **Гл. 13** — доверительные интервалы: от точечной оценки и её стандартной ошибки к интервалу; поправка на зависимость из примера 11.3.
- **Гл. 15** — распределения $\chi^2$ и $t$: закон $(n-1)s^2/\sigma^2$ и независимость $\bar X$ и $s^2$ (использованы в Th. 11.3(d) без доказательства).
- **Гл. 17** — бутстреп: оценка смещения и дисперсии любой статистики; связь со складным ножом.
- **Гл. 19–21** — стационарность и оценка автоковариаций: $\hat\gamma(h)$ как точечные оценки, их смещение.
- **Гл. 31** — компромисс «смещение — дисперсия», L2-регуляризация как сжатие (Th. 11.13).
- **Гл. 33** — байесовские оценки (апостериорное среднее, MAP) и эмпирический Байес из примера 11.4.

# Приложение: воспроизводимость

**Табл. 11.13. Сводка проверок главы** (собирается `render_chapter.py` из `results/*.json`).

| Показатель | Значение |
|---|---|
| теория: перебор выборок, информация Фишера, Крамер–Рао, Рао–Блэкуэлл, делители, $c_4$, танки (`check_11_theory.py`) | {{theory:total_checked}}, нарушений {{theory:total_violations}} |
| асимптотика медианы и усечённого среднего (`check_11_robust.py`) | {{robust:total_checked}}, нарушений {{robust:total_violations}} |
| состоятельность (`check_11_consistency.py`) | {{consistency:total_checked}}, нарушений {{consistency:total_violations}} |
| примеры 11.2–11.5 (`check_11_examples.py`) | {{examples:total_checked}}, нарушений {{examples:total_violations}} |
| ответы к задачам (`check_11_problems.py`) | {{problems:total_checked}}, нарушений {{problems:total_violations}} |
| сверки «частота против точной вероятности» (MC) | {{summary:n_mc_checks}} |
| из них точное значение вне 95% CI | {{summary:n_not_covered}} (ожидаемо ≈ {{summary:expected_not_covered|.1f}}) |
| $z$-сверки средних и дисперсий оценок | {{summary:n_z_checks}}, из них $\lvert z\rvert>1.96$: {{summary:n_z_outside}} (ожидаемо ≈ {{summary:expected_z_outside|.1f}}; $p={{summary:pvalue_excess_z|.2f}}$) |
| максимальный $\lvert z\rvert$ | {{summary:max_abs_z_moments|.2f}} |

Все сверки перечислены в `results/summary.json`. $z$-сверки не независимы: для каждой выборки сверяются и среднее, и дисперсия, а несколько оценок (например, $((n-1)/n)^S$ и $e^{-\bar X}$, $S(S-1)/(n(n-1))$ и $\bar X^2$) считаются по одним и тем же $S$. Поэтому промахи идут парами, и биномиальное $p$-значение в таблице — лишь ориентир. Сиды не подбирались.
