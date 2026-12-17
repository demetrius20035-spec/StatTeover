---
title: "Глава 8. Центральная предельная теорема"
subtitle: "Почему усреднения ведут себя прилично, даже когда исходные данные — нет"
lang: ru
---

> **Как читать эту главу.** Как и в гл. 1–7, каждое число в тексте, таблицах и подписях получено скриптом из `scripts/` и подставлено автоматически: `scripts/render_chapter.py` берёт значения из `results/*.json`. Где возможно, расстояния до нормального закона вычислены *точно*: биномиальная CDF, гамма-CDF, формула Ирвина–Холла в `fractions.Fraction`, формула обращения Гиль-Пелаэса. Монте-Карло ($10^4$–$10^5$ повторов) используется там, где точной формулы нет, и всегда со стандартной ошибкой. Утверждения, приведённые без доказательства, помечены явно.

# 8.1 Цели обучения и пререквизиты

После этой главы вы сможете:

- формулировать и доказывать центральную предельную теорему (ЦПТ) в форме Линдеберга методом замены (без характеристических функций), выводить из неё ЦПТ для одинаково распределённых слагаемых, условие Ляпунова и ЦПТ для взвешенных сумм;
- оценивать, *насколько быстро* наступает нормальность: граница для гладких функций, неравенство Берри–Эссеена и его константы, поправка Эджворта; объяснять, почему асимметрия убывает как $1/\sqrt n$, а эксцесс — как $1/n$;
- проверять ЦПТ на данных: гистограммы, QQ-графики и критерий Шапиро–Уилка для средних при разных $n$, расстояние Колмогорова;
- переносить нормальность со средних на функции от них: лемма Слуцкого, стьюдентизация, дельта-метод, стабилизация дисперсии;
- распознавать, когда ЦПТ не работает или работает не так: бесконечная дисперсия (Коши, Парето), доминирующее слагаемое, зависимые наблюдения (долгосрочная дисперсия), решётчатые величины, хвосты, вырожденные суммы в хаотических системах.

**Пререквизиты:** гл. 4 — CDF, плотность, сопряжение логистического отображения с удвоением (Утв. 4.12); гл. 5 — свойства ожидания и дисперсии (Th. 5.2, 5.4), неравенство Чебышёва (Th. 5.5), аддитивность кумулянтов (Th. 5.9), выборочная дисперсия (Th. 5.10), AR(1) (Утв. 5.12); гл. 6 — квантили и межквартильный размах; гл. 7 — нормальное распределение, сумма независимых нормальных, формулировка ЦПТ (Th. 7.11), теорема Муавра–Лапласа (Th. 7.10), QQ-график и критерий Шапиро–Уилка.

# 8.2 Мотивация

Время ответа сервера, доход клиента, размер страхового убытка, выигрыш в рулетку — распределения этих величин далеки от нормального. Они скошены, с тяжёлыми хвостами, дискретны. Однако почти вся прикладная статистика построена на нормальном законе: доверительный интервал «$\bar x\pm1.96\,s/\sqrt n$», $z$- и $t$-критерии, A/B-тесты, интервал для accuracy модели, контрольные карты. Это работает потому, что мы почти никогда не делаем выводы по одному наблюдению — мы делаем их по **средним** и **суммам**. А суммы многих независимых вкладов становятся нормальными *независимо от формы вкладов*. Это и есть центральная предельная теорема.

Практику интересуют три вопроса, и им посвящена глава.

1. **Почему?** В доказательстве (раздел 8.4) видно, что от распределения слагаемых в пределе остаются только два числа — среднее и дисперсия. Всё остальное «вымывается» усреднением.
2. **Насколько быстро?** «$n\ge30$» — фольклор, а не теорема. Средние 30 экспонент ещё заметно скошены, а для логнормальных данных при $n=1000$ критерий Шапиро–Уилка по-прежнему видит ненормальность (табл. 8.3). Скорость определяется асимметрией: ошибка нормального приближения порядка $\gamma_1/\sqrt n$.
3. **Когда не работает?** Бесконечная дисперсия (среднее выборки из распределения Коши вообще не концентрируется), сильная зависимость (среднее AR(1) с $\varphi=0.9$ в 19 раз «шумнее», чем кажется), одно доминирующее слагаемое, хвосты распределения (ЦПТ гарантирует малую *абсолютную*, а не относительную ошибку).

Есть и неожиданное применение — хаотические системы. Показатель Ляпунова на конечном времени — это среднее по орбите, и для него тоже действует своя ЦПТ. Но у логистического отображения она *вырождена*: разброс убывает как $1/n$, а не $1/\sqrt n$ (пример 8.4).

# 8.3 Определения

Везде ниже $Z\sim N(0,1)$, $\Phi$ — её CDF, $\varphi$ — плотность.

> **Определение 8.1 (сходимость по распределению).** Последовательность случайных величин $Y_n$ с CDF $F_n$ *сходится по распределению* к величине $Y$ с CDF $F$ (пишем $Y_n\Rightarrow Y$), если $F_n(x)\to F(x)$ в каждой точке $x$, где $F$ непрерывна. Если $Y\sim N(0,1)$, пишем $Y_n\Rightarrow N(0,1)$.

> **Определение 8.2 (сходимость по вероятности).** $A_n\xrightarrow{P}a$ (число $a$), если $P(\lvert A_n-a\rvert>\delta)\to0$ для каждого $\delta>0$.

> **Определение 8.3 (стандартизованная сумма, расстояние Колмогорова).** Для независимых одинаково распределённых (н.о.р.) $X_1,X_2,\dots$ с $\mathbb EX=\mu$, $\operatorname{Var}X=\sigma^2\in(0,\infty)$
> $$S_n^*=\frac{X_1+\dots+X_n-n\mu}{\sigma\sqrt n}=\frac{\sqrt n(\bar X_n-\mu)}{\sigma},\qquad D_n=\sup_x\bigl\lvert P(S_n^*\le x)-\Phi(x)\bigr\rvert .$$
> Если $\mathbb E\lvert X\rvert^3<\infty$, *отношение Ляпунова* $\rho=\mathbb E\lvert X-\mu\rvert^3/\sigma^3$. По неравенству Ляпунова (Th. 5.5) $\rho\ge1$.

> **Определение 8.4 (схема серий и условие Линдеберга).** Для каждого $n$ даны независимые $X_{n,1},\dots,X_{n,k_n}$ с $\mathbb EX_{n,k}=0$, $\sum_k\operatorname{Var}X_{n,k}=1$. *Условие Линдеберга:* для каждого $\varepsilon>0$
> $$L_n(\varepsilon)=\sum_{k=1}^{k_n}\mathbb E\bigl[X_{n,k}^2\,\mathbf 1\{\lvert X_{n,k}\rvert>\varepsilon\}\bigr]\xrightarrow[n\to\infty]{}0 .$$
> Смысл: вклад в дисперсию от «крупных» слагаемых исчезает, ни одно слагаемое не доминирует.

> **Определение 8.5 (класс $C^3_b$).** $f:\mathbb R\to\mathbb R$ трижды непрерывно дифференцируема, а $f,f',f'',f'''$ ограничены; $\lVert g\rVert=\sup_x\lvert g(x)\rvert$.

> **Определение 8.6 (долгосрочная дисперсия).** Для стационарного ряда $X_t$ с автоковариацией $\gamma(h)=\operatorname{Cov}(X_t,X_{t+h})$ и $\sum_h\lvert\gamma(h)\rvert<\infty$
> $$\sigma^2_{LR}=\sum_{h=-\infty}^{\infty}\gamma(h)=\gamma(0)+2\sum_{h\ge1}\gamma(h).$$
> *Эффективный объём выборки* $n_{\text{eff}}=n\,\gamma(0)/\sigma^2_{LR}$.

> **Определение 8.7 (показатель Ляпунова на конечном времени).** Для отображения $f$ и орбиты $x_{t+1}=f(x_t)$
> $$\lambda_n(x_0)=\frac1n\sum_{t=0}^{n-1}\ln\lvert f'(x_t)\rvert .$$
> Это выборочное среднее величин $\ln\lvert f'(x_t)\rvert$, но не независимых: $x_t$ — детерминированная функция $x_0$.

**Почему именно сходимость CDF «в точках непрерывности».** Пусть $Y_n=1/n$ — неслучайные числа. Естественно считать, что $Y_n\Rightarrow0$. Однако $F_n(0)=0$, а у предела $F(0)=1$. Точка $0$ — разрыв $F$, и в ней сходимости нет. Для нормального предела оговорка не нужна: $\Phi$ непрерывна всюду.

# 8.4 Теоремы и утверждения

## Инструменты

> **Лемма 8.1 (остаток Тейлора).** Для $f\in C^3_b$ и $r(u,x)=f(u+x)-f(u)-f'(u)x-\tfrac12f''(u)x^2$
> $$\lvert r(u,x)\rvert\le\min\Bigl(\lVert f''\rVert x^2,\ \tfrac16\lVert f'''\rVert\,\lvert x\rvert^3\Bigr).$$

*Доказательство.* По формуле Тейлора с остатком в форме Лагранжа $r=\frac16f'''(\xi)x^3$ при некотором $\xi$ между $u$ и $u+x$, откуда вторая оценка. Та же формула, оборванная на втором члене, даёт $f(u+x)=f(u)+f'(u)x+\frac12f''(\eta)x^2$, то есть $r=\frac12\bigl(f''(\eta)-f''(u)\bigr)x^2$ и $\lvert r\rvert\le\frac12\cdot2\lVert f''\rVert x^2$. $\blacksquare$

Проверка (`check_08_theory.py`): неравенство выполнено на сетке из {{theory:checked.taylor_remainder|grp}} пар $(u,x)$ для $f=\cos$ и $f=\operatorname{arctg}$. Максимальное отношение $\lvert r\rvert$ к правой части равно {{theory:taylor_max_ratio.cos|.4f}} и {{theory:taylor_max_ratio.arctan|.4f}} — оценка точна.

> **Лемма 8.2 (от гладких функций к CDF).** Пусть $\mathbb Ef(Y_n)\to\mathbb Ef(Z)$ для каждой $f\in C^3_b$. Тогда $P(Y_n\le x)\to\Phi(x)$ для каждого $x$.

*Доказательство.* Возьмём «гладкую ступеньку» $s(u)=35u^4-84u^5+70u^6-20u^7$ на $[0,1]$, $s=0$ при $u<0$, $s=1$ при $u>1$. Имеем $s(0)=0$, $s(1)=1$ и $s'(u)=140u^3(1-u)^3\ge0$. Множители $u^3$ и $(1-u)^3$ означают, что $s'$, $s''$, $s'''$ обращаются в нуль в точках $0$ и $1$. Поэтому склеенная функция принадлежит $C^3_b$ и не убывает. Для $x\in\mathbb R$ и $\varepsilon>0$ положим $h_{x,\varepsilon}(y)=1-s\bigl((y-x)/\varepsilon\bigr)$. Тогда $h_{x,\varepsilon}\in C^3_b$ и
$$\mathbf 1\{y\le x\}\le h_{x,\varepsilon}(y)\le\mathbf 1\{y\le x+\varepsilon\}.$$
Отсюда $P(Y_n\le x)\le\mathbb Eh_{x,\varepsilon}(Y_n)\to\mathbb Eh_{x,\varepsilon}(Z)\le\Phi(x+\varepsilon)$, то есть $\limsup_nP(Y_n\le x)\le\Phi(x+\varepsilon)$. Аналогично $P(Y_n\le x)\ge\mathbb Eh_{x-\varepsilon,\varepsilon}(Y_n)\to\mathbb Eh_{x-\varepsilon,\varepsilon}(Z)\ge\Phi(x-\varepsilon)$. Так как $\varepsilon$ произвольно, а $\Phi$ непрерывна, $P(Y_n\le x)\to\Phi(x)$. $\blacksquare$

Проверка (`check_08_theory.py`, точная арифметика): $s(0)=0$, $s(1)=1$, производные до третьей обращаются в нуль на концах ({{theory:checked.smoothstep}} проверок). Нормы: $\lVert s'\rVert={{theory:smoothstep.s1_max_exact|frac}}$, $\lVert s''\rVert\approx{{theory:smoothstep.s2_max|.3f}}$, $\lVert s'''\rVert={{theory:smoothstep.s3_max|.1f}}$. Поэтому $\lVert h'''_{x,\varepsilon}\rVert={{theory:smoothstep.s3_max|.1f}}/\varepsilon^3$ — эта величина войдёт в оценки скорости.

> **Лемма 8.3 (Пойа).** Если $F_n(x)\to F(x)$ для всех $x$ и $F$ — непрерывная CDF, то $\sup_x\lvert F_n(x)-F(x)\rvert\to0$.

*Доказательство.* Пусть $\delta>0$ и $m\ge1/\delta$. Так как $F$ непрерывна, найдутся $-\infty=x_0<x_1<\dots<x_m=+\infty$ с $F(x_j)=j/m$ при $0<j<m$; положим $F_n(\pm\infty)=F(\pm\infty)$. Для $x\in[x_{j-1},x_j]$ по монотонности
$$F_n(x)-F(x)\le F_n(x_j)-F(x_{j-1})\le F_n(x_j)-F(x_j)+\delta,$$
$$F_n(x)-F(x)\ge F_n(x_{j-1})-F(x_j)\ge F_n(x_{j-1})-F(x_{j-1})-\delta .$$
Значит, $\sup_x\lvert F_n-F\rvert\le\max_j\lvert F_n(x_j)-F(x_j)\rvert+\delta\to\delta$. $\blacksquare$

## ЦПТ Линдеберга

> **Теорема 8.1 (ЦПТ Линдеберга).** В схеме серий (Опр. 8.4) при условии Линдеберга $S_n=\sum_kX_{n,k}\Rightarrow N(0,1)$, причём $\sup_x\lvert P(S_n\le x)-\Phi(x)\rvert\to0$.

*Доказательство (метод замены Линдеберга).* Зафиксируем $n$ и опустим его в индексах: $X_1,\dots,X_m$, $\sigma_k^2=\operatorname{Var}X_k$, $\sum\sigma_k^2=1$. Возьмём независимые от $X$-ов независимые $Z_k\sim N(0,\sigma_k^2)$. Тогда $T=\sum_kZ_k\sim N(0,1)$ (сумма независимых нормальных, гл. 7). Идея — заменять $X_k$ на $Z_k$ по одному и следить за изменением $\mathbb Ef$.

Положим $U_k=X_1+\dots+X_{k-1}+Z_{k+1}+\dots+Z_m$. Тогда $U_k+X_k$ и $U_k+Z_k$ — соседние «гибриды», и сумма разностей телескопируется: $U_m+X_m=S_n$, $U_1+Z_1=T$. Для $f\in C^3_b$
$$\mathbb Ef(S_n)-\mathbb Ef(T)=\sum_{k=1}^m\Bigl(\mathbb Ef(U_k+X_k)-\mathbb Ef(U_k+Z_k)\Bigr).$$
Раскладываем по Лемме 8.1: $f(U_k+X_k)=f(U_k)+f'(U_k)X_k+\frac12f''(U_k)X_k^2+r(U_k,X_k)$. Величина $U_k$ не зависит от $X_k$ и $Z_k$. Поэтому (Th. 5.6) $\mathbb E\,f'(U_k)X_k=\mathbb Ef'(U_k)\cdot0$ и $\mathbb E\,f''(U_k)X_k^2=\mathbb Ef''(U_k)\,\sigma_k^2$ — те же значения, что и для $Z_k$. Члены нулевого, первого и второго порядков сокращаются: *у $X_k$ и $Z_k$ одинаковы первые два момента*. Остаётся
$$\bigl\lvert\mathbb Ef(S_n)-\mathbb Ef(T)\bigr\rvert\le\sum_k\mathbb E\lvert r(U_k,X_k)\rvert+\sum_k\mathbb E\lvert r(U_k,Z_k)\rvert .$$

*Слагаемые с $X_k$.* Для $\varepsilon>0$ разобьём по событию $\{\lvert X_k\rvert\le\varepsilon\}$. На нём применяем кубическую оценку Леммы 8.1, вне его — квадратичную:
$$\mathbb E\lvert r(U_k,X_k)\rvert\le\tfrac16\lVert f'''\rVert\,\mathbb E\bigl[\lvert X_k\rvert^3\mathbf 1\{\lvert X_k\rvert\le\varepsilon\}\bigr]+\lVert f''\rVert\,\mathbb E\bigl[X_k^2\mathbf 1\{\lvert X_k\rvert>\varepsilon\}\bigr]\le\tfrac16\lVert f'''\rVert\varepsilon\sigma_k^2+\lVert f''\rVert\,\mathbb E\bigl[X_k^2\mathbf 1\{\lvert X_k\rvert>\varepsilon\}\bigr].$$
Суммируя по $k$: не больше $\frac16\lVert f'''\rVert\varepsilon+\lVert f''\rVert L_n(\varepsilon)$.

*Слагаемые с $Z_k$.* $\mathbb E\lvert r(U_k,Z_k)\rvert\le\frac16\lVert f'''\rVert\,\sigma_k^3\,\mathbb E\lvert Z\rvert^3\le\frac16\lVert f'''\rVert\,\mathbb E\lvert Z\rvert^3\,\sigma_k^2\max_j\sigma_j$. Кроме того, $\sigma_j^2=\mathbb E[X_j^2\mathbf 1\{\lvert X_j\rvert\le\varepsilon\}]+\mathbb E[X_j^2\mathbf 1\{\lvert X_j\rvert>\varepsilon\}]\le\varepsilon^2+L_n(\varepsilon)$. Суммируя:
$$\bigl\lvert\mathbb Ef(S_n)-\mathbb Ef(Z)\bigr\rvert\le\tfrac16\lVert f'''\rVert\varepsilon+\lVert f''\rVert L_n(\varepsilon)+\tfrac16\lVert f'''\rVert\,\mathbb E\lvert Z\rvert^3\sqrt{\varepsilon^2+L_n(\varepsilon)} .$$
При $n\to\infty$ $L_n(\varepsilon)\to0$, поэтому $\limsup_n\lvert\mathbb Ef(S_n)-\mathbb Ef(Z)\rvert\le\frac16\lVert f'''\rVert\varepsilon\,(1+\mathbb E\lvert Z\rvert^3)$ для каждого $\varepsilon>0$, то есть предел равен нулю. По Лемме 8.2 $P(S_n\le x)\to\Phi(x)$, по Лемме 8.3 — равномерно по $x$. $\blacksquare$

Здесь $\mathbb E\lvert Z\rvert^3=2\int_0^\infty z^3\varphi(z)\,dz=2\sqrt{2/\pi}\approx{{theory:EZ3|.4f}}$ (квадратура совпадает с формулой).

**Что видно из доказательства.** От распределения слагаемых в оценке остались только (а) дисперсии — они совпали у $X_k$ и $Z_k$ и (б) «крупные» хвосты $L_n(\varepsilon)$. Форма распределения — асимметрия, дискретность, мультимодальность — входит лишь через члены третьего порядка, а их суммарный вклад исчезает. Это и есть ответ на вопрос «почему усреднения ведут себя прилично».

> **Следствие 8.1 (ЦПТ Линдеберга–Леви; доказательство Th. 7.11).** Если $X_1,X_2,\dots$ н.о.р., $\mathbb EX=\mu$, $0<\sigma^2<\infty$, то $S_n^*\Rightarrow N(0,1)$ и $D_n\to0$.

*Доказательство.* Положим $X_{n,k}=(X_k-\mu)/(\sigma\sqrt n)$ и $Y=(X-\mu)/\sigma$. Тогда
$$L_n(\varepsilon)=\sum_{k=1}^n\frac1n\,\mathbb E\bigl[Y_k^2\mathbf 1\{\lvert Y_k\rvert>\varepsilon\sqrt n\}\bigr]=\mathbb E\bigl[Y^2\mathbf 1\{\lvert Y\rvert>\varepsilon\sqrt n\}\bigr].$$
Подынтегральная величина не больше интегрируемой $Y^2$ и поточечно стремится к нулю. По теореме о мажорируемой сходимости $L_n(\varepsilon)\to0$. $\blacksquare$

**Табл. 8.1. Условие Линдеберга для $X\sim\mathrm{Exp}(1)$:** $L_n(\varepsilon)=\mathbb E[Y^2\mathbf 1\{\lvert Y\rvert>\varepsilon\sqrt n\}]$, $Y=X-1$ (`check_08_theory.py`, квадратура, сверка с замкнутой формулой).

| $\varepsilon$ | $n=10$ | $n=100$ | $n=1000$ | $n=10^4$ |
|---|---|---|---|---|
| 0.1 | {{theory:lindeberg_exp.0.L|.3f}} | {{theory:lindeberg_exp.1.L|.3f}} | {{theory:lindeberg_exp.2.L|.3f}} | {{theory:lindeberg_exp.3.L|sci}} |
| 0.3 | {{theory:lindeberg_exp.4.L|.3f}} | {{theory:lindeberg_exp.5.L|.3f}} | {{theory:lindeberg_exp.6.L|sci}} | {{theory:lindeberg_exp.7.L|sci}} |

Условие выполняется, но медленно: при $\varepsilon=0.1$ и $n=1000$ «крупные» слагаемые ещё дают {{theory:lindeberg_exp.2.L|.0%}} дисперсии.

> **Следствие 8.2 (условие Ляпунова).** Пусть $X_k$ независимы, $\mathbb EX_k=\mu_k$, $\operatorname{Var}X_k=\sigma_k^2$, $B_n^2=\sum_{k\le n}\sigma_k^2$, и для некоторого $\delta>0$
> $$\frac1{B_n^{2+\delta}}\sum_{k=1}^n\mathbb E\lvert X_k-\mu_k\rvert^{2+\delta}\to0 .$$
> Тогда $\sum_k(X_k-\mu_k)/B_n\Rightarrow N(0,1)$.

*Доказательство.* На событии $\{\lvert x\rvert>\varepsilon\}$ имеем $x^2\le\lvert x\rvert^{2+\delta}/\varepsilon^\delta$, поэтому $L_n(\varepsilon)\le\varepsilon^{-\delta}B_n^{-2-\delta}\sum_k\mathbb E\lvert X_k-\mu_k\rvert^{2+\delta}\to0$. Применяем Th. 8.1. $\blacksquare$

> **Следствие 8.3 (взвешенные суммы, Гаек–Шидак).** Пусть $\varepsilon_1,\varepsilon_2,\dots$ н.о.р., $\mathbb E\varepsilon=0$, $\operatorname{Var}\varepsilon=1$, и для каждого $n$ заданы числа $c_{n,1},\dots,c_{n,k_n}$, $\lVert c_n\rVert^2=\sum_kc_{n,k}^2>0$. Если
> $$m_n=\max_k\lvert c_{n,k}\rvert/\lVert c_n\rVert\to0,$$
> то $\sum_kc_{n,k}\varepsilon_k/\lVert c_n\rVert\Rightarrow N(0,1)$.

*Доказательство.* Для $X_{n,k}=c_{n,k}\varepsilon_k/\lVert c_n\rVert$ событие $\{\lvert X_{n,k}\rvert>\varepsilon\}$ влечёт $\{\lvert\varepsilon_k\rvert>\varepsilon/m_n\}$, поэтому
$$L_n(\varepsilon)\le\sum_k\frac{c_{n,k}^2}{\lVert c_n\rVert^2}\,\mathbb E\bigl[\varepsilon_1^2\mathbf 1\{\lvert\varepsilon_1\rvert>\varepsilon/m_n\}\bigr]=\mathbb E\bigl[\varepsilon_1^2\mathbf 1\{\lvert\varepsilon_1\rvert>\varepsilon/m_n\}\bigr]\to0$$
по мажорируемой сходимости, так как $\varepsilon/m_n\to\infty$. $\blacksquare$

Следствие 8.3 — рабочая лошадка для регрессии (МНК-оценка — взвешенная сумма шумов, гл. 30) и для временных рядов (Th. 8.10).

**Когда условие нарушено.** Два контрпримера с *рандемахеровскими* слагаемыми $R_k=\pm1$ (у них $\kappa_4=-2$, эксцесс $-2$) показывают, что «малость» слагаемых нельзя отбросить (`check_08_theory.py`, рис. 8.1).

- *Одно слагаемое доминирует.* $S_n=\sqrt{w}\,R_1+\sqrt{(1-w)/(n-1)}\sum_{k=2}^nR_k$, $w={{theory:dominant.w1}}$. Дисперсия равна 1, но $L_n(1/2)={{theory:dominant.rows.4.L_eps_half|.1f}}$ при всех $n$. Эксцесс равен $-2\bigl(w^2+(1-w)^2/(n-1)\bigr)\to{{theory:dominant.limit_exkurt|.2f}}$ (точно). Предел — смесь $\frac12N(\pm\sqrt w,1-w)$: она *двугорбая*, расстояние Колмогорова до $\Phi$ равно {{theory:dominant.limit_kolm|.4f}}, а $P(\lvert S\rvert<0.3)={{theory:dominant.P_abs_lt_03_mix|.4f}}$ против {{theory:dominant.P_abs_lt_03_norm|.4f}} у нормального.
- *Медленно убывающие веса.* $c_k=1/k$: $m_N\to{{theory:weighted.6.m_N|.2f}}$, не к нулю. Предел $\sum_kR_k/k$ существует, но его эксцесс $-2\sum k^{-4}/(\sum k^{-2})^2=-2\cdot\frac{\pi^4/90}{\pi^4/36}={{theory:weighted_limit_1k|.1f}}$ — не нормальный. При $c_k=1/\sqrt k$ имеем $m_N\to0$, и эксцесс стремится к нулю: {{theory:weighted.1.exkurt|.3f}}, {{theory:weighted.3.exkurt|.3f}}, {{theory:weighted.5.exkurt|.3f}}, {{theory:weighted.7.exkurt|.4f}} при $N=10,10^2,10^4,10^6$ — медленно, как $1/\ln N$.

**Замечание (Феллер, без доказательства).** Если $\max_k\operatorname{Var}X_{n,k}\to0$, то условие Линдеберга не только достаточно, но и *необходимо* для $S_n\Rightarrow N(0,1)$. В этом смысле Th. 8.1 — окончательный ответ для независимых слагаемых с конечными дисперсиями.

![](figures/fig01_theory.png)

*Рис. 8.1.* Слева: сглаженные индикаторы Леммы 8.2 «зажимают» ступеньку $\mathbf 1\{y\le x\}$. В центре: без условия Линдеберга (одно слагаемое несёт 80% дисперсии) предел — двугорбая смесь, а не $N(0,1)$. Справа: эксцесс взвешенной рандемахеровской суммы; при $c_k=1/k$ он стремится к $-0.8$, при $c_k=1/\sqrt k$ — к нулю. Данные: `check_08_theory.py`.

## ЦПТ вживую: гистограммы, QQ-графики и Шапиро–Уилк

Теорема говорит о пределе. Посмотрим, что происходит при конечных $n$. Скрипт `check_08_clt_mc.py` для пяти ненормальных распределений — Exp(1) (скошенное), U(0,1) (симметричное, без хвостов), Bern(0.1) (дискретное, скошенное), LogN(0,1) (сильно скошенное, все моменты конечны), Pareto($\alpha=3$) (конечная дисперсия, бесконечный третий момент) — строит по $R=10^5$ стандартизованных средних $S_n^*$ для $n\in\{1,2,5,10,30,100,300,1000\}$. Для Exp и Bern средние получены через Gamma($n$) и биномиальное распределение, для остальных — честным суммированием $n$ чисел.

**Табл. 8.2. Асимметрия и эксцесс стандартизованного среднего: Монте-Карло против Утв. 8.4** (`check_08_clt_mc.py`, $10^5$ средних; в скобках — стандартная ошибка по 100 блокам).

| Распределение | $n$ | асимметрия | $\gamma_1/\sqrt n$ | эксцесс | $\gamma_2/n$ |
|---|---|---|---|---|---|
| Exp(1) | 1 | {{clt_mc:by.Exp(1)@1.skew|.3f}} ({{clt_mc:by.Exp(1)@1.skew_se|.3f}}) | {{clt_mc:by.Exp(1)@1.skew_theory|.3f}} | {{clt_mc:by.Exp(1)@1.exkurt|.2f}} ({{clt_mc:by.Exp(1)@1.exkurt_se|.2f}}) | {{clt_mc:by.Exp(1)@1.exkurt_theory|.3f}} |
| Exp(1) | 10 | {{clt_mc:by.Exp(1)@10.skew|.3f}} ({{clt_mc:by.Exp(1)@10.skew_se|.3f}}) | {{clt_mc:by.Exp(1)@10.skew_theory|.3f}} | {{clt_mc:by.Exp(1)@10.exkurt|.3f}} ({{clt_mc:by.Exp(1)@10.exkurt_se|.3f}}) | {{clt_mc:by.Exp(1)@10.exkurt_theory|.3f}} |
| Exp(1) | 100 | {{clt_mc:by.Exp(1)@100.skew|.3f}} ({{clt_mc:by.Exp(1)@100.skew_se|.3f}}) | {{clt_mc:by.Exp(1)@100.skew_theory|.3f}} | {{clt_mc:by.Exp(1)@100.exkurt|.3f}} ({{clt_mc:by.Exp(1)@100.exkurt_se|.3f}}) | {{clt_mc:by.Exp(1)@100.exkurt_theory|.3f}} |
| Exp(1) | 1000 | {{clt_mc:by.Exp(1)@1000.skew|.3f}} ({{clt_mc:by.Exp(1)@1000.skew_se|.3f}}) | {{clt_mc:by.Exp(1)@1000.skew_theory|.3f}} | {{clt_mc:by.Exp(1)@1000.exkurt|.3f}} ({{clt_mc:by.Exp(1)@1000.exkurt_se|.3f}}) | {{clt_mc:by.Exp(1)@1000.exkurt_theory|.3f}} |
| Bern(0.1) | 10 | {{clt_mc:by.Bern(0.1)@10.skew|.3f}} ({{clt_mc:by.Bern(0.1)@10.skew_se|.3f}}) | {{clt_mc:by.Bern(0.1)@10.skew_theory|.3f}} | {{clt_mc:by.Bern(0.1)@10.exkurt|.3f}} ({{clt_mc:by.Bern(0.1)@10.exkurt_se|.3f}}) | {{clt_mc:by.Bern(0.1)@10.exkurt_theory|.3f}} |
| Bern(0.1) | 1000 | {{clt_mc:by.Bern(0.1)@1000.skew|.3f}} ({{clt_mc:by.Bern(0.1)@1000.skew_se|.3f}}) | {{clt_mc:by.Bern(0.1)@1000.skew_theory|.3f}} | {{clt_mc:by.Bern(0.1)@1000.exkurt|.3f}} ({{clt_mc:by.Bern(0.1)@1000.exkurt_se|.3f}}) | {{clt_mc:by.Bern(0.1)@1000.exkurt_theory|.4f}} |
| LogN(0,1) | 1 | {{clt_mc:by.LogN(0,1)@1.skew|.2f}} ({{clt_mc:by.LogN(0,1)@1.skew_se|.2f}}) | {{clt_mc:by.LogN(0,1)@1.skew_theory|.2f}} | {{clt_mc:by.LogN(0,1)@1.exkurt|.1f}} ({{clt_mc:by.LogN(0,1)@1.exkurt_se|.1f}}) | {{clt_mc:by.LogN(0,1)@1.exkurt_theory|.1f}} |
| LogN(0,1) | 30 | {{clt_mc:by.LogN(0,1)@30.skew|.3f}} ({{clt_mc:by.LogN(0,1)@30.skew_se|.3f}}) | {{clt_mc:by.LogN(0,1)@30.skew_theory|.3f}} | {{clt_mc:by.LogN(0,1)@30.exkurt|.2f}} ({{clt_mc:by.LogN(0,1)@30.exkurt_se|.2f}}) | {{clt_mc:by.LogN(0,1)@30.exkurt_theory|.2f}} |
| LogN(0,1) | 1000 | {{clt_mc:by.LogN(0,1)@1000.skew|.3f}} ({{clt_mc:by.LogN(0,1)@1000.skew_se|.3f}}) | {{clt_mc:by.LogN(0,1)@1000.skew_theory|.3f}} | {{clt_mc:by.LogN(0,1)@1000.exkurt|.3f}} ({{clt_mc:by.LogN(0,1)@1000.exkurt_se|.3f}}) | {{clt_mc:by.LogN(0,1)@1000.exkurt_theory|.3f}} |
| Pareto(3) | 100 | {{clt_mc:by.Pareto(3)@100.skew|.2f}} ({{clt_mc:by.Pareto(3)@100.skew_se|.2f}}) | $\infty$ | {{clt_mc:by.Pareto(3)@100.exkurt|.1f}} | $\infty$ |
| Pareto(3) | 300 | {{clt_mc:by.Pareto(3)@300.skew|.2f}} ({{clt_mc:by.Pareto(3)@300.skew_se|.2f}}) | $\infty$ | {{clt_mc:by.Pareto(3)@300.exkurt|.0f}} | $\infty$ |
| Pareto(3) | 1000 | {{clt_mc:by.Pareto(3)@1000.skew|.2f}} ({{clt_mc:by.Pareto(3)@1000.skew_se|.2f}}) | $\infty$ | {{clt_mc:by.Pareto(3)@1000.exkurt|.1f}} | $\infty$ |

Для Exp, U и Bern расхождение с теорией проверено $z$-статистиками; сводка — в приложении. У LogN(0,1) при $n=1$ выборочный эксцесс ({{clt_mc:by.LogN(0,1)@1.exkurt|.0f}}) далёк от истинного ({{clt_mc:by.LogN(0,1)@1.exkurt_theory|.0f}}) даже по $10^5$ значениям: он определяется редкими огромными наблюдениями. У Pareto(3) третий момент бесконечен, и выборочная асимметрия скачет ({{clt_mc:by.Pareto(3)@300.skew|.1f}} при $n=300$ и {{clt_mc:by.Pareto(3)@1000.skew|.2f}} при $n=1000$). Утв. 8.4 к нему неприменимо, хотя сама ЦПТ работает: дисперсия конечна.

**Табл. 8.3. Насколько нормальны средние** (`check_08_clt_mc.py`). $\hat D$ — расстояние Колмогорова по $10^5$ средним (для Exp и Bern совпадает с точным значением в пределах шума Монте-Карло $\approx{{clt_mc:kolm_noise_floor|.4f}}$, {{clt_mc:checked.kolm_mc_vs_exact}} сверок). SW — доля отвержений нормальности критерием Шапиро–Уилка на уровне 5% в 500 группах по 200 средних; при точной нормальности она около 5%.

| Распределение | | $n=1$ | $n=5$ | $n=30$ | $n=100$ | $n=300$ | $n=1000$ |
|---|---|---|---|---|---|---|---|
| Exp(1) | $\hat D$ | {{clt_mc:by.Exp(1)@1.kolm_mc|.3f}} | {{clt_mc:by.Exp(1)@5.kolm_mc|.3f}} | {{clt_mc:by.Exp(1)@30.kolm_mc|.3f}} | {{clt_mc:by.Exp(1)@100.kolm_mc|.4f}} | {{clt_mc:by.Exp(1)@300.kolm_mc|.4f}} | {{clt_mc:by.Exp(1)@1000.kolm_mc|.4f}} |
| | SW | {{clt_mc:by.Exp(1)@1.sw_reject|pct}} | {{clt_mc:by.Exp(1)@5.sw_reject|pct}} | {{clt_mc:by.Exp(1)@30.sw_reject|pct}} | {{clt_mc:by.Exp(1)@100.sw_reject|pct}} | {{clt_mc:by.Exp(1)@300.sw_reject|pct}} | {{clt_mc:by.Exp(1)@1000.sw_reject|pct}} |
| U(0,1) | $\hat D$ | {{clt_mc:by.U(0,1)@1.kolm_mc|.3f}} | {{clt_mc:by.U(0,1)@5.kolm_mc|.4f}} | {{clt_mc:by.U(0,1)@30.kolm_mc|.4f}} | {{clt_mc:by.U(0,1)@100.kolm_mc|.4f}} | {{clt_mc:by.U(0,1)@300.kolm_mc|.4f}} | {{clt_mc:by.U(0,1)@1000.kolm_mc|.4f}} |
| | SW | {{clt_mc:by.U(0,1)@1.sw_reject|pct}} | {{clt_mc:by.U(0,1)@5.sw_reject|pct}} | {{clt_mc:by.U(0,1)@30.sw_reject|pct}} | {{clt_mc:by.U(0,1)@100.sw_reject|pct}} | {{clt_mc:by.U(0,1)@300.sw_reject|pct}} | {{clt_mc:by.U(0,1)@1000.sw_reject|pct}} |
| Bern(0.1) | $\hat D$ | {{clt_mc:by.Bern(0.1)@1.kolm_mc|.3f}} | {{clt_mc:by.Bern(0.1)@5.kolm_mc|.3f}} | {{clt_mc:by.Bern(0.1)@30.kolm_mc|.3f}} | {{clt_mc:by.Bern(0.1)@100.kolm_mc|.3f}} | {{clt_mc:by.Bern(0.1)@300.kolm_mc|.3f}} | {{clt_mc:by.Bern(0.1)@1000.kolm_mc|.3f}} |
| | SW | {{clt_mc:by.Bern(0.1)@1.sw_reject|pct}} | {{clt_mc:by.Bern(0.1)@5.sw_reject|pct}} | {{clt_mc:by.Bern(0.1)@30.sw_reject|pct}} | {{clt_mc:by.Bern(0.1)@100.sw_reject|pct}} | {{clt_mc:by.Bern(0.1)@300.sw_reject|pct}} | {{clt_mc:by.Bern(0.1)@1000.sw_reject|pct}} |
| LogN(0,1) | $\hat D$ | {{clt_mc:by.LogN(0,1)@1.kolm_mc|.3f}} | {{clt_mc:by.LogN(0,1)@5.kolm_mc|.3f}} | {{clt_mc:by.LogN(0,1)@30.kolm_mc|.3f}} | {{clt_mc:by.LogN(0,1)@100.kolm_mc|.3f}} | {{clt_mc:by.LogN(0,1)@300.kolm_mc|.4f}} | {{clt_mc:by.LogN(0,1)@1000.kolm_mc|.4f}} |
| | SW | {{clt_mc:by.LogN(0,1)@1.sw_reject|pct}} | {{clt_mc:by.LogN(0,1)@5.sw_reject|pct}} | {{clt_mc:by.LogN(0,1)@30.sw_reject|pct}} | {{clt_mc:by.LogN(0,1)@100.sw_reject|pct}} | {{clt_mc:by.LogN(0,1)@300.sw_reject|pct}} | {{clt_mc:by.LogN(0,1)@1000.sw_reject|pct}} |
| Pareto(3) | $\hat D$ | {{clt_mc:by.Pareto(3)@1.kolm_mc|.3f}} | {{clt_mc:by.Pareto(3)@5.kolm_mc|.3f}} | {{clt_mc:by.Pareto(3)@30.kolm_mc|.3f}} | {{clt_mc:by.Pareto(3)@100.kolm_mc|.3f}} | {{clt_mc:by.Pareto(3)@300.kolm_mc|.3f}} | {{clt_mc:by.Pareto(3)@1000.kolm_mc|.4f}} |
| | SW | {{clt_mc:by.Pareto(3)@1.sw_reject|pct}} | {{clt_mc:by.Pareto(3)@5.sw_reject|pct}} | {{clt_mc:by.Pareto(3)@30.sw_reject|pct}} | {{clt_mc:by.Pareto(3)@100.sw_reject|pct}} | {{clt_mc:by.Pareto(3)@300.sw_reject|pct}} | {{clt_mc:by.Pareto(3)@1000.sw_reject|pct}} |

**Как это читать.**

- **«$n\ge30$» — не закон.** Для U(0,1) уже при $n=5$ критерий Шапиро–Уилка по 200 средним почти не отличает их от нормальных ({{clt_mc:by.U(0,1)@5.sw_reject|pct}} отвержений). Для Exp(1) при $n=30$ он отвергает нормальность в {{clt_mc:by.Exp(1)@30.sw_reject|pct}} групп, для LogN(0,1) — в {{clt_mc:by.LogN(0,1)@30.sw_reject|pct}}. Порог зависит от асимметрии, как и предсказывает Утв. 8.4.
- **«Нормально» зависит от того, сколько у вас средних.** Для Exp(1) при $n=1000$ SW по 200 средним отвергает в {{clt_mc:by.Exp(1)@1000.sw_reject|pct}} случаев — на уровне ложных тревог. По 5000 средних он даёт $p={{clt_mc:by.Exp(1)@1000.sw_p_5000|.2f}}$, а для LogN(0,1) при том же $n$ — $p=$ {{clt_mc:by.LogN(0,1)@1000.sw_p_5000|sci}}. Остаточная асимметрия {{clt_mc:by.LogN(0,1)@1000.skew_theory|.2f}} видна, если смотреть на достаточно много средних. Критерий нормальности отвечает на вопрос «различимо ли отклонение по этим данным», а не «достаточно ли близко для моей задачи» (гл. 7).
- **Хвосты важнее центра.** Для средних 30 экспонент $P(S_n^*>1.645)={{clt_mc:by.Exp(1)@30.P_right_1645|.4f}}$ и $P(S_n^*<-1.645)={{clt_mc:by.Exp(1)@30.P_left_1645|.4f}}$ вместо 0.05 и 0.05. Односторонний критерий с номинальным уровнем 5% имеет реальный уровень {{clt_mc:by.Exp(1)@30.P_left_1645|pct}} или {{clt_mc:by.Exp(1)@30.P_right_1645|pct}} в зависимости от направления. Двусторонние ошибки частично компенсируются, односторонние — нет.
- **Дискретность не исчезает.** Для Bern(0.1) $\hat D$ убывает медленно ({{clt_mc:by.Bern(0.1)@1000.kolm_mc|.3f}} при $n=1000$, табл. 8.5): у суммы всего $n+1$ значение.

![](figures/fig02_clt_hist.png)

*Рис. 8.2.* Гистограммы $10^5$ стандартизованных средних при $n=1,5,30$ против плотности $N(0,1)$; в заголовках — расстояние Колмогорова. Сверху вниз: Exp(1), U(0,1), Bern(0.1), LogN(0,1), Pareto(3). Данные: `check_08_clt_mc.py`.

![](figures/fig03_qq.png)

*Рис. 8.3.* QQ-графики стандартизованных средних логнормальных величин при $n=1,5,30,300$ (3000 средних на график; позиции Блома, Опр. 7.9). Выпуклая вниз кривая — правая асимметрия: правый хвост длиннее нормального, левый короче. С ростом $n$ точки выпрямляются вдоль диагонали, но при $n=300$ изгиб в правом хвосте ещё заметен. В заголовках — доля групп, в которых SW отвергает нормальность. Данные: `check_08_clt_mc.py`.

## Насколько быстро

> **Теорема 8.2 (скорость для гладких функций).** Пусть $X_i$ н.о.р., $\rho<\infty$ (Опр. 8.3). Для $f\in C^3_b$
> $$\bigl\lvert\mathbb Ef(S_n^*)-\mathbb Ef(Z)\bigr\rvert\le\frac{\lVert f'''\rVert\,(\rho+\mathbb E\lvert Z\rvert^3)}{6\sqrt n},\qquad\mathbb E\lvert Z\rvert^3=2\sqrt{2/\pi}.$$

*Доказательство.* В доказательстве Th. 8.1 с $X_k=(X_k-\mu)/(\sigma\sqrt n)$ используем только кубическую оценку Леммы 8.1: $\mathbb E\lvert r(U_k,X_k)\rvert\le\frac{\lVert f'''\rVert\rho}{6n^{3/2}}$ и $\mathbb E\lvert r(U_k,Z_k)\rvert\le\frac{\lVert f'''\rVert\,\mathbb E\lvert Z\rvert^3}{6n^{3/2}}$. Суммируем $n$ слагаемых. $\blacksquare$

**Табл. 8.4. Th. 8.2 на точных распределениях** (`check_08_theory.py`: для $f=\cos$ $\mathbb E\cos(S_n^*)$ — через точное распределение суммы или характеристическую функцию; $h$ — сглаженный индикатор Леммы 8.2 с $x=0$, $\varepsilon=1$, $\lVert h'''\rVert={{theory:smoothstep.s3_max|.1f}}$). Отношение — фактическая ошибка, делённая на границу.

| Распределение | $\rho$ | $n$ | ошибка, $f=\cos$ | граница | отношение | ошибка, $f=h$ | граница для $h$ |
|---|---|---|---|---|---|---|---|
| Bern(0.5) | {{theory:smooth_bound.0.rho|.3f}} | 1 | {{theory:smooth_bound.0.err_cos|.4f}} | {{theory:smooth_bound.0.bound_cos|.4f}} | {{theory:smooth_bound.0.ratio_cos|.3f}} | {{theory:smooth_bound.0.err_h|.4f}} | {{theory:smooth_bound.0.bound_h|.1f}} |
| Bern(0.5) | | 1024 | {{theory:smooth_bound.5.err_cos|sci}} | {{theory:smooth_bound.5.bound_cos|.4f}} | {{theory:smooth_bound.5.ratio_cos|.4f}} | {{theory:smooth_bound.5.err_h|sci}} | {{theory:smooth_bound.5.bound_h|.2f}} |
| Bern(0.1) | {{theory:smooth_bound.6.rho|.3f}} | 1 | {{theory:smooth_bound.6.err_cos|.4f}} | {{theory:smooth_bound.6.bound_cos|.4f}} | {{theory:smooth_bound.6.ratio_cos|.3f}} | {{theory:smooth_bound.6.err_h|.4f}} | {{theory:smooth_bound.6.bound_h|.1f}} |
| Bern(0.1) | | 1024 | {{theory:smooth_bound.11.err_cos|sci}} | {{theory:smooth_bound.11.bound_cos|.4f}} | {{theory:smooth_bound.11.ratio_cos|.4f}} | {{theory:smooth_bound.11.err_h|.4f}} | {{theory:smooth_bound.11.bound_h|.2f}} |
| Exp(1) | {{theory:smooth_bound.12.rho|.3f}} | 1 | {{theory:smooth_bound.12.err_cos|.4f}} | {{theory:smooth_bound.12.bound_cos|.4f}} | {{theory:smooth_bound.12.ratio_cos|.3f}} | {{theory:smooth_bound.12.err_h|.4f}} | {{theory:smooth_bound.12.bound_h|.1f}} |
| Exp(1) | | 1024 | {{theory:smooth_bound.17.err_cos|sci}} | {{theory:smooth_bound.17.bound_cos|.4f}} | {{theory:smooth_bound.17.ratio_cos|.4f}} | {{theory:smooth_bound.17.err_h|.4f}} | {{theory:smooth_bound.17.bound_h|.2f}} |
| U(0,1) | {{theory:smooth_bound.18.rho|.3f}} | 1 | {{theory:smooth_bound.18.err_cos|.4f}} | {{theory:smooth_bound.18.bound_cos|.4f}} | {{theory:smooth_bound.18.ratio_cos|.3f}} | — | — |
| U(0,1) | | 1024 | {{theory:smooth_bound.23.err_cos|sci}} | {{theory:smooth_bound.23.bound_cos|.4f}} | {{theory:smooth_bound.23.ratio_cos|.4f}} | — | — |

Граница выполнена во всех {{theory:checked.smooth_bound}} случаях; наибольшее отношение {{theory:smooth_bound_max_ratio|.3f}}. Для $f=\cos$ ошибка у симметричных распределений убывает как $1/n$, а не $1/\sqrt n$: при $n$ в 1024 раза больше она меньше примерно в 1000 раз. Это объясняет Утв. 8.4 ниже. Для сглаженного индикатора граница бесполезна при разумных $n$: множитель ${{theory:smoothstep.s3_max|.1f}}$ огромен. Подставляя $\varepsilon\sim n^{-1/8}$ в Лемму 8.2, из Th. 8.2 получаем лишь $D_n=O(n^{-1/8})$. Истинный порядок $n^{-1/2}$ даёт следующая теорема.

> **Утверждение 8.3 (неравенство Берри–Эссеена; без доказательства).** Если $X_i$ н.о.р. и $\rho<\infty$, то
> $$D_n\le C\,\frac{\rho}{\sqrt n},\qquad C\le0.4748\ \text{(Шевцова, 2011)} .$$
> Константу нельзя взять меньше $C_E=\frac{\sqrt{10}+3}{6\sqrt{2\pi}}\approx{{rates:C_esseen|.4f}}$ (Эссеен, 1956): к ней асимптотически подходит Бернулли с $p^*=\frac{4-\sqrt{10}}2\approx{{rates:esseen_point.p|.4f}}$.

Доказательство Утв. 8.3 требует характеристических функций и сглаживающего неравенства Эссеена. Вместо него проверим обе константы **точно** (`check_08_rates.py`). Для Бернулли $D_n$ вычисляется по биномиальной CDF: супремум достигается в атомах, слева или справа. На сетке из {{rates:bern_grid.n_p}} значений $p\in[0.005,0.5]$ и {{rates:bern_grid.n_n}} значений $n\le5000$ ({{rates:bern_grid.n_pairs|grp}} пар) максимум отношения $D_n\sqrt n/\rho$ равен **{{rates:bern_grid.max_ratio|.6f}}** (при $p={{rates:bern_grid.argmax_p}}$, $n={{rates:bern_grid.argmax_n}}$). Это ниже $0.4748$ и практически совпадает с $C_E={{rates:C_esseen|.6f}}$. В точке $p^*$ отношение растёт к $C_E$: {{rates:esseen_point.rows.0.ratio|.4f}}, {{rates:esseen_point.rows.1.ratio|.4f}}, {{rates:esseen_point.rows.2.ratio|.4f}}, {{rates:esseen_point.rows.3.ratio|.5f}}, {{rates:esseen_point.rows.4.ratio|.5f}} при $n=10,\dots,10^5$. Нижняя граница Эссеена видна «вживую».

**Табл. 8.5. Берри–Эссеен: $\sqrt n\,D_n$ против границы $0.4748\,\rho$** (`check_08_rates.py`; Бернулли и Exp — точно, U(0,1) — Ирвин–Холл и Гиль-Пелаэс).

| Распределение | $\gamma_1$ | $\rho$ | $\sqrt n D_n$, $n=10$ | $n=100$ | $n=1000$ | граница $0.4748\rho$ |
|---|---|---|---|---|---|---|
| Bern(0.5) | {{rates:be_summary.0.gamma1|.2f}} | {{rates:be_summary.0.rho|.3f}} | {{rates:be_summary.0.sqrtnD_10|.4f}} | {{rates:be_summary.0.sqrtnD_100|.4f}} | {{rates:be_summary.0.sqrtnD_1000|.4f}} | {{rates:be_summary.0.bound|.4f}} |
| Bern(0.1) | {{rates:be_summary.1.gamma1|.2f}} | {{rates:be_summary.1.rho|.3f}} | {{rates:be_summary.1.sqrtnD_10|.4f}} | {{rates:be_summary.1.sqrtnD_100|.4f}} | {{rates:be_summary.1.sqrtnD_1000|.4f}} | {{rates:be_summary.1.bound|.4f}} |
| Bern(0.01) | {{rates:be_summary.2.gamma1|.2f}} | {{rates:be_summary.2.rho|.3f}} | {{rates:be_summary.2.sqrtnD_10|.4f}} | {{rates:be_summary.2.sqrtnD_100|.4f}} | {{rates:be_summary.2.sqrtnD_1000|.4f}} | {{rates:be_summary.2.bound|.4f}} |
| Exp(1) | {{rates:be_summary.3.gamma1|.2f}} | {{rates:be_summary.3.rho|.3f}} | {{rates:be_summary.3.sqrtnD_10|.4f}} | {{rates:be_summary.3.sqrtnD_100|.4f}} | {{rates:be_summary.3.sqrtnD_1000|.4f}} | {{rates:be_summary.3.bound|.4f}} |
| U(0,1) | {{rates:be_summary.4.gamma1|.2f}} | {{rates:be_summary.4.rho|.3f}} | {{rates:be_summary.4.sqrtnD_10|.4f}} | {{rates:be_summary.4.sqrtnD_100|.4f}} | {{rates:be_summary.4.sqrtnD_1000|.4f}} | {{rates:be_summary.4.bound|.4f}} |

Три наблюдения.

- **Решётка хуже асимметрии.** Симметричная Bern(0.5) сходится медленнее скошенной Exp(1): $\sqrt nD_n\to1/\sqrt{2\pi}={{rates:bern_half_limit|.4f}}$ против {{rates:exp_limit_sqrtnD|.4f}}. Причина — скачки CDF: центральный атом $P(S_n=n/2)\approx2\varphi(0)/\sqrt n$, и непрерывная $\Phi$ проходит посередине скачка. Поправка на непрерывность (пример 8.1) лечит именно это.
- **Редкие события — медленно.** Для Bern(0.01) при $n=1000$ $D_n={{rates:be_summary.2.sqrtnD_1000|.3f}}/\sqrt{1000}$ — нормальное приближение плохое, пока $np$ мало (тогда лучше Пуассон, гл. 7).
- **Без асимметрии и решётки — быстро.** Для U(0,1) $\sqrt nD_n\to0$: ошибка порядка $1/n$ (табл. 8.7).

> **Утверждение 8.4 (асимметрия и эксцесс среднего).** Если $\mathbb EX^4<\infty$, то асимметрия и эксцесс $S_n^*$ равны
> $$\gamma_1(S_n^*)=\frac{\gamma_1}{\sqrt n},\qquad\gamma_2(S_n^*)=\frac{\gamma_2}{n} .$$

*Доказательство.* Кумулянты независимых слагаемых складываются (Th. 5.9): $\kappa_j(X_1+\dots+X_n)=n\kappa_j(X)$. Асимметрия и эксцесс не меняются при сдвиге и положительном масштабировании, поэтому $\gamma_1(S_n^*)=\frac{n\kappa_3}{(n\kappa_2)^{3/2}}=\frac{\gamma_1}{\sqrt n}$ и $\gamma_2(S_n^*)=\frac{n\kappa_4}{(n\kappa_2)^2}=\frac{\gamma_2}n$. $\blacksquare$

Проверка точной арифметикой (`check_08_theory.py`) на сумме $n$ игральных костей: эксцесс одной кости ${{theory:dice_cumulants.g2_die|frac}}$, а эксцесс суммы, вычисленный по точному распределению, равен ${{theory:dice_cumulants.rows.2.exkurt|frac}}$ при $n=5$ и ${{theory:dice_cumulants.rows.4.exkurt|frac}}$ при $n=20$ — ровно $\gamma_2/n$ ({{theory:checked.dice_cumulants}} проверок для $n\le20$).

**Следствие для практики.** Асимметрия — главный «тормоз» ЦПТ, и она убывает медленно. Чтобы асимметрия среднего стала меньше 0.2, нужно $n\ge25\gamma_1^2$. Для Exp(1) ($\gamma_1=2$) это 100. Для логнормального LogN(0,1) ($\gamma_1\approx{{clt_mc:moments.LogN(0,1).g1|.2f}}$) — около тысячи.

> **Утверждение 8.5 (разложение Эджворта; без доказательства).** Пусть $X$ не решётчатая (условие Крамера $\limsup_{\lvert t\rvert\to\infty}\lvert\mathbb Ee^{itX}\rvert<1$) и $\mathbb EX^4<\infty$. Тогда равномерно по $x$
> $$P(S_n^*\le x)=\Phi(x)-\frac{\gamma_1}{6\sqrt n}\,He_2(x)\varphi(x)-\Bigl[\frac{\gamma_2}{24n}He_3(x)+\frac{\gamma_1^2}{72n}He_5(x)\Bigr]\varphi(x)+o(n^{-1}),$$
> где $He_2=x^2-1$, $He_3=x^3-3x$, $He_5=x^5-10x^3+15x$ — многочлены Эрмита.

Из Утв. 8.5 следуют точные асимптотики $D_n$. При $\gamma_1\ne0$: $\sqrt nD_n\to\frac{\lvert\gamma_1\rvert}6\sup_x\lvert He_2\varphi\rvert=\frac{\lvert\gamma_1\rvert}{6\sqrt{2\pi}}$ (супремум в нуле). Для Exp(1) это ${{rates:exp_limit_sqrtnD|.5f}}$. При $\gamma_1=0$: $nD_n\to\frac{\lvert\gamma_2\rvert}{24}\sup\lvert He_3\varphi\rvert$, $\sup\lvert He_3\varphi\rvert\approx{{rates:he3_phi_max|.4f}}$. Для U(0,1) это ${{rates:unif_limit_nD|.5f}}$.

**Табл. 8.6. Exp(1): точное $D_n$ и поправки Эджворта** (`check_08_rates.py`, CDF суммы — Gamma($n$)). $D^{(1)}_n$, $D^{(2)}_n$ — расстояния до приближений первого и второго порядков.

| $n$ | $D_n$ | $\sqrt n\,D_n$ | $n\,D^{(1)}_n$ | $n^{3/2}D^{(2)}_n$ |
|---|---|---|---|---|
| 1 | {{rates:exp.0.D|.4f}} | {{rates:exp.0.sqrt_n_D|.5f}} | {{rates:exp.0.n_D1|.4f}} | {{rates:exp.0.n32_D2|.4f}} |
| 2 | {{rates:exp.1.D|.4f}} | {{rates:exp.1.sqrt_n_D|.5f}} | {{rates:exp.1.n_D1|.4f}} | {{rates:exp.1.n32_D2|.4f}} |
| 10 | {{rates:exp.3.D|.4f}} | {{rates:exp.3.sqrt_n_D|.5f}} | {{rates:exp.3.n_D1|.4f}} | {{rates:exp.3.n32_D2|.4f}} |
| 30 | {{rates:exp.4.D|.4f}} | {{rates:exp.4.sqrt_n_D|.5f}} | {{rates:exp.4.n_D1|.4f}} | {{rates:exp.4.n32_D2|.4f}} |
| 100 | {{rates:exp.5.D|.4f}} | {{rates:exp.5.sqrt_n_D|.5f}} | {{rates:exp.5.n_D1|.4f}} | {{rates:exp.5.n32_D2|.4f}} |
| 1000 | {{rates:exp.7.D|sci}} | {{rates:exp.7.sqrt_n_D|.5f}} | {{rates:exp.7.n_D1|.4f}} | {{rates:exp.7.n32_D2|.4f}} |
| $10^5$ | {{rates:exp.9.D|sci}} | {{rates:exp.9.sqrt_n_D|.5f}} | {{rates:exp.9.n_D1|.4f}} | {{rates:exp.9.n32_D2|.4f}} |

Столбцы стабилизируются: ошибка нормального приближения $\sim n^{-1/2}$, после первой поправки — $\sim n^{-1}$, после второй — $\sim n^{-3/2}$. Уже при $n=10$ одна поправка уменьшает ошибку с {{rates:exp.3.D|.4f}} до {{rates:exp.3.D1|.4f}} (рис. 8.4).

**Табл. 8.7. U(0,1): ошибка порядка $1/n$** (`check_08_rates.py`; $n\le20$ — точно по Ирвину–Холлу в рациональной арифметике, $n\ge50$ — Гиль-Пелаэс; при $n=20$ методы совпадают до {{rates:gp_vs_exact_max_err|sci}}).

| $n$ | 1 | 2 | 5 | 10 | 100 | 1000 |
|---|---|---|---|---|---|---|
| $D_n$ | {{rates:unif.0.D|.4f}} | {{rates:unif.1.D|.4f}} | {{rates:unif.3.D|.5f}} | {{rates:unif.4.D|.5f}} | {{rates:unif.7.D|sci}} | {{rates:unif.8.D|sci}} |
| $n\,D_n$ | {{rates:unif.0.n_D|.4f}} | {{rates:unif.1.n_D|.4f}} | {{rates:unif.3.n_D|.4f}} | {{rates:unif.4.n_D|.4f}} | {{rates:unif.7.n_D|.4f}} | {{rates:unif.8.n_D|.4f}} |

Сумма двух равномерных уже отличается от нормального закона по CDF лишь на {{rates:unif.1.D|.4f}}, а сумма 12 равномерных — классический старый генератор нормальных чисел. Но в хвостах всё иначе: сумма $n$ равномерных ограничена, и $P(\lvert S_n^*\rvert>\sqrt{3n})=0$.

![](figures/fig04_rates.png)

*Рис. 8.4.* Слева: $D_n$ в логарифмическом масштабе. Точные кривые для Exp(1), U(0,1), Bern(0.1); Монте-Карло ($10^5$ средних) для LogN(0,1) и Pareto(3); пунктир — граница Берри–Эссеена для Exp; точечная линия — уровень шума Монте-Карло. Справа: $F_{10}-\Phi$ для средних 10 экспонент и первая поправка Эджворта $-\frac{\gamma_1}{6\sqrt n}He_2\varphi$. Данные: `check_08_rates.py`, `check_08_clt_mc.py`.

## Стьюдентизация: когда $\sigma$ неизвестна

На практике $\sigma$ неизвестна и заменяется выборочной $s$. Нормальность сохраняется, но доказать это нужно отдельно.

> **Лемма 8.4 (Слуцкий).** Пусть $Y_n\Rightarrow Y$, где CDF $F$ величины $Y$ непрерывна, $A_n\xrightarrow{P}a\ne0$, $B_n\xrightarrow{P}b$. Тогда $A_nY_n+B_n\Rightarrow aY+b$.

*Доказательство.* Пусть $a>0$ (случай $a<0$ аналогичен, неравенства меняют направление). Фиксируем $x$, $\delta\in(0,a/2)$, $M>0$. На событии $E_n=\{\lvert A_n-a\rvert\le\delta,\ \lvert B_n-b\rvert\le\delta,\ \lvert Y_n\rvert\le M\}$ имеем $\lvert(A_nY_n+B_n)-(aY_n+b)\rvert\le\delta(M+1)=:\eta$. Поэтому
$$P(A_nY_n+B_n\le x)\le P\Bigl(Y_n\le\frac{x+\eta-b}a\Bigr)+P(E_n^c),$$
$$P(E_n^c)\le P(\lvert A_n-a\rvert>\delta)+P(\lvert B_n-b\rvert>\delta)+P(Y_n>M)+P(Y_n\le-M).$$
Первые два слагаемых в оценке $P(E_n^c)$ стремятся к нулю. Остальные — к $1-F(M)+F(-M)$, так как $F$ непрерывна. Значит,
$$\limsup_nP(A_nY_n+B_n\le x)\le F\bigl((x+\eta-b)/a\bigr)+1-F(M)+F(-M).$$
Устремляя $\delta\to0$ (тогда $\eta\to0$), затем $M\to\infty$, получаем $\limsup\le F((x-b)/a)=P(aY+b\le x)$. Нижняя оценка $\liminf\ge F((x-b)/a)$ — так же, со сдвигом $x-\eta$. $\blacksquare$

> **Теорема 8.6 (стьюдентизованное среднее).** Пусть $X_i$ н.о.р., $\mathbb EX^4<\infty$, $\sigma>0$, $s_n^2=\frac1{n-1}\sum(X_i-\bar X_n)^2$. Тогда
> $$T_n=\frac{\sqrt n(\bar X_n-\mu)}{s_n}\Rightarrow N(0,1).$$

*Доказательство.* По Th. 5.10 $\mathbb Es_n^2=\sigma^2$ и $\operatorname{Var}s_n^2=\frac{\mu_4}n-\frac{(n-3)\sigma^4}{n(n-1)}\to0$. По Чебышёву $P(\lvert s_n^2-\sigma^2\rvert>\delta\sigma^2)\le\operatorname{Var}s_n^2/(\delta\sigma^2)^2\to0$, то есть $s_n^2\xrightarrow{P}\sigma^2$. Если $\lvert s_n^2/\sigma^2-1\rvert\le\delta\le\frac12$, то $\lvert\sigma/s_n-1\rvert\le(1-\delta)^{-1/2}-1\le\delta$. Поэтому $A_n=\sigma/s_n\xrightarrow{P}1$. Наконец, $T_n=A_n\cdot S_n^*$, $S_n^*\Rightarrow N(0,1)$ (Следствие 8.1); применяем Лемму 8.4 с $B_n=0$. $\blacksquare$

Условие $\mathbb EX^4<\infty$ здесь — плата за простоту: $s_n^2\xrightarrow{P}\sigma^2$ при одной лишь конечной дисперсии следует из закона больших чисел (гл. 9). Th. 8.6 обосновывает **$t$-интервал** $\bar x\pm t_{n-1,0.975}\,s/\sqrt n$ для любых данных с конечной дисперсией — но лишь асимптотически. Сколько стоит это «асимптотически», показывает моделирование.

**Табл. 8.8. Покрытие 95%-го $t$-интервала для среднего** (`check_08_coverage.py`, $2\cdot10^4$ интервалов на ячейку, стандартная ошибка покрытия ≈ {{coverage:mc_se_095|.4f}}). В скобках для скошенных распределений — покрытие интервала с *известной* $\sigma$: $\bar x\pm1.96\,\sigma/\sqrt n$.

| Распределение | $n=5$ | $n=10$ | $n=30$ | $n=100$ | $n=300$ | $n=1000$ |
|---|---|---|---|---|---|---|
| $N(0,1)$ | {{coverage:by.N(0,1)@5.coverage|.4f}} | {{coverage:by.N(0,1)@10.coverage|.4f}} | {{coverage:by.N(0,1)@30.coverage|.4f}} | {{coverage:by.N(0,1)@100.coverage|.4f}} | {{coverage:by.N(0,1)@300.coverage|.4f}} | {{coverage:by.N(0,1)@1000.coverage|.4f}} |
| U(0,1) | {{coverage:by.U(0,1)@5.coverage|.4f}} | {{coverage:by.U(0,1)@10.coverage|.4f}} | {{coverage:by.U(0,1)@30.coverage|.4f}} | {{coverage:by.U(0,1)@100.coverage|.4f}} | {{coverage:by.U(0,1)@300.coverage|.4f}} | {{coverage:by.U(0,1)@1000.coverage|.4f}} |
| Exp(1) | {{coverage:by.Exp(1)@5.coverage|.4f}} ({{coverage:by.Exp(1)@5.coverage_known_sigma|.3f}}) | {{coverage:by.Exp(1)@10.coverage|.4f}} ({{coverage:by.Exp(1)@10.coverage_known_sigma|.3f}}) | {{coverage:by.Exp(1)@30.coverage|.4f}} ({{coverage:by.Exp(1)@30.coverage_known_sigma|.3f}}) | {{coverage:by.Exp(1)@100.coverage|.4f}} ({{coverage:by.Exp(1)@100.coverage_known_sigma|.3f}}) | {{coverage:by.Exp(1)@300.coverage|.4f}} ({{coverage:by.Exp(1)@300.coverage_known_sigma|.3f}}) | {{coverage:by.Exp(1)@1000.coverage|.4f}} ({{coverage:by.Exp(1)@1000.coverage_known_sigma|.3f}}) |
| LogN(0,1) | {{coverage:by.LogN(0,1)@5.coverage|.4f}} ({{coverage:by.LogN(0,1)@5.coverage_known_sigma|.3f}}) | {{coverage:by.LogN(0,1)@10.coverage|.4f}} ({{coverage:by.LogN(0,1)@10.coverage_known_sigma|.3f}}) | {{coverage:by.LogN(0,1)@30.coverage|.4f}} ({{coverage:by.LogN(0,1)@30.coverage_known_sigma|.3f}}) | {{coverage:by.LogN(0,1)@100.coverage|.4f}} ({{coverage:by.LogN(0,1)@100.coverage_known_sigma|.3f}}) | {{coverage:by.LogN(0,1)@300.coverage|.4f}} ({{coverage:by.LogN(0,1)@300.coverage_known_sigma|.3f}}) | {{coverage:by.LogN(0,1)@1000.coverage|.4f}} ({{coverage:by.LogN(0,1)@1000.coverage_known_sigma|.3f}}) |
| Pareto(3) | {{coverage:by.Pareto(3)@5.coverage|.4f}} ({{coverage:by.Pareto(3)@5.coverage_known_sigma|.3f}}) | {{coverage:by.Pareto(3)@10.coverage|.4f}} ({{coverage:by.Pareto(3)@10.coverage_known_sigma|.3f}}) | {{coverage:by.Pareto(3)@30.coverage|.4f}} ({{coverage:by.Pareto(3)@30.coverage_known_sigma|.3f}}) | {{coverage:by.Pareto(3)@100.coverage|.4f}} ({{coverage:by.Pareto(3)@100.coverage_known_sigma|.3f}}) | {{coverage:by.Pareto(3)@300.coverage|.4f}} ({{coverage:by.Pareto(3)@300.coverage_known_sigma|.3f}}) | {{coverage:by.Pareto(3)@1000.coverage|.4f}} ({{coverage:by.Pareto(3)@1000.coverage_known_sigma|.3f}}) |

**Что видно.**

- Для нормальных данных покрытие равно 0.95 при любом $n$ — это точная теория Стьюдента (гл. 15). Для U(0,1) — почти так же уже при $n=10$.
- Для скошенных данных покрытие заметно ниже номинала даже при $n=100$: {{coverage:by.LogN(0,1)@100.coverage|.3f}} у логнормального и {{coverage:by.Pareto(3)@100.coverage|.3f}} у Парето. **Виновата не ЦПТ для $\bar X$, а стьюдентизация.** С известной $\sigma$ покрытие близко к 0.95 уже при $n=5$. Причина в том, что у скошенных данных $\bar X$ и $s$ положительно коррелированы. Большое $\bar X$ обычно сопровождается большим $s$, и интервал широк. Маленькое $\bar X$ (не попала редкая большая точка) — маленьким $s$, и интервал узок и лежит левее $\mu$.
- Поэтому промахи **несимметричны** (рис. 8.5). Для LogN(0,1) при $n=5$ истинное $\mu$ оказывается правее интервала в {{coverage:by.LogN(0,1)@5.miss_mu_above|pct}} случаев и левее — в {{coverage:by.LogN(0,1)@5.miss_mu_below|pct}} (номинал — по 2.5%). Даже при $n=1000$ это {{coverage:by.LogN(0,1)@1000.miss_mu_above|pct}} против {{coverage:by.LogN(0,1)@1000.miss_mu_below|pct}}. Для односторонних выводов («среднее не больше…») это критично. Лекарства — бутстреп-$t$ (гл. 17), преобразование данных, интервалы с поправкой на асимметрию.

![](figures/fig05_coverage.png)

*Рис. 8.5.* Слева: покрытие $t$-интервала в зависимости от $n$ (серая полоса — $\pm2$ стандартные ошибки Монте-Карло вокруг 0.95); пунктир — Exp(1) с известной $\sigma$. Справа: доли промахов «$\mu$ правее интервала» и «$\mu$ левее интервала» для LogN(0,1). Данные: `check_08_coverage.py`.

## Когда ЦПТ не работает: бесконечная дисперсия

Th. 8.1 требует конечной дисперсии. Без неё выборочное среднее может вообще не концентрироваться. Чтобы это доказать, нужен инструмент, работающий без моментов.

> **Лемма 8.5 (неравенство симметризации Леви).** Пусть $X_1,\dots,X_n$ независимы и симметричны ($X_k\overset d=-X_k$), $S_n=\sum X_k$. Тогда для $x>0$
> $$P(\lvert S_n\rvert>x)\ge\tfrac12\,P\bigl(\max_k\lvert X_k\rvert>x\bigr).$$

*Доказательство.* Пусть $\tau$ — первый номер $k$ с $\lvert X_k\rvert>x$ ($\tau=\infty$, если такого нет). На событии $\{\tau=k\}$ запишем $S_n=X_k+R_k$, $R_k=\sum_{j\ne k}X_j$, и положим $S_n'=X_k-R_k$. Набор $(X_1,\dots,X_n)$, в котором у всех $X_j$, $j\ne k$, сменены знаки, имеет то же совместное распределение: компоненты независимы и симметричны. Событие $\{\tau=k\}$ зависит только от $\lvert X_j\rvert$ и при смене знаков не меняется. Поэтому $P(\tau=k,\lvert S_n\rvert>x)=P(\tau=k,\lvert S_n'\rvert>x)$. На $\{\tau=k\}$ имеем $\lvert X_k+R_k\rvert+\lvert X_k-R_k\rvert\ge2\lvert X_k\rvert>2x$, поэтому хотя бы одно из $\lvert S_n\rvert$, $\lvert S_n'\rvert$ больше $x$. Значит,
$$2P(\tau=k,\lvert S_n\rvert>x)=P(\tau=k,\lvert S_n\rvert>x)+P(\tau=k,\lvert S'_n\rvert>x)\ge P(\tau=k).$$
Суммируя по $k$: $2P(\lvert S_n\rvert>x)\ge P(\tau<\infty)=P(\max_k\lvert X_k\rvert>x)$. $\blacksquare$

Проверка (`check_08_heavy.py`): неравенство проверено точно (рациональная арифметика) для независимых симметричных $X_k\in\{0,\pm w_k,\pm2w_k\}$ со случайными весами, $n\le6$, во всех порогах — {{heavy:checked.levy_symmetrization}} случаев. Минимальный запас равен {{heavy:levy_min_slack|frac}}.

> **Теорема 8.7 (среднее Коши не концентрируется).** Пусть $X_i$ н.о.р. с плотностью Коши $\frac1{\pi(1+x^2)}$. Тогда для любых $c>0$ и $n$
> $$P(\lvert\bar X_n\rvert>c)\ge\tfrac12\Bigl(1-\bigl(1-\tfrac2\pi\operatorname{arctg}\tfrac1{nc}\bigr)^n\Bigr)\xrightarrow[n\to\infty]{}\tfrac12\bigl(1-e^{-2/(\pi c)}\bigr)>0 .$$
> В частности, $\bar X_n$ не сходится по вероятности ни к какой константе.

*Доказательство.* $P(\lvert X\rvert>t)=1-\frac2\pi\operatorname{arctg}t=\frac2\pi\operatorname{arctg}\frac1t$, а $P(\max_k\lvert X_k\rvert>t)=1-(1-P(\lvert X\rvert>t))^n$. Применяем Лемму 8.5 к $S_n=n\bar X_n$ с $x=nc$. Предел: $a_n=n\cdot\frac2\pi\operatorname{arctg}\frac1{nc}\to\frac2{\pi c}$ и $(1-a_n/n)^n\to e^{-2/(\pi c)}$. Если бы $\bar X_n\xrightarrow{P}a$, то по симметрии и $\bar X_n=-(-\bar X_n)\xrightarrow{P}-a$, то есть $a=0$, а это противоречит доказанной оценке. $\blacksquare$

> **Утверждение 8.8 (устойчивые законы; без доказательства).** (a) Если $X_i$ н.о.р. Коши(0,1), то $\bar X_n$ — снова Коши(0,1) при любом $n$ (характеристическая функция $e^{-\lvert t\rvert}$). (b) *Обобщённая ЦПТ (Гнеденко–Колмогоров):* если $P(\lvert X\rvert>x)\sim Cx^{-\alpha}$, $1<\alpha<2$ (среднее конечно, дисперсия бесконечна), то $n^{1-1/\alpha}(\bar X_n-\mu)$ сходится к $\alpha$-устойчивому закону — скошенному, с тяжёлыми хвостами. Разброс среднего убывает как $n^{1/\alpha-1}$, медленнее, чем $n^{-1/2}$.

**Табл. 8.9. Коши: среднее не лучше одного наблюдения** (`check_08_heavy.py`, $10^5$ средних на строку).

| $n$ | KS против Коши(0,1), $p$ | $P(\lvert\bar X_n\rvert>1)$ | нижняя граница Th. 8.7 при $c=1$ | межквартильный размах $\bar X_n$ (теория 2) |
|---|---|---|---|---|
| 1 | {{heavy:cauchy.0.ks_p|.2f}} | {{heavy:cauchy.0.P_gt_1.p_hat|.4f}} | {{heavy:cauchy.0.lower_bound|.4f}} | {{heavy:cauchy.0.iqr|.3f}} |
| 10 | {{heavy:cauchy.1.ks_p|.2f}} | {{heavy:cauchy.1.P_gt_1.p_hat|.4f}} | {{heavy:cauchy.1.lower_bound|.4f}} | {{heavy:cauchy.1.iqr|.3f}} |
| 100 | {{heavy:cauchy.2.ks_p|.2f}} | {{heavy:cauchy.2.P_gt_1.p_hat|.4f}} | {{heavy:cauchy.2.lower_bound|.4f}} | {{heavy:cauchy.2.iqr|.3f}} |
| 1000 | {{heavy:cauchy.3.ks_p|.2f}} | {{heavy:cauchy.3.P_gt_1.p_hat|.4f}} | {{heavy:cauchy.3.lower_bound|.4f}} | {{heavy:cauchy.3.iqr|.3f}} |

Точное значение $P(\lvert\bar X_n\rvert>1)=\frac12$ (Утв. 8.8a) накрыто 95%-ми доверительными интервалами во всех строках. Граница Th. 8.7 стремится к $\frac12(1-e^{-2/\pi})={{heavy:cauchy_bound_limit|.4f}}$: она грубее точного ответа вдвое, но доказана без характеристических функций.

**Табл. 8.10. Парето($\alpha=1.5$): среднее есть, дисперсии нет** (`check_08_heavy.py`, $\mu={{heavy:pareto.mu|.0f}}$, $2\cdot10^4$ выборок на строку). Масштабированные квантили — квантили $n^{1/3}(\bar X_n-\mu)$; по Утв. 8.8(b) они должны стабилизироваться.

| $n$ | размах $\bar X_n$ (IQR) | IQR для Exp(1) | $q_{0.1}$ | $q_{0.5}$ | $q_{0.9}$ | медиана $s^2$ | покрытие $t$-интервала |
|---|---|---|---|---|---|---|---|
| 10 | {{heavy:pareto.rows.0.iqr|.4f}} | {{heavy:exp_iqr.rows.0.iqr|.4f}} | {{heavy:pareto.rows.0.q10_scaled|.2f}} | {{heavy:pareto.rows.0.q50_scaled|.2f}} | {{heavy:pareto.rows.0.q90_scaled|.2f}} | {{heavy:pareto.rows.0.median_s2|.2f}} | {{heavy:pareto.rows.0.t_coverage|.3f}} |
| 100 | {{heavy:pareto.rows.1.iqr|.4f}} | {{heavy:exp_iqr.rows.1.iqr|.4f}} | {{heavy:pareto.rows.1.q10_scaled|.2f}} | {{heavy:pareto.rows.1.q50_scaled|.2f}} | {{heavy:pareto.rows.1.q90_scaled|.2f}} | {{heavy:pareto.rows.1.median_s2|.1f}} | {{heavy:pareto.rows.1.t_coverage|.3f}} |
| 1000 | {{heavy:pareto.rows.2.iqr|.4f}} | {{heavy:exp_iqr.rows.2.iqr|.4f}} | {{heavy:pareto.rows.2.q10_scaled|.2f}} | {{heavy:pareto.rows.2.q50_scaled|.2f}} | {{heavy:pareto.rows.2.q90_scaled|.2f}} | {{heavy:pareto.rows.2.median_s2|.1f}} | {{heavy:pareto.rows.2.t_coverage|.3f}} |
| $10^4$ | {{heavy:pareto.rows.3.iqr|.4f}} | {{heavy:exp_iqr.rows.3.iqr|.4f}} | {{heavy:pareto.rows.3.q10_scaled|.2f}} | {{heavy:pareto.rows.3.q50_scaled|.2f}} | {{heavy:pareto.rows.3.q90_scaled|.2f}} | {{heavy:pareto.rows.3.median_s2|.1f}} | {{heavy:pareto.rows.3.t_coverage|.3f}} |

**Что видно.**

- *Скорость.* Наклоны $\log\mathrm{IQR}$ по $\log n$ между соседними строками: у Парето {{heavy:pareto.local_slopes_iqr.0|.3f}}, {{heavy:pareto.local_slopes_iqr.1|.3f}}, {{heavy:pareto.local_slopes_iqr.2|.3f}} (теория $-1/3$, достигается медленно), у экспоненты {{heavy:exp_iqr.local_slopes_iqr.0|.3f}}, {{heavy:exp_iqr.local_slopes_iqr.1|.3f}}, {{heavy:exp_iqr.local_slopes_iqr.2|.3f}} ($-1/2$). Чтобы уменьшить погрешность вдвое, нужно не в 4, а в 8 раз больше данных.
- *Форма предела.* Масштабированные квантили выходят на плато, а медиана заметно ниже нуля: предельный устойчивый закон скошен. Типичное среднее *меньше* $\mu$, зато изредка случаются огромные выбросы вверх.
- *Оценка дисперсии бессмысленна.* Медиана $s^2$ растёт с $n$, без предела. Покрытие $t$-интервала {{heavy:pareto.rows.3.t_coverage|.2f}} даже при $n=10^4$ — и не стремится к 0.95.

Где встречаются такие хвосты: размеры файлов и городов, страховые убытки от катастроф, число подписчиков, доходности при кризисах. Средние по таким данным нестабильны, и проверить это стоит *до* построения интервалов: QQ-график хвоста в логарифмической шкале, оценка $\alpha$ по Хиллу (гл. 6).

![](figures/fig06_heavy.png)

*Рис. 8.6.* Слева: скользящее среднее одной траектории ($10^5$ шагов) для $N(0,1)$, Exp(1), Pareto(1.5) и Коши. Среднее Коши «прыгает» на каждом большом наблюдении и не успокаивается; среднее Парето сходится, но рывками. Справа: межквартильный размах $\bar X_n$ в логарифмическом масштабе с ориентирами $n^{-1/2}$ и $n^{-1/3}$; у Коши размах не убывает. Данные: `check_08_heavy.py`.

## Дельта-метод: нормальность функций от средних

> **Теорема 8.9 (дельта-метод).** Пусть $\sqrt n(\bar X_n-\mu)/\sigma\Rightarrow N(0,1)$, функция $g$ дифференцируема в точке $\mu$ и $g'(\mu)\ne0$. Тогда
> $$\frac{\sqrt n\bigl(g(\bar X_n)-g(\mu)\bigr)}{\sigma\lvert g'(\mu)\rvert}\Rightarrow N(0,1),\qquad\text{т. е. }g(\bar X_n)\approx N\Bigl(g(\mu),\frac{g'(\mu)^2\sigma^2}n\Bigr).$$

*Доказательство.* Положим $R(x)=\frac{g(x)-g(\mu)}{x-\mu}-g'(\mu)$ при $x\ne\mu$ и $R(\mu)=0$. По определению производной $R$ непрерывна в $\mu$. По Чебышёву $P(\lvert\bar X_n-\mu\rvert>\delta)\le\sigma^2/(n\delta^2)\to0$. Для $\eta>0$ возьмём $\delta$ с $\lvert R(x)\rvert<\eta$ при $\lvert x-\mu\rvert<\delta$; тогда $P(\lvert R(\bar X_n)\rvert\ge\eta)\le P(\lvert\bar X_n-\mu\rvert\ge\delta)\to0$, то есть $R(\bar X_n)\xrightarrow{P}0$. Далее
$$\frac{\sqrt n(g(\bar X_n)-g(\mu))}{\sigma\lvert g'(\mu)\rvert}=\underbrace{\frac{g'(\mu)+R(\bar X_n)}{\lvert g'(\mu)\rvert}}_{A_n\xrightarrow{P}\pm1}\cdot\underbrace{\frac{\sqrt n(\bar X_n-\mu)}\sigma}_{\Rightarrow N(0,1)} .$$
По Лемме 8.4 предел — $\pm Z$, а $-Z\overset d=Z$. $\blacksquare$

> **Следствие 8.4 (вырожденный случай).** Если $g'(\mu)=0$, а $g''(\mu)\ne0$ существует, то $n\bigl(g(\bar X_n)-g(\mu)\bigr)\Rightarrow\frac{\sigma^2g''(\mu)}2\,\chi^2_1$, где $\chi^2_1$ — распределение $Z^2$.

*Доказательство.* По формуле Тейлора с остатком в форме Пеано $g(x)-g(\mu)=\bigl(\frac12g''(\mu)+R_2(x)\bigr)(x-\mu)^2$, $R_2(x)\to0$ при $x\to\mu$, и, как выше, $R_2(\bar X_n)\xrightarrow{P}0$. При этом $n(\bar X_n-\mu)^2=\sigma^2Y_n^2$, $Y_n=\sqrt n(\bar X_n-\mu)/\sigma$, и $P(Y_n^2\le t)=P(-\sqrt t\le Y_n\le\sqrt t)\to P(Z^2\le t)$. Применяем Лемму 8.4. $\blacksquare$

Масштаб $n$ вместо $\sqrt n$ и асимметричный предел — так ведут себя оценки в точке экстремума: например, квадрат оценки нулевого среднего. Проверка (`check_08_delta.py`): для $X=\mathrm{Exp}(1)-1$ и $g(x)=x^2$ величина $n\bar X_n^2$ согласуется с $\chi^2_1$ по KS при $n=100$ и $n=1000$ ($p={{delta:degenerate.1.ks_p_chi2|.2f}}$ и ${{delta:degenerate.2.ks_p_chi2|.2f}}$). При $n=10$ отвергается ($p=$ {{delta:degenerate.0.ks_p_chi2|sci}}, расстояние {{delta:degenerate.0.kolm|.3f}}): по $10^5$ повторам видна даже малая предасимптотика.

**Табл. 8.11. Оценка интенсивности $\hat\lambda=1/\bar X$ для Exp($\lambda=2$)** (`check_08_delta.py`). Точные значения — по обратному гамма-распределению: $\mathbb E\hat\lambda=\frac{n\lambda}{n-1}$, $\operatorname{Var}\hat\lambda=\frac{(n\lambda)^2}{(n-1)^2(n-2)}$. Дельта-метод даёт $\operatorname{Var}\approx\lambda^2/n$. Монте-Карло — $10^5$ повторов.

| $n$ | $\mathbb E\hat\lambda$ точно | Монте-Карло | $\operatorname{Var}\hat\lambda$ точно | дельта-метод | отношение | $D$ до нормального (точно) | асимметрия (МК) |
|---|---|---|---|---|---|---|---|
| 10 | {{delta:rate.0.lam_mean_formula|.4f}} | {{delta:rate.0.lam_mean_mc|.4f}} | {{delta:rate.0.var_exact|.4f}} | {{delta:rate.0.var_delta|.4f}} | {{delta:rate.0.nvar_ratio_exact|.3f}} | {{delta:rate.0.kolm_exact|.4f}} | {{delta:rate.0.skew_mc|.2f}} |
| 30 | {{delta:rate.1.lam_mean_formula|.4f}} | {{delta:rate.1.lam_mean_mc|.4f}} | {{delta:rate.1.var_exact|.4f}} | {{delta:rate.1.var_delta|.4f}} | {{delta:rate.1.nvar_ratio_exact|.3f}} | {{delta:rate.1.kolm_exact|.4f}} | {{delta:rate.1.skew_mc|.2f}} |
| 100 | {{delta:rate.2.lam_mean_formula|.4f}} | {{delta:rate.2.lam_mean_mc|.4f}} | {{delta:rate.2.var_exact|.5f}} | {{delta:rate.2.var_delta|.5f}} | {{delta:rate.2.nvar_ratio_exact|.3f}} | {{delta:rate.2.kolm_exact|.4f}} | {{delta:rate.2.skew_mc|.2f}} |
| 1000 | {{delta:rate.3.lam_mean_formula|.4f}} | {{delta:rate.3.lam_mean_mc|.4f}} | {{delta:rate.3.var_exact|.6f}} | {{delta:rate.3.var_delta|.6f}} | {{delta:rate.3.nvar_ratio_exact|.3f}} | {{delta:rate.3.kolm_exact|.4f}} | {{delta:rate.3.skew_mc|.2f}} |

При $n=10$ дельта-метод занижает дисперсию в {{delta:rate.0.nvar_ratio_exact|.2f}} раза: нелинейность $1/x$ сильна там, где $\bar X$ мало. Смещение $\lambda/(n-1)$ — порядка $1/n$, то есть меньше стандартной ошибки $\sim1/\sqrt n$, и асимптотически пренебрежимо. Распределение $\hat\lambda$ из Монте-Карло совпадает с точным по KS ($p={{delta:rate.0.ks_p_vs_exact|.2f}}$…{{delta:rate.3.ks_p_vs_exact|.2f}}).

**Стабилизация дисперсии.** Если $\operatorname{Var}X$ зависит от $\mu$ ($\sigma^2=v(\mu)$), подберём $g$ с $g'(\mu)^2v(\mu)=\text{const}$. Тогда дисперсия $g(\bar X)$ по Th. 8.9 от $\mu$ не зависит. Для долей $v(p)=p(1-p)$, и $g(p)=\arcsin\sqrt p$ даёт $g'(p)=\frac1{2\sqrt{p(1-p)}}$, то есть $n\operatorname{Var}\arcsin\sqrt{\hat p}\to\frac14$ при любом $p$.

**Табл. 8.12. $n\operatorname{Var}(\arcsin\sqrt{\hat p})$ (точно, суммированием по биному) против $n\operatorname{Var}\hat p=p(1-p)$** (`check_08_delta.py`).

| $p$ | $n\operatorname{Var}\hat p$ | $n=20$ | $n=100$ | $n=1000$ |
|---|---|---|---|---|
| 0.05 | {{delta:vst.0.n_var_phat|.4f}} | {{delta:vst.0.n_var_arcsin|.4f}} | {{delta:vst.1.n_var_arcsin|.4f}} | {{delta:vst.2.n_var_arcsin|.4f}} |
| 0.2 | {{delta:vst.3.n_var_phat|.4f}} | {{delta:vst.3.n_var_arcsin|.4f}} | {{delta:vst.4.n_var_arcsin|.4f}} | {{delta:vst.5.n_var_arcsin|.4f}} |
| 0.5 | {{delta:vst.6.n_var_phat|.4f}} | {{delta:vst.6.n_var_arcsin|.4f}} | {{delta:vst.7.n_var_arcsin|.4f}} | {{delta:vst.8.n_var_arcsin|.4f}} |

Величина $n\operatorname{Var}\hat p$ меняется от {{delta:vst.0.n_var_phat|.4f}} до {{delta:vst.6.n_var_phat|.4f}}, а $n\operatorname{Var}\arcsin\sqrt{\hat p}$ при $n=1000$ — лишь от {{delta:vst.8.n_var_arcsin|.4f}} до {{delta:vst.2.n_var_arcsin|.4f}}. При малых $np$ стабилизация ещё не работает: при $p=0.05$, $n=20$ получаем {{delta:vst.0.n_var_arcsin|.3f}} вместо 0.25. Асимптотика дельта-метода требует, чтобы $\bar X$ было сосредоточено там, где $g$ почти линейна.

![](figures/fig07_delta.png)

*Рис. 8.7.* Слева: точная плотность $\hat\lambda=1/\bar X$ при $n=10$ и $n=100$ против нормального приближения дельта-метода. При $n=10$ видна асимметрия и смещение моды. Справа: стабилизация дисперсии $\arcsin\sqrt{\hat p}$ (сплошные) против $n\operatorname{Var}\hat p=p(1-p)$ (точечные линии). Данные: `check_08_delta.py`.

## Зависимые наблюдения: долгосрочная дисперсия

ЦПТ переживает слабую зависимость, но *дисперсия меняется*: вместо $\sigma^2$ в формулу входит долгосрочная дисперсия (Опр. 8.6). Докажем это для AR(1) — основной модели гл. 19–21.

> **Теорема 8.10 (ЦПТ для среднего AR(1)).** Пусть $X_t=\varphi X_{t-1}+\varepsilon_t$, $t\ge1$, $\lvert\varphi\rvert<1$, $\varepsilon_t$ н.о.р. с $\mathbb E\varepsilon=0$, $\operatorname{Var}\varepsilon=\sigma_\varepsilon^2$, а $X_0$ не зависит от $\varepsilon$ и $\mathbb EX_0^2<\infty$. Тогда
> $$\sqrt n\,\bar X_n\Rightarrow N(0,\sigma^2_{LR}),\qquad\sigma^2_{LR}=\frac{\sigma_\varepsilon^2}{(1-\varphi)^2}=\gamma(0)\,\frac{1+\varphi}{1-\varphi},$$
> где $\gamma(0)=\sigma_\varepsilon^2/(1-\varphi^2)$ — стационарная дисперсия. Для стационарного ряда точно
> $$n\operatorname{Var}\bar X_n=\gamma(0)\Bigl[\frac{1+\varphi}{1-\varphi}-\frac{2\varphi(1-\varphi^n)}{n(1-\varphi)^2}\Bigr].$$

*Доказательство.* Разворачивая рекурсию, $X_t=\varphi^tX_0+\sum_{j=1}^t\varphi^{t-j}\varepsilon_j$. Меняя порядок суммирования,
$$S_n=\sum_{t=1}^nX_t=X_0\frac{\varphi(1-\varphi^n)}{1-\varphi}+\sum_{j=1}^nc_j\varepsilon_j,\qquad c_j=\sum_{i=0}^{n-j}\varphi^i=\frac{1-\varphi^{n-j+1}}{1-\varphi}.$$
Оценки: $\lvert c_j\rvert\le\sum_i\lvert\varphi\rvert^i\le\frac1{1-\lvert\varphi\rvert}$. Далее
$$\lVert c\rVert^2=\sum_{m=1}^n\frac{(1-\varphi^m)^2}{(1-\varphi)^2}=\frac{n-2\sum_{m\le n}\varphi^m+\sum_{m\le n}\varphi^{2m}}{(1-\varphi)^2}=\frac n{(1-\varphi)^2}+O(1).$$
Поэтому $\max_j\lvert c_j\rvert/\lVert c\rVert=O(n^{-1/2})\to0$, и по Следствию 8.3 (для $\varepsilon_j/\sigma_\varepsilon$) $\sum_jc_j\varepsilon_j/(\sigma_\varepsilon\lVert c\rVert)\Rightarrow N(0,1)$. Первое слагаемое, делённое на $\sqrt n$, по модулю не больше $\lvert X_0\rvert/((1-\lvert\varphi\rvert)\sqrt n)\xrightarrow{P}0$ (Чебышёв). Итак,
$$\frac{S_n}{\sqrt n}=\underbrace{\frac{\sigma_\varepsilon\lVert c\rVert}{\sqrt n}}_{\to\sigma_\varepsilon/(1-\varphi)}\cdot\frac{\sum_jc_j\varepsilon_j}{\sigma_\varepsilon\lVert c\rVert}+o_P(1),$$
и Лемма 8.4 даёт предел $N(0,\sigma_\varepsilon^2/(1-\varphi)^2)$. Равенство $\frac{\sigma_\varepsilon^2}{(1-\varphi)^2}=\gamma(0)\frac{1-\varphi^2}{(1-\varphi)^2}=\gamma(0)\frac{1+\varphi}{1-\varphi}$ — алгебра. Это же $\sum_h\gamma(h)=\gamma(0)\bigl(1+2\sum_{h\ge1}\varphi^h\bigr)$. Точная формула: $n\operatorname{Var}\bar X_n=\frac1n\sum_{s,t}\gamma(\lvert s-t\rvert)=\gamma(0)\bigl[1+2\sum_{h=1}^{n-1}(1-\frac hn)\varphi^h\bigr]$ и суммирование арифметико-геометрической прогрессии (проверено в рациональной арифметике для нескольких $\varphi$ и $n$; сверка с Монте-Карло — табл. 8.17). $\blacksquare$

Множитель $\frac{1+\varphi}{1-\varphi}$ равен {{examples:ar1.2.inflation|.0f}} при $\varphi=0.5$ и {{examples:ar1.4.inflation|.0f}} при $\varphi=0.9$. Во втором случае наивная стандартная ошибка $s/\sqrt n$ занижена в $\sqrt{19}$ раз, а эффективный объём выборки $n_{\text{eff}}=n\frac{1-\varphi}{1+\varphi}$ в 19 раз меньше $n$. Последствия — в примере 8.3.

**ЦПТ для общих зависимых последовательностей** (без доказательства; гл. 26, 29). Для стационарных последовательностей с достаточно быстро убывающей зависимостью (перемешивание, мартингальные разности, $m$-зависимость) $\sqrt n(\bar X_n-\mu)\Rightarrow N(0,\sigma^2_{LR})$ с $\sigma^2_{LR}$ из Опр. 8.6. Если $\sigma^2_{LR}=0$, ЦПТ *вырождается*: разброс убывает быстрее $1/\sqrt n$. Пример такого вырождения — в динамической системе (Th. 8.12).

## ЦПТ в хаотических системах

Показатель Ляпунова на конечном времени $\lambda_n$ (Опр. 8.7) — среднее по орбите. Будет ли для него ЦПТ? Ответ зависит от системы. Сравним два отображения отрезка с одинаковой «хаотичностью».

> **Утверждение 8.11 (косая палатка).** Пусть $0<p<1$, $q=1-p$, $T_p(x)=x/p$ при $x<p$ и $T_p(x)=(x-p)/q$ при $x\ge p$; $x_0\sim U(0,1)$, $x_{t+1}=T_p(x_t)$, $s_t=\mathbf 1\{x_t\ge p\}$. Тогда
>
> - **(a)** $s_0,s_1,\dots$ — н.о.р. Bern($q$), и $x_n\sim U(0,1)$ не зависит от $(s_0,\dots,s_{n-1})$;
> - **(b)** $n\lambda_n=N_0\ln\frac1p+N_1\ln\frac1q$, где $N_1\sim\mathrm{Bin}(n,q)$, $N_0=n-N_1$. Поэтому $\mathbb E\lambda_n=\lambda=-p\ln p-q\ln q$ (энтропия Шеннона, гл. 28), $n\operatorname{Var}\lambda_n=\sigma_\lambda^2=pq\ln^2(q/p)$, и $\sqrt n(\lambda_n-\lambda)/\sigma_\lambda\Rightarrow N(0,1)$.

*Доказательство.* (a) Индукцией по $n$ докажем: для каждого слова $w\in\{0,1\}^n$ множество $I_w=\{x:(s_0,\dots,s_{n-1})=w\}$ — промежуток длины $p^{N_0(w)}q^{N_1(w)}$, и $T_p^n$ отображает его аффинно и взаимно однозначно на $[0,1)$. При $n=1$: $I_0=[0,p)$, $I_1=[p,1)$. Шаг: $I_{wa}=\{x\in I_w:T^n_px\in I_a\}$. Так как $T^n_p$ на $I_w$ аффинна и растягивает в $1/\lvert I_w\rvert$ раз, $I_{wa}$ — промежуток длины $\lvert I_w\rvert\cdot\lvert I_a\rvert$, и $T_p^{n+1}=T_p\circ T_p^n$ отображает его аффинно на $[0,1)$. Значит, $P(s=w)=\lvert I_w\rvert=p^{N_0}q^{N_1}$ — это н.о.р. Bern($q$). При условии $s=w$ точка $x_0$ равномерна на $I_w$, и её аффинный образ $x_n$ равномерен на $[0,1)$ — независимо от $w$. (b) $\lvert T_p'\rvert=1/p$ на символе 0 и $1/q$ на символе 1; дальше — моменты биномиального распределения и Th. 7.10 (или Следствие 8.1). $\blacksquare$

> **Теорема 8.12 (логистическое отображение: вырожденная ЦПТ).** Пусть $f(x)=4x(1-x)$, $x_0$ имеет распределение арксинуса, $x_t=\sin^2(\pi\theta_t)$, $\theta_t=2^t\theta_0\bmod1$, $\theta_0\sim U(0,1)$ (сопряжение с удвоением, Утв. 4.12). Обозначим $L_t=\ln\lvert\sin2\pi\theta_t\rvert$. Тогда
>
> - **(a)** $n(\lambda_n-\ln2)=L_n-L_0$ для каждой орбиты (кроме множества меры нуль);
> - **(b)** $\mathbb E\lambda_n=\ln2$ при всех $n$, и $\mathbb EL=-\ln2$;
> - **(c)** $\operatorname{Var}L=\frac{\pi^2}{12}$, $\operatorname{Cov}(L_0,L_n)=2^{-n}\frac{\pi^2}{12}$, поэтому
> $$n^2\operatorname{Var}\lambda_n=\frac{\pi^2}6\bigl(1-2^{-n}\bigr),\qquad\operatorname{sd}(\lambda_n)\approx\frac{\pi}{\sqrt6\,n};$$
> - **(d)** (без полного доказательства) $n(\lambda_n-\ln2)\Rightarrow L'-L$, где $L,L'$ — независимые копии $\ln\lvert\sin2\pi U\rvert$. Предел не нормален.

*Доказательство.* (a) $f'(x)=4-8x=4(1-2\sin^2\pi\theta)=4\cos2\pi\theta=\frac{2\sin4\pi\theta}{\sin2\pi\theta}$. Так как $\sin(4\pi\theta_t)=\sin(2\pi\cdot2\theta_t)=\sin2\pi\theta_{t+1}$ (период 1), получаем $\ln\lvert f'(x_t)\rvert=\ln2+L_{t+1}-L_t$. Сумма телескопируется: $n\lambda_n=n\ln2+L_n-L_0$.

**(b)** $\theta_n$ равномерна при любом $n$, поэтому $\mathbb EL_n=\mathbb EL_0$ и $\mathbb E\lambda_n=\ln2$. Интеграл: $I=\int_0^1\ln\lvert\sin2\pi\theta\rvert\,d\theta=\int_0^1\ln\sin\pi u\,du$ (замена $u=2\theta\bmod1$). Из $\sin\pi u=2\sin\frac{\pi u}2\cos\frac{\pi u}2$ получаем $I=\ln2+J+J$, где $J=\int_0^1\ln\sin\frac{\pi u}2\,du=\int_0^1\ln\cos\frac{\pi u}2\,du$ (замена $u\to1-u$). С другой стороны, $I=2\int_0^{1/2}\ln\sin\pi u\,du=J$ (симметрия и замена $u=v/2$). Итак, $I=\ln2+2I$, $I=-\ln2$ (интегралы сходятся: логарифмическая особенность интегрируема).

**(c)** Используем классическое разложение в ряд Фурье (сходится в $L^2(0,1)$; приводим без доказательства): $\ln\lvert2\sin\pi u\rvert=-\sum_{k\ge1}\frac{\cos2\pi ku}k$. С $u=2\theta$: $L(\theta)=-\ln2-\sum_k\frac{\cos4\pi k\theta}k$. Функции $\cos4\pi k\theta$ ортогональны на $[0,1]$, $\int\cos^2=\frac12$. По равенству Парсеваля $\operatorname{Var}L=\frac12\sum_k\frac1{k^2}=\frac{\pi^2}{12}$. Для $L_n=L(2^n\theta_0)$ ненулевой вклад в ковариацию дают только пары частот $k=2^nm$:
$$\operatorname{Cov}(L_0,L_n)=\sum_{m\ge1}\frac1{2^nm}\cdot\frac1m\cdot\frac12=\frac{2^{-n}\pi^2}{12}.$$
Тогда $n^2\operatorname{Var}\lambda_n=\operatorname{Var}(L_n-L_0)=2\operatorname{Var}L-2\operatorname{Cov}(L_0,L_n)=\frac{\pi^2}6(1-2^{-n})$.

**(d)** *Идея.* Двоичные цифры $\theta_0=0.b_1b_2\dots$ независимы; $\theta_n=0.b_{n+1}b_{n+2}\dots$ не зависит от $D_n=0.b_1\dots b_n$, а $\theta_0=D_n+2^{-n}\theta_n$ отличается от $D_n$ не более чем на $2^{-n}$. Пара $(\theta_0,\theta_n)$ становится парой независимых равномерных величин, и $L_n-L_0\Rightarrow L'-L$. Аккуратный переход к пределу для неограниченной функции $L$ требует сходимости по распределению случайных векторов (гл. 10); здесь мы проверяем (d) численно. $\blacksquare$

Проверки (`check_08_chaos.py`): квадратура даёт $\mathbb EL={{chaos:logistic.EL|.8f}}$ и $\operatorname{Var}L={{chaos:logistic.VL|.8f}}$ ($\pi^2/12={{chaos:logistic.VL_formula|.8f}}$). Ковариации $\operatorname{Cov}(L_0,L_m)$ для $m=1,\dots,4$ совпадают с $2^{-m}\pi^2/12$ (порог проверки $10^{-7}$): например, при $m=1$ {{chaos:logistic.cov_rows.0.cov_quad|.8f}} против {{chaos:logistic.cov_rows.0.cov_formula|.8f}}. Тождество (a) выполнено на всех $10^5$ точных орбитах с погрешностью не более {{chaos:logistic.id_max_err|sci}}.

**Почему два ответа.** У палатки $\ln\lvert T_p'\rvert$ — функция символа, а символы независимы: обычная ЦПТ со скоростью $1/\sqrt n$. У логистического отображения $\ln\lvert f'\rvert-\ln2=L\circ\text{сдвиг}-L$ — *кобраница*, разность функции и её сдвига вдоль орбиты. В сумме всё сокращается, кроме двух концов. Долгосрочная дисперсия (по Грину–Кубо, гл. 7) равна нулю, и ЦПТ вырождается. Практический вывод: оценка показателя Ляпунова по одной орбите длины $n$ у логистического отображения в $\sqrt n$ раз точнее, чем «положено». Наивная оценка погрешности $\hat\sigma/\sqrt n$ сильно её завысит (пример 8.4).

# 8.5 Рабочие формулы

Пусть $X_1,\dots,X_n$ н.о.р. с $\mathbb EX=\mu$, $\operatorname{Var}X=\sigma^2<\infty$, $S_n=\sum X_i$, $z_u=\Phi^{-1}(u)$.

1. **Сумма и среднее.** $P(S_n\le s)\approx\Phi\Bigl(\dfrac{s-n\mu}{\sigma\sqrt n}\Bigr)$ и $P(\bar X_n\le x)\approx\Phi\Bigl(\dfrac{\sqrt n(x-\mu)}{\sigma}\Bigr)$.
2. **Целочисленные величины (поправка на непрерывность).** $P(S_n\le k)\approx\Phi\Bigl(\dfrac{k+\frac12-n\mu}{\sigma\sqrt n}\Bigr)$, $P(S_n\ge k)\approx1-\Phi\Bigl(\dfrac{k-\frac12-n\mu}{\sigma\sqrt n}\Bigr)$.
3. **Доверительный интервал для среднего.** $\bar x\pm t_{n-1,\,1-\alpha/2}\,s/\sqrt n$ (Th. 8.6); при больших $n$ $t\approx z$.
4. **Объём выборки** для погрешности $\pm E$ с уровнем $1-\alpha$: $n\ge(z_{1-\alpha/2}\,\sigma/E)^2$. Удвоить точность — вчетверо больше данных.
5. **Доля** (Вальд): $\hat p\pm z_{1-\alpha/2}\sqrt{\hat p(1-\hat p)/n}$. Наихудшая погрешность при $n=1000$ и 95%: ${{examples:margin_1000|.4f}}$ («±3 п. п.»).
6. **Дельта-метод.** $\mathrm{SE}\bigl(g(\bar x)\bigr)\approx\lvert g'(\bar x)\rvert\,s/\sqrt n$ (Th. 8.9); стабилизация дисперсии для долей — $\arcsin\sqrt{\hat p}$ с дисперсией $\frac1{4n}$.
7. **Зависимые наблюдения.** $\bar x\pm z\,\hat\sigma_{LR}/\sqrt n$. Для AR(1) $\sigma^2_{LR}=\gamma(0)\frac{1+\varphi}{1-\varphi}$ (Th. 8.10). В общем случае — *групповые средние*: разбить ряд на $b$ последовательных групп (обычно $b=10$–$30$), $\mathrm{SE}=\mathrm{sd}(\text{средних групп})/\sqrt b$, квантиль $t_{b-1}$.
8. **Ориентиры скорости.** $D_n\le0.4748\,\rho/\sqrt n$ (Утв. 8.3). Асимметрия среднего $\gamma_1/\sqrt n$, эксцесс $\gamma_2/n$ (Утв. 8.4). Чтобы асимметрия среднего была меньше 0.2, нужно $n\ge25\gamma_1^2$.

## Границы применимости

**Табл. 8.13. Когда нормальное приближение для сумм и средних работает и что делать, если нет** (сводка теорем главы; числа — из указанных таблиц).

| Ситуация | Что гарантировано | Что ломается | Что делать |
|---|---|---|---|
| н.о.р., $\sigma^2<\infty$ | $D_n\to0$ (Следствие 8.1), $D_n\le0.4748\rho/\sqrt n$ | при большой асимметрии — медленно (табл. 8.3) | смотреть $\gamma_1$; бутстреп (гл. 17) |
| независимые, разные | Th. 8.1 при условии Линдеберга | одно слагаемое доминирует — предела нет или он не нормален (рис. 8.1) | проверять долю крупнейших вкладов |
| взвешенные суммы (регрессия) | Следствие 8.3 при $\max\lvert c\rvert/\lVert c\rVert\to0$ | точки с высоким рычагом | диагностика влияния (гл. 30) |
| $\sigma$ неизвестна | Th. 8.6 | скошенные данные: недопокрытие и несимметричные промахи (табл. 8.8) | бутстреп-$t$, преобразование, больше данных |
| функция от среднего | Th. 8.9 | $g'(\mu)=0$ — масштаб $n$ и $\chi^2$ (Следствие 8.4); сильная нелинейность при малых $n$ (табл. 8.11) | стабилизирующее преобразование |
| решётчатые величины | ЦПТ | скачки CDF $\sim1/\sqrt n$ (табл. 8.5) | поправка на непрерывность; точный бином |
| редкие события, малое $np$ | ЦПТ формально | ошибка большая (Bern(0.01) в табл. 8.5) | Пуассон (гл. 7), точные интервалы |
| бесконечная дисперсия, $1<\alpha<2$ | обобщённая ЦПТ, разброс $\sim n^{1/\alpha-1}$ | $s^2$ растёт, $t$-интервал врёт (табл. 8.10) | медиана, усечённое среднее, логарифм, теория экстремумов |
| нет среднего (Коши) | ничего | $\bar X_n$ не концентрируется (Th. 8.7) | медиана, квантили |
| слабая зависимость (ряды) | ЦПТ с $\sigma^2_{LR}$ (Th. 8.10) | наивная SE занижена в $\sqrt{(1+\varphi)/(1-\varphi)}$ раз (табл. 8.17) | групповые средние, HAC (гл. 20) |
| кобраница (хаос, разности) | вырожденная ЦПТ, скорость $1/n$ (Th. 8.12) | наивная SE *завышена* | искать телескопическую структуру |
| хвосты, $P\sim10^{-6}$ и меньше | абсолютная ошибка мала | относительная ошибка в хвосте может быть большой (табл. 8.15) | точный расчёт, большие уклонения (гл. 9) |

# 8.6 Разобранные примеры

## Пример 8.1 (канонический): сумма очков игральных костей

Бросают $n$ костей. Сумма $S_n$ имеет $\mathbb ES_n=3.5n$, $\operatorname{Var}S_n=\frac{35}{12}n$. Найдём $P(S_{10}\ge45)$ и $P(S_{100}\ge380)$ точно (свёртка в целых числах, `check_08_examples.py`) и по ЦПТ.

*Решение.* При $n=10$: $\mu=35$, $\sigma\sqrt n={{examples:dice.10.sd|.4f}}$. С поправкой на непрерывность $P(S\ge45)\approx1-\Phi\bigl((44.5-35)/{{examples:dice.10.sd|.3f}}\bigr)={{examples:dice.10.P_cc|.4f}}$. Без поправки — $1-\Phi\bigl(10/{{examples:dice.10.sd|.3f}}\bigr)={{examples:dice.10.P_nocc|.4f}}$. Точно: ${{examples:dice.10.P_exact|frac}}\approx{{examples:dice.10.P_exact|.4f}}$.

**Табл. 8.14. Сумма $n$ костей: точно против ЦПТ** (`check_08_examples.py`). Последние два столбца — расстояние Колмогорова: обычное (по всем $x$) и с поправкой на непрерывность в атомах.

| $n$ | порог | точно | ЦПТ с поправкой | ЦПТ без поправки | $D$ | $D$ с поправкой |
|---|---|---|---|---|---|---|
| 10 | $\ge45$ | {{examples:dice.10.P_exact|.5f}} | {{examples:dice.10.P_cc|.5f}} | {{examples:dice.10.P_nocc|.5f}} | {{examples:dice.10.kolm|.4f}} | {{examples:dice.10.kolm_cc_atoms|.4f}} |
| 100 | $\ge380$ | {{examples:dice.100.P_exact|.5f}} | {{examples:dice.100.P_cc|.5f}} | {{examples:dice.100.P_nocc|.5f}} | {{examples:dice.100.kolm|.4f}} | {{examples:dice.100.kolm_cc_atoms|.5f}} |

*Вывод.* Кость симметрична, поэтому асимметрийной ошибки $\sim1/\sqrt n$ нет, а эксцесс суммы точно равен $-\frac{222}{175n}$ (Утв. 8.4). Вся ошибка порядка $1/\sqrt n$ — от решётки, и поправка на непрерывность её убирает. С поправкой ошибка падает в 10 раз при росте $n$ в 10 раз: порядок $1/n$. Без поправки при $n=10$ хвостовая вероятность заметно занижена: {{examples:dice.10.P_nocc|.4f}} против {{examples:dice.10.P_exact|.4f}}.

## Пример 8.2 (реальная жизнь): рулетка, казино, опросы и accuracy модели

**Рулетка.** Европейская рулетка: ставка 1 на красное выигрывает с вероятностью $p=18/37$. Выигрыш за ставку $\pm1$, среднее $-1/37$, дисперсия $1-1/37^2$. Число выигрышей $W\sim\mathrm{Bin}(n,18/37)$, игрок в плюсе, если $W>n/2$.

**Табл. 8.15. Рулетка и казино: точный бином против ЦПТ (с поправкой на непрерывность)** (`check_08_examples.py`).

| $n$ ставок | средний выигрыш | sd выигрыша | $P(\text{в плюсе})$ точно | ЦПТ |
|---|---|---|---|---|
| 10 | {{examples:roulette.0.mean_gain|.2f}} | {{examples:roulette.0.sd_gain|.2f}} | {{examples:roulette.0.P_ahead_exact|.4f}} | {{examples:roulette.0.P_ahead_clt|.4f}} |
| 100 | {{examples:roulette.1.mean_gain|.2f}} | {{examples:roulette.1.sd_gain|.2f}} | {{examples:roulette.1.P_ahead_exact|.4f}} | {{examples:roulette.1.P_ahead_clt|.4f}} |
| 1000 | {{examples:roulette.2.mean_gain|.1f}} | {{examples:roulette.2.sd_gain|.1f}} | {{examples:roulette.2.P_ahead_exact|.4f}} | {{examples:roulette.2.P_ahead_clt|.4f}} |
| $10^4$ | {{examples:roulette.3.mean_gain|.0f}} | {{examples:roulette.3.sd_gain|.0f}} | {{examples:roulette.3.P_ahead_exact|.5f}} | {{examples:roulette.3.P_ahead_clt|.5f}} |
| $10^5$ | {{examples:roulette.4.mean_gain|.0f}} | {{examples:roulette.4.sd_gain|.0f}} | {{examples:roulette.4.P_ahead_exact|sci}} | {{examples:roulette.4.P_ahead_clt|sci}} |

Прибыль казино за $10^6$ ставок: среднее {{examples:casino.mean_profit|grp}}, sd {{examples:casino.sd_profit|.0f}}. 95%-й интервал точно $[{{examples:casino.profit_lo_exact|grp}};\ {{examples:casino.profit_hi_exact|grp}}]$, по ЦПТ $[{{examples:casino.profit_lo_clt|.1f}};\ {{examples:casino.profit_hi_clt|.1f}}]$. $P(\text{убыток})$: точно {{examples:casino.P_loss_exact|sci}}, по ЦПТ {{examples:casino.P_loss_clt|sci}}. Монте-Карло для $n=1000$ ($10^5$ игроков): {{examples:roulette_mc.p_hat|.4f}} при точном {{examples:roulette_mc.p_true|.4f}}.

*Выводы.* (1) Средний проигрыш растёт как $n$, а разброс — как $\sqrt n$. Поэтому за вечер ($n\sim100$) игрок в плюсе с вероятностью около трети, а за «карьеру» ($n\sim10^5$) — практически никогда. Казино же почти детерминированно зарабатывает $n/37$. Это ЦПТ плюс закон больших чисел (гл. 9). (2) Нормальное приближение отлично работает в центре. Но вероятность $10^{-161}$ ЦПТ даёт лишь по порядку: в таком далёком хвосте сравнивать надо *отношение*, а не разность. Это область теории больших уклонений (гл. 9).

**Опросы и accuracy.** Интервал Вальда $\hat p\pm1.96\sqrt{\hat p(1-\hat p)/n}$ — прямое следствие Th. 8.6 для индикаторов. Его *точное* покрытие считается суммированием по всем $k=0..n$.

**Табл. 8.16. Точное покрытие 95%-го интервала Вальда** (`check_08_examples.py`; сверка Монте-Карло для accuracy 0.99, $n=100$: {{examples:wald_mc.p_hat|.4f}} против {{examples:wald_mc.p_true|.4f}}).

| Ситуация | $p$ | $n$ | $n\min(p,1-p)$ | покрытие | $P(\hat p=1)$ |
|---|---|---|---|---|---|
| опрос | 0.5 | 1000 | {{examples:wald.0.np_min|.0f}} | {{examples:wald.0.coverage|.4f}} | — |
| опрос | 0.05 | 1000 | {{examples:wald.2.np_min|.0f}} | {{examples:wald.2.coverage|.4f}} | — |
| опрос | 0.01 | 1000 | {{examples:wald.3.np_min|.0f}} | {{examples:wald.3.coverage|.4f}} | — |
| опрос | 0.5 | 100 | {{examples:wald.4.np_min|.0f}} | {{examples:wald.4.coverage|.4f}} | — |
| accuracy модели | 0.9 | 100 | {{examples:wald.5.np_min|.0f}} | {{examples:wald.5.coverage|.4f}} | {{examples:wald.5.P_phat_1|sci}} |
| accuracy модели | 0.97 | 100 | {{examples:wald.6.np_min|.0f}} | {{examples:wald.6.coverage|.4f}} | {{examples:wald.6.P_phat_1|.4f}} |
| accuracy модели | 0.99 | 100 | {{examples:wald.7.np_min|.0f}} | {{examples:wald.7.coverage|.4f}} | {{examples:wald.7.P_phat_1|.4f}} |
| accuracy модели | 0.99 | 500 | {{examples:wald.8.np_min|.0f}} | {{examples:wald.8.coverage|.4f}} | {{examples:wald.8.P_phat_1|.4f}} |
| accuracy модели | 0.99 | 2000 | {{examples:wald.9.np_min|.0f}} | {{examples:wald.9.coverage|.4f}} | {{examples:wald.9.P_phat_1|sci}} |

*Выводы.* Для опросов с долями около половины интервал Вальда честен. Для хорошей модели на маленьком тестовом наборе — катастрофа. При accuracy 0.99 и 100 примерах модель с вероятностью {{examples:wald.7.P_phat_1|.2f}} не ошибается ни разу. Тогда $\hat p=1$, интервал вырождается в точку $[1,1]$ и истины не содержит. Реальное покрытие «95%-го» интервала — {{examples:wald.7.coverage|.2f}}. Правило: нужно $n\min(p,1-p)\gtrsim10$–$20$, а лучше сразу использовать интервал Уилсона или Клоппера–Пирсона (гл. 13).

![](figures/fig08_examples.png)

*Рис. 8.8.* Слева: точное распределение суммы 100 костей и нормальная плотность. В центре: вероятность игроку быть в плюсе — точно и по ЦПТ (кривые неразличимы). Справа: точное покрытие интервала Вальда для accuracy модели (пунктир — номинал 0.95). Данные: `check_08_examples.py`.

## Пример 8.3 (временные ряды): доверительный интервал для среднего AR(1)

Ряд $X_t=\varphi X_{t-1}+\varepsilon_t$ с *асимметричными* шумами $\varepsilon=\mathrm{Exp}(1)-1$ ($\sigma_\varepsilon^2=1$), прогрев 600 шагов. Истинное среднее 0. Сравним три 95%-х интервала: наивный $t$-интервал (как для независимых данных), интервал с известной долгосрочной дисперсией («оракул») и групповые средние ($b=20$ групп). На каждую ячейку — $10^4$ рядов.

**Табл. 8.17. Среднее AR(1): дисперсия и покрытие** (`check_08_examples.py`).

| $\varphi$ | $n$ | $n\operatorname{Var}\bar X$ (МК) | точная формула Th. 8.10 | $\sigma^2_{LR}$ | $n_{\text{eff}}$ | наивный | групповые средние | оракул |
|---|---|---|---|---|---|---|---|---|
| 0 | 1000 | {{examples:ar1.1.nvar_mc|.3f}} | {{examples:ar1.1.nvar_formula|.3f}} | {{examples:ar1.1.lrv|.0f}} | {{examples:ar1.1.n_eff|.0f}} | {{examples:ar1.1.cov_naive|.4f}} | {{examples:ar1.1.cov_batch|.4f}} | {{examples:ar1.1.cov_oracle.p_hat|.4f}} |
| 0.5 | 200 | {{examples:ar1.2.nvar_mc|.3f}} | {{examples:ar1.2.nvar_formula|.3f}} | {{examples:ar1.2.lrv|.0f}} | {{examples:ar1.2.n_eff|.1f}} | {{examples:ar1.2.cov_naive|.4f}} | {{examples:ar1.2.cov_batch|.4f}} | {{examples:ar1.2.cov_oracle|.4f}} |
| 0.5 | 1000 | {{examples:ar1.3.nvar_mc|.3f}} | {{examples:ar1.3.nvar_formula|.3f}} | {{examples:ar1.3.lrv|.0f}} | {{examples:ar1.3.n_eff|.0f}} | {{examples:ar1.3.cov_naive|.4f}} | {{examples:ar1.3.cov_batch|.4f}} | {{examples:ar1.3.cov_oracle|.4f}} |
| 0.9 | 200 | {{examples:ar1.4.nvar_mc|.2f}} | {{examples:ar1.4.nvar_formula|.2f}} | {{examples:ar1.4.lrv|.0f}} | {{examples:ar1.4.n_eff|.1f}} | {{examples:ar1.4.cov_naive|.4f}} | {{examples:ar1.4.cov_batch|.4f}} | {{examples:ar1.4.cov_oracle|.4f}} |
| 0.9 | 1000 | {{examples:ar1.5.nvar_mc|.2f}} | {{examples:ar1.5.nvar_formula|.2f}} | {{examples:ar1.5.lrv|.0f}} | {{examples:ar1.5.n_eff|.1f}} | {{examples:ar1.5.cov_naive|.4f}} | {{examples:ar1.5.cov_batch|.4f}} | {{examples:ar1.5.cov_oracle|.4f}} |

*Выводы.* (1) Точная формула Th. 8.10 подтверждается: $z$-статистики расхождения с Монте-Карло малы (приложение). (2) При $\varphi=0.9$ наивный «95%-й» интервал накрывает истину лишь в {{examples:ar1.5.cov_naive|pct}} случаев — при любом $n$! Ошибка не исчезает с ростом данных: это неверная дисперсия, а не медленная сходимость. (3) Групповые средние почти восстанавливают номинал при $n=1000$ ({{examples:ar1.5.cov_batch|.3f}}). При $n=200$ группы по 10 точек слишком коротки по сравнению со временем корреляции ($\approx1/(1-\varphi)=10$), и покрытие {{examples:ar1.4.cov_batch|.3f}}. (4) Оракул с $\sigma^2_{LR}$ даёт почти 0.95 даже при асимметричных шумах. ЦПТ работает, нужна только правильная дисперсия.

![](figures/fig09_ar1.png)

*Рис. 8.9.* Слева: AR(1) с $\varphi=0.9$ и независимый шум той же дисперсии (иллюстрация, отдельный генератор). Медленные блуждания означают, что $n$ точек несут столько же информации о среднем, сколько $n/19$ независимых ($n_{\text{eff}}$, Опр. 8.6). Справа: покрытие трёх интервалов при $n=1000$. Данные: `check_08_examples.py`.

## Пример 8.4 (хаос): показатель Ляпунова по одной орбите

Насколько точно можно оценить показатель Ляпунова по траектории длины $n$? Сравним косую палатку $T_{0.3}$ (Утв. 8.11) и логистическое отображение (Th. 8.12). У обоих положительный показатель: $\lambda={{chaos:tent.lam|.5f}}$ и $\ln2$.

**Табл. 8.18. ЦПТ для $\lambda_n$: обычная и вырожденная** (`check_08_chaos.py`; палатка — точное распределение через Bin($n$, 0.7) и $10^4$ орбит в double длины 1000; логистическое — $10^5$ точных орбит через сопряжение с удвоением и $10^4$ орбит в double).

| Величина | Теория | Результат |
|---|---|---|
| **Палатка $p=0.3$:** $\sqrt n\,\mathrm{sd}(\lambda_n)=\sigma_\lambda$ | $\sqrt{pq}\,\lvert\ln(q/p)\rvert={{chaos:tent.sigma|.5f}}$ | точно |
| $D$ до $N(0,1)$ при $n=10,\,100,\,10^3,\,10^4$ (точно) | $\to0$ как $n^{-1/2}$ | {{chaos:tent.kolm_exact.0.kolm|.4f}}, {{chaos:tent.kolm_exact.1.kolm|.4f}}, {{chaos:tent.kolm_exact.2.kolm|.4f}}, {{chaos:tent.kolm_exact.3.kolm|.4f}} |
| double: $N_1$ против Bin(1000, 0.7), $\chi^2$ | — | $p={{chaos:tent.float_N1_chi2_p|.2f}}$ |
| double: доля пар символов «11» | $q^2={{chaos:tent.pairs_p11_theory|.2f}}$ | {{chaos:tent.pairs_p11|.4f}} ($\chi^2$ пар: $p={{chaos:tent.pairs_chi2_p|.2f}}$) |
| double: $\mathbb E\lambda_{1000}$ | {{chaos:tent.float_lam_mean_formula|.5f}} | {{chaos:tent.float_lam_mean_mc|.5f}} |
| double: $n\operatorname{Var}\lambda_{1000}$ | {{chaos:tent.sigma2|.4f}} | {{chaos:tent.float_nvar|.4f}} |
| покрытие $\lambda_n\pm1.96\hat\sigma/\sqrt n$ ($\hat\sigma$ по той же орбите) | 0.95 | {{chaos:tent.ci_coverage.p_hat|.4f}} |
| 95%-й квантиль $\lvert\lambda_{1000}-\lambda\rvert$ | | {{chaos:tent.q95_abs_dev_lam_n1000|.4f}} |
| **Логистическое:** $n\,\mathrm{sd}(\lambda_n)$, $n=10,\,100,\,1000$ | $\pi/\sqrt6={{chaos:logistic.sd_limit|.4f}}$ | {{chaos:logistic.exact_rows.0.n_sd_lam|.4f}}, {{chaos:logistic.exact_rows.1.n_sd_lam|.4f}}, {{chaos:logistic.exact_rows.2.n_sd_lam|.4f}} |
| KS: $n(\lambda_n-\ln2)$ против $L'-L$ | согласие | $p={{chaos:logistic.ks_dev_vs_ref_n10|.2f}}$ ($n=10$), ${{chaos:logistic.ks_dev_vs_ref_n1000|.2f}}$ ($n=1000$) |
| 95%-й квантиль $\lvert\lambda_{1000}-\ln2\rvert$ | | {{chaos:logistic.q95_abs_dev_lam_n1000|.5f}} |
| double: $n\,\mathrm{sd}(\lambda_n)$, $n=10,\,100,\,1000$ | {{chaos:logistic.sd_limit|.4f}} | {{chaos:logistic.float_rows.0.n_sd_lam|.4f}}, {{chaos:logistic.float_rows.1.n_sd_lam|.4f}}, {{chaos:logistic.float_rows.2.n_sd_lam|.4f}} |
| double: $n=10^4$ | {{chaos:logistic.sd_limit|.4f}} | {{chaos:logistic.float_rows.3.n_sd_lam|.2f}}; без «погибших» орбит {{chaos:logistic.float_rows.3.n_sd_lam_alive|.3f}} ({{chaos:logistic.float_rows.3.n_dead}} орбита из $10^4$ упала в 0) |

*Выводы.*

- **Палатка — обычная ЦПТ.** Символы независимы (Утв. 8.11), и это видно даже на орбитах в double: распределение $N_1$ и частоты пар согласуются с бернуллиевской моделью. Интервал $\lambda_n\pm1.96\hat\sigma/\sqrt n$ имеет верное покрытие. Гистограмма $\sqrt n(\lambda_n-\lambda)/\sigma_\lambda$ гребенчатая (рис. 8.10): $\lambda_n$ принимает лишь $n+1$ значение, как биномиальная доля.
- **Логистическое — вырожденная ЦПТ.** При $n=1000$ 95%-й квантиль отклонения $\lvert\lambda_n-\ln2\rvert$ равен {{chaos:logistic.q95_abs_dev_lam_n1000|.5f}} — на порядок меньше, чем у палатки ({{chaos:tent.q95_abs_dev_lam_n1000|.4f}}). Предел $L'-L$ симметричен, но остроконечен и с тяжёлыми хвостами — не нормален (рис. 8.10). Наивная оценка погрешности здесь *завышена*. По Th. 8.12(c) при $n=1$ $\operatorname{Var}\ln\lvert f'(x)\rvert=\frac{\pi^2}{12}$, поэтому «$\hat\sigma/\sqrt n$» $\approx\frac{\pi}{\sqrt{12n}}$, а истинное $\mathrm{sd}(\lambda_n)\approx\frac{\pi}{\sqrt6\,n}$: завышение в $\sqrt{n/2}$ раз, при $n=1000$ — в $\sqrt{500}$ раз.
- **Арифметика с плавающей точкой.** Орбиты логистического отображения в double до $n=1000$ воспроизводят точный закон, но при $n=10^4$ одна орбита из $10^4$ попала в неподвижную точку 0 (через $x=1$; в double это событие положительной вероятности). Её $\lambda_n$ стремится к $\ln4$, а не к $\ln2$, и одна такая орбита раздувает $n\,\mathrm{sd}$ до {{chaos:logistic.float_rows.3.n_sd_lam|.1f}}. Средние по траекториям хаотических систем в double надо проверять на «залипание».

![](figures/fig10_chaos.png)

*Рис. 8.10.* Слева: $\sqrt n(\lambda_n-\lambda)/\sigma_\lambda$ для косой палатки, $10^4$ орбит длины 1000; гребёнка — решётчатость $\lambda_n$ (столбцы выровнены по решётке). В центре: $n(\lambda_n-\ln2)$ для логистического отображения по точным орбитам против независимой разности $L'-L$ и нормальной плотности той же дисперсии. Справа: $\mathrm{sd}(\lambda_n)$ в логарифмическом масштабе — наклон $-1/2$ у палатки и $-1$ у логистического. Данные: `check_08_chaos.py`.

# 8.7 Типичные ошибки и заблуждения

1. **«Данные нормальны, потому что выборка большая».** ЦПТ — о средних и суммах, а не о самих наблюдениях. $10^6$ значений Exp(1) остаются экспонентой.
2. **«$n\ge30$ достаточно».** Порог зависит от асимметрии: для U(0,1) хватает $n=5$, для Exp(1) при $n=30$ SW ещё отвергает нормальность средних в {{clt_mc:by.Exp(1)@30.sw_reject|pct}} групп, для LogN(0,1) нужно $n$ порядка тысячи (табл. 8.3). Ориентир — $n\ge25\gamma_1^2$.
3. **«$t$-интервал робастен».** Для скошенных данных он недопокрывает, и промахи односторонние (табл. 8.8). Для односторонних выводов это особенно опасно.
4. **ЦПТ для хвостов.** Нормальное приближение даёт малую *абсолютную* ошибку. Для вероятностей $10^{-6}$ и меньше относительная ошибка может быть какой угодно (табл. 8.15). Для редких событий нужен точный расчёт или теория больших уклонений.
5. **Применение к данным с бесконечной дисперсией.** Средние Парето($\alpha<2$) сходятся медленнее $n^{-1/2}$, $s^2$ не стабилизируется, $t$-интервал не достигает номинала ни при каком $n$ (табл. 8.10). Средние Коши вообще не сходятся.
6. **Игнорирование зависимости.** Наивная SE для автокоррелированных данных занижена в $\sqrt{(1+\varphi)/(1-\varphi)}$ раз. При $\varphi=0.9$ «95%-й» интервал накрывает истину в {{examples:ar1.5.cov_naive|pct}} случаев, сколько данных ни собирай (табл. 8.17).
7. **Интервал Вальда для долей около 0 или 1.** При accuracy 0.99 и $n=100$ реальное покрытие {{examples:wald.7.coverage|.2f}} (табл. 8.16).
8. **Забытая поправка на непрерывность.** Для целочисленных величин без неё хвостовые вероятности смещены на величину порядка $1/\sqrt n$ (табл. 8.14).
9. **Дельта-метод в точке экстремума.** Если $g'(\mu)=0$, нормального приближения нет: масштаб $n$ и распределение $\chi^2$ (Следствие 8.4).
10. **«Нормальность средних не отвергнута — значит, всё в порядке».** SW по 200 средним не видит отклонений, которые важны для хвостов. Наоборот, по очень большому числу средних он отвергает отклонения, не важные ни для чего (гл. 7).
11. **«Оценка по траектории хаотической системы точна как $1/\sqrt n$».** Бывает и точнее (кобраница, Th. 8.12), и хуже (медленное перемешивание). Нужна долгосрочная дисперсия, а не выборочная.

# 8.8 Задачи для самостоятельного решения

Ответы проверены скриптом `check_08_problems.py`.

**Вычислительные (с ответами)**

**З1.** Бухгалтер округляет 1000 сумм до целых рублей. Ошибки округления независимы и равномерны на $[-\frac12,\frac12]$. Найдите вероятность того, что суммарная ошибка по модулю больше 10 рублей.
*Ответ:* $\sigma\sqrt n=\sqrt{1000/12}={{problems:z1.sd|.4f}}$; по ЦПТ ${{problems:z1.P_clt|.4f}}$; точно (формула обращения) ${{problems:z1.P_gp|.4f}}$; Монте-Карло ${{problems:z1.mc.p_hat|.4f}}$.

**З2.** Время работы батарейки — Exp со средним 100 ч. Батарейки ставят одну за другой. Найдите вероятность, что 40 батареек проработают в сумме больше 3500 ч. Сколько батареек нужно, чтобы эта вероятность была не меньше 0.99?
*Ответ:* точно (Gamma) {{problems:z2.P_exact|.4f}}, по ЦПТ {{problems:z2.P_clt|.4f}}. Нужно {{problems:z2.need_exact}} батареек (точно, вероятность {{problems:z2.P_need_exact|.4f}}); ЦПТ даёт {{problems:z2.need_clt}} — асимметрия суммы сдвигает ответ.

**З3.** Страховая компания продала $10^4$ полисов. Вероятность страхового случая по полису 0.01, выплата 1000. Какую премию брать с полиса, чтобы вероятность того, что выплаты превысят собранные премии, была не больше 0.01?
*Ответ:* по ЦПТ $1000\cdot(100+z_{0.99}\cdot{{problems:z3.sd|.3f}})/10^4={{problems:z3.premium_clt|.2f}}$ при $z_{0.99}={{problems:z3.z99|.4f}}$. Точно (бином): нужно выдержать {{problems:z3.c_exact}} случаев, премия {{problems:z3.premium_exact|.2f}}, вероятность разорения {{problems:z3.P_ruin_exact|.4f}}.

**З4.** Доля успехов оценена по $n=400$ испытаниям, истинное $p=0.2$. Найдите стандартную ошибку оценки шансов $\hat p/(1-\hat p)$ дельта-методом.
*Ответ:* $g'(p)=(1-p)^{-2}$, $\mathrm{SE}=\sqrt{p(1-p)/n}/(1-p)^2={{problems:z4.se_delta|.5f}}$ при шансах {{problems:z4.odds|.2f}}. Монте-Карло: sd {{problems:z4.sd_mc|.5f}}, среднее {{problems:z4.mean_mc|.4f}} (небольшое смещение вверх — выпуклость $g$).

**З5.** Ряд AR(1) с $\varphi=0.8$ и $\operatorname{Var}X_t=1$, длина 500. Найдите наивную и правильную стандартные ошибки среднего и эффективный объём выборки.
*Ответ:* наивная $1/\sqrt{500}={{problems:z5.se_naive|.4f}}$; асимптотическая $\sqrt{9/500}={{problems:z5.se_lr|.4f}}$ (точная по Th. 8.10 — {{problems:z5.se_exact|.4f}}), в {{problems:z5.ratio|.0f}} раза больше; $n_{\text{eff}}={{problems:z5.n_eff|.1f}}$.

**Концептуальные (с указаниями)**

**К1.** Почему для суммы 100 костей нормальное приближение отличное, а для суммы 100 величин Bern(0.01) — плохое, хотя $n$ одинаково? *Указание:* сравните $\rho/\sqrt n$ (табл. 8.5) и $np$; что делать при малом $np$ (гл. 7)?

**К2.** Средние 30 экспонент проверяют критерием Шапиро–Уилка по 200 средним и в половине случаев отвергают нормальность. Опровергает ли это ЦПТ? Что изменится, если проверять по 20 средним? *Указание:* ЦПТ — предельное утверждение; мощность критерия растёт с числом средних (табл. 8.3).

**К3.** Почему для логнормальных данных $t$-интервал промахивается чаще справа от $\mu$, а интервал с известной $\sigma$ — почти нет? *Указание:* связь $\bar X$ и $s$ у скошенных данных; Th. 8.6 — лишь асимптотика (табл. 8.8, рис. 8.5).

**К4.** Аналитик оценивает среднюю дневную доходность по 250 дням и строит интервал $\bar r\pm1.96s/\sqrt{250}$. Назовите две причины, по которым интервал может быть неверным, и как их проверить. *Указание:* тяжёлые хвосты (Утв. 8.8, табл. 8.10) и зависимость (Th. 8.10); QQ-график хвостов, ACF квадратов.

**К5.** Почему показатель Ляпунова логистического отображения по одной орбите оценивается точнее, чем «положено»? Приведите пример стационарного ряда, у которого $\operatorname{Var}\bar X_n$ убывает как $1/n^2$. *Указание:* Th. 8.12(a); рассмотрите $X_t=Y_{t+1}-Y_t$ для стационарного $Y$ — «передифференцированный» ряд.

**Повышенной сложности (без ответов)**

**П1.** Перенесите Th. 8.2 на неодинаково распределённые слагаемые: докажите, что $\lvert\mathbb Ef(S_n)-\mathbb Ef(Z)\rvert\le\frac{\lVert f'''\rVert}6\sum_k\bigl(\mathbb E\lvert X_k\rvert^3+\mathbb E\lvert Z\rvert^3\sigma_k^3\bigr)$. Выведите отсюда ЦПТ при условии Ляпунова с $\delta=1$ и оценку $D_n=O\bigl((\sum\mathbb E\lvert X_k\rvert^3)^{1/4}\bigr)$ через Лемму 8.2 с оптимальным $\varepsilon$.

**П2.** Пусть $(X_i,Y_i)$ — н.о.р. двумерные нормальные векторы с корреляцией $r$. Используя ЦПТ для векторов (Крамер–Волд, гл. 10) и многомерный дельта-метод, покажите, что $\sqrt n(\hat r-r)\Rightarrow N\bigl(0,(1-r^2)^2\bigr)$. Найдите стабилизирующее преобразование (ответ: $z$-преобразование Фишера $\operatorname{arth}\hat r$). Проверьте моделированием при $r=0.9$, $n=20,100,1000$.

**П3 (мини-проект).** Метод групповых средних. Докажите, что для AR(1) при фиксированном числе групп $b$ и $n\to\infty$ величина $\sqrt b\,\bar X/\mathrm{sd}(\text{групповых средних})$ сходится к $t_{b-1}$. Исследуйте моделированием покрытие при $\varphi\in\{0.5,0.9,0.99\}$, $n\in\{200,10^3,10^4\}$, $b\in\{5,10,20,50\}$. Сравните с оценкой Ньюи–Уэста (гл. 20). Где компромисс между смещением (короткие группы) и разбросом (мало групп)?

# 8.9 Вопросы для самопроверки

1. Сформулируйте ЦПТ Линдеберга. Что означает условие Линдеберга на словах и почему без него предел может быть не нормальным?
2. В доказательстве методом замены сокращаются члены нулевого, первого и второго порядков. Почему именно они, и что остаётся?
3. Почему асимметрия среднего убывает как $1/\sqrt n$, а эксцесс — как $1/n$? Что это значит для «правила 30»?
4. Чему равна константа в неравенстве Берри–Эссеена и почему её нельзя сделать меньше $0.4097$?
5. Почему симметричная решётчатая величина Bern(0.5) сходится к нормальному закону по Колмогорову медленнее, чем скошенная Exp(1)? Как это лечится?
6. Что утверждает лемма Слуцкого и зачем она нужна для $t$-интервала и дельта-метода?
7. Почему $t$-интервал для скошенных данных промахивается несимметрично?
8. Почему среднее выборки из распределения Коши не сходится, и что происходит с ЦПТ при $1<\alpha<2$?
9. Что такое долгосрочная дисперсия? Во сколько раз наивная SE ошибается для AR(1) с $\varphi=0.9$?
10. Чем отличаются ЦПТ для показателя Ляпунова косой палатки и логистического отображения? Что такое кобраница?

# 8.10 Что дальше

- **Гл. 9 (ЗБЧ)** — закон больших чисел: $s^2\xrightarrow{P}\sigma^2$ без четвёртого момента (завершение Th. 8.6), усиленный закон, большие уклонения (хвосты из примера 8.2).
- **Гл. 10** — многомерное нормальное распределение, сходимость векторов, приём Крамера–Волда (завершение Th. 8.12(d), задача П2).
- **Гл. 11–13** — асимптотическая нормальность оценок и ОМП (дельта-метод для $\hat\lambda=1/\bar x$), доверительные интервалы Уилсона и Клоппера–Пирсона вместо Вальда.
- **Гл. 14–16** — $z$- и $t$-критерии, точное распределение Стьюдента для нормальных данных, проверка нормальности остатков.
- **Гл. 17** — бутстреп-$t$ для скошенных данных (табл. 8.8).
- **Гл. 19–21** — стационарность, автокорреляция, оценки долгосрочной дисперсии (HAC).
- **Гл. 26, 29** — эргодическая ЦПТ, формула Грина–Кубо, вырожденные (кобраничные) случаи.
- **Гл. 30** — асимптотика МНК как применение Следствия 8.3.

# Приложение: воспроизводимость

**Табл. 8.19. Сводка проверок главы** (собирается `render_chapter.py` из `results/*.json`).

| Показатель | Значение |
|---|---|
| теория: ступенька, Тейлор, Th. 8.2, Линдеберг, кумулянты (`check_08_theory.py`) | {{theory:total_checked|grp}}, нарушений {{theory:total_violations}} |
| Берри–Эссеен, Эджворт (`check_08_rates.py`) | {{rates:total_checked|grp}}, нарушений {{rates:total_violations}} |
| ЦПТ Монте-Карло против точного $D_n$ (`check_08_clt_mc.py`) | {{clt_mc:total_checked}}, нарушений {{clt_mc:total_violations}} |
| симметризация Леви, Коши, Парето (`check_08_heavy.py`) | {{heavy:total_checked}}, нарушений {{heavy:total_violations}} |
| дельта-метод (`check_08_delta.py`) | {{delta:total_checked}}, нарушений {{delta:total_violations}} |
| примеры (`check_08_examples.py`) | {{examples:total_checked}}, нарушений {{examples:total_violations}} |
| хаос: $\mathbb EL$, $\operatorname{Var}L$, ковариации, телескопирование (`check_08_chaos.py`) | {{chaos:total_checked}}, нарушений {{chaos:total_violations}} |
| ответы к задачам (`check_08_problems.py`) | {{problems:total_checked}}, нарушений {{problems:total_violations}} |
| сверки «частота против точной вероятности» (MC) | {{summary:n_mc_checks}} |
| из них точное значение вне 95% CI | {{summary:n_not_covered}} (ожидаемо ≈ {{summary:expected_not_covered|.1f}}) |
| $P(\text{столько или больше промахов})$ при верных моделях | {{summary:pvalue_excess_misses|.2f}} |
| $z$-сверки моментов и средних | {{summary:n_z_checks}}, из них $\lvert z\rvert>1.96$: {{summary:n_z_outside}} (ожидаемо ≈ {{summary:expected_z_outside|.1f}}) |
| максимальный $\lvert z\rvert$ | {{summary:max_abs_z_moments|.2f}} |

Все промахи перечислены в `results/summary.json`. Оба промаха MC-сверок — покрытие интервала с известной $\sigma$ для нормальных данных ($n=10$ и $n=30$, $z={{coverage:by.N(0,1)@10.check_known_sigma.z|.2f}}$ и ${{coverage:by.N(0,1)@30.check_known_sigma.z|.2f}}$); их число согласуется со случайностью ($p={{summary:pvalue_excess_misses|.2f}}$). Единственный $\lvert z\rvert>1.96$ — эксцесс средних двух экспонент ($\lvert z\rvert={{summary:max_abs_z_moments|.2f}}$). Сиды не подбирались.

Окружение: Python {{theory:_env.python}}, numpy {{theory:_env.numpy}}, scipy {{theory:_env.scipy}}, matplotlib {{theory:_env.matplotlib}}; seed {{theory:_env.seed}}. Запуск: `python scripts/run_all.py` (см. `README.md`).
