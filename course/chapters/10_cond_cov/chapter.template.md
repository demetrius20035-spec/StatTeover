---
title: "Глава 10. Условные распределения и ковариация"
subtitle: "Линейная зависимость против причинной: что измеряет корреляция и чего она не измеряет"
lang: ru
---

> **Как читать эту главу.** Как и в гл. 1–9, каждое число в тексте, таблицах и подписях получено скриптом из `scripts/` и подставлено автоматически: `scripts/render_chapter.py` берёт значения из `results/*.json`. Где возможно, величины вычислены *точно* — дробями (`fractions.Fraction`) для дискретных распределений и моментов, численным интегрированием для нормальных ортантов. Монте-Карло используется там, где точной формулы нет, и всегда со стандартной ошибкой. Утверждения, приведённые без доказательства, помечены явно.

# 10.1 Цели обучения и пререквизиты

После этой главы вы сможете:

- вычислять условные распределения, условное среднее $\mathbb E[Y\mid X]$ и условную дисперсию; доказывать формулы полного математического ожидания, полной дисперсии и полной ковариации;
- доказывать, что $\mathbb E[Y\mid X]$ — наилучший прогноз в среднеквадратичном, а прямая $a+bX$ — наилучший *линейный*; измерять разрыв между ними через $\rho^2\le\eta^2$;
- различать независимость, некоррелированность и линейную зависимость; строить контрпримеры (в том числе с нормальными маргиналями и для детерминированного хаоса);
- работать с многомерным нормальным распределением: линейные преобразования, условные распределения, ранговые корреляции Спирмена и Кендалла, частная корреляция, преобразование Фишера;
- объяснять, почему корреляция не означает причинность: смешивающий фактор, коллайдер (парадокс Берксона), парадокс Симпсона, регрессия к среднему, ложная регрессия случайных блужданий;
- выбирать меру зависимости под задачу (Пирсон, Спирмен, Кендалл, $\eta^2$, дистанционная корреляция) и понимать, когда тест Пирсона теряет уровень.

**Пререквизиты:** гл. 2 — условная вероятность, независимость, формула полной вероятности; гл. 4 — плотность, функция распределения, $F_X(X)\sim U(0,1)$ для непрерывной $X$; гл. 5 — свойства математического ожидания и дисперсии (Th. 5.2, Th. 5.4), неравенства (Th. 5.5: (c) Йенсен, (d) Коши–Буняковский), независимые произведения (Th. 5.6), дисперсия суммы (Th. 5.7), моменты меры арксинуса (Утв. 5.11); гл. 7 — нормальное распределение и его замкнутость (Th. 7.4), логистическое отображение (Утв. 7.16); гл. 8 — ЦПТ, дельта-метод (Th. 8.9), задача П2 гл. 8; гл. 9 — ЗБЧ Хинчина (Th. 9.3), непрерывные отображения (Th. 9.8).

# 10.2 Мотивация

Почти любой вопрос анализа данных устроен как «как $Y$ зависит от $X$?». Сколько в среднем потратит клиент с данным доходом? Насколько вырастет давление при росте дозы? Поможет ли признак модели? Ответы на эти вопросы — объекты разной природы:

1. **Условное распределение** $Y\mid X=x$ — полный ответ: всё, что $X$ говорит об $Y$.
2. **Условное среднее** $m(x)=\mathbb E[Y\mid X=x]$ — лучший прогноз (Th. 10.3). Оно может быть любой функцией $x$.
3. **Ковариация и корреляция** — одно число, которое видит только *линейную* часть $m(x)$.
4. **Причинный эффект** $\frac{d}{dx}\mathbb E[Y\mid do(X=x)]$ — что будет, если *изменить* $X$. Его нельзя получить из распределения $(X,Y)$ без модели.

Рис. 10.1 показывает, насколько эти объекты расходятся. У параболы и окружности корреляция Пирсона равна нулю, хотя $Y$ почти однозначно определяется $X$. Для экспоненты $r\approx{{dependence:gallery.exp.pearson.avg|.2f}}$, хотя зависимость строго монотонна и ранговые корреляции равны 1. Один выброс в независимых данных даёт $r\approx{{dependence:gallery.outlier.pearson.avg|.2f}}$. В логистическом отображении $Y=4X(1-X)$ — детерминированный хаос — корреляция равна нулю *точно* (Утв. 10.6(c)), а $\eta^2=1$.

![](figures/fig01_gallery.png)

*Рис. 10.1.* Восемь пар $(X,Y)$ и четыре меры зависимости: $r$ — Пирсон, $r_S$ — Спирмен, $\eta^2$ — доля дисперсии, объяснённая $\mathbb E[Y\mid X]$ (Опр. 10.6), dCor — дистанционная корреляция (Опр. 10.10). Средние по 200 выборкам $n=500$, точки — одна выборка $n=1000$ (`check_10_dependence.py`, `plot_10_figures.py`). Для экспоненты ось $Y$ логарифмическая.

Вторая половина главы — о том, почему даже идеально измеренная корреляция не отвечает на вопрос «что будет, если вмешаться». Открытая операция на почках лучше чрескожной *в каждой* группе пациентов, но хуже в сумме (пример 10.2). Наивный наклон регрессии может иметь *противоположный* знак истинному эффекту (Утв. 10.14). Отбор пациентов в больницу создаёт отрицательную связь между независимыми болезнями (Утв. 10.15). Два независимых случайных блуждания «значимо» коррелируют в {{causal:spurious.rows.3.reject_rw|pct}} случаев при $n=5000$ (пример 10.4).

# 10.3 Определения

Везде ниже $(X,Y)$ — случайный вектор на одном вероятностном пространстве. В дискретном случае $p(x,y)=P(X=x,Y=y)$, в непрерывном $f(x,y)$ — совместная плотность.

> **Определение 10.1 (совместное и маргинальные распределения).** *Совместное распределение* $(X,Y)$ — это вероятности $P((X,Y)\in B)$ для борелевских $B\subset\mathbb R^2$. *Маргинальные* распределения — распределения $X$ и $Y$ по отдельности:
> $$p_X(x)=\sum_y p(x,y),\qquad f_X(x)=\int_{-\infty}^{\infty}f(x,y)\,dy .$$

> **Определение 10.2 (условное распределение).** Если $p_X(x)>0$, то $P(Y=y\mid X=x)=p(x,y)/p_X(x)$. В непрерывном случае при $f_X(x)>0$ *условная плотность* равна
> $$f_{Y\mid X}(y\mid x)=\frac{f(x,y)}{f_X(x)} .$$
> При $f_X(x)>0$ это плотность по $y$: она неотрицательна и интегрируется в 1 по определению маргинали.

Событие $\{X=x\}$ для непрерывной $X$ имеет вероятность ноль, поэтому определение 10.2 — соглашение, а не формула Байеса. Оно согласовано с пределом $P(Y\le y\mid x<X\le x+h)$ при $h\to0$ в точках непрерывности $f$. Меняя способ стягивания события к нулевой мере, можно получить другой ответ (парадокс Бореля). Поэтому условное распределение всегда привязано к *величине* $X$, по которой условливаем.

> **Определение 10.3 (условное математическое ожидание).** Пусть $\mathbb E\lvert Y\rvert<\infty$. *Функция регрессии* — это
> $$m(x)=\mathbb E[Y\mid X=x]=\sum_y y\,P(Y=y\mid X=x)\quad\text{или}\quad\int y\,f_{Y\mid X}(y\mid x)\,dy .$$
> *Условное математическое ожидание* $\mathbb E[Y\mid X]=m(X)$ — это **случайная величина**, функция от $X$.

В общей теории $\mathbb E[Y\mid X]$ определяют как функцию $m(X)$, для которой $\mathbb E[(Y-m(X))h(X)]=0$ при всех ограниченных $h$. Th. 10.3 показывает, что наше $m$ этим свойством обладает. Существование и единственность в общем случае (теорема Радона–Никодима) приводим без доказательства.

> **Определение 10.4 (условная дисперсия и ковариация).** $\operatorname{Var}(Y\mid X)=\mathbb E\bigl[(Y-m(X))^2\mid X\bigr]$. Аналогично
> $$\operatorname{Cov}(X,Y\mid Z)=\mathbb E\bigl[(X-\mathbb E[X\mid Z])(Y-\mathbb E[Y\mid Z])\bigm| Z\bigr].$$

> **Определение 10.5 (ковариация, корреляция, ковариационная матрица).** При $\mathbb EX^2,\mathbb EY^2<\infty$:
> $$\operatorname{Cov}(X,Y)=\mathbb E[(X-\mathbb EX)(Y-\mathbb EY)],\qquad \rho_{XY}=\frac{\operatorname{Cov}(X,Y)}{\sqrt{\operatorname{Var}X\operatorname{Var}Y}} .$$
> Для вектора $\mathbf X=(X_1,\dots,X_d)^\top$ с $\boldsymbol\mu=\mathbb E\mathbf X$ ковариационная матрица — $\Sigma=\mathbb E[(\mathbf X-\boldsymbol\mu)(\mathbf X-\boldsymbol\mu)^\top]$, $\Sigma_{jk}=\operatorname{Cov}(X_j,X_k)$. По выборке $(X_i,Y_i)$, $i\le n$:
> $$S_{XY}=\frac1{n-1}\sum_{i=1}^n(X_i-\bar X)(Y_i-\bar Y),\qquad r=\frac{S_{XY}}{S_XS_Y} .$$

> **Определение 10.6 (корреляционное отношение).** При $0<\operatorname{Var}Y<\infty$
> $$\eta^2_{Y\mid X}=\frac{\operatorname{Var}\mathbb E[Y\mid X]}{\operatorname{Var}Y}$$
> — доля дисперсии $Y$, объяснённая наилучшим (не обязательно линейным) прогнозом по $X$. В отличие от $\rho$, оно несимметрично: $\eta^2_{Y\mid X}\ne\eta^2_{X\mid Y}$ в общем случае.

> **Определение 10.7 (многомерное нормальное распределение).** Вектор $\mathbf X\in\mathbb R^d$ — *нормальный* $N(\boldsymbol\mu,\Sigma)$, если $\mathbf X=\boldsymbol\mu+A\mathbf Z$, где $\mathbf Z=(Z_1,\dots,Z_k)^\top$ — независимые $N(0,1)$, $A$ — матрица $d\times k$ и $\Sigma=AA^\top$.

> **Определение 10.8 (ранговые корреляции).** Пусть $F_X,F_Y$ непрерывны, $(X',Y')$ — независимая копия $(X,Y)$.
> - *Спирмен:* $\rho_S=\operatorname{corr}\bigl(F_X(X),F_Y(Y)\bigr)$. Выборочная версия $r_S$ — коэффициент Пирсона для рангов.
> - *Кендалл:* $\tau=P\bigl((X-X')(Y-Y')>0\bigr)-P\bigl((X-X')(Y-Y')<0\bigr)$, то есть разность вероятностей согласованной и несогласованной пары. Выборочная версия $\hat\tau$ — та же разность долей по всем $\binom n2$ парам.

> **Определение 10.9 (частная корреляция).** Пусть $e_X=X-\hat X(Z)$ и $e_Y=Y-\hat Y(Z)$ — остатки наилучших линейных прогнозов по $Z$ (Th. 10.7). Тогда $\rho_{XY\cdot Z}=\operatorname{corr}(e_X,e_Y)$.

> **Определение 10.10 (дистанционная корреляция, выборочная).** Пусть $a_{kl}=\lvert X_k-X_l\rvert$, и $A_{kl}=a_{kl}-\bar a_{k\cdot}-\bar a_{\cdot l}+\bar a_{\cdot\cdot}$ — дважды центрированная матрица; так же из $Y$ строится $B_{kl}$. Положим $\mathrm{dCov}^2=\frac1{n^2}\sum_{k,l}A_{kl}B_{kl}$. Тогда
> $$\mathrm{dCor}^2=\frac{\mathrm{dCov}^2(X,Y)}{\sqrt{\mathrm{dCov}^2(X,X)\,\mathrm{dCov}^2(Y,Y)}} .$$

Популяционная дистанционная корреляция равна нулю тогда и только тогда, когда $X$ и $Y$ независимы (Székely, Rizzo, Bakirov, 2007). Это свойство приводим без доказательства (см. задачу П2); численная проверка уровня теста — табл. 10.11.

> **Определение 10.11 (линейная структурная модель и вмешательство).** *Структурная причинная модель* (SCM) — система уравнений, каждое из которых задаёт переменную через её «причины» и независимый шум, например
> $$Z=U_Z,\qquad X=aZ+U_X,\qquad Y=\beta X+cZ+U_Y .$$
> *Вмешательство* $do(X=x)$ заменяет уравнение для $X$ на $X=x$ и оставляет остальные уравнения и шумы без изменений. *Причинный эффект* $X$ на $Y$ — это $\frac{d}{dx}\mathbb E[Y\mid do(X=x)]$.

Граф модели рисуют стрелками «причина → следствие»: $Z\to X$, $Z\to Y$, $X\to Y$. Переменная $Z$, влияющая на обе, называется *смешивающим фактором* (confounder). Переменная $C$ с $X\to C\leftarrow Y$ — *коллайдер*.

# 10.4 Теоремы и доказательства

Доказательства ведём для дискретного случая и случая совместной плотности; суммы и интегралы меняются местами по теореме Фубини, которая применима при $\mathbb E\lvert Y\rvert<\infty$.

> **Лемма 10.1 (свойства условного среднего).** Пусть $\mathbb E\lvert Y\rvert,\mathbb E\lvert Y_2\rvert<\infty$, $g$ — функция с $\mathbb E\lvert g(X)Y\rvert<\infty$. Тогда:
> **(a)** $\mathbb E[\alpha Y+\beta Y_2\mid X]=\alpha\mathbb E[Y\mid X]+\beta\mathbb E[Y_2\mid X]$;
> **(b)** $\mathbb E[g(X)Y\mid X]=g(X)\,\mathbb E[Y\mid X]$ («известное выносится»);
> **(c)** если $X$ и $Y$ независимы, то $\mathbb E[Y\mid X]=\mathbb EY$.

*Доказательство.* **(a)** При фиксированном $x$ условное среднее — интеграл по условному распределению $Y\mid X=x$ (Опр. 10.2). Интеграл линеен. **(b)** При $X=x$ множитель $g(x)$ — число: $\mathbb E[g(X)Y\mid X=x]=\sum_y g(x)y\,P(Y=y\mid X=x)=g(x)m(x)$. С плотностью рассуждение то же. **(c)** При независимости $p(x,y)=p_X(x)p_Y(y)$ и $f(x,y)=f_X(x)f_Y(y)$, поэтому условное распределение совпадает с маргинальным. $\blacksquare$

> **Теорема 10.2 (формула полного математического ожидания).** Если $\mathbb E\lvert Y\rvert<\infty$, то $\mathbb E\bigl[\mathbb E[Y\mid X]\bigr]=\mathbb EY$.

*Доказательство.* В дискретном случае
$$\mathbb E\,m(X)=\sum_xp_X(x)\sum_yy\,\frac{p(x,y)}{p_X(x)}=\sum_x\sum_yy\,p(x,y)=\mathbb EY .$$
Перестановка сумм законна, потому что ряд $\sum_{x,y}\lvert y\rvert p(x,y)=\mathbb E\lvert Y\rvert$ сходится. С плотностью: $\int f_X(x)\int y\,\frac{f(x,y)}{f_X(x)}\,dy\,dx=\iint y f(x,y)\,dy\,dx$ по Фубини. $\blacksquare$

Формула полной вероятности из гл. 2 — частный случай: $Y=\mathbf 1_A$.

> **Теорема 10.3 (ортогональность и наилучший прогноз).** Пусть $\mathbb EY^2<\infty$ и $m(X)=\mathbb E[Y\mid X]$. Тогда:
> **(a)** $\mathbb E\,m(X)^2\le\mathbb EY^2$;
> **(b)** $\mathbb E[(Y-m(X))h(X)]=0$ для любой $h$ с $\mathbb Eh(X)^2<\infty$;
> **(c)** для любой $g$ с $\mathbb Eg(X)^2<\infty$
> $$\mathbb E\bigl(Y-g(X)\bigr)^2=\mathbb E\bigl(Y-m(X)\bigr)^2+\mathbb E\bigl(m(X)-g(X)\bigr)^2 .$$
> Следовательно, $m(X)$ — единственный (с точностью до значений на множестве нулевой вероятности) минимизатор среднеквадратичной ошибки среди всех функций от $X$.

*Доказательство.* **(a)** При фиксированном $x$ неравенство Йенсена (Th. 5.5(c)) для выпуклой $u\mapsto u^2$ и условного распределения $Y\mid X=x$ даёт $m(x)^2\le\mathbb E[Y^2\mid X=x]$. Усредняем по $X$ и применяем Th. 10.2 к $Y^2$.

**(b)** По неравенству Коши–Буняковского (Th. 5.5(d)) $\mathbb E\lvert Yh(X)\rvert\le\sqrt{\mathbb EY^2\,\mathbb Eh(X)^2}<\infty$, и то же для $m(X)h(X)$ в силу (a). По Th. 10.2 и Лемме 10.1(b)
$$\mathbb E[Yh(X)]=\mathbb E\bigl[\mathbb E[Yh(X)\mid X]\bigr]=\mathbb E[h(X)m(X)] .$$
Вычитаем.

**(c)** Раскроем $(Y-g)^2=(Y-m)^2+2(Y-m)(m-g)+(m-g)^2$ и возьмём математическое ожидание. Среднее слагаемое равно нулю по (b) с $h=m-g$; условие $\mathbb Eh^2<\infty$ выполнено по (a). Второе слагаемое $\mathbb E(m-g)^2\ge0$, и равенство достигается только при $g(X)=m(X)$ почти наверное. $\blacksquare$

Геометрически $m(X)$ — ортогональная проекция $Y$ на пространство функций от $X$ со скалярным произведением $\langle U,V\rangle=\mathbb E[UV]$.

> **Теорема 10.4 (формула полной дисперсии).** При $\mathbb EY^2<\infty$
> $$\operatorname{Var}Y=\mathbb E\operatorname{Var}(Y\mid X)+\operatorname{Var}\mathbb E[Y\mid X] .$$
> В частности, $\eta^2_{Y\mid X}\in[0,1]$, и $\eta^2_{Y\mid X}=1-\mathbb E\operatorname{Var}(Y\mid X)/\operatorname{Var}Y$.

*Доказательство.* Применим Th. 10.3(c) с константой $g\equiv\mathbb EY$:
$$\mathbb E(Y-\mathbb EY)^2=\mathbb E(Y-m(X))^2+\mathbb E(m(X)-\mathbb EY)^2 .$$
По Th. 10.2 первое слагаемое равно $\mathbb E\bigl[\mathbb E[(Y-m(X))^2\mid X]\bigr]=\mathbb E\operatorname{Var}(Y\mid X)$. Так как $\mathbb E\,m(X)=\mathbb EY$ (Th. 10.2), второе слагаемое равно $\operatorname{Var}m(X)$. $\blacksquare$

> **Теорема 10.5 (формула полной ковариации).** При $\mathbb EX^2,\mathbb EY^2<\infty$
> $$\operatorname{Cov}(X,Y)=\mathbb E\operatorname{Cov}(X,Y\mid Z)+\operatorname{Cov}\bigl(\mathbb E[X\mid Z],\mathbb E[Y\mid Z]\bigr).$$

*Доказательство.* Поляризация: для любых $U,V$ с конечными вторыми моментами $\operatorname{Cov}(U,V)=\frac14\bigl[\operatorname{Var}(U+V)-\operatorname{Var}(U-V)\bigr]$. Это видно, если раскрыть обе дисперсии по Th. 5.7. То же тождество верно для условных моментов при фиксированном $Z=z$, потому что они — моменты условного распределения. По Лемме 10.1(a) $\mathbb E[X\pm Y\mid Z]=\mathbb E[X\mid Z]\pm\mathbb E[Y\mid Z]$. Применим Th. 10.4 к $X+Y$ и к $X-Y$ (с $Z$ в роли $X$) и вычтем:
$$4\operatorname{Cov}(X,Y)=\mathbb E\bigl[4\operatorname{Cov}(X,Y\mid Z)\bigr]+4\operatorname{Cov}\bigl(\mathbb E[X\mid Z],\mathbb E[Y\mid Z]\bigr).\qquad\blacksquare$$

Th. 10.5 — алгебраическое ядро парадокса Симпсона. Внутригрупповые ковариации могут быть отрицательными, а межгрупповая — положительной и большей по модулю (Утв. 10.16).

> **Утверждение 10.6 (свойства ковариации и корреляции).** Пусть вторые моменты конечны.
> **(a)** Ковариация билинейна, $\operatorname{Cov}(X,X)=\operatorname{Var}X$, $\operatorname{Cov}(aX+b,cY+d)=ac\operatorname{Cov}(X,Y)$; поэтому $\rho$ не меняется при $a,c>0$.
> **(b)** $\lvert\rho_{XY}\rvert\le1$. Равенство $\lvert\rho\rvert=1$ выполнено тогда и только тогда, когда $Y=\alpha+\beta X$ почти наверное, и тогда $\operatorname{sign}\beta=\operatorname{sign}\rho$.
> **(c)** Если $X,Y$ независимы, то $\rho=0$; обратное неверно. Более того, если $X$ симметрична относительно $c$ (то есть $X-c\overset{d}{=}c-X$) и $g(c+t)=g(c-t)$, то $\operatorname{Cov}(X,g(X))=0$, хотя $g(X)$ — функция от $X$.
> **(d)** Ковариационная матрица симметрична и неотрицательно определена: $\mathbf a^\top\Sigma\mathbf a=\operatorname{Var}(\mathbf a^\top\mathbf X)\ge0$.

*Доказательство.* **(a)** Линейность математического ожидания (Th. 5.2); сдвиги $b,d$ сокращаются при центрировании.

**(b)** Пусть $\operatorname{Var}X>0$ и $b^*=\operatorname{Cov}(X,Y)/\operatorname{Var}X$. Тогда по Th. 5.7 и (a)
$$0\le\operatorname{Var}(Y-b^*X)=\operatorname{Var}Y-2b^*\operatorname{Cov}(X,Y)+b^{*2}\operatorname{Var}X=\operatorname{Var}Y\,(1-\rho^2).$$
Отсюда $\rho^2\le1$. Равенство $\rho^2=1$ означает $\operatorname{Var}(Y-b^*X)=0$, то есть $Y-b^*X$ почти наверное постоянна (неравенство Чебышёва, Th. 5.5(b)). Знак $b^*$ совпадает со знаком ковариации. Обратно, если $Y=\alpha+\beta X$, то $\rho=\beta\operatorname{Var}X/(\lvert\beta\rvert\operatorname{Var}X)=\operatorname{sign}\beta$.

**(c)** Первая часть — Th. 5.6: $\mathbb E[XY]=\mathbb EX\,\mathbb EY$. Для второй части заметим, что $(X-c,\,g(X))$ и $(c-X,\,g(X))$ одинаково распределены, так как $g(X)=g(c+(X-c))=g(c-(X-c))$. Поэтому $\mathbb E[(X-c)g(X)]=-\mathbb E[(X-c)g(X)]=0$. Тогда $\operatorname{Cov}(X,g(X))=\mathbb E[(X-c)g(X)]-\mathbb E[X-c]\,\mathbb Eg(X)=0$, потому что $\mathbb E[X-c]=0$ по симметрии.

**(d)** $\mathbf a^\top\Sigma\mathbf a=\sum_{j,k}a_ja_k\operatorname{Cov}(X_j,X_k)=\operatorname{Var}\sum_ja_jX_j$ по билинейности. $\blacksquare$

Примеры к (c), проверенные точно в `check_10_theory.py`. Для $X$, равномерной на $\{-1,0,1\}$, и $Y=X^2$ ковариация равна нулю. При этом $P(Y=0)={{theory:x_sq.P_Y0|frac}}$, но $P(Y=0\mid X=0)={{theory:x_sq.P_Y0_given_X0|frac}}$. Для логистического отображения $f(x)=4x(1-x)$ и $X$ с мерой арксинуса (симметрична относительно $1/2$, Утв. 7.16) ковариация $\operatorname{Cov}(X,f(X))$ равна нулю точно — через моменты из Утв. 5.11 в дробях. Численное интегрирование даёт ${{theory:symmetric.cov_arcsine_quad|.1e}}$. Так как $f$ сохраняет меру арксинуса, соседние точки хаотической орбиты $x_{t+1}=f(x_t)$ некоррелированы, хотя $x_{t+1}$ полностью определяется $x_t$.

> **Теорема 10.7 (наилучший линейный прогноз; $\rho^2\le\eta^2$).** Пусть $0<\operatorname{Var}X,\operatorname{Var}Y<\infty$.
> **(a)** Минимум $\mathbb E(Y-a-bX)^2$ по $(a,b)$ достигается при
> $$b^*=\frac{\operatorname{Cov}(X,Y)}{\operatorname{Var}X},\qquad a^*=\mathbb EY-b^*\mathbb EX,$$
> и равен $\operatorname{Var}Y\,(1-\rho^2)$. Остаток $Y-a^*-b^*X$ имеет нулевое среднее и не коррелирует с $X$.
> **(b)** $\rho^2\le\eta^2_{Y\mid X}\le1$. Равенство $\rho^2=\eta^2$ выполнено тогда и только тогда, когда $m(x)$ линейна (почти наверное по закону $X$). Равенство $\eta^2=1$ выполнено тогда и только тогда, когда $Y=m(X)$ почти наверное.

*Доказательство.* **(a)** $\mathbb E(Y-a-bX)^2=\operatorname{Var}(Y-bX)+(\mathbb EY-a-b\mathbb EX)^2$. Второе слагаемое обнуляется выбором $a=a^*(b)$. Первое равно $\operatorname{Var}Y-2b\operatorname{Cov}(X,Y)+b^2\operatorname{Var}X$ — квадратичная функция $b$ с минимумом в $b^*$ и значением $\operatorname{Var}Y(1-\rho^2)$ (как в Утв. 10.6(b)). Некоррелированность: $\operatorname{Cov}(Y-b^*X,X)=\operatorname{Cov}(X,Y)-b^*\operatorname{Var}X=0$.

**(b)** Применим Th. 10.3(c) с $g(X)=a^*+b^*X$:
$$\operatorname{Var}Y(1-\rho^2)=\mathbb E(Y-m)^2+\mathbb E(m-g)^2\ \ge\ \mathbb E(Y-m)^2=\operatorname{Var}Y(1-\eta^2),$$
где последнее равенство — Th. 10.4. Отсюда $\rho^2\le\eta^2$. Равенство выполнено, только если $\mathbb E(m-g)^2=0$, то есть $m$ совпадает с прямой. Обратно, если $m$ линейна, то $m$ — одна из прямых, и минимум (a) равен $\mathbb E(Y-m)^2$. Наконец, $\eta^2=1$ тогда и только тогда, когда $\mathbb E\operatorname{Var}(Y\mid X)=0$, то есть $Y=m(X)$ почти наверное. $\blacksquare$

**Проверка Th. 10.2–10.7.** В `check_10_theory.py` сгенерировано {{theory:random_dists.n}} случайных совместных распределений $(X,Y,Z)$ на сетках от $2\times2\times2$ до $4\times4\times3$ с рациональными вероятностями. Все тождества проверены *точно* в дробях (табл. 10.1).

**Табл. 10.1. Точная проверка тождеств на случайных дискретных распределениях** (`check_10_theory.py`).

| Утверждение | Сколько проверок | Нарушений |
|---|---|---|
| Th. 10.2: $\mathbb E\,\mathbb E[Y\mid X]=\mathbb EY$ | {{theory:checked.tower}} | 0 |
| Th. 10.3(b): $\mathbb E[(Y-m)h(X)]=0$ для случайной $h$ | {{theory:checked.orthogonality}} | 0 |
| Th. 10.3(c): $\mathbb E(Y-g)^2\ge\mathbb E(Y-m)^2$ для случайной $g$ | {{theory:checked.best_predictor}} | 0 |
| Th. 10.4: полная дисперсия | {{theory:checked.total_variance}} | 0 |
| Th. 10.5: полная ковариация | {{theory:checked.total_covariance}} | 0 |
| Th. 10.7(a): $\min\mathbb E(Y-a-bX)^2=\operatorname{Var}Y(1-\rho^2)$ | {{theory:checked.linear_mse}} | 0 |
| Th. 10.7(b): $\rho^2\le\eta^2$ | {{theory:checked.rho2_le_eta2}} | 0 |
| Утв. 10.6(b): $\lvert\rho\rvert=1$ для $Y=\alpha+\beta X$ | {{theory:checked.rho_pm1_linear}} | 0 |

Проверок $\rho^2\le\eta^2$ меньше {{theory:random_dists.n}}: распределения, где $\operatorname{Var}X=0$ или $\operatorname{Var}Y=0$, пропускаются. Максимум $\rho^2/\eta^2$ равен {{theory:random_dists.max_rho2_over_eta2|.4f}}: равенство достигается, когда $X$ принимает два значения, — через две точки всегда проходит прямая. Всего в скрипте {{theory:total_checked|grp}} точных проверок, нарушений {{theory:total_violations}}.

![](figures/fig02_conditional.png)

*Рис. 10.2.* Слева — двумерная нормаль с $\rho=0.7$: условные распределения $Y\mid X=x$ (цветные плотности) нормальны с центром на прямой $\rho x$ и одинаковым разбросом $\sqrt{1-\rho^2}$ (Th. 10.8(d)). В центре — $Y=X^2+0.5\varepsilon$: $\mathbb E[Y\mid X]=X^2$ объясняет $\eta^2\approx{{dependence:gallery.quad.pop.eta2|.3f}}$ дисперсии, а наилучшая прямая горизонтальна ($\rho=0$). Справа — две кости, $M$ — максимум, $m$ — минимум: точное $\mathbb E[M\mid m]$ почти лежит на прямой, поэтому $\rho^2\approx\eta^2$ (пример 10.1).

> **Теорема 10.8 (многомерное нормальное распределение).** Пусть $\mathbf X\sim N(\boldsymbol\mu,\Sigma)$ (Опр. 10.7).
> **(a)** $B\mathbf X+\mathbf c\sim N(B\boldsymbol\mu+\mathbf c,\;B\Sigma B^\top)$ для любой матрицы $B$ и вектора $\mathbf c$.
> **(b)** Характеристическая функция равна $\varphi(\mathbf t)=\exp\bigl(i\mathbf t^\top\boldsymbol\mu-\tfrac12\mathbf t^\top\Sigma\mathbf t\bigr)$. Значит, закон зависит только от $(\boldsymbol\mu,\Sigma)$, а не от выбора $A$.
> **(c)** Если $\mathbf X=(\mathbf X_1,\mathbf X_2)$ и $\Sigma_{12}=\operatorname{Cov}(\mathbf X_1,\mathbf X_2)=0$, то $\mathbf X_1$ и $\mathbf X_2$ независимы.
> **(d)** Если $\Sigma_{22}$ невырождена, то
> $$\mathbf X_1\mid\mathbf X_2=\mathbf x_2\ \sim\ N\Bigl(\boldsymbol\mu_1+\Sigma_{12}\Sigma_{22}^{-1}(\mathbf x_2-\boldsymbol\mu_2),\ \ \Sigma_{11}-\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}\Bigr).$$
> Условное среднее линейно по $\mathbf x_2$, а условная ковариация от $\mathbf x_2$ не зависит.

*Доказательство.* **(a)** $B\mathbf X+\mathbf c=(B\boldsymbol\mu+\mathbf c)+(BA)\mathbf Z$ и $(BA)(BA)^\top=B\Sigma B^\top$. Это снова Опр. 10.7.

**(b)** По независимости $Z_j$ и формуле $\mathbb Ee^{isZ}=e^{-s^2/2}$ для $Z\sim N(0,1)$ (гл. 7):
$$\mathbb Ee^{i\mathbf t^\top\mathbf X}=e^{i\mathbf t^\top\boldsymbol\mu}\prod_j\mathbb Ee^{i(A^\top\mathbf t)_jZ_j}=e^{i\mathbf t^\top\boldsymbol\mu}e^{-\lvert A^\top\mathbf t\rvert^2/2},\qquad \lvert A^\top\mathbf t\rvert^2=\mathbf t^\top AA^\top\mathbf t=\mathbf t^\top\Sigma\mathbf t .$$
Характеристическая функция определяет закон однозначно (теорема единственности; приводим без доказательства, как в гл. 8).

**(c)** Выберем $A_1$, $A_2$ с $A_iA_i^\top=\Sigma_{ii}$ (например, симметричные квадратные корни) и независимые стандартные векторы $\mathbf Z^{(1)},\mathbf Z^{(2)}$. Вектор $(\boldsymbol\mu_1+A_1\mathbf Z^{(1)},\ \boldsymbol\mu_2+A_2\mathbf Z^{(2)})$ имеет вид Опр. 10.7 с блочно-диагональной матрицей, его ковариация равна $\operatorname{diag}(\Sigma_{11},\Sigma_{22})=\Sigma$. По (b) он распределён как $\mathbf X$. Его блоки — функции независимых векторов, поэтому они независимы.

**(d)** Положим $B=\Sigma_{12}\Sigma_{22}^{-1}$ и $\mathbf W=\mathbf X_1-B\mathbf X_2$. По (a) вектор $(\mathbf W,\mathbf X_2)$ нормален, и
$$\operatorname{Cov}(\mathbf W,\mathbf X_2)=\Sigma_{12}-B\Sigma_{22}=0 .$$
По (c) $\mathbf W$ не зависит от $\mathbf X_2$. Далее $\mathbb E\mathbf W=\boldsymbol\mu_1-B\boldsymbol\mu_2$ и
$$\operatorname{Var}\mathbf W=\Sigma_{11}-B\Sigma_{21}-\Sigma_{12}B^\top+B\Sigma_{22}B^\top=\Sigma_{11}-\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}.$$
Так как $\mathbf X_1=\mathbf W+B\mathbf X_2$ и $\mathbf W$ не зависит от $\mathbf X_2$, при $\mathbf X_2=\mathbf x_2$ вектор $\mathbf X_1$ распределён как $\mathbf W+B\mathbf x_2$. Формально: условная плотность $\mathbf W$ при данном $\mathbf X_2$ равна маргинальной (Лемма 10.1(c)), и замена $\mathbf w=\mathbf x_1-B\mathbf x_2$ — сдвиг. $\blacksquare$

**Следствие (двумерный случай).** Для $(X,Y)$ с параметрами $(\mu_X,\mu_Y,\sigma_X,\sigma_Y,\rho)$
$$\mathbb E[Y\mid X=x]=\mu_Y+\rho\frac{\sigma_Y}{\sigma_X}(x-\mu_X),\qquad\operatorname{Var}(Y\mid X=x)=\sigma_Y^2(1-\rho^2).$$
Функция регрессии линейна, поэтому для нормали $\eta^2=\rho^2$ (Th. 10.7(b)), и корреляция описывает зависимость полностью.

**Проверка Th. 10.8(d).** В `check_10_normal.py` взята случайная ковариационная матрица $3\times3$; $Y$ — третья координата. Сгенерировано $10^6$ векторов, и коэффициенты МНК регрессии $Y$ на $(X_1,X_2)$ сравниваются с $\Sigma_{12}\Sigma_{22}^{-1}$ (табл. 10.2). Все $\lvert z\rvert<2$; доля объяснённой дисперсии $R^2={{normal:conditional.R2_true|.4f}}$.

**Табл. 10.2. Условное распределение нормального вектора: формула Th. 10.8(d) против МНК на $10^6$ наблюдений** (`check_10_normal.py`).

| Параметр | Формула | МНК | Ст. ошибка | $z$ |
|---|---|---|---|---|
| свободный член | {{normal:conditional.beta_true.0|.4f}} | {{normal:conditional.beta_hat.0|.4f}} | {{normal:conditional.se.0|.4f}} | {{normal:conditional.a_z|.2f}} |
| коэффициент при $X_1$ | {{normal:conditional.beta_true.1|.4f}} | {{normal:conditional.beta_hat.1|.4f}} | {{normal:conditional.se.1|.4f}} | {{normal:conditional.b1_z|.2f}} |
| коэффициент при $X_2$ | {{normal:conditional.beta_true.2|.4f}} | {{normal:conditional.beta_hat.2|.4f}} | {{normal:conditional.se.2|.4f}} | {{normal:conditional.b2_z|.2f}} |
| условная дисперсия | {{normal:conditional.cvar_true|.4f}} | {{normal:conditional.cvar_hat|.4f}} | — | {{normal:conditional.cvar_z|.2f}} |

Условие «вектор *совместно* нормален» в Th. 10.8(c) нельзя заменить на «каждая координата нормальна».

> **Утверждение 10.9 (нормальные маргинали без совместной нормальности).** Пусть $X\sim N(0,1)$, $S=\pm1$ с вероятностями $1/2$ не зависит от $X$, и $Y=SX$. Тогда $Y\sim N(0,1)$, $\operatorname{Cov}(X,Y)=0$, но $X$ и $Y$ зависимы, а вектор $(X,Y)$ не нормален.

*Доказательство.* $P(Y\le y)=\frac12P(X\le y)+\frac12P(-X\le y)=\Phi(y)$ по симметрии $X$. $\operatorname{Cov}(X,Y)=\mathbb E[S]\,\mathbb E[X^2]=0$ по Th. 5.6. Зависимость: $\lvert Y\rvert=\lvert X\rvert$, поэтому $P(\lvert X\rvert>1,\lvert Y\rvert>1)=P(\lvert X\rvert>1)$, что не равно $P(\lvert X\rvert>1)^2$. Если бы $(X,Y)$ был нормален, то $X+Y$ была бы нормальной по Th. 10.8(a). Но $X+Y=0$ с вероятностью $P(S=-1)=1/2$, а нормальная величина с положительной дисперсией не имеет атомов; при нулевой дисперсии $X+Y\equiv0$, что неверно при $S=1$. $\blacksquare$

Проверка (`check_10_normal.py`, $n=10^5$, рис. 10.3 слева): $r={{normal:sign_flip.r|.4f}}$ при стандартной ошибке ${{normal:sign_flip.r_se|.4f}}$. Критерий Колмогорова для $Y$ против $N(0,1)$ даёт $p={{normal:sign_flip.ks_pvalue_Y_normal|.2f}}$. Частота $\{\lvert X\rvert>1,\lvert Y\rvert>1\}$ равна {{normal:sign_flip.both.p_hat|.4f}} против точных $P(\lvert X\rvert>1)={{normal:sign_flip.P_abs_gt1|.4f}}$; при независимости было бы {{normal:sign_flip.P_both_if_indep|.4f}}. Доля $X+Y=0$ равна {{normal:sign_flip.sum_zero.p_hat|.4f}} против $1/2$.

![](figures/fig03_normal.png)

*Рис. 10.3.* Слева — $Y=SX$ (Утв. 10.9): обе координаты $N(0,1)$, корреляция ноль, но точки лежат на двух прямых. В центре — ортантная вероятность нормали: формула Леммы 10.10 и численный расчёт `scipy`. Справа — ранговые корреляции нормали как функции $\rho$ (Th. 10.11) и средние выборочных значений по {{normal:ranks.M}} выборкам $n={{normal:ranks.n}}$.

> **Лемма 10.10 (ортантная вероятность Шеппарда).** Если $(X,Y)$ — стандартная двумерная нормаль с корреляцией $\rho\in(-1,1)$, то
> $$P(X>0,\,Y>0)=\frac14+\frac{\arcsin\rho}{2\pi}.$$

*Доказательство.* Положим $\alpha=\arccos\rho\in(0,\pi)$. По Th. 10.8(a),(b) можно считать $X=\langle\mathbf Z,\mathbf u\rangle$ и $Y=\langle\mathbf Z,\mathbf v\rangle$, где $\mathbf Z=(Z_1,Z_2)$ — стандартный нормальный вектор, $\mathbf u=(1,0)$, $\mathbf v=(\cos\alpha,\sin\alpha)$. Действительно, дисперсии равны 1, а ковариация равна $\langle\mathbf u,\mathbf v\rangle=\cos\alpha=\rho$. Плотность $\mathbf Z$ равна $\frac1{2\pi}e^{-(z_1^2+z_2^2)/2}$ и зависит только от радиуса. В полярных координатах угол $\Theta$ равномерен на $[0,2\pi)$ и не зависит от радиуса. Событие $\{\langle\mathbf Z,\mathbf u\rangle>0,\langle\mathbf Z,\mathbf v\rangle>0\}$ — пересечение двух полуплоскостей, нормали которых образуют угол $\alpha$. Это сектор раствора $\pi-\alpha$. Его вероятность равна
$$\frac{\pi-\alpha}{2\pi}=\frac12-\frac{\arccos\rho}{2\pi}=\frac12-\frac{\pi/2-\arcsin\rho}{2\pi}=\frac14+\frac{\arcsin\rho}{2\pi}.\qquad\blacksquare$$

Проверка: при $\rho\in\{-0.9,-0.5,0,0.3,0.5,0.8,0.95\}$ формула совпадает с `scipy.stats.multivariate_normal.cdf` до $10^{-5}$. Например, при $\rho=0.8$ получается {{normal:sheppard.5.formula|.6f}} против {{normal:sheppard.5.mvn_cdf|.6f}}.

> **Теорема 10.11 (ранговые корреляции нормали).** Для стандартной двумерной нормали с корреляцией $\rho$:
> **(a)** $\tau=\frac2\pi\arcsin\rho$;
> **(b)** $\rho_S=\frac6\pi\arcsin\frac\rho2$;
> **(c)** $\tau$ и $\rho_S$ (и их выборочные версии) не меняются при строго возрастающих преобразованиях $X\mapsto g(X)$, $Y\mapsto h(Y)$; коэффициент Пирсона меняется.

*Доказательство.* **(a)** Пусть $(X',Y')$ — независимая копия. Вектор $(X-X',Y-Y')$ нормален по Th. 10.8(a); дисперсии равны 2, ковариация $2\rho$, корреляция $\rho$. Совпадения имеют вероятность ноль, поэтому $\tau=2P\bigl((X-X')(Y-Y')>0\bigr)-1$. Вектор $(X-X',Y-Y')$ симметричен (распределён так же, как противоположный), поэтому по Лемме 10.10
$$P\bigl((X-X')(Y-Y')>0\bigr)=2P(X-X'>0,\,Y-Y'>0)=\frac12+\frac{\arcsin\rho}{\pi}.$$
Отсюда $\tau=\frac2\pi\arcsin\rho$.

**(b)** $\Phi(X)$ и $\Phi(Y)$ равномерны на $(0,1)$ (гл. 4), их среднее равно $1/2$, дисперсия $1/12$. Поэтому $\rho_S=12\,\mathbb E[\Phi(X)\Phi(Y)]-3$. Возьмём $X'',Y''\sim N(0,1)$, независимые между собой и от $(X,Y)$. Тогда $\Phi(X)\Phi(Y)=P(X''<X,\,Y''<Y\mid X,Y)$, и по Th. 10.2
$$\mathbb E[\Phi(X)\Phi(Y)]=P(X-X''>0,\,Y-Y''>0).$$
Вектор $(X-X'',Y-Y'')$ нормален, дисперсии равны 2, ковариация $\rho$, корреляция $\rho/2$. По Лемме 10.10 вероятность равна $\frac14+\frac{\arcsin(\rho/2)}{2\pi}$, и $\rho_S=12\bigl(\frac14+\frac{\arcsin(\rho/2)}{2\pi}\bigr)-3=\frac6\pi\arcsin\frac\rho2$.

**(c)** Для строго возрастающих $g,h$ знак $(g(X)-g(X'))(h(Y)-h(Y'))$ совпадает со знаком $(X-X')(Y-Y')$. Кроме того, $F_{g(X)}(g(X))=F_X(X)$. Ранги выборки также не меняются. Для Пирсона контрпример — $Y=e^{2X}$ ниже. $\blacksquare$

Так как $\arcsin$ почти линеен на $[-1/2,1/2]$, $\rho_S$ отличается от $\rho$ не более чем на {{normal:rank_curves.max_abs_rhoS_minus_rho|.4f}} (сетка из 201 точки, `check_10_normal.py`). $\tau$ заметно меньше по модулю. Для выборки размера $n$ среднее $r_S$ смещено: $\mathbb E r_S=\frac{6}{\pi(n+1)}\bigl[\arcsin\rho+(n-2)\arcsin\frac\rho2\bigr]$ (Moran, 1948; приводим без доказательства). Выборочное $\hat\tau$ несмещено, потому что это U-статистика.

**Табл. 10.3. Ранговые корреляции нормали: формулы Th. 10.11 против Монте-Карло** ({{normal:ranks.M}} выборок $n={{normal:ranks.n}}$; `check_10_normal.py`).

| $\rho$ | $\tau$ (формула) | $\bar{\hat\tau}$ (MC) | $\rho_S$ (формула) | $\mathbb Er_S$ (Моран) | $\bar r_S$ (MC) | $\bar r$ (MC) | sd $r$ / sd $\hat\tau$ / sd $r_S$ |
|---|---|---|---|---|---|---|---|
| {{normal:ranks.rows.0.rho}} | {{normal:ranks.rows.0.tau|.4f}} | {{normal:ranks.rows.0.tau_check.mc_mean|.4f}} | {{normal:ranks.rows.0.rho_s|.4f}} | {{normal:ranks.rows.0.rho_s_moran_n|.4f}} | {{normal:ranks.rows.0.rs_check.mc_mean|.4f}} | {{normal:ranks.rows.0.pearson_mean|.4f}} | {{normal:ranks.rows.0.sd_pearson|.3f}} / {{normal:ranks.rows.0.sd_tau|.3f}} / {{normal:ranks.rows.0.sd_rs|.3f}} |
| {{normal:ranks.rows.1.rho}} | {{normal:ranks.rows.1.tau|.4f}} | {{normal:ranks.rows.1.tau_check.mc_mean|.4f}} | {{normal:ranks.rows.1.rho_s|.4f}} | {{normal:ranks.rows.1.rho_s_moran_n|.4f}} | {{normal:ranks.rows.1.rs_check.mc_mean|.4f}} | {{normal:ranks.rows.1.pearson_mean|.4f}} | {{normal:ranks.rows.1.sd_pearson|.3f}} / {{normal:ranks.rows.1.sd_tau|.3f}} / {{normal:ranks.rows.1.sd_rs|.3f}} |
| {{normal:ranks.rows.2.rho}} | {{normal:ranks.rows.2.tau|.4f}} | {{normal:ranks.rows.2.tau_check.mc_mean|.4f}} | {{normal:ranks.rows.2.rho_s|.4f}} | {{normal:ranks.rows.2.rho_s_moran_n|.4f}} | {{normal:ranks.rows.2.rs_check.mc_mean|.4f}} | {{normal:ranks.rows.2.pearson_mean|.4f}} | {{normal:ranks.rows.2.sd_pearson|.3f}} / {{normal:ranks.rows.2.sd_tau|.3f}} / {{normal:ranks.rows.2.sd_rs|.3f}} |
| {{normal:ranks.rows.3.rho}} | {{normal:ranks.rows.3.tau|.4f}} | {{normal:ranks.rows.3.tau_check.mc_mean|.4f}} | {{normal:ranks.rows.3.rho_s|.4f}} | {{normal:ranks.rows.3.rho_s_moran_n|.4f}} | {{normal:ranks.rows.3.rs_check.mc_mean|.4f}} | {{normal:ranks.rows.3.pearson_mean|.4f}} | {{normal:ranks.rows.3.sd_pearson|.3f}} / {{normal:ranks.rows.3.sd_tau|.3f}} / {{normal:ranks.rows.3.sd_rs|.3f}} |

Средние $\hat\tau$ и $r_S$ сверены с формулами через $z$-статистики, все $\lvert z\rvert<2$ (`results/summary.json`). Для нормальных данных ранговые оценки чуть менее точны, чем $r$, особенно при большом $\rho$. Плата за устойчивость к монотонным искажениям невелика. Для $Y=e^{2X}$ (`check_10_dependence.py`) выборочные $r_S=\hat\tau=1$ ровно, а $r={{dependence:monotone.pearson|.4f}}$ при популяционном $\rho=2/\sqrt{e^4-1}={{dependence:monotone.pearson_pop|.4f}}$.

> **Теорема 10.12 (частная корреляция).** Пусть ковариационная матрица $(X,Y,Z)$ невырождена, $Z$ — скаляр, $\rho_{XY},\rho_{XZ},\rho_{YZ}$ — попарные корреляции, $P=\Sigma^{-1}$.
> **(a)** $\rho_{XY\cdot Z}=\dfrac{\rho_{XY}-\rho_{XZ}\rho_{YZ}}{\sqrt{(1-\rho_{XZ}^2)(1-\rho_{YZ}^2)}}$.
> **(b)** $\rho_{XY\cdot Z}=-\dfrac{P_{12}}{\sqrt{P_{11}P_{22}}}$.
> **(c)** Если $(X,Y,Z)$ нормален, то $\rho_{XY\cdot Z}$ — корреляция условного распределения $(X,Y)\mid Z=z$ при каждом $z$. Поэтому $\rho_{XY\cdot Z}=0$ тогда и только тогда, когда $X$ и $Y$ условно независимы при данном $Z$.

*Доказательство.* **(a)** Корреляции и остатки (с точностью до множителя) не меняются при масштабировании (Утв. 10.6(a)), поэтому считаем все дисперсии единичными. По Th. 10.7(a) $e_X=X-\rho_{XZ}Z$ и $e_Y=Y-\rho_{YZ}Z$ (с точностью до константы). Тогда
$$\operatorname{Cov}(e_X,e_Y)=\rho_{XY}-\rho_{XZ}\rho_{YZ}-\rho_{YZ}\rho_{XZ}+\rho_{XZ}\rho_{YZ}=\rho_{XY}-\rho_{XZ}\rho_{YZ},$$
а $\operatorname{Var}e_X=1-\rho_{XZ}^2$ и $\operatorname{Var}e_Y=1-\rho_{YZ}^2$ по Th. 10.7(a).

**(b)** Для корреляционной матрицы $R$ обратная равна $R^{-1}=\operatorname{adj}R/\det R$. Алгебраические дополнения: $C_{12}=-(\rho_{XY}-\rho_{XZ}\rho_{YZ})$, $C_{11}=1-\rho_{YZ}^2$, $C_{22}=1-\rho_{XZ}^2$. Подставляя, получаем (a). Для $\Sigma=DRD$ с $D=\operatorname{diag}(\sigma_j)$ имеем $P=D^{-1}R^{-1}D^{-1}$, и отношение $P_{12}/\sqrt{P_{11}P_{22}}$ не меняется.

**(c)** По Th. 10.8(d) с $\mathbf X_1=(X,Y)$ и $\mathbf X_2=Z$ условная ковариация равна $\Sigma_{11}-\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}$. Её элементы — ковариации остатков $e_X,e_Y$ (тот же расчёт, что в (a)), и от $z$ они не зависят. Условный закон нормален, поэтому нулевая условная ковариация равносильна условной независимости по Th. 10.8(c). $\blacksquare$

Проверка (табл. 10.4): для пяти случайных ковариационных матриц формула (a) совпадает с (b) до $10^{-12}$. Корреляция остатков МНК на выборке $n=2\cdot10^5$ согласуется с ними: $z$-статистики Фишера $\sqrt{n-4}\,(\operatorname{arth}\hat r-\operatorname{arth}\rho)$ все по модулю меньше 2.

**Табл. 10.4. Частная корреляция: формула, обратная матрица, корреляция остатков** (`check_10_normal.py`).

| $\rho_{XY}$ | $\rho_{XZ}$ | $\rho_{YZ}$ | $\rho_{XY\cdot Z}$ (Th. 10.12) | корреляция остатков (MC) | $z$ |
|---|---|---|---|---|---|
| {{normal:partial.0.r12|.3f}} | {{normal:partial.0.r13|.3f}} | {{normal:partial.0.r23|.3f}} | {{normal:partial.0.partial|.4f}} | {{normal:partial.0.resid_corr|.4f}} | {{normal:partial.0.fisher_z|.2f}} |
| {{normal:partial.1.r12|.3f}} | {{normal:partial.1.r13|.3f}} | {{normal:partial.1.r23|.3f}} | {{normal:partial.1.partial|.4f}} | {{normal:partial.1.resid_corr|.4f}} | {{normal:partial.1.fisher_z|.2f}} |
| {{normal:partial.2.r12|.3f}} | {{normal:partial.2.r13|.3f}} | {{normal:partial.2.r23|.3f}} | {{normal:partial.2.partial|.4f}} | {{normal:partial.2.resid_corr|.4f}} | {{normal:partial.2.fisher_z|.2f}} |
| {{normal:partial.3.r12|.3f}} | {{normal:partial.3.r13|.3f}} | {{normal:partial.3.r23|.3f}} | {{normal:partial.3.partial|.4f}} | {{normal:partial.3.resid_corr|.4f}} | {{normal:partial.3.fisher_z|.2f}} |
| {{normal:partial.4.r12|.3f}} | {{normal:partial.4.r13|.3f}} | {{normal:partial.4.r23|.3f}} | {{normal:partial.4.partial|.4f}} | {{normal:partial.4.resid_corr|.4f}} | {{normal:partial.4.fisher_z|.2f}} |

> **Утверждение 10.13 (выборочная ковариация и преобразование Фишера).** Пусть $(X_i,Y_i)$ н.о.р. и $\mathbb EX^2,\mathbb EY^2<\infty$.
> **(a)** $\mathbb ES_{XY}=\operatorname{Cov}(X,Y)$; $S_{XY}\to\operatorname{Cov}(X,Y)$ и $r\to\rho$ по вероятности (и почти наверное — по усиленному ЗБЧ Колмогорова, который приводим без доказательства). Применённое к каждой паре координат, это даёт сходимость выборочной ковариационной матрицы вектора к $\Sigma$ — многомерный ЗБЧ, обещанный в гл. 9.
> **(b)** Пусть $\mathbb EX^4,\mathbb EY^4<\infty$, и $\tilde X,\tilde Y$ — стандартизованные величины. Если $\rho=0$, то $\sqrt n\,r\xrightarrow{d}N(0,\kappa)$ с $\kappa=\mathbb E[\tilde X^2\tilde Y^2]$. При независимости $\kappa=1$.
> **(c)** Для двумерной нормали $\sqrt n(r-\rho)\xrightarrow{d}N\bigl(0,(1-\rho^2)^2\bigr)$, а для $z=\operatorname{arth}r=\frac12\ln\frac{1+r}{1-r}$
> $$\sqrt n\,(z-\operatorname{arth}\rho)\xrightarrow{d}N(0,1).$$

*Доказательство.* **(a)** Несмещённость: $\sum_i(X_i-\bar X)(Y_i-\bar Y)=\sum_iX_iY_i-n\bar X\bar Y$. Далее $\mathbb E[\bar X\bar Y]=\frac1{n^2}\sum_{i,j}\mathbb E[X_iY_j]=\frac1n\mathbb E[XY]+\frac{n-1}{n}\mathbb EX\,\mathbb EY$, так как при $i\ne j$ величины $X_i$ и $Y_j$ независимы. Поэтому $\mathbb E\sum_i(X_i-\bar X)(Y_i-\bar Y)=(n-1)\bigl(\mathbb E[XY]-\mathbb EX\,\mathbb EY\bigr)$. Сходимость: $S_{XY}=\frac n{n-1}\bigl(\overline{XY}-\bar X\bar Y\bigr)$. По Th. 9.3 $\overline{XY}\to\mathbb E[XY]$ по вероятности, так как $\mathbb E\lvert XY\rvert<\infty$ по Коши–Буняковскому. Аналогично $\bar X\to\mathbb EX$, $\bar Y\to\mathbb EY$, $S_X^2\to\operatorname{Var}X$. Для $r$ применяем Th. 9.8 к непрерывной функции $(c,v,w)\mapsto c/\sqrt{vw}$ при $v,w>0$.

**(b), (c).** Используем два факта без доказательства. Первый — многомерная ЦПТ: если $\mathbf V_i$ н.о.р. с конечной ковариацией $\Gamma$, то $\sqrt n(\bar{\mathbf V}-\mathbb E\mathbf V)\xrightarrow{d}N(0,\Gamma)$; она сводится к одномерной ЦПТ приёмом Крамера–Уолда. Второй — многомерный дельта-метод: для дифференцируемой $g$ предел $\sqrt n(g(\bar{\mathbf V})-g(\mathbb E\mathbf V))$ равен $N(0,\nabla g^\top\Gamma\nabla g)$; доказательство повторяет Th. 8.9 с формулой Тейлора по нескольким переменным.

Обе части не зависят от сдвигов и масштабов, поэтому считаем $\mathbb EX=\mathbb EY=0$ и $\operatorname{Var}X=\operatorname{Var}Y=1$. Замена выборочных средних истинными меняет $r$ на величину порядка $\bar X\bar Y=O_P(1/n)$, что не влияет на предел $\sqrt n(\cdot)$ (лемма Слуцкого, гл. 8). Итак, $r\approx g(\bar{\mathbf V})$ с $\mathbf V=(X^2,Y^2,XY)$ и $g(a,b,c)=c/\sqrt{ab}$. В точке $(1,1,\rho)$ градиент равен $\nabla g=(-\rho/2,-\rho/2,1)$.

**(b)** При $\rho=0$ градиент равен $(0,0,1)$, и предельная дисперсия равна $\operatorname{Var}(XY)=\mathbb E[X^2Y^2]=\kappa$. При независимости $\kappa=\mathbb EX^2\,\mathbb EY^2=1$.

**(c)** Для нормали запишем $Y=\rho X+\sqrt{1-\rho^2}\,W$ с $W\perp X$ и воспользуемся $\mathbb EX^4=3$. Получаем $\mathbb E[X^2Y^2]=3\rho^2+(1-\rho^2)=1+2\rho^2$ и $\mathbb E[X^3Y]=3\rho$. Отсюда $\operatorname{Var}X^2=\operatorname{Var}Y^2=2$, $\operatorname{Cov}(X^2,Y^2)=2\rho^2$, $\operatorname{Cov}(X^2,XY)=\operatorname{Cov}(Y^2,XY)=2\rho$, $\operatorname{Var}(XY)=1+\rho^2$. Тогда
$$\nabla g^\top\Gamma\nabla g=\underbrace{\tfrac{\rho^2}{4}\cdot2+\tfrac{\rho^2}{4}\cdot2+(1+\rho^2)}_{\text{диагональ}}+\underbrace{2\cdot\tfrac{\rho^2}{4}\cdot2\rho^2-2\cdot\tfrac{\rho}{2}\cdot2\rho-2\cdot\tfrac{\rho}{2}\cdot2\rho}_{\text{вне диагонали}}$$
$$=1+2\rho^2+\rho^4-4\rho^2=(1-\rho^2)^2 .$$
Наконец, $(\operatorname{arth})'(\rho)=1/(1-\rho^2)$. Одномерный дельта-метод (Th. 8.9) даёт предельную дисперсию $(1-\rho^2)^2/(1-\rho^2)^2=1$. $\blacksquare$

Часть (c) решает задачу П2 гл. 8. Дисперсия $r$ зависит от неизвестного $\rho$, а у $z$ — нет: преобразование Фишера *стабилизирует дисперсию*. Поэтому интервал $\tanh\bigl(z\pm1.96/\sqrt{n-3}\bigr)$ работает уже при малых $n$. Поправка $n-3$ вместо $n$ — уточнение второго порядка, которое мы не выводим. Часть (b) понадобится в примере 10.5: тест Пирсона проверяет $\rho=0$ *в предположении независимости*, и при зависимых, но некоррелированных данных он теряет уровень.

**Табл. 10.5. Распределение $r$ при $\rho=0.9$ для нормальных данных: прямой подход против преобразования Фишера** ({{normal:fisher.M|grp}} выборок для каждого $n$; `check_10_normal.py`).

| $n$ | sd$(\sqrt n\,r)$ | предел $1-\rho^2$ | асимметрия $r$ | асимметрия $z$ | sd$(z)\sqrt{n-3}$ | покрытие $z$-интервала | покрытие интервала Вальда |
|---|---|---|---|---|---|---|---|
| {{normal:fisher.rows.0.n}} | {{normal:fisher.rows.0.sd_sqrtn|.4f}} | {{normal:fisher.rows.0.asym_sd|.2f}} | {{normal:fisher.rows.0.skew_r|.2f}} | {{normal:fisher.rows.0.skew_z|.3f}} | {{normal:fisher.rows.0.sd_z_times_sqrt_n3|.3f}} | {{normal:fisher.rows.0.cov_fisher.p_hat|.4f}} | {{normal:fisher.rows.0.cov_wald|.4f}} |
| {{normal:fisher.rows.1.n}} | {{normal:fisher.rows.1.sd_sqrtn|.4f}} | {{normal:fisher.rows.1.asym_sd|.2f}} | {{normal:fisher.rows.1.skew_r|.2f}} | {{normal:fisher.rows.1.skew_z|.3f}} | {{normal:fisher.rows.1.sd_z_times_sqrt_n3|.3f}} | {{normal:fisher.rows.1.cov_fisher.p_hat|.4f}} | {{normal:fisher.rows.1.cov_wald|.4f}} |
| {{normal:fisher.rows.2.n}} | {{normal:fisher.rows.2.sd_sqrtn|.4f}} | {{normal:fisher.rows.2.asym_sd|.2f}} | {{normal:fisher.rows.2.skew_r|.2f}} | {{normal:fisher.rows.2.skew_z|.3f}} | {{normal:fisher.rows.2.sd_z_times_sqrt_n3|.3f}} | {{normal:fisher.rows.2.cov_fisher.p_hat|.4f}} | {{normal:fisher.rows.2.cov_wald|.4f}} |

Номинальное покрытие — 0.95. Интервал Вальда — $r\pm1.96(1-r^2)/\sqrt n$. Все три покрытия $z$-интервала накрывают 0.95 своими 95%-ми доверительными интервалами.

![](figures/fig04_fisher.png)

*Рис. 10.4.* Распределение выборочной корреляции при $\rho=0.9$ (выборки из `data/fisher_r.npz`). Слева — нормированное $r$: при $n=20$ сильная левая асимметрия ($r$ упирается в 1). Справа — после преобразования Фишера распределение близко к $N(0,1)$ уже при $n=20$.

Последние четыре утверждения — о том, почему *причинный* вывод из корреляций невозможен без модели.

> **Утверждение 10.14 (смешивающий фактор).** В модели Опр. 10.11 пусть $U_Z,U_X,U_Y$ независимы, имеют нулевые средние и единичные дисперсии. Тогда:
> **(a)** наклон наилучшей прямой $Y$ по $X$ равен $\beta+\dfrac{ca}{a^2+1}$;
> **(b)** коэффициенты наилучшего линейного прогноза $Y$ по $(X,Z)$ равны $(\beta,c)$;
> **(c)** $\mathbb E[Y\mid do(X=x)]=\beta x$, то есть причинный эффект равен $\beta$.

*Доказательство.* **(a)** $\operatorname{Var}X=a^2+1$ и $\operatorname{Cov}(X,Y)=\beta\operatorname{Var}X+c\operatorname{Cov}(Z,X)=\beta(a^2+1)+ca$. Делим по Th. 10.7(a). **(b)** Остаток $Y-\beta X-cZ=U_Y$ не коррелирует с $X=aU_Z+U_X$ и с $Z=U_Z$. Это и есть условие ортогональности (нормальные уравнения) для прогноза по $(X,Z)$. Решение единственно, так как $\det\operatorname{Cov}(X,Z)=(a^2+1)\cdot1-a^2=1\ne0$. **(c)** После вмешательства $Y=\beta x+cZ+U_Y$ с прежними $Z,U_Y$; математическое ожидание равно $\beta x$. $\blacksquare$

При $a=1$, $c=2$ смещение наивного наклона равно $ca/(a^2+1)=1$. Если истинный эффект $\beta=-1/2$, наивный наклон равен $+1/2$, а корреляция $X$ и $Y$ положительна (${{causal:confounder.1.corr|.3f}}$), хотя увеличение $X$ *уменьшает* $Y$. Табл. 10.6 и рис. 10.5 — проверка на 2000 выборках по $n=1000$.

**Табл. 10.6. Смешивающий фактор: наивная и скорректированная регрессии** (`check_10_causal.py`; $a=1$, $c=2$).

| Истинный $\beta$ | $\rho_{XY}$ (точно) | наклон $Y$ на $X$: формула / MC | коэффициент при $X$ в регрессии на $(X,Z)$: MC | эффект $do(X)$ (MC) |
|---|---|---|---|---|
| {{causal:confounder.0.beta|frac}} | {{causal:confounder.0.corr|.3f}} | {{causal:confounder.0.exact.naive_slope|frac}} / {{causal:confounder.0.naive.mc_mean|.4f}} ± {{causal:confounder.0.naive.mc_mean_se|.4f}} | {{causal:confounder.0.adjusted.mc_mean|.4f}} ± {{causal:confounder.0.adjusted.mc_mean_se|.4f}} | {{causal:confounder.0.do_effect|.3f}} |
| {{causal:confounder.1.beta|frac}} | {{causal:confounder.1.corr|.3f}} | {{causal:confounder.1.exact.naive_slope|frac}} / {{causal:confounder.1.naive.mc_mean|.4f}} ± {{causal:confounder.1.naive.mc_mean_se|.4f}} | {{causal:confounder.1.adjusted.mc_mean|.4f}} ± {{causal:confounder.1.adjusted.mc_mean_se|.4f}} | {{causal:confounder.1.do_effect|.3f}} |

После «± » указана стандартная ошибка среднего по 2000 повторам. Разброс оценки в одной выборке: sd наивного наклона {{causal:confounder.0.sd_naive|.4f}}, скорректированного {{causal:confounder.0.sd_adj|.4f}}. Эффект $do(X)$ вычислен вмешательством в генератор (одни и те же $Z,U_Y$ при $x=1$ и $x=0$) и равен $\beta$ точно.

> **Утверждение 10.15 (коллайдер и парадокс Берксона).** **(a)** Пусть $X,Y\sim N(0,1)$ независимы и $C=X+Y+\varepsilon$, $\varepsilon\sim N(0,1)$. Тогда $\rho_{XY}=0$, но $\rho_{XY\cdot C}=-1/2$, и при каждом $c$ условная корреляция $(X,Y)\mid C=c$ равна $-1/2$.
> **(b)** Пусть события («болезни») $A$ и $B$ независимы, $P(A)=p$, $P(B)=q$, и в больницу попадают при $H=A\cup B$. Тогда $P(A\mid H,B)=p$, $P(A\mid H,\bar B)=1$, а условная ковариация индикаторов при $H$ отрицательна.

*Доказательство.* **(a)** $\operatorname{Var}C=3$, $\operatorname{Cov}(X,C)=\operatorname{Cov}(Y,C)=1$, поэтому $\rho_{XC}=\rho_{YC}=1/\sqrt3$. По Th. 10.12(a)
$$\rho_{XY\cdot C}=\frac{0-1/3}{1-1/3}=-\frac12 .$$
Условная корреляция — Th. 10.12(c). **(b)** $P(A\mid H,B)=P(A\cap B)/P(B)=p$, так как $B\subset H$. $P(A\mid H,\bar B)=P(A\cap\bar B)/P(A\cap\bar B)=1$, так как на $\bar B$ событие $H$ совпадает с $A$. Итак, $P(A\mid H,B)<P(A\mid H,\bar B)$ при $p<1$, что означает отрицательную условную связь. Ковариацию вычисляем явно ниже. $\blacksquare$

Числа (`check_10_causal.py`). **(a)** На выборке $n={{causal:collider.n|grp}}$ корреляция остатков после регрессии на $C$ равна {{causal:collider.resid_corr|.4f}} (точно $-1/2$, $z={{causal:collider.fisher_z|.2f}}$). Без отбора $r={{causal:collider.r_all|.4f}}$; среди отобранных по правилу $C>1$ (это {{causal:collider.share_selected|pct}} выборки) $r={{causal:collider.r_selected|.4f}}$ (рис. 10.5 справа). **(b)** При $p={{causal:berkson.pA|frac}}$ и $q={{causal:berkson.pB|frac}}$: $P(H)={{causal:berkson.pH|frac}}$ и $P(A\mid H)={{causal:berkson.pA_given_H|frac}}$. Внутри больницы $P(A\mid B)={{causal:berkson.pA_given_H_B|frac}}$, а $P(A\mid\bar B)={{causal:berkson.pA_given_H_notB|frac}}$. Условная ковариация индикаторов равна ${{causal:berkson.cov_given_H|frac}}$, корреляция {{causal:berkson.corr_given_H|.4f}}. Врач, видящий только госпитализированных, «обнаружит», что болезнь $B$ защищает от $A$.

![](figures/fig05_causal.png)

*Рис. 10.5.* Слева — смешивающий фактор (Утв. 10.14, табл. 10.6): наивный наклон смещён на $ca/(a^2+1)=1$ и при $\beta=-1/2$ имеет неверный знак; регрессия на $(X,Z)$ возвращает $\beta$. Справа — коллайдер (Утв. 10.15): независимые $X,Y$ становятся отрицательно коррелированными среди отобранных по $C=X+Y+\varepsilon>1$.

> **Утверждение 10.16 (непрерывный парадокс Симпсона).** Пусть $Z$ равномерна на $\{0,1,2\}$, $X\mid Z\sim N(2Z,1)$ и $Y=3Z-X+\varepsilon$, где $\varepsilon\sim N(0,1)$ не зависит от $(X,Z)$. Тогда внутри каждой группы наклон $Y$ по $X$ равен $-1$, а общий наклон равен $+1/11$.

*Доказательство.* При фиксированном $Z$: $\operatorname{Cov}(X,Y\mid Z)=-\operatorname{Var}(X\mid Z)=-1$, поэтому наклон в группе равен $-1$ (Th. 10.7(a) для условного распределения). По Th. 10.5
$$\operatorname{Cov}(X,Y)=\mathbb E(-1)+\operatorname{Cov}(2Z,\,3Z-2Z)=-1+2\operatorname{Var}Z=-1+\tfrac43=\tfrac13,$$
так как $\mathbb E[Y\mid Z]=3Z-2Z=Z$ и $\operatorname{Var}Z=2/3$. По Th. 10.4 $\operatorname{Var}X=1+4\operatorname{Var}Z=11/3$, и общий наклон равен $(1/3)/(11/3)=1/11$. $\blacksquare$

Проверка: точный расчёт в дробях даёт ${{causal:simpson_cont.cov_total|frac}}$ и ${{causal:simpson_cont.slope|frac}}$. Монте-Карло ($n=3\cdot10^5$) даёт общий наклон {{causal:simpson_cont.slope_mc|.4f}} ($z={{causal:simpson_cont.slope_z|.2f}}$) и наклоны в группах {{causal:simpson_cont.within.0|.3f}}, {{causal:simpson_cont.within.1|.3f}}, {{causal:simpson_cont.within.2|.3f}} (рис. 10.6 справа).

> **Утверждение 10.17 (ложная регрессия; приводится без доказательства).** Пусть $A_t=\sum_{s\le t}\xi_s$ и $B_t=\sum_{s\le t}\zeta_s$ — независимые случайные блуждания с н.о.р. приращениями конечной дисперсии. Выборочная корреляция $r_n$ пар $(A_t,B_t)$, $t\le n$, **не** сходится к нулю. Она сходится по распределению к невырожденному закону — функционалу от двух независимых броуновских движений (Phillips, 1986). Для приращений $(\xi_t,\zeta_t)$ корреляция ведёт себя обычно: $\sqrt n\,r_n\xrightarrow{d}N(0,1)$ по Утв. 10.13(b).

Причина в том, что ЗБЧ (гл. 9) для блужданий не работает: $\bar A_n$ не сходится, а дисперсия растёт как $n$. Утв. 10.13 требует н.о.р. пар, а у блуждания соседние значения почти совпадают. Числа — пример 10.4.

# 10.5 Рабочие формулы

| Задача | Формула | Где доказано |
|---|---|---|
| условное среднее и дисперсия, нормаль | $\mathbb E[Y\mid x]=\mu_Y+\rho\frac{\sigma_Y}{\sigma_X}(x-\mu_X)$, $\operatorname{Var}(Y\mid x)=\sigma_Y^2(1-\rho^2)$ | Th. 10.8 |
| полная дисперсия / ковариация | $\operatorname{Var}Y=\mathbb E\operatorname{Var}(Y\mid X)+\operatorname{Var}\mathbb E[Y\mid X]$; аналогично для Cov | Th. 10.4, 10.5 |
| наилучшая прямая | $b^*=\operatorname{Cov}(X,Y)/\operatorname{Var}X$, MSE $=\operatorname{Var}Y(1-\rho^2)$ | Th. 10.7 |
| частная корреляция | $\dfrac{\rho_{XY}-\rho_{XZ}\rho_{YZ}}{\sqrt{(1-\rho_{XZ}^2)(1-\rho_{YZ}^2)}}$ | Th. 10.12 |
| ранговые для нормали | $\tau=\frac2\pi\arcsin\rho$, $\rho_S=\frac6\pi\arcsin\frac\rho2$ | Th. 10.11 |
| доверительный интервал для $\rho$ | $\tanh\bigl(\operatorname{arth}r\pm z_{1-\alpha/2}/\sqrt{n-3}\bigr)$ | Утв. 10.13(c) |
| тест $H_0$: независимость | $t=r\sqrt{n-2}/\sqrt{1-r^2}$, при $H_0$ распределение $t_{n-2}$ (нормальные данные) | гл. 15 |
| наивный наклон при смешивании | $\beta+\operatorname{Cov}(\text{смешение})/\operatorname{Var}X$; в модели Утв. 10.14 $\beta+ca/(a^2+1)$ | Утв. 10.14 |

> **Когда это применимо.**
>
> - **Пары независимы и одинаково распределены.** Для временных рядов с трендом или блужданиями $r$ ничего не значит (пример 10.4): сначала переходят к приращениям или моделируют зависимость (гл. 19–24).
> - **Конечные моменты.** Для $r$ нужны вторые, для его асимптотики — четвёртые. При тяжёлых хвостах $r$ неустойчив, и ранговые меры надёжнее (рис. 10.1, экспонента и выброс).
> - **Линейность.** $\rho$ измеряет только линейную часть зависимости. Нулевая корреляция не означает независимость (Утв. 10.6(c), 10.9); для проверки независимости — dCor или $\eta^2$ (пример 10.5).
> - **Преобразование Фишера опирается на нормальность.** Для ненормальных данных асимптотическая дисперсия $r$ зависит от четвёртых моментов (Утв. 10.13(b) и задача П1). Покрытие $z$-интервала для ненормальных данных **(не проверено вычислительно; см. отчёт)**.
> - **Тест Пирсона проверяет независимость, а не $\rho=0$.** При зависимых, но некоррелированных данных он отвергает $H_0$ чаще номинала (табл. 10.11).
> - **Причинный вывод требует модели.** Регрессия на смешивающий фактор устраняет смещение (Утв. 10.14). Регрессия на коллайдер его *создаёт* (Утв. 10.15). Какие переменные включать, решает граф, а не данные.

# 10.6 Примеры

## Пример 10.1 (канонический): две кости

Бросаем две честные кости $X_1,X_2$. Обозначим $S=X_1+X_2$, $M=\max$, $m=\min$. Всё вычислено точно в дробях по 36 исходам (`check_10_examples.py`).

*Сумма.* $\mathbb E[S\mid X_1]=X_1+\frac72$ по Лемме 10.1(a),(c) — функция линейная. Поэтому $\rho^2=\eta^2_{S\mid X_1}={{examples:dice.rho2|frac}}$: первая кость объясняет ровно половину дисперсии суммы. Проверка: $\operatorname{Var}S={{examples:dice.VarS|frac}}$, $\operatorname{Cov}(X_1,S)=\operatorname{Var}X_1={{examples:dice.Cov|frac}}$. В обратную сторону $\mathbb E[X_1\mid S]=S/2$ (по симметрии $\mathbb E[X_1\mid S]=\mathbb E[X_2\mid S]$, а сумма равна $S$).

*Максимум и минимум.* $\mathbb EM={{examples:dice.EM|frac}}$, $\mathbb Em={{examples:dice.Em|frac}}$, $\operatorname{Var}M=\operatorname{Var}m={{examples:dice.VarM|frac}}$, $\operatorname{Cov}(M,m)={{examples:dice.CovMm|frac}}$. Отсюда $\rho={{examples:dice.rhoMm_frac|frac}}\approx{{examples:dice.rhoMm|.4f}}$. Условное среднее (табл. 10.7) нелинейно, но близко к прямой: $\rho^2={{examples:dice.rho2_Mm|.5f}}$ против $\eta^2_{M\mid m}={{examples:dice.eta2_M_on_m|.5f}}$ (рис. 10.2 справа).

**Табл. 10.7. Две кости: условное среднее максимума при данном минимуме** (`check_10_examples.py`, точно).

| $m$ | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| $\mathbb E[M\mid m]$ | {{examples:dice.EM_given_m.1|frac}} | {{examples:dice.EM_given_m.2|frac}} | {{examples:dice.EM_given_m.3|frac}} | {{examples:dice.EM_given_m.4|frac}} | {{examples:dice.EM_given_m.5|frac}} | {{examples:dice.EM_given_m.6|frac}} |
| десятичная запись | {{examples:dice.EM_given_m.1|.4f}} | {{examples:dice.EM_given_m.2|.4f}} | {{examples:dice.EM_given_m.3|.4f}} | {{examples:dice.EM_given_m.4|.4f}} | {{examples:dice.EM_given_m.5|.4f}} | {{examples:dice.EM_given_m.6|.4f}} |

При $m=k$ максимум равен $k$ с вероятностью $1/(13-2k)$, иначе равномерен на $\{k+1,\dots,6\}$. Отсюда $\mathbb E[M\mid m=k]=\frac{k+2\sum_{j>k}j}{13-2k}$, что совпадает с таблицей. Корреляция $M$ и $m$ положительна, хотя кости независимы: оба — функции одной и той же пары.

## Пример 10.2 (реальная жизнь): камни в почках и парадокс Симпсона

Классические данные Charig et al. (1986): успех лечения камней в почках открытой операцией (A) и чрескожной нефролитотомией (B, PCNL) отдельно для мелких и крупных камней (`check_10_examples.py`).

**Табл. 10.8. Камни в почках: доли успеха** (`check_10_examples.py`; данные Charig et al., 1986).

| Группа | A: успехов / всего | доля A | B: успехов / всего | доля B |
|---|---|---|---|---|
| мелкие камни | {{examples:kidney_counts.A.small.success}} / {{examples:kidney_counts.A.small.total}} | {{examples:kidney.A.small|.3f}} | {{examples:kidney_counts.B.small.success}} / {{examples:kidney_counts.B.small.total}} | {{examples:kidney.B.small|.3f}} |
| крупные камни | {{examples:kidney_counts.A.large.success}} / {{examples:kidney_counts.A.large.total}} | {{examples:kidney.A.large|.3f}} | {{examples:kidney_counts.B.large.success}} / {{examples:kidney_counts.B.large.total}} | {{examples:kidney.B.large|.3f}} |
| всего | {{examples:kidney_counts.A.all.success}} / {{examples:kidney_counts.A.all.total}} | {{examples:kidney.A.total|.3f}} | {{examples:kidney_counts.B.all.success}} / {{examples:kidney_counts.B.all.total}} | {{examples:kidney.B.total|.3f}} |
| стандартизовано к общему составу | — | {{examples:kidney.A.standardized|.4f}} | — | {{examples:kidney.B.standardized|.4f}} |

A лучше в обеих группах, B — в сумме. Причина в составе групп. Тяжёлые случаи (крупные камни) чаще лечили методом A: их доля в A равна {{examples:kidney.A.share_large|pct}}, в B — {{examples:kidney.B.share_large|pct}}. По формуле полной вероятности (Th. 10.2 для индикатора успеха) общая доля — взвешенное среднее долей в группах, но с *разными весами* для A и B. Размер камня — смешивающий фактор: он влияет и на выбор метода, и на исход. Если считать, что размер не следствие лечения (он известен до операции), то сравнивать надо *стандартизованные* доли с одинаковыми весами — общим составом пациентов: $\sum_g P(g)\,P(\text{успех}\mid\text{метод},g)$. Это и есть $\mathbb E[Y\mid do(\text{метод})]$ при предположении, что других смешивающих факторов нет. Стандартизация возвращает преимущество A.

Тот же механизм в непрерывной форме — Утв. 10.16 и рис. 10.6 справа. Но правило «всегда разбивайте на группы» неверно. Если бы признак группы был *следствием* лечения (коллайдер или медиатор), разбиение исказило бы ответ (Утв. 10.15). Какую таблицу читать, определяет причинный граф, а не данные.

![](figures/fig06_simpson.png)

*Рис. 10.6.* Слева — камни в почках (табл. 10.8): метод A лучше в каждой группе, B лучше в сумме. Справа — непрерывный парадокс Симпсона (Утв. 10.16, выборка из `data/simpson.npy`): внутри групп наклон $-1$, по всем данным $+1/11$.

## Пример 10.3 (реальная жизнь): регрессия к среднему

Ученики пишут две контрольные; баллы стандартизованы, корреляция $\rho=0.7$, распределение двумерное нормальное. Отбираем лучшие 10% по первой работе, то есть $X>q$ с $q=\Phi^{-1}(0.9)={{examples:regression_to_mean.q|.4f}}$. По Следствию Th. 10.8 $\mathbb E[Y\mid X]=\rho X$, и по Th. 10.2 $\mathbb E[Y\mid X>q]=\rho\,\mathbb E[X\mid X>q]$. Для нормали $\mathbb E[X\mid X>q]=\varphi(q)/0.1$.

**Табл. 10.9. Регрессия к среднему: точный расчёт против Монте-Карло** (`check_10_examples.py`, $10^6$ пар).

| Величина | Точно | Монте-Карло |
|---|---|---|
| средний 1-й балл лучших 10% | {{examples:regression_to_mean.EX_top|.4f}} | — |
| их средний 2-й балл | {{examples:regression_to_mean.EY_top|.4f}} | {{examples:regression_to_mean.top_Y.mc_mean|.4f}} ± {{examples:regression_to_mean.top_Y.mc_mean_se|.4f}} |
| средний 2-й балл худших 10% | ${{examples:regression_to_mean.bot_Y.mean|.4f}}$ | ${{examples:regression_to_mean.bot_Y.mc_mean|.4f}}$ ± {{examples:regression_to_mean.bot_Y.mc_mean_se|.4f}} |
| доля лучших, оставшихся в топ-10% | {{examples:regression_to_mean.P_stay_top|.4f}} | {{examples:regression_to_mean.stay.p_hat|.4f}} |
| «улучшение» худших 10% без всякого вмешательства | {{examples:regression_to_mean.improve_bottom_exact|.4f}} | {{examples:regression_to_mean.improve_bottom|.4f}} |

Точная вероятность остаться в топе вычислена двумерной нормальной функцией распределения: $P(X>q,Y>q)/0.1$. Отличники «ухудшились», двоечники «улучшились», хотя способности не менялись. Если после первой контрольной худшим назначили репетитора, их рост на {{examples:regression_to_mean.improve_bottom_exact|.2f}} стандартного отклонения произошёл бы и без репетитора. Отличить эффект от регрессии к среднему можно только контрольной группой с таким же отбором. Условная дисперсия $\operatorname{Var}(Y\mid X)=1-\rho^2={{examples:regression_to_mean.cond_var|.2f}}$ объясняет, почему в топе осталась лишь половина.

![](figures/fig07_regmean.png)

*Рис. 10.7.* Регрессия к среднему ($\rho=0.7$). Слева — лучшие 10% по первому замеру (красные) лежат под диагональю $y=x$, их центр (звезда) — на прямой $\mathbb E[Y\mid X]=0.7x$. Справа — распределения первого и второго замеров одной и той же группы.

## Пример 10.4 (временные ряды): ложная регрессия случайных блужданий

Возьмём два *независимых* случайных блуждания длины $n$ и посчитаем их выборочную корреляцию. Повторим 2000 раз для каждого $n$ и сравним с теми же расчётами для н.о.р. шума (`check_10_causal.py`, рис. 10.8).

**Табл. 10.10. Корреляция независимых блужданий против корреляции н.о.р. шума** (`check_10_causal.py`, 2000 пар для каждого $n$).

| $n$ | $P(\lvert r\rvert>0.5)$, блуждания (MC) | $P(\lvert r\rvert>0.5)$, н.о.р. (точно) | sd $r$, блуждания | критическое $\lvert r\rvert$ теста 5% | доля отказов, блуждания | доля отказов, приращения |
|---|---|---|---|---|---|---|
| {{causal:spurious.rows.0.n}} | {{causal:spurious.rows.0.P_abs_gt05_rw|.3f}} | {{causal:spurious.rows.0.P_abs_gt05_iid|sci}} | {{causal:spurious.rows.0.sd_r_rw|.3f}} | {{causal:spurious.rows.0.r_crit|.4f}} | {{causal:spurious.rows.0.reject_rw|.3f}} | {{causal:spurious.rows.0.reject_diff.p_hat|.4f}} |
| {{causal:spurious.rows.1.n}} | {{causal:spurious.rows.1.P_abs_gt05_rw|.3f}} | {{causal:spurious.rows.1.P_abs_gt05_iid|sci}} | {{causal:spurious.rows.1.sd_r_rw|.3f}} | {{causal:spurious.rows.1.r_crit|.4f}} | {{causal:spurious.rows.1.reject_rw|.3f}} | {{causal:spurious.rows.1.reject_diff.p_hat|.4f}} |
| {{causal:spurious.rows.2.n}} | {{causal:spurious.rows.2.P_abs_gt05_rw|.3f}} | {{causal:spurious.rows.2.P_abs_gt05_iid|sci}} | {{causal:spurious.rows.2.sd_r_rw|.3f}} | {{causal:spurious.rows.2.r_crit|.4f}} | {{causal:spurious.rows.2.reject_rw|.3f}} | {{causal:spurious.rows.2.reject_diff.p_hat|.4f}} |
| {{causal:spurious.rows.3.n|grp}} | {{causal:spurious.rows.3.P_abs_gt05_rw|.3f}} | ниже $10^{-300}$ (машинный ноль) | {{causal:spurious.rows.3.sd_r_rw|.3f}} | {{causal:spurious.rows.3.r_crit|.4f}} | {{causal:spurious.rows.3.reject_rw|.3f}} | {{causal:spurious.rows.3.reject_diff.p_hat|.4f}} |

Вероятность для н.о.р. — точный хвост $t$-распределения: $\lvert r\rvert>0.5\iff\lvert t\rvert>0.5\sqrt{n-2}/\sqrt{1-0.25}$. Разброс $r$ у блужданий не уменьшается с ростом $n$ (sd около 0.5 при всех $n$), как и утверждает Утв. 10.17. Тест на уровне 5% отвергает независимость почти всегда, и тем чаще, чем *больше* данных. Для приращений доли отказов накрывают 0.05 своими доверительными интервалами.

Практический вывод: курс акций и число пиратов, ВВП и уровень CO₂, две метрики продукта с трендом — корреляция уровней ничего не говорит о связи. Проверяют связь приращений или наличие коинтеграции (гл. 19–24).

![](figures/fig08_spurious.png)

*Рис. 10.8.* Ложная регрессия. Слева — два независимых блуждания с большой по модулю корреляцией. В центре — распределение $r$ для блужданий при $n=50$ и $n=5000$ (почти одинаковое) и точная плотность $r$ для н.о.р. шума при $n=50$, $\propto(1-r^2)^{(n-4)/2}$. Справа — доля отказов $t$-теста корреляции на уровне 5% (`data/spurious.npz`).

*Хаос как контрпример.* Логистическое отображение $x_{t+1}=4x_t(1-x_t)$ (гл. 7) — детерминированный ряд, у которого автокорреляция при лаге 1 равна нулю точно (Утв. 10.6(c)), а $\eta^2=1$. На рис. 10.1 выборочные $r={{dependence:gallery.logistic.pearson.avg|.3f}}$, $r_S={{dependence:gallery.logistic.spearman.avg|.3f}}$, но $\hat\eta^2={{dependence:gallery.logistic.eta2.avg|.3f}}$ и dCor ${{dependence:gallery.logistic.dcor.avg|.3f}}$. Анализ автокорреляций (гл. 20) объявит такой ряд белым шумом. Прогнозировать его на один шаг можно без ошибки.

## Пример 10.5 (ML): отбор признаков и проверка независимости

Типичный конвейер отбирает признаки по $\lvert r\rvert$ с целевой переменной. Табл. 10.11 показывает, что он теряет и что даёт тест на основе dCor. Галерея — восемь пар рис. 10.1. Мощность оценена по {{dependence:power.M}} повторам при $n={{dependence:power.n}}$; перестановочный тест dCor использует {{dependence:power.nperm}} перестановок (`check_10_dependence.py`).

**Табл. 10.11. Меры зависимости и мощность тестов независимости** (`check_10_dependence.py`; средние мер — по 200 выборкам $n=500$, мощность — по {{dependence:power.M}} выборкам $n={{dependence:power.n}}$, уровень 0.05).

| Пара | $\bar r$ | $\bar r_S$ | $\bar\eta^2$ (20 корзин) | $\eta^2$ (точно) | $\overline{\mathrm{dCor}}$ | мощность: Пирсон | Спирмен | dCor |
|---|---|---|---|---|---|---|---|---|
| линейная, $\rho=0.8$ | {{dependence:gallery.linear.pearson.avg|.3f}} | {{dependence:gallery.linear.spearman.avg|.3f}} | {{dependence:gallery.linear.eta2.avg|.3f}} | {{dependence:gallery.linear.pop.eta2|.3f}} | {{dependence:gallery.linear.dcor.avg|.3f}} | {{dependence:power.rows.linear.pearson|.2f}} | {{dependence:power.rows.linear.spearman|.2f}} | {{dependence:power.rows.linear.dcor|.2f}} |
| $Y=X^2+0.5\varepsilon$ | {{dependence:gallery.quad.pearson.avg|.3f}} | {{dependence:gallery.quad.spearman.avg|.3f}} | {{dependence:gallery.quad.eta2.avg|.3f}} | {{dependence:gallery.quad.pop.eta2|.3f}} | {{dependence:gallery.quad.dcor.avg|.3f}} | {{dependence:power.rows.quad.pearson|.2f}} | {{dependence:power.rows.quad.spearman|.2f}} | {{dependence:power.rows.quad.dcor|.2f}} |
| $Y=e^{2X}$ | {{dependence:gallery.exp.pearson.avg|.3f}} | {{dependence:gallery.exp.spearman.avg|.3f}} | {{dependence:gallery.exp.eta2.avg|.3f}} | {{dependence:gallery.exp.pop.eta2|.3f}} | {{dependence:gallery.exp.dcor.avg|.3f}} | {{dependence:power.rows.exp.pearson|.2f}} | {{dependence:power.rows.exp.spearman|.2f}} | {{dependence:power.rows.exp.dcor|.2f}} |
| окружность | {{dependence:gallery.circle.pearson.avg|.3f}} | {{dependence:gallery.circle.spearman.avg|.3f}} | {{dependence:gallery.circle.eta2.avg|.3f}} | {{dependence:gallery.circle.pop.eta2|.3f}} | {{dependence:gallery.circle.dcor.avg|.3f}} | {{dependence:power.rows.circle.pearson|.2f}} | {{dependence:power.rows.circle.spearman|.2f}} | {{dependence:power.rows.circle.dcor|.2f}} |
| $Y=X\varepsilon$ | {{dependence:gallery.hetero.pearson.avg|.3f}} | {{dependence:gallery.hetero.spearman.avg|.3f}} | {{dependence:gallery.hetero.eta2.avg|.3f}} | {{dependence:gallery.hetero.pop.eta2|.3f}} | {{dependence:gallery.hetero.dcor.avg|.3f}} | {{dependence:power.rows.hetero.pearson|.2f}} | {{dependence:power.rows.hetero.spearman|.2f}} | {{dependence:power.rows.hetero.dcor|.2f}} |
| логистическое | {{dependence:gallery.logistic.pearson.avg|.3f}} | {{dependence:gallery.logistic.spearman.avg|.3f}} | {{dependence:gallery.logistic.eta2.avg|.3f}} | {{dependence:gallery.logistic.pop.eta2|.3f}} | {{dependence:gallery.logistic.dcor.avg|.3f}} | {{dependence:power.rows.logistic.pearson|.2f}} | {{dependence:power.rows.logistic.spearman|.2f}} | {{dependence:power.rows.logistic.dcor|.2f}} |
| независимые | {{dependence:gallery.indep.pearson.avg|.3f}} | {{dependence:gallery.indep.spearman.avg|.3f}} | {{dependence:gallery.indep.eta2.avg|.3f}} | {{dependence:gallery.indep.pop.eta2|.3f}} | {{dependence:gallery.indep.dcor.avg|.3f}} | {{dependence:power.rows.indep.pearson|.2f}} | {{dependence:power.rows.indep.spearman|.2f}} | {{dependence:power.rows.indep.dcor|.2f}} |
| независимые + выброс | {{dependence:gallery.outlier.pearson.avg|.3f}} | {{dependence:gallery.outlier.spearman.avg|.3f}} | {{dependence:gallery.outlier.eta2.avg|.3f}} | — | {{dependence:gallery.outlier.dcor.avg|.3f}} | {{dependence:power.rows.outlier.pearson|.2f}} | {{dependence:power.rows.outlier.spearman|.2f}} | {{dependence:power.rows.outlier.dcor|.2f}} |

Что видно из таблицы.

1. **Пирсон пропускает нелинейные зависимости.** Отбор по $\lvert r\rvert$ выбросит параболу, окружность, гетероскедастичный шум и логистическую пару. dCor находит все, при этом держит уровень: {{dependence:power.rows.indep.dcor|.2f}} при независимости (доверительный интервал накрывает 0.05).
2. **Пирсон «находит» то, чего нет.** Один выброс даёт мощность {{dependence:power.rows.outlier.pearson|.2f}} на независимых данных; Спирмен устойчив ({{dependence:power.rows.outlier.spearman|.2f}}).
3. **Тест Пирсона отвергает $H_0$ там, где $\rho=0$.** Для параболы и $X\varepsilon$ $\rho=0$ точно, но доли отказов теста равны {{dependence:power.rows.quad.pearson|.2f}} и {{dependence:power.rows.hetero.pearson|.2f}}. Это не «мощность против $\rho\ne0$», а потеря уровня: по Утв. 10.13(b) $\sqrt n\,r\to N(0,\kappa)$ с $\kappa\ne1$. Точные $\kappa$ (дроби): парабола ${{dependence:pearson_level.quad.kappa|frac}}$, $X\varepsilon$ — ${{dependence:pearson_level.hetero.kappa|frac}}$, логистическое — ${{dependence:pearson_level.logistic.kappa|frac}}$; окружность — {{dependence:pearson_level.circle.kappa|.3f}}. Асимптотические доли отказов $2\bigl(1-\Phi(1.96/\sqrt\kappa)\bigr)$: {{dependence:pearson_level.quad.reject|.3f}}, {{dependence:pearson_level.hetero.reject|.3f}}, {{dependence:pearson_level.logistic.reject|.3f}}, {{dependence:pearson_level.circle.reject|.4f}}. Наблюдаемые при $n={{dependence:power.n}}$ (табл. выше) согласуются с ними с учётом стандартной ошибки около 0.05 при {{dependence:power.M}} повторах. Для $X\varepsilon$ расхождение больше: у произведения тяжёлые хвосты, и асимптотика наступает позже. Логистическая пара — зависимость, при которой тест Пирсона держит уровень и *ничего* не видит.
4. **$\eta^2$ по корзинам смещён.** При независимости среднее $\hat\eta^2$ равно {{dependence:gallery.indep.eta2.avg|.4f}} при ориентире $(k-1)/(n-1)={{dependence:eta2_null_bias|.4f}}$ для $k=20$, $n=500$. Для параболы и экспоненты оценка занижена ({{dependence:gallery.quad.eta2.avg|.3f}} против {{dependence:gallery.quad.pop.eta2|.3f}}, {{dependence:gallery.exp.eta2.avg|.3f}} против 1): в широких крайних корзинах $m(x)$ сильно меняется. $\eta^2$ — хороший *популяционный* ориентир, но его оценка требует сглаживания (гл. 22–23).
5. **Ранговые корреляции не равны «нелинейной корреляции».** Спирмен ловит любую *монотонную* связь (экспонента: 1), но не немонотонную (парабола, окружность).

Мораль для ML: «признак не коррелирует с целью» не означает «признак бесполезен». Деревья и бустинг используют $\mathbb E[Y\mid X]$, а не прямую. Мерой полезности служит уменьшение ошибки прогноза, то есть $\eta^2$ или его многомерный аналог на валидации (гл. 31–32).

![](figures/fig09_power.png)

*Рис. 10.9.* Мощность тестов независимости на парах рис. 10.1 (`check_10_dependence.py`). Пунктир — номинальный уровень 0.05; столбцы «независимые» показывают фактический уровень.

# 10.7 Типичные ошибки

1. **«Корреляция ноль — значит, независимы».** Неверно: $Y=X^2$, окружность, логистическое отображение (Утв. 10.6(c)). Верно только для *совместно* нормальных векторов (Th. 10.8(c)), а не для нормальных маргиналей (Утв. 10.9).
2. **«Обе величины нормальны, значит, вектор нормален».** Утв. 10.9: $Y=SX$.
3. **«Высокая корреляция — сильная зависимость, низкая — слабая».** $r$ измеряет только линейную часть и чувствителен к выбросам: один выброс даёт $r\approx{{dependence:gallery.outlier.pearson.avg|.2f}}$, строгая монотонная связь — $r\approx{{dependence:gallery.exp.pearson.avg|.2f}}$.
4. **Путать $\mathbb E[Y\mid X=x]$ (число) и $\mathbb E[Y\mid X]$ (случайную величину).** Формулы Th. 10.2–10.5 работают со второй.
5. **«Корреляция — значит, причинность».** Смешивающий фактор может обратить знак (табл. 10.6).
6. **«Чем больше контрольных переменных, тем лучше».** Контроль коллайдера *создаёт* связь (Утв. 10.15): отбор по госпитализации, по успеху («выжившие»), по факту публикации.
7. **Парадокс Симпсона как «ошибка в данных».** Данные верны; агрегат и разбиение отвечают на разные вопросы. Какой ответ нужен, решает граф (пример 10.2).
8. **Регрессия к среднему как эффект вмешательства** (пример 10.3): «наказание после плохого результата помогает, похвала после хорошего вредит».
9. **Корреляция уровней временных рядов** (пример 10.4): тренды и блуждания дают «значимые» $r$ без всякой связи.
10. **Симметричный $\eta^2$.** $\eta^2_{Y\mid X}\ne\eta^2_{X\mid Y}$: в логистическом примере $Y$ — функция $X$ ($\eta^2_{Y\mid X}=1$), но $X$ по $Y$ восстанавливается только с точностью до отражения $x\mapsto1-x$.
11. **Интервал Вальда $r\pm1.96(1-r^2)/\sqrt n$ при $\lvert\rho\rvert$ близком к 1.** При $n=20$ и $\rho=0.9$ его покрытие {{normal:fisher.rows.0.cov_wald|.3f}} вместо 0.95; $z$-интервал Фишера даёт {{normal:fisher.rows.0.cov_fisher.p_hat|.3f}} (табл. 10.5).

# 10.8 Задачи

**Вычислительные (с ответами; проверка — `check_10_problems.py`).**

**З1.** $(X,Y)$ равномерно распределён в треугольнике $0<y<x<1$. Найдите $f_{Y\mid X}$, $\mathbb E[Y\mid X]$, $\operatorname{Var}(Y\mid X)$, $\operatorname{Cov}(X,Y)$, $\rho$ и $\eta^2_{Y\mid X}$. Проверьте формулу полной дисперсии.
*Ответ.* $f_{Y\mid X}(y\mid x)=1/x$ на $(0,x)$; $\mathbb E[Y\mid X]=X/2$; $\operatorname{Var}(Y\mid X)=X^2/12$. Далее $\mathbb EX={{problems:Z1.EX|frac}}$, $\mathbb EY={{problems:Z1.EY|frac}}$, $\operatorname{Var}X=\operatorname{Var}Y={{problems:Z1.VarY|frac}}$, $\operatorname{Cov}={{problems:Z1.Cov|frac}}$, $\rho={{problems:Z1.rho|frac}}$. Так как $m$ линейна, $\eta^2=\rho^2={{problems:Z1.eta2|frac}}$. Проверка: $\mathbb E\operatorname{Var}(Y\mid X)={{problems:Z1.E_cond_var|frac}}$ и $\operatorname{Var}(X/2)={{problems:Z1.VarX|frac}}/4$, в сумме ${{problems:Z1.VarY|frac}}$.

**З2.** Число клиентов за день $N\sim\text{Poisson}(10)$, чеки независимы, экспоненциальны со средним 50 и не зависят от $N$. Найдите среднее и дисперсию дневной выручки $T$.
*Ответ.* $\mathbb ET=\mathbb E\,\mathbb E[T\mid N]=50\,\mathbb EN={{problems:Z2.ET}}$. По Th. 10.4 $\operatorname{Var}T=\mathbb E[N\cdot50^2]+\operatorname{Var}(50N)={{problems:Z2.E_part}}+{{problems:Z2.V_part}}={{problems:Z2.VarT}}$, sd $\approx{{problems:Z2.sdT|.1f}}$. Монте-Карло ($10^5$ дней): среднее {{problems:Z2.mc_mean|.2f}} ± {{problems:Z2.mc_mean_se|.2f}}, дисперсия {{problems:Z2.var_mc|grp}}.

**З3.** Рост отцов и сыновей — двумерная нормаль со средними 175 см, стандартными отклонениями 7 см и $\rho=0.5$. Отец ростом 190 см. Каков ожидаемый рост сына и вероятность, что сын выше 190 см?
*Ответ.* По Следствию Th. 10.8: $175+0.5\cdot15={{problems:Z3.cond_mean|.1f}}$ см, условное sd $7\sqrt{0.75}\approx{{problems:Z3.cond_sd|.2f}}$ см. Вероятность ${{problems:Z3.P_above|.4f}}$; без информации об отце было бы {{problems:Z3.P_above_uncond|.4f}}. Это исходный пример Гальтона «регрессии к посредственности».

**З4.** $\rho_{XY}=0.5$, $\rho_{XZ}=\rho_{YZ}=0.7$. Найдите $\rho_{XY\cdot Z}$ и объясните результат.
*Ответ.* $(0.5-0.49)/0.51\approx{{problems:Z4.partial|.4f}}$. Почти вся связь $X$ и $Y$ объясняется общей зависимостью от $Z$.

**З5.** Найдите $P(\lvert r\rvert>0.3)$ при $n=50$ (a) для независимых н.о.р. нормальных пар, (b) для двух независимых случайных блужданий (Монте-Карло).
*Ответ.* (a) {{problems:Z5.P_iid|.4f}} (точно, через $t_{48}$); (b) {{problems:Z5.P_rw|.3f}} ± {{problems:Z5.se_rw|.3f}}.

**Концептуальные (с указаниями).**

**К1.** Покажите, что из независимости следует $\mathbb E[Y\mid X]=\mathbb EY$ («независимость в среднем»), а из неё — $\operatorname{Cov}(X,Y)=0$. Постройте примеры, показывающие, что обратные импликации неверны. *Указание:* Лемма 10.1(c) и Th. 10.3(b) с $h(X)=X$; для контрпримеров — $Y=X^2$ и $Y=X\varepsilon$.

**К2.** Могут ли $\rho_{XY}=\rho_{YZ}=0.9$ и при этом $\rho_{XZ}<0$? *Указание:* корреляционная матрица неотрицательно определена (Утв. 10.6(d)); выпишите её определитель как функцию $\rho_{XZ}$.

**К3.** Продажи мороженого и число утоплений положительно коррелируют. Нарисуйте граф, назовите смешивающий фактор и укажите, какая частная корреляция должна обнулиться, если граф верен. *Указание:* Th. 10.12(c).

**К4.** Среди студентов престижного вуза оценки ЕГЭ и успехи в спорте отрицательно коррелируют. Значит ли это, что спорт мешает учёбе? *Указание:* приём по сумме достижений — коллайдер (Утв. 10.15).

**К5.** Почему $\eta^2_{Y\mid X}=1$ не означает $\eta^2_{X\mid Y}=1$? Приведите пример, где $\eta^2_{Y\mid X}=1$, а $\eta^2_{X\mid Y}=0$. *Указание:* $X$ симметрична относительно 0, $Y=X^2$; найдите $\mathbb E[X\mid Y]$.

**Продвинутые (без ответов).**

**П1.** Без предположения о нормальности, но при $\mathbb EX^4,\mathbb EY^4<\infty$, выведите асимптотическую дисперсию $\sqrt n(r-\rho)$ через смешанные моменты стандартизованных величин. Покажите, что для нормали получается $(1-\rho^2)^2$. Оцените Монте-Карло покрытие $z$-интервала Фишера для двумерного $t_5$-распределения при $\rho=0.5$, $n=100$.

**П2.** Докажите, что популяционная дистанционная ковариация равна взвешенному интегралу $\int\lvert\varphi_{XY}(s,t)-\varphi_X(s)\varphi_Y(t)\rvert^2\,w(s,t)\,ds\,dt$ с весом $w\propto\lvert s\rvert^{-2}\lvert t\rvert^{-2}$, и выведите из этого, что она равна нулю тогда и только тогда, когда $X$ и $Y$ независимы.

**П3 (мини-проект).** Ложная регрессия. (a) Покажите численно, что распределение $r_n$ для независимых блужданий сходится при $n\to\infty$ (сравните квантили при $n=10^3,10^4,10^5$). (b) Постройте два *коинтегрированных* ряда $B_t=A_t+\text{шум}$ и сравните поведение $r_n$. (c) Реализуйте тест на основе корреляции приращений и проверьте его уровень.

# 10.9 Вопросы для самопроверки

1. Почему $\mathbb E[Y\mid X]$ — случайная величина? Как формула полного математического ожидания следует из определения?
2. Докажите, что $\mathbb E[Y\mid X]$ минимизирует $\mathbb E(Y-g(X))^2$. Где используется ортогональность?
3. Как разложить дисперсию на «объяснённую» и «необъяснённую» части? Что такое $\eta^2$ и почему $\rho^2\le\eta^2$?
4. Приведите три пары зависимых, но некоррелированных величин, одна из которых — с нормальными маргиналями.
5. Почему для совместно нормального вектора некоррелированность влечёт независимость? Какой шаг доказательства не работает для $Y=SX$?
6. Выведите формулу $\tau=\frac2\pi\arcsin\rho$. Почему ранговые корреляции не меняются при монотонных преобразованиях?
7. Зачем нужно преобразование Фишера? Какую проблему интервала Вальда оно решает?
8. Объясните смешивающий фактор и коллайдер на графах. Почему в одном случае контроль нужен, а в другом вреден?
9. Откуда берётся регрессия к среднему? Как отличить её от эффекта вмешательства?
10. Почему корреляция двух независимых случайных блужданий не стремится к нулю?

# 10.10 Что дальше

- **Гл. 11–12** — оценки ковариационной матрицы и коэффициентов корреляции методом максимального правдоподобия; несмещённость $S_{XY}$ (Утв. 10.13(a)).
- **Гл. 13** — доверительные интервалы для $\rho$: $z$-интервал Фишера (Утв. 10.13(c)), бутстреп для ненормальных данных.
- **Гл. 14–15** — $t$-тест корреляции, множественные проверки при отборе признаков по $\lvert r\rvert$.
- **Гл. 18** — дисперсионный анализ: $\eta^2$ — это доля межгрупповой суммы квадратов, а Th. 10.4 — его основное тождество.
- **Гл. 19–24** — автокорреляция как корреляция ряда с собственным лагом; стационарность, коинтеграция и предварительное «отбеливание» рядов против ложной регрессии.
- **Гл. 28** — взаимная информация: мера зависимости, равная нулю тогда и только тогда, когда величины независимы.
- **Гл. 30** — линейная регрессия как выборочный аналог Th. 10.7; смещение из-за пропущенной переменной — формула Утв. 10.14(a).
- **Гл. 33** — байесовский вывод: условное нормальное распределение (Th. 10.8(d)) — основа фильтра Калмана и гауссовских процессов.

# Приложение: воспроизводимость

**Табл. 10.12. Сводка проверок главы** (собирается `render_chapter.py` из `results/*.json`).

| Показатель | Значение |
|---|---|
| теория: полное среднее, дисперсия, ковариация, прогнозы, $\rho^2\le\eta^2$ (`check_10_theory.py`) | {{theory:total_checked|grp}}, нарушений {{theory:total_violations}} |
| нормаль, ранги, Фишер, частная корреляция (`check_10_normal.py`) | {{normal:total_checked}}, нарушений {{normal:total_violations}} |
| меры зависимости, мощность (`check_10_dependence.py`) | {{dependence:total_checked}}, нарушений {{dependence:total_violations}} |
| смешивание, коллайдер, Симпсон, ложная регрессия (`check_10_causal.py`) | {{causal:total_checked}}, нарушений {{causal:total_violations}} |
| примеры 10.1–10.3 (`check_10_examples.py`) | {{examples:total_checked}}, нарушений {{examples:total_violations}} |
| ответы к задачам (`check_10_problems.py`) | {{problems:total_checked}}, нарушений {{problems:total_violations}} |
| сверки «частота против точной вероятности» (MC) | {{summary:n_mc_checks}} |
| из них точное значение вне 95% CI | {{summary:n_not_covered}} (ожидаемо ≈ {{summary:expected_not_covered|.1f}}) |
| $z$-сверки средних | {{summary:n_z_checks}}, из них $\lvert z\rvert>1.96$: {{summary:n_z_outside}} (ожидаемо ≈ {{summary:expected_z_outside|.1f}}) |
| максимальный $\lvert z\rvert$ | {{summary:max_abs_z_moments|.2f}} |

Все сверки перечислены в `results/summary.json`. Промахов нет ни среди MC-сверок, ни среди $z$-сверок. Это согласуется со случайностью: при {{summary:n_mc_checks}} и {{summary:n_z_checks}} независимых сверках ожидается около {{summary:expected_not_covered|.1f}} и {{summary:expected_z_outside|.1f}} промахов соответственно. Наибольший $\lvert z\rvert$ — у частной корреляции в табл. 10.4. Сиды не подбирались.
