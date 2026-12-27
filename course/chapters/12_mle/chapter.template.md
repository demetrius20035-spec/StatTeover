---
title: "Глава 12. Метод максимального правдоподобия"
subtitle: "Универсальный способ «подогнать распределение под данные»"
lang: ru
---

> **Как читать эту главу.** Как и в гл. 1–11, каждое число в тексте, таблицах и подписях получено скриптом из `scripts/` и подставлено автоматически из `results/*.json`. Формулы ОМП сверены с численной максимизацией правдоподобия и с `scipy.stats.<закон>.fit`. Асимптотические утверждения проверены Монте-Карло, а где закон оценки известен точно (экспоненциальный, Пуассона, нормальный) — ещё и точными вероятностями. Результаты, приведённые без доказательства, помечены.

# 12.1 Цели обучения и пререквизиты

После этой главы вы сможете:

- записывать функцию правдоподобия для любой параметрической модели, в том числе с цензурированными наблюдениями и скрытыми переменными, и находить ОМП аналитически или численно (Ньютон, EM);
- объяснять, *почему* ОМП работает: максимизация правдоподобия — это минимизация расстояния Кульбака–Лейблера до данных;
- доказывать состоятельность и асимптотическую нормальность ОМП $\sqrt n(\hat\theta-\theta_0)\to N(0,I(\theta_0)^{-1})$ и строить стандартные ошибки по информации Фишера;
- строить и сравнивать интервалы Вальда и отношения правдоподобия (теорема Уилкса) и понимать, почему второй не зависит от параметризации;
- распознавать, где ОМП ломается: нерегулярные модели, число параметров, растущее с $n$, неограниченное правдоподобие смесей, неверная модель (и чинить последнее «сэндвич»-оценкой дисперсии);
- применять ОМП к реальным задачам: счётные данные, надёжность с цензурированием, временные ряды, смеси распределений в ML.

**Пререквизиты:** гл. 7 — основные распределения и их ОМП (табл. 7.6); гл. 8 — ЦПТ, лемма Слуцкого (Лемма 8.4), дельта-метод (Th. 8.9); гл. 9 — ЗБЧ Хинчина (Th. 9.3), непрерывные отображения (Th. 9.8); гл. 11 — смещение и MSE (Th. 11.1), состоятельность (Th. 11.4), регулярная модель, вклад и информация Фишера (Опр. 11.8, Лемма 11.5), неравенство Крамера–Рао (Th. 11.6), достаточность (Th. 11.7).

# 12.2 Мотивация

В гл. 11 мы оценивали параметры по одной: среднее — выборочным средним, дисперсию — $s^2$, $\theta$ равномерного закона — растянутым максимумом. Для каждой модели приходилось придумывать свою оценку и отдельно доказывать её свойства. Но как оценить форму гамма-распределения? Параметры смеси двух нормальных законов? Интенсивность отказов, если половина приборов к концу испытаний ещё работает? Авторегрессию по одному ряду?

Метод максимального правдоподобия даёт **один рецепт для всех моделей**: выберите параметр, при котором наблюдённые данные наиболее вероятны. Рецепт не требует изобретательности, работает с любой моделью, для которой можно записать плотность, и при широких условиях даёт асимптотически наилучшую оценку — дисперсия достигает границы Крамера–Рао.

Рис. 12.1 слева показывает правдоподобие для классических данных Борткевича о гибели прусских кавалеристов от удара копытом. Максимум находится в точке $\hat\lambda={{examples:horse.lam|.2f}}$, а ширина пика определяет точность: всё, что отличается по лог-правдоподобию от максимума меньше чем на $\chi^2_{1;0.95}/2\approx1.92$, совместимо с данными. Справа видно, как с ростом $n$ кривые $\ell_n(\lambda)/n$ стягиваются к предельной кривой с максимумом в истинном $\lambda_0$. Это и есть причина состоятельности (Th. 12.3).

![](figures/fig01_likelihood.png)

*Рис. 12.1.* Слева — относительное лог-правдоподобие Пуассона для данных Борткевича ($n={{examples:horse.n}}$ корпусо-лет, $S={{examples:horse.S}}$ гибелей), его квадратичное приближение и два 95%-х интервала: по отношению правдоподобия (LR) и Вальда (`check_12_examples.py`). Справа — нормированные кривые $\ell_n(\lambda)/n$ для трёх выборок из Exp(2) и предельная кривая $-\mathrm{KL}(\lambda_0\Vert\lambda)$.

# 12.3 Определения

> **Определение 12.1 (правдоподобие).** Пусть $f(x;\theta)$ — плотность (или функция вероятности) модели, $\theta\in\Theta\subset\mathbb R^d$, и $x_1,\dots,x_n$ — наблюдения. *Функция правдоподобия* — $L_n(\theta)=\prod_{i=1}^nf(x_i;\theta)$, рассматриваемая как функция $\theta$ при фиксированных данных; *лог-правдоподобие* — $\ell_n(\theta)=\sum_i\ln f(x_i;\theta)$.

Правдоподобие — не плотность по $\theta$: интеграл $\int L_n\,d\theta$ не обязан быть равен 1, и умножение $L_n$ на константу, не зависящую от $\theta$, ничего не меняет.

> **Определение 12.2 (оценка максимального правдоподобия).** *ОМП* — любая точка $\hat\theta_n\in\Theta$, в которой $L_n$ достигает максимума: $\ell_n(\hat\theta_n)=\sup_{\theta\in\Theta}\ell_n(\theta)$.

ОМП может не существовать (правдоподобие смеси неограниченно, пример 12.5) или быть не единственной ($U(\theta,\theta+1)$, задача З6).

> **Определение 12.3 (уравнение правдоподобия, наблюдаемая информация).** Если $\ell_n$ дифференцируема, то уравнение $\nabla\ell_n(\theta)=U_n(\theta)=0$ называется *уравнением правдоподобия* (вклад $U_n$ — Опр. 11.8). Матрица $\mathcal J_n(\theta)=-\nabla^2\ell_n(\theta)$ — *наблюдаемая информация*.

> **Определение 12.4 (информационная матрица Фишера).** При $d\ge1$ в регулярной модели $I(\theta)=\mathbb E_\theta\bigl[\nabla\ln f(X;\theta)\nabla\ln f(X;\theta)^\top\bigr]=-\mathbb E_\theta\nabla^2\ln f(X;\theta)$ (равенство — Лемма 11.5, применённая покоординатно).

> **Определение 12.5 (идентифицируемость).** Модель *идентифицируема*, если $\theta\ne\theta'$ влечёт $f(\cdot;\theta)\ne f(\cdot;\theta')$ на множестве положительной меры.

Пример неидентифицируемой модели: $X\sim N(a+b,1)$. Правдоподобие зависит только от $a+b$, и по данным нельзя отличить $(a,b)=(0,1)$ от $(3,-2)$.

> **Определение 12.6 (расстояние Кульбака–Лейблера).** Для плотностей $g$ и $f$
> $$\mathrm{KL}(g\Vert f)=\mathbb E_g\ln\frac{g(X)}{f(X)}=\int g(x)\ln\frac{g(x)}{f(x)}\,dx .$$

> **Определение 12.7 (экспоненциальное семейство).** Семейство $f(x;\eta)=h(x)\exp\bigl(\eta^\top T(x)-A(\eta)\bigr)$, $\eta\in H\subset\mathbb R^d$ открыто, — *экспоненциальное в естественной параметризации*; $T$ — достаточная статистика (Th. 11.7), $A(\eta)=\ln\int h(x)e^{\eta^\top T(x)}dx$.

> **Определение 12.8 (псевдоистинный параметр).** Если данные имеют плотность $g$, не обязательно из модели, то *псевдоистинный параметр* — $\theta^*=\arg\min_\theta\mathrm{KL}(g\Vert f_\theta)=\arg\max_\theta\mathbb E_g\ln f(X;\theta)$.

> **Определение 12.9 (три статистики для $H_0:\theta=\theta_0$).** При $d=1$:
>
> - *Вальда* — $W=n I(\hat\theta)(\hat\theta-\theta_0)^2$;
> - *вклада* (Рао, score) — $S=U_n(\theta_0)^2/(nI(\theta_0))$;
> - *отношения правдоподобия* — $\Lambda=2\bigl[\ell_n(\hat\theta)-\ell_n(\theta_0)\bigr]$.
>
> *Интервал* соответствующего типа — множество $\theta_0$, при которых статистика не превосходит $\chi^2_{1;0.95}$.

> **Определение 12.10 (цензурирование справа).** Наблюдение *цензурировано справа* в момент $c$, если известно лишь, что величина $T>c$. При цензурировании первого типа все объекты наблюдаются до фиксированного момента $c$, и данные — пары $(\min(T_i,c),\ \mathbf 1\{T_i\le c\})$.

# 12.4 Теоремы и доказательства

## Инвариантность и неравенство Гиббса

> **Теорема 12.1 (инвариантность ОМП).** Пусть $\hat\theta$ — ОМП $\theta$ и $g:\Theta\to G$ — любая функция. Определим *индуцированное правдоподобие* $L^*(\gamma)=\sup\{L_n(\theta):g(\theta)=\gamma\}$. Тогда $g(\hat\theta)$ максимизирует $L^*$, то есть является ОМП для $\gamma=g(\theta)$.

*Доказательство.* Для любого $\gamma\in G$ имеем $L^*(\gamma)\le\sup_\theta L_n(\theta)=L_n(\hat\theta)$. С другой стороны, $\hat\theta$ участвует в супремуме, определяющем $L^*(g(\hat\theta))$, поэтому $L^*(g(\hat\theta))\ge L_n(\hat\theta)$. Значит, $L^*(g(\hat\theta))=L_n(\hat\theta)=\max_\gamma L^*(\gamma)$. $\blacksquare$

Так, ОМП $P(X=0)=e^{-\lambda}$ для Пуассона — $e^{-\bar X}$; это подтверждено прямой численной максимизацией по $\gamma$ (`check_12_theory.py`: $e^{-\bar X}={{theory:invariance.g_closed|.10f}}$, численно ${{theory:invariance.g_numeric|.10f}}$). Несмещённость при этом теряется (гл. 11: $\mathbb Ee^{-\bar X}\ne e^{-\lambda}$), а информация Фишера пересчитывается: $I_\gamma=I_\theta/g'(\theta)^2$.

> **Лемма 12.2 (неравенство Гиббса).** $\mathrm{KL}(g\Vert f)\ge0$, и равенство достигается только при $f=g$ почти всюду. Как следствие, в идентифицируемой модели
> $$\mathbb E_{\theta_0}\ln f(X;\theta)<\mathbb E_{\theta_0}\ln f(X;\theta_0)\quad\text{при }\theta\ne\theta_0$$
> (если оба математических ожидания конечны).

*Доказательство.* Функция $\ln$ строго вогнута, и по неравенству Йенсена (Th. 5.5(c))
$$-\mathrm{KL}(g\Vert f)=\mathbb E_g\ln\frac{f(X)}{g(X)}\le\ln\mathbb E_g\frac{f(X)}{g(X)}=\ln\int_{g>0}f\,dx\le\ln1=0 .$$
Равенство в неравенстве Йенсена для строго вогнутой функции возможно, только если $f(X)/g(X)$ постоянно почти наверное; тогда из $\int f=\int g=1$ эта константа равна 1. Следствие: $\mathbb E_{\theta_0}\ln f(X;\theta_0)-\mathbb E_{\theta_0}\ln f(X;\theta)=\mathrm{KL}(f_{\theta_0}\Vert f_\theta)>0$ по идентифицируемости. $\blacksquare$

Лемма объясняет метод: по ЗБЧ $\ell_n(\theta)/n\to\mathbb E_{\theta_0}\ln f(X;\theta)$ при каждом $\theta$, а предел максимален именно в $\theta_0$. Проверка в `check_12_theory.py`: явные формулы KL для экспоненциального и пуассоновского законов совпали с квадратурой и рядом (максимальная ошибка {{theory:gibbs.exponential.max_err_quad|.1e}}), а максимум $\mathbb E\ln f(X;\lambda)$ на сетке попал точно в $\lambda_0$ (рис. 12.2).

![](figures/fig02_gibbs.png)

*Рис. 12.2.* Слева — расстояния Кульбака–Лейблера от истинного закона до моделей семейства: ноль только в $\lambda_0$ (Лемма 12.2). Справа — выборочные $\ell_n(\lambda)/n$ для Exp(2) (по 5 выборок каждого объёма) и их предел $\mathbb E\ln f(X;\lambda)$ (`check_12_theory.py`, рисунок — `plot_12_figures.py`).

## Состоятельность

> **Теорема 12.3 (состоятельность ОМП).** Пусть модель идентифицируема, $X_i$ н.о.р. с плотностью $f(\cdot;\theta_0)$ и $\mathbb E_{\theta_0}\lvert\ln f(X;\theta)\rvert<\infty$ при используемых ниже $\theta$.
> **(a)** Если $\Theta$ конечно, то $P(\hat\theta_n=\theta_0)\to1$.
> **(b)** Если $\Theta\subset\mathbb R$ — интервал, $\theta_0$ — его внутренняя точка и $\theta\mapsto\ln f(x;\theta)$ вогнута при каждом $x$, то с вероятностью, стремящейся к 1, ОМП существует, и любая ОМП состоятельна.
> **(c)** (Вальд, 1949; без доказательства.) Если $\Theta$ компактно, $\ln f(x;\theta)$ непрерывна по $\theta$ и $\mathbb E\sup_\theta\lvert\ln f(X;\theta)\rvert<\infty$, то ОМП состоятельна.

*Доказательство.* **(a)** Обозначим $D_n(\theta)=\frac1n[\ell_n(\theta)-\ell_n(\theta_0)]=\frac1n\sum_i\ln\frac{f(X_i;\theta)}{f(X_i;\theta_0)}$. По ЗБЧ (Th. 9.3) $D_n(\theta)\xrightarrow{P}-\mathrm{KL}(f_{\theta_0}\Vert f_\theta)<0$ при $\theta\ne\theta_0$ (Лемма 12.2). Тогда
$$P(\hat\theta_n\ne\theta_0)\le\sum_{\theta\ne\theta_0}P\bigl(D_n(\theta)\ge0\bigr)\to0,$$
так как слагаемых конечное число.

**(b)** Зафиксируем $\varepsilon>0$ так, чтобы $\theta_0\pm\varepsilon\in\Theta$. Как в (a), $D_n(\theta_0\pm\varepsilon)$ сходятся к отрицательным числам, поэтому событие $A_n=\{\ell_n(\theta_0)>\ell_n(\theta_0-\varepsilon)\text{ и }\ell_n(\theta_0)>\ell_n(\theta_0+\varepsilon)\}$ имеет вероятность $\to1$. На $A_n$ непрерывная (вогнутая) функция $\ell_n$ достигает максимума на отрезке $[\theta_0-\varepsilon,\theta_0+\varepsilon]$ во внутренней точке $\theta'$. По вогнутости локальный максимум глобален: если бы $\ell_n(\theta'')>\ell_n(\theta')$ при $\theta''>\theta_0+\varepsilon$, то точка $\theta_0+\varepsilon$ лежала бы между $\theta'$ и $\theta''$, и по вогнутости $\ell_n(\theta_0+\varepsilon)\ge\min(\ell_n(\theta'),\ell_n(\theta''))=\ell_n(\theta')\ge\ell_n(\theta_0)$, что противоречит $A_n$. Значит, на $A_n$ ОМП существует и все ОМП лежат в $(\theta_0-\varepsilon,\theta_0+\varepsilon)$, то есть $P(\lvert\hat\theta_n-\theta_0\rvert<\varepsilon)\ge P(A_n)\to1$. $\blacksquare$

Условие (b) выполнено для всех экспоненциальных семейств в естественной параметризации (Th. 12.5), для сдвига логистического закона и закона Лапласа. Для закона Коши лог-правдоподобие не вогнуто и может иметь несколько локальных максимумов; состоятельность ОМП следует из (c) (на компакте), а на практике — из старта Ньютона в медиане (`check_12_asymptotics.py`, все $3\cdot{{asymptotics:M|grp}}$ выборок сошлись к корню с $\lvert U_n\rvert<10^{-6}$).

## Асимптотическая нормальность

> **Теорема 12.4 (асимптотическая нормальность ОМП).** Пусть $d=1$, модель регулярна (Опр. 11.8), $\theta_0$ — внутренняя точка $\Theta$, $\hat\theta_n$ — состоятельный корень уравнения правдоподобия, и в окрестности $V$ точки $\theta_0$ существует $\partial^3_\theta\ln f(x;\theta)$, причём $\lvert\partial^3_\theta\ln f(x;\theta)\rvert\le M(x)$, $\mathbb E_{\theta_0}M(X)<\infty$. Тогда
> $$\sqrt n(\hat\theta_n-\theta_0)\xrightarrow{d}N\bigl(0,\,I(\theta_0)^{-1}\bigr).$$

*Доказательство.* На событии $\{\hat\theta_n\in V\}$, вероятность которого $\to1$, разложим $U_n=\ell_n'$ по Тейлору с остаточным членом в форме Лагранжа:
$$0=\ell_n'(\hat\theta_n)=\ell_n'(\theta_0)+(\hat\theta_n-\theta_0)\ell_n''(\theta_0)+\tfrac12(\hat\theta_n-\theta_0)^2\ell_n'''(\tilde\theta_n),$$
где $\tilde\theta_n$ лежит между $\theta_0$ и $\hat\theta_n$. Отсюда
$$\sqrt n(\hat\theta_n-\theta_0)=\frac{n^{-1/2}\ell_n'(\theta_0)}{-n^{-1}\ell_n''(\theta_0)-\frac12(\hat\theta_n-\theta_0)\,n^{-1}\ell_n'''(\tilde\theta_n)} .$$
*Числитель.* $\ell_n'(\theta_0)=\sum_i\ell'(\theta_0;X_i)$ — сумма н.о.р. слагаемых со средним 0 и дисперсией $I(\theta_0)$ (Лемма 11.5). По ЦПТ (Th. 8.1) числитель $\xrightarrow{d}N(0,I(\theta_0))$.
*Знаменатель.* $-n^{-1}\ell_n''(\theta_0)\xrightarrow{P}-\mathbb E\ell''=I(\theta_0)$ по ЗБЧ и Лемме 11.5(b). Далее, $\lvert n^{-1}\ell_n'''(\tilde\theta_n)\rvert\le n^{-1}\sum_iM(X_i)\xrightarrow{P}\mathbb EM(X)<\infty$, а $\hat\theta_n-\theta_0\xrightarrow{P}0$; поэтому второе слагаемое знаменателя $\xrightarrow{P}0$, и весь знаменатель $\xrightarrow{P}I(\theta_0)>0$.
По лемме Слуцкого (Лемма 8.4) отношение сходится по распределению к $N(0,I)/I=N(0,1/I)$. $\blacksquare$

**Следствия.** (1) *Асимптотическая эффективность:* предельная дисперсия ОМП равна границе Крамера–Рао $1/(nI)$ (Th. 11.6). (2) *Стандартная ошибка:* $\mathrm{SE}(\hat\theta)=1/\sqrt{nI(\hat\theta)}$ или $1/\sqrt{\mathcal J_n(\hat\theta)}$ — по ожидаемой или наблюдаемой информации; обе состоятельны (Th. 9.8). (3) *Функции параметра:* по Th. 12.1 и дельта-методу (Th. 8.9) $\sqrt n(g(\hat\theta)-g(\theta_0))\to N(0,g'(\theta_0)^2/I(\theta_0))$. (4) *Многомерный случай* ($d>1$): $\sqrt n(\hat\theta_n-\theta_0)\to N_d(0,I(\theta_0)^{-1})$ — то же доказательство с матрицами и многомерной ЦПТ (приводим без доказательства).

**Табл. 12.1. ОМП для 13 семейств: формула против численной максимизации и `scipy.stats.fit`** (`check_12_theory.py`; одна выборка $n={{theory:n}}$ для каждого семейства; относительная ошибка).

| Семейство | ОМП | значение | числ. макс. | `scipy` |
|---|---|---|---|---|
| {{theory:families.bernoulli.label}} | $\hat p=\bar X$ | {{theory:families.bernoulli.closed.0|.4f}} | {{theory:families.bernoulli.rel_err_numeric|.0e}} | — |
| {{theory:families.geometric.label}} | $\hat p=1/\bar X$ | {{theory:families.geometric.closed.0|.4f}} | {{theory:families.geometric.rel_err_numeric|.0e}} | — |
| {{theory:families.poisson.label}} | $\hat\lambda=\bar X$ | {{theory:families.poisson.closed.0|.4f}} | {{theory:families.poisson.rel_err_numeric|.0e}} | — |
| {{theory:families.exponential.label}} | $\hat\lambda=1/\bar X$ | {{theory:families.exponential.closed.0|.4f}} | {{theory:families.exponential.rel_err_numeric|.0e}} | {{theory:families.exponential.rel_err_scipy|.0e}} |
| {{theory:families.normal.label}} | $\bar X$, $\hat\sigma^2=\frac1n\sum(X_i-\bar X)^2$ | {{theory:families.normal.closed.0|.3f}}, {{theory:families.normal.closed.1|.3f}} | {{theory:families.normal.rel_err_numeric|.0e}} | {{theory:families.normal.rel_err_scipy|.0e}} |
| {{theory:families.lognormal.label}} | среднее и дисперсия $\ln X_i$ | {{theory:families.lognormal.closed.0|.3f}}, {{theory:families.lognormal.closed.1|.3f}} | {{theory:families.lognormal.rel_err_numeric|.0e}} | {{theory:families.lognormal.rel_err_scipy|.0e}} |
| {{theory:families.laplace.label}} | медиана; $\frac1n\sum\lvert X_i-\hat m\rvert$ | {{theory:families.laplace.closed.0|.3f}}, {{theory:families.laplace.closed.1|.3f}} | {{theory:families.laplace.rel_err_numeric|.0e}} | {{theory:families.laplace.rel_err_scipy|.0e}} |
| {{theory:families.pareto.label}} | $\hat\alpha=n/\sum\ln X_i$ | {{theory:families.pareto.closed.0|.4f}} | {{theory:families.pareto.rel_err_numeric|.0e}} | {{theory:families.pareto.rel_err_scipy|.0e}} |
| {{theory:families.rayleigh.label}} | $\hat\sigma=\sqrt{\sum X_i^2/(2n)}$ | {{theory:families.rayleigh.closed.0|.4f}} | {{theory:families.rayleigh.rel_err_numeric|.0e}} | {{theory:families.rayleigh.rel_err_scipy|.0e}} |
| {{theory:families.gamma.label}} | $\ln k-\psi(k)=\ln\bar X-\overline{\ln X}$, $\hat\theta=\bar X/\hat k$ | {{theory:families.gamma.closed.0|.3f}}, {{theory:families.gamma.closed.1|.3f}} | {{theory:families.gamma.rel_err_numeric|.0e}} | {{theory:families.gamma.rel_err_scipy|.0e}} |
| {{theory:families.weibull.label}} | $\frac1k+\overline{\ln X}=\frac{\sum X_i^k\ln X_i}{\sum X_i^k}$, $\hat\lambda=(\overline{X^k})^{1/k}$ | {{theory:families.weibull.closed.0|.3f}}, {{theory:families.weibull.closed.1|.3f}} | {{theory:families.weibull.rel_err_numeric|.0e}} | {{theory:families.weibull.rel_err_scipy|.0e}} |
| {{theory:families.cauchy.label}} | корень $\sum\frac{2(X_i-\theta)}{1+(X_i-\theta)^2}=0$ | {{theory:families.cauchy.closed.0|.4f}} | {{theory:families.cauchy.rel_err_numeric|.0e}} | {{theory:families.cauchy.rel_err_scipy|.0e}} |
| {{theory:families.uniform.label}} | $\hat\theta=\max X_i$ (граница) | {{theory:families.uniform.closed.0|.4f}} | сетка | — |

Для гаммы, Вейбулла и Коши явной формулы нет: ОМП найдена методом Ньютона (сходится за несколько итераций, пример 12.1). Расхождения со `scipy` порядка $10^{-5}$–$10^{-6}$ у Вейбулла и Коши — допуск встроенного оптимизатора `scipy`, а не ошибка формулы: в найденной нами точке уравнение правдоподобия выполнено до машинной точности.

**Табл. 12.2. Информация Фишера на одно наблюдение: явная формула против $-\mathbb E\,\partial^2\ln f$** (`check_12_theory.py`; численно — центральные разности и квадратура или ряд; максимальная относительная ошибка по элементам).

| Семейство | $I(\theta)$ | значение | ошибка |
|---|---|---|---|
| {{theory:fisher.bernoulli.label}} | $1/(p(1-p))$ | {{theory:fisher.bernoulli.formula.0.0|.4f}} | {{theory:fisher.bernoulli.rel_err|.0e}} |
| {{theory:fisher.geometric.label}} | $1/(p^2(1-p))$ | {{theory:fisher.geometric.formula.0.0|.4f}} | {{theory:fisher.geometric.rel_err|.0e}} |
| {{theory:fisher.poisson.label}} | $1/\lambda$ | {{theory:fisher.poisson.formula.0.0|.4f}} | {{theory:fisher.poisson.rel_err|.0e}} |
| {{theory:fisher.exponential.label}} | $1/\lambda^2$ | {{theory:fisher.exponential.formula.0.0|.4f}} | {{theory:fisher.exponential.rel_err|.0e}} |
| {{theory:fisher.laplace_scale.label}} | $1/b^2$ | {{theory:fisher.laplace_scale.formula.0.0|.4f}} | {{theory:fisher.laplace_scale.rel_err|.0e}} |
| {{theory:fisher.pareto.label}} | $1/\alpha^2$ | {{theory:fisher.pareto.formula.0.0|.4f}} | {{theory:fisher.pareto.rel_err|.0e}} |
| {{theory:fisher.rayleigh.label}} | $4/\sigma^2$ | {{theory:fisher.rayleigh.formula.0.0|.4f}} | {{theory:fisher.rayleigh.rel_err|.0e}} |
| {{theory:fisher.cauchy.label}} | $1/2$ | {{theory:fisher.cauchy.formula.0.0|.4f}} | {{theory:fisher.cauchy.rel_err|.0e}} |
| {{theory:fisher.normal.label}} | $\operatorname{diag}\bigl(1/\sigma^2,\ 1/(2\sigma^4)\bigr)$ | {{theory:fisher.normal.formula.0.0|.4f}}; {{theory:fisher.normal.formula.1.1|.5f}} | {{theory:fisher.normal.rel_err|.0e}} |
| {{theory:fisher.gamma.label}} | $\begin{pmatrix}\psi'(k)&1/\theta\\1/\theta&k/\theta^2\end{pmatrix}$ | {{theory:fisher.gamma.formula.0.0|.4f}}, {{theory:fisher.gamma.formula.0.1|.4f}}, {{theory:fisher.gamma.formula.1.1|.4f}} | {{theory:fisher.gamma.rel_err|.0e}} |
| {{theory:fisher.weibull.label}} | $\begin{pmatrix}\frac{\pi^2/6+(1-\gamma)^2}{k^2}&-\frac{1-\gamma}\lambda\\-\frac{1-\gamma}\lambda&\frac{k^2}{\lambda^2}\end{pmatrix}$ | {{theory:fisher.weibull.formula.0.0|.4f}}, {{theory:fisher.weibull.formula.0.1|.4f}}, {{theory:fisher.weibull.formula.1.1|.4f}} | {{theory:fisher.weibull.rel_err|.0e}} |

Здесь $\gamma\approx0.5772$ — постоянная Эйлера, $\psi'$ — тригамма-функция. Для Вейбулла асимптотическая дисперсия формы $(I^{-1})_{kk}=6k^2/\pi^2$ при неизвестном масштабе (проверено в `check_12_asymptotics.py`).

**Табл. 12.3. Асимптотическая нормальность ОМП: $n\operatorname{Var}\hat\theta\cdot I(\theta)$ и асимметрия стандартизованной ошибки** (`check_12_asymptotics.py`; {{asymptotics:M|grp}} повторов, для Вейбулла {{asymptotics:weibull.rows.0.M|grp}}; предел — 1 и 0).

| Модель, параметр | $n=20$ | $n=100$ | $n=500$ | асимметрия при $n=20$ / $100$ / $500$ |
|---|---|---|---|---|
| Exp($\lambda=2$), $\lambda$ | {{asymptotics:exponential.rows.0.nvar_ratio|.3f}} | {{asymptotics:exponential.rows.1.nvar_ratio|.3f}} | {{asymptotics:exponential.rows.2.nvar_ratio|.3f}} | {{asymptotics:exponential.rows.0.z_skew|.2f}} / {{asymptotics:exponential.rows.1.z_skew|.2f}} / {{asymptotics:exponential.rows.2.z_skew|.2f}} |
| Gamma($k=3,\theta=2$), $k$ | {{asymptotics:gamma.rows.0.nvar_ratio|.3f}} | {{asymptotics:gamma.rows.1.nvar_ratio|.3f}} | {{asymptotics:gamma.rows.2.nvar_ratio|.3f}} | {{asymptotics:gamma.rows.0.z_skew|.2f}} / {{asymptotics:gamma.rows.1.z_skew|.2f}} / {{asymptotics:gamma.rows.2.z_skew|.2f}} |
| Weibull($k=1.5$), $k$ | {{asymptotics:weibull.rows.0.nvar_ratio|.3f}} | {{asymptotics:weibull.rows.1.nvar_ratio|.3f}} | {{asymptotics:weibull.rows.2.nvar_ratio|.3f}} | {{asymptotics:weibull.rows.0.z_skew|.2f}} / {{asymptotics:weibull.rows.1.z_skew|.2f}} / {{asymptotics:weibull.rows.2.z_skew|.2f}} |
| Cauchy, сдвиг: $n\operatorname{Var}$ (предел 2) | {{asymptotics:cauchy.rows.0.nvar_mle|.3f}} | {{asymptotics:cauchy.rows.1.nvar_mle|.3f}} | {{asymptotics:cauchy.rows.2.nvar_mle|.3f}} | {{asymptotics:cauchy.rows.0.z_skew|.2f}} / {{asymptotics:cauchy.rows.1.z_skew|.2f}} / {{asymptotics:cauchy.rows.2.z_skew|.2f}} |
| то же, медиана (предел $\pi^2/4\approx{{asymptotics:cauchy.avar_median|.3f}}$) | {{asymptotics:cauchy.rows.0.nvar_median|.3f}} | {{asymptotics:cauchy.rows.1.nvar_median|.3f}} | {{asymptotics:cauchy.rows.2.nvar_median|.3f}} | — |

Для экспоненциального закона известен точный закон ОМП: $\lambda S\sim\mathrm{Gamma}(n,1)$, откуда $\mathbb E\hat\lambda=\frac{n\lambda}{n-1}$ и $\operatorname{Var}\hat\lambda=\frac{n^2\lambda^2}{(n-1)^2(n-2)}$. Монте-Карло-средние и дисперсии совпали с этими формулами ($z$-сверки в приложении); то же для $\hat\sigma^2$ нормального закона ($n\hat\sigma^2/\sigma^2\sim\chi^2_{n-1}$). Асимптотика достигается медленно, если оценка скошена: для формы гаммы при $n=20$ дисперсия в {{asymptotics:gamma.rows.0.nvar_ratio|.2f}} раза больше предельной, а смещение $\hat k$ равно {{asymptotics:gamma.rows.0.bias_k|.3f}} при $k=3$. При $n=500$ остаточная асимметрия ещё различима: критерий Колмогорова на {{asymptotics:M|grp}} повторах отвергает точную нормальность для всех скошенных оценок. Это свойство конечных выборок, а не опровержение теоремы.

![](figures/fig03_asymptotic.png)

*Рис. 12.3.* Слева — стандартизованная ОМП формы гамма-распределения при $n=20,100,500$ против $N(0,1)$. Справа — $n\operatorname{Var}$ ОМП и оценки метода моментов $\tilde k=\bar X^2/\hat\sigma^2$ против их пределов $(I^{-1})_{kk}$ и $2k(k+1)$ (дельта-метод), `check_12_asymptotics.py`.

## Экспоненциальные семейства и неверная модель

> **Теорема 12.5 (ОМП в экспоненциальном семействе).** Пусть $f(x;\eta)=h(x)\exp(\eta^\top T(x)-A(\eta))$, $H$ открыто, и $\operatorname{Cov}_\eta T(X)$ невырождена. Тогда:
> **(a)** $\nabla A(\eta)=\mathbb E_\eta T(X)$, $\nabla^2A(\eta)=\operatorname{Cov}_\eta T(X)$;
> **(b)** $\ell_n$ строго вогнута, и ОМП, если существует, — единственное решение уравнения *совпадения моментов* $\mathbb E_{\hat\eta}T(X)=\overline{T}=\frac1n\sum T(X_i)$;
> **(c)** наблюдаемая информация не случайна и равна ожидаемой: $\mathcal J_n(\eta)=nI(\eta)=n\operatorname{Cov}_\eta T$.

*Доказательство.* **(a)** Из $\int h e^{\eta^\top T-A}dx=1$, дифференцируя под знаком интеграла (законно внутри $H$ — свойство преобразования Лапласа, приводим без доказательства): $\int(T-\nabla A)f\,dx=0$, то есть $\nabla A=\mathbb ET$. Дифференцируя ещё раз: $\int\bigl[(T-\nabla A)(T-\nabla A)^\top-\nabla^2A\bigr]f\,dx=0$, то есть $\nabla^2A=\operatorname{Cov}T$. **(b)** $\ell_n(\eta)=\eta^\top\sum T(X_i)-nA(\eta)+\text{const}$, $\nabla^2\ell_n=-n\operatorname{Cov}_\eta T$ — отрицательно определена, поэтому $\ell_n$ строго вогнута и стационарная точка единственна и является максимумом; уравнение $\nabla\ell_n=0$ есть $\nabla A(\eta)=\overline T$. **(c)** $-\nabla^2\ell_n=n\nabla^2A(\eta)$ не зависит от данных. $\blacksquare$

Для гаммы $T=(X,\ln X)$, и ОМП удовлетворяет $\hat k\hat\theta=\bar X$, $\psi(\hat k)+\ln\hat\theta=\overline{\ln X}$. Это проверено на выборке табл. 12.1 (невязки ниже $10^{-10}$, `check_12_theory.py`). Для нормального закона уравнения совпадения моментов дают $\bar X$ и $\hat\sigma^2$, для Пуассона и Бернулли — $\bar X$. В естественной параметризации оценка метода моментов по *достаточной* статистике $T$ совпадает с ОМП; метод моментов по другим статистикам теряет эффективность. У формы гаммы, оцениваемой по $(\bar X,\overline{X^2})$, ARE равна {{asymptotics:gamma.are_mom_vs_mle|.3f}} (рис. 12.3).

> **Теорема 12.6 (ОМП при неверной модели).** Пусть $X_i$ н.о.р. с плотностью $g$, которая может не принадлежать модели, $d=1$, $\theta^*$ — единственная внутренняя точка максимума $\mathbb E_g\ln f(X;\theta)$ (Опр. 12.8), и выполнены условия Th. 12.4 с $\mathbb E_g$ вместо $\mathbb E_{\theta_0}$. Положим $J=-\mathbb E_g\ell''(\theta^*;X)>0$ и $K=\mathbb E_g\ell'(\theta^*;X)^2$. Тогда для состоятельного корня уравнения правдоподобия
> $$\hat\theta_n\xrightarrow{P}\theta^*,\qquad \sqrt n(\hat\theta_n-\theta^*)\xrightarrow{d}N\Bigl(0,\ \frac{K}{J^2}\Bigr).$$
> Если $g=f(\cdot;\theta_0)$, то $\theta^*=\theta_0$ и $K=J=I(\theta_0)$, так что «сэндвич» $K/J^2$ совпадает с $1/I$.

*Доказательство.* Сходимость к $\theta^*$ для вогнутого $\ell$ доказывается дословно как Th. 12.3(b): в нём использовалось лишь, что $\mathbb E\ln f(X;\theta)$ строго максимально в истинной точке, а здесь это верно для $\theta^*$ по определению. Для нормальности повторим разложение из Th. 12.4. Условие первого порядка $\frac{d}{d\theta}\mathbb E_g\ln f(X;\theta)\big|_{\theta^*}=0$ и дифференцирование под знаком интеграла дают $\mathbb E_g\ell'(\theta^*;X)=0$. Поэтому числитель $n^{-1/2}\sum\ell'(\theta^*;X_i)\xrightarrow{d}N(0,K)$ по ЦПТ, а знаменатель $\xrightarrow{P}J$ по ЗБЧ. По лемме Слуцкого предел — $N(0,K/J^2)$. При $g=f_{\theta_0}$ равенство $K=J=I$ — Лемма 11.5. $\blacksquare$

Практический вывод: ОМП «по неверной модели» всё равно оценивает понятную величину $\theta^*$ — например, для модели Пуассона $\lambda^*=\mathbb EX$ при *любых* счётных данных. Но стандартная ошибка $1/\sqrt{nI}$ неверна; нужна оценка $\hat K/\hat J^2$ с $\hat J=-\frac1n\sum\ell''(\hat\theta;X_i)$, $\hat K=\frac1n\sum\ell'(\hat\theta;X_i)^2$. Табл. 12.4 и рис. 12.6 показывают обе ошибки: наивная стандартная ошибка бывает и заниженной, и завышенной.

## Проверка гипотез и интервалы: теорема Уилкса

> **Теорема 12.7 (Уилкс; эквивалентность трёх статистик).** В условиях Th. 12.4 при $\theta=\theta_0$ каждая из статистик $W$, $S$, $\Lambda$ (Опр. 12.9) сходится по распределению к $\chi^2_1$, и их попарные разности $\xrightarrow{P}0$.

*Доказательство.* *Вклад.* $S=\bigl(n^{-1/2}U_n(\theta_0)\bigr)^2/I(\theta_0)$, а $n^{-1/2}U_n(\theta_0)\to N(0,I)$ (доказательство Th. 12.4), поэтому $S\to\chi^2_1$ по Th. 9.8. *Вальд.* $W=\bigl[\sqrt{nI(\theta_0)}(\hat\theta-\theta_0)\bigr]^2\cdot I(\hat\theta)/I(\theta_0)$; первый множитель $\to\chi^2_1$ (Th. 12.4), второй $\to1$ (непрерывность $I$, вытекающая из мажоранты $M$). *Отношение правдоподобия.* Разложим $\ell_n(\theta_0)$ в точке $\hat\theta$, где $\ell_n'(\hat\theta)=0$:
$$\ell_n(\theta_0)=\ell_n(\hat\theta)+\tfrac12(\theta_0-\hat\theta)^2\ell_n''(\bar\theta_n),\qquad \Lambda=\Bigl[-\frac1n\ell_n''(\bar\theta_n)\Bigr]\cdot n(\hat\theta-\theta_0)^2 .$$
Как в доказательстве Th. 12.4, $-\frac1n\ell_n''(\bar\theta_n)=-\frac1n\ell_n''(\theta_0)+O_P(\lvert\bar\theta_n-\theta_0\rvert)\xrightarrow{P}I(\theta_0)$, поэтому $\Lambda-W\xrightarrow{P}0$. Наконец, из разложения в Th. 12.4 $\sqrt n(\hat\theta-\theta_0)=n^{-1/2}U_n(\theta_0)/I(\theta_0)+o_P(1)$, откуда $W-S\xrightarrow{P}0$. $\blacksquare$

При $d$ параметрах $\Lambda\to\chi^2_d$ (приводим без доказательства), а для гипотезы, фиксирующей $r$ из $d$ параметров, $\Lambda\to\chi^2_r$ — основа критериев отношения правдоподобия (гл. 14).

**Почему интервал отношения правдоподобия лучше.** Статистика $\Lambda$ не меняется при замене параметра $\gamma=g(\theta)$ (Th. 12.1): интервал для $g(\theta)$ — просто образ интервала для $\theta$. Статистика Вальда зависит от параметризации через $I(\hat\theta)$. Для экспоненциального закона это видно точно: $\lambda S\sim\mathrm{Gamma}(n,1)$, и покрытия всех интервалов выражаются через функцию распределения гаммы.

**Табл. 12.4. Точное покрытие 95%-х интервалов и Монте-Карло** (`check_12_asymptotics.py`; Exp — через закон $\lambda S$, Poisson — суммированием по $S\sim\text{Poisson}(n\lambda)$; MC — {{asymptotics:M|grp}} повторов, в скобках).

| Модель | $n$ | Вальд для $\lambda$ | Вальд для $1/\lambda$ | отношение правдоподобия |
|---|---|---|---|---|
| Exp($\lambda=2$) | 20 | {{asymptotics:exponential.rows.0.cover_exact.wald|.4f}} ({{asymptotics:exponential.rows.0.cover_wald.p_hat|.4f}}) | {{asymptotics:exponential.rows.0.cover_exact.wald_mean|.4f}} ({{asymptotics:exponential.rows.0.cover_wald_mean.p_hat|.4f}}) | {{asymptotics:exponential.rows.0.cover_exact.lr|.4f}} ({{asymptotics:exponential.rows.0.cover_lr.p_hat|.4f}}) |
| | 100 | {{asymptotics:exponential.rows.1.cover_exact.wald|.4f}} ({{asymptotics:exponential.rows.1.cover_wald.p_hat|.4f}}) | {{asymptotics:exponential.rows.1.cover_exact.wald_mean|.4f}} ({{asymptotics:exponential.rows.1.cover_wald_mean.p_hat|.4f}}) | {{asymptotics:exponential.rows.1.cover_exact.lr|.4f}} ({{asymptotics:exponential.rows.1.cover_lr.p_hat|.4f}}) |
| | 500 | {{asymptotics:exponential.rows.2.cover_exact.wald|.4f}} ({{asymptotics:exponential.rows.2.cover_wald.p_hat|.4f}}) | {{asymptotics:exponential.rows.2.cover_exact.wald_mean|.4f}} ({{asymptotics:exponential.rows.2.cover_wald_mean.p_hat|.4f}}) | {{asymptotics:exponential.rows.2.cover_exact.lr|.4f}} ({{asymptotics:exponential.rows.2.cover_lr.p_hat|.4f}}) |
| Poisson($\lambda=3$) | 20 | {{asymptotics:poisson.rows.0.cover_exact.wald|.4f}} ({{asymptotics:poisson.rows.0.cover_wald.p_hat|.4f}}) | — | {{asymptotics:poisson.rows.0.cover_exact.lr|.4f}} ({{asymptotics:poisson.rows.0.cover_lr.p_hat|.4f}}) |
| | 100 | {{asymptotics:poisson.rows.1.cover_exact.wald|.4f}} ({{asymptotics:poisson.rows.1.cover_wald.p_hat|.4f}}) | — | {{asymptotics:poisson.rows.1.cover_exact.lr|.4f}} ({{asymptotics:poisson.rows.1.cover_lr.p_hat|.4f}}) |

Для экспоненциального закона score-интервал для $\lambda$ совпадает с вальдовским поэлементно (проверено на всех выборках): $n(1-\lambda S/n)^2\le z^2$ и $\lvert\hat\lambda-\lambda\rvert\le z\hat\lambda/\sqrt n$ — одно и то же условие. Вальд для среднего ресурса $1/\lambda$ при $n=20$ даёт лишь {{asymptotics:exponential.rows.0.cover_exact.wald_mean|.3f}}, а интервал отношения правдоподобия одинаков в обеих параметризациях и даёт {{asymptotics:exponential.rows.0.cover_exact.lr|.3f}}. Из {{summary:n_mc_checks}} сверок Монте-Карло-частот с точными вероятностями в главе точное значение вышло за 95%-й интервал Клоппера–Пирсона в {{summary:n_not_covered}} случаях.

![](figures/fig04_wilks.png)

*Рис. 12.4.* Слева — эмпирическая функция распределения $\Lambda=2[\ell(\hat\theta)-\ell(\theta_0)]$ при $n=20$ для экспоненциального (1 параметр) и гамма (2 параметра) законов против $\chi^2_1$ и $\chi^2_2$. Справа — точное покрытие трёх 95%-х интервалов для Exp($\lambda$) как функция $n$; крестики — Монте-Карло (`check_12_asymptotics.py`).

## Где ОМП ломается

> **Утверждение 12.8 (нерегулярные модели и растущее число параметров).**
> **(a)** Для $U(0,\theta)$ ОМП $M=\max X_i$ имеет смещение $-\theta/(n+1)$, и $n(\theta-M)/\theta\xrightarrow{d}\mathrm{Exp}(1)$: скорость сходимости $1/n$, предел не нормальный.
> **(b)** (Нейман–Скотт.) Пусть $X_{i1},X_{i2}\sim N(\mu_i,\sigma^2)$, $i=1,\dots,m$, все независимы, параметры $(\mu_1,\dots,\mu_m,\sigma^2)$. Тогда ОМП $\hat\sigma^2=\frac1{4m}\sum_i(X_{i1}-X_{i2})^2$, $\mathbb E\hat\sigma^2=\sigma^2/2$, $\operatorname{Var}\hat\sigma^2=\sigma^4/(2m)$, и $\hat\sigma^2\xrightarrow{P}\sigma^2/2$ при $m\to\infty$.

*Доказательство.* **(a)** $L_n(\theta)=\theta^{-n}\mathbf 1\{\theta\ge M\}$ убывает при $\theta\ge M$, поэтому ОМП равна $M$. $P\bigl(n(\theta-M)/\theta>x\bigr)=P(M<\theta(1-x/n))=(1-x/n)^n\to e^{-x}$ при $0\le x<n$; $\mathbb EM=\frac n{n+1}\theta$ (гл. 11). **(b)** При фиксированном $\sigma^2$ максимум по $\mu_i$ достигается при $\hat\mu_i=\frac12(X_{i1}+X_{i2})$; подставив, получаем $\ell=-m\ln(2\pi\sigma^2)-\frac1{2\sigma^2}\sum_{i,j}(X_{ij}-\hat\mu_i)^2$. Максимум по $\sigma^2$ — $\hat\sigma^2=\frac1{2m}\sum_{i,j}(X_{ij}-\hat\mu_i)^2=\frac1{4m}\sum_i(X_{i1}-X_{i2})^2$. Далее $X_{i1}-X_{i2}\sim N(0,2\sigma^2)$, поэтому $(X_{i1}-X_{i2})^2=2\sigma^2\xi_i$ с $\xi_i\sim\chi^2_1$, и $\hat\sigma^2=\frac{\sigma^2}{2m}\sum_i\xi_i$. Отсюда $\mathbb E\hat\sigma^2=\sigma^2/2$, $\operatorname{Var}=\frac{\sigma^4}{4m^2}\cdot2m$, а сходимость — по ЗБЧ. $\blacksquare$

В (b) каждый новый объект приносит новый параметр $\mu_i$, и информация о каждом $\mu_i$ не растёт: условия Th. 12.4 (фиксированная размерность) нарушены. Именно поэтому в моделях со многими «мешающими» параметрами (панельные данные, эффекты пользователей в рекомендательных системах) используют условное или маргинальное правдоподобие, поправки степеней свободы или регуляризацию.

![](figures/fig05_nonregular.png)

*Рис. 12.5.* Слева — точная плотность $n(\theta-M)/\theta$ для $U(0,\theta)$ при $n=3,10,50$ и предел Exp(1) (`check_12_theory.py`: расстояние до предела убывает с $n$). Справа — задача Неймана–Скотта: средние ОМП $\hat\sigma^2$ и исправленной оценки $2\hat\sigma^2$ по Монте-Карло ({{misspec:neyman_scott.M|grp}} повторов на точку, `check_12_misspec.py`).

**Табл. 12.5. Нейман–Скотт: $\sigma^2=1$** (`check_12_misspec.py`; точные $\mathbb E\hat\sigma^2=1/2$ и $\operatorname{Var}=1/(2m)$).

| $m$ (пар) | MC среднее $\hat\sigma^2$ | MC дисперсия | точная дисперсия | среднее $2\hat\sigma^2$ |
|---|---|---|---|---|
| {{misspec:neyman_scott.rows.0.m}} | {{misspec:neyman_scott.rows.0.mc_mean|.4f}} ± {{misspec:neyman_scott.rows.0.mc_mean_se|.4f}} | {{misspec:neyman_scott.rows.0.var_mc|.5f}} | {{misspec:neyman_scott.rows.0.var_formula|.5f}} | {{misspec:neyman_scott.rows.0.corrected_mean|.4f}} |
| {{misspec:neyman_scott.rows.1.m}} | {{misspec:neyman_scott.rows.1.mc_mean|.4f}} ± {{misspec:neyman_scott.rows.1.mc_mean_se|.4f}} | {{misspec:neyman_scott.rows.1.var_mc|.6f}} | {{misspec:neyman_scott.rows.1.var_formula|.6f}} | {{misspec:neyman_scott.rows.1.corrected_mean|.4f}} |
| {{misspec:neyman_scott.rows.2.m}} | {{misspec:neyman_scott.rows.2.mc_mean|.4f}} ± {{misspec:neyman_scott.rows.2.mc_mean_se|.4f}} | {{misspec:neyman_scott.rows.2.var_mc|.7f}} | {{misspec:neyman_scott.rows.2.var_formula|.7f}} | {{misspec:neyman_scott.rows.2.corrected_mean|.4f}} |

**Табл. 12.6. Неверная модель: псевдоистинный параметр, наивная и «сэндвич»-дисперсия, покрытие 95%-х интервалов** (`check_12_misspec.py`; наивное покрытие — точно и MC в скобках, сэндвич — MC, {{misspec:M|grp}} повторов).

| Модель / данные | $\theta^*$ | $n\operatorname{Var}$: наивная / сэндвич / MC при $n=1000$ | $n$ | покрытие: наивный | сэндвич |
|---|---|---|---|---|---|
| Пуассон / NB (среднее 3, дисп. 7.5) | $\lambda^*={{misspec:poisson_nb.lam_star|.0f}}$ | {{misspec:poisson_nb.avar_naive|.2f}} / {{misspec:poisson_nb.avar_sandwich|.2f}} / {{misspec:poisson_nb.rows.2.nvar_mc|.2f}} | 20 | {{misspec:poisson_nb.rows.0.naive_exact|.3f}} ({{misspec:poisson_nb.rows.0.cover_naive.p_hat|.3f}}) | {{misspec:poisson_nb.rows.0.cover_sandwich|.3f}} |
| | | | 1000 | {{misspec:poisson_nb.rows.2.naive_exact|.3f}} ({{misspec:poisson_nb.rows.2.cover_naive.p_hat|.3f}}) | {{misspec:poisson_nb.rows.2.cover_sandwich|.3f}} |
| Exp / Gamma(2, 1) | $\lambda^*={{misspec:exp_gamma.lam_star|.2f}}$ | {{misspec:exp_gamma.avar_naive|.3f}} / {{misspec:exp_gamma.avar_sandwich|.3f}} / {{misspec:exp_gamma.rows.2.nvar_mc|.3f}} | 20 | {{misspec:exp_gamma.rows.0.naive_exact|.3f}} ({{misspec:exp_gamma.rows.0.cover_naive.p_hat|.3f}}) | {{misspec:exp_gamma.rows.0.cover_sandwich|.3f}} |
| | | | 1000 | {{misspec:exp_gamma.rows.2.naive_exact|.3f}} ({{misspec:exp_gamma.rows.2.cover_naive.p_hat|.3f}}) | {{misspec:exp_gamma.rows.2.cover_sandwich|.3f}} |
| $N(\mu,\sigma^2)$ / $t_5$, параметр $\sigma^2$ | $\sigma^{2*}={{misspec:normal_t5.sigma2_star_numeric|.4f}}$ | {{misspec:normal_t5.avar_naive|.2f}} / {{misspec:normal_t5.avar_sandwich|.2f}} / {{misspec:normal_t5.rows.2.nvar_mc|.2f}} | 20 | {{misspec:normal_t5.rows.0.cover_naive|.3f}} (MC) | {{misspec:normal_t5.rows.0.cover_sandwich|.3f}} |
| | | | 1000 | {{misspec:normal_t5.rows.2.cover_naive|.3f}} (MC) | {{misspec:normal_t5.rows.2.cover_sandwich|.3f}} |

Псевдоистинные параметры найдены численной минимизацией KL и совпали с формулами: $\lambda^*=1/\mathbb EX$ для экспоненциальной модели, $(\mu^*,\sigma^{2*})=(0,\ \nu/(\nu-2))=(0,5/3)$ для нормальной модели и данных $t_5$. Сэндвич исправляет покрытие, но для тяжёлых хвостов ($t_5$, где $\hat K$ содержит четвёртый момент) сходится медленно: {{misspec:normal_t5.rows.1.cover_sandwich|.3f}} при $n=100$.

![](figures/fig06_misspec.png)

*Рис. 12.6.* Покрытие 95%-х интервалов при неверной модели: наивная стандартная ошибка $1/\sqrt{nI(\hat\theta)}$ против «сэндвича» $\sqrt{\hat K/(n\hat J^2)}$ (`check_12_misspec.py`). Сверхдисперсия (слева) делает наивный интервал слишком узким, недодисперсия (в центре) — слишком широким.

## Вычисление ОМП: EM-алгоритм

Ньютон $\theta_{t+1}=\theta_t+\mathcal J_n(\theta_t)^{-1}U_n(\theta_t)$ и метод скоринга Фишера ($nI$ вместо $\mathcal J_n$) сходятся квадратично вблизи корня, но требуют производных и хорошего старта. Для моделей со скрытыми переменными — смесей, пропусков, цензурирования — удобнее EM.

Пусть наблюдаем $x$, а полные данные $(x,z)$ имеют плотность $p(x,z;\theta)$; $\ell(\theta)=\ln p(x;\theta)=\ln\int p(x,z;\theta)\,dz$. Шаг EM при текущем $\theta_t$:

- **E-шаг:** $Q(\theta\mid\theta_t)=\mathbb E\bigl[\ln p(x,Z;\theta)\mid x;\theta_t\bigr]$;
- **M-шаг:** $\theta_{t+1}=\arg\max_\theta Q(\theta\mid\theta_t)$.

> **Теорема 12.9 (монотонность EM).** $\ell(\theta_{t+1})\ge\ell(\theta_t)$ при каждом $t$.

*Доказательство.* Так как $p(x,z;\theta)=p(x;\theta)p(z\mid x;\theta)$, при любом $\theta$
$$\ell(\theta)=Q(\theta\mid\theta_t)-H(\theta\mid\theta_t),\qquad H(\theta\mid\theta_t)=\mathbb E\bigl[\ln p(Z\mid x;\theta)\mid x;\theta_t\bigr].$$
По Лемме 12.2 $H(\theta_t\mid\theta_t)-H(\theta\mid\theta_t)=\mathrm{KL}\bigl(p(\cdot\mid x;\theta_t)\Vert p(\cdot\mid x;\theta)\bigr)\ge0$. По определению M-шага $Q(\theta_{t+1}\mid\theta_t)\ge Q(\theta_t\mid\theta_t)$. Следовательно,
$$\ell(\theta_{t+1})-\ell(\theta_t)=\bigl[Q(\theta_{t+1}\mid\theta_t)-Q(\theta_t\mid\theta_t)\bigr]+\bigl[H(\theta_t\mid\theta_t)-H(\theta_{t+1}\mid\theta_t)\bigr]\ge0.\ \blacksquare$$

Монотонность не гарантирует глобального максимума: EM сходится к стационарной точке, которая может быть седловой или локальным максимумом (пример 12.5).

# 12.5 Рабочие формулы

**Табл. 12.7. Свойства ОМП: что гарантировано и при каких условиях** (проверки — указанные скрипты).

| Свойство | Условия | Где нарушается | Проверка |
|---|---|---|---|
| существование, единственность | вогнутое $\ell_n$ (экспоненциальные семейства) | смеси (неограниченно), $U(\theta,\theta+1)$ (не единственна) | `check_12_examples.py`, З6 |
| инвариантность $\widehat{g(\theta)}=g(\hat\theta)$ | всегда (Th. 12.1) | — | `check_12_theory.py` |
| несмещённость | обычно нет: $\hat\sigma^2$, $1/\bar X$, $\max X_i$ | — | гл. 11, `check_12_asymptotics.py` |
| состоятельность | идентифицируемость + Th. 12.3 | Нейман–Скотт, неверная модель (сходится к $\theta^*$) | `check_12_misspec.py` |
| $\sqrt n$-нормальность, дисперсия $1/(nI)$ | регулярность, фиксированная размерность (Th. 12.4) | $U(0,\theta)$: скорость $1/n$ | `check_12_asymptotics.py`, `check_12_theory.py` |
| асимптотическая эффективность | то же | неверная модель: дисперсия $K/(nJ^2)$ | `check_12_misspec.py` |
| $\Lambda\to\chi^2_d$ | то же (Th. 12.7) | параметр на границе $\Theta$ | `check_12_asymptotics.py` |

| Задача | Формула |
|---|---|
| ОМП | решить $U_n(\theta)=\sum_i\nabla\ln f(X_i;\theta)=0$; проверить, что это максимум |
| стандартная ошибка | $\mathrm{SE}=\sqrt{[nI(\hat\theta)]^{-1}_{jj}}$ или $\sqrt{[\mathcal J_n(\hat\theta)]^{-1}_{jj}}$ |
| SE функции параметра | $\lvert g'(\hat\theta)\rvert\,\mathrm{SE}(\hat\theta)$ (дельта-метод) |
| интервал LR | $\{\theta:\ 2[\ell_n(\hat\theta)-\ell_n(\theta)]\le\chi^2_{1;1-\alpha}\}$ |
| устойчивая SE | $\sqrt{\hat K/(n\hat J^2)}$, $\hat J=-\overline{\ell''}$, $\hat K=\overline{\ell'^2}$ |
| Ньютон | $\theta\leftarrow\theta+\mathcal J_n(\theta)^{-1}U_n(\theta)$ |
| цензурированная экспонента | $\hat\lambda=d/\sum_i\min(T_i,c)$, $\mathrm{SE}=\sqrt d/\sum_i\min(T_i,c)$ |

> **Когда это применимо.**
>
> - **Модель должна быть разумной.** ОМП оценивает параметр *модели*. При неверной модели оценка сходится к $\theta^*$ — «ближайшему» в смысле KL закону, — и это может быть не та величина, которая нужна. Стандартную ошибку тогда считают сэндвичем или бутстрепом (гл. 17).
> - **Регулярность.** Носитель не зависит от параметра, истинный параметр не на границе, размерность фиксирована. Иначе асимптотика другая: $U(0,\theta)$, компоненты смеси с нулевым весом, задачи с параметрами-мешками.
> - **Объём выборки.** При малых $n$ асимптотические SE и интервалы Вальда неточны, особенно для скошенных оценок (форма гаммы, Вейбулла) и в «плохой» параметризации. Интервал LR обычно надёжнее; при необходимости — точные интервалы (гл. 13) или бутстреп.
> - **Численная оптимизация.** Проверяйте сходимость (норма вклада), пробуйте несколько стартов и следите за параметрами на границе ($\sigma\to0$ в смесях).

# 12.6 Примеры

## Пример 12.1 (канонический): гамма-распределение методом Ньютона

Выборка из Gamma($k=3,\theta=2$), $n={{examples:gamma_one.n}}$ (`check_12_examples.py`, `data/gamma_one.npy`): $\bar X={{examples:gamma_one.xbar|.4f}}$, $\overline{\ln X}={{examples:gamma_one.mean_log|.4f}}$, $s=\ln\bar X-\overline{\ln X}={{examples:gamma_one.s|.5f}}$.

1. *Уравнение.* По Th. 12.5 $\hat\theta=\bar X/\hat k$, а $\hat k$ решает $\ln k-\psi(k)=s$.
2. *Старт.* Приближение Минки $k_0=\frac{3-s+\sqrt{(s-3)^2+24s}}{12s}={{examples:gamma_one.newton.0|.6f}}$.
3. *Ньютон.* $k\leftarrow k-\frac{\ln k-\psi(k)-s}{1/k-\psi'(k)}$: ${{examples:gamma_one.newton.1|.9f}}$, ${{examples:gamma_one.newton.2|.12f}}$, ${{examples:gamma_one.newton.3|.12f}}$ — изменение меньше $10^{-12}$ за {{examples:gamma_one.newton_steps_to_1e12}} шага.
4. *Ответ.* $\hat k={{examples:gamma_one.k|.4f}}$, $\hat\theta={{examples:gamma_one.theta|.4f}}$.
5. *Стандартные ошибки* по $[nI(\hat k,\hat\theta)]^{-1}$ (табл. 12.2): $\mathrm{SE}(\hat k)={{examples:gamma_one.se_k|.3f}}$, $\mathrm{SE}(\hat\theta)={{examples:gamma_one.se_theta|.3f}}$, корреляция оценок {{examples:gamma_one.corr|.3f}}. Наблюдаемая информация в точке ОМП совпала с ожидаемой (разность {{examples:gamma_one.obs_minus_exp_max|.0e}}), так как $\bar X=\hat k\hat\theta$ (Th. 12.5(c)).
6. *Сравнение.* Метод моментов даёт $\tilde k=\bar X^2/\hat\sigma^2={{examples:gamma_one.mom_k|.3f}}$, $\tilde\theta={{examples:gamma_one.mom_theta|.3f}}$.

Сильная отрицательная корреляция $\hat k$ и $\hat\theta$ означает, что по выборке лучше определено произведение $k\theta$ (среднее), чем каждый параметр по отдельности. Монте-Карло (табл. 12.3, рис. 12.3) подтверждает, что при $n=100$ величины $n\operatorname{Var}$ ОМП формы и метода моментов равны {{asymptotics:gamma.rows.1.ncov_kk|.2f}} и {{asymptotics:gamma.rows.1.nvar_mom|.2f}}, а при $n\to\infty$ отношение стремится к ARE {{asymptotics:gamma.are_mom_vs_mle|.3f}}. Теорема Уилкса для двух параметров: покрытие совместной области $\Lambda\le\chi^2_{2;0.95}$ равно {{asymptotics:gamma.rows.0.wilks2_cover|.4f}} при $n=20$ и {{asymptotics:gamma.rows.2.wilks2_cover|.4f}} при $n=500$.

## Пример 12.2 (реальные данные): копыта и α-частицы

*Данные* (опубликованные таблицы частот; приводятся как в источниках, вычислительно сверены только суммы — см. отчёт):

- Борткевич (1898): гибель кавалеристов от удара копытом в 10 корпусах прусской армии за 20 лет, $n={{examples:horse.n}}$ корпусо-лет; частоты 0, 1, 2, 3, 4 гибелей — {{examples:horse.observed.0}}, {{examples:horse.observed.1}}, {{examples:horse.observed.2}}, {{examples:horse.observed.3}}, {{examples:horse.observed.4}};
- Резерфорд и Гейгер (1910): число α-частиц за интервал 7.5 с, $n={{examples:rutherford.n}}$ интервалов, 0–14 частиц.

*Оценка.* ОМП Пуассона — $\hat\lambda=S/n$ (табл. 12.1). Интервал Вальда — $\hat\lambda\pm1.96\sqrt{\hat\lambda/n}$, интервал отношения правдоподобия — корни уравнения $2[\ell(\hat\lambda)-\ell(\lambda)]=\chi^2_{1;0.95}$ (`brentq`).

**Табл. 12.8. Пуассоновские данные: ОМП, интервалы и согласие** (`check_12_examples.py`; для χ² Пирсона редкие классы объединены, число степеней свободы = число классов − 2).

| Данные | $n$ | $S$ | $\hat\lambda$ | Вальд 95% | LR 95% | $s^2/\bar X$ | χ² (df) | $p$ |
|---|---|---|---|---|---|---|---|---|
| копыта | {{examples:horse.n}} | {{examples:horse.S}} | {{examples:horse.lam|.3f}} | [{{examples:horse.wald.0|.3f}}, {{examples:horse.wald.1|.3f}}] | [{{examples:horse.lr.0|.3f}}, {{examples:horse.lr.1|.3f}}] | {{examples:horse.var_over_mean|.3f}} | {{examples:horse.chi2|.2f}} ({{examples:horse.df}}) | {{examples:horse.pvalue|.2f}} |
| α-частицы | {{examples:rutherford.n}} | {{examples:rutherford.S}} | {{examples:rutherford.lam|.4f}} | [{{examples:rutherford.wald.0|.4f}}, {{examples:rutherford.wald.1|.4f}}] | [{{examples:rutherford.lr.0|.4f}}, {{examples:rutherford.lr.1|.4f}}] | {{examples:rutherford.var_over_mean|.3f}} | {{examples:rutherford.chi2|.2f}} ({{examples:rutherford.df}}) | {{examples:rutherford.pvalue|.2f}} |

Для копыт интервал LR асимметричен (вправо от $\hat\lambda$ шире, чем влево), как и правдоподобие на рис. 12.1; интервал Вальда симметричен по построению. При $n$ в тысячи (α-частицы) оба интервала практически совпадают. В обоих наборах отношение дисперсии к среднему близко к 1, и критерий согласия (гл. 14, 15) не отвергает пуассоновскую модель. Поэтому наивные стандартные ошибки здесь уместны (сравните со сверхдисперсией в табл. 12.6).

![](figures/fig07_poisson.png)

*Рис. 12.7.* Наблюдаемые частоты и ожидаемые частоты Пуассона с ОМП $\hat\lambda$: данные Борткевича (слева) и Резерфорда–Гейгера (справа), `check_12_examples.py`.

## Пример 12.3 (надёжность): цензурированные испытания

$n={{examples:censoring.n}}$ приборов с экспоненциальным временем жизни (средний ресурс {{examples:censoring.mean_life_true|.0f}} ч) испытывают до $c={{examples:censoring.T|.0f}}$ ч; отказы наблюдаются, остальные приборы цензурированы. Отказавший к моменту $t_i$ вносит в правдоподобие $\lambda e^{-\lambda t_i}$, доживший — $P(T>c)=e^{-\lambda c}$:
$$\ell(\lambda)=d\ln\lambda-\lambda\sum_i\min(T_i,c),\qquad \hat\lambda=\frac d{\sum_i\min(T_i,c)},\qquad \mathcal J(\hat\lambda)=\frac d{\hat\lambda^2},$$
где $d$ — число отказов. Средний ресурс оценивается как суммарное время испытаний, делённое на число отказов (Th. 12.1).

В выборке рис. 12.8 отказало $d={{examples:censoring.one.d}}$ приборов, суммарное время испытаний {{examples:censoring.one.ttt|.0f}} ч, и ОМП ресурса равна {{examples:censoring.one.mle_life|.0f}} ч. Две «естественные» оценки ошибочны: среднее время отказа только по отказавшим даёт {{examples:censoring.one.naive_fail_life|.0f}} ч, а подстановка $c$ вместо неизвестного времени жизни цензурированных — {{examples:censoring.one.naive_all_life|.0f}} ч.

**Табл. 12.9. Цензурирование: {{examples:censoring.M|grp}} повторов** (`check_12_examples.py`; смещение и RMSE интенсивности в долях истинного $\lambda$; медиана оценки ресурса в часах).

| Оценка | медиана оценки ресурса | относительное смещение $\hat\lambda$ | относительный RMSE $\hat\lambda$ |
|---|---|---|---|
| ОМП $d/\sum\min(T_i,c)$ | {{examples:censoring.mle.mean_life_median|.0f}} | {{examples:censoring.mle.bias_rel|.3f}} | {{examples:censoring.mle.rmse_rel|.3f}} |
| среднее только по отказам | {{examples:censoring.naive_fail.mean_life_median|.0f}} | {{examples:censoring.naive_fail.bias_rel|.3f}} | {{examples:censoring.naive_fail.rmse_rel|.3f}} |
| цензурированные как отказы | {{examples:censoring.naive_all.mean_life_median|.0f}} | {{examples:censoring.naive_all.bias_rel|.3f}} | {{examples:censoring.naive_all.rmse_rel|.3f}} |

Доля отказов по Монте-Карло {{examples:censoring.d.p_hat|.4f}} против точной $1-e^{-\lambda c}={{examples:censoring.p_fail|.4f}}$. Интервал Вальда по наблюдаемой информации накрыл истинное $\lambda$ в {{examples:censoring.wald_cover|pct}} случаев. Цензурирование стоит информации: асимптотическая дисперсия $\hat\lambda$ в $1/(1-e^{-\lambda c})={{examples:censoring.avar_rel|.3f}}$ раза больше, чем без цензурирования, — ровно во столько раз меньше отказов наблюдается.

![](figures/fig08_censoring.png)

*Рис. 12.8.* Слева — одна выборка: отказы (×) и цензурированные приборы (○) в момент $c={{examples:censoring.T|.0f}}$ ч. Справа — распределения трёх оценок среднего ресурса по {{examples:censoring.M|grp}} повторам (`check_12_examples.py`).

## Пример 12.4 (временной ряд): авторегрессия AR(1)

Для гауссовского AR(1) $X_t=\varphi X_{t-1}+\varepsilon_t$, $\varepsilon_t\sim N(0,\sigma^2)$, с плотностью $X_1\sim N(0,\sigma^2/(1-\varphi^2))$ правдоподобие раскладывается по цепному правилу на произведение условных плотностей:
$$\ell(\varphi,\sigma^2)=\underbrace{\tfrac12\ln(1-\varphi^2)-\tfrac{(1-\varphi^2)X_1^2}{2\sigma^2}}_{\text{первое наблюдение}}-\tfrac n2\ln(2\pi\sigma^2)-\tfrac1{2\sigma^2}\sum_{t=2}^n(X_t-\varphi X_{t-1})^2 .$$
Без первого слагаемого (*условная ОМП*) максимум по $\varphi$ — МНК: $\hat\varphi=\sum X_tX_{t-1}/\sum X_{t-1}^2$. Точная ОМП учитывает первое наблюдение; профилируя по $\sigma^2$, мы максимизировали $\frac12\ln(1-\varphi^2)-\frac n2\ln Q(\varphi)$ на сетке с параболическим уточнением. Оценка Юла–Уокера делит на $\sum X_t^2$ по всем $t$. Асимптотическая дисперсия всех трёх оценок равна $(1-\varphi^2)/n$ (приводим без доказательства; гл. 20).

**Табл. 12.10. AR(1), $\varphi=0.7$: три оценки** (`check_12_examples.py`; по {{examples:ar1.rows.0.M|grp}} рядов; покрытие — интервал $\hat\varphi\pm1.96\sqrt{(1-\hat\varphi^2)/n}$).

| $n$ | смещение: усл. / точн. / ЮУ | RMSE: усл. / точн. / ЮУ | $n\operatorname{Var}$ точной (предел {{examples:ar1.rows.0.avar|.2f}}) | покрытие: усл. / точн. / ЮУ |
|---|---|---|---|---|
| {{examples:ar1.rows.0.n}} | {{examples:ar1.rows.0.cond.bias|.4f}} / {{examples:ar1.rows.0.exact.bias|.4f}} / {{examples:ar1.rows.0.yw.bias|.4f}} | {{examples:ar1.rows.0.cond.rmse|.4f}} / {{examples:ar1.rows.0.exact.rmse|.4f}} / {{examples:ar1.rows.0.yw.rmse|.4f}} | {{examples:ar1.rows.0.exact.nvar|.3f}} | {{examples:ar1.rows.0.cond.cover|.3f}} / {{examples:ar1.rows.0.exact.cover|.3f}} / {{examples:ar1.rows.0.yw.cover|.3f}} |
| {{examples:ar1.rows.1.n}} | {{examples:ar1.rows.1.cond.bias|.4f}} / {{examples:ar1.rows.1.exact.bias|.4f}} / {{examples:ar1.rows.1.yw.bias|.4f}} | {{examples:ar1.rows.1.cond.rmse|.4f}} / {{examples:ar1.rows.1.exact.rmse|.4f}} / {{examples:ar1.rows.1.yw.rmse|.4f}} | {{examples:ar1.rows.1.exact.nvar|.3f}} | {{examples:ar1.rows.1.cond.cover|.3f}} / {{examples:ar1.rows.1.exact.cover|.3f}} / {{examples:ar1.rows.1.yw.cover|.3f}} |
| {{examples:ar1.rows.2.n}} | {{examples:ar1.rows.2.cond.bias|.4f}} / {{examples:ar1.rows.2.exact.bias|.4f}} / {{examples:ar1.rows.2.yw.bias|.4f}} | {{examples:ar1.rows.2.cond.rmse|.4f}} / {{examples:ar1.rows.2.exact.rmse|.4f}} / {{examples:ar1.rows.2.yw.rmse|.4f}} | {{examples:ar1.rows.2.exact.nvar|.3f}} | {{examples:ar1.rows.2.cond.cover|.3f}} / {{examples:ar1.rows.2.exact.cover|.3f}} / {{examples:ar1.rows.2.yw.cover|.3f}} |

Все три оценки смещены вниз. При известном нулевом среднем смещение условной ОМП — порядка $-2\varphi/n$ (при $n=50$ это {{examples:ar1.rows.0.bias_approx|.4f}}); если среднее оценивается, то $-(1+3\varphi)/n$ (Кендалл; обе формулы приводим без доказательства). Смещение быстро исчезает с ростом $n$. Условная и точная ОМП различаются на ряде не больше чем на {{examples:ar1.rows.2.max_abs_cond_minus_exact|.4f}} при $n=1000$: вклад одного наблюдения в $\ell$ — $O(1)$ против $O(n)$. Юла–Уокера смещена сильнее при малых $n$. Сверка с `statsmodels`: `AutoReg(lags=1, trend="n")` на одном ряде даёт $\hat\varphi={{examples:ar1.statsmodels_phi|.10f}}$, наша формула — ${{examples:ar1.own_phi|.10f}}$.

## Пример 12.5 (ML): EM для смеси нормальных законов

Смесь $0.4\,N(-1,0.6^2)+0.6\,N(2,1)$, $n={{examples:mixture.n}}$. Скрытая переменная $Z_i\in\{1,2\}$ — номер компоненты. E-шаг вычисляет *ответственности* $\gamma_{ik}=P(Z_i=k\mid x_i;\theta_t)$; M-шаг — взвешенные ОМП: $w_k=\frac1n\sum_i\gamma_{ik}$, $\mu_k=\frac{\sum_i\gamma_{ik}x_i}{\sum_i\gamma_{ik}}$, $\sigma_k^2=\frac{\sum_i\gamma_{ik}(x_i-\mu_k)^2}{\sum_i\gamma_{ik}}$. Это мягкий вариант k-средних (гл. 34).

**Табл. 12.11. EM из четырёх стартов** (`check_12_examples.py`; итерации — до изменения $\ell$ меньше $10^{-8}$).

| Старт: $w_1$; $\mu_1,\mu_2$; $\sigma_1,\sigma_2$ | итераций | $\ell$ в пределе | мин. приращение $\ell$ за шаг |
|---|---|---|---|
| {{examples:mixture.runs.0.start.0.0|.1f}}; {{examples:mixture.runs.0.start.1.0|.1f}}, {{examples:mixture.runs.0.start.1.1|.1f}}; {{examples:mixture.runs.0.start.2.0|.1f}}, {{examples:mixture.runs.0.start.2.1|.1f}} | {{examples:mixture.runs.0.iters_to_1e8}} | {{examples:mixture.runs.0.loglik|.4f}} | {{examples:mixture.runs.0.min_increment|.0e}} |
| {{examples:mixture.runs.1.start.0.0|.1f}}; {{examples:mixture.runs.1.start.1.0|.1f}}, {{examples:mixture.runs.1.start.1.1|.1f}}; {{examples:mixture.runs.1.start.2.0|.1f}}, {{examples:mixture.runs.1.start.2.1|.1f}} | {{examples:mixture.runs.1.iters_to_1e8}} | {{examples:mixture.runs.1.loglik|.4f}} | {{examples:mixture.runs.1.min_increment|.0e}} |
| {{examples:mixture.runs.2.start.0.0|.1f}}; {{examples:mixture.runs.2.start.1.0|.1f}}, {{examples:mixture.runs.2.start.1.1|.1f}}; {{examples:mixture.runs.2.start.2.0|.1f}}, {{examples:mixture.runs.2.start.2.1|.1f}} | {{examples:mixture.runs.2.iters_to_1e8}} | {{examples:mixture.runs.2.loglik|.4f}} | {{examples:mixture.runs.2.min_increment|.0e}} |
| $\min x$, $\max x$; $\sigma=0.3$ | {{examples:mixture.runs.3.iters_to_1e8}} | {{examples:mixture.runs.3.loglik|.4f}} | {{examples:mixture.runs.3.min_increment|.0e}} |

Все старты пришли в одну точку: $\hat w_1={{examples:mixture.best.w.0|.3f}}$, $\hat\mu=({{examples:mixture.best.m.0|.3f}},\ {{examples:mixture.best.m.1|.3f}})$, $\hat\sigma=({{examples:mixture.best.s.0|.3f}},\ {{examples:mixture.best.s.1|.3f}})$. `sklearn.mixture.GaussianMixture` (10 стартов) даёт те же параметры с точностью {{examples:mixture.max_param_diff_sklearn|.0e}}. На каждой из итераций $\ell$ не убывала (Th. 12.9): отрицательные «приращения» порядка $10^{-13}$ — ошибки округления. Старт 2 почти симметричен, и около сотни итераций EM стоит у седловой точки, где обе компоненты почти одинаковы (рис. 12.9 в центре).

*Правдоподобие не ограничено.* Поместим в точку $x_1$ компоненту с весом 0.01 и $\sigma_1\to0$: $\ell$ растёт как $-\ln\sigma_1$ и при $\sigma_1=10^{-50}$ равна {{examples:mixture.singular.3.loglik|.1f}} — больше, чем {{examples:mixture.best.loglik|.1f}} в найденной точке. Глобальной ОМП нет, и «ОМП смеси» — это разумный локальный максимум. На практике $\sigma_k$ ограничивают снизу или добавляют априорное распределение (гл. 33).

*Точность.* По {{examples:mixture.accuracy.0.M}} повторам $\mathrm{sd}(\hat\mu_1)$ равно {{examples:mixture.accuracy.0.m1_sd|.4f}} при $n={{examples:mixture.accuracy.0.n}}$ и {{examples:mixture.accuracy.1.m1_sd|.4f}} при $n={{examples:mixture.accuracy.1.n}}$. Величина $\sqrt n\,\mathrm{sd}$ почти постоянна ({{examples:mixture.accuracy.0.sqrt_n_sd_m1|.2f}} и {{examples:mixture.accuracy.1.sqrt_n_sd_m1|.2f}}), как и предсказывает Th. 12.4.

![](figures/fig09_em.png)

*Рис. 12.9.* EM для смеси двух нормальных законов: подгонка (слева); лог-правдоподобие по итерациям из четырёх стартов (в центре); неограниченный рост $\ell$, когда компонента садится на точку данных и $\sigma_1\to0$ (справа), `check_12_examples.py`.

# 12.7 Типичные ошибки

1. **«ОМП несмещённа».** Нет: $\hat\sigma^2=\frac1n\sum(X_i-\bar X)^2$, $1/\bar X$, $\max X_i$ смещены. Гарантии ОМП — асимптотические.
2. **«Правдоподобие — это вероятность параметра».** $L_n(\theta)$ — вероятность *данных* при $\theta$; распределение на $\theta$ появляется только в байесовском подходе (гл. 33).
3. **Стандартная ошибка по неверной модели.** Пуассоновская SE для сверхдисперсных счётных данных занижена (покрытие {{misspec:poisson_nb.rows.2.naive_exact|.2f}} вместо 0.95 в табл. 12.6). Проверяйте $s^2/\bar X$ или используйте сэндвич.
4. **Интервал Вальда в плохой параметризации.** Для среднего ресурса $1/\lambda$ при $n=20$ покрытие {{asymptotics:exponential.rows.0.cover_exact.wald_mean|.3f}}. Интервал LR инвариантен.
5. **Цензурированные данные как полные.** Отбрасывание или подстановка момента цензурирования смещает оценки в разы (табл. 12.9).
6. **Доверие к одному запуску оптимизатора.** У смесей и других невогнутых задач — локальные максимумы, седловые точки и вырожденные решения с $\sigma\to0$.
7. **Асимптотика вне её условий.** Параметр на границе, носитель зависит от параметра, число параметров растёт с $n$ (Нейман–Скотт) — Th. 12.4 неприменима.
8. **«Метод моментов так же хорош».** Только если моменты — достаточные статистики экспоненциального семейства; для формы гаммы ARE равна {{asymptotics:gamma.are_mom_vs_mle|.2f}}.

# 12.8 Задачи

**Вычислительные (с ответами; проверка — `check_12_problems.py`).**

**З1.** Число попыток до первого успеха: {{problems:Z1.data.0}}, {{problems:Z1.data.1}}, {{problems:Z1.data.2}}, {{problems:Z1.data.3}}, {{problems:Z1.data.4}}, {{problems:Z1.data.5}}, {{problems:Z1.data.6}}, {{problems:Z1.data.7}}, {{problems:Z1.data.8}}, {{problems:Z1.data.9}}. Найдите ОМП $p$ и её стандартную ошибку.
*Ответ.* $\hat p=1/\bar X={{problems:Z1.p|.4f}}$, $\mathrm{SE}=\sqrt{\hat p^2(1-\hat p)/n}={{problems:Z1.se|.4f}}$.

**З2.** Закон Рэлея $f(x;\sigma)=\frac x{\sigma^2}e^{-x^2/(2\sigma^2)}$, выборка {{problems:Z2.data.0}}, {{problems:Z2.data.1}}, {{problems:Z2.data.2}}, {{problems:Z2.data.3}}, {{problems:Z2.data.4}}, {{problems:Z2.data.5}}, {{problems:Z2.data.6}}, {{problems:Z2.data.7}}. Найдите $\hat\sigma$ и SE.
*Ответ.* $\hat\sigma=\sqrt{\sum x_i^2/(2n)}={{problems:Z2.sigma|.4f}}$; $I(\sigma)=4/\sigma^2$, $\mathrm{SE}=\hat\sigma/(2\sqrt n)={{problems:Z2.se|.4f}}$.

**З3.** Испытано {{problems:Z3.n}} приборов, {{problems:Z3.d}} отказали, суммарное время испытаний {{problems:Z3.ttt|.0f}} ч (экспоненциальная модель). Оцените интенсивность отказов и средний ресурс с SE.
*Ответ.* $\hat\lambda={{problems:Z3.lam|.3e}}$ ч⁻¹ (SE {{problems:Z3.se_lam|.2e}}); ресурс {{problems:Z3.mean_life|.0f}} ч, SE по дельта-методу $\approx$ {{problems:Z3.se_mean_life|.0f}} ч.

**З4.** Данные Борткевича: $S={{problems:Z4.S}}$ за $n={{problems:Z4.n}}$. Постройте 95%-й интервал отношения правдоподобия для $\lambda$ и проверьте $H_0:\lambda=0.5$.
*Ответ.* $[{{problems:Z4.lr_ci.0|.4f}},\ {{problems:Z4.lr_ci.1|.4f}}]$; $\Lambda={{problems:Z4.lr_stat_05|.3f}}$, $p={{problems:Z4.pvalue_05|.4f}}$ — $H_0$ отвергается на уровне 0.05.

**З5.** Наработки до отказа (ч): {{problems:Z5.data.0|.0f}}, {{problems:Z5.data.1|.0f}}, {{problems:Z5.data.2|.0f}}, {{problems:Z5.data.3|.0f}}, {{problems:Z5.data.4|.0f}}, {{problems:Z5.data.5|.0f}}, {{problems:Z5.data.6|.0f}}, {{problems:Z5.data.7|.0f}}. Найдите ОМП параметров Вейбулла.
*Ответ.* $\hat k={{problems:Z5.k|.3f}}$, $\hat\lambda={{problems:Z5.lam|.1f}}$ ч; `scipy.stats.weibull_min.fit`: {{problems:Z5.scipy_k|.3f}}, {{problems:Z5.scipy_lam|.1f}}. Так как $\hat k>1$, интенсивность отказов растёт со временем (износ).

**З6.** $X_i\sim U(\theta,\theta+1)$, выборка {{problems:Z6.data.0}}, {{problems:Z6.data.1}}, {{problems:Z6.data.2}}, {{problems:Z6.data.3}}, {{problems:Z6.data.4}}. Найдите все ОМП $\theta$.
*Ответ.* $L(\theta)=1$ при $\max x_i-1\le\theta\le\min x_i$, иначе 0; ОМП — любая точка отрезка $[{{problems:Z6.lo|.2f}},\ {{problems:Z6.hi|.2f}}]$.

**Концептуальные (с указаниями).**

**К1.** Покажите, что для нормального закона с известной дисперсией ОМП $\mu$ — эффективная несмещённая оценка, а для закона Лапласа ОМП сдвига — медиана. Какая из этих оценок робастнее? *Указание:* $\sum\lvert x_i-m\rvert$ минимизируется медианой; сравните с гл. 11, табл. 11.6.

**К2.** Почему ОМП для $U(0,\theta)$ «бьёт» границу Крамера–Рао, а ОМП для экспоненциального закона — нет? *Указание:* условие R1 Опр. 11.8.

**К3.** Покажите, что минимизация кросс-энтропии $-\frac1n\sum\ln f(x_i;\theta)$ в машинном обучении — это ОМП, а её предел при $n\to\infty$ — $\mathrm{KL}(g\Vert f_\theta)+\text{const}$. *Указание:* Опр. 12.8.

**К4.** Почему логистическая регрессия и пуассоновская регрессия обычно сходятся методом Ньютона из любой точки, а смесь нормальных законов — нет? *Указание:* Th. 12.5(b).

**К5.** Объясните, почему интервал отношения правдоподобия для $e^{-\lambda}$ — образ интервала для $\lambda$, а интервал Вальда — нет. *Указание:* Th. 12.1 и Опр. 12.9.

**Продвинутые (без ответов).**

**П1.** Выведите ОМП и асимптотическую ковариационную матрицу для двухпараметрического экспоненциального закона со сдвигом $f(x)=\lambda e^{-\lambda(x-a)}$, $x\ge a$. Какие из утверждений Th. 12.4 выполняются для $\hat\lambda$, а какие — для $\hat a$? Проверьте Монте-Карло.

**П2.** Докажите, что для Коши со сдвигом и масштабом информационная матрица диагональна, и найдите её. Проверьте численно, как часто уравнение правдоподобия для сдвига имеет несколько корней при $n=5,10,20$.

**П3 (мини-проект).** Реализуйте EM для смеси $K$ пуассоновских законов и примените к данным со сверхдисперсией. Выберите $K$ по информационному критерию $\mathrm{AIC}=2(\text{число параметров})-2\ell$ и сравните с отрицательным биномиальным законом.

# 12.9 Вопросы для самопроверки

1. Чем правдоподобие отличается от плотности? Почему умножение $L_n$ на константу не меняет ОМП?
2. Как неравенство Гиббса объясняет, почему максимизация правдоподобия находит истинный параметр?
3. Сформулируйте условия и идею доказательства асимптотической нормальности ОМП. Где используется лемма Слуцкого?
4. Что такое наблюдаемая и ожидаемая информация? Когда они совпадают?
5. Сформулируйте теорему Уилкса. Почему интервал отношения правдоподобия инвариантен к параметризации, а интервал Вальда — нет?
6. Что оценивает ОМП, если модель неверна? Как тогда считать стандартную ошибку?
7. Приведите три примера, где ОМП ведёт себя «неправильно», и объясните, какое условие нарушено в каждом.
8. Как записать правдоподобие для цензурированных наблюдений?
9. Почему EM не уменьшает правдоподобие? Почему он может не найти глобальный максимум?

# 12.10 Что дальше

- **Гл. 13** — доверительные интервалы: Вальд, отношение правдоподобия и точные интервалы; что именно означает «95%» (покрытие из табл. 12.4).
- **Гл. 14** — проверка гипотез: критерии Вальда, Рао и отношения правдоподобия как частные случаи Th. 12.7; лемма Неймана–Пирсона.
- **Гл. 15–16** — критерии $t$ и $\chi^2$, согласие с распределением (критерий Пирсона из примера 12.2).
- **Гл. 17** — бутстреп: стандартные ошибки и интервалы без формулы для $I(\theta)$ и без веры в модель.
- **Гл. 20** — оценка моделей ARMA методом максимального правдоподобия (пример 12.4).
- **Гл. 30** — регрессия: МНК как ОМП для гауссовского шума, логистическая регрессия.
- **Гл. 33–34** — байесовский вывод (правдоподобие × априорное распределение) и кластеризация смесями (пример 12.5).

# Приложение: воспроизводимость

**Табл. 12.12. Сводка проверок главы** (собирается `render_chapter.py` из `results/*.json`).

| Показатель | Значение |
|---|---|
| ОМП 13 семейств против численной максимизации и `scipy`, информация Фишера, KL, инвариантность (`check_12_theory.py`) | {{theory:total_checked}}, нарушений {{theory:total_violations}} |
| асимптотика: дельта-метод для метода моментов, Вейбулл, сходимость Ньютона для Коши (`check_12_asymptotics.py`) | {{asymptotics:total_checked}}, нарушений {{asymptotics:total_violations}} |
| неверная модель: псевдоистинные параметры (`check_12_misspec.py`) | {{misspec:total_checked}}, нарушений {{misspec:total_violations}} |
| примеры: суммы данных, EM-монотонность, `sklearn`, `statsmodels` (`check_12_examples.py`) | {{examples:total_checked}}, нарушений {{examples:total_violations}} |
| ответы к задачам: сверка со `scipy` (`check_12_problems.py`) | {{problems:total_checked}}, нарушений {{problems:total_violations}} |
| сверки «частота против точной вероятности» (MC) | {{summary:n_mc_checks}} |
| из них точное значение вне 95% CI | {{summary:n_not_covered}} (ожидаемо ≈ {{summary:expected_not_covered|.1f}}) |
| $z$-сверки средних и дисперсий оценок | {{summary:n_z_checks}}, из них $\lvert z\rvert>1.96$: {{summary:n_z_outside}} (ожидаемо ≈ {{summary:expected_z_outside|.1f}}) |
| максимальный $\lvert z\rvert$ | {{summary:max_abs_z_moments|.2f}} |

Все сверки перечислены в `results/summary.json`. Выходов $\lvert z\rvert>1.96$ больше ожидаемого ($p={{summary:pvalue_excess_z|.2f}}$); три из четырёх приходятся на задачу Неймана–Скотта (табл. 12.5), где среднее и дисперсия оценки считаются по одной и той же выборке и поэтому зависимы. Формулы $\mathbb E\hat\sigma^2$ и $\operatorname{Var}\hat\sigma^2$ там выведены точно (Утв. 12.8(b)). Сиды не подбирались.
