---
title: "Глава 13. Доверительные интервалы"
subtitle: "Что они реально значат (и чего не значат)"
lang: ru
---

> **Как читать эту главу.** Как и в гл. 1–12, каждое число в тексте, таблицах и подписях получено скриптом из `scripts/` и подставлено автоматически из `results/*.json`. Покрытие интервала — вероятность, — поэтому мы проверяем его двумя способами: *точно*, суммированием или интегрированием по закону данных (где это возможно), и Монте-Карло ($\ge10^4$ повторов). Каждая частота Монте-Карло сверена с точным значением 95%-м интервалом Клоппера–Пирсона — тем самым, который строится в этой главе. Результаты, приведённые без доказательства, помечены.

# 13.1 Цели обучения и пререквизиты

После этой главы вы сможете:

- формулировать, что *гарантирует* доверительный интервал (вероятность накрытия до получения данных), и не путать это с вероятностью того, что параметр лежит в уже посчитанном интервале;
- строить точные интервалы методом центральной статистики и обращением функции распределения ($t$, $\chi^2$, Клоппер–Пирсон, Гарвуд, порядковые статистики) и доказывать их уровень;
- выбирать интервал для доли и счёта (Уилсон, Агрести–Коулл, Джеффрис вместо Вальда), считая точное покрытие;
- различать доверительный интервал, интервал предсказания, толерантный и байесовский интервалы;
- учитывать множественность (Бонферрони, Шидак) и зависимость наблюдений (долгосрочная дисперсия, батч-средние, Ньюи–Уэст);
- проверять любое утверждение о покрытии симуляцией.

**Пререквизиты:** гл. 5 — неравенство Йенсена и моменты; гл. 7 — нормальный, биномиальный, пуассоновский, гамма- и бета-законы; гл. 8 — ЦПТ (Th. 8.1), лемма Слуцкого (Лемма 8.4), ЦПТ для AR(1) (Th. 8.10), долгосрочная дисперсия (Опр. 8.6); гл. 9 — ЗБЧ; гл. 11 — дисперсия $s^2$ (Th. 11.3); гл. 12 — интервалы Вальда и отношения правдоподобия (Опр. 12.9, Th. 12.7).

# 13.2 Мотивация

Точечная оценка без меры точности почти бесполезна. «Средний прирост сна — {{examples:sleep.mean|.2f}} часа» ничего не говорит о том, можно ли верить хотя бы первой цифре. Доверительный интервал отвечает на вопрос «насколько мы можем ошибаться» в форме, которую можно проверить: *процедура* построения интервала должна накрывать истинный параметр в заданной доле повторений эксперимента.

Именно это слово — *процедура* — источник самой частой ошибки в статистике. Посмотрите на рис. 13.1 слева: 100 выборок из одного и того же закона, 100 разных 95%-х интервалов. Около 95 из них накрывают истинное $\mu$, а про каждый конкретный интервал нельзя сказать «он накрывает $\mu$ с вероятностью 0.95»: он либо накрывает, либо нет. Справа — пример, где после получения данных мы *точно знаем*, что 50%-й интервал накрыл параметр. Значит, «уровень доверия» и «уверенность в данном интервале» — разные вещи (Утв. 13.11).

Вторая проблема — интервалы, которые обещают 95%, а дают меньше. Интервал Вальда для доли $\hat p\pm1.96\sqrt{\hat p(1-\hat p)/n}$ стоит во всех учебниках, но при $n=50$ его покрытие опускается до {{binomial:table.2.wald.min|.2f}} (рис. 13.3). Интервал для среднего по автокоррелированному ряду при $\varphi=0.9$ накрывает истину в {{examples:ar1.rows.5.naive|pct}} случаев (рис. 13.7). В этой главе мы научимся строить интервалы, уровень которых доказан, и проверять уровень любого интервала.

![](figures/fig01_ribbon.png)

*Рис. 13.1.* Слева — 95%-е $t$-интервалы по 100 независимым выборкам объёма $n=10$ из $N(10,2^2)$; красные не накрыли $\mu$. Справа — пример Уэлча: интервал $[\min(X_1,X_2),\max(X_1,X_2)]$ для $X_i\sim U(\theta-\frac12,\theta+\frac12)$ накрывает $\theta$ с вероятностью ровно 1/2, но при размахе $r\ge\frac12$ — наверняка (`check_13_theory.py`, {{theory:M|grp}} повторов).

# 13.3 Определения

> **Определение 13.1 (доверительное множество и интервал).** Пусть $X$ — данные с законом $P_\theta$, $\theta\in\Theta$, и $g(\theta)$ — оцениваемая величина. *Доверительное множество уровня $1-\alpha$* — отображение $C(X)$ (множество, зависящее только от данных) такое, что
> $$P_\theta\bigl(g(\theta)\in C(X)\bigr)\ge1-\alpha\quad\text{при всех }\theta\in\Theta .$$
> Если $C(X)=[L(X),U(X)]$, это *доверительный интервал*; если $C=[L,\infty)$ или $(-\infty,U]$ — *односторонняя граница*.

> **Определение 13.2 (функция покрытия; точный, консервативный, асимптотический).** *Функция покрытия* — $\kappa(\theta)=P_\theta(g(\theta)\in C(X))$; *коэффициент доверия* — $\inf_\theta\kappa(\theta)$. Интервал *точный*, если $\kappa(\theta)=1-\alpha$ при всех $\theta$; *консервативный*, если $\kappa(\theta)\ge1-\alpha$; *асимптотический*, если $\kappa_n(\theta)\to1-\alpha$ при $n\to\infty$ для каждого $\theta$.

Случайны концы интервала, а не параметр. Утверждение $P_\theta(\theta\in C(X))\ge0.95$ относится к закону данных *до* наблюдения.

> **Определение 13.3 (центральная статистика).** Функция $Q(X,\theta)$ — *центральная статистика* (pivot), если её закон не зависит от $\theta$.

> **Определение 13.4 (законы $\chi^2$ и Стьюдента).** Если $Z_1,\dots,Z_k$ н.о.р. $N(0,1)$, то $V=\sum Z_i^2\sim\chi^2_k$. Если $Z\sim N(0,1)$ и $V\sim\chi^2_k$ независимы, то $T=Z/\sqrt{V/k}\sim t_k$ (закон Стьюдента с $k$ степенями свободы). Квантили обозначаем $\chi^2_{k;q}$ и $t_{k;q}$.

> **Определение 13.5 (интервал предсказания).** Интервал $[L(X),U(X)]$ — *интервал предсказания уровня $1-\alpha$* для будущего наблюдения $Y$, если $P(L(X)\le Y\le U(X))\ge1-\alpha$. Вероятность берётся по совместному закону $(X,Y)$.

> **Определение 13.6 (толерантный интервал).** Интервал $[L,U]$ — *толерантный с долей $\beta$ и уверенностью $\gamma$*, если $P\bigl(F(U)-F(L^-)\ge\beta\bigr)\ge\gamma$, где $F$ — функция распределения одного наблюдения: с вероятностью не меньше $\gamma$ интервал содержит не меньше доли $\beta$ закона.

> **Определение 13.7 (байесовский достоверный интервал).** Если параметру приписано априорное распределение $\pi$, то $[L(x),U(x)]$ — *достоверный интервал уровня $1-\alpha$*, если $P(\theta\in[L(x),U(x)]\mid X=x)=1-\alpha$ по апостериорному закону (гл. 33).

> **Определение 13.8 (одновременные интервалы).** Интервалы $C_1,\dots,C_k$ для $g_1(\theta),\dots,g_k(\theta)$ имеют *одновременный уровень* $1-\alpha$, если $P_\theta(g_j(\theta)\in C_j\ \forall j)\ge1-\alpha$.

# 13.4 Теоремы и доказательства

## Центральные статистики

> **Теорема 13.1 (метод центральной статистики).** Пусть $Q(X,\theta)$ — центральная статистика с функцией распределения $G$, и $a\le b$ таковы, что $P(a\le Q\le b)=1-\alpha$. Тогда $C(X)=\{\theta:\ a\le Q(X,\theta)\le b\}$ — точное доверительное множество уровня $1-\alpha$. Если $Q$ монотонна по $\theta$, то $C(X)$ — интервал.

*Доказательство.* $\theta\in C(X)\iff a\le Q(X,\theta)\le b$, поэтому $P_\theta(\theta\in C(X))=P_\theta(a\le Q(X,\theta)\le b)=1-\alpha$, так как закон $Q(X,\theta)$ при истинном $\theta$ — это $G$ при любом $\theta$. Если $Q$ монотонна по $\theta$, то прообраз отрезка $[a,b]$ — промежуток. $\blacksquare$

> **Лемма 13.2 (Фишер).** Пусть $X_1,\dots,X_n$ н.о.р. $N(\mu,\sigma^2)$, $n\ge2$. Тогда $\bar X$ и $s^2$ независимы, $\bar X\sim N(\mu,\sigma^2/n)$ и $(n-1)s^2/\sigma^2\sim\chi^2_{n-1}$. Следовательно,
> $$T=\frac{\sqrt n(\bar X-\mu)}{s}\sim t_{n-1}.$$

*Доказательство.* Пусть $H$ — ортогональная матрица $n\times n$, первая строка которой равна $(1/\sqrt n,\dots,1/\sqrt n)$ (такая существует: дополним этот единичный вектор до ортонормированного базиса процессом Грама–Шмидта). Положим $Z_i=(X_i-\mu)/\sigma$ и $Y=HZ$.

*Шаг 1: $Y_1,\dots,Y_n$ н.о.р. $N(0,1)$.* Плотность $Z$ равна $(2\pi)^{-n/2}e^{-\lVert z\rVert^2/2}$. Замена $y=Hz$ имеет якобиан $\lvert\det H\rvert=1$ и сохраняет норму: $\lVert Hz\rVert=\lVert z\rVert$. Поэтому плотность $Y$ — та же функция $(2\pi)^{-n/2}e^{-\lVert y\rVert^2/2}=\prod_i\varphi(y_i)$.

*Шаг 2.* $Y_1=\frac1{\sqrt n}\sum Z_i=\sqrt n(\bar X-\mu)/\sigma$. Из $\lVert Y\rVert^2=\lVert Z\rVert^2$
$$\sum_{i=2}^nY_i^2=\sum_{i=1}^nZ_i^2-n\bar Z^2=\sum_{i=1}^n(Z_i-\bar Z)^2=\frac{(n-1)s^2}{\sigma^2}.$$
Итак, $\bar X$ — функция $Y_1$, а $s^2$ — функция $(Y_2,\dots,Y_n)$; они независимы (Шаг 1). По Опр. 13.4 $(n-1)s^2/\sigma^2\sim\chi^2_{n-1}$, и $T=Y_1/\sqrt{\sum_{i\ge2}Y_i^2/(n-1)}\sim t_{n-1}$. $\blacksquare$

Это доказательство факта, обещанного в гл. 11 (Th. 11.3(d)). Монте-Карло-проверка: корреляция $\bar X$ и $s^2$ по {{theory:M|grp}} выборкам при $n=5$ равна {{theory:pivots.rows.0.corr_xbar_s2|.4f}}, а критерий Колмогорова не отличает $(n-1)s^2/\sigma^2$ от $\chi^2_{n-1}$ ($p={{theory:pivots.rows.0.chi2_ks_pvalue|.2f}}$, `check_13_theory.py`).

> **Следствие 13.3 (интервалы для нормальной выборки).** При $X_i\sim N(\mu,\sigma^2)$:
>
> - $\bar X\pm t_{n-1;1-\alpha/2}\,s/\sqrt n$ — точный интервал для $\mu$;
> - $\Bigl[\frac{(n-1)s^2}{\chi^2_{n-1;1-\alpha/2}},\ \frac{(n-1)s^2}{\chi^2_{n-1;\alpha/2}}\Bigr]$ — точный интервал для $\sigma^2$;
> - «$z$-интервал с $s$» $\bar X\pm z_{1-\alpha/2}s/\sqrt n$ имеет покрытие ровно $2F_{t_{n-1}}(z_{1-\alpha/2})-1<1-\alpha$.

*Доказательство.* Первые два утверждения — Th. 13.1 с $Q=T$ и $Q=(n-1)s^2/\sigma^2$ (Лемма 13.2). Третье: $\lvert\bar X-\mu\rvert\le zs/\sqrt n\iff\lvert T\rvert\le z$, а $P(\lvert T\rvert\le z)=2F_{t_{n-1}}(z)-1$ по симметрии $t$. Неравенство: $t_{n-1;1-\alpha/2}>z_{1-\alpha/2}$, так как у $t$ хвосты тяжелее (без доказательства). $\blacksquare$

**Табл. 13.1. Центральные статистики: точное и Монте-Карло-покрытие** (`check_13_theory.py`; нормальные данные, {{theory:M|grp}} повторов).

| $n$ | $t_{n-1;0.975}/z_{0.975}$ | $t$-интервал (MC) | $z$ с известной $\sigma$ (MC) | $z$ с $s$: точно | MC | $\chi^2$-интервал для $\sigma^2$ (MC) |
|---|---|---|---|---|---|---|
| {{theory:pivots.rows.0.n}} | {{theory:pivots.rows.0.t_to_zq_ratio|.3f}} | {{theory:pivots.rows.0.cover_t.p_hat|.4f}} | {{theory:pivots.rows.0.cover_z_known.p_hat|.4f}} | {{theory:pivots.rows.0.exact_z_s|.4f}} | {{theory:pivots.rows.0.cover_z_s.p_hat|.4f}} | {{theory:pivots.rows.0.cover_var.p_hat|.4f}} |
| {{theory:pivots.rows.1.n}} | {{theory:pivots.rows.1.t_to_zq_ratio|.3f}} | {{theory:pivots.rows.1.cover_t.p_hat|.4f}} | {{theory:pivots.rows.1.cover_z_known.p_hat|.4f}} | {{theory:pivots.rows.1.exact_z_s|.4f}} | {{theory:pivots.rows.1.cover_z_s.p_hat|.4f}} | {{theory:pivots.rows.1.cover_var.p_hat|.4f}} |
| {{theory:pivots.rows.2.n}} | {{theory:pivots.rows.2.t_to_zq_ratio|.3f}} | {{theory:pivots.rows.2.cover_t.p_hat|.4f}} | {{theory:pivots.rows.2.cover_z_known.p_hat|.4f}} | {{theory:pivots.rows.2.exact_z_s|.4f}} | {{theory:pivots.rows.2.cover_z_s.p_hat|.4f}} | {{theory:pivots.rows.2.cover_var.p_hat|.4f}} |

Другие центральные статистики: для Exp($\lambda$) величина $2\lambda\sum X_i\sim\chi^2_{2n}$ (сумма $n$ экспонент — гамма-закон, гл. 7), и интервал $\bigl[\chi^2_{2n;\alpha/2}/(2S),\ \chi^2_{2n;1-\alpha/2}/(2S)\bigr]$ точен. При $n={{theory:pivots.exp.n}}$ его MC-покрытие {{theory:pivots.exp.cover_exact.p_hat|.4f}}; у интервала Вальда $\hat\lambda(1\pm z/\sqrt n)$ точное покрытие {{theory:pivots.exp.cover_wald_exact|.4f}} — близко к номиналу, но промахи распределены по хвостам совсем неравномерно: $\lambda$ оказывается выше верхней границы с вероятностью {{theory:pivots.exp.wald_miss_lam_above_upper|.4f}} и ниже нижней — с вероятностью {{theory:pivots.exp.wald_miss_lam_below_lower|.1e}} (у точного интервала — по 0.025).

![](figures/fig02_pivot.png)

*Рис. 13.2.* Слева — точное покрытие «$z$-интервала с $s$» (Следствие 13.3) против $t$-интервала; крестики — Монте-Карло. Справа — точное покрытие интервала для медианы по порядковым статистикам (Th. 13.8) и Монте-Карло для трёх совершенно разных законов, включая закон Коши без среднего (`check_13_theory.py`).

## Обращение функции распределения: точные интервалы для дискретных законов

Для дискретных законов центральной статистики нет. Но работает более общий приём.

> **Лемма 13.4 (о функции распределения).** Для любой случайной величины $T$ с функцией распределения $F$ и любого $u\in[0,1]$
> $$P\bigl(F(T)\le u\bigr)\le u,\qquad P\bigl(1-F(T^-)\le u\bigr)\le u,$$
> где $F(t^-)=P(T<t)$. Если $F$ непрерывна, то $F(T)\sim U(0,1)$ и неравенства обращаются в равенства.

*Доказательство.* Пусть $A=\{t:F(t)\le u\}$. Так как $F$ не убывает, $A$ — луч $(-\infty,t^*]$ или $(-\infty,t^*)$, где $t^*=\sup A$. В первом случае $P(F(T)\le u)=P(T\le t^*)=F(t^*)\le u$, так как $t^*\in A$. Во втором $P(T<t^*)=\lim_{t\uparrow t^*}F(t)\le u$, так как $F(t)\le u$ при $t<t^*$. Второе неравенство — первое для $-T$: функция распределения $-T$ в точке $-t$ равна $1-F(t^-)$. Если $F$ непрерывна и $0<u<1$, то по теореме о промежуточном значении $F(t^*)=u$, и $P(F(T)\le u)=u$. $\blacksquare$

> **Теорема 13.5 (обращение функции распределения).** Пусть $T$ — статистика, $F_\theta(t)=P_\theta(T\le t)$, и
> $$C(t)=\Bigl\{\theta:\ F_\theta(t)>\tfrac\alpha2\ \text{ и }\ 1-F_\theta(t^-)>\tfrac\alpha2\Bigr\}.$$
> **(a)** $P_\theta(\theta\in C(T))\ge1-\alpha$ при всех $\theta$ — без каких-либо условий на модель.
> **(b)** Если семейство *стохастически возрастает* ($F_\theta(t)$ не возрастает по $\theta$ при каждом $t$), то $C(t)$ — интервал.
> **(c)** Биномиальное семейство стохастически возрастает по $p$, и интервал (a) — *Клоппера–Пирсона*:
> $$\bigl[\,B_{\alpha/2}(x,\,n-x+1),\ \ B_{1-\alpha/2}(x+1,\,n-x)\,\bigr],$$
> где $B_q(a,b)$ — квантиль закона Beta($a,b$), а при $x=0$ нижняя граница равна 0, при $x=n$ верхняя равна 1.
> **(d)** Для $X\sim\mathrm{Poisson}(\mu)$ это интервал *Гарвуда*: $\bigl[\frac12\chi^2_{2x;\alpha/2},\ \frac12\chi^2_{2x+2;1-\alpha/2}\bigr]$.

*Доказательство.* **(a)** $\theta\notin C(T)$ означает $F_\theta(T)\le\alpha/2$ или $1-F_\theta(T^-)\le\alpha/2$. По Лемме 13.4 (при истинном $\theta$) каждое событие имеет вероятность $\le\alpha/2$, их объединение — $\le\alpha$.
**(b)** Если $F_\theta(t)>\alpha/2$ и $\theta'<\theta$, то $F_{\theta'}(t)\ge F_\theta(t)>\alpha/2$: первое условие задаёт луч, уходящий влево. Аналогично $1-F_\theta(t^-)$ не убывает по $\theta$, и второе условие задаёт луч, уходящий вправо. Пересечение лучей — промежуток.
**(c)** *Монотонность.* Пусть $U_1,\dots,U_n$ н.о.р. $U(0,1)$ и $X_p=\#\{i:U_i\le p\}\sim\mathrm{Bin}(n,p)$. При $p<p'$ $X_p\le X_{p'}$ поточечно, поэтому $P(X_p\le x)\ge P(X_{p'}\le x)$. *Бета-представление.* $X_p\ge x\iff$ не меньше $x$ величин $U_i$ не больше $p$ $\iff U_{(x)}\le p$, где $U_{(x)}$ — $x$-я порядковая статистика. Её закон — Beta($x,n-x+1$): плотность $\frac{n!}{(x-1)!(n-x)!}u^{x-1}(1-u)^{n-x}$ (одна точка в $du$, $x-1$ левее, $n-x$ правее). Значит, условие $1-F_p(x^-)=P_p(X\ge x)>\alpha/2$ равносильно $p>B_{\alpha/2}(x,n-x+1)$. Аналогично $F_p(x)=1-P_p(X\ge x+1)>\alpha/2$ равносильно $p<B_{1-\alpha/2}(x+1,n-x)$.
**(d)** Монотонность по $\mu$ — как в (c), через пуассоновский поток: $X_\mu$ — число событий потока единичной интенсивности на $[0,\mu]$ (Th. 7.8). $X_\mu\ge x\iff S_x\le\mu$, где $S_x\sim\mathrm{Gamma}(x,1)$ — момент $x$-го события, а $2S_x\sim\chi^2_{2x}$. Остальное — как в (c). $\blacksquare$

Проверки (`check_13_theory.py`, `check_13_binomial.py`): монотонность биномиальной функции распределения по $p$ — на сетке для $n=5,20,100$; неравенство Леммы 13.4 — точно для трёх дискретных законов (превышение $\le$ {{theory:cdf_inversion.max_P_minus_u|.0e}}, ошибка округления); минимальное покрытие Клоппера–Пирсона и Гарвуда на сетках параметра не ниже 0.95 (табл. 13.2).

## Асимптотические интервалы и их неравномерность

> **Теорема 13.6 (асимптотический интервал).** Если $\sqrt n(\hat\theta_n-\theta)\xrightarrow{d}N(0,v(\theta))$ и $\hat v_n\xrightarrow{P}v(\theta)$, $v(\theta)>0$, то интервал $\hat\theta_n\pm z_{1-\alpha/2}\sqrt{\hat v_n/n}$ имеет $\kappa_n(\theta)\to1-\alpha$ при каждом $\theta$.

*Доказательство.* $\sqrt n(\hat\theta_n-\theta)/\sqrt{\hat v_n}\xrightarrow{d}N(0,1)$ по Лемме 8.4. Функция распределения $N(0,1)$ непрерывна, поэтому $P(\lvert\cdot\rvert\le z)\to2\Phi(z)-1=1-\alpha$. $\blacksquare$

Для доли $\hat p=X/n$ это интервал Вальда. Если вместо $\hat v=\hat p(1-\hat p)$ подставить истинную $v=p(1-p)$ и решить неравенство $\lvert\hat p-p\rvert\le z\sqrt{p(1-p)/n}$ относительно $p$ (квадратное неравенство), получится *интервал Уилсона*
$$\frac{\hat p+\frac{z^2}{2n}\pm z\sqrt{\frac{\hat p(1-\hat p)}n+\frac{z^2}{4n^2}}}{1+\frac{z^2}n}.$$
Это обращение score-статистики (Опр. 12.9). *Агрести–Коулл* — интервал Вальда для «исправленной» доли $\tilde p=(X+z^2/2)/(n+z^2)$; *Джеффрис* — квантили Beta($x+\frac12,n-x+\frac12$), байесовский интервал с априорным законом Джеффриса.

> **Утверждение 13.7 (Вальд для доли не равномерен).** Для интервала Вальда при любом $n$
> $$\kappa_n(p)\le1-(1-p)^n\quad\text{и потому}\quad\inf_{0<p<1}\kappa_n(p)=0 .$$

*Доказательство.* При $X=0$ интервал вырождается в точку $\{0\}$ и не содержит $p>0$. Поэтому $\kappa_n(p)\le1-P_p(X=0)=1-(1-p)^n\to0$ при $p\to0$. $\blacksquare$

Теорема 13.6 обещает $\kappa_n(p)\to0.95$ при *каждом* $p$, но не равномерно: при любом $n$ есть $p$, где покрытие сколь угодно мало. При $p=1/(10n)$ оценка Утв. 13.7 даёт $\approx1-e^{-0.1}\approx0.095$; точный расчёт при $n={{binomial:wald_zero.1.n}}$: {{binomial:wald_zero.1.cover|.4f}} (граница {{binomial:wald_zero.1.bound|.4f}}).

**Табл. 13.2. Точное покрытие 95%-х интервалов для биномиального $p$** (`check_13_binomial.py`; $p$ на сетке $0.01,0.011,\dots,0.99$; «мин» — минимум по сетке, «ср» — среднее по сетке, «длина» — средняя ожидаемая длина).

| Метод | $n=20$: мин / ср / длина | $n=50$: мин / ср / длина | $n=100$: мин / ср / длина | $n=500$: мин / ср |
|---|---|---|---|---|
| Вальд | {{binomial:table.1.wald.min|.3f}} / {{binomial:table.1.wald.mean|.3f}} / {{binomial:table.1.wald.mean_width|.3f}} | {{binomial:table.2.wald.min|.3f}} / {{binomial:table.2.wald.mean|.3f}} / {{binomial:table.2.wald.mean_width|.3f}} | {{binomial:table.3.wald.min|.3f}} / {{binomial:table.3.wald.mean|.3f}} / {{binomial:table.3.wald.mean_width|.3f}} | {{binomial:table.4.wald.min|.3f}} / {{binomial:table.4.wald.mean|.3f}} |
| отношение правдоподобия | {{binomial:table.1.lr.min|.3f}} / {{binomial:table.1.lr.mean|.3f}} / {{binomial:table.1.lr.mean_width|.3f}} | {{binomial:table.2.lr.min|.3f}} / {{binomial:table.2.lr.mean|.3f}} / {{binomial:table.2.lr.mean_width|.3f}} | {{binomial:table.3.lr.min|.3f}} / {{binomial:table.3.lr.mean|.3f}} / {{binomial:table.3.lr.mean_width|.3f}} | {{binomial:table.4.lr.min|.3f}} / {{binomial:table.4.lr.mean|.3f}} |
| Уилсон | {{binomial:table.1.wilson.min|.3f}} / {{binomial:table.1.wilson.mean|.3f}} / {{binomial:table.1.wilson.mean_width|.3f}} | {{binomial:table.2.wilson.min|.3f}} / {{binomial:table.2.wilson.mean|.3f}} / {{binomial:table.2.wilson.mean_width|.3f}} | {{binomial:table.3.wilson.min|.3f}} / {{binomial:table.3.wilson.mean|.3f}} / {{binomial:table.3.wilson.mean_width|.3f}} | {{binomial:table.4.wilson.min|.3f}} / {{binomial:table.4.wilson.mean|.3f}} |
| Джеффрис | {{binomial:table.1.jeffreys.min|.3f}} / {{binomial:table.1.jeffreys.mean|.3f}} / {{binomial:table.1.jeffreys.mean_width|.3f}} | {{binomial:table.2.jeffreys.min|.3f}} / {{binomial:table.2.jeffreys.mean|.3f}} / {{binomial:table.2.jeffreys.mean_width|.3f}} | {{binomial:table.3.jeffreys.min|.3f}} / {{binomial:table.3.jeffreys.mean|.3f}} / {{binomial:table.3.jeffreys.mean_width|.3f}} | {{binomial:table.4.jeffreys.min|.3f}} / {{binomial:table.4.jeffreys.mean|.3f}} |
| Агрести–Коулл | {{binomial:table.1.ac.min|.3f}} / {{binomial:table.1.ac.mean|.3f}} / {{binomial:table.1.ac.mean_width|.3f}} | {{binomial:table.2.ac.min|.3f}} / {{binomial:table.2.ac.mean|.3f}} / {{binomial:table.2.ac.mean_width|.3f}} | {{binomial:table.3.ac.min|.3f}} / {{binomial:table.3.ac.mean|.3f}} / {{binomial:table.3.ac.mean_width|.3f}} | {{binomial:table.4.ac.min|.3f}} / {{binomial:table.4.ac.mean|.3f}} |
| Клоппер–Пирсон | {{binomial:table.1.cp.min|.3f}} / {{binomial:table.1.cp.mean|.3f}} / {{binomial:table.1.cp.mean_width|.3f}} | {{binomial:table.2.cp.min|.3f}} / {{binomial:table.2.cp.mean|.3f}} / {{binomial:table.2.cp.mean_width|.3f}} | {{binomial:table.3.cp.min|.3f}} / {{binomial:table.3.cp.mean|.3f}} / {{binomial:table.3.cp.mean_width|.3f}} | {{binomial:table.4.cp.min|.3f}} / {{binomial:table.4.cp.mean|.3f}} |

Как читать таблицу: Клоппер–Пирсон гарантирует 0.95 при каждом $p$ (Th. 13.5), но за это в среднем перекрывает и длиннее остальных. Уилсон и Джеффрис в среднем дают почти ровно 0.95 и самые короткие интервалы, хотя в отдельных точках проседают. Вальд проигрывает всем: при $n=500$ его минимум по сетке ещё {{binomial:table.4.wald.min|.3f}}. Все интервалы сверены со `statsmodels.stats.proportion.proportion_confint` (расхождение $\le$ {{binomial:statsmodels_max_diff|.0e}}; у Джеффриса при $x=0$ мы, как Браун, Кай и ДасГупта, полагаем нижнюю границу равной 0).

Для счёта $X\sim\text{Poisson}(\mu)$ при $\mu\in[0.5,50]$ минимальное покрытие Вальда $x\pm z\sqrt x$ равно {{binomial:poisson.wald.min|.3f}}, score-интервала — {{binomial:poisson.score.min|.3f}}, Гарвуда — {{binomial:poisson.garwood.min|.4f}}; средние — {{binomial:poisson.wald.mean|.3f}}, {{binomial:poisson.score.mean|.3f}}, {{binomial:poisson.garwood.mean|.3f}}.

![](figures/fig03_binomial.png)

*Рис. 13.3.* Точное покрытие 95%-х интервалов. Вверху — как функция $p$ при $n=50$. Внизу слева — как функция $n$ при $p=0.2$: у Вальда покрытие то растёт, то падает (при $n={{binomial:oscillation_p02.wald_min_n_ge40.n}}$ — {{binomial:oscillation_p02.wald_min_n_ge40.cover|.3f}}, а при $n=41$ уже {{binomial:oscillation_p02.wald_at_n.41|.3f}}). Внизу справа — интервалы для одного пуассоновского счёта (`check_13_binomial.py`).

Пилообразность — следствие дискретности: при изменении $p$ или $n$ отдельные значения $x$ входят в область накрытия и выпадают из неё скачками. Поэтому «покрытие при $n=100$ равно 0.95» — бессмысленная фраза для дискретных данных; нужно говорить о минимуме или среднем по $p$.

## Порядковые статистики: интервалы без модели

> **Теорема 13.8 (интервал для квантиля без предположений о законе).** Пусть $X_1,\dots,X_n$ н.о.р. с непрерывной функцией распределения $F$, $x_q$ — квантиль уровня $q$ ($F(x_q)=q$), $X_{(1)}<\dots<X_{(n)}$ — вариационный ряд. Тогда для $j<k$
> $$P\bigl(X_{(j)}\le x_q\le X_{(k)}\bigr)=P(j\le B\le k-1),\qquad B\sim\mathrm{Bin}(n,q),$$
> — при *любом* непрерывном $F$.

*Доказательство.* Положим $B=\#\{i:X_i\le x_q\}$; индикаторы $\mathbf 1\{X_i\le x_q\}$ независимы и равны 1 с вероятностью $F(x_q)=q$, поэтому $B\sim\mathrm{Bin}(n,q)$. Далее, $X_{(j)}\le x_q\iff$ хотя бы $j$ наблюдений $\le x_q$ $\iff B\ge j$. Событие $x_q\le X_{(k)}$ означает, что строго левее $x_q$ не больше $k-1$ наблюдений; так как $P(X_i=x_q)=0$, с вероятностью 1 это то же, что $B\le k-1$. $\blacksquare$

Для медианы ($q=\frac12$) берут $k=n+1-j$ с наибольшим $j$, при котором $P(j\le B\le n-j)\ge0.95$. При $n=10$ это $[X_{(2)},X_{(9)}]$ с коэффициентом {{theory:order_stat.rows.0.exact|.4f}}; при $n=100$ — $[X_{({{theory:order_stat.rows.3.j}})},X_{({{theory:order_stat.rows.3.k}})}]$ с {{theory:order_stat.rows.3.exact|.4f}}. Монте-Карло для нормального, экспоненциального законов и Коши совпало с формулой (рис. 13.2): при $n=20$ — {{theory:order_stat.rows.1.mc.normal.p_hat|.4f}}, {{theory:order_stat.rows.1.mc.exponential.p_hat|.4f}}, {{theory:order_stat.rows.1.mc.cauchy.p_hat|.4f}} против точных {{theory:order_stat.rows.1.exact|.4f}}. Для квантиля 0.9 при $n=100$ кратчайший интервал уровня 0.95 — $[X_{({{theory:order_stat.q90.j}})},X_{({{theory:order_stat.q90.k}})}]$ с коэффициентом {{theory:order_stat.q90.exact|.4f}} (MC {{theory:order_stat.q90.mc.p_hat|.4f}}).

## Интервалы предсказания и толерантные интервалы

> **Теорема 13.9 (интервалы предсказания).** Пусть $X_1,\dots,X_n,X_{n+1}$ н.о.р.
> **(a)** Если закон нормальный, то $\bar X\pm t_{n-1;1-\alpha/2}\,s\sqrt{1+1/n}$ — точный интервал предсказания для $X_{n+1}$.
> **(b)** Если $F$ непрерывна, то $P\bigl(X_{(j)}\le X_{n+1}\le X_{(k)}\bigr)=\dfrac{k-j}{n+1}$ — при любом $F$.

*Доказательство.* **(a)** $X_{n+1}-\bar X\sim N(0,\sigma^2(1+1/n))$ — разность независимых нормальных величин, и она не зависит от $s$ (Лемма 13.2: $s$ — функция от $X_1,\dots,X_n$, не зависящая от $\bar X$; $X_{n+1}$ не зависит от первых $n$). Поэтому $(X_{n+1}-\bar X)/(s\sqrt{1+1/n})\sim t_{n-1}$ (Опр. 13.4). **(b)** Совпадений с вероятностью 1 нет. По симметрии (все $(n+1)!$ порядков равновероятны для н.о.р. величин) ранг $X_{n+1}$ среди $n+1$ наблюдений равномерен на $\{1,\dots,n+1\}$. Событие $X_{(j)}\le X_{n+1}\le X_{(k)}$ означает, что ранг $X_{n+1}$ в объединённой выборке лежит в $\{j+1,\dots,k\}$ — это $k-j$ значений. $\blacksquare$

Ширина интервала предсказания не стремится к нулю: при $n\to\infty$ она стремится к $2z\sigma$, тогда как ширина доверительного интервала убывает как $1/\sqrt n$ (рис. 13.4). Использовать доверительный интервал для среднего как интервал для нового наблюдения — грубая ошибка: при $n={{theory:prediction.normal.n}}$ он накрывает $X_{n+1}$ с вероятностью ровно $2F_{t_{n-1}}\bigl(t_{n-1;0.975}/\sqrt{n+1}\bigr)-1={{theory:prediction.normal.exact_ci_as_pi|.4f}}$ (MC {{theory:prediction.normal.cover_ci_as_pi.p_hat|.4f}}). Непараметрический интервал $[\min,\max]$ по $n=39$ наблюдениям — интервал предсказания уровня ровно $38/40=0.95$ (MC {{theory:prediction.np_n39.mc.p_hat|.4f}} для экспоненциальных данных).

> **Теорема 13.10 (толерантный интервал Уилкса).** Если $F$ непрерывна, то доля закона между крайними наблюдениями $C=F(X_{(n)})-F(X_{(1)})\sim\mathrm{Beta}(n-1,2)$, и
> $$P(C\ge\beta)=1-n\beta^{n-1}+(n-1)\beta^n .$$

*Доказательство.* $U_i=F(X_i)$ н.о.р. $U(0,1)$ (Лемма 13.4), и $C=U_{(n)}-U_{(1)}$. Для $0\le u<v\le1$: $P(U_{(1)}>u,\ U_{(n)}\le v)=(v-u)^n$ (все точки в $(u,v]$). Дифференцируя по $u$ и $v$, получаем совместную плотность $n(n-1)(v-u)^{n-2}$. Плотность $W=V-U$: при фиксированном $w$ точка $u$ пробегает отрезок длины $1-w$, поэтому $f_W(w)=n(n-1)w^{n-2}(1-w)$ — это Beta($n-1,2$). Интегрируя, $P(W<\beta)=n\beta^{n-1}-(n-1)\beta^n$. $\blacksquare$

Чтобы $[\min,\max]$ с уверенностью 95% содержал 95% закона, нужно $n={{theory:tolerance.wilks.n_required}}$ (при $n={{theory:tolerance.wilks.n_required}}$ уверенность {{theory:tolerance.wilks.conf_at_n|.4f}}, при $n-1$ — {{theory:tolerance.wilks.conf_at_n_minus_1|.4f}}). При $n=20$ уверенность лишь {{theory:tolerance.wilks.conf_n20|.3f}}. Проверка Монте-Карло при $n={{theory:tolerance.wilks.n_required}}$: доля выборок с $C\ge0.95$ — {{theory:tolerance.wilks.mc_conf.p_hat|.4f}}, среднее $C$ — {{theory:tolerance.wilks.mc_mean|.4f}} против $\frac{n-1}{n+1}={{theory:tolerance.wilks.mean|.4f}}$, критерий Колмогорова против Beta($n-1,2$): $p={{theory:tolerance.wilks.ks_beta_pvalue|.2f}}$.

Для нормальных данных толерантный интервал имеет вид $\bar X\pm k s$. При фиксированном $\bar X$ доля закона в интервале не меньше $\beta$ тогда и только тогда, когда $ks\ge r(\bar X)$, где $r$ решает $\Phi(\frac{\bar X-\mu}\sigma+\frac r\sigma)-\Phi(\frac{\bar X-\mu}\sigma-\frac r\sigma)=\beta$. Так как $\bar X$ и $s$ независимы (Лемма 13.2), уверенность равна однократному интегралу по закону $\bar X$ от $P\bigl(\chi^2_{n-1}\ge(n-1)r^2/(k^2\sigma^2)\bigr)$. Мы решили уравнение «уверенность $=\gamma$» относительно $k$ численно (табл. 13.3) и сверили с приближением Хау и с Монте-Карло.

**Табл. 13.3. Нормальный толерантный множитель $k$: $\bar X\pm ks$ содержит долю $\beta$ закона с уверенностью $\gamma$** (`check_13_theory.py`; MC — доля выборок, где это выполнено, {{theory:M|grp}} повторов).

| $n$ | $\beta$ | $\gamma$ | $k$ (точно) | Хау | $z_{(1+\beta)/2}$ ($n=\infty$) | MC-уверенность |
|---|---|---|---|---|---|---|
| {{theory:tolerance.normal.0.n}} | {{theory:tolerance.normal.0.beta}} | {{theory:tolerance.normal.0.gamma}} | {{theory:tolerance.normal.0.k|.4f}} | {{theory:tolerance.normal.0.howe|.4f}} | {{theory:tolerance.normal.0.z_beta|.4f}} | {{theory:tolerance.normal.0.mc.p_hat|.4f}} |
| {{theory:tolerance.normal.1.n}} | {{theory:tolerance.normal.1.beta}} | {{theory:tolerance.normal.1.gamma}} | {{theory:tolerance.normal.1.k|.4f}} | {{theory:tolerance.normal.1.howe|.4f}} | {{theory:tolerance.normal.1.z_beta|.4f}} | {{theory:tolerance.normal.1.mc.p_hat|.4f}} |
| {{theory:tolerance.normal.2.n}} | {{theory:tolerance.normal.2.beta}} | {{theory:tolerance.normal.2.gamma}} | {{theory:tolerance.normal.2.k|.4f}} | {{theory:tolerance.normal.2.howe|.4f}} | {{theory:tolerance.normal.2.z_beta|.4f}} | {{theory:tolerance.normal.2.mc.p_hat|.4f}} |
| {{theory:tolerance.normal.3.n}} | {{theory:tolerance.normal.3.beta}} | {{theory:tolerance.normal.3.gamma}} | {{theory:tolerance.normal.3.k|.4f}} | {{theory:tolerance.normal.3.howe|.4f}} | {{theory:tolerance.normal.3.z_beta|.4f}} | {{theory:tolerance.normal.3.mc.p_hat|.4f}} |

![](figures/fig04_prediction.png)

*Рис. 13.4.* Слева — три интервала по одной выборке $n=20$ из $N(0,1)$: доверительный для $\mu$, предсказания для следующего наблюдения и толерантный (90% закона с уверенностью 95%). Справа — их ширина в единицах $\sigma$ как функция $n$ (`check_13_theory.py`).

## Что означает «95%»

> **Утверждение 13.11 (условное покрытие может быть любым).** Пусть $X_1,X_2$ н.о.р. $U(\theta-\frac12,\theta+\frac12)$ и $C=[\min X_i,\max X_i]$, $R=\max X_i-\min X_i$. Тогда $P_\theta(\theta\in C)=\frac12$, но
> $$\begin{aligned}P_\theta(\theta\in C\mid R=r)&=\min\Bigl(1,\ \frac r{1-r}\Bigr),\\ P_\theta(\theta\in C\mid R\ge\tfrac12)&=1,\qquad P_\theta(\theta\in C\mid R<\tfrac12)=\tfrac13 .\end{aligned}$$

*Доказательство.* $\theta\in C$ тогда и только тогда, когда одно наблюдение левее $\theta$, а другое правее: вероятность $2\cdot\frac12\cdot\frac12=\frac12$. При данном $R=r$ середина $M=\frac12(X_1+X_2)$ равномерна на отрезке $[\theta-\frac12+\frac r2,\ \theta+\frac12-\frac r2]$ длины $1-r$ (совместная плотность $(X_1,X_2)$ постоянна на квадрате, а $(M,R)$ — линейная замена). Интервал $C=[M-\frac r2,M+\frac r2]$ накрывает $\theta$ при $\lvert M-\theta\rvert\le\frac r2$: при $r\ge\frac12$ это верно всегда, иначе вероятность равна $r/(1-r)$. Закон $R$ имеет плотность $2(1-r)$, поэтому $P(R\ge\frac12)=\frac14$, $P(\theta\in C,R<\frac12)=\int_0^{1/2}\frac r{1-r}2(1-r)dr=\frac14$, и условная вероятность при $R<\frac12$ равна $\frac{1/4}{3/4}=\frac13$. $\blacksquare$

Монте-Карло (`check_13_theory.py`): безусловное покрытие {{theory:welch.cover.p_hat|.4f}}, доля $R\ge\frac12$ — {{theory:welch.share_r_ge_half.p_hat|.4f}}, из них накрыли все ({{theory:welch.cover_given_r_ge_half|.1f}}), при $R<\frac12$ — {{theory:welch.cover_given_r_lt_half.p_hat|.4f}}. Мораль: уровень $1-\alpha$ — свойство процедуры, усреднённое по всем возможным выборкам. После того как данные получены, «вероятность того, что $\theta$ в интервале» в частотном смысле не определена (она 0 или 1), а информативность конкретного интервала может сильно отличаться от средней. Хорошие процедуры (основанные на достаточных статистиках, Th. 11.7) такую неоднородность уменьшают, но смысл уровня от этого не меняется.

> **Утверждение 13.12 (байесовский интервал в среднем по априорному закону).** Пусть $\theta\sim\pi$, $X\mid\theta\sim P_\theta$, и $C(x)$ — достоверный интервал уровня $1-\alpha$ (Опр. 13.7) при этом $\pi$. Тогда $\int\kappa(\theta)\pi(\theta)\,d\theta=1-\alpha$, где $\kappa(\theta)=P_\theta(\theta\in C(X))$.

*Доказательство.* По теореме Фубини (для дискретного $X$; непрерывный случай аналогичен)
$$\int\kappa(\theta)\pi(\theta)d\theta=\sum_xP(X=x)\,P\bigl(\theta\in C(x)\mid X=x\bigr)=(1-\alpha)\sum_xP(X=x)=1-\alpha.\ \blacksquare$$

Байесовский интервал гарантирует $1-\alpha$ *в среднем по априорному закону*, а частотный — *при каждом* $\theta$. Для биномиальной модели с равномерным априорным законом численное интегрирование функции покрытия дало {{binomial:bayes.1.avg_cover_prior|.5f}} при $n=20$, но при фиксированном $p\to0$ покрытие того же интервала падает до 0: при $x=0$ его нижняя граница положительна (`check_13_binomial.py`).

## Множественность

> **Теорема 13.13 (Бонферрони, Шидак).** **(a)** Если каждый из $k$ интервалов имеет уровень $1-\alpha/k$, то одновременный уровень не меньше $1-\alpha$. **(b)** Если интервалы независимы и каждый имеет точный уровень $(1-\alpha)^{1/k}$, то одновременный уровень ровно $1-\alpha$.

*Доказательство.* **(a)** $P(\exists j:\ g_j\notin C_j)\le\sum_jP(g_j\notin C_j)\le k\cdot\alpha/k=\alpha$ (субаддитивность вероятности). **(b)** $P(\forall j:\ g_j\in C_j)=\prod_jP(g_j\in C_j)=1-\alpha$. $\blacksquare$

**Табл. 13.4. Одновременное покрытие $k$ интервалов для независимых нормальных средних** (`check_13_theory.py`; точно и MC в скобках; последние два столбца — MC для эквикоррелированных оценок, $\rho=0.5$).

| $k$ | по 95% каждый | Бонферрони $z_{1-0.025/k}$ | Шидак | по 95%, $\rho=0.5$ | Бонферрони, $\rho=0.5$ |
|---|---|---|---|---|---|
| {{theory:simultaneous.rows.1.k}} | {{theory:simultaneous.rows.1.naive_exact|.4f}} ({{theory:simultaneous.rows.1.naive.p_hat|.4f}}) | {{theory:simultaneous.rows.1.bonf_exact|.4f}} ({{theory:simultaneous.rows.1.bonf.p_hat|.4f}}) | 0.95 ({{theory:simultaneous.rows.1.sidak.p_hat|.4f}}) | {{theory:simultaneous.rows.1.corr_naive|.4f}} | {{theory:simultaneous.rows.1.corr_bonf|.4f}} |
| {{theory:simultaneous.rows.2.k}} | {{theory:simultaneous.rows.2.naive_exact|.4f}} ({{theory:simultaneous.rows.2.naive.p_hat|.4f}}) | {{theory:simultaneous.rows.2.bonf_exact|.4f}} ({{theory:simultaneous.rows.2.bonf.p_hat|.4f}}) | 0.95 ({{theory:simultaneous.rows.2.sidak.p_hat|.4f}}) | {{theory:simultaneous.rows.2.corr_naive|.4f}} | {{theory:simultaneous.rows.2.corr_bonf|.4f}} |
| {{theory:simultaneous.rows.3.k}} | {{theory:simultaneous.rows.3.naive_exact|.4f}} ({{theory:simultaneous.rows.3.naive.p_hat|.4f}}) | {{theory:simultaneous.rows.3.bonf_exact|.4f}} ({{theory:simultaneous.rows.3.bonf.p_hat|.4f}}) | 0.95 ({{theory:simultaneous.rows.3.sidak.p_hat|.4f}}) | {{theory:simultaneous.rows.3.corr_naive|.4f}} | {{theory:simultaneous.rows.3.corr_bonf|.4f}} |
| {{theory:simultaneous.rows.4.k}} | {{theory:simultaneous.rows.4.naive_exact|.4f}} ({{theory:simultaneous.rows.4.naive.p_hat|.4f}}) | {{theory:simultaneous.rows.4.bonf_exact|.4f}} ({{theory:simultaneous.rows.4.bonf.p_hat|.4f}}) | 0.95 ({{theory:simultaneous.rows.4.sidak.p_hat|.4f}}) | {{theory:simultaneous.rows.4.corr_naive|.4f}} | {{theory:simultaneous.rows.4.corr_bonf|.4f}} |

При $k=20$ критическое значение Бонферрони {{theory:simultaneous.rows.4.z_bonf|.3f}} против {{theory:simultaneous.rows.4.z_sidak|.3f}} у Шидака: при независимости поправка Бонферрони почти не теряет. При положительной корреляции оценок поправка Бонферрони консервативна (последний столбец).

![](figures/fig05_bonferroni.png)

*Рис. 13.5.* Вероятность того, что все $k$ интервалов накроют свои параметры: без поправки, с поправками Бонферрони и Шидака; кружки — MC для независимых оценок, крестики — для эквикоррелированных с $\rho=0.5$ (`check_13_theory.py`).

## Когда нарушены предположения

> **Утверждение 13.14 (χ²-интервал для дисперсии не устойчив).** Пусть $X_i$ н.о.р. с $\mathbb EX^4<\infty$ и эксцессом $\gamma_2=\mu_4/\sigma^4-3$. Тогда покрытие интервала Следствия 13.3 для $\sigma^2$ стремится к
> $$2\Phi\Bigl(z_{1-\alpha/2}\sqrt{\tfrac{2}{2+\gamma_2}}\Bigr)-1,$$
> что равно $1-\alpha$ только при $\gamma_2=0$.

*Доказательство.* *Шаг 1.* $\sqrt n(s^2-\sigma^2)\xrightarrow{d}N(0,\sigma^4(2+\gamma_2))$. Действительно, $s^2=\frac n{n-1}\bigl[\frac1n\sum(X_i-\mu)^2-(\bar X-\mu)^2\bigr]$. По ЦПТ $\sqrt n\bigl(\frac1n\sum(X_i-\mu)^2-\sigma^2\bigr)\xrightarrow{d}N(0,\mu_4-\sigma^4)$, а $\sqrt n(\bar X-\mu)^2\xrightarrow{P}0$ и $\frac n{n-1}\to1$; дальше — Лемма 8.4. Наконец, $\mu_4-\sigma^4=\sigma^4(2+\gamma_2)$.
*Шаг 2.* $\chi^2_{n-1;q}=(n-1)+z_q\sqrt{2(n-1)}+o(\sqrt n)$. Это следует из ЦПТ для суммы $n-1$ н.о.р. $\chi^2_1$ (среднее 1, дисперсия 2) и непрерывности предельного закона (Лемма 8.3).
*Шаг 3.* Покрытие — вероятность события $\chi^2_{n-1;\alpha/2}\le(n-1)s^2/\sigma^2\le\chi^2_{n-1;1-\alpha/2}$. После вычитания $n-1$ и деления на $\sqrt{2(n-1)}$ это событие $-z+o(1)\le\sqrt{\frac{n-1}2}\bigl(\frac{s^2}{\sigma^2}-1\bigr)\le z+o(1)$. Средняя часть сходится к $N(0,\frac{2+\gamma_2}2)$, и вероятность стремится к $P(\lvert N(0,1)\rvert\le z\sqrt{2/(2+\gamma_2)})$. $\blacksquare$

Для экспоненциального закона ($\gamma_2=6$) предел равен {{robustness:var_interval.exponential.limit|.3f}}: «95%-й» интервал для дисперсии накрывает её лишь в двух случаях из трёх, *и с ростом $n$ становится только хуже* (табл. 13.5). Точная формула $\operatorname{Var}s^2=\sigma^4\bigl(\frac2{n-1}+\frac{\gamma_2}n\bigr)$ (Th. 11.3(c)) подтверждена Монте-Карло для всех законов с конечным восьмым моментом ($z$-сверки в приложении). Для $t_5$ четвёртый момент конечен, но шестой и восьмой — нет, поэтому сходимость к пределу очень медленная: при $n=10^4$ покрытие {{robustness:var_interval.t5.rows.4.cover|.3f}} против предела {{robustness:var_interval.t5.limit|.3f}}.

**Табл. 13.5. Покрытие «нормальных» 95%-х интервалов для ненормальных данных** (`check_13_robustness.py`, {{robustness:M|grp}} повторов на точку; для $t$-интервала в скобках — доли промахов слева / справа).

| Закон | эксцесс $\gamma_2$ | $t$-интервал, $n=10$ | $t$-интервал, $n=100$ | $\chi^2$ для $\sigma^2$, $n=10$ | $n=100$ | $n=1000$ | предел |
|---|---|---|---|---|---|---|---|
| {{robustness:dists.normal.label}} | 0 | {{robustness:t_interval.normal.1.cover|.3f}} | {{robustness:t_interval.normal.3.cover|.3f}} | {{robustness:var_interval.normal.rows.0.cover|.3f}} | {{robustness:var_interval.normal.rows.2.cover|.3f}} | {{robustness:var_interval.normal.rows.3.cover|.3f}} | {{robustness:var_interval.normal.limit|.3f}} |
| {{robustness:dists.uniform.label}} | −1.2 | {{robustness:t_interval.uniform.1.cover|.3f}} | {{robustness:t_interval.uniform.3.cover|.3f}} | {{robustness:var_interval.uniform.rows.0.cover|.3f}} | {{robustness:var_interval.uniform.rows.2.cover|.3f}} | {{robustness:var_interval.uniform.rows.3.cover|.3f}} | {{robustness:var_interval.uniform.limit|.3f}} |
| {{robustness:dists.laplace.label}} | 3 | {{robustness:t_interval.laplace.1.cover|.3f}} | {{robustness:t_interval.laplace.3.cover|.3f}} | {{robustness:var_interval.laplace.rows.0.cover|.3f}} | {{robustness:var_interval.laplace.rows.2.cover|.3f}} | {{robustness:var_interval.laplace.rows.3.cover|.3f}} | {{robustness:var_interval.laplace.limit|.3f}} |
| {{robustness:dists.exponential.label}} | 6 | {{robustness:t_interval.exponential.1.cover|.3f}} ({{robustness:t_interval.exponential.1.miss_left|.3f}} / {{robustness:t_interval.exponential.1.miss_right|.3f}}) | {{robustness:t_interval.exponential.3.cover|.3f}} | {{robustness:var_interval.exponential.rows.0.cover|.3f}} | {{robustness:var_interval.exponential.rows.2.cover|.3f}} | {{robustness:var_interval.exponential.rows.3.cover|.3f}} | {{robustness:var_interval.exponential.limit|.3f}} |
| {{robustness:dists.t5.label}} | 6 | {{robustness:t_interval.t5.1.cover|.3f}} | {{robustness:t_interval.t5.3.cover|.3f}} | {{robustness:var_interval.t5.rows.0.cover|.3f}} | {{robustness:var_interval.t5.rows.2.cover|.3f}} | {{robustness:var_interval.t5.rows.3.cover|.3f}} | {{robustness:var_interval.t5.limit|.3f}} |
| {{robustness:dists.lognormal.label}} | {{robustness:dists.lognormal.kurt|.0f}} | {{robustness:t_interval.lognormal.1.cover|.3f}} ({{robustness:t_interval.lognormal.1.miss_left|.3f}} / {{robustness:t_interval.lognormal.1.miss_right|.4f}}) | {{robustness:t_interval.lognormal.3.cover|.3f}} | — | — | — | — |

$t$-интервал для среднего устойчив к симметричным отклонениям от нормальности (Лаплас, $t_5$, даже $t_3$ с бесконечным эксцессом). Скошенность бьёт по нему сильнее: для логнормального закона при $n=10$ покрытие {{robustness:t_interval.lognormal.1.cover|.3f}}, и почти все промахи — интервалы, лежащие *левее* истинного среднего. Причина в положительной корреляции $\bar X$ и $s$ для правоскошенных законов (для логнормального закона при $n=10$ выборочная корреляция {{robustness:t_interval.lognormal.1.corr_mean_sd_last_chunk|.2f}}): маленькое $\bar X$ сопровождается маленьким $s$ и узким интервалом. По Th. 13.6 покрытие стремится к 0.95 (MC при $n=300$: {{robustness:t_interval.lognormal.4.cover|.3f}}), но медленно.

![](figures/fig06_robust.png)

*Рис. 13.6.* Покрытие $t$-интервала для среднего (слева) и $\chi^2$-интервала для дисперсии (в центре) для разных законов; справа — предел Утв. 13.14 как функция эксцесса и MC-покрытие при наибольшем $n$ (`check_13_robustness.py`).

> **Теорема 13.15 (интервал для среднего стационарного ряда).** Пусть $X_t$ — гауссовский AR(1) со средним $\mu$, $\lvert\varphi\rvert<1$ (Th. 8.10). Тогда покрытие наивного интервала $\bar X\pm z\,s/\sqrt n$ стремится к
> $$2\Phi\Bigl(z\sqrt{\tfrac{1-\varphi}{1+\varphi}}\Bigr)-1 ,$$
> а интервал $\bar X\pm z\,\hat\sigma_{LR}/\sqrt n$ с состоятельной оценкой долгосрочной дисперсии $\hat\sigma^2_{LR}\xrightarrow{P}\sigma^2_{LR}=\gamma(0)\frac{1+\varphi}{1-\varphi}$ асимптотически точен.

*Доказательство.* По Th. 8.10 $\sqrt n(\bar X-\mu)\xrightarrow{d}N(0,\sigma^2_{LR})$. По ЗБЧ для слабо зависимых рядов (гл. 9; Утв. 11.14 даёт $\mathbb Es^2\to\gamma(0)$, а $\operatorname{Var}s^2\to0$ проверяется аналогично) $s^2\xrightarrow{P}\gamma(0)$. По Лемме 8.4 $\sqrt n(\bar X-\mu)/s\xrightarrow{d}N\bigl(0,\sigma^2_{LR}/\gamma(0)\bigr)=N\bigl(0,\frac{1+\varphi}{1-\varphi}\bigr)$, откуда предел покрытия. Второе утверждение — Th. 13.6. $\blacksquare$

Как оценить $\sigma^2_{LR}$, не зная модели? Два стандартных способа (их состоятельность приводим без доказательства):

- *Ньюи–Уэст:* $\hat\sigma^2_{LR}=\hat\gamma(0)+2\sum_{h=1}^L\bigl(1-\frac h{L+1}\bigr)\hat\gamma(h)$ с шириной окна $L\to\infty$, $L/n\to0$ (мы берём $L=\lfloor4(n/100)^{2/9}\rfloor$);
- *батч-средние:* разбить ряд на $b$ блоков, посчитать среднее каждого и построить по ним $t$-интервал с $b-1$ степенями свободы. При фиксированном $b$ и длинных блоках средние блоков асимптотически независимы и нормальны.

Примеры 13.3 показывают, насколько это важно и насколько медленно работает.

# 13.5 Рабочие формулы

**Табл. 13.6. Доверительный интервал, «вероятностное утверждение», байесовский интервал, интервал предсказания и толерантный интервал** (проверки — указанные скрипты).

| Интервал | Что утверждается | Что случайно | Ширина при $n\to\infty$ | Проверено |
|---|---|---|---|---|
| доверительный для $\theta$ | $P_\theta(\theta\in C(X))\ge1-\alpha$ при каждом $\theta$, *до* получения данных | концы $C(X)$ | $\to0$ как $1/\sqrt n$ | табл. 13.1, 13.2; `check_13_theory.py`, `check_13_binomial.py` |
| «$P(\theta\in[2.1;\,3.4])=0.95$» для посчитанного интервала | в частотной постановке **неверно**: $\theta$ не случаен, вероятность 0 или 1; условное покрытие может быть любым | — | — | Утв. 13.11: при $R\ge\frac12$ покрытие {{theory:welch.cover_given_r_ge_half|.0f}}, при $R<\frac12$ — {{theory:welch.cover_given_r_lt_half.p_hat|.3f}} |
| байесовский достоверный | $P(\theta\in C(x)\mid X=x)=1-\alpha$ для *этих* данных при априорном $\pi$ | $\theta$ (апостериорно) | $\to0$ | Утв. 13.12: среднее покрытие {{binomial:bayes.1.avg_cover_prior|.4f}}, при малых $p$ — до 0 |
| предсказания для $X_{n+1}$ | $P(X_{n+1}\in C(X))\ge1-\alpha$ по совместному закону | концы и $X_{n+1}$ | $\to$ ширина центральной части закона, $2z\sigma$ | Th. 13.9: MC {{theory:prediction.normal.cover_pi.p_hat|.4f}}; CI вместо PI — {{theory:prediction.normal.cover_ci_as_pi.p_hat|.3f}} |
| толерантный $(\beta,\gamma)$ | $P(\text{доля закона в }C\ge\beta)\ge\gamma$ | концы | $\to$ центральные $\beta$ закона, $2z_{(1+\beta)/2}\sigma$ | Th. 13.10, табл. 13.3 |

**Табл. 13.7. Какой интервал брать** (покрытия — `check_13_binomial.py`, `check_13_robustness.py`, `check_13_examples.py`).

| Задача | Рекомендуется | Избегать | Условия |
|---|---|---|---|
| среднее, $\sigma$ неизвестна | $\bar X\pm t_{n-1}s/\sqrt n$ | $z$ с $s$ при малых $n$ | нормальность или $n$ порядка десятков при умеренной асимметрии; при сильной скошенности — бутстреп (гл. 17) или преобразование |
| дисперсия | $\chi^2$ — только для нормальных данных | $\chi^2$ при $\gamma_2\ne0$ | иначе — бутстреп или асимптотика с $\hat\mu_4$ |
| доля | Уилсон, Джеффрис; Клоппер–Пирсон, если нужна гарантия | Вальд | особенно при $np$ или $n(1-p)$ меньше 10–20 |
| ноль событий из $n$ | верхняя граница $1-\alpha^{1/n}\approx3/n$ | «$p=0$» | 95%, одностороннее |
| счёт Пуассона | Гарвуд, score | Вальд при малых $x$ | — |
| медиана или квантиль | порядковые статистики (Th. 13.8) | — | только непрерывность |
| разность двух долей | Ньюкомб | Вальд при малых счётах | независимые выборки |
| среднее временного ряда | батч-средние, Ньюи–Уэст | $s/\sqrt n$ | долгие ряды; при сильной зависимости — модель (гл. 20) |
| несколько интервалов сразу | Бонферрони, Шидак | по 95% каждый | — |

| Величина | Формула |
|---|---|
| объём для доли с погрешностью $\pm E$ | $n=\lceil z^2\,p(1-p)/E^2\rceil\le\lceil z^2/(4E^2)\rceil$ ({{theory:sample_size.n_prop}} при $E=0.03$) |
| объём для среднего | $n=\lceil(z\sigma/E)^2\rceil$ |
| «правило трёх» | ноль событий из $n$: $p\le1-0.05^{1/n}\approx3/n$ (95%, одностороннее) |
| перекрытие двух интервалов | при равных SE интервалы расходятся при разности $2z\cdot\mathrm{SE}={{theory:overlap.overlap_threshold_se|.2f}}$ SE, а различие значимо уже при $z\sqrt2\,\mathrm{SE}={{theory:overlap.test_threshold_se|.2f}}$ SE |

> **Когда это применимо.**
>
> - **Независимость.** Почти все формулы главы требуют независимых наблюдений. При автокорреляции интервал $s/\sqrt n$ занижен в $\sqrt{(1+\varphi)/(1-\varphi)}$ раз (Th. 13.15); при кластерах (ученики одного класса, пользователи одного города) — аналогично.
> - **Модель.** Точные интервалы точны только в своей модели: $t$ и $\chi^2$ — для нормальных данных, Клоппер–Пирсон — для независимых испытаний с одинаковым $p$. Порядковые статистики требуют лишь непрерывности.
> - **Выбор после просмотра данных.** Интервал, построенный для параметра, выбранного *потому что* он выглядит интересно (лучший из 20 вариантов), не имеет заявленного уровня — нужна поправка на множественность.
> - **Дискретность.** Для дискретных данных точный уровень недостижим (без рандомизации); выбирайте между гарантией (Клоппер–Пирсон) и точностью в среднем (Уилсон, Джеффрис).

# 13.6 Примеры

## Пример 13.1 (канонический): снотворное Стьюдента

*Данные* — прирост сна (часы) у 10 пациентов под действием двух снотворных (Cushny и Peebles, 1905; анализ Стьюдента, 1908; набор `sleep` в R). Анализируем разности $d_i$ «препарат 2 минус препарат 1»: {{examples:sleep.d.0|.1f}}, {{examples:sleep.d.1|.1f}}, {{examples:sleep.d.2|.1f}}, {{examples:sleep.d.3|.1f}}, {{examples:sleep.d.4|.1f}}, {{examples:sleep.d.5|.1f}}, {{examples:sleep.d.6|.1f}}, {{examples:sleep.d.7|.1f}}, {{examples:sleep.d.8|.1f}}, {{examples:sleep.d.9|.1f}}.

1. $\bar d={{examples:sleep.mean|.2f}}$, $s={{examples:sleep.sd|.4f}}$, $\mathrm{SE}=s/\sqrt{10}={{examples:sleep.se|.4f}}$, $t_{9;0.975}={{examples:sleep.tq|.4f}}$.
2. *$t$-интервал* (Следствие 13.3): $[{{examples:sleep.t_ci.0|.4f}},\ {{examples:sleep.t_ci.1|.4f}}]$. Совпадает со `scipy.stats.ttest_rel(...).confidence_interval()` и с опубликованным результатом R `t.test(..., paired = TRUE)`: $[0.7001142,\ 2.4598858]$. Ноль в интервал не попал: препарат 2 даёт больше сна.
3. *$z$-интервал с $s$*: $[{{examples:sleep.z_ci.0|.3f}},\ {{examples:sleep.z_ci.1|.3f}}]$. Он уже, но его истинный уровень при $n=10$ — лишь {{examples:sleep.z_s_exact_cover|.3f}}.
4. *Интервал для медианы без нормальности* (Th. 13.8): $[d_{(2)},d_{(9)}]=[{{examples:sleep.median_ci.0|.1f}},\ {{examples:sleep.median_ci.1|.1f}}]$ с коэффициентом {{examples:sleep.median_ci_cover|.4f}}; выборочная медиана {{examples:sleep.median|.2f}}.
5. *Интервал для $\sigma$* (при нормальности): $[{{examples:sleep.sigma_ci.0|.3f}},\ {{examples:sleep.sigma_ci.1|.3f}}]$ — разброс эффекта между пациентами известен плохо.
6. *Интервал предсказания* для следующего пациента: $[{{examples:sleep.pi.0|.2f}},\ {{examples:sleep.pi.1|.2f}}]$. Он содержит отрицательные значения: средний эффект надёжно положителен, но у отдельного пациента препарат 2 может оказаться хуже.

Последний пункт — главный урок примера: «эффект значим» относится к среднему, а не к каждому пациенту. Наблюдение $d=4.6$ тянет $s$ вверх; при сомнениях в нормальности медианный интервал (п. 4) надёжнее.

## Пример 13.2 (из жизни): опрос, A/B-тест и ноль отказов

*Опрос.* {{examples:polls.poll.x}} из {{examples:polls.poll.n}} опрошенных за кандидата: $\hat p={{examples:polls.poll.p_hat|.2f}}$. Интервалы: Вальд $[{{examples:polls.poll.wald.0|.4f}},\ {{examples:polls.poll.wald.1|.4f}}]$, Уилсон $[{{examples:polls.poll.wilson.0|.4f}},\ {{examples:polls.poll.wilson.1|.4f}}]$, Клоппер–Пирсон $[{{examples:polls.poll.cp.0|.4f}},\ {{examples:polls.poll.cp.1|.4f}}]$. При $p$ около 1/2 и $n=1000$ они практически совпадают, а «±3%» в новостях — это $1.96\sqrt{0.25/n}$; для неё нужно {{theory:sample_size.n_prop}} респондентов. Интервал содержит 0.5, поэтому выборка не позволяет утверждать, что кандидат лидирует. Он учитывает только выборочную ошибку — не смещение выборки и не неответы.

*A/B-тест.* Контроль: {{examples:polls.ab.x1}} конверсий из {{examples:polls.ab.n1}} ({{examples:polls.ab.p1|pct}}), вариант: {{examples:polls.ab.x2}} из {{examples:polls.ab.n2}} ({{examples:polls.ab.p2|pct}}). Относительный рост {{examples:polls.ab.rel_lift|pct}} звучит внушительно, но 95%-й интервал для разности долей — Вальд $[{{examples:polls.ab.wald.0|.4f}},\ {{examples:polls.ab.wald.1|.4f}}]$, Ньюкомб $[{{examples:polls.ab.newcombe.0|.4f}},\ {{examples:polls.ab.newcombe.1|.4f}}]$ (совпадает со `statsmodels`) — содержит 0. Данных не хватает, чтобы отличить эффект от шума.

**Табл. 13.8. Точное покрытие 95%-х интервалов для разности двух долей** (`check_13_examples.py`; двойное суммирование по $(x_1,x_2)$).

| $n$ в каждой группе | $p_1$ | $p_2$ | Вальд | Ньюкомб |
|---|---|---|---|---|
| {{examples:polls.ab.coverage.0.n}} | {{examples:polls.ab.coverage.0.p1}} | {{examples:polls.ab.coverage.0.p2}} | {{examples:polls.ab.coverage.0.wald|.4f}} | {{examples:polls.ab.coverage.0.newcombe|.4f}} |
| {{examples:polls.ab.coverage.1.n}} | {{examples:polls.ab.coverage.1.p1}} | {{examples:polls.ab.coverage.1.p2}} | {{examples:polls.ab.coverage.1.wald|.4f}} | {{examples:polls.ab.coverage.1.newcombe|.4f}} |
| {{examples:polls.ab.coverage.2.n}} | {{examples:polls.ab.coverage.2.p1}} | {{examples:polls.ab.coverage.2.p2}} | {{examples:polls.ab.coverage.2.wald|.4f}} | {{examples:polls.ab.coverage.2.newcombe|.4f}} |
| {{examples:polls.ab.coverage.3.n}} | {{examples:polls.ab.coverage.3.p1}} | {{examples:polls.ab.coverage.3.p2}} | {{examples:polls.ab.coverage.3.wald|.4f}} | {{examples:polls.ab.coverage.3.newcombe|.4f}} |

*Ноль отказов.* Испытано {{binomial:rule_of_three.2.n}} изделий, отказов нет. Оценка «$p=0$» бесполезна. Односторонняя 95%-я граница Клоппера–Пирсона равна $1-0.05^{1/n}={{binomial:rule_of_three.2.cp_one_sided|.5f}}$, что почти совпадает с «правилом трёх» $3/n={{binomial:rule_of_three.2.three_over_n|.3f}}$: $\ln0.05\approx-3$, а $1-e^{-3/n}\approx3/n$. Интервал Вальда при $x=0$ вырождается в точку $\{0\}$ (Утв. 13.7).

## Пример 13.3 (временные ряды и хаос): средние по траектории

*AR(1).* Покрытие 95%-х интервалов для среднего гауссовского AR(1) по {{examples:ar1.M|grp}} рядам (табл. 13.9). Наивный интервал $\bar X\pm t\,s/\sqrt n$ сходится к пределу Th. 13.15, а не к 0.95. Интервал с *известной* $\operatorname{Var}\bar X$ точен при любом $n$ ($\bar X$ нормально). Батч-средние и Ньюи–Уэст исправляют ситуацию, но при $\varphi=0.9$ и $n=200$ ещё далеки от номинала: долгосрочную дисперсию трудно оценить, когда корреляции затухают медленно. Наша реализация Ньюи–Уэста совпала со `statsmodels` (`OLS(...).fit(cov_type="HAC")`) до $10^{-10}$.

**Табл. 13.9. Покрытие 95%-х интервалов для среднего AR(1)** (`check_13_examples.py`; батч-средние — 20 блоков; SE ratio — медиана отношения оценённой стандартной ошибки к истинной).

| $\varphi$ | $n$ | $n\operatorname{Var}\bar X/\gamma(0)$ | наивный | предел (Th. 13.15) | Ньюи–Уэст ($L$) | батч-средние | известная $\operatorname{Var}\bar X$ | SE ratio: НУ / БС |
|---|---|---|---|---|---|---|---|---|
| 0 | {{examples:ar1.rows.1.n}} | {{examples:ar1.rows.1.inflation_exact|.2f}} | {{examples:ar1.rows.1.naive|.3f}} | {{examples:ar1.rows.1.naive_limit|.3f}} | {{examples:ar1.rows.1.nw|.3f}} ({{examples:ar1.rows.1.L_nw}}) | {{examples:ar1.rows.1.bm|.3f}} | {{examples:ar1.rows.1.known.p_hat|.3f}} | {{examples:ar1.rows.1.nw_se_ratio_median|.2f}} / {{examples:ar1.rows.1.bm_se_ratio_median|.2f}} |
| 0.5 | {{examples:ar1.rows.2.n}} | {{examples:ar1.rows.2.inflation_exact|.2f}} | {{examples:ar1.rows.2.naive|.3f}} | {{examples:ar1.rows.2.naive_limit|.3f}} | {{examples:ar1.rows.2.nw|.3f}} ({{examples:ar1.rows.2.L_nw}}) | {{examples:ar1.rows.2.bm|.3f}} | {{examples:ar1.rows.2.known.p_hat|.3f}} | {{examples:ar1.rows.2.nw_se_ratio_median|.2f}} / {{examples:ar1.rows.2.bm_se_ratio_median|.2f}} |
| 0.5 | {{examples:ar1.rows.3.n}} | {{examples:ar1.rows.3.inflation_exact|.2f}} | {{examples:ar1.rows.3.naive|.3f}} | {{examples:ar1.rows.3.naive_limit|.3f}} | {{examples:ar1.rows.3.nw|.3f}} ({{examples:ar1.rows.3.L_nw}}) | {{examples:ar1.rows.3.bm|.3f}} | {{examples:ar1.rows.3.known.p_hat|.3f}} | {{examples:ar1.rows.3.nw_se_ratio_median|.2f}} / {{examples:ar1.rows.3.bm_se_ratio_median|.2f}} |
| 0.9 | {{examples:ar1.rows.4.n}} | {{examples:ar1.rows.4.inflation_exact|.2f}} | {{examples:ar1.rows.4.naive|.3f}} | {{examples:ar1.rows.4.naive_limit|.3f}} | {{examples:ar1.rows.4.nw|.3f}} ({{examples:ar1.rows.4.L_nw}}) | {{examples:ar1.rows.4.bm|.3f}} | {{examples:ar1.rows.4.known.p_hat|.3f}} | {{examples:ar1.rows.4.nw_se_ratio_median|.2f}} / {{examples:ar1.rows.4.bm_se_ratio_median|.2f}} |
| 0.9 | {{examples:ar1.rows.5.n}} | {{examples:ar1.rows.5.inflation_exact|.2f}} | {{examples:ar1.rows.5.naive|.3f}} | {{examples:ar1.rows.5.naive_limit|.3f}} | {{examples:ar1.rows.5.nw|.3f}} ({{examples:ar1.rows.5.L_nw}}) | {{examples:ar1.rows.5.bm|.3f}} | {{examples:ar1.rows.5.known.p_hat|.3f}} | {{examples:ar1.rows.5.nw_se_ratio_median|.2f}} / {{examples:ar1.rows.5.bm_se_ratio_median|.2f}} |

*Логистическое отображение $f(x)=4x(1-x)$.* Детерминированная хаотическая траектория со случайным стартом из инвариантного закона арксинуса (гл. 7, 8) — стационарный процесс. Используем сопряжение $x_t=\sin^2(\pi\theta_t)$, $\theta_t=2^t\theta_0\bmod1$ (Th. 8.12): двоичные цифры $\theta_t$ — это цифры $\theta_0$, сдвинутые на $t$ позиций. Поэтому, выбрав $n+53$ случайных бит, мы получаем *точную* орбиту длины $n$ (с округлением $2^{-53}$ в каждой точке), без накопления ошибок. Наблюдаемые:

- $x_t$: $\mathbb Ex=\frac12$; $x=\frac12-\frac12\cos2\pi\theta$, и все автоковариации при $h\ge1$ равны нулю (частоты $2^t$ и $2^{t+h}$ различны);
- $x_t^2=\frac38-\frac12\cos2\pi\theta_t+\frac18\cos4\pi\theta_t$: $\gamma(0)=\frac{17}{128}$, $\gamma(1)=\frac18\cdot(-\frac12)\cdot\frac12=-\frac1{32}$, $\gamma(h)=0$ при $h\ge2$, и $\sigma^2_{LR}=\frac{17}{128}-\frac2{32}=\frac9{128}$ — *меньше* $\gamma(0)$;
- $\ln\lvert f'(x_t)\rvert$: среднее $\ln2$ (показатель Ляпунова); по Th. 8.12 сумма телескопируется, и $\sigma^2_{LR}=0$.

По {{examples:logistic.M|grp}} орбитам длины {{examples:logistic.n|grp}} (`check_13_examples.py`): $\hat\gamma(0)$ и $\hat\gamma(1)$ для $x^2$ в среднем {{examples:logistic.x2.gamma0_est.mc_mean|.5f}} и {{examples:logistic.x2.gamma1_est.mc_mean|.5f}} против $\frac{17}{128}=0.13281$ и $-\frac1{32}=-0.03125$; $n\operatorname{Var}\bar g$ — {{examples:logistic.x2.nvar_mc|.4f}} против точных {{examples:logistic.x2.nvar_formula|.4f}}.

**Табл. 13.10. Покрытие 95%-х интервалов для средних по орбите логистического отображения** ($n={{examples:logistic.n|grp}}$, {{examples:logistic.M|grp}} орбит; `check_13_examples.py`).

| Наблюдаемая | истинное среднее | наивный | Ньюи–Уэст | батч-средние | известная $\sigma_{LR}$ |
|---|---|---|---|---|---|
| $x$ | 1/2 | {{examples:logistic.x.cover_naive|.4f}} | {{examples:logistic.x.cover_nw|.4f}} | {{examples:logistic.x.cover_bm|.4f}} | {{examples:logistic.x.cover_known|.4f}} |
| $x^2$ | 3/8 | {{examples:logistic.x2.cover_naive|.4f}} (предел {{examples:logistic.x2.naive_limit|.4f}}) | {{examples:logistic.x2.cover_nw|.4f}} | {{examples:logistic.x2.cover_bm|.4f}} | {{examples:logistic.x2.cover_known|.4f}} |
| $\ln\lvert f'(x)\rvert$ | $\ln2$ | {{examples:logistic.lyap.cover_naive|.4f}} | {{examples:logistic.lyap.cover_nw|.4f}} | {{examples:logistic.lyap.cover_bm|.4f}} | — |

Три урока. (1) Для $x$ детерминированная хаотическая последовательность ведёт себя как независимая, и наивный интервал работает. (2) Для $x^2$ отрицательная автокорреляция делает наивный интервал *слишком широким* (покрытие {{examples:logistic.x2.cover_naive|.3f}}): это тоже ошибка — мы недооцениваем точность. (3) Для показателя Ляпунова все «стандартные» интервалы бесполезно широки: истинная погрешность убывает как $1/n$, а не $1/\sqrt n$ (Th. 8.12). Итерации $x\leftarrow4x(1-x)$ в плавающей арифметике дают другую траекторию уже к $t\approx50$ (рис. 13.7: максимальное расхождение с точной орбитой при $t=60$ — {{examples:logistic.float.max_dev_t60|.2f}}), но статистически ведут себя так же: на {{examples:logistic.float.M|grp}} орбитах покрытие для $x^2$ — {{examples:logistic.float.naive|.3f}} (наивный) и {{examples:logistic.float.bm|.3f}} (батч-средние).

![](figures/fig07_timeseries.png)

*Рис. 13.7.* Слева — покрытие интервалов для среднего AR(1) как функция $\varphi$; линия — предел наивного интервала (Th. 13.15). В центре — точная орбита логистического отображения и итерации в float64 с той же стартовой точкой. Справа — покрытие для средних по орбите (`check_13_examples.py`).

## Пример 13.4 (ML): насколько точна точность модели

*Реальные данные.* Логистическая регрессия на наборе breast cancer (`sklearn`, {{examples:ml.bc.n_total}} опухолей) верно классифицировала {{examples:ml.bc.correct}} из {{examples:ml.bc.n_test}} тестовых случаев: точность {{examples:ml.bc.acc|.4f}}. Интервал Вальда $[{{examples:ml.bc.wald.0|.4f}},\ {{examples:ml.bc.wald.1|.4f}}]$ выходит за 1 — абсурд, типичный для Вальда около границы. Уилсон: $[{{examples:ml.bc.wilson.0|.4f}},\ {{examples:ml.bc.wilson.1|.4f}}]$; Клоппер–Пирсон: $[{{examples:ml.bc.cp.0|.4f}},\ {{examples:ml.bc.cp.1|.4f}}]$. Честный отчёт: «точность от {{examples:ml.bc.wilson.0|pct}} до {{examples:ml.bc.wilson.1|pct}}». Интервал учитывает только случайность тестовой выборки, но не неопределённость обучения и не сдвиг распределения в будущем.

*Симуляция с известной истиной.* Синтетическая задача (`make_classification`): две модели обучены на {{examples:ml.n_train|grp}} объектах, а их «истинные» точности измерены на пуле из {{examples:ml.n_pool|grp}} объектов. Логистическая регрессия A: {{examples:ml.accA|.4f}}; дерево глубины 6 B: {{examples:ml.accB|.4f}}. Тестовые выборки объёма $m$ берём из пула с возвращением, поэтому число верных ответов ровно биномиально, и покрытие можно посчитать точно.

**Табл. 13.11. Интервалы для точности классификатора и для разности точностей двух моделей на одном тесте** (`check_13_examples.py`; {{examples:ml.M|grp}} тестовых выборок на точку; для точности A — MC и точно в скобках).

| $m$ | Вальд | Уилсон | Клоппер–Пирсон | разность: парный | непарный | ширина парного / непарного | доля интервалов без 0: парный / непарный |
|---|---|---|---|---|---|---|---|
| {{examples:ml.rows.0.m}} | {{examples:ml.rows.0.wald.p_hat|.3f}} ({{examples:ml.rows.0.wald.p_true|.3f}}) | {{examples:ml.rows.0.wilson.p_hat|.3f}} ({{examples:ml.rows.0.wilson.p_true|.3f}}) | {{examples:ml.rows.0.cp.p_hat|.3f}} ({{examples:ml.rows.0.cp.p_true|.3f}}) | {{examples:ml.rows.0.paired_cover|.3f}} | {{examples:ml.rows.0.unpaired_cover|.3f}} | {{examples:ml.rows.0.paired_width|.3f}} / {{examples:ml.rows.0.unpaired_width|.3f}} | {{examples:ml.rows.0.paired_excludes0|.3f}} / {{examples:ml.rows.0.unpaired_excludes0|.3f}} |
| {{examples:ml.rows.1.m}} | {{examples:ml.rows.1.wald.p_hat|.3f}} ({{examples:ml.rows.1.wald.p_true|.3f}}) | {{examples:ml.rows.1.wilson.p_hat|.3f}} ({{examples:ml.rows.1.wilson.p_true|.3f}}) | {{examples:ml.rows.1.cp.p_hat|.3f}} ({{examples:ml.rows.1.cp.p_true|.3f}}) | {{examples:ml.rows.1.paired_cover|.3f}} | {{examples:ml.rows.1.unpaired_cover|.3f}} | {{examples:ml.rows.1.paired_width|.3f}} / {{examples:ml.rows.1.unpaired_width|.3f}} | {{examples:ml.rows.1.paired_excludes0|.3f}} / {{examples:ml.rows.1.unpaired_excludes0|.3f}} |
| {{examples:ml.rows.2.m}} | {{examples:ml.rows.2.wald.p_hat|.3f}} ({{examples:ml.rows.2.wald.p_true|.3f}}) | {{examples:ml.rows.2.wilson.p_hat|.3f}} ({{examples:ml.rows.2.wilson.p_true|.3f}}) | {{examples:ml.rows.2.cp.p_hat|.3f}} ({{examples:ml.rows.2.cp.p_true|.3f}}) | {{examples:ml.rows.2.paired_cover|.3f}} | {{examples:ml.rows.2.unpaired_cover|.3f}} | {{examples:ml.rows.2.paired_width|.3f}} / {{examples:ml.rows.2.unpaired_width|.3f}} | {{examples:ml.rows.2.paired_excludes0|.3f}} / {{examples:ml.rows.2.unpaired_excludes0|.3f}} |

Модели ошибаются на одних и тех же «трудных» объектах: корреляция индикаторов правильного ответа {{examples:ml.corr_AB|.3f}}. Поэтому непарный интервал $\sqrt{\hat p_A(1-\hat p_A)/m+\hat p_B(1-\hat p_B)/m}$ завышает разброс разности (покрытие {{examples:ml.rows.1.unpaired_cover|.3f}} при $m=200$ вместо 0.95) и реже обнаруживает различие. Парный интервал по разностям $d_i=c_{A,i}-c_{B,i}$ точен и при $m=200$ обнаруживает, что B лучше, вдвое чаще. При $m=50$ даже честный интервал для точности одной модели имеет ширину около {{examples:ml.rows.0.wilson_width|.2f}}: сравнивать модели по сотне тестовых примеров бессмысленно.

![](figures/fig08_ml.png)

*Рис. 13.8.* Слева — покрытие интервалов для точности модели A как функция размера теста (линии — точно, кружки — MC). В центре и справа — парный и непарный интервалы для разности точностей: покрытие и доля интервалов, не содержащих 0 (`check_13_examples.py`).

# 13.7 Типичные ошибки

1. **«С вероятностью 95% параметр лежит в $[a,b]$».** Для посчитанного интервала это неверно в частотной постановке: 95% — доля накрывающих интервалов при повторении процедуры (рис. 13.1). Условное покрытие может быть и 1/3, и 1 (Утв. 13.11). Если нужна вероятность для параметра — это байесовский интервал с явным априорным законом (Утв. 13.12).
2. **«95% данных лежат в доверительном интервале».** Доверительный интервал для среднего сужается как $1/\sqrt n$; для отдельных наблюдений нужен интервал предсказания или толерантный. Подмена даёт покрытие {{theory:prediction.normal.exact_ci_as_pi|.2f}} при $n=10$.
3. **«Интервалы перекрываются — значит, различия нет».** При равных SE различие значимо на уровне 5% уже при разности {{theory:overlap.test_threshold_se|.2f}} SE, а перекрываться интервалы перестают лишь при {{theory:overlap.overlap_threshold_se|.2f}} SE. Правило «нет перекрытия» имеет уровень {{theory:overlap.size_of_overlap_rule|.4f}}, а не 0.05. Нужен интервал для разности.
4. **Интервал Вальда для доли.** Минимальное покрытие при $n=50$ — {{binomial:table.2.wald.min|.2f}}; выход за $[0,1]$; вырождение при $x=0$. Используйте Уилсона или Джеффриса.
5. **$z$ вместо $t$ при малых $n$.** При $n=5$ покрытие «95%-го» $z$-интервала с $s$ — {{theory:pivots.rows.0.exact_z_s|.3f}}.
6. **$\chi^2$-интервал для дисперсии ненормальных данных.** При $\gamma_2=6$ покрытие стремится к {{robustness:var_interval.exponential.limit|.2f}}, и рост $n$ не помогает.
7. **Игнорирование автокорреляции.** При $\varphi=0.9$ наивный интервал для среднего накрывает в {{examples:ar1.rows.5.naive|pct}} случаев.
8. **Множественность.** Из 20 независимых 95%-х интервалов все верны лишь с вероятностью {{theory:simultaneous.rows.4.naive_exact|.2f}}.
9. **Непарное сравнение парных данных.** Сравнивая две модели на одном тесте, считайте интервал по разностям (пример 13.4).

# 13.8 Задачи

**Вычислительные (с ответами; проверка — `check_13_problems.py`).**

**З1.** Двенадцать измерений массы (г): {{problems:Z1.data.0}}, {{problems:Z1.data.1}}, {{problems:Z1.data.2}}, {{problems:Z1.data.3}}, {{problems:Z1.data.4}}, {{problems:Z1.data.5}}, {{problems:Z1.data.6}}, {{problems:Z1.data.7}}, {{problems:Z1.data.8}}, {{problems:Z1.data.9}}, {{problems:Z1.data.10}}, {{problems:Z1.data.11}}. Постройте 95%-е интервалы для $\mu$ и для $\sigma$ (нормальная модель).
*Ответ.* $\bar x={{problems:Z1.mean|.4f}}$, $s={{problems:Z1.sd|.4f}}$; $\mu\in[{{problems:Z1.ci.0|.3f}},\ {{problems:Z1.ci.1|.3f}}]$; $\sigma\in[{{problems:Z1.sigma_ci.0|.3f}},\ {{problems:Z1.sigma_ci.1|.3f}}]$.

**З2.** {{problems:Z2.k}} из {{problems:Z2.n}} респондентов пользуются услугой. Постройте интервалы Уилсона и Клоппера–Пирсона. Сколько респондентов нужно для погрешности ±2%?
*Ответ.* Уилсон $[{{problems:Z2.wilson.0|.4f}},\ {{problems:Z2.wilson.1|.4f}}]$, Клоппер–Пирсон $[{{problems:Z2.cp.0|.4f}},\ {{problems:Z2.cp.1|.4f}}]$; {{problems:Z2.n_for_2pct}} при худшем $p=\frac12$ или {{problems:Z2.n_for_2pct_p032}}, если заранее известно $p\approx0.32$.

**З3.** {{problems:Z3.n}} испытаний без отказов. Найдите одностороннюю 95%-ю верхнюю границу вероятности отказа. Сколько испытаний без отказов нужно, чтобы утверждать $p<0.5\%$?
*Ответ.* $1-0.05^{1/200}={{problems:Z3.cp_upper_one_sided|.5f}}$ (правило трёх: {{problems:Z3.rule3|.3f}}); $n\ge\ln0.05/\ln0.995$, то есть {{problems:Z3.n_needed_05pct}}.

**З4.** Для $n={{problems:Z4.n}}$ найдите интервал $[X_{(j)},X_{(n+1-j)}]$ для медианы с коэффициентом не ниже 0.95 и максимальным $j$.
*Ответ.* $j={{problems:Z4.j}}$, $[X_{(8)},X_{(18)}]$, коэффициент {{problems:Z4.cover|.4f}}; при $j=9$ было бы {{problems:Z4.cover_next|.4f}}.

**З5.** По $n={{problems:Z5.n}}$ деталям $\bar x={{problems:Z5.mean}}$ мм, $s={{problems:Z5.sd}}$ мм. Постройте 95%-е доверительный интервал для среднего, интервал предсказания для следующей детали и толерантный интервал, содержащий 90% продукции с уверенностью 95%.
*Ответ.* $[{{problems:Z5.ci.0|.2f}},\ {{problems:Z5.ci.1|.2f}}]$; $[{{problems:Z5.pi.0|.2f}},\ {{problems:Z5.pi.1|.2f}}]$; $k={{problems:Z5.k_tol|.4f}}$, $[{{problems:Z5.tol.0|.2f}},\ {{problems:Z5.tol.1|.2f}}]$.

**З6.** За год произошло {{problems:Z6.x}} аварий. Постройте точный 95%-й интервал для годовой интенсивности и сравните его с интервалами Вальда и score.
*Ответ.* Гарвуд $[{{problems:Z6.garwood.0|.3f}},\ {{problems:Z6.garwood.1|.3f}}]$; Вальд $[{{problems:Z6.wald.0|.3f}},\ {{problems:Z6.wald.1|.3f}}]$; score $[{{problems:Z6.score.0|.3f}},\ {{problems:Z6.score.1|.3f}}]$. Интервал Вальда симметричен и сдвинут влево относительно точного.

**Концептуальные (с указаниями).**

**К1.** Врач говорит: «95%-й интервал для эффекта — [0.7; 2.5] часа, значит, у 95% пациентов эффект в этих пределах». Что не так? *Указание:* пример 13.1, п. 6.

**К2.** Почему интервал Клоппера–Пирсона при $n=100$ имеет покрытие не ниже 0.95, но не ровно 0.95 ни при каком $p$ на сетке? *Указание:* дискретность $X$ и Лемма 13.4.

**К3.** Постройте интервал для $\sigma$, если известен интервал $[a,b]$ для $\sigma^2$. Почему для $\sigma$ уровень сохраняется, а для $1/\sigma^2$ — тоже? Верно ли то же для интервала Вальда? *Указание:* монотонные преобразования; Th. 12.1.

**К4.** Объясните, почему среднее покрытие байесовского интервала по априорному закону равно $1-\alpha$, хотя при отдельных $p$ оно может быть близко к нулю. *Указание:* Утв. 13.12.

**К5.** Вы построили 95%-е интервалы для 40 метрик A/B-теста, и в трёх ноль не попал. Что можно утверждать? *Указание:* Th. 13.13.

**Продвинутые (без ответов).**

**П1.** Докажите, что интервал Уилсона содержится в $[0,1]$ при любых $x$ и $n$ и что его центр смещён к $\frac12$. Найдите $n$, при котором минимальное покрытие Уилсона на сетке $p\in[0.01,0.99]$ впервые превышает 0.93.

**П2.** Постройте интервал для разности медиан двух независимых выборок методом Ходжеса–Лемана и проверьте его покрытие Монте-Карло для нормальных и экспоненциальных данных.

**П3 (мини-проект).** Для AR(1) с $\varphi=0.9$ сравните покрытие батч-средних при $b=5,10,20,50$ блоках и Ньюи–Уэста с разной шириной окна. Найдите компромисс «смещение оценки $\sigma^2_{LR}$ — её дисперсия» и объясните, почему при $n=200$ ни один метод не даёт 0.95.

# 13.9 Вопросы для самопроверки

1. Сформулируйте определение доверительного интервала уровня $1-\alpha$. Что в нём случайно?
2. Почему нельзя сказать «параметр лежит в этом интервале с вероятностью 0.95»? Приведите пример, где после наблюдения покрытие известно точно.
3. Что такое центральная статистика? Постройте с её помощью интервал для $\lambda$ экспоненциального закона.
4. Почему для дискретных данных нельзя построить точный (не рандомизированный) интервал? Что гарантирует Клоппер–Пирсон?
5. Чем интервал предсказания отличается от доверительного? Как ведут себя их ширины с ростом $n$?
6. Что такое толерантный интервал? Сколько наблюдений нужно, чтобы $[\min,\max]$ содержал 95% закона с уверенностью 95%?
7. Почему интервал Вальда для доли плох и при каких $p$ особенно?
8. Как автокорреляция влияет на интервал для среднего? Как это исправить?
9. Чем байесовский интервал отличается от доверительного по смыслу гарантии?
10. Как изменится уровень семейства из $k$ интервалов, и что делает поправка Бонферрони?

# 13.10 Что дальше

- **Гл. 14** — проверка гипотез: двойственность «интервал ↔ критерий» (параметр $\theta_0$ не отвергается на уровне $\alpha$ тогда и только тогда, когда он лежит в интервале уровня $1-\alpha$), $p$-значения, мощность.
- **Гл. 15** — $t$- и $\chi^2$-критерии на основе Леммы 13.2, интервалы для разности средних (Уэлч).
- **Гл. 16** — проверка нормальности: когда можно доверять $t$- и $\chi^2$-интервалам (табл. 13.5).
- **Гл. 17** — бутстреп: интервалы без формулы, в том числе для показателей Ляпунова и энтропий, где формул нет.
- **Гл. 18** — ANOVA и одновременные интервалы для многих средних (Тьюки, Шеффе).
- **Гл. 20–21** — интервалы для автокорреляций и параметров ARMA.
- **Гл. 33** — байесовские достоверные интервалы и их связь с доверительными.

# Приложение: воспроизводимость

**Табл. 13.12. Сводка проверок главы** (собирается `render_chapter.py` из `results/*.json`).

| Показатель | Значение |
|---|---|
| центральные статистики, Лемма 13.4, порядковые статистики, предсказание, толерантность, Бонферрони (`check_13_theory.py`) | {{theory:total_checked}}, нарушений {{theory:total_violations}} |
| биномиальные и пуассоновские интервалы: консервативность Клоппера–Пирсона и Гарвуда, Утв. 13.7, Утв. 13.12, сверка со `statsmodels` (`check_13_binomial.py`) | {{binomial:total_checked}}, нарушений {{binomial:total_violations}} |
| устойчивость $t$- и $\chi^2$-интервалов (`check_13_robustness.py`) | {{robustness:total_checked}}, нарушений {{robustness:total_violations}} |
| примеры: `scipy`, опубликованный результат R, `statsmodels` (Ньюкомб, Вальд, Ньюи–Уэст) (`check_13_examples.py`) | {{examples:total_checked}}, нарушений {{examples:total_violations}} |
| ответы к задачам (`check_13_problems.py`) | {{problems:total_checked}}, нарушений {{problems:total_violations}} |
| сверки «частота против точной вероятности» (MC) | {{summary:n_mc_checks}} |
| из них точное значение вне 95% CI | {{summary:n_not_covered}} (ожидаемо ≈ {{summary:expected_not_covered|.1f}}; $p$ избытка {{summary:pvalue_excess_misses|.2f}}) |
| $z$-сверки средних и дисперсий | {{summary:n_z_checks}}, из них $\lvert z\rvert>1.96$: {{summary:n_z_outside}} (ожидаемо ≈ {{summary:expected_z_outside|.1f}}) |
| максимальный $\lvert z\rvert$ | {{summary:max_abs_z_moments|.2f}} |

Все сверки с их значениями перечислены в `results/summary.json`. Сиды не подбирались. Многие сверки делаются на одних и тех же выборках (например, четыре интервала по одной биномиальной выборке), поэтому они зависимы: промах одной часто сопровождается промахом соседней.
