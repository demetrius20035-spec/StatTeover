---
title: "Глава 15. t- и χ²-критерии"
subtitle: "Стьюдент, Уэлч, парный критерий, критерии согласия и независимости — когда какой применим"
lang: ru
---

> **Как читать эту главу.** Как и в гл. 1–14, каждое число в тексте, таблицах и подписях получено скриптом из `scripts/` и подставлено автоматически из `results/*.json`. Размер критерия мы проверяем двумя способами. Где возможно — *точно*: перебором всех исходов (мультиномиальных, биномиальных, таблиц $2\times2$) или численным интегрированием. Иначе — Монте-Карло ($\ge 4\,000$ повторов); частоты Монте-Карло сверены с точными значениями 95%-интервалом Клоппера–Пирсона (гл. 13). Все статистики сверены с `scipy.stats` и `statsmodels` на тех же данных. Результаты, приведённые без доказательства, помечены.

# 15.1 Цели обучения и пререквизиты

После этой главы вы сможете:

- выводить точные законы одновыборочной, двухвыборочной и парной $t$-статистик при нормальности и объяснять, что от нормальности на самом деле требуется;
- выбирать между $t$-критерием с объединённой дисперсией и критерием Уэлча и вычислять реальный размер обоих (проблема Беренса–Фишера);
- понимать, почему парные данные нельзя анализировать непарным критерием — ни $t$, ни $\chi^2$;
- доказывать теорему Пирсона о пределе $\chi^2$, правильно считать число степеней свободы при оценённых параметрах и понимать, когда оно неверно (Чернов–Леман);
- применять $\chi^2$-критерии согласия и независимости, точный критерий Фишера и критерий Макнемара, знать границы применимости правила «ожидаемая частота $\ge5$»;
- распознавать ситуации, в которых $t$ и $\chi^2$ ломаются: асимметрия при малых $n$, эксцесс в критериях для дисперсий, зависимость наблюдений (временные ряды, хаос, повторные разбиения в ML).

**Пререквизиты:** гл. 8 — ЦПТ (Th. 8.1), лемма Слуцкого (Лемма 8.4); гл. 9 — ЗБЧ и непрерывные отображения; гл. 10 — многомерное нормальное распределение (Опр. 10.7, Th. 10.8), формула полной дисперсии (Th. 10.4), многомерная ЦПТ и многомерный дельта-метод (доказательство Утв. 10.13); гл. 12 — асимптотика ОМП (Th. 12.1 и её многомерный вариант); гл. 13 — законы $\chi^2$ и Стьюдента (Опр. 13.4), лемма Фишера (Лемма 13.2), неустойчивость $\chi^2$-интервала для дисперсии (Утв. 13.14); гл. 14 — размер, мощность, p-value, точный критерий Фишера (пример 14.1).

# 15.2 Мотивация

В 1908 году У. Госсет (псевдоним «Стьюдент») опубликовал данные о прибавке сна у 10 пациентов, которые по очереди принимали два снотворных. Если считать две колонки независимыми выборками, критерий Уэлча даёт p-value {{examples:sleep.p_welch|.3f}} — «эффекта нет». Если учесть, что это одни и те же люди, парный $t$-критерий даёт p-value {{examples:sleep.p_paired|.4f}}. Данные одни и те же. Разница в том, какое предположение о *структуре данных* заложено в критерий.

Эта глава о том, что $t$- и $\chi^2$-критерии на самом деле предполагают и что случается, когда предположение нарушено.

1. **Нормальность нужна меньше, чем кажется, а независимость — больше.** При экспоненциальных данных и $n=10$ одновыборочный $t$-критерий уровня 0.05 ошибается с вероятностью {{theory:robust.by.exp_10.size|.3f}}, при $n=500$ — {{theory:robust.by.exp_500.size|.3f}}: асимметрия лечится объёмом выборки. А две независимые, но автокоррелированные цепи Маркова $\chi^2$-критерий независимости объявляет связанными в {{examples:markov.by.s90.size|pct}} случаев, и объём выборки тут не помогает.
2. **У каждого критерия своя гипотеза.** На одних и тех же данных A/B-теста критерий Уэлча на выручке, тот же критерий на $\log(1+x)$ и $\chi^2$ по конверсии отвергают $H_0$ в {{examples:revenue.three.raw_reject|pct}}, {{examples:revenue.three.log_reject|pct}} и {{examples:revenue.three.conv_reject|pct}} случаев. Ошибки здесь нет: это три разные нулевые гипотезы.
3. **«Степени свободы» — не бухгалтерия, а геометрия.** При проверке нормальности по $k=8$ ячейкам с параметрами, оценёнными по сырым данным, правило «$k-1-d$» даёт размер {{theory:estimated.normal.lim_size_km3|.4f}}, а правило «$k-1$» — {{theory:estimated.normal.lim_size_km1|.4f}}. Неверны оба ответа: предел лежит между двумя законами $\chi^2$ (Th. 15.9).

# 15.3 Определения

Везде $\alpha$ — уровень значимости, $t_{f;q}$ и $\chi^2_{f;q}$ — квантили законов Стьюдента и $\chi^2$ (Опр. 13.4), $z_q$ — квантиль $N(0,1)$, $s^2$ — несмещённая выборочная дисперсия.

> **Определение 15.1 (одновыборочный $t$-критерий).** По выборке $X_1,\dots,X_n$ проверяется $H_0:\ \mathbb EX=\mu_0$ статистикой
> $$T=\frac{\bar X-\mu_0}{s/\sqrt n}.$$
> Двусторонний критерий отвергает $H_0$ при $\lvert T\rvert>t_{n-1;1-\alpha/2}$; p-value равно $2P(t_{n-1}>\lvert T\rvert)$.

> **Определение 15.2 (двухвыборочные $t$-критерии).** По независимым выборкам $X_1,\dots,X_{n_1}$ и $Y_1,\dots,Y_{n_2}$ проверяется $H_0:\ \mathbb EX=\mathbb EY$.
>
> - *Критерий Стьюдента с объединённой дисперсией:* $T_p=\dfrac{\bar X-\bar Y}{s_p\sqrt{1/n_1+1/n_2}}$, где $s_p^2=\dfrac{(n_1-1)s_1^2+(n_2-1)s_2^2}{n_1+n_2-2}$; квантили $t_{n_1+n_2-2}$.
> - *Критерий Уэлча:* $T_W=\dfrac{\bar X-\bar Y}{\sqrt{s_1^2/n_1+s_2^2/n_2}}$; квантили $t_{\hat\nu}$, где
> $$\hat\nu=\frac{(s_1^2/n_1+s_2^2/n_2)^2}{\dfrac{(s_1^2/n_1)^2}{n_1-1}+\dfrac{(s_2^2/n_2)^2}{n_2-1}}\quad\text{(формула Уэлча–Саттертуэйта)}.$$

> **Определение 15.3 (парный $t$-критерий).** Если наблюдения образуют пары $(X_i,Y_i)$, $i=1,\dots,n$ (один объект до и после, два метода на одном объекте), то парный критерий — это одновыборочный критерий Опр. 15.1 для разностей $D_i=X_i-Y_i$ и $\mu_0=0$.

> **Определение 15.4 (статистики согласия Пирсона и $G$).** Пусть $N=(N_1,\dots,N_k)\sim\mathrm{Mult}(n,p)$ — частоты $k$ ячеек, $H_0:\ p=p^0$ (все $p^0_j>0$), $E_j=np^0_j$ — ожидаемые частоты. Тогда
> $$X^2=\sum_{j=1}^k\frac{(N_j-E_j)^2}{E_j},\qquad G=2\sum_{j=1}^kN_j\ln\frac{N_j}{E_j}\quad(0\ln0=0).$$
> $G$ — это статистика отношения правдоподобия (Опр. 12.9) для мультиномиальной модели. *Размер эффекта* (по Коэну): $w^2=\sum_j(p_j-p_j^0)^2/p^0_j$.

> **Определение 15.5 (таблица сопряжённости).** Пусть $n$ объектов классифицированы по двум признакам с $r$ и $c$ уровнями, $N_{ij}$ — частоты, $R_i$ и $C_j$ — суммы по строкам и столбцам. *Гипотеза независимости*: $p_{ij}=a_ib_j$. *Гипотеза однородности* (строки — заранее выбранные группы с фиксированными $R_i$): распределение по столбцам одинаково во всех строках. Для обеих статистика одна: $X^2=\sum_{ij}(N_{ij}-\hat E_{ij})^2/\hat E_{ij}$, где $\hat E_{ij}=R_iC_j/n$. Для таблицы $2\times2$ $\begin{pmatrix}a&b\\c&d\end{pmatrix}$ определим $\varphi=\dfrac{ad-bc}{\sqrt{R_1R_2C_1C_2}}$ — коэффициент корреляции двух бинарных признаков; для $r\times c$ — $V$ Крамера: $V=\sqrt{X^2/(n(\min(r,c)-1))}$.

> **Определение 15.6 (критерии для дисперсий).** *$\chi^2$-критерий* для $H_0:\ \sigma^2=\sigma_0^2$ отвергает, когда $(n-1)s^2/\sigma_0^2$ лежит вне $[\chi^2_{n-1;\alpha/2},\chi^2_{n-1;1-\alpha/2}]$. *$F$-критерий* для $H_0:\ \sigma_1^2=\sigma_2^2$ использует $F=s_1^2/s_2^2$ и квантили закона Фишера $F_{n_1-1,n_2-1}$. *Критерий Брауна–Форсайта* (вариант Левена) — $t$-критерий с объединённой дисперсией (при $k$ группах — ANOVA, гл. 18), применённый к $\lvert X_i-\mathrm{med}(X)\rvert$ и $\lvert Y_i-\mathrm{med}(Y)\rvert$.

> **Определение 15.7 (критерий Макнемара).** Пусть для $n$ объектов наблюдаются пары бинарных исходов $(A_i,B_i)$ — например, верно ли ответили классификаторы $A$ и $B$ на $i$-м тестовом примере. Пусть $N_b=\#\{A=1,B=0\}$ и $N_c=\#\{A=0,B=1\}$ — числа расхождений. Для $H_0:\ P(A=1)=P(B=1)$ критерий Макнемара использует статистику $(N_b-N_c)^2/(N_b+N_c)$ с квантилями $\chi^2_1$. Его точная версия — биномиальный критерий $N_b\sim\mathrm{Bin}(N_b+N_c,1/2)$.

# 15.4 Теоремы и доказательства

## Точные законы $t$-статистик

> **Теорема 15.1 ($t$-статистики при нормальности).** **(a)** Если $X_i$ н.о.р. $N(\mu_0,\sigma^2)$, то $T\sim t_{n-1}$ (Опр. 15.1).
> **(b)** Если $X_i\sim N(\mu,\sigma^2)$ и $Y_j\sim N(\mu,\sigma^2)$, все независимы (дисперсии *равны*), то $T_p\sim t_{n_1+n_2-2}$.
> **(c)** Если разности $D_i$ н.о.р. $N(0,\sigma_D^2)$, то парная статистика имеет закон $t_{n-1}$; совместный закон $(X_i,Y_i)$ при этом не важен.

*Доказательство.* **(a)** По лемме Фишера (Лемма 13.2) $\bar X$ и $s^2$ независимы, $Z=\sqrt n(\bar X-\mu_0)/\sigma\sim N(0,1)$ и $V=(n-1)s^2/\sigma^2\sim\chi^2_{n-1}$. Значит, $T=Z/\sqrt{V/(n-1)}$ — отношение из Опр. 13.4, то есть $T\sim t_{n-1}$.
**(b)** $\bar X-\bar Y\sim N\bigl(0,\sigma^2(1/n_1+1/n_2)\bigr)$. По лемме Фишера $(n_1-1)s_1^2/\sigma^2\sim\chi^2_{n_1-1}$ и $(n_2-1)s_2^2/\sigma^2\sim\chi^2_{n_2-1}$; эти величины независимы между собой (разные выборки) и от средних. Сумма независимых $\chi^2$ — снова $\chi^2$ с суммой степеней свободы (по Опр. 13.4 это сумма квадратов $n_1+n_2-2$ независимых $N(0,1)$). Значит, $(n_1+n_2-2)s_p^2/\sigma^2\sim\chi^2_{n_1+n_2-2}$ независимо от $\bar X-\bar Y$, и $T_p$ — снова отношение из Опр. 13.4.
**(c)** Парная статистика — это $T$ из (a), построенная по $D_i$. ■

Ключевое в (b) — общая $\sigma^2$: только тогда числитель и знаменатель нормируются *одной и той же* неизвестной величиной. Совпадение собственных формул с `scipy.stats.ttest_1samp`, `ttest_ind` (оба варианта) и `ttest_rel` на 200 наборах данных: максимальное расхождение статистик и p-value {{theory:scipy_agree.max|sci}}. При $n=10$ и нормальных данных критерий Колмогорова–Смирнова не отличает закон $T$ от $t_9$ (p = {{theory:t_exact.ks_p|.2f}}, {{theory:M|grp}} выборок), а от $N(0,1)$ отличает (p = {{theory:t_exact.ks_vs_normal_p|sci}}).

## Что требуется от нормальности

> **Теорема 15.2 (асимптотическая корректность $t$-критериев).** **(a)** Пусть $X_i$ н.о.р., $\mathbb EX=\mu_0$, $0<\operatorname{Var}X=\sigma^2<\infty$. Тогда $T\xrightarrow{d}N(0,1)$ и $P(\lvert T\rvert>t_{n-1;1-\alpha/2})\to\alpha$.
> **(b)** Пусть выборки независимы, $\mathbb EX=\mathbb EY$, дисперсии $\sigma_1^2,\sigma_2^2$ конечны и положительны, причём $n_1,n_2\to\infty$ (как угодно). Тогда $T_W\xrightarrow{d}N(0,1)$, и размер критерия Уэлча стремится к $\alpha$.
> **(c)** *(Разложение Эджворта; без доказательства, Hall, 1992.)* Если, кроме того, $\mathbb EX^4<\infty$, закон $X$ не решётчатый и $\gamma_1$ — коэффициент асимметрии $X$, то равномерно по $x$
> $$P(T\le x)=\Phi(x)+\frac{\gamma_1(2x^2+1)\varphi(x)}{6\sqrt n}+O\Bigl(\frac1n\Bigr).$$
> Поправка — чётная функция $x$. Поэтому в каждом из двух хвостов ошибка имеет порядок $n^{-1/2}$, а в двустороннем критерии поправки хвостов взаимно уничтожаются, и ошибка имеет порядок $n^{-1}$.

*Доказательство.* **(a)** По ЦПТ (Th. 8.1) $\sqrt n(\bar X-\mu_0)/\sigma\xrightarrow{d}N(0,1)$. По ЗБЧ $s^2\to\sigma^2$ по вероятности, а значит (непрерывная функция) $\sigma/s\to1$. По лемме Слуцкого (Лемма 8.4) произведение $T=\bigl[\sqrt n(\bar X-\mu_0)/\sigma\bigr]\cdot(\sigma/s)\xrightarrow{d}N(0,1)$. Квантиль $t_{n-1;1-\alpha/2}\to z_{1-\alpha/2}$, а функция распределения $N(0,1)$ непрерывна, поэтому $P(\lvert T\rvert>t_{n-1;1-\alpha/2})\to2(1-\Phi(z_{1-\alpha/2}))=\alpha$.
**(b)** Обозначим $v=\sigma_1^2/n_1+\sigma_2^2/n_2$. Величины $(\bar X-\mathbb EX)/\sqrt v$ и $(\bar Y-\mathbb EY)/\sqrt v$ независимы. Их характеристические функции равны $\varphi_1(t\sqrt{w_1})\varphi_2(t\sqrt{w_2})$, где $w_1=\frac{\sigma_1^2/n_1}{v}$, $w_2=1-w_1$, а $\varphi_i$ — характеристические функции стандартизованных средних, сходящиеся к $e^{-t^2/2}$ равномерно на компактах (ЦПТ). Отсюда произведение $\to e^{-t^2w_1/2}e^{-t^2w_2/2}=e^{-t^2/2}$, то есть $(\bar X-\bar Y)/\sqrt v\xrightarrow{d}N(0,1)$. Далее
$$\frac{s_1^2/n_1+s_2^2/n_2}{v}=w_1\frac{s_1^2}{\sigma_1^2}+w_2\frac{s_2^2}{\sigma_2^2}\xrightarrow{P}w_1+w_2=1,$$
поскольку это выпуклая комбинация величин, сходящихся к 1. По лемме Слуцкого $T_W\xrightarrow{d}N(0,1)$. Наконец, $\hat\nu\ge\min(n_1,n_2)-1\to\infty$ (Утв. 15.4(b)), поэтому $t_{\hat\nu;1-\alpha/2}\to z_{1-\alpha/2}$. ■

Утверждение (b) ничего не требует от отношения объёмов и отношения дисперсий — в отличие от критерия с объединённой дисперсией (Утв. 15.3). Табл. 15.1 показывает, с какой скоростью работает (a).

**Табл. 15.1. Фактический размер двустороннего одновыборочного $t$-критерия уровня 0.05** (`check_15_theory.py`; Монте-Карло, {{theory:M|grp}} выборок на ячейку; в последних двух строках — отдельно левый и правый хвосты при номинале 0.025, в скобках — первый порядок Эджворта по Th. 15.2(c)).

| Закон | $n=5$ | $n=10$ | $n=20$ | $n=50$ | $n=100$ | $n=500$ |
|---|---|---|---|---|---|---|
| нормальный | {{theory:robust.by.normal_5.size|.4f}} | {{theory:robust.by.normal_10.size|.4f}} | {{theory:robust.by.normal_20.size|.4f}} | {{theory:robust.by.normal_50.size|.4f}} | {{theory:robust.by.normal_100.size|.4f}} | {{theory:robust.by.normal_500.size|.4f}} |
| равномерный | {{theory:robust.by.uniform_5.size|.4f}} | {{theory:robust.by.uniform_10.size|.4f}} | {{theory:robust.by.uniform_20.size|.4f}} | {{theory:robust.by.uniform_50.size|.4f}} | {{theory:robust.by.uniform_100.size|.4f}} | {{theory:robust.by.uniform_500.size|.4f}} |
| $t_5$ | {{theory:robust.by.t5_5.size|.4f}} | {{theory:robust.by.t5_10.size|.4f}} | {{theory:robust.by.t5_20.size|.4f}} | {{theory:robust.by.t5_50.size|.4f}} | {{theory:robust.by.t5_100.size|.4f}} | {{theory:robust.by.t5_500.size|.4f}} |
| экспоненциальный ($\gamma_1=2$) | {{theory:robust.by.exp_5.size|.4f}} | {{theory:robust.by.exp_10.size|.4f}} | {{theory:robust.by.exp_20.size|.4f}} | {{theory:robust.by.exp_50.size|.4f}} | {{theory:robust.by.exp_100.size|.4f}} | {{theory:robust.by.exp_500.size|.4f}} |
| логнормальный ($\gamma_1={{theory:robust.skew.lognormal|.2f}}$) | {{theory:robust.by.lognormal_5.size|.4f}} | {{theory:robust.by.lognormal_10.size|.4f}} | {{theory:robust.by.lognormal_20.size|.4f}} | {{theory:robust.by.lognormal_50.size|.4f}} | {{theory:robust.by.lognormal_100.size|.4f}} | {{theory:robust.by.lognormal_500.size|.4f}} |
| экспоненц., левый хвост | {{theory:robust.by.exp_5.left|.4f}} | {{theory:robust.by.exp_10.left|.4f}} | {{theory:robust.by.exp_20.left|.4f}} ({{theory:robust.by.exp_20.edge_left|.3f}}) | {{theory:robust.by.exp_50.left|.4f}} ({{theory:robust.by.exp_50.edge_left|.3f}}) | {{theory:robust.by.exp_100.left|.4f}} ({{theory:robust.by.exp_100.edge_left|.3f}}) | {{theory:robust.by.exp_500.left|.4f}} ({{theory:robust.by.exp_500.edge_left|.3f}}) |
| экспоненц., правый хвост | {{theory:robust.by.exp_5.right|.4f}} | {{theory:robust.by.exp_10.right|.4f}} | {{theory:robust.by.exp_20.right|.4f}} | {{theory:robust.by.exp_50.right|.4f}} ({{theory:robust.by.exp_50.edge_right|.3f}}) | {{theory:robust.by.exp_100.right|.4f}} ({{theory:robust.by.exp_100.edge_right|.3f}}) | {{theory:robust.by.exp_500.right|.4f}} ({{theory:robust.by.exp_500.edge_right|.3f}}) |

Для нормального закона частоты сверены с точными значениями 0.05 и 0.025: шесть сверок двустороннего размера и шесть — левого хвоста. Одна из двенадцати промахивается ($n=20$: {{theory:robust.by.normal_20.size|.4f}}, $z={{theory:robust.by.normal_20.mc.z|.2f}}$); сид мы не меняли. Выводы. (1) Симметричные законы (равномерный, $t_5$) почти не мешают: размер отклоняется не больше чем на {{theory:robust.by.uniform_5.size|.3f}}$-0.05$. (2) Асимметрия ломает критерий при малых $n$, причём *несимметрично*. При правосторонней асимметрии данных большие $\bar X$ сопровождаются большими $s$, поэтому $T$ скошена *влево*. Левый хвост тяжелеет ({{theory:robust.by.exp_20.left|.3f}} вместо 0.025 при $n=20$), правый пустеет ({{theory:robust.by.exp_20.right|.4f}}). (3) Двусторонний размер сходится к 0.05 быстрее, чем каждый хвост (Th. 15.2(c)), а поправка Эджворта при $n\ge50$ угадывает хвосты с точностью до третьего знака (рис. 15.1). Односторонний $t$-критерий на скошенных данных — самый ненадёжный вариант.

![](figures/fig01_t_robust.png)

*Рис. 15.1.* Слева — фактический размер двустороннего одновыборочного $t$-критерия уровня 0.05 для пяти законов (Монте-Карло, {{theory:M|grp}} выборок на точку; серая полоса — $\pm2$ SE вокруг 0.05). Справа — левый и правый хвосты по отдельности для экспоненциального и логнормального законов; пунктир — первый порядок разложения Эджворта (Th. 15.2(c)), прямая 0.025 — номинал хвоста (`check_15_theory.py`).

> **Утверждение 15.3 (проблема Беренса–Фишера).** Пусть $n_1/(n_1+n_2)\to\lambda_1\in(0,1)$, $\lambda_2=1-\lambda_1$, дисперсии конечны, $H_0$ верна. Тогда $T_p\xrightarrow{d}N(0,\tau^2)$, где
> $$\tau^2=\frac{\lambda_2\sigma_1^2+\lambda_1\sigma_2^2}{\lambda_1\sigma_1^2+\lambda_2\sigma_2^2},$$
> и размер критерия с объединённой дисперсией стремится к $2\bigl(1-\Phi(z_{1-\alpha/2}/\tau)\bigr)$. Значение $\tau=1$ получается тогда и только тогда, когда $\lambda_1=\lambda_2$ или $\sigma_1=\sigma_2$. Если же *меньшая выборка имеет большую дисперсию*, то $\tau>1$ и критерий отвергает верную $H_0$ слишком часто.

*Доказательство.* Запишем $T_p=\dfrac{\bar X-\bar Y}{\sqrt v}\cdot\sqrt{\dfrac{v}{s_p^2(1/n_1+1/n_2)}}$. Первый множитель $\xrightarrow{d}N(0,1)$ (доказательство Th. 15.2(b)). По ЗБЧ $s_p^2\xrightarrow{P}\lambda_1\sigma_1^2+\lambda_2\sigma_2^2$, а
$$\frac{v}{1/n_1+1/n_2}=\frac{\sigma_1^2/n_1+\sigma_2^2/n_2}{(n_1+n_2)/(n_1n_2)}=\frac{n_2\sigma_1^2+n_1\sigma_2^2}{n_1+n_2}\to\lambda_2\sigma_1^2+\lambda_1\sigma_2^2.$$
Значит, второй множитель сходится по вероятности к $\tau$, и по лемме Слуцкого $T_p\xrightarrow{d}N(0,\tau^2)$. Размер стремится к $P(\lvert\tau Z\rvert>z_{1-\alpha/2})$. Наконец, $\tau^2-1$ имеет знак числителя $(\lambda_2-\lambda_1)(\sigma_1^2-\sigma_2^2)$. ■

Асимптотика не отвечает на вопрос, каков размер при $n_1=10$. Но при нормальных данных его можно вычислить *точно*. Условно на $(s_1^2,s_2^2)$ числитель нормален, поэтому
$$P(\text{отвергнуть})=\mathbb E\Bigl[2\Bigl(1-\Phi\bigl(c(s_1,s_2)\cdot\sqrt{D(s_1,s_2)/v}\bigr)\Bigr)\Bigr],$$
где $D$ — квадрат знаменателя, а $c$ — критическое значение (для Уэлча оно зависит от $\hat\nu$). Математическое ожидание — двумерный интеграл по независимым $U_i=(n_i-1)s_i^2/\sigma_i^2\sim\chi^2_{n_i-1}$. Мы считаем его квадратурой Гаусса–Лагерра на сетке $96\times96$. При равных дисперсиях квадратура воспроизводит 0.05 для критерия Стьюдента с точностью {{theory:behrens_fisher.pooled_eqvar_maxdev|sci}}, а с `scipy.integrate.dblquad` совпадает до {{theory:behrens_fisher.dblquad_check.diff|sci}}.

**Табл. 15.2. Точный размер (номинал 0.05) критерия с объединённой дисперсией и критерия Уэлча при нормальных данных** (`check_15_theory.py`; двумерная квадратура; «предел» — по Утв. 15.3).

| $n_1$, $n_2$ | $\sigma_1/\sigma_2$ | объединённая | предел | Уэлч |
|---|---|---|---|---|
| 10, 10 | 2 | {{theory:behrens_fisher.by.n10_10_r2.pooled|.4f}} | {{theory:behrens_fisher.by.n10_10_r2.pooled_limit|.4f}} | {{theory:behrens_fisher.by.n10_10_r2.welch|.4f}} |
| 10, 10 | 4 | {{theory:behrens_fisher.by.n10_10_r4.pooled|.4f}} | {{theory:behrens_fisher.by.n10_10_r4.pooled_limit|.4f}} | {{theory:behrens_fisher.by.n10_10_r4.welch|.4f}} |
| 10, 40 | 2 | {{theory:behrens_fisher.by.n10_40_r2.pooled|.4f}} | {{theory:behrens_fisher.by.n10_40_r2.pooled_limit|.4f}} | {{theory:behrens_fisher.by.n10_40_r2.welch|.4f}} |
| 10, 40 | 4 | {{theory:behrens_fisher.by.n10_40_r4.pooled|.4f}} | {{theory:behrens_fisher.by.n10_40_r4.pooled_limit|.4f}} | {{theory:behrens_fisher.by.n10_40_r4.welch|.4f}} |
| 40, 10 | 4 | {{theory:behrens_fisher.by.n40_10_r4.pooled|.5f}} | {{theory:behrens_fisher.by.n40_10_r4.pooled_limit|.5f}} | {{theory:behrens_fisher.by.n40_10_r4.welch|.4f}} |
| 5, 20 | 1 | {{theory:behrens_fisher.by.n5_20_r1.pooled|.4f}} | {{theory:behrens_fisher.by.n5_20_r1.pooled_limit|.4f}} | {{theory:behrens_fisher.by.n5_20_r1.welch|.4f}} |
| 5, 20 | 4 | {{theory:behrens_fisher.by.n5_20_r4.pooled|.4f}} | {{theory:behrens_fisher.by.n5_20_r4.pooled_limit|.4f}} | {{theory:behrens_fisher.by.n5_20_r4.welch|.4f}} |
| 20, 5 | 4 | {{theory:behrens_fisher.by.n20_5_r4.pooled|.4f}} | {{theory:behrens_fisher.by.n20_5_r4.pooled_limit|.5f}} | {{theory:behrens_fisher.by.n20_5_r4.welch|.4f}} |

Четыре строки проверены Монте-Карло ({{theory:M|grp}} выборок, восемь сверок с точными значениями; например, $n_1=10$, $n_2=40$, $\sigma_1/\sigma_2=4$: {{theory:behrens_fisher.mc_by.n10_40_r4.pooled_mc.p_hat|.4f}} против точных {{theory:behrens_fisher.by.n10_40_r4.pooled|.4f}}). Критерий с объединённой дисперсией при неравных объёмах ошибается в обе стороны: в шесть раз чаще номинала или в десятки раз реже (тогда он почти не обнаруживает реальных различий). Критерий Уэлча на кривых рис. 15.2 держится в диапазоне [{{theory:behrens_fisher.welch_min|.4f}}, {{theory:behrens_fisher.welch_max|.4f}}]; при $n_1=5$ его размер доходит до {{theory:behrens_fisher.by.n5_20_r1.welch|.4f}}. Его цена — потеря мощности при действительно равных дисперсиях, но она мала. Поэтому **Уэлч — разумный выбор по умолчанию**; в `scipy` его включает `equal_var=False`.

![](figures/fig02_behrens_fisher.png)

*Рис. 15.2.* Точный размер критерия с объединённой дисперсией (красный) и критерия Уэлча (синий) как функция $\sigma_1/\sigma_2$ при нормальных данных; пунктир — асимптотический предел Утв. 15.3, крестики — Монте-Карло ({{theory:M|grp}} выборок). Обе оси логарифмические. При $n_1=n_2$ объединённый критерий почти не страдает, при $n_1\ne n_2$ ошибается в обе стороны (`check_15_theory.py`).

> **Утверждение 15.4 (формула Уэлча–Саттертуэйта).** Пусть выборки нормальны, $a_i=\sigma_i^2/n_i$, $f_i=n_i-1$, $W=s_1^2/n_1+s_2^2/n_2$.
> **(a)** $\mathbb EW=a_1+a_2$, $\operatorname{Var}W=2a_1^2/f_1+2a_2^2/f_2$. Величина $(\mathbb EW)\chi^2_\nu/\nu$ имеет те же два момента тогда и только тогда, когда $\nu=\dfrac{(a_1+a_2)^2}{a_1^2/f_1+a_2^2/f_2}$; подстановка оценок $s_i^2$ даёт $\hat\nu$ из Опр. 15.2.
> **(b)** $\min(f_1,f_2)\le\nu\le f_1+f_2$.

*Доказательство.* **(a)** $W=a_1U_1/f_1+a_2U_2/f_2$ с независимыми $U_i\sim\chi^2_{f_i}$; $\mathbb EU_i=f_i$, $\operatorname{Var}U_i=2f_i$. Отсюда $\mathbb EW=a_1+a_2$ и $\operatorname{Var}W=2a_1^2/f_1+2a_2^2/f_2$. У $c\chi^2_\nu/\nu$ среднее $c$ и дисперсия $2c^2/\nu$. Приравниваем: $c=a_1+a_2$ и $2(a_1+a_2)^2/\nu=\operatorname{Var}W$.
**(b)** По неравенству Коши–Буняковского $(a_1+a_2)^2=\bigl(\frac{a_1}{\sqrt{f_1}}\sqrt{f_1}+\frac{a_2}{\sqrt{f_2}}\sqrt{f_2}\bigr)^2\le\bigl(\frac{a_1^2}{f_1}+\frac{a_2^2}{f_2}\bigr)(f_1+f_2)$, откуда $\nu\le f_1+f_2$. С другой стороны, $\frac{a_1^2}{f_1}+\frac{a_2^2}{f_2}\le\frac{a_1^2+a_2^2}{\min f_i}\le\frac{(a_1+a_2)^2}{\min f_i}$, откуда $\nu\ge\min f_i$. ■

$W$ — *не* $\chi^2$ с точностью до множителя, поэтому критерий Уэлча при нормальности приближённый. Его точный размер дан в табл. 15.2. Пример: $a_1=0.7$, $a_2=0.2$, $f_1=9$, $f_2=14$ дают $\nu={{theory:satterthwaite.nu|.3f}}\in[{{theory:satterthwaite.nu_bounds.0}},{{theory:satterthwaite.nu_bounds.1}}]$. Формула для $\hat\nu$ совпала с `ttest_ind(..., equal_var=False).df` с расхождением {{theory:scipy_agree.welch_df|sci}}.

> **Утверждение 15.5 (симметрия при равных объёмах).** Если все $n_1+n_2$ наблюдений н.о.р. (закон любой) и $n_1=n_2$, то законы $T_p$ и $T_W$ симметричны относительно нуля.

*Доказательство.* Перестановка выборок местами не меняет совместного закона наблюдений (они н.о.р.) и меняет знак обеих статистик. Значит, $T\overset d=-T$. ■

Утверждение не говорит, что размер равен $\alpha$. Оно говорит, что ошибки в хвостах одинаковы. При экспоненциальных данных и $n_1=n_2=10$ левый и правый хвосты критерия Стьюдента равны {{theory:two_sample_exp.n10_10.pooled_left|.4f}} и {{theory:two_sample_exp.n10_10.pooled_right|.4f}}. При $n_1=10$, $n_2=40$ симметрия исчезает: у Уэлча хвосты {{theory:two_sample_exp.n10_40.welch_left|.4f}} и {{theory:two_sample_exp.n10_40.welch_right|.4f}}, размер {{theory:two_sample_exp.n10_40.welch|.4f}} ({{theory:two_sample_exp.n10_40.n1}}+{{theory:two_sample_exp.n10_40.n2}} наблюдений, 40 000 повторов). Это объясняет, почему A/B-тесты с неравным разбиением трафика уязвимы к асимметрии метрики (пример 15.2).

## Парные данные

> **Утверждение 15.6 (непарный критерий на парных данных).** Пусть пары $(X_i,Y_i)$ н.о.р., $\operatorname{Var}X=\operatorname{Var}Y=\sigma^2$, $\operatorname{corr}(X,Y)=\rho\in(-1,1)$, и $\mathbb EX=\mathbb EY$. Если применить к ним критерий Уэлча так, будто выборки независимы, то $T_W\xrightarrow{d}N(0,1-\rho)$, и размер стремится к $2\bigl(1-\Phi(z_{1-\alpha/2}/\sqrt{1-\rho})\bigr)$.

*Доказательство.* $\bar X-\bar Y=\overline{D}$, и по ЦПТ $\sqrt n\,\overline D\xrightarrow{d}N(0,\operatorname{Var}D)$, где $\operatorname{Var}D=2\sigma^2-2\rho\sigma^2$. Знаменатель: $n(s_X^2/n+s_Y^2/n)=s_X^2+s_Y^2\xrightarrow{P}2\sigma^2$. По лемме Слуцкого $T_W\xrightarrow{d}N\bigl(0,2\sigma^2(1-\rho)/(2\sigma^2)\bigr)$. ■

При $\rho>0$ (типичный случай: «до» и «после» у одного человека) непарный критерий консервативен и теряет мощность. Он оценивает разброс *между людьми*, а парный — разброс *изменений*.

**Табл. 15.3. Парный критерий против Уэлча на одних и тех же парных данных** (`check_15_theory.py`; $n={{theory:paired.n}}$ пар, нормальные данные; мощность — при сдвиге $0.5\sigma$; «точно» — нецентральное $t$, остальное — Монте-Карло, {{theory:M|grp}} повторов).

| $\rho$ | размер Уэлча | предел Утв. 15.6 | размер парного (MC) | мощность парного: точно / MC | мощность Уэлча (MC) |
|---|---|---|---|---|---|
| −0.5 | {{theory:paired.by.r0.unpaired_size|.4f}} | {{theory:paired.by.r0.unpaired_limit|.4f}} | {{theory:paired.by.r0.paired_size_mc.p_hat|.4f}} | {{theory:paired.by.r0.paired_power_exact|.4f}} / {{theory:paired.by.r0.paired_power_mc|.4f}} | {{theory:paired.by.r0.unpaired_power_mc|.4f}} |
| 0 | {{theory:paired.by.r1.unpaired_size|.4f}} | {{theory:paired.by.r1.unpaired_limit|.4f}} | {{theory:paired.by.r1.paired_size_mc.p_hat|.4f}} | {{theory:paired.by.r1.paired_power_exact|.4f}} / {{theory:paired.by.r1.paired_power_mc|.4f}} | {{theory:paired.by.r1.unpaired_power_mc|.4f}} |
| 0.3 | {{theory:paired.by.r2.unpaired_size|.4f}} | {{theory:paired.by.r2.unpaired_limit|.4f}} | {{theory:paired.by.r2.paired_size_mc.p_hat|.4f}} | {{theory:paired.by.r2.paired_power_exact|.4f}} / {{theory:paired.by.r2.paired_power_mc|.4f}} | {{theory:paired.by.r2.unpaired_power_mc|.4f}} |
| 0.6 | {{theory:paired.by.r3.unpaired_size|.4f}} | {{theory:paired.by.r3.unpaired_limit|.4f}} | {{theory:paired.by.r3.paired_size_mc.p_hat|.4f}} | {{theory:paired.by.r3.paired_power_exact|.4f}} / {{theory:paired.by.r3.paired_power_mc|.4f}} | {{theory:paired.by.r3.unpaired_power_mc|.4f}} |
| 0.9 | {{theory:paired.by.r4.unpaired_size|.4f}} | {{theory:paired.by.r4.unpaired_limit|.4f}} | {{theory:paired.by.r4.paired_size_mc.p_hat|.4f}} | {{theory:paired.by.r4.paired_power_exact|.4f}} / {{theory:paired.by.r4.paired_power_mc|.4f}} | {{theory:paired.by.r4.unpaired_power_mc|.4f}} |

При $\rho={{theory:paired.by.r4.rho}}$ парный критерий находит эффект с вероятностью {{theory:paired.by.r4.paired_power_exact|.3f}}, а Уэлч на тех же данных — {{theory:paired.by.r4.unpaired_power_mc|.3f}}. При $\rho<0$ всё наоборот: непарный критерий превышает уровень ({{theory:paired.by.r0.unpaired_size|.3f}}), то есть уже не является критерием уровня 0.05. Одна из пяти сверок размера парного критерия с точным 0.05 промахивается ($\rho=0.3$: {{theory:paired.by.r2.paired_size_mc.p_hat|.4f}}, $z={{theory:paired.by.r2.paired_size_mc.z|.2f}}$). При 5 сверках это ожидаемая случайность; сид мы не меняли.

![](figures/fig03_paired.png)

*Рис. 15.3.* Слева — данные Стьюдента (1908): прибавка сна у 10 пациентов при двух препаратах; линия соединяет одного пациента. У 9 из 10 пациентов прибавка при втором препарате больше, у одного равна. Разброс *между* пациентами велик, разброс *разностей* мал. Справа — мощность парного $t$-критерия (точно и Монте-Карло) и критерия Уэлча на тех же данных как функция корреляции пар $\rho$, а также размер Уэлча при верной $H_0$ ($n=20$, сдвиг $0.5\sigma$; `check_15_theory.py`, `check_15_examples.py`).

## Теорема Пирсона

> **Лемма 15.7 (квадратичные формы гауссовского вектора).** Пусть $Y\sim N_k(0,\Sigma)$ и $\lambda_1,\dots,\lambda_k\ge0$ — собственные числа $\Sigma$. Тогда $\lVert Y\rVert^2\overset d=\sum_i\lambda_iZ_i^2$ с н.о.р. $Z_i\sim N(0,1)$. В частности, если $\Sigma$ — ортогональный проектор ранга $r$, то $\lVert Y\rVert^2\sim\chi^2_r$.

*Доказательство.* $\Sigma=Q\Lambda Q^\top$ с ортогональной $Q$. По Th. 10.8(a) $Q^\top Y\sim N(0,\Lambda)$. Компоненты $Q^\top Y$ некоррелированы и совместно нормальны, значит, независимы (Th. 10.8(c)), причём $i$-я имеет закон $N(0,\lambda_i)$ и равна $\sqrt{\lambda_i}Z_i$. Поскольку $Q$ сохраняет длину, $\lVert Y\rVert^2=\lVert Q^\top Y\rVert^2=\sum\lambda_iZ_i^2$. У проектора собственные числа равны 0 или 1, причём единиц ровно $r$. ■

> **Теорема 15.8 (Пирсон, 1900).** Пусть $N\sim\mathrm{Mult}(n,p)$, $p_j>0$. Тогда **(a)** $\mathbb EX^2=k-1$ при любом $n$; **(b)** $X^2\xrightarrow{d}\chi^2_{k-1}$ при $n\to\infty$.

*Доказательство.* **(a)** $N_j\sim\mathrm{Bin}(n,p_j)$, поэтому $\mathbb E(N_j-np_j)^2=np_j(1-p_j)$ и $\mathbb EX^2=\sum_j(1-p_j)=k-1$.
**(b)** $N=\sum_{i=1}^n\xi_i$, где $\xi_i$ — н.о.р. векторы-индикаторы ячейки $i$-го наблюдения: $\mathbb E\xi=p$, $\operatorname{Cov}\xi=D-pp^\top$, $D=\operatorname{diag}(p)$ (так как $\xi_j\xi_l=0$ при $j\ne l$ и $\xi_j^2=\xi_j$). По многомерной ЦПТ (гл. 10, доказательство Утв. 10.13; сводится к одномерной приёмом Крамера–Уолда) $\sqrt n(N/n-p)\xrightarrow{d}N(0,D-pp^\top)$. Положим $W=D^{-1/2}\sqrt n(N/n-p)$. Тогда $W\xrightarrow{d}N(0,I-qq^\top)$, где $q=(\sqrt{p_1},\dots,\sqrt{p_k})$, причём $\lVert q\rVert^2=\sum p_j=1$. Значит, $I-qq^\top$ — проектор на ортогональное дополнение к $q$, ранга $k-1$. Далее, $\lVert W\rVert^2=\sum_jn(N_j/n-p_j)^2/p_j=X^2$. Функция $w\mapsto\lVert w\rVert^2$ непрерывна, поэтому $X^2\xrightarrow{d}\lVert Y\rVert^2$, $Y\sim N(0,I-qq^\top)$, а по Лемме 15.7 это $\chi^2_{k-1}$. ■

Геометрия доказательства: $k$ частот связаны одним условием $\sum N_j=n$, поэтому вектор отклонений живёт в $(k-1)$-мерном подпространстве. Отсюда и $k-1$ степень свободы. Проверка: $k=5$, $p=(0.1,0.15,0.2,0.25,0.3)$, $n=100$, {{theory:M|grp}} выборок. Среднее $X^2$ равно {{theory:gof.mc.mean|.3f}} при точном {{theory:gof.mc.mean_exact}}. Дисперсия {{theory:gof.mc.var|.3f}}; точное значение $2(k-1)+(\sum1/p_j-k^2-2k+2)/n={{theory:gof.mc.var_exact|.3f}}$ (формулу приводим без вывода). Колмогоров–Смирнов против $\chi^2_4$: p = {{theory:gof.mc.ks_p|.2f}}. Частота отвержения {{theory:gof.mc.reject.p_hat|.4f}}. Расхождение с `scipy.stats.chisquare` — {{theory:gof.scipy_diff|sci}}.

**Малые ожидаемые частоты.** Теорема асимптотическая, но при малых $n$ размер можно посчитать точно: перебрать все $\binom{n+k-1}{k-1}$ исходов и сложить мультиномиальные вероятности тех, где $X^2>\chi^2_{k-1;0.95}$. Заодно получим точный размер $G$-критерия и *точного мультиномиального критерия*. Его p-value — вероятность при $H_0$ всех исходов не более вероятных, чем наблюдённый; уровень $\le\alpha$ выполняется по построению (Лемма 13.4).

**Табл. 15.4. Точный размер критериев согласия уровня 0.05 при малых $n$** (`check_15_theory.py`; полный перебор мультиномиальных исходов; $E_{\min}=n\min_jp_j$).

| Случай | $n$ | $E_{\min}$ | Пирсон $X^2$ | $G$ | точный мультиномиальный |
|---|---|---|---|---|---|
| $k=3$, равные $p$ | 10 | {{theory:gof.exact.by.k3_unif_10.min_expected|.2f}} | {{theory:gof.exact.by.k3_unif_10.x2|.4f}} | {{theory:gof.exact.by.k3_unif_10.g|.4f}} | {{theory:gof.exact.by.k3_unif_10.exact|.4f}} |
| $k=3$, равные $p$ | 20 | {{theory:gof.exact.by.k3_unif_20.min_expected|.2f}} | {{theory:gof.exact.by.k3_unif_20.x2|.4f}} | {{theory:gof.exact.by.k3_unif_20.g|.4f}} | {{theory:gof.exact.by.k3_unif_20.exact|.4f}} |
| $k=3$, $p=(0.8,0.1,0.1)$ | 10 | {{theory:gof.exact.by.k3_skew_10.min_expected|.1f}} | {{theory:gof.exact.by.k3_skew_10.x2|.4f}} | {{theory:gof.exact.by.k3_skew_10.g|.4f}} | {{theory:gof.exact.by.k3_skew_10.exact|.4f}} |
| $k=3$, $p=(0.8,0.1,0.1)$ | 30 | {{theory:gof.exact.by.k3_skew_30.min_expected|.1f}} | {{theory:gof.exact.by.k3_skew_30.x2|.4f}} | {{theory:gof.exact.by.k3_skew_30.g|.4f}} | {{theory:gof.exact.by.k3_skew_30.exact|.4f}} |
| $k=3$, $p=(0.8,0.1,0.1)$ | 50 | {{theory:gof.exact.by.k3_skew_50.min_expected|.1f}} | {{theory:gof.exact.by.k3_skew_50.x2|.4f}} | {{theory:gof.exact.by.k3_skew_50.g|.4f}} | {{theory:gof.exact.by.k3_skew_50.exact|.4f}} |
| $k=5$, равные $p$ | 10 | {{theory:gof.exact.by.k5_unif_10.min_expected|.1f}} | {{theory:gof.exact.by.k5_unif_10.x2|.4f}} | {{theory:gof.exact.by.k5_unif_10.g|.4f}} | {{theory:gof.exact.by.k5_unif_10.exact|.4f}} |
| $k=5$, равные $p$ | 20 | {{theory:gof.exact.by.k5_unif_20.min_expected|.1f}} | {{theory:gof.exact.by.k5_unif_20.x2|.4f}} | {{theory:gof.exact.by.k5_unif_20.g|.4f}} | {{theory:gof.exact.by.k5_unif_20.exact|.4f}} |
| $k=5$, равные $p$ | 50 | {{theory:gof.exact.by.k5_unif_50.min_expected|.1f}} | {{theory:gof.exact.by.k5_unif_50.x2|.4f}} | {{theory:gof.exact.by.k5_unif_50.g|.4f}} | {{theory:gof.exact.by.k5_unif_50.exact|.4f}} |

Выводы. (1) Пирсоновский $X^2$ держит уровень удивительно хорошо даже при $E_{\min}$ порядка 1–2: размер колеблется вокруг 0.05 из-за дискретности, но не уходит далеко. Правило «$E_j\ge5$» осторожнее, чем нужно для $X^2$. (2) $G$-критерий при малых частотах заметно хуже: {{theory:gof.exact.by.k3_skew_30.g|.3f}} при $n=30$ и неравных $p$. (3) Точный мультиномиальный критерий уровень гарантирует; при больших $k$ и $n$ его p-value считают Монте-Карло. Зависимость размера от $n$ показана на рис. 15.4.

![](figures/fig04_gof_exact.png)

*Рис. 15.4.* Точный размер $\chi^2$-критерия Пирсона и $G$-критерия уровня 0.05 как функция объёма выборки $n=3,\dots,80$ для $k=3$ ячеек (полный перебор мультиномиальных исходов). Слева — равные вероятности, справа — $p=(0.8,0.1,0.1)$. Зелёная линия — $n$, при котором минимальная ожидаемая частота равна 5. Зубцы — следствие дискретности (`check_15_theory.py`).

## Оценённые параметры

Обычно $p^0$ не задано полностью: проверяется, что данные пуассоновские *с каким-то* $\lambda$ или нормальные *с какими-то* $(\mu,\sigma)$. Тогда $E_j=np_j(\hat\theta)$ с оценкой $\hat\theta\in\mathbb R^d$. Ответ зависит от того, *какой* оценкой.

> **Теорема 15.9 (степени свободы при оценённых параметрах).** Пусть $p(\theta)$ — гладкая параметризация ячеек, $\theta\in\mathbb R^d$, $k-1>d$, $D=\operatorname{diag}(p(\theta))$, $q=\sqrt{p(\theta)}$. Обозначим $B=D^{-1/2}\,\partial p/\partial\theta$ — матрицу $k\times d$ ранга $d$, а $W=D^{-1/2}\sqrt n(N/n-p(\theta))$.
> **(a)** Пусть $\tilde\theta$ — ОМП по *сгруппированным* данным (по частотам $N_j$) или оценка минимума $\chi^2$, и выполнено разложение $\sqrt n(\tilde\theta-\theta)=(B^\top B)^{-1}B^\top W+o_P(1)$. Тогда $X^2\xrightarrow{d}\chi^2_{k-1-d}$.
> **(b) (Чернов–Леман, 1954.)** Пусть $\hat\theta$ — ОМП по *исходным* наблюдениям, $\sqrt n(\hat\theta-\theta)=I^{-1}S_n+o_P(1)$, где $S_n=n^{-1/2}\sum_is(X_i)$ — нормированный вклад, $I$ — информация Фишера одного наблюдения. Тогда
> $$X^2\xrightarrow{d}\chi^2_{k-1-d}+\sum_{i=1}^d(1-\mu_i)Z_i^2,$$
> где слагаемые независимы, а $\mu_i\in(0,1]$ — собственные числа $I^{-1/2}B^\top BI^{-1/2}$ («доля информации, сохранённая группировкой»). Предел лежит между $\chi^2_{k-1-d}$ и $\chi^2_{k-1}$.

*Доказательство.* Начнём с разложения, общего для обоих случаев. По дельта-методу (Th. 8.9, многомерный вариант гл. 10) $\sqrt n\bigl(p(\theta^*)-p(\theta)\bigr)=\frac{\partial p}{\partial\theta}\sqrt n(\theta^*-\theta)+o_P(1)$ для любой $\sqrt n$-состоятельной оценки $\theta^*$. Поскольку $p_j(\theta^*)\to p_j(\theta)$, замена $D(\theta^*)$ на $D(\theta)$ в знаменателях не меняет предела (лемма Слуцкого). Значит, $X^2=\lVert V\rVert^2+o_P(1)$, где
$$V=W-B\sqrt n(\theta^*-\theta).$$
Заметим, что $q^\top B=\sum_j\partial p_j/\partial\theta=\partial(\sum_jp_j)/\partial\theta=0$.

**(a)** Подставляя разложение, получаем $V=(I-P_B)W+o_P(1)$, где $P_B=B(B^\top B)^{-1}B^\top$ — проектор на столбцы $B$. По доказательству Th. 15.8 $W\xrightarrow{d}N(0,I-qq^\top)$, поэтому ковариация предела $V$ равна $(I-P_B)(I-qq^\top)(I-P_B)$. Так как $q\perp\operatorname{col}B$, имеем $P_Bq=0$, и это выражение равно $I-P_B-qq^\top$ — проектору на ортогональное дополнение к $\operatorname{span}(q,\operatorname{col}B)$, ранга $k-1-d$. По Лемме 15.7 $X^2\xrightarrow{d}\chi^2_{k-1-d}$. Разложение для сгруппированной ОМП следует из схемы Th. 12.1. Логарифм правдоподобия равен $\sum_jN_j\ln p_j(\theta)$. Его вклад, делённый на $\sqrt n$, равен $\sum_j\sqrt n(N_j/n-p_j)\frac{\partial p_j/\partial\theta}{p_j}=B^\top W$ (использовано $\sum_j\partial p_j=0$), а информация одного наблюдения равна $\sum_j\frac{\partial p_j\,\partial p_j^\top}{p_j}=B^\top B$.

**(b)** Теперь $V=W-BI^{-1}S_n+o_P(1)$. Пара $(W,S_n)$ — нормированная сумма н.о.р. векторов $(D^{-1/2}(\xi_i-p),\,s(X_i))$. По многомерной ЦПТ она асимптотически нормальна с $\operatorname{Cov}W=I-qq^\top$, $\operatorname{Cov}S=I$ (информация) и взаимной ковариацией
$$\operatorname{Cov}\Bigl(\frac{\mathbf 1\{X\in A_j\}}{\sqrt{p_j}},s(X)\Bigr)=\frac1{\sqrt{p_j}}\int_{A_j}\frac{\partial f}{\partial\theta}\,dx=\frac{\partial p_j/\partial\theta}{\sqrt{p_j}},$$
то есть $\operatorname{Cov}(W,S)=B$ (дифференцирование под интегралом — условие регулярности гл. 11). Отсюда ковариация предела $V$:
$$\Gamma=(I-qq^\top)-BI^{-1}B^\top-BI^{-1}B^\top+BI^{-1}\,I\,I^{-1}B^\top=I-qq^\top-BI^{-1}B^\top.$$
Найдём спектр $\Gamma$. На векторе $q$: $\Gamma q=0$. На ортогональном дополнении к $\operatorname{span}(q,\operatorname{col}B)$ (размерность $k-1-d$) $\Gamma$ действует как единица. Подпространство $\operatorname{col}B$ инвариантно: $\Gamma B=B(I-I^{-1}B^\top B)$. Его собственные числа там равны $1-\mu_i$, где $\mu_i$ — собственные числа $I^{-1}B^\top B$, совпадающие со спектром $I^{-1/2}B^\top BI^{-1/2}$. Остаётся показать $0<\mu_i\le1$, то есть $B^\top B\le I$. Для любого $c$ по формуле полной дисперсии (Th. 10.4)
$$c^\top Ic=\operatorname{Var}(c^\top s)\ge\operatorname{Var}\bigl(\mathbb E[c^\top s\mid\text{ячейка}]\bigr)=\sum_jp_j\Bigl(\frac{c^\top\partial p_j}{p_j}\Bigr)^2=c^\top B^\top Bc,$$
поскольку $\mathbb E[s\mid X\in A_j]=\partial p_j/p_j$. Положительность $\mu_i$ следует из ранга $B$. По Лемме 15.7 получаем заявленный предел. ■

Смысл (b): ОМП по сырым данным использует *больше* информации, чем есть в частотах. Поэтому она подгоняет ожидаемые частоты к наблюдённым *хуже*, чем сгруппированная ОМП. $X^2$ получается больше, чем «положено» по правилу $k-1-d$.

**Табл. 15.5. Размер $\chi^2$-критерия согласия при оценённых параметрах** (`check_15_theory.py`; Монте-Карло, {{theory:M|grp}} выборок; «предел» — Th. 15.9, распределение взвешенной суммы $\chi^2$ — по формуле Имхофа, 1961).

| Модель, оценка | $k$ | $d$ | степени свободы | MC | предел |
|---|---|---|---|---|---|
| нормальная, ОМП по сырым данным ($n={{theory:estimated.normal.n}}$) | {{theory:estimated.normal.k}} | 2 | $k-3$ | {{theory:estimated.normal.size_km3|.4f}} | {{theory:estimated.normal.lim_size_km3|.4f}} |
| то же | {{theory:estimated.normal.k}} | 2 | $k-1$ | {{theory:estimated.normal.size_km1|.4f}} | {{theory:estimated.normal.lim_size_km1|.4f}} |
| Пуассон, сгруппир. ОМП ($n={{theory:estimated.poisson.n}}$) | {{theory:estimated.poisson.k}} | 1 | $k-2$ | {{theory:estimated.poisson.grouped_km2|.4f}} | {{theory:alpha|.4f}} |
| Пуассон, $\hat\lambda=\bar X$ | {{theory:estimated.poisson.k}} | 1 | $k-2$ | {{theory:estimated.poisson.raw_km2|.4f}} | {{theory:estimated.poisson.raw_limit_km2|.4f}} |
| Пуассон, $\hat\lambda=\bar X$ | {{theory:estimated.poisson.k}} | 1 | $k-1$ | {{theory:estimated.poisson.raw_km1|.4f}} | — |

Пуассоновская модель — $\lambda={{theory:estimated.poisson.lam|.0f}}$, ячейки $\{0,\dots,5,\ge6\}$. Для нормальной модели с ячейками $(-\infty,-1.5,-1,\dots,1.5,\infty)$ собственные числа предельной ковариации: пять единиц и $1-\mu_i=$ {{theory:estimated.normal.eig.5|.4f}}, {{theory:estimated.normal.eig.6|.4f}}. Группировка сохраняет {{theory:estimated.normal.info_ratio.0|pct}} и {{theory:estimated.normal.info_ratio.1|pct}} информации о двух параметрах. Предельное среднее $X^2$ — {{theory:estimated.normal.mean|.3f}} вместо 5 (MC: {{theory:estimated.normal.mean_mc|.3f}}). Формула Имхофа проверена на чистом $\chi^2_7$: {{theory:estimated.normal.imhof_check|.6f}} при точных 0.05. Пуассоновская группировка теряет всего {{theory:estimated.poisson.eig_last|pct}} информации, поэтому разница между двумя ОМП невидима. Для нормальной модели она заметна: $\chi^2_{k-3}$ даёт размер выше номинала, $\chi^2_{k-1}$ — втрое ниже (рис. 15.5). Колмогоров–Смирнов не отличает $X^2$ сгруппированной ОМП от $\chi^2_5$ (p = {{theory:estimated.poisson.ks_grouped_km2|.2f}}). Ньютоновская итерация для сгруппированной ОМП сошлась: вклад на последнем шаге {{theory:estimated.poisson.score_end|sci}}.

![](figures/fig05_estimated.png)

*Рис. 15.5.* Слева — функция распределения $X^2$ для нормальной модели ($k=8$ ячеек, $(\mu,\sigma)$ по ОМП из сырых данных, $n={{theory:estimated.normal.n}}$, {{theory:M|grp}} выборок) против $\chi^2_5$, $\chi^2_7$ и предела Чернова–Лемана, посчитанного по формуле Имхофа. Справа — фактический размер пяти вариантов критерия (столбцы — Монте-Карло, черта — асимптотический предел Th. 15.9; `check_15_theory.py`).

## Таблицы сопряжённости

> **Следствие 15.10 (независимость и таблицы $2\times2$).** **(a)** При гипотезе независимости в таблице $r\times c$ имеем $X^2\xrightarrow{d}\chi^2_{(r-1)(c-1)}$; то же для $G$.
> **(b)** В таблице $2\times2$
> $$X^2=\frac{n(ad-bc)^2}{R_1R_2C_1C_2}=n\varphi^2=z^2,$$
> где $z$ — статистика сравнения двух долей с объединённой оценкой: $z=(\hat p_1-\hat p_2)/\sqrt{\hat p(1-\hat p)(1/R_1+1/R_2)}$, $\hat p_1=a/R_1$, $\hat p_2=c/R_2$, $\hat p=C_1/n$.

*Доказательство.* **(a)** Модель $p_{ij}=a_ib_j$ имеет $d=(r-1)+(c-1)$ свободных параметров. Данные — это сами частоты ячеек, поэтому ОМП $\hat a_i=R_i/n$, $\hat b_j=C_j/n$ — сгруппированная ОМП, и $\hat E_{ij}=R_iC_j/n$. По Th. 15.9(a) число степеней свободы равно $rc-1-(r-1)-(c-1)=(r-1)(c-1)$. Для $G$ — по Утв. 15.11.
**(b)** В таблице $2\times2$ $a-\hat E_{11}=a-\frac{(a+b)(a+c)}n=\frac{ad-bc}n$, и отклонения во всех четырёх ячейках равны $\pm(ad-bc)/n$. Поэтому
$$X^2=\frac{(ad-bc)^2}{n^2}\sum_{ij}\frac n{R_iC_j}=\frac{(ad-bc)^2}n\Bigl(\frac1{R_1}+\frac1{R_2}\Bigr)\Bigl(\frac1{C_1}+\frac1{C_2}\Bigr)=\frac{n(ad-bc)^2}{R_1R_2C_1C_2}.$$
Для $z$: $\hat p_1-\hat p_2=\frac{a(c+d)-c(a+b)}{R_1R_2}=\frac{ad-bc}{R_1R_2}$, а $\hat p(1-\hat p)(1/R_1+1/R_2)=\frac{C_1C_2}{n^2}\cdot\frac n{R_1R_2}$. Возводя в квадрат и деля, получаем то же выражение. ■

Для гипотезы однородности (строки — фиксированные группы) предел тот же; это следует из аналогичного рассуждения для произведения мультиномиальных законов (приводим без доказательства). Точные размеры в табл. 15.6 посчитаны именно в схеме однородности — две независимые биномиальные выборки — и подтверждают предел. Проверка (a): таблицы $3\times4$, $n=300$, {{theory:M|grp}} штук. Колмогоров–Смирнов против $\chi^2_6$ даёт p = {{theory:contingency.indep.ks_x2|.2f}} для $X^2$ и p = {{theory:contingency.indep.ks_g|.4f}} для $G$; размер {{theory:contingency.indep.x2_size|.4f}} и {{theory:contingency.indep.g_size|.4f}} (SE {{theory:contingency.indep.size_se|.4f}}). Как и в табл. 15.4, $G$ сходится к пределу медленнее $X^2$. Совпадение с `scipy.stats.chi2_contingency` (оба варианта): {{theory:contingency.indep.scipy_diff_x2|sci}}; тождество (b) выполнено с точностью {{theory:contingency.two2.x2_eq_z2_maxdiff|sci}}.

**Таблицы $2\times2$ при малых $n$.** Две выборки по $n$ с общей долей $p$ при $H_0$. Перебирая все $(n+1)^2$ таблиц, получаем точный размер трёх критериев как функцию $p$: Пирсона без поправки, Пирсона с поправкой Йейтса на непрерывность и точного критерия Фишера (пример 14.1; p-value — `scipy.stats.fisher_exact`).

**Табл. 15.6. Точный размер критериев для таблицы $2\times2$ (две выборки по $n$, номинал 0.05)** (`check_15_theory.py`; полный перебор; максимум по сетке $p=0.01,\dots,0.99$).

| $n$ | Пирсон: макс / при $p=0.5$ / при $p=0.1$ | Йейтс: макс / при $p=0.5$ | Фишер: макс / при $p=0.5$ / при $p=0.1$ |
|---|---|---|---|
| 10 | {{theory:contingency.two2.by.n10.pearson_max|.4f}} / {{theory:contingency.two2.by.n10.pearson_at05|.4f}} / {{theory:contingency.two2.by.n10.pearson_at01|.4f}} | {{theory:contingency.two2.by.n10.yates_max|.4f}} / {{theory:contingency.two2.by.n10.yates_at05|.4f}} | {{theory:contingency.two2.by.n10.fisher_max|.4f}} / {{theory:contingency.two2.by.n10.fisher_at05|.4f}} / {{theory:contingency.two2.by.n10.fisher_at01|.4f}} |
| 20 | {{theory:contingency.two2.by.n20.pearson_max|.4f}} / {{theory:contingency.two2.by.n20.pearson_at05|.4f}} / {{theory:contingency.two2.by.n20.pearson_at01|.4f}} | {{theory:contingency.two2.by.n20.yates_max|.4f}} / {{theory:contingency.two2.by.n20.yates_at05|.4f}} | {{theory:contingency.two2.by.n20.fisher_max|.4f}} / {{theory:contingency.two2.by.n20.fisher_at05|.4f}} / {{theory:contingency.two2.by.n20.fisher_at01|.4f}} |
| 50 | {{theory:contingency.two2.by.n50.pearson_max|.4f}} / {{theory:contingency.two2.by.n50.pearson_at05|.4f}} / {{theory:contingency.two2.by.n50.pearson_at01|.4f}} | {{theory:contingency.two2.by.n50.yates_max|.4f}} / {{theory:contingency.two2.by.n50.yates_at05|.4f}} | {{theory:contingency.two2.by.n50.fisher_max|.4f}} / {{theory:contingency.two2.by.n50.fisher_at05|.4f}} / {{theory:contingency.two2.by.n50.fisher_at01|.4f}} |

Точный критерий Фишера уровень гарантирует (он точен *условно* на суммы строк и столбцов), но расплачивается консервативностью: при $n=20$ его размер не больше {{theory:contingency.two2.by.n20.fisher_max|.4f}} при номинале 0.05. Поправка Йейтса делает Пирсона почти таким же консервативным, а при $n=10$ и $n=50$ её размер на сетке $p$ даже совпал с размером Фишера. Пирсон без поправки держится около 0.05 и превышает его не больше чем до {{theory:contingency.two2.by.n50.pearson_max|.4f}}. Расхождение собственных формул с `chi2_contingency` (с поправкой и без) — {{theory:contingency.two2.scipy_diff|sci}}.

![](figures/fig06_two_by_two.png)

*Рис. 15.6.* Точный размер трёх критериев однородности для таблицы $2\times2$ (две выборки по $n=20$ и $n=50$) как функция общей доли $p$ при $H_0$; полный перебор всех $(n+1)^2$ таблиц (`check_15_theory.py`).

## $X^2$, $G$ и мощность

> **Утверждение 15.11 ($X^2$ и $G$ асимптотически эквивалентны).** Если $\sum_jE_j=n$ (в том числе при оценке сгруппированной ОМП) и $N_j/E_j-1=O_P(n^{-1/2})$ (это верно при $H_0$), то $G-X^2=O_P(n^{-1/2})$.

*Доказательство.* Пусть $\delta_j=N_j/E_j-1$. По формуле Тейлора с остаточным членом $(1+\delta)\ln(1+\delta)=\delta+\delta^2/2-\delta^3/6+R(\delta)$ с $\lvert R(\delta)\rvert\le C\delta^4$ при $\lvert\delta\rvert\le1/2$; это неравенство выполнено с вероятностью $\to1$. Тогда
$$G=2\sum_jE_j(1+\delta_j)\ln(1+\delta_j)=2\sum_jE_j\delta_j+\sum_jE_j\delta_j^2-\frac13\sum_jE_j\delta_j^3+O_P(n\cdot n^{-2}).$$
Первая сумма равна $\sum_j(N_j-E_j)=0$, вторая — это $X^2$, третья — $O(n)\cdot O_P(n^{-3/2})=O_P(n^{-1/2})$. ■

Проверка ($k=5$, равные $p$): медиана $\lvert X^2-G\rvert$ равна {{theory:x2_vs_g.by.n50.median_abs_diff|.4f}}, {{theory:x2_vs_g.by.n200.median_abs_diff|.4f}}, {{theory:x2_vs_g.by.n1000.median_abs_diff|.4f}}, {{theory:x2_vs_g.by.n5000.median_abs_diff|.4f}} при $n=50,200,1000,5000$. После умножения на $\sqrt n$ получаем почти постоянную величину: {{theory:x2_vs_g.by.n50.scaled|.3f}}, {{theory:x2_vs_g.by.n200.scaled|.3f}}, {{theory:x2_vs_g.by.n1000.scaled|.3f}}, {{theory:x2_vs_g.by.n5000.scaled|.3f}}.

> **Утверждение 15.12 (мощность $\chi^2$-критерия согласия).** Пусть истинные вероятности $p_n=p^0+h/\sqrt n$, $\sum_jh_j=0$. Тогда $X^2\xrightarrow{d}\chi^2_{k-1}(\delta)$ — нецентральный $\chi^2$ с параметром $\delta=\sum_jh_j^2/p_j^0$, то есть закон $\lVert m+Z\rVert^2$ для $Z\sim N(0,I_{k-1})$ и $\lVert m\rVert^2=\delta$. На практике мощность $\approx P\bigl(\chi^2_{k-1}(nw^2)>\chi^2_{k-1;1-\alpha}\bigr)$ с $w$ из Опр. 15.4.

*Доказательство.* $W_n=D_0^{-1/2}\sqrt n(N/n-p^0)=D_0^{-1/2}\sqrt n(N/n-p_n)+D_0^{-1/2}h$. Первое слагаемое — нормированная сумма н.о.р. (при каждом $n$) центрированных векторов. Их ковариация $\to I-qq^\top$, и по ЦПТ для схемы серий (условие Линдеберга выполнено, так как векторы ограничены; приводим без доказательства) оно $\xrightarrow{d}N(0,I-qq^\top)$. Значит, $W_n\xrightarrow{d}N(m,I-qq^\top)$ с $m=D_0^{-1/2}h$. При этом $q^\top m=\sum_jh_j=0$, то есть $m$ лежит в образе проектора. В ортонормированном базисе этого образа предел — вектор из $k-1$ независимых $N(m_i,1)$ (и нулей), а его квадрат длины по определению имеет закон $\chi^2_{k-1}(\lVert m\rVert^2)$. ■

**Табл. 15.7. Мощность $\chi^2$-критерия согласия ($k=4$, равные $p^0$, уровень 0.05)** (`check_15_theory.py`; «точно» — перебор мультиномиальных исходов; нецентральное $\chi^2$ совпадает с `statsmodels` `GofChisquarePower` до {{theory:power.sm_diff|sci}}; MC — {{theory:M|grp}} выборок).

| $w$ | $n=50$: точно / нецентр. | $n=100$: точно / нецентр. | $n=200$: точно / нецентр. | $n=500$: MC / нецентр. |
|---|---|---|---|---|
| 0.1 (малый) | {{theory:power.by.w1_n50.exact|.3f}} / {{theory:power.by.w1_n50.noncentral|.3f}} | {{theory:power.by.w1_n100.exact|.3f}} / {{theory:power.by.w1_n100.noncentral|.3f}} | {{theory:power.by.w1_n200.exact|.3f}} / {{theory:power.by.w1_n200.noncentral|.3f}} | {{theory:power.by.w1_n500.mc_power|.3f}} / {{theory:power.by.w1_n500.noncentral|.3f}} |
| 0.3 (средний) | {{theory:power.by.w3_n50.exact|.3f}} / {{theory:power.by.w3_n50.noncentral|.3f}} | {{theory:power.by.w3_n100.exact|.3f}} / {{theory:power.by.w3_n100.noncentral|.3f}} | {{theory:power.by.w3_n200.exact|.3f}} / {{theory:power.by.w3_n200.noncentral|.3f}} | {{theory:power.by.w3_n500.mc_power|.4f}} / {{theory:power.by.w3_n500.noncentral|.4f}} |
| 0.5 (большой) | {{theory:power.by.w5_n50.exact|.3f}} / {{theory:power.by.w5_n50.noncentral|.3f}} | {{theory:power.by.w5_n100.exact|.4f}} / {{theory:power.by.w5_n100.noncentral|.4f}} | {{theory:power.by.w5_n200.exact|.4f}} / {{theory:power.by.w5_n200.noncentral|.4f}} | {{theory:power.by.w5_n500.mc_power|.4f}} / {{theory:power.by.w5_n500.noncentral|.4f}} |

Девять точных значений сверены с Монте-Карло. Нецентральное приближение немного занижает мощность при больших эффектах и малых $n$: {{theory:power.by.w5_n50.noncentral|.3f}} против точных {{theory:power.by.w5_n50.exact|.3f}}. Для планирования объёма это безопасная ошибка.

## Зависимые наблюдения

Все предельные теоремы этой главы опираются на независимость наблюдений. Для временных рядов это предположение нарушается почти всегда. Вот точный ответ для простейшего случая.

> **Утверждение 15.13 ($\chi^2$-критерий независимости для автокоррелированных рядов).** Пусть $(X_t)$ и $(Y_t)$ — *независимые друг от друга* стационарные эргодические цепи Маркова на $\{0,1\}$ с автокорреляциями $\rho_X(h)$, $\rho_Y(h)$, и $\sum_h\lvert\rho_X(h)\rho_Y(h)\rvert<\infty$. Тогда для таблицы $2\times2$ по парам $(X_t,Y_t)$, $t=1,\dots,n$,
> $$X^2\xrightarrow{d}\kappa\,\chi^2_1,\qquad\kappa=1+2\sum_{h\ge1}\rho_X(h)\rho_Y(h).$$
> Для цепи с вероятностями переходов $P(1\to1)=a$, $P(0\to1)=b$ имеем $\rho(h)=\lambda^h$, $\lambda=a-b$, и $\kappa=\dfrac{1+\lambda_X\lambda_Y}{1-\lambda_X\lambda_Y}$.

*Доказательство.* По Следствию 15.10(b) $X^2=n\hat\varphi^2$, где $\hat\varphi$ — выборочная корреляция $X$ и $Y$. Пусть $p=\mathbb EX_t$, $r=\mathbb EY_t$, $\gamma_X(h)=\operatorname{Cov}(X_0,X_h)$. Числитель $\hat\varphi$:
$$\frac1n\sum_t(X_t-\bar X)(Y_t-\bar Y)=\frac1n\sum_tU_t-(\bar X-p)(\bar Y-r),\qquad U_t=(X_t-p)(Y_t-r).$$
Второе слагаемое — $O_P(1/n)$ (каждый множитель $O_P(n^{-1/2})$ по ЦПТ для цепей Маркова). По независимости рядов $\mathbb EU_t=0$ и $\operatorname{Cov}(U_0,U_h)=\gamma_X(h)\gamma_Y(h)$, поэтому
$$\frac1n\operatorname{Var}\sum_{t=1}^nU_t=\sum_{\lvert h\rvert<n}\Bigl(1-\frac{\lvert h\rvert}n\Bigr)\gamma_X(h)\gamma_Y(h)\to\gamma_X(0)\gamma_Y(0)\,\kappa$$
(мажорированная сходимость). $U_t$ — функция от цепи Маркова $(X_t,Y_t)$ на четырёх состояниях, эргодической как произведение независимых эргодических цепей. По ЦПТ для цепей Маркова (гл. 27; здесь без доказательства) $n^{-1/2}\sum U_t\xrightarrow{d}N(0,\gamma_X(0)\gamma_Y(0)\kappa)$. Знаменатель $\hat\varphi$ сходится к $\sqrt{\gamma_X(0)\gamma_Y(0)}$ по ЗБЧ, поэтому $\sqrt n\hat\varphi\xrightarrow{d}N(0,\kappa)$, а $X^2=(\sqrt n\hat\varphi)^2\xrightarrow{d}\kappa\chi^2_1$. Для двух состояний $P(X_h=1\mid X_{h-1})=b+(a-b)X_{h-1}$, а стационарная вероятность $p=b/(1-\lambda)$. Отсюда $\mathbb E[X_h-p\mid X_{h-1}]=\lambda(X_{h-1}-p)$ и $\gamma_X(h)=\lambda^h\gamma_X(0)$. Остаётся сумма геометрической прогрессии: $\sum_{h\ge1}(\lambda_X\lambda_Y)^h=\lambda_X\lambda_Y/(1-\lambda_X\lambda_Y)$. ■

Вывод: дело не в нарушении «независимости строк и столбцов». $H_0$ верна — ряды действительно независимы. Ломается *независимость наблюдений во времени*, и критерий видит связь там, где её нет (пример 15.3). Это дискретный аналог ложной регрессии (Утв. 10.17).

## Дисперсии и эксцесс

> **Утверждение 15.14 ($\chi^2$- и $F$-критерии для дисперсий не робастны).** Пусть $X_i$ н.о.р., $\mathbb EX^4<\infty$, $\gamma_2$ — эксцесс, $\sigma^2=\sigma_0^2$. Тогда размер $\chi^2$-критерия Опр. 15.6 стремится к
> $$2\Bigl(1-\Phi\bigl(z_{1-\alpha/2}\sqrt{2/(2+\gamma_2)}\bigr)\Bigr).$$
> Тот же предел у $F$-критерия при $n_1=n_2\to\infty$ и одинаковом законе выборок.

*Доказательство.* $\operatorname{Var}\bigl((X-\mu)^2\bigr)=\mu_4-\sigma^4=\sigma^4(2+\gamma_2)$. Поэтому по ЦПТ и лемме Слуцкого (замена $\bar X$ на $\mu$ даёт $O_P(1/n)$) $\sqrt n(s^2/\sigma_0^2-1)\xrightarrow{d}N(0,2+\gamma_2)$ (ср. Утв. 13.14). Квантили $\chi^2_{n-1;q}=(n-1)+z_q\sqrt{2(n-1)}+o(\sqrt n)$ (ЦПТ для суммы квадратов нормальных величин). Значит, критерий отвергает $H_0$ тогда и только тогда, когда $\bigl\lvert\sqrt n(s^2/\sigma_0^2-1)\bigr\rvert>z_{1-\alpha/2}\sqrt2+o_P(1)$, а вероятность этого стремится к $P\bigl(\lvert Z\rvert\sqrt{2+\gamma_2}>z_{1-\alpha/2}\sqrt2\bigr)$. Для $F$: $\sqrt n(s_1^2/s_2^2-1)\xrightarrow{d}N(0,2(2+\gamma_2))$ при номинальной дисперсии $2\cdot2$ — то же отношение $2/(2+\gamma_2)$. ■

В отличие от $t$-критерия, где ошибка исчезает с ростом $n$, здесь она с ростом $n$ *стабилизируется* на неверном значении: нормальное приближение для $\bar X$ улучшается, а неверная дисперсия $s^2$ остаётся неверной.

**Табл. 15.8. Фактический размер критериев для дисперсий (номинал 0.05)** (`check_15_theory.py`; Монте-Карло: {{theory:M|grp}} выборок, при $n=1000$ — 10 000; правые столбцы — две выборки по 30).

| Закон ($\gamma_2$) | $\chi^2$, $n=10$ | $n=100$ | $n=1000$ | предел Утв. 15.14 | $F$, $n_i=30$ | Браун–Форсайт, $n_i=30$ |
|---|---|---|---|---|---|---|
| нормальный (0) | {{theory:variance.by.normal_10.size|.4f}} | {{theory:variance.by.normal_100.size|.4f}} | {{theory:variance.by.normal_1000.size|.4f}} | {{theory:variance.by.normal_10.limit|.4f}} | {{theory:variance.fb_by.normal.f_size|.4f}} | {{theory:variance.fb_by.normal.bf_size|.4f}} |
| равномерный (−1.2) | {{theory:variance.by.uniform_10.size|.4f}} | {{theory:variance.by.uniform_100.size|.4f}} | {{theory:variance.by.uniform_1000.size|.4f}} | {{theory:variance.by.uniform_10.limit|.4f}} | {{theory:variance.fb_by.uniform.f_size|.4f}} | {{theory:variance.fb_by.uniform.bf_size|.4f}} |
| Лаплас (3) | {{theory:variance.by.laplace_10.size|.4f}} | {{theory:variance.by.laplace_100.size|.4f}} | {{theory:variance.by.laplace_1000.size|.4f}} | {{theory:variance.by.laplace_10.limit|.4f}} | {{theory:variance.fb_by.laplace.f_size|.4f}} | {{theory:variance.fb_by.laplace.bf_size|.4f}} |
| $t_5$ (6) | {{theory:variance.by.t5_10.size|.4f}} | {{theory:variance.by.t5_100.size|.4f}} | {{theory:variance.by.t5_1000.size|.4f}} | {{theory:variance.by.t5_10.limit|.4f}} | {{theory:variance.fb_by.t5.f_size|.4f}} | {{theory:variance.fb_by.t5.bf_size|.4f}} |
| экспоненциальный (6) | {{theory:variance.by.exp_10.size|.4f}} | {{theory:variance.by.exp_100.size|.4f}} | {{theory:variance.by.exp_1000.size|.4f}} | {{theory:variance.by.exp_10.limit|.4f}} | {{theory:variance.fb_by.exp.f_size|.4f}} | {{theory:variance.fb_by.exp.bf_size|.4f}} |

У $t_5$ сходимость медленная: четвёртый момент конечен, но шестого (нужного для оценки скорости в ЦПТ для $X^2$ по Берри–Эссеену) нет. Критерий Брауна–Форсайта держит уровень (или консервативен) при всех пяти законах; его собственная реализация совпала с `scipy.stats.levene(center="median")` с точностью {{theory:variance.levene_scipy_diff|sci}}. Его гарантия асимптотическая и опирается на $t$-критерий для $\lvert X-\mathrm{med}\rvert$ (Th. 15.2); здесь она проверена только моделированием.

![](figures/fig07_variance.png)

*Рис. 15.7.* Слева — фактический размер $\chi^2$-критерия $H_0:\sigma^2=1$ при пяти законах с единичной дисперсией (Монте-Карло); пунктир — предел Утв. 15.14, логарифмические оси. Справа — размер $F$-критерия и критерия Брауна–Форсайта для равенства двух дисперсий при $n_1=n_2=30$ (`check_15_theory.py`).

> **Утверждение 15.15 (критерий Макнемара).** Пусть пары $(A_i,B_i)$ н.о.р., $\pi_b=P(A=1,B=0)$, $\pi_c=P(A=0,B=1)$. **(a)** $H_0:\ P(A=1)=P(B=1)$ равносильна $\pi_b=\pi_c$, и при $H_0$ условно на $m=N_b+N_c$ величина $N_b\sim\mathrm{Bin}(m,1/2)$. Точный критерий Опр. 15.7 имеет уровень $\le\alpha$ при любых $n$. **(b)** Если вместо него применить «непарный» критерий двух долей (Следствие 15.10(b)) к долям верных ответов $\hat p_A$ и $\hat p_B$, то при $H_0$ с $P(A=1)=P(B=1)=p$ его размер стремится к $2\bigl(1-\Phi(z_{1-\alpha/2}\sqrt{2p(1-p)/(\pi_b+\pi_c)})\bigr)$.

*Доказательство.* **(a)** $P(A=1)-P(B=1)=(\pi_{11}+\pi_b)-(\pi_{11}+\pi_c)=\pi_b-\pi_c$. Вектор $(N_{11},N_b,N_c,N_{00})$ мультиномиален, поэтому условно на $N_b+N_c=m$ величина $N_b$ биномиальна с вероятностью $\pi_b/(\pi_b+\pi_c)=1/2$. Условный уровень $\le\alpha$ при каждом $m$ (точный биномиальный критерий, гл. 14) даёт безусловный уровень $\le\alpha$ по формуле полной вероятности.
**(b)** $\hat p_A-\hat p_B=(N_b-N_c)/n$, и $n\operatorname{Var}(\hat p_A-\hat p_B)=\pi_b+\pi_c-(\pi_b-\pi_c)^2=\pi_b+\pi_c$ при $H_0$. Непарный критерий нормирует на $\hat p(1-\hat p)\cdot2/n$, а $n$ раз это выражение $\xrightarrow{P}2p(1-p)$. По ЦПТ и лемме Слуцкого его статистика $\xrightarrow{d}N\bigl(0,(\pi_b+\pi_c)/(2p(1-p))\bigr)$. ■

Когда классификаторы ошибаются на *одних и тех же* трудных примерах (обычная ситуация), расхождений мало: $\pi_b+\pi_c\ll2p(1-p)$. Тогда непарный критерий оценивает дисперсию в разы завышенной и почти никогда не отвергает (пример 15.4).

# 15.5 Рабочие формулы

**Табл. 15.9. Условия применимости: что проверяем → какой критерий** (последний столбец — где проверено в этой главе).

| Задача | Критерий | Что нужно для уровня $\alpha$ | Что ломает (числа этой главы) | Проверено |
|---|---|---|---|---|
| среднее одной выборки | $t$ (Опр. 15.1) | нормальность — точно; иначе конечная дисперсия и $n$ большое | асимметрия при малом $n$: экспоненц., $n=10$ — {{theory:robust.by.exp_10.size|.3f}}; односторонний вариант хуже | табл. 15.1 |
| два независимых средних, $\sigma_1=\sigma_2$ | $t$ с объединённой дисперсией | нормальность и *равные дисперсии* | $\sigma_1\ne\sigma_2$ при $n_1\ne n_2$: до {{theory:behrens_fisher.by.n5_20_r4.pooled|.2f}} | табл. 15.2 |
| два независимых средних, общий случай | Уэлч | конечные дисперсии, $n_1,n_2$ большие; при нормальности — почти точно | асимметрия при неравных $n$: выручка, разбиение 90/10 — {{examples:revenue.by.N2000_s10.size|.3f}} | табл. 15.2, пример 15.2 |
| пары «до–после» | парный $t$ | нормальность или большое $n$ для разностей | непарный критерий: размер {{theory:paired.by.r3.unpaired_size|.4f}}, мощность {{theory:paired.by.r3.unpaired_power_mc|.2f}} вместо {{theory:paired.by.r3.paired_power_exact|.2f}} при $\rho=0.6$ | табл. 15.3 |
| частоты против заданного закона | $\chi^2$ Пирсона, $k-1$ ст. св. | независимость; $E_j$ не слишком малы (у $X^2$ хватает 1–2) | $G$ при малых $E_j$ (до {{theory:gof.exact.by.k3_skew_30.g|.3f}}); зависимость (хаос: {{examples:logistic.cons_size|.3f}}) | табл. 15.4, пример 15.3 |
| закон с оценёнными параметрами | $\chi^2$, $k-1-d$ ст. св. | оценка по *сгруппированным* данным | ОМП по сырым данным: между $\chi^2_{k-1-d}$ и $\chi^2_{k-1}$ | табл. 15.5 |
| независимость признаков $r\times c$ | $\chi^2$, $(r-1)(c-1)$ ст. св. | независимые объекты | автокорреляция: две независимые цепи, $\lambda=0.8$ — {{examples:markov.by.s90.size|.3f}} | пример 15.3 |
| таблица $2\times2$, малые $n$ | Фишер (гарантия) или Пирсон без поправки (близко к $\alpha$) | Фишер — всегда; Пирсон — приближённо | Йейтс и Фишер консервативны: {{theory:contingency.two2.by.n20.yates_max|.3f}} и {{theory:contingency.two2.by.n20.fisher_max|.3f}} при $n=20$ | табл. 15.6 |
| парные бинарные исходы (два классификатора) | Макнемар | независимые объекты | непарный $\chi^2$: размер {{examples:mcnemar.size.naive_chi2|.4f}}, мощность {{examples:mcnemar.power.naive_chi2|.3f}} вместо {{examples:mcnemar.power.mcnemar_chi2|.3f}} | пример 15.4 |
| дисперсия, равенство дисперсий | $\chi^2$, $F$ — только при нормальности; Браун–Форсайт | для $\chi^2$, $F$ — эксцесс 0 | эксцесс 6: размер {{theory:variance.by.exp_1000.size|.3f}} при $n=1000$ | табл. 15.8 |
| сравнение моделей по повторным разбиениям | $t$ с поправкой Надо–Бенжио | приближение; разбиения перекрываются | наивный парный $t$: {{examples:resampling.naive_split_size|.3f}} | пример 15.4 |

**Табл. 15.10. Рабочие формулы** (числовые примеры — `check_15_problems.py`, `check_15_examples.py`).

| Величина | Формула | Пример |
|---|---|---|
| одновыборочный $t$ | $T=\sqrt n(\bar X-\mu_0)/s$, $t_{n-1}$ | задача З1: $T={{problems:z1.t|.3f}}$ |
| Уэлч | $T_W=(\bar X-\bar Y)/\sqrt{s_1^2/n_1+s_2^2/n_2}$, $\hat\nu$ из Опр. 15.2 | З2: $\hat\nu={{problems:z2.df|.2f}}$ |
| парный | $T=\sqrt n\,\bar D/s_D$, $t_{n-1}$ | сон: $T={{examples:sleep.t_paired|.3f}}$ |
| согласие | $X^2=\sum(N_j-E_j)^2/E_j$, $\chi^2_{k-1-d}$ | Мендель: $X^2={{examples:mendel.x2|.3f}}$ |
| независимость | $\hat E_{ij}=R_iC_j/n$, $\chi^2_{(r-1)(c-1)}$ | З4: $X^2={{problems:z4.x2|.2f}}$ |
| $2\times2$ | $X^2=n(ad-bc)^2/(R_1R_2C_1C_2)=n\varphi^2=z^2$ | Следствие 15.10 |
| Макнемар | $(N_b-N_c)^2/(N_b+N_c)$, $\chi^2_1$; точно — $\mathrm{Bin}(N_b+N_c,1/2)$ | З5: {{problems:z5.stat|.1f}} |
| мощность $\chi^2$ | $P(\chi^2_{k-1}(nw^2)>\chi^2_{k-1;1-\alpha})$ | З6: $n={{problems:z6.n}}$ для $w=0.3$ |
| поправка на автокорреляцию ($2\times2$) | $X^2/\kappa$, $\kappa=1+2\sum_h\rho_X(h)\rho_Y(h)$ | Утв. 15.13 |

> **Когда это применимо.**
>
> - **Независимость наблюдений — главное условие.** Нормальность нужна только при малых выборках и только для $t$; для $\chi^2$-критериев частот она не нужна вовсе. Зависимость (временные ряды, повторные измерения, кластеры, перекрывающиеся разбиения в ML) ломает все критерии главы, и рост $n$ не помогает.
> - **Структура данных определяет критерий.** Пары — парный $t$ или Макнемар; независимые группы — Уэлч или $\chi^2$ однородности.
> - **Гипотеза определяется статистикой.** Уэлч на выручке проверяет равенство средних, на $\log(1+x)$ — нечто другое; критерий конверсии — равенство долей.
> - **Степени свободы $k-1-d$ верны только для оценок по сгруппированным данным.** Для формальной проверки нормальности лучше критерии гл. 16.
> - **Критерии для дисперсий ($\chi^2$, $F$) требуют нормальности** даже при больших $n$; используйте Брауна–Форсайта или бутстреп (гл. 17).

# 15.6 Примеры

## Пример 15.1 (канонический): сон Стьюдента и горох Менделя

*Данные о сне* (Cushny, Peebles, 1905; использованы Стьюдентом в 1908 г.; приводим в том виде, в каком они входят в набор `sleep` языка R; файл `data/sleep.csv`). У 10 пациентов измерена прибавка сна (ч) при двух снотворных. Средние: {{examples:sleep.mean1|.2f}} и {{examples:sleep.mean2|.2f}}; стандартные отклонения {{examples:sleep.sd1|.2f}} и {{examples:sleep.sd2|.2f}}; корреляция двух колонок {{examples:sleep.corr|.3f}}.

1. *Непарный анализ (неверный).* $T_W={{examples:sleep.t_welch|.3f}}$, $\hat\nu={{examples:sleep.df_welch|.2f}}$, p = {{examples:sleep.p_welch|.4f}}. Критерий Стьюдента с объединённой дисперсией при $n_1=n_2$ даёт *ту же* статистику ({{examples:sleep.t_pooled|.3f}}), но 18 степеней свободы, и p = {{examples:sleep.p_pooled|.4f}}.
2. *Парный анализ (верный).* Разности: среднее {{examples:sleep.diff_mean|.2f}}, стандартное отклонение {{examples:sleep.diff_sd|.2f}}; $T={{examples:sleep.t_paired|.3f}}$, p = {{examples:sleep.p_paired|.5f}} (совпадает с `scipy.stats.ttest_rel` до {{examples:sleep.scipy_paired_diff|sci}}); 95%-интервал для средней разности $[{{examples:sleep.ci_paired.0|.2f}},\ {{examples:sleep.ci_paired.1|.2f}}]$ ч.
3. *Почему так.* Сумма дисперсий колонок в {{examples:sleep.var_ratio|.2f}} раза больше дисперсии разностей. При равных дисперсиях колонок это отношение было бы ровно $1/(1-\rho)$ из Утв. 15.6. Разброс между людьми огромен, а разность препаратов у одного человека стабильна.
4. *Без нормальности.* Знаковый критерий (разность положительна у {{examples:sleep.n_pos}} из 9 ненулевых) даёт p = {{examples:sleep.sign_p|.4f}} — вывод тот же.

*Горох Менделя.* В опыте с двумя признаками (форма и цвет горошин) получено 315 круглых жёлтых, 108 круглых зелёных, 101 морщинистая жёлтая и 32 морщинистые зелёные горошины ({{examples:mendel.n}} штук; файл `data/mendel.csv`). Теория независимого наследования предсказывает 9:3:3:1, то есть ожидаемые частоты {{examples:mendel.expected.0|.2f}}, {{examples:mendel.expected.1|.2f}}, {{examples:mendel.expected.2|.2f}}, {{examples:mendel.expected.3|.2f}}. $X^2={{examples:mendel.x2|.3f}}$ при 3 степенях свободы, p = {{examples:mendel.p|.3f}}; $G={{examples:mendel.g|.3f}}$, p = {{examples:mendel.p_g|.3f}}. Согласие превосходное. Возможно, *слишком* хорошее: вероятность получить $X^2$ не больше наблюдённого равна {{examples:mendel.lower_tail|.3f}}. Р. Фишер (1936), сложив $X^2$ по всем опытам Менделя, нашёл, что такое согласие маловероятно, и предположил, что данные «подправлялись». Его суммарный расчёт мы не воспроизводили — нет полных данных. Урок: p-value, близкое к 1, — тоже сигнал.

## Пример 15.2 (из жизни): A/B-тест — разбиение трафика и выручка

*Проверка разбиения (SRM, sample ratio mismatch).* Трафик делится 50/50, но в группы попало {{examples:srm.big.a|grp}} и {{examples:srm.big.b|grp}} пользователей (иллюстративные числа). $\chi^2$-критерий согласия: $X^2={{examples:srm.big.x2|.1f}}$, p = {{examples:srm.big.p|.5f}} (точный биномиальный — {{examples:srm.big.binom_p|.5f}}). Перекос в 1% при таком объёме почти наверняка означает ошибку в механизме распределения (боты, кэш, падения у одной из версий), и результаты теста нельзя интерпретировать. Те же доли на {{examples:srm.small.a|grp}} и {{examples:srm.small.b|grp}} дают p = {{examples:srm.small.p|.3f}}. Это стандартная первая проверка любого A/B-теста.

*Выручка на пользователя.* Платят {{examples:revenue.p|pct}}; траты платящих логнормальны $\mathrm{LN}(3,1.5^2)$, средняя выручка {{examples:revenue.mean|.3f}}. Асимметрия логнормальной части равна {{examples:revenue.skew|.1f}} — это экстремально тяжёлый хвост. A/A-тест (обе группы из одного закона), критерий Уэлча уровня 0.05, {{examples:revenue.M|grp}} повторов:

**Табл. 15.11. Фактический размер критерия Уэлча для выручки в A/A-тесте** (`check_15_examples.py`; в скобках — доля отвержений в левом хвосте).

| Пользователей всего | разбиение 50/50 | разбиение 90/10 |
|---|---|---|
| 2 000 | {{examples:revenue.by.N2000_s50.size|.4f}} ({{examples:revenue.by.N2000_s50.left|.4f}}) | {{examples:revenue.by.N2000_s10.size|.4f}} ({{examples:revenue.by.N2000_s10.left|.4f}}) |
| 10 000 | {{examples:revenue.by.N10000_s50.size|.4f}} ({{examples:revenue.by.N10000_s50.left|.4f}}) | {{examples:revenue.by.N10000_s10.size|.4f}} ({{examples:revenue.by.N10000_s10.left|.4f}}) |
| 50 000 | {{examples:revenue.by.N50000_s50.size|.4f}} ({{examples:revenue.by.N50000_s50.left|.4f}}) | {{examples:revenue.by.N50000_s10.size|.4f}} ({{examples:revenue.by.N50000_s10.left|.4f}}) |

При равном разбиении работает Утв. 15.5: статистика симметрична, и размер близок к 0.05 (даже консервативен). При разбиении 90/10 размер заметно выше номинала (до {{examples:revenue.by.N2000_s10.size|.3f}}), и почти все ложные отвержения — в одну сторону: «тестовая группа хуже». Даже 5 000 пользователей в малой группе мало для метрики с асимметрией {{examples:revenue.skew|.0f}}. Лечится это выравниванием групп, большим $n$, обрезкой хвостов (меняет гипотезу!) или бутстрепом (гл. 17).

*Три критерия — три гипотезы.* Пусть в группе B конверсия {{examples:revenue.three.pB|pct}} против {{examples:revenue.p|pct}}, а средний чек ниже ($\mu_B={{examples:revenue.three.muB|.3f}}$), так что *средняя выручка одинакова* ({{examples:revenue.three.mean_B|.3f}}). По {{examples:revenue.three.n|grp}} пользователей в группе:

- Уэлч на выручке ($H_0$: средние равны — верна) отвергает в {{examples:revenue.three.raw_reject|pct}} случаев;
- Уэлч на $\log(1+x)$ отвергает в {{examples:revenue.three.log_reject|pct}}: средние логарифмов различаются (разность {{examples:revenue.three.log_mean_diff|.4f}}), хотя средние выручки равны;
- $\chi^2$ по конверсии ($H_0$: доли равны — неверна) отвергает в {{examples:revenue.three.conv_reject|pct}}.

Каждый критерий прав относительно *своей* гипотезы. Ошибка возникает, когда результат $\log$-критерия докладывают как «выручка выросла».

![](figures/fig08_ab_revenue.png)

*Рис. 15.8.* Слева — доля отвержений критерия Уэлча в A/A-тесте для выручки (5% платят, траты $\mathrm{LN}(3,1.5^2)$) при равном и неравном разбиении (сплошная линия — размер, пунктир — его левый хвост; серая полоса — $\pm2$ SE вокруг 0.05; {{examples:revenue.M|grp}} повторов). Справа — три критерия на одних данных, где средние выручки равны, а конверсии различаются (`check_15_examples.py`).

## Пример 15.3 (временные ряды и хаос): когда наблюдения зависимы

*Две независимые цепи Маркова.* Два бинарных ряда длины $n={{examples:markov.n}}$ — например, «был ли дождь» в двух далёких городах, «рос ли» курс двух несвязанных активов. Ряды независимы, но каждый «залипает»: остаётся в своём состоянии с вероятностью $s$, то есть $\lambda=2s-1$. Проверяем независимость $\chi^2$-критерием по таблице $2\times2$ на {{examples:markov.M|grp}} парах рядов.

**Табл. 15.12. $\chi^2$-критерий независимости для двух независимых автокоррелированных рядов** (`check_15_examples.py`; предел — Утв. 15.13; поправка — $X^2/\hat\kappa$ с $\hat\lambda$, оценённым по автокорреляции первого порядка).

| $P(\text{остаться})$ | $\lambda$ | $\kappa$ | размер (MC) | предел | после поправки |
|---|---|---|---|---|---|
| 0.5 | 0 | {{examples:markov.by.s50.kappa|.2f}} | {{examples:markov.by.s50.size|.4f}} | {{examples:markov.by.s50.limit|.4f}} | {{examples:markov.by.s50.corrected|.4f}} |
| 0.7 | 0.4 | {{examples:markov.by.s70.kappa|.2f}} | {{examples:markov.by.s70.size|.4f}} | {{examples:markov.by.s70.limit|.4f}} | {{examples:markov.by.s70.corrected|.4f}} |
| 0.8 | 0.6 | {{examples:markov.by.s80.kappa|.2f}} | {{examples:markov.by.s80.size|.4f}} | {{examples:markov.by.s80.limit|.4f}} | {{examples:markov.by.s80.corrected|.4f}} |
| 0.9 | 0.8 | {{examples:markov.by.s90.kappa|.2f}} | {{examples:markov.by.s90.size|.4f}} | {{examples:markov.by.s90.limit|.4f}} | {{examples:markov.by.s90.corrected|.4f}} |
| 0.95 | 0.9 | {{examples:markov.by.s95.kappa|.2f}} | {{examples:markov.by.s95.size|.4f}} | {{examples:markov.by.s95.limit|.4f}} | {{examples:markov.by.s95.corrected|.4f}} |

Половину пар действительно независимых рядов при $\lambda=0.9$ критерий объявляет «связанными». Формула $X^2=n\hat\varphi^2$ совпала с `chi2_contingency` до {{examples:markov.scipy_diff|sci}}. Поправка $X^2/\hat\kappa$ возвращает размер к 0.05 во всех строках.

*Хаотическая орбита.* Орбита логистического отображения $x_{t+1}=4x_t(1-x_t)$ имеет инвариантную плотность $1/(\pi\sqrt{x(1-x)})$ (закон арксинуса). Гистограмма орбиты из {{examples:logistic.n|grp}} точек ей прекрасно соответствует (рис. 15.9). Возьмём $k={{examples:logistic.k}}$ равновероятных относительно этого закона ячеек и проверим согласие $\chi^2$-критерием. Орбиты точные: $x_t=\sin^2(\pi\theta_t)$, где $\theta_t$ получается сдвигом двоичных цифр случайного начального числа. Номер ячейки, вычисленный по $x_t$ в двойной точности, совпал с номером, вычисленным по двоичным цифрам, во всех случаях (расхождений: {{examples:logistic.mismatch}}); рекурсия выполнена с точностью {{examples:logistic.rec_err|sci}}.

Номер ячейки в момент $t$ — функция четырёх соседних двоичных цифр, поэтому соседние ячейки зависимы. Ту же технику, что в Утв. 15.13, можно провести точно. Асимптотическая ковариация частот считается перебором двоичных слов, и по Лемме 15.7 $X^2$ сходится к $\sum\lambda_iZ_i^2$ с собственными числами {{examples:logistic.eig.0|.0f}}, {{examples:logistic.eig.1|.0f}}, {{examples:logistic.eig.2|.0f}}, {{examples:logistic.eig.3|.0f}} вместо семи единиц. Среднее то же — 7, но хвост тяжелее: предельный размер {{examples:logistic.limit_size|.4f}} (формула Имхофа). По {{examples:logistic.M|grp}} орбитам размер критерия для подряд идущих точек {{examples:logistic.cons_size|.4f}} (SE {{examples:logistic.cons_size_se|.4f}}). Отклонение от предела — {{examples:logistic.cons_dev_in_se|.1f}} SE. Для каждой 4-й точки, где ячейки независимы, размер {{examples:logistic.thin_mc.p_hat|.4f}}, а равномерность p-value подтверждается критерием Колмогорова–Смирнова (p = {{examples:logistic.ks_thin|.2f}}; для подряд идущих — {{examples:logistic.ks_cons|sci}}). Детерминированный хаос выглядит как идеальная выборка из инвариантного закона, но *не является* н.о.р. выборкой. Критерии, рассчитанные на независимость, это обнаруживают — в данном случае ложной «несогласованностью».

![](figures/fig09_timeseries_chaos.png)

*Рис. 15.9.* Слева — размер $\chi^2$-критерия независимости для двух независимых двухсостоянийных цепей Маркова ($n={{examples:markov.n}}$; точки — Монте-Карло, кривая — предел Утв. 15.13, квадраты — после поправки $X^2/\hat\kappa$). В центре — гистограмма одной орбиты логистического отображения ($r=4$, {{examples:logistic.n|grp}} точек) и закон арксинуса. Справа — p-value $\chi^2$-критерия согласия ($k={{examples:logistic.k}}$ ячеек) для подряд идущих точек и для каждой 4-й точки, {{examples:logistic.M|grp}} орбит (`check_15_examples.py`).

## Пример 15.4 (ML): сравнение классификаторов

*Одна тестовая выборка — критерий Макнемара.* Два классификатора проверены на одних и тех же $n={{examples:mcnemar.n}}$ примерах: $A$ верен на {{examples:mcnemar.ex_table.a}}+{{examples:mcnemar.ex_table.b}} примерах, $B$ — на {{examples:mcnemar.ex_table.a}}+{{examples:mcnemar.ex_table.c}}; оба ошиблись на {{examples:mcnemar.ex_table.d}}. Точности {{examples:mcnemar.ex_table.acc_A|.3f}} и {{examples:mcnemar.ex_table.acc_B|.3f}}. Макнемар: $(20-9)^2/29={{examples:mcnemar.ex_table.stat|.3f}}$, p = {{examples:mcnemar.ex_table.p_chi2|.4f}} (точный биномиальный — {{examples:mcnemar.ex_table.p_exact|.4f}}). Непарный критерий двух долей на тех же числах: $z^2={{examples:mcnemar.ex_table.naive_z2|.3f}}$, p = {{examples:mcnemar.ex_table.naive_p|.3f}}. Совпадение с `statsmodels` `mcnemar`: {{examples:mcnemar.statsmodels_diff|sci}}.

Чтобы получить общую картину, переберём *все* мультиномиальные исходы при $n={{examples:mcnemar.n}}$. При $H_0$ точности обоих классификаторов равны 0.8, а расходятся они на 10% примеров. При альтернативе точности {{examples:mcnemar.acc_A1|.2f}} и {{examples:mcnemar.acc_B1|.2f}}:

**Табл. 15.13. Сравнение классификаторов: размер и мощность (точно), повторные разбиения (Монте-Карло)** (`check_15_examples.py`).

| Критерий | размер | мощность |
|---|---|---|
| Макнемар, $\chi^2_1$ | {{examples:mcnemar.size.mcnemar_chi2|.4f}} | {{examples:mcnemar.power.mcnemar_chi2|.4f}} |
| Макнемар, точный биномиальный | {{examples:mcnemar.size.mcnemar_exact|.4f}} | {{examples:mcnemar.power.mcnemar_exact|.4f}} |
| непарный $\chi^2$ двух долей | {{examples:mcnemar.size.naive_chi2|.5f}} (предел Утв. 15.15: {{examples:mcnemar.naive_limit|.5f}}) | {{examples:mcnemar.power.naive_chi2|.4f}} |
| парный $t$ по {{examples:resampling.J}} случайным разбиениям | {{examples:resampling.naive_split_size|.4f}} | — |
| то же с поправкой Надо–Бенжио | {{examples:resampling.nb_size|.4f}} | — |
| парный $t$ по {{examples:resampling.K}} фолдам кросс-валидации | {{examples:resampling.cv_size|.4f}} | — |

Непарный критерий завышает дисперсию разности в {{examples:mcnemar.var_ratio|.1f}} раза ($2p(1-p)/(\pi_b+\pi_c)$). Поэтому его размер ничтожен, а мощность падает в десять раз. Точная мощность Макнемара сверена с Монте-Карло ({{examples:mcnemar.power_mc.p_hat|.4f}} против {{examples:mcnemar.power_mc.p_true|.4f}}).

*Повторные разбиения.* Частая практика: $J$ раз случайно разбить данные на обучение и тест, посчитать разность ошибок двух моделей и применить парный $t$-критерий к $J$ разностям. Модель: $n={{examples:resampling.n}}$ объектов, два признака, одинаково информативных и условно независимых; классификатор $A$ — пороговое правило по первому признаку, $B$ — по второму. По симметрии ожидаемые ошибки равны, и $H_0$ верна; средняя разность по {{examples:resampling.reps|grp}} наборам данных {{examples:resampling.mean_d|.5f}} (SE {{examples:resampling.mean_d_se|.5f}}). Разности по разным разбиениям *одного* набора данных положительно коррелированы: обучающие выборки перекрываются на 90%, а набор данных общий. Средняя корреляция, оценённая по наборам данных, — {{examples:resampling.corr_splits|.3f}}. Поэтому $s/\sqrt J$ недооценивает разброс. Наивный критерий отвергает верную $H_0$ в {{examples:resampling.naive_split_size|pct}} случаев. Поправка Надо и Бенжио (2003) заменяет множитель $1/J$ в дисперсии на $1/J+n_{\text{test}}/n_{\text{train}}$ (здесь стандартная ошибка растёт в {{examples:resampling.nb_factor|.2f}} раза) и возвращает размер к {{examples:resampling.nb_size|.3f}}. Эта поправка эвристическая; мы проверили её только в этой модели. Парный $t$ по 10 фолдам кросс-валидации (тестовые части не пересекаются) здесь даёт {{examples:resampling.cv_size|.3f}} — близко к номиналу, но в общем случае гарантий у него нет: обучающие выборки фолдов перекрываются (гл. 32).

![](figures/fig10_ml.png)

*Рис. 15.10.* Слева — точные размер и мощность критерия Макнемара (две версии) и непарного $\chi^2$ двух долей при сравнении двух классификаторов на одной тестовой выборке ($n={{examples:mcnemar.n}}$; полный перебор исходов). Справа — гистограммы $t$-статистик при верной $H_0$ для наивного парного $t$-критерия по {{examples:resampling.J}} случайным разбиениям и для критерия с поправкой Надо–Бенжио ({{examples:resampling.reps|grp}} наборов данных); пунктир — плотность $t_{14}$ (`check_15_examples.py`).

# 15.7 Типичные ошибки

1. **Непарный критерий для парных данных.** Сон Стьюдента: p = {{examples:sleep.p_welch|.3f}} вместо {{examples:sleep.p_paired|.4f}}. Два классификатора на одной тестовой выборке: мощность {{examples:mcnemar.power.naive_chi2|.3f}} вместо {{examples:mcnemar.power.mcnemar_chi2|.3f}}. При отрицательной корреляции пар — превышение уровня ({{theory:paired.by.r0.unpaired_size|.3f}}).
2. **«Дисперсии равны, раз $F$-критерий не отверг».** Отсутствие отвержения ничего не доказывает (гл. 14), а сам $F$-критерий при эксцессе 6 имеет размер около {{theory:variance.fb_by.exp.f_size|.2f}}. Двухэтапная процедура «$F$, потом выбор $t$» не имеет гарантированного уровня. Используйте Уэлча сразу.
3. **$t$ с объединённой дисперсией при неравных группах.** Размер до {{theory:behrens_fisher.by.n5_20_r4.pooled|.2f}} или до {{theory:behrens_fisher.by.n40_10_r4.pooled|.4f}} (табл. 15.2).
4. **«Данные ненормальны — $t$-критерий нельзя».** Для двустороннего критерия при умеренной асимметрии и $n\ge50$ ошибка мала (табл. 15.1); для $\chi^2$-критериев частот нормальность вообще не нужна. Опасны сильная асимметрия, малые $n$, односторонние альтернативы и неравные группы.
5. **«При $E_j<5$ $\chi^2$ запрещён».** Для $X^2$ Пирсона правило излишне строгое (табл. 15.4); опаснее $G$. При сомнениях используйте точный мультиномиальный критерий или критерий Фишера.
6. **Неверные степени свободы при оценённых параметрах.** $k-1-d$ — только для оценок по частотам. При ОМП по сырым данным предел лежит между $\chi^2_{k-1-d}$ и $\chi^2_{k-1}$ (Th. 15.9).
7. **$\chi^2$ для зависимых наблюдений.** Временные ряды, повторные измерения одного объекта, несколько ответов одного респондента в одной таблице. Независимые цепи при $\lambda=0.8$ «связаны» в {{examples:markov.by.s90.size|pct}} случаев.
8. **$\chi^2$ на процентах или долях вместо частот.** Статистика масштабируется с $n$: $X^2$ по процентам равен $X^2\cdot100/n$ и бессмысленен.
9. **Преобразование меняет гипотезу.** $t$ на $\log(1+x)$ отверг в {{examples:revenue.three.log_reject|pct}} случаев при равных средних выручки.
10. **Парный $t$ по повторным разбиениям или фолдам в ML.** Разности зависимы, размер до {{examples:resampling.naive_split_size|.2f}}. Нужны поправка (Надо–Бенжио), Макнемар на одном тесте или независимые тестовые выборки.

# 15.8 Задачи

**Вычислительные (с ответами; проверка — `check_15_problems.py`).**

**З1.** Сопротивление восьми резисторов с номиналом 100 Ом: 101.2, 99.8, 100.9, 101.5, 100.3, 101.1, 100.7, 99.9. Проверьте $H_0:\mu=100$ на уровне 0.05 и постройте 95%-интервал. *Ответ.* $\bar x={{problems:z1.mean|.4f}}$, $s={{problems:z1.sd|.4f}}$, $T={{problems:z1.t|.3f}}$, p = {{problems:z1.p|.4f}}; интервал $[{{problems:z1.ci.0|.3f}},\ {{problems:z1.ci.1|.3f}}]$ не содержит 100.

**З2.** Две группы: $n_1=12$, $\bar x_1=24.3$, $s_1=2.1$; $n_2=30$, $\bar x_2=22.8$, $s_2=4.8$. Сравните средние критерием Уэлча и критерием с объединённой дисперсией. Какой из них здесь уместен? *Ответ.* Уэлч: $T_W={{problems:z2.t_welch|.3f}}$, $\hat\nu={{problems:z2.df|.2f}}$, p = {{problems:z2.p_welch|.4f}}. Объединённый: $T_p={{problems:z2.t_pooled|.3f}}$, p = {{problems:z2.p_pooled|.4f}}. Меньшая группа имеет меньшую дисперсию, поэтому объединённый критерий консервативен (Утв. 15.3); уместен Уэлч.

**З3.** Кубик бросили 120 раз: 15, 22, 18, 30, 14, 21. Честен ли он? *Ответ.* $X^2={{problems:z3.x2|.2f}}$ при 5 степенях свободы, p = {{problems:z3.p|.4f}}; $G={{problems:z3.g|.3f}}$, p = {{problems:z3.p_g|.4f}}. На уровне 0.05 нечестность не доказана (критическое значение {{problems:z3.crit|.3f}}).

**З4.** Таблица «тариф (3 вида) × отток (да/нет)»: $\begin{pmatrix}30&45&25\\20&25&55\end{pmatrix}$. Проверьте независимость, найдите $V$ Крамера и ячейки с наибольшими стандартизованными остатками. *Ответ.* $X^2={{problems:z4.x2|.3f}}$, 2 степени свободы, p = {{problems:z4.p|sci}}; $V={{problems:z4.cramer_v|.3f}}$; наибольшие по модулю остатки $\pm{{problems:z4.resid.0.2|.2f}}$ — в третьем столбце.

**З5.** На одном тесте классификатор $A$ прав там, где $B$ ошибся, в 15 случаях, а $B$ прав там, где ошибся $A$, — в 5. Различаются ли их точности? *Ответ.* Макнемар: {{problems:z5.stat|.1f}}, p = {{problems:z5.p_chi2|.4f}}; точный биномиальный — p = {{problems:z5.p_exact|.4f}}.

**З6.** (a) Сколько наблюдений нужно $\chi^2$-критерию согласия с $k=4$ ячейками, чтобы обнаружить эффект $w=0.3$ с мощностью 0.8 на уровне 0.05? (b) Каков предельный размер критерия с объединённой дисперсией при $n_1=10$, $n_2=40$, $\sigma_1/\sigma_2=3$? *Ответ.* (a) $n={{problems:z6.n}}$ (точное решение {{problems:z6.n_real|.2f}}; мощность при $n={{problems:z6.n}}$ равна {{problems:z6.power_n|.4f}}; совпадает со `statsmodels`). (b) $\tau={{problems:z6.tau|.3f}}$, размер $\to{{problems:z6.size_limit|.3f}}$.

**Концептуальные (с указаниями).**

**К1.** Почему при $n_1=n_2$ критерий с объединённой дисперсией почти не страдает от неравенства дисперсий? *Указание:* Утв. 15.3, $\lambda_1=\lambda_2$; табл. 15.2, строки $n_1=n_2=10$.

**К2.** Объясните, почему у одновыборочного $t$-критерия при экспоненциальных данных левый хвост тяжелее правого, хотя сами данные скошены вправо. *Указание:* связь $\bar X$ и $s$ при асимметрии; Th. 15.2(c).

**К3.** Почему условие $\sum_jp_j=1$ «съедает» одну степень свободы, а каждый параметр, оценённый по частотам, — ещё одну? Дайте геометрический ответ. *Указание:* доказательство Th. 15.8 и 15.9(a): проекторы.

**К4.** Критерий Фишера точен. Почему его размер при $n=20$ равен всего около 0.025, и чем за это приходится платить? *Указание:* дискретность условного закона; табл. 15.6.

**К5.** Почему критерий Брауна–Форсайта робастен, а $F$-критерий нет, хотя оба сравнивают разброс? *Указание:* Утв. 15.14 и Th. 15.2: средние модулей против средних квадратов.

**Продвинутые (без ответов).**

**П1.** Покажите, что при $n_1=n_2$ статистики $T_p$ и $T_W$ совпадают, и выведите из Утв. 15.4(b), что критерий с объединённой дисперсией отвергает $H_0$ всякий раз, когда её отвергает Уэлч. Найдите предел размера критерия с объединённой дисперсией при нормальных данных и $\sigma_1/\sigma_2\to\infty$ (подсказка: закон $T_p$ стремится к $t_{n_1-1}$, а критическое значение берётся из $t_{2n_1-2}$). Сверьте с квадратурой из `check_15_theory.py`.

**П2.** Для двух независимых стационарных AR(1)-рядов с коэффициентами $\phi_X,\phi_Y$ найдите предел размера $t$-критерия для коэффициента корреляции (ложная корреляция) и сравните с Утв. 15.13.

**П3 (мини-проект).** Реализуйте точный размер $G$-критерия независимости для таблиц $2\times3$ при малых $n$ (перебор двух мультиномиальных выборок) и сравните его с $X^2$ и с правилом «$E\ge5$».

# 15.9 Вопросы для самопроверки

1. Какое условие Th. 15.1(b) отсутствует у критерия Уэлча, и чем за это приходится платить?
2. Почему у критерия Уэлча степени свободы дробные и случайные?
3. Когда критерий с объединённой дисперсией консервативен, а когда превышает уровень?
4. Почему двусторонний $t$-критерий робастнее одностороннего к асимметрии данных?
5. Как записать критерий Пирсона через проекторы, и откуда в нём $k-1$ степень свободы?
6. Чем отличаются ОМП по сгруппированным и по сырым данным в критерии согласия, и почему это важно?
7. Почему $X^2$ в таблице $2\times2$ совпадает с квадратом $z$-статистики двух долей?
8. Что такое критерий Макнемара, и почему для двух классификаторов на одном тесте нельзя сравнивать доли верных ответов «как независимые»?
9. Почему $\chi^2$-критерий для дисперсии остаётся неверным при сколь угодно большом $n$, а $t$-критерий для среднего — нет?
10. Почему $\chi^2$-критерий независимости находит «связь» между двумя независимыми временными рядами?

# 15.10 Что дальше

- **Гл. 16** — критерии Колмогорова–Смирнова и Шапиро–Уилка: проверка согласия без группировки данных (обходит проблему Чернова–Лемана для нормальности).
- **Гл. 17** — бутстреп: интервалы и p-value для асимметричных метрик (выручка, пример 15.2) и для статистик без формул.
- **Гл. 18** — ANOVA: сравнение многих средних, $F$-критерий для средних (робастный, в отличие от $F$ для дисперсий) и вариант Уэлча.
- **Гл. 20–21** — автокорреляция и критерий Льюнга–Бокса: как измерить зависимость, ломающую критерии этой главы.
- **Гл. 27** — цепи Маркова: ЦПТ, использованная в Утв. 15.13.
- **Гл. 32** — кросс-валидация: корректное сравнение моделей.

# Приложение: воспроизводимость

**Табл. 15.14. Сводка проверок главы** (собирается `render_chapter.py` из `results/*.json`).

| Показатель | Значение |
|---|---|
| точные законы $t$, сверка со `scipy`, робастность $t$, Беренс–Фишер (квадратура), парные данные, теорема Пирсона, точный перебор мультиномиальных исходов, Чернов–Леман, таблицы сопряжённости, $X^2$ против $G$, дисперсии, мощность (`check_15_theory.py`) | {{theory:n_checked}}, нарушений {{theory:n_violations}} |
| примеры: сон, Мендель, SRM, выручка, цепи Маркова, хаос, Макнемар, повторные разбиения (`check_15_examples.py`) | {{examples:n_checked}}, нарушений {{examples:n_violations}} |
| ответы к задачам (`check_15_problems.py`) | {{problems:n_checked}}, нарушений {{problems:n_violations}} |
| сверки «частота против точной вероятности» (MC) | {{summary:n_mc_checks}} |
| из них точное значение вне 95% CI | {{summary:n_not_covered}} (ожидаемо ≈ {{summary:expected_not_covered|.1f}}; $p$ избытка {{summary:pvalue_excess_misses|.2f}}) |
| $z$-сверки средних | {{summary:n_z_checks}}, из них $\lvert z\rvert>1.96$: {{summary:n_z_outside}} |
| максимальный $\lvert z\rvert$ среди MC-сверок | {{summary:max_abs_z|.2f}} |

Все сверки с их значениями перечислены в `results/summary.json`. Сиды не подбирались. Сравнения с *асимптотическими* значениями (пределы Утв. 15.3, 15.13, 15.14, Th. 15.9, хаотическая орбита) в число MC-сверок не входят: при конечном $n$ точное значение неизвестно, и такие числа в тексте приводятся с SE.
