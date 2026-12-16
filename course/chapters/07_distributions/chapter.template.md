---
title: "Глава 7. Основные распределения"
subtitle: "Равномерное, биномиальное, Пуассона, экспоненциальное — и отдельно нормальное: почему оно всюду и как проверять нормальность"
lang: ru
---

> **Как читать эту главу.** Как и в гл. 1–6, каждое число в тексте, таблицах и подписях получено скриптом из `scripts/` и подставлено автоматически: `scripts/render_chapter.py` берёт значения из `results/*.json`. Формулы для дискретных распределений проверены точной арифметикой (`fractions.Fraction`), для непрерывных — численным интегрированием и сверкой с `scipy.stats`. Свойства распределений проверены выборками объёма $10^6$: критерий Колмогорова для непрерывных, $\chi^2$ для дискретных, $z$-статистики для моментов. Теоремы, приведённые без доказательства, помечены явно.

# 7.1 Цели обучения и пререквизиты

После этой главы вы сможете:

- уверенно работать с пятью базовыми семействами (равномерное, биномиальное, Пуассона, экспоненциальное, нормальное): носитель, параметры, функция вероятности или плотность, моменты, оценки максимального правдоподобия и типичные модельные ситуации;
- выводить моменты и распределения сумм этих величин и знать, какие семейства замкнуты относительно сложения;
- объяснять, откуда берутся пуассоновское и экспоненциальное распределения (редкие события, пуассоновский поток, отсутствие памяти) и оценивать точность пуассоновского приближения (граница Ле Кама);
- доказывать локальную теорему Муавра–Лапласа и объяснять, почему нормальное распределение возникает «всюду» — и где оно не возникает;
- проверять нормальность данных: QQ-график, критерии Шапиро–Уилка, Д'Агостино, Жарка–Бера, Андерсона–Дарлинга, Лиллиефорса; знать их размер, мощность и ловушки (оценённые параметры, огромные выборки);
- избегать практических ловушек: параметризация в `scipy`/`numpy`, парадокс ожидания автобуса, правило $3\sigma$ на ненормальных данных, ошибки округления в хаотических моделях.

**Пререквизиты:** гл. 3 — биномиальные коэффициенты, бином Ньютона, тождество Вандермонда; гл. 4 — CDF, плотность, метод обратной функции (Th. 4.4), плотность функции от СВ (Th. 4.8), инвариантная мера логистического отображения (Утв. 4.12); гл. 5 — математическое ожидание, дисперсия, асимметрия и эксцесс, неравенство Чебышёва, аддитивность кумулянтов (Th. 5.9); гл. 6 — квантили.

# 7.2 Мотивация

Пять распределений этой главы — «таблица умножения» теории вероятностей. У каждого есть механизм происхождения, и поэтому оно появляется в задачах само.

- **Равномерное** — «ничего не знаю, кроме границ» и сырьё для моделирования: любое распределение получается из $U(0,1)$ методом обратной функции (гл. 4).
- **Биномиальное** — число успехов в $n$ независимых испытаниях: конверсии в A/B-тесте, брак в партии, шарики доски Гальтона.
- **Пуассоновское** — число редких независимых событий: звонки, отказы, мутации, клики. Знаменитый пример — гибель кавалеристов от удара копытом (пример 7.2).
- **Экспоненциальное** — время ожидания при постоянной интенсивности: распад атома, время до звонка, время до следующего автобуса. Единственное непрерывное распределение без памяти.
- **Нормальное** — предел сумм и средних (ЦПТ). Именно поэтому на нём построены доверительные интервалы, $t$-критерий, МНК, фильтр Калмана, правило $3\sigma$.

У нормального распределения две стороны. Оно действительно возникает «всюду», где величина — сумма многих малых независимых вкладов. Но реальные данные часто ненормальны: доходы, время ответа, доходности активов. Тогда методы, предполагающие нормальность, ошибаются систематически, причём часто в опасную сторону (хвосты). Поэтому половина главы о нормальном распределении посвящена тому, *почему* оно появляется и *как проверить*, появилось ли оно в ваших данных.

# 7.3 Определения

> **Определение 7.1 (равномерное распределение).** *Дискретное равномерное* на $\{1,\dots,m\}$: $P(X=k)=1/m$. *Непрерывное равномерное* $U(a,b)$, $a<b$: плотность $f(x)=\frac1{b-a}$ при $x\in[a,b]$ и $0$ вне; $F(x)=\frac{x-a}{b-a}$ на $[a,b]$.

> **Определение 7.2 (Бернулли и биномиальное).** $I\sim\mathrm{Bern}(p)$, $p\in[0,1]$, если $P(I=1)=p$, $P(I=0)=q=1-p$. $X\sim\mathrm{Bin}(n,p)$, если
> $$P(X=k)=\binom nk p^k q^{\,n-k},\qquad k=0,1,\dots,n .$$
> Число успехов $\sum_{i=1}^nI_i$ в $n$ независимых испытаниях Бернулли имеет распределение $\mathrm{Bin}(n,p)$: событие «успехи ровно в испытаниях из множества $A$, $\lvert A\rvert=k$» имеет вероятность $p^kq^{n-k}$, и таких множеств $\binom nk$.

> **Определение 7.3 (распределение Пуассона).** $X\sim\mathrm{Pois}(\lambda)$, $\lambda>0$, если $P(X=k)=e^{-\lambda}\lambda^k/k!$, $k=0,1,2,\dots$ (сумма равна 1 по ряду Тейлора для $e^\lambda$).

> **Определение 7.4 (экспоненциальное распределение).** $X\sim\mathrm{Exp}(\lambda)$, $\lambda>0$ (интенсивность), если $f(x)=\lambda e^{-\lambda x}$ при $x\ge0$; $F(x)=1-e^{-\lambda x}$, $P(X>x)=e^{-\lambda x}$. Среднее $1/\lambda$ называют *масштабом* (scale).

> **Определение 7.5 (нормальное распределение).** *Стандартное нормальное* $Z\sim N(0,1)$ имеет плотность $\varphi(z)=\frac1{\sqrt{2\pi}}e^{-z^2/2}$ и CDF $\Phi(z)=\int_{-\infty}^z\varphi$. Для $\mu\in\mathbb R$, $\sigma>0$ величина $X=\mu+\sigma Z\sim N(\mu,\sigma^2)$ имеет плотность (Th. 4.8)
> $$f(x)=\frac1{\sigma\sqrt{2\pi}}\exp\Bigl(-\frac{(x-\mu)^2}{2\sigma^2}\Bigr),\qquad F(x)=\Phi\Bigl(\frac{x-\mu}\sigma\Bigr).$$

> **Определение 7.6 (гамма-распределение с целым параметром формы).** $X\sim\mathrm{Gamma}(n,\lambda)$, $n\in\mathbb N$, если $f(x)=\lambda^nx^{n-1}e^{-\lambda x}/(n-1)!$ при $x>0$. При $n=1$ это $\mathrm{Exp}(\lambda)$.

> **Определение 7.7 (пуассоновский поток).** Пусть $E_1,E_2,\dots$ независимы, $E_i\sim\mathrm{Exp}(\lambda)$; $S_n=E_1+\dots+E_n$ — моменты событий. *Пуассоновский поток* интенсивности $\lambda$ — считающий процесс $N(t)=\#\{n\ge1:S_n\le t\}$, $t\ge0$.

> **Определение 7.8 (расстояние по вариации).** Для распределений $P,Q$ на $\mathbb Z_{\ge0}$ с функциями вероятности $p_k,q_k$
> $$d_{TV}(P,Q)=\sup_{A}\lvert P(A)-Q(A)\rvert=\tfrac12\sum_k\lvert p_k-q_k\rvert .$$
> Равенство: супремум достигается на $A^*=\{k:p_k>q_k\}$ (добавление в $A$ точки с $p_k\le q_k$ или удаление точки с $p_k>q_k$ не увеличивает $P(A)-Q(A)$; для $Q(A)-P(A)$ симметрично), и $P(A^*)-Q(A^*)=\frac12\sum_k\lvert p_k-q_k\rvert$, потому что $\sum_k(p_k-q_k)=0$.

> **Определение 7.9 (QQ-график).** Для выборки $x_1,\dots,x_n$ с порядковыми статистиками $x_{(i)}$ *нормальный QQ-график* — точки $\bigl(\Phi^{-1}(p_i),\,x_{(i)}\bigr)$, где $p_i=(i-3/8)/(n+1/4)$ (позиции Блома). Если $X\sim N(\mu,\sigma^2)$, то точки лежат около прямой $x=\mu+\sigma z$: выборочные квантили сравниваются с теоретическими (гл. 6).

![](figures/fig01_families.png)

*Рис. 7.1.* Пять семейств главы: формула плотности или функции вероятности (красное) и выборка объёма $10^6$ (синее), в заголовке — $p$-value KS или $\chi^2$. Справа внизу: $\mathrm{Bin}(n,3.5/n)$ сходится к $\mathrm{Pois}(3.5)$ (Th. 7.9). Данные: `check_07_families.py` (`data/families_hist.npz`).

# 7.4 Теоремы и утверждения

## Нормировка и моменты

> **Теорема 7.1 (гауссов интеграл).** $\displaystyle\int_{-\infty}^{\infty}e^{-x^2/2}\,dx=\sqrt{2\pi}$. Следовательно, $\varphi$ — плотность, и $N(\mu,\sigma^2)$ корректно определено.

*Доказательство.* Пусть $I=\int e^{-x^2/2}dx$ (интеграл сходится: $e^{-x^2/2}\le e^{1/2-\lvert x\rvert}$). Подынтегральная функция неотрицательна, поэтому по теореме Тонелли
$$I^2=\iint_{\mathbb R^2}e^{-(x^2+y^2)/2}\,dx\,dy=\int_0^{2\pi}\!\!\int_0^\infty e^{-r^2/2}\,r\,dr\,d\theta=2\pi\Bigl[-e^{-r^2/2}\Bigr]_0^\infty=2\pi$$
(замена на полярные координаты, якобиан $r$). Так как $I>0$, $I=\sqrt{2\pi}$. $\blacksquare$

Численно (`check_07_normal.py`): одномерный интеграл равен {{normal:gauss_integral.I1|.15f}}, $\sqrt{2\pi}={{normal:gauss_integral.sqrt2pi|.15f}}$; двойной интеграл в полярных координатах совпадает с $2\pi$ до $10^{-10}$.

> **Теорема 7.2 (лемма Стейна).** Пусть $Z\sim N(0,1)$, $g$ абсолютно непрерывна и $\mathbb E\lvert g'(Z)\rvert<\infty$. Тогда $\mathbb E\lvert Zg(Z)\rvert<\infty$ и
> $$\mathbb E\,[Z\,g(Z)]=\mathbb E\,[g'(Z)] .$$

*Доказательство.* Из $\varphi'(t)=-t\varphi(t)$ получаем $\varphi(z)=\int_z^\infty t\varphi(t)\,dt$ при $z\ge0$ и $\varphi(z)=-\int_{-\infty}^z t\varphi(t)\,dt$ при $z\le0$. Тогда
$$\int_0^\infty g'(z)\varphi(z)\,dz=\int_0^\infty g'(z)\int_z^\infty t\varphi(t)\,dt\,dz=\int_0^\infty t\varphi(t)\int_0^t g'(z)\,dz\,dt$$
$$=\int_0^\infty t\varphi(t)\bigl(g(t)-g(0)\bigr)dt .$$
Перестановка законна по теореме Фубини: интеграл модуля равен $\int_0^\infty\lvert g'(z)\rvert\varphi(z)\,dz<\infty$. Так же
$$\int_{-\infty}^0g'(z)\varphi(z)\,dz=-\int_{-\infty}^0t\varphi(t)\int_t^0g'(z)\,dz\,dt=\int_{-\infty}^0t\varphi(t)\bigl(g(t)-g(0)\bigr)dt .$$
Складывая: $\mathbb E\,g'(Z)=\mathbb E\,[Z(g(Z)-g(0))]$. Интегрируемость $Z(g(Z)-g(0))$ дают те же оценки, а $\mathbb E\lvert Z\rvert<\infty$, поэтому $\mathbb E\lvert Zg(Z)\rvert<\infty$ и $\mathbb E\,g'(Z)=\mathbb E\,[Zg(Z)]-g(0)\,\mathbb EZ=\mathbb E\,[Zg(Z)]$. $\blacksquare$

> **Следствие 7.1 (моменты нормального закона).** $\mathbb EZ^{2m}=(2m-1)!!=1\cdot3\cdots(2m-1)$, нечётные моменты равны нулю. В частности, $\mathbb EZ=0$, $\operatorname{Var}Z=1$, $\gamma_1=0$, $\mathbb EZ^4=3$, эксцесс $\gamma_2=0$. Для $X=\mu+\sigma Z$: $\mathbb EX=\mu$, $\operatorname{Var}X=\sigma^2$.

*Доказательство.* Все моменты конечны: $\lvert z\rvert^k\varphi(z)\le C_ke^{-z^2/4}$. Применяем Th. 7.2 к $g(z)=z^{k-1}$: $\mathbb EZ^k=(k-1)\,\mathbb EZ^{k-2}$. Начальные значения: $\mathbb EZ^0=1$; $\mathbb EZ=0$ по симметрии $\varphi$. Индукция даёт обе формулы. Для $X$ — линейность ожидания и $\operatorname{Var}(\mu+\sigma Z)=\sigma^2\operatorname{Var}Z$ (Th. 5.4). $\blacksquare$

Проверка (`check_07_normal.py`): тождество Стейна для шести функций ($\sin z$, $z^3$, $\operatorname{th}z$, $\lvert z\rvert$, $e^{z/2}$, $z^2$) выполняется до $10^{-9}$. Моменты $\mathbb EZ^k$, $k\le12$, совпадают с $(k-1)!!$; например, $\mathbb EZ^{12}$ численно {{normal:moments.12.numeric|.6f}}, а $11!!={{normal:moments.12.formula}}$.

> **Теорема 7.3 (моменты пяти семейств).** Сводка — в табл. 7.6 (раздел 7.5):
>
> - **(a)** $\mathrm{Bin}(n,p)$: $\mathbb EX=np$, $\operatorname{Var}X=npq$, $\gamma_1=\dfrac{q-p}{\sqrt{npq}}$, $\gamma_2=\dfrac{1-6pq}{npq}$;
> - **(b)** $\mathrm{Pois}(\lambda)$: факториальные моменты $\mathbb E\,X(X-1)\cdots(X-r+1)=\lambda^r$; $\mathbb EX=\operatorname{Var}X=\lambda$, $\gamma_1=\lambda^{-1/2}$, $\gamma_2=\lambda^{-1}$;
> - **(c)** $\mathrm{Exp}(\lambda)$: $\mathbb EX^k=k!/\lambda^k$; $\mathbb EX=1/\lambda$, $\operatorname{Var}X=1/\lambda^2$, $\gamma_1=2$, $\gamma_2=6$;
> - **(d)** $U(a,b)$: $\mathbb EX=\frac{a+b}2$, $\operatorname{Var}X=\frac{(b-a)^2}{12}$, $\gamma_1=0$, $\gamma_2=-\frac65$;
> - **(e)** $N(\mu,\sigma^2)$: Следствие 7.1.

*Доказательство.* **(a)** $X=\sum_{i=1}^nI_i$ с независимыми $I_i\sim\mathrm{Bern}(p)$ (Опр. 7.2). У одного индикатора $\mathbb EI=p$, $\kappa_2=pq$, $\kappa_3=\mathbb E(I-p)^3=pq^3-qp^3=pq(q-p)$, $\kappa_4=\mathbb E(I-p)^4-3(pq)^2=pq(q^3+p^3)-3p^2q^2=pq(1-6pq)$, поскольку $p^3+q^3=1-3pq$. Кумулянты независимых слагаемых складываются (Th. 5.9), поэтому $\kappa_j(X)=n\kappa_j(I)$, $\gamma_1=\kappa_3/\kappa_2^{3/2}$, $\gamma_2=\kappa_4/\kappa_2^2$.

**(b)** $\mathbb E\,X^{\underline r}=\sum_{k\ge r}\frac{k!}{(k-r)!}e^{-\lambda}\frac{\lambda^k}{k!}=\lambda^r\sum_{j\ge0}e^{-\lambda}\frac{\lambda^j}{j!}=\lambda^r$. Обычные степени выражаются через убывающие: $x^2=x^{\underline2}+x$, $x^3=x^{\underline3}+3x^{\underline2}+x$, $x^4=x^{\underline4}+6x^{\underline3}+7x^{\underline2}+x$. Отсюда
$$\mathbb EX^2=\lambda^2+\lambda,\quad \mathbb EX^3=\lambda^3+3\lambda^2+\lambda,\quad \mathbb EX^4=\lambda^4+6\lambda^3+7\lambda^2+\lambda .$$
Центральные моменты: $\mu_2=\lambda$, $\mu_3=\mathbb EX^3-3\lambda\,\mathbb EX^2+2\lambda^3=\lambda$, $\mu_4=\mathbb EX^4-4\lambda\,\mathbb EX^3+6\lambda^2\,\mathbb EX^2-3\lambda^4=3\lambda^2+\lambda$. Значит, $\gamma_1=\lambda/\lambda^{3/2}$ и $\gamma_2=(3\lambda^2+\lambda)/\lambda^2-3=1/\lambda$.

**(c)** Интегрированием по частям $\mathbb EX^k=\int_0^\infty x^k\lambda e^{-\lambda x}dx=\frac k\lambda\int_0^\infty x^{k-1}\lambda e^{-\lambda x}dx=\frac k\lambda\,\mathbb EX^{k-1}$ (внеинтегральный член равен нулю), откуда $\mathbb EX^k=k!/\lambda^k$. Тогда при $\lambda=1$ (масштаб не меняет $\gamma_1,\gamma_2$): $\mu_2=2-1=1$, $\mu_3=6-3\cdot2+2=2$, $\mu_4=24-4\cdot6+6\cdot2-3=9$, то есть $\gamma_1=2$, $\gamma_2=9-3=6$.

**(d)** $Y=X-\frac{a+b}2\sim U(-h,h)$, $h=\frac{b-a}2$: $\mathbb EY^{2m+1}=0$, $\mathbb EY^2=h^2/3=(b-a)^2/12$, $\mathbb EY^4=h^4/5$, поэтому $\beta_2=\frac{h^4/5}{h^4/9}=\frac95$ и $\gamma_2=-\frac65$. $\blacksquare$

Проверки (`check_07_families.py`, точно в `Fraction`):

- распределение суммы $n\le10$ индикаторов Бернулли($3/10$) полным перебором $2^n$ последовательностей совпадает с $\mathrm{Bin}(n,3/10)$;
- нормировка, $\mathbb EX$, $\operatorname{Var}X$ и $\mu_3$ для $\mathrm{Bin}(n,p)$ при $n\le30$ и четырёх $p$ — {{families:checked.binom_exact_moments}} точных совпадений;
- моменты $U(a,b)$ для трёх отрезков точно;
- ряды Пуассона при $\lambda$ от 0.1 до 100: нормировка до $10^{-13}$, факториальные моменты до $r=5$;
- $\mathbb EX^k$ экспоненты при $k\le6$ — квадратурой.

## Суммы независимых величин

> **Теорема 7.4 (замкнутость относительно сложения).** Пусть $X$ и $Y$ независимы.
>
> - **(a)** $X\sim\mathrm{Bin}(n,p)$, $Y\sim\mathrm{Bin}(m,p)$ $\Rightarrow$ $X+Y\sim\mathrm{Bin}(n+m,p)$.
> - **(b)** $X\sim\mathrm{Pois}(\lambda_1)$, $Y\sim\mathrm{Pois}(\lambda_2)$ $\Rightarrow$ $X+Y\sim\mathrm{Pois}(\lambda_1+\lambda_2)$.
> - **(c)** $X\sim N(\mu_1,\sigma_1^2)$, $Y\sim N(\mu_2,\sigma_2^2)$ $\Rightarrow$ $X+Y\sim N(\mu_1+\mu_2,\sigma_1^2+\sigma_2^2)$.
> - **(d)** Сумма $n$ независимых $\mathrm{Exp}(\lambda)$ имеет распределение $\mathrm{Gamma}(n,\lambda)$.

*Доказательство.* **(a)** По формуле полной вероятности и независимости
$$P(X+Y=k)=\sum_j\binom nj\binom m{k-j}p^kq^{\,n+m-k}=\binom{n+m}kp^kq^{\,n+m-k}$$
по тождеству Вандермонда (гл. 3).

**(b)** Аналогично:
$$P(X+Y=k)=\sum_{j=0}^ke^{-\lambda_1}\frac{\lambda_1^j}{j!}e^{-\lambda_2}\frac{\lambda_2^{k-j}}{(k-j)!}=\frac{e^{-(\lambda_1+\lambda_2)}}{k!}\sum_{j=0}^k\binom kj\lambda_1^j\lambda_2^{k-j}=e^{-(\lambda_1+\lambda_2)}\frac{(\lambda_1+\lambda_2)^k}{k!}$$
по биному Ньютона.

**(c)** Для независимых $X,Y$ с плотностями
$$P(X+Y\le s)=\iint_{x+y\le s}f_X(x)f_Y(y)\,dx\,dy=\int_{-\infty}^s\int f_X(x)f_Y(z-x)\,dx\,dz$$
(Фубини, замена $y=z-x$), так что $f_{X+Y}(z)=\int f_X(x)f_Y(z-x)\,dx$ — свёртка. Положим $u=x-\mu_1$, $w=z-\mu_1-\mu_2$, $\sigma^2=\sigma_1^2+\sigma_2^2$, $A=\sigma^2/(\sigma_1^2\sigma_2^2)$. Прямым раскрытием скобок проверяется тождество (выделение полного квадрата)
$$\frac{u^2}{\sigma_1^2}+\frac{(w-u)^2}{\sigma_2^2}=\frac{w^2}{\sigma^2}+A\Bigl(u-\frac{\sigma_1^2}{\sigma^2}w\Bigr)^2 .$$
По Th. 7.1 $\int e^{-A(u-c)^2/2}du=\sqrt{2\pi/A}$, поэтому
$$f_{X+Y}(z)=\frac{1}{2\pi\sigma_1\sigma_2}\sqrt{\frac{2\pi\sigma_1^2\sigma_2^2}{\sigma^2}}\;e^{-w^2/(2\sigma^2)}=\frac1{\sigma\sqrt{2\pi}}e^{-w^2/(2\sigma^2)} .$$

**(d)** Индукция по $n$: при $n=1$ это определение. Пусть сумма $n$ величин имеет плотность $f_n$ из Опр. 7.6. Тогда по свёртке при $t>0$
$$f_{n+1}(t)=\int_0^t\frac{\lambda^ns^{n-1}e^{-\lambda s}}{(n-1)!}\,\lambda e^{-\lambda(t-s)}\,ds=\frac{\lambda^{n+1}e^{-\lambda t}}{(n-1)!}\int_0^ts^{n-1}ds=\frac{\lambda^{n+1}t^ne^{-\lambda t}}{n!}. \qquad\blacksquare$$

Проверка (`check_07_sums.py`):

- **(a)** свёртка биномиальных распределений точно (`Fraction`) для всех $n,m\le8$ и $p\in\{3/10,1/2\}$ — {{sums:checked.binom_conv_exact}} совпадений;
- **(b)** свёртка Пуассона — до {{sums:poisson_conv_max_rel_err|sci}};
- **(c)** свёртка нормальных плотностей квадратурой — до {{sums:normal_conv.max_rel_err|sci}}; KS для суммы $N(1,4)+N(-3,0.25)$ даёт $p={{sums:normal_conv.ks_p|.2f}}$;
- **(d)** свёртка экспонент (суммы 2, 3, 5 слагаемых) — до {{sums:gamma_sum.max_rel_err|sci}}; KS для сумм 2, 5 и 10 экспонент даёт $p={{sums:gamma_sum.ks_p.2|.2f}}$, ${{sums:gamma_sum.ks_p.5|.2f}}$ и ${{sums:gamma_sum.ks_p.10|.2f}}$.

Равномерное и экспоненциальное распределения так не замкнуты: сумма двух $U(0,1)$ треугольная, сумма экспонент — гамма. Сумма $k$ равномерных медленно приближается к нормальному закону (раздел 7.5).

**Предостережение.** Th. 7.4(c) требует независимости. «Каждая из $X,Y$ нормальна и $\operatorname{Cov}(X,Y)=0$» не гарантирует нормальности суммы. Пример: $X\sim N(0,1)$, $S=\pm1$ равновероятно и независимо от $X$, $Y=SX$. Тогда $Y\sim N(0,1)$ (KS: $p={{sums:sx_example.ks_p_Y|.2f}}$), $\operatorname{Cov}(X,Y)=\mathbb ES\,\mathbb EX^2=0$ (выборочная корреляция {{sums:sx_example.corr|.4f}}), но $P(X+Y=0)=P(S=-1)=\frac12$ (по выборке {{sums:sx_example.sum_zero.p_hat|.4f}}). Сумма имеет атом и не нормальна. Совместная нормальность — гл. 10.

## Хвосты нормального распределения

> **Теорема 7.5 (неравенства Миллса).** Для $x>0$
> $$\varphi(x)\Bigl(\frac1x-\frac1{x^3}\Bigr)<1-\Phi(x)<\frac{\varphi(x)}x .$$
> В частности, $1-\Phi(x)\sim\varphi(x)/x$ при $x\to\infty$.

*Доказательство.* Верхняя граница: при $t>x$ имеем $t/x>1$, поэтому
$$1-\Phi(x)=\int_x^\infty\varphi(t)\,dt<\int_x^\infty\frac tx\varphi(t)\,dt=\frac{\varphi(x)}x,$$
поскольку $\int_x^\infty t\varphi(t)\,dt=\bigl[-\varphi(t)\bigr]_x^\infty=\varphi(x)$. Нижняя граница: интегрируя по частям с $d(-\varphi)=t\varphi\,dt$,
$$\int_x^\infty\varphi(t)\,dt=\int_x^\infty\frac1t\cdot t\varphi(t)\,dt=\frac{\varphi(x)}x-\int_x^\infty\frac{\varphi(t)}{t^2}dt,\qquad \int_x^\infty\frac{\varphi(t)}{t^2}dt=\frac{\varphi(x)}{x^3}-3\int_x^\infty\frac{\varphi(t)}{t^4}dt<\frac{\varphi(x)}{x^3}.$$
Подставляя второе в первое, получаем нижнюю границу. Отношение границ $1-1/x^2\to1$. $\blacksquare$

Неравенства проверены в {{normal:checked.mills|grp}} точках $x\in[0.1,37]$ (`check_07_normal.py`, `scipy.special.ndtr`). Хвосты убывают как $e^{-x^2/2}$: каждая следующая «сигма» в несколько раз реже предыдущей (табл. 7.9, рис. 7.2).

![](figures/fig02_normal.png)

*Рис. 7.2.* Слева: правило 68–95–99.7. Справа: хвост $1-\Phi(x)$ в логарифмическом масштабе и границы Th. 7.5; уже при $x=3$ верхняя граница отличается от точного значения менее чем на 10%. Данные: формулы, `check_07_normal.py`.

## Отсутствие памяти и пуассоновский поток

> **Теорема 7.6 (отсутствие памяти характеризует экспоненту).** Пусть $X>0$ п.н. и $P(X>s+t\mid X>s)=P(X>t)$ для всех $s,t\ge0$ с $P(X>s)>0$. Тогда $X\sim\mathrm{Exp}(\lambda)$ при некотором $\lambda>0$. Обратно, экспонента этим свойством обладает: $e^{-\lambda(s+t)}/e^{-\lambda s}=e^{-\lambda t}$.

*Доказательство.* Пусть $G(t)=P(X>t)$: $G$ не возрастает, непрерывна справа, $G(0)=1$, $G(t)\to0$ при $t\to\infty$. Если $G(t_0)=0$ при некотором $t_0>0$, то из условия по индукции $G(t_0/2^k)^{2^k}=G(t_0)=0$, то есть $G(t_0/2^k)=0$ при всех $k$, что противоречит $G(0+)=G(0)=1$. Значит, $G>0$ всюду, и условие означает $G(s+t)=G(s)G(t)$ при всех $s,t\ge0$. Положим $a=G(1)$. Если $a=1$, то $G(n)=1$ для всех $n$, противоречие с $G\to0$; значит, $a\in(0,1)$. Из уравнения $G(1/n)^n=G(1)$, откуда $G(1/n)=a^{1/n}$ и $G(m/n)=a^{m/n}$. Для произвольного $t\ge0$ возьмём рациональные $r_k\downarrow t$: по непрерывности справа $G(t)=\lim a^{r_k}=a^t$. С $\lambda=-\ln a>0$ получаем $G(t)=e^{-\lambda t}$. $\blacksquare$

Дискретный аналог — геометрическое распределение на $\{1,2,\dots\}$: $P(X>s+t\mid X>s)=P(X>t)$ для целых $s,t$, проверено точно для трёх $p$ (`check_07_sums.py`). Для экспоненты по выборке $10^6$: $P(X>2\mid X>1)$ оценена как {{sums:exp_memoryless_mc.p_hat|.4f}} при $e^{-1}={{sums:exp_memoryless_mc.p_true|.4f}}$.

Отсутствие памяти — сильное допущение. Сравните среднюю остаточную жизнь $\mathbb E[X-s\mid X>s]=\int_s^\infty P(X>t)\,dt/P(X>s)$ у распределений с одинаковым средним 1:

**Табл. 7.1. Средняя остаточная жизнь при среднем 1** (`check_07_sums.py`, квадратура).

| Распределение | $s=0$ | $s=0.5$ | $s=1$ | $s=1.5$ | $P(X>s+1\mid X>s)$, $s=1$ | Смысл |
|---|---|---|---|---|---|---|
| $\mathrm{Exp}(1)$ | {{sums:mrl.0.0.0|.3f}} | {{sums:mrl.0.0.5|.3f}} | {{sums:mrl.0.1.0|.3f}} | {{sums:mrl.0.1.5|.3f}} | {{sums:mrl.0.P_more1_1.0|.3f}} | нет памяти |
| Вейбулл($k=2$) | {{sums:mrl.1.0.0|.3f}} | {{sums:mrl.1.0.5|.3f}} | {{sums:mrl.1.1.0|.3f}} | {{sums:mrl.1.1.5|.3f}} | {{sums:mrl.1.P_more1_1.0|.3f}} | старение (износ) |
| Вейбулл($k=0.5$) | {{sums:mrl.2.0.0|.3f}} | {{sums:mrl.2.0.5|.3f}} | {{sums:mrl.2.1.0|.3f}} | {{sums:mrl.2.1.5|.3f}} | {{sums:mrl.2.P_more1_1.0|.3f}} | «чем дольше ждём, тем дольше ждать» |
| $U(0,2)$ | {{sums:mrl.3.0.0|.3f}} | {{sums:mrl.3.0.5|.3f}} | {{sums:mrl.3.1.0|.3f}} | {{sums:mrl.3.1.5|.3f}} | {{sums:mrl.3.P_more1_1.0|.3f}} | жёсткий срок |

> **Теорема 7.7 (минимум экспонент).** Если $X_i\sim\mathrm{Exp}(\lambda_i)$, $i=1,\dots,k$, независимы и $\Lambda=\sum\lambda_i$, то $\min_iX_i\sim\mathrm{Exp}(\Lambda)$ и $P(\text{минимум достигается на }X_i)=\lambda_i/\Lambda$.

*Доказательство.* $P(\min_iX_i>t)=\prod_iP(X_i>t)=e^{-\Lambda t}$. Далее, по формуле полной вероятности по значению $X_1$ (совпадения имеют вероятность 0):
$$P\bigl(X_1<\min_{j\ne1}X_j\bigr)=\int_0^\infty\lambda_1e^{-\lambda_1t}\prod_{j\ne1}e^{-\lambda_jt}\,dt=\frac{\lambda_1}{\Lambda} .\qquad\blacksquare$$

Для $\lambda=(0.5,1,2.5)$ (`check_07_sums.py`, $10^5$ троек): KS для минимума против $\mathrm{Exp}(4)$ даёт $p={{sums:min_exp.ks_p|.2f}}$; доли «победителей» {{sums:min_exp.argmin.0.p_hat|.4f}}, {{sums:min_exp.argmin.1.p_hat|.4f}}, {{sums:min_exp.argmin.2.p_hat|.4f}} против $0.125$, $0.25$, $0.625$.

> **Теорема 7.8 (пуассоновский поток).** В пуассоновском потоке интенсивности $\lambda$ (Опр. 7.7) $N(t)\sim\mathrm{Pois}(\lambda t)$ для каждого $t>0$.

*Доказательство.* Моменты $S_n$ возрастают, поэтому $\{N(t)\ge n\}=\{S_n\le t\}$. По Th. 7.4(d) $S_n\sim\mathrm{Gamma}(n,\lambda)$. Покажем, что $P(S_n\le t)=h_n(t)$, где
$$h_n(t)=P\bigl(\mathrm{Pois}(\lambda t)\ge n\bigr)=1-\sum_{k=0}^{n-1}e^{-\lambda t}\frac{(\lambda t)^k}{k!} .$$
Обе функции равны 0 при $t=0$. Производная $h_n$ телескопически сокращается:
$$h_n'(t)=\lambda e^{-\lambda t}\Bigl[\sum_{k=0}^{n-1}\frac{(\lambda t)^k}{k!}-\sum_{k=1}^{n-1}\frac{(\lambda t)^{k-1}}{(k-1)!}\Bigr]=\frac{\lambda^nt^{n-1}e^{-\lambda t}}{(n-1)!},$$
и это плотность $\mathrm{Gamma}(n,\lambda)$. Значит, $h_n(t)=P(S_n\le t)$, и $P(N(t)=n)=h_n(t)-h_{n+1}(t)=e^{-\lambda t}(\lambda t)^n/n!$. $\blacksquare$

Кроме того, приращения потока на непересекающихся отрезках независимы и $N(t+s)-N(s)\sim\mathrm{Pois}(\lambda t)$. Это следует из Th. 7.6 (после момента $s$ «часы» запускаются заново); полное доказательство — гл. 27, здесь **проверено только моделированием**. Проверки (`check_07_sums.py`):

- тождество «Гамма–Пуассон» на сетке $n\le30$, $\lambda t\le40$ выполняется в пределах $10^{-12}$ (максимальное расхождение {{sums:gamma_poisson_identity_max_err|sci}}) ({{sums:checked.gamma_poisson_identity|grp}} точек);
- моделирование $10^5$ потоков с $\lambda=2$: $N(3)$ согласуется с $\mathrm{Pois}(6)$ ($\chi^2$: $p={{sums:poisson_process.N3_chi2_p|.2f}}$; среднее {{sums:poisson_process.N3_mean|.3f}}, дисперсия {{sums:poisson_process.N3_var|.3f}});
- приращение $N(3)-N(1)$ согласуется с $\mathrm{Pois}(4)$ ($p={{sums:poisson_process.inc_chi2_p|.2f}}$) и некоррелировано с $N(1)$ (корреляция {{sums:poisson_process.corr_N1_inc|.4f}});
- $P(N(1)=0,\ N(3)-N(1)=0)$ оценена как {{sums:poisson_process.both_zero.p_hat|.5f}} при $e^{-6}={{sums:poisson_process.both_zero.p_true|.5f}}$.

![](figures/fig03_memoryless.png)

*Рис. 7.3.* Слева: траектория пуассоновского потока, $\lambda=2$ (иллюстрация, отдельный генератор). Справа: средняя остаточная жизнь при среднем 1 (табл. 7.1); точки — значения из таблицы. Данные: `check_07_sums.py`.

## Пуассоновский предел и граница Ле Кама

> **Лемма 7.1 (склейка).** Если $X$ и $Y$ заданы на одном вероятностном пространстве, то $d_{TV}(\mathcal L(X),\mathcal L(Y))\le P(X\ne Y)$.

*Доказательство.* Для любого $A$
$$P(X\in A)-P(Y\in A)=P(X\in A,\,X\ne Y)-P(Y\in A,\,X\ne Y),$$
так как слагаемые с $X=Y$ сокращаются. Модуль правой части не превосходит $P(X\ne Y)$. $\blacksquare$

> **Теорема 7.9 (Ле Кам).** Пусть $I_1,\dots,I_n$ независимы, $I_i\sim\mathrm{Bern}(p_i)$, $S=\sum I_i$, $\lambda=\sum p_i$. Тогда
> $$d_{TV}\bigl(\mathcal L(S),\,\mathrm{Pois}(\lambda)\bigr)\le\sum_{i=1}^np_i^2 .$$
> **Следствие 7.2 (теорема Пуассона).** $d_{TV}\bigl(\mathrm{Bin}(n,\lambda/n),\mathrm{Pois}(\lambda)\bigr)\le\lambda^2/n\to0$.

*Доказательство.* Построим на одном пространстве независимые пары $(I_i,Y_i)$. Пусть $U_1,\dots,U_n$ независимы и равномерны на $(0,1)$. Положим $I_i=\mathbf 1\{U_i\ge1-p_i\}$, а $Y_i$ — значение $\mathrm{Pois}(p_i)$ методом обратной функции (Th. 4.4): $Y_i=0$ при $U_i<e^{-p_i}$, $Y_i=1$ при $U_i\in[e^{-p_i},(1+p_i)e^{-p_i})$, и так далее. Тогда $I_i\sim\mathrm{Bern}(p_i)$, $Y_i\sim\mathrm{Pois}(p_i)$. Из $1-p\le e^{-p}$ и $(1+p)e^{-p}\le1$ находим: $I_i\ne Y_i$ ровно когда $U_i\in[1-p_i,e^{-p_i})$ (тогда $I=1$, $Y=0$) или $U_i\ge(1+p_i)e^{-p_i}$ (тогда $I=1$, $Y\ge2$). Поэтому
$$P(I_i\ne Y_i)=\bigl(e^{-p_i}-1+p_i\bigr)+\bigl(1-(1+p_i)e^{-p_i}\bigr)=p_i\bigl(1-e^{-p_i}\bigr)\le p_i^2 .$$
По Th. 7.4(b) $Y=\sum Y_i\sim\mathrm{Pois}(\lambda)$, а $P(S\ne Y)\le\sum_iP(I_i\ne Y_i)\le\sum p_i^2$. Остаётся Лемма 7.1. $\blacksquare$

Склейка проверена Монте-Карло ($10^6$ точек): при $p=0.3$ доля несовпадений равна {{limits:coupling.0.3.neq.p_hat|.5f}}, теория $p(1-e^{-p})={{limits:coupling.0.3.neq.p_true|.5f}}$.

**Табл. 7.2. Точное $d_{TV}(\mathrm{Bin}(n,\lambda/n),\mathrm{Pois}(\lambda))$ и граница Ле Кама** (`check_07_limits.py`).

| $n$ | $d_{TV}$, $\lambda=1$ | $\lambda^2/n$ | доля границы | $d_{TV}$, $\lambda=3$ | $\lambda^2/n$ | доля границы |
|---|---|---|---|---|---|---|
| 10 | {{limits:lecam.0.tv|.5f}} | {{limits:lecam.0.bound|.4f}} | {{limits:lecam.0.ratio|.3f}} | {{limits:lecam.5.tv|.5f}} | {{limits:lecam.5.bound|.4f}} | {{limits:lecam.5.ratio|.3f}} |
| 100 | {{limits:lecam.2.tv|.5f}} | {{limits:lecam.2.bound|.4f}} | {{limits:lecam.2.ratio|.3f}} | {{limits:lecam.7.tv|.5f}} | {{limits:lecam.7.bound|.4f}} | {{limits:lecam.7.ratio|.3f}} |
| 1000 | {{limits:lecam.3.tv|.6f}} | {{limits:lecam.3.bound|.4f}} | {{limits:lecam.3.ratio|.3f}} | {{limits:lecam.8.tv|.6f}} | {{limits:lecam.8.bound|.4f}} | {{limits:lecam.8.ratio|.3f}} |
| 10 000 | {{limits:lecam.4.tv|.7f}} | {{limits:lecam.4.bound|.5f}} | {{limits:lecam.4.ratio|.3f}} | {{limits:lecam.9.tv|.7f}} | {{limits:lecam.9.bound|.5f}} | {{limits:lecam.9.ratio|.3f}} |

Порядок $1/n$ точный, но константа грубая. На 200 случайных наборах неоднородных $p_i$ (распределение суммы — свёрткой) отношение $d_{TV}/\sum p_i^2$ лежит в $[{{limits:lecam_hetero.min_ratio|.3f}},{{limits:lecam_hetero.max_ratio|.3f}}]$, нарушений нет. Улучшенная граница Барбура–Холла $\frac{1-e^{-\lambda}}{\lambda}\sum p_i^2$ (метод Стейна–Чена, без доказательства) на тех же наборах тоже выполняется (задача П1). Главный вывод: **число редких событий с разными вероятностями — тоже пуассоновское**, если $\sum p_i^2$ мала. Пример: 50 независимых событий с вероятностями от 0.01 до 0.05 дают $\lambda={{limits:lecam_example.sum_p|.2f}}$, $P(\text{ни одного})={{limits:lecam_example.P0_exact|.4f}}$ точно и $e^{-1.5}={{limits:lecam_example.P0_pois|.4f}}$ по Пуассону; $d_{TV}={{limits:lecam_example.tv|.4f}}\le\sum p_i^2={{limits:lecam_example.sum_p2|.4f}}$.

## Почему нормальное распределение всюду

### Муавр–Лаплас: нормальное из биномиального

> **Лемма 7.2 (Стирлинг с точностью до константы).** Существует $c\in\mathbb R$ такое, что $n!=e^c\sqrt n\,(n/e)^n\,e^{r_n}$, $0<r_n<\frac1{12n}$.

*Доказательство.* Пусть $d_n=\ln n!-(n+\frac12)\ln n+n$. Тогда
$$\delta_n:=d_n-d_{n+1}=\Bigl(n+\frac12\Bigr)\ln\frac{n+1}n-1 .$$
Положим $t=\frac1{2n+1}$: $\frac{n+1}n=\frac{1+t}{1-t}$, $n+\frac12=\frac1{2t}$, и из ряда $\ln\frac{1+t}{1-t}=2\sum_{j\ge0}\frac{t^{2j+1}}{2j+1}$
$$\delta_n=\sum_{j\ge1}\frac{t^{2j}}{2j+1}\in\Bigl(0,\ \frac{t^2}3\sum_{j\ge0}t^{2j}\Bigr)=\Bigl(0,\ \frac1{12n(n+1)}\Bigr)=\Bigl(0,\ \frac1{12n}-\frac1{12(n+1)}\Bigr).$$
Значит, $d_n$ убывает, а $d_n-\frac1{12n}$ возрастает. Обе последовательности ограничены ($d_1-\frac1{12}\le d_n-\frac1{12n}<d_n\le d_1$) и имеют общий предел $c$, причём $c<d_n<c+\frac1{12n}$. Положим $r_n=d_n-c$. $\blacksquare$

**Табл. 7.3. Лемма 7.2 численно** (`check_07_limits.py`; $c=\ln\sqrt{2\pi}$ — см. Сл. 7.3).

| $n$ | 1 | 2 | 5 | 10 | 100 | 1000 |
|---|---|---|---|---|---|---|
| $d_n-\ln\sqrt{2\pi}$ | {{limits:stirling.rows.0.d_n_minus_c|.6f}} | {{limits:stirling.rows.1.d_n_minus_c|.6f}} | {{limits:stirling.rows.2.d_n_minus_c|.6f}} | {{limits:stirling.rows.3.d_n_minus_c|.6f}} | {{limits:stirling.rows.4.d_n_minus_c|.3e}} | {{limits:stirling.rows.5.d_n_minus_c|.3e}} |
| $\frac1{12n}$ | {{limits:stirling.rows.0.bound|.6f}} | {{limits:stirling.rows.1.bound|.6f}} | {{limits:stirling.rows.2.bound|.6f}} | {{limits:stirling.rows.3.bound|.6f}} | {{limits:stirling.rows.4.bound|.3e}} | {{limits:stirling.rows.5.bound|.3e}} |
| $n!/\bigl(\sqrt{2\pi n}(n/e)^n\bigr)$ | {{limits:stirling.rows.0.ratio_exact|.5f}} | {{limits:stirling.rows.1.ratio_exact|.5f}} | {{limits:stirling.rows.2.ratio_exact|.5f}} | {{limits:stirling.rows.3.ratio_exact|.5f}} | {{limits:stirling.rows.4.ratio_exact|.6f}} | {{limits:stirling.rows.5.ratio_exact|.7f}} |

Неравенство $0<\delta_n<\frac1{12n(n+1)}$ проверено в десятичной арифметике с 50 знаками для всех $n\le2000$ и для $n=10^4,10^5,10^6,10^8$ ({{limits:checked.stirling_delta}} проверок).

> **Теорема 7.10 (локальная теорема Муавра–Лапласа).** Пусть $p\in(0,1)$ фиксировано, $S_n\sim\mathrm{Bin}(n,p)$, $s_n=\sqrt{npq}$, $x_k=(k-np)/s_n$, $C=e^c$ из Леммы 7.2. Тогда для любого $M>0$
> $$\max_{k:\,\lvert x_k\rvert\le M}\Bigl\lvert\frac{C\,s_n\,P(S_n=k)}{e^{-x_k^2/2}}-1\Bigr\rvert\xrightarrow[n\to\infty]{}0 .$$

*Доказательство.* При $\lvert x_k\rvert\le M$ имеем $k=np+x_ks_n$, так что $k$ и $n-k$ растут линейно по $n$, и Лемма 7.2 применима ко всем трём факториалам (с множителями $1+O(1/n)$, равномерно по таким $k$). Множители $e^{-n}$, $e^{k}$, $e^{n-k}$ сокращаются, и
$$P(S_n=k)=\frac{n!}{k!\,(n-k)!}p^kq^{n-k}=\bigl(1+O(\tfrac1n)\bigr)\frac1C\sqrt{\frac n{k(n-k)}}\Bigl(\frac{np}k\Bigr)^k\Bigl(\frac{nq}{n-k}\Bigr)^{n-k}.$$
*Множитель.* $k/n=p\,(1+O(n^{-1/2}))$ и $(n-k)/n=q\,(1+O(n^{-1/2}))$, поэтому $\sqrt{n/(k(n-k))}=(1+o(1))/s_n$.

*Показатель.* Положим $u=x\sqrt{q/(np)}$ и $v=x\sqrt{p/(nq)}$, где $x=x_k$. Тогда $k=np(1+u)$, $n-k=nq(1-v)$, $\lvert u\rvert,\lvert v\rvert=O(n^{-1/2})$. Используем $\ln(1+y)=y-\frac{y^2}2+O(y^3)$:
$$-k\ln(1+u)=-np(1+u)\Bigl(u-\frac{u^2}2+O(u^3)\Bigr)=-npu-\frac{npu^2}2+O(n^{-1/2}),$$
$$-(n-k)\ln(1-v)=nq(1-v)\Bigl(v+\frac{v^2}2+O(v^3)\Bigr)=nqv-\frac{nqv^2}2+O(n^{-1/2}).$$
Здесь $npu=nqv=xs_n$, а $npu^2+nqv^2=x^2q+x^2p=x^2$. Логарифм произведения степеней равен $-x^2/2+O(n^{-1/2})$ равномерно по $\lvert x\rvert\le M$. Собирая, $P(S_n=k)=(1+o(1))\,e^{-x_k^2/2}/(C s_n)$. $\blacksquare$

> **Следствие 7.3 (константа Стирлинга).** $C=\sqrt{2\pi}$, то есть $n!\sim\sqrt{2\pi n}\,(n/e)^n$, и в Th. 7.10 $P(S_n=k)\approx\varphi(x_k)/s_n$.

*Доказательство.* Соседние $x_k$ отстоят на $1/s_n$, поэтому по Th. 7.10
$$P(\lvert x_{S_n}\rvert\le M)=\sum_{\lvert x_k\rvert\le M}P(S_n=k)=\frac{1+o(1)}C\sum_{\lvert x_k\rvert\le M}e^{-x_k^2/2}\frac1{s_n}\to\frac1C\int_{-M}^Me^{-x^2/2}dx$$
(сумма Римана). По неравенству Чебышёва (гл. 5) левая часть лежит в $[1-1/M^2,\,1]$. Значит, $1-\frac1{M^2}\le\frac1C\int_{-M}^Me^{-x^2/2}dx\le1$ при всех $M$. При $M\to\infty$ по Th. 7.1 получаем $\sqrt{2\pi}/C=1$. $\blacksquare$

> **Следствие 7.4 (интегральная теорема Муавра–Лапласа).** Для любых $a<b$: $P\bigl(a\le(S_n-np)/s_n\le b\bigr)\to\Phi(b)-\Phi(a)$.

*Доказательство* — та же сумма Римана по $x_k\in[a,b]$ с $C=\sqrt{2\pi}$. $\blacksquare$

**Табл. 7.4. Локальная теорема численно**: $\max_{\lvert x_k\rvert\le3}\lvert s_nP(S_n=k)/\varphi(x_k)-1\rvert$ (`check_07_limits.py`, `scipy.stats.binom.pmf`).

| $n$ | 10 | 30 | 100 | 1000 | $10^4$ | $10^5$ |
|---|---|---|---|---|---|---|
| $p=0.5$ | {{limits:local_dml.0.max_rel_err|.4f}} | {{limits:local_dml.1.max_rel_err|.4f}} | {{limits:local_dml.2.max_rel_err|.4f}} | {{limits:local_dml.3.max_rel_err|.5f}} | {{limits:local_dml.4.max_rel_err|.6f}} | {{limits:local_dml.5.max_rel_err|.7f}} |
| $p=0.1$ | {{limits:local_dml.6.max_rel_err|.3f}} | {{limits:local_dml.7.max_rel_err|.3f}} | {{limits:local_dml.8.max_rel_err|.3f}} | {{limits:local_dml.9.max_rel_err|.4f}} | {{limits:local_dml.10.max_rel_err|.4f}} | {{limits:local_dml.11.max_rel_err|.4f}} |

Наклон в логарифмических осях между $n=10^3$ и $10^5$: ${{limits:local_slope_0.5|.2f}}$ при $p=0.5$ и ${{limits:local_slope_0.1|.2f}}$ при $p=0.1$. В симметричном случае член порядка $n^{-1/2}$ (вклад $\gamma_1$) исчезает и ошибка убывает как $1/n$; при $p\ne\frac12$ — как $1/\sqrt n$. Асимметричный бином нормализуется медленнее, и в хвостах относительная ошибка велика (рис. 7.4).

### Общая центральная предельная теорема

> **Теорема 7.11 (ЦПТ Линдеберга–Леви; доказательство — гл. 8).** Если $X_1,X_2,\dots$ независимы, одинаково распределены, $\mathbb EX_1=\mu$, $0<\operatorname{Var}X_1=\sigma^2<\infty$, то
> $$P\Bigl(\frac{X_1+\dots+X_n-n\mu}{\sigma\sqrt n}\le x\Bigr)\to\Phi(x)\quad\text{для всех }x .$$

Th. 7.10 — частный случай для индикаторов, и он объясняет механизм: величина, складывающаяся из многих независимых малых вкладов, приблизительно нормальна, *какими бы ни были вклады* (при конечной дисперсии). Измерительные ошибки, рост, суммарный спрос, средние по выборке — суммы. Доходы, время ответа сервера, размер файлов — нет: они складываются мультипликативно (логнормальные, гл. 6) или имеют тяжёлые хвосты. Ограничения ЦПТ (скорость сходимости, бесконечная дисперсия, зависимость) — гл. 8.

### Два характеристических свойства

> **Теорема 7.12 (Гершель–Максвелл).** Пусть $X,Y$ независимы и одинаково распределены с непрерывной положительной плотностью $g$, а совместная плотность $g(x)g(y)$ зависит только от $x^2+y^2$ (распределение вектора инвариантно относительно поворотов). Тогда $X\sim N(0,\sigma^2)$ при некотором $\sigma>0$.

*Доказательство.* Пусть $g(x)g(y)=h(x^2+y^2)$. При $y=0$: $h(r)=g(\sqrt r)\,g(0)$ для $r\ge0$, а также $g(x)g(0)=h(x^2)=g(-x)g(0)$, то есть $g$ чётна. Значит, $g(x)g(y)=g(\sqrt{x^2+y^2})\,g(0)$. Положим $\psi(t)=\ln\bigl(g(\sqrt t)/g(0)\bigr)$, $t\ge0$ — непрерывная функция. Для $x,y\ge0$:
$$\psi(x^2)+\psi(y^2)=\ln\frac{g(x)g(y)}{g(0)^2}=\ln\frac{g(\sqrt{x^2+y^2})}{g(0)}=\psi(x^2+y^2),$$
то есть $\psi(s+t)=\psi(s)+\psi(t)$ при $s,t\ge0$. Отсюда $\psi(m/n)=\frac mn\psi(1)$, и по непрерывности $\psi(t)=at$, $a=\psi(1)$. Значит, $g(x)=g(0)e^{ax^2}$. Интегрируемость требует $a<0$; при $a=-1/(2\sigma^2)$ нормировка (Th. 7.1) даёт $g(0)=1/(\sigma\sqrt{2\pi})$. $\blacksquare$

Оба условия существенны (`check_07_normal.py`, $10^6$ точек):

- для поворота нормального вектора на угол 0.7 рад координаты остаются $N(0,1)$ (KS: $p={{normal:rotation.ks_U|.3f}}$ и ${{normal:rotation.ks_V|.3f}}$) и некоррелированы ({{normal:rotation.corr_UV|.5f}});
- у равномерного распределения в круге есть инвариантность, но нет независимости: $P(\lvert X\rvert>0.75)={{normal:disk.P_one|.4f}}$, однако $P(\lvert X\rvert>0.75,\lvert Y\rvert>0.75)={{normal:disk.P_both|.0f}}$ вместо ${{normal:disk.product|.4f}}$;
- у равномерного распределения в квадрате есть независимость, но нет инвариантности: после поворота на $45^\circ$ координата достигает ${{normal:square.max_rotated|.3f}}$ (теоретический максимум $\sqrt2$).

> **Утверждение 7.13 (максимум энтропии; без доказательства, гл. 28).** Среди распределений на $\mathbb R$ с плотностью и дисперсией $\sigma^2$ наибольшую дифференциальную энтропию $h(f)=-\int f\ln f$ имеет $N(\mu,\sigma^2)$: $h=\frac12\ln(2\pi e\sigma^2)$.

Нормальный закон — «наименее информативное» распределение с заданными средним и дисперсией. Поэтому он естественен как модель шума, о котором известны только два момента.

**Табл. 7.5. Дифференциальная энтропия распределений с дисперсией 1** (`check_07_normal.py`: квадратура, сверка с `scipy.stats.entropy`).

| Распределение | $N(0,1)$ | логистическое | смесь $\frac12N(\pm0.8,0.36)$ | $t(5)\cdot\sqrt{3/5}$ | Лаплас | $U(-\sqrt3,\sqrt3)$ |
|---|---|---|---|---|---|---|
| $h$, нат | {{normal:entropy.rows.0.H|.4f}} | {{normal:entropy.rows.3.H|.4f}} | {{normal:entropy.rows.5.H|.4f}} | {{normal:entropy.rows.4.H|.4f}} | {{normal:entropy.rows.2.H|.4f}} | {{normal:entropy.rows.1.H|.4f}} |

## Моделирование нормального распределения

> **Теорема 7.14 (Бокс–Мюллер).** Пусть $U_1,U_2$ независимы, $U_i\sim U(0,1)$, $R=\sqrt{-2\ln U_1}$, $\Theta=2\pi U_2$. Тогда $Z_1=R\cos\Theta$ и $Z_2=R\sin\Theta$ независимы и $Z_i\sim N(0,1)$.

*Доказательство.* $P(R>r)=P(U_1<e^{-r^2/2})=e^{-r^2/2}$, так что $R$ имеет плотность $re^{-r^2/2}$ на $(0,\infty)$; $\Theta\sim U(0,2\pi)$ не зависит от $R$. Совместная плотность $(R,\Theta)$ равна $\frac1{2\pi}re^{-r^2/2}$. Отображение $(r,\theta)\mapsto(r\cos\theta,r\sin\theta)$ взаимно однозначно переводит $(0,\infty)\times(0,2\pi)$ в плоскость без луча (множество меры нуль), а его якобиан равен $r$. По формуле замены переменных (многомерный аналог Th. 4.8) плотность $(Z_1,Z_2)$ равна $\frac1{2\pi}e^{-(z_1^2+z_2^2)/2}=\varphi(z_1)\varphi(z_2)$. $\blacksquare$

Проверка на $10^6$ пар (`check_07_normal.py`):

- KS для $Z_1$ и $Z_2$: $p={{normal:box_muller.ks_Z1|.2f}}$ и ${{normal:box_muller.ks_Z2|.2f}}$;
- корреляции $Z_1$ с $Z_2$ и $Z_1^2$ с $Z_2^2$: {{normal:box_muller.corr|.4f}} и {{normal:box_muller.corr_sq|.4f}};
- $P(Z_1>1,Z_2>1)$ оценена как {{normal:box_muller.both_gt_1.p_hat|.5f}} при $(1-\Phi(1))^2={{normal:box_muller.both_gt_1.p_true|.5f}}$;
- $R^2\sim\mathrm{Exp}(1/2)$: KS $p={{normal:box_muller.R2_ks_exp|.2f}}$.

# 7.5 Вывод рабочих формул

## Сводка пяти семейств

**Табл. 7.6. Пять основных распределений** (формулы — Th. 7.3; ОМП — ниже; сверка с `scipy.stats` до $10^{-12}$ и с численной максимизацией правдоподобия — `check_07_families.py`).

| | носитель | $p(k)$ или $f(x)$ | $\mathbb EX$ | $\operatorname{Var}X$ | $\gamma_1$ | $\gamma_2$ | ОМП по $x_1,\dots,x_n$ |
|------|------|--------|----|-----|-----|-----|--------------|
| $U(a,b)$ | $[a,b]$ | $\frac1{b-a}$ | $\frac{a+b}2$ | $\frac{(b-a)^2}{12}$ | 0 | $-\frac65$ | $\hat a=x_{(1)}$, $\hat b=x_{(n)}$ |
| $\mathrm{Bin}(n,p)$ | $0,\dots,n$ | $\binom nkp^kq^{n-k}$ | $np$ | $npq$ | $\frac{q-p}{\sqrt{npq}}$ | $\frac{1-6pq}{npq}$ | $\hat p=\bar x/n$ |
| $\mathrm{Pois}(\lambda)$ | $0,1,\dots$ | $e^{-\lambda}\frac{\lambda^k}{k!}$ | $\lambda$ | $\lambda$ | $\lambda^{-1/2}$ | $\lambda^{-1}$ | $\hat\lambda=\bar x$ |
| $\mathrm{Exp}(\lambda)$ | $[0,\infty)$ | $\lambda e^{-\lambda x}$ | $\frac1\lambda$ | $\frac1{\lambda^2}$ | 2 | 6 | $\hat\lambda=1/\bar x$ |
| $N(\mu,\sigma^2)$ | $\mathbb R$ | $\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$ | $\mu$ | $\sigma^2$ | 0 | 0 | $\hat\mu=\bar x$, $\hat\sigma^2=\frac1n\sum(x_i-\bar x)^2$ |

**Когда какое распределение применять** (продолжение табл. 7.6).

| Распределение | механизм / модельная ситуация | признак неприменимости |
|----|----------|----------|
| $U(a,b)$ | известны только границы; ошибка округления; $p$-value при $H_0$; генераторы случайных чисел | значения скапливаются у центра или у края |
| $\mathrm{Bin}(n,p)$ | число успехов в $n$ независимых одинаковых испытаниях (конверсии, брак) | разные $p_i$, зависимость испытаний; $s^2\ne n\hat p\hat q$ |
| $\mathrm{Pois}(\lambda)$ | число редких независимых событий; счётчик пуассоновского потока | сверхдисперсия $s^2\gg\bar x$; кластеры событий |
| $\mathrm{Exp}(\lambda)$ | время ожидания при постоянной интенсивности, без старения | износ или приработка: остаточная жизнь зависит от возраста (табл. 7.1) |
| $N(\mu,\sigma^2)$ | сумма многих малых независимых вкладов; ошибки измерений; средние | асимметрия, тяжёлые хвосты, ограниченный носитель; кривой QQ-график |

**Вывод ОМП** (подробно — гл. 12). Логарифм правдоподобия и условие максимума:

- Бином ($n$ известно): $\ell(p)=\sum x_i\ln p+\sum(n-x_i)\ln q+\mathrm{const}$, $\ell'(p)=\frac{\sum x_i}p-\frac{\sum(n-x_i)}{q}=0\Rightarrow\hat p=\bar x/n$.
- Пуассон: $\ell(\lambda)=-n\lambda+\sum x_i\ln\lambda+\mathrm{const}\Rightarrow\hat\lambda=\bar x$.
- Экспонента: $\ell(\lambda)=n\ln\lambda-\lambda\sum x_i\Rightarrow\hat\lambda=1/\bar x$.
- Нормальное: производные по $\mu$ и $\sigma^2$ дают $\hat\mu=\bar x$ и $\hat\sigma^2=\frac1n\sum(x_i-\bar x)^2$ — делитель $n$, а не $n-1$.
- Равномерное: правдоподобие $(b-a)^{-n}$ при $a\le x_{(1)}$, $x_{(n)}\le b$ (иначе 0) убывает по $b-a$, поэтому максимум в $(x_{(1)},x_{(n)})$; производная здесь не нулевая — максимум на границе.

Во всех пяти случаях вторая производная отрицательна, так что это максимумы. На выборках $n={{families:mle.n}}$ явные формулы совпали с численной оптимизацией (`scipy.optimize`) до $10^{-6}$. Например, для нормального закона $\hat\sigma={{families:mle.N.closed_sigma|.4f}}$ при $s={{families:mle.N.sigma_ddof1|.4f}}$ (делитель $n-1$); для экспоненты `scipy.stats.expon.fit(x, floc=0)` возвращает масштаб ${{families:mle.Exp.scipy_fit_scale|.4f}}=1/\hat\lambda$.

**Табл. 7.7. Выборки объёма $10^6$ против формул** (`check_07_families.py`). $z$ — отклонение выборочного среднего и дисперсии от формулы в единицах стандартной ошибки ($\mathrm{SE}(s^2)\approx\sigma^2\sqrt{(\gamma_2+2)/n}$); последний столбец — $p$-value согласия.

| Распределение | $\mathbb EX$ | $\bar x$ ($z$) | $\operatorname{Var}X$ | $s^2$ ($z$) | $\gamma_1$ / выб. | $\gamma_2$ / выб. | критерий, $p$ |
|---|---|---|---|---|---|---|---|
| $U(2,5)$ | {{families:families.0.mean|.4f}} | {{families:families.0.sample_mean|.4f}} ({{families:families.0.mean_z|.2f}}) | {{families:families.0.var|.4f}} | {{families:families.0.sample_var|.4f}} ({{families:families.0.var_z|.2f}}) | 0 / {{families:families.0.sample_skew|.4f}} | {{families:families.0.exkurt|.4f}} / {{families:families.0.sample_exkurt|.4f}} | KS, {{families:families.0.gof_p|.3f}} |
| $\mathrm{Bin}(20,0.3)$ | {{families:families.1.mean|.4f}} | {{families:families.1.sample_mean|.4f}} ({{families:families.1.mean_z|.2f}}) | {{families:families.1.var|.4f}} | {{families:families.1.sample_var|.4f}} ({{families:families.1.var_z|.2f}}) | {{families:families.1.skew|.4f}} / {{families:families.1.sample_skew|.4f}} | {{families:families.1.exkurt|.4f}} / {{families:families.1.sample_exkurt|.4f}} | $\chi^2_{ {{families:families.1.gof_df}} }$, {{families:families.1.gof_p|.3f}} |
| $\mathrm{Pois}(3.5)$ | {{families:families.2.mean|.4f}} | {{families:families.2.sample_mean|.4f}} ({{families:families.2.mean_z|.2f}}) | {{families:families.2.var|.4f}} | {{families:families.2.sample_var|.4f}} ({{families:families.2.var_z|.2f}}) | {{families:families.2.skew|.4f}} / {{families:families.2.sample_skew|.4f}} | {{families:families.2.exkurt|.4f}} / {{families:families.2.sample_exkurt|.4f}} | $\chi^2_{ {{families:families.2.gof_df}} }$, {{families:families.2.gof_p|.3f}} |
| $\mathrm{Exp}(0.5)$ | {{families:families.3.mean|.4f}} | {{families:families.3.sample_mean|.4f}} ({{families:families.3.mean_z|.2f}}) | {{families:families.3.var|.4f}} | {{families:families.3.sample_var|.4f}} ({{families:families.3.var_z|.2f}}) | 2 / {{families:families.3.sample_skew|.4f}} | 6 / {{families:families.3.sample_exkurt|.4f}} | KS, {{families:families.3.gof_p|.3f}} |
| $N(10,2^2)$ | {{families:families.4.mean|.4f}} | {{families:families.4.sample_mean|.4f}} ({{families:families.4.mean_z|.2f}}) | {{families:families.4.var|.4f}} | {{families:families.4.sample_var|.4f}} ({{families:families.4.var_z|.2f}}) | 0 / {{families:families.4.sample_skew|.4f}} | 0 / {{families:families.4.sample_exkurt|.4f}} | KS, {{families:families.4.gof_p|.3f}} |

## Параметризация в программах

Одна и та же формула записывается в программах по-разному, и ошибка в параметризации — самая частая ошибка с распределениями на практике.

**Табл. 7.8. Параметризация `scipy.stats` и `numpy.random`** (`check_07_families.py`).

| Распределение | `scipy.stats` | `numpy.random.Generator` | ловушка (проверено) |
|---|---|---|---|
| $U(a,b)$ | `uniform(loc=a, scale=b-a)` | `uniform(a, b)` | `uniform(2, 5)` в scipy — это $U(2,7)$: среднее {{families:parametrization.uniform_2_5_mean}} |
| $\mathrm{Bin}(n,p)$ | `binom(n, p)` | `binomial(n, p)` | — |
| $\mathrm{Pois}(\lambda)$ | `poisson(mu=λ)` | `poisson(λ)` | — |
| $\mathrm{Exp}(\lambda)$ | `expon(scale=1/λ)` | `exponential(scale=1/λ)` | `expon(2)` — сдвиг `loc=2`, а не $\lambda=2$: среднее {{families:parametrization.expon_2_mean}} вместо 0.5 |
| $N(\mu,\sigma^2)$ | `norm(loc=μ, scale=σ)` | `normal(μ, σ)` | `norm(0, 4)` — это $\sigma=4$, дисперсия {{families:parametrization.norm_0_4_var}} |

## Нормальное распределение: стандартизация и хвосты

Для $X\sim N(\mu,\sigma^2)$: $P(a\le X\le b)=\Phi\bigl(\frac{b-\mu}\sigma\bigr)-\Phi\bigl(\frac{a-\mu}\sigma\bigr)$, квантиль $Q(u)=\mu+\sigma\,\Phi^{-1}(u)$ (гл. 6). $\Phi$ не выражается в элементарных функциях и считается численно (`scipy.special.ndtr`, `erfc`). Для глубоких хвостов используют асимптотику Th. 7.5 или `log_ndtr`.

**Табл. 7.9. Хвосты $N(0,1)$** (`check_07_normal.py`). «Раз в $N$» — для двустороннего события: $1/P(\lvert Z\rvert>k)$.

| $k$ | $P(\lvert Z\rvert\le k)$ | $P(\lvert Z\rvert>k)$ | раз в $N$ наблюдений | $1-\Phi(k)$ | $\varphi(k)/k$ (Th. 7.5) | отношение |
|---|---|---|---|---|---|---|
| 1 | {{normal:tails.0.P_within|.4f}} | {{normal:tails.0.P_out|.4f}} | {{normal:tails.0.one_in|.1f}} | {{normal:tails.0.one_sided|.4f}} | {{normal:tails.0.mills_upper|.4f}} | {{normal:tails.0.ratio_upper|.3f}} |
| 2 | {{normal:tails.1.P_within|.4f}} | {{normal:tails.1.P_out|.4f}} | {{normal:tails.1.one_in|.1f}} | {{normal:tails.1.one_sided|.5f}} | {{normal:tails.1.mills_upper|.5f}} | {{normal:tails.1.ratio_upper|.3f}} |
| 3 | {{normal:tails.2.P_within|.5f}} | {{normal:tails.2.P_out|.5f}} | {{normal:tails.2.one_in|.0f}} | {{normal:tails.2.one_sided|sci}} | {{normal:tails.2.mills_upper|sci}} | {{normal:tails.2.ratio_upper|.3f}} |
| 4 | — | {{normal:tails.3.P_out|sci}} | {{normal:tails.3.one_in|grp}} | {{normal:tails.3.one_sided|sci}} | {{normal:tails.3.mills_upper|sci}} | {{normal:tails.3.ratio_upper|.3f}} |
| 5 | — | {{normal:tails.4.P_out|sci}} | {{normal:tails.4.one_in|grp}} | {{normal:tails.4.one_sided|sci}} | {{normal:tails.4.mills_upper|sci}} | {{normal:tails.4.ratio_upper|.3f}} |
| 6 | — | {{normal:tails.5.P_out|sci}} | {{normal:tails.5.one_in|grp}} | {{normal:tails.5.one_sided|sci}} | {{normal:tails.5.mills_upper|sci}} | {{normal:tails.5.ratio_upper|.3f}} |

Правило 68–95–99.7 подтверждено выборкой $10^6$: доли {{normal:rule_mc.1.p_hat|.4f}}, {{normal:rule_mc.2.p_hat|.4f}} и {{normal:rule_mc.3.p_hat|.5f}}.

## Приближения: когда биномиальное — это пуассоновское или нормальное

Точные вероятности биномиального распределения сегодня считаются мгновенно (`scipy.stats.binom`). Приближения нужны для понимания и устных оценок, но их точность надо знать.

- **Пуассон** при малом $p$: ошибка в $d_{TV}$ не больше $np^2$ (Th. 7.9), то есть мала при малом $p$ *независимо от* $n$.
- **Нормальное** при большом $npq$: $P(S\le k)\approx\Phi\bigl((k+\frac12-np)/\sqrt{npq}\bigr)$. Слагаемое $\frac12$ — **поправка на непрерывность**: атом в точке $k$ «размазывается» по отрезку $[k-\frac12,k+\frac12]$.

**Табл. 7.10. Расстояние Колмогорова $\sup_x\lvert F(x)-\text{приближение}(x)\rvert$** (`check_07_limits.py`, точно).

| $n$ | $p$ | $npq$ | с поправкой | без поправки |
|---|---|---|---|---|
| 10 | 0.5 | {{limits:integral_dml.0.npq|.2f}} | {{limits:integral_dml.0.err_cc|.4f}} | {{limits:integral_dml.0.err_nocc|.4f}} |
| 100 | 0.5 | {{limits:integral_dml.2.npq|.2f}} | {{limits:integral_dml.2.err_cc|.5f}} | {{limits:integral_dml.2.err_nocc|.4f}} |
| 30 | 0.1 | {{limits:integral_dml.3.npq|.2f}} | {{limits:integral_dml.3.err_cc|.4f}} | {{limits:integral_dml.3.err_nocc|.4f}} |
| 100 | 0.1 | {{limits:integral_dml.4.npq|.2f}} | {{limits:integral_dml.4.err_cc|.4f}} | {{limits:integral_dml.4.err_nocc|.4f}} |
| 1000 | 0.1 | {{limits:integral_dml.5.npq|.2f}} | {{limits:integral_dml.5.err_cc|.4f}} | {{limits:integral_dml.5.err_nocc|.4f}} |
| 100 | 0.01 | {{limits:integral_dml.6.npq|.2f}} | {{limits:integral_dml.6.err_cc|.4f}} | {{limits:integral_dml.6.err_nocc|.4f}} |
| 1000 | 0.01 | {{limits:integral_dml.7.npq|.2f}} | {{limits:integral_dml.7.err_cc|.4f}} | {{limits:integral_dml.7.err_nocc|.4f}} |
| 10 000 | 0.01 | {{limits:integral_dml.8.npq|.2f}} | {{limits:integral_dml.8.err_cc|.4f}} | {{limits:integral_dml.8.err_nocc|.4f}} |
| Пуассон, $\lambda=1$ | | | {{limits:poisson_normal.0.err_cc|.4f}} | |
| Пуассон, $\lambda=20$ | | | {{limits:poisson_normal.2.err_cc|.4f}} | |
| Пуассон, $\lambda=100$ | | | {{limits:poisson_normal.3.err_cc|.4f}} | |

Выводы. Поправка на непрерывность уменьшает ошибку в разы; без неё даже при $n=100$, $p=\frac12$ ошибка {{limits:integral_dml.2.err_nocc|.3f}}. Точность определяется не $n$, а $npq$ и асимметрией: $\mathrm{Bin}(1000,0.01)$ с $npq\approx10$ приближается хуже, чем $\mathrm{Bin}(30,0.5)$ с $npq=7.5$. Популярное правило «$np\ge5$ и $n(1-p)\ge5$» допускает ошибку {{limits:integral_dml.4.err_cc|.3f}} ($n=100$, $p=0.1$) и {{limits:integral_dml.7.err_cc|.3f}} ($n=1000$, $p=0.01$) даже с поправкой — это не «почти точно».

![](figures/fig04_limits.png)

*Рис. 7.4.* Слева: $d_{TV}$ между $\mathrm{Bin}(n,\lambda/n)$ и $\mathrm{Pois}(\lambda)$ (сплошные) и граница Ле Кама $\lambda^2/n$ (пунктир). В центре: относительная ошибка локальной теоремы Муавра–Лапласа — $1/n$ при $p=\frac12$ и $1/\sqrt n$ при $p=0.1$. Справа: доска Гальтона — $10^5$ шариков, 12 рядов, против $\mathrm{Bin}(12,\frac12)$ и $N(6,3)$. Данные: `check_07_limits.py`.

## ЦПТ в действии: суммы равномерных и средние экспонент

Классический генератор «сумма 12 равномерных минус 6» имеет среднее 0 и дисперсию $12\cdot\frac1{12}=1$. Насколько он нормален? Распределение суммы $k$ равномерных (Ирвина–Холла) известно точно: $F_k(x)=\frac1{k!}\sum_{j=0}^{\lfloor x\rfloor}(-1)^j\binom kj(x-j)^k$. Для асимметричных слагаемых сходимость медленнее: среднее $n$ экспонент — это $\mathrm{Gamma}(n,n)$ с асимметрией $2/\sqrt n$.

**Табл. 7.11. Насколько нормальны суммы** (`check_07_limits.py`: Ирвин–Холл точно в `Fraction` на сетке с шагом $1/50$; средние экспонент — точная CDF Gamma; SW — доля отвержений критерия Шапиро–Уилка на 2000 выборках по 100 средних).

| Слагаемых | 1 | 2 | 3 | 6 | 12 |
|---|---|---|---|---|---|
| $U(0,1)$: расстояние Колмогорова до $N$ | {{limits:irwin_hall.0.kolm|.4f}} | {{limits:irwin_hall.1.kolm|.4f}} | {{limits:irwin_hall.2.kolm|.4f}} | {{limits:irwin_hall.3.kolm|.4f}} | {{limits:irwin_hall.4.kolm|.4f}} |

| $n$ (средние $\mathrm{Exp}(1)$) | 1 | 5 | 10 | 30 | 100 | 300 |
|---|---|---|---|---|---|---|
| асимметрия $2/\sqrt n$ | {{limits:clt_exp.0.skew|.3f}} | {{limits:clt_exp.2.skew|.3f}} | {{limits:clt_exp.3.skew|.3f}} | {{limits:clt_exp.4.skew|.3f}} | {{limits:clt_exp.5.skew|.3f}} | {{limits:clt_exp.6.skew|.3f}} |
| расстояние Колмогорова до $N$ | {{limits:clt_exp.0.kolm|.4f}} | {{limits:clt_exp.2.kolm|.4f}} | {{limits:clt_exp.3.kolm|.4f}} | {{limits:clt_exp.4.kolm|.4f}} | {{limits:clt_exp.5.kolm|.4f}} | {{limits:clt_exp.6.kolm|.4f}} |
| SW отвергает (100 средних) | {{limits:clt_exp.0.sw_reject|.3f}} | {{limits:clt_exp.2.sw_reject|.3f}} | {{limits:clt_exp.3.sw_reject|.3f}} | {{limits:clt_exp.4.sw_reject|.3f}} | {{limits:clt_exp.5.sw_reject|.3f}} | {{limits:clt_exp.6.sw_reject|.3f}} |

Центр приближается быстро, хвосты — нет. У генератора из 12 равномерных $P(Z>4)=$ {{limits:irwin_hall.4.tail_4|sci}} вместо {{limits:irwin_hall.4.tail_norm_4|sci}}, $P(Z>5)=$ {{limits:irwin_hall.4.tail_5|sci}} вместо {{limits:irwin_hall.4.tail_norm_5|sci}}, а значения больше 6 невозможны вовсе. Для моделирования редких событий такой генератор непригоден. Средние экспонент при $n=30$ — «магическое число» учебников — ещё заметно скошены: критерий Шапиро–Уилка по 100 средним отвергает нормальность в {{limits:clt_exp.4.sw_reject|pct}} случаев.

![](figures/fig05_clt.png)

*Рис. 7.5.* Слева: плотности стандартизованных сумм 1, 2, 3 и 12 равномерных против $N(0,1)$. В центре: стандартизованные средние 1, 5 и 30 экспонент (асимметрия $2/\sqrt n$). Справа: доля отвержений Шапиро–Уилка и расстояние Колмогорова до нормального закона в зависимости от $n$. Данные: `check_07_limits.py`.

## Как проверять нормальность

**Протокол.**

1. **Смотреть QQ-график** (Опр. 7.9). Он показывает, *где* и *как* данные отклоняются: S-образная кривая — тяжёлые хвосты, перевёрнутая S — лёгкие, дуга — асимметрия, ступенька — смесь (рис. 7.6).
2. **Сравнить выборочные асимметрию и эксцесс** с их стандартными ошибками при нормальности: $\sqrt{6/n}$ и $\sqrt{24/n}$. При $n=200$ по $2\cdot10^4$ выборкам $\mathrm{sd}(g_1)={{normality:skew_kurt_se.sd_skew_mc|.4f}}$ (точная формула $\sqrt{6(n-2)/((n+1)(n+3))}={{normality:skew_kurt_se.sd_skew_exact|.4f}}$, асимптотика {{normality:skew_kurt_se.sd_skew_asym|.4f}}), $\mathrm{sd}(g_2)={{normality:skew_kurt_se.sd_kurt_mc|.4f}}$ (асимптотика {{normality:skew_kurt_se.sd_kurt_asym|.4f}}).
3. **Формальный критерий** — по задаче:
   - Шапиро–Уилк (SW) — лучший универсальный при $n\lesssim5000$;
   - Д'Агостино $K^2$ и Жарк–Бера (JB) — по асимметрии и эксцессу;
   - Андерсон–Дарлинг (AD) — чувствителен к хвостам;
   - Лиллиефорс — KS с оценёнными параметрами и правильными критическими значениями.
4. **Не использовать** обычный критерий Колмогорова с параметрами, оценёнными по той же выборке.
5. **Помнить о цели.** Для $t$-критерия и доверительных интервалов для среднего важна нормальность *средних* (ЦПТ), а не данных. Для интервалов предсказания, правила $3\sigma$ и VaR важна нормальность *хвостов самих данных*.

**Табл. 7.12. Размер критериев при $H_0$: доля отвержений на $10^4$ нормальных выборках, $\alpha=0.05$** (`check_07_normality.py`). 95% интервал Монте-Карло для верного размера — примерно $0.05\pm0.0043$.

| $n$ | SW | $K^2$ | JB | AD | KS (известные $\mu,\sigma$) | KS (оценённые $\mu,\sigma$) | Лиллиефорс |
|---|---|---|---|---|---|---|---|
| 20 | {{normality:size.20.SW.rate|.4f}} | {{normality:size.20.K2.rate|.4f}} | {{normality:size.20.JB.rate|.4f}} | {{normality:size.20.AD.rate|.4f}} | {{normality:size.20.KS_true.rate|.4f}} | {{normality:size.20.KS_naive.rate|.4f}} | {{normality:size.20.Lilliefors.rate|.4f}} |
| 50 | {{normality:size.50.SW.rate|.4f}} | {{normality:size.50.K2.rate|.4f}} | {{normality:size.50.JB.rate|.4f}} | {{normality:size.50.AD.rate|.4f}} | {{normality:size.50.KS_true.rate|.4f}} | {{normality:size.50.KS_naive.rate|.4f}} | {{normality:size.50.Lilliefors.rate|.4f}} |
| 200 | {{normality:size.200.SW.rate|.4f}} | {{normality:size.200.K2.rate|.4f}} | {{normality:size.200.JB.rate|.4f}} | {{normality:size.200.AD.rate|.4f}} | {{normality:size.200.KS_true.rate|.4f}} | {{normality:size.200.KS_naive.rate|.4f}} | {{normality:size.200.Lilliefors.rate|.4f}} |
| 1000 | {{normality:size.1000.SW.rate|.4f}} | {{normality:size.1000.K2.rate|.4f}} | {{normality:size.1000.JB.rate|.4f}} | {{normality:size.1000.AD.rate|.4f}} | {{normality:size.1000.KS_true.rate|.4f}} | {{normality:size.1000.KS_naive.rate|.4f}} | {{normality:size.1000.Lilliefors.rate|.4f}} |

Что видно:

- **KS с оценёнными параметрами** почти никогда не отвергает: подогнав $\mu$ и $\sigma$ к выборке, мы приблизили модель к данным, и статистика стала систематически меньше. Его $p$-value при $H_0$ в среднем равен {{normality:ks_naive_mean_p|.3f}} вместо 0.5 (рис. 7.7). Критерий Лиллиефорса исправляет это, но при $n=1000$ табличные $p$-value `statsmodels` консервативны (размер {{normality:size.1000.Lilliefors.rate|.4f}}).
- **JB** при малых $n$ занижает размер ({{normality:size.20.JB.rate|.4f}} при $n=20$): асимптотика $\chi^2_2$ медленная.
- $K^2$ слегка превышает номинал при $n\le50$ ({{normality:size.20.K2.rate|.4f}}).
- SW, AD и KS с известными параметрами держат уровень.

**Табл. 7.13. Мощность при $\alpha=0.05$** (`check_07_normality.py`, 5000 выборок на ячейку). Асимметрия и эксцесс альтернатив: $t(5)$ — 0 и 6; $U(0,1)$ — 0 и $-1.2$; $\mathrm{Exp}(1)$ — 2 и 6; $\mathrm{LogN}(0,0.5)$ — {{normality:alt_moments.LogN(0,0.5).skew|.2f}} и {{normality:alt_moments.LogN(0,0.5).exkurt|.2f}}; смесь $\frac12N(\pm1.5,1)$ — 0 и {{normality:alt_moments.смесь ½N(±1.5,1).exkurt|.2f}}.

| Альтернатива | $n$ | SW | $K^2$ | JB | AD | Лиллиефорс |
|---|---|---|---|---|---|---|
| $t(5)$ | 20 | {{normality:power.0.SW|.3f}} | {{normality:power.0.K2|.3f}} | {{normality:power.0.JB|.3f}} | {{normality:power.0.AD|.3f}} | {{normality:power.0.Lilliefors|.3f}} |
| $t(5)$ | 200 | {{normality:power.2.SW|.3f}} | {{normality:power.2.K2|.3f}} | {{normality:power.2.JB|.3f}} | {{normality:power.2.AD|.3f}} | {{normality:power.2.Lilliefors|.3f}} |
| $U(0,1)$ | 20 | {{normality:power.3.SW|.3f}} | {{normality:power.3.K2|.3f}} | {{normality:power.3.JB|.4f}} | {{normality:power.3.AD|.3f}} | {{normality:power.3.Lilliefors|.3f}} |
| $U(0,1)$ | 50 | {{normality:power.4.SW|.3f}} | {{normality:power.4.K2|.3f}} | {{normality:power.4.JB|.4f}} | {{normality:power.4.AD|.3f}} | {{normality:power.4.Lilliefors|.3f}} |
| $\mathrm{Exp}(1)$ | 20 | {{normality:power.6.SW|.3f}} | {{normality:power.6.K2|.3f}} | {{normality:power.6.JB|.3f}} | {{normality:power.6.AD|.3f}} | {{normality:power.6.Lilliefors|.3f}} |
| $\mathrm{LogN}(0,0.5)$ | 20 | {{normality:power.9.SW|.3f}} | {{normality:power.9.K2|.3f}} | {{normality:power.9.JB|.3f}} | {{normality:power.9.AD|.3f}} | {{normality:power.9.Lilliefors|.3f}} |
| $\mathrm{LogN}(0,0.5)$ | 50 | {{normality:power.10.SW|.3f}} | {{normality:power.10.K2|.3f}} | {{normality:power.10.JB|.3f}} | {{normality:power.10.AD|.3f}} | {{normality:power.10.Lilliefors|.3f}} |
| смесь $\frac12N(\pm1.5,1)$ | 50 | {{normality:power.13.SW|.3f}} | {{normality:power.13.K2|.3f}} | {{normality:power.13.JB|.4f}} | {{normality:power.13.AD|.3f}} | {{normality:power.13.Lilliefors|.3f}} |
| смесь $\frac12N(\pm1.5,1)$ | 200 | {{normality:power.14.SW|.3f}} | {{normality:power.14.K2|.3f}} | {{normality:power.14.JB|.3f}} | {{normality:power.14.AD|.3f}} | {{normality:power.14.Lilliefors|.3f}} |

При $n=20$ любой критерий пропускает $t(5)$ в 4 случаях из 5: «нормальность не отвергнута» на малой выборке почти ничего не значит. JB не видит лёгких хвостов (равномерное, смесь) при малых $n$ — его мощность там ниже уровня. Лиллиефорс уступает остальным везде. SW — разумный выбор по умолчанию.

**Табл. 7.14. Большие выборки: данные $t(30)$** (эксцесс {{normality:big_n.exkurt|.3f}}; `check_07_normality.py`, 500 повторов). Стандартизованное $t(30)$ отличается от $N(0,1)$ по Колмогорову лишь на {{normality:big_n.kolm|.4f}}; квантиль 0.99 равен {{normality:big_n.q99_t|.3f}} против {{normality:big_n.q99_norm|.3f}}.

| $n$ | 100 | 1000 | $10^4$ | $10^5$ |
|---|---|---|---|---|
| $K^2$ отвергает | {{normality:big_n.rows.0.K2|.3f}} | {{normality:big_n.rows.1.K2|.3f}} | {{normality:big_n.rows.2.K2|.3f}} | {{normality:big_n.rows.3.K2|.3f}} |
| JB отвергает | {{normality:big_n.rows.0.JB|.3f}} | {{normality:big_n.rows.1.JB|.3f}} | {{normality:big_n.rows.2.JB|.3f}} | {{normality:big_n.rows.3.JB|.3f}} |

На больших данных критерий нормальности отвечает на вопрос «точно ли нормально?» — и ответ всегда «нет». Полезный вопрос другой: «достаточно ли близко для моей цели?». Для среднего и $t$-интервала $t(30)$-данные безвредны. Для квантиля 0.999 разница {{normality:big_n.q999_t|.3f}} против {{normality:big_n.q999_norm|.3f}} уже важна. Смотрите на QQ-график и на величину отклонения, а не на $p$-value.

![](figures/fig06_qq.png)

*Рис. 7.6.* Нормальные QQ-графики выборок по 200 наблюдений: $N(0,1)$, $t(3)$ (S-образно, тяжёлые хвосты), $\mathrm{Exp}(1)$ (дуга, асимметрия), $U(0,1)$ (обратная S, лёгкие хвосты), смесь $\frac12N(\pm1.5,1)$; справа внизу — $10^5$ наблюдений $t(30)$: почти прямая, но SW по первым 5000 точкам отвергает. Данные: `check_07_normality.py` (`data/qq_samples.npz`).

![](figures/fig07_tests.png)

*Рис. 7.7.* Слева: гистограммы $p$-value при $H_0$ ($n=50$, $10^4$ повторов). У SW они равномерны (KS: $p={{normality:pvalue_uniformity_n50.SW|.2f}}$); у JB не хватает малых $p$-value (критерий консервативен); у KS с оценёнными параметрами они сосредоточены около 1. Справа: мощность пяти критериев при $n=50$ (табл. 7.13). Данные: `check_07_normality.py`.

## Границы применимости

- **Бином** требует независимых испытаний с *одинаковой* вероятностью. При неоднородных $p_i$ сумма уже не биномиальна; при малых $p_i$ она близка к Пуассону (Th. 7.9).
- **Пуассон**: дисперсия равна среднему. Если $s^2/\bar x$ заметно больше 1 (*сверхдисперсия*: неоднородность интенсивности, кластеры событий), нужна отрицательная биномиальная или смешанная модель (гл. 12). Пример с кластерами — пример 7.4 (хаос).
- **Экспонента**: нет старения (Th. 7.6). Для износа (Вейбулл с $k>1$), приработки (Вейбулл с $k<1$) и сроков годности она неверна (табл. 7.1).
- **Нормальное**: возникает для сумм многих *независимых* вкладов с *конечной* дисперсией. Не ожидайте его для мультипликативных процессов (логнормальное), максимумов (распределения экстремальных значений), величин с тяжёлыми хвостами и ограниченных величин (доли, время $\ge0$) с большим относительным разбросом.
- **Нормальные приближения** Бин→N и Пуассон→N — с поправкой на непрерывность и только при достаточно большом $npq$ (табл. 7.10). В хвостах относительная ошибка велика (табл. 7.4).
- **Критерии нормальности** не доказывают нормальность. При малых $n$ они слабы, при огромных $n$ отвергают всё (табл. 7.13, 7.14).

# 7.6 Разобранные примеры

## Пример 7.1 (канонический): доска Гальтона и контроль качества

**Доска Гальтона.** Шарик проходит 12 рядов штырей и на каждом с вероятностью $\frac12$ отскакивает вправо. Номер ячейки — число отскоков вправо, $\mathrm{Bin}(12,\frac12)$; это физическая модель Th. 7.10. Моделирование $10^5$ шариков (`check_07_limits.py`) согласуется с биномиальным распределением ($\chi^2$: $p={{limits:galton.chi2_p|.2f}}$). В центральную ячейку попало {{limits:galton.center.p_hat|.4f}} шариков при точной вероятности {{limits:galton.P6_binom|.4f}}. Нормальное приближение с поправкой на непрерывность даёт {{limits:galton.P6_normal|.4f}}, и по всем ячейкам максимальная ошибка равна {{limits:galton.max_abs_diff_pmf|.4f}} (рис. 7.4).

**Контроль качества.** В партии 100 изделий, доля брака 2%. Партию бракуют, если найдено 5 и более дефектных. Какова вероятность забраковать партию?

**Табл. 7.15. $P(X\ge k)$ для $X\sim\mathrm{Bin}(n,p)$: точно и приближённо** (`check_07_examples.py`).

| $n$, $p$, $k$ | точно | Пуассон $np$ | $N$ с поправкой | $N$ без поправки |
|---|---|---|---|---|
| 100, 0.02, $\ge5$ | {{examples:qc.0.exact|.4f}} | {{examples:qc.0.poisson|.4f}} | {{examples:qc.0.normal_cc|.4f}} | {{examples:qc.0.normal_nocc|.4f}} |
| 100, 0.02, $\ge1$ | {{examples:qc.2.exact|.4f}} | {{examples:qc.2.poisson|.4f}} | {{examples:qc.2.normal_cc|.4f}} | {{examples:qc.2.normal_nocc|.4f}} |
| 1000, 0.02, $\ge25$ | {{examples:qc.1.exact|.4f}} | {{examples:qc.1.poisson|.4f}} | {{examples:qc.1.normal_cc|.4f}} | {{examples:qc.1.normal_nocc|.4f}} |

При $np=2$ нормальное приближение без поправки занижает риск втрое ({{examples:qc.0.normal_nocc|.4f}} против {{examples:qc.0.exact|.4f}}), а Пуассон почти точен. Моделирование $10^6$ партий даёт {{examples:qc_mc.p_hat|.4f}}. При $np=20$ все приближения (кроме нормального без поправки) хороши.

## Пример 7.2 (реальная жизнь): кавалерия Борткевича и автобусы

**Удары копытом.** Л. фон Борткевич (1898) собрал число солдат, погибших от удара копытом лошади, в 10 корпусах прусской кавалерии за 20 лет — всего 200 «корпус-лет». Это классический пример закона редких событий: много солдат, малая вероятность для каждого, независимость. Данные переписаны из литературы в `data/bortkiewicz.csv`; сами данные вычислительно не проверяемы (см. отчёт), проверены только расчёты по ним.

**Табл. 7.16. Данные Борткевича и пуассоновская модель** (`check_07_examples.py`).

| Погибших за год | 0 | 1 | 2 | 3 | 4 и более |
|---|---|---|---|---|---|
| корпус-лет | 109 | 65 | 22 | 3 | 1 |
| $200\cdot P(\mathrm{Pois}(\hat\lambda)=k)$ | {{examples:bortkiewicz.expected.0|.1f}} | {{examples:bortkiewicz.expected.1|.1f}} | {{examples:bortkiewicz.expected.2|.1f}} | {{examples:bortkiewicz.expected.3|.1f}} | {{examples:bortkiewicz.expected.4|.1f}} |

$\hat\lambda=\bar x={{examples:bortkiewicz.lam|.2f}}$, $s^2={{examples:bortkiewicz.var|.4f}}$, индекс дисперсии $s^2/\bar x={{examples:bortkiewicz.dispersion_index|.3f}}$. Согласие $\chi^2$ (ячейки «3» и «4+» объединены, 2 степени свободы, оценён один параметр) даёт $p={{examples:bortkiewicz.chi2_p|.2f}}$. Тест дисперсии $(n-1)s^2/\bar x\sim\chi^2_{199}$ даёт $p={{examples:bortkiewicz.disp_p|.2f}}$. Пуассоновская модель не отвергается.

**Парадокс ожидания автобуса.** Автобусы идут пуассоновским потоком, в среднем раз в 10 минут. Вы приходите на остановку в случайный момент. Сколько ждать? Интуиция говорит: «половину интервала, 5 минут». Отсутствие памяти (Th. 7.6) говорит: время до следующего автобуса — снова $\mathrm{Exp}$ со средним 10, *как бы давно ни ушёл предыдущий*. И это не противоречие: вы чаще попадаете в длинные интервалы.

> **Утверждение 7.15 (средние по времени для потока событий).** Пусть интервалы $G_1,G_2,\dots$ между событиями независимы и одинаково распределены, $m=\mathbb EG$, $\mathbb EG^2<\infty$. Тогда для пассажира, приходящего в случайный момент длинного горизонта, среднее ожидание равно $\frac{\mathbb EG^2}{2m}=\frac m2(1+\mathrm{CV}^2)$, а средняя длина интервала, в который он попал, — $\frac{\mathbb EG^2}{m}=m(1+\mathrm{CV}^2)$, где $\mathrm{CV}^2=\operatorname{Var}G/m^2$.

*Доказательство.* На горизонте из первых $N$ интервалов время ожидания в момент $t$ внутри $i$-го интервала равно оставшейся его части. Интеграл ожидания по $i$-му интервалу равен $\int_0^{G_i}(G_i-u)\,du=G_i^2/2$, а интеграл длины покрывающего интервала равен $G_i^2$. Средние по времени:
$$\frac{\sum_{i\le N}G_i^2/2}{\sum_{i\le N}G_i}\to\frac{\mathbb EG^2}{2\,\mathbb EG},\qquad \frac{\sum_{i\le N}G_i^2}{\sum_{i\le N}G_i}\to\frac{\mathbb EG^2}{\mathbb EG}$$
по закону больших чисел (гл. 9) для числителя и знаменателя. $\blacksquare$

**Табл. 7.17. Среднее ожидание при среднем интервале 10 мин** (`check_07_examples.py`; средние по времени на $10^6$ интервалах, SE — по 100 блокам).

| Интервалы | $\mathrm{CV}^2$ | ожидание: формула | моделирование | покрывающий интервал: формула | моделирование |
|---|---|---|---|---|---|
| по расписанию (постоянные) | 0 | {{examples:inspection.1.wait_formula|.2f}} | {{examples:inspection.1.wait_mc|.3f}} | {{examples:inspection.1.cover_formula|.1f}} | {{examples:inspection.1.cover_time|.3f}} |
| Gamma(4) | 0.25 | {{examples:inspection.2.wait_formula|.2f}} | {{examples:inspection.2.wait_mc|.3f}} | {{examples:inspection.2.cover_formula|.1f}} | {{examples:inspection.2.cover_time|.3f}} |
| пуассоновский поток (Exp) | 1 | {{examples:inspection.0.wait_formula|.2f}} | {{examples:inspection.0.wait_mc|.3f}} | {{examples:inspection.0.cover_formula|.1f}} | {{examples:inspection.0.cover_time|.3f}} |
| Gamma(0.5) (кучкование) | 2 | {{examples:inspection.3.wait_formula|.2f}} | {{examples:inspection.3.wait_mc|.3f}} | {{examples:inspection.3.cover_formula|.1f}} | {{examples:inspection.3.cover_time|.3f}} |

Для $10^5$ пассажиров на пуассоновском расписании ожидание согласуется с $\mathrm{Exp}$ со средним 10 (KS: $p={{examples:inspection_passengers.wait_ks_p|.2f}}$, среднее {{examples:inspection_passengers.wait_mean|.2f}}). Покрывающий интервал имеет среднее {{examples:inspection_passengers.cover_mean|.2f}} и согласуется с $\mathrm{Gamma}(2)$ с масштабом 10 (KS: $p={{examples:inspection_passengers.cover_ks_gamma2_p|.3f}}$). Тот же эффект («парадокс инспекции») делает средний размер класса глазами студента больше, чем глазами деканата, а среднее время ответа сервера, измеренное «в случайный момент», — больше среднего по запросам.

![](figures/fig08_poisson_data.png)

*Рис. 7.8.* Слева: данные Борткевича и $200\cdot\mathrm{Pois}(0.61)$. Справа: $\mathrm{Bin}(100,0.02)$, $\mathrm{Pois}(2)$ и плотность нормального приближения; правее пунктира — событие «5 и более бракованных». Данные: `check_07_examples.py`.

![](figures/fig09_inspection.png)

*Рис. 7.9.* Слева: распределение интервалов между пуассоновскими автобусами ($\mathrm{Exp}$, среднее 10) и интервала, в который попал случайный пассажир ($\mathrm{Gamma}(2)$, среднее 20). Справа: среднее ожидание как функция $\mathrm{CV}^2$ интервалов — прямая $5(1+\mathrm{CV}^2)$ и моделирование (табл. 7.17). Данные: `check_07_examples.py` (`data/inspection.npz`).

## Пример 7.3 (ML и инженерия): правило $3\sigma$ и «шесть сигм»

**Поиск аномалий.** Простейший детектор: «аномалия, если $\lvert x-\bar x\rvert>3s$». Для нормальных данных доля ложных тревог — $P(\lvert Z\rvert>3)={{examples:anomaly.0.rate_true|.4f}}$, примерно 1 на 370. Но порог «3σ» откалиброван *только* для нормального закона.

**Табл. 7.18. Доля ложных тревог правила $\lvert x-\mu\rvert>3\sigma$** (`check_07_examples.py`: точно по CDF с истинными $\mu$, $\sigma$; столбец «оценка по 100» — средняя доля на новых данных, если $\mu$ и $\sigma$ оценены по обучающей выборке из 100 точек, 2000 повторов).

| Данные | доля ложных тревог | во сколько раз больше нормы | оценка по 100 |
|---|---|---|---|
| $N(0,1)$ | {{examples:anomaly.0.rate_true|.4f}} | 1 | {{examples:anomaly.0.rate_est100|.4f}} |
| $t(5)$ | {{examples:anomaly.1.rate_true|.4f}} | {{examples:anomaly.1.ratio_to_normal|.1f}} | {{examples:anomaly.1.rate_est100|.4f}} |
| Лаплас | {{examples:anomaly.2.rate_true|.4f}} | {{examples:anomaly.2.ratio_to_normal|.1f}} | {{examples:anomaly.2.rate_est100|.4f}} |
| $\mathrm{LogN}(0,0.5)$ | {{examples:anomaly.3.rate_true|.4f}} | {{examples:anomaly.3.ratio_to_normal|.1f}} | {{examples:anomaly.3.rate_est100|.4f}} |
| $\mathrm{Exp}(1)$ | {{examples:anomaly.4.rate_true|.4f}} | {{examples:anomaly.4.ratio_to_normal|.1f}} | {{examples:anomaly.4.rate_est100|.4f}} |
| $U(0,1)$ | {{examples:anomaly.5.rate_true|.0f}} | 0 | {{examples:anomaly.5.rate_est100|.0f}} |

На данных с тяжёлыми хвостами или асимметрией детектор «3σ» поднимает тревогу в 4–7 раз чаще, чем обещано, а на ограниченных данных не срабатывает никогда. Для $t(5)$ это подтверждено и выборкой $10^6$: {{examples:anomaly_mc_t5.p_hat|.4f}}. Оценка параметров по малой обучающей выборке добавляет ложных тревог даже для нормальных данных. Исправления: калибровать порог по эмпирическому квантилю (гл. 6), использовать медиану и MAD, моделировать хвост отдельно.

**«Шесть сигм».** В управлении качеством говорят о «3.4 дефекта на миллион». Это не $P(Z>6)$ (один на миллиард: ${{normal:six_sigma_shift.per_billion|.2f}}\cdot10^{-9}$), а $P(Z>4.5)$ — с условным «сдвигом процесса на 1.5σ»: ${{normal:six_sigma_shift.per_million|.2f}}$ на миллион (`check_07_normal.py`). Числа такого порядка имеют смысл, только если хвосты процесса действительно нормальны до $4.5\sigma$. Проверить это по данным почти невозможно: для этого нужны миллионы наблюдений (табл. 7.14).

## Пример 7.4 (хаос): нормальное, экспоненциальное и пуассоновское в детерминированной системе

Возьмём логистическое отображение $x_{t+1}=4x_t(1-x_t)$ со стартом из инвариантной меры (арксинус, гл. 4). Система детерминирована, но статистика её орбит описывается распределениями этой главы.

**Точные орбиты.** Отображение сопряжено с удвоением: если $x=\sin^2(\pi\theta)$, то $4x(1-x)=\sin^2(2\pi\theta)$, то есть $\theta\mapsto2\theta\bmod1$. Удвоение — это сдвиг двоичной записи $\theta$. Поэтому орбиту можно моделировать *точно*: хранить $\theta=k\cdot2^{-53}$ целым числом $k$, сдвигать его влево и дописывать случайный младший бит. Итерация $x\mapsto4x(1-x)$ в double, напротив, теряет один бит точности за шаг и через ~50 шагов уже не следует истинной орбите. Это не безобидно: для сумм по 1000 шагам среднее, нормированное как ниже, по $10^5$ таким «орбитам» равно {{chaos:birkhoff_clt.float_iter.mean|.4f}} ($z={{chaos:birkhoff_clt.float_iter.zscore_mean|.1f}}$ при теоретическом 0). На точных орбитах — {{chaos:birkhoff_clt.Z1_mean_mc|.4f}}. Дальше используются точные орбиты (`check_07_chaos.py`).

> **Утверждение 7.16.** Пусть $x_0$ имеет распределение арксинуса и $x_t=f^t(x_0)$. Тогда
>
> - **(a)** $\operatorname{Cov}(x_0,x_k)=0$ при всех $k\ge1$, $\operatorname{Var}x_0=\frac18$;
> - **(b)** для $g(x)=x^2$: $\operatorname{Var}g(x_0)=\frac{17}{128}$, $\operatorname{Cov}(g(x_0),g(x_1))=-\frac1{32}$, $\operatorname{Cov}(g(x_0),g(x_k))=0$ при $k\ge2$;
> - **(c)** для $S_n=\sum_{t<n}(x_t-\frac12)$: $\operatorname{Var}S_n=\frac n8$, $\mathbb ES_n^3=-\frac{3(n-1)}{32}$.

*Доказательство.* Пусть $\theta\sim U(0,1)$ и $x_t=\sin^2(\pi\,2^t\theta)=\frac{1-c_t}2$, где $c_t=\cos(2\pi\,2^t\theta)$. Распределение $x_0$ — арксинус (гл. 4). Ортогональность косинусов на $[0,1]$ даёт $\mathbb Ec_tc_u=\frac12\mathbf 1\{t=u\}$, $\mathbb Ec_t=0$.

**(a)** $x_t-\frac12=-\frac{c_t}2$, поэтому $\operatorname{Cov}(x_0,x_k)=\frac14\mathbb Ec_0c_k=0$ при $k\ge1$ и $\operatorname{Var}x_0=\frac18$.

**(b)** $c_t^2=\frac{1+c_{t+1}}2$ (формула двойного угла), поэтому $x_t^2=\frac{1-2c_t+c_t^2}4=\frac38-\frac{c_t}2+\frac{c_{t+1}}8$. Отсюда $\operatorname{Var}=\frac12\bigl(\frac14+\frac1{64}\bigr)=\frac{17}{128}$. В $\operatorname{Cov}(g_0,g_1)=\mathbb E\bigl(-\frac{c_0}2+\frac{c_1}8\bigr)\bigl(-\frac{c_1}2+\frac{c_2}8\bigr)$ общий индекс один: $\frac18\cdot(-\frac12)\cdot\frac12=-\frac1{32}$. При $k\ge2$ общих индексов нет.

**(c)** $\operatorname{Var}S_n=\frac14\sum_t\mathbb Ec_t^2=\frac n8$. Далее $\cos A\cos B\cos C=\frac14\bigl[\cos(A+B+C)+\cos(A+B-C)+\cos(A-B+C)+\cos(-A+B+C)\bigr]$. Для частот $2^a,2^b,2^c$ среднее ненулевое, только если $2^a+2^b=2^c$ при некоторой перестановке, то есть $a=b$, $c=a+1$; тогда $\mathbb Ec_a^2c_{a+1}=\frac14$. Упорядоченных троек индексов вида $\{a,a,a+1\}$ с $a+1\le n-1$ ровно $3(n-1)$. Поэтому $\mathbb ES_n^3=-\frac18\cdot3(n-1)\cdot\frac14$. $\blacksquare$

Проверка: интегралы ковариаций при $k\le8$ совпадают с (a), (b) до $10^{-10}$; $\mathbb ES_n^2$ и $\mathbb ES_n^3$ при $n\le12$ — точно (тригонометрические многочлены, квадратура средних точек на $2^{20}$ узлах). Выборочная автокорреляция $g(x_t)=x_t^2$ на лаге 1 по $10^7$ точкам равна {{chaos:acf_orbit.acf_g.0|.4f}} при теоретической $-\frac{1/32}{17/128}={{chaos:acf_orbit.acf_g1_formula|.4f}}$.

**ЦПТ для хаотической орбиты** (без доказательства; гл. 26, 29). Нормированные суммы по орбите асимптотически нормальны с дисперсией Грина–Кубо $\sigma^2_{GK}=\operatorname{Var}g+2\sum_{k\ge1}\operatorname{Cov}(g_0,g_k)$. Для $g(x)=x$ это $\frac18$ — как для независимых. Для $g(x)=x^2$ это $\frac{17}{128}-\frac2{32}=\frac{9}{128}$, а не $\frac{17}{128}$.

**Табл. 7.19. Нормальное, экспоненциальное и пуассоновское в логистическом отображении** (`check_07_chaos.py`; $10^5$ точных орбит длины $n=1000$; время попадания — $2\cdot10^4$ орбит; окна — $1.2\cdot10^4$ окон).

| Величина | Теория | Моделирование |
|---|---|---|
| $\operatorname{Var}$ от $\frac{\sum x_t-n/2}{\sqrt{n/8}}$ | 1 | {{chaos:birkhoff_clt.Z1_var_mc|.4f}} |
| асимметрия той же суммы | ${{chaos:birkhoff_clt.Z1_skew_formula|.4f}}$ (Утв. 7.16c) | {{chaos:birkhoff_clt.Z1_skew_mc|.4f}} |
| $\operatorname{Var}$ от $\frac{\sum x_t^2-3n/8}{\sqrt{9n/128}}$ | 1 | {{chaos:birkhoff_clt.Z2_var_mc|.4f}} |
| то же при «наивной» нормировке $\sqrt{17n/128}$ | $9/17={{chaos:birkhoff_clt.naive_ratio|.4f}}$ | {{chaos:birkhoff_clt.Z2_naive_var|.4f}} |
| доля $\lvert Z\rvert>1.96$: верная / наивная нормировка | 0.05 | {{chaos:birkhoff_clt.Z2_P_gt_196|.4f}} / {{chaos:birkhoff_clt.Z2_naive_P_gt_196|.4f}} |
| $\mathbb E\,\tau\mu(A)$, $A=[0.3,0.301]$ | 1 | {{chaos:hitting.1.mean_scaled_mc|.3f}} |
| $P(\tau\mu(A)>1)$, $A=[0.3,0.301]$ | $e^{-1}={{chaos:hitting.1.P_gt_1_theory|.4f}}$ | {{chaos:hitting.1.P_gt_1|.4f}} |
| $\mathbb E\,\tau\mu(A)$, $A$ — отрезок длины 0.001 вокруг $3/4$ | $1/\theta=2$ | {{chaos:hitting.3.mean_scaled_mc|.3f}} |
| $P(\tau\mu(A)>1)$, тот же $A$ | $e^{-1/2}={{chaos:hitting.3.P_gt_1_theory|.4f}}$ | {{chaos:hitting.3.P_gt_1|.4f}} |
| индекс дисперсии числа посещений $[0.3,0.301]$ в окне | 1 (Пуассон) | {{chaos:window_counts.a=0.3.dispersion|.3f}} |
| то же для отрезка вокруг $3/4$ | 3 (кластеры) | {{chaos:window_counts.3/4.dispersion|.3f}} |

**Что видно.**

- **Нормальное.** Суммы по детерминированной орбите нормальны (рис. 7.10), но дисперсию надо брать по Грину–Кубо. Если нормировать $\sum x_t^2$ «как для независимых» (дисперсия $\frac{17}{128}n$ вместо $\frac9{128}n$), интервалы $\pm1.96$ окажутся слишком широкими: за них выходит доля {{chaos:birkhoff_clt.Z2_naive_P_gt_196|.4f}} сумм вместо 0.05. С положительной корреляцией ошибка была бы в опасную сторону. При $n=1000$ остаётся асимметрия порядка $n^{-1/2}$, и её значение совпадает с точной формулой. Именно её улавливает KS по $10^5$ суммам ($p=$ {{chaos:birkhoff_clt.Z1_ks_p|sci}}): ЦПТ — предельная теорема, а не точное равенство.
- **Экспоненциальное.** Время $\tau$ первого попадания в малый отрезок $A$ (в единицах $1/\mu(A)$, $\mu$ — мера арксинуса) близко к $\mathrm{Exp}(1)$: при $\lvert A\rvert=0.001$ расстояние Колмогорова {{chaos:hitting.1.ks_D|.4f}}. Это теорема Хирата о времени попадания для хаотических систем (**без доказательства**; численная проверка). Около неподвижной точки $3/4$ закон другой: $\mathrm{Exp}(\theta)$ с *экстремальным индексом* $\theta=1-1/\lvert f'(3/4)\rvert=\frac12$. Попав в окрестность неподвижной точки, орбита задерживается, и посещения идут кластерами.
- **Пуассоновское.** Число посещений $[0.3,0.301]$ в окне длины $5/\mu(A)$ согласуется с $\mathrm{Pois}(5)$ ($\chi^2$: $p={{chaos:window_counts.a=0.3.chi2_p|.2f}}$, $P(0)={{chaos:window_counts.a=0.3.P0|.4f}}$ против $e^{-\bar x}={{chaos:window_counts.a=0.3.P0_poisson|.4f}}$). Около неподвижной точки — сложный Пуассон со сверхдисперсией: при геометрических кластерах со средним $1/\theta=2$ индекс дисперсии равен $(2-\theta)/\theta=3$.

![](figures/fig10_chaos.png)

*Рис. 7.10.* Слева: распределения нормированных сумм по $10^5$ точным орбитам длины 1000 — для $x_t$ и $x_t^2$ с дисперсией Грина–Кубо (совпадают с $N(0,1)$) и для $x_t^2$ с «наивной» дисперсией (слишком узкое). Справа: $P(\tau\mu(A)>t)$ для отрезков около 0.3 (против $e^{-t}$) и около неподвижной точки $3/4$ (против $e^{-t/2}$); пунктир — $\lvert A\rvert=0.01$, сплошные — $\lvert A\rvert=0.001$. Данные: `check_07_chaos.py`.

# 7.7 Типичные ошибки и заблуждения

1. **«Данные нормальны, потому что выборка большая».** ЦПТ говорит о нормальности *средних*, а не данных. Миллион значений $\mathrm{Exp}(1)$ остаётся экспонентой.
2. **«$n\ge30$ — и всё нормально».** Средние 30 экспонент ещё скошены (асимметрия {{limits:clt_exp.4.skew|.2f}}); для сильно скошенных данных нужно больше (табл. 7.11, гл. 8).
3. **Неверная параметризация.** `scipy.stats.expon(2)` — это сдвиг на 2, а не интенсивность 2; `norm(0, 4)` — это $\sigma=4$, а не $\sigma^2=4$ (табл. 7.8).
4. **Нормальное приближение без поправки на непрерывность и при малом $npq$.** Ошибка может быть втрое (табл. 7.15).
5. **«Каждая нормальна и они некоррелированы — значит, сумма нормальна».** Нужна совместная нормальность; контрпример $X$, $SX$ (раздел 7.4).
6. **Пуассон при сверхдисперсии.** Если $s^2\gg\bar x$, модель Пуассона занижает неопределённость; проверяйте индекс дисперсии (табл. 7.16, 7.19).
7. **«Подождал 10 минут — автобус вот-вот придёт».** Для пуассоновского потока ожидание не уменьшается (Th. 7.6), а среднее ожидание — полный интервал, а не половина (табл. 7.17).
8. **KS с параметрами, оценёнными по той же выборке.** Размер критерия падает почти до нуля (табл. 7.12); используйте Лиллиефорса или SW.
9. **«Нормальность не отвергнута — значит, данные нормальны».** При $n=20$ критерии пропускают $t(5)$ в ~80% случаев (табл. 7.13).
10. **«Нормальность отвергнута на $n=10^5$ — нормальную модель использовать нельзя».** Отклонение может быть практически ничтожным (табл. 7.14). Решает величина отклонения и цель.
11. **Правило $3\sigma$ на ненормальных данных.** Ложных тревог в разы больше (табл. 7.18).
12. **Моделирование хаоса в double.** Орбиты с ошибками округления смещают статистики на уровне $10^{-4}$ (пример 7.4).

# 7.8 Задачи для самостоятельного решения

Ответы проверены скриптом `check_07_problems.py`.

**Вычислительные (с ответами)**

**З1.** Тест из 20 вопросов, у каждого 4 варианта ответа. Студент угадывает наугад. Найдите среднее и дисперсию числа верных ответов, а также $P(\ge10)$ и $P(\ge5)$.
*Ответ:* $\mathbb E=5$, $\operatorname{Var}=15/4$; $P(\ge10)={{problems:z1.P_ge_10.float|.4f}}$; $P(\ge5)={{problems:z1.P_ge_5|.4f}}$.

**З2.** В колл-центр поступает в среднем 3 звонка в минуту (пуассоновский поток). Найдите $P(\text{0 звонков за минуту})$, $P(\ge5\text{ за минуту})$, вероятность ждать следующего звонка больше 30 секунд, среднее ожидание и $P(\text{ровно 6 за 2 минуты})$.
*Ответ:* $e^{-3}={{problems:z2.P0|.4f}}$; {{problems:z2.P_ge_5|.4f}}; $e^{-1.5}={{problems:z2.P_wait_gt_half|.4f}}$; 20 с; {{problems:z2.P6_in_2|.4f}}.

**З3.** Рост взрослых мужчин в модели — $N(170,7^2)$ см (параметры условные). Какая доля выше 185 см? Найдите центральный интервал, содержащий 95% роста, и порог, выше которого находится 1% самых высоких.
*Ответ:* $1-\Phi(15/7)={{problems:z3.P_gt_185|.4f}}$; $[{{problems:z3.lo95|.1f}},\ {{problems:z3.hi95|.1f}}]$; {{problems:z3.q99|.1f}} см.

**З4.** Время работы лампы — $\mathrm{Exp}$ со средним 1000 ч. Найдите $P(\text{проработает} >1500\text{ ч})$, вероятность проработать ещё 1000 ч, если она уже проработала 2000 ч, и среднее время до первого отказа в люстре из трёх независимых ламп.
*Ответ:* $e^{-1.5}={{problems:z4.P_gt_1500|.4f}}$; $e^{-1}={{problems:z4.P_more_1000_given_2000|.4f}}$; $1000/3\approx{{problems:z4.E_first_of_3|.1f}}$ ч (Th. 7.7; моделирование {{problems:z4.first_mc|.1f}}).

**З5.** Монету бросают 10 000 раз. Найдите $P(4900\le X\le5100)$ точно и по нормальному приближению с поправкой на непрерывность и без неё.
*Ответ:* точно {{problems:z5.exact|.5f}}; с поправкой {{problems:z5.normal_cc|.5f}}; без поправки {{problems:z5.normal_nocc|.5f}}.

**Концептуальные (с указаниями)**

**К1.** Почему у распределения Пуассона дисперсия равна среднему? Что означает $s^2/\bar x=3$ в данных о числе событий? *Указание:* Th. 7.3(b); смесь Пуассонов с разными $\lambda$ имеет $\operatorname{Var}=\mathbb E\lambda+\operatorname{Var}\lambda$; кластеры (пример 7.4).

**К2.** Двигатель проработал 10 лет. Можно ли считать его «как новым», если время до отказа экспоненциально? Почему для реальных двигателей это неверно и как это видно по средней остаточной жизни? *Указание:* Th. 7.6, табл. 7.1.

**К3.** $X$ и $Y$ — каждая $N(0,1)$, $\operatorname{Cov}(X,Y)=0$. Обязательно ли $X+Y\sim N(0,2)$? Обязательно ли $X$ и $Y$ независимы? *Указание:* пример $Y=SX$ в разделе 7.4; совместная нормальность — гл. 10.

**К4.** Почему критерий Колмогорова с $\mu$ и $\sigma$, оценёнными по той же выборке, почти никогда не отвергает нормальность? Что делает критерий Лиллиефорса? *Указание:* табл. 7.12, рис. 7.7; распределение статистики при $H_0$ зависит от того, оценивались ли параметры.

**К5.** Выборка $n=10^5$ откликов сервиса, критерий Жарка–Бера даёт $p<10^{-10}$. Можно ли пользоваться $t$-интервалом для среднего? А правилом $3\sigma$ для алертов? *Указание:* ЦПТ для среднего против хвостов данных; табл. 7.14, 7.18.

**Повышенной сложности (без ответов)**

**П1.** Докажите границу Барбура–Холла $d_{TV}\le\frac{1-e^{-\lambda}}\lambda\sum p_i^2$ методом Стейна–Чена: решите уравнение $\lambda g(k+1)-kg(k)=\mathbf 1\{k\in A\}-\mathrm{Pois}_\lambda(A)$ и оцените $\Delta g$. Сравните с численной проверкой на 200 наборах (максимальное отношение $d_{TV}$ к границе — {{problems:p1.max_ratio|.3f}}).

**П2.** Для логистического отображения найдите четвёртый кумулянт $\kappa_4(S_n)$ сумм $S_n=\sum_{t<n}(x_t-\frac12)$ (по аналогии с Утв. 7.16(c): какие четвёрки частот $\pm2^a\pm2^b\pm2^c\pm2^d$ дают ноль?). Постройте поправку Эджворта для $P(S_n/\sqrt{n/8}\le x)$ и проверьте её на точных орбитах.

**П3 (мини-проект).** Оцените модель GARCH(1,1) с нормальными инновациями на ряде из гл. 6 (пример с VaR) и проверьте нормальность стандартизованных остатков. Сравните размер и мощность SW, JB и Лиллиефорса для *остатков* (параметры оценены!) с табл. 7.12–7.13. Как выглядит QQ-график остатков, если истинные инновации — $t(5)$?

# 7.9 Вопросы для самопроверки

1. Какой механизм порождает каждое из пяти распределений? Приведите по примеру из своей области.
2. Выведите $\mathbb EX$ и $\operatorname{Var}X$ для $\mathrm{Bin}(n,p)$ и $\mathrm{Pois}(\lambda)$. Почему у Пуассона они равны?
3. Какие семейства замкнуты относительно сложения независимых величин? Почему важна независимость?
4. Что такое отсутствие памяти? Почему оно характеризует экспоненциальное распределение?
5. Когда $\mathrm{Bin}(n,p)$ хорошо приближается Пуассоном, а когда — нормальным законом? Что говорит граница Ле Кама?
6. Как из формулы Стирлинга получается нормальная плотность? Откуда в ней $\sqrt{2\pi}$?
7. Назовите три разных причины, по которым нормальное распределение встречается «всюду».
8. Что показывает QQ-график и как по нему узнать тяжёлые хвосты, асимметрию и смесь?
9. Почему при огромных выборках критерии нормальности отвергают почти всегда? Что тогда делать?
10. Почему дисперсия суммы по хаотической орбите может отличаться от $n\operatorname{Var}x$, и как это учесть?

# 7.10 Что дальше

- **Гл. 8 (ЦПТ)** — доказательство Th. 7.11, скорость сходимости (Берри–Эссеен), ЦПТ для зависимых величин и при бесконечной дисперсии.
- **Гл. 9 (ЗБЧ)** — закон больших чисел, использованный в Утв. 7.15 и для средних по орбите.
- **Гл. 10** — совместная нормальность, условные распределения, ковариация против зависимости (контрпример $X$, $SX$).
- **Гл. 11–13** — свойства ОМП из табл. 7.6 (несмещённость $\hat\sigma^2$, $1/\bar x$), доверительные интервалы для $p$ и $\lambda$.
- **Гл. 14–16** — проверка гипотез; $t$- и $\chi^2$-распределения как функции нормальных; теория критериев Колмогорова, Шапиро–Уилка и Лиллиефорса.
- **Гл. 17** — бутстреп, когда нормальное приближение ненадёжно.
- **Гл. 19–21** — гауссовский белый шум, проверка нормальности инноваций в моделях рядов.
- **Гл. 26–29** — пуассоновский поток как случайный процесс, цепи Маркова, ЦПТ и законы редких событий для эргодических систем, максимум энтропии.

# Приложение: воспроизводимость

**Табл. 7.20. Сводка проверок главы** (собирается `render_chapter.py` из `results/*.json`).

| Показатель | Значение |
|---|---|
| семейства: формулы, точные моменты, ОМП (`check_07_families.py`) | {{families:total_checked}}, нарушений {{families:total_violations}} |
| суммы, поток, отсутствие памяти (`check_07_sums.py`) | {{sums:total_checked|grp}}, нарушений {{sums:total_violations}} |
| Ле Кам, Стирлинг, Ирвин–Холл (`check_07_limits.py`) | {{limits:total_checked|grp}}, нарушений {{limits:total_violations}} |
| нормальное: Стейн, моменты, Миллс, энтропия (`check_07_normal.py`) | {{normal:total_checked|grp}}, нарушений {{normal:total_violations}} |
| примеры (`check_07_examples.py`) | {{examples:total_checked}}, нарушений {{examples:total_violations}} |
| логистическое отображение (`check_07_chaos.py`) | {{chaos:total_checked}}, нарушений {{chaos:total_violations}} |
| ответы к задачам (`check_07_problems.py`) | {{problems:total_checked}}, нарушений {{problems:total_violations}} |
| сверки «частота против точной вероятности» (MC) | {{summary:n_mc_checks}} |
| из них точное значение вне 95% CI | {{summary:n_not_covered}} (ожидаемо ≈ {{summary:expected_not_covered|.1f}}) |
| $P(\text{столько или больше промахов})$ при верных моделях | {{summary:pvalue_excess_misses|.2f}} |
| $z$-сверки моментов и корреляций | {{summary:n_z_checks}}, из них $\lvert z\rvert>1.96$: {{summary:n_z_outside}} (ожидаемо ≈ {{summary:expected_z_outside|.1f}}) |
| максимальный $\lvert z\rvert$ | {{summary:max_abs_z_moments|.2f}} |

Все промахи перечислены в `results/summary.json`. Версии библиотек критериев нормальности: scipy {{normality:_env.scipy}} (`anderson(..., method="interpolate")`), statsmodels (`lilliefors`, `pvalmethod="table"`) — `requirements.txt`.

Окружение: Python {{families:_env.python}}, numpy {{families:_env.numpy}}, scipy {{families:_env.scipy}}, matplotlib {{families:_env.matplotlib}}; seed {{families:_env.seed}}. Запуск: `python scripts/run_all.py` (см. `README.md`).
