# Day 64: 고급 확률론 기초 (Advanced Probability Theory Foundations)
## Week 4: Advanced Probability Theory

### 개요
고급 확률론은 **측도론적 확률론**, **확률과정론**, **마틴게일 이론**, **랜덤워크와 브라운 운동**, **대수의 법칙**, **중심극한정리의 일반화**, **특성함수와 생성함수** 등을 다루는 현대 확률론의 핵심 분야입니다. **σ-대수**, **르베그 측도**, **라돈-니코딤 정리**, **조건부 기댓값**, **독립성의 측도론적 정의**, **확률측도의 약수렴**, **경험과정**, **브라운 운동의 성질**, **이토 적분**, **확률미분방정식** 등의 개념들은 **금융수학**, **통계물리학**, **신호처리**, **기계학습**, **빅데이터 분석**의 이론적 토대가 됩니다. **보렐-칸텔리 보조정리**, **강대수법칙**, **중심극한정리의 함수형태**, **불변원리**, **경험과정의 점근론** 등은 **통계적 추론**, **가설검정**, **신뢰구간**, **부트스트랩** 방법의 수학적 정당성을 제공합니다.

---

## 1. 측도론적 확률론의 기초

### 1.1 확률공간과 σ-대수

**확률공간**: $(\Omega, \mathcal{F}, P)$
- $\Omega$: 표본공간 (모든 가능한 결과)
- $\mathcal{F}$: σ-대수 (사건들의 집합)
- $P$: 확률측도 ($P: \mathcal{F} \to [0,1]$)

**σ-대수의 공리**:
1. $\Omega \in \mathcal{F}$
2. $A \in \mathcal{F} \Rightarrow A^c \in \mathcal{F}$
3. $A_1, A_2, \ldots \in \mathcal{F} \Rightarrow \bigcup_{i=1}^\infty A_i \in \mathcal{F}$

**생성된 σ-대수**: $\sigma(\mathcal{C}) = $ 집합족 $\mathcal{C}$를 포함하는 최소 σ-대수

**보렐 σ-대수**: $\mathcal{B}(\mathbb{R}) = \sigma(\text{open sets})$

### 1.2 확률측도의 성질

**확률측도의 공리** (콜모고로프):
1. $P(\Omega) = 1$
2. $P(A) \geq 0$ for all $A \in \mathcal{F}$
3. $P\left(\bigcup_{i=1}^\infty A_i\right) = \sum_{i=1}^\infty P(A_i)$ (서로소인 $A_i$들에 대해)

**연속성**: 
- **아래에서**: $A_n \uparrow A \Rightarrow P(A_n) \uparrow P(A)$
- **위에서**: $A_n \downarrow A \Rightarrow P(A_n) \downarrow P(A)$

**Carathéodory 확장정리**: 반대수에서 σ-대수로의 확률측도 확장

### 1.3 확률변수와 분포함수

**확률변수**: $X: \Omega \to \mathbb{R}$가 $\mathcal{F}/\mathcal{B}(\mathbb{R})$-가측

**분포함수**: $F_X(x) = P(X \leq x)$

**분포함수의 성질**:
- 우연속: $F(x+) = F(x)$
- 단조증가: $x \leq y \Rightarrow F(x) \leq F(y)$
- $\lim_{x \to -\infty} F(x) = 0$, $\lim_{x \to +\infty} F(x) = 1$

**분포의 분해**: $F = \alpha F_{ac} + \beta F_{sc} + \gamma F_d$
- $F_{ac}$: 절대연속 부분
- $F_{sc}$: 특이연속 부분  
- $F_d$: 순간불연속 부분

---

## 2. 독립성과 조건부 확률

### 2.1 독립성의 측도론적 정의

**사건의 독립성**: $P(A \cap B) = P(A) P(B)$

**확률변수의 독립성**: $P(X \leq x, Y \leq y) = P(X \leq x) P(Y \leq y)$

**σ-대수의 독립성**: $\mathcal{G}_1, \mathcal{G}_2, \ldots$가 독립 ⟺ 
$$P\left(\bigcap_{i \in I} A_i\right) = \prod_{i \in I} P(A_i)$$
for finite $I$ and $A_i \in \mathcal{G}_i$

**Kolmogorov 0-1 법칙**: 꼬리 σ-대수의 사건은 확률 0 또는 1

### 2.2 조건부 기댓값

**정의**: $\mathbb{E}[X|\mathcal{G}]$는 다음을 만족하는 $\mathcal{G}$-가측함수:
$$\int_A \mathbb{E}[X|\mathcal{G}] dP = \int_A X dP \quad \text{for all } A \in \mathcal{G}$$

**성질**:
- **선형성**: $\mathbb{E}[aX + bY|\mathcal{G}] = a\mathbb{E}[X|\mathcal{G}] + b\mathbb{E}[Y|\mathcal{G}]$
- **단조성**: $X \leq Y \Rightarrow \mathbb{E}[X|\mathcal{G}] \leq \mathbb{E}[Y|\mathcal{G}]$
- **반복법칙**: $\mathbb{E}[\mathbb{E}[X|\mathcal{G}]] = \mathbb{E}[X]$
- **Pull-out**: $Y$ $\mathcal{G}$-가측 $\Rightarrow \mathbb{E}[XY|\mathcal{G}] = Y\mathbb{E}[X|\mathcal{G}]$

### 2.3 조건부 독립성

**정의**: $X \perp Y | Z$ ⟺ $\mathbb{E}[f(X)g(Y)|Z] = \mathbb{E}[f(X)|Z]\mathbb{E}[g(Y)|Z]$

**Markov 성질**: $X - Y - Z$ ⟺ $X \perp Z | Y$

**그래프 모델**: 조건부 독립성의 그래프적 표현

**d-분리**: 방향 비순환 그래프에서의 조건부 독립성

---

## 3. 특성함수와 생성함수

### 3.1 특성함수

**정의**: $\phi_X(t) = \mathbb{E}[e^{itX}] = \int e^{itx} dF_X(x)$

**성질**:
- $\phi_X(0) = 1$
- $|\phi_X(t)| \leq 1$
- $\phi_X(-t) = \overline{\phi_X(t)}$
- 균등연속: $\phi_X$는 $\mathbb{R}$에서 균등연속

**반전공식**: $F_X(b) - F_X(a) = \lim_{T \to \infty} \frac{1}{2\pi} \int_{-T}^T \frac{e^{-ita} - e^{-itb}}{it} \phi_X(t) dt$

**유일성**: 분포는 특성함수에 의해 유일하게 결정

### 3.2 적률생성함수

**정의**: $M_X(t) = \mathbb{E}[e^{tX}]$ (존재하는 경우)

**적률과의 관계**: $\mathbb{E}[X^n] = M_X^{(n)}(0)$

**독립성**: $X, Y$ 독립 ⟺ $M_{X+Y}(t) = M_X(t) M_Y(t)$

**큰편차 원리**: $\Lambda(x) = \sup_t (tx - \log M_X(t))$

### 3.3 확률생성함수

**정의**: 음이 아닌 정수값 확률변수 $N$에 대해
$$G_N(s) = \mathbb{E}[s^N] = \sum_{k=0}^\infty s^k P(N = k)$$

**적률과의 관계**: $\mathbb{E}[N] = G_N'(1)$, $\text{Var}(N) = G_N''(1) + G_N'(1) - [G_N'(1)]^2$

**복합분포**: $S = \sum_{i=1}^N X_i$에서 $G_S(s) = G_N(G_X(s))$

---

## 4. 수렴의 유형들

### 4.1 확률적 수렴의 정의

**거의 확실한 수렴**: $X_n \to X$ a.s. ⟺ $P(\lim_{n \to \infty} X_n = X) = 1$

**확률수렴**: $X_n \xrightarrow{P} X$ ⟺ $\lim_{n \to \infty} P(|X_n - X| > \epsilon) = 0$ for all $\epsilon > 0$

**분포수렴**: $X_n \xrightarrow{d} X$ ⟺ $F_{X_n}(x) \to F_X(x)$ at continuity points

**$L^p$ 수렴**: $X_n \xrightarrow{L^p} X$ ⟺ $\mathbb{E}[|X_n - X|^p] \to 0$

### 4.2 수렴의 관계

**포함관계**: 
- a.s. 수렴 ⟹ 확률수렴 ⟹ 분포수렴
- $L^p$ 수렴 ⟹ 확률수렴
- 확률수렴하는 부분수열은 a.s. 수렴하는 부분수열 존재

**Skorokhod 표현정리**: 분포수렴 ⟹ 같은 확률공간에서 a.s. 수렴

**연속사상정리**: $g$ 연속, $X_n \xrightarrow{d} X$ ⟹ $g(X_n) \xrightarrow{d} g(X)$

### 4.3 특성함수와 분포수렴

**Lévy 연속성 정리**: $X_n \xrightarrow{d} X$ ⟺ $\phi_{X_n}(t) \to \phi_X(t)$ for all $t$

**조임성**: 분포수렴하는 부분수열 존재의 충분조건

**Prohorov 정리**: 완비분리가능 거리공간에서 조임성과 상대컴팩트성

---

## 5. 극한정리들

### 5.1 대수의 법칙

**약대수법칙** (WLLN): $\frac{1}{n}\sum_{i=1}^n X_i \xrightarrow{P} \mathbb{E}[X]$

**Chebyshev 조건**: $\text{Var}(X_i)$ 유계 ⟹ WLLN

**강대수법칙** (SLLN): $\frac{1}{n}\sum_{i=1}^n X_i \to \mathbb{E}[X]$ a.s.

**Kolmogorov SLLN**: iid, $\mathbb{E}[|X|] < \infty$ ⟹ SLLN

**Borel-Cantelli 보조정리**:
- $\sum P(A_n) < \infty$ ⟹ $P(A_n \text{ i.o.}) = 0$
- 독립성 + $\sum P(A_n) = \infty$ ⟹ $P(A_n \text{ i.o.}) = 1$

### 5.2 중심극한정리

**기본 CLT**: iid $X_i$, $\mathbb{E}[X] = \mu$, $\text{Var}(X) = \sigma^2 < \infty$
$$\frac{\sqrt{n}(\bar{X}_n - \mu)}{\sigma} \xrightarrow{d} N(0,1)$$

**Lindeberg-Feller 조건**: 독립성만으로 CLT 성립조건
$$\lim_{n \to \infty} \sum_{i=1}^n \mathbb{E}\left[\frac{(X_i - \mu_i)^2}{\sigma_n^2} \mathbf{1}_{|X_i - \mu_i| > \epsilon \sigma_n}\right] = 0$$

**Lyapunov 조건**: $\frac{1}{\sigma_n^{2+\delta}} \sum_{i=1}^n \mathbb{E}[|X_i - \mu_i|^{2+\delta}] \to 0$

**Berry-Esseen 정리**: 수렴 속도 추정
$$\sup_x |F_n(x) - \Phi(x)| \leq \frac{C \mathbb{E}[|X|^3]}{\sigma^3 \sqrt{n}}$$

### 5.3 함수형 중심극한정리

**Donsker 정리**: 경험과정의 약수렴
$$\sqrt{n}(F_n - F) \xrightarrow{d} \mathbb{G} \text{ in } D[0,1]$$
여기서 $\mathbb{G}$는 브라운 브리지

**불변원리**: 부분합 과정의 브라운 운동으로의 수렴

**함수공간에서의 CLT**: $C[0,1]$, $D[0,1]$에서의 수렴

---

## 6. 마틴게일 이론

### 6.1 마틴게일의 정의와 성질

**여과**: $\{\mathcal{F}_n\}_{n \geq 0}$는 증가하는 σ-대수열

**마틴게일**: $\mathbb{E}[X_{n+1}|\mathcal{F}_n] = X_n$ a.s.

**상마틴게일**: $\mathbb{E}[X_{n+1}|\mathcal{F}_n] \leq X_n$ a.s.

**하마틴게일**: $\mathbb{E}[X_{n+1}|\mathcal{F}_n] \geq X_n$ a.s.

**Doob 분해**: $X_n = M_n + A_n$ (마틴게일 + 예측가능과정)

### 6.2 마틴게일 부등식들

**Doob 극대 부등식**: 
$$P\left(\max_{1 \leq k \leq n} |M_k| \geq \lambda\right) \leq \frac{\mathbb{E}[|M_n|]}{\lambda}$$

**Azuma-Hoeffding 부등식**: 유계차분 마틴게일
$$P(|M_n - M_0| \geq t) \leq 2\exp\left(-\frac{t^2}{2\sum_{i=1}^n c_i^2}\right)$$

**Burkholder-Davis-Gundy 부등식**: $L^p$ 노름과 이차변분의 관계

### 6.3 마틴게일 수렴정리

**Doob 수렴정리**: 상마틴게일 $X_n$에 대해 $\sup_n \mathbb{E}[X_n^+] < \infty$ ⟹ $X_n \to X_\infty$ a.s.

**$L^p$ 수렴**: $\sup_n \mathbb{E}[|X_n|^p] < \infty$ ⟹ $X_n \to X_\infty$ in $L^p$

**균등적분가능성**: $\{X_n\}$이 균등적분가능 ⟺ $L^1$ 수렴

**Optional Stopping**: 정지시간에서의 마틴게일 성질

---

## 7. 브라운 운동의 구성과 성질

### 7.1 브라운 운동의 정의

**Wiener 과정**: $W = \{W_t\}_{t \geq 0}$
1. $W_0 = 0$ a.s.
2. 독립증분: $(t_1 < t_2 < t_3 < t_4)$에서 $W_{t_2} - W_{t_1} \perp W_{t_4} - W_{t_3}$
3. 정규증분: $W_t - W_s \sim N(0, t-s)$ for $t > s$
4. 연속경로: $t \mapsto W_t(\omega)$가 a.s. 연속

**스케일링 성질**: $\{c^{-1}W_{c^2 t}\}$도 브라운 운동

**시간 반전**: $\{tW_{1/t}\}_{t > 0}$도 브라운 운동

### 7.2 브라운 운동의 경로 성질

**Hölder 연속성**: 모든 $\alpha < 1/2$에 대해 $\alpha$-Hölder 연속

**비미분가능성**: a.s. 모든 점에서 미분불가능

**무한변분**: 모든 구간에서 무한한 변분

**이차변분**: $\langle W \rangle_t = t$ (확률적 의미에서)

### 7.3 브라운 운동의 구성

**Wiener 측도**: $C[0,1]$에서의 확률측도

**Kolmogorov 연속성 정리**: 경로의 연속수정 존재

**Lévy-Ciesielski 구성**: Haar 웨이블릿을 이용한 구성

**Karhunen-Loève 전개**: $W_t = \sum_{n=1}^\infty Z_n \sqrt{\lambda_n} e_n(t)$

---

## 8. 확률과정의 일반론

### 8.1 확률과정의 기본 개념

**확률과정**: $\{X_t\}_{t \in T}$, $X_t: \Omega \to \mathbb{R}$

**유한차원 분포**: $(X_{t_1}, \ldots, X_{t_n})$의 결합분포

**Kolmogorov 확장정리**: 일관된 유한차원 분포로부터 과정 구성

**경로의 성질**: 
- **연속성**: $t \mapsto X_t(\omega)$ 연속
- **càdlàg**: 우연속이고 좌극한 존재
- **단조성**: 증가/감소 경로

### 8.2 정상과정과 에르고드성

**정상과정**: $(X_{t+h}, X_{t+2h}, \ldots) \stackrel{d}{=} (X_h, X_{2h}, \ldots)$

**약정상**: 2차 모멘트 구조만 시간불변

**에르고드성**: $\frac{1}{T}\int_0^T f(X_t) dt \to \mathbb{E}[f(X)]$ a.s.

**Birkhoff 에르고드 정리**: 측도보존변환에서의 에르고드성

### 8.3 Markov 과정

**Markov 성질**: $P(X_{t+s} \in A | \mathcal{F}_t) = P(X_{t+s} \in A | X_t)$

**전이핵**: $P_t(x, A) = P(X_{t+s} \in A | X_s = x)$

**Chapman-Kolmogorov 방정식**: $P_{t+s}(x, A) = \int P_t(x, dy) P_s(y, A)$

**강Markov 성질**: 정지시간에서의 Markov 성질

---

## 9. 확률측도의 약수렴

### 9.1 약수렴의 정의

**정의**: $\mu_n \xrightarrow{w} \mu$ ⟺ $\int f d\mu_n \to \int f d\mu$ for all $f \in C_b$

**Portmanteau 정리**: 다음은 동치
1. $\mu_n \xrightarrow{w} \mu$
2. $\limsup_n \mu_n(F) \leq \mu(F)$ for all closed $F$
3. $\liminf_n \mu_n(G) \geq \mu(G)$ for all open $G$
4. $\mu_n(A) \to \mu(A)$ for all $\mu$-연속집합 $A$

### 9.2 조임성과 상대컴팩트성

**조임성**: $\{\mu_n\}$이 조임 ⟺ 모든 $\epsilon > 0$에 대해 컴팩트 $K$가 존재하여 $\inf_n \mu_n(K) \geq 1 - \epsilon$

**Prohorov 정리**: 폴란드 공간에서 조임성 ⟺ 상대컴팩트성

**Helly 선택정리**: $\mathbb{R}$에서 분포함수열의 수렴 부분수열

### 9.3 함수공간에서의 약수렴

**Skorokhod 공간**: $D[0,1]$ (càdlàg 함수공간)

**Skorokhod 위상**: $J_1$ 위상

**조임성 판정법**: 
1. 유한차원 분포의 조임성
2. 진동의 확률적 연속성

---

## 10. 큰편차 이론

### 10.1 큰편차 원리

**정의**: $\{X_n\}$이 속도 $a_n$으로 LDP를 만족 ⟺
- **상한**: $\limsup_{n \to \infty} \frac{1}{a_n} \log P(X_n \in F) \leq -\inf_{x \in F} I(x)$
- **하한**: $\liminf_{n \to \infty} \frac{1}{a_n} \log P(X_n \in G) \geq -\inf_{x \in G} I(x)$

**속도함수**: $I: \mathbb{R} \to [0, \infty]$는 하반연속이고 좋은 속도함수

**Cramér 정리**: iid 경우의 LDP
$$I(x) = \sup_t (tx - \log M_X(t))$$

### 10.2 Gärtner-Ellis 정리

**조건**: 로그 적률생성함수 $\Lambda(t) = \lim_{n \to \infty} \frac{1}{a_n} \log \mathbb{E}[e^{a_n t X_n}]$ 존재

**결과**: Legendre 변환 $I(x) = \sup_t (tx - \Lambda(t))$가 속도함수

**응용**: 경험측도, 점유시간측도의 LDP

### 10.3 Sanov 정리

**경험측도**: $L_n = \frac{1}{n}\sum_{i=1}^n \delta_{X_i}$

**상대엔트로피**: $H(\nu|\mu) = \int \log\frac{d\nu}{d\mu} d\nu$ (if $\nu \ll \mu$)

**Sanov LDP**: $L_n$이 속도함수 $H(\cdot|\mu)$로 LDP 만족

---

## 11. 확률적 부등식들

### 11.1 집중부등식

**Markov 부등식**: $P(|X| \geq t) \leq \frac{\mathbb{E}[|X|]}{t}$

**Chebyshev 부등식**: $P(|X - \mathbb{E}[X]| \geq t) \leq \frac{\text{Var}(X)}{t^2}$

**Chernoff 부등식**: $P(X \geq t) \leq \inf_{s > 0} e^{-st} \mathbb{E}[e^{sX}]$

**Hoeffding 부등식**: 유계독립변수들의 합
$$P\left(\left|\frac{1}{n}\sum_{i=1}^n X_i - \mathbb{E}[X]\right| \geq t\right) \leq 2\exp\left(-\frac{2n^2t^2}{\sum_{i=1}^n (b_i - a_i)^2}\right)$$

### 11.2 McDiarmid 부등식과 농축

**농축 현상**: 고차원에서 립시츠 함수의 집중

**McDiarmid 부등식**: $f(X_1, \ldots, X_n)$이 bounded differences 조건 만족
$$P(|f(X) - \mathbb{E}[f(X)]| \geq t) \leq 2\exp\left(-\frac{2t^2}{\sum_{i=1}^n c_i^2}\right)$$

**Isoperimetric 부등식**: 가우시안 측도에서의 농축

**Talagrand 부등식**: 곱측도에서의 농축

### 11.3 Maximal 부등식

**Kolmogorov 극대부등식**: 
$$P\left(\max_{1 \leq k \leq n} |S_k| \geq \lambda\right) \leq \frac{\text{Var}(S_n)}{\lambda^2}$$

**Hajek-Renyi 부등식**: 가중합에 대한 일반화

**Levy 극대부등식**: 마틴게일의 극댓값 분포

---

## 12. 랜덤워크와 재귀성

### 12.1 단순 랜덤워크

**정의**: $S_n = \sum_{i=1}^n X_i$ where $P(X_i = 1) = p$, $P(X_i = -1) = 1-p$

**반사원리**: $P(\max_{0 \leq k \leq n} S_k \geq a) = P(S_n \geq a) + P(S_n \geq 2a - n)$

**투표문제**: Ballot theorem

**Catalan 수**: 격자경로의 조합론

### 12.2 재귀성과 일시성

**재귀성**: $P(\text{return to origin}) = 1$

**Pólya 정리**: 
- $d = 1, 2$: 재귀적
- $d \geq 3$: 일시적

**Green 함수**: $G(x, y) = \sum_{n=0}^\infty p_n(x, y)$

**저항 네트워크**: 전기회로 이론과의 연결

### 12.3 랜덤워크의 점근론

**Local CLT**: $p_n(0, 0) \sim \frac{1}{\sqrt{2\pi n}}$ (1차원)

**큰편차**: $P(S_n \geq na) \sim \exp(-nI(a))$

**변동원리**: $\limsup_{n \to \infty} \frac{S_n}{\sqrt{n \log \log n}} = \sqrt{2}$ a.s.

---

## 13. 정지시간과 최적정지

### 13.1 정지시간

**정의**: $\tau: \Omega \to \{0, 1, 2, \ldots\} \cup \{\infty\}$가 정지시간 ⟺ $\{\tau = n\} \in \mathcal{F}_n$

**정지된 σ-대수**: $\mathcal{F}_\tau = \{A : A \cap \{\tau = n\} \in \mathcal{F}_n \text{ for all } n\}$

**강Markov 성질**: $\{X_{\tau+t}\}_{t \geq 0}$는 $X_\tau$에만 의존

**첫통과시간**: $\tau_a = \inf\{t \geq 0 : X_t = a\}$

### 13.2 최적정지 문제

**문제**: $\sup_\tau \mathbb{E}[X_\tau]$ (정지시간 $\tau$에 대한 최적화)

**Snell envelope**: $Z_n = \max\{X_n, \mathbb{E}[Z_{n+1}|\mathcal{F}_n]\}$

**최적정지시간**: $\tau^* = \inf\{n : Z_n = X_n\}$

**American 옵션**: 조기행사 가능한 옵션의 가격결정

### 13.3 Secretary 문제

**설정**: $n$개 후보를 순서대로 면접, 즉시 결정

**최적전략**: 처음 $n/e$개는 관찰만, 이후 최고 후보 선택

**성공확률**: $1/e \approx 0.368$

**일반화**: 다중선택, 불완전정보

---

## 14. 극값이론

### 14.1 극값분포

**Gumbel**: $\Lambda(x) = \exp(-e^{-x})$

**Fréchet**: $\Phi_\alpha(x) = \exp(-x^{-\alpha})$ for $x > 0$

**Weibull**: $\Psi_\alpha(x) = \exp(-(-x)^\alpha)$ for $x < 0$

**Fisher-Tippett-Gnedenko 정리**: 극값의 극한분포는 위 3가지 중 하나

### 14.2 정의역의 끌림

**정의역의 끌림**: $D(F) = \{x : F(x) < 1\}$

**우끝점**: $x_F = \sup D(F)$

**극값지수**: $\gamma = \lim_{n \to \infty} \frac{\log n}{x_{1:n}}$ (Pareto 꼬리의 경우)

**Hill 추정량**: $\hat{\gamma} = \frac{1}{k}\sum_{i=1}^k \log X_{n-i+1:n} - \log X_{n-k:n}$

### 14.3 Peak Over Threshold

**일반화 Pareto 분포**: $G_{\xi,\sigma}(x) = 1 - (1 + \xi x/\sigma)^{-1/\xi}$

**Pickands-Balkema-de Haan 정리**: 초과분포의 극한

**GPD 적합**: 임계값 이상 데이터의 모델링

**리턴 레벨**: $x_p = F^{-1}(1 - p)$

---

## 15. 경험과정론

### 15.1 경험분포함수

**정의**: $F_n(x) = \frac{1}{n}\sum_{i=1}^n \mathbf{1}_{X_i \leq x}$

**Glivenko-Cantelli 정리**: $\sup_x |F_n(x) - F(x)| \to 0$ a.s.

**Kolmogorov-Smirnov 통계량**: $D_n = \sqrt{n} \sup_x |F_n(x) - F(x)|$

**Kolmogorov 분포**: $\lim_{n \to \infty} P(D_n \leq x) = K(x)$

### 15.2 경험과정

**경험과정**: $\mathbb{G}_n(x) = \sqrt{n}(F_n(x) - F(x))$

**브라운 브리지**: $\mathbb{B}(t) = \mathbb{W}(t) - t\mathbb{W}(1)$

**Donsker 정리**: $\mathbb{G}_n \xrightarrow{d} \mathbb{B} \circ F$ in $D[0,1]$

**연속사상정리**: 함수형에 대한 확장

### 15.3 균등경험과정

**정의**: $\nu_n(f) = \frac{1}{n}\sum_{i=1}^n f(X_i) - \mathbb{E}[f(X)]$

**Vapnik-Chervonenkis 이론**: 함수류의 학습가능성

**Rademacher 과정**: 대칭화 기법

**집중부등식**: 경험과정의 확률적 상한

---

## 16. 정보이론적 방법

### 16.1 엔트로피와 상호정보

**Shannon 엔트로피**: $H(X) = -\sum_x p(x) \log p(x)$

**상대엔트로피**: $D(P||Q) = \int \log\frac{dP}{dQ} dP$

**상호정보**: $I(X; Y) = H(X) - H(X|Y)$

**최대엔트로피 원리**: 제약조건 하 엔트로피 최대화

### 16.2 정보부등식들

**Jensen 부등식**: 볼록함수에 대한 조건부 기댓값

**Log-Sobolev 부등식**: 가우시안 농축의 강화

**Pinsker 부등식**: $\|P - Q\|_{TV} \leq \sqrt{\frac{1}{2}D(P||Q)}$

**Csiszár $f$-발산**: 일반화된 정보거리

### 16.3 통계적 학습과 정보이론

**PAC 학습**: 아마도 대략 정확한 학습

**VC 차원**: 파괴 가능한 집합의 최대 크기

**Rademacher 복잡도**: 함수류의 복잡성 측도

**정보론적 하한**: 추정 오차의 근본적 한계

---

## 17. 확률과정의 스펙트럼 이론

### 17.1 정상과정의 스펙트럼 표현

**Bochner 정리**: 공분산함수 $\Leftrightarrow$ 양측도

**스펙트럼 측도**: $\gamma(h) = \int e^{ih\lambda} F(d\lambda)$

**스펙트럼 밀도**: $f(\lambda) = \frac{1}{2\pi}\sum_{h=-\infty}^\infty \gamma(h) e^{-ih\lambda}$

**Wiener-Khintchine 정리**: 자기상관과 파워스펙트럼의 푸리에 관계

### 17.2 선형 시계열

**ARMA 모델**: $\phi(B)X_t = \theta(B)\epsilon_t$

**스펙트럼 밀도**: $f(\lambda) = \frac{\sigma^2}{2\pi} \frac{|\theta(e^{-i\lambda})|^2}{|\phi(e^{-i\lambda})|^2}$

**인과성**: $\phi(z) \neq 0$ for $|z| \leq 1$

**가역성**: $\theta(z) \neq 0$ for $|z| \leq 1$

### 17.3 Cramér 표현

**정의**: $X_t = \int e^{it\lambda} Z(d\lambda)$ where $Z$는 직교증분 과정

**동질성**: $Z$의 증분이 상관되지 않음

**Parseval 등식**: $\mathbb{E}[X_s X_t] = \int e^{i(s-t)\lambda} F(d\lambda)$

---

## 18. 확률적 적분과 Malliavin 미분

### 18.1 확률적 적분의 기초

**단순과정**: $H_t = \sum_{i=0}^{n-1} H_{t_i} \mathbf{1}_{(t_i, t_{i+1}]}(t)$

**이토 등거리**: $\mathbb{E}\left[\left(\int_0^T H_s dW_s\right)^2\right] = \mathbb{E}\left[\int_0^T H_s^2 ds\right]$

**이토 공식**: $df(X_t) = f'(X_t)dX_t + \frac{1}{2}f''(X_t)d\langle X \rangle_t$

**Stratonovich 적분**: $\int H_s \circ dW_s = \int H_s dW_s + \frac{1}{2}\int d\langle H, W \rangle_s$

### 18.2 Malliavin 미분

**Malliavin 도함수**: $D_t X = \lim_{h \to 0} \frac{X(\omega + h\mathbf{1}_{[t,\infty)}) - X(\omega)}{h}$

**Sobolev 공간**: $\mathbb{D}^{1,2} = \{X : \mathbb{E}[X^2] + \mathbb{E}[\|DX\|_H^2] < \infty\}$

**적분 by parts**: $\mathbb{E}[XF'(Y)] = \mathbb{E}[F(Y)\delta(X)]$ where $\delta$는 Skorokhod 적분

**Clark-Ocone 공식**: $X = \mathbb{E}[X] + \int_0^T \mathbb{E}[D_t X | \mathcal{F}_t] dW_t$

### 18.3 확률미분방정식

**SDE**: $dX_t = b(t, X_t)dt + \sigma(t, X_t)dW_t$

**존재성과 유일성**: Lipschitz 조건

**강해 vs 약해**: 경로별 성질 vs 분포적 성질

**Girsanov 정리**: 측도 변환과 drift 변경

---

## 19. 무한히 나누어지는 분포

### 19.1 Lévy 과정

**정의**: 독립정상증분을 갖는 확률과정

**Lévy-Khintchine 표현**: 
$$\phi_t(\xi) = \exp\left(it\gamma\xi - \frac{1}{2}t\sigma^2\xi^2 + t\int (e^{i\xi x} - 1 - i\xi x\mathbf{1}_{|x| \leq 1}) \nu(dx)\right)$$

**Lévy 측도**: $\nu$는 $\{0\}$에서 0이고 $\int (1 \wedge |x|^2) \nu(dx) < \infty$

**점프**: Poisson 랜덤 측도로 모델링

### 19.2 안정분포

**정의**: $X_1 + \cdots + X_n \stackrel{d}{=} n^{1/\alpha} X + b_n$

**특성함수**: $\phi(t) = \exp(it\mu - |ct|^\alpha(1 - i\beta \text{sign}(t)\tan(\pi\alpha/2)))$

**안정성 지수**: $\alpha \in (0, 2]$

**특별한 경우**: 
- $\alpha = 2$: 가우시안
- $\alpha = 1$: 코시분포
- $\alpha = 1/2$: Lévy 분포

### 19.3 자기유사과정

**정의**: $\{X_{ct}\} \stackrel{d}{=} \{c^H X_t\}$ for some $H > 0$

**Hurst 지수**: $H$

**분수 브라운 운동**: $H \neq 1/2$인 자기유사 가우시안 과정

**장기기억**: $H > 1/2$일 때 자기상관함수의 느린 감소

---

## 20. 현대적 발전과 응용

### 20.1 확률적 편미분방정식

**SPDE**: $\frac{\partial u}{\partial t} = \mathcal{L}u + \xi(t, x)$ where $\xi$는 시공간 노이즈

**KPZ 방정식**: $(1+1)$차원 성장과정

**Anderson 모델**: 랜덤 포텐셜에서의 확산

**확률적 Navier-Stokes**: 난류의 확률적 모델링

### 20.2 확률적 균질화

**랜덤 매질**: 확률적 계수를 갖는 PDE

**중심극한정리**: 효과적 확산계수

**Green 함수**: 랜덤 환경에서의 전파

**퍼콜레이션 이론**: 랜덤 그래프에서의 연결성

### 20.3 금융수학의 확률론

**Black-Scholes**: 기하 브라운 운동 모델

**Lévy 모델**: 점프를 포함하는 자산 모델

**확률적 변동성**: Heston, SABR 모델

**신용위험**: 강도과정, 생존분석

### 20.4 기계학습과 확률론

**베이지안 학습**: 사전분포와 사후분포

**Gaussian process**: 함수에 대한 사전분포

**MCMC**: 마르코프 체인 몬테카를로

**변분 베이즈**: 평균장 근사

---

## 결론

고급 확률론은 **현대 데이터 과학과 AI의 수학적 토대**가 되었습니다.

**이론적 엄밀성**:
- 측도론을 통한 확률의 공리적 정의
- 극한정리들의 정확한 조건과 증명
- 확률과정의 경로 성질과 분포적 성질

**계산적 방법론**:
- 마틴게일 이론을 통한 최적정지 문제
- 확률적 적분과 SDE의 수치해법
- 몬테카를로 방법과 중요도 표집

**응용의 다양성**:
- 금융: 옵션 가격결정, 위험 관리
- 생물학: 진화과정, 개체군 동역학
- 물리학: 브라운 운동, 확률적 역학
- 공학: 신호처리, 통신이론, 제어시스템

**현대적 중요성**:
- 빅데이터: 대수의 법칙과 중심극한정리
- AI: 베이지안 추론과 불확실성 정량화
- 금융: 고빈도 거래와 위험 측정
- 과학: 노이즈가 있는 시스템의 모델링

고급 확률론에서 배운 **측도론적 사고와 확률과정 이론**은 Day 65에서 다룰 **확률과정론과 마틴게일 이론**으로 자연스럽게 이어지며, 더 나아가 **현대 확률론의 모든 분야**의 기초가 됩니다.

고급 확률론은 **수학의 추상성과 현실의 불확실성**을 연결하는 20세기 수학의 위대한 성취입니다. 콜모고로프의 공리적 확률론에서 시작되어, 21세기에는 **인공지능의 불확실성 처리**와 **빅데이터의 통계적 추론**의 핵심 도구가 되었습니다. 우연성을 **엄밀한 수학적 대상**으로 만든 확률론은, 이제 **예측 불가능한 세상에서 최적의 의사결정**을 내리는 인간의 가장 강력한 도구가 되었습니다.