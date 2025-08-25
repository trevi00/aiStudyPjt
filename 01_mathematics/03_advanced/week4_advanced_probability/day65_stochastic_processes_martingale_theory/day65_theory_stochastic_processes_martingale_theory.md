# Day 65: 확률과정론과 마팅게일 심화 (Stochastic Processes and Advanced Martingale Theory)
## Week 4: 확률론 심화 (Advanced Probability Theory)

### 개요
확률과정론과 마팅게일 이론은 **시간에 따라 변화하는 불확실성을 수학적으로 모델링**하는 핵심 분야입니다. **필터링**, **적응 과정**, **예측가능성**, **정지시간**, **선택정리**, **분해정리**, **변분**, **브라운 운동**, **포아송 과정**, **레비 과정**, **확산과정**, **점프-확산**, **국소 마팅게일**, **세미마팅게일** 등의 개념들이 **금융수학**, **신호처리**, **제어이론**, **생물학**, **물리학**에서 핵심적인 역할을 합니다. **이토 적분**, **확률미분방정식**, **기론 공식**, **페이먼-카츠 공식**, **마르코프 성질**, **강마르코프 성질**, **재생성질** 등을 통해 **실시간 의사결정**, **최적투자**, **리스크 관리**, **신호 추정**, **생물 진화 모델링** 등의 현대적 응용을 가능하게 합니다.

---

## 1. 확률과정의 일반 이론

### 1.1 확률과정의 정의와 유한차원 분포

**확률과정**: $\{X_t\}_{t \in T}$는 확률공간 $(\Omega, \mathcal{F}, P)$에서 상태공간 $S$로의 함수군

**유한차원 분포**: $F_{t_1,\ldots,t_n}(x_1,\ldots,x_n) = P(X_{t_1} \leq x_1, \ldots, X_{t_n} \leq x_n)$

**콜모고로프 일관성 조건**:
- **대칭성**: $F_{t_{\pi(1)},\ldots,t_{\pi(n)}}(x_{\pi(1)},\ldots,x_{\pi(n)}) = F_{t_1,\ldots,t_n}(x_1,\ldots,x_n)$
- **일관성**: $F_{t_1,\ldots,t_n}(x_1,\ldots,x_n,\infty) = F_{t_1,\ldots,t_{n-1}}(x_1,\ldots,x_{n-1})$

**콜모고로프 확장 정리**: 일관된 유한차원 분포 ⇒ 확률과정 존재

### 1.2 경로의 성질과 수정

**경로의 성질**:
- **연속성**: $t \mapsto X_t(\omega)$ 연속 a.s.
- **우연속**: $\lim_{s \downarrow t} X_s = X_t$ a.s.
- **좌극한 존재**: $X_{t-} = \lim_{s \uparrow t} X_s$ 존재 a.s.

**구별불가능성**: $P(X_t = Y_t \text{ for all } t) = 1$

**수정 (Modification)**: $P(X_t = Y_t) = 1$ for all $t$

**카당-니벤스 정리**: 우연속 수정의 존재조건

### 1.3 필터링과 적응성

**필터링**: $\{\mathcal{F}_t\}_{t \geq 0}$는 증가하는 σ-대수열
- $\mathcal{F}_s \subseteq \mathcal{F}_t$ for $s \leq t$
- $\mathcal{F}_{t+} = \bigcap_{s > t} \mathcal{F}_s$ (우연속)

**자연 필터링**: $\mathcal{F}_t^X = \sigma(X_s : s \leq t)$

**적응과정**: $X_t$가 $\mathcal{F}_t$-가측 for all $t$

**예측가능성**: $X$가 예측가능 ⟺ $\sigma(\mathcal{P})$-가측 where $\mathcal{P}$는 예측가능 σ-대수

---

## 2. 마팅게일 이론의 심화

### 2.1 마팅게일의 정의와 기본 성질

**마팅게일**: $E[X_{t+s} | \mathcal{F}_t] = X_t$ a.s. for all $s, t \geq 0$

**슈퍼마팅게일**: $E[X_{t+s} | \mathcal{F}_t] \leq X_t$ a.s.

**서브마팅게일**: $E[X_{t+s} | \mathcal{F}_t] \geq X_t$ a.s.

**Doob 분해**: 서브마팅게일 = 마팅게일 + 증가과정
$$X_t = M_t + A_t$$
여기서 $M_t$는 마팅게일, $A_t$는 예측가능 증가과정

### 2.2 정지시간과 선택정리

**정지시간**: $\tau: \Omega \to [0, \infty]$가 정지시간 ⟺ $\{\tau \leq t\} \in \mathcal{F}_t$ for all $t$

**정지된 과정**: $X^{\tau}_t = X_{t \wedge \tau}$

**선택정리 (Optional Sampling)**:
$\tau$가 유계 정지시간이면 $E[X_{\tau}] = E[X_0]$ (마팅게일의 경우)

**확장된 선택정리**: 
1. $\tau$가 a.s. 유한이고 $E[|X_{\tau}|] < \infty$
2. $X$가 균등가적분 마팅게일
3. $\tau$가 유계이거나 $X$가 유계

### 2.3 마팅게일 수렴정리

**상향횡단 부등식**: $E[U_T(a,b)] \leq \frac{E[(X_T - a)^+]}{b - a}$

**마팅게일 수렴정리**: $\sup_t E[|X_t|] < \infty$ ⇒ $X_t$ 수렴 a.s.

**균등가적분성**: $\lim_{c \to \infty} \sup_t E[|X_t| \mathbf{1}_{|X_t| > c}] = 0$

**폐집합성**: L¹-유계 마팅게일들의 집합은 균등가적분

### 2.4 마팅게일 부등식들

**Doob의 최대 부등식**: 
$$P\left(\max_{0 \leq s \leq t} |M_s| \geq \lambda\right) \leq \frac{E[|M_t|^p]}{\lambda^p}$$ for $p > 1$

**Burkholder-Davis-Gundy 부등식**:
$$c_p E[\langle M \rangle_t^{p/2}] \leq E[\max_{s \leq t} |M_s|^p] \leq C_p E[\langle M \rangle_t^{p/2}]$$

**Azuma-Hoeffding 부등식**: 유계차이 마팅게일
$$P(|M_n - M_0| \geq \lambda) \leq 2\exp\left(-\frac{\lambda^2}{2\sum_{i=1}^n c_i^2}\right)$$

**마팅게일 중심극한정리**: $\frac{M_n}{\sqrt{\langle M \rangle_n}} \Rightarrow N(0,1)$ (적절한 조건하에)

---

## 3. 이차변이와 확률적분

### 3.1 이차변이의 구조

**이차변이**: $\langle M \rangle_t = \lim_{\|\Pi\| \to 0} \sum_{i} (M_{t_{i+1}} - M_{t_i})^2$ (확률수렴)

**예측가능 이차변이**: $\langle M \rangle^p_t$는 $\langle M \rangle_t$의 예측가능 버전

**브라운 운동**: $\langle W \rangle_t = t$

**보상된 포아송 과정**: $\langle N - \lambda t \rangle_t = \lambda t$

### 3.2 이토 적분의 확장

**단순 예측가능 과정**: $H_t = \sum_{i} H_{t_i} \mathbf{1}_{(t_i, t_{i+1}]}$

**이토 적분**: $\int_0^t H_s dM_s = \lim \sum_i H_{t_i}(M_{t_{i+1}} - M_{t_i})$

**이토 등거리**: $E\left[\left(\int_0^t H_s dM_s\right)^2\right] = E\left[\int_0^t H_s^2 d\langle M \rangle_s\right]$

**국소성**: $\int H dM = \int H \mathbf{1}_{\{H \neq 0\}} dM$

### 3.3 세미마팅게일과 분해

**세미마팅게일**: $X = M + A$ (마팅게일 + 유한변이 적응과정)

**정준분해**: 연속 마팅게일 부분 + 예측가능 유한변이 부분

**Doob-Meyer 분해**: 서브마팅게일 = 마팅게일 + 증가 예측가능 과정

**지역적 특성**: 세미마팅게일은 국소적으로 유계변이

---

## 4. 포아송 과정과 점과정

### 4.1 포아송 과정의 성질

**단순 포아송 과정**: $\{N_t\}_{t \geq 0}$
- $N_0 = 0$
- 독립 증분: $N_{t+s} - N_s$ ⊥ $\mathcal{F}_s$
- $N_{t+s} - N_s \sim \text{Poisson}(\lambda s)$

**지수분포 대기시간**: $T_1, T_2 - T_1, \ldots$ i.i.d. $\sim \text{Exp}(\lambda)$

**다변수 포아송**: $\mathbb{E}[e^{i \sum u_j (N_{t_j} - N_{t_{j-1}})}] = \exp(\sum (t_j - t_{j-1})\lambda(e^{iu_j} - 1))$

### 4.2 복합 포아송 과정

**복합 포아송**: $X_t = \sum_{i=1}^{N_t} Y_i$ where $Y_i$ i.i.d. ⊥ $N_t$

**특성함수**: $\phi_{X_t}(u) = \exp(t\lambda(\phi_Y(u) - 1))$

**점프 측도**: $\nu(dx) = \lambda F_Y(dx)$

**레비 측도**: $\int_{|x| > 1} \nu(dx) < \infty$, $\int_{|x| \leq 1} x^2 \nu(dx) < \infty$

### 4.3 일반 점과정

**표시된 점과정**: $(T_i, X_i)$ where $T_i$는 도착시간, $X_i$는 표시

**강도 측도**: $\Lambda(dt \times dx) = \lambda(t, x) dt F(dx)$

**Hawkes 과정**: 자기자극성 점과정
$$\lambda_t = \mu + \int_0^t g(t - s) dN_s$$

**Cox 과정**: 확률적 강도를 갖는 포아송 과정

---

## 5. 브라운 운동의 심화 이론

### 5.1 브라운 운동의 마르코프 성질

**강마르코프 성질**: 정지시간에서의 조건부 독립성
$$P(X_{t+\tau} \in A | \mathcal{F}_{\tau}) = P^{X_{\tau}}(X_t \in A) \text{ on } \{\tau < \infty\}$$

**전이함수**: $p_t(x, A) = P^x(X_t \in A)$

**Chapman-Kolmogorov 방정식**: $p_{s+t}(x, A) = \int p_s(x, dy) p_t(y, A)$

**가역성**: $\pi(dx) p_t(x, dy) = \pi(dy) p_t(y, dx)$ (불변측도 $\pi$에 대해)

### 5.2 브라운 운동의 기하학적 성질

**프랙탈 차원**: Hausdorff 차원 = 2 (거의 확실히)

**지역 시간**: $L^x_t = \lim_{\epsilon \to 0} \frac{1}{2\epsilon} \int_0^t \mathbf{1}_{[x-\epsilon, x+\epsilon]}(W_s) ds$

**점유 시간 공식**: $\int_0^t f(W_s) ds = \int_{-\infty}^{\infty} f(x) L^x_t dx$

**Ray-Knight 정리**: 지역 시간의 분포 (제곱 베셀 과정)

### 5.3 브라운 운동의 변형들

**브라운 다리**: $B_t = W_t - \frac{t}{T} W_T$ (고정된 끝점)

**기하학적 브라운 운동**: $S_t = S_0 e^{(\mu - \sigma^2/2)t + \sigma W_t}$

**분수 브라운 운동**: $B^H_t$ with Hurst parameter $H \in (0, 1)$
- $E[B^H_t B^H_s] = \frac{1}{2}(|t|^{2H} + |s|^{2H} - |t-s|^{2H})$

**Ornstein-Uhlenbeck 과정**: $dX_t = -\theta X_t dt + \sigma dW_t$

---

## 6. 레비 과정과 무한분해성

### 6.1 레비 과정의 정의

**레비 과정**: $\{L_t\}_{t \geq 0}$
- $L_0 = 0$ a.s.
- 독립 증분: $L_{t+s} - L_s$ ⊥ $\sigma(L_u : u \leq s)$
- 정상 증분: $L_{t+s} - L_s \stackrel{d}{=} L_t$
- 확률적 연속성: $\lim_{h \to 0} P(|L_{t+h} - L_t| > \epsilon) = 0$

**예시**:
- 브라운 운동: 가우시안 레비 과정
- 포아송 과정: 복합 포아송은 점프를 갖는 레비 과정
- 감마 과정, 역가우시안 과정, α-안정과정

### 6.2 레비-킨친 공식

**특성함수**: 
$$\log \phi_t(u) = t \psi(u)$$

**레비-킨친 표현**:
$$\psi(u) = i\gamma u - \frac{1}{2}\sigma^2 u^2 + \int_{\mathbb{R} \setminus \{0\}} (e^{iux} - 1 - iux\mathbf{1}_{|x| \leq 1}) \nu(dx)$$

여기서:
- $\gamma \in \mathbb{R}$: 드리프트
- $\sigma^2 \geq 0$: 가우시안 성분
- $\nu$: 레비 측도 ($\int (1 \wedge |x|^2) \nu(dx) < \infty$)

### 6.3 점프 측도와 보상자

**점프**: $\Delta L_t = L_t - L_{t-}$

**점프 측도**: $\mu(dt, dx) = \sum_{s > 0} \mathbf{1}_{\{\Delta L_s \neq 0\}} \delta_{(s, \Delta L_s)}(dt, dx)$

**보상된 점프 측도**: $\tilde{\mu}(dt, dx) = \mu(dt, dx) - dt \nu(dx)$

**레비-이토 분해**:
$$L_t = \gamma t + \sigma W_t + \int_0^t \int_{|x| \leq 1} x \tilde{\mu}(ds, dx) + \int_0^t \int_{|x| > 1} x \mu(ds, dx)$$

---

## 7. 확산과정과 SDE

### 7.1 확률미분방정식

**SDE**: $dX_t = b(t, X_t) dt + \sigma(t, X_t) dW_t$

**강해**: $X_t = X_0 + \int_0^t b(s, X_s) ds + \int_0^t \sigma(s, X_s) dW_s$

**약해**: 확률법칙만 만족하는 해

**피카드 반복**: $X^{(n+1)}_t = X_0 + \int_0^t b(s, X^{(n)}_s) ds + \int_0^t \sigma(s, X^{(n)}_s) dW_s$

### 7.2 존재성과 유일성

**립시츠 조건**: 
$$|b(t,x) - b(t,y)| + |\sigma(t,x) - \sigma(t,y)| \leq L|x - y|$$

**선형성장 조건**:
$$|b(t,x)|^2 + |\sigma(t,x)|^2 \leq K(1 + |x|^2)$$

**Yamada-Watanabe 조건**: 경로별 유일성 ⟺ 강해 유일성

**약유일성**: 확률법칙의 유일성

### 7.3 이토 공식의 일반화

**다차원 이토 공식**:
$$df(t, X_t) = \frac{\partial f}{\partial t} dt + \sum_i \frac{\partial f}{\partial x_i} dX^i_t + \frac{1}{2} \sum_{i,j} \frac{\partial^2 f}{\partial x_i \partial x_j} d\langle X^i, X^j \rangle_t$$

**점프를 포함한 이토 공식**:
$$df(X_t) = \int_0^t f'(X_{s-}) dX_s + \frac{1}{2} \int_0^t f''(X_{s-}) d\langle X^c \rangle_s + \sum_{s \leq t} [f(X_s) - f(X_{s-}) - f'(X_{s-})\Delta X_s]$$

**Tanaka 공식**: $|W_t| = \int_0^t \text{sgn}(W_s) dW_s + L^0_t$

---

## 8. 마르코프 과정과 생성자

### 8.1 마르코프 과정의 일반 이론

**마르코프 성질**: $E[f(X_{t+s}) | \mathcal{F}_t] = E[f(X_{t+s}) | X_t]$ a.s.

**전이 반군**: $(P_t)_{t \geq 0}$
- $P_0 = I$
- $P_{s+t} = P_s P_t$ (반군성질)
- $\lim_{t \to 0} P_t = I$ (강연속성)

**무한소 생성자**: $Af = \lim_{t \to 0} \frac{P_t f - f}{t}$ (적절한 정의역에서)

**Hille-Yosida 정리**: $A$가 생성자 ⟺ resolvent 조건

### 8.2 확산과정의 생성자

**확산과정**: $dX_t = b(X_t) dt + \sigma(X_t) dW_t$

**생성자**: $Af(x) = b(x) f'(x) + \frac{1}{2} \sigma^2(x) f''(x)$

**Dynkin 공식**: $E_x[f(X_{\tau})] = f(x) + E_x\left[\int_0^{\tau} Af(X_s) ds\right]$

**Feynman-Kac 공식**: 
$$u(t,x) = E_x[f(X_T) e^{-\int_t^T c(X_s) ds}]$$
은 PDE $\frac{\partial u}{\partial t} + Au - cu = 0$의 해

### 8.3 경계 이론

**killing**: $\zeta = \inf\{t > 0 : X_t \notin D\}$ (정의역 탈출 시간)

**반사**: 경계에서의 즉시 반사

**흡수**: 경계에 도달하면 정지

**Robin 경계조건**: $\alpha u + \beta \frac{\partial u}{\partial n} = 0$

---

## 9. 점프-확산과정

### 9.1 점프-확산 SDE

**일반형**: $dX_t = b(t, X_{t-}) dt + \sigma(t, X_{t-}) dW_t + \int c(t, X_{t-}, z) \tilde{\mu}(dt, dz)$

여기서 $\tilde{\mu}$는 보상된 포아송 임의측도

**Merton 점프-확산**: 
$$dS_t = \mu S_t dt + \sigma S_t dW_t + S_{t-} \int (\alpha z - 1) \mu(dt, dz)$$

**Kou 모델**: 이중지수 점프분포

**Variance Gamma**: 감마 시간 변화된 브라운 운동

### 9.2 점프의 보상과 적분표현

**작은 점프의 보상**: $\int_{|z| \leq 1} z \tilde{\mu}(dt, dz)$

**큰 점프**: $\int_{|z| > 1} z \mu(dt, dz)$ (보상 불필요)

**예측가능 표현**: 마팅게일의 적분표현
$$M_t = M_0 + \int_0^t \xi_s dW_s + \int_0^t \int \eta(s, z) \tilde{\mu}(ds, dz)$$

### 9.3 점프과정의 특성화

**완전 단조성**: 무한분해가능분포의 특성화

**Bernstein 함수**: $\psi$가 Bernstein ⟺ $(-1)^n \psi^{(n)} \geq 0$

**subordination**: $X_t = W_{T_t}$ where $T_t$는 증가 레비 과정

**정상 증분의 재생성질**: 독립 증분의 결과

---

## 10. 가역시간과 Palm 측도

### 10.1 가역시간의 구조

**가역시간 (Reverse Time)**: $\tilde{X}_t = X_{T-t}$ for $t \in [0, T]$

**시간 대칭성**: $\{X_t\}$ ≡ $\{\tilde{X}_t\}$ in distribution

**상세균형**: $\pi(dx) p_t(x, dy) = \pi(dy) p_t(y, dx)$

**Kolmogorov 조건**: 가역성의 필요충분조건

### 10.2 Palm 측도와 정지점과정

**정지점과정**: 분포가 시간 이동에 불변

**Campbell 측도**: $C(A \times B) = E[\sum_{T_i \in A} \mathbf{1}_B(\theta_{T_i} X)]$

**Palm 측도**: $P^0(B) = \frac{C([0,1] \times B)}{\lambda}$

**Palm 공식**: $E[\sum f(T_i)] = \lambda E^0[\int_0^{1/\lambda} f(t) dt]$

### 10.3 에르고딕 이론과 정상성

**에르고딕성**: 불변사건이 확률 0 또는 1

**Birkhoff 에르고딕 정리**: $\frac{1}{T} \int_0^T f(X_t) dt \to E^{\pi}[f]$ a.s.

**mixing**: $\lim_{t \to \infty} |P(A \cap \theta^{-t} B) - P(A)P(B)| = 0$

**스펙트럼 표현**: 정상과정의 주파수 영역 분석

---

## 11. 확률측도의 약수렴

### 11.1 Prokhorov 정리와 조밀성

**조밀성**: 모든 $\epsilon > 0$에 대해 컴팩트 $K$가 존재하여 $\sup_n P_n(K^c) < \epsilon$

**Prokhorov 정리**: Polish 공간에서 조밀성 ⟺ 상대적 컴팩트성

**Arzelà-Ascoli**: 함수공간에서의 컴팩트성 특성화

**Skorokhod 표현**: 약수렴 ⇒ 거의 확실한 수렴 (적절한 공간에서)

### 11.2 함수공간에서의 수렴

**Skorokhod 공간**: $D[0, \infty)$ (우연속 좌극한 존재 함수들)

**Skorokhod 위상**: $d(x, y) = \inf_{\lambda} (\|\lambda - \text{id}\|_{\infty} \vee \|x - y \circ \lambda\|_{\infty})$

**연속함수 공간**: $C[0, \infty)$ with uniform topology on compacts

**함수적 중심극한정리**: 
$$\frac{1}{\sqrt{n}} \sum_{i=1}^{\lfloor nt \rfloor} (X_i - \mu) \Rightarrow \sigma W_t$$

### 11.3 불변원리

**Donsker 불변원리**: 임의보행 → 브라운 운동
$$W^{(n)}_t = \frac{1}{\sqrt{n}} S_{\lfloor nt \rfloor} \Rightarrow W_t$$

**연속 mapping 정리**: $g$ 연속 ⇒ $g(X_n) \Rightarrow g(X)$

**Skorokhod 임베딩**: 마팅게일을 브라운 운동으로 임베딩

**KMT 구성**: 강근사의 존재

---

## 12. 무한분해성과 안정분포

### 12.1 무한분해가능분포

**무한분해성**: $X \stackrel{d}{=} X_1^{(n)} + \cdots + X_n^{(n)}$ (모든 $n$에 대해)

**레비-킨친 표현**: 특성함수의 구조

**가우시안 성분**: $\sigma^2 \geq 0$

**점프 성분**: 레비 측도 $\nu$

**자기분해성**: $X \stackrel{d}{=} c X + Y$ where $Y$ ⊥ $X$, $0 < c < 1$

### 12.2 안정분포

**α-안정분포**: $\alpha \in (0, 2]$
$$\log \phi(u) = i\mu u - \gamma|u|^{\alpha}(1 - i\beta \text{sgn}(u) \tan(\pi\alpha/2))$$ for $\alpha \neq 1$

**특수한 경우**:
- $\alpha = 2$: 가우시안
- $\alpha = 1, \beta = 0$: 코시분포
- $\alpha = 1/2, \beta = 1$: Lévy 분포

**정의역 of attraction**: $S_n/a_n \Rightarrow X$ where $X$ is α-stable

**일반화 중심극한정리**: 안정분포로의 수렴

### 12.3 Lévy 과정의 분류

**Type I**: 가우시안 성분 지배
- 유한 변동
- 연속 경로

**Type II**: 큰 점프 지배
- 무한 변동
- 순수 점프

**Subordination**: $X_t = W_{T_t}$ where $T_t$는 증가 레비 과정

**시간 변화**: 확률적 시계를 통한 과정 변환

---

## 13. 마팅게일의 특성화와 표현

### 13.1 마팅게일 특성화 정리

**Lévy 특성화**: $W_t$가 브라운 운동 ⟺ $W_t$, $W_t^2 - t$ 마팅게일

**Dubins-Schwarz 정리**: 연속 국소 마팅게일의 시간 변화

**Knight-Meyer 정리**: 점프 마팅게일의 구조

**Davis 부등식**: $E[\max_t |M_t|^p] \sim E[|\langle M \rangle_{\infty}|^{p/2}]$

### 13.2 마팅게일 표현 정리

**Kunita-Watanabe 분해**: 
$$M = M^c + M^d$$
여기서 $M^c$는 연속부분, $M^d$는 순수 불연속부분

**예측가능 표현**: 
$$M_t = M_0 + \int_0^t \xi_s dW_s + \int_0^t \int \eta(s, z) \tilde{\mu}(ds, dz)$$

**Clark-Ocone 공식**: Malliavin calculus에서의 표현

**마팅게일 측도**: equivalent martingale measure

### 13.3 국소 마팅게일

**국소성**: $\tau_n \uparrow \infty$ a.s.인 정지시간들 with $M^{\tau_n}$ 마팅게일

**국소 특성**: 연속성, 순수 점프성의 국소화

**정칙성**: $E[\langle M \rangle_{\infty}] < \infty$ ⇒ 진짜 마팅게일

**Kazamaki 조건**: 지수 마팅게일의 정칙성

---

## 14. 포텐셜 이론과 과도함수

### 14.1 과도함수와 리졸벤트

**과도함수**: $P_t f(x) = E_x[f(X_t)]$

**리졸벤트**: $R_{\alpha} f(x) = \int_0^{\infty} e^{-\alpha t} P_t f(x) dt$ for $\alpha > 0$

**리졸벤트 방정식**: $R_{\alpha} - R_{\beta} = (\beta - \alpha) R_{\alpha} R_{\beta}$

**과도밀도**: $p_t(x, y) = \frac{dP_t(x, \cdot)}{dm}(y)$

### 14.2 Green 함수와 포텐셜

**Green 함수**: $G(x, y) = \int_0^{\infty} p_t(x, y) dt$

**과도성**: $\int_0^{\infty} P_t(x, \{x\}) dt < \infty$

**재귀성**: $\int_0^{\infty} P_t(x, \{x\}) dt = \infty$

**Harris 재귀성**: 모든 점으로의 복귀

### 14.3 마틴 경계와 극값 조화함수

**조화함수**: $Af = 0$

**과조화함수**: $Af \leq 0$

**마틴 경계**: 극값 조화함수의 적분 표현

**Poisson 적분**: 경계값 문제의 확률적 해

---

## 15. 확률해석과 PDE

### 15.1 Feynman-Kac 정리

**반선형 PDE**: 
$$\frac{\partial u}{\partial t} + \mathcal{L}u + V(x)u = 0$$

**확률적 표현**: 
$$u(t, x) = E_x\left[u(T, X_T) \exp\left(-\int_t^T V(X_s) ds\right)\right]$$

**슈뢰딩거 방정식**: 허수 포텐셜의 경우

**KPP 방정식**: 비선형성과 확률적 해석

### 15.2 후진 SDE와 비선형 기댓값

**후진 SDE**: 
$$dY_t = g(t, Y_t, Z_t) dt + Z_t dW_t, \quad Y_T = \xi$$

**비선형 기댓값**: $E^g[\xi] = Y_0$ (BSDE의 초기값)

**g-기댓값**: 위험 측도의 일반화

**동적 위험 측도**: 시간 일관성

### 15.3 확률제어와 게임

**HJB 방정식**: $\frac{\partial V}{\partial t} + \sup_u [\mathcal{L}^u V + f(x, u)] = 0$

**확률적 최적제어**: $\min E[\int_0^T f(X_t, u_t) dt + g(X_T)]$

**영 합 게임**: $\sup_u \inf_v E[\cdots]$

**평균장 게임**: 대칭적 플레이어들의 게임

---

## 16. 확률적 편미분방정식

### 16.1 SPDE의 기본 형태

**확률적 열방정식**: 
$$\frac{\partial u}{\partial t} = \Delta u + f(u) + \sigma(u) \dot{W}$$

**KPZ 방정식**: $\frac{\partial h}{\partial t} = \nu \Delta h + \frac{\lambda}{2}|\nabla h|^2 + \eta$

**확률적 Navier-Stokes**: 유체역학의 확률적 모델

**Anderson 모델**: 확률적 포텐셜의 파동방정식

### 16.2 노이즈의 종류

**space-time 백색잡음**: $\langle \dot{W}(t, x), \dot{W}(s, y) \rangle = \delta(t-s)\delta(x-y)$

**컬러드 노이즈**: 공간 상관성을 갖는 노이즈

**분수 노이즈**: 장기 기억 효과

**Lévy 노이즈**: 점프를 갖는 노이즈

### 16.3 해의 존재성과 정칙성

**온화한 해**: $u_t = S_t u_0 + \int_0^t S_{t-s} \sigma(u_s) dW_s$

**변분 방법**: 에너지 부등식

**Galerkin 근사**: 유한차원 근사

**정칙성**: Sobolev 공간에서의 해의 매끄러움

---

## 17. 큰 편차와 거친 경로

### 17.1 확률과정의 대편차

**Schilder 정리**: 브라운 운동의 대편차
$$I(f) = \frac{1}{2} \int_0^T |\dot{f}(t)|^2 dt$$ if $f$ absolutely continuous

**Freidlin-Wentzell 이론**: 작은 노이즈의 대편차

**동작 함수**: 최가능경로의 특성화

**WKB 근사**: 지수적 점근적 전개

### 17.2 거친 경로 이론

**거친 경로**: 확률론 없는 SDE 이론

**Young 적분**: $p + q > 1$인 $p$-변이와 $q$-변이 함수

**반복 적분**: $\int_s^t X_u \otimes dY_u$

**RDE**: 거친 미분방정식

### 17.3 Malliavin 계산법

**Malliavin 미분**: $D_t F = \lim_{h \to 0} \frac{F(\cdot + h \mathbf{1}_{[t, \infty)}) - F(\cdot)}{h}$

**Skorokhod 적분**: $\delta(u) = \int_0^T u_t dW_t - \int_0^T (D_t u_t) dt$

**적분 by parts**: $E[F \delta(u)] = E[\langle DF, u \rangle_{\mathcal{H}}]$

**밀도의 존재**: Hörmander 조건

---

## 18. 재정가격과 금융수학

### 18.1 무차익과 마팅게일 측도

**무차익 조건**: equivalent martingale measure 존재

**Girsanov 정리**: 측도 변환과 드리프트 제거
$$\frac{dQ}{dP}\Big|_{\mathcal{F}_T} = \exp\left(-\int_0^T \theta_s dW_s - \frac{1}{2}\int_0^T \theta_s^2 ds\right)$$

**Radon-Nikodym 과정**: $Z_t = E\left[\frac{dQ}{dP} \Big| \mathcal{F}_t\right]$

**Novikov 조건**: $E[\exp(\frac{1}{2}\int_0^T \theta_s^2 ds)] < \infty$

### 18.2 완전성과 헤지

**완전시장**: 모든 청구권이 복제 가능

**헤지 전략**: $V_t = V_0 + \int_0^t \xi_s dS_s$

**PDE 접근**: Black-Scholes 방정식
$$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + rS \frac{\partial V}{\partial S} - rV = 0$$

**확률적 표현**: $V_t = E_Q[e^{-r(T-t)} V_T | \mathcal{F}_t]$

### 18.3 불완전시장과 슈퍼헤지

**마찰**: 거래비용, 포트폴리오 제약

**슈퍼헤지 가격**: $\sup_{Q \in \mathcal{Q}} E_Q[e^{-rT} H]$

**유틸리티 무차별 가격**: 유틸리티 극대화 관점

**편미분 헤지**: 델타, 감마, 베가, 세타, 로우

---

## 19. 필터링과 상태추정

### 19.1 칼만 필터링

**선형 시스템**: 
$$dX_t = A_t X_t dt + B_t dW_t^1$$
$$dY_t = C_t X_t dt + D_t dW_t^2$$

**칼만 필터**: $\hat{X}_t = E[X_t | \mathcal{F}_t^Y]$

**리카티 방정식**: 공분산의 진화
$$\dot{\Sigma}_t = A_t \Sigma_t + \Sigma_t A_t^T + B_t B_t^T - \Sigma_t C_t^T D_t^{-2} C_t \Sigma_t$$

**혁신과정**: $\nu_t = dY_t - C_t \hat{X}_t dt$

### 19.2 비선형 필터링

**Zakai 방정식**: 비정규화 조건부 밀도
$$d\rho_t = \mathcal{L}^* \rho_t dt + \rho_t h(x) dY_t$$

**Kushner-Stratonovich 방정식**: 정규화된 조건부 밀도

**입자 필터**: 몬테카를로 근사

**확장 칼만 필터**: 선형화 근사

### 19.3 변분 방법과 최적 필터링

**Wonham 필터**: 유한 상태공간

**Duncan-Mortensen-Zakai**: 무한차원 필터링 방정식

**robust 필터링**: 모델 불확실성 하에서

**adaptive 필터링**: 미지 모수의 동시 추정

---

## 20. 극한정리의 일반화

### 20.1 함수적 극한정리

**불변원리의 일반화**: 일반 상태공간에서

**의존적 과정**: 마팅게일 차이, 혼합 과정

**다변수 불변원리**: 벡터값 과정

**조건부 불변원리**: 랜덤 환경에서

### 20.2 점과정의 극한정리

**희소 사건의 포아송 근사**: 
$$\sum_{i=1}^n \mathbf{1}_{A_i^{(n)}} \Rightarrow \text{Poisson}(\lambda)$$

**복합 포아송 근사**: 점들의 크기까지 고려

**안정 점과정**: α-안정 레비 과정의 점프

**클러스터링**: 클러스터 포아송 과정

### 20.3 임의 환경에서의 극한정리

**랜덤 매질**: 불규칙한 환경에서의 확산

**quenched vs annealed**: 환경 고정 vs 환경 평균

**균질화**: 다중스케일 극한

**KPZ 보편성**: 계면 성장의 보편적 행동

---

## 21. 확률적 해석과 편미분방정식

### 21.1 확산 근사와 중심극한정리

**불변원리**: 이산 과정 → 확산과정
$$X_t^{(n)} = \frac{1}{\sqrt{n}} S_{\lfloor nt \rfloor} \Rightarrow \sigma W_t$$

**강근사**: Skorokhod 임베딩, KMT 구성

**확산 근사의 오차**: Berry-Esseen 유형 결과

**다차원**: 벡터값 확산으로의 수렴

### 21.2 비선형 확률론

**McKean-Vlasov**: 평균장 상호작용
$$dX_t = b(X_t, \mu_t) dt + \sigma(X_t, \mu_t) dW_t$$
여기서 $\mu_t$는 $X_t$의 법칙

**propagation of chaos**: $N$-입자계 → 평균장

**Wasserstein 거리**: 확률측도들의 거리

**gradient flow**: Wasserstein 공간에서의 기울기 흐름

### 21.3 확률적 동질화

**다중스케일**: $X^{\epsilon}_t = X(t, t/\epsilon)$

**평균화 원리**: 빠른 변수의 평균화

**균질화된 계수**: 효과적 매질의 성질

**corrector**: 다중스케일 전개의 보정항

---

## 22. 양자확률과 비가환 확률론

### 22.1 양자 확률공간

**양자 확률공간**: $(A, \phi)$ where $A$는 C*-대수, $\phi$는 상태

**GNS 구성**: 표현 공간의 구성

**양자 독립성**: 텐서 곱 구조

**양자 조건부 기댓값**: $E[X | B] = P_B X P_B$ (적절한 의미에서)

### 22.2 양자 마팅게일

**양자 필터링**: $\mathcal{A}_t \subseteq \mathcal{A}_{t+s}$

**양자 마팅게일**: $E_t[X_{t+s}] = X_t$

**양자 이토 적분**: $\int X_s dY_s$

**Hudson-Parthasarathy 방정식**: 양자 SDE

### 22.3 자유확률과 무작위행렬

**자유 독립성**: $E[(AB)^n] \neq E[A^n]E[B^n]$ (일반적으로)

**R-변환**: 자유 가법의 특성화

**Wigner 반원법칙**: 무작위 대칭행렬의 스펙트럼

**Marchenko-Pastur**: 표본공분산행렬

---

## 23. 현대적 발전과 응용

### 23.1 확률적 부분미분방정식

**Walsh 방정식**: 공간-시간 백색잡음

**stochastic quantization**: 양자장론의 확률적 구성

**Kardar-Parisi-Zhang**: 인터페이스 성장

**정칙 구조**: solution theory for rough equations

### 23.2 무한차원 해석

**cylinder 측도**: 무한차원 공간의 측도

**Gaussian 측도**: Hilbert 공간에서

**Cameron-Martin 공간**: 측도의 절대연속성

**Malliavin calculus**: 무한차원 미분

### 23.3 확률론과 기계학습

**확률적 최적화**: SGD의 이론적 분석

**Langevin dynamics**: $dX_t = -\nabla V(X_t) dt + \sqrt{2} dW_t$

**Neural SDE**: 신경망의 연속시간 해석

**Wasserstein GAN**: 최적 수송과 생성모델

---

## 결론

확률과정론과 마팅게일 이론은 **현대 확률론의 중추**가 되었습니다.

**수학적 아름다움**:
- 측도론과 함수해석학의 완벽한 결합
- 이산과 연속, 유한과 무한의 통일
- 대칭성과 변환의 깊은 구조

**이론적 통찰**:
- 시간의 방향성과 정보의 흐름
- 불확실성의 분해와 예측가능성
- 독립성에서 의존성으로의 확장

**실용적 혁신**:
- 금융공학의 수학적 토대
- 신호처리와 제어이론
- 생물학적 진화와 개체군 동역학
- 물리학의 확률적 모델링

**현대적 연결**:
- 기계학습과 확률적 최적화
- 빅데이터와 스트리밍 알고리즘
- 양자역학과 양자 확률론
- 평균장 이론과 복잡계

확률과정론에서 배운 **시간적 의존성과 조건부 구조**는 Day 66에서 다룰 **측도론적 확률론과 르베그 적분**의 정교한 토대가 되며, 더 나아가 **현실 세계의 모든 동적 불확실성**을 수학적으로 이해하고 예측하는 강력한 도구가 됩니다.

마팅게일과 확률과정은 **시간과 정보의 수학**입니다. 도박에서 시작된 공정한 게임의 개념이 20세기에 **금융시장의 효율성**과 **양자역학의 측정이론**, **생명체의 진화과정**, **인공지능의 학습동역학**까지 설명하는 통합 이론으로 발전했습니다. **예측 불가능한 미래와 축적되는 정보** 사이의 미묘한 균형을 포착하는 마팅게일 이론은, **불확실성을 다루는 인간의 지혜**를 수학적으로 형식화한 현대 문명의 가장 정교한 도구입니다.