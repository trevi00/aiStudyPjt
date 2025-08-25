# Day 66: 측도론적 확률론과 르베그 적분 (Measure-Theoretic Probability and Lebesgue Integration)
## Week 4: 확률론 심화 (Advanced Probability Theory)

### 개요
측도론적 확률론과 르베그 적분은 **현대 확률론의 엄밀한 기초**를 제공하는 핵심 분야입니다. **측도**, **가측함수**, **적분**, **수렴정리**, **곱측도**, **푸비니 정리**, **라돈-니코딤 정리**, **조건부 기댓값**, **마팅게일의 측도론적 구조**, **확률측도의 변환**, **절대연속성**, **특이성**, **르베그 분해**, **Hahn 분해** 등의 개념들이 **확률과정**, **확률적분**, **확률미분방정식**, **통계적 추론**, **정보이론**의 이론적 토대가 됩니다. **Borel-Cantelli 보조정리**, **0-1 법칙**, **강대수법칙**, **마팅게일 수렴**, **약수렴**, **조밀성** 등을 통해 **빅데이터 분석**, **금융수학**, **신호처리**, **기계학습**의 수학적 정당성을 보장합니다.

---

## 1. 측도론의 기초

### 1.1 σ-대수와 가측공간

**σ-대수**: $\mathcal{F} \subseteq 2^{\Omega}$
- $\Omega \in \mathcal{F}$
- $A \in \mathcal{F} \Rightarrow A^c \in \mathcal{F}$
- $A_1, A_2, \ldots \in \mathcal{F} \Rightarrow \bigcup_{n=1}^{\infty} A_n \in \mathcal{F}$

**생성된 σ-대수**: $\sigma(\mathcal{C}) = \bigcap \{\mathcal{F} : \mathcal{C} \subseteq \mathcal{F}, \mathcal{F} \text{ is σ-algebra}\}$

**Borel σ-대수**: $\mathcal{B}(\mathbb{R}) = \sigma(\text{open sets})$

**곱 σ-대수**: $\mathcal{F}_1 \otimes \mathcal{F}_2 = \sigma(\{A_1 \times A_2 : A_i \in \mathcal{F}_i\})$

### 1.2 측도의 정의와 성질

**측도**: $\mu: \mathcal{F} \to [0, \infty]$
- $\mu(\emptyset) = 0$
- **σ-가법성**: $\mu\left(\bigcup_{n=1}^{\infty} A_n\right) = \sum_{n=1}^{\infty} \mu(A_n)$ (disjoint $A_n$)

**유한측도**: $\mu(\Omega) < \infty$

**확률측도**: $P(\Omega) = 1$

**σ-유한측도**: $\Omega = \bigcup_{n=1}^{\infty} A_n$ with $\mu(A_n) < \infty$

### 1.3 측도의 연속성과 근사

**아래에서 연속**: $A_n \uparrow A \Rightarrow \mu(A_n) \uparrow \mu(A)$

**위에서 연속**: $A_n \downarrow A, \mu(A_1) < \infty \Rightarrow \mu(A_n) \downarrow \mu(A)$

**외부 측도**: $\mu^*(E) = \inf\left\{\sum \mu(A_n) : E \subseteq \bigcup A_n, A_n \in \mathcal{F}\right\}$

**Carathéodory 정리**: 외부측도로부터 측도의 확장

---

## 2. 가측함수와 적분

### 2.1 가측함수의 구조

**가측함수**: $f: (\Omega, \mathcal{F}) \to (\mathbb{R}, \mathcal{B})$
$$f^{-1}(B) \in \mathcal{F} \text{ for all } B \in \mathcal{B}$$

**단순함수**: $s = \sum_{i=1}^n a_i \mathbf{1}_{A_i}$ where $A_i \in \mathcal{F}$ disjoint

**근사 정리**: 비음 가측함수는 단조증가하는 단순함수들로 근사 가능

**연속함수와의 관계**: $C(\mathbb{R}) \subseteq \mathcal{B}(\mathbb{R})$-가측함수

### 2.2 르베그 적분의 구성

**단순함수의 적분**: $\int s d\mu = \sum_{i=1}^n a_i \mu(A_i)$

**비음함수의 적분**: $\int f d\mu = \sup\left\{\int s d\mu : 0 \leq s \leq f, s \text{ simple}\right\}$

**일반함수의 적분**: $\int f d\mu = \int f^+ d\mu - \int f^- d\mu$ (둘 다 유한일 때)

**적분가능성**: $\int |f| d\mu < \infty$

### 2.3 적분의 기본 성질

**단조성**: $f \leq g$ a.e. $\Rightarrow \int f d\mu \leq \int g d\mu$

**선형성**: $\int (af + bg) d\mu = a\int f d\mu + b\int g d\mu$

**삼각부등식**: $\left|\int f d\mu\right| \leq \int |f| d\mu$

**적분과 측도의 관계**: $\int_A f d\mu = \int f \mathbf{1}_A d\mu$

---

## 3. 수렴정리들

### 3.1 단조수렴정리

**단조수렴정리 (MCT)**: $0 \leq f_n \uparrow f$ a.e. $\Rightarrow \int f_n d\mu \uparrow \int f d\mu$

**Fatou 보조정리**: $\int \liminf f_n d\mu \leq \liminf \int f_n d\mu$ (비음함수)

**응용**: 급수와 적분의 교환
$$\int \sum_{n=1}^{\infty} f_n d\mu = \sum_{n=1}^{\infty} \int f_n d\mu$$ (비음함수)

### 3.2 지배수렴정리

**지배수렴정리 (DCT)**: $f_n \to f$ a.e., $|f_n| \leq g$, $\int g d\mu < \infty$ 
$$\Rightarrow \int f_n d\mu \to \int f d\mu$$

**균등가적분성**: $\lim_{c \to \infty} \sup_n \int_{|f_n| > c} |f_n| d\mu = 0$

**Vitali 수렴정리**: 균등가적분 + a.e. 수렴 ⇒ L¹ 수렴

### 3.3 응용과 반례

**연속성**: $\mu(A_n) \to 0$ + 균등가적분 ⇒ $\int_{A_n} f d\mu \to 0$

**반례들**: DCT 조건들의 필요성
- 지배함수 없이: $f_n = n \mathbf{1}_{[0, 1/n]}$
- a.e. 수렴 없이: $f_n = \mathbf{1}_{[n, n+1]}$

---

## 4. 곱측도와 푸비니 정리

### 4.1 곱측도의 구성

**곱가측공간**: $(\Omega_1 \times \Omega_2, \mathcal{F}_1 \otimes \mathcal{F}_2)$

**직사각형**: $A_1 \times A_2$ where $A_i \in \mathcal{F}_i$

**곱측도**: $(\mu_1 \otimes \mu_2)(A_1 \times A_2) = \mu_1(A_1) \mu_2(A_2)$

**절편 (Section)**: $A_x = \{y : (x, y) \in A\}$, $A^y = \{x : (x, y) \in A\}$

### 4.2 푸비니-토넬리 정리

**토넬리 정리**: $f \geq 0$ 가측 ⇒
$$\int f d(\mu_1 \otimes \mu_2) = \int \left(\int f(x, y) \mu_2(dy)\right) \mu_1(dx)$$

**푸비니 정리**: $\int |f| d(\mu_1 \otimes \mu_2) < \infty$ ⇒ 위 등식 성립

**반례**: 절대적분불가능하지만 반복적분 존재하는 경우

### 4.3 곱공간에서의 측도론

**convolution**: $(f * g)(x) = \int f(x - y) g(y) dy$

**Young 부등식**: $\|f * g\|_r \leq \|f\|_p \|g\|_q$ where $\frac{1}{r} = \frac{1}{p} + \frac{1}{q} - 1$

**근사단위**: $\phi_n * f \to f$ 적절한 조건하에

---

## 5. 라돈-니코딤 정리와 측도의 분해

### 5.1 절대연속성과 특이성

**절대연속**: $\nu \ll \mu$ ⟺ $\mu(A) = 0 \Rightarrow \nu(A) = 0$

**특이성**: $\nu \perp \mu$ ⟺ $\exists A: \mu(A) = 0, \nu(A^c) = 0$

**동치성**: $\nu \sim \mu$ ⟺ $\nu \ll \mu$ and $\mu \ll \nu$

### 5.2 라돈-니코딤 정리

**라돈-니코딤 정리**: $\nu \ll \mu$ (σ-유한) ⇒ $\exists f \geq 0$ 가측 s.t.
$$\nu(A) = \int_A f d\mu \text{ for all } A \in \mathcal{F}$$

**라돈-니코딤 도함수**: $f = \frac{d\nu}{d\mu}$

**유일성**: a.e. 의미에서 유일

**연쇄법칙**: $\frac{d\nu}{d\lambda} = \frac{d\nu}{d\mu} \frac{d\mu}{d\lambda}$ a.e.

### 5.3 르베그 분해

**르베그 분해**: $\nu = \nu_a + \nu_s$ where $\nu_a \ll \mu$, $\nu_s \perp \mu$

**Hahn 분해**: 부호측도 $\nu = \nu^+ - \nu^-$

**Jordan 분해**: $|\nu| = \nu^+ + \nu^-$ (전변이)

**상호 특이성**: $\nu^+ \perp \nu^-$

---

## 6. 조건부 기댓값과 조건부 확률

### 6.1 조건부 기댓값의 존재성

**조건부 기댓값**: $E[X | \mathcal{G}]$는 다음을 만족하는 $\mathcal{G}$-가측함수
$$\int_A E[X | \mathcal{G}] dP = \int_A X dP \text{ for all } A \in \mathcal{G}$$

**존재성**: 라돈-니코딤 정리의 결과

**유일성**: a.s. 의미에서

**기본 성질**:
- $E[E[X | \mathcal{G}]] = E[X]$
- $X$ $\mathcal{G}$-가측 ⇒ $E[X | \mathcal{G}] = X$
- $E[E[X | \mathcal{G}] | \mathcal{H}] = E[X | \mathcal{H}]$ if $\mathcal{H} \subseteq \mathcal{G}$

### 6.2 조건부 확률과 정칙성

**조건부 확률**: $P(A | \mathcal{G}) = E[\mathbf{1}_A | \mathcal{G}]$

**정칙 조건부 확률**: $P(\cdot | \mathcal{G})(\omega)$는 각 $\omega$에 대해 확률측도

**disintegration**: $P(dx, dy) = P^x(dy) P_X(dx)$

**Ionescu-Tulcea 정리**: 조건부 측도의 곱

### 6.3 조건부 독립성

**조건부 독립**: $P(A \cap B | \mathcal{G}) = P(A | \mathcal{G}) P(B | \mathcal{G})$ a.s.

**마르코프 성질**: $E[f(X_{n+1}) | \mathcal{F}_n] = E[f(X_{n+1}) | X_n]$

**exchangeability**: $P((X_1, \ldots, X_n) \in A) = P((X_{\pi(1)}, \ldots, X_{\pi(n)}) \in A)$

**de Finetti 정리**: 무한 교환가능 ⇒ 조건부 독립

---

## 7. 확률측도의 수렴

### 7.1 측도의 수렴 개념들

**전변이 수렴**: $\|\mu_n - \mu\|_{TV} = \sup_A |\mu_n(A) - \mu(A)| \to 0$

**약수렴**: $\int f d\mu_n \to \int f d\mu$ for all bounded continuous $f$

**Portmanteau 정리**: 다음은 동치
- $\mu_n \Rightarrow \mu$ (약수렴)
- $\limsup \mu_n(F) \leq \mu(F)$ for all closed $F$
- $\liminf \mu_n(G) \geq \mu(G)$ for all open $G$
- $\mu_n(A) \to \mu(A)$ for all $\mu$-continuity sets $A$

### 7.2 조밀성과 Prokhorov 정리

**조밀성**: $\{\mu_n\}$이 조밀 ⟺ 모든 $\epsilon > 0$에 대해 컴팩트 $K$ s.t. $\sup_n \mu_n(K^c) < \epsilon$

**Prokhorov 정리**: Polish 공간에서 조밀성 ⟺ 상대적 컴팩트성

**Lévy 연속성 정리**: 특성함수의 점별 수렴 ⟺ 분포의 약수렴

**Skorokhod 표현**: 약수렴하는 측도들의 a.s. 수렴하는 표현

### 7.3 측도의 위상

**약위상**: 약수렴에 의해 정의되는 위상

**Wasserstein 거리**: $W_p(\mu, \nu) = \left(\inf_{\gamma} \int |x - y|^p \gamma(dx, dy)\right)^{1/p}$

**Kantorovich-Rubinstein**: $W_1(\mu, \nu) = \sup_{f: \|f\|_{Lip} \leq 1} \left|\int f d\mu - \int f d\nu\right|$

**곡률-차원 조건**: 최적수송에서의 기하학적 조건

---

## 8. 확률론에서의 측도변환

### 8.1 Girsanov 정리

**절대연속 변환**: $\frac{dQ}{dP} = Z$ where $E[Z] = 1$, $Z > 0$ a.s.

**지수 마팅게일**: $Z_t = \exp\left(\int_0^t \theta_s dW_s - \frac{1}{2}\int_0^t \theta_s^2 ds\right)$

**Novikov 조건**: $E\left[\exp\left(\frac{1}{2}\int_0^T \theta_s^2 ds\right)\right] < \infty$

**드리프트 변환**: $dW^Q_t = dW^P_t + \theta_t dt$ under $Q$

### 8.2 Cameron-Martin 정리

**Cameron-Martin 공간**: $\mathcal{H} = \{h : h \text{ abs. cont.}, \int_0^T |\dot{h}|^2 dt < \infty\}$

**등가성**: $W(\cdot + h) \sim W(\cdot)$ iff $h \in \mathcal{H}$

**라돈-니코딤 도함수**: 
$$\frac{d\mu_h}{d\mu_0}(w) = \exp\left(\int_0^T \dot{h}(t) dw(t) - \frac{1}{2}\int_0^T |\dot{h}(t)|^2 dt\right)$$

**직교 여공간**: $\mathcal{H}^{\perp}$의 가우시안 측도는 서로 특이

### 8.3 마팅게일 측도변환

**equivalent martingale measure**: 무차익 조건

**마켓 가격의 위험**: $\lambda_t = \frac{\mu_t - r_t}{\sigma_t}$ (Sharpe ratio)

**minimal entropy measure**: $\min \int \log\frac{dQ}{dP} dQ$

**variance-optimal measure**: $\min E_Q\left[\left(\frac{dQ}{dP}\right)^2\right]$

---

## 9. 조건부 기댓값의 고급 이론

### 9.1 조건부 기댓값의 성질

**Jensen 부등식**: $\phi$ 볼록 ⇒ $\phi(E[X | \mathcal{G}]) \leq E[\phi(X) | \mathcal{G}]$ a.s.

**Hölder 부등식**: $E[|XY| | \mathcal{G}] \leq \|X\|_{L^p(\mathcal{G})} \|Y\|_{L^q(\mathcal{G})}$

**Minkowski 부등식**: $\|X + Y\|_{L^p(\mathcal{G})} \leq \|X\|_{L^p(\mathcal{G})} + \|Y\|_{L^p(\mathcal{G})}$

**smoothing property**: $E[E[X | \mathcal{G}] | \mathcal{H}] = E[X | \mathcal{H}]$ if $\mathcal{H} \subseteq \mathcal{G}$

### 9.2 조건부 기댓값의 수렴

**조건부 DCT**: $X_n \to X$ a.s., $|X_n| \leq Y$, $E[Y | \mathcal{G}] < \infty$ a.s.
$$\Rightarrow E[X_n | \mathcal{G}] \to E[X | \mathcal{G}]$$ a.s.

**조건부 MCT**: $0 \leq X_n \uparrow X$ a.s. ⇒ $E[X_n | \mathcal{G}] \uparrow E[X | \mathcal{G}]$ a.s.

**조건부 Fatou**: $E[\liminf X_n | \mathcal{G}] \leq \liminf E[X_n | \mathcal{G}]$ a.s.

### 9.3 마팅게일과 조건부 기댓값

**마팅게일 정의**: $E[X_{n+1} | \mathcal{F}_n] = X_n$ a.s.

**Doob 마팅게일**: $M_n = E[X | \mathcal{F}_n]$ where $X \in L^1$

**수렴성**: $M_n \to E[X | \mathcal{F}_{\infty}]$ a.s. and in $L^1$

**후진 마팅게일**: $\mathcal{F}_n \downarrow \mathcal{F}_{\infty}$ ⇒ $E[X | \mathcal{F}_n] \to E[X | \mathcal{F}_{\infty}]$

---

## 10. 독립성과 0-1 법칙

### 10.1 독립성의 측도론적 정의

**사건의 독립성**: $P(A \cap B) = P(A) P(B)$

**σ-대수의 독립성**: $P\left(\bigcap_{i \in I} A_i\right) = \prod_{i \in I} P(A_i)$ for $A_i \in \mathcal{F}_i$

**확률변수의 독립성**: $\sigma(X_i)$들이 독립

**π-λ 정리**: π-system에서의 독립성 ⇒ 생성된 σ-대수에서의 독립성

### 10.2 0-1 법칙들

**Kolmogorov 0-1 법칙**: 꼬리 σ-대수 $\mathcal{T} = \bigcap_{n=1}^{\infty} \sigma(X_n, X_{n+1}, \ldots)$
$$A \in \mathcal{T} \Rightarrow P(A) \in \{0, 1\}$$

**Hewitt-Savage 0-1 법칙**: 교환가능 수열의 대칭 사건

**Blumenthal 0-1 법칙**: $\mathcal{F}_{0+} = \bigcap_{t > 0} \mathcal{F}_t$ (브라운 운동)

**꼬리 사건의 예**: $\sum X_n$ 수렴, $\limsup X_n$, $\liminf \frac{S_n}{n}$

### 10.3 ergodic decomposition

**불변 σ-대수**: $\mathcal{I} = \{A : T^{-1}A = A\}$ where $T$는 변환

**ergodic**: $\mathcal{I}$가 자명 (mod 0)

**ergodic 분해**: $\mu = \int \mu_{\omega} \pi(d\omega)$ where $\mu_{\omega}$ ergodic

**점별 ergodic 정리**: $\frac{1}{n} \sum_{k=0}^{n-1} f(T^k \omega) \to E[f | \mathcal{I}]$ a.s.

---

## 11. 강대수법칙과 중심극한정리

### 11.1 강대수법칙의 증명

**Kolmogorov SLLN**: $\sum \frac{\text{Var}(X_n)}{n^2} < \infty$ ⇒ $\frac{S_n}{n} \to \mu$ a.s.

**3급수 정리**: 
- $\sum P(|X_n| > 1) < \infty$
- $\sum \text{Var}(X_n \mathbf{1}_{|X_n| \leq 1}) < \infty$  
- $\sum E[X_n \mathbf{1}_{|X_n| \leq 1}]$ 수렴

**Marcinkiewicz-Zygmund**: $E[|X|^p] < \infty$ for $p \in (1, 2]$ ⇒ SLLN

### 11.2 중심극한정리의 조건들

**Lindeberg 조건**: 
$$\frac{1}{s_n^2} \sum_{k=1}^n E[(X_k - \mu_k)^2 \mathbf{1}_{|X_k - \mu_k| > \epsilon s_n}] \to 0$$

**Lyapunov 조건**: $\frac{1}{s_n^{2+\delta}} \sum_{k=1}^n E[|X_k - \mu_k|^{2+\delta}] \to 0$ for some $\delta > 0$

**Feller 조건**: $\max_k \frac{\text{Var}(X_k)}{s_n^2} \to 0$

**Lindeberg-Feller**: Lindeberg 조건 ⟺ CLT + Feller 조건

### 11.3 함수적 중심극한정리

**Donsker 불변원리**: $S_{\lfloor nt \rfloor}/\sqrt{n} \Rightarrow \sigma W_t$ in $D[0, \infty)$

**Skorokhod 공간**: 우연속 좌극한 함수들

**연속함수로의 수렴**: 연속 마팅게일의 경우

**다변수**: $\mathbb{R}^d$-값 과정으로의 확장

---

## 12. 마팅게일의 측도론적 구조

### 12.1 마팅게일 공간

**$L^p$-마팅게일**: $\sup_n E[|M_n|^p] < \infty$

**uniform integrability**: $\lim_{c \to \infty} \sup_n E[|M_n| \mathbf{1}_{|M_n| > c}] = 0$

**마팅게일의 폐집합성**: UI + 마팅게일 ⇒ $L^1$-closed

**backward martingale**: $\mathcal{F}_n \downarrow \mathcal{F}_{\infty}$

### 12.2 연속시간 마팅게일

**우연속 수정**: 마팅게일의 경로 정칙성

**quadratic variation**: $[M]_t = \lim \sum (M_{t_{i+1}} - M_{t_i})^2$

**predictable quadratic variation**: $\langle M \rangle_t$

**local martingale**: 국소화를 통한 확장

### 12.3 마팅게일 측도

**equivalent martingale measure**: $Q \sim P$, $S$ is $Q$-martingale

**minimal martingale measure**: variance-optimal

**entropy-minimal**: relative entropy 최소화

**incomplete markets**: 다중 마팅게일 측도

---

## 13. 곱공간과 무한곱

### 13.1 무한곱 확률공간

**무한곱**: $\prod_{i \in I} (\Omega_i, \mathcal{F}_i, P_i)$

**cylinder sets**: 유한개 좌표에만 의존하는 집합

**Kolmogorov 확장**: 일관된 유한차원 분포 ⇒ 곱측도

**projection**: $\pi_J: \prod \Omega_i \to \prod_{j \in J} \Omega_j$

### 13.2 독립성과 인수분해

**인수분해 정리**: $X, Y$ 독립 ⟺ $E[f(X) g(Y)] = E[f(X)] E[g(Y)]$

**곱 특성함수**: $\phi_{X+Y}(t) = \phi_X(t) \phi_Y(t)$ (독립)

**convolution**: $(F * G)(x) = \int F(x - y) G(dy)$

**Lévy 연속성**: 특성함수의 수렴과 분포수렴

### 13.3 law of large numbers

**Kolmogorov 정리**: i.i.d., $E[|X|] < \infty$ ⇒ $\frac{S_n}{n} \to E[X]$ a.s.

**renewal theory**: $N_t/t \to 1/\mu$ a.s. where $\mu = E[T_1]$

**ergodic theory**: 측도보존변환에서의 LLN

**subadditive ergodic theorem**: Kingman

---

## 14. 특성함수와 무한분해성

### 14.1 특성함수의 성질

**특성함수**: $\phi(t) = E[e^{itX}] = \int e^{itx} F(dx)$

**기본 성질**:
- $\phi(0) = 1$
- $|\phi(t)| \leq 1$
- $\phi(-t) = \overline{\phi(t)}$
- 균등연속

**역변환**: $F(b) - F(a) = \lim_{T \to \infty} \frac{1}{2\pi} \int_{-T}^T \frac{e^{-ita} - e^{-itb}}{it} \phi(t) dt$

### 14.2 Bochner-Khintchine 정리

**양정치함수**: $\sum_{i,j} c_i \overline{c_j} \phi(t_i - t_j) \geq 0$

**Bochner 정리**: $\phi$가 특성함수 ⟺ $\phi$가 연속 양정치함수 with $\phi(0) = 1$

**Schoenberg 정리**: 조건부 음정치함수

**Hausdorff moment problem**: 모멘트에 의한 분포의 결정

### 14.3 무한분해성과 Lévy 과정

**무한분해성**: $\phi^{1/n}$이 모든 $n$에 대해 특성함수

**Lévy-Khintchine**: 
$$\log \phi(t) = i\gamma t - \frac{\sigma^2 t^2}{2} + \int (e^{itx} - 1 - itx\mathbf{1}_{|x| \leq 1}) \nu(dx)$$

**자기분해성**: $\phi(t) = \phi(ct)^{1/c} \psi_c(t)$ for all $c \in (0, 1)$

**stable distributions**: scale parameter의 안정성

---

## 15. 확률적분의 측도론적 구조

### 15.1 단순과정의 적분

**단순 예측가능**: $H_t = \sum_{i=0}^{n-1} H_{t_i} \mathbf{1}_{(t_i, t_{i+1}]}$

**적분 정의**: $\int_0^T H_t dM_t = \sum_{i=0}^{n-1} H_{t_i} (M_{t_{i+1}} - M_{t_i})$

**등거리 성질**: $E\left[\left(\int H dM\right)^2\right] = E\left[\int H^2 d\langle M \rangle\right]$

**확장**: $L^2(\langle M \rangle)$로의 등거리 확장

### 15.2 일반 적분자

**locally bounded variation**: 유한변이 적응과정

**semimartingale**: $X = M + A$ (local martingale + finite variation)

**적분의 결합법칙**: $\int H d(\int K dM) = \int (HK) dM$

**부분적분**: $d(XY) = X dY + Y dX + d[X, Y]$

### 15.3 확률적분의 성질

**국소성**: $\int H \mathbf{1}_{\{H \neq 0\}} dM = \int H dM$

**정지**: $\int_0^{\tau} H dM = \int H \mathbf{1}_{[0, \tau]} dM$

**Doob-Meyer 분해**: 서브마팅게일의 유일 분해

**compensator**: 예측가능 증가과정

---

## 16. 측도론과 함수해석

### 16.1 $L^p$ 공간

**$L^p$ 공간**: $L^p(\mu) = \{f : \|f\|_p = \left(\int |f|^p d\mu\right)^{1/p} < \infty\}$

**완전성**: $L^p$는 Banach 공간

**Hilbert 공간**: $L^2$는 내적 $\langle f, g \rangle = \int fg d\mu$

**쌍대공간**: $(L^p)^* = L^q$ where $\frac{1}{p} + \frac{1}{q} = 1$ ($p \in (1, \infty)$)

### 16.2 밀도 정리

**연속함수의 조밀성**: $C_c(\mathbb{R}^d)$는 $L^p(\mathbb{R}^d)$에서 조밀

**단순함수의 조밀성**: 단순함수들이 $L^p$에서 조밀

**몰루화**: smooth functions의 근사

**approximate identity**: $\phi_n * f \to f$ in $L^p$

### 16.3 weak convergence in $L^p$

**약수렴**: $f_n \rightharpoonup f$ ⟺ $\int f_n g d\mu \to \int fg d\mu$ for all $g \in L^q$

**약*수렴**: $(L^{\infty})^*$에서의 약수렴

**reflexivity**: $L^p$ is reflexive for $p \in (1, \infty)$

**compact embedding**: Rellich-Kondrachov

---

## 17. 확률론과 조화해석

### 17.1 확률론적 방법

**Dirichlet 문제**: $\Delta u = 0$ with boundary condition

**확률적 해**: $u(x) = E_x[f(B_{\tau})]$ where $\tau$는 첫 탈출시간

**maximum principle**: 조화함수의 최댓값 원리

**Harnack 부등식**: 조화함수의 비교

### 17.2 열핵과 반군

**열핵**: $p_t(x, y) = \frac{1}{\sqrt{2\pi t}} e^{-|x-y|^2/(2t)}$ (브라운 운동)

**Chapman-Kolmogorov**: $p_{s+t}(x, z) = \int p_s(x, y) p_t(y, z) dy$

**symmetry**: $p_t(x, y) = p_t(y, x)$

**semigroup property**: $P_s P_t = P_{s+t}$

### 17.3 spectral theory

**생성자**: $Af = \lim_{t \to 0} \frac{P_t f - f}{t}$

**스펙트럼**: $\sigma(A)$ (생성자의 고유값들)

**스펙트럼 갭**: $\lambda_1 - \lambda_0$ (첫 번째 고유값 갭)

**Poincaré 부등식**: 수렴 속도의 특성화

---

## 18. 확률측도의 기하학

### 18.1 정보기하학

**Fisher 정보**: $I(\theta) = E\left[\left(\frac{\partial}{\partial \theta} \log p(X; \theta)\right)^2\right]$

**Cramér-Rao**: $\text{Var}(\hat{\theta}) \geq \frac{1}{I(\theta)}$

**exponential family**: $p(x; \theta) = h(x) e^{\theta T(x) - A(\theta)}$

**자연모수**: canonical parameter의 기하학

### 18.2 최적수송

**Monge 문제**: $\inf \int c(x, T(x)) \mu(dx)$ over transport maps $T$

**Kantorovich 완화**: $\inf \int c(x, y) \gamma(dx, dy)$ over couplings $\gamma$

**쌍대정리**: Kantorovich dual

**Wasserstein 공간**: $(\mathcal{P}_p(\mathbb{R}^d), W_p)$

### 18.3 gradient flows

**Otto calculus**: $\mathcal{P}_2(\mathbb{R}^d)$에서의 미분기하학

**continuity equation**: $\frac{\partial \rho}{\partial t} + \nabla \cdot (\rho v) = 0$

**JKO scheme**: gradient flow의 implicit Euler

**Wasserstein gradient**: variational derivative

---

## 19. 용량과 비선형 기댓값

### 19.1 Choquet 용량

**용량**: $C: 2^{\Omega} \to [0, \infty]$
- $C(\emptyset) = 0$
- $A \subseteq B \Rightarrow C(A) \leq C(B)$
- $C\left(\bigcup A_n\right) \leq \sum C(A_n)$ (subadditivity)

**alternating**: $C(A_1 \cup \cdots \cup A_n) \leq \sum (-1)^{|I|+1} C\left(\bigcap_{i \in I} A_i\right)$

**Choquet 적분**: $\int f dC = \int_0^{\infty} C(\{f \geq t\}) dt$

### 19.2 g-기댓값

**BSDE**: $Y_t = \xi + \int_t^T g(s, Y_s, Z_s) ds - \int_t^T Z_s dW_s$

**g-기댓값**: $\mathcal{E}_t^g[\xi] = Y_t$

**비선형성**: $g \neq 0$ ⇒ 비선형 기댓값

**동적 위험측도**: 시간 일관성

### 19.3 rough theory

**quasi-sure**: capacity 1 집합에서

**hitting times**: 용량을 이용한 정의

**polar sets**: capacity 0 집합

**thinness**: 세집합의 기하학

---

## 20. 무작위 측도와 점과정

### 20.1 무작위 측도

**무작위 측도**: $M(\omega, A)$는 각 $\omega$에 대해 측도

**Laplace 변환**: $E[e^{-\langle f, M \rangle}]$

**강도 측도**: $E[M(A)] = \Lambda(A)$

**clustering**: $\text{Var}(M(A)) > E[M(A)]$

### 20.2 Cox 과정

**doubly stochastic**: 확률적 강도를 갖는 포아송 과정

**driving measure**: $\Phi(dt, dx)$

**thinning**: 점들의 확률적 제거

**superposition**: 독립 점과정들의 합

### 20.3 Dirichlet 과정

**Dirichlet 과정**: $\text{DP}(\alpha, G_0)$

**stick-breaking**: $\sum_{n=1}^{\infty} p_n \delta_{\theta_n}$

**Chinese restaurant**: clustering property

**Pólya urn**: reinforcement scheme

---

## 21. 확률론과 조합론

### 21.1 무작위 그래프

**Erdős-Rényi**: $G(n, p)$ 모델

**giant component**: percolation threshold

**small world**: 평균 거리의 logarithmic scaling

**preferential attachment**: scale-free networks

### 21.2 무작위 행렬

**Wigner matrices**: $\frac{1}{\sqrt{n}} W_n$

**semicircle law**: eigenvalue distribution

**universality**: local statistics

**free probability**: 무작위행렬의 극한

### 21.3 interacting systems

**voter model**: 의견 전파

**contact process**: 전염 모델

**exclusion process**: 입자 시스템

**hydrodynamic limit**: 유체역학적 극한

---

## 22. 극값이론과 희소사건

### 22.1 극값의 측도론

**max-stable**: 극값의 안정성

**Fréchet-Weibull-Gumbel**: 극값분포의 삼중체

**domain of attraction**: $M_n/a_n - b_n \Rightarrow G$

**extreme value index**: 꼬리의 무거움

### 22.2 희소사건의 이론

**Poisson approximation**: 희소 이벤트의 근사

**Chen-Stein method**: Stein's method for Poisson

**coupling**: 확률측도들의 결합

**total variation distance**: 근사의 정확도

### 22.3 record theory

**record times**: $T_n = \inf\{k > T_{n-1} : X_k > M_{T_{n-1}}\}$

**record values**: $R_n = X_{T_n}$

**asymptotic theory**: record의 점근적 행동

**applications**: 기후학, 스포츠 기록

---

## 23. 현대적 확률론

### 23.1 free probability

**free independence**: $\tau((ab)^n) \neq \tau(a^n)\tau(b^n)$

**R-transform**: 자유 convolution

**circular law**: 무작위 행렬의 스펙트럼

**traffic independence**: 신호와 노이즈

### 23.2 rough path theory

**controlled processes**: $(X, X')$ with control

**Young integration**: $p + q > 1$ regularity

**universal limit theorem**: 중심극한정리의 일반화

**KPZ equation**: random interface growth

### 23.3 stochastic partial differential equations

**white noise**: space-time Gaussian noise

**regularity structures**: Hairer's theory

**KPZ universality**: interface growth

**Sine-Gordon**: 양자장론의 확률적 quantization

---

## 24. 계산적 확률론

### 24.1 Monte Carlo 방법

**importance sampling**: $E[f] = \int \frac{f}{g} g d\mu$

**variance reduction**: control variates, antithetic variables

**quasi-Monte Carlo**: low-discrepancy sequences

**multilevel**: 다중정밀도 근사

### 24.2 MCMC

**Metropolis-Hastings**: 상세균형

**Gibbs sampling**: 조건부 분포

**Hamiltonian Monte Carlo**: 물리적 시뮬레이션

**convergence**: mixing time, spectral gap

### 24.3 perfect simulation

**coupling from the past**: 정확한 정상분포 표본

**monotonicity**: 순서 보존 업데이트

**backwards coupling**: 시간 역행 결합

**applications**: Ising model, random graphs

---

## 25. 측도론과 기계학습

### 25.1 statistical learning theory

**empirical risk**: $\hat{R}_n(f) = \frac{1}{n} \sum_{i=1}^n \ell(y_i, f(x_i))$

**Rademacher complexity**: $\mathfrak{R}_n(\mathcal{F}) = E\left[\sup_{f \in \mathcal{F}} \frac{1}{n} \sum \sigma_i f(x_i)\right]$

**uniform law of large numbers**: $\sup_{f \in \mathcal{F}} |\hat{R}_n(f) - R(f)| \to 0$

**VC dimension**: shattering coefficient

### 25.2 optimal transport in ML

**Wasserstein GAN**: $\min_G \max_D E[D(x)] - E[D(G(z))]$

**gradient penalty**: Lipschitz constraint enforcement

**Sinkhorn algorithm**: entropic regularization

**applications**: domain adaptation, generative models

### 25.3 measure concentration

**concentration of measure**: $P(|f - E[f]| \geq t) \leq 2e^{-t^2/(2\sigma^2)}$

**isoperimetric inequality**: 기하학적 해석

**transportation inequality**: Wasserstein distance bound

**log-Sobolev inequality**: hypercontractivity

---

## 결론

측도론적 확률론과 르베그 적분은 **현대 확률론의 견고한 기초**입니다.

**수학적 엄밀성**:
- 무한차원 확률공간의 구성
- 극한과정의 정당성 보장
- 조건부 기댓값의 존재성
- 확률적분의 well-definedness

**이론적 통합**:
- 측도론과 함수해석학의 결합
- 확률론과 조화해석의 연결
- 기하학과 확률론의 융합
- 대수학과 확률론의 상호작용

**실용적 기반**:
- 마팅게일 이론의 수학적 정당성
- 확률과정의 엄밀한 구성
- 확률적분과 SDE의 이론적 토대
- 통계적 추론의 수학적 근거

**현대적 발전**:
- 최적수송과 기계학습
- 자유확률론과 무작위행렬
- 거친경로이론과 KPZ
- 정보기하학과 베이지안 추론

측도론적 확률론에서 배운 **엄밀성과 일반성**은 Day 67에서 다룰 **Wiener 측도와 함수적분**의 무한차원 해석학적 토대가 되며, 더 나아가 **모든 현대 확률론의 이론적 정당성**을 제공하는 불가결한 기초가 됩니다.

측도론적 확률론은 **수학의 엄밀성과 직관의 조화**입니다. 19세기 말 칸토르의 집합론과 르베그의 적분론에서 시작되어, 20세기에 콜모고로프가 확률론의 공리적 기초를 확립했습니다. 이 **측도론적 언어**는 21세기에 **빅데이터**, **기계학습**, **양자정보**, **금융공학**에서 **무한차원 불확실성을 다루는 수학적 프레임워크**가 되었습니다. **가측성과 적분가능성**이라는 추상적 개념이 **현실의 복잡한 확률적 현상**을 정확히 포착하고 예측할 수 있게 하는 현대 수학의 위대한 성취입니다.