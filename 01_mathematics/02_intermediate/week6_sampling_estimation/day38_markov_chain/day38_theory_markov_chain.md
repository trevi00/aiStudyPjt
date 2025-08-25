# Day 38: 마르코프 체인 기초 (Markov Chain Fundamentals)
## Markov Chain Theory and Applications

### 개요
마르코프 체인은 확률적 과정의 수학적 모델로, 미래 상태가 현재 상태에만 의존하고 과거 이력에는 무관한 **무기억성(memoryless property)**을 가집니다. 이는 MCMC(Markov Chain Monte Carlo) 방법의 이론적 기초가 되며, 베이지안 추론, 최적화, 그리고 다양한 확률적 시뮬레이션에서 핵심적인 역할을 합니다.

---

## 1. 마르코프 체인의 기본 개념

### 1.1 마르코프 성질 (Markov Property)

확률적 과정 $\{X_t\}_{t \geq 0}$이 **마르코프 성질**을 만족한다면:

$$P(X_{t+1} = x_{t+1} | X_t = x_t, X_{t-1} = x_{t-1}, \ldots, X_0 = x_0) = P(X_{t+1} = x_{t+1} | X_t = x_t)$$

즉, 미래 상태의 확률분포는 **현재 상태에만 의존**하며, 과거의 상태들과는 조건부 독립입니다.

### 1.2 전이 확률 (Transition Probability)

**전이 확률**은 한 상태에서 다른 상태로 이동할 확률을 나타냅니다:

$$P_{ij}(t) = P(X_{t+1} = j | X_t = i)$$

**시간 동질성(time homogeneity)** 가정하에:
$$P_{ij}(t) = P_{ij} \quad \forall t$$

### 1.3 전이 확률 행렬 (Transition Probability Matrix)

상태 공간이 유한한 경우, 전이 확률들을 행렬로 표현할 수 있습니다:

$$P = \begin{pmatrix}
P_{11} & P_{12} & \cdots & P_{1n} \\
P_{21} & P_{22} & \cdots & P_{2n} \\
\vdots & \vdots & \ddots & \vdots \\
P_{n1} & P_{n2} & \cdots & P_{nn}
\end{pmatrix}$$

**확률행렬의 성질**:
- $P_{ij} \geq 0$ (비음성)
- $\sum_{j=1}^n P_{ij} = 1$ (행의 합이 1)

### 1.4 Chapman-Kolmogorov 방정식

$n$-단계 전이 확률 $P_{ij}^{(n)}$에 대해:

$$P_{ij}^{(n+m)} = \sum_{k} P_{ik}^{(n)} P_{kj}^{(m)}$$

행렬 표기법으로:
$$P^{(n)} = P^n$$

---

## 2. 마르코프 체인의 분류

### 2.1 상태의 분류

#### 도달가능성 (Accessibility)
상태 $i$에서 상태 $j$로 **도달가능**하다면: $i \to j$
$$P_{ij}^{(n)} > 0 \text{ for some } n \geq 0$$

#### 의사소통 (Communication)
두 상태가 서로 도달가능하면 **의사소통**한다고 합니다: $i \leftrightarrow j$
$$i \to j \text{ and } j \to i$$

#### 기약성 (Irreducibility)
모든 상태 쌍이 서로 의사소통하면 마르코프 체인은 **기약(irreducible)**입니다.

### 2.2 주기성 (Periodicity)

상태 $i$의 **주기(period)**:
$$d(i) = \gcd\{n \geq 1 : P_{ii}^{(n)} > 0\}$$

- $d(i) = 1$: **비주기적(aperiodic)**
- $d(i) > 1$: **주기적(periodic)**

기약 체인에서는 모든 상태가 같은 주기를 가집니다.

### 2.3 재귀성 (Recurrence)

상태 $i$로의 **재귀 확률**:
$$f_{ii} = P(\text{state } i \text{ is revisited} | X_0 = i)$$

- $f_{ii} = 1$: **재귀 상태(recurrent state)**
- $f_{ii} < 1$: **일시 상태(transient state)**

#### 양의 재귀성과 영 재귀성
재귀 상태 $i$에 대해 평균 재귀 시간:
$$\mu_i = E[\text{return time to } i | X_0 = i]$$

- $\mu_i < \infty$: **양의 재귀(positive recurrent)**
- $\mu_i = \infty$: **영 재귀(null recurrent)**

---

## 3. 정상분포와 극한 정리

### 3.1 정상분포 (Stationary Distribution)

확률분포 $\pi = (\pi_1, \pi_2, \ldots, \pi_n)$가 **정상분포**라면:
$$\pi P = \pi$$

즉, $\sum_{i=1}^n \pi_i P_{ij} = \pi_j$ for all $j$.

**물리적 해석**: 정상분포는 시간이 지나도 변하지 않는 **평형 분포**입니다.

### 3.2 기본 극한 정리

#### 정리 1: 기약, 비주기적, 양의 재귀 체인
기약, 비주기적, 양의 재귀 마르코프 체인에 대해:
$$\lim_{n \to \infty} P_{ij}^{(n)} = \pi_j > 0$$

이때 $\pi$는 유일한 정상분포이며:
$$\pi_j = \frac{1}{\mu_j}$$

#### 정리 2: 에르고딕 정리 (Ergodic Theorem)
$$\lim_{n \to \infty} \frac{1}{n} \sum_{t=0}^{n-1} f(X_t) = \sum_{j} \pi_j f(j) \quad \text{a.s.}$$

### 3.3 가역성 (Reversibility)

마르코프 체인이 **가역적(reversible)**이라면:
$$\pi_i P_{ij} = \pi_j P_{ji} \quad \forall i, j$$

이는 **상세 평형 조건(detailed balance condition)**이라고도 합니다.

**중요성**: 가역적 체인은 정상분포를 쉽게 구할 수 있고, MCMC에서 중요한 역할을 합니다.

---

## 4. 연속 시간 마르코프 체인

### 4.1 기본 개념

연속 시간 마르코프 체인은 시간 $t \in [0, \infty)$에서 정의되며:
$$P(X_{t+s} = j | X_t = i, \{X_u : u < t\}) = P(X_{t+s} = j | X_t = i)$$

### 4.2 생성원 행렬 (Generator Matrix)

**전이율(transition rate)**: 
$$q_{ij} = \lim_{h \to 0^+} \frac{P_{ij}(h)}{h} \quad (i \neq j)$$

**생성원 행렬** $Q$:
$$Q_{ij} = \begin{cases}
q_{ij} & \text{if } i \neq j \\
-\sum_{k \neq i} q_{ik} & \text{if } i = j
\end{cases}$$

### 4.3 Kolmogorov 전진/후진 방정식

**전진 방정식**:
$$\frac{dP(t)}{dt} = P(t)Q$$

**후진 방정식**:
$$\frac{dP(t)}{dt} = QP(t)$$

해는 $P(t) = e^{Qt}$입니다.

### 4.4 정상분포

연속 시간에서의 정상분포 $\pi$:
$$\pi Q = 0$$

---

## 5. 마르코프 체인의 수렴 분석

### 5.1 혼합 시간 (Mixing Time)

분포 간 거리로 **전변분거리(total variation distance)** 사용:
$$d(t) = \max_i \|\mathbf{P}^t(i, \cdot) - \pi\|_{TV}$$

여기서 $\|μ - ν\|_{TV} = \frac{1}{2}\sum_j |μ(j) - ν(j)|$.

**혼합 시간**:
$$\tau(\varepsilon) = \min\{t : d(t') \leq \varepsilon \text{ for all } t' \geq t\}$$

### 5.2 스펙트럼 갭 (Spectral Gap)

전이 행렬 $P$의 고유값을 $1 = \lambda_1 > |\lambda_2| \geq \cdots \geq |\lambda_n|$라 하면:

**스펙트럼 갭**: $\gamma = 1 - \max\{|\lambda_2|, |\lambda_n|\}$

**수렴 속도와의 관계**:
$$d(t) \leq \frac{1}{2\sqrt{\min_i \pi_i}} (1-\gamma)^t$$

### 5.3 Poincaré 부등식과 로그 소볼레프 부등식

#### Poincaré 부등식
$$\text{Var}_\pi(f) \leq \frac{1}{\gamma} \mathcal{E}(f,f)$$

여기서 $\mathcal{E}(f,f) = \frac{1}{2}\sum_{i,j} \pi_i P_{ij}(f(j) - f(i))^2$는 **디리클레 형식**입니다.

#### 로그 소볼레프 부등식
더 강한 조건으로, 빠른 수렴을 보장합니다:
$$\text{Ent}_\pi(f^2) \leq \frac{2}{\rho} \mathcal{E}(f,f)$$

---

## 6. 특수한 마르코프 체인들

### 6.1 랜덤 워크 (Random Walk)

#### 1차원 단순 랜덤 워크
정수격자 $\mathbb{Z}$에서:
$$P(X_{n+1} = X_n + 1) = p, \quad P(X_{n+1} = X_n - 1) = 1-p$$

- $p = 1/2$: **대칭 랜덤 워크** (영 재귀)
- $p \neq 1/2$: **비대칭 랜덤 워크** (일시적)

#### 다차원 랜덤 워크
$d$차원 격자 $\mathbb{Z}^d$에서:
- $d = 1, 2$: 재귀적
- $d \geq 3$: 일시적

### 6.2 출생-사멸 과정 (Birth-Death Process)

상태 공간 $\{0, 1, 2, \ldots\}$에서:
$$P_{i,i+1} = p_i, \quad P_{i,i-1} = q_i, \quad P_{i,i} = r_i$$

여기서 $p_i + q_i + r_i = 1$.

정상분포는 다음과 같습니다:
$$\pi_k = \pi_0 \prod_{i=1}^k \frac{p_{i-1}}{q_i}$$

### 6.3 큐잉 모델

#### M/M/1 큐
- 도착: 포아송 과정 (율 $\lambda$)
- 서비스: 지수분포 (율 $\mu$)

안정 조건: $\rho = \lambda/\mu < 1$

정상분포: $\pi_k = (1-\rho)\rho^k$

#### M/M/c 큐
$c$개의 서버를 가진 시스템.

---

## 7. 마르코프 체인의 시뮬레이션

### 7.1 직접 시뮬레이션

전이 행렬 $P$가 주어졌을 때:

```
Algorithm: Direct Simulation
1. 초기 상태 X₀ 선택
2. for t = 0, 1, 2, ...:
   a. 현재 상태 i = Xₜ
   b. 확률 (P_{i1}, P_{i2}, ..., P_{in})로 다음 상태 선택
   c. X_{t+1} 설정
```

### 7.2 Gillespie 알고리즘 (연속 시간)

연속 시간 마르코프 체인 시뮬레이션:

```
Algorithm: Gillespie Algorithm
1. 현재 상태 i, 시간 t
2. 총 전이율 계산: λ = Σⱼ qᵢⱼ
3. 대기 시간 τ ~ Exp(λ)
4. 목적지 상태 j를 확률 qᵢⱼ/λ로 선택
5. 시간 t ← t + τ, 상태 i ← j
6. 반복
```

---

## 8. 응용 분야

### 8.1 구글 PageRank

웹 페이지 중요도 측정을 위한 마르코프 체인:

$$P_{ij} = \begin{cases}
\frac{1-d}{n} + \frac{d}{|\text{outlinks}(i)|} & \text{if } i \to j \\
\frac{1-d}{n} & \text{otherwise}
\end{cases}$$

여기서 $d$는 damping factor (보통 0.85).

### 8.2 유전학에서의 적용

#### Hardy-Weinberg 평형
대립유전자 빈도의 마르코프 체인 모델:

전이 확률은 선택, 돌연변이, 유전적 부동을 반영.

#### Wright-Fisher 모델
유한 집단에서의 대립유전자 빈도 변화:

$$P(X_{t+1} = k | X_t = i) = \binom{2N}{k} \left(\frac{i}{2N}\right)^k \left(1-\frac{i}{2N}\right)^{2N-k}$$

### 8.3 금융 모델링

#### 신용 등급 전이
기업의 신용등급 변화를 마르코프 체인으로 모델링:

상태: AAA, AA, A, BBB, BB, B, CCC, Default

전이 행렬은 과거 데이터로부터 추정.

#### 주식 가격 모델
이산화된 주가 과정을 마르코프 체인으로 근사.

### 8.4 자연어 처리

#### n-gram 모델
$n$-gram 언어 모델은 $(n-1)$차 마르코프 체인:

$$P(w_t | w_1, \ldots, w_{t-1}) = P(w_t | w_{t-n+1}, \ldots, w_{t-1})$$

### 8.5 생물학적 시스템

#### 이온 채널 모델
세포막의 이온 채널 상태 (열림/닫힘) 변화.

#### 효소 반응
효소의 구조적 상태 변화를 마르코프 체인으로 모델링.

---

## 9. 마르코프 체인의 추정과 검정

### 9.1 전이 확률 추정

관측된 전이 횟수 $N_{ij}$로부터:

$$\hat{P}_{ij} = \frac{N_{ij}}{\sum_k N_{ik}}$$

**최우추정량(MLE)**이며 일치추정량입니다.

### 9.2 마르코프 성질 검정

#### 1차 마르코프 성질 검정
귀무가설: $H_0: P(X_{t+1} | X_t, X_{t-1}) = P(X_{t+1} | X_t)$

Anderson-Goodman 검정 통계량:
$$G^2 = 2\sum_{i,j,k} N_{ijk} \log\frac{N_{ijk}N_{ij\cdot}}{N_{ij\cdot}N_{\cdot jk}}$$

여기서 $N_{ijk}$는 $(i,j,k)$ 전이 횟수.

### 9.3 정상성 검정

#### Ljung-Box 검정
시계열의 자기상관을 검정하여 정상성 평가.

#### Dickey-Fuller 검정
단위근의 존재를 검정하여 정상성 평가.

---

## 10. 계산상의 고려사항

### 10.1 대규모 상태 공간

#### 희소 행렬 기법
대부분의 전이 확률이 0인 경우 희소 행렬 저장 및 연산.

#### 근사 방법
- 집계(lumping): 유사한 상태들을 묶어서 차원 축소
- 절단(truncation): 확률이 작은 상태들 제거

### 10.2 수치적 안정성

#### 로그 스케일 계산
확률의 곱셈 시 언더플로우 방지:
$$\log P_{ij}^{(n)} = n \log P_{ij}$$

#### 정규화
각 단계에서 확률의 합이 1이 되도록 정규화.

### 10.3 병렬화

#### 상태 공간 분할
상태 공간을 여러 부분으로 나누어 병렬 처리.

#### 시간 병렬화
Parareal 알고리즘 등을 이용한 시간 방향 병렬화.

---

## 11. 고급 주제

### 11.1 마르코프 결정 과정 (MDP)

행동(action)이 추가된 확장:
$$P(X_{t+1} = j | X_t = i, A_t = a) = P_{ij}^a$$

**벨만 방정식**:
$$V(i) = \max_a \left[ R(i,a) + \gamma \sum_j P_{ij}^a V(j) \right]$$

### 11.2 부분 관측 마르코프 모델 (HMM)

숨겨진 상태와 관측 가능한 출력:
- 상태 전이: $P(X_{t+1} | X_t)$
- 관측 모델: $P(Y_t | X_t)$

### 11.3 무한 상태 공간

#### 해리스 체인
일반 상태 공간에서의 마르코프 체인 이론.

#### 연속 상태 공간
확률밀도 함수를 가진 마르코프 과정.

---

## 12. 실제 구현 시 고려사항

### 12.1 초기화

#### 정상분포에서 시작
가능한 경우 정상분포(또는 근사)에서 초기 상태 선택.

#### Burn-in 기간
초기 상태의 영향을 제거하기 위한 충분한 burn-in.

### 12.2 수렴 진단

#### Gelman-Rubin 통계량
여러 체인 간 분산 비교로 수렴 진단.

#### 자기상관 함수
체인 내 상관관계 분석.

### 12.3 오차 추정

#### 배치 평균 (Batch Means)
긴 체인을 배치로 나누어 분산 추정.

#### 스펙트럼 밀도 추정
자기상관 함수의 푸리에 변환으로 점근 분산 추정.

---

## 결론

마르코프 체인은 확률적 시스템 모델링의 강력한 도구입니다. **주요 특징**:

**이론적 강점**:
- 명확한 수학적 프레임워크
- 풍부한 이론적 결과
- 수렴성에 대한 정확한 조건

**실용적 가치**:
- 다양한 분야에서의 광범위한 응용
- 효율적인 시뮬레이션 알고리즘
- MCMC 방법의 이론적 기초

**현대적 발전**:
- 고차원 문제에서의 적용
- 기계학습과의 융합
- 양자 마르코프 체인

마르코프 체인 이론의 이해는 현대 확률론, 통계학, 그리고 기계학습에서 필수적입니다. 특히 베이지안 추론과 몬테카를로 방법의 발전에 핵심적인 역할을 하고 있습니다.