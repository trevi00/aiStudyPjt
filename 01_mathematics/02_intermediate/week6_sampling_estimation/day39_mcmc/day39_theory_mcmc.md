# Day 39: MCMC 알고리즘 (Markov Chain Monte Carlo)
## MCMC Algorithms Theory and Implementation

### 개요
MCMC(Markov Chain Monte Carlo)는 복잡한 확률분포에서 샘플을 추출하기 위해 마르코프 체인을 이용하는 강력한 방법론입니다. 베이지안 추론, 통계물리학, 그리고 기계학습에서 핵심적인 역할을 하며, 직접 샘플링이 어려운 고차원 분포에서 효율적인 샘플링을 가능하게 합니다.

---

## 1. MCMC의 기본 원리

### 1.1 기본 아이디어

목표 분포 $\pi(x)$에서 직접 샘플링하기 어려울 때, **마르코프 체인**을 구성하여 다음 조건을 만족하도록 합니다:

1. **정상분포가 목표분포**: $\pi(x)$가 체인의 정상분포
2. **에르고딕성**: 체인이 기약적(irreducible)이고 비주기적(aperiodic)
3. **수렴성**: 초기분포에 관계없이 $\pi(x)$로 수렴

충분히 많은 스텝 후, 체인의 상태들은 목표분포 $\pi(x)$에서 추출된 샘플로 간주할 수 있습니다.

### 1.2 상세 평형 조건 (Detailed Balance)

마르코프 체인의 전이 핵(transition kernel) $K(x \to y)$가 다음을 만족하면:

$$\pi(x) K(x \to y) = \pi(y) K(y \to x)$$

이는 **상세 평형 조건**이며, $\pi(x)$가 정상분포임을 보장합니다.

**증명**: 
$$\int \pi(x) K(x \to y) dx = \int \pi(y) K(y \to x) dx = \pi(y) \int K(y \to x) dx = \pi(y)$$

### 1.3 가역성 (Reversibility)

상세 평형을 만족하는 체인은 **가역적**입니다. 시간을 역방향으로 진행시켜도 같은 확률적 법칙을 따릅니다.

---

## 2. Metropolis-Hastings 알고리즘

### 2.1 기본 알고리즘

**목표**: 분포 $\pi(x) \propto \tilde{\pi}(x)$에서 샘플링 (정규화 상수 불필요)

**알고리즘**:
1. 현재 상태 $x^{(t)}$
2. **제안**: 제안분포 $q(y|x^{(t)})$에서 $y$ 샘플링
3. **수용 확률** 계산:
   $$\alpha(x^{(t)}, y) = \min\left(1, \frac{\tilde{\pi}(y) q(x^{(t)}|y)}{\tilde{\pi}(x^{(t)}) q(y|x^{(t)})}\right)$$
4. **수용/거부**: 확률 $\alpha$로 $x^{(t+1)} = y$, 아니면 $x^{(t+1)} = x^{(t)}$

### 2.2 수용 확률의 유도

상세 평형 조건에서:
$$\pi(x) K(x \to y) = \pi(y) K(y \to x)$$

전이 핵을 다음과 같이 분해:
$$K(x \to y) = q(y|x) \alpha(x,y) + \delta(x-y) r(x)$$

여기서 $r(x) = 1 - \int q(y|x) \alpha(x,y) dy$는 제자리에 머물 확률입니다.

상세 평형에서:
$$\pi(x) q(y|x) \alpha(x,y) = \pi(y) q(x|y) \alpha(y,x)$$

따라서:
$$\frac{\alpha(x,y)}{\alpha(y,x)} = \frac{\pi(y) q(x|y)}{\pi(x) q(y|x)}$$

$\alpha(x,y), \alpha(y,x) \leq 1$이므로 위의 수용 확률 공식을 얻습니다.

### 2.3 특수한 경우들

#### 2.3.1 Independence Sampler
제안분포가 현재 상태에 무관: $q(y|x) = q(y)$

수용 확률:
$$\alpha(x,y) = \min\left(1, \frac{\tilde{\pi}(y) q(x)}{\tilde{\pi}(x) q(y)}\right)$$

#### 2.3.2 Random Walk Metropolis
대칭 제안분포: $q(y|x) = q(x|y)$

수용 확률:
$$\alpha(x,y) = \min\left(1, \frac{\tilde{\pi}(y)}{\tilde{\pi}(x)}\right)$$

일반적으로: $y = x + \epsilon$, $\epsilon \sim N(0, \sigma^2 I)$

---

## 3. Gibbs 샘플링

### 3.1 기본 개념

**다변량 분포** $\pi(x_1, x_2, \ldots, x_p)$에서 각 변수를 **조건부 분포**에서 순차적으로 샘플링:

$$x_i^{(t+1)} \sim \pi(x_i | x_1^{(t+1)}, \ldots, x_{i-1}^{(t+1)}, x_{i+1}^{(t)}, \ldots, x_p^{(t)})$$

### 3.2 수렴성 보장

**정리**: 모든 조건부 분포가 연속이고 양수이면, Gibbs 샘플러는 올바른 정상분포로 수렴합니다.

**증명 스케치**: 각 조건부 업데이트가 상세 평형을 만족함을 보일 수 있습니다.

### 3.3 블록 Gibbs 샘플링

변수들을 블록으로 나누어 동시에 업데이트:
$$\mathbf{x}_A^{(t+1)} \sim \pi(\mathbf{x}_A | \mathbf{x}_B^{(t)})$$
$$\mathbf{x}_B^{(t+1)} \sim \pi(\mathbf{x}_B | \mathbf{x}_A^{(t+1)})$$

---

## 4. 고급 MCMC 방법들

### 4.1 Hamiltonian Monte Carlo (HMC)

물리학의 해밀토니안 역학을 이용하여 효율적인 제안을 생성합니다.

#### 보조 운동량 변수
확장된 상태공간 $(q, p)$에서:
- $q$: 원래 변수 (위치)
- $p$: 운동량 변수

결합 분포:
$$\pi(q, p) = \pi(q) \cdot N(p; 0, M)$$

여기서 $M$은 질량 행렬입니다.

#### 해밀토니안 역학
해밀토니안: $H(q, p) = U(q) + \frac{1}{2}p^T M^{-1} p$

여기서 $U(q) = -\log \pi(q)$는 위치 에너지입니다.

**해밀토니안 방정식**:
$$\frac{dq}{dt} = \frac{\partial H}{\partial p} = M^{-1} p$$
$$\frac{dp}{dt} = -\frac{\partial H}{\partial q} = -\nabla U(q)$$

#### Leapfrog 적분기
수치적 적분을 위한 심플렉틱 적분기:

```
p(t + ε/2) = p(t) - (ε/2) ∇U(q(t))
q(t + ε) = q(t) + ε M⁻¹ p(t + ε/2)
p(t + ε) = p(t + ε/2) - (ε/2) ∇U(q(t + ε))
```

#### HMC 알고리즘
1. 현재 상태 $q^{(t)}$
2. 운동량 샘플링: $p \sim N(0, M)$
3. Leapfrog으로 $L$스텝 진행: $(q^*, p^*)$
4. 수용 확률: $\alpha = \min(1, \exp(H(q^{(t)}, p) - H(q^*, p^*)))$
5. 수용시 $q^{(t+1)} = q^*$, 거부시 $q^{(t+1)} = q^{(t)}$

### 4.2 No-U-Turn Sampler (NUTS)

HMC의 자동 튜닝 버전으로, 궤도 길이를 자동으로 결정합니다.

**기본 아이디어**: 궤도가 "U-turn"을 시작하는 지점에서 멈춤

**U-turn 조건**:
$$(\mathbf{q}_+ - \mathbf{q}_-) \cdot \mathbf{p}_+ \leq 0 \text{ 또는 } (\mathbf{q}_+ - \mathbf{q}_-) \cdot \mathbf{p}_- \leq 0$$

### 4.3 Multiple-try Metropolis

여러 제안을 동시에 생성하여 선택:

1. $k$개의 제안 생성: $y_1, \ldots, y_k \sim q(\cdot|x)$
2. 각각에 대해 가중치 계산: $w(x, y_i)$
3. 제안 선택: $y_j$를 확률 $w(x, y_j) / \sum w(x, y_i)$로 선택
4. 일반적인 M-H 수용/거부 진행

### 4.4 Parallel Tempering

여러 "온도"에서 동시에 샘플링:

$$\pi_i(x) = \pi(x)^{1/T_i}$$

여기서 $1 = T_1 < T_2 < \cdots < T_k$입니다.

**체인 간 스왑**: 주기적으로 인접한 온도의 체인들 사이에서 상태 교환을 제안

---

## 5. MCMC의 수렴 진단

### 5.1 Trace Plot

샘플 값의 시간적 변화를 시각화하여 다음을 확인:
- 정상상태 도달 여부
- 혼합(mixing) 정도
- 수렴성

### 5.2 Gelman-Rubin 진단 ($\hat{R}$)

여러 독립 체인을 실행하여 체인 간/내 분산 비교:

$$\hat{R} = \sqrt{\frac{d+3}{d+1} \frac{\hat{\text{Var}}(X)}{W}}$$

여기서:
- $W$: 체인 내 분산의 평균
- $\hat{\text{Var}}(X)$: 전체 분산 추정

**해석**: $\hat{R} \approx 1$이면 수렴, $\hat{R} \gg 1$이면 미수렴

### 5.3 유효 샘플 크기 (ESS)

자기상관을 고려한 독립 샘플의 개수:

$$\text{ESS} = \frac{N}{1 + 2\sum_{k=1}^{\infty} \rho_k}$$

여기서 $\rho_k$는 지연(lag) $k$에서의 자기상관입니다.

### 5.4 Monte Carlo 표준 오차

MCMC 추정량의 표준 오차:

$$\text{MCSE} = \sqrt{\frac{\sigma^2}{N_{\text{eff}}}}$$

여기서 $N_{\text{eff}}$는 유효 샘플 크기입니다.

---

## 6. 실용적 고려사항

### 6.1 Burn-in

초기 상태의 영향을 제거하기 위해 초기 샘플들을 버립니다.

**경험적 지침**:
- 수렴 진단으로 burn-in 길이 결정
- 일반적으로 총 샘플의 10-50%

### 6.2 Thinning

자기상관을 줄이기 위해 일정 간격으로 샘플 저장:

매 $k$번째 샘플만 저장하여 독립성 증가

### 6.3 제안분포 튜닝

#### Random Walk Metropolis
- 수용률 20-50% 목표
- $\sigma$ 너무 작음 → 느린 탐색
- $\sigma$ 너무 큼 → 낮은 수용률

#### HMC 파라미터
- 스텝 크기 $\epsilon$: 수용률 65% 목표
- 궤도 길이 $L$: 자기상관 최소화

### 6.4 적응적 MCMC

실행 중 파라미터를 자동 조정:

**로버츠-로젠탈 조건**: 적응이 다음을 만족해야 수렴 보장
1. **감소 적응**: 적응 크기가 0으로 감소
2. **유계 적응**: 적응량이 유계

---

## 7. 베이지안 추론에서의 응용

### 7.1 사후분포 샘플링

베이즈 정리:
$$p(\theta|D) = \frac{p(D|\theta)p(\theta)}{p(D)}$$

정규화 상수 $p(D)$가 unknown이므로 MCMC 적합:
$$p(\theta|D) \propto p(D|\theta)p(\theta)$$

### 7.2 예측 분포

새로운 관측값 $\tilde{y}$에 대한 예측:
$$p(\tilde{y}|D) = \int p(\tilde{y}|\theta)p(\theta|D)d\theta$$

MCMC 근사:
$$p(\tilde{y}|D) \approx \frac{1}{N}\sum_{i=1}^N p(\tilde{y}|\theta^{(i)})$$

### 7.3 모델 선택

**Deviance Information Criterion (DIC)**:
$$\text{DIC} = D(\bar{\theta}) + 2p_D$$

여기서:
- $D(\theta) = -2\log p(D|\theta)$: deviance
- $p_D$: 유효 파라미터 수

**Watanabe-Akaike Information Criterion (WAIC)**:
더 일반적인 정보 기준으로 MCMC 샘플로 계산 가능

---

## 8. 고차원 문제와 해결책

### 8.1 차원의 저주

고차원에서 MCMC의 주요 도전:
- 느린 혼합
- 긴 자기상관 시간
- 탐색 공간의 기하급수적 증가

### 8.2 기하학적 MCMC

매니폴드의 기하학적 구조 이용:
- **Riemannian Manifold HMC**: 곡률을 고려한 HMC
- **Geodesic Monte Carlo**: 측지선을 따른 제안

### 8.3 Variational MCMC

변분 추론과 MCMC의 결합:
- 변분 추론으로 좋은 초기값 제공
- MCMC로 변분 근사의 한계 극복

---

## 9. 최신 발전

### 9.1 Neural MCMC

신경망을 이용한 제안분포 학습:
- **Normalizing Flow**: 복잡한 제안분포 모델링
- **Neural Importance Sampling**: 효율적인 제안 생성

### 9.2 Piecewise Deterministic MCMC

연속 시간 MCMC 방법:
- **Bouncy Particle Sampler**
- **Zig-Zag Sampler**

반사와 점프를 통한 탐색

### 9.3 Quantum Monte Carlo

양자 컴퓨팅을 이용한 MCMC:
- 양자 중첩을 이용한 병렬 탐색
- 특정 문제에서 지수적 가속

---

## 10. 성능 최적화

### 10.1 병렬화

#### 독립 체인 병렬화
여러 체인을 독립적으로 실행 후 결합

#### 체인 내 병렬화
- HMC의 그래디언트 계산 병렬화
- Gibbs 샘플링의 조건부 독립 변수들 동시 업데이트

### 10.2 메모리 효율성

#### 온라인 통계
평균, 분산 등을 온라인으로 계산하여 메모리 절약

#### 스트리밍 MCMC
메모리에 모든 샘플을 저장하지 않고 필요한 통계량만 업데이트

### 10.3 GPU 가속

- 대규모 행렬 연산의 GPU 병렬화
- 다중 체인의 GPU 실행

---

## 11. 진단과 검증

### 11.1 시각적 진단

#### Trace Plot
```
시간 → 파라미터 값
- 수평 띠: 좋은 혼합
- 경향성: 미수렴
- 스파이크: 수용률 문제
```

#### Autocorrelation Plot
자기상관의 감소율로 혼합 속도 평가

#### Rank Plot
여러 체인의 순위 분포로 일치성 확인

### 11.2 수치적 진단

#### 분할 $\hat{R}$ (Split-$\hat{R}$)
각 체인을 반으로 나누어 더 보수적인 진단

#### Bulk ESS와 Tail ESS
분포의 중앙과 꼬리에서의 유효 샘플 크기

---

## 12. 실제 구현 가이드라인

### 12.1 MCMC 파이프라인

1. **모델 정의**: 우도 함수와 사전분포
2. **초기값 설정**: 여러 분산된 시작점
3. **warm-up**: 적응적 튜닝
4. **샘플링**: 메인 MCMC 실행
5. **진단**: 수렴 및 혼합 확인
6. **후처리**: 추정량 계산 및 신뢰구간

### 12.2 일반적 실수 방지

#### 부적절한 초기값
- 모든 체인이 같은 점에서 시작
- 저확률 영역에서 시작

#### 불충분한 warm-up
- 너무 짧은 burn-in
- 적응 없이 고정 파라미터 사용

#### 잘못된 수렴 진단
- 단일 체인만 확인
- trace plot만으로 판단

### 12.3 베스트 프랙티스

1. **여러 체인 실행**: 최소 4개 체인
2. **분산된 초기값**: overdispersed initialization
3. **충분한 warm-up**: 최소 1000 iteration
4. **다양한 진단**: $\hat{R}$, ESS, trace plot
5. **민감도 분석**: 사전분포와 초기값 변경
6. **예측 검증**: posterior predictive check

---

## 결론

MCMC는 현대 베이지안 통계학의 핵심 도구입니다. **주요 특징**:

**이론적 강점**:
- 강력한 수학적 기초 (마르코프 체인 이론)
- 다양한 알고리즘과 개선 방법
- 수렴성에 대한 이론적 보장

**실용적 가치**:
- 복잡한 모델에서의 추론 가능
- 고차원 문제 해결
- 불확실성의 완전한 정량화

**현대적 발전**:
- 자동 튜닝 (NUTS 등)
- 기하학적 방법 (HMC, RMHMC)
- 기계학습과의 융합

MCMC의 성공적 사용을 위해서는 이론적 이해와 실용적 경험이 모두 필요하며, 적절한 진단과 검증이 필수적입니다. 미래에는 양자 컴퓨팅, 신경망 기반 방법, 그리고 대규모 분산 컴퓨팅과의 결합을 통해 더욱 발전할 것으로 예상됩니다.