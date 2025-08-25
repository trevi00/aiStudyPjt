# Day 37: 중요도 샘플링 (Importance Sampling)
## Importance Sampling Theory and Advanced Applications

### 개요
중요도 샘플링은 몬테카를로 방법의 고급 기법으로, 효율적인 확률적 추정을 위해 표본 추출 분포를 전략적으로 선택하는 방법입니다. 특히 희귀 사건의 확률 추정, 고차원 적분 계산, 그리고 베이지안 추론에서 핵심적인 역할을 합니다.

---

## 1. 중요도 샘플링의 기본 원리

### 1.1 기본 아이디어

목표 분포 $p(x)$에서 함수 $f(x)$의 기댓값을 계산하고 싶지만, $p(x)$에서 직접 샘플링하기 어려운 경우가 있습니다:

$$\mu = \mathbb{E}_p[f(x)] = \int f(x) p(x) dx$$

이때 **제안분포(proposal distribution)** $q(x)$를 도입하여:

$$\mu = \int f(x) \frac{p(x)}{q(x)} q(x) dx = \mathbb{E}_q\left[f(x) \frac{p(x)}{q(x)}\right]$$

### 1.2 중요도 샘플링 추정량

제안분포 $q(x)$에서 $x_1, x_2, \ldots, x_n$을 샘플링하면:

$$\hat{\mu}_{IS} = \frac{1}{n} \sum_{i=1}^n f(x_i) w_i$$

여기서 **중요도 가중치(importance weights)**는:

$$w_i = \frac{p(x_i)}{q(x_i)}$$

### 1.3 일치성과 수렴성

중요도 샘플링 추정량은 다음 조건하에서 일치추정량입니다:
- $q(x) > 0$ whenever $f(x)p(x) \neq 0$ (support 조건)
- $\mathbb{E}_q[|f(x)w(x)|] < \infty$ (유한 분산 조건)

**대수의 법칙**에 의해:
$$\hat{\mu}_{IS} \xrightarrow{a.s.} \mu \quad \text{as } n \to \infty$$

---

## 2. 분산 분석과 최적 제안분포

### 2.1 중요도 샘플링의 분산

중요도 샘플링 추정량의 분산은:

$$\text{Var}[\hat{\mu}_{IS}] = \frac{1}{n} \left( \int \frac{f^2(x)p^2(x)}{q(x)} dx - \mu^2 \right)$$

이를 다음과 같이 쓸 수 있습니다:

$$\text{Var}[\hat{\mu}_{IS}] = \frac{1}{n} \mathbb{E}_q\left[\left(\frac{f(x)p(x)}{q(x)}\right)^2\right] - \frac{\mu^2}{n}$$

### 2.2 최적 제안분포

**정리**: 분산을 최소화하는 최적 제안분포는:

$$q^*(x) = \frac{|f(x)|p(x)}{\int |f(t)|p(t) dt}$$

이때 최소 분산은:
$$\text{Var}^*[\hat{\mu}_{IS}] = \frac{1}{n}\left[\left(\int |f(x)|p(x) dx\right)^2 - \mu^2\right]$$

**실용적 함의**: 최적 제안분포는 $|f(x)|p(x)$에 비례합니다. 즉, 함수값이 크고 확률밀도가 높은 영역을 더 많이 샘플링해야 합니다.

### 2.3 분산 폭발 문제

잘못된 제안분포 선택시 분산이 급격히 증가할 수 있습니다:
- **Tail이 얇은 제안분포**: $q(x)$가 $p(x)$보다 빠르게 감소하는 경우
- **차원의 저주**: 고차원에서 가중치의 분산이 지수적으로 증가

---

## 3. 고급 중요도 샘플링 기법

### 3.1 적응적 중요도 샘플링 (Adaptive IS)

제안분포의 파라미터를 반복적으로 개선:

1. **초기 제안분포** $q_0(x)$에서 샘플링
2. **가중치 분석**을 통해 파라미터 업데이트
3. **개선된 제안분포** $q_1(x)$ 사용
4. 수렴할 때까지 반복

#### 평균과 공분산 업데이트
가우시안 제안분포의 경우:
$$\mu_{k+1} = \frac{\sum_i w_i x_i}{\sum_i w_i}$$
$$\Sigma_{k+1} = \frac{\sum_i w_i (x_i - \mu_{k+1})(x_i - \mu_{k+1})^T}{\sum_i w_i}$$

### 3.2 Multiple Importance Sampling (MIS)

여러 제안분포를 동시에 사용하여 견고성 향상:

$$\hat{\mu}_{MIS} = \sum_{j=1}^m \frac{1}{n_j} \sum_{i=1}^{n_j} \frac{f(x_{j,i})p(x_{j,i})}{\sum_{k=1}^m n_k q_k(x_{j,i}) / N}$$

여기서:
- $m$: 제안분포 개수
- $n_j$: $j$번째 제안분포에서의 샘플 수
- $N = \sum_j n_j$: 총 샘플 수

#### Balance Heuristic
최적에 가까운 가중치 결합:
$$\hat{\mu}_{balance} = \sum_{j=1}^m \sum_{i=1}^{n_j} w_{j,i} f(x_{j,i})$$

여기서:
$$w_{j,i} = \frac{n_j q_j(x_{j,i})}{\sum_{k=1}^m n_k q_k(x_{j,i})}$$

### 3.3 Sequential Importance Sampling

시간 변화 시스템에 대한 확장:

$$p(x_{0:t} | y_{0:t}) \propto p(x_0) \prod_{s=1}^t p(x_s | x_{s-1}) p(y_s | x_s)$$

#### 순차적 가중치 업데이트
$$w_t^{(i)} = w_{t-1}^{(i)} \frac{p(y_t | x_t^{(i)}) p(x_t^{(i)} | x_{t-1}^{(i)})}{q(x_t^{(i)} | x_{t-1}^{(i)}, y_t)}$$

---

## 4. 희귀 사건 시뮬레이션

### 4.1 문제 설정

희귀 사건 $A = \{f(X) > \gamma\}$의 확률을 추정:

$$p = P(A) = P(f(X) > \gamma) = \int_A p(x) dx$$

표준 몬테카를로는 매우 비효율적 (대부분의 샘플이 0에 기여).

### 4.2 Exponential Tilting

지수적 기울기를 통한 분포 변환:

$$q_\theta(x) = \frac{p(x) e^{\theta f(x)}}{M(\theta)}$$

여기서 $M(\theta) = \int p(x) e^{\theta f(x)} dx$는 정규화 상수입니다.

#### 최적 틸팅 파라미터
$$\theta^* = \arg\min_\theta \text{Var}_\theta[\mathbb{I}_A e^{-\theta f(X)}]$$

### 4.3 Cross-Entropy 방법

적응적으로 최적 파라미터를 찾는 방법:

1. **초기 파라미터** $\theta_0$로 시작
2. **엘리트 샘플** 선택 (상위 $\rho$ 분위수)
3. **파라미터 업데이트**: 엘리트 샘플로부터 최우추정
4. 수렴까지 반복

---

## 5. 베이지안 계산에서의 응용

### 5.1 사후분포 샘플링

베이즈 정리에서:
$$p(\theta | D) = \frac{p(D | \theta) p(\theta)}{p(D)}$$

정규화 상수 $p(D)$ 계산이 어려운 경우, 중요도 샘플링 사용:
$$\mathbb{E}[h(\theta) | D] = \frac{\mathbb{E}_q[h(\theta) w(\theta)]}{\mathbb{E}_q[w(\theta)]}$$

여기서:
$$w(\theta) = \frac{p(D | \theta) p(\theta)}{q(\theta)}$$

### 5.2 Self-Normalized Importance Sampling

정규화 상수를 모르는 경우:
$$\hat{\mu}_{SNIS} = \frac{\sum_{i=1}^n \tilde{w}_i f(x_i)}{\sum_{i=1}^n \tilde{w}_i}$$

여기서 $\tilde{w}_i = \frac{p(x_i)}{q(x_i)}$ (정규화되지 않은 가중치).

#### 편향성
SNIS는 편향추정량이지만, 다음이 성립:
$$\hat{\mu}_{SNIS} \xrightarrow{a.s.} \mu \quad \text{as } n \to \infty$$

### 5.3 Effective Sample Size

가중치의 효과성 측정:
$$\text{ESS} = \frac{(\sum_{i=1}^n w_i)^2}{\sum_{i=1}^n w_i^2} = \frac{1}{\sum_{i=1}^n \bar{w}_i^2}$$

여기서 $\bar{w}_i = \frac{w_i}{\sum_j w_j}$는 정규화된 가중치입니다.

**해석**: ESS는 동등한 효과를 가지는 독립 샘플의 수를 나타냅니다.

---

## 6. 고차원 문제와 해결책

### 6.1 차원의 저주

고차원에서 중요도 샘플링의 주요 도전:
- **가중치 분산 급증**: 차원이 증가할수록 가중치의 분산이 지수적 증가
- **ESS 감소**: 대부분의 가중치가 0에 가까워짐
- **제안분포 설계 어려움**: 고차원에서 적절한 제안분포 찾기 어려움

### 6.2 Layered Adaptive Importance Sampling

다층 적응 접근법:
1. **저차원 부공간**에서 중요 영역 식별
2. **점진적 차원 확장**
3. **각 층에서 제안분포 적응**

### 6.3 Mixture Proposals

혼합 제안분포 사용:
$$q(x) = \sum_{k=1}^K \pi_k q_k(x)$$

각 성분은 다른 영역을 담당:
- **Local components**: 고확률 영역 탐색
- **Global components**: 전역 탐색
- **Tail components**: 희귀 영역 처리

---

## 7. 실용적 구현 고려사항

### 7.1 수치적 안정성

#### 로그 스케일 계산
큰 가중치로 인한 수치 오버플로우 방지:
$$\log w_i = \log p(x_i) - \log q(x_i)$$

#### 로그-합-지수 트릭
$$\log\left(\sum_i e^{a_i}\right) = \max_i a_i + \log\left(\sum_i e^{a_i - \max_i a_i}\right)$$

### 7.2 진단과 모니터링

#### 가중치 진단
- **최대 가중치**: 극단적 가중치 감지
- **가중치 분산**: 분산 폭발 조기 감지
- **ESS 모니터링**: 샘플링 효율성 추적

#### 수렴 진단
- **Running average**: 추정값의 시간적 변화
- **Geweke diagnostic**: 체인의 다른 부분 간 비교
- **Multiple chain comparison**: 여러 독립 체인 비교

### 7.3 병렬화 전략

#### 독립적 병렬화
각 프로세서에서 독립적으로 샘플링 후 결과 결합:
$$\hat{\mu} = \frac{\sum_{j=1}^P n_j \hat{\mu}_j}{\sum_{j=1}^P n_j}$$

#### 적응적 병렬화
마스터-워커 구조로 제안분포 파라미터 공유 업데이트

---

## 8. 특수한 응용 분야

### 8.1 금융 위험 관리

#### Value at Risk (VaR) 계산
포트폴리오 손실분포의 꼬리 확률:
$$\text{VaR}_\alpha = \inf\{x : P(L > x) \leq 1-\alpha\}$$

희귀 사건 (극단 손실) 시뮬레이션에 중요도 샘플링 적용.

#### 신용 위험 모델링
디폴트 상관관계가 높은 상황에서의 포트폴리오 손실 분포 추정.

### 8.2 통신 시스템

#### 오류 확률 추정
디지털 통신에서 심볼 오류율 (SER) 계산:
$$P_e = P(\text{decision error})$$

고신호대잡음비에서 희귀 사건.

### 8.3 신뢰성 공학

#### 시스템 신뢰도
복잡한 시스템의 고장 확률:
$$P_f = P(\text{system failure})$$

각 구성 요소의 고장이 희귀하지만 전체 시스템 성능에 중요.

---

## 9. 최신 발전 방향

### 9.1 Machine Learning과의 융합

#### Neural Importance Sampling
신경망을 이용한 제안분포 학습:
- **Variational inference**: VI와 IS의 결합
- **Normalizing flows**: 복잡한 제안분포 모델링
- **Adversarial training**: 최적 제안분포 자동 생성

#### Gradient-based Adaptation
그래디언트 정보를 이용한 효율적 파라미터 업데이트:
$$\nabla_\theta \text{Var}[\hat{\mu}_{IS}(\theta)]$$

### 9.2 Quantum Monte Carlo

양자 컴퓨팅과 중요도 샘플링:
- **Quantum speedup**: 특정 조건에서 지수적 가속
- **Hybrid algorithms**: 고전-양자 결합 접근법

### 9.3 분산 컴퓨팅

#### 블록체인 기반 샘플링
분산 네트워크에서의 협력적 중요도 샘플링.

#### 페더레이트 러닝
여러 기관의 데이터를 직접 공유하지 않고 베이지안 추론.

---

## 10. 실습 지침과 베스트 프랙티스

### 10.1 제안분포 선택 가이드

1. **Domain knowledge 활용**: 문제 특성에 맞는 분포 선택
2. **Pilot runs**: 작은 샘플로 여러 후보 비교
3. **Mixture approaches**: 단일 분포의 한계 극복
4. **Adaptive refinement**: 점진적 개선

### 10.2 성능 최적화

1. **Early stopping**: 수렴 감지시 조기 종료
2. **Importance resampling**: 높은 가중치 샘플 복제
3. **Control variates**: 중요도 샘플링과 결합
4. **Stratification**: 층화된 중요도 샘플링

### 10.3 일반적 실수 방지

1. **Support mismatch**: 제안분포 지지집합 확인
2. **Infinite variance**: 가중치 분산 모니터링
3. **Biased estimation**: 자기정규화의 편향성 인식
4. **Overconfidence**: ESS 기반 불확실성 정량화

---

## 결론

중요도 샘플링은 현대 계산 통계학의 핵심 도구로, 다음과 같은 장점을 제공합니다:

**주요 장점**:
- 희귀 사건의 효율적 추정
- 복잡한 분포에서의 추론 가능
- 병렬화 및 적응적 개선 가능
- 다양한 응용 분야에서 활용

**주요 도전과제**:
- 적절한 제안분포 설계
- 고차원에서의 효율성 문제
- 가중치 분산 제어
- 수치적 안정성 보장

미래 발전 방향으로는 머신러닝과의 융합, 자동화된 제안분포 설계, 그리고 양자 컴퓨팅 활용 등이 있습니다. 중요도 샘플링은 계속해서 베이지안 추론, 위험 관리, 그리고 복잡한 시스템 분석의 핵심 방법론으로 자리잡을 것입니다.