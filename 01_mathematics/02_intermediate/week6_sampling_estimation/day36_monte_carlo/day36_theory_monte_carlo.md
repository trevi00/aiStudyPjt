# Day 36: 몬테카를로 방법 (Monte Carlo Methods)
## Monte Carlo Methods Theory and Applications

### 개요
몬테카를로 방법은 확률적 샘플링을 통해 수치적 문제를 해결하는 강력한 기법입니다. 복잡한 적분 계산, 최적화 문제, 그리고 불확실성이 있는 시스템의 분석에 널리 사용됩니다. 머신러닝에서는 베이지안 추론, 강화학습, 그리고 확률적 최적화에서 핵심적인 역할을 합니다.

---

## 1. 몬테카를로 방법의 기본 원리

### 1.1 기본 아이디어

몬테카를로 방법의 핵심은 **확률적 샘플링을 통한 수치적 근사**입니다.

#### 수치적 적분 문제
다음과 같은 적분을 계산하고 싶다고 가정합시다:

$$I = \int_a^b f(x) dx$$

이를 몬테카를로 방법으로 근사하면:

$$I \approx \frac{b-a}{N} \sum_{i=1}^N f(x_i)$$

여기서 $x_i$는 $[a,b]$ 구간에서 균등하게 샘플링된 점들입니다.

#### 일반적인 기댓값 계산
확률분포 $p(x)$에 대해 함수 $f(x)$의 기댓값을 계산하는 경우:

$$\mathbb{E}[f(x)] = \int f(x) p(x) dx \approx \frac{1}{N} \sum_{i=1}^N f(x_i)$$

여기서 $x_i \sim p(x)$입니다.

### 1.2 대수의 법칙 (Law of Large Numbers)

몬테카를로 추정량의 수렴성은 대수의 법칙에 의해 보장됩니다:

$$\lim_{N \to \infty} \frac{1}{N} \sum_{i=1}^N f(x_i) = \mathbb{E}[f(x)]$$

### 1.3 중심극한정리와 오차 분석

몬테카를로 추정량의 오차는 중심극한정리에 의해 분석됩니다:

$$\frac{\hat{\mu}_N - \mu}{\sqrt{\text{Var}[f]/N}} \xrightarrow{d} \mathcal{N}(0,1)$$

여기서:
- $\hat{\mu}_N = \frac{1}{N} \sum_{i=1}^N f(x_i)$ (몬테카를로 추정값)
- $\mu = \mathbb{E}[f(x)]$ (참값)
- $\text{Var}[f] = \text{Var}[f(x)]$ (함수 $f$의 분산)

**핵심 통찰**: 오차는 $O(1/\sqrt{N})$으로 감소하며, 이는 차원에 무관합니다!

---

## 2. 기본적인 몬테카를로 적분

### 2.1 균등 샘플링을 통한 적분

#### 1차원 적분
$$I = \int_0^1 f(x) dx \approx \frac{1}{N} \sum_{i=1}^N f(U_i)$$

여기서 $U_i \sim \text{Uniform}(0,1)$입니다.

#### 다차원 적분
$$I = \int_{[0,1]^d} f(\mathbf{x}) d\mathbf{x} \approx \frac{1}{N} \sum_{i=1}^N f(\mathbf{U}_i)$$

여기서 $\mathbf{U}_i \sim \text{Uniform}([0,1]^d)$입니다.

### 2.2 Hit-or-Miss 방법

Hit-or-Miss 방법은 영역의 면적이나 부피를 추정하는 데 사용됩니다.

#### 원의 면적 추정 예시
단위원 $x^2 + y^2 \leq 1$의 면적을 추정:

1. $[-1,1] \times [-1,1]$ 사각형에서 균등하게 점을 샘플링
2. 단위원 내부에 있는 점의 비율을 계산
3. 원의 면적 = $4 \times$ (내부 점 비율)

수학적으로:
$$\pi \approx 4 \times \frac{\text{단위원 내부 점 수}}{N}$$

### 2.3 일반적인 영역에서의 적분

임의의 영역 $D$에서의 적분:

$$I = \int_D f(\mathbf{x}) d\mathbf{x}$$

방법:
1. $D$를 포함하는 간단한 영역 $B$ (예: 직사각형)를 선택
2. $B$에서 균등하게 점을 샘플링
3. $D$ 내부에 있는 점들만 사용하여 적분 계산

$$I \approx |B| \times \frac{\sum_{\mathbf{x}_i \in D} f(\mathbf{x}_i)}{N_{in}}$$

여기서 $N_{in}$은 $D$ 내부에 있는 점의 수입니다.

---

## 3. 확률분포 샘플링

### 3.1 역함수 변환 방법 (Inverse Transform Method)

누적분포함수 $F(x) = P(X \leq x)$가 알려진 경우:

1. 균등분포 $U \sim \text{Uniform}(0,1)$에서 샘플
2. $X = F^{-1}(U)$로 변환

**예시 - 지수분포**:
- CDF: $F(x) = 1 - e^{-\lambda x}$
- 역함수: $F^{-1}(u) = -\frac{\ln(1-u)}{\lambda}$

### 3.2 거부 샘플링 (Rejection Sampling)

복잡한 분포 $p(x)$에서 샘플링하고 싶을 때:

1. 간단한 제안분포 $q(x)$ 선택
2. 상수 $M$에 대해 $p(x) \leq M \cdot q(x)$가 성립하도록 함
3. 알고리즘:
   - $x \sim q(x)$ 샘플링
   - $u \sim \text{Uniform}(0,1)$ 샘플링
   - $u \leq \frac{p(x)}{M \cdot q(x)}$이면 $x$ 채택, 아니면 거부

**수용률**: $\frac{1}{M}$

### 3.3 Box-Muller 변환

표준정규분포 $\mathcal{N}(0,1)$에서 샘플링:

1. $U_1, U_2 \sim \text{Uniform}(0,1)$ 독립 샘플링
2. 변환:
   $$X_1 = \sqrt{-2\ln U_1} \cos(2\pi U_2)$$
   $$X_2 = \sqrt{-2\ln U_1} \sin(2\pi U_2)$$

결과: $X_1, X_2 \sim \mathcal{N}(0,1)$ 독립

---

## 4. 분산 감소 기법 (Variance Reduction Techniques)

### 4.1 대조변수법 (Control Variates)

기본 아이디어: 참값을 알고 있는 함수를 활용하여 분산을 줄입니다.

$g(x)$의 기댓값 $\mathbb{E}[g(x)] = \mu_g$를 안다면:

$$\hat{\mu}_c = \frac{1}{N} \sum_{i=1}^N [f(x_i) - c(g(x_i) - \mu_g)]$$

최적 제어 파라미터:
$$c^* = \frac{\text{Cov}[f,g]}{\text{Var}[g]}$$

분산 감소 효과:
$$\text{Var}[\hat{\mu}_c] = \text{Var}[\hat{\mu}](1 - \rho_{fg}^2)$$

여기서 $\rho_{fg}$는 $f$와 $g$ 간의 상관계수입니다.

### 4.2 대척변수법 (Antithetic Variates)

음의 상관관계를 가진 샘플을 사용하여 분산을 줄입니다.

기본 방법: $U$와 $1-U$를 쌍으로 사용
$$\hat{\mu}_a = \frac{1}{2N} \sum_{i=1}^N [f(F^{-1}(U_i)) + f(F^{-1}(1-U_i))]$$

### 4.3 계층화 샘플링 (Stratified Sampling)

표본 공간을 여러 층으로 나누고 각 층에서 샘플링:

$$\hat{\mu}_s = \sum_{j=1}^k w_j \hat{\mu}_j$$

여기서:
- $k$: 층의 수
- $w_j$: 층 $j$의 가중치
- $\hat{\mu}_j$: 층 $j$에서의 추정값

분산:
$$\text{Var}[\hat{\mu}_s] = \sum_{j=1}^k w_j^2 \frac{\sigma_j^2}{n_j}$$

---

## 5. 몬테카를로와 머신러닝

### 5.1 베이지안 추론에서의 응용

사후분포에서 샘플링:
$$p(\theta|D) = \frac{p(D|\theta)p(\theta)}{p(D)}$$

예측 분포:
$$p(y_{new}|D) = \int p(y_{new}|\theta) p(\theta|D) d\theta \approx \frac{1}{N} \sum_{i=1}^N p(y_{new}|\theta_i)$$

### 5.2 강화학습에서의 몬테카를로

**몬테카를로 정책 평가**:
상태 $s$에서의 가치함수:
$$V(s) = \mathbb{E}[G_t | S_t = s]$$

몬테카를로 추정:
$$V(s) \approx \frac{1}{N} \sum_{i=1}^N G_t^{(i)}$$

여기서 $G_t^{(i)}$는 $i$번째 에피소드에서 상태 $s$로부터의 수익입니다.

### 5.3 확률적 최적화

**확률적 경사하강법 (SGD)**:
$$\theta_{t+1} = \theta_t - \eta \nabla f(\theta_t, \xi_t)$$

여기서 $\xi_t$는 확률적 노이즈입니다.

---

## 6. 고급 몬테카를로 방법

### 6.1 중요도 샘플링 (Importance Sampling)

목표 분포 $p(x)$에서 직접 샘플링이 어려운 경우, 제안분포 $q(x)$ 사용:

$$\mathbb{E}_p[f(x)] = \int f(x) p(x) dx = \int f(x) \frac{p(x)}{q(x)} q(x) dx$$

몬테카를로 추정:
$$\mathbb{E}_p[f(x)] \approx \frac{1}{N} \sum_{i=1}^N f(x_i) w_i$$

여기서:
- $x_i \sim q(x)$
- $w_i = \frac{p(x_i)}{q(x_i)}$ (중요도 가중치)

### 6.2 Sequential Monte Carlo (Particle Filter)

시간 변화하는 시스템의 상태 추정:

$$p(x_t | y_{1:t}) \approx \sum_{i=1}^N w_t^{(i)} \delta(x_t - x_t^{(i)})$$

여기서:
- $x_t^{(i)}$: 시간 $t$에서의 $i$번째 파티클
- $w_t^{(i)}$: 해당 파티클의 가중치

### 6.3 Quasi-Monte Carlo

**저불일치 수열 (Low-Discrepancy Sequences)** 사용:
- Halton 수열
- Sobol 수열
- Latin Hypercube 샘플링

의사확률적 방법으로 더 빠른 수렴률 달성: $O((\log N)^d / N)$

---

## 7. 실제 응용 사례

### 7.1 금융 공학

**옵션 가격 결정**:
Black-Scholes 모델에서 유럽형 콜옵션:

$$C = e^{-rT} \mathbb{E}[\max(S_T - K, 0)]$$

몬테카를로 시뮬레이션:
$$S_T = S_0 e^{(r-\sigma^2/2)T + \sigma\sqrt{T}Z}$$

여기서 $Z \sim \mathcal{N}(0,1)$입니다.

### 7.2 물리학 시뮬레이션

**통계역학**:
이징 모델에서 자화도 계산:
$$\langle M \rangle = \frac{1}{N} \sum_{i=1}^N M(\sigma_i)$$

### 7.3 베이지안 딥러닝

**가중치 불확실성**:
$$p(y|x, D) = \int p(y|x, w) p(w|D) dw$$

드롭아웃을 통한 근사적 베이지안 추론.

---

## 8. 계산 복잡도와 실용적 고려사항

### 8.1 수렴 속도

- **표준 몬테카를로**: $O(N^{-1/2})$
- **Quasi-Monte Carlo**: $O((\log N)^d / N)$
- **차원의 저주**: 고차원에서는 여전히 도전적

### 8.2 병렬화

몬테카를로 방법은 **완벽히 병렬화 가능**:
- 각 프로세서에서 독립적으로 샘플 생성
- 결과를 평균하여 최종 추정값 계산

### 8.3 적응적 샘플링

**적응적 샘플 크기**:
신뢰구간이 원하는 정확도에 도달할 때까지 샘플링 계속:

$$N^* = \min\{N : \frac{1.96\hat{\sigma}}{\sqrt{N}} \leq \epsilon\}$$

---

## 9. 진단 및 검증

### 9.1 수렴 진단

**실행 평균 플롯**:
$$\hat{\mu}_n = \frac{1}{n} \sum_{i=1}^n f(x_i)$$

$\hat{\mu}_n$이 안정화되는지 확인.

**자기상관 분석**:
연속 샘플 간의 상관관계 확인:
$$\rho_k = \frac{\text{Cov}[X_t, X_{t+k}]}{\text{Var}[X_t]}$$

### 9.2 정확도 평가

**몬테카를로 표준오차**:
$$\text{MCSE} = \frac{\hat{\sigma}}{\sqrt{N}}$$

**유효 샘플 크기**:
$$N_{eff} = \frac{N}{1 + 2\sum_{k=1}^{\infty} \rho_k}$$

---

## 결론

몬테카를로 방법은 현대 계산 통계학과 머신러닝의 핵심 도구입니다. 단순한 원리에도 불구하고 복잡한 고차원 문제를 해결할 수 있는 강력한 능력을 제공합니다. 

**주요 장점**:
- 차원에 무관한 수렴률
- 병렬화 용이성
- 복잡한 분포 처리 가능
- 불확실성 정량화

**주요 단점**:
- 느린 수렴 속도 ($O(N^{-1/2})$)
- 고차원에서의 샘플 효율성 문제
- 랜덤 오차의 존재

미래의 발전 방향으로는 적응적 샘플링, 딥러닝과의 결합, 그리고 양자 컴퓨팅을 활용한 몬테카를로 방법 등이 있습니다.