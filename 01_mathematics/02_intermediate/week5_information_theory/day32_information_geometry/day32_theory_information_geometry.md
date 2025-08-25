# Day 32 이론: 정보 기하학 완전 가이드

## 📚 목차
1. [정보 기하학 개요](#1-정보-기하학-개요)
2. [Fisher 정보 행렬](#2-fisher-정보-행렬)
3. [자연 그래디언트](#3-자연-그래디언트)
4. [통계적 다양체](#4-통계적-다양체)
5. [α-연결과 β-연결](#5-α-연결과-β-연결)
6. [정보 기하학적 최적화](#6-정보-기하학적-최적화)
7. [변분 추론에서의 정보 기하학](#7-변분-추론에서의-정보-기하학)
8. [신경망에서의 응용](#8-신경망에서의-응용)
9. [고급 주제들](#9-고급-주제들)
10. [실습 연결 포인트](#10-실습-연결-포인트)

---

## 1. 정보 기하학 개요

### 1.1 정보 기하학의 탄생

#### 1.1.1 Amari의 기여
```
정보 기하학 (Information Geometry, 1982)
- 확률분포들의 공간을 미분기하학적으로 연구
- 통계학과 기하학의 만남
- 최적화와 학습의 기하학적 이해

핵심 아이디어:
- 확률분포 = 기하학적 공간의 점
- KL 발산 = 거리의 일반화
- Fisher 정보 = Riemannian 계량
```

#### 1.1.2 기본 철학
```
유클리드 공간에서의 최적화:
∇f = 0 → 최적점

곡면에서의 최적화:
∇̃f = 0 → 곡면 위의 최적점
∇̃ = G⁻¹∇ (자연 그래디언트)

여기서 G는 계량 텐서 (Fisher 정보 행렬)
```

### 1.2 확률분포의 다양체

#### 1.2.1 통계적 모델
```
통계적 모델: S = {p(x|θ) : θ ∈ Θ}

매개변수 공간 Θ → 확률분포 공간
θ ↦ p(x|θ)

좌표계:
1. 매개변수 좌표 θᵢ
2. 기댓값 좌표 ηᵢ = E[φᵢ(x)]
3. 혼합 좌표

각 좌표계마다 다른 기하학적 성질
```

#### 1.2.2 지수족 다양체
```
지수족: p(x|θ) = exp(θᵀt(x) - ψ(θ))h(x)

자연 매개변수: θ = (θ₁, ..., θₖ)
충분 통계량: t(x) = (t₁(x), ..., tₖ(x))
로그 분할 함수: ψ(θ)

기댓값 매개변수: η = ∇ψ(θ) = E[t(x)]

Legendre 변환: ψ(θ) ↔ φ(η)
```

### 1.3 곡률과 연결

#### 1.3.1 Riemannian 기하학 기초
```
다양체 M에서:
- 계량 텐서 g: 각 점에서 내적 정의
- 연결 ∇: 벡터장의 미분 정의
- 곡률 텐서 R: 공간의 굽힘 측정

정보 기하학에서:
- Fisher 정보 행렬 = Riemannian 계량
- α-연결 = 아핀 연결의 일반화
- α-곡률 = 일반화된 곡률
```

#### 1.3.2 쌍대 구조
```
쌍대 연결: ∇⁽α⁾와 ∇⁽⁻α⁾

특별한 경우:
- α = 1: e-연결 (지수적 연결)
- α = -1: m-연결 (혼합 연결)  
- α = 0: Levi-Civita 연결

쌍대성: 한 연결에서 평평한 좌표계 = 다른 연결에서 직교 좌표계
```

---

## 2. Fisher 정보 행렬

### 2.1 Fisher 정보의 정의

#### 2.1.1 스칼라 매개변수
```
단일 매개변수 θ에 대한 Fisher 정보:

I(θ) = E[(∂log p(x|θ)/∂θ)²]
     = -E[∂²log p(x|θ)/∂θ²]
     = ∫ (∂log p(x|θ)/∂θ)² p(x|θ) dx

해석: 매개변수에 대한 "민감도"의 측도
```

#### 2.1.2 벡터 매개변수
```
다변수 매개변수 θ = (θ₁, ..., θₖ)에 대한 Fisher 정보 행렬:

I(θ)ᵢⱼ = E[∂log p(x|θ)/∂θᵢ · ∂log p(x|θ)/∂θⱼ]
        = -E[∂²log p(x|θ)/∂θᵢ∂θⱼ]

행렬 형태:
I(θ) = E[∇θ log p(x|θ) ∇θ log p(x|θ)ᵀ]
```

### 2.2 Fisher 정보의 성질

#### 2.2.1 기본 성질들
```
1. 양정치성: I(θ) ≽ 0 (양반정치)
   등호는 θ가 식별 불가능할 때

2. 불변성: 재매개화에 대한 변환 법칙
   θ → φ = φ(θ)일 때:
   I_φ(φ) = (∂θ/∂φ)ᵀ I_θ(θ) (∂θ/∂φ)

3. 가산성: 독립 관측에 대해
   I_n(θ) = n · I₁(θ)

4. Cramér-Rao 하한:
   Var(T) ≥ (∇g(θ))ᵀ I(θ)⁻¹ ∇g(θ)
   여기서 E[T] = g(θ)
```

#### 2.2.2 지수족에서의 Fisher 정보
```
지수족 p(x|θ) = exp(θᵀt(x) - ψ(θ))h(x)에서:

I(θ) = ∇²ψ(θ) = Cov(t(x))

로그 분할 함수의 헤시안 = 충분 통계량의 공분산

자연 매개변수에서는 계산이 특히 간단!
```

### 2.3 주요 분포들의 Fisher 정보

#### 2.3.1 가우시안 분포
```
N(μ, σ²)에서:

매개변수 (μ, σ²):
I(μ, σ²) = [1/σ²    0   ]
           [0    1/(2σ⁴)]

매개변수 (μ, σ):
I(μ, σ) = [1/σ²    0  ]
          [0     2/σ²]

자연 매개변수 (θ₁ = μ/σ², θ₂ = -1/(2σ²)):
I(θ₁, θ₂) = [-1/(2θ₂)    0   ]
            [0        1/(2θ₂²)]
```

#### 2.3.2 베르누이 분포
```
Bernoulli(p)에서:

I(p) = 1/(p(1-p))

로지스틱 매개변수 θ = log(p/(1-p)):
I(θ) = 1/4  (상수!)

이것이 로지스틱 회귀에서 Newton 방법이 효과적인 이유
```

#### 2.3.3 다항 분포
```
Multinomial(p₁, ..., pₖ)에서 (제약 Σpᵢ = 1):

I(p)ᵢⱼ = δᵢⱼ/pᵢ - 1/pₖ

여기서 pₖ = 1 - Σᵢ₌₁ᵏ⁻¹ pᵢ

자연 매개변수 θᵢ = log(pᵢ/pₖ):
I(θ)ᵢⱼ = δᵢⱼpᵢ + pᵢpⱼ
```

### 2.4 Fisher 정보의 기하학적 해석

#### 2.4.1 Riemannian 계량으로서
```
Fisher 정보 행렬 = Riemannian 계량

거리 요소: ds² = gᵢⱼ dθᵢ dθⱼ = I(θ)ᵢⱼ dθᵢ dθⱼ

infinitesimal한 매개변수 변화 dθ에 대한
"정보적 거리" = √(dθᵀ I(θ) dθ)

KL 발산의 2차 근사:
D_KL(p_θ||p_{θ+dθ}) ≈ ½ dθᵀ I(θ) dθ
```

#### 2.4.2 측지선과 거리
```
Fisher-Rao 거리:
d_FR(p, q) = inf ∫₀¹ √(θ̇ᵀ(t) I(θ(t)) θ̇(t)) dt

여기서 θ(t)는 p에서 q로의 경로

측지선: Fisher 계량에서 최단 경로
특별히 지수족에서는 명시적 계산 가능
```

---

## 3. 자연 그래디언트

### 3.1 자연 그래디언트의 동기

#### 3.1.1 매개변수화 의존성 문제
```
일반적인 그래디언트 하강법:
θ_{t+1} = θ_t - η ∇L(θ_t)

문제: 매개변수화에 의존적!

예시: θ → φ = Aθ (선형 변환)
∇_φ L = A⁻ᵀ ∇_θ L

같은 함수, 다른 매개변수 → 다른 최적화 경로
```

#### 3.1.2 기하학적 관점
```
자연 그래디언트: 매개변수화에 불변

∇̃L = I(θ)⁻¹ ∇L

업데이트:
θ_{t+1} = θ_t - η I(θ_t)⁻¹ ∇L(θ_t)

기하학적 의미: Fisher 계량에서의 steepest descent
```

### 3.2 자연 그래디언트의 성질

#### 3.2.1 매개변수화 불변성
```
정리: 자연 그래디언트는 매개변수화에 불변

증명: θ → φ = φ(θ)에 대해
∇̃_φ L = I_φ(φ)⁻¹ ∇_φ L
       = (JᵀIJ)⁻¹ Jᵀ∇L  (J = ∂θ/∂φ)
       = J⁻¹I⁻¹∇L
       = J⁻¹∇̃_θ L

변환 법칙과 정확히 일치!
```

#### 3.2.2 수렴 특성
```
자연 그래디언트의 장점:
1. 더 빠른 수렴 (적절한 조건 하에서)
2. 매개변수화에 무관한 수렴률
3. ill-conditioned 문제에서 특히 효과적

단점:
1. Fisher 정보 행렬의 계산과 역행렬
2. 계산 비용 O(d³) vs O(d)
3. 수치적 불안정성 가능
```

### 3.3 실용적 구현

#### 3.3.1 근사 방법들
```
1. 대각선 근사:
   I(θ) ≈ diag(I₁₁, I₂₂, ..., I_dd)

2. 블록 대각선 근사:
   I(θ) ≈ block_diag(I₁, I₂, ..., Iₖ)

3. 저계수 근사:
   I(θ) ≈ UUᵀ + λI (U는 저계수 행렬)

4. 경험적 Fisher 정보:
   Î = (1/n) Σᵢ ∇log p(xᵢ|θ) ∇log p(xᵢ|θ)ᵀ
```

#### 3.3.2 K-FAC (Kronecker-Factored Approximation)
```
신경망에서 Fisher 정보의 Kronecker 인수분해:

가정: 층별 독립성
I ≈ ⊗ᵢ Iᵢ (Kronecker 곱)

각 층 i에 대해:
Iᵢ ≈ Aᵢ ⊗ Sᵢ

여기서:
- Aᵢ: 활성화의 공분산
- Sᵢ: 그래디언트의 공분산

역행렬: (A ⊗ S)⁻¹ = A⁻¹ ⊗ S⁻¹
```

### 3.4 자연 그래디언트의 변형들

#### 3.4.1 Adam과 자연 그래디언트
```
Adam의 정보 기하학적 해석:
v_t = β₂v_{t-1} + (1-β₂)g_t²  (대각선 Fisher 근사)
m_t = β₁m_{t-1} + (1-β₁)g_t   (그래디언트 추정)

업데이트: θ_t = θ_{t-1} - α m̂_t/√v̂_t

Adam ≈ 대각선 자연 그래디언트 + 모멘텀
```

#### 3.4.2 Quasi-Newton 방법들
```
BFGS의 정보 기하학적 관점:
H_t ≈ I(θ_t)⁻¹  (Fisher 정보의 역행렬 근사)

L-BFGS: 메모리 효율적 근사
Hessian-free: 명시적 역행렬 계산 없이
```

---

## 4. 통계적 다양체

### 4.1 다양체 구조

#### 4.1.1 확률 심플렉스
```
k차원 확률 심플렉스:
Δ^{k-1} = {p ∈ ℝ^k : pᵢ ≥ 0, Σpᵢ = 1}

내재적 차원: k-1
경계: pᵢ = 0인 면들

다양체 구조:
- 내부는 smooth manifold
- 경계에서 특이점
```

#### 4.1.2 지수족 다양체
```
지수족의 자연 매개변수 공간:
Θ = {θ : ψ(θ) < ∞}

성질:
- 볼록 집합
- 내부에서 smooth manifold
- 경계에서 특이 거동

기댓값 매개변수 공간:
H = {η = ∇ψ(θ) : θ ∈ int(Θ)}

Legendre 변환으로 연결: ψ* ↔ ψ
```

### 4.2 좌표계들

#### 4.2.1 자연 좌표계 (θ-좌표)
```
지수족에서 자연 매개변수:
p(x|θ) = exp(θᵀt(x) - ψ(θ))

Fisher 정보:
g_{ij}^{(θ)} = ∂²ψ/∂θᵢ∂θⱼ

측지선: θ(t) = θ₀ + vt (직선!)
```

#### 4.2.2 기댓값 좌표계 (η-좌표)  
```
기댓값 매개변수:
ηᵢ = E[tᵢ(x)] = ∂ψ/∂θᵢ

Fisher 정보:
g_{ij}^{(η)} = ∂²ψ*/∂ηᵢ∂ηⱼ

여기서 ψ*는 ψ의 Legendre 변환
```

#### 4.2.3 혼합 좌표계
```
임의의 정규직교 기저 {φᵢ}에 대해:
ξᵢ = ∫ φᵢ(x) p(x) dx

혼합 표현: p(x) = Σᵢ ξᵢ φᵢ(x)

Fisher 정보: Gram 행렬
g_{ij}^{(ξ)} = ∫∫ φᵢ(x)φⱼ(y) p(x)p(y) dxdy
```

### 4.3 곡률과 위상

#### 4.3.1 Gaussian 곡률
```
2차원 Fisher 다양체에서:
K = det(I) / (tr(I))²

예시 - Beta 분포 B(α,β):
K(α,β) = (복잡한 식)

양의 곡률: 구형 기하학
음의 곡률: 쌍곡 기하학
```

#### 4.3.2 위상적 성질
```
확률 심플렉스 Δⁿ:
- 호모토피 타입: n차원 공
- 기본군: 자명
- 호몰로지: 자명 (내부)

지수족 다양체:
- 볼록성으로 인한 단순한 위상
- 경계에서 복잡한 특이 구조
```

---

## 5. α-연결과 β-연결

### 5.1 아핀 연결의 일반화

#### 5.1.1 α-연결의 정의
```
α ∈ ℝ에 대한 α-연결:

Γ_{ij,k}^{(α)} = E[(∂ᵢ∂ⱼ log p + (1-α)/2 ∂ᵢ log p ∂ⱼ log p) ∂ₖ log p]

특별한 경우:
- α = 1: e-연결 (exponential connection)
- α = -1: m-연결 (mixture connection)  
- α = 0: Levi-Civita 연결
```

#### 5.1.2 쌍대 연결
```
α-연결과 (-α)-연결은 Fisher 계량에 대해 쌍대:

∇_X^{(α)} Y + ∇_X^{(-α)} Y = X(g(Y,Z))g

완전히 평형: Fisher 계량 + α-연결 + (-α)-연결
```

### 5.2 평평한 좌표계

#### 5.2.1 α-평평 좌표계
```
α-연결에서 평평한 좌표계:
Γ_{ij,k}^{(α)} = 0

지수족에서:
- α = 1: 자연 매개변수 θᵢ가 1-평평
- α = -1: 기댓값 매개변수 ηᵢ가 (-1)-평평

일반적으로: α-평평 좌표계 존재 ⟺ α-곡률 = 0
```

#### 5.2.2 쌍대 평평 구조
```
지수족은 완전히 쌍대 평평 (dually flat):
- 1-평평 좌표: θ (자연 매개변수)
- (-1)-평평 좌표: η (기댓값 매개변수)
- Fisher 계량: Hessian of ψ(θ) or ψ*(η)

Bregman 발산: D_ψ(θ||θ') = ψ(θ) - ψ(θ') - ∇ψ(θ')ᵀ(θ-θ')
```

### 5.3 α-발산

#### 5.3.1 α-발산의 정의
```
두 분포 p, q에 대한 α-발산:

D_α(p||q) = {
  4/(1-α²)[1 - ∫ p^{(1+α)/2} q^{(1-α)/2} dx]  if α ≠ ±1
  D_KL(p||q)                                    if α = 1
  D_KL(q||p)                                    if α = -1
}

일반화: KL 발산, Hellinger 거리, χ² 발산 등을 포함
```

#### 5.3.2 f-발산과의 관계
```
α-발산은 f-발산의 특수한 경우:
D_f(p||q) = ∫ q(x) f(p(x)/q(x)) dx

α-발산에 대응하는 f:
f_α(t) = 4/(1-α²)[1 - t^{(1+α)/2}]

다양한 α값:
- α = 0: Hellinger 거리
- α = 1: KL 발산  
- α = -1: 역 KL 발산
```

---

## 6. 정보 기하학적 최적화

### 6.1 제약 최적화

#### 6.1.1 Fisher 계량에서의 제약 최적화
```
문제: min f(θ) subject to g(θ) = 0

라그랑주 조건:
∇f + λ∇g = 0  (유클리드)

Fisher 계량에서:
I⁻¹∇f + λI⁻¹∇g = 0  (정보 기하학적)

결과: 다른 제약면, 다른 최적화 경로
```

#### 6.1.2 사영 기법
```
제약 다양체 M ⊂ 통계적 다양체 S

정보 기하학적 사영:
P_M(p) = argmin_{q∈M} D_KL(p||q)

예시: 독립성 제약
M = {p : I(X;Y) = 0}
사영: p(x,y) → p(x)p(y)
```

### 6.2 EM 알고리즘의 정보 기하학

#### 6.2.1 EM의 기하학적 해석
```
E-step: 사후 분포 계산
p(z|x,θ^{(t)}) ∝ p(x,z|θ^{(t)})

M-step: 매개변수 업데이트  
θ^{(t+1)} = argmax_θ E[log p(x,z|θ)]

기하학적으로:
E-step: m-사영 (혼합 사영)
M-step: e-사영 (지수적 사영)
```

#### 6.2.2 일반화된 EM
```
α-EM 알고리즘:
- α-사영과 (-α)-사영의 교대
- α = 1: 표준 EM
- α = 0: 동시 업데이트
- α = -1: 역 EM

수렴성: 적절한 조건 하에서 보장
```

### 6.3 정보 기하학적 MCMC

#### 6.3.1 Riemannian MCMC
```
Fisher 계량을 이용한 해밀토니안 몬테카를로:

운동량 분포: p(p) ∝ exp(-½pᵀG⁻¹p)
여기서 G = Fisher 정보 행렬

해밀토니안: H(θ,p) = U(θ) + ½pᵀG(θ)⁻¹p

장점: 매개변수화에 불변한 샘플링
```

#### 6.2.2 랑주벵 동역학
```
정보 기하학적 랑주벵 방정식:
dθ = -I(θ)⁻¹∇U(θ)dt + √(2T)I(θ)⁻½dW

여기서:
- U(θ): 퍼텐셜 (음의 로그 확률)
- T: 온도
- dW: 브라운 운동

정상 분포: ∝ exp(-U(θ)/T)
```

---

## 7. 변분 추론에서의 정보 기하학

### 7.1 변분 베이즈의 기하학

#### 7.1.1 변분 family
```
변분 분포군: Q = {q(z|λ) : λ ∈ Λ}

목표: q* = argmin_{q∈Q} D_KL(q||p)

기하학적으로: Q에서 p로의 정보 기하학적 사영
```

#### 7.1.2 자연 그래디언트 변분 베이즈
```
ELBO: L(λ) = E_q[log p(x,z)] - E_q[log q(z)]

일반 그래디언트: ∇_λ L
자연 그래디언트: ∇̃_λ L = I(λ)⁻¹∇_λ L

업데이트: λ_{t+1} = λ_t + η∇̃_λ L

수렴률: 지수족에서 Fisher 정보 조건수에 의존
```

### 7.2 평균장 변분 베이즈

#### 7.2.1 인수분해 가정
```
평균장 가정: q(z) = ∏ᵢ qᵢ(zᵢ)

제약 다양체: M = {q : q는 인수분해}

좌표별 최적화:
qⱼ* ∝ exp(E_{q_{-j}}[log p(x,z)])

기하학적으로: 좌표축에 따른 번갈아 사영
```

#### 7.2.2 수렴성 분석
```
정보 기하학적 관점에서 수렴성:

조건: Fisher 정보의 고유값 조건
- 모든 고유값 > 0: 수렴
- 일부 고유값 = 0: 경계에서 수렴
- 음의 고유값: 발산 가능

실제로는 대부분 수렴하지만 이론적 보장은 제한적
```

### 7.3 정규화 플로우

#### 7.3.1 정보 기하학적 플로우
```
목표: 복잡한 분포를 변환으로 근사

플로우: z₀ → z₁ → ... → zₖ
각 단계: 가역 변환 fᵢ

로그 우도 변화:
log q_k(z_k) = log q₀(z₀) - Σᵢ log|det ∂fᵢ/∂z_{i-1}|

정보 기하학적으로: 다양체에서의 연속 변형
```

#### 7.3.2 연속 정규화 플로우
```
ODE 관점: dz/dt = f(z,t)

Neural ODE: f는 신경망으로 매개화

정보 기하학적 해석:
- 플로우 = 다양체에서의 측지선
- 최적 플로우 = 최단 경로
- Fisher 계량에서의 최소 작용 원리
```

---

## 8. 신경망에서의 응용

### 8.1 자연 그래디언트 방법들

#### 8.1.1 K-FAC (Kronecker-Factored Approximation)
```
신경망 레이어 l의 가중치 W_l에 대해:

Fisher 정보 근사:
F_l ≈ A_l ⊗ S_l

여기서:
- A_l = E[a_{l-1} a_{l-1}ᵀ]: 입력 활성화의 공분산
- S_l = E[s_l s_l^T]: 역전파 신호의 공분산

자연 그래디언트:
∇̃W_l = A_l⁻¹ ∇W_l S_l⁻¹
```

#### 8.1.2 Shampoo
```
각 매개변수에 대한 적응적 학습률:

G_t^{1/4} = (∑_{τ=1}^t g_τ g_τ^T)^{1/4}
H_t^{1/4} = (∑_{τ=1}^t g_τ^T g_τ)^{1/4}

업데이트:
θ_{t+1} = θ_t - ε_t (G_t^{1/4})⁻¹ g_t (H_t^{1/4})⁻¹

정보 기하학적 해석: 전조건화된 그래디언트
```

### 8.2 Batch Normalization의 정보 기하학

#### 8.2.1 BN의 기하학적 효과
```
배치 정규화: 각 레이어에서 활성화 정규화

효과:
1. Fisher 정보 행렬의 조건수 개선
2. 자연 그래디언트에 가까운 효과
3. 학습률에 대한 강건성

수학적으로: 암묵적 정보 기하학적 전조건화
```

#### 8.2.2 LayerNorm vs BatchNorm
```
LayerNorm: 샘플별 정규화
BatchNorm: 배치별 정규화

정보 기하학적 관점:
- LayerNorm: 각 샘플의 정보 기하학적 구조 보존
- BatchNorm: 배치 통계량을 통한 전역 조건화

트레이드오프: 개별 vs 집단 정보 활용
```

### 8.3 Attention의 정보 기하학

#### 8.3.1 Self-Attention 메커니즘
```
Attention 가중치: a_ij = softmax(q_i^T k_j / √d)

정보 기하학적 해석:
- Query-Key 유사도 = 정보 기하학적 거리
- Attention 분포 = 확률 심플렉스 위의 점
- Value 집합 = 정보의 선형 결합

각 헤드: 다른 정보 기하학적 부공간
```

#### 8.3.2 Multi-Head Attention
```
여러 attention head: 서로 다른 정보 부공간

기하학적으로:
- 각 헤드 = 다른 Fisher 계량
- 결합 = 직교 분해
- 최종 출력 = 정보의 융합

이론적 근거: 다양한 통계적 구조 포착
```

---

## 9. 고급 주제들

### 9.1 무한차원 정보 기하학

#### 9.1.1 함수 공간에서의 Fisher 계량
```
함수 공간 F에서 확률 측도 P:

Fisher 계량: 
⟨δP₁, δP₂⟩_F = ∫ (δP₁/P)(δP₂/P) dP

여기서 δP는 P의 변분

응용: 확률 과정, 무한차원 통계
```

#### 9.1.2 Wasserstein 기하학과의 연결
```
Wasserstein 공간 P₂(X):
- Wasserstein-2 거리가 Riemannian 계량
- 측지선 = 최적 수송 경로

Fisher-Rao 계량과의 관계:
- 둘 다 확률 측도 공간의 Riemannian 구조
- 다른 물리적/기하학적 해석
- 특정 조건에서 관련성 존재
```

### 9.2 양자 정보 기하학

#### 9.2.1 양자 Fisher 정보
```
양자 상태 ρ(θ)에 대한 양자 Fisher 정보:

I_Q(θ) = Tr(ρ L²) (L: 대칭 로그 미분)

여기서 ∂ρ/∂θ = (Lρ + ρL)/2

고전적 Fisher 정보의 양자 일반화
```

#### 9.2.2 양자 Cramér-Rao 부등식
```
양자 매개변수 추정에서:

Var(M) ≥ (∂g(θ)/∂θ)² / I_Q(θ)

여기서 M은 측정 연산자

양자 한계: 고전적 한계보다 엄격할 수 있음
```

### 9.3 정보 기하학과 기계학습 이론

#### 9.3.1 PAC-Bayes 이론
```
PAC-Bayes 경계에서 정보 기하학:

P(R(ρ) ≥ R̂_S(ρ) + √(KL(ρ||π) + log(2√m/δ))/2m) ≤ δ

여기서:
- ρ: 사후 분포
- π: 사전 분포  
- KL(ρ||π): 정보 기하학적 복잡도

복잡도 측정에서 Fisher 정보의 역할
```

#### 9.3.2 일반화 경계
```
Rademacher 복잡도와 Fisher 정보:

R_n(F) ≤ √(2 log N(ε,F,||·||_n)/n)

여기서 N(ε,F,||·||_n)은 covering number

Fisher 정보가 작을수록 더 나은 일반화 경계
```

---

## 10. 실습 연결 포인트

### 10.1 Python 구현 예시

#### 10.1.1 Fisher 정보 행렬 계산
```python
import numpy as np
from scipy.optimize import minimize
from autograd import grad, hessian

def fisher_information_matrix(log_likelihood, theta, data):
    """Fisher 정보 행렬 계산"""
    def log_lik(params):
        return log_likelihood(params, data)
    
    # Score function (1차 미분)
    score = grad(log_lik)
    
    # 각 데이터 포인트에서 score 계산
    scores = []
    for x in data:
        s = score(theta, x)
        scores.append(s)
    
    scores = np.array(scores)
    
    # Fisher 정보 = E[score score^T]
    fisher_info = np.cov(scores.T)
    
    return fisher_info
```

#### 10.1.2 자연 그래디언트 구현
```python
def natural_gradient_update(theta, gradient, fisher_info, learning_rate):
    """자연 그래디언트 업데이트"""
    # Fisher 정보 행렬의 역행렬
    try:
        fisher_inv = np.linalg.inv(fisher_info + 1e-6 * np.eye(len(fisher_info)))
    except np.linalg.LinAlgError:
        # 특이행렬인 경우 의사역행렬 사용
        fisher_inv = np.linalg.pinv(fisher_info)
    
    # 자연 그래디언트
    natural_grad = fisher_inv @ gradient
    
    # 매개변수 업데이트
    theta_new = theta - learning_rate * natural_grad
    
    return theta_new, natural_grad
```

### 10.2 응용 예제

#### 10.2.1 가우시안 혼합 모델에서의 자연 그래디언트
```python
class GMMNaturalGradient:
    def __init__(self, n_components):
        self.n_components = n_components
        
    def em_step(self, X, weights, means, covariances):
        """EM 스텝을 자연 그래디언트로 구현"""
        # E-step: m-projection
        responsibilities = self.e_step(X, weights, means, covariances)
        
        # M-step: e-projection  
        new_params = self.m_step(X, responsibilities)
        
        return new_params
    
    def natural_gradient_em(self, X, max_iter=100):
        """자연 그래디언트를 이용한 EM 알고리즘"""
        # 초기화
        params = self.initialize_parameters(X)
        
        for i in range(max_iter):
            # EM 스텝 (정보 기하학적 사영)
            new_params = self.em_step(X, **params)
            
            # 수렴 체크
            if self.check_convergence(params, new_params):
                break
                
            params = new_params
        
        return params
```

### 10.3 시각화 도구

#### 10.3.1 Fisher 계량 시각화
```python
def visualize_fisher_metric(distribution_family, param_range):
    """Fisher 계량의 시각화"""
    import matplotlib.pyplot as plt
    
    # 매개변수 그리드
    theta1, theta2 = np.meshgrid(param_range, param_range)
    
    # 각 점에서 Fisher 정보 계산
    fisher_determinants = []
    for i in range(len(param_range)):
        for j in range(len(param_range)):
            theta = [theta1[i,j], theta2[i,j]]
            fisher = compute_fisher_info(distribution_family, theta)
            fisher_determinants.append(np.linalg.det(fisher))
    
    # 열지도로 시각화
    plt.figure(figsize=(10, 8))
    plt.contourf(theta1, theta2, np.array(fisher_determinants).reshape(theta1.shape))
    plt.colorbar(label='Fisher Information Determinant')
    plt.xlabel('θ₁')
    plt.ylabel('θ₂')
    plt.title('Fisher Metric Visualization')
    plt.show()
```

#### 10.3.2 측지선 시각화
```python
def plot_geodesics(start_point, end_point, metric_function):
    """Fisher 계량에서의 측지선 시각화"""
    
    def geodesic_ode(t, y):
        """측지선 미분방정식"""
        pos = y[:2]
        vel = y[2:]
        
        # Christoffel 기호 계산
        christoffel = compute_christoffel_symbols(pos, metric_function)
        
        # 가속도 = -Γ(v,v)
        accel = -np.einsum('ijk,j,k->i', christoffel, vel, vel)
        
        return np.concatenate([vel, accel])
    
    # 초기 조건
    initial_velocity = (end_point - start_point) / 10  # 적당한 크기로 조정
    y0 = np.concatenate([start_point, initial_velocity])
    
    # ODE 해결
    from scipy.integrate import solve_ivp
    sol = solve_ivp(geodesic_ode, [0, 1], y0, dense_output=True)
    
    # 측지선 그리기
    t_eval = np.linspace(0, 1, 100)
    geodesic_points = sol.sol(t_eval)[:2].T
    
    plt.plot(geodesic_points[:, 0], geodesic_points[:, 1], 'r-', linewidth=2, label='Geodesic')
    plt.plot(*start_point, 'go', markersize=8, label='Start')
    plt.plot(*end_point, 'ro', markersize=8, label='End')
    plt.legend()
    plt.grid(True)
    plt.show()
```

---

## 11. 다음 단계 미리보기

**Day 33**: 최대 엔트로피 원리
- 최대 엔트로피 원리의 수학적 기초
- 제약 조건 하에서의 분포 추정
- 최대 엔트로피 모델과 지수족의 관계
- 물리학에서 통계학습까지의 응용

**Day 34**: 정보 이론과 머신러닝
- 정보 이론의 머신러닝 응용 통합
- 표현 학습에서의 정보 이론
- 인과 추론과 정보 이론
- 설명 가능한 AI와 정보 측도

---

## 📚 참고 자료

1. **Amari**: "Information Geometry and Its Applications" - 정보 기하학의 창시자
2. **Nielsen**: "An Elementary Introduction to Information Geometry" - 입문서
3. **Amari & Nagaoka**: "Methods of Information Geometry" - 고급 이론
4. **Ay et al.**: "Information Geometry and Population Genetics" - 생물학 응용

---

*Fisher 정보 행렬과 자연 그래디언트의 아름다운 기하학을 완전히 이해했다면 `day32_information_geometry.py`로 실습해보세요!*