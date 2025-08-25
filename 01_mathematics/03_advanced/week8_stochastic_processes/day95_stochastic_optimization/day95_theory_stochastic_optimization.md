# Day 95: 확률적 최적화 (Stochastic Optimization)

## 학습 목표
- 확률적 최적화의 기본 개념과 동기
- 확률적 경사하강법과 변형들
- 확률적 근사 이론
- Robbins-Monro 알고리즘
- 확률적 제어 이론 기초
- 마르코프 결정 과정
- 포트폴리오 최적화
- 기계학습에서의 확률적 최적화

## 1. 확률적 최적화의 기본 개념

### 1.1 동기와 정의

**결정론적 최적화 vs 확률적 최적화:**

**결정론적 최적화:**
```
minimize f(x)
subject to g(x) ≤ 0, h(x) = 0
```

**확률적 최적화:**
```
minimize E[F(x, ξ)]
subject to P(G(x, ξ) ≤ 0) ≥ α
```
여기서 ξ는 확률변수

**확률적 최적화가 필요한 이유:**
1. **불확실성:** 매개변수나 제약이 확률적
2. **큰 데이터:** 전체 데이터셋 처리 불가능
3. **온라인 학습:** 실시간으로 데이터 도착
4. **계산 효율성:** 근사해로도 충분

### 1.2 문제 유형들

**1. 확률적 계획법 (Stochastic Programming)**
- 2단계 확률적 계획
- 다단계 확률적 계획
- 기댓값 문제와 위험 측도

**2. 온라인 최적화**
- 확률적 경사하강법
- 온라인 볼록 최적화
- 후회 최소화 (Regret Minimization)

**3. 확률적 제어**
- 동적 계획법
- 마르코프 결정 과정
- 최적 정지 문제

**4. 강건 최적화 (Robust Optimization)**
- 최악의 경우 시나리오
- 분포적으로 강건한 최적화

## 2. 확률적 경사하강법 (SGD)

### 2.1 기본 알고리즘

**문제 설정:**
```
minimize f(x) = E[F(x, ξ)]
```

**SGD 알고리즘:**
```
x_{k+1} = x_k - α_k ∇F(x_k, ξ_k)
```

**핵심 아이디어:**
- 전체 기댓값 대신 단일 표본 사용
- 확률적 기울기: g_k = ∇F(x_k, ξ_k)
- E[g_k | x_k] = ∇f(x_k) (불편 추정량)

### 2.2 수렴성 조건

**학습률 조건 (Robbins-Siegmund):**
```
∑_{k=0}^∞ α_k = ∞
∑_{k=0}^∞ α_k² < ∞
```

**예제:** α_k = c/k, α_k = c/(k+1)

**볼록함수에 대한 수렴률:**
- **강볼록:** O(1/k)
- **볼록:** O(1/√k)
- **비볼록:** 정지점으로의 수렴

### 2.3 분산과 편향 트레이드오프

**SGD의 분산:**
```
Var[g_k] = E[||∇F(x_k, ξ_k) - ∇f(x_k)||²]
```

**분산 감소 기법:**
1. **배치 SGD:** 여러 표본 평균
2. **모멘텀:** 과거 기울기 정보 활용
3. **분산 감소:** SVRG, SAG, SAGA

### 2.4 적응적 학습률

**AdaGrad:**
```
x_{k+1} = x_k - α_k / √(G_k + ε) ⊙ g_k
```
여기서 G_k = ∑_{i=0}^k g_i ⊙ g_i

**RMSprop:**
```
v_k = β v_{k-1} + (1-β) g_k²
x_{k+1} = x_k - α_k / √(v_k + ε) g_k
```

**Adam:**
```
m_k = β₁ m_{k-1} + (1-β₁) g_k
v_k = β₂ v_{k-1} + (1-β₂) g_k²
x_{k+1} = x_k - α_k m̂_k / (√v̂_k + ε)
```

## 3. 확률적 근사 이론

### 3.1 Robbins-Monro 알고리즘

**문제:** 방정식 h(x) = α 해결
여기서 h(x) = E[H(x, ξ)]이지만 직접 계산 불가

**알고리즘:**
```
x_{n+1} = x_n - a_n (H(x_n, ξ_n) - α)
```

**조건:**
1. {a_n}: 감소하는 양수 수열, ∑a_n = ∞, ∑a_n² < ∞
2. h'(x*) < 0 (안정성 조건)

**수렴성:**
x_n → x* (거의 확실히), 여기서 h(x*) = α

### 3.2 Kiefer-Wolfowitz 알고리즘

**문제:** f(x) = E[F(x, ξ)] 최소화
기울기를 직접 계산할 수 없는 경우

**유한차분 근사:**
```
∇̂f(x_n) = [F(x_n + c_n e_i, ξ_n^+) - F(x_n - c_n e_i, ξ_n^-)] / (2c_n)
```

**알고리즘:**
```
x_{n+1} = x_n - a_n ∇̂f(x_n)
```

**조건:**
- a_n ↓ 0, c_n ↓ 0
- ∑a_n = ∞, ∑a_n²/c_n² < ∞

### 3.3 일반적 확률적 근사

**ODE 방법 (Ordinary Differential Equation Method):**

확률적 근사 알고리즘:
```
x_{n+1} = x_n + a_n h(x_n, ξ_n)
```

**연관 ODE:**
```
dx/dt = h(x) = E[h(x, ξ)]
```

**수렴성 정리:**
적절한 조건 하에서 x_n은 ODE의 안정한 고정점으로 수렴

## 4. 확률적 제어 이론

### 4.1 동적 계획법

**이산시간 시스템:**
```
x_{k+1} = f(x_k, u_k, w_k)
```

**비용함수:**
```
J = E[∑_{k=0}^{N-1} c(x_k, u_k, w_k) + c_N(x_N)]
```

**Bellman 방정식:**
```
V_k(x) = min_u E[c(x, u, w_k) + V_{k+1}(f(x, u, w_k))]
```

**최적 정책:**
```
u_k*(x) = arg min_u E[c(x, u, w_k) + V_{k+1}(f(x, u, w_k))]
```

### 4.2 연속시간 확률적 제어

**시스템 동역학:**
```
dx_t = μ(x_t, u_t) dt + σ(x_t, u_t) dB_t
```

**비용함수:**
```
J = E[∫_0^T c(x_t, u_t) dt + g(x_T)]
```

**HJB 방정식:**
```
∂V/∂t + min_u [ℒ^u V + c(x,u)] = 0
```
여기서 ℒ^u는 무한소 생성자

### 4.3 선형 이차 가우시안 (LQG) 제어

**선형 시스템:**
```
dx_t = (A x_t + B u_t) dt + C dB_t
```

**이차 비용:**
```
J = E[∫_0^T (x_t^T Q x_t + u_t^T R u_t) dt + x_T^T Q_T x_T]
```

**최적 제어:**
```
u_t* = -K_t x_t
```
여기서 K_t는 Riccati 방정식의 해

## 5. 마르코프 결정 과정 (MDP)

### 5.1 기본 설정

**구성요소:**
- **상태 공간:** S
- **행동 공간:** A
- **전이 확률:** P(s'|s,a)
- **보상 함수:** r(s,a)
- **할인율:** γ ∈ [0,1]

**정책:** π: S → A (결정론적) 또는 π(a|s) (확률적)

**가치함수:**
```
V^π(s) = E^π[∑_{t=0}^∞ γ^t r(s_t, a_t) | s_0 = s]
```

**행동-가치함수:**
```
Q^π(s,a) = E^π[∑_{t=0}^∞ γ^t r(s_t, a_t) | s_0 = s, a_0 = a]
```

### 5.2 Bellman 방정식

**Bellman 기댓값 방정식:**
```
V^π(s) = ∑_a π(a|s) ∑_{s'} P(s'|s,a)[r(s,a) + γ V^π(s')]
```

**Bellman 최적성 방정식:**
```
V*(s) = max_a ∑_{s'} P(s'|s,a)[r(s,a) + γ V*(s')]
```

**최적 정책:**
```
π*(s) = arg max_a ∑_{s'} P(s'|s,a)[r(s,a) + γ V*(s')]
```

### 5.3 가치 반복과 정책 반복

**가치 반복:**
```
V_{k+1}(s) = max_a ∑_{s'} P(s'|s,a)[r(s,a) + γ V_k(s')]
```

**정책 반복:**
1. **정책 평가:** V^π 계산
2. **정책 개선:** π' = greedy(V^π)
3. 수렴까지 반복

### 5.4 근사 동적 계획법

**함수 근사:**
```
V(s) ≈ V_θ(s) = θ^T φ(s)
```

**시간차 학습 (TD Learning):**
```
θ_{k+1} = θ_k + α [r + γ V_θ(s') - V_θ(s)] ∇_θ V_θ(s)
```

**Q-Learning:**
```
Q(s,a) ← Q(s,a) + α [r + γ max_{a'} Q(s',a') - Q(s,a)]
```

## 6. 포트폴리오 최적화

### 6.1 평균-분산 최적화

**Markowitz 모델:**
```
minimize (1/2) w^T Σ w
subject to μ^T w = μ_target
         1^T w = 1
```

**해:**
```
w* = (1/λ) Σ^{-1} (μ - 1·c)
```
여기서 λ는 라그랑주 승수

### 6.2 동적 포트폴리오 최적화

**Merton 문제:**
부의 과정:
```
dW_t = W_t [(r + π_t(μ-r)) dt + π_t σ dB_t]
```

**목적함수:**
```
max E[∫_0^T e^{-ρt} U(c_t) dt + e^{-ρT} B(W_T)]
```

**HJB 방정식:**
```
ρV = max_{c,π} [U(c) + ∂V/∂t + ℒ^{c,π} V]
```

**최적 전략 (로그 효용):**
```
π_t* = (μ-r)/(σ²)
c_t* = ρ W_t
```

### 6.3 확률적 포트폴리오 이론

**Kelly 기준:**
```
f* = arg max E[log(1 + f·R)]
```

**성장 최적 포트폴리오:**
```
π* = Σ^{-1} μ
```

**확률적 제어 접근:**
- 상태변수: 부, 시장 상태
- 제어변수: 포트폴리오 비중
- 목적: 기댓값 효용 최대화

## 7. 기계학습에서의 확률적 최적화

### 7.1 경험적 위험 최소화

**일반화 오차:**
```
R(f) = E[(f(X), Y)]
```

**경험적 위험:**
```
R̂_n(f) = (1/n) ∑_{i=1}^n ℓ(f(x_i), y_i)
```

**SGD for ERM:**
```
θ_{k+1} = θ_k - α_k ∇_θ ℓ(f_θ(x_{i_k}), y_{i_k})
```

### 7.2 딥러닝에서의 최적화

**미니배치 SGD:**
```
θ_{k+1} = θ_k - α_k (1/|B_k|) ∑_{i∈B_k} ∇_θ ℓ(f_θ(x_i), y_i)
```

**배치 정규화와 최적화:**
- 내부 공변량 이동 감소
- 더 큰 학습률 허용
- 정규화 효과

**학습률 스케줄링:**
- Step decay
- Exponential decay
- Cosine annealing
- Warm restart

### 7.3 분산 감소 방법들

**SVRG (Stochastic Variance Reduced Gradient):**
```
g_k = ∇f_i(x_k) - ∇f_i(x̃) + ∇f(x̃)
```

**SAG (Stochastic Average Gradient):**
```
g_k = (1/n) [∇f_{i_k}(x_k) + ∑_{j≠i_k} ∇f_j(x^j)]
```

**SAGA:**
SAG의 편향 없는 버전

### 7.4 비볼록 최적화

**SGD의 수렴성:**
- 국소 최소값으로의 수렴
- 안장점 회피
- 경관의 기하학적 성질

**Escape from Saddle Points:**
- 노이즈의 역할
- Perturbation 기법
- 음의 곡률 방향

## 8. 고급 주제들

### 8.1 온라인 볼록 최적화

**후회 (Regret):**
```
R_T = ∑_{t=1}^T f_t(x_t) - min_x ∑_{t=1}^T f_t(x)
```

**온라인 경사하강법:**
```
x_{t+1} = Π_K [x_t - η_t ∇f_t(x_t)]
```

**후회 분석:**
- 강볼록: O(log T)
- 볼록: O(√T)

### 8.2 확률적 최적화의 복잡도

**하한 (Lower Bounds):**
- 정보 이론적 관점
- 오라클 복잡도
- 최적 알고리즘

**상한 (Upper Bounds):**
- 분석 기법
- 수렴률 증명
- 실용적 알고리즘

### 8.3 분산 최적화

**매개변수 서버:**
- 동기식 업데이트
- 비동기식 업데이트
- 통신 복잡도

**연합 학습 (Federated Learning):**
```
FedAvg: 로컬 업데이트 + 전역 평균
```

**합의 최적화:**
- ADMM (Alternating Direction Method of Multipliers)
- 분산 경사하강법

### 8.4 메타러닝과 최적화

**MAML (Model-Agnostic Meta-Learning):**
```
min_θ E_τ [L_τ(θ - α∇_θ L_τ(θ))]
```

**최적화 기반 메타러닝:**
- 빠른 적응
- 몇 번의 그라디언트 스텝
- 일반화 능력

## 9. 실제 응용들

### 9.1 강화학습

**정책 기울기:**
```
∇_θ J(θ) = E[∇_θ log π_θ(a|s) Q^π(s,a)]
```

**Actor-Critic:**
- Actor: 정책 매개변수 업데이트
- Critic: 가치함수 추정

**PPO (Proximal Policy Optimization):**
```
L^{CLIP}(θ) = E[min(r_t(θ)A_t, clip(r_t(θ))A_t)]
```

### 9.2 생성 모델

**GAN 최적화:**
```
min_G max_D E[log D(x)] + E[log(1-D(G(z)))]
```

**VAE 최적화:**
```
L = E[log p(x|z)] - KL(q(z|x)||p(z))
```

**안정적 훈련:**
- Spectral normalization
- Gradient penalty
- Progressive growing

### 9.3 자연어 처리

**Transformer 최적화:**
- Adam + learning rate scheduling
- Gradient clipping
- Mixed precision training

**BERT 사전 훈련:**
- Large batch SGD
- Learning rate warmup
- Weight decay

### 9.4 컴퓨터 비전

**이미지 분류:**
- Data augmentation
- Mixup, CutMix
- Label smoothing

**객체 검출:**
- Multi-scale training
- Hard negative mining
- Focal loss

## 10. 구현과 실용적 고려사항

### 10.1 수치적 안정성

**Gradient explosion/vanishing:**
- Gradient clipping
- Proper initialization
- Batch normalization

**학습률 선택:**
- Learning rate finder
- Grid search
- Bayesian optimization

### 10.2 하이퍼매개변수 최적화

**방법들:**
- Random search
- Bayesian optimization
- Evolutionary algorithms

**자동 머신러닝:**
- AutoML
- Neural architecture search
- Hyperparameter optimization

### 10.3 모니터링과 디버깅

**손실 함수 모니터링:**
- Training/validation loss
- Learning curves
- Overfitting 감지

**기울기 분석:**
- Gradient norms
- Parameter updates
- Activation statistics

## 마무리

확률적 최적화는 현대 기계학습과 AI의 핵심 기술입니다:

**이론적 기여:**
- 수렴성 이론의 발전
- 복잡도 분석
- 새로운 알고리즘 개발

**실용적 중요성:**
- 대규모 데이터 처리
- 실시간 의사결정
- 분산 컴퓨팅

**미래 방향:**
- 양자 최적화
- 자동 알고리즘 설계
- 설명 가능한 최적화

확률적 최적화는 불확실성 하에서의 의사결정과 대규모 시스템의 효율적 최적화를 가능하게 하는 강력한 도구입니다.

다음 학습에서는 랜덤워크와 극한 정리를 통해 확률 과정의 점근적 행동을 더 깊이 탐구하겠습니다.