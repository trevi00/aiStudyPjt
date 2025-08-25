# Day 11 이론: 연쇄법칙과 역전파 완전 가이드

## 📚 목차
1. [고급 연쇄법칙](#1-고급-연쇄법칙)
2. [계산 그래프](#2-계산-그래프)
3. [자동 미분의 원리](#3-자동-미분의-원리)
4. [신경망과 역전파](#4-신경망과-역전파)
5. [딥러닝에서의 역전파](#5-딥러닝에서의-역전파)
6. [고급 역전파 기법](#6-고급-역전파-기법)
7. [최적화와 그래디언트](#7-최적화와-그래디언트)
8. [실무 구현](#8-실무-구현)

---

## 1. 고급 연쇄법칙

### 1.1 다변수 함수의 연쇄법칙

#### 1.1.1 기본 형태
z = f(u, v), u = g(x, y), v = h(x, y)일 때:

```
∂z/∂x = ∂z/∂u · ∂u/∂x + ∂z/∂v · ∂v/∂x
∂z/∂y = ∂z/∂u · ∂u/∂y + ∂z/∂v · ∂v/∂y
```

#### 1.1.2 벡터 형태
```
∂z/∂x = ∇_u z · ∂u/∂x + ∇_v z · ∂v/∂x
```

#### 1.1.3 야코비안 행렬
```
J = [∂z/∂x  ∂z/∂y] = [∂z/∂u  ∂z/∂v] [∂u/∂x  ∂u/∂y]
                                        [∂v/∂x  ∂v/∂y]
```

**행렬 형태**: J_z = J_z^(u,v) · J_{(u,v)}^(x,y)

### 1.2 다층 합성함수

#### 1.2.1 3층 구조
z = f(u), u = g(v), v = h(x)

```
dz/dx = dz/du · du/dv · dv/dx
```

#### 1.2.2 일반적인 n층 구조
z = f_n(f_{n-1}(...f_1(x)...))

```
dz/dx = ∏_{i=1}^n f_i'(f_{i-1}(...f_1(x)...))
```

### 1.3 분기가 있는 연쇄법칙

#### 1.3.1 분기 구조
```
x → u → z
  ↘ v ↗
```

u = g(x), v = h(x), z = f(u, v)

```
dz/dx = ∂f/∂u · dg/dx + ∂f/∂v · dh/dx
```

#### 1.3.2 다중 경로
같은 변수가 여러 경로로 영향을 미치는 경우, 모든 경로의 기여도를 합해야 함.

---

## 2. 계산 그래프

### 2.1 계산 그래프의 개념

#### 2.1.1 정의
- **노드(Node)**: 변수나 연산
- **엣지(Edge)**: 데이터 흐름
- **방향성**: 입력에서 출력으로

#### 2.1.2 예시
f(x, y) = (x + y) × (x - y)

```
x ──┬──→ + ──→ u ──┐
    │              │
    └──→ - ──→ v ──┴──→ × ──→ f
    │              │
y ──┴──────────────┘
```

### 2.2 전진 전파 (Forward Propagation)

#### 2.2.1 계산 과정
1. 입력값 설정
2. 각 노드에서 순차적 계산
3. 최종 출력 생성

#### 2.2.2 중간값 저장
역전파를 위해 중간 계산 결과를 저장해야 함.

### 2.3 역전파 (Backward Propagation)

#### 2.3.1 기본 원리
출력에서 입력으로 그래디언트를 전파:

```
∂L/∂x = ∂L/∂f · ∂f/∂x
```

#### 2.3.2 합 노드 (Addition Node)
```
z = x + y
∂z/∂x = 1, ∂z/∂y = 1
```

역전파: 그래디언트를 그대로 전달

#### 2.3.3 곱 노드 (Multiplication Node)  
```
z = x × y
∂z/∂x = y, ∂z/∂y = x
```

역전파: 상대방 값과 곱해서 전달

#### 2.3.4 분기 노드 (Branch Node)
하나의 변수가 여러 곳에 사용되는 경우:
- 모든 경로의 그래디언트를 합산

### 2.4 복잡한 함수들의 연산

#### 2.4.1 지수 함수
```
y = e^x
dy/dx = e^x = y
```

#### 2.4.2 로그 함수
```
y = ln(x)
dy/dx = 1/x
```

#### 2.4.3 거듭제곱 함수
```
y = x^n
dy/dx = nx^{n-1}
```

#### 2.4.4 삼각함수
```
y = sin(x) → dy/dx = cos(x)
y = cos(x) → dy/dx = -sin(x)
```

---

## 3. 자동 미분의 원리

### 3.1 자동 미분의 종류

#### 3.1.1 수치 미분 (Numerical Differentiation)
```
f'(x) ≈ (f(x + h) - f(x - h)) / (2h)
```

**단점**: 
- 반올림 오차
- 계산 비용 높음
- h 선택의 어려움

#### 3.1.2 심볼릭 미분 (Symbolic Differentiation)
```
d/dx[x²] = 2x
```

**단점**:
- 표현식 폭발 (expression swell)
- 복잡한 함수에서 비효율

#### 3.1.3 자동 미분 (Automatic Differentiation)
연쇄법칙을 체계적으로 적용하여 정확한 미분값 계산

### 3.2 전진 모드 자동 미분

#### 3.2.1 듀얼 넘버 (Dual Numbers)
```
a = x + εx'
```

여기서 ε² = 0

#### 3.2.2 연산 규칙
```
(a + εa') + (b + εb') = (a + b) + ε(a' + b')
(a + εa') × (b + εb') = ab + ε(a'b + ab')
```

#### 3.2.3 예시
f(x) = x² + 2x + 1, x = 3에서 f'(3) 계산

```
x = 3 + ε·1
x² = 9 + ε·6
2x = 6 + ε·2
f(x) = 16 + ε·8
```

따라서 f'(3) = 8

### 3.3 후진 모드 자동 미분

#### 3.3.1 어드조인트 변수 (Adjoint Variables)
각 중간 변수에 대한 그래디언트를 저장

#### 3.3.2 계산 과정
1. 전진 전파로 모든 중간값 계산
2. 역방향으로 그래디언트 전파

#### 3.3.3 장점
- 입력이 많고 출력이 적을 때 효율적
- 머신러닝에 적합

---

## 4. 신경망과 역전파

### 4.1 퍼셉트론의 수학

#### 4.1.1 단일 뉴런
```
z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b = wᵀx + b
a = σ(z)
```

여기서 σ는 활성화 함수

#### 4.1.2 활성화 함수들

**시그모이드 함수**:
```
σ(z) = 1/(1 + e^(-z))
σ'(z) = σ(z)(1 - σ(z))
```

**ReLU 함수**:
```
ReLU(z) = max(0, z)
ReLU'(z) = {1 if z > 0, 0 if z ≤ 0}
```

**Tanh 함수**:
```
tanh(z) = (e^z - e^(-z))/(e^z + e^(-z))
tanh'(z) = 1 - tanh²(z)
```

### 4.2 다층 신경망

#### 4.2.1 3층 신경망 구조
```
입력층: x → 은닉층: a⁽¹⁾ → 출력층: a⁽²⁾ → 손실: L
```

#### 4.2.2 전진 전파
```
z⁽¹⁾ = W⁽¹⁾x + b⁽¹⁾
a⁽¹⁾ = σ(z⁽¹⁾)
z⁽²⁾ = W⁽²⁾a⁽¹⁾ + b⁽²⁾
a⁽²⁾ = σ(z⁽²⁾)
L = Loss(a⁽²⁾, y)
```

### 4.3 역전파 알고리즘

#### 4.3.1 출력층 그래디언트
```
δ⁽²⁾ = ∂L/∂z⁽²⁾ = ∂L/∂a⁽²⁾ · σ'(z⁽²⁾)
```

#### 4.3.2 은닉층 그래디언트
```
δ⁽¹⁾ = ∂L/∂z⁽¹⁾ = (W⁽²⁾)ᵀδ⁽²⁾ · σ'(z⁽¹⁾)
```

#### 4.3.3 가중치 그래디언트
```
∂L/∂W⁽²⁾ = δ⁽²⁾(a⁽¹⁾)ᵀ
∂L/∂W⁽¹⁾ = δ⁽¹⁾xᵀ
```

#### 4.3.4 편향 그래디언트
```
∂L/∂b⁽²⁾ = δ⁽²⁾
∂L/∂b⁽¹⁾ = δ⁽¹⁾
```

### 4.4 배치 처리

#### 4.4.1 미니배치 그래디언트
```
∇W = (1/m) Σᵢ₌₁ᵐ ∇Wᵢ
```

여기서 m은 배치 크기

#### 4.4.2 배치 정규화
평균과 분산을 배치별로 정규화

---

## 5. 딥러닝에서의 역전파

### 5.1 깊은 신경망의 문제점

#### 5.1.1 기울기 소실 (Gradient Vanishing)
```
∂L/∂W⁽¹⁾ = ∂L/∂z⁽ⁿ⁾ · ∏ᵢ₌₂ⁿ (W⁽ⁱ⁾σ'(z⁽ⁱ⁻¹⁾))
```

깊은 네트워크에서 그래디언트가 매우 작아짐

#### 5.1.2 기울기 폭발 (Gradient Exploding)
반대로 그래디언트가 매우 커지는 경우

### 5.2 해결 방법들

#### 5.2.1 적절한 초기화
**Xavier 초기화**:
```
W ~ N(0, 1/n_in)
```

**He 초기화**:
```
W ~ N(0, 2/n_in)
```

#### 5.2.2 배치 정규화
```
BN(x) = γ((x - μ)/σ) + β
```

#### 5.2.3 잔차 연결 (Residual Connections)
```
F(x) = H(x) - x
y = F(x) + x
```

#### 5.2.4 그래디언트 클리핑
```
if ||g|| > threshold:
    g = g · threshold / ||g||
```

### 5.3 고급 아키텍처

#### 5.3.1 LSTM의 역전파
**망각 게이트**:
```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)
```

**입력 게이트**:
```
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)
```

**셀 상태 업데이트**:
```
C_t = f_t * C_{t-1} + i_t * tanh(W_C · [h_{t-1}, x_t] + b_C)
```

#### 5.3.2 어텐션 메커니즘
```
Attention(Q, K, V) = softmax(QK^T/√d_k)V
```

---

## 6. 고급 역전파 기법

### 6.1 동적 계산 그래프

#### 6.1.1 정적 vs 동적 그래프
- **정적**: 그래프 구조가 미리 정의됨 (TensorFlow 1.x)
- **동적**: 실행 시점에 그래프 구성 (PyTorch)

#### 6.1.2 동적 그래프의 장점
- 조건문, 반복문 쉽게 처리
- 디버깅 용이
- 유연한 모델 구조

### 6.2 고차 미분

#### 6.2.2 2차 미분 (Hessian)
```
H = ∇²L = [∂²L/∂θᵢ∂θⱼ]
```

#### 6.2.3 Hessian-Vector Product
```
Hv = ∇(∇L · v)
```

메모리 효율적인 2차 정보 활용

### 6.3 메모리 최적화

#### 6.3.1 체크포인팅 (Checkpointing)
일부 중간값만 저장하고 필요시 재계산

#### 6.3.2 그래디언트 어큐뮬레이션
```
for micro_batch in batch:
    loss = model(micro_batch)
    loss.backward()
optimizer.step()
```

---

## 7. 최적화와 그래디언트

### 7.1 1차 최적화 방법

#### 7.1.1 SGD (Stochastic Gradient Descent)
```
θ_{t+1} = θ_t - η∇L(θ_t)
```

#### 7.1.2 Momentum
```
v_t = βv_{t-1} + ∇L(θ_t)
θ_{t+1} = θ_t - ηv_t
```

#### 7.1.3 Adam
```
m_t = β₁m_{t-1} + (1-β₁)∇L(θ_t)
v_t = β₂v_{t-1} + (1-β₂)(∇L(θ_t))²
θ_{t+1} = θ_t - η(m̂_t/(√v̂_t + ε))
```

### 7.2 2차 최적화 방법

#### 7.2.1 뉴턴 방법
```
θ_{t+1} = θ_t - H⁻¹∇L(θ_t)
```

#### 7.2.2 준뉴턴 방법 (BFGS)
Hessian의 근사를 점진적으로 업데이트

#### 7.2.3 자연 그래디언트
```
θ_{t+1} = θ_t - ηF⁻¹∇L(θ_t)
```

여기서 F는 Fisher 정보 행렬

### 7.3 그래디언트의 분산과 편향

#### 7.3.1 분산 감소 기법
- 제어 변수 (Control Variates)
- 중요도 샘플링 (Importance Sampling)

#### 7.3.2 편향-분산 트레이드오프
정확한 그래디언트 vs 계산 효율성

---

## 8. 실무 구현

### 8.1 프레임워크별 구현

#### 8.1.1 PyTorch 스타일
```python
class AutogradFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        # 전진 전파
        ctx.save_for_backward(input)
        return output
    
    @staticmethod 
    def backward(ctx, grad_output):
        # 역전파
        input, = ctx.saved_tensors
        grad_input = grad_output * grad_function(input)
        return grad_input
```

#### 8.1.2 TensorFlow 스타일
```python
with tf.GradientTape() as tape:
    predictions = model(x)
    loss = loss_function(y, predictions)

gradients = tape.gradient(loss, model.trainable_variables)
optimizer.apply_gradients(zip(gradients, model.trainable_variables))
```

### 8.2 사용자 정의 연산

#### 8.2.1 새로운 활성화 함수
```python
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)
    
    def backward(self, x):
        sigmoid_x = torch.sigmoid(x)
        return sigmoid_x + x * sigmoid_x * (1 - sigmoid_x)
```

#### 8.2.2 사용자 정의 손실함수
```python
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        return focal_loss
```

### 8.3 그래디언트 체킹

#### 8.3.1 수치적 그래디언트 비교
```python
def gradient_check(f, x, epsilon=1e-7):
    grad_numerical = []
    for i in range(len(x)):
        x_plus = x.copy()
        x_plus[i] += epsilon
        x_minus = x.copy()
        x_minus[i] -= epsilon
        
        grad_numerical.append((f(x_plus) - f(x_minus)) / (2 * epsilon))
    
    return np.array(grad_numerical)
```

#### 8.3.2 상대 오차 계산
```python
def relative_error(grad_analytical, grad_numerical):
    numerator = np.linalg.norm(grad_analytical - grad_numerical)
    denominator = np.linalg.norm(grad_analytical) + np.linalg.norm(grad_numerical)
    return numerator / denominator
```

---

## 9. 고급 주제

### 9.1 확률적 계산 그래프

#### 9.1.1 변분 추론
```
L = E_q[log p(x|z)] - KL(q(z|x)||p(z))
```

#### 9.1.2 Reparameterization Trick
```
z = μ + σ ⊙ ε, where ε ~ N(0, I)
```

### 9.2 강화학습에서의 정책 그래디언트

#### 9.2.1 REINFORCE
```
∇J(θ) = E[∇log π(a|s) · R]
```

#### 9.2.2 Actor-Critic
```
∇J(θ) = E[∇log π(a|s) · A(s,a)]
```

### 9.3 메타 러닝과 그래디언트

#### 9.3.1 MAML (Model-Agnostic Meta-Learning)
```
θ' = θ - α∇L_task(θ)
θ_{new} = θ - β∇Σ_tasks L_task(θ')
```

---

## 10. 실습 연결 포인트

### 10.1 Python 구현 핵심

```python
import numpy as np

class ComputationGraph:
    def __init__(self):
        self.nodes = []
        self.gradients = {}
    
    def forward(self, inputs):
        # 전진 전파 구현
        pass
    
    def backward(self, grad_output):
        # 역전파 구현
        pass

class Variable:
    def __init__(self, value, requires_grad=True):
        self.value = value
        self.grad = None
        self.requires_grad = requires_grad
        self.grad_fn = None
    
    def backward(self, gradient=None):
        if gradient is None:
            gradient = np.ones_like(self.value)
        
        if self.grad_fn:
            self.grad_fn.backward(gradient)
```

### 10.2 시각화 포인트

1. **계산 그래프**: 노드와 엣지로 연산 흐름 표시
2. **그래디언트 흐름**: 역전파 과정 애니메이션
3. **손실 함수 변화**: 학습 과정에서의 손실 감소
4. **그래디언트 크기**: 층별 그래디언트 크기 변화

### 10.3 주의사항

1. **수치적 안정성**: 그래디언트 클리핑, 정규화
2. **메모리 관리**: 불필요한 그래프 해제
3. **계산 효율성**: 중복 계산 방지

---

## 11. 다음 단계 미리보기

**Day 12**: 최적화 기법
- 고급 최적화 알고리즘들
- 학습률 스케줄링
- 정규화 기법들
- 실제 딥러닝 모델 최적화

**Day 13-14**: 종합 프로젝트
- 실제 데이터셋으로 완전한 딥러닝 모델 구현
- 수학적 원리와 실제 구현의 연결
- 성능 최적화와 분석

---

## 📚 참고 자료

1. **Goodfellow et al.**: "Deep Learning" - 이론적 기초
2. **Nielsen**: "Neural Networks and Deep Learning" - 직관적 설명
3. **Griewank & Walther**: "Evaluating Derivatives" - 자동 미분 이론
4. **Rumelhart et al.**: "Learning representations by back-propagating errors" - 원조 논문

---

*이론을 이해했다면 `day11_chain_rule_backprop.py`를 실행해서 실습해보세요!*