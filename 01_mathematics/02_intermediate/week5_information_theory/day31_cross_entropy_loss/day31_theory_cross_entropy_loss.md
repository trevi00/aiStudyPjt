# Day 31 이론: 크로스 엔트로피와 손실함수 완전 가이드

## 📚 목차
1. [크로스 엔트로피 개요](#1-크로스-엔트로피-개요)
2. [크로스 엔트로피 손실함수](#2-크로스-엔트로피-손실함수)
3. [정보 이론적 정규화](#3-정보-이론적-정규화)
4. [다양한 손실함수들의 정보 이론적 해석](#4-다양한-손실함수들의-정보-이론적-해석)
5. [최대 우도 추정과 크로스 엔트로피](#5-최대-우도-추정과-크로스-엔트로피)
6. [베이지안 관점에서의 손실함수](#6-베이지안-관점에서의-손실함수)
7. [정보 병목 이론](#7-정보-병목-이론)
8. [실제 응용 사례](#8-실제-응용-사례)
9. [고급 주제들](#9-고급-주제들)
10. [실습 연결 포인트](#10-실습-연결-포인트)

---

## 1. 크로스 엔트로피 개요

### 1.1 크로스 엔트로피의 정의

#### 1.1.1 수학적 정의
```
두 확률분포 P와 Q에 대한 크로스 엔트로피:

H(P,Q) = -E_P[log Q(X)] = -Σₓ P(x) log Q(x)

여기서:
- P: 실제 분포 (true distribution)
- Q: 모델 분포 (model distribution)
- H(P,Q): P에서 Q로의 크로스 엔트로피
```

#### 1.1.2 직관적 해석
```
크로스 엔트로피 = 실제 분포를 모델 분포로 코딩할 때의 평균 비트 수

의미:
- P를 진실로 가정
- Q를 사용해서 P의 사건들을 인코딩
- 얼마나 많은 정보가 필요한가?

H(P,Q) ≥ H(P) (항상)
등호는 P = Q일 때만 성립
```

### 1.2 크로스 엔트로피와 KL 발산의 관계

#### 1.2.1 분해 공식
```
크로스 엔트로피 분해:
H(P,Q) = H(P) + D_KL(P||Q)

여기서:
- H(P): P의 엔트로피 (최소 가능한 코딩 길이)
- D_KL(P||Q): KL 발산 (추가 비용)

따라서:
D_KL(P||Q) = H(P,Q) - H(P)
```

#### 1.2.2 최적화 관점
```
크로스 엔트로피 최소화 ⟺ KL 발산 최소화

min_Q H(P,Q) = min_Q [H(P) + D_KL(P||Q)]
              = H(P) + min_Q D_KL(P||Q)

H(P)는 Q에 무관하므로:
argmin_Q H(P,Q) = argmin_Q D_KL(P||Q)
```

### 1.3 이산 vs 연속 크로스 엔트로피

#### 1.3.1 이산 크로스 엔트로피
```
분류 문제에서:
H(p,q) = -Σᵢ pᵢ log qᵢ

이진 분류:
H(p,q) = -p log q - (1-p) log(1-q)

다중 클래스:
H(p,q) = -Σₖ pₖ log qₖ
```

#### 1.3.2 연속 크로스 엔트로피
```
연속 분포에서:
H(p,q) = -∫ p(x) log q(x) dx

예시 (가우시안):
p(x) ~ N(μ₁, σ₁²), q(x) ~ N(μ₂, σ₂²)
H(p,q) = ½[log(2πσ₂²) + (σ₁² + (μ₁-μ₂)²)/σ₂²]
```

### 1.4 크로스 엔트로피의 성질

#### 1.4.1 기본 성질들
```
1. 비음성: H(P,Q) ≥ 0

2. 비대칭성: H(P,Q) ≠ H(Q,P) (일반적으로)

3. 하한: H(P,Q) ≥ H(P)
   등호는 P = Q일 때

4. 연속성: P, Q의 작은 변화 → H(P,Q)의 작은 변화

5. 볼록성: Q에 대해 볼록함수
```

#### 1.4.2 조건부 크로스 엔트로피
```
Z가 주어졌을 때:
H(P(X|Z), Q(X|Z)) = E_Z[H(P(X|Z=z), Q(X|Z=z))]
                  = -Σz P(z) Σₓ P(x|z) log Q(x|z)

연쇄 법칙:
H(P(X,Y), Q(X,Y)) = H(P(X), Q(X)) + H(P(Y|X), Q(Y|X))
```

---

## 2. 크로스 엔트로피 손실함수

### 2.1 분류 문제에서의 크로스 엔트로피

#### 2.1.1 이진 분류
```
이진 크로스 엔트로피 (Binary Cross-Entropy, BCE):

L_BCE = -[y log(p) + (1-y) log(1-p)]

여기서:
- y ∈ {0, 1}: 실제 레이블
- p ∈ [0, 1]: 모델이 예측한 확률

벡터화된 형태:
L_BCE = -1/N Σᵢ[yᵢ log(pᵢ) + (1-yᵢ) log(1-pᵢ)]
```

#### 2.1.2 다중 클래스 분류
```
범주형 크로스 엔트로피 (Categorical Cross-Entropy, CCE):

L_CCE = -Σₖ yₖ log(pₖ)

여기서:
- yₖ: k번째 클래스의 실제 확률 (원-핫 인코딩)
- pₖ: k번째 클래스의 예측 확률
- Σₖ yₖ = 1, Σₖ pₖ = 1

배치 단위:
L_CCE = -1/N Σᵢ Σₖ yᵢₖ log(pᵢₖ)
```

#### 2.1.3 희소 범주형 크로스 엔트로피
```
Sparse Categorical Cross-Entropy:

L_SCCE = -log(p_true_class)

여기서 true_class는 정수 레이블

장점:
- 원-핫 인코딩 불필요
- 메모리 효율적
- 수치적으로 안정
```

### 2.2 크로스 엔트로피의 그래디언트

#### 2.2.1 이진 분류 그래디언트
```
L = -[y log(p) + (1-y) log(1-p)]

p = σ(z) = 1/(1 + e^(-z)) (시그모이드)

∂L/∂z = ∂L/∂p · ∂p/∂z = (p - y)

아름다운 형태: 예측 오차와 정확히 일치!
```

#### 2.2.2 다중 클래스 그래디언트
```
L = -Σₖ yₖ log(pₖ)

p = softmax(z) → pₖ = e^(zₖ)/Σⱼe^(zⱼ)

∂L/∂zₖ = pₖ - yₖ

이것도 아름다운 형태: 예측 확률 - 실제 확률
```

#### 2.2.3 수치적 안정성
```
로그 안정성 문제:
- log(0) = -∞
- 언더플로우/오버플로우

해결책:
1. 클리핑: p = clip(p, ε, 1-ε)
2. 로그-합-지수 트릭
3. 로그 공간에서 직접 계산

안정한 소프트맥스:
log_softmax(z) = z - log_sum_exp(z)
stable_log_sum_exp(z) = max(z) + log(Σᵢ exp(zᵢ - max(z)))
```

### 2.3 가중 크로스 엔트로피

#### 2.3.1 클래스 불균형 문제
```
불균형 데이터에서:
L_weighted = -Σₖ wₖ yₖ log(pₖ)

가중치 설정 방법:
1. 역빈도: wₖ = 1/frequency(k)
2. 균형: wₖ = n_samples/(n_classes × n_samples_k)
3. 수동 설정: 도메인 지식 기반
```

#### 2.3.2 Focal Loss
```
Focal Loss (Lin et al., RetinaNet):
L_focal = -α(1-pₜ)^γ log(pₜ)

여기서:
- pₜ = p (if y=1), 1-p (if y=0)
- α: 클래스 균형 매개변수
- γ: 포커싱 매개변수

효과:
- 쉬운 예제의 손실 감소
- 어려운 예제에 집중
- 클래스 불균형 완화
```

### 2.4 라벨 스무딩

#### 2.4.1 라벨 스무딩의 동기
```
원-핫 레이블의 문제:
- 과도한 확신 (overconfidence)
- 일반화 성능 저하
- 모델 보정 문제

해결: 라벨 스무딩
y_smooth = (1-ε)y + ε/K

여기서:
- ε: 스무딩 매개변수
- K: 클래스 수
```

#### 2.4.2 정보 이론적 해석
```
라벨 스무딩 = 균등분포와의 혼합

엔트로피 관점:
H(y_smooth) > H(y_hard)

정규화 효과:
- 모델의 과확신 방지
- 일반화 성능 향상
- 보정된 확률 출력
```

---

## 3. 정보 이론적 정규화

### 3.1 엔트로피 정규화

#### 3.1.1 최대 엔트로피 정규화
```
목적함수에 엔트로피 항 추가:
L_total = L_task + λH(p)

여기서:
- L_task: 주 작업 손실
- H(p): 예측 분포의 엔트로피
- λ: 정규화 강도

효과: 균등한 분포 선호 → 과적합 방지
```

#### 3.1.2 조건부 엔트로피 정규화
```
다중 작업 학습에서:
L = L_main + λH(p(y₂|y₁))

목표: y₁이 주어졌을 때 y₂의 불확실성 유지

응용:
- 도메인 적응
- 멀티태스크 학습
- 공정성 제약
```

### 3.2 상호 정보량 정규화

#### 3.2.1 정보 병목 정규화
```
정보 병목 목적함수:
L = -I(T;Y) + βI(T;X)

여기서:
- T: 중간 표현
- X: 입력, Y: 출력
- β: 압축-예측 트레이드오프

목표: 예측에 필요한 최소한의 정보만 유지
```

#### 3.2.2 표현 분리
```
분해된 표현 학습:
L = L_recon + λ₁I(z₁;z₂) + λ₂[I(z₁;c) - I(z₂;c)]

목표:
- z₁: 내용 (content) 정보
- z₂: 스타일 (style) 정보
- c: 클래스 레이블

상호 정보량 제어로 분해 달성
```

### 3.3 KL 발산 정규화

#### 3.3.1 변분 오토인코더 (VAE)
```
VAE 손실함수:
L_VAE = -E_q[log p(x|z)] + D_KL(q(z|x)||p(z))

정보 이론적 해석:
- 첫 번째 항: 재구성 품질
- 두 번째 항: 사전 분포와의 일치성

β-VAE: β D_KL(q(z|x)||p(z))
β > 1: 더 강한 정규화, 분해된 표현
```

#### 3.3.2 지식 증류
```
Teacher-Student 학습:
L_distill = αL_CE(y,p_s) + (1-α)τ²L_CE(σ(z_t/τ),σ(z_s/τ))

정보 이론적 관점:
- Teacher의 출력 분포를 Student가 모방
- 소프트 타겟: 더 많은 정보 제공
- 온도 τ: 분포 스무딩
```

---

## 4. 다양한 손실함수들의 정보 이론적 해석

### 4.1 회귀 손실함수들

#### 4.1.1 평균 제곱 오차 (MSE)
```
MSE = E[(y - ŷ)²]

정보 이론적 해석:
가우시안 분포 가정 하에서 음의 로그 우도:
-log p(y|ŷ) ∝ (y - ŷ)²/2σ²

따라서 MSE 최소화 = 가우시안 최대 우도 추정
```

#### 4.1.2 평균 절대 오차 (MAE)
```
MAE = E[|y - ŷ|]

정보 이론적 해석:
라플라스 분포 가정:
p(y|ŷ) = (1/2b)exp(-|y-ŷ|/b)

MAE 최소화 = 라플라스 최대 우도 추정
```

#### 4.1.3 Huber Loss
```
Huber Loss = { ½(y-ŷ)²       if |y-ŷ| ≤ δ
              { δ|y-ŷ| - ½δ²  otherwise

정보 이론적 해석:
조건부 분포의 혼합:
- 작은 오차: 가우시안 (정상 데이터)
- 큰 오차: 라플라스 (이상치)
```

### 4.2 순위 손실함수들

#### 4.2.1 Hinge Loss
```
Hinge Loss = max(0, 1 - y·f(x))

정보 이론적 해석:
지수족 분포의 특수한 경우:
p(y|x) ∝ exp(y·f(x))

최대 마진 원리와 연결
```

#### 4.2.2 Triplet Loss
```
Triplet Loss = max(0, d(a,p) - d(a,n) + margin)

여기서:
- a: anchor, p: positive, n: negative
- d: 거리 함수

정보 이론적 해석:
상대적 유사도의 정보량 최대화
```

### 4.3 생성 모델 손실함수들

#### 4.3.1 GAN 손실함수
```
Original GAN:
L_D = -E_x[log D(x)] - E_z[log(1-D(G(z)))]
L_G = -E_z[log D(G(z))]

정보 이론적 해석:
Generator 최적해에서 JS 발산 최소화:
JS(p_data||p_generator) → min
```

#### 4.3.2 Wasserstein GAN
```
WGAN:
L = E_x[f(x)] - E_z[f(G(z))]

subject to: ||∇f||₂ ≤ 1

정보 이론적 해석:
Wasserstein-1 거리 근사
Earth Mover's Distance 최소화
```

---

## 5. 최대 우도 추정과 크로스 엔트로피

### 5.1 최대 우도 추정의 원리

#### 5.1.1 우도 함수
```
데이터셋 D = {x₁, x₂, ..., xₙ}에 대해:
L(θ) = p(D|θ) = ∏ᵢ p(xᵢ|θ)

로그 우도:
ℓ(θ) = log L(θ) = Σᵢ log p(xᵢ|θ)

MLE: θ* = argmax_θ ℓ(θ)
```

#### 5.1.2 크로스 엔트로피와의 연결
```
경험적 분포 p̂(x):
p̂(x) = 1/n Σᵢ δ(x - xᵢ)

크로스 엔트로피:
H(p̂, pθ) = -E_p̂[log pθ(x)] = -1/n Σᵢ log pθ(xᵢ)

따라서:
MLE ⟺ 크로스 엔트로피 최소화
```

### 5.2 지수족과 크로스 엔트로피

#### 5.2.1 지수족의 일반 형태
```
지수족 분포:
p(x|θ) = h(x)exp(η(θ)ᵀT(x) - A(θ))

여기서:
- η(θ): 자연 매개변수
- T(x): 충분 통계량
- A(θ): 로그 분할 함수
```

#### 5.2.2 크로스 엔트로피 형태
```
지수족에서 크로스 엔트로피:
H(p,q) = A(θ_q) - A(θ_p) - (η(θ_q) - η(θ_p))ᵀE_p[T(x)]

특별한 경우들:
- 가우시안: MSE 손실
- 베르누이: 로지스틱 손실
- 포아송: 포아송 손실
```

### 5.3 일반화된 선형 모델

#### 5.3.1 GLM의 구조
```
GLM 구성 요소:
1. 지수족 분포
2. 선형 예측자: η = Xβ
3. 연결 함수: g(μ) = η

정준 연결 함수: g = (∂A/∂η)⁻¹
```

#### 5.3.2 정보 이론적 해석
```
GLM의 손실함수 = 해당 지수족의 크로스 엔트로피

예시:
- 선형 회귀 (가우시안): MSE
- 로지스틱 회귀 (베르누이): BCE
- 포아송 회귀 (포아송): 포아송 손실

일관된 프레임워크 제공
```

---

## 6. 베이지안 관점에서의 손실함수

### 6.1 베이지안 의사결정 이론

#### 6.1.1 손실함수와 위험
```
손실함수 L(y, ŷ): 실제 y와 예측 ŷ의 차이

위험 (Risk):
R(δ) = E[L(Y, δ(X))]

베이지안 위험:
R_B(δ) = E[L(Y, δ(X))|data]
```

#### 6.1.2 최적 베이지안 예측자
```
회귀에서:
- 제곱 손실 → 사후 평균
- 절대 손실 → 사후 중앙값
- 0-1 손실 → 사후 최빈값

분류에서:
- 0-1 손실 → MAP 추정
- 로그 손실 → 사후 확률 분포
```

### 6.2 정보 이론적 베이지안 추론

#### 6.2.1 베이지안 모델 선택
```
모델 비교에서 정보 기준:
AIC = -2ℓ + 2k
BIC = -2ℓ + k log n
DIC = -2ℓ + 2p_D

정보 이론적 근거:
- KL 발산 추정
- 복잡도-적합도 트레이드오프
```

#### 6.2.2 베이지안 신경망
```
가중치의 불확실성 모델링:
p(w|D) = p(D|w)p(w)/p(D)

변분 베이지안:
q(w) ≈ p(w|D)

손실함수:
L = KL(q(w)||p(w)) - E_q[log p(D|w)]
```

---

## 7. 정보 병목 이론

### 7.1 정보 병목의 개념

#### 7.1.1 정보 병목 문제
```
목표: X에서 Y를 예측하는 표현 T 찾기

제약: I(T;X) ≤ R (정보 제약)
목적: max I(T;Y) (예측 성능)

라그랑주 형태:
L = I(T;Y) - βI(T;X)

β: 압축-예측 트레이드오프
```

#### 7.1.2 정보 이론적 학습 곡선
```
정보 평면에서 학습 과정:
- 초기: I(T;X) 증가 (정보 수집)
- 후기: I(T;X) 감소 (압축)

두 단계 학습:
1. Fitting phase: 데이터 기억
2. Compression phase: 일반화
```

### 7.2 딥러닝에서의 정보 병목

#### 7.2.1 레이어별 정보 흐름
```
딥네트워크에서:
I(X;T₁) ≥ I(X;T₂) ≥ ... ≥ I(X;Tₗ)

각 레이어는 정보 병목:
- 입력 정보의 압축
- 과제 관련 정보 보존
```

#### 7.2.2 정보 병목 정규화
```
각 레이어에 정보 제약:
L = L_task + Σₗ βₗI(Tₗ;Tₗ₋₁)

효과:
- 과적합 방지
- 표현 학습 개선
- 일반화 성능 향상
```

### 7.3 변분 정보 병목

#### 7.3.1 VIB (Variational Information Bottleneck)
```
정보량 추정의 어려움 → 변분 근사

VIB 목적함수:
L_VIB = E[log p(y|z)] - βKL(q(z|x)||r(z))

여기서:
- q(z|x): 인코더
- p(y|z): 디코더
- r(z): 사전 분포
```

#### 7.3.2 β-VAE와의 연결
```
β-VAE: L = E[log p(x|z)] - βKL(q(z|x)||p(z))
VIB: L = E[log p(y|z)] - βKL(q(z|x)||r(z))

공통점: KL 발산을 통한 정보 제어
차이점: 재구성 vs 예측
```

---

## 8. 실제 응용 사례

### 8.1 컴퓨터 비전에서의 응용

#### 8.1.1 이미지 분류
```
ImageNet 분류에서:
- 소프트맥스 + 크로스 엔트로피
- 라벨 스무딩으로 성능 향상
- Mixup: 입력과 레이블 동시 보간

CutMix: 이미지 패치 + 라벨 비율
L = λL_CE(y_a, p) + (1-λ)L_CE(y_b, p)
```

#### 8.1.2 객체 탐지
```
Focal Loss (RetinaNet):
- 클래스 불균형 문제 해결
- 쉬운/어려운 예제 균형

YOLO 손실함수:
L = λ₁L_coord + λ₂L_conf + L_class
각각 정보 이론적 근거 존재
```

#### 8.1.3 세맨틱 분할
```
픽셀별 분류:
L = Σᵢ CE(yᵢ, pᵢ)

Dice Loss:
L_Dice = 1 - 2|A∩B|/(|A|+|B|)

정보 이론적 해석: 집합 겹침의 정보량
```

### 8.2 자연어 처리에서의 응용

#### 8.2.1 언어 모델링
```
다음 단어 예측:
L = -Σₜ log p(wₜ|w₁,...,wₜ₋₁)

Perplexity = exp(L)
정보 이론적 해석: 모델 불확실성 측정
```

#### 8.2.2 기계 번역
```
Sequence-to-Sequence:
L = -Σₜ log p(yₜ|y₁,...,yₜ₋₁, x)

주의 메커니즘: 정보 선택적 전달
```

#### 8.2.3 BERT와 사전훈련
```
Masked Language Model:
L_MLM = -E[log p(x_mask|x_observed)]

Next Sentence Prediction:
L_NSP = -E[log p(IsNext|sent₁, sent₂)]

정보 이론적 근거: 문맥 정보 학습
```

### 8.3 추천 시스템에서의 응용

#### 8.3.1 협업 필터링
```
매트릭스 분해:
L = Σᵢⱼ (rᵢⱼ - uᵢᵀvⱼ)² + λ(||uᵢ||² + ||vⱼ||²)

정보 이론적 해석:
- 관찰된 평점의 정보 보존
- 정규화: 과적합 방지
```

#### 8.3.2 딥러닝 추천
```
Deep Collaborative Filtering:
L = BCE + λH(p) (엔트로피 정규화)

다양성 증진: 예측 분포의 엔트로피 최대화
```

### 8.4 강화학습에서의 응용

#### 8.4.1 정책 경사법
```
정책 엔트로피 정규화:
L = -E[R] - λH(π)

엔트로피 항의 효과:
- 탐색 증진
- 조기 수렴 방지
- 다양한 행동 유도
```

#### 8.4.2 SAC (Soft Actor-Critic)
```
최대 엔트로피 강화학습:
π* = argmax E[Σₜ r(sₜ,aₜ) + αH(π(·|sₜ))]

정보 이론적 관점:
- 보상 최대화
- 행동 불확실성 유지
```

---

## 9. 고급 주제들

### 9.1 분포 이동과 강건성

#### 9.1.1 도메인 적응
```
소스 도메인 S, 타겟 도메인 T:
L = L_S + λH(p_T) - μI(f_S; f_T)

목표:
- 소스에서 학습
- 타겟 분포 정보 보존
- 도메인 불변 특성 학습
```

#### 9.1.2 적대적 훈련
```
적대적 예제에 대한 강건성:
L_adv = E[CE(y, f(x + δ))]

정보 이론적 해석:
- 입력 노이즈에 불변인 정보 추출
- 적대적 정보 제거
```

### 9.2 메타 학습과 정보 이론

#### 9.2.1 MAML (Model-Agnostic Meta-Learning)
```
메타 목적함수:
L_meta = E_τ[L_τ(θ - α∇L_τ(θ))]

정보 이론적 해석:
- 작업 간 공유 정보 학습
- 빠른 적응을 위한 사전 지식
```

#### 9.2.2 Few-Shot Learning
```
프로토타입 네트워크:
p(y|x) = softmax(-d(f(x), c_y))

정보 이론적 관점:
- 클래스별 프로토타입 = 정보 압축
- 유사도 = 정보 공유량
```

### 9.3 인과 추론과 정보 이론

#### 9.3.1 인과 표현 학습
```
인과 구조 발견:
L = L_recon + λI(Z_cause; Z_effect) - μI(Z_spurious; Y)

목표:
- 인과 변수 식별
- 허위 상관 제거
```

#### 9.3.2 반사실적 추론
```
반사실적 정보량:
I_cf(X; Y | do(Z))

개입 하에서의 정보 측정
```

### 9.4 양자 기계학습

#### 9.4.1 양자 정보 이론
```
양자 엔트로피:
S(ρ) = -Tr(ρ log ρ)

양자 상호 정보량:
I(A:B) = S(A) + S(B) - S(AB)

양자 기계학습에서의 응용
```

#### 9.4.2 양자 신경망
```
양자 상태의 분류:
L = -Tr(ρ_true log σ(f_quantum(ρ_input)))

양자 정보 처리의 이점
```

---

## 10. 실습 연결 포인트

### 10.1 Python 구현 예시

#### 10.1.1 크로스 엔트로피 손실
```python
import numpy as np

def binary_cross_entropy(y_true, y_pred, epsilon=1e-15):
    """이진 크로스 엔트로피"""
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + 
                   (1 - y_true) * np.log(1 - y_pred))

def categorical_cross_entropy(y_true, y_pred, epsilon=1e-15):
    """범주형 크로스 엔트로피"""
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

def focal_loss(y_true, y_pred, alpha=1, gamma=2):
    """Focal Loss 구현"""
    ce = binary_cross_entropy(y_true, y_pred)
    pt = np.where(y_true == 1, y_pred, 1 - y_pred)
    return alpha * (1 - pt) ** gamma * ce
```

#### 10.1.2 라벨 스무딩
```python
def label_smoothing(y_true, epsilon=0.1):
    """라벨 스무딩 적용"""
    n_classes = y_true.shape[1]
    return (1 - epsilon) * y_true + epsilon / n_classes

def cross_entropy_with_label_smoothing(y_true, y_pred, epsilon=0.1):
    """라벨 스무딩이 적용된 크로스 엔트로피"""
    y_smooth = label_smoothing(y_true, epsilon)
    return categorical_cross_entropy(y_smooth, y_pred)
```

### 10.2 시각화 예시

#### 10.2.1 손실 함수 시각화
```python
import matplotlib.pyplot as plt

def plot_loss_functions():
    """다양한 손실 함수 비교"""
    y_pred = np.linspace(0.01, 0.99, 100)
    
    # 이진 크로스 엔트로피 (y_true = 1)
    bce = -np.log(y_pred)
    
    # Focal loss
    focal = -(1 - y_pred)**2 * np.log(y_pred)
    
    plt.figure(figsize=(10, 6))
    plt.plot(y_pred, bce, label='Binary Cross-Entropy')
    plt.plot(y_pred, focal, label='Focal Loss (γ=2)')
    plt.xlabel('Predicted Probability')
    plt.ylabel('Loss')
    plt.title('Loss Functions Comparison')
    plt.legend()
    plt.grid(True)
    plt.show()
```

### 10.3 실험 설계

#### 10.3.1 손실 함수 비교 실험
```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

def compare_loss_functions():
    """다양한 손실 함수 성능 비교"""
    X, y = make_classification(n_samples=1000, n_classes=2, 
                              weights=[0.9, 0.1])  # 불균형 데이터
    
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    
    # 각 손실 함수로 모델 훈련
    results = {}
    for loss_name, loss_func in [
        ('BCE', binary_cross_entropy),
        ('Focal', focal_loss),
        ('Weighted BCE', weighted_binary_cross_entropy)
    ]:
        # 모델 훈련 및 평가
        model = train_model(X_train, y_train, loss_func)
        score = evaluate_model(model, X_test, y_test)
        results[loss_name] = score
    
    return results
```

---

## 11. 다음 단계 미리보기

**Day 32**: 정보 기하학
- Fisher 정보 행렬과 자연 그래디언트
- 정보 기하학의 기본 개념
- 통계적 다양체와 곡률
- 최적화에서의 기하학적 관점

**Day 33**: 최대 엔트로피 원리
- 최대 엔트로피 모델링
- 제약 조건 하에서의 분포 추정
- 지수족과 최대 엔트로피
- 실제 응용 사례들

---

## 📚 참고 자료

1. **Bishop**: "Pattern Recognition and Machine Learning" - 베이지안 관점의 손실함수
2. **Murphy**: "Machine Learning: A Probabilistic Perspective" - 확률적 학습 이론
3. **Goodfellow et al.**: "Deep Learning" - 현대 딥러닝에서의 손실함수
4. **Tishby & Zaslavsky**: "The Information Bottleneck Method" - 정보 병목 이론

---

*크로스 엔트로피와 손실함수의 정보 이론적 기초를 완전히 이해했다면 `day31_cross_entropy_loss.py`로 실습해보세요!*