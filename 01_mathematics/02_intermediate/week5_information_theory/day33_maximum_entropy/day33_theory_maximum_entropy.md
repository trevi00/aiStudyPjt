# Day 33 이론: 최대 엔트로피 원리 완전 가이드

## 📚 목차
1. [최대 엔트로피 원리 개요](#1-최대-엔트로피-원리-개요)
2. [수학적 기초](#2-수학적-기초)
3. [제약 조건 하에서의 최대 엔트로피](#3-제약-조건-하에서의-최대-엔트로피)
4. [지수족과의 연결](#4-지수족과의-연결)
5. [물리학에서의 최대 엔트로피](#5-물리학에서의-최대-엔트로피)
6. [통계학에서의 응용](#6-통계학에서의-응용)
7. [머신러닝에서의 응용](#7-머신러닝에서의-응용)
8. [최대 캘리버 원리](#8-최대-캘리버-원리)
9. [베이지안 추론과의 관계](#9-베이지안-추론과의-관계)
10. [실습 연결 포인트](#10-실습-연결-포인트)

---

## 1. 최대 엔트로피 원리 개요

### 1.1 Jaynes의 최대 엔트로피 원리

#### 1.1.1 기본 철학
```
Edwin T. Jaynes (1957):
"주어진 정보만을 사용하여 가장 편향되지 않은 추론을 하라"

최대 엔트로피 원리:
- 알려진 제약 조건을 만족하면서
- 엔트로피를 최대화하는 분포를 선택

이유: 가장 적은 가정을 하는 분포
```

#### 1.1.2 정보 이론적 정당화
```
엔트로피 = 불확실성의 측도
최대 엔트로피 = 최대 불확실성 = 최소 편향

원리:
1. 알려진 사실들을 제약 조건으로 표현
2. 이 제약들을 만족하는 분포들 중에서
3. 엔트로피가 최대인 분포를 선택

결과: 주어진 정보와 일치하는 가장 "보수적인" 분포
```

### 1.2 다른 원리들과의 관계

#### 1.2.1 최소 KL 발산 원리
```
최대 엔트로피 ⟺ 최소 KL 발산

균등분포 U에 대해:
max H(P) = min D_KL(P||U)

일반화:
사전분포 π에 대해:
min D_KL(P||π) subject to constraints

최대 엔트로피는 균등 사전분포의 특수한 경우
```

#### 1.2.2 최소 충분 통계 원리
```
Fisher-Neyman 정리와의 연결:
지수족 ⟺ 충분 통계량 존재

최대 엔트로피 분포:
- 주어진 제약 조건(기댓값)에 대해
- 충분 통계량을 가지는 분포
- 이는 지수족의 특성

정보 처리 부등식과 일관성
```

### 1.3 철학적 및 인식론적 측면

#### 1.3.1 객관적 vs 주관적 해석
```
객관적 해석:
- 자연이 실제로 엔트로피를 최대화
- 물리적 평형 상태
- 열역학 제2법칙과 연결

주관적 해석:
- 우리의 지식 상태를 나타냄
- 베이지안 추론과 연결
- 인식론적 불확실성
```

#### 1.3.2 Occam의 면도날과의 관계
```
Occam의 면도날:
"가장 간단한 설명을 택하라"

최대 엔트로피:
"가장 적은 가정을 하는 분포를 택하라"

공통점:
- 복잡성 최소화
- 편향 최소화
- 일반화 능력

차이점:
- Occam: 모델 선택
- MaxEnt: 확률 분포 선택
```

---

## 2. 수학적 기초

### 2.1 변분법과 라그랑주 승수법

#### 2.1.1 기본 설정
```
목적함수: 엔트로피 H(p) = -∫ p(x) log p(x) dx

제약 조건:
1. 정규화: ∫ p(x) dx = 1
2. 기댓값 제약: ∫ fᵢ(x) p(x) dx = μᵢ, i = 1,...,n

변분 문제:
max H(p) subject to constraints
```

#### 2.1.2 라그랑지안 구성
```
라그랑지안:
L[p] = -∫ p(x) log p(x) dx 
       - λ₀(∫ p(x) dx - 1)
       - Σᵢ λᵢ(∫ fᵢ(x) p(x) dx - μᵢ)

변분 조건:
δL/δp = 0

계산:
δL/δp = -log p(x) - 1 - λ₀ - Σᵢ λᵢ fᵢ(x) = 0
```

#### 2.1.3 최적해
```
해:
log p*(x) = -1 - λ₀ - Σᵢ λᵢ fᵢ(x)

따라서:
p*(x) = exp(-1 - λ₀ - Σᵢ λᵢ fᵢ(x))
      = Z⁻¹ exp(-Σᵢ λᵢ fᵢ(x))

여기서 Z = ∫ exp(-Σᵢ λᵢ fᵢ(x)) dx (분할함수)

결과: 지수족 형태!
```

### 2.2 이산 분포의 경우

#### 2.2.1 이산 최대 엔트로피
```
이산 분포 p = (p₁, p₂, ..., pₙ)

목적함수: H(p) = -Σᵢ pᵢ log pᵢ

제약 조건:
- Σᵢ pᵢ = 1
- Σᵢ fᵢⱼ pᵢ = μⱼ, j = 1,...,m

라그랑지안:
L = -Σᵢ pᵢ log pᵢ - λ₀(Σᵢ pᵢ - 1) - Σⱼ λⱼ(Σᵢ fᵢⱼ pᵢ - μⱼ)
```

#### 2.2.2 최적 해
```
∂L/∂pᵢ = -log pᵢ - 1 - λ₀ - Σⱼ λⱼ fᵢⱼ = 0

해:
pᵢ* = Z⁻¹ exp(-Σⱼ λⱼ fᵢⱼ)

분할함수:
Z = Σᵢ exp(-Σⱼ λⱼ fᵢⱼ)

지수족 형태의 이산 분포
```

### 2.3 연속 분포의 경우

#### 2.3.1 함수공간에서의 변분
```
함수공간에서 p(x) 찾기:

변분:
δ/δp [-∫ p(x) log p(x) dx] = -log p(x) - 1

제약 조건의 변분:
δ/δp [∫ p(x) dx] = 1
δ/δp [∫ fᵢ(x) p(x) dx] = fᵢ(x)

오일러-라그랑주 방정식:
-log p(x) - 1 - λ₀ - Σᵢ λᵢ fᵢ(x) = 0
```

#### 2.3.2 구체적 예시들
```
예시 1: 평균만 알려진 경우
제약: ∫ x p(x) dx = μ

해: p(x) = λ exp(-λx), x ≥ 0 (지수분포)

예시 2: 평균과 분산이 알려진 경우  
제약: ∫ x p(x) dx = μ, ∫ (x-μ)² p(x) dx = σ²

해: p(x) = (2πσ²)⁻¹/² exp(-(x-μ)²/2σ²) (가우시안)

예시 3: 유한 구간 [a,b]
제약: supp(p) ⊆ [a,b]

해: p(x) = 1/(b-a) (균등분포)
```

---

## 3. 제약 조건 하에서의 최대 엔트로피

### 3.1 모멘트 제약

#### 3.1.1 n차 모멘트 제약
```
제약 조건:
∫ xᵏ p(x) dx = μₖ, k = 1, 2, ..., n

최대 엔트로피 해:
p(x) = Z⁻¹ exp(-Σₖ₌₁ⁿ λₖ xᵏ)

특수한 경우들:
- n=1: 지수분포 (λ₁ > 0인 경우)
- n=2: 가우시안 분포 (λ₂ < 0인 경우)
- n→∞: 임의의 분포 근사 가능 (모멘트 문제)
```

#### 3.1.2 Hausdorff 모멘트 문제
```
유한 구간 [a,b]에서:
∫ₐᵇ xᵏ p(x) dx = μₖ, k = 0, 1, 2, ...

최대 엔트로피 해 존재 조건:
- 모멘트 열이 실현 가능해야 함
- Hausdorff 조건 만족

실용적 접근:
처음 몇 개 모멘트만 사용 (유한차 근사)
```

### 3.2 함수적 제약

#### 3.2.1 기댓값 제약
```
임의의 함수들에 대한 제약:
∫ gᵢ(x) p(x) dx = cᵢ, i = 1,...,m

최대 엔트로피 해:
p(x) = Z⁻¹ exp(-Σᵢ λᵢ gᵢ(x))

예시:
- g₁(x) = x: 평균 제약
- g₂(x) = x²: 2차 모멘트 제약  
- g₃(x) = |x|: 절댓값 평균 제약
- g₄(x) = sin(x): 삼각함수 모멘트
```

#### 3.2.2 복합 제약
```
여러 종류의 제약이 동시에 있는 경우:

1. 등식 제약: ∫ fᵢ(x) p(x) dx = aᵢ
2. 부등식 제약: ∫ gⱼ(x) p(x) dx ≤ bⱼ
3. 지지집합 제약: supp(p) ⊆ S

KKT 조건을 이용한 해결:
- 등식 제약: 라그랑주 승수
- 부등식 제약: KKT 조건
- 지지집합 제약: 경계 조건
```

### 3.3 대칭성 제약

#### 3.3.1 회전 대칭성
```
d차원에서 회전 불변:
p(x) = p(Rx) for all 회전 행렬 R

최대 엔트로피 해:
p(x) = f(||x||)  (방사형 대칭)

구체적 제약과 함께:
∫ ||x||² p(x) dx = σ²

해: 다변량 가우시안 N(0, σ²I/d)
```

#### 3.3.2 치환 대칭성
```
좌표 교환에 불변:
p(x₁,...,xₙ) = p(xₛ₍₁₎,...,xₛ₍ₙ₎)
for all 순열 s

교환 가능한 분포 → de Finetti 정리
최대 엔트로피 해는 특별한 구조를 가짐
```

---

## 4. 지수족과의 연결

### 4.1 지수족의 최대 엔트로피 특성

#### 4.1.1 기본 정리
```
정리: 지수족 ⟺ 최대 엔트로피

증명 개요:
(⟹) 지수족이 주어지면
     충분통계량의 기댓값을 제약으로 하여
     해당 분포가 최대 엔트로피임을 보일 수 있음

(⟸) 선형 제약 하에서 최대 엔트로피 분포는
     항상 지수족 형태
```

#### 4.1.2 충분 통계량과 제약
```
지수족: p(x|θ) = h(x) exp(θᵀt(x) - A(θ))

자연 매개변수: θ
충분 통계량: t(x)
로그 분할함수: A(θ)

최대 엔트로피 관점:
제약: E[t(x)] = μ (주어진 값)
해: p(x) ∝ exp(θᵀt(x)) (지수족)

매개변수 결정: ∇A(θ) = μ
```

### 4.2 구체적인 지수족 예시들

#### 4.2.1 가우시안 분포
```
제약:
- E[X] = μ
- E[(X-μ)²] = σ²

충분 통계량: t(x) = [x, x²]
자연 매개변수: θ = [μ/σ², -1/(2σ²)]

최대 엔트로피 해:
p(x) ∝ exp(μx/σ² - x²/(2σ²))
     = N(μ, σ²)

최대 엔트로피 값:
H_max = ½ log(2πeσ²)
```

#### 4.2.2 다항 분포
```
제약:
- E[Nᵢ] = npᵢ (각 범주의 기댓값)
- ΣᵢNᵢ = n (총 시행 횟수)

최대 엔트로피 해:
P(N₁,...,Nₖ) = (n!)/(∏ᵢNᵢ!) ∏ᵢpᵢ^Nᵢ

엔트로피:
H = n H(p₁,...,pₖ) + ½ log(2πn) + O(1)
```

#### 4.2.3 지수분포
```
제약:
- E[X] = μ (평균)
- X ≥ 0 (지지집합)

최대 엔트로피 해:
p(x) = λ exp(-λx), λ = 1/μ

엔트로피:
H = 1 + log μ = 1 + log(1/λ)

다른 해석: 기억 없는 성질 (memoryless property)의 결과
```

### 4.3 일반화된 지수족

#### 4.3.1 곡지수족 (Curved Exponential Family)
```
일반 지수족: p(x|θ) = h(x) exp(θᵀt(x) - A(θ))
곡지수족: θ = θ(β), dim(β) < dim(θ)

예시: 가우시안에서 μ = cσ 제약
θ₁ = μ/σ² = c/σ
θ₂ = -1/(2σ²)

매개변수 공간이 곡면을 이룸
최대 엔트로피 특성은 여전히 유지
```

#### 4.3.2 무한차원 지수족
```
함수공간에서의 지수족:
p[f] ∝ exp(∫ θ(x) f(x) dx - A[θ])

예시: 가우시안 과정
θ(x): 평균 함수
A[θ]: 함수적 분할함수

제약: 함수적 모멘트 조건
최대 엔트로피 해: 가우시안 과정
```

---

## 5. 물리학에서의 최대 엔트로피

### 5.1 통계역학과 열역학

#### 5.1.1 미시정준 앙상블
```
고립계에서 에너지 E 고정:
모든 미시상태가 동등한 확률

최대 엔트로피 원리:
균등분포가 최대 엔트로피

열역학 엔트로피:
S = k log Ω
여기서 Ω는 미시상태의 수

정보 이론적 엔트로피와 일치 (상수배)
```

#### 5.1.2 정준 앙상블
```
열욕과 접촉하는 계, 온도 T 고정:

제약: 평균 에너지 E = ⟨H⟩

최대 엔트로피 해:
p(E) ∝ exp(-E/kT)

볼츠만 분포!

분할함수: Z = Σᵢ exp(-Eᵢ/kT)
자유에너지: F = -kT log Z
```

#### 5.1.3 거대정준 앙상블
```
입자 수 N과 에너지 E가 변할 수 있는 계:

제약:
- 평균 에너지: ⟨E⟩ = Ē
- 평균 입자 수: ⟨N⟩ = N̄

최대 엔트로피 해:
p(E,N) ∝ exp(-(E-μN)/kT)

여기서 μ는 화학 퍼텐셜
```

### 5.2 Jaynes의 통계역학 재구성

#### 5.2.1 주관적 확률론적 접근
```
Jaynes (1957):
"통계역학 = 제약 조건 하에서의 추론"

열역학 법칙들:
- 제0법칙: 온도의 존재 (평형)
- 제1법칙: 에너지 보존 (제약)
- 제2법칙: 엔트로피 증가 (최대 엔트로피)

미시상태의 "실제" 분포는 알 수 없음
최대 엔트로피 = 최선의 추론
```

#### 5.2.2 정보 이론적 열역학
```
정보 ≡ 음의 엔트로피 (negentropy)

Maxwell의 악마:
- 측정으로 정보 획득
- 정보 삭제 시 열 발생 (Landauer 원리)
- 정보 처리의 열역학적 비용

양자 정보와 열역학:
- von Neumann 엔트로피
- 양자 상태의 최대 엔트로피
```

### 5.3 비평형 통계역학

#### 5.3.1 최대 엔트로피 생성 원리
```
비평형 정상상태에서:
엔트로피 생성률을 최대화

Onsager 관계식:
비평형에서의 선형 응답 이론

최대 엔트로피 + 동역학적 제약
→ 비평형 분포의 형태
```

#### 5.2.2 확률론적 열역학
```
Fluctuation 정리:
σ = ∫ J·∇(1/T) dV (엔트로피 생성)

P(σ)/P(-σ) = exp(σ/k)

최대 엔트로피와 큰 편차 이론의 연결
```

---

## 6. 통계학에서의 응용

### 6.1 최대 우도 추정과의 관계

#### 6.1.1 지수족에서의 일치성
```
지수족에서:
최대 우도 추정 ⟺ 최대 엔트로피

이유:
1. MLE: θ̂ = argmax Σᵢ log p(xᵢ|θ)
2. 경험적 분포: p̂(x) = n⁻¹Σᵢ δ(x-xᵢ)
3. 제약: E_p̂[t(x)] = n⁻¹Σᵢ t(xᵢ)
4. MaxEnt → 지수족 → MLE

따라서 MLE는 정보 이론적 정당화를 가짐
```

#### 6.1.2 일반적인 경우
```
일반 분포군에서는 MLE ≠ MaxEnt

예외: 지수족
- 자연스러운 매개변수화
- 충분통계량 존재
- 정규화된 우도

비지수족에서는 다른 추정 방법들:
- 모멘트 추정법 → MaxEnt와 연결
- 베이지안 추정 → 사전분포 의존
```

### 6.2 모델 선택과 정보 기준

#### 6.2.1 AIC와 최대 엔트로피
```
Akaike Information Criterion:
AIC = -2 log L + 2k

정보 이론적 해석:
KL 발산 최소화 ≈ AIC 최소화

최대 엔트로피 모델:
- 가장 단순한 모델 (Occam의 면도날)
- 과적합 방지
- AIC와 일관된 모델 선택
```

#### 6.2.2 MDL (Minimum Description Length)
```
Kolmogorov 복잡도의 실용적 근사:
MDL = L(data|model) + L(model)

최대 엔트로피:
- 모델 복잡도 최소화
- 데이터 적합도와 균형
- 압축 관점에서의 최적성
```

### 6.3 베이지안 통계와의 연결

#### 6.3.1 Jeffrey의 사전분포
```
Jeffrey의 사전분포:
π(θ) ∝ √det(I(θ))

여기서 I(θ)는 Fisher 정보 행렬

최대 엔트로피 해석:
변환에 불변한 "무정보" 사전분포

정보 기하학적 의미:
Fisher 계량에서의 균등분포
```

#### 6.3.2 최대 엔트로피 사전분포
```
제약 조건이 주어졌을 때:
가장 보수적인 사전분포 = 최대 엔트로피

예시:
- 양수 매개변수: p(θ) ∝ 1/θ
- 확률 매개변수: p(p) = Beta(1,1) (균등)
- 위치 매개변수: 무정보 사전분포

베이지안 모델 평균에서의 역할
```

---

## 7. 머신러닝에서의 응용

### 7.1 최대 엔트로피 모델

#### 7.1.1 텍스트 분류
```
특성 함수들: fᵢ(x,y)
제약: E[fᵢ(x,y)] = observed average

최대 엔트로피 모델:
p(y|x) ∝ exp(Σᵢ λᵢ fᵢ(x,y))

로지스틱 회귀의 일반화:
- 다중 클래스 분류
- 임의의 특성 함수
- 확률적 해석
```

#### 7.2.2 자연어 처리
```
언어 모델링:
제약: n-gram 통계량

p(w₁,...,wₙ) ∝ exp(Σᵢ λᵢ fᵢ(w₁,...,wₙ))

특성들:
- 단어 빈도
- n-gram 빈도  
- 구문적 특성
- 의미적 특성

MaxEnt 언어 모델의 장점:
- 다양한 정보 통합
- 확률적 일관성
- 평활화 자동 처리
```

### 7.2 딥러닝에서의 정규화

#### 7.2.1 정보 병목과 최대 엔트로피
```
정보 병목 목적함수:
L = E[log p(y|T)] - βH(T|X)

최대 엔트로피 해석:
- T의 분포를 가능한 균등하게
- 예측 성능 유지
- β: 복잡도-성능 트레이드오프
```

#### 7.2.2 드롭아웃과 엔트로피
```
드롭아웃:
각 뉴런을 확률 p로 제거

엔트로피 관점:
- 가중치 분포의 엔트로피 증가
- 과적합 방지
- 베이지안 신경망과의 연결

최대 엔트로피 정규화:
L = L_task + λH(weights)
```

### 7.3 생성 모델

#### 7.3.1 최대 엔트로피 GAN
```
GAN 목적함수:
min_G max_D V(D,G) = E_x[log D(x)] + E_z[log(1-D(G(z)))]

최대 엔트로피 해석:
- Generator: 최대 엔트로피 (다양성)
- Discriminator: 최대 정보 (판별력)

f-GAN에서의 다양한 발산:
- KL 발산 → 최대 엔트로피
- JS 발산 → 균형잡힌 학습
```

#### 7.3.2 변분 오토인코더
```
VAE 목적함수:
L = E[log p(x|z)] - KL(q(z|x)||p(z))

최대 엔트로피 사전분포:
p(z) = N(0,I)  (가우시안 = MaxEnt for 2nd moment)

정보 이론적 해석:
- 인코더: 정보 압축
- 디코더: 정보 복원  
- KL 항: 엔트로피 정규화
```

---

## 8. 최대 캘리버 원리

### 8.1 동적 시스템에서의 최대 엔트로피

#### 8.1.1 Jaynes의 최대 캘리버 원리
```
최대 캘리버 (Maximum Caliber):
동적 과정에 대한 최대 엔트로피 원리

정적 MaxEnt: 분포 p(x)
동적 MaxCal: 경로 분포 P[x(t)]

캘리버 (Caliber): 경로 엔트로피
C = -∫ P[x(t)] log P[x(t)] Dx(t)
```

#### 8.1.2 경로 적분과 제약
```
제약 조건:
- 초기/경계 조건
- 보존 법칙 (에너지, 운동량 등)
- 평균 특성량들

최대 캘리버 해:
P[x(t)] ∝ exp(-∫ λ(t) f(x(t),ẋ(t)) dt)

결과: 최소작용 원리와의 연결
```

### 8.2 확률 과정과 최대 엔트로피

#### 8.2.1 마르코프 과정
```
제약: 전이율의 평균값
max H[P] subject to ⟨Rᵢⱼ⟩ = rᵢⱼ

최대 엔트로피 해:
Rᵢⱼ ∝ exp(-λᵢⱼ)

상세균형 조건과의 관계:
평형상태에서 최대 엔트로피
```

#### 8.2.2 확산 과정
```
확률미분방정식:
dx = μ(x,t)dt + σ(x,t)dW

최대 캘리버 원리:
드리프트 μ(x,t)에 제약
확산 σ(x,t)는 최대 엔트로피

결과: Fokker-Planck 방정식
```

### 8.3 최적 제어와의 연결

#### 8.3.1 확률적 최적 제어
```
목적함수:
J = E[∫ L(x,u,t)dt + ψ(x_T)]

최대 엔트로피 제어:
u* = argmin [L(x,u,t) + λH(u)]

H(u): 제어 입력의 엔트로피

결과: 부드러운 제어 정책
```

#### 8.3.2 강화학습에서의 응용
```
최대 엔트로피 강화학습:
π* = argmax E[R] + αH(π)

소프트 Q-learning:
Q*(s,a) = R(s,a) + γE[V*(s') + α log π(a'|s')]

장점:
- 탐색과 활용의 균형
- 로컬 옵티마 회피
- 안정한 학습
```

---

## 9. 베이지안 추론과의 관계

### 9.1 사전분포의 선택

#### 9.1.1 무정보 사전분포
```
Jaynes의 관점:
"무정보" = 최대 엔트로피

제약 조건에 따른 분류:
1. 제약 없음: 무한대 (부적절 사전분포)
2. 양수 제약: p(θ) ∝ 1/θ
3. 구간 제약: p(θ) ∝ 1 (균등분포)
4. 불변성 제약: Jeffrey의 사전분포

정보 기하학적 해석
```

#### 9.1.2 켤레 사전분포
```
켤레 사전분포 ≡ 최대 엔트로피?

부분적으로 참:
- 지수족에서는 자연스러운 켤레
- 최대 엔트로피 구조와 일치

하지만 항상은 아님:
- 계산 편의성이 주된 이유
- 정보 이론적 최적성과는 별개
```

### 9.2 모델 선택과 증거

#### 9.2.1 베이지안 모델 선택
```
베이지안 인수 (Bayes Factor):
BF₁₂ = P(D|M₁)/P(D|M₂)

최대 엔트로피 해석:
- 더 단순한 모델 선호
- Occam의 면도날과 일치
- 과적합 자동 방지

정보 기준과의 연결:
BIC ≈ -2 log BF (근사적으로)
```

#### 9.2.2 계층적 베이지안 모델
```
다단계 최대 엔트로피:
1. 관측 모델: p(x|θ)
2. 사전분포: p(θ|α)  
3. 하이퍼사전분포: p(α)

각 단계에서 최대 엔트로피 원리 적용:
- 레벨별 제약 조건
- 계층적 구조의 자연스러운 도출
```

### 9.3 변분 베이즈와 최대 엔트로피

#### 9.3.1 변분 자유에너지
```
변분 자유에너지:
F[q] = KL(q(θ)||p(θ|D)) + const

최대 엔트로피 변분:
q* = argmin F[q] = argmin KL(q||p)

평균장 근사:
q(θ) = ∏ᵢ qᵢ(θᵢ)

각 인수의 최적해:
qᵢ*(θᵢ) ∝ exp(E_{q_{-i}}[log p(θ,D)])
```

#### 9.3.2 자연 그래디언트 변분 베이즈
```
변분 매개변수 업데이트:
λ ← λ + η ∇_λ ELBO

자연 그래디언트:
λ ← λ + η G(λ)⁻¹ ∇_λ ELBO

정보 기하학적 해석:
Fisher 계량에서의 최적화
```

---

## 10. 실습 연결 포인트

### 10.1 Python 구현 예시

#### 10.1.1 이산 최대 엔트로피
```python
import numpy as np
from scipy.optimize import minimize

def max_entropy_discrete(constraints, n_states):
    """
    이산 분포의 최대 엔트로피 계산
    
    constraints: [(feature_func, target_value), ...]
    n_states: 상태 수
    """
    
    def objective(lam):
        """음의 엔트로피 (최소화 대상)"""
        # 확률 계산
        log_probs = np.zeros(n_states)
        for i, (feature_func, _) in enumerate(constraints):
            for state in range(n_states):
                log_probs[state] -= lam[i] * feature_func(state)
        
        # 정규화
        log_Z = logsumexp(log_probs)
        probs = np.exp(log_probs - log_Z)
        
        # 엔트로피
        entropy = -np.sum(probs * np.log(probs + 1e-12))
        return -entropy  # 최대화를 위해 음수 반환
    
    def constraint_funcs(lam):
        """제약 조건들"""
        # 확률 계산
        log_probs = np.zeros(n_states)
        for i, (feature_func, _) in enumerate(constraints):
            for state in range(n_states):
                log_probs[state] -= lam[i] * feature_func(state)
        
        log_Z = logsumexp(log_probs)
        probs = np.exp(log_probs - log_Z)
        
        # 제약 조건 체크
        violations = []
        for i, (feature_func, target) in enumerate(constraints):
            expected = sum(probs[state] * feature_func(state) 
                          for state in range(n_states))
            violations.append(expected - target)
        
        return violations
    
    # 최적화
    n_constraints = len(constraints)
    result = minimize(objective, 
                     x0=np.zeros(n_constraints),
                     constraints={'type': 'eq', 'fun': constraint_funcs})
    
    return result
```

#### 10.1.2 연속 최대 엔트로피
```python
def max_entropy_gaussian(mean_constraint=None, variance_constraint=None):
    """가우시안 분포의 최대 엔트로피 특성 확인"""
    
    if mean_constraint is None:
        mean_constraint = 0
    if variance_constraint is None:
        variance_constraint = 1
    
    # 최대 엔트로피 해 (가우시안)
    entropy_gaussian = 0.5 * np.log(2 * np.pi * np.e * variance_constraint)
    
    print(f"제약 조건:")
    print(f"  평균: {mean_constraint}")  
    print(f"  분산: {variance_constraint}")
    print(f"최대 엔트로피 해: N({mean_constraint}, {variance_constraint})")
    print(f"엔트로피: {entropy_gaussian:.4f} nats")
    
    return entropy_gaussian
```

### 10.2 실제 응용 예제

#### 10.2.1 MaxEnt 텍스트 분류기
```python
class MaxEntClassifier:
    def __init__(self):
        self.features = []
        self.weights = None
        self.classes = None
    
    def add_feature(self, feature_func, name):
        """특성 함수 추가"""
        self.features.append((feature_func, name))
    
    def fit(self, X, y):
        """최대 엔트로피 모델 훈련"""
        self.classes = np.unique(y)
        n_features = len(self.features)
        n_classes = len(self.classes)
        
        # 특성 행렬 계산
        feature_matrix = self._compute_features(X, y)
        
        # 경험적 기댓값
        empirical_means = np.mean(feature_matrix, axis=0)
        
        # 최적화로 라그랑주 승수 찾기
        def objective(weights):
            # 모델 확률 계산
            model_probs = self._compute_model_probs(X, weights)
            
            # 모델 기댓값
            model_means = self._compute_model_means(X, model_probs)
            
            # 제약 조건 위반
            constraint_violation = np.sum((model_means - empirical_means)**2)
            
            # 정규화 항 (선택적)
            regularization = 0.01 * np.sum(weights**2)
            
            return constraint_violation + regularization
        
        # 최적화
        result = minimize(objective, 
                         x0=np.zeros(n_features * n_classes),
                         method='BFGS')
        
        self.weights = result.x.reshape(n_features, n_classes)
        
    def predict_proba(self, X):
        """확률 예측"""
        return self._compute_model_probs(X, self.weights.flatten())
    
    def predict(self, X):
        """클래스 예측"""
        probs = self.predict_proba(X)
        return self.classes[np.argmax(probs, axis=1)]
```

### 10.3 시각화 도구

#### 10.3.1 엔트로피 표면 시각화
```python
def plot_entropy_surface():
    """2D 분포의 엔트로피 표면 시각화"""
    
    # 확률 그리드
    p1 = np.linspace(0.01, 0.99, 50)
    p2 = np.linspace(0.01, 0.99, 50)
    P1, P2 = np.meshgrid(p1, p2)
    
    # p3 = 1 - p1 - p2로 계산 (3차원 심플렉스)
    P3 = 1 - P1 - P2
    
    # 유효한 확률 영역만 선택
    valid = (P3 > 0) & (P3 < 1)
    
    # 엔트로피 계산
    entropy = np.zeros_like(P1)
    entropy[valid] = -(P1[valid] * np.log(P1[valid]) + 
                      P2[valid] * np.log(P2[valid]) +
                      P3[valid] * np.log(P3[valid]))
    entropy[~valid] = np.nan
    
    # 3D 표면 플롯
    fig = plt.figure(figsize=(12, 5))
    
    ax1 = fig.add_subplot(121, projection='3d')
    surf = ax1.plot_surface(P1, P2, entropy, cmap='viridis', alpha=0.8)
    ax1.set_xlabel('p₁')
    ax1.set_ylabel('p₂') 
    ax1.set_zlabel('엔트로피')
    ax1.set_title('3항 분포의 엔트로피 표면')
    
    # 등고선 플롯
    ax2 = fig.add_subplot(122)
    contour = ax2.contour(P1, P2, entropy, levels=20)
    ax2.clabel(contour, inline=True, fontsize=8)
    ax2.set_xlabel('p₁')
    ax2.set_ylabel('p₂')
    ax2.set_title('엔트로피 등고선')
    
    # 심플렉스 경계 표시
    triangle_x = [0, 1, 0.5, 0]
    triangle_y = [0, 0, np.sqrt(3)/2, 0]
    ax2.plot(triangle_x, triangle_y, 'r--', linewidth=2, alpha=0.7)
    
    plt.tight_layout()
    plt.show()
```

---

## 11. 다음 단계 미리보기

**Day 34**: 정보 이론과 머신러닝
- 정보 이론의 머신러닝 통합 응용
- 표현 학습에서의 정보 측도
- 인과 추론과 정보 이론
- 설명 가능한 AI와 정보 이론

**Day 35**: Week 5 종합 프로젝트
- 정보 이론 기반 완전한 머신러닝 시스템 구축
- 모든 개념들의 실제 통합 응용
- 실제 데이터를 이용한 정보 이론적 분석

---

## 📚 참고 자료

1. **Jaynes**: "Probability Theory: The Logic of Science" - 최대 엔트로피 원리의 철학
2. **Berger**: "Statistical Decision Theory and Bayesian Analysis" - 통계적 관점
3. **Cover & Thomas**: "Elements of Information Theory" - 정보 이론적 기초
4. **MacKay**: "Information Theory, Inference and Learning Algorithms" - 실용적 응용

---

*자연이 선택하는 분포의 아름다운 원리를 완전히 이해했다면 `day33_maximum_entropy.py`로 실습해보세요!*