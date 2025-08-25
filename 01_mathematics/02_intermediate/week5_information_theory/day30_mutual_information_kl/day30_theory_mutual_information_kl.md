# Day 30 이론: 상호 정보량과 KL 발산 완전 가이드

## 📚 목차
1. [상호 정보량 개요](#1-상호-정보량-개요)
2. [KL 발산의 정의](#2-kl-발산의-정의)
3. [Jensen-Shannon 발산](#3-jensen-shannon-발산)
4. [정보 이론적 거리와 발산](#4-정보-이론적-거리와-발산)
5. [변분 추론과 KL 발산](#5-변분-추론과-kl-발산)
6. [상호 정보량의 응용](#6-상호-정보량의-응용)
7. [최적 수송과 Wasserstein 거리](#7-최적-수송과-wasserstein-거리)
8. [실제 응용 사례](#8-실제-응용-사례)

---

## 1. 상호 정보량 개요

### 1.1 상호 정보량의 정의

#### 1.1.1 수학적 정의
```
두 확률변수 X, Y의 상호 정보량:

I(X;Y) = H(X) - H(X|Y)
       = H(Y) - H(Y|X)
       = H(X) + H(Y) - H(X,Y)
       = D_KL(P(X,Y) || P(X)P(Y))

여기서 D_KL은 Kullback-Leibler 발산
```

#### 1.1.2 직관적 해석
```
상호 정보량 = 공유하는 정보의 양

I(X;Y) = 0 ⟺ X ⊥ Y (독립)
I(X;Y) > 0 ⟺ X와 Y가 의존적
I(X;Y) = H(X) ⟺ Y가 X를 완전히 결정

해석:
- X를 관찰함으로써 Y에 대한 불확실성이 얼마나 감소하는가?
- X와 Y가 얼마나 "연관"되어 있는가?
```

### 1.2 상호 정보량의 성질

#### 1.2.1 기본 성질들
```
1. 대칭성: I(X;Y) = I(Y;X)

2. 비음성: I(X;Y) ≥ 0
   등호는 X ⊥ Y일 때만

3. 상한: I(X;Y) ≤ min{H(X), H(Y)}
   등호는 한 변수가 다른 변수를 완전히 결정할 때

4. 연쇄 법칙: I(X;Y,Z) = I(X;Y) + I(X;Z|Y)

5. 조건부 독립성과의 관계:
   X ⊥ Y | Z ⟺ I(X;Y|Z) = 0
```

#### 1.2.2 정보 분해
```
정보 다이어그램 (Venn diagram 방식):

H(X,Y) = H(X) + H(Y) - I(X;Y)

각 영역의 의미:
- H(X) - I(X;Y): X만의 고유 정보
- H(Y) - I(X;Y): Y만의 고유 정보  
- I(X;Y): 공유 정보
```

### 1.3 조건부 상호 정보량

#### 1.3.1 정의
```
Z가 주어졌을 때 X와 Y의 조건부 상호 정보량:

I(X;Y|Z) = H(X|Z) - H(X|Y,Z)
         = H(Y|Z) - H(Y|X,Z)
         = H(X|Z) + H(Y|Z) - H(X,Y|Z)
```

#### 1.3.2 연쇄 법칙
```
다변수 상호 정보량:
I(X;Y₁,Y₂,...,Yₙ) = Σᵢ I(X;Yᵢ|Y₁,...,Yᵢ₋₁)

3변수 예시:
I(X;Y,Z) = I(X;Y) + I(X;Z|Y)
         = I(X;Z) + I(X;Y|Z)
```

### 1.4 다변수 정보 분해

#### 1.4.1 Williams-Beer 분해
```
3변수 X, Y, Z에 대해:

I(Z;X,Y) = I(Z;X) + I(Z;Y) - I(Z;X∩Y) + I(Z;X∪Y)

여기서:
- I(Z;X∩Y): 중복 정보 (redundancy)
- I(Z;X∪Y): 상승효과 정보 (synergy)
```

#### 1.4.2 PID (Partial Information Decomposition)
```
정보의 네 가지 구성 요소:
1. 고유 정보 (Unique): UI(Z;X\Y), UI(Z;Y\X)
2. 중복 정보 (Redundant): RedI(Z;X,Y)  
3. 상승 정보 (Synergistic): SynI(Z;X,Y)

I(Z;X,Y) = UI(Z;X\Y) + UI(Z;Y\X) + RedI(Z;X,Y) + SynI(Z;X,Y)
```

---

## 2. KL 발산의 정의

### 2.1 Kullback-Leibler 발산

#### 2.1.1 수학적 정의
```
분포 P에서 분포 Q로의 KL 발산:

D_KL(P||Q) = Σₓ P(x) log[P(x)/Q(x)]  (이산)
           = ∫ p(x) log[p(x)/q(x)] dx  (연속)

여기서 0 log(0/q) = 0, p log(p/0) = ∞로 정의
```

#### 2.1.2 직관적 해석
```
KL 발산 = P에서 Q로의 정보 손실
        = P를 Q로 근사할 때의 추가 정보량
        = P 대신 Q를 사용할 때의 "비효율성"

D_KL(P||Q) = 0 ⟺ P = Q (거의 모든 곳에서)
D_KL(P||Q) > 0 ⟺ P ≠ Q
```

### 2.2 KL 발산의 성질

#### 2.2.1 기본 성질들
```
1. 비음성: D_KL(P||Q) ≥ 0 (Gibbs 부등식)

2. 비대칭성: D_KL(P||Q) ≠ D_KL(Q||P) (일반적으로)

3. 삼각 부등식 불만족: 진정한 거리 함수가 아님

4. 볼록성: P에 대해 볼록, Q에 대해 볼록

5. 연쇄 법칙: 
   D_KL(P(X,Y)||Q(X,Y)) = D_KL(P(X)||Q(X)) + D_KL(P(Y|X)||Q(Y|X))
```

#### 2.2.2 상호 정보량과의 관계
```
상호 정보량의 KL 발산 표현:

I(X;Y) = D_KL(P(X,Y)||P(X)P(Y))

해석: 결합 분포가 독립 분포로부터 얼마나 "벗어나" 있는가?
```

### 2.3 KL 발산의 변형들

#### 2.3.1 조건부 KL 발산
```
Z가 주어졌을 때:
D_KL(P(X|Z)||Q(X|Z)) = Σz P(z) D_KL(P(X|Z=z)||Q(X|Z=z))
```

#### 2.3.2 f-발산 일반화
```
KL 발산은 f-발산의 특수한 경우:
D_f(P||Q) = ∫ q(x) f(p(x)/q(x)) dx

f(t) = t log t일 때 KL 발산
f(t) = |t-1|일 때 총 변분 거리
f(t) = (t-1)²일 때 χ² 발산
```

### 2.4 정보 기하학적 관점

#### 2.4.1 Fisher 정보 행렬
```
KL 발산의 2차 근사:
D_KL(P_θ||P_{θ+dθ}) ≈ (1/2) dθᵀ I(θ) dθ

여기서 I(θ)는 Fisher 정보 행렬:
I(θ)ᵢⱼ = E[∂log p(x|θ)/∂θᵢ ∂log p(x|θ)/∂θⱼ]
```

#### 2.4.2 자연 그래디언트
```
KL 발산을 거리로 하는 Riemannian 기하:
자연 그래디언트 = I(θ)⁻¹ ∇θ L(θ)

장점: 매개변수화에 불변
```

---

## 3. Jensen-Shannon 발산

### 3.1 정의와 성질

#### 3.1.1 Jensen-Shannon 발산 정의
```
두 분포 P, Q에 대해:
JS(P,Q) = (1/2)D_KL(P||M) + (1/2)D_KL(Q||M)

여기서 M = (1/2)(P + Q)는 혼합 분포

일반화 (가중 평균):
JS_π(P,Q) = π D_KL(P||M) + (1-π) D_KL(Q||M)
M = πP + (1-π)Q
```

#### 3.1.2 Jensen-Shannon 거리
```
Jensen-Shannon 거리:
JSD(P,Q) = √JS(P,Q)

성질:
- 대칭: JSD(P,Q) = JSD(Q,P)
- 비음성: JSD(P,Q) ≥ 0  
- 삼각 부등식 만족 (진정한 거리 함수)
- 상한: 0 ≤ JSD(P,Q) ≤ 1 (밑이 2인 로그)
```

### 3.2 JS 발산의 장점

#### 3.2.1 KL 발산 대비 장점
```
1. 대칭성: JS(P,Q) = JS(Q,P)

2. 유한성: P와 Q의 지지집합이 다를 때도 유한

3. 부드러운 거동: KL보다 덜 극단적

4. 거리 함수: 제곱근이 거리 공준 만족
```

#### 3.2.2 실용적 응용
```
- 텍스트 분류: 문서 간 유사도
- 이미지 처리: 히스토그램 비교
- 생물정보학: 유전자 발현 프로파일 비교
- GAN: Generator와 Discriminator 학습
```

### 3.3 다른 정보 이론적 거리들

#### 3.3.1 Hellinger 거리
```
H²(P,Q) = (1/2) ∫ (√p(x) - √q(x))² dx

성질:
- 0 ≤ H(P,Q) ≤ 1
- 거리 함수 (대칭, 삼각부등식)
- KL 발산과의 관계: H²(P,Q) ≤ D_KL(P||Q)
```

#### 3.3.2 총 변분 거리
```
TV(P,Q) = (1/2) ∫ |p(x) - q(x)| dx
        = sup_A |P(A) - Q(A)|

해석: 가능한 모든 사건에서 확률 차이의 최대값
```

---

## 4. 정보 이론적 거리와 발산

### 4.1 거리 함수의 조건

#### 4.1.1 거리 공준 (Metric Axioms)
```
거리 함수 d(P,Q)가 만족해야 할 조건:

1. 비음성: d(P,Q) ≥ 0
2. 동일성: d(P,Q) = 0 ⟺ P = Q  
3. 대칭성: d(P,Q) = d(Q,P)
4. 삼각 부등식: d(P,R) ≤ d(P,Q) + d(Q,R)
```

#### 4.1.2 정보 이론적 거리들의 비교
```
                KL    JS    Hellinger   TV
비음성           ✓     ✓        ✓       ✓
동일성           ✓     ✓        ✓       ✓  
대칭성           ✗     ✓        ✓       ✓
삼각부등식       ✗     ✓        ✓       ✓
유한성           ✗     ✓        ✓       ✓
```

### 4.2 발산 함수들 간의 관계

#### 4.2.1 부등식들
```
Pinsker 부등식:
TV(P,Q) ≤ √((1/2) D_KL(P||Q))

Hellinger-KL 관계:
H²(P,Q) ≤ D_KL(P||Q)

JS-KL 관계:
JS(P,Q) ≤ (1/2)[D_KL(P||Q) + D_KL(Q||P)]
```

#### 4.2.2 근사 관계들
```
작은 거리에서의 근사:
D_KL(P||Q) ≈ 2H²(P,Q) ≈ 4TV²(P,Q)

이차 근사 (Fisher 정보):
D_KL(P_θ||P_{θ+ε}) ≈ (1/2)εᵀI(θ)ε + O(ε³)
```

---

## 5. 변분 추론과 KL 발산

### 5.1 변분 베이즈

#### 5.1.1 문제 설정
```
베이즈 추론에서 사후 분포 계산:
P(θ|D) = P(D|θ)P(θ) / P(D)

문제: P(D) = ∫ P(D|θ)P(θ)dθ 계산 어려움

해결: 변분 근사 Q(θ)로 P(θ|D) 근사
```

#### 5.1.2 ELBO (Evidence Lower BOund)
```
log P(D) = log ∫ P(D,θ)dθ
         = log ∫ Q(θ) [P(D,θ)/Q(θ)] dθ
         ≥ ∫ Q(θ) log[P(D,θ)/Q(θ)] dθ  (Jensen 부등식)
         = E_Q[log P(D,θ)] - E_Q[log Q(θ)]
         = ELBO(Q)

여기서 등호는 Q(θ) ∝ P(θ|D)일 때 성립
```

#### 5.1.3 KL 발산과 ELBO의 관계
```
log P(D) = ELBO(Q) + D_KL(Q(θ)||P(θ|D))

목표: D_KL(Q(θ)||P(θ|D))를 최소화
⟺ ELBO(Q)를 최대화

ELBO 분해:
ELBO(Q) = E_Q[log P(D|θ)] - D_KL(Q(θ)||P(θ))
        = 가능도 - 사전 분포와의 KL 발산
```

### 5.2 평균장 변분 추론

#### 5.2.1 평균장 가정
```
Q(θ) = ∏ᵢ Qᵢ(θᵢ)  (인수분해 형태)

좌표별 최적화:
Q*ⱼ(θⱼ) ∝ exp(E_{Q_{-j}}[log P(D,θ)])

여기서 Q_{-j}는 θⱼ를 제외한 나머지 변수들의 분포
```

#### 5.2.2 자연 그래디언트 변분 추론
```
자연 그래디언트 업데이트:
λ_{t+1} = λₜ + ρₜ G(λₜ)⁻¹ ∇_λ ELBO(λₜ)

여기서:
- λ: 변분 분포의 자연 매개변수
- G(λ): Fisher 정보 행렬
- ρₜ: 학습률
```

### 5.3 변분 오토인코더 (VAE)

#### 5.3.1 VAE의 목적함수
```
VAE 손실함수:
L = E_Q[log P(x|z)] - D_KL(Q(z|x)||P(z))

여기서:
- P(x|z): 디코더 (생성 모델)
- Q(z|x): 인코더 (추론 모델)  
- P(z): 잠재 변수의 사전 분포

첫 번째 항: 재구성 손실
두 번째 항: 정규화 항 (KL 발산)
```

#### 5.3.2 재매개변수 트릭
```
문제: E_Q[f(z)] 계산에서 Q에 대한 그래디언트

해결: z = μ + σ ⊙ ε, ε ~ N(0,I)

E_Q[f(z)] = E_ε[f(μ + σ ⊙ ε)]

이제 μ, σ에 대한 그래디언트 계산 가능
```

---

## 6. 상호 정보량의 응용

### 6.1 특성 선택 (Feature Selection)

#### 6.1.1 MI 기반 특성 선택
```
목표: 목표 변수 Y와 가장 관련성이 높은 특성들 선택

기준: I(Xᵢ;Y)가 높은 특성 선택

개선: 중복성 고려
- mRMR (minimum Redundancy Maximum Relevance)
- JMI (Joint Mutual Information)
```

#### 6.1.2 mRMR 기준
```
mRMR = max[Relevance - Redundancy]
     = max[I(Xᵢ;Y) - (1/|S|)Σⱼ∈S I(Xᵢ;Xⱼ)]

여기서 S는 이미 선택된 특성 집합

목표: 목표와의 관련성은 높이고, 기존 특성과의 중복성은 낮춤
```

### 6.2 독립성 검정

#### 6.2.1 상호 정보량 기반 독립성 검정
```
가설:
H₀: X ⊥ Y (독립)
H₁: X와 Y가 의존적

검정 통계량: 2n × I(X;Y)
근사 분포: χ²_{(|X|-1)(|Y|-1)} (큰 표본에서)

여기서 |X|, |Y|는 각각 X, Y의 상태 수
```

#### 6.2.2 조건부 독립성 검정
```
가설:
H₀: X ⊥ Y | Z
H₁: X와 Y가 Z에 조건부 의존적

검정 통계량: 2n × I(X;Y|Z)
```

### 6.3 네트워크 추론

#### 6.3.1 베이지안 네트워크 구조 학습
```
목표: 변수들 간의 조건부 독립 관계 발견

방법:
1. 상호 정보량으로 연관성 측정
2. 조건부 상호 정보량으로 간접 연관성 제거
3. 임계값 기반으로 엣지 결정

PC 알고리즘: I(X;Y|Z) < threshold → X ⊥ Y | Z
```

#### 6.3.2 인과 관계 추론
```
상호 정보량의 비대칭성 활용:
- I(X_{t+1};Y_t): Y가 X에 미치는 인과적 영향
- I(Y_{t+1};X_t): X가 Y에 미치는 인과적 영향

Transfer Entropy:
TE(Y→X) = I(X_{t+1};Y_t|X_t)
```

### 6.4 클러스터링

#### 6.4.1 정보 이론적 클러스터링
```
목표: 클러스터 내 상호 정보량 최대화

Information Bottleneck:
min I(T;X) subject to I(T;Y) ≥ β

여기서:
- T: 클러스터 할당
- X: 데이터
- Y: 목표 변수
- β: 트레이드오프 매개변수
```

#### 6.4.2 클러스터 품질 평가
```
Normalized Mutual Information (NMI):
NMI = I(C;T) / √(H(C)H(T))

여기서:
- C: 실제 클러스터 레이블
- T: 예측된 클러스터 레이블

범위: [0, 1], 1이 완벽한 일치
```

---

## 7. 최적 수송과 Wasserstein 거리

### 7.1 최적 수송 문제

#### 7.1.1 Monge-Kantorovich 문제
```
두 분포 μ, ν 사이의 최적 수송:

W_p(μ,ν) = (inf_{γ∈Γ(μ,ν)} ∫∫ ||x-y||^p dγ(x,y))^{1/p}

여기서:
- Γ(μ,ν): μ와 ν를 주변 분포로 하는 결합 분포들
- γ: 수송 계획 (transport plan)
```

#### 7.1.2 Wasserstein-1 거리 (Earth Mover's Distance)
```
W₁(μ,ν) = inf_{γ∈Γ(μ,ν)} ∫∫ ||x-y|| dγ(x,y)

듀얼 공식 (Kantorovich-Rubinstein):
W₁(μ,ν) = sup_{||f||_L≤1} |∫f dμ - ∫f dν|

여기서 ||f||_L은 Lipschitz 상수
```

### 7.2 Wasserstein 거리의 성질

#### 7.2.1 거리 함수의 성질
```
1. 대칭성: W_p(μ,ν) = W_p(ν,μ)
2. 삼각 부등식: W_p(μ,ρ) ≤ W_p(μ,ν) + W_p(ν,ρ)  
3. 동일성: W_p(μ,ν) = 0 ⟺ μ = ν
4. 위상과의 호환: weak convergence와 일치
```

#### 7.2.2 다른 거리와의 관계
```
Wasserstein vs KL 발산:
- Wasserstein: 지지집합이 달라도 의미 있는 거리
- KL: 지지집합이 다르면 무한대

Wasserstein vs TV:
W₁(μ,ν) ≥ TV(μ,ν) (일반적으로)
```

### 7.3 계산적 측면

#### 7.3.1 Sinkhorn 알고리즘
```
엔트로피 정규화된 최적 수송:
W_ε(μ,ν) = min_{γ∈Γ(μ,ν)} ∫∫ c(x,y) dγ(x,y) + ε H(γ)

Sinkhorn 반복:
u^{(k+1)} = a ⊘ (K v^{(k)})
v^{(k+1)} = b ⊘ (K^T u^{(k+1)})

여기서 K_{ij} = exp(-c_{ij}/ε)
```

#### 7.3.2 신경망 기반 근사
```
Wasserstein GAN (WGAN):
critic loss = E_{x~P_r}[f(x)] - E_{x~P_g}[f(x)]

제약: ||∇f||₂ ≤ 1 (Lipschitz 제약)

구현: Gradient penalty 또는 Spectral normalization
```

---

## 8. 실제 응용 사례

### 8.1 자연어 처리

#### 8.1.1 단어 임베딩 평가
```
단어 유사도 vs 상호 정보량:
- 동시 출현 빈도로부터 MI 계산
- 벡터 유사도 (cosine, euclidean)와 비교
- 의미적 관련성의 정량적 측정
```

#### 8.1.2 언어 모델 평가
```
KL 발산을 이용한 모델 비교:
D_KL(P_true||P_model) ≈ 퍼플렉시티와 관련

Cross-entropy vs KL:
H(P,Q) = H(P) + D_KL(P||Q)
```

### 8.2 컴퓨터 비전

#### 8.2.1 이미지 등록 (Image Registration)
```
상호 정보량 기반 이미지 정합:
- 두 이미지의 화소값 결합 히스토그램
- MI 최대화로 최적 변환 찾기
- 다중 모달 이미지에 특히 효과적
```

#### 8.2.2 GAN에서의 JS 발산
```
Original GAN 목적함수:
min_G max_D E_x[log D(x)] + E_z[log(1-D(G(z)))]

이론적 분석:
글로벌 최적에서 D* = P_r/(P_r + P_g)
최소화되는 값 = 2JS(P_r||P_g) - 2log2
```

### 8.3 생물정보학

#### 8.3.1 유전자 네트워크 추론
```
유전자 발현 데이터에서:
- 상호 정보량으로 유전자 간 연관성 측정
- 조건부 MI로 직접/간접 상호작용 구분
- ARACNE, CLR 알고리즘
```

#### 8.3.2 계통발생학
```
종 간 진화적 거리:
- DNA 서열의 KL 발산
- 아미노산 치환 패턴의 상호 정보량
- 분자 시계 보정
```

### 8.4 금융과 경제학

#### 8.4.1 포트폴리오 다각화
```
자산 간 의존성 측정:
- 선형 상관계수 vs 상호 정보량
- 비선형 의존성 포착
- 위험 집중도 측정
```

#### 8.4.2 시장 효율성 분석
```
정보 흐름 분석:
- 시장 간 정보 전달 속도
- Transfer entropy로 방향성 측정
- 내부자 거래 탐지
```

---

## 9. 고급 주제들

### 9.1 양자 정보 이론

#### 9.1.1 양자 상호 정보량
```
양자 시스템 AB에 대해:
I(A:B) = S(A) + S(B) - S(AB)

여기서 S(ρ) = -Tr(ρ log ρ)는 von Neumann 엔트로피

특성: 고전과 달리 음수 가능 (양자 얽힘)
```

#### 9.1.2 양자 KL 발산
```
양자 상대 엔트로피:
S(ρ||σ) = Tr(ρ log ρ) - Tr(ρ log σ)

Umegaki의 양자 상대 엔트로피
Klein의 부등식: S(ρ||σ) ≥ 0
```

### 9.2 기하학적 정보 이론

#### 9.2.1 정보 기하학
```
확률 분포들의 다양체:
- Fisher 정보를 Riemannian 계량으로 사용
- KL 발산을 geodesic 거리로 근사
- α-연결과 β-연결
```

#### 9.2.2 Wasserstein 공간의 기하학
```
확률 측도 공간 P₂(X):
- Wasserstein-2 거리가 Riemannian 계량
- Geodesic = 최적 수송 경로
- 곡률과 집중 현상
```

---

## 10. 실습 연결 포인트

### 10.1 Python 구현 예시

#### 10.1.1 상호 정보량 계산
```python
def mutual_information(X, Y):
    """이산 변수들의 상호 정보량"""
    # 결합 분포 계산
    joint_prob = joint_distribution(X, Y)
    marginal_X = marginal_distribution(X)  
    marginal_Y = marginal_distribution(Y)
    
    mi = 0
    for x in unique_values(X):
        for y in unique_values(Y):
            if joint_prob[x,y] > 0:
                mi += joint_prob[x,y] * log2(
                    joint_prob[x,y] / (marginal_X[x] * marginal_Y[y])
                )
    return mi
```

#### 10.1.2 KL 발산 계산
```python
def kl_divergence(P, Q):
    """이산 분포들의 KL 발산"""
    kl = 0
    for i in range(len(P)):
        if P[i] > 0:
            if Q[i] > 0:
                kl += P[i] * log2(P[i] / Q[i])
            else:
                return float('inf')  # Q[i] = 0인 경우
    return kl
```

### 10.2 시각화 예시

#### 10.2.1 정보 다이어그램
```python
def plot_information_diagram(H_X, H_Y, I_XY):
    """벤 다이어그램으로 정보량 시각화"""
    import matplotlib.pyplot as plt
    from matplotlib_venn import venn2
    
    # 벤 다이어그램 생성
    venn = venn2(subsets=(H_X - I_XY, H_Y - I_XY, I_XY))
    plt.title(f'Information Diagram\n'
              f'H(X)={H_X:.2f}, H(Y)={H_Y:.2f}, I(X;Y)={I_XY:.2f}')
```

---

## 11. 다음 단계 미리보기

**Day 31**: 크로스 엔트로피와 손실함수
- 크로스 엔트로피의 정의와 성질
- 머신러닝 손실함수로의 응용
- 정보 이론적 정규화 기법
- 다양한 손실함수들의 정보 이론적 해석

---

## 📚 참고 자료

1. **Cover & Thomas**: "Elements of Information Theory" - 상호 정보량과 KL 발산의 기초
2. **MacKay**: "Information Theory, Inference, and Learning Algorithms" - 실용적 관점
3. **Amari**: "Information Geometry and Its Applications" - 정보 기하학
4. **Villani**: "Optimal Transport: Old and New" - 최적 수송 이론

---

*정보의 공유와 차이를 정량화하는 상호 정보량과 KL 발산의 깊은 이론을 완전히 이해했다면 `day30_mutual_information_kl.py`로 실습해보세요!*