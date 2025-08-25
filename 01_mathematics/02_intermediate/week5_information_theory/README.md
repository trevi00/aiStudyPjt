# Week 5: 정보 이론 기초 (Information Theory Fundamentals)

## 개요
Week 5에서는 정보 이론의 핵심 개념들을 체계적으로 학습하고, 현대 머신러닝과 데이터 과학에서의 실제 응용을 다룹니다. Shannon의 정보 이론에서 시작하여 최신 딥러닝과 AI 시스템에서의 정보 이론적 접근법까지 포괄적으로 학습합니다.

## 학습 목표
- 정보 이론의 기본 개념과 수학적 기초 이해
- 엔트로피, 상호 정보량, KL 발산 등 핵심 메트릭 계산 및 활용
- 머신러닝에서의 정보 이론 응용 (VIB, MINE, 정보 기하학)
- 프라이버시 보장과 해석가능한 AI에서의 정보 이론 활용
- 실제 데이터 문제에 정보 이론을 통합적으로 적용

## 주별 구성 (7일)

### Day 29: 엔트로피와 정보량 (Entropy and Information)
**학습 내용:**
- Shannon 엔트로피의 정의와 의미
- 자기 정보량 (Self-Information)
- 결합 엔트로피와 조건부 엔트로피
- 정보 이론의 기본 공리와 성질

**구현 내용:**
- 이산 및 연속 분포의 엔트로피 계산
- 언어 모델에서의 엔트로피 응용
- 압축 이론과의 연결
- k-NN 기반 엔트로피 추정

**핵심 수식:**
```
H(X) = -∑ p(x) log p(x)  # Shannon Entropy
H(X|Y) = H(X,Y) - H(Y)   # Conditional Entropy
```

### Day 30: 상호 정보량과 KL 발산 (Mutual Information & KL Divergence)
**학습 내용:**
- 상호 정보량의 정의와 해석
- Kullback-Leibler 발산
- Jensen-Shannon 발산과 f-발산
- 변분 추론에서의 응용

**구현 내용:**
- MINE (Mutual Information Neural Estimation) 구현
- 다양한 발산 메트릭 계산
- 최적 수송 (Optimal Transport)과의 연결
- 고차원 데이터에서의 상호 정보 추정

**핵심 수식:**
```
I(X;Y) = H(X) - H(X|Y) = H(Y) - H(Y|X)  # Mutual Information
D_KL(P||Q) = ∑ p(x) log(p(x)/q(x))     # KL Divergence
```

### Day 31: 크로스 엔트로피와 손실함수 (Cross-Entropy & Loss Functions)
**학습 내용:**
- 크로스 엔트로피의 정의와 최대 우도와의 관계
- 다양한 정보 이론적 손실 함수
- 정보 이론적 정규화 기법
- 라벨 스무딩과 정보 이론

**구현 내용:**
- 다양한 크로스 엔트로피 손실 함수
- Focal Loss와 정보 이론적 해석
- 정보 이론적 정규화 구현
- 불균형 데이터에서의 정보 이론적 접근

**핵심 수식:**
```
H(p,q) = -∑ p(x) log q(x)  # Cross-Entropy
L_CE = -∑ y_i log ŷ_i       # Cross-Entropy Loss
```

### Day 32: 정보 기하학 (Information Geometry)
**학습 내용:**
- Fisher 정보 행렬
- 자연 기울기 (Natural Gradients)
- 통계 다양체와 α-연결
- 정보 기하학적 최적화

**구현 내용:**
- Fisher 정보 행렬 계산
- 자연 기울기 옵티마이저
- K-FAC 근사 구현
- 정보 기하학적 시각화

**핵심 수식:**
```
G_ij = E[∂log p(x|θ)/∂θ_i · ∂log p(x|θ)/∂θ_j]  # Fisher Information
θ_{t+1} = θ_t - η G^{-1} ∇L                      # Natural Gradient
```

### Day 33: 최대 엔트로피 원리 (Maximum Entropy Principle)
**학습 내용:**
- Jaynes의 최대 엔트로피 원리
- 제약 조건부 최적화
- 지수족 분포와 최대 엔트로피
- 베이지안 추론에서의 응용

**구현 내용:**
- 최대 엔트로피 분포 도출
- 라그랑주 승수법 구현
- 통계 역학과의 연결
- 머신러닝 정규화에의 응용

**핵심 수식:**
```
max H(p) subject to E_p[f_i(x)] = μ_i  # MaxEnt Principle
p*(x) ∝ exp(∑ λ_i f_i(x))              # Exponential Family
```

### Day 34: 정보 이론과 머신러닝 (Information Theory & Machine Learning)
**학습 내용:**
- 표현 학습에서의 정보 이론
- Information Bottleneck Theory
- 생성 모델과 정보 이론
- 강화학습에서의 정보 이론적 접근

**구현 내용:**
- Variational Information Bottleneck (VIB) 구현
- MINE을 활용한 표현 학습
- 정보 이론적 특성 선택
- 인과 추론과 정보 이론

**핵심 수식:**
```
L_IB = I(Z,Y) - βI(X,Z)               # Information Bottleneck
L_VIB = E[log p(y|z)] - βD_KL(q(z|x)||p(z))  # Variational IB
```

### Day 35: 종합 프로젝트 (Comprehensive Project)
**프로젝트 개요:**
다중 모달 데이터를 활용한 지능형 분석 시스템 구축

**주요 구성 요소:**
1. **다중 모달 정보 융합**: 텍스트, 이미지, 수치 데이터의 정보 이론적 통합
2. **VIB 기반 표현 학습**: 정보 병목을 활용한 견고한 특성 추출
3. **인과 관계 발견**: 정보 이론 기반 인과 구조 학습
4. **프라이버시 보장**: 차분 프라이버시를 통한 정보 보호
5. **해석가능성**: 샤플리 정보 값을 통한 모델 설명

**기술적 특징:**
- 실시간 엔트로피 추정 및 개념 드리프트 감지
- 정보 기하학적 다중 모달 융합
- 적응적 프라이버시 예산 할당
- 정보 이론적 모델 복잡도 분석

## 실습 환경
- **언어**: Python 3.8+
- **주요 라이브러리**: PyTorch, NumPy, SciPy, Scikit-learn
- **특별 요구사항**: matplotlib, seaborn (시각화), networkx (그래프 분석)

## 평가 기준
1. **이론적 이해** (30%): 정보 이론 개념의 정확한 이해와 수학적 유도
2. **구현 능력** (25%): 핵심 알고리즘의 올바른 구현
3. **응용 역량** (25%): 실제 데이터 문제에의 적절한 적용
4. **통합적 사고** (20%): 여러 개념의 유기적 연결과 창의적 활용

## 학습 리소스

### 필수 참고서
- "Elements of Information Theory" by Cover & Thomas
- "Information Theory, Inference, and Learning Algorithms" by MacKay
- "Pattern Recognition and Machine Learning" by Bishop

### 핵심 논문
- Shannon (1948): "A Mathematical Theory of Communication"
- Tishby et al. (2000): "The Information Bottleneck Method"
- Alemi et al. (2016): "Deep Variational Information Bottleneck"
- Belghazi et al. (2018): "MINE: Mutual Information Neural Estimation"

### 온라인 자료
- Stanford CS229: Machine Learning 강의 노트
- MIT 6.450: Principles of Digital Communications
- Information Theory Society (IEEE)

## Week 5 완료 후 기대 효과

### 이론적 역량
- 정보 이론의 기본 원리와 고급 개념에 대한 깊은 이해
- 확률론과 통계학을 정보 이론 관점에서 해석하는 능력
- 복잡한 시스템에서의 정보 흐름 분석 능력

### 실무 응용 능력
- 머신러닝 모델의 정보 이론적 분석 및 개선
- 데이터의 정보 함량 정량화 및 특성 선택
- 프라이버시 보장 시스템 설계 및 구현
- 해석가능한 AI 시스템 개발

### 연구 기초
- 정보 이론 관련 최신 연구 논문 이해
- 새로운 정보 이론적 메트릭 및 알고리즘 개발 기초
- 다학제적 연구 (컴퓨터과학, 통계학, 물리학)에의 적용

정보 이론은 현대 AI와 데이터 과학의 이론적 기초를 제공하는 핵심 학문 분야입니다. Week 5를 통해 이론적 깊이와 실용적 가치를 모두 갖춘 전문가로 성장할 수 있습니다.