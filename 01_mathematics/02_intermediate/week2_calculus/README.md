# Week 2: 미분과 최적화 (Calculus and Optimization)

Week 1에서 선형대수의 탄탄한 기초를 쌓았습니다. 이제 Week 2에서는 **미분과 최적화**를 학습하여 머신러닝과 딥러닝의 핵심 수학적 도구를 완성합니다.

## 🎯 Week 2 학습 목표

### 핵심 목표
- **미분의 기하학적/물리학적 의미** 완전 이해
- **편미분과 그래디언트** 벡터 개념 마스터
- **연쇄법칙**을 통한 합성함수 미분 구현
- **최적화 알고리즘** 원리와 실제 구현
- **신경망의 역전파** 수학적 기초 완성

### 실무 연결
- 경사하강법과 변형 알고리즘들
- 신경망 훈련의 수학적 원리
- 손실함수 최적화 전략
- 정규화와 과적합 방지

## 📅 주간 학습 일정

### Day 8: 미분의 기초
**이론**: 극한과 도함수의 정의, 기하학적 의미
**실습**: 수치 미분 구현, 함수 그래프 시각화
**응용**: 물리학적 해석 (속도, 가속도)

### Day 9: 미분 법칙과 테크닉
**이론**: 곱의 법칙, 몫의 법칙, 연쇄법칙
**실습**: 다양한 함수들의 미분 자동화
**응용**: 복잡한 합성함수 미분

### Day 10: 편미분과 그래디언트
**이론**: 다변수 함수, 편미분, 그래디언트 벡터
**실습**: 3D 표면과 등고선 시각화
**응용**: 방향도함수와 최대변화율

### Day 11: 연쇄법칙과 역전파
**이론**: 다변수 연쇄법칙, 계산 그래프
**실습**: 역전파 알고리즘 구현
**응용**: 간단한 신경망 훈련

### Day 12: 최적화 기법
**이론**: 경사하강법, 뉴턴 방법, 준뉴턴 방법
**실습**: 다양한 최적화 알고리즘 구현
**응용**: 머신러닝 모델 훈련

### Day 13: 제약 최적화
**이론**: 라그랑주 승수법, KKT 조건
**실습**: 제약이 있는 최적화 문제 해결
**응용**: SVM, 정규화 문제

### Day 14: Week 2 종합 프로젝트
**프로젝트**: 
- 완전한 신경망 구현 (순전파 + 역전파)
- 다양한 최적화기 비교 분석
- 실제 데이터셋으로 모델 훈련

## 🏗️ 디렉토리 구조

```
week2_calculus/
├── README.md                    # 이 파일
├── day8_derivatives_basics/     # Day 8: 미분의 기초
│   ├── day8_theory_derivatives.md
│   └── day8_derivatives_basics.py
├── day9_differentiation_rules/  # Day 9: 미분 법칙
│   ├── day9_theory_rules.md
│   └── day9_differentiation_rules.py
├── day10_partial_derivatives/   # Day 10: 편미분과 그래디언트
│   ├── day10_theory_partial.md
│   └── day10_partial_derivatives.py
├── day11_chain_rule/           # Day 11: 연쇄법칙과 역전파
│   ├── day11_theory_chain_rule.md
│   └── day11_chain_rule_backprop.py
├── day12_optimization/         # Day 12: 최적화 기법
│   ├── day12_theory_optimization.md
│   └── day12_optimization_methods.py
├── day13_constrained_opt/      # Day 13: 제약 최적화
│   ├── day13_theory_lagrange.md
│   └── day13_constrained_optimization.py
├── day14_final_project/        # Day 14: 종합 프로젝트
│   └── day14_neural_network_project.py
└── utils/                      # 공통 유틸리티
    ├── calculus_utils.py       # 미분/적분 도구
    ├── optimization_utils.py   # 최적화 도구
    └── visualization_utils.py  # 시각화 도구
```

## 🔗 Week 1과의 연결점

### 선형대수 → 미분 연결
- **벡터**: 그래디언트는 벡터
- **행렬**: 헤시안 행렬 (2차 도함수)
- **내적**: 방향도함수 계산
- **행렬 곱셈**: 연쇄법칙의 핵심

### 실무 응용 연결
- **PCA**: 주성분은 그래디언트 방향
- **선형회귀**: 최소제곱법은 그래디언트 = 0
- **이미지 처리**: 에지 검출은 그래디언트 계산

## 🛠️ 필요한 도구들

### Python 패키지
```bash
# 기본 패키지 (Week 1에서 이미 설치됨)
uv add numpy matplotlib scipy

# 추가 패키지
uv add sympy              # 심볼릭 미분
uv add autograd           # 자동 미분
uv add plotly             # 3D 시각화
```

### 새로운 개념들
- **Symbolic Differentiation**: SymPy 활용
- **Automatic Differentiation**: 계산 그래프
- **Numerical Optimization**: SciPy.optimize
- **Interactive Visualization**: Plotly

## 🎓 Week 2 완료 후 기대 효과

### 이론적 이해
- 미분의 기하학적, 물리학적 의미 완전 이해
- 다변수 함수의 그래디언트와 최적화 원리
- 신경망 역전파의 수학적 기초

### 실무 역량
- 경사하강법과 변형 알고리즘 구현 능력
- 손실함수 설계와 최적화 전략 수립
- 신경망 아키텍처 설계와 훈련

### 프로젝트 포트폴리오
- 완전한 신경망 구현 (처음부터)
- 다양한 최적화 알고리즘 비교 분석
- 실제 데이터셋 활용 머신러닝 프로젝트

## 🚀 Week 3 미리보기

Week 2 완료 후에는 **확률과 통계**를 다루며:
- 베이즈 정리와 확률적 추론
- 확률분포와 샘플링
- 통계적 가설검정
- 베이지안 머신러닝

---

*"미분은 변화를 이해하는 도구이고, 최적화는 최선을 찾는 방법입니다. Week 2에서 이 두 강력한 도구를 완전히 마스터해보겠습니다!"*

**Week 2 시작 준비 완료! 🔥**