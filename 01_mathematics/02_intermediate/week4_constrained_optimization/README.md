# Week 4: 제약 최적화 (Constrained Optimization)

## 📚 주간 개요

Week 4는 제약 최적화의 이론과 실제 응용을 완전히 마스터하는 주간입니다. 라그랑주 승수법부터 현대적 최적화 알고리즘까지, 제약이 있는 최적화 문제의 모든 측면을 다룹니다.

## 🎯 학습 목표

- **라그랑주 승수법**과 KKT 조건의 완전한 이해
- **이차계획법**(QP)과 **서포트 벡터 머신**(SVM)의 수학적 기초
- **고급 최적화 알고리즘** (ADMM, 분산 최적화, 온라인 최적화)
- **실제 산업 문제**를 해결하는 완전한 최적화 시스템 구축

## 📅 일일 커리큘럼

### Day 22: 라그랑주 승수법 기초 ✅
**핵심 개념**: 제약 최적화의 수학적 기초
- 라그랑주 함수와 승수법의 기하학적 해석
- 등식 제약과 부등식 제약 문제
- 최적성 조건과 정칙성 조건
- **실습**: 포트폴리오 최적화와 기하학적 최적화 문제

### Day 23: KKT 조건과 제약 조건 ✅
**핵심 개념**: 일반적 제약 최적화 문제의 해결
- Karush-Kuhn-Tucker (KKT) 조건의 유도와 해석
- 상보성 조건과 활성 집합
- 제약 한정 조건 (Constraint Qualification)
- **실습**: KKT 조건 검증과 제약 최적화 솔버 구현

### Day 24: 제약 최적화 문제 해결 ✅
**핵심 개념**: 실용적 제약 최적화 방법들
- 페널티 방법과 배리어 방법
- 증강 라그랑주 방법
- 순차 이차계획법 (SQP)
- **실습**: 다양한 최적화 방법 비교와 수렴성 분석

### Day 25: SVM의 수학적 배경 ✅
**핵심 개념**: 머신러닝과 최적화의 만남
- 서포트 벡터 머신의 수학적 공식화
- 소프트 마진과 커널 트릭
- SMO 알고리즘과 쌍대 문제
- **실습**: SVM 분류기 완전 구현과 커널 최적화

### Day 26: 이차계획법 (Quadratic Programming) ✅
**핵심 개념**: QP 문제의 이론과 알고리즘
- 볼록 이차계획법의 최적성 조건
- 활성 집합 방법과 내부점 방법
- 포트폴리오 최적화와 SVM의 QP 연결
- **실습**: QP 솔버 구현과 대규모 문제 해결

### Day 27: 제약 최적화 고급 알고리즘 ✅
**핵심 개념**: 현대적 대규모 최적화 기법
- ADMM (Alternating Direction Method of Multipliers)
- 분산 최적화와 온라인 최적화
- 강건 최적화와 다목적 최적화
- **실습**: 고급 알고리즘들의 완전 구현

### Day 28: Week 4 종합 프로젝트 ✅
**핵심 개념**: 통합 최적화 시스템 구축
- 스마트 포트폴리오 관리 플랫폼
- SVM 기반 머신러닝 분류 시스템
- 실시간 최적화 엔진
- **프로젝트**: 모든 개념을 통합한 산업급 최적화 시스템

## 🗂️ 폴더 구조

```
week4_constrained_optimization/
├── day22_lagrange_multipliers/           # 라그랑주 승수법
│   ├── day22_theory_lagrange_multipliers.md
│   └── day22_lagrange_multipliers.py
├── day23_kkt_conditions/                 # KKT 조건
│   ├── day23_theory_kkt_conditions.md
│   └── day23_kkt_conditions.py
├── day24_constrained_optimization_methods/  # 제약 최적화 방법
│   ├── day24_theory_constrained_optimization_methods.md
│   └── day24_constrained_optimization_methods.py
├── day25_svm_mathematical_background/    # SVM 수학적 배경
│   ├── day25_theory_svm_mathematical_background.md
│   └── day25_svm_mathematical_background.py
├── day26_quadratic_programming/          # 이차계획법
│   ├── day26_theory_quadratic_programming.md
│   └── day26_quadratic_programming.py
├── day27_advanced_optimization_algorithms/  # 고급 최적화 알고리즘
│   ├── day27_theory_advanced_optimization_algorithms.md
│   └── day27_advanced_optimization_algorithms.py
├── day28_comprehensive_project/          # 종합 프로젝트
│   ├── day28_theory_comprehensive_project.md
│   └── day28_comprehensive_project.py
└── README.md                            # 이 파일
```

## 🎯 핵심 성취

### 이론적 성취 ✅
- **라그랑주 승수법**의 기하학적 직관과 수학적 엄밀성 완전 이해
- **KKT 조건**의 유도 과정과 최적성 조건으로서의 의미 파악
- **이차계획법**의 알고리즘과 수렴성 이론 습득
- **SVM**의 최적화 이론적 기초와 커널 방법 이해

### 실용적 성취 ✅
- **포트폴리오 최적화** 시스템 (Markowitz, 강건, 리스크 패리티)
- **SVM 분류기** 완전 구현 (SMO 알고리즘 포함)
- **실시간 최적화 엔진** (온라인 학습, 스트리밍 처리)
- **다목적 최적화** 시스템 (NSGA-II, 파레토 프론티어)

### 고급 알고리즘 구현 ✅
- **ADMM** - 분해 가능한 볼록 최적화
- **분산 최적화** - 합의 기반 알고리즘과 연합 학습
- **온라인 최적화** - OGD, AdaGrad, Multi-Armed Bandit
- **메타휴리스틱** - PSO, SA, DE 알고리즘

## 🚀 실제 응용 사례

### 1. 금융 최적화
- **포트폴리오 최적화**: 위험 조정 수익률 최대화
- **리스크 관리**: VaR, CVaR 제약 하에서 최적화
- **거래 비용 최적화**: 실행 비용을 고려한 리밸런싱

### 2. 머신러닝 최적화
- **SVM 분류**: 대규모 데이터셋에서 빠른 훈련
- **하이퍼파라미터 튜닝**: 베이지안 최적화와 그리드 검색
- **온라인 학습**: 스트리밍 데이터에서 실시간 학습

### 3. 운영 최적화
- **공급망 최적화**: 비용, 시간, 품질의 다목적 최적화
- **에너지 최적화**: 발전 비용과 환경 영향의 균형
- **교통 최적화**: 경로 최적화와 교통 흐름 제어

## 📊 성능 지표

### 최적화 품질
- **수렴 속도**: 목표 정확도까지의 반복 횟수
- **해의 품질**: 전역 최적해 대비 상대 오차
- **제약 만족도**: 제약 조건 위반 정도
- **안정성**: 초기값과 매개변수 변화에 대한 민감도

### 계산 효율성
- **시간 복잡도**: 문제 크기 대비 계산 시간
- **메모리 사용량**: 대규모 문제에서 메모리 효율성
- **병렬화 효과**: 다중 처리 환경에서의 속도 향상
- **실시간 성능**: 온라인 최적화에서 응답 시간

## 🔗 다음 단계 연결

Week 4 완료 후, 다음 학습 경로로 연결됩니다:

### Week 5: 정보 이론 (Information Theory)
- 엔트로피와 상호 정보량
- 최대 엔트로피 원리와 최적화
- 정보 기하학과 자연 그래디언트

### 고급 최적화 주제
- **확률적 최적화**: 몬테카를로 방법과 확률적 근사
- **게임 이론적 최적화**: 내시 균형과 메커니즘 디자인
- **양자 최적화**: 양자 어닐링과 QAOA

## 📚 권장 참고 자료

### 핵심 교재
1. **Nocedal & Wright**: "Numerical Optimization" - 최적화 알고리즘의 바이블
2. **Boyd & Vandenberghe**: "Convex Optimization" - 볼록 최적화 이론
3. **Bertsekas**: "Nonlinear Programming" - 비선형 프로그래밍 심화

### 전문 서적
4. **Vapnik**: "Statistical Learning Theory" - SVM의 이론적 기초
5. **Deb**: "Multi-Objective Optimization" - 다목적 최적화 전문서
6. **Ben-Tal & Nemirovski**: "Robust Optimization" - 강건 최적화

### 실용 자료
7. **SciPy Optimize**: Python 최적화 라이브러리 문서
8. **CVXPY**: 볼록 최적화 모델링 도구
9. **OR-Tools**: Google의 최적화 도구 모음

## 🎉 Week 4 완료 성취

Week 4를 완료하면 다음과 같은 역량을 갖추게 됩니다:

- ✅ **제약 최적화 전문가**: 이론부터 실제 구현까지 완전 습득
- ✅ **산업 문제 해결자**: 실제 최적화 문제를 체계적으로 해결
- ✅ **알고리즘 개발자**: 고급 최적화 알고리즘 설계와 구현
- ✅ **시스템 아키텍트**: 대규모 최적화 시스템 설계와 운영

이제 제약 최적화의 모든 측면을 마스터하여 실제 산업 문제를 해결할 수 있는 완전한 역량을 갖추었습니다!

---

*"제약이 있는 곳에 창의가 있고, 최적화가 있는 곳에 혁신이 있다."*