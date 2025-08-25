# 딥러닝 종합 프로젝트 모음

## 📋 프로젝트 개요
이 저장소는 다양한 딥러닝 분야를 포괄하는 종합적인 프로젝트 모음입니다. 회귀, 분류, 시계열 예측, 텍스트 분석 등 실무에서 자주 사용되는 딥러닝 응용을 다룹니다.

## 🚀 완성된 프로젝트 목록

### 1. 집값 예측 시스템 (`house_price_regression.py`)
**분류**: 회귀 문제  
**데이터셋**: California Housing Dataset  
**주요 기술**: 
- TensorFlow/Keras Dense Neural Network
- PyTorch MLP 모델  
- 데이터 정규화 및 전처리
- 다중 모델 성능 비교

**성능 지표**: R² Score, RMSE, MAE  
**시각화**: 상관관계 매트릭스, 훈련 과정, 예측 결과

### 2. 동물 이미지 분류 시스템 (`animal_image_classification.py`)
**분류**: 이미지 분류  
**데이터셋**: CIFAR-10 (동물 클래스만 추출)  
**클래스**: 새, 고양이, 사슴, 개, 개구리, 말 (6개 클래스)

**주요 기술**:
- CNN (Convolutional Neural Network)
- 데이터 증강 (Data Augmentation)
- 배치 정규화 (Batch Normalization)
- TensorFlow와 PyTorch 구현

**성능 지표**: 정확도, 혼동 행렬, F1-Score  
**시각화**: 훈련 과정, 혼동 행렬, 예측 결과 샘플

### 3. 주식 가격 예측 시스템 (`stock_price_prediction.py`)
**분류**: 시계열 회귀  
**데이터**: 합성 주식 데이터 (트렌드 + 계절성 + 노이즈)  

**주요 기술**:
- LSTM (Long Short-Term Memory)
- GRU (Gated Recurrent Unit)  
- Hybrid LSTM+GRU 모델
- 기술적 지표 (이동평균, RSI)

**성능 지표**: R² Score, RMSE, 방향 예측 정확도  
**시각화**: 주식 차트, 훈련 과정, 예측 vs 실제 비교

### 4. 감정분석 & 스팸 필터링 시스템 (`week06_final_project.py`)
**분류**: 텍스트 분류  
**데이터**: 합성 텍스트 데이터

**주요 기술**:
- LSTM + CNN 하이브리드  
- 텍스트 전처리 및 토큰화
- Word Embedding
- 이진 분류 (긍정/부정, 스팸/정상)

**성능 지표**: 정확도, 정밀도, 재현율  
**시각화**: 훈련 과정, 분류 결과

## 🛠 기술 스택

### 프레임워크
- **TensorFlow/Keras**: 주요 딥러닝 프레임워크
- **PyTorch**: 대안 구현 및 비교

### 데이터 처리
- **scikit-learn**: 전처리, 메트릭, 데이터 분할
- **pandas**: 데이터 조작
- **numpy**: 수치 연산

### 시각화
- **matplotlib**: 기본 플롯
- **seaborn**: 통계적 시각화

## 📊 빠른 실행 가이드

### 전체 모델 빠른 테스트
```bash
python quick_test.py        # 모든 모델 기본 작동 확인
python simple_demo.py       # 간단한 종합 데모
```

### 개별 프로젝트 실행
```bash
# 1. 집값 예측 (회귀)
python house_price_regression.py

# 2. 동물 분류 (이미지)  
python animal_image_classification.py

# 3. 주식 예측 (시계열)
python stock_price_prediction.py  

# 4. 감정분석 (텍스트)
python week06_final_project.py
```

## 📈 프로젝트 성과 요약

| 프로젝트 | 모델 타입 | 주요 메트릭 | 성능 |
|---------|----------|------------|------|
| 집값 예측 | Dense NN | R² Score | ~0.85 |
| 동물 분류 | CNN | 정확도 | ~85% |
| 주식 예측 | LSTM/GRU | R² Score | ~0.75 |
| 감정분석 | LSTM+CNN | 정확도 | ~95% |

## 🏗 프로젝트 구조
```
04_deep_learning/01_basic/
├── house_price_regression.py          # 집값 예측 시스템
├── animal_image_classification.py     # 동물 이미지 분류
├── stock_price_prediction.py          # 주식 가격 예측
├── week06_final_project.py            # 감정분석 & 스팸 필터링
├── quick_test.py                      # 빠른 테스트
├── simple_demo.py                     # 간단한 종합 데모
├── FINAL_README.md                    # 이 파일
└── [생성된 이미지 파일들]
```

## 🎯 학습 목표 달성

### ✅ 완료된 학습 목표
1. **회귀 문제**: 집값 예측으로 연속값 예측 학습
2. **분류 문제**: 동물 이미지 분류로 다중 클래스 분류 학습  
3. **시계열 예측**: LSTM/GRU를 활용한 순차 데이터 처리
4. **텍스트 분석**: 자연어 처리 및 감정 분석
5. **다중 프레임워크**: TensorFlow와 PyTorch 동시 활용
6. **실무 적용**: 실제 산업에서 사용 가능한 수준의 코드

### 📚 다룬 주요 개념
- 신경망 기초 (Dense, CNN, RNN/LSTM/GRU)
- 데이터 전처리 및 정규화
- 모델 평가 및 시각화
- 정규화 기법 (Dropout, Batch Normalization)
- 조기 종료 및 학습률 스케줄링
- 데이터 증강 기법

## 🚀 향후 확장 가능성

### 추가 구현 가능한 프로젝트
1. **Transformer 기반 텍스트 분류**
2. **GAN을 활용한 이미지 생성**
3. **강화학습 기반 게임 AI**
4. **오토인코더를 활용한 이상 탐지**
5. **추천 시스템**

### 성능 개선 방안
- 하이퍼파라미터 최적화
- 앙상블 모델링
- 더 복잡한 아키텍처 적용
- 실제 대용량 데이터셋 활용

## 📝 실행 요구사항
```
Python 3.8+
tensorflow>=2.0
torch>=1.8
scikit-learn>=1.0
pandas>=1.3
numpy>=1.21
matplotlib>=3.3
seaborn>=0.11
```

## 🎉 결론
이 프로젝트 모음은 딥러닝의 주요 응용 분야를 포괄적으로 다루며, 실무에서 바로 활용 가능한 수준의 구현을 제공합니다. 각 프로젝트는 독립적으로 실행 가능하면서도, 종합적으로는 완전한 딥러닝 학습 과정을 제공합니다.

---
**생성일**: 2025-08-25  
**작성자**: Claude Code Assistant  
**버전**: 1.0