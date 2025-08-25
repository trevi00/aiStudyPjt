# 개인 맞춤형 AI 학습 로드맵

## 🎯 최종 목표
**AI 웹개발 어시스턴트**: LoRA 튜닝된 SLM + LLM으로 Spring Boot + React 개발을 돕는 AI 에이전트

## 📅 학습 일정 (총 6개월)

### Phase 1: 기초 다지기 (4주)
**목표**: Python 기초 + 수학 기초 + 환경 설정

**주차별 계획:**
- **1주차**: Python 기초 문법, Jupyter Notebook 환경 구축
- **2주차**: NumPy, Pandas 데이터 처리 기초
- **3주차**: Matplotlib, OpenCV 기초 이미지 처리
- **4주차**: 기본 수학 (선형대수, 확률통계 기초)

### Phase 2: 프로젝트 기반 학습 (16주)

#### 프로젝트 1: 차량 번호판 인식 시스템 (4주)
**기술 스택**: OpenCV, Tesseract, CNN
```
Week 1: 이미지 전처리와 번호판 영역 검출
Week 2: OCR과 텍스트 추출
Week 3: CNN 기반 개선 모델
Week 4: 동영상 처리와 실시간 인식
```

#### 프로젝트 2: FAQ 챗봇 구축 (4주)  
**기술 스택**: NLTK, Scikit-learn, KoBERT
```
Week 1: 텍스트 전처리와 토큰화
Week 2: 의도 분류 모델 구축
Week 3: KoBERT 파인튜닝
Week 4: 간단한 웹 인터페이스 구현
```

#### 프로젝트 3: 뉴스-주가 예측 시스템 (4주)
**기술 스택**: BeautifulSoup, LSTM, 감성분석
```
Week 1: 뉴스 크롤링과 주가 데이터 수집
Week 2: 텍스트 감성분석 모델
Week 3: LSTM/GRU 시계열 예측
Week 4: 통합 예측 시스템과 시각화
```

#### 프로젝트 4: 생성형 AI 프로젝트들 (4주)
**기술 스택**: HuggingFace, Llama, Diffusion Models
```
Week 1: Llama 기반 챗봇 구축
Week 2: 코드 생성 AI 실습
Week 3: 가상 캐릭터 생성 기초
Week 4: 통합 생성형 AI 플랫폼
```

### Phase 3: 최종 프로젝트 (8주)

#### AI 웹개발 어시스턴트 구축
**기술 스택**: LoRA, Spring Boot, React, FastAPI
```
Week 1-2: LoRA를 활용한 Llama SLM 튜닝
Week 3-4: Spring Boot + React 컨벤션 데이터셋 구축
Week 5-6: LLM + SLM 하이브리드 시스템 구현
Week 7-8: 웹 인터페이스와 배포
```

## 🛠️ 기술 스택 로드맵

### 필수 기초 기술
```python
# Phase 1에서 마스터할 기술들
- Python 기초 문법
- NumPy, Pandas (데이터 처리)
- Matplotlib, Seaborn (시각화)
- OpenCV (이미지 처리)
- 기본 수학 (선형대수, 통계)
```

### 머신러닝/딥러닝
```python
# Phase 2에서 단계적으로 학습
- Scikit-learn (전통적 ML)
- TensorFlow/PyTorch (딥러닝)
- Transformers (NLP)
- LSTM/GRU (시계열)
- CNN (컴퓨터 비전)
```

### 생성형 AI
```python
# Phase 2 후반 ~ Phase 3
- HuggingFace Transformers
- Llama 모델 활용
- LoRA 파인튜닝
- Diffusion Models
```

### 웹 개발
```javascript
// Phase 3에서 집중 학습
- Spring Boot (백엔드)
- React (프론트엔드)  
- FastAPI (AI 서빙)
- Docker (배포)
```

## 📚 주차별 학습 자료

### Phase 1 (기초)
- **도서**: "혼자 공부하는 파이썬", "파이썬 머신러닝 완벽 가이드"
- **강의**: "모두를 위한 딥러닝", "CS231n CNN 강의"
- **실습**: Kaggle Learn 코스

### Phase 2 (프로젝트)
- **GitHub**: 각 프로젝트별 레퍼런스 코드
- **논문**: YOLO, BERT, LSTM 관련 핵심 논문
- **튜토리얼**: HuggingFace 공식 가이드

### Phase 3 (고급)
- **LoRA 논문**: "LoRA: Low-Rank Adaptation of Large Language Models"
- **Spring Boot 가이드**: 공식 문서와 베스트 프랙티스
- **React 심화**: 현대적 React 패턴

## 🎯 마일스톤과 성과 지표

### Phase 1 완료 기준
- [ ] Python으로 간단한 데이터 분석 가능
- [ ] OpenCV로 기본 이미지 처리 가능
- [ ] 머신러닝 기본 개념 이해

### 각 프로젝트 완료 기준
- [ ] **프로젝트 1**: 실시간 번호판 인식 데모
- [ ] **프로젝트 2**: 웹 기반 FAQ 챗봇
- [ ] **프로젝트 3**: 뉴스-주가 예측 대시보드
- [ ] **프로젝트 4**: 다중 기능 생성형 AI 플랫폼

### 최종 프로젝트 완료 기준
- [ ] LoRA 튜닝된 SLM 구축
- [ ] Spring Boot + React 컨벤션 준수
- [ ] 실용적인 코딩 어시스턴트 기능
- [ ] 배포 가능한 웹 애플리케이션

## 🚀 다음 단계: 환경 설정

이제 학습을 시작하기 위한 개발 환경을 구축해보겠습니다!