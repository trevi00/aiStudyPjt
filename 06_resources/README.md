# 학습 자료와 참고 문헌

AI/ML 학습에 필요한 책, 논문, 온라인 강의, 도구 등을 정리했습니다.

## 📚 필수 도서

### 수학 기초
- **Linear Algebra Done Right** - Sheldon Axler
- **Calculus** - Michael Spivak  
- **Introduction to Statistical Learning** - James, Witten, Hastie, Tibshirani
- **The Elements of Statistical Learning** - Hastie, Tibshirani, Friedman

### 머신러닝
- **Pattern Recognition and Machine Learning** - Christopher Bishop
- **Machine Learning: A Probabilistic Perspective** - Kevin Murphy
- **Hands-On Machine Learning** - Aurélien Géron
- **The Hundred-Page Machine Learning Book** - Andriy Burkov

### 딥러닝
- **Deep Learning** - Ian Goodfellow, Yoshua Bengio, Aaron Courville
- **Neural Networks and Deep Learning** - Michael Nielsen
- **Deep Learning with Python** - François Chollet
- **Dive into Deep Learning** - Aston Zhang et al.

### 프로그래밍
- **Effective Python** - Brett Slatkin
- **Python for Data Analysis** - Wes McKinney
- **Learning SQL** - Alan Beaulieu
- **The Linux Command Line** - William Shotts

## 🎓 온라인 강의

### 기초 과정
- **Machine Learning (Stanford CS229)** - Andrew Ng
- **Deep Learning Specialization (Coursera)** - Andrew Ng
- **CS231n: CNN for Visual Recognition** - Stanford
- **CS224n: Natural Language Processing** - Stanford

### 고급 과정
- **CS294: Deep Reinforcement Learning** - UC Berkeley
- **MIT 6.034 Artificial Intelligence**
- **Fast.ai Practical Deep Learning for Coders**
- **Full Stack Deep Learning**

### 수학 강의
- **3Blue1Brown - Linear Algebra**
- **Khan Academy - Statistics and Probability**
- **MIT 18.06 Linear Algebra** - Gilbert Strang
- **Computational Linear Algebra** - Fast.ai

## 📰 주요 학회와 저널

### 최고 티어 학회
- **NeurIPS** - Neural Information Processing Systems
- **ICML** - International Conference on Machine Learning
- **ICLR** - International Conference on Learning Representations
- **AAAI** - Association for the Advancement of Artificial Intelligence

### 분야별 학회
- **ICCV/CVPR** - Computer Vision
- **ACL/EMNLP** - Natural Language Processing
- **KDD** - Knowledge Discovery and Data Mining
- **SIGMOD** - Database Systems

### 주요 저널
- **Journal of Machine Learning Research (JMLR)**
- **Machine Learning**
- **Artificial Intelligence**
- **IEEE TPAMI**

## 🛠️ 개발 도구와 프레임워크

### Python 생태계
```bash
# 데이터 과학 기본
pip install numpy pandas matplotlib seaborn jupyter

# 머신러닝
pip install scikit-learn xgboost lightgbm

# 딥러닝
pip install tensorflow pytorch torchvision

# 자연어 처리
pip install transformers spacy nltk

# 컴퓨터 비전
pip install opencv-python pillow albumentations
```

### 클라우드 플랫폼
- **Google Colab**: 무료 GPU 환경
- **Kaggle Kernels**: 데이터 과학 특화
- **AWS SageMaker**: 엔터프라이즈 ML
- **Azure ML**: Microsoft 생태계

### 실험 관리
- **MLflow**: 실험 추적과 모델 관리
- **Weights & Biases**: 시각화와 협업
- **Neptune**: 고급 실험 관리
- **TensorBoard**: TensorFlow 전용

## 📊 데이터셋과 벤치마크

### 기본 데이터셋
- **MNIST**: 손글씨 숫자
- **CIFAR-10/100**: 자연 이미지 분류
- **ImageNet**: 대규모 이미지 분류
- **IMDB**: 영화 리뷰 감정 분석

### 고급 데이터셋
- **MS COCO**: 객체 탐지와 분할
- **Open Images**: 구글 대규모 이미지
- **Common Crawl**: 웹 텍스트 데이터
- **OpenAI Gym**: 강화학습 환경

### 데이터 플랫폼
- **Kaggle**: 경진대회와 데이터셋
- **Papers With Code**: 논문과 벤치마크
- **Hugging Face Datasets**: NLP 데이터
- **Roboflow**: 컴퓨터 비전 데이터

## 🌐 커뮤니티와 블로그

### 기술 블로그
- **Distill**: 머신러닝 시각화
- **OpenAI Blog**: 최신 연구 동향
- **Google AI Blog**: 구글 연구진
- **Facebook AI Research**: 메타 연구

### 포럼과 커뮤니티
- **Reddit r/MachineLearning**: 논문 토론
- **Stack Overflow**: 기술적 질문
- **GitHub**: 오픈소스 프로젝트
- **Discord AI/ML**: 실시간 채팅

### 뉴스레터
- **The Batch** - Andrew Ng
- **AI Research** - Nathan Lambert  
- **Import AI** - Jack Clark
- **MLOps Weekly**

## 🔧 개발 환경 설정

### 로컬 환경
```bash
# Anaconda 설치
conda create -n aienv python=3.9
conda activate aienv

# 주요 패키지 설치
conda install pytorch torchvision torchaudio -c pytorch
conda install tensorflow scikit-learn pandas numpy matplotlib

# Jupyter 설정
conda install jupyter jupyterlab
jupyter lab --generate-config
```

### Docker 환경
```dockerfile
FROM python:3.9-slim

RUN pip install torch tensorflow scikit-learn \
    pandas numpy matplotlib jupyter

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--allow-root"]
```

### VS Code 확장
- Python
- Jupyter
- GitLens
- Docker
- Remote Development

## 📝 논문 읽기 가이드

### 효율적인 논문 읽기
1. **제목과 초록**: 핵심 아이디어 파악
2. **Introduction**: 문제 정의와 동기
3. **Related Work**: 기존 연구와의 차이점
4. **Methodology**: 제안 방법의 핵심
5. **Experiments**: 성능과 비교 결과
6. **Conclusion**: 한계점과 향후 연구

### 논문 관리 도구
- **Zotero**: 무료 참고문헌 관리
- **Mendeley**: 소셜 기능 포함
- **Notion**: 개인 논문 데이터베이스
- **Obsidian**: 연결된 지식 관리

## 🎯 학습 로드맵 추천

### 입문자 (0-6개월)
1. Python 기초 → Pandas/NumPy
2. 기본 통계 → 선형회귀
3. Scikit-learn → 첫 번째 프로젝트
4. SQL 기초 → 데이터 처리

### 초급자 (6개월-1년)
1. 딥러닝 기초 → TensorFlow/PyTorch
2. CNN → 이미지 분류 프로젝트
3. RNN → 시계열/텍스트 프로젝트
4. Git/Linux → 개발 환경

### 중급자 (1-2년)
1. 고급 딥러닝 → Transformer
2. MLOps → 모델 배포
3. 클라우드 → AWS/GCP
4. 오픈소스 기여

### 고급자 (2년+)
1. 최신 논문 → 연구 동향
2. 특화 분야 → 전문성 개발
3. 컨퍼런스 발표 → 지식 공유
4. 멘토링 → 커뮤니티 기여