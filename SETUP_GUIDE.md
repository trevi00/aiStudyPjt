# AI 학습 환경 구축 가이드

## 🖥️ 시스템 요구사항

### 최소 사양
- **RAM**: 8GB 이상 (16GB 권장)
- **저장공간**: 50GB 이상 여유 공간
- **GPU**: 선택사항 (CUDA 지원 GPU가 있으면 훨씬 빠름)

### 권장 사양
- **RAM**: 16GB 이상
- **GPU**: RTX 3060 이상 또는 Google Colab Pro 사용
- **SSD**: 빠른 데이터 처리를 위해 권장

## 🚀 UV를 이용한 Python 환경 설정 (권장)

### 1. UV 설치
```bash
# Windows PowerShell에서 UV 설치
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 또는 pip를 통한 설치
pip install uv

# 설치 확인
uv --version
```

### 2. Python과 가상환경 설정
```bash
# UV로 Python 3.11 설치 및 가상환경 생성 (한 번에!)
uv python install 3.11
uv venv aiStudy --python 3.11

# 가상환경 활성화
# Windows
aiStudy\Scripts\activate

# Linux/Mac
source aiStudy/bin/activate
```

### 3. 대안: 기존 Python 사용
```bash
# 기존 Python이 있다면
python --version

# UV로 가상환경만 생성
uv venv aiStudy
aiStudy\Scripts\activate  # Windows
```

## 📦 UV를 이용한 빠른 패키지 설치

### Phase 1: 기초 패키지 (매우 빠름!)
```bash
# 기본 데이터 과학 패키지
uv pip install numpy pandas matplotlib seaborn jupyter

# 이미지 처리
uv pip install opencv-python Pillow

# 기본 머신러닝
uv pip install scikit-learn

# 시각화 고급
uv pip install plotly
```

### Phase 2: 딥러닝 패키지
```bash
# PyTorch (CPU 버전)
uv pip install torch torchvision torchaudio

# 또는 GPU 버전 (CUDA 12.1 - 최신)
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# TensorFlow
uv pip install tensorflow

# 자연어 처리
uv pip install transformers tokenizers
uv pip install nltk spacy
python -m spacy download ko_core_news_sm
```

### Phase 3: 특화 패키지
```bash
# OCR
uv pip install pytesseract
# Tesseract 별도 설치 필요: https://github.com/UB-Mannheim/tesseract/wiki

# 웹 크롤링
uv pip install beautifulsoup4 requests selenium

# 시계열 분석
uv pip install yfinance prophet

# 웹 프레임워크
uv pip install fastapi uvicorn streamlit

# LoRA 튜닝
uv pip install peft accelerate bitsandbytes
```

### 💡 UV의 장점
- **10-100배 빠른 설치 속도**
- **자동 의존성 해결**
- **SSL 문제 없음**
- **일관된 환경 구축**

## 🛠️ 개발 도구 설정

### 1. Visual Studio Code
```bash
# 필수 확장 프로그램
- Python
- Jupyter
- GitLens
- Korean Language Pack
```

### 2. Jupyter Lab 설정
```bash
# Jupyter Lab 설치 및 설정
uv pip install jupyterlab
jupyter lab --generate-config

# 유용한 확장 프로그램
uv pip install jupyterlab-git
```

### 3. Git 설정
```bash
# Git 설치 확인
git --version

# 사용자 정보 설정
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

## 🐳 Docker 환경 (선택사항)

### Dockerfile
```dockerfile
FROM python:3.9-slim

# 시스템 패키지 설치
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-kor \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Python 패키지 설치
COPY requirements.txt .
RUN pip install uv && uv pip install -r requirements.txt

WORKDIR /app
EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--allow-root", "--no-browser"]
```

### Docker Compose
```yaml
version: '3.8'
services:
  ai-study:
    build: .
    ports:
      - "8888:8888"
    volumes:
      - ./aiStudyPjt:/app
    environment:
      - JUPYTER_ENABLE_LAB=yes
```

## ☁️ 클라우드 환경 옵션

### 1. Google Colab (무료/유료)
```python
# Colab에서 UV 설치 및 패키지 설치
!pip install uv
!uv pip install package-name

# 구글 드라이브 연동
from google.colab import drive
drive.mount('/content/drive')
```

### 2. Kaggle Kernels (무료)
- 주당 30시간 GPU 사용 가능
- 대부분 패키지 사전 설치
- 데이터셋 접근 용이

### 3. AWS SageMaker (유료)
- 프로덕션 환경에 적합
- 스케일링 용이
- MLOps 기능 풍부

## 📁 프로젝트 구조 생성

```bash
# 프로젝트 구조 생성
cd aiStudyPjt
mkdir -p {phase1_basics,phase2_projects,phase3_final}
mkdir -p phase2_projects/{01_license_plate,02_chatbot,03_news_stock,04_generative_ai}
mkdir -p phase3_final/{slm_tuning,web_backend,web_frontend,deployment}

# 각 프로젝트별 기본 구조
for project in phase2_projects/*; do
    mkdir -p $project/{data,notebooks,src,tests,docs}
    touch $project/README.md
    touch $project/requirements.txt
done
```

## 🔧 환경 테스트

### 테스트 스크립트 생성
```python
# test_environment.py
import sys
print(f"Python 버전: {sys.version}")

# 주요 패키지 테스트
packages = [
    'numpy', 'pandas', 'matplotlib', 'cv2', 
    'sklearn', 'torch', 'tensorflow', 'transformers'
]

for package in packages:
    try:
        __import__(package)
        print(f"✅ {package} 설치됨")
    except ImportError:
        print(f"❌ {package} 설치 필요")

# GPU 테스트
import torch
if torch.cuda.is_available():
    print(f"✅ CUDA GPU 사용 가능: {torch.cuda.get_device_name()}")
else:
    print("⚠️ CPU만 사용 가능 (GPU 없음)")
```

### 실행
```bash
python test_environment.py
```

## 📚 학습 자료 준비

### 1. 데이터셋 다운로드 폴더
```bash
mkdir -p aiStudyPjt/datasets/{license_plates,chatbot_data,news_data,stock_data}
```

### 2. 모델 저장 폴더
```bash
mkdir -p aiStudyPjt/models/{trained,pretrained}
```

### 3. 유용한 Jupyter 설정
```python
# ~/.jupyter/jupyter_notebook_config.py에 추가
c.NotebookApp.notebook_dir = 'C:/Users/user/aiStudyPjt'
c.NotebookApp.open_browser = True
```

## 🚀 다음 단계

환경 설정이 완료되면 **Phase 1: Python 기초**부터 시작합니다!

첫 번째 학습 주제를 시작할까요?