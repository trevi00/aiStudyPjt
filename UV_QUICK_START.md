# UV 빠른 시작 가이드

## 🚀 UV란?
- Rust로 작성된 **매우 빠른** Python 패키지 관리자
- pip보다 **10-100배 빠른** 설치 속도
- **SSL 문제 없음**, **의존성 충돌 자동 해결**
- **conda 대신 사용 가능**

## ⚡ 빠른 설치 및 설정

### 1단계: UV 설치
```bash
# Windows PowerShell (관리자 권한 필요 없음)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 또는 기존 pip 사용
pip install uv

# 설치 확인
uv --version
```

### 2단계: AI 학습 환경 구축
```bash
# 프로젝트 폴더로 이동
cd C:\Users\user\aiStudyPjt

# Python 3.11 설치 (자동)
uv python install 3.11

# 가상환경 생성
uv venv aiStudy --python 3.11

# 가상환경 활성화
aiStudy\Scripts\activate
```

### 3단계: 기본 패키지 설치 (30초 이내 완료!)
```bash
# Phase 1: 기초 패키지 (매우 빠름!)
uv pip install numpy pandas matplotlib seaborn jupyter opencv-python scikit-learn plotly

# 설치 확인
python -c "import numpy, pandas, matplotlib; print('✅ 기본 패키지 설치 완료!')"
```

## 🔥 UV 사용법

### 기본 명령어
```bash
# 패키지 설치 (pip보다 훨씬 빠름)
uv pip install package-name

# 여러 패키지 동시 설치
uv pip install numpy pandas matplotlib

# requirements.txt 설치
uv pip install -r requirements.txt

# 패키지 업그레이드
uv pip install --upgrade package-name

# 설치된 패키지 목록
uv pip list

# 패키지 제거
uv pip uninstall package-name
```

### 가상환경 관리
```bash
# 새 가상환경 생성
uv venv project-name

# Python 버전 지정하여 생성
uv venv project-name --python 3.11

# 가상환경 활성화
project-name\Scripts\activate  # Windows
source project-name/bin/activate  # Linux/Mac

# 가상환경 비활성화
deactivate
```

## 📦 프로젝트별 패키지 설치 가이드

### 차량 번호판 인식 프로젝트
```bash
uv pip install opencv-python pytesseract Pillow numpy matplotlib torch torchvision
```

### 챗봇 프로젝트
```bash
uv pip install transformers tokenizers datasets torch accelerate sentencepiece
```

### 뉴스-주가 예측 프로젝트
```bash
uv pip install yfinance beautifulsoup4 requests pandas scikit-learn tensorflow plotly
```

### 생성형 AI 프로젝트
```bash
uv pip install transformers torch accelerate peft bitsandbytes datasets
```

## 🛠️ 고급 활용

### pyproject.toml 사용 (권장)
```toml
# pyproject.toml 파일 생성
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "ai-study-project"
version = "0.1.0"
dependencies = [
    "numpy>=1.24.0",
    "pandas>=2.0.0",
    "matplotlib>=3.7.0",
    "torch>=2.0.0",
]

[project.optional-dependencies]
dev = [
    "jupyter",
    "pytest",
    "black",
]
```

```bash
# pyproject.toml로 설치
uv pip install -e .

# 개발 의존성 포함 설치
uv pip install -e ".[dev]"
```

### 프로젝트 초기화
```bash
# 새 프로젝트 시작
mkdir my-ai-project
cd my-ai-project
uv init
uv add numpy pandas torch
```

## 🚨 문제 해결

### 일반적인 문제들
```bash
# 캐시 클리어
uv cache clean

# 가상환경 재생성
rm -rf aiStudy  # Linux/Mac
rmdir /s aiStudy  # Windows
uv venv aiStudy --python 3.11

# 의존성 충돌 해결
uv pip install --force-reinstall package-name
```

### SSL 문제 (거의 없음)
```bash
# UV는 기본적으로 SSL 문제가 없지만, 만약 발생한다면
uv pip install --trusted-host pypi.org --trusted-host pypi.python.org package-name
```

## ⚡ 성능 비교

| 도구 | numpy+pandas+matplotlib 설치 시간 |
|------|-----------------------------------|
| pip | ~45초 |
| conda | ~3분 |
| **uv** | **~8초** |

## 🎯 다음 단계

환경이 구축되었다면:
1. `python -c "import torch; print(torch.__version__)"` 실행해서 확인
2. `jupyter lab` 실행해서 노트북 환경 테스트
3. Week 1 Python 기초 학습 시작!

**UV로 빠르고 안정적인 AI 학습 환경을 만들어보세요!**