# 딥러닝 응용 과정

## 📖 학습 목표
최신 딥러닝 기법을 활용하여 복잡한 컴퓨터 비전과 NLP 문제를 해결할 수 있습니다.

## 📚 커리큘럼 (총 10주)

### 1주차: 객체 탐지 - YOLO
**학습 내용:**
- 객체 탐지 vs 분류
- YOLO v1-v8 진화 과정
- 앵커 박스와 바운딩 박스 회귀
- mAP 평가 지표

**실습 과제:**
- COCO 데이터셋 객체 탐지
- 커스텀 객체 탐지기 훈련
- 실시간 웹캠 객체 탐지

### 2주차: 객체 탐지 - R-CNN 계열
**학습 내용:**
- R-CNN, Fast R-CNN, Faster R-CNN
- Region Proposal Network (RPN)
- Feature Pyramid Networks (FPN)
- Mask R-CNN과 인스턴스 분할

**실습 과제:**
- Faster R-CNN 구현
- 인스턴스 분할 프로젝트
- 객체 탐지 모델 성능 비교

### 3주차: 이미지 분할
**학습 내용:**
- 의미론적 분할 vs 인스턴스 분할
- U-Net과 인코더-디코더 구조
- DeepLab과 Atrous Convolution
- 분할 손실함수 (Dice, IoU)

**실습 과제:**
- 의료 이미지 분할
- 자율주행 도로 분할
- 항공 이미지 건물 추출

### 4주차: 생성 적대 신경망 (GAN)
**학습 내용:**
- GAN의 원리와 게임 이론
- DCGAN과 안정적 훈련
- 조건부 GAN (cGAN)
- 모드 붕괴와 해결책

**실습 과제:**
- 얼굴 생성 GAN
- 스타일 전이 GAN
- 데이터 증강을 위한 GAN

### 5주차: 고급 생성 모델
**학습 내용:**
- Variational Autoencoder (VAE)
- StyleGAN과 잠재 공간 조작
- CycleGAN과 도메인 변환
- Diffusion Models 기초

**실습 과제:**
- VAE로 차원 축소와 생성
- 이미지 스타일 변환
- 텍스트-이미지 생성

### 6주차: 트랜스포머 기초
**학습 내용:**
- 어텐션 메커니즘 심화
- 트랜스포머 아키텍처
- 위치 인코딩
- BERT와 GPT 비교

**실습 과제:**
- 기계 번역 트랜스포머
- BERT 파인튜닝
- 텍스트 분류와 NER

### 7주차: Vision Transformer
**학습 내용:**
- ViT (Vision Transformer)
- 패치 임베딩과 위치 인코딩
- 하이브리드 아키텍처
- DETR과 객체 탐지

**실습 과제:**
- ViT 이미지 분류
- 사전 훈련된 ViT 활용
- CNN vs Transformer 비교

### 8주차: 강화 학습 기초
**학습 내용:**
- MDP와 벨만 방정식
- Q-Learning과 DQN
- Policy Gradient 방법
- Actor-Critic 알고리즘

**실습 과제:**
- Atari 게임 에이전트
- 카트폴 균형 제어
- 강화 학습 시각화

### 9주차: 멀티모달 학습
**학습 내용:**
- 이미지-텍스트 임베딩
- CLIP과 대조 학습
- 비전-언어 사전 훈련
- 멀티모달 퓨전 기법

**실습 과제:**
- 이미지 검색 시스템
- 비주얼 질의응답
- 멀티모달 감정 분석

### 10주차: 신경망 아키텍처 탐색 (NAS)
**학습 내용:**
- AutoML과 NAS
- 미분 가능한 NAS
- 효율적인 탐색 전략
- 하드웨어 인식 NAS

**실습 과제:**
- 간단한 NAS 구현
- 모바일 최적화 아키텍처
- 탐색 공간 설계

## 📋 최종 프로젝트 (선택)
1. **컴퓨터 비전**: 실시간 객체 추적 시스템
2. **자연어 처리**: 대화형 AI 어시스턴트
3. **생성 모델**: 창작 AI (이미지/텍스트/음악)
4. **강화 학습**: 게임 AI 또는 로봇 제어
5. **멀티모달**: 통합 AI 플랫폼

## 📖 필수 문헌
- Attention Is All You Need (Transformer 논문)
- YOLO: Real-Time Object Detection
- U-Net: Convolutional Networks for Biomedical Image Segmentation
- Generative Adversarial Networks (GAN 논문)