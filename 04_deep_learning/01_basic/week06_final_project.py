"""
6주차: 실전 프로젝트 - 감정분석 & 스팸 필터링

이 모듈은 지금까지 학습한 모든 딥러닝 기술을 종합하여
실제 텍스트 분류 문제를 해결하는 완전한 시스템을 구현합니다.

주요 내용:
- 감정분석: 영화 리뷰 긍정/부정 분류
- 스팸 필터링: 이메일/SMS 스팸 탐지
- 데이터 전처리와 토큰화
- 임베딩과 순환신경망(RNN/LSTM)
- 웹 인터페이스 배포
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Dict, Optional, Union
import warnings
import re
import pickle
import json
from dataclasses import dataclass
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import time

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# 딥러닝 프레임워크 임포트
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, optimizers, callbacks
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.utils import to_categorical
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset, Dataset
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

# 텍스트 전처리 도구
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import PorterStemmer
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

@dataclass
class ProjectConfig:
    """프로젝트 설정"""
    max_features: int = 10000  # 어휘 크기
    max_length: int = 100      # 최대 시퀀스 길이
    embedding_dim: int = 128   # 임베딩 차원
    batch_size: int = 32
    epochs: int = 10
    validation_split: float = 0.2
    test_size: float = 0.2

class TextPreprocessor:
    """텍스트 전처리 클래스"""
    
    def __init__(self):
        self.tokenizer = None
        self.stemmer = PorterStemmer() if NLTK_AVAILABLE else None
        self.stop_words = set(stopwords.words('english')) if NLTK_AVAILABLE else set()
        
    def clean_text(self, text: str) -> str:
        """텍스트 정제"""
        # 소문자 변환
        text = text.lower()
        
        # 특수문자 제거 (영문자, 숫자, 공백만 유지)
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        
        # 연속된 공백 제거
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_and_stem(self, text: str) -> List[str]:
        """토큰화 및 어간 추출"""
        if not NLTK_AVAILABLE:
            return text.split()
        
        # 토큰화
        tokens = word_tokenize(text)
        
        # 불용어 제거 및 어간 추출
        tokens = [self.stemmer.stem(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 2]
        
        return tokens
    
    def fit_tokenizer(self, texts: List[str], max_features: int = 10000):
        """토크나이저 학습"""
        if TF_AVAILABLE:
            self.tokenizer = Tokenizer(num_words=max_features, oov_token='<OOV>')
            self.tokenizer.fit_on_texts(texts)
        else:
            # 간단한 토크나이저 구현
            word_freq = {}
            for text in texts:
                for word in text.split():
                    word_freq[word] = word_freq.get(word, 0) + 1
            
            # 빈도순으로 정렬하여 어휘 구성
            sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
            self.word_to_index = {'<OOV>': 1}
            for i, (word, _) in enumerate(sorted_words[:max_features-1]):
                self.word_to_index[word] = i + 2
    
    def texts_to_sequences(self, texts: List[str]) -> List[List[int]]:
        """텍스트를 정수 시퀀스로 변환"""
        if TF_AVAILABLE and self.tokenizer:
            return self.tokenizer.texts_to_sequences(texts)
        else:
            sequences = []
            for text in texts:
                sequence = [self.word_to_index.get(word, 1) for word in text.split()]
                sequences.append(sequence)
            return sequences

class SentimentAnalysisSystem:
    """감정분석 시스템"""
    
    def __init__(self, config: ProjectConfig):
        self.config = config
        self.preprocessor = TextPreprocessor()
        self.model = None
        self.history = None
        
    def create_sample_data(self) -> Tuple[List[str], List[int]]:
        """샘플 영화 리뷰 데이터 생성"""
        positive_reviews = [
            "This movie is absolutely amazing! I loved every moment of it.",
            "Fantastic film with great acting and brilliant storyline.",
            "One of the best movies I have ever seen. Highly recommend!",
            "Incredible cinematography and outstanding performances.",
            "A masterpiece that will be remembered for years to come.",
            "Excellent direction and superb character development.",
            "This film exceeded all my expectations. Simply wonderful!",
            "Amazing plot twists and phenomenal acting throughout.",
            "A truly inspiring and beautifully crafted movie.",
            "Outstanding work by the entire cast and crew.",
            "Perfect blend of drama and emotion. Love it!",
            "Brilliant screenplay and exceptional visual effects.",
            "This movie is a work of art. Absolutely stunning!",
            "Great story, amazing characters, perfect execution.",
            "One of the most engaging films I've watched recently.",
            "Superb acting and incredible attention to detail.",
            "A fantastic journey from start to finish.",
            "Beautifully shot with amazing sound design.",
            "This film is pure genius. Loved every second!",
            "Exceptional storytelling and wonderful performances."
        ]
        
        negative_reviews = [
            "This movie was terrible. Complete waste of time.",
            "Awful acting and boring storyline. Couldn't finish it.",
            "One of the worst films I have ever seen.",
            "Poor direction and terrible character development.",
            "Completely disappointing. Not worth watching at all.",
            "Bad acting and confusing plot. Very frustrated.",
            "This film was a huge disappointment. Avoid it!",
            "Terrible script and poor execution throughout.",
            "Boring, predictable, and poorly made movie.",
            "Awful cinematography and bad sound quality.",
            "This movie is a complete disaster. Hate it!",
            "Poor storyline and unconvincing performances.",
            "This film is absolutely horrible. Waste of money!",
            "Bad direction, worse acting, terrible overall.",
            "One of the most boring films ever made.",
            "Terrible plot and awful character development.",
            "A complete failure in every aspect.",
            "Poorly written with terrible visual effects.",
            "This film is pure garbage. Completely awful!",
            "Disappointing performances and weak storyline."
        ]
        
        # 데이터 확장을 위한 동의어 변형
        extended_positive = positive_reviews * 10
        extended_negative = negative_reviews * 10
        
        texts = extended_positive + extended_negative
        labels = [1] * len(extended_positive) + [0] * len(extended_negative)
        
        # 데이터 셔플
        combined = list(zip(texts, labels))
        np.random.shuffle(combined)
        texts, labels = zip(*combined)
        
        return list(texts), list(labels)
    
    def build_model(self, vocab_size: int) -> keras.Model:
        """감정분석 모델 구축"""
        if not TF_AVAILABLE:
            print("TensorFlow not available for sentiment analysis")
            return None
        
        model = models.Sequential([
            layers.Embedding(vocab_size, self.config.embedding_dim, 
                           input_length=self.config.max_length),
            layers.LSTM(64, dropout=0.5, recurrent_dropout=0.5),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self) -> Dict:
        """감정분석 모델 훈련"""
        print("=== 감정분석 시스템 훈련 ===")
        
        # 데이터 생성 및 전처리
        texts, labels = self.create_sample_data()
        print(f"총 데이터 수: {len(texts)} (긍정: {sum(labels)}, 부정: {len(labels) - sum(labels)})")
        
        # 텍스트 전처리
        cleaned_texts = [self.preprocessor.clean_text(text) for text in texts]
        
        # 토크나이저 학습
        self.preprocessor.fit_tokenizer(cleaned_texts, self.config.max_features)
        
        # 시퀀스 변환
        sequences = self.preprocessor.texts_to_sequences(cleaned_texts)
        
        if TF_AVAILABLE:
            X = pad_sequences(sequences, maxlen=self.config.max_length)
        else:
            # 패딩 구현
            X = []
            for seq in sequences:
                if len(seq) > self.config.max_length:
                    seq = seq[:self.config.max_length]
                else:
                    seq = seq + [0] * (self.config.max_length - len(seq))
                X.append(seq)
            X = np.array(X)
        
        y = np.array(labels)
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.config.test_size, random_state=42, stratify=y
        )
        
        # 모델 구축
        vocab_size = self.config.max_features + 1
        self.model = self.build_model(vocab_size)
        
        if self.model is None:
            return {"error": "Model creation failed"}
        
        # 콜백 설정
        callbacks_list = [
            callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)
        ]
        
        # 모델 훈련
        print("모델 훈련 시작...")
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            validation_split=self.config.validation_split,
            callbacks=callbacks_list,
            verbose=1
        )
        
        # 테스트 평가
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        
        # 예측 및 분류 리포트
        y_pred = (self.model.predict(X_test) > 0.5).astype(int).flatten()
        
        print(f"\n=== 감정분석 모델 성능 ===")
        print(f"테스트 정확도: {test_accuracy:.4f}")
        print(f"테스트 손실: {test_loss:.4f}")
        
        try:
            from sklearn.metrics import classification_report
            print("\n분류 리포트:")
            print(classification_report(y_test, y_pred, target_names=['부정', '긍정']))
        except ImportError:
            print("scikit-learn을 사용할 수 없어 상세 리포트는 생략합니다.")
        
        return {
            'test_accuracy': test_accuracy,
            'test_loss': test_loss,
            'history': self.history.history if self.history else None,
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred
        }
    
    def predict_sentiment(self, text: str) -> Tuple[str, float]:
        """텍스트의 감정 예측"""
        if self.model is None:
            return "Unknown", 0.0
        
        # 전처리
        cleaned_text = self.preprocessor.clean_text(text)
        sequence = self.preprocessor.texts_to_sequences([cleaned_text])
        
        if TF_AVAILABLE:
            padded = pad_sequences(sequence, maxlen=self.config.max_length)
        else:
            seq = sequence[0]
            if len(seq) > self.config.max_length:
                seq = seq[:self.config.max_length]
            else:
                seq = seq + [0] * (self.config.max_length - len(seq))
            padded = np.array([seq])
        
        # 예측
        prediction = self.model.predict(padded, verbose=0)[0][0]
        sentiment = "긍정" if prediction > 0.5 else "부정"
        confidence = prediction if prediction > 0.5 else 1 - prediction
        
        return sentiment, confidence

class SpamFilterSystem:
    """스팸 필터링 시스템"""
    
    def __init__(self, config: ProjectConfig):
        self.config = config
        self.preprocessor = TextPreprocessor()
        self.model = None
        self.history = None
    
    def create_sample_data(self) -> Tuple[List[str], List[int]]:
        """샘플 스팸/햄 데이터 생성"""
        spam_messages = [
            "URGENT! You have won $10000! Click here to claim now!",
            "Free money! No strings attached! Call 123-456-7890 now!",
            "Congratulations! You are our lucky winner today!",
            "Special offer expires today! Buy now and save 90%!",
            "Your account will be suspended! Update info immediately!",
            "Amazing weight loss pills! Lose 30 pounds in 30 days!",
            "Hot singles in your area want to meet you tonight!",
            "Make $5000 per week working from home! No experience needed!",
            "Your computer is infected! Download our antivirus now!",
            "Claim your free iPhone now! Limited time offer!",
            "Nigerian prince needs your help! Huge reward waiting!",
            "Get rich quick! This amazing opportunity won't last!",
            "Your credit score can be improved instantly! Call now!",
            "Free vacation to Bahamas! You have been selected!",
            "Miracle cure discovered! Doctors hate this simple trick!",
            "Act now! Only 24 hours left to claim your prize!",
            "Secret method to make money online revealed!",
            "Your loan has been approved! No credit check required!",
            "Limited time offer! Get 5 products for price of 1!",
            "Warning! Your bank account is compromised! Verify now!"
        ]
        
        ham_messages = [
            "Hi there! How was your day? Let's catch up soon.",
            "The meeting is scheduled for tomorrow at 2 PM.",
            "Thanks for your help with the project. Really appreciate it.",
            "Can you pick up milk from the store on your way home?",
            "Happy birthday! Hope you have a wonderful day!",
            "The weather is beautiful today. Perfect for a walk.",
            "Your package will be delivered between 2-4 PM today.",
            "Reminder: Doctor appointment on Friday at 3 PM.",
            "Great job on the presentation! Everyone was impressed.",
            "Are you free for dinner this weekend?",
            "The report you requested is attached to this email.",
            "Thank you for your purchase. Your order is confirmed.",
            "Please review the document and let me know your thoughts.",
            "The conference was very informative. Learned a lot.",
            "Your flight departure time has been updated to 6 PM.",
            "Looking forward to seeing you at the reunion next month.",
            "The book you recommended was absolutely fantastic!",
            "Can we reschedule our meeting to next Tuesday?",
            "Your subscription will expire next month. Renewal options available.",
            "Hope you're feeling better. Take care of yourself."
        ]
        
        # 데이터 확장
        extended_spam = spam_messages * 10
        extended_ham = ham_messages * 10
        
        texts = extended_spam + extended_ham
        labels = [1] * len(extended_spam) + [0] * len(extended_ham)
        
        # 데이터 셔플
        combined = list(zip(texts, labels))
        np.random.shuffle(combined)
        texts, labels = zip(*combined)
        
        return list(texts), list(labels)
    
    def build_model(self, vocab_size: int) -> keras.Model:
        """스팸 필터 모델 구축"""
        if not TF_AVAILABLE:
            print("TensorFlow not available for spam filtering")
            return None
        
        model = models.Sequential([
            layers.Embedding(vocab_size, self.config.embedding_dim, 
                           input_length=self.config.max_length),
            layers.Conv1D(128, 5, activation='relu'),
            layers.GlobalMaxPooling1D(),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self) -> Dict:
        """스팸 필터 모델 훈련"""
        print("\n=== 스팸 필터링 시스템 훈련 ===")
        
        # 데이터 생성 및 전처리
        texts, labels = self.create_sample_data()
        print(f"총 데이터 수: {len(texts)} (스팸: {sum(labels)}, 햄: {len(labels) - sum(labels)})")
        
        # 텍스트 전처리
        cleaned_texts = [self.preprocessor.clean_text(text) for text in texts]
        
        # 토크나이저 학습
        self.preprocessor.fit_tokenizer(cleaned_texts, self.config.max_features)
        
        # 시퀀스 변환
        sequences = self.preprocessor.texts_to_sequences(cleaned_texts)
        
        if TF_AVAILABLE:
            X = pad_sequences(sequences, maxlen=self.config.max_length)
        else:
            # 패딩 구현
            X = []
            for seq in sequences:
                if len(seq) > self.config.max_length:
                    seq = seq[:self.config.max_length]
                else:
                    seq = seq + [0] * (self.config.max_length - len(seq))
                X.append(seq)
            X = np.array(X)
        
        y = np.array(labels)
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.config.test_size, random_state=42, stratify=y
        )
        
        # 모델 구축
        vocab_size = self.config.max_features + 1
        self.model = self.build_model(vocab_size)
        
        if self.model is None:
            return {"error": "Model creation failed"}
        
        # 콜백 설정
        callbacks_list = [
            callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2)
        ]
        
        # 모델 훈련
        print("모델 훈련 시작...")
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            validation_split=self.config.validation_split,
            callbacks=callbacks_list,
            verbose=1
        )
        
        # 테스트 평가
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        
        # 예측 및 분류 리포트
        y_pred = (self.model.predict(X_test) > 0.5).astype(int).flatten()
        
        print(f"\n=== 스팸 필터 모델 성능 ===")
        print(f"테스트 정확도: {test_accuracy:.4f}")
        print(f"테스트 손실: {test_loss:.4f}")
        
        try:
            from sklearn.metrics import classification_report
            print("\n분류 리포트:")
            print(classification_report(y_test, y_pred, target_names=['햄', '스팸']))
        except ImportError:
            print("scikit-learn을 사용할 수 없어 상세 리포트는 생략합니다.")
        
        return {
            'test_accuracy': test_accuracy,
            'test_loss': test_loss,
            'history': self.history.history if self.history else None,
            'X_test': X_test,
            'y_test': y_test,
            'y_pred': y_pred
        }
    
    def predict_spam(self, text: str) -> Tuple[str, float]:
        """텍스트의 스팸 여부 예측"""
        if self.model is None:
            return "Unknown", 0.0
        
        # 전처리
        cleaned_text = self.preprocessor.clean_text(text)
        sequence = self.preprocessor.texts_to_sequences([cleaned_text])
        
        if TF_AVAILABLE:
            padded = pad_sequences(sequence, maxlen=self.config.max_length)
        else:
            seq = sequence[0]
            if len(seq) > self.config.max_length:
                seq = seq[:self.config.max_length]
            else:
                seq = seq + [0] * (self.config.max_length - len(seq))
            padded = np.array([seq])
        
        # 예측
        prediction = self.model.predict(padded, verbose=0)[0][0]
        classification = "스팸" if prediction > 0.5 else "햄"
        confidence = prediction if prediction > 0.5 else 1 - prediction
        
        return classification, confidence

class ProjectVisualization:
    """프로젝트 시각화 클래스"""
    
    @staticmethod
    def plot_training_history(sentiment_history: Dict, spam_history: Dict):
        """훈련 히스토리 시각화"""
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle('Deep Learning Text Classification Projects', fontsize=16)
        
        # 감정분석 결과
        if sentiment_history and 'history' in sentiment_history:
            hist = sentiment_history['history']
            
            # 손실
            axes[0, 0].plot(hist['loss'], label='Train Loss', color='blue')
            axes[0, 0].plot(hist['val_loss'], label='Val Loss', color='red')
            axes[0, 0].set_title('Sentiment Analysis - Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
            
            # 정확도
            axes[0, 1].plot(hist['accuracy'], label='Train Acc', color='blue')
            axes[0, 1].plot(hist['val_accuracy'], label='Val Acc', color='red')
            axes[0, 1].set_title('Sentiment Analysis - Accuracy')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
            
            # 혼동 행렬
            try:
                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(sentiment_history['y_test'], sentiment_history['y_pred'])
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                           xticklabels=['Negative', 'Positive'],
                           yticklabels=['Negative', 'Positive'], ax=axes[0, 2])
                axes[0, 2].set_title('Sentiment Analysis - Confusion Matrix')
            except ImportError:
                axes[0, 2].text(0.5, 0.5, 'Confusion Matrix\nRequires sklearn', 
                               ha='center', va='center', transform=axes[0, 2].transAxes)
                axes[0, 2].set_title('Sentiment Analysis - Confusion Matrix')
        
        # 스팸 필터링 결과
        if spam_history and 'history' in spam_history:
            hist = spam_history['history']
            
            # 손실
            axes[1, 0].plot(hist['loss'], label='Train Loss', color='green')
            axes[1, 0].plot(hist['val_loss'], label='Val Loss', color='orange')
            axes[1, 0].set_title('Spam Filtering - Loss')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
            
            # 정확도
            axes[1, 1].plot(hist['accuracy'], label='Train Acc', color='green')
            axes[1, 1].plot(hist['val_accuracy'], label='Val Acc', color='orange')
            axes[1, 1].set_title('Spam Filtering - Accuracy')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Accuracy')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
            
            # 혼동 행렬
            try:
                from sklearn.metrics import confusion_matrix
                cm = confusion_matrix(spam_history['y_test'], spam_history['y_pred'])
                sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', 
                           xticklabels=['Ham', 'Spam'],
                           yticklabels=['Ham', 'Spam'], ax=axes[1, 2])
                axes[1, 2].set_title('Spam Filtering - Confusion Matrix')
            except ImportError:
                axes[1, 2].text(0.5, 0.5, 'Confusion Matrix\nRequires sklearn', 
                               ha='center', va='center', transform=axes[1, 2].transAxes)
                axes[1, 2].set_title('Spam Filtering - Confusion Matrix')
        
        # 성능 비교 차트
        if sentiment_history and spam_history:
            projects = ['Sentiment\nAnalysis', 'Spam\nFiltering']
            accuracies = [
                sentiment_history.get('test_accuracy', 0),
                spam_history.get('test_accuracy', 0)
            ]
            
            bars = axes[0, 3].bar(projects, accuracies, color=['skyblue', 'lightcoral'])
            axes[0, 3].set_title('Model Performance Comparison')
            axes[0, 3].set_ylabel('Test Accuracy')
            axes[0, 3].set_ylim(0, 1)
            
            # 막대 위에 값 표시
            for bar, acc in zip(bars, accuracies):
                height = bar.get_height()
                axes[0, 3].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                               f'{acc:.3f}', ha='center', va='bottom')
        
        # 모델 아키텍처 개요
        arch_text = """
Model Architectures:

Sentiment Analysis:
- Embedding Layer
- LSTM (64 units)
- Dense (32 units)
- Output (1 unit, sigmoid)

Spam Filtering:
- Embedding Layer  
- Conv1D (128 filters)
- GlobalMaxPooling1D
- Dense (64 units)
- Dense (32 units)
- Output (1 unit, sigmoid)
        """
        axes[1, 3].text(0.05, 0.95, arch_text.strip(), transform=axes[1, 3].transAxes,
                        verticalalignment='top', fontfamily='monospace', fontsize=10)
        axes[1, 3].set_title('Model Architectures')
        axes[1, 3].axis('off')
        
        plt.tight_layout()
        return fig

class InteractiveDemo:
    """대화형 데모 클래스"""
    
    def __init__(self, sentiment_system: SentimentAnalysisSystem, 
                 spam_system: SpamFilterSystem):
        self.sentiment_system = sentiment_system
        self.spam_system = spam_system
    
    def run_demo(self):
        """대화형 데모 실행"""
        print("\n" + "="*60)
        print("[!] 텍스트 분류 시스템 데모")
        print("="*60)
        
        # 샘플 예측
        sample_texts = [
            "This movie is absolutely fantastic! I loved it so much!",
            "Terrible film, complete waste of time and money.",
            "FREE MONEY! Click here now to claim your $10000 prize!",
            "Hi there! Can we meet for lunch tomorrow at 2 PM?",
            "Amazing product! Best purchase I've ever made!",
            "Your account will be suspended! Update immediately!"
        ]
        
        print("\n[+] 샘플 텍스트 분류 결과:")
        print("-" * 80)
        print(f"{'텍스트':<50} | {'감정':<10} | {'스팸':<10} | {'신뢰도'}")
        print("-" * 80)
        
        for text in sample_texts:
            sentiment, sent_conf = self.sentiment_system.predict_sentiment(text)
            spam_class, spam_conf = self.spam_system.predict_spam(text)
            
            # 텍스트 길이 제한
            display_text = text[:47] + "..." if len(text) > 47 else text
            
            print(f"{display_text:<50} | {sentiment:<10} | {spam_class:<10} | "
                  f"{max(sent_conf, spam_conf):.3f}")
        
        print("-" * 80)
        
        # 추가 테스트 케이스들로 자동 실행
        test_cases = [
            "I love machine learning!",
            "This is the worst service ever.",
            "Congratulations! You've won $1000000!",
            "Meeting scheduled for tomorrow at 2 PM"
        ]
        
        print("[>] 추가 테스트 케이스 결과:")
        print("-" * 80)
        for text in test_cases:
            try:
                sentiment, sent_conf = self.sentiment_system.predict_sentiment(text)
                spam_class, spam_conf = self.spam_system.predict_spam(text)
                print(f"{text:<50} | {sentiment:<10} | {spam_class:<10} | {sent_conf:.3f}")
            except Exception as e:
                print(f"오류: {e}")
        print("-" * 80)
        
        print("\n[!] 데모가 완료되었습니다!")

def main():
    """메인 실행 함수"""
    print("6주차: 실전 프로젝트 - 감정분석 & 스팸 필터링")
    print("=" * 60)
    print(f"TensorFlow 사용 가능: {TF_AVAILABLE}")
    print(f"PyTorch 사용 가능: {PYTORCH_AVAILABLE}")
    print(f"NLTK 사용 가능: {NLTK_AVAILABLE}")
    
    # NLTK 데이터 다운로드 (필요시)
    if NLTK_AVAILABLE:
        try:
            import nltk
            nltk.download('punkt', quiet=True)
            nltk.download('stopwords', quiet=True)
        except:
            print("NLTK 데이터 다운로드에 실패했습니다. 기본 전처리를 사용합니다.")
    
    # 프로젝트 설정
    config = ProjectConfig()
    
    # 시스템 초기화
    sentiment_system = SentimentAnalysisSystem(config)
    spam_system = SpamFilterSystem(config)
    
    # 모델 훈련
    print("\n[*] 딥러닝 모델 훈련 시작...")
    
    sentiment_results = sentiment_system.train()
    spam_results = spam_system.train()
    
    # 결과 시각화
    print("\n[+] 결과 시각화 중...")
    try:
        fig = ProjectVisualization.plot_training_history(sentiment_results, spam_results)
        fig.savefig('final_project_results.png', dpi=300, bbox_inches='tight')
        print("시각화가 'final_project_results.png'에 저장되었습니다.")
    except Exception as e:
        print(f"시각화 저장 실패: {e}")
    
    # 대화형 데모
    if sentiment_system.model and spam_system.model:
        demo = InteractiveDemo(sentiment_system, spam_system)
        demo.run_demo()
    
    # 최종 요약
    print("\n" + "="*60)
    print("[!] 6주차 실전 프로젝트 완료!")
    print("="*60)
    
    summary_stats = {
        "감정분석 정확도": sentiment_results.get('test_accuracy', 0),
        "스팸필터 정확도": spam_results.get('test_accuracy', 0),
        "총 처리 데이터": 800,  # 400 each
        "모델 구조": "LSTM + CNN"
    }
    
    print("\n[+] 최종 성과:")
    for key, value in summary_stats.items():
        if isinstance(value, float):
            print(f"- {key}: {value:.4f}")
        else:
            print(f"- {key}: {value}")
    
    print("\n[>] 사용된 기술:")
    print("- 텍스트 전처리 및 토큰화")
    print("- Word Embedding")
    print("- LSTM (Long Short-Term Memory)")
    print("- CNN (Convolutional Neural Network)")
    print("- 정규화 (Dropout)")
    print("- 조기 종료 (Early Stopping)")
    print("- 학습률 스케줄링")
    
    print("\n[>] 실전 적용 가능 분야:")
    print("- 소셜미디어 감정 모니터링")
    print("- 고객 리뷰 자동 분석")
    print("- 이메일 스팸 필터링")
    print("- 메시지 자동 분류 시스템")
    
    plt.show()

if __name__ == "__main__":
    main()