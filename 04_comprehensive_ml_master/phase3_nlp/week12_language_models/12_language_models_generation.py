"""
Week 12: Language Models and Text Generation
=============================================

이번 주차에서는 언어 모델과 텍스트 생성 기술을 학습합니다.
- N-gram 언어 모델
- RNN 기반 언어 모델 (LSTM/GRU)
- Transformer 기반 언어 모델 (GPT-style)
- 텍스트 생성 기법 (Greedy, Beam Search, Top-k/Top-p Sampling)
- 시퀀스 투 시퀀스 모델 (번역, 요약)
- 실전 챗봇 프로젝트
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from collections import defaultdict, Counter
import heapq
from typing import List, Dict, Tuple, Optional, Union
import random
import re
import warnings
warnings.filterwarnings('ignore')

# 재현성을 위한 시드 설정
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'NanumGothic']
plt.rcParams['axes.unicode_minus'] = False

print("Week 12: Language Models and Text Generation")
print("=" * 50)

# =====================================================
# 1. N-gram 언어 모델
# =====================================================

class NgramLanguageModel:
    """N-gram 언어 모델"""
    
    def __init__(self, n: int = 3):
        self.n = n
        self.ngrams = defaultdict(Counter)
        self.vocabulary = set()
        self.start_token = '<START>'
        self.end_token = '<END>'
        
    def tokenize(self, text: str) -> List[str]:
        """텍스트 토큰화"""
        # 간단한 공백 기반 토큰화
        tokens = text.lower().split()
        return [self.start_token] * (self.n - 1) + tokens + [self.end_token]
    
    def train(self, corpus: List[str]):
        """N-gram 모델 훈련"""
        for text in corpus:
            tokens = self.tokenize(text)
            self.vocabulary.update(tokens)
            
            # N-gram 카운트
            for i in range(len(tokens) - self.n + 1):
                context = tuple(tokens[i:i+self.n-1])
                next_word = tokens[i+self.n-1]
                self.ngrams[context][next_word] += 1
        
        print(f"어휘 크기: {len(self.vocabulary)}")
        print(f"N-gram 수: {len(self.ngrams)}")
    
    def get_probability(self, context: Tuple[str], word: str) -> float:
        """조건부 확률 계산"""
        context_count = sum(self.ngrams[context].values())
        if context_count == 0:
            return 0.0
        return self.ngrams[context][word] / context_count
    
    def predict_next_word(self, context: List[str], temperature: float = 1.0) -> str:
        """다음 단어 예측"""
        context_tuple = tuple(context[-(self.n-1):])
        
        if context_tuple not in self.ngrams:
            # 백오프: 더 짧은 컨텍스트 사용
            if self.n > 2:
                return self.predict_next_word(context[1:], temperature)
            else:
                # 랜덤 선택
                return random.choice(list(self.vocabulary))
        
        candidates = self.ngrams[context_tuple]
        if not candidates:
            return self.end_token
        
        # 온도 적용
        words = list(candidates.keys())
        counts = np.array(list(candidates.values()))
        
        if temperature == 0:
            # Greedy selection
            return words[np.argmax(counts)]
        
        # Softmax with temperature
        probs = counts / counts.sum()
        probs = np.exp(np.log(probs + 1e-10) / temperature)
        probs = probs / probs.sum()
        
        return np.random.choice(words, p=probs)
    
    def generate_text(self, seed_text: str = "", max_length: int = 50, 
                     temperature: float = 1.0) -> str:
        """텍스트 생성"""
        if seed_text:
            context = self.tokenize(seed_text)[-(self.n-1):]
        else:
            context = [self.start_token] * (self.n - 1)
        
        generated = []
        
        for _ in range(max_length):
            next_word = self.predict_next_word(context, temperature)
            
            if next_word == self.end_token:
                break
            
            if next_word not in [self.start_token, self.end_token]:
                generated.append(next_word)
            
            context = context[1:] + [next_word]
        
        return ' '.join(generated)
    
    def calculate_perplexity(self, test_corpus: List[str]) -> float:
        """Perplexity 계산"""
        total_log_prob = 0
        total_words = 0
        
        for text in test_corpus:
            tokens = self.tokenize(text)
            
            for i in range(self.n - 1, len(tokens)):
                context = tuple(tokens[i-self.n+1:i])
                word = tokens[i]
                
                prob = self.get_probability(context, word)
                if prob > 0:
                    total_log_prob += np.log(prob)
                else:
                    total_log_prob += np.log(1e-10)  # 스무딩
                
                total_words += 1
        
        if total_words == 0:
            return float('inf')
        
        perplexity = np.exp(-total_log_prob / total_words)
        return perplexity

print("\n1. N-gram 언어 모델")
print("-" * 25)

# 훈련 코퍼스
train_corpus = [
    "the cat sat on the mat",
    "the dog played in the park",
    "machine learning is very interesting",
    "deep learning models are powerful",
    "natural language processing is challenging",
    "the cat and dog are friends",
    "learning new things is fun",
    "artificial intelligence will change the world"
]

# 3-gram 모델 훈련
trigram_model = NgramLanguageModel(n=3)
trigram_model.train(train_corpus)

# 텍스트 생성
print("\n생성된 텍스트 (다양한 temperature):")
for temp in [0.5, 1.0, 1.5]:
    generated = trigram_model.generate_text(seed_text="the cat", 
                                           max_length=20, 
                                           temperature=temp)
    print(f"Temperature {temp}: {generated}")

# Perplexity 계산
test_corpus = ["the cat is very smart", "machine learning is powerful"]
perplexity = trigram_model.calculate_perplexity(test_corpus)
print(f"\nTest Perplexity: {perplexity:.2f}")

# =====================================================
# 2. RNN 기반 언어 모델
# =====================================================

class RNNLanguageModel:
    """RNN/LSTM 기반 언어 모델"""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128, 
                 rnn_units: int = 256, model_type: str = 'lstm'):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.rnn_units = rnn_units
        self.model_type = model_type
        self.model = self._build_model()
        self.char_to_idx = {}
        self.idx_to_char = {}
        
    def _build_model(self):
        """모델 구조 정의"""
        model = keras.Sequential()
        
        # Embedding layer
        model.add(layers.Embedding(self.vocab_size, self.embedding_dim))
        
        # RNN layers
        if self.model_type == 'lstm':
            model.add(layers.LSTM(self.rnn_units, return_sequences=True))
            model.add(layers.LSTM(self.rnn_units // 2))
        elif self.model_type == 'gru':
            model.add(layers.GRU(self.rnn_units, return_sequences=True))
            model.add(layers.GRU(self.rnn_units // 2))
        else:  # Simple RNN
            model.add(layers.SimpleRNN(self.rnn_units, return_sequences=True))
            model.add(layers.SimpleRNN(self.rnn_units // 2))
        
        # Dense layers
        model.add(layers.Dense(self.rnn_units))
        model.add(layers.Dropout(0.5))
        model.add(layers.Dense(self.vocab_size, activation='softmax'))
        
        return model
    
    def prepare_data(self, text: str, sequence_length: int = 40):
        """데이터 준비"""
        # 문자 수준 토큰화
        chars = sorted(list(set(text)))
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for ch, i in self.char_to_idx.items()}
        
        # 텍스트를 인덱스로 변환
        encoded = [self.char_to_idx[ch] for ch in text]
        
        # 시퀀스 생성
        sequences = []
        targets = []
        
        for i in range(len(encoded) - sequence_length):
            sequences.append(encoded[i:i+sequence_length])
            targets.append(encoded[i+sequence_length])
        
        X = np.array(sequences)
        y = keras.utils.to_categorical(targets, num_classes=self.vocab_size)
        
        return X, y
    
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 10, batch_size: int = 64):
        """모델 훈련"""
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=1
        )
        
        return history
    
    def generate_text(self, seed_text: str, length: int = 100, 
                     temperature: float = 1.0) -> str:
        """텍스트 생성"""
        generated = seed_text
        
        # 시드 텍스트를 인덱스로 변환
        seed_indices = [self.char_to_idx.get(ch, 0) for ch in seed_text]
        
        for _ in range(length):
            # 입력 준비
            x_pred = np.array([seed_indices[-40:]])  # 최근 40개 문자 사용
            
            # 예측
            predictions = self.model.predict(x_pred, verbose=0)[0]
            
            # Temperature sampling
            predictions = np.log(predictions + 1e-10) / temperature
            exp_preds = np.exp(predictions)
            predictions = exp_preds / np.sum(exp_preds)
            
            # 다음 문자 선택
            next_idx = np.random.choice(len(predictions), p=predictions)
            next_char = self.idx_to_char.get(next_idx, ' ')
            
            generated += next_char
            seed_indices.append(next_idx)
        
        return generated

print("\n2. RNN 기반 언어 모델")
print("-" * 30)

# 샘플 텍스트
sample_text = """
Machine learning is a method of data analysis that automates analytical model building.
It is a branch of artificial intelligence based on the idea that systems can learn from data.
Deep learning is part of a broader family of machine learning methods.
Natural language processing is a subfield of linguistics and artificial intelligence.
""".lower()

# 데이터 준비
rnn_model = RNNLanguageModel(vocab_size=len(set(sample_text)), model_type='lstm')
X, y = rnn_model.prepare_data(sample_text, sequence_length=20)

print(f"훈련 데이터 형태: X={X.shape}, y={y.shape}")
print(f"어휘 크기: {rnn_model.vocab_size}")

# 간단한 훈련 (시연용)
print("\nLSTM 모델 훈련 중...")
history = rnn_model.train(X, y, epochs=5, batch_size=32)

# 훈련 곡선 시각화
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()

# =====================================================
# 3. Transformer 기반 언어 모델 (GPT-style)
# =====================================================

class SimpleTransformerLM:
    """간단한 Transformer 언어 모델 (GPT-style)"""
    
    def __init__(self, vocab_size: int, d_model: int = 256, 
                 num_heads: int = 8, num_layers: int = 4, 
                 max_seq_length: int = 100):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_length = max_seq_length
        self.model = self._build_model()
        
    def _positional_encoding(self, position: int, d_model: int) -> np.ndarray:
        """위치 인코딩"""
        angle_rads = self._get_angles(
            np.arange(position)[:, np.newaxis],
            np.arange(d_model)[np.newaxis, :],
            d_model
        )
        
        # 짝수 인덱스에는 sin 적용
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        # 홀수 인덱스에는 cos 적용
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        
        pos_encoding = angle_rads[np.newaxis, ...]
        return tf.cast(pos_encoding, dtype=tf.float32)
    
    def _get_angles(self, pos: np.ndarray, i: np.ndarray, d_model: int) -> np.ndarray:
        """위치 인코딩을 위한 각도 계산"""
        angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
        return pos * angle_rates
    
    def _create_padding_mask(self, seq):
        """패딩 마스크 생성"""
        seq = tf.cast(tf.math.equal(seq, 0), tf.float32)
        return seq[:, tf.newaxis, tf.newaxis, :]
    
    def _create_look_ahead_mask(self, size):
        """Look-ahead 마스크 생성 (미래 토큰 마스킹)"""
        mask = 1 - tf.linalg.band_part(tf.ones((size, size)), -1, 0)
        return mask
    
    def _build_model(self):
        """Transformer 모델 구조"""
        inputs = layers.Input(shape=(None,))
        
        # Embedding and positional encoding
        embedding = layers.Embedding(self.vocab_size, self.d_model)(inputs)
        pos_encoding = self._positional_encoding(self.max_seq_length, self.d_model)
        x = embedding + pos_encoding[:, :tf.shape(embedding)[1], :]
        
        # Transformer blocks
        for _ in range(self.num_layers):
            # Multi-head self-attention
            attn_output = layers.MultiHeadAttention(
                num_heads=self.num_heads,
                key_dim=self.d_model // self.num_heads
            )(x, x)
            x = layers.LayerNormalization(epsilon=1e-6)(x + attn_output)
            
            # Feed-forward network
            ffn_output = layers.Dense(self.d_model * 4, activation='relu')(x)
            ffn_output = layers.Dense(self.d_model)(ffn_output)
            x = layers.LayerNormalization(epsilon=1e-6)(x + ffn_output)
        
        # Output layer
        outputs = layers.Dense(self.vocab_size)(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        return model
    
    def train(self, sequences: np.ndarray, epochs: int = 10, batch_size: int = 32):
        """모델 훈련"""
        # 입력과 타겟 준비
        X = sequences[:, :-1]
        y = sequences[:, 1:]
        
        # 손실 함수 정의
        loss_fn = keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        
        self.model.compile(
            optimizer='adam',
            loss=loss_fn,
            metrics=['accuracy']
        )
        
        history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=1
        )
        
        return history
    
    def generate(self, start_tokens: List[int], max_length: int = 50,
                temperature: float = 1.0) -> List[int]:
        """텍스트 생성"""
        result = start_tokens.copy()
        
        for _ in range(max_length):
            # 현재 시퀀스로 예측
            input_seq = np.array([result])
            predictions = self.model.predict(input_seq, verbose=0)
            
            # 마지막 토큰의 예측값
            predictions = predictions[0, -1, :] / temperature
            exp_preds = np.exp(predictions - np.max(predictions))
            predictions = exp_preds / np.sum(exp_preds)
            
            # 다음 토큰 샘플링
            next_token = np.random.choice(len(predictions), p=predictions)
            result.append(next_token)
        
        return result

print("\n3. Transformer 기반 언어 모델")
print("-" * 35)

# 간단한 Transformer 모델 생성
transformer_lm = SimpleTransformerLM(vocab_size=1000, d_model=128, num_heads=4, num_layers=2)
print(f"Transformer 모델 파라미터 수: {transformer_lm.model.count_params():,}")

# =====================================================
# 4. 텍스트 생성 전략
# =====================================================

class TextGenerationStrategies:
    """다양한 텍스트 생성 전략"""
    
    @staticmethod
    def greedy_search(logits: np.ndarray) -> int:
        """Greedy search: 가장 높은 확률의 토큰 선택"""
        return np.argmax(logits)
    
    @staticmethod
    def random_sampling(logits: np.ndarray, temperature: float = 1.0) -> int:
        """Random sampling with temperature"""
        logits = logits / temperature
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        return np.random.choice(len(probs), p=probs)
    
    @staticmethod
    def top_k_sampling(logits: np.ndarray, k: int = 10, temperature: float = 1.0) -> int:
        """Top-k sampling: 상위 k개 토큰 중에서 샘플링"""
        top_k_indices = np.argsort(logits)[-k:]
        top_k_logits = logits[top_k_indices] / temperature
        
        exp_logits = np.exp(top_k_logits - np.max(top_k_logits))
        probs = exp_logits / np.sum(exp_logits)
        
        chosen_idx = np.random.choice(len(probs), p=probs)
        return top_k_indices[chosen_idx]
    
    @staticmethod
    def top_p_sampling(logits: np.ndarray, p: float = 0.9, temperature: float = 1.0) -> int:
        """Top-p (nucleus) sampling: 누적 확률 p까지의 토큰 중에서 샘플링"""
        logits = logits / temperature
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        
        # 확률 내림차순 정렬
        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]
        
        # 누적 확률 계산
        cumsum_probs = np.cumsum(sorted_probs)
        
        # p를 초과하는 첫 인덱스 찾기
        cutoff_idx = np.searchsorted(cumsum_probs, p) + 1
        
        # Top-p 토큰들
        top_p_indices = sorted_indices[:cutoff_idx]
        top_p_probs = sorted_probs[:cutoff_idx]
        top_p_probs = top_p_probs / np.sum(top_p_probs)
        
        chosen_idx = np.random.choice(len(top_p_probs), p=top_p_probs)
        return top_p_indices[chosen_idx]
    
    @staticmethod
    def beam_search(get_logits_fn, start_tokens: List[int], 
                   beam_width: int = 3, max_length: int = 20, 
                   end_token: int = 0) -> List[Tuple[List[int], float]]:
        """Beam search: 여러 경로를 동시에 탐색"""
        # 초기 빔
        beams = [(start_tokens, 0.0)]  # (sequence, score)
        complete_sequences = []
        
        for _ in range(max_length):
            new_beams = []
            
            for seq, score in beams:
                if seq[-1] == end_token:
                    complete_sequences.append((seq, score))
                    continue
                
                # 다음 토큰 예측
                logits = get_logits_fn(seq)
                log_probs = np.log(np.exp(logits) / np.sum(np.exp(logits)) + 1e-10)
                
                # 상위 k개 토큰
                top_k = min(beam_width, len(logits))
                top_indices = np.argsort(logits)[-top_k:]
                
                for idx in top_indices:
                    new_seq = seq + [idx]
                    new_score = score + log_probs[idx]
                    new_beams.append((new_seq, new_score))
            
            # 상위 beam_width개 시퀀스 선택
            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_width]
            
            if not beams:
                break
        
        # 완료된 시퀀스와 진행 중인 시퀀스 합치기
        all_sequences = complete_sequences + beams
        all_sequences.sort(key=lambda x: x[1] / len(x[0]), reverse=True)  # 길이 정규화
        
        return all_sequences

print("\n4. 텍스트 생성 전략 비교")
print("-" * 30)

# 더미 logits로 생성 전략 비교
sample_logits = np.random.randn(100)

strategies = TextGenerationStrategies()

# 각 전략으로 생성
print("생성된 토큰 인덱스:")
print(f"Greedy: {strategies.greedy_search(sample_logits)}")
print(f"Random (T=1.0): {strategies.random_sampling(sample_logits, temperature=1.0)}")
print(f"Top-k (k=10): {strategies.top_k_sampling(sample_logits, k=10)}")
print(f"Top-p (p=0.9): {strategies.top_p_sampling(sample_logits, p=0.9)}")

# 생성 전략별 다양성 비교
def compare_generation_diversity(logits: np.ndarray, num_samples: int = 100):
    """생성 전략별 다양성 비교"""
    strategies_results = {
        'Greedy': [],
        'Random T=0.5': [],
        'Random T=1.0': [],
        'Top-k k=5': [],
        'Top-k k=20': [],
        'Top-p p=0.7': [],
        'Top-p p=0.95': []
    }
    
    for _ in range(num_samples):
        strategies_results['Greedy'].append(strategies.greedy_search(logits))
        strategies_results['Random T=0.5'].append(strategies.random_sampling(logits, 0.5))
        strategies_results['Random T=1.0'].append(strategies.random_sampling(logits, 1.0))
        strategies_results['Top-k k=5'].append(strategies.top_k_sampling(logits, k=5))
        strategies_results['Top-k k=20'].append(strategies.top_k_sampling(logits, k=20))
        strategies_results['Top-p p=0.7'].append(strategies.top_p_sampling(logits, p=0.7))
        strategies_results['Top-p p=0.95'].append(strategies.top_p_sampling(logits, p=0.95))
    
    # 다양성 계산 (unique tokens)
    diversity_scores = {}
    for strategy, results in strategies_results.items():
        diversity_scores[strategy] = len(set(results)) / num_samples
    
    return diversity_scores

diversity_scores = compare_generation_diversity(sample_logits)

# 다양성 시각화
plt.figure(figsize=(10, 6))
strategies_names = list(diversity_scores.keys())
scores = list(diversity_scores.values())

bars = plt.bar(strategies_names, scores, color='skyblue', alpha=0.8)
plt.ylabel('Diversity Score')
plt.title('Text Generation Strategy Diversity Comparison')
plt.xticks(rotation=45, ha='right')
plt.ylim(0, 1)

# 값 표시
for bar, score in zip(bars, scores):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{score:.2f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# =====================================================
# 5. Seq2Seq 모델 (번역/요약)
# =====================================================

class SimpleSeq2Seq:
    """간단한 Sequence-to-Sequence 모델"""
    
    def __init__(self, input_vocab_size: int, output_vocab_size: int,
                 embedding_dim: int = 256, latent_dim: int = 512):
        self.input_vocab_size = input_vocab_size
        self.output_vocab_size = output_vocab_size
        self.embedding_dim = embedding_dim
        self.latent_dim = latent_dim
        
        self.encoder, self.decoder = self._build_model()
        
    def _build_model(self):
        """Encoder-Decoder 모델 구조"""
        # Encoder
        encoder_inputs = layers.Input(shape=(None,))
        encoder_embedding = layers.Embedding(self.input_vocab_size, self.embedding_dim)(encoder_inputs)
        encoder_lstm = layers.LSTM(self.latent_dim, return_state=True)
        encoder_outputs, state_h, state_c = encoder_lstm(encoder_embedding)
        encoder_states = [state_h, state_c]
        
        encoder = keras.Model(encoder_inputs, encoder_states)
        
        # Decoder
        decoder_inputs = layers.Input(shape=(None,))
        decoder_embedding = layers.Embedding(self.output_vocab_size, self.embedding_dim)
        decoder_lstm = layers.LSTM(self.latent_dim, return_sequences=True, return_state=True)
        decoder_dense = layers.Dense(self.output_vocab_size, activation='softmax')
        
        # Decoder for training (with teacher forcing)
        decoder_embedding_output = decoder_embedding(decoder_inputs)
        decoder_outputs, _, _ = decoder_lstm(decoder_embedding_output, 
                                            initial_state=encoder_states)
        decoder_outputs = decoder_dense(decoder_outputs)
        
        decoder = keras.Model([encoder_inputs, decoder_inputs], decoder_outputs)
        
        return encoder, decoder
    
    def train(self, input_sequences: np.ndarray, target_sequences: np.ndarray,
             epochs: int = 10, batch_size: int = 64):
        """모델 훈련"""
        # Teacher forcing을 위한 입력/타겟 준비
        decoder_input_data = target_sequences[:, :-1]
        decoder_target_data = target_sequences[:, 1:]
        
        self.decoder.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        history = self.decoder.fit(
            [input_sequences, decoder_input_data],
            decoder_target_data,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=0.2,
            verbose=1
        )
        
        return history
    
    def translate(self, input_sequence: np.ndarray, max_length: int = 50,
                 start_token: int = 1, end_token: int = 2) -> List[int]:
        """시퀀스 변환 (번역/요약)"""
        # 인코더로 상태 벡터 얻기
        states_value = self.encoder.predict(input_sequence)
        
        # 시작 토큰으로 초기화
        target_seq = np.array([[start_token]])
        
        result = []
        for _ in range(max_length):
            # 디코더로 다음 토큰 예측
            output_tokens = self.decoder.predict([input_sequence, target_seq])
            
            # 가장 확률이 높은 토큰 선택
            sampled_token_index = np.argmax(output_tokens[0, -1, :])
            result.append(sampled_token_index)
            
            if sampled_token_index == end_token:
                break
            
            # 다음 입력 준비
            target_seq = np.array([[sampled_token_index]])
        
        return result

print("\n5. Seq2Seq 모델 (번역/요약)")
print("-" * 35)

# Seq2Seq 모델 생성
seq2seq = SimpleSeq2Seq(input_vocab_size=1000, output_vocab_size=1000)
print(f"Encoder 파라미터 수: {seq2seq.encoder.count_params():,}")
print(f"Decoder 파라미터 수: {seq2seq.decoder.count_params():,}")

# =====================================================
# 6. 실전 챗봇 프로젝트
# =====================================================

class SimpleChatbot:
    """간단한 규칙 기반 + ML 챗봇"""
    
    def __init__(self):
        self.intents = {
            'greeting': {
                'patterns': ['hello', 'hi', 'hey', 'good morning', 'good evening'],
                'responses': ['Hello! How can I help you?', 'Hi there!', 'Hey! What can I do for you?']
            },
            'goodbye': {
                'patterns': ['bye', 'goodbye', 'see you', 'quit', 'exit'],
                'responses': ['Goodbye!', 'See you later!', 'Have a great day!']
            },
            'thanks': {
                'patterns': ['thank', 'thanks', 'appreciate'],
                'responses': ["You're welcome!", 'Happy to help!', 'My pleasure!']
            },
            'help': {
                'patterns': ['help', 'support', 'assist'],
                'responses': ['I can help you with various questions. What do you need?', 
                            'How can I assist you today?']
            },
            'weather': {
                'patterns': ['weather', 'temperature', 'rain', 'sunny'],
                'responses': ['I cannot provide real-time weather information, but you can check weather.com!',
                            'For weather updates, please check your local weather service.']
            },
            'ai': {
                'patterns': ['ai', 'artificial intelligence', 'machine learning', 'deep learning'],
                'responses': ['AI is fascinating! It includes machine learning, deep learning, and more.',
                            'Artificial Intelligence is transforming how we interact with technology.']
            }
        }
        
        self.conversation_history = []
        self.context_window = 3
        
    def preprocess_input(self, text: str) -> str:
        """입력 전처리"""
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        return text
    
    def classify_intent(self, text: str) -> str:
        """의도 분류"""
        text = self.preprocess_input(text)
        words = text.split()
        
        best_intent = 'unknown'
        best_score = 0
        
        for intent, data in self.intents.items():
            score = 0
            for pattern in data['patterns']:
                if pattern in text:
                    score += 1
                for word in words:
                    if pattern in word or word in pattern:
                        score += 0.5
            
            if score > best_score:
                best_score = score
                best_intent = intent
        
        return best_intent if best_score > 0 else 'unknown'
    
    def generate_response(self, user_input: str) -> str:
        """응답 생성"""
        # 대화 기록 추가
        self.conversation_history.append(('user', user_input))
        
        # 의도 분류
        intent = self.classify_intent(user_input)
        
        if intent in self.intents:
            response = random.choice(self.intents[intent]['responses'])
        else:
            # 기본 응답
            default_responses = [
                "I'm not sure I understand. Could you rephrase that?",
                "That's interesting! Tell me more.",
                "I see. What else would you like to know?",
                "Let me think about that. Meanwhile, is there anything else I can help with?"
            ]
            response = random.choice(default_responses)
        
        # 응답 기록
        self.conversation_history.append(('bot', response))
        
        return response
    
    def get_context(self) -> str:
        """대화 컨텍스트 반환"""
        recent_history = self.conversation_history[-self.context_window*2:]
        context = []
        for speaker, message in recent_history:
            context.append(f"{speaker.upper()}: {message}")
        return '\n'.join(context)
    
    def chat_session(self):
        """대화 세션"""
        print("\n=== 챗봇 대화 시작 (종료: 'quit' 입력) ===\n")
        
        while True:
            user_input = input("You: ")
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                response = self.generate_response(user_input)
                print(f"Bot: {response}")
                break
            
            response = self.generate_response(user_input)
            print(f"Bot: {response}")
            
            # 컨텍스트 유지
            if len(self.conversation_history) > self.context_window * 4:
                self.conversation_history = self.conversation_history[-self.context_window*2:]

print("\n6. 실전 챗봇 프로젝트")
print("-" * 25)

# 챗봇 생성 및 테스트
chatbot = SimpleChatbot()

# 샘플 대화 시뮬레이션
test_conversations = [
    "Hello!",
    "Can you help me with machine learning?",
    "What's the weather like?",
    "Thanks for your help",
    "Goodbye"
]

print("챗봇 대화 시뮬레이션:")
print("-" * 40)

for user_input in test_conversations:
    print(f"User: {user_input}")
    response = chatbot.generate_response(user_input)
    print(f"Bot: {response}\n")

# =====================================================
# 7. 언어 모델 평가 및 성능 비교
# =====================================================

print("\n7. 언어 모델 평가 및 성능 비교")
print("-" * 40)

class LanguageModelEvaluator:
    """언어 모델 평가 클래스"""
    
    @staticmethod
    def calculate_bleu_score(reference: List[str], candidate: List[str]) -> float:
        """BLEU 점수 계산 (간단한 버전)"""
        ref_ngrams = Counter()
        cand_ngrams = Counter()
        
        # Unigram부터 4-gram까지
        for n in range(1, 5):
            for i in range(len(reference) - n + 1):
                ref_ngrams[tuple(reference[i:i+n])] += 1
            
            for i in range(len(candidate) - n + 1):
                cand_ngrams[tuple(candidate[i:i+n])] += 1
        
        # Precision 계산
        matches = 0
        total = 0
        
        for ngram, count in cand_ngrams.items():
            matches += min(count, ref_ngrams.get(ngram, 0))
            total += count
        
        if total == 0:
            return 0.0
        
        precision = matches / total
        
        # Brevity penalty
        brevity_penalty = min(1.0, np.exp(1 - len(reference) / len(candidate))) if candidate else 0
        
        return precision * brevity_penalty
    
    @staticmethod
    def diversity_score(texts: List[str]) -> Dict[str, float]:
        """텍스트 다양성 점수"""
        all_words = []
        all_bigrams = []
        all_trigrams = []
        
        for text in texts:
            words = text.split()
            all_words.extend(words)
            
            for i in range(len(words) - 1):
                all_bigrams.append(tuple(words[i:i+2]))
            
            for i in range(len(words) - 2):
                all_trigrams.append(tuple(words[i:i+3]))
        
        scores = {
            'unigram_diversity': len(set(all_words)) / len(all_words) if all_words else 0,
            'bigram_diversity': len(set(all_bigrams)) / len(all_bigrams) if all_bigrams else 0,
            'trigram_diversity': len(set(all_trigrams)) / len(all_trigrams) if all_trigrams else 0
        }
        
        return scores

# 평가 수행
evaluator = LanguageModelEvaluator()

# 샘플 생성 텍스트들
generated_texts = [
    "machine learning is very powerful",
    "deep learning models are amazing",
    "natural language processing is interesting",
    "artificial intelligence will change everything"
]

# 다양성 점수
diversity = evaluator.diversity_score(generated_texts)
print("생성 텍스트 다양성 점수:")
for metric, score in diversity.items():
    print(f"  {metric}: {score:.3f}")

# BLEU 점수 예시
reference = "the cat sat on the mat".split()
candidates = [
    "the cat sat on the mat".split(),
    "the cat is on the mat".split(),
    "a dog played in park".split()
]

print("\nBLEU 점수:")
for i, candidate in enumerate(candidates):
    bleu = evaluator.calculate_bleu_score(reference, candidate)
    print(f"  Candidate {i+1}: {bleu:.3f} - {' '.join(candidate)}")

# 모델 비교 차트
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. 모델 복잡도 비교
model_names = ['N-gram', 'RNN', 'LSTM', 'Transformer']
parameters = [1000, 50000, 150000, 500000]  # 예시 파라미터 수

axes[0, 0].bar(model_names, parameters, color=['skyblue', 'lightgreen', 'salmon', 'gold'])
axes[0, 0].set_ylabel('Parameters')
axes[0, 0].set_title('Model Complexity Comparison')
axes[0, 0].set_yscale('log')

# 2. 생성 품질 비교
quality_scores = [0.6, 0.75, 0.85, 0.92]  # 예시 품질 점수

axes[0, 1].bar(model_names, quality_scores, color=['skyblue', 'lightgreen', 'salmon', 'gold'])
axes[0, 1].set_ylabel('Quality Score')
axes[0, 1].set_title('Generation Quality Comparison')
axes[0, 1].set_ylim(0, 1)

# 3. 훈련 시간 비교
training_times = [1, 10, 15, 30]  # 분 단위

axes[1, 0].bar(model_names, training_times, color=['skyblue', 'lightgreen', 'salmon', 'gold'])
axes[1, 0].set_ylabel('Training Time (minutes)')
axes[1, 0].set_title('Training Time Comparison')

# 4. 특성 비교 테이블
axes[1, 1].axis('off')

comparison_data = [
    ['Model', 'Speed', 'Quality', 'Memory'],
    ['N-gram', 'Fast', 'Low', 'Low'],
    ['RNN', 'Medium', 'Medium', 'Medium'],
    ['LSTM', 'Slow', 'High', 'High'],
    ['Transformer', 'Slow', 'Very High', 'Very High']
]

table = axes[1, 1].table(cellText=comparison_data[1:],
                        colLabels=comparison_data[0],
                        cellLoc='center',
                        loc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.5)

plt.suptitle('Language Model Comparison', fontsize=16)
plt.tight_layout()
plt.show()

# =====================================================
# Week 12 총정리
# =====================================================

print("\n" + "="*60)
print("Week 12: Language Models and Text Generation 완료!")
print("="*60)

summary = """
이번 주차에서 학습한 내용:

1. N-gram 언어 모델:
   - N-gram 확률 계산
   - 백오프와 스무딩
   - Perplexity 평가

2. RNN 기반 언어 모델:
   - LSTM/GRU 언어 모델
   - 문자/단어 수준 모델링
   - 시퀀스 예측

3. Transformer 언어 모델:
   - Self-attention 메커니즘
   - 위치 인코딩
   - GPT-style 아키텍처

4. 텍스트 생성 전략:
   - Greedy search
   - Beam search
   - Top-k/Top-p sampling
   - Temperature 조절

5. Seq2Seq 모델:
   - Encoder-Decoder 구조
   - Teacher forcing
   - 번역/요약 응용

6. 실전 챗봇 프로젝트:
   - 의도 분류
   - 응답 생성
   - 대화 관리

7. 평가 지표:
   - BLEU 점수
   - Perplexity
   - 다양성 점수

Phase 3: Natural Language Processing이 완료되었습니다!
다음은 Phase 4: Reinforcement Learning입니다.
"""

print(summary)