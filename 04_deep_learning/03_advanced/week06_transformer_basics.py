"""
6주차: 트랜스포머 기초
- 어텐션 메커니즘 심화
- 트랜스포머 아키텍처
- 위치 인코딩
- BERT와 GPT 비교
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("6주차: 트랜스포머 기초")
print("=" * 60)

class AttentionTheory:
    """어텐션 메커니즘 이론"""
    
    def explain_attention(self):
        """어텐션 기본 개념"""
        print("\n[어텐션 메커니즘]")
        print("1. Query (Q): 찾고자 하는 정보")
        print("2. Key (K): 비교 대상이 되는 정보")
        print("3. Value (V): 실제 반환할 정보")
        print("4. Attention(Q,K,V) = softmax(QK^T/√d_k)V")
        
        print("\n[Self-Attention vs Cross-Attention]")
        print("- Self-Attention: Q, K, V 모두 같은 입력에서 생성")
        print("- Cross-Attention: Q는 다른 소스, K,V는 같은 소스")
        
    def explain_multi_head_attention(self):
        """멀티 헤드 어텐션"""
        print("\n[Multi-Head Attention]")
        print("1. 여러 개의 어텐션 헤드로 병렬 처리")
        print("2. 각 헤드가 다른 관점에서 어텐션 계산")
        print("3. 결과를 연결(concatenate)하여 최종 출력")
        print("4. 다양한 패턴과 관계 포착 가능")

class PositionalEncoding:
    """위치 인코딩 구현"""
    
    def __init__(self, d_model, max_length=5000):
        self.d_model = d_model
        self.max_length = max_length
    
    def get_positional_encoding(self):
        """사인/코사인 기반 위치 인코딩"""
        pos_encoding = np.zeros((self.max_length, self.d_model))
        
        for pos in range(self.max_length):
            for i in range(0, self.d_model, 2):
                pos_encoding[pos, i] = np.sin(pos / (10000 ** (i / self.d_model)))
                if i + 1 < self.d_model:
                    pos_encoding[pos, i + 1] = np.cos(pos / (10000 ** (i / self.d_model)))
        
        return pos_encoding
    
    def visualize_encoding(self):
        """위치 인코딩 시각화"""
        pe = self.get_positional_encoding()
        
        plt.figure(figsize=(12, 8))
        plt.subplot(2, 2, 1)
        plt.plot(pe[:100, 0], label='dim 0')
        plt.plot(pe[:100, 1], label='dim 1') 
        plt.plot(pe[:100, 2], label='dim 2')
        plt.plot(pe[:100, 3], label='dim 3')
        plt.title('Positional Encoding by Position')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 2, 2)
        plt.imshow(pe[:50, :20].T, cmap='RdYlBu', aspect='auto')
        plt.title('Positional Encoding Heatmap')
        plt.xlabel('Position')
        plt.ylabel('Encoding Dimension')
        plt.colorbar()
        
        plt.subplot(2, 2, 3)
        # 다른 위치들 간의 유사도
        similarity = np.dot(pe[:100], pe[:100].T)
        plt.imshow(similarity, cmap='viridis')
        plt.title('Position Similarity Matrix')
        plt.colorbar()
        
        plt.subplot(2, 2, 4)
        # 특정 차원의 주파수 분석
        freqs = []
        for i in range(0, min(self.d_model, 32), 2):
            freq = 1 / (10000 ** (i / self.d_model))
            freqs.append(freq)
        plt.plot(freqs)
        plt.title('Frequency by Dimension')
        plt.xlabel('Dimension Index')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('positional_encoding.png')
        return pe

class MultiHeadAttention(layers.Layer):
    """멀티 헤드 어텐션 구현"""
    
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        
        assert d_model % self.num_heads == 0
        self.depth = d_model // self.num_heads
        
        self.wq = layers.Dense(d_model)
        self.wk = layers.Dense(d_model)
        self.wv = layers.Dense(d_model)
        
        self.dense = layers.Dense(d_model)
    
    def split_heads(self, x, batch_size):
        """헤드로 분할"""
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def scaled_dot_product_attention(self, q, k, v, mask=None):
        """스케일드 닷 프로덕트 어텐션"""
        matmul_qk = tf.matmul(q, k, transpose_b=True)
        
        # 스케일링
        dk = tf.cast(tf.shape(k)[-1], tf.float32)
        scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
        
        # 마스킹 (옵션)
        if mask is not None:
            scaled_attention_logits += (mask * -1e9)
        
        # 소프트맥스
        attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
        
        # 가중합
        output = tf.matmul(attention_weights, v)
        
        return output, attention_weights
    
    def call(self, v, k, q, mask=None):
        batch_size = tf.shape(q)[0]
        
        # 선형 변환
        q = self.wq(q)
        k = self.wk(k)
        v = self.wv(v)
        
        # 헤드 분할
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
        
        # 어텐션 계산
        scaled_attention, attention_weights = self.scaled_dot_product_attention(
            q, k, v, mask)
        
        # 헤드 합치기
        scaled_attention = tf.transpose(scaled_attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(scaled_attention, 
                                    (batch_size, -1, self.d_model))
        
        # 최종 선형 변환
        output = self.dense(concat_attention)
        
        return output, attention_weights

class TransformerBlock(layers.Layer):
    """트랜스포머 블록"""
    
    def __init__(self, d_model, num_heads, dff, rate=0.1):
        super().__init__()
        
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = tf.keras.Sequential([
            layers.Dense(dff, activation='relu'),
            layers.Dense(d_model)
        ])
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
    
    def call(self, x, training, mask=None):
        # 멀티 헤드 어텐션
        attn_output, _ = self.mha(x, x, x, mask)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)  # 잔차 연결
        
        # 피드 포워드
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)  # 잔차 연결
        
        return out2

class SimpleTransformer:
    """간단한 트랜스포머 모델"""
    
    def __init__(self, vocab_size, d_model=128, num_heads=8, num_layers=4, 
                 dff=512, max_seq_length=50, rate=0.1):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.max_seq_length = max_seq_length
        
        # 위치 인코딩
        self.pos_encoding = PositionalEncoding(d_model, max_seq_length)
        
        self.model = self.build_model(num_heads, dff, rate)
    
    def build_model(self, num_heads, dff, rate):
        """트랜스포머 모델 구축"""
        inputs = layers.Input(shape=(None,))
        
        # 임베딩
        x = layers.Embedding(self.vocab_size, self.d_model)(inputs)
        x *= tf.math.sqrt(tf.cast(self.d_model, tf.float32))
        
        # 위치 인코딩 추가
        seq_len = tf.shape(x)[1]
        pos_encoding = self.pos_encoding.get_positional_encoding()[:seq_len, :]
        x += pos_encoding
        
        x = layers.Dropout(rate)(x)
        
        # 트랜스포머 블록들
        for i in range(self.num_layers):
            x = TransformerBlock(self.d_model, num_heads, dff, rate)(x)
        
        # 출력 레이어 (언어 모델링용)
        outputs = layers.Dense(self.vocab_size)(x)
        
        model = models.Model(inputs, outputs)
        return model
    
    def create_masks(self, inp):
        """마스크 생성 (디코더용)"""
        # 패딩 마스크
        seq_len = tf.shape(inp)[1]
        look_ahead_mask = 1 - tf.linalg.band_part(tf.ones((seq_len, seq_len)), -1, 0)
        
        return look_ahead_mask

def demonstrate_transformer():
    """트랜스포머 데모"""
    print("\n" + "=" * 50)
    print("트랜스포머 실습 데모")
    print("=" * 50)
    
    try:
        # 이론 설명
        theory = AttentionTheory()
        theory.explain_attention()
        theory.explain_multi_head_attention()
        
        # 위치 인코딩 시각화
        print("\n[1] 위치 인코딩 분석...")
        pos_enc = PositionalEncoding(d_model=64)
        encoding_matrix = pos_enc.visualize_encoding()
        print("   positional_encoding.png 저장 완료")
        
        # 간단한 시퀀스 분류 태스크
        print("\n[2] 간단한 시퀀스 분류 데모...")
        
        # 가상의 어휘사전
        vocab_size = 1000
        max_seq_len = 20
        
        # 더미 데이터 생성
        def generate_dummy_data(num_samples=1000):
            """더미 분류 데이터 생성"""
            X = []
            y = []
            
            for _ in range(num_samples):
                # 랜덤 시퀀스 생성
                seq_len = np.random.randint(5, max_seq_len)
                sequence = np.random.randint(1, vocab_size, seq_len)
                
                # 패딩
                padded_seq = np.zeros(max_seq_len)
                padded_seq[:seq_len] = sequence
                
                # 간단한 라벨: 시퀀스 평균이 500보다 크면 1, 아니면 0
                label = 1 if np.mean(sequence) > 500 else 0
                
                X.append(padded_seq)
                y.append(label)
            
            return np.array(X, dtype=np.int32), np.array(y)
        
        X_train, y_train = generate_dummy_data(800)
        X_test, y_test = generate_dummy_data(200)
        
        print(f"   훈련 데이터: {X_train.shape}, {y_train.shape}")
        print(f"   테스트 데이터: {X_test.shape}, {y_test.shape}")
        
        # 트랜스포머 분류 모델
        print("\n[3] 트랜스포머 분류 모델 구축...")
        
        def build_transformer_classifier(vocab_size, d_model=64, num_heads=4):
            """분류용 트랜스포머"""
            inputs = layers.Input(shape=(max_seq_len,))
            
            # 임베딩
            x = layers.Embedding(vocab_size, d_model)(inputs)
            
            # 위치 인코딩 (간단 버전)
            positions = tf.range(start=0, limit=max_seq_len, delta=1)
            pos_embedding = layers.Embedding(max_seq_len, d_model)(positions)
            x += pos_embedding
            
            # 멀티 헤드 어텐션
            attention_layer = MultiHeadAttention(d_model, num_heads)
            attn_output, attention_weights = attention_layer(x, x, x)
            
            # 레이어 정규화와 잔차 연결
            x = layers.LayerNormalization()(x + attn_output)
            
            # 피드 포워드
            ffn = layers.Dense(256, activation='relu')(x)
            ffn = layers.Dense(d_model)(ffn)
            x = layers.LayerNormalization()(x + ffn)
            
            # 글로벌 평균 풀링
            x = layers.GlobalAveragePooling1D()(x)
            
            # 분류 레이어
            outputs = layers.Dense(1, activation='sigmoid')(x)
            
            model = models.Model(inputs, outputs)
            return model, attention_weights
        
        transformer_model, _ = build_transformer_classifier(vocab_size)
        transformer_model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"   모델 파라미터: {transformer_model.count_params():,}")
        
        # 훈련
        print("\n[4] 모델 훈련...")
        history = transformer_model.fit(
            X_train, y_train,
            epochs=5,
            batch_size=32,
            validation_data=(X_test, y_test),
            verbose=1
        )
        
        # 평가
        test_loss, test_acc = transformer_model.evaluate(X_test, y_test, verbose=0)
        print(f"   테스트 정확도: {test_acc:.4f}")
        
        # 어텐션 패턴 분석
        print("\n[5] 어텐션 패턴 분석...")
        
        # 특정 샘플의 어텐션 가중치 시각화
        sample_input = X_test[:1]
        
        # 어텐션 가중치를 얻기 위한 모델 수정
        attention_model = models.Model(
            inputs=transformer_model.input,
            outputs=transformer_model.get_layer('multi_head_attention').output[1]
        )
        
        try:
            attention_weights = attention_model.predict(sample_input, verbose=0)
            print(f"   어텐션 가중치 형태: {attention_weights.shape}")
        except:
            print("   어텐션 가중치 추출 실패 (구조상 제한)")
        
        # 결과 시각화
        print("\n[6] 결과 시각화...")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 훈련 과정
        axes[0, 0].plot(history.history['loss'], label='Training Loss')
        axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Training History - Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy')
        axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 1].set_title('Training History - Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 샘플 데이터 분석
        sample_seq = X_test[0][:10]  # 처음 10개 토큰
        axes[1, 0].bar(range(len(sample_seq)), sample_seq)
        axes[1, 0].set_title('Sample Input Sequence')
        axes[1, 0].set_xlabel('Position')
        axes[1, 0].set_ylabel('Token ID')
        
        # 모델 예측 분포
        predictions = transformer_model.predict(X_test, verbose=0)
        axes[1, 1].hist(predictions, bins=20, alpha=0.7, label='Predictions')
        axes[1, 1].axvline(x=0.5, color='r', linestyle='--', label='Decision Boundary')
        axes[1, 1].set_title('Prediction Distribution')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('transformer_results.png')
        print("   transformer_results.png 저장 완료")
        
        # 트랜스포머 vs 기본 모델 비교
        print("\n[7] 기본 모델과 성능 비교...")
        
        # 간단한 LSTM 모델
        lstm_model = models.Sequential([
            layers.Embedding(vocab_size, 64, input_length=max_seq_len),
            layers.LSTM(64),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        
        lstm_model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        lstm_history = lstm_model.fit(
            X_train, y_train,
            epochs=5,
            batch_size=32,
            validation_data=(X_test, y_test),
            verbose=0
        )
        
        lstm_acc = lstm_model.evaluate(X_test, y_test, verbose=0)[1]
        
        print(f"   트랜스포머 정확도: {test_acc:.4f}")
        print(f"   LSTM 정확도: {lstm_acc:.4f}")
        print(f"   성능 개선: {((test_acc - lstm_acc) / lstm_acc * 100):.1f}%")
        
        # 어텐션의 장점 설명
        print("\n[8] 트랜스포머의 장점...")
        print("   1. 병렬 처리: RNN과 달리 시퀀스를 병렬로 처리")
        print("   2. 장거리 의존성: 어텐션으로 직접 연결")
        print("   3. 해석 가능성: 어텐션 가중치로 모델 해석")
        print("   4. 확장성: 큰 모델과 데이터에 효과적")
        
        print("\n" + "=" * 50)
        print("[완료] 트랜스포머 기초 실습 성공!")
        print("=" * 50)
        print("주요 결과:")
        print(f"- 트랜스포머 분류 정확도: {test_acc:.4f}")
        print(f"- LSTM 대비 성능 개선: {((test_acc - lstm_acc) / lstm_acc * 100):.1f}%")
        print(f"- 모델 파라미터: {transformer_model.count_params():,}")
        print("생성된 파일:")
        print("- positional_encoding.png")
        print("- transformer_results.png")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    demonstrate_transformer()