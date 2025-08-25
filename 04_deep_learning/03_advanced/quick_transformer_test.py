"""
Transformer 빠른 테스트: 어텐션 메커니즘 기본
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("Transformer 기초 - 어텐션 메커니즘 빠른 테스트")
print("=" * 50)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    
    print(f"TensorFlow {tf.__version__} 사용")
    
    # 1. 간단한 어텐션 메커니즘 구현
    print("\n[1] 기본 어텐션 메커니즘...")
    
    def simple_attention(query, key, value):
        """간단한 어텐션 함수"""
        # Attention(Q,K,V) = softmax(QK^T)V
        scores = tf.matmul(query, key, transpose_b=True)
        attention_weights = tf.nn.softmax(scores, axis=-1)
        output = tf.matmul(attention_weights, value)
        return output, attention_weights
    
    # 테스트 데이터 생성
    seq_len, d_model = 8, 16
    batch_size = 2
    
    Q = tf.random.normal((batch_size, seq_len, d_model))
    K = tf.random.normal((batch_size, seq_len, d_model))  
    V = tf.random.normal((batch_size, seq_len, d_model))
    
    attention_output, weights = simple_attention(Q, K, V)
    
    print(f"   입력 형태: Q={Q.shape}, K={K.shape}, V={V.shape}")
    print(f"   출력 형태: {attention_output.shape}")
    print(f"   어텐션 가중치 형태: {weights.shape}")
    print(f"   가중치 합: {tf.reduce_sum(weights, axis=-1)[0, 0]:.4f} (1.0이어야 함)")
    
    # 2. 위치 인코딩 구현
    print("\n[2] 위치 인코딩...")
    
    def positional_encoding(position, d_model):
        """사인/코사인 위치 인코딩"""
        angle_rads = np.arange(position)[:, np.newaxis] / np.power(10000, 
            (2 * (np.arange(d_model)[np.newaxis, :] // 2)) / np.float32(d_model))
        
        # 짝수 인덱스에 사인 적용
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        # 홀수 인덱스에 코사인 적용  
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        
        return tf.cast(angle_rads, dtype=tf.float32)
    
    pos_encoding = positional_encoding(50, d_model)
    print(f"   위치 인코딩 형태: {pos_encoding.shape}")
    
    # 3. 간단한 트랜스포머 레이어
    print("\n[3] 트랜스포머 레이어 구현...")
    
    class SimpleTransformerLayer(layers.Layer):
        def __init__(self, d_model, num_heads):
            super().__init__()
            self.d_model = d_model
            self.num_heads = num_heads
            
            self.multi_head_attention = layers.MultiHeadAttention(
                num_heads=num_heads, key_dim=d_model//num_heads)
            self.ffn = models.Sequential([
                layers.Dense(d_model * 2, activation='relu'),
                layers.Dense(d_model)
            ])
            self.layernorm1 = layers.LayerNormalization()
            self.layernorm2 = layers.LayerNormalization()
        
        def call(self, x):
            # 멀티헤드 어텐션
            attn_output = self.multi_head_attention(x, x)
            x1 = self.layernorm1(x + attn_output)  # 잔차 연결
            
            # 피드포워드
            ffn_output = self.ffn(x1)
            x2 = self.layernorm2(x1 + ffn_output)  # 잔차 연결
            
            return x2
    
    # 트랜스포머 레이어 테스트
    transformer_layer = SimpleTransformerLayer(d_model=32, num_heads=4)
    test_input = tf.random.normal((2, 10, 32))
    output = transformer_layer(test_input)
    
    print(f"   트랜스포머 입력: {test_input.shape}")
    print(f"   트랜스포머 출력: {output.shape}")
    
    # 4. 간단한 시퀀스 투 시퀀스 모델
    print("\n[4] 간단한 seq2seq 모델...")
    
    vocab_size = 100
    max_length = 20
    embedding_dim = 64
    
    def create_simple_transformer(vocab_size, embedding_dim, num_heads=4):
        """간단한 트랜스포머 모델"""
        inputs = layers.Input(shape=(max_length,))
        
        # 임베딩 + 위치 인코딩
        x = layers.Embedding(vocab_size, embedding_dim)(inputs)
        x *= tf.math.sqrt(tf.cast(embedding_dim, tf.float32))
        
        # 위치 인코딩 추가 (학습 가능한 버전)
        positions = tf.range(start=0, limit=max_length, delta=1)
        pos_embeddings = layers.Embedding(max_length, embedding_dim)(positions)
        x += pos_embeddings
        
        # 트랜스포머 레이어
        for _ in range(2):  # 2개 레이어
            attention = layers.MultiHeadAttention(
                num_heads=num_heads, key_dim=embedding_dim//num_heads)
            attn_output = attention(x, x)
            x = layers.LayerNormalization()(x + attn_output)
            
            # Feed Forward
            ffn = models.Sequential([
                layers.Dense(embedding_dim * 2, activation='relu'),
                layers.Dense(embedding_dim)
            ])
            ffn_output = ffn(x)
            x = layers.LayerNormalization()(x + ffn_output)
        
        # 출력 레이어
        outputs = layers.Dense(vocab_size, activation='softmax')(x)
        
        model = models.Model(inputs, outputs)
        return model
    
    model = create_simple_transformer(vocab_size, embedding_dim)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])
    
    print(f"   모델 파라미터: {model.count_params():,}")
    
    # 5. 더미 데이터로 훈련 테스트
    print("\n[5] 더미 데이터 훈련...")
    
    # 간단한 시퀀스 생성 태스크 (다음 토큰 예측)
    def generate_dummy_data(num_samples=500):
        X, y = [], []
        for _ in range(num_samples):
            # 입력: 랜덤 시퀀스
            seq = np.random.randint(1, vocab_size-1, max_length)
            # 타겟: 한 칸 시프트 (다음 토큰 예측)
            target = np.concatenate([seq[1:], [vocab_size-1]])  # EOS 토큰
            X.append(seq)
            y.append(target)
        return np.array(X), np.array(y)
    
    X_train, y_train = generate_dummy_data(400)
    X_test, y_test = generate_dummy_data(100)
    
    print(f"   훈련 데이터: {X_train.shape}, {y_train.shape}")
    
    # 간단한 훈련
    history = model.fit(X_train, y_train,
                       epochs=3,
                       batch_size=16,
                       validation_data=(X_test, y_test),
                       verbose=1)
    
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"   테스트 정확도: {test_acc:.4f}")
    
    # 6. 어텐션 시각화
    print("\n[6] 결과 시각화...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # 위치 인코딩 시각화
    pe_vis = positional_encoding(50, 32)
    axes[0, 0].imshow(pe_vis[:20, :16].numpy().T, cmap='RdYlBu', aspect='auto')
    axes[0, 0].set_title('Positional Encoding')
    axes[0, 0].set_xlabel('Position')
    axes[0, 0].set_ylabel('Dimension')
    
    # 어텐션 가중치 시각화 (첫 번째 샘플)
    sample_weights = weights[0].numpy()
    axes[0, 1].imshow(sample_weights, cmap='Blues')
    axes[0, 1].set_title('Attention Weights')
    axes[0, 1].set_xlabel('Key Position')
    axes[0, 1].set_ylabel('Query Position')
    
    # 훈련 과정
    axes[1, 0].plot(history.history['loss'], label='Training Loss')
    axes[1, 0].plot(history.history['val_loss'], label='Validation Loss')
    axes[1, 0].set_title('Training Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 정확도 변화
    axes[1, 1].plot(history.history['accuracy'], label='Training Accuracy')
    axes[1, 1].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[1, 1].set_title('Training Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('quick_transformer_test.png')
    print("   quick_transformer_test.png 저장 완료")
    
    # 7. 어텐션 패턴 분석
    print("\n[7] 어텐션 패턴 분석...")
    
    # 특별한 패턴 생성 (반복 시퀀스)
    special_seq = np.array([1, 2, 3, 1, 2, 3, 1, 2])
    special_Q = tf.constant(special_seq, dtype=tf.float32)
    special_Q = tf.reshape(special_Q, (1, 8, 1))
    special_Q = tf.tile(special_Q, [1, 1, 16])  # d_model 크기로 확장
    
    # 이 시퀀스에 대한 self-attention
    special_K = special_V = special_Q
    special_output, special_weights = simple_attention(special_Q, special_K, special_V)
    
    print(f"   특별한 시퀀스: {special_seq}")
    print(f"   어텐션 패턴 최대값 위치: {np.argmax(special_weights[0].numpy(), axis=-1)}")
    
    # 8. 트랜스포머 핵심 개념 요약
    print("\n[8] 핵심 개념 요약...")
    print("   [Self-Attention 특징]")
    print("   - 시퀀스 내 모든 위치 간 직접 연결")
    print("   - 병렬 처리 가능")
    print("   - 가중치로 중요도 해석 가능")
    
    print("\n   [위치 인코딩]")
    print("   - 시퀀스 순서 정보 제공")
    print("   - 사인/코사인 함수로 고유한 패턴 생성")
    print("   - 모델이 위치를 구별할 수 있게 함")
    
    print("\n   [Multi-Head Attention]")
    print("   - 여러 관점에서 어텐션 계산")
    print("   - 다양한 관계 패턴 포착")
    print("   - 표현력 향상")
    
    print("\n   [잔차 연결 + 층 정규화]")
    print("   - 깊은 네트워크 훈련 안정화")
    print("   - 그래디언트 소실 문제 완화")
    
    # 성능 요약
    final_loss = history.history['loss'][-1]
    final_acc = history.history['accuracy'][-1]
    
    print(f"\n   [성능 요약]")
    print(f"   - 최종 훈련 손실: {final_loss:.4f}")
    print(f"   - 최종 훈련 정확도: {final_acc:.4f}")
    print(f"   - 테스트 정확도: {test_acc:.4f}")
    print(f"   - 모델 파라미터: {model.count_params():,}")
    
    print("\n" + "=" * 50)
    print("[완료] Transformer 기초 테스트 성공!")
    print("=" * 50)
    print("생성된 파일: quick_transformer_test.png")
    print(f"모델 성능: {test_acc:.3f} 정확도")
    print(f"총 파라미터: {model.count_params():,}")
    print("핵심 구현: Self-Attention + 위치인코딩 + Multi-Head")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()