"""
9주차: 멀티모달 학습
- 이미지-텍스트 임베딩
- CLIP과 대조 학습
- 비전-언어 사전 훈련
- 멀티모달 퓨전 기법
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("9주차: 멀티모달 학습")
print("=" * 60)

class MultimodalTheory:
    """멀티모달 학습 이론"""
    
    def explain_multimodal_concept(self):
        """멀티모달 학습 기본 개념"""
        print("\n[멀티모달 학습이란?]")
        print("1. 여러 양식의 데이터를 동시에 활용")
        print("2. 텍스트 + 이미지 + 오디오 + 기타")
        print("3. 각 양식 간의 상관관계 학습")
        print("4. 더 풍부한 표현 학습 가능")
        
        print("\n[주요 응용 분야]")
        print("- 이미지 캡셔닝: 이미지 → 텍스트 생성")
        print("- 시각 질의응답: 이미지 + 질문 → 답변")
        print("- 멀티모달 검색: 텍스트로 이미지 검색")
        print("- 감정 분석: 텍스트 + 얼굴 표정")
        
    def explain_clip(self):
        """CLIP과 대조 학습 설명"""
        print("\n[CLIP (Contrastive Language-Image Pre-training)]")
        print("1. 이미지-텍스트 쌍을 대조 학습으로 훈련")
        print("2. 같은 의미의 이미지-텍스트는 가깝게")
        print("3. 다른 의미의 이미지-텍스트는 멀게")
        print("4. Zero-shot 분류 성능 우수")
        
        print("\n[대조 학습 (Contrastive Learning)]")
        print("- InfoNCE Loss 사용")
        print("- Positive pairs: 매칭되는 이미지-텍스트")
        print("- Negative pairs: 매칭되지 않는 조합")
        print("- 배치 내에서 효율적으로 학습")

class SimpleTextEncoder:
    """간단한 텍스트 인코더"""
    
    def __init__(self, vocab_size=1000, embed_dim=128, max_length=20):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_length = max_length
        
        # 간단한 단어 사전 (예시)
        self.word_to_idx = {
            'cat': 1, 'dog': 2, 'bird': 3, 'fish': 4, 'car': 5,
            'bike': 6, 'tree': 7, 'flower': 8, 'house': 9, 'sky': 10,
            'water': 11, 'food': 12, 'animal': 13, 'cute': 14, 'big': 15,
            'small': 16, 'red': 17, 'blue': 18, 'green': 19, 'black': 20
        }
        
        self.model = self.build_encoder()
    
    def build_encoder(self):
        """텍스트 인코더 구축"""
        inputs = layers.Input(shape=(self.max_length,))
        
        # 임베딩 레이어
        x = layers.Embedding(self.vocab_size, self.embed_dim)(inputs)
        
        # 간단한 LSTM
        x = layers.LSTM(self.embed_dim)(x)
        
        # 정규화
        x = layers.LayerNormalization()(x)
        
        model = models.Model(inputs, x)
        return model
    
    def encode_text(self, text_list):
        """텍스트를 인코딩"""
        sequences = []
        for text in text_list:
            # 간단한 토크나이징
            words = text.lower().split()
            sequence = [self.word_to_idx.get(word, 0) for word in words]
            
            # 패딩
            if len(sequence) > self.max_length:
                sequence = sequence[:self.max_length]
            else:
                sequence += [0] * (self.max_length - len(sequence))
            
            sequences.append(sequence)
        
        sequences = np.array(sequences)
        return self.model.predict(sequences, verbose=0)

class SimpleImageEncoder:
    """간단한 이미지 인코더"""
    
    def __init__(self, embed_dim=128):
        self.embed_dim = embed_dim
        self.model = self.build_encoder()
    
    def build_encoder(self):
        """이미지 인코더 구축"""
        inputs = layers.Input(shape=(32, 32, 3))
        
        # 간단한 CNN
        x = layers.Conv2D(32, 3, activation='relu')(inputs)
        x = layers.MaxPooling2D()(x)
        
        x = layers.Conv2D(64, 3, activation='relu')(x)
        x = layers.MaxPooling2D()(x)
        
        x = layers.Conv2D(128, 3, activation='relu')(x)
        x = layers.GlobalAveragePooling2D()(x)
        
        # 임베딩 차원으로 프로젝션
        x = layers.Dense(self.embed_dim)(x)
        x = layers.LayerNormalization()(x)
        
        model = models.Model(inputs, x)
        return model
    
    def encode_images(self, images):
        """이미지를 인코딩"""
        return self.model.predict(images, verbose=0)

class SimpleCLIP:
    """간단한 CLIP 모델"""
    
    def __init__(self, embed_dim=128, temperature=0.07):
        self.embed_dim = embed_dim
        self.temperature = temperature
        
        # 인코더들
        self.text_encoder = SimpleTextEncoder(embed_dim=embed_dim)
        self.image_encoder = SimpleImageEncoder(embed_dim=embed_dim)
        
        # 대조 학습용 프로젝션 헤드
        self.text_projection = self.build_projection()
        self.image_projection = self.build_projection()
        
        # 결합 모델
        self.model = self.build_clip_model()
    
    def build_projection(self):
        """프로젝션 헤드"""
        inputs = layers.Input(shape=(self.embed_dim,))
        x = layers.Dense(self.embed_dim, activation='relu')(inputs)
        x = layers.Dense(self.embed_dim)(x)
        x = tf.nn.l2_normalize(x, axis=1)  # L2 정규화
        return models.Model(inputs, x)
    
    def build_clip_model(self):
        """CLIP 모델 구축"""
        # 입력
        image_input = layers.Input(shape=(32, 32, 3), name='image')
        text_input = layers.Input(shape=(20,), name='text')
        
        # 인코딩
        image_features = self.image_encoder.model(image_input)
        text_features = self.text_encoder.model(text_input)
        
        # 프로젝션
        image_embeddings = self.image_projection(image_features)
        text_embeddings = self.text_projection(text_features)
        
        model = models.Model(
            inputs=[image_input, text_input],
            outputs=[image_embeddings, text_embeddings]
        )
        
        return model
    
    def contrastive_loss(self, image_embeddings, text_embeddings):
        """대조 손실 함수"""
        # 코사인 유사도 계산
        logits = tf.matmul(image_embeddings, text_embeddings, transpose_b=True)
        logits = logits / self.temperature
        
        batch_size = tf.shape(logits)[0]
        labels = tf.range(batch_size)
        
        # 이미지→텍스트, 텍스트→이미지 양방향 손실
        loss_i2t = tf.reduce_mean(
            tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=labels, logits=logits
            )
        )
        loss_t2i = tf.reduce_mean(
            tf.nn.sparse_softmax_cross_entropy_with_logits(
                labels=labels, logits=tf.transpose(logits)
            )
        )
        
        return (loss_i2t + loss_t2i) / 2

class MultimodalFusion:
    """멀티모달 퓨전 기법들"""
    
    @staticmethod
    def early_fusion(image_features, text_features):
        """초기 퓨전: 특징을 연결"""
        return tf.concat([image_features, text_features], axis=1)
    
    @staticmethod
    def late_fusion(image_pred, text_pred, weights=(0.5, 0.5)):
        """후기 퓨전: 예측 결과를 결합"""
        return weights[0] * image_pred + weights[1] * text_pred
    
    @staticmethod
    def attention_fusion(image_features, text_features, hidden_dim=64):
        """어텐션 기반 퓨전"""
        # 간단한 크로스 어텐션
        query = layers.Dense(hidden_dim)(text_features)
        key = layers.Dense(hidden_dim)(image_features)
        value = layers.Dense(hidden_dim)(image_features)
        
        # 어텐션 가중치 계산
        attention_scores = tf.matmul(query, key, transpose_b=True)
        attention_weights = tf.nn.softmax(attention_scores, axis=-1)
        
        # 가중합
        attended_features = tf.matmul(attention_weights, value)
        
        return attended_features

def generate_multimodal_data(num_samples=1000):
    """간단한 멀티모달 데이터 생성"""
    images = []
    texts = []
    labels = []
    
    # 카테고리 정의
    categories = [
        ('animal', ['cat', 'dog', 'bird'], [1, 0, 0, 1]),  # 빨강, 파랑 채널
        ('vehicle', ['car', 'bike'], [0, 1, 0, 1]),      # 초록, 파랑 채널  
        ('nature', ['tree', 'flower'], [0, 1, 1, 0]),    # 초록, 노랑 채널
    ]
    
    for i in range(num_samples):
        # 랜덤 카테고리 선택
        cat_name, words, color_pattern = categories[i % len(categories)]
        
        # 이미지 생성 (색상 패턴 기반)
        img = np.random.randn(32, 32, 3) * 0.1
        for j, intensity in enumerate(color_pattern[:3]):
            if intensity:
                img[:, :, j] += np.random.uniform(0.5, 1.0)
        
        img = np.clip(img, 0, 1)
        images.append(img)
        
        # 텍스트 생성
        word = np.random.choice(words)
        descriptors = ['cute', 'big', 'small']
        colors = ['red', 'blue', 'green']
        
        text = f"{np.random.choice(descriptors)} {word}"
        if np.random.random() > 0.5:
            text += f" {np.random.choice(colors)}"
        
        texts.append(text)
        labels.append(i % len(categories))
    
    return np.array(images), texts, np.array(labels)

def demonstrate_multimodal():
    """멀티모달 학습 데모"""
    print("\n" + "=" * 50)
    print("멀티모달 학습 실습 데모")
    print("=" * 50)
    
    try:
        # 이론 설명
        theory = MultimodalTheory()
        theory.explain_multimodal_concept()
        theory.explain_clip()
        
        # 1. 데이터 생성
        print("\n[1] 멀티모달 데이터 생성...")
        
        images, texts, labels = generate_multimodal_data(600)
        print(f"   이미지: {images.shape}")
        print(f"   텍스트: {len(texts)} 샘플")
        print(f"   카테고리: {len(np.unique(labels))}개")
        print(f"   예시 텍스트: {texts[:5]}")
        
        # 2. 개별 인코더 테스트
        print("\n[2] 개별 인코더 테스트...")
        
        # 텍스트 인코더
        text_encoder = SimpleTextEncoder()
        text_embeddings = text_encoder.encode_text(texts[:10])
        print(f"   텍스트 임베딩: {text_embeddings.shape}")
        
        # 이미지 인코더
        image_encoder = SimpleImageEncoder()
        image_embeddings = image_encoder.encode_images(images[:10])
        print(f"   이미지 임베딩: {image_embeddings.shape}")
        
        # 3. 간단한 CLIP 모델
        print("\n[3] 간단한 CLIP 모델 훈련...")
        
        clip_model = SimpleCLIP()
        
        # 텍스트를 시퀀스로 변환
        text_sequences = []
        for text in texts:
            words = text.lower().split()
            sequence = [clip_model.text_encoder.word_to_idx.get(word, 0) for word in words]
            # 패딩
            if len(sequence) > 20:
                sequence = sequence[:20]
            else:
                sequence += [0] * (20 - len(sequence))
            text_sequences.append(sequence)
        
        text_sequences = np.array(text_sequences)
        
        print(f"   CLIP 모델 파라미터: {clip_model.model.count_params():,}")
        
        # 간단한 훈련
        @tf.function
        def train_step(image_batch, text_batch):
            with tf.GradientTape() as tape:
                image_emb, text_emb = clip_model.model([image_batch, text_batch])
                loss = clip_model.contrastive_loss(image_emb, text_emb)
            
            gradients = tape.gradient(loss, clip_model.model.trainable_variables)
            return loss, gradients
        
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        
        # 훈련 루프
        batch_size = 32
        epochs = 5
        losses = []
        
        for epoch in range(epochs):
            epoch_losses = []
            
            for i in range(0, len(images), batch_size):
                batch_images = images[i:i+batch_size]
                batch_texts = text_sequences[i:i+batch_size]
                
                loss, gradients = train_step(batch_images, batch_texts)
                optimizer.apply_gradients(zip(gradients, clip_model.model.trainable_variables))
                epoch_losses.append(loss.numpy())
            
            avg_loss = np.mean(epoch_losses)
            losses.append(avg_loss)
            print(f"   Epoch {epoch+1}: Loss = {avg_loss:.4f}")
        
        print("   CLIP 훈련 완료")
        
        # 4. 멀티모달 분류기
        print("\n[4] 멀티모달 분류 모델...")
        
        def build_multimodal_classifier():
            """멀티모달 분류기 구축"""
            image_input = layers.Input(shape=(32, 32, 3))
            text_input = layers.Input(shape=(20,))
            
            # 특징 추출
            image_features = image_encoder.model(image_input)
            text_features = text_encoder.model(text_input)
            
            # 퓨전 (연결)
            fused = layers.Concatenate()([image_features, text_features])
            
            # 분류 헤드
            x = layers.Dense(64, activation='relu')(fused)
            x = layers.Dropout(0.5)(x)
            outputs = layers.Dense(3, activation='softmax')(x)  # 3개 카테고리
            
            model = models.Model([image_input, text_input], outputs)
            return model
        
        multimodal_classifier = build_multimodal_classifier()
        multimodal_classifier.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"   분류기 파라미터: {multimodal_classifier.count_params():,}")
        
        # 분류기 훈련
        split_idx = int(0.8 * len(images))
        
        train_images = images[:split_idx]
        train_texts = text_sequences[:split_idx]
        train_labels = labels[:split_idx]
        
        test_images = images[split_idx:]
        test_texts = text_sequences[split_idx:]
        test_labels = labels[split_idx:]
        
        history = multimodal_classifier.fit(
            [train_images, train_texts], train_labels,
            epochs=10,
            batch_size=32,
            validation_data=([test_images, test_texts], test_labels),
            verbose=1
        )
        
        # 평가
        test_acc = multimodal_classifier.evaluate(
            [test_images, test_texts], test_labels, verbose=0
        )[1]
        
        print(f"   멀티모달 분류 정확도: {test_acc:.4f}")
        
        # 5. 단일 모달 비교
        print("\n[5] 단일 모달과 비교...")
        
        # 이미지만 사용하는 분류기
        image_only_model = models.Sequential([
            image_encoder.model,
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(3, activation='softmax')
        ])
        
        image_only_model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        image_only_model.fit(
            train_images, train_labels,
            epochs=10,
            batch_size=32,
            verbose=0
        )
        
        image_only_acc = image_only_model.evaluate(test_images, test_labels, verbose=0)[1]
        
        # 텍스트만 사용하는 분류기
        text_only_model = models.Sequential([
            text_encoder.model,
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(3, activation='softmax')
        ])
        
        text_only_model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        text_only_model.fit(
            train_texts, train_labels,
            epochs=10,
            batch_size=32,
            verbose=0
        )
        
        text_only_acc = text_only_model.evaluate(test_texts, test_labels, verbose=0)[1]
        
        print(f"   이미지만 사용: {image_only_acc:.4f}")
        print(f"   텍스트만 사용: {text_only_acc:.4f}")
        print(f"   멀티모달: {test_acc:.4f}")
        
        # 6. 유사도 검색 데모
        print("\n[6] 이미지-텍스트 유사도 검색...")
        
        # CLIP으로 임베딩 추출
        sample_images = test_images[:10]
        sample_texts = test_texts[:10]
        
        img_emb, txt_emb = clip_model.model.predict([sample_images, sample_texts], verbose=0)
        
        # 유사도 행렬
        similarity_matrix = np.dot(img_emb, txt_emb.T)
        
        print("   이미지-텍스트 유사도 매트릭스 (상위 5x5):")
        print(similarity_matrix[:5, :5])
        
        # 가장 유사한 쌍 찾기
        best_matches = []
        for i in range(5):
            best_text_idx = np.argmax(similarity_matrix[i])
            best_matches.append((i, best_text_idx, similarity_matrix[i, best_text_idx]))
        
        print("\n   최고 매칭:")
        for img_idx, txt_idx, score in best_matches:
            print(f"   이미지 {img_idx} ↔ 텍스트 {txt_idx}: '{texts[txt_idx]}' (점수: {score:.3f})")
        
        # 7. 결과 시각화
        print("\n[7] 결과 시각화...")
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        
        # CLIP 학습 곡선
        axes[0, 0].plot(losses)
        axes[0, 0].set_title('CLIP Training Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Contrastive Loss')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 분류 정확도 비교
        methods = ['Image Only', 'Text Only', 'Multimodal']
        accuracies = [image_only_acc, text_only_acc, test_acc]
        colors = ['red', 'blue', 'green']
        
        axes[0, 1].bar(methods, accuracies, color=colors, alpha=0.7)
        axes[0, 1].set_title('Classification Accuracy Comparison')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 훈련 과정
        axes[0, 2].plot(history.history['accuracy'], label='Training')
        axes[0, 2].plot(history.history['val_accuracy'], label='Validation')
        axes[0, 2].set_title('Multimodal Training')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Accuracy')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # 샘플 이미지들
        for i in range(3):
            axes[1, i].imshow(sample_images[i])
            axes[1, i].set_title(f'Sample {i+1}')
            axes[1, i].axis('off')
        
        plt.tight_layout()
        plt.savefig('multimodal_learning_results.png')
        print("   multimodal_learning_results.png 저장 완료")
        
        # 8. 멀티모달 장점 분석
        print("\n[8] 멀티모달 학습의 장점...")
        
        improvement_over_image = (test_acc - image_only_acc) / image_only_acc * 100
        improvement_over_text = (test_acc - text_only_acc) / text_only_acc * 100
        
        print(f"   이미지 단독 대비 개선: {improvement_over_image:+.1f}%")
        print(f"   텍스트 단독 대비 개선: {improvement_over_text:+.1f}%")
        
        print("\n   [상호 보완 효과]")
        print("   - 이미지: 시각적 특징 (색상, 모양, 질감)")
        print("   - 텍스트: 의미적 특징 (카테고리, 속성)")
        print("   - 결합: 더 풍부한 표현 학습")
        
        print("\n   [실제 응용]")
        print("   - 이미지 검색: 자연어로 이미지 찾기")
        print("   - 캡셔닝: 이미지를 설명하는 텍스트 생성")
        print("   - VQA: 이미지에 대한 질문 답변")
        
        print("\n" + "=" * 50)
        print("[완료] 멀티모달 학습 실습 성공!")
        print("=" * 50)
        print("주요 결과:")
        print(f"- 멀티모달 분류 정확도: {test_acc:.4f}")
        print(f"- 이미지 단독 정확도: {image_only_acc:.4f}")
        print(f"- 텍스트 단독 정확도: {text_only_acc:.4f}")
        print(f"- CLIP 최종 손실: {losses[-1]:.4f}")
        print("생성된 파일:")
        print("- multimodal_learning_results.png")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    demonstrate_multimodal()