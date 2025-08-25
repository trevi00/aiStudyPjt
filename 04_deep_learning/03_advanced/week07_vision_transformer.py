"""
7주차: Vision Transformer (ViT)
- ViT (Vision Transformer) 아키텍처
- 패치 임베딩과 위치 인코딩
- 하이브리드 아키텍처
- DETR과 객체 탐지
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("7주차: Vision Transformer (ViT)")
print("=" * 60)

class ViTTheory:
    """Vision Transformer 이론"""
    
    def explain_vit_concept(self):
        """ViT 기본 개념 설명"""
        print("\n[Vision Transformer 개념]")
        print("1. 이미지를 패치로 분할")
        print("2. 각 패치를 1D 벡터로 변환 (패치 임베딩)")
        print("3. 위치 정보 추가 (위치 임베딩)")
        print("4. 트랜스포머 인코더로 처리")
        print("5. 분류 토큰 ([CLS])으로 최종 예측")
        
        print("\n[CNN vs ViT]")
        print("- CNN: 지역적 특징 추출, 귀납적 편향")
        print("- ViT: 전역적 관계 모델링, 적은 귀납적 편향")
        print("- ViT: 대용량 데이터에서 CNN보다 우수한 성능")
        
    def explain_patch_embedding(self):
        """패치 임베딩 설명"""
        print("\n[패치 임베딩 과정]")
        print("1. 이미지 크기: H×W×C")
        print("2. 패치 크기: P×P")
        print("3. 패치 개수: (H/P) × (W/P)")
        print("4. 각 패치: P×P×C → D 차원 벡터로 변환")
        print("5. 선형 투영으로 임베딩 차원 맞춤")

class PatchEmbedding(layers.Layer):
    """패치 임베딩 레이어"""
    
    def __init__(self, img_size=224, patch_size=16, num_patches=196, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.embed_dim = embed_dim
        
        # 패치 추출을 위한 Conv2D (커널 크기 = 패치 크기, 스트라이드 = 패치 크기)
        self.projection = layers.Conv2D(
            embed_dim, 
            kernel_size=patch_size, 
            strides=patch_size,
            padding='valid'
        )
        
    def call(self, x):
        # x shape: (batch_size, img_size, img_size, channels)
        x = self.projection(x)  # (batch_size, num_patches_sqrt, num_patches_sqrt, embed_dim)
        batch_size = tf.shape(x)[0]
        x = tf.reshape(x, (batch_size, self.num_patches, self.embed_dim))
        return x
    
    def visualize_patches(self, image):
        """패치 분할 시각화"""
        patches = self.projection(image[None, :, :, :])
        patches = tf.reshape(patches, (-1, self.patch_size, self.patch_size, self.embed_dim))
        
        # 처음 몇 개 패치 시각화
        num_show = min(16, patches.shape[0])
        fig, axes = plt.subplots(4, 4, figsize=(8, 8))
        
        for i in range(num_show):
            row, col = i // 4, i % 4
            # 패치를 원래 이미지로 복원 (간단히 평균)
            patch_img = tf.reduce_mean(patches[i], axis=-1)
            axes[row, col].imshow(patch_img, cmap='gray')
            axes[row, col].set_title(f'Patch {i}')
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.savefig('vit_patches.png')
        return patches

class MultiHeadSelfAttention(layers.Layer):
    """멀티헤드 셀프 어텐션"""
    
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert embed_dim % num_heads == 0
        
        self.query_dense = layers.Dense(embed_dim)
        self.key_dense = layers.Dense(embed_dim)
        self.value_dense = layers.Dense(embed_dim)
        self.combine_heads = layers.Dense(embed_dim)
        
    def attention(self, query, key, value):
        """어텐션 계산"""
        score = tf.matmul(query, key, transpose_b=True)
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_score = score / tf.math.sqrt(dim_key)
        weights = tf.nn.softmax(scaled_score, axis=-1)
        output = tf.matmul(weights, value)
        return output, weights
    
    def separate_heads(self, x, batch_size):
        """헤드 분리"""
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.head_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        
        # Q, K, V 계산
        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)
        
        # 멀티헤드로 분리
        query = self.separate_heads(query, batch_size)
        key = self.separate_heads(key, batch_size)
        value = self.separate_heads(value, batch_size)
        
        # 어텐션 적용
        attention_output, attention_weights = self.attention(query, key, value)
        
        # 헤드 결합
        attention_output = tf.transpose(attention_output, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(
            attention_output, 
            (batch_size, -1, self.embed_dim)
        )
        
        # 최종 변환
        output = self.combine_heads(concat_attention)
        
        return output, attention_weights

class TransformerBlock(layers.Layer):
    """트랜스포머 블록"""
    
    def __init__(self, embed_dim, num_heads, mlp_dim, dropout=0.1):
        super().__init__()
        
        self.attention = MultiHeadSelfAttention(embed_dim, num_heads)
        self.mlp = tf.keras.Sequential([
            layers.Dense(mlp_dim, activation='gelu'),
            layers.Dropout(dropout),
            layers.Dense(embed_dim),
            layers.Dropout(dropout)
        ])
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout = layers.Dropout(dropout)
        
    def call(self, encoded_patches, training=None):
        # 멀티헤드 어텐션
        attention_output, attention_weights = self.attention(encoded_patches)
        attention_output = self.dropout(attention_output, training=training)
        
        # 첫 번째 잔차 연결과 레이어 정규화
        x1 = self.layernorm1(encoded_patches + attention_output)
        
        # MLP
        x2 = self.mlp(x1, training=training)
        
        # 두 번째 잔차 연결과 레이어 정규화
        encoded_patches = self.layernorm2(x1 + x2)
        
        return encoded_patches, attention_weights

class VisionTransformer(models.Model):
    """Vision Transformer 모델"""
    
    def __init__(self, img_size=224, patch_size=16, num_classes=10, 
                 embed_dim=768, num_heads=12, mlp_dim=3072, 
                 num_layers=12, dropout=0.1):
        super().__init__()
        
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim
        
        # 패치 임베딩
        self.patch_embedding = PatchEmbedding(
            img_size, patch_size, self.num_patches, embed_dim)
        
        # 클래스 토큰
        self.class_token = self.add_weight(
            shape=(1, 1, embed_dim),
            initializer='random_normal',
            trainable=True,
            name='class_token'
        )
        
        # 위치 임베딩
        self.position_embedding = layers.Embedding(
            input_dim=self.num_patches + 1,  # +1 for class token
            output_dim=embed_dim
        )
        
        # 트랜스포머 블록들
        self.transformer_blocks = [
            TransformerBlock(embed_dim, num_heads, mlp_dim, dropout)
            for _ in range(num_layers)
        ]
        
        # 분류 헤드
        self.mlp_head = tf.keras.Sequential([
            layers.LayerNormalization(epsilon=1e-6),
            layers.Dense(num_classes)
        ])
        
    def call(self, inputs, training=None):
        batch_size = tf.shape(inputs)[0]
        
        # 패치 임베딩
        patches = self.patch_embedding(inputs)  # (batch_size, num_patches, embed_dim)
        
        # 클래스 토큰 추가
        class_tokens = tf.broadcast_to(self.class_token, (batch_size, 1, self.embed_dim))
        patches = tf.concat([class_tokens, patches], axis=1)
        
        # 위치 임베딩 추가
        positions = tf.range(start=0, limit=self.num_patches + 1, delta=1)
        position_embeddings = self.position_embedding(positions)
        encoded = patches + position_embeddings
        
        # 트랜스포머 블록들 통과
        attention_weights_list = []
        for transformer in self.transformer_blocks:
            encoded, attention_weights = transformer(encoded, training=training)
            attention_weights_list.append(attention_weights)
        
        # 클래스 토큰으로 분류
        class_token_final = encoded[:, 0]  # 첫 번째 토큰이 클래스 토큰
        logits = self.mlp_head(class_token_final)
        
        return logits, attention_weights_list

def create_mini_vit(num_classes=10):
    """작은 ViT 모델 생성"""
    return VisionTransformer(
        img_size=32,      # CIFAR-10 크기
        patch_size=4,     # 작은 패치
        num_classes=num_classes,
        embed_dim=128,    # 작은 임베딩
        num_heads=4,      # 적은 헤드 수
        mlp_dim=256,      # 작은 MLP
        num_layers=6,     # 적은 레이어
        dropout=0.1
    )

def demonstrate_vit():
    """ViT 데모 실행"""
    print("\n" + "=" * 50)
    print("Vision Transformer 실습 데모")
    print("=" * 50)
    
    try:
        # 이론 설명
        theory = ViTTheory()
        theory.explain_vit_concept()
        theory.explain_patch_embedding()
        
        # 간단한 데이터로 테스트
        print("\n[1] 패치 임베딩 테스트...")
        
        # 테스트 이미지 (32x32x3, CIFAR-10 크기)
        test_image = tf.random.normal((32, 32, 3))
        
        # 패치 임베딩 생성
        patch_embed = PatchEmbedding(img_size=32, patch_size=4, 
                                    num_patches=64, embed_dim=128)
        
        # 패치 임베딩 적용
        patches = patch_embed(test_image[None, :, :, :])
        print(f"   원본 이미지: {test_image.shape}")
        print(f"   패치 임베딩: {patches.shape}")
        print(f"   패치 개수: {32//4 * 32//4} = 64")
        
        # 패치 시각화
        patch_vis = patch_embed.visualize_patches(test_image)
        print("   vit_patches.png 저장 완료")
        
        # Mini ViT 모델 테스트
        print("\n[2] Mini ViT 모델 생성...")
        
        model = create_mini_vit(num_classes=10)
        
        # 더미 입력으로 모델 빌드
        dummy_input = tf.random.normal((2, 32, 32, 3))
        outputs, attention_weights = model(dummy_input)
        
        print(f"   모델 출력: {outputs.shape}")
        print(f"   어텐션 레이어 수: {len(attention_weights)}")
        print(f"   총 파라미터: {model.count_params():,}")
        
        # CIFAR-10 데이터로 간단한 훈련
        print("\n[3] CIFAR-10 데이터 준비...")
        
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        
        # 데이터 전처리
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        
        # 작은 subset으로 테스트
        x_train_small = x_train[:1000]
        y_train_small = y_train[:1000].flatten()
        x_test_small = x_test[:200]
        y_test_small = y_test[:200].flatten()
        
        print(f"   훈련 데이터: {x_train_small.shape}")
        print(f"   테스트 데이터: {x_test_small.shape}")
        
        # 모델 컴파일
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy']
        )
        
        print("\n[4] 모델 훈련...")
        
        # 짧은 훈련
        history = model.fit(
            x_train_small, y_train_small,
            batch_size=16,
            epochs=3,
            validation_data=(x_test_small, y_test_small),
            verbose=1
        )
        
        # 평가
        test_loss, test_acc = model.evaluate(x_test_small, y_test_small, verbose=0)
        print(f"   테스트 정확도: {test_acc:.4f}")
        
        # 어텐션 시각화
        print("\n[5] 어텐션 시각화...")
        
        # 테스트 샘플 하나로 어텐션 분석
        sample_image = x_test_small[0:1]
        sample_outputs, sample_attention = model(sample_image)
        
        # 첫 번째 레이어의 어텐션 가중치
        first_attention = sample_attention[0][0]  # (num_heads, seq_len, seq_len)
        
        print(f"   어텐션 가중치 형태: {first_attention.shape}")
        
        # CNN과 비교
        print("\n[6] CNN과 성능 비교...")
        
        # 간단한 CNN 모델
        cnn_model = tf.keras.Sequential([
            layers.Conv2D(32, 3, activation='relu', input_shape=(32, 32, 3)),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation='relu'),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation='relu'),
            layers.GlobalAveragePooling2D(),
            layers.Dense(64, activation='relu'),
            layers.Dense(10)
        ])
        
        cnn_model.compile(
            optimizer='adam',
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy']
        )
        
        # CNN 훈련
        cnn_history = cnn_model.fit(
            x_train_small, y_train_small,
            batch_size=16,
            epochs=3,
            validation_data=(x_test_small, y_test_small),
            verbose=0
        )
        
        cnn_test_loss, cnn_test_acc = cnn_model.evaluate(x_test_small, y_test_small, verbose=0)
        
        print(f"   ViT 정확도: {test_acc:.4f}")
        print(f"   CNN 정확도: {cnn_test_acc:.4f}")
        print(f"   ViT 파라미터: {model.count_params():,}")
        print(f"   CNN 파라미터: {cnn_model.count_params():,}")
        
        # 결과 시각화
        print("\n[7] 결과 시각화...")
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 훈련 과정
        axes[0, 0].plot(history.history['loss'], label='ViT Train')
        axes[0, 0].plot(history.history['val_loss'], label='ViT Val')
        axes[0, 0].plot(cnn_history.history['loss'], label='CNN Train', linestyle='--')
        axes[0, 0].plot(cnn_history.history['val_loss'], label='CNN Val', linestyle='--')
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(history.history['accuracy'], label='ViT Train')
        axes[0, 1].plot(history.history['val_accuracy'], label='ViT Val')
        axes[0, 1].plot(cnn_history.history['accuracy'], label='CNN Train', linestyle='--')
        axes[0, 1].plot(cnn_history.history['val_accuracy'], label='CNN Val', linestyle='--')
        axes[0, 1].set_title('Training Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 샘플 이미지
        axes[0, 2].imshow(sample_image[0])
        axes[0, 2].set_title('Sample CIFAR-10 Image')
        axes[0, 2].axis('off')
        
        # 어텐션 맵 (평균)
        avg_attention = tf.reduce_mean(first_attention, axis=0)  # 헤드 평균
        cls_attention = avg_attention[0, 1:]  # 클래스 토큰이 패치들에 주는 어텐션
        
        # 8x8 그리드로 reshape (64 패치 = 8x8)
        attention_map = tf.reshape(cls_attention, (8, 8))
        
        axes[1, 0].imshow(attention_map, cmap='viridis')
        axes[1, 0].set_title('Class Token Attention')
        axes[1, 0].colorbar
        
        # 모델 비교
        models_comp = ['ViT', 'CNN']
        accuracies = [test_acc, cnn_test_acc]
        params = [model.count_params(), cnn_model.count_params()]
        
        axes[1, 1].bar(models_comp, accuracies, color=['blue', 'orange'], alpha=0.7)
        axes[1, 1].set_title('Model Accuracy Comparison')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 파라미터 비교
        axes[1, 2].bar(models_comp, params, color=['blue', 'orange'], alpha=0.7)
        axes[1, 2].set_title('Parameter Count')
        axes[1, 2].set_ylabel('Parameters')
        axes[1, 2].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        
        plt.tight_layout()
        plt.savefig('vit_comparison.png')
        print("   vit_comparison.png 저장 완료")
        
        # ViT의 특징 분석
        print("\n[8] ViT 특징 분석...")
        
        print("   [패치 기반 처리]")
        print(f"   - 이미지를 {64}개 패치로 분할")
        print(f"   - 각 패치는 {4}×{4} 픽셀")
        print(f"   - 패치당 {128}차원 임베딩")
        
        print("\n   [어텐션 특성]")
        print(f"   - {model.embed_dim//model.num_heads}차원 × {4}헤드")
        print(f"   - 전체 {model.num_patches + 1}개 토큰 간 어텐션")
        print(f"   - 최대 어텐션 거리: 무제한")
        
        print("\n   [CNN과의 차이]")
        print("   - CNN: 지역적 → 전역적 특징 추출")
        print("   - ViT: 처음부터 전역적 관계 모델링")
        print("   - ViT: 더 많은 데이터 필요, 더 좋은 확장성")
        
        print("\n" + "=" * 50)
        print("[완료] Vision Transformer 실습 성공!")
        print("=" * 50)
        print("주요 결과:")
        print(f"- ViT 정확도: {test_acc:.4f}")
        print(f"- CNN과 비교: {test_acc:.4f} vs {cnn_test_acc:.4f}")
        print(f"- ViT 파라미터: {model.count_params():,}")
        print(f"- 패치 개수: {64} (8×8 그리드)")
        print("생성된 파일:")
        print("- vit_patches.png")
        print("- vit_comparison.png")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    demonstrate_vit()