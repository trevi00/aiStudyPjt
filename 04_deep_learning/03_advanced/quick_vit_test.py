"""
Vision Transformer 빠른 테스트: 패치 기반 이미지 분류
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("Vision Transformer 기초 - 패치 기반 분류 빠른 테스트")
print("=" * 50)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    
    print(f"TensorFlow {tf.__version__} 사용")
    
    # 1. 패치 임베딩 구현
    print("\n[1] 패치 임베딩 구현...")
    
    class PatchLayer(layers.Layer):
        def __init__(self, patch_size):
            super().__init__()
            self.patch_size = patch_size
            
        def call(self, images):
            batch_size = tf.shape(images)[0]
            patches = tf.image.extract_patches(
                images=images,
                sizes=[1, self.patch_size, self.patch_size, 1],
                strides=[1, self.patch_size, self.patch_size, 1],
                rates=[1, 1, 1, 1],
                padding="VALID",
            )
            patch_dims = patches.shape[-1]
            patches = tf.reshape(patches, [batch_size, -1, patch_dims])
            return patches
    
    # 테스트 이미지
    img_size = 32
    patch_size = 4
    test_images = tf.random.normal((2, img_size, img_size, 3))
    
    patch_layer = PatchLayer(patch_size)
    patches = patch_layer(test_images)
    num_patches = patches.shape[1]
    
    print(f"   원본 이미지: {test_images.shape}")
    print(f"   패치 형태: {patches.shape}")
    print(f"   패치 개수: {num_patches} = {img_size//patch_size}×{img_size//patch_size}")
    
    # 2. 간단한 ViT 블록 구현
    print("\n[2] 간단한 ViT 블록...")
    
    class SimpleViTBlock(layers.Layer):
        def __init__(self, embed_dim, num_heads):
            super().__init__()
            self.embed_dim = embed_dim
            self.num_heads = num_heads
            
            # 멀티헤드 어텐션
            self.attention = layers.MultiHeadAttention(
                num_heads=num_heads, 
                key_dim=embed_dim // num_heads
            )
            
            # MLP
            self.mlp = models.Sequential([
                layers.Dense(embed_dim * 2, activation='gelu'),
                layers.Dense(embed_dim)
            ])
            
            # 레이어 정규화
            self.layernorm1 = layers.LayerNormalization()
            self.layernorm2 = layers.LayerNormalization()
            
        def call(self, x):
            # Self-attention + 잔차 연결
            attn_out = self.attention(x, x)
            x = self.layernorm1(x + attn_out)
            
            # MLP + 잔차 연결
            mlp_out = self.mlp(x)
            x = self.layernorm2(x + mlp_out)
            
            return x
    
    # 3. 미니 ViT 모델 구축
    print("\n[3] 미니 ViT 모델 구축...")
    
    def build_mini_vit(img_size=32, patch_size=4, num_classes=10, embed_dim=64):
        """미니 ViT 모델"""
        num_patches = (img_size // patch_size) ** 2
        
        inputs = layers.Input(shape=(img_size, img_size, 3))
        
        # 패치 임베딩
        patches = PatchLayer(patch_size)(inputs)
        patch_dim = patches.shape[-1]
        
        # 선형 투영
        patches = layers.Dense(embed_dim)(patches)
        
        # 위치 임베딩
        positions = layers.Lambda(lambda x: tf.range(start=0, limit=num_patches, delta=1))(inputs)
        pos_embedding = layers.Embedding(num_patches, embed_dim)(positions)
        patches = layers.Add()([patches, pos_embedding])
        
        # 클래스 토큰 추가 (간단한 방법)
        class_token = layers.Dense(embed_dim)(layers.Lambda(lambda x: tf.ones((tf.shape(x)[0], 1, 1)))(inputs))
        patches = layers.Concatenate(axis=1)([class_token, patches])
        
        # ViT 블록들
        x = patches
        for _ in range(2):  # 2개 블록
            x = SimpleViTBlock(embed_dim, num_heads=4)(x)
        
        # 분류 헤드 (클래스 토큰만 사용)
        class_token_final = x[:, 0]  # 첫 번째 토큰
        outputs = layers.Dense(num_classes, activation='softmax')(class_token_final)
        
        model = models.Model(inputs, outputs)
        return model
    
    model = build_mini_vit()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])
    
    print(f"   모델 파라미터: {model.count_params():,}")
    
    # 4. 간단한 데이터셋 준비
    print("\n[4] 데이터 준비...")
    
    # CIFAR-10 일부 사용
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    
    # 작은 서브셋
    x_train_small = x_train[:500].astype('float32') / 255.0
    y_train_small = y_train[:500].flatten()
    x_test_small = x_test[:100].astype('float32') / 255.0
    y_test_small = y_test[:100].flatten()
    
    print(f"   훈련 데이터: {x_train_small.shape}")
    print(f"   테스트 데이터: {x_test_small.shape}")
    
    # 5. 모델 훈련
    print("\n[5] 모델 훈련...")
    
    history = model.fit(
        x_train_small, y_train_small,
        epochs=5,
        batch_size=16,
        validation_data=(x_test_small, y_test_small),
        verbose=1
    )
    
    test_acc = model.evaluate(x_test_small, y_test_small, verbose=0)[1]
    print(f"   최종 테스트 정확도: {test_acc:.4f}")
    
    # 6. CNN 비교 모델
    print("\n[6] CNN 비교 모델...")
    
    def build_simple_cnn():
        """간단한 CNN 모델"""
        model = models.Sequential([
            layers.Conv2D(32, 3, activation='relu', input_shape=(32, 32, 3)),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation='relu'),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dense(10, activation='softmax')
        ])
        return model
    
    cnn_model = build_simple_cnn()
    cnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', 
                      metrics=['accuracy'])
    
    cnn_history = cnn_model.fit(
        x_train_small, y_train_small,
        epochs=5,
        batch_size=16,
        validation_data=(x_test_small, y_test_small),
        verbose=0
    )
    
    cnn_test_acc = cnn_model.evaluate(x_test_small, y_test_small, verbose=0)[1]
    
    print(f"   ViT 정확도: {test_acc:.4f}")
    print(f"   CNN 정확도: {cnn_test_acc:.4f}")
    
    # 7. 패치 시각화
    print("\n[7] 패치 분할 시각화...")
    
    sample_image = x_test_small[0]
    sample_patches = patch_layer(sample_image[None, :, :, :])
    sample_patches_reshaped = tf.reshape(
        sample_patches[0], 
        (num_patches, patch_size, patch_size, 3)
    )
    
    print(f"   패치 개수: {num_patches}")
    print(f"   각 패치 크기: {patch_size}×{patch_size}")
    
    # 8. 어텐션 분석 (간단 버전)
    print("\n[8] ViT 특성 분석...")
    
    # 클래스별 예측 분포
    predictions = model.predict(x_test_small, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    
    class_counts = np.bincount(predicted_classes, minlength=10)
    
    print("   클래스별 예측 분포:")
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    for i, (name, count) in enumerate(zip(class_names, class_counts)):
        print(f"     {i}: {name:<10} - {count}개")
    
    # 9. 결과 시각화
    print("\n[9] 결과 시각화...")
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    
    # 원본 이미지
    axes[0, 0].imshow(sample_image)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # 패치들 (처음 8개)
    for i in range(8):
        row = (i // 3) + 1 if i < 6 else 2
        col = (i % 3) if i < 6 else i - 6
        
        if i < num_patches:
            axes[row, col].imshow(sample_patches_reshaped[i])
            axes[row, col].set_title(f'Patch {i+1}')
            axes[row, col].axis('off')
    
    # 훈련 과정
    axes[0, 1].plot(history.history['accuracy'], label='ViT Train')
    axes[0, 1].plot(history.history['val_accuracy'], label='ViT Val')
    axes[0, 1].plot(cnn_history.history['accuracy'], '--', label='CNN Train')
    axes[0, 1].plot(cnn_history.history['val_accuracy'], '--', label='CNN Val')
    axes[0, 1].set_title('Training Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 모델 비교
    models = ['ViT', 'CNN']
    accuracies = [test_acc, cnn_test_acc]
    parameters = [model.count_params(), cnn_model.count_params()]
    
    axes[0, 2].bar(models, accuracies, color=['blue', 'orange'], alpha=0.7)
    axes[0, 2].set_title('Model Comparison')
    axes[0, 2].set_ylabel('Accuracy')
    axes[0, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('quick_vit_test.png')
    print("   quick_vit_test.png 저장 완료")
    
    # 10. ViT vs CNN 특성 비교
    print("\n[10] ViT vs CNN 특성 비교...")
    
    print("   [처리 방식]")
    print("   - CNN: 지역적 합성곱 → 전역적 특징")
    print("   - ViT: 패치 기반 → 전역적 어텐션")
    
    print("\n   [귀납적 편향]")
    print("   - CNN: 지역성, 변환 등변성")
    print("   - ViT: 적은 귀납적 편향")
    
    print("\n   [데이터 요구량]")
    print("   - CNN: 적은 데이터로도 학습 가능")
    print("   - ViT: 대용량 데이터에서 진가 발휘")
    
    print("\n   [계산 복잡도]")
    print(f"   - ViT: O(n²) (n = 패치 수 = {num_patches})")
    print("   - CNN: O(n) (지역적 연결)")
    
    print("\n   [해석 가능성]")
    print("   - CNN: 특징 맵 시각화")
    print("   - ViT: 어텐션 가중치 시각화")
    
    # 성능 요약
    improvement = (test_acc - cnn_test_acc) / cnn_test_acc * 100
    param_ratio = model.count_params() / cnn_model.count_params()
    
    print(f"\n   [성능 요약]")
    print(f"   - ViT 정확도: {test_acc:.4f}")
    print(f"   - CNN 정확도: {cnn_test_acc:.4f}")
    print(f"   - 성능 차이: {improvement:+.1f}%")
    print(f"   - 파라미터 비율: {param_ratio:.1f}x")
    
    print("\n" + "=" * 50)
    print("[완료] Vision Transformer 테스트 성공!")
    print("=" * 50)
    print("생성된 파일: quick_vit_test.png")
    print(f"ViT 성능: {test_acc:.3f} 정확도")
    print(f"CNN 대비: {improvement:+.1f}% 차이")
    print(f"핵심 구현: 패치임베딩 + Self-Attention + 클래스토큰")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()