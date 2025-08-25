"""
Simple ViT 테스트: 컨볼루션 기반 패치 임베딩
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("Simple ViT 테스트 - 컨볼루션 기반 패치 처리")
print("=" * 50)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    
    print(f"TensorFlow {tf.__version__} 사용")
    
    # 1. 간단한 패치 기반 모델
    print("\n[1] 패치 기반 ViT 구현...")
    
    def create_simple_vit_model(img_size=32, patch_size=4, num_classes=10, embed_dim=64):
        """간단한 ViT 모델"""
        inputs = layers.Input(shape=(img_size, img_size, 3))
        
        # 패치 임베딩 (Conv2D 사용)
        patch_embed = layers.Conv2D(
            embed_dim, 
            kernel_size=patch_size, 
            strides=patch_size,
            padding='valid'
        )(inputs)
        
        # (batch, h/patch_size, w/patch_size, embed_dim) -> (batch, num_patches, embed_dim)
        batch_size = tf.shape(patch_embed)[0]
        patches = layers.Reshape((-1, embed_dim))(patch_embed)
        
        # 위치 임베딩
        num_patches = (img_size // patch_size) ** 2
        positions = tf.range(start=0, limit=num_patches, delta=1)
        pos_embedding = layers.Embedding(num_patches, embed_dim)(positions)
        
        # 위치 임베딩을 배치 차원으로 확장
        pos_embedding = tf.expand_dims(pos_embedding, 0)
        pos_embedding = tf.tile(pos_embedding, [batch_size, 1, 1])
        
        # 패치 + 위치 임베딩
        encoded_patches = patches + pos_embedding
        
        # 트랜스포머 블록 (간단 버전)
        # 멀티헤드 어텐션
        attention_output = layers.MultiHeadAttention(
            num_heads=4, key_dim=embed_dim//4
        )(encoded_patches, encoded_patches)
        
        # 잔차 연결 + 정규화
        x1 = layers.LayerNormalization()(encoded_patches + attention_output)
        
        # Feed Forward
        ffn = layers.Dense(embed_dim * 2, activation='relu')(x1)
        ffn = layers.Dense(embed_dim)(ffn)
        
        # 잔차 연결 + 정규화
        x2 = layers.LayerNormalization()(x1 + ffn)
        
        # 글로벌 평균 풀링 (클래스 토큰 대신)
        pooled = layers.GlobalAveragePooling1D()(x2)
        
        # 분류 헤드
        outputs = layers.Dense(num_classes, activation='softmax')(pooled)
        
        model = models.Model(inputs, outputs)
        return model
    
    model = create_simple_vit_model()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', 
                  metrics=['accuracy'])
    
    print(f"   모델 파라미터: {model.count_params():,}")
    
    # 2. 데이터 준비
    print("\n[2] CIFAR-10 데이터 준비...")
    
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    
    # 정규화
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    y_train = y_train.flatten()
    y_test = y_test.flatten()
    
    # 작은 서브셋 사용
    x_train_small = x_train[:1000]
    y_train_small = y_train[:1000]
    x_test_small = x_test[:200] 
    y_test_small = y_test[:200]
    
    print(f"   훈련 데이터: {x_train_small.shape}")
    print(f"   테스트 데이터: {x_test_small.shape}")
    
    # 3. 패치 시각화
    print("\n[3] 패치 분할 시각화...")
    
    sample_img = x_test_small[0]
    patch_size = 4
    
    # 수동으로 패치 분할
    patches = []
    for i in range(0, 32, patch_size):
        for j in range(0, 32, patch_size):
            patch = sample_img[i:i+patch_size, j:j+patch_size]
            patches.append(patch)
    
    print(f"   추출된 패치 수: {len(patches)}")
    
    # 4. 모델 훈련
    print("\n[4] ViT 모델 훈련...")
    
    history = model.fit(
        x_train_small, y_train_small,
        epochs=5,
        batch_size=32,
        validation_data=(x_test_small, y_test_small),
        verbose=1
    )
    
    vit_acc = model.evaluate(x_test_small, y_test_small, verbose=0)[1]
    print(f"   ViT 정확도: {vit_acc:.4f}")
    
    # 5. CNN 비교
    print("\n[5] CNN 모델 비교...")
    
    cnn_model = models.Sequential([
        layers.Conv2D(32, 3, activation='relu', input_shape=(32, 32, 3)),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    
    cnn_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', 
                      metrics=['accuracy'])
    
    cnn_history = cnn_model.fit(
        x_train_small, y_train_small,
        epochs=5,
        batch_size=32,
        validation_data=(x_test_small, y_test_small),
        verbose=0
    )
    
    cnn_acc = cnn_model.evaluate(x_test_small, y_test_small, verbose=0)[1]
    
    print(f"   ViT 정확도: {vit_acc:.4f}")
    print(f"   CNN 정확도: {cnn_acc:.4f}")
    
    # 6. 어텐션 분석 (간접적)
    print("\n[6] 특징 분석...")
    
    # 중간 레이어 출력 확인
    intermediate_model = models.Model(
        inputs=model.input,
        outputs=model.layers[5].output  # 어텐션 이후
    )
    
    sample_features = intermediate_model.predict(x_test_small[0:1], verbose=0)
    print(f"   중간 특징 맵 형태: {sample_features.shape}")
    
    # 패치별 활성화 분석
    patch_activations = np.mean(sample_features[0], axis=-1)
    print(f"   패치별 평균 활성화: {patch_activations.shape}")
    
    # 7. 결과 시각화
    print("\n[7] 결과 시각화...")
    
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    
    # 원본 이미지
    axes[0, 0].imshow(sample_img)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # 패치들 (처음 11개)
    for i in range(11):
        row = i // 4
        col = (i % 4) if row < 2 else (i % 4) + 1
        
        if i < len(patches):
            axes[row, col].imshow(patches[i])
            axes[row, col].set_title(f'Patch {i+1}')
            axes[row, col].axis('off')
    
    # 훈련 과정
    axes[0, 1].plot(history.history['accuracy'], label='ViT Train')
    axes[0, 1].plot(history.history['val_accuracy'], label='ViT Val')
    axes[0, 1].plot(cnn_history.history['accuracy'], '--', label='CNN Train')  
    axes[0, 1].plot(cnn_history.history['val_accuracy'], '--', label='CNN Val')
    axes[0, 1].set_title('Accuracy Comparison')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 패치 활성화 히트맵
    activation_map = patch_activations.reshape(8, 8)
    im = axes[2, 3].imshow(activation_map, cmap='viridis')
    axes[2, 3].set_title('Patch Activations')
    plt.colorbar(im, ax=axes[2, 3])
    
    plt.tight_layout()
    plt.savefig('simple_vit_test.png')
    print("   simple_vit_test.png 저장 완료")
    
    # 8. ViT 특성 요약
    print("\n[8] ViT vs CNN 특성 요약...")
    
    improvement = (vit_acc - cnn_acc) / cnn_acc * 100
    param_ratio = model.count_params() / cnn_model.count_params()
    
    print("   [아키텍처 차이]")
    print("   - ViT: 패치 → 임베딩 → 어텐션")
    print("   - CNN: 컨볼루션 → 풀링 → 완전연결")
    
    print("\n   [수용 영역]")
    print("   - ViT: 전체 이미지 (글로벌)")
    print("   - CNN: 지역적 → 점진적 확장")
    
    print("\n   [성능 비교]")
    print(f"   - ViT 정확도: {vit_acc:.4f}")
    print(f"   - CNN 정확도: {cnn_acc:.4f}")
    print(f"   - 성능 차이: {improvement:+.1f}%")
    print(f"   - 파라미터 비율: {param_ratio:.1f}x")
    
    print("\n   [패치 기반 처리]")
    print(f"   - 이미지 크기: 32×32")
    print(f"   - 패치 크기: 4×4")
    print(f"   - 패치 개수: 64 (8×8 그리드)")
    print(f"   - 임베딩 차원: 64")
    
    print("\n   [어텐션 특성]")
    print("   - 모든 패치 간 상호작용")
    print("   - 병렬 처리 가능")
    print("   - 장거리 의존성 모델링")
    
    # 9. 실제 vs 이론 비교
    print("\n[9] 이론 vs 실제 성능...")
    
    print("   [이론적 장점]")
    print("   - 더 나은 확장성")
    print("   - 글로벌 컨텍스트")
    print("   - 적은 귀납적 편향")
    
    print("   [실제 결과]")
    if vit_acc > cnn_acc:
        print("   - ViT가 CNN보다 우수")
    else:
        print("   - CNN이 ViT보다 우수 (작은 데이터셋)")
    print("   - 대용량 데이터에서 ViT 진가 발휘")
    
    print("\n" + "=" * 50)
    print("[완료] Simple ViT 테스트 성공!")
    print("=" * 50)
    print("생성된 파일: simple_vit_test.png")
    print(f"ViT 성능: {vit_acc:.3f} 정확도")
    print(f"CNN 대비: {improvement:+.1f}% 차이")
    print(f"패치 처리: 64개 패치로 분할")
    print("핵심 구현: Conv2D 패치임베딩 + MultiHeadAttention")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()