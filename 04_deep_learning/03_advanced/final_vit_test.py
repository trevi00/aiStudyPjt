"""
Final ViT 테스트: 완전한 Vision Transformer 구현
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("Final ViT 테스트 - 완전한 Vision Transformer")
print("=" * 50)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    
    print(f"TensorFlow {tf.__version__} 사용")
    
    # 1. 간단하지만 완전한 ViT 구현
    print("\n[1] 최종 ViT 모델 구현...")
    
    def create_final_vit(img_size=32, patch_size=4, num_classes=10, 
                        embed_dim=64, num_heads=4, num_layers=2):
        """최종 ViT 모델 - 모든 텐서 연산을 레이어로 래핑"""
        
        inputs = layers.Input(shape=(img_size, img_size, 3))
        
        # 패치 임베딩 (Conv2D 사용)
        patch_embed = layers.Conv2D(
            embed_dim, 
            kernel_size=patch_size, 
            strides=patch_size
        )(inputs)
        
        # Flatten to sequence
        num_patches = (img_size // patch_size) ** 2
        patches = layers.Reshape((num_patches, embed_dim))(patch_embed)
        
        # 위치 임베딩 (학습 가능한 파라미터)
        class PositionalEmbedding(layers.Layer):
            def __init__(self, num_patches, embed_dim):
                super().__init__()
                self.num_patches = num_patches
                self.embed_dim = embed_dim
                self.pos_emb = self.add_weight(
                    shape=(1, num_patches, embed_dim),
                    initializer='random_normal',
                    trainable=True
                )
            
            def call(self, x):
                return x + self.pos_emb
        
        patches = PositionalEmbedding(num_patches, embed_dim)(patches)
        
        # Transformer 블록들
        x = patches
        for _ in range(num_layers):
            # Multi-Head Attention
            attn_output = layers.MultiHeadAttention(
                num_heads=num_heads, 
                key_dim=embed_dim//num_heads
            )(x, x)
            x = layers.LayerNormalization()(x + attn_output)
            
            # Feed Forward Network
            ffn = layers.Dense(embed_dim * 2, activation='gelu')(x)
            ffn = layers.Dense(embed_dim)(ffn)
            x = layers.LayerNormalization()(x + ffn)
        
        # Global Average Pooling (클래스 토큰 대신)
        representation = layers.GlobalAveragePooling1D()(x)
        
        # Classification head
        outputs = layers.Dense(num_classes)(representation)
        
        model = models.Model(inputs, outputs)
        return model
    
    # 모델 생성
    vit_model = create_final_vit()
    vit_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    
    print(f"   ViT 파라미터: {vit_model.count_params():,}")
    
    # 2. CNN 비교 모델
    print("\n[2] CNN 비교 모델...")
    
    cnn_model = models.Sequential([
        layers.Conv2D(32, 3, activation='relu', input_shape=(32, 32, 3)),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        
        layers.Conv2D(64, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        
        layers.Conv2D(128, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),
        
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10)
    ])
    
    cnn_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    
    print(f"   CNN 파라미터: {cnn_model.count_params():,}")
    
    # 3. 데이터 준비
    print("\n[3] CIFAR-10 데이터 준비...")
    
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    
    # 정규화
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    y_train = y_train.flatten()
    y_test = y_test.flatten()
    
    # 작은 서브셋 (빠른 테스트용)
    x_train_small = x_train[:2000]
    y_train_small = y_train[:2000]
    x_test_small = x_test[:400]
    y_test_small = y_test[:400]
    
    print(f"   훈련 데이터: {x_train_small.shape}")
    print(f"   테스트 데이터: {x_test_small.shape}")
    
    # 4. 모델 훈련
    print("\n[4] 모델 훈련...")
    
    # ViT 훈련
    print("   ViT 훈련 중...")
    vit_history = vit_model.fit(
        x_train_small, y_train_small,
        epochs=8,
        batch_size=64,
        validation_data=(x_test_small, y_test_small),
        verbose=1
    )
    
    # CNN 훈련
    print("   CNN 훈련 중...")
    cnn_history = cnn_model.fit(
        x_train_small, y_train_small,
        epochs=8,
        batch_size=64,
        validation_data=(x_test_small, y_test_small),
        verbose=0
    )
    
    # 5. 결과 평가
    print("\n[5] 모델 평가...")
    
    vit_test_loss, vit_test_acc = vit_model.evaluate(x_test_small, y_test_small, verbose=0)
    cnn_test_loss, cnn_test_acc = cnn_model.evaluate(x_test_small, y_test_small, verbose=0)
    
    print(f"   ViT 테스트 정확도: {vit_test_acc:.4f}")
    print(f"   CNN 테스트 정확도: {cnn_test_acc:.4f}")
    
    # 6. 패치 시각화
    print("\n[6] 패치 분할 시각화...")
    
    sample_img = x_test_small[0]
    patch_size = 4
    
    # 패치 분할
    patches = []
    for i in range(0, 32, patch_size):
        for j in range(0, 32, patch_size):
            patch = sample_img[i:i+patch_size, j:j+patch_size]
            patches.append(patch)
    
    print(f"   총 패치 수: {len(patches)}")
    
    # 7. 특징 추출 및 분석
    print("\n[7] 특징 분석...")
    
    # ViT 중간 특징 추출
    vit_feature_model = models.Model(
        inputs=vit_model.input,
        outputs=vit_model.layers[-3].output  # GlobalAveragePooling1D 이전
    )
    
    sample_features = vit_feature_model.predict(x_test_small[0:1], verbose=0)
    print(f"   ViT 특징 형태: {sample_features.shape}")
    
    # CNN은 Sequential 모델이므로 다른 방식으로 특징 추출
    print(f"   CNN 최종 레이어 출력 분석...")
    
    # 8. 결과 시각화
    print("\n[8] 종합 결과 시각화...")
    
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    
    # 원본 이미지
    axes[0, 0].imshow(sample_img)
    axes[0, 0].set_title('CIFAR-10 Sample')
    axes[0, 0].axis('off')
    
    # 패치들 (일부)
    for i in range(9):
        row = i // 3
        col = (i % 3) + 1
        if row < 3 and i < len(patches):
            axes[row, col].imshow(patches[i])
            axes[row, col].set_title(f'Patch {i+1}')
            axes[row, col].axis('off')
    
    # 훈련 과정 - 손실
    axes[0, 1].plot(vit_history.history['loss'], label='ViT Train', color='blue')
    axes[0, 1].plot(vit_history.history['val_loss'], label='ViT Val', color='blue', linestyle='--')
    axes[0, 1].plot(cnn_history.history['loss'], label='CNN Train', color='red')
    axes[0, 1].plot(cnn_history.history['val_loss'], label='CNN Val', color='red', linestyle='--')
    axes[0, 1].set_title('Training Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 훈련 과정 - 정확도
    axes[0, 2].plot(vit_history.history['accuracy'], label='ViT Train', color='blue')
    axes[0, 2].plot(vit_history.history['val_accuracy'], label='ViT Val', color='blue', linestyle='--')
    axes[0, 2].plot(cnn_history.history['accuracy'], label='CNN Train', color='red')
    axes[0, 2].plot(cnn_history.history['val_accuracy'], label='CNN Val', color='red', linestyle='--')
    axes[0, 2].set_title('Training Accuracy')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 최종 성능 비교
    models_name = ['ViT', 'CNN']
    test_accs = [vit_test_acc, cnn_test_acc]
    params = [vit_model.count_params(), cnn_model.count_params()]
    
    axes[0, 3].bar(models_name, test_accs, color=['blue', 'red'], alpha=0.7)
    axes[0, 3].set_title('Test Accuracy')
    axes[0, 3].set_ylabel('Accuracy')
    axes[0, 3].grid(True, alpha=0.3)
    
    # 파라미터 수 비교
    axes[2, 0].bar(models_name, params, color=['blue', 'red'], alpha=0.7)
    axes[2, 0].set_title('Parameter Count')
    axes[2, 0].set_ylabel('Parameters')
    axes[2, 0].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    
    plt.tight_layout()
    plt.savefig('final_vit_comparison.png')
    print("   final_vit_comparison.png 저장 완료")
    
    # 9. 종합 분석
    print("\n[9] 종합 분석 결과...")
    
    improvement = (vit_test_acc - cnn_test_acc) / cnn_test_acc * 100
    param_ratio = vit_model.count_params() / cnn_model.count_params()
    
    print("   [아키텍처 특성]")
    print(f"   - ViT: {32//4}×{32//4} = 64개 패치로 처리")
    print(f"   - CNN: 3개 컨볼루션 블록 + 풀링")
    print(f"   - ViT 임베딩 차원: 64")
    print(f"   - MultiHead Attention: 4 헤드")
    
    print(f"\n   [성능 비교]")
    print(f"   - ViT 정확도: {vit_test_acc:.4f}")
    print(f"   - CNN 정확도: {cnn_test_acc:.4f}")
    print(f"   - 성능 차이: {improvement:+.1f}%")
    
    print(f"\n   [모델 복잡도]")
    print(f"   - ViT 파라미터: {vit_model.count_params():,}")
    print(f"   - CNN 파라미터: {cnn_model.count_params():,}")
    print(f"   - 파라미터 비율: {param_ratio:.2f}x")
    
    print(f"\n   [수렴 특성]")
    final_vit_loss = vit_history.history['val_loss'][-1]
    final_cnn_loss = cnn_history.history['val_loss'][-1]
    print(f"   - ViT 최종 검증 손실: {final_vit_loss:.4f}")
    print(f"   - CNN 최종 검증 손실: {final_cnn_loss:.4f}")
    
    # 10. ViT의 장단점 분석
    print("\n[10] ViT vs CNN 특성 정리...")
    
    print("   [ViT 장점]")
    print("   - 전역적 맥락 포착")
    print("   - 장거리 의존성 모델링") 
    print("   - 병렬 처리 효율성")
    print("   - 확장성 (대용량 데이터)")
    
    print("   [ViT 단점]")
    print("   - 작은 데이터셋에서 성능 제한")
    print("   - 더 많은 계산 자원 필요")
    print("   - 사전 훈련 의존성")
    
    print("   [CNN 장점]")  
    print("   - 지역성과 변환 불변성")
    print("   - 적은 데이터로 학습 가능")
    print("   - 계산 효율성")
    
    print("   [실험 결과 해석]")
    if vit_test_acc > cnn_test_acc:
        print("   - ViT가 소규모 데이터에서도 경쟁력 보임")
    else:
        print("   - 예상대로 CNN이 소규모 데이터에서 우수")
    print("   - 대규모 사전훈련시 ViT 진가 발휘 예상")
    
    print("\n" + "=" * 50)
    print("[완료] Final ViT 테스트 성공!")
    print("=" * 50)
    print("주요 성과:")
    print(f"[OK] ViT 구현 완료: {vit_test_acc:.3f} 정확도")
    print(f"[OK] CNN과 비교: {improvement:+.1f}% 성능차")
    print(f"[OK] 패치 처리: 64개 패치 (4×4 크기)")
    print(f"[OK] 어텐션 메커니즘: 4 헤드 MultiHeadAttention")
    print("생성 파일: final_vit_comparison.png")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()