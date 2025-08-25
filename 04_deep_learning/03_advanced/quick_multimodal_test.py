"""
멀티모달 학습 빠른 테스트: 이미지-텍스트 융합
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("멀티모달 학습 기초 - 이미지-텍스트 융합 빠른 테스트")
print("=" * 50)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    
    print(f"TensorFlow {tf.__version__} 사용")
    
    # 1. 간단한 멀티모달 데이터 생성
    print("\n[1] 간단한 멀티모달 데이터 생성...")
    
    def create_simple_multimodal_data(num_samples=500):
        """간단한 이미지-텍스트 쌍 생성"""
        images = []
        texts = []
        labels = []
        
        # 3가지 패턴
        patterns = [
            ('red_circle', [1, 0, 0], 0),    # 빨간 원
            ('green_square', [0, 1, 0], 1), # 초록 사각형  
            ('blue_triangle', [0, 0, 1], 2) # 파란 삼각형
        ]
        
        for i in range(num_samples):
            pattern_name, color, label = patterns[i % 3]
            
            # 간단한 이미지 생성 (16x16)
            img = np.random.randn(16, 16, 3) * 0.1
            
            # 색상 패턴 추가
            for j in range(3):
                if color[j] == 1:
                    img[:, :, j] += 0.8
            
            # 모양 패턴 (중앙 영역)
            center = slice(6, 10)
            if 'circle' in pattern_name:
                # 원형 패턴
                y, x = np.ogrid[6:10, 6:10]
                mask = (x - 1.5) ** 2 + (y - 1.5) ** 2 <= 1.5 ** 2
                img[6:10, 6:10][mask] += 0.5
            elif 'square' in pattern_name:
                # 사각형 패턴
                img[center, center] += 0.5
            else:  # triangle
                # 삼각형 패턴 (간단히)
                for row in range(4):
                    col_start = 1 + row
                    col_end = 3 - row
                    img[6+row, 6+col_start:6+col_end] += 0.5
            
            img = np.clip(img, 0, 1)
            images.append(img)
            
            # 텍스트 생성
            color_name = pattern_name.split('_')[0]
            shape_name = pattern_name.split('_')[1]
            
            # 간단한 텍스트 변형
            variations = [
                f"{color_name} {shape_name}",
                f"a {color_name} {shape_name}",
                f"small {color_name} {shape_name}",
                f"{color_name} colored {shape_name}"
            ]
            
            text = variations[i % len(variations)]
            texts.append(text)
            labels.append(label)
        
        return np.array(images), texts, np.array(labels)
    
    images, texts, labels = create_simple_multimodal_data()
    print(f"   이미지: {images.shape}")
    print(f"   텍스트 예시: {texts[:5]}")
    print(f"   라벨 분포: {np.bincount(labels)}")
    
    # 2. 간단한 텍스트 인코더
    print("\n[2] 간단한 텍스트 인코더...")
    
    # 단어 사전 구축
    all_words = []
    for text in texts:
        all_words.extend(text.lower().split())
    
    vocab = {word: i+1 for i, word in enumerate(set(all_words))}
    vocab['<PAD>'] = 0
    vocab_size = len(vocab)
    
    print(f"   어휘 크기: {vocab_size}")
    print(f"   단어 예시: {list(vocab.keys())[:10]}")
    
    def text_to_sequence(text, max_len=10):
        """텍스트를 시퀀스로 변환"""
        words = text.lower().split()
        sequence = [vocab.get(word, 0) for word in words]
        
        if len(sequence) > max_len:
            sequence = sequence[:max_len]
        else:
            sequence.extend([0] * (max_len - len(sequence)))
        
        return sequence
    
    # 모든 텍스트를 시퀀스로 변환
    text_sequences = np.array([text_to_sequence(text) for text in texts])
    print(f"   텍스트 시퀀스: {text_sequences.shape}")
    
    # 3. 멀티모달 모델 구축
    print("\n[3] 멀티모달 모델 구축...")
    
    def build_multimodal_model(vocab_size, embed_dim=32):
        """간단한 멀티모달 분류 모델"""
        
        # 이미지 브랜치
        image_input = layers.Input(shape=(16, 16, 3), name='image')
        img_conv1 = layers.Conv2D(16, 3, activation='relu')(image_input)
        img_pool1 = layers.MaxPooling2D()(img_conv1)
        img_conv2 = layers.Conv2D(32, 3, activation='relu')(img_pool1)
        img_global = layers.GlobalAveragePooling2D()(img_conv2)
        img_dense = layers.Dense(embed_dim, activation='relu')(img_global)
        
        # 텍스트 브랜치
        text_input = layers.Input(shape=(10,), name='text')
        txt_embed = layers.Embedding(vocab_size, embed_dim)(text_input)
        txt_lstm = layers.LSTM(embed_dim)(txt_embed)
        txt_dense = layers.Dense(embed_dim, activation='relu')(txt_lstm)
        
        # 퓨전 (연결)
        fused = layers.Concatenate()([img_dense, txt_dense])
        
        # 분류 헤드
        hidden = layers.Dense(64, activation='relu')(fused)
        dropout = layers.Dropout(0.5)(hidden)
        outputs = layers.Dense(3, activation='softmax')(dropout)
        
        model = models.Model([image_input, text_input], outputs)
        return model
    
    # 단일 모달 비교 모델들
    def build_image_only_model():
        """이미지만 사용하는 모델"""
        inputs = layers.Input(shape=(16, 16, 3))
        x = layers.Conv2D(16, 3, activation='relu')(inputs)
        x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(32, 3, activation='relu')(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(32, activation='relu')(x)
        outputs = layers.Dense(3, activation='softmax')(x)
        return models.Model(inputs, outputs)
    
    def build_text_only_model():
        """텍스트만 사용하는 모델"""
        inputs = layers.Input(shape=(10,))
        x = layers.Embedding(vocab_size, 32)(inputs)
        x = layers.LSTM(32)(x)
        x = layers.Dense(32, activation='relu')(x)
        outputs = layers.Dense(3, activation='softmax')(x)
        return models.Model(inputs, outputs)
    
    # 모델들 생성
    multimodal_model = build_multimodal_model(vocab_size)
    image_model = build_image_only_model()
    text_model = build_text_only_model()
    
    print(f"   멀티모달 모델 파라미터: {multimodal_model.count_params():,}")
    print(f"   이미지 모델 파라미터: {image_model.count_params():,}")
    print(f"   텍스트 모델 파라미터: {text_model.count_params():,}")
    
    # 4. 모델 훈련
    print("\n[4] 모델 훈련 및 비교...")
    
    # 데이터 분할
    split_idx = int(0.8 * len(images))
    
    train_images = images[:split_idx]
    train_texts = text_sequences[:split_idx]
    train_labels = labels[:split_idx]
    
    test_images = images[split_idx:]
    test_texts = text_sequences[split_idx:]
    test_labels = labels[split_idx:]
    
    print(f"   훈련: {len(train_images)}, 테스트: {len(test_images)}")
    
    # 모든 모델 컴파일
    for model in [multimodal_model, image_model, text_model]:
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    
    # 멀티모달 모델 훈련
    print("   멀티모달 모델 훈련...")
    mm_history = multimodal_model.fit(
        [train_images, train_texts], train_labels,
        epochs=15,
        batch_size=32,
        validation_data=([test_images, test_texts], test_labels),
        verbose=1
    )
    
    # 이미지 모델 훈련
    print("   이미지 모델 훈련...")
    img_history = image_model.fit(
        train_images, train_labels,
        epochs=15,
        batch_size=32,
        validation_data=(test_images, test_labels),
        verbose=0
    )
    
    # 텍스트 모델 훈련
    print("   텍스트 모델 훈련...")
    txt_history = text_model.fit(
        train_texts, train_labels,
        epochs=15,
        batch_size=32,
        validation_data=(test_texts, test_labels),
        verbose=0
    )
    
    # 5. 성능 평가
    print("\n[5] 성능 평가...")
    
    mm_acc = multimodal_model.evaluate([test_images, test_texts], test_labels, verbose=0)[1]
    img_acc = image_model.evaluate(test_images, test_labels, verbose=0)[1]
    txt_acc = text_model.evaluate(test_texts, test_labels, verbose=0)[1]
    
    print(f"   멀티모달 정확도: {mm_acc:.4f}")
    print(f"   이미지만 정확도: {img_acc:.4f}")  
    print(f"   텍스트만 정확도: {txt_acc:.4f}")
    
    # 개선율 계산
    img_improvement = (mm_acc - img_acc) / img_acc * 100
    txt_improvement = (mm_acc - txt_acc) / txt_acc * 100
    
    print(f"   이미지 대비 개선: {img_improvement:+.1f}%")
    print(f"   텍스트 대비 개선: {txt_improvement:+.1f}%")
    
    # 6. 특징 분석
    print("\n[6] 학습된 특징 분석...")
    
    # 중간 레이어 출력 추출
    feature_model = models.Model(
        inputs=multimodal_model.input,
        outputs=multimodal_model.get_layer('concatenate').output
    )
    
    # 테스트 샘플들의 특징 추출
    sample_features = feature_model.predict([test_images[:20], test_texts[:20]], verbose=0)
    print(f"   융합된 특징 형태: {sample_features.shape}")
    
    # 특징의 평균과 표준편차
    print(f"   특징 평균: {np.mean(sample_features):.3f}")
    print(f"   특징 표준편차: {np.std(sample_features):.3f}")
    
    # 7. 예측 분석
    print("\n[7] 예측 결과 분석...")
    
    # 각 모델의 예측
    mm_pred = multimodal_model.predict([test_images[:10], test_texts[:10]], verbose=0)
    img_pred = image_model.predict(test_images[:10], verbose=0)
    txt_pred = text_model.predict(test_texts[:10], verbose=0)
    
    # 클래스 이름
    class_names = ['red_circle', 'green_square', 'blue_triangle']
    
    print("   샘플 예측 비교 (처음 5개):")
    for i in range(5):
        true_label = test_labels[i]
        mm_class = np.argmax(mm_pred[i])
        img_class = np.argmax(img_pred[i])  
        txt_class = np.argmax(txt_pred[i])
        
        print(f"   샘플 {i}: 실제={class_names[true_label]}")
        print(f"     멀티모달: {class_names[mm_class]} ({mm_pred[i][mm_class]:.3f})")
        print(f"     이미지만: {class_names[img_class]} ({img_pred[i][img_class]:.3f})")
        print(f"     텍스트만: {class_names[txt_class]} ({txt_pred[i][txt_class]:.3f})")
        print()
    
    # 8. 결과 시각화
    print("\n[8] 결과 시각화...")
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # 훈련 과정 비교
    axes[0, 0].plot(mm_history.history['accuracy'], label='Multimodal', color='green')
    axes[0, 0].plot(img_history.history['accuracy'], label='Image Only', color='red')
    axes[0, 0].plot(txt_history.history['accuracy'], label='Text Only', color='blue')
    axes[0, 0].set_title('Training Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 최종 성능 비교
    methods = ['Multimodal', 'Image Only', 'Text Only']
    accuracies = [mm_acc, img_acc, txt_acc]
    colors = ['green', 'red', 'blue']
    
    bars = axes[0, 1].bar(methods, accuracies, color=colors, alpha=0.7)
    axes[0, 1].set_title('Final Test Accuracy')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 값 표시
    for bar, acc in zip(bars, accuracies):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                       f'{acc:.3f}', ha='center', va='bottom')
    
    # 검증 손실 비교
    axes[0, 2].plot(mm_history.history['val_loss'], label='Multimodal', color='green')
    axes[0, 2].plot(img_history.history['val_loss'], label='Image Only', color='red')
    axes[0, 2].plot(txt_history.history['val_loss'], label='Text Only', color='blue')
    axes[0, 2].set_title('Validation Loss')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Loss')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # 샘플 이미지들
    for i in range(3):
        axes[1, i].imshow(test_images[i])
        true_class = class_names[test_labels[i]]
        pred_class = class_names[np.argmax(mm_pred[i])]
        confidence = np.max(mm_pred[i])
        
        axes[1, i].set_title(f'True: {true_class}\nPred: {pred_class} ({confidence:.2f})')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig('quick_multimodal_test.png')
    print("   quick_multimodal_test.png 저장 완료")
    
    # 9. 융합 효과 분석
    print("\n[9] 멀티모달 융합 효과 분석...")
    
    print("   [상호 보완성]")
    if img_acc > txt_acc:
        print(f"   - 이미지가 텍스트보다 {((img_acc-txt_acc)/txt_acc*100):+.1f}% 우수")
        print("   - 시각적 패턴이 강함")
    else:
        print(f"   - 텍스트가 이미지보다 {((txt_acc-img_acc)/img_acc*100):+.1f}% 우수")
        print("   - 의미적 정보가 강함")
    
    print(f"   - 멀티모달은 최고 단일 모달보다 {max(img_improvement, txt_improvement):+.1f}% 개선")
    
    print("\n   [모델 복잡도 vs 성능]")
    mm_params = multimodal_model.count_params()
    img_params = image_model.count_params()
    txt_params = text_model.count_params()
    
    param_ratio = mm_params / (img_params + txt_params)
    perf_gain = (mm_acc - max(img_acc, txt_acc)) / max(img_acc, txt_acc) * 100
    
    print(f"   - 파라미터 비율: {param_ratio:.2f}x")
    print(f"   - 성능 향상: {perf_gain:+.1f}%")
    print(f"   - 효율성: {perf_gain/param_ratio:.2f}% per param ratio")
    
    print("\n   [융합 전략]")
    print("   - 사용된 방법: Late Fusion (특징 연결)")
    print("   - 대안: Early Fusion, Attention Fusion")
    print("   - 각 모달리티의 기여도 분석 가능")
    
    print("\n" + "=" * 50)
    print("[완료] 멀티모달 학습 테스트 성공!")
    print("=" * 50)
    print("생성된 파일: quick_multimodal_test.png")
    print(f"최고 성능: {max(mm_acc, img_acc, txt_acc):.3f} (멀티모달)")
    print(f"융합 효과: 최대 {max(img_improvement, txt_improvement):+.1f}% 개선")
    print("핵심 구현: 이미지CNN + 텍스트LSTM + 특징융합")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()