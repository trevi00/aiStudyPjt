"""
CNN 빠른 테스트: MNIST 손글씨 인식
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("CNN 기초 - MNIST 손글씨 인식 빠른 테스트")
print("=" * 50)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.datasets import mnist
    from tensorflow.keras.utils import to_categorical
    
    print(f"TensorFlow {tf.__version__} 사용")
    
    # 데이터 로드
    print("\n[1] MNIST 데이터 로드 중...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    # 작은 부분집합만 사용 (빠른 테스트)
    X_train = X_train[:5000]
    y_train = y_train[:5000]
    X_test = X_test[:1000]
    y_test = y_test[:1000]
    
    # 전처리
    X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)
    
    print(f"   훈련 데이터: {X_train.shape}")
    print(f"   테스트 데이터: {X_test.shape}")
    
    # 간단한 CNN 모델
    print("\n[2] CNN 모델 생성...")
    model = models.Sequential([
        layers.Conv2D(16, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                 loss='categorical_crossentropy',
                 metrics=['accuracy'])
    
    print(f"   총 파라미터: {model.count_params():,}")
    
    # 훈련
    print("\n[3] 모델 훈련 중...")
    history = model.fit(X_train, y_train_cat,
                       batch_size=128,
                       epochs=5,
                       validation_split=0.2,
                       verbose=2)
    
    # 평가
    print("\n[4] 모델 평가...")
    test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"   테스트 정확도: {test_acc:.4f}")
    print(f"   테스트 손실: {test_loss:.4f}")
    
    # 예측 샘플
    print("\n[5] 예측 샘플...")
    sample_idx = np.random.choice(len(X_test), 5)
    predictions = model.predict(X_test[sample_idx], verbose=0)
    
    for i, idx in enumerate(sample_idx):
        true_label = y_test[idx]
        pred_label = np.argmax(predictions[i])
        confidence = predictions[i].max()
        status = "[O]" if true_label == pred_label else "[X]"
        print(f"   {i+1}. {status} 실제: {true_label}, 예측: {pred_label} (신뢰도: {confidence:.3f})")
    
    # 간단한 시각화
    print("\n[6] 결과 시각화 생성...")
    
    # 훈련 과정
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    axes[0].plot(history.history['loss'], label='Train')
    axes[0].plot(history.history['val_loss'], label='Val')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    
    axes[1].plot(history.history['accuracy'], label='Train')
    axes[1].plot(history.history['val_accuracy'], label='Val')
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('cnn_training_quick.png')
    print("   cnn_training_quick.png 저장 완료")
    
    # 샘플 이미지와 예측
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    sample_idx = np.random.choice(len(X_test), 10)
    predictions = model.predict(X_test[sample_idx], verbose=0)
    
    for i, idx in enumerate(sample_idx):
        row = i // 5
        col = i % 5
        axes[row, col].imshow(X_test[idx].reshape(28, 28), cmap='gray')
        true_label = y_test[idx]
        pred_label = np.argmax(predictions[i])
        color = 'green' if true_label == pred_label else 'red'
        axes[row, col].set_title(f'T:{true_label} P:{pred_label}', color=color)
        axes[row, col].axis('off')
    
    plt.suptitle('MNIST Predictions')
    plt.tight_layout()
    plt.savefig('mnist_predictions.png')
    print("   mnist_predictions.png 저장 완료")
    
    # Conv 레이어 필터 시각화
    conv_layer = model.layers[0]
    filters, biases = conv_layer.get_weights()
    
    fig, axes = plt.subplots(2, 8, figsize=(12, 3))
    for i in range(16):
        row = i // 8
        col = i % 8
        axes[row, col].imshow(filters[:, :, 0, i], cmap='gray')
        axes[row, col].axis('off')
    
    plt.suptitle('First Conv Layer Filters')
    plt.tight_layout()
    plt.savefig('conv_filters_quick.png')
    print("   conv_filters_quick.png 저장 완료")
    
    print("\n" + "=" * 50)
    print("[완료] CNN 기초 테스트 성공!")
    print("=" * 50)
    print(f"최종 테스트 정확도: {test_acc:.2%}")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()