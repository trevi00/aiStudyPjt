"""
3주차: TensorFlow/Keras 기초

이 모듈은 TensorFlow 2.x와 Keras를 사용한 딥러닝 모델 개발을 다룹니다.
실무에서 자주 사용되는 패턴과 기법들을 학습합니다.

주요 내용:
- 텐서와 연산
- 모델 정의와 컴파일
- 훈련과 평가 루프
- 콜백과 모델 저장
- Fashion-MNIST 분류
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Dict, Optional
import warnings
import time
import os

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

# TensorFlow 임포트
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, optimizers, callbacks
    from tensorflow.keras.datasets import fashion_mnist, mnist
    from tensorflow.keras.utils import to_categorical
    TF_AVAILABLE = True
    print(f"TensorFlow version: {tf.__version__}")
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not available. Using NumPy simulation.")

class TensorOperations:
    """텐서 연산 학습"""
    
    @staticmethod
    def demonstrate_tensor_basics():
        """텐서 기본 연산"""
        if not TF_AVAILABLE:
            print("TensorFlow not available. Demonstrating with NumPy.")
            # NumPy로 시뮬레이션
            tensor_1d = np.array([1, 2, 3])
            tensor_2d = np.array([[1, 2], [3, 4]])
            tensor_3d = np.random.randn(2, 3, 4)
            
            print("1D Tensor (Vector):", tensor_1d.shape)
            print("2D Tensor (Matrix):", tensor_2d.shape)
            print("3D Tensor:", tensor_3d.shape)
            return
        
        print("=== 텐서 기본 ===\n")
        
        # 1. 텐서 생성
        # 스칼라
        scalar = tf.constant(3.14)
        print(f"스칼라: {scalar.numpy()}, shape: {scalar.shape}")
        
        # 벡터
        vector = tf.constant([1, 2, 3, 4])
        print(f"벡터: {vector.numpy()}, shape: {vector.shape}")
        
        # 행렬
        matrix = tf.constant([[1, 2], [3, 4], [5, 6]])
        print(f"행렬:\n{matrix.numpy()}\nshape: {matrix.shape}")
        
        # 3차원 텐서
        tensor_3d = tf.constant([
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]]
        ])
        print(f"3D 텐서 shape: {tensor_3d.shape}")
        
        # 2. 텐서 연산
        print("\n=== 텐서 연산 ===\n")
        
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[5.0, 6.0], [7.0, 8.0]])
        
        # 기본 연산
        print(f"덧셈:\n{tf.add(a, b).numpy()}")
        print(f"곱셈:\n{tf.multiply(a, b).numpy()}")
        print(f"행렬곱:\n{tf.matmul(a, b).numpy()}")
        
        # 3. 자동 미분
        print("\n=== 자동 미분 ===\n")
        
        x = tf.Variable(3.0)
        
        # GradientTape를 사용한 미분
        with tf.GradientTape() as tape:
            y = x ** 2 + 2 * x + 1
        
        dy_dx = tape.gradient(y, x)
        print(f"f(x) = x^2 + 2x + 1")
        print(f"x = 3일 때, f'(x) = {dy_dx.numpy()}")
        
        # 4. GPU 사용 확인
        print(f"\nGPU 사용 가능: {len(tf.config.list_physical_devices('GPU')) > 0}")

class ModelBuilding:
    """Keras 모델 구축"""
    
    @staticmethod
    def sequential_model_example():
        """Sequential API 예제"""
        if not TF_AVAILABLE:
            print("TensorFlow not available.")
            return None
        
        print("=== Sequential Model ===\n")
        
        # Sequential 모델 생성
        model = models.Sequential([
            layers.Dense(128, activation='relu', input_shape=(784,)),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(10, activation='softmax')
        ])
        
        # 모델 요약
        model.summary()
        
        return model
    
    @staticmethod
    def functional_api_example():
        """Functional API 예제"""
        if not TF_AVAILABLE:
            print("TensorFlow not available.")
            return None
        
        print("=== Functional API Model ===\n")
        
        # 입력 레이어
        inputs = keras.Input(shape=(784,))
        
        # 은닉층
        x = layers.Dense(128, activation='relu')(inputs)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        
        # 출력층
        outputs = layers.Dense(10, activation='softmax')(x)
        
        # 모델 생성
        model = keras.Model(inputs=inputs, outputs=outputs)
        
        model.summary()
        
        return model
    
    @staticmethod
    def custom_model_example():
        """Custom Model 예제"""
        if not TF_AVAILABLE:
            print("TensorFlow not available.")
            return None
        
        print("=== Custom Model (Subclassing) ===\n")
        
        class CustomModel(keras.Model):
            def __init__(self):
                super(CustomModel, self).__init__()
                self.dense1 = layers.Dense(128, activation='relu')
                self.dropout1 = layers.Dropout(0.2)
                self.dense2 = layers.Dense(64, activation='relu')
                self.dropout2 = layers.Dropout(0.2)
                self.dense3 = layers.Dense(10, activation='softmax')
            
            def call(self, inputs, training=False):
                x = self.dense1(inputs)
                if training:
                    x = self.dropout1(x)
                x = self.dense2(x)
                if training:
                    x = self.dropout2(x)
                return self.dense3(x)
        
        model = CustomModel()
        
        # 더미 입력으로 모델 빌드
        dummy_input = tf.ones((1, 784))
        _ = model(dummy_input)
        
        model.summary()
        
        return model

class CustomCallbacks:
    """커스텀 콜백 구현"""
    
    @staticmethod
    def create_callbacks(model_name: str = "model"):
        """유용한 콜백들 생성"""
        if not TF_AVAILABLE:
            return []
        
        callback_list = []
        
        # 1. ModelCheckpoint - 최고 성능 모델 저장
        checkpoint = callbacks.ModelCheckpoint(
            filepath=f'{model_name}_best.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
        callback_list.append(checkpoint)
        
        # 2. EarlyStopping - 과적합 방지
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        callback_list.append(early_stopping)
        
        # 3. ReduceLROnPlateau - 학습률 조정
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
        callback_list.append(reduce_lr)
        
        # 4. Custom Callback
        class CustomCallback(callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if epoch % 10 == 0:
                    print(f"\n커스텀 메시지: {epoch}번째 에포크 완료!")
        
        callback_list.append(CustomCallback())
        
        return callback_list

class FashionMNISTClassifier:
    """Fashion-MNIST 분류기"""
    
    def __init__(self):
        self.model = None
        self.history = None
        self.class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    def load_and_preprocess_data(self) -> Tuple:
        """데이터 로드 및 전처리"""
        if not TF_AVAILABLE:
            # 더미 데이터 생성
            X_train = np.random.randn(1000, 28, 28)
            y_train = np.random.randint(0, 10, 1000)
            X_test = np.random.randn(200, 28, 28)
            y_test = np.random.randint(0, 10, 200)
            return (X_train, y_train), (X_test, y_test)
        
        # Fashion-MNIST 로드
        (X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
        
        # 전처리
        # 1. 정규화 (0-255 -> 0-1)
        X_train = X_train.astype('float32') / 255.0
        X_test = X_test.astype('float32') / 255.0
        
        # 2. Reshape (28x28 -> 784)
        X_train = X_train.reshape(-1, 784)
        X_test = X_test.reshape(-1, 784)
        
        # 3. 레이블 원-핫 인코딩
        y_train = to_categorical(y_train, 10)
        y_test = to_categorical(y_test, 10)
        
        print(f"훈련 데이터: {X_train.shape}")
        print(f"테스트 데이터: {X_test.shape}")
        
        return (X_train, y_train), (X_test, y_test)
    
    def build_model(self, architecture: str = 'simple'):
        """모델 구축"""
        if not TF_AVAILABLE:
            print("TensorFlow not available.")
            return None
        
        if architecture == 'simple':
            model = models.Sequential([
                layers.Dense(128, activation='relu', input_shape=(784,)),
                layers.Dropout(0.3),
                layers.Dense(10, activation='softmax')
            ])
        elif architecture == 'deep':
            model = models.Sequential([
                layers.Dense(512, activation='relu', input_shape=(784,)),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(256, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(128, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(10, activation='softmax')
            ])
        else:
            # 커스텀 아키텍처
            model = models.Sequential([
                layers.Dense(256, activation='relu', input_shape=(784,)),
                layers.Dense(128, activation='relu'),
                layers.Dense(64, activation='relu'),
                layers.Dense(10, activation='softmax')
            ])
        
        return model
    
    def compile_and_train(self, X_train, y_train, X_val, y_val, 
                         epochs: int = 30, batch_size: int = 128):
        """모델 컴파일 및 훈련"""
        if not TF_AVAILABLE:
            print("TensorFlow not available.")
            return None
        
        # 모델 컴파일
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_acc')]
        )
        
        # 콜백 생성
        callback_list = CustomCallbacks.create_callbacks("fashion_mnist")
        
        # 훈련
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callback_list,
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        """모델 평가"""
        if not TF_AVAILABLE or self.model is None:
            print("Model not available.")
            return None
        
        results = self.model.evaluate(X_test, y_test, verbose=0)
        
        print("\n=== 테스트 결과 ===")
        print(f"테스트 손실: {results[0]:.4f}")
        print(f"테스트 정확도: {results[1]:.4f}")
        print(f"Top-3 정확도: {results[2]:.4f}")
        
        return results
    
    def predict_sample(self, X_sample):
        """샘플 예측"""
        if not TF_AVAILABLE or self.model is None:
            return np.random.rand(10)
        
        predictions = self.model.predict(X_sample.reshape(1, -1), verbose=0)
        return predictions[0]

class AdvancedTechniques:
    """고급 기법들"""
    
    @staticmethod
    def data_augmentation_example():
        """데이터 증강 예제"""
        if not TF_AVAILABLE:
            print("TensorFlow not available.")
            return None
        
        print("=== 데이터 증강 ===\n")
        
        # 이미지 데이터 증강 레이어
        data_augmentation = keras.Sequential([
            layers.experimental.preprocessing.RandomFlip("horizontal"),
            layers.experimental.preprocessing.RandomRotation(0.1),
            layers.experimental.preprocessing.RandomZoom(0.1),
        ])
        
        print("데이터 증강 파이프라인 생성 완료")
        
        return data_augmentation
    
    @staticmethod
    def custom_training_loop(model, X_train, y_train, X_val, y_val, epochs: int = 10):
        """커스텀 훈련 루프"""
        if not TF_AVAILABLE:
            print("TensorFlow not available.")
            return None
        
        print("=== 커스텀 훈련 루프 ===\n")
        
        # 옵티마이저와 손실 함수
        optimizer = optimizers.Adam(learning_rate=0.001)
        loss_fn = keras.losses.CategoricalCrossentropy()
        
        # 메트릭
        train_acc_metric = keras.metrics.CategoricalAccuracy()
        val_acc_metric = keras.metrics.CategoricalAccuracy()
        
        # 데이터셋 생성
        batch_size = 32
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_dataset = train_dataset.shuffle(buffer_size=1024).batch(batch_size)
        
        val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
        val_dataset = val_dataset.batch(batch_size)
        
        history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            # 훈련 단계
            for step, (x_batch_train, y_batch_train) in enumerate(train_dataset):
                with tf.GradientTape() as tape:
                    logits = model(x_batch_train, training=True)
                    loss_value = loss_fn(y_batch_train, logits)
                
                grads = tape.gradient(loss_value, model.trainable_weights)
                optimizer.apply_gradients(zip(grads, model.trainable_weights))
                
                train_acc_metric.update_state(y_batch_train, logits)
                
                if step % 100 == 0:
                    print(f"Step {step}: Loss = {loss_value:.4f}")
            
            # 훈련 정확도
            train_acc = train_acc_metric.result()
            print(f"Training acc: {float(train_acc):.4f}")
            
            # 검증 단계
            for x_batch_val, y_batch_val in val_dataset:
                val_logits = model(x_batch_val, training=False)
                val_acc_metric.update_state(y_batch_val, val_logits)
            
            val_acc = val_acc_metric.result()
            print(f"Validation acc: {float(val_acc):.4f}")
            
            # 히스토리 저장
            history['accuracy'].append(float(train_acc))
            history['val_accuracy'].append(float(val_acc))
            
            # 메트릭 리셋
            train_acc_metric.reset_states()
            val_acc_metric.reset_states()
        
        return history

def create_visualizations(history, predictions=None):
    """시각화 생성"""
    fig = plt.figure(figsize=(16, 10))
    
    if history:
        # 1. 훈련 손실
        ax1 = plt.subplot(2, 3, 1)
        ax1.plot(history.history['loss'], label='Train Loss', linewidth=2)
        if 'val_loss' in history.history:
            ax1.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 훈련 정확도
        ax2 = plt.subplot(2, 3, 2)
        ax2.plot(history.history['accuracy'], label='Train Acc', linewidth=2)
        if 'val_accuracy' in history.history:
            ax2.plot(history.history['val_accuracy'], label='Val Acc', linewidth=2)
        ax2.set_title('Model Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Top-3 정확도
        if 'top3_acc' in history.history:
            ax3 = plt.subplot(2, 3, 3)
            ax3.plot(history.history['top3_acc'], label='Train Top-3', linewidth=2)
            if 'val_top3_acc' in history.history:
                ax3.plot(history.history['val_top3_acc'], label='Val Top-3', linewidth=2)
            ax3.set_title('Top-3 Accuracy')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Top-3 Accuracy')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
    
    # 4. 예측 결과 (있는 경우)
    if predictions is not None:
        ax4 = plt.subplot(2, 3, 4)
        class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
                      'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
        ax4.bar(range(10), predictions)
        ax4.set_xticks(range(10))
        ax4.set_xticklabels(class_names, rotation=45, ha='right')
        ax4.set_title('Prediction Probabilities')
        ax4.set_ylabel('Probability')
        ax4.grid(True, alpha=0.3)
    
    # 5. 모델 아키텍처 시각화
    ax5 = plt.subplot(2, 3, 5)
    layers_info = [
        ('Input', 784),
        ('Dense+ReLU', 128),
        ('Dropout', 128),
        ('Dense+Softmax', 10),
        ('Output', 10)
    ]
    
    y_positions = np.arange(len(layers_info))
    widths = [info[1] for info in layers_info]
    
    bars = ax5.barh(y_positions, widths)
    ax5.set_yticks(y_positions)
    ax5.set_yticklabels([info[0] for info in layers_info])
    ax5.set_xlabel('Number of Units')
    ax5.set_title('Model Architecture')
    ax5.invert_yaxis()
    
    # 너비 값 표시
    for i, (bar, width) in enumerate(zip(bars, widths)):
        ax5.text(width, i, f' {width}', va='center')
    
    # 6. 학습률 변화 (시뮬레이션)
    ax6 = plt.subplot(2, 3, 6)
    epochs = np.arange(1, 31)
    initial_lr = 0.001
    
    # 다양한 스케줄링 전략
    constant_lr = [initial_lr] * 30
    step_decay_lr = [initial_lr * (0.5 ** (e // 10)) for e in epochs]
    exponential_lr = [initial_lr * (0.95 ** e) for e in epochs]
    
    ax6.plot(epochs, constant_lr, 'b-', label='Constant', linewidth=2)
    ax6.plot(epochs, step_decay_lr, 'r-', label='Step Decay', linewidth=2)
    ax6.plot(epochs, exponential_lr, 'g-', label='Exponential', linewidth=2)
    
    ax6.set_title('Learning Rate Schedules')
    ax6.set_xlabel('Epoch')
    ax6.set_ylabel('Learning Rate')
    ax6.set_yscale('log')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('tensorflow_keras_basics.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """메인 실행 함수"""
    print("3주차: TensorFlow/Keras 기초")
    print("=" * 50)
    
    if not TF_AVAILABLE:
        print("\n[경고] TensorFlow가 설치되지 않았습니다.")
        print("설치: pip install tensorflow")
        print("\n시뮬레이션 모드로 실행합니다.")
    
    # 1. 텐서 연산 기초
    print("\n" + "="*50)
    TensorOperations.demonstrate_tensor_basics()
    
    # 2. 모델 구축 방법들
    print("\n" + "="*50)
    print("모델 구축 방법들")
    print("="*50)
    
    sequential_model = ModelBuilding.sequential_model_example()
    functional_model = ModelBuilding.functional_api_example()
    custom_model = ModelBuilding.custom_model_example()
    
    # 3. Fashion-MNIST 분류
    print("\n" + "="*50)
    print("Fashion-MNIST 분류")
    print("="*50)
    
    classifier = FashionMNISTClassifier()
    
    # 데이터 로드
    (X_train, y_train), (X_test, y_test) = classifier.load_and_preprocess_data()
    
    # 검증 데이터 분리
    val_split = int(0.8 * len(X_train))
    X_train, X_val = X_train[:val_split], X_train[val_split:]
    y_train, y_val = y_train[:val_split], y_train[val_split:]
    
    # 모델 구축
    classifier.model = classifier.build_model('simple')
    
    if TF_AVAILABLE and classifier.model:
        # 훈련
        print("\n모델 훈련 시작...")
        history = classifier.compile_and_train(
            X_train[:5000], y_train[:5000],  # 데모를 위해 작은 데이터셋 사용
            X_val[:1000], y_val[:1000],
            epochs=20,
            batch_size=128
        )
        
        # 평가
        classifier.evaluate(X_test[:1000], y_test[:1000])
        
        # 샘플 예측
        sample_idx = 0
        sample_prediction = classifier.predict_sample(X_test[sample_idx])
        predicted_class = np.argmax(sample_prediction)
        true_class = np.argmax(y_test[sample_idx])
        
        print(f"\n샘플 예측:")
        print(f"실제: {classifier.class_names[true_class]}")
        print(f"예측: {classifier.class_names[predicted_class]}")
        print(f"신뢰도: {sample_prediction[predicted_class]:.2%}")
        
        # 시각화
        create_visualizations(history, sample_prediction)
    else:
        # TensorFlow 없을 때 더미 시각화
        create_visualizations(None, None)
    
    # 4. 고급 기법
    print("\n" + "="*50)
    print("고급 기법")
    print("="*50)
    
    AdvancedTechniques.data_augmentation_example()
    
    # 요약
    print("\n" + "="*50)
    print("3주차 학습 요약")
    print("="*50)
    
    print("\n핵심 개념:")
    print("1. 텐서: 다차원 배열, 자동 미분 지원")
    print("2. Keras API: Sequential, Functional, Subclassing")
    print("3. 컴파일: 옵티마이저, 손실 함수, 메트릭 설정")
    print("4. 콜백: 학습 과정 제어 (체크포인트, 조기 종료 등)")
    print("5. 데이터 전처리: 정규화, 원-핫 인코딩, 증강")
    
    if TF_AVAILABLE:
        print(f"\nTensorFlow {tf.__version__} 사용")
        print(f"GPU 가속: {'가능' if len(tf.config.list_physical_devices('GPU')) > 0 else '불가능'}")
    
    print(f"\n시각화가 'tensorflow_keras_basics.png'로 저장되었습니다.")

if __name__ == "__main__":
    main()