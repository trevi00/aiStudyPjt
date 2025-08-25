"""
1주차: 합성곱 신경망 (CNN) 기초
MNIST 손글씨 숫자 인식과 필터 시각화
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.datasets import mnist, fashion_mnist
    from tensorflow.keras.utils import to_categorical
    TF_AVAILABLE = True
    print(f"TensorFlow 버전: {tf.__version__}")
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow를 사용할 수 없습니다.")

# PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    import torchvision
    import torchvision.transforms as transforms
    PYTORCH_AVAILABLE = True
    print(f"PyTorch 버전: {torch.__version__}")
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch를 사용할 수 없습니다.")

plt.rcParams['font.family'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class CNNBasics:
    """CNN 기초 개념 설명 및 구현"""
    
    @staticmethod
    def explain_convolution():
        """합성곱 연산 설명"""
        print("\n" + "="*60)
        print("합성곱 연산 (Convolution Operation)")
        print("="*60)
        print("""
        합성곱은 이미지의 특징을 추출하는 핵심 연산입니다.
        
        주요 개념:
        1. 필터(커널): 특징을 감지하는 작은 행렬
        2. 스트라이드: 필터가 이동하는 간격
        3. 패딩: 입력 크기 유지를 위한 테두리 추가
        4. 특성 맵: 합성곱 결과로 생성되는 출력
        
        출력 크기 계산:
        Output = (Input - Filter + 2*Padding) / Stride + 1
        """)
        
        # 간단한 합성곱 예제
        print("\n예제: 3x3 필터로 5x5 이미지 합성곱")
        image = np.random.rand(5, 5)
        filter_kernel = np.array([[1, 0, -1],
                                  [1, 0, -1],
                                  [1, 0, -1]])  # 수직 엣지 검출기
        
        # 수동 합성곱
        output = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                output[i, j] = np.sum(image[i:i+3, j:j+3] * filter_kernel)
        
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(image, cmap='gray')
        axes[0].set_title('입력 이미지 (5x5)')
        axes[1].imshow(filter_kernel, cmap='RdBu')
        axes[1].set_title('필터 (3x3)')
        axes[2].imshow(output, cmap='gray')
        axes[2].set_title('출력 (3x3)')
        plt.tight_layout()
        plt.savefig('convolution_example.png')
        plt.show()
    
    @staticmethod
    def explain_pooling():
        """풀링 연산 설명"""
        print("\n" + "="*60)
        print("풀링 연산 (Pooling Operation)")
        print("="*60)
        print("""
        풀링은 공간 차원을 줄이고 중요한 특징을 보존합니다.
        
        풀링 종류:
        1. Max Pooling: 영역 내 최댓값 선택
        2. Average Pooling: 영역 평균값 계산
        3. Global Pooling: 전체 특성 맵에 적용
        
        장점:
        - 계산량 감소
        - 위치 불변성 증가
        - 과적합 방지
        """)


class MNISTDataLoader:
    """MNIST 데이터 로드 및 전처리"""
    
    def __init__(self, dataset_type='mnist'):
        self.dataset_type = dataset_type
        
    def load_data(self):
        """데이터 로드"""
        if self.dataset_type == 'mnist':
            (X_train, y_train), (X_test, y_test) = mnist.load_data()
            num_classes = 10
            class_names = [str(i) for i in range(10)]
        else:  # fashion_mnist
            (X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
            num_classes = 10
            class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
                          'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
        
        print(f"\n{self.dataset_type.upper()} 데이터셋 로드 완료")
        print(f"훈련 데이터: {X_train.shape}")
        print(f"테스트 데이터: {X_test.shape}")
        print(f"클래스 수: {num_classes}")
        
        return (X_train, y_train), (X_test, y_test), num_classes, class_names
    
    def preprocess_data(self, X_train, y_train, X_test, y_test, num_classes):
        """데이터 전처리"""
        # CNN을 위한 차원 추가 (28, 28) -> (28, 28, 1)
        X_train = X_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
        X_test = X_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
        
        # 원-핫 인코딩
        y_train_cat = to_categorical(y_train, num_classes)
        y_test_cat = to_categorical(y_test, num_classes)
        
        return X_train, y_train_cat, X_test, y_test_cat
    
    def visualize_samples(self, X, y, class_names, num_samples=10):
        """샘플 이미지 시각화"""
        fig, axes = plt.subplots(2, 5, figsize=(12, 6))
        axes = axes.ravel()
        
        indices = np.random.choice(len(X), num_samples)
        
        for i, idx in enumerate(indices):
            axes[i].imshow(X[idx].reshape(28, 28), cmap='gray')
            axes[i].set_title(f'Label: {class_names[y[idx]]}')
            axes[i].axis('off')
        
        plt.suptitle(f'{self.dataset_type.upper()} Dataset Samples')
        plt.tight_layout()
        plt.savefig(f'{self.dataset_type}_samples.png')
        plt.show()


class TensorFlowCNN:
    """TensorFlow/Keras CNN 모델"""
    
    def __init__(self, input_shape=(28, 28, 1), num_classes=10, model_type='simple'):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_type = model_type
        self.model = None
        self.history = None
        
    def build_model(self):
        """CNN 모델 구축"""
        if self.model_type == 'simple':
            # 간단한 CNN
            self.model = models.Sequential([
                layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
                layers.MaxPooling2D((2, 2)),
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.Flatten(),
                layers.Dense(64, activation='relu'),
                layers.Dropout(0.5),
                layers.Dense(self.num_classes, activation='softmax')
            ])
            
        elif self.model_type == 'advanced':
            # 더 깊은 CNN (BatchNorm 포함)
            self.model = models.Sequential([
                # Block 1
                layers.Conv2D(32, (3, 3), padding='same', input_shape=self.input_shape),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Conv2D(32, (3, 3), padding='same'),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # Block 2
                layers.Conv2D(64, (3, 3), padding='same'),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Conv2D(64, (3, 3), padding='same'),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # Block 3
                layers.Conv2D(128, (3, 3), padding='same'),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.GlobalAveragePooling2D(),
                
                # Dense layers
                layers.Dense(256),
                layers.BatchNormalization(),
                layers.Activation('relu'),
                layers.Dropout(0.5),
                layers.Dense(self.num_classes, activation='softmax')
            ])
        
        elif self.model_type == 'custom':
            # 커스텀 모델 (Functional API)
            inputs = layers.Input(shape=self.input_shape)
            
            # 첫 번째 경로
            x1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
            x1 = layers.MaxPooling2D((2, 2))(x1)
            
            # 두 번째 경로 (다른 필터 크기)
            x2 = layers.Conv2D(32, (5, 5), activation='relu', padding='same')(inputs)
            x2 = layers.MaxPooling2D((2, 2))(x2)
            
            # 병합
            merged = layers.concatenate([x1, x2])
            
            x = layers.Conv2D(64, (3, 3), activation='relu')(merged)
            x = layers.MaxPooling2D((2, 2))(x)
            x = layers.Flatten()(x)
            x = layers.Dense(128, activation='relu')(x)
            x = layers.Dropout(0.5)(x)
            outputs = layers.Dense(self.num_classes, activation='softmax')(x)
            
            self.model = models.Model(inputs=inputs, outputs=outputs)
        
        # 컴파일
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"\n=== {self.model_type.upper()} CNN 모델 구조 ===")
        self.model.summary()
        
    def train(self, X_train, y_train, X_val, y_val, epochs=20, batch_size=128):
        """모델 훈련"""
        callbacks_list = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7
            )
        ]
        
        print(f"\n모델 훈련 시작...")
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks_list,
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, X_test, y_test):
        """모델 평가"""
        test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
        
        # 예측
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        
        print(f"\n=== 모델 성능 ===")
        print(f"테스트 정확도: {test_acc:.4f}")
        print(f"테스트 손실: {test_loss:.4f}")
        
        return {
            'accuracy': test_acc,
            'loss': test_loss,
            'predictions': y_pred_classes,
            'true_labels': y_true_classes
        }
    
    def visualize_filters(self):
        """첫 번째 Conv 레이어 필터 시각화"""
        # 첫 번째 Conv2D 레이어 찾기
        conv_layer = None
        for layer in self.model.layers:
            if isinstance(layer, layers.Conv2D):
                conv_layer = layer
                break
        
        if conv_layer is None:
            print("Conv2D 레이어를 찾을 수 없습니다.")
            return
        
        filters, biases = conv_layer.get_weights()
        print(f"필터 shape: {filters.shape}")
        
        # 필터 시각화 (최대 32개)
        n_filters = min(filters.shape[-1], 32)
        n_cols = 8
        n_rows = n_filters // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, n_rows * 1.5))
        axes = axes.ravel()
        
        for i in range(n_filters):
            # 각 필터의 첫 번째 채널만 표시
            filter_img = filters[:, :, 0, i]
            axes[i].imshow(filter_img, cmap='gray')
            axes[i].axis('off')
            axes[i].set_title(f'Filter {i+1}')
        
        plt.suptitle('First Conv Layer Filters')
        plt.tight_layout()
        plt.savefig('conv_filters.png')
        plt.show()
    
    def visualize_feature_maps(self, X_sample):
        """특성 맵 시각화"""
        # 중간 레이어 출력 모델 생성
        layer_outputs = []
        layer_names = []
        
        for layer in self.model.layers:
            if isinstance(layer, (layers.Conv2D, layers.MaxPooling2D)):
                layer_outputs.append(layer.output)
                layer_names.append(layer.name)
        
        if not layer_outputs:
            print("시각화할 레이어가 없습니다.")
            return
        
        # 특성 맵 추출 모델
        feature_model = models.Model(inputs=self.model.input, outputs=layer_outputs)
        
        # 예측
        if len(X_sample.shape) == 3:
            X_sample = X_sample.reshape(1, *X_sample.shape)
        
        features = feature_model.predict(X_sample)
        
        # 시각화
        fig, axes = plt.subplots(len(features), 8, figsize=(12, 2*len(features)))
        
        for i, (feature, layer_name) in enumerate(zip(features, layer_names)):
            for j in range(min(8, feature.shape[-1])):
                if len(features) == 1:
                    ax = axes[j]
                else:
                    ax = axes[i, j]
                ax.imshow(feature[0, :, :, j], cmap='viridis')
                ax.axis('off')
                if j == 0:
                    ax.set_ylabel(layer_name, rotation=90)
        
        plt.suptitle('Feature Maps Visualization')
        plt.tight_layout()
        plt.savefig('feature_maps.png')
        plt.show()


class PyTorchCNN(nn.Module):
    """PyTorch CNN 모델"""
    
    def __init__(self, num_classes=10):
        super(PyTorchCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, num_classes)
        
        # Dropout
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        # Conv Block 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        
        # Conv Block 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        
        # Conv Block 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        # Flatten
        x = x.view(-1, 128 * 3 * 3)
        
        # FC layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class CNNVisualization:
    """CNN 학습 과정 시각화"""
    
    @staticmethod
    def plot_training_history(history):
        """훈련 과정 시각화"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # 손실
        axes[0].plot(history.history['loss'], label='Train Loss')
        axes[0].plot(history.history['val_loss'], label='Val Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # 정확도
        axes[1].plot(history.history['accuracy'], label='Train Accuracy')
        axes[1].plot(history.history['val_accuracy'], label='Val Accuracy')
        axes[1].set_title('Model Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png')
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, class_names):
        """혼동 행렬 시각화"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png')
        plt.show()
        
        # 분류 보고서
        print("\n분류 보고서:")
        print(classification_report(y_true, y_pred, target_names=class_names))
    
    @staticmethod
    def plot_misclassified(X_test, y_true, y_pred, class_names, num_samples=12):
        """잘못 분류된 샘플 표시"""
        misclassified_idx = np.where(y_true != y_pred)[0]
        
        if len(misclassified_idx) == 0:
            print("잘못 분류된 샘플이 없습니다!")
            return
        
        sample_idx = np.random.choice(misclassified_idx, 
                                     min(num_samples, len(misclassified_idx)),
                                     replace=False)
        
        fig, axes = plt.subplots(3, 4, figsize=(12, 9))
        axes = axes.ravel()
        
        for i, idx in enumerate(sample_idx):
            axes[i].imshow(X_test[idx].reshape(28, 28), cmap='gray')
            axes[i].set_title(f'True: {class_names[y_true[idx]]}\n'
                            f'Pred: {class_names[y_pred[idx]]}',
                            color='red')
            axes[i].axis('off')
        
        plt.suptitle('Misclassified Samples')
        plt.tight_layout()
        plt.savefig('misclassified_samples.png')
        plt.show()


def main():
    """메인 실행 함수"""
    print("="*60)
    print("1주차: CNN 기초 - MNIST 손글씨 숫자 인식")
    print("="*60)
    
    # CNN 개념 설명
    cnn_basics = CNNBasics()
    cnn_basics.explain_convolution()
    cnn_basics.explain_pooling()
    
    # 데이터 로드
    data_loader = MNISTDataLoader(dataset_type='mnist')
    (X_train, y_train), (X_test, y_test), num_classes, class_names = data_loader.load_data()
    
    # 샘플 시각화
    data_loader.visualize_samples(X_train, y_train, class_names)
    
    # 데이터 전처리
    X_train, y_train_cat, X_test, y_test_cat = data_loader.preprocess_data(
        X_train, y_train, X_test, y_test, num_classes
    )
    
    # 검증 세트 분할
    from sklearn.model_selection import train_test_split
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train_cat, test_size=0.1, random_state=42
    )
    
    print(f"\n데이터 분할:")
    print(f"훈련: {X_train_split.shape[0]}, 검증: {X_val.shape[0]}, 테스트: {X_test.shape[0]}")
    
    # TensorFlow 모델
    if TF_AVAILABLE:
        print("\n" + "="*50)
        print("TensorFlow CNN 모델")
        print("="*50)
        
        # 간단한 모델
        tf_simple = TensorFlowCNN(model_type='simple')
        tf_simple.build_model()
        
        # 훈련
        history = tf_simple.train(X_train_split, y_train_split, X_val, y_val, epochs=10)
        
        # 평가
        results = tf_simple.evaluate(X_test, y_test_cat)
        
        # 시각화
        CNNVisualization.plot_training_history(history)
        CNNVisualization.plot_confusion_matrix(
            results['true_labels'], 
            results['predictions'],
            class_names
        )
        CNNVisualization.plot_misclassified(
            X_test, 
            results['true_labels'],
            results['predictions'],
            class_names
        )
        
        # 필터 시각화
        tf_simple.visualize_filters()
        
        # 특성 맵 시각화
        sample_image = X_test[0]
        tf_simple.visualize_feature_maps(sample_image)
        
        print("\n" + "="*50)
        print("고급 CNN 모델")
        print("="*50)
        
        # 고급 모델
        tf_advanced = TensorFlowCNN(model_type='advanced')
        tf_advanced.build_model()
        
        # 훈련
        history_adv = tf_advanced.train(X_train_split, y_train_split, X_val, y_val, epochs=10)
        
        # 평가
        results_adv = tf_advanced.evaluate(X_test, y_test_cat)
        
        print("\n" + "="*60)
        print("모델 성능 비교")
        print("="*60)
        print(f"Simple CNN: {results['accuracy']:.4f}")
        print(f"Advanced CNN: {results_adv['accuracy']:.4f}")
    
    # PyTorch 모델
    if PYTORCH_AVAILABLE:
        print("\n" + "="*50)
        print("PyTorch CNN 모델")
        print("="*50)
        
        # 데이터 준비
        X_train_torch = torch.FloatTensor(X_train_split).permute(0, 3, 1, 2)
        y_train_torch = torch.LongTensor(np.argmax(y_train_split, axis=1))
        X_val_torch = torch.FloatTensor(X_val).permute(0, 3, 1, 2)
        y_val_torch = torch.LongTensor(np.argmax(y_val, axis=1))
        X_test_torch = torch.FloatTensor(X_test).permute(0, 3, 1, 2)
        y_test_torch = torch.LongTensor(np.argmax(y_test_cat, axis=1))
        
        # 데이터 로더
        train_dataset = TensorDataset(X_train_torch, y_train_torch)
        val_dataset = TensorDataset(X_val_torch, y_val_torch)
        test_dataset = TensorDataset(X_test_torch, y_test_torch)
        
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
        
        # 모델 생성
        model = PyTorchCNN(num_classes=num_classes)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters())
        
        # 훈련
        print("PyTorch 모델 훈련 중...")
        for epoch in range(10):
            model.train()
            train_loss = 0
            train_correct = 0
            
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_correct += (predicted == batch_y).sum().item()
            
            # 검증
            model.eval()
            val_correct = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    outputs = model(batch_X)
                    _, predicted = torch.max(outputs.data, 1)
                    val_correct += (predicted == batch_y).sum().item()
            
            train_acc = train_correct / len(train_dataset)
            val_acc = val_correct / len(val_dataset)
            
            print(f"Epoch [{epoch+1}/10], "
                  f"Train Loss: {train_loss/len(train_loader):.4f}, "
                  f"Train Acc: {train_acc:.4f}, "
                  f"Val Acc: {val_acc:.4f}")
        
        # 테스트
        model.eval()
        test_correct = 0
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                outputs = model(batch_X)
                _, predicted = torch.max(outputs.data, 1)
                test_correct += (predicted == batch_y).sum().item()
        
        test_acc = test_correct / len(test_dataset)
        print(f"\nPyTorch 테스트 정확도: {test_acc:.4f}")
    
    print("\n" + "="*60)
    print("1주차 과제 완료!")
    print("="*60)
    print("생성된 파일:")
    print("- convolution_example.png: 합성곱 연산 예제")
    print("- mnist_samples.png: MNIST 샘플 이미지")
    print("- training_history.png: 훈련 과정")
    print("- confusion_matrix.png: 혼동 행렬")
    print("- misclassified_samples.png: 잘못 분류된 샘플")
    print("- conv_filters.png: Conv 레이어 필터")
    print("- feature_maps.png: 특성 맵 시각화")


if __name__ == "__main__":
    main()