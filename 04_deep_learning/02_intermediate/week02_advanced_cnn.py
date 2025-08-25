"""
2주차: 고급 CNN 아키텍처
VGG, ResNet, DenseNet 구현 및 전이학습
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, Model
    from tensorflow.keras.applications import VGG16, ResNet50, DenseNet121
    from tensorflow.keras.datasets import cifar10
    from tensorflow.keras.utils import to_categorical
    TF_AVAILABLE = True
    print(f"TensorFlow 버전: {tf.__version__}")
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow를 사용할 수 없습니다.")

plt.rcParams['font.family'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class VGGNet:
    """VGG 네트워크 구현"""
    
    def __init__(self, input_shape=(32, 32, 3), num_classes=10, version='VGG16'):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.version = version
        self.model = None
        
    def build_vgg_block(self, x, num_filters, num_conv):
        """VGG 블록: Conv-Conv-Pool"""
        for _ in range(num_conv):
            x = layers.Conv2D(num_filters, (3, 3), padding='same', activation='relu')(x)
        x = layers.MaxPooling2D((2, 2))(x)
        return x
    
    def build_model(self):
        """VGG 모델 구축"""
        inputs = layers.Input(shape=self.input_shape)
        
        if self.version == 'VGG16':
            # VGG16 구조
            x = self.build_vgg_block(inputs, 64, 2)   # Block 1
            x = self.build_vgg_block(x, 128, 2)       # Block 2
            x = self.build_vgg_block(x, 256, 3)       # Block 3
            x = self.build_vgg_block(x, 512, 3)       # Block 4
            x = self.build_vgg_block(x, 512, 3)       # Block 5
        else:  # VGG19
            x = self.build_vgg_block(inputs, 64, 2)   # Block 1
            x = self.build_vgg_block(x, 128, 2)       # Block 2
            x = self.build_vgg_block(x, 256, 4)       # Block 3
            x = self.build_vgg_block(x, 512, 4)       # Block 4
            x = self.build_vgg_block(x, 512, 4)       # Block 5
        
        # Fully Connected Layers
        x = layers.Flatten()(x)
        x = layers.Dense(4096, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(4096, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs, name=self.version)
        
        print(f"\n=== {self.version} 모델 구조 ===")
        print(f"총 파라미터: {self.model.count_params():,}")
        
        return self.model
    
    def build_mini_vgg(self):
        """작은 VGG (CIFAR-10용)"""
        model = models.Sequential([
            # Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # FC Layers
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ], name='Mini-VGG')
        
        self.model = model
        print(f"\n=== Mini-VGG 모델 구조 ===")
        print(f"총 파라미터: {self.model.count_params():,}")
        
        return self.model


class ResNetBlock:
    """ResNet 블록 구현"""
    
    @staticmethod
    def identity_block(x, filters, kernel_size=3):
        """Identity 블록 (차원 변화 없음)"""
        f1, f2, f3 = filters
        
        # 잔차 저장
        x_shortcut = x
        
        # 첫 번째 컨볼루션
        x = layers.Conv2D(f1, (1, 1))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        # 두 번째 컨볼루션
        x = layers.Conv2D(f2, (kernel_size, kernel_size), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        # 세 번째 컨볼루션
        x = layers.Conv2D(f3, (1, 1))(x)
        x = layers.BatchNormalization()(x)
        
        # 잔차 연결
        x = layers.Add()([x, x_shortcut])
        x = layers.Activation('relu')(x)
        
        return x
    
    @staticmethod
    def convolutional_block(x, filters, kernel_size=3, stride=2):
        """Convolutional 블록 (차원 변화 있음)"""
        f1, f2, f3 = filters
        
        # 잔차 저장
        x_shortcut = x
        
        # 첫 번째 컨볼루션
        x = layers.Conv2D(f1, (1, 1), strides=(stride, stride))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        # 두 번째 컨볼루션
        x = layers.Conv2D(f2, (kernel_size, kernel_size), padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        # 세 번째 컨볼루션
        x = layers.Conv2D(f3, (1, 1))(x)
        x = layers.BatchNormalization()(x)
        
        # 숏컷 경로 (차원 맞추기)
        x_shortcut = layers.Conv2D(f3, (1, 1), strides=(stride, stride))(x_shortcut)
        x_shortcut = layers.BatchNormalization()(x_shortcut)
        
        # 잔차 연결
        x = layers.Add()([x, x_shortcut])
        x = layers.Activation('relu')(x)
        
        return x


class ResNet:
    """ResNet 구현"""
    
    def __init__(self, input_shape=(32, 32, 3), num_classes=10):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_resnet18(self):
        """ResNet-18 구축 (더 간단한 버전)"""
        inputs = layers.Input(shape=self.input_shape)
        
        # Initial Conv
        x = layers.Conv2D(64, (7, 7), strides=(2, 2), padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)
        
        # ResNet Blocks
        # Stage 1
        x = ResNetBlock.convolutional_block(x, [64, 64, 64], stride=1)
        x = ResNetBlock.identity_block(x, [64, 64, 64])
        
        # Stage 2
        x = ResNetBlock.convolutional_block(x, [128, 128, 128], stride=2)
        x = ResNetBlock.identity_block(x, [128, 128, 128])
        
        # Stage 3
        x = ResNetBlock.convolutional_block(x, [256, 256, 256], stride=2)
        x = ResNetBlock.identity_block(x, [256, 256, 256])
        
        # Stage 4
        x = ResNetBlock.convolutional_block(x, [512, 512, 512], stride=2)
        x = ResNetBlock.identity_block(x, [512, 512, 512])
        
        # Output
        x = layers.GlobalAveragePooling2D()(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs, name='ResNet18')
        
        print(f"\n=== ResNet-18 모델 구조 ===")
        print(f"총 파라미터: {self.model.count_params():,}")
        
        return self.model
    
    def build_mini_resnet(self):
        """작은 ResNet (CIFAR-10용)"""
        inputs = layers.Input(shape=self.input_shape)
        
        # Initial Conv
        x = layers.Conv2D(16, (3, 3), padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        # ResNet Blocks (간소화)
        # Block 1
        x = ResNetBlock.convolutional_block(x, [16, 16, 64], stride=1)
        x = ResNetBlock.identity_block(x, [16, 16, 64])
        
        # Block 2
        x = ResNetBlock.convolutional_block(x, [32, 32, 128], stride=2)
        x = ResNetBlock.identity_block(x, [32, 32, 128])
        
        # Block 3
        x = ResNetBlock.convolutional_block(x, [64, 64, 256], stride=2)
        x = ResNetBlock.identity_block(x, [64, 64, 256])
        
        # Output
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs, name='Mini-ResNet')
        
        print(f"\n=== Mini-ResNet 모델 구조 ===")
        print(f"총 파라미터: {self.model.count_params():,}")
        
        return self.model


class DenseNetBlock:
    """DenseNet 블록 구현"""
    
    @staticmethod
    def dense_block(x, num_layers, growth_rate):
        """Dense 블록"""
        concat_layers = [x]
        
        for _ in range(num_layers):
            # BN-ReLU-Conv
            bn = layers.BatchNormalization()(x)
            relu = layers.Activation('relu')(bn)
            conv = layers.Conv2D(growth_rate, (3, 3), padding='same')(relu)
            
            # Concatenate
            concat_layers.append(conv)
            x = layers.Concatenate()(concat_layers)
        
        return x
    
    @staticmethod
    def transition_block(x, compression_factor=0.5):
        """Transition 블록"""
        num_filters = int(x.shape[-1] * compression_factor)
        
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.Conv2D(num_filters, (1, 1))(x)
        x = layers.AveragePooling2D((2, 2))(x)
        
        return x


class DenseNet:
    """DenseNet 구현"""
    
    def __init__(self, input_shape=(32, 32, 3), num_classes=10):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
    
    def build_mini_densenet(self, growth_rate=12, num_dense_blocks=3):
        """작은 DenseNet (CIFAR-10용)"""
        inputs = layers.Input(shape=self.input_shape)
        
        # Initial Conv
        x = layers.Conv2D(2 * growth_rate, (3, 3), padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        
        # Dense Blocks
        for i in range(num_dense_blocks):
            x = DenseNetBlock.dense_block(x, num_layers=4, growth_rate=growth_rate)
            if i < num_dense_blocks - 1:
                x = DenseNetBlock.transition_block(x)
        
        # Output
        x = layers.BatchNormalization()(x)
        x = layers.Activation('relu')(x)
        x = layers.GlobalAveragePooling2D()(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs, name='Mini-DenseNet')
        
        print(f"\n=== Mini-DenseNet 모델 구조 ===")
        print(f"총 파라미터: {self.model.count_params():,}")
        
        return self.model


class TransferLearning:
    """전이학습 구현"""
    
    def __init__(self, base_model_name='VGG16', input_shape=(32, 32, 3), num_classes=10):
        self.base_model_name = base_model_name
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        
    def build_transfer_model(self, trainable=False):
        """전이학습 모델 구축"""
        
        # 기본 모델 로드 (ImageNet 가중치)
        if self.base_model_name == 'VGG16':
            base_model = VGG16(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape
            )
        elif self.base_model_name == 'ResNet50':
            base_model = ResNet50(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape
            )
        elif self.base_model_name == 'DenseNet121':
            base_model = DenseNet121(
                weights='imagenet',
                include_top=False,
                input_shape=self.input_shape
            )
        else:
            raise ValueError(f"Unknown model: {self.base_model_name}")
        
        # 기본 모델 동결/해제
        base_model.trainable = trainable
        
        # 새로운 분류기 추가
        inputs = layers.Input(shape=self.input_shape)
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(self.num_classes, activation='softmax')(x)
        
        self.model = Model(inputs, outputs, name=f'Transfer-{self.base_model_name}')
        
        print(f"\n=== 전이학습 모델: {self.base_model_name} ===")
        print(f"기본 모델 훈련 가능: {trainable}")
        print(f"총 파라미터: {self.model.count_params():,}")
        print(f"훈련 가능 파라미터: {sum([tf.size(w).numpy() for w in self.model.trainable_weights]):,}")
        
        return self.model


class ModelComparison:
    """모델 비교 및 분석"""
    
    @staticmethod
    def compare_architectures():
        """아키텍처 비교"""
        print("\n" + "="*60)
        print("CNN 아키텍처 비교")
        print("="*60)
        
        architectures = {
            'VGG': {
                '특징': '단순한 3x3 Conv 반복',
                '장점': '구조가 단순하고 이해하기 쉬움',
                '단점': '파라미터가 많고 메모리 사용량이 큼',
                '깊이': '16-19층'
            },
            'ResNet': {
                '특징': '잔차 연결(Skip Connection)',
                '장점': '매우 깊은 네트워크 훈련 가능',
                '단점': '구현이 복잡함',
                '깊이': '50-152층'
            },
            'DenseNet': {
                '특징': '모든 레이어가 연결됨',
                '장점': '파라미터 효율적, 특징 재사용',
                '단점': '메모리 사용량이 많음',
                '깊이': '121-264층'
            }
        }
        
        for name, info in architectures.items():
            print(f"\n{name}:")
            for key, value in info.items():
                print(f"  {key}: {value}")
    
    @staticmethod
    def plot_model_comparison(results):
        """모델 성능 비교 시각화"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        models = list(results.keys())
        
        # 정확도 비교
        accuracies = [results[m]['accuracy'] for m in models]
        axes[0].bar(models, accuracies, color=['blue', 'green', 'red'])
        axes[0].set_title('Model Accuracy')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_ylim([0, 1])
        
        # 파라미터 수 비교
        params = [results[m]['params'] for m in models]
        axes[1].bar(models, params, color=['blue', 'green', 'red'])
        axes[1].set_title('Number of Parameters')
        axes[1].set_ylabel('Parameters')
        
        # 훈련 시간 비교
        times = [results[m]['time'] for m in models]
        axes[2].bar(models, times, color=['blue', 'green', 'red'])
        axes[2].set_title('Training Time')
        axes[2].set_ylabel('Time (seconds)')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png')
        plt.show()


def quick_test():
    """빠른 테스트"""
    print("\n" + "="*60)
    print("고급 CNN 아키텍처 빠른 테스트")
    print("="*60)
    
    # CIFAR-10 데이터 로드 (작은 부분집합)
    print("\n[1] 데이터 로드...")
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    
    # 작은 부분집합만 사용
    X_train = X_train[:1000] / 255.0
    y_train = y_train[:1000]
    X_test = X_test[:200] / 255.0
    y_test = y_test[:200]
    
    y_train_cat = to_categorical(y_train, 10)
    y_test_cat = to_categorical(y_test, 10)
    
    print(f"   훈련 데이터: {X_train.shape}")
    print(f"   테스트 데이터: {X_test.shape}")
    
    results = {}
    
    # Mini-VGG 테스트
    print("\n[2] Mini-VGG 테스트...")
    vgg = VGGNet(input_shape=(32, 32, 3), num_classes=10)
    vgg_model = vgg.build_mini_vgg()
    vgg_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    import time
    start_time = time.time()
    vgg_history = vgg_model.fit(X_train, y_train_cat, epochs=3, batch_size=32, 
                                validation_split=0.2, verbose=0)
    train_time = time.time() - start_time
    
    test_loss, test_acc = vgg_model.evaluate(X_test, y_test_cat, verbose=0)
    results['Mini-VGG'] = {
        'accuracy': test_acc,
        'params': vgg_model.count_params(),
        'time': train_time
    }
    print(f"   정확도: {test_acc:.4f}")
    
    # Mini-ResNet 테스트
    print("\n[3] Mini-ResNet 테스트...")
    resnet = ResNet(input_shape=(32, 32, 3), num_classes=10)
    resnet_model = resnet.build_mini_resnet()
    resnet_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    start_time = time.time()
    resnet_history = resnet_model.fit(X_train, y_train_cat, epochs=3, batch_size=32,
                                      validation_split=0.2, verbose=0)
    train_time = time.time() - start_time
    
    test_loss, test_acc = resnet_model.evaluate(X_test, y_test_cat, verbose=0)
    results['Mini-ResNet'] = {
        'accuracy': test_acc,
        'params': resnet_model.count_params(),
        'time': train_time
    }
    print(f"   정확도: {test_acc:.4f}")
    
    # Mini-DenseNet 테스트
    print("\n[4] Mini-DenseNet 테스트...")
    densenet = DenseNet(input_shape=(32, 32, 3), num_classes=10)
    densenet_model = densenet.build_mini_densenet()
    densenet_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    start_time = time.time()
    densenet_history = densenet_model.fit(X_train, y_train_cat, epochs=3, batch_size=32,
                                          validation_split=0.2, verbose=0)
    train_time = time.time() - start_time
    
    test_loss, test_acc = densenet_model.evaluate(X_test, y_test_cat, verbose=0)
    results['Mini-DenseNet'] = {
        'accuracy': test_acc,
        'params': densenet_model.count_params(),
        'time': train_time
    }
    print(f"   정확도: {test_acc:.4f}")
    
    # 결과 비교
    print("\n" + "="*60)
    print("모델 성능 비교")
    print("="*60)
    print(f"{'모델':<15} {'정확도':<10} {'파라미터':<15} {'훈련시간(초)':<10}")
    print("-"*60)
    for model_name, result in results.items():
        print(f"{model_name:<15} {result['accuracy']:<10.4f} {result['params']:<15,} {result['time']:<10.2f}")
    
    # 시각화
    ModelComparison.plot_model_comparison(results)
    
    # 아키텍처 비교
    ModelComparison.compare_architectures()
    
    print("\n[완료] 고급 CNN 아키텍처 테스트 완료!")
    print("생성된 파일: model_comparison.png")


def main():
    """메인 실행 함수"""
    print("="*60)
    print("2주차: 고급 CNN 아키텍처")
    print("="*60)
    
    if TF_AVAILABLE:
        quick_test()
    else:
        print("TensorFlow가 필요합니다.")


if __name__ == "__main__":
    main()