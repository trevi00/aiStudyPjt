"""
딥러닝 이미지 분류: 동물 분류 시스템
CIFAR-10 데이터셋을 사용한 CNN 모델링
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras 임포트
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, callbacks
    from tensorflow.keras.datasets import cifar10
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    TF_AVAILABLE = True
    print(f"TensorFlow 버전: {tf.__version__}")
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow를 사용할 수 없습니다.")

# PyTorch 임포트
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import torchvision
    import torchvision.transforms as transforms
    PYTORCH_AVAILABLE = True
    print(f"PyTorch 버전: {torch.__version__}")
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch를 사용할 수 없습니다.")

plt.rcParams['font.family'] = ['DejaVu Sans', 'SimHei', 'Malgun Gothic']
plt.rcParams['axes.unicode_minus'] = False

class AnimalImageDataset:
    """동물 이미지 데이터셋 처리 클래스"""
    
    def __init__(self):
        self.class_names = [
            '비행기', '자동차', '새', '고양이', '사슴',
            '개', '개구리', '말', '배', '트럭'
        ]
        self.class_names_en = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
        # 실제 동물 클래스만 필터링
        self.animal_classes = [2, 3, 4, 5, 6, 7]  # 새, 고양이, 사슴, 개, 개구리, 말
        self.animal_names = ['새', '고양이', '사슴', '개', '개구리', '말']
        
    def load_cifar10_data(self, animal_only=True):
        """CIFAR-10 데이터 로드"""
        if not TF_AVAILABLE:
            print("TensorFlow가 필요합니다.")
            return None
            
        print("CIFAR-10 데이터셋 로드 중...")
        (X_train, y_train), (X_test, y_test) = cifar10.load_data()
        
        if animal_only:
            # 동물 클래스만 필터링
            train_mask = np.isin(y_train.flatten(), self.animal_classes)
            test_mask = np.isin(y_test.flatten(), self.animal_classes)
            
            X_train = X_train[train_mask]
            y_train = y_train[train_mask]
            X_test = X_test[test_mask]
            y_test = y_test[test_mask]
            
            # 라벨 재매핑 (0~5로)
            label_map = {old: new for new, old in enumerate(self.animal_classes)}
            y_train = np.array([label_map[label[0]] for label in y_train])
            y_test = np.array([label_map[label[0]] for label in y_test])
            
            print(f"동물 클래스만 필터링: {len(self.animal_names)}개 클래스")
        else:
            y_train = y_train.flatten()
            y_test = y_test.flatten()
            print("전체 CIFAR-10 클래스 사용: 10개 클래스")
        
        print(f"훈련 데이터: {X_train.shape}")
        print(f"테스트 데이터: {X_test.shape}")
        
        return X_train, y_train, X_test, y_test
    
    def preprocess_data(self, X_train, y_train, X_test, y_test, num_classes):
        """데이터 전처리"""
        # 픽셀 값 정규화 (0-1)
        X_train_norm = X_train.astype('float32') / 255.0
        X_test_norm = X_test.astype('float32') / 255.0
        
        # 원-핫 인코딩
        y_train_cat = to_categorical(y_train, num_classes)
        y_test_cat = to_categorical(y_test, num_classes)
        
        print(f"전처리 완료:")
        print(f"- 입력 shape: {X_train_norm.shape}")
        print(f"- 라벨 shape: {y_train_cat.shape}")
        
        return X_train_norm, y_train_cat, X_test_norm, y_test_cat
    
    def analyze_dataset(self, X_train, y_train, animal_only=True):
        """데이터셋 분석 및 시각화"""
        class_names = self.animal_names if animal_only else self.class_names
        
        # 클래스 분포
        unique, counts = np.unique(y_train, return_counts=True)
        
        plt.figure(figsize=(12, 5))
        
        # 클래스 분포 막대 그래프
        plt.subplot(1, 2, 1)
        plt.bar(range(len(unique)), counts, color='skyblue')
        plt.xlabel('클래스')
        plt.ylabel('샘플 수')
        plt.title('클래스별 데이터 분포')
        plt.xticks(range(len(unique)), [class_names[i] for i in unique], rotation=45)
        
        # 샘플 이미지 표시
        plt.subplot(1, 2, 2)
        sample_images = []
        for class_idx in unique:
            # 해당 클래스의 첫 번째 이미지 찾기
            first_idx = np.where(y_train == class_idx)[0][0]
            sample_images.append(X_train[first_idx])
        
        # 이미지 그리드 생성 (2x3 또는 필요에 따라 조정)
        rows = 2
        cols = 3
        for i, img in enumerate(sample_images[:6]):
            plt.subplot(2, 3, i + 1)
            plt.imshow(img)
            plt.title(class_names[unique[i]])
            plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('animal_dataset_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return unique, counts

class TensorFlowCNNModel:
    """TensorFlow 기반 CNN 모델"""
    
    def __init__(self, input_shape, num_classes, model_type='simple'):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_type = model_type
        self.model = None
        self.history = None
        
    def build_model(self):
        """CNN 모델 구조 정의"""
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
            # 고급 CNN
            self.model = models.Sequential([
                # 첫 번째 블록
                layers.Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
                layers.BatchNormalization(),
                layers.Conv2D(32, (3, 3), activation='relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # 두 번째 블록
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.BatchNormalization(),
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.MaxPooling2D((2, 2)),
                layers.Dropout(0.25),
                
                # 세 번째 블록
                layers.Conv2D(128, (3, 3), activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.25),
                
                # 완전연결층
                layers.Flatten(),
                layers.Dense(512, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                layers.Dense(self.num_classes, activation='softmax')
            ])
        
        # 컴파일
        self.model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"\n=== {self.model_type.upper()} CNN 모델 구조 ===")
        self.model.summary()
        
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, use_augmentation=True):
        """모델 훈련"""
        # 데이터 증강
        if use_augmentation:
            datagen = ImageDataGenerator(
                rotation_range=20,
                width_shift_range=0.2,
                height_shift_range=0.2,
                horizontal_flip=True,
                zoom_range=0.2
            )
            datagen.fit(X_train)
        
        # 콜백 설정
        callbacks_list = [
            callbacks.EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7),
            callbacks.ModelCheckpoint('best_animal_model.h5', save_best_only=True, monitor='val_accuracy')
        ]
        
        print(f"\n=== {self.model_type.upper()} CNN 훈련 시작 ===")
        
        if use_augmentation:
            self.history = self.model.fit(
                datagen.flow(X_train, y_train, batch_size=batch_size),
                steps_per_epoch=len(X_train) // batch_size,
                epochs=epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks_list,
                verbose=1
            )
        else:
            self.history = self.model.fit(
                X_train, y_train,
                batch_size=batch_size,
                epochs=epochs,
                validation_data=(X_val, y_val),
                callbacks=callbacks_list,
                verbose=1
            )
        
        return self.history
    
    def evaluate(self, X_test, y_test, class_names):
        """모델 평가"""
        # 예측
        y_pred = self.model.predict(X_test)
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_test, axis=1)
        
        # 정확도
        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        
        print(f"\n=== {self.model_type.upper()} CNN 성능 ===")
        print(f"테스트 정확도: {test_accuracy:.4f}")
        print(f"테스트 손실: {test_loss:.4f}")
        
        # 분류 보고서
        print("\n상세 분류 보고서:")
        print(classification_report(y_true_classes, y_pred_classes, target_names=class_names))
        
        # 혼동 행렬
        cm = confusion_matrix(y_true_classes, y_pred_classes)
        
        return {
            'accuracy': test_accuracy,
            'loss': test_loss,
            'predictions': y_pred_classes,
            'true_labels': y_true_classes,
            'confusion_matrix': cm,
            'classification_report': classification_report(y_true_classes, y_pred_classes, target_names=class_names, output_dict=True)
        }

class PyTorchCNN(nn.Module):
    """PyTorch 기반 CNN 모델"""
    
    def __init__(self, num_classes=6):
        super(PyTorchCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Pooling and dropout
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        self.dropout_fc = nn.Dropout(0.5)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 4 * 4, 512)  # 32x32 -> 4x4 after 3 poolings
        self.fc2 = nn.Linear(512, num_classes)
        
    def forward(self, x):
        # First block
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.dropout(x)
        
        # Second block
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.dropout(x)
        
        # Third block
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.dropout(x)
        
        # Flatten and fully connected
        x = x.view(-1, 128 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.dropout_fc(x)
        x = self.fc2(x)
        
        return x

class PyTorchTrainer:
    """PyTorch 모델 훈련 클래스"""
    
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        
    def train(self, train_loader, val_loader, epochs=50, lr=0.001):
        """모델 훈련"""
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
        
        print("\n=== PyTorch CNN 훈련 시작 ===")
        
        for epoch in range(epochs):
            # 훈련 모드
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
            
            # 검증 모드
            self.model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            # 메트릭 계산
            train_acc = 100 * train_correct / train_total
            val_acc = 100 * val_correct / val_total
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            # 학습률 조정
            scheduler.step(avg_val_loss)
            
            # 기록
            self.history['train_loss'].append(avg_train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(avg_val_loss)
            self.history['val_acc'].append(val_acc)
            
            # 출력 (5 에포크마다)
            if (epoch + 1) % 5 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                      f'Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        return self.history
    
    def evaluate(self, test_loader, class_names):
        """모델 평가"""
        self.model.eval()
        
        all_predictions = []
        all_labels = []
        test_loss = 0
        correct = 0
        total = 0
        
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                test_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        accuracy = 100 * correct / total
        avg_loss = test_loss / len(test_loader)
        
        print(f"\n=== PyTorch CNN 성능 ===")
        print(f"테스트 정확도: {accuracy:.2f}%")
        print(f"테스트 손실: {avg_loss:.4f}")
        
        # 분류 보고서
        print("\n상세 분류 보고서:")
        print(classification_report(all_labels, all_predictions, target_names=class_names))
        
        # 혼동 행렬
        cm = confusion_matrix(all_labels, all_predictions)
        
        return {
            'accuracy': accuracy / 100,
            'loss': avg_loss,
            'predictions': np.array(all_predictions),
            'true_labels': np.array(all_labels),
            'confusion_matrix': cm,
            'classification_report': classification_report(all_labels, all_predictions, target_names=class_names, output_dict=True)
        }

class AnimalImageVisualization:
    """시각화 클래스"""
    
    @staticmethod
    def plot_training_history(tf_history, pytorch_history):
        """훈련 과정 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # TensorFlow 손실
        axes[0, 0].plot(tf_history.history['loss'], label='Train Loss', color='blue')
        axes[0, 0].plot(tf_history.history['val_loss'], label='Val Loss', color='red')
        axes[0, 0].set_title('TensorFlow CNN - Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # TensorFlow 정확도
        axes[0, 1].plot(tf_history.history['accuracy'], label='Train Acc', color='blue')
        axes[0, 1].plot(tf_history.history['val_accuracy'], label='Val Acc', color='red')
        axes[0, 1].set_title('TensorFlow CNN - Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # PyTorch 손실
        axes[1, 0].plot(pytorch_history['train_loss'], label='Train Loss', color='green')
        axes[1, 0].plot(pytorch_history['val_loss'], label='Val Loss', color='orange')
        axes[1, 0].set_title('PyTorch CNN - Loss')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # PyTorch 정확도
        axes[1, 1].plot([acc/100 for acc in pytorch_history['train_acc']], label='Train Acc', color='green')
        axes[1, 1].plot([acc/100 for acc in pytorch_history['val_acc']], label='Val Acc', color='orange')
        axes[1, 1].set_title('PyTorch CNN - Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_confusion_matrices(results_dict, class_names):
        """혼동 행렬 시각화"""
        fig, axes = plt.subplots(1, len(results_dict), figsize=(5*len(results_dict), 4))
        
        if len(results_dict) == 1:
            axes = [axes]
        
        for i, (model_name, results) in enumerate(results_dict.items()):
            cm = results['confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=class_names, yticklabels=class_names, ax=axes[i])
            axes[i].set_title(f'{model_name}\nAccuracy: {results["accuracy"]:.4f}')
            axes[i].set_xlabel('예측 라벨')
            axes[i].set_ylabel('실제 라벨')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_sample_predictions(X_test, results, class_names, num_samples=12):
        """예측 결과 샘플 시각화"""
        fig, axes = plt.subplots(3, 4, figsize=(12, 9))
        axes = axes.ravel()
        
        # 랜덤 샘플 선택
        indices = np.random.choice(len(X_test), num_samples, replace=False)
        
        for i, idx in enumerate(indices):
            # 이미지 표시
            axes[i].imshow(X_test[idx])
            axes[i].axis('off')
            
            # 예측 결과 표시
            true_label = class_names[results['true_labels'][idx]]
            pred_label = class_names[results['predictions'][idx]]
            
            color = 'green' if true_label == pred_label else 'red'
            axes[i].set_title(f'실제: {true_label}\n예측: {pred_label}', color=color, fontsize=10)
        
        plt.tight_layout()
        return fig

def main():
    """메인 실행 함수"""
    print("=== 딥러닝 이미지 분류: 동물 분류 시스템 ===")
    print("=" * 60)
    
    # 데이터 로드
    dataset = AnimalImageDataset()
    X_train, y_train, X_test, y_test = dataset.load_cifar10_data(animal_only=True)
    
    if X_train is None:
        print("데이터를 로드할 수 없습니다.")
        return
    
    # 데이터 분석
    unique_classes, counts = dataset.analyze_dataset(X_train, y_train, animal_only=True)
    
    # 데이터 전처리
    num_classes = len(dataset.animal_names)
    X_train_norm, y_train_cat, X_test_norm, y_test_cat = dataset.preprocess_data(
        X_train, y_train, X_test, y_test, num_classes
    )
    
    # 검증 세트 분할 (TensorFlow용)
    from sklearn.model_selection import train_test_split
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train_norm, y_train_cat, test_size=0.2, random_state=42
    )
    
    print(f"\n데이터 분할:")
    print(f"훈련: {X_train_split.shape[0]}, 검증: {X_val.shape[0]}, 테스트: {X_test_norm.shape[0]}")
    
    results = {}
    
    # TensorFlow 모델
    if TF_AVAILABLE:
        print("\n" + "="*50)
        print("TensorFlow CNN 모델 훈련")
        
        # 간단한 모델
        tf_simple = TensorFlowCNNModel(
            input_shape=(32, 32, 3), 
            num_classes=num_classes, 
            model_type='simple'
        )
        tf_simple.build_model()
        tf_simple_history = tf_simple.train(X_train_split, y_train_split, X_val, y_val, epochs=30)
        tf_simple_results = tf_simple.evaluate(X_test_norm, y_test_cat, dataset.animal_names)
        results['TensorFlow Simple'] = tf_simple_results
        
        # 고급 모델
        tf_advanced = TensorFlowCNNModel(
            input_shape=(32, 32, 3), 
            num_classes=num_classes, 
            model_type='advanced'
        )
        tf_advanced.build_model()
        tf_advanced_history = tf_advanced.train(X_train_split, y_train_split, X_val, y_val, epochs=30)
        tf_advanced_results = tf_advanced.evaluate(X_test_norm, y_test_cat, dataset.animal_names)
        results['TensorFlow Advanced'] = tf_advanced_results
    
    # PyTorch 모델
    if PYTORCH_AVAILABLE:
        print("\n" + "="*50)
        print("PyTorch CNN 모델 훈련")
        
        # 데이터 변환 및 로더 준비
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        # 커스텀 데이터셋 클래스
        class AnimalDataset(Dataset):
            def __init__(self, images, labels, transform=None):
                self.images = images
                self.labels = labels
                self.transform = transform
                
            def __len__(self):
                return len(self.images)
                
            def __getitem__(self, idx):
                image = self.images[idx]
                label = self.labels[idx]
                
                if self.transform:
                    image = self.transform(image)
                
                return image, label
        
        # 데이터 로더 생성
        train_dataset = AnimalDataset(X_train_split, np.argmax(y_train_split, axis=1), transform)
        val_dataset = AnimalDataset(X_val, np.argmax(y_val, axis=1), transform)
        test_dataset = AnimalDataset(X_test_norm, np.argmax(y_test_cat, axis=1), transform)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        # 모델 훈련
        pytorch_model = PyTorchCNN(num_classes=num_classes)
        pytorch_trainer = PyTorchTrainer(pytorch_model)
        pytorch_history = pytorch_trainer.train(train_loader, val_loader, epochs=30)
        pytorch_results = pytorch_trainer.evaluate(test_loader, dataset.animal_names)
        results['PyTorch'] = pytorch_results
    
    # 결과 비교
    print("\n" + "="*60)
    print("모델 성능 비교")
    print("="*60)
    print(f"{'모델':<20} {'정확도':<12} {'손실':<12}")
    print("-" * 50)
    
    for model_name, result in results.items():
        print(f"{model_name:<20} {result['accuracy']:<12.4f} {result['loss']:<12.4f}")
    
    # 시각화
    if results:
        print("\n시각화 생성 중...")
        
        # 훈련 과정 시각화 (TensorFlow와 PyTorch가 모두 있는 경우)
        if 'TensorFlow Simple' in results and 'PyTorch' in results:
            fig1 = AnimalImageVisualization.plot_training_history(tf_simple_history, pytorch_history)
            fig1.savefig('animal_classification_training.png', dpi=300, bbox_inches='tight')
        
        # 혼동 행렬
        fig2 = AnimalImageVisualization.plot_confusion_matrices(results, dataset.animal_names)
        fig2.savefig('animal_classification_confusion_matrix.png', dpi=300, bbox_inches='tight')
        
        # 예측 결과 샘플
        first_result = list(results.values())[0]
        fig3 = AnimalImageVisualization.plot_sample_predictions(
            X_test, first_result, dataset.animal_names
        )
        fig3.savefig('animal_classification_predictions.png', dpi=300, bbox_inches='tight')
        
        plt.show()
        
        print("시각화가 완료되었습니다:")
        print("- animal_dataset_analysis.png: 데이터셋 분석")
        print("- animal_classification_training.png: 훈련 과정")
        print("- animal_classification_confusion_matrix.png: 혼동 행렬")
        print("- animal_classification_predictions.png: 예측 결과 샘플")
    
    # 최고 성능 모델 선택
    if results:
        best_model = max(results.keys(), key=lambda x: results[x]['accuracy'])
        best_accuracy = results[best_model]['accuracy']
        
        print(f"\n🏆 최고 성능 모델: {best_model}")
        print(f"   정확도: {best_accuracy:.4f}")
        
        # 클래스별 성능 분석
        print(f"\n=== 클래스별 성능 분석 ({best_model}) ===")
        report = results[best_model]['classification_report']
        
        for i, class_name in enumerate(dataset.animal_names):
            if str(i) in report:
                precision = report[str(i)]['precision']
                recall = report[str(i)]['recall']
                f1 = report[str(i)]['f1-score']
                print(f"{class_name:<10}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")

if __name__ == "__main__":
    main()