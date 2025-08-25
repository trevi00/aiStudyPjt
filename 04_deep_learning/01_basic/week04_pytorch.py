"""
4주차: PyTorch 기초

이 모듈은 PyTorch를 사용한 딥러닝 모델 개발을 다룹니다.
동적 그래프의 장점과 유연한 모델 구축을 학습합니다.

주요 내용:
- 텐서 연산과 자동 미분
- nn.Module과 모델 정의
- 데이터셋과 데이터로더
- 훈련 루프 구현
- CIFAR-10 이미지 분류
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Dict, Optional, Union
import warnings
import time
import os

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

# PyTorch 임포트
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset, random_split
    import torchvision
    import torchvision.transforms as transforms
    PYTORCH_AVAILABLE = True
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch not available. Using NumPy simulation.")

class TensorOperations:
    """PyTorch 텐서 연산"""
    
    @staticmethod
    def demonstrate_tensor_basics():
        """텐서 기본 연산"""
        if not PYTORCH_AVAILABLE:
            print("PyTorch not available. Demonstrating with NumPy.")
            return
        
        print("=== PyTorch 텐서 기본 ===\n")
        
        # 1. 텐서 생성
        print("1. 텐서 생성:")
        
        # 다양한 생성 방법
        tensor_from_data = torch.tensor([1, 2, 3, 4], dtype=torch.float32)
        tensor_zeros = torch.zeros(2, 3)
        tensor_ones = torch.ones(2, 3)
        tensor_randn = torch.randn(2, 3)
        tensor_range = torch.arange(0, 10, 2)
        
        print(f"From data: {tensor_from_data}")
        print(f"Zeros: \n{tensor_zeros}")
        print(f"Random normal: \n{tensor_randn}")
        print(f"Range: {tensor_range}")
        
        # 2. 텐서 속성
        print(f"\n2. 텐서 속성:")
        print(f"Shape: {tensor_randn.shape}")
        print(f"Data type: {tensor_randn.dtype}")
        print(f"Device: {tensor_randn.device}")
        print(f"Requires grad: {tensor_randn.requires_grad}")
        
        # 3. 텐서 연산
        print(f"\n3. 텐서 연산:")
        a = torch.tensor([[1., 2.], [3., 4.]])
        b = torch.tensor([[5., 6.], [7., 8.]])
        
        print(f"A: \n{a}")
        print(f"B: \n{b}")
        print(f"A + B: \n{a + b}")
        print(f"A * B (element-wise): \n{a * b}")
        print(f"A @ B (matrix multiplication): \n{a @ b}")
        print(f"A transpose: \n{a.t()}")
        
        # 4. 자동 미분
        print(f"\n4. 자동 미분:")
        x = torch.tensor([2.0, 3.0], requires_grad=True)
        y = torch.sum(x**2)  # y = x1^2 + x2^2
        
        y.backward()  # 역전파
        print(f"x: {x}")
        print(f"y: {y}")
        print(f"dy/dx: {x.grad}")  # [2*x1, 2*x2] = [4, 6]
        
        # 5. GPU 사용
        if torch.cuda.is_available():
            print(f"\n5. GPU 연산:")
            device = torch.device('cuda')
            gpu_tensor = torch.randn(2, 3, device=device)
            print(f"GPU tensor: {gpu_tensor}")
        else:
            print(f"\n5. GPU 미사용 (CPU 모드)")

class CustomDataset(Dataset):
    """커스텀 데이터셋"""
    
    def __init__(self, data: np.ndarray, targets: np.ndarray, transform=None):
        self.data = data
        self.targets = targets
        self.transform = transform
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        target = self.targets[idx]
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample, target

class SimpleNet(nn.Module):
    """간단한 신경망"""
    
    def __init__(self, input_size: int, hidden_size: int, num_classes: int, dropout_rate: float = 0.3):
        super(SimpleNet, self).__init__()
        
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, num_classes)
        self.dropout = nn.Dropout(dropout_rate)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

class ConvNet(nn.Module):
    """합성곱 신경망"""
    
    def __init__(self, num_classes: int = 10):
        super(ConvNet, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
        # Dropout
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        # Conv block 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        
        # Conv block 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        
        # Conv block 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x

class CIFAR10Classifier:
    """CIFAR-10 분류기"""
    
    def __init__(self, model_type: str = 'cnn'):
        self.model_type = model_type
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                           'dog', 'frog', 'horse', 'ship', 'truck']
        
    def load_data(self, batch_size: int = 128):
        """CIFAR-10 데이터 로드"""
        if not PYTORCH_AVAILABLE:
            # 더미 데이터 생성
            train_data = np.random.randn(1000, 32, 32, 3)
            train_labels = np.random.randint(0, 10, 1000)
            test_data = np.random.randn(200, 32, 32, 3)
            test_labels = np.random.randint(0, 10, 200)
            
            train_dataset = CustomDataset(train_data, train_labels)
            test_dataset = CustomDataset(test_data, test_labels)
            
            self.train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            self.test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
            return
        
        # 데이터 변환
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
        
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
        
        # 데이터셋 로드 (더미 데이터로 빠른 데모)
        print("CIFAR-10 다운로드 대신 더미 데이터 사용 (빠른 데모)")
        
        # 더미 데이터 생성 (CIFAR-10과 같은 형태)
        train_data = torch.randn(1000, 3, 32, 32)
        train_labels = torch.randint(0, 10, (1000,))
        test_data = torch.randn(200, 3, 32, 32)
        test_labels = torch.randint(0, 10, (200,))
        
        # 정규화 적용
        train_data = (train_data - 0.5) / 0.5  # -1 ~ 1 범위로 정규화
        test_data = (test_data - 0.5) / 0.5
        
        from torch.utils.data import TensorDataset
        train_dataset = TensorDataset(train_data, train_labels)
        test_dataset = TensorDataset(test_data, test_labels)
        
        # 데이터로더 생성
        self.train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )
        
        self.test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )
        
        print(f"Training samples: {len(train_dataset)}")
        print(f"Test samples: {len(test_dataset)}")
    
    def build_model(self):
        """모델 구축"""
        if not PYTORCH_AVAILABLE:
            print("PyTorch not available.")
            return
        
        if self.model_type == 'simple':
            self.model = SimpleNet(input_size=32*32*3, hidden_size=512, num_classes=10)
        elif self.model_type == 'cnn':
            self.model = ConvNet(num_classes=10)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        self.model = self.model.to(self.device)
        
        # 모델 파라미터 수 계산
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Model device: {next(self.model.parameters()).device}")
    
    def train(self, num_epochs: int = 30, learning_rate: float = 0.001):
        """모델 훈련"""
        if not PYTORCH_AVAILABLE or self.model is None:
            print("Model not available.")
            return {}
        
        # 손실 함수와 옵티마이저
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        
        # 학습률 스케줄러
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        
        # 훈련 기록
        train_losses = []
        train_accuracies = []
        val_accuracies = []
        
        print(f"Starting training on {self.device}...")
        
        for epoch in range(num_epochs):
            # 훈련 모드
            self.model.train()
            running_loss = 0.0
            correct_train = 0
            total_train = 0
            
            for batch_idx, (data, targets) in enumerate(self.train_loader):
                data, targets = data.to(self.device), targets.to(self.device)
                
                # 순전파
                optimizer.zero_grad()
                outputs = self.model(data)
                loss = criterion(outputs, targets)
                
                # 역전파 및 최적화
                loss.backward()
                optimizer.step()
                
                # 통계
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total_train += targets.size(0)
                correct_train += predicted.eq(targets).sum().item()
                
                # 진행 상황 출력
                if batch_idx % 100 == 0:
                    print(f'Epoch [{epoch+1}/{num_epochs}] '
                          f'Batch [{batch_idx}/{len(self.train_loader)}] '
                          f'Loss: {loss.item():.4f}')
            
            # 에포크 통계
            epoch_loss = running_loss / len(self.train_loader)
            epoch_acc = 100. * correct_train / total_train
            
            train_losses.append(epoch_loss)
            train_accuracies.append(epoch_acc)
            
            # 검증
            val_acc = self.evaluate()
            val_accuracies.append(val_acc)
            
            # 학습률 조정
            scheduler.step()
            
            print(f'Epoch [{epoch+1}/{num_epochs}] '
                  f'Loss: {epoch_loss:.4f} '
                  f'Train Acc: {epoch_acc:.2f}% '
                  f'Val Acc: {val_acc:.2f}% '
                  f'LR: {optimizer.param_groups[0]["lr"]:.6f}')
        
        return {
            'train_losses': train_losses,
            'train_accuracies': train_accuracies,
            'val_accuracies': val_accuracies
        }
    
    def evaluate(self):
        """모델 평가"""
        if not PYTORCH_AVAILABLE or self.model is None:
            return 0.0
        
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, targets in self.test_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                outputs = self.model(data)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        accuracy = 100. * correct / total
        return accuracy
    
    def predict_sample(self, data_loader, num_samples: int = 5):
        """샘플 예측"""
        if not PYTORCH_AVAILABLE or self.model is None:
            return []
        
        self.model.eval()
        samples = []
        
        with torch.no_grad():
            for data, targets in data_loader:
                data, targets = data.to(self.device), targets.to(self.device)
                outputs = self.model(data)
                probabilities = F.softmax(outputs, dim=1)
                
                for i in range(min(num_samples, data.size(0))):
                    samples.append({
                        'image': data[i].cpu(),
                        'true_label': targets[i].cpu().item(),
                        'predicted_label': outputs[i].argmax().cpu().item(),
                        'probabilities': probabilities[i].cpu().numpy(),
                        'confidence': probabilities[i].max().cpu().item()
                    })
                    
                    if len(samples) >= num_samples:
                        return samples
        
        return samples

class AdvancedFeatures:
    """고급 기능들"""
    
    @staticmethod
    def custom_loss_function():
        """커스텀 손실 함수"""
        if not PYTORCH_AVAILABLE:
            print("PyTorch not available.")
            return
        
        print("=== 커스텀 손실 함수 ===\n")
        
        class FocalLoss(nn.Module):
            """Focal Loss 구현"""
            def __init__(self, alpha=1, gamma=2):
                super(FocalLoss, self).__init__()
                self.alpha = alpha
                self.gamma = gamma
            
            def forward(self, inputs, targets):
                ce_loss = F.cross_entropy(inputs, targets, reduction='none')
                pt = torch.exp(-ce_loss)
                focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
                return focal_loss.mean()
        
        # 예제 사용
        focal_loss = FocalLoss(alpha=1, gamma=2)
        inputs = torch.randn(8, 10, requires_grad=True)
        targets = torch.randint(0, 10, (8,))
        
        loss = focal_loss(inputs, targets)
        print(f"Focal Loss: {loss.item():.4f}")
        
        return focal_loss
    
    @staticmethod
    def learning_rate_finder():
        """학습률 파인더"""
        if not PYTORCH_AVAILABLE:
            print("PyTorch not available.")
            return []
        
        print("=== 학습률 파인더 ===\n")
        
        # 간단한 모델과 데이터
        model = nn.Linear(10, 1)
        X = torch.randn(100, 10)
        y = torch.randn(100, 1)
        
        criterion = nn.MSELoss()
        lrs = []
        losses = []
        
        # 학습률 범위
        lr_min, lr_max = 1e-7, 1
        num_steps = 100
        
        for i in range(num_steps):
            lr = lr_min * (lr_max / lr_min) ** (i / (num_steps - 1))
            optimizer = optim.SGD(model.parameters(), lr=lr)
            
            # 한 스텝 훈련
            optimizer.zero_grad()
            output = model(X)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            
            lrs.append(lr)
            losses.append(loss.item())
        
        print(f"LR range: {lr_min:.1e} - {lr_max:.1e}")
        print(f"Best LR (approximate): {lrs[np.argmin(losses)]:.1e}")
        
        return lrs, losses

def create_visualizations(history=None, samples=None):
    """시각화 생성"""
    fig = plt.figure(figsize=(16, 12))
    
    if history:
        # 1. 훈련 손실
        ax1 = plt.subplot(3, 3, 1)
        ax1.plot(history['train_losses'], 'b-', label='Train Loss', linewidth=2)
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 정확도
        ax2 = plt.subplot(3, 3, 2)
        ax2.plot(history['train_accuracies'], 'b-', label='Train Acc', linewidth=2)
        ax2.plot(history['val_accuracies'], 'r-', label='Val Acc', linewidth=2)
        ax2.set_title('Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
    
    # 3. 학습률 파인더
    if PYTORCH_AVAILABLE:
        ax3 = plt.subplot(3, 3, 3)
        lrs, losses = AdvancedFeatures.learning_rate_finder()
        ax3.semilogx(lrs, losses, 'g-', linewidth=2)
        ax3.set_title('Learning Rate Finder')
        ax3.set_xlabel('Learning Rate')
        ax3.set_ylabel('Loss')
        ax3.grid(True, alpha=0.3)
    
    # 4-6. 샘플 예측 결과
    if samples and len(samples) >= 3:
        for i in range(3):
            ax = plt.subplot(3, 3, 4 + i)
            
            # 이미지 표시 (CIFAR-10의 경우)
            if 'image' in samples[i]:
                img = samples[i]['image']
                if img.dim() == 3:  # C, H, W
                    img = img.permute(1, 2, 0)  # H, W, C로 변환
                    # 정규화 해제
                    mean = np.array([0.485, 0.456, 0.406])
                    std = np.array([0.229, 0.224, 0.225])
                    img = img * torch.tensor(std) + torch.tensor(mean)
                    img = torch.clamp(img, 0, 1)
                    
                ax.imshow(img)
                ax.axis('off')
                
                true_label = samples[i]['true_label']
                pred_label = samples[i]['predicted_label']
                confidence = samples[i]['confidence']
                
                class_names = ['plane', 'car', 'bird', 'cat', 'deer', 
                              'dog', 'frog', 'horse', 'ship', 'truck']
                
                title = f"True: {class_names[true_label]}\n"
                title += f"Pred: {class_names[pred_label]}\n"
                title += f"Conf: {confidence:.2f}"
                
                ax.set_title(title, fontsize=8)
    
    # 7. 모델 구조 시각화
    ax7 = plt.subplot(3, 3, 7)
    
    # CNN 아키텍처
    layers = ['Input\n32x32x3', 'Conv1\n32x32x32', 'Pool1\n16x16x32', 
              'Conv2\n16x16x64', 'Pool2\n8x8x64', 'Conv3\n8x8x128',
              'Pool3\n4x4x128', 'FC\n256', 'Output\n10']
    
    y_pos = np.arange(len(layers))
    ax7.barh(y_pos, [1]*len(layers), color='lightblue', alpha=0.7)
    ax7.set_yticks(y_pos)
    ax7.set_yticklabels(layers, fontsize=8)
    ax7.set_xlabel('Layer')
    ax7.set_title('CNN Architecture')
    ax7.invert_yaxis()
    
    # 8. 옵티마이저 비교
    ax8 = plt.subplot(3, 3, 8)
    
    # 시뮬레이션 데이터
    epochs = np.arange(1, 21)
    sgd_acc = 20 + 60 * (1 - np.exp(-epochs/8))
    adam_acc = 30 + 55 * (1 - np.exp(-epochs/5))
    rmsprop_acc = 25 + 58 * (1 - np.exp(-epochs/6))
    
    ax8.plot(epochs, sgd_acc, 'r-', label='SGD', linewidth=2)
    ax8.plot(epochs, adam_acc, 'b-', label='Adam', linewidth=2)
    ax8.plot(epochs, rmsprop_acc, 'g-', label='RMSprop', linewidth=2)
    
    ax8.set_title('Optimizer Comparison')
    ax8.set_xlabel('Epoch')
    ax8.set_ylabel('Accuracy (%)')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # 9. 배치 크기 효과
    ax9 = plt.subplot(3, 3, 9)
    
    batch_sizes = [16, 32, 64, 128, 256]
    train_times = [100, 70, 50, 40, 35]  # 상대적 훈련 시간
    memory_usage = [20, 35, 60, 100, 180]  # 상대적 메모리 사용량
    
    ax9_twin = ax9.twinx()
    
    line1 = ax9.plot(batch_sizes, train_times, 'b-o', label='Training Time')
    line2 = ax9_twin.plot(batch_sizes, memory_usage, 'r-s', label='Memory Usage')
    
    ax9.set_xlabel('Batch Size')
    ax9.set_ylabel('Relative Training Time', color='b')
    ax9_twin.set_ylabel('Relative Memory Usage', color='r')
    ax9.set_title('Batch Size Effects')
    
    # 범례 결합
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax9.legend(lines, labels, loc='center right')
    
    ax9.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('pytorch_basics.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """메인 실행 함수"""
    print("4주차: PyTorch 기초")
    print("=" * 50)
    
    if not PYTORCH_AVAILABLE:
        print("\n[경고] PyTorch가 설치되지 않았습니다.")
        print("설치: pip install torch torchvision")
        print("\n시뮬레이션 모드로 실행합니다.")
    
    # 1. 텐서 연산 기초
    print("\n" + "="*50)
    TensorOperations.demonstrate_tensor_basics()
    
    # 2. 모델 구축 및 훈련
    print("\n" + "="*50)
    print("CIFAR-10 분류")
    print("="*50)
    
    # 분류기 생성
    classifier = CIFAR10Classifier(model_type='cnn')
    
    # 데이터 로드
    classifier.load_data(batch_size=128)
    
    # 모델 구축
    classifier.build_model()
    
    if PYTORCH_AVAILABLE and classifier.model:
        # 훈련 (에포크를 줄여서 빠른 데모)
        print("\n모델 훈련 시작...")
        history = classifier.train(num_epochs=20, learning_rate=0.001)
        
        # 최종 평가
        final_accuracy = classifier.evaluate()
        print(f"\n최종 테스트 정확도: {final_accuracy:.2f}%")
        
        # 샘플 예측
        samples = classifier.predict_sample(classifier.test_loader, num_samples=5)
        
        print(f"\n샘플 예측 결과:")
        for i, sample in enumerate(samples[:3]):
            true_class = classifier.class_names[sample['true_label']]
            pred_class = classifier.class_names[sample['predicted_label']]
            confidence = sample['confidence']
            print(f"Sample {i+1}: {true_class} → {pred_class} ({confidence:.2%})")
        
        # 시각화
        create_visualizations(history, samples)
    else:
        # PyTorch 없을 때 더미 시각화
        create_visualizations(None, None)
    
    # 3. 고급 기능
    print("\n" + "="*50)
    print("고급 기능")
    print("="*50)
    
    AdvancedFeatures.custom_loss_function()
    
    # 요약
    print("\n" + "="*50)
    print("4주차 학습 요약")
    print("="*50)
    
    print("\n핵심 개념:")
    print("1. 텐서: 동적 그래프, 자동 미분 (autograd)")
    print("2. nn.Module: 모델 정의의 기본 클래스")
    print("3. DataLoader: 효율적인 배치 처리")
    print("4. 옵티마이저: SGD, Adam, RMSprop 등")
    print("5. 커스텀 구현: 데이터셋, 손실 함수, 훈련 루프")
    
    print("\nPyTorch vs TensorFlow:")
    print("- PyTorch: 동적 그래프, 직관적 디버깅, 연구 친화적")
    print("- TensorFlow: 정적 그래프, 프로덕션 최적화, Keras 통합")
    
    if PYTORCH_AVAILABLE:
        print(f"\nPyTorch {torch.__version__} 사용")
        print(f"CUDA 가속: {'가능' if torch.cuda.is_available() else '불가능'}")
    
    print(f"\n시각화가 'pytorch_basics.png'로 저장되었습니다.")

if __name__ == "__main__":
    main()