"""
딥러닝 회귀 문제: 집값 예측 시스템
Boston Housing Dataset과 California Housing Dataset을 사용한 회귀 모델링
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras 임포트
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, callbacks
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
    from torch.utils.data import Dataset, DataLoader
    PYTORCH_AVAILABLE = True
    print(f"PyTorch 버전: {torch.__version__}")
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch를 사용할 수 없습니다.")

plt.rcParams['font.family'] = ['DejaVu Sans', 'SimHei', 'Malgun Gothic']
plt.rcParams['axes.unicode_minus'] = False

class HousePriceDataset:
    """집값 데이터셋 처리 클래스"""
    
    def __init__(self, dataset_type='california'):
        self.dataset_type = dataset_type
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.feature_names = []
        
    def load_data(self):
        """데이터 로드"""
        # California Housing Dataset만 사용
        data = fetch_california_housing(as_frame=True)
        X = data.data
        y = data.target
        self.feature_names = data.feature_names
        print("California Housing Dataset 로드 완료")
        print(f"샘플 수: {X.shape[0]}, 특성 수: {X.shape[1]}")
        self.dataset_type = 'california'
        return X, y
        
    def preprocess_data(self, X, y, test_size=0.2, random_state=42):
        """데이터 전처리"""
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # 특성 정규화
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        X_test_scaled = self.scaler_X.transform(X_test)
        
        # 타겟 정규화 (회귀에서 도움이 됨)
        y_train_scaled = self.scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
        y_test_scaled = self.scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()
        
        return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled, y_train, y_test
    
    def analyze_data(self, X, y):
        """데이터 분석 및 시각화"""
        print("\n=== 데이터 기본 정보 ===")
        print(f"특성 정보:")
        for i, name in enumerate(self.feature_names):
            print(f"- {name}: 평균={X.iloc[:, i].mean():.3f}, 표준편차={X.iloc[:, i].std():.3f}")
        
        print(f"\n타겟 변수 정보:")
        print(f"- 평균 가격: ${y.mean():.2f}")
        print(f"- 가격 범위: ${y.min():.2f} ~ ${y.max():.2f}")
        print(f"- 표준편차: ${y.std():.2f}")
        
        # 상관관계 분석
        df = pd.concat([X, y.rename('Price')], axis=1)
        correlation_matrix = df.corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
        plt.title('특성 간 상관관계 매트릭스')
        plt.tight_layout()
        plt.savefig('house_price_correlation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return correlation_matrix

class TensorFlowRegressionModel:
    """TensorFlow 기반 회귀 모델"""
    
    def __init__(self, input_dim, model_type='simple'):
        self.input_dim = input_dim
        self.model_type = model_type
        self.model = None
        self.history = None
        
    def build_model(self):
        """모델 구조 정의"""
        if self.model_type == 'simple':
            # 간단한 Dense 네트워크
            self.model = models.Sequential([
                layers.Dense(64, activation='relu', input_shape=(self.input_dim,)),
                layers.Dropout(0.2),
                layers.Dense(32, activation='relu'),
                layers.Dropout(0.2),
                layers.Dense(16, activation='relu'),
                layers.Dense(1)  # 회귀는 출력층에 활성화 함수 없음
            ])
            
        elif self.model_type == 'deep':
            # 깊은 네트워크
            self.model = models.Sequential([
                layers.Dense(128, activation='relu', input_shape=(self.input_dim,)),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(64, activation='relu'),
                layers.BatchNormalization(), 
                layers.Dropout(0.3),
                layers.Dense(32, activation='relu'),
                layers.Dropout(0.2),
                layers.Dense(16, activation='relu'),
                layers.Dense(1)
            ])
            
        # 컴파일
        self.model.compile(
            optimizer='adam',
            loss='mse',  # 회귀 문제는 MSE 손실
            metrics=['mae']  # Mean Absolute Error도 모니터링
        )
        
        print(f"\n=== {self.model_type.upper()} 모델 구조 ===")
        self.model.summary()
        
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """모델 훈련"""
        # 콜백 설정
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss', patience=20, restore_best_weights=True
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=10, min_lr=1e-6
        )
        
        # 훈련
        print(f"\n=== {self.model_type.upper()} 모델 훈련 시작 ===")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        return self.history
    
    def evaluate(self, X_test, y_test, scaler_y=None):
        """모델 평가"""
        # 예측
        y_pred_scaled = self.model.predict(X_test)
        
        # 스케일링 해제 (원래 스케일로 복원)
        if scaler_y is not None:
            y_pred = scaler_y.inverse_transform(y_pred_scaled).flatten()
            y_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
        else:
            y_pred = y_pred_scaled.flatten()
            y_true = y_test
        
        # 메트릭 계산
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        print(f"\n=== {self.model_type.upper()} 모델 성능 ===")
        print(f"RMSE (Root Mean Square Error): ${rmse:.2f}")
        print(f"MAE (Mean Absolute Error): ${mae:.2f}")
        print(f"R² Score: {r2:.4f}")
        
        return {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'rmse': rmse,
            'y_pred': y_pred,
            'y_true': y_true
        }

class PyTorchRegressionModel(nn.Module):
    """PyTorch 기반 회귀 모델"""
    
    def __init__(self, input_dim, hidden_dims=[64, 32, 16]):
        super().__init__()
        
        layers_list = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers_list.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
            
        # 출력층
        layers_list.append(nn.Linear(prev_dim, 1))
        
        self.model = nn.Sequential(*layers_list)
        
    def forward(self, x):
        return self.model(x)

class PyTorchTrainer:
    """PyTorch 모델 훈련 클래스"""
    
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.history = {'train_loss': [], 'val_loss': []}
        
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32, lr=0.001):
        """모델 훈련"""
        # 데이터를 텐서로 변환
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).to(self.device)
        y_val_tensor = torch.FloatTensor(y_val).to(self.device)
        
        # 옵티마이저와 손실 함수
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        print("\n=== PyTorch 모델 훈련 시작 ===")
        
        for epoch in range(epochs):
            # 훈련 모드
            self.model.train()
            train_loss = 0
            
            # 배치 단위로 훈련
            for i in range(0, len(X_train_tensor), batch_size):
                batch_X = X_train_tensor[i:i+batch_size]
                batch_y = y_train_tensor[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = self.model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # 검증
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_tensor).squeeze()
                val_loss = criterion(val_outputs, y_val_tensor).item()
            
            # 기록
            avg_train_loss = train_loss / (len(X_train_tensor) // batch_size)
            self.history['train_loss'].append(avg_train_loss)
            self.history['val_loss'].append(val_loss)
            
            # 출력 (10 에포크마다)
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        return self.history
    
    def evaluate(self, X_test, y_test, scaler_y=None):
        """모델 평가"""
        self.model.eval()
        
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        
        with torch.no_grad():
            y_pred_scaled = self.model(X_test_tensor).squeeze().cpu().numpy()
        
        # 스케일링 해제
        if scaler_y is not None:
            y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
            y_true = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
        else:
            y_pred = y_pred_scaled
            y_true = y_test
        
        # 메트릭 계산
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        print(f"\n=== PyTorch 모델 성능 ===")
        print(f"RMSE: ${rmse:.2f}")
        print(f"MAE: ${mae:.2f}")
        print(f"R² Score: {r2:.4f}")
        
        return {
            'mse': mse,
            'mae': mae, 
            'r2': r2,
            'rmse': rmse,
            'y_pred': y_pred,
            'y_true': y_true
        }

class HousePriceVisualization:
    """시각화 클래스"""
    
    @staticmethod
    def plot_training_history(tf_history, pytorch_history):
        """훈련 과정 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # TensorFlow 훈련 손실
        axes[0, 0].plot(tf_history.history['loss'], label='Train Loss', color='blue')
        axes[0, 0].plot(tf_history.history['val_loss'], label='Val Loss', color='red')
        axes[0, 0].set_title('TensorFlow - Training Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss (MSE)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # TensorFlow MAE
        axes[0, 1].plot(tf_history.history['mae'], label='Train MAE', color='blue')
        axes[0, 1].plot(tf_history.history['val_mae'], label='Val MAE', color='red')
        axes[0, 1].set_title('TensorFlow - Mean Absolute Error')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('MAE')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # PyTorch 훈련 손실
        axes[1, 0].plot(pytorch_history['train_loss'], label='Train Loss', color='green')
        axes[1, 0].plot(pytorch_history['val_loss'], label='Val Loss', color='orange')
        axes[1, 0].set_title('PyTorch - Training Loss')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss (MSE)')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 모델 비교 (더미 데이터로 표시)
        models = ['TensorFlow\nSimple', 'TensorFlow\nDeep', 'PyTorch']
        performance = [0.85, 0.87, 0.86]  # R² scores (예시)
        
        axes[1, 1].bar(models, performance, color=['blue', 'navy', 'green'], alpha=0.7)
        axes[1, 1].set_title('Model Performance Comparison')
        axes[1, 1].set_ylabel('R² Score')
        axes[1, 1].set_ylim(0.8, 0.9)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_predictions(results_dict):
        """예측 결과 시각화"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        colors = ['blue', 'red', 'green']
        model_names = list(results_dict.keys())
        
        for i, (model_name, results) in enumerate(results_dict.items()):
            row = i // 2
            col = i % 2
            
            y_true = results['y_true']
            y_pred = results['y_pred']
            
            # 실제 vs 예측 산점도
            axes[row, col].scatter(y_true, y_pred, alpha=0.5, color=colors[i])
            
            # 완벽한 예측 라인 (y=x)
            min_val = min(y_true.min(), y_pred.min())
            max_val = max(y_true.max(), y_pred.max())
            axes[row, col].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
            
            axes[row, col].set_xlabel('실제 가격 ($)')
            axes[row, col].set_ylabel('예측 가격 ($)')
            axes[row, col].set_title(f'{model_name}\nR² = {results["r2"]:.4f}')
            axes[row, col].grid(True, alpha=0.3)
        
        # 잔여 구역이 있으면 숨기기
        if len(model_names) < 4:
            for i in range(len(model_names), 4):
                row = i // 2
                col = i % 2
                axes[row, col].set_visible(False)
        
        plt.tight_layout()
        return fig

def main():
    """메인 실행 함수"""
    print("=== 딥러닝 회귀 문제: 집값 예측 시스템 ===")
    print("=" * 60)
    
    # 데이터 로드 및 전처리
    dataset = HousePriceDataset(dataset_type='california')
    X, y = dataset.load_data()
    
    # 데이터 분석
    correlation_matrix = dataset.analyze_data(X, y)
    
    # 데이터 전처리
    X_train, X_test, y_train_scaled, y_test_scaled, y_train_orig, y_test_orig = dataset.preprocess_data(X, y)
    
    # 검증 세트 분할
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train_scaled, test_size=0.2, random_state=42
    )
    
    print(f"\n훈련 세트 크기: {X_train_split.shape[0]}")
    print(f"검증 세트 크기: {X_val.shape[0]}")
    print(f"테스트 세트 크기: {X_test.shape[0]}")
    
    results = {}
    
    # TensorFlow 모델들
    if TF_AVAILABLE:
        # 간단한 모델
        print("\n" + "="*50)
        print("TensorFlow 간단한 모델 훈련")
        tf_simple = TensorFlowRegressionModel(input_dim=X_train.shape[1], model_type='simple')
        tf_simple.build_model()
        tf_simple_history = tf_simple.train(X_train_split, y_train_split, X_val, y_val, epochs=100)
        tf_simple_results = tf_simple.evaluate(X_test, y_test_scaled, dataset.scaler_y)
        results['TensorFlow Simple'] = tf_simple_results
        
        # 깊은 모델
        print("\n" + "="*50)
        print("TensorFlow 깊은 모델 훈련")
        tf_deep = TensorFlowRegressionModel(input_dim=X_train.shape[1], model_type='deep')
        tf_deep.build_model()
        tf_deep_history = tf_deep.train(X_train_split, y_train_split, X_val, y_val, epochs=100)
        tf_deep_results = tf_deep.evaluate(X_test, y_test_scaled, dataset.scaler_y)
        results['TensorFlow Deep'] = tf_deep_results
    
    # PyTorch 모델
    if PYTORCH_AVAILABLE:
        print("\n" + "="*50)
        print("PyTorch 모델 훈련")
        pytorch_model = PyTorchRegressionModel(input_dim=X_train.shape[1])
        pytorch_trainer = PyTorchTrainer(pytorch_model)
        pytorch_history = pytorch_trainer.train(X_train_split, y_train_split, X_val, y_val, epochs=100)
        pytorch_results = pytorch_trainer.evaluate(X_test, y_test_scaled, dataset.scaler_y)
        results['PyTorch'] = pytorch_results
    
    # 결과 비교
    print("\n" + "="*60)
    print("모델 성능 비교")
    print("="*60)
    print(f"{'모델':<20} {'RMSE':<12} {'MAE':<12} {'R² Score':<12}")
    print("-" * 60)
    
    for model_name, result in results.items():
        print(f"{model_name:<20} ${result['rmse']:<11.2f} ${result['mae']:<11.2f} {result['r2']:<12.4f}")
    
    # 시각화
    if TF_AVAILABLE and PYTORCH_AVAILABLE:
        print("\n시각화 생성 중...")
        
        # 훈련 과정 시각화
        fig1 = HousePriceVisualization.plot_training_history(tf_simple_history, pytorch_history)
        fig1.savefig('house_price_training.png', dpi=300, bbox_inches='tight')
        
        # 예측 결과 시각화
        fig2 = HousePriceVisualization.plot_predictions(results)
        fig2.savefig('house_price_predictions.png', dpi=300, bbox_inches='tight')
        
        plt.show()
        
        print("시각화가 완료되었습니다:")
        print("- house_price_correlation.png: 특성 상관관계")
        print("- house_price_training.png: 훈련 과정")
        print("- house_price_predictions.png: 예측 결과")
    
    # 최고 성능 모델 선택
    best_model = max(results.keys(), key=lambda x: results[x]['r2'])
    best_r2 = results[best_model]['r2']
    
    print(f"\n🏆 최고 성능 모델: {best_model}")
    print(f"   R² Score: {best_r2:.4f}")
    print(f"   RMSE: ${results[best_model]['rmse']:.2f}")
    
    # 실제 예측 예시
    print(f"\n=== 실제 예측 예시 ===")
    sample_indices = np.random.choice(len(X_test), 5, replace=False)
    
    print(f"{'실제 가격':<12} {'예측 가격':<12} {'오차':<12}")
    print("-" * 40)
    
    for idx in sample_indices:
        actual = results[best_model]['y_true'][idx]
        predicted = results[best_model]['y_pred'][idx]
        error = abs(actual - predicted)
        print(f"${actual:<11.2f} ${predicted:<11.2f} ${error:<11.2f}")

if __name__ == "__main__":
    main()