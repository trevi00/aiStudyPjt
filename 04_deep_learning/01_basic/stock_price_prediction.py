"""
딥러닝 시계열 회귀: 주식 가격 예측 시스템
LSTM과 GRU를 사용한 시계열 데이터 분석
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras 임포트
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, callbacks
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, BatchNormalization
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

class StockDataGenerator:
    """주식 데이터 생성 및 처리 클래스"""
    
    def __init__(self, seed=42):
        np.random.seed(seed)
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        
    def generate_synthetic_stock_data(self, n_days=1000, start_price=100):
        """합성 주식 데이터 생성"""
        print("합성 주식 데이터 생성 중...")
        
        # 날짜 인덱스 생성
        dates = pd.date_range(start='2020-01-01', periods=n_days, freq='D')
        
        # 기본 트렌드와 노이즈 생성
        trend = np.linspace(0, 0.5, n_days)  # 상승 트렌드
        seasonal = 10 * np.sin(2 * np.pi * np.arange(n_days) / 365)  # 계절성
        noise = np.random.normal(0, 5, n_days)  # 노이즈
        
        # 누적 수익률 계산
        returns = 0.001 + 0.002 * trend + 0.01 * seasonal / 100 + 0.02 * noise / 100
        
        # 가격 계산 (기하 브라운 운동 기반)
        prices = [start_price]
        for i in range(1, n_days):
            price_change = prices[-1] * returns[i]
            new_price = max(prices[-1] + price_change, 1)  # 가격이 0 이하로 떨어지지 않도록
            prices.append(new_price)
        
        # 거래량 생성 (가격 변동성과 상관관계)
        volatility = np.abs(np.diff(np.log(prices)))
        volume = np.random.poisson(1000000 * (1 + volatility), len(volatility))
        volume = np.append(volume, volume[-1])  # 마지막 값 추가
        
        # 이동평균 계산
        prices_series = pd.Series(prices)
        ma_5 = prices_series.rolling(window=5).mean()
        ma_20 = prices_series.rolling(window=20).mean()
        ma_50 = prices_series.rolling(window=50).mean()
        
        # RSI 계산
        def calculate_rsi(prices, window=14):
            delta = np.diff(prices)
            gain = np.where(delta > 0, delta, 0)
            loss = np.where(delta < 0, -delta, 0)
            
            avg_gain = pd.Series(gain).rolling(window=window).mean()
            avg_loss = pd.Series(loss).rolling(window=window).mean()
            
            rs = avg_gain / avg_loss
            rsi = 100 - (100 / (1 + rs))
            return np.append([50], rsi.fillna(50))  # NaN을 50으로 채움
        
        rsi = calculate_rsi(prices)
        
        # 데이터프레임 생성
        df = pd.DataFrame({
            'Date': dates,
            'Open': np.array(prices) + np.random.normal(0, 1, n_days),
            'High': np.array(prices) + np.abs(np.random.normal(2, 1, n_days)),
            'Low': np.array(prices) - np.abs(np.random.normal(2, 1, n_days)),
            'Close': prices,
            'Volume': volume,
            'MA_5': ma_5,
            'MA_20': ma_20,
            'MA_50': ma_50,
            'RSI': rsi
        })
        
        # High가 Low보다 작은 경우 수정
        df['High'] = np.maximum(df['High'], df[['Open', 'Close']].max(axis=1))
        df['Low'] = np.minimum(df['Low'], df[['Open', 'Close']].min(axis=1))
        
        print(f"생성된 데이터: {len(df)}일치 주식 데이터")
        print(f"가격 범위: ${df['Close'].min():.2f} - ${df['Close'].max():.2f}")
        
        return df
    
    def prepare_lstm_data(self, data, target_col='Close', feature_cols=None, sequence_length=60, test_size=0.2):
        """LSTM용 시계열 데이터 준비"""
        if feature_cols is None:
            feature_cols = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA_5', 'MA_20', 'MA_50', 'RSI']
        
        # NaN 제거
        df = data[feature_cols].fillna(method='forward').fillna(method='backward')
        
        # 데이터 정규화
        scaled_data = self.scaler.fit_transform(df)
        target_idx = feature_cols.index(target_col)
        
        # 시퀀스 데이터 생성
        X, y = [], []
        for i in range(sequence_length, len(scaled_data)):
            X.append(scaled_data[i-sequence_length:i])
            y.append(scaled_data[i, target_idx])
        
        X, y = np.array(X), np.array(y)
        
        # 훈련/테스트 분할
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"LSTM 데이터 준비 완료:")
        print(f"- 시퀀스 길이: {sequence_length}")
        print(f"- 특성 수: {len(feature_cols)}")
        print(f"- 훈련 샘플: {len(X_train)}")
        print(f"- 테스트 샘플: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test, feature_cols, target_idx
    
    def inverse_transform_predictions(self, predictions, feature_cols, target_idx):
        """예측값을 원래 스케일로 복원"""
        # 더미 배열 생성 (다른 특성들은 0으로 채움)
        dummy_array = np.zeros((len(predictions), len(feature_cols)))
        dummy_array[:, target_idx] = predictions
        
        # 역변환
        inverse_transformed = self.scaler.inverse_transform(dummy_array)
        return inverse_transformed[:, target_idx]
    
    def analyze_stock_data(self, df):
        """주식 데이터 분석 및 시각화"""
        print("\n=== 주식 데이터 분석 ===")
        print(f"기간: {df['Date'].min().date()} ~ {df['Date'].max().date()}")
        print(f"총 거래일: {len(df)}일")
        print(f"시작 가격: ${df['Close'].iloc[0]:.2f}")
        print(f"종료 가격: ${df['Close'].iloc[-1]:.2f}")
        print(f"최고 가격: ${df['Close'].max():.2f}")
        print(f"최저 가격: ${df['Close'].min():.2f}")
        
        # 수익률 계산
        returns = df['Close'].pct_change().dropna()
        print(f"평균 일일 수익률: {returns.mean():.4f} ({returns.mean()*100:.2f}%)")
        print(f"일일 변동성: {returns.std():.4f} ({returns.std()*100:.2f}%)")
        
        # 시각화
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 가격 차트
        axes[0, 0].plot(df['Date'], df['Close'], label='종가', linewidth=1)
        axes[0, 0].plot(df['Date'], df['MA_20'], label='MA-20', alpha=0.7)
        axes[0, 0].plot(df['Date'], df['MA_50'], label='MA-50', alpha=0.7)
        axes[0, 0].set_title('주식 가격 및 이동평균')
        axes[0, 0].set_ylabel('가격 ($)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 거래량
        axes[0, 1].bar(df['Date'], df['Volume'], alpha=0.7, width=1)
        axes[0, 1].set_title('거래량')
        axes[0, 1].set_ylabel('거래량')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 일일 수익률
        axes[1, 0].plot(df['Date'][1:], returns, alpha=0.7, linewidth=0.5)
        axes[1, 0].set_title('일일 수익률')
        axes[1, 0].set_ylabel('수익률')
        axes[1, 0].axhline(y=0, color='red', linestyle='--', alpha=0.5)
        axes[1, 0].grid(True, alpha=0.3)
        
        # RSI
        axes[1, 1].plot(df['Date'], df['RSI'])
        axes[1, 1].axhline(y=70, color='red', linestyle='--', alpha=0.5, label='과매수 (70)')
        axes[1, 1].axhline(y=30, color='green', linestyle='--', alpha=0.5, label='과매도 (30)')
        axes[1, 1].set_title('RSI (Relative Strength Index)')
        axes[1, 1].set_ylabel('RSI')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('stock_data_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

class TensorFlowLSTMModel:
    """TensorFlow 기반 LSTM 모델"""
    
    def __init__(self, input_shape, model_type='lstm'):
        self.input_shape = input_shape
        self.model_type = model_type
        self.model = None
        self.history = None
        
    def build_model(self):
        """LSTM/GRU 모델 구조 정의"""
        self.model = Sequential()
        
        if self.model_type == 'lstm':
            # LSTM 모델
            self.model.add(LSTM(50, return_sequences=True, input_shape=self.input_shape))
            self.model.add(Dropout(0.2))
            self.model.add(LSTM(50, return_sequences=True))
            self.model.add(Dropout(0.2))
            self.model.add(LSTM(50))
            self.model.add(Dropout(0.2))
            
        elif self.model_type == 'gru':
            # GRU 모델
            self.model.add(GRU(50, return_sequences=True, input_shape=self.input_shape))
            self.model.add(Dropout(0.2))
            self.model.add(GRU(50, return_sequences=True))
            self.model.add(Dropout(0.2))
            self.model.add(GRU(50))
            self.model.add(Dropout(0.2))
            
        elif self.model_type == 'hybrid':
            # LSTM + GRU 하이브리드
            self.model.add(LSTM(50, return_sequences=True, input_shape=self.input_shape))
            self.model.add(Dropout(0.2))
            self.model.add(GRU(50, return_sequences=True))
            self.model.add(Dropout(0.2))
            self.model.add(LSTM(50))
            self.model.add(Dropout(0.2))
        
        # 출력층
        self.model.add(Dense(25))
        self.model.add(Dense(1))
        
        # 컴파일
        self.model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        print(f"\n=== {self.model_type.upper()} 모델 구조 ===")
        self.model.summary()
        
    def train(self, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
        """모델 훈련"""
        callbacks_list = [
            callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6),
            callbacks.ModelCheckpoint(f'best_{self.model_type}_stock_model.h5', save_best_only=True, monitor='val_loss')
        ]
        
        print(f"\n=== {self.model_type.upper()} 모델 훈련 시작 ===")
        
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks_list,
            verbose=1
        )
        
        return self.history
    
    def predict(self, X_test):
        """예측"""
        return self.model.predict(X_test)
    
    def evaluate_model(self, X_test, y_test, data_generator, feature_cols, target_idx):
        """모델 평가"""
        # 예측
        y_pred_scaled = self.model.predict(X_test)
        
        # 스케일링 해제
        y_pred = data_generator.inverse_transform_predictions(y_pred_scaled.flatten(), feature_cols, target_idx)
        y_true = data_generator.inverse_transform_predictions(y_test, feature_cols, target_idx)
        
        # 메트릭 계산
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        # 방향 정확도 계산 (상승/하락 예측)
        y_true_direction = np.diff(y_true) > 0
        y_pred_direction = np.diff(y_pred) > 0
        direction_accuracy = np.mean(y_true_direction == y_pred_direction)
        
        print(f"\n=== {self.model_type.upper()} 모델 성능 ===")
        print(f"RMSE: ${rmse:.2f}")
        print(f"MAE: ${mae:.2f}")
        print(f"R² Score: {r2:.4f}")
        print(f"방향 정확도: {direction_accuracy:.4f} ({direction_accuracy*100:.1f}%)")
        
        return {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'rmse': rmse,
            'direction_accuracy': direction_accuracy,
            'y_pred': y_pred,
            'y_true': y_true
        }

class PyTorchLSTM(nn.Module):
    """PyTorch 기반 LSTM 모델"""
    
    def __init__(self, input_size, hidden_size=50, num_layers=3, output_size=1):
        super(PyTorchLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.dropout = nn.Dropout(0.2)
        self.fc1 = nn.Linear(hidden_size, 25)
        self.fc2 = nn.Linear(25, output_size)
        
    def forward(self, x):
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.dropout(out[:, -1, :])  # 마지막 시간 스텝만 사용
        out = torch.relu(self.fc1(out))
        out = self.fc2(out)
        
        return out

class PyTorchStockTrainer:
    """PyTorch 주식 모델 훈련 클래스"""
    
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.history = {'train_loss': [], 'val_loss': []}
        
    def train(self, train_loader, val_loader, epochs=50, lr=0.001):
        """모델 훈련"""
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
        
        print("\n=== PyTorch LSTM 모델 훈련 시작 ===")
        
        for epoch in range(epochs):
            # 훈련 모드
            self.model.train()
            train_loss = 0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_X).squeeze()
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # 검증 모드
            self.model.eval()
            val_loss = 0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = self.model(batch_X).squeeze()
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
            
            # 평균 손실
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            # 학습률 조정
            scheduler.step(avg_val_loss)
            
            # 기록
            self.history['train_loss'].append(avg_train_loss)
            self.history['val_loss'].append(avg_val_loss)
            
            # 출력 (10 에포크마다)
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}')
        
        return self.history
    
    def evaluate(self, test_loader, data_generator, feature_cols, target_idx):
        """모델 평가"""
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                outputs = self.model(batch_X).squeeze()
                
                all_predictions.extend(outputs.cpu().numpy())
                all_targets.extend(batch_y.cpu().numpy())
        
        y_pred_scaled = np.array(all_predictions)
        y_true_scaled = np.array(all_targets)
        
        # 스케일링 해제
        y_pred = data_generator.inverse_transform_predictions(y_pred_scaled, feature_cols, target_idx)
        y_true = data_generator.inverse_transform_predictions(y_true_scaled, feature_cols, target_idx)
        
        # 메트릭 계산
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        # 방향 정확도
        y_true_direction = np.diff(y_true) > 0
        y_pred_direction = np.diff(y_pred) > 0
        direction_accuracy = np.mean(y_true_direction == y_pred_direction)
        
        print(f"\n=== PyTorch LSTM 모델 성능 ===")
        print(f"RMSE: ${rmse:.2f}")
        print(f"MAE: ${mae:.2f}")
        print(f"R² Score: {r2:.4f}")
        print(f"방향 정확도: {direction_accuracy:.4f} ({direction_accuracy*100:.1f}%)")
        
        return {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'rmse': rmse,
            'direction_accuracy': direction_accuracy,
            'y_pred': y_pred,
            'y_true': y_true
        }

class StockVisualization:
    """주식 예측 시각화 클래스"""
    
    @staticmethod
    def plot_training_history(tf_histories, pytorch_history=None):
        """훈련 과정 시각화"""
        n_models = len(tf_histories) + (1 if pytorch_history else 0)
        fig, axes = plt.subplots(2, n_models, figsize=(5*n_models, 8))
        
        if n_models == 1:
            axes = axes.reshape(-1, 1)
        
        # TensorFlow 모델들
        for i, (model_name, history) in enumerate(tf_histories.items()):
            # 손실
            axes[0, i].plot(history.history['loss'], label='Train Loss', color='blue')
            axes[0, i].plot(history.history['val_loss'], label='Val Loss', color='red')
            axes[0, i].set_title(f'{model_name} - Loss')
            axes[0, i].set_xlabel('Epoch')
            axes[0, i].set_ylabel('Loss (MSE)')
            axes[0, i].legend()
            axes[0, i].grid(True, alpha=0.3)
            
            # MAE
            axes[1, i].plot(history.history['mae'], label='Train MAE', color='blue')
            axes[1, i].plot(history.history['val_mae'], label='Val MAE', color='red')
            axes[1, i].set_title(f'{model_name} - MAE')
            axes[1, i].set_xlabel('Epoch')
            axes[1, i].set_ylabel('MAE')
            axes[1, i].legend()
            axes[1, i].grid(True, alpha=0.3)
        
        # PyTorch 모델
        if pytorch_history:
            col_idx = len(tf_histories)
            axes[0, col_idx].plot(pytorch_history['train_loss'], label='Train Loss', color='green')
            axes[0, col_idx].plot(pytorch_history['val_loss'], label='Val Loss', color='orange')
            axes[0, col_idx].set_title('PyTorch LSTM - Loss')
            axes[0, col_idx].set_xlabel('Epoch')
            axes[0, col_idx].set_ylabel('Loss (MSE)')
            axes[0, col_idx].legend()
            axes[0, col_idx].grid(True, alpha=0.3)
            
            # PyTorch는 MAE를 따로 계산하지 않으므로 빈 공간
            axes[1, col_idx].text(0.5, 0.5, 'MAE not tracked\nin PyTorch training', 
                                 ha='center', va='center', transform=axes[1, col_idx].transAxes)
            axes[1, col_idx].set_title('PyTorch LSTM - MAE')
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_predictions(results_dict, n_days_show=100):
        """예측 결과 비교 시각화"""
        n_models = len(results_dict)
        fig, axes = plt.subplots(n_models, 1, figsize=(15, 4*n_models))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (model_name, results) in enumerate(results_dict.items()):
            y_true = results['y_true'][-n_days_show:]
            y_pred = results['y_pred'][-n_days_show:]
            
            x_axis = range(len(y_true))
            
            axes[i].plot(x_axis, y_true, label='실제 가격', color='blue', linewidth=2)
            axes[i].plot(x_axis, y_pred, label='예측 가격', color='red', linewidth=2, alpha=0.8)
            
            axes[i].set_title(f'{model_name} - 주식 가격 예측\n'
                            f'RMSE: ${results["rmse"]:.2f}, '
                            f'방향 정확도: {results["direction_accuracy"]*100:.1f}%')
            axes[i].set_xlabel('일 (Days)')
            axes[i].set_ylabel('가격 ($)')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    @staticmethod
    def plot_error_analysis(results_dict):
        """오차 분석 시각화"""
        fig, axes = plt.subplots(2, len(results_dict), figsize=(5*len(results_dict), 8))
        
        if len(results_dict) == 1:
            axes = axes.reshape(-1, 1)
        
        for i, (model_name, results) in enumerate(results_dict.items()):
            y_true = results['y_true']
            y_pred = results['y_pred']
            errors = y_pred - y_true
            
            # 오차 분포
            axes[0, i].hist(errors, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0, i].axvline(x=0, color='red', linestyle='--', alpha=0.7)
            axes[0, i].set_title(f'{model_name}\n오차 분포')
            axes[0, i].set_xlabel('예측 오차 ($)')
            axes[0, i].set_ylabel('빈도')
            axes[0, i].grid(True, alpha=0.3)
            
            # 실제 vs 예측 산점도
            axes[1, i].scatter(y_true, y_pred, alpha=0.5, color='blue')
            min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
            axes[1, i].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
            axes[1, i].set_title(f'{model_name}\n실제 vs 예측')
            axes[1, i].set_xlabel('실제 가격 ($)')
            axes[1, i].set_ylabel('예측 가격 ($)')
            axes[1, i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

def main():
    """메인 실행 함수"""
    print("=== 딥러닝 시계열 회귀: 주식 가격 예측 시스템 ===")
    print("=" * 60)
    
    # 데이터 생성
    data_generator = StockDataGenerator(seed=42)
    df = data_generator.generate_synthetic_stock_data(n_days=1000)
    
    # 데이터 분석
    data_generator.analyze_stock_data(df)
    
    # LSTM 데이터 준비
    X_train, X_test, y_train, y_test, feature_cols, target_idx = data_generator.prepare_lstm_data(
        df, sequence_length=60, test_size=0.2
    )
    
    # 검증 세트 분할
    split_idx = int(len(X_train) * 0.8)
    X_train_split, X_val = X_train[:split_idx], X_train[split_idx:]
    y_train_split, y_val = y_train[:split_idx], y_train[split_idx:]
    
    print(f"\n데이터 분할:")
    print(f"훈련: {X_train_split.shape[0]}, 검증: {X_val.shape[0]}, 테스트: {X_test.shape[0]}")
    
    results = {}
    tf_histories = {}
    
    # TensorFlow 모델들
    if TF_AVAILABLE:
        models = ['lstm', 'gru', 'hybrid']
        
        for model_type in models:
            print(f"\n" + "="*50)
            print(f"TensorFlow {model_type.upper()} 모델 훈련")
            
            tf_model = TensorFlowLSTMModel(
                input_shape=(X_train.shape[1], X_train.shape[2]), 
                model_type=model_type
            )
            tf_model.build_model()
            
            history = tf_model.train(X_train_split, y_train_split, X_val, y_val, epochs=50)
            tf_histories[f'TF {model_type.upper()}'] = history
            
            result = tf_model.evaluate_model(X_test, y_test, data_generator, feature_cols, target_idx)
            results[f'TensorFlow {model_type.upper()}'] = result
    
    # PyTorch 모델
    if PYTORCH_AVAILABLE:
        print(f"\n" + "="*50)
        print("PyTorch LSTM 모델 훈련")
        
        # 데이터셋 및 데이터로더 생성
        class StockDataset(Dataset):
            def __init__(self, X, y):
                self.X = torch.FloatTensor(X)
                self.y = torch.FloatTensor(y)
            
            def __len__(self):
                return len(self.X)
            
            def __getitem__(self, idx):
                return self.X[idx], self.y[idx]
        
        train_dataset = StockDataset(X_train_split, y_train_split)
        val_dataset = StockDataset(X_val, y_val)
        test_dataset = StockDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        # 모델 훈련
        pytorch_model = PyTorchLSTM(input_size=X_train.shape[2])
        pytorch_trainer = PyTorchStockTrainer(pytorch_model)
        pytorch_history = pytorch_trainer.train(train_loader, val_loader, epochs=50)
        pytorch_result = pytorch_trainer.evaluate(test_loader, data_generator, feature_cols, target_idx)
        results['PyTorch LSTM'] = pytorch_result
    
    # 결과 비교
    print("\n" + "="*60)
    print("모델 성능 비교")
    print("="*60)
    print(f"{'모델':<20} {'RMSE':<12} {'MAE':<12} {'R² Score':<12} {'방향 정확도':<12}")
    print("-" * 75)
    
    for model_name, result in results.items():
        print(f"{model_name:<20} ${result['rmse']:<11.2f} ${result['mae']:<11.2f} {result['r2']:<12.4f} {result['direction_accuracy']:<12.4f}")
    
    # 시각화
    if results:
        print("\n시각화 생성 중...")
        
        # 훈련 과정
        fig1 = StockVisualization.plot_training_history(
            tf_histories, 
            pytorch_history if PYTORCH_AVAILABLE else None
        )
        fig1.savefig('stock_training_history.png', dpi=300, bbox_inches='tight')
        
        # 예측 결과
        fig2 = StockVisualization.plot_predictions(results, n_days_show=200)
        fig2.savefig('stock_predictions.png', dpi=300, bbox_inches='tight')
        
        # 오차 분석
        fig3 = StockVisualization.plot_error_analysis(results)
        fig3.savefig('stock_error_analysis.png', dpi=300, bbox_inches='tight')
        
        plt.show()
        
        print("시각화가 완료되었습니다:")
        print("- stock_data_analysis.png: 주식 데이터 분석")
        print("- stock_training_history.png: 훈련 과정")
        print("- stock_predictions.png: 예측 결과")
        print("- stock_error_analysis.png: 오차 분석")
    
    # 최고 성능 모델 선택
    if results:
        best_model_by_r2 = max(results.keys(), key=lambda x: results[x]['r2'])
        best_model_by_direction = max(results.keys(), key=lambda x: results[x]['direction_accuracy'])
        
        print(f"\n🏆 최고 성능 모델:")
        print(f"   R² Score 기준: {best_model_by_r2} (R² = {results[best_model_by_r2]['r2']:.4f})")
        print(f"   방향 예측 기준: {best_model_by_direction} (정확도 = {results[best_model_by_direction]['direction_accuracy']:.4f})")
        
        # 향후 예측 시뮬레이션 (마지막 모델 사용)
        print(f"\n=== 향후 예측 시뮬레이션 ===")
        last_model_name = list(results.keys())[-1]
        last_result = results[last_model_name]
        
        current_price = last_result['y_true'][-1]
        predicted_price = last_result['y_pred'][-1]
        price_change = predicted_price - current_price
        price_change_pct = (price_change / current_price) * 100
        
        print(f"현재 가격: ${current_price:.2f}")
        print(f"예측 가격: ${predicted_price:.2f}")
        print(f"예상 변화: ${price_change:.2f} ({price_change_pct:+.2f}%)")
        
        if price_change > 0:
            print("📈 상승 예상")
        elif price_change < 0:
            print("📉 하락 예상")
        else:
            print("➡️ 보합 예상")

if __name__ == "__main__":
    main()