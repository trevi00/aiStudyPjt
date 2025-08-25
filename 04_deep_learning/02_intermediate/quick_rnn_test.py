"""
RNN 빠른 테스트: LSTM/GRU 시계열 예측
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("RNN 기초 - LSTM/GRU 시계열 예측 빠른 테스트")
print("=" * 50)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from sklearn.preprocessing import MinMaxScaler
    
    print(f"TensorFlow {tf.__version__} 사용")
    
    # 시계열 데이터 생성
    print("\n[1] 시계열 데이터 생성...")
    np.random.seed(42)
    
    # 사인파 + 노이즈
    t = np.linspace(0, 50, 500)
    data = np.sin(t) + 0.5 * np.sin(5*t) + 0.1 * np.random.randn(500)
    
    # 정규화
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data.reshape(-1, 1)).flatten()
    
    print(f"   데이터 포인트: {len(data_scaled)}")
    
    # 시퀀스 생성
    def create_sequences(data, seq_len=20):
        X, y = [], []
        for i in range(len(data) - seq_len):
            X.append(data[i:i+seq_len])
            y.append(data[i+seq_len])
        return np.array(X), np.array(y)
    
    seq_length = 20
    X, y = create_sequences(data_scaled, seq_length)
    X = X.reshape(-1, seq_length, 1)
    
    # 분할
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    print(f"   훈련: {X_train.shape}, 테스트: {X_test.shape}")
    
    # LSTM 모델
    print("\n[2] LSTM 모델 생성...")
    lstm_model = models.Sequential([
        layers.LSTM(32, return_sequences=True, input_shape=(seq_length, 1)),
        layers.LSTM(32),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)
    ])
    
    lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    print(f"   파라미터: {lstm_model.count_params():,}")
    
    # 훈련
    print("\n[3] LSTM 모델 훈련...")
    lstm_history = lstm_model.fit(X_train, y_train,
                                 epochs=10,
                                 batch_size=32,
                                 validation_split=0.2,
                                 verbose=1)
    
    # 평가
    test_loss, test_mae = lstm_model.evaluate(X_test, y_test, verbose=0)
    print(f"   LSTM MAE: {test_mae:.4f}")
    
    # GRU 모델
    print("\n[4] GRU 모델 생성...")
    gru_model = models.Sequential([
        layers.GRU(32, return_sequences=True, input_shape=(seq_length, 1)),
        layers.GRU(32),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)
    ])
    
    gru_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    print(f"   파라미터: {gru_model.count_params():,}")
    
    # 훈련
    print("\n[5] GRU 모델 훈련...")
    gru_history = gru_model.fit(X_train, y_train,
                               epochs=10,
                               batch_size=32,
                               validation_split=0.2,
                               verbose=1)
    
    # 평가
    test_loss, test_mae = gru_model.evaluate(X_test, y_test, verbose=0)
    print(f"   GRU MAE: {test_mae:.4f}")
    
    # 예측 비교
    print("\n[6] 예측 결과 비교...")
    lstm_pred = lstm_model.predict(X_test[:50], verbose=0)
    gru_pred = gru_model.predict(X_test[:50], verbose=0)
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # 원본 데이터
    axes[0, 0].plot(data[:200])
    axes[0, 0].set_title('Original Time Series')
    axes[0, 0].grid(True, alpha=0.3)
    
    # LSTM vs GRU 훈련 과정
    axes[0, 1].plot(lstm_history.history['loss'], label='LSTM')
    axes[0, 1].plot(gru_history.history['loss'], label='GRU')
    axes[0, 1].set_title('Training Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # LSTM 예측
    axes[1, 0].plot(y_test[:50], label='Actual', alpha=0.7)
    axes[1, 0].plot(lstm_pred[:50], label='LSTM Pred', alpha=0.7)
    axes[1, 0].set_title('LSTM Predictions')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # GRU 예측
    axes[1, 1].plot(y_test[:50], label='Actual', alpha=0.7)
    axes[1, 1].plot(gru_pred[:50], label='GRU Pred', alpha=0.7)
    axes[1, 1].set_title('GRU Predictions')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('rnn_comparison.png')
    print("   rnn_comparison.png 저장 완료")
    
    # 모델 성능 요약
    lstm_mae = test_mae
    gru_mae = lstm_model.evaluate(X_test, y_test, verbose=0)[1]
    
    print("\n[7] 모델 비교 결과...")
    print(f"   LSTM - MAE: {lstm_mae:.4f}, 파라미터: {lstm_model.count_params():,}")
    print(f"   GRU  - MAE: {gru_mae:.4f}, 파라미터: {gru_model.count_params():,}")
    
    # 간단한 다단계 예측 테스트
    print("\n[8] 다단계 예측 테스트...")
    
    # 마지막 시퀀스로 5단계 앞 예측
    last_sequence = X_test[-1:].copy()
    predictions = []
    
    for _ in range(5):
        next_pred = lstm_model.predict(last_sequence, verbose=0)
        predictions.append(next_pred[0, 0])
        # 시퀀스 업데이트 (sliding window)
        last_sequence = np.roll(last_sequence, -1, axis=1)
        last_sequence[0, -1, 0] = next_pred[0, 0]
    
    print(f"   5단계 예측값: {predictions}")
    
    print("\n" + "=" * 50)
    print("[완료] RNN 기초 테스트 성공!")
    print("=" * 50)
    print("생성된 파일: rnn_comparison.png")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()