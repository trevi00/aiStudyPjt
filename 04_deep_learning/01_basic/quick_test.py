"""
빠른 테스트: 회귀, 이미지 분류, 시계열 예측 모델들의 기본 작동 확인
"""

import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['DejaVu Sans']

print("=== 딥러닝 프로젝트 빠른 테스트 ===")
print("1. 집값 예측 (회귀 문제)")
print("2. 동물 분류 (이미지 분류)")  
print("3. 주식 예측 (시계열 회귀)")
print("=" * 40)

# TensorFlow 확인
try:
    import tensorflow as tf
    print(f"[OK] TensorFlow {tf.__version__} 사용 가능")
    TF_OK = True
except:
    print("[ERROR] TensorFlow 사용 불가")
    TF_OK = False

# PyTorch 확인
try:
    import torch
    print(f"[OK] PyTorch {torch.__version__} 사용 가능")
    TORCH_OK = True
except:
    print("[ERROR] PyTorch 사용 불가")  
    TORCH_OK = False

# 기본 라이브러리 확인
try:
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
    import pandas as pd
    print("[OK] 기본 라이브러리들 사용 가능")
    LIBS_OK = True
except:
    print("[ERROR] 기본 라이브러리 문제")
    LIBS_OK = False

print("\n" + "=" * 40)

if TF_OK and LIBS_OK:
    print("\n[TEST] 집값 예측 모델 빠른 테스트...")
    
    # 데이터 로드
    data = fetch_california_housing()
    X, y = data.data[:1000], data.target[:1000]  # 1000개만 사용
    
    # 전처리
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # 간단한 신경망
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(32, activation='relu', input_shape=(X.shape[1],)),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    # 빠른 훈련
    history = model.fit(X_train, y_train, epochs=10, batch_size=32, 
                       validation_split=0.2, verbose=0)
    
    # 평가
    y_pred = model.predict(X_test, verbose=0)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"   R² Score: {r2:.4f}")
    print(f"   RMSE: ${rmse:.2f}")
    print("   [SUCCESS] 집값 예측 모델 작동 확인!")

if TF_OK:
    print("\n[TEST] 동물 분류 모델 빠른 테스트...")
    
    # CIFAR-10 데이터 (동물만)
    (X_train_full, y_train_full), (X_test_full, y_test_full) = tf.keras.datasets.cifar10.load_data()
    
    # 동물 클래스만 (새:2, 고양이:3, 사슴:4, 개:5, 개구리:6, 말:7)
    animal_classes = [2, 3, 4, 5, 6, 7]
    
    # 훈련 데이터에서 동물 클래스만 필터링 (처음 1000개만)
    train_mask = np.isin(y_train_full[:1000].flatten(), animal_classes)
    X_train = X_train_full[:1000][train_mask] / 255.0
    y_train = y_train_full[:1000][train_mask].flatten()
    
    # 테스트 데이터에서 동물 클래스만 필터링 (처음 200개만)
    test_mask = np.isin(y_test_full[:200].flatten(), animal_classes)
    X_test = X_test_full[:200][test_mask] / 255.0
    y_test = y_test_full[:200][test_mask].flatten()
    
    # 라벨 재매핑
    label_map = {old: new for new, old in enumerate(animal_classes)}
    y_train = np.array([label_map[label] for label in y_train])
    y_test = np.array([label_map[label] for label in y_test])
    
    # 원-핫 인코딩
    y_train_cat = tf.keras.utils.to_categorical(y_train, 6)
    y_test_cat = tf.keras.utils.to_categorical(y_test, 6)
    
    # 간단한 CNN
    cnn_model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, 3, activation='relu', input_shape=(32, 32, 3)),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(6, activation='softmax')
    ])
    
    cnn_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # 빠른 훈련 
    if len(X_train) > 0 and len(X_test) > 0:
        cnn_history = cnn_model.fit(X_train, y_train_cat, epochs=5, batch_size=32, 
                                   validation_split=0.2, verbose=0)
        
        # 평가
        test_loss, test_acc = cnn_model.evaluate(X_test, y_test_cat, verbose=0)
        
        print(f"   정확도: {test_acc:.4f}")
        print(f"   훈련 데이터: {len(X_train)}개")
        print("   [SUCCESS] 동물 분류 모델 작동 확인!")
    else:
        print("   [WARNING] 동물 클래스 데이터가 부족합니다")

print("\n[TEST] 주식 예측 모델 빠른 테스트...")

# 합성 주식 데이터 생성
np.random.seed(42)
days = 500
prices = [100]

for i in range(1, days):
    change = np.random.normal(0.001, 0.02)  # 평균 0.1% 상승, 2% 변동성
    new_price = prices[-1] * (1 + change)
    prices.append(max(new_price, 1))

prices = np.array(prices)

# 시퀀스 데이터 생성 (간단화)
sequence_length = 10
X, y = [], []

for i in range(sequence_length, len(prices)):
    X.append(prices[i-sequence_length:i])
    y.append(prices[i])

X, y = np.array(X), np.array(y)

# 정규화
X_norm = (X - X.min()) / (X.max() - X.min())
y_norm = (y - y.min()) / (y.max() - y.min())

# 분할
split = int(0.8 * len(X_norm))
X_train, X_test = X_norm[:split], X_norm[split:]
y_train, y_test = y_norm[:split], y_norm[split:]

if TF_OK:
    # 간단한 LSTM
    lstm_model = tf.keras.Sequential([
        tf.keras.layers.LSTM(16, input_shape=(sequence_length, 1)),
        tf.keras.layers.Dense(8),
        tf.keras.layers.Dense(1)
    ])
    
    lstm_model.compile(optimizer='adam', loss='mse')
    
    # 데이터 형태 변경
    X_train_reshaped = X_train.reshape(-1, sequence_length, 1)
    X_test_reshaped = X_test.reshape(-1, sequence_length, 1)
    
    # 빠른 훈련
    lstm_history = lstm_model.fit(X_train_reshaped, y_train, epochs=10, 
                                 batch_size=16, verbose=0)
    
    # 예측 
    y_pred_norm = lstm_model.predict(X_test_reshaped, verbose=0)
    
    # 역정규화
    y_pred = y_pred_norm * (y.max() - y.min()) + y.min()
    y_test_orig = y_test * (y.max() - y.min()) + y.min()
    
    # 평가
    r2 = r2_score(y_test_orig, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred))
    
    print(f"   R² Score: {r2:.4f}")
    print(f"   RMSE: ${rmse:.2f}")
    print("   [SUCCESS] 주식 예측 모델 작동 확인!")

print("\n" + "=" * 40)
print("[COMPLETE] 모든 모델 기본 작동 확인 완료!")
print("\n[LIST] 실행 가능한 전체 프로젝트들:")
print("1. house_price_regression.py - 집값 예측")
print("2. animal_image_classification.py - 동물 이미지 분류")
print("3. stock_price_prediction.py - 주식 가격 예측")
print("4. week06_final_project.py - 감정분석 & 스팸 필터링")
print("\n[TIP] 각 파일을 개별적으로 실행하여 상세한 결과를 확인하세요!")