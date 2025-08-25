"""
간단한 종합 데모: 모든 딥러닝 프로젝트 한번에 실행
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['DejaVu Sans']

print("=" * 50)
print("[DEMO] 딥러닝 종합 프로젝트 데모")
print("=" * 50)

def test_house_price():
    print("\n[1/4] 집값 예측 모델 테스트...")
    try:
        import tensorflow as tf
        from sklearn.datasets import fetch_california_housing
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import r2_score
        
        data = fetch_california_housing()
        X, y = data.data[:1000], data.target[:1000]
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)
        
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(32, activation='relu', input_shape=(8,)),
            tf.keras.layers.Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X_train, y_train, epochs=5, verbose=0)
        
        y_pred = model.predict(X_test, verbose=0)
        r2 = r2_score(y_test, y_pred)
        
        print(f"   결과: R² = {r2:.4f}")
        return True
    except:
        print("   실패")
        return False

def test_image_classification():
    print("\n[2/4] 이미지 분류 모델 테스트...")
    try:
        import tensorflow as tf
        
        (X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()
        X_train, X_test = X_train[:500] / 255.0, X_test[:100] / 255.0
        y_train, y_test = y_train[:500], y_test[:100]
        
        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(16, 3, activation='relu', input_shape=(32, 32, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(10, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model.fit(X_train, y_train, epochs=3, verbose=0)
        
        _, acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"   결과: 정확도 = {acc:.4f}")
        return True
    except:
        print("   실패")
        return False

def test_stock_prediction():
    print("\n[3/4] 주식 예측 모델 테스트...")
    try:
        import tensorflow as tf
        
        # 간단한 시계열 데이터
        data = np.cumsum(np.random.randn(200)) + 100
        X, y = [], []
        for i in range(10, len(data)):
            X.append(data[i-10:i])
            y.append(data[i])
        X, y = np.array(X), np.array(y)
        
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
        
        model = tf.keras.Sequential([
            tf.keras.layers.LSTM(16, input_shape=(10, 1)),
            tf.keras.layers.Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        model.fit(X_train.reshape(-1, 10, 1), y_train, epochs=5, verbose=0)
        
        y_pred = model.predict(X_test.reshape(-1, 10, 1), verbose=0)
        from sklearn.metrics import r2_score
        r2 = r2_score(y_test, y_pred)
        
        print(f"   결과: R² = {r2:.4f}")
        return True
    except:
        print("   실패")
        return False

def test_text_analysis():
    print("\n[4/4] 텍스트 분석 모델 테스트...")
    try:
        import tensorflow as tf
        
        # 간단한 텍스트 데이터
        texts = ["good great excellent"] * 50 + ["bad terrible awful"] * 50
        labels = [1] * 50 + [0] * 50
        
        # 간단한 단어 사전
        vocab = {"good": 1, "great": 2, "excellent": 3, "bad": 4, "terrible": 5, "awful": 6}
        
        def encode_text(text):
            return [vocab.get(word, 0) for word in text.split()][:5] + [0] * 5
        
        X = np.array([encode_text(text)[:5] for text in texts])
        y = np.array(labels)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        
        model = tf.keras.Sequential([
            tf.keras.layers.Embedding(10, 8, input_length=5),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        model.fit(X_train, y_train, epochs=10, verbose=0)
        
        _, acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"   결과: 정확도 = {acc:.4f}")
        return True
    except:
        print("   실패")
        return False

def main():
    results = []
    results.append(test_house_price())
    results.append(test_image_classification())
    results.append(test_stock_prediction())
    results.append(test_text_analysis())
    
    print("\n" + "=" * 50)
    print("[결과] 전체 실행 결과")
    print("=" * 50)
    
    success_count = sum(results)
    total_count = len(results)
    
    print(f"성공: {success_count}/{total_count} ({success_count/total_count*100:.1f}%)")
    
    model_names = ["집값 예측", "이미지 분류", "주식 예측", "텍스트 분석"]
    for i, (name, result) in enumerate(zip(model_names, results)):
        status = "[성공]" if result else "[실패]"
        print(f"{i+1}. {name}: {status}")
    
    print("\n[완료] 딥러닝 종합 데모 완료!")
    print("\n상세한 결과를 보려면 다음 파일들을 실행하세요:")
    print("- house_price_regression.py")
    print("- animal_image_classification.py")
    print("- stock_price_prediction.py")
    print("- week06_final_project.py")

if __name__ == "__main__":
    main()