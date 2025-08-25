"""
종합 데모: 모든 딥러닝 프로젝트를 한 번에 실행하는 통합 데모
회귀, 분류, 시계열 예측, 텍스트 분석을 모두 포함
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.family'] = ['DejaVu Sans']

print("=" * 60)
print("[DEMO] 딥러닝 종합 프로젝트 데모")
print("=" * 60)
print("1. 집값 예측 (회귀)")
print("2. 동물 분류 (이미지)")  
print("3. 주식 예측 (시계열)")
print("4. 감정분석 (텍스트)")
print("=" * 60)

def run_house_price_demo():
    """집값 예측 데모"""
    print("\n[1] 집값 예측 시스템 실행 중...")
    
    try:
        import tensorflow as tf
        from sklearn.datasets import fetch_california_housing
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import mean_squared_error, r2_score
        
        # 데이터 준비
        data = fetch_california_housing()
        X, y = data.data[:2000], data.target[:2000]  # 빠른 실행을 위해 샘플 제한
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # 모델 생성 및 훈련
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(64, activation='relu', input_shape=(X.shape[1],)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # 훈련
        history = model.fit(X_train, y_train, epochs=20, batch_size=32, 
                          validation_split=0.2, verbose=0)
        
        # 평가
        y_pred = model.predict(X_test, verbose=0)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        print(f"   📊 성능: R² = {r2:.4f}, RMSE = ${rmse:.2f}")
        print(f"   📈 훈련 데이터: {len(X_train)}개, 테스트 데이터: {len(X_test)}개")
        
        # 예측 예시
        sample_idx = np.random.choice(len(X_test), 3)
        print("   [예측] 예측 예시:")
        for i, idx in enumerate(sample_idx):
            actual = y_test[idx]
            predicted = y_pred[idx][0]
            error = abs(actual - predicted)
            print(f"      {i+1}. 실제: ${actual:.2f}, 예측: ${predicted:.2f}, 오차: ${error:.2f}")
        
        return True, {"r2": r2, "rmse": rmse}
        
    except Exception as e:
        print(f"   ❌ 오류 발생: {str(e)}")
        return False, {}

def run_animal_classification_demo():
    """동물 분류 데모"""
    print("\n🐱 동물 분류 시스템 실행 중...")
    
    try:
        import tensorflow as tf
        
        # CIFAR-10 데이터 로드
        (X_train_full, y_train_full), (X_test_full, y_test_full) = tf.keras.datasets.cifar10.load_data()
        
        # 동물 클래스만 필터링 (새:2, 고양이:3, 사슴:4, 개:5, 개구리:6, 말:7)
        animal_classes = [2, 3, 4, 5, 6, 7]
        animal_names = ['새', '고양이', '사슴', '개', '개구리', '말']
        
        # 훈련 데이터 필터링 (빠른 실행을 위해 제한)
        train_mask = np.isin(y_train_full[:3000].flatten(), animal_classes)
        X_train = X_train_full[:3000][train_mask] / 255.0
        y_train = y_train_full[:3000][train_mask].flatten()
        
        # 테스트 데이터 필터링
        test_mask = np.isin(y_test_full[:600].flatten(), animal_classes)
        X_test = X_test_full[:600][test_mask] / 255.0
        y_test = y_test_full[:600][test_mask].flatten()
        
        if len(X_train) < 100 or len(X_test) < 20:
            print("   ⚠️ 동물 데이터 부족")
            return False, {}
        
        # 라벨 재매핑
        label_map = {old: new for new, old in enumerate(animal_classes)}
        y_train = np.array([label_map[label] for label in y_train])
        y_test = np.array([label_map[label] for label in y_test])
        
        # 원-핫 인코딩
        y_train_cat = tf.keras.utils.to_categorical(y_train, 6)
        y_test_cat = tf.keras.utils.to_categorical(y_test, 6)
        
        # CNN 모델
        model = tf.keras.Sequential([
            tf.keras.layers.Conv2D(32, 3, activation='relu', input_shape=(32, 32, 3)),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation='relu'),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(6, activation='softmax')
        ])
        
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        # 훈련
        history = model.fit(X_train, y_train_cat, epochs=10, batch_size=32,
                          validation_split=0.2, verbose=0)
        
        # 평가
        test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
        
        print(f"   📊 성능: 정확도 = {test_acc:.4f}")
        print(f"   📈 훈련 데이터: {len(X_train)}개, 테스트 데이터: {len(X_test)}개")
        
        # 예측 예시
        y_pred = model.predict(X_test, verbose=0)
        y_pred_classes = np.argmax(y_pred, axis=1)
        
        sample_idx = np.random.choice(len(X_test), 3)
        print("   🎯 예측 예시:")
        for i, idx in enumerate(sample_idx):
            true_label = animal_names[y_test[idx]]
            pred_label = animal_names[y_pred_classes[idx]]
            confidence = y_pred[idx].max()
            status = "✓" if true_label == pred_label else "✗"
            print(f"      {i+1}. {status} 실제: {true_label}, 예측: {pred_label} (신뢰도: {confidence:.3f})")
        
        return True, {"accuracy": test_acc}
        
    except Exception as e:
        print(f"   ❌ 오류 발생: {str(e)}")
        return False, {}

def run_stock_prediction_demo():
    """주식 예측 데모"""
    print("\n📈 주식 예측 시스템 실행 중...")
    
    try:
        import tensorflow as tf
        from sklearn.preprocessing import MinMaxScaler
        from sklearn.metrics import mean_squared_error, r2_score
        
        # 합성 주식 데이터 생성
        np.random.seed(42)
        days = 300
        prices = [100]
        
        for i in range(1, days):
            # 트렌드 + 노이즈 기반 가격 생성
            trend = 0.001  # 평균 0.1% 상승
            volatility = 0.02  # 2% 변동성
            change = np.random.normal(trend, volatility)
            new_price = prices[-1] * (1 + change)
            prices.append(max(new_price, 1))
        
        prices = np.array(prices)
        
        # 시퀀스 데이터 생성
        sequence_length = 20
        X, y = [], []
        
        for i in range(sequence_length, len(prices)):
            X.append(prices[i-sequence_length:i])
            y.append(prices[i])
        
        X, y = np.array(X), np.array(y)
        
        # 정규화
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
        y_scaled = scaler.fit_transform(y.reshape(-1, 1)).flatten()
        
        # 분할
        split = int(0.8 * len(X_scaled))
        X_train, X_test = X_scaled[:split], X_scaled[split:]
        y_train, y_test = y_scaled[:split], y_scaled[split:]
        
        # LSTM 모델
        model = tf.keras.Sequential([
            tf.keras.layers.LSTM(32, input_shape=(sequence_length, 1)),
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse')
        
        # 데이터 형태 변경
        X_train_reshaped = X_train.reshape(-1, sequence_length, 1)
        X_test_reshaped = X_test.reshape(-1, sequence_length, 1)
        
        # 훈련
        history = model.fit(X_train_reshaped, y_train, epochs=15, batch_size=16, verbose=0)
        
        # 예측 및 역정규화
        y_pred_scaled = model.predict(X_test_reshaped, verbose=0).flatten()
        
        # 역정규화를 위한 더미 데이터 생성
        dummy_test = np.zeros((len(y_test), sequence_length))
        dummy_pred = np.zeros((len(y_pred_scaled), sequence_length))
        dummy_test[:, 0] = y_test
        dummy_pred[:, 0] = y_pred_scaled
        
        y_test_orig = scaler.inverse_transform(dummy_test)[:, 0]
        y_pred_orig = scaler.inverse_transform(dummy_pred)[:, 0]
        
        # 평가
        r2 = r2_score(y_test_orig, y_pred_orig)
        rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
        
        # 방향 정확도
        if len(y_test_orig) > 1:
            y_true_direction = np.diff(y_test_orig) > 0
            y_pred_direction = np.diff(y_pred_orig) > 0
            direction_acc = np.mean(y_true_direction == y_pred_direction)
        else:
            direction_acc = 0
        
        print(f"   📊 성능: R² = {r2:.4f}, RMSE = ${rmse:.2f}")
        print(f"   📊 방향 정확도: {direction_acc:.4f} ({direction_acc*100:.1f}%)")
        print(f"   📈 훈련 데이터: {len(X_train)}개, 테스트 데이터: {len(X_test)}개")
        
        # 예측 예시
        sample_idx = np.random.choice(len(y_test_orig), min(3, len(y_test_orig)))
        print("   🎯 예측 예시:")
        for i, idx in enumerate(sample_idx):
            actual = y_test_orig[idx]
            predicted = y_pred_orig[idx]
            error = abs(actual - predicted)
            print(f"      {i+1}. 실제: ${actual:.2f}, 예측: ${predicted:.2f}, 오차: ${error:.2f}")
        
        return True, {"r2": r2, "rmse": rmse, "direction_acc": direction_acc}
        
    except Exception as e:
        print(f"   ❌ 오류 발생: {str(e)}")
        return False, {}

def run_text_analysis_demo():
    """텍스트 분석 데모 (간소화 버전)"""
    print("\n📝 감정분석 시스템 실행 중...")
    
    try:
        import tensorflow as tf
        
        # 간단한 텍스트 데이터 생성
        positive_texts = [
            "I love this product", "Great quality", "Amazing service", 
            "Wonderful experience", "Highly recommend", "Excellent work",
            "Perfect solution", "Outstanding quality", "Very satisfied"
        ] * 20  # 180개
        
        negative_texts = [
            "Terrible quality", "Worst service", "Complete waste", 
            "Very disappointed", "Poor performance", "Awful experience",
            "Not recommended", "Bad quality", "Unsatisfactory"
        ] * 20  # 180개
        
        # 라벨 생성
        texts = positive_texts + negative_texts
        labels = [1] * len(positive_texts) + [0] * len(negative_texts)
        
        # 간단한 토큰화 (단어 수 기반)
        from collections import Counter
        all_words = ' '.join(texts).lower().split()
        word_counts = Counter(all_words)
        vocab = {word: i+1 for i, (word, _) in enumerate(word_counts.most_common(1000))}
        
        # 텍스트를 숫자 시퀀스로 변환
        def text_to_sequence(text, max_len=20):
            words = text.lower().split()
            sequence = [vocab.get(word, 0) for word in words[:max_len]]
            sequence += [0] * (max_len - len(sequence))  # 패딩
            return sequence
        
        X = np.array([text_to_sequence(text) for text in texts])
        y = np.array(labels)
        
        # 데이터 분할
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 간단한 임베딩 + Dense 모델
        model = tf.keras.Sequential([
            tf.keras.layers.Embedding(len(vocab)+1, 32, input_length=20),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        # 훈련
        history = model.fit(X_train, y_train, epochs=10, batch_size=32, 
                          validation_split=0.2, verbose=0)
        
        # 평가
        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
        
        print(f"   📊 성능: 정확도 = {test_acc:.4f}")
        print(f"   📈 훈련 데이터: {len(X_train)}개, 테스트 데이터: {len(X_test)}개")
        
        # 새로운 텍스트 예측
        test_texts = [
            "This is amazing quality",
            "Terrible service experience", 
            "Good product recommend"
        ]
        
        print("   🎯 예측 예시:")
        for i, text in enumerate(test_texts):
            sequence = np.array([text_to_sequence(text)])
            pred = model.predict(sequence, verbose=0)[0][0]
            sentiment = "긍정" if pred > 0.5 else "부정"
            print(f"      {i+1}. '{text}' → {sentiment} (신뢰도: {pred:.3f})")
        
        return True, {"accuracy": test_acc}
        
    except Exception as e:
        print(f"   ❌ 오류 발생: {str(e)}")
        return False, {}

def main():
    """메인 데모 실행"""
    results = {}
    
    # 각 모델 실행
    success1, result1 = run_house_price_demo()
    if success1:
        results['house_price'] = result1
    
    success2, result2 = run_animal_classification_demo() 
    if success2:
        results['animal_classification'] = result2
    
    success3, result3 = run_stock_prediction_demo()
    if success3:
        results['stock_prediction'] = result3
    
    success4, result4 = run_text_analysis_demo()
    if success4:
        results['text_analysis'] = result4
    
    # 종합 결과
    print("\n" + "=" * 60)
    print("📊 종합 결과 요약")
    print("=" * 60)
    
    if 'house_price' in results:
        print(f"🏠 집값 예측     : R² = {results['house_price']['r2']:.4f}")
    
    if 'animal_classification' in results:
        print(f"🐱 동물 분류     : 정확도 = {results['animal_classification']['accuracy']:.4f}")
    
    if 'stock_prediction' in results:
        r = results['stock_prediction']
        print(f"📈 주식 예측     : R² = {r['r2']:.4f}, 방향정확도 = {r['direction_acc']:.4f}")
    
    if 'text_analysis' in results:
        print(f"📝 텍스트 분석   : 정확도 = {results['text_analysis']['accuracy']:.4f}")
    
    print("\n" + "=" * 60)
    print("✨ 딥러닝 종합 데모 완료!")
    print("=" * 60)
    
    successful_models = len(results)
    total_models = 4
    
    print(f"성공률: {successful_models}/{total_models} ({successful_models/total_models*100:.1f}%)")
    
    if successful_models == total_models:
        print("🎉 모든 모델이 성공적으로 실행되었습니다!")
    else:
        print("⚠️ 일부 모델에서 오류가 발생했습니다.")
    
    print("\n💡 더 상세한 결과를 보려면 개별 파일을 실행하세요:")
    print("   - house_price_regression.py")
    print("   - animal_image_classification.py") 
    print("   - stock_price_prediction.py")
    print("   - week06_final_project.py")

if __name__ == "__main__":
    main()