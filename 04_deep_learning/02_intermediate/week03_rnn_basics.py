"""
3주차: 순환 신경망 (RNN) 기초
Vanilla RNN, LSTM, GRU 구현 및 시계열 예측
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import Tokenizer
    TF_AVAILABLE = True
    print(f"TensorFlow 버전: {tf.__version__}")
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow를 사용할 수 없습니다.")

plt.rcParams['font.family'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class RNNTheory:
    """RNN 이론 및 개념 설명"""
    
    @staticmethod
    def explain_rnn():
        """RNN 기본 개념 설명"""
        print("\n" + "="*60)
        print("순환 신경망 (RNN) 개념")
        print("="*60)
        print("""
        RNN은 시퀀스 데이터를 처리하는 신경망입니다.
        
        특징:
        1. 순환 연결: 이전 시간 단계의 정보를 현재로 전달
        2. 가중치 공유: 모든 시간 단계에서 동일한 가중치 사용
        3. 가변 길이 입력: 다양한 길이의 시퀀스 처리 가능
        
        문제점:
        - 그래디언트 소실/폭발
        - 장기 의존성 학습 어려움
        
        해결책:
        - LSTM (Long Short-Term Memory)
        - GRU (Gated Recurrent Unit)
        """)
    
    @staticmethod
    def visualize_rnn_types():
        """RNN 유형 시각화"""
        fig, axes = plt.subplots(1, 4, figsize=(15, 4))
        
        # One-to-One
        axes[0].text(0.5, 0.5, 'Input', ha='center', va='center', 
                    bbox=dict(boxstyle="round", facecolor='lightblue'))
        axes[0].text(0.5, 0.8, 'Output', ha='center', va='center',
                    bbox=dict(boxstyle="round", facecolor='lightgreen'))
        axes[0].arrow(0.5, 0.6, 0, 0.15, head_width=0.05, head_length=0.03, fc='black')
        axes[0].set_title('One-to-One\n(일반 신경망)')
        axes[0].axis('off')
        
        # One-to-Many
        axes[1].text(0.2, 0.5, 'Input', ha='center', va='center',
                    bbox=dict(boxstyle="round", facecolor='lightblue'))
        for i in range(3):
            axes[1].text(0.4 + i*0.2, 0.8, f'Out{i+1}', ha='center', va='center',
                        bbox=dict(boxstyle="round", facecolor='lightgreen'))
        axes[1].set_title('One-to-Many\n(이미지 캡셔닝)')
        axes[1].axis('off')
        
        # Many-to-One
        for i in range(3):
            axes[2].text(0.2 + i*0.2, 0.5, f'In{i+1}', ha='center', va='center',
                        bbox=dict(boxstyle="round", facecolor='lightblue'))
        axes[2].text(0.8, 0.8, 'Output', ha='center', va='center',
                    bbox=dict(boxstyle="round", facecolor='lightgreen'))
        axes[2].set_title('Many-to-One\n(감정 분석)')
        axes[2].axis('off')
        
        # Many-to-Many
        for i in range(3):
            axes[3].text(0.2 + i*0.2, 0.5, f'In{i+1}', ha='center', va='center',
                        bbox=dict(boxstyle="round", facecolor='lightblue'))
            axes[3].text(0.2 + i*0.2, 0.8, f'Out{i+1}', ha='center', va='center',
                        bbox=dict(boxstyle="round", facecolor='lightgreen'))
        axes[3].set_title('Many-to-Many\n(기계 번역)')
        axes[3].axis('off')
        
        plt.suptitle('RNN 입출력 유형')
        plt.tight_layout()
        plt.savefig('rnn_types.png')
        plt.show()


class TimeSeriesGenerator:
    """시계열 데이터 생성"""
    
    @staticmethod
    def generate_sine_wave(n_samples=1000, n_features=1):
        """사인파 생성"""
        t = np.linspace(0, 100, n_samples)
        if n_features == 1:
            data = np.sin(t) + 0.1 * np.random.randn(n_samples)
        else:
            data = np.array([np.sin(t + i) + 0.1 * np.random.randn(n_samples) 
                           for i in range(n_features)]).T
        return data
    
    @staticmethod
    def generate_stock_data(n_days=500):
        """합성 주식 데이터 생성"""
        np.random.seed(42)
        prices = [100]
        returns = []
        
        for i in range(1, n_days):
            # 트렌드 + 노이즈
            daily_return = np.random.normal(0.001, 0.02)
            new_price = prices[-1] * (1 + daily_return)
            prices.append(new_price)
            returns.append(daily_return)
        
        prices = np.array(prices)
        volume = np.random.poisson(1000000, n_days) * (1 + np.abs(returns + [0]))
        
        # 기술적 지표 추가
        ma_5 = np.convolve(prices, np.ones(5)/5, mode='same')
        ma_20 = np.convolve(prices, np.ones(20)/20, mode='same')
        
        data = np.column_stack([prices, volume/1000000, ma_5, ma_20])
        return data
    
    @staticmethod
    def create_sequences(data, seq_length=50, pred_length=1):
        """시퀀스 데이터 생성"""
        X, y = [], []
        
        for i in range(len(data) - seq_length - pred_length + 1):
            X.append(data[i:i+seq_length])
            y.append(data[i+seq_length:i+seq_length+pred_length])
        
        return np.array(X), np.array(y)


class RNNModels:
    """다양한 RNN 모델 구현"""
    
    def __init__(self, input_shape, output_shape):
        self.input_shape = input_shape
        self.output_shape = output_shape
        
    def build_vanilla_rnn(self):
        """Vanilla RNN 모델"""
        model = models.Sequential([
            layers.SimpleRNN(50, activation='tanh', return_sequences=True, 
                           input_shape=self.input_shape),
            layers.SimpleRNN(50, activation='tanh'),
            layers.Dense(25, activation='relu'),
            layers.Dense(self.output_shape)
        ], name='Vanilla-RNN')
        
        print(f"\n=== Vanilla RNN 모델 ===")
        print(f"파라미터: {model.count_params():,}")
        return model
    
    def build_lstm(self):
        """LSTM 모델"""
        model = models.Sequential([
            layers.LSTM(50, return_sequences=True, input_shape=self.input_shape),
            layers.Dropout(0.2),
            layers.LSTM(50, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(50),
            layers.Dropout(0.2),
            layers.Dense(25, activation='relu'),
            layers.Dense(self.output_shape)
        ], name='LSTM')
        
        print(f"\n=== LSTM 모델 ===")
        print(f"파라미터: {model.count_params():,}")
        return model
    
    def build_gru(self):
        """GRU 모델"""
        model = models.Sequential([
            layers.GRU(50, return_sequences=True, input_shape=self.input_shape),
            layers.Dropout(0.2),
            layers.GRU(50, return_sequences=True),
            layers.Dropout(0.2),
            layers.GRU(50),
            layers.Dropout(0.2),
            layers.Dense(25, activation='relu'),
            layers.Dense(self.output_shape)
        ], name='GRU')
        
        print(f"\n=== GRU 모델 ===")
        print(f"파라미터: {model.count_params():,}")
        return model
    
    def build_bidirectional_lstm(self):
        """양방향 LSTM"""
        model = models.Sequential([
            layers.Bidirectional(layers.LSTM(50, return_sequences=True), 
                               input_shape=self.input_shape),
            layers.Dropout(0.2),
            layers.Bidirectional(layers.LSTM(50)),
            layers.Dropout(0.2),
            layers.Dense(50, activation='relu'),
            layers.Dense(self.output_shape)
        ], name='Bidirectional-LSTM')
        
        print(f"\n=== 양방향 LSTM 모델 ===")
        print(f"파라미터: {model.count_params():,}")
        return model
    
    def build_stacked_lstm(self):
        """Stacked LSTM"""
        model = models.Sequential([
            layers.LSTM(100, return_sequences=True, input_shape=self.input_shape),
            layers.LSTM(50, return_sequences=True),
            layers.LSTM(25),
            layers.Dense(self.output_shape)
        ], name='Stacked-LSTM')
        
        print(f"\n=== Stacked LSTM 모델 ===")
        print(f"파라미터: {model.count_params():,}")
        return model


class TextGeneration:
    """텍스트 생성 모델"""
    
    def __init__(self, text_data):
        self.text_data = text_data
        self.tokenizer = Tokenizer()
        self.total_words = None
        self.input_sequences = []
        
    def prepare_data(self, seq_length=10):
        """텍스트 데이터 준비"""
        # 토큰화
        self.tokenizer.fit_on_texts([self.text_data])
        self.total_words = len(self.tokenizer.word_index) + 1
        
        # 시퀀스 생성
        input_sequences = []
        for line in self.text_data.split('\n'):
            token_list = self.tokenizer.texts_to_sequences([line])[0]
            for i in range(1, len(token_list)):
                n_gram_sequence = token_list[:i+1]
                input_sequences.append(n_gram_sequence)
        
        # 패딩
        max_sequence_len = max([len(x) for x in input_sequences])
        input_sequences = pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre')
        
        # X, y 분리
        X = input_sequences[:, :-1]
        y = input_sequences[:, -1]
        y = keras.utils.to_categorical(y, num_classes=self.total_words)
        
        return X, y, max_sequence_len
    
    def build_model(self, max_sequence_len):
        """텍스트 생성 모델"""
        model = models.Sequential([
            layers.Embedding(self.total_words, 100, input_length=max_sequence_len-1),
            layers.LSTM(150, return_sequences=True),
            layers.Dropout(0.2),
            layers.LSTM(100),
            layers.Dense(self.total_words, activation='softmax')
        ])
        
        model.compile(loss='categorical_crossentropy', 
                     optimizer='adam', 
                     metrics=['accuracy'])
        
        print(f"\n=== 텍스트 생성 모델 ===")
        print(f"총 단어 수: {self.total_words}")
        print(f"시퀀스 길이: {max_sequence_len}")
        
        return model
    
    def generate_text(self, model, seed_text, max_sequence_len, num_words=10):
        """텍스트 생성"""
        generated_text = seed_text
        
        for _ in range(num_words):
            token_list = self.tokenizer.texts_to_sequences([seed_text])[0]
            token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
            
            predicted_probs = model.predict(token_list, verbose=0)[0]
            predicted_id = np.argmax(predicted_probs)
            
            output_word = ""
            for word, index in self.tokenizer.word_index.items():
                if index == predicted_id:
                    output_word = word
                    break
            
            seed_text += " " + output_word
            generated_text += " " + output_word
        
        return generated_text


class SentimentAnalysis:
    """감정 분석 모델"""
    
    @staticmethod
    def create_imdb_model(vocab_size=10000, max_length=100):
        """IMDB 감정 분석 모델"""
        model = models.Sequential([
            layers.Embedding(vocab_size, 128, input_length=max_length),
            layers.LSTM(64, dropout=0.5, recurrent_dropout=0.5),
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer='adam',
                     loss='binary_crossentropy',
                     metrics=['accuracy'])
        
        print(f"\n=== 감정 분석 모델 ===")
        print(f"어휘 크기: {vocab_size}")
        print(f"최대 길이: {max_length}")
        
        return model


def quick_demo():
    """빠른 데모"""
    print("\n" + "="*60)
    print("RNN 기초 빠른 데모")
    print("="*60)
    
    # 1. 시계열 예측
    print("\n[1] 시계열 예측 (사인파)")
    
    # 데이터 생성
    data = TimeSeriesGenerator.generate_sine_wave(n_samples=1000)
    X, y = TimeSeriesGenerator.create_sequences(data, seq_length=50, pred_length=1)
    
    # 데이터 분할
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    print(f"   훈련 데이터: {X_train.shape}")
    print(f"   테스트 데이터: {X_test.shape}")
    
    # LSTM 모델
    rnn_models = RNNModels(input_shape=(50, 1), output_shape=1)
    lstm_model = rnn_models.build_lstm()
    lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    # 훈련
    print("   훈련 중...")
    history = lstm_model.fit(X_train, y_train, 
                            epochs=10, 
                            batch_size=32,
                            validation_split=0.2,
                            verbose=0)
    
    # 평가
    test_loss, test_mae = lstm_model.evaluate(X_test, y_test, verbose=0)
    print(f"   테스트 MAE: {test_mae:.4f}")
    
    # 예측 시각화
    predictions = lstm_model.predict(X_test[:50], verbose=0)
    
    plt.figure(figsize=(12, 4))
    plt.plot(y_test[:50], label='실제값', alpha=0.7)
    plt.plot(predictions, label='예측값', alpha=0.7)
    plt.title('LSTM 시계열 예측')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('lstm_prediction.png')
    plt.show()
    
    # 2. 모델 비교
    print("\n[2] RNN 모델 비교")
    
    models_to_compare = {
        'Vanilla RNN': rnn_models.build_vanilla_rnn(),
        'LSTM': rnn_models.build_lstm(),
        'GRU': rnn_models.build_gru(),
        'Bi-LSTM': rnn_models.build_bidirectional_lstm()
    }
    
    results = {}
    for name, model in models_to_compare.items():
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # 빠른 훈련 (3 에포크만)
        history = model.fit(X_train, y_train,
                          epochs=3,
                          batch_size=32,
                          validation_split=0.2,
                          verbose=0)
        
        test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
        results[name] = {'mae': test_mae, 'params': model.count_params()}
        print(f"   {name}: MAE={test_mae:.4f}, 파라미터={model.count_params():,}")
    
    # 3. 주식 예측
    print("\n[3] 주식 가격 예측")
    
    stock_data = TimeSeriesGenerator.generate_stock_data(n_days=500)
    
    # 정규화
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    stock_data_scaled = scaler.fit_transform(stock_data)
    
    X_stock, y_stock = TimeSeriesGenerator.create_sequences(
        stock_data_scaled[:, 0],  # 가격만 사용
        seq_length=30,
        pred_length=1
    )
    
    split = int(0.8 * len(X_stock))
    X_train_stock = X_stock[:split].reshape(-1, 30, 1)
    X_test_stock = X_stock[split:].reshape(-1, 30, 1)
    y_train_stock = y_stock[:split]
    y_test_stock = y_stock[split:]
    
    # GRU 모델
    gru_model = rnn_models.build_gru()
    gru_model.compile(optimizer='adam', loss='mse')
    
    # 훈련
    print("   훈련 중...")
    gru_model.fit(X_train_stock, y_train_stock,
                 epochs=10,
                 batch_size=32,
                 verbose=0)
    
    # 예측
    predictions_stock = gru_model.predict(X_test_stock, verbose=0)
    
    # 역변환
    dummy_full = np.zeros((len(predictions_stock), stock_data.shape[1]))
    dummy_full[:, 0] = predictions_stock.flatten()
    predictions_original = scaler.inverse_transform(dummy_full)[:, 0]
    
    dummy_full[:, 0] = y_test_stock.flatten()
    y_test_original = scaler.inverse_transform(dummy_full)[:, 0]
    
    # 시각화
    plt.figure(figsize=(12, 4))
    plt.plot(y_test_original, label='실제 주가', alpha=0.7)
    plt.plot(predictions_original, label='예측 주가', alpha=0.7)
    plt.title('GRU 주식 가격 예측')
    plt.xlabel('Days')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('stock_prediction_rnn.png')
    plt.show()
    
    print("\n[완료] RNN 기초 데모 완료!")
    print("생성된 파일:")
    print("- rnn_types.png: RNN 유형")
    print("- lstm_prediction.png: LSTM 예측")
    print("- stock_prediction_rnn.png: 주식 예측")


def main():
    """메인 실행 함수"""
    print("="*60)
    print("3주차: RNN 기초")
    print("="*60)
    
    # RNN 이론
    rnn_theory = RNNTheory()
    rnn_theory.explain_rnn()
    rnn_theory.visualize_rnn_types()
    
    # 빠른 데모
    if TF_AVAILABLE:
        quick_demo()
    else:
        print("TensorFlow가 필요합니다.")


if __name__ == "__main__":
    main()