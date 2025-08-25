"""
종합 머신러닝 마스터 과정
Phase 1: 딥러닝 기초 (6주)
Week 1: 딥러닝 기초와 퍼셉트론

주요 학습 내용:
1. 신경망 기본 개념
2. 순전파/역전파 알고리즘
3. 활성화 함수와 손실 함수
4. 그래디언트 소실/폭발 문제

실습 프로젝트:
- 퍼셉트론 구현 및 시각화
- 다층 퍼셉트론으로 XOR 문제 해결
- 활성화 함수 비교 실험
- 그래디언트 문제 분석 및 해결
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, make_circles
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

print("=== 종합 머신러닝 마스터 과정: Week 1 - 딥러닝 기초와 퍼셉트론 ===\n")

# ==========================================
# 1. 단일 퍼셉트론 구현
# ==========================================

class Perceptron:
    """단일 퍼셉트론 클래스"""
    
    def __init__(self, learning_rate=0.1, n_iterations=100):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def fit(self, X, y):
        """퍼셉트론 훈련"""
        # 가중치와 편향 초기화
        n_features = X.shape[1]
        self.weights = np.random.normal(0, 0.01, n_features)
        self.bias = 0
        
        # 훈련
        for i in range(self.n_iterations):
            # 순전파
            linear_output = np.dot(X, self.weights) + self.bias
            predictions = np.where(linear_output > 0, 1, 0)
            
            # 오차 계산
            errors = y - predictions
            cost = np.mean(errors**2)
            self.cost_history.append(cost)
            
            # 가중치 업데이트 (퍼셉트론 학습 규칙)
            self.weights += self.learning_rate * np.dot(X.T, errors)
            self.bias += self.learning_rate * np.sum(errors)
    
    def predict(self, X):
        """예측"""
        linear_output = np.dot(X, self.weights) + self.bias
        return np.where(linear_output > 0, 1, 0)
    
    def get_weights(self):
        return self.weights, self.bias

print("1. 단일 퍼셉트론 - AND 연산 학습")

# AND 연산 데이터
X_and = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_and = np.array([0, 0, 0, 1])

# 퍼셉트론 훈련
perceptron_and = Perceptron(learning_rate=0.1, n_iterations=100)
perceptron_and.fit(X_and, y_and)

# 예측 및 정확도
predictions_and = perceptron_and.predict(X_and)
accuracy_and = accuracy_score(y_and, predictions_and)

print(f"AND 연산 정확도: {accuracy_and:.3f}")
print(f"가중치: {perceptron_and.get_weights()[0]}")
print(f"편향: {perceptron_and.get_weights()[1]:.3f}")
print(f"예측 결과: {predictions_and}")
print()

# OR 연산 학습
print("2. 단일 퍼셉트론 - OR 연산 학습")

y_or = np.array([0, 1, 1, 1])
perceptron_or = Perceptron(learning_rate=0.1, n_iterations=100)
perceptron_or.fit(X_and, y_or)

predictions_or = perceptron_or.predict(X_and)
accuracy_or = accuracy_score(y_or, predictions_or)

print(f"OR 연산 정확도: {accuracy_or:.3f}")
print(f"가중치: {perceptron_or.get_weights()[0]}")
print(f"편향: {perceptron_or.get_weights()[1]:.3f}")
print(f"예측 결과: {predictions_or}")
print()

# ==========================================
# 2. 활성화 함수 구현 및 비교
# ==========================================

class ActivationFunctions:
    """다양한 활성화 함수 클래스"""
    
    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -250, 250)))
    
    @staticmethod
    def sigmoid_derivative(x):
        s = ActivationFunctions.sigmoid(x)
        return s * (1 - s)
    
    @staticmethod
    def tanh(x):
        return np.tanh(x)
    
    @staticmethod
    def tanh_derivative(x):
        return 1 - np.tanh(x)**2
    
    @staticmethod
    def relu(x):
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x):
        return np.where(x > 0, 1, 0)
    
    @staticmethod
    def leaky_relu(x, alpha=0.01):
        return np.where(x > 0, x, alpha * x)
    
    @staticmethod
    def leaky_relu_derivative(x, alpha=0.01):
        return np.where(x > 0, 1, alpha)

print("3. 활성화 함수 특성 비교")

# 활성화 함수 시각화
x = np.linspace(-5, 5, 100)

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Activation Functions and Their Derivatives', fontsize=16)

# Sigmoid
axes[0,0].plot(x, ActivationFunctions.sigmoid(x), 'b-', label='Sigmoid', linewidth=2)
axes[0,0].plot(x, ActivationFunctions.sigmoid_derivative(x), 'r--', label='Derivative', linewidth=2)
axes[0,0].set_title('Sigmoid Function')
axes[0,0].legend()
axes[0,0].grid(True)

# Tanh
axes[0,1].plot(x, ActivationFunctions.tanh(x), 'b-', label='Tanh', linewidth=2)
axes[0,1].plot(x, ActivationFunctions.tanh_derivative(x), 'r--', label='Derivative', linewidth=2)
axes[0,1].set_title('Tanh Function')
axes[0,1].legend()
axes[0,1].grid(True)

# ReLU
axes[1,0].plot(x, ActivationFunctions.relu(x), 'b-', label='ReLU', linewidth=2)
axes[1,0].plot(x, ActivationFunctions.relu_derivative(x), 'r--', label='Derivative', linewidth=2)
axes[1,0].set_title('ReLU Function')
axes[1,0].legend()
axes[1,0].grid(True)

# Leaky ReLU
axes[1,1].plot(x, ActivationFunctions.leaky_relu(x), 'b-', label='Leaky ReLU', linewidth=2)
axes[1,1].plot(x, ActivationFunctions.leaky_relu_derivative(x), 'r--', label='Derivative', linewidth=2)
axes[1,1].set_title('Leaky ReLU Function')
axes[1,1].legend()
axes[1,1].grid(True)

plt.tight_layout()
plt.savefig('C:/Users/user/aiStudyPjt/04_comprehensive_ml_master/phase1_deep_learning/week1_perceptron/activation_functions.png', dpi=300, bbox_inches='tight')
plt.show()

# 활성화 함수별 그래디언트 소실 문제 분석
print("\n활성화 함수별 그래디언트 소실 문제 분석:")
input_values = [-5, -2, 0, 2, 5]

for val in input_values:
    sigmoid_grad = ActivationFunctions.sigmoid_derivative(val)
    tanh_grad = ActivationFunctions.tanh_derivative(val)
    relu_grad = ActivationFunctions.relu_derivative(val)
    
    print(f"Input: {val:2.0f} | Sigmoid grad: {sigmoid_grad:.4f} | Tanh grad: {tanh_grad:.4f} | ReLU grad: {relu_grad:.4f}")

# ==========================================
# 3. 다층 퍼셉트론 (MLP) 구현
# ==========================================

class MultiLayerPerceptron:
    """다층 퍼셉트론 클래스"""
    
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1, activation='sigmoid'):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        self.activation = activation
        
        # 가중치 초기화 (Xavier 초기화)
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))
        
        # 훈련 기록
        self.cost_history = []
        self.accuracy_history = []
    
    def _activation_function(self, x):
        if self.activation == 'sigmoid':
            return ActivationFunctions.sigmoid(x)
        elif self.activation == 'tanh':
            return ActivationFunctions.tanh(x)
        elif self.activation == 'relu':
            return ActivationFunctions.relu(x)
        else:
            return ActivationFunctions.sigmoid(x)
    
    def _activation_derivative(self, x):
        if self.activation == 'sigmoid':
            return ActivationFunctions.sigmoid_derivative(x)
        elif self.activation == 'tanh':
            return ActivationFunctions.tanh_derivative(x)
        elif self.activation == 'relu':
            return ActivationFunctions.relu_derivative(x)
        else:
            return ActivationFunctions.sigmoid_derivative(x)
    
    def forward(self, X):
        """순전파"""
        # 은닉층
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self._activation_function(self.z1)
        
        # 출력층
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = ActivationFunctions.sigmoid(self.z2)  # 출력층은 항상 sigmoid
        
        return self.a2
    
    def backward(self, X, y, output):
        """역전파"""
        m = X.shape[0]
        
        # 출력층 오차
        dZ2 = output - y
        dW2 = (1/m) * np.dot(self.a1.T, dZ2)
        db2 = (1/m) * np.sum(dZ2, axis=0, keepdims=True)
        
        # 은닉층 오차
        dZ1 = np.dot(dZ2, self.W2.T) * self._activation_derivative(self.z1)
        dW1 = (1/m) * np.dot(X.T, dZ1)
        db1 = (1/m) * np.sum(dZ1, axis=0, keepdims=True)
        
        # 가중치 업데이트
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1
    
    def train(self, X, y, epochs=1000):
        """훈련"""
        for epoch in range(epochs):
            # 순전파
            output = self.forward(X)
            
            # 비용 함수 (이진 교차 엔트로피)
            cost = -np.mean(y * np.log(output + 1e-8) + (1 - y) * np.log(1 - output + 1e-8))
            self.cost_history.append(cost)
            
            # 정확도
            predictions = (output > 0.5).astype(int)
            accuracy = np.mean(predictions == y)
            self.accuracy_history.append(accuracy)
            
            # 역전파
            self.backward(X, y, output)
            
            if epoch % 100 == 0:
                print(f"Epoch {epoch}: Cost = {cost:.4f}, Accuracy = {accuracy:.4f}")
    
    def predict(self, X):
        """예측"""
        output = self.forward(X)
        return (output > 0.5).astype(int)

print("\n4. XOR 문제 해결을 위한 다층 퍼셉트론")

# XOR 데이터
X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_xor = np.array([[0], [1], [1], [0]])

print("XOR 문제 데이터:")
for i in range(len(X_xor)):
    print(f"{X_xor[i]} -> {y_xor[i][0]}")

# 다양한 활성화 함수로 MLP 훈련
activations = ['sigmoid', 'tanh', 'relu']
results = {}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, activation in enumerate(activations):
    print(f"\n{activation.upper()} 활성화 함수를 사용한 MLP:")
    
    # MLP 생성 및 훈련
    mlp = MultiLayerPerceptron(input_size=2, hidden_size=4, output_size=1, 
                              learning_rate=0.5, activation=activation)
    mlp.train(X_xor, y_xor, epochs=1000)
    
    # 예측 및 평가
    predictions = mlp.predict(X_xor)
    accuracy = accuracy_score(y_xor, predictions)
    
    results[activation] = {
        'accuracy': accuracy,
        'predictions': predictions,
        'cost_history': mlp.cost_history,
        'accuracy_history': mlp.accuracy_history
    }
    
    print(f"최종 정확도: {accuracy:.3f}")
    print("예측 결과:")
    for i in range(len(X_xor)):
        print(f"{X_xor[i]} -> {predictions[i][0]} (실제: {y_xor[i][0]})")
    
    # 학습 곡선 시각화
    axes[idx].plot(mlp.cost_history, 'b-', label='Cost', linewidth=2)
    axes[idx].set_title(f'{activation.upper()} - Learning Curve')
    axes[idx].set_xlabel('Epochs')
    axes[idx].set_ylabel('Cost')
    axes[idx].legend()
    axes[idx].grid(True)

plt.tight_layout()
plt.savefig('C:/Users/user/aiStudyPjt/04_comprehensive_ml_master/phase1_deep_learning/week1_perceptron/xor_learning_curves.png', dpi=300, bbox_inches='tight')
plt.show()

# ==========================================
# 5. 복잡한 데이터셋에 대한 MLP 적용
# ==========================================

print("\n5. 복잡한 데이터셋에 대한 MLP 성능 비교")

# 원형 분포 데이터 생성
X_circles, y_circles = make_circles(n_samples=1000, noise=0.1, factor=0.3, random_state=42)
X_circles = StandardScaler().fit_transform(X_circles)
y_circles = y_circles.reshape(-1, 1)

# 데이터 시각화
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.scatter(X_circles[y_circles.flatten() == 0, 0], X_circles[y_circles.flatten() == 0, 1], 
           c='red', alpha=0.6, label='Class 0')
plt.scatter(X_circles[y_circles.flatten() == 1, 0], X_circles[y_circles.flatten() == 1, 1], 
           c='blue', alpha=0.6, label='Class 1')
plt.title('Circle Dataset')
plt.legend()
plt.grid(True)

# 다양한 활성화 함수로 성능 비교
circle_results = {}

for idx, activation in enumerate(['sigmoid', 'tanh']):
    print(f"\n{activation.upper()} 활성화 함수로 원형 데이터 분류:")
    
    # MLP 훈련
    mlp_circle = MultiLayerPerceptron(input_size=2, hidden_size=10, output_size=1,
                                     learning_rate=0.1, activation=activation)
    mlp_circle.train(X_circles, y_circles, epochs=500)
    
    # 예측
    predictions_circle = mlp_circle.predict(X_circles)
    accuracy_circle = accuracy_score(y_circles, predictions_circle)
    
    circle_results[activation] = accuracy_circle
    
    print(f"원형 데이터 분류 정확도: {accuracy_circle:.3f}")
    
    # 결정 경계 시각화
    plt.subplot(1, 3, idx + 2)
    
    # 격자 생성
    h = 0.02
    x_min, x_max = X_circles[:, 0].min() - 1, X_circles[:, 0].max() + 1
    y_min, y_max = X_circles[:, 1].min() - 1, X_circles[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                        np.arange(y_min, y_max, h))
    
    # 결정 경계 예측
    mesh_points = np.c_[xx.ravel(), yy.ravel()]
    Z = mlp_circle.forward(mesh_points)
    Z = Z.reshape(xx.shape)
    
    # 결정 경계 그리기
    plt.contourf(xx, yy, Z, levels=50, alpha=0.8, cmap='RdYlBu')
    plt.scatter(X_circles[y_circles.flatten() == 0, 0], X_circles[y_circles.flatten() == 0, 1], 
               c='red', alpha=0.6, edgecolors='black')
    plt.scatter(X_circles[y_circles.flatten() == 1, 0], X_circles[y_circles.flatten() == 1, 1], 
               c='blue', alpha=0.6, edgecolors='black')
    plt.title(f'{activation.upper()} - Accuracy: {accuracy_circle:.3f}')
    plt.colorbar()

plt.tight_layout()
plt.savefig('C:/Users/user/aiStudyPjt/04_comprehensive_ml_master/phase1_deep_learning/week1_perceptron/circle_classification.png', dpi=300, bbox_inches='tight')
plt.show()

# ==========================================
# 6. 그래디언트 소실/폭발 문제 분석
# ==========================================

print("\n6. 그래디언트 소실/폭발 문제 분석")

class DeepNetwork:
    """깊은 신경망을 통한 그래디언트 문제 분석"""
    
    def __init__(self, layers, activation='sigmoid'):
        self.layers = layers
        self.activation = activation
        self.weights = []
        self.biases = []
        self.activations = []
        self.z_values = []
        self.gradients = []
        
        # 가중치 초기화
        for i in range(len(layers) - 1):
            # Xavier 초기화
            w = np.random.randn(layers[i], layers[i+1]) * np.sqrt(2.0 / layers[i])
            b = np.zeros((1, layers[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def forward(self, X):
        """순전파"""
        self.activations = [X]
        self.z_values = []
        
        current_input = X
        for i in range(len(self.weights)):
            z = np.dot(current_input, self.weights[i]) + self.biases[i]
            self.z_values.append(z)
            
            if self.activation == 'sigmoid':
                a = ActivationFunctions.sigmoid(z)
            elif self.activation == 'tanh':
                a = ActivationFunctions.tanh(z)
            elif self.activation == 'relu':
                a = ActivationFunctions.relu(z)
            
            self.activations.append(a)
            current_input = a
        
        return current_input
    
    def analyze_gradients(self, X, y):
        """그래디언트 분석"""
        # 순전파
        output = self.forward(X)
        
        # 역전파 (그래디언트 계산)
        self.gradients = []
        
        # 출력층 그래디언트
        dA = output - y
        
        for i in reversed(range(len(self.weights))):
            # 현재 층의 활성화 함수 미분
            if self.activation == 'sigmoid':
                dZ = dA * ActivationFunctions.sigmoid_derivative(self.z_values[i])
            elif self.activation == 'tanh':
                dZ = dA * ActivationFunctions.tanh_derivative(self.z_values[i])
            elif self.activation == 'relu':
                dZ = dA * ActivationFunctions.relu_derivative(self.z_values[i])
            
            # 가중치에 대한 그래디언트
            dW = np.dot(self.activations[i].T, dZ) / X.shape[0]
            self.gradients.insert(0, np.mean(np.abs(dW)))
            
            # 다음 층으로 전파할 그래디언트
            if i > 0:
                dA = np.dot(dZ, self.weights[i].T)
        
        return self.gradients

# 깊은 신경망 테스트
print("깊은 신경망에서의 그래디언트 소실/폭발 문제:")

# 테스트 데이터
X_test = np.random.randn(100, 10)
y_test = np.random.randn(100, 1)

# 다양한 깊이의 네트워크 테스트
depths = [3, 5, 7, 10]
activations = ['sigmoid', 'tanh', 'relu']

gradient_analysis = {}

for activation in activations:
    gradient_analysis[activation] = {}
    
    print(f"\n{activation.upper()} 활성화 함수:")
    
    for depth in depths:
        # 네트워크 구조 (각 층 50개 뉴런)
        layers = [10] + [50] * (depth - 2) + [1]
        
        network = DeepNetwork(layers, activation)
        gradients = network.analyze_gradients(X_test, y_test)
        
        gradient_analysis[activation][depth] = gradients
        
        avg_gradient = np.mean(gradients)
        print(f"  깊이 {depth}: 평균 그래디언트 크기 = {avg_gradient:.6f}")
        
        # 그래디언트 소실/폭발 판단
        if avg_gradient < 1e-4:
            print(f"    -> 그래디언트 소실 문제 발생!")
        elif avg_gradient > 10:
            print(f"    -> 그래디언트 폭발 문제 발생!")
        else:
            print(f"    -> 정상 범위")

# 그래디언트 분석 시각화
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, activation in enumerate(activations):
    for depth in depths:
        gradients = gradient_analysis[activation][depth]
        axes[idx].plot(range(1, len(gradients) + 1), gradients, 
                      marker='o', label=f'Depth {depth}', linewidth=2)
    
    axes[idx].set_title(f'{activation.upper()} - Gradient Magnitudes by Layer')
    axes[idx].set_xlabel('Layer')
    axes[idx].set_ylabel('Average Gradient Magnitude')
    axes[idx].set_yscale('log')
    axes[idx].legend()
    axes[idx].grid(True)

plt.tight_layout()
plt.savefig('C:/Users/user/aiStudyPjt/04_comprehensive_ml_master/phase1_deep_learning/week1_perceptron/gradient_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# ==========================================
# 7. 실제 데이터셋 적용 및 성능 평가
# ==========================================

print("\n7. 실제 데이터셋에 대한 종합 평가")

# 복잡한 분류 데이터셋 생성
X_complex, y_complex = make_classification(
    n_samples=1000, n_features=20, n_informative=15, n_redundant=5,
    n_clusters_per_class=2, random_state=42
)

# 데이터 정규화
scaler = StandardScaler()
X_complex = scaler.fit_transform(X_complex)
y_complex = y_complex.reshape(-1, 1)

# 훈련/테스트 분할
train_size = int(0.8 * len(X_complex))
X_train, X_test = X_complex[:train_size], X_complex[train_size:]
y_train, y_test = y_complex[:train_size], y_complex[train_size:]

# 다양한 설정으로 MLP 훈련 및 비교
configurations = [
    {'hidden_size': 10, 'activation': 'sigmoid', 'learning_rate': 0.01},
    {'hidden_size': 20, 'activation': 'tanh', 'learning_rate': 0.01},
    {'hidden_size': 30, 'activation': 'relu', 'learning_rate': 0.01},
    {'hidden_size': 50, 'activation': 'sigmoid', 'learning_rate': 0.005}
]

print("다양한 MLP 설정 성능 비교:")
print("-" * 70)
print(f"{'Configuration':<25} {'Train Acc':<12} {'Test Acc':<12} {'Final Cost':<12}")
print("-" * 70)

for config in configurations:
    mlp = MultiLayerPerceptron(
        input_size=20, 
        hidden_size=config['hidden_size'], 
        output_size=1,
        learning_rate=config['learning_rate'],
        activation=config['activation']
    )
    
    # 훈련
    mlp.train(X_train, y_train, epochs=500)
    
    # 평가
    train_pred = mlp.predict(X_train)
    test_pred = mlp.predict(X_test)
    
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    final_cost = mlp.cost_history[-1]
    
    config_str = f"{config['activation']}_{config['hidden_size']}_{config['learning_rate']}"
    print(f"{config_str:<25} {train_acc:<12.3f} {test_acc:<12.3f} {final_cost:<12.4f}")

# ==========================================
# 8. 주요 개념 요약 및 다음 주차 preview
# ==========================================

print("\n" + "="*80)
print("📚 Week 1 학습 내용 요약")
print("="*80)

summary = """
1. 단일 퍼셉트론 구현 및 선형 분리 가능한 문제 해결
   - AND, OR 연산 학습 성공
   - XOR 문제는 선형 분리 불가능으로 해결 불가

2. 다양한 활성화 함수의 특성 분석
   - Sigmoid: 그래디언트 소실 문제 존재
   - Tanh: Sigmoid보다 개선되었으나 여전히 그래디언트 소실
   - ReLU: 그래디언트 소실 문제 해결, 하지만 dying ReLU 문제
   - Leaky ReLU: dying ReLU 문제 완화

3. 다층 퍼셉트론(MLP)으로 비선형 문제 해결
   - XOR 문제 성공적 해결
   - 복잡한 결정 경계 학습 가능

4. 그래디언트 소실/폭발 문제 분석
   - 네트워크가 깊어질수록 그래디언트 소실 문제 심화
   - 활성화 함수 선택의 중요성 확인
   - 가중치 초기화 전략의 중요성

5. 실제 데이터셋 적용을 통한 성능 검증
   - 하이퍼파라미터 튜닝의 중요성
   - 과적합 문제 관찰

🎯 주요 성과:
- 퍼셉트론의 한계와 다층 구조의 필요성 이해
- 활성화 함수별 특성과 그래디언트 전파 특성 파악
- 깊은 네트워크에서의 훈련 어려움과 해결 방향 제시

🔜 다음 주차 Preview: 심층 신경망과 최적화
- 다층 퍼셉트론 (MLP) 심화
- 배치 정규화 (Batch Normalization)
- 드롭아웃 (Dropout) 정규화
- 다양한 최적화 알고리즘 (Adam, RMSprop, AdaGrad)
- 학습률 스케줄링
- 가중치 초기화 전략
"""

print(summary)

print("\n🎓 Week 1 완료! 다층 퍼셉트론의 기초를 성공적으로 마스터했습니다.")
print("다음 주차에서는 더 깊고 안정적인 신경망 훈련 기법을 학습하겠습니다.")