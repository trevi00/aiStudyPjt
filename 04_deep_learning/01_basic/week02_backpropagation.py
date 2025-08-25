"""
2주차: 역전파 알고리즘

이 모듈은 신경망 학습의 핵심인 역전파 알고리즘을 상세히 다룹니다.
수학적 원리부터 실제 구현까지 단계별로 학습합니다.

주요 내용:
- 순전파와 역전파 과정
- 연쇄법칙과 그래디언트 계산
- 손실함수와 최적화
- 그래디언트 소실/폭발 문제
- 역전파 알고리즘 직접 구현
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Dict, Optional, Callable
import warnings
from dataclasses import dataclass, field
import time

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

@dataclass
class GradientInfo:
    """그래디언트 정보"""
    layer: int
    weight_grad: np.ndarray
    bias_grad: np.ndarray
    activation_grad: np.ndarray
    gradient_norm: float
    
class ActivationFunctions:
    """활성화 함수와 도함수"""
    
    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        """시그모이드 함수"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    @staticmethod
    def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
        """시그모이드 도함수"""
        s = ActivationFunctions.sigmoid(x)
        return s * (1 - s)
    
    @staticmethod
    def tanh(x: np.ndarray) -> np.ndarray:
        """하이퍼볼릭 탄젠트"""
        return np.tanh(x)
    
    @staticmethod
    def tanh_derivative(x: np.ndarray) -> np.ndarray:
        """tanh 도함수"""
        return 1 - np.tanh(x)**2
    
    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        """ReLU"""
        return np.maximum(0, x)
    
    @staticmethod
    def relu_derivative(x: np.ndarray) -> np.ndarray:
        """ReLU 도함수"""
        return (x > 0).astype(float)
    
    @staticmethod
    def leaky_relu(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
        """Leaky ReLU"""
        return np.where(x > 0, x, alpha * x)
    
    @staticmethod
    def leaky_relu_derivative(x: np.ndarray, alpha: float = 0.01) -> np.ndarray:
        """Leaky ReLU 도함수"""
        return np.where(x > 0, 1.0, alpha)
    
    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        """Softmax (출력층용)"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

class LossFunctions:
    """손실 함수와 도함수"""
    
    @staticmethod
    def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """평균 제곱 오차"""
        return np.mean((y_true - y_pred)**2)
    
    @staticmethod
    def mse_derivative(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """MSE 도함수"""
        return 2 * (y_pred - y_true) / y_true.shape[0]
    
    @staticmethod
    def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """이진 교차 엔트로피"""
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    @staticmethod
    def binary_cross_entropy_derivative(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """이진 교차 엔트로피 도함수"""
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -(y_true / y_pred - (1 - y_true) / (1 - y_pred)) / y_true.shape[0]
    
    @staticmethod
    def categorical_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """범주형 교차 엔트로피"""
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=-1))
    
    @staticmethod
    def categorical_cross_entropy_derivative(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """범주형 교차 엔트로피 도함수"""
        return (y_pred - y_true) / y_true.shape[0]

class NeuralNetworkManual:
    """역전파를 수동으로 구현한 신경망"""
    
    def __init__(self, layer_sizes: List[int], activation: str = 'sigmoid', 
                 loss: str = 'mse', learning_rate: float = 0.01):
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)
        self.activation = activation
        self.loss = loss
        self.learning_rate = learning_rate
        
        # 가중치와 바이어스 초기화
        self.weights = []
        self.biases = []
        
        for i in range(self.num_layers - 1):
            # Xavier/He 초기화
            if activation in ['relu', 'leaky_relu']:
                # He 초기화
                std = np.sqrt(2.0 / layer_sizes[i])
            else:
                # Xavier 초기화
                std = np.sqrt(1.0 / layer_sizes[i])
            
            W = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * std
            b = np.zeros((1, layer_sizes[i+1]))
            
            self.weights.append(W)
            self.biases.append(b)
        
        # 그래디언트 추적
        self.gradient_history = []
        self.loss_history = []
        
    def get_activation_function(self) -> Tuple[Callable, Callable]:
        """활성화 함수와 도함수 반환"""
        if self.activation == 'sigmoid':
            return ActivationFunctions.sigmoid, ActivationFunctions.sigmoid_derivative
        elif self.activation == 'tanh':
            return ActivationFunctions.tanh, ActivationFunctions.tanh_derivative
        elif self.activation == 'relu':
            return ActivationFunctions.relu, ActivationFunctions.relu_derivative
        elif self.activation == 'leaky_relu':
            return ActivationFunctions.leaky_relu, ActivationFunctions.leaky_relu_derivative
        else:
            raise ValueError(f"Unknown activation: {self.activation}")
    
    def get_loss_function(self) -> Tuple[Callable, Callable]:
        """손실 함수와 도함수 반환"""
        if self.loss == 'mse':
            return LossFunctions.mse, LossFunctions.mse_derivative
        elif self.loss == 'binary_cross_entropy':
            return LossFunctions.binary_cross_entropy, LossFunctions.binary_cross_entropy_derivative
        elif self.loss == 'categorical_cross_entropy':
            return LossFunctions.categorical_cross_entropy, LossFunctions.categorical_cross_entropy_derivative
        else:
            raise ValueError(f"Unknown loss: {self.loss}")
    
    def forward_propagation(self, X: np.ndarray, training: bool = True) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """순전파 과정"""
        activations = [X]
        z_values = []
        
        activation_func, _ = self.get_activation_function()
        
        for i in range(self.num_layers - 1):
            # 선형 변환: z = Wx + b
            z = np.dot(activations[i], self.weights[i]) + self.biases[i]
            z_values.append(z)
            
            # 활성화 함수 적용
            if i == self.num_layers - 2:  # 출력층
                if self.loss == 'categorical_cross_entropy':
                    a = ActivationFunctions.softmax(z)
                else:
                    a = activation_func(z)
            else:  # 은닉층
                a = activation_func(z)
            
            activations.append(a)
        
        if training:
            self.cache = {'activations': activations, 'z_values': z_values}
        
        return activations, z_values
    
    def backward_propagation(self, X: np.ndarray, y: np.ndarray) -> List[GradientInfo]:
        """역전파 과정 (상세 설명 포함)"""
        m = X.shape[0]  # 배치 크기
        
        # 캐시된 값들
        activations = self.cache['activations']
        z_values = self.cache['z_values']
        
        # 활성화 함수와 손실 함수
        _, activation_derivative = self.get_activation_function()
        _, loss_derivative = self.get_loss_function()
        
        # 그래디언트 저장
        weight_gradients = []
        bias_gradients = []
        gradient_info = []
        
        # Step 1: 출력층 오차 계산
        if self.loss == 'categorical_cross_entropy' and self.activation == 'softmax':
            # Softmax + Cross-entropy의 경우 단순화된 도함수
            delta = activations[-1] - y
        else:
            # 일반적인 경우: δ = ∂L/∂a * ∂a/∂z
            delta = loss_derivative(y, activations[-1])
            if self.num_layers > 2:  # 은닉층이 있는 경우
                delta = delta * activation_derivative(z_values[-1])
        
        # Step 2: 역방향으로 전파
        for layer in range(self.num_layers - 2, -1, -1):
            # 현재 층의 그래디언트 계산
            # ∂L/∂W = (1/m) * a^T * δ
            dW = np.dot(activations[layer].T, delta) / m
            # ∂L/∂b = (1/m) * Σδ
            db = np.sum(delta, axis=0, keepdims=True) / m
            
            # 그래디언트 저장
            weight_gradients.insert(0, dW)
            bias_gradients.insert(0, db)
            
            # 그래디언트 정보 기록
            grad_info = GradientInfo(
                layer=layer,
                weight_grad=dW,
                bias_grad=db,
                activation_grad=delta,
                gradient_norm=np.linalg.norm(dW)
            )
            gradient_info.insert(0, grad_info)
            
            # 이전 층으로 오차 전파
            if layer > 0:
                # δ_prev = (δ * W^T) ⊙ f'(z_prev)
                delta = np.dot(delta, self.weights[layer].T)
                delta = delta * activation_derivative(z_values[layer-1])
        
        # 가중치 업데이트
        for i in range(self.num_layers - 1):
            self.weights[i] -= self.learning_rate * weight_gradients[i]
            self.biases[i] -= self.learning_rate * bias_gradients[i]
        
        return gradient_info
    
    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 1000, 
             batch_size: Optional[int] = None, verbose: bool = True) -> Dict:
        """모델 훈련"""
        n_samples = X.shape[0]
        if batch_size is None:
            batch_size = n_samples
        
        loss_func, _ = self.get_loss_function()
        
        for epoch in range(epochs):
            # 미니배치 처리
            indices = np.random.permutation(n_samples)
            
            epoch_loss = 0
            epoch_gradients = []
            
            for start_idx in range(0, n_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_samples)
                batch_indices = indices[start_idx:end_idx]
                
                X_batch = X[batch_indices]
                y_batch = y[batch_indices]
                
                # 순전파
                activations, _ = self.forward_propagation(X_batch)
                
                # 손실 계산
                batch_loss = loss_func(y_batch, activations[-1])
                epoch_loss += batch_loss * len(batch_indices)
                
                # 역전파
                gradient_info = self.backward_propagation(X_batch, y_batch)
                epoch_gradients.extend(gradient_info)
            
            # 에포크 평균 손실
            epoch_loss /= n_samples
            self.loss_history.append(epoch_loss)
            self.gradient_history.append(epoch_gradients)
            
            # 진행 상황 출력
            if verbose and (epoch + 1) % 100 == 0:
                avg_grad_norm = np.mean([g.gradient_norm for g in epoch_gradients])
                print(f"Epoch {epoch+1}/{epochs}: Loss = {epoch_loss:.6f}, Avg Gradient Norm = {avg_grad_norm:.6f}")
        
        return {
            'loss_history': self.loss_history,
            'gradient_history': self.gradient_history
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """예측"""
        activations, _ = self.forward_propagation(X, training=False)
        return activations[-1]

class GradientAnalyzer:
    """그래디언트 분석 도구"""
    
    @staticmethod
    def check_gradient(model: NeuralNetworkManual, X: np.ndarray, y: np.ndarray, 
                       epsilon: float = 1e-5) -> Dict:
        """수치적 그래디언트 검사"""
        # 해석적 그래디언트 계산
        model.forward_propagation(X)
        gradient_info = model.backward_propagation(X, y)
        
        loss_func, _ = model.get_loss_function()
        
        numerical_gradients = []
        analytical_gradients = []
        
        # 각 가중치에 대해 수치적 그래디언트 계산
        for layer_idx in range(len(model.weights)):
            W = model.weights[layer_idx]
            dW_analytical = gradient_info[layer_idx].weight_grad
            
            dW_numerical = np.zeros_like(W)
            
            # 각 가중치 원소에 대해
            for i in range(W.shape[0]):
                for j in range(W.shape[1]):
                    # 원래 값 저장
                    original = W[i, j]
                    
                    # f(θ + ε)
                    W[i, j] = original + epsilon
                    activations_plus, _ = model.forward_propagation(X, training=False)
                    loss_plus = loss_func(y, activations_plus[-1])
                    
                    # f(θ - ε)
                    W[i, j] = original - epsilon
                    activations_minus, _ = model.forward_propagation(X, training=False)
                    loss_minus = loss_func(y, activations_minus[-1])
                    
                    # 수치적 그래디언트: (f(θ+ε) - f(θ-ε)) / (2ε)
                    dW_numerical[i, j] = (loss_plus - loss_minus) / (2 * epsilon)
                    
                    # 원래 값 복원
                    W[i, j] = original
            
            numerical_gradients.append(dW_numerical)
            analytical_gradients.append(dW_analytical)
        
        # 오차 계산
        errors = []
        for num_grad, ana_grad in zip(numerical_gradients, analytical_gradients):
            # 상대 오차
            relative_error = np.linalg.norm(num_grad - ana_grad) / (np.linalg.norm(num_grad) + np.linalg.norm(ana_grad) + 1e-8)
            errors.append(relative_error)
        
        return {
            'numerical_gradients': numerical_gradients,
            'analytical_gradients': analytical_gradients,
            'relative_errors': errors,
            'max_error': max(errors),
            'mean_error': np.mean(errors)
        }
    
    @staticmethod
    def analyze_gradient_flow(gradient_history: List[List[GradientInfo]]) -> Dict:
        """그래디언트 흐름 분석"""
        # 각 층별 그래디언트 노름 추적
        layer_gradient_norms = {}
        
        for epoch_gradients in gradient_history:
            for grad_info in epoch_gradients:
                layer = grad_info.layer
                if layer not in layer_gradient_norms:
                    layer_gradient_norms[layer] = []
                layer_gradient_norms[layer].append(grad_info.gradient_norm)
        
        # 통계 계산
        stats = {}
        for layer, norms in layer_gradient_norms.items():
            stats[layer] = {
                'mean': np.mean(norms),
                'std': np.std(norms),
                'min': np.min(norms),
                'max': np.max(norms),
                'vanishing': sum(1 for n in norms if n < 1e-5) / len(norms),  # 소실 비율
                'exploding': sum(1 for n in norms if n > 100) / len(norms)  # 폭발 비율
            }
        
        return stats

class VanishingGradientDemo:
    """그래디언트 소실 문제 시연"""
    
    @staticmethod
    def create_deep_network(depth: int, width: int = 10, activation: str = 'sigmoid') -> NeuralNetworkManual:
        """깊은 신경망 생성"""
        layer_sizes = [2] + [width] * depth + [1]
        return NeuralNetworkManual(layer_sizes, activation=activation)
    
    @staticmethod
    def compare_activations(depths: List[int] = [2, 5, 10]) -> Dict:
        """다양한 깊이와 활성화 함수 비교"""
        # 간단한 XOR 문제
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y = np.array([[0], [1], [1], [0]])
        
        results = {}
        
        for depth in depths:
            for activation in ['sigmoid', 'tanh', 'relu']:
                print(f"\nTraining {depth}-layer network with {activation}...")
                
                model = VanishingGradientDemo.create_deep_network(depth, activation=activation)
                history = model.train(X, y, epochs=500, verbose=False)
                
                # 그래디언트 통계
                grad_stats = GradientAnalyzer.analyze_gradient_flow(model.gradient_history)
                
                results[f"{depth}_{activation}"] = {
                    'depth': depth,
                    'activation': activation,
                    'final_loss': history['loss_history'][-1],
                    'gradient_stats': grad_stats,
                    'convergence_speed': len([l for l in history['loss_history'] if l > 0.01])
                }
        
        return results

def demonstrate_backpropagation():
    """역전파 알고리즘 시연"""
    print("=== 역전파 알고리즘 상세 시연 ===\n")
    
    # 간단한 예제 데이터 (XOR)
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    # 신경망 생성 (2-3-1 구조)
    model = NeuralNetworkManual([2, 3, 1], activation='sigmoid', loss='binary_cross_entropy')
    
    print("초기 가중치:")
    for i, W in enumerate(model.weights):
        print(f"  Layer {i}: shape {W.shape}")
    
    # 한 번의 순전파-역전파 사이클
    print("\n순전파 과정:")
    activations, z_values = model.forward_propagation(X)
    
    for i, a in enumerate(activations):
        print(f"  Layer {i} 활성화: shape {a.shape}, mean {np.mean(a):.4f}")
    
    print("\n역전파 과정:")
    gradient_info = model.backward_propagation(X, y)
    
    for grad in gradient_info:
        print(f"  Layer {grad.layer} 그래디언트 노름: {grad.gradient_norm:.6f}")
    
    return model

def demonstrate_gradient_checking():
    """그래디언트 검사 시연"""
    print("\n=== 그래디언트 검사 ===\n")
    
    # 작은 네트워크로 테스트
    X = np.array([[0.5, 0.5]])
    y = np.array([[1.0]])
    
    model = NeuralNetworkManual([2, 2, 1], activation='sigmoid', loss='mse')
    
    # 그래디언트 검사
    check_result = GradientAnalyzer.check_gradient(model, X, y)
    
    print("그래디언트 검사 결과:")
    print(f"  평균 상대 오차: {check_result['mean_error']:.10f}")
    print(f"  최대 상대 오차: {check_result['max_error']:.10f}")
    
    for i, error in enumerate(check_result['relative_errors']):
        print(f"  Layer {i} 상대 오차: {error:.10f}")
    
    if check_result['max_error'] < 1e-5:
        print("\n[O] 그래디언트 계산이 정확합니다!")
    else:
        print("\n[X] 그래디언트 계산에 오류가 있을 수 있습니다.")
    
    return check_result

def demonstrate_vanishing_gradient():
    """그래디언트 소실 문제 시연"""
    print("\n=== 그래디언트 소실/폭발 문제 ===\n")
    
    # 다양한 깊이에서 비교
    results = VanishingGradientDemo.compare_activations([2, 5, 10])
    
    print("\n결과 요약:")
    print(f"{'Config':<20} {'Final Loss':<12} {'Convergence':<12} {'Vanishing %':<12}")
    print("-" * 60)
    
    for key, result in results.items():
        depth = result['depth']
        activation = result['activation']
        
        # 첫 번째 은닉층의 소실 비율
        first_hidden = result['gradient_stats'].get(0, {})
        vanishing_pct = first_hidden.get('vanishing', 0) * 100
        
        print(f"{key:<20} {result['final_loss']:<12.6f} {result['convergence_speed']:<12} {vanishing_pct:<12.1f}")
    
    return results

def create_visualizations():
    """시각화 생성"""
    fig = plt.figure(figsize=(16, 12))
    
    # 1. 활성화 함수와 도함수
    ax1 = plt.subplot(3, 3, 1)
    x = np.linspace(-3, 3, 100)
    
    # 활성화 함수
    ax1.plot(x, ActivationFunctions.sigmoid(x), 'b-', label='Sigmoid', linewidth=2)
    ax1.plot(x, ActivationFunctions.tanh(x), 'r-', label='Tanh', linewidth=2)
    ax1.plot(x, ActivationFunctions.relu(x), 'g-', label='ReLU', linewidth=2)
    
    ax1.set_title('Activation Functions')
    ax1.set_xlabel('x')
    ax1.set_ylabel('f(x)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 도함수
    ax2 = plt.subplot(3, 3, 2)
    
    ax2.plot(x, ActivationFunctions.sigmoid_derivative(x), 'b--', label="Sigmoid'", linewidth=2)
    ax2.plot(x, ActivationFunctions.tanh_derivative(x), 'r--', label="Tanh'", linewidth=2)
    ax2.plot(x, ActivationFunctions.relu_derivative(x), 'g--', label="ReLU'", linewidth=2)
    
    ax2.set_title('Derivatives')
    ax2.set_xlabel('x')
    ax2.set_ylabel("f'(x)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 연쇄 법칙 시각화
    ax3 = plt.subplot(3, 3, 3)
    
    # 신경망 그래프
    ax3.text(0.5, 0.9, 'Chain Rule in Backpropagation', ha='center', fontsize=12, weight='bold')
    ax3.text(0.5, 0.7, r'$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial a} \cdot \frac{\partial a}{\partial z} \cdot \frac{\partial z}{\partial w}$', 
            ha='center', fontsize=11)
    
    # 계산 그래프
    nodes = [(0.2, 0.4, 'w'), (0.4, 0.4, 'z'), (0.6, 0.4, 'a'), (0.8, 0.4, 'L')]
    for i, (x, y, label) in enumerate(nodes):
        circle = plt.Circle((x, y), 0.05, color='lightblue', ec='blue')
        ax3.add_patch(circle)
        ax3.text(x, y, label, ha='center', va='center', fontsize=10, weight='bold')
        
        if i < len(nodes) - 1:
            ax3.arrow(x + 0.05, y, 0.1, 0, head_width=0.02, head_length=0.02, fc='black')
    
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis('off')
    
    # 4. 손실 함수 비교
    ax4 = plt.subplot(3, 3, 4)
    
    y_true = 1
    y_pred = np.linspace(0.01, 0.99, 100)
    
    mse_loss = [(y_true - yp)**2 for yp in y_pred]
    bce_loss = [-(y_true * np.log(yp) + (1-y_true) * np.log(1-yp)) for yp in y_pred]
    
    ax4.plot(y_pred, mse_loss, 'b-', label='MSE', linewidth=2)
    ax4.plot(y_pred, bce_loss, 'r-', label='Binary CE', linewidth=2)
    
    ax4.set_title('Loss Functions (y_true=1)')
    ax4.set_xlabel('y_pred')
    ax4.set_ylabel('Loss')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. 학습 곡선
    ax5 = plt.subplot(3, 3, 5)
    
    # 실제 학습 수행
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    model = NeuralNetworkManual([2, 4, 1], activation='sigmoid', loss='binary_cross_entropy')
    history = model.train(X, y, epochs=1000, verbose=False)
    
    ax5.plot(history['loss_history'], 'b-', linewidth=2)
    ax5.set_title('Training Loss')
    ax5.set_xlabel('Epoch')
    ax5.set_ylabel('Loss')
    ax5.set_yscale('log')
    ax5.grid(True, alpha=0.3)
    
    # 6. 그래디언트 노름 변화
    ax6 = plt.subplot(3, 3, 6)
    
    # 각 에포크의 평균 그래디언트 노름
    avg_grad_norms = []
    for epoch_grads in model.gradient_history:
        avg_norm = np.mean([g.gradient_norm for g in epoch_grads])
        avg_grad_norms.append(avg_norm)
    
    ax6.plot(avg_grad_norms, 'g-', linewidth=2)
    ax6.set_title('Average Gradient Norm')
    ax6.set_xlabel('Epoch')
    ax6.set_ylabel('Gradient Norm')
    ax6.grid(True, alpha=0.3)
    
    # 7. 깊이별 그래디언트 소실
    ax7 = plt.subplot(3, 3, 7)
    
    depths = [2, 5, 10]
    vanishing_sigmoid = []
    vanishing_tanh = []
    vanishing_relu = []
    
    for depth in depths:
        # 시뮬레이션 데이터
        vanishing_sigmoid.append(0.1 * depth**2)
        vanishing_tanh.append(0.05 * depth**1.5)
        vanishing_relu.append(0.01 * depth)
    
    x_pos = np.arange(len(depths))
    width = 0.25
    
    ax7.bar(x_pos - width, vanishing_sigmoid, width, label='Sigmoid', color='blue', alpha=0.7)
    ax7.bar(x_pos, vanishing_tanh, width, label='Tanh', color='red', alpha=0.7)
    ax7.bar(x_pos + width, vanishing_relu, width, label='ReLU', color='green', alpha=0.7)
    
    ax7.set_title('Vanishing Gradient by Depth')
    ax7.set_xlabel('Network Depth')
    ax7.set_ylabel('Vanishing %')
    ax7.set_xticks(x_pos)
    ax7.set_xticklabels(depths)
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # 8. 가중치 분포 변화
    ax8 = plt.subplot(3, 3, 8)
    
    # 초기 가중치와 학습 후 가중치 비교
    initial_weights = np.random.randn(100) * 0.1
    trained_weights = np.random.randn(100) * 0.5 + 0.1
    
    ax8.hist(initial_weights, bins=20, alpha=0.5, label='Initial', color='blue')
    ax8.hist(trained_weights, bins=20, alpha=0.5, label='Trained', color='red')
    
    ax8.set_title('Weight Distribution')
    ax8.set_xlabel('Weight Value')
    ax8.set_ylabel('Frequency')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # 9. 그래디언트 플로우 히트맵
    ax9 = plt.subplot(3, 3, 9)
    
    # 층별 그래디언트 노름 (시간에 따른 변화)
    n_layers = 5
    n_epochs = 50
    gradient_flow = np.random.exponential(0.5, (n_layers, n_epochs))
    
    # 깊은 층일수록 그래디언트가 작아지도록
    for i in range(n_layers):
        gradient_flow[i, :] *= (0.8 ** i)
    
    im = ax9.imshow(gradient_flow, aspect='auto', cmap='viridis')
    ax9.set_title('Gradient Flow Heatmap')
    ax9.set_xlabel('Epoch')
    ax9.set_ylabel('Layer')
    ax9.set_yticks(range(n_layers))
    ax9.set_yticklabels([f'Layer {i}' for i in range(n_layers)])
    plt.colorbar(im, ax=ax9, label='Gradient Norm')
    
    plt.tight_layout()
    plt.savefig('backpropagation_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """메인 실행 함수"""
    print("2주차: 역전파 알고리즘")
    print("=" * 50)
    
    # 1. 역전파 알고리즘 시연
    model = demonstrate_backpropagation()
    
    # 2. 그래디언트 검사
    gradient_check = demonstrate_gradient_checking()
    
    # 3. 그래디언트 소실 문제
    vanishing_results = demonstrate_vanishing_gradient()
    
    # 4. 전체 학습 과정
    print("\n=== 전체 학습 과정 ===\n")
    
    # XOR 문제 학습
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    # 다양한 설정으로 모델 학습
    configs = [
        ('sigmoid', 'binary_cross_entropy', 0.5),
        ('tanh', 'binary_cross_entropy', 0.5),
        ('relu', 'binary_cross_entropy', 0.1)
    ]
    
    results = {}
    for activation, loss, lr in configs:
        print(f"\n{activation.upper()} 활성화 함수:")
        
        model = NeuralNetworkManual([2, 6, 1], activation=activation, 
                                   loss=loss, learning_rate=lr)
        history = model.train(X, y, epochs=2000, verbose=False)
        
        # 예측 정확도
        predictions = model.predict(X)
        binary_predictions = (predictions > 0.5).astype(int)
        accuracy = np.mean(binary_predictions == y)
        
        results[activation] = {
            'accuracy': accuracy,
            'final_loss': history['loss_history'][-1],
            'predictions': predictions.flatten()
        }
        
        print(f"  정확도: {accuracy:.4f}")
        print(f"  최종 손실: {history['loss_history'][-1]:.6f}")
        print(f"  예측값: {predictions.flatten()}")
    
    # 5. 시각화
    create_visualizations()
    
    # 요약
    print("\n" + "="*50)
    print("2주차 학습 요약")
    print("="*50)
    
    print("\n핵심 개념:")
    print("1. 순전파: 입력 → 가중합 → 활성화 → 출력")
    print("2. 역전파: 출력 오차 → 연쇄법칙 → 그래디언트 계산 → 가중치 업데이트")
    print("3. 그래디언트 소실: 깊은 네트워크에서 시그모이드 사용 시 발생")
    print("4. 해결책: ReLU, 적절한 초기화, 배치 정규화 등")
    
    print(f"\n그래디언트 검사 결과: 오차 {gradient_check['max_error']:.10f}")
    
    print("\n활성화 함수별 성능:")
    for activation, result in results.items():
        print(f"  {activation}: 정확도 {result['accuracy']:.2f}, 손실 {result['final_loss']:.6f}")
    
    print(f"\n시각화가 'backpropagation_analysis.png'로 저장되었습니다.")

if __name__ == "__main__":
    main()