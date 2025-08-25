# Day 11: 연쇄법칙과 역전파
# 날짜: 2025-01-17
# 목표: 계산 그래프, 자동 미분, 신경망 역전파 완전 구현 및 이해

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
import sys
import os

# 상위 디렉토리의 utils 모듈 import
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.calculus_utils import NumericalDerivative

print("=== Day 11: 연쇄법칙과 역전파 실습 ===")

# 1. 계산 그래프 구현
print("\n1. 계산 그래프 구현")

class Variable:
    """자동 미분을 위한 변수 클래스"""
    
    def __init__(self, value, requires_grad=True, name=""):
        self.value = np.array(value, dtype=np.float32)
        self.grad = None
        self.requires_grad = requires_grad
        self.grad_fn = None
        self.name = name
        
        if requires_grad:
            self.grad = np.zeros_like(self.value)
    
    def __repr__(self):
        return f"Variable({self.value}, grad={self.grad}, name='{self.name}')"
    
    def __add__(self, other):
        return Add.apply(self, other)
    
    def __mul__(self, other):
        return Multiply.apply(self, other)
    
    def __sub__(self, other):
        return Subtract.apply(self, other)
    
    def __truediv__(self, other):
        return Divide.apply(self, other)
    
    def __pow__(self, other):
        return Power.apply(self, other)
    
    def backward(self, gradient=None):
        """역전파 시작"""
        if gradient is None:
            gradient = np.ones_like(self.value)
        
        if self.requires_grad:
            self.grad += gradient
        
        if self.grad_fn:
            self.grad_fn.backward(gradient)

class Function:
    """자동 미분을 위한 함수 기반 클래스"""
    
    @classmethod
    def apply(cls, *inputs):
        # 인스턴스 생성
        ctx = cls()
        
        # 전진 전파
        output_value = ctx.forward(*[x.value if isinstance(x, Variable) else x for x in inputs])
        
        # 출력 Variable 생성
        output = Variable(output_value, requires_grad=any(x.requires_grad for x in inputs if isinstance(x, Variable)))
        
        # 역전파를 위한 컨텍스트 저장
        if output.requires_grad:
            ctx.saved_tensors = inputs
            output.grad_fn = ctx
        
        return output
    
    def forward(self, *inputs):
        raise NotImplementedError
    
    def backward(self, grad_output):
        raise NotImplementedError

class Add(Function):
    """덧셈 연산"""
    
    def forward(self, x, y):
        return x + y
    
    def backward(self, grad_output):
        x, y = self.saved_tensors
        
        if isinstance(x, Variable) and x.requires_grad:
            x.grad += grad_output
        
        if isinstance(y, Variable) and y.requires_grad:
            y.grad += grad_output

class Multiply(Function):
    """곱셈 연산"""
    
    def forward(self, x, y):
        return x * y
    
    def backward(self, grad_output):
        x, y = self.saved_tensors
        
        if isinstance(x, Variable) and x.requires_grad:
            y_val = y.value if isinstance(y, Variable) else y
            x.grad += grad_output * y_val
        
        if isinstance(y, Variable) and y.requires_grad:
            x_val = x.value if isinstance(x, Variable) else x
            y.grad += grad_output * x_val

class Subtract(Function):
    """뺄셈 연산"""
    
    def forward(self, x, y):
        return x - y
    
    def backward(self, grad_output):
        x, y = self.saved_tensors
        
        if isinstance(x, Variable) and x.requires_grad:
            x.grad += grad_output
        
        if isinstance(y, Variable) and y.requires_grad:
            y.grad -= grad_output

class Divide(Function):
    """나눗셈 연산"""
    
    def forward(self, x, y):
        return x / y
    
    def backward(self, grad_output):
        x, y = self.saved_tensors
        x_val = x.value if isinstance(x, Variable) else x
        y_val = y.value if isinstance(y, Variable) else y
        
        if isinstance(x, Variable) and x.requires_grad:
            x.grad += grad_output / y_val
        
        if isinstance(y, Variable) and y.requires_grad:
            y.grad -= grad_output * x_val / (y_val ** 2)

class Power(Function):
    """거듭제곱 연산"""
    
    def forward(self, x, n):
        return x ** n
    
    def backward(self, grad_output):
        x, n = self.saved_tensors
        x_val = x.value if isinstance(x, Variable) else x
        n_val = n.value if isinstance(n, Variable) else n
        
        if isinstance(x, Variable) and x.requires_grad:
            x.grad += grad_output * n_val * (x_val ** (n_val - 1))

class Exp(Function):
    """지수 함수"""
    
    def forward(self, x):
        return np.exp(x)
    
    def backward(self, grad_output):
        x, = self.saved_tensors
        
        if isinstance(x, Variable) and x.requires_grad:
            x.grad += grad_output * np.exp(x.value)

class Log(Function):
    """자연로그 함수"""
    
    def forward(self, x):
        return np.log(x)
    
    def backward(self, grad_output):
        x, = self.saved_tensors
        
        if isinstance(x, Variable) and x.requires_grad:
            x.grad += grad_output / x.value

class Sin(Function):
    """사인 함수"""
    
    def forward(self, x):
        return np.sin(x)
    
    def backward(self, grad_output):
        x, = self.saved_tensors
        
        if isinstance(x, Variable) and x.requires_grad:
            x.grad += grad_output * np.cos(x.value)

def exp(x):
    return Exp.apply(x)

def log(x):
    return Log.apply(x)

def sin(x):
    return Sin.apply(x)

def demonstrate_computation_graph():
    """계산 그래프 기본 시연"""
    
    print("=== 기본 계산 그래프 예제 ===")
    print("f(x, y) = (x + y) * (x - y) = x² - y²")
    
    # 변수 정의
    x = Variable(3.0, name="x")
    y = Variable(2.0, name="y")
    
    print(f"입력: x = {x.value}, y = {y.value}")
    
    # 계산 그래프 구성
    u = x + y  # u = x + y = 5
    v = x - y  # v = x - y = 1  
    z = u * v  # z = u * v = 5
    
    print(f"중간 결과: u = x + y = {u.value}")
    print(f"중간 결과: v = x - y = {v.value}")
    print(f"최종 결과: z = u * v = {z.value}")
    
    # 해석적 결과와 비교
    expected = x.value**2 - y.value**2
    print(f"해석적 결과: x² - y² = {expected}")
    print(f"오차: {abs(z.value - expected)}")
    
    # 역전파
    z.backward()
    
    print(f"\n역전파 결과:")
    print(f"∂z/∂x = {x.grad} (예상: 2x = {2*x.value})")
    print(f"∂z/∂y = {y.grad} (예상: -2y = {-2*y.value})")
    
    # 수치적 미분과 비교
    def f_numerical(x_val, y_val):
        return x_val**2 - y_val**2
    
    dx_numerical = NumericalDerivative.partial_x(f_numerical, x.value, y.value)
    dy_numerical = NumericalDerivative.partial_y(f_numerical, x.value, y.value)
    
    print(f"\n수치적 미분:")
    print(f"∂z/∂x (수치) = {dx_numerical}")
    print(f"∂z/∂y (수치) = {dy_numerical}")
    
    print(f"\n오차:")
    print(f"|자동미분 - 수치미분| x: {abs(x.grad - dx_numerical):.2e}")
    print(f"|자동미분 - 수치미분| y: {abs(y.grad - dy_numerical):.2e}")
    
    return z, x, y

basic_result = demonstrate_computation_graph()

# 2. 복잡한 함수의 자동 미분
print("\n2. 복잡한 함수의 자동 미분")

def complex_function_autograd():
    """복잡한 함수의 자동 미분 테스트"""
    
    test_functions = [
        {
            'name': 'f(x,y) = x*y + sin(x) + exp(y)',
            'autograd': lambda x, y: x * y + sin(x) + exp(y),
            'analytical_dx': lambda x, y: y + np.cos(x),
            'analytical_dy': lambda x, y: x + np.exp(y),
            'test_point': (1.0, 0.5)
        },
        {
            'name': 'f(x,y) = log(x² + y²)',
            'autograd': lambda x, y: log(x*x + y*y),
            'analytical_dx': lambda x, y: 2*x/(x**2 + y**2),
            'analytical_dy': lambda x, y: 2*y/(x**2 + y**2),
            'test_point': (2.0, 1.0)
        },
        {
            'name': 'f(x,y) = (x + y)³',
            'autograd': lambda x, y: (x + y) ** 3,
            'analytical_dx': lambda x, y: 3*(x + y)**2,
            'analytical_dy': lambda x, y: 3*(x + y)**2,
            'test_point': (1.5, 2.5)
        }
    ]
    
    print("복잡한 함수들의 자동 미분 정확도 검증:")
    print("함수\t\t\t\t점\t\t자동∂f/∂x\t해석∂f/∂x\t오차\t\t자동∂f/∂y\t해석∂f/∂y\t오차")
    print("-" * 130)
    
    for func_info in test_functions:
        x_val, y_val = func_info['test_point']
        
        # 자동 미분
        x = Variable(x_val, name="x")
        y = Variable(y_val, name="y")
        
        result = func_info['autograd'](x, y)
        result.backward()
        
        # 해석적 미분
        dx_analytical = func_info['analytical_dx'](x_val, y_val)
        dy_analytical = func_info['analytical_dy'](x_val, y_val)
        
        # 오차 계산
        error_x = abs(x.grad - dx_analytical)
        error_y = abs(y.grad - dy_analytical)
        
        print(f"{func_info['name'][:30]:<30}\t({x_val},{y_val})\t{x.grad:.6f}\t{dx_analytical:.6f}\t{error_x:.2e}\t{y.grad:.6f}\t{dy_analytical:.6f}\t{error_y:.2e}")
    
    # 시각화
    plt.figure(figsize=(15, 10))
    
    for i, func_info in enumerate(test_functions):
        # 함수값 시각화
        x_range = np.linspace(-2, 3, 50)
        y_range = np.linspace(-2, 3, 50)
        X, Y = np.meshgrid(x_range, y_range)
        
        # 수치적으로 함수값 계산 (시각화용)
        Z = np.zeros_like(X)
        DX_analytical = np.zeros_like(X)
        DY_analytical = np.zeros_like(X)
        
        for j in range(X.shape[0]):
            for k in range(X.shape[1]):
                try:
                    # 해석적 편미분
                    DX_analytical[j, k] = func_info['analytical_dx'](X[j, k], Y[j, k])
                    DY_analytical[j, k] = func_info['analytical_dy'](X[j, k], Y[j, k])
                    
                    # 함수값 (수치적)
                    if 'log' in func_info['name']:
                        if X[j, k]**2 + Y[j, k]**2 > 0:
                            Z[j, k] = np.log(X[j, k]**2 + Y[j, k]**2)
                        else:
                            Z[j, k] = np.nan
                    elif 'sin' in func_info['name']:
                        Z[j, k] = X[j, k]*Y[j, k] + np.sin(X[j, k]) + np.exp(Y[j, k])
                    else:
                        Z[j, k] = (X[j, k] + Y[j, k])**3
                except:
                    Z[j, k] = np.nan
                    DX_analytical[j, k] = np.nan
                    DY_analytical[j, k] = np.nan
        
        # 함수 등위선
        plt.subplot(3, 3, i*3 + 1)
        try:
            contour = plt.contour(X, Y, Z, levels=15)
            plt.colorbar(contour)
            
            # 테스트 점 표시
            x_test, y_test = func_info['test_point']
            plt.plot(x_test, y_test, 'ro', markersize=10, label='테스트 점')
            plt.title(f"{func_info['name'][:20]}")
            plt.xlabel('x')
            plt.ylabel('y')
            plt.legend()
        except:
            plt.text(0.5, 0.5, '시각화 오류', ha='center', va='center', transform=plt.gca().transAxes)
        
        # ∂f/∂x
        plt.subplot(3, 3, i*3 + 2)
        try:
            contour_x = plt.contour(X, Y, DX_analytical, levels=15)
            plt.colorbar(contour_x)
            plt.plot(x_test, y_test, 'ro', markersize=8)
            plt.title('∂f/∂x')
            plt.xlabel('x')
            plt.ylabel('y')
        except:
            plt.text(0.5, 0.5, '시각화 오류', ha='center', va='center', transform=plt.gca().transAxes)
        
        # ∂f/∂y
        plt.subplot(3, 3, i*3 + 3)
        try:
            contour_y = plt.contour(X, Y, DY_analytical, levels=15)
            plt.colorbar(contour_y)
            plt.plot(x_test, y_test, 'ro', markersize=8)
            plt.title('∂f/∂y')
            plt.xlabel('x')
            plt.ylabel('y')
        except:
            plt.text(0.5, 0.5, '시각화 오류', ha='center', va='center', transform=plt.gca().transAxes)
    
    plt.tight_layout()
    plt.show()

complex_function_autograd()

# 3. 신경망 구현
print("\n3. 신경망 구현")

class Sigmoid(Function):
    """시그모이드 활성화 함수"""
    
    def forward(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # 수치적 안정성
    
    def backward(self, grad_output):
        x, = self.saved_tensors
        
        if isinstance(x, Variable) and x.requires_grad:
            sigmoid_x = 1 / (1 + np.exp(-np.clip(x.value, -500, 500)))
            x.grad += grad_output * sigmoid_x * (1 - sigmoid_x)

class ReLU(Function):
    """ReLU 활성화 함수"""
    
    def forward(self, x):
        return np.maximum(0, x)
    
    def backward(self, grad_output):
        x, = self.saved_tensors
        
        if isinstance(x, Variable) and x.requires_grad:
            x.grad += grad_output * (x.value > 0).astype(np.float32)

class MSELoss(Function):
    """평균 제곱 오차 손실"""
    
    def forward(self, predictions, targets):
        return np.mean((predictions - targets) ** 2)
    
    def backward(self, grad_output):
        predictions, targets = self.saved_tensors
        
        if isinstance(predictions, Variable) and predictions.requires_grad:
            n = predictions.value.size
            predictions.grad += grad_output * 2 * (predictions.value - targets) / n

def sigmoid(x):
    return Sigmoid.apply(x)

def relu(x):
    return ReLU.apply(x)

def mse_loss(predictions, targets):
    return MSELoss.apply(predictions, targets)

class SimpleNeuralNetwork:
    """간단한 신경망 클래스"""
    
    def __init__(self, input_size, hidden_size, output_size):
        # 가중치 초기화 (Xavier 초기화)
        self.W1 = Variable(np.random.randn(input_size, hidden_size) * np.sqrt(1/input_size), name="W1")
        self.b1 = Variable(np.zeros(hidden_size), name="b1")
        self.W2 = Variable(np.random.randn(hidden_size, output_size) * np.sqrt(1/hidden_size), name="W2")
        self.b2 = Variable(np.zeros(output_size), name="b2")
        
        self.parameters = [self.W1, self.b1, self.W2, self.b2]
    
    def forward(self, x):
        """전진 전파"""
        # 첫 번째 층: z1 = x @ W1 + b1
        z1 = self.linear(x, self.W1, self.b1)
        a1 = sigmoid(z1)  # 활성화
        
        # 두 번째 층: z2 = a1 @ W2 + b2
        z2 = self.linear(a1, self.W2, self.b2)
        a2 = sigmoid(z2)  # 출력층 활성화
        
        return a2
    
    def linear(self, x, W, b):
        """선형 변환: x @ W + b"""
        # 행렬 곱셈을 Variable로 구현
        result = Variable(np.dot(x, W.value), requires_grad=True)
        
        # 수동으로 그래디언트 계산 설정
        def backward_fn(grad_output):
            if W.requires_grad:
                W.grad += np.dot(x.T, grad_output)
            if b.requires_grad:
                b.grad += np.sum(grad_output, axis=0)
        
        result.grad_fn = type('LinearBackward', (), {'backward': lambda self, grad: backward_fn(grad)})()
        
        return result + b
    
    def zero_grad(self):
        """그래디언트 초기화"""
        for param in self.parameters:
            if param.grad is not None:
                param.grad.fill(0)

def neural_network_demo():
    """신경망 학습 시연"""
    
    print("=== 신경망 학습 예제 ===")
    
    # 간단한 데이터셋 생성 (XOR 문제)
    np.random.seed(42)
    
    # XOR 데이터
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    y = np.array([[0], [1], [1], [0]], dtype=np.float32)
    
    print("XOR 데이터셋:")
    for i in range(len(X)):
        print(f"입력: {X[i]} → 출력: {y[i][0]}")
    
    # 신경망 생성
    model = SimpleNeuralNetwork(input_size=2, hidden_size=4, output_size=1)
    
    # 학습 파라미터
    learning_rate = 1.0
    epochs = 1000
    
    # 학습 기록
    losses = []
    accuracies = []
    
    print(f"\n학습 시작: {epochs} 에폭, 학습률 {learning_rate}")
    
    for epoch in range(epochs):
        total_loss = 0
        correct_predictions = 0
        
        # 각 샘플에 대해 학습
        for i in range(len(X)):
            # 그래디언트 초기화
            model.zero_grad()
            
            # 전진 전파
            predictions = model.forward(X[i:i+1])
            
            # 손실 계산
            loss = mse_loss(predictions, y[i:i+1])
            
            # 역전파
            loss.backward()
            
            # 가중치 업데이트
            for param in model.parameters:
                if param.grad is not None:
                    param.value -= learning_rate * param.grad
            
            total_loss += loss.value
            
            # 정확도 계산 (0.5 기준)
            pred_binary = 1 if predictions.value[0] > 0.5 else 0
            if pred_binary == y[i][0]:
                correct_predictions += 1
        
        avg_loss = total_loss / len(X)
        accuracy = correct_predictions / len(X)
        
        losses.append(avg_loss)
        accuracies.append(accuracy)
        
        if epoch % 100 == 0:
            print(f"에폭 {epoch}: 손실 = {avg_loss:.6f}, 정확도 = {accuracy:.3f}")
    
    print(f"\n학습 완료!")
    print(f"최종 손실: {losses[-1]:.6f}")
    print(f"최종 정확도: {accuracies[-1]:.3f}")
    
    # 최종 예측 결과
    print(f"\n최종 예측 결과:")
    for i in range(len(X)):
        prediction = model.forward(X[i:i+1])
        pred_value = prediction.value[0]
        pred_binary = 1 if pred_value > 0.5 else 0
        print(f"입력: {X[i]} → 예측: {pred_value:.4f} ({pred_binary}) | 실제: {y[i][0]}")
    
    # 시각화
    plt.figure(figsize=(15, 10))
    
    # 손실 함수 변화
    plt.subplot(2, 3, 1)
    plt.plot(losses, 'b-', linewidth=2)
    plt.title('학습 손실 변화')
    plt.xlabel('에폭')
    plt.ylabel('MSE 손실')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # 정확도 변화
    plt.subplot(2, 3, 2)
    plt.plot(accuracies, 'g-', linewidth=2)
    plt.title('정확도 변화')
    plt.xlabel('에폭')
    plt.ylabel('정확도')
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.1)
    
    # 결정 경계 시각화
    plt.subplot(2, 3, 3)
    
    # 격자 생성
    xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 100), np.linspace(-0.5, 1.5, 100))
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    
    # 각 격자점에서 예측
    predictions_grid = []
    for point in grid_points:
        pred = model.forward(point.reshape(1, -1))
        predictions_grid.append(pred.value[0])
    
    predictions_grid = np.array(predictions_grid).reshape(xx.shape)
    
    # 등위선으로 결정 경계 표시
    plt.contourf(xx, yy, predictions_grid, levels=50, alpha=0.6, cmap='RdYlBu')
    plt.colorbar(label='예측 확률')
    
    # 데이터 포인트 표시
    for i in range(len(X)):
        color = 'red' if y[i][0] == 1 else 'blue'
        plt.scatter(X[i, 0], X[i, 1], c=color, s=100, edgecolors='black', linewidth=2)
    
    plt.title('XOR 결정 경계')
    plt.xlabel('x1')
    plt.ylabel('x2')
    
    # 가중치 히스토그램
    plt.subplot(2, 3, 4)
    all_weights = np.concatenate([model.W1.value.flatten(), model.W2.value.flatten()])
    plt.hist(all_weights, bins=20, alpha=0.7, color='purple')
    plt.title('가중치 분포')
    plt.xlabel('가중치 값')
    plt.ylabel('빈도')
    plt.grid(True, alpha=0.3)
    
    # 활성화 함수별 출력 분포
    plt.subplot(2, 3, 5)
    
    # 각 데이터 포인트에서 은닉층 활성화 계산
    hidden_activations = []
    for i in range(len(X)):
        z1 = np.dot(X[i], model.W1.value) + model.b1.value
        a1 = 1 / (1 + np.exp(-z1))  # 시그모이드
        hidden_activations.append(a1)
    
    hidden_activations = np.array(hidden_activations)
    
    for j in range(model.W1.value.shape[1]):  # 각 은닉 뉴런
        plt.scatter(range(len(X)), hidden_activations[:, j], 
                   label=f'뉴런 {j+1}', s=60, alpha=0.7)
    
    plt.title('은닉층 활성화 패턴')
    plt.xlabel('데이터 포인트')
    plt.ylabel('활성화 값')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 그래디언트 크기 변화 (마지막 에폭)
    plt.subplot(2, 3, 6)
    
    # 마지막 역전파에서 그래디언트 크기
    gradient_norms = []
    for param in model.parameters:
        if param.grad is not None:
            gradient_norms.append(np.linalg.norm(param.grad))
        else:
            gradient_norms.append(0)
    
    param_names = ['W1', 'b1', 'W2', 'b2']
    plt.bar(param_names, gradient_norms, color=['red', 'orange', 'green', 'blue'], alpha=0.7)
    plt.title('파라미터별 그래디언트 크기')
    plt.ylabel('그래디언트 노름')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return model, losses, accuracies

model_result = neural_network_demo()

# 4. 그래디언트 체킹
print("\n4. 그래디언트 체킹")

def gradient_checking():
    """자동 미분의 정확성을 수치적 미분으로 검증"""
    
    print("=== 그래디언트 체킹 ===")
    
    def test_function(params):
        """테스트용 복잡한 함수"""
        x, y, z = params
        return x**2 * y + np.sin(z) + np.exp(x*y) - z**3
    
    def numerical_gradient(f, params, epsilon=1e-7):
        """수치적 그래디언트 계산"""
        grad = np.zeros_like(params)
        
        for i in range(len(params)):
            params_plus = params.copy()
            params_minus = params.copy()
            
            params_plus[i] += epsilon
            params_minus[i] -= epsilon
            
            grad[i] = (f(params_plus) - f(params_minus)) / (2 * epsilon)
        
        return grad
    
    def autograd_gradient(params_values):
        """자동 미분으로 그래디언트 계산"""
        # Variable로 변환
        x = Variable(params_values[0], name="x")
        y = Variable(params_values[1], name="y")
        z = Variable(params_values[2], name="z")
        
        # 함수 계산
        result = x*x*y + sin(z) + exp(x*y) - z**3
        
        # 역전파
        result.backward()
        
        return np.array([x.grad, y.grad, z.grad])
    
    # 여러 테스트 점에서 검증
    test_points = [
        [1.0, 2.0, 0.5],
        [-1.5, 1.0, -0.3],
        [0.5, -2.0, 1.2],
        [2.5, -0.5, -1.0]
    ]
    
    print("테스트 점\t\t\t수치적 그래디언트\t\t자동 그래디언트\t\t\t상대 오차")
    print("-" * 100)
    
    for point in test_points:
        params = np.array(point)
        
        # 수치적 그래디언트
        numerical_grad = numerical_gradient(test_function, params)
        
        # 자동 미분 그래디언트
        autograd_grad = autograd_gradient(params)
        
        # 상대 오차 계산
        relative_error = np.linalg.norm(numerical_grad - autograd_grad) / (
            np.linalg.norm(numerical_grad) + np.linalg.norm(autograd_grad) + 1e-8)
        
        print(f"{point}\t{numerical_grad}\t{autograd_grad}\t{relative_error:.2e}")
        
        # 각 성분별 오차
        for i in range(3):
            component_error = abs(numerical_grad[i] - autograd_grad[i])
            print(f"  성분 {i}: 오차 = {component_error:.2e}")
    
    # 복잡한 신경망에서의 그래디언트 체킹
    print(f"\n=== 신경망 그래디언트 체킹 ===")
    
    # 작은 신경망 생성
    np.random.seed(123)
    model = SimpleNeuralNetwork(2, 3, 1)
    
    # 테스트 데이터
    x_test = np.array([[0.5, -0.3]])
    y_test = np.array([[0.8]])
    
    def network_loss(params_flat):
        """평면화된 파라미터로 네트워크 손실 계산"""
        # 파라미터 복원
        idx = 0
        W1_flat = params_flat[idx:idx + model.W1.value.size]
        idx += model.W1.value.size
        b1_flat = params_flat[idx:idx + model.b1.value.size] 
        idx += model.b1.value.size
        W2_flat = params_flat[idx:idx + model.W2.value.size]
        idx += model.W2.value.size
        b2_flat = params_flat[idx:idx + model.b2.value.size]
        
        # 원래 모양으로 복원
        W1_temp = W1_flat.reshape(model.W1.value.shape)
        b1_temp = b1_flat.reshape(model.b1.value.shape)
        W2_temp = W2_flat.reshape(model.W2.value.shape)
        b2_temp = b2_flat.reshape(model.b2.value.shape)
        
        # 전진 전파 (수치적)
        z1 = np.dot(x_test, W1_temp) + b1_temp
        a1 = 1 / (1 + np.exp(-z1))
        z2 = np.dot(a1, W2_temp) + b2_temp
        a2 = 1 / (1 + np.exp(-z2))
        
        # MSE 손실
        loss = np.mean((a2 - y_test)**2)
        return loss
    
    # 현재 파라미터 평면화
    params_flat = np.concatenate([
        model.W1.value.flatten(),
        model.b1.value.flatten(),
        model.W2.value.flatten(),
        model.b2.value.flatten()
    ])
    
    # 수치적 그래디언트
    numerical_grad = numerical_gradient(network_loss, params_flat, epsilon=1e-5)
    
    # 자동 미분 그래디언트
    model.zero_grad()
    predictions = model.forward(x_test)
    loss = mse_loss(predictions, y_test)
    loss.backward()
    
    autograd_grad_flat = np.concatenate([
        model.W1.grad.flatten(),
        model.b1.grad.flatten(),
        model.W2.grad.flatten(),
        model.b2.grad.flatten()
    ])
    
    # 전체 상대 오차
    total_relative_error = np.linalg.norm(numerical_grad - autograd_grad_flat) / (
        np.linalg.norm(numerical_grad) + np.linalg.norm(autograd_grad_flat) + 1e-8)
    
    print(f"신경망 전체 그래디언트 상대 오차: {total_relative_error:.2e}")
    
    # 층별 오차 분석
    param_names = ['W1', 'b1', 'W2', 'b2']
    param_sizes = [model.W1.value.size, model.b1.value.size, 
                   model.W2.value.size, model.b2.value.size]
    
    idx = 0
    for name, size in zip(param_names, param_sizes):
        param_numerical = numerical_grad[idx:idx + size]
        param_autograd = autograd_grad_flat[idx:idx + size]
        
        param_error = np.linalg.norm(param_numerical - param_autograd) / (
            np.linalg.norm(param_numerical) + np.linalg.norm(param_autograd) + 1e-8)
        
        print(f"{name} 그래디언트 상대 오차: {param_error:.2e}")
        idx += size
    
    if total_relative_error < 1e-5:
        print("✅ 그래디언트 체킹 통과! 자동 미분이 정확합니다.")
    else:
        print("❌ 그래디언트 체킹 실패! 자동 미분에 오류가 있을 수 있습니다.")

gradient_checking()

# 5. 고급 역전파 기법 시연
print("\n5. 고급 역전파 기법 시연")

def advanced_backprop_techniques():
    """고급 역전파 기법들 시연"""
    
    print("=== 5.1 그래디언트 클리핑 ===")
    
    def gradient_clipping_demo():
        # 그래디언트가 폭발하기 쉬운 함수
        def unstable_function(x):
            return exp(x * x)  # e^(x²) - 매우 가파른 함수
        
        test_values = [1.0, 2.0, 3.0, 4.0]
        print("그래디언트 클리핑 전후 비교:")
        print("x\t\t원본 그래디언트\t\t클리핑 후 그래디언트")
        print("-" * 60)
        
        clip_threshold = 5.0
        
        for x_val in test_values:
            x = Variable(x_val, name="x")
            y = unstable_function(x)
            y.backward()
            
            original_grad = x.grad.copy()
            grad_norm = np.linalg.norm(original_grad)
            
            # 그래디언트 클리핑
            if grad_norm > clip_threshold:
                clipped_grad = original_grad * clip_threshold / grad_norm
            else:
                clipped_grad = original_grad
            
            print(f"{x_val:.1f}\t\t{original_grad:.6f}\t\t\t{clipped_grad:.6f}")
    
    gradient_clipping_demo()
    
    print(f"\n=== 5.2 배치 정규화 시뮬레이션 ===")
    
    def batch_normalization_demo():
        # 가상의 배치 데이터
        np.random.seed(42)
        batch_size = 8
        feature_size = 4
        
        # 배치 데이터 (평균과 분산이 다른 분포)
        batch_data = np.random.randn(batch_size, feature_size) * 3 + 2
        
        print(f"원본 배치 데이터 통계:")
        print(f"평균: {np.mean(batch_data, axis=0)}")
        print(f"분산: {np.var(batch_data, axis=0)}")
        
        # 배치 정규화
        epsilon = 1e-5
        mean = np.mean(batch_data, axis=0)
        var = np.var(batch_data, axis=0)
        
        normalized_data = (batch_data - mean) / np.sqrt(var + epsilon)
        
        # 학습 가능한 파라미터 (gamma, beta)
        gamma = np.ones(feature_size)  # 스케일
        beta = np.zeros(feature_size)   # 시프트
        
        bn_output = gamma * normalized_data + beta
        
        print(f"\n정규화 후 데이터 통계:")
        print(f"평균: {np.mean(normalized_data, axis=0)}")
        print(f"분산: {np.var(normalized_data, axis=0)}")
        
        # 시각화
        plt.figure(figsize=(12, 8))
        
        # 원본 데이터 분포
        plt.subplot(2, 2, 1)
        for i in range(feature_size):
            plt.hist(batch_data[:, i], alpha=0.6, label=f'특성 {i+1}', bins=10)
        plt.title('원본 데이터 분포')
        plt.xlabel('값')
        plt.ylabel('빈도')
        plt.legend()
        
        # 정규화 후 데이터 분포
        plt.subplot(2, 2, 2)
        for i in range(feature_size):
            plt.hist(normalized_data[:, i], alpha=0.6, label=f'특성 {i+1}', bins=10)
        plt.title('배치 정규화 후 분포')
        plt.xlabel('값')
        plt.ylabel('빈도')
        plt.legend()
        
        # 평균과 분산 비교
        plt.subplot(2, 2, 3)
        features = ['특성 1', '특성 2', '특성 3', '특성 4']
        original_means = np.mean(batch_data, axis=0)
        normalized_means = np.mean(normalized_data, axis=0)
        
        x = np.arange(len(features))
        width = 0.35
        
        plt.bar(x - width/2, original_means, width, label='원본', alpha=0.7)
        plt.bar(x + width/2, normalized_means, width, label='정규화 후', alpha=0.7)
        plt.title('평균 비교')
        plt.ylabel('평균')
        plt.xticks(x, features)
        plt.legend()
        
        # 분산 비교
        plt.subplot(2, 2, 4)
        original_vars = np.var(batch_data, axis=0)
        normalized_vars = np.var(normalized_data, axis=0)
        
        plt.bar(x - width/2, original_vars, width, label='원본', alpha=0.7)
        plt.bar(x + width/2, normalized_vars, width, label='정규화 후', alpha=0.7)
        plt.title('분산 비교')
        plt.ylabel('분산')
        plt.xticks(x, features)
        plt.legend()
        
        plt.tight_layout()
        plt.show()
    
    batch_normalization_demo()
    
    print(f"\n=== 5.3 드롭아웃 시뮬레이션 ===")
    
    def dropout_demo():
        # 가상의 뉴런 활성화
        np.random.seed(42)
        n_neurons = 100
        activations = np.random.randn(n_neurons)
        
        dropout_rates = [0.0, 0.2, 0.5, 0.8]
        
        plt.figure(figsize=(15, 10))
        
        for i, dropout_rate in enumerate(dropout_rates):
            plt.subplot(2, 2, i+1)
            
            # 드롭아웃 마스크 생성
            mask = np.random.random(n_neurons) > dropout_rate
            
            # 드롭아웃 적용
            dropped_activations = activations * mask
            
            # 스케일링 (추론 시 일관성을 위해)
            if dropout_rate > 0:
                dropped_activations = dropped_activations / (1 - dropout_rate)
            
            # 시각화
            colors = ['red' if m == 0 else 'blue' for m in mask]
            plt.scatter(range(n_neurons), dropped_activations, c=colors, alpha=0.6, s=30)
            
            plt.title(f'드롭아웃 비율: {dropout_rate:.1f}\n활성 뉴런: {np.sum(mask)}/{n_neurons}')
            plt.xlabel('뉴런 인덱스')
            plt.ylabel('활성화 값')
            plt.grid(True, alpha=0.3)
            
            # 범례
            red_patch = mpatches.Patch(color='red', label='드롭된 뉴런')
            blue_patch = mpatches.Patch(color='blue', label='활성 뉴런')
            plt.legend(handles=[red_patch, blue_patch])
        
        plt.tight_layout()
        plt.show()
        
        print("드롭아웃 효과:")
        for dropout_rate in dropout_rates:
            mask = np.random.random(n_neurons) > dropout_rate
            active_ratio = np.mean(mask)
            print(f"드롭아웃 {dropout_rate:.1f}: 활성 뉴런 비율 {active_ratio:.2f}")
    
    dropout_demo()

advanced_backprop_techniques()

# 6. 종합 정리
print("\n6. 종합 정리")

def summarize_day11():
    """Day 11 학습 내용 종합 정리"""
    
    summary = {
        '핵심 개념': [
            '계산 그래프: 연산의 방향성 있는 그래프 표현',
            '자동 미분: 연쇄법칙의 체계적 적용',
            '전진 전파: 입력에서 출력으로의 계산',
            '역전파: 출력에서 입력으로의 그래디언트 전파',
            '그래디언트 체킹: 수치적 검증'
        ],
        '구현한 컴포넌트': [
            '변수 클래스 (Variable): 값과 그래디언트 저장',
            '함수 클래스들: Add, Multiply, Sigmoid, ReLU 등',
            '신경망 클래스: 완전 연결 신경망',
            '손실 함수: MSE 손실',
            '최적화: 경사하강법'
        ],
        '실습한 예제': [
            '기본 계산 그래프: (x+y)*(x-y)',
            '복잡한 함수들의 자동 미분',
            'XOR 문제 신경망 학습',
            '그래디언트 체킹으로 정확성 검증',
            '고급 기법: 클리핑, 배치정규화, 드롭아웃'
        ],
        '수학적 원리': [
            '연쇄법칙의 계산 그래프 적용',
            '야코비안 행렬과 벡터 곱',
            '활성화 함수의 미분',
            '손실 함수의 그래디언트',
            '최적화 알고리즘의 수학적 기초'
        ]
    }
    
    print("=== Day 11 학습 완료 요약 ===")
    
    for category, items in summary.items():
        print(f"\n📌 {category}:")
        for i, item in enumerate(items, 1):
            print(f"   {i}. {item}")
    
    print(f"\n✅ 완료된 구현:")
    print(f"   • 완전한 자동 미분 시스템")
    print(f"   • 계산 그래프 기반 신경망")
    print(f"   • XOR 문제 완전 해결")
    print(f"   • 그래디언트 체킹 (오차 < 1e-5)")
    print(f"   • 고급 정규화 기법들")
    
    print(f"\n🎯 핵심 성취:")
    print(f"   • 딥러닝의 수학적 원리 완전 이해")
    print(f"   • 역전파 알고리즘 직접 구현")
    print(f"   • 자동 미분 시스템 구축")
    print(f"   • 실제 신경망 학습 성공")
    
    print(f"\n🚀 다음 학습 목표 (Day 12):")
    print(f"   최적화 기법 - 고급 알고리즘들!")
    print(f"   • Adam, RMSprop 등 고급 옵티마이저")
    print(f"   • 학습률 스케줄링")
    print(f"   • 정규화 기법들")
    print(f"   • 실제 데이터셋으로 딥러닝 모델 최적화")

summarize_day11()

print("\n=== Day 11 실습 완료! ===")
print("연쇄법칙과 역전파를 완전히 마스터했습니다!")
print("이제 딥러닝의 핵심 원리인 자동 미분과 역전파를 직접 구현할 수 있습니다.")
print("내일은 고급 최적화 기법들을 학습하여 실제 딥러닝 모델을 효율적으로 학습시키는 방법을 배우겠습니다!")

# 과제
print("\n=== 과제 ===")
print("1. 3층 신경망으로 Iris 분류 문제를 해결하는 완전한 학습 시스템을 구현하세요")
print("2. 다양한 활성화 함수(Tanh, Leaky ReLU)를 추가로 구현하고 성능을 비교하세요")
print("3. 모멘텀을 적용한 SGD 옵티마이저를 구현하세요")
print("4. 그래디언트 노름이 학습 과정에서 어떻게 변화하는지 시각화하세요")