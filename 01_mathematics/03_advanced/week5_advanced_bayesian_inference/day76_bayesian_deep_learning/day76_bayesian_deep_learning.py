"""
Day 76: 베이즈 딥러닝과 현대적 응용 (Bayesian Deep Learning and Modern Applications)

이 파일은 베이즈 딥러닝의 핵심 개념들을 Python으로 구현합니다.
주요 내용:
1. 베이즈 신경망과 변분 추론
2. 불확실성 정량화
3. Monte Carlo 드롭아웃
4. 베이즈 최적화
5. 교정 분석
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal, Categorical
from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
from scipy.optimize import minimize
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class BayesianLinear(nn.Module):
    """베이즈 선형 레이어 (변분 추론)"""
    
    def __init__(self, in_features, out_features, prior_std=1.0):
        super(BayesianLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.prior_std = prior_std
        
        # 가중치 변분 매개변수
        self.weight_mu = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.weight_rho = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        
        # 편향 변분 매개변수
        self.bias_mu = nn.Parameter(torch.randn(out_features) * 0.1)
        self.bias_rho = nn.Parameter(torch.randn(out_features) * 0.1)
        
    def forward(self, input):
        # 재매개변수화 트릭
        weight_sigma = torch.log1p(torch.exp(self.weight_rho))
        bias_sigma = torch.log1p(torch.exp(self.bias_rho))
        
        weight_eps = torch.randn_like(self.weight_mu)
        bias_eps = torch.randn_like(self.bias_mu)
        
        weight = self.weight_mu + weight_sigma * weight_eps
        bias = self.bias_mu + bias_sigma * bias_eps
        
        return F.linear(input, weight, bias)
    
    def kl_divergence(self):
        """KL divergence between q(w) and p(w)"""
        weight_sigma = torch.log1p(torch.exp(self.weight_rho))
        bias_sigma = torch.log1p(torch.exp(self.bias_rho))
        
        # KL[q(w)||p(w)] for weights
        kl_weight = 0.5 * torch.sum(
            -torch.log(weight_sigma) + torch.log(torch.tensor(self.prior_std)) +
            (weight_sigma**2 + self.weight_mu**2) / (self.prior_std**2) - 1
        )
        
        # KL[q(b)||p(b)] for biases
        kl_bias = 0.5 * torch.sum(
            -torch.log(bias_sigma) + torch.log(torch.tensor(self.prior_std)) +
            (bias_sigma**2 + self.bias_mu**2) / (self.prior_std**2) - 1
        )
        
        return kl_weight + kl_bias

class BayesianMLP(nn.Module):
    """베이즈 다층 퍼셉트론"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, n_samples=10):
        super(BayesianMLP, self).__init__()
        self.n_samples = n_samples
        
        self.layer1 = BayesianLinear(input_dim, hidden_dim)
        self.layer2 = BayesianLinear(hidden_dim, hidden_dim)
        self.layer3 = BayesianLinear(hidden_dim, output_dim)
        
    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        x = self.layer3(x)
        return x
    
    def kl_divergence(self):
        """전체 KL divergence"""
        return (self.layer1.kl_divergence() + 
                self.layer2.kl_divergence() + 
                self.layer3.kl_divergence())
    
    def predict_with_uncertainty(self, x, n_samples=None):
        """불확실성과 함께 예측"""
        if n_samples is None:
            n_samples = self.n_samples
        
        predictions = []
        self.train()  # 드롭아웃 활성화
        
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.forward(x)
                predictions.append(pred.cpu().numpy())
        
        predictions = np.array(predictions)
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        return mean_pred, std_pred

class MCDropoutMLP(nn.Module):
    """Monte Carlo 드롭아웃 네트워크"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, dropout_prob=0.1):
        super(MCDropoutMLP, self).__init__()
        self.dropout_prob = dropout_prob
        
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.layer3 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout_prob)
        
    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = self.dropout(x)
        x = torch.relu(self.layer2(x))
        x = self.dropout(x)
        x = self.layer3(x)
        return x
    
    def predict_with_uncertainty(self, x, n_samples=100):
        """MC 드롭아웃으로 불확실성 추정"""
        predictions = []
        self.train()  # 드롭아웃 활성화
        
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.forward(x)
                predictions.append(pred.cpu().numpy())
        
        predictions = np.array(predictions)
        mean_pred = np.mean(predictions, axis=0)
        std_pred = np.std(predictions, axis=0)
        
        return mean_pred, std_pred

class BayesianOptimizer:
    """베이즈 최적화 구현"""
    
    def __init__(self, objective_func, bounds, acquisition='ei'):
        self.objective_func = objective_func
        self.bounds = bounds  # [(low, high), ...]
        self.acquisition = acquisition
        self.X_observed = []
        self.y_observed = []
    
    def gaussian_kernel(self, X1, X2, length_scale=1.0, signal_variance=1.0):
        """RBF 커널"""
        X1 = np.atleast_2d(X1)
        X2 = np.atleast_2d(X2)
        
        sq_dist = np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=2)
        return signal_variance * np.exp(-sq_dist / (2 * length_scale ** 2))
    
    def gp_predict(self, X_test, noise_var=1e-6):
        """가우시안 과정 예측"""
        if len(self.X_observed) == 0:
            mean = np.zeros(len(X_test))
            std = np.ones(len(X_test))
            return mean, std
        
        X_train = np.array(self.X_observed)
        y_train = np.array(self.y_observed)
        
        # 커널 행렬들
        K_train = self.gaussian_kernel(X_train, X_train) + noise_var * np.eye(len(X_train))
        K_test_train = self.gaussian_kernel(X_test, X_train)
        K_test = self.gaussian_kernel(X_test, X_test)
        
        # 예측
        K_inv = np.linalg.inv(K_train)
        mean = K_test_train @ K_inv @ y_train
        cov = K_test - K_test_train @ K_inv @ K_test_train.T
        std = np.sqrt(np.diag(cov))
        
        return mean, std
    
    def expected_improvement(self, X_test, xi=0.01):
        """예상 개선"""
        mean, std = self.gp_predict(X_test)
        
        if len(self.y_observed) == 0:
            return np.ones(len(X_test))
        
        best_y = np.max(self.y_observed)
        
        with np.errstate(divide='warn'):
            imp = mean - best_y - xi
            Z = imp / std
            ei = imp * norm.cdf(Z) + std * norm.pdf(Z)
            ei[std == 0.0] = 0.0
        
        return ei
    
    def upper_confidence_bound(self, X_test, kappa=2.576):
        """상위 신뢰구간"""
        mean, std = self.gp_predict(X_test)
        return mean + kappa * std
    
    def optimize(self, n_iterations=20, n_initial=5):
        """베이즈 최적화 실행"""
        # 초기 관측점들
        if len(self.X_observed) == 0:
            for _ in range(n_initial):
                x = [np.random.uniform(low, high) for low, high in self.bounds]
                y = self.objective_func(x)
                self.X_observed.append(x)
                self.y_observed.append(y)
        
        # 최적화 반복
        for iteration in range(n_iterations):
            # 후보점들 생성
            n_candidates = 1000
            candidates = []
            for _ in range(n_candidates):
                candidate = [np.random.uniform(low, high) for low, high in self.bounds]
                candidates.append(candidate)
            
            candidates = np.array(candidates)
            
            # 획득 함수 계산
            if self.acquisition == 'ei':
                acquisition_values = self.expected_improvement(candidates)
            elif self.acquisition == 'ucb':
                acquisition_values = self.upper_confidence_bound(candidates)
            
            # 최고 획득 값 선택
            best_idx = np.argmax(acquisition_values)
            next_x = candidates[best_idx]
            next_y = self.objective_func(next_x)
            
            # 관측 데이터 업데이트
            self.X_observed.append(next_x.tolist())
            self.y_observed.append(next_y)
        
        # 최적점 반환
        best_idx = np.argmax(self.y_observed)
        return self.X_observed[best_idx], self.y_observed[best_idx]

class CalibrationAnalyzer:
    """교정 분석기"""
    
    def __init__(self):
        pass
    
    def reliability_diagram(self, confidences, accuracies, n_bins=10):
        """신뢰도 다이어그램"""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        bin_confidences = []
        bin_accuracies = []
        bin_counts = []
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = accuracies[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                bin_confidences.append(avg_confidence_in_bin)
                bin_accuracies.append(accuracy_in_bin)
                bin_counts.append(in_bin.sum())
            else:
                bin_confidences.append(0)
                bin_accuracies.append(0)
                bin_counts.append(0)
        
        return np.array(bin_confidences), np.array(bin_accuracies), np.array(bin_counts)
    
    def expected_calibration_error(self, confidences, accuracies, n_bins=10):
        """예상 교정 오차"""
        bin_confidences, bin_accuracies, bin_counts = self.reliability_diagram(
            confidences, accuracies, n_bins
        )
        
        n_samples = len(confidences)
        ece = 0
        
        for i in range(n_bins):
            if bin_counts[i] > 0:
                weight = bin_counts[i] / n_samples
                ece += weight * abs(bin_confidences[i] - bin_accuracies[i])
        
        return ece
    
    def brier_score(self, probabilities, labels):
        """Brier 점수"""
        return np.mean((probabilities - labels) ** 2)

# 데모 및 시각화 함수들
def demonstrate_bayesian_neural_network():
    """베이즈 신경망 데모"""
    print("=== 베이즈 신경망 데모 ===")
    
    # 회귀 데이터 생성
    np.random.seed(42)
    torch.manual_seed(42)
    
    def true_function(x):
        return 0.5 * x + 0.3 * np.sin(4 * x) + 0.1 * x**2
    
    # 훈련 데이터
    X_train = np.random.uniform(-2, 2, 100).reshape(-1, 1)
    y_train = true_function(X_train.flatten()) + 0.1 * np.random.normal(0, 1, 100)
    
    # 테스트 데이터
    X_test = np.linspace(-3, 3, 100).reshape(-1, 1)
    y_true = true_function(X_test.flatten())
    
    # 데이터 표준화
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    X_test_scaled = scaler_X.transform(X_test)
    
    # 텐서 변환
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.FloatTensor(y_train_scaled)
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    
    # 베이즈 신경망 훈련
    bayesian_model = BayesianMLP(input_dim=1, hidden_dim=20, output_dim=1)
    optimizer = optim.Adam(bayesian_model.parameters(), lr=0.01)
    
    # ELBO 손실 함수
    def elbo_loss(outputs, targets, kl_div, n_samples):
        likelihood_loss = F.mse_loss(outputs, targets)
        kl_loss = kl_div / n_samples
        return likelihood_loss + kl_loss
    
    # 훈련
    n_epochs = 1000
    losses = []
    
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        
        outputs = bayesian_model(X_train_tensor)
        kl_div = bayesian_model.kl_divergence()
        loss = elbo_loss(outputs, y_train_tensor, kl_div, len(X_train))
        
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if (epoch + 1) % 200 == 0:
            print(f'Epoch [{epoch+1}/{n_epochs}], Loss: {loss.item():.4f}')
    
    # 예측 (불확실성 포함)
    bayesian_model.eval()
    mean_pred, std_pred = bayesian_model.predict_with_uncertainty(X_test_tensor, n_samples=100)
    
    # 스케일 복원
    mean_pred_rescaled = scaler_y.inverse_transform(mean_pred.reshape(-1, 1)).flatten()
    std_pred_rescaled = std_pred.flatten() * scaler_y.scale_
    
    # 비교용 표준 신경망
    standard_model = nn.Sequential(
        nn.Linear(1, 20),
        nn.ReLU(),
        nn.Linear(20, 20),
        nn.ReLU(),
        nn.Linear(20, 1)
    )
    
    optimizer_std = optim.Adam(standard_model.parameters(), lr=0.01)
    
    for epoch in range(n_epochs // 2):
        optimizer_std.zero_grad()
        outputs_std = standard_model(X_train_tensor)
        loss_std = F.mse_loss(outputs_std, y_train_tensor)
        loss_std.backward()
        optimizer_std.step()
    
    standard_model.eval()
    with torch.no_grad():
        std_pred = standard_model(X_test_tensor).numpy()
        std_pred_rescaled = scaler_y.inverse_transform(std_pred).flatten()
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 훈련 손실
    axes[0, 0].plot(losses)
    axes[0, 0].set_title('Training Loss (ELBO)')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 베이즈 신경망 예측
    axes[0, 1].scatter(X_train, y_train, alpha=0.6, color='blue', s=20, label='Training Data')
    axes[0, 1].plot(X_test, y_true, 'r--', label='True Function', linewidth=2)
    axes[0, 1].plot(X_test, mean_pred_rescaled, 'g-', label='Bayesian NN Mean', linewidth=2)
    axes[0, 1].fill_between(X_test.flatten(), 
                           mean_pred_rescaled - 2*std_pred_rescaled,
                           mean_pred_rescaled + 2*std_pred_rescaled,
                           alpha=0.3, color='green', label='95% Uncertainty')
    axes[0, 1].set_title('Bayesian Neural Network')
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel('y')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 표준 신경망 vs 베이즈 신경망
    axes[1, 0].plot(X_test, y_true, 'r--', label='True Function', linewidth=2)
    axes[1, 0].plot(X_test, std_pred_rescaled, 'b-', label='Standard NN', linewidth=2)
    axes[1, 0].plot(X_test, mean_pred_rescaled, 'g-', label='Bayesian NN', linewidth=2)
    axes[1, 0].scatter(X_train, y_train, alpha=0.6, color='gray', s=20)
    axes[1, 0].set_title('Comparison: Standard vs Bayesian NN')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('y')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 불확실성 분석
    axes[1, 1].plot(X_test, std_pred_rescaled, 'g-', linewidth=2)
    axes[1, 1].set_title('Predictive Uncertainty')
    axes[1, 1].set_xlabel('x')
    axes[1, 1].set_ylabel('Standard Deviation')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 성능 비교
    mse_standard = mean_squared_error(y_true, std_pred_rescaled)
    mse_bayesian = mean_squared_error(y_true, mean_pred_rescaled)
    
    print(f"\nMSE 비교:")
    print(f"표준 신경망: {mse_standard:.4f}")
    print(f"베이즈 신경망: {mse_bayesian:.4f}")
    print(f"평균 불확실성: {np.mean(std_pred_rescaled):.4f}")

def demonstrate_mc_dropout():
    """Monte Carlo 드롭아웃 데모"""
    print("\n=== Monte Carlo 드롭아웃 데모 ===")
    
    # 분류 데이터 생성
    np.random.seed(42)
    torch.manual_seed(42)
    
    X, y = make_classification(n_samples=1000, n_features=2, n_redundant=0, 
                             n_informative=2, n_clusters_per_class=1, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # 데이터 표준화
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 텐서 변환
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.LongTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    
    # MC 드롭아웃 모델
    mc_model = MCDropoutMLP(input_dim=2, hidden_dim=50, output_dim=2, dropout_prob=0.1)
    optimizer = optim.Adam(mc_model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()
    
    # 훈련
    n_epochs = 500
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        outputs = mc_model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{n_epochs}], Loss: {loss.item():.4f}')
    
    # MC 드롭아웃 예측
    mean_pred, std_pred = mc_model.predict_with_uncertainty(X_test_tensor, n_samples=100)
    predictions = np.argmax(mean_pred, axis=1)
    
    # 불확실성 (엔트로피)
    probs = torch.softmax(torch.FloatTensor(mean_pred), dim=1).numpy()
    entropy = -np.sum(probs * np.log(probs + 1e-10), axis=1)
    
    # 정확도
    accuracy = accuracy_score(y_test, predictions)
    print(f"테스트 정확도: {accuracy:.4f}")
    
    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. 원본 데이터
    scatter1 = axes[0].scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='viridis', alpha=0.7)
    axes[0].set_title('True Labels')
    axes[0].set_xlabel('Feature 1')
    axes[0].set_ylabel('Feature 2')
    
    # 2. 예측 결과
    scatter2 = axes[1].scatter(X_test[:, 0], X_test[:, 1], c=predictions, cmap='viridis', alpha=0.7)
    axes[1].set_title(f'MC Dropout Predictions (Acc: {accuracy:.3f})')
    axes[1].set_xlabel('Feature 1')
    axes[1].set_ylabel('Feature 2')
    
    # 3. 불확실성 맵
    scatter3 = axes[2].scatter(X_test[:, 0], X_test[:, 1], c=entropy, cmap='Reds', alpha=0.7)
    axes[2].set_title('Prediction Uncertainty (Entropy)')
    axes[2].set_xlabel('Feature 1')
    axes[2].set_ylabel('Feature 2')
    plt.colorbar(scatter3, ax=axes[2])
    
    plt.tight_layout()
    plt.show()
    
    # 불확실성 분석
    correct_mask = (predictions == y_test)
    correct_uncertainty = entropy[correct_mask]
    incorrect_uncertainty = entropy[~correct_mask]
    
    print(f"올바른 예측의 평균 불확실성: {np.mean(correct_uncertainty):.4f}")
    print(f"틀린 예측의 평균 불확실성: {np.mean(incorrect_uncertainty):.4f}")
    
    # 불확실성 히스토그램
    plt.figure(figsize=(10, 6))
    plt.hist(correct_uncertainty, bins=20, alpha=0.7, label='Correct Predictions', density=True)
    plt.hist(incorrect_uncertainty, bins=20, alpha=0.7, label='Incorrect Predictions', density=True)
    plt.xlabel('Uncertainty (Entropy)')
    plt.ylabel('Density')
    plt.title('Uncertainty Distribution by Prediction Correctness')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def demonstrate_bayesian_optimization():
    """베이즈 최적화 데모"""
    print("\n=== 베이즈 최적화 데모 ===")
    
    # 최적화할 함수 정의 (1차원)
    def objective_1d(x):
        x = x[0] if isinstance(x, list) else x
        return -(x - 2)**2 + 3 * np.sin(x) + 0.5 * np.cos(5*x) + 0.1 * x
    
    bounds_1d = [(-5, 5)]
    
    # 베이즈 최적화 실행
    bo_ei = BayesianOptimizer(objective_1d, bounds_1d, acquisition='ei')
    bo_ucb = BayesianOptimizer(objective_1d, bounds_1d, acquisition='ucb')
    
    best_x_ei, best_y_ei = bo_ei.optimize(n_iterations=15, n_initial=3)
    best_x_ucb, best_y_ucb = bo_ucb.optimize(n_iterations=15, n_initial=3)
    
    print(f"EI - 최적점: x={best_x_ei[0]:.3f}, y={best_y_ei:.3f}")
    print(f"UCB - 최적점: x={best_x_ucb[0]:.3f}, y={best_y_ucb:.3f}")
    
    # 시각화
    x_plot = np.linspace(-5, 5, 200)
    y_true = [objective_1d(x) for x in x_plot]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 목적함수와 관측점들 (EI)
    axes[0, 0].plot(x_plot, y_true, 'r-', label='True Function', linewidth=2)
    X_obs_ei = np.array([x[0] for x in bo_ei.X_observed])
    y_obs_ei = np.array(bo_ei.y_observed)
    axes[0, 0].scatter(X_obs_ei[:3], y_obs_ei[:3], color='blue', s=100, 
                      marker='o', label='Initial Points', zorder=5)
    axes[0, 0].scatter(X_obs_ei[3:], y_obs_ei[3:], color='green', s=100, 
                      marker='s', label='BO Points', zorder=5)
    axes[0, 0].scatter(best_x_ei[0], best_y_ei, color='red', s=200, 
                      marker='*', label='Best Point', zorder=6)
    
    # GP 예측
    mean_pred, std_pred = bo_ei.gp_predict(x_plot.reshape(-1, 1))
    axes[0, 0].plot(x_plot, mean_pred, 'b--', alpha=0.7, label='GP Mean')
    axes[0, 0].fill_between(x_plot, mean_pred - 2*std_pred, mean_pred + 2*std_pred,
                           alpha=0.3, color='blue')
    
    axes[0, 0].set_title('Bayesian Optimization with EI')
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('f(x)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 획득함수 (EI)
    acquisition_ei = bo_ei.expected_improvement(x_plot.reshape(-1, 1))
    axes[0, 1].plot(x_plot, acquisition_ei, 'g-', linewidth=2)
    axes[0, 1].scatter(X_obs_ei[3:], [0]*len(X_obs_ei[3:]), color='green', 
                      s=100, marker='s', zorder=5)
    axes[0, 1].set_title('Expected Improvement')
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel('EI(x)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. UCB와 비교
    axes[1, 0].plot(x_plot, y_true, 'r-', label='True Function', linewidth=2)
    X_obs_ucb = np.array([x[0] for x in bo_ucb.X_observed])
    y_obs_ucb = np.array(bo_ucb.y_observed)
    axes[1, 0].scatter(X_obs_ucb, y_obs_ucb, color='orange', s=50, alpha=0.7)
    axes[1, 0].scatter(best_x_ucb[0], best_y_ucb, color='red', s=200, 
                      marker='*', label='Best Point')
    axes[1, 0].set_title('Bayesian Optimization with UCB')
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('f(x)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 수렴 비교
    best_values_ei = []
    best_values_ucb = []
    
    for i in range(len(bo_ei.y_observed)):
        best_values_ei.append(max(bo_ei.y_observed[:i+1]))
    
    for i in range(len(bo_ucb.y_observed)):
        best_values_ucb.append(max(bo_ucb.y_observed[:i+1]))
    
    axes[1, 1].plot(best_values_ei, 'g-o', label='EI', linewidth=2)
    axes[1, 1].plot(best_values_ucb, 'orange', marker='s', label='UCB', linewidth=2)
    
    # 전역 최적값
    global_optimum = max(y_true)
    axes[1, 1].axhline(y=global_optimum, color='red', linestyle='--', 
                      label=f'Global Optimum ({global_optimum:.3f})')
    
    axes[1, 1].set_title('Convergence Comparison')
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Best Value Found')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def demonstrate_calibration_analysis():
    """교정 분석 데모"""
    print("\n=== 교정 분석 데모 ===")
    
    # 분류 데이터 생성
    np.random.seed(42)
    torch.manual_seed(42)
    
    X, y = make_classification(n_samples=2000, n_features=10, n_classes=3, 
                             n_informative=5, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # 표준화
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 텐서 변환
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.LongTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    
    # 세 가지 모델 비교
    models = {
        'Standard': nn.Sequential(
            nn.Linear(10, 50),
            nn.ReLU(),
            nn.Linear(50, 50),
            nn.ReLU(),
            nn.Linear(50, 3)
        ),
        'MC Dropout': MCDropoutMLP(10, 50, 3, dropout_prob=0.2),
        'Bayesian': BayesianMLP(10, 50, 3)
    }
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n{model_name} 모델 훈련 중...")
        
        optimizer = optim.Adam(model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        
        # 훈련
        for epoch in range(200):
            optimizer.zero_grad()
            
            if model_name == 'Bayesian':
                outputs = model(X_train_tensor)
                kl_div = model.kl_divergence()
                loss = criterion(outputs, y_train_tensor) + kl_div / len(X_train)
            else:
                outputs = model(X_train_tensor)
                loss = criterion(outputs, y_train_tensor)
            
            loss.backward()
            optimizer.step()
        
        # 예측
        model.eval()
        if model_name in ['MC Dropout', 'Bayesian']:
            mean_pred, _ = model.predict_with_uncertainty(X_test_tensor, n_samples=50)
            probs = torch.softmax(torch.FloatTensor(mean_pred), dim=1).numpy()
        else:
            with torch.no_grad():
                outputs = model(X_test_tensor)
                probs = torch.softmax(outputs, dim=1).numpy()
        
        # 예측 클래스와 신뢰도
        predictions = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)
        accuracies = (predictions == y_test).astype(float)
        
        results[model_name] = {
            'probs': probs,
            'predictions': predictions,
            'confidences': confidences,
            'accuracies': accuracies
        }
    
    # 교정 분석
    analyzer = CalibrationAnalyzer()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    for i, (model_name, result) in enumerate(results.items()):
        confidences = result['confidences']
        accuracies = result['accuracies']
        
        # 신뢰도 다이어그램
        bin_confidences, bin_accuracies, bin_counts = analyzer.reliability_diagram(
            confidences, accuracies, n_bins=10
        )
        
        # ECE 계산
        ece = analyzer.expected_calibration_error(confidences, accuracies)
        
        # Brier 점수
        one_hot_labels = np.eye(3)[y_test]
        brier = analyzer.brier_score(result['probs'], one_hot_labels)
        
        # 신뢰도 다이어그램 플롯
        axes[0, i].plot([0, 1], [0, 1], 'k--', alpha=0.7, label='Perfect Calibration')
        
        # 막대 그래프
        bin_centers = np.linspace(0.05, 0.95, 10)
        bar_heights = bin_accuracies
        bar_widths = 0.08
        
        # 빈 크기에 따라 색상 설정
        colors = plt.cm.Blues(bin_counts / np.max(bin_counts + 1e-10))
        
        axes[0, i].bar(bin_centers, bar_heights, width=bar_widths, 
                      alpha=0.7, color=colors, edgecolor='black')
        
        # 신뢰도 점들
        valid_bins = bin_counts > 0
        axes[0, i].plot(bin_confidences[valid_bins], bin_accuracies[valid_bins], 
                       'ro-', markersize=8, linewidth=2)
        
        axes[0, i].set_xlim([0, 1])
        axes[0, i].set_ylim([0, 1])
        axes[0, i].set_xlabel('Confidence')
        axes[0, i].set_ylabel('Accuracy')
        axes[0, i].set_title(f'{model_name}\nECE: {ece:.3f}, Brier: {brier:.3f}')
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
        
        # 신뢰도 히스토그램
        axes[1, i].hist(confidences, bins=20, alpha=0.7, density=True)
        axes[1, i].set_xlabel('Confidence')
        axes[1, i].set_ylabel('Density')
        axes[1, i].set_title(f'{model_name} Confidence Distribution')
        axes[1, i].grid(True, alpha=0.3)
        
        # 정확도 출력
        accuracy = np.mean(accuracies)
        print(f"{model_name} - 정확도: {accuracy:.3f}, ECE: {ece:.3f}, Brier: {brier:.3f}")
    
    plt.tight_layout()
    plt.show()
    
    # 모델별 비교
    plt.figure(figsize=(12, 8))
    
    model_names = list(results.keys())
    eces = [analyzer.expected_calibration_error(results[name]['confidences'], 
                                               results[name]['accuracies']) 
            for name in model_names]
    accuracies = [np.mean(results[name]['accuracies']) for name in model_names]
    
    # ECE vs 정확도 산점도
    colors = ['blue', 'green', 'red']
    for i, (name, ece, acc) in enumerate(zip(model_names, eces, accuracies)):
        plt.scatter(ece, acc, s=200, color=colors[i], alpha=0.7, label=name)
        plt.annotate(name, (ece, acc), xytext=(10, 10), 
                    textcoords='offset points', fontsize=12)
    
    plt.xlabel('Expected Calibration Error (ECE)')
    plt.ylabel('Accuracy')
    plt.title('Model Calibration vs Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":
    print("Day 76: 베이즈 딥러닝과 현대적 응용")
    print("="*50)
    
    # 모든 데모 실행
    demonstrate_bayesian_neural_network()
    demonstrate_mc_dropout()
    demonstrate_bayesian_optimization()
    demonstrate_calibration_analysis()
    
    print("\n" + "="*50)
    print("Day 76 완료: 베이즈 딥러닝과 현대적 응용")
    print("다음: Day 77 - 베이즈 추론의 고급 주제와 미래")