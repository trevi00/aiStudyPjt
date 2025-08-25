"""
Day 34: Information Theory and Machine Learning - Implementation
정보 이론과 머신러닝 구현

이 파일은 정보 이론과 머신러닝의 통합 응용에 대한 실제 구현을 제공합니다.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_regression
import scipy.stats as stats
from scipy.optimize import minimize
from scipy.special import digamma
import pandas as pd
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class MINEEstimator(nn.Module):
    """
    MINE (Mutual Information Neural Estimation) 구현
    """
    def __init__(self, input_dim_x, input_dim_y, hidden_dim=128):
        super(MINEEstimator, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim_x + input_dim_y, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x, y):
        """
        입력: x (batch_size, dim_x), y (batch_size, dim_y)
        출력: T(x,y) values
        """
        xy = torch.cat([x, y], dim=1)
        return self.network(xy)

class MINETrainer:
    """MINE 모델 훈련 클래스"""
    
    def __init__(self, x_dim, y_dim, hidden_dim=128, lr=1e-3):
        self.mine = MINEEstimator(x_dim, y_dim, hidden_dim)
        self.optimizer = optim.Adam(self.mine.parameters(), lr=lr)
        self.mi_estimates = []
        
    def train_step(self, x, y):
        """한 번의 훈련 스텝"""
        batch_size = x.size(0)
        
        # Joint distribution T(x,y)
        joint_term = self.mine(x, y)
        
        # Marginal distribution T(x,y') - y'는 셔플된 y
        y_shuffled = y[torch.randperm(batch_size)]
        marginal_term = self.mine(x, y_shuffled)
        
        # MINE objective: E[T(x,y)] - log(E[exp(T(x,y'))])
        mi_lb = joint_term.mean() - torch.log(torch.exp(marginal_term).mean() + 1e-8)
        
        # Maximize lower bound (minimize negative)
        loss = -mi_lb
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return mi_lb.item()
    
    def train(self, x, y, epochs=1000, batch_size=256):
        """MINE 모델 훈련"""
        dataset = TensorDataset(x, y)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        for epoch in range(epochs):
            epoch_mi = 0
            num_batches = 0
            
            for batch_x, batch_y in dataloader:
                mi_estimate = self.train_step(batch_x, batch_y)
                epoch_mi += mi_estimate
                num_batches += 1
            
            avg_mi = epoch_mi / num_batches
            self.mi_estimates.append(avg_mi)
            
            if epoch % 100 == 0:
                print(f"Epoch {epoch}: MI estimate = {avg_mi:.4f}")
        
        return self.mi_estimates[-1]

class VariationalInformationBottleneck(nn.Module):
    """
    Variational Information Bottleneck (VIB) 구현
    """
    def __init__(self, input_dim, z_dim, output_dim, hidden_dim=256):
        super(VariationalInformationBottleneck, self).__init__()
        
        # Encoder: p(z|x)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Mean and log variance for variational posterior
        self.mu_layer = nn.Linear(hidden_dim, z_dim)
        self.logvar_layer = nn.Linear(hidden_dim, z_dim)
        
        # Decoder: p(y|z)
        self.decoder = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.z_dim = z_dim
        
    def encode(self, x):
        """Encode input to latent parameters"""
        h = self.encoder(x)
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Decode latent to output"""
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        y_pred = self.decode(z)
        return y_pred, mu, logvar, z

class VIBTrainer:
    """VIB 모델 훈련 클래스"""
    
    def __init__(self, model, beta=1e-3, lr=1e-3):
        self.model = model
        self.beta = beta  # Information bottleneck parameter
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.losses = []
        
    def vib_loss(self, y_pred, y_true, mu, logvar):
        """VIB 손실 함수"""
        # Reconstruction loss
        recon_loss = F.mse_loss(y_pred, y_true)
        
        # KL divergence loss: D_KL(q(z|x) || p(z))
        # Assuming p(z) = N(0, I)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss /= y_true.size(0)  # Normalize by batch size
        
        # Total VIB loss
        total_loss = recon_loss + self.beta * kl_loss
        
        return total_loss, recon_loss, kl_loss
    
    def train_epoch(self, dataloader):
        """한 에포크 훈련"""
        self.model.train()
        total_loss = 0
        total_recon = 0
        total_kl = 0
        
        for batch_x, batch_y in dataloader:
            y_pred, mu, logvar, z = self.model(batch_x)
            loss, recon_loss, kl_loss = self.vib_loss(y_pred, batch_y, mu, logvar)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
        
        num_batches = len(dataloader)
        return total_loss/num_batches, total_recon/num_batches, total_kl/num_batches

class InformationTheoreticFeatureSelection:
    """정보 이론 기반 특성 선택"""
    
    def __init__(self):
        self.selected_features = []
        self.mi_scores = {}
        
    def mutual_information_score(self, X, y, feature_idx):
        """특성과 타겟 간의 상호 정보량 계산"""
        feature = X[:, feature_idx].reshape(-1, 1)
        
        # 연속 변수에 대한 상호 정보량 추정
        mi_score = mutual_info_regression(feature, y, random_state=42)[0]
        return mi_score
    
    def conditional_mutual_information(self, X, y, feature_idx, selected_features):
        """조건부 상호 정보량 추정 (단순화된 버전)"""
        if not selected_features:
            return self.mutual_information_score(X, y, feature_idx)
        
        # 이미 선택된 특성들과의 중복 정보 고려
        base_mi = self.mutual_information_score(X, y, feature_idx)
        
        # 선택된 특성들과의 상관성 페널티
        redundancy_penalty = 0
        for selected_idx in selected_features:
            feature_corr = np.corrcoef(X[:, feature_idx], X[:, selected_idx])[0, 1]
            redundancy_penalty += abs(feature_corr) * base_mi * 0.5
        
        return max(0, base_mi - redundancy_penalty)
    
    def mrmr_selection(self, X, y, k=10):
        """
        Minimum Redundancy Maximum Relevance (mRMR) 특성 선택
        """
        n_features = X.shape[1]
        selected_features = []
        
        # 모든 특성의 상호 정보량 계산
        all_mi_scores = []
        for i in range(n_features):
            mi_score = self.mutual_information_score(X, y, i)
            all_mi_scores.append((i, mi_score))
        
        # 첫 번째 특성: 최대 상호 정보량
        first_feature = max(all_mi_scores, key=lambda x: x[1])
        selected_features.append(first_feature[0])
        self.mi_scores[first_feature[0]] = first_feature[1]
        
        # 나머지 특성들 선택
        for _ in range(min(k-1, n_features-1)):
            best_score = -np.inf
            best_feature = None
            
            for i in range(n_features):
                if i not in selected_features:
                    # 조건부 상호 정보량 계산
                    cmi_score = self.conditional_mutual_information(X, y, i, selected_features)
                    
                    if cmi_score > best_score:
                        best_score = cmi_score
                        best_feature = i
            
            if best_feature is not None:
                selected_features.append(best_feature)
                self.mi_scores[best_feature] = best_score
        
        self.selected_features = selected_features
        return selected_features

class CausalRepresentationLearning:
    """인과적 표현 학습"""
    
    def __init__(self, latent_dim, observed_dim):
        self.latent_dim = latent_dim
        self.observed_dim = observed_dim
        
    def generate_scm_data(self, n_samples=1000):
        """구조적 인과 모델 (SCM) 데이터 생성"""
        # 잠재 인과 변수들
        z1 = np.random.normal(0, 1, n_samples)
        z2 = np.random.normal(0, 1, n_samples)
        z3 = 0.5 * z1 + 0.3 * z2 + np.random.normal(0, 0.5, n_samples)
        
        # 관측 변수들 (잠재 변수들의 혼합)
        A = np.random.randn(self.observed_dim, 3)  # 혼합 행렬
        latent_vars = np.column_stack([z1, z2, z3])
        observed_vars = latent_vars @ A.T + np.random.normal(0, 0.1, (n_samples, self.observed_dim))
        
        return observed_vars, latent_vars, A
    
    def ica_estimation(self, X, max_iter=1000, tol=1e-6):
        """독립 성분 분석 (ICA)를 통한 인과 변수 추정"""
        # 데이터 중심화 및 백화
        X_centered = X - np.mean(X, axis=0)
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        X_whitened = U @ np.diag(1/np.sqrt(S + 1e-8))
        
        # FastICA 알고리즘
        n_components = min(self.latent_dim, X.shape[1])
        W = np.random.randn(n_components, n_components)
        W = W / np.linalg.norm(W, axis=1, keepdims=True)
        
        for iteration in range(max_iter):
            W_old = W.copy()
            
            # FastICA 업데이트
            for i in range(n_components):
                w = W[i, :]
                
                # Negentropy 기반 대비 함수 (tanh)
                wx = X_whitened @ w
                g_wx = np.tanh(wx)
                g_prime_wx = 1 - g_wx**2
                
                # 업데이트 규칙
                w_new = np.mean(X_whitened * g_wx[:, np.newaxis], axis=0) - np.mean(g_prime_wx) * w
                
                # 직교화
                w_new = w_new - W[:i, :].T @ (W[:i, :] @ w_new)
                w_new = w_new / (np.linalg.norm(w_new) + 1e-8)
                W[i, :] = w_new
            
            # 수렴 확인
            if np.max(np.abs(np.abs(np.diag(W @ W_old.T)) - 1)) < tol:
                break
        
        # 독립 성분 추출
        S_estimated = X_whitened @ W.T
        
        return S_estimated, W

class InformationBottleneckClustering:
    """정보 병목 이론 기반 클러스터링"""
    
    def __init__(self, n_clusters, beta=1.0):
        self.n_clusters = n_clusters
        self.beta = beta  # 정보 병목 파라미터
        self.cluster_centers = None
        self.cluster_assignments = None
        
    def fit(self, X, max_iter=100, tol=1e-4):
        """정보 병목 클러스터링 수행"""
        n_samples, n_features = X.shape
        
        # 클러스터 중심 초기화
        idx = np.random.choice(n_samples, self.n_clusters, replace=False)
        self.cluster_centers = X[idx].copy()
        
        for iteration in range(max_iter):
            old_centers = self.cluster_centers.copy()
            
            # E-step: 클러스터 할당 확률 계산
            distances = np.array([[np.linalg.norm(x - center) 
                                 for center in self.cluster_centers] 
                                for x in X])
            
            # 정보 병목을 고려한 소프트 할당
            exp_neg_beta_dist = np.exp(-self.beta * distances**2)
            assignment_probs = exp_neg_beta_dist / np.sum(exp_neg_beta_dist, axis=1, keepdims=True)
            
            # M-step: 클러스터 중심 업데이트
            for k in range(self.n_clusters):
                weights = assignment_probs[:, k]
                if np.sum(weights) > 0:
                    self.cluster_centers[k] = np.sum(X * weights[:, np.newaxis], axis=0) / np.sum(weights)
            
            # 수렴 확인
            center_shift = np.max(np.linalg.norm(self.cluster_centers - old_centers, axis=1))
            if center_shift < tol:
                break
        
        # 최종 클러스터 할당
        distances = np.array([[np.linalg.norm(x - center) 
                             for center in self.cluster_centers] 
                            for x in X])
        self.cluster_assignments = np.argmin(distances, axis=1)
        
        return self.cluster_assignments
    
    def information_criterion(self, X):
        """정보 이론적 클러스터링 품질 평가"""
        if self.cluster_assignments is None:
            return None
        
        # 클러스터 내 분산 (압축 측면)
        within_cluster_variance = 0
        for k in range(self.n_clusters):
            cluster_mask = (self.cluster_assignments == k)
            if np.sum(cluster_mask) > 0:
                cluster_data = X[cluster_mask]
                within_cluster_variance += np.var(cluster_data)
        
        # 클러스터 간 분리도 (정보 보존 측면)
        between_cluster_variance = np.var(self.cluster_centers, axis=0).sum()
        
        # 정보 병목 기준
        information_criterion = between_cluster_variance - self.beta * within_cluster_variance
        
        return information_criterion

class ExplainableAIInformationMetrics:
    """설명 가능한 AI를 위한 정보 이론적 메트릭"""
    
    def __init__(self):
        self.feature_importance_scores = {}
        
    def shapley_information_value(self, model, X, feature_idx, n_samples=100):
        """샤플리 값의 정보 이론적 변형"""
        n_features = X.shape[1]
        feature_indices = list(range(n_features))
        feature_indices.remove(feature_idx)
        
        shapley_values = []
        
        for _ in range(n_samples):
            # 무작위 특성 순열 생성
            permutation = np.random.permutation(feature_indices)
            
            # 현재 특성 이전과 이후의 성능 비교
            features_without = permutation
            features_with = np.concatenate([permutation, [feature_idx]])
            
            # 각 특성 집합에 대한 모델 예측
            X_without = X[:, features_without]
            X_with = X[:, features_with]
            
            # 정보 기여도 계산 (예측 엔트로피 변화)
            pred_without = model.predict_proba(X_without) if hasattr(model, 'predict_proba') else model.predict(X_without)
            pred_with = model.predict_proba(X_with) if hasattr(model, 'predict_proba') else model.predict(X_with)
            
            # 엔트로피 차이 계산
            if len(pred_without.shape) > 1 and pred_without.shape[1] > 1:
                entropy_without = -np.sum(pred_without * np.log(pred_without + 1e-8), axis=1).mean()
                entropy_with = -np.sum(pred_with * np.log(pred_with + 1e-8), axis=1).mean()
            else:
                # 회귀 모델의 경우
                entropy_without = np.var(pred_without)
                entropy_with = np.var(pred_with)
            
            information_gain = entropy_without - entropy_with
            shapley_values.append(information_gain)
        
        return np.mean(shapley_values)
    
    def feature_interaction_information(self, X, y, feature_i, feature_j):
        """특성 간 상호작용 정보량"""
        # 개별 특성들의 상호 정보량
        mi_i = mutual_info_regression(X[:, [feature_i]], y)[0]
        mi_j = mutual_info_regression(X[:, [feature_j]], y)[0]
        
        # 결합 특성의 상호 정보량
        mi_ij = mutual_info_regression(X[:, [feature_i, feature_j]], y)[0]
        
        # 상호작용 정보량 = I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y)
        interaction_info = mi_ij - mi_i - mi_j
        
        return interaction_info
    
    def model_complexity_analysis(self, model, X, y):
        """모델 복잡도의 정보 이론적 분석"""
        # 모델 예측
        if hasattr(model, 'predict_proba'):
            predictions = model.predict_proba(X)
            # 예측 엔트로피 (모델 불확실성)
            pred_entropy = -np.sum(predictions * np.log(predictions + 1e-8), axis=1).mean()
        else:
            predictions = model.predict(X)
            pred_entropy = np.var(predictions)
        
        # 타겟 엔트로피
        if len(np.unique(y)) < 10:  # 분류 문제
            _, counts = np.unique(y, return_counts=True)
            probs = counts / len(y)
            target_entropy = -np.sum(probs * np.log(probs + 1e-8))
        else:  # 회귀 문제
            target_entropy = np.var(y)
        
        # 정보 효율성
        information_efficiency = 1 - (pred_entropy / target_entropy) if target_entropy > 0 else 0
        
        return {
            'prediction_entropy': pred_entropy,
            'target_entropy': target_entropy,
            'information_efficiency': information_efficiency
        }

class FederatedLearningPrivacy:
    """연합 학습에서의 정보 이론적 프라이버시 보장"""
    
    def __init__(self, epsilon_dp=1.0, sensitivity=1.0):
        self.epsilon_dp = epsilon_dp  # 차분 프라이버시 파라미터
        self.sensitivity = sensitivity
        
    def add_gaussian_noise(self, data, sensitivity=None):
        """가우시안 노이즈 추가 (차분 프라이버시)"""
        if sensitivity is None:
            sensitivity = self.sensitivity
            
        # 가우시안 메커니즘을 위한 노이즈 스케일
        sigma = np.sqrt(2 * np.log(1.25)) * sensitivity / self.epsilon_dp
        noise = np.random.normal(0, sigma, data.shape)
        
        return data + noise
    
    def local_differential_privacy(self, data, epsilon_local=1.0):
        """로컬 차분 프라이버시"""
        # 랜덤화된 응답 메커니즘
        p = np.exp(epsilon_local) / (np.exp(epsilon_local) + 1)
        
        # 이진 데이터에 대한 랜덤화
        if data.dtype == bool or np.all(np.isin(data, [0, 1])):
            noisy_data = np.random.binomial(1, p, data.shape) if np.random.random() < 0.5 else data
        else:
            # 연속 데이터에 대한 라플라스 노이즈
            noisy_data = data + np.random.laplace(0, self.sensitivity/epsilon_local, data.shape)
        
        return noisy_data
    
    def information_leakage_bound(self, original_data, noisy_data):
        """정보 누출 상한 계산"""
        # 원본과 노이즈가 추가된 데이터 간의 상호 정보량 추정
        # 이산화를 통한 근사
        n_bins = min(50, len(original_data) // 10)
        
        # 히스토그램 기반 상호 정보량 계산
        hist_2d, x_edges, y_edges = np.histogram2d(
            original_data.flatten(), 
            noisy_data.flatten(), 
            bins=n_bins
        )
        
        # 정규화
        hist_2d = hist_2d / np.sum(hist_2d)
        
        # 주변 분포
        px = np.sum(hist_2d, axis=1)
        py = np.sum(hist_2d, axis=0)
        
        # 상호 정보량 계산
        mutual_info = 0
        for i in range(len(px)):
            for j in range(len(py)):
                if hist_2d[i, j] > 0 and px[i] > 0 and py[j] > 0:
                    mutual_info += hist_2d[i, j] * np.log(hist_2d[i, j] / (px[i] * py[j]))
        
        return mutual_info
    
    def privacy_utility_tradeoff(self, data, epsilon_range):
        """프라이버시-유용성 트레이드오프 분석"""
        results = []
        
        for eps in epsilon_range:
            # 노이즈 추가
            noisy_data = self.add_gaussian_noise(data, self.sensitivity)
            
            # 정보 누출량
            info_leakage = self.information_leakage_bound(data, noisy_data)
            
            # 유용성 측정 (원본과의 MSE)
            utility_loss = np.mean((data - noisy_data)**2)
            
            results.append({
                'epsilon': eps,
                'information_leakage': info_leakage,
                'utility_loss': utility_loss
            })
        
        return results

def demonstrate_mine_estimation():
    """MINE 상호 정보량 추정 데모"""
    print("=== MINE (Mutual Information Neural Estimation) 데모 ===")
    
    # 상관관계가 있는 데이터 생성
    n_samples = 2000
    x = torch.randn(n_samples, 2)
    
    # y = f(x) + noise (비선형 관계)
    y = torch.sin(x[:, 0:1]) + 0.5 * x[:, 1:2]**2 + 0.1 * torch.randn(n_samples, 1)
    
    # MINE 훈련
    mine_trainer = MINETrainer(x_dim=2, y_dim=1, hidden_dim=64)
    estimated_mi = mine_trainer.train(x, y, epochs=500, batch_size=128)
    
    print(f"추정된 상호 정보량: {estimated_mi:.4f}")
    
    # 이론적 상호 정보량 (참고용)
    # 가우시안 분포의 경우 MI = -0.5 * log(det(Sigma_y|x))
    correlation = np.corrcoef(x.numpy()[:, 0], y.numpy().flatten())[0, 1]
    theoretical_mi_approx = -0.5 * np.log(1 - correlation**2)
    print(f"근사 이론적 상호 정보량: {theoretical_mi_approx:.4f}")
    
    # 훈련 과정 시각화
    plt.figure(figsize=(10, 6))
    plt.plot(mine_trainer.mi_estimates)
    plt.xlabel('Training Steps')
    plt.ylabel('MI Estimate')
    plt.title('MINE Training Progress')
    plt.grid(True)
    plt.show()

def demonstrate_vib():
    """Variational Information Bottleneck 데모"""
    print("\n=== Variational Information Bottleneck (VIB) 데모 ===")
    
    # 회귀 데이터 생성
    X, y = make_regression(n_samples=1000, n_features=20, noise=0.1, random_state=42)
    X = torch.FloatTensor(X)
    y = torch.FloatTensor(y).unsqueeze(1)
    
    # 훈련/테스트 분할
    train_size = int(0.8 * len(X))
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # VIB 모델 생성
    vib_model = VariationalInformationBottleneck(
        input_dim=20, z_dim=5, output_dim=1, hidden_dim=64
    )
    
    # 훈련
    trainer = VIBTrainer(vib_model, beta=1e-3)
    
    # 데이터로더 생성
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    losses = []
    for epoch in range(100):
        loss, recon_loss, kl_loss = trainer.train_epoch(train_loader)
        losses.append([loss, recon_loss, kl_loss])
        
        if epoch % 20 == 0:
            print(f"Epoch {epoch}: Total Loss = {loss:.4f}, Recon = {recon_loss:.4f}, KL = {kl_loss:.4f}")
    
    # 테스트 성능 평가
    vib_model.eval()
    with torch.no_grad():
        y_pred, mu, logvar, z = vib_model(X_test)
        test_mse = F.mse_loss(y_pred, y_test).item()
        print(f"테스트 MSE: {test_mse:.4f}")
        print(f"잠재 표현 차원: {z.shape[1]}")
    
    # 손실 함수 시각화
    losses = np.array(losses)
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.plot(losses[:, 0])
    plt.title('Total Loss')
    plt.xlabel('Epoch')
    
    plt.subplot(1, 3, 2)
    plt.plot(losses[:, 1])
    plt.title('Reconstruction Loss')
    plt.xlabel('Epoch')
    
    plt.subplot(1, 3, 3)
    plt.plot(losses[:, 2])
    plt.title('KL Divergence')
    plt.xlabel('Epoch')
    
    plt.tight_layout()
    plt.show()

def demonstrate_feature_selection():
    """정보 이론 기반 특성 선택 데모"""
    print("\n=== 정보 이론 기반 특성 선택 데모 ===")
    
    # 분류 데이터 생성 (일부 특성은 관련없음)
    X, y = make_classification(
        n_samples=500, n_features=20, n_informative=5, 
        n_redundant=3, n_clusters_per_class=1, random_state=42
    )
    
    # 특성 선택기 생성
    selector = InformationTheoreticFeatureSelection()
    
    # mRMR 특성 선택 수행
    selected_features = selector.mrmr_selection(X, y, k=10)
    
    print(f"선택된 특성들: {selected_features}")
    print("특성별 상호 정보량 점수:")
    for feature_idx, score in selector.mi_scores.items():
        print(f"  Feature {feature_idx}: {score:.4f}")
    
    # 특성 중요도 시각화
    features = list(selector.mi_scores.keys())
    scores = list(selector.mi_scores.values())
    
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(features)), scores)
    plt.xlabel('Selected Features')
    plt.ylabel('Mutual Information Score')
    plt.title('Information-Theoretic Feature Importance')
    plt.xticks(range(len(features)), [f'F{f}' for f in features])
    plt.show()
    
    return selected_features, selector.mi_scores

def demonstrate_causal_representation():
    """인과적 표현 학습 데모"""
    print("\n=== 인과적 표현 학습 데모 ===")
    
    # 인과적 표현 학습 객체 생성
    causal_learner = CausalRepresentationLearning(latent_dim=3, observed_dim=10)
    
    # SCM 데이터 생성
    observed_data, true_latent, mixing_matrix = causal_learner.generate_scm_data(1000)
    
    print(f"관측 데이터 형태: {observed_data.shape}")
    print(f"실제 잠재 변수 형태: {true_latent.shape}")
    
    # ICA를 통한 잠재 변수 추정
    estimated_latent, unmixing_matrix = causal_learner.ica_estimation(observed_data)
    
    print(f"추정된 잠재 변수 형태: {estimated_latent.shape}")
    
    # 복원 품질 평가 (상관관계)
    correlations = []
    for i in range(min(3, estimated_latent.shape[1])):
        max_corr = 0
        for j in range(true_latent.shape[1]):
            corr = abs(np.corrcoef(estimated_latent[:, i], true_latent[:, j])[0, 1])
            max_corr = max(max_corr, corr)
        correlations.append(max_corr)
    
    print("잠재 변수 복원 품질 (최대 상관관계):")
    for i, corr in enumerate(correlations):
        print(f"  성분 {i}: {corr:.4f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 실제 잠재 변수
    for i in range(3):
        axes[0, i].hist(true_latent[:, i], bins=30, alpha=0.7)
        axes[0, i].set_title(f'True Latent {i}')
    
    # 추정된 잠재 변수
    for i in range(min(3, estimated_latent.shape[1])):
        axes[1, i].hist(estimated_latent[:, i], bins=30, alpha=0.7)
        axes[1, i].set_title(f'Estimated Latent {i}')
    
    plt.tight_layout()
    plt.show()
    
    return estimated_latent, correlations

def demonstrate_information_clustering():
    """정보 병목 클러스터링 데모"""
    print("\n=== 정보 병목 클러스터링 데모 ===")
    
    # 클러스터링용 데이터 생성
    from sklearn.datasets import make_blobs
    X, true_labels = make_blobs(n_samples=300, centers=4, cluster_std=1.0, random_state=42)
    
    # 정보 병목 클러스터링 수행
    ib_clustering = InformationBottleneckClustering(n_clusters=4, beta=2.0)
    predicted_labels = ib_clustering.fit(X)
    
    # 클러스터링 품질 평가
    info_criterion = ib_clustering.information_criterion(X)
    
    print(f"정보 기준값: {info_criterion:.4f}")
    
    # ARI (Adjusted Rand Index) 계산
    from sklearn.metrics import adjusted_rand_score
    ari_score = adjusted_rand_score(true_labels, predicted_labels)
    print(f"ARI 점수: {ari_score:.4f}")
    
    # 시각화
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(X[:, 0], X[:, 1], c=true_labels, cmap='viridis')
    plt.title('True Clusters')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    
    plt.subplot(1, 2, 2)
    plt.scatter(X[:, 0], X[:, 1], c=predicted_labels, cmap='viridis')
    plt.scatter(ib_clustering.cluster_centers[:, 0], 
                ib_clustering.cluster_centers[:, 1], 
                c='red', marker='x', s=100, linewidths=3)
    plt.title('Information Bottleneck Clustering')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    
    plt.tight_layout()
    plt.show()
    
    return predicted_labels, info_criterion

def demonstrate_explainable_ai():
    """설명 가능한 AI 정보 메트릭 데모"""
    print("\n=== 설명 가능한 AI 정보 메트릭 데모 ===")
    
    # 간단한 분류 데이터와 모델
    X, y = make_classification(n_samples=200, n_features=10, n_informative=5, random_state=42)
    
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)
    
    # 설명 가능성 분석 객체 생성
    explainer = ExplainableAIInformationMetrics()
    
    # 특성별 샤플리 정보값 계산
    print("특성별 샤플리 정보 값:")
    shapley_values = []
    for i in range(min(5, X.shape[1])):  # 처음 5개 특성만
        shap_info = explainer.shapley_information_value(model, X, i, n_samples=50)
        shapley_values.append(shap_info)
        print(f"  Feature {i}: {shap_info:.6f}")
    
    # 특성 간 상호작용 정보 분석
    print("\n특성 간 상호작용 정보:")
    interactions = []
    for i in range(min(3, X.shape[1])):
        for j in range(i+1, min(3, X.shape[1])):
            interaction = explainer.feature_interaction_information(X, y, i, j)
            interactions.append((i, j, interaction))
            print(f"  Features {i}-{j}: {interaction:.6f}")
    
    # 모델 복잡도 분석
    complexity_analysis = explainer.model_complexity_analysis(model, X, y)
    print(f"\n모델 복잡도 분석:")
    print(f"  예측 엔트로피: {complexity_analysis['prediction_entropy']:.4f}")
    print(f"  타겟 엔트로피: {complexity_analysis['target_entropy']:.4f}")
    print(f"  정보 효율성: {complexity_analysis['information_efficiency']:.4f}")
    
    # 시각화
    plt.figure(figsize=(10, 6))
    features = list(range(len(shapley_values)))
    plt.bar(features, shapley_values)
    plt.xlabel('Feature Index')
    plt.ylabel('Shapley Information Value')
    plt.title('Feature Importance via Shapley Information Values')
    plt.show()
    
    return shapley_values, interactions, complexity_analysis

def demonstrate_privacy_preservation():
    """연합 학습 프라이버시 보장 데모"""
    print("\n=== 연합 학습 프라이버시 보장 데모 ===")
    
    # 민감한 데이터 시뮬레이션
    np.random.seed(42)
    sensitive_data = np.random.normal(50, 15, 1000)  # 예: 소득 데이터
    
    # 프라이버시 보장 객체 생성
    privacy_protector = FederatedLearningPrivacy(epsilon_dp=1.0, sensitivity=2.0)
    
    # 차분 프라이버시 적용
    noisy_data = privacy_protector.add_gaussian_noise(sensitive_data)
    
    # 로컬 차분 프라이버시 적용
    local_private_data = privacy_protector.local_differential_privacy(
        (sensitive_data > 50).astype(int), epsilon_local=1.0
    )
    
    # 정보 누출량 계산
    info_leakage = privacy_protector.information_leakage_bound(sensitive_data, noisy_data)
    print(f"정보 누출량: {info_leakage:.6f}")
    
    # 프라이버시-유용성 트레이드오프 분석
    epsilon_range = [0.1, 0.5, 1.0, 2.0, 5.0]
    tradeoff_results = privacy_protector.privacy_utility_tradeoff(sensitive_data, epsilon_range)
    
    print("\n프라이버시-유용성 트레이드오프:")
    for result in tradeoff_results:
        print(f"  ε={result['epsilon']}: 누출={result['information_leakage']:.6f}, "
              f"유용성 손실={result['utility_loss']:.4f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 원본 vs 노이즈 데이터
    axes[0, 0].hist(sensitive_data, bins=30, alpha=0.7, label='Original')
    axes[0, 0].hist(noisy_data, bins=30, alpha=0.7, label='Noisy')
    axes[0, 0].set_title('Original vs Noisy Data')
    axes[0, 0].legend()
    
    # 로컬 차분 프라이버시
    axes[0, 1].hist((sensitive_data > 50).astype(int), bins=2, alpha=0.7, label='Original')
    axes[0, 1].hist(local_private_data, bins=2, alpha=0.7, label='Local DP')
    axes[0, 1].set_title('Local Differential Privacy')
    axes[0, 1].legend()
    
    # 프라이버시-유용성 트레이드오프
    epsilons = [r['epsilon'] for r in tradeoff_results]
    leakages = [r['information_leakage'] for r in tradeoff_results]
    utilities = [r['utility_loss'] for r in tradeoff_results]
    
    axes[1, 0].plot(epsilons, leakages, 'o-')
    axes[1, 0].set_xlabel('Privacy Parameter (ε)')
    axes[1, 0].set_ylabel('Information Leakage')
    axes[1, 0].set_title('Privacy vs Information Leakage')
    
    axes[1, 1].plot(epsilons, utilities, 'o-')
    axes[1, 1].set_xlabel('Privacy Parameter (ε)')
    axes[1, 1].set_ylabel('Utility Loss')
    axes[1, 1].set_title('Privacy vs Utility Loss')
    
    plt.tight_layout()
    plt.show()
    
    return tradeoff_results, info_leakage

def main():
    """전체 데모 실행"""
    print("Day 34: 정보 이론과 머신러닝 통합 구현")
    print("=" * 60)
    
    # 각 데모 실행
    demonstrate_mine_estimation()
    demonstrate_vib()
    demonstrate_feature_selection()
    demonstrate_causal_representation()
    demonstrate_information_clustering()
    demonstrate_explainable_ai()
    demonstrate_privacy_preservation()
    
    print("\n" + "=" * 60)
    print("Day 34 구현 완료!")
    print("정보 이론과 머신러닝의 다양한 응용을 성공적으로 구현했습니다.")

if __name__ == "__main__":
    main()