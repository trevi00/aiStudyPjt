"""
Day 35: Week 5 종합 프로젝트 - 정보 이론 통합 응용 구현
Information Theory Comprehensive Integration Project Implementation

이 파일은 Week 5의 모든 정보 이론 개념을 통합하여 실제 다중 모달 데이터 분석 시스템을 구현합니다.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, make_regression, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, mean_squared_error, adjusted_rand_score
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif
import pandas as pd
import networkx as nx
from collections import defaultdict, Counter
from scipy import stats
from scipy.optimize import minimize
from scipy.special import digamma, gamma
import warnings
warnings.filterwarnings('ignore')

# Week 5에서 구현한 모든 핵심 클래스들을 통합
class InformationTheoryFramework:
    """정보 이론 통합 프레임워크"""
    
    def __init__(self):
        self.components = {
            'entropy_analyzer': EntropyAnalyzer(),
            'mutual_info_estimator': MutualInformationEstimator(),
            'vib_system': VIBSystem(),
            'causal_discoverer': CausalDiscoverer(),
            'privacy_guardian': PrivacyGuardian(),
            'explainer': InformationExplainer()
        }
        
        # 전역 설정
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.random_state = 42
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)

class MultiModalDataGenerator:
    """다중 모달 데이터 생성기"""
    
    def __init__(self, n_samples=1000, random_state=42):
        self.n_samples = n_samples
        self.random_state = random_state
        np.random.seed(random_state)
        
    def generate_customer_behavior_data(self):
        """고객 행동 다중 모달 데이터 생성"""
        # 기본 고객 특성 (인구통계학적)
        age = np.random.normal(35, 12, self.n_samples)
        income = np.random.lognormal(10, 0.5, self.n_samples)
        education_level = np.random.choice([0, 1, 2, 3], self.n_samples, p=[0.2, 0.3, 0.3, 0.2])
        
        # 텍스트 데이터 시뮬레이션 (리뷰 감정 점수)
        review_sentiment = 2 + 0.3 * (income / 50000) + 0.2 * education_level + np.random.normal(0, 0.5, self.n_samples)
        review_length = np.random.poisson(50 + 10 * education_level, self.n_samples)
        review_frequency = np.random.poisson(5 + 0.1 * age, self.n_samples)
        
        # 이미지 데이터 시뮬레이션 (사용자 프로필 이미지 특성)
        image_brightness = np.random.beta(2, 3, self.n_samples)  # 밝기
        image_complexity = np.random.gamma(2, 2, self.n_samples)  # 복잡도
        color_diversity = np.random.uniform(0, 1, self.n_samples)  # 색상 다양성
        
        # 행동 데이터 (클릭, 구매 패턴)
        daily_clicks = np.random.negative_binomial(10, 0.3, self.n_samples)
        session_duration = np.random.exponential(15, self.n_samples)  # 분 단위
        page_depth = np.random.poisson(3, self.n_samples)
        
        # 타겟 변수: 구매 확률 (복잡한 비선형 관계)
        purchase_prob = (
            0.3 * np.tanh((income - 50000) / 20000) +
            0.2 * (review_sentiment - 2) +
            0.15 * np.log1p(daily_clicks) +
            0.1 * (image_complexity / 5) +
            0.25 * np.tanh(session_duration / 10) +
            np.random.normal(0, 0.1, self.n_samples)
        )
        
        # 0-1 범위로 정규화
        purchase_prob = (purchase_prob - purchase_prob.min()) / (purchase_prob.max() - purchase_prob.min())
        purchase_binary = (purchase_prob > 0.6).astype(int)
        
        # 데이터 구성
        data = {
            # 수치 데이터 (인구통계학적)
            'numerical': np.column_stack([age, income, education_level]),
            
            # 텍스트 데이터 특성
            'text': np.column_stack([review_sentiment, review_length, review_frequency]),
            
            # 이미지 데이터 특성
            'image': np.column_stack([image_brightness, image_complexity, color_diversity]),
            
            # 행동 데이터
            'behavior': np.column_stack([daily_clicks, session_duration, page_depth]),
            
            # 타겟
            'target_continuous': purchase_prob,
            'target_binary': purchase_binary
        }
        
        return data

class EntropyAnalyzer:
    """엔트로피 분석기 (Day 29 통합)"""
    
    def __init__(self):
        self.entropy_cache = {}
    
    def shannon_entropy(self, data, base=2):
        """Shannon 엔트로피 계산"""
        if isinstance(data, torch.Tensor):
            data = data.numpy()
        
        # 연속 데이터는 히스토그램으로 이산화
        if len(np.unique(data)) > 50:
            hist, _ = np.histogram(data, bins=50, density=True)
            hist = hist[hist > 0]  # 0인 구간 제거
            probs = hist / np.sum(hist)
        else:
            unique, counts = np.unique(data, return_counts=True)
            probs = counts / len(data)
        
        # 엔트로피 계산
        if base == 2:
            entropy = -np.sum(probs * np.log2(probs + 1e-12))
        else:
            entropy = -np.sum(probs * np.log(probs + 1e-12))
        
        return entropy
    
    def conditional_entropy(self, X, Y):
        """조건부 엔트로피 H(Y|X) 계산"""
        # X의 각 값에 대해 Y의 조건부 엔트로피 계산
        conditional_entropies = []
        unique_x, counts_x = np.unique(X, return_counts=True)
        probs_x = counts_x / len(X)
        
        for i, x_val in enumerate(unique_x):
            y_given_x = Y[X == x_val]
            h_y_given_x = self.shannon_entropy(y_given_x)
            conditional_entropies.append(probs_x[i] * h_y_given_x)
        
        return np.sum(conditional_entropies)
    
    def multivariate_entropy(self, data_dict):
        """다중 모달 데이터의 결합 엔트로피 분석"""
        results = {}
        
        for modality, data in data_dict.items():
            if modality.startswith('target'):
                continue
                
            if data.ndim == 1:
                results[f'H_{modality}'] = self.shannon_entropy(data)
            else:
                # 각 특성별 엔트로피
                for i in range(data.shape[1]):
                    feature_name = f'{modality}_feat_{i}'
                    results[f'H_{feature_name}'] = self.shannon_entropy(data[:, i])
                
                # 결합 엔트로피 (PCA로 차원 축소 후 계산)
                from sklearn.decomposition import PCA
                pca = PCA(n_components=1)
                projected = pca.fit_transform(data)
                results[f'H_{modality}_joint'] = self.shannon_entropy(projected.flatten())
        
        return results

class MutualInformationEstimator:
    """상호 정보량 추정기 (Day 30 통합)"""
    
    def __init__(self):
        self.mine_models = {}
    
    def sklearn_mutual_info(self, X, y, discrete_features='auto'):
        """Scikit-learn 기반 상호 정보량 계산"""
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        if len(np.unique(y)) < 10:  # 분류 문제
            mi_scores = mutual_info_classif(X, y, discrete_features=discrete_features, random_state=42)
        else:  # 회귀 문제
            mi_scores = mutual_info_regression(X, y, discrete_features=discrete_features, random_state=42)
        
        return mi_scores
    
    def mine_estimation(self, X, y, epochs=500):
        """MINE 기반 상호 정보량 추정"""
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y)
        
        # MINE 모델 생성
        mine_model = MINENetwork(X.shape[1], y.shape[1])
        optimizer = optim.Adam(mine_model.parameters(), lr=1e-3)
        
        mi_estimates = []
        for epoch in range(epochs):
            # Joint samples
            joint_samples = torch.cat([X_tensor, y_tensor], dim=1)
            
            # Marginal samples (shuffle y)
            y_shuffled = y_tensor[torch.randperm(len(y_tensor))]
            marginal_samples = torch.cat([X_tensor, y_shuffled], dim=1)
            
            # MINE loss
            joint_term = mine_model(joint_samples).mean()
            marginal_term = torch.log(torch.exp(mine_model(marginal_samples)).mean() + 1e-8)
            
            mi_estimate = joint_term - marginal_term
            loss = -mi_estimate
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            mi_estimates.append(mi_estimate.item())
        
        return np.mean(mi_estimates[-50:])  # 마지막 50개 평균
    
    def multimodal_mutual_information(self, data_dict, target_key='target_continuous'):
        """다중 모달 상호 정보 분석"""
        results = {}
        target = data_dict[target_key]
        
        for modality, data in data_dict.items():
            if modality.startswith('target'):
                continue
            
            # 각 모달리티와 타겟 간 상호 정보
            mi_scores = self.sklearn_mutual_info(data, target)
            
            if data.ndim == 1:
                results[f'MI_{modality}_target'] = mi_scores[0]
            else:
                for i, score in enumerate(mi_scores):
                    results[f'MI_{modality}_feat_{i}_target'] = score
                
                # 전체 모달리티의 집합 상호 정보 (PCA 후)
                from sklearn.decomposition import PCA
                pca = PCA(n_components=min(3, data.shape[1]))
                projected = pca.fit_transform(data)
                
                combined_mi = self.sklearn_mutual_info(projected, target)
                results[f'MI_{modality}_combined_target'] = np.sum(combined_mi)
        
        return results

class MINENetwork(nn.Module):
    """MINE 신경망"""
    
    def __init__(self, joint_dim, hidden_dim=64):
        super(MINENetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(joint_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        return self.network(x)

class VIBSystem:
    """변분 정보 병목 시스템 (Day 31-32 통합)"""
    
    def __init__(self):
        self.models = {}
        self.training_history = {}
    
    def create_vib_model(self, input_dims, latent_dim=8, output_dim=1):
        """다중 모달 VIB 모델 생성"""
        return MultiModalVIB(input_dims, latent_dim, output_dim)
    
    def train_vib_model(self, model, data_dict, target, epochs=200, batch_size=64, beta=1e-3):
        """VIB 모델 훈련"""
        # 데이터 준비
        X_list = []
        for modality in ['numerical', 'text', 'image', 'behavior']:
            if modality in data_dict:
                X_list.append(torch.FloatTensor(data_dict[modality]))
        
        y_tensor = torch.FloatTensor(target).unsqueeze(1) if target.ndim == 1 else torch.FloatTensor(target)
        
        # 데이터로더 생성
        dataset = MultiModalDataset(X_list, y_tensor)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # 옵티마이저
        optimizer = optim.Adam(model.parameters(), lr=1e-3)
        
        # 훈련 루프
        losses = {'total': [], 'recon': [], 'kl': []}
        
        for epoch in range(epochs):
            epoch_losses = {'total': 0, 'recon': 0, 'kl': 0}
            
            for batch_X_list, batch_y in dataloader:
                optimizer.zero_grad()
                
                # Forward pass
                y_pred, mu_list, logvar_list = model(batch_X_list)
                
                # Loss calculation
                recon_loss = F.mse_loss(y_pred, batch_y)
                
                kl_loss = 0
                for mu, logvar in zip(mu_list, logvar_list):
                    kl_loss += -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                kl_loss /= len(batch_y)
                
                total_loss = recon_loss + beta * kl_loss
                
                # Backward pass
                total_loss.backward()
                optimizer.step()
                
                # 손실 누적
                epoch_losses['total'] += total_loss.item()
                epoch_losses['recon'] += recon_loss.item()
                epoch_losses['kl'] += kl_loss.item()
            
            # 평균 손실 계산
            for key in epoch_losses:
                epoch_losses[key] /= len(dataloader)
                losses[key].append(epoch_losses[key])
            
            if epoch % 50 == 0:
                print(f"Epoch {epoch}: Total={epoch_losses['total']:.4f}, "
                      f"Recon={epoch_losses['recon']:.4f}, KL={epoch_losses['kl']:.4f}")
        
        return losses

class MultiModalVIB(nn.Module):
    """다중 모달 VIB 모델"""
    
    def __init__(self, input_dims, latent_dim=8, output_dim=1):
        super(MultiModalVIB, self).__init__()
        self.input_dims = input_dims
        self.latent_dim = latent_dim
        
        # 각 모달리티별 인코더
        self.encoders = nn.ModuleList()
        self.mu_layers = nn.ModuleList()
        self.logvar_layers = nn.ModuleList()
        
        for dim in input_dims:
            encoder = nn.Sequential(
                nn.Linear(dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU()
            )
            self.encoders.append(encoder)
            self.mu_layers.append(nn.Linear(32, latent_dim))
            self.logvar_layers.append(nn.Linear(32, latent_dim))
        
        # 융합 및 디코더
        total_latent_dim = latent_dim * len(input_dims)
        self.decoder = nn.Sequential(
            nn.Linear(total_latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_dim)
        )
    
    def encode(self, x_list):
        """다중 모달 인코딩"""
        mu_list = []
        logvar_list = []
        
        for i, x in enumerate(x_list):
            h = self.encoders[i](x)
            mu = self.mu_layers[i](h)
            logvar = self.logvar_layers[i](h)
            mu_list.append(mu)
            logvar_list.append(logvar)
        
        return mu_list, logvar_list
    
    def reparameterize(self, mu_list, logvar_list):
        """재매개화 트릭"""
        z_list = []
        for mu, logvar in zip(mu_list, logvar_list):
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
            z_list.append(z)
        return z_list
    
    def forward(self, x_list):
        """순전파"""
        mu_list, logvar_list = self.encode(x_list)
        z_list = self.reparameterize(mu_list, logvar_list)
        
        # 잠재 표현 융합
        z_fused = torch.cat(z_list, dim=1)
        y_pred = self.decoder(z_fused)
        
        return y_pred, mu_list, logvar_list

class MultiModalDataset:
    """다중 모달 데이터셋"""
    
    def __init__(self, X_list, y):
        self.X_list = X_list
        self.y = y
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return [X[idx] for X in self.X_list], self.y[idx]

class CausalDiscoverer:
    """인과 관계 발견기 (Day 32-33 통합)"""
    
    def __init__(self):
        self.causal_graph = None
        self.strength_matrix = None
    
    def discover_causal_relationships(self, data_dict, method='pc', alpha=0.05):
        """인과 관계 발견"""
        # 모든 변수를 하나의 행렬로 결합
        all_data = []
        var_names = []
        
        for modality, data in data_dict.items():
            if data.ndim == 1:
                all_data.append(data.reshape(-1, 1))
                var_names.append(modality)
            else:
                all_data.append(data)
                for i in range(data.shape[1]):
                    var_names.append(f'{modality}_{i}')
        
        X = np.concatenate(all_data, axis=1)
        
        # PC 알고리즘 (단순화된 버전)
        n_vars = X.shape[1]
        causal_matrix = np.zeros((n_vars, n_vars))
        
        # 상관관계 기반 초기 그래프
        corr_matrix = np.corrcoef(X.T)
        
        for i in range(n_vars):
            for j in range(i+1, n_vars):
                # 조건부 독립성 테스트 (단순화)
                corr_ij = abs(corr_matrix[i, j])
                if corr_ij > alpha:
                    # 방향성 결정 (상호 정보량 기반)
                    mi_ij = self._conditional_mutual_info(X[:, i], X[:, j])
                    mi_ji = self._conditional_mutual_info(X[:, j], X[:, i])
                    
                    if mi_ij > mi_ji:
                        causal_matrix[i, j] = corr_ij
                    else:
                        causal_matrix[j, i] = corr_ij
        
        self.causal_graph = causal_matrix
        self.var_names = var_names
        
        return causal_matrix, var_names
    
    def _conditional_mutual_info(self, X, Y, Z=None):
        """조건부 상호 정보량 (단순화된 추정)"""
        if Z is None:
            return self._mutual_info_estimate(X, Y)
        else:
            # I(X;Y|Z) = I(X;Y,Z) - I(X;Z)
            mi_xyz = self._mutual_info_estimate(X, np.column_stack([Y, Z]))
            mi_xz = self._mutual_info_estimate(X, Z)
            return mi_xyz - mi_xz
    
    def _mutual_info_estimate(self, X, Y):
        """상호 정보량 추정"""
        from sklearn.feature_selection import mutual_info_regression
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if Y.ndim == 1:
            Y = Y.reshape(-1, 1)
        
        # 다변량인 경우 첫 번째 주성분 사용
        if Y.shape[1] > 1:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=1)
            Y = pca.fit_transform(Y)
        
        return mutual_info_regression(X, Y.ravel())[0]
    
    def visualize_causal_graph(self, threshold=0.1):
        """인과 그래프 시각화"""
        if self.causal_graph is None:
            return
        
        G = nx.DiGraph()
        
        # 노드 추가
        for i, name in enumerate(self.var_names):
            G.add_node(i, label=name)
        
        # 엣지 추가
        for i in range(len(self.var_names)):
            for j in range(len(self.var_names)):
                if abs(self.causal_graph[i, j]) > threshold:
                    G.add_edge(i, j, weight=self.causal_graph[i, j])
        
        # 시각화
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        # 노드 그리기
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                              node_size=1000, alpha=0.7)
        
        # 엣지 그리기
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos, edgelist=edges, width=np.array(weights)*5,
                              edge_color='gray', arrows=True, arrowsize=20)
        
        # 라벨 그리기
        labels = {i: self.var_names[i][:10] for i in range(len(self.var_names))}
        nx.draw_networkx_labels(G, pos, labels, font_size=8)
        
        plt.title("Discovered Causal Graph")
        plt.axis('off')
        plt.tight_layout()
        plt.show()
        
        return G

class PrivacyGuardian:
    """프라이버시 보호 시스템 (Day 34 통합)"""
    
    def __init__(self, epsilon=1.0, delta=1e-5):
        self.epsilon = epsilon  # 차분 프라이버시 파라미터
        self.delta = delta
        self.privacy_budget_used = 0
        
    def add_laplace_noise(self, data, sensitivity):
        """라플라스 노이즈 추가"""
        if self.privacy_budget_used >= self.epsilon:
            raise ValueError("Privacy budget exhausted!")
        
        scale = sensitivity / self.epsilon
        noise = np.random.laplace(0, scale, data.shape)
        
        self.privacy_budget_used += self.epsilon / 10  # 예산 일부 사용
        return data + noise
    
    def add_gaussian_noise(self, data, sensitivity):
        """가우시안 노이즈 추가"""
        if self.privacy_budget_used >= self.epsilon:
            raise ValueError("Privacy budget exhausted!")
        
        # Gaussian mechanism
        sigma = np.sqrt(2 * np.log(1.25 / self.delta)) * sensitivity / self.epsilon
        noise = np.random.normal(0, sigma, data.shape)
        
        self.privacy_budget_used += self.epsilon / 10
        return data + noise
    
    def exponential_mechanism(self, candidates, utility_func, sensitivity):
        """지수 메커니즘"""
        utilities = np.array([utility_func(c) for c in candidates])
        
        # 확률 계산
        exp_utilities = np.exp(self.epsilon * utilities / (2 * sensitivity))
        probabilities = exp_utilities / np.sum(exp_utilities)
        
        # 샘플링
        chosen_idx = np.random.choice(len(candidates), p=probabilities)
        
        self.privacy_budget_used += self.epsilon / 10
        return candidates[chosen_idx]
    
    def privacy_preserving_training(self, model, dataloader, epochs=100):
        """차분 프라이버시를 보장하는 모델 훈련"""
        optimizer = optim.SGD(model.parameters(), lr=0.01)
        
        # DP-SGD 파라미터
        C = 1.0  # 클리핑 임계값
        sigma = 1.0  # 노이즈 스케일
        
        for epoch in range(epochs):
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                
                # Forward pass
                outputs = model(batch_X)
                loss = F.mse_loss(outputs, batch_y)
                
                # Backward pass
                loss.backward()
                
                # 그래디언트 클리핑
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad = torch.clamp(param.grad, -C, C)
                        
                        # 노이즈 추가
                        noise = torch.normal(0, sigma * C, param.grad.shape)
                        param.grad += noise
                
                optimizer.step()
        
        return model
    
    def measure_privacy_leakage(self, original_data, private_data):
        """프라이버시 누출량 측정"""
        # 상호 정보량 기반 누출 측정
        from sklearn.feature_selection import mutual_info_regression
        
        if original_data.ndim == 1:
            original_data = original_data.reshape(-1, 1)
        if private_data.ndim == 1:
            private_data = private_data.reshape(-1, 1)
        
        # 상호 정보량 계산
        mi_leakage = mutual_info_regression(original_data, private_data.ravel())[0]
        
        return min(mi_leakage, np.log2(len(original_data)))  # 상한 적용

class InformationExplainer:
    """정보 이론 기반 설명 시스템"""
    
    def __init__(self):
        self.explanations = {}
    
    def compute_feature_information_gain(self, X, y, feature_idx):
        """특성의 정보 획득량 계산"""
        # 전체 엔트로피
        total_entropy = self._entropy(y)
        
        # 특성에 따른 조건부 엔트로피
        feature_values = X[:, feature_idx]
        unique_values = np.unique(feature_values)
        
        conditional_entropy = 0
        for value in unique_values:
            mask = (feature_values == value)
            subset_y = y[mask]
            p_subset = len(subset_y) / len(y)
            conditional_entropy += p_subset * self._entropy(subset_y)
        
        information_gain = total_entropy - conditional_entropy
        return information_gain
    
    def _entropy(self, y):
        """엔트로피 계산"""
        if len(np.unique(y)) < 10:  # 분류 문제
            _, counts = np.unique(y, return_counts=True)
            probs = counts / len(y)
            return -np.sum(probs * np.log2(probs + 1e-12))
        else:  # 회귀 문제 - 분산 기반 엔트로피 근사
            return 0.5 * np.log2(2 * np.pi * np.e * np.var(y))
    
    def explain_model_predictions(self, model, X, feature_names):
        """모델 예측의 정보 이론적 설명"""
        explanations = {}
        
        # 기준 예측
        base_pred = model.predict(X)
        
        for i, feature_name in enumerate(feature_names):
            # 특성 제거 후 예측
            X_modified = X.copy()
            X_modified[:, i] = np.mean(X[:, i])  # 평균값으로 대체
            
            modified_pred = model.predict(X_modified)
            
            # 예측 변화의 정보량
            pred_change = np.abs(base_pred - modified_pred)
            info_contribution = np.mean(pred_change) / np.std(base_pred)
            
            explanations[feature_name] = info_contribution
        
        return explanations

class ComprehensiveInformationSystem:
    """종합 정보 분석 시스템"""
    
    def __init__(self):
        self.framework = InformationTheoryFramework()
        self.results = {}
        
    def analyze_multimodal_data(self, data_dict, target_key='target_continuous'):
        """다중 모달 데이터 종합 분석"""
        print("=== 종합 정보 이론 분석 시작 ===\n")
        
        # 1. 엔트로피 분석
        print("1. 엔트로피 분석...")
        entropy_analyzer = self.framework.components['entropy_analyzer']
        entropy_results = entropy_analyzer.multivariate_entropy(data_dict)
        self.results['entropy'] = entropy_results
        
        print("주요 엔트로피 결과:")
        for key, value in list(entropy_results.items())[:5]:
            print(f"  {key}: {value:.4f}")
        
        # 2. 상호 정보 분석
        print("\n2. 상호 정보 분석...")
        mi_estimator = self.framework.components['mutual_info_estimator']
        mi_results = mi_estimator.multimodal_mutual_information(data_dict, target_key)
        self.results['mutual_info'] = mi_results
        
        print("주요 상호 정보 결과:")
        for key, value in sorted(mi_results.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"  {key}: {value:.4f}")
        
        # 3. VIB 모델 훈련
        print("\n3. VIB 모델 훈련...")
        vib_system = self.framework.components['vib_system']
        
        input_dims = [data_dict[mod].shape[1] for mod in ['numerical', 'text', 'image', 'behavior']]
        vib_model = vib_system.create_vib_model(input_dims, latent_dim=4)
        
        target = data_dict[target_key]
        vib_losses = vib_system.train_vib_model(vib_model, data_dict, target, epochs=100)
        self.results['vib'] = {'model': vib_model, 'losses': vib_losses}
        
        print(f"VIB 훈련 완료. 최종 손실: {vib_losses['total'][-1]:.4f}")
        
        # 4. 인과 관계 발견
        print("\n4. 인과 관계 발견...")
        causal_discoverer = self.framework.components['causal_discoverer']
        causal_matrix, var_names = causal_discoverer.discover_causal_relationships(data_dict)
        self.results['causal'] = {'matrix': causal_matrix, 'names': var_names}
        
        strong_relationships = np.sum(np.abs(causal_matrix) > 0.1)
        print(f"발견된 강한 인과 관계: {strong_relationships}개")
        
        # 5. 프라이버시 분석
        print("\n5. 프라이버시 보존 분석...")
        privacy_guardian = self.framework.components['privacy_guardian']
        
        # 민감한 데이터에 노이즈 추가
        sensitive_data = data_dict['numerical'][:, 1]  # 소득 데이터
        private_data = privacy_guardian.add_gaussian_noise(sensitive_data, sensitivity=1.0)
        
        leakage = privacy_guardian.measure_privacy_leakage(sensitive_data, private_data)
        self.results['privacy'] = {'leakage': leakage, 'epsilon_used': privacy_guardian.privacy_budget_used}
        
        print(f"프라이버시 누출량: {leakage:.4f}, 사용된 예산: {privacy_guardian.privacy_budget_used:.4f}")
        
        # 6. 모델 해석
        print("\n6. 모델 해석...")
        # 간단한 회귀 모델 훈련 (설명을 위해)
        from sklearn.ensemble import RandomForestRegressor
        
        # 모든 특성 결합
        X_combined = np.concatenate([
            data_dict['numerical'], data_dict['text'], 
            data_dict['image'], data_dict['behavior']
        ], axis=1)
        
        rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
        rf_model.fit(X_combined, target)
        
        # 특성 이름 생성
        feature_names = (['num_' + str(i) for i in range(3)] + 
                        ['text_' + str(i) for i in range(3)] +
                        ['img_' + str(i) for i in range(3)] +
                        ['beh_' + str(i) for i in range(3)])
        
        explainer = self.framework.components['explainer']
        explanations = explainer.explain_model_predictions(rf_model, X_combined, feature_names)
        self.results['explanations'] = explanations
        
        print("주요 특성 기여도:")
        for feat, contrib in sorted(explanations.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"  {feat}: {contrib:.4f}")
        
        print("\n=== 종합 분석 완료 ===")
        return self.results
    
    def visualize_results(self):
        """결과 시각화"""
        if not self.results:
            print("분석 결과가 없습니다. 먼저 analyze_multimodal_data를 실행하세요.")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. 엔트로피 분포
        entropy_values = list(self.results['entropy'].values())
        axes[0, 0].hist(entropy_values, bins=20, alpha=0.7)
        axes[0, 0].set_title('Entropy Distribution')
        axes[0, 0].set_xlabel('Entropy')
        axes[0, 0].set_ylabel('Frequency')
        
        # 2. 상호 정보 분포
        mi_values = list(self.results['mutual_info'].values())
        axes[0, 1].hist(mi_values, bins=20, alpha=0.7, color='orange')
        axes[0, 1].set_title('Mutual Information Distribution')
        axes[0, 1].set_xlabel('Mutual Information')
        axes[0, 1].set_ylabel('Frequency')
        
        # 3. VIB 훈련 손실
        vib_losses = self.results['vib']['losses']
        epochs = range(len(vib_losses['total']))
        axes[0, 2].plot(epochs, vib_losses['total'], label='Total')
        axes[0, 2].plot(epochs, vib_losses['recon'], label='Reconstruction')
        axes[0, 2].plot(epochs, vib_losses['kl'], label='KL')
        axes[0, 2].set_title('VIB Training Losses')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].set_ylabel('Loss')
        axes[0, 2].legend()
        
        # 4. 인과 관계 히트맵
        causal_matrix = self.results['causal']['matrix']
        im = axes[1, 0].imshow(causal_matrix, cmap='coolwarm', aspect='auto')
        axes[1, 0].set_title('Causal Relationship Matrix')
        plt.colorbar(im, ax=axes[1, 0])
        
        # 5. 특성 중요도
        explanations = self.results['explanations']
        features = list(explanations.keys())[:10]  # 상위 10개만
        importances = [explanations[f] for f in features]
        
        axes[1, 1].bar(range(len(features)), importances)
        axes[1, 1].set_title('Feature Information Contributions')
        axes[1, 1].set_xlabel('Features')
        axes[1, 1].set_ylabel('Information Contribution')
        axes[1, 1].set_xticks(range(len(features)))
        axes[1, 1].set_xticklabels(features, rotation=45)
        
        # 6. 프라이버시 트레이드오프
        privacy_info = self.results['privacy']
        metrics = ['Leakage', 'Epsilon Used', 'Utility Preserved']
        values = [privacy_info['leakage'], privacy_info['epsilon_used'], 
                 1 - privacy_info['leakage']]  # 유용성 = 1 - 누출량
        
        axes[1, 2].bar(metrics, values, color=['red', 'orange', 'green'])
        axes[1, 2].set_title('Privacy Analysis')
        axes[1, 2].set_ylabel('Value')
        
        plt.tight_layout()
        plt.show()
        
    def generate_comprehensive_report(self):
        """종합 보고서 생성"""
        if not self.results:
            return "분석 결과가 없습니다."
        
        report = []
        report.append("=" * 60)
        report.append("정보 이론 종합 분석 보고서")
        report.append("=" * 60)
        
        # 엔트로피 분석 요약
        entropy_results = self.results['entropy']
        avg_entropy = np.mean(list(entropy_results.values()))
        report.append(f"\n1. 엔트로피 분석")
        report.append(f"   - 평균 엔트로피: {avg_entropy:.4f}")
        report.append(f"   - 최고 엔트로피 특성: {max(entropy_results, key=entropy_results.get)}")
        
        # 상호 정보 분석 요약
        mi_results = self.results['mutual_info']
        best_feature = max(mi_results, key=mi_results.get)
        report.append(f"\n2. 상호 정보 분석")
        report.append(f"   - 최고 상호정보 특성: {best_feature} ({mi_results[best_feature]:.4f})")
        report.append(f"   - 평균 상호정보: {np.mean(list(mi_results.values())):.4f}")
        
        # VIB 분석 요약
        vib_losses = self.results['vib']['losses']
        final_loss = vib_losses['total'][-1]
        final_kl = vib_losses['kl'][-1]
        report.append(f"\n3. 변분 정보 병목 분석")
        report.append(f"   - 최종 총 손실: {final_loss:.4f}")
        report.append(f"   - 최종 KL 발산: {final_kl:.4f}")
        report.append(f"   - 정보 압축률: {final_kl/final_loss:.2%}")
        
        # 인과 관계 분석 요약
        causal_matrix = self.results['causal']['matrix']
        strong_edges = np.sum(np.abs(causal_matrix) > 0.1)
        total_edges = causal_matrix.shape[0] * causal_matrix.shape[1]
        report.append(f"\n4. 인과 관계 분석")
        report.append(f"   - 강한 인과 관계: {strong_edges}/{total_edges} ({strong_edges/total_edges:.2%})")
        
        # 프라이버시 분석 요약
        privacy_info = self.results['privacy']
        report.append(f"\n5. 프라이버시 보존 분석")
        report.append(f"   - 정보 누출량: {privacy_info['leakage']:.4f}")
        report.append(f"   - 사용된 프라이버시 예산: {privacy_info['epsilon_used']:.4f}")
        report.append(f"   - 유용성 보존율: {(1-privacy_info['leakage']):.2%}")
        
        # 모델 해석 요약
        explanations = self.results['explanations']
        top_feature = max(explanations, key=explanations.get)
        report.append(f"\n6. 모델 해석 분석")
        report.append(f"   - 최고 기여 특성: {top_feature} ({explanations[top_feature]:.4f})")
        report.append(f"   - 평균 특성 기여도: {np.mean(list(explanations.values())):.4f}")
        
        report.append("\n" + "=" * 60)
        report.append("분석 완료")
        
        return "\n".join(report)

def main():
    """메인 실행 함수"""
    print("Day 35: 정보 이론 종합 프로젝트 실행")
    print("=" * 60)
    
    # 1. 데이터 생성
    print("1. 다중 모달 데이터 생성...")
    data_generator = MultiModalDataGenerator(n_samples=2000, random_state=42)
    data_dict = data_generator.generate_customer_behavior_data()
    
    print(f"생성된 데이터:")
    for key, value in data_dict.items():
        if hasattr(value, 'shape'):
            print(f"  {key}: {value.shape}")
        else:
            print(f"  {key}: {len(value)} samples")
    
    # 2. 종합 분석 시스템 초기화
    print("\n2. 종합 분석 시스템 초기화...")
    comprehensive_system = ComprehensiveInformationSystem()
    
    # 3. 다중 모달 데이터 분석
    print("\n3. 다중 모달 데이터 종합 분석 실행...")
    results = comprehensive_system.analyze_multimodal_data(data_dict, 'target_continuous')
    
    # 4. 결과 시각화
    print("\n4. 결과 시각화...")
    comprehensive_system.visualize_results()
    
    # 5. 종합 보고서 생성
    print("\n5. 종합 보고서 생성...")
    report = comprehensive_system.generate_comprehensive_report()
    print(report)
    
    # 6. 인과 그래프 시각화
    print("\n6. 인과 관계 그래프 시각화...")
    causal_discoverer = comprehensive_system.framework.components['causal_discoverer']
    causal_discoverer.visualize_causal_graph(threshold=0.05)
    
    print("\n" + "=" * 60)
    print("Day 35 종합 프로젝트 완료!")
    print("정보 이론의 모든 개념을 성공적으로 통합하여 실제 문제에 적용했습니다.")
    
    return comprehensive_system, results

if __name__ == "__main__":
    system, results = main()