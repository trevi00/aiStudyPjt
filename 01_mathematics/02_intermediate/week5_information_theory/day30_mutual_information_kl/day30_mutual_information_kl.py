# Day 30 실습: 상호 정보량과 KL 발산 완전 구현

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from sklearn.datasets import make_classification, make_blobs
from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import NearestNeighbors
import pandas as pd
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# ================================
# 1. 기본 정보 이론 함수들
# ================================

class InformationTheory:
    """정보 이론의 핵심 개념들을 구현하는 클래스"""
    
    @staticmethod
    def entropy_discrete(data, base=2):
        """이산 데이터의 엔트로피 계산"""
        if len(data) == 0:
            return 0
        
        counts = Counter(data)
        total = len(data)
        probabilities = np.array([count / total for count in counts.values()])
        
        # 0 확률 제거
        probabilities = probabilities[probabilities > 0]
        
        if base == 2:
            return -np.sum(probabilities * np.log2(probabilities))
        elif base == np.e:
            return -np.sum(probabilities * np.log(probabilities))
        else:
            return -np.sum(probabilities * np.log(probabilities) / np.log(base))
    
    @staticmethod
    def joint_entropy(X, Y, base=2):
        """결합 엔트로피 H(X,Y) 계산"""
        joint_data = list(zip(X, Y))
        return InformationTheory.entropy_discrete(joint_data, base)
    
    @staticmethod
    def conditional_entropy(X, Y, base=2):
        """조건부 엔트로피 H(X|Y) 계산"""
        h_xy = InformationTheory.joint_entropy(X, Y, base)
        h_y = InformationTheory.entropy_discrete(Y, base)
        return h_xy - h_y
    
    @staticmethod
    def mutual_information_discrete(X, Y, base=2):
        """이산 변수들의 상호 정보량 계산"""
        h_x = InformationTheory.entropy_discrete(X, base)
        h_x_given_y = InformationTheory.conditional_entropy(X, Y, base)
        return h_x - h_x_given_y
    
    @staticmethod
    def kl_divergence_discrete(P, Q, base=2):
        """이산 분포들의 KL 발산 계산"""
        if len(P) != len(Q):
            raise ValueError("P와 Q의 길이가 같아야 합니다")
        
        P = np.array(P)
        Q = np.array(Q)
        
        # 정규화
        P = P / np.sum(P)
        Q = Q / np.sum(Q)
        
        kl = 0
        for i in range(len(P)):
            if P[i] > 0:
                if Q[i] > 0:
                    if base == 2:
                        kl += P[i] * np.log2(P[i] / Q[i])
                    elif base == np.e:
                        kl += P[i] * np.log(P[i] / Q[i])
                    else:
                        kl += P[i] * np.log(P[i] / Q[i]) / np.log(base)
                else:
                    return float('inf')
        return kl
    
    @staticmethod
    def js_divergence(P, Q, weights=None, base=2):
        """Jensen-Shannon 발산 계산"""
        P = np.array(P)
        Q = np.array(Q)
        
        # 정규화
        P = P / np.sum(P)
        Q = Q / np.sum(Q)
        
        if weights is None:
            weights = [0.5, 0.5]
        
        # 혼합 분포 계산
        M = weights[0] * P + weights[1] * Q
        
        kl_pm = InformationTheory.kl_divergence_discrete(P, M, base)
        kl_qm = InformationTheory.kl_divergence_discrete(Q, M, base)
        
        return weights[0] * kl_pm + weights[1] * kl_qm

# ================================
# 2. 연속 분포의 정보 이론
# ================================

class ContinuousInformation:
    """연속 분포의 정보 이론적 측도들"""
    
    @staticmethod
    def differential_entropy_gaussian(sigma, base=2):
        """가우시안 분포의 미분 엔트로피"""
        if base == 2:
            return 0.5 * np.log2(2 * np.pi * np.e * sigma**2)
        elif base == np.e:
            return 0.5 * np.log(2 * np.pi * np.e * sigma**2)
        else:
            return 0.5 * np.log(2 * np.pi * np.e * sigma**2) / np.log(base)
    
    @staticmethod
    def kl_divergence_gaussian(mu1, sigma1, mu2, sigma2):
        """두 가우시안 분포 간의 KL 발산"""
        return np.log(sigma2/sigma1) + (sigma1**2 + (mu1-mu2)**2)/(2*sigma2**2) - 0.5
    
    @staticmethod
    def mutual_information_gaussian(cov_matrix):
        """다변량 가우시안의 상호 정보량"""
        # 2x2 공분산 행렬에서 상호 정보량 계산
        if cov_matrix.shape != (2, 2):
            raise ValueError("2x2 공분산 행렬이어야 합니다")
        
        det_full = np.linalg.det(cov_matrix)
        var_x = cov_matrix[0, 0]
        var_y = cov_matrix[1, 1]
        
        return 0.5 * np.log(var_x * var_y / det_full)
    
    @staticmethod
    def entropy_histogram_estimation(data, bins=30, base=2):
        """히스토그램 기반 엔트로피 추정"""
        hist, bin_edges = np.histogram(data, bins=bins, density=True)
        bin_width = bin_edges[1] - bin_edges[0]
        
        # 확률로 변환
        probabilities = hist * bin_width
        probabilities = probabilities[probabilities > 0]
        
        if base == 2:
            return -np.sum(probabilities * np.log2(probabilities))
        elif base == np.e:
            return -np.sum(probabilities * np.log(probabilities))
        else:
            return -np.sum(probabilities * np.log(probabilities) / np.log(base))

# ================================
# 3. k-NN 기반 엔트로피 추정
# ================================

class KNNEntropyEstimator:
    """k-최근접 이웃을 이용한 엔트로피 추정"""
    
    def __init__(self, k=3):
        self.k = k
    
    def kozachenko_leonenko_entropy(self, data):
        """Kozachenko-Leonenko 추정기"""
        data = np.array(data)
        if data.ndim == 1:
            data = data.reshape(-1, 1)
        
        n, d = data.shape
        
        # k-NN 거리 계산
        nbrs = NearestNeighbors(n_neighbors=self.k+1)
        nbrs.fit(data)
        distances, _ = nbrs.kneighbors(data)
        
        # k번째 최근접 이웃까지의 거리 (자기 자신 제외)
        knn_distances = distances[:, self.k]
        
        # 차원에 따른 단위 구 부피
        unit_ball_volume = np.pi**(d/2) / np.exp(np.special.loggamma(d/2 + 1))
        
        # 엔트로피 추정
        entropy = (np.special.digamma(n) - np.special.digamma(self.k) + 
                  np.log(unit_ball_volume) + 
                  d * np.mean(np.log(knn_distances)))
        
        return entropy / np.log(2)  # bit 단위로 변환
    
    def mutual_information_knn(self, X, Y):
        """k-NN을 이용한 상호 정보량 추정"""
        X = np.array(X).reshape(-1, 1) if np.array(X).ndim == 1 else np.array(X)
        Y = np.array(Y).reshape(-1, 1) if np.array(Y).ndim == 1 else np.array(Y)
        
        # 결합 데이터
        XY = np.column_stack([X, Y])
        
        # 각각의 엔트로피 추정
        h_x = self.kozachenko_leonenko_entropy(X)
        h_y = self.kozachenko_leonenko_entropy(Y)
        h_xy = self.kozachenko_leonenko_entropy(XY)
        
        return h_x + h_y - h_xy

# ================================
# 4. 정보 이론적 특성 선택
# ================================

class InformationFeatureSelection:
    """정보 이론 기반 특성 선택"""
    
    def __init__(self, method='mutual_info'):
        self.method = method
        self.selected_features = []
        self.feature_scores = []
    
    def mutual_info_score(self, X, y):
        """상호 정보량 기반 특성 점수"""
        scores = []
        n_features = X.shape[1]
        
        for i in range(n_features):
            mi = InformationTheory.mutual_information_discrete(X[:, i], y)
            scores.append(mi)
        
        return np.array(scores)
    
    def mrmr_selection(self, X, y, n_features=5):
        """최소 중복 최대 관련성 (mRMR) 특성 선택"""
        n_total_features = X.shape[1]
        selected = []
        remaining = list(range(n_total_features))
        
        # 첫 번째 특성: 목표와 가장 높은 MI
        mi_scores = self.mutual_info_score(X, y)
        first_feature = np.argmax(mi_scores)
        selected.append(first_feature)
        remaining.remove(first_feature)
        
        # 나머지 특성들을 mRMR 기준으로 선택
        while len(selected) < min(n_features, n_total_features):
            best_score = -np.inf
            best_feature = None
            
            for feature in remaining:
                # 관련성 (relevance)
                relevance = InformationTheory.mutual_information_discrete(X[:, feature], y)
                
                # 중복성 (redundancy)
                redundancy = 0
                for selected_feature in selected:
                    redundancy += InformationTheory.mutual_information_discrete(
                        X[:, feature], X[:, selected_feature])
                redundancy /= len(selected)
                
                # mRMR 점수
                mrmr_score = relevance - redundancy
                
                if mrmr_score > best_score:
                    best_score = mrmr_score
                    best_feature = feature
            
            if best_feature is not None:
                selected.append(best_feature)
                remaining.remove(best_feature)
        
        self.selected_features = selected
        return selected
    
    def information_gain_selection(self, X, y, n_features=5):
        """정보 획득량 기반 특성 선택"""
        scores = []
        n_total_features = X.shape[1]
        
        h_y = InformationTheory.entropy_discrete(y)
        
        for i in range(n_total_features):
            h_y_given_x = InformationTheory.conditional_entropy(y, X[:, i])
            ig = h_y - h_y_given_x
            scores.append(ig)
        
        self.feature_scores = scores
        # 상위 n_features 선택
        top_indices = np.argsort(scores)[-n_features:]
        self.selected_features = top_indices.tolist()
        
        return self.selected_features

# ================================
# 5. 변분 추론과 ELBO
# ================================

class VariationalInference:
    """변분 추론과 ELBO 구현"""
    
    def __init__(self):
        self.history = {'elbo': [], 'kl_prior': [], 'reconstruction': []}
    
    def elbo_gaussian(self, x, mu_q, log_var_q, mu_p=0, log_var_p=0):
        """가우시안 분포에 대한 ELBO 계산"""
        # 재구성 항 (로그 우도)
        reconstruction = -0.5 * np.sum((x - mu_q)**2 / np.exp(log_var_q) + log_var_q + np.log(2*np.pi))
        
        # KL 발산 항
        kl_divergence = 0.5 * np.sum(
            log_var_p - log_var_q + 
            (np.exp(log_var_q) + (mu_q - mu_p)**2) / np.exp(log_var_p) - 1
        )
        
        elbo = reconstruction - kl_divergence
        
        return elbo, reconstruction, kl_divergence
    
    def optimize_elbo(self, x, n_iterations=1000, learning_rate=0.01):
        """ELBO 최적화"""
        # 초기 매개변수
        mu_q = np.random.normal(0, 1, x.shape)
        log_var_q = np.random.normal(0, 0.1, x.shape)
        
        for i in range(n_iterations):
            # ELBO 계산
            elbo, reconstruction, kl = self.elbo_gaussian(x, mu_q, log_var_q)
            
            # 그래디언트 계산 (간단한 근사)
            grad_mu = (x - mu_q) / np.exp(log_var_q) - mu_q / np.exp(0)
            grad_log_var = 0.5 * (1 - (x - mu_q)**2 / np.exp(log_var_q) - np.exp(log_var_q))
            
            # 매개변수 업데이트
            mu_q += learning_rate * grad_mu
            log_var_q += learning_rate * grad_log_var
            
            # 기록
            if i % 100 == 0:
                self.history['elbo'].append(elbo)
                self.history['reconstruction'].append(reconstruction)
                self.history['kl_prior'].append(kl)
        
        return mu_q, log_var_q

# ================================
# 6. 최적 수송과 Wasserstein 거리
# ================================

class OptimalTransport:
    """최적 수송과 Wasserstein 거리 구현"""
    
    def __init__(self):
        pass
    
    def wasserstein_1d(self, u, v, u_weights=None, v_weights=None):
        """1차원 Wasserstein 거리 (정확한 계산)"""
        u = np.array(u)
        v = np.array(v)
        
        if u_weights is None:
            u_weights = np.ones(len(u)) / len(u)
        if v_weights is None:
            v_weights = np.ones(len(v)) / len(v)
        
        # 정렬
        u_sorted_indices = np.argsort(u)
        v_sorted_indices = np.argsort(v)
        
        u_sorted = u[u_sorted_indices]
        v_sorted = v[v_sorted_indices]
        u_weights_sorted = u_weights[u_sorted_indices]
        v_weights_sorted = v_weights[v_sorted_indices]
        
        # 누적 분포 함수
        u_cdf = np.cumsum(u_weights_sorted)
        v_cdf = np.cumsum(v_weights_sorted)
        
        # Wasserstein 거리 계산
        all_quantiles = np.sort(np.concatenate([u_cdf, v_cdf]))
        all_quantiles = np.unique(all_quantiles[all_quantiles < 1])
        
        distance = 0
        prev_quantile = 0
        
        for quantile in all_quantiles:
            # 분위수에서의 값들
            u_val = np.interp(quantile, u_cdf, u_sorted)
            v_val = np.interp(quantile, v_cdf, v_sorted)
            
            distance += abs(u_val - v_val) * (quantile - prev_quantile)
            prev_quantile = quantile
        
        return distance
    
    def sinkhorn_divergence(self, X, Y, reg=0.1, max_iter=1000):
        """Sinkhorn 알고리즘을 이용한 정규화된 최적 수송"""
        n, m = len(X), len(Y)
        
        # 비용 행렬 계산
        C = np.zeros((n, m))
        for i in range(n):
            for j in range(m):
                C[i, j] = abs(X[i] - Y[j])
        
        # 초기 분포
        a = np.ones(n) / n
        b = np.ones(m) / m
        
        # Sinkhorn 반복
        K = np.exp(-C / reg)
        u = np.ones(n) / n
        
        for _ in range(max_iter):
            v = b / (K.T @ u)
            u = a / (K @ v)
        
        # 수송 계획
        transport_plan = np.outer(u, v) * K
        
        # 수송 비용
        cost = np.sum(transport_plan * C)
        
        return cost, transport_plan

# ================================
# 7. 실제 데이터 응용 예제
# ================================

class RealWorldApplications:
    """실제 데이터에서의 정보 이론 응용"""
    
    def __init__(self):
        self.results = {}
    
    def text_analysis_entropy(self, text):
        """텍스트의 엔트로피 분석"""
        # 문자 레벨 엔트로피
        char_entropy = InformationTheory.entropy_discrete(list(text.lower()))
        
        # 단어 레벨 엔트로피
        words = text.lower().split()
        word_entropy = InformationTheory.entropy_discrete(words)
        
        # n-gram 엔트로피
        bigrams = [text[i:i+2] for i in range(len(text)-1)]
        bigram_entropy = InformationTheory.entropy_discrete(bigrams)
        
        return {
            'character_entropy': char_entropy,
            'word_entropy': word_entropy,
            'bigram_entropy': bigram_entropy,
            'text_length': len(text),
            'unique_chars': len(set(text.lower())),
            'unique_words': len(set(words))
        }
    
    def image_entropy_analysis(self, image_array):
        """이미지의 엔트로피 분석"""
        if image_array.ndim == 3:
            # 컬러 이미지의 경우 각 채널별로 분석
            entropies = []
            for channel in range(image_array.shape[2]):
                channel_data = image_array[:, :, channel].flatten()
                entropy = InformationTheory.entropy_discrete(channel_data)
                entropies.append(entropy)
            return entropies
        else:
            # 그레이스케일 이미지
            flat_image = image_array.flatten()
            return InformationTheory.entropy_discrete(flat_image)
    
    def stock_market_mutual_info(self, stock_data):
        """주식 데이터의 상호 정보량 분석"""
        # 수익률 계산
        returns = stock_data.pct_change().dropna()
        
        # 모든 주식 쌍의 상호 정보량 계산
        n_stocks = len(returns.columns)
        mi_matrix = np.zeros((n_stocks, n_stocks))
        
        for i in range(n_stocks):
            for j in range(n_stocks):
                if i != j:
                    # 수익률을 이산화
                    returns_i = pd.cut(returns.iloc[:, i], bins=10, labels=False)
                    returns_j = pd.cut(returns.iloc[:, j], bins=10, labels=False)
                    
                    mi = InformationTheory.mutual_information_discrete(returns_i, returns_j)
                    mi_matrix[i, j] = mi
        
        return mi_matrix, returns.columns.tolist()
    
    def gene_expression_analysis(self, expression_data, labels):
        """유전자 발현 데이터의 정보 이론적 분석"""
        n_genes = expression_data.shape[1]
        gene_importance = []
        
        for i in range(n_genes):
            # 연속값을 이산화
            gene_expr = pd.cut(expression_data[:, i], bins=5, labels=False)
            
            # 유전자와 레이블 간의 상호 정보량
            mi = InformationTheory.mutual_information_discrete(gene_expr, labels)
            gene_importance.append(mi)
        
        return np.array(gene_importance)

# ================================
# 8. 시각화 도구들
# ================================

class InformationVisualization:
    """정보 이론 개념들의 시각화"""
    
    def __init__(self):
        self.fig_size = (12, 8)
    
    def plot_entropy_vs_probability(self):
        """이진 엔트로피 함수 시각화"""
        p = np.linspace(0.001, 0.999, 1000)
        h = -p * np.log2(p) - (1-p) * np.log2(1-p)
        
        plt.figure(figsize=self.fig_size)
        plt.plot(p, h, 'b-', linewidth=2, label='H(p)')
        plt.axhline(y=1, color='r', linestyle='--', alpha=0.7, label='최대 엔트로피')
        plt.axvline(x=0.5, color='r', linestyle='--', alpha=0.7)
        
        plt.xlabel('확률 p')
        plt.ylabel('엔트로피 H(p) [bits]')
        plt.title('이진 엔트로피 함수')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.show()
    
    def plot_mutual_information_heatmap(self, mi_matrix, labels=None):
        """상호 정보량 행렬의 히트맵"""
        plt.figure(figsize=self.fig_size)
        
        if labels is None:
            labels = [f'Var_{i}' for i in range(len(mi_matrix))]
        
        sns.heatmap(mi_matrix, 
                   xticklabels=labels, 
                   yticklabels=labels,
                   annot=True, 
                   cmap='viridis',
                   center=0)
        
        plt.title('상호 정보량 행렬')
        plt.tight_layout()
        plt.show()
    
    def plot_kl_divergence_comparison(self, distributions):
        """여러 분포 간의 KL 발산 비교"""
        n_dist = len(distributions)
        kl_matrix = np.zeros((n_dist, n_dist))
        
        for i in range(n_dist):
            for j in range(n_dist):
                if i != j:
                    kl_matrix[i, j] = InformationTheory.kl_divergence_discrete(
                        distributions[i], distributions[j])
        
        plt.figure(figsize=self.fig_size)
        sns.heatmap(kl_matrix, 
                   annot=True, 
                   cmap='Reds',
                   square=True)
        
        plt.title('KL 발산 행렬')
        plt.xlabel('분포 Q (to)')
        plt.ylabel('분포 P (from)')
        plt.show()
    
    def plot_information_diagram(self, h_x, h_y, mi_xy):
        """정보 다이어그램 (벤 다이어그램 스타일)"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 원 그리기
        circle1 = plt.Circle((0.3, 0.5), 0.3, alpha=0.3, color='blue', label='X')
        circle2 = plt.Circle((0.7, 0.5), 0.3, alpha=0.3, color='red', label='Y')
        
        ax.add_patch(circle1)
        ax.add_patch(circle2)
        
        # 텍스트 추가
        ax.text(0.15, 0.5, f'H(X|Y)\n{h_x - mi_xy:.2f}', 
                ha='center', va='center', fontsize=12)
        ax.text(0.85, 0.5, f'H(Y|X)\n{h_y - mi_xy:.2f}', 
                ha='center', va='center', fontsize=12)
        ax.text(0.5, 0.5, f'I(X;Y)\n{mi_xy:.2f}', 
                ha='center', va='center', fontsize=12, weight='bold')
        
        ax.set_xlim(-0.1, 1.1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.axis('off')
        
        plt.title(f'정보 다이어그램\nH(X)={h_x:.2f}, H(Y)={h_y:.2f}, I(X;Y)={mi_xy:.2f}', 
                 fontsize=14)
        plt.legend(loc='upper right')
        plt.show()
    
    def plot_wasserstein_transport(self, source, target, transport_plan):
        """최적 수송 계획 시각화"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 원본 분포들
        ax1.hist(source, bins=20, alpha=0.7, label='Source', density=True)
        ax1.hist(target, bins=20, alpha=0.7, label='Target', density=True)
        ax1.set_xlabel('값')
        ax1.set_ylabel('밀도')
        ax1.set_title('원본 분포들')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 수송 계획
        im = ax2.imshow(transport_plan, cmap='Blues', aspect='auto')
        ax2.set_xlabel('Target 인덱스')
        ax2.set_ylabel('Source 인덱스')
        ax2.set_title('최적 수송 계획')
        plt.colorbar(im, ax=ax2)
        
        plt.tight_layout()
        plt.show()

# ================================
# 9. 종합 실습 예제들
# ================================

def comprehensive_examples():
    """종합적인 실습 예제들"""
    
    print("=" * 60)
    print("Day 30: 상호 정보량과 KL 발산 종합 실습")
    print("=" * 60)
    
    # 1. 기본 정보 이론 개념 실습
    print("\n1. 기본 정보 이론 개념 실습")
    print("-" * 40)
    
    # 샘플 데이터 생성
    np.random.seed(42)
    X = np.random.choice([0, 1, 2], size=1000, p=[0.5, 0.3, 0.2])
    Y = np.random.choice([0, 1], size=1000, p=[0.6, 0.4])
    
    # 의존성 추가
    Y_dependent = np.where(X == 0, 
                          np.random.choice([0, 1], size=np.sum(X == 0), p=[0.8, 0.2]),
                          np.where(X == 1,
                                  np.random.choice([0, 1], size=np.sum(X == 1), p=[0.4, 0.6]),
                                  np.random.choice([0, 1], size=np.sum(X == 2), p=[0.2, 0.8])))
    
    # 엔트로피 계산
    h_x = InformationTheory.entropy_discrete(X)
    h_y = InformationTheory.entropy_discrete(Y)
    h_y_dep = InformationTheory.entropy_discrete(Y_dependent)
    
    print(f"H(X) = {h_x:.3f} bits")
    print(f"H(Y_독립) = {h_y:.3f} bits")
    print(f"H(Y_종속) = {h_y_dep:.3f} bits")
    
    # 상호 정보량 계산
    mi_independent = InformationTheory.mutual_information_discrete(X, Y)
    mi_dependent = InformationTheory.mutual_information_discrete(X, Y_dependent)
    
    print(f"I(X; Y_독립) = {mi_independent:.3f} bits")
    print(f"I(X; Y_종속) = {mi_dependent:.3f} bits")
    
    # 2. KL 발산 실습
    print("\n2. KL 발산과 JS 발산 실습")
    print("-" * 40)
    
    # 여러 분포 정의
    uniform = np.ones(5) / 5
    peaked = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    skewed = np.array([0.5, 0.3, 0.1, 0.05, 0.05])
    
    distributions = [uniform, peaked, skewed]
    names = ['균등분포', '중앙집중', '편향분포']
    
    print("분포 간 KL 발산:")
    for i, (dist1, name1) in enumerate(zip(distributions, names)):
        for j, (dist2, name2) in enumerate(zip(distributions, names)):
            if i != j:
                kl = InformationTheory.kl_divergence_discrete(dist1, dist2)
                js = InformationTheory.js_divergence(dist1, dist2)
                print(f"KL({name1} || {name2}) = {kl:.3f}")
                print(f"JS({name1}, {name2}) = {js:.3f}")
    
    # 3. 특성 선택 실습
    print("\n3. 정보 이론 기반 특성 선택")
    print("-" * 40)
    
    # 분류 데이터 생성
    X_class, y_class = make_classification(n_samples=500, n_features=10, 
                                         n_informative=5, n_redundant=2,
                                         random_state=42)
    
    # 이산화
    X_discrete = np.zeros_like(X_class, dtype=int)
    for i in range(X_class.shape[1]):
        X_discrete[:, i] = pd.cut(X_class[:, i], bins=5, labels=False)
    
    # 특성 선택
    selector = InformationFeatureSelection()
    
    # 상호 정보량 기반 선택
    mi_scores = selector.mutual_info_score(X_discrete, y_class)
    print("특성별 상호 정보량:")
    for i, score in enumerate(mi_scores):
        print(f"특성 {i}: {score:.3f}")
    
    # mRMR 선택
    mrmr_features = selector.mrmr_selection(X_discrete, y_class, n_features=3)
    print(f"\nmRMR 선택된 특성: {mrmr_features}")
    
    # 4. 연속 분포 정보 이론
    print("\n4. 연속 분포의 정보 이론")
    print("-" * 40)
    
    # 가우시안 분포들
    sigma_values = [0.5, 1.0, 2.0]
    print("가우시안 분포의 미분 엔트로피:")
    for sigma in sigma_values:
        h = ContinuousInformation.differential_entropy_gaussian(sigma)
        print(f"σ = {sigma}: h = {h:.3f} bits")
    
    # 두 가우시안 간의 KL 발산
    kl_gauss = ContinuousInformation.kl_divergence_gaussian(0, 1, 0, 2)
    print(f"\nKL(N(0,1) || N(0,4)) = {kl_gauss:.3f}")
    
    # 5. k-NN 엔트로피 추정
    print("\n5. k-NN 기반 엔트로피 추정")
    print("-" * 40)
    
    # 알려진 분포에서 샘플링
    normal_samples = np.random.normal(0, 1, 1000)
    uniform_samples = np.random.uniform(-2, 2, 1000)
    
    knn_estimator = KNNEntropyEstimator(k=5)
    
    h_normal_knn = knn_estimator.kozachenko_leonenko_entropy(normal_samples)
    h_uniform_knn = knn_estimator.kozachenko_leonenko_entropy(uniform_samples)
    
    # 이론값과 비교
    h_normal_theory = ContinuousInformation.differential_entropy_gaussian(1)
    h_uniform_theory = np.log2(4)  # 구간 [-2, 2]의 균등분포
    
    print(f"정규분포 엔트로피:")
    print(f"  이론값: {h_normal_theory:.3f} bits")
    print(f"  k-NN 추정: {h_normal_knn:.3f} bits")
    
    print(f"균등분포 엔트로피:")
    print(f"  이론값: {h_uniform_theory:.3f} bits")
    print(f"  k-NN 추정: {h_uniform_knn:.3f} bits")
    
    # 6. 최적 수송 실습
    print("\n6. 최적 수송과 Wasserstein 거리")
    print("-" * 40)
    
    # 1차원 분포들
    source_dist = np.random.normal(0, 1, 100)
    target_dist = np.random.normal(2, 0.5, 80)
    
    ot = OptimalTransport()
    w1_distance = ot.wasserstein_1d(source_dist, target_dist)
    print(f"Wasserstein-1 거리: {w1_distance:.3f}")
    
    # Sinkhorn 발산
    sinkhorn_cost, transport_plan = ot.sinkhorn_divergence(
        source_dist[:50], target_dist[:50], reg=0.1)
    print(f"Sinkhorn 발산: {sinkhorn_cost:.3f}")
    
    # 7. 시각화 실습
    print("\n7. 시각화 생성 중...")
    print("-" * 40)
    
    viz = InformationVisualization()
    
    # 엔트로피 함수 시각화
    viz.plot_entropy_vs_probability()
    
    # 정보 다이어그램
    viz.plot_information_diagram(h_x, h_y_dep, mi_dependent)
    
    # 상호 정보량 히트맵
    mi_matrix = np.array([[0, mi_independent, mi_dependent],
                         [mi_independent, 0, 0.1],
                         [mi_dependent, 0.1, 0]])
    viz.plot_mutual_information_heatmap(mi_matrix, ['X', 'Y_독립', 'Y_종속'])
    
    print("\n종합 실습 완료!")
    print("=" * 60)

# ================================
# 10. 고급 응용 예제
# ================================

def advanced_applications():
    """고급 응용 사례들"""
    
    print("\n고급 응용: 실제 데이터 분석")
    print("=" * 40)
    
    # 텍스트 분석 예제
    sample_texts = [
        "This is a simple English text with normal entropy.",
        "AAAAAABBBBBBCCCCCCDDDDDD",  # 낮은 엔트로피
        "abcdefghijklmnopqrstuvwxyz" * 3  # 높은 엔트로피
    ]
    
    app = RealWorldApplications()
    
    print("텍스트 엔트로피 분석:")
    for i, text in enumerate(sample_texts):
        analysis = app.text_analysis_entropy(text)
        print(f"\n텍스트 {i+1}:")
        print(f"  문자 엔트로피: {analysis['character_entropy']:.3f}")
        print(f"  단어 엔트로피: {analysis['word_entropy']:.3f}")
        print(f"  바이그램 엔트로피: {analysis['bigram_entropy']:.3f}")
    
    # 변분 추론 예제
    print("\n변분 추론 ELBO 최적화:")
    vi = VariationalInference()
    
    # 샘플 데이터
    true_data = np.random.normal(2, 1, 100)
    final_mu, final_log_var = vi.optimize_elbo(true_data, n_iterations=500)
    
    print(f"최종 추정 평균: {np.mean(final_mu):.3f}")
    print(f"최종 추정 분산: {np.mean(np.exp(final_log_var)):.3f}")
    print(f"실제 평균: {np.mean(true_data):.3f}")
    print(f"실제 분산: {np.var(true_data):.3f}")
    
    # ELBO 수렴 과정 시각화
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.plot(vi.history['elbo'])
    plt.title('ELBO 수렴')
    plt.xlabel('반복')
    plt.ylabel('ELBO')
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.plot(vi.history['reconstruction'])
    plt.title('재구성 손실')
    plt.xlabel('반복')
    plt.ylabel('재구성 손실')
    plt.grid(True)
    
    plt.subplot(1, 3, 3)
    plt.plot(vi.history['kl_prior'])
    plt.title('KL 발산 (사전분포)')
    plt.xlabel('반복')
    plt.ylabel('KL 발산')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

# ================================
# 메인 실행
# ================================

if __name__ == "__main__":
    print("Day 30: 상호 정보량과 KL 발산 실습을 시작합니다!")
    print("이 실습에서는 정보 이론의 핵심 개념들을 실제로 구현하고 응용해봅니다.")
    
    # 종합 실습 실행
    comprehensive_examples()
    
    # 고급 응용 실행
    advanced_applications()
    
    print("\n🎉 Day 30 실습이 완료되었습니다!")
    print("상호 정보량과 KL 발산의 이론과 실제를 완전히 마스터했습니다.")
    print("\n다음은 Day 31: 크로스 엔트로피와 손실함수입니다.")