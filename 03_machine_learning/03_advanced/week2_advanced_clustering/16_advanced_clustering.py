"""
머신러닝 응용 과정 - Week 2: 고급 클러스터링
========================================

학습 내용:
- 가우시안 혼합 모델 (GMM)
- 스펙트럼 클러스터링
- Mean Shift와 모드 탐색
- 온라인 클러스터링

실습 과제:
- 복잡한 형태의 클러스터 탐지
- 동적 클러스터링
- 대용량 데이터 클러스터링
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from sklearn.cluster import SpectralClustering, MeanShift, estimate_bandwidth
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, calinski_harabasz_score
from sklearn.decomposition import PCA
from sklearn.neighbors import kneighbors_graph
from sklearn.manifold import SpectralEmbedding
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'AppleGothic']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("Week 2: 고급 클러스터링 기법")
print("="*60)

# 1. 가우시안 혼합 모델 (GMM) 심화
print("\n1. 가우시안 혼합 모델 (Gaussian Mixture Model) 심화")
print("-" * 50)

class AdvancedGMM:
    """고급 GMM 클래스"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
    
    def fit_multiple_gmm(self, X, n_components_range=range(1, 11), 
                        covariance_types=['full', 'tied', 'diag', 'spherical']):
        """다양한 설정의 GMM 모델 학습"""
        results = []
        
        for n_comp in n_components_range:
            for cov_type in covariance_types:
                try:
                    gmm = GaussianMixture(
                        n_components=n_comp,
                        covariance_type=cov_type,
                        random_state=42,
                        max_iter=200
                    )
                    gmm.fit(X)
                    
                    # 모델 평가
                    aic = gmm.aic(X)
                    bic = gmm.bic(X)
                    log_likelihood = gmm.score(X)
                    
                    results.append({
                        'n_components': n_comp,
                        'covariance_type': cov_type,
                        'aic': aic,
                        'bic': bic,
                        'log_likelihood': log_likelihood,
                        'model': gmm
                    })
                    
                except Exception as e:
                    print(f"Error with n_comp={n_comp}, cov_type={cov_type}: {e}")
        
        self.results = pd.DataFrame(results)
        return self.results
    
    def plot_model_selection(self):
        """모델 선택 결과 시각화"""
        if self.results.empty:
            print("먼저 fit_multiple_gmm을 실행해주세요.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # AIC 비교
        pivot_aic = self.results.pivot(index='n_components', 
                                      columns='covariance_type', values='aic')
        sns.heatmap(pivot_aic, annot=True, cmap='viridis_r', ax=axes[0,0])
        axes[0,0].set_title('AIC (낮을수록 좋음)')
        
        # BIC 비교
        pivot_bic = self.results.pivot(index='n_components', 
                                      columns='covariance_type', values='bic')
        sns.heatmap(pivot_bic, annot=True, cmap='viridis_r', ax=axes[0,1])
        axes[0,1].set_title('BIC (낮을수록 좋음)')
        
        # Log Likelihood 비교
        pivot_ll = self.results.pivot(index='n_components', 
                                     columns='covariance_type', values='log_likelihood')
        sns.heatmap(pivot_ll, annot=True, cmap='viridis', ax=axes[1,0])
        axes[1,0].set_title('Log Likelihood (높을수록 좋음)')
        
        # 최적 모델별 성능 비교
        best_models = self.results.loc[self.results.groupby('covariance_type')['bic'].idxmin()]
        axes[1,1].bar(best_models['covariance_type'], best_models['bic'])
        axes[1,1].set_title('공분산 타입별 최적 BIC')
        axes[1,1].set_ylabel('BIC')
        
        plt.tight_layout()
        plt.show()
    
    def plot_gmm_components(self, X, best_model):
        """GMM 성분 시각화"""
        labels = best_model.predict(X)
        probs = best_model.predict_proba(X)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # 클러스터 결과
        scatter = axes[0].scatter(X[:, 0], X[:, 1], c=labels, cmap='tab10', alpha=0.7)
        axes[0].set_title('GMM 클러스터링 결과')
        
        # 확률적 할당
        max_prob = np.max(probs, axis=1)
        scatter = axes[1].scatter(X[:, 0], X[:, 1], c=max_prob, cmap='viridis', alpha=0.7)
        axes[1].set_title('최대 확률')
        plt.colorbar(scatter, ax=axes[1])
        
        # GMM 등고선
        h = 0.02
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                            np.arange(y_min, y_max, h))
        
        mesh_points = np.c_[xx.ravel(), yy.ravel()]
        Z = -best_model.score_samples(mesh_points)
        Z = Z.reshape(xx.shape)
        
        axes[2].contour(xx, yy, Z, levels=10, alpha=0.6)
        axes[2].scatter(X[:, 0], X[:, 1], c=labels, cmap='tab10', alpha=0.7)
        axes[2].set_title('GMM 확률 밀도 등고선')
        
        plt.tight_layout()
        plt.show()

# GMM 실습
print("1.1 다양한 데이터셋에서의 GMM 성능 비교")

# 복잡한 형태의 데이터셋 생성
datasets = {
    'circles': make_circles(n_samples=300, factor=0.5, noise=0.1, random_state=42),
    'moons': make_moons(n_samples=300, noise=0.1, random_state=42),
    'blobs': make_blobs(n_samples=300, centers=4, random_state=42),
    'anisotropic': make_blobs(n_samples=300, centers=3, random_state=42)
}

# anisotropic 데이터 변환
transformation = [[0.6, -0.6], [-0.4, 0.8]]
datasets['anisotropic'] = (
    np.dot(datasets['anisotropic'][0], transformation),
    datasets['anisotropic'][1]
)

# GMM 성능 평가
gmm_analyzer = AdvancedGMM()

for name, (X, y_true) in datasets.items():
    print(f"\n--- {name.upper()} 데이터셋 ---")
    X_scaled = StandardScaler().fit_transform(X)
    
    # 다양한 GMM 모델 학습
    results = gmm_analyzer.fit_multiple_gmm(X_scaled, n_components_range=range(2, 8))
    
    # 최적 모델 선택 (BIC 기준)
    best_idx = results['bic'].idxmin()
    best_model = results.loc[best_idx, 'model']
    
    print(f"최적 모델: {results.loc[best_idx, 'n_components']}개 성분, "
          f"{results.loc[best_idx, 'covariance_type']} 공분산")
    print(f"BIC: {results.loc[best_idx, 'bic']:.2f}")
    
    # 클러스터링 성능 평가
    labels_pred = best_model.predict(X_scaled)
    ari = adjusted_rand_score(y_true, labels_pred)
    silhouette = silhouette_score(X_scaled, labels_pred)
    
    print(f"Adjusted Rand Index: {ari:.3f}")
    print(f"Silhouette Score: {silhouette:.3f}")

# 2. 스펙트럼 클러스터링 (Spectral Clustering)
print("\n\n2. 스펙트럼 클러스터링 (Spectral Clustering)")
print("-" * 50)

class AdvancedSpectralClustering:
    """고급 스펙트럼 클러스터링 클래스"""
    
    def __init__(self):
        self.models = {}
        self.embeddings = {}
    
    def compare_affinity_methods(self, X, n_clusters=3):
        """다양한 친화도 방법 비교"""
        affinity_methods = {
            'nearest_neighbors': {'affinity': 'nearest_neighbors', 'n_neighbors': 10},
            'rbf': {'affinity': 'rbf', 'gamma': 1.0},
            'polynomial': {'affinity': 'polynomial', 'gamma': 1.0, 'degree': 3},
            'sigmoid': {'affinity': 'sigmoid', 'gamma': 1.0, 'coef0': 1}
        }
        
        results = {}
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        for i, (name, params) in enumerate(affinity_methods.items()):
            try:
                # 스펙트럼 클러스터링
                sc = SpectralClustering(
                    n_clusters=n_clusters,
                    random_state=42,
                    **params
                )
                labels = sc.fit_predict(X)
                
                # 스펙트럼 임베딩
                se = SpectralEmbedding(
                    n_components=2,
                    random_state=42,
                    **{k: v for k, v in params.items() if k != 'n_clusters'}
                )
                embedding = se.fit_transform(X)
                
                # 성능 평가
                silhouette = silhouette_score(X, labels)
                calinski = calinski_harabasz_score(X, labels)
                
                results[name] = {
                    'labels': labels,
                    'embedding': embedding,
                    'silhouette': silhouette,
                    'calinski': calinski
                }
                
                # 시각화
                scatter = axes[i].scatter(X[:, 0], X[:, 1], c=labels, cmap='tab10')
                axes[i].set_title(f'{name}\nSilhouette: {silhouette:.3f}')
                
            except Exception as e:
                print(f"Error with {name}: {e}")
                results[name] = None
        
        plt.tight_layout()
        plt.show()
        
        return results
    
    def custom_spectral_clustering(self, X, n_clusters=3, sigma=1.0):
        """커스텀 스펙트럼 클러스터링 구현"""
        # 1. 친화도 행렬 계산 (RBF 커널)
        from sklearn.metrics.pairwise import rbf_kernel
        W = rbf_kernel(X, gamma=1/(2*sigma**2))
        
        # 2. 정규화된 라플라시안 계산
        D = np.diag(np.sum(W, axis=1))
        L = D - W  # 비정규화 라플라시안
        D_sqrt_inv = np.diag(1.0 / np.sqrt(np.sum(W, axis=1)))
        L_norm = D_sqrt_inv @ L @ D_sqrt_inv  # 정규화된 라플라시안
        
        # 3. 고유값 분해
        eigenvals, eigenvecs = np.linalg.eigh(L_norm)
        
        # 4. 가장 작은 k개의 고유벡터 선택
        embedding = eigenvecs[:, :n_clusters]
        
        # 5. K-means 클러스터링
        from sklearn.cluster import KMeans
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        labels = kmeans.fit_predict(embedding)
        
        return labels, embedding, eigenvals, eigenvecs
    
    def plot_spectral_analysis(self, X, eigenvals, eigenvecs, labels):
        """스펙트럼 분석 결과 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 원본 데이터
        axes[0,0].scatter(X[:, 0], X[:, 1], c=labels, cmap='tab10')
        axes[0,0].set_title('스펙트럼 클러스터링 결과')
        
        # 고유값 분포
        axes[0,1].plot(eigenvals[:20], 'o-')
        axes[0,1].set_title('고유값 분포')
        axes[0,1].set_xlabel('인덱스')
        axes[0,1].set_ylabel('고유값')
        
        # 고유값 차이 (갭 분석)
        gaps = np.diff(eigenvals[:20])
        axes[0,2].plot(gaps, 'o-')
        axes[0,2].set_title('고유값 차이 (클러스터 수 추정)')
        axes[0,2].set_xlabel('인덱스')
        axes[0,2].set_ylabel('고유값 차이')
        
        # 첫 번째와 두 번째 고유벡터
        axes[1,0].scatter(eigenvecs[:, 1], eigenvecs[:, 2], c=labels, cmap='tab10')
        axes[1,0].set_title('2차원 스펙트럼 임베딩')
        axes[1,0].set_xlabel('두 번째 고유벡터')
        axes[1,0].set_ylabel('세 번째 고유벡터')
        
        # 3차원 스펙트럼 임베딩
        ax = plt.subplot(2, 3, 5, projection='3d')
        ax.scatter(eigenvecs[:, 1], eigenvecs[:, 2], eigenvecs[:, 3], 
                  c=labels, cmap='tab10')
        ax.set_title('3차원 스펙트럼 임베딩')
        
        # 클러스터별 고유벡터 분포
        for i in range(max(labels) + 1):
            mask = labels == i
            axes[1,2].hist(eigenvecs[mask, 1], alpha=0.5, label=f'클러스터 {i}')
        axes[1,2].set_title('클러스터별 두 번째 고유벡터 분포')
        axes[1,2].legend()
        
        plt.tight_layout()
        plt.show()

# 스펙트럼 클러스터링 실습
print("2.1 복잡한 형태 데이터에서의 스펙트럼 클러스터링")

# 스펙트럼 클러스터링에 적합한 데이터 생성
X_moons, _ = make_moons(n_samples=200, noise=0.1, random_state=42)
X_circles, _ = make_circles(n_samples=200, factor=0.5, noise=0.1, random_state=42)

spectral_analyzer = AdvancedSpectralClustering()

# Moons 데이터셋
print("\n--- MOONS 데이터셋 스펙트럼 클러스터링 ---")
results_moons = spectral_analyzer.compare_affinity_methods(X_moons, n_clusters=2)

# 커스텀 구현으로 자세한 분석
labels_custom, embedding, eigenvals, eigenvecs = spectral_analyzer.custom_spectral_clustering(
    X_moons, n_clusters=2, sigma=0.5
)
spectral_analyzer.plot_spectral_analysis(X_moons, eigenvals, eigenvecs, labels_custom)

# 3. Mean Shift와 모드 탐색
print("\n\n3. Mean Shift와 모드 탐색")
print("-" * 50)

class AdvancedMeanShift:
    """고급 Mean Shift 클래스"""
    
    def __init__(self):
        self.models = {}
    
    def adaptive_bandwidth_selection(self, X, quantile_range=(0.1, 0.9), n_samples=None):
        """적응적 대역폭 선택"""
        bandwidths = []
        quantiles = np.linspace(quantile_range[0], quantile_range[1], 20)
        
        for q in quantiles:
            bw = estimate_bandwidth(X, quantile=q, n_samples=n_samples)
            bandwidths.append(bw)
        
        return quantiles, bandwidths
    
    def mean_shift_analysis(self, X, bandwidth_range=None):
        """다양한 대역폭에서의 Mean Shift 분석"""
        if bandwidth_range is None:
            # 자동 대역폭 범위 설정
            auto_bw = estimate_bandwidth(X, quantile=0.3)
            bandwidth_range = np.linspace(auto_bw * 0.5, auto_bw * 2.0, 10)
        
        results = []
        
        for bw in bandwidth_range:
            try:
                ms = MeanShift(bandwidth=bw, cluster_all=False)
                labels = ms.fit_predict(X)
                
                # 클러스터 중심과 모드
                cluster_centers = ms.cluster_centers_
                n_clusters = len(cluster_centers)
                
                # 성능 평가 (노이즈 제외)
                valid_labels = labels[labels != -1]
                valid_X = X[labels != -1]
                
                if len(valid_labels) > 0 and n_clusters > 1:
                    silhouette = silhouette_score(valid_X, valid_labels)
                else:
                    silhouette = -1
                
                results.append({
                    'bandwidth': bw,
                    'n_clusters': n_clusters,
                    'n_noise': np.sum(labels == -1),
                    'silhouette': silhouette,
                    'labels': labels,
                    'cluster_centers': cluster_centers
                })
                
            except Exception as e:
                print(f"Error with bandwidth {bw:.3f}: {e}")
        
        return pd.DataFrame(results)
    
    def plot_mean_shift_results(self, X, results_df):
        """Mean Shift 결과 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 대역폭별 클러스터 수
        axes[0,0].plot(results_df['bandwidth'], results_df['n_clusters'], 'o-')
        axes[0,0].set_xlabel('대역폭')
        axes[0,0].set_ylabel('클러스터 수')
        axes[0,0].set_title('대역폭 vs 클러스터 수')
        
        # 대역폭별 노이즈 비율
        noise_ratio = results_df['n_noise'] / len(X)
        axes[0,1].plot(results_df['bandwidth'], noise_ratio, 'o-')
        axes[0,1].set_xlabel('대역폭')
        axes[0,1].set_ylabel('노이즈 비율')
        axes[0,1].set_title('대역폭 vs 노이즈 비율')
        
        # 대역폭별 실루엣 점수
        valid_silhouette = results_df[results_df['silhouette'] != -1]
        axes[0,2].plot(valid_silhouette['bandwidth'], valid_silhouette['silhouette'], 'o-')
        axes[0,2].set_xlabel('대역폭')
        axes[0,2].set_ylabel('실루엣 점수')
        axes[0,2].set_title('대역폭 vs 실루엣 점수')
        
        # 최적 대역폭으로 클러스터링 결과
        best_idx = valid_silhouette['silhouette'].idxmax()
        if pd.notna(best_idx):
            best_result = results_df.loc[best_idx]
            
            labels = best_result['labels']
            centers = best_result['cluster_centers']
            
            scatter = axes[1,0].scatter(X[:, 0], X[:, 1], c=labels, cmap='tab10', alpha=0.7)
            axes[1,0].scatter(centers[:, 0], centers[:, 1], 
                             c='red', marker='x', s=200, linewidths=3)
            axes[1,0].set_title(f'최적 결과 (대역폭: {best_result["bandwidth"]:.3f})')
        
        # 클러스터 중심의 수렴 경로 (시각화를 위한 예시)
        # 실제로는 Mean Shift 알고리즘의 반복 과정을 추적해야 함
        axes[1,1].scatter(X[:, 0], X[:, 1], alpha=0.3)
        if pd.notna(best_idx):
            centers = results_df.loc[best_idx, 'cluster_centers']
            for i, center in enumerate(centers):
                circle = plt.Circle(center, results_df.loc[best_idx, 'bandwidth'], 
                                  fill=False, linestyle='--', alpha=0.7)
                axes[1,1].add_patch(circle)
                axes[1,1].plot(center[0], center[1], 'ro', markersize=10)
        axes[1,1].set_title('모드와 영향 반경')
        
        # 대역폭 자동 선택 분석
        quantiles, auto_bandwidths = self.adaptive_bandwidth_selection(X)
        axes[1,2].plot(quantiles, auto_bandwidths, 'o-')
        axes[1,2].set_xlabel('분위수')
        axes[1,2].set_ylabel('추정 대역폭')
        axes[1,2].set_title('적응적 대역폭 선택')
        
        plt.tight_layout()
        plt.show()

# Mean Shift 실습
print("3.1 다양한 밀도의 데이터에서 Mean Shift")

# 다양한 밀도의 데이터 생성
np.random.seed(42)
cluster1 = np.random.normal([2, 2], 0.5, (100, 2))
cluster2 = np.random.normal([6, 6], 1.0, (50, 2))
cluster3 = np.random.normal([2, 6], 0.3, (150, 2))
X_varied = np.vstack([cluster1, cluster2, cluster3])

mean_shift_analyzer = AdvancedMeanShift()

# Mean Shift 분석
print("다양한 대역폭에서의 Mean Shift 성능 분석...")
results_ms = mean_shift_analyzer.mean_shift_analysis(X_varied)
mean_shift_analyzer.plot_mean_shift_results(X_varied, results_ms)

print(f"\n최적 대역폭: {results_ms.loc[results_ms['silhouette'].idxmax(), 'bandwidth']:.3f}")
print(f"최적 클러스터 수: {results_ms.loc[results_ms['silhouette'].idxmax(), 'n_clusters']}")

# 4. 온라인 클러스터링
print("\n\n4. 온라인 클러스터링 (Online Clustering)")
print("-" * 50)

class OnlineClustering:
    """온라인 클러스터링 클래스"""
    
    def __init__(self, n_clusters=3, learning_rate=0.1, forgetting_factor=0.95):
        self.n_clusters = n_clusters
        self.learning_rate = learning_rate
        self.forgetting_factor = forgetting_factor
        self.centers = None
        self.weights = None
        self.n_samples_seen = 0
        
    def initialize_centers(self, first_batch):
        """초기 클러스터 중심 설정"""
        # K-means++와 유사한 초기화
        n_samples, n_features = first_batch.shape
        self.centers = np.zeros((self.n_clusters, n_features))
        self.weights = np.ones(self.n_clusters)
        
        # 첫 번째 중심은 랜덤 선택
        self.centers[0] = first_batch[np.random.randint(n_samples)]
        
        # 나머지 중심들은 거리 기반 선택
        for i in range(1, self.n_clusters):
            distances = np.array([
                min([np.linalg.norm(x - c)**2 for c in self.centers[:i]])
                for x in first_batch
            ])
            probabilities = distances / distances.sum()
            cumulative_prob = probabilities.cumsum()
            r = np.random.random()
            idx = np.searchsorted(cumulative_prob, r)
            self.centers[i] = first_batch[idx]
    
    def update_centers(self, X_batch):
        """배치 데이터로 클러스터 중심 업데이트"""
        if self.centers is None:
            self.initialize_centers(X_batch)
            return
        
        # 각 점을 가장 가까운 클러스터에 할당
        assignments = self.assign_to_clusters(X_batch)
        
        # 클러스터 중심 업데이트
        for i in range(self.n_clusters):
            cluster_points = X_batch[assignments == i]
            if len(cluster_points) > 0:
                # 가중 평균으로 업데이트
                old_weight = self.weights[i] * self.forgetting_factor
                new_weight = len(cluster_points)
                total_weight = old_weight + new_weight
                
                if total_weight > 0:
                    self.centers[i] = (
                        (old_weight * self.centers[i] + 
                         new_weight * cluster_points.mean(axis=0)) / total_weight
                    )
                    self.weights[i] = total_weight
        
        self.n_samples_seen += len(X_batch)
    
    def assign_to_clusters(self, X):
        """점들을 클러스터에 할당"""
        distances = np.sqrt(((X[:, np.newaxis, :] - self.centers[np.newaxis, :, :]) ** 2).sum(axis=2))
        return np.argmin(distances, axis=1)
    
    def predict(self, X):
        """클러스터 예측"""
        return self.assign_to_clusters(X)

class AdaptiveOnlineClustering(OnlineClustering):
    """적응적 온라인 클러스터링 - 클러스터 수가 동적으로 변함"""
    
    def __init__(self, max_clusters=10, min_cluster_size=5, 
                 split_threshold=2.0, merge_threshold=0.5):
        super().__init__()
        self.max_clusters = max_clusters
        self.min_cluster_size = min_cluster_size
        self.split_threshold = split_threshold
        self.merge_threshold = merge_threshold
        self.cluster_variances = None
        self.active_clusters = 0
    
    def initialize_centers(self, first_batch):
        """동적 초기화"""
        n_features = first_batch.shape[1]
        self.centers = np.zeros((self.max_clusters, n_features))
        self.weights = np.zeros(self.max_clusters)
        self.cluster_variances = np.ones(self.max_clusters)
        
        # 첫 번째 클러스터 생성
        self.centers[0] = first_batch.mean(axis=0)
        self.weights[0] = len(first_batch)
        self.cluster_variances[0] = np.var(first_batch, axis=0).mean()
        self.active_clusters = 1
    
    def update_centers(self, X_batch):
        """동적 클러스터링 업데이트"""
        if self.centers is None:
            self.initialize_centers(X_batch)
            return
        
        for point in X_batch:
            self._update_single_point(point)
    
    def _update_single_point(self, point):
        """단일 점 업데이트"""
        # 가장 가까운 클러스터 찾기
        distances = []
        for i in range(self.active_clusters):
            dist = np.linalg.norm(point - self.centers[i])
            distances.append(dist)
        
        if not distances:
            # 첫 번째 클러스터 생성
            self.centers[0] = point
            self.weights[0] = 1
            self.active_clusters = 1
            return
        
        min_dist = min(distances)
        closest_cluster = np.argmin(distances)
        
        # 임계값 확인 - 새 클러스터 생성 여부 결정
        threshold = self.split_threshold * np.sqrt(self.cluster_variances[closest_cluster])
        
        if min_dist > threshold and self.active_clusters < self.max_clusters:
            # 새 클러스터 생성
            self.centers[self.active_clusters] = point
            self.weights[self.active_clusters] = 1
            self.cluster_variances[self.active_clusters] = 1.0
            self.active_clusters += 1
        else:
            # 기존 클러스터 업데이트
            old_weight = self.weights[closest_cluster] * self.forgetting_factor
            new_weight = 1
            total_weight = old_weight + new_weight
            
            # 중심 업데이트
            old_center = self.centers[closest_cluster].copy()
            self.centers[closest_cluster] = (
                (old_weight * old_center + new_weight * point) / total_weight
            )
            self.weights[closest_cluster] = total_weight
            
            # 분산 업데이트
            self.cluster_variances[closest_cluster] = (
                self.forgetting_factor * self.cluster_variances[closest_cluster] + 
                (1 - self.forgetting_factor) * np.linalg.norm(point - old_center)**2
            )
        
        # 클러스터 병합 확인
        self._check_merge_clusters()
    
    def _check_merge_clusters(self):
        """클러스터 병합 확인"""
        if self.active_clusters <= 1:
            return
        
        for i in range(self.active_clusters):
            for j in range(i + 1, self.active_clusters):
                dist = np.linalg.norm(self.centers[i] - self.centers[j])
                avg_var = (self.cluster_variances[i] + self.cluster_variances[j]) / 2
                
                if dist < self.merge_threshold * np.sqrt(avg_var):
                    # 클러스터 병합
                    total_weight = self.weights[i] + self.weights[j]
                    self.centers[i] = (
                        (self.weights[i] * self.centers[i] + 
                         self.weights[j] * self.centers[j]) / total_weight
                    )
                    self.weights[i] = total_weight
                    self.cluster_variances[i] = avg_var
                    
                    # j 클러스터 제거 (마지막 클러스터와 교체)
                    if j < self.active_clusters - 1:
                        self.centers[j] = self.centers[self.active_clusters - 1]
                        self.weights[j] = self.weights[self.active_clusters - 1]
                        self.cluster_variances[j] = self.cluster_variances[self.active_clusters - 1]
                    
                    self.active_clusters -= 1
                    return  # 한 번에 하나씩만 병합

def simulate_streaming_data(n_batches=20, batch_size=50, n_clusters_change=True):
    """스트리밍 데이터 시뮬레이션"""
    np.random.seed(42)
    data_batches = []
    true_labels = []
    
    for i in range(n_batches):
        if n_clusters_change and i > 10:
            # 중간에 새로운 클러스터 추가
            centers = [(2, 2), (6, 6), (2, 6), (8, 2)]
            scales = [0.5, 1.0, 0.3, 0.8]
        else:
            centers = [(2, 2), (6, 6), (2, 6)]
            scales = [0.5, 1.0, 0.3]
        
        batch_data = []
        batch_labels = []
        
        for j, (center, scale) in enumerate(zip(centers, scales)):
            n_points = np.random.poisson(batch_size // len(centers))
            points = np.random.normal(center, scale, (n_points, 2))
            batch_data.append(points)
            batch_labels.extend([j] * n_points)
        
        if batch_data:
            data_batches.append(np.vstack(batch_data))
            true_labels.append(batch_labels)
    
    return data_batches, true_labels

# 온라인 클러스터링 실습
print("4.1 기본 온라인 클러스터링")

# 스트리밍 데이터 생성
data_batches, true_labels = simulate_streaming_data(n_batches=15, batch_size=60)

# 기본 온라인 클러스터링
online_clusterer = OnlineClustering(n_clusters=3, learning_rate=0.1)

# 적응적 온라인 클러스터링
adaptive_clusterer = AdaptiveOnlineClustering(
    max_clusters=8, 
    split_threshold=1.5,
    merge_threshold=0.8
)

# 결과 저장
online_results = []
adaptive_results = []

print("스트리밍 데이터 처리 중...")
for i, batch in enumerate(data_batches):
    # 기본 온라인 클러스터링
    online_clusterer.update_centers(batch)
    online_pred = online_clusterer.predict(batch)
    
    # 적응적 온라인 클러스터링  
    adaptive_clusterer.update_centers(batch)
    adaptive_pred = adaptive_clusterer.predict(batch[:adaptive_clusterer.active_clusters])
    
    online_results.append({
        'batch': i,
        'centers': online_clusterer.centers.copy(),
        'predictions': online_pred,
        'data': batch
    })
    
    adaptive_results.append({
        'batch': i,
        'centers': adaptive_clusterer.centers[:adaptive_clusterer.active_clusters].copy(),
        'active_clusters': adaptive_clusterer.active_clusters,
        'predictions': adaptive_pred,
        'data': batch
    })

print(f"기본 온라인 클러스터링 최종 클러스터 수: {online_clusterer.n_clusters}")
print(f"적응적 온라인 클러스터링 최종 클러스터 수: {adaptive_clusterer.active_clusters}")

# 시각화
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 초기, 중간, 최종 상태 비교
time_points = [0, len(data_batches)//2, -1]
titles = ['초기 상태', '중간 상태', '최종 상태']

for i, (tp, title) in enumerate(zip(time_points, titles)):
    # 기본 온라인 클러스터링
    result = online_results[tp]
    axes[0, i].scatter(result['data'][:, 0], result['data'][:, 1], 
                      c=result['predictions'], cmap='tab10', alpha=0.7)
    axes[0, i].scatter(result['centers'][:, 0], result['centers'][:, 1], 
                      c='red', marker='x', s=200, linewidths=3)
    axes[0, i].set_title(f'기본 온라인 클러스터링 - {title}')
    
    # 적응적 온라인 클러스터링
    result = adaptive_results[tp]
    if len(result['predictions']) > 0:
        axes[1, i].scatter(result['data'][:len(result['predictions']), 0], 
                          result['data'][:len(result['predictions']), 1], 
                          c=result['predictions'], cmap='tab10', alpha=0.7)
    axes[1, i].scatter(result['centers'][:, 0], result['centers'][:, 1], 
                      c='red', marker='x', s=200, linewidths=3)
    axes[1, i].set_title(f'적응적 온라인 클러스터링 - {title}\n'
                        f'({result["active_clusters"]}개 클러스터)')

plt.tight_layout()
plt.show()

# 5. 고급 클러스터링 기법 종합 비교
print("\n\n5. 고급 클러스터링 기법 종합 비교")
print("-" * 50)

def comprehensive_clustering_comparison(X, true_labels=None):
    """종합적인 클러스터링 비교"""
    from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
    from sklearn.mixture import GaussianMixture
    
    methods = {
        'K-Means': KMeans(n_clusters=3, random_state=42),
        'GMM': GaussianMixture(n_components=3, random_state=42),
        'Spectral': SpectralClustering(n_clusters=3, random_state=42),
        'Mean Shift': MeanShift(bandwidth=estimate_bandwidth(X, quantile=0.3)),
        'DBSCAN': DBSCAN(eps=0.5, min_samples=5),
        'Agglomerative': AgglomerativeClustering(n_clusters=3)
    }
    
    results = {}
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.ravel()
    
    for i, (name, method) in enumerate(methods.items()):
        try:
            if hasattr(method, 'fit_predict'):
                labels_pred = method.fit_predict(X)
            else:
                method.fit(X)
                labels_pred = method.predict(X)
            
            # 성능 평가
            if len(set(labels_pred)) > 1 and -1 not in labels_pred:
                silhouette = silhouette_score(X, labels_pred)
                calinski = calinski_harabasz_score(X, labels_pred)
            else:
                silhouette = -1
                calinski = -1
            
            if true_labels is not None:
                ari = adjusted_rand_score(true_labels, labels_pred)
            else:
                ari = None
            
            results[name] = {
                'labels': labels_pred,
                'silhouette': silhouette,
                'calinski': calinski,
                'ari': ari,
                'n_clusters': len(set(labels_pred)) - (1 if -1 in labels_pred else 0)
            }
            
            # 시각화
            scatter = axes[i].scatter(X[:, 0], X[:, 1], c=labels_pred, cmap='tab10', alpha=0.7)
            axes[i].set_title(f'{name}\nSil: {silhouette:.3f}, Clusters: {results[name]["n_clusters"]}')
            
        except Exception as e:
            print(f"Error with {name}: {e}")
            results[name] = None
    
    plt.tight_layout()
    plt.show()
    
    return results

# 종합 비교 실습
print("5.1 다양한 데이터셋에서의 알고리즘 성능 비교")

# 테스트 데이터셋들
test_datasets = {
    'Blobs': make_blobs(n_samples=300, centers=4, random_state=42),
    'Moons': make_moons(n_samples=300, noise=0.1, random_state=42),  
    'Circles': make_circles(n_samples=300, factor=0.5, noise=0.1, random_state=42)
}

comparison_summary = {}

for dataset_name, (X, y_true) in test_datasets.items():
    print(f"\n--- {dataset_name} 데이터셋 ---")
    X_scaled = StandardScaler().fit_transform(X)
    
    results = comprehensive_clustering_comparison(X_scaled, y_true)
    comparison_summary[dataset_name] = results
    
    # 성능 요약
    print("성능 요약:")
    for method_name, result in results.items():
        if result is not None:
            print(f"{method_name:15s}: Silhouette={result['silhouette']:6.3f}, "
                  f"ARI={result['ari']:6.3f if result['ari'] else 'N/A':>6s}, "
                  f"Clusters={result['n_clusters']:2d}")

# 최종 성능 매트릭스 생성
print("\n6. 최종 성능 요약 매트릭스")
print("-" * 50)

performance_df = pd.DataFrame()
for dataset_name, results in comparison_summary.items():
    for method_name, result in results.items():
        if result is not None:
            performance_df = pd.concat([performance_df, pd.DataFrame({
                'Dataset': [dataset_name],
                'Method': [method_name],
                'Silhouette': [result['silhouette']],
                'ARI': [result['ari']],
                'N_Clusters': [result['n_clusters']]
            })], ignore_index=True)

# 성능 히트맵
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Silhouette Score 히트맵
silhouette_pivot = performance_df.pivot(index='Method', columns='Dataset', values='Silhouette')
sns.heatmap(silhouette_pivot, annot=True, cmap='viridis', ax=axes[0], fmt='.3f')
axes[0].set_title('Silhouette Score 비교')

# ARI 히트맵
ari_pivot = performance_df.pivot(index='Method', columns='Dataset', values='ARI')
sns.heatmap(ari_pivot, annot=True, cmap='viridis', ax=axes[1], fmt='.3f')
axes[1].set_title('Adjusted Rand Index 비교')

plt.tight_layout()
plt.show()

print("\n" + "="*60)
print("Week 2: 고급 클러스터링 기법 완료!")
print("="*60)

print("\n주요 학습 내용:")
print("1. 가우시안 혼합 모델 (GMM)의 심화 이해와 모델 선택")
print("2. 스펙트럼 클러스터링의 수학적 원리와 구현")
print("3. Mean Shift 알고리즘과 적응적 대역폭 선택")
print("4. 온라인 클러스터링과 동적 클러스터 관리")
print("5. 다양한 고급 클러스터링 기법의 종합 비교")

print("\n실무 활용 팁:")
print("• 데이터의 특성에 따른 적절한 클러스터링 방법 선택")
print("• 스트리밍 데이터 환경에서의 실시간 클러스터링")
print("• 복잡한 형태의 클러스터 탐지를 위한 스펙트럼 방법 활용")
print("• 모드 기반 클러스터링으로 자연스러운 그룹 발견")