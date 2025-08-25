"""
머신러닝 중급 과정 - Week 4: 클러스터링 (Clustering)

학습 목표:
1. k-평균 클러스터링의 원리와 구현
2. 계층적 클러스터링 (병합, 분할) 이해
3. DBSCAN과 밀도 기반 클러스터링
4. 클러스터링 평가 지표와 최적 클러스터 수 결정

작성자: AI 튜터
작성일: 2025년
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs, make_moons, make_circles, load_iris
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, MeanShift, SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, calinski_harabasz_score, davies_bouldin_score,
                           adjusted_rand_score, normalized_mutual_info_score, homogeneity_score,
                           completeness_score, v_measure_score)
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class ClusteringTutorial:
    """클러스터링 학습을 위한 종합 클래스"""
    
    def __init__(self):
        """초기화"""
        self.models = {}
        self.results = {}
        
    def demonstrate_clustering_concept(self):
        """클러스터링의 기본 개념 시연"""
        print("=" * 60)
        print("🎯 클러스터링의 핵심 아이디어")
        print("=" * 60)
        
        print("\n📚 클러스터링이란?")
        print("  비지도 학습: 레이블 없이 데이터의 자연스러운 그룹 발견")
        print("  목표: 같은 클러스터 내 유사도 ↑, 다른 클러스터 간 유사도 ↓")
        
        print("\n🔧 주요 클러스터링 기법:")
        print("  1. 분할 기반 (Partitioning)")
        print("     - k-means: 중심점 기반")
        print("     - k-medoids: 실제 데이터 포인트를 중심으로")
        
        print("  2. 계층적 (Hierarchical)")
        print("     - 병합식: 개별→클러스터 (bottom-up)")
        print("     - 분할식: 전체→개별 (top-down)")
        
        print("  3. 밀도 기반 (Density-based)")
        print("     - DBSCAN: 밀도 연결 지점")
        print("     - OPTICS: 다양한 밀도 처리")
        
        print("  4. 분포 기반 (Distribution-based)")
        print("     - GMM: 가우시안 혼합 모델")
        
        # 다양한 형태의 데이터 생성 및 시각화
        self._visualize_clustering_scenarios()
        
    def _visualize_clustering_scenarios(self):
        """다양한 클러스터링 시나리오 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 시나리오 1: 명확히 분리된 클러스터
        X1, y1 = make_blobs(n_samples=300, centers=3, n_features=2, 
                          cluster_std=0.5, random_state=42)
        axes[0, 0].scatter(X1[:, 0], X1[:, 1], c=y1, cmap='viridis', alpha=0.6)
        axes[0, 0].set_title('명확히 분리된 클러스터')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 시나리오 2: 겹치는 클러스터
        X2, y2 = make_blobs(n_samples=300, centers=3, n_features=2, 
                          cluster_std=1.5, random_state=42)
        axes[0, 1].scatter(X2[:, 0], X2[:, 1], c=y2, cmap='viridis', alpha=0.6)
        axes[0, 1].set_title('겹치는 클러스터')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 시나리오 3: 달 모양 (비선형)
        X3, y3 = make_moons(n_samples=300, noise=0.1, random_state=42)
        axes[0, 2].scatter(X3[:, 0], X3[:, 1], c=y3, cmap='viridis', alpha=0.6)
        axes[0, 2].set_title('달 모양 (비선형)')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 시나리오 4: 동심원
        X4, y4 = make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=42)
        axes[1, 0].scatter(X4[:, 0], X4[:, 1], c=y4, cmap='viridis', alpha=0.6)
        axes[1, 0].set_title('동심원')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 시나리오 5: 밀도가 다른 클러스터
        np.random.seed(42)
        X5_1 = np.random.randn(100, 2) * 0.3
        X5_2 = np.random.randn(100, 2) * 1.5 + [5, 5]
        X5_3 = np.random.randn(100, 2) * 0.5 + [5, -5]
        X5 = np.vstack([X5_1, X5_2, X5_3])
        y5 = np.array([0]*100 + [1]*100 + [2]*100)
        axes[1, 1].scatter(X5[:, 0], X5[:, 1], c=y5, cmap='viridis', alpha=0.6)
        axes[1, 1].set_title('밀도가 다른 클러스터')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 시나리오 6: 길쭉한 클러스터
        from sklearn.datasets import make_classification
        X6, y6 = make_classification(n_samples=300, n_features=2, n_informative=2,
                                   n_redundant=0, n_clusters_per_class=1, n_classes=3,
                                   class_sep=1.5, random_state=42)
        axes[1, 2].scatter(X6[:, 0], X6[:, 1], c=y6, cmap='viridis', alpha=0.6)
        axes[1, 2].set_title('길쭉한 클러스터')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.suptitle('다양한 클러스터링 시나리오', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        print("\n💡 각 시나리오별 적합한 알고리즘:")
        print("  • 명확히 분리: k-means ✓")
        print("  • 겹치는 클러스터: GMM, 계층적")
        print("  • 비선형 (달, 원): DBSCAN, Spectral")
        print("  • 밀도 차이: DBSCAN, OPTICS")
        print("  • 길쭉한 형태: GMM, 계층적")
        
    def kmeans_clustering_demo(self):
        """k-평균 클러스터링 시연"""
        print("\n" + "=" * 60)
        print("🎯 k-평균 클러스터링 (k-Means Clustering)")
        print("=" * 60)
        
        print("📚 k-means 알고리즘:")
        print("  1. k개의 초기 중심점 설정")
        print("  2. 각 점을 가장 가까운 중심점에 할당")
        print("  3. 각 클러스터의 중심점 재계산")
        print("  4. 수렴할 때까지 2-3 반복")
        
        # 데이터 생성
        X, y_true = make_blobs(n_samples=500, centers=4, n_features=2, 
                             cluster_std=1.0, random_state=42)
        
        # k-means 단계별 시각화
        self._visualize_kmeans_steps(X)
        
        # 최적 k 선택 - Elbow Method
        self._elbow_method_demo(X)
        
        # 실루엣 분석
        self._silhouette_analysis(X)
        
        # k-means++와 random 초기화 비교
        self._compare_initialization_methods(X)
        
    def _visualize_kmeans_steps(self, X):
        """k-means 알고리즘 단계별 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        k = 4
        np.random.seed(42)
        
        # 초기 중심점
        initial_centers = X[np.random.choice(X.shape[0], k, replace=False)]
        
        # 수동으로 k-means 구현
        centers = initial_centers.copy()
        
        for step in range(6):
            ax = axes[step]
            
            # 각 점을 가장 가까운 중심에 할당
            distances = np.zeros((len(X), k))
            for i, center in enumerate(centers):
                distances[:, i] = np.linalg.norm(X - center, axis=1)
            
            labels = np.argmin(distances, axis=1)
            
            # 시각화
            for i in range(k):
                mask = labels == i
                ax.scatter(X[mask, 0], X[mask, 1], alpha=0.6, label=f'클러스터 {i}')
            
            ax.scatter(centers[:, 0], centers[:, 1], c='red', s=200, marker='X', 
                      edgecolors='black', linewidth=2, label='중심점')
            
            ax.set_title(f'반복 {step}')
            ax.grid(True, alpha=0.3)
            if step == 0:
                ax.legend()
            
            # 중심점 업데이트
            new_centers = np.zeros_like(centers)
            for i in range(k):
                mask = labels == i
                if np.any(mask):
                    new_centers[i] = X[mask].mean(axis=0)
                else:
                    new_centers[i] = centers[i]
            
            # 수렴 확인
            if np.allclose(centers, new_centers):
                for j in range(step+1, 6):
                    axes[j].axis('off')
                break
            
            centers = new_centers
        
        plt.suptitle('k-means 알고리즘 수렴 과정', fontsize=16)
        plt.tight_layout()
        plt.show()
        
    def _elbow_method_demo(self, X):
        """Elbow Method로 최적 k 찾기"""
        k_values = range(2, 11)
        inertias = []
        silhouette_scores = []
        
        for k in k_values:
            kmeans = KMeans(n_clusters=k, random_state=42)
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X, kmeans.labels_))
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Elbow curve
        axes[0].plot(k_values, inertias, 'bo-', linewidth=2, markersize=8)
        axes[0].set_xlabel('클러스터 수 (k)')
        axes[0].set_ylabel('Inertia (클러스터 내 제곱합)')
        axes[0].set_title('Elbow Method')
        axes[0].grid(True, alpha=0.3)
        
        # 엘보우 포인트 표시
        axes[0].axvline(x=4, color='red', linestyle='--', label='Elbow Point')
        axes[0].legend()
        
        # Silhouette scores
        axes[1].plot(k_values, silhouette_scores, 'go-', linewidth=2, markersize=8)
        axes[1].set_xlabel('클러스터 수 (k)')
        axes[1].set_ylabel('실루엣 점수')
        axes[1].set_title('실루엣 점수 변화')
        axes[1].grid(True, alpha=0.3)
        
        # 최적 k 표시
        best_k = k_values[np.argmax(silhouette_scores)]
        axes[1].axvline(x=best_k, color='red', linestyle='--', 
                       label=f'최적 k={best_k}')
        axes[1].legend()
        
        plt.tight_layout()
        plt.show()
        
        print(f"\n📊 최적 k 선택:")
        print(f"  Elbow Method: k=4 (급격한 감소가 완화되는 지점)")
        print(f"  실루엣 점수: k={best_k} (최고점)")
        
    def _silhouette_analysis(self, X):
        """실루엣 분석 상세"""
        from sklearn.metrics import silhouette_samples
        
        k = 4
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(X)
        
        silhouette_vals = silhouette_samples(X, labels)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 실루엣 플롯
        ax = axes[0]
        y_lower = 10
        
        for i in range(k):
            cluster_silhouette_vals = silhouette_vals[labels == i]
            cluster_silhouette_vals.sort()
            
            size_cluster_i = cluster_silhouette_vals.shape[0]
            y_upper = y_lower + size_cluster_i
            
            color = plt.cm.nipy_spectral(float(i) / k)
            ax.fill_betweenx(np.arange(y_lower, y_upper),
                            0, cluster_silhouette_vals,
                            facecolor=color, edgecolor=color, alpha=0.7)
            
            ax.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
            y_lower = y_upper + 10
        
        ax.set_title('클러스터별 실루엣 값')
        ax.set_xlabel('실루엣 계수')
        ax.set_ylabel('클러스터 레이블')
        
        # 평균 실루엣 점수
        silhouette_avg = np.mean(silhouette_vals)
        ax.axvline(x=silhouette_avg, color="red", linestyle="--", 
                  label=f'평균: {silhouette_avg:.3f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 클러스터 시각화
        ax = axes[1]
        colors = plt.cm.nipy_spectral(labels.astype(float) / k)
        ax.scatter(X[:, 0], X[:, 1], marker='.', s=30, lw=0, alpha=0.7,
                  c=colors, edgecolor='k')
        
        # 중심점
        centers = kmeans.cluster_centers_
        ax.scatter(centers[:, 0], centers[:, 1], marker='o',
                  c="white", alpha=1, s=200, edgecolor='k')
        
        for i, c in enumerate(centers):
            ax.scatter(c[0], c[1], marker='$%d$' % i, alpha=1,
                      s=50, edgecolor='k')
        
        ax.set_title('k-means 클러스터링 결과')
        ax.set_xlabel('특성 1')
        ax.set_ylabel('특성 2')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"\n📊 실루엣 분석 결과:")
        print(f"  평균 실루엣 점수: {silhouette_avg:.4f}")
        print(f"  해석: 0.7+ 우수, 0.5+ 양호, 0.25+ 보통")
        
    def _compare_initialization_methods(self, X):
        """초기화 방법 비교: k-means++ vs random"""
        n_init_trials = 10
        results = {'k-means++': [], 'random': []}
        
        for _ in range(n_init_trials):
            # k-means++
            kmeans_pp = KMeans(n_clusters=4, init='k-means++', n_init=1, random_state=None)
            kmeans_pp.fit(X)
            results['k-means++'].append(kmeans_pp.inertia_)
            
            # Random
            kmeans_rand = KMeans(n_clusters=4, init='random', n_init=1, random_state=None)
            kmeans_rand.fit(X)
            results['random'].append(kmeans_rand.inertia_)
        
        plt.figure(figsize=(10, 6))
        plt.boxplot([results['k-means++'], results['random']], 
                   labels=['k-means++', 'Random'])
        plt.ylabel('Inertia (낮을수록 좋음)')
        plt.title('초기화 방법 비교 (10회 시행)')
        plt.grid(True, alpha=0.3)
        plt.show()
        
        print(f"\n📊 초기화 방법 비교:")
        print(f"  k-means++ 평균: {np.mean(results['k-means++']):.2f}")
        print(f"  Random 평균: {np.mean(results['random']):.2f}")
        print(f"  💡 k-means++가 더 안정적이고 좋은 결과")
        
    def hierarchical_clustering_demo(self):
        """계층적 클러스터링 시연"""
        print("\n" + "=" * 60)
        print("🌳 계층적 클러스터링 (Hierarchical Clustering)")
        print("=" * 60)
        
        print("📚 계층적 클러스터링:")
        print("  • 병합식 (Agglomerative): 개별 → 전체")
        print("  • 덴드로그램으로 계층 구조 시각화")
        print("  • 연결 기준: single, complete, average, ward")
        
        # 데이터 생성
        np.random.seed(42)
        X, y_true = make_blobs(n_samples=50, centers=3, n_features=2, 
                             cluster_std=0.8, random_state=42)
        
        # 다양한 연결 기준 비교
        linkage_methods = ['single', 'complete', 'average', 'ward']
        
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        
        for i, method in enumerate(linkage_methods):
            # 덴드로그램
            ax = axes[0, i]
            Z = linkage(X, method=method)
            dendrogram(Z, ax=ax, no_labels=True)
            ax.set_title(f'{method.capitalize()} Linkage')
            ax.set_xlabel('샘플 인덱스')
            ax.set_ylabel('거리')
            
            # 클러스터링 결과
            ax = axes[1, i]
            clustering = AgglomerativeClustering(n_clusters=3, linkage=method)
            labels = clustering.fit_predict(X)
            
            ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.6)
            ax.set_title(f'{method.capitalize()} 클러스터링')
            ax.set_xlabel('특성 1')
            ax.set_ylabel('특성 2')
            ax.grid(True, alpha=0.3)
            
            # 성능 지표
            if method == 'ward':
                silhouette = silhouette_score(X, labels)
                print(f"\n  {method:8} - 실루엣 점수: {silhouette:.4f}")
        
        plt.tight_layout()
        plt.show()
        
        print("\n💡 연결 기준별 특징:")
        print("  • Single: 체인 현상 발생 가능")
        print("  • Complete: 구형 클러스터에 적합")
        print("  • Average: 균형잡힌 접근")
        print("  • Ward: 분산 최소화, 가장 일반적")
        
        # 덴드로그램으로 최적 클러스터 수 결정
        self._determine_optimal_clusters_from_dendrogram(X)
        
    def _determine_optimal_clusters_from_dendrogram(self, X):
        """덴드로그램으로 최적 클러스터 수 결정"""
        plt.figure(figsize=(12, 6))
        
        Z = linkage(X, method='ward')
        
        # 덴드로그램 그리기
        dendro = dendrogram(Z, no_labels=True)
        plt.title('덴드로그램으로 최적 클러스터 수 결정')
        plt.xlabel('샘플 인덱스')
        plt.ylabel('거리')
        
        # 수평선으로 컷 위치 표시
        threshold = 15  # 적절한 임계값
        plt.axhline(y=threshold, c='red', linestyle='--', label=f'임계값 = {threshold}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # 임계값에 따른 클러스터 수
        clusters = fcluster(Z, threshold, criterion='distance')
        n_clusters = len(np.unique(clusters))
        
        print(f"\n📊 덴드로그램 분석:")
        print(f"  임계값 {threshold}에서 클러스터 수: {n_clusters}")
        print(f"  💡 큰 거리 증가가 있는 지점에서 자르기")
        
    def dbscan_clustering_demo(self):
        """DBSCAN 밀도 기반 클러스터링"""
        print("\n" + "=" * 60)
        print("🎯 DBSCAN (Density-Based Clustering)")
        print("=" * 60)
        
        print("📚 DBSCAN 핵심 개념:")
        print("  • Core Point: ε 반경 내 MinPts 이상의 점")
        print("  • Border Point: Core point의 이웃")
        print("  • Noise Point: 어느 클러스터에도 속하지 않음")
        print("  • 임의 모양의 클러스터 발견 가능")
        print("  • 이상치 자동 탐지")
        
        # 달 모양 데이터로 시연
        X_moons, y_true = make_moons(n_samples=300, noise=0.1, random_state=42)
        
        # 스케일링 중요!
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_moons)
        
        # 다양한 매개변수로 DBSCAN 비교
        params = [
            {'eps': 0.1, 'min_samples': 5},
            {'eps': 0.2, 'min_samples': 5},
            {'eps': 0.3, 'min_samples': 5},
            {'eps': 0.2, 'min_samples': 10}
        ]
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # k-means 결과 (비교용)
        ax = axes[0, 0]
        kmeans = KMeans(n_clusters=2, random_state=42)
        kmeans_labels = kmeans.fit_predict(X_scaled)
        ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=kmeans_labels, cmap='viridis', alpha=0.6)
        ax.set_title('k-means (비교용)')
        ax.grid(True, alpha=0.3)
        
        # DBSCAN 결과들
        for i, param in enumerate(params):
            row = (i + 1) // 3
            col = (i + 1) % 3
            ax = axes[row, col]
            
            dbscan = DBSCAN(**param)
            labels = dbscan.fit_predict(X_scaled)
            
            # 노이즈는 검은색으로
            unique_labels = set(labels)
            colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_labels)))
            
            for k, col in zip(unique_labels, colors):
                if k == -1:  # 노이즈
                    col = [0, 0, 0, 1]
                    marker = 'x'
                else:
                    marker = 'o'
                
                class_member_mask = (labels == k)
                xy = X_scaled[class_member_mask]
                ax.scatter(xy[:, 0], xy[:, 1], c=[col], marker=marker, 
                          alpha=0.6, label=f'클러스터 {k}' if k != -1 else '노이즈')
            
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)
            
            ax.set_title(f'eps={param["eps"]}, min_samples={param["min_samples"]}\n'
                        f'클러스터: {n_clusters}, 노이즈: {n_noise}')
            ax.grid(True, alpha=0.3)
        
        # 실제 레이블
        ax = axes[1, 2]
        ax.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_true, cmap='viridis', alpha=0.6)
        ax.set_title('실제 레이블')
        ax.grid(True, alpha=0.3)
        
        plt.suptitle('DBSCAN 매개변수 효과', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        print("\n💡 DBSCAN 매개변수 선택:")
        print("  • eps ↑: 더 큰 클러스터, 노이즈 ↓")
        print("  • eps ↓: 더 작은 클러스터, 노이즈 ↑")
        print("  • min_samples ↑: 더 보수적, 노이즈 ↑")
        print("  • k-distance 그래프로 eps 추정 가능")
        
        # eps 선택을 위한 k-distance 그래프
        self._plot_k_distance_graph(X_scaled)
        
    def _plot_k_distance_graph(self, X):
        """k-distance 그래프로 최적 eps 찾기"""
        from sklearn.neighbors import NearestNeighbors
        
        k = 5  # min_samples와 같게 설정
        
        # k번째 최근접 이웃까지의 거리 계산
        nbrs = NearestNeighbors(n_neighbors=k).fit(X)
        distances, indices = nbrs.kneighbors(X)
        
        # k번째 이웃까지의 거리만 추출하고 정렬
        k_distances = distances[:, k-1]
        k_distances = np.sort(k_distances)
        
        plt.figure(figsize=(10, 6))
        plt.plot(k_distances)
        plt.xlabel('데이터 포인트 (정렬됨)')
        plt.ylabel(f'{k}번째 최근접 이웃까지의 거리')
        plt.title('k-distance 그래프 (eps 선택용)')
        plt.grid(True, alpha=0.3)
        
        # 엘보우 포인트 찾기 (예시)
        elbow_point = 0.2
        plt.axhline(y=elbow_point, color='red', linestyle='--', 
                   label=f'추천 eps = {elbow_point}')
        plt.legend()
        plt.show()
        
        print(f"\n📊 k-distance 그래프 분석:")
        print(f"  급격한 증가 지점(엘보우)을 eps로 선택")
        print(f"  추천 eps ≈ {elbow_point}")
        
    def clustering_evaluation_metrics(self):
        """클러스터링 평가 지표"""
        print("\n" + "=" * 60)
        print("📊 클러스터링 평가 지표")
        print("=" * 60)
        
        # 데이터 생성
        X, y_true = make_blobs(n_samples=300, centers=4, n_features=2, 
                             cluster_std=1.0, random_state=42)
        
        # 다양한 클러스터링 알고리즘 적용
        algorithms = {
            'K-Means': KMeans(n_clusters=4, random_state=42),
            'Hierarchical': AgglomerativeClustering(n_clusters=4),
            'DBSCAN': DBSCAN(eps=0.8, min_samples=5),
            'Mean Shift': MeanShift(bandwidth=2)
        }
        
        results = []
        
        for name, algorithm in algorithms.items():
            labels = algorithm.fit_predict(X)
            
            # 내부 평가 지표 (레이블 없이)
            if len(set(labels)) > 1:  # 최소 2개 클러스터
                sil_score = silhouette_score(X, labels)
                ch_score = calinski_harabasz_score(X, labels)
                db_score = davies_bouldin_score(X, labels)
            else:
                sil_score = ch_score = db_score = np.nan
            
            # 외부 평가 지표 (실제 레이블과 비교)
            ari = adjusted_rand_score(y_true, labels)
            nmi = normalized_mutual_info_score(y_true, labels)
            homogeneity = homogeneity_score(y_true, labels)
            completeness = completeness_score(y_true, labels)
            v_measure = v_measure_score(y_true, labels)
            
            results.append({
                '알고리즘': name,
                '실루엣': f"{sil_score:.3f}" if not np.isnan(sil_score) else "N/A",
                'CH지수': f"{ch_score:.1f}" if not np.isnan(ch_score) else "N/A",
                'DB지수': f"{db_score:.3f}" if not np.isnan(db_score) else "N/A",
                'ARI': f"{ari:.3f}",
                'NMI': f"{nmi:.3f}",
                'V-measure': f"{v_measure:.3f}"
            })
        
        results_df = pd.DataFrame(results)
        print("\n📊 클러스터링 평가 결과:")
        print(results_df.to_string(index=False))
        
        print("\n💡 평가 지표 해석:")
        print("\n내부 평가 (레이블 없이):")
        print("  • 실루엣: -1~1, 높을수록 좋음")
        print("  • CH 지수: 높을수록 좋음")
        print("  • DB 지수: 낮을수록 좋음")
        
        print("\n외부 평가 (실제 레이블과 비교):")
        print("  • ARI: -1~1, 1이 완벽")
        print("  • NMI: 0~1, 1이 완벽")
        print("  • V-measure: 동질성과 완전성의 조화평균")
        
    def real_world_application(self):
        """실제 응용: 고객 세분화"""
        print("\n" + "=" * 60)
        print("🛍️ 실전 프로젝트: 고객 세분화")
        print("=" * 60)
        
        # 가상의 고객 데이터 생성
        np.random.seed(42)
        n_customers = 1000
        
        # 특성: 연간 구매액, 구매 빈도, 최근 구매일로부터 경과일
        # RFM (Recency, Frequency, Monetary) 분석
        
        # 4개의 고객 그룹 시뮬레이션
        customer_data = []
        
        # VIP 고객 (높은 구매액, 높은 빈도, 최근 구매)
        vip = np.column_stack([
            np.random.normal(5000, 1000, 200),  # 구매액
            np.random.normal(50, 10, 200),      # 빈도
            np.random.normal(10, 5, 200)        # 경과일
        ])
        
        # 일반 고객
        regular = np.column_stack([
            np.random.normal(2000, 500, 300),
            np.random.normal(20, 8, 300),
            np.random.normal(30, 10, 300)
        ])
        
        # 신규 고객
        new = np.column_stack([
            np.random.normal(500, 200, 200),
            np.random.normal(3, 2, 200),
            np.random.normal(5, 3, 200)
        ])
        
        # 이탈 위험 고객
        churning = np.column_stack([
            np.random.normal(1500, 500, 300),
            np.random.normal(15, 5, 300),
            np.random.normal(90, 20, 300)
        ])
        
        X = np.vstack([vip, regular, new, churning])
        
        # 음수 값 제거
        X = np.abs(X)
        
        # 데이터프레임 생성
        customer_df = pd.DataFrame(X, columns=['구매액', '구매빈도', '경과일'])
        
        print("📊 고객 데이터 요약:")
        print(customer_df.describe().round(2))
        
        # 특성 스케일링
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 최적 클러스터 수 찾기
        silhouette_scores = []
        K = range(2, 8)
        
        for k in K:
            kmeans = KMeans(n_clusters=k, random_state=42)
            labels = kmeans.fit_predict(X_scaled)
            silhouette_scores.append(silhouette_score(X_scaled, labels))
        
        # 최적 k로 클러스터링
        optimal_k = K[np.argmax(silhouette_scores)]
        print(f"\n📊 최적 클러스터 수: {optimal_k}")
        
        kmeans = KMeans(n_clusters=optimal_k, random_state=42)
        customer_df['클러스터'] = kmeans.fit_predict(X_scaled)
        
        # 클러스터별 특성 분석
        print("\n🎯 클러스터별 고객 특성:")
        cluster_summary = customer_df.groupby('클러스터').agg({
            '구매액': ['mean', 'count'],
            '구매빈도': 'mean',
            '경과일': 'mean'
        }).round(2)
        
        print(cluster_summary)
        
        # 클러스터 해석 및 라벨링
        cluster_names = {}
        for i in range(optimal_k):
            cluster_data = customer_df[customer_df['클러스터'] == i]
            avg_monetary = cluster_data['구매액'].mean()
            avg_frequency = cluster_data['구매빈도'].mean()
            avg_recency = cluster_data['경과일'].mean()
            
            if avg_monetary > 3500 and avg_frequency > 35:
                cluster_names[i] = "VIP 고객"
            elif avg_recency > 70:
                cluster_names[i] = "이탈 위험"
            elif avg_monetary < 1000 and avg_frequency < 10:
                cluster_names[i] = "신규 고객"
            else:
                cluster_names[i] = "일반 고객"
        
        customer_df['고객유형'] = customer_df['클러스터'].map(cluster_names)
        
        # 시각화
        fig = plt.figure(figsize=(15, 10))
        
        # 3D 산점도
        ax = fig.add_subplot(221, projection='3d')
        
        for cluster in customer_df['클러스터'].unique():
            cluster_data = customer_df[customer_df['클러스터'] == cluster]
            ax.scatter(cluster_data['구매액'], 
                      cluster_data['구매빈도'], 
                      cluster_data['경과일'],
                      label=cluster_names[cluster],
                      alpha=0.6)
        
        ax.set_xlabel('구매액')
        ax.set_ylabel('구매빈도')
        ax.set_zlabel('경과일')
        ax.set_title('3D 고객 세분화')
        ax.legend()
        
        # 2D 투영들
        projections = [
            (222, '구매액', '구매빈도'),
            (223, '구매액', '경과일'),
            (224, '구매빈도', '경과일')
        ]
        
        for subplot, x_col, y_col in projections:
            ax = fig.add_subplot(subplot)
            for cluster in customer_df['클러스터'].unique():
                cluster_data = customer_df[customer_df['클러스터'] == cluster]
                ax.scatter(cluster_data[x_col], cluster_data[y_col],
                          label=cluster_names[cluster], alpha=0.6)
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title(f'{x_col} vs {y_col}')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 마케팅 전략 제안
        print("\n💼 클러스터별 마케팅 전략:")
        strategies = {
            "VIP 고객": "프리미엄 서비스, 개인화된 혜택, 충성도 프로그램",
            "일반 고객": "업셀링 기회, 구매 빈도 증대 캠페인",
            "신규 고객": "온보딩 프로그램, 첫 구매 할인, 제품 추천",
            "이탈 위험": "재활성화 캠페인, 특별 할인, 피드백 수집"
        }
        
        for cluster_name, strategy in strategies.items():
            count = (customer_df['고객유형'] == cluster_name).sum()
            if count > 0:
                print(f"\n  {cluster_name} ({count}명):")
                print(f"    → {strategy}")
        
    def advanced_clustering_techniques(self):
        """고급 클러스터링 기법"""
        print("\n" + "=" * 60)
        print("🎓 고급 클러스터링 기법")
        print("=" * 60)
        
        print("1. Spectral Clustering:")
        print("   • 그래프 이론 기반")
        print("   • 비선형 경계 처리 우수")
        print("   • 연결성 중시")
        
        print("\n2. Mean Shift:")
        print("   • 밀도 기반 + 중심 이동")
        print("   • 클러스터 수 자동 결정")
        print("   • 커널 밀도 추정")
        
        print("\n3. OPTICS:")
        print("   • DBSCAN의 확장")
        print("   • 다양한 밀도 처리")
        print("   • 계층적 클러스터링 구조")
        
        print("\n4. Gaussian Mixture Model:")
        print("   • 확률적 클러스터링")
        print("   • 소프트 할당")
        print("   • EM 알고리즘")
        
        # Spectral Clustering 예시
        X_circles, y_true = make_circles(n_samples=300, factor=0.5, noise=0.05, random_state=42)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # k-means (실패 케이스)
        kmeans = KMeans(n_clusters=2, random_state=42)
        kmeans_labels = kmeans.fit_predict(X_circles)
        axes[0].scatter(X_circles[:, 0], X_circles[:, 1], c=kmeans_labels, cmap='viridis')
        axes[0].set_title('k-means (실패)')
        axes[0].grid(True, alpha=0.3)
        
        # Spectral Clustering (성공)
        spectral = SpectralClustering(n_clusters=2, affinity='nearest_neighbors', 
                                     random_state=42)
        spectral_labels = spectral.fit_predict(X_circles)
        axes[1].scatter(X_circles[:, 0], X_circles[:, 1], c=spectral_labels, cmap='viridis')
        axes[1].set_title('Spectral Clustering (성공)')
        axes[1].grid(True, alpha=0.3)
        
        # 실제 레이블
        axes[2].scatter(X_circles[:, 0], X_circles[:, 1], c=y_true, cmap='viridis')
        axes[2].set_title('실제 레이블')
        axes[2].grid(True, alpha=0.3)
        
        plt.suptitle('비선형 경계에서 Spectral Clustering의 우수성', fontsize=14)
        plt.tight_layout()
        plt.show()
        
    def practical_tips(self):
        """실전 활용 팁"""
        print("\n" + "=" * 60)
        print("💡 클러스터링 실전 활용 팁")
        print("=" * 60)
        
        print("🎯 알고리즘 선택 가이드:")
        print("\n  구형 클러스터 + 크기 유사:")
        print("    → k-means (빠르고 효율적)")
        
        print("\n  임의 모양 + 노이즈 있음:")
        print("    → DBSCAN (밀도 기반)")
        
        print("\n  계층 구조 필요:")
        print("    → Hierarchical (덴드로그램)")
        
        print("\n  클러스터 수 모름:")
        print("    → DBSCAN, Mean Shift, X-means")
        
        print("\n  확률적 해석 필요:")
        print("    → Gaussian Mixture Model")
        
        print("\n🛠️ 전처리 체크리스트:")
        print("  ✓ 스케일링 필수 (거리 기반 알고리즘)")
        print("  ✓ 이상치 처리")
        print("  ✓ 차원 축소 고려 (고차원 데이터)")
        print("  ✓ 특성 선택/추출")
        
        print("\n📊 평가 전략:")
        print("  1. 내부 지표로 1차 평가")
        print("  2. 도메인 지식으로 해석")
        print("  3. 비즈니스 목표와 연결")
        print("  4. A/B 테스트로 검증")
        
        print("\n⚠️ 흔한 실수:")
        print("  • 스케일링 안 함")
        print("  • k를 임의로 정함")
        print("  • 단일 지표만 믿음")
        print("  • 해석 없이 사용")
        print("  • 검증 없이 배포")

def main():
    """메인 실행 함수"""
    print("🎯 머신러닝 중급 과정 - Week 4: 클러스터링")
    print("=" * 80)
    
    clustering_tutorial = ClusteringTutorial()
    
    try:
        # 1. 클러스터링 기본 개념
        clustering_tutorial.demonstrate_clustering_concept()
        
        # 2. k-평균 클러스터링
        clustering_tutorial.kmeans_clustering_demo()
        
        # 3. 계층적 클러스터링
        clustering_tutorial.hierarchical_clustering_demo()
        
        # 4. DBSCAN
        clustering_tutorial.dbscan_clustering_demo()
        
        # 5. 평가 지표
        clustering_tutorial.clustering_evaluation_metrics()
        
        # 6. 실제 응용 - 고객 세분화
        clustering_tutorial.real_world_application()
        
        # 7. 고급 기법
        clustering_tutorial.advanced_clustering_techniques()
        
        # 8. 실전 팁
        clustering_tutorial.practical_tips()
        
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("🎉 클러스터링 학습이 완료되었습니다!")
    print("다음 주제: Week 5 - 차원 축소 (Dimensionality Reduction)")
    print("=" * 80)

if __name__ == "__main__":
    main()