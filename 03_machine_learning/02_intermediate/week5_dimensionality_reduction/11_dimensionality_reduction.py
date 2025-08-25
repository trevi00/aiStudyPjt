"""
머신러닝 중급 과정 - Week 5: 차원 축소 (Dimensionality Reduction)

학습 목표:
1. 주성분 분석(PCA)의 원리와 구현
2. 선형 판별 분석(LDA)의 이해
3. t-SNE와 UMAP을 통한 비선형 차원 축소
4. 특성 선택 기법과 차원의 저주 해결

작성자: AI 튜터
작성일: 2025년
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, load_digits, make_classification, fetch_olivetti_faces
from sklearn.decomposition import PCA, FactorAnalysis, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE, MDS, Isomap, LocallyLinearEmbedding
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import (SelectKBest, f_classif, mutual_info_classif, 
                                     RFE, SelectFromModel, VarianceThreshold)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class DimensionalityReductionTutorial:
    """차원 축소 학습을 위한 종합 클래스"""
    
    def __init__(self):
        """초기화"""
        self.models = {}
        self.results = {}
        
    def demonstrate_curse_of_dimensionality(self):
        """차원의 저주 시연"""
        print("=" * 60)
        print("🎯 차원의 저주 (Curse of Dimensionality)")
        print("=" * 60)
        
        print("\n📚 차원의 저주란?")
        print("  • 고차원에서 데이터 간 거리가 균등해짐")
        print("  • 필요한 샘플 수가 기하급수적 증가")
        print("  • 대부분의 공간이 비어있게 됨")
        print("  • 머신러닝 모델 성능 저하")
        
        # 차원에 따른 거리 분포 변화 시연
        self._demonstrate_distance_distribution()
        
        # 샘플 밀도 변화 시연
        self._demonstrate_sample_density()
        
        print("\n💡 해결 방법:")
        print("  1. 차원 축소 (Dimensionality Reduction)")
        print("  2. 특성 선택 (Feature Selection)")
        print("  3. 정규화 (Regularization)")
        print("  4. 더 많은 데이터 수집")
        
    def _demonstrate_distance_distribution(self):
        """차원에 따른 거리 분포 변화"""
        dimensions = [2, 5, 10, 20, 50, 100]
        n_samples = 1000
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, dim in enumerate(dimensions):
            # 고차원 정규분포에서 샘플링
            np.random.seed(42)
            data = np.random.randn(n_samples, dim)
            
            # 원점으로부터의 거리 계산
            distances = np.linalg.norm(data, axis=1)
            
            ax = axes[i]
            ax.hist(distances, bins=30, alpha=0.7, density=True)
            ax.set_title(f'{dim}차원')
            ax.set_xlabel('원점으로부터의 거리')
            ax.set_ylabel('밀도')
            ax.grid(True, alpha=0.3)
            
            # 통계 정보
            mean_dist = np.mean(distances)
            std_dist = np.std(distances)
            ax.axvline(mean_dist, color='red', linestyle='--', 
                      label=f'평균: {mean_dist:.2f}')
            ax.legend()
        
        plt.suptitle('차원 증가에 따른 거리 분포 변화', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        print(f"\n📊 관찰 결과:")
        print(f"  • 차원이 높아질수록 거리 분포가 집중됨")
        print(f"  • 가장 가까운 점과 가장 먼 점의 차이가 줄어듦")
        print(f"  • 이웃 기반 알고리즘 성능 저하 원인")
        
    def _demonstrate_sample_density(self):
        """샘플 밀도 변화 시연"""
        dimensions = range(1, 21)
        sample_densities = []
        
        # 단위 하이퍼큐브에서의 샘플 밀도 계산
        n_samples = 1000
        
        for dim in dimensions:
            # dim차원 단위 하이퍼큐브 부피 = 1
            # 필요한 샘플 밀도 = n_samples / volume = n_samples
            # 하지만 실제로는 경계 효과로 인해 유효 밀도가 감소
            effective_density = n_samples / (2 ** dim)  # 간단화된 계산
            sample_densities.append(effective_density)
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.plot(dimensions, sample_densities, 'bo-', linewidth=2)
        plt.xlabel('차원 수')
        plt.ylabel('유효 샘플 밀도')
        plt.title('차원 증가에 따른 샘플 밀도 감소')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        
        # 필요한 샘플 수 (동일한 밀도 유지하려면)
        plt.subplot(1, 2, 2)
        required_samples = [10 ** dim for dim in dimensions]  # 지수적 증가
        plt.plot(dimensions, required_samples, 'ro-', linewidth=2)
        plt.xlabel('차원 수')
        plt.ylabel('필요한 샘플 수')
        plt.title('동일한 밀도 유지에 필요한 샘플 수')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    def pca_comprehensive_demo(self):
        """주성분 분석(PCA) 종합 시연"""
        print("\n" + "=" * 60)
        print("📊 주성분 분석 (Principal Component Analysis)")
        print("=" * 60)
        
        print("📚 PCA 핵심 개념:")
        print("  • 분산을 최대화하는 방향(주성분) 찾기")
        print("  • 고유벡터와 고유값을 통한 선형 변환")
        print("  • 정보 손실 최소화하며 차원 축소")
        print("  • 비지도 학습 방법")
        
        # 아이리스 데이터로 기본 PCA
        iris = load_iris()
        X, y = iris.data, iris.target
        
        # 스케일링
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # PCA 적용
        pca = PCA()
        X_pca = pca.fit_transform(X_scaled)
        
        # 결과 시각화
        self._visualize_pca_results(X_scaled, X_pca, y, pca, iris.feature_names, iris.target_names)
        
        # 설명된 분산비 분석
        self._analyze_explained_variance(pca)
        
        # PCA 단계별 과정 시연
        self._demonstrate_pca_steps(X_scaled, iris.feature_names)
        
        # 얼굴 이미지 PCA (고차원 예시)
        self._face_recognition_pca()
        
        self.models['pca'] = pca
        
    def _visualize_pca_results(self, X_original, X_pca, y, pca, feature_names, target_names):
        """PCA 결과 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 원본 데이터 (첫 2개 특성)
        ax = axes[0, 0]
        for i, target_name in enumerate(target_names):
            mask = y == i
            ax.scatter(X_original[mask, 0], X_original[mask, 1], 
                      label=target_name, alpha=0.7)
        ax.set_xlabel(feature_names[0])
        ax.set_ylabel(feature_names[1])
        ax.set_title('원본 데이터 (첫 2개 특성)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # PCA 변환 후 (첫 2개 주성분)
        ax = axes[0, 1]
        for i, target_name in enumerate(target_names):
            mask = y == i
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                      label=target_name, alpha=0.7)
        ax.set_xlabel('첫 번째 주성분')
        ax.set_ylabel('두 번째 주성분')
        ax.set_title('PCA 변환 후')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 원본 vs 다른 특성 조합들
        feature_pairs = [(0, 2), (0, 3), (1, 2), (1, 3)]
        
        for idx, (i, j) in enumerate(feature_pairs):
            row = (idx + 2) // 3
            col = (idx + 2) % 3
            if row < 2 and col < 3:
                ax = axes[row, col]
                for k, target_name in enumerate(target_names):
                    mask = y == k
                    ax.scatter(X_original[mask, i], X_original[mask, j], 
                              label=target_name, alpha=0.7)
                ax.set_xlabel(feature_names[i])
                ax.set_ylabel(feature_names[j])
                ax.set_title(f'{feature_names[i]} vs {feature_names[j]}')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        plt.suptitle('PCA 변환 전후 비교', fontsize=16)
        plt.tight_layout()
        plt.show()
        
    def _analyze_explained_variance(self, pca):
        """설명된 분산비 분석"""
        explained_variance_ratio = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance_ratio)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 개별 주성분의 설명된 분산비
        ax = axes[0]
        components = range(1, len(explained_variance_ratio) + 1)
        ax.bar(components, explained_variance_ratio, alpha=0.7)
        ax.set_xlabel('주성분')
        ax.set_ylabel('설명된 분산비')
        ax.set_title('주성분별 설명된 분산비')
        ax.grid(True, alpha=0.3)
        
        # 누적 분산비
        ax = axes[1]
        ax.plot(components, cumulative_variance, 'bo-', linewidth=2, markersize=8)
        ax.set_xlabel('주성분 개수')
        ax.set_ylabel('누적 설명된 분산비')
        ax.set_title('누적 설명된 분산비')
        ax.axhline(y=0.8, color='red', linestyle='--', label='80% 임계값')
        ax.axhline(y=0.95, color='orange', linestyle='--', label='95% 임계값')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 결과 출력
        print(f"\n📊 분산 분석 결과:")
        for i, var_ratio in enumerate(explained_variance_ratio):
            print(f"  주성분 {i+1}: {var_ratio:.3f} ({var_ratio*100:.1f}%)")
        
        print(f"\n💡 차원 축소 권장사항:")
        n_80 = np.argmax(cumulative_variance >= 0.8) + 1
        n_95 = np.argmax(cumulative_variance >= 0.95) + 1
        print(f"  • 80% 분산 유지: {n_80}개 주성분")
        print(f"  • 95% 분산 유지: {n_95}개 주성분")
        
    def _demonstrate_pca_steps(self, X, feature_names):
        """PCA 단계별 과정 시연"""
        print(f"\n🔍 PCA 단계별 계산 과정:")
        
        # 1단계: 공분산 행렬 계산
        cov_matrix = np.cov(X.T)
        print(f"\n1단계: 공분산 행렬 ({cov_matrix.shape}):")
        print(f"대각선 원소 (분산): {np.diag(cov_matrix)}")
        
        # 2단계: 고유값과 고유벡터 계산
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
        
        # 고유값 크기순으로 정렬
        idx = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        print(f"\n2단계: 고유값 (분산):")
        for i, val in enumerate(eigenvalues):
            print(f"  주성분 {i+1}: {val:.3f}")
        
        # 3단계: 주성분 방향 시각화 (2D로 투영)
        if X.shape[1] >= 2:
            plt.figure(figsize=(12, 5))
            
            # 원본 데이터 투영 (첫 2개 특성만)
            plt.subplot(1, 2, 1)
            plt.scatter(X[:, 0], X[:, 1], alpha=0.6)
            
            # 주성분 방향 화살표
            origin = np.mean(X[:, :2], axis=0)
            for i in range(2):
                plt.arrow(origin[0], origin[1], 
                         eigenvectors[0, i] * np.sqrt(eigenvalues[i]),
                         eigenvectors[1, i] * np.sqrt(eigenvalues[i]),
                         head_width=0.1, head_length=0.1, 
                         fc=f'C{i}', ec=f'C{i}', alpha=0.8,
                         label=f'주성분 {i+1}')
            
            plt.xlabel(feature_names[0])
            plt.ylabel(feature_names[1])
            plt.title('주성분 방향 (첫 2개 특성 공간)')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.axis('equal')
            
            # 변환된 데이터
            plt.subplot(1, 2, 2)
            X_transformed = X @ eigenvectors
            plt.scatter(X_transformed[:, 0], X_transformed[:, 1], alpha=0.6)
            plt.xlabel('첫 번째 주성분')
            plt.ylabel('두 번째 주성분')
            plt.title('주성분 공간으로 변환')
            plt.grid(True, alpha=0.3)
            plt.axis('equal')
            
            plt.tight_layout()
            plt.show()
        
    def _face_recognition_pca(self):
        """얼굴 인식 PCA (고차원 예시)"""
        print(f"\n👤 고차원 예시: 얼굴 이미지 PCA (Eigenfaces)")
        
        try:
            # 올리베티 얼굴 데이터셋 로드
            faces = fetch_olivetti_faces(shuffle=True, random_state=42)
            X_faces = faces.data
            y_faces = faces.target
            
            print(f"  데이터 크기: {X_faces.shape}")
            print(f"  이미지 크기: 64x64 = {64*64}차원")
            print(f"  인물 수: {len(np.unique(y_faces))}")
            
            # PCA 적용
            n_components = 150
            pca_faces = PCA(n_components=n_components, whiten=True, random_state=42)
            X_faces_pca = pca_faces.fit_transform(X_faces)
            
            # 주요 고유얼굴들 (eigenfaces) 시각화
            fig, axes = plt.subplots(3, 8, figsize=(16, 6))
            axes = axes.ravel()
            
            # 원본 얼굴들
            for i in range(8):
                axes[i].imshow(X_faces[i].reshape(64, 64), cmap='gray')
                axes[i].set_title(f'원본 {i+1}')
                axes[i].axis('off')
            
            # 고유얼굴들 (eigenfaces)
            for i in range(8):
                eigenface = pca_faces.components_[i].reshape(64, 64)
                axes[i+8].imshow(eigenface, cmap='gray')
                axes[i+8].set_title(f'고유얼굴 {i+1}')
                axes[i+8].axis('off')
            
            # 재구성된 얼굴들
            X_reconstructed = pca_faces.inverse_transform(X_faces_pca)
            for i in range(8):
                axes[i+16].imshow(X_reconstructed[i].reshape(64, 64), cmap='gray')
                axes[i+16].set_title(f'재구성 {i+1}')
                axes[i+16].axis('off')
            
            plt.suptitle('PCA 기반 얼굴 압축 및 재구성', fontsize=14)
            plt.tight_layout()
            plt.show()
            
            # 압축률과 재구성 품질
            original_size = X_faces.size
            compressed_size = X_faces_pca.size + pca_faces.components_.size
            compression_ratio = original_size / compressed_size
            
            print(f"\n📊 압축 결과:")
            print(f"  원본 크기: {original_size:,} 요소")
            print(f"  압축 후: {compressed_size:,} 요소")
            print(f"  압축률: {compression_ratio:.1f}배")
            print(f"  설명된 분산: {pca_faces.explained_variance_ratio_.sum():.1%}")
            
            self.models['face_pca'] = pca_faces
            
        except Exception as e:
            print(f"  ⚠️ 얼굴 데이터 로딩 실패: {e}")
            print(f"  대신 간단한 고차원 예시로 진행합니다.")
            
    def lda_demonstration(self):
        """선형 판별 분석(LDA) 시연"""
        print("\n" + "=" * 60)
        print("🎯 선형 판별 분석 (Linear Discriminant Analysis)")
        print("=" * 60)
        
        print("📚 LDA vs PCA:")
        print("  PCA: 분산 최대화 (비지도 학습)")
        print("  LDA: 클래스 분리 최대화 (지도 학습)")
        print("  LDA: 클래스 내 분산 ↓, 클래스 간 분산 ↑")
        
        # 아이리스 데이터로 비교
        iris = load_iris()
        X, y = iris.data, iris.target
        
        # 스케일링
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # PCA와 LDA 동시 적용
        pca = PCA(n_components=2)
        lda = LinearDiscriminantAnalysis(n_components=2)
        
        X_pca = pca.fit_transform(X_scaled)
        X_lda = lda.fit_transform(X_scaled, y)
        
        # 결과 비교 시각화
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        target_names = iris.target_names
        colors = ['red', 'green', 'blue']
        
        # 원본 데이터 (첫 2개 특성)
        ax = axes[0]
        for i, (target_name, color) in enumerate(zip(target_names, colors)):
            mask = y == i
            ax.scatter(X_scaled[mask, 0], X_scaled[mask, 1], 
                      c=color, label=target_name, alpha=0.7)
        ax.set_xlabel(iris.feature_names[0])
        ax.set_ylabel(iris.feature_names[1])
        ax.set_title('원본 데이터')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # PCA 결과
        ax = axes[1]
        for i, (target_name, color) in enumerate(zip(target_names, colors)):
            mask = y == i
            ax.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                      c=color, label=target_name, alpha=0.7)
        ax.set_xlabel('첫 번째 주성분')
        ax.set_ylabel('두 번째 주성분')
        ax.set_title('PCA (비지도)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # LDA 결과
        ax = axes[2]
        for i, (target_name, color) in enumerate(zip(target_names, colors)):
            mask = y == i
            ax.scatter(X_lda[mask, 0], X_lda[mask, 1], 
                      c=color, label=target_name, alpha=0.7)
        ax.set_xlabel('첫 번째 판별함수')
        ax.set_ylabel('두 번째 판별함수')
        ax.set_title('LDA (지도)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 분류 성능 비교
        self._compare_classification_performance(X_scaled, X_pca, X_lda, y)
        
        self.models['lda'] = lda
        
    def _compare_classification_performance(self, X_original, X_pca, X_lda, y):
        """차원 축소 후 분류 성능 비교"""
        X_train_orig, X_test_orig, y_train, y_test = train_test_split(
            X_original, y, test_size=0.3, random_state=42, stratify=y
        )
        X_train_pca, X_test_pca, _, _ = train_test_split(
            X_pca, y, test_size=0.3, random_state=42, stratify=y
        )
        X_train_lda, X_test_lda, _, _ = train_test_split(
            X_lda, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # 로지스틱 회귀로 성능 비교
        clf = LogisticRegression(random_state=42)
        
        datasets = [
            ('원본 (4D)', X_train_orig, X_test_orig),
            ('PCA (2D)', X_train_pca, X_test_pca),
            ('LDA (2D)', X_train_lda, X_test_lda)
        ]
        
        results = []
        for name, X_train, X_test in datasets:
            clf.fit(X_train, y_train)
            accuracy = clf.score(X_test, y_test)
            results.append({'데이터': name, '정확도': f"{accuracy:.4f}"})
        
        results_df = pd.DataFrame(results)
        print(f"\n📊 분류 성능 비교 (로지스틱 회귀):")
        print(results_df.to_string(index=False))
        
        print(f"\n💡 관찰 결과:")
        print(f"  • LDA는 클래스 정보를 활용하여 더 나은 분리 달성")
        print(f"  • 차원 축소 후에도 분류 성능 유지 가능")
        
    def nonlinear_dimensionality_reduction(self):
        """비선형 차원 축소 기법들"""
        print("\n" + "=" * 60)
        print("🌀 비선형 차원 축소 기법들")
        print("=" * 60)
        
        print("📚 비선형 차원 축소의 필요성:")
        print("  • 실제 데이터는 종종 비선형 매니폴드 구조")
        print("  • PCA/LDA로는 포착 불가능한 패턴")
        print("  • 복잡한 데이터 구조 보존")
        
        # 스위스 롤 데이터 생성
        from sklearn.datasets import make_swiss_roll
        X_swiss, color = make_swiss_roll(n_samples=1500, noise=0.05, random_state=42)
        
        # 다양한 비선형 차원 축소 기법 적용
        methods = {
            't-SNE': TSNE(n_components=2, random_state=42, perplexity=30),
            'Isomap': Isomap(n_components=2, n_neighbors=12),
            'LLE': LocallyLinearEmbedding(n_components=2, n_neighbors=12, random_state=42),
            'MDS': MDS(n_components=2, random_state=42)
        }
        
        # PCA도 비교용으로 포함
        pca_swiss = PCA(n_components=2)
        X_pca_swiss = pca_swiss.fit_transform(X_swiss)
        
        # 결과 시각화
        fig = plt.figure(figsize=(15, 12))
        
        # 3D 원본 데이터
        ax = fig.add_subplot(2, 3, 1, projection='3d')
        ax.scatter(X_swiss[:, 0], X_swiss[:, 1], X_swiss[:, 2], c=color, cmap='viridis')
        ax.set_title('원본 스위스 롤 (3D)')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        
        # PCA 결과
        ax = fig.add_subplot(2, 3, 2)
        ax.scatter(X_pca_swiss[:, 0], X_pca_swiss[:, 1], c=color, cmap='viridis')
        ax.set_title('PCA (선형)')
        ax.set_xlabel('첫 번째 주성분')
        ax.set_ylabel('두 번째 주성분')
        ax.grid(True, alpha=0.3)
        
        # 비선형 방법들
        plot_idx = 3
        for name, method in methods.items():
            print(f"  🔄 {name} 실행 중...")
            try:
                X_embedded = method.fit_transform(X_swiss)
                
                ax = fig.add_subplot(2, 3, plot_idx)
                ax.scatter(X_embedded[:, 0], X_embedded[:, 1], c=color, cmap='viridis')
                ax.set_title(f'{name} (비선형)')
                ax.set_xlabel('첫 번째 차원')
                ax.set_ylabel('두 번째 차원')
                ax.grid(True, alpha=0.3)
                
                plot_idx += 1
                
            except Exception as e:
                print(f"    ⚠️ {name} 실행 실패: {e}")
        
        plt.tight_layout()
        plt.show()
        
        # 각 방법의 특징 설명
        self._explain_nonlinear_methods()
        
    def _explain_nonlinear_methods(self):
        """비선형 차원 축소 방법들 설명"""
        print(f"\n💡 각 방법의 특징:")
        
        print(f"\n  🎯 t-SNE (t-distributed Stochastic Neighbor Embedding):")
        print(f"    • 국소적 구조 보존에 우수")
        print(f"    • 클러스터 시각화에 최적")
        print(f"    • 계산 복잡도 높음 (대용량 데이터 부적합)")
        print(f"    • perplexity 매개변수 중요")
        
        print(f"\n  🗺️ Isomap (Isometric Mapping):")
        print(f"    • 측지선 거리 기반")
        print(f"    • 전역적 비선형 구조 보존")
        print(f"    • 매니폴드가 볼록할 때 효과적")
        
        print(f"\n  🔗 LLE (Locally Linear Embedding):")
        print(f"    • 국소적 선형 관계 보존")
        print(f"    • 계산 효율적")
        print(f"    • 매니폴드 가정 중요")
        
        print(f"\n  📏 MDS (Multidimensional Scaling):")
        print(f"    • 거리 관계 보존")
        print(f"    • 고전적 방법")
        print(f"    • 스트레스 최소화")
        
        print(f"\n  🆚 UMAP (Uniform Manifold Approximation):")
        print(f"    • t-SNE보다 빠름")
        print(f"    • 전역 구조도 어느 정도 보존")
        print(f"    • 현재 가장 인기 있는 방법 중 하나")
        
    def feature_selection_techniques(self):
        """특성 선택 기법들"""
        print("\n" + "=" * 60)
        print("🎛️ 특성 선택 (Feature Selection)")
        print("=" * 60)
        
        print("📚 특성 선택 vs 차원 축소:")
        print("  차원 축소: 새로운 특성 생성 (선형결합)")
        print("  특성 선택: 기존 특성 중에서 선택")
        print("  장점: 해석성 유지, 원본 특성 의미 보존")
        
        # 고차원 데이터 생성
        X, y = make_classification(n_samples=1000, n_features=50, n_informative=10,
                                 n_redundant=10, n_clusters_per_class=1, 
                                 random_state=42)
        
        feature_names = [f'특성_{i+1}' for i in range(X.shape[1])]
        
        print(f"\n📊 데이터 정보:")
        print(f"  샘플 수: {X.shape[0]}")
        print(f"  전체 특성 수: {X.shape[1]}")
        print(f"  유용한 특성 수: 10개 (시뮬레이션)")
        
        # 1. 필터 방법 (Filter Methods)
        print(f"\n🔍 1. 필터 방법 (Filter Methods):")
        self._filter_methods_demo(X, y, feature_names)
        
        # 2. 래퍼 방법 (Wrapper Methods)
        print(f"\n🔄 2. 래퍼 방법 (Wrapper Methods):")
        self._wrapper_methods_demo(X, y, feature_names)
        
        # 3. 임베디드 방법 (Embedded Methods)
        print(f"\n🎯 3. 임베디드 방법 (Embedded Methods):")
        self._embedded_methods_demo(X, y, feature_names)
        
        # 성능 비교
        self._compare_feature_selection_performance(X, y)
        
    def _filter_methods_demo(self, X, y, feature_names):
        """필터 방법 시연"""
        print("  통계적 검정 기반으로 특성과 타겟 간 관계 평가")
        
        # 분산 기반 선택
        var_selector = VarianceThreshold(threshold=0.1)
        X_var = var_selector.fit_transform(X)
        print(f"  분산 임계값 (0.1): {X.shape[1]} → {X_var.shape[1]}개 특성")
        
        # 유니변량 통계 검정
        k_best = SelectKBest(score_func=f_classif, k=15)
        X_kbest = k_best.fit_transform(X, y)
        
        # 상위 특성들과 점수
        scores = k_best.scores_
        selected_features = k_best.get_support(indices=True)
        
        # 시각화
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.bar(range(len(scores)), scores, alpha=0.7)
        plt.bar(selected_features, scores[selected_features], 
               color='red', alpha=0.8, label='선택된 특성')
        plt.xlabel('특성 인덱스')
        plt.ylabel('F-점수')
        plt.title('유니변량 특성 선택 (F-통계량)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 상호 정보량
        mi_selector = SelectKBest(score_func=mutual_info_classif, k=15)
        mi_selector.fit(X, y)
        mi_scores = mi_selector.scores_
        mi_selected = mi_selector.get_support(indices=True)
        
        plt.subplot(1, 2, 2)
        plt.bar(range(len(mi_scores)), mi_scores, alpha=0.7)
        plt.bar(mi_selected, mi_scores[mi_selected], 
               color='green', alpha=0.8, label='선택된 특성')
        plt.xlabel('특성 인덱스')
        plt.ylabel('상호 정보량')
        plt.title('상호 정보량 기반 특성 선택')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"  F-통계량 기반: 상위 15개 특성 선택")
        print(f"  상호 정보량 기반: 상위 15개 특성 선택")
        
    def _wrapper_methods_demo(self, X, y, feature_names):
        """래퍼 방법 시연"""
        print("  모델 성능을 직접 평가하여 특성 선택")
        
        # 순환 특성 제거 (Recursive Feature Elimination)
        estimator = RandomForestClassifier(n_estimators=50, random_state=42)
        rfe = RFE(estimator=estimator, n_features_to_select=15)
        X_rfe = rfe.fit_transform(X, y)
        
        # 특성 순위
        feature_ranking = rfe.ranking_
        selected_features = rfe.get_support(indices=True)
        
        # 시각화
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        colors = ['red' if rank == 1 else 'lightblue' for rank in feature_ranking]
        plt.bar(range(len(feature_ranking)), feature_ranking, color=colors, alpha=0.7)
        plt.xlabel('특성 인덱스')
        plt.ylabel('순위 (1이 최고)')
        plt.title('RFE 특성 순위')
        plt.grid(True, alpha=0.3)
        
        # 특성 중요도 (선택된 특성들)
        estimator.fit(X[:, selected_features], y)
        importances = estimator.feature_importances_
        
        plt.subplot(1, 2, 2)
        plt.bar(range(len(importances)), importances, alpha=0.7)
        plt.xlabel('선택된 특성 인덱스')
        plt.ylabel('중요도')
        plt.title('선택된 특성들의 중요도')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"  RFE: {X.shape[1]} → {X_rfe.shape[1]}개 특성")
        print(f"  선택된 특성: {list(selected_features[:5])}... (상위 5개)")
        
    def _embedded_methods_demo(self, X, y, feature_names):
        """임베디드 방법 시연"""
        print("  모델 훈련 과정에서 자동으로 특성 선택")
        
        # L1 정규화 기반 (Lasso)
        from sklearn.linear_model import LassoCV
        
        lasso_cv = LassoCV(cv=5, random_state=42)
        lasso_cv.fit(X, y)
        
        # 0이 아닌 계수를 가진 특성 선택
        lasso_selector = SelectFromModel(lasso_cv, prefit=True)
        X_lasso = lasso_selector.transform(X)
        
        # 랜덤 포레스트 중요도 기반
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        
        rf_selector = SelectFromModel(rf, prefit=True)
        X_rf = rf_selector.transform(X)
        
        # 시각화
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Lasso 계수
        ax = axes[0, 0]
        lasso_coef = np.abs(lasso_cv.coef_)
        selected_lasso = lasso_selector.get_support()
        
        colors = ['red' if selected else 'lightblue' 
                 for selected in selected_lasso]
        ax.bar(range(len(lasso_coef)), lasso_coef, color=colors, alpha=0.7)
        ax.set_xlabel('특성 인덱스')
        ax.set_ylabel('|Lasso 계수|')
        ax.set_title('Lasso 정규화 특성 선택')
        ax.grid(True, alpha=0.3)
        
        # 랜덤 포레스트 중요도
        ax = axes[0, 1]
        rf_importance = rf.feature_importances_
        selected_rf = rf_selector.get_support()
        
        colors = ['red' if selected else 'lightblue' 
                 for selected in selected_rf]
        ax.bar(range(len(rf_importance)), rf_importance, color=colors, alpha=0.7)
        ax.set_xlabel('특성 인덱스')
        ax.set_ylabel('특성 중요도')
        ax.set_title('랜덤 포레스트 중요도 기반 선택')
        ax.grid(True, alpha=0.3)
        
        # 정규화 경로 (Lasso)
        ax = axes[1, 0]
        alphas = lasso_cv.alphas_
        coef_path = []
        for alpha in alphas:
            lasso_temp = LassoCV.path(X, y, alphas=[alpha])[1].ravel()
            coef_path.append(lasso_temp)
        
        coef_path = np.array(coef_path).T
        for i in range(min(10, coef_path.shape[0])):  # 처음 10개 특성만
            ax.plot(alphas, coef_path[i], alpha=0.7, label=f'특성 {i}')
        
        ax.set_xscale('log')
        ax.set_xlabel('정규화 강도 (alpha)')
        ax.set_ylabel('계수 크기')
        ax.set_title('Lasso 정규화 경로')
        ax.grid(True, alpha=0.3)
        ax.axvline(lasso_cv.alpha_, color='red', linestyle='--', 
                  label=f'최적 alpha={lasso_cv.alpha_:.3f}')
        ax.legend()
        
        # 특성 수 비교
        ax = axes[1, 1]
        methods = ['원본', 'Lasso', 'Random Forest']
        n_features = [X.shape[1], X_lasso.shape[1], X_rf.shape[1]]
        
        bars = ax.bar(methods, n_features, alpha=0.7, 
                     color=['blue', 'red', 'green'])
        ax.set_ylabel('특성 수')
        ax.set_title('방법별 선택된 특성 수')
        ax.grid(True, alpha=0.3)
        
        # 막대 위에 숫자 표시
        for bar, n in zip(bars, n_features):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                   str(n), ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        print(f"  Lasso 정규화: {X.shape[1]} → {X_lasso.shape[1]}개 특성")
        print(f"  랜덤 포레스트: {X.shape[1]} → {X_rf.shape[1]}개 특성")
        
    def _compare_feature_selection_performance(self, X, y):
        """특성 선택 방법별 성능 비교"""
        print(f"\n📊 특성 선택 방법별 성능 비교:")
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # 다양한 특성 선택 방법들
        selectors = {
            '원본': None,
            'SelectKBest': SelectKBest(f_classif, k=15),
            'RFE': RFE(RandomForestClassifier(n_estimators=50, random_state=42), 
                      n_features_to_select=15),
            'Lasso': SelectFromModel(LassoCV(cv=3, random_state=42)),
            'RF 중요도': SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42))
        }
        
        # 분류기
        clf = LogisticRegression(random_state=42, max_iter=1000)
        
        results = []
        
        for name, selector in selectors.items():
            if selector is None:
                # 원본 데이터
                X_train_sel = X_train
                X_test_sel = X_test
                n_features = X_train.shape[1]
            else:
                # 특성 선택 적용
                X_train_sel = selector.fit_transform(X_train, y_train)
                X_test_sel = selector.transform(X_test)
                n_features = X_train_sel.shape[1]
            
            # 모델 훈련 및 평가
            clf.fit(X_train_sel, y_train)
            accuracy = clf.score(X_test_sel, y_test)
            
            results.append({
                '방법': name,
                '특성 수': n_features,
                '정확도': f"{accuracy:.4f}"
            })
        
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        
        print(f"\n💡 관찰 결과:")
        print(f"  • 적절한 특성 선택으로 성능 향상 가능")
        print(f"  • 차원 축소로 과적합 방지")
        print(f"  • 계산 효율성 증대")
        
    def practical_guidelines(self):
        """실전 활용 가이드라인"""
        print("\n" + "=" * 60)
        print("💡 차원 축소 실전 활용 가이드라인")
        print("=" * 60)
        
        print("🎯 방법 선택 가이드:")
        
        print("\n  📊 PCA (주성분 분석):")
        print("    언제: 연속형 데이터, 노이즈 제거")
        print("    장점: 빠름, 해석 가능, 안정적")
        print("    단점: 선형 관계만, 모든 특성 필요")
        print("    팁: 95% 분산 유지 권장")
        
        print("\n  🎯 LDA (선형 판별 분석):")
        print("    언제: 분류 문제, 클래스 분리 최적화")
        print("    장점: 지도 학습, 분류 성능 향상")
        print("    단점: 클래스 수-1로 차원 제한")
        print("    팁: 클래스 균형 확인")
        
        print("\n  🌀 t-SNE:")
        print("    언제: 시각화, 클러스터 구조 탐색")
        print("    장점: 비선형, 국소 구조 보존")
        print("    단점: 느림, 매개변수 민감")
        print("    팁: perplexity 5~50, 여러 번 실행")
        
        print("\n  🗺️ UMAP:")
        print("    언제: t-SNE 대안, 대용량 데이터")
        print("    장점: 빠름, 전역 구조도 보존")
        print("    단점: 상대적으로 새로운 방법")
        print("    팁: n_neighbors 조정")
        
        print("\n  🎛️ 특성 선택:")
        print("    언제: 해석성 중요, 원본 특성 의미 보존")
        print("    장점: 해석 가능, 도메인 지식 활용")
        print("    단점: 특성 간 상호작용 무시")
        print("    팁: 도메인 전문가와 협업")
        
        print("\n🛠️ 실전 워크플로우:")
        print("  1. 데이터 탐색 및 전처리")
        print("  2. 차원의 저주 여부 확인")
        print("  3. 목적에 따른 방법 선택")
        print("  4. 여러 방법 비교 실험")
        print("  5. 다운스트림 태스크 성능 검증")
        print("  6. 해석 및 검증")
        
        print("\n⚠️ 주의사항:")
        print("  • 스케일링 필수 (거리 기반 방법)")
        print("  • 정보 손실 모니터링")
        print("  • 과적합 방지")
        print("  • 재현 가능성 확보")
        print("  • 비즈니스 목표와 연계")
        
        print("\n📈 성능 평가:")
        print("  • 재구성 오차 (PCA)")
        print("  • 분류/회귀 성능 (지도 학습)")
        print("  • 클러스터링 품질 (비지도 학습)")
        print("  • 시각적 품질 (시각화)")
        print("  • 계산 효율성")

def main():
    """메인 실행 함수"""
    print("🎯 머신러닝 중급 과정 - Week 5: 차원 축소")
    print("=" * 80)
    
    dr_tutorial = DimensionalityReductionTutorial()
    
    try:
        # 1. 차원의 저주 시연
        dr_tutorial.demonstrate_curse_of_dimensionality()
        
        # 2. PCA 종합 분석
        dr_tutorial.pca_comprehensive_demo()
        
        # 3. LDA 시연
        dr_tutorial.lda_demonstration()
        
        # 4. 비선형 차원 축소
        dr_tutorial.nonlinear_dimensionality_reduction()
        
        # 5. 특성 선택 기법
        dr_tutorial.feature_selection_techniques()
        
        # 6. 실전 가이드라인
        dr_tutorial.practical_guidelines()
        
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("🎉 차원 축소 학습이 완료되었습니다!")
    print("다음 주제: Week 6 - 모델 선택과 평가")
    print("=" * 80)

if __name__ == "__main__":
    main()