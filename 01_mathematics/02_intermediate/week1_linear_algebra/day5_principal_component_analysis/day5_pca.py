#!/usr/bin/env python3
"""
Day 5 실습: 주성분분석 (PCA) 완전 구현
PCA의 수학적 원리부터 실제 응용까지 포괄적 실습
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.decomposition import PCA, IncrementalPCA, KernelPCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import (make_blobs, load_digits, load_iris, 
                            fetch_lfw_people, make_classification)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.cluster import KMeans
import pandas as pd
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (14, 10)

class CustomPCA:
    """PCA 수동 구현 클래스"""
    
    def __init__(self, n_components=None, whiten=False):
        self.n_components = n_components
        self.whiten = whiten
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None
        
    def fit(self, X):
        """PCA 학습"""
        n_samples, n_features = X.shape
        
        # 데이터 중심화
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        # 공분산 행렬 vs SVD 방법 선택
        if n_samples < n_features:
            # n < p: SVD가 더 효율적
            U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
            self.explained_variance_ = (s ** 2) / (n_samples - 1)
            self.components_ = Vt
        else:
            # n >= p: 공분산 행렬 방법
            cov_matrix = np.cov(X_centered.T)
            eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
            
            # 내림차순 정렬
            idx = np.argsort(eigenvals)[::-1]
            eigenvals = eigenvals[idx]
            eigenvecs = eigenvecs[:, idx]
            
            self.explained_variance_ = eigenvals
            self.components_ = eigenvecs.T
        
        # 주성분 개수 결정
        if self.n_components is None:
            self.n_components = min(n_samples, n_features)
        
        # 상위 k개 성분 선택
        self.components_ = self.components_[:self.n_components]
        self.explained_variance_ = self.explained_variance_[:self.n_components]
        
        # 설명된 분산 비율
        total_var = np.sum(self.explained_variance_)
        if hasattr(self, 'total_variance_'):
            total_var = self.total_variance_
        else:
            # 전체 분산 계산 (모든 고유값의 합)
            if n_samples < n_features:
                total_var = np.sum((s ** 2) / (n_samples - 1))
            else:
                total_var = np.trace(cov_matrix)
        
        self.explained_variance_ratio_ = self.explained_variance_ / total_var
        
        return self
    
    def transform(self, X):
        """데이터 변환"""
        X_centered = X - self.mean_
        
        if self.whiten:
            # 화이트닝: 각 성분을 단위분산으로 스케일링
            return X_centered @ self.components_.T / np.sqrt(self.explained_variance_)
        else:
            return X_centered @ self.components_.T
    
    def fit_transform(self, X):
        """학습과 변환을 한 번에"""
        return self.fit(X).transform(X)
    
    def inverse_transform(self, X_transformed):
        """역변환 (재구성)"""
        if self.whiten:
            X_centered = X_transformed * np.sqrt(self.explained_variance_) @ self.components_
        else:
            X_centered = X_transformed @ self.components_
        
        return X_centered + self.mean_

def demonstrate_pca_basics():
    """PCA 기본 개념 시연"""
    print("=== PCA 기본 개념 ===\n")
    
    # 2D 상관 데이터 생성
    np.random.seed(42)
    n_samples = 300
    
    # 원본 독립 데이터
    data = np.random.randn(n_samples, 2)
    
    # 상관관계 만들기 (회전과 스케일링)
    angle = np.pi / 4  # 45도
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                        [np.sin(angle), np.cos(angle)]])
    scaling = np.array([[3, 0], [0, 1]])  # x 방향으로 3배 스케일링
    
    transform_matrix = rotation @ scaling
    data_correlated = data @ transform_matrix.T
    
    # PCA 적용
    pca_custom = CustomPCA(n_components=2)
    data_pca = pca_custom.fit_transform(data_correlated)
    
    # Scikit-learn PCA와 비교
    pca_sklearn = PCA(n_components=2)
    data_pca_sklearn = pca_sklearn.fit_transform(data_correlated)
    
    print(f"데이터 크기: {data_correlated.shape}")
    print(f"공분산 행렬:\n{np.cov(data_correlated.T)}")
    
    print(f"\n수동 구현 PCA:")
    print(f"설명된 분산: {pca_custom.explained_variance_}")
    print(f"설명된 분산 비율: {pca_custom.explained_variance_ratio_}")
    print(f"주성분:\n{pca_custom.components_}")
    
    print(f"\nScikit-learn PCA:")
    print(f"설명된 분산: {pca_sklearn.explained_variance_}")
    print(f"설명된 분산 비율: {pca_sklearn.explained_variance_ratio_}")
    print(f"주성분:\n{pca_sklearn.components_}")
    
    # 결과 비교
    variance_diff = np.linalg.norm(pca_custom.explained_variance_ - pca_sklearn.explained_variance_)
    print(f"\n분산 차이: {variance_diff:.2e}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 원본 데이터
    axes[0, 0].scatter(data_correlated[:, 0], data_correlated[:, 1], alpha=0.6)
    axes[0, 0].set_title('원본 데이터')
    axes[0, 0].set_aspect('equal')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 주성분 표시
    mean = pca_custom.mean_
    for i, (variance, component) in enumerate(zip(pca_custom.explained_variance_, 
                                                pca_custom.components_)):
        # 주성분 방향과 크기
        scale = np.sqrt(variance) * 3  # 시각화를 위해 3배
        
        axes[0, 0].arrow(mean[0], mean[1], 
                        component[0] * scale, component[1] * scale,
                        head_width=0.2, head_length=0.2, 
                        fc=f'C{i+1}', ec=f'C{i+1}', linewidth=3,
                        label=f'PC{i+1} (분산={variance:.2f})')
        
        # 반대 방향도 표시
        axes[0, 0].arrow(mean[0], mean[1], 
                        -component[0] * scale, -component[1] * scale,
                        head_width=0.2, head_length=0.2, 
                        fc=f'C{i+1}', ec=f'C{i+1}', linewidth=3, alpha=0.7)
    
    axes[0, 0].legend()
    
    # PCA 변환된 데이터
    axes[0, 1].scatter(data_pca[:, 0], data_pca[:, 1], alpha=0.6, color='orange')
    axes[0, 1].set_title('PCA 변환된 데이터')
    axes[0, 1].set_xlabel('첫 번째 주성분')
    axes[0, 1].set_ylabel('두 번째 주성분')
    axes[0, 1].set_aspect('equal')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 재구성된 데이터 (1개 주성분만 사용)
    pca_1d = CustomPCA(n_components=1)
    data_1d = pca_1d.fit_transform(data_correlated)
    data_reconstructed = pca_1d.inverse_transform(data_1d)
    
    axes[1, 0].scatter(data_correlated[:, 0], data_correlated[:, 1], 
                      alpha=0.6, label='원본', color='blue')
    axes[1, 0].scatter(data_reconstructed[:, 0], data_reconstructed[:, 1], 
                      alpha=0.6, label='재구성 (1D)', color='red', s=20)
    
    # 재구성 오차 선으로 연결
    for i in range(0, len(data_correlated), 10):  # 10개씩만 표시
        axes[1, 0].plot([data_correlated[i, 0], data_reconstructed[i, 0]],
                       [data_correlated[i, 1], data_reconstructed[i, 1]],
                       'g--', alpha=0.3, linewidth=0.5)
    
    axes[1, 0].set_title('데이터 재구성 (1개 주성분)')
    axes[1, 0].legend()
    axes[1, 0].set_aspect('equal')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 재구성 오차
    reconstruction_error = np.mean(np.sum((data_correlated - data_reconstructed)**2, axis=1))
    print(f"\n재구성 오차 (1개 주성분): {reconstruction_error:.4f}")
    
    # 분산 분포
    axes[1, 1].bar(range(1, len(pca_custom.explained_variance_ratio_)+1), 
                  pca_custom.explained_variance_ratio_, alpha=0.7)
    axes[1, 1].set_title('주성분별 설명된 분산 비율')
    axes[1, 1].set_xlabel('주성분')
    axes[1, 1].set_ylabel('분산 비율')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 누적 분산 표시
    cumulative = np.cumsum(pca_custom.explained_variance_ratio_)
    axes[1, 1].plot(range(1, len(cumulative)+1), cumulative, 'ro-', linewidth=2)
    for i, cum in enumerate(cumulative):
        axes[1, 1].text(i+1, cum+0.02, f'{cum:.3f}', ha='center')
    
    plt.tight_layout()
    plt.show()

def demonstrate_standardization_effect():
    """표준화가 PCA에 미치는 영향"""
    print("\n=== 표준화의 영향 ===\n")
    
    # 서로 다른 스케일의 데이터 생성
    np.random.seed(42)
    n_samples = 200
    
    # 첫 번째 특성: 작은 범위 (0-10)
    feature1 = np.random.normal(5, 2, n_samples)
    
    # 두 번째 특성: 큰 범위 (0-1000)
    feature2 = np.random.normal(500, 100, n_samples)
    
    # 세 번째 특성: 중간 범위, 첫 번째와 상관관계
    feature3 = feature1 * 2 + np.random.normal(0, 1, n_samples)
    
    data = np.column_stack([feature1, feature2, feature3])
    
    print(f"각 특성의 통계:")
    df = pd.DataFrame(data, columns=['Feature1', 'Feature2', 'Feature3'])
    print(df.describe())
    
    # 표준화 전 PCA
    pca_raw = PCA(n_components=3)
    pca_raw.fit(data)
    
    # 표준화 후 PCA
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    pca_scaled = PCA(n_components=3)
    pca_scaled.fit(data_scaled)
    
    print(f"\n표준화 전 PCA:")
    print(f"설명된 분산 비율: {pca_raw.explained_variance_ratio_}")
    print(f"첫 번째 주성분:\n{pca_raw.components_[0]}")
    
    print(f"\n표준화 후 PCA:")
    print(f"설명된 분산 비율: {pca_scaled.explained_variance_ratio_}")
    print(f"첫 번째 주성분:\n{pca_scaled.components_[0]}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 원본 데이터 분포
    axes[0, 0].hist(feature1, alpha=0.7, label='Feature1 (작은 스케일)', bins=20)
    axes[0, 0].hist(feature2, alpha=0.7, label='Feature2 (큰 스케일)', bins=20)
    axes[0, 0].set_title('원본 데이터 분포')
    axes[0, 0].legend()
    axes[0, 0].set_yscale('log')  # 로그 스케일로 표시
    
    # 표준화된 데이터 분포
    axes[0, 1].hist(data_scaled[:, 0], alpha=0.7, label='Feature1 (표준화)', bins=20)
    axes[0, 1].hist(data_scaled[:, 1], alpha=0.7, label='Feature2 (표준화)', bins=20)
    axes[0, 1].hist(data_scaled[:, 2], alpha=0.7, label='Feature3 (표준화)', bins=20)
    axes[0, 1].set_title('표준화된 데이터 분포')
    axes[0, 1].legend()
    
    # 설명된 분산 비교
    x = np.arange(3)
    width = 0.35
    
    axes[1, 0].bar(x - width/2, pca_raw.explained_variance_ratio_, 
                  width, label='표준화 전', alpha=0.7)
    axes[1, 0].bar(x + width/2, pca_scaled.explained_variance_ratio_, 
                  width, label='표준화 후', alpha=0.7)
    
    axes[1, 0].set_xlabel('주성분')
    axes[1, 0].set_ylabel('설명된 분산 비율')
    axes[1, 0].set_title('설명된 분산 비율 비교')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(['PC1', 'PC2', 'PC3'])
    axes[1, 0].legend()
    
    # 주성분 계수 비교
    components_df = pd.DataFrame({
        'Feature1_raw': pca_raw.components_[0],
        'Feature2_raw': pca_raw.components_[1],
        'Feature3_raw': pca_raw.components_[2],
        'Feature1_scaled': pca_scaled.components_[0],
        'Feature2_scaled': pca_scaled.components_[1],
        'Feature3_scaled': pca_scaled.components_[2]
    }, index=['Feature1', 'Feature2', 'Feature3'])
    
    # 히트맵
    im = axes[1, 1].imshow(components_df.T.values, cmap='RdBu_r', aspect='auto')
    axes[1, 1].set_xticks(range(3))
    axes[1, 1].set_xticklabels(['Feature1', 'Feature2', 'Feature3'])
    axes[1, 1].set_yticks(range(6))
    axes[1, 1].set_yticklabels(components_df.columns)
    axes[1, 1].set_title('주성분 계수 비교')
    
    # 값 표시
    for i in range(3):
        for j in range(6):
            text = axes[1, 1].text(i, j, f'{components_df.T.values[j, i]:.2f}',
                                  ha="center", va="center", color="black", fontweight='bold')
    
    plt.colorbar(im, ax=axes[1, 1])
    plt.tight_layout()
    plt.show()

def iris_pca_analysis():
    """아이리스 데이터셋 PCA 분석"""
    print("\n=== 아이리스 데이터셋 PCA 분석 ===\n")
    
    # 데이터 로드
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names
    
    print(f"데이터 크기: {X.shape}")
    print(f"특성 이름: {feature_names}")
    print(f"클래스: {target_names}")
    
    # 데이터 표준화
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # PCA 적용
    pca = PCA()
    X_pca = pca.fit_transform(X_scaled)
    
    print(f"\n설명된 분산 비율:")
    for i, ratio in enumerate(pca.explained_variance_ratio_):
        print(f"PC{i+1}: {ratio:.3f}")
    
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
    print(f"\n누적 분산:")
    for i, cum_var in enumerate(cumulative_variance):
        print(f"PC1-{i+1}: {cum_var:.3f}")
    
    # 95% 분산을 설명하는 성분 수
    n_components_95 = np.argmax(cumulative_variance >= 0.95) + 1
    print(f"\n95% 분산 설명에 필요한 성분 수: {n_components_95}")
    
    # 주성분 로딩 분석
    print(f"\n주성분 로딩 (상위 2개 성분):")
    loadings_df = pd.DataFrame(
        pca.components_[:2].T,
        columns=['PC1', 'PC2'],
        index=feature_names
    )
    print(loadings_df)
    
    # 시각화
    fig = plt.figure(figsize=(20, 12))
    
    # 1. 원본 데이터 페어플롯 스타일
    ax1 = plt.subplot(2, 4, 1)
    colors = ['red', 'blue', 'green']
    for i, target in enumerate(target_names):
        mask = y == i
        plt.scatter(X_scaled[mask, 0], X_scaled[mask, 1], 
                   c=colors[i], label=target, alpha=0.7)
    plt.xlabel('Sepal Length (scaled)')
    plt.ylabel('Sepal Width (scaled)')
    plt.title('원본 데이터 (처음 2개 특성)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. PCA 2D 시각화
    ax2 = plt.subplot(2, 4, 2)
    for i, target in enumerate(target_names):
        mask = y == i
        plt.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                   c=colors[i], label=target, alpha=0.7)
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} 분산)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} 분산)')
    plt.title('PCA 2D 시각화')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 3. PCA 3D 시각화  
    ax3 = plt.subplot(2, 4, 3, projection='3d')
    for i, target in enumerate(target_names):
        mask = y == i
        ax3.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2], 
                   c=colors[i], label=target, alpha=0.7)
    ax3.set_xlabel('PC1')
    ax3.set_ylabel('PC2')  
    ax3.set_zlabel('PC3')
    ax3.set_title('PCA 3D 시각화')
    ax3.legend()
    
    # 4. 스크리 플롯
    ax4 = plt.subplot(2, 4, 4)
    plt.plot(range(1, len(pca.explained_variance_ratio_)+1), 
             pca.explained_variance_ratio_, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('주성분')
    plt.ylabel('설명된 분산 비율')
    plt.title('스크리 플롯')
    plt.grid(True, alpha=0.3)
    
    # 누적 분산도 함께 표시
    ax4_twin = ax4.twinx()
    ax4_twin.plot(range(1, len(cumulative_variance)+1), 
                 cumulative_variance, 'ro-', alpha=0.7, linewidth=2)
    ax4_twin.set_ylabel('누적 분산', color='red')
    ax4_twin.axhline(y=0.95, color='red', linestyle='--', alpha=0.7)
    
    # 5. 로딩 플롯 (Biplot의 일부)
    ax5 = plt.subplot(2, 4, 5)
    for i, feature in enumerate(feature_names):
        plt.arrow(0, 0, pca.components_[0, i]*3, pca.components_[1, i]*3,
                 head_width=0.05, head_length=0.05, fc='red', ec='red')
        plt.text(pca.components_[0, i]*3.2, pca.components_[1, i]*3.2, 
                feature.replace(' ', '\n'), ha='center', va='center', fontsize=9)
    
    plt.xlim(-1, 1)
    plt.ylim(-1, 1)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title('특성 로딩 벡터')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='k', linewidth=0.5)
    plt.axvline(x=0, color='k', linewidth=0.5)
    
    # 6. 주성분별 기여도 히트맵
    ax6 = plt.subplot(2, 4, 6)
    loadings_abs = np.abs(pca.components_)
    im = plt.imshow(loadings_abs, cmap='Blues', aspect='auto')
    plt.yticks(range(len(pca.components_)), [f'PC{i+1}' for i in range(len(pca.components_))])
    plt.xticks(range(len(feature_names)), [name.split(' ')[0] + '\n' + name.split(' ')[1] 
                                          for name in feature_names], rotation=45)
    plt.title('주성분 로딩 크기')
    plt.colorbar(im, ax=ax6)
    
    # 7. 재구성 오차 분석
    ax7 = plt.subplot(2, 4, 7)
    reconstruction_errors = []
    
    for n_comp in range(1, X.shape[1]+1):
        pca_temp = PCA(n_components=n_comp)
        X_reduced = pca_temp.fit_transform(X_scaled)
        X_reconstructed = pca_temp.inverse_transform(X_reduced)
        error = np.mean(np.sum((X_scaled - X_reconstructed)**2, axis=1))
        reconstruction_errors.append(error)
    
    plt.plot(range(1, X.shape[1]+1), reconstruction_errors, 'go-', linewidth=2)
    plt.xlabel('주성분 수')
    plt.ylabel('평균 재구성 오차')
    plt.title('주성분 수 vs 재구성 오차')
    plt.grid(True, alpha=0.3)
    
    # 8. 각 클래스별 주성분 분포
    ax8 = plt.subplot(2, 4, 8)
    pc1_by_class = [X_pca[y==i, 0] for i in range(len(target_names))]
    
    plt.boxplot(pc1_by_class, labels=target_names)
    plt.ylabel('첫 번째 주성분 값')
    plt.title('클래스별 PC1 분포')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 분류 성능 비교
    print(f"\n분류 성능 비교 (KNN):")
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
    
    # 원본 데이터
    knn_original = KNeighborsClassifier(n_neighbors=3)
    knn_original.fit(X_train, y_train)
    y_pred_original = knn_original.predict(X_test)
    acc_original = accuracy_score(y_test, y_pred_original)
    
    # PCA 변환 데이터 (2개 성분)
    pca_2d = PCA(n_components=2)
    X_train_pca = pca_2d.fit_transform(X_train)
    X_test_pca = pca_2d.transform(X_test)
    
    knn_pca = KNeighborsClassifier(n_neighbors=3)
    knn_pca.fit(X_train_pca, y_train)
    y_pred_pca = knn_pca.predict(X_test_pca)
    acc_pca = accuracy_score(y_test, y_pred_pca)
    
    print(f"원본 데이터 (4D): {acc_original:.3f}")
    print(f"PCA 2D: {acc_pca:.3f}")
    print(f"차이: {acc_original - acc_pca:.3f}")

def face_recognition_pca():
    """얼굴 인식에서 PCA (Eigenfaces)"""
    print("\n=== 얼굴 인식: Eigenfaces ===\n")
    
    try:
        # Labeled Faces in the Wild 데이터 로드
        faces = fetch_lfw_people(min_faces_per_person=50, resize=0.4)
        X = faces.data
        y = faces.target
        target_names = faces.target_names
        n_samples, n_features = X.shape
        h, w = faces.images.shape[1:]
        
        print(f"데이터 크기: {X.shape}")
        print(f"이미지 크기: {h} x {w}")
        print(f"사람 수: {len(target_names)}")
        print(f"사람별 이미지 수: {np.bincount(y)}")
        
    except Exception as e:
        print(f"실제 얼굴 데이터를 가져올 수 없어 시뮬레이션 데이터를 사용합니다: {e}")
        
        # 시뮬레이션 얼굴 데이터 생성
        n_samples, h, w = 400, 50, 37  # LFW와 유사한 크기
        n_features = h * w
        n_people = 5
        
        # 각 사람마다 기본 얼굴 + 변형들
        np.random.seed(42)
        base_faces = []
        for i in range(n_people):
            # 기본 얼굴 패턴
            base = np.random.randn(h, w) * 0.3
            # 눈 영역
            base[15:25, 10:20] += 1
            base[15:25, 25:35] += 1
            # 코 영역
            base[25:35, 15:22] += 0.5
            # 입 영역
            base[35:40, 12:25] += 0.7
            base_faces.append(base)
        
        # 각 사람마다 여러 이미지 생성
        X = []
        y = []
        images_per_person = n_samples // n_people
        
        for person_id, base_face in enumerate(base_faces):
            for _ in range(images_per_person):
                # 기본 얼굴에 노이즈와 변형 추가
                variation = np.random.randn(h, w) * 0.1
                lighting = np.random.uniform(0.8, 1.2)
                face = (base_face + variation) * lighting
                
                X.append(face.flatten())
                y.append(person_id)
        
        X = np.array(X)
        y = np.array(y)
        target_names = [f'Person_{i}' for i in range(n_people)]
        images = X.reshape(-1, h, w)
        
        print(f"시뮬레이션 데이터 크기: {X.shape}")
        print(f"이미지 크기: {h} x {w}")
        print(f"사람 수: {len(target_names)}")
    
    # 데이터 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    # PCA 적용 (Eigenfaces)
    n_components = 50
    print(f"\nPCA 적용: {n_components}개 주성분")
    
    pca = PCA(n_components=n_components, whiten=True)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    print(f"설명된 분산: {np.sum(pca.explained_variance_ratio_):.1%}")
    
    # Eigenfaces 시각화
    eigenfaces = pca.components_.reshape(n_components, h, w)
    
    fig, axes = plt.subplots(4, 4, figsize=(15, 15))
    
    # 첫 번째 행: 원본 얼굴들
    axes[0, 0].text(0.5, 0.5, '원본\n얼굴들', ha='center', va='center', 
                   transform=axes[0, 0].transAxes, fontsize=12)
    axes[0, 0].axis('off')
    
    for i in range(3):
        if 'images' in locals():
            axes[0, i+1].imshow(images[i], cmap='gray')
        else:
            axes[0, i+1].imshow(faces.images[i], cmap='gray')
        axes[0, i+1].set_title(f'Face {i+1}')
        axes[0, i+1].axis('off')
    
    # 나머지: Eigenfaces
    axes[1, 0].text(0.5, 0.5, 'Eigenfaces\n(주성분)', ha='center', va='center',
                   transform=axes[1, 0].transAxes, fontsize=12)
    axes[1, 0].axis('off')
    
    eigenface_indices = [0, 1, 2, 4, 5, 6, 8, 9, 10]  # 처음 몇 개 eigenfaces
    
    for i, idx in enumerate(eigenface_indices):
        row = 1 + i // 3
        col = i % 3 + 1
        
        if row < 4:
            im = axes[row, col].imshow(eigenfaces[idx], cmap='RdBu_r')
            axes[row, col].set_title(f'Eigenface {idx+1}\n분산={pca.explained_variance_ratio_[idx]:.1%}')
            axes[row, col].axis('off')
    
    plt.suptitle('원본 얼굴과 Eigenfaces', fontsize=16)
    plt.tight_layout()
    plt.show()
    
    # 얼굴 재구성 시연
    print(f"\n얼굴 재구성 시연:")
    test_face_idx = 0
    original_face = X_test[test_face_idx].reshape(h, w)
    
    # 다양한 주성분 수로 재구성
    n_components_list = [5, 10, 20, 50]
    
    fig, axes = plt.subplots(1, len(n_components_list)+1, figsize=(15, 3))
    
    # 원본
    axes[0].imshow(original_face, cmap='gray')
    axes[0].set_title('원본')
    axes[0].axis('off')
    
    for i, n_comp in enumerate(n_components_list):
        pca_temp = PCA(n_components=n_comp)
        pca_temp.fit(X_train)
        
        face_pca = pca_temp.transform(X_test[test_face_idx:test_face_idx+1])
        face_reconstructed = pca_temp.inverse_transform(face_pca)
        
        axes[i+1].imshow(face_reconstructed.reshape(h, w), cmap='gray')
        axes[i+1].set_title(f'{n_comp}개 성분\n({pca_temp.explained_variance_ratio_.sum():.1%})')
        axes[i+1].axis('off')
    
    plt.suptitle('주성분 수에 따른 얼굴 재구성', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    # 인식 성능 평가
    print(f"\n얼굴 인식 성능:")
    
    # KNN 분류기
    from sklearn.metrics import classification_report
    
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_pca, y_train)
    y_pred = knn.predict(X_test_pca)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"정확도: {accuracy:.3f}")
    
    print(f"\n클래스별 성능:")
    print(classification_report(y_test, y_pred, target_names=target_names))

def image_compression_pca():
    """PCA를 이용한 이미지 압축"""
    print("\n=== PCA 이미지 압축 ===\n")
    
    # 샘플 이미지 생성 (또는 로드)
    np.random.seed(42)
    
    # 인공 이미지 생성 (그라디언트 + 패턴)
    h, w = 100, 100
    x = np.linspace(0, 10, w)
    y = np.linspace(0, 10, h)
    X, Y = np.meshgrid(x, y)
    
    # 복합 패턴
    image = (np.sin(X) * np.cos(Y) + 
             np.sin(X*2) * np.cos(Y*2) * 0.5 +
             np.sin(X*0.5) * np.cos(Y*0.5) * 2)
    
    # 노이즈 추가
    image += np.random.normal(0, 0.1, image.shape)
    
    # 정규화
    image = (image - image.min()) / (image.max() - image.min())
    
    print(f"원본 이미지 크기: {image.shape}")
    print(f"원본 이미지 크기 (bytes): {image.nbytes}")
    
    # 이미지를 행별로 나누어 PCA 적용
    # 각 행을 하나의 샘플로 취급
    X_image = image  # h x w 행렬
    
    # PCA 적용
    pca = PCA()
    pca.fit(X_image)
    
    # 다양한 압축률로 테스트
    compression_ratios = [0.1, 0.2, 0.5, 0.8, 0.9, 1.0]
    
    print(f"\n압축 결과:")
    print(f"{'압축률':<8} {'성분수':<8} {'분산보존':<12} {'PSNR':<8} {'압축크기':<12}")
    print("-" * 60)
    
    compressed_images = []
    
    for ratio in compression_ratios:
        n_components = max(1, int(ratio * min(X_image.shape)))
        
        # 압축
        pca_comp = PCA(n_components=n_components)
        X_compressed = pca_comp.fit_transform(X_image)
        X_reconstructed = pca_comp.inverse_transform(X_compressed)
        
        # 품질 평가 (PSNR)
        mse = np.mean((image - X_reconstructed) ** 2)
        psnr = 20 * np.log10(1.0 / np.sqrt(mse)) if mse > 0 else float('inf')
        
        # 압축된 크기 추정
        compressed_size = (n_components * (X_image.shape[0] + X_image.shape[1] + 1)) * 8  # bytes
        
        variance_preserved = pca_comp.explained_variance_ratio_.sum()
        
        print(f"{ratio:<8.1f} {n_components:<8} {variance_preserved:<12.3f} {psnr:<8.1f} {compressed_size:<12}")
        
        compressed_images.append((ratio, X_reconstructed, psnr, compressed_size))
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    # 원본 이미지
    im0 = axes[0].imshow(image, cmap='viridis')
    axes[0].set_title(f'원본 이미지\n크기: {image.nbytes} bytes')
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0])
    
    # 압축된 이미지들
    for i, (ratio, img_compressed, psnr, size) in enumerate(compressed_images[:5]):
        im = axes[i+1].imshow(img_compressed, cmap='viridis')
        axes[i+1].set_title(f'압축률: {ratio:.1f}\nPSNR: {psnr:.1f}dB\n크기: {size} bytes')
        axes[i+1].axis('off')
        plt.colorbar(im, ax=axes[i+1])
    
    plt.tight_layout()
    plt.show()
    
    # 압축률 vs 품질 그래프
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    ratios = [item[0] for item in compressed_images]
    psnrs = [item[2] for item in compressed_images]
    sizes = [item[3] for item in compressed_images]
    
    # PSNR vs 압축률
    ax1.plot(ratios, psnrs, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('압축률 (주성분 비율)')
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_title('압축률 vs 품질')
    ax1.grid(True, alpha=0.3)
    
    # 크기 vs 품질
    ax2.plot(sizes, psnrs, 'ro-', linewidth=2, markersize=8)
    ax2.set_xlabel('압축된 크기 (bytes)')
    ax2.set_ylabel('PSNR (dB)')
    ax2.set_title('압축된 크기 vs 품질')
    ax2.grid(True, alpha=0.3)
    
    # 원본 크기 표시
    ax2.axvline(x=image.nbytes, color='green', linestyle='--', alpha=0.7, label='원본 크기')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()
    
    # 주성분 분석
    print(f"\n주성분 분석:")
    n_top_components = 5
    
    fig, axes = plt.subplots(1, n_top_components, figsize=(20, 4))
    
    for i in range(n_top_components):
        component = pca.components_[i].reshape(h, w)
        
        im = axes[i].imshow(component, cmap='RdBu_r')
        axes[i].set_title(f'PC {i+1}\n분산: {pca.explained_variance_ratio_[i]:.3f}')
        axes[i].axis('off')
        plt.colorbar(im, ax=axes[i])
    
    plt.suptitle('상위 주성분들', fontsize=16)
    plt.tight_layout()
    plt.show()

def kernel_pca_demo():
    """커널 PCA 데모"""
    print("\n=== 커널 PCA ===\n")
    
    # 비선형 데이터 생성 (스위스 롤)
    from sklearn.datasets import make_swiss_roll
    
    n_samples = 1000
    X, color = make_swiss_roll(n_samples=n_samples, noise=0.1, random_state=42)
    
    # 2D로만 분석하기 위해 x, z 좌표만 사용
    X_2d = X[:, [0, 2]]
    
    print(f"데이터 크기: {X_2d.shape}")
    
    # 다양한 PCA 방법 비교
    methods = {
        'Linear PCA': PCA(n_components=2),
        'Kernel PCA (RBF)': KernelPCA(n_components=2, kernel='rbf', gamma=0.01),
        'Kernel PCA (Poly)': KernelPCA(n_components=2, kernel='poly', degree=3),
        'Kernel PCA (Cosine)': KernelPCA(n_components=2, kernel='cosine')
    }
    
    # 결과 저장
    results = {}
    
    for name, model in methods.items():
        print(f"{name} 적용 중...")
        X_transformed = model.fit_transform(X_2d)
        results[name] = X_transformed
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 원본 데이터
    scatter = axes[0, 0].scatter(X_2d[:, 0], X_2d[:, 1], c=color, cmap='viridis', alpha=0.7)
    axes[0, 0].set_title('원본 데이터 (2D)')
    axes[0, 0].set_xlabel('X')
    axes[0, 0].set_ylabel('Z')
    plt.colorbar(scatter, ax=axes[0, 0])
    
    # 3D 원본 데이터
    ax_3d = fig.add_subplot(2, 3, 2, projection='3d')
    scatter_3d = ax_3d.scatter(X[:, 0], X[:, 1], X[:, 2], c=color, cmap='viridis', alpha=0.7)
    ax_3d.set_title('원본 3D 스위스 롤')
    ax_3d.set_xlabel('X')
    ax_3d.set_ylabel('Y')
    ax_3d.set_zlabel('Z')
    
    # 각 방법의 결과
    plot_positions = [(0, 2), (1, 0), (1, 1), (1, 2)]
    
    for i, (name, X_result) in enumerate(results.items()):
        row, col = plot_positions[i]
        
        scatter = axes[row, col].scatter(X_result[:, 0], X_result[:, 1], 
                                       c=color, cmap='viridis', alpha=0.7)
        axes[row, col].set_title(name)
        axes[row, col].set_xlabel('First Component')
        axes[row, col].set_ylabel('Second Component')
        
        if i == 0:  # Linear PCA만 colorbar 추가
            plt.colorbar(scatter, ax=axes[row, col])
    
    plt.tight_layout()
    plt.show()
    
    # 성능 비교 (매니폴드 품질 평가)
    print(f"\n각 방법의 특성:")
    
    for name, X_result in results.items():
        # 분산 계산
        var_pc1 = np.var(X_result[:, 0])
        var_pc2 = np.var(X_result[:, 1])
        
        # 색상(원본 위치)과의 상관관계
        corr_pc1 = np.corrcoef(X_result[:, 0], color)[0, 1]
        corr_pc2 = np.corrcoef(X_result[:, 1], color)[0, 1]
        
        print(f"{name}:")
        print(f"  PC1 분산: {var_pc1:.3f}, 색상 상관관계: {corr_pc1:.3f}")
        print(f"  PC2 분산: {var_pc2:.3f}, 색상 상관관계: {corr_pc2:.3f}")

def main():
    """메인 실행 함수"""
    print("🎯 Day 5: 주성분분석 (PCA) 완전 실습")
    print("=" * 70)
    
    # 기본 개념 시연
    demonstrate_pca_basics()
    
    # 표준화의 영향
    demonstrate_standardization_effect()
    
    # 아이리스 데이터 분석
    iris_pca_analysis()
    
    # 얼굴 인식 (Eigenfaces)
    face_recognition_pca()
    
    # 이미지 압축
    image_compression_pca()
    
    # 커널 PCA
    kernel_pca_demo()
    
    print("\n" + "=" * 70)
    print("🎯 Day 5 실습 완료!")
    print("\n주요 학습 내용:")
    print("1. PCA의 수학적 원리와 기하학적 해석")
    print("2. 공분산 행렬 vs SVD 기반 구현")
    print("3. 표준화가 PCA에 미치는 영향")
    print("4. 차원 선택과 품질 평가")
    print("5. Eigenfaces를 통한 얼굴 인식")
    print("6. 이미지 압축과 품질 트레이드오프")
    print("7. 커널 PCA와 비선형 차원축소")
    print("8. 실제 데이터에서의 PCA 활용")
    
    print("\n💡 핵심 인사이트:")
    print("- PCA = 데이터 분산을 최대화하는 직교 방향들")
    print("- 고유값 = 각 주성분 방향의 중요도 (분산)")
    print("- 표준화 = 스케일이 다른 특성들의 공정한 비교")
    print("- 차원축소 = 정보 손실 vs 계산 효율성의 트레이드오프")
    print("- Eigenfaces = PCA의 대표적인 성공 사례")
    print("- 커널 PCA = 비선형 구조를 포착하는 확장")
    print("- 해석 가능성 vs 성능의 균형이 중요")

if __name__ == "__main__":
    main()