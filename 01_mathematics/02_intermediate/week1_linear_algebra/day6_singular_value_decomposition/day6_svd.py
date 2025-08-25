#!/usr/bin/env python3
"""
Day 6 실습: 특이값 분해 (SVD) 완전 구현
SVD의 수학적 원리부터 실제 응용까지 포괄적 실습
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.datasets import load_digits, fetch_20newsgroups, load_breast_cancer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from scipy.linalg import svd
from scipy.sparse.linalg import svds
from scipy.sparse import csr_matrix
from PIL import Image
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (14, 10)

class CustomSVD:
    """SVD 수동 구현 및 분석 클래스"""
    
    @staticmethod
    def svd_via_eigendecomp(A):
        """고유값 분해를 통한 SVD (교육 목적)"""
        m, n = A.shape
        
        if m >= n:
            # A^T A의 고유값 분해
            AtA = A.T @ A
            eigenvals, V = np.linalg.eigh(AtA)
            
            # 내림차순 정렬
            idx = np.argsort(eigenvals)[::-1]
            eigenvals = eigenvals[idx]
            V = V[:, idx]
            
            # 특이값 계산
            singular_values = np.sqrt(np.maximum(eigenvals, 0))
            
            # 좌특이벡터 계산
            r = np.sum(singular_values > 1e-12)
            U = np.zeros((m, r))
            
            for i in range(r):
                if singular_values[i] > 1e-12:
                    U[:, i] = A @ V[:, i] / singular_values[i]
            
            return U, singular_values[:r], V[:, :r].T
        
        else:
            # AA^T의 고유값 분해
            AAt = A @ A.T  
            eigenvals, U = np.linalg.eigh(AAt)
            
            # 내림차순 정렬
            idx = np.argsort(eigenvals)[::-1]
            eigenvals = eigenvals[idx]
            U = U[:, idx]
            
            # 특이값 계산
            singular_values = np.sqrt(np.maximum(eigenvals, 0))
            
            # 우특이벡터 계산
            r = np.sum(singular_values > 1e-12)
            V = np.zeros((r, n))
            
            for i in range(r):
                if singular_values[i] > 1e-12:
                    V[i, :] = (A.T @ U[:, i]) / singular_values[i]
            
            return U[:, :r], singular_values[:r], V
    
    @staticmethod
    def low_rank_approximation(U, s, Vt, k):
        """저계수 근사"""
        return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
    
    @staticmethod
    def reconstruction_error(A, A_k):
        """재구성 오차 계산"""
        return np.linalg.norm(A - A_k, 'fro')
    
    @staticmethod
    def compression_ratio(m, n, k):
        """압축률 계산"""
        original_size = m * n
        compressed_size = k * (m + n + 1)
        return compressed_size / original_size
    
    @staticmethod
    def pseudoinverse(U, s, Vt, threshold=1e-12):
        """Moore-Penrose 유사역행렬"""
        s_inv = np.zeros_like(s)
        s_inv[s > threshold] = 1.0 / s[s > threshold]
        return Vt.T @ np.diag(s_inv) @ U.T

def demonstrate_svd_basics():
    """SVD 기본 개념 시연"""
    print("=== SVD 기본 개념 ===\n")
    
    # 테스트 행렬 생성
    np.random.seed(42)
    m, n = 6, 4
    A = np.random.randn(m, n)
    
    print(f"테스트 행렬 A ({m}×{n}):")
    print(A)
    print(f"\n행렬의 계수: {np.linalg.matrix_rank(A)}")
    
    # NumPy SVD
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    
    print(f"\nSVD 결과:")
    print(f"U 크기: {U.shape}")
    print(f"특이값 개수: {len(s)}")
    print(f"Vt 크기: {Vt.shape}")
    print(f"특이값: {s}")
    
    # 수동 구현과 비교
    U_manual, s_manual, Vt_manual = CustomSVD.svd_via_eigendecomp(A)
    
    print(f"\n수동 구현 비교:")
    print(f"특이값 차이: {np.linalg.norm(s - s_manual):.2e}")
    
    # 재구성 검증
    A_reconstructed = U @ np.diag(s) @ Vt
    reconstruction_error = np.linalg.norm(A - A_reconstructed)
    
    print(f"재구성 오차: {reconstruction_error:.2e}")
    
    # 4개 기본 부공간 분석
    print(f"\n4개 기본 부공간:")
    r = len(s)
    
    print(f"계수: {r}")
    print(f"열공간 차원: {r}")
    print(f"행공간 차원: {r}")  
    print(f"영공간 차원: {n - r}")
    print(f"좌영공간 차원: {m - r}")
    
    # 특이벡터들의 직교성 확인
    print(f"\n직교성 확인:")
    U_orthogonality = np.linalg.norm(U.T @ U - np.eye(U.shape[1]))
    V_orthogonality = np.linalg.norm(Vt @ Vt.T - np.eye(Vt.shape[0]))
    
    print(f"U 직교성 오차: {U_orthogonality:.2e}")
    print(f"V 직교성 오차: {V_orthogonality:.2e}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 원본 행렬
    im1 = axes[0, 0].imshow(A, cmap='RdBu_r', aspect='auto')
    axes[0, 0].set_title('원본 행렬 A')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # U 행렬
    im2 = axes[0, 1].imshow(U, cmap='RdBu_r', aspect='auto')
    axes[0, 1].set_title('좌특이벡터 U')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # Vt 행렬
    im3 = axes[0, 2].imshow(Vt, cmap='RdBu_r', aspect='auto')
    axes[0, 2].set_title('우특이벡터 Vt')
    plt.colorbar(im3, ax=axes[0, 2])
    
    # 특이값 분포
    axes[1, 0].bar(range(len(s)), s)
    axes[1, 0].set_title('특이값 분포')
    axes[1, 0].set_xlabel('인덱스')
    axes[1, 0].set_ylabel('특이값')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 로그 스케일 특이값
    axes[1, 1].semilogy(range(len(s)), s, 'o-', linewidth=2, markersize=8)
    axes[1, 1].set_title('특이값 (로그 스케일)')
    axes[1, 1].set_xlabel('인덱스')
    axes[1, 1].set_ylabel('특이값 (log)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 재구성된 행렬
    im4 = axes[1, 2].imshow(A_reconstructed, cmap='RdBu_r', aspect='auto')
    axes[1, 2].set_title('재구성된 행렬')
    plt.colorbar(im4, ax=axes[1, 2])
    
    plt.tight_layout()
    plt.show()

def demonstrate_low_rank_approximation():
    """저계수 근사 시연"""
    print("\n=== 저계수 근사 ===\n")
    
    # 저계수 구조를 가진 행렬 생성
    np.random.seed(42)
    m, n, true_rank = 50, 40, 5
    
    # 진짜 저계수 행렬 + 노이즈
    U_true = np.random.randn(m, true_rank)  
    V_true = np.random.randn(true_rank, n)
    A_true = U_true @ V_true
    
    # 노이즈 추가
    noise_level = 0.1
    A = A_true + noise_level * np.random.randn(m, n)
    
    print(f"행렬 크기: {A.shape}")
    print(f"실제 계수: {true_rank}")
    print(f"노이즈 레벨: {noise_level}")
    
    # SVD 수행
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    
    print(f"\nSVD 특이값 (상위 10개): {s[:10]}")
    
    # 다양한 계수로 근사
    ranks = [1, 2, 3, 5, 8, 10, 15, 20]
    
    print(f"\n저계수 근사 분석:")
    print(f"{'Rank':<6} {'Error':<12} {'Rel Error':<12} {'Compression':<12}")
    print("-" * 50)
    
    original_norm = np.linalg.norm(A, 'fro')
    
    for k in ranks:
        if k <= min(m, n):
            A_k = CustomSVD.low_rank_approximation(U, s, Vt, k)
            error = CustomSVD.reconstruction_error(A, A_k)
            rel_error = error / original_norm
            compression = CustomSVD.compression_ratio(m, n, k)
            
            print(f"{k:<6} {error:<12.6f} {rel_error:<12.6f} {compression:<12.3f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # 원본과 근사들 시각화
    matrices_to_show = [
        ("원본", A),
        ("Rank 1", CustomSVD.low_rank_approximation(U, s, Vt, 1)),
        ("Rank 3", CustomSVD.low_rank_approximation(U, s, Vt, 3)),
        ("Rank 5", CustomSVD.low_rank_approximation(U, s, Vt, 5))
    ]
    
    vmin, vmax = A.min(), A.max()
    
    for i, (title, matrix) in enumerate(matrices_to_show):
        im = axes[0, i].imshow(matrix, cmap='RdBu_r', aspect='auto', vmin=vmin, vmax=vmax)
        axes[0, i].set_title(title)
        axes[0, i].axis('off')
        plt.colorbar(im, ax=axes[0, i])
    
    # 오차 분석
    errors = []
    compressions = []
    
    for k in range(1, min(m, n)):
        A_k = CustomSVD.low_rank_approximation(U, s, Vt, k)
        error = CustomSVD.reconstruction_error(A, A_k)
        errors.append(error)
        compressions.append(CustomSVD.compression_ratio(m, n, k))
    
    # 오차 vs 계수
    axes[1, 0].semilogy(range(1, len(errors)+1), errors, 'bo-', linewidth=2)
    axes[1, 0].axvline(x=true_rank, color='red', linestyle='--', alpha=0.7, label=f'True rank = {true_rank}')
    axes[1, 0].set_title('재구성 오차 vs 계수')
    axes[1, 0].set_xlabel('계수')
    axes[1, 0].set_ylabel('Frobenius 노름 오차')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 특이값 분포
    axes[1, 1].semilogy(range(len(s)), s, 'ro-', linewidth=2, markersize=6)
    axes[1, 1].axvline(x=true_rank-1, color='red', linestyle='--', alpha=0.7, label=f'True rank = {true_rank}')
    axes[1, 1].set_title('특이값 분포')
    axes[1, 1].set_xlabel('인덱스')
    axes[1, 1].set_ylabel('특이값')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 압축률 vs 오차
    axes[1, 2].loglog(compressions, errors, 'go-', linewidth=2)
    axes[1, 2].set_title('압축률 vs 오차')
    axes[1, 2].set_xlabel('압축률')
    axes[1, 2].set_ylabel('재구성 오차')
    axes[1, 2].grid(True, alpha=0.3)
    
    # 누적 에너지
    energy = np.cumsum(s**2) / np.sum(s**2)
    axes[1, 3].plot(range(len(energy)), energy, 'mo-', linewidth=2)
    axes[1, 3].axhline(y=0.9, color='red', linestyle='--', alpha=0.7, label='90% 에너지')
    axes[1, 3].axhline(y=0.95, color='blue', linestyle='--', alpha=0.7, label='95% 에너지')  
    axes[1, 3].set_title('누적 에너지')
    axes[1, 3].set_xlabel('특이값 인덱스')
    axes[1, 3].set_ylabel('누적 에너지 비율')
    axes[1, 3].legend()
    axes[1, 3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def image_compression_svd():
    """SVD를 이용한 이미지 압축"""
    print("\n=== SVD 이미지 압축 ===\n")
    
    # 샘플 이미지 생성
    np.random.seed(42)
    
    # 구조화된 이미지 패턴 생성
    size = 128
    x = np.linspace(-2, 2, size)
    y = np.linspace(-2, 2, size) 
    X, Y = np.meshgrid(x, y)
    
    # 복합 패턴
    image = (np.sin(2*np.pi*X) * np.cos(2*np.pi*Y) + 
             np.sin(4*np.pi*X*Y) + 
             np.exp(-(X**2 + Y**2)/2))
    
    # 정규화 [0, 1]
    image = (image - image.min()) / (image.max() - image.min())
    
    print(f"이미지 크기: {image.shape}")
    print(f"원본 데이터 크기: {image.nbytes} bytes")
    
    # SVD 적용
    U, s, Vt = np.linalg.svd(image, full_matrices=False)
    
    print(f"특이값 개수: {len(s)}")
    print(f"상위 10개 특이값: {s[:10]}")
    
    # 다양한 압축률로 테스트
    compression_ranks = [1, 5, 10, 20, 40, 60, 80, 100]
    
    print(f"\n압축 분석:")
    print(f"{'Rank':<6} {'압축률':<8} {'PSNR':<8} {'SSIM':<8}")
    print("-" * 40)
    
    compressed_images = []
    
    for rank in compression_ranks:
        if rank <= min(image.shape):
            # 압축된 이미지
            image_compressed = U[:, :rank] @ np.diag(s[:rank]) @ Vt[:rank, :]
            
            # 압축률
            compression_ratio = CustomSVD.compression_ratio(image.shape[0], image.shape[1], rank)
            
            # PSNR 계산
            mse = np.mean((image - image_compressed) ** 2)
            psnr = 20 * np.log10(1.0 / np.sqrt(mse)) if mse > 0 else float('inf')
            
            # 단순한 SSIM 근사 (구조적 유사도)
            ssim_approx = np.corrcoef(image.flatten(), image_compressed.flatten())[0, 1]
            
            print(f"{rank:<6} {compression_ratio:<8.3f} {psnr:<8.1f} {ssim_approx:<8.3f}")
            
            compressed_images.append((rank, image_compressed, compression_ratio, psnr))
    
    # 시각화
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.flatten()
    
    # 원본 이미지
    im0 = axes[0].imshow(image, cmap='gray')
    axes[0].set_title('원본 이미지')
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0])
    
    # 압축된 이미지들
    for i, (rank, img_comp, comp_ratio, psnr) in enumerate(compressed_images[:8]):
        im = axes[i+1].imshow(img_comp, cmap='gray')
        axes[i+1].set_title(f'Rank {rank}\n압축률: {comp_ratio:.2f}\nPSNR: {psnr:.1f}dB')
        axes[i+1].axis('off')
        plt.colorbar(im, ax=axes[i+1])
    
    plt.tight_layout()
    plt.show()
    
    # 성능 분석 그래프
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    ranks = [item[0] for item in compressed_images]
    ratios = [item[2] for item in compressed_images]
    psnrs = [item[3] for item in compressed_images]
    
    # 특이값 분포
    axes[0, 0].semilogy(range(len(s)), s, 'bo-', linewidth=2)
    axes[0, 0].set_title('특이값 분포')
    axes[0, 0].set_xlabel('인덱스')
    axes[0, 0].set_ylabel('특이값 (log scale)')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 압축률 vs PSNR
    axes[0, 1].plot(ratios, psnrs, 'ro-', linewidth=2, markersize=8)
    axes[0, 1].set_title('압축률 vs 품질 (PSNR)')
    axes[0, 1].set_xlabel('압축률')
    axes[0, 1].set_ylabel('PSNR (dB)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 계수 vs PSNR
    axes[1, 0].plot(ranks, psnrs, 'go-', linewidth=2, markersize=8)
    axes[1, 0].set_title('계수 vs 품질 (PSNR)')
    axes[1, 0].set_xlabel('계수')
    axes[1, 0].set_ylabel('PSNR (dB)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 누적 에너지
    cumulative_energy = np.cumsum(s**2) / np.sum(s**2)
    axes[1, 1].plot(range(len(cumulative_energy)), cumulative_energy, 'mo-', linewidth=2)
    axes[1, 1].axhline(y=0.9, color='red', linestyle='--', alpha=0.7, label='90% 에너지')
    axes[1, 1].axhline(y=0.95, color='blue', linestyle='--', alpha=0.7, label='95% 에너지')
    axes[1, 1].axhline(y=0.99, color='green', linestyle='--', alpha=0.7, label='99% 에너지')
    axes[1, 1].set_title('누적 에너지')
    axes[1, 1].set_xlabel('특이값 인덱스')
    axes[1, 1].set_ylabel('누적 에너지 비율')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def collaborative_filtering_demo():
    """협업 필터링 데모"""
    print("\n=== 협업 필터링 (추천 시스템) ===\n")
    
    # 가상의 사용자-영화 평점 행렬 생성
    np.random.seed(42)
    n_users, n_movies = 100, 50
    n_factors = 5  # 실제 잠재 인수 개수
    
    # 잠재 인수 행렬들 생성
    user_factors = np.random.randn(n_users, n_factors)
    movie_factors = np.random.randn(n_factors, n_movies)
    
    # 실제 평점 행렬 (1-5점)
    true_ratings = user_factors @ movie_factors
    true_ratings = 3 + 2 * np.tanh(true_ratings / 2)  # 1-5 범위로 스케일링
    
    # 관측된 평점 (80% 관측)
    observation_prob = 0.8
    observed_mask = np.random.random((n_users, n_movies)) < observation_prob
    
    # 관측된 평점만 유지, 나머지는 0
    observed_ratings = true_ratings * observed_mask
    
    print(f"사용자 수: {n_users}")
    print(f"영화 수: {n_movies}")
    print(f"실제 잠재 인수: {n_factors}")
    print(f"관측률: {observed_mask.mean():.1%}")
    print(f"평균 평점: {observed_ratings[observed_mask].mean():.2f}")
    
    # SVD 적용 (관측된 데이터에만)
    U, s, Vt = np.linalg.svd(observed_ratings, full_matrices=False)
    
    print(f"\nSVD 결과:")
    print(f"특이값 개수: {len(s)}")
    print(f"상위 10개 특이값: {s[:10]}")
    
    # 다양한 인수 개수로 근사
    factor_counts = [1, 3, 5, 10, 15, 20]
    
    print(f"\n추천 성능 분석:")
    print(f"{'인수개수':<8} {'관측오차':<12} {'예측오차':<12} {'RMSE':<8}")
    print("-" * 50)
    
    for k in factor_counts:
        if k <= min(n_users, n_movies):
            # k개 인수로 근사
            predicted_ratings = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
            
            # 관측된 데이터에 대한 오차
            observed_error = np.sqrt(np.mean((observed_ratings[observed_mask] - 
                                            predicted_ratings[observed_mask])**2))
            
            # 숨겨진 데이터에 대한 예측 성능
            hidden_mask = ~observed_mask
            if hidden_mask.sum() > 0:
                prediction_error = np.sqrt(np.mean((true_ratings[hidden_mask] - 
                                                  predicted_ratings[hidden_mask])**2))
            else:
                prediction_error = 0
            
            # 전체 RMSE
            rmse = np.sqrt(np.mean((true_ratings - predicted_ratings)**2))
            
            print(f"{k:<8} {observed_error:<12.4f} {prediction_error:<12.4f} {rmse:<8.4f}")
    
    # 최적 인수 개수 선택 (실제로는 교차검증 사용)
    best_k = 5
    best_prediction = U[:, :best_k] @ np.diag(s[:best_k]) @ Vt[:best_k, :]
    
    # 추천 예제
    user_id = 0
    print(f"\n사용자 {user_id}에 대한 추천:")
    
    user_ratings = observed_ratings[user_id]
    user_predictions = best_prediction[user_id]
    
    # 관측되지 않은 영화들 중 높은 예측 평점
    unobserved_movies = ~observed_mask[user_id]
    recommendations = np.argsort(user_predictions[unobserved_movies])[::-1][:5]
    unobserved_indices = np.where(unobserved_movies)[0]
    
    print("상위 5개 추천 영화:")
    for i, movie_idx in enumerate(recommendations):
        actual_movie_id = unobserved_indices[movie_idx]
        predicted_rating = user_predictions[actual_movie_id]
        true_rating = true_ratings[user_id, actual_movie_id]
        print(f"{i+1}. 영화 {actual_movie_id}: 예측평점 {predicted_rating:.2f}, 실제평점 {true_rating:.2f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 원본 평점 행렬 (일부)
    sample_size = min(20, n_users), min(20, n_movies)
    im1 = axes[0, 0].imshow(true_ratings[:sample_size[0], :sample_size[1]], 
                           cmap='YlOrRd', aspect='auto')
    axes[0, 0].set_title('실제 평점 행렬 (샘플)')
    axes[0, 0].set_xlabel('영화')
    axes[0, 0].set_ylabel('사용자')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 관측된 평점 행렬
    observed_sample = observed_ratings[:sample_size[0], :sample_size[1]]
    observed_sample[observed_sample == 0] = np.nan  # 관측되지 않은 것은 NaN
    
    im2 = axes[0, 1].imshow(observed_sample, cmap='YlOrRd', aspect='auto')
    axes[0, 1].set_title('관측된 평점 행렬 (샘플)')
    axes[0, 1].set_xlabel('영화')
    axes[0, 1].set_ylabel('사용자')
    plt.colorbar(im2, ax=axes[0, 1])
    
    # 예측된 평점 행렬
    im3 = axes[0, 2].imshow(best_prediction[:sample_size[0], :sample_size[1]], 
                           cmap='YlOrRd', aspect='auto')
    axes[0, 2].set_title(f'예측된 평점 행렬 ({best_k}개 인수)')
    axes[0, 2].set_xlabel('영화')
    axes[0, 2].set_ylabel('사용자')
    plt.colorbar(im3, ax=axes[0, 2])
    
    # 특이값 분포
    axes[1, 0].semilogy(range(len(s)), s, 'bo-', linewidth=2)
    axes[1, 0].axvline(x=n_factors-1, color='red', linestyle='--', alpha=0.7, 
                      label=f'실제 인수 = {n_factors}')
    axes[1, 0].set_title('특이값 분포')
    axes[1, 0].set_xlabel('인덱스')
    axes[1, 0].set_ylabel('특이값')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 인수 개수별 성능
    rmse_scores = []
    for k in range(1, min(n_users, n_movies, 21)):
        pred = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
        rmse = np.sqrt(np.mean((true_ratings - pred)**2))
        rmse_scores.append(rmse)
    
    axes[1, 1].plot(range(1, len(rmse_scores)+1), rmse_scores, 'ro-', linewidth=2)
    axes[1, 1].axvline(x=n_factors, color='red', linestyle='--', alpha=0.7, 
                      label=f'실제 인수 = {n_factors}')
    axes[1, 1].set_title('인수 개수 vs RMSE')
    axes[1, 1].set_xlabel('인수 개수')
    axes[1, 1].set_ylabel('RMSE')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # 사용자별 평점 분포
    axes[1, 2].hist(true_ratings.flatten(), bins=30, alpha=0.7, label='실제', density=True)
    axes[1, 2].hist(best_prediction.flatten(), bins=30, alpha=0.7, label='예측', density=True)
    axes[1, 2].set_title('평점 분포')
    axes[1, 2].set_xlabel('평점')
    axes[1, 2].set_ylabel('밀도')
    axes[1, 2].legend()
    
    plt.tight_layout()
    plt.show()

def text_analysis_lsa():
    """잠재 의미 분석 (LSA)"""
    print("\n=== 잠재 의미 분석 (LSA) ===\n")
    
    # 샘플 문서들 (주제별로 구성)
    documents = [
        # 기술 주제
        "computer programming software development algorithm",
        "machine learning artificial intelligence neural network",  
        "data science statistics python programming",
        "software engineering code development programming",
        "artificial intelligence deep learning computer vision",
        
        # 스포츠 주제
        "football soccer game team player match",
        "basketball player game score team sports",
        "tennis match player game sports tournament",
        "baseball game player team sports season",
        "sports team game player match competition",
        
        # 요리 주제
        "cooking recipe food kitchen ingredients dish",
        "baking bread cake flour sugar ingredients",
        "restaurant food menu chef cooking dinner",
        "recipe cooking ingredients food preparation meal",
        "kitchen cooking food recipe ingredients preparation"
    ]
    
    # 문서 레이블 (실제로는 알 수 없음)
    true_labels = ['tech'] * 5 + ['sports'] * 5 + ['cooking'] * 5
    
    print(f"문서 수: {len(documents)}")
    print(f"주제 수: {len(set(true_labels))}")
    
    # TF-IDF 벡터화
    vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
    tfidf_matrix = vectorizer.fit_transform(documents)
    feature_names = vectorizer.get_feature_names_out()
    
    print(f"TF-IDF 행렬 크기: {tfidf_matrix.shape}")
    print(f"단어 수: {len(feature_names)}")
    
    # Dense 행렬로 변환
    X = tfidf_matrix.toarray()
    
    # SVD 적용
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    
    print(f"\nSVD 결과:")
    print(f"문서 표현 (U): {U.shape}")
    print(f"특이값: {len(s)}")
    print(f"단어 표현 (Vt): {Vt.shape}")
    print(f"상위 10개 특이값: {s[:10]}")
    
    # 최적 차원 수 결정 (여기서는 3으로 설정)
    n_topics = 3
    
    # 저차원 표현
    doc_embedding = U[:, :n_topics] @ np.diag(s[:n_topics])
    word_embedding = Vt[:n_topics, :].T
    
    print(f"\n{n_topics}차원 의미 공간:")
    print(f"문서 임베딩: {doc_embedding.shape}")
    print(f"단어 임베딩: {word_embedding.shape}")
    
    # 주제별 키워드 분석
    print(f"\n주제별 상위 키워드:")
    for topic_idx in range(n_topics):
        topic_weights = Vt[topic_idx, :]
        top_word_indices = np.argsort(np.abs(topic_weights))[::-1][:10]
        
        print(f"\n주제 {topic_idx + 1}:")
        for word_idx in top_word_indices:
            word = feature_names[word_idx]
            weight = topic_weights[word_idx]
            print(f"  {word}: {weight:.3f}")
    
    # 문서 유사도 계산
    print(f"\n문서 유사도 (코사인 유사도):")
    
    # 원본 공간에서의 유사도
    from sklearn.metrics.pairwise import cosine_similarity
    similarity_original = cosine_similarity(X)
    
    # LSA 공간에서의 유사도
    similarity_lsa = cosine_similarity(doc_embedding)
    
    print("문서 0과 다른 문서들 간의 유사도:")
    print("원본 공간 vs LSA 공간")
    for i in range(1, min(len(documents), 6)):
        orig_sim = similarity_original[0, i]
        lsa_sim = similarity_lsa[0, i]
        label_same = true_labels[0] == true_labels[i]
        print(f"문서 {i}: {orig_sim:.3f} vs {lsa_sim:.3f} (같은주제: {label_same})")
    
    # 클러스터링 성능 비교
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    
    # 원본 공간에서 클러스터링
    kmeans_orig = KMeans(n_clusters=3, random_state=42)
    clusters_orig = kmeans_orig.fit_predict(X)
    
    # LSA 공간에서 클러스터링
    kmeans_lsa = KMeans(n_clusters=3, random_state=42)
    clusters_lsa = kmeans_lsa.fit_predict(doc_embedding)
    
    # 성능 평가
    ari_orig = adjusted_rand_score(true_labels, clusters_orig)
    ari_lsa = adjusted_rand_score(true_labels, clusters_lsa)
    
    print(f"\n클러스터링 성능 (ARI):")
    print(f"원본 공간: {ari_orig:.3f}")
    print(f"LSA 공간: {ari_lsa:.3f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # TF-IDF 행렬 히트맵
    im1 = axes[0, 0].imshow(X, cmap='YlOrRd', aspect='auto')
    axes[0, 0].set_title('TF-IDF 행렬')
    axes[0, 0].set_xlabel('단어')
    axes[0, 0].set_ylabel('문서')
    plt.colorbar(im1, ax=axes[0, 0])
    
    # 특이값 분포
    axes[0, 1].semilogy(range(len(s)), s, 'bo-', linewidth=2)
    axes[0, 1].axvline(x=n_topics-1, color='red', linestyle='--', alpha=0.7, 
                      label=f'선택된 주제수 = {n_topics}')
    axes[0, 1].set_title('특이값 분포')
    axes[0, 1].set_xlabel('인덱스')
    axes[0, 1].set_ylabel('특이값')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 문서 임베딩 2D 시각화
    colors = ['red', 'blue', 'green']
    for i, label in enumerate(['tech', 'sports', 'cooking']):
        mask = np.array(true_labels) == label
        axes[1, 0].scatter(doc_embedding[mask, 0], doc_embedding[mask, 1], 
                          c=colors[i], label=label, alpha=0.7, s=100)
    
    axes[1, 0].set_title('문서 임베딩 (LSA 공간)')
    axes[1, 0].set_xlabel('1st Latent Dimension')
    axes[1, 0].set_ylabel('2nd Latent Dimension')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 유사도 행렬 비교
    diff = axes[1, 1].imshow(similarity_lsa - similarity_original, 
                            cmap='RdBu_r', aspect='auto', vmin=-0.5, vmax=0.5)
    axes[1, 1].set_title('유사도 차이 (LSA - 원본)')
    axes[1, 1].set_xlabel('문서')
    axes[1, 1].set_ylabel('문서')
    plt.colorbar(diff, ax=axes[1, 1])
    
    plt.tight_layout()
    plt.show()

def demonstrate_pseudoinverse():
    """유사역행렬 (Moore-Penrose Pseudoinverse) 시연"""
    print("\n=== 유사역행렬 (Pseudoinverse) ===\n")
    
    # 다양한 케이스 테스트
    test_cases = [
        ("정방 가역 행렬", np.array([[2, 1], [1, 1]])),
        ("세로가 긴 행렬", np.array([[1, 2], [3, 4], [5, 6]])),
        ("가로가 긴 행렬", np.array([[1, 2, 3], [4, 5, 6]])),
        ("특이 행렬", np.array([[1, 2], [2, 4]]))
    ]
    
    for name, A in test_cases:
        print(f"\n{name} (크기: {A.shape}):")
        print(A)
        
        # SVD
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        
        # 유사역행렬 계산
        A_pinv_custom = CustomSVD.pseudoinverse(U, s, Vt)
        A_pinv_numpy = np.linalg.pinv(A)
        
        print(f"계수: {np.linalg.matrix_rank(A)}")
        print(f"특이값: {s}")
        
        # 유사역행렬 비교
        pinv_diff = np.linalg.norm(A_pinv_custom - A_pinv_numpy)
        print(f"유사역행렬 차이: {pinv_diff:.2e}")
        
        # Moore-Penrose 조건들 확인
        print("Moore-Penrose 조건 검증:")
        
        # 1. AA+A = A
        condition1 = np.linalg.norm(A @ A_pinv_custom @ A - A)
        print(f"  1. ||AA+A - A||: {condition1:.2e}")
        
        # 2. A+AA+ = A+
        condition2 = np.linalg.norm(A_pinv_custom @ A @ A_pinv_custom - A_pinv_custom)  
        print(f"  2. ||A+AA+ - A+||: {condition2:.2e}")
        
        # 3. (AA+)T = AA+
        AA_pinv = A @ A_pinv_custom
        condition3 = np.linalg.norm(AA_pinv.T - AA_pinv)
        print(f"  3. ||(AA+)T - AA+||: {condition3:.2e}")
        
        # 4. (A+A)T = A+A  
        A_pinv_A = A_pinv_custom @ A
        condition4 = np.linalg.norm(A_pinv_A.T - A_pinv_A)
        print(f"  4. ||(A+A)T - A+A||: {condition4:.2e}")
        
        # 최소제곱 해 (과결정 시스템인 경우)
        if A.shape[0] >= A.shape[1]:
            b = np.random.randn(A.shape[0])
            
            # 유사역행렬로 구한 해
            x_pinv = A_pinv_custom @ b
            
            # 정규방정식으로 구한 해 (가능한 경우)
            try:
                x_normal = np.linalg.solve(A.T @ A, A.T @ b)
                solution_diff = np.linalg.norm(x_pinv - x_normal)
                print(f"최소제곱해 차이: {solution_diff:.2e}")
            except:
                print("정규방정식 해법 불가능")
            
            # 잔차 확인
            residual = np.linalg.norm(A @ x_pinv - b)
            print(f"잔차: {residual:.6f}")

def main():
    """메인 실행 함수"""
    print("🔥 Day 6: 특이값 분해 (SVD) 완전 실습")
    print("=" * 70)
    
    # 기본 개념 시연
    demonstrate_svd_basics()
    
    # 저계수 근사
    demonstrate_low_rank_approximation()
    
    # 이미지 압축
    image_compression_svd()
    
    # 협업 필터링
    collaborative_filtering_demo()
    
    # 잠재 의미 분석
    text_analysis_lsa()
    
    # 유사역행렬
    demonstrate_pseudoinverse()
    
    print("\n" + "=" * 70)
    print("🎯 Day 6 실습 완료!")
    print("\n주요 학습 내용:")
    print("1. SVD의 수학적 정의와 기하학적 해석")
    print("2. 4개 기본 부공간과 직교 분해")
    print("3. 저계수 근사와 Eckart-Young 정리")
    print("4. 이미지 압축과 품질-압축률 트레이드오프")
    print("5. 추천시스템에서의 협업 필터링")
    print("6. 자연어처리에서의 잠재 의미 분석")
    print("7. Moore-Penrose 유사역행렬")
    print("8. 다양한 응용에서의 SVD 활용")
    
    print("\n💡 핵심 인사이트:")
    print("- SVD = 모든 행렬에 적용 가능한 최강 분해")
    print("- 특이값 = 데이터의 중요도를 나타내는 지표")
    print("- 저계수 근사 = 노이즈 제거 + 압축의 최적해")
    print("- 협업 필터링 = 잠재 인수로 사용자-아이템 관계 모델링")
    print("- LSA = 단어의 의미적 관계를 잠재 공간에서 포착")
    print("- 유사역행렬 = 일반화된 역행렬 (최소제곱해)")
    print("- SVD는 데이터 과학의 Swiss Army Knife!")

if __name__ == "__main__":
    main()