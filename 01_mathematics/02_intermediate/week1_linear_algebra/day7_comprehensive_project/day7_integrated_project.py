#!/usr/bin/env python3
"""
Day 7 종합 프로젝트: Week 1 선형대수 통합 프로젝트
모든 학습 개념들을 활용한 4개의 통합 시스템 구축:
1. 얼굴 인식 시스템 (Eigenfaces)
2. 영화 추천 알고리즘  
3. 문서 분류 시스템 (LSA)
4. 이미지 압축 시스템
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from sklearn.datasets import fetch_lfw_people, load_digits, fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from scipy.linalg import svd
from scipy.sparse.linalg import svds
import pandas as pd
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (16, 10)

class LinearAlgebraToolkit:
    """Week 1에서 학습한 모든 선형대수 도구들"""
    
    @staticmethod
    def matrix_rank_analysis(A, name="Matrix"):
        """행렬 계수 분석"""
        print(f"\n=== {name} 분석 ===")
        print(f"크기: {A.shape}")
        print(f"계수: {np.linalg.matrix_rank(A)}")
        print(f"조건수: {np.linalg.cond(A):.2e}")
        return np.linalg.matrix_rank(A)
    
    @staticmethod 
    def eigenvalue_analysis(A):
        """고유값 분석"""
        if A.shape[0] == A.shape[1]:  # 정방행렬만
            eigenvals = np.linalg.eigvals(A)
            print(f"고유값 개수: {len(eigenvals)}")
            print(f"최대/최소 고유값: {np.max(eigenvals.real):.3f} / {np.min(eigenvals.real):.3f}")
            return eigenvals
        return None
    
    @staticmethod
    def svd_analysis(A, k=None):
        """SVD 분석 및 저계수 근사"""
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        
        print(f"특이값 개수: {len(s)}")
        print(f"상위 5개 특이값: {s[:5]}")
        
        if k:
            # k-계수 근사
            A_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
            error = np.linalg.norm(A - A_k, 'fro')
            compression_ratio = k * (A.shape[0] + A.shape[1]) / (A.shape[0] * A.shape[1])
            
            print(f"{k}-계수 근사 오차: {error:.6f}")
            print(f"압축률: {compression_ratio:.3f}")
            
            return U, s, Vt, A_k
        
        return U, s, Vt
    
    @staticmethod
    def pca_analysis(X, n_components=None, visualize=True):
        """PCA 분석"""
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X_scaled)
        
        print(f"원본 차원: {X.shape[1]}")
        print(f"PCA 차원: {X_pca.shape[1]}")
        print(f"설명된 분산: {pca.explained_variance_ratio_.sum():.1%}")
        
        return pca, X_pca, scaler

class FaceRecognitionSystem:
    """얼굴 인식 시스템 (Eigenfaces + 분류)"""
    
    def __init__(self, n_components=50):
        self.n_components = n_components
        self.pca = None
        self.scaler = None
        self.classifier = None
        self.eigenfaces = None
        
    def load_data(self):
        """데이터 로드 및 전처리"""
        print("=== 얼굴 인식 시스템 ===\n")
        
        try:
            # 실제 얼굴 데이터 시도
            faces = fetch_lfw_people(min_faces_per_person=50, resize=0.4)
            X = faces.data
            y = faces.target
            target_names = faces.target_names
            h, w = faces.images.shape[1:]
            
            print(f"실제 LFW 데이터 로드 성공")
            
        except:
            print("실제 데이터 로드 실패, 시뮬레이션 데이터 생성")
            
            # 시뮬레이션 얼굴 데이터
            n_people, n_images_per_person = 5, 20
            h, w = 62, 47
            
            np.random.seed(42)
            X = []
            y = []
            
            # 각 사람마다 특징적인 얼굴 패턴 생성
            for person_id in range(n_people):
                # 기본 얼굴 템플릿
                base_face = self._generate_face_template(h, w, person_id)
                
                for _ in range(n_images_per_person):
                    # 변형 추가 (조명, 표정, 각도 등)
                    face = self._add_face_variations(base_face, h, w)
                    X.append(face.flatten())
                    y.append(person_id)
            
            X = np.array(X)
            y = np.array(y)  
            target_names = [f'Person_{i}' for i in range(n_people)]
        
        self.X = X
        self.y = y
        self.target_names = target_names
        self.image_shape = (h, w)
        
        print(f"데이터 크기: {X.shape}")
        print(f"이미지 크기: {h} x {w}")
        print(f"사람 수: {len(target_names)}")
        print(f"사람별 이미지 수: {np.bincount(y)}")
        
        return self
    
    def _generate_face_template(self, h, w, person_id):
        """개인별 얼굴 템플릿 생성"""
        face = np.random.randn(h, w) * 0.1
        
        # 개인별 특징 추가
        # 눈 영역
        eye_y, eye_w = 15 + person_id, 8
        face[eye_y:eye_y+5, 12:12+eye_w] += 0.8 + person_id * 0.1
        face[eye_y:eye_y+5, 27:27+eye_w] += 0.8 + person_id * 0.1
        
        # 코 영역 (개인별 다르게)
        nose_y = 25 + person_id
        face[nose_y:nose_y+8, 18:25] += 0.5 + person_id * 0.05
        
        # 입 영역
        mouth_y = 35 + person_id
        face[mouth_y:mouth_y+4, 15:28] += 0.6 + person_id * 0.08
        
        return face
    
    def _add_face_variations(self, base_face, h, w):
        """얼굴 변형 추가 (조명, 노이즈 등)"""
        face = base_face.copy()
        
        # 조명 변화
        lighting = np.random.uniform(0.7, 1.3)
        face *= lighting
        
        # 그림자 효과
        shadow = np.random.uniform(0.8, 1.0, (h, w))
        face *= shadow
        
        # 가우시안 노이즈
        noise = np.random.normal(0, 0.05, (h, w))
        face += noise
        
        # 약간의 기하학적 변형 (시뮬레이션)
        shift_x, shift_y = np.random.randint(-2, 3), np.random.randint(-2, 3)
        if shift_x != 0 or shift_y != 0:
            face = np.roll(face, (shift_y, shift_x), axis=(0, 1))
        
        return face
    
    def train(self, test_size=0.25):
        """시스템 훈련"""
        print(f"\n시스템 훈련 시작...")
        
        # 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=42, stratify=self.y
        )
        
        print(f"훈련 데이터: {X_train.shape}")
        print(f"테스트 데이터: {X_test.shape}")
        
        # 1단계: PCA (Eigenfaces)
        print(f"\n1단계: PCA 적용 (n_components={self.n_components})")
        
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.pca = PCA(n_components=self.n_components)
        X_train_pca = self.pca.fit_transform(X_train_scaled)
        X_test_pca = self.pca.transform(X_test_scaled)
        
        # Eigenfaces 저장
        self.eigenfaces = self.pca.components_.reshape(
            self.n_components, self.image_shape[0], self.image_shape[1]
        )
        
        print(f"설명된 분산: {self.pca.explained_variance_ratio_.sum():.1%}")
        print(f"차원 축소: {X_train.shape[1]} → {X_train_pca.shape[1]}")
        
        # 2단계: 분류기 훈련 및 성능 비교
        print(f"\n2단계: 분류기 훈련")
        
        classifiers = {
            'KNN': KNeighborsClassifier(n_neighbors=3),
            'SVM': SVC(kernel='linear', random_state=42),
            'SVM_RBF': SVC(kernel='rbf', random_state=42)
        }
        
        results = {}
        
        for name, clf in classifiers.items():
            # 훈련
            clf.fit(X_train_pca, y_train)
            
            # 예측
            y_pred = clf.predict(X_test_pca)
            accuracy = accuracy_score(y_test, y_pred)
            
            results[name] = {
                'classifier': clf,
                'accuracy': accuracy,
                'predictions': y_pred
            }
            
            print(f"{name} 정확도: {accuracy:.3f}")
        
        # 최고 성능 분류기 선택
        best_method = max(results.keys(), key=lambda k: results[k]['accuracy'])
        self.classifier = results[best_method]['classifier']
        
        print(f"\n최고 성능: {best_method} ({results[best_method]['accuracy']:.3f})")
        
        # 결과 저장
        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test
        self.X_train_pca, self.X_test_pca = X_train_pca, X_test_pca
        self.best_predictions = results[best_method]['predictions']
        self.all_results = results
        
        return self
    
    def visualize_results(self):
        """결과 시각화"""
        print(f"\n결과 시각화...")
        
        fig = plt.figure(figsize=(20, 15))
        
        # 1. 원본 얼굴 샘플들
        for i in range(min(6, len(self.target_names))):
            plt.subplot(4, 6, i+1)
            
            # 각 사람의 첫 번째 이미지
            person_indices = np.where(self.y == i)[0]
            if len(person_indices) > 0:
                face = self.X[person_indices[0]].reshape(self.image_shape)
                plt.imshow(face, cmap='gray')
                plt.title(f'{self.target_names[i]}')
                plt.axis('off')
        
        # 2. 주요 Eigenfaces
        for i in range(min(6, self.n_components)):
            plt.subplot(4, 6, 7+i)
            plt.imshow(self.eigenfaces[i], cmap='RdBu_r')
            plt.title(f'Eigenface {i+1}')
            plt.axis('off')
        
        # 3. 고유값 분포
        plt.subplot(4, 2, 5)
        plt.plot(self.pca.explained_variance_ratio_[:20], 'bo-', linewidth=2)
        plt.title('설명된 분산 비율')
        plt.xlabel('주성분')
        plt.ylabel('분산 비율')
        plt.grid(True, alpha=0.3)
        
        # 4. 누적 분산
        plt.subplot(4, 2, 6)
        cumulative = np.cumsum(self.pca.explained_variance_ratio_)
        plt.plot(cumulative, 'ro-', linewidth=2)
        plt.axhline(y=0.9, color='green', linestyle='--', alpha=0.7, label='90%')
        plt.axhline(y=0.95, color='blue', linestyle='--', alpha=0.7, label='95%')
        plt.title('누적 설명된 분산')
        plt.xlabel('주성분')
        plt.ylabel('누적 분산')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 5. PCA 공간에서의 데이터 분포 (2D)
        plt.subplot(4, 2, 7)
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.target_names)))
        
        for i, name in enumerate(self.target_names):
            mask = self.y_test == i
            if mask.sum() > 0:
                plt.scatter(self.X_test_pca[mask, 0], self.X_test_pca[mask, 1], 
                           c=[colors[i]], label=name, alpha=0.7)
        
        plt.title('PCA 공간 (처음 2개 성분)')
        plt.xlabel('First Principal Component')
        plt.ylabel('Second Principal Component')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        # 6. 혼동 행렬
        plt.subplot(4, 2, 8)
        cm = confusion_matrix(self.y_test, self.best_predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=[name[:8] for name in self.target_names],
                   yticklabels=[name[:8] for name in self.target_names])
        plt.title('혼동 행렬')
        plt.xlabel('예측')
        plt.ylabel('실제')
        
        plt.tight_layout()
        plt.show()
        
        # 자세한 성능 리포트
        print(f"\n상세 성능 분석:")
        print(classification_report(self.y_test, self.best_predictions, 
                                  target_names=self.target_names))

class MovieRecommendationSystem:
    """영화 추천 시스템 (SVD 기반 협업 필터링)"""
    
    def __init__(self, n_factors=10):
        self.n_factors = n_factors
        self.U = None
        self.s = None
        self.Vt = None
        self.user_means = None
        self.movie_means = None
        
    def generate_data(self, n_users=200, n_movies=100, n_true_factors=8):
        """시뮬레이션 영화 평점 데이터 생성"""
        print("=== 영화 추천 시스템 ===\n")
        print(f"시뮬레이션 데이터 생성...")
        
        np.random.seed(42)
        
        # 실제 사용자-영화 잠재 인수들
        true_user_factors = np.random.randn(n_users, n_true_factors)
        true_movie_factors = np.random.randn(n_true_factors, n_movies)
        
        # 기본 평점 패턴 생성
        base_ratings = true_user_factors @ true_movie_factors
        
        # 개인별 평점 편향 추가
        user_bias = np.random.normal(0, 0.5, n_users)
        movie_bias = np.random.normal(0, 0.3, n_movies)
        global_mean = 3.5
        
        # 최종 평점 (1-5 범위)
        ratings = global_mean + user_bias[:, None] + movie_bias[None, :] + base_ratings
        ratings = np.clip(ratings, 1, 5)
        
        # 관측 마스크 (70% 관측)
        self.observation_rate = 0.7
        observed_mask = np.random.random((n_users, n_movies)) < self.observation_rate
        
        # 관측된 평점만 유지
        observed_ratings = np.where(observed_mask, ratings, 0)
        
        self.n_users, self.n_movies = n_users, n_movies
        self.true_ratings = ratings
        self.observed_ratings = observed_ratings
        self.observed_mask = observed_mask
        self.n_true_factors = n_true_factors
        
        print(f"사용자 수: {n_users}")
        print(f"영화 수: {n_movies}")  
        print(f"실제 잠재 인수: {n_true_factors}")
        print(f"관측률: {self.observation_rate:.1%}")
        print(f"전체 평점 수: {observed_mask.sum()}")
        print(f"평균 평점: {observed_ratings[observed_mask].mean():.2f}")
        
        return self
    
    def train(self):
        """SVD를 이용한 모델 훈련"""
        print(f"\nSVD 기반 모델 훈련...")
        
        # 중심화 (사용자별 평점 편향 제거)
        self.user_means = np.array([
            self.observed_ratings[i, self.observed_mask[i]].mean() 
            if self.observed_mask[i].sum() > 0 else 0
            for i in range(self.n_users)
        ])
        
        self.movie_means = np.array([
            self.observed_ratings[self.observed_mask[:, j], j].mean()
            if self.observed_mask[:, j].sum() > 0 else 0  
            for j in range(self.n_movies)
        ])
        
        # 중심화된 평점 행렬
        centered_ratings = self.observed_ratings.copy()
        for i in range(self.n_users):
            for j in range(self.n_movies):
                if self.observed_mask[i, j]:
                    centered_ratings[i, j] -= (self.user_means[i] + self.movie_means[j]) / 2
        
        # SVD 적용
        self.U, self.s, self.Vt = np.linalg.svd(centered_ratings, full_matrices=False)
        
        print(f"특이값 개수: {len(self.s)}")
        print(f"상위 10개 특이값: {self.s[:10]}")
        
        # 다양한 인수 개수로 성능 테스트
        factor_counts = [1, 3, 5, 8, 10, 15, 20, 25]
        
        print(f"\n인수 개수별 성능:")
        print(f"{'인수':<6} {'관측RMSE':<10} {'예측RMSE':<10} {'전체RMSE':<10}")
        print("-" * 45)
        
        best_rmse = float('inf')
        best_k = self.n_factors
        
        for k in factor_counts:
            if k <= len(self.s):
                # k개 인수로 재구성
                predicted = self._predict_with_k_factors(k)
                
                # 성능 계산
                observed_rmse = self._calculate_rmse(predicted, self.observed_mask)
                hidden_rmse = self._calculate_rmse(predicted, ~self.observed_mask)
                total_rmse = np.sqrt(np.mean((self.true_ratings - predicted) ** 2))
                
                print(f"{k:<6} {observed_rmse:<10.4f} {hidden_rmse:<10.4f} {total_rmse:<10.4f}")
                
                if hidden_rmse < best_rmse:
                    best_rmse = hidden_rmse
                    best_k = k
        
        self.n_factors = best_k
        print(f"\n최적 인수 개수: {best_k}")
        
        return self
    
    def _predict_with_k_factors(self, k):
        """k개 인수로 평점 예측"""
        # SVD 재구성
        reconstructed = self.U[:, :k] @ np.diag(self.s[:k]) @ self.Vt[:k, :]
        
        # 평균 추가 (중심화 해제)
        predicted = reconstructed.copy()
        for i in range(self.n_users):
            for j in range(self.n_movies):
                predicted[i, j] += (self.user_means[i] + self.movie_means[j]) / 2
        
        return np.clip(predicted, 1, 5)
    
    def _calculate_rmse(self, predicted, mask):
        """RMSE 계산"""
        if mask.sum() == 0:
            return 0
        return np.sqrt(np.mean((self.true_ratings[mask] - predicted[mask]) ** 2))
    
    def recommend_movies(self, user_id, n_recommendations=5):
        """특정 사용자에게 영화 추천"""
        if user_id >= self.n_users:
            return []
        
        # 현재 최적 모델로 예측
        predictions = self._predict_with_k_factors(self.n_factors)
        user_predictions = predictions[user_id]
        
        # 이미 본 영화는 제외
        unseen_movies = ~self.observed_mask[user_id]
        unseen_predictions = user_predictions[unseen_movies]
        unseen_movie_ids = np.where(unseen_movies)[0]
        
        # 상위 추천 영화들
        top_indices = np.argsort(unseen_predictions)[::-1][:n_recommendations]
        recommendations = []
        
        for idx in top_indices:
            movie_id = unseen_movie_ids[idx]
            predicted_rating = unseen_predictions[idx]
            true_rating = self.true_ratings[user_id, movie_id]
            
            recommendations.append({
                'movie_id': movie_id,
                'predicted_rating': predicted_rating,
                'true_rating': true_rating
            })
        
        return recommendations
    
    def visualize_results(self):
        """결과 시각화"""
        print(f"\n결과 시각화...")
        
        # 최종 예측
        final_predictions = self._predict_with_k_factors(self.n_factors)
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        # 1. 실제 평점 행렬 (샘플)
        sample_users, sample_movies = min(50, self.n_users), min(50, self.n_movies)
        im1 = axes[0, 0].imshow(self.true_ratings[:sample_users, :sample_movies], 
                               cmap='YlOrRd', aspect='auto')
        axes[0, 0].set_title('실제 평점 행렬 (샘플)')
        axes[0, 0].set_xlabel('영화')
        axes[0, 0].set_ylabel('사용자')
        plt.colorbar(im1, ax=axes[0, 0])
        
        # 2. 관측된 평점 행렬
        observed_sample = self.observed_ratings[:sample_users, :sample_movies].copy()
        observed_sample[observed_sample == 0] = np.nan
        
        im2 = axes[0, 1].imshow(observed_sample, cmap='YlOrRd', aspect='auto')
        axes[0, 1].set_title('관측된 평점 행렬')
        axes[0, 1].set_xlabel('영화')
        axes[0, 1].set_ylabel('사용자')
        plt.colorbar(im2, ax=axes[0, 1])
        
        # 3. 예측된 평점 행렬
        im3 = axes[0, 2].imshow(final_predictions[:sample_users, :sample_movies], 
                               cmap='YlOrRd', aspect='auto')
        axes[0, 2].set_title(f'예측된 평점 행렬 ({self.n_factors}개 인수)')
        axes[0, 2].set_xlabel('영화')
        axes[0, 2].set_ylabel('사용자')
        plt.colorbar(im3, ax=axes[0, 2])
        
        # 4. 특이값 분포
        axes[1, 0].semilogy(range(len(self.s)), self.s, 'bo-', linewidth=2)
        axes[1, 0].axvline(x=self.n_true_factors-1, color='red', linestyle='--', 
                          alpha=0.7, label=f'실제 인수 = {self.n_true_factors}')
        axes[1, 0].axvline(x=self.n_factors-1, color='green', linestyle='--',
                          alpha=0.7, label=f'선택된 인수 = {self.n_factors}')
        axes[1, 0].set_title('특이값 분포')
        axes[1, 0].set_xlabel('인덱스')
        axes[1, 0].set_ylabel('특이값')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. 예측 성능 (실제 vs 예측)
        mask = self.observed_mask.flatten()
        axes[1, 1].scatter(self.true_ratings.flatten()[mask], 
                          final_predictions.flatten()[mask], 
                          alpha=0.5, s=20)
        axes[1, 1].plot([1, 5], [1, 5], 'r--', linewidth=2, label='Perfect')
        axes[1, 1].set_xlabel('실제 평점')
        axes[1, 1].set_ylabel('예측 평점')
        axes[1, 1].set_title('예측 성능 (관측된 평점)')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. 추천 예제
        user_examples = [0, 1, 2]
        recommendations_text = []
        
        for user_id in user_examples:
            recs = self.recommend_movies(user_id, 3)
            rec_text = f"사용자 {user_id}:\n"
            for i, rec in enumerate(recs):
                rec_text += f"  영화{rec['movie_id']}: {rec['predicted_rating']:.2f}\n"
            recommendations_text.append(rec_text)
        
        axes[1, 2].text(0.1, 0.9, "추천 예제", fontsize=14, fontweight='bold',
                       transform=axes[1, 2].transAxes)
        
        for i, text in enumerate(recommendations_text):
            axes[1, 2].text(0.1, 0.7 - i*0.25, text, fontsize=10,
                           transform=axes[1, 2].transAxes, 
                           verticalalignment='top')
        
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # 추천 성능 분석
        print(f"\n추천 성능 분석:")
        total_users = min(10, self.n_users)
        total_error = 0
        total_recommendations = 0
        
        for user_id in range(total_users):
            recommendations = self.recommend_movies(user_id, 5)
            for rec in recommendations:
                error = abs(rec['predicted_rating'] - rec['true_rating'])
                total_error += error
                total_recommendations += 1
        
        avg_error = total_error / total_recommendations if total_recommendations > 0 else 0
        print(f"평균 추천 오차 (MAE): {avg_error:.3f}")

class DocumentClassificationSystem:
    """문서 분류 시스템 (LSA + 분류)"""
    
    def __init__(self, n_components=100):
        self.n_components = n_components
        self.vectorizer = None
        self.svd_components = None
        self.classifier = None
        
    def load_data(self):
        """20 Newsgroups 데이터 로드"""
        print("=== 문서 분류 시스템 ===\n")
        print("20 Newsgroups 데이터 로드...")
        
        # 계산 시간을 위해 일부 카테고리만 사용
        categories = [
            'comp.graphics',
            'comp.os.ms-windows.misc', 
            'comp.sys.ibm.pc.hardware',
            'rec.motorcycles',
            'rec.sport.baseball',
            'sci.electronics',
            'sci.med',
            'sci.space'
        ]
        
        # 데이터 로드
        newsgroups_train = fetch_20newsgroups(
            subset='train',
            categories=categories,
            shuffle=True,
            random_state=42,
            remove=('headers', 'footers', 'quotes')
        )
        
        newsgroups_test = fetch_20newsgroups(
            subset='test', 
            categories=categories,
            shuffle=True,
            random_state=42,
            remove=('headers', 'footers', 'quotes')
        )
        
        self.X_train_text = newsgroups_train.data
        self.y_train = newsgroups_train.target
        self.X_test_text = newsgroups_test.data
        self.y_test = newsgroups_test.target
        self.target_names = newsgroups_train.target_names
        
        print(f"카테고리: {len(self.target_names)}")
        print(f"훈련 문서: {len(self.X_train_text)}")
        print(f"테스트 문서: {len(self.X_test_text)}")
        print(f"카테고리별 훈련 문서 수: {np.bincount(self.y_train)}")
        
        return self
    
    def preprocess_and_vectorize(self):
        """텍스트 전처리 및 벡터화"""
        print(f"\n텍스트 벡터화...")
        
        # TF-IDF 벡터화
        self.vectorizer = TfidfVectorizer(
            max_features=5000,  # 계산 효율성을 위해 제한
            stop_words='english',
            max_df=0.95,  # 너무 흔한 단어 제거
            min_df=2,     # 너무 드문 단어 제거
            ngram_range=(1, 2)  # unigram + bigram
        )
        
        X_train_tfidf = self.vectorizer.fit_transform(self.X_train_text)
        X_test_tfidf = self.vectorizer.transform(self.X_test_text)
        
        # Dense 행렬로 변환 (SVD를 위해)
        self.X_train = X_train_tfidf.toarray()
        self.X_test = X_test_tfidf.toarray()
        
        self.feature_names = self.vectorizer.get_feature_names_out()
        
        print(f"TF-IDF 행렬 크기: {self.X_train.shape}")
        print(f"어휘 크기: {len(self.feature_names)}")
        print(f"평균 문서 길이: {self.X_train.sum(axis=1).mean():.2f}")
        
        return self
    
    def apply_lsa(self):
        """잠재 의미 분석 (LSA) 적용"""
        print(f"\nLSA 적용 (n_components={self.n_components})...")
        
        # SVD 적용
        U, s, Vt = np.linalg.svd(self.X_train, full_matrices=False)
        
        # 상위 n_components개 성분만 사용
        self.U = U[:, :self.n_components]
        self.s = s[:self.n_components]  
        self.Vt = Vt[:self.n_components, :]
        
        # LSA 변환
        self.X_train_lsa = self.U @ np.diag(self.s)
        self.X_test_lsa = self.X_test @ self.Vt.T
        
        print(f"차원 축소: {self.X_train.shape[1]} → {self.X_train_lsa.shape[1]}")
        print(f"보존된 분산: {(self.s**2).sum() / (s**2).sum():.1%}")
        
        # 주제별 키워드 분석
        print(f"\n주제별 상위 키워드:")
        for topic_idx in range(min(5, self.n_components)):
            topic_weights = self.Vt[topic_idx]
            top_word_indices = np.argsort(np.abs(topic_weights))[::-1][:10]
            
            keywords = [self.feature_names[idx] for idx in top_word_indices]
            weights = [topic_weights[idx] for idx in top_word_indices]
            
            print(f"주제 {topic_idx + 1}: {', '.join(keywords[:5])}")
        
        return self
    
    def train_classifiers(self):
        """다양한 분류기로 성능 비교"""
        print(f"\n분류기 훈련 및 성능 비교...")
        
        classifiers = {
            'Naive Bayes (원본)': MultinomialNB(),
            'SVM (원본)': SVC(kernel='linear', random_state=42),
            'Naive Bayes (LSA)': MultinomialNB(),
            'SVM (LSA)': SVC(kernel='linear', random_state=42),
            'KNN (LSA)': KNeighborsClassifier(n_neighbors=5)
        }
        
        results = {}
        
        # 원본 데이터로 훈련
        for name in ['Naive Bayes (원본)', 'SVM (원본)']:
            clf = classifiers[name]
            
            # 음수 값 처리 (Naive Bayes용)
            if 'Naive Bayes' in name:
                X_train_pos = np.maximum(self.X_train, 0)
                X_test_pos = np.maximum(self.X_test, 0)
                clf.fit(X_train_pos, self.y_train)
                y_pred = clf.predict(X_test_pos)
            else:
                clf.fit(self.X_train, self.y_train)
                y_pred = clf.predict(self.X_test)
            
            accuracy = accuracy_score(self.y_test, y_pred)
            results[name] = {'accuracy': accuracy, 'predictions': y_pred}
            print(f"{name}: {accuracy:.3f}")
        
        # LSA 데이터로 훈련
        for name in ['Naive Bayes (LSA)', 'SVM (LSA)', 'KNN (LSA)']:
            clf = classifiers[name]
            
            # 음수 값 처리
            if 'Naive Bayes' in name:
                X_train_lsa_pos = np.maximum(self.X_train_lsa, 0)
                X_test_lsa_pos = np.maximum(self.X_test_lsa, 0)
                clf.fit(X_train_lsa_pos, self.y_train)
                y_pred = clf.predict(X_test_lsa_pos)
            else:
                clf.fit(self.X_train_lsa, self.y_train)
                y_pred = clf.predict(self.X_test_lsa)
            
            accuracy = accuracy_score(self.y_test, y_pred)
            results[name] = {'accuracy': accuracy, 'predictions': y_pred}
            print(f"{name}: {accuracy:.3f}")
        
        # 최고 성능 모델 선택
        best_model = max(results.keys(), key=lambda k: results[k]['accuracy'])
        print(f"\n최고 성능: {best_model} ({results[best_model]['accuracy']:.3f})")
        
        self.results = results
        self.best_model = best_model
        
        return self
    
    def analyze_topics_and_similarity(self):
        """주제 분석 및 문서 유사도"""
        print(f"\n주제 분석 및 문서 유사도...")
        
        # 카테고리별 LSA 공간에서의 중심점
        category_centers = {}
        for cat_idx, cat_name in enumerate(self.target_names):
            mask = self.y_train == cat_idx
            if mask.sum() > 0:
                center = np.mean(self.X_train_lsa[mask], axis=0)
                category_centers[cat_name] = center
        
        # 카테고리 간 유사도
        print(f"\n카테고리 간 코사인 유사도:")
        cat_names = list(category_centers.keys())
        similarity_matrix = np.zeros((len(cat_names), len(cat_names)))
        
        for i, cat1 in enumerate(cat_names):
            for j, cat2 in enumerate(cat_names):
                sim = cosine_similarity([category_centers[cat1]], [category_centers[cat2]])[0, 0]
                similarity_matrix[i, j] = sim
                if i < j:  # 상삼각만 출력
                    print(f"{cat1[:15]:15} - {cat2[:15]:15}: {sim:.3f}")
        
        self.category_centers = category_centers
        self.similarity_matrix = similarity_matrix
        
        return self
    
    def visualize_results(self):
        """결과 시각화"""
        print(f"\n결과 시각화...")
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        # 1. 특이값 분포
        all_s = np.linalg.svd(self.X_train, compute_uv=False)
        axes[0, 0].semilogy(range(len(all_s[:100])), all_s[:100], 'bo-', linewidth=2)
        axes[0, 0].axvline(x=self.n_components-1, color='red', linestyle='--', 
                          alpha=0.7, label=f'선택된 성분 = {self.n_components}')
        axes[0, 0].set_title('특이값 분포')
        axes[0, 0].set_xlabel('인덱스')
        axes[0, 0].set_ylabel('특이값')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. LSA 공간에서의 문서 분포 (2D)
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.target_names)))
        for i, cat_name in enumerate(self.target_names):
            mask = self.y_test == i
            if mask.sum() > 0:
                axes[0, 1].scatter(self.X_test_lsa[mask, 0], self.X_test_lsa[mask, 1],
                                  c=[colors[i]], label=cat_name[:10], alpha=0.6, s=30)
        
        axes[0, 1].set_title('LSA 공간의 문서 분포')
        axes[0, 1].set_xlabel('1st LSA Component')
        axes[0, 1].set_ylabel('2nd LSA Component')  
        axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 분류기 성능 비교
        methods = list(self.results.keys())
        accuracies = [self.results[method]['accuracy'] for method in methods]
        
        bars = axes[0, 2].bar(range(len(methods)), accuracies, alpha=0.7)
        axes[0, 2].set_title('분류기 성능 비교')
        axes[0, 2].set_ylabel('정확도')
        axes[0, 2].set_xticks(range(len(methods)))
        axes[0, 2].set_xticklabels([m[:15] for m in methods], rotation=45, ha='right')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 최고 성능 표시
        best_idx = methods.index(self.best_model)
        bars[best_idx].set_color('red')
        bars[best_idx].set_alpha(1.0)
        
        # 4. 카테고리 유사도 행렬
        im = axes[1, 0].imshow(self.similarity_matrix, cmap='Blues')
        axes[1, 0].set_title('카테고리 간 유사도')
        axes[1, 0].set_xticks(range(len(self.target_names)))
        axes[1, 0].set_yticks(range(len(self.target_names)))
        axes[1, 0].set_xticklabels([name[:10] for name in self.target_names], rotation=45)
        axes[1, 0].set_yticklabels([name[:10] for name in self.target_names])
        plt.colorbar(im, ax=axes[1, 0])
        
        # 5. 혼동 행렬 (최고 성능 모델)
        best_predictions = self.results[self.best_model]['predictions']
        cm = confusion_matrix(self.y_test, best_predictions)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1],
                   xticklabels=[name[:8] for name in self.target_names],
                   yticklabels=[name[:8] for name in self.target_names])
        axes[1, 1].set_title(f'혼동 행렬 ({self.best_model})')
        axes[1, 1].set_xlabel('예측')
        axes[1, 1].set_ylabel('실제')
        
        # 6. 주제별 키워드 (워드클라우드 대신 막대그래프)
        topic_idx = 0  # 첫 번째 주제
        topic_weights = self.Vt[topic_idx]
        top_indices = np.argsort(np.abs(topic_weights))[::-1][:15]
        top_words = [self.feature_names[idx] for idx in top_indices]
        top_weights = [abs(topic_weights[idx]) for idx in top_indices]
        
        axes[1, 2].barh(range(len(top_words)), top_weights)
        axes[1, 2].set_yticks(range(len(top_words)))
        axes[1, 2].set_yticklabels(top_words)
        axes[1, 2].set_title(f'주제 {topic_idx+1} 키워드')
        axes[1, 2].set_xlabel('가중치')
        axes[1, 2].invert_yaxis()
        
        plt.tight_layout()
        plt.show()
        
        # 상세 성능 리포트
        print(f"\n{self.best_model} 상세 성능:")
        best_predictions = self.results[self.best_model]['predictions']
        print(classification_report(self.y_test, best_predictions, 
                                  target_names=self.target_names))

class ImageCompressionSystem:
    """이미지 압축 시스템 (SVD 기반)"""
    
    def __init__(self):
        self.original_image = None
        self.compressed_images = {}
        
    def load_sample_image(self):
        """샘플 이미지 생성"""
        print("=== 이미지 압축 시스템 ===\n")
        print("샘플 이미지 생성...")
        
        # 복잡한 패턴 이미지 생성
        np.random.seed(42)
        size = 200
        
        x = np.linspace(-4, 4, size)
        y = np.linspace(-4, 4, size)
        X, Y = np.meshgrid(x, y)
        
        # 다중 주파수 패턴
        image = (
            np.sin(2*X) * np.cos(2*Y) + 
            0.5 * np.sin(4*X) * np.cos(4*Y) +
            0.3 * np.sin(8*X) * np.cos(8*Y) +
            0.8 * np.exp(-(X**2 + Y**2)/4) +
            0.2 * np.random.randn(size, size)  # 노이즈
        )
        
        # 정규화 [0, 255]
        image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
        
        self.original_image = image
        self.image_shape = image.shape
        
        print(f"이미지 크기: {image.shape}")
        print(f"원본 데이터 크기: {image.nbytes} bytes")
        
        return self
    
    def analyze_and_compress(self):
        """SVD 분석 및 다양한 압축률로 압축"""
        print(f"\nSVD 분석 및 압축...")
        
        # SVD 적용
        U, s, Vt = np.linalg.svd(self.original_image, full_matrices=False)
        
        self.U, self.s, self.Vt = U, s, Vt
        
        print(f"특이값 개수: {len(s)}")
        print(f"상위 10개 특이값: {s[:10]}")
        
        # 다양한 압축률로 테스트
        rank_ratios = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
        
        print(f"\n압축 결과:")
        print(f"{'압축률':<8} {'계수':<6} {'PSNR':<8} {'SSIM':<8} {'크기(KB)':<10}")
        print("-" * 50)
        
        for ratio in rank_ratios:
            k = max(1, int(ratio * min(self.image_shape)))
            
            # 압축
            compressed = self._compress_with_rank(k)
            
            # 품질 평가
            psnr = self._calculate_psnr(self.original_image, compressed)
            ssim = self._calculate_ssim(self.original_image, compressed)
            
            # 크기 계산
            compressed_size = k * (self.image_shape[0] + self.image_shape[1] + 1) * 4  # 4 bytes per float
            compressed_size_kb = compressed_size / 1024
            
            print(f"{ratio:<8.2f} {k:<6} {psnr:<8.1f} {ssim:<8.3f} {compressed_size_kb:<10.1f}")
            
            self.compressed_images[k] = {
                'image': compressed,
                'psnr': psnr,
                'ssim': ssim,
                'size_kb': compressed_size_kb,
                'compression_ratio': ratio
            }
        
        return self
    
    def _compress_with_rank(self, k):
        """k 계수로 압축"""
        compressed = self.U[:, :k] @ np.diag(self.s[:k]) @ self.Vt[:k, :]
        return np.clip(compressed, 0, 255).astype(np.uint8)
    
    def _calculate_psnr(self, original, compressed):
        """PSNR 계산"""
        mse = np.mean((original.astype(float) - compressed.astype(float)) ** 2)
        if mse == 0:
            return float('inf')
        return 20 * np.log10(255.0 / np.sqrt(mse))
    
    def _calculate_ssim(self, original, compressed):
        """단순한 SSIM 근사"""
        # 정규화된 상관계수로 근사
        orig_flat = original.flatten().astype(float)
        comp_flat = compressed.flatten().astype(float)
        
        return np.corrcoef(orig_flat, comp_flat)[0, 1]
    
    def adaptive_compression(self, target_psnr=30):
        """목표 PSNR에 맞는 적응적 압축"""
        print(f"\n적응적 압축 (목표 PSNR: {target_psnr}dB)...")
        
        best_k = None
        best_compression = None
        
        for k, info in self.compressed_images.items():
            if info['psnr'] >= target_psnr:
                if best_k is None or k < best_k:
                    best_k = k
                    best_compression = info
        
        if best_compression:
            print(f"최적 계수: {best_k}")
            print(f"달성 PSNR: {best_compression['psnr']:.1f}dB")
            print(f"압축률: {best_compression['compression_ratio']:.3f}")
            print(f"크기 절약: {(1 - best_compression['compression_ratio']):.1%}")
        else:
            print(f"목표 PSNR {target_psnr}dB를 달성할 수 없습니다.")
        
        return best_k, best_compression
    
    def visualize_results(self):
        """결과 시각화"""
        print(f"\n결과 시각화...")
        
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        
        # 첫 번째 행: 원본 + 압축된 이미지들
        axes[0, 0].imshow(self.original_image, cmap='gray')
        axes[0, 0].set_title('원본 이미지')
        axes[0, 0].axis('off')
        
        # 대표적인 압축률들
        sample_ranks = [2, 10, 50]
        for i, k in enumerate(sample_ranks):
            if k in self.compressed_images:
                info = self.compressed_images[k]
                axes[0, i+1].imshow(info['image'], cmap='gray')
                axes[0, i+1].set_title(f'Rank {k}\nPSNR: {info["psnr"]:.1f}dB')
                axes[0, i+1].axis('off')
        
        # 두 번째 행: 분석 그래프들
        
        # 특이값 분포
        axes[1, 0].semilogy(range(len(self.s)), self.s, 'bo-', linewidth=2)
        axes[1, 0].set_title('특이값 분포')
        axes[1, 0].set_xlabel('인덱스')
        axes[1, 0].set_ylabel('특이값 (log)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 압축률 vs PSNR
        ratios = [info['compression_ratio'] for info in self.compressed_images.values()]
        psnrs = [info['psnr'] for info in self.compressed_images.values()]
        
        axes[1, 1].plot(ratios, psnrs, 'ro-', linewidth=2, markersize=8)
        axes[1, 1].set_xlabel('압축률')
        axes[1, 1].set_ylabel('PSNR (dB)')
        axes[1, 1].set_title('압축률 vs 품질')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 파일 크기 vs PSNR
        sizes = [info['size_kb'] for info in self.compressed_images.values()]
        
        axes[1, 2].plot(sizes, psnrs, 'go-', linewidth=2, markersize=8)
        axes[1, 2].axvline(x=self.original_image.nbytes/1024, color='red', linestyle='--', 
                          alpha=0.7, label='원본 크기')
        axes[1, 2].set_xlabel('압축 크기 (KB)')
        axes[1, 2].set_ylabel('PSNR (dB)')
        axes[1, 2].set_title('크기 vs 품질')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        
        # 누적 에너지
        cumulative_energy = np.cumsum(self.s**2) / np.sum(self.s**2)
        axes[1, 3].plot(range(len(cumulative_energy)), cumulative_energy, 'mo-', linewidth=2)
        axes[1, 3].axhline(y=0.9, color='red', linestyle='--', alpha=0.7, label='90% 에너지')
        axes[1, 3].axhline(y=0.95, color='blue', linestyle='--', alpha=0.7, label='95% 에너지')
        axes[1, 3].axhline(y=0.99, color='green', linestyle='--', alpha=0.7, label='99% 에너지')
        axes[1, 3].set_title('누적 에너지')
        axes[1, 3].set_xlabel('특이값 인덱스')
        axes[1, 3].set_ylabel('누적 에너지 비율')
        axes[1, 3].legend()
        axes[1, 3].grid(True, alpha=0.3)
        
        # 세 번째 행: 오차 분석
        
        # 압축 오차 이미지들
        error_ranks = [2, 10, 50]
        for i, k in enumerate(error_ranks):
            if k in self.compressed_images:
                error_image = np.abs(self.original_image.astype(float) - 
                                   self.compressed_images[k]['image'].astype(float))
                
                im = axes[2, i].imshow(error_image, cmap='hot')
                axes[2, i].set_title(f'오차 이미지 (Rank {k})')
                axes[2, i].axis('off')
                plt.colorbar(im, ax=axes[2, i])
        
        # 압축 효율성 분석
        efficiency_data = []
        for k, info in self.compressed_images.items():
            efficiency = info['psnr'] / info['compression_ratio']  # PSNR per compression ratio
            efficiency_data.append((k, efficiency, info['psnr']))
        
        efficiency_data.sort(key=lambda x: x[1], reverse=True)  # 효율성순 정렬
        
        axes[2, 3].bar(range(len(efficiency_data)), [x[1] for x in efficiency_data], alpha=0.7)
        axes[2, 3].set_title('압축 효율성 (PSNR/압축률)')
        axes[2, 3].set_xlabel('압축 설정')
        axes[2, 3].set_ylabel('효율성')
        axes[2, 3].set_xticks(range(len(efficiency_data)))
        axes[2, 3].set_xticklabels([f'R{x[0]}' for x in efficiency_data], rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        # 최고 효율성 압축 추천
        if efficiency_data:
            best_efficiency = efficiency_data[0]
            print(f"\n최고 효율성 압축:")
            print(f"계수: {best_efficiency[0]}")  
            print(f"PSNR: {best_efficiency[2]:.1f}dB")
            print(f"압축률: {self.compressed_images[best_efficiency[0]]['compression_ratio']:.3f}")
            print(f"효율성 점수: {best_efficiency[1]:.1f}")

def main():
    """메인 실행 함수 - 4개 시스템 모두 실행"""
    print("🚀 Week 1 선형대수 종합 프로젝트")
    print("=" * 80)
    print("4개의 통합 시스템을 구축합니다:")
    print("1. 얼굴 인식 시스템 (Eigenfaces + PCA)")
    print("2. 영화 추천 알고리즘 (SVD 협업 필터링)")  
    print("3. 문서 분류 시스템 (LSA + 분류)")
    print("4. 이미지 압축 시스템 (SVD 압축)")
    print("=" * 80)
    
    try:
        # 1. 얼굴 인식 시스템
        print(f"\n{'='*20} 1. 얼굴 인식 시스템 {'='*20}")
        face_system = FaceRecognitionSystem(n_components=50)
        face_system.load_data().train().visualize_results()
        
        # 2. 영화 추천 시스템
        print(f"\n{'='*20} 2. 영화 추천 시스템 {'='*20}")
        movie_system = MovieRecommendationSystem(n_factors=10)
        movie_system.generate_data().train().visualize_results()
        
        # 3. 문서 분류 시스템
        print(f"\n{'='*20} 3. 문서 분류 시스템 {'='*20}")
        doc_system = DocumentClassificationSystem(n_components=100)
        doc_system.load_data().preprocess_and_vectorize().apply_lsa().train_classifiers().analyze_topics_and_similarity().visualize_results()
        
        # 4. 이미지 압축 시스템
        print(f"\n{'='*20} 4. 이미지 압축 시스템 {'='*20}")
        compression_system = ImageCompressionSystem()
        compression_system.load_sample_image().analyze_and_compress().adaptive_compression().visualize_results()
        
    except KeyboardInterrupt:
        print("\n프로그램이 사용자에 의해 중단되었습니다.")
    except Exception as e:
        print(f"\n오류가 발생했습니다: {e}")
        print("일부 시스템만 실행될 수 있습니다.")
    
    print("\n" + "=" * 80)
    print("🎯 Week 1 종합 프로젝트 완료!")
    print("\n구현된 시스템들:")
    print("✅ 얼굴 인식: PCA + Eigenfaces로 차원축소 후 분류")
    print("✅ 추천 시스템: SVD로 잠재 인수 모델링, 협업 필터링")
    print("✅ 문서 분류: LSA로 의미 공간 변환 후 분류")
    print("✅ 이미지 압축: SVD 저계수 근사로 손실 압축")
    
    print("\n💡 핵심 통찰:")
    print("- 선형대수는 데이터 과학의 핵심 도구")
    print("- PCA/SVD는 차원축소와 노이즈 제거의 최적해")
    print("- 고유값/특이값은 데이터의 중요도를 나타냄")
    print("- 행렬 분해로 복잡한 데이터의 숨겨진 구조 발견")
    print("- 수학 이론이 실제 시스템에서 어떻게 활용되는지 체험")
    
    print("\n🎓 Week 1 학습 완료!")
    print("선형변환, 고유값, 행렬분해, PCA, SVD 모든 개념을")
    print("실제 동작하는 4개 시스템을 통해 완전히 마스터했습니다!")

if __name__ == "__main__":
    main()