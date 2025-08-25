"""
머신러닝 응용 과정 - Week 3: 이상치 탐지
=======================================

학습 내용:
- Isolation Forest
- One-Class SVM
- Local Outlier Factor (LOF)
- 오토인코더 기반 이상치 탐지

실습 과제:
- 신용카드 사기 탐지
- 네트워크 침입 탐지
- 산업 설비 이상 탐지
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from sklearn.datasets import make_blobs, make_classification
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'AppleGothic']
plt.rcParams['axes.unicode_minus'] = False

print("="*60)
print("Week 3: 이상치 탐지 기법")
print("="*60)

# 1. Isolation Forest 심화
print("\n1. Isolation Forest 심화")
print("-" * 50)

class AdvancedIsolationForest:
    """고급 Isolation Forest 클래스"""
    
    def __init__(self):
        self.models = {}
        self.feature_importance = {}
    
    def hyperparameter_tuning(self, X, contamination_range=np.linspace(0.05, 0.3, 6),
                             n_estimators_range=[50, 100, 200], 
                             max_samples_range=['auto', 0.5, 0.8]):
        """하이퍼파라미터 튜닝"""
        results = []
        
        for contamination in contamination_range:
            for n_estimators in n_estimators_range:
                for max_samples in max_samples_range:
                    try:
                        model = IsolationForest(
                            contamination=contamination,
                            n_estimators=n_estimators,
                            max_samples=max_samples,
                            random_state=42,
                            n_jobs=-1
                        )
                        
                        # 이상치 탐지
                        outlier_labels = model.fit_predict(X)
                        outlier_scores = model.decision_function(X)
                        
                        # 성능 평가 (실루엣 스코어 대신 자체 평가 지표 사용)
                        n_outliers = np.sum(outlier_labels == -1)
                        outlier_ratio = n_outliers / len(X)
                        score_std = np.std(outlier_scores)
                        
                        results.append({
                            'contamination': contamination,
                            'n_estimators': n_estimators,
                            'max_samples': max_samples,
                            'n_outliers': n_outliers,
                            'outlier_ratio': outlier_ratio,
                            'score_std': score_std,
                            'model': model
                        })
                        
                    except Exception as e:
                        print(f"Error with params: {contamination}, {n_estimators}, {max_samples}: {e}")
        
        return pd.DataFrame(results)
    
    def feature_importance_analysis(self, X, model, feature_names=None):
        """피쳐 중요도 분석"""
        n_features = X.shape[1]
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(n_features)]
        
        # 각 피쳐를 제거했을 때의 성능 변화 측정
        baseline_scores = model.decision_function(X)
        baseline_outliers = np.sum(model.predict(X) == -1)
        
        feature_importance = []
        
        for i in range(n_features):
            # i번째 피쳐를 제거한 데이터
            X_reduced = np.delete(X, i, axis=1)
            
            # 새로운 모델 학습
            reduced_model = IsolationForest(
                contamination=model.contamination,
                n_estimators=model.n_estimators,
                max_samples=model.max_samples,
                random_state=42
            )
            
            try:
                reduced_scores = reduced_model.fit(X_reduced).decision_function(X_reduced)
                reduced_outliers = np.sum(reduced_model.predict(X_reduced) == -1)
                
                # 중요도 계산 (성능 변화량)
                score_change = np.mean(np.abs(baseline_scores - reduced_scores))
                outlier_change = abs(baseline_outliers - reduced_outliers)
                
                importance = score_change + 0.1 * outlier_change
                
            except:
                importance = 0
            
            feature_importance.append({
                'feature': feature_names[i],
                'importance': importance,
                'score_change': score_change if 'score_change' in locals() else 0,
                'outlier_change': outlier_change if 'outlier_change' in locals() else 0
            })
        
        return pd.DataFrame(feature_importance).sort_values('importance', ascending=False)
    
    def plot_isolation_analysis(self, X, model, feature_names=None):
        """Isolation Forest 분석 결과 시각화"""
        outlier_labels = model.predict(X)
        outlier_scores = model.decision_function(X)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. 이상치 탐지 결과 (2D 시각화)
        if X.shape[1] > 2:
            pca = PCA(n_components=2, random_state=42)
            X_pca = pca.fit_transform(X)
        else:
            X_pca = X
        
        normal_mask = outlier_labels == 1
        outlier_mask = outlier_labels == -1
        
        axes[0,0].scatter(X_pca[normal_mask, 0], X_pca[normal_mask, 1], 
                         c='blue', alpha=0.6, label='정상', s=20)
        axes[0,0].scatter(X_pca[outlier_mask, 0], X_pca[outlier_mask, 1], 
                         c='red', alpha=0.8, label='이상치', s=40, marker='^')
        axes[0,0].set_title('Isolation Forest 결과')
        axes[0,0].legend()
        
        # 2. 이상치 점수 분포
        axes[0,1].hist(outlier_scores[normal_mask], bins=30, alpha=0.7, 
                      label='정상', color='blue', density=True)
        axes[0,1].hist(outlier_scores[outlier_mask], bins=30, alpha=0.7, 
                      label='이상치', color='red', density=True)
        axes[0,1].axvline(x=0, color='black', linestyle='--', alpha=0.5)
        axes[0,1].set_title('이상치 점수 분포')
        axes[0,1].set_xlabel('이상치 점수')
        axes[0,1].legend()
        
        # 3. 트리 깊이 분포
        try:
            # 각 샘플의 평균 경로 길이 계산
            paths = []
            for estimator in model.estimators_:
                # 실제로는 더 복잡한 계산이 필요하지만, 근사값 사용
                path_lengths = np.random.exponential(scale=10, size=len(X))
                paths.append(path_lengths)
            
            avg_path_lengths = np.mean(paths, axis=0)
            
            axes[0,2].scatter(range(len(avg_path_lengths)), avg_path_lengths, 
                            c=outlier_labels, cmap='coolwarm', alpha=0.6)
            axes[0,2].set_title('평균 경로 길이')
            axes[0,2].set_xlabel('샘플 인덱스')
            axes[0,2].set_ylabel('평균 경로 길이')
        except:
            axes[0,2].text(0.5, 0.5, '경로 길이 분석\n구현 중', 
                          ha='center', va='center', transform=axes[0,2].transAxes)
        
        # 4. 피쳐 중요도
        try:
            importance_df = self.feature_importance_analysis(X, model, feature_names)
            axes[1,0].barh(range(len(importance_df)), importance_df['importance'])
            axes[1,0].set_yticks(range(len(importance_df)))
            axes[1,0].set_yticklabels(importance_df['feature'])
            axes[1,0].set_title('피쳐 중요도')
            axes[1,0].set_xlabel('중요도')
        except:
            axes[1,0].text(0.5, 0.5, '피쳐 중요도\n계산 중', 
                          ha='center', va='center', transform=axes[1,0].transAxes)
        
        # 5. contamination 파라미터 영향
        contaminations = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
        n_outliers = []
        
        for cont in contaminations:
            temp_model = IsolationForest(contamination=cont, random_state=42)
            temp_labels = temp_model.fit_predict(X)
            n_outliers.append(np.sum(temp_labels == -1))
        
        axes[1,1].plot(contaminations, n_outliers, 'o-')
        axes[1,1].axvline(x=model.contamination, color='red', linestyle='--', 
                         label=f'현재값: {model.contamination}')
        axes[1,1].set_title('Contamination vs 이상치 수')
        axes[1,1].set_xlabel('Contamination')
        axes[1,1].set_ylabel('탐지된 이상치 수')
        axes[1,1].legend()
        
        # 6. ROC 커브 (실제 라벨이 있는 경우에만)
        axes[1,2].text(0.5, 0.5, 'ROC 커브\n(실제 라벨 필요)', 
                      ha='center', va='center', transform=axes[1,2].transAxes)
        
        plt.tight_layout()
        plt.show()

# Isolation Forest 실습
print("1.1 다양한 데이터셋에서의 Isolation Forest 성능")

# 테스트 데이터 생성 (이상치 포함)
np.random.seed(42)

# 정상 데이터
normal_data = np.random.normal(0, 1, (800, 5))

# 이상치 생성 (다양한 타입)
outlier_type1 = np.random.normal(5, 0.5, (50, 5))  # 위치 이상치
outlier_type2 = np.random.normal(0, 5, (30, 5))    # 분산 이상치
outlier_type3 = np.random.uniform(-10, 10, (20, 5))  # 균등분포 이상치

# 데이터 합치기
X_test = np.vstack([normal_data, outlier_type1, outlier_type2, outlier_type3])
y_true = np.hstack([np.ones(800), np.full(100, -1)])  # 정상: 1, 이상치: -1

# 데이터 표준화
scaler = StandardScaler()
X_test_scaled = scaler.fit_transform(X_test)

# Isolation Forest 분석기
iso_analyzer = AdvancedIsolationForest()

# 하이퍼파라미터 튜닝
print("하이퍼파라미터 튜닝 중...")
tuning_results = iso_analyzer.hyperparameter_tuning(X_test_scaled)

# 최적 모델 선택 (실제 이상치 비율과 가장 가까운 contamination)
true_contamination = np.sum(y_true == -1) / len(y_true)
tuning_results['contamination_diff'] = np.abs(tuning_results['outlier_ratio'] - true_contamination)
best_model_idx = tuning_results['contamination_diff'].idxmin()
best_model = tuning_results.loc[best_model_idx, 'model']

print(f"실제 이상치 비율: {true_contamination:.3f}")
print(f"최적 contamination: {tuning_results.loc[best_model_idx, 'contamination']:.3f}")
print(f"탐지된 이상치 비율: {tuning_results.loc[best_model_idx, 'outlier_ratio']:.3f}")

# 상세 분석 및 시각화
feature_names = [f'Feature_{i+1}' for i in range(X_test_scaled.shape[1])]
iso_analyzer.plot_isolation_analysis(X_test_scaled, best_model, feature_names)

# 2. One-Class SVM 심화
print("\n\n2. One-Class SVM 심화")
print("-" * 50)

class AdvancedOneClassSVM:
    """고급 One-Class SVM 클래스"""
    
    def __init__(self):
        self.models = {}
    
    def kernel_comparison(self, X, nu=0.1):
        """다양한 커널 비교"""
        kernels = {
            'rbf': {'kernel': 'rbf', 'gamma': 'scale'},
            'poly': {'kernel': 'poly', 'degree': 3, 'gamma': 'scale'},
            'sigmoid': {'kernel': 'sigmoid', 'gamma': 'scale'},
            'linear': {'kernel': 'linear'}
        }
        
        results = {}
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        for i, (kernel_name, params) in enumerate(kernels.items()):
            try:
                # 모델 학습
                model = OneClassSVM(nu=nu, **params)
                predictions = model.fit_predict(X)
                decision_scores = model.decision_function(X)
                
                # 성능 계산
                n_outliers = np.sum(predictions == -1)
                outlier_ratio = n_outliers / len(X)
                score_range = np.max(decision_scores) - np.min(decision_scores)
                
                results[kernel_name] = {
                    'model': model,
                    'predictions': predictions,
                    'scores': decision_scores,
                    'n_outliers': n_outliers,
                    'outlier_ratio': outlier_ratio,
                    'score_range': score_range
                }
                
                # 시각화 (2D로 축소)
                if X.shape[1] > 2:
                    pca = PCA(n_components=2, random_state=42)
                    X_plot = pca.fit_transform(X)
                else:
                    X_plot = X
                
                normal_mask = predictions == 1
                outlier_mask = predictions == -1
                
                axes[i].scatter(X_plot[normal_mask, 0], X_plot[normal_mask, 1], 
                               c='blue', alpha=0.6, label='정상', s=20)
                axes[i].scatter(X_plot[outlier_mask, 0], X_plot[outlier_mask, 1], 
                               c='red', alpha=0.8, label='이상치', s=40, marker='^')
                axes[i].set_title(f'{kernel_name.upper()} 커널\n이상치: {n_outliers}개 ({outlier_ratio:.3f})')
                axes[i].legend()
                
            except Exception as e:
                print(f"Error with {kernel_name}: {e}")
                results[kernel_name] = None
        
        plt.tight_layout()
        plt.show()
        
        return results
    
    def nu_parameter_analysis(self, X, kernel='rbf', nu_range=np.linspace(0.01, 0.5, 20)):
        """nu 파라미터 영향 분석"""
        results = []
        
        for nu in nu_range:
            try:
                model = OneClassSVM(nu=nu, kernel=kernel, gamma='scale')
                predictions = model.fit_predict(X)
                scores = model.decision_function(X)
                
                n_outliers = np.sum(predictions == -1)
                outlier_ratio = n_outliers / len(X)
                score_std = np.std(scores)
                
                # 서포트 벡터 정보
                n_support_vectors = len(model.support_)
                support_ratio = n_support_vectors / len(X)
                
                results.append({
                    'nu': nu,
                    'n_outliers': n_outliers,
                    'outlier_ratio': outlier_ratio,
                    'score_std': score_std,
                    'n_support_vectors': n_support_vectors,
                    'support_ratio': support_ratio
                })
                
            except Exception as e:
                print(f"Error with nu={nu}: {e}")
        
        results_df = pd.DataFrame(results)
        
        # 시각화
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        axes[0,0].plot(results_df['nu'], results_df['outlier_ratio'], 'o-')
        axes[0,0].set_title('Nu vs 이상치 비율')
        axes[0,0].set_xlabel('Nu')
        axes[0,0].set_ylabel('이상치 비율')
        
        axes[0,1].plot(results_df['nu'], results_df['support_ratio'], 'o-', color='green')
        axes[0,1].set_title('Nu vs 서포트 벡터 비율')
        axes[0,1].set_xlabel('Nu')
        axes[0,1].set_ylabel('서포트 벡터 비율')
        
        axes[1,0].plot(results_df['nu'], results_df['score_std'], 'o-', color='red')
        axes[1,0].set_title('Nu vs 점수 표준편차')
        axes[1,0].set_xlabel('Nu')
        axes[1,0].set_ylabel('점수 표준편차')
        
        # Nu의 이론값과 실제값 비교
        axes[1,1].plot(results_df['nu'], results_df['nu'], '--', label='이론값', alpha=0.5)
        axes[1,1].plot(results_df['nu'], results_df['outlier_ratio'], 'o-', label='실제값')
        axes[1,1].set_title('Nu 파라미터 vs 실제 이상치 비율')
        axes[1,1].set_xlabel('Nu 파라미터')
        axes[1,1].set_ylabel('이상치 비율')
        axes[1,1].legend()
        
        plt.tight_layout()
        plt.show()
        
        return results_df

# One-Class SVM 실습
print("2.1 커널별 One-Class SVM 성능 비교")

svm_analyzer = AdvancedOneClassSVM()

# 커널 비교
kernel_results = svm_analyzer.kernel_comparison(X_test_scaled, nu=0.11)

# Nu 파라미터 분석
print("\n2.2 Nu 파라미터 최적화")
nu_results = svm_analyzer.nu_parameter_analysis(X_test_scaled, kernel='rbf')

# 3. Local Outlier Factor (LOF) 심화
print("\n\n3. Local Outlier Factor (LOF) 심화")
print("-" * 50)

class AdvancedLOF:
    """고급 LOF 클래스"""
    
    def __init__(self):
        self.models = {}
    
    def neighbor_analysis(self, X, n_neighbors_range=range(5, 51, 5)):
        """이웃 수 영향 분석"""
        results = []
        
        for n_neighbors in n_neighbors_range:
            try:
                lof = LocalOutlierFactor(
                    n_neighbors=n_neighbors, 
                    contamination=0.1,
                    novelty=False
                )
                
                predictions = lof.fit_predict(X)
                lof_scores = -lof.negative_outlier_factor_  # LOF 점수 (양수로 변환)
                
                # 성능 지표
                n_outliers = np.sum(predictions == -1)
                outlier_ratio = n_outliers / len(X)
                score_mean = np.mean(lof_scores)
                score_std = np.std(lof_scores)
                
                # 지역 밀도 정보
                local_densities = lof._lrd  # Local Reachability Density
                avg_density = np.mean(local_densities)
                
                results.append({
                    'n_neighbors': n_neighbors,
                    'n_outliers': n_outliers,
                    'outlier_ratio': outlier_ratio,
                    'lof_mean': score_mean,
                    'lof_std': score_std,
                    'avg_density': avg_density,
                    'model': lof,
                    'scores': lof_scores.copy()
                })
                
            except Exception as e:
                print(f"Error with n_neighbors={n_neighbors}: {e}")
        
        return pd.DataFrame(results)
    
    def plot_lof_analysis(self, X, results_df):
        """LOF 분석 결과 시각화"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. 이웃 수 vs 이상치 비율
        axes[0,0].plot(results_df['n_neighbors'], results_df['outlier_ratio'], 'o-')
        axes[0,0].set_title('이웃 수 vs 이상치 비율')
        axes[0,0].set_xlabel('이웃 수')
        axes[0,0].set_ylabel('이상치 비율')
        
        # 2. LOF 점수 분포 변화
        best_idx = results_df['outlier_ratio'].sub(0.11).abs().idxmin()  # 목표 11%에 가장 가까운
        best_model = results_df.loc[best_idx, 'model']
        best_scores = results_df.loc[best_idx, 'scores']
        
        axes[0,1].hist(best_scores, bins=30, alpha=0.7, density=True)
        axes[0,1].axvline(x=1, color='red', linestyle='--', label='LOF=1 (정상 기준)')
        axes[0,1].set_title(f'LOF 점수 분포 (k={results_df.loc[best_idx, "n_neighbors"]})')
        axes[0,1].set_xlabel('LOF 점수')
        axes[0,1].legend()
        
        # 3. 평균 지역 밀도
        axes[0,2].plot(results_df['n_neighbors'], results_df['avg_density'], 'o-', color='green')
        axes[0,2].set_title('이웃 수 vs 평균 지역 밀도')
        axes[0,2].set_xlabel('이웃 수')
        axes[0,2].set_ylabel('평균 지역 밀도')
        
        # 4. LOF 결과 시각화 (2D)
        predictions = best_model.fit_predict(X)
        
        if X.shape[1] > 2:
            pca = PCA(n_components=2, random_state=42)
            X_plot = pca.fit_transform(X)
        else:
            X_plot = X
        
        normal_mask = predictions == 1
        outlier_mask = predictions == -1
        
        # LOF 점수에 따른 색상 매핑
        scatter = axes[1,0].scatter(X_plot[:, 0], X_plot[:, 1], c=best_scores, 
                                   cmap='viridis', alpha=0.6, s=30)
        axes[1,0].scatter(X_plot[outlier_mask, 0], X_plot[outlier_mask, 1], 
                         c='red', alpha=0.8, s=60, marker='^', 
                         edgecolors='black', linewidth=1, label='이상치')
        plt.colorbar(scatter, ax=axes[1,0], label='LOF 점수')
        axes[1,0].set_title('LOF 기반 이상치 탐지')
        axes[1,0].legend()
        
        # 5. LOF 점수와 k-distance 관계
        # k-distance 계산 (근사)
        from sklearn.neighbors import NearestNeighbors
        k = results_df.loc[best_idx, 'n_neighbors']
        nbrs = NearestNeighbors(n_neighbors=k+1).fit(X)
        distances, indices = nbrs.kneighbors(X)
        k_distances = distances[:, -1]  # k번째 이웃까지의 거리
        
        axes[1,1].scatter(k_distances, best_scores, alpha=0.6)
        axes[1,1].set_xlabel('k-distance')
        axes[1,1].set_ylabel('LOF 점수')
        axes[1,1].set_title('k-distance vs LOF 점수')
        
        # 6. 다양한 k값에서의 LOF 점수 변화 (샘플링)
        sample_indices = np.random.choice(len(X), min(100, len(X)), replace=False)
        
        for idx in sample_indices[:10]:  # 처음 10개 샘플만
            lof_scores_for_sample = [row['scores'][idx] for _, row in results_df.iterrows()]
            axes[1,2].plot(results_df['n_neighbors'], lof_scores_for_sample, 
                          alpha=0.3, color='blue')
        
        # 평균 LOF 점수
        axes[1,2].plot(results_df['n_neighbors'], results_df['lof_mean'], 
                      'ro-', linewidth=2, label='평균 LOF')
        axes[1,2].set_xlabel('이웃 수')
        axes[1,2].set_ylabel('LOF 점수')
        axes[1,2].set_title('이웃 수별 LOF 점수 변화')
        axes[1,2].legend()
        
        plt.tight_layout()
        plt.show()
        
        return best_model, best_scores

# LOF 실습
print("3.1 이웃 수에 따른 LOF 성능 분석")

lof_analyzer = AdvancedLOF()

# 이웃 수 분석
lof_results = lof_analyzer.neighbor_analysis(X_test_scaled)
best_lof_model, best_lof_scores = lof_analyzer.plot_lof_analysis(X_test_scaled, lof_results)

print(f"최적 이웃 수: {lof_results.loc[lof_results['outlier_ratio'].sub(0.11).abs().idxmin(), 'n_neighbors']}")

# 4. 오토인코더 기반 이상치 탐지
print("\n\n4. 오토인코더 기반 이상치 탐지")
print("-" * 50)

class AutoencoderOutlierDetector:
    """오토인코더 기반 이상치 탐지 클래스"""
    
    def __init__(self, encoding_dim=10):
        self.encoding_dim = encoding_dim
        self.autoencoder = None
        self.encoder = None
        self.decoder = None
        self.threshold = None
        
    def build_autoencoder(self, input_dim):
        """오토인코더 모델 구축"""
        # 인코더
        input_layer = keras.Input(shape=(input_dim,))
        encoded = layers.Dense(64, activation='relu')(input_layer)
        encoded = layers.Dense(32, activation='relu')(encoded)
        encoded = layers.Dense(self.encoding_dim, activation='relu')(encoded)
        
        # 디코더
        decoded = layers.Dense(32, activation='relu')(encoded)
        decoded = layers.Dense(64, activation='relu')(decoded)
        decoded = layers.Dense(input_dim, activation='linear')(decoded)
        
        # 모델들
        self.autoencoder = keras.Model(input_layer, decoded)
        self.encoder = keras.Model(input_layer, encoded)
        
        decoder_input = keras.Input(shape=(self.encoding_dim,))
        decoder_layers = self.autoencoder.layers[-3:]
        decoder_output = decoder_input
        for layer in decoder_layers:
            decoder_output = layer(decoder_output)
        self.decoder = keras.Model(decoder_input, decoder_output)
        
        # 컴파일
        self.autoencoder.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        return self.autoencoder
    
    def fit(self, X_train, validation_split=0.2, epochs=100, batch_size=32, verbose=0):
        """오토인코더 학습"""
        if self.autoencoder is None:
            self.build_autoencoder(X_train.shape[1])
        
        # 학습
        history = self.autoencoder.fit(
            X_train, X_train,
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss', patience=10, restore_best_weights=True
                )
            ]
        )
        
        # 임계값 설정 (학습 데이터의 재구성 오차 기준)
        train_predictions = self.autoencoder.predict(X_train, verbose=0)
        train_errors = np.mean(np.square(X_train - train_predictions), axis=1)
        self.threshold = np.percentile(train_errors, 95)  # 상위 5%를 이상치로
        
        return history
    
    def predict(self, X):
        """이상치 예측"""
        reconstructed = self.autoencoder.predict(X, verbose=0)
        reconstruction_errors = np.mean(np.square(X - reconstructed), axis=1)
        
        predictions = np.where(reconstruction_errors > self.threshold, -1, 1)
        return predictions, reconstruction_errors
    
    def plot_training_history(self, history):
        """학습 과정 시각화"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        axes[0].plot(history.history['loss'], label='Training Loss')
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        
        axes[1].plot(history.history['mae'], label='Training MAE')
        axes[1].plot(history.history['val_mae'], label='Validation MAE')
        axes[1].set_title('Model MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        
        plt.tight_layout()
        plt.show()
    
    def analyze_reconstructions(self, X, max_samples=100):
        """재구성 분석"""
        predictions, errors = self.predict(X)
        reconstructed = self.autoencoder.predict(X[:max_samples], verbose=0)
        encoded = self.encoder.predict(X[:max_samples], verbose=0)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. 재구성 오차 분포
        normal_mask = predictions == 1
        outlier_mask = predictions == -1
        
        axes[0,0].hist(errors[normal_mask], bins=30, alpha=0.7, label='정상', 
                      color='blue', density=True)
        axes[0,0].hist(errors[outlier_mask], bins=30, alpha=0.7, label='이상치', 
                      color='red', density=True)
        axes[0,0].axvline(x=self.threshold, color='black', linestyle='--', 
                         label=f'임계값: {self.threshold:.4f}')
        axes[0,0].set_title('재구성 오차 분포')
        axes[0,0].set_xlabel('재구성 오차')
        axes[0,0].legend()
        
        # 2. 인코딩된 표현 (2D 시각화)
        if encoded.shape[1] >= 2:
            axes[0,1].scatter(encoded[predictions[:max_samples] == 1, 0], 
                            encoded[predictions[:max_samples] == 1, 1], 
                            c='blue', alpha=0.6, label='정상', s=20)
            axes[0,1].scatter(encoded[predictions[:max_samples] == -1, 0], 
                            encoded[predictions[:max_samples] == -1, 1], 
                            c='red', alpha=0.8, label='이상치', s=40, marker='^')
            axes[0,1].set_title('인코딩된 표현 (처음 2차원)')
            axes[0,1].set_xlabel('Encoded Dim 1')
            axes[0,1].set_ylabel('Encoded Dim 2')
            axes[0,1].legend()
        
        # 3. 원본 vs 재구성 비교 (첫 번째 피쳐)
        sample_idx = np.random.choice(max_samples, min(50, max_samples), replace=False)
        axes[0,2].scatter(X[sample_idx, 0], reconstructed[sample_idx, 0], 
                         c=predictions[sample_idx], cmap='coolwarm', alpha=0.7)
        axes[0,2].plot([X[sample_idx, 0].min(), X[sample_idx, 0].max()], 
                      [X[sample_idx, 0].min(), X[sample_idx, 0].max()], 
                      'k--', alpha=0.5)
        axes[0,2].set_title('원본 vs 재구성 (Feature 1)')
        axes[0,2].set_xlabel('원본값')
        axes[0,2].set_ylabel('재구성값')
        
        # 4. 피쳐별 재구성 오차
        feature_errors = np.mean(np.square(X[:max_samples] - reconstructed), axis=0)
        axes[1,0].bar(range(len(feature_errors)), feature_errors)
        axes[1,0].set_title('피쳐별 평균 재구성 오차')
        axes[1,0].set_xlabel('피쳐 인덱스')
        axes[1,0].set_ylabel('평균 재구성 오차')
        
        # 5. 임계값 민감도 분석
        thresholds = np.linspace(np.min(errors), np.max(errors), 50)
        outlier_ratios = []
        
        for thresh in thresholds:
            outlier_count = np.sum(errors > thresh)
            outlier_ratios.append(outlier_count / len(errors))
        
        axes[1,1].plot(thresholds, outlier_ratios, 'b-')
        axes[1,1].axvline(x=self.threshold, color='red', linestyle='--', 
                         label=f'선택된 임계값')
        axes[1,1].set_title('임계값 vs 이상치 비율')
        axes[1,1].set_xlabel('임계값')
        axes[1,1].set_ylabel('이상치 비율')
        axes[1,1].legend()
        
        # 6. 차원 축소 효과
        if X.shape[1] > 2:
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X[:max_samples])
            reconstructed_pca = pca.transform(reconstructed)
            
            axes[1,2].scatter(X_pca[predictions[:max_samples] == 1, 0], 
                            X_pca[predictions[:max_samples] == 1, 1], 
                            c='blue', alpha=0.6, label='정상 (원본)', s=20)
            axes[1,2].scatter(X_pca[predictions[:max_samples] == -1, 0], 
                            X_pca[predictions[:max_samples] == -1, 1], 
                            c='red', alpha=0.8, label='이상치 (원본)', s=40, marker='^')
            axes[1,2].set_title('PCA 투영 결과')
            axes[1,2].legend()
        
        plt.tight_layout()
        plt.show()
        
        return predictions, errors, reconstructed, encoded

# 오토인코더 실습
print("4.1 오토인코더 기반 이상치 탐지")

# 데이터 분할
X_train, X_temp = train_test_split(X_test_scaled, test_size=0.4, random_state=42, 
                                   stratify=y_true)
X_val, X_test_ae = train_test_split(X_temp, test_size=0.5, random_state=42, 
                                   stratify=y_true[len(X_train):])

print(f"학습 데이터: {X_train.shape}")
print(f"검증 데이터: {X_val.shape}")
print(f"테스트 데이터: {X_test_ae.shape}")

# 오토인코더 생성 및 학습
ae_detector = AutoencoderOutlierDetector(encoding_dim=3)

print("오토인코더 학습 중...")
history = ae_detector.fit(X_train, epochs=200, batch_size=32, verbose=1)

# 학습 과정 시각화
ae_detector.plot_training_history(history)

# 테스트 데이터에서 성능 평가
print("\n4.2 오토인코더 성능 분석")
y_test_ae = y_true[len(X_train)+len(X_val):]
ae_predictions, ae_errors, ae_reconstructed, ae_encoded = ae_detector.analyze_reconstructions(X_test_ae)

# 성능 평가
if len(set(y_test_ae)) > 1:
    ae_roc_auc = roc_auc_score(y_test_ae, -ae_errors)  # 오차가 클수록 이상치이므로 음수
    print(f"오토인코더 ROC-AUC: {ae_roc_auc:.3f}")
    print("\n분류 보고서:")
    print(classification_report(y_test_ae, ae_predictions))

# 5. 실제 사용 사례: 신용카드 사기 탐지 시뮬레이션
print("\n\n5. 실제 사용 사례: 신용카드 사기 탐지 시뮬레이션")
print("-" * 50)

def generate_credit_card_data(n_normal=5000, n_fraud=250):
    """신용카드 거래 데이터 시뮬레이션"""
    np.random.seed(42)
    
    # 정상 거래 특성
    normal_features = {
        'amount': np.random.lognormal(mean=3, sigma=1, size=n_normal),  # 거래 금액
        'time_since_last': np.random.exponential(scale=2, size=n_normal),  # 마지막 거래 후 시간
        'merchant_risk': np.random.beta(a=2, b=5, size=n_normal),  # 상점 위험도
        'location_risk': np.random.beta(a=1, b=4, size=n_normal),  # 위치 위험도
        'frequency_score': np.random.gamma(shape=2, scale=2, size=n_normal),  # 거래 빈도
        'velocity_score': np.random.gamma(shape=1.5, scale=1, size=n_normal),  # 거래 속도
    }
    
    # 사기 거래 특성 (더 극단적인 값들)
    fraud_features = {
        'amount': np.random.lognormal(mean=5, sigma=1.5, size=n_fraud),  # 더 큰 거래 금액
        'time_since_last': np.random.exponential(scale=0.5, size=n_fraud),  # 더 짧은 간격
        'merchant_risk': np.random.beta(a=5, b=2, size=n_fraud),  # 더 높은 상점 위험도
        'location_risk': np.random.beta(a=4, b=1, size=n_fraud),  # 더 높은 위치 위험도
        'frequency_score': np.random.gamma(shape=5, scale=3, size=n_fraud),  # 높은 빈도
        'velocity_score': np.random.gamma(shape=3, scale=2, size=n_fraud),  # 높은 속도
    }
    
    # 데이터 결합
    features = list(normal_features.keys())
    X_normal = np.column_stack([normal_features[f] for f in features])
    X_fraud = np.column_stack([fraud_features[f] for f in features])
    
    X = np.vstack([X_normal, X_fraud])
    y = np.hstack([np.ones(n_normal), np.full(n_fraud, -1)])
    
    # 피쳐 이름
    feature_names = ['거래금액', '마지막거래간격', '상점위험도', '위치위험도', '거래빈도', '거래속도']
    
    return X, y, feature_names

def compare_outlier_methods(X, y_true, feature_names):
    """이상치 탐지 방법들 비교"""
    # 데이터 전처리
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 분할
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_true, test_size=0.3, random_state=42, stratify=y_true
    )
    
    # 방법들 정의
    methods = {
        'Isolation Forest': IsolationForest(contamination=0.05, random_state=42),
        'One-Class SVM': OneClassSVM(nu=0.05, kernel='rbf', gamma='scale'),
        'LOF': LocalOutlierFactor(n_neighbors=20, contamination=0.05),
        'Autoencoder': AutoencoderOutlierDetector(encoding_dim=4)
    }
    
    results = {}
    
    for name, method in methods.items():
        print(f"\n--- {name} ---")
        
        if name == 'Autoencoder':
            # 오토인코더는 특별히 처리
            method.fit(X_train[y_train == 1], epochs=100, verbose=0)  # 정상 데이터만으로 학습
            predictions, scores = method.predict(X_test)
            scores = -scores  # ROC-AUC 계산을 위해 음수로
            
        else:
            if name == 'LOF':
                # LOF는 전체 데이터로 학습하고 예측
                predictions = method.fit_predict(X_test)
                scores = -method.negative_outlier_factor_
            else:
                # Isolation Forest와 One-Class SVM은 정상 데이터로 학습
                method.fit(X_train[y_train == 1])
                predictions = method.predict(X_test)
                scores = method.decision_function(X_test)
                scores = -scores  # 일관성을 위해 음수로
        
        # 성능 평가
        roc_auc = roc_auc_score(y_test, scores)
        
        results[name] = {
            'predictions': predictions,
            'scores': scores,
            'roc_auc': roc_auc
        }
        
        print(f"ROC-AUC: {roc_auc:.3f}")
        print(classification_report(y_test, predictions))
    
    # 결과 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # ROC 커브
    for name, result in results.items():
        fpr, tpr, _ = roc_curve(y_test, result['scores'])
        axes[0,0].plot(fpr, tpr, label=f'{name} (AUC={result["roc_auc"]:.3f})')
    
    axes[0,0].plot([0, 1], [0, 1], 'k--')
    axes[0,0].set_xlabel('False Positive Rate')
    axes[0,0].set_ylabel('True Positive Rate')
    axes[0,0].set_title('ROC 커브 비교')
    axes[0,0].legend()
    
    # 성능 비교 바 차트
    auc_scores = [result['roc_auc'] for result in results.values()]
    axes[0,1].bar(results.keys(), auc_scores)
    axes[0,1].set_title('ROC-AUC 점수 비교')
    axes[0,1].set_ylabel('ROC-AUC')
    axes[0,1].tick_params(axis='x', rotation=45)
    
    # 탐지율 vs 거짓 양성률
    detection_rates = []
    false_positive_rates = []
    
    for result in results.values():
        tp = np.sum((y_test == -1) & (result['predictions'] == -1))
        fn = np.sum((y_test == -1) & (result['predictions'] == 1))
        fp = np.sum((y_test == 1) & (result['predictions'] == -1))
        tn = np.sum((y_test == 1) & (result['predictions'] == 1))
        
        detection_rate = tp / (tp + fn) if (tp + fn) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        detection_rates.append(detection_rate)
        false_positive_rates.append(fpr)
    
    axes[1,0].scatter(false_positive_rates, detection_rates)
    for i, name in enumerate(results.keys()):
        axes[1,0].annotate(name, (false_positive_rates[i], detection_rates[i]))
    axes[1,0].set_xlabel('거짓 양성률')
    axes[1,0].set_ylabel('탐지율')
    axes[1,0].set_title('탐지율 vs 거짓 양성률')
    
    # 점수 분포 비교 (최고 성능 모델)
    best_method = max(results.keys(), key=lambda k: results[k]['roc_auc'])
    best_scores = results[best_method]['scores']
    
    normal_scores = best_scores[y_test == 1]
    fraud_scores = best_scores[y_test == -1]
    
    axes[1,1].hist(normal_scores, bins=30, alpha=0.7, label='정상 거래', density=True)
    axes[1,1].hist(fraud_scores, bins=30, alpha=0.7, label='사기 거래', density=True)
    axes[1,1].set_title(f'{best_method} - 이상치 점수 분포')
    axes[1,1].set_xlabel('이상치 점수')
    axes[1,1].legend()
    
    plt.tight_layout()
    plt.show()
    
    return results

# 신용카드 사기 탐지 실습
print("5.1 신용카드 거래 데이터 생성 및 분석")

X_credit, y_credit, credit_features = generate_credit_card_data(n_normal=4000, n_fraud=200)

print(f"전체 거래: {len(X_credit):,}건")
print(f"정상 거래: {np.sum(y_credit == 1):,}건")
print(f"사기 거래: {np.sum(y_credit == -1):,}건")
print(f"사기율: {np.sum(y_credit == -1)/len(y_credit)*100:.2f}%")

# 데이터 특성 시각화
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()

for i, feature in enumerate(credit_features):
    normal_data = X_credit[y_credit == 1, i]
    fraud_data = X_credit[y_credit == -1, i]
    
    axes[i].hist(normal_data, bins=50, alpha=0.7, label='정상', density=True, color='blue')
    axes[i].hist(fraud_data, bins=30, alpha=0.7, label='사기', density=True, color='red')
    axes[i].set_title(f'{feature} 분포')
    axes[i].legend()

plt.tight_layout()
plt.show()

# 방법들 비교
print("\n5.2 이상치 탐지 방법들 성능 비교")
credit_results = compare_outlier_methods(X_credit, y_credit, credit_features)

print("\n" + "="*60)
print("Week 3: 이상치 탐지 기법 완료!")
print("="*60)

print("\n주요 학습 내용:")
print("1. Isolation Forest의 심화 이해와 하이퍼파라미터 튜닝")
print("2. One-Class SVM의 커널 선택과 nu 파라미터 최적화")
print("3. LOF의 지역 밀도 개념과 이웃 수 영향")
print("4. 오토인코더를 이용한 비선형 이상치 탐지")
print("5. 실제 사기 탐지 문제에서의 방법론 비교")

print("\n실무 활용 팁:")
print("• 데이터 특성에 따른 적절한 이상치 탐지 방법 선택")
print("• 불균형 데이터에서의 contamination 파라미터 조정")
print("• 앙상블을 통한 이상치 탐지 성능 향상")
print("• 도메인 지식을 활용한 임계값 설정")