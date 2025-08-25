"""
머신러닝 심화 과정 - Week 2: LightGBM과 CatBoost
LightGBM의 히스토그램 기반 학습, CatBoost의 범주형 특성 처리,
알고리즘 간 성능 벤치마킹, 하드웨어 최적화
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, make_regression, fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score, log_loss
)
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import catboost as cb
import xgboost as xgb
import time
import psutil
import GPUtil
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')


class LightGBMInternals:
    """LightGBM 내부 알고리즘 분석"""
    
    def __init__(self):
        """LightGBM 초기화"""
        self.histogram_bins = 255
        self.leaf_wise_growth = True
        
    def explain_histogram_algorithm(self):
        """히스토그램 기반 알고리즘 설명"""
        print("=" * 80)
        print("LightGBM 히스토그램 기반 알고리즘")
        print("=" * 80)
        
        print("\n1. 히스토그램 최적화:")
        print("   • 연속형 특성을 이산 빈으로 변환 (기본 255개)")
        print("   • 메모리 사용량 감소: O(#data) → O(#bins)")
        print("   • 계산 복잡도 감소: O(#data × #features) → O(#bins × #features)")
        
        print("\n2. Leaf-wise (Best-first) 트리 성장:")
        print("   • Level-wise 대신 손실 감소가 가장 큰 리프 분할")
        print("   • 더 깊은 트리와 더 나은 정확도")
        print("   • 과적합 위험 → max_depth 제한 필요")
        
        print("\n3. GOSS (Gradient-based One-Side Sampling):")
        print("   • 큰 그래디언트 샘플 유지 (정보량 많음)")
        print("   • 작은 그래디언트 샘플 일부만 랜덤 샘플링")
        print("   • 정보 손실 최소화하며 훈련 속도 향상")
        
        print("\n4. EFB (Exclusive Feature Bundling):")
        print("   • 상호 배타적 특성들을 번들로 묶기")
        print("   • 희소 데이터에서 특히 효과적")
        print("   • 특성 수 감소 → 계산 속도 향상")
        
        return self._demonstrate_histogram_binning()
    
    def _demonstrate_histogram_binning(self):
        """히스토그램 비닝 시연"""
        np.random.seed(42)
        
        # 연속형 데이터 생성
        continuous_data = np.random.normal(100, 15, 10000)
        
        # 히스토그램 비닝
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # 원본 데이터
        axes[0].hist(continuous_data, bins=100, alpha=0.7, edgecolor='black')
        axes[0].set_title('Original Continuous Data')
        axes[0].set_xlabel('Value')
        axes[0].set_ylabel('Frequency')
        
        # 255 bins (LightGBM 기본)
        hist_255, bins_255 = np.histogram(continuous_data, bins=255)
        axes[1].bar(range(len(hist_255)), hist_255, width=1.0)
        axes[1].set_title('Histogram with 255 bins (LightGBM)')
        axes[1].set_xlabel('Bin Index')
        axes[1].set_ylabel('Count')
        
        # 32 bins (메모리 최적화)
        hist_32, bins_32 = np.histogram(continuous_data, bins=32)
        axes[2].bar(range(len(hist_32)), hist_32, width=1.0)
        axes[2].set_title('Histogram with 32 bins (Memory Optimized)')
        axes[2].set_xlabel('Bin Index')
        axes[2].set_ylabel('Count')
        
        plt.tight_layout()
        plt.show()
        
        # 메모리 사용량 비교
        print("\n메모리 사용량 비교:")
        print(f"  원본 (float64): {continuous_data.nbytes:,} bytes")
        print(f"  255 bins (uint8): {len(continuous_data):,} bytes")
        print(f"  32 bins (uint8): {len(continuous_data):,} bytes")
        print(f"  메모리 절감: {continuous_data.nbytes / len(continuous_data):.1f}x")
        
        return hist_255, hist_32
    
    def demonstrate_leaf_wise_growth(self):
        """Leaf-wise 트리 성장 시연"""
        print("\n" + "=" * 80)
        print("Leaf-wise vs Level-wise 트리 성장")
        print("=" * 80)
        
        # 간단한 데이터셋 생성
        X, y = make_classification(
            n_samples=1000, n_features=10, n_informative=8,
            random_state=42
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # LightGBM (Leaf-wise)
        lgb_model = lgb.LGBMClassifier(
            num_leaves=31,
            max_depth=-1,  # 무제한
            n_estimators=100,
            learning_rate=0.1,
            random_state=42,
            verbosity=-1
        )
        
        start_time = time.time()
        lgb_model.fit(X_train, y_train)
        lgb_time = time.time() - start_time
        lgb_pred = lgb_model.predict(X_test)
        lgb_acc = accuracy_score(y_test, lgb_pred)
        
        # XGBoost (Level-wise)
        xgb_model = xgb.XGBClassifier(
            max_depth=5,
            n_estimators=100,
            learning_rate=0.1,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        
        start_time = time.time()
        xgb_model.fit(X_train, y_train)
        xgb_time = time.time() - start_time
        xgb_pred = xgb_model.predict(X_test)
        xgb_acc = accuracy_score(y_test, xgb_pred)
        
        print("\n성능 비교:")
        print(f"  LightGBM (Leaf-wise):")
        print(f"    - 훈련 시간: {lgb_time:.4f}초")
        print(f"    - 정확도: {lgb_acc:.4f}")
        print(f"  XGBoost (Level-wise):")
        print(f"    - 훈련 시간: {xgb_time:.4f}초")
        print(f"    - 정확도: {xgb_acc:.4f}")
        
        return lgb_model, xgb_model
    
    def implement_goss(self, X, y, top_rate=0.2, other_rate=0.1):
        """GOSS (Gradient-based One-Side Sampling) 구현"""
        print("\n" + "=" * 80)
        print("GOSS 구현")
        print("=" * 80)
        
        # 간단한 그래디언트 계산 (회귀 가정)
        # 실제로는 현재 모델의 예측값 필요
        initial_prediction = np.mean(y)
        gradients = y - initial_prediction
        abs_gradients = np.abs(gradients)
        
        # 샘플 인덱스
        n_samples = len(X)
        indices = np.arange(n_samples)
        
        # 그래디언트 크기로 정렬
        sorted_indices = indices[np.argsort(abs_gradients)[::-1]]
        
        # Top samples (큰 그래디언트)
        n_top = int(top_rate * n_samples)
        top_indices = sorted_indices[:n_top]
        
        # Other samples (작은 그래디언트에서 랜덤 샘플링)
        other_indices = sorted_indices[n_top:]
        n_other_sample = int(other_rate * len(other_indices))
        other_sampled = np.random.choice(other_indices, n_other_sample, replace=False)
        
        # 최종 샘플
        selected_indices = np.concatenate([top_indices, other_sampled])
        
        # 가중치 계산 (샘플링된 작은 그래디언트 보정)
        weights = np.ones(len(selected_indices))
        amplify_factor = (1 - top_rate) / other_rate
        weights[n_top:] *= amplify_factor
        
        print(f"원본 샘플 수: {n_samples}")
        print(f"선택된 샘플 수: {len(selected_indices)} ({len(selected_indices)/n_samples*100:.1f}%)")
        print(f"  - Top samples: {n_top}")
        print(f"  - Other samples: {n_other_sample}")
        print(f"  - Amplification factor: {amplify_factor:.2f}")
        
        return X[selected_indices], y[selected_indices], weights


class CatBoostInternals:
    """CatBoost 내부 알고리즘 분석"""
    
    def __init__(self):
        """CatBoost 초기화"""
        self.cat_features = []
        self.ordered_boosting = True
        
    def explain_categorical_encoding(self):
        """범주형 특성 인코딩 설명"""
        print("=" * 80)
        print("CatBoost 범주형 특성 처리")
        print("=" * 80)
        
        print("\n1. Target Statistics (TS) 인코딩:")
        print("   • 타겟 통계 기반 인코딩")
        print("   • 순서를 고려한 인코딩으로 데이터 누수 방지")
        print("   • TSᵢ = (Σⱼ<ᵢ[xⱼ=xᵢ]·yⱼ + α·P) / (Σⱼ<ᵢ[xⱼ=xᵢ] + α)")
        
        print("\n2. Ordered Boosting:")
        print("   • 각 샘플에 대해 독립적인 모델 구축")
        print("   • 예측 시프트 문제 해결")
        print("   • 훈련 시간 증가 but 일반화 성능 향상")
        
        print("\n3. 조합 특성 (Combination Features):")
        print("   • 범주형 특성 간 자동 조합")
        print("   • 고차원 상호작용 포착")
        print("   • max_ctr_complexity 파라미터로 제어")
        
        print("\n4. Symmetric Trees:")
        print("   • 대칭 트리 구조 사용")
        print("   • 모든 레벨에서 동일한 분할 사용")
        print("   • 과적합 감소, 예측 속도 향상")
        
        return self._demonstrate_target_encoding()
    
    def _demonstrate_target_encoding(self):
        """타겟 인코딩 시연"""
        np.random.seed(42)
        
        # 범주형 데이터 생성
        n_samples = 1000
        categories = ['A', 'B', 'C', 'D', 'E']
        cat_feature = np.random.choice(categories, n_samples)
        
        # 타겟 (범주별로 다른 평균)
        target_means = {'A': 0.2, 'B': 0.4, 'C': 0.6, 'D': 0.8, 'E': 0.3}
        target = np.array([
            np.random.binomial(1, target_means[cat]) for cat in cat_feature
        ])
        
        # 순서 무작위화
        random_order = np.random.permutation(n_samples)
        cat_feature = cat_feature[random_order]
        target = target[random_order]
        
        # Target Statistics 인코딩 (간단한 버전)
        encoded_values = []
        prior = np.mean(target)  # 전체 평균
        alpha = 10  # 정규화 파라미터
        
        for i in range(n_samples):
            # i 이전의 같은 범주 샘플들
            same_cat_mask = cat_feature[:i] == cat_feature[i]
            
            if np.sum(same_cat_mask) == 0:
                # 이전에 같은 범주가 없으면 prior 사용
                encoded_values.append(prior)
            else:
                # Target Statistics 계산
                numerator = np.sum(target[:i][same_cat_mask]) + alpha * prior
                denominator = np.sum(same_cat_mask) + alpha
                encoded_values.append(numerator / denominator)
        
        encoded_values = np.array(encoded_values)
        
        # 시각화
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # 원본 범주별 타겟 평균
        df = pd.DataFrame({'category': cat_feature, 'target': target})
        cat_means = df.groupby('category')['target'].mean().sort_index()
        
        axes[0].bar(cat_means.index, cat_means.values)
        axes[0].set_title('Original Category Target Means')
        axes[0].set_xlabel('Category')
        axes[0].set_ylabel('Mean Target')
        
        # 인코딩된 값 분포
        for cat in categories:
            mask = cat_feature == cat
            axes[1].scatter(
                np.where(mask)[0][:100],  # 처음 100개만
                encoded_values[mask][:100],
                label=cat, alpha=0.5, s=10
            )
        
        axes[1].set_title('Target Statistics Encoded Values')
        axes[1].set_xlabel('Sample Index')
        axes[1].set_ylabel('Encoded Value')
        axes[1].legend()
        
        plt.tight_layout()
        plt.show()
        
        print("\n인코딩 결과:")
        print(f"  원본 범주 고유값: {len(categories)}")
        print(f"  인코딩된 값 범위: [{encoded_values.min():.3f}, {encoded_values.max():.3f}]")
        print(f"  인코딩된 값 평균: {encoded_values.mean():.3f}")
        
        return encoded_values
    
    def demonstrate_ordered_boosting(self):
        """Ordered Boosting 시연"""
        print("\n" + "=" * 80)
        print("Ordered Boosting vs Plain Boosting")
        print("=" * 80)
        
        # 데이터 생성
        X, y = make_classification(
            n_samples=1000, n_features=10, n_informative=8,
            random_state=42
        )
        
        # 범주형 특성 추가
        cat_feature = np.random.choice(['cat_A', 'cat_B', 'cat_C'], len(X))
        X_with_cat = np.column_stack([X, cat_feature.reshape(-1, 1)])
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_with_cat, y, test_size=0.2, random_state=42
        )
        
        # DataFrame 변환
        feature_names = [f'num_{i}' for i in range(X.shape[1])] + ['cat_feature']
        train_df = pd.DataFrame(X_train, columns=feature_names)
        test_df = pd.DataFrame(X_test, columns=feature_names)
        
        # Ordered Boosting
        model_ordered = cb.CatBoostClassifier(
            iterations=100,
            learning_rate=0.1,
            depth=6,
            boosting_type='Ordered',
            cat_features=['cat_feature'],
            verbose=False,
            random_state=42
        )
        
        start_time = time.time()
        model_ordered.fit(train_df, y_train)
        ordered_time = time.time() - start_time
        ordered_pred = model_ordered.predict(test_df)
        ordered_acc = accuracy_score(y_test, ordered_pred)
        
        # Plain Boosting
        model_plain = cb.CatBoostClassifier(
            iterations=100,
            learning_rate=0.1,
            depth=6,
            boosting_type='Plain',
            cat_features=['cat_feature'],
            verbose=False,
            random_state=42
        )
        
        start_time = time.time()
        model_plain.fit(train_df, y_train)
        plain_time = time.time() - start_time
        plain_pred = model_plain.predict(test_df)
        plain_acc = accuracy_score(y_test, plain_pred)
        
        print("\n성능 비교:")
        print(f"  Ordered Boosting:")
        print(f"    - 훈련 시간: {ordered_time:.4f}초")
        print(f"    - 정확도: {ordered_acc:.4f}")
        print(f"  Plain Boosting:")
        print(f"    - 훈련 시간: {plain_time:.4f}초")
        print(f"    - 정확도: {plain_acc:.4f}")
        
        return model_ordered, model_plain


class AlgorithmBenchmarking:
    """알고리즘 간 성능 벤치마킹"""
    
    def __init__(self):
        """벤치마킹 초기화"""
        self.results = {}
        
    def comprehensive_benchmark(self, dataset_type='classification'):
        """종합적인 벤치마크"""
        print("=" * 80)
        print(f"종합 벤치마크 - {dataset_type}")
        print("=" * 80)
        
        # 데이터 생성
        if dataset_type == 'classification':
            X, y = make_classification(
                n_samples=10000, n_features=50, n_informative=30,
                n_redundant=10, n_clusters_per_class=2,
                random_state=42
            )
            metric_name = 'Accuracy'
            metric_func = accuracy_score
        else:
            X, y = make_regression(
                n_samples=10000, n_features=50, n_informative=30,
                random_state=42
            )
            metric_name = 'R2 Score'
            metric_func = r2_score
        
        # 범주형 특성 추가
        n_cat_features = 5
        cat_features = []
        for i in range(n_cat_features):
            cat_feature = np.random.choice(
                [f'cat_{i}_{j}' for j in range(np.random.randint(3, 10))],
                len(X)
            )
            cat_features.append(cat_feature)
        
        cat_array = np.column_stack(cat_features)
        X_with_cat = np.column_stack([X, cat_array])
        
        # DataFrame 생성
        feature_names = [f'num_{i}' for i in range(X.shape[1])]
        feature_names += [f'cat_{i}' for i in range(n_cat_features)]
        df = pd.DataFrame(X_with_cat, columns=feature_names)
        
        # 훈련/테스트 분할
        X_train, X_test, y_train, y_test = train_test_split(
            df, y, test_size=0.2, random_state=42
        )
        
        results = {}
        
        # 1. XGBoost
        print("\n1. XGBoost 훈련 중...")
        if dataset_type == 'classification':
            xgb_model = xgb.XGBClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                random_state=42, use_label_encoder=False, eval_metric='logloss'
            )
        else:
            xgb_model = xgb.XGBRegressor(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                random_state=42
            )
        
        # 범주형 변수 인코딩 (XGBoost는 자동 처리 안함)
        X_train_xgb = X_train.copy()
        X_test_xgb = X_test.copy()
        
        for col in [f'cat_{i}' for i in range(n_cat_features)]:
            le = LabelEncoder()
            X_train_xgb[col] = le.fit_transform(X_train_xgb[col])
            X_test_xgb[col] = le.transform(X_test_xgb[col])
        
        start_time = time.time()
        xgb_model.fit(X_train_xgb, y_train)
        xgb_time = time.time() - start_time
        
        xgb_pred = xgb_model.predict(X_test_xgb)
        xgb_score = metric_func(y_test, xgb_pred)
        
        # 메모리 사용량
        xgb_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB
        
        results['XGBoost'] = {
            'time': xgb_time,
            'score': xgb_score,
            'memory': xgb_memory
        }
        
        # 2. LightGBM
        print("2. LightGBM 훈련 중...")
        if dataset_type == 'classification':
            lgb_model = lgb.LGBMClassifier(
                n_estimators=100, num_leaves=31, learning_rate=0.1,
                random_state=42, verbosity=-1
            )
        else:
            lgb_model = lgb.LGBMRegressor(
                n_estimators=100, num_leaves=31, learning_rate=0.1,
                random_state=42, verbosity=-1
            )
        
        # LightGBM도 범주형 인코딩 필요
        X_train_lgb = X_train_xgb.copy()
        X_test_lgb = X_test_xgb.copy()
        
        start_time = time.time()
        lgb_model.fit(X_train_lgb, y_train)
        lgb_time = time.time() - start_time
        
        lgb_pred = lgb_model.predict(X_test_lgb)
        lgb_score = metric_func(y_test, lgb_pred)
        
        lgb_memory = psutil.Process().memory_info().rss / 1024 / 1024
        
        results['LightGBM'] = {
            'time': lgb_time,
            'score': lgb_score,
            'memory': lgb_memory
        }
        
        # 3. CatBoost
        print("3. CatBoost 훈련 중...")
        cat_features_indices = [f'cat_{i}' for i in range(n_cat_features)]
        
        if dataset_type == 'classification':
            cb_model = cb.CatBoostClassifier(
                iterations=100, depth=6, learning_rate=0.1,
                cat_features=cat_features_indices,
                verbose=False, random_state=42
            )
        else:
            cb_model = cb.CatBoostRegressor(
                iterations=100, depth=6, learning_rate=0.1,
                cat_features=cat_features_indices,
                verbose=False, random_state=42
            )
        
        start_time = time.time()
        cb_model.fit(X_train, y_train)
        cb_time = time.time() - start_time
        
        cb_pred = cb_model.predict(X_test)
        cb_score = metric_func(y_test, cb_pred)
        
        cb_memory = psutil.Process().memory_info().rss / 1024 / 1024
        
        results['CatBoost'] = {
            'time': cb_time,
            'score': cb_score,
            'memory': cb_memory
        }
        
        # 결과 출력
        self._print_benchmark_results(results, metric_name)
        
        # 시각화
        self._plot_benchmark_results(results, metric_name)
        
        self.results = results
        return results
    
    def _print_benchmark_results(self, results, metric_name):
        """벤치마크 결과 출력"""
        print("\n" + "=" * 60)
        print("벤치마크 결과")
        print("=" * 60)
        
        # 테이블 형식으로 출력
        print(f"{'Algorithm':<12} {'Time (s)':<12} {metric_name:<12} {'Memory (MB)':<12}")
        print("-" * 48)
        
        for algo, metrics in results.items():
            print(f"{algo:<12} {metrics['time']:<12.4f} {metrics['score']:<12.4f} {metrics['memory']:<12.2f}")
        
        # 최고 성능 찾기
        best_time = min(results.items(), key=lambda x: x[1]['time'])
        best_score = max(results.items(), key=lambda x: x[1]['score'])
        best_memory = min(results.items(), key=lambda x: x[1]['memory'])
        
        print("\n최고 성능:")
        print(f"  가장 빠름: {best_time[0]} ({best_time[1]['time']:.4f}초)")
        print(f"  가장 정확: {best_score[0]} ({best_score[1]['score']:.4f})")
        print(f"  메모리 효율: {best_memory[0]} ({best_memory[1]['memory']:.2f}MB)")
    
    def _plot_benchmark_results(self, results, metric_name):
        """벤치마크 결과 시각화"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        algorithms = list(results.keys())
        times = [results[algo]['time'] for algo in algorithms]
        scores = [results[algo]['score'] for algo in algorithms]
        memories = [results[algo]['memory'] for algo in algorithms]
        
        # 훈련 시간
        axes[0].bar(algorithms, times, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[0].set_title('Training Time')
        axes[0].set_ylabel('Time (seconds)')
        axes[0].grid(True, alpha=0.3)
        
        # 성능 점수
        axes[1].bar(algorithms, scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[1].set_title(f'{metric_name}')
        axes[1].set_ylabel('Score')
        axes[1].grid(True, alpha=0.3)
        
        # 메모리 사용량
        axes[2].bar(algorithms, memories, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[2].set_title('Memory Usage')
        axes[2].set_ylabel('Memory (MB)')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


class HardwareOptimization:
    """하드웨어 최적화"""
    
    def __init__(self):
        """하드웨어 정보 초기화"""
        self.cpu_count = psutil.cpu_count()
        self.memory_gb = psutil.virtual_memory().total / (1024**3)
        self.gpu_available = self._check_gpu()
    
    def _check_gpu(self):
        """GPU 사용 가능 여부 확인"""
        try:
            gpus = GPUtil.getGPUs()
            return len(gpus) > 0
        except:
            return False
    
    def optimize_for_hardware(self):
        """하드웨어별 최적화 가이드"""
        print("=" * 80)
        print("하드웨어 최적화 가이드")
        print("=" * 80)
        
        print(f"\n시스템 정보:")
        print(f"  CPU 코어: {self.cpu_count}")
        print(f"  메모리: {self.memory_gb:.1f}GB")
        print(f"  GPU: {'사용 가능' if self.gpu_available else '사용 불가'}")
        
        print("\n1. CPU 최적화:")
        print(f"  • n_jobs = {self.cpu_count - 1} (1개 코어는 시스템용)")
        print(f"  • 대용량 데이터: histogram 방식 사용")
        print(f"  • LightGBM: force_row_wise=False, force_col_wise=False")
        
        print("\n2. 메모리 최적화:")
        if self.memory_gb < 8:
            print("  • 저메모리 모드 권장")
            print("  • max_bin을 줄여 메모리 사용량 감소 (255 → 63)")
            print("  • subsample < 1.0으로 데이터 샘플링")
        else:
            print("  • 충분한 메모리 - 기본 설정 사용 가능")
            print("  • two_round=True로 자동 메모리 최적화")
        
        print("\n3. GPU 최적화:")
        if self.gpu_available:
            print("  • tree_method='gpu_hist' (XGBoost)")
            print("  • device='gpu' (LightGBM)")
            print("  • task_type='GPU' (CatBoost)")
            
            # GPU 정보
            gpus = GPUtil.getGPUs()
            for i, gpu in enumerate(gpus):
                print(f"  • GPU {i}: {gpu.name}, {gpu.memoryTotal}MB")
        else:
            print("  • GPU 사용 불가 - CPU 최적화에 집중")
        
        return self._benchmark_cpu_vs_gpu()
    
    def _benchmark_cpu_vs_gpu(self):
        """CPU vs GPU 성능 비교"""
        if not self.gpu_available:
            print("\nGPU를 사용할 수 없어 CPU만 테스트합니다.")
            return None
        
        print("\n" + "=" * 80)
        print("CPU vs GPU 성능 비교")
        print("=" * 80)
        
        # 대용량 데이터 생성
        n_samples = 50000
        n_features = 100
        
        X, y = make_classification(
            n_samples=n_samples, n_features=n_features,
            n_informative=50, random_state=42
        )
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        results = {}
        
        # CPU 버전
        print("\nCPU 훈련 중...")
        for name, model_class, params_cpu in [
            ('XGBoost', xgb.XGBClassifier, {
                'n_estimators': 100,
                'max_depth': 8,
                'tree_method': 'hist',
                'predictor': 'cpu_predictor',
                'n_jobs': self.cpu_count - 1,
                'random_state': 42,
                'use_label_encoder': False,
                'eval_metric': 'logloss'
            }),
            ('LightGBM', lgb.LGBMClassifier, {
                'n_estimators': 100,
                'num_leaves': 127,
                'device': 'cpu',
                'n_jobs': self.cpu_count - 1,
                'random_state': 42,
                'verbosity': -1
            }),
            ('CatBoost', cb.CatBoostClassifier, {
                'iterations': 100,
                'depth': 8,
                'task_type': 'CPU',
                'thread_count': self.cpu_count - 1,
                'random_state': 42,
                'verbose': False
            })
        ]:
            model = model_class(**params_cpu)
            start_time = time.time()
            model.fit(X_train, y_train)
            cpu_time = time.time() - start_time
            
            results[f'{name}_CPU'] = cpu_time
            print(f"  {name} CPU: {cpu_time:.2f}초")
        
        # GPU 버전
        print("\nGPU 훈련 중...")
        for name, model_class, params_gpu in [
            ('XGBoost', xgb.XGBClassifier, {
                'n_estimators': 100,
                'max_depth': 8,
                'tree_method': 'gpu_hist',
                'predictor': 'gpu_predictor',
                'gpu_id': 0,
                'random_state': 42,
                'use_label_encoder': False,
                'eval_metric': 'logloss'
            }),
            ('LightGBM', lgb.LGBMClassifier, {
                'n_estimators': 100,
                'num_leaves': 127,
                'device': 'gpu',
                'gpu_platform_id': 0,
                'gpu_device_id': 0,
                'random_state': 42,
                'verbosity': -1
            }),
            ('CatBoost', cb.CatBoostClassifier, {
                'iterations': 100,
                'depth': 8,
                'task_type': 'GPU',
                'devices': '0',
                'random_state': 42,
                'verbose': False
            })
        ]:
            try:
                model = model_class(**params_gpu)
                start_time = time.time()
                model.fit(X_train, y_train)
                gpu_time = time.time() - start_time
                
                results[f'{name}_GPU'] = gpu_time
                print(f"  {name} GPU: {gpu_time:.2f}초")
                
                # 속도 향상 계산
                cpu_time = results[f'{name}_CPU']
                speedup = cpu_time / gpu_time
                print(f"    → {speedup:.2f}x 속도 향상")
            except Exception as e:
                print(f"  {name} GPU 실행 실패: {e}")
        
        return results


class AdvancedTechniques:
    """고급 기법들"""
    
    def early_stopping_comparison(self):
        """조기 종료 비교"""
        print("=" * 80)
        print("조기 종료 (Early Stopping) 비교")
        print("=" * 80)
        
        # 데이터 생성
        X, y = make_classification(
            n_samples=5000, n_features=30, n_informative=20,
            random_state=42
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        results = {}
        
        # XGBoost
        print("\n1. XGBoost Early Stopping:")
        xgb_model = xgb.XGBClassifier(
            n_estimators=1000,
            learning_rate=0.1,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=50,
            verbose=False
        )
        
        print(f"  최적 라운드: {xgb_model.best_iteration}")
        print(f"  최적 점수: {xgb_model.best_score:.4f}")
        
        results['XGBoost'] = {
            'best_iteration': xgb_model.best_iteration,
            'best_score': xgb_model.best_score
        }
        
        # LightGBM
        print("\n2. LightGBM Early Stopping:")
        lgb_model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.1,
            random_state=42,
            verbosity=-1
        )
        
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
        )
        
        print(f"  최적 라운드: {lgb_model.best_iteration_}")
        print(f"  최적 점수: {lgb_model.best_score_['valid_0']['binary_logloss']:.4f}")
        
        results['LightGBM'] = {
            'best_iteration': lgb_model.best_iteration_,
            'best_score': lgb_model.best_score_['valid_0']['binary_logloss']
        }
        
        # CatBoost
        print("\n3. CatBoost Early Stopping:")
        cb_model = cb.CatBoostClassifier(
            iterations=1000,
            learning_rate=0.1,
            random_state=42,
            verbose=False,
            early_stopping_rounds=50
        )
        
        cb_model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val)
        )
        
        print(f"  최적 라운드: {cb_model.best_iteration_}")
        print(f"  최적 점수: {cb_model.best_score_['validation']['Logloss']:.4f}")
        
        results['CatBoost'] = {
            'best_iteration': cb_model.best_iteration_,
            'best_score': cb_model.best_score_['validation']['Logloss']
        }
        
        # 시각화
        self._plot_early_stopping_results(results)
        
        return results
    
    def _plot_early_stopping_results(self, results):
        """조기 종료 결과 시각화"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        algorithms = list(results.keys())
        iterations = [results[algo]['best_iteration'] for algo in algorithms]
        scores = [results[algo]['best_score'] for algo in algorithms]
        
        x = np.arange(len(algorithms))
        width = 0.35
        
        ax2 = ax.twinx()
        
        bars1 = ax.bar(x - width/2, iterations, width, label='Best Iteration', color='#4ECDC4')
        bars2 = ax2.bar(x + width/2, scores, width, label='Best Score', color='#FF6B6B')
        
        ax.set_xlabel('Algorithm')
        ax.set_ylabel('Best Iteration', color='#4ECDC4')
        ax2.set_ylabel('Best Score (Loss)', color='#FF6B6B')
        ax.set_xticks(x)
        ax.set_xticklabels(algorithms)
        
        ax.tick_params(axis='y', labelcolor='#4ECDC4')
        ax2.tick_params(axis='y', labelcolor='#FF6B6B')
        
        ax.legend(loc='upper left')
        ax2.legend(loc='upper right')
        
        plt.title('Early Stopping Comparison')
        plt.tight_layout()
        plt.show()


def demonstrate_lightgbm_catboost():
    """LightGBM과 CatBoost 전체 시연"""
    print("=" * 80)
    print("Week 2: LightGBM과 CatBoost")
    print("=" * 80)
    
    # 1. LightGBM 내부 알고리즘
    print("\n### 1. LightGBM 히스토그램 기반 알고리즘 ###")
    lgb_internals = LightGBMInternals()
    lgb_internals.explain_histogram_algorithm()
    lgb_internals.demonstrate_leaf_wise_growth()
    lgb_internals.implement_goss(
        np.random.randn(1000, 10),
        np.random.randn(1000)
    )
    
    # 2. CatBoost 범주형 처리
    print("\n### 2. CatBoost 범주형 특성 처리 ###")
    cb_internals = CatBoostInternals()
    cb_internals.explain_categorical_encoding()
    cb_internals.demonstrate_ordered_boosting()
    
    # 3. 알고리즘 벤치마킹
    print("\n### 3. 알고리즘 간 성능 벤치마킹 ###")
    benchmarker = AlgorithmBenchmarking()
    benchmarker.comprehensive_benchmark('classification')
    benchmarker.comprehensive_benchmark('regression')
    
    # 4. 하드웨어 최적화
    print("\n### 4. 하드웨어 최적화 ###")
    hw_optimizer = HardwareOptimization()
    hw_optimizer.optimize_for_hardware()
    
    # 5. 고급 기법
    print("\n### 5. 고급 기법 ###")
    advanced = AdvancedTechniques()
    advanced.early_stopping_comparison()
    
    print("\n" + "=" * 80)
    print("Week 2: LightGBM과 CatBoost 완료!")
    print("다음 주차: AutoML과 신경 구조 탐색")
    print("=" * 80)


if __name__ == "__main__":
    # 전체 시연 실행
    demonstrate_lightgbm_catboost()