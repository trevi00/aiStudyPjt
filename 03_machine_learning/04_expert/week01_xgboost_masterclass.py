"""
머신러닝 심화 과정 - Week 1: XGBoost 마스터클래스
XGBoost의 내부 알고리즘, 고급 매개변수 튜닝, 분산 훈련 등을 다룹니다.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
import xgboost as xgb
from xgboost import XGBClassifier, XGBRegressor, XGBRanker
import optuna
from typing import Dict, List, Tuple, Optional, Callable, Any
import warnings
warnings.filterwarnings('ignore')


class XGBoostInternals:
    """XGBoost 내부 알고리즘 분석"""
    
    def __init__(self):
        """XGBoost 내부 구조 초기화"""
        self.tree_structure = []
        self.gain_history = []
        self.leaf_weights = []
    
    def explain_boosting_algorithm(self):
        """그래디언트 부스팅 알고리즘 설명"""
        print("=" * 80)
        print("XGBoost 알고리즘 내부 구조")
        print("=" * 80)
        
        print("\n1. 목적 함수 (Objective Function):")
        print("   L(θ) = Σ l(yi, ŷi) + Σ Ω(fk)")
        print("   - l: 손실 함수 (training loss)")
        print("   - Ω: 정규화 항 (complexity penalty)")
        
        print("\n2. 테일러 근사 (Taylor Approximation):")
        print("   L(t) ≈ Σ [gi*ft(xi) + (1/2)*hi*ft²(xi)] + Ω(ft)")
        print("   - gi: 1차 그래디언트")
        print("   - hi: 2차 그래디언트 (헤시안)")
        
        print("\n3. 최적 리프 가중치:")
        print("   wj* = -Σ(gi) / (Σ(hi) + λ)")
        print("   - λ: L2 정규화 매개변수")
        
        print("\n4. 정보 이득 (Information Gain):")
        print("   Gain = (1/2) * [GL²/(HL+λ) + GR²/(HR+λ) - (GL+GR)²/(HL+HR+λ)] - γ")
        print("   - γ: 최소 손실 감소 (gamma)")
        
        return self._create_gradient_boosting_demo()
    
    def _create_gradient_boosting_demo(self):
        """그래디언트 부스팅 과정 시연"""
        np.random.seed(42)
        
        # 간단한 데이터 생성
        X = np.linspace(0, 10, 100).reshape(-1, 1)
        y = np.sin(X).ravel() + np.random.normal(0, 0.1, X.shape[0])
        
        # 부스팅 과정 시각화
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.ravel()
        
        # 초기 예측 (평균)
        predictions = np.full_like(y, np.mean(y))
        learning_rate = 0.1
        
        for i in range(6):
            # 잔차 계산
            residuals = y - predictions
            
            # 간단한 트리 피팅 (실제 XGBoost는 더 복잡)
            tree = XGBRegressor(
                n_estimators=1,
                max_depth=3,
                learning_rate=1.0
            )
            tree.fit(X, residuals)
            
            # 예측 업데이트
            predictions += learning_rate * tree.predict(X)
            
            # 시각화
            axes[i].scatter(X, y, alpha=0.3, label='True')
            axes[i].plot(X, predictions, 'r-', label='Prediction')
            axes[i].set_title(f'Iteration {i+1}')
            axes[i].legend()
            
            # MSE 계산
            mse = mean_squared_error(y, predictions)
            axes[i].text(0.02, 0.95, f'MSE: {mse:.4f}', 
                        transform=axes[i].transAxes,
                        verticalalignment='top')
        
        plt.tight_layout()
        plt.suptitle('XGBoost Gradient Boosting Process', y=1.02)
        plt.show()
        
        return predictions
    
    def analyze_tree_structure(self, model: xgb.Booster, tree_index: int = 0):
        """트리 구조 분석"""
        print(f"\n트리 {tree_index} 구조 분석:")
        print("-" * 50)
        
        # 트리 덤프
        tree_dump = model.get_dump()[tree_index]
        print("트리 덤프 (처음 500자):")
        print(tree_dump[:500])
        
        # 트리 통계
        trees_df = model.trees_to_dataframe()
        tree_data = trees_df[trees_df['Tree'] == tree_index]
        
        print(f"\n트리 통계:")
        print(f"  노드 수: {len(tree_data)}")
        print(f"  리프 수: {len(tree_data[tree_data['Feature'] == 'Leaf'])}")
        print(f"  최대 깊이: {tree_data['Depth'].max()}")
        
        # 특성 중요도
        if 'Split' in tree_data.columns:
            feature_splits = tree_data[tree_data['Feature'] != 'Leaf']['Feature'].value_counts()
            print(f"\n특성별 분할 횟수:")
            for feat, count in feature_splits.head().items():
                print(f"  {feat}: {count}")
        
        return tree_data


class AdvancedParameterTuning:
    """고급 매개변수 튜닝"""
    
    def __init__(self):
        """튜닝 설정 초기화"""
        self.best_params = {}
        self.tuning_history = []
    
    def explain_parameters(self):
        """XGBoost 주요 매개변수 설명"""
        print("\n" + "=" * 80)
        print("XGBoost 고급 매개변수 가이드")
        print("=" * 80)
        
        parameters = {
            "트리 매개변수": {
                "max_depth": "트리 최대 깊이 (기본: 6)",
                "min_child_weight": "자식 노드 최소 가중치 합 (기본: 1)",
                "gamma": "노드 분할 최소 손실 감소 (기본: 0)",
                "subsample": "행 샘플링 비율 (기본: 1)",
                "colsample_bytree": "트리별 열 샘플링 (기본: 1)",
                "colsample_bylevel": "레벨별 열 샘플링 (기본: 1)",
                "colsample_bynode": "노드별 열 샘플링 (기본: 1)"
            },
            "정규화 매개변수": {
                "alpha": "L1 정규화 (기본: 0)",
                "lambda": "L2 정규화 (기본: 1)",
                "max_delta_step": "리프 가중치 최대 변화량 (기본: 0)"
            },
            "학습 매개변수": {
                "learning_rate": "학습률 (기본: 0.3)",
                "n_estimators": "부스팅 라운드 수 (기본: 100)",
                "objective": "목적 함수",
                "eval_metric": "평가 지표"
            },
            "하드웨어 매개변수": {
                "tree_method": "트리 구축 방법 (hist, gpu_hist)",
                "predictor": "예측 알고리즘 (cpu_predictor, gpu_predictor)",
                "n_jobs": "병렬 스레드 수",
                "gpu_id": "GPU 장치 ID"
            }
        }
        
        for category, params in parameters.items():
            print(f"\n{category}:")
            for param, desc in params.items():
                print(f"  • {param}: {desc}")
        
        return parameters
    
    def optuna_optimization(self, X_train, y_train, X_val, y_val, 
                           task_type='classification', n_trials=100):
        """Optuna를 사용한 하이퍼파라미터 최적화"""
        print("\n" + "=" * 80)
        print("Optuna 베이지안 최적화")
        print("=" * 80)
        
        def objective(trial):
            """최적화 목적 함수"""
            params = {
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'gamma': trial.suggest_float('gamma', 0, 1.0),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'alpha': trial.suggest_float('alpha', 0, 1.0),
                'lambda': trial.suggest_float('lambda', 0, 3.0),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'n_estimators': trial.suggest_int('n_estimators', 50, 500),
                'random_state': 42
            }
            
            if task_type == 'classification':
                model = XGBClassifier(**params, use_label_encoder=False, eval_metric='logloss')
                model.fit(X_train, y_train)
                y_pred = model.predict_proba(X_val)[:, 1]
                score = roc_auc_score(y_val, y_pred)
            else:
                model = XGBRegressor(**params)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                score = -mean_squared_error(y_val, y_pred)  # 최대화를 위해 음수
            
            return score
        
        # 최적화 실행
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        
        # 결과 출력
        print(f"\n최적 점수: {study.best_value:.4f}")
        print("\n최적 매개변수:")
        for param, value in study.best_params.items():
            print(f"  {param}: {value}")
        
        # 최적화 과정 시각화
        self._plot_optimization_history(study)
        
        self.best_params = study.best_params
        return study.best_params
    
    def _plot_optimization_history(self, study):
        """최적화 과정 시각화"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # 최적화 히스토리
        trials_df = study.trials_dataframe()
        axes[0].plot(trials_df.index, trials_df['value'])
        axes[0].set_xlabel('Trial')
        axes[0].set_ylabel('Objective Value')
        axes[0].set_title('Optimization History')
        axes[0].grid(True, alpha=0.3)
        
        # 매개변수 중요도
        importances = optuna.importance.get_param_importances(study)
        params = list(importances.keys())
        values = list(importances.values())
        
        axes[1].barh(params, values)
        axes[1].set_xlabel('Importance')
        axes[1].set_title('Parameter Importance')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def grid_search_optimization(self, X_train, y_train, cv=5):
        """그리드 서치 최적화 (비교용)"""
        from sklearn.model_selection import GridSearchCV
        
        print("\n그리드 서치 최적화:")
        print("-" * 50)
        
        param_grid = {
            'max_depth': [3, 5, 7],
            'min_child_weight': [1, 3, 5],
            'gamma': [0, 0.1, 0.2],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
            'learning_rate': [0.05, 0.1, 0.2],
            'n_estimators': [100, 200, 300]
        }
        
        model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        grid_search = GridSearchCV(
            model, param_grid, cv=cv, 
            scoring='roc_auc', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        print(f"\n최적 점수: {grid_search.best_score_:.4f}")
        print("\n최적 매개변수:")
        for param, value in grid_search.best_params_.items():
            print(f"  {param}: {value}")
        
        return grid_search.best_params_


class CustomObjectivesAndMetrics:
    """커스텀 목적함수와 평가지표"""
    
    @staticmethod
    def focal_loss_objective(alpha=0.25, gamma=2.0):
        """Focal Loss for imbalanced classification"""
        def focal_obj(y_pred, y_true):
            """
            Focal Loss 그래디언트와 헤시안
            FL(pt) = -α(1-pt)^γ * log(pt)
            """
            y_true = y_true.get_label()
            p = 1.0 / (1.0 + np.exp(-y_pred))
            
            # 그래디언트
            grad = p - y_true
            grad = alpha * grad * ((1 - p) ** gamma * (gamma * p * np.log(p) + p - 1))
            
            # 헤시안 (근사)
            hess = alpha * ((1 - p) ** gamma) * (1 - p * (gamma + 1))
            
            return grad, hess
        
        return focal_obj
    
    @staticmethod
    def weighted_mse_objective(weights):
        """가중 MSE 목적함수"""
        def weighted_mse(y_pred, y_true):
            """샘플별 가중치가 적용된 MSE"""
            y_true = y_true.get_label()
            grad = 2 * weights * (y_pred - y_true)
            hess = 2 * weights
            return grad, hess
        
        return weighted_mse
    
    @staticmethod
    def custom_eval_metric():
        """커스텀 평가 지표 모음"""
        
        def profit_metric(y_pred, y_true):
            """비즈니스 수익 기반 평가 지표"""
            y_true = y_true.get_label()
            y_pred_binary = (y_pred > 0.5).astype(int)
            
            # 비즈니스 매트릭스 (예시)
            true_positive_profit = 100
            false_positive_cost = -20
            false_negative_cost = -50
            
            tp = np.sum((y_pred_binary == 1) & (y_true == 1))
            fp = np.sum((y_pred_binary == 1) & (y_true == 0))
            fn = np.sum((y_pred_binary == 0) & (y_true == 1))
            
            profit = (tp * true_positive_profit + 
                     fp * false_positive_cost + 
                     fn * false_negative_cost)
            
            return 'profit', -profit  # XGBoost는 최소화하므로 음수
        
        def weighted_f1_score(y_pred, y_true, beta=1.0):
            """가중 F1 스코어"""
            y_true = y_true.get_label()
            y_pred_binary = (y_pred > 0.5).astype(int)
            
            tp = np.sum((y_pred_binary == 1) & (y_true == 1))
            fp = np.sum((y_pred_binary == 1) & (y_true == 0))
            fn = np.sum((y_pred_binary == 0) & (y_true == 1))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            if precision + recall == 0:
                return 'weighted_f1', 0
            
            f_beta = (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
            return 'weighted_f1', -f_beta  # 최소화를 위해 음수
        
        return {
            'profit': profit_metric,
            'weighted_f1': weighted_f1_score
        }
    
    def demonstrate_custom_objectives(self):
        """커스텀 목적함수 시연"""
        print("\n" + "=" * 80)
        print("커스텀 목적함수와 평가지표 시연")
        print("=" * 80)
        
        # 불균형 데이터 생성
        X, y = make_classification(
            n_samples=1000, n_features=20, n_informative=15,
            n_redundant=5, weights=[0.9, 0.1], random_state=42
        )
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # DMatrix 생성
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dtest = xgb.DMatrix(X_test, label=y_test)
        
        # 1. Focal Loss 사용
        print("\n1. Focal Loss 훈련:")
        params = {
            'max_depth': 5,
            'learning_rate': 0.1,
            'random_state': 42
        }
        
        focal_obj = self.focal_loss_objective(alpha=0.25, gamma=2.0)
        model_focal = xgb.train(
            params,
            dtrain,
            num_boost_round=100,
            obj=focal_obj,
            evals=[(dtest, 'test')],
            verbose_eval=False
        )
        
        # 예측 및 평가
        y_pred_focal = model_focal.predict(dtest)
        y_pred_focal_binary = (y_pred_focal > 0.5).astype(int)
        
        print(f"Focal Loss 결과:")
        print(f"  정확도: {accuracy_score(y_test, y_pred_focal_binary):.4f}")
        print(f"  정밀도: {precision_score(y_test, y_pred_focal_binary):.4f}")
        print(f"  재현율: {recall_score(y_test, y_pred_focal_binary):.4f}")
        
        # 2. 커스텀 평가 지표 사용
        print("\n2. 커스텀 평가 지표:")
        
        # Profit 메트릭 사용
        metrics = self.custom_eval_metric()
        
        model_custom = xgb.train(
            params,
            dtrain,
            num_boost_round=100,
            evals=[(dtest, 'test')],
            feval=metrics['profit'],
            verbose_eval=False
        )
        
        y_pred_custom = model_custom.predict(dtest)
        y_pred_custom_binary = (y_pred_custom > 0.5).astype(int)
        
        # 수익 계산
        tp = np.sum((y_pred_custom_binary == 1) & (y_test == 1))
        fp = np.sum((y_pred_custom_binary == 1) & (y_test == 0))
        fn = np.sum((y_pred_custom_binary == 0) & (y_test == 1))
        
        profit = tp * 100 + fp * (-20) + fn * (-50)
        print(f"  총 수익: ${profit}")
        print(f"  True Positives: {tp}, False Positives: {fp}, False Negatives: {fn}")
        
        return model_focal, model_custom


class DistributedTraining:
    """분산 훈련과 스케일링"""
    
    def __init__(self):
        """분산 훈련 설정"""
        self.dask_client = None
    
    def explain_distributed_training(self):
        """분산 훈련 방법 설명"""
        print("\n" + "=" * 80)
        print("XGBoost 분산 훈련 방법")
        print("=" * 80)
        
        print("\n1. Dask를 사용한 분산 훈련:")
        print("""
        import dask.distributed
        from dask_ml.model_selection import train_test_split
        import dask.dataframe as dd
        import xgboost as xgb
        
        # Dask 클러스터 시작
        client = dask.distributed.Client()
        
        # 데이터를 Dask DataFrame으로 변환
        ddf = dd.from_pandas(df, npartitions=10)
        
        # 분산 훈련
        dtrain = xgb.dask.DaskDMatrix(client, X, y)
        params = {'objective': 'reg:squarederror'}
        model = xgb.dask.train(client, params, dtrain)
        """)
        
        print("\n2. Ray를 사용한 분산 훈련:")
        print("""
        import ray
        from xgboost_ray import RayDMatrix, RayParams, train
        
        # Ray 초기화
        ray.init()
        
        # RayDMatrix 생성
        dtrain = RayDMatrix(X_train, y_train)
        
        # 분산 훈련
        model = train(
            params,
            dtrain,
            ray_params=RayParams(num_actors=4, cpus_per_actor=2)
        )
        """)
        
        print("\n3. Spark를 사용한 분산 훈련:")
        print("""
        from pyspark.ml import Pipeline
        from xgboost.spark import SparkXGBClassifier
        
        # Spark XGBoost 모델
        xgb_classifier = SparkXGBClassifier(
            features_col='features',
            label_col='label',
            num_workers=4
        )
        
        # 파이프라인 생성 및 훈련
        pipeline = Pipeline(stages=[xgb_classifier])
        model = pipeline.fit(train_df)
        """)
    
    def simulate_distributed_training(self, n_samples=100000):
        """분산 훈련 시뮬레이션 (로컬)"""
        print("\n분산 훈련 시뮬레이션:")
        print("-" * 50)
        
        # 대용량 데이터 생성
        print(f"데이터 생성 중... (n={n_samples:,})")
        X, y = make_classification(
            n_samples=n_samples,
            n_features=100,
            n_informative=50,
            n_redundant=20,
            random_state=42
        )
        
        # 데이터 분할
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # 청크 단위 훈련 시뮬레이션
        chunk_size = 10000
        n_chunks = len(X_train) // chunk_size
        
        print(f"청크 수: {n_chunks}")
        print("청크별 훈련 시작...")
        
        # 증분 학습 시뮬레이션
        model = None
        for i in range(n_chunks):
            start_idx = i * chunk_size
            end_idx = min((i + 1) * chunk_size, len(X_train))
            
            X_chunk = X_train[start_idx:end_idx]
            y_chunk = y_train[start_idx:end_idx]
            
            if model is None:
                model = XGBClassifier(
                    n_estimators=10,
                    max_depth=5,
                    learning_rate=0.1,
                    random_state=42,
                    use_label_encoder=False,
                    eval_metric='logloss'
                )
                model.fit(X_chunk, y_chunk)
            else:
                # XGBoost의 증분 학습 (warm_start는 지원 안됨)
                # 실제로는 xgb.train의 xgb_model 파라미터 사용
                dtrain = xgb.DMatrix(X_chunk, label=y_chunk)
                xgb_model = model.get_booster()
                
                params = {
                    'max_depth': 5,
                    'learning_rate': 0.1,
                    'objective': 'binary:logistic',
                    'eval_metric': 'logloss'
                }
                
                model._Booster = xgb.train(
                    params,
                    dtrain,
                    num_boost_round=10,
                    xgb_model=xgb_model,
                    verbose_eval=False
                )
            
            if (i + 1) % 5 == 0:
                print(f"  청크 {i+1}/{n_chunks} 완료")
        
        # 최종 평가
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n최종 테스트 정확도: {accuracy:.4f}")
        
        return model


class XGBoostApplications:
    """XGBoost 실전 응용"""
    
    def ranking_problem(self):
        """랭킹 문제 해결"""
        print("\n" + "=" * 80)
        print("XGBoost 랭킹 문제")
        print("=" * 80)
        
        # 랭킹 데이터 생성 (검색 결과 랭킹 시뮬레이션)
        np.random.seed(42)
        n_queries = 100
        n_docs_per_query = 10
        n_features = 10
        
        X_rank = []
        y_rank = []
        groups = []
        
        for _ in range(n_queries):
            # 쿼리별 문서 생성
            query_features = np.random.randn(n_docs_per_query, n_features)
            # 관련성 점수 (0-4)
            relevance = np.random.choice([0, 1, 2, 3, 4], n_docs_per_query)
            
            X_rank.extend(query_features)
            y_rank.extend(relevance)
            groups.append(n_docs_per_query)
        
        X_rank = np.array(X_rank)
        y_rank = np.array(y_rank)
        
        # 훈련/테스트 분할
        n_train_queries = 80
        train_size = n_train_queries * n_docs_per_query
        
        X_train = X_rank[:train_size]
        y_train = y_rank[:train_size]
        groups_train = groups[:n_train_queries]
        
        X_test = X_rank[train_size:]
        y_test = y_rank[train_size:]
        groups_test = groups[n_train_queries:]
        
        # XGBRanker 훈련
        ranker = XGBRanker(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            objective='rank:pairwise',
            random_state=42
        )
        
        ranker.fit(X_train, y_train, group=groups_train)
        
        # 예측 및 평가
        y_pred = ranker.predict(X_test)
        
        # NDCG 계산 (간단한 버전)
        def calculate_ndcg(y_true, y_pred, groups):
            """NDCG@k 계산"""
            ndcg_scores = []
            start = 0
            
            for group_size in groups:
                end = start + group_size
                true_relevance = y_true[start:end]
                predicted_scores = y_pred[start:end]
                
                # 예측 점수로 정렬
                sorted_indices = np.argsort(predicted_scores)[::-1]
                sorted_relevance = true_relevance[sorted_indices]
                
                # DCG 계산
                dcg = sorted_relevance[0]
                for i in range(1, len(sorted_relevance)):
                    dcg += sorted_relevance[i] / np.log2(i + 2)
                
                # IDCG 계산
                ideal_relevance = np.sort(true_relevance)[::-1]
                idcg = ideal_relevance[0]
                for i in range(1, len(ideal_relevance)):
                    idcg += ideal_relevance[i] / np.log2(i + 2)
                
                # NDCG
                if idcg > 0:
                    ndcg_scores.append(dcg / idcg)
                
                start = end
            
            return np.mean(ndcg_scores)
        
        ndcg = calculate_ndcg(y_test, y_pred, groups_test)
        print(f"\nNDCG Score: {ndcg:.4f}")
        
        return ranker
    
    def multi_output_regression(self):
        """다중 출력 회귀"""
        print("\n다중 출력 회귀:")
        print("-" * 50)
        
        # 다중 출력 데이터 생성
        n_samples = 1000
        n_features = 20
        n_outputs = 3
        
        X = np.random.randn(n_samples, n_features)
        y = np.zeros((n_samples, n_outputs))
        
        # 각 출력에 대한 관계 정의
        for i in range(n_outputs):
            weights = np.random.randn(n_features)
            y[:, i] = X @ weights + np.random.randn(n_samples) * 0.1
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # 각 출력별 모델 훈련
        models = []
        for i in range(n_outputs):
            print(f"  출력 {i+1} 모델 훈련 중...")
            model = XGBRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
            model.fit(X_train, y_train[:, i])
            models.append(model)
        
        # 예측 및 평가
        y_pred = np.zeros((len(X_test), n_outputs))
        for i, model in enumerate(models):
            y_pred[:, i] = model.predict(X_test)
        
        # 각 출력별 R2 점수
        for i in range(n_outputs):
            r2 = r2_score(y_test[:, i], y_pred[:, i])
            print(f"  출력 {i+1} R2 Score: {r2:.4f}")
        
        return models


def demonstrate_xgboost_masterclass():
    """XGBoost 마스터클래스 전체 시연"""
    print("=" * 80)
    print("XGBoost 마스터클래스 - Week 1")
    print("=" * 80)
    
    # 1. 내부 알고리즘 분석
    print("\n### 1. XGBoost 내부 알고리즘 ###")
    internals = XGBoostInternals()
    internals.explain_boosting_algorithm()
    
    # 2. 고급 매개변수 튜닝
    print("\n### 2. 고급 매개변수 튜닝 ###")
    tuner = AdvancedParameterTuning()
    tuner.explain_parameters()
    
    # 데이터 준비
    X, y = make_classification(
        n_samples=1000, n_features=20, n_informative=15,
        n_redundant=5, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Optuna 최적화
    best_params = tuner.optuna_optimization(
        X_train, y_train, X_test, y_test,
        task_type='classification', n_trials=20
    )
    
    # 3. 커스텀 목적함수와 평가지표
    print("\n### 3. 커스텀 목적함수와 평가지표 ###")
    custom = CustomObjectivesAndMetrics()
    custom.demonstrate_custom_objectives()
    
    # 4. 분산 훈련
    print("\n### 4. 분산 훈련과 스케일링 ###")
    distributed = DistributedTraining()
    distributed.explain_distributed_training()
    distributed.simulate_distributed_training(n_samples=50000)
    
    # 5. 실전 응용
    print("\n### 5. XGBoost 실전 응용 ###")
    applications = XGBoostApplications()
    applications.ranking_problem()
    applications.multi_output_regression()
    
    print("\n" + "=" * 80)
    print("Week 1: XGBoost 마스터클래스 완료!")
    print("다음 주차: LightGBM과 CatBoost")
    print("=" * 80)


if __name__ == "__main__":
    # 전체 시연 실행
    demonstrate_xgboost_masterclass()