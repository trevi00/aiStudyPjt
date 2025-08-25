"""
머신러닝 고급 과정 - Week 1: 고급 앙상블 기법

학습 목표:
1. 그래디언트 부스팅 심화 (XGBoost, LightGBM, CatBoost)
2. 스태킹과 블렌딩 고급 기법
3. 베이지안 모델 평균화
4. 앙상블 다양성 측정과 최적화

작성자: AI 튜터
작성일: 2025년
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, load_breast_cancer, load_boston
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier, 
                             GradientBoostingClassifier, ExtraTreesClassifier,
                             VotingClassifier, BaggingClassifier)
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error, log_loss
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
import xgboost as xgb
import lightgbm as lgb
from scipy.stats import rankdata
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class AdvancedEnsembleTutorial:
    """고급 앙상블 기법 학습을 위한 종합 클래스"""
    
    def __init__(self):
        """초기화"""
        self.models = {}
        self.results = {}
        
    def demonstrate_advanced_ensemble_concepts(self):
        """고급 앙상블 개념 시연"""
        print("=" * 60)
        print("🚀 고급 앙상블 기법 개요")
        print("=" * 60)
        
        print("\n📚 고급 앙상블 기법들:")
        
        print("\n  🌟 그래디언트 부스팅 진화:")
        print("    • XGBoost: eXtreme Gradient Boosting")
        print("    • LightGBM: Leaf-wise Tree Growth")  
        print("    • CatBoost: Categorical Boosting")
        print("    • 성능 최적화와 특수 기능들")
        
        print("\n  🏗️ 스태킹 (Stacking):")
        print("    • 메타 학습기로 모델들의 예측 결합")
        print("    • 다층 스태킹과 계층적 구조")
        print("    • 블렌딩과의 차이점")
        
        print("\n  🎯 베이지안 모델 평균화:")
        print("    • 모델 불확실성 고려")
        print("    • 베이지안 관점에서의 앙상블")
        print("    • 예측 신뢰구간 제공")
        
        print("\n  📊 앙상블 다양성 최적화:")
        print("    • 다양성 측정 지표들")
        print("    • 편향-분산-공분산 분해")
        print("    • 동적 앙상블 선택")
        
        # 앙상블 기법 비교 개요
        self._compare_ensemble_paradigms()
        
    def _compare_ensemble_paradigms(self):
        """앙상블 패러다임 비교"""
        print(f"\n🔍 앙상블 패러다임 비교:")
        
        # 간단한 데이터로 다양한 앙상블 패러다임의 차이점 시각화
        X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                                 n_redundant=0, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # 기본 앙상블 기법들 성능 비교
        ensemble_methods = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=42)
        }
        
        results = []
        for name, model in ensemble_methods.items():
            # 교차검증
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            
            # 테스트 성능
            model.fit(X_train, y_train)
            test_score = model.score(X_test, y_test)
            
            results.append({
                '방법': name,
                'CV 평균': f"{cv_scores.mean():.4f}",
                'CV 표준편차': f"{cv_scores.std():.4f}",
                '테스트 정확도': f"{test_score:.4f}"
            })
        
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        
        print(f"\n💡 각 방법의 특징:")
        print(f"  • Random Forest: 병렬 처리, 과적합 방지")
        print(f"  • AdaBoost: 순차 학습, 가중치 조정")
        print(f"  • Gradient Boosting: 잔차 학습, 높은 성능")
        print(f"  • Extra Trees: 무작위성 증가, 빠른 훈련")
        
    def advanced_gradient_boosting(self):
        """고급 그래디언트 부스팅 기법"""
        print("\n" + "=" * 60)
        print("⚡ 고급 그래디언트 부스팅 기법")
        print("=" * 60)
        
        print("📚 현대적 그래디언트 부스팅:")
        print("  • XGBoost: 정규화, 병렬 처리, 결측치 처리")
        print("  • LightGBM: 리프 위주 성장, 메모리 효율성")
        print("  • CatBoost: 범주형 변수 자동 처리, 과적합 방지")
        
        # 데이터 준비
        cancer = load_breast_cancer()
        X, y = cancer.data, cancer.target
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                          random_state=42, stratify=y)
        
        # 고급 부스팅 모델들 비교
        self._compare_boosting_algorithms(X_train, y_train, X_test, y_test)
        
        # 하이퍼파라미터 최적화
        self._boosting_hyperparameter_optimization(X_train, y_train, X_test, y_test)
        
        # 특성 중요도 분석
        self._analyze_boosting_feature_importance(X_train, y_train, cancer.feature_names)
        
    def _compare_boosting_algorithms(self, X_train, y_train, X_test, y_test):
        """부스팅 알고리즘 비교"""
        print(f"\n🏁 부스팅 알고리즘 성능 비교:")
        
        # 다양한 부스팅 알고리즘
        boosting_models = {
            'Scikit-learn GBM': GradientBoostingClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=3, 
                random_state=42, eval_metric='logloss'
            ),
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=3,
                random_state=42, verbose=-1
            )
        }
        
        results = []
        training_times = []
        
        import time
        
        for name, model in boosting_models.items():
            print(f"  {name} 훈련 중...")
            
            # 훈련 시간 측정
            start_time = time.time()
            
            # 교차검증
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
            
            # 모델 훈련
            model.fit(X_train, y_train)
            training_time = time.time() - start_time
            
            # 테스트 성능
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            test_auc = roc_auc_score(y_test, y_pred_proba)
            
            results.append({
                '알고리즘': name,
                'CV AUC': f"{cv_scores.mean():.4f}±{cv_scores.std():.3f}",
                '테스트 AUC': f"{test_auc:.4f}",
                '훈련 시간': f"{training_time:.2f}초"
            })
            
            training_times.append(training_time)
        
        results_df = pd.DataFrame(results)
        print(results_df.to_string(index=False))
        
        # 성능 vs 속도 시각화
        plt.figure(figsize=(10, 6))
        
        algorithms = [result['알고리즘'] for result in results]
        test_aucs = [float(result['테스트 AUC']) for result in results]
        
        plt.subplot(1, 2, 1)
        bars = plt.bar(algorithms, test_aucs, alpha=0.8)
        plt.ylabel('테스트 AUC')
        plt.title('알고리즘별 성능 비교')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        # 최고 성능 강조
        best_idx = np.argmax(test_aucs)
        bars[best_idx].set_color('red')
        
        # 값 표시
        for bar, auc in zip(bars, test_aucs):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{auc:.3f}', ha='center', va='bottom')
        
        plt.subplot(1, 2, 2)
        plt.bar(algorithms, training_times, alpha=0.8, color='orange')
        plt.ylabel('훈련 시간 (초)')
        plt.title('알고리즘별 훈련 속도')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    def _boosting_hyperparameter_optimization(self, X_train, y_train, X_test, y_test):
        """부스팅 하이퍼파라미터 최적화"""
        print(f"\n⚙️ 부스팅 하이퍼파라미터 최적화:")
        
        # XGBoost를 예시로 하이퍼파라미터 효과 분석
        print(f"  XGBoost 주요 파라미터 효과 분석")
        
        # 학습률 효과
        learning_rates = [0.01, 0.05, 0.1, 0.2, 0.3]
        lr_results = []
        
        for lr in learning_rates:
            model = xgb.XGBClassifier(
                n_estimators=100, learning_rate=lr, max_depth=3,
                random_state=42, eval_metric='logloss'
            )
            
            cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='roc_auc')
            lr_results.append(cv_scores.mean())
        
        # 트리 깊이 효과
        max_depths = [2, 3, 4, 5, 6, 8]
        depth_results = []
        
        for depth in max_depths:
            model = xgb.XGBClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=depth,
                random_state=42, eval_metric='logloss'
            )
            
            cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='roc_auc')
            depth_results.append(cv_scores.mean())
        
        # 시각화
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.plot(learning_rates, lr_results, 'bo-', linewidth=2, markersize=8)
        plt.xlabel('학습률')
        plt.ylabel('CV AUC')
        plt.title('학습률 효과')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 3, 2)
        plt.plot(max_depths, depth_results, 'ro-', linewidth=2, markersize=8)
        plt.xlabel('최대 깊이')
        plt.ylabel('CV AUC')
        plt.title('트리 깊이 효과')
        plt.grid(True, alpha=0.3)
        
        # 정규화 파라미터 효과 (reg_alpha)
        reg_alphas = [0, 0.01, 0.1, 0.5, 1.0, 5.0]
        reg_results = []
        
        for alpha in reg_alphas:
            model = xgb.XGBClassifier(
                n_estimators=100, learning_rate=0.1, max_depth=3,
                reg_alpha=alpha, random_state=42, eval_metric='logloss'
            )
            
            cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='roc_auc')
            reg_results.append(cv_scores.mean())
        
        plt.subplot(1, 3, 3)
        plt.semilogx(reg_alphas[1:], reg_results[1:], 'go-', linewidth=2, markersize=8)  # 0 제외
        plt.xlabel('L1 정규화 (reg_alpha)')
        plt.ylabel('CV AUC')
        plt.title('정규화 효과')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 최적 조합 찾기
        best_lr = learning_rates[np.argmax(lr_results)]
        best_depth = max_depths[np.argmax(depth_results)]
        best_alpha = reg_alphas[np.argmax(reg_results)]
        
        print(f"  최적 하이퍼파라미터:")
        print(f"    학습률: {best_lr}")
        print(f"    최대 깊이: {best_depth}")
        print(f"    L1 정규화: {best_alpha}")
        
    def _analyze_boosting_feature_importance(self, X_train, y_train, feature_names):
        """부스팅 특성 중요도 분석"""
        print(f"\n🔍 부스팅 특성 중요도 분석:")
        
        # 다양한 부스팅 알고리즘의 특성 중요도 비교
        models = {
            'XGBoost': xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'),
            'LightGBM': lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        
        importances = {}
        
        for name, model in models.items():
            model.fit(X_train, y_train)
            importances[name] = model.feature_importances_
        
        # 상위 10개 특성의 중요도 비교
        top_features_idx = np.argsort(importances['XGBoost'])[-10:][::-1]
        top_features = [feature_names[i] for i in top_features_idx]
        
        plt.figure(figsize=(12, 8))
        
        x = np.arange(len(top_features))
        width = 0.25
        
        for i, (name, importance) in enumerate(importances.items()):
            plt.bar(x + i*width, importance[top_features_idx], width, 
                   label=name, alpha=0.8)
        
        plt.xlabel('특성')
        plt.ylabel('중요도')
        plt.title('부스팅 알고리즘별 특성 중요도 비교 (상위 10개)')
        plt.xticks(x + width, top_features, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # 특성 중요도 상관관계
        importance_df = pd.DataFrame(importances, index=feature_names)
        correlation_matrix = importance_df.corr()
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('부스팅 알고리즘 간 특성 중요도 상관관계')
        plt.tight_layout()
        plt.show()
        
        print(f"  📊 특성 중요도 상관관계:")
        for i in range(len(models)):
            for j in range(i+1, len(models)):
                model1, model2 = list(models.keys())[i], list(models.keys())[j]
                corr = correlation_matrix.loc[model1, model2]
                print(f"    {model1} vs {model2}: {corr:.4f}")
                
    def stacking_and_blending(self):
        """스태킹과 블렌딩 고급 기법"""
        print("\n" + "=" * 60)
        print("🏗️ 스태킹과 블렌딩 고급 기법")
        print("=" * 60)
        
        print("📚 스태킹 vs 블렌딩:")
        print("  • 스태킹: 교차검증으로 메타 특성 생성")
        print("  • 블렌딩: 홀드아웃 세트로 메타 특성 생성")
        print("  • 다층 스태킹: 여러 레벨의 메타 학습기")
        
        # 데이터 준비
        X, y = make_classification(n_samples=2000, n_features=20, n_informative=10,
                                 n_redundant=0, n_clusters_per_class=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                          random_state=42, stratify=y)
        
        # 기본 모델들 정의
        base_models = {
            'RF': RandomForestClassifier(n_estimators=100, random_state=42),
            'XGB': xgb.XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss'),
            'SVM': SVC(probability=True, random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'NB': GaussianNB()
        }
        
        # 스태킹 구현
        self._implement_stacking(base_models, X_train, y_train, X_test, y_test)
        
        # 블렌딩 구현
        self._implement_blending(base_models, X_train, y_train, X_test, y_test)
        
        # 다층 스태킹
        self._multi_level_stacking(X_train, y_train, X_test, y_test)
        
    def _implement_stacking(self, base_models, X_train, y_train, X_test, y_test):
        """스태킹 구현"""
        print(f"\n🔧 스태킹 구현:")
        
        class StackingClassifier(BaseEstimator, ClassifierMixin):
            def __init__(self, base_models, meta_model, cv=5):
                self.base_models = base_models
                self.meta_model = meta_model
                self.cv = cv
                self.fitted_base_models = {}
                
            def fit(self, X, y):
                # 기본 모델들 훈련
                for name, model in self.base_models.items():
                    self.fitted_base_models[name] = clone(model)
                    self.fitted_base_models[name].fit(X, y)
                
                # 교차검증으로 메타 특성 생성
                meta_features = np.zeros((len(X), len(self.base_models)))
                
                kf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=42)
                
                for name, model in self.base_models.items():
                    col_idx = list(self.base_models.keys()).index(name)
                    
                    for train_idx, val_idx in kf.split(X, y):
                        # 폴드별로 모델 훈련
                        fold_model = clone(model)
                        fold_model.fit(X[train_idx], y[train_idx])
                        
                        # 검증 세트에 대한 예측
                        if hasattr(fold_model, 'predict_proba'):
                            meta_features[val_idx, col_idx] = fold_model.predict_proba(X[val_idx])[:, 1]
                        else:
                            meta_features[val_idx, col_idx] = fold_model.decision_function(X[val_idx])
                
                # 메타 모델 훈련
                self.meta_model.fit(meta_features, y)
                return self
            
            def predict_proba(self, X):
                # 기본 모델들로 메타 특성 생성
                meta_features = np.zeros((len(X), len(self.base_models)))
                
                for name, model in self.fitted_base_models.items():
                    col_idx = list(self.base_models.keys()).index(name)
                    if hasattr(model, 'predict_proba'):
                        meta_features[:, col_idx] = model.predict_proba(X)[:, 1]
                    else:
                        meta_features[:, col_idx] = model.decision_function(X)
                
                return self.meta_model.predict_proba(meta_features)
            
            def predict(self, X):
                return np.argmax(self.predict_proba(X), axis=1)
        
        # 스태킹 모델 생성
        meta_model = LogisticRegression(random_state=42)
        stacking_model = StackingClassifier(base_models, meta_model, cv=5)
        
        # 훈련 및 평가
        stacking_model.fit(X_train, y_train)
        stacking_pred_proba = stacking_model.predict_proba(X_test)[:, 1]
        stacking_auc = roc_auc_score(y_test, stacking_pred_proba)
        
        # 개별 모델들 성능과 비교
        individual_results = []
        for name, model in base_models.items():
            model.fit(X_train, y_train)
            if hasattr(model, 'predict_proba'):
                pred_proba = model.predict_proba(X_test)[:, 1]
            else:
                pred_proba = model.decision_function(X_test)
            auc = roc_auc_score(y_test, pred_proba)
            individual_results.append({'모델': name, 'AUC': auc})
        
        # 결과 비교
        individual_results.append({'모델': 'Stacking', 'AUC': stacking_auc})
        
        results_df = pd.DataFrame(individual_results)
        results_df = results_df.sort_values('AUC', ascending=False)
        
        print(f"  스태킹 성능 비교:")
        print(results_df.to_string(index=False))
        
        # 메타 특성 분석
        print(f"\n  📊 메타 특성 중요도:")
        meta_coef = meta_model.coef_[0]
        for i, (name, coef) in enumerate(zip(base_models.keys(), meta_coef)):
            print(f"    {name}: {coef:.4f}")
            
    def _implement_blending(self, base_models, X_train, y_train, X_test, y_test):
        """블렌딩 구현"""
        print(f"\n🎨 블렌딩 구현:")
        
        # 훈련 세트를 블렌딩용과 메타 훈련용으로 분할
        X_blend_train, X_meta_train, y_blend_train, y_meta_train = train_test_split(
            X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
        
        # 기본 모델들 훈련 (블렌딩 세트)
        blend_predictions = np.zeros((len(X_meta_train), len(base_models)))
        test_blend_predictions = np.zeros((len(X_test), len(base_models)))
        
        for i, (name, model) in enumerate(base_models.items()):
            # 블렌딩 세트로 훈련
            model.fit(X_blend_train, y_blend_train)
            
            # 메타 훈련 세트에 대한 예측
            if hasattr(model, 'predict_proba'):
                blend_predictions[:, i] = model.predict_proba(X_meta_train)[:, 1]
                test_blend_predictions[:, i] = model.predict_proba(X_test)[:, 1]
            else:
                blend_predictions[:, i] = model.decision_function(X_meta_train)
                test_blend_predictions[:, i] = model.decision_function(X_test)
        
        # 메타 모델 훈련
        meta_model = LogisticRegression(random_state=42)
        meta_model.fit(blend_predictions, y_meta_train)
        
        # 최종 예측
        blending_pred_proba = meta_model.predict_proba(test_blend_predictions)[:, 1]
        blending_auc = roc_auc_score(y_test, blending_pred_proba)
        
        print(f"  블렌딩 AUC: {blending_auc:.4f}")
        
        # 가중치 분석
        print(f"  📊 블렌딩 가중치:")
        blend_coef = meta_model.coef_[0]
        for name, coef in zip(base_models.keys(), blend_coef):
            print(f"    {name}: {coef:.4f}")
            
    def _multi_level_stacking(self, X_train, y_train, X_test, y_test):
        """다층 스태킹"""
        print(f"\n🏢 다층 스태킹:")
        
        print(f"  3단계 스태킹 아키텍처 구현")
        
        # Level 1: 다양한 기본 모델들
        level1_models = {
            'RF1': RandomForestClassifier(n_estimators=100, max_features='sqrt', random_state=42),
            'RF2': RandomForestClassifier(n_estimators=100, max_features='log2', random_state=43),
            'XGB1': xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=42, eval_metric='logloss'),
            'XGB2': xgb.XGBClassifier(n_estimators=100, max_depth=5, random_state=43, eval_metric='logloss'),
            'SVM': SVC(probability=True, C=1.0, random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=5)
        }
        
        # Level 2: 중간 수준 모델들
        level2_models = {
            'LR': LogisticRegression(random_state=42),
            'XGB': xgb.XGBClassifier(n_estimators=50, random_state=42, eval_metric='logloss')
        }
        
        # Level 3: 최종 메타 모델
        level3_model = LogisticRegression(random_state=42)
        
        # Level 1 메타 특성 생성
        level1_meta = np.zeros((len(X_train), len(level1_models)))
        level1_test = np.zeros((len(X_test), len(level1_models)))
        
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for i, (name, model) in enumerate(level1_models.items()):
            print(f"    Level 1 - {name} 처리 중...")
            
            # 교차검증으로 메타 특성 생성
            for train_idx, val_idx in kf.split(X_train, y_train):
                fold_model = clone(model)
                fold_model.fit(X_train[train_idx], y_train[train_idx])
                
                if hasattr(fold_model, 'predict_proba'):
                    level1_meta[val_idx, i] = fold_model.predict_proba(X_train[val_idx])[:, 1]
                else:
                    level1_meta[val_idx, i] = fold_model.decision_function(X_train[val_idx])
            
            # 전체 훈련 데이터로 테스트 예측
            model.fit(X_train, y_train)
            if hasattr(model, 'predict_proba'):
                level1_test[:, i] = model.predict_proba(X_test)[:, 1]
            else:
                level1_test[:, i] = model.decision_function(X_test)
        
        # Level 2 메타 특성 생성
        level2_meta = np.zeros((len(X_train), len(level2_models)))
        level2_test = np.zeros((len(X_test), len(level2_models)))
        
        for i, (name, model) in enumerate(level2_models.items()):
            print(f"    Level 2 - {name} 처리 중...")
            
            # Level 1 메타 특성을 입력으로 사용
            for train_idx, val_idx in kf.split(level1_meta, y_train):
                fold_model = clone(model)
                fold_model.fit(level1_meta[train_idx], y_train[train_idx])
                level2_meta[val_idx, i] = fold_model.predict_proba(level1_meta[val_idx])[:, 1]
            
            # 테스트 예측
            model.fit(level1_meta, y_train)
            level2_test[:, i] = model.predict_proba(level1_test)[:, 1]
        
        # Level 3 최종 예측
        print(f"    Level 3 - 최종 메타 모델 훈련 중...")
        level3_model.fit(level2_meta, y_train)
        final_pred_proba = level3_model.predict_proba(level2_test)[:, 1]
        
        multi_level_auc = roc_auc_score(y_test, final_pred_proba)
        print(f"  다층 스태킹 AUC: {multi_level_auc:.4f}")
        
        # 각 레벨별 기여도 분석
        print(f"\n  📊 레벨별 특성 중요도:")
        print(f"    Level 3 가중치: {level3_model.coef_[0]}")
        
    def bayesian_model_averaging(self):
        """베이지안 모델 평균화"""
        print("\n" + "=" * 60)
        print("📊 베이지안 모델 평균화 (Bayesian Model Averaging)")
        print("=" * 60)
        
        print("📚 베이지안 모델 평균화:")
        print("  • 모델 불확실성을 확률적으로 처리")
        print("  • 각 모델에 사후 확률 기반 가중치 부여")
        print("  • 예측과 함께 신뢰구간 제공")
        
        # 회귀 문제로 BMA 시연
        from sklearn.datasets import make_regression
        
        X, y = make_regression(n_samples=500, n_features=10, noise=0.1, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # 다양한 모델들
        models = {
            'Linear': Ridge(alpha=1.0),
            'Polynomial': Ridge(alpha=1.0),  # 다항식 특성과 함께 사용
            'Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
            'RF': RandomForestClassifier(n_estimators=50, random_state=42)
        }
        
        self._implement_bayesian_model_averaging(models, X_train, y_train, X_test, y_test)
        
    def _implement_bayesian_model_averaging(self, models, X_train, y_train, X_test, y_test):
        """베이지안 모델 평균화 구현"""
        print(f"\n🧮 베이지안 모델 평균화 구현:")
        
        # 모델별 성능과 예측 저장
        model_predictions = {}
        model_scores = {}
        
        # 교차검증으로 모델 성능 평가
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        
        for name, model in models.items():
            print(f"  {name} 모델 평가 중...")
            
            cv_scores = []
            predictions = []
            
            for train_idx, val_idx in kf.split(X_train):
                fold_model = clone(model)
                
                # 다항식 특성 추가 (Polynomial 모델의 경우)
                if name == 'Polynomial':
                    from sklearn.preprocessing import PolynomialFeatures
                    poly = PolynomialFeatures(degree=2, include_bias=False)
                    X_train_fold = poly.fit_transform(X_train[train_idx])
                    X_val_fold = poly.transform(X_train[val_idx])
                    X_test_transformed = poly.transform(X_test)
                else:
                    X_train_fold = X_train[train_idx]
                    X_val_fold = X_train[val_idx]
                    X_test_transformed = X_test
                
                fold_model.fit(X_train_fold, y_train[train_idx])
                val_pred = fold_model.predict(X_val_fold)
                
                cv_scores.append(mean_squared_error(y_train[val_idx], val_pred))
            
            # 전체 데이터로 최종 모델 훈련
            if name == 'Polynomial':
                from sklearn.preprocessing import PolynomialFeatures
                poly = PolynomialFeatures(degree=2, include_bias=False)
                X_train_poly = poly.fit_transform(X_train)
                X_test_poly = poly.transform(X_test)
                model.fit(X_train_poly, y_train)
                test_pred = model.predict(X_test_poly)
            else:
                model.fit(X_train, y_train)
                test_pred = model.predict(X_test)
            
            model_predictions[name] = test_pred
            model_scores[name] = np.mean(cv_scores)
        
        # 베이지안 가중치 계산 (역 MSE 기반)
        # 더 낮은 MSE를 가진 모델에 더 높은 가중치
        inv_scores = {name: 1/score for name, score in model_scores.items()}
        total_inv_score = sum(inv_scores.values())
        bayesian_weights = {name: score/total_inv_score for name, score in inv_scores.items()}
        
        # 베이지안 모델 평균 예측
        bma_prediction = np.zeros(len(X_test))
        for name, weight in bayesian_weights.items():
            bma_prediction += weight * model_predictions[name]
        
        # 불확실성 추정 (모델 간 분산)
        predictions_array = np.array(list(model_predictions.values())).T
        prediction_variance = np.var(predictions_array, axis=1)
        prediction_std = np.sqrt(prediction_variance)
        
        # 결과 비교
        print(f"\n  📊 모델별 성능과 가중치:")
        for name in models.keys():
            mse = model_scores[name]
            weight = bayesian_weights[name]
            individual_mse = mean_squared_error(y_test, model_predictions[name])
            print(f"    {name:12}: CV MSE={mse:.4f}, 가중치={weight:.3f}, 테스트 MSE={individual_mse:.4f}")
        
        bma_mse = mean_squared_error(y_test, bma_prediction)
        print(f"    {'BMA':12}: 테스트 MSE={bma_mse:.4f}")
        
        # 불확실성과 함께 예측 시각화
        plt.figure(figsize=(15, 5))
        
        # 예측 vs 실제
        plt.subplot(1, 3, 1)
        plt.scatter(y_test, bma_prediction, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.xlabel('실제값')
        plt.ylabel('BMA 예측값')
        plt.title('BMA 예측 vs 실제')
        plt.grid(True, alpha=0.3)
        
        # 불확실성 시각화
        plt.subplot(1, 3, 2)
        sorted_indices = np.argsort(y_test)
        plt.fill_between(range(len(y_test)), 
                        (bma_prediction - 2*prediction_std)[sorted_indices],
                        (bma_prediction + 2*prediction_std)[sorted_indices],
                        alpha=0.3, label='95% 신뢰구간')
        plt.plot(y_test[sorted_indices], 'o-', label='실제값', markersize=4)
        plt.plot(bma_prediction[sorted_indices], 's-', label='BMA 예측', markersize=4)
        plt.xlabel('정렬된 샘플')
        plt.ylabel('값')
        plt.title('불확실성을 고려한 예측')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 모델 가중치
        plt.subplot(1, 3, 3)
        model_names = list(bayesian_weights.keys())
        weights = list(bayesian_weights.values())
        plt.bar(model_names, weights, alpha=0.8)
        plt.ylabel('베이지안 가중치')
        plt.title('모델별 가중치')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"\n  💡 베이지안 모델 평균화 장점:")
        print(f"    • 단일 모델보다 안정적 성능")
        print(f"    • 예측 불확실성 정량화")
        print(f"    • 모델 선택 위험 감소")
        
    def ensemble_diversity_optimization(self):
        """앙상블 다양성 최적화"""
        print("\n" + "=" * 60)
        print("🎨 앙상블 다양성 최적화")
        print("=" * 60)
        
        print("📚 앙상블 다양성 측정:")
        print("  • Q-통계량: 쌍별 다양성")
        print("  • 상관관계: 예측 간 선형 관계")
        print("  • 불일치 측도: 예측 차이 비율")
        print("  • Kappa 통계량: 일치도 보정")
        
        # 데이터 준비
        X, y = make_classification(n_samples=1000, n_features=15, n_informative=8,
                                 n_redundant=0, n_clusters_per_class=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                          random_state=42, stratify=y)
        
        # 다양한 다양성을 가진 앙상블 생성
        self._create_diverse_ensembles(X_train, y_train, X_test, y_test)
        
        # 다양성 vs 성능 분석
        self._analyze_diversity_performance_tradeoff(X_train, y_train, X_test, y_test)
        
    def _create_diverse_ensembles(self, X_train, y_train, X_test, y_test):
        """다양한 다양성을 가진 앙상블 생성"""
        print(f"\n🎭 다양성이 다른 앙상블들:")
        
        # 1. 낮은 다양성 앙상블 (유사한 모델들)
        low_diversity_models = [
            RandomForestClassifier(n_estimators=100, max_depth=5, random_state=i)
            for i in range(5)
        ]
        
        # 2. 중간 다양성 앙상블 (다른 하이퍼파라미터)
        medium_diversity_models = [
            RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42),
            RandomForestClassifier(n_estimators=100, max_depth=7, random_state=42),
            ExtraTreesClassifier(n_estimators=100, max_depth=5, random_state=42),
            GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42),
            AdaBoostClassifier(n_estimators=100, random_state=42)
        ]
        
        # 3. 높은 다양성 앙상블 (완전히 다른 알고리즘들)
        high_diversity_models = [
            RandomForestClassifier(n_estimators=100, random_state=42),
            SVC(probability=True, random_state=42),
            KNeighborsClassifier(n_neighbors=5),
            GaussianNB(),
            LogisticRegression(random_state=42)
        ]
        
        ensembles = {
            '낮은 다양성': low_diversity_models,
            '중간 다양성': medium_diversity_models,
            '높은 다양성': high_diversity_models
        }
        
        results = []
        
        for ensemble_name, models in ensembles.items():
            print(f"  {ensemble_name} 앙상블 분석 중...")
            
            # 모든 모델 훈련
            for model in models:
                model.fit(X_train, y_train)
            
            # 예측 수집
            predictions = []
            probabilities = []
            
            for model in models:
                pred = model.predict(X_test)
                predictions.append(pred)
                
                if hasattr(model, 'predict_proba'):
                    proba = model.predict_proba(X_test)[:, 1]
                    probabilities.append(proba)
                else:
                    # SVM의 경우 decision_function 사용
                    decision = model.decision_function(X_test)
                    probabilities.append(decision)
            
            predictions = np.array(predictions)
            probabilities = np.array(probabilities)
            
            # 다양성 측정
            diversity_metrics = self._calculate_ensemble_diversity(predictions, probabilities)
            
            # 앙상블 성능 (다수결 투표)
            ensemble_pred = np.apply_along_axis(
                lambda x: np.bincount(x).argmax(), 
                axis=0, arr=predictions
            )
            ensemble_accuracy = accuracy_score(y_test, ensemble_pred)
            
            results.append({
                '앙상블': ensemble_name,
                '정확도': f"{ensemble_accuracy:.4f}",
                'Q-통계량': f"{diversity_metrics['q_statistic']:.4f}",
                '상관계수': f"{diversity_metrics['correlation']:.4f}",
                '불일치율': f"{diversity_metrics['disagreement']:.4f}"
            })
        
        # 결과 출력
        results_df = pd.DataFrame(results)
        print(f"\n📊 앙상블별 다양성과 성능:")
        print(results_df.to_string(index=False))
        
    def _calculate_ensemble_diversity(self, predictions, probabilities):
        """앙상블 다양성 계산"""
        n_models = len(predictions)
        n_samples = len(predictions[0])
        
        # Q-통계량 계산
        q_statistics = []
        correlations = []
        disagreements = []
        
        for i in range(n_models):
            for j in range(i+1, n_models):
                # Q-통계량
                n11 = np.sum((predictions[i] == 1) & (predictions[j] == 1))
                n10 = np.sum((predictions[i] == 1) & (predictions[j] == 0))
                n01 = np.sum((predictions[i] == 0) & (predictions[j] == 1))
                n00 = np.sum((predictions[i] == 0) & (predictions[j] == 0))
                
                if (n11 * n00 + n10 * n01) != 0:
                    q = (n11 * n00 - n10 * n01) / (n11 * n00 + n10 * n01)
                    q_statistics.append(q)
                
                # 상관계수 (확률 기반)
                if len(probabilities) > i and len(probabilities) > j:
                    corr = np.corrcoef(probabilities[i], probabilities[j])[0, 1]
                    if not np.isnan(corr):
                        correlations.append(corr)
                
                # 불일치율
                disagreement = np.mean(predictions[i] != predictions[j])
                disagreements.append(disagreement)
        
        return {
            'q_statistic': np.mean(q_statistics) if q_statistics else 0,
            'correlation': np.mean(correlations) if correlations else 0,
            'disagreement': np.mean(disagreements) if disagreements else 0
        }
        
    def _analyze_diversity_performance_tradeoff(self, X_train, y_train, X_test, y_test):
        """다양성 vs 성능 트레이드오프 분석"""
        print(f"\n⚖️ 다양성 vs 성능 트레이드오프:")
        
        # 다양한 앙상블 크기와 구성으로 실험
        base_models = [
            RandomForestClassifier(n_estimators=100, random_state=42),
            ExtraTreesClassifier(n_estimators=100, random_state=42),
            GradientBoostingClassifier(n_estimators=100, random_state=42),
            SVC(probability=True, random_state=42),
            KNeighborsClassifier(n_neighbors=5),
            LogisticRegression(random_state=42),
            GaussianNB()
        ]
        
        # 모델들을 순차적으로 추가하면서 성능과 다양성 측정
        ensemble_sizes = range(2, len(base_models) + 1)
        diversities = []
        performances = []
        
        for size in ensemble_sizes:
            current_models = base_models[:size]
            
            # 모델 훈련
            for model in current_models:
                model.fit(X_train, y_train)
            
            # 예측 생성
            predictions = []
            probabilities = []
            
            for model in current_models:
                pred = model.predict(X_test)
                predictions.append(pred)
                
                if hasattr(model, 'predict_proba'):
                    proba = model.predict_proba(X_test)[:, 1]
                else:
                    proba = model.decision_function(X_test)
                probabilities.append(proba)
            
            predictions = np.array(predictions)
            probabilities = np.array(probabilities)
            
            # 다양성 측정
            diversity = self._calculate_ensemble_diversity(predictions, probabilities)
            diversities.append(diversity['disagreement'])
            
            # 성능 측정 (다수결)
            ensemble_pred = np.apply_along_axis(
                lambda x: np.bincount(x).argmax(), axis=0, arr=predictions
            )
            accuracy = accuracy_score(y_test, ensemble_pred)
            performances.append(accuracy)
        
        # 시각화
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(ensemble_sizes, performances, 'bo-', linewidth=2, markersize=8, label='성능')
        plt.xlabel('앙상블 크기')
        plt.ylabel('정확도')
        plt.title('앙상블 크기 vs 성능')
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.scatter(diversities, performances, s=100, c=ensemble_sizes, 
                   cmap='viridis', alpha=0.7)
        plt.xlabel('다양성 (불일치율)')
        plt.ylabel('정확도')
        plt.title('다양성 vs 성능')
        plt.colorbar(label='앙상블 크기')
        plt.grid(True, alpha=0.3)
        
        # 트렌드 라인
        z = np.polyfit(diversities, performances, 1)
        p = np.poly1d(z)
        plt.plot(diversities, p(diversities), "r--", alpha=0.8, label='트렌드')
        plt.legend()
        
        plt.tight_layout()
        plt.show()
        
        # 최적 지점 찾기
        # 성능과 다양성의 곱을 최대화하는 지점
        combined_score = np.array(performances) * np.array(diversities)
        optimal_idx = np.argmax(combined_score)
        optimal_size = ensemble_sizes[optimal_idx]
        
        print(f"  📈 다양성-성능 분석 결과:")
        print(f"    최적 앙상블 크기: {optimal_size}")
        print(f"    최적점 성능: {performances[optimal_idx]:.4f}")
        print(f"    최적점 다양성: {diversities[optimal_idx]:.4f}")
        
        print(f"\n  💡 관찰 결과:")
        print(f"    • 다양성과 성능 간 복잡한 관계")
        print(f"    • 적절한 다양성이 성능 향상에 도움")
        print(f"    • 과도한 다양성은 성능 저하 가능")

def main():
    """메인 실행 함수"""
    print("🎯 머신러닝 고급 과정 - Week 1: 고급 앙상블 기법")
    print("=" * 80)
    
    advanced_ensemble = AdvancedEnsembleTutorial()
    
    try:
        # 1. 고급 앙상블 개념 시연
        advanced_ensemble.demonstrate_advanced_ensemble_concepts()
        
        # 2. 고급 그래디언트 부스팅
        advanced_ensemble.advanced_gradient_boosting()
        
        # 3. 스태킹과 블렌딩
        advanced_ensemble.stacking_and_blending()
        
        # 4. 베이지안 모델 평균화
        advanced_ensemble.bayesian_model_averaging()
        
        # 5. 앙상블 다양성 최적화
        advanced_ensemble.ensemble_diversity_optimization()
        
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("🎉 고급 앙상블 기법 학습이 완료되었습니다!")
    print("다음 주제: Week 2 - 고급 클러스터링")
    print("=" * 80)

if __name__ == "__main__":
    main()