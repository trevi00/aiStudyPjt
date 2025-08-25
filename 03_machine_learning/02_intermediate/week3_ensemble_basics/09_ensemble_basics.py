"""
머신러닝 중급 과정 - Week 3: 앙상블 기초 (Ensemble Basics)

학습 목표:
1. 배깅과 부스팅의 핵심 개념 이해
2. 랜덤 포레스트의 원리와 구현
3. AdaBoost 알고리즘의 동작 방식
4. 투표 분류기와 앙상블 다양성 분석

작성자: AI 튜터
작성일: 2025년
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split, cross_val_score, validation_curve
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier, 
                            BaggingClassifier, VotingClassifier, ExtraTreesClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class EnsembleTutorial:
    """앙상블 기초 학습을 위한 종합 클래스"""
    
    def __init__(self):
        """초기화"""
        self.models = {}
        self.results = {}
        
    def demonstrate_ensemble_concept(self):
        """앙상블의 기본 개념 시연"""
        print("=" * 60)
        print("🎯 앙상블 학습의 핵심 아이디어")
        print("=" * 60)
        
        print("\n📚 앙상블 학습의 원리:")
        print("  '지혜의 군중 (Wisdom of Crowds)'")
        print("  - 여러 약한 학습기의 조합으로 강한 학습기 생성")
        print("  - 개별 모델의 오차를 상쇄하여 전체 성능 향상")
        print("  - 분산 감소와 편향 감소를 통한 일반화 성능 개선")
        
        print("\n🔧 주요 앙상블 기법:")
        print("  1. 배깅 (Bagging): Bootstrap AGGregatING")
        print("     - 병렬 학습, 분산 감소")
        print("     - 예: 랜덤 포레스트")
        
        print("  2. 부스팅 (Boosting): Adaptive Boosting")
        print("     - 순차 학습, 편향 감소")
        print("     - 예: AdaBoost, Gradient Boosting")
        
        print("  3. 투표 (Voting): 서로 다른 알고리즘 결합")
        print("     - 하드 투표: 다수결")
        print("     - 소프트 투표: 확률 평균")
        
        # 간단한 시뮬레이션으로 앙상블 효과 보여주기
        print("\n🎲 앙상블 효과 시뮬레이션:")
        self._simulate_ensemble_effect()
        
    def _simulate_ensemble_effect(self):
        """앙상블 효과 시뮬레이션"""
        np.random.seed(42)
        
        # 약한 학습기들의 정확도 (60% 가정)
        individual_accuracy = 0.6
        n_classifiers = [1, 3, 5, 7, 9, 11, 15, 21, 31]
        
        ensemble_accuracies = []
        
        for n in n_classifiers:
            # 이항분포를 사용한 다수결 투표 시뮬레이션
            # 과반수가 맞춰야 앙상블이 성공
            threshold = n // 2 + 1
            
            # 각 분류기가 맞출 확률이 individual_accuracy인 경우
            # 적어도 threshold개 이상이 맞출 확률 계산
            prob_success = 0
            for k in range(threshold, n + 1):
                # 이항분포 확률 계산
                from math import comb
                prob_k = comb(n, k) * (individual_accuracy ** k) * ((1 - individual_accuracy) ** (n - k))
                prob_success += prob_k
            
            ensemble_accuracies.append(prob_success)
        
        # 시각화
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(n_classifiers, ensemble_accuracies, 'bo-', linewidth=2, markersize=8)
        plt.axhline(y=individual_accuracy, color='red', linestyle='--', 
                   label=f'개별 분류기 ({individual_accuracy:.1%})')
        plt.xlabel('분류기 개수')
        plt.ylabel('앙상블 정확도')
        plt.title('분류기 개수에 따른 앙상블 성능')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 다양한 개별 성능에서의 앙상블 효과
        plt.subplot(1, 2, 2)
        individual_accs = np.arange(0.51, 0.85, 0.02)
        ensemble_n5 = []
        ensemble_n15 = []
        
        for acc in individual_accs:
            # 5개 분류기
            prob_5 = sum(comb(5, k) * (acc ** k) * ((1 - acc) ** (5 - k)) 
                        for k in range(3, 6))
            ensemble_n5.append(prob_5)
            
            # 15개 분류기
            prob_15 = sum(comb(15, k) * (acc ** k) * ((1 - acc) ** (15 - k)) 
                         for k in range(8, 16))
            ensemble_n15.append(prob_15)
        
        plt.plot(individual_accs, individual_accs, 'k--', label='개별 분류기')
        plt.plot(individual_accs, ensemble_n5, 'ro-', label='앙상블 (5개)', alpha=0.7)
        plt.plot(individual_accs, ensemble_n15, 'bo-', label='앙상블 (15개)', alpha=0.7)
        plt.xlabel('개별 분류기 정확도')
        plt.ylabel('정확도')
        plt.title('개별 성능에 따른 앙상블 효과')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"  📈 결과:")
        print(f"    - 개별 분류기 60% → 15개 앙상블 {ensemble_accuracies[6]:.1%}")
        print(f"    - 분류기가 많을수록 성능 향상 (수렴)")
        print(f"    - 개별 성능이 50%보다 높아야 효과적")
        
    def bagging_demonstration(self):
        """배깅(Bagging) 시연"""
        print("\n" + "=" * 60)
        print("🎒 배깅 (Bootstrap Aggregating)")
        print("=" * 60)
        
        # 데이터셋 준비
        X, y = make_classification(n_samples=1000, n_features=10, n_classes=2, 
                                 n_redundant=0, n_informative=8, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        print("🔄 배깅의 핵심 과정:")
        print("  1. 원본 데이터에서 복원 추출로 부트스트랩 샘플 생성")
        print("  2. 각 부트스트랩 샘플로 개별 모델 훈련")
        print("  3. 모든 모델의 예측을 평균 또는 투표로 결합")
        
        # 부트스트랩 샘플링 시각화
        self._visualize_bootstrap_sampling(X_train, y_train)
        
        # 단일 의사결정트리 vs 배깅 비교
        models = {
            '단일 의사결정트리': DecisionTreeClassifier(random_state=42),
            '배깅 (10개 트리)': BaggingClassifier(
                DecisionTreeClassifier(), n_estimators=10, random_state=42
            ),
            '배깅 (50개 트리)': BaggingClassifier(
                DecisionTreeClassifier(), n_estimators=50, random_state=42
            ),
            '배깅 (100개 트리)': BaggingClassifier(
                DecisionTreeClassifier(), n_estimators=100, random_state=42
            )
        }
        
        results = []
        for name, model in models.items():
            # 교차검증
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            
            # 테스트 성능
            model.fit(X_train, y_train)
            test_score = model.score(X_test, y_test)
            
            results.append({
                '모델': name,
                'CV 평균': f"{cv_scores.mean():.4f}",
                'CV 표준편차': f"{cv_scores.std():.4f}",
                '테스트 정확도': f"{test_score:.4f}"
            })
        
        results_df = pd.DataFrame(results)
        print(f"\n📊 배깅 효과 분석:")
        print(results_df.to_string(index=False))
        
        # 트리 개수에 따른 성능 변화
        self._analyze_n_estimators_effect(X_train, y_train, X_test, y_test)
        
    def _visualize_bootstrap_sampling(self, X, y):
        """부트스트랩 샘플링 시각화"""
        if X.shape[1] >= 2:
            plt.figure(figsize=(15, 5))
            
            # 원본 데이터
            plt.subplot(1, 3, 1)
            colors = ['red', 'blue']
            for i in range(2):
                mask = y == i
                plt.scatter(X[mask, 0], X[mask, 1], c=colors[i], alpha=0.6, label=f'클래스 {i}')
            plt.title('원본 데이터')
            plt.xlabel('특성 1')
            plt.ylabel('특성 2')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 부트스트랩 샘플들
            np.random.seed(42)
            for i, title in enumerate(['부트스트랩 샘플 1', '부트스트랩 샘플 2'], 2):
                plt.subplot(1, 3, i)
                
                # 부트스트랩 샘플링
                n_samples = len(X)
                bootstrap_idx = np.random.choice(n_samples, n_samples, replace=True)
                X_bootstrap = X[bootstrap_idx]
                y_bootstrap = y[bootstrap_idx]
                
                for j in range(2):
                    mask = y_bootstrap == j
                    plt.scatter(X_bootstrap[mask, 0], X_bootstrap[mask, 1], 
                               c=colors[j], alpha=0.6, label=f'클래스 {j}')
                
                plt.title(title)
                plt.xlabel('특성 1')
                plt.ylabel('특성 2')
                plt.legend()
                plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print("  💡 부트스트랩 샘플링 특징:")
            print("    - 복원 추출로 일부 샘플은 중복, 일부는 제외")
            print("    - 각 샘플은 원본과 다른 분포를 가짐")
            print("    - 다양성 증가로 과적합 감소 효과")
    
    def _analyze_n_estimators_effect(self, X_train, y_train, X_test, y_test):
        """트리 개수에 따른 성능 변화 분석"""
        n_estimators_range = [1, 5, 10, 20, 50, 100, 200]
        train_scores = []
        test_scores = []
        
        for n in n_estimators_range:
            model = BaggingClassifier(
                DecisionTreeClassifier(), 
                n_estimators=n, 
                random_state=42
            )
            model.fit(X_train, y_train)
            
            train_score = model.score(X_train, y_train)
            test_score = model.score(X_test, y_test)
            
            train_scores.append(train_score)
            test_scores.append(test_score)
        
        plt.figure(figsize=(10, 6))
        plt.plot(n_estimators_range, train_scores, 'o-', label='훈련 정확도', linewidth=2)
        plt.plot(n_estimators_range, test_scores, 's-', label='테스트 정확도', linewidth=2)
        plt.xlabel('트리 개수 (n_estimators)')
        plt.ylabel('정확도')
        plt.title('트리 개수에 따른 배깅 성능 변화')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xscale('log')
        plt.show()
        
        print(f"  📈 최적 트리 개수: {n_estimators_range[np.argmax(test_scores)]}개")
        print(f"  📈 최고 테스트 성능: {max(test_scores):.4f}")
        
    def random_forest_deep_dive(self):
        """랜덤 포레스트 심화 분석"""
        print("\n" + "=" * 60)
        print("🌲 랜덤 포레스트 (Random Forest)")
        print("=" * 60)
        
        print("🎯 랜덤 포레스트 = 배깅 + 특성 무작위 선택")
        print("  - 각 트리마다 무작위로 특성 부분집합 선택")
        print("  - 트리 간 상관관계 감소로 다양성 증대")
        print("  - 특성 중요도 자동 계산 기능")
        
        # 유방암 데이터셋 사용
        cancer = load_breast_cancer()
        X, y = cancer.data, cancer.target
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 랜덤 포레스트 하이퍼파라미터 분석
        print(f"\n🔧 하이퍼파라미터 효과 분석:")
        
        # 1. max_features 효과
        max_features_options = ['sqrt', 'log2', 0.5, 1.0]
        max_features_results = []
        
        for max_feat in max_features_options:
            rf = RandomForestClassifier(n_estimators=100, max_features=max_feat, random_state=42)
            cv_scores = cross_val_score(rf, X_train_scaled, y_train, cv=5)
            max_features_results.append({
                'max_features': str(max_feat),
                'CV 평균': f"{cv_scores.mean():.4f}",
                'CV 표준편차': f"{cv_scores.std():.4f}"
            })
        
        print(f"\n  📊 max_features 효과:")
        max_feat_df = pd.DataFrame(max_features_results)
        print(max_feat_df.to_string(index=False))
        
        # 최적 모델 훈련
        best_rf = RandomForestClassifier(n_estimators=100, max_features='sqrt', random_state=42)
        best_rf.fit(X_train_scaled, y_train)
        
        # 예측 및 평가
        y_pred = best_rf.predict(X_test_scaled)
        test_accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n🎯 랜덤 포레스트 최종 성능:")
        print(f"  테스트 정확도: {test_accuracy:.4f}")
        
        # 특성 중요도 분석
        self._analyze_feature_importance(best_rf, cancer.feature_names)
        
        # Out-of-Bag (OOB) 점수
        rf_oob = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=42)
        rf_oob.fit(X_train_scaled, y_train)
        
        print(f"\n📊 Out-of-Bag 평가:")
        print(f"  OOB 점수: {rf_oob.oob_score_:.4f}")
        print(f"  테스트 점수: {rf_oob.score(X_test_scaled, y_test):.4f}")
        print("  💡 OOB 점수는 교차검증 없이 일반화 성능 추정 가능")
        
        self.models['random_forest'] = best_rf
        
    def _analyze_feature_importance(self, model, feature_names):
        """특성 중요도 분석"""
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(12, 8))
        
        # 상위 15개 특성만 표시
        n_features = min(15, len(feature_names))
        
        plt.barh(range(n_features), importances[indices[:n_features]])
        plt.yticks(range(n_features), [feature_names[i] for i in indices[:n_features]])
        plt.xlabel('특성 중요도')
        plt.title('랜덤 포레스트 특성 중요도 (상위 15개)')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"  🏆 가장 중요한 특성 3개:")
        for i in range(3):
            idx = indices[i]
            print(f"    {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
            
    def boosting_with_adaboost(self):
        """AdaBoost 부스팅 알고리즘"""
        print("\n" + "=" * 60)
        print("🚀 AdaBoost (Adaptive Boosting)")
        print("=" * 60)
        
        print("🎯 AdaBoost 핵심 아이디어:")
        print("  1. 약한 학습기들을 순차적으로 훈련")
        print("  2. 이전 모델이 틀린 샘플에 더 높은 가중치 부여")
        print("  3. 각 모델의 성능에 따라 최종 투표 가중치 결정")
        print("  4. 편향을 줄이고 복잡한 결정 경계 형성")
        
        # 와인 데이터셋 사용 (다중 클래스)
        wine = load_wine()
        X, y = wine.data, wine.target
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # AdaBoost vs 단일 모델 비교
        models = {
            '결정 트리 (단일)': DecisionTreeClassifier(max_depth=1, random_state=42),
            'AdaBoost (10개)': AdaBoostClassifier(
                DecisionTreeClassifier(max_depth=1), 
                n_estimators=10, random_state=42
            ),
            'AdaBoost (50개)': AdaBoostClassifier(
                DecisionTreeClassifier(max_depth=1), 
                n_estimators=50, random_state=42
            ),
            'AdaBoost (100개)': AdaBoostClassifier(
                DecisionTreeClassifier(max_depth=1), 
                n_estimators=100, random_state=42
            )
        }
        
        results = []
        for name, model in models.items():
            # 교차검증
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
            
            # 테스트 성능
            model.fit(X_train_scaled, y_train)
            test_score = model.score(X_test_scaled, y_test)
            
            results.append({
                '모델': name,
                'CV 평균': f"{cv_scores.mean():.4f}",
                'CV 표준편차': f"{cv_scores.std():.4f}",
                '테스트 정확도': f"{test_score:.4f}"
            })
        
        results_df = pd.DataFrame(results)
        print(f"\n📊 AdaBoost 성능 분석:")
        print(results_df.to_string(index=False))
        
        # AdaBoost 훈련 과정 시각화
        self._visualize_adaboost_training(X_train_scaled, y_train)
        
        # 학습률 효과 분석
        self._analyze_learning_rate_effect(X_train_scaled, y_train, X_test_scaled, y_test)
        
        self.models['adaboost'] = models['AdaBoost (50개)']
        
    def _visualize_adaboost_training(self, X, y):
        """AdaBoost 훈련 과정 시각화"""
        # 간단한 2D 데이터로 변환 (첫 2개 주성분)
        from sklearn.decomposition import PCA
        
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X)
        
        # AdaBoost 단계별 훈련
        ada = AdaBoostClassifier(
            DecisionTreeClassifier(max_depth=1), 
            n_estimators=5, 
            random_state=42
        )
        ada.fit(X_2d, y)
        
        plt.figure(figsize=(15, 10))
        
        # 각 스테이지별 결정 경계 표시
        for i in range(min(5, len(ada.estimators_))):
            plt.subplot(2, 3, i+1)
            
            # 개별 약한 학습기의 결정 경계
            estimator = ada.estimators_[i]
            
            h = 0.1
            x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
            y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
            xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                                np.arange(y_min, y_max, h))
            
            Z = estimator.predict(np.c_[xx.ravel(), yy.ravel()])
            Z = Z.reshape(xx.shape)
            
            plt.contourf(xx, yy, Z, alpha=0.4, cmap=plt.cm.RdYlBu)
            
            # 데이터 포인트
            colors = ['red', 'green', 'blue']
            for j in range(3):
                mask = y == j
                plt.scatter(X_2d[mask, 0], X_2d[mask, 1], 
                           c=colors[j], label=f'클래스 {j}', alpha=0.7)
            
            weight = ada.estimator_weights_[i]
            plt.title(f'약한 학습기 {i+1}\n가중치: {weight:.3f}')
            plt.xlabel('주성분 1')
            plt.ylabel('주성분 2')
            if i == 0:
                plt.legend()
        
        # 최종 앙상블 결정 경계
        plt.subplot(2, 3, 6)
        Z_final = ada.predict(np.c_[xx.ravel(), yy.ravel()])
        Z_final = Z_final.reshape(xx.shape)
        
        plt.contourf(xx, yy, Z_final, alpha=0.4, cmap=plt.cm.RdYlBu)
        
        for j in range(3):
            mask = y == j
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1], 
                       c=colors[j], label=f'클래스 {j}', alpha=0.7)
        
        plt.title('최종 앙상블')
        plt.xlabel('주성분 1')
        plt.ylabel('주성분 2')
        plt.legend()
        
        plt.tight_layout()
        plt.show()
        
    def _analyze_learning_rate_effect(self, X_train, y_train, X_test, y_test):
        """학습률 효과 분석"""
        learning_rates = [0.1, 0.5, 1.0, 1.5, 2.0]
        train_scores = []
        test_scores = []
        
        for lr in learning_rates:
            ada = AdaBoostClassifier(
                DecisionTreeClassifier(max_depth=1),
                n_estimators=50,
                learning_rate=lr,
                random_state=42
            )
            ada.fit(X_train, y_train)
            
            train_score = ada.score(X_train, y_train)
            test_score = ada.score(X_test, y_test)
            
            train_scores.append(train_score)
            test_scores.append(test_score)
        
        plt.figure(figsize=(10, 6))
        plt.plot(learning_rates, train_scores, 'o-', label='훈련 정확도', linewidth=2)
        plt.plot(learning_rates, test_scores, 's-', label='테스트 정확도', linewidth=2)
        plt.xlabel('학습률 (Learning Rate)')
        plt.ylabel('정확도')
        plt.title('학습률이 AdaBoost 성능에 미치는 영향')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        best_lr_idx = np.argmax(test_scores)
        print(f"  🏆 최적 학습률: {learning_rates[best_lr_idx]}")
        print(f"  📈 최고 테스트 성능: {test_scores[best_lr_idx]:.4f}")
        
    def voting_classifier_demo(self):
        """투표 분류기 시연"""
        print("\n" + "=" * 60)
        print("🗳️ 투표 분류기 (Voting Classifier)")
        print("=" * 60)
        
        print("🎯 투표 분류기의 아이디어:")
        print("  - 서로 다른 알고리즘들의 예측을 결합")
        print("  - 하드 투표: 다수결 (클래스 예측)")
        print("  - 소프트 투표: 확률 평균 (일반적으로 더 좋음)")
        
        # 데이터 준비
        X, y = make_classification(n_samples=1000, n_features=20, n_classes=3, 
                                 n_redundant=0, n_informative=15, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        # 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 다양한 개별 분류기들
        individual_classifiers = {
            '로지스틱 회귀': LogisticRegression(random_state=42),
            '랜덤 포레스트': RandomForestClassifier(n_estimators=50, random_state=42),
            'SVM': SVC(probability=True, random_state=42),  # 확률 예측 위해
            'k-NN': KNeighborsClassifier(n_neighbors=5),
            '나이브 베이즈': GaussianNB()
        }
        
        # 개별 분류기 성능 평가
        individual_results = []
        fitted_classifiers = []
        
        for name, clf in individual_classifiers.items():
            cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=5)
            clf.fit(X_train_scaled, y_train)
            test_score = clf.score(X_test_scaled, y_test)
            
            individual_results.append({
                '분류기': name,
                'CV 평균': f"{cv_scores.mean():.4f}",
                '테스트 정확도': f"{test_score:.4f}"
            })
            
            fitted_classifiers.append((name, clf))
        
        print(f"\n📊 개별 분류기 성능:")
        individual_df = pd.DataFrame(individual_results)
        print(individual_df.to_string(index=False))
        
        # 투표 분류기 생성
        hard_voting = VotingClassifier(
            estimators=fitted_classifiers,
            voting='hard'
        )
        
        soft_voting = VotingClassifier(
            estimators=fitted_classifiers,
            voting='soft'
        )
        
        # 투표 분류기 성능 평가
        voting_results = []
        
        for name, voting_clf in [('하드 투표', hard_voting), ('소프트 투표', soft_voting)]:
            cv_scores = cross_val_score(voting_clf, X_train_scaled, y_train, cv=5)
            voting_clf.fit(X_train_scaled, y_train)
            test_score = voting_clf.score(X_test_scaled, y_test)
            
            voting_results.append({
                '투표 방식': name,
                'CV 평균': f"{cv_scores.mean():.4f}",
                '테스트 정확도': f"{test_score:.4f}"
            })
        
        print(f"\n🗳️ 투표 분류기 성능:")
        voting_df = pd.DataFrame(voting_results)
        print(voting_df.to_string(index=False))
        
        # 예측 다양성 분석
        self._analyze_prediction_diversity(fitted_classifiers, X_test_scaled, y_test)
        
        self.models['voting_soft'] = soft_voting
        
    def _analyze_prediction_diversity(self, classifiers, X_test, y_test):
        """예측 다양성 분석"""
        predictions = {}
        
        # 각 분류기의 예측 수집
        for name, clf in classifiers:
            pred = clf.predict(X_test)
            predictions[name] = pred
        
        # 예측 일치도 매트릭스 계산
        classifier_names = list(predictions.keys())
        n_classifiers = len(classifier_names)
        agreement_matrix = np.zeros((n_classifiers, n_classifiers))
        
        for i, name1 in enumerate(classifier_names):
            for j, name2 in enumerate(classifier_names):
                agreement = np.mean(predictions[name1] == predictions[name2])
                agreement_matrix[i, j] = agreement
        
        # 히트맵으로 시각화
        plt.figure(figsize=(10, 8))
        sns.heatmap(agreement_matrix, annot=True, fmt='.3f', cmap='Blues',
                   xticklabels=classifier_names, yticklabels=classifier_names)
        plt.title('분류기 간 예측 일치도')
        plt.xlabel('분류기')
        plt.ylabel('분류기')
        plt.tight_layout()
        plt.show()
        
        # 다양성 지표 계산
        print(f"\n📊 예측 다양성 분석:")
        
        # 평균 일치도 (대각선 제외)
        mask = ~np.eye(n_classifiers, dtype=bool)
        avg_agreement = agreement_matrix[mask].mean()
        print(f"  평균 예측 일치도: {avg_agreement:.4f}")
        
        # 가장 다양한 쌍
        min_agreement_idx = np.unravel_index(
            np.argmin(agreement_matrix + np.eye(n_classifiers)), 
            agreement_matrix.shape
        )
        most_diverse_pair = (classifier_names[min_agreement_idx[0]], 
                           classifier_names[min_agreement_idx[1]])
        min_agreement = agreement_matrix[min_agreement_idx]
        
        print(f"  가장 다양한 쌍: {most_diverse_pair[0]} vs {most_diverse_pair[1]}")
        print(f"  일치도: {min_agreement:.4f}")
        
        print(f"\n  💡 다양성이 높을수록 앙상블 효과 증대")
        print(f"     (단, 개별 성능이 너무 낮으면 역효과)")
        
    def ensemble_diversity_analysis(self):
        """앙상블 다양성 심화 분석"""
        print("\n" + "=" * 60)
        print("🎨 앙상블 다양성 측정과 분석")
        print("=" * 60)
        
        # 데이터 준비
        X, y = make_classification(n_samples=800, n_features=15, n_classes=2, 
                                 n_redundant=0, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        print("🔍 다양성 측정 지표들:")
        print("  1. Q-통계량: 분류기 쌍 간 상관관계")
        print("  2. 상관계수: 예측 확률 간 선형 관계")
        print("  3. 불일치 측정: 예측이 다른 비율")
        print("  4. Double Fault: 둘 다 틀리는 비율")
        
        # 다양한 설정의 랜덤 포레스트로 다양성 실험
        rf_configs = [
            {'max_features': 'sqrt', 'max_depth': None, 'name': 'RF_기본'},
            {'max_features': 1.0, 'max_depth': 5, 'name': 'RF_제한적'},
            {'max_features': 0.3, 'max_depth': 10, 'name': 'RF_다양성'},
            {'max_features': 'log2', 'max_depth': 15, 'name': 'RF_균형'}
        ]
        
        diversity_results = []
        
        for config in rf_configs:
            name = config.pop('name')
            rf = RandomForestClassifier(n_estimators=20, random_state=42, **config)
            rf.fit(X_train, y_train)
            
            # 개별 트리들의 예측 수집
            tree_predictions = []
            for tree in rf.estimators_:
                pred = tree.predict(X_test)
                tree_predictions.append(pred)
            
            # 다양성 지표 계산
            diversity_metrics = self._calculate_diversity_metrics(tree_predictions, y_test)
            
            # 앙상블 성능
            ensemble_acc = rf.score(X_test, y_test)
            
            result = {
                '설정': name,
                '앙상블 정확도': f"{ensemble_acc:.4f}",
                **{f"{k}": f"{v:.4f}" for k, v in diversity_metrics.items()}
            }
            diversity_results.append(result)
        
        diversity_df = pd.DataFrame(diversity_results)
        print(f"\n📊 다양성과 성능 관계:")
        print(diversity_df.to_string(index=False))
        
        # 다양성 vs 성능 시각화
        self._visualize_diversity_vs_performance(diversity_df)
        
    def _calculate_diversity_metrics(self, predictions_list, y_true):
        """다양성 지표들 계산"""
        n_classifiers = len(predictions_list)
        n_samples = len(y_true)
        
        # Q-통계량 계산
        q_stats = []
        disagreements = []
        double_faults = []
        
        for i in range(n_classifiers):
            for j in range(i+1, n_classifiers):
                pred1, pred2 = predictions_list[i], predictions_list[j]
                
                # 2x2 분할표
                n11 = np.sum((pred1 == y_true) & (pred2 == y_true))
                n10 = np.sum((pred1 == y_true) & (pred2 != y_true))
                n01 = np.sum((pred1 != y_true) & (pred2 == y_true))
                n00 = np.sum((pred1 != y_true) & (pred2 != y_true))
                
                # Q-통계량
                if (n11 * n00 + n10 * n01) != 0:
                    q = (n11 * n00 - n10 * n01) / (n11 * n00 + n10 * n01)
                    q_stats.append(q)
                
                # 불일치 비율
                disagreement = np.mean(pred1 != pred2)
                disagreements.append(disagreement)
                
                # Double Fault
                double_fault = n00 / n_samples
                double_faults.append(double_fault)
        
        return {
            '평균_Q통계량': np.mean(q_stats) if q_stats else 0,
            '평균_불일치비율': np.mean(disagreements),
            '평균_이중오류': np.mean(double_faults)
        }
        
    def _visualize_diversity_vs_performance(self, diversity_df):
        """다양성 vs 성능 관계 시각화"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        metrics = ['평균_Q통계량', '평균_불일치비율', '평균_이중오류']
        titles = ['Q-통계량 vs 성능', '불일치비율 vs 성능', '이중오류 vs 성능']
        
        accuracy = diversity_df['앙상블 정확도'].astype(float)
        
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i]
            metric_values = diversity_df[metric].astype(float)
            
            ax.scatter(metric_values, accuracy, s=100, alpha=0.7)
            
            # 설정 이름 표시
            for j, name in enumerate(diversity_df['설정']):
                ax.annotate(name, (metric_values.iloc[j], accuracy.iloc[j]), 
                           xytext=(5, 5), textcoords='offset points', fontsize=9)
            
            ax.set_xlabel(metric.replace('_', ' '))
            ax.set_ylabel('앙상블 정확도')
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"\n💡 다양성-성능 트레이드오프:")
        print(f"  - 높은 다양성이 항상 좋은 것은 아님")
        print(f"  - 개별 성능과 다양성의 균형이 중요")
        print(f"  - 과도한 다양성은 개별 성능을 해칠 수 있음")
        
    def practical_tips_and_comparison(self):
        """실전 팁 및 앙상블 기법 비교"""
        print("\n" + "=" * 60)
        print("💡 앙상블 실전 활용 가이드")
        print("=" * 60)
        
        print("🎯 앙상블 기법 선택 가이드:")
        
        print("\n  🎒 배깅 (Bagging) - 랜덤 포레스트:")
        print("    언제: 과적합 문제, 안정적인 성능 원할 때")
        print("    장점: 병렬 훈련, 과적합 감소, 특성 중요도")
        print("    단점: 해석성 저하, 메모리 사용량 많음")
        print("    설정: n_estimators=100~500, max_features='sqrt'")
        
        print("\n  🚀 부스팅 (Boosting) - AdaBoost, Gradient Boosting:")
        print("    언제: 편향 높은 모델, 복잡한 패턴 학습")
        print("    장점: 높은 성능, 편향 감소")
        print("    단점: 순차 학습, 과적합 위험, 노이즈 민감")
        print("    설정: learning_rate=0.1~1.0, n_estimators 조심스럽게")
        
        print("\n  🗳️ 투표 (Voting) - 이종 모델 결합:")
        print("    언제: 다양한 알고리즘 각각 장점 있을 때")
        print("    장점: 서로 다른 편향 상쇄")
        print("    단점: 복잡성, 훈련 시간")
        print("    설정: 성능 비슷한 모델들, 소프트 투표 선호")
        
        print("\n🛠️ 하이퍼파라미터 튜닝 팁:")
        print("  • 랜덤 포레스트:")
        print("    - n_estimators: 100부터 시작, 성능 포화점까지")
        print("    - max_features: sqrt(n_features) 추천")
        print("    - max_depth: None부터 시작, 과적합 시 제한")
        print("    - min_samples_split: 2~10")
        
        print("\n  • AdaBoost:")
        print("    - n_estimators: 50~200 (과적합 주의)")
        print("    - learning_rate: 0.1~2.0")
        print("    - base_estimator: 약한 학습기 (max_depth=1~3)")
        
        print("\n🔍 성능 향상 전략:")
        print("  1. 다양성 증대:")
        print("     - 서로 다른 알고리즘 조합")
        print("     - 다른 특성 부분집합 사용")
        print("     - 다른 하이퍼파라미터 설정")
        
        print("\n  2. 데이터 전처리:")
        print("     - 스케일링 (알고리즘별 필요성 다름)")
        print("     - 이상치 처리")
        print("     - 특성 선택/공학")
        
        print("\n  3. 모델 선택:")
        print("     - 교차검증으로 안정성 확인")
        print("     - 개별 모델 성능이 우선")
        print("     - 계산 비용 vs 성능 고려")
        
        print("\n⚠️ 주의사항:")
        print("  • 데이터 누수 방지 (교차검증 시)")
        print("  • 과적합 모니터링 (특히 부스팅)")
        print("  • 메모리 사용량 고려")
        print("  • 예측 시간 고려 (실시간 서비스)")
        print("  • 모델 해석성 필요 시 단순 모델도 고려")
        
        print("\n📊 언제 어떤 앙상블을 쓸까?")
        print("  • 정형 데이터 + 높은 성능: 랜덤 포레스트")
        print("  • 경쟁 대회: Gradient Boosting (XGBoost, LightGBM)")
        print("  • 빠른 프로토타입: 랜덤 포레스트")
        print("  • 해석 가능성: Extra Trees + 특성 중요도")
        print("  • 안정성 중요: 배깅")
        print("  • 최고 성능: 여러 앙상블의 스태킹")

def main():
    """메인 실행 함수"""
    print("🎯 머신러닝 중급 과정 - Week 3: 앙상블 기초")
    print("=" * 80)
    
    ensemble_tutorial = EnsembleTutorial()
    
    try:
        # 1. 앙상블 기본 개념
        ensemble_tutorial.demonstrate_ensemble_concept()
        
        # 2. 배깅 시연
        ensemble_tutorial.bagging_demonstration()
        
        # 3. 랜덤 포레스트 심화
        ensemble_tutorial.random_forest_deep_dive()
        
        # 4. AdaBoost 부스팅
        ensemble_tutorial.boosting_with_adaboost()
        
        # 5. 투표 분류기
        ensemble_tutorial.voting_classifier_demo()
        
        # 6. 앙상블 다양성 분석
        ensemble_tutorial.ensemble_diversity_analysis()
        
        # 7. 실전 팁과 비교
        ensemble_tutorial.practical_tips_and_comparison()
        
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("🎉 앙상블 기초 학습이 완료되었습니다!")
    print("다음 주제: Week 4 - 클러스터링 (Clustering)")
    print("=" * 80)

if __name__ == "__main__":
    main()