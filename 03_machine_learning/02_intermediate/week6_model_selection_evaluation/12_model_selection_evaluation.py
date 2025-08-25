"""
머신러닝 중급 과정 - Week 6: 모델 선택과 평가

학습 목표:
1. 편향-분산 분해 (Bias-Variance Decomposition) 이해
2. 학습 곡선과 검증 곡선 분석
3. 중첩 교차검증 (Nested Cross-Validation)
4. 통계적 유의성 검정을 통한 모델 비교

작성자: AI 튜터
작성일: 2025년
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_regression, make_classification, load_boston, load_breast_cancer
from sklearn.model_selection import (train_test_split, cross_val_score, validation_curve,
                                   learning_curve, GridSearchCV, RandomizedSearchCV,
                                   StratifiedKFold, KFold, cross_validate)
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import (mean_squared_error, accuracy_score, precision_score, 
                           recall_score, f1_score, roc_auc_score)
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class ModelSelectionEvaluationTutorial:
    """모델 선택과 평가 학습을 위한 종합 클래스"""
    
    def __init__(self):
        """초기화"""
        self.models = {}
        self.results = {}
        
    def demonstrate_bias_variance_tradeoff(self):
        """편향-분산 트레이드오프 시연"""
        print("=" * 60)
        print("🎯 편향-분산 트레이드오프 (Bias-Variance Tradeoff)")
        print("=" * 60)
        
        print("\n📚 핵심 개념:")
        print("  총 오차 = 편향² + 분산 + 노이즈")
        print("  • 편향(Bias): 모델의 평균 예측과 실제 값의 차이")
        print("  • 분산(Variance): 모델 예측의 변동성")
        print("  • 노이즈: 데이터 자체의 불확실성")
        
        print("\n🔄 트레이드오프:")
        print("  • 복잡한 모델: 낮은 편향, 높은 분산 (과적합)")
        print("  • 단순한 모델: 높은 편향, 낮은 분산 (과소적합)")
        
        # 시뮬레이션을 통한 편향-분산 분해
        self._simulate_bias_variance_decomposition()
        
        # 다양한 복잡도에서의 편향-분산 변화
        self._analyze_complexity_vs_bias_variance()
        
    def _simulate_bias_variance_decomposition(self):
        """편향-분산 분해 시뮬레이션"""
        print(f"\n🎲 시뮬레이션: 다항식 회귀의 편향-분산 분해")
        
        # 진짜 함수: f(x) = 0.5x² + 0.3x + 0.1 + 노이즈
        def true_function(x):
            return 0.5 * x**2 + 0.3 * x + 0.1
        
        def generate_data(n_samples=50, noise_std=0.3):
            np.random.seed(None)  # 매번 다른 시드
            x = np.random.uniform(-1, 1, n_samples)
            y = true_function(x) + np.random.normal(0, noise_std, n_samples)
            return x.reshape(-1, 1), y
        
        # 테스트 포인트
        x_test = np.linspace(-1, 1, 100).reshape(-1, 1)
        y_true = true_function(x_test.ravel())
        
        # 다양한 복잡도의 모델들
        degrees = [1, 2, 5, 10]
        n_experiments = 100
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        bias_variance_results = []
        
        for idx, degree in enumerate(degrees):
            predictions = []
            
            # 100번의 실험
            for _ in range(n_experiments):
                # 새로운 훈련 데이터 생성
                X_train, y_train = generate_data()
                
                # 다항식 특성 생성 및 모델 훈련
                poly_features = PolynomialFeatures(degree=degree, include_bias=False)
                X_train_poly = poly_features.fit_transform(X_train)
                X_test_poly = poly_features.transform(x_test)
                
                # Ridge 회귀 (수치적 안정성을 위해)
                model = Ridge(alpha=0.01)
                model.fit(X_train_poly, y_train)
                
                # 예측
                y_pred = model.predict(X_test_poly)
                predictions.append(y_pred)
            
            predictions = np.array(predictions)
            
            # 편향과 분산 계산
            mean_prediction = np.mean(predictions, axis=0)
            bias_squared = np.mean((mean_prediction - y_true)**2)
            variance = np.mean(np.var(predictions, axis=0))
            noise = 0.3**2  # 실제 노이즈 분산
            
            bias_variance_results.append({
                'degree': degree,
                'bias²': bias_squared,
                'variance': variance,
                'noise': noise,
                'total_error': bias_squared + variance + noise
            })
            
            # 시각화
            ax = axes[idx]
            
            # 일부 예측 곡선들 표시
            for i in range(min(10, n_experiments)):
                ax.plot(x_test.ravel(), predictions[i], alpha=0.1, color='blue')
            
            # 평균 예측
            ax.plot(x_test.ravel(), mean_prediction, 'r-', linewidth=3, 
                   label='평균 예측', alpha=0.8)
            
            # 진짜 함수
            ax.plot(x_test.ravel(), y_true, 'g-', linewidth=3, 
                   label='진짜 함수', alpha=0.8)
            
            # 첫 번째 실험의 데이터 포인트
            X_sample, y_sample = generate_data()
            ax.scatter(X_sample.ravel(), y_sample, alpha=0.6, color='orange', s=30)
            
            ax.set_title(f'차수 {degree}\\n편향²={bias_squared:.3f}, 분산={variance:.3f}')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('다항식 복잡도에 따른 편향-분산 트레이드오프', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        # 결과 요약
        results_df = pd.DataFrame(bias_variance_results)
        print(f"\n📊 편향-분산 분해 결과:")
        print(results_df.round(4))
        
        # 그래프로 시각화
        plt.figure(figsize=(10, 6))
        x_degrees = results_df['degree']
        
        plt.plot(x_degrees, results_df['bias²'], 'o-', label='편향²', linewidth=2, markersize=8)
        plt.plot(x_degrees, results_df['variance'], 's-', label='분산', linewidth=2, markersize=8)
        plt.plot(x_degrees, results_df['total_error'], '^-', label='총 오차', linewidth=2, markersize=8)
        plt.axhline(y=noise, color='gray', linestyle='--', label='노이즈')
        
        plt.xlabel('다항식 차수 (모델 복잡도)')
        plt.ylabel('오차')
        plt.title('편향-분산 트레이드오프')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
    def _analyze_complexity_vs_bias_variance(self):
        """모델 복잡도에 따른 편향-분산 변화 분석"""
        print(f"\n📈 의사결정트리 깊이에 따른 편향-분산 변화")
        
        # 분류 데이터 생성
        X, y = make_classification(n_samples=1000, n_features=10, n_informative=5,
                                 n_redundant=0, n_clusters_per_class=1, 
                                 random_state=42)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        
        max_depths = range(1, 16)
        n_experiments = 50
        
        bias_scores = []
        variance_scores = []
        
        for max_depth in max_depths:
            predictions = []
            
            # 부트스트랩 샘플링으로 실험
            for _ in range(n_experiments):
                # 부트스트랩 샘플
                n_samples = len(X_train)
                indices = np.random.choice(n_samples, n_samples, replace=True)
                X_boot = X_train[indices]
                y_boot = y_train[indices]
                
                # 모델 훈련
                dt = DecisionTreeClassifier(max_depth=max_depth, random_state=None)
                dt.fit(X_boot, y_boot)
                
                # 예측 확률
                y_pred_proba = dt.predict_proba(X_test)[:, 1]
                predictions.append(y_pred_proba)
            
            predictions = np.array(predictions)
            
            # 편향과 분산 계산 (확률 기준)
            mean_pred = np.mean(predictions, axis=0)
            
            # 편향: 평균 예측과 실제 라벨의 차이
            bias = np.mean((mean_pred - y_test)**2)
            bias_scores.append(bias)
            
            # 분산: 예측들의 분산
            variance = np.mean(np.var(predictions, axis=0))
            variance_scores.append(variance)
        
        # 시각화
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(max_depths, bias_scores, 'o-', label='편향', linewidth=2, markersize=6)
        plt.plot(max_depths, variance_scores, 's-', label='분산', linewidth=2, markersize=6)
        plt.xlabel('트리 깊이 (복잡도)')
        plt.ylabel('오차')
        plt.title('의사결정트리: 복잡도 vs 편향-분산')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 실제 성능 곡선
        plt.subplot(1, 2, 2)
        train_scores = []
        val_scores = []
        
        for max_depth in max_depths:
            dt = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
            
            # 교차검증
            cv_scores = cross_val_score(dt, X_train, y_train, cv=5)
            val_scores.append(cv_scores.mean())
            
            # 훈련 성능
            dt.fit(X_train, y_train)
            train_scores.append(dt.score(X_train, y_train))
        
        plt.plot(max_depths, train_scores, 'o-', label='훈련 정확도', linewidth=2)
        plt.plot(max_depths, val_scores, 's-', label='검증 정확도', linewidth=2)
        plt.xlabel('트리 깊이')
        plt.ylabel('정확도')
        plt.title('실제 성능 곡선')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 최적 복잡도 찾기
        optimal_depth = max_depths[np.argmax(val_scores)]
        print(f"  최적 트리 깊이: {optimal_depth}")
        print(f"  최고 검증 정확도: {max(val_scores):.4f}")
        
    def learning_curves_analysis(self):
        """학습 곡선 분석"""
        print("\n" + "=" * 60)
        print("📈 학습 곡선 (Learning Curves) 분석")
        print("=" * 60)
        
        print("📚 학습 곡선 활용:")
        print("  • 과적합/과소적합 진단")
        print("  • 데이터 양 증가 효과 예측")
        print("  • 모델 개선 방향 결정")
        
        # 유방암 데이터셋 사용
        cancer = load_breast_cancer()
        X, y = cancer.data, cancer.target
        
        # 스케일링
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 다양한 모델의 학습 곡선 비교
        models = {
            '과소적합 모델 (선형)': LogisticRegression(C=0.01, max_iter=1000),
            '균형 모델 (SVM)': SVC(C=1.0, gamma='scale'),
            '과적합 모델 (복잡한 트리)': DecisionTreeClassifier(max_depth=20, min_samples_split=2)
        }
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for idx, (name, model) in enumerate(models.items()):
            # 학습 곡선 계산
            train_sizes, train_scores, val_scores = learning_curve(
                model, X_scaled, y, cv=5, 
                train_sizes=np.linspace(0.1, 1.0, 10),
                scoring='accuracy', random_state=42
            )
            
            # 평균과 표준편차 계산
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)
            
            ax = axes[idx]
            
            # 학습 곡선 그리기
            ax.plot(train_sizes, train_mean, 'o-', color='blue', 
                   label='훈련 점수', linewidth=2, markersize=6)
            ax.fill_between(train_sizes, train_mean - train_std, 
                           train_mean + train_std, alpha=0.2, color='blue')
            
            ax.plot(train_sizes, val_mean, 's-', color='red', 
                   label='검증 점수', linewidth=2, markersize=6)
            ax.fill_between(train_sizes, val_mean - val_std, 
                           val_mean + val_std, alpha=0.2, color='red')
            
            ax.set_title(name)
            ax.set_xlabel('훈련 샘플 수')
            ax.set_ylabel('정확도')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0.7, 1.05)
        
        plt.suptitle('다양한 모델의 학습 곡선', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        # 학습 곡선 해석
        self._interpret_learning_curves()
        
        # 데이터 양에 따른 성능 향상 예측
        self._predict_performance_with_more_data(X_scaled, y)
        
    def _interpret_learning_curves(self):
        """학습 곡선 해석 가이드"""
        print(f"\n💡 학습 곡선 해석 가이드:")
        
        print(f"\n  🔴 과적합 징후:")
        print(f"    • 훈련 점수 >> 검증 점수 (큰 격차)")
        print(f"    • 검증 점수가 평평하거나 감소")
        print(f"    → 해결: 정규화, 더 많은 데이터, 단순한 모델")
        
        print(f"\n  🔵 과소적합 징후:")
        print(f"    • 훈련 점수 ≈ 검증 점수 (둘 다 낮음)")
        print(f"    • 데이터 증가해도 성능 한계")
        print(f"    → 해결: 더 복잡한 모델, 특성 추가")
        
        print(f"\n  🟢 적절한 적합:")
        print(f"    • 훈련 점수 > 검증 점수 (작은 격차)")
        print(f"    • 검증 점수가 수렴하면서 상승")
        print(f"    → 현재 모델이 적절함")
        
        print(f"\n  📈 더 많은 데이터의 효과:")
        print(f"    • 검증 곡선이 계속 상승 중 → 데이터 증가 도움")
        print(f"    • 검증 곡선이 평평 → 데이터보다 모델 개선 필요")
        
    def _predict_performance_with_more_data(self, X, y):
        """더 많은 데이터에 따른 성능 향상 예측"""
        print(f"\n🔮 데이터 증가 효과 예측:")
        
        # SVM 모델로 예측
        model = SVC(C=1.0, gamma='scale')
        
        # 더 세밀한 구간으로 학습 곡선
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=5,
            train_sizes=np.linspace(0.1, 1.0, 20),
            scoring='accuracy', random_state=42
        )
        
        val_mean = np.mean(val_scores, axis=1)
        
        # 파워 법칙 피팅으로 외삽
        from scipy.optimize import curve_fit
        
        def power_law(x, a, b, c):
            return a * np.power(x, b) + c
        
        try:
            # 피팅
            popt, _ = curve_fit(power_law, train_sizes, val_mean)
            
            # 예측 (현재 데이터의 2배, 5배, 10배)
            extended_sizes = np.concatenate([
                train_sizes, 
                [len(X) * 2, len(X) * 5, len(X) * 10]
            ])
            predicted_scores = power_law(extended_sizes, *popt)
            
            plt.figure(figsize=(10, 6))
            
            # 실제 데이터
            plt.plot(train_sizes, val_mean, 'o-', color='blue', 
                    label='실제 검증 점수', linewidth=2, markersize=6)
            
            # 예측 곡선
            plt.plot(extended_sizes, predicted_scores, '--', color='red', 
                    label='예측 곡선', linewidth=2, alpha=0.7)
            
            # 현재 데이터 크기 표시
            plt.axvline(x=len(X), color='green', linestyle=':', 
                       label=f'현재 데이터 크기 ({len(X)})')
            
            plt.xlabel('훈련 샘플 수')
            plt.ylabel('검증 정확도')
            plt.title('데이터 증가에 따른 성능 예측')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
            
            # 예측 결과
            current_score = val_mean[-1]
            double_score = power_law(len(X) * 2, *popt)
            
            print(f"  현재 성능: {current_score:.4f}")
            print(f"  2배 데이터 예상 성능: {double_score:.4f}")
            print(f"  예상 개선폭: {double_score - current_score:.4f}")
            
        except Exception as e:
            print(f"  예측 실패: {e}")
            print(f"  수동 분석을 통해 트렌드 확인 권장")
            
    def validation_curves_analysis(self):
        """검증 곡선 분석"""
        print("\n" + "=" * 60)
        print("🎛️ 검증 곡선 (Validation Curves) 분석")
        print("=" * 60)
        
        print("📚 검증 곡선 활용:")
        print("  • 하이퍼파라미터 최적화")
        print("  • 과적합/과소적합 경계 탐지")
        print("  • 모델 복잡도 조절")
        
        # 데이터 준비
        X, y = make_classification(n_samples=1000, n_features=20, n_informative=10,
                                 n_redundant=0, random_state=42)
        
        # 다양한 모델의 검증 곡선 분석
        models_params = [
            {
                'name': 'Random Forest',
                'model': RandomForestClassifier(random_state=42),
                'param_name': 'n_estimators',
                'param_range': [10, 25, 50, 100, 200, 500]
            },
            {
                'name': 'SVM',
                'model': SVC(random_state=42),
                'param_name': 'C',
                'param_range': [0.001, 0.01, 0.1, 1, 10, 100, 1000]
            },
            {
                'name': 'k-NN',
                'model': KNeighborsClassifier(),
                'param_name': 'n_neighbors',
                'param_range': [1, 3, 5, 7, 9, 15, 25, 35]
            }
        ]
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        optimal_params = {}
        
        for idx, model_param in enumerate(models_params):
            name = model_param['name']
            model = model_param['model']
            param_name = model_param['param_name']
            param_range = model_param['param_range']
            
            # 검증 곡선 계산
            train_scores, val_scores = validation_curve(
                model, X, y, param_name=param_name, param_range=param_range,
                cv=5, scoring='accuracy', random_state=42
            )
            
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)
            
            ax = axes[idx]
            
            # 로그 스케일 여부 결정
            if param_name == 'C':
                ax.semilogx(param_range, train_mean, 'o-', color='blue',
                           label='훈련 점수', linewidth=2, markersize=6)
                ax.fill_between(param_range, train_mean - train_std,
                               train_mean + train_std, alpha=0.2, color='blue')
                
                ax.semilogx(param_range, val_mean, 's-', color='red',
                           label='검증 점수', linewidth=2, markersize=6)
                ax.fill_between(param_range, val_mean - val_std,
                               val_mean + val_std, alpha=0.2, color='red')
            else:
                ax.plot(param_range, train_mean, 'o-', color='blue',
                       label='훈련 점수', linewidth=2, markersize=6)
                ax.fill_between(param_range, train_mean - train_std,
                               train_mean + train_std, alpha=0.2, color='blue')
                
                ax.plot(param_range, val_mean, 's-', color='red',
                       label='검증 점수', linewidth=2, markersize=6)
                ax.fill_between(param_range, val_mean - val_std,
                               val_mean + val_std, alpha=0.2, color='red')
            
            # 최적 파라미터 찾기
            optimal_idx = np.argmax(val_mean)
            optimal_param = param_range[optimal_idx]
            optimal_params[name] = optimal_param
            
            # 최적점 표시
            ax.axvline(x=optimal_param, color='green', linestyle='--',
                      alpha=0.7, label=f'최적값: {optimal_param}')
            
            ax.set_title(f'{name} - {param_name}')
            ax.set_xlabel(param_name)
            ax.set_ylabel('정확도')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.suptitle('다양한 모델의 검증 곡선', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        print(f"\n🏆 최적 하이퍼파라미터:")
        for name, param in optimal_params.items():
            print(f"  {name}: {param}")
            
        # 복잡도에 따른 과적합/과소적합 분석
        self._analyze_overfitting_underfitting_patterns()
        
    def _analyze_overfitting_underfitting_patterns(self):
        """과적합/과소적합 패턴 분석"""
        print(f"\n🔍 검증 곡선에서 과적합/과소적합 패턴:")
        
        # 의사결정트리 깊이별 상세 분석
        X, y = make_classification(n_samples=500, n_features=10, n_informative=5,
                                 random_state=42)
        
        max_depths = range(1, 21)
        
        train_scores, val_scores = validation_curve(
            DecisionTreeClassifier(random_state=42), X, y,
            param_name='max_depth', param_range=max_depths,
            cv=5, scoring='accuracy'
        )
        
        train_mean = np.mean(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        
        plt.figure(figsize=(12, 8))
        
        # 검증 곡선
        plt.subplot(2, 2, 1)
        plt.plot(max_depths, train_mean, 'o-', color='blue', label='훈련 점수')
        plt.plot(max_depths, val_mean, 's-', color='red', label='검증 점수')
        
        # 과적합 구간 표시
        overfitting_start = np.argmax(val_mean) + 1
        if overfitting_start < len(max_depths):
            plt.axvspan(max_depths[overfitting_start], max_depths[-1], 
                       alpha=0.2, color='red', label='과적합 구간')
        
        # 과소적합 구간 표시
        if overfitting_start > 3:
            plt.axvspan(max_depths[0], max_depths[2], 
                       alpha=0.2, color='orange', label='과소적합 구간')
        
        plt.xlabel('트리 깊이')
        plt.ylabel('정확도')
        plt.title('의사결정트리: 복잡도별 성능')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 격차 분석
        plt.subplot(2, 2, 2)
        gap = train_mean - val_mean
        plt.plot(max_depths, gap, 'g-', linewidth=2, marker='o')
        plt.axhline(y=0.05, color='red', linestyle='--', 
                   label='과적합 임계값 (0.05)')
        plt.xlabel('트리 깊이')
        plt.ylabel('훈련-검증 점수 격차')
        plt.title('과적합 정도 (격차 분석)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 분산 분석 (교차검증 점수의 표준편차)
        plt.subplot(2, 2, 3)
        val_std = np.std(val_scores, axis=1)
        plt.plot(max_depths, val_std, 'purple', linewidth=2, marker='s')
        plt.xlabel('트리 깊이')
        plt.ylabel('검증 점수 표준편차')
        plt.title('모델 안정성 (분산 분석)')
        plt.grid(True, alpha=0.3)
        
        # 최적 복잡도 범위
        plt.subplot(2, 2, 4)
        # 검증 점수에서 1 표준오차 이내인 최소 복잡도
        best_score = np.max(val_mean)
        best_std = val_std[np.argmax(val_mean)]
        threshold = best_score - best_std
        
        plt.plot(max_depths, val_mean, 's-', color='red', label='검증 점수')
        plt.axhline(y=threshold, color='orange', linestyle='--',
                   label=f'1-SE 규칙 임계값')
        
        # 1-SE 규칙으로 최적 복잡도 찾기
        acceptable_models = val_mean >= threshold
        if np.any(acceptable_models):
            optimal_simple = max_depths[np.where(acceptable_models)[0][0]]
            plt.axvline(x=optimal_simple, color='green', linestyle=':',
                       label=f'1-SE 최적값: {optimal_simple}')
        
        plt.xlabel('트리 깊이')
        plt.ylabel('정확도')
        plt.title('1-SE 규칙 적용')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 분석 결과 요약
        optimal_depth = max_depths[np.argmax(val_mean)]
        print(f"  최고 성능 깊이: {optimal_depth}")
        print(f"  최고 검증 점수: {best_score:.4f}")
        if np.any(acceptable_models):
            print(f"  1-SE 규칙 최적 깊이: {optimal_simple} (더 단순한 모델)")
            
    def nested_cross_validation_demo(self):
        """중첩 교차검증 시연"""
        print("\n" + "=" * 60)
        print("🔄 중첩 교차검증 (Nested Cross-Validation)")
        print("=" * 60)
        
        print("📚 중첩 교차검증의 필요성:")
        print("  • 일반 교차검증: 하이퍼파라미터 선택 편향")
        print("  • 중첩 교차검증: 편향 없는 성능 추정")
        print("  • 내부 루프: 하이퍼파라미터 최적화")
        print("  • 외부 루프: 모델 성능 평가")
        
        # 데이터 준비
        cancer = load_breast_cancer()
        X, y = cancer.data, cancer.target
        
        # 스케일링
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 비교할 모델들과 하이퍼파라미터 공간
        models = {
            'SVM': {
                'estimator': SVC(random_state=42),
                'param_grid': {
                    'C': [0.1, 1, 10, 100],
                    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
                }
            },
            'Random Forest': {
                'estimator': RandomForestClassifier(random_state=42),
                'param_grid': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 5, 10, None],
                    'min_samples_split': [2, 5, 10]
                }
            },
            'k-NN': {
                'estimator': KNeighborsClassifier(),
                'param_grid': {
                    'n_neighbors': [3, 5, 7, 9, 15],
                    'weights': ['uniform', 'distance'],
                    'metric': ['euclidean', 'manhattan']
                }
            }
        }
        
        print(f"\n🔄 중첩 교차검증 실행:")
        
        # 외부 교차검증 설정
        outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        
        nested_results = {}
        simple_results = {}
        
        for name, model_config in models.items():
            print(f"  🔧 {name} 처리 중...")
            
            estimator = model_config['estimator']
            param_grid = model_config['param_grid']
            
            # 1. 단순 교차검증 (편향된 결과)
            grid_search = GridSearchCV(
                estimator, param_grid, cv=inner_cv, 
                scoring='accuracy', n_jobs=-1
            )
            simple_scores = cross_val_score(
                grid_search, X_scaled, y, cv=outer_cv, scoring='accuracy'
            )
            simple_results[name] = simple_scores
            
            # 2. 중첩 교차검증 (편향 없는 결과)
            nested_scores = []
            best_params_list = []
            
            for train_idx, test_idx in outer_cv.split(X_scaled, y):
                X_train_outer = X_scaled[train_idx]
                X_test_outer = X_scaled[test_idx]
                y_train_outer = y[train_idx]
                y_test_outer = y[test_idx]
                
                # 내부 그리드 서치
                inner_grid = GridSearchCV(
                    estimator, param_grid, cv=inner_cv,
                    scoring='accuracy', n_jobs=-1
                )
                inner_grid.fit(X_train_outer, y_train_outer)
                
                # 최적 모델로 외부 테스트 세트 평가
                score = inner_grid.score(X_test_outer, y_test_outer)
                nested_scores.append(score)
                best_params_list.append(inner_grid.best_params_)
            
            nested_results[name] = {
                'scores': np.array(nested_scores),
                'best_params': best_params_list
            }
        
        # 결과 비교 및 시각화
        self._compare_nested_vs_simple_cv(nested_results, simple_results)
        
        # 통계적 유의성 검정
        self._statistical_significance_testing(nested_results)
        
    def _compare_nested_vs_simple_cv(self, nested_results, simple_results):
        """중첩 vs 단순 교차검증 결과 비교"""
        print(f"\n📊 결과 비교:")
        
        comparison_data = []
        
        for model_name in nested_results.keys():
            nested_scores = nested_results[model_name]['scores']
            simple_scores = simple_results[model_name]
            
            comparison_data.append({
                '모델': model_name,
                '단순 CV': f"{simple_scores.mean():.4f} ± {simple_scores.std():.4f}",
                '중첩 CV': f"{nested_scores.mean():.4f} ± {nested_scores.std():.4f}",
                '차이': f"{simple_scores.mean() - nested_scores.mean():.4f}"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))
        
        # 시각화
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 박스플롯 비교
        ax = axes[0]
        model_names = list(nested_results.keys())
        
        nested_data = [nested_results[name]['scores'] for name in model_names]
        simple_data = [simple_results[name] for name in model_names]
        
        positions1 = np.arange(len(model_names)) * 2
        positions2 = positions1 + 0.8
        
        bp1 = ax.boxplot(nested_data, positions=positions1, widths=0.6, 
                        patch_artist=True, labels=[])
        bp2 = ax.boxplot(simple_data, positions=positions2, widths=0.6, 
                        patch_artist=True, labels=[])
        
        # 색상 설정
        for patch in bp1['boxes']:
            patch.set_facecolor('lightblue')
        for patch in bp2['boxes']:
            patch.set_facecolor('lightcoral')
        
        ax.set_xticks(positions1 + 0.4)
        ax.set_xticklabels(model_names)
        ax.set_ylabel('정확도')
        ax.set_title('중첩 vs 단순 교차검증 비교')
        ax.legend([bp1['boxes'][0], bp2['boxes'][0]], 
                 ['중첩 CV', '단순 CV'])
        ax.grid(True, alpha=0.3)
        
        # 편향 분석
        ax = axes[1]
        biases = [simple_results[name].mean() - nested_results[name]['scores'].mean() 
                 for name in model_names]
        
        colors = ['red' if b > 0 else 'blue' for b in biases]
        bars = ax.bar(model_names, biases, color=colors, alpha=0.7)
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        ax.set_ylabel('편향 (단순 CV - 중첩 CV)')
        ax.set_title('단순 교차검증의 낙관적 편향')
        ax.grid(True, alpha=0.3)
        
        # 막대 위에 값 표시
        for bar, bias in zip(bars, biases):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                   f'{bias:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        print(f"\n💡 관찰 결과:")
        print(f"  • 단순 CV는 일반적으로 낙관적 편향을 보임")
        print(f"  • 중첩 CV가 더 현실적인 성능 추정")
        print(f"  • 편향 크기는 모델과 데이터에 따라 다름")
        
    def _statistical_significance_testing(self, nested_results):
        """통계적 유의성 검정"""
        print(f"\n📈 모델 간 통계적 유의성 검정:")
        
        model_names = list(nested_results.keys())
        scores_dict = {name: nested_results[name]['scores'] for name in model_names}
        
        # 쌍별 t-검정
        print(f"\n  🔍 쌍별 t-검정 결과:")
        
        significance_matrix = np.ones((len(model_names), len(model_names)))
        
        for i, name1 in enumerate(model_names):
            for j, name2 in enumerate(model_names):
                if i != j:
                    scores1 = scores_dict[name1]
                    scores2 = scores_dict[name2]
                    
                    # 대응 표본 t-검정
                    statistic, p_value = stats.ttest_rel(scores1, scores2)
                    significance_matrix[i, j] = p_value
                    
                    if p_value < 0.05:
                        significance = "유의함 *"
                        if scores1.mean() > scores2.mean():
                            result = f"{name1} > {name2}"
                        else:
                            result = f"{name2} > {name1}"
                    else:
                        significance = "유의하지 않음"
                        result = f"{name1} ≈ {name2}"
                    
                    print(f"    {name1} vs {name2}: p={p_value:.4f} ({significance}) → {result}")
        
        # 히트맵으로 p-value 시각화
        plt.figure(figsize=(8, 6))
        
        # 대각선을 NaN으로 설정 (자기 자신과의 비교)
        plot_matrix = significance_matrix.copy()
        np.fill_diagonal(plot_matrix, np.nan)
        
        sns.heatmap(plot_matrix, annot=True, fmt='.4f', cmap='RdYlBu_r',
                   xticklabels=model_names, yticklabels=model_names,
                   cbar_kws={'label': 'p-value'})
        plt.title('모델 간 통계적 유의성 (p-value)')
        plt.tight_layout()
        plt.show()
        
        # Bonferroni 교정
        n_comparisons = len(model_names) * (len(model_names) - 1) // 2
        bonferroni_alpha = 0.05 / n_comparisons
        
        print(f"\n  📊 다중 비교 교정 (Bonferroni):")
        print(f"    원래 유의수준: 0.05")
        print(f"    비교 횟수: {n_comparisons}")
        print(f"    교정된 유의수준: {bonferroni_alpha:.4f}")
        
        significant_pairs = []
        for i, name1 in enumerate(model_names):
            for j, name2 in enumerate(model_names):
                if i < j:  # 중복 제거
                    p_value = significance_matrix[i, j]
                    if p_value < bonferroni_alpha:
                        significant_pairs.append((name1, name2, p_value))
        
        if significant_pairs:
            print(f"    교정 후 유의한 차이:")
            for name1, name2, p_val in significant_pairs:
                mean1 = scores_dict[name1].mean()
                mean2 = scores_dict[name2].mean()
                better = name1 if mean1 > mean2 else name2
                print(f"      {name1} vs {name2}: p={p_val:.4f} → {better}가 우수")
        else:
            print(f"    교정 후 유의한 차이 없음")
            
    def comprehensive_model_comparison(self):
        """종합적인 모델 비교 프레임워크"""
        print("\n" + "=" * 60)
        print("🏆 종합적인 모델 비교 프레임워크")
        print("=" * 60)
        
        print("📚 체계적인 모델 비교 과정:")
        print("  1. 다양한 평가 지표 사용")
        print("  2. 교차검증으로 안정성 확인")
        print("  3. 통계적 유의성 검정")
        print("  4. 계산 비용 및 해석가능성 고려")
        
        # 데이터 준비
        X, y = make_classification(n_samples=1000, n_features=20, n_informative=10,
                                 n_classes=2, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 비교할 모델들
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(probability=True, random_state=42),
            'k-NN': KNeighborsClassifier(n_neighbors=5),
            'Naive Bayes': GaussianNB()
        }
        
        # 평가 지표들
        scoring_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        # 종합 평가
        results = self._comprehensive_evaluation(models, X_train_scaled, y_train, 
                                               X_test_scaled, y_test, scoring_metrics)
        
        # 결과 시각화 및 분석
        self._visualize_comprehensive_results(results)
        
        # 최종 권장 모델
        self._recommend_final_model(results)
        
    def _comprehensive_evaluation(self, models, X_train, y_train, X_test, y_test, metrics):
        """종합적인 모델 평가"""
        import time
        
        results = {}
        
        for name, model in models.items():
            print(f"  📊 {name} 평가 중...")
            
            # 교차검증 성능
            cv_results = cross_validate(
                model, X_train, y_train, cv=5, 
                scoring=metrics, return_train_score=True
            )
            
            # 훈련 시간 측정
            start_time = time.time()
            model.fit(X_train, y_train)
            training_time = time.time() - start_time
            
            # 예측 시간 측정
            start_time = time.time()
            y_pred = model.predict(X_test)
            prediction_time = time.time() - start_time
            
            # 테스트 성능
            test_scores = {}
            test_scores['accuracy'] = accuracy_score(y_test, y_pred)
            test_scores['precision'] = precision_score(y_test, y_pred)
            test_scores['recall'] = recall_score(y_test, y_pred)
            test_scores['f1'] = f1_score(y_test, y_pred)
            
            if hasattr(model, "predict_proba"):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                test_scores['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
            else:
                test_scores['roc_auc'] = np.nan
            
            results[name] = {
                'cv_scores': cv_results,
                'test_scores': test_scores,
                'training_time': training_time,
                'prediction_time': prediction_time,
                'model': model
            }
        
        return results
        
    def _visualize_comprehensive_results(self, results):
        """종합 결과 시각화"""
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        model_names = list(results.keys())
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.ravel()
        
        # 1. 교차검증 성능 비교
        for i, metric in enumerate(metrics):
            ax = axes[i]
            
            cv_data = []
            for name in model_names:
                cv_scores = results[name]['cv_scores'][f'test_{metric}']
                if not np.isnan(cv_scores).all():
                    cv_data.append(cv_scores)
                else:
                    cv_data.append([0] * 5)  # NaN 처리
            
            bp = ax.boxplot(cv_data, labels=model_names, patch_artist=True)
            
            # 색상 설정
            colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
            
            ax.set_title(f'{metric.upper()} (교차검증)')
            ax.set_ylabel('점수')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
        
        # 6. 계산 시간 비교
        ax = axes[5]
        training_times = [results[name]['training_time'] for name in model_names]
        prediction_times = [results[name]['prediction_time'] for name in model_names]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        ax.bar(x - width/2, training_times, width, label='훈련 시간', alpha=0.8)
        ax.bar(x + width/2, prediction_times, width, label='예측 시간', alpha=0.8)
        
        ax.set_xlabel('모델')
        ax.set_ylabel('시간 (초)')
        ax.set_title('계산 시간 비교')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 종합 성능 표
        self._create_performance_summary_table(results, metrics, model_names)
        
    def _create_performance_summary_table(self, results, metrics, model_names):
        """성능 요약 표 생성"""
        print(f"\n📋 종합 성능 요약:")
        
        summary_data = []
        
        for name in model_names:
            row = {'모델': name}
            
            # 교차검증 평균 성능
            for metric in metrics:
                cv_scores = results[name]['cv_scores'][f'test_{metric}']
                if not np.isnan(cv_scores).all():
                    row[f'{metric}_cv'] = f"{cv_scores.mean():.4f}±{cv_scores.std():.3f}"
                else:
                    row[f'{metric}_cv'] = "N/A"
            
            # 테스트 성능
            for metric in metrics:
                test_score = results[name]['test_scores'][metric]
                if not np.isnan(test_score):
                    row[f'{metric}_test'] = f"{test_score:.4f}"
                else:
                    row[f'{metric}_test'] = "N/A"
            
            # 시간 정보
            row['훈련시간'] = f"{results[name]['training_time']:.4f}s"
            row['예측시간'] = f"{results[name]['prediction_time']:.4f}s"
            
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        
        # 주요 지표만 출력 (공간 절약)
        key_columns = ['모델', 'accuracy_cv', 'accuracy_test', 'f1_cv', 'f1_test', '훈련시간']
        if len(summary_df.columns) > len(key_columns):
            display_df = summary_df[key_columns]
        else:
            display_df = summary_df
        
        print(display_df.to_string(index=False))
        
    def _recommend_final_model(self, results):
        """최종 모델 추천"""
        print(f"\n🏆 모델 추천 분석:")
        
        model_names = list(results.keys())
        
        # 종합 점수 계산 (가중평균)
        weights = {
            'accuracy': 0.3,
            'f1': 0.3,
            'roc_auc': 0.2,
            'training_time': -0.1,  # 음수: 시간이 적을수록 좋음
            'prediction_time': -0.1
        }
        
        composite_scores = {}
        
        for name in model_names:
            score = 0
            
            # 성능 지표
            for metric, weight in weights.items():
                if metric in ['training_time', 'prediction_time']:
                    # 시간은 역수를 취해서 짧을수록 높은 점수
                    time_val = results[name][metric]
                    normalized_time = 1 / (1 + time_val)  # 0~1 범위로 정규화
                    score += weight * normalized_time
                else:
                    # 성능 지표
                    if metric == 'roc_auc':
                        test_score = results[name]['test_scores'][metric]
                        if not np.isnan(test_score):
                            score += weight * test_score
                    else:
                        cv_scores = results[name]['cv_scores'][f'test_{metric}']
                        if not np.isnan(cv_scores).all():
                            score += weight * cv_scores.mean()
            
            composite_scores[name] = score
        
        # 순위 매기기
        ranked_models = sorted(composite_scores.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\n  📊 종합 순위:")
        for i, (name, score) in enumerate(ranked_models, 1):
            print(f"    {i}위: {name} (점수: {score:.4f})")
        
        # 상황별 추천
        print(f"\n  🎯 상황별 추천:")
        
        # 최고 성능
        best_accuracy = max(model_names, 
                          key=lambda x: results[x]['cv_scores']['test_accuracy'].mean())
        print(f"    최고 성능: {best_accuracy}")
        
        # 가장 빠른 모델
        fastest_model = min(model_names, 
                          key=lambda x: results[x]['training_time'] + results[x]['prediction_time'])
        print(f"    가장 빠름: {fastest_model}")
        
        # 균형잡힌 모델
        balanced_model = ranked_models[0][0]
        print(f"    종합 1위: {balanced_model}")
        
        print(f"\n  💡 권장사항:")
        if balanced_model == best_accuracy:
            print(f"    → {balanced_model} 추천 (성능과 효율성 모두 우수)")
        else:
            print(f"    → 성능 우선시: {best_accuracy}")
            print(f"    → 효율성 우선시: {balanced_model}")
            
    def practical_guidelines_summary(self):
        """실전 가이드라인 요약"""
        print("\n" + "=" * 60)
        print("💡 모델 선택과 평가 실전 가이드라인")
        print("=" * 60)
        
        print("🎯 체계적인 모델 개발 프로세스:")
        
        print("\n  1️⃣ 문제 정의 및 데이터 탐색")
        print("    • 비즈니스 목표와 기술적 요구사항 명확화")
        print("    • 데이터 품질 검사 및 전처리")
        print("    • 베이스라인 모델 설정")
        
        print("\n  2️⃣ 모델 후보 선정")
        print("    • 문제 유형에 따른 알고리즘 후보군")
        print("    • 데이터 크기와 복잡도 고려")
        print("    • 해석가능성 요구사항 반영")
        
        print("\n  3️⃣ 교차검증 전략")
        print("    • 층화 k-겹 교차검증 (분류)")
        print("    • 시계열: TimeSeriesSplit")
        print("    • 불균형 데이터: StratifiedKFold + 적절한 지표")
        
        print("\n  4️⃣ 하이퍼파라미터 최적화")
        print("    • GridSearch: 작은 매개변수 공간")
        print("    • RandomizedSearch: 큰 매개변수 공간")
        print("    • 베이지안 최적화: 고급 기법")
        
        print("\n  5️⃣ 모델 평가 및 검증")
        print("    • 다중 지표 사용 (정확도만으로는 부족)")
        print("    • 학습/검증 곡선으로 진단")
        print("    • 중첩 교차검증으로 편향 없는 평가")
        
        print("\n  6️⃣ 최종 모델 선택")
        print("    • 통계적 유의성 검정")
        print("    • 비즈니스 제약사항 고려")
        print("    • A/B 테스트로 실제 효과 검증")
        
        print("\n⚠️ 흔한 실수와 해결책:")
        print("  ❌ 데이터 누수: 전처리를 교차검증 외부에서")
        print("  ❌ 과적합: 정규화, 앙상블, 더 많은 데이터")
        print("  ❌ 편향된 평가: 중첩 교차검증 사용")
        print("  ❌ 단일 지표 의존: 다양한 평가 지표")
        print("  ❌ 통계적 검증 생략: p-value, 신뢰구간")
        
        print("\n🛠️ 도구 및 라이브러리:")
        print("  • scikit-learn: 기본 ML 파이프라인")
        print("  • optuna/hyperopt: 하이퍼파라미터 최적화")
        print("  • mlflow: 실험 관리")
        print("  • shap/lime: 모델 해석")
        
        print("\n📈 성능 개선 전략:")
        print("  1. 더 많은 데이터 수집")
        print("  2. 특성 공학 및 선택")
        print("  3. 앙상블 방법 적용")
        print("  4. 하이퍼파라미터 세밀 조정")
        print("  5. 도메인 지식 활용")

def main():
    """메인 실행 함수"""
    print("🎯 머신러닝 중급 과정 - Week 6: 모델 선택과 평가")
    print("=" * 80)
    
    tutorial = ModelSelectionEvaluationTutorial()
    
    try:
        # 1. 편향-분산 트레이드오프
        tutorial.demonstrate_bias_variance_tradeoff()
        
        # 2. 학습 곡선 분석
        tutorial.learning_curves_analysis()
        
        # 3. 검증 곡선 분석
        tutorial.validation_curves_analysis()
        
        # 4. 중첩 교차검증
        tutorial.nested_cross_validation_demo()
        
        # 5. 종합적인 모델 비교
        tutorial.comprehensive_model_comparison()
        
        # 6. 실전 가이드라인
        tutorial.practical_guidelines_summary()
        
    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("🎉 모델 선택과 평가 학습이 완료되었습니다!")
    print("다음 주제: Week 7 - 특성 공학")
    print("=" * 80)

if __name__ == "__main__":
    main()