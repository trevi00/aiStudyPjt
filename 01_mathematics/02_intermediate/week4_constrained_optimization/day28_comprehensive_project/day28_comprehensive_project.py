"""
Day 28: Week 4 제약 최적화 종합 프로젝트
Comprehensive Constrained Optimization Project

이 프로젝트는 Week 4에서 학습한 모든 제약 최적화 개념을 통합하여
실제 산업 문제를 해결하는 완전한 최적화 시스템을 구축합니다.

구현 시스템:
1. 스마트 포트폴리오 관리 플랫폼
2. SVM 기반 머신러닝 분류 시스템  
3. 실시간 최적화 엔진
4. 다목적 최적화 의사결정 시스템
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize, linprog
from scipy.sparse import csc_matrix
from sklearn.svm import SVC
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

print("=== Day 28: Week 4 제약 최적화 종합 프로젝트 ===\n")
print("통합 최적화 시스템 구축 프로젝트")
print("=" * 60)

# ============================================================================
# 1. 스마트 포트폴리오 관리 플랫폼
# ============================================================================

class SmartPortfolioManager:
    """
    스마트 포트폴리오 관리 플랫폼
    - Markowitz 최적화
    - 강건 최적화  
    - 리스크 패리티
    - 블랙-리터만 모델
    - 백테스팅 시스템
    """
    
    def __init__(self, assets):
        self.assets = assets
        self.n_assets = len(assets)
        self.returns = None
        self.cov_matrix = None
        self.mean_returns = None
        
        # 최적화 결과 저장
        self.optimization_results = {}
        
    def load_market_data(self, returns_data=None, generate_synthetic=True):
        """시장 데이터 로드 또는 생성"""
        if returns_data is not None:
            self.returns = returns_data
        elif generate_synthetic:
            # 합성 시장 데이터 생성
            np.random.seed(42)
            n_periods = 252 * 3  # 3년 일일 데이터
            
            # 자산별 연평균 수익률과 변동성 설정
            annual_returns = np.random.uniform(0.05, 0.15, self.n_assets)
            annual_vols = np.random.uniform(0.15, 0.35, self.n_assets)
            
            # 상관관계 행렬 생성
            corr_base = np.random.uniform(0.3, 0.7, (self.n_assets, self.n_assets))
            corr_matrix = (corr_base + corr_base.T) / 2
            np.fill_diagonal(corr_matrix, 1.0)
            
            # 공분산 행렬 생성
            vol_matrix = np.outer(annual_vols, annual_vols)
            cov_annual = corr_matrix * vol_matrix
            
            # 일일 수익률 생성
            mean_daily = annual_returns / 252
            cov_daily = cov_annual / 252
            
            self.returns = np.random.multivariate_normal(
                mean_daily, cov_daily, n_periods
            )
        
        # 통계량 계산
        self.mean_returns = np.mean(self.returns, axis=0)
        self.cov_matrix = np.cov(self.returns.T)
        
        print(f"포트폴리오 데이터 로드 완료:")
        print(f"- 자산 수: {self.n_assets}")
        print(f"- 관측 기간: {len(self.returns)}일")
        print(f"- 연평균 수익률: {self.mean_returns * 252 * 100:.1f}%")
        print(f"- 연평균 변동성: {np.sqrt(np.diag(self.cov_matrix) * 252) * 100:.1f}%")
        
    def markowitz_optimization(self, target_return=None, risk_aversion=1.0):
        """Markowitz 평균-분산 최적화"""
        print("\n1. Markowitz 최적화 실행...")
        
        def portfolio_variance(weights):
            return weights.T @ self.cov_matrix @ weights
        
        def portfolio_return(weights):
            return weights.T @ self.mean_returns
        
        # 제약조건: 가중치 합 = 1
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        
        if target_return is not None:
            # 목표 수익률 제약 추가
            constraints.append({
                'type': 'eq', 
                'fun': lambda w: portfolio_return(w) - target_return
            })
            objective = portfolio_variance
        else:
            # 위험 회피도를 고려한 효용 최대화
            objective = lambda w: portfolio_variance(w) - risk_aversion * portfolio_return(w)
        
        # 경계조건: 공매도 금지
        bounds = [(0, 1) for _ in range(self.n_assets)]
        
        # 초기 추정: 동일 가중
        w0 = np.ones(self.n_assets) / self.n_assets
        
        result = minimize(objective, w0, method='SLSQP', 
                         bounds=bounds, constraints=constraints)
        
        if result.success:
            weights = result.x
            ret = portfolio_return(weights)
            vol = np.sqrt(portfolio_variance(weights))
            sharpe = ret / vol if vol > 0 else 0
            
            self.optimization_results['markowitz'] = {
                'weights': weights,
                'return': ret,
                'volatility': vol,
                'sharpe_ratio': sharpe
            }
            
            print(f"최적화 성공!")
            print(f"- 연간 수익률: {ret * 252 * 100:.2f}%")
            print(f"- 연간 변동성: {vol * np.sqrt(252) * 100:.2f}%")
            print(f"- 샤프 비율: {sharpe * np.sqrt(252):.3f}")
            
            return weights
        else:
            print("최적화 실패!")
            return None
    
    def robust_portfolio_optimization(self, uncertainty_level=0.1):
        """강건 포트폴리오 최적화"""
        print("\n2. 강건 최적화 실행...")
        
        def worst_case_variance(weights):
            # 공분산 행렬의 불확실성을 고려한 최악의 분산
            base_var = weights.T @ self.cov_matrix @ weights
            
            # 간단한 박스 불확실성 모델
            uncertainty_var = uncertainty_level * base_var
            return base_var + uncertainty_var
        
        def robust_objective(weights):
            # 최악의 경우 위험 대비 기대 수익률
            expected_return = weights.T @ self.mean_returns
            worst_case_risk = np.sqrt(worst_case_variance(weights))
            return -expected_return + 2.0 * worst_case_risk  # 리스크 회피
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(self.n_assets)]
        w0 = np.ones(self.n_assets) / self.n_assets
        
        result = minimize(robust_objective, w0, method='SLSQP',
                         bounds=bounds, constraints=constraints)
        
        if result.success:
            weights = result.x
            ret = weights.T @ self.mean_returns
            vol = np.sqrt(weights.T @ self.cov_matrix @ weights)
            worst_vol = np.sqrt(worst_case_variance(weights))
            
            self.optimization_results['robust'] = {
                'weights': weights,
                'return': ret,
                'volatility': vol,
                'worst_case_volatility': worst_vol
            }
            
            print(f"강건 최적화 성공!")
            print(f"- 연간 수익률: {ret * 252 * 100:.2f}%")
            print(f"- 기본 변동성: {vol * np.sqrt(252) * 100:.2f}%")
            print(f"- 최악 변동성: {worst_vol * np.sqrt(252) * 100:.2f}%")
            
            return weights
        else:
            print("강건 최적화 실패!")
            return None
    
    def risk_parity_optimization(self):
        """리스크 패리티 최적화"""
        print("\n3. 리스크 패리티 최적화 실행...")
        
        def risk_contribution_objective(weights):
            # 각 자산의 리스크 기여도를 동일하게 만드는 목적함수
            portfolio_vol = np.sqrt(weights.T @ self.cov_matrix @ weights)
            marginal_contrib = (self.cov_matrix @ weights) / portfolio_vol
            contrib = weights * marginal_contrib
            
            # 리스크 기여도의 분산 최소화
            target_contrib = portfolio_vol / self.n_assets
            return np.sum((contrib - target_contrib)**2)
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0.01, 1) for _ in range(self.n_assets)]  # 최소 1% 투자
        w0 = np.ones(self.n_assets) / self.n_assets
        
        result = minimize(risk_contribution_objective, w0, method='SLSQP',
                         bounds=bounds, constraints=constraints)
        
        if result.success:
            weights = result.x
            ret = weights.T @ self.mean_returns
            vol = np.sqrt(weights.T @ self.cov_matrix @ weights)
            
            # 리스크 기여도 계산
            marginal_contrib = (self.cov_matrix @ weights) / vol
            risk_contrib = weights * marginal_contrib
            
            self.optimization_results['risk_parity'] = {
                'weights': weights,
                'return': ret,
                'volatility': vol,
                'risk_contributions': risk_contrib
            }
            
            print(f"리스크 패리티 최적화 성공!")
            print(f"- 연간 수익률: {ret * 252 * 100:.2f}%")
            print(f"- 연간 변동성: {vol * np.sqrt(252) * 100:.2f}%")
            print(f"- 리스크 기여도 편차: {np.std(risk_contrib):.6f}")
            
            return weights
        else:
            print("리스크 패리티 최적화 실패!")
            return None
    
    def efficient_frontier(self, n_points=20):
        """효율적 프론티어 계산"""
        print("\n4. 효율적 프론티어 계산...")
        
        # 최소 분산 포트폴리오
        def min_variance_objective(weights):
            return weights.T @ self.cov_matrix @ weights
        
        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0, 1) for _ in range(self.n_assets)]
        w0 = np.ones(self.n_assets) / self.n_assets
        
        min_var_result = minimize(min_variance_objective, w0, method='SLSQP',
                                 bounds=bounds, constraints=constraints)
        
        min_return = min_var_result.x.T @ self.mean_returns
        
        # 최대 수익률 (제약 없는 경우)
        max_return = np.max(self.mean_returns)
        
        # 프론티어 상의 점들 계산
        target_returns = np.linspace(min_return, max_return * 0.8, n_points)
        frontier_volatilities = []
        frontier_weights = []
        
        for target_ret in target_returns:
            constraints_with_return = [
                {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
                {'type': 'eq', 'fun': lambda w: w.T @ self.mean_returns - target_ret}
            ]
            
            result = minimize(min_variance_objective, w0, method='SLSQP',
                             bounds=bounds, constraints=constraints_with_return)
            
            if result.success:
                vol = np.sqrt(result.x.T @ self.cov_matrix @ result.x)
                frontier_volatilities.append(vol)
                frontier_weights.append(result.x)
            else:
                frontier_volatilities.append(np.nan)
                frontier_weights.append(None)
        
        self.efficient_frontier_data = {
            'returns': target_returns,
            'volatilities': frontier_volatilities,
            'weights': frontier_weights
        }
        
        print(f"효율적 프론티어 계산 완료: {n_points}개 점")
        return target_returns, frontier_volatilities
    
    def backtest_portfolio(self, weights, rebalance_freq=21):
        """포트폴리오 백테스팅"""
        print(f"\n5. 포트폴리오 백테스팅 (리밸런싱 주기: {rebalance_freq}일)...")
        
        n_periods = len(self.returns)
        portfolio_returns = []
        portfolio_values = [100]  # 초기 투자액 100
        
        current_weights = weights.copy()
        
        for t in range(n_periods):
            # 일일 수익률 계산
            daily_return = np.sum(current_weights * self.returns[t])
            portfolio_returns.append(daily_return)
            
            # 포트폴리오 가치 업데이트
            new_value = portfolio_values[-1] * (1 + daily_return)
            portfolio_values.append(new_value)
            
            # 리밸런싱 (가중치 재조정)
            if (t + 1) % rebalance_freq == 0:
                current_weights = weights.copy()
        
        portfolio_returns = np.array(portfolio_returns)
        portfolio_values = np.array(portfolio_values[1:])  # 첫 번째 값 제거
        
        # 성과 지표 계산
        annual_return = np.mean(portfolio_returns) * 252
        annual_vol = np.std(portfolio_returns) * np.sqrt(252)
        sharpe_ratio = annual_return / annual_vol if annual_vol > 0 else 0
        
        # 최대 낙폭 계산
        peak = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - peak) / peak
        max_drawdown = np.min(drawdown)
        
        backtest_results = {
            'returns': portfolio_returns,
            'values': portfolio_values,
            'annual_return': annual_return,
            'annual_volatility': annual_vol,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'final_value': portfolio_values[-1]
        }
        
        print(f"백테스팅 결과:")
        print(f"- 연간 수익률: {annual_return * 100:.2f}%")
        print(f"- 연간 변동성: {annual_vol * 100:.2f}%")
        print(f"- 샤프 비율: {sharpe_ratio:.3f}")
        print(f"- 최대 낙폭: {max_drawdown * 100:.2f}%")
        print(f"- 최종 포트폴리오 가치: {portfolio_values[-1]:.2f}")
        
        return backtest_results
    
    def visualize_results(self):
        """결과 시각화"""
        if not self.optimization_results:
            print("시각화할 최적화 결과가 없습니다.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 포트폴리오 가중치 비교
        ax1 = axes[0, 0]
        strategies = list(self.optimization_results.keys())
        weights_data = [self.optimization_results[s]['weights'] for s in strategies]
        
        x = np.arange(self.n_assets)
        width = 0.25
        
        for i, (strategy, weights) in enumerate(zip(strategies, weights_data)):
            ax1.bar(x + i * width, weights, width, label=strategy)
        
        ax1.set_xlabel('Assets')
        ax1.set_ylabel('Weights')
        ax1.set_title('Portfolio Weights Comparison')
        ax1.set_xticks(x + width)
        ax1.set_xticklabels([f'Asset {i+1}' for i in range(self.n_assets)])
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 위험-수익률 분포
        ax2 = axes[0, 1]
        
        for strategy in strategies:
            result = self.optimization_results[strategy]
            ret = result['return'] * 252 * 100  # 연율화
            vol = result['volatility'] * np.sqrt(252) * 100
            ax2.scatter(vol, ret, s=100, label=strategy, alpha=0.7)
        
        # 효율적 프론티어 추가
        if hasattr(self, 'efficient_frontier_data'):
            frontier_rets = np.array(self.efficient_frontier_data['returns']) * 252 * 100
            frontier_vols = np.array(self.efficient_frontier_data['volatilities']) * np.sqrt(252) * 100
            valid_mask = ~np.isnan(frontier_vols)
            ax2.plot(frontier_vols[valid_mask], frontier_rets[valid_mask], 
                    'k--', alpha=0.5, label='Efficient Frontier')
        
        ax2.set_xlabel('Annual Volatility (%)')
        ax2.set_ylabel('Annual Return (%)')
        ax2.set_title('Risk-Return Profile')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 리스크 기여도 (리스크 패리티가 있는 경우)
        ax3 = axes[1, 0]
        if 'risk_parity' in self.optimization_results:
            risk_contrib = self.optimization_results['risk_parity']['risk_contributions']
            ax3.pie(risk_contrib, labels=[f'Asset {i+1}' for i in range(self.n_assets)],
                   autopct='%1.1f%%')
            ax3.set_title('Risk Contributions (Risk Parity)')
        else:
            ax3.text(0.5, 0.5, 'Risk Parity\nNot Available', 
                    ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Risk Contributions')
        
        # 4. 성과 지표 비교
        ax4 = axes[1, 1]
        metrics = ['return', 'volatility', 'sharpe_ratio']
        metric_labels = ['Annual Return', 'Annual Volatility', 'Sharpe Ratio']
        
        strategy_metrics = {}
        for strategy in strategies:
            result = self.optimization_results[strategy]
            strategy_metrics[strategy] = [
                result['return'] * 252 * 100,
                result['volatility'] * np.sqrt(252) * 100,
                result.get('sharpe_ratio', result['return'] / result['volatility']) * np.sqrt(252)
            ]
        
        x = np.arange(len(metric_labels))
        width = 0.25
        
        for i, strategy in enumerate(strategies):
            values = strategy_metrics[strategy]
            ax4.bar(x + i * width, values, width, label=strategy)
        
        ax4.set_xlabel('Metrics')
        ax4.set_ylabel('Values')
        ax4.set_title('Performance Metrics Comparison')
        ax4.set_xticks(x + width)
        ax4.set_xticklabels(metric_labels)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# 포트폴리오 시스템 실행
print("\n" + "="*60)
print("1. 스마트 포트폴리오 관리 플랫폼")
print("="*60)

# 5개 자산 포트폴리오
assets = ['주식A', '주식B', '채권A', '원자재', 'REIT']
portfolio_manager = SmartPortfolioManager(assets)

# 시장 데이터 로드
portfolio_manager.load_market_data()

# 다양한 최적화 전략 실행
markowitz_weights = portfolio_manager.markowitz_optimization(risk_aversion=2.0)
robust_weights = portfolio_manager.robust_portfolio_optimization(uncertainty_level=0.15)
risk_parity_weights = portfolio_manager.risk_parity_optimization()

# 효율적 프론티어 계산
portfolio_manager.efficient_frontier()

# 결과 시각화
portfolio_manager.visualize_results()

# Markowitz 포트폴리오 백테스팅
if markowitz_weights is not None:
    backtest_results = portfolio_manager.backtest_portfolio(markowitz_weights)

print()

# ============================================================================
# 2. SVM 기반 머신러닝 분류 시스템
# ============================================================================

class SVMClassificationSystem:
    """
    SVM 기반 머신러닝 분류 시스템
    - 다양한 커널 지원
    - 하이퍼파라미터 자동 튜닝
    - 성능 평가 및 시각화
    - 특성 중요도 분석
    """
    
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data(self, X=None, y=None, test_size=0.3, generate_synthetic=True):
        """데이터 로드 또는 생성"""
        if X is not None and y is not None:
            self.X, self.y = X, y
        elif generate_synthetic:
            # 합성 분류 데이터 생성
            self.X, self.y = make_classification(
                n_samples=1000,
                n_features=20,
                n_informative=15,
                n_redundant=3,
                n_clusters_per_class=2,
                class_sep=0.8,
                random_state=42
            )
        
        # 데이터 분할
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=42, stratify=self.y
        )
        
        # 데이터 스케일링
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"SVM 분류 데이터 로드 완료:")
        print(f"- 훈련 데이터: {self.X_train.shape}")
        print(f"- 테스트 데이터: {self.X_test.shape}")
        print(f"- 특성 수: {self.X.shape[1]}")
        print(f"- 클래스 분포: {np.bincount(self.y)}")
    
    def optimize_hyperparameters(self, cv_folds=5):
        """하이퍼파라미터 최적화"""
        print("\n하이퍼파라미터 최적화 실행...")
        
        # SVM 하이퍼파라미터 그리드
        param_grids = {
            'linear': {
                'C': [0.1, 1, 10, 100],
                'kernel': ['linear']
            },
            'rbf': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
                'kernel': ['rbf']
            },
            'poly': {
                'C': [0.1, 1, 10],
                'degree': [2, 3, 4],
                'gamma': ['scale', 'auto'],
                'kernel': ['poly']
            }
        }
        
        best_score = 0
        best_kernel = None
        
        for kernel_type, param_grid in param_grids.items():
            print(f"  {kernel_type} 커널 최적화 중...")
            
            svm = SVC(random_state=42)
            grid_search = GridSearchCV(
                svm, param_grid, cv=cv_folds, 
                scoring='accuracy', n_jobs=-1
            )
            
            grid_search.fit(self.X_train_scaled, self.y_train)
            
            self.models[kernel_type] = {
                'model': grid_search.best_estimator_,
                'best_params': grid_search.best_params_,
                'best_score': grid_search.best_score_,
                'cv_results': grid_search.cv_results_
            }
            
            print(f"    최고 CV 점수: {grid_search.best_score_:.4f}")
            print(f"    최적 파라미터: {grid_search.best_params_}")
            
            if grid_search.best_score_ > best_score:
                best_score = grid_search.best_score_
                best_kernel = kernel_type
                self.best_model = grid_search.best_estimator_
        
        print(f"\n최고 성능 커널: {best_kernel} (CV 점수: {best_score:.4f})")
        return best_kernel, best_score
    
    def evaluate_performance(self):
        """모델 성능 평가"""
        if self.best_model is None:
            print("최적화된 모델이 없습니다. 먼저 optimize_hyperparameters()를 실행하세요.")
            return
        
        print("\n모델 성능 평가...")
        
        # 예측
        y_pred = self.best_model.predict(self.X_test_scaled)
        y_pred_proba = self.best_model.decision_function(self.X_test_scaled)
        
        # 분류 리포트
        print("\n분류 리포트:")
        print(classification_report(self.y_test, y_pred))
        
        # 혼동 행렬
        cm = confusion_matrix(self.y_test, y_pred)
        
        # ROC 곡선 (이진 분류인 경우)
        if len(np.unique(self.y)) == 2:
            fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
            roc_auc = auc(fpr, tpr)
            
            print(f"AUC: {roc_auc:.4f}")
            
            # ROC 곡선 시각화
            plt.figure(figsize=(12, 4))
            
            plt.subplot(131)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title('Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            
            plt.subplot(132)
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.3f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve')
            plt.legend(loc="lower right")
            
            # 결정 경계 시각화 (2D인 경우)
            if self.X.shape[1] >= 2:
                plt.subplot(133)
                self._plot_decision_boundary()
            
            plt.tight_layout()
            plt.show()
        
        return {
            'confusion_matrix': cm,
            'classification_report': classification_report(self.y_test, y_pred, output_dict=True),
            'predictions': y_pred,
            'decision_scores': y_pred_proba
        }
    
    def _plot_decision_boundary(self):
        """결정 경계 시각화 (처음 두 특성만 사용)"""
        X_2d = self.X_train_scaled[:, :2]
        y_2d = self.y_train
        
        # 2D SVM 훈련
        svm_2d = SVC(kernel=self.best_model.kernel, 
                     C=self.best_model.C,
                     gamma=getattr(self.best_model, 'gamma', 'scale'))
        svm_2d.fit(X_2d, y_2d)
        
        # 결정 경계 생성
        h = 0.02
        x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
        y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                            np.arange(y_min, y_max, h))
        
        Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        # 결정 경계 플롯
        plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
        scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y_2d, cmap=plt.cm.RdYlBu)
        
        # 서포트 벡터 표시
        plt.scatter(svm_2d.support_vectors_[:, 0], svm_2d.support_vectors_[:, 1],
                   s=100, facecolors='none', edgecolors='k', linewidth=1.5)
        
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.title('SVM Decision Boundary')
        plt.colorbar(scatter)
    
    def feature_importance_analysis(self):
        """특성 중요도 분석 (선형 커널인 경우)"""
        if self.best_model is None:
            print("최적화된 모델이 없습니다.")
            return
        
        if self.best_model.kernel != 'linear':
            print("특성 중요도는 선형 커널에서만 직접 계산 가능합니다.")
            return
        
        # 선형 SVM의 계수
        coef = self.best_model.coef_[0]
        importance = np.abs(coef)
        
        # 정규화
        importance = importance / np.sum(importance)
        
        # 시각화
        plt.figure(figsize=(10, 6))
        feature_names = [f'Feature {i+1}' for i in range(len(importance))]
        
        plt.subplot(121)
        plt.barh(range(len(importance)), importance)
        plt.yticks(range(len(importance)), feature_names)
        plt.xlabel('Normalized Importance')
        plt.title('Feature Importance (Linear SVM)')
        plt.gca().invert_yaxis()
        
        plt.subplot(122)
        plt.barh(range(len(coef)), coef)
        plt.yticks(range(len(coef)), feature_names)
        plt.xlabel('SVM Coefficient')
        plt.title('SVM Coefficients')
        plt.gca().invert_yaxis()
        
        plt.tight_layout()
        plt.show()
        
        return importance, coef
    
    def cross_validation_analysis(self):
        """교차검증 성능 분석"""
        if not self.models:
            print("모델이 없습니다. 먼저 optimize_hyperparameters()를 실행하세요.")
            return
        
        print("\n교차검증 성능 분석...")
        
        plt.figure(figsize=(15, 5))
        
        for i, (kernel_type, model_info) in enumerate(self.models.items()):
            cv_scores = cross_val_score(
                model_info['model'], self.X_train_scaled, self.y_train, 
                cv=5, scoring='accuracy'
            )
            
            plt.subplot(1, len(self.models), i+1)
            plt.boxplot(cv_scores)
            plt.title(f'{kernel_type.upper()} Kernel\nCV Accuracy')
            plt.ylabel('Accuracy')
            
            print(f"{kernel_type} 커널:")
            print(f"  평균 CV 점수: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            print(f"  최고 점수: {cv_scores.max():.4f}")
            print(f"  최저 점수: {cv_scores.min():.4f}")
        
        plt.tight_layout()
        plt.show()

# SVM 시스템 실행
print("\n" + "="*60)
print("2. SVM 기반 머신러닝 분류 시스템")
print("="*60)

svm_system = SVMClassificationSystem()

# 데이터 로드
svm_system.load_data()

# 하이퍼파라미터 최적화
best_kernel, best_score = svm_system.optimize_hyperparameters()

# 성능 평가
performance_results = svm_system.evaluate_performance()

# 교차검증 분석
svm_system.cross_validation_analysis()

# 특성 중요도 분석 (선형 커널인 경우)
if best_kernel == 'linear':
    importance, coef = svm_system.feature_importance_analysis()

print()

# ============================================================================
# 3. 실시간 최적화 엔진
# ============================================================================

class RealTimeOptimizationEngine:
    """
    실시간 최적화 엔진
    - 온라인 학습 알고리즘
    - 스트리밍 데이터 처리
    - 적응적 최적화
    - 성능 모니터링
    """
    
    def __init__(self, n_features, learning_rate=0.01):
        self.n_features = n_features
        self.learning_rate = learning_rate
        self.theta = np.zeros(n_features)
        self.t = 0
        
        # 성능 메트릭 저장
        self.losses = []
        self.predictions = []
        self.true_values = []
        self.learning_rates = []
        
        # AdaGrad용 누적 그래디언트
        self.G = np.zeros(n_features)
        
    def online_gradient_descent(self, x, y, constraint_projection=None):
        """온라인 경사 하강법"""
        self.t += 1
        
        # 예측
        prediction = np.dot(self.theta, x)
        
        # 손실 (제곱 손실)
        loss = 0.5 * (prediction - y)**2
        
        # 그래디언트
        gradient = (prediction - y) * x
        
        # 매개변수 업데이트
        self.theta = self.theta - self.learning_rate * gradient
        
        # 제약 조건 투영 (있는 경우)
        if constraint_projection is not None:
            self.theta = constraint_projection(self.theta)
        
        # 메트릭 저장
        self.losses.append(loss)
        self.predictions.append(prediction)
        self.true_values.append(y)
        self.learning_rates.append(self.learning_rate)
        
        return prediction, loss
    
    def adagrad_update(self, x, y, epsilon=1e-8):
        """AdaGrad 업데이트"""
        self.t += 1
        
        # 예측과 손실
        prediction = np.dot(self.theta, x)
        loss = 0.5 * (prediction - y)**2
        gradient = (prediction - y) * x
        
        # 누적 그래디언트 제곱
        self.G += gradient**2
        
        # 적응적 학습률
        adaptive_lr = self.learning_rate / np.sqrt(self.G + epsilon)
        
        # 매개변수 업데이트
        self.theta = self.theta - adaptive_lr * gradient
        
        # 메트릭 저장
        self.losses.append(loss)
        self.predictions.append(prediction)
        self.true_values.append(y)
        self.learning_rates.append(np.mean(adaptive_lr))
        
        return prediction, loss
    
    def ftrl_update(self, x, y, alpha=1.0, beta=1.0, lambda1=0.1, lambda2=1.0):
        """Follow-The-Regularized-Leader (FTRL) 업데이트"""
        # FTRL은 희소성을 유도하는 온라인 알고리즘
        if not hasattr(self, 'z'):
            self.z = np.zeros(self.n_features)
            self.n = np.zeros(self.n_features)
        
        self.t += 1
        
        # 예측
        prediction = np.dot(self.theta, x)
        loss = 0.5 * (prediction - y)**2
        gradient = (prediction - y) * x
        
        # FTRL 업데이트
        sigma = (np.sqrt(self.n + gradient**2) - np.sqrt(self.n)) / alpha
        self.z += gradient - sigma * self.theta
        self.n += gradient**2
        
        # 새로운 가중치 계산
        for i in range(self.n_features):
            if abs(self.z[i]) <= lambda1:
                self.theta[i] = 0
            else:
                self.theta[i] = -(self.z[i] - np.sign(self.z[i]) * lambda1) / \
                               ((beta + np.sqrt(self.n[i])) / alpha + lambda2)
        
        # 메트릭 저장
        self.losses.append(loss)
        self.predictions.append(prediction)
        self.true_values.append(y)
        
        return prediction, loss
    
    def simulate_streaming_data(self, n_samples=1000, noise_level=0.1):
        """스트리밍 데이터 시뮬레이션"""
        print(f"실시간 최적화 시뮬레이션 시작 ({n_samples} 샘플)...")
        
        # 진짜 매개변수 (숨겨진 모델)
        true_theta = np.random.randn(self.n_features)
        
        # 온라인 학습 실행
        for t in range(n_samples):
            # 새로운 데이터 포인트 생성
            x = np.random.randn(self.n_features)
            y_true = np.dot(true_theta, x)
            y_observed = y_true + noise_level * np.random.randn()
            
            # 온라인 업데이트 (AdaGrad 사용)
            pred, loss = self.adagrad_update(x, y_observed)
            
            # 진행 상황 출력
            if (t + 1) % 200 == 0:
                recent_loss = np.mean(self.losses[-50:])
                param_error = np.linalg.norm(self.theta - true_theta)
                print(f"  샘플 {t+1}: 평균 손실 = {recent_loss:.6f}, "
                      f"매개변수 오차 = {param_error:.6f}")
        
        # 최종 결과
        final_param_error = np.linalg.norm(self.theta - true_theta)
        final_loss = np.mean(self.losses[-100:])
        
        print(f"\n최종 결과:")
        print(f"- 매개변수 오차: {final_param_error:.6f}")
        print(f"- 최종 평균 손실: {final_loss:.6f}")
        print(f"- 학습된 매개변수: {self.theta[:5]}... (처음 5개)")
        print(f"- 실제 매개변수: {true_theta[:5]}... (처음 5개)")
        
        return true_theta
    
    def performance_analysis(self):
        """성능 분석 및 시각화"""
        if len(self.losses) == 0:
            print("분석할 데이터가 없습니다.")
            return
        
        plt.figure(figsize=(15, 10))
        
        # 1. 손실 함수 수렴
        plt.subplot(231)
        plt.plot(self.losses)
        plt.title('Loss Function Convergence')
        plt.xlabel('Time Step')
        plt.ylabel('Loss')
        plt.yscale('log')
        plt.grid(True)
        
        # 2. 누적 손실
        cumulative_loss = np.cumsum(self.losses)
        plt.subplot(232)
        plt.plot(cumulative_loss)
        plt.title('Cumulative Loss')
        plt.xlabel('Time Step')
        plt.ylabel('Cumulative Loss')
        plt.grid(True)
        
        # 3. 예측 vs 실제 (최근 100개)
        if len(self.predictions) >= 100:
            recent_pred = self.predictions[-100:]
            recent_true = self.true_values[-100:]
            
            plt.subplot(233)
            plt.scatter(recent_true, recent_pred, alpha=0.6)
            plt.plot([min(recent_true), max(recent_true)], 
                    [min(recent_true), max(recent_true)], 'r--')
            plt.xlabel('True Values')
            plt.ylabel('Predictions')
            plt.title('Predictions vs True Values (Last 100)')
            plt.grid(True)
        
        # 4. 이동 평균 손실
        window_size = min(50, len(self.losses) // 10)
        if window_size > 1:
            moving_avg_loss = pd.Series(self.losses).rolling(window=window_size).mean()
            plt.subplot(234)
            plt.plot(moving_avg_loss)
            plt.title(f'Moving Average Loss (Window={window_size})')
            plt.xlabel('Time Step')
            plt.ylabel('Moving Avg Loss')
            plt.grid(True)
        
        # 5. 학습률 변화 (AdaGrad)
        plt.subplot(235)
        plt.plot(self.learning_rates)
        plt.title('Adaptive Learning Rate')
        plt.xlabel('Time Step')
        plt.ylabel('Learning Rate')
        plt.yscale('log')
        plt.grid(True)
        
        # 6. 매개변수 진화
        if hasattr(self, 'parameter_history'):
            plt.subplot(236)
            for i in range(min(5, self.n_features)):
                plt.plot([p[i] for p in self.parameter_history], 
                        label=f'θ_{i+1}')
            plt.title('Parameter Evolution')
            plt.xlabel('Time Step')
            plt.ylabel('Parameter Value')
            plt.legend()
            plt.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def concept_drift_detection(self, window_size=100, threshold=0.1):
        """개념 변화 탐지"""
        if len(self.losses) < 2 * window_size:
            print("개념 변화 탐지를 위한 충분한 데이터가 없습니다.")
            return
        
        print("\n개념 변화 탐지 실행...")
        
        drift_points = []
        
        for i in range(window_size, len(self.losses) - window_size):
            # 이전 윈도우와 현재 윈도우의 평균 손실 비교
            prev_window = self.losses[i-window_size:i]
            curr_window = self.losses[i:i+window_size]
            
            prev_mean = np.mean(prev_window)
            curr_mean = np.mean(curr_window)
            
            # 상대적 변화율
            if prev_mean > 0:
                relative_change = abs(curr_mean - prev_mean) / prev_mean
                
                if relative_change > threshold:
                    drift_points.append(i)
        
        print(f"탐지된 개념 변화 지점: {len(drift_points)}개")
        if drift_points:
            print(f"변화 지점: {drift_points}")
            
            # 시각화
            plt.figure(figsize=(12, 6))
            plt.plot(self.losses, alpha=0.7, label='Loss')
            
            for dp in drift_points:
                plt.axvline(x=dp, color='red', linestyle='--', alpha=0.7)
            
            plt.title('Concept Drift Detection')
            plt.xlabel('Time Step')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True)
            plt.show()
        
        return drift_points

# 실시간 최적화 엔진 실행
print("\n" + "="*60)
print("3. 실시간 최적화 엔진")
print("="*60)

# 실시간 최적화 엔진 초기화
n_features = 10
rt_optimizer = RealTimeOptimizationEngine(n_features, learning_rate=0.1)

# 스트리밍 데이터 시뮬레이션
true_params = rt_optimizer.simulate_streaming_data(n_samples=1000, noise_level=0.2)

# 성능 분석
rt_optimizer.performance_analysis()

# 개념 변화 탐지
drift_points = rt_optimizer.concept_drift_detection()

print()

# ============================================================================
# 4. 다목적 최적화 의사결정 시스템
# ============================================================================

class MultiObjectiveDecisionSystem:
    """
    다목적 최적화 의사결정 시스템
    - NSGA-II 알고리즘
    - 파레토 프론티어 분석
    - 의사결정자 선호도 통합
    - 성능 지표 계산
    """
    
    def __init__(self, n_objectives, n_variables, bounds):
        self.n_objectives = n_objectives
        self.n_variables = n_variables
        self.bounds = bounds
        self.population = None
        self.objectives = None
        self.pareto_front = None
        
    def nsga2_optimization(self, objective_functions, pop_size=100, 
                          max_generations=100, crossover_prob=0.9, 
                          mutation_prob=0.1):
        """NSGA-II 최적화 실행"""
        print(f"NSGA-II 최적화 시작...")
        print(f"- 집단 크기: {pop_size}")
        print(f"- 최대 세대: {max_generations}")
        print(f"- 목적함수 수: {self.n_objectives}")
        
        # 초기 집단 생성
        population = np.random.uniform(
            [b[0] for b in self.bounds],
            [b[1] for b in self.bounds],
            (pop_size, self.n_variables)
        )
        
        best_fronts_history = []
        hypervolume_history = []
        
        for generation in range(max_generations):
            # 목적함수 평가
            objectives = np.array([
                [func(individual) for func in objective_functions]
                for individual in population
            ])
            
            # 비지배 정렬
            fronts = self._fast_non_dominated_sort(objectives)
            
            # 혼잡도 거리 계산
            crowding_distances = self._calculate_crowding_distance(objectives, fronts)
            
            # 자손 생성
            offspring = self._generate_offspring(population, objectives, fronts, 
                                               crowding_distances, crossover_prob, 
                                               mutation_prob)
            
            # 부모와 자손 결합
            combined_population = np.vstack([population, offspring])
            combined_objectives = np.vstack([
                objectives,
                np.array([[func(ind) for func in objective_functions] 
                         for ind in offspring])
            ])
            
            # 새로운 집단 선택
            population, objectives = self._environmental_selection(
                combined_population, combined_objectives, pop_size
            )
            
            # 파레토 프론티어 저장
            if fronts:
                pareto_front_obj = objectives[fronts[0]]
                best_fronts_history.append(pareto_front_obj.copy())
                
                # 하이퍼볼륨 계산
                if self.n_objectives == 2:  # 2D인 경우만
                    hv = self._calculate_hypervolume(pareto_front_obj)
                    hypervolume_history.append(hv)
            
            if generation % 20 == 0:
                front_size = len(fronts[0]) if fronts else 0
                print(f"  세대 {generation}: 파레토 프론티어 크기 = {front_size}")
        
        self.population = population
        self.objectives = objectives
        
        # 최종 파레토 프론티어 추출
        final_fronts = self._fast_non_dominated_sort(objectives)
        if final_fronts:
            self.pareto_front = {
                'individuals': population[final_fronts[0]],
                'objectives': objectives[final_fronts[0]]
            }
        
        print(f"최적화 완료! 파레토 프론티어: {len(final_fronts[0])}개 해")
        
        return {
            'population': population,
            'objectives': objectives,
            'pareto_front': self.pareto_front,
            'fronts_history': best_fronts_history,
            'hypervolume_history': hypervolume_history
        }
    
    def _fast_non_dominated_sort(self, objectives):
        """빠른 비지배 정렬"""
        n = len(objectives)
        fronts = [[] for _ in range(n)]
        dominated_count = np.zeros(n, dtype=int)
        dominating_sets = [set() for _ in range(n)]
        
        # 지배 관계 계산
        for i in range(n):
            for j in range(n):
                if i != j:
                    if self._dominates(objectives[i], objectives[j]):
                        dominating_sets[i].add(j)
                    elif self._dominates(objectives[j], objectives[i]):
                        dominated_count[i] += 1
            
            if dominated_count[i] == 0:
                fronts[0].append(i)
        
        # 후속 프론트 생성
        front_idx = 0
        while len(fronts[front_idx]) > 0:
            next_front = []
            for i in fronts[front_idx]:
                for j in dominating_sets[i]:
                    dominated_count[j] -= 1
                    if dominated_count[j] == 0:
                        next_front.append(j)
            
            front_idx += 1
            if front_idx < n:
                fronts[front_idx] = next_front
        
        return [f for f in fronts if len(f) > 0]
    
    def _dominates(self, obj1, obj2):
        """지배 관계 확인 (최소화 문제)"""
        return (np.all(obj1 <= obj2) and np.any(obj1 < obj2))
    
    def _calculate_crowding_distance(self, objectives, fronts):
        """혼잡도 거리 계산"""
        n = len(objectives)
        distances = np.zeros(n)
        
        for front in fronts:
            if len(front) <= 2:
                for i in front:
                    distances[i] = np.inf
                continue
            
            front_objectives = objectives[front]
            front_distances = np.zeros(len(front))
            
            for m in range(self.n_objectives):
                # m번째 목적함수로 정렬
                sorted_indices = np.argsort(front_objectives[:, m])
                
                # 경계점들은 무한대 거리
                front_distances[sorted_indices[0]] = np.inf
                front_distances[sorted_indices[-1]] = np.inf
                
                # 목적함수 범위
                obj_range = (front_objectives[sorted_indices[-1], m] - 
                           front_objectives[sorted_indices[0], m])
                
                if obj_range == 0:
                    continue
                
                # 중간점들의 거리 계산
                for i in range(1, len(sorted_indices) - 1):
                    idx = sorted_indices[i]
                    if front_distances[idx] != np.inf:
                        front_distances[idx] += (
                            front_objectives[sorted_indices[i+1], m] - 
                            front_objectives[sorted_indices[i-1], m]
                        ) / obj_range
            
            # 거리 할당
            for i, idx in enumerate(front):
                distances[idx] = front_distances[i]
        
        return distances
    
    def _generate_offspring(self, population, objectives, fronts, 
                          crowding_distances, crossover_prob, mutation_prob):
        """자손 생성"""
        pop_size = len(population)
        offspring = []
        
        for _ in range(pop_size // 2):
            # 토너먼트 선택
            parent1 = self._tournament_selection(population, fronts, crowding_distances)
            parent2 = self._tournament_selection(population, fronts, crowding_distances)
            
            # 교차
            if np.random.rand() < crossover_prob:
                child1, child2 = self._sbx_crossover(parent1, parent2)
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            
            # 변이
            child1 = self._polynomial_mutation(child1, mutation_prob)
            child2 = self._polynomial_mutation(child2, mutation_prob)
            
            offspring.extend([child1, child2])
        
        return np.array(offspring[:pop_size])
    
    def _tournament_selection(self, population, fronts, crowding_distances):
        """토너먼트 선택"""
        tournament_size = 2
        candidates = np.random.choice(len(population), tournament_size, replace=False)
        
        # 프론트 번호 찾기
        front_numbers = np.full(len(population), -1)
        for i, front in enumerate(fronts):
            for idx in front:
                front_numbers[idx] = i
        
        best_candidate = candidates[0]
        for candidate in candidates[1:]:
            if (front_numbers[candidate] < front_numbers[best_candidate] or
                (front_numbers[candidate] == front_numbers[best_candidate] and
                 crowding_distances[candidate] > crowding_distances[best_candidate])):
                best_candidate = candidate
        
        return population[best_candidate].copy()
    
    def _sbx_crossover(self, parent1, parent2, eta_c=20):
        """시뮬레이션된 이진 교차"""
        child1 = np.zeros_like(parent1)
        child2 = np.zeros_like(parent2)
        
        for i in range(len(parent1)):
            if np.random.rand() <= 0.5:
                u = np.random.rand()
                if u <= 0.5:
                    beta = (2 * u) ** (1 / (eta_c + 1))
                else:
                    beta = (1 / (2 * (1 - u))) ** (1 / (eta_c + 1))
                
                child1[i] = 0.5 * ((1 + beta) * parent1[i] + (1 - beta) * parent2[i])
                child2[i] = 0.5 * ((1 - beta) * parent1[i] + (1 + beta) * parent2[i])
                
                # 경계 처리
                child1[i] = np.clip(child1[i], self.bounds[i][0], self.bounds[i][1])
                child2[i] = np.clip(child2[i], self.bounds[i][0], self.bounds[i][1])
            else:
                child1[i] = parent1[i]
                child2[i] = parent2[i]
        
        return child1, child2
    
    def _polynomial_mutation(self, individual, mutation_prob, eta_m=20):
        """다항식 변이"""
        mutated = individual.copy()
        
        for i in range(len(individual)):
            if np.random.rand() <= mutation_prob:
                y = individual[i]
                yl, yu = self.bounds[i]
                
                delta1 = (y - yl) / (yu - yl)
                delta2 = (yu - y) / (yu - yl)
                
                rand = np.random.rand()
                mut_pow = 1.0 / (eta_m + 1.0)
                
                if rand <= 0.5:
                    xy = 1.0 - delta1
                    val = 2.0 * rand + (1.0 - 2.0 * rand) * (xy ** (eta_m + 1.0))
                    deltaq = val ** mut_pow - 1.0
                else:
                    xy = 1.0 - delta2
                    val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * (xy ** (eta_m + 1.0))
                    deltaq = 1.0 - val ** mut_pow
                
                y = y + deltaq * (yu - yl)
                mutated[i] = np.clip(y, yl, yu)
        
        return mutated
    
    def _environmental_selection(self, combined_population, combined_objectives, pop_size):
        """환경적 선택"""
        fronts = self._fast_non_dominated_sort(combined_objectives)
        crowding_distances = self._calculate_crowding_distance(combined_objectives, fronts)
        
        new_population = []
        new_objectives = []
        
        for front in fronts:
            if len(new_population) + len(front) <= pop_size:
                new_population.extend([combined_population[i] for i in front])
                new_objectives.extend([combined_objectives[i] for i in front])
            else:
                remaining = pop_size - len(new_population)
                front_distances = [crowding_distances[i] for i in front]
                selected_indices = np.argsort(front_distances)[-remaining:]
                
                new_population.extend([combined_population[front[i]] for i in selected_indices])
                new_objectives.extend([combined_objectives[front[i]] for i in selected_indices])
                break
        
        return np.array(new_population), np.array(new_objectives)
    
    def _calculate_hypervolume(self, pareto_front, reference_point=None):
        """하이퍼볼륨 계산 (2D만 지원)"""
        if self.n_objectives != 2:
            return None
        
        if reference_point is None:
            reference_point = np.max(pareto_front, axis=0) + 1
        
        # 정렬
        sorted_front = pareto_front[np.argsort(pareto_front[:, 0])]
        
        hypervolume = 0
        prev_x = reference_point[0]
        
        for point in sorted_front:
            if point[1] < reference_point[1]:
                hypervolume += (prev_x - point[0]) * (reference_point[1] - point[1])
                prev_x = point[0]
        
        return hypervolume
    
    def visualize_results(self, results):
        """결과 시각화"""
        if self.n_objectives != 2:
            print("시각화는 2목적 문제만 지원됩니다.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 파레토 프론티어
        ax1 = axes[0, 0]
        objectives = results['objectives']
        pareto_obj = results['pareto_front']['objectives']
        
        ax1.scatter(objectives[:, 0], objectives[:, 1], alpha=0.6, c='lightblue', 
                   label='All Solutions')
        ax1.scatter(pareto_obj[:, 0], pareto_obj[:, 1], c='red', s=50, 
                   label='Pareto Front')
        ax1.set_xlabel('Objective 1')
        ax1.set_ylabel('Objective 2')
        ax1.set_title('Pareto Frontier')
        ax1.legend()
        ax1.grid(True)
        
        # 2. 파레토 프론티어 진화
        ax2 = axes[0, 1]
        fronts_history = results['fronts_history']
        generations = [0, len(fronts_history)//4, len(fronts_history)//2, 
                      3*len(fronts_history)//4, len(fronts_history)-1]
        colors = plt.cm.viridis(np.linspace(0, 1, len(generations)))
        
        for i, gen in enumerate(generations):
            if gen < len(fronts_history):
                front = fronts_history[gen]
                ax2.scatter(front[:, 0], front[:, 1], c=[colors[i]], 
                           alpha=0.7, s=30, label=f'Gen {gen}')
        
        ax2.set_xlabel('Objective 1')
        ax2.set_ylabel('Objective 2')
        ax2.set_title('Pareto Front Evolution')
        ax2.legend()
        ax2.grid(True)
        
        # 3. 하이퍼볼륨 진화
        ax3 = axes[1, 0]
        if results['hypervolume_history']:
            ax3.plot(results['hypervolume_history'])
            ax3.set_xlabel('Generation')
            ax3.set_ylabel('Hypervolume')
            ax3.set_title('Hypervolume Evolution')
            ax3.grid(True)
        
        # 4. 해 분포 (첫 번째 목적함수)
        ax4 = axes[1, 1]
        ax4.hist(objectives[:, 0], bins=20, alpha=0.7, label='All Solutions')
        ax4.hist(pareto_obj[:, 0], bins=10, alpha=0.7, label='Pareto Front')
        ax4.set_xlabel('Objective 1 Value')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Solution Distribution')
        ax4.legend()
        ax4.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def decision_support_analysis(self, weights=None):
        """의사결정 지원 분석"""
        if self.pareto_front is None:
            print("파레토 프론티어가 없습니다. 먼저 최적화를 실행하세요.")
            return
        
        pareto_obj = self.pareto_front['objectives']
        pareto_ind = self.pareto_front['individuals']
        
        print("\n의사결정 지원 분석:")
        print("-" * 40)
        
        # 1. 가중합 방법
        if weights is not None:
            weighted_scores = np.sum(pareto_obj * weights, axis=1)
            best_idx = np.argmin(weighted_scores)
            
            print(f"가중합 방법 (가중치: {weights}):")
            print(f"  최적 해: {pareto_ind[best_idx]}")
            print(f"  목적함수 값: {pareto_obj[best_idx]}")
        
        # 2. 이상점 방법 (Ideal Point Method)
        ideal_point = np.min(pareto_obj, axis=0)
        distances = np.linalg.norm(pareto_obj - ideal_point, axis=1)
        closest_idx = np.argmin(distances)
        
        print(f"\n이상점 방법:")
        print(f"  이상점: {ideal_point}")
        print(f"  최적 해: {pareto_ind[closest_idx]}")
        print(f"  목적함수 값: {pareto_obj[closest_idx]}")
        
        # 3. TOPSIS 방법
        # 정규화
        normalized_obj = pareto_obj / np.sqrt(np.sum(pareto_obj**2, axis=0))
        
        # 이상해와 비이상해
        ideal_solution = np.min(normalized_obj, axis=0)
        nadir_solution = np.max(normalized_obj, axis=0)
        
        # 거리 계산
        distance_to_ideal = np.linalg.norm(normalized_obj - ideal_solution, axis=1)
        distance_to_nadir = np.linalg.norm(normalized_obj - nadir_solution, axis=1)
        
        # TOPSIS 점수
        topsis_scores = distance_to_nadir / (distance_to_ideal + distance_to_nadir)
        topsis_best_idx = np.argmax(topsis_scores)
        
        print(f"\nTOPSIS 방법:")
        print(f"  최적 해: {pareto_ind[topsis_best_idx]}")
        print(f"  목적함수 값: {pareto_obj[topsis_best_idx]}")
        print(f"  TOPSIS 점수: {topsis_scores[topsis_best_idx]:.4f}")
        
        return {
            'weighted_solution': pareto_ind[best_idx] if weights is not None else None,
            'ideal_point_solution': pareto_ind[closest_idx],
            'topsis_solution': pareto_ind[topsis_best_idx],
            'topsis_scores': topsis_scores
        }

# 다목적 최적화 시스템 실행
print("\n" + "="*60)
print("4. 다목적 최적화 의사결정 시스템")
print("="*60)

# ZDT1 테스트 문제 정의
def zdt1_f1(x):
    return x[0]

def zdt1_f2(x):
    g = 1 + 9 * np.sum(x[1:]) / (len(x) - 1)
    h = 1 - np.sqrt(x[0] / g)
    return g * h

# 시스템 초기화
n_variables = 10
bounds = [(0, 1) for _ in range(n_variables)]
objective_functions = [zdt1_f1, zdt1_f2]

mo_system = MultiObjectiveDecisionSystem(
    n_objectives=2, 
    n_variables=n_variables, 
    bounds=bounds
)

# NSGA-II 최적화 실행
optimization_results = mo_system.nsga2_optimization(
    objective_functions, 
    pop_size=100, 
    max_generations=100
)

# 결과 시각화
mo_system.visualize_results(optimization_results)

# 의사결정 지원 분석
decision_analysis = mo_system.decision_support_analysis(weights=[0.3, 0.7])

print("\n" + "="*60)
print("Week 4 제약 최적화 종합 프로젝트 완료!")
print("="*60)
print("\n구현된 시스템들:")
print("1. 스마트 포트폴리오 관리 플랫폼")
print("   - Markowitz, 강건, 리스크 패리티 최적화")
print("   - 효율적 프론티어 및 백테스팅")
print("\n2. SVM 기반 머신러닝 분류 시스템")
print("   - 다중 커널 하이퍼파라미터 최적화")
print("   - 성능 평가 및 특성 중요도 분석")
print("\n3. 실시간 최적화 엔진")
print("   - 온라인 학습 알고리즘 (OGD, AdaGrad)")
print("   - 개념 변화 탐지 및 성능 모니터링")
print("\n4. 다목적 최적화 의사결정 시스템")
print("   - NSGA-II 알고리즘")
print("   - 파레토 프론티어 분석 및 의사결정 지원")
print("\n모든 제약 최적화 개념을 통합한 완전한 시스템이 구축되었습니다!")