"""
Day 98: 확률과정 종합 프로젝트 구현
Comprehensive Stochastic Processes Project Implementation

이 모듈은 Week 8에서 학습한 모든 확률과정 이론을 통합하여
실제 금융 포트폴리오 최적화와 리스크 관리 시스템을 구현합니다.

주요 구성요소:
- Hidden Markov Model 기반 시장 상태 모델링
- 다변량 기하 브라운 운동을 이용한 자산 가격 모델
- Martingale 이론 기반 옵션 가격 결정
- 확률적 최적화를 통한 동적 포트폴리오 관리
- Monte Carlo 시뮬레이션 기반 리스크 분석
- 실시간 백테스팅과 성능 평가 시스템
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from scipy.stats import multivariate_normal, jarque_bera
import scipy.stats as stats
from sklearn.mixture import GaussianMixture
from typing import List, Tuple, Dict, Optional, Union
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class ComprehensiveStochasticProject:
    """확률과정 종합 프로젝트 클래스"""
    
    def __init__(self, assets: List[str] = None, seed: int = 42):
        """
        초기화
        
        Parameters:
        -----------
        assets : List[str]
            자산 이름들
        seed : int
            난수 생성 시드
        """
        self.seed = seed
        np.random.seed(seed)
        
        if assets is None:
            self.assets = ['Stock_A', 'Stock_B', 'Stock_C', 'Bond', 'Gold']
        else:
            self.assets = assets
        
        self.n_assets = len(self.assets)
        
        # 시장 상태
        self.market_states = ['Bull', 'Bear', 'Sideways']
        self.n_states = len(self.market_states)
        
        # 결과 저장
        self.results = {
            'hmm_model': {},
            'portfolio_performance': {},
            'risk_metrics': {},
            'backtest_results': {}
        }
        
        print("=" * 70)
        print("확률과정 종합 프로젝트 시스템 초기화")
        print(f"자산: {', '.join(self.assets)}")
        print(f"시장 상태: {', '.join(self.market_states)}")
        print("=" * 70)
    
    def generate_synthetic_data(self, n_periods: int = 1000, freq: str = 'daily'):
        """합성 시장 데이터 생성"""
        print("\n📊 합성 시장 데이터 생성")
        
        # 시장 상태별 파라미터
        state_params = {
            'Bull': {'mu': 0.001, 'sigma': 0.015, 'prob': 0.3},
            'Bear': {'mu': -0.0005, 'sigma': 0.025, 'prob': 0.2}, 
            'Sideways': {'mu': 0.0002, 'sigma': 0.010, 'prob': 0.5}
        }
        
        # 전환 확률 행렬
        transition_matrix = np.array([
            [0.7, 0.2, 0.1],  # Bull -> Bull, Bear, Sideways
            [0.3, 0.6, 0.1],  # Bear -> Bull, Bear, Sideways
            [0.2, 0.1, 0.7]   # Sideways -> Bull, Bear, Sideways
        ])
        
        # 시장 상태 시뮬레이션 (Hidden Markov Chain)
        states = np.zeros(n_periods, dtype=int)
        states[0] = 2  # 시작은 Sideways
        
        for t in range(1, n_periods):
            states[t] = np.random.choice(self.n_states, p=transition_matrix[states[t-1]])
        
        # 자산별 수익률 생성
        returns_data = np.zeros((n_periods, self.n_assets))
        
        # 자산별 베타 (시장 민감도)
        betas = np.array([1.2, 0.8, 1.5, 0.3, -0.1])[:self.n_assets]
        
        # 상관관계 행렬
        correlation_matrix = self.generate_correlation_matrix()
        
        for t in range(n_periods):
            state = states[t]
            state_name = self.market_states[state]
            
            # 시장 수익률
            market_return = np.random.normal(
                state_params[state_name]['mu'],
                state_params[state_name]['sigma']
            )
            
            # 자산별 수익률 (베타 조정 + 개별 노이즈)
            asset_returns = np.zeros(self.n_assets)
            for i in range(self.n_assets):
                asset_returns[i] = (betas[i] * market_return + 
                                  np.random.normal(0, 0.005))
            
            # 상관관계 적용
            noise = np.random.multivariate_normal(np.zeros(self.n_assets), 
                                                 correlation_matrix * 0.01)
            returns_data[t] = asset_returns + noise
        
        # 가격 데이터 생성
        prices_data = np.zeros((n_periods + 1, self.n_assets))
        prices_data[0] = 100  # 초기 가격
        
        for t in range(n_periods):
            prices_data[t + 1] = prices_data[t] * (1 + returns_data[t])
        
        # DataFrame 생성
        dates = pd.date_range(start='2020-01-01', periods=n_periods + 1, freq='D')
        
        self.price_data = pd.DataFrame(prices_data, index=dates, columns=self.assets)
        self.return_data = pd.DataFrame(returns_data, 
                                      index=dates[1:], columns=self.assets)
        self.market_states_series = pd.Series(states, index=dates[1:])
        
        print(f"✅ 데이터 생성 완료: {n_periods}일, {self.n_assets}개 자산")
        
        return self.price_data, self.return_data, self.market_states_series
    
    def generate_correlation_matrix(self):
        """상관관계 행렬 생성"""
        # 랜덤 상관관계 행렬 생성 (양정부호 확정)
        A = np.random.randn(self.n_assets, self.n_assets)
        correlation_matrix = np.dot(A, A.T)
        
        # 대각선 원소를 1로 정규화
        for i in range(self.n_assets):
            for j in range(self.n_assets):
                correlation_matrix[i, j] /= np.sqrt(correlation_matrix[i, i] * correlation_matrix[j, j])
        
        return correlation_matrix
    
    def fit_hidden_markov_model(self):
        """Hidden Markov Model 추정"""
        print("\n🔍 Hidden Markov Model 추정")
        
        # Gaussian Mixture Model로 근사
        gmm = GaussianMixture(n_components=self.n_states, random_state=self.seed)
        
        # 시장 지수 생성 (첫 번째 자산을 프록시로 사용)
        market_returns = self.return_data.iloc[:, 0].values.reshape(-1, 1)
        
        # 모델 학습
        gmm.fit(market_returns)
        
        # 상태 예측
        state_probabilities = gmm.predict_proba(market_returns)
        predicted_states = gmm.predict(market_returns)
        
        # 전환 확률 행렬 추정
        transition_matrix = self.estimate_transition_matrix(predicted_states)
        
        # 상태별 통계
        state_stats = {}
        for state in range(self.n_states):
            mask = predicted_states == state
            if np.sum(mask) > 0:
                state_returns = market_returns[mask]
                state_stats[self.market_states[state]] = {
                    'mean': np.mean(state_returns),
                    'std': np.std(state_returns),
                    'count': np.sum(mask),
                    'probability': np.sum(mask) / len(predicted_states)
                }
        
        self.hmm_model = {
            'gmm': gmm,
            'transition_matrix': transition_matrix,
            'state_probabilities': state_probabilities,
            'predicted_states': predicted_states,
            'state_stats': state_stats
        }
        
        print("✅ HMM 모델 추정 완료")
        for state, stats in state_stats.items():
            print(f"  {state}: 평균={stats['mean']:.6f}, "
                  f"표준편차={stats['std']:.6f}, 확률={stats['probability']:.3f}")
        
        return self.hmm_model
    
    def estimate_transition_matrix(self, states):
        """전환 확률 행렬 추정"""
        n_transitions = len(states) - 1
        transition_counts = np.zeros((self.n_states, self.n_states))
        
        for t in range(n_transitions):
            i, j = states[t], states[t + 1]
            transition_counts[i, j] += 1
        
        # 행별 정규화
        transition_matrix = np.zeros_like(transition_counts)
        for i in range(self.n_states):
            row_sum = np.sum(transition_counts[i])
            if row_sum > 0:
                transition_matrix[i] = transition_counts[i] / row_sum
            else:
                transition_matrix[i] = np.ones(self.n_states) / self.n_states
        
        return transition_matrix
    
    def implement_portfolio_optimization(self):
        """포트폴리오 최적화 구현"""
        print("\n📈 동적 포트폴리오 최적화")
        
        # 시계열 길이
        n_periods = len(self.return_data)
        
        # 최적화 파라미터
        lookback_window = 60  # 과거 60일 데이터 사용
        rebalance_freq = 20   # 20일마다 리밸런싱
        
        # 결과 저장
        optimal_weights = np.zeros((n_periods, self.n_assets))
        portfolio_returns = np.zeros(n_periods)
        
        for t in range(lookback_window, n_periods, rebalance_freq):
            # 과거 데이터 추출
            historical_returns = self.return_data.iloc[t-lookback_window:t].values
            
            # 현재 시장 상태 예측
            current_market_return = self.return_data.iloc[t-1, 0]
            current_state_prob = self.predict_market_state(current_market_return)
            
            # 상태별 가중 평균으로 기대수익률 계산
            expected_returns = self.calculate_expected_returns(historical_returns, current_state_prob)
            
            # 공분산 행렬 추정
            cov_matrix = np.cov(historical_returns.T)
            
            # 포트폴리오 최적화
            weights = self.optimize_portfolio(expected_returns, cov_matrix)
            
            # 다음 리밸런싱까지 가중치 적용
            end_idx = min(t + rebalance_freq, n_periods)
            for i in range(t, end_idx):
                optimal_weights[i] = weights
                if i < n_periods:
                    portfolio_returns[i] = np.dot(weights, self.return_data.iloc[i].values)
        
        # 성과 분석
        portfolio_performance = self.analyze_portfolio_performance(portfolio_returns)
        
        self.portfolio_optimization_results = {
            'optimal_weights': optimal_weights,
            'portfolio_returns': portfolio_returns,
            'performance': portfolio_performance
        }
        
        print("✅ 포트폴리오 최적화 완료")
        print(f"  연간 수익률: {portfolio_performance['annual_return']:.2%}")
        print(f"  연간 변동성: {portfolio_performance['annual_volatility']:.2%}")
        print(f"  샤프 비율: {portfolio_performance['sharpe_ratio']:.3f}")
        
        return self.portfolio_optimization_results
    
    def predict_market_state(self, current_return):
        """현재 시장 상태 예측"""
        if hasattr(self, 'hmm_model'):
            # GMM을 사용하여 상태 확률 예측
            return self.hmm_model['gmm'].predict_proba([[current_return]])[0]
        else:
            # 균등 확률 반환
            return np.ones(self.n_states) / self.n_states
    
    def calculate_expected_returns(self, historical_returns, state_probabilities):
        """상태별 가중 기대수익률 계산"""
        # 단순화: 과거 평균 수익률 사용
        return np.mean(historical_returns, axis=0)
    
    def optimize_portfolio(self, expected_returns, cov_matrix, risk_aversion=5.0):
        """평균-분산 포트폴리오 최적화"""
        n_assets = len(expected_returns)
        
        # 목적함수: 효용 최대화 (평균-분산)
        def objective(weights):
            portfolio_return = np.dot(weights, expected_returns)
            portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))
            return -(portfolio_return - 0.5 * risk_aversion * portfolio_variance)
        
        # 제약조건
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}  # 총합 = 1
        ]
        
        # 경계 조건 (공매도 금지, 최대 40% 제한)
        bounds = [(0, 0.4) for _ in range(n_assets)]
        
        # 초기 추정치 (균등 분배)
        initial_weights = np.ones(n_assets) / n_assets
        
        # 최적화 실행
        result = minimize(objective, initial_weights, method='SLSQP',
                         bounds=bounds, constraints=constraints)
        
        if result.success:
            return result.x
        else:
            return initial_weights
    
    def analyze_portfolio_performance(self, returns):
        """포트폴리오 성과 분석"""
        returns = returns[returns != 0]  # 0이 아닌 수익률만
        
        if len(returns) == 0:
            return {}
        
        annual_return = np.mean(returns) * 252
        annual_volatility = np.std(returns) * np.sqrt(252)
        sharpe_ratio = annual_return / annual_volatility if annual_volatility > 0 else 0
        
        # 최대 낙폭 계산
        cumulative_returns = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative_returns)
        drawdowns = (cumulative_returns - running_max) / running_max
        max_drawdown = np.min(drawdowns)
        
        return {
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_return': cumulative_returns[-1] - 1
        }
    
    def monte_carlo_risk_analysis(self, n_simulations=10000, horizon_days=252):
        """Monte Carlo 리스크 분석"""
        print("\n⚡ Monte Carlo 리스크 분석")
        
        # 현재 포트폴리오 가중치 (마지막 최적화 결과)
        if hasattr(self, 'portfolio_optimization_results'):
            current_weights = self.portfolio_optimization_results['optimal_weights'][-1]
        else:
            current_weights = np.ones(self.n_assets) / self.n_assets
        
        # 과거 수익률 통계
        historical_returns = self.return_data.values
        mean_returns = np.mean(historical_returns, axis=0)
        cov_matrix = np.cov(historical_returns.T)
        
        # Monte Carlo 시뮬레이션
        portfolio_paths = np.zeros((n_simulations, horizon_days + 1))
        portfolio_paths[:, 0] = 100  # 초기 포트폴리오 가치
        
        final_values = np.zeros(n_simulations)
        
        for sim in range(n_simulations):
            for day in range(horizon_days):
                # 다변량 정규분포에서 수익률 생성
                daily_returns = np.random.multivariate_normal(mean_returns, cov_matrix)
                
                # 포트폴리오 수익률
                portfolio_return = np.dot(current_weights, daily_returns)
                
                # 포트폴리오 가치 업데이트
                portfolio_paths[sim, day + 1] = portfolio_paths[sim, day] * (1 + portfolio_return)
            
            final_values[sim] = portfolio_paths[sim, -1]
        
        # 리스크 지표 계산
        initial_value = 100
        portfolio_returns = (final_values - initial_value) / initial_value
        
        var_95 = np.percentile(portfolio_returns, 5)
        var_99 = np.percentile(portfolio_returns, 1)
        expected_shortfall_95 = np.mean(portfolio_returns[portfolio_returns <= var_95])
        
        risk_metrics = {
            'var_95': var_95,
            'var_99': var_99,
            'expected_shortfall_95': expected_shortfall_95,
            'portfolio_paths': portfolio_paths,
            'final_values': final_values,
            'mean_final_return': np.mean(portfolio_returns),
            'volatility_final_return': np.std(portfolio_returns)
        }
        
        self.risk_analysis_results = risk_metrics
        
        print("✅ Monte Carlo 리스크 분석 완료")
        print(f"  VaR (95%): {var_95:.2%}")
        print(f"  VaR (99%): {var_99:.2%}")
        print(f"  Expected Shortfall (95%): {expected_shortfall_95:.2%}")
        
        return risk_metrics
    
    def option_pricing_analysis(self):
        """옵션 가격 결정 분석 (Martingale 이론 적용)"""
        print("\n🎯 옵션 가격 결정 분석")
        
        # 파라미터 설정
        S0 = 100      # 현재 주가
        K = 105       # 행사가격
        T = 0.25      # 만기 (3개월)
        r = 0.03      # 무위험 이자율
        
        # 변동성 추정 (첫 번째 자산 기준)
        sigma = np.std(self.return_data.iloc[:, 0]) * np.sqrt(252)
        
        # Black-Scholes 공식
        def black_scholes_call(S, K, T, r, sigma):
            d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma*np.sqrt(T))
            d2 = d1 - sigma*np.sqrt(T)
            
            call_price = S*stats.norm.cdf(d1) - K*np.exp(-r*T)*stats.norm.cdf(d2)
            return call_price
        
        # Greeks 계산
        def calculate_greeks(S, K, T, r, sigma):
            d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma*np.sqrt(T))
            d2 = d1 - sigma*np.sqrt(T)
            
            delta = stats.norm.cdf(d1)
            gamma = stats.norm.pdf(d1) / (S * sigma * np.sqrt(T))
            theta = (-S*stats.norm.pdf(d1)*sigma/(2*np.sqrt(T)) 
                    - r*K*np.exp(-r*T)*stats.norm.cdf(d2)) / 365
            vega = S * stats.norm.pdf(d1) * np.sqrt(T) / 100
            
            return {'delta': delta, 'gamma': gamma, 'theta': theta, 'vega': vega}
        
        # Monte Carlo 가격 결정
        n_simulations = 100000
        dt = T / 252
        n_steps = int(T * 252)
        
        payoffs = np.zeros(n_simulations)
        
        for sim in range(n_simulations):
            S = S0
            for step in range(n_steps):
                dW = np.random.normal(0, np.sqrt(dt))
                S = S * np.exp((r - sigma**2/2)*dt + sigma*dW)
            
            payoffs[sim] = max(S - K, 0)
        
        mc_price = np.exp(-r*T) * np.mean(payoffs)
        
        # 결과
        bs_price = black_scholes_call(S0, K, T, r, sigma)
        greeks = calculate_greeks(S0, K, T, r, sigma)
        
        option_results = {
            'bs_price': bs_price,
            'mc_price': mc_price,
            'greeks': greeks,
            'parameters': {'S0': S0, 'K': K, 'T': T, 'r': r, 'sigma': sigma}
        }
        
        print("✅ 옵션 가격 결정 완료")
        print(f"  Black-Scholes 가격: ${bs_price:.4f}")
        print(f"  Monte Carlo 가격: ${mc_price:.4f}")
        print(f"  Delta: {greeks['delta']:.4f}")
        print(f"  Gamma: {greeks['gamma']:.4f}")
        
        return option_results
    
    def backtest_strategy(self, start_date=None, end_date=None):
        """전략 백테스팅"""
        print("\n📊 전략 백테스팅")
        
        if start_date is None:
            start_date = self.return_data.index[0]
        if end_date is None:
            end_date = self.return_data.index[-1]
        
        # 백테스팅 기간 데이터
        backtest_returns = self.return_data.loc[start_date:end_date]
        
        # 벤치마크 (균등 가중 포트폴리오)
        benchmark_weights = np.ones(self.n_assets) / self.n_assets
        benchmark_returns = (backtest_returns * benchmark_weights).sum(axis=1)
        
        # 최적화된 포트폴리오 수익률
        if hasattr(self, 'portfolio_optimization_results'):
            strategy_returns = pd.Series(
                self.portfolio_optimization_results['portfolio_returns'],
                index=self.return_data.index
            ).loc[start_date:end_date]
        else:
            strategy_returns = benchmark_returns
        
        # 성과 비교
        strategy_perf = self.analyze_portfolio_performance(strategy_returns.values)
        benchmark_perf = self.analyze_portfolio_performance(benchmark_returns.values)
        
        # 누적 수익률
        strategy_cumulative = (1 + strategy_returns).cumprod()
        benchmark_cumulative = (1 + benchmark_returns).cumprod()
        
        backtest_results = {
            'strategy_performance': strategy_perf,
            'benchmark_performance': benchmark_perf,
            'strategy_cumulative': strategy_cumulative,
            'benchmark_cumulative': benchmark_cumulative,
            'outperformance': strategy_perf['annual_return'] - benchmark_perf['annual_return']
        }
        
        print("✅ 백테스팅 완료")
        print(f"  전략 연간수익률: {strategy_perf['annual_return']:.2%}")
        print(f"  벤치마크 연간수익률: {benchmark_perf['annual_return']:.2%}")
        print(f"  초과수익률: {backtest_results['outperformance']:.2%}")
        
        return backtest_results
    
    def create_comprehensive_visualization(self):
        """종합 시각화"""
        print("\n📈 종합 결과 시각화")
        
        fig = plt.figure(figsize=(20, 16))
        
        # 1. 자산 가격 추이
        plt.subplot(3, 3, 1)
        for asset in self.assets:
            plt.plot(self.price_data.index, self.price_data[asset], label=asset, alpha=0.8)
        plt.title('자산 가격 추이')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 2. 시장 상태 확률
        if hasattr(self, 'hmm_model'):
            plt.subplot(3, 3, 2)
            state_probs = self.hmm_model['state_probabilities']
            for i, state in enumerate(self.market_states):
                plt.plot(self.return_data.index, state_probs[:, i], 
                        label=state, alpha=0.8)
            plt.title('시장 상태 확률')
            plt.xlabel('Date')
            plt.ylabel('Probability')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 3. 포트폴리오 가중치
        if hasattr(self, 'portfolio_optimization_results'):
            plt.subplot(3, 3, 3)
            weights = self.portfolio_optimization_results['optimal_weights']
            for i, asset in enumerate(self.assets):
                plt.plot(self.return_data.index, weights[:, i], 
                        label=asset, alpha=0.8)
            plt.title('최적 포트폴리오 가중치')
            plt.xlabel('Date')
            plt.ylabel('Weight')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 4. 수익률 분포
        plt.subplot(3, 3, 4)
        if hasattr(self, 'portfolio_optimization_results'):
            portfolio_returns = self.portfolio_optimization_results['portfolio_returns']
            portfolio_returns = portfolio_returns[portfolio_returns != 0]
            plt.hist(portfolio_returns, bins=50, alpha=0.7, density=True,
                    color='skyblue', edgecolor='black')
            plt.axvline(np.mean(portfolio_returns), color='red', linestyle='--',
                       label=f'평균: {np.mean(portfolio_returns):.6f}')
            plt.title('포트폴리오 수익률 분포')
            plt.xlabel('Daily Return')
            plt.ylabel('Density')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 5. Monte Carlo 시뮬레이션
        if hasattr(self, 'risk_analysis_results'):
            plt.subplot(3, 3, 5)
            paths = self.risk_analysis_results['portfolio_paths']
            for i in range(min(100, len(paths))):
                plt.plot(paths[i], alpha=0.1, color='blue')
            plt.plot(np.mean(paths, axis=0), color='red', linewidth=2, label='평균')
            plt.title('Monte Carlo 경로 시뮬레이션')
            plt.xlabel('Days')
            plt.ylabel('Portfolio Value')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 6. VaR 분포
        if hasattr(self, 'risk_analysis_results'):
            plt.subplot(3, 3, 6)
            final_returns = ((self.risk_analysis_results['final_values'] - 100) / 100)
            plt.hist(final_returns, bins=50, alpha=0.7, density=True,
                    color='lightcoral', edgecolor='black')
            plt.axvline(self.risk_analysis_results['var_95'], color='red', 
                       linestyle='--', label=f'VaR 95%: {self.risk_analysis_results["var_95"]:.2%}')
            plt.title('최종 수익률 분포 및 VaR')
            plt.xlabel('Final Return')
            plt.ylabel('Density')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 7. 상관관계 히트맵
        plt.subplot(3, 3, 7)
        correlation_matrix = self.return_data.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, cbar_kws={'shrink': 0.8})
        plt.title('자산 간 상관관계')
        
        # 8. 백테스팅 결과
        if hasattr(self, 'backtest_strategy'):
            backtest_results = self.backtest_strategy()
            plt.subplot(3, 3, 8)
            plt.plot(backtest_results['strategy_cumulative'], 
                    label='최적화 전략', linewidth=2)
            plt.plot(backtest_results['benchmark_cumulative'], 
                    label='벤치마크', linewidth=2)
            plt.title('누적 수익률 비교')
            plt.xlabel('Date')
            plt.ylabel('Cumulative Return')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # 9. 리스크-수익률 산점도
        plt.subplot(3, 3, 9)
        for i, asset in enumerate(self.assets):
            asset_returns = self.return_data[asset]
            plt.scatter(np.std(asset_returns) * np.sqrt(252), 
                       np.mean(asset_returns) * 252,
                       label=asset, s=100, alpha=0.7)
        
        if hasattr(self, 'portfolio_optimization_results'):
            portfolio_returns = self.portfolio_optimization_results['portfolio_returns']
            portfolio_returns = portfolio_returns[portfolio_returns != 0]
            plt.scatter(np.std(portfolio_returns) * np.sqrt(252),
                       np.mean(portfolio_returns) * 252,
                       label='최적 포트폴리오', s=150, marker='*', color='red')
        
        plt.title('리스크-수익률 관계')
        plt.xlabel('연간 변동성')
        plt.ylabel('연간 수익률')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print("✅ 시각화 완료")
    
    def generate_comprehensive_report(self):
        """종합 분석 보고서 생성"""
        print("\n" + "="*80)
        print("확률과정 종합 프로젝트 - 최종 분석 보고서")
        print("="*80)
        
        print("\n📊 1. 데이터 개요")
        print("-" * 50)
        print(f"분석 기간: {self.price_data.index[0].strftime('%Y-%m-%d')} ~ {self.price_data.index[-1].strftime('%Y-%m-%d')}")
        print(f"자산 수: {self.n_assets}개")
        print(f"관측치 수: {len(self.return_data)}일")
        
        print("\n🔍 2. Hidden Markov Model 결과")
        print("-" * 50)
        if hasattr(self, 'hmm_model'):
            for state, stats in self.hmm_model['state_stats'].items():
                print(f"{state:>10}: 평균수익률={stats['mean']*252:.2%}, "
                      f"변동성={stats['std']*np.sqrt(252):.2%}, "
                      f"발생확률={stats['probability']:.1%}")
        
        print("\n📈 3. 포트폴리오 최적화 성과")
        print("-" * 50)
        if hasattr(self, 'portfolio_optimization_results'):
            perf = self.portfolio_optimization_results['performance']
            print(f"연간 수익률: {perf['annual_return']:.2%}")
            print(f"연간 변동성: {perf['annual_volatility']:.2%}")
            print(f"샤프 비율: {perf['sharpe_ratio']:.3f}")
            print(f"최대 낙폭: {perf['max_drawdown']:.2%}")
            print(f"총 수익률: {perf['total_return']:.2%}")
        
        print("\n⚡ 4. 리스크 분석 결과")
        print("-" * 50)
        if hasattr(self, 'risk_analysis_results'):
            risk = self.risk_analysis_results
            print(f"VaR (95%): {risk['var_95']:.2%}")
            print(f"VaR (99%): {risk['var_99']:.2%}")
            print(f"Expected Shortfall (95%): {risk['expected_shortfall_95']:.2%}")
            print(f"예상 수익률: {risk['mean_final_return']:.2%}")
            print(f"수익률 변동성: {risk['volatility_final_return']:.2%}")
        
        print("\n🎯 5. 옵션 가격 결정")
        print("-" * 50)
        option_results = self.option_pricing_analysis()
        print(f"내재 변동성: {option_results['parameters']['sigma']:.2%}")
        print(f"콜옵션 가격: ${option_results['bs_price']:.4f}")
        print(f"Delta: {option_results['greeks']['delta']:.4f}")
        print(f"Gamma: {option_results['greeks']['gamma']:.6f}")
        
        print("\n📊 6. 백테스팅 성과")
        print("-" * 50)
        backtest = self.backtest_strategy()
        print(f"전략 수익률: {backtest['strategy_performance']['annual_return']:.2%}")
        print(f"벤치마크 수익률: {backtest['benchmark_performance']['annual_return']:.2%}")
        print(f"초과 수익률: {backtest['outperformance']:.2%}")
        print(f"전략 샤프비율: {backtest['strategy_performance']['sharpe_ratio']:.3f}")
        print(f"벤치마크 샤프비율: {backtest['benchmark_performance']['sharpe_ratio']:.3f}")
        
        print("\n🔬 7. Week 8 확률과정 기법 활용 요약")
        print("-" * 50)
        print("✅ Day 92 - Markov Process: HMM으로 시장 상태 모델링")
        print("✅ Day 93 - Brownian Motion & SDE: 자산 가격 동역학 모델링")
        print("✅ Day 94 - Martingale Theory: 옵션 가격 결정 및 Greeks 계산")
        print("✅ Day 95 - Stochastic Optimization: 동적 포트폴리오 최적화")
        print("✅ Day 96 - Random Walks & Limit Theorems: Monte Carlo 리스크 분석")
        print("✅ Day 97 - Applications: 실제 금융 시스템 통합 구현")
        
        print("\n🎉 8. 결론")
        print("-" * 50)
        print("이 종합 프로젝트를 통해 확률과정 이론이 실제 금융 문제 해결에")
        print("어떻게 체계적으로 적용되는지 확인했습니다. 각각의 이론이 독립적으로")
        print("존재하는 것이 아니라 상호 보완적으로 작용하여 강력한 의사결정")
        print("프레임워크를 구성함을 입증했습니다.")
        
        print("\n" + "="*80)
        print("Week 8 확률과정 학습 완료 🎓")
        print("="*80)

def main():
    """메인 실행 함수"""
    print("Day 98: 확률과정 종합 프로젝트")
    print("=" * 70)
    
    # 프로젝트 초기화
    project = ComprehensiveStochasticProject(seed=42)
    
    try:
        # Phase 1: 데이터 생성 및 기초 모델링
        print("\n🚀 Phase 1: 기초 모델링")
        project.generate_synthetic_data(n_periods=1000)
        project.fit_hidden_markov_model()
        
        # Phase 2: 고급 기법 적용
        print("\n🔥 Phase 2: 고급 기법 적용")
        project.implement_portfolio_optimization()
        project.monte_carlo_risk_analysis()
        
        # Phase 3: 실제 응용과 검증
        print("\n⭐ Phase 3: 실제 응용")
        project.option_pricing_analysis()
        project.backtest_strategy()
        
        # 결과 시각화
        project.create_comprehensive_visualization()
        
        # 최종 보고서
        project.generate_comprehensive_report()
        
    except Exception as e:
        print(f"프로젝트 실행 중 오류 발생: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()