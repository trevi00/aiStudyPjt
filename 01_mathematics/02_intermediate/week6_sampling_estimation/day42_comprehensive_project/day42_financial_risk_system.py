"""
Day 42: Week 6 종합 프로젝트 - 고급 금융 리스크 관리 시스템
Advanced Financial Risk Management System using Sampling & Bayesian Methods

이 프로젝트는 Week 6에서 학습한 모든 샘플링과 베이지안 추론 기법을 통합하여
실제 금융 데이터를 활용한 포괄적인 리스크 관리 시스템을 구축합니다.

주요 기능:
1. Monte Carlo 시뮬레이션을 통한 VaR/CVaR 계산
2. Importance Sampling으로 극값 위험 분석
3. MCMC 베이지안 포트폴리오 최적화
4. Bootstrap 기반 백테스팅 및 신뢰구간
5. 베이지안 체제 변화 감지
6. 계층적 모델을 통한 다중 자산 분석
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, optimize
from scipy.special import gamma
import warnings
warnings.filterwarnings('ignore')

# 시각화 설정
plt.style.use('seaborn-v0_8')
plt.rcParams['figure.figsize'] = (12, 8)
np.random.seed(42)

class DataGenerator:
    """실제 금융 시장을 모방한 시뮬레이션 데이터 생성기"""
    
    def __init__(self):
        self.assets = ['Stocks', 'Bonds', 'Commodities', 'Real_Estate', 'Currency']
        self.n_assets = len(self.assets)
        
    def generate_market_data(self, n_days=1000, start_date='2020-01-01'):
        """다중 자산 시계열 데이터 생성"""
        dates = pd.date_range(start=start_date, periods=n_days, freq='D')
        
        # 자산별 특성 파라미터
        params = {
            'Stocks': {'mu': 0.0008, 'sigma': 0.02, 'jump_prob': 0.01, 'jump_size': -0.05},
            'Bonds': {'mu': 0.0003, 'sigma': 0.005, 'jump_prob': 0.005, 'jump_size': -0.02},
            'Commodities': {'mu': 0.0004, 'sigma': 0.025, 'jump_prob': 0.02, 'jump_size': 0.03},
            'Real_Estate': {'mu': 0.0005, 'sigma': 0.015, 'jump_prob': 0.008, 'jump_size': -0.03},
            'Currency': {'mu': 0.0001, 'sigma': 0.012, 'jump_prob': 0.015, 'jump_size': 0.02}
        }
        
        # 상관관계 행렬 (동적으로 변화)
        base_corr = np.array([
            [1.00, 0.15, 0.25, 0.30, -0.10],  # Stocks
            [0.15, 1.00, -0.05, 0.20, 0.05],  # Bonds
            [0.25, -0.05, 1.00, 0.15, 0.10],  # Commodities
            [0.30, 0.20, 0.15, 1.00, 0.08],   # Real_Estate
            [-0.10, 0.05, 0.10, 0.08, 1.00]   # Currency
        ])
        
        returns = np.zeros((n_days, self.n_assets))
        prices = np.zeros((n_days, self.n_assets))
        
        # 초기 가격
        prices[0] = [100, 100, 100, 100, 100]
        
        for t in range(1, n_days):
            # 체제 변화 (시장 스트레스 기간)
            stress_period = (t > 300 and t < 400) or (t > 700 and t < 800)
            vol_multiplier = 2.0 if stress_period else 1.0
            
            # 상관관계 동적 변화
            if stress_period:
                # 스트레스 기간에는 상관관계 증가
                corr_matrix = base_corr * 1.5
                np.fill_diagonal(corr_matrix, 1.0)
                corr_matrix = np.clip(corr_matrix, -1, 1)
            else:
                corr_matrix = base_corr
            
            # 다변량 정규분포에서 기본 수익률 생성
            means = [params[asset]['mu'] for asset in self.assets]
            sigmas = [params[asset]['sigma'] * vol_multiplier for asset in self.assets]
            cov_matrix = np.outer(sigmas, sigmas) * corr_matrix
            
            daily_returns = np.random.multivariate_normal(means, cov_matrix)
            
            # 점프 확산 추가 (Merton Jump-Diffusion)
            for i, asset in enumerate(self.assets):
                if np.random.random() < params[asset]['jump_prob']:
                    jump = np.random.normal(params[asset]['jump_size'], 0.02)
                    daily_returns[i] += jump
            
            returns[t] = daily_returns
            prices[t] = prices[t-1] * (1 + daily_returns)
        
        # DataFrame 구성
        returns_df = pd.DataFrame(returns[1:], 
                                index=dates[1:], 
                                columns=self.assets)
        prices_df = pd.DataFrame(prices, 
                               index=dates, 
                               columns=self.assets)
        
        return prices_df, returns_df
    
    def generate_macro_indicators(self, n_days=1000, start_date='2020-01-01'):
        """거시경제 지표 생성"""
        dates = pd.date_range(start=start_date, periods=n_days, freq='D')
        
        # VIX (변동성 지수) 시뮬레이션
        vix = self._generate_mean_reverting_series(
            n_days, mean=20, speed=0.1, volatility=5, initial=18
        )
        
        # 10년 국채 수익률
        treasury_yield = self._generate_mean_reverting_series(
            n_days, mean=2.5, speed=0.05, volatility=0.3, initial=2.2
        )
        
        # 달러 지수
        dollar_index = self._generate_mean_reverting_series(
            n_days, mean=100, speed=0.02, volatility=2, initial=98
        )
        
        # 인플레이션 기대치
        inflation_exp = self._generate_mean_reverting_series(
            n_days, mean=2.0, speed=0.01, volatility=0.2, initial=2.1
        )
        
        macro_df = pd.DataFrame({
            'VIX': vix,
            'Treasury_Yield': treasury_yield,
            'Dollar_Index': dollar_index,
            'Inflation_Exp': inflation_exp
        }, index=dates)
        
        return macro_df
    
    def _generate_mean_reverting_series(self, n_days, mean, speed, volatility, initial):
        """평균 회귀 시계열 생성 (Ornstein-Uhlenbeck 프로세스)"""
        series = np.zeros(n_days)
        series[0] = initial
        
        dt = 1/252  # 일간 단위
        
        for t in range(1, n_days):
            drift = speed * (mean - series[t-1]) * dt
            diffusion = volatility * np.sqrt(dt) * np.random.normal()
            series[t] = series[t-1] + drift + diffusion
            
            # 음수 방지 (필요한 경우)
            if mean > 0:
                series[t] = max(series[t], 0.1)
        
        return series

class MonteCarloRiskEngine:
    """Monte Carlo 시뮬레이션 기반 리스크 엔진"""
    
    def __init__(self, returns_data):
        self.returns = returns_data
        self.n_assets = len(returns_data.columns)
        self.asset_names = returns_data.columns.tolist()
        
    def estimate_parameters(self, method='historical'):
        """모수 추정"""
        if method == 'historical':
            self.mean_returns = self.returns.mean().values
            self.cov_matrix = self.returns.cov().values
            self.corr_matrix = self.returns.corr().values
            
        elif method == 'ewma':
            # 지수가중이동평균
            lambda_decay = 0.94
            weights = np.array([(1-lambda_decay) * lambda_decay**i 
                              for i in range(len(self.returns))])
            weights = weights[::-1] / weights.sum()
            
            self.mean_returns = np.average(self.returns.values, axis=0, weights=weights)
            
            # 지수가중 공분산 계산
            centered_returns = self.returns.values - self.mean_returns
            self.cov_matrix = np.cov(centered_returns.T, aweights=weights)
            
        return self.mean_returns, self.cov_matrix
    
    def portfolio_simulation(self, weights, n_simulations=10000, horizon_days=1):
        """포트폴리오 몬테카를로 시뮬레이션"""
        weights = np.array(weights)
        
        # 포트폴리오 수익률과 분산
        port_mean = np.dot(weights, self.mean_returns) * horizon_days
        port_var = np.dot(weights.T, np.dot(self.cov_matrix * horizon_days, weights))
        port_std = np.sqrt(port_var)
        
        # 시뮬레이션
        np.random.seed(42)
        
        # 방법 1: 정규분포 가정
        normal_returns = np.random.normal(port_mean, port_std, n_simulations)
        
        # 방법 2: 다변량 정규분포에서 자산별 수익률 생성 후 포트폴리오 구성
        asset_returns = np.random.multivariate_normal(
            self.mean_returns * horizon_days,
            self.cov_matrix * horizon_days,
            n_simulations
        )
        portfolio_returns = np.dot(asset_returns, weights)
        
        # 방법 3: Bootstrap 재표본추출
        bootstrap_indices = np.random.choice(len(self.returns), 
                                           size=(n_simulations, horizon_days), 
                                           replace=True)
        bootstrap_returns = []
        
        for sim in range(n_simulations):
            sim_returns = []
            for day in range(horizon_days):
                daily_returns = self.returns.iloc[bootstrap_indices[sim, day]]
                sim_returns.append(np.dot(daily_returns.values, weights))
            bootstrap_returns.append(np.sum(sim_returns))
        
        bootstrap_returns = np.array(bootstrap_returns)
        
        results = {
            'normal': normal_returns,
            'multivariate': portfolio_returns,
            'bootstrap': bootstrap_returns,
            'analytical': {
                'mean': port_mean,
                'std': port_std
            }
        }
        
        return results
    
    def calculate_risk_metrics(self, returns, confidence_levels=[0.95, 0.99]):
        """리스크 지표 계산"""
        returns = np.array(returns)
        metrics = {}
        
        # VaR (Value at Risk)
        for conf in confidence_levels:
            var = -np.percentile(returns, (1-conf)*100)
            metrics[f'VaR_{int(conf*100)}'] = var
        
        # CVaR (Conditional VaR / Expected Shortfall)
        for conf in confidence_levels:
            var_threshold = -np.percentile(returns, (1-conf)*100)
            cvar = -np.mean(returns[returns <= -var_threshold])
            metrics[f'CVaR_{int(conf*100)}'] = cvar
        
        # 기본 통계량
        metrics['mean'] = np.mean(returns)
        metrics['std'] = np.std(returns)
        metrics['skewness'] = stats.skew(returns)
        metrics['kurtosis'] = stats.kurtosis(returns)
        metrics['min'] = np.min(returns)
        metrics['max'] = np.max(returns)
        
        return metrics
    
    def stress_testing(self, weights, scenarios):
        """스트레스 테스팅"""
        weights = np.array(weights)
        stress_results = {}
        
        for scenario_name, scenario_params in scenarios.items():
            if scenario_name == 'market_crash':
                # 주식 -30%, 상관관계 증가
                stressed_returns = self.mean_returns.copy()
                stressed_returns[0] = -0.30  # Stocks
                stressed_cov = self.cov_matrix * 2  # 분산 증가
                
                stressed_portfolio_return = np.dot(weights, stressed_returns)
                stressed_portfolio_risk = np.sqrt(np.dot(weights.T, 
                                                        np.dot(stressed_cov, weights)))
                
                stress_results[scenario_name] = {
                    'return': stressed_portfolio_return,
                    'risk': stressed_portfolio_risk
                }
                
            elif scenario_name == 'interest_rate_shock':
                # 금리 급등 시나리오
                stressed_returns = self.mean_returns.copy()
                stressed_returns[1] = -0.15  # Bonds
                
                stressed_portfolio_return = np.dot(weights, stressed_returns)
                stress_results[scenario_name] = {
                    'return': stressed_portfolio_return
                }
        
        return stress_results

class ImportanceSamplingAnalyzer:
    """중요도 샘플링을 통한 극값 분석"""
    
    def __init__(self):
        self.samples = None
        self.weights = None
        
    def extreme_event_probability(self, portfolio_params, threshold, 
                                 n_samples=50000, method='adaptive'):
        """극값 이벤트 확률 추정"""
        portfolio_mean, portfolio_std = portfolio_params
        
        if method == 'naive_mc':
            # 순수 몬테카를로
            samples = np.random.normal(portfolio_mean, portfolio_std, n_samples)
            extreme_prob = np.mean(samples <= threshold)
            
        elif method == 'importance_sampling':
            # 중요도 샘플링 - 제안분포를 극값 영역에 집중
            proposal_mean = threshold - portfolio_std  # 극값 영역 근처로 이동
            proposal_std = portfolio_std
            
            # 제안분포에서 샘플링
            samples = np.random.normal(proposal_mean, proposal_std, n_samples)
            
            # 중요도 가중치 계산
            target_density = stats.norm.pdf(samples, portfolio_mean, portfolio_std)
            proposal_density = stats.norm.pdf(samples, proposal_mean, proposal_std)
            weights = target_density / proposal_density
            
            # 극값 이벤트 지시자
            indicators = (samples <= threshold).astype(float)
            
            # 가중평균으로 확률 추정
            extreme_prob = np.sum(weights * indicators) / np.sum(weights)
            
            self.samples = samples
            self.weights = weights
            
        elif method == 'adaptive':
            # 적응적 중요도 샘플링
            extreme_prob = self._adaptive_importance_sampling(
                portfolio_mean, portfolio_std, threshold, n_samples
            )
        
        return extreme_prob, self.samples, self.weights
    
    def _adaptive_importance_sampling(self, mu, sigma, threshold, n_samples):
        """적응적 중요도 샘플링"""
        # 초기 제안분포
        proposal_mu = threshold - sigma
        proposal_sigma = sigma
        
        n_iterations = 5
        batch_size = n_samples // n_iterations
        
        all_samples = []
        all_weights = []
        
        for iteration in range(n_iterations):
            # 배치 샘플링
            batch_samples = np.random.normal(proposal_mu, proposal_sigma, batch_size)
            
            # 가중치 계산
            target_density = stats.norm.pdf(batch_samples, mu, sigma)
            proposal_density = stats.norm.pdf(batch_samples, proposal_mu, proposal_sigma)
            batch_weights = target_density / proposal_density
            
            all_samples.extend(batch_samples)
            all_weights.extend(batch_weights)
            
            # 적응: 극값 영역의 샘플들을 이용해 제안분포 업데이트
            extreme_samples = batch_samples[batch_samples <= threshold]
            if len(extreme_samples) > 10:
                proposal_mu = np.mean(extreme_samples)
                proposal_sigma = np.std(extreme_samples)
        
        # 최종 확률 계산
        all_samples = np.array(all_samples)
        all_weights = np.array(all_weights)
        indicators = (all_samples <= threshold).astype(float)
        
        extreme_prob = np.sum(all_weights * indicators) / np.sum(all_weights)
        
        self.samples = all_samples
        self.weights = all_weights
        
        return extreme_prob

class BayesianPortfolioOptimizer:
    """베이지안 포트폴리오 최적화"""
    
    def __init__(self, returns_data):
        self.returns = returns_data
        self.n_assets = len(returns_data.columns)
        self.asset_names = returns_data.columns.tolist()
        
    def black_litterman_bayesian(self, market_caps, risk_aversion=3, 
                                tau=0.025, views=None, view_uncertainty=None):
        """Black-Litterman 모델의 베이지안 구현"""
        # 시장 데이터에서 모수 추정
        returns_cov = self.returns.cov().values
        
        # 시장 균형 수익률 (역최적화)
        market_weights = market_caps / np.sum(market_caps)
        pi = risk_aversion * np.dot(returns_cov, market_weights)
        
        # 사전분포: 시장 균형 수익률
        prior_mean = pi
        prior_cov = tau * returns_cov
        
        if views is not None and view_uncertainty is not None:
            # 투자자 관점 (views) 통합
            P = views  # 관점 매트릭스
            Q = np.array([0.05, -0.02])  # 예시: 관점별 기대 수익률
            Omega = view_uncertainty  # 관점의 불확실성
            
            # 베이지안 업데이트
            precision_prior = np.linalg.inv(prior_cov)
            precision_views = np.dot(P.T, np.dot(np.linalg.inv(Omega), P))
            
            posterior_precision = precision_prior + precision_views
            posterior_cov = np.linalg.inv(posterior_precision)
            
            posterior_mean = np.dot(posterior_cov, 
                                  np.dot(precision_prior, prior_mean) +
                                  np.dot(P.T, np.dot(np.linalg.inv(Omega), Q)))
        else:
            # 관점이 없는 경우 사전분포가 사후분포
            posterior_mean = prior_mean
            posterior_cov = prior_cov
        
        return {
            'posterior_mean': posterior_mean,
            'posterior_cov': posterior_cov,
            'prior_mean': prior_mean,
            'prior_cov': prior_cov
        }
    
    def mcmc_portfolio_optimization(self, target_return=0.1, n_samples=5000):
        """MCMC를 이용한 베이지안 포트폴리오 최적화"""
        returns_mean = self.returns.mean().values
        returns_cov = self.returns.cov().values
        
        # 사전분포: 균등분포 (제약조건: 가중치 합 = 1, 가중치 >= 0)
        def log_prior(weights):
            if np.all(weights >= 0) and np.abs(np.sum(weights) - 1) < 1e-6:
                return 0  # 균등분포
            else:
                return -np.inf
        
        # 우도함수: 다변량 정규분포
        def log_likelihood(weights):
            portfolio_return = np.dot(weights, returns_mean)
            portfolio_variance = np.dot(weights.T, np.dot(returns_cov, weights))
            
            # 목표 수익률에 대한 우도 (간단한 모델)
            return -0.5 * (portfolio_return - target_return)**2 / 0.01**2
        
        def log_posterior(weights):
            return log_prior(weights) + log_likelihood(weights)
        
        # Metropolis-Hastings 샘플링
        samples = []
        current_weights = np.ones(self.n_assets) / self.n_assets  # 초기값
        current_log_posterior = log_posterior(current_weights)
        
        n_accepted = 0
        
        for i in range(n_samples):
            # 제안 생성 (Dirichlet 분포 사용)
            alpha = current_weights * 100 + 1  # concentration parameter
            proposal_weights = np.random.dirichlet(alpha)
            
            proposal_log_posterior = log_posterior(proposal_weights)
            
            # 수용 확률
            alpha_accept = min(1, np.exp(proposal_log_posterior - current_log_posterior))
            
            if np.random.random() < alpha_accept:
                current_weights = proposal_weights
                current_log_posterior = proposal_log_posterior
                n_accepted += 1
            
            samples.append(current_weights.copy())
        
        acceptance_rate = n_accepted / n_samples
        samples = np.array(samples)
        
        # 번인 제거
        burn_in = n_samples // 4
        samples = samples[burn_in:]
        
        return {
            'samples': samples,
            'acceptance_rate': acceptance_rate,
            'posterior_mean_weights': np.mean(samples, axis=0),
            'posterior_std_weights': np.std(samples, axis=0)
        }

class BootstrapValidator:
    """Bootstrap을 이용한 모델 검증"""
    
    def __init__(self, returns_data):
        self.returns = returns_data
        self.n_obs = len(returns_data)
        
    def time_series_bootstrap(self, block_length=20, n_bootstrap=1000):
        """시계열 블록 부트스트랩"""
        n_blocks = int(np.ceil(self.n_obs / block_length))
        bootstrap_series = []
        
        for b in range(n_bootstrap):
            bootstrap_data = []
            
            for _ in range(n_blocks):
                # 블록 시작점 랜덤 선택
                start_idx = np.random.randint(0, self.n_obs - block_length + 1)
                block = self.returns.iloc[start_idx:start_idx + block_length]
                bootstrap_data.append(block)
            
            # 블록들 연결하고 원래 길이로 자르기
            bootstrap_series_b = pd.concat(bootstrap_data, ignore_index=True)
            bootstrap_series_b = bootstrap_series_b.iloc[:self.n_obs]
            bootstrap_series.append(bootstrap_series_b)
        
        return bootstrap_series
    
    def backtest_confidence_intervals(self, portfolio_weights, 
                                    performance_metric='sharpe_ratio',
                                    confidence=0.95, n_bootstrap=1000):
        """백테스팅 성과의 신뢰구간 계산"""
        
        def calculate_performance(returns_data, weights):
            portfolio_returns = np.dot(returns_data.values, weights)
            
            if performance_metric == 'sharpe_ratio':
                return np.mean(portfolio_returns) / np.std(portfolio_returns) * np.sqrt(252)
            elif performance_metric == 'max_drawdown':
                cumulative_returns = np.cumprod(1 + portfolio_returns) - 1
                peak = np.maximum.accumulate(cumulative_returns)
                drawdown = (cumulative_returns - peak) / (1 + peak)
                return -np.min(drawdown)
            elif performance_metric == 'total_return':
                return np.prod(1 + portfolio_returns) - 1
        
        # 원래 성과
        original_performance = calculate_performance(self.returns, portfolio_weights)
        
        # 부트스트랩 성과들
        bootstrap_series = self.time_series_bootstrap(n_bootstrap=n_bootstrap)
        bootstrap_performances = []
        
        for bootstrap_data in bootstrap_series:
            perf = calculate_performance(bootstrap_data, portfolio_weights)
            bootstrap_performances.append(perf)
        
        bootstrap_performances = np.array(bootstrap_performances)
        
        # 신뢰구간 계산
        alpha = 1 - confidence
        lower_percentile = (alpha/2) * 100
        upper_percentile = (1 - alpha/2) * 100
        
        ci_lower = np.percentile(bootstrap_performances, lower_percentile)
        ci_upper = np.percentile(bootstrap_performances, upper_percentile)
        
        return {
            'original_performance': original_performance,
            'bootstrap_mean': np.mean(bootstrap_performances),
            'bootstrap_std': np.std(bootstrap_performances),
            'confidence_interval': (ci_lower, ci_upper),
            'bootstrap_performances': bootstrap_performances
        }

class MarketRegimeDetector:
    """베이지안 시장 체제 감지"""
    
    def __init__(self, returns_data):
        self.returns = returns_data
        self.n_obs = len(returns_data)
        
    def bayesian_changepoint_detection(self, asset_index=0, n_samples=2000):
        """베이지안 변화점 감지"""
        y = self.returns.iloc[:, asset_index].values
        n = len(y)
        
        # 단순한 변화점 모델: 평균과 분산이 변하는 시점
        def log_likelihood_segment(data):
            if len(data) < 2:
                return -np.inf
            mean = np.mean(data)
            var = np.var(data, ddof=1)
            if var <= 0:
                return -np.inf
            return -0.5 * len(data) * np.log(2 * np.pi * var) - 0.5 * np.sum((data - mean)**2) / var
        
        # 베이지안 정보 기준으로 변화점 후보 평가
        changepoint_scores = []
        
        for t in range(30, n-30):  # 최소 30일 관측
            # 세그먼트 나누기
            segment1 = y[:t]
            segment2 = y[t:]
            
            # 로그 우도 계산
            ll1 = log_likelihood_segment(segment1)
            ll2 = log_likelihood_segment(segment2)
            ll_full = log_likelihood_segment(y)
            
            # BIC 스코어 (간단한 근사)
            bic_split = -2 * (ll1 + ll2) + 4 * np.log(n)  # 4개 파라미터 (각 세그먼트당 평균, 분산)
            bic_full = -2 * ll_full + 2 * np.log(n)  # 2개 파라미터
            
            score = bic_full - bic_split  # 높을수록 변화점일 가능성 높음
            changepoint_scores.append((t, score))
        
        # 최고 스코어의 변화점들 찾기
        changepoint_scores.sort(key=lambda x: x[1], reverse=True)
        
        return {
            'changepoints': [cp[0] for cp in changepoint_scores[:3]],  # 상위 3개
            'scores': [cp[1] for cp in changepoint_scores[:3]],
            'all_scores': changepoint_scores
        }
    
    def regime_switching_model(self, asset_index=0):
        """간단한 체제 전환 모델"""
        returns = self.returns.iloc[:, asset_index].values
        
        # 2-state Hidden Markov Model의 간단한 구현
        # State 0: 저변동성, State 1: 고변동성
        
        # EM 알고리즘의 간단한 버전
        n_states = 2
        n_obs = len(returns)
        
        # 초기 파라미터
        means = np.array([-0.005, 0.01])  # 각 상태의 평균
        stds = np.array([0.01, 0.03])     # 각 상태의 표준편차
        transition_matrix = np.array([[0.95, 0.05], [0.1, 0.9]])  # 전이 확률
        
        # Forward-backward 알고리즘 (간단화된 버전)
        state_probabilities = np.zeros((n_obs, n_states))
        
        # 각 시점에서의 상태 확률 추정 (간단한 휴리스틱)
        for t in range(n_obs):
            # 각 상태에서의 우도
            likelihoods = [stats.norm.pdf(returns[t], means[s], stds[s]) 
                          for s in range(n_states)]
            
            # 정규화하여 확률로 변환
            total_likelihood = sum(likelihoods)
            if total_likelihood > 0:
                state_probabilities[t] = np.array(likelihoods) / total_likelihood
            else:
                state_probabilities[t] = [0.5, 0.5]
        
        # 가장 가능성 높은 상태 시퀀스
        most_likely_states = np.argmax(state_probabilities, axis=1)
        
        return {
            'state_probabilities': state_probabilities,
            'most_likely_states': most_likely_states,
            'parameters': {
                'means': means,
                'stds': stds,
                'transition_matrix': transition_matrix
            }
        }

def comprehensive_analysis_demo():
    """종합 분석 데모"""
    print("="*80)
    print("고급 금융 리스크 관리 시스템 - 종합 분석")
    print("="*80)
    
    # 1. 데이터 생성
    print("\\n1. 시장 데이터 생성 중...")
    data_gen = DataGenerator()
    prices_df, returns_df = data_gen.generate_market_data(n_days=1000)
    macro_df = data_gen.generate_macro_indicators(n_days=1000)
    
    print(f"생성된 데이터: {len(returns_df)}일, {len(returns_df.columns)}개 자산")
    print("자산 클래스:", list(returns_df.columns))
    
    # 2. Monte Carlo 리스크 분석
    print("\\n2. Monte Carlo 리스크 분석...")
    risk_engine = MonteCarloRiskEngine(returns_df)
    risk_engine.estimate_parameters(method='historical')
    
    # 균등 가중 포트폴리오
    equal_weights = np.ones(len(returns_df.columns)) / len(returns_df.columns)
    portfolio_sims = risk_engine.portfolio_simulation(
        weights=equal_weights, 
        n_simulations=10000, 
        horizon_days=1
    )
    
    # 리스크 지표 계산
    risk_metrics = {}
    for method in ['normal', 'multivariate', 'bootstrap']:
        risk_metrics[method] = risk_engine.calculate_risk_metrics(
            portfolio_sims[method]
        )
    
    print("\\n균등 가중 포트폴리오 리스크 지표:")
    for method, metrics in risk_metrics.items():
        print(f"\\n{method.upper()} 방법:")
        print(f"  VaR 95%: {metrics['VaR_95']:.4f}")
        print(f"  CVaR 95%: {metrics['CVaR_95']:.4f}")
        print(f"  샤프비: {metrics['mean']/metrics['std']*np.sqrt(252):.2f}")
    
    # 3. 중요도 샘플링 극값 분석
    print("\\n3. 극값 이벤트 분석...")
    importance_analyzer = ImportanceSamplingAnalyzer()
    
    portfolio_mean = np.dot(equal_weights, risk_engine.mean_returns)
    portfolio_std = np.sqrt(np.dot(equal_weights.T, 
                                  np.dot(risk_engine.cov_matrix, equal_weights)))
    
    threshold = -0.05  # -5% 손실
    
    # 다양한 방법으로 극값 확률 추정
    prob_naive, _, _ = importance_analyzer.extreme_event_probability(
        (portfolio_mean, portfolio_std), threshold, method='naive_mc'
    )
    
    prob_is, samples_is, weights_is = importance_analyzer.extreme_event_probability(
        (portfolio_mean, portfolio_std), threshold, method='importance_sampling'
    )
    
    prob_adaptive, _, _ = importance_analyzer.extreme_event_probability(
        (portfolio_mean, portfolio_std), threshold, method='adaptive'
    )
    
    print(f"극값 확률 추정 (일일 손실 > 5%):")
    print(f"  순수 MC: {prob_naive:.6f}")
    print(f"  중요도 샘플링: {prob_is:.6f}")
    print(f"  적응적 IS: {prob_adaptive:.6f}")
    
    # 4. 베이지안 포트폴리오 최적화
    print("\\n4. 베이지안 포트폴리오 최적화...")
    bayes_optimizer = BayesianPortfolioOptimizer(returns_df)
    
    # 시장 시가총액 (예시)
    market_caps = np.array([0.6, 0.25, 0.08, 0.05, 0.02]) * 1000  # 비중을 반영한 예시값
    
    bl_result = bayes_optimizer.black_litterman_bayesian(
        market_caps=market_caps,
        risk_aversion=3
    )
    
    print("Black-Litterman 베이지안 결과:")
    print(f"사후 기대수익률:")
    for i, asset in enumerate(returns_df.columns):
        print(f"  {asset}: {bl_result['posterior_mean'][i]*252:.2%}")
    
    # MCMC 포트폴리오 최적화
    mcmc_result = bayes_optimizer.mcmc_portfolio_optimization(
        target_return=0.08, n_samples=3000
    )
    
    print(f"\\nMCMC 최적화 결과 (수용률: {mcmc_result['acceptance_rate']:.2%}):")
    print("베이지안 최적 가중치:")
    for i, asset in enumerate(returns_df.columns):
        mean_weight = mcmc_result['posterior_mean_weights'][i]
        std_weight = mcmc_result['posterior_std_weights'][i]
        print(f"  {asset}: {mean_weight:.3f} ± {std_weight:.3f}")
    
    # 5. Bootstrap 검증
    print("\\n5. Bootstrap 백테스팅 검증...")
    bootstrap_validator = BootstrapValidator(returns_df)
    
    # 샤프비 신뢰구간
    sharpe_ci = bootstrap_validator.backtest_confidence_intervals(
        portfolio_weights=equal_weights,
        performance_metric='sharpe_ratio',
        confidence=0.95,
        n_bootstrap=500
    )
    
    print("균등 가중 포트폴리오 샤프비:")
    print(f"  원래 값: {sharpe_ci['original_performance']:.3f}")
    print(f"  Bootstrap 평균: {sharpe_ci['bootstrap_mean']:.3f}")
    print(f"  95% 신뢰구간: [{sharpe_ci['confidence_interval'][0]:.3f}, "
          f"{sharpe_ci['confidence_interval'][1]:.3f}]")
    
    # 6. 시장 체제 감지
    print("\\n6. 시장 체제 변화 감지...")
    regime_detector = MarketRegimeDetector(returns_df)
    
    # 변화점 감지 (주식 자산)
    changepoint_result = regime_detector.bayesian_changepoint_detection(asset_index=0)
    print(f"감지된 변화점들 (주식): {changepoint_result['changepoints']}")
    
    # 체제 전환 모델
    regime_result = regime_detector.regime_switching_model(asset_index=0)
    
    # 고변동성 체제 비율
    high_vol_periods = np.mean(regime_result['most_likely_states'])
    print(f"고변동성 체제 비율: {high_vol_periods:.2%}")
    
    # 7. 종합 시각화
    create_comprehensive_visualization(
        returns_df, macro_df, portfolio_sims, risk_metrics,
        importance_analyzer, mcmc_result, sharpe_ci, regime_result
    )
    
    print("\\n" + "="*80)
    print("종합 분석 완료!")
    print("="*80)

def create_comprehensive_visualization(returns_df, macro_df, portfolio_sims, 
                                     risk_metrics, importance_analyzer, 
                                     mcmc_result, sharpe_ci, regime_result):
    """종합적인 시각화 생성"""
    
    fig = plt.figure(figsize=(20, 24))
    
    # 1. 자산별 가격 추이
    ax1 = plt.subplot(4, 3, 1)
    prices_normalized = (1 + returns_df).cumprod()
    for col in prices_normalized.columns:
        ax1.plot(prices_normalized.index, prices_normalized[col], 
                label=col, alpha=0.8)
    ax1.set_title('자산별 누적 수익률', fontsize=12, fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # 2. 상관관계 히트맵
    ax2 = plt.subplot(4, 3, 2)
    corr_matrix = returns_df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu_r', center=0, 
                ax=ax2, cbar_kws={'shrink': 0.8})
    ax2.set_title('자산간 상관관계', fontsize=12, fontweight='bold')
    
    # 3. 포트폴리오 수익률 분포 비교
    ax3 = plt.subplot(4, 3, 3)
    methods = ['normal', 'multivariate', 'bootstrap']
    colors = ['blue', 'red', 'green']
    
    for i, method in enumerate(methods):
        ax3.hist(portfolio_sims[method], bins=50, alpha=0.6, 
                density=True, label=method, color=colors[i])
    
    # VaR 라인 표시
    for method in methods:
        var_95 = -np.percentile(portfolio_sims[method], 5)
        ax3.axvline(-var_95, color=colors[methods.index(method)], 
                   linestyle='--', alpha=0.8)
    
    ax3.set_title('포트폴리오 수익률 분포', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 리스크 지표 비교
    ax4 = plt.subplot(4, 3, 4)
    metrics_names = ['VaR_95', 'CVaR_95']
    x_pos = np.arange(len(methods))
    
    for i, metric in enumerate(metrics_names):
        values = [risk_metrics[method][metric] for method in methods]
        ax4.bar(x_pos + i*0.25, values, 0.25, 
               label=metric, alpha=0.8)
    
    ax4.set_xlabel('방법')
    ax4.set_ylabel('리스크 지표')
    ax4.set_title('방법별 리스크 지표 비교', fontsize=12, fontweight='bold')
    ax4.set_xticks(x_pos + 0.125)
    ax4.set_xticklabels(methods)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. 중요도 샘플링 결과
    if hasattr(importance_analyzer, 'samples') and importance_analyzer.samples is not None:
        ax5 = plt.subplot(4, 3, 5)
        
        # 원래 분포와 중요도 샘플 비교
        x_range = np.linspace(-0.15, 0.05, 1000)
        original_pdf = stats.norm.pdf(x_range, 0.0004, 0.02)  # 예시 파라미터
        
        ax5.plot(x_range, original_pdf, 'b-', label='원래 분포', linewidth=2)
        ax5.hist(importance_analyzer.samples, bins=100, density=True, 
                alpha=0.6, color='red', label='중요도 샘플')
        ax5.axvline(-0.05, color='black', linestyle='--', 
                   label='극값 임계값 (-5%)')
        ax5.set_title('중요도 샘플링', fontsize=12, fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    
    # 6. MCMC 포트폴리오 가중치
    ax6 = plt.subplot(4, 3, 6)
    weights_mean = mcmc_result['posterior_mean_weights']
    weights_std = mcmc_result['posterior_std_weights']
    
    x_pos = np.arange(len(returns_df.columns))
    ax6.bar(x_pos, weights_mean, yerr=weights_std, capsize=5, alpha=0.8)
    ax6.set_xlabel('자산')
    ax6.set_ylabel('가중치')
    ax6.set_title('베이지안 최적 포트폴리오 가중치', fontsize=12, fontweight='bold')
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(returns_df.columns, rotation=45)
    ax6.grid(True, alpha=0.3)
    
    # 7. MCMC 트레이스 플롯
    ax7 = plt.subplot(4, 3, 7)
    # 첫 번째 자산의 가중치 트레이스
    ax7.plot(mcmc_result['samples'][:, 0])
    ax7.set_xlabel('반복')
    ax7.set_ylabel(f'{returns_df.columns[0]} 가중치')
    ax7.set_title('MCMC 트레이스 플롯', fontsize=12, fontweight='bold')
    ax7.grid(True, alpha=0.3)
    
    # 8. Bootstrap 샤프비 분포
    ax8 = plt.subplot(4, 3, 8)
    ax8.hist(sharpe_ci['bootstrap_performances'], bins=50, alpha=0.7, 
            density=True, color='green')
    ax8.axvline(sharpe_ci['original_performance'], color='red', 
               linewidth=2, label='원래 값')
    ax8.axvline(sharpe_ci['confidence_interval'][0], color='black', 
               linestyle='--', alpha=0.8)
    ax8.axvline(sharpe_ci['confidence_interval'][1], color='black', 
               linestyle='--', alpha=0.8)
    ax8.set_title('Bootstrap 샤프비 분포', fontsize=12, fontweight='bold')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # 9. 시장 체제 변화
    ax9 = plt.subplot(4, 3, 9)
    regime_probs = regime_result['state_probabilities']
    dates = returns_df.index
    
    ax9.fill_between(dates, 0, regime_probs[:, 1], 
                    alpha=0.6, label='고변동성 체제 확률')
    ax9.set_ylabel('체제 확률')
    ax9.set_title('시장 체제 전환', fontsize=12, fontweight='bold')
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    
    # 10. 변동성 시계열
    ax10 = plt.subplot(4, 3, 10)
    rolling_vol = returns_df.iloc[:, 0].rolling(30).std() * np.sqrt(252)
    ax10.plot(returns_df.index, rolling_vol, color='purple', alpha=0.8)
    ax10.set_ylabel('연환산 변동성')
    ax10.set_title(f'{returns_df.columns[0]} 30일 롤링 변동성', 
                  fontsize=12, fontweight='bold')
    ax10.grid(True, alpha=0.3)
    
    # 11. 효율적 투자선
    ax11 = plt.subplot(4, 3, 11)
    # 간단한 효율적 투자선 시뮬레이션
    n_portfolios = 1000
    returns_mean = returns_df.mean().values * 252
    returns_cov = returns_df.cov().values * 252
    
    results = []
    for _ in range(n_portfolios):
        weights = np.random.random(len(returns_df.columns))
        weights /= np.sum(weights)
        
        port_return = np.sum(returns_mean * weights)
        port_vol = np.sqrt(np.dot(weights.T, np.dot(returns_cov, weights)))
        
        results.append([port_return, port_vol])
    
    results = np.array(results)
    ax11.scatter(results[:, 1], results[:, 0], alpha=0.3, s=1)
    
    # 베이지안 최적 포트폴리오 표시
    bayes_return = np.sum(returns_mean * mcmc_result['posterior_mean_weights'])
    bayes_vol = np.sqrt(np.dot(mcmc_result['posterior_mean_weights'].T, 
                              np.dot(returns_cov, mcmc_result['posterior_mean_weights'])))
    ax11.scatter(bayes_vol, bayes_return, color='red', s=100, 
                label='베이지안 최적', marker='*')
    
    ax11.set_xlabel('연환산 변동성')
    ax11.set_ylabel('연환산 수익률')
    ax11.set_title('효율적 투자선', fontsize=12, fontweight='bold')
    ax11.legend()
    ax11.grid(True, alpha=0.3)
    
    # 12. 거시경제 지표
    ax12 = plt.subplot(4, 3, 12)
    macro_normalized = (macro_df - macro_df.mean()) / macro_df.std()
    for col in macro_normalized.columns:
        ax12.plot(macro_normalized.index, macro_normalized[col], 
                 label=col, alpha=0.8)
    ax12.set_title('거시경제 지표 (표준화)', fontsize=12, fontweight='bold')
    ax12.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax12.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    comprehensive_analysis_demo()