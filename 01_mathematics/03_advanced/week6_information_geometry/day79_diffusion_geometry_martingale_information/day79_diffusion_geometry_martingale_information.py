"""
Day 79: 확산 기하학과 마팅게일 정보 이론 구현
Diffusion Geometry and Martingale Information Theory Implementation

확산 과정의 정보기하학적 해석과 마팅게일 정보 이론을 Python으로 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import integrate, optimize, stats
from scipy.special import erf, erfc
import seaborn as sns
from typing import Callable, Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')

class StochasticDifferentialEquation:
    """확률적 미분방정식의 기본 클래스"""
    
    def __init__(self, drift: Callable, diffusion: Callable, 
                 dimension: int = 1):
        self.drift = drift          # μ(x, t)
        self.diffusion = diffusion  # σ(x, t)
        self.dimension = dimension
    
    def euler_maruyama(self, x0: np.ndarray, t_span: Tuple[float, float],
                      n_steps: int, n_paths: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """오일러-마루야마 방법으로 SDE 해결"""
        t_start, t_end = t_span
        dt = (t_end - t_start) / n_steps
        sqrt_dt = np.sqrt(dt)
        
        # 시간 그리드
        t = np.linspace(t_start, t_end, n_steps + 1)
        
        # 해의 배열 초기화
        if np.isscalar(x0):
            x = np.zeros((n_paths, n_steps + 1))
            x[:, 0] = x0
        else:
            x = np.zeros((n_paths, len(x0), n_steps + 1))
            x[:, :, 0] = x0
        
        # 시간 스텝핑
        for i in range(n_steps):
            # 브라운 운동 증분
            if self.dimension == 1:
                dW = np.random.normal(0, sqrt_dt, n_paths)
                if np.isscalar(x0):
                    x_curr = x[:, i]
                else:
                    x_curr = x[:, :, i]
                    
                drift_val = np.array([self.drift(x_curr[j], t[i]) for j in range(n_paths)])
                diffusion_val = np.array([self.diffusion(x_curr[j], t[i]) for j in range(n_paths)])
                
                if np.isscalar(x0):
                    x[:, i+1] = x_curr + drift_val * dt + diffusion_val * dW
                else:
                    x[:, :, i+1] = x_curr + drift_val * dt + diffusion_val.reshape(-1, 1) * dW.reshape(-1, 1)
            else:
                # 다차원 경우
                dW = np.random.normal(0, sqrt_dt, (n_paths, self.dimension))
                x_curr = x[:, :, i]
                
                for j in range(n_paths):
                    drift_val = self.drift(x_curr[j], t[i])
                    diffusion_val = self.diffusion(x_curr[j], t[i])
                    x[j, :, i+1] = (x_curr[j] + drift_val * dt + 
                                   diffusion_val @ dW[j])
        
        return t, x
    
    def milstein(self, x0: np.ndarray, t_span: Tuple[float, float],
                n_steps: int, n_paths: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """밀스타인 방법 (1차원만 지원)"""
        if self.dimension > 1:
            raise NotImplementedError("밀스타인 방법은 1차원만 지원됩니다")
            
        t_start, t_end = t_span
        dt = (t_end - t_start) / n_steps
        sqrt_dt = np.sqrt(dt)
        
        t = np.linspace(t_start, t_end, n_steps + 1)
        x = np.zeros((n_paths, n_steps + 1))
        x[:, 0] = x0
        
        for i in range(n_steps):
            dW = np.random.normal(0, sqrt_dt, n_paths)
            x_curr = x[:, i]
            
            # 수치적 미분으로 σ' 계산
            h = 1e-6
            sigma_curr = np.array([self.diffusion(x_curr[j], t[i]) for j in range(n_paths)])
            sigma_plus = np.array([self.diffusion(x_curr[j] + h, t[i]) for j in range(n_paths)])
            sigma_prime = (sigma_plus - sigma_curr) / h
            
            drift_val = np.array([self.drift(x_curr[j], t[i]) for j in range(n_paths)])
            
            # 밀스타인 업데이트
            x[:, i+1] = (x_curr + drift_val * dt + sigma_curr * dW + 
                        0.5 * sigma_curr * sigma_prime * (dW**2 - dt))
        
        return t, x

class GeometricBrownianMotion(StochasticDifferentialEquation):
    """기하 브라운 운동 (블랙-숄즈 모델)"""
    
    def __init__(self, mu: float, sigma: float):
        self.mu = mu      # 드리프트
        self.sigma = sigma  # 변동성
        
        def drift(x, t):
            return self.mu * x
        
        def diffusion(x, t):
            return self.sigma * x
            
        super().__init__(drift, diffusion, dimension=1)
    
    def analytical_solution(self, x0: float, t: np.ndarray) -> np.ndarray:
        """해석적 해"""
        return x0 * np.exp((self.mu - 0.5 * self.sigma**2) * t + 
                          self.sigma * np.random.normal(0, np.sqrt(t), len(t)))

class OrnsteinUhlenbeckProcess(StochasticDifferentialEquation):
    """오른스타인-울렌벡 과정 (평균 회귀 과정)"""
    
    def __init__(self, theta: float, mu: float, sigma: float):
        self.theta = theta  # 회귀 속도
        self.mu = mu        # 장기 평균
        self.sigma = sigma  # 변동성
        
        def drift(x, t):
            return self.theta * (self.mu - x)
        
        def diffusion(x, t):
            return self.sigma
            
        super().__init__(drift, diffusion, dimension=1)
    
    def analytical_solution(self, x0: float, t: np.ndarray) -> np.ndarray:
        """해석적 해"""
        variance = (self.sigma**2 / (2 * self.theta)) * (1 - np.exp(-2 * self.theta * t))
        mean = self.mu + (x0 - self.mu) * np.exp(-self.theta * t)
        return np.random.normal(mean, np.sqrt(variance))

class InformationGeometricSDE:
    """정보기하학적 확률적 미분방정식"""
    
    def __init__(self, parameter_sde: StochasticDifferentialEquation,
                 fisher_info_func: Callable):
        self.param_sde = parameter_sde
        self.fisher_info = fisher_info_func
    
    def natural_gradient_sde(self, loss_gradient: Callable, 
                           noise_scale: float = 0.1):
        """자연 그래디언트 SDE"""
        def drift(theta, t):
            G = self.fisher_info(theta)
            grad_L = loss_gradient(theta, t)
            try:
                return -np.linalg.solve(G, grad_L)
            except:
                return -np.linalg.pinv(G) @ grad_L
        
        def diffusion(theta, t):
            return noise_scale * np.eye(len(theta))
        
        return StochasticDifferentialEquation(drift, diffusion, 
                                            dimension=len(theta) if hasattr(theta, '__len__') else 1)

class MartingaleInformationTheory:
    """마팅게일 정보 이론"""
    
    @staticmethod
    def information_martingale(log_likelihood_func: Callable,
                             paths: np.ndarray, times: np.ndarray) -> np.ndarray:
        """정보 마팅게일 계산"""
        n_paths, n_times = paths.shape
        info_martingale = np.zeros((n_paths, n_times))
        
        for i in range(n_paths):
            for j in range(n_times):
                # 조건부 로그우도
                info_martingale[i, j] = log_likelihood_func(paths[i, :j+1], times[:j+1])
        
        return info_martingale
    
    @staticmethod
    def entropy_production_rate(probability_density: Callable,
                               score_function: Callable,
                               x: np.ndarray) -> float:
        """엔트로피 생성률 계산"""
        p = probability_density(x)
        score = score_function(x)
        return np.sum(score**2 * p)
    
    @staticmethod
    def quadratic_variation(martingale: np.ndarray, dt: float) -> np.ndarray:
        """마팅게일의 이차 변동"""
        diff = np.diff(martingale, axis=1)
        return np.cumsum(diff**2, axis=1) * dt

class StochasticVariationalInference:
    """확률적 변분 추론"""
    
    def __init__(self, log_likelihood: Callable, log_prior: Callable,
                 variational_family: str = 'normal'):
        self.log_likelihood = log_likelihood
        self.log_prior = log_prior
        self.var_family = variational_family
    
    def elbo(self, variational_params: np.ndarray, data: np.ndarray) -> float:
        """변분 하한 (ELBO) 계산"""
        if self.var_family == 'normal':
            mu, log_sigma = variational_params[0], variational_params[1]
            sigma = np.exp(log_sigma)
            
            # 몬테카를로 추정
            n_samples = 100
            samples = np.random.normal(mu, sigma, n_samples)
            
            likelihood_term = np.mean([self.log_likelihood(s, data) for s in samples])
            entropy_term = 0.5 * (1 + np.log(2 * np.pi) + 2 * log_sigma)
            prior_term = np.mean([self.log_prior(s) for s in samples])
            
            return likelihood_term + entropy_term + prior_term
    
    def stochastic_elbo_gradient(self, variational_params: np.ndarray,
                               data: np.ndarray, dt: float = 0.01) -> np.ndarray:
        """확률적 ELBO 그래디언트"""
        # 수치적 그래디언트
        grad = np.zeros_like(variational_params)
        h = 1e-6
        
        for i in range(len(variational_params)):
            params_plus = variational_params.copy()
            params_minus = variational_params.copy()
            params_plus[i] += h
            params_minus[i] -= h
            
            grad[i] = (self.elbo(params_plus, data) - 
                      self.elbo(params_minus, data)) / (2 * h)
        
        # 확률적 노이즈 추가
        noise = np.random.normal(0, np.sqrt(dt), len(grad))
        return grad + noise

class DiffusionModel:
    """확산 모델 (Score-based Generative Model)"""
    
    def __init__(self, beta_schedule: Callable):
        self.beta = beta_schedule
    
    def forward_process(self, x0: np.ndarray, t: float) -> Tuple[np.ndarray, float]:
        """전진 확산 과정"""
        # 간단한 가우시안 확산
        alpha_t = np.exp(-0.5 * t)
        sigma_t = np.sqrt(1 - alpha_t**2)
        
        noise = np.random.normal(0, 1, x0.shape)
        x_t = alpha_t * x0 + sigma_t * noise
        
        return x_t, sigma_t
    
    def score_function(self, x: np.ndarray, t: float, 
                      neural_network: Optional[Callable] = None) -> np.ndarray:
        """스코어 함수 (로그 확률밀도의 그래디언트)"""
        if neural_network is None:
            # 간단한 가우시안 근사
            return -x / (1 + t)
        else:
            return neural_network(x, t)
    
    def reverse_process(self, x_T: np.ndarray, time_steps: np.ndarray) -> np.ndarray:
        """역 확산 과정"""
        x = x_T.copy()
        dt = time_steps[1] - time_steps[0]
        
        for t in reversed(time_steps[1:]):
            score = self.score_function(x, t)
            noise = np.random.normal(0, 1, x.shape) if t > 0 else 0
            
            # 역 SDE
            x = x - 0.5 * self.beta(t) * x * dt + self.beta(t) * score * dt + np.sqrt(self.beta(t) * dt) * noise
        
        return x

def demonstrate_geometric_brownian_motion():
    """기하 브라운 운동의 정보기하학적 성질 시연"""
    print("=== 기하 브라운 운동과 정보기하학 ===")
    
    # 매개변수
    mu, sigma = 0.05, 0.2
    x0 = 100.0
    T = 1.0
    n_steps = 252
    n_paths = 1000
    
    # GBM 모델
    gbm = GeometricBrownianMotion(mu, sigma)
    
    # 시뮬레이션
    t, paths = gbm.euler_maruyama(x0, (0, T), n_steps, n_paths)
    
    # 결과 시각화
    plt.figure(figsize=(15, 10))
    
    # 경로들
    plt.subplot(2, 3, 1)
    for i in range(min(50, n_paths)):
        plt.plot(t, paths[i], alpha=0.3, color='blue')
    plt.plot(t, np.mean(paths, axis=0), 'r-', linewidth=2, label='평균')
    plt.xlabel('시간')
    plt.ylabel('가격')
    plt.title('기하 브라운 운동 경로들')
    plt.legend()
    plt.grid(True)
    
    # 최종 분포
    plt.subplot(2, 3, 2)
    final_values = paths[:, -1]
    plt.hist(final_values, bins=50, density=True, alpha=0.7, color='skyblue')
    
    # 이론적 분포
    x_theory = np.linspace(np.min(final_values), np.max(final_values), 100)
    mean_theory = x0 * np.exp((mu - 0.5*sigma**2) * T)
    var_theory = x0**2 * np.exp(2*mu*T) * (np.exp(sigma**2*T) - 1)
    
    # 로그 정규분포
    s = np.sqrt(np.log(1 + var_theory/mean_theory**2))
    scale = mean_theory / np.sqrt(1 + var_theory/mean_theory**2)
    pdf_theory = stats.lognorm.pdf(x_theory, s, scale=scale)
    plt.plot(x_theory, pdf_theory, 'r-', linewidth=2, label='이론적 분포')
    plt.xlabel('최종 가격')
    plt.ylabel('확률밀도')
    plt.title('t=T에서의 분포')
    plt.legend()
    plt.grid(True)
    
    # 로그 수익률
    plt.subplot(2, 3, 3)
    log_returns = np.diff(np.log(paths), axis=1)
    all_returns = log_returns.flatten()
    plt.hist(all_returns, bins=50, density=True, alpha=0.7, color='lightgreen')
    
    # 이론적 정규분포
    theoretical_mean = (mu - 0.5*sigma**2) * (T/n_steps)
    theoretical_std = sigma * np.sqrt(T/n_steps)
    x_norm = np.linspace(np.min(all_returns), np.max(all_returns), 100)
    pdf_norm = stats.norm.pdf(x_norm, theoretical_mean, theoretical_std)
    plt.plot(x_norm, pdf_norm, 'r-', linewidth=2, label='이론적 분포')
    plt.xlabel('로그 수익률')
    plt.ylabel('확률밀도')
    plt.title('로그 수익률 분포')
    plt.legend()
    plt.grid(True)
    
    # 피셔 정보 진화
    plt.subplot(2, 3, 4)
    # GBM의 피셔 정보는 매개변수에 대해 계산
    # 간단화를 위해 변동성 추정의 피셔 정보만 계산
    fisher_info_sigma = []
    for i in range(1, len(t)):
        returns = np.diff(np.log(paths[:, :i+1]), axis=1)
        if returns.size > 0:
            sample_var = np.var(returns.flatten())
            # 피셔 정보: 2/σ²
            fisher_info_sigma.append(2 / sample_var if sample_var > 0 else 0)
        else:
            fisher_info_sigma.append(0)
    
    plt.plot(t[1:], fisher_info_sigma, 'b-', linewidth=2)
    plt.xlabel('시간')
    plt.ylabel('피셔 정보')
    plt.title('변동성에 대한 피셔 정보')
    plt.grid(True)
    
    # 정보 축적
    plt.subplot(2, 3, 5)
    cumulative_info = np.cumsum(fisher_info_sigma) * (T/n_steps)
    plt.plot(t[1:], cumulative_info, 'g-', linewidth=2)
    plt.xlabel('시간')
    plt.ylabel('누적 정보')
    plt.title('정보 축적')
    plt.grid(True)
    
    # 불확실성 진화
    plt.subplot(2, 3, 6)
    uncertainty = 1 / np.sqrt(np.array(fisher_info_sigma) + 1e-10)
    plt.plot(t[1:], uncertainty, 'purple', linewidth=2)
    plt.xlabel('시간')
    plt.ylabel('불확실성 (1/√Fisher)')
    plt.title('매개변수 불확실성')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

def demonstrate_ornstein_uhlenbeck():
    """오른스타인-울렌벡 과정과 정보 이론"""
    print("\n=== 오른스타인-울렌벡 과정과 정보 이론 ===")
    
    # 매개변수
    theta, mu, sigma = 2.0, 1.0, 0.3
    x0 = 0.5
    T = 2.0
    n_steps = 200
    n_paths = 500
    
    # OU 과정
    ou = OrnsteinUhlenbeckProcess(theta, mu, sigma)
    
    # 시뮬레이션
    t, paths = ou.euler_maruyama(x0, (0, T), n_steps, n_paths)
    
    plt.figure(figsize=(12, 8))
    
    # 경로들
    plt.subplot(2, 3, 1)
    for i in range(min(20, n_paths)):
        plt.plot(t, paths[i], alpha=0.5)
    plt.axhline(y=mu, color='red', linestyle='--', label=f'장기 평균 = {mu}')
    plt.xlabel('시간')
    plt.ylabel('값')
    plt.title('OU 과정 경로들')
    plt.legend()
    plt.grid(True)
    
    # 정상분포로의 수렴
    plt.subplot(2, 3, 2)
    times_to_plot = [0.1, 0.5, 1.0, 2.0]
    colors = ['blue', 'green', 'orange', 'red']
    
    for time_idx, color in zip(times_to_plot, colors):
        idx = int(time_idx * n_steps / T)
        if idx < paths.shape[1]:
            values_at_t = paths[:, idx]
            plt.hist(values_at_t, bins=30, alpha=0.6, density=True, 
                    color=color, label=f't={time_idx}')
    
    # 정상분포
    stationary_var = sigma**2 / (2 * theta)
    x_stat = np.linspace(mu - 3*np.sqrt(stationary_var), 
                        mu + 3*np.sqrt(stationary_var), 100)
    pdf_stat = stats.norm.pdf(x_stat, mu, np.sqrt(stationary_var))
    plt.plot(x_stat, pdf_stat, 'k-', linewidth=2, label='정상분포')
    
    plt.xlabel('값')
    plt.ylabel('확률밀도')
    plt.title('시간에 따른 분포 진화')
    plt.legend()
    plt.grid(True)
    
    # 자기상관함수
    plt.subplot(2, 3, 3)
    max_lag = 50
    autocorr_empirical = []
    autocorr_theoretical = []
    
    for lag in range(max_lag):
        if lag == 0:
            corr = 1.0
        else:
            # 경험적 자기상관
            correlations = []
            for path in paths:
                if len(path) > lag:
                    corr_emp = np.corrcoef(path[:-lag], path[lag:])[0, 1]
                    if not np.isnan(corr_emp):
                        correlations.append(corr_emp)
            corr = np.mean(correlations) if correlations else 0
        
        autocorr_empirical.append(corr)
        
        # 이론적 자기상관
        autocorr_theoretical.append(np.exp(-theta * lag * T / n_steps))
    
    lags = np.arange(max_lag) * T / n_steps
    plt.plot(lags, autocorr_empirical, 'b-', label='경험적')
    plt.plot(lags, autocorr_theoretical, 'r--', label='이론적')
    plt.xlabel('지연 시간')
    plt.ylabel('자기상관')
    plt.title('자기상관함수')
    plt.legend()
    plt.grid(True)
    
    # 정보 측도
    plt.subplot(2, 3, 4)
    # 조건부 엔트로피의 진화
    conditional_entropy = []
    for i in range(1, len(t)):
        # 현재 시점에서의 조건부 분산
        conditional_var = stationary_var * (1 - np.exp(-2*theta*(T-t[i])))
        if conditional_var > 0:
            # 가우시안의 차등 엔트로피
            entropy = 0.5 * np.log(2*np.pi*np.e*conditional_var)
            conditional_entropy.append(entropy)
        else:
            conditional_entropy.append(0)
    
    plt.plot(t[1:], conditional_entropy, 'purple', linewidth=2)
    plt.xlabel('시간')
    plt.ylabel('조건부 엔트로피')
    plt.title('미래 불확실성')
    plt.grid(True)
    
    # 정보 흐름
    plt.subplot(2, 3, 5)
    # 정보 흐름 = -d(엔트로피)/dt
    if len(conditional_entropy) > 1:
        info_flow = -np.diff(conditional_entropy) / (t[2] - t[1])
        plt.plot(t[2:], info_flow, 'green', linewidth=2)
    plt.xlabel('시간')
    plt.ylabel('정보 흐름')
    plt.title('정보 흐름률')
    plt.grid(True)
    
    # 평균 회귀 강도
    plt.subplot(2, 3, 6)
    mean_reversion = np.abs(paths - mu)
    mean_distance = np.mean(mean_reversion, axis=0)
    plt.plot(t, mean_distance, 'orange', linewidth=2)
    plt.axhline(y=np.sqrt(stationary_var), color='red', linestyle='--', 
               label='정상상태 표준편차')
    plt.xlabel('시간')
    plt.ylabel('평균으로부터의 거리')
    plt.title('평균 회귀')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

def demonstrate_stochastic_variational_inference():
    """확률적 변분 추론 시연"""
    print("\n=== 확률적 변분 추론 ===")
    
    # 간단한 베이즈 선형회귀 문제
    np.random.seed(42)
    n_data = 50
    true_w = 2.0
    true_sigma = 0.5
    
    # 데이터 생성
    x_data = np.linspace(-2, 2, n_data)
    y_data = true_w * x_data + np.random.normal(0, true_sigma, n_data)
    
    # 우도와 사전분포 정의
    def log_likelihood(w, data):
        x, y = data
        pred = w * x
        return -0.5 * np.sum((y - pred)**2) / (true_sigma**2)
    
    def log_prior(w):
        # 정규분포 사전분포 N(0, 1)
        return -0.5 * w**2
    
    # 변분 추론 설정
    svi = StochasticVariationalInference(log_likelihood, log_prior)
    
    # 초기 변분 매개변수
    initial_params = np.array([0.0, 0.0])  # [mu, log_sigma]
    
    # 확률적 최적화
    n_iterations = 1000
    dt = 0.01
    learning_rate = 0.1
    
    params_history = [initial_params.copy()]
    elbo_history = []
    current_params = initial_params.copy()
    
    for i in range(n_iterations):
        # ELBO 계산
        elbo_val = svi.elbo(current_params, (x_data, y_data))
        elbo_history.append(elbo_val)
        
        # 확률적 그래디언트
        grad = svi.stochastic_elbo_gradient(current_params, (x_data, y_data), dt)
        
        # 매개변수 업데이트
        current_params += learning_rate * grad
        params_history.append(current_params.copy())
        
        if i % 100 == 0:
            print(f"Iteration {i}, ELBO: {elbo_val:.4f}, μ: {current_params[0]:.4f}")
    
    params_history = np.array(params_history)
    
    # 결과 시각화
    plt.figure(figsize=(15, 10))
    
    # 데이터와 회귀선
    plt.subplot(2, 3, 1)
    plt.scatter(x_data, y_data, alpha=0.6, color='blue', label='데이터')
    
    # 진짜 회귀선
    plt.plot(x_data, true_w * x_data, 'r-', linewidth=2, label=f'실제 (w={true_w})')
    
    # 추정된 회귀선
    final_mu = params_history[-1, 0]
    final_sigma = np.exp(params_history[-1, 1])
    plt.plot(x_data, final_mu * x_data, 'g--', linewidth=2, 
            label=f'추정 (w={final_mu:.2f}±{final_sigma:.2f})')
    
    # 불확실성 밴드
    pred_mean = final_mu * x_data
    pred_std = final_sigma * np.abs(x_data)
    plt.fill_between(x_data, pred_mean - pred_std, pred_mean + pred_std, 
                    alpha=0.3, color='green')
    
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('베이즈 선형회귀')
    plt.legend()
    plt.grid(True)
    
    # ELBO 진화
    plt.subplot(2, 3, 2)
    plt.plot(elbo_history, 'blue', linewidth=2)
    plt.xlabel('반복횟수')
    plt.ylabel('ELBO')
    plt.title('변분 하한의 진화')
    plt.grid(True)
    
    # 매개변수 궤적
    plt.subplot(2, 3, 3)
    plt.plot(params_history[:, 0], 'red', linewidth=2, label='μ (평균)')
    plt.plot(np.exp(params_history[:, 1]), 'blue', linewidth=2, label='σ (표준편차)')
    plt.axhline(y=true_w, color='red', linestyle='--', alpha=0.7, label='실제 w')
    plt.xlabel('반복횟수')
    plt.ylabel('매개변수 값')
    plt.title('변분 매개변수 진화')
    plt.legend()
    plt.grid(True)
    
    # 매개변수 공간에서의 궤적
    plt.subplot(2, 3, 4)
    plt.plot(params_history[:, 0], params_history[:, 1], 'purple', alpha=0.7)
    plt.scatter(params_history[0, 0], params_history[0, 1], color='green', 
               s=100, label='시작점', zorder=5)
    plt.scatter(params_history[-1, 0], params_history[-1, 1], color='red', 
               s=100, label='끝점', zorder=5)
    plt.xlabel('μ')
    plt.ylabel('log σ')
    plt.title('매개변수 공간에서의 궤적')
    plt.legend()
    plt.grid(True)
    
    # 사후분포
    plt.subplot(2, 3, 5)
    final_mu, final_log_sigma = params_history[-1]
    final_sigma = np.exp(final_log_sigma)
    
    w_samples = np.random.normal(final_mu, final_sigma, 1000)
    plt.hist(w_samples, bins=50, density=True, alpha=0.7, color='skyblue',
            label='변분 사후분포')
    
    # 해석적 사후분포 (정규-정규 켤레)
    precision_prior = 1.0  # 사전분포 정밀도
    precision_likelihood = n_data / (true_sigma**2)
    posterior_precision = precision_prior + precision_likelihood
    posterior_mean = (precision_likelihood * np.sum(x_data * y_data) / np.sum(x_data**2)) / posterior_precision
    posterior_var = 1.0 / posterior_precision
    
    w_analytical = np.linspace(final_mu - 3*final_sigma, final_mu + 3*final_sigma, 100)
    pdf_analytical = stats.norm.pdf(w_analytical, posterior_mean, np.sqrt(posterior_var))
    plt.plot(w_analytical, pdf_analytical, 'r-', linewidth=2, label='해석적 사후분포')
    
    plt.axvline(x=true_w, color='green', linestyle='--', label='실제 값')
    plt.xlabel('w')
    plt.ylabel('확률밀도')
    plt.title('사후분포 비교')
    plt.legend()
    plt.grid(True)
    
    # 예측 불확실성
    plt.subplot(2, 3, 6)
    x_test = np.linspace(-3, 3, 100)
    predictions = []
    
    # 여러 샘플로부터 예측
    for _ in range(100):
        w_sample = np.random.normal(final_mu, final_sigma)
        pred = w_sample * x_test
        predictions.append(pred)
    
    predictions = np.array(predictions)
    pred_mean = np.mean(predictions, axis=0)
    pred_std = np.std(predictions, axis=0)
    
    plt.plot(x_test, pred_mean, 'blue', linewidth=2, label='예측 평균')
    plt.fill_between(x_test, pred_mean - pred_std, pred_mean + pred_std,
                    alpha=0.3, color='blue', label='예측 불확실성')
    plt.plot(x_test, true_w * x_test, 'r--', linewidth=2, label='실제 함수')
    plt.scatter(x_data, y_data, alpha=0.6, color='gray', s=20)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('예측 불확실성')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

def demonstrate_diffusion_model():
    """확산 모델의 정보기하학"""
    print("\n=== 확산 모델의 정보기하학 ===")
    
    # 간단한 1D 확산 모델
    def beta_schedule(t):
        return 0.1 + 0.9 * t
    
    diffusion = DiffusionModel(beta_schedule)
    
    # 초기 데이터 (간단한 2모드 분포)
    n_samples = 1000
    mode1 = np.random.normal(-2, 0.5, n_samples // 2)
    mode2 = np.random.normal(2, 0.5, n_samples // 2)
    x0 = np.concatenate([mode1, mode2])
    
    # 시간 스케줄
    time_steps = np.linspace(0, 1, 11)
    
    plt.figure(figsize=(15, 10))
    
    # 전진 과정 시각화
    for i, t in enumerate(time_steps):
        plt.subplot(3, 4, i + 1)
        
        if t == 0:
            x_t = x0
            sigma_t = 0
        else:
            x_t, sigma_t = diffusion.forward_process(x0, t)
        
        plt.hist(x_t, bins=50, density=True, alpha=0.7, color='skyblue')
        plt.title(f't = {t:.1f}, σ = {sigma_t:.2f}')
        plt.xlim(-6, 6)
        plt.ylim(0, 0.8)
        
        if i == 0:
            plt.ylabel('확률밀도')
        if i >= 8:
            plt.xlabel('x')
    
    # 마지막 플롯: 역 과정
    plt.subplot(3, 4, 12)
    
    # 가우시안 노이즈에서 시작
    x_T = np.random.normal(0, 1, n_samples)
    x_reconstructed = diffusion.reverse_process(x_T, time_steps)
    
    plt.hist(x_reconstructed, bins=50, density=True, alpha=0.7, color='lightcoral')
    plt.hist(x0, bins=50, density=True, alpha=0.5, color='skyblue', label='원본')
    plt.title('역 과정 결과')
    plt.xlabel('x')
    plt.ylabel('확률밀도')
    plt.legend()
    plt.xlim(-6, 6)
    
    plt.tight_layout()
    plt.show()
    
    # 스코어 함수 시각화
    plt.figure(figsize=(12, 8))
    
    x_grid = np.linspace(-6, 6, 100)
    
    for i, t in enumerate([0.1, 0.3, 0.5, 0.7, 0.9]):
        plt.subplot(2, 3, i + 1)
        
        scores = [diffusion.score_function(np.array([x]), t)[0] for x in x_grid]
        plt.plot(x_grid, scores, 'blue', linewidth=2)
        plt.title(f'Score Function at t = {t}')
        plt.xlabel('x')
        plt.ylabel('score')
        plt.grid(True)
    
    # 전체 그림
    plt.subplot(2, 3, 6)
    for t in [0.1, 0.3, 0.5, 0.7, 0.9]:
        scores = [diffusion.score_function(np.array([x]), t)[0] for x in x_grid]
        plt.plot(x_grid, scores, alpha=0.7, label=f't={t}')
    plt.title('Score Functions at Different Times')
    plt.xlabel('x')
    plt.ylabel('score')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

def main():
    """메인 실행 함수"""
    print("Day 79: 확산 기하학과 마팅게일 정보 이론")
    print("=" * 50)
    
    # 기하 브라운 운동
    demonstrate_geometric_brownian_motion()
    
    # 오른스타인-울렌벡 과정
    demonstrate_ornstein_uhlenbeck()
    
    # 확률적 변분 추론
    demonstrate_stochastic_variational_inference()
    
    # 확산 모델
    demonstrate_diffusion_model()
    
    print("\n확산 기하학과 마팅게일 정보 이론 학습 완료!")
    print("확률적 과정의 정보기하학적 구조를 이해했습니다.")

if __name__ == "__main__":
    main()