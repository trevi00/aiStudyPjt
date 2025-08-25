"""
Day 77: 베이즈 추론의 고급 주제와 미래 (Advanced Topics and Future of Bayesian Inference)

이 파일은 베이즈 추론의 고급 주제들을 Python으로 구현합니다.
주요 내용:
1. 근사 베이즈 계산 (ABC)
2. 베이즈 모델 평균
3. 온라인 베이즈 학습
4. 확장 가능한 베이즈 방법
5. 미래 기술 데모
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.special import logsumexp
from scipy.optimize import minimize
from sklearn.datasets import make_regression, load_boston
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class ApproximateBayesianComputation:
    """근사 베이즈 계산 (ABC) 구현"""
    
    def __init__(self, simulator, summary_stats, distance_func, prior_sampler):
        self.simulator = simulator
        self.summary_stats = summary_stats
        self.distance_func = distance_func
        self.prior_sampler = prior_sampler
        
    def basic_abc(self, observed_data, n_samples=10000, epsilon=1.0):
        """기본 ABC (거부 샘플링)"""
        observed_summary = self.summary_stats(observed_data)
        
        accepted_params = []
        n_accepted = 0
        n_trials = 0
        
        while n_accepted < n_samples and n_trials < n_samples * 1000:
            # 사전분포에서 매개변수 샘플링
            theta = self.prior_sampler()
            
            # 시뮬레이션
            sim_data = self.simulator(theta)
            sim_summary = self.summary_stats(sim_data)
            
            # 거리 계산
            distance = self.distance_func(observed_summary, sim_summary)
            
            # 수용/거부
            if distance <= epsilon:
                accepted_params.append(theta)
                n_accepted += 1
            
            n_trials += 1
        
        acceptance_rate = n_accepted / n_trials
        return np.array(accepted_params), acceptance_rate
    
    def abc_mcmc(self, observed_data, n_samples=5000, epsilon=1.0, proposal_std=0.1):
        """ABC-MCMC"""
        observed_summary = self.summary_stats(observed_data)
        
        # 초기값
        current_theta = self.prior_sampler()
        current_sim = self.simulator(current_theta)
        current_distance = self.distance_func(observed_summary, self.summary_stats(current_sim))
        
        samples = []
        accepted = 0
        
        for i in range(n_samples):
            # 제안
            proposal_theta = current_theta + proposal_std * np.random.normal(size=len(current_theta))
            
            # 시뮬레이션
            proposal_sim = self.simulator(proposal_theta)
            proposal_distance = self.distance_func(observed_summary, self.summary_stats(proposal_sim))
            
            # 수용 확률 (거리 조건 + 사전분포 비율)
            if proposal_distance <= epsilon:
                prior_ratio = self._prior_ratio(proposal_theta, current_theta)
                acceptance_prob = min(1.0, prior_ratio)
                
                if np.random.random() < acceptance_prob:
                    current_theta = proposal_theta
                    current_distance = proposal_distance
                    accepted += 1
            
            samples.append(current_theta.copy())
        
        acceptance_rate = accepted / n_samples
        return np.array(samples), acceptance_rate
    
    def abc_smc(self, observed_data, n_particles=1000, n_iterations=10):
        """ABC-SMC (Sequential Monte Carlo)"""
        observed_summary = self.summary_stats(observed_data)
        
        # 초기 임계값들 (감소하는 수열)
        epsilons = np.logspace(1, -1, n_iterations)
        
        particles = []
        weights = []
        
        for t, epsilon in enumerate(epsilons):
            if t == 0:
                # 첫 번째 반복: 기본 ABC
                particles_t, _ = self.basic_abc(observed_data, n_particles, epsilon)
                weights_t = np.ones(len(particles_t)) / len(particles_t)
            else:
                # 재샘플링과 이동
                particles_t = []
                weights_t = []
                
                # 이전 단계에서 재샘플링
                indices = np.random.choice(len(particles), n_particles, p=weights)
                
                for idx in indices:
                    # 이동 (가우시안 커널)
                    particle = particles[idx] + 0.1 * epsilon * np.random.normal(size=len(particles[idx]))
                    
                    # 시뮬레이션과 검증
                    sim_data = self.simulator(particle)
                    distance = self.distance_func(observed_summary, self.summary_stats(sim_data))
                    
                    if distance <= epsilon:
                        particles_t.append(particle)
                        weights_t.append(1.0)  # 균등 가중치
                
                particles_t = np.array(particles_t)
                weights_t = np.array(weights_t)
                weights_t /= np.sum(weights_t)
            
            particles = particles_t
            weights = weights_t
            
            print(f"Iteration {t+1}/{n_iterations}, ε={epsilon:.3f}, "
                  f"Particles: {len(particles)}")
        
        return particles, weights
    
    def _prior_ratio(self, theta_new, theta_old):
        """사전분포 비율 (uniform prior 가정)"""
        return 1.0

class BayesianModelAveraging:
    """베이즈 모델 평균"""
    
    def __init__(self, models, model_names=None):
        self.models = models
        self.model_names = model_names or [f"Model_{i}" for i in range(len(models))]
        self.model_weights = None
        self.fitted_models = []
    
    def fit(self, X_train, y_train, method='bic'):
        """모델들을 훈련하고 가중치 계산"""
        self.fitted_models = []
        log_likelihoods = []
        n_params = []
        
        for model in self.models:
            # 모델 훈련
            fitted_model = model.fit(X_train, y_train)
            self.fitted_models.append(fitted_model)
            
            # 예측
            y_pred = fitted_model.predict(X_train)
            
            # 로그 우도 (가우시안 가정)
            mse = mean_squared_error(y_train, y_pred)
            log_likelihood = -0.5 * len(y_train) * (np.log(2 * np.pi * mse) + 1)
            log_likelihoods.append(log_likelihood)
            
            # 매개변수 수 추정
            if hasattr(fitted_model, 'coef_'):
                n_param = len(fitted_model.coef_) + 1  # +1 for intercept
            else:
                n_param = 10  # 기본값 (랜덤 포레스트 등)
            n_params.append(n_param)
        
        log_likelihoods = np.array(log_likelihoods)
        n_params = np.array(n_params)
        
        # 모델 가중치 계산
        if method == 'bic':
            bic_scores = -2 * log_likelihoods + n_params * np.log(len(y_train))
            self.model_weights = np.exp(-0.5 * (bic_scores - np.min(bic_scores)))
        elif method == 'aic':
            aic_scores = -2 * log_likelihoods + 2 * n_params
            self.model_weights = np.exp(-0.5 * (aic_scores - np.min(aic_scores)))
        elif method == 'uniform':
            self.model_weights = np.ones(len(self.models))
        
        # 정규화
        self.model_weights /= np.sum(self.model_weights)
        
        return self
    
    def predict(self, X_test):
        """가중 평균 예측"""
        predictions = []
        
        for model in self.fitted_models:
            pred = model.predict(X_test)
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        # 가중 평균
        weighted_pred = np.average(predictions, axis=0, weights=self.model_weights)
        
        return weighted_pred, predictions
    
    def get_model_weights(self):
        """모델 가중치 반환"""
        return dict(zip(self.model_names, self.model_weights))

class OnlineBayesianLearning:
    """온라인 베이즈 학습"""
    
    def __init__(self, input_dim, prior_mean=None, prior_cov=None, noise_var=1.0):
        self.input_dim = input_dim
        self.noise_var = noise_var
        
        # 사전분포 설정
        if prior_mean is None:
            self.prior_mean = np.zeros(input_dim)
        else:
            self.prior_mean = prior_mean
        
        if prior_cov is None:
            self.prior_cov = np.eye(input_dim)
        else:
            self.prior_cov = prior_cov
        
        # 현재 사후분포 (초기에는 사전분포)
        self.posterior_mean = self.prior_mean.copy()
        self.posterior_cov = self.prior_cov.copy()
        
        # 학습 이력
        self.history = {'mean': [self.posterior_mean.copy()], 
                       'cov': [self.posterior_cov.copy()]}
    
    def update(self, x, y):
        """단일 관측으로 사후분포 업데이트"""
        x = np.array(x).reshape(-1, 1)
        
        # 예측 분산
        pred_var = x.T @ self.posterior_cov @ x + self.noise_var
        
        # 칼만 게인
        K = self.posterior_cov @ x / pred_var[0, 0]
        
        # 예측 오차
        pred_mean = x.T @ self.posterior_mean
        error = y - pred_mean[0]
        
        # 사후분포 업데이트
        self.posterior_mean = self.posterior_mean + K.flatten() * error
        self.posterior_cov = self.posterior_cov - np.outer(K, K) * pred_var[0, 0]
        
        # 이력 저장
        self.history['mean'].append(self.posterior_mean.copy())
        self.history['cov'].append(self.posterior_cov.copy())
    
    def batch_update(self, X, y):
        """배치 업데이트"""
        for xi, yi in zip(X, y):
            self.update(xi, yi)
    
    def predict(self, X_test):
        """예측 (평균과 분산)"""
        X_test = np.array(X_test)
        if X_test.ndim == 1:
            X_test = X_test.reshape(1, -1)
        
        # 예측 평균
        pred_mean = X_test @ self.posterior_mean
        
        # 예측 분산
        pred_var = []
        for x in X_test:
            var = x.T @ self.posterior_cov @ x + self.noise_var
            pred_var.append(var)
        
        pred_var = np.array(pred_var)
        
        return pred_mean, pred_var
    
    def reset(self):
        """사전분포로 리셋"""
        self.posterior_mean = self.prior_mean.copy()
        self.posterior_cov = self.prior_cov.copy()
        self.history = {'mean': [self.posterior_mean.copy()], 
                       'cov': [self.posterior_cov.copy()]}

class DistributedBayesianInference:
    """분산 베이즈 추론 (단순화된 버전)"""
    
    def __init__(self, n_workers=4):
        self.n_workers = n_workers
        self.worker_results = []
    
    def parallel_mcmc(self, target_log_prob, n_samples=1000, n_chains=None):
        """병렬 MCMC (독립적 체인들)"""
        if n_chains is None:
            n_chains = self.n_workers
        
        # 각 체인을 독립적으로 실행 (시뮬레이션)
        all_samples = []
        
        for chain in range(n_chains):
            # 다른 시드와 초기값으로 체인 실행
            np.random.seed(42 + chain)
            samples = self._simple_mcmc(target_log_prob, n_samples, 
                                      initial_state=np.random.normal(0, 1))
            all_samples.append(samples)
        
        return all_samples
    
    def consensus_monte_carlo(self, data_partitions, likelihood_func, prior_func):
        """합의 몬테카르로"""
        worker_posteriors = []
        
        # 각 워커에서 부분 데이터로 추론
        for partition in data_partitions:
            def partial_log_prob(theta):
                return likelihood_func(theta, partition) + prior_func(theta) / len(data_partitions)
            
            samples = self._simple_mcmc(partial_log_prob, 1000)
            worker_posteriors.append(samples)
        
        # 가우시안 근사로 결합
        means = [np.mean(samples) for samples in worker_posteriors]
        vars = [np.var(samples) for samples in worker_posteriors]
        
        # 정밀도 가중 평균
        precisions = [1/var for var in vars]
        combined_precision = sum(precisions)
        combined_mean = sum(mean * prec for mean, prec in zip(means, precisions)) / combined_precision
        combined_var = 1 / combined_precision
        
        return combined_mean, combined_var, worker_posteriors
    
    def _simple_mcmc(self, log_prob_func, n_samples, initial_state=0.0, step_size=0.5):
        """단순한 메트로폴리스 알고리즘"""
        samples = []
        current_state = initial_state
        current_log_prob = log_prob_func(current_state)
        
        accepted = 0
        
        for i in range(n_samples):
            # 제안
            proposal = current_state + step_size * np.random.normal()
            proposal_log_prob = log_prob_func(proposal)
            
            # 수용 확률
            log_alpha = min(0, proposal_log_prob - current_log_prob)
            
            if np.log(np.random.random()) < log_alpha:
                current_state = proposal
                current_log_prob = proposal_log_prob
                accepted += 1
            
            samples.append(current_state)
        
        return np.array(samples)

# 데모 및 시각화 함수들
def demonstrate_abc():
    """근사 베이즈 계산 데모"""
    print("=== 근사 베이즈 계산 (ABC) 데모 ===")
    
    # 간단한 예제: 정규분포의 평균 추정
    true_mu = 2.5
    true_sigma = 1.0
    n_obs = 50
    
    # 관측 데이터 생성
    np.random.seed(42)
    observed_data = np.random.normal(true_mu, true_sigma, n_obs)
    
    # ABC 설정
    def simulator(params):
        mu = params[0]
        return np.random.normal(mu, true_sigma, n_obs)  # sigma는 알려진 것으로 가정
    
    def summary_stats(data):
        return np.array([np.mean(data), np.std(data)])
    
    def distance_func(s1, s2):
        return np.sqrt(np.sum((s1 - s2)**2))
    
    def prior_sampler():
        return np.array([np.random.uniform(-5, 10)])  # mu의 사전분포
    
    # ABC 실행
    abc = ApproximateBayesianComputation(simulator, summary_stats, distance_func, prior_sampler)
    
    # 다양한 epsilon 값으로 기본 ABC
    epsilons = [2.0, 1.0, 0.5, 0.2]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, epsilon in enumerate(epsilons):
        print(f"\nEpsilon = {epsilon}")
        
        # ABC 실행
        samples, acceptance_rate = abc.basic_abc(observed_data, n_samples=2000, epsilon=epsilon)
        
        print(f"수용률: {acceptance_rate:.3f}")
        print(f"샘플 수: {len(samples)}")
        
        if len(samples) > 0:
            mu_samples = samples[:, 0]
            
            # 사후분포 플롯
            axes[i].hist(mu_samples, bins=30, alpha=0.7, density=True, 
                        label=f'ABC (ε={epsilon})')
            axes[i].axvline(true_mu, color='red', linestyle='--', 
                           label=f'True μ = {true_mu}')
            axes[i].axvline(np.mean(observed_data), color='green', linestyle='--', 
                           label=f'Sample mean = {np.mean(observed_data):.2f}')
            
            # 해석적 사후분포 (참조용)
            mu_posterior_mean = (np.mean(observed_data) * n_obs + 0) / (n_obs + 0)  # 약정보 사전분포
            mu_posterior_std = true_sigma / np.sqrt(n_obs)
            x_range = np.linspace(mu_posterior_mean - 3*mu_posterior_std, 
                                 mu_posterior_mean + 3*mu_posterior_std, 100)
            axes[i].plot(x_range, stats.norm.pdf(x_range, mu_posterior_mean, mu_posterior_std),
                        'k-', label='True Posterior', linewidth=2)
            
            axes[i].set_title(f'ABC with ε = {epsilon}\nAcceptance: {acceptance_rate:.3f}')
            axes[i].set_xlabel('μ')
            axes[i].set_ylabel('Density')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
            
            # 추정값 출력
            posterior_mean = np.mean(mu_samples)
            posterior_std = np.std(mu_samples)
            print(f"사후 평균: {posterior_mean:.3f} ± {posterior_std:.3f}")
    
    plt.tight_layout()
    plt.show()
    
    # ABC-MCMC 비교
    print("\n=== ABC-MCMC 비교 ===")
    
    mcmc_samples, mcmc_acceptance = abc.abc_mcmc(observed_data, n_samples=5000, 
                                                epsilon=0.5, proposal_std=0.2)
    
    plt.figure(figsize=(15, 5))
    
    # 추적 플롯
    plt.subplot(1, 3, 1)
    plt.plot(mcmc_samples[:1000, 0])
    plt.title('MCMC Trace')
    plt.xlabel('Iteration')
    plt.ylabel('μ')
    plt.grid(True, alpha=0.3)
    
    # 사후분포 비교
    plt.subplot(1, 3, 2)
    plt.hist(mcmc_samples[1000:, 0], bins=50, alpha=0.7, density=True, 
            label='ABC-MCMC')
    plt.axvline(true_mu, color='red', linestyle='--', label='True μ')
    plt.xlabel('μ')
    plt.ylabel('Density')
    plt.title('ABC-MCMC Posterior')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 자기상관
    plt.subplot(1, 3, 3)
    lags = range(0, 100)
    autocorr = [np.corrcoef(mcmc_samples[1000:-lag, 0], mcmc_samples[1000+lag:, 0])[0,1] 
               if lag > 0 else 1.0 for lag in lags]
    plt.plot(lags, autocorr)
    plt.axhline(0, color='red', linestyle='--', alpha=0.5)
    plt.title('Autocorrelation')
    plt.xlabel('Lag')
    plt.ylabel('Correlation')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"ABC-MCMC 수용률: {mcmc_acceptance:.3f}")

def demonstrate_model_averaging():
    """베이즈 모델 평균 데모"""
    print("\n=== 베이즈 모델 평균 데모 ===")
    
    # 회귀 데이터 생성
    np.random.seed(42)
    X, y = make_regression(n_samples=200, n_features=10, noise=0.1, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    # 데이터 표준화
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()
    
    # 다양한 모델들
    models = [
        LinearRegression(),
        Ridge(alpha=0.1),
        Ridge(alpha=1.0),
        Ridge(alpha=10.0),
        Lasso(alpha=0.1),
        Lasso(alpha=1.0),
        RandomForestRegressor(n_estimators=50, random_state=42)
    ]
    
    model_names = ['Linear', 'Ridge_0.1', 'Ridge_1.0', 'Ridge_10.0', 
                   'Lasso_0.1', 'Lasso_1.0', 'RandomForest']
    
    # 베이즈 모델 평균
    bma = BayesianModelAveraging(models, model_names)
    bma.fit(X_train_scaled, y_train_scaled, method='bic')
    
    # 예측
    bma_pred, individual_preds = bma.predict(X_test_scaled)
    
    # 개별 모델 성능 평가
    individual_mse = []
    for i, pred in enumerate(individual_preds):
        mse = mean_squared_error(y_test_scaled, pred)
        individual_mse.append(mse)
        print(f"{model_names[i]}: MSE = {mse:.4f}")
    
    # BMA 성능
    bma_mse = mean_squared_error(y_test_scaled, bma_pred)
    print(f"\nBayesian Model Average: MSE = {bma_mse:.4f}")
    
    # 결과 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 모델 가중치
    weights = bma.get_model_weights()
    axes[0, 0].bar(range(len(weights)), list(weights.values()))
    axes[0, 0].set_xticks(range(len(weights)))
    axes[0, 0].set_xticklabels(list(weights.keys()), rotation=45)
    axes[0, 0].set_title('Model Weights (BIC-based)')
    axes[0, 0].set_ylabel('Weight')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 예측 vs 실제값
    axes[0, 1].scatter(y_test_scaled, bma_pred, alpha=0.6, label='BMA')
    axes[0, 1].plot([y_test_scaled.min(), y_test_scaled.max()], 
                   [y_test_scaled.min(), y_test_scaled.max()], 'r--', label='Perfect')
    axes[0, 1].set_xlabel('True Values')
    axes[0, 1].set_ylabel('Predicted Values')
    axes[0, 1].set_title(f'BMA Predictions (MSE: {bma_mse:.4f})')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. MSE 비교
    all_mse = individual_mse + [bma_mse]
    all_names = model_names + ['BMA']
    colors = ['blue'] * len(model_names) + ['red']
    
    bars = axes[1, 0].bar(range(len(all_mse)), all_mse, color=colors, alpha=0.7)
    axes[1, 0].set_xticks(range(len(all_mse)))
    axes[1, 0].set_xticklabels(all_names, rotation=45)
    axes[1, 0].set_title('Model Performance Comparison')
    axes[1, 0].set_ylabel('MSE')
    axes[1, 0].grid(True, alpha=0.3)
    
    # BMA가 최고인지 강조
    best_idx = np.argmin(all_mse)
    bars[best_idx].set_color('green')
    
    # 4. 예측 불확실성 (개별 모델들의 분산)
    pred_std = np.std(individual_preds, axis=0)
    sorted_indices = np.argsort(pred_std)
    
    axes[1, 1].plot(pred_std[sorted_indices])
    axes[1, 1].set_title('Prediction Uncertainty (Model Disagreement)')
    axes[1, 1].set_xlabel('Test Sample (sorted by uncertainty)')
    axes[1, 1].set_ylabel('Prediction Std Dev')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 가중치 분석
    print(f"\n모델 가중치:")
    for name, weight in weights.items():
        print(f"  {name}: {weight:.3f}")
    
    # 최고 성능 모델
    best_single_idx = np.argmin(individual_mse)
    print(f"\n최고 단일 모델: {model_names[best_single_idx]} (MSE: {individual_mse[best_single_idx]:.4f})")
    print(f"BMA 개선도: {(individual_mse[best_single_idx] - bma_mse) / individual_mse[best_single_idx] * 100:.1f}%")

def demonstrate_online_learning():
    """온라인 베이즈 학습 데모"""
    print("\n=== 온라인 베이즈 학습 데모 ===")
    
    # 시계열 회귀 문제 설정
    np.random.seed(42)
    n_samples = 200
    input_dim = 3
    
    # 참 계수 (시간에 따라 변화)
    true_coefs = np.array([2.0, -1.5, 0.8])
    
    # 데이터 생성 (개념 드리프트 포함)
    X_stream = []
    y_stream = []
    
    for t in range(n_samples):
        # 입력 생성
        x = np.random.randn(input_dim)
        
        # 시간에 따른 계수 변화 (100번째 샘플에서 변화)
        if t > 100:
            coefs = true_coefs + 0.5 * np.array([1, -1, 0.5])
        else:
            coefs = true_coefs
        
        # 출력 생성
        y = np.dot(x, coefs) + 0.1 * np.random.randn()
        
        X_stream.append(x)
        y_stream.append(y)
    
    X_stream = np.array(X_stream)
    y_stream = np.array(y_stream)
    
    # 온라인 베이즈 학습
    online_learner = OnlineBayesianLearning(input_dim, 
                                          prior_mean=np.zeros(input_dim),
                                          prior_cov=10*np.eye(input_dim),
                                          noise_var=0.01)
    
    # 배치 학습과 비교
    batch_learner = OnlineBayesianLearning(input_dim,
                                         prior_mean=np.zeros(input_dim),
                                         prior_cov=10*np.eye(input_dim),
                                         noise_var=0.01)
    
    # 온라인 학습 실행
    online_predictions = []
    online_uncertainties = []
    batch_predictions = []
    
    for t in range(len(X_stream)):
        # 온라인 예측 (현재 데이터 사용 전)
        if t > 0:
            pred_mean, pred_var = online_learner.predict([X_stream[t]])
            online_predictions.append(pred_mean[0])
            online_uncertainties.append(np.sqrt(pred_var[0]))
        
        # 온라인 업데이트
        online_learner.update(X_stream[t], y_stream[t])
        
        # 배치 학습 (처음부터 현재까지 모든 데이터 사용)
        if t > 0:
            batch_learner.reset()
            batch_learner.batch_update(X_stream[:t+1], y_stream[:t+1])
            pred_mean_batch, _ = batch_learner.predict([X_stream[t]])
            batch_predictions.append(pred_mean_batch[0])
    
    # 결과 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 계수 추적
    coef_history = np.array(online_learner.history['mean'])
    time_steps = range(len(coef_history))
    
    for i in range(input_dim):
        axes[0, 0].plot(time_steps, coef_history[:, i], label=f'Coef {i+1}')
        
        # 참 계수
        true_coef_line = [true_coefs[i]] * 101 + [true_coefs[i] + 0.5 * [1, -1, 0.5][i]] * (len(time_steps) - 101)
        axes[0, 0].plot(time_steps, true_coef_line[:len(time_steps)], 
                       '--', alpha=0.7, label=f'True Coef {i+1}')
    
    axes[0, 0].axvline(100, color='red', linestyle=':', alpha=0.7, label='Concept Drift')
    axes[0, 0].set_title('Coefficient Tracking')
    axes[0, 0].set_xlabel('Time Step')
    axes[0, 0].set_ylabel('Coefficient Value')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 예측 비교
    t_pred = range(1, len(y_stream))
    axes[0, 1].plot(t_pred, y_stream[1:], 'ko-', alpha=0.6, label='True', markersize=3)
    axes[0, 1].plot(t_pred, online_predictions, 'b-', label='Online Bayes', linewidth=2)
    axes[0, 1].plot(t_pred, batch_predictions, 'r-', label='Batch Bayes', linewidth=2)
    axes[0, 1].axvline(100, color='red', linestyle=':', alpha=0.7)
    axes[0, 1].set_title('Prediction Comparison')
    axes[0, 1].set_xlabel('Time Step')
    axes[0, 1].set_ylabel('Value')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 예측 불확실성
    axes[1, 0].plot(t_pred, online_uncertainties, 'g-', linewidth=2)
    axes[1, 0].axvline(100, color='red', linestyle=':', alpha=0.7, label='Concept Drift')
    axes[1, 0].set_title('Prediction Uncertainty')
    axes[1, 0].set_xlabel('Time Step')
    axes[1, 0].set_ylabel('Standard Deviation')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 누적 오차
    online_errors = np.abs(np.array(online_predictions) - y_stream[1:])
    batch_errors = np.abs(np.array(batch_predictions) - y_stream[1:])
    
    cumulative_online = np.cumsum(online_errors)
    cumulative_batch = np.cumsum(batch_errors)
    
    axes[1, 1].plot(t_pred, cumulative_online, 'b-', label='Online Bayes', linewidth=2)
    axes[1, 1].plot(t_pred, cumulative_batch, 'r-', label='Batch Bayes', linewidth=2)
    axes[1, 1].axvline(100, color='red', linestyle=':', alpha=0.7)
    axes[1, 1].set_title('Cumulative Absolute Error')
    axes[1, 1].set_xlabel('Time Step')
    axes[1, 1].set_ylabel('Cumulative Error')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 성능 분석
    pre_drift_online = np.mean(online_errors[:99])
    post_drift_online = np.mean(online_errors[101:])
    pre_drift_batch = np.mean(batch_errors[:99])
    post_drift_batch = np.mean(batch_errors[101:])
    
    print(f"\n성능 분석:")
    print(f"드리프트 전 (1-100):")
    print(f"  온라인: {pre_drift_online:.4f}")
    print(f"  배치:   {pre_drift_batch:.4f}")
    print(f"드리프트 후 (102-200):")
    print(f"  온라인: {post_drift_online:.4f}")
    print(f"  배치:   {post_drift_batch:.4f}")

def demonstrate_distributed_inference():
    """분산 베이즈 추론 데모"""
    print("\n=== 분산 베이즈 추론 데모 ===")
    
    # 간단한 1차원 추론 문제
    true_mean = 3.0
    true_var = 1.0
    
    # 대용량 데이터 시뮬레이션 (분할)
    np.random.seed(42)
    n_total = 1000
    n_workers = 4
    n_per_worker = n_total // n_workers
    
    # 데이터 분할
    all_data = np.random.normal(true_mean, np.sqrt(true_var), n_total)
    data_partitions = [all_data[i*n_per_worker:(i+1)*n_per_worker] for i in range(n_workers)]
    
    # 분산 추론 객체
    dist_inf = DistributedBayesianInference(n_workers=n_workers)
    
    # 우도와 사전분포 정의
    def likelihood_func(theta, data):
        return np.sum(stats.norm.logpdf(data, theta, np.sqrt(true_var)))
    
    def prior_func(theta):
        return stats.norm.logpdf(theta, 0, 10)  # 약정보 사전분포
    
    # 합의 몬테카르로 실행
    print("합의 몬테카르로 실행 중...")
    combined_mean, combined_var, worker_posteriors = dist_inf.consensus_monte_carlo(
        data_partitions, likelihood_func, prior_func
    )
    
    # 중앙화된 추론 (비교용)
    def centralized_log_prob(theta):
        return likelihood_func(theta, all_data) + prior_func(theta)
    
    centralized_samples = dist_inf._simple_mcmc(centralized_log_prob, 5000)
    centralized_mean = np.mean(centralized_samples[1000:])  # burn-in 제거
    centralized_var = np.var(centralized_samples[1000:])
    
    # 해석적 해 (정규-정규 켤레)
    prior_mean, prior_var = 0, 100
    posterior_mean = (np.sum(all_data)/true_var + prior_mean/prior_var) / (n_total/true_var + 1/prior_var)
    posterior_var = 1 / (n_total/true_var + 1/prior_var)
    
    # 결과 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 워커별 사후분포
    colors = ['blue', 'green', 'orange', 'purple']
    for i, (samples, color) in enumerate(zip(worker_posteriors, colors)):
        axes[0, 0].hist(samples, bins=30, alpha=0.6, density=True, 
                       color=color, label=f'Worker {i+1}')
    
    # 해석적 사후분포
    x_range = np.linspace(2, 4, 200)
    axes[0, 0].plot(x_range, stats.norm.pdf(x_range, posterior_mean, np.sqrt(posterior_var)),
                   'k-', linewidth=3, label='True Posterior')
    axes[0, 0].axvline(true_mean, color='red', linestyle='--', label='True Mean')
    axes[0, 0].set_title('Worker-specific Posteriors')
    axes[0, 0].set_xlabel('θ')
    axes[0, 0].set_ylabel('Density')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 방법별 비교
    methods = ['Consensus MC', 'Centralized', 'Analytical']
    means = [combined_mean, centralized_mean, posterior_mean]
    stds = [np.sqrt(combined_var), np.sqrt(centralized_var), np.sqrt(posterior_var)]
    
    x_pos = range(len(methods))
    bars = axes[0, 1].bar(x_pos, means, yerr=stds, capsize=5, alpha=0.7)
    axes[0, 1].axhline(true_mean, color='red', linestyle='--', label='True Mean')
    axes[0, 1].set_xticks(x_pos)
    axes[0, 1].set_xticklabels(methods)
    axes[0, 1].set_title('Method Comparison')
    axes[0, 1].set_ylabel('Estimated Mean ± Std')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 중앙화 vs 분산 사후분포
    axes[1, 0].hist(centralized_samples[1000:], bins=50, alpha=0.6, density=True, 
                   label='Centralized MCMC')
    
    # 합의 MC의 가우시안 근사
    consensus_x = np.linspace(combined_mean - 3*np.sqrt(combined_var), 
                             combined_mean + 3*np.sqrt(combined_var), 200)
    axes[1, 0].plot(consensus_x, stats.norm.pdf(consensus_x, combined_mean, np.sqrt(combined_var)),
                   'g-', linewidth=2, label='Consensus MC')
    
    # 해석적 해
    axes[1, 0].plot(x_range, stats.norm.pdf(x_range, posterior_mean, np.sqrt(posterior_var)),
                   'k-', linewidth=2, label='Analytical')
    
    axes[1, 0].axvline(true_mean, color='red', linestyle='--', label='True Mean')
    axes[1, 0].set_title('Distributed vs Centralized')
    axes[1, 0].set_xlabel('θ')
    axes[1, 0].set_ylabel('Density')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 계산 효율성 시뮬레이션
    # (실제 시간 측정 대신 이론적 분석)
    data_sizes = np.array([100, 500, 1000, 5000, 10000])
    centralized_time = data_sizes**2  # O(n²) 복잡도 가정
    distributed_time = (data_sizes / n_workers)**2 * n_workers  # 분산 처리
    
    axes[1, 1].loglog(data_sizes, centralized_time, 'b-o', label='Centralized')
    axes[1, 1].loglog(data_sizes, distributed_time, 'g-s', label='Distributed')
    axes[1, 1].set_title('Computational Complexity')
    axes[1, 1].set_xlabel('Data Size')
    axes[1, 1].set_ylabel('Relative Computation Time')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 수치 결과
    print(f"\n결과 비교:")
    print(f"참값:           {true_mean:.4f}")
    print(f"해석적 해:      {posterior_mean:.4f} ± {np.sqrt(posterior_var):.4f}")
    print(f"중앙화 MCMC:    {centralized_mean:.4f} ± {np.sqrt(centralized_var):.4f}")
    print(f"합의 MC:        {combined_mean:.4f} ± {np.sqrt(combined_var):.4f}")
    
    # 오차 분석
    analytical_error = abs(posterior_mean - true_mean)
    centralized_error = abs(centralized_mean - true_mean)
    consensus_error = abs(combined_mean - true_mean)
    
    print(f"\n절대 오차:")
    print(f"해석적 해:      {analytical_error:.6f}")
    print(f"중앙화 MCMC:    {centralized_error:.6f}")
    print(f"합의 MC:        {consensus_error:.6f}")

if __name__ == "__main__":
    print("Day 77: 베이즈 추론의 고급 주제와 미래")
    print("="*50)
    
    # 모든 데모 실행
    demonstrate_abc()
    demonstrate_model_averaging()
    demonstrate_online_learning()
    demonstrate_distributed_inference()
    
    print("\n" + "="*50)
    print("Day 77 완료: 베이즈 추론의 고급 주제와 미래")
    print("Week 5 완료: 고급 베이즈 추론 마스터!")
    print("다음: Week 6 - 정보기하학")