"""
Day 41: 베이지안 추론 (Bayesian Inference)
베이지안 통계 방법론의 이론과 실제 구현

주요 내용:
1. 베이즈 정리와 사전/사후분포
2. 켤레 사전분포 분석
3. 베이지안 선형/로지스틱 회귀
4. MCMC를 이용한 베이지안 추론
5. 베이지안 모델 선택과 비교
6. 베이지안 계층 모델
7. 실제 응용 사례들
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.special import gamma, digamma
from scipy.optimize import minimize
import pandas as pd
from sklearn.datasets import make_classification, make_regression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8')
np.random.seed(42)

class BayesianInference:
    """베이지안 추론의 기본 클래스"""
    
    def __init__(self):
        self.samples = None
        self.posterior_mean = None
        self.credible_interval = None
        
    def conjugate_normal_normal(self, data, prior_mean=0, prior_var=1, 
                               likelihood_var=1):
        """정규분포 우도와 정규분포 사전분포의 켤레 분석"""
        n = len(data)
        sample_mean = np.mean(data)
        
        # 사후분포 파라미터 계산
        precision_prior = 1 / prior_var
        precision_likelihood = n / likelihood_var
        
        posterior_precision = precision_prior + precision_likelihood
        posterior_var = 1 / posterior_precision
        posterior_mean = posterior_var * (precision_prior * prior_mean + 
                                        precision_likelihood * sample_mean)
        
        self.posterior_mean = posterior_mean
        self.posterior_var = posterior_var
        
        return posterior_mean, posterior_var
    
    def conjugate_beta_bernoulli(self, data, alpha=1, beta=1):
        """베르누이 우도와 베타 사전분포의 켤레 분석"""
        successes = np.sum(data)
        failures = len(data) - successes
        
        # 사후분포 파라미터
        posterior_alpha = alpha + successes
        posterior_beta = beta + failures
        
        self.posterior_alpha = posterior_alpha
        self.posterior_beta = posterior_beta
        
        posterior_mean = posterior_alpha / (posterior_alpha + posterior_beta)
        
        return posterior_alpha, posterior_beta, posterior_mean
    
    def credible_interval(self, confidence=0.95, method='equal_tail'):
        """베이지안 신용구간 계산"""
        if hasattr(self, 'posterior_alpha') and hasattr(self, 'posterior_beta'):
            # 베타분포인 경우
            alpha_level = 1 - confidence
            if method == 'equal_tail':
                lower = stats.beta.ppf(alpha_level/2, self.posterior_alpha, 
                                     self.posterior_beta)
                upper = stats.beta.ppf(1-alpha_level/2, self.posterior_alpha, 
                                     self.posterior_beta)
            return lower, upper
            
        elif hasattr(self, 'posterior_mean') and hasattr(self, 'posterior_var'):
            # 정규분포인 경우
            alpha_level = 1 - confidence
            lower = stats.norm.ppf(alpha_level/2, self.posterior_mean, 
                                 np.sqrt(self.posterior_var))
            upper = stats.norm.ppf(1-alpha_level/2, self.posterior_mean, 
                                 np.sqrt(self.posterior_var))
            return lower, upper
    
    def posterior_predictive(self, x_new=None, n_samples=1000):
        """사후 예측분포 샘플링"""
        if hasattr(self, 'posterior_alpha') and hasattr(self, 'posterior_beta'):
            # 베타-베르누이 모델
            theta_samples = stats.beta.rvs(self.posterior_alpha, 
                                         self.posterior_beta, 
                                         size=n_samples)
            pred_samples = stats.bernoulli.rvs(theta_samples)
            return pred_samples
            
        elif hasattr(self, 'posterior_mean') and hasattr(self, 'posterior_var'):
            # 정규-정규 모델
            theta_samples = stats.norm.rvs(self.posterior_mean, 
                                         np.sqrt(self.posterior_var), 
                                         size=n_samples)
            # 새로운 관측값의 예측 (알려진 분산 가정)
            pred_samples = stats.norm.rvs(theta_samples, 1)  # 분산=1 가정
            return pred_samples

class BayesianRegression:
    """베이지안 선형 회귀"""
    
    def __init__(self, alpha=1.0, beta=1.0):
        self.alpha = alpha  # 정밀도 사전분포 파라미터
        self.beta = beta    # 노이즈 정밀도
        
    def fit(self, X, y):
        """베이지안 선형 회귀 학습"""
        X = np.column_stack([np.ones(len(X)), X])  # 절편항 추가
        N, M = X.shape
        
        # 사전분포 (등방성)
        S0_inv = self.alpha * np.eye(M)
        
        # 사후분포 계산
        SN_inv = S0_inv + self.beta * X.T @ X
        self.SN = np.linalg.inv(SN_inv)
        self.mN = self.beta * self.SN @ X.T @ y
        
        self.X_train = X
        self.y_train = y
        
        return self
    
    def predict(self, X_new, return_std=False):
        """예측 수행"""
        X_new = np.column_stack([np.ones(len(X_new)), X_new])
        
        # 예측 평균
        y_pred = X_new @ self.mN
        
        if return_std:
            # 예측 분산
            pred_var = 1/self.beta + np.diag(X_new @ self.SN @ X_new.T)
            pred_std = np.sqrt(pred_var)
            return y_pred, pred_std
        
        return y_pred
    
    def sample_posterior(self, n_samples=1000):
        """사후분포에서 파라미터 샘플링"""
        samples = np.random.multivariate_normal(self.mN, self.SN, n_samples)
        return samples

class BayesianLogisticRegression:
    """베이지안 로지스틱 회귀 (라플라스 근사)"""
    
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # 사전분포 정밀도
        
    def sigmoid(self, z):
        """시그모이드 함수"""
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    
    def log_posterior(self, w, X, y):
        """로그 사후밀도"""
        z = X @ w
        log_likelihood = np.sum(y * z - np.log(1 + np.exp(z)))
        log_prior = -0.5 * self.alpha * np.sum(w**2)
        return log_likelihood + log_prior
    
    def grad_log_posterior(self, w, X, y):
        """로그 사후밀도의 그래디언트"""
        z = X @ w
        p = self.sigmoid(z)
        grad_log_likelihood = X.T @ (y - p)
        grad_log_prior = -self.alpha * w
        return grad_log_likelihood + grad_log_prior
    
    def hessian_log_posterior(self, w, X, y):
        """로그 사후밀도의 헤시안"""
        z = X @ w
        p = self.sigmoid(z)
        R = np.diag(p * (1 - p))
        hessian_log_likelihood = -X.T @ R @ X
        hessian_log_prior = -self.alpha * np.eye(len(w))
        return hessian_log_likelihood + hessian_log_prior
    
    def fit(self, X, y):
        """라플라스 근사를 통한 학습"""
        X = np.column_stack([np.ones(len(X)), X])  # 절편항 추가
        
        # MAP 추정 (최적화)
        def neg_log_posterior(w):
            return -self.log_posterior(w, X, y)
        
        def neg_grad_log_posterior(w):
            return -self.grad_log_posterior(w, X, y)
        
        # 초기값
        w0 = np.zeros(X.shape[1])
        
        # 최적화
        result = minimize(neg_log_posterior, w0, jac=neg_grad_log_posterior, 
                         method='BFGS')
        
        self.w_map = result.x
        self.w_cov = -np.linalg.inv(self.hessian_log_posterior(self.w_map, X, y))
        
        self.X_train = X
        self.y_train = y
        
        return self
    
    def predict_proba(self, X_new, n_samples=1000):
        """확률 예측 (불확실성 포함)"""
        X_new = np.column_stack([np.ones(len(X_new)), X_new])
        
        # 사후분포에서 파라미터 샘플링
        w_samples = np.random.multivariate_normal(self.w_map, self.w_cov, n_samples)
        
        # 각 샘플에 대한 예측
        probs = []
        for w in w_samples:
            z = X_new @ w
            prob = self.sigmoid(z)
            probs.append(prob)
        
        probs = np.array(probs)
        
        # 평균과 표준편차
        mean_prob = np.mean(probs, axis=0)
        std_prob = np.std(probs, axis=0)
        
        return mean_prob, std_prob

class BayesianModelComparison:
    """베이지안 모델 선택과 비교"""
    
    def __init__(self):
        self.models = {}
        self.marginal_likelihoods = {}
        
    def add_model(self, name, log_marginal_likelihood):
        """모델 추가"""
        self.models[name] = True
        self.marginal_likelihoods[name] = log_marginal_likelihood
    
    def bayes_factor(self, model1, model2):
        """베이즈 인자 계산"""
        log_bf = (self.marginal_likelihoods[model1] - 
                 self.marginal_likelihoods[model2])
        return np.exp(log_bf)
    
    def model_probabilities(self):
        """모델 확률 계산 (균등 사전분포 가정)"""
        log_ml = np.array(list(self.marginal_likelihoods.values()))
        log_ml_max = np.max(log_ml)
        
        # 로그-합-지수 트릭
        log_prob = log_ml - log_ml_max - np.log(np.sum(np.exp(log_ml - log_ml_max)))
        prob = np.exp(log_prob)
        
        model_names = list(self.marginal_likelihoods.keys())
        return dict(zip(model_names, prob))

class HierarchicalBayesianModel:
    """베이지안 계층 모델"""
    
    def __init__(self, n_groups):
        self.n_groups = n_groups
        
    def fit(self, group_data, n_iterations=2000, burn_in=1000):
        """Gibbs 샘플링을 통한 학습"""
        # 데이터 전처리
        group_means = [np.mean(data) for data in group_data]
        group_sizes = [len(data) for data in group_data]
        
        # 하이퍼파라미터 설정
        mu0, tau0_sq = 0, 100  # mu의 사전분포
        a, b = 1, 1  # tau^2의 사전분포
        
        # 초기값
        mu = np.mean([np.mean(data) for data in group_data])
        tau_sq = 1.0
        sigma_sq = 1.0  # 알려진 그룹내 분산
        thetas = np.array(group_means)  # 그룹 평균들
        
        # 저장할 샘플들
        samples = {
            'mu': [],
            'tau_sq': [],
            'thetas': []
        }
        
        for iteration in range(n_iterations):
            # 1. theta_i 업데이트 (각 그룹의 평균)
            for i in range(self.n_groups):
                precision_prior = 1 / tau_sq
                precision_data = group_sizes[i] / sigma_sq
                precision_post = precision_prior + precision_data
                
                mean_post = (precision_prior * mu + precision_data * group_means[i]) / precision_post
                var_post = 1 / precision_post
                
                thetas[i] = np.random.normal(mean_post, np.sqrt(var_post))
            
            # 2. mu 업데이트 (전체 평균)
            precision_prior = 1 / tau0_sq
            precision_data = self.n_groups / tau_sq
            precision_post = precision_prior + precision_data
            
            mean_post = (precision_prior * mu0 + precision_data * np.mean(thetas)) / precision_post
            var_post = 1 / precision_post
            
            mu = np.random.normal(mean_post, np.sqrt(var_post))
            
            # 3. tau^2 업데이트 (그룹간 분산)
            alpha_post = a + self.n_groups / 2
            beta_post = b + 0.5 * np.sum((thetas - mu)**2)
            
            tau_sq = 1 / np.random.gamma(alpha_post, 1 / beta_post)
            
            # 샘플 저장 (burn-in 이후)
            if iteration >= burn_in:
                samples['mu'].append(mu)
                samples['tau_sq'].append(tau_sq)
                samples['thetas'].append(thetas.copy())
        
        # 결과 정리
        self.samples = samples
        self.posterior_mean_mu = np.mean(samples['mu'])
        self.posterior_mean_tau_sq = np.mean(samples['tau_sq'])
        self.posterior_mean_thetas = np.mean(samples['thetas'], axis=0)
        
        return self
    
    def shrinkage_factors(self):
        """수축 인자 계산"""
        if not hasattr(self, 'samples'):
            raise ValueError("모델이 학습되지 않았습니다.")
        
        # 평균 수축 인자 계산
        tau_sq_mean = self.posterior_mean_tau_sq
        # 그룹 크기는 각각 다를 수 있으므로 일반화 필요
        # 여기서는 단순화된 버전
        
        return "수축 효과 분석이 완료되었습니다."

def demonstrate_conjugate_analysis():
    """켤레 사전분포 분석 시연"""
    print("=== 켤레 사전분포 분석 ===\n")
    
    # 1. 정규-정규 켤레성
    print("1. 정규분포 우도 + 정규분포 사전분포")
    np.random.seed(42)
    true_mean = 5.0
    data = np.random.normal(true_mean, 2, 50)
    
    bayes = BayesianInference()
    post_mean, post_var = bayes.conjugate_normal_normal(
        data, prior_mean=0, prior_var=10, likelihood_var=4
    )
    
    print(f"실제 평균: {true_mean:.2f}")
    print(f"표본 평균: {np.mean(data):.2f}")
    print(f"사후 평균: {post_mean:.2f}")
    print(f"사후 분산: {post_var:.4f}")
    
    # 신용구간
    ci_lower, ci_upper = bayes.credible_interval(confidence=0.95)
    print(f"95% 신용구간: [{ci_lower:.2f}, {ci_upper:.2f}]")
    
    # 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 사전분포, 우도, 사후분포 비교
    x = np.linspace(-5, 10, 1000)
    prior = stats.norm.pdf(x, 0, np.sqrt(10))
    likelihood = stats.norm.pdf(x, np.mean(data), np.sqrt(4))
    posterior = stats.norm.pdf(x, post_mean, np.sqrt(post_var))
    
    ax1.plot(x, prior, label='사전분포 N(0, 10)', alpha=0.7)
    ax1.plot(x, likelihood, label=f'우도 N({np.mean(data):.1f}, 4)', alpha=0.7)
    ax1.plot(x, posterior, label=f'사후분포 N({post_mean:.1f}, {post_var:.2f})', 
             linewidth=2)
    ax1.axvline(true_mean, color='red', linestyle='--', label='실제값')
    ax1.set_xlabel('θ')
    ax1.set_ylabel('밀도')
    ax1.set_title('베이즈 업데이트: 정규-정규 켤레성')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 베타-베르누이 켤레성
    print("\n2. 베르누이 우도 + 베타 사전분포")
    true_prob = 0.7
    n_trials = 100
    data_bernoulli = np.random.binomial(1, true_prob, n_trials)
    
    post_alpha, post_beta, post_mean_prob = bayes.conjugate_beta_bernoulli(
        data_bernoulli, alpha=2, beta=2
    )
    
    print(f"실제 확률: {true_prob:.2f}")
    print(f"표본 비율: {np.mean(data_bernoulli):.2f}")
    print(f"사후 평균: {post_mean_prob:.2f}")
    print(f"사후 분포: Beta({post_alpha}, {post_beta})")
    
    # 베타분포 시각화
    x_beta = np.linspace(0, 1, 1000)
    prior_beta = stats.beta.pdf(x_beta, 2, 2)
    posterior_beta = stats.beta.pdf(x_beta, post_alpha, post_beta)
    
    ax2.plot(x_beta, prior_beta, label='사전분포 Beta(2, 2)', alpha=0.7)
    ax2.plot(x_beta, posterior_beta, label=f'사후분포 Beta({post_alpha}, {post_beta})', 
             linewidth=2)
    ax2.axvline(true_prob, color='red', linestyle='--', label='실제값')
    ax2.axvline(np.mean(data_bernoulli), color='orange', linestyle='--', 
                label='표본 평균')
    ax2.set_xlabel('p')
    ax2.set_ylabel('밀도')
    ax2.set_title('베이즈 업데이트: 베타-베르누이 켤레성')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*50)

def demonstrate_bayesian_regression():
    """베이지안 회귀 분석 시연"""
    print("=== 베이지안 회귀 분석 ===\n")
    
    # 데이터 생성
    np.random.seed(42)
    n_samples = 50
    X = np.linspace(-3, 3, n_samples)
    true_w = [1.5, -2.0]  # 절편, 기울기
    y = true_w[0] + true_w[1] * X + np.random.normal(0, 0.3, n_samples)
    
    # 베이지안 선형 회귀
    bayes_reg = BayesianRegression(alpha=2.0, beta=25.0)
    bayes_reg.fit(X.reshape(-1, 1), y)
    
    print("베이지안 선형 회귀 결과:")
    print(f"실제 파라미터: 절편={true_w[0]:.2f}, 기울기={true_w[1]:.2f}")
    print(f"사후 평균: 절편={bayes_reg.mN[0]:.2f}, 기울기={bayes_reg.mN[1]:.2f}")
    
    # 예측
    X_test = np.linspace(-4, 4, 100)
    y_pred, y_std = bayes_reg.predict(X_test.reshape(-1, 1), return_std=True)
    
    # 사후분포에서 파라미터 샘플링
    param_samples = bayes_reg.sample_posterior(n_samples=100)
    
    # 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 회귀 결과 시각화
    ax1.scatter(X, y, alpha=0.6, label='데이터')
    ax1.plot(X_test, y_pred, 'r-', label='예측 평균', linewidth=2)
    ax1.fill_between(X_test, y_pred - 2*y_std, y_pred + 2*y_std, 
                     alpha=0.3, label='95% 예측 구간')
    
    # 사후 샘플들로부터 예측 곡선들
    for i in range(min(20, len(param_samples))):
        y_sample = param_samples[i, 0] + param_samples[i, 1] * X_test
        ax1.plot(X_test, y_sample, 'g-', alpha=0.1)
    
    ax1.set_xlabel('X')
    ax1.set_ylabel('y')
    ax1.set_title('베이지안 선형 회귀')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 파라미터 사후분포
    ax2.scatter(param_samples[:, 0], param_samples[:, 1], alpha=0.6)
    ax2.axvline(true_w[0], color='red', linestyle='--', label='실제 절편')
    ax2.axhline(true_w[1], color='red', linestyle='--', label='실제 기울기')
    ax2.set_xlabel('절편')
    ax2.set_ylabel('기울기')
    ax2.set_title('파라미터 사후분포')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*50)

def demonstrate_bayesian_logistic_regression():
    """베이지안 로지스틱 회귀 시연"""
    print("=== 베이지안 로지스틱 회귀 ===\n")
    
    # 분류 데이터 생성
    np.random.seed(42)
    X, y = make_classification(n_samples=200, n_features=1, n_redundant=0, 
                              n_informative=1, n_clusters_per_class=1, 
                              random_state=42)
    
    # 베이지안 로지스틱 회귀
    bayes_logit = BayesianLogisticRegression(alpha=1.0)
    bayes_logit.fit(X, y)
    
    print("베이지안 로지스틱 회귀 결과:")
    print(f"MAP 추정값: 절편={bayes_logit.w_map[0]:.2f}, 기울기={bayes_logit.w_map[1]:.2f}")
    print(f"사후 표준편차: 절편={np.sqrt(bayes_logit.w_cov[0,0]):.2f}, "
          f"기울기={np.sqrt(bayes_logit.w_cov[1,1]):.2f}")
    
    # 예측
    X_test = np.linspace(X.min() - 1, X.max() + 1, 100).reshape(-1, 1)
    prob_mean, prob_std = bayes_logit.predict_proba(X_test, n_samples=1000)
    
    # 시각화
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    # 데이터 포인트
    colors = ['red', 'blue']
    for i in [0, 1]:
        idx = y == i
        plt.scatter(X[idx], y[idx], c=colors[i], alpha=0.6, 
                   label=f'클래스 {i}')
    
    # 예측 확률
    plt.plot(X_test.flatten(), prob_mean, 'g-', linewidth=2, 
             label='예측 확률')
    plt.fill_between(X_test.flatten(), 
                     prob_mean - 2*prob_std, 
                     prob_mean + 2*prob_std, 
                     alpha=0.3, color='green', 
                     label='95% 예측 구간')
    
    plt.xlabel('X')
    plt.ylabel('확률 / 클래스')
    plt.title('베이지안 로지스틱 회귀')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 파라미터 사후분포
    plt.subplot(1, 2, 2)
    w_samples = np.random.multivariate_normal(bayes_logit.w_map, 
                                            bayes_logit.w_cov, 1000)
    plt.scatter(w_samples[:, 0], w_samples[:, 1], alpha=0.6)
    plt.xlabel('절편')
    plt.ylabel('기울기')
    plt.title('파라미터 사후분포')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*50)

def demonstrate_hierarchical_model():
    """베이지안 계층 모델 시연"""
    print("=== 베이지안 계층 모델 ===\n")
    
    # 시뮬레이션 데이터: 8개 학교의 SAT 점수 향상
    np.random.seed(42)
    true_mu = 8.0  # 전체 평균 효과
    true_tau = 6.0  # 학교간 표준편차
    n_schools = 8
    
    # 각 학교의 실제 효과
    true_thetas = np.random.normal(true_mu, true_tau, n_schools)
    
    # 관측된 효과와 표준오차 (Eight Schools 예제)
    observed_effects = np.array([28.39, 7.94, -2.75, 6.82, -0.64, 0.63, 18.01, 12.16])
    std_errors = np.array([14.9, 10.2, 16.3, 11.0, 9.4, 11.4, 10.4, 17.6])
    
    # 각 학교의 "데이터" 생성 (관측된 효과 기반)
    school_data = []
    for i in range(n_schools):
        # 관측된 효과를 중심으로 한 가상 데이터 생성
        n_students = 20  # 각 학교당 학생 수
        data = np.random.normal(observed_effects[i], std_errors[i], n_students)
        school_data.append(data)
    
    # 베이지안 계층 모델 적합
    hierarchical_model = HierarchicalBayesianModel(n_schools)
    hierarchical_model.fit(school_data, n_iterations=3000, burn_in=1000)
    
    print("베이지안 계층 모델 결과:")
    print(f"전체 평균 μ: {hierarchical_model.posterior_mean_mu:.2f}")
    print(f"그룹간 분산 τ²: {hierarchical_model.posterior_mean_tau_sq:.2f}")
    print(f"그룹간 표준편차 τ: {np.sqrt(hierarchical_model.posterior_mean_tau_sq):.2f}")
    
    print("\n각 학교별 효과 (수축 추정):")
    for i, theta in enumerate(hierarchical_model.posterior_mean_thetas):
        print(f"학교 {i+1}: 관측값={np.mean(school_data[i]):.1f}, "
              f"수축 추정={theta:.1f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 전체 평균의 사후분포
    axes[0,0].hist(hierarchical_model.samples['mu'], bins=50, alpha=0.7, density=True)
    axes[0,0].axvline(hierarchical_model.posterior_mean_mu, color='red', 
                      linestyle='--', label='사후 평균')
    axes[0,0].set_xlabel('μ')
    axes[0,0].set_ylabel('밀도')
    axes[0,0].set_title('전체 평균의 사후분포')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. 그룹간 분산의 사후분포
    axes[0,1].hist(hierarchical_model.samples['tau_sq'], bins=50, alpha=0.7, density=True)
    axes[0,1].axvline(hierarchical_model.posterior_mean_tau_sq, color='red', 
                      linestyle='--', label='사후 평균')
    axes[0,1].set_xlabel('τ²')
    axes[0,1].set_ylabel('밀도')
    axes[0,1].set_title('그룹간 분산의 사후분포')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. 개별 그룹 효과들의 트레이스 플롯
    theta_samples = np.array(hierarchical_model.samples['thetas'])
    for i in range(min(4, n_schools)):
        axes[1,0].plot(theta_samples[:, i], alpha=0.7, label=f'학교 {i+1}')
    axes[1,0].set_xlabel('반복')
    axes[1,0].set_ylabel('θ_i')
    axes[1,0].set_title('개별 효과들의 MCMC 트레이스')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # 4. 수축 효과 시각화
    pooled_estimate = np.mean([np.mean(data) for data in school_data])
    unpooled_estimates = [np.mean(data) for data in school_data]
    
    school_idx = np.arange(1, n_schools + 1)
    axes[1,1].scatter(school_idx, unpooled_estimates, color='blue', 
                      label='풀링 없음 (개별 추정)', alpha=0.7)
    axes[1,1].scatter(school_idx, [pooled_estimate] * n_schools, color='green', 
                      label='완전 풀링 (전체 평균)', alpha=0.7)
    axes[1,1].scatter(school_idx, hierarchical_model.posterior_mean_thetas, 
                      color='red', label='부분 풀링 (계층 모델)', s=60)
    
    # 연결선으로 수축 효과 표시
    for i in range(n_schools):
        axes[1,1].plot([i+1, i+1], [unpooled_estimates[i], 
                        hierarchical_model.posterior_mean_thetas[i]], 
                       'k-', alpha=0.3)
    
    axes[1,1].set_xlabel('학교')
    axes[1,1].set_ylabel('추정 효과')
    axes[1,1].set_title('수축 효과 (Shrinkage Effect)')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*50)

def demonstrate_model_comparison():
    """베이지안 모델 비교 시연"""
    print("=== 베이지안 모델 선택과 비교 ===\n")
    
    # 데이터 생성 (실제로는 2차 다항식)
    np.random.seed(42)
    n = 30
    X = np.linspace(-2, 2, n)
    true_function = 0.5 + 1.2*X - 0.8*X**2
    y = true_function + np.random.normal(0, 0.3, n)
    
    # 여러 모델 정의
    models = {
        'Linear': np.column_stack([np.ones(n), X]),
        'Quadratic': np.column_stack([np.ones(n), X, X**2]),
        'Cubic': np.column_stack([np.ones(n), X, X**2, X**3])
    }
    
    # 베이지안 정보 기준 계산 (간단한 근사)
    comparison = BayesianModelComparison()
    
    print("모델 비교 결과:")
    results = {}
    
    for name, X_design in models.items():
        # OLS 추정
        w_ols = np.linalg.solve(X_design.T @ X_design, X_design.T @ y)
        y_pred = X_design @ w_ols
        
        # 로그 우도 계산
        sigma2_mle = np.mean((y - y_pred)**2)
        log_likelihood = -n/2 * np.log(2*np.pi*sigma2_mle) - n/2
        
        # BIC 계산 (간단한 근사)
        k = X_design.shape[1]  # 파라미터 수
        bic = -2 * log_likelihood + k * np.log(n)
        
        # 로그 주변 우도 근사 (BIC 기반)
        log_marginal_likelihood = -bic/2
        
        comparison.add_model(name, log_marginal_likelihood)
        results[name] = {
            'log_likelihood': log_likelihood,
            'bic': bic,
            'n_params': k
        }
        
        print(f"{name:10} - 파라미터 수: {k}, BIC: {bic:.1f}, "
              f"Log ML: {log_marginal_likelihood:.1f}")
    
    # 베이즈 인자 계산
    print(f"\n베이즈 인자 (vs Linear):")
    for name in ['Quadratic', 'Cubic']:
        bf = comparison.bayes_factor(name, 'Linear')
        print(f"{name:10} vs Linear: {bf:.2f}")
    
    # 모델 확률
    print(f"\n모델 확률:")
    model_probs = comparison.model_probabilities()
    for name, prob in model_probs.items():
        print(f"{name:10}: {prob:.3f}")
    
    # 시각화
    plt.figure(figsize=(15, 5))
    
    # 1. 데이터와 모델들
    plt.subplot(1, 3, 1)
    plt.scatter(X, y, alpha=0.6, label='데이터')
    plt.plot(X, true_function, 'k-', linewidth=2, label='실제 함수')
    
    X_fine = np.linspace(-2, 2, 100)
    colors = ['blue', 'red', 'green']
    
    for i, (name, X_design) in enumerate(models.items()):
        w_ols = np.linalg.solve(X_design.T @ X_design, X_design.T @ y)
        
        # 예측을 위한 설계 행렬
        if name == 'Linear':
            X_pred = np.column_stack([np.ones(len(X_fine)), X_fine])
        elif name == 'Quadratic':
            X_pred = np.column_stack([np.ones(len(X_fine)), X_fine, X_fine**2])
        elif name == 'Cubic':
            X_pred = np.column_stack([np.ones(len(X_fine)), X_fine, X_fine**2, X_fine**3])
        
        y_pred = X_pred @ w_ols
        plt.plot(X_fine, y_pred, color=colors[i], alpha=0.8, 
                 label=f'{name} (BIC: {results[name]["bic"]:.1f})')
    
    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('모델 비교')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. BIC 비교
    plt.subplot(1, 3, 2)
    model_names = list(results.keys())
    bic_values = [results[name]['bic'] for name in model_names]
    
    bars = plt.bar(model_names, bic_values, alpha=0.7)
    plt.ylabel('BIC')
    plt.title('베이지안 정보 기준 (BIC)\n낮을수록 좋음')
    plt.xticks(rotation=45)
    
    # 최적 모델 강조
    min_idx = np.argmin(bic_values)
    bars[min_idx].set_color('red')
    
    # 3. 모델 확률
    plt.subplot(1, 3, 3)
    probs = [model_probs[name] for name in model_names]
    plt.pie(probs, labels=model_names, autopct='%1.2f', startangle=90)
    plt.title('모델 확률')
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*50)

def demonstrate_bayesian_applications():
    """베이지안 추론의 다양한 응용 사례"""
    print("=== 베이지안 추론의 실제 응용 ===\n")
    
    # 1. A/B 테스트
    print("1. A/B 테스트 예시")
    np.random.seed(42)
    
    # 데이터
    n_a, n_b = 1000, 1000
    conversions_a = 85  # A 그룹 전환
    conversions_b = 102  # B 그룹 전환
    
    # 베타-이항 모델
    alpha, beta = 1, 1  # 균등 사전분포
    
    # 사후분포
    post_a_alpha = alpha + conversions_a
    post_a_beta = beta + (n_a - conversions_a)
    post_b_alpha = alpha + conversions_b  
    post_b_beta = beta + (n_b - conversions_b)
    
    print(f"A 그룹: {conversions_a}/{n_a} = {conversions_a/n_a:.3f}")
    print(f"B 그룹: {conversions_b}/{n_b} = {conversions_b/n_b:.3f}")
    
    # 몬테카를로로 P(B > A) 계산
    n_samples = 10000
    samples_a = stats.beta.rvs(post_a_alpha, post_a_beta, n_samples)
    samples_b = stats.beta.rvs(post_b_alpha, post_b_beta, n_samples)
    
    prob_b_better = np.mean(samples_b > samples_a)
    print(f"P(B > A) = {prob_b_better:.3f}")
    
    # 2. 베이지안 업데이트 시뮬레이션
    print(f"\n2. 순차 학습 시뮬레이션")
    
    # 동전 던지기 예제
    true_bias = 0.6
    n_flips = 100
    flips = stats.bernoulli.rvs(true_bias, size=n_flips)
    
    # 순차적 베이지안 업데이트
    alpha_seq = [1]  # 초기 사전분포
    beta_seq = [1]
    
    for i, flip in enumerate(flips):
        if flip == 1:
            alpha_seq.append(alpha_seq[-1] + 1)
            beta_seq.append(beta_seq[-1])
        else:
            alpha_seq.append(alpha_seq[-1])
            beta_seq.append(beta_seq[-1] + 1)
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # A/B 테스트 사후분포
    x_prob = np.linspace(0, 0.2, 1000)
    post_a_pdf = stats.beta.pdf(x_prob, post_a_alpha, post_a_beta)
    post_b_pdf = stats.beta.pdf(x_prob, post_b_alpha, post_b_beta)
    
    axes[0,0].plot(x_prob, post_a_pdf, label=f'A 그룹 사후분포', alpha=0.8)
    axes[0,0].plot(x_prob, post_b_pdf, label=f'B 그룹 사후분포', alpha=0.8)
    axes[0,0].axvline(conversions_a/n_a, color='blue', linestyle='--', alpha=0.7)
    axes[0,0].axvline(conversions_b/n_b, color='orange', linestyle='--', alpha=0.7)
    axes[0,0].set_xlabel('전환율')
    axes[0,0].set_ylabel('밀도')
    axes[0,0].set_title(f'A/B 테스트 사후분포\nP(B > A) = {prob_b_better:.3f}')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 차이의 분포
    diff_samples = samples_b - samples_a
    axes[0,1].hist(diff_samples, bins=50, alpha=0.7, density=True)
    axes[0,1].axvline(0, color='red', linestyle='--', label='차이 = 0')
    axes[0,1].axvline(np.mean(diff_samples), color='green', linestyle='--', 
                      label=f'평균 차이 = {np.mean(diff_samples):.4f}')
    axes[0,1].set_xlabel('전환율 차이 (B - A)')
    axes[0,1].set_ylabel('밀도')
    axes[0,1].set_title('전환율 차이의 사후분포')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 순차 학습 - 평균 업데이트
    means = [a/(a+b) for a, b in zip(alpha_seq, beta_seq)]
    axes[1,0].plot(means, label='베이지안 추정')
    axes[1,0].axhline(true_bias, color='red', linestyle='--', label=f'실제값 = {true_bias}')
    axes[1,0].set_xlabel('관측 횟수')
    axes[1,0].set_ylabel('추정 확률')
    axes[1,0].set_title('순차적 베이지안 학습')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # 신용구간의 수렴
    ci_lower = []
    ci_upper = []
    for a, b in zip(alpha_seq, beta_seq):
        lower = stats.beta.ppf(0.025, a, b)
        upper = stats.beta.ppf(0.975, a, b)
        ci_lower.append(lower)
        ci_upper.append(upper)
    
    axes[1,1].fill_between(range(len(means)), ci_lower, ci_upper, 
                           alpha=0.3, label='95% 신용구간')
    axes[1,1].plot(means, label='사후 평균')
    axes[1,1].axhline(true_bias, color='red', linestyle='--', label=f'실제값 = {true_bias}')
    axes[1,1].set_xlabel('관측 횟수')
    axes[1,1].set_ylabel('확률')
    axes[1,1].set_title('신용구간의 수렴')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*50)

def main():
    """메인 함수 - 모든 베이지안 추론 시연"""
    print("="*60)
    print("베이지안 추론 (Bayesian Inference)")
    print("통계적 추론의 베이지안 접근법 종합 분석")
    print("="*60)
    
    # 1. 켤레 사전분포 분석
    demonstrate_conjugate_analysis()
    
    # 2. 베이지안 회귀 분석
    demonstrate_bayesian_regression()
    
    # 3. 베이지안 로지스틱 회귀
    demonstrate_bayesian_logistic_regression()
    
    # 4. 베이지안 계층 모델
    demonstrate_hierarchical_model()
    
    # 5. 베이지안 모델 선택
    demonstrate_model_comparison()
    
    # 6. 실제 응용 사례
    demonstrate_bayesian_applications()
    
    print("\n" + "="*60)
    print("베이지안 추론 분석 완료!")
    print("="*60)

if __name__ == "__main__":
    main()