"""
Day 73: 베이즈 모델링과 계층적 모델 (Bayesian Modeling and Hierarchical Models)

이 파일은 베이즈 모델링과 계층적 모델의 핵심 개념들을 Python으로 구현합니다.
주요 내용:
1. 계층적 베이즈 모델
2. 혼합 모델과 클러스터링
3. 베이즈 회귀 분석
4. 시계열 베이즈 분석
5. 생존분석 베이즈 접근
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.special import gammaln, logsumexp
from scipy.optimize import minimize
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs, load_iris
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class HierarchicalBayesianModel:
    """계층적 베이즈 모델 구현"""
    
    def __init__(self, data_groups):
        """
        Parameters:
        data_groups: list of arrays, 각 그룹의 데이터
        """
        self.data_groups = data_groups
        self.n_groups = len(data_groups)
        self.group_sizes = [len(group) for group in data_groups]
        self.total_n = sum(self.group_sizes)
        
    def normal_hierarchical_model(self, n_samples=1000, burnin=500):
        """
        정규 계층 모델 Gibbs 샘플링
        
        Model:
        y_ij | theta_i ~ N(theta_i, sigma^2)
        theta_i | mu, tau ~ N(mu, tau^2)
        mu ~ N(mu_0, sigma_0^2)
        sigma^2 ~ InverseGamma(a_sigma, b_sigma)
        tau^2 ~ InverseGamma(a_tau, b_tau)
        """
        # 하이퍼파라미터
        mu_0, sigma_0_sq = 0, 100
        a_sigma, b_sigma = 1, 1
        a_tau, b_tau = 1, 1
        
        # 초기값
        mu = 0
        sigma_sq = 1
        tau_sq = 1
        theta = [np.mean(group) for group in self.data_groups]
        
        # 결과 저장
        samples = {
            'mu': np.zeros(n_samples),
            'sigma_sq': np.zeros(n_samples),
            'tau_sq': np.zeros(n_samples),
            'theta': np.zeros((n_samples, self.n_groups))
        }
        
        for i in range(n_samples + burnin):
            # 1. theta_i 업데이트
            for j in range(self.n_groups):
                y_j = self.data_groups[j]
                n_j = len(y_j)
                
                # 정밀도 가중 평균
                precision_data = n_j / sigma_sq
                precision_prior = 1 / tau_sq
                precision_post = precision_data + precision_prior
                
                mean_post = (precision_data * np.mean(y_j) + precision_prior * mu) / precision_post
                var_post = 1 / precision_post
                
                theta[j] = np.random.normal(mean_post, np.sqrt(var_post))
            
            # 2. mu 업데이트
            precision_prior = 1 / sigma_0_sq
            precision_groups = self.n_groups / tau_sq
            precision_post = precision_prior + precision_groups
            
            mean_post = (precision_prior * mu_0 + precision_groups * np.mean(theta)) / precision_post
            var_post = 1 / precision_post
            
            mu = np.random.normal(mean_post, np.sqrt(var_post))
            
            # 3. sigma^2 업데이트
            sse = sum(np.sum((group - theta[j])**2) for j, group in enumerate(self.data_groups))
            a_post = a_sigma + self.total_n / 2
            b_post = b_sigma + sse / 2
            
            sigma_sq = 1 / np.random.gamma(a_post, 1/b_post)
            
            # 4. tau^2 업데이트
            ss_theta = np.sum((theta - mu)**2)
            a_post = a_tau + self.n_groups / 2
            b_post = b_tau + ss_theta / 2
            
            tau_sq = 1 / np.random.gamma(a_post, 1/b_post)
            
            # 샘플 저장 (burnin 이후)
            if i >= burnin:
                idx = i - burnin
                samples['mu'][idx] = mu
                samples['sigma_sq'][idx] = sigma_sq
                samples['tau_sq'][idx] = tau_sq
                samples['theta'][idx] = theta.copy()
        
        return samples
    
    def shrinkage_analysis(self, samples):
        """편집효과(shrinkage) 분석"""
        # 각 그룹의 표본 평균
        sample_means = [np.mean(group) for group in self.data_groups]
        
        # 사후 평균
        posterior_means = np.mean(samples['theta'], axis=0)
        grand_mean = np.mean(samples['mu'])
        
        # 편집 계수
        shrinkage_factors = []
        for j in range(self.n_groups):
            numerator = abs(sample_means[j] - grand_mean)
            denominator = abs(posterior_means[j] - grand_mean)
            if denominator > 0:
                shrinkage = 1 - denominator / numerator
            else:
                shrinkage = 1
            shrinkage_factors.append(shrinkage)
        
        return {
            'sample_means': sample_means,
            'posterior_means': posterior_means,
            'grand_mean': grand_mean,
            'shrinkage_factors': shrinkage_factors
        }

class BayesianMixtureModel:
    """베이즈 혼합 모델 구현"""
    
    def __init__(self, data, n_components):
        self.data = data
        self.n = len(data)
        self.K = n_components
        self.d = data.shape[1] if data.ndim > 1 else 1
        
    def gaussian_mixture_gibbs(self, n_samples=1000, burnin=500):
        """
        가우시안 혼합 모델 Gibbs 샘플링
        """
        # 하이퍼파라미터
        alpha = np.ones(self.K)  # 디리클레 농도
        mu_0 = np.zeros(self.d)
        kappa_0 = 1
        nu_0 = self.d + 1
        Psi_0 = np.eye(self.d)
        
        # 초기화
        z = np.random.randint(0, self.K, self.n)  # 클러스터 할당
        pi = np.random.dirichlet(alpha)
        mu = np.random.multivariate_normal(mu_0, np.eye(self.d), self.K)
        Sigma = np.array([np.eye(self.d) for _ in range(self.K)])
        
        # 결과 저장
        samples = {
            'z': np.zeros((n_samples, self.n), dtype=int),
            'pi': np.zeros((n_samples, self.K)),
            'mu': np.zeros((n_samples, self.K, self.d)),
            'Sigma': np.zeros((n_samples, self.K, self.d, self.d))
        }
        
        for iter in range(n_samples + burnin):
            # 1. 클러스터 할당 z 업데이트
            log_probs = np.zeros((self.n, self.K))
            for k in range(self.K):
                log_probs[:, k] = (np.log(pi[k] + 1e-10) + 
                                  self._log_multivariate_normal(self.data, mu[k], Sigma[k]))
            
            # 정규화 및 샘플링
            probs = np.exp(log_probs - logsumexp(log_probs, axis=1, keepdims=True))
            for i in range(self.n):
                z[i] = np.random.multinomial(1, probs[i]).argmax()
            
            # 2. 혼합 가중치 pi 업데이트
            counts = np.bincount(z, minlength=self.K)
            pi = np.random.dirichlet(alpha + counts)
            
            # 3. 평균과 공분산 업데이트
            for k in range(self.K):
                cluster_data = self.data[z == k]
                n_k = len(cluster_data)
                
                if n_k > 0:
                    # 충분통계량
                    x_bar_k = np.mean(cluster_data, axis=0)
                    S_k = np.sum([(x - x_bar_k)[:, None] @ (x - x_bar_k)[None, :] 
                                 for x in cluster_data], axis=0)
                    
                    # 사후 하이퍼파라미터
                    kappa_n = kappa_0 + n_k
                    nu_n = nu_0 + n_k
                    mu_n = (kappa_0 * mu_0 + n_k * x_bar_k) / kappa_n
                    Psi_n = (Psi_0 + S_k + 
                            (kappa_0 * n_k) / kappa_n * 
                            (x_bar_k - mu_0)[:, None] @ (x_bar_k - mu_0)[None, :])
                    
                    # 샘플링
                    Sigma[k] = stats.invwishart.rvs(nu_n, Psi_n)
                    mu[k] = np.random.multivariate_normal(mu_n, Sigma[k] / kappa_n)
                else:
                    # 빈 클러스터 처리
                    Sigma[k] = stats.invwishart.rvs(nu_0, Psi_0)
                    mu[k] = np.random.multivariate_normal(mu_0, Sigma[k] / kappa_0)
            
            # 샘플 저장
            if iter >= burnin:
                idx = iter - burnin
                samples['z'][idx] = z.copy()
                samples['pi'][idx] = pi.copy()
                samples['mu'][idx] = mu.copy()
                samples['Sigma'][idx] = Sigma.copy()
        
        return samples
    
    def _log_multivariate_normal(self, x, mu, Sigma):
        """다변수 정규분포의 로그 확률밀도"""
        try:
            d = len(mu)
            diff = x - mu
            inv_Sigma = np.linalg.inv(Sigma)
            log_det = np.linalg.slogdet(Sigma)[1]
            
            quad_form = np.sum((diff @ inv_Sigma) * diff, axis=1)
            log_prob = -0.5 * (d * np.log(2 * np.pi) + log_det + quad_form)
            return log_prob
        except:
            return np.full(len(x), -np.inf)

class BayesianRegression:
    """베이즈 회귀 분석"""
    
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.n, self.p = X.shape
        
    def linear_regression_conjugate(self, prior_mu=None, prior_Sigma=None, 
                                  prior_a=1, prior_b=1):
        """
        켤레 사전분포를 이용한 베이즈 선형회귀
        """
        if prior_mu is None:
            prior_mu = np.zeros(self.p)
        if prior_Sigma is None:
            prior_Sigma = 100 * np.eye(self.p)
        
        # 사후 하이퍼파라미터
        prior_inv_Sigma = np.linalg.inv(prior_Sigma)
        XtX = self.X.T @ self.X
        posterior_inv_Sigma = prior_inv_Sigma + XtX
        posterior_Sigma = np.linalg.inv(posterior_inv_Sigma)
        
        posterior_mu = posterior_Sigma @ (prior_inv_Sigma @ prior_mu + self.X.T @ self.y)
        
        # 오차 분산의 사후분포
        residuals = self.y - self.X @ posterior_mu
        posterior_a = prior_a + self.n / 2
        posterior_b = prior_b + 0.5 * (residuals.T @ residuals + 
                                      (posterior_mu - prior_mu).T @ prior_inv_Sigma @ 
                                      (posterior_mu - prior_mu))
        
        return {
            'posterior_mu': posterior_mu,
            'posterior_Sigma': posterior_Sigma,
            'posterior_a': posterior_a,
            'posterior_b': posterior_b
        }
    
    def bayesian_ridge_regression(self, n_samples=1000, alpha_a=1, alpha_b=1):
        """
        베이즈 능선회귀 (Gibbs 샘플링)
        """
        # 초기값
        beta = np.random.normal(0, 1, self.p)
        sigma_sq = 1
        alpha = 1
        
        # 결과 저장
        samples = {
            'beta': np.zeros((n_samples, self.p)),
            'sigma_sq': np.zeros(n_samples),
            'alpha': np.zeros(n_samples)
        }
        
        for i in range(n_samples):
            # 1. beta 업데이트
            Sigma_inv = (1/sigma_sq) * (self.X.T @ self.X) + alpha * np.eye(self.p)
            Sigma = np.linalg.inv(Sigma_inv)
            mu = (1/sigma_sq) * Sigma @ self.X.T @ self.y
            
            beta = np.random.multivariate_normal(mu, Sigma)
            
            # 2. sigma^2 업데이트
            residuals = self.y - self.X @ beta
            a_post = 1 + self.n / 2
            b_post = 1 + 0.5 * np.sum(residuals**2)
            
            sigma_sq = 1 / np.random.gamma(a_post, 1/b_post)
            
            # 3. alpha 업데이트
            a_post = alpha_a + self.p / 2
            b_post = alpha_b + 0.5 * np.sum(beta**2)
            
            alpha = np.random.gamma(a_post, 1/b_post)
            
            # 샘플 저장
            samples['beta'][i] = beta
            samples['sigma_sq'][i] = sigma_sq
            samples['alpha'][i] = alpha
        
        return samples
    
    def predict(self, X_new, samples):
        """예측분포 계산"""
        n_samples = len(samples['beta'])
        predictions = np.zeros((n_samples, len(X_new)))
        
        for i in range(n_samples):
            mean_pred = X_new @ samples['beta'][i]
            predictions[i] = np.random.normal(mean_pred, np.sqrt(samples['sigma_sq'][i]))
        
        return predictions

class BayesianTimeSeries:
    """베이즈 시계열 분석"""
    
    def __init__(self, data):
        self.data = np.array(data)
        self.n = len(data)
        
    def bayesian_ar_model(self, p=1, n_samples=1000):
        """
        베이즈 자기회귀 AR(p) 모델
        """
        # 디자인 행렬 구성
        X = np.column_stack([np.ones(self.n - p)] + 
                          [self.data[p-i-1:-i-1] for i in range(p)])
        y = self.data[p:]
        
        # 베이즈 선형회귀로 분석
        regression = BayesianRegression(X, y)
        posterior = regression.linear_regression_conjugate()
        
        # 샘플링
        samples = {
            'coeffs': np.zeros((n_samples, p + 1)),
            'sigma_sq': np.zeros(n_samples)
        }
        
        for i in range(n_samples):
            # sigma^2 샘플링
            sigma_sq = 1 / np.random.gamma(posterior['posterior_a'], 
                                          1 / posterior['posterior_b'])
            
            # 계수 샘플링
            coeffs = np.random.multivariate_normal(
                posterior['posterior_mu'], 
                sigma_sq * posterior['posterior_Sigma']
            )
            
            samples['coeffs'][i] = coeffs
            samples['sigma_sq'][i] = sigma_sq
        
        return samples
    
    def dynamic_linear_model(self, n_samples=1000):
        """
        동적 선형 모델 (로컬 레벨 모델)
        """
        # 초기값
        mu = np.zeros(self.n)
        sigma_obs_sq = 1
        sigma_state_sq = 1
        
        # 결과 저장
        samples = {
            'states': np.zeros((n_samples, self.n)),
            'sigma_obs_sq': np.zeros(n_samples),
            'sigma_state_sq': np.zeros(n_samples)
        }
        
        for i in range(n_samples):
            # 1. 상태 업데이트 (Forward-Backward 샘플링)
            mu = self._sample_states(self.data, sigma_obs_sq, sigma_state_sq)
            
            # 2. 관측 오차 분산 업데이트
            obs_residuals = self.data - mu
            a_post = 1 + self.n / 2
            b_post = 1 + 0.5 * np.sum(obs_residuals**2)
            sigma_obs_sq = 1 / np.random.gamma(a_post, 1/b_post)
            
            # 3. 상태 오차 분산 업데이트
            state_residuals = np.diff(mu)
            a_post = 1 + (self.n - 1) / 2
            b_post = 1 + 0.5 * np.sum(state_residuals**2)
            sigma_state_sq = 1 / np.random.gamma(a_post, 1/b_post)
            
            # 샘플 저장
            samples['states'][i] = mu
            samples['sigma_obs_sq'][i] = sigma_obs_sq
            samples['sigma_state_sq'][i] = sigma_state_sq
        
        return samples
    
    def _sample_states(self, y, sigma_obs_sq, sigma_state_sq):
        """상태 벡터 샘플링 (FFBS)"""
        n = len(y)
        
        # Forward pass (필터링)
        m = np.zeros(n)  # 필터링 평균
        C = np.zeros(n)  # 필터링 분산
        
        # 초기값
        m[0] = y[0]
        C[0] = sigma_obs_sq + sigma_state_sq
        
        for t in range(1, n):
            # 예측
            a_t = m[t-1]
            R_t = C[t-1] + sigma_state_sq
            
            # 업데이트
            f_t = y[t] - a_t
            Q_t = R_t + sigma_obs_sq
            A_t = R_t / Q_t
            
            m[t] = a_t + A_t * f_t
            C[t] = R_t - A_t * R_t
        
        # Backward pass (스무딩)
        theta = np.zeros(n)
        theta[-1] = np.random.normal(m[-1], np.sqrt(C[-1]))
        
        for t in range(n-2, -1, -1):
            h_t = C[t] / (C[t] + sigma_state_sq)
            m_t = h_t * theta[t+1] + (1 - h_t) * m[t]
            C_t = h_t * sigma_state_sq
            theta[t] = np.random.normal(m_t, np.sqrt(C_t))
        
        return theta

class BayesianSurvivalAnalysis:
    """베이즈 생존분석"""
    
    def __init__(self, times, events, covariates=None):
        self.times = np.array(times)
        self.events = np.array(events, dtype=bool)
        self.covariates = covariates
        self.n = len(times)
        
    def exponential_survival_model(self, n_samples=1000, prior_a=1, prior_b=1):
        """
        지수 생존 모델
        """
        # 충분통계량
        total_time = np.sum(self.times)
        n_events = np.sum(self.events)
        
        # 사후 하이퍼파라미터
        posterior_a = prior_a + n_events
        posterior_b = prior_b + total_time
        
        # 샘플링
        lambda_samples = np.random.gamma(posterior_a, 1/posterior_b, n_samples)
        
        return {
            'lambda': lambda_samples,
            'posterior_a': posterior_a,
            'posterior_b': posterior_b
        }
    
    def weibull_survival_model(self, n_samples=1000, burnin=500):
        """
        와이불 생존 모델 (메트로폴리스-헤이스팅스)
        """
        # 초기값
        alpha = 1
        beta = 1
        
        # 결과 저장
        samples = {
            'alpha': np.zeros(n_samples),
            'beta': np.zeros(n_samples)
        }
        
        # 제안 분포 표준편차
        alpha_sd = 0.1
        beta_sd = 0.1
        
        accept_alpha = 0
        accept_beta = 0
        
        for i in range(n_samples + burnin):
            # Alpha 업데이트
            alpha_new = np.random.normal(alpha, alpha_sd)
            if alpha_new > 0:
                log_ratio = (self._weibull_log_likelihood(alpha_new, beta) - 
                           self._weibull_log_likelihood(alpha, beta))
                if np.log(np.random.random()) < log_ratio:
                    alpha = alpha_new
                    if i >= burnin:
                        accept_alpha += 1
            
            # Beta 업데이트
            beta_new = np.random.normal(beta, beta_sd)
            if beta_new > 0:
                log_ratio = (self._weibull_log_likelihood(alpha, beta_new) - 
                           self._weibull_log_likelihood(alpha, beta))
                if np.log(np.random.random()) < log_ratio:
                    beta = beta_new
                    if i >= burnin:
                        accept_beta += 1
            
            # 샘플 저장
            if i >= burnin:
                idx = i - burnin
                samples['alpha'][idx] = alpha
                samples['beta'][idx] = beta
        
        print(f"수용률 - Alpha: {accept_alpha/n_samples:.3f}, Beta: {accept_beta/n_samples:.3f}")
        return samples
    
    def _weibull_log_likelihood(self, alpha, beta):
        """와이불 분포 로그우도"""
        log_likelihood = 0
        
        for i in range(self.n):
            t = self.times[i]
            
            if self.events[i]:  # 사건 발생
                log_likelihood += (np.log(alpha) - alpha * np.log(beta) + 
                                 (alpha - 1) * np.log(t) - (t/beta)**alpha)
            else:  # 중도절단
                log_likelihood += -(t/beta)**alpha
        
        # 사전분포 (gamma)
        log_likelihood += (1 - 1) * np.log(alpha) - 1 * alpha  # Gamma(1,1)
        log_likelihood += (1 - 1) * np.log(beta) - 1 * beta    # Gamma(1,1)
        
        return log_likelihood

# 데모 및 시각화 함수들
def demonstrate_hierarchical_model():
    """계층적 모델 데모"""
    print("=== 계층적 베이즈 모델 데모 ===")
    
    # 8개 학교 데이터 (유명한 예제)
    school_effects = [28, 8, -3, 7, -1, 1, 18, 12]
    school_ses = [15, 10, 16, 11, 9, 11, 10, 18]
    
    # 각 학교에서 가상 학생 데이터 생성
    np.random.seed(42)
    school_data = []
    for i in range(8):
        n_students = np.random.randint(20, 50)
        student_scores = np.random.normal(school_effects[i], school_ses[i], n_students)
        school_data.append(student_scores)
    
    # 계층적 모델 적합
    model = HierarchicalBayesianModel(school_data)
    samples = model.normal_hierarchical_model(n_samples=2000, burnin=1000)
    
    # 편집효과 분석
    shrinkage = model.shrinkage_analysis(samples)
    
    # 결과 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 사후분포 추적
    axes[0,0].plot(samples['mu'][:1000])
    axes[0,0].set_title('Grand Mean (μ) Trace')
    axes[0,0].set_xlabel('Iteration')
    axes[0,0].set_ylabel('μ')
    
    axes[0,1].plot(samples['tau_sq'][:1000])
    axes[0,1].set_title('Between-school Variance (τ²) Trace')
    axes[0,1].set_xlabel('Iteration')
    axes[0,1].set_ylabel('τ²')
    
    # 2. 학교 효과 비교
    x_pos = range(8)
    axes[1,0].scatter(x_pos, shrinkage['sample_means'], 
                     color='red', label='Sample means', alpha=0.7, s=60)
    axes[1,0].scatter(x_pos, shrinkage['posterior_means'], 
                     color='blue', label='Posterior means', alpha=0.7, s=60)
    axes[1,0].axhline(y=shrinkage['grand_mean'], color='green', 
                     linestyle='--', label='Grand mean')
    
    for i in range(8):
        axes[1,0].plot([i, i], [shrinkage['sample_means'][i], 
                               shrinkage['posterior_means'][i]], 
                      'k-', alpha=0.5)
    
    axes[1,0].set_title('Shrinkage Effect')
    axes[1,0].set_xlabel('School')
    axes[1,0].set_ylabel('Effect')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # 3. 편집계수
    axes[1,1].bar(x_pos, shrinkage['shrinkage_factors'], alpha=0.7)
    axes[1,1].set_title('Shrinkage Factors')
    axes[1,1].set_xlabel('School')
    axes[1,1].set_ylabel('Shrinkage Factor')
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 수치 결과 출력
    print(f"\n전체 평균 (Grand Mean): {shrinkage['grand_mean']:.3f}")
    print(f"Between-school SD: {np.sqrt(np.mean(samples['tau_sq'])):.3f}")
    print(f"Within-school SD: {np.sqrt(np.mean(samples['sigma_sq'])):.3f}")
    
    print("\n학교별 결과:")
    for i in range(8):
        print(f"학교 {i+1}: 표본평균={shrinkage['sample_means'][i]:6.2f}, "
              f"사후평균={shrinkage['posterior_means'][i]:6.2f}, "
              f"편집계수={shrinkage['shrinkage_factors'][i]:.3f}")

def demonstrate_mixture_model():
    """혼합 모델 데모"""
    print("\n=== 베이즈 혼합 모델 데모 ===")
    
    # Iris 데이터 사용
    iris = load_iris()
    X = iris.data[:, :2]  # 처음 두 특성만 사용
    true_labels = iris.target
    
    # 베이즈 혼합 모델 적합
    model = BayesianMixtureModel(X, n_components=3)
    samples = model.gaussian_mixture_gibbs(n_samples=1000, burnin=500)
    
    # 클러스터 할당 확률 계산
    cluster_probs = np.mean(samples['z'], axis=0)
    predicted_labels = np.argmax(np.mean(np.eye(3)[samples['z']], axis=0), axis=1)
    
    # 결과 시각화
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. 원본 데이터
    scatter1 = axes[0].scatter(X[:, 0], X[:, 1], c=true_labels, 
                              cmap='viridis', alpha=0.7)
    axes[0].set_title('True Labels')
    axes[0].set_xlabel('Sepal Length')
    axes[0].set_ylabel('Sepal Width')
    
    # 2. 예측 클러스터
    scatter2 = axes[1].scatter(X[:, 0], X[:, 1], c=predicted_labels, 
                              cmap='viridis', alpha=0.7)
    axes[1].set_title('Bayesian Mixture Clustering')
    axes[1].set_xlabel('Sepal Length')
    axes[1].set_ylabel('Sepal Width')
    
    # 3. 혼합 가중치 변화
    for k in range(3):
        axes[2].plot(samples['pi'][:, k], label=f'Component {k+1}')
    axes[2].set_title('Mixing Weights Evolution')
    axes[2].set_xlabel('Iteration')
    axes[2].set_ylabel('Weight')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 정확도 계산
    from sklearn.metrics import adjusted_rand_score
    ari = adjusted_rand_score(true_labels, predicted_labels)
    print(f"\nAdjusted Rand Index: {ari:.3f}")
    
    # 사후 혼합 가중치
    posterior_weights = np.mean(samples['pi'], axis=0)
    print(f"사후 혼합 가중치: {posterior_weights}")

def demonstrate_bayesian_regression():
    """베이즈 회귀 데모"""
    print("\n=== 베이즈 회귀 분석 데모 ===")
    
    # 합성 데이터 생성
    np.random.seed(42)
    n = 100
    p = 5
    X = np.random.randn(n, p)
    true_beta = np.array([2, -1, 0.5, 0, -0.8])
    y = X @ true_beta + 0.5 * np.random.randn(n)
    
    # 베이즈 회귀 모델
    model = BayesianRegression(X, y)
    
    # 1. 켤레 사전분포 분석
    posterior = model.linear_regression_conjugate()
    
    # 2. 베이즈 능선회귀
    ridge_samples = model.bayesian_ridge_regression(n_samples=2000)
    
    # 결과 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 회귀계수 비교
    posterior_mean = posterior['posterior_mu']
    ridge_mean = np.mean(ridge_samples['beta'], axis=0)
    
    x_pos = range(p)
    width = 0.25
    
    axes[0,0].bar([x - width for x in x_pos], true_beta, width, 
                 label='True', alpha=0.7)
    axes[0,0].bar(x_pos, posterior_mean, width, 
                 label='Conjugate Bayes', alpha=0.7)
    axes[0,0].bar([x + width for x in x_pos], ridge_mean, width, 
                 label='Bayesian Ridge', alpha=0.7)
    axes[0,0].set_title('Coefficient Comparison')
    axes[0,0].set_xlabel('Coefficient')
    axes[0,0].set_ylabel('Value')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Ridge 회귀계수 추적
    for i in range(p):
        axes[0,1].plot(ridge_samples['beta'][:1000, i], label=f'β{i+1}')
    axes[0,1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[0,1].set_title('Ridge Coefficients Trace')
    axes[0,1].set_xlabel('Iteration')
    axes[0,1].set_ylabel('Coefficient Value')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 정규화 매개변수
    axes[0,2].plot(ridge_samples['alpha'][:1000])
    axes[0,2].set_title('Regularization Parameter (α)')
    axes[0,2].set_xlabel('Iteration')
    axes[0,2].set_ylabel('α')
    axes[0,2].grid(True, alpha=0.3)
    
    # 회귀계수 사후분포
    for i in range(min(3, p)):
        axes[1,i].hist(ridge_samples['beta'][:, i], bins=50, alpha=0.7, density=True)
        axes[1,i].axvline(true_beta[i], color='red', linestyle='--', 
                         label=f'True β{i+1}')
        axes[1,i].axvline(ridge_mean[i], color='blue', linestyle='-', 
                         label=f'Posterior Mean')
        axes[1,i].set_title(f'Posterior Distribution of β{i+1}')
        axes[1,i].set_xlabel('Value')
        axes[1,i].set_ylabel('Density')
        axes[1,i].legend()
        axes[1,i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 예측 성능
    X_test = np.random.randn(20, p)
    y_test = X_test @ true_beta + 0.5 * np.random.randn(20)
    
    predictions = model.predict(X_test, ridge_samples)
    pred_mean = np.mean(predictions, axis=0)
    pred_std = np.std(predictions, axis=0)
    
    mse = np.mean((pred_mean - y_test)**2)
    print(f"\n예측 MSE: {mse:.4f}")
    print(f"예측 표준편차 평균: {np.mean(pred_std):.4f}")

def demonstrate_time_series():
    """시계열 베이즈 분석 데모"""
    print("\n=== 베이즈 시계열 분석 데모 ===")
    
    # AR(2) 데이터 생성
    np.random.seed(42)
    n = 200
    true_phi = [0.5, 0.7, -0.2]  # [절편, φ1, φ2]
    true_sigma = 1.0
    
    y = np.zeros(n)
    y[0] = np.random.normal(0, true_sigma)
    y[1] = np.random.normal(true_phi[0] + true_phi[1] * y[0], true_sigma)
    
    for t in range(2, n):
        mean = true_phi[0] + true_phi[1] * y[t-1] + true_phi[2] * y[t-2]
        y[t] = np.random.normal(mean, true_sigma)
    
    # 베이즈 AR 모델
    ts_model = BayesianTimeSeries(y)
    ar_samples = ts_model.bayesian_ar_model(p=2, n_samples=2000)
    
    # 동적 선형 모델
    dlm_samples = ts_model.dynamic_linear_model(n_samples=1000)
    
    # 결과 시각화
    fig, axes = plt.subplots(3, 2, figsize=(15, 15))
    
    # 1. 원본 시계열
    axes[0,0].plot(y)
    axes[0,0].set_title('Original Time Series')
    axes[0,0].set_xlabel('Time')
    axes[0,0].set_ylabel('Value')
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. AR 계수 추적
    coeff_names = ['Intercept', 'φ₁', 'φ₂']
    for i in range(3):
        axes[0,1].plot(ar_samples['coeffs'][:1000, i], label=coeff_names[i])
        axes[0,1].axhline(y=true_phi[i], color='red', linestyle='--', alpha=0.7)
    axes[0,1].set_title('AR Coefficients Trace')
    axes[0,1].set_xlabel('Iteration')
    axes[0,1].set_ylabel('Coefficient Value')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. AR 계수 사후분포
    for i in range(3):
        if i < 2:
            axes[1,i].hist(ar_samples['coeffs'][:, i+1], bins=50, alpha=0.7, density=True)
            axes[1,i].axvline(true_phi[i+1], color='red', linestyle='--', 
                             label=f'True {coeff_names[i+1]}')
            axes[1,i].set_title(f'Posterior of {coeff_names[i+1]}')
            axes[1,i].set_xlabel('Value')
            axes[1,i].set_ylabel('Density')
            axes[1,i].legend()
            axes[1,i].grid(True, alpha=0.3)
    
    # 4. 동적 선형 모델 결과
    state_mean = np.mean(dlm_samples['states'], axis=0)
    state_lower = np.percentile(dlm_samples['states'], 2.5, axis=0)
    state_upper = np.percentile(dlm_samples['states'], 97.5, axis=0)
    
    time_points = range(len(y))
    axes[2,0].plot(time_points, y, 'o-', alpha=0.6, label='Observed', markersize=3)
    axes[2,0].plot(time_points, state_mean, 'r-', label='State Mean')
    axes[2,0].fill_between(time_points, state_lower, state_upper, 
                          alpha=0.3, color='red', label='95% CI')
    axes[2,0].set_title('Dynamic Linear Model')
    axes[2,0].set_xlabel('Time')
    axes[2,0].set_ylabel('Value')
    axes[2,0].legend()
    axes[2,0].grid(True, alpha=0.3)
    
    # 5. 분산 성분
    obs_var_mean = np.mean(dlm_samples['sigma_obs_sq'])
    state_var_mean = np.mean(dlm_samples['sigma_state_sq'])
    
    variances = ['Observation', 'State']
    var_values = [obs_var_mean, state_var_mean]
    
    axes[2,1].bar(variances, var_values, alpha=0.7)
    axes[2,1].set_title('Variance Components')
    axes[2,1].set_ylabel('Variance')
    axes[2,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 수치 결과
    ar_coeff_mean = np.mean(ar_samples['coeffs'], axis=0)
    ar_coeff_std = np.std(ar_samples['coeffs'], axis=0)
    
    print("\nAR 모델 계수 추정:")
    for i, name in enumerate(coeff_names):
        print(f"{name}: 참값={true_phi[i]:.3f}, "
              f"추정값={ar_coeff_mean[i]:.3f} ± {ar_coeff_std[i]:.3f}")
    
    print(f"\n동적 선형 모델:")
    print(f"관측 분산: {obs_var_mean:.3f}")
    print(f"상태 분산: {state_var_mean:.3f}")

def demonstrate_survival_analysis():
    """베이즈 생존분석 데모"""
    print("\n=== 베이즈 생존분석 데모 ===")
    
    # 생존 데이터 생성
    np.random.seed(42)
    n = 100
    true_lambda = 0.1  # 지수분포 모수
    true_alpha, true_beta = 2.0, 10.0  # 와이불 매개변수
    
    # 지수분포 데이터
    exp_times = np.random.exponential(1/true_lambda, n)
    exp_events = np.random.binomial(1, 0.8, n).astype(bool)  # 80% 사건 발생
    
    # 와이불분포 데이터  
    weib_times = np.random.weibull(true_alpha, n) * true_beta
    weib_events = np.random.binomial(1, 0.8, n).astype(bool)
    
    # 베이즈 생존분석
    exp_model = BayesianSurvivalAnalysis(exp_times, exp_events)
    weib_model = BayesianSurvivalAnalysis(weib_times, weib_events)
    
    # 지수 모델 분석
    exp_results = exp_model.exponential_survival_model(n_samples=5000)
    
    # 와이불 모델 분석
    weib_results = weib_model.weibull_survival_model(n_samples=2000, burnin=1000)
    
    # 결과 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. 지수 모델 - 람다 사후분포
    axes[0,0].hist(exp_results['lambda'], bins=50, alpha=0.7, density=True)
    axes[0,0].axvline(true_lambda, color='red', linestyle='--', label='True λ')
    axes[0,0].axvline(np.mean(exp_results['lambda']), color='blue', 
                     linestyle='-', label='Posterior Mean')
    axes[0,0].set_title('Exponential Model: λ Posterior')
    axes[0,0].set_xlabel('λ')
    axes[0,0].set_ylabel('Density')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. 지수 모델 - 생존함수
    t_grid = np.linspace(0, 50, 100)
    survival_samples = np.exp(-np.outer(exp_results['lambda'], t_grid))
    survival_mean = np.mean(survival_samples, axis=0)
    survival_lower = np.percentile(survival_samples, 2.5, axis=0)
    survival_upper = np.percentile(survival_samples, 97.5, axis=0)
    true_survival = np.exp(-true_lambda * t_grid)
    
    axes[0,1].plot(t_grid, true_survival, 'r--', label='True S(t)', linewidth=2)
    axes[0,1].plot(t_grid, survival_mean, 'b-', label='Posterior Mean')
    axes[0,1].fill_between(t_grid, survival_lower, survival_upper, 
                          alpha=0.3, color='blue', label='95% CI')
    axes[0,1].set_title('Exponential Model: Survival Function')
    axes[0,1].set_xlabel('Time')
    axes[0,1].set_ylabel('S(t)')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. 와이불 모델 - 매개변수 추적
    axes[0,2].plot(weib_results['alpha'][:1000], label='α')
    axes[0,2].plot(weib_results['beta'][:1000], label='β')
    axes[0,2].axhline(y=true_alpha, color='red', linestyle='--', alpha=0.7)
    axes[0,2].axhline(y=true_beta, color='orange', linestyle='--', alpha=0.7)
    axes[0,2].set_title('Weibull Model: Parameter Traces')
    axes[0,2].set_xlabel('Iteration')
    axes[0,2].set_ylabel('Parameter Value')
    axes[0,2].legend()
    axes[0,2].grid(True, alpha=0.3)
    
    # 4. 와이불 알파 사후분포
    axes[1,0].hist(weib_results['alpha'], bins=50, alpha=0.7, density=True)
    axes[1,0].axvline(true_alpha, color='red', linestyle='--', label='True α')
    axes[1,0].axvline(np.mean(weib_results['alpha']), color='blue', 
                     linestyle='-', label='Posterior Mean')
    axes[1,0].set_title('Weibull Model: α Posterior')
    axes[1,0].set_xlabel('α')
    axes[1,0].set_ylabel('Density')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # 5. 와이불 베타 사후분포
    axes[1,1].hist(weib_results['beta'], bins=50, alpha=0.7, density=True)
    axes[1,1].axvline(true_beta, color='red', linestyle='--', label='True β')
    axes[1,1].axvline(np.mean(weib_results['beta']), color='blue', 
                     linestyle='-', label='Posterior Mean')
    axes[1,1].set_title('Weibull Model: β Posterior')
    axes[1,1].set_xlabel('β')
    axes[1,1].set_ylabel('Density')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    # 6. 와이불 위험함수
    alpha_mean = np.mean(weib_results['alpha'])
    beta_mean = np.mean(weib_results['beta'])
    
    hazard_samples = np.array([
        (alpha / beta) * (t_grid / beta)**(alpha - 1)
        for alpha, beta in zip(weib_results['alpha'][::10], weib_results['beta'][::10])
    ])
    hazard_mean = np.mean(hazard_samples, axis=0)
    hazard_lower = np.percentile(hazard_samples, 2.5, axis=0)
    hazard_upper = np.percentile(hazard_samples, 97.5, axis=0)
    true_hazard = (true_alpha / true_beta) * (t_grid / true_beta)**(true_alpha - 1)
    
    axes[1,2].plot(t_grid, true_hazard, 'r--', label='True h(t)', linewidth=2)
    axes[1,2].plot(t_grid, hazard_mean, 'b-', label='Posterior Mean')
    axes[1,2].fill_between(t_grid, hazard_lower, hazard_upper, 
                          alpha=0.3, color='blue', label='95% CI')
    axes[1,2].set_title('Weibull Model: Hazard Function')
    axes[1,2].set_xlabel('Time')
    axes[1,2].set_ylabel('h(t)')
    axes[1,2].legend()
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 수치 결과
    print(f"\n지수 모델:")
    print(f"λ 참값: {true_lambda:.3f}")
    print(f"λ 추정값: {np.mean(exp_results['lambda']):.3f} ± {np.std(exp_results['lambda']):.3f}")
    
    print(f"\n와이불 모델:")
    print(f"α 참값: {true_alpha:.3f}, 추정값: {np.mean(weib_results['alpha']):.3f} ± {np.std(weib_results['alpha']):.3f}")
    print(f"β 참값: {true_beta:.3f}, 추정값: {np.mean(weib_results['beta']):.3f} ± {np.std(weib_results['beta']):.3f}")

if __name__ == "__main__":
    print("Day 73: 베이즈 모델링과 계층적 모델")
    print("="*50)
    
    # 모든 데모 실행
    demonstrate_hierarchical_model()
    demonstrate_mixture_model()
    demonstrate_bayesian_regression()
    demonstrate_time_series()
    demonstrate_survival_analysis()
    
    print("\n" + "="*50)
    print("Day 73 완료: 베이즈 모델링과 계층적 모델")
    print("다음: Day 74 - 베이즈 비모수 방법")