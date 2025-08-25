"""
Day 75: 베이즈 의사결정 이론 (Bayesian Decision Theory)

이 파일은 베이즈 의사결정 이론의 핵심 개념들을 Python으로 구현합니다.
주요 내용:
1. 효용함수와 손실함수
2. 베이즈 위험과 최적 의사결정
3. 순차적 의사결정
4. 밴딧 문제와 톰슨 샘플링
5. 능동 학습
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.special import gammaln, digamma
from scipy.optimize import minimize_scalar, minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class BayesianDecisionTheory:
    """베이즈 의사결정 이론 구현"""
    
    def __init__(self):
        pass
    
    def quadratic_loss(self, theta, action):
        """제곱 손실 함수"""
        return (theta - action)**2
    
    def absolute_loss(self, theta, action):
        """절대값 손실 함수"""
        return np.abs(theta - action)
    
    def zero_one_loss(self, theta, action):
        """0-1 손실 함수"""
        return (theta != action).astype(float)
    
    def asymmetric_loss(self, theta, action, c1=1, c2=2):
        """비대칭 손실 함수"""
        diff = action - theta
        return np.where(diff > 0, c1 * diff, -c2 * diff)
    
    def bayes_risk(self, posterior_samples, action, loss_func):
        """베이즈 위험 계산"""
        losses = [loss_func(theta, action) for theta in posterior_samples]
        return np.mean(losses)
    
    def optimal_action(self, posterior_samples, loss_func, action_space=None):
        """최적 베이즈 행동 찾기"""
        if action_space is None:
            # 연속 행동 공간: 수치적 최적화
            if loss_func == self.quadratic_loss:
                return np.mean(posterior_samples)  # 사후 평균
            elif loss_func == self.absolute_loss:
                return np.median(posterior_samples)  # 사후 중위수
            else:
                # 수치적 최적화
                def objective(a):
                    return self.bayes_risk(posterior_samples, a, loss_func)
                
                result = minimize_scalar(objective, 
                                       bounds=(np.min(posterior_samples) - 1, 
                                              np.max(posterior_samples) + 1),
                                       method='bounded')
                return result.x
        else:
            # 이산 행동 공간
            best_action = None
            best_risk = float('inf')
            
            for action in action_space:
                risk = self.bayes_risk(posterior_samples, action, loss_func)
                if risk < best_risk:
                    best_risk = risk
                    best_action = action
            
            return best_action
    
    def expected_utility(self, posterior_samples, action, utility_func):
        """기댓 효용 계산"""
        utilities = [utility_func(theta, action) for theta in posterior_samples]
        return np.mean(utilities)

class BayesianHypothesisTest:
    """베이즈 가설 검정"""
    
    def __init__(self, h0_prior=0.5):
        self.h0_prior = h0_prior
        self.h1_prior = 1 - h0_prior
    
    def bayes_factor(self, data, likelihood_h0, likelihood_h1):
        """베이즈 인자 계산"""
        marginal_h0 = np.prod([likelihood_h0(x) for x in data])
        marginal_h1 = np.prod([likelihood_h1(x) for x in data])
        
        if marginal_h0 == 0:
            return np.inf if marginal_h1 > 0 else 1
        
        return marginal_h1 / marginal_h0
    
    def posterior_probabilities(self, bayes_factor):
        """사후 확률 계산"""
        denominator = self.h0_prior + self.h1_prior * bayes_factor
        p_h0_post = self.h0_prior / denominator
        p_h1_post = self.h1_prior * bayes_factor / denominator
        
        return p_h0_post, p_h1_post
    
    def decision_rule(self, bayes_factor, loss_matrix):
        """의사결정 규칙 (손실 행렬 기반)"""
        # loss_matrix: [[L00, L01], [L10, L11]]
        # L_ij = 가설 j가 참일 때 가설 i를 수용하는 손실
        
        L00, L01 = loss_matrix[0]
        L10, L11 = loss_matrix[1]
        
        p_h0_post, p_h1_post = self.posterior_probabilities(bayes_factor)
        
        # H0 수용시 기댓 손실
        expected_loss_h0 = L00 * p_h0_post + L01 * p_h1_post
        
        # H1 수용시 기댓 손실
        expected_loss_h1 = L10 * p_h0_post + L11 * p_h1_post
        
        if expected_loss_h0 <= expected_loss_h1:
            return 'H0', expected_loss_h0
        else:
            return 'H1', expected_loss_h1

class SequentialDecision:
    """순차적 의사결정"""
    
    def __init__(self, observation_cost=0.1):
        self.observation_cost = observation_cost
        self.history = []
    
    def value_of_information(self, prior_uncertainty, posterior_uncertainty):
        """정보의 가치 계산 (엔트로피 기반)"""
        return prior_uncertainty - posterior_uncertainty
    
    def stopping_rule(self, current_uncertainty, threshold=0.1):
        """정지 규칙"""
        return current_uncertainty < threshold
    
    def myopic_strategy(self, posterior_samples, loss_func, continue_cost):
        """근시안적 전략"""
        # 현재 중단시 최적 행동의 위험
        current_action = self.optimal_action_from_samples(posterior_samples, loss_func)
        current_risk = np.mean([loss_func(theta, current_action) for theta in posterior_samples])
        
        # 정보 수집 가치 추정 (단순화)
        uncertainty = np.var(posterior_samples)
        expected_risk_reduction = uncertainty * 0.1  # 휴리스틱
        
        # 계속할 가치
        continue_value = expected_risk_reduction - continue_cost
        
        return continue_value > 0
    
    def optimal_action_from_samples(self, samples, loss_func):
        """샘플에서 최적 행동 계산"""
        if loss_func.__name__ == 'quadratic_loss':
            return np.mean(samples)
        elif loss_func.__name__ == 'absolute_loss':
            return np.median(samples)
        else:
            # 수치적 최적화
            def objective(a):
                return np.mean([loss_func(theta, a) for theta in samples])
            
            result = minimize_scalar(objective, 
                                   bounds=(np.min(samples) - 1, np.max(samples) + 1),
                                   method='bounded')
            return result.x

class MultiArmedBandit:
    """다중 무장 밴딧 문제"""
    
    def __init__(self, true_means, true_vars=None):
        self.K = len(true_means)
        self.true_means = np.array(true_means)
        self.true_vars = np.array(true_vars) if true_vars is not None else np.ones(self.K)
        
        # 베타-베르누이 모델용 (0-1 보상)
        self.alpha = np.ones(self.K)  # 성공 + 1
        self.beta = np.ones(self.K)   # 실패 + 1
        
        # 가우시안 모델용 (연속 보상)
        self.mu_prior = np.zeros(self.K)
        self.sigma_prior = np.ones(self.K)
        self.n_obs = np.zeros(self.K)
        self.sum_rewards = np.zeros(self.K)
        
        self.model_type = 'bernoulli'  # 'bernoulli' or 'gaussian'
    
    def set_model_type(self, model_type):
        """모델 타입 설정"""
        self.model_type = model_type
    
    def get_reward(self, arm):
        """팔에서 보상 받기"""
        if self.model_type == 'bernoulli':
            return np.random.binomial(1, self.true_means[arm])
        else:  # gaussian
            return np.random.normal(self.true_means[arm], np.sqrt(self.true_vars[arm]))
    
    def update_posterior(self, arm, reward):
        """사후분포 업데이트"""
        if self.model_type == 'bernoulli':
            if reward == 1:
                self.alpha[arm] += 1
            else:
                self.beta[arm] += 1
        else:  # gaussian
            self.n_obs[arm] += 1
            self.sum_rewards[arm] += reward
    
    def thompson_sampling(self):
        """톰슨 샘플링"""
        if self.model_type == 'bernoulli':
            # 베타 분포에서 샘플링
            samples = np.random.beta(self.alpha, self.beta)
        else:  # gaussian
            # 사후분포에서 샘플링 (켤레 사전분포 가정)
            samples = np.zeros(self.K)
            for k in range(self.K):
                if self.n_obs[k] > 0:
                    posterior_mean = self.sum_rewards[k] / self.n_obs[k]
                    posterior_var = self.true_vars[k] / self.n_obs[k]  # 분산 알려짐 가정
                    samples[k] = np.random.normal(posterior_mean, np.sqrt(posterior_var))
                else:
                    samples[k] = np.random.normal(self.mu_prior[k], self.sigma_prior[k])
        
        return np.argmax(samples)
    
    def ucb(self, t, c=1):
        """Upper Confidence Bound"""
        if self.model_type == 'bernoulli':
            # 베타 분포의 상위 신뢰구간
            means = self.alpha / (self.alpha + self.beta)
            n_pulls = self.alpha + self.beta - 2
            
            # Wilson 점수 구간 또는 간단한 근사
            ucb_values = means + c * np.sqrt(2 * np.log(t) / np.maximum(n_pulls, 1))
        else:  # gaussian
            means = np.zeros(self.K)
            ucb_values = np.zeros(self.K)
            
            for k in range(self.K):
                if self.n_obs[k] > 0:
                    means[k] = self.sum_rewards[k] / self.n_obs[k]
                    ucb_values[k] = means[k] + c * np.sqrt(2 * np.log(t) / self.n_obs[k])
                else:
                    ucb_values[k] = float('inf')  # 미관측 팔에 높은 우선순위
        
        return np.argmax(ucb_values)
    
    def epsilon_greedy(self, epsilon=0.1):
        """ε-탐욕 알고리즘"""
        if np.random.random() < epsilon:
            return np.random.randint(0, self.K)  # 탐험
        else:
            # 활용
            if self.model_type == 'bernoulli':
                means = self.alpha / (self.alpha + self.beta)
            else:  # gaussian
                means = np.zeros(self.K)
                for k in range(self.K):
                    if self.n_obs[k] > 0:
                        means[k] = self.sum_rewards[k] / self.n_obs[k]
                    else:
                        means[k] = self.mu_prior[k]
            
            return np.argmax(means)
    
    def regret(self, selected_arms, rewards):
        """후회 계산"""
        optimal_mean = np.max(self.true_means)
        cumulative_regret = []
        total_regret = 0
        
        for t, (arm, reward) in enumerate(zip(selected_arms, rewards)):
            instant_regret = optimal_mean - self.true_means[arm]
            total_regret += instant_regret
            cumulative_regret.append(total_regret)
        
        return cumulative_regret

class ActiveLearning:
    """능동 학습"""
    
    def __init__(self, model, initial_data=None):
        self.model = model
        self.X_train = initial_data[0] if initial_data else np.array([]).reshape(0, -1)
        self.y_train = initial_data[1] if initial_data else np.array([])
        
    def uncertainty_sampling(self, X_pool, method='entropy'):
        """불확실성 기반 샘플링"""
        if hasattr(self.model, 'predict_proba'):
            # 분류 문제
            if len(self.X_train) > 0:
                probs = self.model.predict_proba(X_pool)
            else:
                # 초기 상태: 랜덤 선택
                return np.random.randint(len(X_pool))
            
            if method == 'entropy':
                # 엔트로피 기반
                entropy = -np.sum(probs * np.log(probs + 1e-10), axis=1)
                return np.argmax(entropy)
            elif method == 'margin':
                # 마진 기반 (가장 확신 없는 예측)
                sorted_probs = np.sort(probs, axis=1)
                margin = sorted_probs[:, -1] - sorted_probs[:, -2]
                return np.argmin(margin)
            elif method == 'least_confident':
                # 가장 확신도가 낮은 점
                max_probs = np.max(probs, axis=1)
                return np.argmin(max_probs)
        
        else:
            # 회귀 문제 (가우시안 과정 등)
            if hasattr(self.model, 'predict') and len(self.X_train) > 0:
                try:
                    _, std = self.model.predict(X_pool, return_std=True)
                    return np.argmax(std)
                except:
                    return np.random.randint(len(X_pool))
            else:
                return np.random.randint(len(X_pool))
    
    def query_by_committee(self, X_pool, committee, method='vote_entropy'):
        """위원회 기반 쿼리"""
        if method == 'vote_entropy':
            # 투표 엔트로피
            predictions = np.array([model.predict(X_pool) for model in committee])
            
            # 각 점에 대한 클래스별 투표 계산
            n_classes = len(np.unique(self.y_train)) if len(self.y_train) > 0 else 2
            vote_entropies = []
            
            for i in range(len(X_pool)):
                votes = predictions[:, i]
                vote_counts = np.bincount(votes, minlength=n_classes)
                vote_probs = vote_counts / len(committee)
                entropy = -np.sum(vote_probs * np.log(vote_probs + 1e-10))
                vote_entropies.append(entropy)
            
            return np.argmax(vote_entropies)
        
        elif method == 'disagreement':
            # 의견 불일치
            predictions = np.array([model.predict(X_pool) for model in committee])
            disagreements = []
            
            for i in range(len(X_pool)):
                votes = predictions[:, i]
                disagreement = 1 - np.max(np.bincount(votes)) / len(committee)
                disagreements.append(disagreement)
            
            return np.argmax(disagreements)
    
    def expected_model_change(self, X_pool):
        """예상 모델 변화 기반 샘플링"""
        if not hasattr(self.model, 'predict_proba') or len(self.X_train) == 0:
            return np.random.randint(len(X_pool))
        
        current_probs = self.model.predict_proba(X_pool)
        model_changes = []
        
        for i in range(len(X_pool)):
            # 각 가능한 레이블에 대해 모델 변화 계산
            expected_change = 0
            
            for label in range(current_probs.shape[1]):
                prob_label = current_probs[i, label]
                
                # 임시로 이 레이블을 추가했을 때의 모델 변화 추정
                # 간단한 근사: 확률 가중 변화
                expected_change += prob_label * (1 - prob_label)  # 불확실성 기반 근사
            
            model_changes.append(expected_change)
        
        return np.argmax(model_changes)
    
    def diversity_sampling(self, X_pool, batch_size=1, method='farthest_first'):
        """다양성 기반 샘플링"""
        if method == 'farthest_first':
            if len(self.X_train) == 0:
                # 첫 번째 점은 랜덤
                return [np.random.randint(len(X_pool))]
            
            selected_indices = []
            remaining_indices = list(range(len(X_pool)))
            
            for _ in range(batch_size):
                if not remaining_indices:
                    break
                
                max_min_dist = -1
                best_idx = None
                
                for idx in remaining_indices:
                    # 기존 훈련 데이터와의 최소 거리
                    min_dist_to_train = np.min([
                        np.linalg.norm(X_pool[idx] - x) for x in self.X_train
                    ]) if len(self.X_train) > 0 else float('inf')
                    
                    # 이미 선택된 점들과의 최소 거리
                    min_dist_to_selected = np.min([
                        np.linalg.norm(X_pool[idx] - X_pool[sel_idx]) 
                        for sel_idx in selected_indices
                    ]) if selected_indices else float('inf')
                    
                    min_dist = min(min_dist_to_train, min_dist_to_selected)
                    
                    if min_dist > max_min_dist:
                        max_min_dist = min_dist
                        best_idx = idx
                
                if best_idx is not None:
                    selected_indices.append(best_idx)
                    remaining_indices.remove(best_idx)
            
            return selected_indices if batch_size > 1 else selected_indices[0]
    
    def information_density(self, X_pool, beta=1.0):
        """정보 밀도 기반 샘플링"""
        if len(X_pool) == 0:
            return None
        
        # 불확실성 계산
        uncertainty_scores = []
        for i in range(len(X_pool)):
            score = self.uncertainty_sampling(X_pool[i:i+1])
            uncertainty_scores.append(score if isinstance(score, (int, float)) else 0)
        
        uncertainty_scores = np.array(uncertainty_scores)
        if len(uncertainty_scores) == 0:
            uncertainty_scores = np.random.random(len(X_pool))
        
        # 밀도 계산 (k-최근접 이웃 기반)
        density_scores = np.zeros(len(X_pool))
        k = min(5, len(X_pool) - 1)
        
        if k > 0:
            for i in range(len(X_pool)):
                distances = [np.linalg.norm(X_pool[i] - X_pool[j]) 
                           for j in range(len(X_pool)) if i != j]
                if distances:
                    density_scores[i] = 1.0 / (np.mean(sorted(distances)[:k]) + 1e-10)
        
        # 정보 밀도 = 불확실성 × 밀도^β
        info_density = uncertainty_scores * (density_scores ** beta)
        
        return np.argmax(info_density)

# 데모 및 시각화 함수들
def demonstrate_decision_theory():
    """베이즈 의사결정 이론 데모"""
    print("=== 베이즈 의사결정 이론 데모 ===")
    
    # 매개변수 추정 문제
    np.random.seed(42)
    true_theta = 2.5
    n_obs = 20
    data = np.random.normal(true_theta, 1, n_obs)
    
    # 사후분포 (정규-정규 켤레)
    prior_mean, prior_var = 0, 4
    likelihood_var = 1
    
    posterior_var = 1 / (1/prior_var + n_obs/likelihood_var)
    posterior_mean = posterior_var * (prior_mean/prior_var + np.sum(data)/likelihood_var)
    
    # 사후분포에서 샘플링
    posterior_samples = np.random.normal(posterior_mean, np.sqrt(posterior_var), 10000)
    
    # 의사결정 이론 클래스
    bdt = BayesianDecisionTheory()
    
    # 다양한 손실함수에 대한 최적 행동
    action_space = np.linspace(-1, 6, 1000)
    
    loss_functions = [
        ('Quadratic Loss', bdt.quadratic_loss),
        ('Absolute Loss', bdt.absolute_loss),
        ('Asymmetric Loss (c1=1, c2=3)', lambda theta, a: bdt.asymmetric_loss(theta, a, 1, 3))
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 사후분포
    x_grid = np.linspace(-1, 6, 200)
    posterior_pdf = stats.norm.pdf(x_grid, posterior_mean, np.sqrt(posterior_var))
    
    axes[0,0].plot(x_grid, posterior_pdf, 'b-', linewidth=2, label='Posterior')
    axes[0,0].axvline(true_theta, color='red', linestyle='--', label='True θ')
    axes[0,0].axvline(posterior_mean, color='green', linestyle='--', label='Posterior Mean')
    axes[0,0].set_title('Posterior Distribution')
    axes[0,0].set_xlabel('θ')
    axes[0,0].set_ylabel('Density')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 각 손실함수에 대한 베이즈 위험
    colors = ['blue', 'green', 'orange']
    optimal_actions = []
    
    for i, (name, loss_func) in enumerate(loss_functions):
        risks = []
        for action in action_space:
            risk = bdt.bayes_risk(posterior_samples, action, loss_func)
            risks.append(risk)
        
        optimal_idx = np.argmin(risks)
        optimal_action = action_space[optimal_idx]
        optimal_actions.append(optimal_action)
        
        if i < 2:  # 처음 두 개만 플롯
            axes[0,1].plot(action_space, risks, color=colors[i], linewidth=2, label=name)
            axes[0,1].axvline(optimal_action, color=colors[i], linestyle='--', alpha=0.7)
        
        print(f"{name}: 최적 행동 = {optimal_action:.3f}")
    
    axes[0,1].axvline(true_theta, color='red', linestyle=':', label='True θ')
    axes[0,1].set_title('Bayes Risk vs Action')
    axes[0,1].set_xlabel('Action')
    axes[0,1].set_ylabel('Bayes Risk')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 손실함수 시각화
    theta_range = np.linspace(1, 4, 100)
    action_example = 2.8
    
    quad_losses = [bdt.quadratic_loss(theta, action_example) for theta in theta_range]
    abs_losses = [bdt.absolute_loss(theta, action_example) for theta in theta_range]
    asym_losses = [bdt.asymmetric_loss(theta, action_example, 1, 3) for theta in theta_range]
    
    axes[1,0].plot(theta_range, quad_losses, 'b-', label='Quadratic', linewidth=2)
    axes[1,0].plot(theta_range, abs_losses, 'g-', label='Absolute', linewidth=2)
    axes[1,0].plot(theta_range, asym_losses, 'orange', label='Asymmetric', linewidth=2)
    axes[1,0].axvline(action_example, color='black', linestyle='--', alpha=0.7, label=f'Action = {action_example}')
    axes[1,0].set_title('Loss Functions')
    axes[1,0].set_xlabel('θ')
    axes[1,0].set_ylabel('Loss')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # 최적 행동 비교
    loss_names = ['Quadratic', 'Absolute', 'Asymmetric']
    axes[1,1].bar(loss_names, optimal_actions[:3], alpha=0.7, color=colors)
    axes[1,1].axhline(true_theta, color='red', linestyle='--', label='True θ')
    axes[1,1].axhline(posterior_mean, color='green', linestyle='--', label='Posterior Mean')
    axes[1,1].set_title('Optimal Actions')
    axes[1,1].set_ylabel('Optimal Action')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def demonstrate_hypothesis_testing():
    """베이즈 가설 검정 데모"""
    print("\n=== 베이즈 가설 검정 데모 ===")
    
    # 두 정규분포의 평균 차이 검정
    # H0: μ1 = μ2 vs H1: μ1 ≠ μ2
    
    np.random.seed(42)
    
    # 참 매개변수
    mu1_true, mu2_true = 0.0, 0.5
    sigma = 1.0
    
    # 데이터 생성
    n1, n2 = 30, 30
    data1 = np.random.normal(mu1_true, sigma, n1)
    data2 = np.random.normal(mu2_true, sigma, n2)
    
    # 베이즈 가설 검정
    bht = BayesianHypothesisTest(h0_prior=0.5)
    
    # 우도함수들 (단순화: 차이 δ = μ1 - μ2에 대한 검정)
    diff_obs = np.mean(data1) - np.mean(data2)
    diff_std = sigma * np.sqrt(1/n1 + 1/n2)
    
    def likelihood_h0(delta):
        # H0: δ = 0
        return stats.norm.pdf(diff_obs, 0, diff_std)
    
    def likelihood_h1(delta):
        # H1: δ ~ N(0, τ²) with τ = 1 (사전분포)
        # 마지널 우도 계산
        prior_var = 1.0
        marginal_var = diff_std**2 + prior_var
        return stats.norm.pdf(diff_obs, 0, np.sqrt(marginal_var))
    
    # 베이즈 인자 계산
    bf = likelihood_h1(0) / likelihood_h0(0)
    print(f"관측된 차이: {diff_obs:.3f}")
    print(f"베이즈 인자 (BF₁₀): {bf:.3f}")
    
    # 사후 확률
    p_h0_post, p_h1_post = bht.posterior_probabilities(bf)
    print(f"H₀ 사후확률: {p_h0_post:.3f}")
    print(f"H₁ 사후확률: {p_h1_post:.3f}")
    
    # 다양한 손실 행렬에 대한 결정
    loss_matrices = [
        [[0, 1], [1, 0]],      # 대칭 손실
        [[0, 1], [5, 0]],      # 타입 I 오류에 큰 손실
        [[0, 5], [1, 0]]       # 타입 II 오류에 큰 손실
    ]
    
    loss_names = ['Symmetric', 'High Type I Cost', 'High Type II Cost']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, (loss_matrix, name) in enumerate(zip(loss_matrices, loss_names)):
        decision, expected_loss = bht.decision_rule(bf, loss_matrix)
        
        # 베이즈 인자 범위에 대한 결정 경계 시각화
        bf_range = np.logspace(-2, 2, 1000)
        decisions = []
        
        for bf_val in bf_range:
            p_h0, p_h1 = bht.posterior_probabilities(bf_val)
            L00, L01 = loss_matrix[0]
            L10, L11 = loss_matrix[1]
            
            exp_loss_h0 = L00 * p_h0 + L01 * p_h1
            exp_loss_h1 = L10 * p_h0 + L11 * p_h1
            
            decisions.append(0 if exp_loss_h0 <= exp_loss_h1 else 1)
        
        axes[i].semilogx(bf_range, decisions, 'b-', linewidth=2)
        axes[i].axvline(bf, color='red', linestyle='--', label=f'Observed BF = {bf:.2f}')
        axes[i].axvline(1, color='gray', linestyle=':', alpha=0.7, label='BF = 1')
        
        # 결정 경계
        threshold_bf = (loss_matrix[1][0] / loss_matrix[0][1]) * (bht.h0_prior / bht.h1_prior)
        axes[i].axvline(threshold_bf, color='green', linestyle='--', alpha=0.7, 
                       label=f'Threshold = {threshold_bf:.2f}')
        
        axes[i].set_title(f'{name}\nDecision: {decision}')
        axes[i].set_xlabel('Bayes Factor')
        axes[i].set_ylabel('Decision (0=H₀, 1=H₁)')
        axes[i].set_ylim(-0.1, 1.1)
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
        
        print(f"{name}: {decision}, 기댓손실: {expected_loss:.3f}")
    
    plt.tight_layout()
    plt.show()

def demonstrate_bandit_algorithms():
    """밴딧 알고리즘 데모"""
    print("\n=== 다중 무장 밴딧 알고리즘 데모 ===")
    
    # 베르누이 밴딧 설정
    true_probs = [0.1, 0.3, 0.7, 0.2, 0.6]
    K = len(true_probs)
    T = 1000  # 총 라운드 수
    
    # 알고리즘들
    algorithms = ['Thompson Sampling', 'UCB', 'ε-Greedy']
    
    # 실험 반복
    n_experiments = 10
    results = {alg: {'regrets': [], 'rewards': []} for alg in algorithms}
    
    for exp in range(n_experiments):
        np.random.seed(42 + exp)
        
        for alg_name in algorithms:
            bandit = MultiArmedBandit(true_probs)
            bandit.set_model_type('bernoulli')
            
            selected_arms = []
            rewards = []
            
            for t in range(1, T + 1):
                # 팔 선택
                if alg_name == 'Thompson Sampling':
                    arm = bandit.thompson_sampling()
                elif alg_name == 'UCB':
                    arm = bandit.ucb(t, c=1)
                elif alg_name == 'ε-Greedy':
                    epsilon = 0.1
                    arm = bandit.epsilon_greedy(epsilon)
                
                # 보상 받기
                reward = bandit.get_reward(arm)
                
                # 업데이트
                bandit.update_posterior(arm, reward)
                
                selected_arms.append(arm)
                rewards.append(reward)
            
            # 후회 계산
            regrets = bandit.regret(selected_arms, rewards)
            
            results[alg_name]['regrets'].append(regrets)
            results[alg_name]['rewards'].append(np.cumsum(rewards))
    
    # 결과 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 누적 후회
    for alg_name in algorithms:
        regret_data = np.array(results[alg_name]['regrets'])
        mean_regret = np.mean(regret_data, axis=0)
        std_regret = np.std(regret_data, axis=0)
        
        time_steps = range(1, T + 1)
        axes[0,0].plot(time_steps, mean_regret, label=alg_name, linewidth=2)
        axes[0,0].fill_between(time_steps, 
                              mean_regret - std_regret, 
                              mean_regret + std_regret, 
                              alpha=0.3)
    
    axes[0,0].set_title('Cumulative Regret')
    axes[0,0].set_xlabel('Time Step')
    axes[0,0].set_ylabel('Cumulative Regret')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. 누적 보상
    for alg_name in algorithms:
        reward_data = np.array(results[alg_name]['rewards'])
        mean_reward = np.mean(reward_data, axis=0)
        std_reward = np.std(reward_data, axis=0)
        
        axes[0,1].plot(time_steps, mean_reward, label=alg_name, linewidth=2)
        axes[0,1].fill_between(time_steps, 
                              mean_reward - std_reward, 
                              mean_reward + std_reward, 
                              alpha=0.3)
    
    # 최적 누적 보상
    optimal_reward = T * np.max(true_probs)
    axes[0,1].axhline(optimal_reward, color='red', linestyle='--', 
                     label=f'Optimal ({optimal_reward})')
    
    axes[0,1].set_title('Cumulative Reward')
    axes[0,1].set_xlabel('Time Step')
    axes[0,1].set_ylabel('Cumulative Reward')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. 팔별 선택 빈도 (마지막 실험의 Thompson Sampling)
    bandit_ts = MultiArmedBandit(true_probs)
    bandit_ts.set_model_type('bernoulli')
    
    arm_counts = np.zeros(K)
    for t in range(1, T + 1):
        arm = bandit_ts.thompson_sampling()
        reward = bandit_ts.get_reward(arm)
        bandit_ts.update_posterior(arm, reward)
        arm_counts[arm] += 1
    
    x_pos = range(K)
    bars = axes[1,0].bar(x_pos, arm_counts, alpha=0.7)
    
    # 참 확률로 색상 구분
    for i, (bar, prob) in enumerate(zip(bars, true_probs)):
        bar.set_color(plt.cm.viridis(prob))
        axes[1,0].text(i, arm_counts[i] + 5, f'{prob:.1f}', 
                      ha='center', va='bottom')
    
    axes[1,0].set_title('Arm Selection Frequency (Thompson Sampling)')
    axes[1,0].set_xlabel('Arm')
    axes[1,0].set_ylabel('Selection Count')
    axes[1,0].grid(True, alpha=0.3)
    
    # 4. 학습된 확률 (Thompson Sampling)
    learned_probs = bandit_ts.alpha / (bandit_ts.alpha + bandit_ts.beta)
    
    x_pos = range(K)
    width = 0.35
    
    axes[1,1].bar([x - width/2 for x in x_pos], true_probs, width, 
                 label='True Probabilities', alpha=0.7)
    axes[1,1].bar([x + width/2 for x in x_pos], learned_probs, width, 
                 label='Learned Probabilities', alpha=0.7)
    
    axes[1,1].set_title('True vs Learned Probabilities')
    axes[1,1].set_xlabel('Arm')
    axes[1,1].set_ylabel('Success Probability')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 최종 성능 요약
    print("\n최종 성능 요약 (평균 ± 표준편차):")
    for alg_name in algorithms:
        final_regrets = [regret[-1] for regret in results[alg_name]['regrets']]
        mean_final_regret = np.mean(final_regrets)
        std_final_regret = np.std(final_regrets)
        print(f"{alg_name}: {mean_final_regret:.1f} ± {std_final_regret:.1f}")

def demonstrate_active_learning():
    """능동 학습 데모"""
    print("\n=== 능동 학습 데모 ===")
    
    # 분류 데이터 생성
    np.random.seed(42)
    X, y = make_classification(n_samples=500, n_features=2, n_redundant=0, 
                             n_informative=2, n_clusters_per_class=1, 
                             random_state=42)
    
    # 훈련/풀/테스트 분할
    X_labeled, X_test, y_labeled, y_test = train_test_split(X, y, test_size=0.3, 
                                                            random_state=42, stratify=y)
    
    # 초기 라벨된 데이터 (소량)
    initial_size = 10
    initial_indices = np.random.choice(len(X_labeled), initial_size, replace=False)
    
    X_init = X_labeled[initial_indices]
    y_init = y_labeled[initial_indices]
    
    # 풀 데이터 (라벨 없음)
    pool_indices = np.setdiff1d(range(len(X_labeled)), initial_indices)
    X_pool = X_labeled[pool_indices]
    y_pool = y_labeled[pool_indices]  # 실제로는 모르는 정보
    
    # 능동 학습 전략들
    strategies = ['random', 'uncertainty', 'query_committee']
    n_queries = 50
    
    results = {}
    
    for strategy in strategies:
        print(f"\n{strategy.title()} 전략 실행 중...")
        
        # 초기화
        X_train = X_init.copy()
        y_train = y_init.copy()
        X_pool_current = X_pool.copy()
        y_pool_current = y_pool.copy()
        
        accuracies = []
        
        for query in range(n_queries):
            # 모델 훈련
            model = RandomForestClassifier(n_estimators=10, random_state=42)
            model.fit(X_train, y_train)
            
            # 테스트 정확도
            acc = accuracy_score(y_test, model.predict(X_test))
            accuracies.append(acc)
            
            if len(X_pool_current) == 0:
                break
            
            # 다음 쿼리 선택
            if strategy == 'random':
                query_idx = np.random.randint(len(X_pool_current))
            
            elif strategy == 'uncertainty':
                al = ActiveLearning(model, (X_train, y_train))
                query_idx = al.uncertainty_sampling(X_pool_current, method='entropy')
            
            elif strategy == 'query_committee':
                # 위원회 생성 (다른 랜덤 시드로)
                committee = []
                for i in range(5):
                    clf = RandomForestClassifier(n_estimators=10, random_state=42+i)
                    clf.fit(X_train, y_train)
                    committee.append(clf)
                
                al = ActiveLearning(model, (X_train, y_train))
                query_idx = al.query_by_committee(X_pool_current, committee)
            
            # 선택된 점 추가
            X_train = np.vstack([X_train, X_pool_current[query_idx:query_idx+1]])
            y_train = np.append(y_train, y_pool_current[query_idx])
            
            # 풀에서 제거
            X_pool_current = np.delete(X_pool_current, query_idx, axis=0)
            y_pool_current = np.delete(y_pool_current, query_idx)
        
        results[strategy] = accuracies
    
    # 결과 시각화
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. 학습 곡선
    for strategy in strategies:
        query_steps = range(len(results[strategy]))
        axes[0].plot(query_steps, results[strategy], 'o-', 
                    label=strategy.title(), linewidth=2, markersize=4)
    
    axes[0].set_title('Active Learning Performance')
    axes[0].set_xlabel('Number of Queries')
    axes[0].set_ylabel('Test Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2. 데이터 분포와 선택된 점들 (불확실성 기반)
    # 마지막 모델로 불확실성 시각화
    model_final = RandomForestClassifier(n_estimators=100, random_state=42)
    model_final.fit(X_labeled, y_labeled)
    
    # 그리드 생성
    h = 0.1
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                        np.arange(y_min, y_max, h))
    
    # 예측 확률
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model_final.predict_proba(grid_points)
    
    # 불확실성 (엔트로피)
    uncertainty = -np.sum(Z * np.log(Z + 1e-10), axis=1)
    uncertainty = uncertainty.reshape(xx.shape)
    
    # 컨투어 플롯
    contour = axes[1].contourf(xx, yy, uncertainty, levels=20, alpha=0.6, cmap='YlOrRd')
    plt.colorbar(contour, ax=axes[1], label='Uncertainty')
    
    # 데이터 포인트
    scatter = axes[1].scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', 
                             edgecolors='black', alpha=0.8)
    
    # 초기 라벨된 데이터 강조
    axes[1].scatter(X_init[:, 0], X_init[:, 1], s=200, 
                   facecolors='none', edgecolors='red', linewidth=3,
                   label='Initial Labeled')
    
    axes[1].set_title('Data Distribution with Uncertainty')
    axes[1].set_xlabel('Feature 1')
    axes[1].set_ylabel('Feature 2')
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()
    
    # 최종 성능 비교
    print("\n최종 테스트 정확도:")
    for strategy in strategies:
        if results[strategy]:
            final_acc = results[strategy][-1]
            print(f"{strategy.title()}: {final_acc:.3f}")
    
    # 효율성 분석 (목표 정확도 달성까지 필요한 쿼리 수)
    target_accuracy = 0.85
    print(f"\n목표 정확도 {target_accuracy:.2f} 달성까지 필요한 쿼리 수:")
    
    for strategy in strategies:
        accuracies = results[strategy]
        queries_needed = None
        
        for i, acc in enumerate(accuracies):
            if acc >= target_accuracy:
                queries_needed = i
                break
        
        if queries_needed is not None:
            print(f"{strategy.title()}: {queries_needed} 쿼리")
        else:
            print(f"{strategy.title()}: 목표 달성 실패")

if __name__ == "__main__":
    print("Day 75: 베이즈 의사결정 이론")
    print("="*50)
    
    # 모든 데모 실행
    demonstrate_decision_theory()
    demonstrate_hypothesis_testing()
    demonstrate_bandit_algorithms()
    demonstrate_active_learning()
    
    print("\n" + "="*50)
    print("Day 75 완료: 베이즈 의사결정 이론")
    print("다음: Day 76 - 베이즈 딥러닝과 현대적 응용")