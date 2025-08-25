"""
Day 64: 고급 확률론 기초 (Advanced Probability Theory Foundations)
Week 4: 확률론 심화 (Advanced Probability Theory)

측도론적 확률론, σ-대수, 확률공간, 확률변수, 독립성, 조건부 확률,
특성함수, 수렴의 종류, 극한정리, 마팅게일 이론, 브라운 운동,
확률과정, 약수렴, 대편차, 집중부등식, 임의보행, 정지시간,
극값이론, 경험과정, 정보이론, 스펙트럼 이론, 확률적분,
무한분해분포, 현대적 발전
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, integrate, optimize
from scipy.special import gamma, beta, erf, erfc
import seaborn as sns
from typing import List, Tuple, Callable, Optional, Union
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class AdvancedProbabilityFoundations:
    """고급 확률론 기초의 핵심 개념들을 구현한 클래스"""
    
    def __init__(self):
        """초기화"""
        np.random.seed(42)
    
    # ==================== 1. σ-대수와 측도론적 기초 ====================
    
    def demonstrate_sigma_algebra(self) -> None:
        """σ-대수의 기본 성질 시연"""
        print("=== σ-대수와 측도론적 기초 ===")
        
        # 유한집합에서의 σ-대수 예시
        Omega = {1, 2, 3, 4}
        print(f"표본공간 Ω = {Omega}")
        
        # 자명한 σ-대수
        trivial_sigma = [set(), Omega]
        print(f"자명한 σ-대수: {trivial_sigma}")
        
        # 거듭제곱집합 (모든 부분집합)
        power_set = []
        for i in range(16):  # 2^4 = 16
            subset = set()
            for j in range(4):
                if i & (1 << j):
                    subset.add(j + 1)
            power_set.append(subset)
        print(f"거듭제곱집합: {len(power_set)}개 원소")
        
        # σ-대수의 성질 확인
        def verify_sigma_algebra(family, omega):
            """σ-대수 조건 확인"""
            # 1. 공집합 포함
            empty_in = set() in family
            # 2. 전체집합 포함
            omega_in = omega in family
            # 3. 여집합에 대해 닫혀있음
            complement_closed = True
            for A in family:
                complement = omega - A
                if complement not in family:
                    complement_closed = False
                    break
            
            return empty_in and omega_in and complement_closed
        
        is_sigma_algebra = verify_sigma_algebra(power_set, Omega)
        print(f"거듭제곱집합이 σ-대수인가? {is_sigma_algebra}")
    
    def probability_measure_properties(self) -> None:
        """확률측도의 기본 성질"""
        print("\n=== 확률측도의 성질 ===")
        
        # 코클모고로프 공리계
        print("콜모고로프 공리:")
        print("1. P(A) ≥ 0 for all A ∈ F")
        print("2. P(Ω) = 1") 
        print("3. P(⋃ Aᵢ) = Σ P(Aᵢ) for disjoint Aᵢ")
        
        # 확률의 기본 성질들
        def calculate_basic_properties():
            """기본 확률 성질 계산"""
            # P(A^c) = 1 - P(A)
            p_a = 0.3
            p_a_complement = 1 - p_a
            print(f"\nP(A) = {p_a}, P(A^c) = {p_a_complement}")
            
            # P(A ∪ B) = P(A) + P(B) - P(A ∩ B)
            p_b = 0.4
            p_ab = 0.1
            p_union = p_a + p_b - p_ab
            print(f"P(A ∪ B) = {p_a} + {p_b} - {p_ab} = {p_union}")
            
            # Bonferroni 부등식
            bonferroni_lower = max(0, p_a + p_b - 1)
            bonferroni_upper = min(p_a, p_b)
            print(f"Bonferroni: {bonferroni_lower} ≤ P(A ∩ B) ≤ {bonferroni_upper}")
        
        calculate_basic_properties()
    
    # ==================== 2. 확률변수와 분포함수 ====================
    
    def random_variable_theory(self) -> None:
        """확률변수의 이론적 구조"""
        print("\n=== 확률변수와 분포함수 ===")
        
        # 분포함수의 성질
        def distribution_function_properties(x_values: np.ndarray) -> None:
            """분포함수 F(x) = P(X ≤ x)의 성질"""
            
            # 정규분포의 분포함수
            F = stats.norm.cdf(x_values)
            
            # 성질 1: 단조증가
            monotonic = np.all(np.diff(F) >= 0)
            print(f"단조증가성: {monotonic}")
            
            # 성질 2: 우연속
            print("우연속성: F(x+) = F(x)")
            
            # 성질 3: 극한값
            print("극한: lim F(x) = 0 (x→-∞), lim F(x) = 1 (x→+∞)")
            print(f"F(-∞) ≈ {F[0]:.6f}, F(+∞) ≈ {F[-1]:.6f}")
            
            # 분위수 함수 (역분포함수)
            p_values = np.linspace(0.01, 0.99, 100)
            quantiles = stats.norm.ppf(p_values)
            
            # 시각화
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            ax1.plot(x_values, F, 'b-', linewidth=2, label='F(x)')
            ax1.set_xlabel('x')
            ax1.set_ylabel('F(x)')
            ax1.set_title('Distribution Function')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            ax2.plot(p_values, quantiles, 'r-', linewidth=2, label='F⁻¹(p)')
            ax2.set_xlabel('p')
            ax2.set_ylabel('x')
            ax2.set_title('Quantile Function')
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            
            plt.tight_layout()
            plt.show()
        
        x_values = np.linspace(-4, 4, 1000)
        distribution_function_properties(x_values)
    
    def demonstrate_independence(self) -> None:
        """독립성의 여러 형태"""
        print("\n=== 독립성 이론 ===")
        
        # 사건의 독립성
        def event_independence():
            """사건들의 독립성"""
            p_a = 0.5
            p_b = 0.3
            p_ab_indep = p_a * p_b  # 독립일 때
            p_ab_pos_dep = 0.2  # 양의 의존성
            p_ab_neg_dep = 0.1  # 음의 의존성
            
            print(f"독립: P(A ∩ B) = P(A)P(B) = {p_ab_indep}")
            print(f"양의 의존: P(A ∩ B) = {p_ab_pos_dep} > {p_ab_indep}")
            print(f"음의 의존: P(A ∩ B) = {p_ab_neg_dep} < {p_ab_indep}")
        
        # 확률변수의 독립성
        def random_variable_independence():
            """확률변수들의 독립성"""
            n = 10000
            
            # 독립인 경우
            X1 = np.random.normal(0, 1, n)
            X2 = np.random.normal(0, 1, n)
            
            # 의존적인 경우 (선형 관계)
            X3 = X1 + 0.5 * np.random.normal(0, 1, n)
            
            # 공분산 계산
            cov_indep = np.cov(X1, X2)[0, 1]
            cov_dep = np.cov(X1, X3)[0, 1]
            
            print(f"\n독립 변수들의 공분산: {cov_indep:.4f} ≈ 0")
            print(f"의존 변수들의 공분산: {cov_dep:.4f} ≠ 0")
            
            # 상관계수
            corr_indep = np.corrcoef(X1, X2)[0, 1]
            corr_dep = np.corrcoef(X1, X3)[0, 1]
            
            print(f"독립 변수들의 상관계수: {corr_indep:.4f}")
            print(f"의존 변수들의 상관계수: {corr_dep:.4f}")
            
            # 시각화
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            ax1.scatter(X1[:1000], X2[:1000], alpha=0.6, s=10)
            ax1.set_xlabel('X₁')
            ax1.set_ylabel('X₂')
            ax1.set_title(f'Independent Variables (ρ = {corr_indep:.3f})')
            ax1.grid(True, alpha=0.3)
            
            ax2.scatter(X1[:1000], X3[:1000], alpha=0.6, s=10)
            ax2.set_xlabel('X₁')
            ax2.set_ylabel('X₃')
            ax2.set_title(f'Dependent Variables (ρ = {corr_dep:.3f})')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        event_independence()
        random_variable_independence()
    
    # ==================== 3. 조건부 확률과 베이즈 정리 ====================
    
    def conditional_probability_theory(self) -> None:
        """조건부 확률의 고급 이론"""
        print("\n=== 조건부 확률과 베이즈 정리 ===")
        
        # 베이즈 정리의 연속 버전
        def continuous_bayes_theorem():
            """연속분포에서의 베이즈 정리"""
            # 사전분포: X ~ N(μ₀, σ₀²)
            mu_0, sigma_0 = 0, 2
            
            # 우도: Y|X ~ N(X, σ²)
            sigma = 1
            
            # 관측값
            y = 1.5
            
            # 사후분포는 또한 정규분포
            # μ₁ = (σ²μ₀ + σ₀²y)/(σ² + σ₀²)
            # σ₁² = σ²σ₀²/(σ² + σ₀²)
            
            mu_1 = (sigma**2 * mu_0 + sigma_0**2 * y) / (sigma**2 + sigma_0**2)
            sigma_1_sq = (sigma**2 * sigma_0**2) / (sigma**2 + sigma_0**2)
            sigma_1 = np.sqrt(sigma_1_sq)
            
            print(f"사전분포: N({mu_0}, {sigma_0}²)")
            print(f"관측값: y = {y}")
            print(f"사후분포: N({mu_1:.3f}, {sigma_1:.3f}²)")
            
            # 시각화
            x = np.linspace(-6, 6, 1000)
            prior = stats.norm.pdf(x, mu_0, sigma_0)
            likelihood = stats.norm.pdf(y, x, sigma)  # L(x|y)
            posterior = stats.norm.pdf(x, mu_1, sigma_1)
            
            plt.figure(figsize=(12, 8))
            plt.plot(x, prior, 'b--', linewidth=2, label='Prior π(θ)')
            plt.plot(x, likelihood/np.max(likelihood) * np.max(prior), 'g:', linewidth=2, label='Likelihood L(θ|y) (scaled)')
            plt.plot(x, posterior, 'r-', linewidth=3, label='Posterior π(θ|y)')
            plt.axvline(y, color='black', linestyle='-', alpha=0.5, label=f'Observed y = {y}')
            plt.xlabel('θ')
            plt.ylabel('Density')
            plt.title('Bayesian Updating: Prior → Posterior')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
        
        continuous_bayes_theorem()
    
    def conditional_expectation_properties(self) -> None:
        """조건부 기댓값의 성질"""
        print("\n=== 조건부 기댓값 E[X|Y] ===")
        
        # 이변량 정규분포에서의 조건부 기댓값
        n = 5000
        rho = 0.7  # 상관계수
        
        # 이변량 정규분포 생성
        mean = [0, 0]
        cov = [[1, rho], [rho, 1]]
        X, Y = np.random.multivariate_normal(mean, cov, n).T
        
        # 조건부 기댓값: E[X|Y] = ρY (표준화된 경우)
        conditional_mean_theoretical = rho * Y
        
        # 경험적 조건부 기댓값 계산
        y_bins = np.linspace(-3, 3, 20)
        conditional_means_empirical = []
        y_centers = []
        
        for i in range(len(y_bins) - 1):
            mask = (Y >= y_bins[i]) & (Y < y_bins[i + 1])
            if np.sum(mask) > 10:
                conditional_means_empirical.append(np.mean(X[mask]))
                y_centers.append((y_bins[i] + y_bins[i + 1]) / 2)
        
        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 산점도와 조건부 기댓값
        ax1.scatter(Y, X, alpha=0.3, s=1)
        ax1.plot(Y, conditional_mean_theoretical, 'r-', linewidth=3, label=f'E[X|Y] = {rho}Y')
        ax1.scatter(y_centers, conditional_means_empirical, color='orange', s=50, 
                   label='Empirical E[X|Y]', zorder=5)
        ax1.set_xlabel('Y')
        ax1.set_ylabel('X')
        ax1.set_title('Conditional Expectation E[X|Y]')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 조건부 분산: Var[X|Y] = 1 - ρ²
        conditional_var_theoretical = 1 - rho**2
        
        # 경험적 조건부 분산
        conditional_vars_empirical = []
        for i in range(len(y_bins) - 1):
            mask = (Y >= y_bins[i]) & (Y < y_bins[i + 1])
            if np.sum(mask) > 10:
                conditional_vars_empirical.append(np.var(X[mask]))
        
        ax2.axhline(conditional_var_theoretical, color='red', linewidth=3, 
                   label=f'Var[X|Y] = 1 - ρ² = {conditional_var_theoretical:.3f}')
        ax2.scatter(y_centers, conditional_vars_empirical, color='orange', s=50,
                   label='Empirical Var[X|Y]')
        ax2.set_xlabel('Y')
        ax2.set_ylabel('Var[X|Y]')
        ax2.set_title('Conditional Variance Var[X|Y]')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"이론적 조건부 분산: {conditional_var_theoretical:.4f}")
        print(f"경험적 조건부 분산 평균: {np.mean(conditional_vars_empirical):.4f}")
    
    # ==================== 4. 특성함수와 생성함수 ====================
    
    def characteristic_functions(self) -> None:
        """특성함수의 성질과 응용"""
        print("\n=== 특성함수 φ(t) = E[e^{itX}] ===")
        
        # 여러 분포의 특성함수
        def plot_characteristic_functions():
            """다양한 분포의 특성함수"""
            t = np.linspace(-5, 5, 1000)
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 1. 정규분포: φ(t) = exp(-σ²t²/2 + iμt)
            mu, sigma = 0, 1
            phi_normal = np.exp(-sigma**2 * t**2 / 2 + 1j * mu * t)
            ax1.plot(t, np.real(phi_normal), 'b-', label='Real part')
            ax1.plot(t, np.imag(phi_normal), 'r--', label='Imaginary part')
            ax1.plot(t, np.abs(phi_normal), 'g:', label='|φ(t)|')
            ax1.set_title('Normal Distribution φ(t)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. 라플라스분포: φ(t) = 1/(1 + t²)
            phi_laplace = 1 / (1 + t**2)
            ax2.plot(t, phi_laplace, 'b-', linewidth=2)
            ax2.set_title('Laplace Distribution φ(t) = 1/(1+t²)')
            ax2.grid(True, alpha=0.3)
            
            # 3. 코시분포: φ(t) = exp(-|t|)
            phi_cauchy = np.exp(-np.abs(t))
            ax3.plot(t, phi_cauchy, 'purple', linewidth=2)
            ax3.set_title('Cauchy Distribution φ(t) = exp(-|t|)')
            ax3.grid(True, alpha=0.3)
            
            # 4. 포아송분포: φ(t) = exp(λ(e^{it} - 1))
            lam = 2
            phi_poisson_real = np.exp(lam * (np.cos(t) - 1)) * np.cos(lam * np.sin(t))
            phi_poisson_imag = np.exp(lam * (np.cos(t) - 1)) * np.sin(lam * np.sin(t))
            ax4.plot(t, phi_poisson_real, 'b-', label='Real part')
            ax4.plot(t, phi_poisson_imag, 'r--', label='Imaginary part')
            ax4.set_title(f'Poisson Distribution φ(t), λ = {lam}')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        plot_characteristic_functions()
        
        # 특성함수를 이용한 분포의 유일성
        print("\n특성함수의 성질:")
        print("1. φ(0) = 1")
        print("2. |φ(t)| ≤ 1")
        print("3. φ(-t) = φ̄(t) (복소켤레)")
        print("4. 분포를 유일하게 결정 (연속성 정리)")
        print("5. X + Y 독립 ⇒ φ_{X+Y}(t) = φ_X(t)φ_Y(t)")
    
    def moment_generating_functions(self) -> None:
        """모멘트 생성함수와 적률"""
        print("\n=== 모멘트 생성함수 M(t) = E[e^{tX}] ===")
        
        # 정규분포의 MGF와 모멘트
        def normal_mgf_moments():
            """정규분포의 모멘트 생성함수와 모멘트"""
            mu, sigma = 2, 1.5
            
            # MGF: M(t) = exp(μt + σ²t²/2)
            t = np.linspace(-2, 2, 1000)
            mgf = np.exp(mu * t + sigma**2 * t**2 / 2)
            
            # 모멘트 계산 (이론적)
            moments_theoretical = []
            for n in range(1, 5):
                if n == 1:
                    moment = mu
                elif n == 2:
                    moment = sigma**2 + mu**2
                elif n == 3:
                    moment = mu**3 + 3*mu*sigma**2
                elif n == 4:
                    moment = mu**4 + 6*mu**2*sigma**2 + 3*sigma**4
                moments_theoretical.append(moment)
            
            # 경험적 모멘트
            X = np.random.normal(mu, sigma, 10000)
            moments_empirical = [np.mean(X**n) for n in range(1, 5)]
            
            print("모멘트 비교 (이론 vs 경험):")
            for n in range(4):
                print(f"  {n+1}차 모멘트: {moments_theoretical[n]:.4f} vs {moments_empirical[n]:.4f}")
            
            # 시각화
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.plot(t, mgf, 'b-', linewidth=2)
            plt.xlabel('t')
            plt.ylabel('M(t)')
            plt.title(f'MGF of N({mu}, {sigma}²)')
            plt.grid(True, alpha=0.3)
            
            plt.subplot(1, 2, 2)
            moments_range = range(1, 5)
            width = 0.35
            plt.bar([x - width/2 for x in moments_range], moments_theoretical, 
                   width, label='Theoretical', alpha=0.7)
            plt.bar([x + width/2 for x in moments_range], moments_empirical, 
                   width, label='Empirical', alpha=0.7)
            plt.xlabel('Moment Order')
            plt.ylabel('Moment Value')
            plt.title('Moments Comparison')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        normal_mgf_moments()
    
    # ==================== 5. 수렴의 종류 ====================
    
    def types_of_convergence(self) -> None:
        """확률론에서의 여러 수렴 개념"""
        print("\n=== 수렴의 종류 ===")
        
        def convergence_demonstration():
            """다양한 수렴의 시연"""
            n_values = [10, 50, 100, 500, 1000, 5000]
            
            # 1. 확률수렴 (Convergence in Probability)
            # X_n = 1/n + ε_n where ε_n ~ N(0, 1/n)
            prob_conv_means = []
            prob_conv_stds = []
            
            for n in n_values:
                X_n = 1/n + np.random.normal(0, 1/np.sqrt(n), 1000)
                prob_conv_means.append(np.mean(X_n))
                prob_conv_stds.append(np.std(X_n))
            
            # 2. 거의 확실한 수렴 (Almost Sure Convergence)
            # X_n = Σ_{k=1}^n ε_k/k² where ε_k ~ ±1
            as_conv_values = []
            cumulative_sum = 0
            
            for n in n_values:
                if len(as_conv_values) == 0:
                    current_n = n
                else:
                    current_n = n - n_values[len(as_conv_values)-1]
                
                for k in range(len(as_conv_values)*100 + 1, len(as_conv_values)*100 + current_n + 1):
                    cumulative_sum += np.random.choice([-1, 1]) / k**2
                as_conv_values.append(cumulative_sum)
            
            # 3. L² 수렴 (Mean Square Convergence)
            # X_n ~ N(0, 1/n)
            l2_conv_vars = [1/n for n in n_values]
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            
            # 확률수렴
            ax1.errorbar(n_values, prob_conv_means, yerr=prob_conv_stds, 
                        fmt='bo-', capsize=5, capthick=2)
            ax1.axhline(0, color='red', linestyle='--', label='Limit = 0')
            ax1.set_xscale('log')
            ax1.set_xlabel('n')
            ax1.set_ylabel('X_n')
            ax1.set_title('Convergence in Probability')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 거의 확실한 수렴
            ax2.plot(n_values, as_conv_values, 'go-', linewidth=2, markersize=8)
            ax2.axhline(0, color='red', linestyle='--', label='Limit = 0')
            ax2.set_xscale('log')
            ax2.set_xlabel('n')
            ax2.set_ylabel('X_n')
            ax2.set_title('Almost Sure Convergence')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # L² 수렴
            ax3.plot(n_values, l2_conv_vars, 'ro-', linewidth=2, markersize=8)
            ax3.axhline(0, color='red', linestyle='--', label='Limit = 0')
            ax3.set_xscale('log')
            ax3.set_yscale('log')
            ax3.set_xlabel('n')
            ax3.set_ylabel('Var[X_n]')
            ax3.set_title('L² Convergence (Mean Square)')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 분포수렴 (Law of Large Numbers)
            sample_means = []
            theoretical_mean = 0.5  # 베르누이(0.5)의 평균
            
            for n in n_values:
                samples = np.random.bernoulli(0.5, (100, n))
                means = np.mean(samples, axis=1)
                sample_means.append(means)
            
            for i, (n, means) in enumerate(zip(n_values, sample_means)):
                ax4.hist(means, bins=20, alpha=0.6, density=True, 
                        label=f'n = {n}')
            
            ax4.axvline(theoretical_mean, color='red', linestyle='--', 
                       linewidth=3, label='True mean = 0.5')
            ax4.set_xlabel('Sample Mean')
            ax4.set_ylabel('Density')
            ax4.set_title('Convergence in Distribution (CLT)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        convergence_demonstration()
        
        # 수렴의 위계
        print("\n수렴의 위계 관계:")
        print("거의 확실한 수렴 ⇒ 확률수렴 ⇒ 분포수렴")
        print("L² 수렴 ⇒ 확률수렴")
        print("균등가적분 + 확률수렴 ⇒ L¹ 수렴")
    
    # ==================== 6. 극한정리 ====================
    
    def central_limit_theorem_variations(self) -> None:
        """중심극한정리의 여러 형태"""
        print("\n=== 중심극한정리의 변형들 ===")
        
        def classical_clt():
            """고전적 중심극한정리"""
            n_values = [5, 10, 30, 100]
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.flatten()
            
            for i, n in enumerate(n_values):
                # 지수분포 (λ=1)에서 표본
                samples = np.random.exponential(1, (1000, n))
                
                # 표준화된 표본평균
                sample_means = np.mean(samples, axis=1)
                standardized = np.sqrt(n) * (sample_means - 1)  # E[X] = 1, Var[X] = 1
                
                # 히스토그램
                axes[i].hist(standardized, bins=50, density=True, alpha=0.7, 
                           color='skyblue', edgecolor='black')
                
                # 표준정규분포 곡선
                x = np.linspace(-4, 4, 1000)
                axes[i].plot(x, stats.norm.pdf(x), 'r-', linewidth=3, 
                           label='N(0,1)')
                
                axes[i].set_title(f'CLT: n = {n}')
                axes[i].set_xlabel('√n (X̄ - μ)')
                axes[i].set_ylabel('Density')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        def berry_esseen_theorem():
            """베리-에센 정리 (수렴 속도)"""
            print("\n베리-에센 정리:")
            print("sup_x |F_n(x) - Φ(x)| ≤ C ρ³/(σ³√n)")
            print("여기서 ρ³ = E[|X - μ|³], C ≈ 0.7655")
            
            # 베르누이 분포에서의 베리-에센 상수
            p = 0.3
            mu = p
            sigma_sq = p * (1 - p)
            rho_3 = abs(p - mu)**3 * (1 - p) + abs(1 - p - mu)**3 * p
            
            n_values = np.array([10, 20, 50, 100, 200, 500])
            be_bound = 0.7655 * rho_3 / (sigma_sq**1.5 * np.sqrt(n_values))
            
            # 실제 오차 계산 (몬테카를로)
            actual_errors = []
            for n in n_values:
                samples = np.random.binomial(n, p, 5000)
                standardized = (samples - n*p) / np.sqrt(n*p*(1-p))
                
                # Kolmogorov-Smirnov 거리
                ks_stat, _ = stats.kstest(standardized, 'norm')
                actual_errors.append(ks_stat)
            
            plt.figure(figsize=(10, 6))
            plt.loglog(n_values, be_bound, 'r-', linewidth=3, label='Berry-Esseen Bound')
            plt.loglog(n_values, actual_errors, 'bo-', markersize=8, label='Actual Error')
            plt.loglog(n_values, 1/np.sqrt(n_values), 'g--', linewidth=2, label='O(n^{-1/2})')
            plt.xlabel('Sample Size n')
            plt.ylabel('Supremum Distance')
            plt.title('Berry-Esseen Theorem: Convergence Rate')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
        
        classical_clt()
        berry_esseen_theorem()
    
    def law_of_large_numbers(self) -> None:
        """큰 수의 법칙"""
        print("\n=== 큰 수의 법칙 ===")
        
        # 약한 큰 수의 법칙과 강한 큰 수의 법칙
        def demonstrate_lln():
            """큰 수의 법칙 시연"""
            n_max = 5000
            n_trials = 100
            
            # 다양한 분포에서 테스트
            distributions = [
                ('Uniform[0,1]', lambda n: np.random.uniform(0, 1, n), 0.5),
                ('Exponential(1)', lambda n: np.random.exponential(1, n), 1.0),
                ('Cauchy', lambda n: np.random.standard_cauchy(n), None)  # 기댓값 존재하지 않음
            ]
            
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            
            for idx, (name, sampler, true_mean) in enumerate(distributions):
                sample_means_matrix = np.zeros((n_trials, n_max))
                
                for trial in range(n_trials):
                    samples = sampler(n_max)
                    cumulative_means = np.cumsum(samples) / np.arange(1, n_max + 1)
                    sample_means_matrix[trial, :] = cumulative_means
                
                # 평균과 분위수
                mean_trajectory = np.mean(sample_means_matrix, axis=0)
                q05 = np.percentile(sample_means_matrix, 5, axis=0)
                q95 = np.percentile(sample_means_matrix, 95, axis=0)
                
                n_range = np.arange(1, n_max + 1)
                
                axes[idx].plot(n_range, mean_trajectory, 'b-', linewidth=2, label='Average')
                axes[idx].fill_between(n_range, q05, q95, alpha=0.3, color='blue', label='90% Range')
                
                if true_mean is not None:
                    axes[idx].axhline(true_mean, color='red', linestyle='--', 
                                    linewidth=2, label=f'True Mean = {true_mean}')
                
                axes[idx].set_xscale('log')
                axes[idx].set_xlabel('Sample Size n')
                axes[idx].set_ylabel('Sample Mean')
                axes[idx].set_title(f'LLN: {name}')
                axes[idx].legend()
                axes[idx].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        demonstrate_lln()
        
        print("\n큰 수의 법칙 조건:")
        print("약한 LLN: E[|X|] < ∞ (Khintchine)")
        print("강한 LLN: E[|X|] < ∞ (Kolmogorov)")
        print("코시분포: E[|X|] = ∞ → LLN 성립하지 않음")
    
    # ==================== 7. 마팅게일 이론 ====================
    
    def martingale_theory(self) -> None:
        """마팅게일 이론과 성질"""
        print("\n=== 마팅게일 이론 ===")
        
        def random_walk_martingale():
            """임의보행과 마팅게일"""
            n = 1000
            n_paths = 50
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            
            # 1. 단순 임의보행 (마팅게일)
            for _ in range(n_paths):
                steps = np.random.choice([-1, 1], n)
                walk = np.cumsum(steps)
                ax1.plot(walk, alpha=0.6, linewidth=0.8)
            
            ax1.axhline(0, color='red', linestyle='--', linewidth=2)
            ax1.set_xlabel('Time')
            ax1.set_ylabel('Position')
            ax1.set_title('Simple Random Walk (Martingale)')
            ax1.grid(True, alpha=0.3)
            
            # 2. 제곱된 임의보행 - 시간 (하마팅게일)
            for _ in range(n_paths):
                steps = np.random.choice([-1, 1], n)
                walk = np.cumsum(steps)
                squared_walk = walk**2 - np.arange(1, n + 1)  # S²_n - n
                ax2.plot(squared_walk, alpha=0.6, linewidth=0.8)
            
            ax2.axhline(0, color='red', linestyle='--', linewidth=2)
            ax2.set_xlabel('Time')
            ax2.set_ylabel('S²_n - n')
            ax2.set_title('S²_n - n (Martingale)')
            ax2.grid(True, alpha=0.3)
            
            # 3. 기하학적 브라운 운동
            dt = 1/1000
            t = np.linspace(0, 1, n)
            mu, sigma = 0.05, 0.2
            
            for _ in range(n_paths):
                dW = np.random.normal(0, np.sqrt(dt), n)
                W = np.cumsum(dW)
                S = np.exp((mu - sigma**2/2) * t + sigma * W)
                ax3.plot(t, S, alpha=0.6, linewidth=0.8)
            
            ax3.set_xlabel('Time')
            ax3.set_ylabel('S(t)')
            ax3.set_title('Geometric Brownian Motion')
            ax3.grid(True, alpha=0.3)
            
            # 4. 정지시간 예시 (첫 도달 시간)
            first_passage_times = []
            barrier = 10
            
            for _ in range(500):
                steps = np.random.choice([-1, 1], n)
                walk = np.cumsum(steps)
                hitting_time = np.where(np.abs(walk) >= barrier)[0]
                if len(hitting_time) > 0:
                    first_passage_times.append(hitting_time[0])
                else:
                    first_passage_times.append(n)
            
            ax4.hist(first_passage_times, bins=50, density=True, alpha=0.7, 
                    color='orange', edgecolor='black')
            ax4.set_xlabel('First Passage Time')
            ax4.set_ylabel('Density')
            ax4.set_title(f'First Passage Time to ±{barrier}')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"평균 첫 도달 시간: {np.mean(first_passage_times):.2f}")
            print(f"이론적 기댓값: {barrier**2} (단순 임의보행)")
        
        random_walk_martingale()
        
        # 마팅게일 부등식들
        print("\n주요 마팅게일 부등식:")
        print("1. Doob의 최대 부등식: P(max |M_n| ≥ λ) ≤ E[|M_N|]/λ")
        print("2. Azuma-Hoeffding: P(|M_n - M_0| ≥ t) ≤ 2exp(-t²/(2Σc_i²))")
        print("3. 마팅게일 수렴정리: sup E[|M_n|] < ∞ ⇒ M_n 수렴")
    
    # ==================== 8. 브라운 운동과 확률과정 ====================
    
    def brownian_motion_construction(self) -> None:
        """브라운 운동의 구성과 성질"""
        print("\n=== 브라운 운동과 확률과정 ===")
        
        def brownian_properties():
            """브라운 운동의 성질들"""
            T = 1.0
            n = 1000
            dt = T / n
            t = np.linspace(0, T, n + 1)
            
            # 여러 브라운 운동 경로 생성
            n_paths = 100
            paths = np.zeros((n_paths, n + 1))
            
            for i in range(n_paths):
                dW = np.random.normal(0, np.sqrt(dt), n)
                W = np.cumsum(np.concatenate([[0], dW]))
                paths[i, :] = W
            
            # 성질 확인
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            
            # 1. 경로들
            for i in range(min(20, n_paths)):
                ax1.plot(t, paths[i], alpha=0.6, linewidth=0.8)
            ax1.set_xlabel('Time t')
            ax1.set_ylabel('W(t)')
            ax1.set_title('Brownian Motion Paths')
            ax1.grid(True, alpha=0.3)
            
            # 2. 시간 t에서의 분포 (N(0, t))
            time_points = [0.25, 0.5, 0.75, 1.0]
            colors = ['blue', 'green', 'orange', 'red']
            
            for t_val, color in zip(time_points, colors):
                idx = int(t_val * n)
                values = paths[:, idx]
                ax2.hist(values, bins=30, density=True, alpha=0.5, 
                        color=color, label=f't = {t_val}')
                
                # 이론적 분포 N(0, t)
                x = np.linspace(-3, 3, 100)
                theoretical = stats.norm.pdf(x, 0, np.sqrt(t_val))
                ax2.plot(x, theoretical, color=color, linewidth=2, linestyle='--')
            
            ax2.set_xlabel('W(t)')
            ax2.set_ylabel('Density')
            ax2.set_title('Distribution at Different Times')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 3. 증분의 독립성과 정상성
            increment_times = [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
            increments = []
            
            for start, end in increment_times:
                start_idx = int(start * n)
                end_idx = int(end * n)
                inc = paths[:, end_idx] - paths[:, start_idx]
                increments.append(inc)
            
            # 증분들의 상관계수 행렬
            increment_matrix = np.array(increments).T
            correlation_matrix = np.corrcoef(increment_matrix.T)
            
            im = ax3.imshow(correlation_matrix, cmap='coolwarm', vmin=-1, vmax=1)
            ax3.set_title('Correlation of Increments')
            ax3.set_xticks(range(len(increment_times)))
            ax3.set_yticks(range(len(increment_times)))
            ax3.set_xticklabels([f'{s:.1f}-{e:.1f}' for s, e in increment_times])
            ax3.set_yticklabels([f'{s:.1f}-{e:.1f}' for s, e in increment_times])
            plt.colorbar(im, ax=ax3)
            
            # 4. 이차변이 (Quadratic Variation)
            # [W]_t = t (이론적)
            quadratic_variations = []
            
            for path in paths[:20]:  # 일부 경로만
                qv = 0
                for i in range(n):
                    qv += (path[i + 1] - path[i])**2
                quadratic_variations.append(qv)
            
            ax4.hist(quadratic_variations, bins=30, density=True, alpha=0.7, 
                    color='purple', edgecolor='black')
            ax4.axvline(T, color='red', linestyle='--', linewidth=3, 
                       label=f'Theoretical [W]_T = {T}')
            ax4.set_xlabel('Quadratic Variation')
            ax4.set_ylabel('Density')
            ax4.set_title('Quadratic Variation [W]_T')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"이론적 이차변이: {T}")
            print(f"경험적 이차변이: {np.mean(quadratic_variations):.4f} ± {np.std(quadratic_variations):.4f}")
            print(f"증분 상관계수 평균 (비대각): {np.mean(correlation_matrix[np.triu_indices_from(correlation_matrix, k=1)]):.4f}")
        
        brownian_properties()
    
    # ==================== 9. 약수렴과 분포수렴 ====================
    
    def weak_convergence_theory(self) -> None:
        """약수렴 이론"""
        print("\n=== 약수렴과 분포수렴 ===")
        
        def portmanteau_theorem():
            """포르트만토 정리"""
            print("포르트만토 정리 - 다음은 동치:")
            print("1. X_n ⇒ X (약수렴)")
            print("2. E[f(X_n)] → E[f(X)] for all bounded continuous f")
            print("3. lim sup F_n(x) ≤ F(x) for all continuity points x")
            print("4. P(X_n ∈ F) → P(X ∈ F) for all closed F")
            print("5. P(X_n ∈ G) → P(X ∈ G) for all open G")
            
            # 예시: 이항분포의 정규근사
            n_values = [10, 30, 100, 500]
            p = 0.3
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.flatten()
            
            for i, n in enumerate(n_values):
                # 이항분포
                k = np.arange(0, n + 1)
                binomial_pmf = stats.binom.pmf(k, n, p)
                
                # 표준화
                standardized_k = (k - n*p) / np.sqrt(n*p*(1-p))
                
                # 정규근사
                x = np.linspace(-4, 4, 1000)
                normal_pdf = stats.norm.pdf(x)
                
                axes[i].plot(standardized_k, binomial_pmf * np.sqrt(n*p*(1-p)), 
                           'bo', markersize=4, label='Binomial (standardized)')
                axes[i].plot(x, normal_pdf, 'r-', linewidth=2, label='N(0,1)')
                axes[i].set_title(f'n = {n}, np = {n*p:.1f}')
                axes[i].set_xlabel('Standardized Value')
                axes[i].set_ylabel('Density')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        portmanteau_theorem()
    
    def tightness_and_prokhorov(self) -> None:
        """조밀성과 프로호로프 정리"""
        print("\n=== 조밀성과 프로호로프 정리 ===")
        
        # 조밀성 예시
        def demonstrate_tightness():
            """조밀성의 시연"""
            print("조밀성: 모든 ε > 0에 대해 compact K가 존재하여")
            print("sup_n P(X_n ∉ K) < ε")
            
            # 조밀한 수열 (정규분포의 위치모수만 변화)
            n_distributions = 20
            sample_size = 1000
            
            # 조밀한 경우: N(μ_n, 1) where μ_n는 유계
            mu_values_tight = np.sin(np.linspace(0, 4*np.pi, n_distributions))
            
            # 조밀하지 않은 경우: N(n, 1)
            mu_values_not_tight = np.arange(n_distributions)
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # 조밀한 경우
            for i, mu in enumerate(mu_values_tight):
                samples = np.random.normal(mu, 1, sample_size)
                ax1.hist(samples, bins=50, alpha=0.3, density=True)
            
            ax1.set_xlabel('X')
            ax1.set_ylabel('Density')
            ax1.set_title('Tight Sequence: N(sin(n), 1)')
            ax1.grid(True, alpha=0.3)
            
            # 조밀하지 않은 경우
            for i, mu in enumerate(mu_values_not_tight[::3]):  # 일부만 표시
                samples = np.random.normal(mu, 1, sample_size)
                ax2.hist(samples, bins=50, alpha=0.3, density=True, 
                        label=f'μ = {mu}')
            
            ax2.set_xlabel('X')
            ax2.set_ylabel('Density')
            ax2.set_title('Not Tight Sequence: N(n, 1)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            # 조밀성 체크: 주어진 K에서 벗어날 확률
            K = 5  # compact set [-K, K]
            escape_probs_tight = [stats.norm.cdf(-K, mu, 1) + (1 - stats.norm.cdf(K, mu, 1)) 
                                 for mu in mu_values_tight]
            escape_probs_not_tight = [stats.norm.cdf(-K, mu, 1) + (1 - stats.norm.cdf(K, mu, 1)) 
                                     for mu in mu_values_not_tight]
            
            print(f"\n조밀한 수열의 최대 이탈확률: {max(escape_probs_tight):.6f}")
            print(f"조밀하지 않은 수열의 최대 이탈확률: {max(escape_probs_not_tight):.6f}")
        
        demonstrate_tightness()
    
    # ==================== 10. 대편차 이론 ====================
    
    def large_deviations_principle(self) -> None:
        """대편차 원리"""
        print("\n=== 대편차 이론 ===")
        
        def cramer_theorem():
            """크래머 정리"""
            print("크래머 정리: P(S_n/n ≥ a) ≈ exp(-nI(a))")
            print("여기서 I(a) = sup_t [ta - log M(t)] (rate function)")
            
            # 지수분포에서의 대편차
            lam = 1  # 지수분포 모수
            true_mean = 1/lam
            
            n_values = [50, 100, 200, 500]
            a = 2.0  # 편차 수준 (true_mean보다 큰 값)
            
            # 이론적 rate function: I(a) = a - 1 - log(a) for a > 0
            rate_function_theoretical = a - 1 - np.log(a)
            theoretical_prob = lambda n: np.exp(-n * rate_function_theoretical)
            
            empirical_probs = []
            theoretical_probs = []
            
            for n in n_values:
                # 경험적 확률
                n_trials = 10000
                samples = np.random.exponential(1/lam, (n_trials, n))
                sample_means = np.mean(samples, axis=1)
                empirical_prob = np.mean(sample_means >= a)
                empirical_probs.append(empirical_prob)
                
                # 이론적 확률
                theoretical_probs.append(theoretical_prob(n))
            
            # 로그 스케일 비교
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            ax1.semilogy(n_values, empirical_probs, 'bo-', linewidth=2, 
                        markersize=8, label='Empirical')
            ax1.semilogy(n_values, theoretical_probs, 'r--', linewidth=2, 
                        label='Theoretical')
            ax1.set_xlabel('Sample Size n')
            ax1.set_ylabel('P(X̄ ≥ a)')
            ax1.set_title(f'Large Deviations: P(X̄ ≥ {a})')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # rate function 그래프
            a_range = np.linspace(0.1, 5, 1000)
            rate_values = a_range - 1 - np.log(a_range)
            
            ax2.plot(a_range, rate_values, 'purple', linewidth=3)
            ax2.axvline(true_mean, color='red', linestyle='--', 
                       label=f'True mean = {true_mean}')
            ax2.axvline(a, color='orange', linestyle=':', 
                       label=f'Deviation point = {a}')
            ax2.set_xlabel('a')
            ax2.set_ylabel('I(a)')
            ax2.set_title('Rate Function I(a) = a - 1 - log(a)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"\n편차 수준 a = {a}")
            print(f"이론적 rate function I(a) = {rate_function_theoretical:.4f}")
            for i, n in enumerate(n_values):
                print(f"n = {n}: 경험적 = {empirical_probs[i]:.2e}, "
                      f"이론적 = {theoretical_probs[i]:.2e}")
        
        cramer_theorem()
    
    # ==================== 11. 집중부등식 ====================
    
    def concentration_inequalities(self) -> None:
        """집중부등식들"""
        print("\n=== 집중부등식 ===")
        
        def demonstrate_inequalities():
            """여러 집중부등식 시연"""
            n = 1000
            n_trials = 5000
            
            # 베르누이 확률변수들의 합
            p = 0.3
            X = np.random.binomial(n, p, n_trials)
            S_n = X  # 이미 합
            mean_S = n * p
            
            # 여러 t 값에서 확률 계산
            t_values = np.linspace(0, 100, 50)
            
            empirical_probs = []
            chernoff_bounds = []
            hoeffding_bounds = []
            bennett_bounds = []
            
            for t in t_values:
                # 경험적 확률
                empirical_prob = np.mean(S_n - mean_S >= t)
                empirical_probs.append(empirical_prob)
                
                # 체르노프 경계 (베르누이용)
                if t > 0:
                    h = t / n
                    if h < 1 - p:
                        chernoff = np.exp(-n * (p + h) * np.log((p + h)/p) - n * h)
                    else:
                        chernoff = 0
                else:
                    chernoff = 1
                chernoff_bounds.append(chernoff)
                
                # 호프딩 부등식
                hoeffding = np.exp(-2 * t**2 / n) if t > 0 else 1
                hoeffding_bounds.append(hoeffding)
                
                # 베넷 부등식
                sigma_sq = n * p * (1 - p)  # 분산
                if t > 0:
                    h = t / sigma_sq
                    bennett = np.exp(-sigma_sq * ((1 + h) * np.log(1 + h) - h))
                else:
                    bennett = 1
                bennett_bounds.append(bennett)
            
            # 시각화
            plt.figure(figsize=(12, 8))
            plt.semilogy(t_values, empirical_probs, 'ko-', linewidth=2, 
                        markersize=4, label='Empirical')
            plt.semilogy(t_values, chernoff_bounds, 'r--', linewidth=2, 
                        label='Chernoff Bound')
            plt.semilogy(t_values, hoeffding_bounds, 'b:', linewidth=2, 
                        label='Hoeffding Bound')
            plt.semilogy(t_values, bennett_bounds, 'g-.', linewidth=2, 
                        label='Bennett Bound')
            
            plt.xlabel('Deviation t')
            plt.ylabel('P(Sₙ - E[Sₙ] ≥ t)')
            plt.title('Concentration Inequalities Comparison')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
            
            # 부등식들의 성능 비교
            print(f"\nn = {n}, p = {p}, 평균 = {mean_S}")
            print(f"t = 50에서:")
            idx_50 = np.argmin(np.abs(t_values - 50))
            print(f"  경험적: {empirical_probs[idx_50]:.2e}")
            print(f"  체르노프: {chernoff_bounds[idx_50]:.2e}")
            print(f"  호프딩: {hoeffding_bounds[idx_50]:.2e}")
            print(f"  베넷: {bennett_bounds[idx_50]:.2e}")
        
        demonstrate_inequalities()
    
    def mcdiarmid_inequality(self) -> None:
        """맥디어미드 부등식"""
        print("\n=== 맥디어미드 부등식 ===")
        
        def bounded_difference_function():
            """유계차이 함수의 집중성"""
            print("맥디어미드 부등식: |f(x) - f(x')| ≤ c_i (i번째 좌표만 다를 때)")
            print("P(|f(X) - E[f(X)]| ≥ t) ≤ 2exp(-2t²/Σc_i²)")
            
            # 예시: 가장 긴 증가 부분수열의 길이
            n = 100
            n_trials = 1000
            
            def longest_increasing_subsequence(arr):
                """가장 긴 증가 부분수열의 길이"""
                if not arr:
                    return 0
                
                lis = [1] * len(arr)
                for i in range(1, len(arr)):
                    for j in range(i):
                        if arr[j] < arr[i]:
                            lis[i] = max(lis[i], lis[j] + 1)
                return max(lis)
            
            # 여러 시행
            lis_lengths = []
            for _ in range(n_trials):
                permutation = np.random.permutation(n)
                lis_length = longest_increasing_subsequence(permutation)
                lis_lengths.append(lis_length)
            
            # 통계
            mean_lis = np.mean(lis_lengths)
            std_lis = np.std(lis_lengths)
            
            # 맥디어미드 부등식: c_i ≤ 1 (하나의 원소 변경)
            # 따라서 Σc_i² ≤ n
            t_values = np.linspace(0, 10, 100)
            mcdiarmid_bounds = 2 * np.exp(-2 * t_values**2 / n)
            
            # 경험적 확률
            empirical_probs = []
            for t in t_values:
                empirical_prob = np.mean(np.abs(lis_lengths - mean_lis) >= t)
                empirical_probs.append(empirical_prob)
            
            # 시각화
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # 분포
            ax1.hist(lis_lengths, bins=30, density=True, alpha=0.7, 
                    color='lightblue', edgecolor='black')
            ax1.axvline(mean_lis, color='red', linestyle='--', linewidth=2,
                       label=f'Mean = {mean_lis:.2f}')
            ax1.set_xlabel('LIS Length')
            ax1.set_ylabel('Density')
            ax1.set_title(f'Distribution of LIS Length (n = {n})')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 집중성
            ax2.semilogy(t_values, empirical_probs, 'b-', linewidth=2, 
                        label='Empirical')
            ax2.semilogy(t_values, mcdiarmid_bounds, 'r--', linewidth=2, 
                        label='McDiarmid Bound')
            ax2.set_xlabel('Deviation t')
            ax2.set_ylabel('P(|f(X) - E[f(X)]| ≥ t)')
            ax2.set_title('McDiarmid Inequality')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"평균 LIS 길이: {mean_lis:.2f} ± {std_lis:.2f}")
            print(f"이론적 예측: √n = {np.sqrt(n):.2f} (Erdős-Szekeres)")
        
        bounded_difference_function()
    
    # ==================== 12. 극값이론 ====================
    
    def extreme_value_theory(self) -> None:
        """극값이론"""
        print("\n=== 극값이론 ===")
        
        def fisher_tippett_gnedenko():
            """피셔-티펫-그네덴코 정리"""
            print("극값의 극한분포 (Fisher-Tippett-Gnedenko):")
            print("1. Gumbel: Λ(x) = exp(-exp(-x))")
            print("2. Fréchet: Φ_α(x) = exp(-x^{-α}) (x > 0)")
            print("3. Weibull: Ψ_α(x) = exp(-((-x)^α)) (x < 0)")
            
            n_values = [100, 500, 1000, 5000]
            n_trials = 1000
            
            # 서로 다른 분포에서의 최댓값
            distributions = [
                ('Normal', lambda size: np.random.normal(0, 1, size), 'Gumbel'),
                ('Exponential', lambda size: np.random.exponential(1, size), 'Gumbel'),
                ('Pareto α=2', lambda size: (np.random.pareto(2, size) + 1), 'Fréchet'),
                ('Uniform[0,1]', lambda size: np.random.uniform(0, 1, size), 'Weibull')
            ]
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.flatten()
            
            for idx, (name, sampler, limit_type) in enumerate(distributions):
                maxima = []
                
                for n in n_values:
                    max_values = []
                    for _ in range(n_trials):
                        samples = sampler(n)
                        max_values.append(np.max(samples))
                    maxima.append(max_values)
                
                # 정규화된 최댓값들
                for i, (n, max_vals) in enumerate(zip(n_values, maxima)):
                    if name == 'Normal':
                        # 정규분포: a_n = √(2log n), b_n = √(2log n) - (log log n + log(4π))/(2√(2log n))
                        a_n = np.sqrt(2 * np.log(n))
                        b_n = a_n - (np.log(np.log(n)) + np.log(4*np.pi)) / (2 * a_n)
                        normalized = (np.array(max_vals) - b_n) / a_n
                    elif name == 'Exponential':
                        # 지수분포: a_n = 1, b_n = log n
                        a_n = 1
                        b_n = np.log(n)
                        normalized = (np.array(max_vals) - b_n) / a_n
                    else:
                        # 단순 정규화
                        normalized = (np.array(max_vals) - np.mean(max_vals)) / np.std(max_vals)
                    
                    if i == len(n_values) - 1:  # 가장 큰 n만 표시
                        axes[idx].hist(normalized, bins=50, density=True, alpha=0.7, 
                                     label=f'n = {n}')
                
                # 극한분포 겹치기
                x = np.linspace(-4, 4, 1000)
                if limit_type == 'Gumbel':
                    limit_dist = np.exp(-x) * np.exp(-np.exp(-x))
                    axes[idx].plot(x, limit_dist, 'r-', linewidth=3, label='Gumbel')
                
                axes[idx].set_title(f'{name} → {limit_type}')
                axes[idx].set_xlabel('Normalized Maximum')
                axes[idx].set_ylabel('Density')
                axes[idx].legend()
                axes[idx].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        fisher_tippett_gnedenko()
    
    def peaks_over_threshold(self) -> None:
        """임계값 초과 방법 (POT)"""
        print("\n=== Peaks Over Threshold (POT) ===")
        
        # 일반화 파레토 분포
        def gpd_analysis():
            """일반화 파레토 분포 분석"""
            # 데이터 생성 (heavy-tailed)
            n = 10000
            data = np.random.pareto(2, n) + 1  # Pareto + 1
            
            # 임계값 설정 (95% 분위수)
            threshold = np.percentile(data, 95)
            exceedances = data[data > threshold] - threshold
            
            print(f"임계값: {threshold:.3f}")
            print(f"초과 개수: {len(exceedances)}")
            
            # GPD 피팅
            # GPD: F(x) = 1 - (1 + ξx/β)^{-1/ξ} (ξ ≠ 0)
            # 또는 F(x) = 1 - exp(-x/β) (ξ = 0)
            
            # scipy를 이용한 피팅
            try:
                shape, loc, scale = stats.genpareto.fit(exceedances, floc=0)
                print(f"GPD 모수: ξ = {shape:.4f}, β = {scale:.4f}")
                
                # 시각화
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
                
                # 히스토그램과 피팅된 분포
                ax1.hist(exceedances, bins=50, density=True, alpha=0.7, 
                        color='lightcoral', edgecolor='black', label='Data')
                
                x = np.linspace(0, np.max(exceedances), 1000)
                fitted_pdf = stats.genpareto.pdf(x, shape, loc=0, scale=scale)
                ax1.plot(x, fitted_pdf, 'b-', linewidth=3, label='Fitted GPD')
                
                ax1.set_xlabel('Exceedance')
                ax1.set_ylabel('Density')
                ax1.set_title('GPD Fitting to Exceedances')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                # Q-Q plot
                theoretical_quantiles = stats.genpareto.ppf(
                    np.linspace(0.01, 0.99, len(exceedances)), shape, scale=scale)
                empirical_quantiles = np.sort(exceedances)
                
                ax2.scatter(theoretical_quantiles, empirical_quantiles, alpha=0.6)
                ax2.plot([0, np.max(empirical_quantiles)], [0, np.max(empirical_quantiles)], 
                        'r--', linewidth=2, label='y = x')
                ax2.set_xlabel('Theoretical Quantiles')
                ax2.set_ylabel('Empirical Quantiles')
                ax2.set_title('Q-Q Plot: GPD')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.show()
                
                # 극값 지수와 return level
                xi = shape
                if xi > 0:
                    print(f"Heavy tail: ξ = {xi:.4f} > 0")
                    print("분포에 유한한 끝점이 없음")
                else:
                    print(f"Light tail: ξ = {xi:.4f} ≤ 0")
                
            except Exception as e:
                print(f"GPD 피팅 실패: {e}")
        
        gpd_analysis()
    
    # ==================== 13. 경험과정과 Glivenko-Cantelli ====================
    
    def empirical_processes(self) -> None:
        """경험과정과 극한 정리"""
        print("\n=== 경험과정과 Glivenko-Cantelli ===")
        
        def glivenko_cantelli_theorem():
            """글리벤코-칸텔리 정리"""
            print("글리벤코-칸텔리: sup_x |F_n(x) - F(x)| → 0 a.s.")
            
            # 표준정규분포에서
            true_cdf = stats.norm.cdf
            n_values = [50, 100, 200, 500, 1000]
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            x_grid = np.linspace(-3, 3, 1000)
            true_F = true_cdf(x_grid)
            
            # 경험분포함수들
            colors = plt.cm.viridis(np.linspace(0, 1, len(n_values)))
            kolmogorov_distances = []
            
            for i, n in enumerate(n_values):
                samples = np.random.normal(0, 1, n)
                empirical_F = np.array([np.mean(samples <= x) for x in x_grid])
                
                # 콜모고로프 거리
                ks_distance = np.max(np.abs(empirical_F - true_F))
                kolmogorov_distances.append(ks_distance)
                
                if i % 2 == 0:  # 일부만 표시
                    ax1.plot(x_grid, empirical_F, color=colors[i], 
                           linewidth=2, alpha=0.8, label=f'n = {n}')
            
            ax1.plot(x_grid, true_F, 'black', linewidth=3, label='True CDF')
            ax1.set_xlabel('x')
            ax1.set_ylabel('F(x)')
            ax1.set_title('Empirical vs True CDF')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 콜모고로프 거리의 수렴
            ax2.loglog(n_values, kolmogorov_distances, 'ro-', linewidth=2, 
                      markersize=8, label='K-S Distance')
            ax2.loglog(n_values, 1.36/np.sqrt(n_values), 'b--', linewidth=2, 
                      label='1.36/√n (asymptotic)')
            ax2.set_xlabel('Sample Size n')
            ax2.set_ylabel('sup |F_n(x) - F(x)|')
            ax2.set_title('Glivenko-Cantelli Convergence')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        def donsker_theorem():
            """돈스커 정리 (브라운 다리)"""
            print("\n돈스커 정리: √n(F_n - F) ⇒ 브라운 다리")
            
            n = 500
            n_realizations = 100
            
            # 균등분포에서 (F(x) = x)
            x_grid = np.linspace(0, 1, 101)
            
            empirical_processes = []
            for _ in range(n_realizations):
                samples = np.random.uniform(0, 1, n)
                empirical_F = np.array([np.mean(samples <= x) for x in x_grid])
                true_F = x_grid  # 균등분포의 CDF
                scaled_diff = np.sqrt(n) * (empirical_F - true_F)
                empirical_processes.append(scaled_diff)
            
            # 브라운 다리 시뮬레이션
            def brownian_bridge(t_grid):
                """브라운 다리 B(t) = W(t) - tW(1)"""
                dt = t_grid[1] - t_grid[0]
                dW = np.random.normal(0, np.sqrt(dt), len(t_grid) - 1)
                W = np.cumsum(np.concatenate([[0], dW]))
                return W - t_grid * W[-1]
            
            brownian_bridges = [brownian_bridge(x_grid) for _ in range(n_realizations)]
            
            # 시각화
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
            
            # 경험과정들
            for i in range(min(20, n_realizations)):
                ax1.plot(x_grid, empirical_processes[i], alpha=0.6, linewidth=0.8)
            ax1.set_xlabel('x')
            ax1.set_ylabel('√n (F_n(x) - F(x))')
            ax1.set_title('Empirical Processes')
            ax1.grid(True, alpha=0.3)
            
            # 브라운 다리들
            for i in range(min(20, n_realizations)):
                ax2.plot(x_grid, brownian_bridges[i], alpha=0.6, linewidth=0.8)
            ax2.set_xlabel('t')
            ax2.set_ylabel('B(t)')
            ax2.set_title('Brownian Bridges')
            ax2.grid(True, alpha=0.3)
            
            # 분포 비교 (중간점에서)
            mid_idx = len(x_grid) // 2
            empirical_values = [proc[mid_idx] for proc in empirical_processes]
            bridge_values = [bridge[mid_idx] for bridge in brownian_bridges]
            
            ax3.hist(empirical_values, bins=30, density=True, alpha=0.7, 
                    label='Empirical Process', color='lightblue')
            ax3.hist(bridge_values, bins=30, density=True, alpha=0.7, 
                    label='Brownian Bridge', color='orange')
            ax3.set_xlabel('Value at t = 0.5')
            ax3.set_ylabel('Density')
            ax3.set_title('Distribution Comparison')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            # 공분산 비교
            emp_cov = np.cov(np.array(empirical_processes).T)
            bridge_cov = np.cov(np.array(brownian_bridges).T)
            
            print(f"경험과정 공분산 (중심): {emp_cov[mid_idx, mid_idx]:.4f}")
            print(f"브라운 다리 공분산 (중심): {bridge_cov[mid_idx, mid_idx]:.4f}")
            print(f"이론적 공분산 t(1-t) = {x_grid[mid_idx] * (1 - x_grid[mid_idx]):.4f}")
        
        glivenko_cantelli_theorem()
        donsker_theorem()
    
    # ==================== 14. 정보이론과 엔트로피 ====================
    
    def information_theory_applications(self) -> None:
        """정보이론의 확률론적 응용"""
        print("\n=== 정보이론과 엔트로피 ===")
        
        def shannon_entropy():
            """섀넌 엔트로피와 상호정보량"""
            # 이산분포의 엔트로피
            probs = np.array([0.5, 0.3, 0.15, 0.05])
            entropy = -np.sum(probs * np.log2(probs))
            
            print(f"섀넌 엔트로피: H(X) = {entropy:.4f} bits")
            print(f"최대 엔트로피: log₂(4) = {np.log2(4):.4f} bits")
            
            # 연속분포의 미분 엔트로피
            # 정규분포: h(X) = ½log(2πeσ²)
            sigma_values = np.linspace(0.1, 3, 100)
            differential_entropies = 0.5 * np.log(2 * np.pi * np.e * sigma_values**2)
            
            # 상호정보량 시연
            n = 5000
            rho_values = np.linspace(0, 0.95, 20)
            mutual_informations = []
            
            for rho in rho_values:
                # 이변량 정규분포
                cov = [[1, rho], [rho, 1]]
                X, Y = np.random.multivariate_normal([0, 0], cov, n).T
                
                # 상호정보량: I(X;Y) = -½log(1 - ρ²) (이변량 정규)
                theoretical_mi = -0.5 * np.log(1 - rho**2)
                mutual_informations.append(theoretical_mi)
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 엔트로피 vs 확률분포
            ax1.bar(range(len(probs)), probs, alpha=0.7, color='skyblue')
            ax1.set_xlabel('Outcome')
            ax1.set_ylabel('Probability')
            ax1.set_title(f'Distribution (H = {entropy:.3f} bits)')
            ax1.grid(True, alpha=0.3)
            
            # 미분 엔트로피 vs 분산
            ax2.plot(sigma_values**2, differential_entropies, 'purple', linewidth=3)
            ax2.set_xlabel('Variance σ²')
            ax2.set_ylabel('Differential Entropy h(X)')
            ax2.set_title('Gaussian Differential Entropy')
            ax2.grid(True, alpha=0.3)
            
            # 상호정보량 vs 상관계수
            ax3.plot(rho_values, mutual_informations, 'green', linewidth=3)
            ax3.set_xlabel('Correlation ρ')
            ax3.set_ylabel('Mutual Information I(X;Y)')
            ax3.set_title('MI vs Correlation (Bivariate Gaussian)')
            ax3.grid(True, alpha=0.3)
            
            # KL 발산 예시
            # KL(P||Q) for two normal distributions
            mu1, sigma1 = 0, 1
            mu2_values = np.linspace(-2, 2, 100)
            sigma2 = 1.5
            
            kl_divergences = []
            for mu2 in mu2_values:
                # KL(N(μ₁,σ₁²)||N(μ₂,σ₂²)) = log(σ₂/σ₁) + (σ₁²+(μ₁-μ₂)²)/(2σ₂²) - ½
                kl = np.log(sigma2/sigma1) + (sigma1**2 + (mu1 - mu2)**2)/(2*sigma2**2) - 0.5
                kl_divergences.append(kl)
            
            ax4.plot(mu2_values, kl_divergences, 'red', linewidth=3)
            ax4.axvline(mu1, color='blue', linestyle='--', label=f'μ₁ = {mu1}')
            ax4.set_xlabel('μ₂')
            ax4.set_ylabel('KL(P||Q)')
            ax4.set_title('KL Divergence vs Mean Difference')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        shannon_entropy()
        
        # 데이터 처리 부등식
        print("\n데이터 처리 부등식:")
        print("X → Y → Z (마르코프 체인) ⇒ I(X;Z) ≤ I(X;Y)")
        print("정보는 처리 과정에서 감소하거나 유지됨")
    
    # ==================== 15. 확률적분과 이토 계산법 ====================
    
    def stochastic_integration(self) -> None:
        """확률적분과 이토 계산법"""
        print("\n=== 확률적분과 이토 계산법 ===")
        
        def ito_integral_properties():
            """이토 적분의 성질"""
            print("이토 적분: ∫ H dW (Itô integral)")
            print("성질: E[∫ H dW] = 0, E[(∫ H dW)²] = E[∫ H² dt]")
            
            # 시뮬레이션 설정
            T = 1.0
            n = 1000
            dt = T / n
            t = np.linspace(0, T, n + 1)
            n_paths = 1000
            
            # 간단한 이토 적분들
            integrals = {
                'W dW': [],           # ∫ W dW = ½(W²_T - T)
                't dW': [],           # ∫ t dW = TW_T - ∫ W dt
                'sin(W) dW': []       # 비선형 적분자
            }
            
            for _ in range(n_paths):
                # 브라운 운동 생성
                dW = np.random.normal(0, np.sqrt(dt), n)
                W = np.cumsum(np.concatenate([[0], dW]))
                
                # 1. ∫ W dW (이토 적분)
                ito_W_dW = np.sum(W[:-1] * dW)  # 왼쪽 끝점 사용
                integrals['W dW'].append(ito_W_dW)
                
                # 2. ∫ t dW
                ito_t_dW = np.sum(t[:-1] * dW)
                integrals['t dW'].append(ito_t_dW)
                
                # 3. ∫ sin(W) dW
                ito_sin_W_dW = np.sum(np.sin(W[:-1]) * dW)
                integrals['sin(W) dW'].append(ito_sin_W_dW)
            
            # 이론적 값들과 비교
            W_final_samples = []
            for _ in range(n_paths):
                dW = np.random.normal(0, np.sqrt(dt), n)
                W_T = np.sum(dW)
                W_final_samples.append(W_T)
            
            # ∫ W dW = ½(W²_T - T)의 이론값
            theoretical_W_dW = [0.5 * (w**2 - T) for w in W_final_samples]
            
            # 시각화
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.flatten()
            
            # ∫ W dW 비교
            ax = axes[0]
            ax.scatter(theoretical_W_dW, integrals['W dW'], alpha=0.6, s=10)
            min_val = min(min(theoretical_W_dW), min(integrals['W dW']))
            max_val = max(max(theoretical_W_dW), max(integrals['W dW']))
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
            ax.set_xlabel('½(W²_T - T)')
            ax.set_ylabel('∫ W dW')
            ax.set_title('Itô Integral: ∫ W dW')
            ax.grid(True, alpha=0.3)
            
            # ∫ t dW 분포 (정규분포여야 함)
            ax = axes[1]
            ax.hist(integrals['t dW'], bins=50, density=True, alpha=0.7, 
                   color='lightgreen', edgecolor='black')
            
            # 이론적 분포: N(0, ∫ t² dt) = N(0, T³/3)
            variance_theoretical = T**3 / 3
            x = np.linspace(-3*np.sqrt(variance_theoretical), 3*np.sqrt(variance_theoretical), 1000)
            theoretical_pdf = stats.norm.pdf(x, 0, np.sqrt(variance_theoretical))
            ax.plot(x, theoretical_pdf, 'r-', linewidth=3, label='Theoretical N(0, T³/3)')
            
            ax.set_xlabel('∫ t dW')
            ax.set_ylabel('Density')
            ax.set_title('Distribution of ∫ t dW')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # ∫ sin(W) dW 분포
            ax = axes[2]
            ax.hist(integrals['sin(W) dW'], bins=50, density=True, alpha=0.7, 
                   color='coral', edgecolor='black')
            ax.set_xlabel('∫ sin(W) dW')
            ax.set_ylabel('Density')
            ax.set_title('Distribution of ∫ sin(W) dW')
            ax.grid(True, alpha=0.3)
            
            # 적분들의 통계
            ax = axes[3]
            means = [np.mean(vals) for vals in integrals.values()]
            stds = [np.std(vals) for vals in integrals.values()]
            labels = list(integrals.keys())
            
            x_pos = range(len(labels))
            ax.bar(x_pos, means, yerr=stds, capsize=5, alpha=0.7, 
                  color=['blue', 'green', 'red'])
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels)
            ax.set_ylabel('Value')
            ax.set_title('Itô Integrals Statistics')
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"\n통계 요약:")
            print(f"∫ W dW: 평균 = {np.mean(integrals['W dW']):.4f}, 표준편차 = {np.std(integrals['W dW']):.4f}")
            print(f"∫ t dW: 평균 = {np.mean(integrals['t dW']):.4f}, 표준편차 = {np.std(integrals['t dW']):.4f}")
            print(f"이론적 ∫ t dW 표준편차: {np.sqrt(T**3/3):.4f}")
            
        ito_integral_properties()
    
    def ito_formula(self) -> None:
        """이토 공식의 응용"""
        print("\n=== 이토 공식 ===")
        
        def ito_formula_applications():
            """이토 공식의 다양한 응용"""
            print("이토 공식: df(X) = f'(X)dX + ½f''(X)(dX)²")
            print("브라운 운동에서 (dW)² = dt")
            
            T = 1.0
            n = 1000
            dt = T / n
            n_paths = 500
            
            # 여러 함수에 이토 공식 적용
            functions = [
                ('X²', lambda x: x**2, lambda x: 2*x, lambda x: 2),
                ('e^X', lambda x: np.exp(x), lambda x: np.exp(x), lambda x: np.exp(x)),
                ('sin(X)', lambda x: np.sin(x), lambda x: np.cos(x), lambda x: -np.sin(x)),
                ('log(1+X²)', lambda x: np.log(1+x**2), lambda x: 2*x/(1+x**2), lambda x: 2*(1-x**2)/(1+x**2)**2)
            ]
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.flatten()
            
            for idx, (name, f, f_prime, f_double_prime) in enumerate(functions):
                if idx >= 4:
                    break
                    
                direct_values = []
                ito_values = []
                
                for _ in range(n_paths):
                    # 브라운 운동
                    dW = np.random.normal(0, np.sqrt(dt), n)
                    W = np.cumsum(np.concatenate([[0], dW]))
                    
                    if name == 'log(1+X²)':
                        # 양수가 되도록 변환
                        X = np.abs(W) + 0.1
                    else:
                        X = W
                    
                    # 직접 계산
                    direct_value = f(X[-1]) - f(X[0])
                    direct_values.append(direct_value)
                    
                    # 이토 공식으로 계산
                    if name == 'log(1+X²)':
                        dX = np.diff(X)
                        integrand1 = f_prime(X[:-1]) * dX
                        integrand2 = 0.5 * f_double_prime(X[:-1]) * dt
                        ito_value = np.sum(integrand1) + np.sum(integrand2)
                    else:
                        integrand1 = f_prime(W[:-1]) * dW
                        integrand2 = 0.5 * f_double_prime(W[:-1]) * dt
                        ito_value = np.sum(integrand1) + np.sum(integrand2)
                    
                    ito_values.append(ito_value)
                
                # 비교 플롯
                axes[idx].scatter(direct_values, ito_values, alpha=0.6, s=10)
                
                min_val = min(min(direct_values), min(ito_values))
                max_val = max(max(direct_values), max(ito_values))
                axes[idx].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
                
                axes[idx].set_xlabel(f'Direct: {name}')
                axes[idx].set_ylabel(f'Itô Formula: {name}')
                axes[idx].set_title(f'Itô Formula Verification: {name}')
                axes[idx].grid(True, alpha=0.3)
                
                # 상관계수 계산
                correlation = np.corrcoef(direct_values, ito_values)[0, 1]
                axes[idx].text(0.05, 0.95, f'ρ = {correlation:.4f}', 
                             transform=axes[idx].transAxes, fontsize=12,
                             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            plt.tight_layout()
            plt.show()
            
            print("이토 공식 검증 완료 (상관계수 ≈ 1이면 정확)")
        
        ito_formula_applications()
    
    # ==================== 종합 데모 ====================
    
    def comprehensive_demo(self) -> None:
        """고급 확률론 기초의 종합 데모"""
        print("=" * 60)
        print("고급 확률론 기초 - 종합 데모")
        print("=" * 60)
        
        # 1. σ-대수와 측도론적 기초
        self.demonstrate_sigma_algebra()
        self.probability_measure_properties()
        
        # 2. 확률변수와 분포함수
        self.random_variable_theory()
        self.demonstrate_independence()
        
        # 3. 조건부 확률과 베이즈 정리
        self.conditional_probability_theory()
        self.conditional_expectation_properties()
        
        # 4. 특성함수와 생성함수
        self.characteristic_functions()
        self.moment_generating_functions()
        
        # 5. 수렴의 종류
        self.types_of_convergence()
        
        # 6. 극한정리
        self.central_limit_theorem_variations()
        self.law_of_large_numbers()
        
        # 7. 마팅게일 이론
        self.martingale_theory()
        
        # 8. 브라운 운동과 확률과정
        self.brownian_motion_construction()
        
        # 9. 약수렴과 분포수렴
        self.weak_convergence_theory()
        self.tightness_and_prokhorov()
        
        # 10. 대편차 이론
        self.large_deviations_principle()
        
        # 11. 집중부등식
        self.concentration_inequalities()
        self.mcdiarmid_inequality()
        
        # 12. 극값이론
        self.extreme_value_theory()
        self.peaks_over_threshold()
        
        # 13. 경험과정
        self.empirical_processes()
        
        # 14. 정보이론
        self.information_theory_applications()
        
        # 15. 확률적분
        self.stochastic_integration()
        self.ito_formula()

def main():
    """메인 실행 함수"""
    foundations = AdvancedProbabilityFoundations()
    
    print("고급 확률론 기초 (Advanced Probability Theory Foundations)")
    print("=" * 70)
    print()
    print("이 프로그램은 다음 주제들을 다룹니다:")
    print("• σ-대수와 측도론적 확률론")
    print("• 확률변수와 분포함수")
    print("• 독립성과 조건부 확률")
    print("• 특성함수와 모멘트 생성함수")
    print("• 다양한 수렴 개념들")
    print("• 극한정리 (CLT, LLN)")
    print("• 마팅게일 이론")
    print("• 브라운 운동과 확률과정")
    print("• 약수렴과 조밀성")
    print("• 대편차 이론")
    print("• 집중부등식")
    print("• 극값이론")
    print("• 경험과정")
    print("• 정보이론")
    print("• 확률적분과 이토 계산법")
    print()
    
    # 종합 데모 실행
    foundations.comprehensive_demo()
    
    print("\n" + "=" * 70)
    print("고급 확률론 기초 학습 완료!")
    print("다음: Day 65 - 확률과정론과 마팅게일 심화")
    print("=" * 70)

if __name__ == "__main__":
    main()