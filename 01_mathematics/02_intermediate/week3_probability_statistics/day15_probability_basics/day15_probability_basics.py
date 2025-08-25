"""
Day 15: 확률 기초와 분포 이론 실습
==================================

이 모듈은 확률론의 기본 개념과 주요 확률분포를 구현하고 시각화합니다.
베이즈 정리, 중심극한정리 등 핵심 개념들을 실습을 통해 학습합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import seaborn as sns
from scipy.special import comb, gamma
from matplotlib.patches import Rectangle
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class ProbabilityBasics:
    """확률론 기초 개념을 구현하는 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def classical_probability_demo(self):
        """고전적 확률 시연"""
        print("=== 고전적 확률 시연 ===")
        
        # 주사위 시뮬레이션
        n_trials = 10000
        dice_rolls = self.rng.randint(1, 7, n_trials)
        
        # 각 숫자가 나온 횟수
        counts = np.bincount(dice_rolls)[1:]  # 0 제외
        probs = counts / n_trials
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 빈도 막대그래프
        ax1.bar(range(1, 7), counts, alpha=0.7, color='skyblue')
        ax1.set_xlabel('Dice Number')
        ax1.set_ylabel('Frequency')
        ax1.set_title(f'Dice Roll Frequencies (n={n_trials})')
        ax1.set_xticks(range(1, 7))
        
        # 확률 막대그래프
        ax2.bar(range(1, 7), probs, alpha=0.7, color='lightcoral')
        ax2.axhline(y=1/6, color='red', linestyle='--', label='Theoretical (1/6)')
        ax2.set_xlabel('Dice Number')
        ax2.set_ylabel('Probability')
        ax2.set_title('Empirical Probabilities')
        ax2.set_xticks(range(1, 7))
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
        
        print(f"이론적 확률: {1/6:.4f}")
        print("실험적 확률:")
        for i, prob in enumerate(probs, 1):
            print(f"  {i}: {prob:.4f}")
            
    def bayes_theorem_demo(self):
        """베이즈 정리 시연 - 의료 진단 예제"""
        print("\n=== 베이즈 정리 시연: 의료 진단 ===")
        
        # 설정
        # 질병 유병률 (사전확률)
        P_disease = 0.01
        # 검사 정확도
        P_positive_given_disease = 0.95  # 민감도
        P_negative_given_no_disease = 0.90  # 특이도
        
        # 계산
        P_no_disease = 1 - P_disease
        P_positive_given_no_disease = 1 - P_negative_given_no_disease
        
        # 전확률 공식
        P_positive = (P_positive_given_disease * P_disease + 
                     P_positive_given_no_disease * P_no_disease)
        
        # 베이즈 정리
        P_disease_given_positive = (P_positive_given_disease * P_disease) / P_positive
        
        print(f"사전확률 P(질병) = {P_disease:.3f}")
        print(f"우도 P(양성|질병) = {P_positive_given_disease:.3f}")
        print(f"우도 P(양성|건강) = {P_positive_given_no_disease:.3f}")
        print(f"주변확률 P(양성) = {P_positive:.3f}")
        print(f"사후확률 P(질병|양성) = {P_disease_given_positive:.3f}")
        
        # 시각화
        categories = ['Before Test', 'After Positive Test']
        disease_probs = [P_disease, P_disease_given_positive]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(categories, disease_probs, color=['lightblue', 'salmon'], alpha=0.7)
        
        # 값 표시
        for bar, prob in zip(bars, disease_probs):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{prob:.3f}', ha='center', va='bottom', fontsize=12)
        
        ax.set_ylabel('Probability of Disease')
        ax.set_title('Bayes Theorem: Medical Diagnosis')
        ax.set_ylim(0, max(disease_probs) * 1.2)
        
        plt.tight_layout()
        plt.show()
        
    def conditional_probability_demo(self):
        """조건부 확률 시연"""
        print("\n=== 조건부 확률 시연 ===")
        
        # 카드 덱 시뮬레이션
        n_trials = 100000
        
        # 카드 생성 (1-13: 숫자, 14-26: 스페이드, 27-39: 하트, 40-52: 다이아몬드)
        suits = ['Spade', 'Heart', 'Diamond', 'Club']
        ranks = list(range(1, 14))  # A=1, K=13
        
        cards = []
        for suit in suits:
            for rank in ranks:
                cards.append((suit, rank))
        
        # 시뮬레이션
        spade_and_king = 0
        spade_count = 0
        king_count = 0
        total_cards = 0
        
        for _ in range(n_trials):
            card = cards[self.rng.randint(0, 52)]
            suit, rank = card
            
            total_cards += 1
            
            if suit == 'Spade':
                spade_count += 1
                if rank == 13:  # King
                    spade_and_king += 1
                    
            if rank == 13:
                king_count += 1
        
        # 확률 계산
        P_spade = spade_count / total_cards
        P_king = king_count / total_cards
        P_spade_and_king = spade_and_king / total_cards
        P_king_given_spade = spade_and_king / spade_count
        
        print(f"P(스페이드) = {P_spade:.4f} (이론값: {13/52:.4f})")
        print(f"P(킹) = {P_king:.4f} (이론값: {4/52:.4f})")
        print(f"P(스페이드 ∩ 킹) = {P_spade_and_king:.4f} (이론값: {1/52:.4f})")
        print(f"P(킹|스페이드) = {P_king_given_spade:.4f} (이론값: {1/13:.4f})")
        
        # 독립성 검증
        independence_check = abs(P_spade_and_king - P_spade * P_king)
        print(f"독립성 검증: |P(A∩B) - P(A)P(B)| = {independence_check:.6f}")

class DiscreteDistributions:
    """이산확률분포 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def bernoulli_demo(self, p=0.3):
        """베르누이 분포 시연"""
        print(f"\n=== 베르누이 분포 (p={p}) ===")
        
        # 이론값
        mean_theory = p
        var_theory = p * (1 - p)
        
        # 시뮬레이션
        n_samples = 10000
        samples = self.rng.binomial(1, p, n_samples)
        
        mean_empirical = np.mean(samples)
        var_empirical = np.var(samples)
        
        print(f"평균 - 이론: {mean_theory:.4f}, 실험: {mean_empirical:.4f}")
        print(f"분산 - 이론: {var_theory:.4f}, 실험: {var_empirical:.4f}")
        
        # 시각화
        counts = np.bincount(samples)
        probs = counts / n_samples
        
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar([0, 1], probs, alpha=0.7, color=['red', 'blue'], 
               label=['Failure', 'Success'])
        ax.axhline(y=1-p, color='red', linestyle='--', alpha=0.7)
        ax.axhline(y=p, color='blue', linestyle='--', alpha=0.7)
        ax.set_xlabel('Outcome')
        ax.set_ylabel('Probability')
        ax.set_title(f'Bernoulli Distribution (p={p})')
        ax.legend()
        
        plt.tight_layout()
        plt.show()
        
    def binomial_demo(self, n=20, p=0.3):
        """이항분포 시연"""
        print(f"\n=== 이항분포 (n={n}, p={p}) ===")
        
        # 이론값
        x = np.arange(0, n+1)
        pmf = [comb(n, k, exact=True) * (p**k) * ((1-p)**(n-k)) for k in x]
        mean_theory = n * p
        var_theory = n * p * (1 - p)
        
        # 시뮬레이션
        n_samples = 10000
        samples = self.rng.binomial(n, p, n_samples)
        
        mean_empirical = np.mean(samples)
        var_empirical = np.var(samples)
        
        print(f"평균 - 이론: {mean_theory:.4f}, 실험: {mean_empirical:.4f}")
        print(f"분산 - 이론: {var_theory:.4f}, 실험: {var_empirical:.4f}")
        
        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # PMF
        ax1.bar(x, pmf, alpha=0.7, color='skyblue', label='Theoretical PMF')
        ax1.set_xlabel('Number of Successes')
        ax1.set_ylabel('Probability')
        ax1.set_title(f'Binomial PMF (n={n}, p={p})')
        ax1.legend()
        
        # 히스토그램
        ax2.hist(samples, bins=x, density=True, alpha=0.7, color='lightcoral',
                edgecolor='black', label='Simulation')
        ax2.plot(x, pmf, 'bo-', alpha=0.8, label='Theoretical')
        ax2.set_xlabel('Number of Successes')
        ax2.set_ylabel('Probability')
        ax2.set_title('Simulation vs Theory')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
        
    def poisson_demo(self, lam=3.5):
        """포아송 분포 시연"""
        print(f"\n=== 포아송 분포 (λ={lam}) ===")
        
        # 이론값
        x = np.arange(0, 20)
        pmf = [(lam**k * np.exp(-lam)) / np.math.factorial(k) for k in x]
        mean_theory = lam
        var_theory = lam
        
        # 시뮬레이션
        n_samples = 10000
        samples = self.rng.poisson(lam, n_samples)
        
        mean_empirical = np.mean(samples)
        var_empirical = np.var(samples)
        
        print(f"평균 - 이론: {mean_theory:.4f}, 실험: {mean_empirical:.4f}")
        print(f"분산 - 이론: {var_theory:.4f}, 실험: {var_empirical:.4f}")
        
        # 포아송 근사 시연 (큰 n, 작은 p인 이항분포)
        n_binom, p_binom = 1000, lam/1000
        binom_samples = self.rng.binomial(n_binom, p_binom, n_samples)
        
        print(f"\n포아송 근사 (Binomial(n={n_binom}, p={p_binom:.6f}) ≈ Poisson({lam})):")
        print(f"이항분포 평균: {np.mean(binom_samples):.4f}")
        print(f"포아송분포 평균: {mean_empirical:.4f}")
        
        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # PMF 비교
        ax1.bar(x, pmf, alpha=0.7, color='green', label='Poisson PMF')
        ax1.set_xlabel('Number of Events')
        ax1.set_ylabel('Probability')
        ax1.set_title(f'Poisson Distribution (λ={lam})')
        ax1.legend()
        
        # 근사 비교
        bins = np.arange(0, max(max(samples), max(binom_samples)) + 1)
        ax2.hist(samples, bins=bins, density=True, alpha=0.7, 
                label='Poisson', color='green')
        ax2.hist(binom_samples, bins=bins, density=True, alpha=0.7,
                label=f'Binomial({n_binom}, {p_binom:.6f})', color='orange')
        ax2.set_xlabel('Number of Events')
        ax2.set_ylabel('Probability')
        ax2.set_title('Poisson Approximation')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()

class ContinuousDistributions:
    """연속확률분포 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def uniform_demo(self, a=2, b=8):
        """균등분포 시연"""
        print(f"\n=== 균등분포 Uniform({a}, {b}) ===")
        
        # 이론값
        mean_theory = (a + b) / 2
        var_theory = (b - a)**2 / 12
        
        # 시뮬레이션
        n_samples = 10000
        samples = self.rng.uniform(a, b, n_samples)
        
        mean_empirical = np.mean(samples)
        var_empirical = np.var(samples)
        
        print(f"평균 - 이론: {mean_theory:.4f}, 실험: {mean_empirical:.4f}")
        print(f"분산 - 이론: {var_theory:.4f}, 실험: {var_empirical:.4f}")
        
        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # PDF
        x = np.linspace(a-1, b+1, 1000)
        pdf = np.where((x >= a) & (x <= b), 1/(b-a), 0)
        
        ax1.plot(x, pdf, 'b-', linewidth=2, label='Theoretical PDF')
        ax1.fill_between(x, pdf, alpha=0.3)
        ax1.set_xlabel('x')
        ax1.set_ylabel('Probability Density')
        ax1.set_title(f'Uniform Distribution PDF')
        ax1.legend()
        
        # 히스토그램
        ax2.hist(samples, bins=50, density=True, alpha=0.7, 
                color='lightblue', edgecolor='black', label='Simulation')
        ax2.axhline(y=1/(b-a), color='red', linestyle='--', 
                   label=f'Theoretical (1/{b-a} = {1/(b-a):.3f})')
        ax2.set_xlabel('x')
        ax2.set_ylabel('Probability Density')
        ax2.set_title('Simulation vs Theory')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
        
    def normal_demo(self, mu=5, sigma=2):
        """정규분포 시연"""
        print(f"\n=== 정규분포 N({mu}, {sigma}²) ===")
        
        # 시뮬레이션
        n_samples = 10000
        samples = self.rng.normal(mu, sigma, n_samples)
        
        mean_empirical = np.mean(samples)
        var_empirical = np.var(samples)
        
        print(f"평균 - 이론: {mu:.4f}, 실험: {mean_empirical:.4f}")
        print(f"분산 - 이론: {sigma**2:.4f}, 실험: {var_empirical:.4f}")
        
        # 68-95-99.7 규칙 검증
        within_1sigma = np.sum(np.abs(samples - mu) <= sigma) / n_samples
        within_2sigma = np.sum(np.abs(samples - mu) <= 2*sigma) / n_samples
        within_3sigma = np.sum(np.abs(samples - mu) <= 3*sigma) / n_samples
        
        print(f"\n68-95-99.7 규칙 검증:")
        print(f"1σ 내: {within_1sigma:.4f} (이론: 0.6827)")
        print(f"2σ 내: {within_2sigma:.4f} (이론: 0.9545)")
        print(f"3σ 내: {within_3sigma:.4f} (이론: 0.9973)")
        
        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # PDF
        x = np.linspace(mu - 4*sigma, mu + 4*sigma, 1000)
        pdf = stats.norm.pdf(x, mu, sigma)
        
        ax1.plot(x, pdf, 'b-', linewidth=2, label='Theoretical PDF')
        ax1.fill_between(x, pdf, alpha=0.3)
        
        # 68-95-99.7 구간 표시
        for k, color in zip([1, 2, 3], ['red', 'orange', 'green']):
            x_fill = x[(x >= mu - k*sigma) & (x <= mu + k*sigma)]
            pdf_fill = pdf[(x >= mu - k*sigma) & (x <= mu + k*sigma)]
            ax1.fill_between(x_fill, pdf_fill, alpha=0.2, color=color,
                           label=f'{k}σ interval')
        
        ax1.set_xlabel('x')
        ax1.set_ylabel('Probability Density')
        ax1.set_title(f'Normal Distribution PDF')
        ax1.legend()
        
        # QQ plot
        stats.probplot(samples, dist="norm", plot=ax2)
        ax2.set_title('Q-Q Plot (Normality Check)')
        
        plt.tight_layout()
        plt.show()
        
    def exponential_demo(self, lam=0.5):
        """지수분포 시연"""
        print(f"\n=== 지수분포 Exp(λ={lam}) ===")
        
        # 이론값
        mean_theory = 1 / lam
        var_theory = 1 / lam**2
        
        # 시뮬레이션
        n_samples = 10000
        samples = self.rng.exponential(1/lam, n_samples)
        
        mean_empirical = np.mean(samples)
        var_empirical = np.var(samples)
        
        print(f"평균 - 이론: {mean_theory:.4f}, 실험: {mean_empirical:.4f}")
        print(f"분산 - 이론: {var_theory:.4f}, 실험: {var_empirical:.4f}")
        
        # 무기억성 검증
        s, t = 2, 3
        condition1 = samples > s
        condition2 = samples > s + t
        
        P_X_gt_s_plus_t_given_X_gt_s = np.sum(condition2) / np.sum(condition1)
        P_X_gt_t = np.sum(samples > t) / len(samples)
        
        print(f"\n무기억성 검증:")
        print(f"P(X > {s+t} | X > {s}) = {P_X_gt_s_plus_t_given_X_gt_s:.4f}")
        print(f"P(X > {t}) = {P_X_gt_t:.4f}")
        print(f"이론값: {np.exp(-lam*t):.4f}")
        
        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # PDF
        x = np.linspace(0, 10, 1000)
        pdf = lam * np.exp(-lam * x)
        
        ax1.plot(x, pdf, 'b-', linewidth=2, label='Theoretical PDF')
        ax1.fill_between(x, pdf, alpha=0.3)
        ax1.set_xlabel('x')
        ax1.set_ylabel('Probability Density')
        ax1.set_title(f'Exponential Distribution PDF (λ={lam})')
        ax1.legend()
        
        # 히스토그램과 무기억성
        ax2.hist(samples, bins=50, density=True, alpha=0.7, 
                color='lightgreen', edgecolor='black', label='Simulation')
        ax2.plot(x, pdf, 'r-', linewidth=2, label='Theoretical')
        ax2.axvline(x=s, color='orange', linestyle='--', label=f'x = {s}')
        ax2.axvline(x=s+t, color='red', linestyle='--', label=f'x = {s+t}')
        ax2.set_xlabel('x')
        ax2.set_ylabel('Probability Density')
        ax2.set_title('Simulation vs Theory')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()

class CentralLimitTheorem:
    """중심극한정리 시연 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def demonstrate_clt(self, distribution='uniform', n_samples_list=[1, 5, 10, 30]):
        """중심극한정리 시연"""
        print(f"\n=== 중심극한정리 시연: {distribution} 분포 ===")
        
        n_experiments = 5000
        
        # 원분포 설정
        if distribution == 'uniform':
            generate_sample = lambda n: self.rng.uniform(0, 1, n)
            true_mean = 0.5
            true_var = 1/12
        elif distribution == 'exponential':
            generate_sample = lambda n: self.rng.exponential(2, n)
            true_mean = 2
            true_var = 4
        elif distribution == 'poisson':
            generate_sample = lambda n: self.rng.poisson(3, n)
            true_mean = 3
            true_var = 3
        
        fig, axes = plt.subplots(2, len(n_samples_list), figsize=(16, 8))
        
        sample_means_all = []
        
        for i, n in enumerate(n_samples_list):
            # 표본평균들 생성
            sample_means = []
            for _ in range(n_experiments):
                sample = generate_sample(n)
                sample_means.append(np.mean(sample))
            
            sample_means = np.array(sample_means)
            sample_means_all.append(sample_means)
            
            # 표본평균의 통계량
            empirical_mean = np.mean(sample_means)
            empirical_var = np.var(sample_means)
            theoretical_var = true_var / n
            
            print(f"\nn = {n}:")
            print(f"  표본평균의 평균: {empirical_mean:.4f} (이론: {true_mean:.4f})")
            print(f"  표본평균의 분산: {empirical_var:.4f} (이론: {theoretical_var:.4f})")
            
            # 원분포 (첫 번째 행)
            if i == 0:
                original_sample = generate_sample(1000)
                axes[0, i].hist(original_sample, bins=30, density=True, alpha=0.7,
                              color='lightblue', edgecolor='black')
                axes[0, i].set_title(f'Original {distribution.title()}\nDistribution')
                axes[0, i].set_ylabel('Density')
            else:
                axes[0, i].axis('off')
            
            # 표본평균의 분포 (두 번째 행)
            axes[1, i].hist(sample_means, bins=30, density=True, alpha=0.7,
                           color='salmon', edgecolor='black', label='Empirical')
            
            # 이론적 정규분포 오버레이
            x = np.linspace(np.min(sample_means), np.max(sample_means), 100)
            theoretical_pdf = stats.norm.pdf(x, true_mean, np.sqrt(theoretical_var))
            axes[1, i].plot(x, theoretical_pdf, 'b-', linewidth=2, 
                           label='Theoretical N')
            
            axes[1, i].set_title(f'Sample Means\n(n = {n})')
            axes[1, i].set_xlabel('Sample Mean')
            axes[1, i].set_ylabel('Density')
            axes[1, i].legend()
            
        plt.tight_layout()
        plt.show()
        
        # 정규성 검정
        print("\n정규성 검정 (Shapiro-Wilk test):")
        for i, n in enumerate(n_samples_list):
            if len(sample_means_all[i]) > 3:  # 최소 샘플 크기
                stat, p_value = stats.shapiro(sample_means_all[i][:5000])  # 최대 5000개
                print(f"n = {n}: p-value = {p_value:.6f}", 
                      "정규분포" if p_value > 0.05 else "정규분포 아님")
                      
    def law_of_large_numbers(self, distribution='normal'):
        """큰 수의 법칙 시연"""
        print(f"\n=== 큰 수의 법칙 시연: {distribution} 분포 ===")
        
        # 분포 설정
        if distribution == 'normal':
            generate_sample = lambda: self.rng.normal(5, 2)
            true_mean = 5
        elif distribution == 'exponential':
            generate_sample = lambda: self.rng.exponential(2)
            true_mean = 2
        elif distribution == 'poisson':
            generate_sample = lambda: self.rng.poisson(3)
            true_mean = 3
        
        # 샘플 크기
        max_n = 10000
        ns = np.logspace(1, np.log10(max_n), 100).astype(int)
        
        # 누적 평균 계산
        cumulative_sum = 0
        cumulative_means = []
        
        samples = [generate_sample() for _ in range(max_n)]
        
        for n in ns:
            cumulative_mean = np.mean(samples[:n])
            cumulative_means.append(cumulative_mean)
        
        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 수렴 과정
        ax1.semilogx(ns, cumulative_means, 'b-', linewidth=1, alpha=0.8)
        ax1.axhline(y=true_mean, color='red', linestyle='--', linewidth=2,
                   label=f'True Mean = {true_mean}')
        ax1.set_xlabel('Sample Size (n)')
        ax1.set_ylabel('Sample Mean')
        ax1.set_title('Law of Large Numbers')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 오차의 수렴
        errors = np.abs(np.array(cumulative_means) - true_mean)
        ax2.loglog(ns, errors, 'g-', linewidth=1, alpha=0.8, label='|Sample Mean - True Mean|')
        ax2.loglog(ns, 1/np.sqrt(ns), 'r--', linewidth=2, label='1/√n (theoretical)')
        ax2.set_xlabel('Sample Size (n)')
        ax2.set_ylabel('Absolute Error')
        ax2.set_title('Convergence Rate')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"최종 표본평균 (n={max_n}): {cumulative_means[-1]:.6f}")
        print(f"이론적 평균: {true_mean}")
        print(f"절대오차: {abs(cumulative_means[-1] - true_mean):.6f}")

class JointDistributions:
    """결합분포와 독립성 클래스"""
    
    def __init__(self):
        """초기화"""
        self.rng = np.random.RandomState(42)
        
    def bivariate_normal_demo(self, mu1=0, mu2=0, sigma1=1, sigma2=1, rho=0.5):
        """이변량 정규분포 시연"""
        print(f"\n=== 이변량 정규분포 시연 ===")
        print(f"μ₁={mu1}, μ₂={mu2}, σ₁={sigma1}, σ₂={sigma2}, ρ={rho}")
        
        # 공분산 행렬
        cov_matrix = np.array([[sigma1**2, rho * sigma1 * sigma2],
                              [rho * sigma1 * sigma2, sigma2**2]])
        
        # 샘플 생성
        n_samples = 5000
        samples = self.rng.multivariate_normal([mu1, mu2], cov_matrix, n_samples)
        
        X, Y = samples[:, 0], samples[:, 1]
        
        # 통계량 계산
        empirical_mean_X = np.mean(X)
        empirical_mean_Y = np.mean(Y)
        empirical_cov = np.cov(X, Y)[0, 1]
        empirical_corr = np.corrcoef(X, Y)[0, 1]
        
        print(f"X 평균: {empirical_mean_X:.4f} (이론: {mu1})")
        print(f"Y 평균: {empirical_mean_Y:.4f} (이론: {mu2})")
        print(f"공분산: {empirical_cov:.4f} (이론: {rho * sigma1 * sigma2:.4f})")
        print(f"상관계수: {empirical_corr:.4f} (이론: {rho})")
        
        # 시각화
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
        
        # 산점도
        ax1.scatter(X, Y, alpha=0.6, s=1)
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_title(f'Bivariate Normal (ρ={rho})')
        ax1.grid(True, alpha=0.3)
        
        # X의 주변분포
        ax2.hist(X, bins=30, density=True, alpha=0.7, color='blue', edgecolor='black')
        x_range = np.linspace(np.min(X), np.max(X), 100)
        ax2.plot(x_range, stats.norm.pdf(x_range, mu1, sigma1), 'r-', linewidth=2)
        ax2.set_xlabel('X')
        ax2.set_ylabel('Density')
        ax2.set_title('Marginal Distribution of X')
        
        # Y의 주변분포
        ax3.hist(Y, bins=30, density=True, alpha=0.7, color='green', edgecolor='black')
        y_range = np.linspace(np.min(Y), np.max(Y), 100)
        ax3.plot(y_range, stats.norm.pdf(y_range, mu2, sigma2), 'r-', linewidth=2)
        ax3.set_xlabel('Y')
        ax3.set_ylabel('Density')
        ax3.set_title('Marginal Distribution of Y')
        
        # 2D 밀도 등고선
        x_mesh = np.linspace(np.min(X), np.max(X), 50)
        y_mesh = np.linspace(np.min(Y), np.max(Y), 50)
        X_mesh, Y_mesh = np.meshgrid(x_mesh, y_mesh)
        
        # 이변량 정규분포 PDF
        pos = np.dstack((X_mesh, Y_mesh))
        rv = stats.multivariate_normal([mu1, mu2], cov_matrix)
        
        contour = ax4.contour(X_mesh, Y_mesh, rv.pdf(pos), levels=10)
        ax4.scatter(X[:500], Y[:500], alpha=0.3, s=1, color='red')
        ax4.set_xlabel('X')
        ax4.set_ylabel('Y')
        ax4.set_title('Density Contours')
        
        plt.tight_layout()
        plt.show()
        
    def independence_test(self):
        """독립성 검정 시연"""
        print("\n=== 독립성 검정 시연 ===")
        
        n_samples = 10000
        
        # Case 1: 독립인 경우
        X_indep = self.rng.normal(0, 1, n_samples)
        Y_indep = self.rng.normal(0, 1, n_samples)
        
        # Case 2: 종속인 경우
        X_dep = self.rng.normal(0, 1, n_samples)
        Y_dep = 2 * X_dep + self.rng.normal(0, 0.5, n_samples)
        
        # 상관계수 계산
        corr_indep = np.corrcoef(X_indep, Y_indep)[0, 1]
        corr_dep = np.corrcoef(X_dep, Y_dep)[0, 1]
        
        print(f"독립인 경우 상관계수: {corr_indep:.4f}")
        print(f"종속인 경우 상관계수: {corr_dep:.4f}")
        
        # 시각화
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 독립인 경우
        ax1.scatter(X_indep[:1000], Y_indep[:1000], alpha=0.6, s=2)
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_title(f'Independent Case (ρ = {corr_indep:.3f})')
        ax1.grid(True, alpha=0.3)
        
        # 종속인 경우
        ax2.scatter(X_dep[:1000], Y_dep[:1000], alpha=0.6, s=2, color='red')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_title(f'Dependent Case (ρ = {corr_dep:.3f})')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

def main():
    """메인 실행 함수"""
    print("Day 15: 확률 기초와 분포 이론 실습")
    print("=" * 50)
    
    # 1. 확률 기초
    prob_basics = ProbabilityBasics()
    prob_basics.classical_probability_demo()
    prob_basics.bayes_theorem_demo()
    prob_basics.conditional_probability_demo()
    
    # 2. 이산분포
    discrete = DiscreteDistributions()
    discrete.bernoulli_demo(p=0.3)
    discrete.binomial_demo(n=20, p=0.3)
    discrete.poisson_demo(lam=3.5)
    
    # 3. 연속분포
    continuous = ContinuousDistributions()
    continuous.uniform_demo(a=2, b=8)
    continuous.normal_demo(mu=5, sigma=2)
    continuous.exponential_demo(lam=0.5)
    
    # 4. 중심극한정리
    clt = CentralLimitTheorem()
    clt.demonstrate_clt('uniform', [1, 5, 10, 30])
    clt.law_of_large_numbers('normal')
    
    # 5. 결합분포
    joint = JointDistributions()
    joint.bivariate_normal_demo(rho=0.7)
    joint.independence_test()
    
    print("\n" + "=" * 50)
    print("Day 15 실습 완료!")
    print("확률의 기본 개념과 주요 분포들을 실습을 통해 학습했습니다.")
    print("다음은 Day 16: 베이지안 추론 기초입니다.")

if __name__ == "__main__":
    main()