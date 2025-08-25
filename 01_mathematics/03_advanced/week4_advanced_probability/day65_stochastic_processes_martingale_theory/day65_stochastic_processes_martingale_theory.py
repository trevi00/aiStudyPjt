"""
Day 65: 확률과정론과 마팅게일 심화 (Stochastic Processes and Advanced Martingale Theory)
Week 4: 확률론 심화 (Advanced Probability Theory)

확률과정의 일반이론, 필터링, 적응성, 정지시간, 선택정리,
마팅게일 수렴정리, 이차변이, 이토 적분, 세미마팅게일,
포아송 과정, 점과정, 레비 과정, SDE, 확산과정,
마르코프 성질, 생성자, 포텐셜 이론, 확률해석,
Feynman-Kac, 점프-확산, 필터링, 대편차, 거친 경로
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, integrate, optimize, linalg
from scipy.special import gamma, beta, erf, factorial
import seaborn as sns
from typing import List, Tuple, Callable, Optional, Union, Dict
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

class StochasticProcessesMartingaleTheory:
    """확률과정론과 마팅게일 심화 이론을 구현한 클래스"""
    
    def __init__(self):
        """초기화"""
        np.random.seed(42)
    
    # ==================== 1. 확률과정의 일반이론 ====================
    
    def stochastic_process_basics(self) -> None:
        """확률과정의 기본 구조"""
        print("=== 확률과정의 일반이론 ===")
        
        def finite_dimensional_distributions():
            """유한차원 분포와 콜모고로프 일관성"""
            # 브라운 운동의 유한차원 분포
            T = 1.0
            n_times = 5
            times = np.linspace(0, T, n_times)
            
            # 이론적 공분산 행렬: Cov[W_s, W_t] = min(s, t)
            cov_matrix = np.zeros((n_times, n_times))
            for i in range(n_times):
                for j in range(n_times):
                    cov_matrix[i, j] = min(times[i], times[j])
            
            print(f"시간 점들: {times}")
            print("공분산 행렬 (이론적):")
            print(cov_matrix)
            
            # 시뮬레이션으로 검증
            n_paths = 10000
            dt = T / (n_times - 1)
            
            brownian_values = np.zeros((n_paths, n_times))
            for i in range(n_paths):
                dW = np.random.normal(0, np.sqrt(dt), n_times - 1)
                W = np.cumsum(np.concatenate([[0], dW]))
                brownian_values[i, :] = W
            
            empirical_cov = np.cov(brownian_values.T)
            
            print("\n공분산 행렬 (경험적):")
            print(empirical_cov)
            
            # 오차 분석
            error = np.max(np.abs(cov_matrix - empirical_cov))
            print(f"\n최대 오차: {error:.6f}")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
            
            # 샘플 경로들
            for i in range(min(50, n_paths)):
                ax1.plot(times, brownian_values[i], alpha=0.3, linewidth=0.8)
            ax1.set_xlabel('Time')
            ax1.set_ylabel('W(t)')
            ax1.set_title('Brownian Motion Sample Paths')
            ax1.grid(True, alpha=0.3)
            
            # 이론적 공분산
            im1 = ax2.imshow(cov_matrix, cmap='Blues', aspect='auto')
            ax2.set_title('Theoretical Covariance')
            ax2.set_xlabel('Time Index')
            ax2.set_ylabel('Time Index')
            plt.colorbar(im1, ax=ax2)
            
            # 경험적 공분산
            im2 = ax3.imshow(empirical_cov, cmap='Blues', aspect='auto')
            ax3.set_title('Empirical Covariance')
            ax3.set_xlabel('Time Index')
            ax3.set_ylabel('Time Index')
            plt.colorbar(im2, ax=ax3)
            
            # 오차 히트맵
            error_matrix = np.abs(cov_matrix - empirical_cov)
            im3 = ax4.imshow(error_matrix, cmap='Reds', aspect='auto')
            ax4.set_title('Absolute Error')
            ax4.set_xlabel('Time Index')
            ax4.set_ylabel('Time Index')
            plt.colorbar(im3, ax=ax4)
            
            plt.tight_layout()
            plt.show()
        
        finite_dimensional_distributions()
    
    def path_regularity(self) -> None:
        """경로의 정칙성과 수정"""
        print("\n=== 경로의 정칙성 ===")
        
        def path_properties():
            """경로의 연속성과 변이"""
            T = 1.0
            n = 1000
            dt = T / n
            t = np.linspace(0, T, n + 1)
            
            # 브라운 운동
            dW = np.random.normal(0, np.sqrt(dt), n)
            W = np.cumsum(np.concatenate([[0], dW]))
            
            # 포아송 과정
            lam = 5  # 강도
            poisson_times = []
            current_time = 0
            while current_time < T:
                current_time += np.random.exponential(1/lam)
                if current_time < T:
                    poisson_times.append(current_time)
            
            N = np.zeros_like(t)
            for pt in poisson_times:
                N[t >= pt] += 1
            
            # 변이 계산
            def total_variation(path, times):
                """전변이 계산"""
                return np.sum(np.abs(np.diff(path)))
            
            def quadratic_variation(path, times):
                """이차변이 계산"""
                return np.sum(np.diff(path)**2)
            
            bm_total_var = total_variation(W, t)
            bm_quad_var = quadratic_variation(W, t)
            poisson_total_var = total_variation(N, t)
            poisson_quad_var = quadratic_variation(N, t)
            
            print(f"브라운 운동:")
            print(f"  전변이: {bm_total_var:.4f} (이론: ∞)")
            print(f"  이차변이: {bm_quad_var:.4f} (이론: {T})")
            
            print(f"\n포아송 과정:")
            print(f"  전변이: {poisson_total_var:.4f} (유한)")
            print(f"  이차변이: {poisson_quad_var:.4f}")
            print(f"  점프 개수: {len(poisson_times)}")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 브라운 운동 경로
            ax1.plot(t, W, 'b-', linewidth=1.5, label='Brownian Motion')
            ax1.set_xlabel('Time')
            ax1.set_ylabel('W(t)')
            ax1.set_title('Brownian Motion (Continuous, Infinite Variation)')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 포아송 과정 경로
            ax2.step(t, N, 'r-', linewidth=2, where='post', label='Poisson Process')
            ax2.scatter(poisson_times, [N[np.searchsorted(t, pt)] for pt in poisson_times], 
                       color='red', s=50, zorder=5)
            ax2.set_xlabel('Time')
            ax2.set_ylabel('N(t)')
            ax2.set_title('Poisson Process (Jump Discontinuities)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 증분의 분포 (브라운 운동)
            increments_bm = np.diff(W)
            ax3.hist(increments_bm, bins=50, density=True, alpha=0.7, 
                    color='blue', edgecolor='black', label='Empirical')
            
            x = np.linspace(np.min(increments_bm), np.max(increments_bm), 1000)
            theoretical = stats.norm.pdf(x, 0, np.sqrt(dt))
            ax3.plot(x, theoretical, 'r-', linewidth=3, label=f'N(0, {dt:.3f})')
            ax3.set_xlabel('Increment')
            ax3.set_ylabel('Density')
            ax3.set_title('Brownian Increments')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 증분의 분포 (포아송 과정)
            increments_poisson = np.diff(N)
            unique, counts = np.unique(increments_poisson, return_counts=True)
            probs = counts / len(increments_poisson)
            
            ax4.bar(unique, probs, alpha=0.7, color='red', edgecolor='black', 
                   label='Empirical')
            
            # 이론적 확률 (베르누이)
            theoretical_prob = stats.poisson.pmf(unique, lam * dt)
            ax4.plot(unique, theoretical_prob, 'ko-', linewidth=2, markersize=8,
                    label=f'Poisson({lam * dt:.3f})')
            ax4.set_xlabel('Increment')
            ax4.set_ylabel('Probability')
            ax4.set_title('Poisson Increments')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        path_properties()
    
    # ==================== 2. 마팅게일 이론의 심화 ====================
    
    def advanced_martingale_theory(self) -> None:
        """고급 마팅게일 이론"""
        print("\n=== 마팅게일 이론의 심화 ===")
        
        def doob_decomposition():
            """Doob 분해: 서브마팅게일 = 마팅게일 + 증가과정"""
            n = 1000
            
            # 서브마팅게일 생성: X_n = W_n + n/100 (드리프트 추가)
            drift_rate = 0.01
            dW = np.random.normal(0, 1, n)
            W = np.cumsum(np.concatenate([[0], dW]))
            
            # 서브마팅게일
            X = W + drift_rate * np.arange(n + 1)
            
            # Doob 분해
            # M_n = X_n - E[X_n | F_0] = X_n - drift_rate * n (단순화)
            # A_n = E[X_n | F_0] = drift_rate * n
            
            M = W  # 마팅게일 부분
            A = drift_rate * np.arange(n + 1)  # 증가 부분
            
            # 검증: X = M + A
            reconstruction_error = np.max(np.abs(X - (M + A)))
            
            print(f"Doob 분해 검증:")
            print(f"  재구성 오차: {reconstruction_error:.10f}")
            print(f"  증가성 확인: A는 단조증가 = {np.all(np.diff(A) >= 0)}")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            time_points = np.arange(n + 1)
            
            # 원본 서브마팅게일
            ax1.plot(time_points, X, 'b-', linewidth=2, label='Submartingale X')
            ax1.plot(time_points, M, 'g--', linewidth=2, label='Martingale M')
            ax1.plot(time_points, A, 'r:', linewidth=2, label='Increasing A')
            ax1.set_xlabel('Time')
            ax1.set_ylabel('Value')
            ax1.set_title('Doob Decomposition: X = M + A')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 마팅게일 성질 확인
            martingale_increments = np.diff(M)
            ax2.hist(martingale_increments, bins=50, density=True, alpha=0.7,
                    color='green', edgecolor='black')
            ax2.axvline(0, color='red', linestyle='--', linewidth=2,
                       label=f'Mean = {np.mean(martingale_increments):.4f}')
            ax2.set_xlabel('Martingale Increment')
            ax2.set_ylabel('Density')
            ax2.set_title('Martingale Increments (Mean ≈ 0)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 증가과정의 증분
            increasing_increments = np.diff(A)
            ax3.plot(time_points[1:], increasing_increments, 'r-', linewidth=2)
            ax3.axhline(drift_rate, color='blue', linestyle='--', linewidth=2,
                       label=f'Drift Rate = {drift_rate}')
            ax3.set_xlabel('Time')
            ax3.set_ylabel('Increment')
            ax3.set_title('Increasing Process Increments')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 조건부 기댓값 (마팅게일 성질)
            # E[M_{n+1} | F_n] = M_n
            window_size = 50
            conditional_expectations = []
            actual_values = []
            
            for i in range(window_size, n - window_size):
                # 간단한 조건부 기댓값 근사 (이동평균)
                cond_exp = M[i]  # 마팅게일이므로
                actual_val = M[i + 1]
                conditional_expectations.append(cond_exp)
                actual_values.append(actual_val)
            
            ax4.scatter(conditional_expectations, actual_values, alpha=0.6, s=10)
            min_val = min(min(conditional_expectations), min(actual_values))
            max_val = max(max(conditional_expectations), max(actual_values))
            ax4.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2,
                    label='E[M_{n+1}|F_n] = M_n')
            ax4.set_xlabel('E[M_{n+1} | F_n]')
            ax4.set_ylabel('M_{n+1}')
            ax4.set_title('Martingale Property')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        finite_dimensional_distributions()
    
    def stopping_times_optional_sampling(self) -> None:
        """정지시간과 선택정리"""
        print("\n=== 정지시간과 선택정리 ===")
        
        def optional_sampling_theorem():
            """선택정리 시연"""
            n = 5000
            n_trials = 1000
            
            # 단순 임의보행 (마팅게일)
            def random_walk_with_stopping():
                """정지시간이 있는 임의보행"""
                steps = np.random.choice([-1, 1], n)
                walk = np.cumsum(np.concatenate([[0], steps]))
                
                # 정지시간들
                barrier = 10
                first_passage = np.where(np.abs(walk) >= barrier)[0]
                if len(first_passage) > 0:
                    tau = first_passage[0]
                    return walk[tau], tau, walk
                else:
                    return walk[-1], n, walk
            
            # 여러 시행
            stopped_values = []
            stopping_times = []
            final_values = []
            
            for _ in range(n_trials):
                stopped_val, stop_time, path = random_walk_with_stopping()
                stopped_values.append(stopped_val)
                stopping_times.append(stop_time)
                final_values.append(path[-1])
            
            # 선택정리: E[M_τ] = E[M_0] = 0 (유계 정지시간에 대해)
            mean_stopped = np.mean(stopped_values)
            mean_final = np.mean(final_values)
            
            print(f"선택정리 검증:")
            print(f"  E[M_0] = 0")
            print(f"  E[M_τ] = {mean_stopped:.4f}")
            print(f"  E[M_n] = {mean_final:.4f}")
            print(f"  평균 정지시간: {np.mean(stopping_times):.2f}")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 샘플 경로들 (정지시간까지)
            for i in range(min(20, n_trials)):
                stopped_val, stop_time, path = random_walk_with_stopping()
                ax1.plot(range(len(path[:stop_time+1])), path[:stop_time+1], 
                        alpha=0.6, linewidth=1)
                ax1.scatter([stop_time], [stopped_val], color='red', s=20, zorder=5)
            
            ax1.axhline(10, color='red', linestyle='--', alpha=0.7)
            ax1.axhline(-10, color='red', linestyle='--', alpha=0.7)
            ax1.set_xlabel('Time')
            ax1.set_ylabel('Position')
            ax1.set_title('Random Walk with Stopping Times')
            ax1.grid(True, alpha=0.3)
            
            # 정지된 값들의 분포
            ax2.hist(stopped_values, bins=50, density=True, alpha=0.7,
                    color='orange', edgecolor='black')
            ax2.axvline(mean_stopped, color='red', linestyle='--', linewidth=2,
                       label=f'Mean = {mean_stopped:.3f}')
            ax2.axvline(0, color='blue', linestyle=':', linewidth=2,
                       label='Expected = 0')
            ax2.set_xlabel('Stopped Value M_τ')
            ax2.set_ylabel('Density')
            ax2.set_title('Distribution of Stopped Values')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 정지시간의 분포
            ax3.hist(stopping_times, bins=50, density=True, alpha=0.7,
                    color='green', edgecolor='black')
            ax3.set_xlabel('Stopping Time τ')
            ax3.set_ylabel('Density')
            ax3.set_title('Distribution of Stopping Times')
            ax3.grid(True, alpha=0.3)
            
            # 최종값들의 분포 (정지하지 않은 경우)
            ax4.hist(final_values, bins=50, density=True, alpha=0.7,
                    color='purple', edgecolor='black')
            ax4.axvline(mean_final, color='red', linestyle='--', linewidth=2,
                       label=f'Mean = {mean_final:.3f}')
            ax4.set_xlabel('Final Value M_n')
            ax4.set_ylabel('Density')
            ax4.set_title('Distribution of Final Values')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        optional_sampling_theorem()
    
    def martingale_convergence(self) -> None:
        """마팅게일 수렴정리"""
        print("\n=== 마팅게일 수렴정리 ===")
        
        def convergence_theorem():
            """마팅게일 수렴정리 시연"""
            n = 1000
            n_trials = 500
            
            # L¹-유계 마팅게일 생성
            # M_n = Σ_{k=1}^n X_k/k where X_k는 독립
            convergent_martingales = []
            
            for _ in range(n_trials):
                # 유계 독립 증분들
                increments = np.random.choice([-1, 1], n) / np.arange(1, n + 1)
                martingale = np.cumsum(increments)
                convergent_martingales.append(martingale)
            
            convergent_martingales = np.array(convergent_martingales)
            
            # 수렴성 분석
            final_values = convergent_martingales[:, -1]
            
            # 상향횡단 수 계산
            def upcrossing_number(path, a, b):
                """구간 [a, b]의 상향횡단 수"""
                below_a = path <= a
                above_b = path >= b
                
                upcrossings = 0
                in_interval = False
                
                for i in range(len(path)):
                    if below_a[i] and not in_interval:
                        in_interval = True
                    elif above_b[i] and in_interval:
                        upcrossings += 1
                        in_interval = False
                
                return upcrossings
            
            # 여러 구간에서 상향횡단 수
            intervals = [(-2, -1), (-1, 0), (0, 1), (1, 2)]
            avg_upcrossings = []
            
            for a, b in intervals:
                upcrossings = [upcrossing_number(path, a, b) for path in convergent_martingales]
                avg_upcrossings.append(np.mean(upcrossings))
            
            print(f"평균 상향횡단 수:")
            for i, (a, b) in enumerate(intervals):
                print(f"  [{a}, {b}]: {avg_upcrossings[i]:.2f}")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 마팅게일 경로들
            time_points = np.arange(n)
            for i in range(min(50, n_trials)):
                ax1.plot(time_points, convergent_martingales[i], alpha=0.3, linewidth=0.8)
            
            # 평균 경로
            mean_path = np.mean(convergent_martingales, axis=0)
            ax1.plot(time_points, mean_path, 'red', linewidth=3, label='Mean Path')
            ax1.set_xlabel('Time')
            ax1.set_ylabel('M_n')
            ax1.set_title('Convergent Martingales')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 최종값들의 분포
            ax2.hist(final_values, bins=50, density=True, alpha=0.7,
                    color='blue', edgecolor='black')
            ax2.axvline(np.mean(final_values), color='red', linestyle='--', linewidth=2,
                       label=f'Mean = {np.mean(final_values):.3f}')
            ax2.set_xlabel('M_∞')
            ax2.set_ylabel('Density')
            ax2.set_title('Distribution of Limit Values')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 분산의 진화
            variances = np.var(convergent_martingales, axis=0)
            ax3.plot(time_points, variances, 'purple', linewidth=2)
            ax3.set_xlabel('Time')
            ax3.set_ylabel('Var[M_n]')
            ax3.set_title('Variance Evolution')
            ax3.grid(True, alpha=0.3)
            
            # 상향횡단 수
            ax4.bar(range(len(intervals)), avg_upcrossings, alpha=0.7,
                   color='orange', edgecolor='black')
            ax4.set_xticks(range(len(intervals)))
            ax4.set_xticklabels([f'[{a}, {b}]' for a, b in intervals])
            ax4.set_ylabel('Average Upcrossings')
            ax4.set_title('Upcrossing Numbers')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            # 균등가적분성 확인
            truncation_levels = [1, 2, 5, 10, 20]
            truncated_expectations = []
            
            for c in truncation_levels:
                truncated = np.mean([np.mean(np.abs(path) * (np.abs(path) > c))
                                   for path in convergent_martingales])
                truncated_expectations.append(truncated)
            
            print(f"\n균등가적분성 (E[|M_n| 1_{{|M_n| > c}}]):")
            for c, exp_val in zip(truncation_levels, truncated_expectations):
                print(f"  c = {c}: {exp_val:.6f}")
        
        convergence_theorem()
    
    def martingale_inequalities(self) -> None:
        """마팅게일 부등식들"""
        print("\n=== 마팅게일 부등식들 ===")
        
        def doob_maximal_inequality():
            """Doob의 최대 부등식"""
            n = 1000
            n_trials = 5000
            
            # 마팅게일 생성
            martingales = []
            max_values = []
            final_values = []
            
            for _ in range(n_trials):
                dM = np.random.normal(0, 1, n)
                M = np.cumsum(np.concatenate([[0], dM]))
                martingales.append(M)
                max_values.append(np.max(np.abs(M)))
                final_values.append(M[-1])
            
            # Doob 부등식: P(max |M_n| ≥ λ) ≤ E[|M_N|^p]/λ^p
            lambda_values = np.linspace(1, 20, 50)
            p = 2  # L² 경우
            
            empirical_probs = []
            doob_bounds = []
            
            for lam in lambda_values:
                # 경험적 확률
                empirical_prob = np.mean(np.array(max_values) >= lam)
                empirical_probs.append(empirical_prob)
                
                # Doob 경계
                final_lp_norm = np.mean(np.abs(final_values)**p)
                doob_bound = final_lp_norm / (lam**p)
                doob_bounds.append(doob_bound)
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 마팅게일 경로들
            time_points = np.arange(n + 1)
            for i in range(min(20, n_trials)):
                ax1.plot(time_points, martingales[i], alpha=0.4, linewidth=0.8)
            ax1.set_xlabel('Time')
            ax1.set_ylabel('M_t')
            ax1.set_title('Martingale Paths')
            ax1.grid(True, alpha=0.3)
            
            # Doob 부등식
            ax2.loglog(lambda_values, empirical_probs, 'b-', linewidth=2,
                      label='Empirical P(max |M| ≥ λ)')
            ax2.loglog(lambda_values, doob_bounds, 'r--', linewidth=2,
                      label='Doob Bound')
            ax2.set_xlabel('λ')
            ax2.set_ylabel('Probability')
            ax2.set_title('Doob Maximal Inequality')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 최댓값과 최종값의 관계
            ax3.scatter(final_values, max_values, alpha=0.6, s=10)
            ax3.set_xlabel('Final Value |M_N|')
            ax3.set_ylabel('Maximum |max M_t|')
            ax3.set_title('Maximum vs Final Value')
            ax3.grid(True, alpha=0.3)
            
            # 분포들
            ax4.hist(max_values, bins=50, density=True, alpha=0.5,
                    color='blue', label='max |M_t|')
            ax4.hist(np.abs(final_values), bins=50, density=True, alpha=0.5,
                    color='red', label='|M_N|')
            ax4.set_xlabel('Value')
            ax4.set_ylabel('Density')
            ax4.set_title('Distribution Comparison')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"\n통계:")
            print(f"  평균 최댓값: {np.mean(max_values):.4f}")
            print(f"  평균 최종값: {np.mean(np.abs(final_values)):.4f}")
            print(f"  Doob 비율: {np.mean(max_values) / np.mean(np.abs(final_values)):.4f}")
        
        def azuma_hoeffding():
            """Azuma-Hoeffding 부등식"""
            print("\n--- Azuma-Hoeffding 부등식 ---")
            
            n = 500
            n_trials = 5000
            
            # 유계차이 마팅게일: |M_{k+1} - M_k| ≤ c_k
            c = 1  # 유계 상수
            
            martingale_values = []
            for _ in range(n_trials):
                increments = np.random.choice([-c, c], n)
                # 마팅게일로 만들기 위해 조정
                adjusted_increments = increments - np.mean(increments)
                martingale = np.cumsum(adjusted_increments)
                martingale_values.append(martingale[-1])
            
            # Azuma-Hoeffding: P(|M_n - M_0| ≥ t) ≤ 2exp(-t²/(2Σc_i²))
            t_values = np.linspace(0, 50, 100)
            empirical_probs = []
            azuma_bounds = []
            
            for t in t_values:
                empirical_prob = np.mean(np.abs(martingale_values) >= t)
                empirical_probs.append(empirical_prob)
                
                azuma_bound = 2 * np.exp(-t**2 / (2 * n * c**2))
                azuma_bounds.append(azuma_bound)
            
            # 시각화
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.hist(martingale_values, bins=50, density=True, alpha=0.7,
                    color='lightgreen', edgecolor='black')
            plt.axvline(0, color='red', linestyle='--', linewidth=2,
                       label=f'Mean = {np.mean(martingale_values):.3f}')
            plt.xlabel('M_n')
            plt.ylabel('Density')
            plt.title('Bounded Difference Martingale')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.subplot(1, 2, 2)
            plt.semilogy(t_values, empirical_probs, 'b-', linewidth=2,
                        label='Empirical')
            plt.semilogy(t_values, azuma_bounds, 'r--', linewidth=2,
                        label='Azuma-Hoeffding')
            plt.xlabel('Deviation t')
            plt.ylabel('P(|M_n| ≥ t)')
            plt.title('Azuma-Hoeffding Inequality')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"평균 최종값: {np.mean(martingale_values):.6f}")
            print(f"표준편차: {np.std(martingale_values):.4f}")
            print(f"이론적 표준편차: {c * np.sqrt(n):.4f}")
        
        doob_maximal_inequality()
        azuma_hoeffding()
    
    # ==================== 3. 이차변이와 확률적분 ====================
    
    def quadratic_variation_theory(self) -> None:
        """이차변이의 이론"""
        print("\n=== 이차변이와 확률적분 ===")
        
        def quadratic_variation_properties():
            """이차변이의 성질들"""
            T = 1.0
            n = 1000
            dt = T / n
            n_paths = 1000
            
            # 브라운 운동의 이차변이
            quadratic_variations = []
            cross_variations = []
            
            for _ in range(n_paths):
                # 두 독립 브라운 운동
                dW1 = np.random.normal(0, np.sqrt(dt), n)
                dW2 = np.random.normal(0, np.sqrt(dt), n)
                
                W1 = np.cumsum(np.concatenate([[0], dW1]))
                W2 = np.cumsum(np.concatenate([[0], dW2]))
                
                # ⟨W¹⟩_T = T
                qv1 = np.sum(dW1**2)
                quadratic_variations.append(qv1)
                
                # ⟨W¹, W²⟩_T = 0 (독립)
                cross_var = np.sum(dW1 * dW2)
                cross_variations.append(cross_var)
            
            print(f"이차변이 ⟨W⟩_T:")
            print(f"  이론값: {T}")
            print(f"  경험값: {np.mean(quadratic_variations):.4f} ± {np.std(quadratic_variations):.4f}")
            
            print(f"\n교차변이 ⟨W¹, W²⟩_T (독립):")
            print(f"  이론값: 0")
            print(f"  경험값: {np.mean(cross_variations):.6f} ± {np.std(cross_variations):.6f}")
            
            # 상관된 브라운 운동
            rho = 0.6
            correlated_cross_variations = []
            
            for _ in range(n_paths):
                dW1 = np.random.normal(0, np.sqrt(dt), n)
                dW2 = rho * dW1 + np.sqrt(1 - rho**2) * np.random.normal(0, np.sqrt(dt), n)
                
                cross_var_corr = np.sum(dW1 * dW2)
                correlated_cross_variations.append(cross_var_corr)
            
            print(f"\n교차변이 ⟨W¹, W²⟩_T (상관 ρ = {rho}):")
            print(f"  이론값: {rho * T}")
            print(f"  경험값: {np.mean(correlated_cross_variations):.4f} ± {np.std(correlated_cross_variations):.4f}")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 이차변이 분포
            ax1.hist(quadratic_variations, bins=50, density=True, alpha=0.7,
                    color='blue', edgecolor='black')
            ax1.axvline(T, color='red', linestyle='--', linewidth=2,
                       label=f'Theoretical = {T}')
            ax1.set_xlabel('⟨W⟩_T')
            ax1.set_ylabel('Density')
            ax1.set_title('Quadratic Variation Distribution')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 독립 교차변이
            ax2.hist(cross_variations, bins=50, density=True, alpha=0.7,
                    color='green', edgecolor='black')
            ax2.axvline(0, color='red', linestyle='--', linewidth=2,
                       label='Theoretical = 0')
            ax2.set_xlabel('⟨W¹, W²⟩_T')
            ax2.set_ylabel('Density')
            ax2.set_title('Cross Variation (Independent)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 상관 교차변이
            ax3.hist(correlated_cross_variations, bins=50, density=True, alpha=0.7,
                    color='orange', edgecolor='black')
            ax3.axvline(rho * T, color='red', linestyle='--', linewidth=2,
                       label=f'Theoretical = {rho * T}')
            ax3.set_xlabel('⟨W¹, W²⟩_T')
            ax3.set_ylabel('Density')
            ax3.set_title(f'Cross Variation (ρ = {rho})')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 이차변이의 시간 진화
            time_grid = np.linspace(0, T, 21)
            qv_evolution = np.zeros((n_paths, len(time_grid)))
            
            for path_idx in range(min(100, n_paths)):
                dW = np.random.normal(0, np.sqrt(dt), n)
                for t_idx, t in enumerate(time_grid):
                    end_idx = int(t * n)
                    if end_idx > 0:
                        qv_evolution[path_idx, t_idx] = np.sum(dW[:end_idx]**2)
            
            mean_qv = np.mean(qv_evolution[:100], axis=0)
            std_qv = np.std(qv_evolution[:100], axis=0)
            
            ax4.plot(time_grid, mean_qv, 'b-', linewidth=3, label='Empirical ⟨W⟩_t')
            ax4.fill_between(time_grid, mean_qv - std_qv, mean_qv + std_qv,
                           alpha=0.3, color='blue')
            ax4.plot(time_grid, time_grid, 'r--', linewidth=2, label='Theoretical t')
            ax4.set_xlabel('Time t')
            ax4.set_ylabel('⟨W⟩_t')
            ax4.set_title('Quadratic Variation Evolution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        doob_maximal_inequality()
    
    def ito_integral_properties(self) -> None:
        """이토 적분의 성질"""
        print("\n=== 이토 적분의 성질 ===")
        
        def ito_isometry():
            """이토 등거리 공식"""
            T = 1.0
            n = 1000
            dt = T / n
            n_trials = 5000
            
            # 다양한 적분자들
            integrand_functions = [
                ('Constant', lambda t: np.ones_like(t)),
                ('Linear', lambda t: t),
                ('Quadratic', lambda t: t**2),
                ('Sine', lambda t: np.sin(2*np.pi*t)),
                ('Exponential', lambda t: np.exp(-t))
            ]
            
            fig, axes = plt.subplots(2, 3, figsize=(18, 10))
            axes = axes.flatten()
            
            for idx, (name, h_func) in enumerate(integrand_functions):
                if idx >= 6:
                    break
                
                ito_integrals = []
                theoretical_variances = []
                
                for _ in range(n_trials):
                    dW = np.random.normal(0, np.sqrt(dt), n)
                    t_grid = np.linspace(dt, T, n)  # 0 제외
                    H = h_func(t_grid)
                    
                    # 이토 적분: ∫ H_s dW_s
                    ito_integral = np.sum(H * dW)
                    ito_integrals.append(ito_integral)
                    
                    # 이론적 분산: E[(∫ H dW)²] = ∫ H² dt
                    theoretical_var = np.sum(H**2 * dt)
                    theoretical_variances.append(theoretical_var)
                
                # 이토 등거리 검증
                empirical_var = np.var(ito_integrals)
                theoretical_var_mean = np.mean(theoretical_variances)
                
                print(f"\n{name} 적분자:")
                print(f"  경험적 분산: {empirical_var:.6f}")
                print(f"  이론적 분산: {theoretical_var_mean:.6f}")
                print(f"  오차: {abs(empirical_var - theoretical_var_mean):.8f}")
                
                if idx < 5:
                    # 적분값 분포
                    axes[idx].hist(ito_integrals, bins=50, density=True, alpha=0.7,
                                 color='lightblue', edgecolor='black')
                    
                    # 이론적 정규분포
                    x = np.linspace(np.min(ito_integrals), np.max(ito_integrals), 1000)
                    theoretical_pdf = stats.norm.pdf(x, 0, np.sqrt(theoretical_var_mean))
                    axes[idx].plot(x, theoretical_pdf, 'r-', linewidth=3,
                                 label=f'N(0, {theoretical_var_mean:.3f})')
                    
                    axes[idx].set_xlabel('∫ H dW')
                    axes[idx].set_ylabel('Density')
                    axes[idx].set_title(f'Itô Integral: {name}')
                    axes[idx].legend()
                    axes[idx].grid(True, alpha=0.3)
            
            # 마지막 서브플롯: 등거리 검증
            if len(integrand_functions) <= 5:
                empirical_vars = []
                theoretical_vars = []
                
                for name, h_func in integrand_functions:
                    ito_integrals = []
                    t_grid = np.linspace(dt, T, n)
                    H = h_func(t_grid)
                    theoretical_var = np.sum(H**2 * dt)
                    
                    for _ in range(1000):  # 더 적은 시행
                        dW = np.random.normal(0, np.sqrt(dt), n)
                        ito_integral = np.sum(H * dW)
                        ito_integrals.append(ito_integral)
                    
                    empirical_vars.append(np.var(ito_integrals))
                    theoretical_vars.append(theoretical_var)
                
                axes[5].scatter(theoretical_vars, empirical_vars, s=100, alpha=0.8)
                min_var = min(min(theoretical_vars), min(empirical_vars))
                max_var = max(max(theoretical_vars), max(empirical_vars))
                axes[5].plot([min_var, max_var], [min_var, max_var], 'r--', linewidth=2)
                axes[5].set_xlabel('Theoretical Variance ∫ H² dt')
                axes[5].set_ylabel('Empirical Variance')
                axes[5].set_title('Itô Isometry Verification')
                axes[5].grid(True, alpha=0.3)
                
                for i, name in enumerate([name for name, _ in integrand_functions]):
                    axes[5].annotate(name, (theoretical_vars[i], empirical_vars[i]),
                                   xytext=(5, 5), textcoords='offset points')
            
            plt.tight_layout()
            plt.show()
        
        ito_isometry()
    
    # ==================== 4. 포아송 과정과 점과정 ====================
    
    def poisson_processes(self) -> None:
        """포아송 과정과 점과정"""
        print("\n=== 포아송 과정과 점과정 ===")
        
        def compound_poisson():
            """복합 포아송 과정"""
            T = 10.0
            lam = 3  # 강도
            
            # 점프 크기 분포 (정규분포)
            jump_mean, jump_std = 0.5, 0.3
            
            n_paths = 100
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 복합 포아송 경로들
            all_final_values = []
            all_jump_times = []
            all_jump_sizes = []
            
            for path_idx in range(n_paths):
                # 포아송 도착시간들
                arrival_times = []
                current_time = 0
                while current_time < T:
                    current_time += np.random.exponential(1/lam)
                    if current_time < T:
                        arrival_times.append(current_time)
                
                # 점프 크기들
                n_jumps = len(arrival_times)
                jump_sizes = np.random.normal(jump_mean, jump_std, n_jumps)
                
                # 복합 포아송 과정 구성
                t_grid = np.linspace(0, T, 1000)
                compound_poisson = np.zeros_like(t_grid)
                
                for i, (jump_time, jump_size) in enumerate(zip(arrival_times, jump_sizes)):
                    compound_poisson[t_grid >= jump_time] += jump_size
                
                if path_idx < 20:  # 일부만 그리기
                    ax1.plot(t_grid, compound_poisson, alpha=0.6, linewidth=1)
                
                all_final_values.append(compound_poisson[-1])
                all_jump_times.extend(arrival_times)
                all_jump_sizes.extend(jump_sizes)
            
            ax1.set_xlabel('Time')
            ax1.set_ylabel('X(t)')
            ax1.set_title('Compound Poisson Process Paths')
            ax1.grid(True, alpha=0.3)
            
            # 점프 크기 분포
            ax2.hist(all_jump_sizes, bins=50, density=True, alpha=0.7,
                    color='orange', edgecolor='black', label='Empirical')
            
            x = np.linspace(np.min(all_jump_sizes), np.max(all_jump_sizes), 1000)
            theoretical = stats.norm.pdf(x, jump_mean, jump_std)
            ax2.plot(x, theoretical, 'r-', linewidth=3, label='Theoretical')
            ax2.set_xlabel('Jump Size')
            ax2.set_ylabel('Density')
            ax2.set_title('Jump Size Distribution')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 도착시간 간격
            inter_arrival_times = np.diff([0] + sorted(all_jump_times))
            ax3.hist(inter_arrival_times, bins=50, density=True, alpha=0.7,
                    color='green', edgecolor='black', label='Empirical')
            
            x = np.linspace(0, np.max(inter_arrival_times), 1000)
            theoretical = stats.expon.pdf(x, scale=1/lam)
            ax3.plot(x, theoretical, 'r-', linewidth=3, label=f'Exp({lam})')
            ax3.set_xlabel('Inter-arrival Time')
            ax3.set_ylabel('Density')
            ax3.set_title('Inter-arrival Times')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 최종값 분포
            ax4.hist(all_final_values, bins=50, density=True, alpha=0.7,
                    color='purple', edgecolor='black', label='Empirical')
            
            # 이론적 분포 (복합 포아송)
            # E[X_T] = λT * E[Y], Var[X_T] = λT * E[Y²]
            theoretical_mean = lam * T * jump_mean
            theoretical_var = lam * T * (jump_std**2 + jump_mean**2)
            
            x = np.linspace(np.min(all_final_values), np.max(all_final_values), 1000)
            theoretical = stats.norm.pdf(x, theoretical_mean, np.sqrt(theoretical_var))
            ax4.plot(x, theoretical, 'r-', linewidth=3, label='Normal Approx')
            ax4.axvline(theoretical_mean, color='blue', linestyle=':', linewidth=2,
                       label=f'E[X_T] = {theoretical_mean:.2f}')
            ax4.set_xlabel('X(T)')
            ax4.set_ylabel('Density')
            ax4.set_title('Final Value Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"\n복합 포아송 통계 (T = {T}):")
            print(f"  이론적 E[X_T]: {theoretical_mean:.4f}")
            print(f"  경험적 E[X_T]: {np.mean(all_final_values):.4f}")
            print(f"  이론적 Var[X_T]: {theoretical_var:.4f}")
            print(f"  경험적 Var[X_T]: {np.var(all_final_values):.4f}")
            print(f"  평균 점프 개수: {len(all_jump_times) / n_paths:.2f}")
            print(f"  이론적 점프 개수: {lam * T:.2f}")
        
        compound_poisson()
    
    def levy_processes(self) -> None:
        """레비 과정의 구조"""
        print("\n=== 레비 과정 ===")
        
        def levy_alpha_stable():
            """α-안정 레비 과정"""
            T = 1.0
            n = 1000
            dt = T / n
            n_paths = 200
            
            # α-안정분포 시뮬레이션 (Chambers-Mallows-Stuck 방법)
            def stable_random(alpha, beta, size):
                """α-안정 확률변수 생성"""
                if alpha == 2:
                    return np.random.normal(0, 1, size)
                
                U = np.random.uniform(-np.pi/2, np.pi/2, size)
                W = np.random.exponential(1, size)
                
                if alpha == 1:
                    return (2/np.pi) * ((np.pi/2 + beta*U) * np.tan(U) - 
                                       beta * np.log((np.pi/2)*W*np.cos(U)/(np.pi/2 + beta*U)))
                else:
                    t1 = np.sin(alpha * (U + np.arctan(beta * np.tan(np.pi*alpha/2)))) / (np.cos(U))**(1/alpha)
                    t2 = (np.cos(U - alpha*(U + np.arctan(beta*np.tan(np.pi*alpha/2)))) / W)**((1-alpha)/alpha)
                    return t1 * t2
            
            # 여러 α 값
            alpha_values = [2.0, 1.5, 1.0, 0.5]
            colors = ['blue', 'green', 'red', 'purple']
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            for i, alpha in enumerate(alpha_values):
                if i < 4:
                    # 레비 과정 경로들
                    for path_idx in range(min(10, n_paths)):
                        if alpha == 2:
                            # 브라운 운동
                            dL = np.random.normal(0, np.sqrt(dt), n)
                        else:
                            # α-안정 증분들
                            dL = stable_random(alpha, 0, n) * (dt)**(1/alpha)
                        
                        L = np.cumsum(np.concatenate([[0], dL]))
                        
                        if path_idx < 5:  # 적은 수만 그리기
                            if i == 0:
                                ax1.plot(range(len(L)), L, alpha=0.6, linewidth=1, color=colors[i])
                            elif i == 1:
                                ax2.plot(range(len(L)), L, alpha=0.6, linewidth=1, color=colors[i])
                            elif i == 2:
                                ax3.plot(range(len(L)), L, alpha=0.6, linewidth=1, color=colors[i])
                            elif i == 3:
                                ax4.plot(range(len(L)), L, alpha=0.6, linewidth=1, color=colors[i])
            
            titles = [f'α = {alpha} Stable Process' for alpha in alpha_values]
            for ax, title in zip([ax1, ax2, ax3, ax4], titles):
                ax.set_xlabel('Time')
                ax.set_ylabel('L(t)')
                ax.set_title(title)
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            # 특성함수 확인
            print(f"\nα-안정분포의 특성함수:")
            print(f"log φ(u) = -γ|u|^α (1 - iβ sign(u) tan(πα/2))")
            
            for alpha in alpha_values[:3]:  # 일부만
                # 단일 증분의 특성함수 (경험적)
                if alpha == 2:
                    sample = np.random.normal(0, np.sqrt(dt), 10000)
                else:
                    sample = stable_random(alpha, 0, 10000) * (dt)**(1/alpha)
                
                # 경험적 특성함수
                u_values = np.linspace(-2, 2, 100)
                empirical_cf = np.array([np.mean(np.exp(1j * u * sample)) for u in u_values])
                
                print(f"  α = {alpha}: 특성함수 실부 평균 = {np.mean(np.real(empirical_cf)):.4f}")
        
        levy_alpha_stable()
    
    # ==================== 5. SDE와 확산과정 ====================
    
    def stochastic_differential_equations(self) -> None:
        """확률미분방정식"""
        print("\n=== 확률미분방정식 (SDE) ===")
        
        def ornstein_uhlenbeck():
            """Ornstein-Uhlenbeck 과정"""
            print("OU 과정: dX_t = -θX_t dt + σ dW_t")
            
            T = 5.0
            n = 1000
            dt = T / n
            t = np.linspace(0, T, n + 1)
            
            # 모수들
            theta = 2.0  # 복원력
            sigma = 1.0  # 노이즈 강도
            x0 = 2.0     # 초기값
            
            n_paths = 100
            
            # 정확한 해: X_t = X_0 e^{-θt} + σ∫_0^t e^{-θ(t-s)} dW_s
            # 분포: X_t ~ N(X_0 e^{-θt}, σ²(1-e^{-2θt})/(2θ))
            
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            ou_paths = []
            for _ in range(n_paths):
                # Euler-Maruyama 근사
                X = np.zeros(n + 1)
                X[0] = x0
                
                for i in range(n):
                    dW = np.random.normal(0, np.sqrt(dt))
                    X[i + 1] = X[i] + (-theta * X[i]) * dt + sigma * dW
                
                ou_paths.append(X)
                
                if len(ou_paths) <= 20:
                    ax1.plot(t, X, alpha=0.6, linewidth=1)
            
            ou_paths = np.array(ou_paths)
            
            # 이론적 평균과 분산
            theoretical_mean = x0 * np.exp(-theta * t)
            theoretical_var = sigma**2 * (1 - np.exp(-2 * theta * t)) / (2 * theta)
            
            # 경험적 평균과 분산
            empirical_mean = np.mean(ou_paths, axis=0)
            empirical_var = np.var(ou_paths, axis=0)
            
            ax1.plot(t, theoretical_mean, 'red', linewidth=3, label='E[X_t]')
            ax1.fill_between(t, theoretical_mean - np.sqrt(theoretical_var),
                           theoretical_mean + np.sqrt(theoretical_var),
                           alpha=0.3, color='red', label='±σ bounds')
            ax1.set_xlabel('Time')
            ax1.set_ylabel('X(t)')
            ax1.set_title(f'Ornstein-Uhlenbeck Process (θ={theta}, σ={sigma})')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 평균 비교
            ax2.plot(t, empirical_mean, 'b-', linewidth=2, label='Empirical')
            ax2.plot(t, theoretical_mean, 'r--', linewidth=2, label='Theoretical')
            ax2.set_xlabel('Time')
            ax2.set_ylabel('E[X(t)]')
            ax2.set_title('Mean Function')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 분산 비교
            ax3.plot(t, empirical_var, 'b-', linewidth=2, label='Empirical')
            ax3.plot(t, theoretical_var, 'r--', linewidth=2, label='Theoretical')
            ax3.set_xlabel('Time')
            ax3.set_ylabel('Var[X(t)]')
            ax3.set_title('Variance Function')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 정상분포 (t → ∞)
            stationary_var = sigma**2 / (2 * theta)
            final_values = ou_paths[:, -1]
            
            ax4.hist(final_values, bins=50, density=True, alpha=0.7,
                    color='lightblue', edgecolor='black', label='Empirical')
            
            x = np.linspace(np.min(final_values), np.max(final_values), 1000)
            stationary_pdf = stats.norm.pdf(x, 0, np.sqrt(stationary_var))
            ax4.plot(x, stationary_pdf, 'r-', linewidth=3, 
                    label=f'N(0, {stationary_var:.3f})')
            ax4.set_xlabel('X(T)')
            ax4.set_ylabel('Density')
            ax4.set_title('Long-term Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"\nOU 과정 통계 (T = {T}):")
            print(f"  정상분산: σ²/(2θ) = {stationary_var:.4f}")
            print(f"  경험적 최종분산: {np.var(final_values):.4f}")
            print(f"  복원시간: 1/θ = {1/theta:.4f}")
        
        def geometric_brownian_motion():
            """기하학적 브라운 운동"""
            print("\n--- 기하학적 브라운 운동 ---")
            print("dS_t = μS_t dt + σS_t dW_t")
            
            T = 1.0
            n = 1000
            dt = T / n
            t = np.linspace(0, T, n + 1)
            
            # 모수들
            mu = 0.05   # 드리프트
            sigma = 0.2 # 변동성
            S0 = 100    # 초기값
            
            n_paths = 100
            
            gbm_paths = []
            for _ in range(n_paths):
                dW = np.random.normal(0, np.sqrt(dt), n)
                W = np.cumsum(np.concatenate([[0], dW]))
                
                # 정확한 해: S_t = S_0 exp((μ - σ²/2)t + σW_t)
                S = S0 * np.exp((mu - sigma**2/2) * t + sigma * W)
                gbm_paths.append(S)
            
            gbm_paths = np.array(gbm_paths)
            
            # 로그 수익률
            log_returns = np.log(gbm_paths[:, 1:] / gbm_paths[:, :-1])
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # GBM 경로들
            for i in range(min(20, n_paths)):
                ax1.plot(t, gbm_paths[i], alpha=0.6, linewidth=1)
            
            # 이론적 평균
            theoretical_mean = S0 * np.exp(mu * t)
            ax1.plot(t, theoretical_mean, 'red', linewidth=3, label='E[S_t]')
            ax1.set_xlabel('Time')
            ax1.set_ylabel('S(t)')
            ax1.set_title('Geometric Brownian Motion')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 로그 수익률 분포
            all_log_returns = log_returns.flatten()
            ax2.hist(all_log_returns, bins=100, density=True, alpha=0.7,
                    color='green', edgecolor='black', label='Empirical')
            
            # 이론적 분포: log(S_{t+dt}/S_t) ~ N((μ-σ²/2)dt, σ²dt)
            theoretical_mean_lr = (mu - sigma**2/2) * dt
            theoretical_std_lr = sigma * np.sqrt(dt)
            
            x = np.linspace(np.min(all_log_returns), np.max(all_log_returns), 1000)
            theoretical_lr = stats.norm.pdf(x, theoretical_mean_lr, theoretical_std_lr)
            ax2.plot(x, theoretical_lr, 'r-', linewidth=3, label='Theoretical')
            ax2.set_xlabel('Log Return')
            ax2.set_ylabel('Density')
            ax2.set_title('Log Returns Distribution')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 최종값 분포 (로그정규)
            final_values = gbm_paths[:, -1]
            ax3.hist(final_values, bins=50, density=True, alpha=0.7,
                    color='orange', edgecolor='black', label='Empirical')
            
            # 이론적 로그정규분포
            # log S_T ~ N(log S_0 + (μ - σ²/2)T, σ²T)
            log_mean = np.log(S0) + (mu - sigma**2/2) * T
            log_std = sigma * np.sqrt(T)
            
            x = np.linspace(np.min(final_values), np.max(final_values), 1000)
            theoretical_final = stats.lognorm.pdf(x, log_std, scale=np.exp(log_mean))
            ax3.plot(x, theoretical_final, 'r-', linewidth=3, label='Log-normal')
            ax3.set_xlabel('S(T)')
            ax3.set_ylabel('Density')
            ax3.set_title('Final Value Distribution')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 변동성 추정 (realized volatility)
            realized_vols = []
            for path in gbm_paths:
                log_rets = np.log(path[1:] / path[:-1])
                realized_vol = np.sqrt(np.sum(log_rets**2))  # 이차변이의 제곱근
                realized_vols.append(realized_vol)
            
            ax4.hist(realized_vols, bins=50, density=True, alpha=0.7,
                    color='purple', edgecolor='black')
            ax4.axvline(sigma * np.sqrt(T), color='red', linestyle='--', linewidth=2,
                       label=f'Theoretical = {sigma * np.sqrt(T):.3f}')
            ax4.set_xlabel('Realized Volatility')
            ax4.set_ylabel('Density')
            ax4.set_title('Realized Volatility Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"\nGBM 통계:")
            print(f"  이론적 E[S_T]: {S0 * np.exp(mu * T):.4f}")
            print(f"  경험적 E[S_T]: {np.mean(final_values):.4f}")
            print(f"  이론적 realized vol: {sigma * np.sqrt(T):.4f}")
            print(f"  경험적 realized vol: {np.mean(realized_vols):.4f}")
        
        ornstein_uhlenbeck()
        geometric_brownian_motion()
    
    # ==================== 6. 마르코프 과정과 생성자 ====================
    
    def markov_processes_generators(self) -> None:
        """마르코프 과정과 생성자"""
        print("\n=== 마르코프 과정과 생성자 ===")
        
        def diffusion_generator():
            """확산과정의 생성자"""
            print("확산과정: dX_t = b(X_t)dt + σ(X_t)dW_t")
            print("생성자: Af(x) = b(x)f'(x) + ½σ²(x)f''(x)")
            
            # OU 과정의 생성자
            # dX_t = -θX_t dt + σ dW_t
            # A f(x) = -θx f'(x) + ½σ² f''(x)
            
            theta = 1.0
            sigma = 1.0
            
            # 테스트 함수: f(x) = x²
            def f(x):
                return x**2
            
            def f_prime(x):
                return 2*x
            
            def f_double_prime(x):
                return 2
            
            def generator_f(x):
                return -theta * x * f_prime(x) + 0.5 * sigma**2 * f_double_prime(x)
            
            # Af(x) = -θx(2x) + ½σ²(2) = -2θx² + σ²
            
            # 시뮬레이션으로 검증
            T = 1.0
            n = 1000
            dt = T / n
            n_trials = 5000
            
            dynkin_values = []
            generator_values = []
            
            for _ in range(n_trials):
                # OU 과정 시뮬레이션
                X = np.zeros(n + 1)
                X[0] = np.random.normal(0, sigma/np.sqrt(2*theta))  # 정상분포에서 시작
                
                for i in range(n):
                    dW = np.random.normal(0, np.sqrt(dt))
                    X[i + 1] = X[i] + (-theta * X[i]) * dt + sigma * dW
                
                # Dynkin 공식: E[f(X_T)] = f(X_0) + E[∫_0^T Af(X_s) ds]
                initial_value = f(X[0])
                final_value = f(X[-1])
                
                # 적분 ∫_0^T Af(X_s) ds
                generator_integral = np.sum([generator_f(X[i]) * dt for i in range(n)])
                
                dynkin_values.append(final_value - initial_value)
                generator_values.append(generator_integral)
            
            # Dynkin 공식 검증
            correlation = np.corrcoef(dynkin_values, generator_values)[0, 1]
            
            print(f"\nDynkin 공식 검증:")
            print(f"  상관계수: {correlation:.6f}")
            print(f"  f(X_T) - f(X_0)의 평균: {np.mean(dynkin_values):.6f}")
            print(f"  ∫Af(X_s)ds의 평균: {np.mean(generator_values):.6f}")
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # OU 과정 경로들
            for i in range(min(20, len(ou_paths))):
                t_grid = np.linspace(0, T, len(ou_paths[i]))
                ax1.plot(t_grid, ou_paths[i], alpha=0.6, linewidth=1)
            
            ax1.plot(np.linspace(0, T, n + 1), np.mean(ou_paths, axis=0), 
                    'red', linewidth=3, label='Mean Path')
            ax1.axhline(0, color='blue', linestyle='--', alpha=0.7)
            ax1.set_xlabel('Time')
            ax1.set_ylabel('X(t)')
            ax1.set_title('Ornstein-Uhlenbeck Paths')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Dynkin 공식 검증
            ax2.scatter(generator_values, dynkin_values, alpha=0.6, s=10)
            min_val = min(min(generator_values), min(dynkin_values))
            max_val = max(max(generator_values), max(dynkin_values))
            ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
            ax2.set_xlabel('∫ Af(X_s) ds')
            ax2.set_ylabel('f(X_T) - f(X_0)')
            ax2.set_title(f'Dynkin Formula (ρ = {correlation:.4f})')
            ax2.grid(True, alpha=0.3)
            
            # 생성자 함수 그래프
            x_range = np.linspace(-3, 3, 1000)
            generator_range = generator_f(x_range)
            
            ax3.plot(x_range, generator_range, 'purple', linewidth=3)
            ax3.axhline(0, color='red', linestyle='--', alpha=0.7)
            ax3.set_xlabel('x')
            ax3.set_ylabel('Af(x)')
            ax3.set_title('Generator Applied to f(x) = x²')
            ax3.grid(True, alpha=0.3)
            
            # 정상분포
            stationary_samples = [path[-1] for path in ou_paths]
            ax4.hist(stationary_samples, bins=50, density=True, alpha=0.7,
                    color='lightcoral', edgecolor='black', label='Empirical')
            
            x = np.linspace(np.min(stationary_samples), np.max(stationary_samples), 1000)
            stationary_theoretical = stats.norm.pdf(x, 0, sigma/np.sqrt(2*theta))
            ax4.plot(x, stationary_theoretical, 'r-', linewidth=3, label='Theoretical')
            ax4.set_xlabel('X')
            ax4.set_ylabel('Density')
            ax4.set_title('Stationary Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
        
        diffusion_generator()
    
    # ==================== 7. 점프-확산과정 ====================
    
    def jump_diffusion_processes(self) -> None:
        """점프-확산과정"""
        print("\n=== 점프-확산과정 ===")
        
        def merton_jump_diffusion():
            """Merton 점프-확산 모델"""
            print("Merton 모델: dS_t = μS_t dt + σS_t dW_t + S_{t-}∫(e^z - 1)μ(dt,dz)")
            
            T = 1.0
            n = 1000
            dt = T / n
            t = np.linspace(0, T, n + 1)
            
            # 모수들
            mu = 0.1        # 연속 드리프트
            sigma = 0.2     # 연속 변동성
            lam = 5         # 점프 강도
            jump_mean = -0.1 # 점프 평균 (로그 스케일)
            jump_std = 0.2   # 점프 표준편차
            S0 = 100        # 초기 가격
            
            n_paths = 100
            jump_diffusion_paths = []
            
            for _ in range(n_paths):
                S = np.zeros(n + 1)
                S[0] = S0
                
                for i in range(n):
                    # 연속 부분
                    dW = np.random.normal(0, np.sqrt(dt))
                    continuous_change = (mu - sigma**2/2) * dt + sigma * dW
                    
                    # 점프 부분
                    n_jumps = np.random.poisson(lam * dt)
                    jump_change = 0
                    if n_jumps > 0:
                        jump_sizes = np.random.normal(jump_mean, jump_std, n_jumps)
                        jump_change = np.sum(np.exp(jump_sizes) - 1)
                    
                    S[i + 1] = S[i] * (1 + continuous_change + jump_change)
                
                jump_diffusion_paths.append(S)
            
            jump_diffusion_paths = np.array(jump_diffusion_paths)
            
            # 비교를 위한 순수 GBM
            gbm_paths = []
            for _ in range(n_paths):
                dW = np.random.normal(0, np.sqrt(dt), n)
                W = np.cumsum(np.concatenate([[0], dW]))
                S_gbm = S0 * np.exp((mu - sigma**2/2) * t + sigma * W)
                gbm_paths.append(S_gbm)
            
            gbm_paths = np.array(gbm_paths)
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 경로 비교
            for i in range(min(10, n_paths)):
                ax1.plot(t, jump_diffusion_paths[i], alpha=0.6, linewidth=1, 
                        color='red', label='Jump-Diffusion' if i == 0 else '')
                ax1.plot(t, gbm_paths[i], alpha=0.6, linewidth=1,
                        color='blue', label='Pure GBM' if i == 0 else '')
            
            ax1.set_xlabel('Time')
            ax1.set_ylabel('S(t)')
            ax1.set_title('Jump-Diffusion vs Pure GBM')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 로그 수익률 비교
            jd_returns = np.log(jump_diffusion_paths[:, 1:] / jump_diffusion_paths[:, :-1]).flatten()
            gbm_returns = np.log(gbm_paths[:, 1:] / gbm_paths[:, :-1]).flatten()
            
            ax2.hist(jd_returns, bins=100, density=True, alpha=0.5,
                    color='red', label='Jump-Diffusion')
            ax2.hist(gbm_returns, bins=100, density=True, alpha=0.5,
                    color='blue', label='Pure GBM')
            ax2.set_xlabel('Log Return')
            ax2.set_ylabel('Density')
            ax2.set_title('Log Returns Comparison')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 꼬리 비교 (Q-Q plot)
            jd_sorted = np.sort(jd_returns)
            gbm_sorted = np.sort(gbm_returns)
            
            # 같은 길이로 맞추기
            min_len = min(len(jd_sorted), len(gbm_sorted))
            jd_quantiles = jd_sorted[:min_len]
            gbm_quantiles = gbm_sorted[:min_len]
            
            ax3.scatter(gbm_quantiles[::100], jd_quantiles[::100], alpha=0.6, s=10)
            min_q = min(np.min(gbm_quantiles), np.min(jd_quantiles))
            max_q = max(np.max(gbm_quantiles), np.max(jd_quantiles))
            ax3.plot([min_q, max_q], [min_q, max_q], 'r--', linewidth=2)
            ax3.set_xlabel('GBM Quantiles')
            ax3.set_ylabel('Jump-Diffusion Quantiles')
            ax3.set_title('Q-Q Plot: Tail Comparison')
            ax3.grid(True, alpha=0.3)
            
            # 변동성 클러스터링
            jd_vol_proxy = np.abs(jd_returns.reshape(n_paths, -1))
            avg_vol_series = np.mean(jd_vol_proxy, axis=0)
            
            ax4.plot(avg_vol_series[:200], 'red', linewidth=1.5, alpha=0.8)
            ax4.set_xlabel('Time')
            ax4.set_ylabel('|Log Return|')
            ax4.set_title('Volatility Clustering in Jump-Diffusion')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            # 통계적 특성
            print(f"\n통계적 비교:")
            print(f"Jump-Diffusion:")
            print(f"  평균 수익률: {np.mean(jd_returns):.6f}")
            print(f"  변동성: {np.std(jd_returns):.6f}")
            print(f"  왜도: {stats.skew(jd_returns):.4f}")
            print(f"  첨도: {stats.kurtosis(jd_returns):.4f}")
            
            print(f"\nPure GBM:")
            print(f"  평균 수익률: {np.mean(gbm_returns):.6f}")
            print(f"  변동성: {np.std(gbm_returns):.6f}")
            print(f"  왜도: {stats.skew(gbm_returns):.4f}")
            print(f"  첨도: {stats.kurtosis(gbm_returns):.4f}")
        
        diffusion_generator()
    
    # ==================== 8. 필터링과 상태추정 ====================
    
    def filtering_theory(self) -> None:
        """필터링 이론"""
        print("\n=== 필터링과 상태추정 ===")
        
        def kalman_filtering():
            """칼만 필터링"""
            print("선형 시스템:")
            print("dX_t = AX_t dt + B dW_t¹  (상태방정식)")
            print("dY_t = CX_t dt + D dW_t²  (관측방정식)")
            
            T = 5.0
            n = 500
            dt = T / n
            t = np.linspace(0, T, n + 1)
            
            # 시스템 모수들 (스칼라 경우)
            A = -0.5  # 상태 동역학
            B = 1.0   # 상태 노이즈
            C = 1.0   # 관측 행렬
            D = 0.5   # 관측 노이즈
            
            # 초기 조건
            x0 = 2.0
            P0 = 1.0  # 초기 공분산
            
            # 실제 시스템 시뮬레이션
            X_true = np.zeros(n + 1)
            Y_obs = np.zeros(n + 1)
            X_true[0] = x0
            
            for i in range(n):
                dW1 = np.random.normal(0, np.sqrt(dt))
                dW2 = np.random.normal(0, np.sqrt(dt))
                
                X_true[i + 1] = X_true[i] + A * X_true[i] * dt + B * dW1
                Y_obs[i + 1] = Y_obs[i] + C * X_true[i] * dt + D * dW2
            
            # 칼만 필터 구현
            X_est = np.zeros(n + 1)  # 추정값
            P_est = np.zeros(n + 1)  # 공분산
            X_est[0] = x0
            P_est[0] = P0
            
            innovation = np.zeros(n)  # 혁신과정
            
            for i in range(n):
                # 예측 단계
                X_pred = X_est[i] + A * X_est[i] * dt
                P_pred = P_est[i] + (2*A*P_est[i] + B**2) * dt
                
                # 업데이트 단계
                dY = Y_obs[i + 1] - Y_obs[i]
                predicted_dY = C * X_est[i] * dt
                innovation[i] = dY - predicted_dY
                
                # 칼만 이득
                S = C**2 * P_pred * dt + D**2 * dt  # 혁신 분산
                K = (C * P_pred * dt) / S  # 칼만 이득
                
                X_est[i + 1] = X_pred + K * innovation[i]
                P_est[i + 1] = P_pred - K * C * P_pred * dt
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 상태 추정
            ax1.plot(t, X_true, 'b-', linewidth=2, label='True State')
            ax1.plot(t, X_est, 'r--', linewidth=2, label='Kalman Estimate')
            ax1.fill_between(t, X_est - 2*np.sqrt(P_est), X_est + 2*np.sqrt(P_est),
                           alpha=0.3, color='red', label='95% Confidence')
            ax1.set_xlabel('Time')
            ax1.set_ylabel('X(t)')
            ax1.set_title('Kalman Filtering')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 관측
            ax2.plot(t, Y_obs, 'g-', linewidth=2, label='Observations')
            ax2.plot(t, np.cumsum(np.concatenate([[0], C * X_true[:-1] * dt])), 
                    'b--', linewidth=2, label='True Signal')
            ax2.set_xlabel('Time')
            ax2.set_ylabel('Y(t)')
            ax2.set_title('Observations vs True Signal')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 추정 오차
            estimation_error = X_true - X_est
            ax3.plot(t, estimation_error, 'purple', linewidth=2)
            ax3.fill_between(t, -2*np.sqrt(P_est), 2*np.sqrt(P_est),
                           alpha=0.3, color='gray', label='Theoretical ±2σ')
            ax3.axhline(0, color='red', linestyle='--', alpha=0.7)
            ax3.set_xlabel('Time')
            ax3.set_ylabel('X_true - X_est')
            ax3.set_title('Estimation Error')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 혁신과정
            ax4.plot(range(len(innovation)), innovation, 'orange', linewidth=1)
            ax4.axhline(0, color='red', linestyle='--', alpha=0.7)
            ax4.set_xlabel('Time Step')
            ax4.set_ylabel('Innovation')
            ax4.set_title('Innovation Process')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            # 성능 통계
            mse = np.mean(estimation_error**2)
            print(f"\n칼만 필터 성능:")
            print(f"  MSE: {mse:.6f}")
            print(f"  최종 추정 분산: {P_est[-1]:.6f}")
            print(f"  혁신과정 평균: {np.mean(innovation):.6f}")
            print(f"  혁신과정 표준편차: {np.std(innovation):.6f}")
        
        kalman_filtering()
    
    # ==================== 9. 대편차와 거친 경로 ====================
    
    def large_deviations_rough_paths(self) -> None:
        """대편차와 거친 경로"""
        print("\n=== 대편차와 거친 경로 ===")
        
        def schilder_theorem():
            """Schilder 정리 (브라운 운동의 대편차)"""
            print("Schilder 정리: 브라운 운동 경로의 대편차")
            print("Rate function: I(f) = ½∫₀ᵀ |f'(t)|² dt (f abs. continuous)")
            
            T = 1.0
            n = 100  # 거친 격자
            dt = T / n
            n_paths = 10000
            
            # 목적 함수: 경로가 특정 함수에 가까울 확률
            target_function = lambda t: np.sin(2*np.pi*t)  # 목적 경로
            t_grid = np.linspace(0, T, n + 1)
            target_path = target_function(t_grid)
            
            # Rate function 계산
            # I(f) = ½∫ |f'|² dt for target function
            target_derivative = 2*np.pi * np.cos(2*np.pi*t_grid[:-1])
            rate_function_value = 0.5 * np.sum(target_derivative**2 * dt)
            
            # 브라운 운동 경로들 생성
            distances = []
            
            for _ in range(n_paths):
                dW = np.random.normal(0, np.sqrt(dt), n)
                W = np.cumsum(np.concatenate([[0], dW]))
                
                # L² 거리
                distance = np.sqrt(np.sum((W - target_path)**2 * dt))
                distances.append(distance)
            
            # 가까운 경로들의 비율
            tolerance_levels = np.linspace(0.1, 2.0, 20)
            probabilities = []
            theoretical_probs = []
            
            for tol in tolerance_levels:
                empirical_prob = np.mean(np.array(distances) <= tol)
                probabilities.append(empirical_prob)
                
                # 대편차 근사 (매우 근사적)
                theoretical_prob = np.exp(-rate_function_value / (2 * tol**2)) if tol > 0 else 0
                theoretical_probs.append(theoretical_prob)
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 목적 경로와 샘플들
            ax1.plot(t_grid, target_path, 'red', linewidth=4, label='Target Path')
            
            # 가장 가까운 몇 개 경로들
            sorted_indices = np.argsort(distances)
            for i in range(5):
                dW = np.random.normal(0, np.sqrt(dt), n)
                W = np.cumsum(np.concatenate([[0], dW]))
                ax1.plot(t_grid, W, alpha=0.6, linewidth=1, color='blue')
            
            ax1.set_xlabel('Time')
            ax1.set_ylabel('Path Value')
            ax1.set_title('Target vs Sample Paths')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 거리 분포
            ax2.hist(distances, bins=50, density=True, alpha=0.7,
                    color='lightgreen', edgecolor='black')
            ax2.set_xlabel('L² Distance')
            ax2.set_ylabel('Density')
            ax2.set_title('Distance Distribution')
            ax2.grid(True, alpha=0.3)
            
            # 대편차 확률
            ax3.semilogy(tolerance_levels, probabilities, 'b-', linewidth=2,
                        label='Empirical')
            ax3.semilogy(tolerance_levels, theoretical_probs, 'r--', linewidth=2,
                        label='Large Deviation Approx')
            ax3.set_xlabel('Tolerance')
            ax3.set_ylabel('P(distance ≤ tolerance)')
            ax3.set_title('Schilder Theorem')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Rate function 값
            ax4.bar(['Target Function'], [rate_function_value], alpha=0.7, color='purple')
            ax4.set_ylabel('Rate Function I(f)')
            ax4.set_title(f'Rate Function Value = {rate_function_value:.4f}')
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"\nSchilder 정리 분석:")
            print(f"  목적 함수의 rate function: {rate_function_value:.6f}")
            print(f"  평균 L² 거리: {np.mean(distances):.4f}")
            print(f"  거리 ≤ 0.5인 비율: {np.mean(np.array(distances) <= 0.5):.6f}")
        
        schilder_theorem()
    
    # ==================== 10. 현대적 응용 ====================
    
    def modern_applications(self) -> None:
        """현대적 응용들"""
        print("\n=== 현대적 응용 ===")
        
        def stochastic_volatility():
            """확률적 변동성 모델"""
            print("Heston 모델:")
            print("dS_t = μS_t dt + √V_t S_t dW_t¹")
            print("dV_t = κ(θ - V_t)dt + σ√V_t dW_t²")
            print("⟨W¹, W²⟩ = ρ dt")
            
            T = 1.0
            n = 1000
            dt = T / n
            t = np.linspace(0, T, n + 1)
            
            # Heston 모수들
            mu = 0.05     # 드리프트
            kappa = 2.0   # 평균회귀 속도
            theta = 0.04  # 장기 분산
            sigma_v = 0.3 # vol of vol
            rho = -0.7    # 상관계수
            S0 = 100      # 초기 가격
            V0 = 0.04     # 초기 분산
            
            n_paths = 100
            heston_paths = []
            volatility_paths = []
            
            for _ in range(n_paths):
                S = np.zeros(n + 1)
                V = np.zeros(n + 1)
                S[0] = S0
                V[0] = V0
                
                for i in range(n):
                    # 상관된 브라운 운동들
                    Z1 = np.random.normal(0, np.sqrt(dt))
                    Z2 = np.random.normal(0, np.sqrt(dt))
                    
                    dW1 = Z1
                    dW2 = rho * Z1 + np.sqrt(1 - rho**2) * Z2
                    
                    # 분산 과정 (Feller 조건: 2κθ > σ_v²)
                    V[i + 1] = V[i] + kappa * (theta - V[i]) * dt + sigma_v * np.sqrt(max(V[i], 0)) * dW2
                    V[i + 1] = max(V[i + 1], 0)  # 양수 보장
                    
                    # 가격 과정
                    S[i + 1] = S[i] + mu * S[i] * dt + np.sqrt(max(V[i], 0)) * S[i] * dW1
                
                heston_paths.append(S)
                volatility_paths.append(V)
            
            heston_paths = np.array(heston_paths)
            volatility_paths = np.array(volatility_paths)
            
            # 비교: Black-Scholes with constant volatility
            constant_vol = np.sqrt(theta)  # 장기 분산의 제곱근
            bs_paths = []
            
            for _ in range(n_paths):
                dW = np.random.normal(0, np.sqrt(dt), n)
                W = np.cumsum(np.concatenate([[0], dW]))
                S_bs = S0 * np.exp((mu - constant_vol**2/2) * t + constant_vol * W)
                bs_paths.append(S_bs)
            
            bs_paths = np.array(bs_paths)
            
            # 시각화
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
            
            # 가격 경로들
            for i in range(min(20, n_paths)):
                ax1.plot(t, heston_paths[i], alpha=0.4, linewidth=1, color='red',
                        label='Heston' if i == 0 else '')
                ax1.plot(t, bs_paths[i], alpha=0.4, linewidth=1, color='blue',
                        label='Black-Scholes' if i == 0 else '')
            
            ax1.set_xlabel('Time')
            ax1.set_ylabel('S(t)')
            ax1.set_title('Heston vs Black-Scholes')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 변동성 경로들
            for i in range(min(20, n_paths)):
                ax2.plot(t, np.sqrt(volatility_paths[i]), alpha=0.6, linewidth=1)
            
            ax2.axhline(np.sqrt(theta), color='red', linestyle='--', linewidth=2,
                       label=f'Long-term vol = {np.sqrt(theta):.3f}')
            ax2.set_xlabel('Time')
            ax2.set_ylabel('√V(t)')
            ax2.set_title('Stochastic Volatility Paths')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 수익률 분포 비교
            heston_returns = np.log(heston_paths[:, 1:] / heston_paths[:, :-1]).flatten()
            bs_returns = np.log(bs_paths[:, 1:] / bs_paths[:, :-1]).flatten()
            
            ax3.hist(heston_returns, bins=100, density=True, alpha=0.5,
                    color='red', label='Heston')
            ax3.hist(bs_returns, bins=100, density=True, alpha=0.5,
                    color='blue', label='Black-Scholes')
            ax3.set_xlabel('Log Return')
            ax3.set_ylabel('Density')
            ax3.set_title('Return Distributions')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 변동성 분포
            final_vols = np.sqrt(volatility_paths[:, -1])
            ax4.hist(final_vols, bins=50, density=True, alpha=0.7,
                    color='orange', edgecolor='black')
            ax4.axvline(np.sqrt(theta), color='red', linestyle='--', linewidth=2,
                       label=f'Long-term = {np.sqrt(theta):.3f}')
            ax4.set_xlabel('√V(T)')
            ax4.set_ylabel('Density')
            ax4.set_title('Final Volatility Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
            
            print(f"\n모델 비교:")
            print(f"Heston:")
            print(f"  평균 수익률: {np.mean(heston_returns):.6f}")
            print(f"  변동성: {np.std(heston_returns):.6f}")
            print(f"  왜도: {stats.skew(heston_returns):.4f}")
            print(f"  첨도: {stats.kurtosis(heston_returns):.4f}")
            
            print(f"\nBlack-Scholes:")
            print(f"  평균 수익률: {np.mean(bs_returns):.6f}")
            print(f"  변동성: {np.std(bs_returns):.6f}")
            print(f"  왜도: {stats.skew(bs_returns):.4f}")
            print(f"  첨도: {stats.kurtosis(bs_returns):.4f}")
        
        stochastic_volatility()
    
    def fractional_brownian_motion(self) -> None:
        """분수 브라운 운동"""
        print("\n=== 분수 브라운 운동 ===")
        
        def fbm_simulation():
            """분수 브라운 운동 시뮬레이션"""
            print("분수 브라운 운동: B^H_t")
            print("Cov[B^H_s, B^H_t] = ½(|s|^{2H} + |t|^{2H} - |s-t|^{2H})")
            
            T = 1.0
            n = 200
            t = np.linspace(0, T, n + 1)
            
            # 여러 Hurst 지수
            hurst_values = [0.3, 0.5, 0.7, 0.9]
            n_paths = 50
            
            def generate_fbm(H, times):
                """Davies-Harte 방법으로 fBm 생성"""
                n = len(times) - 1
                dt = times[1] - times[0]
                
                # 공분산 행렬 구성
                cov_matrix = np.zeros((n + 1, n + 1))
                for i in range(n + 1):
                    for j in range(n + 1):
                        s, t = times[i], times[j]
                        cov_matrix[i, j] = 0.5 * (abs(s)**(2*H) + abs(t)**(2*H) - abs(s-t)**(2*H))
                
                # 촐레스키 분해
                try:
                    L = linalg.cholesky(cov_matrix, lower=True)
                    Z = np.random.normal(0, 1, n + 1)
                    return L @ Z
                except:
                    # 수치적 문제 시 근사
                    return np.random.normal(0, 1, n + 1) * np.sqrt(times)
            
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.flatten()
            
            for idx, H in enumerate(hurst_values):
                if idx < 4:
                    fbm_paths = []
                    
                    for _ in range(n_paths):
                        try:
                            fbm_path = generate_fbm(H, t)
                            fbm_paths.append(fbm_path)
                            
                            if len(fbm_paths) <= 10:
                                axes[idx].plot(t, fbm_path, alpha=0.6, linewidth=1)
                        except:
                            # 실패 시 근사적 생성
                            fbm_path = np.random.normal(0, 1, n + 1) * t**H
                            fbm_paths.append(fbm_path)
                    
                    axes[idx].set_xlabel('Time')
                    axes[idx].set_ylabel('B^H(t)')
                    axes[idx].set_title(f'Fractional Brownian Motion (H = {H})')
                    axes[idx].grid(True, alpha=0.3)
                    
                    # 증분의 자기상관 분석
                    if len(fbm_paths) > 0:
                        avg_path = np.mean(fbm_paths, axis=0)
                        increments = np.diff(avg_path)
                        
                        # 장기 기억 vs 단기 기억
                        if H > 0.5:
                            memory_type = "Long Memory"
                        elif H < 0.5:
                            memory_type = "Anti-persistent" 
                        else:
                            memory_type = "Memoryless"
                        
                        axes[idx].text(0.05, 0.95, memory_type, 
                                     transform=axes[idx].transAxes,
                                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            plt.tight_layout()
            plt.show()
            
            # Hurst 지수와 경로 특성
            print(f"\nHurst 지수와 특성:")
            for H in hurst_values:
                if H > 0.5:
                    print(f"  H = {H}: 장기 기억 (persistent)")
                elif H < 0.5:
                    print(f"  H = {H}: 반지속성 (anti-persistent)")
                else:
                    print(f"  H = {H}: 기억 없음 (standard Brownian)")
        
        fbm_simulation()
    
    # ==================== 종합 데모 ====================
    
    def comprehensive_demo(self) -> None:
        """확률과정론과 마팅게일 심화의 종합 데모"""
        print("=" * 70)
        print("확률과정론과 마팅게일 심화 - 종합 데모")
        print("=" * 70)
        
        # 1. 확률과정의 일반이론
        self.stochastic_process_basics()
        self.path_regularity()
        
        # 2. 마팅게일 이론의 심화
        self.advanced_martingale_theory()
        self.stopping_times_optional_sampling()
        self.martingale_convergence()
        self.martingale_inequalities()
        
        # 3. 이차변이와 확률적분
        self.quadratic_variation_theory()
        self.ito_integral_properties()
        
        # 4. 포아송 과정과 점과정
        self.poisson_processes()
        self.levy_processes()
        
        # 5. SDE와 확산과정
        self.stochastic_differential_equations()
        
        # 6. 마르코프 과정과 생성자
        self.markov_processes_generators()
        
        # 7. 점프-확산과정
        self.jump_diffusion_processes()
        
        # 8. 필터링과 상태추정
        self.filtering_theory()
        
        # 9. 대편차와 거친 경로
        self.large_deviations_rough_paths()
        self.fractional_brownian_motion()
        
        # 10. 현대적 응용
        self.modern_applications()

def main():
    """메인 실행 함수"""
    stochastic_theory = StochasticProcessesMartingaleTheory()
    
    print("확률과정론과 마팅게일 심화 (Stochastic Processes and Advanced Martingale Theory)")
    print("=" * 80)
    print()
    print("이 프로그램은 다음 주제들을 다룹니다:")
    print("• 확률과정의 일반이론과 유한차원 분포")
    print("• 경로의 정칙성과 수정")
    print("• 필터링과 적응성")
    print("• 정지시간과 선택정리")
    print("• 마팅게일 수렴정리와 부등식들")
    print("• 이차변이와 이토 적분")
    print("• 세미마팅게일과 분해정리")
    print("• 포아송 과정과 복합 포아송")
    print("• 레비 과정과 무한분해성")
    print("• 확률미분방정식 (SDE)")
    print("• 확산과정과 생성자")
    print("• 마르코프 성질과 전이함수")
    print("• 점프-확산과정")
    print("• 필터링 이론과 칼만 필터")
    print("• 대편차 이론과 Schilder 정리")
    print("• 거친 경로와 분수 브라운 운동")
    print("• 확률적 변동성과 현대적 모델들")
    print()
    
    # 종합 데모 실행
    stochastic_theory.comprehensive_demo()
    
    print("\n" + "=" * 80)
    print("확률과정론과 마팅게일 심화 학습 완료!")
    print("다음: Day 66 - 측도론적 확률론과 르베그 적분")
    print("=" * 80)

if __name__ == "__main__":
    main()