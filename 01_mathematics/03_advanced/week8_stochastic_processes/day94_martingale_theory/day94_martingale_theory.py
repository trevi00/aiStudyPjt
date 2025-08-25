"""
Day 94: 마르틴게일 이론 기초
마르틴게일의 성질, 정지 시간, 수렴 정리, 불등식들과 실제 응용
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import minimize_scalar
import seaborn as sns
from typing import Callable, Tuple, List
import warnings
warnings.filterwarnings('ignore')

class MartingaleTheory:
    """마르틴게일 이론 분석 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
        print("=== Day 94: 마르틴게일 이론 기초 ===")
        print("마르틴게일 성질과 정지 시간, 수렴 정리 분석")
        print("-" * 50)
    
    # 1. 기본 마르틴게일 예제들
    def basic_martingale_examples(self):
        """기본적인 마르틴게일 예제들과 성질 확인"""
        print("\n1. 기본 마르틴게일 예제들")
        print("-" * 40)
        
        n_steps = 1000
        n_paths = 500
        
        # 예제 1: 대칭 랜덤워크
        print("예제 1: 대칭 랜덤워크 S_n = ∑X_i")
        print("X_i ~ P(X_i = 1) = P(X_i = -1) = 1/2")
        
        # 시뮬레이션
        random_walks = np.zeros((n_paths, n_steps + 1))
        
        for i in range(n_paths):
            steps = np.random.choice([-1, 1], size=n_steps)
            random_walks[i, 1:] = np.cumsum(steps)
        
        # 마르틴게일 성질 확인
        # E[S_{n+1} | F_n] = S_n
        
        # 조건부 기댓값 근사적 확인
        test_times = [100, 200, 500, 800]
        print(f"\n마르틴게일 성질 확인 (조건부 기댓값):")
        print("시간   조건부 평균   실제값 평균   차이")
        print("-" * 45)
        
        for t in test_times:
            if t + 1 < n_steps:
                # 시간 t에서의 값들
                current_values = random_walks[:, t]
                next_values = random_walks[:, t + 1]
                
                # 조건부 기댓값 E[S_{t+1}|S_t] ≈ S_t
                conditional_mean = np.mean(current_values)  # 이론적으로 S_t
                actual_next_mean = np.mean(next_values)
                
                print(f"{t:4d}   {conditional_mean:10.4f}   {actual_next_mean:10.4f}   {abs(conditional_mean - actual_next_mean):6.4f}")
        
        # 예제 2: 도수 마르틴게일 (Quadratic Variation)
        print(f"\n예제 2: 도수 마르틴게일 M_n = S_n² - n")
        
        quadratic_martingale = random_walks**2 - np.arange(n_steps + 1)
        
        # 마르틴게일 성질: E[M_{n+1}|F_n] = M_n
        print(f"도수 마르틴게일 성질 확인:")
        print("시간   이론 평균   실제 평균   차이")
        print("-" * 40)
        
        for t in test_times:
            if t + 1 < n_steps:
                current_quad = quadratic_martingale[:, t]
                next_quad = quadratic_martingale[:, t + 1]
                
                theoretical_mean = np.mean(current_quad)
                actual_mean = np.mean(next_quad)
                
                print(f"{t:4d}   {theoretical_mean:9.4f}   {actual_mean:9.4f}   {abs(theoretical_mean - actual_mean):6.4f}")
        
        # 예제 3: 지수 마르틴게일
        print(f"\n예제 3: 지수 마르틴게일 Z_n = exp(θS_n - ψ(θ)n)")
        print("여기서 ψ(θ) = log(cosh(θ))는 로그 모멘트 생성함수")
        
        theta = 0.3
        psi_theta = np.log(np.cosh(theta))
        
        exponential_martingale = np.exp(theta * random_walks - psi_theta * np.arange(n_steps + 1))
        
        # 마르틴게일 성질 확인
        exp_means = np.mean(exponential_martingale, axis=0)
        theoretical_mean = exponential_martingale[0, 0]  # 모든 시간에서 같아야 함
        
        print(f"θ = {theta}, ψ(θ) = {psi_theta:.4f}")
        print(f"시간별 평균 (처음 5개): {exp_means[:5]}")
        print(f"이론적 평균: {theoretical_mean:.4f}")
        print(f"최종 시간 평균: {exp_means[-1]:.4f}")
        print(f"평균 변화: {np.std(exp_means):.6f} (작을수록 좋음)")
        
        # 예제 4: 브라운 운동과 관련 마르틴게일들
        print(f"\n예제 4: 브라운 운동 마르틴게일들")
        
        # 브라운 운동 근사 (연속시간을 이산시간으로)
        dt = 0.01
        T = 10.0
        n_time_steps = int(T / dt)
        n_brownian_paths = 100
        
        brownian_paths = np.zeros((n_brownian_paths, n_time_steps + 1))
        
        for i in range(n_brownian_paths):
            increments = np.random.normal(0, np.sqrt(dt), n_time_steps)
            brownian_paths[i, 1:] = np.cumsum(increments)
        
        # 브라운 운동 자체
        print("a) 브라운 운동 B(t):")
        times_to_check = [int(t/dt) for t in [1, 2, 5, 8]]
        for t_idx in times_to_check:
            if t_idx < n_time_steps:
                t = t_idx * dt
                mean_value = np.mean(brownian_paths[:, t_idx])
                print(f"   t={t:.1f}: E[B(t)] = {mean_value:.6f} (이론값: 0)")
        
        # 브라운 운동의 제곱에서 시간을 뺀 것
        print("b) B²(t) - t:")
        quadratic_brownian = brownian_paths**2 - np.arange(n_time_steps + 1) * dt
        
        for t_idx in times_to_check:
            if t_idx < n_time_steps:
                t = t_idx * dt
                mean_value = np.mean(quadratic_brownian[:, t_idx])
                print(f"   t={t:.1f}: E[B²(t) - t] = {mean_value:.6f} (이론값: 0)")
        
        # 지수 브라운 마르틴게일
        print("c) 지수 브라운 마르틴게일 exp(σB(t) - σ²t/2):")
        sigma = 0.5
        exp_brownian = np.exp(sigma * brownian_paths - 0.5 * sigma**2 * np.arange(n_time_steps + 1) * dt)
        
        for t_idx in times_to_check:
            if t_idx < n_time_steps:
                t = t_idx * dt
                mean_value = np.mean(exp_brownian[:, t_idx])
                print(f"   t={t:.1f}: E[exp(σB(t) - σ²t/2)] = {mean_value:.6f} (이론값: 1)")
        
        self.results['basic_examples'] = {
            'random_walks': random_walks[:10],  # 처음 10개 경로만 저장
            'quadratic_martingale': quadratic_martingale[:10],
            'exponential_martingale': exponential_martingale[:10],
            'brownian_paths': brownian_paths[:10],
            'exp_brownian_martingale': exp_brownian[:10],
            'martingale_means': {
                'exp_means': exp_means,
                'quadratic_means': np.mean(quadratic_martingale, axis=0)
            }
        }
        
        return random_walks, quadratic_martingale, brownian_paths
    
    # 2. 정지 시간과 선택 정리
    def stopping_times_and_optional_sampling(self):
        """정지 시간과 선택 정리 분석"""
        print("\n2. 정지 시간과 선택 정리")
        print("-" * 40)
        
        # 대칭 랜덤워크 생성
        n_steps = 2000
        n_paths = 1000
        
        random_walks = np.zeros((n_paths, n_steps + 1))
        for i in range(n_paths):
            steps = np.random.choice([-1, 1], size=n_steps)
            random_walks[i, 1:] = np.cumsum(steps)
        
        # 정지 시간 예제 1: 첫 타격 시간
        print("예제 1: 첫 타격 시간")
        barriers = [5, 10, 15, 20]
        
        print("장벽   평균 타격시간   표준편차   최대 타격시간")
        print("-" * 55)
        
        hitting_times_results = {}
        
        for barrier in barriers:
            hitting_times = []
            
            for i in range(n_paths):
                path = random_walks[i]
                # 처음으로 장벽에 도달하는 시간
                hit_indices = np.where(np.abs(path) >= barrier)[0]
                
                if len(hit_indices) > 0:
                    hitting_times.append(hit_indices[0])
                else:
                    hitting_times.append(n_steps)  # 도달하지 못한 경우
            
            hitting_times = np.array(hitting_times)
            # 실제로 도달한 경우만 고려
            actual_hits = hitting_times[hitting_times < n_steps]
            
            if len(actual_hits) > 0:
                mean_time = np.mean(actual_hits)
                std_time = np.std(actual_hits)
                max_time = np.max(actual_hits)
                hit_probability = len(actual_hits) / n_paths
            else:
                mean_time = std_time = max_time = float('nan')
                hit_probability = 0
            
            print(f"{barrier:4d}   {mean_time:12.2f}   {std_time:8.2f}   {max_time:12.0f}   (도달률: {hit_probability:.3f})")
            
            hitting_times_results[barrier] = {
                'times': actual_hits,
                'mean_time': mean_time,
                'hit_probability': hit_probability
            }
        
        # 이론적 결과와 비교
        print(f"\n이론적 결과 비교:")
        print("대칭 랜덤워크에서 장벽 a에 도달하는 평균 시간: a²")
        print("장벽   시뮬레이션   이론값   비율")
        print("-" * 40)
        
        for barrier in barriers:
            if barrier in hitting_times_results and not np.isnan(hitting_times_results[barrier]['mean_time']):
                sim_mean = hitting_times_results[barrier]['mean_time']
                theory_mean = barrier**2
                ratio = sim_mean / theory_mean
                print(f"{barrier:4d}   {sim_mean:9.2f}   {theory_mean:6.0f}   {ratio:.3f}")
        
        # 정지 시간 예제 2: 최대값 시간
        print(f"\n예제 2: 최대값 정지 시간")
        print("τ = inf{n : S_n = max_{0≤k≤n} S_k and S_n ≥ threshold}")
        
        thresholds = [3, 5, 8]
        
        print("임계값   평균 발생시간   발생확률")
        print("-" * 35)
        
        max_times_results = {}
        
        for threshold in thresholds:
            max_times = []
            
            for i in range(n_paths):
                path = random_walks[i]
                
                # 각 시점에서 지금까지의 최대값 계산
                running_max = np.maximum.accumulate(path)
                
                # 현재값이 최대값이고 임계값을 넘는 첫 시점
                condition = (path == running_max) & (path >= threshold)
                max_indices = np.where(condition)[0]
                
                if len(max_indices) > 0:
                    max_times.append(max_indices[0])
            
            max_times = np.array(max_times)
            
            if len(max_times) > 0:
                mean_max_time = np.mean(max_times)
                occurrence_prob = len(max_times) / n_paths
            else:
                mean_max_time = float('nan')
                occurrence_prob = 0
            
            print(f"{threshold:6d}   {mean_max_time:12.2f}   {occurrence_prob:8.3f}")
            max_times_results[threshold] = max_times
        
        # 선택 정리 검증
        print(f"\n선택 정리 검증:")
        print("마르틴게일에서 유계 정지시간에 대해 E[M_τ] = E[M_0] = 0")
        
        # 유계 정지시간: τ = min(T, 첫 타격시간)
        T_bound = 500  # 유계
        target = 8
        
        bounded_stopped_values = []
        
        for i in range(n_paths):
            path = random_walks[i]
            
            # 첫 타격시간
            hit_indices = np.where(np.abs(path) >= target)[0]
            if len(hit_indices) > 0:
                tau = min(hit_indices[0], T_bound)
            else:
                tau = T_bound
            
            bounded_stopped_values.append(path[tau])
        
        bounded_stopped_values = np.array(bounded_stopped_values)
        mean_stopped_value = np.mean(bounded_stopped_values)
        
        print(f"목표값: ±{target}, 시간 상한: {T_bound}")
        print(f"E[S_τ] = {mean_stopped_value:.6f} (이론값: 0)")
        print(f"표준오차: {np.std(bounded_stopped_values)/np.sqrt(n_paths):.6f}")
        
        # 선택 정리 위반 예제 (무한 기댓값)
        print(f"\n선택 정리 조건 위반 예제:")
        print("무한 기댓값을 가지는 정지시간")
        
        # 첫 +1 도달 시간 (이론적으로 무한 기댓값)
        first_positive_times = []
        first_positive_values = []
        
        for i in range(n_paths):
            path = random_walks[i]
            positive_indices = np.where(path >= 1)[0]
            
            if len(positive_indices) > 0:
                tau = positive_indices[0]
                first_positive_times.append(tau)
                first_positive_values.append(path[tau])
        
        if len(first_positive_values) > 0:
            mean_first_positive = np.mean(first_positive_values)
            median_time = np.median(first_positive_times)
            print(f"첫 +1 도달시 평균값: {mean_first_positive:.4f}")
            print(f"첫 +1 도달 중앙시간: {median_time:.0f}")
            print(f"도달 확률: {len(first_positive_times)/n_paths:.3f}")
        
        self.results['stopping_times'] = {
            'hitting_times': hitting_times_results,
            'max_times': max_times_results,
            'bounded_stopped_values': bounded_stopped_values,
            'optional_sampling_validation': {
                'mean_stopped_value': mean_stopped_value,
                'theoretical_value': 0.0,
                'standard_error': np.std(bounded_stopped_values)/np.sqrt(n_paths)
            }
        }
        
        return hitting_times_results, bounded_stopped_values
    
    # 3. 마르틴게일 수렴 정리
    def martingale_convergence_theorems(self):
        """마르틴게일 수렴 정리들"""
        print("\n3. 마르틴게일 수렴 정리")
        print("-" * 40)
        
        # 예제 1: 도수 마르틴게일의 수렴
        print("예제 1: 도수 마르틴게일 M_n = S_n²/n")
        
        n_steps = 5000
        n_paths = 200
        
        # 대칭 랜덤워크
        random_walks = np.zeros((n_paths, n_steps + 1))
        for i in range(n_paths):
            steps = np.random.choice([-1, 1], size=n_steps)
            random_walks[i, 1:] = np.cumsum(steps)
        
        # 정규화된 도수 마르틴게일
        normalized_quadratic = np.zeros((n_paths, n_steps + 1))
        
        for i in range(n_paths):
            for n in range(1, n_steps + 1):
                normalized_quadratic[i, n] = random_walks[i, n]**2 / n
        
        # 수렴 분석
        print("정규화된 도수 마르틴게일의 수렴 분석:")
        
        time_points = [100, 500, 1000, 2000, 5000]
        print("시간    평균      분산     95% 구간")
        print("-" * 40)
        
        convergence_stats = {}
        
        for t in time_points:
            if t <= n_steps:
                values = normalized_quadratic[:, t]
                mean_val = np.mean(values)
                var_val = np.var(values)
                percentile_5 = np.percentile(values, 5)
                percentile_95 = np.percentile(values, 95)
                
                print(f"{t:4d}   {mean_val:6.3f}   {var_val:6.3f}   [{percentile_5:.3f}, {percentile_95:.3f}]")
                
                convergence_stats[t] = {
                    'mean': mean_val,
                    'variance': var_val,
                    'percentiles': (percentile_5, percentile_95)
                }
        
        # 강법칙: S_n²/n → 1 (거의 확실히)
        final_values = normalized_quadratic[:, -1]
        empirical_limit = np.mean(final_values)
        theoretical_limit = 1.0
        
        print(f"\n강법칙 확인:")
        print(f"S_n²/n의 극한: {empirical_limit:.4f} (이론값: {theoretical_limit})")
        print(f"극한값에 가까운 비율: {np.mean(np.abs(final_values - 1) < 0.2):.3f}")
        
        # 예제 2: 음수 상마르틴게일의 수렴
        print(f"\n예제 2: 음수 상마르틴게일의 수렴")
        print("X_n = -S_n² (상마르틴게일)")
        
        negative_quadratic = -random_walks**2
        
        # 상마르틴게일 성질 확인
        print("상마르틴게일 성질 확인 (E[X_{n+1}|F_n] ≤ X_n):")
        
        check_times = [100, 500, 1000]
        print("시간   조건부 기댓값   현재값   차이 (≤ 0)")
        print("-" * 45)
        
        for t in check_times:
            if t + 1 < n_steps:
                current_values = negative_quadratic[:, t]
                next_values = negative_quadratic[:, t + 1]
                
                # 근사적 조건부 기댓값
                conditional_exp = np.mean(current_values)
                actual_next = np.mean(next_values)
                difference = actual_next - conditional_exp
                
                print(f"{t:4d}   {conditional_exp:12.2f}   {actual_next:8.2f}   {difference:6.2f}")
        
        # 수렴성 확인
        print(f"\n상마르틴게일 수렴:")
        final_negative = negative_quadratic[:, -1]
        print(f"최종값 평균: {np.mean(final_negative):.2f}")
        print(f"최종값 범위: [{np.min(final_negative):.0f}, {np.max(final_negative):.0f}]")
        
        # 예제 3: 브라운 운동의 최대값 과정
        print(f"\n예제 3: 브라운 운동의 최대값 과정")
        
        # 브라운 운동 시뮬레이션
        T = 5.0
        dt = 0.01
        n_time_steps = int(T / dt)
        n_brown_paths = 100
        
        brownian_paths = np.zeros((n_brown_paths, n_time_steps + 1))
        
        for i in range(n_brown_paths):
            increments = np.random.normal(0, np.sqrt(dt), n_time_steps)
            brownian_paths[i, 1:] = np.cumsum(increments)
        
        # 최대값 과정
        max_processes = np.maximum.accumulate(brownian_paths, axis=1)
        
        # 최대값 과정의 통계
        time_indices = [int(t/dt) for t in [0.5, 1.0, 2.0, 4.0, 5.0]]
        
        print("브라운 운동 최대값 과정의 분포:")
        print("시간   평균 최대값   분산")
        print("-" * 30)
        
        max_process_stats = {}
        
        for t_idx in time_indices:
            if t_idx < n_time_steps:
                t = t_idx * dt
                max_values = max_processes[:, t_idx]
                mean_max = np.mean(max_values)
                var_max = np.var(max_values)
                
                print(f"{t:4.1f}   {mean_max:9.4f}   {var_max:.4f}")
                max_process_stats[t] = {'mean': mean_max, 'var': var_max}
        
        # 반사 원리: max B(t)의 분포는 |B(t)|와 같음
        print(f"\n반사 원리 검증:")
        t_test = 1.0
        t_test_idx = int(t_test / dt)
        
        if t_test_idx < n_time_steps:
            max_at_t = max_processes[:, t_test_idx]
            abs_brown_at_t = np.abs(brownian_paths[:, t_test_idx])
            
            # 분포 비교 (Kolmogorov-Smirnov 검정)
            ks_stat, p_value = stats.ks_2samp(max_at_t, abs_brown_at_t)
            
            print(f"t = {t_test}에서:")
            print(f"max B(t) 평균: {np.mean(max_at_t):.4f}")
            print(f"|B(t)| 평균: {np.mean(abs_brown_at_t):.4f}")
            print(f"KS 검정: 통계량 = {ks_stat:.4f}, p값 = {p_value:.4f}")
            
            if p_value > 0.05:
                print("분포가 유사함 (반사 원리 확인)")
            else:
                print("분포가 다름")
        
        self.results['convergence'] = {
            'normalized_quadratic': normalized_quadratic[:10],
            'convergence_stats': convergence_stats,
            'final_limit': empirical_limit,
            'negative_quadratic': negative_quadratic[:10],
            'max_processes': max_processes[:10],
            'max_process_stats': max_process_stats,
            'reflection_principle': {
                'max_values': max_at_t if 't_test_idx' in locals() and t_test_idx < n_time_steps else None,
                'abs_values': abs_brown_at_t if 't_test_idx' in locals() and t_test_idx < n_time_steps else None,
                'ks_test': (ks_stat, p_value) if 't_test_idx' in locals() and t_test_idx < n_time_steps else None
            }
        }
        
        return normalized_quadratic, max_processes
    
    # 4. 마르틴게일 불등식들
    def martingale_inequalities(self):
        """마르틴게일 불등식들 분석"""
        print("\n4. 마르틴게일 불등식들")
        print("-" * 40)
        
        # 예제 데이터 생성
        n_steps = 1000
        n_paths = 2000
        
        # 대칭 랜덤워크
        random_walks = np.zeros((n_paths, n_steps + 1))
        for i in range(n_paths):
            steps = np.random.choice([-1, 1], size=n_steps)
            random_walks[i, 1:] = np.cumsum(steps)
        
        # 1. Doob의 최대값 부등식
        print("1. Doob의 최대값 부등식")
        print("P(max_{0≤n≤N} |M_n| ≥ λ) ≤ E[|M_N|]/λ")
        
        lambdas = [5, 10, 15, 20, 25]
        N = n_steps
        
        print("\nλ    이론 상한    시뮬레이션   비율")
        print("-" * 40)
        
        doob_inequality_results = {}
        
        for lam in lambdas:
            # 최대값 계산
            max_values = np.max(np.abs(random_walks), axis=1)
            
            # P(max |M_n| ≥ λ)
            empirical_prob = np.mean(max_values >= lam)
            
            # 이론적 상한: E[|M_N|]/λ
            final_values = np.abs(random_walks[:, -1])
            theoretical_bound = np.mean(final_values) / lam
            
            ratio = empirical_prob / theoretical_bound if theoretical_bound > 0 else float('inf')
            
            print(f"{lam:2d}   {theoretical_bound:9.6f}   {empirical_prob:10.6f}   {ratio:.4f}")
            
            doob_inequality_results[lam] = {
                'empirical_prob': empirical_prob,
                'theoretical_bound': theoretical_bound,
                'ratio': ratio
            }
        
        # 2. L² Doob 부등식
        print(f"\n2. L² Doob 부등식")
        print("E[max_{0≤n≤N} M_n²] ≤ 4E[M_N²]")
        
        # 최대 제곱값
        max_squared_values = np.max(random_walks**2, axis=1)
        final_squared_values = random_walks[:, -1]**2
        
        empirical_max_expectation = np.mean(max_squared_values)
        theoretical_bound_l2 = 4 * np.mean(final_squared_values)
        ratio_l2 = empirical_max_expectation / theoretical_bound_l2
        
        print(f"E[max M_n²]: {empirical_max_expectation:.2f}")
        print(f"4E[M_N²]: {theoretical_bound_l2:.2f}")
        print(f"비율: {ratio_l2:.4f} (≤ 1이어야 함)")
        
        # 3. Azuma-Hoeffding 부등식
        print(f"\n3. Azuma-Hoeffding 부등식")
        print("마르틴게일 차분이 유계일 때의 농도 부등식")
        
        # 유계 차분 마르틴게일 (각 스텝이 [-1, 1])
        # |M_n - M_{n-1}| ≤ 1
        
        c = 1  # 차분 상한
        t_values = [5, 10, 15, 20]
        
        print("\nt     이론 상한    시뮬레이션   비율")
        print("-" * 40)
        
        azuma_results = {}
        
        for t in t_values:
            # P(|M_n - M_0| ≥ t) ≤ 2exp(-t²/(2∑c_k²))
            # 우리의 경우: ∑c_k² = n * 1² = n
            
            theoretical_bound_azuma = 2 * np.exp(-t**2 / (2 * n_steps))
            
            # 실제 확률
            final_deviations = np.abs(random_walks[:, -1] - random_walks[:, 0])
            empirical_prob_azuma = np.mean(final_deviations >= t)
            
            ratio_azuma = empirical_prob_azuma / theoretical_bound_azuma if theoretical_bound_azuma > 0 else float('inf')
            
            print(f"{t:2d}   {theoretical_bound_azuma:11.8f}   {empirical_prob_azuma:10.6f}   {ratio_azuma:.4f}")
            
            azuma_results[t] = {
                'theoretical_bound': theoretical_bound_azuma,
                'empirical_prob': empirical_prob_azuma,
                'ratio': ratio_azuma
            }
        
        # 4. 지수 마르틴게일을 이용한 농도
        print(f"\n4. 지수 마르틴게일 방법")
        print("Chernoff 방법을 이용한 더 정밀한 부등식")
        
        def chernoff_bound(n, t):
            """Chernoff 부등식을 이용한 상한"""
            # 최적 λ 찾기: λt - n*log(cosh(λ))를 최소화
            
            def objective(lam):
                return lam * t - n * np.log(np.cosh(lam))
            
            # 최적화
            result = minimize_scalar(objective, bounds=(0, 10), method='bounded')
            optimal_lambda = result.x
            
            return np.exp(-result.fun)
        
        print("\nt     Chernoff    Azuma      시뮬레이션")
        print("-" * 45)
        
        chernoff_results = {}
        
        for t in t_values:
            chernoff_bound_val = chernoff_bound(n_steps, t)
            azuma_bound_val = azuma_results[t]['theoretical_bound']
            empirical_val = azuma_results[t]['empirical_prob']
            
            print(f"{t:2d}   {chernoff_bound_val:8.6f}   {azuma_bound_val:8.6f}   {empirical_val:10.6f}")
            
            chernoff_results[t] = chernoff_bound_val
        
        # 5. 상향교차 부등식
        print(f"\n5. 상향교차 부등식")
        print("구간 [a,b]를 상향교차하는 횟수의 기댓값 상한")
        
        intervals = [(-5, 5), (-10, 10), (-15, 15)]
        
        print("구간        상향교차 평균   이론 상한    비율")
        print("-" * 50)
        
        upcrossing_results = {}
        
        for a, b in intervals:
            upcrossing_counts = []
            
            for i in range(n_paths):
                path = random_walks[i]
                
                # 상향교차 횟수 계산
                upcrossings = 0
                below = True  # 현재 a 아래 있는지
                
                for j in range(1, len(path)):
                    if below and path[j] >= b:
                        upcrossings += 1
                        below = False
                    elif not below and path[j] <= a:
                        below = True
                
                upcrossing_counts.append(upcrossings)
            
            avg_upcrossings = np.mean(upcrossing_counts)
            
            # 이론적 상한: E[(M_N - a)^+] / (b - a)
            final_values = random_walks[:, -1]
            positive_parts = np.maximum(final_values - a, 0)
            theoretical_upper_bound = np.mean(positive_parts) / (b - a)
            
            ratio = avg_upcrossings / theoretical_upper_bound if theoretical_upper_bound > 0 else float('inf')
            
            print(f"[{a:3d},{b:3d}]   {avg_upcrossings:12.4f}   {theoretical_upper_bound:9.4f}   {ratio:.4f}")
            
            upcrossing_results[(a, b)] = {
                'avg_upcrossings': avg_upcrossings,
                'theoretical_bound': theoretical_upper_bound,
                'ratio': ratio
            }
        
        self.results['inequalities'] = {
            'doob_maximal': doob_inequality_results,
            'doob_l2': {
                'empirical_max_expectation': empirical_max_expectation,
                'theoretical_bound': theoretical_bound_l2,
                'ratio': ratio_l2
            },
            'azuma_hoeffding': azuma_results,
            'chernoff_bounds': chernoff_results,
            'upcrossing': upcrossing_results
        }
        
        return doob_inequality_results, azuma_results
    
    # 5. 마르틴게일과 금융 응용
    def martingale_finance_applications(self):
        """마르틴게일의 금융 수학 응용"""
        print("\n5. 마르틴게일과 금융 수학 응용")
        print("-" * 40)
        
        # 설정
        S0 = 100  # 초기 주가
        r = 0.05  # 무위험 이자율
        sigma = 0.2  # 변동성
        T = 1.0   # 만기
        dt = 0.01
        n_steps = int(T / dt)
        n_paths = 5000
        
        print(f"Black-Scholes 설정:")
        print(f"  초기 주가: {S0}")
        print(f"  무위험 이자율: {r}")
        print(f"  변동성: {sigma}")
        print(f"  만기: {T}년")
        
        # 1. 위험중립 측도에서의 마르틴게일
        print(f"\n1. 위험중립 측도에서의 할인된 주가")
        
        # 주가 과정: dS = rS dt + σS dW
        stock_paths = np.zeros((n_paths, n_steps + 1))
        stock_paths[:, 0] = S0
        
        for i in range(n_paths):
            for j in range(n_steps):
                dW = np.random.normal(0, np.sqrt(dt))
                stock_paths[i, j+1] = stock_paths[i, j] * (1 + r*dt + sigma*dW)
        
        # 할인된 주가
        discount_factors = np.exp(-r * np.arange(n_steps + 1) * dt)
        discounted_stock = stock_paths * discount_factors
        
        # 마르틴게일 성질 확인
        check_times = [int(0.25/dt), int(0.5/dt), int(0.75/dt)]
        
        print("할인된 주가의 마르틴게일 성질:")
        print("시간   E[할인 주가]   이론값    차이")
        print("-" * 40)
        
        martingale_check = {}
        
        for t_idx in check_times:
            if t_idx < n_steps:
                t = t_idx * dt
                empirical_mean = np.mean(discounted_stock[:, t_idx])
                theoretical_mean = S0  # 마르틴게일이므로 초기값과 같음
                difference = abs(empirical_mean - theoretical_mean)
                
                print(f"{t:5.2f}   {empirical_mean:10.4f}   {theoretical_mean:7.4f}   {difference:.4f}")
                
                martingale_check[t] = {
                    'empirical': empirical_mean,
                    'theoretical': theoretical_mean,
                    'difference': difference
                }
        
        # 2. 옵션 가격의 마르틴게일 표현
        print(f"\n2. 옵션 가격의 마르틴게일 표현")
        
        strikes = [95, 100, 105, 110]
        
        print("행사가격   시뮬레이션   Black-Scholes   차이")
        print("-" * 50)
        
        option_prices = {}
        
        for K in strikes:
            # 몬테카를로 가격
            payoffs = np.maximum(stock_paths[:, -1] - K, 0)
            mc_price = np.exp(-r * T) * np.mean(payoffs)
            
            # Black-Scholes 공식
            d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
            d2 = d1 - sigma*np.sqrt(T)
            bs_price = S0*stats.norm.cdf(d1) - K*np.exp(-r*T)*stats.norm.cdf(d2)
            
            difference = abs(mc_price - bs_price)
            
            print(f"{K:8d}   {mc_price:10.4f}   {bs_price:12.4f}   {difference:.4f}")
            
            option_prices[K] = {
                'mc_price': mc_price,
                'bs_price': bs_price,
                'difference': difference
            }
        
        # 3. 마르틴게일 측도와 기댓값 표현
        print(f"\n3. 위험중립 확률과 실제 확률 비교")
        
        # 실제 측도에서의 주가 (더 높은 드리프트)
        mu_real = 0.12  # 실제 예상 수익률
        
        real_stock_paths = np.zeros((n_paths, n_steps + 1))
        real_stock_paths[:, 0] = S0
        
        for i in range(n_paths):
            for j in range(n_steps):
                dW = np.random.normal(0, np.sqrt(dt))
                real_stock_paths[i, j+1] = real_stock_paths[i, j] * (1 + mu_real*dt + sigma*dW)
        
        # 최종값 비교
        final_risk_neutral = stock_paths[:, -1]
        final_real_world = real_stock_paths[:, -1]
        
        print("확률 측도별 최종 주가 분포:")
        print(f"위험중립 측도: 평균 = {np.mean(final_risk_neutral):.2f}, 표준편차 = {np.std(final_risk_neutral):.2f}")
        print(f"실제 측도:     평균 = {np.mean(final_real_world):.2f}, 표준편차 = {np.std(final_real_world):.2f}")
        
        # 이론적 기댓값
        theoretical_rn = S0 * np.exp(r * T)
        theoretical_real = S0 * np.exp(mu_real * T)
        
        print(f"이론적 기댓값:")
        print(f"위험중립: {theoretical_rn:.2f}")
        print(f"실제:     {theoretical_real:.2f}")
        
        # 4. 마르틴게일 베팅 전략 (실패 예제)
        print(f"\n4. 마르틴게일 베팅 전략 분석")
        print("doubling strategy의 실패 가능성")
        
        # 간단한 동전 던지기 게임
        initial_capital = 100
        bet_size = 1
        target_profit = 10
        max_bets = 1000
        n_games = 1000
        
        outcomes = []
        
        for game in range(n_games):
            capital = initial_capital
            current_bet = bet_size
            bets_made = 0
            
            while capital > 0 and bets_made < max_bets:
                # 동전 던지기 (공정)
                win = np.random.random() < 0.5
                
                if capital < current_bet:
                    # 베팅할 돈이 부족
                    break
                
                if win:
                    capital += current_bet
                    current_bet = bet_size  # 베팅 크기 리셋
                    
                    if capital >= initial_capital + target_profit:
                        # 목표 달성
                        break
                else:
                    capital -= current_bet
                    current_bet *= 2  # 베팅 크기 두 배로
                
                bets_made += 1
            
            outcomes.append(capital)
        
        # 결과 분석
        successful_games = sum(1 for outcome in outcomes if outcome >= initial_capital + target_profit)
        ruined_games = sum(1 for outcome in outcomes if outcome == 0)
        
        success_rate = successful_games / n_games
        ruin_rate = ruined_games / n_games
        avg_final_capital = np.mean(outcomes)
        
        print(f"마르틴게일 베팅 전략 결과 ({n_games}게임):")
        print(f"성공률: {success_rate:.3f}")
        print(f"파멸률: {ruin_rate:.3f}")
        print(f"평균 최종 자본: {avg_final_capital:.2f} (초기: {initial_capital})")
        print(f"평균 손실: {initial_capital - avg_final_capital:.2f}")
        
        # 5. 포트폴리오 가치의 마르틴게일성
        print(f"\n5. 자기금융 포트폴리오의 마르틴게일성")
        
        # 간단한 포트폴리오: Δ 주식 + 나머지 현금
        delta = 0.5  # 델타 헤지 비율
        
        portfolio_values = np.zeros((n_paths, n_steps + 1))
        portfolio_values[:, 0] = delta * S0  # 초기 포트폴리오 가치
        
        for i in range(n_paths):
            for j in range(n_steps):
                # 포트폴리오 가치 업데이트 (자기금융)
                stock_change = stock_paths[i, j+1] - stock_paths[i, j]
                portfolio_values[i, j+1] = portfolio_values[i, j] + delta * stock_change
        
        # 할인된 포트폴리오 가치
        discounted_portfolio = portfolio_values * discount_factors
        
        # 마르틴게일 성질 확인
        print("할인된 포트폴리오 가치의 마르틴게일 성질:")
        print("시간   평균 할인가치   초기값    차이")
        print("-" * 45)
        
        initial_discounted_portfolio = portfolio_values[0, 0]
        
        for t_idx in check_times:
            if t_idx < n_steps:
                t = t_idx * dt
                avg_discounted = np.mean(discounted_portfolio[:, t_idx])
                difference = abs(avg_discounted - initial_discounted_portfolio)
                
                print(f"{t:5.2f}   {avg_discounted:14.4f}   {initial_discounted_portfolio:7.4f}   {difference:.4f}")
        
        self.results['finance_applications'] = {
            'stock_paths': stock_paths[:10],
            'discounted_stock': discounted_stock[:10],
            'martingale_check': martingale_check,
            'option_prices': option_prices,
            'risk_neutral_final': np.mean(final_risk_neutral),
            'real_world_final': np.mean(final_real_world),
            'betting_strategy': {
                'success_rate': success_rate,
                'ruin_rate': ruin_rate,
                'avg_final_capital': avg_final_capital
            },
            'portfolio_martingale': {
                'initial_value': initial_discounted_portfolio,
                'discounted_portfolio': discounted_portfolio[:10]
            }
        }
        
        return stock_paths, option_prices, outcomes


def demonstrate_martingale_theory():
    """마르틴게일 이론 데모 실행"""
    print("Day 94: 마르틴게일 이론 기초 분석 시작...")
    
    mt = MartingaleTheory()
    
    # 1. 기본 마르틴게일 예제들
    walks, quad_martingale, brownian = mt.basic_martingale_examples()
    
    # 2. 정지 시간과 선택 정리
    hitting_results, stopped_values = mt.stopping_times_and_optional_sampling()
    
    # 3. 마르틴게일 수렴 정리
    normalized_quad, max_processes = mt.martingale_convergence_theorems()
    
    # 4. 마르틴게일 불등식들
    doob_results, azuma_results = mt.martingale_inequalities()
    
    # 5. 금융 수학 응용
    stock_paths, option_prices, betting_outcomes = mt.martingale_finance_applications()
    
    return mt


def create_martingale_visualizations():
    """마르틴게일 이론 시각화"""
    mt = demonstrate_martingale_theory()
    
    fig, axes = plt.subplots(4, 3, figsize=(18, 20))
    fig.suptitle('Day 94: 마르틴게일 이론 기초', fontsize=16, fontweight='bold')
    
    # 1. 기본 마르틴게일 경로들
    if 'basic_examples' in mt.results:
        random_walks = mt.results['basic_examples']['random_walks']
        quad_martingale = mt.results['basic_examples']['quadratic_martingale']
        
        # 랜덤워크 경로들
        for i in range(min(5, len(random_walks))):
            axes[0,0].plot(random_walks[i], alpha=0.7, linewidth=1)
        
        axes[0,0].axhline(0, color='red', linestyle='--', alpha=0.5)
        axes[0,0].set_xlabel('시간 n')
        axes[0,0].set_ylabel('S_n')
        axes[0,0].set_title('대칭 랜덤워크 (마르틴게일)')
        axes[0,0].grid(True, alpha=0.3)
        
        # 도수 마르틴게일
        for i in range(min(3, len(quad_martingale))):
            axes[0,1].plot(quad_martingale[i], alpha=0.7, linewidth=1)
        
        axes[0,1].axhline(0, color='red', linestyle='--', alpha=0.5)
        axes[0,1].set_xlabel('시간 n')
        axes[0,1].set_ylabel('S_n² - n')
        axes[0,1].set_title('도수 마르틴게일')
        axes[0,1].grid(True, alpha=0.3)
    
    # 2. 지수 마르틴게일의 평균
    if 'basic_examples' in mt.results:
        exp_means = mt.results['basic_examples']['martingale_means']['exp_means']
        
        axes[0,2].plot(exp_means, 'b-', linewidth=2, label='시뮬레이션 평균')
        axes[0,2].axhline(1, color='red', linestyle='--', linewidth=2, label='이론값 (1)')
        axes[0,2].set_xlabel('시간 n')
        axes[0,2].set_ylabel('E[지수 마르틴게일]')
        axes[0,2].set_title('지수 마르틴게일의 평균')
        axes[0,2].legend()
        axes[0,2].grid(True, alpha=0.3)
    
    # 3. 첫 타격 시간 분포
    if 'stopping_times' in mt.results:
        hitting_data = mt.results['stopping_times']['hitting_times']
        
        barriers = list(hitting_data.keys())
        mean_times = [hitting_data[b]['mean_time'] for b in barriers if not np.isnan(hitting_data[b]['mean_time'])]
        theoretical_times = [b**2 for b in barriers if not np.isnan(hitting_data[b]['mean_time'])]
        valid_barriers = [b for b in barriers if not np.isnan(hitting_data[b]['mean_time'])]
        
        if mean_times:
            axes[1,0].plot(valid_barriers, mean_times, 'bo-', linewidth=2, markersize=6, label='시뮬레이션')
            axes[1,0].plot(valid_barriers, theoretical_times, 'r--', linewidth=2, label='이론값 (a²)')
            axes[1,0].set_xlabel('장벽 크기')
            axes[1,0].set_ylabel('평균 타격 시간')
            axes[1,0].set_title('첫 타격 시간')
            axes[1,0].legend()
            axes[1,0].grid(True, alpha=0.3)
    
    # 4. 선택 정리 검증
    if 'stopping_times' in mt.results:
        stopped_values = mt.results['stopping_times']['bounded_stopped_values']
        
        axes[1,1].hist(stopped_values, bins=30, density=True, alpha=0.7, color='skyblue')
        axes[1,1].axvline(0, color='red', linestyle='--', linewidth=2, label='이론 평균 (0)')
        axes[1,1].axvline(np.mean(stopped_values), color='black', linestyle='-', linewidth=2, 
                         label=f'실제 평균 ({np.mean(stopped_values):.4f})')
        axes[1,1].set_xlabel('정지된 값')
        axes[1,1].set_ylabel('밀도')
        axes[1,1].set_title('선택 정리: E[M_τ] = M_0')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
    
    # 5. 마르틴게일 수렴
    if 'convergence' in mt.results:
        convergence_stats = mt.results['convergence']['convergence_stats']
        
        times = list(convergence_stats.keys())
        means = [convergence_stats[t]['mean'] for t in times]
        
        axes[1,2].plot(times, means, 'go-', linewidth=2, markersize=6)
        axes[1,2].axhline(1, color='red', linestyle='--', linewidth=2, label='이론 극한 (1)')
        axes[1,2].set_xlabel('시간 n')
        axes[1,2].set_ylabel('S_n²/n의 평균')
        axes[1,2].set_title('마르틴게일 수렴: S_n²/n → 1')
        axes[1,2].legend()
        axes[1,2].grid(True, alpha=0.3)
    
    # 6. Doob 최대값 부등식
    if 'inequalities' in mt.results:
        doob_data = mt.results['inequalities']['doob_maximal']
        
        lambdas = list(doob_data.keys())
        empirical_probs = [doob_data[lam]['empirical_prob'] for lam in lambdas]
        theoretical_bounds = [doob_data[lam]['theoretical_bound'] for lam in lambdas]
        
        axes[2,0].semilogy(lambdas, empirical_probs, 'bo-', linewidth=2, label='시뮬레이션')
        axes[2,0].semilogy(lambdas, theoretical_bounds, 'r--', linewidth=2, label='Doob 상한')
        axes[2,0].set_xlabel('λ')
        axes[2,0].set_ylabel('P(max|M_n| ≥ λ)')
        axes[2,0].set_title('Doob 최대값 부등식')
        axes[2,0].legend()
        axes[2,0].grid(True, alpha=0.3)
    
    # 7. Azuma-Hoeffding vs Chernoff
    if 'inequalities' in mt.results:
        azuma_data = mt.results['inequalities']['azuma_hoeffding']
        chernoff_data = mt.results['inequalities']['chernoff_bounds']
        
        t_vals = list(azuma_data.keys())
        azuma_bounds = [azuma_data[t]['theoretical_bound'] for t in t_vals]
        chernoff_bounds = [chernoff_data[t] for t in t_vals]
        empirical_vals = [azuma_data[t]['empirical_prob'] for t in t_vals]
        
        axes[2,1].semilogy(t_vals, empirical_vals, 'ko-', linewidth=2, label='시뮬레이션')
        axes[2,1].semilogy(t_vals, azuma_bounds, 'b--', linewidth=2, label='Azuma-Hoeffding')
        axes[2,1].semilogy(t_vals, chernoff_bounds, 'r:', linewidth=2, label='Chernoff')
        axes[2,1].set_xlabel('편차 t')
        axes[2,1].set_ylabel('P(|M_n| ≥ t)')
        axes[2,1].set_title('농도 부등식 비교')
        axes[2,1].legend()
        axes[2,1].grid(True, alpha=0.3)
    
    # 8. 상향교차 부등식
    if 'inequalities' in mt.results:
        upcrossing_data = mt.results['inequalities']['upcrossing']
        
        intervals = list(upcrossing_data.keys())
        avg_upcrossings = [upcrossing_data[interval]['avg_upcrossings'] for interval in intervals]
        theoretical_bounds = [upcrossing_data[interval]['theoretical_bound'] for interval in intervals]
        
        x_labels = [f'[{a},{b}]' for a, b in intervals]
        x = np.arange(len(x_labels))
        
        width = 0.35
        axes[2,2].bar(x - width/2, avg_upcrossings, width, label='시뮬레이션', alpha=0.7)
        axes[2,2].bar(x + width/2, theoretical_bounds, width, label='이론 상한', alpha=0.7)
        
        axes[2,2].set_xlabel('구간')
        axes[2,2].set_ylabel('상향교차 횟수')
        axes[2,2].set_title('상향교차 부등식')
        axes[2,2].set_xticks(x)
        axes[2,2].set_xticklabels(x_labels)
        axes[2,2].legend()
        axes[2,2].grid(True, alpha=0.3)
    
    # 9. 할인된 주가 (위험중립 마르틴게일)
    if 'finance_applications' in mt.results:
        stock_paths = mt.results['finance_applications']['stock_paths']
        discounted_stock = mt.results['finance_applications']['discounted_stock']
        
        # 몇 개 경로만 표시
        for i in range(min(5, len(stock_paths))):
            axes[3,0].plot(stock_paths[i], alpha=0.5, linewidth=1)
        
        # 평균 경로
        mean_stock_path = np.mean(stock_paths, axis=0)
        axes[3,0].plot(mean_stock_path, 'r-', linewidth=2, label='평균 경로')
        
        axes[3,0].set_xlabel('시간 단계')
        axes[3,0].set_ylabel('주가')
        axes[3,0].set_title('주가 경로들')
        axes[3,0].legend()
        axes[3,0].grid(True, alpha=0.3)
    
    # 10. 옵션 가격 비교
    if 'finance_applications' in mt.results:
        option_data = mt.results['finance_applications']['option_prices']
        
        strikes = list(option_data.keys())
        mc_prices = [option_data[K]['mc_price'] for K in strikes]
        bs_prices = [option_data[K]['bs_price'] for K in strikes]
        
        axes[3,1].plot(strikes, mc_prices, 'bo-', linewidth=2, label='몬테카를로')
        axes[3,1].plot(strikes, bs_prices, 'r--', linewidth=2, label='Black-Scholes')
        axes[3,1].set_xlabel('행사가격')
        axes[3,1].set_ylabel('옵션 가격')
        axes[3,1].set_title('옵션 가격 비교')
        axes[3,1].legend()
        axes[3,1].grid(True, alpha=0.3)
    
    # 11. 마르틴게일 베팅 전략 결과
    if 'finance_applications' in mt.results:
        betting_data = mt.results['finance_applications']['betting_strategy']
        
        categories = ['성공', '파멸', '기타']
        values = [betting_data['success_rate'], betting_data['ruin_rate'], 
                 1 - betting_data['success_rate'] - betting_data['ruin_rate']]
        colors = ['green', 'red', 'gray']
        
        axes[3,2].pie(values, labels=categories, colors=colors, autopct='%1.1f%%')
        axes[3,2].set_title('마르틴게일 베팅 전략 결과')
    
    plt.tight_layout()
    plt.show()
    
    return mt


if __name__ == "__main__":
    # 데모 실행
    demonstrate_martingale_theory()
    
    # 종합 시각화
    create_martingale_visualizations()