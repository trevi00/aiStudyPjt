"""
Day 92: 마르코프 과정과 정상분포
마르코프 체인의 기본 성질, 정상분포, 수렴성 분석 및 시뮬레이션
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eig, norm
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs
import seaborn as sns
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

class MarkovProcessAnalysis:
    """마르코프 과정 분석 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
        print("=== Day 92: 마르코프 과정과 정상분포 ===")
        print("마르코프 체인의 기본 성질과 정상분포 분석")
        print("-" * 50)
    
    # 1. 기본 마르코프 체인 분석
    def basic_markov_chain_analysis(self):
        """기본 마르코프 체인의 성질 분석"""
        print("\n1. 기본 마르코프 체인 분석")
        print("-" * 40)
        
        # 예제 1: 2x2 마르코프 체인 (날씨 모델)
        print("예제 1: 날씨 모델 (맑음/비)")
        
        # 전이 행렬: [맑음, 비]
        P_weather = np.array([
            [0.7, 0.3],  # 맑음 → [맑음, 비]
            [0.4, 0.6]   # 비 → [맑음, 비]
        ])
        
        print("전이 행렬 P:")
        print(P_weather)
        print(f"행의 합 확인: {np.sum(P_weather, axis=1)}")
        
        # 고유값과 고유벡터 분석
        eigenvals, eigenvecs = eig(P_weather.T)  # 전치행렬의 고유값
        
        print(f"\n고유값: {eigenvals}")
        
        # 정상분포 (고유값 1에 대응하는 고유벡터)
        stationary_idx = np.argmax(eigenvals.real)
        stationary_unnormalized = eigenvecs[:, stationary_idx].real
        stationary_dist = stationary_unnormalized / np.sum(stationary_unnormalized)
        
        print(f"정상분포: 맑음={stationary_dist[0]:.4f}, 비={stationary_dist[1]:.4f}")
        
        # n-단계 전이 확률 계산
        print(f"\nn-단계 전이 확률:")
        n_steps = [1, 2, 5, 10, 20, 50]
        
        for n in n_steps:
            P_n = np.linalg.matrix_power(P_weather, n)
            print(f"n={n:2d}: P^n = \n{P_n}")
            print(f"      첫 번째 행: [{P_n[0,0]:.4f}, {P_n[0,1]:.4f}]")
        
        # 수렴성 분석
        print(f"\n수렴성 분석:")
        second_eigenval = sorted(eigenvals.real, reverse=True)[1]
        print(f"두 번째 고유값: {second_eigenval:.4f}")
        print(f"수렴 속도: |λ₂|^n = {abs(second_eigenval):.4f}^n")
        
        # 예제 2: 3x3 마르코프 체인 (주식 상태)
        print(f"\n예제 2: 주식 상태 모델 (상승/보합/하락)")
        
        P_stock = np.array([
            [0.5, 0.3, 0.2],  # 상승 → [상승, 보합, 하락]
            [0.4, 0.4, 0.2],  # 보합 → [상승, 보합, 하락]
            [0.3, 0.3, 0.4]   # 하락 → [상승, 보합, 하락]
        ])
        
        print("전이 행렬 P:")
        print(P_stock)
        
        # 정상분포 계산 (선형연립방정식)
        # π = πP, ∑πᵢ = 1
        # (P^T - I)π = 0, subject to ∑πᵢ = 1
        
        A = P_stock.T - np.eye(3)
        A = np.vstack([A[:-1], np.ones(3)])  # 마지막 방정식을 ∑πᵢ = 1로 대체
        b = np.array([0, 0, 1])
        
        pi_stock = np.linalg.solve(A, b)
        print(f"정상분포: 상승={pi_stock[0]:.4f}, 보합={pi_stock[1]:.4f}, 하락={pi_stock[2]:.4f}")
        
        # 세부균형 확인
        print(f"\n세부균형 확인:")
        detailed_balance = True
        for i in range(3):
            for j in range(3):
                if i != j:
                    lhs = pi_stock[i] * P_stock[i, j]
                    rhs = pi_stock[j] * P_stock[j, i]
                    print(f"π{i}P{i}{j} = {lhs:.4f}, π{j}P{j}{i} = {rhs:.4f}")
                    if abs(lhs - rhs) > 1e-10:
                        detailed_balance = False
        
        print(f"세부균형 성립: {detailed_balance}")
        
        self.results['basic_analysis'] = {
            'weather_chain': {
                'transition_matrix': P_weather,
                'stationary_distribution': stationary_dist,
                'eigenvalues': eigenvals,
                'convergence_rate': abs(second_eigenval)
            },
            'stock_chain': {
                'transition_matrix': P_stock,
                'stationary_distribution': pi_stock,
                'detailed_balance': detailed_balance
            }
        }
        
        return P_weather, P_stock, stationary_dist, pi_stock
    
    # 2. 마르코프 체인 분류와 성질
    def markov_chain_classification(self):
        """마르코프 체인의 상태 분류와 성질 분석"""
        print("\n2. 마르코프 체인 분류와 성질")
        print("-" * 40)
        
        # 예제 1: 기약 체인 (Irreducible Chain)
        print("예제 1: 기약 체인")
        
        P_irreducible = np.array([
            [0.2, 0.5, 0.3],
            [0.3, 0.1, 0.6],
            [0.4, 0.4, 0.2]
        ])
        
        print("전이 행렬:")
        print(P_irreducible)
        
        # 접근가능성 분석 (n-단계 전이확률로 확인)
        n_max = 10
        reachable = np.zeros((3, 3), dtype=bool)
        
        for n in range(1, n_max + 1):
            P_n = np.linalg.matrix_power(P_irreducible, n)
            reachable |= (P_n > 1e-10)
        
        print("접근가능성 행렬 (10단계 이내):")
        print(reachable.astype(int))
        
        is_irreducible = np.all(reachable)
        print(f"기약성: {is_irreducible}")
        
        # 주기성 분석 (gcd of return times)
        print(f"\n주기성 분석:")
        
        # 상태 0으로의 재방문 가능 시점들
        return_times = []
        for n in range(1, 21):
            P_n = np.linalg.matrix_power(P_irreducible, n)
            if P_n[0, 0] > 1e-10:
                return_times.append(n)
        
        print(f"상태 0으로의 재방문 가능 시점: {return_times[:10]}")
        
        if len(return_times) > 1:
            period = np.gcd.reduce(return_times)
            print(f"상태 0의 주기: {period}")
            aperiodic = (period == 1)
            print(f"비주기적: {aperiodic}")
        
        # 예제 2: 축약 가능 체인 (Reducible Chain)
        print(f"\n예제 2: 축약 가능 체인 (두 개의 소통 클래스)")
        
        P_reducible = np.array([
            [0.5, 0.5, 0.0, 0.0],
            [0.3, 0.7, 0.0, 0.0],
            [0.0, 0.0, 0.6, 0.4],
            [0.0, 0.0, 0.2, 0.8]
        ])
        
        print("전이 행렬 (블록 대각형):")
        print(P_reducible)
        
        # 소통 클래스 찾기
        n_states = 4
        comm_classes = []
        visited = set()
        
        for i in range(n_states):
            if i not in visited:
                # i에서 접근 가능한 모든 상태 찾기
                accessible = set()
                to_visit = [i]
                
                while to_visit:
                    current = to_visit.pop()
                    if current not in accessible:
                        accessible.add(current)
                        # current에서 직접 접근 가능한 상태들
                        for j in range(n_states):
                            if P_reducible[current, j] > 0 and j not in accessible:
                                to_visit.append(j)
                
                # 양방향 소통 확인
                comm_class = set()
                for j in accessible:
                    # j에서 i로 접근 가능한지 확인
                    reachable_from_j = set()
                    to_visit_j = [j]
                    
                    while to_visit_j:
                        current = to_visit_j.pop()
                        if current not in reachable_from_j:
                            reachable_from_j.add(current)
                            for k in range(n_states):
                                if P_reducible[current, k] > 0 and k not in reachable_from_j:
                                    to_visit_j.append(k)
                    
                    if i in reachable_from_j:
                        comm_class.add(j)
                
                if comm_class:
                    comm_classes.append(comm_class)
                    visited.update(comm_class)
        
        print(f"소통 클래스: {comm_classes}")
        
        # 각 클래스의 정상분포 계산
        for idx, class_states in enumerate(comm_classes):
            states = sorted(list(class_states))
            P_sub = P_reducible[np.ix_(states, states)]
            
            # 부분 체인의 정상분포
            eigenvals_sub, eigenvecs_sub = eig(P_sub.T)
            stat_idx = np.argmax(eigenvals_sub.real)
            pi_sub = eigenvecs_sub[:, stat_idx].real
            pi_sub = pi_sub / np.sum(pi_sub)
            
            print(f"클래스 {idx+1} (상태 {states}): 정상분포 = {pi_sub}")
        
        # 예제 3: 흡수 상태가 있는 체인
        print(f"\n예제 3: 흡수 상태가 있는 체인")
        
        # 도박꾼의 파멸 문제 (간단화)
        P_absorbing = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0],  # 상태 0: 파산 (흡수)
            [0.4, 0.0, 0.6, 0.0, 0.0],  # 상태 1: $1
            [0.0, 0.4, 0.0, 0.6, 0.0],  # 상태 2: $2
            [0.0, 0.0, 0.4, 0.0, 0.6],  # 상태 3: $3
            [0.0, 0.0, 0.0, 0.0, 1.0]   # 상태 4: 목표달성 (흡수)
        ])
        
        print("도박꾼의 파멸 문제 전이 행렬:")
        print(P_absorbing)
        
        # 일시 상태에서 흡수 상태로의 흡수 확률 계산
        # P = [Q R; 0 I] 형태로 분할
        Q = P_absorbing[1:4, 1:4]  # 일시 상태간 전이
        R = P_absorbing[1:4, [0, 4]]  # 일시→흡수 상태 전이
        
        print("Q (일시 상태간 전이):")
        print(Q)
        print("R (일시→흡수 상태 전이):")
        print(R)
        
        # 기본 행렬 N = (I - Q)^(-1)
        I = np.eye(3)
        N = np.linalg.inv(I - Q)
        print("기본 행렬 N = (I - Q)^(-1):")
        print(N)
        
        # 흡수 확률 B = NR
        B = N @ R
        print("흡수 확률 B = NR:")
        print("         파산  목표달성")
        for i, money in enumerate([1, 2, 3]):
            print(f"$%d 시작: %.3f   %.3f" % (money, B[i,0], B[i,1]))
        
        # 평균 흡수 시간
        mean_absorption_time = N @ np.ones(3)
        print("평균 흡수 시간:")
        for i, money in enumerate([1, 2, 3]):
            print(f"$%d 시작: %.2f 게임" % (money, mean_absorption_time[i]))
        
        self.results['classification'] = {
            'irreducible_chain': {
                'transition_matrix': P_irreducible,
                'is_irreducible': is_irreducible,
                'reachability': reachable
            },
            'reducible_chain': {
                'transition_matrix': P_reducible,
                'communication_classes': comm_classes
            },
            'absorbing_chain': {
                'transition_matrix': P_absorbing,
                'fundamental_matrix': N,
                'absorption_probabilities': B,
                'mean_absorption_times': mean_absorption_time
            }
        }
        
        return P_irreducible, P_reducible, P_absorbing
    
    # 3. 연속시간 마르코프 체인
    def continuous_time_markov_chain(self):
        """연속시간 마르코프 체인 분석"""
        print("\n3. 연속시간 마르코프 체인")
        print("-" * 40)
        
        # 예제: M/M/1 큐잉 시스템
        print("M/M/1 큐잉 시스템")
        
        lambda_arrival = 2.0  # 도착률
        mu_service = 3.0      # 서비스율
        rho = lambda_arrival / mu_service  # 이용률
        
        print(f"도착률 λ = {lambda_arrival}")
        print(f"서비스율 μ = {mu_service}")
        print(f"이용률 ρ = {rho:.3f}")
        
        if rho >= 1:
            print("불안정한 시스템 (ρ ≥ 1)")
            return
        
        # 무한소 생성자 행렬 (유한 근사)
        N = 10  # 최대 고객 수 (근사)
        
        # 생성자 행렬 Q 구성
        Q = np.zeros((N+1, N+1))
        
        for i in range(N+1):
            if i < N:  # 도착
                Q[i, i+1] = lambda_arrival
            if i > 0:   # 서비스 완료
                Q[i, i-1] = mu_service
            
            # 대각선 원소 (전체 전이율의 음수)
            Q[i, i] = -(np.sum(Q[i, :]) - Q[i, i])
        
        print(f"\n생성자 행렬 Q (처음 5x5):")
        print(Q[:5, :5])
        
        # 정상분포 계산
        # πQ = 0, ∑πᵢ = 1
        A = Q.T
        A = np.vstack([A[:-1], np.ones(N+1)])
        b = np.zeros(N+1)
        b[-1] = 1
        
        try:
            pi_mm1 = np.linalg.solve(A, b)
            
            print(f"\n정상분포 (처음 8개 상태):")
            for i in range(min(8, N+1)):
                theoretical = (1-rho) * (rho**i) if i <= N else 0
                print(f"π{i} = {pi_mm1[i]:.6f} (이론값: {theoretical:.6f})")
            
            # 성능 측도
            print(f"\nM/M/1 큐의 성능 측도:")
            
            # 평균 고객 수
            L = np.sum(np.arange(N+1) * pi_mm1)
            L_theory = rho / (1 - rho)
            print(f"평균 시스템 내 고객 수 L = {L:.4f} (이론값: {L_theory:.4f})")
            
            # Little의 법칙: L = λW
            W = L / lambda_arrival
            W_theory = 1 / (mu_service - lambda_arrival)
            print(f"평균 대기시간 W = {W:.4f} (이론값: {W_theory:.4f})")
            
            # 평균 큐 길이
            Lq = np.sum(np.maximum(0, np.arange(N+1) - 1) * pi_mm1)
            Lq_theory = rho**2 / (1 - rho)
            print(f"평균 큐 길이 Lq = {Lq:.4f} (이론값: {Lq_theory:.4f})")
            
        except np.linalg.LinAlgError:
            print("정상분포 계산 실패 (특이행렬)")
            pi_mm1 = None
        
        # 예제 2: 출생-죽음 과정
        print(f"\n출생-죽음 과정")
        
        # 선형 출생-죽음 과정
        birth_rates = np.array([2, 3, 4, 3, 2])  # λᵢ
        death_rates = np.array([0, 1, 2, 3, 4])  # μᵢ
        
        n_states = len(birth_rates)
        Q_bd = np.zeros((n_states, n_states))
        
        for i in range(n_states):
            if i < n_states - 1:  # 출생
                Q_bd[i, i+1] = birth_rates[i]
            if i > 0:  # 죽음
                Q_bd[i, i-1] = death_rates[i]
            
            # 대각선 원소
            Q_bd[i, i] = -(birth_rates[i] * (i < n_states-1) + 
                           death_rates[i] * (i > 0))
        
        print("출생율:", birth_rates)
        print("죽음율:", death_rates)
        print("생성자 행렬 Q:")
        print(Q_bd)
        
        # 정상분포 (평형 방정식)
        pi_bd = np.zeros(n_states)
        pi_bd[0] = 1.0  # π₀ = 1 (정규화 전)
        
        # πᵢ₊₁ = (λᵢ/μᵢ₊₁)πᵢ
        for i in range(n_states - 1):
            if death_rates[i+1] > 0:
                pi_bd[i+1] = (birth_rates[i] / death_rates[i+1]) * pi_bd[i]
        
        # 정규화
        pi_bd = pi_bd / np.sum(pi_bd)
        
        print("정상분포:")
        for i in range(n_states):
            print(f"π{i} = {pi_bd[i]:.4f}")
        
        # 평균 개체수
        mean_population = np.sum(np.arange(n_states) * pi_bd)
        print(f"평균 개체수: {mean_population:.4f}")
        
        self.results['continuous_time'] = {
            'mm1_queue': {
                'generator_matrix': Q,
                'stationary_distribution': pi_mm1,
                'performance_measures': {
                    'L': L if 'L' in locals() else None,
                    'W': W if 'W' in locals() else None,
                    'Lq': Lq if 'Lq' in locals() else None
                }
            },
            'birth_death_process': {
                'birth_rates': birth_rates,
                'death_rates': death_rates,
                'generator_matrix': Q_bd,
                'stationary_distribution': pi_bd,
                'mean_population': mean_population
            }
        }
        
        return Q, pi_mm1, Q_bd, pi_bd
    
    # 4. 마르코프 체인 시뮬레이션
    def markov_chain_simulation(self):
        """마르코프 체인 시뮬레이션 및 수렴성 분석"""
        print("\n4. 마르코프 체인 시뮬레이션")
        print("-" * 40)
        
        # 시뮬레이션할 체인 (3x3 날씨 모델)
        P = np.array([
            [0.6, 0.3, 0.1],  # 맑음 → [맑음, 흐림, 비]
            [0.3, 0.4, 0.3],  # 흐림 → [맑음, 흐림, 비]
            [0.2, 0.3, 0.5]   # 비 → [맑음, 흐림, 비]
        ])
        
        state_names = ['맑음', '흐림', '비']
        
        print("전이 행렬:")
        for i, name in enumerate(state_names):
            print(f"{name}: {P[i]}")
        
        # 이론적 정상분포
        eigenvals, eigenvecs = eig(P.T)
        stat_idx = np.argmax(eigenvals.real)
        pi_theory = eigenvecs[:, stat_idx].real
        pi_theory = pi_theory / np.sum(pi_theory)
        
        print(f"이론적 정상분포: {pi_theory}")
        
        # 시뮬레이션 함수
        def simulate_chain(P, initial_state, n_steps):
            """마르코프 체인 시뮬레이션"""
            states = [initial_state]
            current_state = initial_state
            
            for _ in range(n_steps):
                # 다음 상태 선택 (누적분포함수 이용)
                cumulative_prob = np.cumsum(P[current_state])
                rand = np.random.random()
                next_state = np.searchsorted(cumulative_prob, rand)
                
                states.append(next_state)
                current_state = next_state
            
            return np.array(states)
        
        # 다양한 길이로 시뮬레이션
        n_simulations = 1000
        simulation_lengths = [100, 500, 1000, 5000, 10000]
        
        print(f"\n시뮬레이션 수렴성 분석 ({n_simulations}회 반복):")
        print("길이    맑음     흐림     비    | 이론값")
        print("-" * 45)
        
        convergence_results = {}
        
        for length in simulation_lengths:
            empirical_freqs = []
            
            for _ in range(n_simulations):
                # 임의의 초기 상태에서 시작
                initial_state = np.random.randint(0, 3)
                chain = simulate_chain(P, initial_state, length)
                
                # 상태별 빈도 계산 (초기 상태 제외)
                unique, counts = np.unique(chain[1:], return_counts=True)
                freq = np.zeros(3)
                freq[unique] = counts / len(chain[1:])
                empirical_freqs.append(freq)
            
            # 평균 빈도
            mean_freq = np.mean(empirical_freqs, axis=0)
            convergence_results[length] = mean_freq
            
            print(f"{length:4d}: {mean_freq[0]:.4f} {mean_freq[1]:.4f} {mean_freq[2]:.4f} | "
                  f"{pi_theory[0]:.4f} {pi_theory[1]:.4f} {pi_theory[2]:.4f}")
        
        # 수렴 속도 분석
        print(f"\n수렴 속도 분석:")
        
        # 단일 긴 체인으로 수렴 과정 관찰
        long_chain = simulate_chain(P, 0, 10000)
        
        # 누적 평균 계산
        window_sizes = np.arange(100, 10001, 100)
        cumulative_freqs = np.zeros((len(window_sizes), 3))
        
        for i, window_size in enumerate(window_sizes):
            segment = long_chain[1:window_size+1]
            unique, counts = np.unique(segment, return_counts=True)
            freq = np.zeros(3)
            freq[unique] = counts / len(segment)
            cumulative_freqs[i] = freq
        
        # 이론값과의 거리 계산 (L1 norm)
        distances = np.sum(np.abs(cumulative_freqs - pi_theory), axis=1)
        
        print(f"누적 평균의 수렴성 (이론값과의 L1 거리):")
        print("길이     거리")
        for i in [9, 19, 49, 99]:  # 1000, 2000, 5000, 10000 단계
            if i < len(distances):
                print(f"{window_sizes[i]:4d}: {distances[i]:.6f}")
        
        # 혼합 시간 추정 (total variation distance)
        print(f"\n혼합 시간 분석:")
        
        # 극단적 초기 분포에서 시작
        initial_dist_extreme = np.array([1.0, 0.0, 0.0])  # 모든 확률이 상태 0에
        
        tv_distances = []
        time_steps = range(1, 21)
        
        for t in time_steps:
            # t-단계 후 분포
            dist_t = initial_dist_extreme @ np.linalg.matrix_power(P, t)
            
            # Total variation distance
            tv_dist = 0.5 * np.sum(np.abs(dist_t - pi_theory))
            tv_distances.append(tv_dist)
        
        print("시간  TV 거리")
        for t, tv_dist in zip(time_steps[:10], tv_distances[:10]):
            print(f"{t:2d}    {tv_dist:.6f}")
        
        # 혼합 시간 (ε = 0.1)
        epsilon = 0.1
        mixing_time = None
        for t, tv_dist in enumerate(tv_distances, 1):
            if tv_dist <= epsilon:
                mixing_time = t
                break
        
        if mixing_time:
            print(f"혼합 시간 (ε=0.1): {mixing_time} 단계")
        else:
            print(f"혼합 시간 (ε=0.1): > 20 단계")
        
        # MCMC 관련: 자기상관 분석
        print(f"\n자기상관 분석:")
        
        # 단일 긴 체인에서 특정 상태의 지시함수 시계열
        indicator_sunny = (long_chain == 0).astype(float)
        
        # 자기상관 함수 계산
        def autocorrelation(x, max_lag=20):
            """자기상관 함수 계산"""
            n = len(x)
            x_centered = x - np.mean(x)
            autocorrs = []
            
            for lag in range(max_lag + 1):
                if lag == 0:
                    autocorr = 1.0
                else:
                    # lag만큼 뒤의 값들과의 상관관계
                    c_lag = np.mean(x_centered[:-lag] * x_centered[lag:])
                    c_0 = np.var(x)
                    autocorr = c_lag / c_0 if c_0 > 0 else 0
                
                autocorrs.append(autocorr)
            
            return np.array(autocorrs)
        
        autocorrs = autocorrelation(indicator_sunny)
        
        print("지연  자기상관")
        for lag in range(0, 11):
            print(f"{lag:2d}   {autocorrs[lag]:8.4f}")
        
        # 유효 표본 크기
        # τ = 1 + 2∑ρ(k) (k=1 to ∞)
        integrated_autocorr_time = 1 + 2 * np.sum(autocorrs[1:])
        effective_sample_size = len(indicator_sunny) / integrated_autocorr_time
        
        print(f"적분 자기상관 시간: {integrated_autocorr_time:.2f}")
        print(f"유효 표본 크기: {effective_sample_size:.0f}")
        
        self.results['simulation'] = {
            'transition_matrix': P,
            'theoretical_stationary': pi_theory,
            'convergence_results': convergence_results,
            'mixing_analysis': {
                'tv_distances': tv_distances,
                'mixing_time': mixing_time
            },
            'autocorrelation': {
                'autocorr_function': autocorrs,
                'integrated_time': integrated_autocorr_time,
                'effective_sample_size': effective_sample_size
            }
        }
        
        return P, pi_theory, long_chain, autocorrs
    
    # 5. MCMC 및 응용
    def mcmc_applications(self):
        """MCMC 방법과 응용"""
        print("\n5. MCMC 방법과 응용")
        print("-" * 40)
        
        # 예제 1: Metropolis-Hastings 알고리즘
        print("Metropolis-Hastings 알고리즘")
        
        # 목표 분포: 혼합 가우시안
        def target_density(x):
            """목표 밀도 함수 (정규화되지 않음)"""
            # 0.6 * N(-2, 1) + 0.4 * N(3, 1.5²)
            comp1 = 0.6 * np.exp(-0.5 * (x + 2)**2)
            comp2 = 0.4 * np.exp(-0.5 * (x - 3)**2 / 2.25)
            return comp1 + comp2
        
        def metropolis_hastings(n_samples, initial_x=0, step_size=1.0):
            """Metropolis-Hastings 샘플러"""
            samples = []
            current_x = initial_x
            n_accepted = 0
            
            for i in range(n_samples):
                # 제안 분포에서 후보 생성 (정규분포)
                proposal = current_x + np.random.normal(0, step_size)
                
                # 수락 확률 계산
                current_density = target_density(current_x)
                proposal_density = target_density(proposal)
                
                alpha = min(1, proposal_density / current_density)
                
                # 수락/거부 결정
                if np.random.random() < alpha:
                    current_x = proposal
                    n_accepted += 1
                
                samples.append(current_x)
            
            acceptance_rate = n_accepted / n_samples
            return np.array(samples), acceptance_rate
        
        # 서로 다른 step size로 실험
        step_sizes = [0.5, 1.0, 2.0, 4.0]
        n_samples = 5000
        
        print(f"다양한 step size에서의 성능:")
        print("Step Size  수락률   유효 표본 크기")
        print("-" * 35)
        
        mcmc_results = {}
        
        for step_size in step_sizes:
            samples, acc_rate = metropolis_hastings(n_samples, step_size=step_size)
            
            # 자기상관 분석
            def autocorrelation_mcmc(x, max_lag=50):
                n = len(x)
                x_centered = x - np.mean(x)
                autocorrs = []
                
                for lag in range(max_lag + 1):
                    if lag == 0:
                        autocorr = 1.0
                    elif lag >= n:
                        autocorr = 0.0
                    else:
                        c_lag = np.mean(x_centered[:-lag] * x_centered[lag:])
                        c_0 = np.var(x)
                        autocorr = c_lag / c_0 if c_0 > 0 else 0
                    
                    autocorrs.append(autocorr)
                
                return np.array(autocorrs)
            
            autocorrs = autocorrelation_mcmc(samples)
            
            # 적분 자기상관 시간
            # 자동 절단: 자기상관이 처음으로 음수가 되는 지점
            cutoff = max_lag = len(autocorrs) - 1
            for i in range(1, len(autocorrs)):
                if autocorrs[i] <= 0:
                    cutoff = i - 1
                    break
            
            tau_int = 1 + 2 * np.sum(autocorrs[1:cutoff+1])
            eff_samples = n_samples / (2 * tau_int) if tau_int > 0 else n_samples
            
            print(f"{step_size:8.1f}  {acc_rate:6.3f}   {eff_samples:10.0f}")
            
            mcmc_results[step_size] = {
                'samples': samples,
                'acceptance_rate': acc_rate,
                'autocorrelation': autocorrs,
                'integrated_time': tau_int,
                'effective_samples': eff_samples
            }
        
        # 최적의 step size 선택 (유효 표본 크기 기준)
        best_step_size = max(mcmc_results.keys(), 
                           key=lambda s: mcmc_results[s]['effective_samples'])
        best_samples = mcmc_results[best_step_size]['samples']
        
        print(f"\n최적 step size: {best_step_size}")
        
        # 수렴 진단
        print(f"\n수렴 진단:")
        
        # Geweke 진단 (첫 10%와 마지막 50% 비교)
        n_total = len(best_samples)
        first_part = best_samples[:n_total//10]
        last_part = best_samples[n_total//2:]
        
        geweke_stat = (np.mean(first_part) - np.mean(last_part)) / \
                      np.sqrt(np.var(first_part)/len(first_part) + 
                             np.var(last_part)/len(last_part))
        
        print(f"Geweke 통계량: {geweke_stat:.3f}")
        print(f"수렴 여부 (|z| < 2): {abs(geweke_stat) < 2}")
        
        # 러닝 평균
        running_mean = np.cumsum(best_samples) / np.arange(1, len(best_samples) + 1)
        final_mean = running_mean[-1]
        
        print(f"최종 평균: {final_mean:.4f}")
        
        # 예제 2: 베이즈 추론에서의 마르코프 체인
        print(f"\n베이즈 추론 예제 (정규분포 모수 추정)")
        
        # 관측 데이터 (정규분포)
        true_mu = 2.5
        true_sigma = 1.2
        n_obs = 50
        observed_data = np.random.normal(true_mu, true_sigma, n_obs)
        
        print(f"관측 데이터: n={n_obs}, 표본평균={np.mean(observed_data):.3f}")
        
        # 베이즈 추론 (평균에 대해, 분산은 알려진 것으로 가정)
        # 사전분포: μ ~ N(0, 10²)
        # 우도: x₁,...,xₙ ~ N(μ, σ²) (σ는 알려짐)
        # 사후분포: μ|x ~ N(μₙ, σₙ²)
        
        prior_mu = 0
        prior_sigma = 10
        known_sigma = 1.2  # 실제 true_sigma와 동일하다고 가정
        
        # 베이즈 업데이트
        posterior_precision = 1/prior_sigma**2 + n_obs/known_sigma**2
        posterior_var = 1 / posterior_precision
        posterior_mu = posterior_var * (prior_mu/prior_sigma**2 + 
                                       np.sum(observed_data)/known_sigma**2)
        posterior_sigma = np.sqrt(posterior_var)
        
        print(f"사후분포: μ|x ~ N({posterior_mu:.3f}, {posterior_sigma:.3f}²)")
        print(f"실제값: μ = {true_mu:.3f}")
        
        # MCMC로 사후분포 샘플링
        def log_posterior(mu):
            """로그 사후밀도 (정규화 상수 제외)"""
            log_prior = -0.5 * (mu - prior_mu)**2 / prior_sigma**2
            log_likelihood = -0.5 * np.sum((observed_data - mu)**2) / known_sigma**2
            return log_prior + log_likelihood
        
        def mcmc_bayesian(n_samples, initial_mu=0, step_size=0.1):
            """베이즈 추론을 위한 MCMC"""
            samples = []
            current_mu = initial_mu
            n_accepted = 0
            
            for i in range(n_samples):
                proposal = current_mu + np.random.normal(0, step_size)
                
                log_alpha = log_posterior(proposal) - log_posterior(current_mu)
                alpha = min(1, np.exp(log_alpha))
                
                if np.random.random() < alpha:
                    current_mu = proposal
                    n_accepted += 1
                
                samples.append(current_mu)
            
            return np.array(samples), n_accepted / n_samples
        
        mcmc_posterior_samples, mcmc_acc_rate = mcmc_bayesian(5000, step_size=0.2)
        
        # MCMC 결과와 이론적 사후분포 비교
        mcmc_mean = np.mean(mcmc_posterior_samples)
        mcmc_std = np.std(mcmc_posterior_samples)
        
        print(f"\nMCMC 결과:")
        print(f"MCMC 평균: {mcmc_mean:.3f} (이론값: {posterior_mu:.3f})")
        print(f"MCMC 표준편차: {mcmc_std:.3f} (이론값: {posterior_sigma:.3f})")
        print(f"MCMC 수락률: {mcmc_acc_rate:.3f}")
        
        # 신뢰구간
        ci_lower = np.percentile(mcmc_posterior_samples, 2.5)
        ci_upper = np.percentile(mcmc_posterior_samples, 97.5)
        
        print(f"95% 신뢰구간: [{ci_lower:.3f}, {ci_upper:.3f}]")
        print(f"실제값 포함 여부: {ci_lower <= true_mu <= ci_upper}")
        
        self.results['mcmc'] = {
            'target_density': target_density,
            'mh_results': mcmc_results,
            'best_step_size': best_step_size,
            'geweke_statistic': geweke_stat,
            'bayesian_inference': {
                'observed_data': observed_data,
                'prior_parameters': (prior_mu, prior_sigma),
                'posterior_parameters': (posterior_mu, posterior_sigma),
                'mcmc_samples': mcmc_posterior_samples,
                'mcmc_statistics': (mcmc_mean, mcmc_std),
                'confidence_interval': (ci_lower, ci_upper)
            }
        }
        
        return best_samples, mcmc_posterior_samples


def demonstrate_markov_processes():
    """마르코프 과정 데모 실행"""
    print("Day 92: 마르코프 과정과 정상분포 분석 시작...")
    
    mpa = MarkovProcessAnalysis()
    
    # 1. 기본 마르코프 체인 분석
    P_weather, P_stock, pi_weather, pi_stock = mpa.basic_markov_chain_analysis()
    
    # 2. 마르코프 체인 분류
    P_irreducible, P_reducible, P_absorbing = mpa.markov_chain_classification()
    
    # 3. 연속시간 마르코프 체인
    Q_mm1, pi_mm1, Q_bd, pi_bd = mpa.continuous_time_markov_chain()
    
    # 4. 시뮬레이션
    P_sim, pi_theory, chain, autocorrs = mpa.markov_chain_simulation()
    
    # 5. MCMC 응용
    mh_samples, bayes_samples = mpa.mcmc_applications()
    
    return mpa


def create_markov_visualizations():
    """마르코프 과정 관련 시각화"""
    mpa = demonstrate_markov_processes()
    
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle('Day 92: 마르코프 과정과 정상분포 분석', fontsize=16, fontweight='bold')
    
    # 1. 전이행렬 히트맵 (날씨 모델)
    if 'basic_analysis' in mpa.results:
        P_weather = mpa.results['basic_analysis']['weather_chain']['transition_matrix']
        sns.heatmap(P_weather, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=['맑음', '비'], yticklabels=['맑음', '비'],
                   ax=axes[0,0])
        axes[0,0].set_title('날씨 모델 전이행렬')
    
    # 2. 수렴성 시각화 (n-단계 전이확률)
    if 'basic_analysis' in mpa.results:
        P = mpa.results['basic_analysis']['weather_chain']['transition_matrix']
        n_steps = range(1, 21)
        probs_00 = []
        probs_01 = []
        
        for n in n_steps:
            P_n = np.linalg.matrix_power(P, n)
            probs_00.append(P_n[0, 0])
            probs_01.append(P_n[0, 1])
        
        stationary = mpa.results['basic_analysis']['weather_chain']['stationary_distribution']
        
        axes[0,1].plot(n_steps, probs_00, 'b-o', label='P₀₀⁽ⁿ⁾', alpha=0.7)
        axes[0,1].plot(n_steps, probs_01, 'r-s', label='P₀₁⁽ⁿ⁾', alpha=0.7)
        axes[0,1].axhline(stationary[0], color='blue', linestyle='--', alpha=0.5, label='π₀')
        axes[0,1].axhline(stationary[1], color='red', linestyle='--', alpha=0.5, label='π₁')
        axes[0,1].set_xlabel('단계 n')
        axes[0,1].set_ylabel('전이확률')
        axes[0,1].set_title('정상분포로의 수렴')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
    
    # 3. 소통 클래스 시각화 (축약가능 체인)
    if 'classification' in mpa.results:
        P_reducible = mpa.results['classification']['reducible_chain']['transition_matrix']
        sns.heatmap(P_reducible, annot=True, fmt='.1f', cmap='Oranges',
                   ax=axes[0,2])
        axes[0,2].set_title('축약가능 체인 (블록 구조)')
        
        # 블록 경계 표시
        axes[0,2].axhline(2, color='red', linewidth=3)
        axes[0,2].axvline(2, color='red', linewidth=3)
    
    # 4. 흡수 확률 시각화
    if 'classification' in mpa.results:
        B = mpa.results['classification']['absorbing_chain']['absorption_probabilities']
        
        x = np.arange(1, 4)  # $1, $2, $3
        width = 0.35
        
        axes[0,3].bar(x - width/2, B[:, 0], width, label='파산 확률', alpha=0.7, color='red')
        axes[0,3].bar(x + width/2, B[:, 1], width, label='목표 달성 확률', alpha=0.7, color='green')
        
        axes[0,3].set_xlabel('초기 자금 ($)')
        axes[0,3].set_ylabel('흡수 확률')
        axes[0,3].set_title('도박꾼의 파멸 문제')
        axes[0,3].set_xticks(x)
        axes[0,3].legend()
        axes[0,3].grid(True, alpha=0.3)
    
    # 5. M/M/1 큐의 정상분포
    if 'continuous_time' in mpa.results:
        mm1_data = mpa.results['continuous_time']['mm1_queue']
        if mm1_data['stationary_distribution'] is not None:
            pi_mm1 = mm1_data['stationary_distribution'][:8]  # 처음 8개 상태
            
            x = np.arange(len(pi_mm1))
            axes[1,0].bar(x, pi_mm1, alpha=0.7, color='skyblue')
            axes[1,0].set_xlabel('시스템 내 고객 수')
            axes[1,0].set_ylabel('정상확률')
            axes[1,0].set_title('M/M/1 큐 정상분포')
            axes[1,0].grid(True, alpha=0.3)
    
    # 6. 출생-죽음 과정
    if 'continuous_time' in mpa.results:
        bd_data = mpa.results['continuous_time']['birth_death_process']
        pi_bd = bd_data['stationary_distribution']
        birth_rates = bd_data['birth_rates']
        death_rates = bd_data['death_rates']
        
        x = np.arange(len(pi_bd))
        axes[1,1].bar(x, pi_bd, alpha=0.7, color='lightgreen')
        axes[1,1].set_xlabel('개체 수')
        axes[1,1].set_ylabel('정상확률')
        axes[1,1].set_title('출생-죽음 과정 정상분포')
        axes[1,1].grid(True, alpha=0.3)
        
        # 출생율과 죽음율 표시
        axes_twin = axes[1,1].twinx()
        axes_twin.plot(x, birth_rates, 'ro-', alpha=0.7, label='출생율')
        axes_twin.plot(x, death_rates, 'bs-', alpha=0.7, label='죽음율')
        axes_twin.set_ylabel('율')
        axes_twin.legend()
    
    # 7. 시뮬레이션 수렴성
    if 'simulation' in mpa.results:
        conv_results = mpa.results['simulation']['convergence_results']
        pi_theory = mpa.results['simulation']['theoretical_stationary']
        
        lengths = list(conv_results.keys())
        errors = []
        
        for length in lengths:
            empirical = conv_results[length]
            error = np.sum(np.abs(empirical - pi_theory))
            errors.append(error)
        
        axes[1,2].loglog(lengths, errors, 'go-', linewidth=2, markersize=6)
        axes[1,2].set_xlabel('시뮬레이션 길이')
        axes[1,2].set_ylabel('L1 오차')
        axes[1,2].set_title('시뮬레이션 수렴성')
        axes[1,2].grid(True, alpha=0.3)
    
    # 8. 자기상관 함수
    if 'simulation' in mpa.results:
        autocorrs = mpa.results['simulation']['autocorrelation']['autocorr_function'][:20]
        
        lags = np.arange(len(autocorrs))
        axes[1,3].plot(lags, autocorrs, 'bo-', alpha=0.7)
        axes[1,3].axhline(0, color='red', linestyle='--', alpha=0.5)
        axes[1,3].set_xlabel('지연 (Lag)')
        axes[1,3].set_ylabel('자기상관')
        axes[1,3].set_title('자기상관 함수')
        axes[1,3].grid(True, alpha=0.3)
    
    # 9. MCMC 수락률 vs Step Size
    if 'mcmc' in mpa.results:
        mh_results = mpa.results['mcmc']['mh_results']
        
        step_sizes = list(mh_results.keys())
        acceptance_rates = [mh_results[s]['acceptance_rate'] for s in step_sizes]
        eff_samples = [mh_results[s]['effective_samples'] for s in step_sizes]
        
        axes[2,0].plot(step_sizes, acceptance_rates, 'ro-', linewidth=2, markersize=6)
        axes[2,0].set_xlabel('Step Size')
        axes[2,0].set_ylabel('수락률')
        axes[2,0].set_title('MCMC 수락률')
        axes[2,0].grid(True, alpha=0.3)
        
        # 최적 영역 표시 (0.2-0.5)
        axes[2,0].axhspan(0.2, 0.5, alpha=0.2, color='green', label='최적 범위')
        axes[2,0].legend()
    
    # 10. 유효 표본 크기
    if 'mcmc' in mpa.results:
        axes[2,1].plot(step_sizes, eff_samples, 'bs-', linewidth=2, markersize=6)
        axes[2,1].set_xlabel('Step Size')
        axes[2,1].set_ylabel('유효 표본 크기')
        axes[2,1].set_title('MCMC 효율성')
        axes[2,1].grid(True, alpha=0.3)
    
    # 11. MCMC 샘플 히스토그램 (목표 분포)
    if 'mcmc' in mpa.results:
        best_samples = None
        for step_size, data in mpa.results['mcmc']['mh_results'].items():
            if step_size == mpa.results['mcmc']['best_step_size']:
                best_samples = data['samples']
                break
        
        if best_samples is not None:
            axes[2,2].hist(best_samples, bins=50, density=True, alpha=0.7, 
                          color='lightblue', label='MCMC 샘플')
            
            # 이론적 목표 분포
            x_range = np.linspace(best_samples.min(), best_samples.max(), 200)
            target_density = mpa.results['mcmc']['target_density']
            y_theory = [target_density(x) for x in x_range]
            y_theory = y_theory / np.trapz(y_theory, x_range)  # 정규화
            
            axes[2,2].plot(x_range, y_theory, 'r-', linewidth=2, label='목표 분포')
            axes[2,2].set_xlabel('값')
            axes[2,2].set_ylabel('밀도')
            axes[2,2].set_title('MCMC vs 목표 분포')
            axes[2,2].legend()
            axes[2,2].grid(True, alpha=0.3)
    
    # 12. 베이즈 추론 결과
    if 'mcmc' in mpa.results:
        bayes_data = mpa.results['mcmc']['bayesian_inference']
        mcmc_samples = bayes_data['mcmc_samples']
        posterior_mu, posterior_sigma = bayes_data['posterior_parameters']
        
        # 사후분포 히스토그램
        axes[2,3].hist(mcmc_samples, bins=50, density=True, alpha=0.7,
                      color='lightgreen', label='MCMC 사후표본')
        
        # 이론적 사후분포
        x_range = np.linspace(mcmc_samples.min(), mcmc_samples.max(), 200)
        y_theory = (1/np.sqrt(2*np.pi*posterior_sigma**2)) * \
                   np.exp(-0.5 * (x_range - posterior_mu)**2 / posterior_sigma**2)
        
        axes[2,3].plot(x_range, y_theory, 'r-', linewidth=2, label='이론적 사후분포')
        
        # 실제값 표시
        axes[2,3].axvline(2.5, color='black', linestyle='--', alpha=0.7, label='실제값')
        
        axes[2,3].set_xlabel('모수 μ')
        axes[2,3].set_ylabel('밀도')
        axes[2,3].set_title('베이즈 추론 결과')
        axes[2,3].legend()
        axes[2,3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return mpa


if __name__ == "__main__":
    # 데모 실행
    demonstrate_markov_processes()
    
    # 종합 시각화
    create_markov_visualizations()