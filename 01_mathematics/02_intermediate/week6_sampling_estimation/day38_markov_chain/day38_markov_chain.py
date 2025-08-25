"""
Day 38: 마르코프 체인 기초 (Markov Chain Fundamentals) - 구현
Markov Chain Implementation and Analysis

이 파일은 마르코프 체인의 기본 이론과 다양한 응용을 구현합니다.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, linalg
from scipy.sparse import csr_matrix
import pandas as pd
from collections import defaultdict, Counter
import networkx as nx
import warnings
warnings.filterwarnings('ignore')

# 시각화 설정
plt.style.use('default')
sns.set_palette("husl")

class DiscreteMarkovChain:
    """이산 시간 마르코프 체인"""
    
    def __init__(self, transition_matrix, state_labels=None):
        """
        Parameters:
        - transition_matrix: n×n 전이 확률 행렬
        - state_labels: 상태 레이블 (선택사항)
        """
        self.P = np.array(transition_matrix)
        self.n_states = self.P.shape[0]
        
        # 확률행렬 검증
        if not self._is_stochastic_matrix():
            raise ValueError("전이 행렬이 확률행렬이 아닙니다.")
        
        self.state_labels = state_labels or [f"State {i}" for i in range(self.n_states)]
        self.stationary_dist = None
        self.eigenvals = None
        self.eigenvecs = None
        
    def _is_stochastic_matrix(self, tol=1e-10):
        """확률행렬 여부 검사"""
        # 모든 원소가 비음수
        if not np.all(self.P >= 0):
            return False
        
        # 각 행의 합이 1
        row_sums = np.sum(self.P, axis=1)
        return np.allclose(row_sums, 1.0, atol=tol)
    
    def simulate(self, initial_state, n_steps, random_state=42):
        """마르코프 체인 시뮬레이션"""
        np.random.seed(random_state)
        
        if isinstance(initial_state, int):
            current_state = initial_state
        else:
            # 초기 분포에서 샘플링
            current_state = np.random.choice(self.n_states, p=initial_state)
        
        chain = [current_state]
        
        for _ in range(n_steps):
            next_state = np.random.choice(
                self.n_states, 
                p=self.P[current_state, :]
            )
            chain.append(next_state)
            current_state = next_state
        
        return np.array(chain)
    
    def n_step_transition_matrix(self, n):
        """n-단계 전이 확률 행렬"""
        return np.linalg.matrix_power(self.P, n)
    
    def find_stationary_distribution(self):
        """정상분포 계산"""
        # 좌고유벡터 계산 (P^T의 고유벡터)
        eigenvals, eigenvecs = np.linalg.eig(self.P.T)
        
        # 고유값 1에 해당하는 고유벡터 찾기
        stationary_idx = np.argmin(np.abs(eigenvals - 1.0))
        stationary_vec = np.real(eigenvecs[:, stationary_idx])
        
        # 정규화하여 확률분포로 만들기
        stationary_vec = stationary_vec / np.sum(stationary_vec)
        
        # 음수가 있다면 절댓값 취하기 (부호 문제)
        if np.any(stationary_vec < 0):
            stationary_vec = np.abs(stationary_vec)
            stationary_vec = stationary_vec / np.sum(stationary_vec)
        
        self.stationary_dist = stationary_vec
        self.eigenvals = eigenvals
        self.eigenvecs = eigenvecs
        
        return stationary_vec
    
    def is_irreducible(self):
        """기약성(irreducibility) 검사"""
        # 강연결성 검사: 모든 상태 쌍이 서로 도달가능한지
        # 충분히 큰 k에 대해 P^k의 모든 원소가 양수인지 확인
        
        # 간단한 방법: (I + P)^(n-1)의 모든 원소가 양수인지 확인
        n = self.n_states
        augmented_matrix = np.eye(n) + self.P
        power_matrix = np.linalg.matrix_power(augmented_matrix, n - 1)
        
        return np.all(power_matrix > 0)
    
    def compute_period(self, state=None):
        """상태의 주기 계산 (근사적)"""
        if state is None:
            state = 0
        
        # P^k에서 P_ii^(k) > 0인 k들의 최대공약수
        periods = []
        max_power = min(50, self.n_states * 2)  # 계산 효율성을 위해 제한
        
        for k in range(1, max_power + 1):
            P_k = self.n_step_transition_matrix(k)
            if P_k[state, state] > 1e-10:
                periods.append(k)
        
        if len(periods) == 0:
            return None  # 재귀하지 않는 상태
        
        # 최대공약수 계산
        period = periods[0]
        for p in periods[1:]:
            period = np.gcd(period, p)
        
        return period
    
    def classify_states(self):
        """상태 분류"""
        classification = {}
        
        for i in range(self.n_states):
            classification[i] = {
                'period': self.compute_period(i),
                'is_recurrent': None  # 간단한 구현에서는 생략
            }
        
        # 체인 전체의 성질
        classification['chain_properties'] = {
            'irreducible': self.is_irreducible(),
            'aperiodic': all(
                classification[i]['period'] == 1 
                for i in range(self.n_states)
                if classification[i]['period'] is not None
            )
        }
        
        return classification
    
    def mixing_time_estimate(self, epsilon=0.01, max_steps=1000):
        """혼합 시간 추정 (근사적)"""
        if self.stationary_dist is None:
            self.find_stationary_distribution()
        
        # 초기 분포를 델타 함수로 설정
        mixing_times = []
        
        for initial_state in range(self.n_states):
            initial_dist = np.zeros(self.n_states)
            initial_dist[initial_state] = 1.0
            
            current_dist = initial_dist.copy()
            
            for t in range(1, max_steps + 1):
                current_dist = current_dist @ self.P
                
                # 전변분거리 계산
                tv_distance = 0.5 * np.sum(np.abs(current_dist - self.stationary_dist))
                
                if tv_distance <= epsilon:
                    mixing_times.append(t)
                    break
            else:
                mixing_times.append(max_steps)  # 수렴하지 않음
        
        return max(mixing_times)  # 최대 혼합 시간
    
    def spectral_gap(self):
        """스펙트럼 갭 계산"""
        if self.eigenvals is None:
            self.find_stationary_distribution()
        
        # 고유값들을 절댓값 기준으로 정렬
        eigenvals_abs = np.abs(self.eigenvals)
        eigenvals_abs.sort()
        
        # 두 번째로 큰 고유값 (첫 번째는 1)
        if len(eigenvals_abs) > 1:
            second_largest = eigenvals_abs[-2]
            return 1 - second_largest
        else:
            return 1.0

class ContinuousTimeMarkovChain:
    """연속 시간 마르코프 체인"""
    
    def __init__(self, generator_matrix, state_labels=None):
        """
        Parameters:
        - generator_matrix: 생성원 행렬 Q
        - state_labels: 상태 레이블
        """
        self.Q = np.array(generator_matrix)
        self.n_states = self.Q.shape[0]
        
        # 생성원 행렬 검증
        if not self._is_generator_matrix():
            raise ValueError("올바른 생성원 행렬이 아닙니다.")
        
        self.state_labels = state_labels or [f"State {i}" for i in range(self.n_states)]
    
    def _is_generator_matrix(self, tol=1e-10):
        """생성원 행렬 검증"""
        # 대각선 외 원소는 비음수
        for i in range(self.n_states):
            for j in range(self.n_states):
                if i != j and self.Q[i, j] < 0:
                    return False
        
        # 각 행의 합이 0
        row_sums = np.sum(self.Q, axis=1)
        return np.allclose(row_sums, 0.0, atol=tol)
    
    def transition_matrix(self, t):
        """시간 t에서의 전이 확률 행렬 P(t) = exp(Qt)"""
        return linalg.expm(self.Q * t)
    
    def simulate_gillespie(self, initial_state, max_time, random_state=42):
        """Gillespie 알고리즘을 이용한 시뮬레이션"""
        np.random.seed(random_state)
        
        times = [0.0]
        states = [initial_state]
        current_time = 0.0
        current_state = initial_state
        
        while current_time < max_time:
            # 현재 상태에서의 총 전이율
            total_rate = -self.Q[current_state, current_state]
            
            if total_rate == 0:
                break  # 흡수 상태
            
            # 다음 전이까지의 시간 (지수분포)
            waiting_time = np.random.exponential(1.0 / total_rate)
            
            if current_time + waiting_time > max_time:
                break
            
            # 목적지 상태 선택
            transition_rates = self.Q[current_state, :].copy()
            transition_rates[current_state] = 0  # 자기 자신으로의 전이 제거
            
            if np.sum(transition_rates) == 0:
                break
            
            transition_probs = transition_rates / np.sum(transition_rates)
            next_state = np.random.choice(self.n_states, p=transition_probs)
            
            # 업데이트
            current_time += waiting_time
            current_state = next_state
            
            times.append(current_time)
            states.append(current_state)
        
        return np.array(times), np.array(states)
    
    def find_stationary_distribution(self):
        """정상분포 계산 (πQ = 0)"""
        # Q^T π = 0을 풀기 (마지막 방정식을 Σπ_i = 1로 교체)
        A = self.Q.T.copy()
        A[-1, :] = 1.0  # 정규화 조건
        
        b = np.zeros(self.n_states)
        b[-1] = 1.0
        
        try:
            stationary_dist = np.linalg.solve(A, b)
            return stationary_dist
        except np.linalg.LinAlgError:
            # 특이행렬인 경우 최소제곱해
            stationary_dist, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            return stationary_dist

class RandomWalk:
    """랜덤 워크 구현"""
    
    def __init__(self, dimension=1, boundary=None):
        self.dimension = dimension
        self.boundary = boundary  # (min_val, max_val) 또는 None
    
    def simple_random_walk_1d(self, n_steps, p=0.5, initial_pos=0, random_state=42):
        """1차원 단순 랜덤 워크"""
        np.random.seed(random_state)
        
        positions = [initial_pos]
        current_pos = initial_pos
        
        for _ in range(n_steps):
            if np.random.random() < p:
                step = 1
            else:
                step = -1
            
            current_pos += step
            
            # 경계 조건 적용
            if self.boundary is not None:
                min_val, max_val = self.boundary
                current_pos = max(min_val, min(max_val, current_pos))
            
            positions.append(current_pos)
        
        return np.array(positions)
    
    def random_walk_2d(self, n_steps, initial_pos=(0, 0), random_state=42):
        """2차원 랜덤 워크"""
        np.random.seed(random_state)
        
        positions = [initial_pos]
        current_pos = np.array(initial_pos)
        
        for _ in range(n_steps):
            # 4방향 중 하나를 균등하게 선택
            direction = np.random.choice(4)
            
            if direction == 0:    # 위
                step = np.array([0, 1])
            elif direction == 1:  # 아래
                step = np.array([0, -1])
            elif direction == 2:  # 오른쪽
                step = np.array([1, 0])
            else:                 # 왼쪽
                step = np.array([-1, 0])
            
            current_pos += step
            positions.append(tuple(current_pos))
        
        return positions
    
    def gaussian_random_walk(self, n_steps, sigma=1.0, dimension=1, 
                           initial_pos=None, random_state=42):
        """가우시안 랜덤 워크"""
        np.random.seed(random_state)
        
        if initial_pos is None:
            initial_pos = np.zeros(dimension)
        
        current_pos = np.array(initial_pos)
        positions = [current_pos.copy()]
        
        for _ in range(n_steps):
            step = np.random.normal(0, sigma, dimension)
            current_pos += step
            positions.append(current_pos.copy())
        
        return np.array(positions)

class QueueingModel:
    """큐잉 모델 (M/M/1 큐)"""
    
    def __init__(self, arrival_rate, service_rate, capacity=None):
        """
        Parameters:
        - arrival_rate: 도착률 λ
        - service_rate: 서비스율 μ
        - capacity: 시스템 용량 (None이면 무한)
        """
        self.arrival_rate = arrival_rate
        self.service_rate = service_rate
        self.capacity = capacity
        self.rho = arrival_rate / service_rate
        
        if capacity is None and self.rho >= 1:
            print("Warning: ρ ≥ 1 이므로 시스템이 불안정합니다.")
    
    def create_transition_matrix(self, max_states=50):
        """전이 확률 행렬 생성 (이산화)"""
        n = min(max_states, self.capacity + 1 if self.capacity else max_states)
        P = np.zeros((n, n))
        
        for i in range(n):
            if i == 0:
                # 상태 0 (빈 시스템)
                P[i, i] = self.service_rate / (self.arrival_rate + self.service_rate)
                P[i, i+1] = self.arrival_rate / (self.arrival_rate + self.service_rate)
            elif i == n - 1:
                # 최대 상태
                if self.capacity is None:
                    # 무한 용량: 이론적으로는 더 높은 상태가 있지만 절단
                    P[i, i-1] = self.service_rate / (self.arrival_rate + self.service_rate)
                    P[i, i] = self.arrival_rate / (self.arrival_rate + self.service_rate)
                else:
                    # 유한 용량: 더 이상 고객 도착 불가
                    P[i, i-1] = 1.0
            else:
                # 중간 상태
                total_rate = self.arrival_rate + self.service_rate
                P[i, i-1] = self.service_rate / total_rate
                P[i, i+1] = self.arrival_rate / total_rate
        
        return P
    
    def stationary_distribution_analytical(self, max_states=50):
        """해석적 정상분포 계산"""
        if self.capacity is None:
            # M/M/1 큐 (무한 용량)
            if self.rho >= 1:
                return None  # 정상분포가 존재하지 않음
            
            n = max_states
            pi = np.zeros(n)
            
            for k in range(n):
                pi[k] = (1 - self.rho) * (self.rho ** k)
            
            return pi
        else:
            # M/M/1/K 큐 (유한 용량)
            n = self.capacity + 1
            pi = np.zeros(n)
            
            if self.rho == 1:
                pi[:] = 1.0 / n
            else:
                denominator = (1 - self.rho**(n)) / (1 - self.rho)
                for k in range(n):
                    pi[k] = (self.rho**k) / denominator
            
            return pi
    
    def performance_measures(self, stationary_dist):
        """성능 척도 계산"""
        if stationary_dist is None:
            return None
        
        # 평균 고객 수
        L = sum(k * stationary_dist[k] for k in range(len(stationary_dist)))
        
        # 평균 대기 시간 (Little's Law)
        if self.capacity is None:
            effective_arrival_rate = self.arrival_rate
        else:
            # 시스템이 가득 찰 확률
            prob_full = stationary_dist[-1]
            effective_arrival_rate = self.arrival_rate * (1 - prob_full)
        
        if effective_arrival_rate > 0:
            W = L / effective_arrival_rate
        else:
            W = 0
        
        return {
            'L': L,  # 평균 고객 수
            'W': W,  # 평균 대기 시간
            'rho': self.rho,  # 이용률
            'effective_arrival_rate': effective_arrival_rate
        }

def demonstrate_basic_markov_chain():
    """기본 마르코프 체인 데모"""
    print("=== 기본 마르코프 체인 데모 ===")
    
    # 간단한 3상태 마르코프 체인
    P = np.array([
        [0.7, 0.2, 0.1],
        [0.3, 0.4, 0.3],
        [0.2, 0.3, 0.5]
    ])
    
    state_labels = ["State A", "State B", "State C"]
    mc = DiscreteMarkovChain(P, state_labels)
    
    print("전이 확률 행렬:")
    print(P)
    
    # 정상분포 계산
    stationary = mc.find_stationary_distribution()
    print(f"\n정상분포: {stationary}")
    print(f"검증 (π = πP): {np.allclose(stationary @ P, stationary)}")
    
    # 체인 분류
    classification = mc.classify_states()
    print(f"\n체인 성질:")
    print(f"  기약성: {classification['chain_properties']['irreducible']}")
    print(f"  비주기성: {classification['chain_properties']['aperiodic']}")
    
    # 스펙트럼 갭과 혼합 시간
    gap = mc.spectral_gap()
    mixing_time = mc.mixing_time_estimate()
    
    print(f"  스펙트럼 갭: {gap:.4f}")
    print(f"  혼합 시간 (ε=0.01): {mixing_time}")
    
    # 시뮬레이션
    chain = mc.simulate(initial_state=0, n_steps=1000)
    
    # 경험적 분포
    empirical_dist = np.bincount(chain, minlength=3) / len(chain)
    print(f"\n경험적 분포 (1000 steps): {empirical_dist}")
    print(f"이론적 분포와의 차이: {np.abs(empirical_dist - stationary).max():.4f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 전이 확률 행렬 히트맵
    sns.heatmap(P, annot=True, cmap='Blues', ax=axes[0, 0],
                xticklabels=state_labels, yticklabels=state_labels)
    axes[0, 0].set_title('전이 확률 행렬')
    
    # 2. 정상분포 비교
    x = np.arange(3)
    width = 0.35
    axes[0, 1].bar(x - width/2, stationary, width, label='이론적', alpha=0.8)
    axes[0, 1].bar(x + width/2, empirical_dist, width, label='경험적', alpha=0.8)
    axes[0, 1].set_xlabel('상태')
    axes[0, 1].set_ylabel('확률')
    axes[0, 1].set_title('정상분포 비교')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(state_labels)
    axes[0, 1].legend()
    
    # 3. 체인의 경로
    axes[1, 0].plot(chain[:200], 'o-', markersize=3, linewidth=1)
    axes[1, 0].set_xlabel('시간')
    axes[1, 0].set_ylabel('상태')
    axes[1, 0].set_title('마르코프 체인 경로 (첫 200 단계)')
    axes[1, 0].set_yticks([0, 1, 2])
    axes[1, 0].set_yticklabels(state_labels)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. n-단계 전이 확률의 수렴
    steps = range(1, 21)
    convergence_data = []
    
    for n in steps:
        P_n = mc.n_step_transition_matrix(n)
        # 첫 번째 행이 정상분포에 얼마나 가까운지
        distance = np.linalg.norm(P_n[0, :] - stationary)
        convergence_data.append(distance)
    
    axes[1, 1].semilogy(steps, convergence_data, 'bo-', linewidth=2, markersize=6)
    axes[1, 1].set_xlabel('n (단계)')
    axes[1, 1].set_ylabel('||P^n[0,:] - π||')
    axes[1, 1].set_title('정상분포로의 수렴')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return mc, chain

def demonstrate_continuous_time_markov_chain():
    """연속 시간 마르코프 체인 데모"""
    print("\n=== 연속 시간 마르코프 체인 데모 ===")
    
    # 2-상태 생멸 과정 (birth-death process)
    lambda_rate = 2.0  # 출생률
    mu_rate = 3.0      # 사멸률
    
    Q = np.array([
        [-lambda_rate, lambda_rate],
        [mu_rate, -mu_rate]
    ])
    
    print(f"생성원 행렬 Q:")
    print(Q)
    
    ctmc = ContinuousTimeMarkovChain(Q, ["State 0", "State 1"])
    
    # 정상분포 계산
    stationary = ctmc.find_stationary_distribution()
    print(f"정상분포: {stationary}")
    
    # 해석적 해와 비교
    analytical_pi_0 = mu_rate / (lambda_rate + mu_rate)
    analytical_pi_1 = lambda_rate / (lambda_rate + mu_rate)
    print(f"해석적 정상분포: [{analytical_pi_0:.4f}, {analytical_pi_1:.4f}]")
    
    # Gillespie 시뮬레이션
    times, states = ctmc.simulate_gillespie(initial_state=0, max_time=10.0)
    
    print(f"시뮬레이션: {len(times)}개의 전이, 최종 시간: {times[-1]:.2f}")
    
    # 각 상태에서 보낸 시간 계산
    state_times = [0.0, 0.0]
    
    for i in range(len(times) - 1):
        duration = times[i+1] - times[i]
        state_times[states[i]] += duration
    
    # 마지막 상태에서 보낸 시간 (시뮬레이션 종료까지)
    if len(times) > 1:
        state_times[states[-1]] += 10.0 - times[-1]
    else:
        state_times[states[0]] = 10.0
    
    total_time = sum(state_times)
    empirical_stationary = [t / total_time for t in state_times]
    
    print(f"경험적 정상분포: {empirical_stationary}")
    print(f"오차: {np.abs(np.array(empirical_stationary) - stationary).max():.4f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. 전이율 다이어그램
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=lambda_rate, label=f'λ={lambda_rate}')
    G.add_edge(1, 0, weight=mu_rate, label=f'μ={mu_rate}')
    
    pos = {0: (0, 0), 1: (2, 0)}
    nx.draw(G, pos, with_labels=True, node_color='lightblue', 
            node_size=1000, font_size=16, ax=axes[0, 0])
    
    # 엣지 레이블
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels, ax=axes[0, 0])
    axes[0, 0].set_title('상태 전이 다이어그램')
    
    # 2. 정상분포 비교
    states_labels = ['State 0', 'State 1']
    x = np.arange(2)
    width = 0.35
    
    axes[0, 1].bar(x - width/2, stationary, width, label='이론적', alpha=0.8)
    axes[0, 1].bar(x + width/2, empirical_stationary, width, label='경험적', alpha=0.8)
    axes[0, 1].set_xlabel('상태')
    axes[0, 1].set_ylabel('확률')
    axes[0, 1].set_title('정상분포 비교')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(states_labels)
    axes[0, 1].legend()
    
    # 3. 시간에 따른 상태 변화
    axes[1, 0].step(times, states, where='post', linewidth=2)
    axes[1, 0].set_xlabel('시간')
    axes[1, 0].set_ylabel('상태')
    axes[1, 0].set_title('연속 시간 마르코프 체인 경로')
    axes[1, 0].set_yticks([0, 1])
    axes[1, 0].set_yticklabels(states_labels)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 전이 확률 행렬의 시간 진화
    time_points = np.linspace(0.1, 5.0, 50)
    prob_evolution = []
    
    for t in time_points:
        P_t = ctmc.transition_matrix(t)
        prob_evolution.append(P_t[0, 1])  # P_01(t)
    
    axes[1, 1].plot(time_points, prob_evolution, 'b-', linewidth=2, label='P₀₁(t)')
    axes[1, 1].axhline(y=stationary[1], color='r', linestyle='--', 
                       linewidth=2, label='정상확률')
    axes[1, 1].set_xlabel('시간 t')
    axes[1, 1].set_ylabel('전이 확률')
    axes[1, 1].set_title('전이 확률의 시간 진화')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return ctmc, times, states

def demonstrate_random_walks():
    """랜덤 워크 데모"""
    print("\n=== 랜덤 워크 데모 ===")
    
    rw = RandomWalk()
    
    # 1. 1차원 단순 랜덤 워크
    print("1. 1차원 단순 랜덤 워크")
    
    # 대칭 랜덤 워크 (p=0.5)
    walk_symmetric = rw.simple_random_walk_1d(1000, p=0.5, random_state=42)
    
    # 비대칭 랜덤 워크 (p=0.6)
    walk_asymmetric = rw.simple_random_walk_1d(1000, p=0.6, random_state=42)
    
    # 경계가 있는 랜덤 워크
    rw_bounded = RandomWalk(boundary=(-10, 10))
    walk_bounded = rw_bounded.simple_random_walk_1d(1000, p=0.5, random_state=42)
    
    print(f"대칭 RW - 최종 위치: {walk_symmetric[-1]}, 최대 변위: {max(abs(walk_symmetric))}")
    print(f"비대칭 RW - 최종 위치: {walk_asymmetric[-1]}, 평균 위치: {np.mean(walk_asymmetric):.2f}")
    print(f"경계 RW - 최종 위치: {walk_bounded[-1]}, 경계 도달 횟수: {np.sum((np.abs(walk_bounded) == 10))}")
    
    # 2. 2차원 랜덤 워크
    print("\n2. 2차원 랜덤 워크")
    walk_2d = rw.random_walk_2d(1000, random_state=42)
    walk_2d = np.array(walk_2d)
    
    # 원점으로부터의 거리
    distances = np.sqrt(walk_2d[:, 0]**2 + walk_2d[:, 1]**2)
    print(f"최종 거리: {distances[-1]:.2f}, 최대 거리: {max(distances):.2f}")
    print(f"평균 제곱 거리: {np.mean(distances**2):.2f}")
    
    # 3. 가우시안 랜덤 워크
    print("\n3. 가우시안 랜덤 워크")
    gaussian_walk_1d = rw.gaussian_random_walk(1000, sigma=0.1, dimension=1, random_state=42)
    gaussian_walk_2d = rw.gaussian_random_walk(1000, sigma=0.1, dimension=2, random_state=42)
    
    print(f"1D 가우시안 RW - 최종 위치: {gaussian_walk_1d[-1]:.3f}")
    print(f"2D 가우시안 RW - 최종 거리: {np.linalg.norm(gaussian_walk_2d[-1]):.3f}")
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1D 랜덤 워크들
    time_steps = np.arange(len(walk_symmetric))
    
    axes[0, 0].plot(time_steps, walk_symmetric, 'b-', alpha=0.8, linewidth=1, label='대칭 (p=0.5)')
    axes[0, 0].plot(time_steps, walk_asymmetric, 'r-', alpha=0.8, linewidth=1, label='비대칭 (p=0.6)')
    axes[0, 0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[0, 0].set_xlabel('시간')
    axes[0, 0].set_ylabel('위치')
    axes[0, 0].set_title('1차원 단순 랜덤 워크')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 경계가 있는 랜덤 워크
    axes[0, 1].plot(time_steps, walk_bounded, 'g-', alpha=0.8, linewidth=1)
    axes[0, 1].axhline(y=10, color='red', linestyle='--', linewidth=2, label='상한')
    axes[0, 1].axhline(y=-10, color='red', linestyle='--', linewidth=2, label='하한')
    axes[0, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[0, 1].set_xlabel('시간')
    axes[0, 1].set_ylabel('위치')
    axes[0, 1].set_title('경계가 있는 랜덤 워크')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 1D 가우시안 랜덤 워크
    axes[0, 2].plot(gaussian_walk_1d, 'purple', alpha=0.8, linewidth=1)
    axes[0, 2].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[0, 2].set_xlabel('시간')
    axes[0, 2].set_ylabel('위치')
    axes[0, 2].set_title('1차원 가우시안 랜덤 워크')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 2D 랜덤 워크 경로
    axes[1, 0].plot(walk_2d[:, 0], walk_2d[:, 1], 'b-', alpha=0.6, linewidth=1)
    axes[1, 0].plot(walk_2d[0, 0], walk_2d[0, 1], 'go', markersize=10, label='시작')
    axes[1, 0].plot(walk_2d[-1, 0], walk_2d[-1, 1], 'ro', markersize=10, label='끝')
    axes[1, 0].set_xlabel('X')
    axes[1, 0].set_ylabel('Y')
    axes[1, 0].set_title('2차원 랜덤 워크')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].axis('equal')
    
    # 2D 가우시안 랜덤 워크
    axes[1, 1].plot(gaussian_walk_2d[:, 0], gaussian_walk_2d[:, 1], 'purple', alpha=0.6, linewidth=1)
    axes[1, 1].plot(gaussian_walk_2d[0, 0], gaussian_walk_2d[0, 1], 'go', markersize=10, label='시작')
    axes[1, 1].plot(gaussian_walk_2d[-1, 0], gaussian_walk_2d[-1, 1], 'ro', markersize=10, label='끝')
    axes[1, 1].set_xlabel('X')
    axes[1, 1].set_ylabel('Y')
    axes[1, 1].set_title('2차원 가우시안 랜덤 워크')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axis('equal')
    
    # 거리의 시간 진화
    axes[1, 2].plot(distances, 'orange', linewidth=2, label='2D RW')
    gaussian_distances = np.linalg.norm(gaussian_walk_2d, axis=1)
    axes[1, 2].plot(gaussian_distances, 'purple', linewidth=2, label='2D 가우시안 RW')
    
    # 이론적 기댓값 (√t)
    theoretical = np.sqrt(np.arange(len(distances)))
    axes[1, 2].plot(theoretical, 'k--', linewidth=2, alpha=0.7, label='이론적 √t')
    
    axes[1, 2].set_xlabel('시간')
    axes[1, 2].set_ylabel('원점으로부터 거리')
    axes[1, 2].set_title('2차원 랜덤 워크의 거리 진화')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return walk_symmetric, walk_2d, gaussian_walk_2d

def demonstrate_queueing_model():
    """큐잉 모델 데모"""
    print("\n=== M/M/1 큐잉 모델 데모 ===")
    
    # 시스템 파라미터
    lambda_rate = 3.0  # 고객 도착률 (고객/시간)
    mu_rate = 4.0      # 서비스율 (고객/시간)
    
    # 안정 시스템 (ρ < 1)
    queue_stable = QueueingModel(lambda_rate, mu_rate)
    print(f"시스템 1: λ = {lambda_rate}, μ = {mu_rate}, ρ = {queue_stable.rho:.3f}")
    
    # 불안정 시스템 (ρ > 1)
    queue_unstable = QueueingModel(5.0, 4.0)
    print(f"시스템 2: λ = 5.0, μ = 4.0, ρ = {queue_unstable.rho:.3f}")
    
    # 임계 시스템 (ρ = 1)
    queue_critical = QueueingModel(4.0, 4.0)
    print(f"시스템 3: λ = 4.0, μ = 4.0, ρ = {queue_critical.rho:.3f}")
    
    # 유한 용량 시스템
    queue_finite = QueueingModel(3.0, 4.0, capacity=10)
    print(f"시스템 4: λ = 3.0, μ = 4.0, K = 10, ρ = {queue_finite.rho:.3f}")
    
    # 정상분포 계산
    systems = [
        ("안정 (ρ<1)", queue_stable),
        ("불안정 (ρ>1)", queue_unstable),
        ("임계 (ρ=1)", queue_critical),
        ("유한용량", queue_finite)
    ]
    
    results = {}
    
    for name, queue_system in systems:
        print(f"\n{name} 시스템:")
        
        # 해석적 정상분포
        pi_analytical = queue_system.stationary_distribution_analytical(max_states=20)
        
        if pi_analytical is not None:
            # 성능 척도
            performance = queue_system.performance_measures(pi_analytical)
            
            print(f"  평균 고객 수 (L): {performance['L']:.3f}")
            print(f"  평균 대기 시간 (W): {performance['W']:.3f}")
            
            # 마르코프 체인 시뮬레이션과 비교
            P = queue_system.create_transition_matrix(max_states=20)
            mc = DiscreteMarkovChain(P)
            pi_numerical = mc.find_stationary_distribution()
            
            print(f"  해석적 vs 수치적 정상분포 오차: {np.abs(pi_analytical[:len(pi_numerical)] - pi_numerical).max():.6f}")
            
            results[name] = {
                'analytical': pi_analytical,
                'numerical': pi_numerical,
                'performance': performance
            }
        else:
            print("  정상분포가 존재하지 않습니다 (불안정 시스템)")
            results[name] = None
    
    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. 정상분포 비교 (안정 시스템)
    if results["안정 (ρ<1)"] is not None:
        stable_analytical = results["안정 (ρ<1)"]['analytical'][:15]
        stable_numerical = results["안정 (ρ<1)"]['numerical'][:15]
        
        x = np.arange(len(stable_analytical))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, stable_analytical, width, 
                      label='해석적', alpha=0.8)
        axes[0, 0].bar(x + width/2, stable_numerical, width, 
                      label='수치적', alpha=0.8)
        axes[0, 0].set_xlabel('고객 수')
        axes[0, 0].set_ylabel('확률')
        axes[0, 0].set_title('M/M/1 큐의 정상분포 (ρ=0.75)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # 2. ρ에 따른 성능 변화
    rho_values = np.linspace(0.1, 0.95, 20)
    L_values = []
    W_values = []
    
    for rho in rho_values:
        temp_queue = QueueingModel(rho * 4.0, 4.0)  # μ = 4 고정
        pi_temp = temp_queue.stationary_distribution_analytical()
        perf_temp = temp_queue.performance_measures(pi_temp)
        L_values.append(perf_temp['L'])
        W_values.append(perf_temp['W'])
    
    axes[0, 1].plot(rho_values, L_values, 'bo-', linewidth=2, markersize=6, label='L (평균 고객 수)')
    axes[0, 1].set_xlabel('이용률 ρ')
    axes[0, 1].set_ylabel('평균 고객 수 L')
    axes[0, 1].set_title('이용률에 따른 평균 고객 수')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 대기 시간 변화
    axes[1, 0].plot(rho_values, W_values, 'ro-', linewidth=2, markersize=6, label='W (평균 대기 시간)')
    axes[1, 0].set_xlabel('이용률 ρ')
    axes[1, 0].set_ylabel('평균 대기 시간 W')
    axes[1, 0].set_title('이용률에 따른 평균 대기 시간')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 유한 용량과 무한 용량 비교
    if results["유한용량"] is not None:
        finite_dist = results["유한용량"]['analytical']
        infinite_dist = results["안정 (ρ<1)"]['analytical'][:len(finite_dist)]
        
        x = np.arange(len(finite_dist))
        width = 0.35
        
        axes[1, 1].bar(x - width/2, infinite_dist, width, 
                      label='무한용량 M/M/1', alpha=0.8)
        axes[1, 1].bar(x + width/2, finite_dist, width, 
                      label='유한용량 M/M/1/10', alpha=0.8)
        axes[1, 1].set_xlabel('고객 수')
        axes[1, 1].set_ylabel('확률')
        axes[1, 1].set_title('유한 vs 무한 용량 큐')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return results

def main():
    """메인 실행 함수"""
    print("Day 38: 마르코프 체인 기초 종합 실습")
    print("=" * 60)
    
    # 기본 마르코프 체인
    mc_results = demonstrate_basic_markov_chain()
    
    # 연속 시간 마르코프 체인
    ctmc_results = demonstrate_continuous_time_markov_chain()
    
    # 랜덤 워크
    rw_results = demonstrate_random_walks()
    
    # 큐잉 모델
    queue_results = demonstrate_queueing_model()
    
    print("\n" + "=" * 60)
    print("Day 38 마르코프 체인 기초 실습 완료!")
    print("다양한 마르코프 체인 모델들을 성공적으로 구현하고 분석했습니다.")
    
    # 핵심 결과 요약
    print("\n📊 주요 결과 요약:")
    mc, chain = mc_results
    print(f"- 이산 MC: 혼합 시간 {mc.mixing_time_estimate()}, 스펙트럼 갭 {mc.spectral_gap():.3f}")
    
    ctmc, times, states = ctmc_results
    print(f"- 연속 MC: {len(times)}개 전이, 시뮬레이션 시간 {times[-1]:.2f}")
    
    walk_1d, walk_2d, gaussian_2d = rw_results
    final_distance_2d = np.linalg.norm(walk_2d[-1])
    print(f"- 랜덤 워크: 2D 최종 거리 {final_distance_2d:.2f}")
    
    stable_performance = queue_results["안정 (ρ<1)"]['performance'] if queue_results["안정 (ρ<1)"] else None
    if stable_performance:
        print(f"- M/M/1 큐: 평균 고객 수 {stable_performance['L']:.2f}, 평균 대기 시간 {stable_performance['W']:.2f}")
    
    return {
        'discrete_mc': mc_results,
        'continuous_mc': ctmc_results,
        'random_walks': rw_results,
        'queueing': queue_results
    }

if __name__ == "__main__":
    results = main()