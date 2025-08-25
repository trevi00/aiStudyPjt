"""
Day 95: 확률적 최적화 (Stochastic Optimization)
SGD, 확률적 근사, MDP, 포트폴리오 최적화 등 확률적 최적화의 핵심 알고리즘들
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize
from scipy.stats import norm
import seaborn as sns
from typing import Callable, Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

class StochasticOptimization:
    """확률적 최적화 분석 클래스"""
    
    def __init__(self):
        """초기화"""
        self.results = {}
        print("=== Day 95: 확률적 최적화 ===")
        print("SGD, 확률적 근사, MDP, 포트폴리오 최적화")
        print("-" * 50)
    
    # 1. 확률적 경사하강법 (SGD) 변형들
    def stochastic_gradient_descent_variants(self):
        """SGD와 그 변형들의 비교 분석"""
        print("\n1. 확률적 경사하강법 변형들")
        print("-" * 40)
        
        # 목적함수: 볼록 이차함수 + 노이즈
        # f(x) = (1/2) * x^T A x + b^T x + 노이즈
        
        # 문제 설정
        d = 10  # 차원
        np.random.seed(42)
        
        # 양정치 행렬 A 생성
        A_temp = np.random.randn(d, d)
        A = A_temp.T @ A_temp + np.eye(d)  # 조건수 조절
        b = np.random.randn(d)
        
        # 최적해
        x_optimal = -np.linalg.solve(A, b)
        f_optimal = 0.5 * x_optimal.T @ A @ x_optimal + b.T @ x_optimal
        
        print(f"문제 차원: {d}")
        print(f"조건수: {np.linalg.cond(A):.2f}")
        print(f"최적값: {f_optimal:.6f}")
        
        # 확률적 기울기 함수 (노이즈 추가)
        def stochastic_gradient(x, noise_std=0.1):
            """확률적 기울기 계산"""
            deterministic_grad = A @ x + b
            noise = np.random.normal(0, noise_std, d)
            return deterministic_grad + noise
        
        def objective_function(x):
            """목적함수 값"""
            return 0.5 * x.T @ A @ x + b.T @ x
        
        # 다양한 SGD 변형들 구현
        def sgd_vanilla(x_init, n_iterations, learning_rate):
            """기본 SGD"""
            x = x_init.copy()
            trajectory = [x.copy()]
            
            for k in range(n_iterations):
                grad = stochastic_gradient(x)
                x = x - learning_rate * grad
                trajectory.append(x.copy())
            
            return np.array(trajectory)
        
        def sgd_momentum(x_init, n_iterations, learning_rate, momentum=0.9):
            """모멘텀 SGD"""
            x = x_init.copy()
            v = np.zeros_like(x)
            trajectory = [x.copy()]
            
            for k in range(n_iterations):
                grad = stochastic_gradient(x)
                v = momentum * v + learning_rate * grad
                x = x - v
                trajectory.append(x.copy())
            
            return np.array(trajectory)
        
        def sgd_adagrad(x_init, n_iterations, learning_rate, eps=1e-8):
            """AdaGrad"""
            x = x_init.copy()
            G = np.zeros_like(x)
            trajectory = [x.copy()]
            
            for k in range(n_iterations):
                grad = stochastic_gradient(x)
                G += grad**2
                adaptive_lr = learning_rate / (np.sqrt(G) + eps)
                x = x - adaptive_lr * grad
                trajectory.append(x.copy())
            
            return np.array(trajectory)
        
        def sgd_rmsprop(x_init, n_iterations, learning_rate, decay=0.9, eps=1e-8):
            """RMSprop"""
            x = x_init.copy()
            v = np.zeros_like(x)
            trajectory = [x.copy()]
            
            for k in range(n_iterations):
                grad = stochastic_gradient(x)
                v = decay * v + (1 - decay) * grad**2
                adaptive_lr = learning_rate / (np.sqrt(v) + eps)
                x = x - adaptive_lr * grad
                trajectory.append(x.copy())
            
            return np.array(trajectory)
        
        def sgd_adam(x_init, n_iterations, learning_rate, beta1=0.9, beta2=0.999, eps=1e-8):
            """Adam"""
            x = x_init.copy()
            m = np.zeros_like(x)
            v = np.zeros_like(x)
            trajectory = [x.copy()]
            
            for k in range(n_iterations):
                grad = stochastic_gradient(x)
                
                # 모멘트 업데이트
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * grad**2
                
                # 편향 보정
                m_hat = m / (1 - beta1**(k+1))
                v_hat = v / (1 - beta2**(k+1))
                
                # 매개변수 업데이트
                x = x - learning_rate * m_hat / (np.sqrt(v_hat) + eps)
                trajectory.append(x.copy())
            
            return np.array(trajectory)
        
        # 실험 설정
        x_init = np.random.randn(d) * 2  # 초기점
        n_iterations = 1000
        learning_rate = 0.01
        
        print(f"\n알고리즘 비교 (반복 횟수: {n_iterations}, 학습률: {learning_rate})")
        print("-" * 60)
        
        # 각 알고리즘 실행
        algorithms = {
            'SGD': lambda: sgd_vanilla(x_init, n_iterations, learning_rate),
            'Momentum': lambda: sgd_momentum(x_init, n_iterations, learning_rate),
            'AdaGrad': lambda: sgd_adagrad(x_init, n_iterations, learning_rate),
            'RMSprop': lambda: sgd_rmsprop(x_init, n_iterations, learning_rate),
            'Adam': lambda: sgd_adam(x_init, n_iterations, learning_rate)
        }
        
        trajectories = {}
        convergence_analysis = {}
        
        for name, algorithm in algorithms.items():
            trajectory = algorithm()
            trajectories[name] = trajectory
            
            # 수렴 분석
            distances = np.linalg.norm(trajectory - x_optimal, axis=1)
            objectives = [objective_function(x) - f_optimal for x in trajectory]
            
            final_distance = distances[-1]
            final_objective = objectives[-1]
            
            # 수렴 속도 (마지막 100 반복의 평균 감소율)
            if len(distances) > 100:
                recent_distances = distances[-100:]
                conv_rate = np.mean(recent_distances[1:] / recent_distances[:-1])
            else:
                conv_rate = np.nan
            
            convergence_analysis[name] = {
                'distances': distances,
                'objectives': objectives,
                'final_distance': final_distance,
                'final_objective': final_objective,
                'convergence_rate': conv_rate
            }
            
            print(f"{name:10s}: 최종 거리 = {final_distance:.6f}, 목적값 = {final_objective:.6f}")
        
        # 학습률에 따른 수렴성 분석
        print(f"\n학습률 민감도 분석:")
        print("-" * 40)
        
        learning_rates = [0.001, 0.01, 0.1, 0.5]
        lr_analysis = {}
        
        for lr in learning_rates:
            trajectory_sgd = sgd_vanilla(x_init, 500, lr)
            trajectory_adam = sgd_adam(x_init, 500, lr)
            
            # 최종 거리
            final_dist_sgd = np.linalg.norm(trajectory_sgd[-1] - x_optimal)
            final_dist_adam = np.linalg.norm(trajectory_adam[-1] - x_optimal)
            
            lr_analysis[lr] = {
                'sgd_final_distance': final_dist_sgd,
                'adam_final_distance': final_dist_adam
            }
            
            print(f"lr = {lr:5.3f}: SGD = {final_dist_sgd:.6f}, Adam = {final_dist_adam:.6f}")
        
        # 배치 크기 효과
        print(f"\n배치 크기 효과 (미니배치 SGD):")
        print("-" * 40)
        
        def minibatch_sgd(x_init, n_iterations, learning_rate, batch_size):
            """미니배치 SGD"""
            x = x_init.copy()
            trajectory = [x.copy()]
            
            for k in range(n_iterations):
                # 배치 기울기 계산
                batch_grads = []
                for _ in range(batch_size):
                    batch_grads.append(stochastic_gradient(x))
                
                avg_grad = np.mean(batch_grads, axis=0)
                x = x - learning_rate * avg_grad
                trajectory.append(x.copy())
            
            return np.array(trajectory)
        
        batch_sizes = [1, 5, 10, 20]
        batch_analysis = {}
        
        for batch_size in batch_sizes:
            trajectory = minibatch_sgd(x_init, 500, 0.01, batch_size)
            final_distance = np.linalg.norm(trajectory[-1] - x_optimal)
            
            # 분산 분석 (마지막 100개 포인트)
            recent_points = trajectory[-100:]
            variance = np.var(np.linalg.norm(recent_points - x_optimal, axis=1))
            
            batch_analysis[batch_size] = {
                'final_distance': final_distance,
                'variance': variance
            }
            
            print(f"배치크기 {batch_size:2d}: 최종거리 = {final_distance:.6f}, 분산 = {variance:.6f}")
        
        self.results['sgd_variants'] = {
            'problem_setup': {
                'dimension': d,
                'condition_number': np.linalg.cond(A),
                'optimal_point': x_optimal,
                'optimal_value': f_optimal
            },
            'trajectories': trajectories,
            'convergence_analysis': convergence_analysis,
            'learning_rate_analysis': lr_analysis,
            'batch_analysis': batch_analysis
        }
        
        return trajectories, convergence_analysis
    
    # 2. 확률적 근사 (Stochastic Approximation)
    def stochastic_approximation_algorithms(self):
        """확률적 근사 알고리즘들"""
        print("\n2. 확률적 근사 알고리즘")
        print("-" * 40)
        
        # 예제 1: Robbins-Monro 알고리즘
        print("예제 1: Robbins-Monro 알고리즘")
        print("방정식 h(x) = 0의 해 찾기")
        
        # h(x) = E[H(x, ξ)] = x³ - 2x + 1
        # 참해: x³ - 2x + 1 = 0의 해들
        def h_function(x):
            """목표 함수 h(x) = x³ - 2x + 1"""
            return x**3 - 2*x + 1
        
        def H_stochastic(x, noise_std=0.2):
            """확률적 관측 H(x, ξ) = h(x) + 노이즈"""
            return h_function(x) + np.random.normal(0, noise_std)
        
        # 참해 계산
        roots = np.roots([1, 0, -2, 1])  # x³ - 2x + 1 = 0
        real_roots = [r.real for r in roots if abs(r.imag) < 1e-10]
        target_root = max(real_roots)  # 가장 큰 실근
        
        print(f"목표 방정식: h(x) = x³ - 2x + 1 = 0")
        print(f"실근들: {real_roots}")
        print(f"목표근: {target_root:.6f}")
        
        # Robbins-Monro 알고리즘
        def robbins_monro(x_init, n_iterations, learning_rates):
            """Robbins-Monro 알고리즘"""
            x = x_init
            trajectory = [x]
            
            for k in range(n_iterations):
                alpha_k = learning_rates[k] if k < len(learning_rates) else learning_rates[-1]
                observation = H_stochastic(x)
                x = x - alpha_k * observation
                trajectory.append(x)
            
            return np.array(trajectory)
        
        # 다양한 학습률 스케줄
        n_iterations = 2000
        x_init = 2.0  # 초기값
        
        # 학습률 스케줄들
        schedules = {
            'constant': [0.01] * n_iterations,
            '1/k': [1.0 / (k + 1) for k in range(n_iterations)],
            '1/√k': [1.0 / np.sqrt(k + 1) for k in range(n_iterations)],
            'decreasing': [0.1 / (1 + 0.01 * k) for k in range(n_iterations)]
        }
        
        print(f"\n학습률 스케줄 비교:")
        print("스케줄        최종값      오차       수렴성")
        print("-" * 50)
        
        rm_results = {}
        
        for schedule_name, learning_rates in schedules.items():
            trajectory = robbins_monro(x_init, n_iterations, learning_rates)
            final_value = trajectory[-1]
            error = abs(final_value - target_root)
            
            # 수렴성 측정 (마지막 200개 점의 분산)
            if len(trajectory) >= 200:
                convergence_measure = np.var(trajectory[-200:])
            else:
                convergence_measure = np.var(trajectory)
            
            rm_results[schedule_name] = {
                'trajectory': trajectory,
                'final_value': final_value,
                'error': error,
                'convergence_measure': convergence_measure
            }
            
            print(f"{schedule_name:12s}  {final_value:8.4f}  {error:8.6f}  {convergence_measure:8.6f}")
        
        # 예제 2: Kiefer-Wolfowitz 알고리즘 (기울기 없는 최적화)
        print(f"\n예제 2: Kiefer-Wolfowitz 알고리즘")
        print("기울기를 직접 계산할 수 없는 함수의 최적화")
        
        # 목적함수: f(x) = (x-2)² + 0.5(x-2)⁴ + 노이즈
        def noisy_objective(x, noise_std=0.1):
            """노이즈가 있는 목적함수"""
            clean_value = (x - 2)**2 + 0.5 * (x - 2)**4
            return clean_value + np.random.normal(0, noise_std)
        
        x_optimal_kw = 2.0  # 최적점
        
        def kiefer_wolfowitz(x_init, n_iterations, step_sizes, difference_sizes):
            """Kiefer-Wolfowitz 알고리즘"""
            x = x_init
            trajectory = [x]
            
            for k in range(n_iterations):
                a_k = step_sizes[k] if k < len(step_sizes) else step_sizes[-1]
                c_k = difference_sizes[k] if k < len(difference_sizes) else difference_sizes[-1]
                
                # 유한차분으로 기울기 추정
                f_plus = noisy_objective(x + c_k)
                f_minus = noisy_objective(x - c_k)
                grad_estimate = (f_plus - f_minus) / (2 * c_k)
                
                # 매개변수 업데이트
                x = x - a_k * grad_estimate
                trajectory.append(x)
            
            return np.array(trajectory)
        
        # Kiefer-Wolfowitz 조건
        # a_k ↓ 0, c_k ↓ 0, ∑a_k = ∞, ∑a_k²/c_k² < ∞
        
        n_iter_kw = 1000
        x_init_kw = 0.0
        
        a_k = [1.0 / (k + 1)**0.6 for k in range(n_iter_kw)]  # 단계 크기
        c_k = [1.0 / (k + 1)**0.2 for k in range(n_iter_kw)]  # 차분 크기
        
        trajectory_kw = kiefer_wolfowitz(x_init_kw, n_iter_kw, a_k, c_k)
        final_kw = trajectory_kw[-1]
        error_kw = abs(final_kw - x_optimal_kw)
        
        print(f"초기값: {x_init_kw}")
        print(f"최적점: {x_optimal_kw}")
        print(f"최종값: {final_kw:.6f}")
        print(f"오차: {error_kw:.6f}")
        
        # 조건 확인
        sum_ak = sum(a_k)
        sum_ak_ck_ratio = sum(a**2 / c**2 for a, c in zip(a_k, c_k))
        
        print(f"∑a_k = {sum_ak:.2f} (발산해야 함)")
        print(f"∑a_k²/c_k² = {sum_ak_ck_ratio:.2f} (수렴해야 함)")
        
        # 예제 3: 다차원 확률적 근사
        print(f"\n예제 3: 다차원 확률적 근사")
        print("2차원 함수의 고정점 찾기")
        
        # h(x,y) = 0을 만족하는 (x,y) 찾기
        # h₁(x,y) = x² + y² - 1 = 0 (단위원)
        # h₂(x,y) = x - y = 0 (대각선)
        # 해: (1/√2, 1/√2), (-1/√2, -1/√2)
        
        def h_multivariate(xy):
            """2차원 벡터 함수"""
            x, y = xy
            h1 = x**2 + y**2 - 1
            h2 = x - y
            return np.array([h1, h2])
        
        def H_multivariate_stochastic(xy, noise_std=0.05):
            """확률적 관측"""
            return h_multivariate(xy) + np.random.normal(0, noise_std, 2)
        
        target_solution = np.array([1/np.sqrt(2), 1/np.sqrt(2)])
        
        def multivariate_robbins_monro(xy_init, n_iterations, learning_rates):
            """다변량 Robbins-Monro"""
            xy = xy_init.copy()
            trajectory = [xy.copy()]
            
            for k in range(n_iterations):
                alpha_k = learning_rates[k] if k < len(learning_rates) else learning_rates[-1]
                observation = H_multivariate_stochastic(xy)
                xy = xy - alpha_k * observation
                trajectory.append(xy.copy())
            
            return np.array(trajectory)
        
        xy_init = np.array([0.5, 0.8])
        learning_rates_mv = [0.1 / (k + 1)**0.7 for k in range(1000)]
        
        trajectory_mv = multivariate_robbins_monro(xy_init, 1000, learning_rates_mv)
        final_mv = trajectory_mv[-1]
        error_mv = np.linalg.norm(final_mv - target_solution)
        
        print(f"초기값: {xy_init}")
        print(f"목표해: {target_solution}")
        print(f"최종값: {final_mv}")
        print(f"오차: {error_mv:.6f}")
        
        # 해가 조건을 만족하는지 확인
        h_final = h_multivariate(final_mv)
        print(f"h(최종값) = {h_final} (0에 가까워야 함)")
        
        self.results['stochastic_approximation'] = {
            'robbins_monro': {
                'target_root': target_root,
                'results': rm_results
            },
            'kiefer_wolfowitz': {
                'trajectory': trajectory_kw,
                'final_value': final_kw,
                'error': error_kw,
                'condition_check': {
                    'sum_ak': sum_ak,
                    'sum_ak_ck_ratio': sum_ak_ck_ratio
                }
            },
            'multivariate': {
                'trajectory': trajectory_mv,
                'target_solution': target_solution,
                'final_value': final_mv,
                'error': error_mv
            }
        }
        
        return rm_results, trajectory_kw, trajectory_mv
    
    # 3. 마르코프 결정 과정 (MDP)
    def markov_decision_process(self):
        """마르코프 결정 과정과 동적 계획법"""
        print("\n3. 마르코프 결정 과정 (MDP)")
        print("-" * 40)
        
        # 간단한 그리드 월드 예제
        print("예제: 5x5 그리드 월드")
        
        # 상태: (행, 열) 좌표
        # 행동: 상(0), 하(1), 좌(2), 우(3)
        # 목표: 우하단 모서리 (4,4)에 도달
        # 장애물: (2,2), (3,2)
        
        grid_size = 5
        n_states = grid_size * grid_size
        n_actions = 4
        gamma = 0.9  # 할인율
        
        # 상태 인덱싱
        def state_to_index(row, col):
            return row * grid_size + col
        
        def index_to_state(index):
            return index // grid_size, index % grid_size
        
        # 보상 함수
        goal_state = (4, 4)
        obstacles = [(2, 2), (3, 2)]
        
        rewards = np.full(n_states, -0.1)  # 기본 보상 (이동 비용)
        rewards[state_to_index(*goal_state)] = 10  # 목표 보상
        for obstacle in obstacles:
            rewards[state_to_index(*obstacle)] = -5  # 장애물 패널티
        
        # 전이 확률 행렬 구성
        # P[s,a,s'] = 행동 a를 상태 s에서 취했을 때 s'로 전이할 확률
        
        P = np.zeros((n_states, n_actions, n_states))
        
        # 행동에 따른 이동
        actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 상, 하, 좌, 우
        
        for s in range(n_states):
            row, col = index_to_state(s)
            
            # 목표 상태나 장애물에서는 그 자리에 머물기
            if (row, col) == goal_state or (row, col) in obstacles:
                for a in range(n_actions):
                    P[s, a, s] = 1.0
                continue
            
            for a in range(n_actions):
                dr, dc = actions[a]
                new_row, new_col = row + dr, col + dc
                
                # 경계 확인
                if 0 <= new_row < grid_size and 0 <= new_col < grid_size:
                    new_s = state_to_index(new_row, new_col)
                    P[s, a, new_s] = 0.8  # 의도한 방향으로 80% 확률
                    
                    # 나머지 20%는 다른 방향으로 (노이즈)
                    for other_a in range(n_actions):
                        if other_a != a:
                            other_dr, other_dc = actions[other_a]
                            other_row, other_col = row + other_dr, col + other_dc
                            
                            if 0 <= other_row < grid_size and 0 <= other_col < grid_size:
                                other_s = state_to_index(other_row, other_col)
                                P[s, a, other_s] += 0.2 / 3  # 나머지 방향들에 균등분배
                            else:
                                P[s, a, s] += 0.2 / 3  # 벽에 부딪히면 제자리
                else:
                    P[s, a, s] = 1.0  # 벽에 부딪히면 제자리
        
        print(f"상태 수: {n_states}")
        print(f"행동 수: {n_actions}")
        print(f"할인율: {gamma}")
        print(f"목표 상태: {goal_state}")
        print(f"장애물: {obstacles}")
        
        # 가치 반복 (Value Iteration)
        def value_iteration(P, rewards, gamma, tolerance=1e-6, max_iterations=1000):
            """가치 반복 알고리즘"""
            V = np.zeros(n_states)
            
            for iteration in range(max_iterations):
                V_new = np.zeros(n_states)
                
                for s in range(n_states):
                    # Bellman 최적성 방정식
                    action_values = []
                    for a in range(n_actions):
                        value = np.sum(P[s, a, :] * (rewards + gamma * V))
                        action_values.append(value)
                    
                    V_new[s] = max(action_values)
                
                # 수렴 확인
                if np.max(np.abs(V_new - V)) < tolerance:
                    print(f"가치 반복 수렴: {iteration + 1} 반복")
                    break
                
                V = V_new
            
            return V
        
        # 최적 정책 추출
        def extract_policy(P, rewards, V, gamma):
            """가치함수로부터 최적 정책 추출"""
            policy = np.zeros(n_states, dtype=int)
            
            for s in range(n_states):
                action_values = []
                for a in range(n_actions):
                    value = np.sum(P[s, a, :] * (rewards + gamma * V))
                    action_values.append(value)
                
                policy[s] = np.argmax(action_values)
            
            return policy
        
        # 가치 반복 실행
        V_optimal = value_iteration(P, rewards, gamma)
        policy_optimal = extract_policy(P, rewards, V_optimal, gamma)
        
        # 결과 출력
        print(f"\n최적 가치함수 (처음 몇 개 상태):")
        for i in range(min(10, n_states)):
            row, col = index_to_state(i)
            print(f"상태 ({row},{col}): V* = {V_optimal[i]:.4f}")
        
        print(f"\n최적 정책 (그리드 형태):")
        action_symbols = ['↑', '↓', '←', '→']
        
        policy_grid = np.full((grid_size, grid_size), ' ', dtype=str)
        value_grid = np.zeros((grid_size, grid_size))
        
        for s in range(n_states):
            row, col = index_to_state(s)
            value_grid[row, col] = V_optimal[s]
            
            if (row, col) == goal_state:
                policy_grid[row, col] = 'G'
            elif (row, col) in obstacles:
                policy_grid[row, col] = 'X'
            else:
                policy_grid[row, col] = action_symbols[policy_optimal[s]]
        
        print("정책 (G:목표, X:장애물):")
        for row in range(grid_size):
            print('  '.join(policy_grid[row]))
        
        print(f"\n가치함수 (소수점 1자리):")
        for row in range(grid_size):
            print('  '.join(f'{value_grid[row, col]:5.1f}' for col in range(grid_size)))
        
        # 정책 반복 (Policy Iteration) 비교
        def policy_evaluation(policy, P, rewards, gamma, tolerance=1e-6):
            """주어진 정책의 가치함수 계산"""
            V = np.zeros(n_states)
            
            for _ in range(1000):  # 최대 반복 수
                V_new = np.zeros(n_states)
                
                for s in range(n_states):
                    a = policy[s]
                    V_new[s] = np.sum(P[s, a, :] * (rewards + gamma * V))
                
                if np.max(np.abs(V_new - V)) < tolerance:
                    break
                
                V = V_new
            
            return V
        
        def policy_iteration(P, rewards, gamma, max_iterations=100):
            """정책 반복 알고리즘"""
            # 초기 정책 (무작위)
            policy = np.random.randint(0, n_actions, n_states)
            
            for iteration in range(max_iterations):
                # 정책 평가
                V = policy_evaluation(policy, P, rewards, gamma)
                
                # 정책 개선
                new_policy = extract_policy(P, rewards, V, gamma)
                
                # 수렴 확인
                if np.array_equal(policy, new_policy):
                    print(f"정책 반복 수렴: {iteration + 1} 반복")
                    break
                
                policy = new_policy
            
            return policy, V
        
        policy_pi, V_pi = policy_iteration(P, rewards, gamma)
        
        # 가치 반복과 정책 반복 결과 비교
        print(f"\n알고리즘 비교:")
        print(f"가치 반복 - 목표 상태 가치: {V_optimal[state_to_index(*goal_state)]:.4f}")
        print(f"정책 반복 - 목표 상태 가치: {V_pi[state_to_index(*goal_state)]:.4f}")
        print(f"가치함수 차이 (L∞ 노름): {np.max(np.abs(V_optimal - V_pi)):.8f}")
        print(f"정책 차이: {np.sum(policy_optimal != policy_pi)} / {n_states} 상태")
        
        # Q-Learning 시뮬레이션
        print(f"\nQ-Learning 시뮬레이션:")
        
        def q_learning(P, rewards, gamma, learning_rate=0.1, epsilon=0.1, n_episodes=1000):
            """Q-Learning 알고리즘"""
            Q = np.zeros((n_states, n_actions))
            
            episode_rewards = []
            
            for episode in range(n_episodes):
                state = 0  # 시작 상태 (0,0)
                total_reward = 0
                steps = 0
                max_steps = 100
                
                while state != state_to_index(*goal_state) and steps < max_steps:
                    # ε-greedy 행동 선택
                    if np.random.random() < epsilon:
                        action = np.random.randint(n_actions)
                    else:
                        action = np.argmax(Q[state])
                    
                    # 다음 상태 샘플링
                    next_state = np.random.choice(n_states, p=P[state, action])
                    reward = rewards[next_state]
                    
                    # Q값 업데이트
                    best_next_q = np.max(Q[next_state])
                    Q[state, action] += learning_rate * (
                        reward + gamma * best_next_q - Q[state, action]
                    )
                    
                    state = next_state
                    total_reward += reward
                    steps += 1
                
                episode_rewards.append(total_reward)
            
            return Q, episode_rewards
        
        Q_learned, episode_rewards = q_learning(P, rewards, gamma)
        
        # Q-Learning으로 학습된 정책
        policy_q = np.argmax(Q_learned, axis=1)
        
        print(f"Q-Learning 완료")
        print(f"평균 에피소드 보상 (마지막 100개): {np.mean(episode_rewards[-100:]):.2f}")
        print(f"Q-Learning 정책과 최적 정책 차이: {np.sum(policy_q != policy_optimal)} / {n_states}")
        
        self.results['mdp'] = {
            'grid_setup': {
                'size': grid_size,
                'goal_state': goal_state,
                'obstacles': obstacles,
                'gamma': gamma
            },
            'value_iteration': {
                'optimal_values': V_optimal,
                'optimal_policy': policy_optimal
            },
            'policy_iteration': {
                'policy': policy_pi,
                'values': V_pi
            },
            'q_learning': {
                'Q_table': Q_learned,
                'policy': policy_q,
                'episode_rewards': episode_rewards
            },
            'comparison': {
                'value_difference': np.max(np.abs(V_optimal - V_pi)),
                'policy_difference_vi_pi': np.sum(policy_optimal != policy_pi),
                'policy_difference_vi_q': np.sum(policy_optimal != policy_q)
            }
        }
        
        return V_optimal, policy_optimal, episode_rewards
    
    # 4. 포트폴리오 최적화
    def portfolio_optimization(self):
        """확률적 포트폴리오 최적화"""
        print("\n4. 포트폴리오 최적화")
        print("-" * 40)
        
        # 데이터 설정
        np.random.seed(42)
        n_assets = 5
        n_periods = 252  # 1년
        
        # 자산별 평균 수익률과 공분산 행렬 생성
        annual_returns = np.array([0.08, 0.12, 0.15, 0.10, 0.06])  # 연간 기댓값
        daily_returns = annual_returns / 252
        
        # 상관관계 행렬
        correlation_matrix = np.array([
            [1.0, 0.3, 0.2, 0.4, 0.1],
            [0.3, 1.0, 0.5, 0.2, 0.3],
            [0.2, 0.5, 1.0, 0.3, 0.2],
            [0.4, 0.2, 0.3, 1.0, 0.4],
            [0.1, 0.3, 0.2, 0.4, 1.0]
        ])
        
        # 변동성 (연간)
        annual_volatilities = np.array([0.15, 0.25, 0.30, 0.20, 0.10])
        daily_volatilities = annual_volatilities / np.sqrt(252)
        
        # 공분산 행렬
        cov_matrix = np.outer(daily_volatilities, daily_volatilities) * correlation_matrix
        
        print(f"자산 수: {n_assets}")
        print(f"연간 기댓 수익률: {annual_returns}")
        print(f"연간 변동성: {annual_volatilities}")
        
        # 1. 평균-분산 최적화 (Markowitz)
        print(f"\n1. 평균-분산 최적화 (Markowitz)")
        
        def markowitz_optimization(mu, Sigma, target_return=None, risk_aversion=None):
            """Markowitz 포트폴리오 최적화"""
            n = len(mu)
            
            if target_return is not None:
                # 목표 수익률이 주어진 경우
                # min (1/2) w^T Σ w
                # s.t. μ^T w = target_return, 1^T w = 1
                
                from scipy.optimize import minimize
                
                def objective(w):
                    return 0.5 * w.T @ Sigma @ w
                
                constraints = [
                    {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},  # 예산 제약
                    {'type': 'eq', 'fun': lambda w: mu.T @ w - target_return}  # 수익률 제약
                ]
                
                result = minimize(objective, np.ones(n)/n, constraints=constraints)
                return result.x, objective(result.x)
            
            elif risk_aversion is not None:
                # 위험 회피 계수가 주어진 경우
                # max μ^T w - (λ/2) w^T Σ w
                # s.t. 1^T w = 1
                
                def objective(w):
                    return -(mu.T @ w - 0.5 * risk_aversion * w.T @ Sigma @ w)
                
                constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
                
                result = minimize(objective, np.ones(n)/n, constraints=constraints)
                return result.x, -objective(result.x)
        
        # 효율적 프론티어 계산
        target_returns = np.linspace(0.05, 0.20, 10)
        efficient_frontier = []
        
        for target_ret in target_returns:
            try:
                weights, risk = markowitz_optimization(annual_returns, cov_matrix * 252, target_ret)
                if weights is not None:
                    portfolio_return = annual_returns.T @ weights
                    portfolio_risk = np.sqrt(weights.T @ (cov_matrix * 252) @ weights)
                    efficient_frontier.append((portfolio_return, portfolio_risk, weights))
            except:
                continue
        
        print(f"효율적 프론티어 계산 완료: {len(efficient_frontier)}개 포트폴리오")
        
        if efficient_frontier:
            print("목표수익률   위험    가중치")
            print("-" * 50)
            for ret, risk, weights in efficient_frontier[:5]:
                weights_str = ' '.join(f'{w:.2f}' for w in weights)
                print(f"{ret:8.2%}   {risk:6.2%}   [{weights_str}]")
        
        # 최소 분산 포트폴리오
        min_var_weights, min_var_risk = markowitz_optimization(
            annual_returns, cov_matrix * 252, target_return=annual_returns.min()
        )
        min_var_return = annual_returns.T @ min_var_weights
        min_var_volatility = np.sqrt(min_var_weights.T @ (cov_matrix * 252) @ min_var_weights)
        
        print(f"\n최소 분산 포트폴리오:")
        print(f"  가중치: {min_var_weights}")
        print(f"  기댓 수익률: {min_var_return:.2%}")
        print(f"  변동성: {min_var_volatility:.2%}")
        
        # 2. 동적 포트폴리오 최적화 (간단한 예제)
        print(f"\n2. 동적 포트폴리오 최적화")
        print("다기간 평균 회귀 전략")
        
        def generate_price_paths(n_paths, n_periods, S0, mu, sigma, dt=1/252):
            """기하 브라운 운동으로 주가 경로 생성"""
            paths = np.zeros((n_paths, n_periods + 1, n_assets))
            paths[:, 0, :] = S0
            
            for t in range(n_periods):
                dW = np.random.multivariate_normal(np.zeros(n_assets), 
                                                 cov_matrix * dt, n_paths)
                paths[:, t+1, :] = paths[:, t, :] * (1 + mu * dt + dW)
            
            return paths
        
        # 시뮬레이션 매개변수
        n_paths = 1000
        S0 = np.ones(n_assets) * 100  # 초기 가격
        
        # 가격 경로 생성
        price_paths = generate_price_paths(n_paths, n_periods, S0, daily_returns, daily_volatilities)
        
        # 간단한 동적 전략: 모멘텀 + 평균 회귀
        def dynamic_strategy(prices, lookback=20):
            """동적 포트폴리오 전략"""
            n_periods = prices.shape[0] - 1
            weights = np.zeros((n_periods, n_assets))
            
            for t in range(lookback, n_periods):
                # 과거 수익률 계산
                recent_returns = np.diff(np.log(prices[t-lookback:t+1]), axis=0)
                
                if len(recent_returns) > 1:
                    # 모멘텀 신호 (과거 평균 수익률)
                    momentum = np.mean(recent_returns, axis=0)
                    
                    # 평균 회귀 신호 (가격의 평균으로부터의 편차)
                    mean_price = np.mean(prices[t-lookback:t+1], axis=0)
                    mean_reversion = (mean_price - prices[t]) / mean_price
                    
                    # 결합 신호
                    signal = 0.3 * momentum + 0.7 * mean_reversion
                    
                    # 가중치 정규화
                    signal_positive = np.maximum(signal, 0)
                    if np.sum(signal_positive) > 0:
                        weights[t] = signal_positive / np.sum(signal_positive)
                    else:
                        weights[t] = np.ones(n_assets) / n_assets
                else:
                    weights[t] = np.ones(n_assets) / n_assets
            
            return weights
        
        # 동적 전략 성과 평가
        dynamic_returns = []
        buy_hold_returns = []
        
        for path_idx in range(min(100, n_paths)):  # 처음 100개 경로만 평가
            prices = price_paths[path_idx]
            weights = dynamic_strategy(prices)
            
            # 동적 전략 수익률
            portfolio_values = [100]  # 초기 가치
            
            for t in range(1, n_periods):
                if t < len(weights):
                    # 자산별 수익률
                    asset_returns = (prices[t] - prices[t-1]) / prices[t-1]
                    # 포트폴리오 수익률
                    portfolio_return = np.sum(weights[t-1] * asset_returns)
                    portfolio_values.append(portfolio_values[-1] * (1 + portfolio_return))
            
            dynamic_final = portfolio_values[-1]
            dynamic_returns.append(dynamic_final / 100 - 1)  # 총 수익률
            
            # 동일가중 매수 보유 전략
            equal_weights = np.ones(n_assets) / n_assets
            buy_hold_final = np.sum(equal_weights * prices[-1] / prices[0])
            buy_hold_returns.append(buy_hold_final - 1)
        
        # 성과 비교
        dynamic_mean = np.mean(dynamic_returns)
        dynamic_std = np.std(dynamic_returns)
        buy_hold_mean = np.mean(buy_hold_returns)
        buy_hold_std = np.std(buy_hold_returns)
        
        print(f"전략 성과 비교 ({len(dynamic_returns)}개 경로):")
        print(f"동적 전략:    평균 = {dynamic_mean:7.2%}, 변동성 = {dynamic_std:6.2%}")
        print(f"매수보유:    평균 = {buy_hold_mean:7.2%}, 변동성 = {buy_hold_std:6.2%}")
        
        # 샤프 비율 (무위험 이자율 = 2%)
        risk_free_rate = 0.02
        dynamic_sharpe = (dynamic_mean - risk_free_rate) / dynamic_std if dynamic_std > 0 else 0
        buy_hold_sharpe = (buy_hold_mean - risk_free_rate) / buy_hold_std if buy_hold_std > 0 else 0
        
        print(f"샤프 비율:")
        print(f"동적 전략: {dynamic_sharpe:.3f}")
        print(f"매수보유: {buy_hold_sharpe:.3f}")
        
        # 3. Kelly 기준 포트폴리오
        print(f"\n3. Kelly 기준 포트폴리오")
        print("로그 효용 최대화")
        
        # Kelly 공식: f* = Σ^(-1) μ (단순화된 버전)
        try:
            kelly_weights = np.linalg.solve(cov_matrix * 252, annual_returns)
            
            # 레버리지 제한 (가중치 합이 1이 되도록 정규화)
            kelly_weights = kelly_weights / np.sum(np.abs(kelly_weights))
            
            kelly_return = annual_returns.T @ kelly_weights
            kelly_risk = np.sqrt(kelly_weights.T @ (cov_matrix * 252) @ kelly_weights)
            
            print(f"Kelly 가중치: {kelly_weights}")
            print(f"Kelly 기댓 수익률: {kelly_return:.2%}")
            print(f"Kelly 변동성: {kelly_risk:.2%}")
            
            # Kelly vs Markowitz 비교
            print(f"\nKelly vs 최소분산 비교:")
            print(f"  Kelly 수익률/위험: {kelly_return/kelly_risk:.3f}")
            print(f"  최소분산 수익률/위험: {min_var_return/min_var_volatility:.3f}")
            
        except np.linalg.LinAlgError:
            print("Kelly 가중치 계산 실패 (특이행렬)")
            kelly_weights = None
        
        self.results['portfolio_optimization'] = {
            'asset_data': {
                'returns': annual_returns,
                'volatilities': annual_volatilities,
                'correlation_matrix': correlation_matrix,
                'covariance_matrix': cov_matrix * 252
            },
            'efficient_frontier': efficient_frontier,
            'min_variance_portfolio': {
                'weights': min_var_weights,
                'return': min_var_return,
                'risk': min_var_volatility
            },
            'dynamic_strategy': {
                'dynamic_returns': dynamic_returns,
                'buy_hold_returns': buy_hold_returns,
                'performance': {
                    'dynamic_mean': dynamic_mean,
                    'dynamic_sharpe': dynamic_sharpe,
                    'buy_hold_mean': buy_hold_mean,
                    'buy_hold_sharpe': buy_hold_sharpe
                }
            },
            'kelly_criterion': {
                'weights': kelly_weights,
                'return': kelly_return if 'kelly_return' in locals() else None,
                'risk': kelly_risk if 'kelly_risk' in locals() else None
            }
        }
        
        return efficient_frontier, dynamic_returns, buy_hold_returns


def demonstrate_stochastic_optimization():
    """확률적 최적화 데모 실행"""
    print("Day 95: 확률적 최적화 분석 시작...")
    
    so = StochasticOptimization()
    
    # 1. SGD 변형들
    trajectories, convergence = so.stochastic_gradient_descent_variants()
    
    # 2. 확률적 근사
    rm_results, kw_trajectory, mv_trajectory = so.stochastic_approximation_algorithms()
    
    # 3. MDP
    V_optimal, policy_optimal, q_rewards = so.markov_decision_process()
    
    # 4. 포트폴리오 최적화
    efficient_frontier, dynamic_rets, buyhold_rets = so.portfolio_optimization()
    
    return so


def create_stochastic_optimization_visualizations():
    """확률적 최적화 시각화"""
    so = demonstrate_stochastic_optimization()
    
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    fig.suptitle('Day 95: 확률적 최적화', fontsize=16, fontweight='bold')
    
    # 1. SGD 변형들의 수렴 경로
    if 'sgd_variants' in so.results:
        trajectories = so.results['sgd_variants']['trajectories']
        optimal_point = so.results['sgd_variants']['problem_setup']['optimal_point']
        
        # 2차원으로 투영해서 시각화 (처음 2개 차원)
        for name, trajectory in trajectories.items():
            if len(trajectory.shape) > 1 and trajectory.shape[1] >= 2:
                axes[0,0].plot(trajectory[:, 0], trajectory[:, 1], alpha=0.7, label=name, linewidth=1)
        
        axes[0,0].scatter(optimal_point[0], optimal_point[1], color='red', s=100, marker='*', label='최적점')
        axes[0,0].set_xlabel('x₁')
        axes[0,0].set_ylabel('x₂')
        axes[0,0].set_title('SGD 변형들의 수렴 경로')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
    
    # 2. SGD 알고리즘별 최종 거리
    if 'sgd_variants' in so.results:
        convergence_data = so.results['sgd_variants']['convergence_analysis']
        
        algorithms = list(convergence_data.keys())
        final_distances = [convergence_data[alg]['final_distance'] for alg in algorithms]
        
        axes[0,1].bar(algorithms, final_distances, alpha=0.7)
        axes[0,1].set_ylabel('최적점까지의 거리')
        axes[0,1].set_title('SGD 변형들의 최종 성능')
        axes[0,1].tick_params(axis='x', rotation=45)
        axes[0,1].grid(True, alpha=0.3)
    
    # 3. 학습률에 따른 성능
    if 'sgd_variants' in so.results:
        lr_data = so.results['sgd_variants']['learning_rate_analysis']
        
        learning_rates = list(lr_data.keys())
        sgd_distances = [lr_data[lr]['sgd_final_distance'] for lr in learning_rates]
        adam_distances = [lr_data[lr]['adam_final_distance'] for lr in learning_rates]
        
        axes[0,2].semilogx(learning_rates, sgd_distances, 'bo-', label='SGD', linewidth=2)
        axes[0,2].semilogx(learning_rates, adam_distances, 'rs-', label='Adam', linewidth=2)
        axes[0,2].set_xlabel('학습률')
        axes[0,2].set_ylabel('최종 거리')
        axes[0,2].set_title('학습률 민감도')
        axes[0,2].legend()
        axes[0,2].grid(True, alpha=0.3)
    
    # 4. 배치 크기 효과
    if 'sgd_variants' in so.results:
        batch_data = so.results['sgd_variants']['batch_analysis']
        
        batch_sizes = list(batch_data.keys())
        final_distances = [batch_data[bs]['final_distance'] for bs in batch_sizes]
        variances = [batch_data[bs]['variance'] for bs in batch_sizes]
        
        ax_batch = axes[0,3]
        ax_var = ax_batch.twinx()
        
        line1 = ax_batch.plot(batch_sizes, final_distances, 'bo-', linewidth=2, label='최종 거리')
        line2 = ax_var.plot(batch_sizes, variances, 'rs-', linewidth=2, label='분산')
        
        ax_batch.set_xlabel('배치 크기')
        ax_batch.set_ylabel('최종 거리', color='blue')
        ax_var.set_ylabel('분산', color='red')
        ax_batch.set_title('배치 크기 효과')
        
        # 범례 결합
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax_batch.legend(lines, labels, loc='upper right')
        ax_batch.grid(True, alpha=0.3)
    
    # 5. Robbins-Monro 수렴
    if 'stochastic_approximation' in so.results:
        rm_data = so.results['stochastic_approximation']['robbins_monro']['results']
        
        for schedule_name, data in rm_data.items():
            trajectory = data['trajectory']
            if len(trajectory) > 0:
                axes[1,0].plot(trajectory, alpha=0.7, label=schedule_name, linewidth=1)
        
        target_root = so.results['stochastic_approximation']['robbins_monro']['target_root']
        axes[1,0].axhline(target_root, color='red', linestyle='--', linewidth=2, label='목표값')
        axes[1,0].set_xlabel('반복 횟수')
        axes[1,0].set_ylabel('x값')
        axes[1,0].set_title('Robbins-Monro 수렴')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
    
    # 6. Kiefer-Wolfowitz 궤적
    if 'stochastic_approximation' in so.results:
        kw_trajectory = so.results['stochastic_approximation']['kiefer_wolfowitz']['trajectory']
        
        axes[1,1].plot(kw_trajectory, 'b-', alpha=0.7, linewidth=1)
        axes[1,1].axhline(2.0, color='red', linestyle='--', linewidth=2, label='최적점')
        axes[1,1].set_xlabel('반복 횟수')
        axes[1,1].set_ylabel('x값')
        axes[1,1].set_title('Kiefer-Wolfowitz 수렴')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
    
    # 7. 다변량 확률적 근사
    if 'stochastic_approximation' in so.results:
        mv_trajectory = so.results['stochastic_approximation']['multivariate']['trajectory']
        target_solution = so.results['stochastic_approximation']['multivariate']['target_solution']
        
        if len(mv_trajectory) > 0:
            axes[1,2].plot(mv_trajectory[:, 0], mv_trajectory[:, 1], 'b-', alpha=0.7, linewidth=1)
            axes[1,2].scatter(target_solution[0], target_solution[1], color='red', s=100, marker='*', label='목표해')
            axes[1,2].scatter(mv_trajectory[0, 0], mv_trajectory[0, 1], color='green', s=50, marker='o', label='시작점')
            axes[1,2].set_xlabel('x')
            axes[1,2].set_ylabel('y')
            axes[1,2].set_title('다변량 확률적 근사')
            axes[1,2].legend()
            axes[1,2].grid(True, alpha=0.3)
            axes[1,2].set_aspect('equal')
    
    # 8. MDP 가치함수 (히트맵)
    if 'mdp' in so.results:
        V_optimal = so.results['mdp']['value_iteration']['optimal_values']
        grid_size = so.results['mdp']['grid_setup']['size']
        
        # 가치함수를 그리드로 재구성
        value_grid = V_optimal.reshape(grid_size, grid_size)
        
        im = axes[1,3].imshow(value_grid, cmap='viridis', origin='upper')
        axes[1,3].set_title('MDP 최적 가치함수')
        axes[1,3].set_xlabel('열')
        axes[1,3].set_ylabel('행')
        
        # 목표와 장애물 표시
        goal_state = so.results['mdp']['grid_setup']['goal_state']
        obstacles = so.results['mdp']['grid_setup']['obstacles']
        
        axes[1,3].scatter(goal_state[1], goal_state[0], color='red', s=100, marker='*', label='목표')
        for obs in obstacles:
            axes[1,3].scatter(obs[1], obs[0], color='white', s=100, marker='x', label='장애물')
        
        plt.colorbar(im, ax=axes[1,3])
    
    # 9. Q-Learning 학습 곡선
    if 'mdp' in so.results:
        episode_rewards = so.results['mdp']['q_learning']['episode_rewards']
        
        # 이동 평균으로 평활화
        window_size = 50
        if len(episode_rewards) >= window_size:
            smoothed_rewards = []
            for i in range(len(episode_rewards)):
                start_idx = max(0, i - window_size + 1)
                smoothed_rewards.append(np.mean(episode_rewards[start_idx:i+1]))
            
            axes[2,0].plot(episode_rewards, alpha=0.3, color='lightblue', label='에피소드 보상')
            axes[2,0].plot(smoothed_rewards, color='blue', linewidth=2, label=f'{window_size}-에피소드 평균')
        else:
            axes[2,0].plot(episode_rewards, 'b-', alpha=0.7)
        
        axes[2,0].set_xlabel('에피소드')
        axes[2,0].set_ylabel('총 보상')
        axes[2,0].set_title('Q-Learning 학습 곡선')
        axes[2,0].legend()
        axes[2,0].grid(True, alpha=0.3)
    
    # 10. 효율적 프론티어
    if 'portfolio_optimization' in so.results:
        efficient_frontier = so.results['portfolio_optimization']['efficient_frontier']
        
        if efficient_frontier:
            returns = [ef[0] for ef in efficient_frontier]
            risks = [ef[1] for ef in efficient_frontier]
            
            axes[2,1].plot(risks, returns, 'bo-', linewidth=2, markersize=6, label='효율적 프론티어')
            
            # 최소 분산 포트폴리오
            min_var_data = so.results['portfolio_optimization']['min_variance_portfolio']
            axes[2,1].scatter(min_var_data['risk'], min_var_data['return'], 
                             color='red', s=100, marker='*', label='최소분산')
            
            axes[2,1].set_xlabel('위험 (변동성)')
            axes[2,1].set_ylabel('기댓 수익률')
            axes[2,1].set_title('효율적 프론티어')
            axes[2,1].legend()
            axes[2,1].grid(True, alpha=0.3)
    
    # 11. 동적 전략 vs 매수보유 성과
    if 'portfolio_optimization' in so.results:
        dynamic_data = so.results['portfolio_optimization']['dynamic_strategy']
        dynamic_returns = dynamic_data['dynamic_returns']
        buy_hold_returns = dynamic_data['buy_hold_returns']
        
        axes[2,2].hist(dynamic_returns, bins=20, alpha=0.5, label='동적 전략', color='blue')
        axes[2,2].hist(buy_hold_returns, bins=20, alpha=0.5, label='매수보유', color='red')
        
        # 평균값 표시
        axes[2,2].axvline(np.mean(dynamic_returns), color='blue', linestyle='--', 
                         linewidth=2, label='동적 평균')
        axes[2,2].axvline(np.mean(buy_hold_returns), color='red', linestyle='--', 
                         linewidth=2, label='매수보유 평균')
        
        axes[2,2].set_xlabel('총 수익률')
        axes[2,2].set_ylabel('빈도')
        axes[2,2].set_title('포트폴리오 전략 성과 비교')
        axes[2,2].legend()
        axes[2,2].grid(True, alpha=0.3)
    
    # 12. 샤프 비율 비교
    if 'portfolio_optimization' in so.results:
        perf_data = so.results['portfolio_optimization']['dynamic_strategy']['performance']
        
        strategies = ['동적 전략', '매수보유']
        sharpe_ratios = [perf_data['dynamic_sharpe'], perf_data['buy_hold_sharpe']]
        
        colors = ['blue', 'red']
        bars = axes[2,3].bar(strategies, sharpe_ratios, color=colors, alpha=0.7)
        
        axes[2,3].set_ylabel('샤프 비율')
        axes[2,3].set_title('포트폴리오 전략 샤프 비율')
        axes[2,3].grid(True, alpha=0.3)
        
        # 값 표시
        for bar, ratio in zip(bars, sharpe_ratios):
            height = bar.get_height()
            axes[2,3].text(bar.get_x() + bar.get_width()/2., height,
                          f'{ratio:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    return so


if __name__ == "__main__":
    # 데모 실행
    demonstrate_stochastic_optimization()
    
    # 종합 시각화
    create_stochastic_optimization_visualizations()