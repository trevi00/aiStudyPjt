"""
Week 14: Model-Free Reinforcement Learning
==========================================

이번 주차에서는 Model-Free 강화학습 알고리즘을 학습합니다.
- Temporal Difference (TD) Learning
- Q-Learning 알고리즘
- SARSA (State-Action-Reward-State-Action) 알고리즘
- Expected SARSA
- Exploration vs Exploitation (ε-greedy, UCB)
- Function Approximation 기초
- 실전 택시 문제 해결
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Callable, Any
from collections import defaultdict, deque
import random
from enum import Enum
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# 재현성을 위한 시드 설정
np.random.seed(42)
random.seed(42)

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'NanumGothic']
plt.rcParams['axes.unicode_minus'] = False

print("Week 14: Model-Free Reinforcement Learning")
print("=" * 50)

# =====================================================
# 1. Temporal Difference Learning 기초
# =====================================================

class TDLearning:
    """Temporal Difference Learning 기본 구현"""
    
    def __init__(self, states: List, alpha: float = 0.1, gamma: float = 0.9):
        """
        Args:
            states: 상태 공간
            alpha: 학습률
            gamma: 할인 인자
        """
        self.states = states
        self.alpha = alpha
        self.gamma = gamma
        self.V = {state: 0.0 for state in states}
        
    def td_update(self, state, reward: float, next_state, done: bool = False):
        """TD(0) 업데이트"""
        if done:
            td_target = reward
        else:
            td_target = reward + self.gamma * self.V[next_state]
        
        td_error = td_target - self.V[state]
        self.V[state] += self.alpha * td_error
        
        return td_error
    
    def get_value(self, state) -> float:
        """상태 가치 반환"""
        return self.V.get(state, 0.0)

print("\n1. Temporal Difference Learning 기초")
print("-" * 40)

# TD Learning 예시 (간단한 체인 환경)
chain_states = ['S1', 'S2', 'S3', 'S4', 'Terminal']
td_learner = TDLearning(chain_states, alpha=0.1, gamma=0.9)

# 간단한 에피소드 시뮬레이션
episode = [
    ('S1', 0, 'S2'),
    ('S2', 0, 'S3'),
    ('S3', 1, 'S4'),
    ('S4', 5, 'Terminal')
]

print("TD Learning 업데이트 과정:")
for i, (state, reward, next_state) in enumerate(episode):
    done = (next_state == 'Terminal')
    td_error = td_learner.td_update(state, reward, next_state, done)
    print(f"Step {i+1}: {state} -> {next_state}, TD Error: {td_error:.3f}, V({state}): {td_learner.get_value(state):.3f}")

# =====================================================
# 2. Q-Learning 구현
# =====================================================

class QLearning:
    """Q-Learning 알고리즘 구현"""
    
    def __init__(self, states: List, actions: List, alpha: float = 0.1, 
                 gamma: float = 0.9, epsilon: float = 0.1):
        """
        Args:
            states: 상태 공간
            actions: 행동 공간
            alpha: 학습률
            gamma: 할인 인자
            epsilon: 탐험 확률
        """
        self.states = states
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        
        # Q-table 초기화
        self.Q = defaultdict(lambda: defaultdict(float))
        
        # 학습 통계
        self.episode_rewards = []
        self.td_errors = []
        
    def select_action(self, state, training: bool = True):
        """ε-greedy 행동 선택"""
        if training and random.random() < self.epsilon:
            # 탐험: 랜덤 행동
            return random.choice(self.actions)
        else:
            # 활용: 최고 Q값 행동
            q_values = {action: self.Q[state][action] for action in self.actions}
            return max(q_values, key=q_values.get)
    
    def update(self, state, action, reward: float, next_state, done: bool = False):
        """Q-Learning 업데이트"""
        if done:
            td_target = reward
        else:
            # 다음 상태에서 최대 Q값
            max_q_next = max([self.Q[next_state][a] for a in self.actions])
            td_target = reward + self.gamma * max_q_next
        
        # TD error 계산
        current_q = self.Q[state][action]
        td_error = td_target - current_q
        
        # Q값 업데이트
        self.Q[state][action] += self.alpha * td_error
        
        self.td_errors.append(abs(td_error))
        return td_error
    
    def get_q_value(self, state, action) -> float:
        """Q값 반환"""
        return self.Q[state][action]
    
    def get_policy(self) -> Dict:
        """현재 Q-table로부터 정책 추출"""
        policy = {}
        for state in self.states:
            if state in self.Q:
                best_action = max(self.actions, key=lambda a: self.Q[state][a])
                policy[state] = best_action
        return policy
    
    def decay_epsilon(self, decay_rate: float = 0.995, min_epsilon: float = 0.01):
        """ε 감소"""
        self.epsilon = max(min_epsilon, self.epsilon * decay_rate)

print("\n2. Q-Learning 구현")
print("-" * 20)

# Q-Learning 객체 생성
q_learner = QLearning(states=[], actions=['UP', 'DOWN', 'LEFT', 'RIGHT'])
print(f"Q-Learning 초기화 완료")
print(f"학습률: {q_learner.alpha}")
print(f"할인 인자: {q_learner.gamma}")
print(f"탐험 확률: {q_learner.epsilon}")

# =====================================================
# 3. SARSA 구현
# =====================================================

class SARSA:
    """SARSA 알고리즘 구현"""
    
    def __init__(self, states: List, actions: List, alpha: float = 0.1, 
                 gamma: float = 0.9, epsilon: float = 0.1):
        """
        Args:
            states: 상태 공간
            actions: 행동 공간
            alpha: 학습률
            gamma: 할인 인자
            epsilon: 탐험 확률
        """
        self.states = states
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        
        # Q-table 초기화
        self.Q = defaultdict(lambda: defaultdict(float))
        
        # 학습 통계
        self.episode_rewards = []
        self.td_errors = []
        
    def select_action(self, state, training: bool = True):
        """ε-greedy 행동 선택"""
        if training and random.random() < self.epsilon:
            return random.choice(self.actions)
        else:
            q_values = {action: self.Q[state][action] for action in self.actions}
            return max(q_values, key=q_values.get)
    
    def update(self, state, action, reward: float, next_state, next_action, done: bool = False):
        """SARSA 업데이트"""
        if done:
            td_target = reward
        else:
            # 다음 상태-행동에서 Q값 (실제로 선택된 행동)
            td_target = reward + self.gamma * self.Q[next_state][next_action]
        
        # TD error 계산
        current_q = self.Q[state][action]
        td_error = td_target - current_q
        
        # Q값 업데이트
        self.Q[state][action] += self.alpha * td_error
        
        self.td_errors.append(abs(td_error))
        return td_error
    
    def get_q_value(self, state, action) -> float:
        """Q값 반환"""
        return self.Q[state][action]
    
    def get_policy(self) -> Dict:
        """현재 Q-table로부터 정책 추출"""
        policy = {}
        for state in self.states:
            if state in self.Q:
                best_action = max(self.actions, key=lambda a: self.Q[state][a])
                policy[state] = best_action
        return policy
    
    def decay_epsilon(self, decay_rate: float = 0.995, min_epsilon: float = 0.01):
        """ε 감소"""
        self.epsilon = max(min_epsilon, self.epsilon * decay_rate)

print("\n3. SARSA 구현")
print("-" * 15)

# SARSA 객체 생성
sarsa_learner = SARSA(states=[], actions=['UP', 'DOWN', 'LEFT', 'RIGHT'])
print(f"SARSA 초기화 완료")
print(f"Q-Learning과 SARSA의 차이:")
print("  Q-Learning: Off-policy (최대 Q값 사용)")
print("  SARSA: On-policy (실제 선택된 행동의 Q값 사용)")

# =====================================================
# 4. Expected SARSA 구현
# =====================================================

class ExpectedSARSA:
    """Expected SARSA 알고리즘 구현"""
    
    def __init__(self, states: List, actions: List, alpha: float = 0.1, 
                 gamma: float = 0.9, epsilon: float = 0.1):
        self.states = states
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        
        self.Q = defaultdict(lambda: defaultdict(float))
        self.episode_rewards = []
        self.td_errors = []
        
    def select_action(self, state, training: bool = True):
        """ε-greedy 행동 선택"""
        if training and random.random() < self.epsilon:
            return random.choice(self.actions)
        else:
            q_values = {action: self.Q[state][action] for action in self.actions}
            return max(q_values, key=q_values.get)
    
    def update(self, state, action, reward: float, next_state, done: bool = False):
        """Expected SARSA 업데이트"""
        if done:
            td_target = reward
        else:
            # 다음 상태에서 정책에 따른 기댓값 계산
            next_q_values = [self.Q[next_state][a] for a in self.actions]
            max_q = max(next_q_values)
            
            # ε-greedy 정책의 기댓값
            expected_q = 0.0
            for i, q_val in enumerate(next_q_values):
                if q_val == max_q:
                    prob = 1 - self.epsilon + self.epsilon / len(self.actions)
                else:
                    prob = self.epsilon / len(self.actions)
                expected_q += prob * q_val
            
            td_target = reward + self.gamma * expected_q
        
        # TD error 계산 및 업데이트
        current_q = self.Q[state][action]
        td_error = td_target - current_q
        self.Q[state][action] += self.alpha * td_error
        
        self.td_errors.append(abs(td_error))
        return td_error
    
    def get_policy(self) -> Dict:
        """정책 추출"""
        policy = {}
        for state in self.states:
            if state in self.Q:
                best_action = max(self.actions, key=lambda a: self.Q[state][a])
                policy[state] = best_action
        return policy

print("\n4. Expected SARSA 구현")
print("-" * 25)

expected_sarsa = ExpectedSARSA(states=[], actions=['UP', 'DOWN', 'LEFT', 'RIGHT'])
print("Expected SARSA 초기화 완료")
print("Expected SARSA 특징:")
print("  - 다음 상태에서 정책의 기댓값 사용")
print("  - Q-Learning보다 안정적")
print("  - SARSA보다 분산이 낮음")

# =====================================================
# 5. 그리드 월드 환경 (주차 13에서 확장)
# =====================================================

class GridWorldEnv:
    """확장된 그리드 월드 환경"""
    
    def __init__(self, height: int = 5, width: int = 5, 
                 walls: List[Tuple[int, int]] = None,
                 goals: List[Tuple[int, int]] = None,
                 traps: List[Tuple[int, int]] = None):
        self.height = height
        self.width = width
        self.walls = set(walls) if walls else set()
        self.goals = set(goals) if goals else {(height-1, width-1)}
        self.traps = set(traps) if traps else set()
        
        self.actions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        self.action_effects = {
            'UP': (-1, 0),
            'DOWN': (1, 0),
            'LEFT': (0, -1),
            'RIGHT': (0, 1)
        }
        
        # 보상 설정
        self.goal_reward = 10.0
        self.trap_reward = -5.0
        self.step_reward = -0.1
        self.wall_penalty = -1.0
        
        # 상태 초기화
        self.reset()
        
    def reset(self, start_pos: Optional[Tuple[int, int]] = None):
        """환경 초기화"""
        if start_pos and self._is_valid_position(start_pos[0], start_pos[1]):
            self.current_pos = start_pos
        else:
            self.current_pos = (0, 0)
        return self.current_pos
    
    def step(self, action: str) -> Tuple[Tuple[int, int], float, bool]:
        """환경에서 한 스텝 실행"""
        if action not in self.actions:
            raise ValueError(f"Invalid action: {action}")
        
        row, col = self.current_pos
        d_row, d_col = self.action_effects[action]
        new_row, new_col = row + d_row, col + d_col
        
        # 경계 확인
        if not (0 <= new_row < self.height and 0 <= new_col < self.width):
            # 벽에 부딪힘
            reward = self.wall_penalty
            done = False
            next_pos = self.current_pos
        elif (new_row, new_col) in self.walls:
            # 벽에 부딪힘
            reward = self.wall_penalty
            done = False
            next_pos = self.current_pos
        else:
            # 유효한 이동
            next_pos = (new_row, new_col)
            
            if next_pos in self.goals:
                reward = self.goal_reward
                done = True
            elif next_pos in self.traps:
                reward = self.trap_reward
                done = True
            else:
                reward = self.step_reward
                done = False
        
        self.current_pos = next_pos
        return next_pos, reward, done
    
    def _is_valid_position(self, row: int, col: int) -> bool:
        """유효한 위치인지 확인"""
        return (0 <= row < self.height and 
                0 <= col < self.width and 
                (row, col) not in self.walls)
    
    def get_all_states(self) -> List[Tuple[int, int]]:
        """모든 유효한 상태 반환"""
        states = []
        for r in range(self.height):
            for c in range(self.width):
                if self._is_valid_position(r, c):
                    states.append((r, c))
        return states
    
    def is_terminal(self, state: Tuple[int, int]) -> bool:
        """종료 상태 확인"""
        return state in self.goals or state in self.traps
    
    def visualize(self, q_table: Optional[Dict] = None, policy: Optional[Dict] = None):
        """환경 시각화"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 그리드 그리기
        for i in range(self.height + 1):
            ax.axhline(i, color='black', linewidth=0.5)
        for j in range(self.width + 1):
            ax.axvline(j, color='black', linewidth=0.5)
        
        # 셀 색칠
        for r in range(self.height):
            for c in range(self.width):
                if (r, c) in self.walls:
                    rect = plt.Rectangle((c, self.height-1-r), 1, 1, color='black')
                    ax.add_patch(rect)
                elif (r, c) in self.goals:
                    rect = plt.Rectangle((c, self.height-1-r), 1, 1, color='green', alpha=0.7)
                    ax.add_patch(rect)
                    ax.text(c+0.5, self.height-1-r+0.5, 'G', ha='center', va='center', 
                           fontsize=16, fontweight='bold')
                elif (r, c) in self.traps:
                    rect = plt.Rectangle((c, self.height-1-r), 1, 1, color='red', alpha=0.7)
                    ax.add_patch(rect)
                    ax.text(c+0.5, self.height-1-r+0.5, 'T', ha='center', va='center', 
                           fontsize=16, fontweight='bold')
                
                # Q값 또는 정책 표시
                if q_table and (r, c) in q_table:
                    # 최대 Q값 표시
                    max_q = max(q_table[(r, c)].values())
                    ax.text(c+0.5, self.height-1-r+0.8, f'{max_q:.1f}', 
                           ha='center', va='center', fontsize=8)
                
                if policy and (r, c) in policy:
                    # 정책 화살표 표시
                    action = policy[(r, c)]
                    arrow_props = dict(arrowstyle='->', lw=2, color='blue')
                    center_x, center_y = c + 0.5, self.height - 1 - r + 0.5
                    
                    if action == 'UP':
                        ax.annotate('', xy=(center_x, center_y + 0.3), 
                                  xytext=(center_x, center_y - 0.1), arrowprops=arrow_props)
                    elif action == 'DOWN':
                        ax.annotate('', xy=(center_x, center_y - 0.3), 
                                  xytext=(center_x, center_y + 0.1), arrowprops=arrow_props)
                    elif action == 'LEFT':
                        ax.annotate('', xy=(center_x - 0.3, center_y), 
                                  xytext=(center_x + 0.1, center_y), arrowprops=arrow_props)
                    elif action == 'RIGHT':
                        ax.annotate('', xy=(center_x + 0.3, center_y), 
                                  xytext=(center_x - 0.1, center_y), arrowprops=arrow_props)
        
        # 현재 위치 표시
        curr_r, curr_c = self.current_pos
        ax.add_patch(plt.Rectangle((curr_c, self.height-1-curr_r), 1, 1, 
                                  fill=False, edgecolor='orange', linewidth=4))
        
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect('equal')
        ax.set_title('Grid World Environment')
        plt.tight_layout()
        plt.show()

print("\n5. 그리드 월드 환경 설정")
print("-" * 30)

# 환경 생성
env = GridWorldEnv(
    height=5, width=5,
    walls=[(1, 1), (1, 3), (2, 3), (3, 1)],
    goals=[(4, 4)],
    traps=[(1, 4), (3, 0)]
)

print(f"환경 크기: {env.height}x{env.width}")
print(f"목표: {env.goals}")
print(f"함정: {env.traps}")
print(f"벽: {env.walls}")
print(f"전체 상태 수: {len(env.get_all_states())}")

# 환경 시각화
env.visualize()

# =====================================================
# 6. 알고리즘 비교 실험
# =====================================================

def train_agent(agent, env: GridWorldEnv, num_episodes: int = 1000, 
                max_steps: int = 100) -> Dict[str, List]:
    """에이전트 훈련"""
    
    # 모든 상태 설정
    agent.states = env.get_all_states()
    
    episode_rewards = []
    episode_lengths = []
    td_errors = []
    epsilons = []
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        steps = 0
        episode_td_errors = []
        
        # SARSA의 경우 첫 행동 선택
        if isinstance(agent, SARSA):
            action = agent.select_action(state)
        
        for step in range(max_steps):
            if not isinstance(agent, SARSA):
                action = agent.select_action(state)
            
            next_state, reward, done = env.step(action)
            
            # 업데이트
            if isinstance(agent, SARSA):
                if done:
                    td_error = agent.update(state, action, reward, next_state, None, done)
                else:
                    next_action = agent.select_action(next_state)
                    td_error = agent.update(state, action, reward, next_state, next_action, done)
                    action = next_action
            else:
                td_error = agent.update(state, action, reward, next_state, done)
            
            episode_td_errors.append(abs(td_error))
            episode_reward += reward
            steps += 1
            
            if done:
                break
            
            state = next_state
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        td_errors.append(np.mean(episode_td_errors))
        epsilons.append(agent.epsilon)
        
        # ε 감소
        if episode % 50 == 0:
            agent.decay_epsilon()
    
    return {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'td_errors': td_errors,
        'epsilons': epsilons
    }

def evaluate_agent(agent, env: GridWorldEnv, num_episodes: int = 100) -> Dict[str, float]:
    """에이전트 평가"""
    total_rewards = []
    episode_lengths = []
    success_count = 0
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        steps = 0
        
        for step in range(100):
            action = agent.select_action(state, training=False)  # 탐험 없이
            next_state, reward, done = env.step(action)
            
            episode_reward += reward
            steps += 1
            
            if done:
                if next_state in env.goals:
                    success_count += 1
                break
            
            state = next_state
        
        total_rewards.append(episode_reward)
        episode_lengths.append(steps)
    
    return {
        'mean_reward': np.mean(total_rewards),
        'std_reward': np.std(total_rewards),
        'mean_length': np.mean(episode_lengths),
        'success_rate': success_count / num_episodes
    }

print("\n6. 알고리즘 비교 실험")
print("-" * 25)

# 알고리즘 인스턴스 생성
algorithms = {
    'Q-Learning': QLearning([], env.actions, alpha=0.1, gamma=0.9, epsilon=0.1),
    'SARSA': SARSA([], env.actions, alpha=0.1, gamma=0.9, epsilon=0.1),
    'Expected SARSA': ExpectedSARSA([], env.actions, alpha=0.1, gamma=0.9, epsilon=0.1)
}

# 각 알고리즘 훈련
results = {}
print("알고리즘 훈련 시작...")

for name, agent in algorithms.items():
    print(f"\n{name} 훈련 중...")
    train_results = train_agent(agent, env, num_episodes=500)
    eval_results = evaluate_agent(agent, env, num_episodes=100)
    
    results[name] = {
        'train': train_results,
        'eval': eval_results,
        'policy': agent.get_policy()
    }
    
    print(f"{name} 완료:")
    print(f"  평균 보상: {eval_results['mean_reward']:.2f}")
    print(f"  성공률: {eval_results['success_rate']:.2f}")
    print(f"  평균 길이: {eval_results['mean_length']:.2f}")

# =====================================================
# 7. 결과 시각화 및 분석
# =====================================================

print("\n7. 결과 시각화 및 분석")
print("-" * 25)

# 학습 곡선 시각화
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 에피소드 보상
for name, data in results.items():
    rewards = data['train']['rewards']
    # 이동 평균 계산
    window_size = 50
    moving_avg = pd.Series(rewards).rolling(window=window_size).mean()
    axes[0, 0].plot(moving_avg, label=name, alpha=0.8)

axes[0, 0].set_xlabel('Episode')
axes[0, 0].set_ylabel('Average Reward')
axes[0, 0].set_title('Learning Curves (Episode Rewards)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# TD Error
for name, data in results.items():
    td_errors = data['train']['td_errors']
    window_size = 50
    moving_avg = pd.Series(td_errors).rolling(window=window_size).mean()
    axes[0, 1].plot(moving_avg, label=name, alpha=0.8)

axes[0, 1].set_xlabel('Episode')
axes[0, 1].set_ylabel('TD Error')
axes[0, 1].set_title('TD Error Over Time')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Epsilon 감소
for name, data in results.items():
    epsilons = data['train']['epsilons']
    axes[0, 2].plot(epsilons, label=name, alpha=0.8)

axes[0, 2].set_xlabel('Episode')
axes[0, 2].set_ylabel('Epsilon')
axes[0, 2].set_title('Exploration Rate (Epsilon)')
axes[0, 2].legend()
axes[0, 2].grid(True, alpha=0.3)

# 평가 결과 비교
metrics = ['mean_reward', 'success_rate', 'mean_length']
metric_names = ['Mean Reward', 'Success Rate', 'Mean Length']

for i, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
    values = [results[name]['eval'][metric] for name in algorithms.keys()]
    bars = axes[1, i].bar(algorithms.keys(), values, alpha=0.8, 
                         color=['skyblue', 'lightcoral', 'lightgreen'])
    axes[1, i].set_ylabel(metric_name)
    axes[1, i].set_title(f'Final Performance: {metric_name}')
    
    # 값 표시
    for bar, value in zip(bars, values):
        axes[1, i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{value:.2f}', ha='center', va='bottom')

plt.suptitle('Model-Free RL Algorithms Comparison', fontsize=16)
plt.tight_layout()
plt.show()

# 각 알고리즘의 최종 정책 시각화
for name, data in results.items():
    print(f"\n{name} 최종 정책:")
    env.reset()
    env.visualize(policy=data['policy'])

# =====================================================
# 8. 탐험 전략 비교
# =====================================================

class ExplorationStrategies:
    """다양한 탐험 전략"""
    
    @staticmethod
    def epsilon_greedy(q_values: Dict[str, float], epsilon: float) -> str:
        """ε-greedy 전략"""
        if random.random() < epsilon:
            return random.choice(list(q_values.keys()))
        else:
            return max(q_values, key=q_values.get)
    
    @staticmethod
    def ucb(q_values: Dict[str, float], action_counts: Dict[str, int], 
            total_count: int, c: float = 2.0) -> str:
        """Upper Confidence Bound (UCB) 전략"""
        if total_count == 0:
            return random.choice(list(q_values.keys()))
        
        ucb_values = {}
        for action, q_val in q_values.items():
            count = action_counts.get(action, 0)
            if count == 0:
                ucb_values[action] = float('inf')
            else:
                confidence = c * np.sqrt(np.log(total_count) / count)
                ucb_values[action] = q_val + confidence
        
        return max(ucb_values, key=ucb_values.get)
    
    @staticmethod
    def boltzmann(q_values: Dict[str, float], temperature: float = 1.0) -> str:
        """Boltzmann (Softmax) 전략"""
        if temperature <= 0:
            return max(q_values, key=q_values.get)
        
        actions = list(q_values.keys())
        q_vals = np.array([q_values[a] for a in actions])
        
        # 수치적 안정성을 위한 정규화
        q_vals = q_vals - np.max(q_vals)
        exp_q = np.exp(q_vals / temperature)
        probs = exp_q / np.sum(exp_q)
        
        return np.random.choice(actions, p=probs)

print("\n8. 탐험 전략 비교")
print("-" * 25)

# 탐험 전략 시뮬레이션
def simulate_exploration_strategy():
    """탐험 전략 시뮬레이션"""
    # 간단한 10-armed bandit 문제
    true_values = np.random.randn(4)  # 4개 행동의 실제 가치
    actions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
    
    strategies = ['ε-greedy', 'UCB', 'Boltzmann']
    results = {strategy: {'rewards': [], 'regrets': []} for strategy in strategies}
    
    num_steps = 1000
    
    for strategy in strategies:
        q_values = {action: 0.0 for action in actions}
        action_counts = {action: 0 for action in actions}
        cumulative_reward = 0
        cumulative_regret = 0
        
        for step in range(num_steps):
            if strategy == 'ε-greedy':
                epsilon = 0.1
                action = ExplorationStrategies.epsilon_greedy(q_values, epsilon)
            elif strategy == 'UCB':
                action = ExplorationStrategies.ucb(q_values, action_counts, step)
            else:  # Boltzmann
                temperature = 1.0 / (1 + step * 0.001)
                action = ExplorationStrategies.boltzmann(q_values, temperature)
            
            # 보상 받기 (가우시안 노이즈 추가)
            action_idx = actions.index(action)
            reward = true_values[action_idx] + np.random.randn() * 0.1
            
            # 후회 계산
            optimal_reward = np.max(true_values)
            regret = optimal_reward - true_values[action_idx]
            
            # 업데이트
            action_counts[action] += 1
            q_values[action] += (reward - q_values[action]) / action_counts[action]
            
            cumulative_reward += reward
            cumulative_regret += regret
            
            results[strategy]['rewards'].append(cumulative_reward)
            results[strategy]['regrets'].append(cumulative_regret)
    
    return results

exploration_results = simulate_exploration_strategy()

# 탐험 전략 결과 시각화
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

for strategy, data in exploration_results.items():
    ax1.plot(data['rewards'], label=strategy, alpha=0.8)
    ax2.plot(data['regrets'], label=strategy, alpha=0.8)

ax1.set_xlabel('Steps')
ax1.set_ylabel('Cumulative Reward')
ax1.set_title('Exploration Strategies: Cumulative Rewards')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.set_xlabel('Steps')
ax2.set_ylabel('Cumulative Regret')
ax2.set_title('Exploration Strategies: Cumulative Regret')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("탐험 전략 특징:")
print("  ε-greedy: 간단하지만 효과적, 고정된 탐험률")
print("  UCB: 불확실성 고려, 이론적 보장")
print("  Boltzmann: 확률적 선택, 온도 매개변수로 조절")

# =====================================================
# 9. 실전 택시 문제 구현
# =====================================================

class TaxiEnvironment:
    """택시 문제 환경"""
    
    def __init__(self):
        # 5x5 그리드
        self.grid_size = 5
        
        # 승객 픽업/드랍 위치
        self.locations = {
            'R': (0, 0),  # Red
            'G': (0, 4),  # Green  
            'Y': (4, 0),  # Yellow
            'B': (4, 3)   # Blue
        }
        
        self.actions = ['SOUTH', 'NORTH', 'EAST', 'WEST', 'PICKUP', 'DROPOFF']
        
        # 보상
        self.successful_dropoff_reward = 20
        self.pickup_dropoff_reward = -1
        self.step_reward = -1
        self.illegal_pickup_dropoff_penalty = -10
        
        self.reset()
    
    def reset(self):
        """환경 초기화"""
        # 택시 위치 (랜덤)
        self.taxi_row = np.random.randint(0, self.grid_size)
        self.taxi_col = np.random.randint(0, self.grid_size)
        
        # 승객 위치 (4개 위치 중 하나)
        self.passenger_location = np.random.choice(list(range(len(self.locations))))
        
        # 목적지 (승객 위치와 다른 곳)
        destinations = list(range(len(self.locations)))
        destinations.remove(self.passenger_location)
        self.destination = np.random.choice(destinations)
        
        # 승객이 택시에 있는지 여부
        self.passenger_in_taxi = False
        
        return self.get_state()
    
    def get_state(self):
        """현재 상태 반환 (인코딩)"""
        # 상태: (택시_행, 택시_열, 승객_위치, 목적지)
        # 승객_위치: 0-3 (4개 위치) 또는 4 (택시 안)
        passenger_loc = 4 if self.passenger_in_taxi else self.passenger_location
        return (self.taxi_row, self.taxi_col, passenger_loc, self.destination)
    
    def step(self, action_idx: int):
        """환경에서 한 스텝 실행"""
        action = self.actions[action_idx]
        reward = self.step_reward
        done = False
        
        # 이동 행동
        if action == 'SOUTH':
            self.taxi_row = min(self.taxi_row + 1, self.grid_size - 1)
        elif action == 'NORTH':
            self.taxi_row = max(self.taxi_row - 1, 0)
        elif action == 'EAST':
            self.taxi_col = min(self.taxi_col + 1, self.grid_size - 1)
        elif action == 'WEST':
            self.taxi_col = max(self.taxi_col - 1, 0)
        elif action == 'PICKUP':
            # 픽업 시도
            if not self.passenger_in_taxi:
                passenger_pos = list(self.locations.values())[self.passenger_location]
                if (self.taxi_row, self.taxi_col) == passenger_pos:
                    self.passenger_in_taxi = True
                    reward = self.pickup_dropoff_reward
                else:
                    reward = self.illegal_pickup_dropoff_penalty
            else:
                reward = self.illegal_pickup_dropoff_penalty
        elif action == 'DROPOFF':
            # 드랍오프 시도
            if self.passenger_in_taxi:
                destination_pos = list(self.locations.values())[self.destination]
                if (self.taxi_row, self.taxi_col) == destination_pos:
                    self.passenger_in_taxi = False
                    reward = self.successful_dropoff_reward
                    done = True
                else:
                    reward = self.illegal_pickup_dropoff_penalty
            else:
                reward = self.illegal_pickup_dropoff_penalty
        
        return self.get_state(), reward, done
    
    def get_all_states(self):
        """모든 가능한 상태 반환"""
        states = []
        for taxi_row in range(self.grid_size):
            for taxi_col in range(self.grid_size):
                for passenger_loc in range(5):  # 0-3: 위치, 4: 택시 안
                    for dest in range(4):
                        if passenger_loc != dest or passenger_loc == 4:
                            states.append((taxi_row, taxi_col, passenger_loc, dest))
        return states

print("\n9. 실전 택시 문제 구현")
print("-" * 25)

# 택시 환경 생성
taxi_env = TaxiEnvironment()
print("택시 환경 생성 완료")
print(f"그리드 크기: {taxi_env.grid_size}x{taxi_env.grid_size}")
print(f"픽업/드랍 위치: {taxi_env.locations}")
print(f"행동 수: {len(taxi_env.actions)}")
print(f"전체 상태 수: {len(taxi_env.get_all_states())}")

# 택시 문제에 Q-Learning 적용
def train_taxi_agent(episodes=5000):
    """택시 에이전트 훈련"""
    q_table = defaultdict(lambda: defaultdict(float))
    
    # 하이퍼파라미터
    alpha = 0.1
    gamma = 0.99
    epsilon = 1.0
    epsilon_decay = 0.995
    min_epsilon = 0.01
    
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(episodes):
        state = taxi_env.reset()
        episode_reward = 0
        steps = 0
        
        while steps < 200:  # 최대 200 스텝
            # 행동 선택 (ε-greedy)
            if random.random() < epsilon:
                action = random.randint(0, len(taxi_env.actions) - 1)
            else:
                q_values = [q_table[state][a] for a in range(len(taxi_env.actions))]
                action = np.argmax(q_values)
            
            # 환경에서 스텝 실행
            next_state, reward, done = taxi_env.step(action)
            
            # Q-Learning 업데이트
            max_next_q = max([q_table[next_state][a] for a in range(len(taxi_env.actions))])
            td_target = reward + gamma * max_next_q
            q_table[state][action] += alpha * (td_target - q_table[state][action])
            
            state = next_state
            episode_reward += reward
            steps += 1
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        
        # ε 감소
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        
        if episode % 500 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            print(f"Episode {episode}, Average Reward: {avg_reward:.2f}, Epsilon: {epsilon:.3f}")
    
    return q_table, episode_rewards, episode_lengths

print("\n택시 Q-Learning 훈련 시작...")
taxi_q_table, taxi_rewards, taxi_lengths = train_taxi_agent(episodes=3000)

# 택시 에이전트 평가
def evaluate_taxi_agent(q_table, episodes=100):
    """택시 에이전트 평가"""
    total_rewards = []
    success_count = 0
    
    for _ in range(episodes):
        state = taxi_env.reset()
        episode_reward = 0
        steps = 0
        
        while steps < 200:
            q_values = [q_table[state][a] for a in range(len(taxi_env.actions))]
            action = np.argmax(q_values)
            
            next_state, reward, done = taxi_env.step(action)
            episode_reward += reward
            steps += 1
            
            if done:
                success_count += 1
                break
            
            state = next_state
        
        total_rewards.append(episode_reward)
    
    return {
        'mean_reward': np.mean(total_rewards),
        'success_rate': success_count / episodes,
        'std_reward': np.std(total_rewards)
    }

taxi_eval = evaluate_taxi_agent(taxi_q_table)
print(f"\n택시 에이전트 최종 성능:")
print(f"  평균 보상: {taxi_eval['mean_reward']:.2f}")
print(f"  성공률: {taxi_eval['success_rate']:.2%}")
print(f"  보상 표준편차: {taxi_eval['std_reward']:.2f}")

# 택시 학습 곡선
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
window_size = 100
moving_avg_rewards = pd.Series(taxi_rewards).rolling(window=window_size).mean()
plt.plot(moving_avg_rewards)
plt.xlabel('Episode')
plt.ylabel('Average Reward')
plt.title(f'Taxi Q-Learning: Rewards (Window={window_size})')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
moving_avg_lengths = pd.Series(taxi_lengths).rolling(window=window_size).mean()
plt.plot(moving_avg_lengths, color='orange')
plt.xlabel('Episode')
plt.ylabel('Average Episode Length')
plt.title(f'Taxi Q-Learning: Episode Length (Window={window_size})')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.hist(taxi_rewards[-500:], bins=20, alpha=0.7, color='green')
plt.xlabel('Episode Reward')
plt.ylabel('Frequency')
plt.title('Final Episode Rewards Distribution')
plt.axvline(np.mean(taxi_rewards[-500:]), color='red', linestyle='--', 
           label=f'Mean: {np.mean(taxi_rewards[-500:]):.1f}')
plt.legend()

plt.tight_layout()
plt.show()

# =====================================================
# Week 14 총정리
# =====================================================

print("\n" + "="*60)
print("Week 14: Model-Free Reinforcement Learning 완료!")
print("="*60)

summary = """
이번 주차에서 학습한 내용:

1. Temporal Difference Learning:
   - TD(0) 업데이트 규칙
   - 부트스트래핑 개념
   - Monte Carlo vs TD Learning

2. Q-Learning:
   - Off-policy 학습
   - 최적 Q값 추정
   - ε-greedy 정책

3. SARSA:
   - On-policy 학습
   - 실제 정책 따라 학습
   - 보수적 학습 특성

4. Expected SARSA:
   - 정책의 기댓값 사용
   - 분산 감소 효과
   - Q-Learning과 SARSA 절충안

5. 탐험 전략:
   - ε-greedy vs UCB vs Boltzmann
   - Exploration-Exploitation Trade-off
   - 멀티암드 밴딧 문제

6. 실전 응용:
   - 그리드 월드 환경
   - 알고리즘 비교 실험
   - 택시 문제 해결

7. 성능 분석:
   - 학습 곡선 분석
   - 수렴성 평가
   - 최종 정책 품질

다음 주차에서는 Deep Q-Networks (DQN)과 딥러닝 기반 강화학습에 대해 학습합니다.
"""

print(summary)