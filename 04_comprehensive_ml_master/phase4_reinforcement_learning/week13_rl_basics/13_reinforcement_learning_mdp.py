"""
Phase 4: Reinforcement Learning
Week 13: Reinforcement Learning Basics and MDP
===============================================

이번 주차에서는 강화학습의 기초와 마르코프 결정 과정(MDP)을 학습합니다.
- 강화학습 기본 개념 (Agent, Environment, State, Action, Reward)
- 마르코프 결정 과정 (MDP) 수학적 정의
- 가치 함수 (Value Function)와 벨만 방정식
- 정책 (Policy)과 최적 정책
- Dynamic Programming: Value Iteration, Policy Iteration
- 실전 그리드 월드 환경 구현
"""

import numpy as np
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

print("Phase 4: Reinforcement Learning")
print("Week 13: Reinforcement Learning Basics and MDP")
print("=" * 60)

# =====================================================
# 1. 강화학습 기본 개념 및 MDP 정의
# =====================================================

class Action(Enum):
    """행동 열거형"""
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3

@dataclass
class State:
    """상태 클래스"""
    row: int
    col: int
    
    def __hash__(self):
        return hash((self.row, self.col))
    
    def __eq__(self, other):
        return self.row == other.row and self.col == other.col

@dataclass
class Experience:
    """경험 클래스 (state, action, reward, next_state, done)"""
    state: State
    action: Action
    reward: float
    next_state: Optional[State]
    done: bool

class MDP:
    """마르코프 결정 과정 (Markov Decision Process)"""
    
    def __init__(self, states: List[State], actions: List[Action], 
                 transition_function: Callable, reward_function: Callable,
                 gamma: float = 0.9):
        """
        Args:
            states: 상태 공간
            actions: 행동 공간
            transition_function: 전이 함수 P(s'|s,a)
            reward_function: 보상 함수 R(s,a,s')
            gamma: 할인 인자
        """
        self.states = states
        self.actions = actions
        self.transition_function = transition_function
        self.reward_function = reward_function
        self.gamma = gamma
        
        # 상태-행동 전이 확률 테이블
        self.P = self._build_transition_table()
        
    def _build_transition_table(self) -> Dict:
        """전이 확률 테이블 구축"""
        P = {}
        for state in self.states:
            P[state] = {}
            for action in self.actions:
                P[state][action] = []
                
                # 가능한 모든 다음 상태와 확률, 보상 계산
                next_states_probs = self.transition_function(state, action)
                
                for next_state, prob in next_states_probs:
                    reward = self.reward_function(state, action, next_state)
                    P[state][action].append((prob, next_state, reward, self._is_terminal(next_state)))
        
        return P
    
    def _is_terminal(self, state: State) -> bool:
        """종료 상태 판별 (구현에 따라 달라짐)"""
        return False
    
    def get_transition_probability(self, state: State, action: Action, next_state: State) -> float:
        """전이 확률 반환"""
        transitions = self.P[state][action]
        for prob, ns, _, _ in transitions:
            if ns == next_state:
                return prob
        return 0.0
    
    def get_reward(self, state: State, action: Action, next_state: State) -> float:
        """보상 반환"""
        return self.reward_function(state, action, next_state)

print("\n1. 강화학습 기본 개념 및 MDP 정의")
print("-" * 40)

# MDP의 기본 구성 요소 설명
mdp_components = {
    'States (S)': '환경의 모든 가능한 상태들',
    'Actions (A)': '에이전트가 취할 수 있는 모든 행동들',
    'Transition Function P(s\'|s,a)': '상태 s에서 행동 a를 취했을 때 상태 s\'로 이동할 확률',
    'Reward Function R(s,a,s\')': '상태 전이에 따른 보상',
    'Discount Factor γ': '미래 보상의 현재 가치 (0 ≤ γ ≤ 1)',
    'Policy π(a|s)': '각 상태에서의 행동 선택 전략'
}

print("MDP의 구성 요소:")
for component, description in mdp_components.items():
    print(f"  {component}: {description}")

# =====================================================
# 2. 그리드 월드 환경 구현
# =====================================================

class GridWorld:
    """그리드 월드 환경"""
    
    def __init__(self, height: int = 4, width: int = 4, walls: List[Tuple[int, int]] = None,
                 goal_states: List[Tuple[int, int]] = None, trap_states: List[Tuple[int, int]] = None):
        """
        Args:
            height: 그리드 높이
            width: 그리드 너비
            walls: 벽 위치 리스트
            goal_states: 목표 상태 리스트 (positive reward)
            trap_states: 함정 상태 리스트 (negative reward)
        """
        self.height = height
        self.width = width
        self.walls = set(walls) if walls else set()
        self.goal_states = set(goal_states) if goal_states else {(height-1, width-1)}
        self.trap_states = set(trap_states) if trap_states else set()
        
        # 상태 공간 정의
        self.states = []
        for r in range(height):
            for c in range(width):
                if (r, c) not in self.walls:
                    self.states.append(State(r, c))
        
        self.actions = list(Action)
        self.current_state = State(0, 0)  # 시작 상태
        
        # 보상 설정
        self.goal_reward = 10.0
        self.trap_reward = -10.0
        self.step_reward = -0.1  # 매 스텝마다 작은 음수 보상 (빠른 해결 유도)
        
    def reset(self, start_state: Optional[State] = None) -> State:
        """환경 초기화"""
        if start_state and start_state in self.states:
            self.current_state = start_state
        else:
            self.current_state = State(0, 0)
        return self.current_state
    
    def step(self, action: Action) -> Tuple[State, float, bool]:
        """환경에서 한 스텝 실행"""
        next_state = self._get_next_state(self.current_state, action)
        reward = self._get_reward(self.current_state, action, next_state)
        done = self._is_terminal(next_state)
        
        self.current_state = next_state
        
        return next_state, reward, done
    
    def _get_next_state(self, state: State, action: Action) -> State:
        """다음 상태 계산 (deterministic)"""
        row, col = state.row, state.col
        
        if action == Action.UP:
            new_row = max(0, row - 1)
        elif action == Action.DOWN:
            new_row = min(self.height - 1, row + 1)
        elif action == Action.LEFT:
            new_col = max(0, col - 1)
            new_row = row
        elif action == Action.RIGHT:
            new_col = min(self.width - 1, col + 1)
            new_row = row
        
        if action in [Action.LEFT, Action.RIGHT]:
            new_state = State(new_row, new_col)
        else:
            new_state = State(new_row, col)
        
        # 벽에 부딪히면 현재 위치 유지
        if (new_state.row, new_state.col) in self.walls:
            return state
        
        return new_state
    
    def _get_reward(self, state: State, action: Action, next_state: State) -> float:
        """보상 계산"""
        next_pos = (next_state.row, next_state.col)
        
        if next_pos in self.goal_states:
            return self.goal_reward
        elif next_pos in self.trap_states:
            return self.trap_reward
        else:
            return self.step_reward
    
    def _is_terminal(self, state: State) -> bool:
        """종료 상태 판별"""
        pos = (state.row, state.col)
        return pos in self.goal_states or pos in self.trap_states
    
    def transition_function(self, state: State, action: Action) -> List[Tuple[State, float]]:
        """전이 함수 (deterministic)"""
        next_state = self._get_next_state(state, action)
        return [(next_state, 1.0)]
    
    def reward_function(self, state: State, action: Action, next_state: State) -> float:
        """보상 함수"""
        return self._get_reward(state, action, next_state)
    
    def visualize(self, value_function: Optional[Dict[State, float]] = None,
                 policy: Optional[Dict[State, Action]] = None, title: str = "Grid World"):
        """환경 시각화"""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # 그리드 그리기
        for r in range(self.height + 1):
            ax.axhline(r, color='black', linewidth=1)
        for c in range(self.width + 1):
            ax.axvline(c, color='black', linewidth=1)
        
        # 셀 색칠 및 정보 표시
        for r in range(self.height):
            for c in range(self.width):
                if (r, c) in self.walls:
                    ax.add_patch(plt.Rectangle((c, self.height-1-r), 1, 1, color='black'))
                elif (r, c) in self.goal_states:
                    ax.add_patch(plt.Rectangle((c, self.height-1-r), 1, 1, color='green', alpha=0.7))
                    ax.text(c+0.5, self.height-1-r+0.5, 'G', ha='center', va='center', fontsize=16, fontweight='bold')
                elif (r, c) in self.trap_states:
                    ax.add_patch(plt.Rectangle((c, self.height-1-r), 1, 1, color='red', alpha=0.7))
                    ax.text(c+0.5, self.height-1-r+0.5, 'T', ha='center', va='center', fontsize=16, fontweight='bold')
                else:
                    # 가치 함수가 있으면 색깔로 표시
                    if value_function:
                        state = State(r, c)
                        if state in value_function:
                            value = value_function[state]
                            # 값에 따른 색상 매핑 (파란색: 낮은 값, 빨간색: 높은 값)
                            normalized_value = (value + 10) / 20  # -10~10을 0~1로 정규화
                            color = plt.cm.RdYlBu_r(normalized_value)
                            ax.add_patch(plt.Rectangle((c, self.height-1-r), 1, 1, color=color, alpha=0.7))
                            ax.text(c+0.5, self.height-1-r+0.7, f'{value:.1f}', ha='center', va='center', fontsize=10)
                    
                    # 정책이 있으면 화살표로 표시
                    if policy:
                        state = State(r, c)
                        if state in policy and not self._is_terminal(state):
                            action = policy[state]
                            arrow_props = dict(arrowstyle='->', lw=2, color='blue')
                            
                            if action == Action.UP:
                                ax.annotate('', xy=(c+0.5, self.height-1-r+0.7), xytext=(c+0.5, self.height-1-r+0.3), 
                                          arrowprops=arrow_props)
                            elif action == Action.DOWN:
                                ax.annotate('', xy=(c+0.5, self.height-1-r+0.3), xytext=(c+0.5, self.height-1-r+0.7), 
                                          arrowprops=arrow_props)
                            elif action == Action.LEFT:
                                ax.annotate('', xy=(c+0.3, self.height-1-r+0.5), xytext=(c+0.7, self.height-1-r+0.5), 
                                          arrowprops=arrow_props)
                            elif action == Action.RIGHT:
                                ax.annotate('', xy=(c+0.7, self.height-1-r+0.5), xytext=(c+0.3, self.height-1-r+0.5), 
                                          arrowprops=arrow_props)
        
        # 현재 위치 표시
        current_pos = self.current_state
        ax.add_patch(plt.Rectangle((current_pos.col, self.height-1-current_pos.row), 1, 1, 
                                  fill=False, edgecolor='orange', linewidth=4))
        
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect('equal')
        ax.set_title(title)
        ax.set_xticks(range(self.width+1))
        ax.set_yticks(range(self.height+1))
        
        plt.tight_layout()
        plt.show()

print("\n2. 그리드 월드 환경 구현")
print("-" * 30)

# 그리드 월드 환경 생성
grid_world = GridWorld(
    height=4, width=4,
    walls=[(1, 1), (2, 2)],
    goal_states=[(3, 3)],
    trap_states=[(1, 3), (2, 1)]
)

print(f"그리드 크기: {grid_world.height}x{grid_world.width}")
print(f"상태 수: {len(grid_world.states)}")
print(f"행동 수: {len(grid_world.actions)}")
print(f"벽: {grid_world.walls}")
print(f"목표: {grid_world.goal_states}")
print(f"함정: {grid_world.trap_states}")

# 환경 시각화
grid_world.visualize(title="Initial Grid World")

# =====================================================
# 3. 가치 함수와 벨만 방정식
# =====================================================

class ValueFunction:
    """가치 함수 클래스"""
    
    def __init__(self, states: List[State]):
        self.states = states
        self.V = {state: 0.0 for state in states}  # 상태 가치 함수
        self.Q = defaultdict(lambda: defaultdict(float))  # 행동 가치 함수
    
    def update_state_value(self, state: State, value: float):
        """상태 가치 업데이트"""
        self.V[state] = value
    
    def update_action_value(self, state: State, action: Action, value: float):
        """행동 가치 업데이트"""
        self.Q[state][action] = value
    
    def get_state_value(self, state: State) -> float:
        """상태 가치 반환"""
        return self.V.get(state, 0.0)
    
    def get_action_value(self, state: State, action: Action) -> float:
        """행동 가치 반환"""
        return self.Q[state][action]
    
    def bellman_expectation_equation(self, state: State, policy: Dict[State, Dict[Action, float]],
                                   mdp: 'GridWorld', gamma: float = 0.9) -> float:
        """벨만 기댓값 방정식"""
        value = 0.0
        
        for action in mdp.actions:
            action_prob = policy.get(state, {}).get(action, 0.0)
            if action_prob > 0:
                # E[R + γV(s')|s,a]
                next_state = mdp._get_next_state(state, action)
                immediate_reward = mdp._get_reward(state, action, next_state)
                next_value = self.get_state_value(next_state)
                
                value += action_prob * (immediate_reward + gamma * next_value)
        
        return value
    
    def bellman_optimality_equation(self, state: State, mdp: 'GridWorld', gamma: float = 0.9) -> float:
        """벨만 최적성 방정식"""
        if mdp._is_terminal(state):
            return 0.0
        
        max_value = float('-inf')
        
        for action in mdp.actions:
            next_state = mdp._get_next_state(state, action)
            immediate_reward = mdp._get_reward(state, action, next_state)
            next_value = self.get_state_value(next_state)
            
            action_value = immediate_reward + gamma * next_value
            max_value = max(max_value, action_value)
        
        return max_value

print("\n3. 가치 함수와 벨만 방정식")
print("-" * 35)

# 벨만 방정식 설명
bellman_equations = {
    '상태 가치 함수': 'V^π(s) = Σ_a π(a|s) Σ_{s\',r} p(s\',r|s,a)[r + γV^π(s\')]',
    '행동 가치 함수': 'Q^π(s,a) = Σ_{s\',r} p(s\',r|s,a)[r + γV^π(s\')]',
    '벨만 최적성 방정식 (V*)': 'V*(s) = max_a Σ_{s\',r} p(s\',r|s,a)[r + γV*(s\')]',
    '벨만 최적성 방정식 (Q*)': 'Q*(s,a) = Σ_{s\',r} p(s\',r|s,a)[r + γ max_{a\'} Q*(s\',a\')]'
}

print("벨만 방정식들:")
for name, equation in bellman_equations.items():
    print(f"  {name}:")
    print(f"    {equation}")

# =====================================================
# 4. 정책 정의 및 평가
# =====================================================

class Policy:
    """정책 클래스"""
    
    def __init__(self, states: List[State], actions: List[Action]):
        self.states = states
        self.actions = actions
        self.policy = {}  # π(a|s)
        
    def set_deterministic_policy(self, policy_dict: Dict[State, Action]):
        """결정론적 정책 설정"""
        for state in self.states:
            self.policy[state] = {action: 0.0 for action in self.actions}
            if state in policy_dict:
                self.policy[state][policy_dict[state]] = 1.0
    
    def set_uniform_random_policy(self):
        """균등 확률 정책 설정"""
        prob = 1.0 / len(self.actions)
        for state in self.states:
            self.policy[state] = {action: prob for action in self.actions}
    
    def set_epsilon_greedy_policy(self, value_function: ValueFunction, mdp: 'GridWorld', 
                                epsilon: float = 0.1):
        """ε-탐욕 정책 설정"""
        for state in self.states:
            if mdp._is_terminal(state):
                continue
                
            # 최고 행동 찾기
            best_action = None
            best_value = float('-inf')
            
            for action in self.actions:
                next_state = mdp._get_next_state(state, action)
                immediate_reward = mdp._get_reward(state, action, next_state)
                action_value = immediate_reward + 0.9 * value_function.get_state_value(next_state)
                
                if action_value > best_value:
                    best_value = action_value
                    best_action = action
            
            # ε-탐욕 확률 분배
            self.policy[state] = {}
            for action in self.actions:
                if action == best_action:
                    self.policy[state][action] = 1 - epsilon + epsilon / len(self.actions)
                else:
                    self.policy[state][action] = epsilon / len(self.actions)
    
    def get_action_probability(self, state: State, action: Action) -> float:
        """행동 확률 반환"""
        return self.policy.get(state, {}).get(action, 0.0)
    
    def sample_action(self, state: State) -> Action:
        """정책에 따른 행동 샘플링"""
        if state not in self.policy:
            return random.choice(self.actions)
        
        actions = list(self.policy[state].keys())
        probs = list(self.policy[state].values())
        
        return np.random.choice(actions, p=probs)
    
    def get_deterministic_action(self, state: State) -> Action:
        """가장 높은 확률의 행동 반환"""
        if state not in self.policy:
            return random.choice(self.actions)
        
        return max(self.policy[state], key=self.policy[state].get)

print("\n4. 정책 정의 및 평가")
print("-" * 25)

# 다양한 정책 생성
value_func = ValueFunction(grid_world.states)
policy = Policy(grid_world.states, grid_world.actions)

# 1. 균등 확률 정책
policy.set_uniform_random_policy()
print("균등 확률 정책 생성 완료")

# 2. 간단한 결정론적 정책 (오른쪽과 아래로만 이동)
simple_policy = {}
for state in grid_world.states:
    if not grid_world._is_terminal(state):
        if state.col < grid_world.width - 1:
            simple_policy[state] = Action.RIGHT
        else:
            simple_policy[state] = Action.DOWN

policy.set_deterministic_policy(simple_policy)
print("간단한 결정론적 정책 생성 완료")

# =====================================================
# 5. Dynamic Programming: Value Iteration
# =====================================================

class ValueIteration:
    """가치 반복 알고리즘"""
    
    def __init__(self, mdp: GridWorld, gamma: float = 0.9, theta: float = 1e-6):
        self.mdp = mdp
        self.gamma = gamma
        self.theta = theta
        self.value_function = ValueFunction(mdp.states)
        
    def iterate(self, max_iterations: int = 1000) -> Tuple[Dict[State, float], Dict[State, Action]]:
        """가치 반복 실행"""
        history = []
        
        for iteration in range(max_iterations):
            delta = 0
            new_values = {}
            
            # 모든 상태에 대해 벨만 최적성 방정식 적용
            for state in self.mdp.states:
                if self.mdp._is_terminal(state):
                    new_values[state] = 0.0
                    continue
                
                old_value = self.value_function.get_state_value(state)
                
                # 모든 행동에 대해 가치 계산
                max_value = float('-inf')
                for action in self.mdp.actions:
                    next_state = self.mdp._get_next_state(state, action)
                    immediate_reward = self.mdp._get_reward(state, action, next_state)
                    action_value = immediate_reward + self.gamma * self.value_function.get_state_value(next_state)
                    max_value = max(max_value, action_value)
                
                new_values[state] = max_value
                delta = max(delta, abs(old_value - max_value))
            
            # 가치 함수 업데이트
            for state, value in new_values.items():
                self.value_function.update_state_value(state, value)
            
            history.append(delta)
            
            # 수렴 확인
            if delta < self.theta:
                print(f"수렴 완료: {iteration + 1} 반복")
                break
        
        # 최적 정책 추출
        optimal_policy = self._extract_policy()
        
        return self.value_function.V, optimal_policy, history
    
    def _extract_policy(self) -> Dict[State, Action]:
        """가치 함수로부터 정책 추출"""
        policy = {}
        
        for state in self.mdp.states:
            if self.mdp._is_terminal(state):
                continue
            
            best_action = None
            best_value = float('-inf')
            
            for action in self.mdp.actions:
                next_state = self.mdp._get_next_state(state, action)
                immediate_reward = self.mdp._get_reward(state, action, next_state)
                action_value = immediate_reward + self.gamma * self.value_function.get_state_value(next_state)
                
                if action_value > best_value:
                    best_value = action_value
                    best_action = action
            
            policy[state] = best_action
        
        return policy

print("\n5. Dynamic Programming: Value Iteration")
print("-" * 42)

# 가치 반복 실행
vi = ValueIteration(grid_world, gamma=0.9)
optimal_values, optimal_policy, convergence_history = vi.iterate()

print(f"최적 가치 함수 (일부):")
for i, state in enumerate(grid_world.states[:6]):
    print(f"  State({state.row},{state.col}): {optimal_values[state]:.3f}")

# 수렴 과정 시각화
plt.figure(figsize=(10, 6))
plt.plot(convergence_history)
plt.xlabel('Iteration')
plt.ylabel('Max Value Change (Delta)')
plt.title('Value Iteration Convergence')
plt.yscale('log')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 최적 정책과 가치 함수 시각화
grid_world.visualize(value_function=optimal_values, policy=optimal_policy, 
                    title="Value Iteration: Optimal Values and Policy")

# =====================================================
# 6. Dynamic Programming: Policy Iteration
# =====================================================

class PolicyIteration:
    """정책 반복 알고리즘"""
    
    def __init__(self, mdp: GridWorld, gamma: float = 0.9, theta: float = 1e-6):
        self.mdp = mdp
        self.gamma = gamma
        self.theta = theta
        self.value_function = ValueFunction(mdp.states)
        self.policy = Policy(mdp.states, mdp.actions)
        
        # 초기 정책을 랜덤으로 설정
        initial_policy = {}
        for state in mdp.states:
            if not mdp._is_terminal(state):
                initial_policy[state] = random.choice(mdp.actions)
        self.policy.set_deterministic_policy(initial_policy)
    
    def policy_evaluation(self, max_iterations: int = 1000) -> List[float]:
        """정책 평가"""
        history = []
        
        for iteration in range(max_iterations):
            delta = 0
            new_values = {}
            
            for state in self.mdp.states:
                if self.mdp._is_terminal(state):
                    new_values[state] = 0.0
                    continue
                
                old_value = self.value_function.get_state_value(state)
                
                # 현재 정책에 따른 벨만 기댓값 방정식
                new_value = self.value_function.bellman_expectation_equation(
                    state, self.policy.policy, self.mdp, self.gamma
                )
                
                new_values[state] = new_value
                delta = max(delta, abs(old_value - new_value))
            
            # 가치 함수 업데이트
            for state, value in new_values.items():
                self.value_function.update_state_value(state, value)
            
            history.append(delta)
            
            if delta < self.theta:
                break
        
        return history
    
    def policy_improvement(self) -> bool:
        """정책 개선"""
        policy_stable = True
        new_policy = {}
        
        for state in self.mdp.states:
            if self.mdp._is_terminal(state):
                continue
            
            old_action = self.policy.get_deterministic_action(state)
            
            # 탐욕 정책 선택
            best_action = None
            best_value = float('-inf')
            
            for action in self.mdp.actions:
                next_state = self.mdp._get_next_state(state, action)
                immediate_reward = self.mdp._get_reward(state, action, next_state)
                action_value = immediate_reward + self.gamma * self.value_function.get_state_value(next_state)
                
                if action_value > best_value:
                    best_value = action_value
                    best_action = action
            
            new_policy[state] = best_action
            
            if old_action != best_action:
                policy_stable = False
        
        self.policy.set_deterministic_policy(new_policy)
        return policy_stable
    
    def iterate(self, max_iterations: int = 100) -> Tuple[Dict[State, float], Dict[State, Action]]:
        """정책 반복 실행"""
        evaluation_histories = []
        
        for iteration in range(max_iterations):
            # 정책 평가
            eval_history = self.policy_evaluation()
            evaluation_histories.append(len(eval_history))
            
            # 정책 개선
            policy_stable = self.policy_improvement()
            
            print(f"정책 반복 {iteration + 1}: 평가 {len(eval_history)} 반복")
            
            if policy_stable:
                print(f"정책 수렴 완료: {iteration + 1} 반복")
                break
        
        # 최종 정책 추출
        final_policy = {}
        for state in self.mdp.states:
            if not self.mdp._is_terminal(state):
                final_policy[state] = self.policy.get_deterministic_action(state)
        
        return self.value_function.V, final_policy, evaluation_histories

print("\n6. Dynamic Programming: Policy Iteration")
print("-" * 42)

# 정책 반복 실행
pi = PolicyIteration(grid_world, gamma=0.9)
pi_values, pi_policy, eval_histories = pi.iterate()

print(f"정책 반복 완료")
print(f"총 정책 반복 수: {len(eval_histories)}")
print(f"각 정책 평가 반복 수: {eval_histories}")

# 정책 반복 결과 시각화
grid_world.visualize(value_function=pi_values, policy=pi_policy, 
                    title="Policy Iteration: Optimal Values and Policy")

# =====================================================
# 7. Value Iteration vs Policy Iteration 비교
# =====================================================

print("\n7. Value Iteration vs Policy Iteration 비교")
print("-" * 45)

# 성능 비교
comparison_data = {
    'Algorithm': ['Value Iteration', 'Policy Iteration'],
    'Convergence Iterations': [len(convergence_history), len(eval_histories)],
    'Complexity per Iteration': ['O(|S|²|A|)', 'O(|S|²|A|) + O(|S|³)'],
    'Memory Usage': ['O(|S|)', 'O(|S| + |S||A|)']
}

# 결과가 동일한지 확인
print("최적 정책 비교:")
differences = 0
for state in grid_world.states:
    if not grid_world._is_terminal(state):
        vi_action = optimal_policy.get(state)
        pi_action = pi_policy.get(state)
        if vi_action != pi_action:
            differences += 1
            print(f"  State({state.row},{state.col}): VI={vi_action}, PI={pi_action}")

if differences == 0:
    print("  두 알고리즘이 동일한 최적 정책을 찾았습니다!")

# 가치 함수 비교
value_differences = []
for state in grid_world.states:
    vi_value = optimal_values[state]
    pi_value = pi_values[state]
    value_differences.append(abs(vi_value - pi_value))

print(f"\n가치 함수 차이:")
print(f"  평균 절대 차이: {np.mean(value_differences):.6f}")
print(f"  최대 절대 차이: {np.max(value_differences):.6f}")

# 비교 시각화
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# 수렴 비교
axes[0].plot(convergence_history, label='Value Iteration', marker='o')
axes[0].set_xlabel('Iteration')
axes[0].set_ylabel('Max Value Change')
axes[0].set_title('Convergence Comparison')
axes[0].set_yscale('log')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 알고리즘 특성 비교
algorithms = ['Value Iteration', 'Policy Iteration']
iterations = [len(convergence_history), sum(eval_histories)]
colors = ['skyblue', 'lightcoral']

bars = axes[1].bar(algorithms, iterations, color=colors, alpha=0.8)
axes[1].set_ylabel('Total Iterations')
axes[1].set_title('Total Iterations Comparison')

for bar, iter_count in zip(bars, iterations):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(iter_count), ha='center', va='bottom')

plt.tight_layout()
plt.show()

# =====================================================
# 8. 실전 에이전트 구현 및 평가
# =====================================================

class RLAgent:
    """강화학습 에이전트"""
    
    def __init__(self, states: List[State], actions: List[Action]):
        self.states = states
        self.actions = actions
        self.policy = None
        self.value_function = None
        
    def set_policy(self, policy: Dict[State, Action]):
        """정책 설정"""
        self.policy = policy
        
    def select_action(self, state: State) -> Action:
        """행동 선택"""
        if self.policy and state in self.policy:
            return self.policy[state]
        else:
            return random.choice(self.actions)
    
    def evaluate_policy(self, env: GridWorld, num_episodes: int = 100, max_steps: int = 100) -> Dict[str, float]:
        """정책 평가"""
        total_rewards = []
        episode_lengths = []
        success_count = 0
        
        for episode in range(num_episodes):
            state = env.reset()
            episode_reward = 0
            steps = 0
            
            for step in range(max_steps):
                action = self.select_action(state)
                next_state, reward, done = env.step(action)
                
                episode_reward += reward
                steps += 1
                
                if done:
                    if (next_state.row, next_state.col) in env.goal_states:
                        success_count += 1
                    break
                
                state = next_state
            
            total_rewards.append(episode_reward)
            episode_lengths.append(steps)
        
        results = {
            'mean_reward': np.mean(total_rewards),
            'std_reward': np.std(total_rewards),
            'mean_episode_length': np.mean(episode_lengths),
            'success_rate': success_count / num_episodes
        }
        
        return results, total_rewards, episode_lengths

print("\n8. 실전 에이전트 구현 및 평가")
print("-" * 35)

# 에이전트 생성 및 정책 설정
agent = RLAgent(grid_world.states, grid_world.actions)
agent.set_policy(optimal_policy)

# 정책 평가
results, rewards, lengths = agent.evaluate_policy(grid_world, num_episodes=1000)

print("최적 정책 성능:")
for metric, value in results.items():
    print(f"  {metric}: {value:.3f}")

# 성능 시각화
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# 보상 분포
axes[0].hist(rewards, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
axes[0].set_xlabel('Episode Reward')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Reward Distribution')
axes[0].axvline(np.mean(rewards), color='red', linestyle='--', 
               label=f'Mean: {np.mean(rewards):.2f}')
axes[0].legend()

# 에피소드 길이 분포
axes[1].hist(lengths, bins=30, alpha=0.7, color='lightgreen', edgecolor='black')
axes[1].set_xlabel('Episode Length')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Episode Length Distribution')
axes[1].axvline(np.mean(lengths), color='red', linestyle='--', 
               label=f'Mean: {np.mean(lengths):.2f}')
axes[1].legend()

# 시간에 따른 성능 (이동 평균)
window_size = 50
moving_avg_rewards = pd.Series(rewards).rolling(window=window_size).mean()
axes[2].plot(moving_avg_rewards, color='blue', alpha=0.8)
axes[2].set_xlabel('Episode')
axes[2].set_ylabel('Moving Average Reward')
axes[2].set_title(f'Learning Progress (Window={window_size})')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# =====================================================
# 9. 에이전트 행동 시뮬레이션
# =====================================================

print("\n9. 에이전트 행동 시뮬레이션")
print("-" * 30)

def simulate_episode(agent: RLAgent, env: GridWorld, max_steps: int = 20, visualize: bool = True) -> List[Tuple[State, Action, float]]:
    """에피소드 시뮬레이션"""
    state = env.reset()
    trajectory = []
    
    print("에피소드 시뮬레이션:")
    print(f"시작 상태: ({state.row}, {state.col})")
    
    for step in range(max_steps):
        action = agent.select_action(state)
        next_state, reward, done = env.step(action)
        
        trajectory.append((state, action, reward))
        
        print(f"Step {step + 1}: ({state.row},{state.col}) -> {action.name} -> ({next_state.row},{next_state.col}), Reward: {reward:.2f}")
        
        if done:
            print(f"에피소드 종료! 총 {step + 1} 스텝")
            if (next_state.row, next_state.col) in env.goal_states:
                print("목표 달성! 🎉")
            elif (next_state.row, next_state.col) in env.trap_states:
                print("함정에 빠짐... 💀")
            break
        
        state = next_state
    
    return trajectory

# 시뮬레이션 실행
trajectory = simulate_episode(agent, grid_world, max_steps=20)

# 궤적 시각화
def visualize_trajectory(env: GridWorld, trajectory: List[Tuple[State, Action, float]]):
    """궤적 시각화"""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 그리드 그리기
    for r in range(env.height + 1):
        ax.axhline(r, color='black', linewidth=1)
    for c in range(env.width + 1):
        ax.axvline(c, color='black', linewidth=1)
    
    # 환경 요소 그리기
    for r in range(env.height):
        for c in range(env.width):
            if (r, c) in env.walls:
                ax.add_patch(plt.Rectangle((c, env.height-1-r), 1, 1, color='black'))
            elif (r, c) in env.goal_states:
                ax.add_patch(plt.Rectangle((c, env.height-1-r), 1, 1, color='green', alpha=0.7))
                ax.text(c+0.5, env.height-1-r+0.5, 'G', ha='center', va='center', fontsize=16, fontweight='bold')
            elif (r, c) in env.trap_states:
                ax.add_patch(plt.Rectangle((c, env.height-1-r), 1, 1, color='red', alpha=0.7))
                ax.text(c+0.5, env.height-1-r+0.5, 'T', ha='center', va='center', fontsize=16, fontweight='bold')
    
    # 궤적 그리기
    for i, (state, action, reward) in enumerate(trajectory):
        x, y = state.col + 0.5, env.height - 1 - state.row + 0.5
        
        # 상태 표시
        circle = plt.Circle((x, y), 0.3, color='blue', alpha=0.6)
        ax.add_patch(circle)
        ax.text(x, y, str(i), ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        
        # 화살표 그리기 (다음 상태가 있는 경우)
        if i < len(trajectory) - 1:
            next_state = trajectory[i+1][0] if i+1 < len(trajectory) else None
            if next_state:
                next_x, next_y = next_state.col + 0.5, env.height - 1 - next_state.row + 0.5
                ax.annotate('', xy=(next_x, next_y), xytext=(x, y),
                           arrowprops=dict(arrowstyle='->', lw=2, color='orange', alpha=0.8))
    
    ax.set_xlim(0, env.width)
    ax.set_ylim(0, env.height)
    ax.set_aspect('equal')
    ax.set_title('Agent Trajectory')
    ax.set_xticks(range(env.width+1))
    ax.set_yticks(range(env.height+1))
    
    plt.tight_layout()
    plt.show()

# 궤적 시각화
visualize_trajectory(grid_world, trajectory)

# =====================================================
# Week 13 총정리
# =====================================================

print("\n" + "="*60)
print("Week 13: Reinforcement Learning Basics and MDP 완료!")
print("="*60)

summary = """
이번 주차에서 학습한 내용:

1. 강화학습 기본 개념:
   - Agent, Environment, State, Action, Reward
   - 마르코프 성질과 MDP 정의
   - 전이 확률과 보상 함수

2. 가치 함수와 벨만 방정식:
   - 상태 가치 함수 V^π(s)
   - 행동 가치 함수 Q^π(s,a)
   - 벨만 기댓값 방정식
   - 벨만 최적성 방정식

3. 정책 (Policy):
   - 결정론적 정책 vs 확률적 정책
   - ε-탐욕 정책
   - 최적 정책

4. Dynamic Programming:
   - Value Iteration (가치 반복)
   - Policy Iteration (정책 반복)
   - 수렴성과 계산 복잡도

5. 그리드 월드 환경:
   - 환경 설계와 구현
   - 시각화 및 분석
   - 에이전트 평가

6. 실전 응용:
   - 에이전트 구현
   - 정책 평가 지표
   - 궤적 분석

다음 주차에서는 Model-Free 강화학습 (Q-Learning, SARSA)에 대해 학습합니다.
"""

print(summary)