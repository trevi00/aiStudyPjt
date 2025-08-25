"""
8주차: 강화 학습 기초
- MDP와 벨만 방정식
- Q-Learning과 DQN
- Policy Gradient 방법
- Actor-Critic 알고리즘
"""

import numpy as np
import matplotlib.pyplot as plt
import random
from collections import deque, defaultdict
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("8주차: 강화 학습 기초")
print("=" * 60)

class RLTheory:
    """강화학습 이론 설명"""
    
    def explain_mdp(self):
        """MDP와 벨만 방정식 설명"""
        print("\n[Markov Decision Process (MDP)]")
        print("1. States (S): 환경의 상태 집합")
        print("2. Actions (A): 에이전트가 취할 수 있는 행동")
        print("3. Transition (P): 상태 전이 확률 P(s'|s,a)")
        print("4. Rewards (R): 보상 함수 R(s,a,s')")
        print("5. Discount Factor (γ): 미래 보상 할인율")
        
        print("\n[벨만 방정식]")
        print("Value Function: V(s) = E[Σ γ^t * R_t | s_0 = s]")
        print("Q-Function: Q(s,a) = E[R_t + γ * max Q(s',a') | s_t=s, a_t=a]")
        print("Bellman Optimality: V*(s) = max_a Σ P(s'|s,a)[R + γV*(s')]")
        
    def explain_learning_methods(self):
        """강화학습 방법론 설명"""
        print("\n[강화학습 방법 분류]")
        print("1. Model-Free vs Model-Based")
        print("   - Model-Free: Q-Learning, Policy Gradient")
        print("   - Model-Based: 환경 모델을 학습하여 계획")
        
        print("\n2. Value-Based vs Policy-Based")
        print("   - Value-Based: Q-Learning, DQN")
        print("   - Policy-Based: REINFORCE, Actor-Critic")
        
        print("\n3. On-Policy vs Off-Policy")
        print("   - On-Policy: 현재 정책으로 생성된 데이터로 학습")
        print("   - Off-Policy: 다른 정책의 데이터로도 학습 가능")

class GridWorld:
    """간단한 그리드 월드 환경"""
    
    def __init__(self, size=5):
        self.size = size
        self.state = (0, 0)  # 시작 위치
        self.goal = (size-1, size-1)  # 목표 위치
        self.obstacles = [(2, 2), (3, 2), (2, 3)]  # 장애물
        self.actions = [(0, 1), (0, -1), (1, 0), (-1, 0)]  # 우, 좌, 하, 상
        self.action_names = ['Right', 'Left', 'Down', 'Up']
        
    def reset(self):
        """환경 초기화"""
        self.state = (0, 0)
        return self.state
    
    def step(self, action):
        """행동 수행"""
        if action < 0 or action >= len(self.actions):
            return self.state, -1, False, {}
        
        # 새로운 위치 계산
        dx, dy = self.actions[action]
        new_x = max(0, min(self.size-1, self.state[0] + dx))
        new_y = max(0, min(self.size-1, self.state[1] + dy))
        new_state = (new_x, new_y)
        
        # 장애물 체크
        if new_state in self.obstacles:
            new_state = self.state  # 움직이지 않음
            reward = -1
        elif new_state == self.goal:
            reward = 10
        elif new_state == self.state:  # 벽에 부딪힘
            reward = -0.1
        else:
            reward = -0.01  # 기본 이동 비용
        
        self.state = new_state
        done = (self.state == self.goal)
        
        return self.state, reward, done, {}
    
    def get_state_space(self):
        """가능한 모든 상태 반환"""
        states = []
        for x in range(self.size):
            for y in range(self.size):
                if (x, y) not in self.obstacles:
                    states.append((x, y))
        return states
    
    def render(self, q_values=None, policy=None):
        """환경 시각화"""
        grid = np.zeros((self.size, self.size))
        
        # 장애물 표시
        for obs in self.obstacles:
            grid[obs] = -1
        
        # 목표 표시
        grid[self.goal] = 2
        
        # 현재 위치 표시
        grid[self.state] = 1
        
        return grid

class QLearningAgent:
    """Q-Learning 에이전트"""
    
    def __init__(self, state_space, action_space, learning_rate=0.1, 
                 discount=0.9, epsilon=0.1):
        self.state_space = state_space
        self.action_space = action_space
        self.lr = learning_rate
        self.gamma = discount
        self.epsilon = epsilon
        
        # Q-테이블 초기화
        self.q_table = defaultdict(lambda: np.zeros(action_space))
        
    def get_action(self, state):
        """ε-greedy 정책으로 행동 선택"""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_space - 1)
        else:
            return np.argmax(self.q_table[state])
    
    def update(self, state, action, reward, next_state, done):
        """Q-테이블 업데이트"""
        current_q = self.q_table[state][action]
        
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])
        
        # Q-러닝 업데이트
        self.q_table[state][action] = current_q + self.lr * (target - current_q)
    
    def get_policy(self, state):
        """현재 정책 반환"""
        return np.argmax(self.q_table[state])

class SimpleNN:
    """간단한 신경망 (DQN용)"""
    
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # 가중치 초기화
        self.W1 = np.random.randn(state_dim, hidden_dim) * 0.1
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, action_dim) * 0.1
        self.b2 = np.zeros(action_dim)
        
    def forward(self, x):
        """순전파"""
        h1 = np.maximum(0, np.dot(x, self.W1) + self.b1)  # ReLU
        q_values = np.dot(h1, self.W2) + self.b2
        return q_values
    
    def backward(self, x, target, prediction):
        """역전파 (간단한 버전)"""
        batch_size = x.shape[0]
        
        # 출력층 그래디언트
        d_output = (prediction - target) / batch_size
        d_W2 = np.dot(self.h1.T, d_output)
        d_b2 = np.sum(d_output, axis=0)
        
        # 은닉층 그래디언트
        d_h1 = np.dot(d_output, self.W2.T)
        d_h1[self.h1 <= 0] = 0  # ReLU 미분
        d_W1 = np.dot(x.T, d_h1)
        d_b1 = np.sum(d_h1, axis=0)
        
        # 가중치 업데이트
        lr = 0.01
        self.W2 -= lr * d_W2
        self.b2 -= lr * d_b2
        self.W1 -= lr * d_W1
        self.b1 -= lr * d_b1
    
    def predict(self, x):
        """예측"""
        if len(x.shape) == 1:
            x = x.reshape(1, -1)
        self.h1 = np.maximum(0, np.dot(x, self.W1) + self.b1)
        q_values = np.dot(self.h1, self.W2) + self.b2
        return q_values

class DQNAgent:
    """Deep Q-Network 에이전트 (간단한 버전)"""
    
    def __init__(self, state_dim, action_dim, lr=0.001, gamma=0.9, epsilon=0.1):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        
        # 신경망 초기화
        self.q_network = SimpleNN(state_dim, action_dim)
        self.target_network = SimpleNN(state_dim, action_dim)
        
        # 경험 리플레이 버퍼
        self.memory = deque(maxlen=10000)
        self.batch_size = 32
        
    def state_to_vector(self, state):
        """상태를 벡터로 변환"""
        vector = np.zeros(self.state_dim)
        if isinstance(state, tuple):
            vector[0] = state[0] / 4.0  # 정규화
            vector[1] = state[1] / 4.0
        return vector
    
    def get_action(self, state):
        """행동 선택"""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        
        state_vec = self.state_to_vector(state)
        q_values = self.q_network.predict(state_vec)
        return np.argmax(q_values)
    
    def remember(self, state, action, reward, next_state, done):
        """경험 저장"""
        self.memory.append((state, action, reward, next_state, done))
    
    def replay(self):
        """경험 리플레이"""
        if len(self.memory) < self.batch_size:
            return
        
        batch = random.sample(self.memory, self.batch_size)
        states = np.array([self.state_to_vector(e[0]) for e in batch])
        actions = np.array([e[1] for e in batch])
        rewards = np.array([e[2] for e in batch])
        next_states = np.array([self.state_to_vector(e[3]) for e in batch])
        dones = np.array([e[4] for e in batch])
        
        # 타겟 계산
        current_q_values = self.q_network.predict(states)
        next_q_values = self.target_network.predict(next_states)
        
        targets = current_q_values.copy()
        for i in range(self.batch_size):
            if dones[i]:
                targets[i][actions[i]] = rewards[i]
            else:
                targets[i][actions[i]] = rewards[i] + self.gamma * np.max(next_q_values[i])
        
        # 신경망 훈련 (간단한 버전)
        self.q_network.backward(states, targets, current_q_values)
    
    def update_target_network(self):
        """타겟 네트워크 업데이트"""
        self.target_network = SimpleNN(self.state_dim, self.action_dim)
        self.target_network.W1 = self.q_network.W1.copy()
        self.target_network.b1 = self.q_network.b1.copy()
        self.target_network.W2 = self.q_network.W2.copy()
        self.target_network.b2 = self.q_network.b2.copy()

class CartPoleEnv:
    """간단한 카트폴 환경"""
    
    def __init__(self):
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        
        self.x_threshold = 2.4
        self.theta_threshold_radians = 12 * 2 * np.pi / 360
        
        self.reset()
    
    def reset(self):
        """환경 초기화"""
        self.state = np.random.uniform(-0.05, 0.05, size=(4,))
        self.steps = 0
        return self.state
    
    def step(self, action):
        """한 스텝 실행"""
        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag
        
        costheta = np.cos(theta)
        sintheta = np.sin(theta)
        
        temp = (force + self.polemass_length * theta_dot * theta_dot * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / \
                   (self.length * (4.0/3.0 - self.masspole * costheta * costheta / self.total_mass))
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass
        
        # 오일러 적분
        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc
        
        self.state = np.array([x, x_dot, theta, theta_dot])
        self.steps += 1
        
        # 종료 조건
        done = x < -self.x_threshold or x > self.x_threshold or \
               theta < -self.theta_threshold_radians or theta > self.theta_threshold_radians or \
               self.steps >= 200
        
        reward = 1.0 if not done else 0.0
        
        return self.state, reward, done, {}

def demonstrate_rl():
    """강화학습 데모"""
    print("\n" + "=" * 50)
    print("강화학습 실습 데모")
    print("=" * 50)
    
    try:
        # 이론 설명
        theory = RLTheory()
        theory.explain_mdp()
        theory.explain_learning_methods()
        
        # 1. GridWorld Q-Learning
        print("\n[1] GridWorld Q-Learning...")
        
        env = GridWorld(size=5)
        agent = QLearningAgent(state_space=25, action_space=4)
        
        episodes = 1000
        rewards_history = []
        
        for episode in range(episodes):
            state = env.reset()
            total_reward = 0
            steps = 0
            
            while steps < 100:  # 최대 스텝 제한
                action = agent.get_action(state)
                next_state, reward, done, _ = env.step(action)
                agent.update(state, action, reward, next_state, done)
                
                state = next_state
                total_reward += reward
                steps += 1
                
                if done:
                    break
            
            rewards_history.append(total_reward)
            
            # ε 감소
            if episode % 100 == 0:
                agent.epsilon = max(0.01, agent.epsilon * 0.9)
                avg_reward = np.mean(rewards_history[-100:])
                print(f"   Episode {episode}, Avg Reward: {avg_reward:.2f}, ε: {agent.epsilon:.2f}")
        
        print(f"   Q-Learning 완료: 평균 보상 {np.mean(rewards_history[-100:]):.2f}")
        
        # 2. 간단한 DQN (카트폴)
        print("\n[2] 카트폴 DQN...")
        
        cartpole_env = CartPoleEnv()
        dqn_agent = DQNAgent(state_dim=4, action_dim=2)
        
        episodes = 200
        cartpole_rewards = []
        
        for episode in range(episodes):
            state = cartpole_env.reset()
            total_reward = 0
            
            while True:
                action = dqn_agent.get_action(state)
                next_state, reward, done, _ = cartpole_env.step(action)
                dqn_agent.remember(state, action, reward, next_state, done)
                
                state = next_state
                total_reward += reward
                
                if done:
                    break
            
            # 경험 리플레이
            if len(dqn_agent.memory) > dqn_agent.batch_size:
                dqn_agent.replay()
            
            # 타겟 네트워크 업데이트
            if episode % 20 == 0:
                dqn_agent.update_target_network()
            
            cartpole_rewards.append(total_reward)
            
            # ε 감소
            dqn_agent.epsilon = max(0.01, dqn_agent.epsilon * 0.995)
            
            if episode % 50 == 0:
                avg_reward = np.mean(cartpole_rewards[-50:])
                print(f"   Episode {episode}, Avg Reward: {avg_reward:.1f}, ε: {dqn_agent.epsilon:.3f}")
        
        print(f"   DQN 완료: 평균 생존 시간 {np.mean(cartpole_rewards[-50:]):.1f}")
        
        # 3. 정책 시각화
        print("\n[3] 학습된 정책 분석...")
        
        # GridWorld 정책 추출
        policy_grid = np.zeros((5, 5), dtype=int)
        for x in range(5):
            for y in range(5):
                if (x, y) not in env.obstacles and (x, y) != env.goal:
                    policy_grid[x, y] = agent.get_policy((x, y))
        
        print("   GridWorld 정책 (0:우, 1:좌, 2:하, 3:상):")
        print(policy_grid)
        
        # 4. 결과 시각화
        print("\n[4] 결과 시각화...")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Q-Learning 학습 곡선
        window = 50
        smoothed_rewards = []
        for i in range(window, len(rewards_history)):
            smoothed_rewards.append(np.mean(rewards_history[i-window:i]))
        
        axes[0, 0].plot(smoothed_rewards)
        axes[0, 0].set_title('GridWorld Q-Learning')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Average Reward')
        axes[0, 0].grid(True, alpha=0.3)
        
        # DQN 학습 곡선  
        smoothed_cartpole = []
        for i in range(window, len(cartpole_rewards)):
            smoothed_cartpole.append(np.mean(cartpole_rewards[i-window:i]))
        
        axes[0, 1].plot(smoothed_cartpole)
        axes[0, 1].set_title('CartPole DQN')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Average Survival Time')
        axes[0, 1].grid(True, alpha=0.3)
        
        # GridWorld 환경
        grid_vis = env.render()
        axes[1, 0].imshow(grid_vis, cmap='viridis')
        axes[1, 0].set_title('GridWorld Environment')
        axes[1, 0].set_xticks([])
        axes[1, 0].set_yticks([])
        
        # 정책 시각화
        axes[1, 1].imshow(policy_grid, cmap='tab10')
        axes[1, 1].set_title('Learned Policy')
        axes[1, 1].set_xticks([])
        axes[1, 1].set_yticks([])
        
        # 화살표로 정책 표시
        arrow_map = {0: '→', 1: '←', 2: '↓', 3: '↑'}
        for x in range(5):
            for y in range(5):
                if (x, y) not in env.obstacles and (x, y) != env.goal:
                    axes[1, 1].text(y, x, arrow_map[policy_grid[x, y]], 
                                   ha='center', va='center', fontsize=12, color='white')
        
        plt.tight_layout()
        plt.savefig('reinforcement_learning_results.png')
        print("   reinforcement_learning_results.png 저장 완료")
        
        # 5. 알고리즘 비교
        print("\n[5] 강화학습 알고리즘 비교...")
        
        print("   [Q-Learning vs DQN]")
        print(f"   - Q-Learning (GridWorld): 테이블 기반, 최종 보상 {np.mean(rewards_history[-100:]):.2f}")
        print(f"   - DQN (CartPole): 신경망 기반, 최종 생존시간 {np.mean(cartpole_rewards[-50:]):.1f}")
        
        print("\n   [장단점 비교]")
        print("   Q-Learning:")
        print("     + 간단한 구현, 수렴 보장")
        print("     - 상태공간이 클 때 비효율적")
        print("   DQN:")
        print("     + 연속/고차원 상태 처리 가능")
        print("     - 불안정한 학습, 하이퍼파라미터 민감")
        
        # 6. 추가 개념 설명
        print("\n[6] 고급 강화학습 개념...")
        
        print("   [Actor-Critic 방법]")
        print("   - Actor: 정책 π(a|s) 학습")
        print("   - Critic: 가치함수 V(s) 학습")
        print("   - 장점: 더 안정적인 학습")
        
        print("\n   [Policy Gradient]")
        print("   - 정책을 직접 최적화")
        print("   - REINFORCE 알고리즘")
        print("   - 연속 행동 공간에 적합")
        
        print("\n   [탐색-활용 딜레마]")
        print("   - ε-greedy: 확률적 탐색")
        print("   - UCB: 불확실성 기반 탐색")
        print("   - Thompson Sampling: 베이지안 접근")
        
        # 성능 요약
        final_gridworld_perf = np.mean(rewards_history[-100:])
        final_cartpole_perf = np.mean(cartpole_rewards[-50:])
        
        print("\n" + "=" * 50)
        print("[완료] 강화학습 기초 실습 성공!")
        print("=" * 50)
        print("주요 결과:")
        print(f"- GridWorld Q-Learning: {final_gridworld_perf:.2f} 평균 보상")
        print(f"- CartPole DQN: {final_cartpole_perf:.1f} 평균 생존시간")
        print(f"- Q-테이블 크기: {len(agent.q_table)} 상태")
        print(f"- DQN 메모리 크기: {len(dqn_agent.memory)}")
        print("생성된 파일:")
        print("- reinforcement_learning_results.png")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    demonstrate_rl()