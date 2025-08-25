"""
강화학습 빠른 테스트: Q-Learning과 간단한 환경
"""

import numpy as np
import matplotlib.pyplot as plt
import random
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("강화학습 기초 - Q-Learning 빠른 테스트")
print("=" * 50)

try:
    # 1. 간단한 환경: FrozenLake (간단 버전)
    print("\n[1] 간단한 FrozenLake 환경...")
    
    class SimpleFrozenLake:
        def __init__(self, size=4):
            self.size = size
            self.start = (0, 0)
            self.goal = (size-1, size-1)
            self.holes = [(1, 1), (1, 3), (2, 3), (3, 0)]  # 구멍 위치
            self.state = self.start
            self.actions = [(0, 1), (0, -1), (1, 0), (-1, 0)]  # 우, 좌, 하, 상
            
        def reset(self):
            self.state = self.start
            return self.state
        
        def step(self, action):
            # 미끄러운 얼음: 30% 확률로 랜덤 행동
            if random.random() < 0.3:
                action = random.randint(0, 3)
            
            # 새 위치 계산
            dx, dy = self.actions[action]
            new_x = max(0, min(self.size-1, self.state[0] + dx))
            new_y = max(0, min(self.size-1, self.state[1] + dy))
            self.state = (new_x, new_y)
            
            # 보상 및 종료 조건
            if self.state in self.holes:
                return self.state, -1, True, {}  # 구멍에 빠짐
            elif self.state == self.goal:
                return self.state, 1, True, {}   # 목표 도달
            else:
                return self.state, 0, False, {}  # 계속 진행
    
    env = SimpleFrozenLake()
    print(f"   환경 크기: {env.size}x{env.size}")
    print(f"   시작점: {env.start}, 목표: {env.goal}")
    print(f"   구멍 위치: {env.holes}")
    
    # 2. Q-Learning 에이전트
    print("\n[2] Q-Learning 에이전트...")
    
    class SimpleQLearning:
        def __init__(self, lr=0.1, gamma=0.9, epsilon=0.1):
            self.lr = lr
            self.gamma = gamma
            self.epsilon = epsilon
            self.q_table = defaultdict(lambda: np.zeros(4))
        
        def get_action(self, state):
            if random.random() < self.epsilon:
                return random.randint(0, 3)  # 탐색
            return np.argmax(self.q_table[state])  # 활용
        
        def update(self, state, action, reward, next_state, done):
            current_q = self.q_table[state][action]
            if done:
                target = reward
            else:
                target = reward + self.gamma * np.max(self.q_table[next_state])
            
            self.q_table[state][action] += self.lr * (target - current_q)
    
    agent = SimpleQLearning()
    print(f"   학습률: {agent.lr}, 할인율: {agent.gamma}, 탐색률: {agent.epsilon}")
    
    # 3. 훈련
    print("\n[3] Q-Learning 훈련...")
    
    episodes = 2000
    rewards_history = []
    success_rate = []
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        
        while steps < 100:  # 최대 100스텝
            action = agent.get_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            
            state = next_state
            total_reward += reward
            steps += 1
            
            if done:
                break
        
        rewards_history.append(total_reward)
        
        # 성공률 계산 (최근 100 에피소드)
        if episode >= 100:
            recent_rewards = rewards_history[-100:]
            success_count = sum(1 for r in recent_rewards if r > 0)
            success_rate.append(success_count / 100)
        
        # 탐색률 감소
        if episode % 100 == 0:
            agent.epsilon = max(0.01, agent.epsilon * 0.9)
            if episode >= 100:
                print(f"   Episode {episode}: 성공률 {success_rate[-1]:.2%}, ε: {agent.epsilon:.3f}")
    
    final_success_rate = success_rate[-1] if success_rate else 0
    print(f"   훈련 완료: 최종 성공률 {final_success_rate:.2%}")
    
    # 4. 학습된 정책 분석
    print("\n[4] 학습된 정책 분석...")
    
    # Q-테이블 크기
    print(f"   학습된 상태 수: {len(agent.q_table)}")
    
    # 각 상태의 최적 행동
    action_names = ['Right', 'Left', 'Down', 'Up']
    policy = {}
    
    print("   최적 정책:")
    for state in agent.q_table:
        best_action = np.argmax(agent.q_table[state])
        policy[state] = best_action
        q_values = agent.q_table[state]
        print(f"     {state}: {action_names[best_action]} (Q-values: {q_values})")
    
    # 5. 정책 테스트
    print("\n[5] 학습된 정책 테스트...")
    
    # 탐색 없이 테스트 (epsilon=0)
    test_agent = SimpleQLearning()
    test_agent.q_table = agent.q_table
    test_agent.epsilon = 0  # 탐색 안 함
    
    test_episodes = 100
    test_rewards = []
    
    for _ in range(test_episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        
        while steps < 100:
            action = test_agent.get_action(state)
            state, reward, done, _ = env.step(action)
            total_reward += reward
            steps += 1
            
            if done:
                break
        
        test_rewards.append(total_reward)
    
    test_success_rate = sum(1 for r in test_rewards if r > 0) / test_episodes
    print(f"   테스트 성공률: {test_success_rate:.2%}")
    print(f"   평균 보상: {np.mean(test_rewards):.3f}")
    
    # 6. 간단한 밴딧 문제
    print("\n[6] Multi-Armed Bandit 문제...")
    
    class SimpleBandit:
        def __init__(self, n_arms=4):
            self.n_arms = n_arms
            # 각 팔의 실제 보상 확률 (숨겨짐)
            self.true_rewards = np.random.uniform(0.1, 0.9, n_arms)
            self.best_arm = np.argmax(self.true_rewards)
        
        def pull(self, arm):
            # 베르누이 보상
            return 1 if random.random() < self.true_rewards[arm] else 0
    
    # ε-greedy 밴딧 에이전트
    class EpsilonGreedyBandit:
        def __init__(self, n_arms, epsilon=0.1):
            self.n_arms = n_arms
            self.epsilon = epsilon
            self.q_values = np.zeros(n_arms)  # 추정 가치
            self.counts = np.zeros(n_arms)    # 선택 횟수
        
        def select_arm(self):
            if random.random() < self.epsilon:
                return random.randint(0, self.n_arms-1)  # 탐색
            return np.argmax(self.q_values)  # 활용
        
        def update(self, arm, reward):
            self.counts[arm] += 1
            # 증분 평균 업데이트
            self.q_values[arm] += (reward - self.q_values[arm]) / self.counts[arm]
    
    bandit = SimpleBandit()
    bandit_agent = EpsilonGreedyBandit(4)
    
    print(f"   실제 보상 확률: {bandit.true_rewards}")
    print(f"   최적 팔: {bandit.best_arm}")
    
    # 밴딧 훈련
    bandit_steps = 1000
    bandit_rewards = []
    optimal_selections = []
    
    for step in range(bandit_steps):
        arm = bandit_agent.select_arm()
        reward = bandit.pull(arm)
        bandit_agent.update(arm, reward)
        
        bandit_rewards.append(reward)
        optimal_selections.append(1 if arm == bandit.best_arm else 0)
    
    # 밴딧 결과
    avg_reward = np.mean(bandit_rewards)
    optimal_rate = np.mean(optimal_selections)
    
    print(f"   평균 보상: {avg_reward:.3f}")
    print(f"   최적 선택률: {optimal_rate:.2%}")
    print(f"   학습된 Q-values: {bandit_agent.q_values}")
    
    # 7. 결과 시각화
    print("\n[7] 결과 시각화...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # FrozenLake 학습 곡선
    axes[0, 0].plot(success_rate)
    axes[0, 0].set_title('FrozenLake Success Rate')
    axes[0, 0].set_xlabel('Episode (x100)')
    axes[0, 0].set_ylabel('Success Rate')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 보상 히스토리 (스무딩)
    window = 100
    if len(rewards_history) > window:
        smoothed = []
        for i in range(window, len(rewards_history)):
            smoothed.append(np.mean(rewards_history[i-window:i]))
        axes[0, 1].plot(smoothed)
    axes[0, 1].set_title('Average Reward (Smoothed)')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Reward')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 밴딧 학습 과정
    cumulative_reward = np.cumsum(bandit_rewards) / np.arange(1, len(bandit_rewards)+1)
    axes[1, 0].plot(cumulative_reward)
    axes[1, 0].axhline(y=np.max(bandit.true_rewards), color='r', linestyle='--', 
                      label='Optimal')
    axes[1, 0].set_title('Bandit Cumulative Average Reward')
    axes[1, 0].set_xlabel('Steps')
    axes[1, 0].set_ylabel('Average Reward')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 밴딧 Q-values vs True values
    x = np.arange(4)
    width = 0.35
    axes[1, 1].bar(x - width/2, bandit.true_rewards, width, label='True Values', alpha=0.7)
    axes[1, 1].bar(x + width/2, bandit_agent.q_values, width, label='Learned Q-values', alpha=0.7)
    axes[1, 1].set_title('Bandit: True vs Learned Values')
    axes[1, 1].set_xlabel('Arm')
    axes[1, 1].set_ylabel('Value')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('quick_rl_test.png')
    print("   quick_rl_test.png 저장 완료")
    
    # 8. 강화학습 핵심 개념 요약
    print("\n[8] 강화학습 핵심 개념 정리...")
    
    print("   [탐색 vs 활용 (Exploration vs Exploitation)]")
    print(f"   - 초기 ε: 0.1 → 최종 ε: {agent.epsilon:.3f}")
    print("   - 탐색을 통해 새로운 정보 획득")
    print("   - 활용을 통해 알려진 최선 선택")
    
    print("\n   [Q-Learning 특징]")
    print("   - Off-policy: 다른 정책 데이터로 학습 가능")
    print("   - Model-free: 환경 모델 없이 학습")
    print("   - 테이블 기반: 작은 상태공간에 적합")
    
    print("\n   [학습 성과]")
    print(f"   - FrozenLake 최종 성공률: {final_success_rate:.1%}")
    print(f"   - 학습된 상태 수: {len(agent.q_table)}")
    print(f"   - 밴딧 최적 선택률: {optimal_rate:.1%}")
    
    print("\n   [환경의 특성]")
    print("   - FrozenLake: 확률적 전이, 희소한 보상")
    print("   - Bandit: 상태 전이 없음, 즉시 보상")
    print("   - 둘 다 탐색-활용 딜레마 존재")
    
    # 알고리즘 분석
    q_table_size = len(agent.q_table)
    memory_usage = q_table_size * 4 * 8  # 4개 행동 × 8바이트
    
    print(f"\n   [계산 복잡도]")
    print(f"   - Q-테이블 크기: {q_table_size} 상태")
    print(f"   - 메모리 사용량: ~{memory_usage} 바이트")
    print(f"   - 업데이트 복잡도: O(1)")
    
    print("\n" + "=" * 50)
    print("[완료] 강화학습 기초 테스트 성공!")
    print("=" * 50)
    print("생성된 파일: quick_rl_test.png")
    print(f"FrozenLake 성공률: {final_success_rate:.1%}")
    print(f"Bandit 최적률: {optimal_rate:.1%}")
    print(f"핵심 구현: Q-Learning + ε-greedy + Multi-Armed Bandit")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()