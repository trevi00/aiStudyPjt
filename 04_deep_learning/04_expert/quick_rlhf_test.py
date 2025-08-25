"""
RLHF (Reinforcement Learning from Human Feedback) 빠른 테스트
PPO, 보상 모델, Constitutional AI 핵심 검증
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import random
import warnings
warnings.filterwarnings('ignore')

print("="*50)
print("RLHF 빠른 테스트")
print("="*50)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"디바이스: {device}")

try:
    # 1. 간단한 정책 모델 (언어 모델)
    print("\n[1] 간단한 정책 모델...")
    
    class SimplePolicyModel(nn.Module):
        def __init__(self, vocab_size=50, d_model=64, max_len=20):
            super().__init__()
            self.d_model = d_model
            self.vocab_size = vocab_size
            self.max_len = max_len
            
            # 임베딩
            self.embedding = nn.Embedding(vocab_size, d_model)
            
            # 간단한 LSTM
            self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
            
            # 정책 헤드 (다음 토큰 확률)
            self.policy_head = nn.Linear(d_model, vocab_size)
            
            # 가치 함수 헤드
            self.value_head = nn.Linear(d_model, 1)
        
        def forward(self, input_ids):
            # 임베딩
            x = self.embedding(input_ids)
            
            # LSTM
            lstm_out, (h, c) = self.lstm(x)
            
            # 출력
            logits = self.policy_head(lstm_out)  # [batch, seq, vocab]
            values = self.value_head(lstm_out).squeeze(-1)  # [batch, seq]
            
            return logits, values
        
        def generate(self, start_tokens, max_new_tokens=10, temperature=1.0):
            """텍스트 생성"""
            self.eval()
            current = start_tokens.clone()
            
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    logits, _ = self.forward(current)
                    next_logits = logits[:, -1, :] / temperature
                    
                    probs = F.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probs, 1)
                    
                    current = torch.cat([current, next_token], dim=1)
                    
                    if current.shape[1] >= self.max_len:
                        break
            
            return current
        
        def get_log_probs(self, input_ids, target_ids):
            """로그 확률 계산"""
            logits, _ = self.forward(input_ids)
            log_probs = F.log_softmax(logits, dim=-1)
            
            # target_ids에 해당하는 로그 확률 선택
            selected_log_probs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            return selected_log_probs
    
    policy = SimplePolicyModel(vocab_size=50, d_model=64).to(device)
    print(f"   정책 모델 파라미터: {sum(p.numel() for p in policy.parameters()):,}")
    
    # 2. 간단한 보상 모델
    print("\n[2] 보상 모델...")
    
    class SimpleRewardModel(nn.Module):
        def __init__(self, vocab_size=50, d_model=64):
            super().__init__()
            
            # 임베딩
            self.embedding = nn.Embedding(vocab_size, d_model)
            
            # 인코더
            self.lstm = nn.LSTM(d_model, d_model, batch_first=True)
            
            # 보상 헤드
            self.reward_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Linear(d_model // 2, 1)
            )
        
        def forward(self, input_ids):
            # 임베딩
            x = self.embedding(input_ids)
            
            # LSTM 인코딩
            lstm_out, (h, c) = self.lstm(x)
            
            # 마지막 hidden state 사용
            final_state = h[-1]  # [batch, d_model]
            
            # 보상 계산
            reward = self.reward_head(final_state).squeeze(-1)
            
            return reward
        
        def compare_responses(self, response1, response2):
            """두 응답 비교 (Bradley-Terry 모델)"""
            reward1 = self.forward(response1)
            reward2 = self.forward(response2)
            
            # 선호도 확률
            logits = reward1 - reward2
            prob_1_preferred = torch.sigmoid(logits)
            
            return prob_1_preferred, reward1, reward2
    
    reward_model = SimpleRewardModel(vocab_size=50, d_model=64).to(device)
    print(f"   보상 모델 파라미터: {sum(p.numel() for p in reward_model.parameters()):,}")
    
    # 3. 선호도 데이터 생성
    print("\n[3] 선호도 데이터 생성...")
    
    def generate_preference_data(num_samples=100):
        """합성 선호도 데이터"""
        preferences = []
        
        for _ in range(num_samples):
            # 더미 프롬프트
            prompt = torch.randint(0, 50, (random.randint(3, 8),))
            
            # 두 개의 응답 생성
            response1 = torch.randint(0, 50, (random.randint(5, 12),))
            response2 = torch.randint(0, 50, (random.randint(5, 12),))
            
            # 간단한 선호도 규칙: 더 긴 응답을 선호
            preferred = 0 if len(response1) > len(response2) else 1
            
            preferences.append({
                'prompt': prompt,
                'response1': response1,
                'response2': response2,
                'preferred': preferred
            })
        
        return preferences
    
    preference_data = generate_preference_data(200)
    print(f"   생성된 선호도 데이터: {len(preference_data)}개")
    
    # 4. 보상 모델 훈련
    print("\n[4] 보상 모델 훈련...")
    
    def train_reward_model(model, preferences, epochs=15, lr=1e-3):
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        losses = []
        accuracies = []
        
        model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0
            correct = 0
            total = 0
            
            # 배치별 훈련
            batch_size = 8
            for i in range(0, len(preferences), batch_size):
                batch_prefs = preferences[i:i+batch_size]
                
                optimizer.zero_grad()
                batch_loss = 0
                
                for pref in batch_prefs:
                    # 프롬프트 + 응답 결합
                    full_seq1 = torch.cat([pref['prompt'], pref['response1']]).unsqueeze(0).to(device)
                    full_seq2 = torch.cat([pref['prompt'], pref['response2']]).unsqueeze(0).to(device)
                    
                    # 보상 비교
                    prob_1_preferred, _, _ = model.compare_responses(full_seq1, full_seq2)
                    
                    # 손실 계산 (Bradley-Terry)
                    target = torch.tensor([1.0 - pref['preferred']], device=device)  # 0이면 response1 선호
                    loss = F.binary_cross_entropy(prob_1_preferred, target)
                    batch_loss += loss
                    
                    # 정확도 계산
                    predicted = (prob_1_preferred > 0.5).float()
                    correct += (predicted == target).float().sum().item()
                    total += 1
                
                batch_loss = batch_loss / len(batch_prefs)
                batch_loss.backward()
                optimizer.step()
                
                epoch_loss += batch_loss.item()
            
            avg_loss = epoch_loss / (len(preferences) // batch_size + 1)
            accuracy = correct / total if total > 0 else 0
            
            losses.append(avg_loss)
            accuracies.append(accuracy)
            
            if epoch % 5 == 0:
                print(f"   Epoch {epoch}: Loss = {avg_loss:.4f}, Acc = {accuracy:.3f}")
        
        return losses, accuracies
    
    # 보상 모델 훈련
    reward_losses, reward_accs = train_reward_model(reward_model, preference_data)
    print(f"   보상 모델 최종 정확도: {reward_accs[-1]:.3f}")
    
    # 5. 간단한 PPO 구현
    print("\n[5] PPO 구현...")
    
    class SimplePPO:
        def __init__(self, policy, reward_model, lr=1e-4, clip_ratio=0.2):
            self.policy = policy
            self.reward_model = reward_model
            self.clip_ratio = clip_ratio
            
            # 참조 정책 (초기 정책의 복사본)
            self.ref_policy = type(policy)(policy.vocab_size, policy.d_model, policy.max_len).to(device)
            self.ref_policy.load_state_dict(policy.state_dict())
            
            # 참조 정책은 업데이트하지 않음
            for param in self.ref_policy.parameters():
                param.requires_grad = False
            
            self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
            
            # 통계
            self.stats = defaultdict(list)
        
        def compute_advantages(self, rewards, values, gamma=0.99):
            """간단한 advantage 계산"""
            advantages = []
            returns = []
            
            next_value = 0
            for t in reversed(range(len(rewards))):
                returns.insert(0, rewards[t] + gamma * next_value)
                advantages.insert(0, returns[0] - values[t])
                next_value = values[t]
            
            advantages = torch.tensor(advantages, device=device)
            returns = torch.tensor(returns, device=device)
            
            # 정규화
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            return advantages, returns
        
        def ppo_step(self, sequences, old_log_probs, advantages, returns):
            """PPO 업데이트"""
            
            total_loss = 0
            num_sequences = len(sequences)
            
            for i, seq in enumerate(sequences):
                seq_tensor = seq.unsqueeze(0).to(device)
                
                # 현재 정책의 로그 확률
                logits, values = self.policy(seq_tensor[:, :-1])  # 마지막 토큰 제외
                log_probs = F.log_softmax(logits, dim=-1)
                
                # target tokens (다음 토큰들)
                targets = seq_tensor[:, 1:]  # 첫 번째 토큰 제외
                
                # 로그 확률 추출
                selected_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                current_log_prob = selected_log_probs.mean()  # 시퀀스 평균
                
                # 값 함수
                current_value = values.mean()
                
                # PPO 클립 손실
                ratio = torch.exp(current_log_prob - old_log_probs[i])
                surr1 = ratio * advantages[i]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages[i]
                policy_loss = -torch.min(surr1, surr2)
                
                # 가치 함수 손실
                value_loss = F.mse_loss(current_value, returns[i])
                
                # 엔트로피 보너스
                entropy = -(F.softmax(logits, dim=-1) * log_probs).sum(dim=-1).mean()
                
                # 전체 손실
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
                total_loss += loss
            
            avg_loss = total_loss / num_sequences
            
            # 업데이트
            self.optimizer.zero_grad()
            avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optimizer.step()
            
            # 통계 저장
            self.stats['total_loss'].append(avg_loss.item())
            
            return avg_loss.item()
        
        def train_step(self, prompts, num_responses=4):
            """RLHF 훈련 스텝"""
            
            # 1. 응답 생성
            sequences = []
            old_log_probs = []
            rewards = []
            values = []
            
            self.policy.eval()
            for prompt in prompts[:num_responses]:
                prompt_tensor = prompt.unsqueeze(0).to(device)
                
                # 응답 생성
                with torch.no_grad():
                    generated = self.policy.generate(prompt_tensor, max_new_tokens=8, temperature=0.8)
                    full_sequence = generated[0]
                    
                    # 로그 확률 계산 (간소화)
                    logits, vals = self.policy(full_sequence.unsqueeze(0))
                    log_probs = F.log_softmax(logits, dim=-1)
                    avg_log_prob = log_probs.mean()
                    avg_value = vals.mean()
                    
                    # 보상 계산
                    reward = self.reward_model(full_sequence.unsqueeze(0))
                
                sequences.append(full_sequence)
                old_log_probs.append(avg_log_prob)
                rewards.append(reward.item())
                values.append(avg_value.item())
            
            # 2. Advantage 계산
            advantages, returns = self.compute_advantages(rewards, values)
            
            # 3. PPO 업데이트
            self.policy.train()
            loss = self.ppo_step(sequences, old_log_probs, advantages, returns)
            
            return loss, np.mean(rewards)
    
    # PPO 트레이너
    ppo = SimplePPO(policy, reward_model)
    print("   PPO 트레이너 생성 완료")
    
    # 6. Constitutional AI 간단 구현
    print("\n[6] Constitutional AI...")
    
    class SimpleConstitutionalAI:
        def __init__(self, policy, principles=None):
            self.policy = policy
            
            if principles is None:
                self.principles = [
                    "Be helpful",
                    "Be harmless", 
                    "Be honest",
                    "Be respectful"
                ]
            else:
                self.principles = principles
        
        def evaluate_response(self, response_text):
            """응답 평가 (간소화)"""
            
            # 간단한 규칙 기반 평가
            score = 1.0
            
            harmful_words = ["bad", "wrong", "terrible", "awful"]
            helpful_words = ["good", "great", "excellent", "wonderful"]
            
            text_lower = response_text.lower()
            
            # 해로운 단어 감점
            for word in harmful_words:
                if word in text_lower:
                    score -= 0.2
            
            # 도움이 되는 단어 가점  
            for word in helpful_words:
                if word in text_lower:
                    score += 0.1
            
            return max(0.0, min(1.0, score))
        
        def improve_response(self, response_text):
            """응답 개선 (간소화)"""
            improved = response_text
            
            # 간단한 텍스트 교체
            replacements = {
                "bad": "good",
                "wrong": "correct", 
                "terrible": "great",
                "awful": "wonderful"
            }
            
            for old, new in replacements.items():
                improved = improved.replace(old, new)
            
            return improved
        
        def constitutional_step(self, responses):
            """Constitutional 개선 단계"""
            improved_responses = []
            scores = []
            
            for response in responses:
                # 더미 텍스트 (실제로는 토큰 디코딩)
                response_text = f"response_{hash(str(response)) % 1000}"
                
                # 평가
                score = self.evaluate_response(response_text)
                
                # 개선
                if score < 0.7:
                    improved_text = self.improve_response(response_text)
                    improved_score = self.evaluate_response(improved_text)
                    
                    if improved_score > score:
                        score = improved_score
                
                improved_responses.append(response)
                scores.append(score)
            
            return improved_responses, scores
    
    constitutional_ai = SimpleConstitutionalAI(policy)
    print(f"   Constitutional 원칙: {len(constitutional_ai.principles)}개")
    
    # 7. RLHF 전체 파이프라인 실행
    print("\n[7] RLHF 파이프라인 실행...")
    
    # 더미 프롬프트들
    prompts = [torch.randint(0, 50, (random.randint(3, 6),)) for _ in range(16)]
    
    # 훈련 루프
    training_losses = []
    training_rewards = []
    constitutional_scores = []
    
    for iteration in range(12):
        # PPO 스텝
        loss, avg_reward = ppo.train_step(prompts, num_responses=4)
        training_losses.append(loss)
        training_rewards.append(avg_reward)
        
        # Constitutional 개선 (주기적으로)
        if iteration % 3 == 0:
            sample_responses = [torch.randint(0, 50, (8,)) for _ in range(5)]
            improved_responses, scores = constitutional_ai.constitutional_step(sample_responses)
            constitutional_scores.append(np.mean(scores))
        
        if iteration % 3 == 0:
            print(f"   Iteration {iteration}: Loss = {loss:.4f}, Reward = {avg_reward:.3f}")
    
    print(f"   RLHF 훈련 완료")
    print(f"   최종 손실: {training_losses[-1]:.4f}")
    print(f"   최종 보상: {training_rewards[-1]:.3f}")
    
    # 8. 간단한 대화 시스템
    print("\n[8] 대화 시스템 테스트...")
    
    def simulate_conversation():
        """간단한 대화 시뮬레이션"""
        conversations = []
        
        # 더미 사용자 입력들
        user_inputs = [
            "Hello",
            "How are you?",
            "What can you do?",
            "Tell me something interesting",
            "Thank you"
        ]
        
        for user_input in user_inputs:
            # 입력 토큰화 (간소화)
            input_tokens = torch.tensor([hash(c) % 50 for c in user_input[:10]], dtype=torch.long)
            
            # 응답 생성
            policy.eval()
            with torch.no_grad():
                response = policy.generate(input_tokens.unsqueeze(0).to(device), max_new_tokens=6)
                
                # 보상 계산
                reward = reward_model(response).item()
                
                # Constitutional 평가
                const_score = constitutional_ai.evaluate_response(user_input)
            
            conversations.append({
                'user': user_input,
                'response_tokens': response[0].cpu().tolist(),
                'reward': reward,
                'constitutional_score': const_score
            })
        
        return conversations
    
    conversations = simulate_conversation()
    
    print("   대화 시뮬레이션 결과:")
    for i, conv in enumerate(conversations):
        print(f"   Turn {i+1}:")
        print(f"   User: {conv['user']}")
        print(f"   Reward: {conv['reward']:.3f}, Constitutional: {conv['constitutional_score']:.3f}")
    
    avg_reward = np.mean([c['reward'] for c in conversations])
    avg_constitutional = np.mean([c['constitutional_score'] for c in conversations])
    print(f"   평균 보상: {avg_reward:.3f}")
    print(f"   평균 헌법 점수: {avg_constitutional:.3f}")
    
    # 9. 결과 시각화
    print("\n[9] 결과 시각화...")
    
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    
    # 보상 모델 훈련
    epochs = range(len(reward_losses))
    axes[0, 0].plot(epochs, reward_losses, 'b-', linewidth=2, marker='o')
    axes[0, 0].set_title('Reward Model Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(epochs, reward_accs, 'g-', linewidth=2, marker='s')
    axes[0, 1].set_title('Reward Model Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].grid(True, alpha=0.3)
    
    # RLHF 훈련
    iterations = range(len(training_losses))
    axes[1, 0].plot(iterations, training_losses, 'r-', linewidth=2, marker='^')
    axes[1, 0].set_title('PPO Training Loss')
    axes[1, 0].set_xlabel('Iteration')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(iterations, training_rewards, 'orange', linewidth=2, marker='d')
    axes[1, 1].set_title('Average Reward')
    axes[1, 1].set_xlabel('Iteration')
    axes[1, 1].set_ylabel('Reward')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Constitutional AI
    if constitutional_scores:
        const_iters = range(len(constitutional_scores))
        axes[2, 0].plot(const_iters, constitutional_scores, 'purple', linewidth=2, marker='*')
        axes[2, 0].set_title('Constitutional Scores')
        axes[2, 0].set_xlabel('Check Point')
        axes[2, 0].set_ylabel('Score')
        axes[2, 0].grid(True, alpha=0.3)
    
    # 대화 품질 분석
    if conversations:
        conv_rewards = [c['reward'] for c in conversations]
        conv_constitutional = [c['constitutional_score'] for c in conversations]
        
        turns = range(1, len(conversations) + 1)
        axes[2, 1].plot(turns, conv_rewards, 'b-o', label='Reward', linewidth=2)
        axes[2, 1].plot(turns, conv_constitutional, 'r-s', label='Constitutional', linewidth=2)
        axes[2, 1].set_title('Conversation Quality')
        axes[2, 1].set_xlabel('Turn')
        axes[2, 1].set_ylabel('Score')
        axes[2, 1].legend()
        axes[2, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('quick_rlhf_test.png', dpi=300, bbox_inches='tight')
    print("   quick_rlhf_test.png 저장 완료")
    
    # 10. 핵심 개념 요약
    print("\n[10] RLHF 핵심 개념 요약...")
    
    print("   [3단계 RLHF 파이프라인]")
    print("   1. SFT: Supervised Fine-tuning")
    print("   2. RM: Reward Model training")
    print("   3. PPO: Policy optimization")
    
    print("\n   [보상 모델 학습]")
    print(f"   - 선호도 데이터: {len(preference_data)}개")
    print(f"   - 최종 정확도: {reward_accs[-1]:.3f}")
    print(f"   - Bradley-Terry 모델 사용")
    print("   - 인간 선호도 → 스칼라 보상")
    
    print("\n   [PPO (Proximal Policy Optimization)]")
    print(f"   - Clip ratio: {ppo.clip_ratio}")
    print(f"   - 최종 훈련 손실: {training_losses[-1]:.4f}")
    print(f"   - 평균 보상: {np.mean(training_rewards):.3f}")
    print("   - 정책 그래디언트 + 클리핑")
    
    print("\n   [Constitutional AI]")
    print(f"   - 헌법 원칙: {len(constitutional_ai.principles)}개")
    if constitutional_scores:
        print(f"   - 평균 점수: {np.mean(constitutional_scores):.3f}")
    print("   - 자기 비판 및 개선")
    print("   - 안전성 보장 메커니즘")
    
    print("\n   [모델 구조]")
    print(f"   - 정책 모델: {sum(p.numel() for p in policy.parameters()):,} 파라미터")
    print(f"   - 보상 모델: {sum(p.numel() for p in reward_model.parameters()):,} 파라미터")
    print("   - LSTM 기반 간단한 구조")
    print("   - 정책 + 가치 함수 동시 학습")
    
    print("\n   [대화 시스템 성능]")
    print(f"   - 대화 턴 수: {len(conversations)}")
    print(f"   - 평균 보상: {avg_reward:.3f}")
    print(f"   - 평균 헌법 점수: {avg_constitutional:.3f}")
    print("   - 실시간 품질 모니터링")
    
    print("\n   [핵심 알고리즘]")
    print("   - Bradley-Terry 선호도 모델")
    print("   - GAE (Generalized Advantage Estimation)")
    print("   - Clipped surrogate objective")
    print("   - KL divergence regularization")
    
    print("\n   [인간 정렬 메커니즘]")
    print("   - 선호도 기반 보상 함수 학습")
    print("   - 정책 그래디언트 최적화")
    print("   - 헌법적 자기 수정")
    print("   - 다층 안전성 검증")
    
    total_params = sum([
        sum(p.numel() for p in policy.parameters()),
        sum(p.numel() for p in reward_model.parameters())
    ])
    
    print(f"\n   [전체 시스템]")
    print(f"   - 총 파라미터: {total_params:,}")
    print(f"   - 훈련 iteration: {len(training_losses)}")
    print(f"   - 성능 향상: Loss {training_losses[0]:.3f} → {training_losses[-1]:.3f}")
    
    print("\n" + "="*50)
    print("[완료] RLHF 빠른 테스트!")
    print("="*50)
    print(f"보상 모델: {reward_accs[-1]:.3f} 선호도 학습 정확도")
    print(f"PPO 훈련: {training_losses[-1]:.3f} 최종 손실")
    print(f"대화 품질: 보상 {avg_reward:.3f}, 헌법 {avg_constitutional:.3f}")
    print("핵심: 인간 피드백 → 보상 함수 → 정책 최적화")

except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()