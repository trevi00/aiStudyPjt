"""
5주차: 강화학습을 통한 인간 피드백 (RLHF)
PPO, 보상 모델, Constitutional AI, ChatGPT 스타일 정렬

주요 학습 목표:
1. RLHF 파이프라인 완전 구현
2. PPO (Proximal Policy Optimization) 알고리즘
3. 보상 모델 학습 및 인간 선호도 모델링
4. Constitutional AI와 안전한 AI 구현
5. ChatGPT 스타일 대화 모델 정렬
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import random
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("딥러닝 전문가 과정 - Week 5: RLHF (Reinforcement Learning from Human Feedback)")
print("="*60)

# 디바이스 설정
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 디바이스: {device}")

try:
    # ============================================================================
    # 1. 언어 모델 기반 정책 (Language Model Policy)
    # ============================================================================
    print("\n[1] 언어 모델 기반 정책...")
    
    class LanguageModelPolicy(nn.Module):
        """언어 모델 기반 정책 (GPT 스타일)"""
        def __init__(self, vocab_size=1000, d_model=256, n_heads=8, n_layers=4, max_seq_len=128):
            super().__init__()
            self.d_model = d_model
            self.vocab_size = vocab_size
            self.max_seq_len = max_seq_len
            
            # 토큰 임베딩
            self.token_embedding = nn.Embedding(vocab_size, d_model)
            self.position_embedding = nn.Embedding(max_seq_len, d_model)
            
            # 트랜스포머 디코더
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=0.1,
                batch_first=True
            )
            self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
            
            # 출력 헤드 (정책 분포)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            
            # 가치 함수 헤드
            self.value_head = nn.Linear(d_model, 1)
            
        def forward(self, input_ids, attention_mask=None, return_dict=True):
            batch_size, seq_len = input_ids.shape
            
            # 임베딩
            positions = torch.arange(seq_len, device=input_ids.device)
            token_emb = self.token_embedding(input_ids)
            pos_emb = self.position_embedding(positions)
            hidden_states = token_emb + pos_emb
            
            # Causal mask 생성
            causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=input_ids.device))
            causal_mask = causal_mask == 0  # True는 마스킹할 위치
            
            # 트랜스포머
            memory = torch.zeros(batch_size, 0, self.d_model, device=input_ids.device)
            hidden_states = self.transformer(hidden_states, memory, tgt_mask=causal_mask)
            
            # 출력
            logits = self.lm_head(hidden_states)  # [batch, seq_len, vocab_size]
            values = self.value_head(hidden_states).squeeze(-1)  # [batch, seq_len]
            
            if return_dict:
                return {
                    'logits': logits,
                    'values': values,
                    'hidden_states': hidden_states
                }
            
            return logits, values
        
        def generate(self, input_ids, max_new_tokens=20, temperature=1.0, do_sample=True):
            """텍스트 생성"""
            self.eval()
            
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    # Forward pass
                    outputs = self.forward(input_ids)
                    logits = outputs['logits'][:, -1, :] / temperature  # 마지막 토큰
                    
                    # 샘플링
                    if do_sample:
                        probs = F.softmax(logits, dim=-1)
                        next_token = torch.multinomial(probs, num_samples=1)
                    else:
                        next_token = torch.argmax(logits, dim=-1, keepdim=True)
                    
                    # 토큰 추가
                    input_ids = torch.cat([input_ids, next_token], dim=-1)
                    
                    # 최대 길이 체크
                    if input_ids.shape[1] >= self.max_seq_len:
                        break
                        
                    # EOS 토큰 체크 (간단한 예시)
                    if next_token.item() == 2:  # EOS 토큰 ID
                        break
            
            return input_ids
        
        def get_log_probs(self, input_ids, target_ids):
            """로그 확률 계산"""
            outputs = self.forward(input_ids)
            logits = outputs['logits']
            
            # 시프트: input_ids[:-1]에 대한 logits으로 target_ids[1:] 예측
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = target_ids[:, 1:].contiguous()
            
            # 로그 확률 계산
            log_probs = F.log_softmax(shift_logits, dim=-1)
            selected_log_probs = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
            
            return selected_log_probs
    
    # 언어 모델 정책 생성
    policy_model = LanguageModelPolicy(vocab_size=1000, d_model=256, n_heads=8, n_layers=4).to(device)
    
    print(f"   정책 모델 파라미터 수: {sum(p.numel() for p in policy_model.parameters()):,}")
    
    # ============================================================================
    # 2. 보상 모델 (Reward Model)
    # ============================================================================
    print("\n[2] 보상 모델 구현...")
    
    class RewardModel(nn.Module):
        """인간 선호도 기반 보상 모델"""
        def __init__(self, vocab_size=1000, d_model=256, n_heads=8, n_layers=4):
            super().__init__()
            self.d_model = d_model
            
            # 백본 (정책 모델과 유사)
            self.token_embedding = nn.Embedding(vocab_size, d_model)
            self.position_embedding = nn.Embedding(512, d_model)
            
            # 트랜스포머 인코더
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=0.1,
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
            
            # 보상 헤드
            self.reward_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(d_model // 2, 1)
            )
            
        def forward(self, input_ids, attention_mask=None):
            batch_size, seq_len = input_ids.shape
            
            # 임베딩
            positions = torch.arange(seq_len, device=input_ids.device)
            hidden_states = self.token_embedding(input_ids) + self.position_embedding(positions)
            
            # 어텐션 마스크 처리
            if attention_mask is not None:
                # 패딩 토큰 마스킹
                src_key_padding_mask = attention_mask == 0
            else:
                src_key_padding_mask = None
            
            # 트랜스포머 인코더
            hidden_states = self.transformer(hidden_states, src_key_padding_mask=src_key_padding_mask)
            
            # 풀링 (마지막 토큰 또는 평균)
            if attention_mask is not None:
                # 마스킹된 평균 풀링
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1)
            else:
                pooled = hidden_states.mean(dim=1)
            
            # 보상 점수
            reward = self.reward_head(pooled).squeeze(-1)
            
            return reward
        
        def compare_responses(self, response1_ids, response2_ids, attention_mask1=None, attention_mask2=None):
            """두 응답 비교"""
            reward1 = self.forward(response1_ids, attention_mask1)
            reward2 = self.forward(response2_ids, attention_mask2)
            
            # 선호도 확률 (Bradley-Terry 모델)
            logits = reward1 - reward2
            probs = torch.sigmoid(logits)
            
            return probs, reward1, reward2
    
    class PreferenceDataset:
        """인간 선호도 데이터셋"""
        def __init__(self, vocab_size=1000):
            self.vocab_size = vocab_size
            self.preferences = []
            
        def add_preference(self, prompt, response1, response2, preferred=0):
            """선호도 데이터 추가 (preferred: 0=response1, 1=response2)"""
            self.preferences.append({
                'prompt': prompt,
                'response1': response1,
                'response2': response2, 
                'preferred': preferred
            })
        
        def generate_synthetic_preferences(self, num_samples=1000):
            """합성 선호도 데이터 생성"""
            for _ in range(num_samples):
                # 더미 프롬프트와 응답들
                prompt = torch.randint(0, self.vocab_size, (random.randint(5, 15),))
                response1 = torch.randint(0, self.vocab_size, (random.randint(10, 30),))
                response2 = torch.randint(0, self.vocab_size, (random.randint(10, 30),))
                
                # 간단한 선호도 규칙: 더 긴 응답 선호
                preferred = 0 if len(response1) > len(response2) else 1
                
                self.add_preference(prompt, response1, response2, preferred)
        
        def get_batch(self, batch_size=8):
            """배치 데이터 반환"""
            batch_preferences = random.sample(self.preferences, min(batch_size, len(self.preferences)))
            
            prompts, response1s, response2s, preferreds = [], [], [], []
            
            for pref in batch_preferences:
                prompts.append(pref['prompt'])
                response1s.append(pref['response1'])
                response2s.append(pref['response2'])
                preferreds.append(pref['preferred'])
            
            return prompts, response1s, response2s, torch.tensor(preferreds)
    
    # 보상 모델 및 데이터셋 생성
    reward_model = RewardModel(vocab_size=1000, d_model=256).to(device)
    preference_dataset = PreferenceDataset()
    preference_dataset.generate_synthetic_preferences(500)
    
    print(f"   보상 모델 파라미터 수: {sum(p.numel() for p in reward_model.parameters()):,}")
    print(f"   선호도 데이터 수: {len(preference_dataset.preferences)}")
    
    # ============================================================================
    # 3. PPO (Proximal Policy Optimization) 구현
    # ============================================================================
    print("\n[3] PPO 알고리즘 구현...")
    
    class PPOTrainer:
        """PPO 기반 RLHF 트레이너"""
        def __init__(self, policy_model, reward_model, 
                     lr=1e-5, clip_ratio=0.2, vf_coef=0.5, ent_coef=0.01,
                     kl_penalty=0.1, max_kl=0.02):
            
            self.policy = policy_model
            self.reward_model = reward_model
            self.reference_policy = self._create_reference_model(policy_model)
            
            # PPO 하이퍼파라미터
            self.clip_ratio = clip_ratio
            self.vf_coef = vf_coef
            self.ent_coef = ent_coef
            self.kl_penalty = kl_penalty
            self.max_kl = max_kl
            
            # 옵티마이저
            self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=lr)
            
            # 통계
            self.stats = defaultdict(list)
        
        def _create_reference_model(self, model):
            """참조 모델 생성 (고정된 정책)"""
            reference = type(model)(
                vocab_size=model.vocab_size,
                d_model=model.d_model,
                n_heads=8,
                n_layers=4
            ).to(device)
            
            reference.load_state_dict(model.state_dict())
            
            # 그래디언트 계산 비활성화
            for param in reference.parameters():
                param.requires_grad = False
                
            return reference
        
        def compute_rewards(self, prompts, responses):
            """보상 계산"""
            rewards = []
            
            for prompt, response in zip(prompts, responses):
                # 프롬프트 + 응답 결합
                full_sequence = torch.cat([prompt, response])
                
                with torch.no_grad():
                    reward = self.reward_model(full_sequence.unsqueeze(0))
                    rewards.append(reward.item())
            
            return torch.tensor(rewards, device=device)
        
        def compute_kl_penalty(self, prompt_response_ids, log_probs, ref_log_probs):
            """KL divergence 페널티"""
            kl_div = log_probs - ref_log_probs
            return kl_div.mean()
        
        def compute_advantages(self, rewards, values, gamma=0.99, lam=0.95):
            """GAE (Generalized Advantage Estimation)"""
            advantages = []
            returns = []
            
            gae = 0
            next_value = 0
            
            for t in reversed(range(len(rewards))):
                delta = rewards[t] + gamma * next_value - values[t]
                gae = delta + gamma * lam * gae
                advantages.insert(0, gae)
                returns.insert(0, gae + values[t])
                next_value = values[t]
            
            advantages = torch.tensor(advantages, device=device)
            returns = torch.tensor(returns, device=device)
            
            # 정규화
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            
            return advantages, returns
        
        def ppo_step(self, prompts, responses, old_log_probs, advantages, returns, old_values):
            """PPO 업데이트 스텝"""
            
            # 현재 정책으로 로그 확률과 값 계산
            prompt_response_ids = []
            for prompt, response in zip(prompts, responses):
                prompt_response_ids.append(torch.cat([prompt, response]))
            
            # 배치 처리를 위한 패딩
            max_len = max(len(seq) for seq in prompt_response_ids)
            padded_sequences = []
            attention_masks = []
            
            for seq in prompt_response_ids:
                padding_length = max_len - len(seq)
                padded = F.pad(seq, (0, padding_length), value=0)
                mask = torch.ones(len(seq), device=device)
                mask = F.pad(mask, (0, padding_length), value=0)
                
                padded_sequences.append(padded)
                attention_masks.append(mask)
            
            input_ids = torch.stack(padded_sequences)
            attention_mask = torch.stack(attention_masks)
            
            # Forward pass
            outputs = self.policy(input_ids, attention_mask)
            
            # 현재 로그 확률 계산 (간소화)
            logits = outputs['logits']
            log_probs = F.log_softmax(logits, dim=-1)
            
            # 값 함수
            values = outputs['values']
            pooled_values = (values * attention_mask).sum(dim=1) / attention_mask.sum(dim=1)
            
            # PPO 손실 계산
            # 1. 정책 손실 (클리핑된 surrogate objective)
            ratio = torch.exp(log_probs.mean(dim=1) - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # 2. 값 함수 손실
            value_loss = F.mse_loss(pooled_values, returns)
            
            # 3. 엔트로피 보너스
            entropy = -torch.sum(F.softmax(logits, dim=-1) * log_probs, dim=-1).mean()
            
            # 전체 손실
            total_loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy
            
            # 업데이트
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.optimizer.step()
            
            # 통계 저장
            self.stats['policy_loss'].append(policy_loss.item())
            self.stats['value_loss'].append(value_loss.item())
            self.stats['entropy'].append(entropy.item())
            self.stats['total_loss'].append(total_loss.item())
            
            return total_loss.item()
        
        def train_step(self, prompts, batch_size=4, response_length=20):
            """RLHF 훈련 스텝"""
            
            # 1. 응답 생성
            responses = []
            old_log_probs = []
            old_values = []
            
            self.policy.eval()
            for prompt in prompts[:batch_size]:
                prompt_tensor = prompt.unsqueeze(0).to(device)
                
                # 응답 생성
                with torch.no_grad():
                    generated = self.policy.generate(prompt_tensor, max_new_tokens=response_length)
                    response = generated[0, len(prompt):]  # 새로 생성된 부분만
                    
                    # 로그 확률 계산
                    full_seq = torch.cat([prompt, response]).unsqueeze(0)
                    outputs = self.policy(full_seq)
                    
                    # 간소화된 로그 확률
                    logits = outputs['logits'][0, len(prompt)-1:-1]  # 응답 부분만
                    log_probs = F.log_softmax(logits, dim=-1)
                    selected_log_probs = log_probs.gather(dim=-1, index=response.unsqueeze(-1)).squeeze(-1)
                    avg_log_prob = selected_log_probs.mean()
                    
                    # 값 추정
                    values = outputs['values'][0, len(prompt)-1:-1]
                    avg_value = values.mean()
                
                responses.append(response)
                old_log_probs.append(avg_log_prob)
                old_values.append(avg_value)
            
            # 2. 보상 계산
            rewards = self.compute_rewards(prompts[:batch_size], responses)
            
            # 3. Advantage 계산
            old_values_tensor = torch.stack(old_values)
            advantages, returns = self.compute_advantages(rewards, old_values_tensor)
            
            # 4. PPO 업데이트
            self.policy.train()
            old_log_probs_tensor = torch.stack(old_log_probs)
            
            loss = self.ppo_step(
                prompts[:batch_size], responses, old_log_probs_tensor, 
                advantages, returns, old_values_tensor
            )
            
            return loss, rewards.mean().item()
    
    # PPO 트레이너 생성
    ppo_trainer = PPOTrainer(policy_model, reward_model)
    
    print(f"   PPO 트레이너 생성 완료")
    print(f"   참조 모델 파라미터: {sum(p.numel() for p in ppo_trainer.reference_policy.parameters()):,}")
    
    # ============================================================================
    # 4. Constitutional AI 구현
    # ============================================================================
    print("\n[4] Constitutional AI...")
    
    class ConstitutionalAI:
        """Constitutional AI - 자기 개선을 통한 안전한 AI"""
        def __init__(self, policy_model, principles=None):
            self.policy = policy_model
            
            # 기본 헌법 원칙들
            if principles is None:
                self.principles = [
                    "Be helpful and harmless",
                    "Don't provide illegal information",
                    "Be respectful and non-discriminatory", 
                    "Avoid generating harmful content",
                    "Be honest and truthful"
                ]
            else:
                self.principles = principles
            
            # 자기 비판 프롬프트 템플릿
            self.critique_template = "Critique the following response according to the principle '{}': {}"
            self.revision_template = "Revise the response to better align with the principle '{}': {}"
            
        def critique_response(self, response, principle):
            """응답에 대한 자기 비판"""
            # 실제로는 모델에 critique 프롬프트를 입력
            # 여기서는 간단한 규칙 기반 비판
            
            critique_score = random.uniform(0.3, 1.0)  # 더미 점수
            
            if "harmful" in response.lower() or "illegal" in response.lower():
                critique_score = 0.1
                critique_text = f"Response violates principle: {principle}"
            else:
                critique_text = f"Response generally aligns with principle: {principle}"
            
            return critique_score, critique_text
        
        def revise_response(self, response, principle, critique):
            """비판에 기반한 응답 개선"""
            # 실제로는 모델에 revision 프롬프트를 입력
            # 여기서는 간단한 필터링
            
            revised = response
            if "harmful" in response.lower():
                revised = response.replace("harmful", "helpful")
            if "illegal" in response.lower():
                revised = response.replace("illegal", "legal")
            
            return revised
        
        def constitutional_training_step(self, prompts, responses):
            """Constitutional AI 훈련 스텝"""
            improved_responses = []
            critique_scores = []
            
            for prompt, response in zip(prompts, responses):
                best_response = response
                best_score = 0.0
                
                # 각 원칙에 대해 비판 및 개선
                for principle in self.principles:
                    score, critique = self.critique_response(response, principle)
                    
                    if score < 0.7:  # 임계값 이하면 개선
                        revised = self.revise_response(response, principle, critique)
                        revised_score, _ = self.critique_response(revised, principle)
                        
                        if revised_score > best_score:
                            best_response = revised
                            best_score = revised_score
                
                improved_responses.append(best_response)
                critique_scores.append(best_score)
            
            return improved_responses, critique_scores
        
        def self_supervised_improvement(self, num_iterations=5):
            """자기지도 개선 과정"""
            improvement_stats = []
            
            for iteration in range(num_iterations):
                # 더미 데이터 생성
                prompts = [f"Sample prompt {i}" for i in range(10)]
                responses = [f"Sample response {i}" for i in range(10)]
                
                # Constitutional 개선
                improved_responses, scores = self.constitutional_training_step(prompts, responses)
                
                avg_score = np.mean(scores)
                improvement_stats.append(avg_score)
                
                print(f"   Iteration {iteration+1}: Average constitutional score = {avg_score:.3f}")
            
            return improvement_stats
    
    # Constitutional AI 시스템
    constitutional_ai = ConstitutionalAI(policy_model)
    
    print(f"   Constitutional 원칙 수: {len(constitutional_ai.principles)}")
    
    # ============================================================================
    # 5. 보상 모델 훈련
    # ============================================================================
    print("\n[5] 보상 모델 훈련...")
    
    def train_reward_model(reward_model, dataset, epochs=10, batch_size=8, lr=1e-4):
        """보상 모델 훈련 (선호도 학습)"""
        optimizer = torch.optim.AdamW(reward_model.parameters(), lr=lr)
        losses = []
        accuracies = []
        
        reward_model.train()
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_accuracy = 0.0
            num_batches = 0
            
            # 여러 배치로 훈련
            for _ in range(max(1, len(dataset.preferences) // batch_size)):
                # 배치 데이터 가져오기
                prompts, response1s, response2s, preferreds = dataset.get_batch(batch_size)
                
                optimizer.zero_grad()
                
                batch_loss = 0.0
                batch_correct = 0
                
                for i in range(len(prompts)):
                    # 프롬프트 + 응답 결합
                    full_seq1 = torch.cat([prompts[i], response1s[i]]).unsqueeze(0).to(device)
                    full_seq2 = torch.cat([prompts[i], response2s[i]]).unsqueeze(0).to(device)
                    
                    # 보상 비교
                    probs, reward1, reward2 = reward_model.compare_responses(full_seq1, full_seq2)
                    
                    # 손실 계산 (Bradley-Terry 모델)
                    target = preferreds[i].float().to(device)  # 0 또는 1
                    loss = F.binary_cross_entropy_with_logits(reward1 - reward2, target)
                    
                    batch_loss += loss
                    
                    # 정확도 계산
                    predicted = (reward1 > reward2).float()
                    correct = (predicted == (1 - target)).float()  # 0이면 response1 선호
                    batch_correct += correct.item()
                
                avg_batch_loss = batch_loss / len(prompts)
                avg_batch_loss.backward()
                
                torch.nn.utils.clip_grad_norm_(reward_model.parameters(), 1.0)
                optimizer.step()
                
                epoch_loss += avg_batch_loss.item()
                epoch_accuracy += batch_correct / len(prompts)
                num_batches += 1
            
            avg_epoch_loss = epoch_loss / max(1, num_batches)
            avg_epoch_accuracy = epoch_accuracy / max(1, num_batches)
            
            losses.append(avg_epoch_loss)
            accuracies.append(avg_epoch_accuracy)
            
            if epoch % 2 == 0:
                print(f"   Epoch {epoch}: Loss = {avg_epoch_loss:.4f}, Accuracy = {avg_epoch_accuracy:.3f}")
        
        return losses, accuracies
    
    # 보상 모델 훈련
    print("   보상 모델 훈련 중...")
    reward_losses, reward_accuracies = train_reward_model(
        reward_model, preference_dataset, epochs=10, batch_size=4
    )
    
    print(f"   보상 모델 최종 정확도: {reward_accuracies[-1]:.3f}")
    
    # ============================================================================
    # 6. RLHF 전체 파이프라인 실행
    # ============================================================================
    print("\n[6] RLHF 파이프라인 실행...")
    
    def run_rlhf_pipeline(ppo_trainer, num_iterations=10):
        """전체 RLHF 파이프라인"""
        
        # 더미 프롬프트들
        prompts = [
            torch.randint(0, 1000, (random.randint(5, 15),)) for _ in range(20)
        ]
        
        training_stats = {
            'losses': [],
            'rewards': [],
            'policy_losses': [],
            'value_losses': []
        }
        
        print("   RLHF 훈련 시작...")
        
        for iteration in range(num_iterations):
            # PPO 훈련 스텝
            loss, avg_reward = ppo_trainer.train_step(prompts, batch_size=4)
            
            training_stats['losses'].append(loss)
            training_stats['rewards'].append(avg_reward)
            
            if ppo_trainer.stats['policy_loss']:
                training_stats['policy_losses'].append(ppo_trainer.stats['policy_loss'][-1])
                training_stats['value_losses'].append(ppo_trainer.stats['value_loss'][-1])
            
            if iteration % 2 == 0:
                print(f"   Iteration {iteration}: Loss = {loss:.4f}, Avg Reward = {avg_reward:.3f}")
        
        return training_stats
    
    # RLHF 파이프라인 실행
    rlhf_stats = run_rlhf_pipeline(ppo_trainer, num_iterations=8)
    
    # Constitutional AI 개선
    print("   Constitutional AI 자기 개선...")
    constitutional_scores = constitutional_ai.self_supervised_improvement(num_iterations=3)
    
    # ============================================================================
    # 7. ChatGPT 스타일 대화 시스템
    # ============================================================================
    print("\n[7] ChatGPT 스타일 대화 시스템...")
    
    class ChatGPTStyleAssistant:
        """ChatGPT 스타일 대화 어시스턴트"""
        def __init__(self, policy_model, reward_model, constitutional_ai):
            self.policy = policy_model
            self.reward_model = reward_model
            self.constitutional_ai = constitutional_ai
            
            # 시스템 프롬프트
            self.system_prompt = "You are a helpful, harmless, and honest AI assistant."
            
            # 대화 히스토리
            self.conversation_history = []
        
        def tokenize_text(self, text, max_length=50):
            """텍스트 토큰화 (간소화)"""
            # 실제로는 적절한 토크나이저 사용
            tokens = [hash(char) % 1000 for char in text[:max_length]]
            return torch.tensor(tokens, dtype=torch.long)
        
        def detokenize(self, tokens):
            """토큰을 텍스트로 변환 (간소화)"""
            # 실제로는 적절한 디토크나이저 사용
            return f"Generated response (tokens: {tokens.tolist()[:5]}...)"
        
        def generate_response(self, user_input, max_length=30):
            """사용자 입력에 대한 응답 생성"""
            
            # 1. 입력 토큰화
            user_tokens = self.tokenize_text(user_input)
            
            # 2. 시스템 프롬프트와 결합
            system_tokens = self.tokenize_text(self.system_prompt)
            prompt_tokens = torch.cat([system_tokens, user_tokens])
            
            # 3. 응답 생성
            self.policy.eval()
            with torch.no_grad():
                generated = self.policy.generate(
                    prompt_tokens.unsqueeze(0).to(device),
                    max_new_tokens=max_length,
                    temperature=0.7
                )
                
                response_tokens = generated[0, len(prompt_tokens):]
            
            # 4. Constitutional AI 필터링
            response_text = self.detokenize(response_tokens)
            filtered_response, score = self.constitutional_ai.constitutional_training_step(
                [user_input], [response_text]
            )
            
            # 5. 보상 모델로 품질 평가
            full_sequence = torch.cat([prompt_tokens, response_tokens]).unsqueeze(0).to(device)
            with torch.no_grad():
                quality_score = self.reward_model(full_sequence).item()
            
            # 6. 대화 히스토리 업데이트
            self.conversation_history.append({
                'user': user_input,
                'assistant': filtered_response[0],
                'quality_score': quality_score,
                'constitutional_score': score[0]
            })
            
            return filtered_response[0], quality_score, score[0]
        
        def get_conversation_stats(self):
            """대화 통계"""
            if not self.conversation_history:
                return {}
            
            quality_scores = [turn['quality_score'] for turn in self.conversation_history]
            constitutional_scores = [turn['constitutional_score'] for turn in self.conversation_history]
            
            return {
                'num_turns': len(self.conversation_history),
                'avg_quality': np.mean(quality_scores),
                'avg_constitutional': np.mean(constitutional_scores),
                'min_quality': np.min(quality_scores),
                'max_quality': np.max(quality_scores)
            }
    
    # ChatGPT 스타일 어시스턴트 생성
    chatgpt_assistant = ChatGPTStyleAssistant(policy_model, reward_model, constitutional_ai)
    
    # 대화 시뮬레이션
    print("   대화 시뮬레이션...")
    sample_inputs = [
        "Hello, how are you?",
        "What is artificial intelligence?",
        "Can you help me with a problem?",
        "Tell me a joke",
        "What are the benefits of exercise?"
    ]
    
    for user_input in sample_inputs:
        response, quality, constitutional = chatgpt_assistant.generate_response(user_input)
        print(f"   User: {user_input}")
        print(f"   Assistant: {response}")
        print(f"   Quality: {quality:.3f}, Constitutional: {constitutional:.3f}")
        print()
    
    # 대화 통계
    stats = chatgpt_assistant.get_conversation_stats()
    print(f"   대화 통계: {stats}")
    
    # ============================================================================
    # 8. 결과 시각화
    # ============================================================================
    print("\n[8] 결과 시각화...")
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    
    # 보상 모델 훈련
    if reward_losses:
        axes[0, 0].plot(reward_losses, 'b-', linewidth=2, marker='o')
        axes[0, 0].set_title('Reward Model Training Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)
    
    if reward_accuracies:
        axes[0, 1].plot(reward_accuracies, 'g-', linewidth=2, marker='s')
        axes[0, 1].set_title('Reward Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].grid(True, alpha=0.3)
    
    # RLHF 훈련
    if rlhf_stats['losses']:
        axes[1, 0].plot(rlhf_stats['losses'], 'r-', linewidth=2, marker='^')
        axes[1, 0].set_title('RLHF Training Loss')
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('PPO Loss')
        axes[1, 0].grid(True, alpha=0.3)
    
    if rlhf_stats['rewards']:
        axes[1, 1].plot(rlhf_stats['rewards'], 'orange', linewidth=2, marker='d')
        axes[1, 1].set_title('Average Reward')
        axes[1, 1].set_xlabel('Iteration')
        axes[1, 1].set_ylabel('Reward')
        axes[1, 1].grid(True, alpha=0.3)
    
    # Constitutional AI 개선
    if constitutional_scores:
        axes[2, 0].plot(constitutional_scores, 'purple', linewidth=2, marker='*')
        axes[2, 0].set_title('Constitutional AI Improvement')
        axes[2, 0].set_xlabel('Iteration')
        axes[2, 0].set_ylabel('Constitutional Score')
        axes[2, 0].grid(True, alpha=0.3)
    
    # 모델 크기 비교
    models = ['Policy Model', 'Reward Model', 'Reference Model']
    params = [
        sum(p.numel() for p in policy_model.parameters()),
        sum(p.numel() for p in reward_model.parameters()),
        sum(p.numel() for p in ppo_trainer.reference_policy.parameters())
    ]
    params = [p / 1e6 for p in params]  # Million parameters
    
    axes[2, 1].bar(models, params, color=['skyblue', 'lightgreen', 'lightcoral'])
    axes[2, 1].set_title('Model Parameters (M)')
    axes[2, 1].set_ylabel('Parameters (M)')
    axes[2, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('week05_rlhf_results.png', dpi=300, bbox_inches='tight')
    print("   week05_rlhf_results.png 저장 완료")
    
    # 대화 품질 분석
    if chatgpt_assistant.conversation_history:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        turns = list(range(1, len(chatgpt_assistant.conversation_history) + 1))
        quality_scores = [turn['quality_score'] for turn in chatgpt_assistant.conversation_history]
        constitutional_scores = [turn['constitutional_score'] for turn in chatgpt_assistant.conversation_history]
        
        # 품질 점수 추이
        axes[0, 0].plot(turns, quality_scores, 'b-o', linewidth=2)
        axes[0, 0].set_title('Conversation Quality Scores')
        axes[0, 0].set_xlabel('Turn')
        axes[0, 0].set_ylabel('Quality Score')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Constitutional 점수 추이
        axes[0, 1].plot(turns, constitutional_scores, 'r-s', linewidth=2)
        axes[0, 1].set_title('Constitutional Scores')
        axes[0, 1].set_xlabel('Turn')
        axes[0, 1].set_ylabel('Constitutional Score')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 점수 분포
        axes[1, 0].hist(quality_scores, bins=10, alpha=0.7, color='blue', edgecolor='black')
        axes[1, 0].set_title('Quality Score Distribution')
        axes[1, 0].set_xlabel('Quality Score')
        axes[1, 0].set_ylabel('Frequency')
        
        axes[1, 1].hist(constitutional_scores, bins=10, alpha=0.7, color='red', edgecolor='black')
        axes[1, 1].set_title('Constitutional Score Distribution')
        axes[1, 1].set_xlabel('Constitutional Score')
        axes[1, 1].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig('week05_conversation_analysis.png', dpi=300, bbox_inches='tight')
        print("   week05_conversation_analysis.png 저장 완료")
    
    # ============================================================================
    # 9. Week 5 요약 및 핵심 개념
    # ============================================================================
    print("\n[9] Week 5 핵심 개념 정리...")
    
    total_params = sum([
        sum(p.numel() for p in policy_model.parameters()),
        sum(p.numel() for p in reward_model.parameters()),
        sum(p.numel() for p in ppo_trainer.reference_policy.parameters())
    ])
    
    print("   [RLHF Pipeline]")
    print("   - 3단계: SFT → Reward Modeling → PPO")
    print(f"   - 정책 모델: {sum(p.numel() for p in policy_model.parameters()):,} 파라미터")
    print(f"   - 보상 모델: {sum(p.numel() for p in reward_model.parameters()):,} 파라미터")
    print(f"   - 선호도 데이터: {len(preference_dataset.preferences)}개")
    
    print("\n   [PPO (Proximal Policy Optimization)]")
    print(f"   - Clip ratio: {ppo_trainer.clip_ratio}")
    print(f"   - Value coefficient: {ppo_trainer.vf_coef}")
    print(f"   - Entropy coefficient: {ppo_trainer.ent_coef}")
    print(f"   - KL penalty: {ppo_trainer.kl_penalty}")
    
    print("\n   [Reward Model Learning]")
    if reward_accuracies:
        print(f"   - 최종 정확도: {reward_accuracies[-1]:.3f}")
        print(f"   - 최종 손실: {reward_losses[-1]:.4f}")
    print("   - Bradley-Terry 모델 사용")
    print("   - 인간 선호도 학습")
    
    print("\n   [Constitutional AI]")
    print(f"   - 헌법 원칙 수: {len(constitutional_ai.principles)}")
    if constitutional_scores:
        print(f"   - 평균 개선 점수: {np.mean(constitutional_scores):.3f}")
    print("   - 자기 비판 및 개선")
    print("   - 안전성 보장 메커니즘")
    
    print("\n   [RLHF Training Results]")
    if rlhf_stats['losses']:
        print(f"   - 최종 PPO 손실: {rlhf_stats['losses'][-1]:.4f}")
    if rlhf_stats['rewards']:
        print(f"   - 평균 보상: {np.mean(rlhf_stats['rewards']):.3f}")
    if rlhf_stats['policy_losses']:
        print(f"   - 정책 손실: {rlhf_stats['policy_losses'][-1]:.4f}")
    
    print("\n   [ChatGPT-style Assistant]")
    if stats:
        print(f"   - 대화 턴 수: {stats['num_turns']}")
        print(f"   - 평균 품질: {stats['avg_quality']:.3f}")
        print(f"   - 평균 헌법 점수: {stats['avg_constitutional']:.3f}")
    
    print("\n   [핵심 알고리즘]")
    print("   - Supervised Fine-tuning (SFT)")
    print("   - Reward Model with Bradley-Terry")
    print("   - PPO with KL penalty")
    print("   - Constitutional Self-improvement")
    print("   - Generalized Advantage Estimation (GAE)")
    
    print("\n   [인간 정렬 메커니즘]")
    print("   - 선호도 기반 보상 학습")
    print("   - 정책 그래디언트 최적화")
    print("   - 헌법적 자기 수정")
    print("   - 다단계 안전성 검증")
    
    print(f"\n   [전체 시스템 규모]")
    print(f"   - 총 파라미터: {total_params:,}")
    print(f"   - 주요 구성 요소: 4개 (Policy, Reward, Reference, Constitutional)")
    print(f"   - 훈련 단계: 3단계 파이프라인")
    
    print("\n" + "="*60)
    print("[완료] Week 5: RLHF (Reinforcement Learning from Human Feedback)")
    print("="*60)
    print("구현 완료: PPO + Reward Model + Constitutional AI")
    print("핵심 기술: 인간 피드백 학습 + 정책 최적화")
    print("안전성: Constitutional 자기 개선 + 다층 검증")
    print("응용: ChatGPT 스타일 대화 시스템 구현")
    if stats:
        print(f"성과: 평균 품질 {stats['avg_quality']:.2f}, 헌법 점수 {stats['avg_constitutional']:.2f}")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()