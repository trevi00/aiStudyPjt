"""
1주차: 대규모 언어 모델 (Large Language Models)
GPT 계열 모델 구현 및 프롬프트 엔지니어링

주요 학습 목표:
1. GPT-2 아키텍처 완전 구현
2. 스케일링 법칙과 emergent abilities 이해
3. 인컨텍스트 학습과 퓨샷 학습
4. 프롬프트 엔지니어링 기법
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from transformers import GPT2Tokenizer
import warnings
warnings.filterwarnings('ignore')

print("="*60)
print("딥러닝 전문가 과정 - Week 1: Large Language Models")
print("="*60)

# GPU 설정
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"사용 디바이스: {device}")

try:
    # ============================================================================
    # 1. GPT-2 아키텍처 구현 (From Scratch)
    # ============================================================================
    print("\n[1] GPT-2 아키텍처 구현...")
    
    class MultiHeadSelfAttention(nn.Module):
        """멀티헤드 셀프 어텐션"""
        def __init__(self, d_model, n_heads, dropout=0.1):
            super().__init__()
            assert d_model % n_heads == 0
            
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            
            self.dropout = nn.Dropout(dropout)
            self.scale = 1.0 / np.sqrt(self.d_head)
        
        def forward(self, x, mask=None):
            batch_size, seq_len, d_model = x.size()
            
            # Query, Key, Value 계산
            q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
            k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
            v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
            
            # Attention 스코어 계산
            attention_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            
            # Causal mask 적용 (하위 삼각 마스크)
            if mask is None:
                mask = torch.tril(torch.ones(seq_len, seq_len)).to(x.device)
            
            attention_scores = attention_scores.masked_fill(mask == 0, float('-inf'))
            attention_weights = F.softmax(attention_scores, dim=-1)
            attention_weights = self.dropout(attention_weights)
            
            # Attention 적용
            out = torch.matmul(attention_weights, v)
            out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
            
            return self.out_proj(out), attention_weights
    
    class PositionalEncoding(nn.Module):
        """학습 가능한 위치 임베딩"""
        def __init__(self, max_len, d_model):
            super().__init__()
            self.pos_emb = nn.Embedding(max_len, d_model)
    
        def forward(self, x):
            seq_len = x.size(1)
            pos = torch.arange(seq_len, device=x.device)
            return self.pos_emb(pos)
    
    class TransformerBlock(nn.Module):
        """GPT-2 트랜스포머 블록"""
        def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
            super().__init__()
            self.attention = MultiHeadSelfAttention(d_model, n_heads, dropout)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            
            # Feed Forward Network
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Linear(d_ff, d_model),
                nn.Dropout(dropout)
            )
            
        def forward(self, x):
            # Pre-norm 구조
            attn_out, attn_weights = self.attention(self.norm1(x))
            x = x + attn_out
            
            ffn_out = self.ffn(self.norm2(x))
            x = x + ffn_out
            
            return x, attn_weights
    
    class GPT2Model(nn.Module):
        """GPT-2 모델"""
        def __init__(self, vocab_size, max_len=512, d_model=768, n_heads=12, 
                     n_layers=6, d_ff=None, dropout=0.1):
            super().__init__()
            if d_ff is None:
                d_ff = 4 * d_model
                
            self.d_model = d_model
            self.max_len = max_len
            
            # 임베딩 레이어
            self.token_emb = nn.Embedding(vocab_size, d_model)
            self.pos_enc = PositionalEncoding(max_len, d_model)
            self.dropout = nn.Dropout(dropout)
            
            # 트랜스포머 레이어들
            self.transformer_blocks = nn.ModuleList([
                TransformerBlock(d_model, n_heads, d_ff, dropout)
                for _ in range(n_layers)
            ])
            
            # 출력 레이어
            self.norm = nn.LayerNorm(d_model)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            
            # 가중치 초기화
            self.apply(self._init_weights)
            
        def _init_weights(self, module):
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        
        def forward(self, input_ids, attention_mask=None):
            batch_size, seq_len = input_ids.size()
            
            # 토큰 임베딩 + 위치 임베딩
            token_embeddings = self.token_emb(input_ids)
            pos_embeddings = self.pos_enc(input_ids)
            x = self.dropout(token_embeddings + pos_embeddings)
            
            # 트랜스포머 레이어들 통과
            attention_weights = []
            for block in self.transformer_blocks:
                x, attn_weights = block(x)
                attention_weights.append(attn_weights)
            
            # 최종 정규화 및 출력
            x = self.norm(x)
            logits = self.lm_head(x)
            
            return {
                'logits': logits,
                'attention_weights': attention_weights
            }
    
    # 모델 인스턴스 생성
    vocab_size = 1000  # 간단한 예시용
    model = GPT2Model(
        vocab_size=vocab_size,
        max_len=128,
        d_model=256,
        n_heads=8,
        n_layers=6,
        dropout=0.1
    ).to(device)
    
    # 모델 파라미터 수 계산
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"   총 파라미터 수: {total_params:,}")
    print(f"   학습 가능한 파라미터 수: {trainable_params:,}")
    print(f"   모델 크기: ~{total_params * 4 / 1024 / 1024:.1f} MB")
    
    # ============================================================================
    # 2. 스케일링 법칙 실험
    # ============================================================================
    print("\n[2] 스케일링 법칙 실험...")
    
    def create_scaling_models():
        """다양한 크기의 모델들 생성"""
        configs = [
            {"d_model": 128, "n_heads": 4, "n_layers": 3, "name": "Small"},
            {"d_model": 256, "n_heads": 8, "n_layers": 6, "name": "Medium"},
            {"d_model": 512, "n_heads": 8, "n_layers": 8, "name": "Large"},
        ]
        
        models = {}
        for config in configs:
            model = GPT2Model(
                vocab_size=vocab_size,
                max_len=64,
                d_model=config["d_model"],
                n_heads=config["n_heads"],
                n_layers=config["n_layers"]
            ).to(device)
            
            param_count = sum(p.numel() for p in model.parameters())
            models[config["name"]] = {
                "model": model,
                "params": param_count,
                "config": config
            }
            
        return models
    
    scaling_models = create_scaling_models()
    
    print("   모델 크기별 파라미터 수:")
    for name, info in scaling_models.items():
        print(f"   - {name}: {info['params']:,} parameters")
    
    # ============================================================================
    # 3. 토큰화 및 데이터 준비
    # ============================================================================
    print("\n[3] 토큰화 및 데이터 준비...")
    
    # 간단한 토크나이저 (실제로는 GPT2Tokenizer 사용)
    class SimpleTokenizer:
        def __init__(self, vocab_size=1000):
            self.vocab_size = vocab_size
            self.char_to_id = {}
            self.id_to_char = {}
            self.build_vocab()
        
        def build_vocab(self):
            # 기본 문자들과 특수 토큰
            chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?-")
            special_tokens = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
            
            vocab = special_tokens + chars
            
            for i, token in enumerate(vocab):
                self.char_to_id[token] = i
                self.id_to_char[i] = token
        
        def encode(self, text, max_length=None):
            tokens = [self.char_to_id.get(c, self.char_to_id["<UNK>"]) for c in text]
            if max_length:
                tokens = tokens[:max_length]
                tokens += [self.char_to_id["<PAD>"]] * (max_length - len(tokens))
            return tokens
        
        def decode(self, tokens):
            return "".join([self.id_to_char.get(t, "<UNK>") for t in tokens])
    
    tokenizer = SimpleTokenizer()
    
    # 예시 텍스트 데이터
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence is transforming the world.",
        "Deep learning models require large amounts of data.",
        "Natural language processing enables human-computer interaction.",
        "Machine learning algorithms learn patterns from data."
    ]
    
    # 토큰화
    tokenized_texts = []
    for text in sample_texts:
        tokens = tokenizer.encode(text, max_length=64)
        tokenized_texts.append(tokens)
    
    print(f"   예시 텍스트 토큰화:")
    print(f"   원본: '{sample_texts[0]}'")
    print(f"   토큰: {tokenized_texts[0][:20]}...")
    print(f"   복원: '{tokenizer.decode(tokenized_texts[0][:30])}'")
    
    # ============================================================================
    # 4. 언어 모델링 손실 함수 및 학습
    # ============================================================================
    print("\n[4] 언어 모델링 학습...")
    
    def compute_language_modeling_loss(model, input_ids):
        """언어 모델링 손실 계산"""
        outputs = model(input_ids)
        logits = outputs['logits']
        
        # 다음 토큰 예측을 위한 shift
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = input_ids[..., 1:].contiguous()
        
        # 손실 계산
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=tokenizer.char_to_id["<PAD>"]
        )
        
        return loss, logits
    
    # 간단한 학습 루프
    def train_simple_lm(model, data, epochs=5, lr=1e-4):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        model.train()
        
        losses = []
        
        for epoch in range(epochs):
            epoch_loss = 0
            for batch_tokens in data:
                input_ids = torch.tensor([batch_tokens], device=device)
                
                optimizer.zero_grad()
                loss, _ = compute_language_modeling_loss(model, input_ids)
                loss.backward()
                
                # 그래디언트 클리핑
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_loss = epoch_loss / len(data)
            losses.append(avg_loss)
            
            if (epoch + 1) % 2 == 0:
                perplexity = np.exp(avg_loss)
                print(f"   Epoch {epoch+1}: Loss = {avg_loss:.4f}, Perplexity = {perplexity:.2f}")
        
        return losses
    
    # 학습 실행
    print("   Medium 모델 학습 중...")
    medium_model = scaling_models["Medium"]["model"]
    losses = train_simple_lm(medium_model, tokenized_texts, epochs=10, lr=5e-4)
    
    # ============================================================================
    # 5. 텍스트 생성 (Sampling Strategies)
    # ============================================================================
    print("\n[5] 텍스트 생성 및 샘플링 전략...")
    
    def generate_text(model, tokenizer, prompt, max_length=50, strategy='greedy', 
                     temperature=1.0, top_k=50, top_p=0.9):
        """다양한 샘플링 전략으로 텍스트 생성"""
        model.eval()
        
        # 프롬프트 토큰화
        input_ids = torch.tensor([tokenizer.encode(prompt)], device=device)
        
        with torch.no_grad():
            for _ in range(max_length):
                outputs = model(input_ids)
                logits = outputs['logits'][:, -1, :] / temperature  # 마지막 토큰의 logits
                
                if strategy == 'greedy':
                    next_token = torch.argmax(logits, dim=-1)
                
                elif strategy == 'sampling':
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, 1).squeeze()
                
                elif strategy == 'top_k':
                    # Top-k 샘플링
                    values, indices = torch.topk(logits, top_k)
                    probs = F.softmax(values, dim=-1)
                    next_token_idx = torch.multinomial(probs, 1).squeeze()
                    next_token = indices.gather(-1, next_token_idx.unsqueeze(-1)).squeeze()
                
                elif strategy == 'top_p':
                    # Top-p (nucleus) 샘플링
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                    sorted_indices_to_remove[0] = False
                    
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    logits[:, indices_to_remove] = float('-inf')
                    
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, 1).squeeze()
                
                # 다음 토큰 추가
                input_ids = torch.cat([input_ids, next_token.unsqueeze(0).unsqueeze(0)], dim=1)
                
                # 패드 토큰이나 EOS 토큰에서 정지
                if next_token.item() == tokenizer.char_to_id.get("<EOS>", 0):
                    break
        
        # 생성된 텍스트 디코딩
        generated_tokens = input_ids.squeeze().cpu().numpy()
        return tokenizer.decode(generated_tokens)
    
    # 다양한 샘플링 전략 테스트
    prompt = "The future of AI is"
    strategies = ['greedy', 'sampling', 'top_k', 'top_p']
    
    print(f"   프롬프트: '{prompt}'")
    for strategy in strategies:
        generated = generate_text(
            medium_model, tokenizer, prompt, 
            max_length=30, strategy=strategy, 
            temperature=0.8, top_k=20, top_p=0.8
        )
        print(f"   {strategy:10}: {generated}")
    
    # ============================================================================
    # 6. 인컨텍스트 학습 시뮬레이션
    # ============================================================================
    print("\n[6] 인컨텍스트 학습 및 퓨샷 학습...")
    
    def create_few_shot_prompt(examples, query):
        """퓨샷 학습을 위한 프롬프트 생성"""
        prompt = "Examples:\n"
        for i, (input_text, output_text) in enumerate(examples, 1):
            prompt += f"{i}. Input: {input_text} -> Output: {output_text}\n"
        prompt += f"\nQuery: {query} -> Output:"
        return prompt
    
    # 감정 분석 예시
    sentiment_examples = [
        ("I love this movie", "positive"),
        ("This is terrible", "negative"),
        ("It was okay", "neutral"),
    ]
    
    query = "This film is amazing"
    few_shot_prompt = create_few_shot_prompt(sentiment_examples, query)
    
    print("   퓨샷 학습 프롬프트:")
    print(f"   {few_shot_prompt}")
    
    # 생성 테스트 (실제 모델에서는 더 의미있는 결과)
    generated = generate_text(
        medium_model, tokenizer, few_shot_prompt, 
        max_length=10, strategy='greedy'
    )
    print(f"   생성 결과: {generated}")
    
    # ============================================================================
    # 7. 어텐션 패턴 분석
    # ============================================================================
    print("\n[7] 어텐션 패턴 분석...")
    
    def visualize_attention(model, text, tokenizer, layer_idx=0, head_idx=0):
        """어텐션 패턴 시각화"""
        model.eval()
        input_ids = torch.tensor([tokenizer.encode(text)], device=device)
        
        with torch.no_grad():
            outputs = model(input_ids)
            attention_weights = outputs['attention_weights'][layer_idx]
            
        # 특정 헤드의 어텐션 가중치
        attn = attention_weights[0, head_idx].cpu().numpy()
        
        # 토큰들
        tokens = [tokenizer.id_to_char.get(t, "<UNK>") for t in input_ids[0].cpu().numpy()]
        
        return attn, tokens
    
    # 어텐션 분석
    test_text = "The quick brown fox"
    attn_weights, tokens = visualize_attention(medium_model, test_text, tokenizer)
    
    print(f"   분석 텍스트: '{test_text}'")
    print(f"   토큰 수: {len(tokens)}")
    print(f"   어텐션 행렬 크기: {attn_weights.shape}")
    
    # 평균 어텐션 거리 계산
    seq_len = attn_weights.shape[0]
    distances = []
    for i in range(seq_len):
        for j in range(seq_len):
            if attn_weights[i, j] > 0.1:  # 임계값 이상인 어텐션만
                distances.append(abs(i - j))
    
    avg_distance = np.mean(distances) if distances else 0
    print(f"   평균 어텐션 거리: {avg_distance:.2f} 토큰")
    
    # ============================================================================
    # 8. 프롬프트 엔지니어링 기법
    # ============================================================================
    print("\n[8] 프롬프트 엔지니어링...")
    
    class PromptTemplate:
        """프롬프트 템플릿 클래스"""
        def __init__(self, template):
            self.template = template
        
        def format(self, **kwargs):
            return self.template.format(**kwargs)
    
    # 다양한 프롬프트 템플릿
    templates = {
        "instruction": PromptTemplate(
            "Task: {task}\nInput: {input}\nOutput:"
        ),
        "chain_of_thought": PromptTemplate(
            "Question: {question}\nLet's think step by step:\n1."
        ),
        "role_play": PromptTemplate(
            "You are a {role}. {context}\nUser: {query}\nAssistant:"
        ),
        "few_shot": PromptTemplate(
            "Examples:\n{examples}\n\nQuery: {query}\nAnswer:"
        )
    }
    
    # 프롬프트 예시들
    prompt_examples = {
        "instruction": {
            "task": "Sentiment Analysis",
            "input": "I really enjoyed the movie"
        },
        "chain_of_thought": {
            "question": "What is 15 * 24?"
        },
        "role_play": {
            "role": "helpful assistant",
            "context": "You answer questions clearly and concisely.",
            "query": "How do neural networks work?"
        }
    }
    
    print("   프롬프트 엔지니어링 예시:")
    for name, template in templates.items():
        if name in prompt_examples:
            formatted = template.format(**prompt_examples[name])
            print(f"\n   [{name.upper()}]")
            print(f"   {formatted}")
    
    # ============================================================================
    # 9. 결과 시각화
    # ============================================================================
    print("\n[9] 결과 시각화...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 학습 곡선
    axes[0, 0].plot(losses, 'b-', linewidth=2)
    axes[0, 0].set_title('Training Loss Curve', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 모델 크기 vs 파라미터 수
    model_names = list(scaling_models.keys())
    param_counts = [scaling_models[name]['params'] for name in model_names]
    
    axes[0, 1].bar(model_names, param_counts, color=['lightblue', 'lightgreen', 'lightcoral'])
    axes[0, 1].set_title('Model Scale Comparison', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Parameters')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 퍼플렉시티 vs Epoch
    perplexities = [np.exp(loss) for loss in losses]
    axes[1, 0].plot(perplexities, 'r-', linewidth=2)
    axes[1, 0].set_title('Perplexity over Training', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Perplexity')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 어텐션 히트맵 (간단한 버전)
    if attn_weights.size > 0:
        im = axes[1, 1].imshow(attn_weights, cmap='Blues', aspect='auto')
        axes[1, 1].set_title('Attention Pattern', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Key Position')
        axes[1, 1].set_ylabel('Query Position')
        plt.colorbar(im, ax=axes[1, 1])
    
    plt.tight_layout()
    plt.savefig('week01_llm_results.png', dpi=300, bbox_inches='tight')
    print("   week01_llm_results.png 저장 완료")
    
    # ============================================================================
    # 10. Week 1 요약 및 핵심 개념
    # ============================================================================
    print("\n[10] Week 1 핵심 개념 정리...")
    
    print("   [GPT-2 아키텍처 특징]")
    print("   - Decoder-only 트랜스포머 구조")
    print("   - Causal self-attention (마스킹)")
    print("   - Pre-norm + GELU 활성화 함수")
    print(f"   - 구현된 모델: {trainable_params:,} 파라미터")
    
    print("\n   [스케일링 법칙]")
    print("   - 모델 크기 ∝ 성능 향상")
    print("   - 파라미터 수가 증가하면 퍼플렉시티 감소")
    print("   - Emergent abilities는 임계점에서 나타남")
    
    print("\n   [샘플링 전략]")
    print("   - Greedy: 가장 높은 확률 토큰 선택")
    print("   - Top-k: 상위 k개 토큰에서 샘플링")
    print("   - Top-p (Nucleus): 누적 확률 p까지 샘플링")
    print("   - Temperature: 확률 분포의 날카로움 조절")
    
    print("\n   [인컨텍스트 학습]")
    print("   - Few-shot learning without parameter update")
    print("   - 프롬프트에 예시 제공으로 학습")
    print("   - 패턴 인식 능력이 핵심")
    
    print("\n   [프롬프트 엔지니어링 기법]")
    print("   - Instruction prompting")
    print("   - Chain-of-thought prompting")
    print("   - Role-based prompting")
    print("   - Few-shot prompting")
    
    # 최종 성능 메트릭
    final_loss = losses[-1] if losses else float('inf')
    final_perplexity = np.exp(final_loss)
    
    print(f"\n   [학습 성과]")
    print(f"   - 최종 Loss: {final_loss:.4f}")
    print(f"   - 최종 Perplexity: {final_perplexity:.2f}")
    print(f"   - 평균 어텐션 거리: {avg_distance:.2f}")
    
    print("\n" + "="*60)
    print("[완료] Week 1: Large Language Models")
    print("="*60)
    print("구현 완료: GPT-2 from scratch")
    print("샘플링 전략: Greedy, Top-k, Top-p, Temperature")
    print("프롬프트 엔지니어링: 4가지 기법 구현")
    print("어텐션 분석: 패턴 시각화 및 거리 측정")
    print(f"모델 성능: Perplexity {final_perplexity:.2f}")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()