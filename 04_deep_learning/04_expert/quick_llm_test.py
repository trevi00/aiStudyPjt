"""
대규모 언어 모델 (LLM) 빠른 테스트
GPT-2 핵심 구현 및 프롬프트 엔지니어링 검증
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("="*50)
print("LLM 핵심 기능 빠른 테스트")
print("="*50)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"디바이스: {device}")

try:
    # 1. 간소화된 GPT 모델
    print("\n[1] 미니 GPT 모델...")
    
    class MiniGPT(nn.Module):
        def __init__(self, vocab_size=100, d_model=128, n_heads=4, n_layers=2):
            super().__init__()
            self.d_model = d_model
            
            # 임베딩
            self.token_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(32, d_model)
            
            # 트랜스포머 블록
            self.blocks = nn.ModuleList([
                nn.TransformerDecoderLayer(
                    d_model, n_heads, dim_feedforward=d_model*4,
                    dropout=0.1, batch_first=True
                ) for _ in range(n_layers)
            ])
            
            # 출력
            self.ln = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size)
            
        def forward(self, x):
            seq_len = x.size(1)
            pos = torch.arange(seq_len, device=x.device)
            
            # 임베딩
            token_emb = self.token_emb(x)
            pos_emb = self.pos_emb(pos)
            x = token_emb + pos_emb
            
            # 트랜스포머 레이어
            mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
            for block in self.blocks:
                x = block(x, memory=x, tgt_mask=mask)
            
            return self.head(self.ln(x))
    
    # 모델 생성
    model = MiniGPT(vocab_size=50, d_model=64, n_heads=2, n_layers=3).to(device)
    print(f"   파라미터 수: {sum(p.numel() for p in model.parameters()):,}")
    
    # 2. 간단한 토크나이저
    print("\n[2] 간단한 토크나이저...")
    
    class SimpleTokenizer:
        def __init__(self):
            # 기본 어휘
            self.vocab = ['<pad>', '<unk>', '<start>', '<end>'] + \
                        list("abcdefghijklmnopqrstuvwxyz .,!?")
            self.char2id = {c: i for i, c in enumerate(self.vocab)}
            self.id2char = {i: c for i, c in enumerate(self.vocab)}
            
        def encode(self, text, max_len=16):
            tokens = [self.char2id.get(c.lower(), 1) for c in text]  # 1 = <unk>
            tokens = tokens[:max_len] + [0] * max(0, max_len - len(tokens))
            return tokens
        
        def decode(self, tokens):
            return ''.join([self.id2char.get(t, '<unk>') for t in tokens])
    
    tokenizer = SimpleTokenizer()
    
    # 테스트
    test_text = "hello ai"
    tokens = tokenizer.encode(test_text)
    decoded = tokenizer.decode(tokens)
    
    print(f"   원본: '{test_text}'")
    print(f"   토큰: {tokens[:10]}")
    print(f"   복원: '{decoded.replace('<pad>', '').strip()}'")
    
    # 3. 언어 모델링 학습
    print("\n[3] 언어 모델링 학습...")
    
    # 훈련 데이터
    texts = [
        "hello world",
        "ai is great", 
        "deep learning",
        "transformer model",
        "attention mechanism"
    ]
    
    train_data = []
    for text in texts:
        tokens = tokenizer.encode(text)
        train_data.append(tokens)
    
    # 간단한 학습
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    losses = []
    for epoch in range(20):
        epoch_loss = 0
        for tokens in train_data:
            input_ids = torch.tensor([tokens], device=device)
            
            # 다음 토큰 예측
            logits = model(input_ids[:, :-1])
            targets = input_ids[:, 1:]
            
            # 손실 계산
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=0  # <pad> 무시
            )
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        losses.append(epoch_loss / len(train_data))
        if epoch % 5 == 0:
            print(f"   Epoch {epoch}: Loss = {losses[-1]:.4f}")
    
    print(f"   최종 Loss: {losses[-1]:.4f}")
    
    # 4. 텍스트 생성
    print("\n[4] 텍스트 생성...")
    
    def generate(model, tokenizer, prompt, max_len=10, temp=1.0):
        model.eval()
        tokens = tokenizer.encode(prompt)
        input_ids = torch.tensor([tokens], device=device)
        
        with torch.no_grad():
            for _ in range(max_len):
                logits = model(input_ids)
                next_logits = logits[0, -1] / temp
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, 1).item()
                
                # 토큰 추가
                new_token = torch.tensor([[next_token]], device=device)
                input_ids = torch.cat([input_ids, new_token], dim=1)
                
                # 종료 조건
                if next_token == tokenizer.char2id.get('<end>', 3):
                    break
        
        result = tokenizer.decode(input_ids[0].cpu().tolist())
        return result.replace('<pad>', '').replace('<start>', '').replace('<end>', '')
    
    # 생성 테스트
    prompts = ["ai", "deep", "hello"]
    
    for prompt in prompts:
        generated = generate(model, tokenizer, prompt, max_len=8, temp=0.8)
        print(f"   '{prompt}' -> '{generated.strip()}'")
    
    # 5. 프롬프트 엔지니어링 시뮬레이션
    print("\n[5] 프롬프트 엔지니어링...")
    
    # 다양한 프롬프트 형식
    prompt_templates = {
        "direct": "{input}",
        "instruction": "complete: {input}",
        "example": "like hello world: {input}",
        "question": "what comes after {input}?"
    }
    
    input_text = "good"
    
    print("   다양한 프롬프트 전략:")
    for name, template in prompt_templates.items():
        prompt = template.format(input=input_text)
        result = generate(model, tokenizer, prompt, max_len=5, temp=0.7)
        print(f"   {name:12}: '{prompt}' -> '{result.strip()}'")
    
    # 6. 어텐션 패턴 분석
    print("\n[6] 어텐션 패턴 분석...")
    
    # 어텐션 가중치 추출 (간단한 버전)
    test_input = "hello"
    tokens = tokenizer.encode(test_input, max_len=8)
    input_ids = torch.tensor([tokens], device=device)
    
    # 모델 내부 상태 접근
    model.eval()
    with torch.no_grad():
        seq_len = input_ids.size(1)
        pos = torch.arange(seq_len, device=device)
        
        x = model.token_emb(input_ids) + model.pos_emb(pos)
        
        # 첫 번째 블록의 self-attention 시뮬레이션
        first_block = model.blocks[0]
        
        # 간단한 어텐션 스코어 계산
        attn_weights = torch.softmax(torch.matmul(x, x.transpose(-2, -1)) / np.sqrt(64), dim=-1)
        avg_attn = attn_weights[0].mean(dim=0).cpu().numpy()
    
    print(f"   입력 토큰 수: {seq_len}")
    print(f"   평균 어텐션 가중치: {avg_attn[:5]}")
    
    # 7. Few-shot 학습 시뮬레이션
    print("\n[7] Few-shot 학습...")
    
    # Few-shot 예시 생성
    examples = [
        ("good", "morning"),
        ("nice", "day"),
        ("great", "work")
    ]
    
    def create_few_shot_prompt(examples, query):
        prompt = ""
        for inp, out in examples:
            prompt += f"{inp} {out} "
        prompt += f"{query}"
        return prompt
    
    query = "happy"
    few_shot_prompt = create_few_shot_prompt(examples, query)
    
    print(f"   Few-shot 프롬프트: '{few_shot_prompt}'")
    
    result = generate(model, tokenizer, few_shot_prompt, max_len=3, temp=0.5)
    print(f"   결과: '{result.strip()}'")
    
    # 8. 모델 크기별 성능 비교
    print("\n[8] 모델 크기 비교...")
    
    # 다양한 크기의 모델들
    model_configs = [
        {"d_model": 32, "n_heads": 2, "n_layers": 1, "name": "Tiny"},
        {"d_model": 64, "n_heads": 2, "n_layers": 2, "name": "Small"},
        {"d_model": 128, "n_heads": 4, "n_layers": 3, "name": "Medium"}
    ]
    
    model_stats = []
    
    for config in model_configs:
        test_model = MiniGPT(
            vocab_size=50, 
            d_model=config["d_model"],
            n_heads=config["n_heads"], 
            n_layers=config["n_layers"]
        ).to(device)
        
        param_count = sum(p.numel() for p in test_model.parameters())
        model_stats.append({
            "name": config["name"],
            "params": param_count,
            "d_model": config["d_model"]
        })
    
    print("   모델 크기별 파라미터:")
    for stat in model_stats:
        print(f"   {stat['name']:6}: {stat['params']:,} params, d_model={stat['d_model']}")
    
    # 9. 결과 시각화
    print("\n[9] 결과 시각화...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # 학습 손실 곡선
    axes[0, 0].plot(losses, 'b-', linewidth=2)
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 모델 크기 비교
    names = [s['name'] for s in model_stats]
    params = [s['params'] for s in model_stats]
    
    axes[0, 1].bar(names, params, color=['lightblue', 'lightgreen', 'lightcoral'])
    axes[0, 1].set_title('Model Size Comparison')
    axes[0, 1].set_ylabel('Parameters')
    
    # 퍼플렉시티
    perplexities = [np.exp(loss) for loss in losses]
    axes[1, 0].plot(perplexities, 'r-', linewidth=2)
    axes[1, 0].set_title('Perplexity')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Perplexity')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 어텐션 패턴 (간단한 시각화)
    if len(avg_attn) > 1:
        axes[1, 1].bar(range(len(avg_attn)), avg_attn, color='skyblue')
        axes[1, 1].set_title('Average Attention Weights')
        axes[1, 1].set_xlabel('Position')
        axes[1, 1].set_ylabel('Weight')
    
    plt.tight_layout()
    plt.savefig('quick_llm_test.png', dpi=300, bbox_inches='tight')
    print("   quick_llm_test.png 저장 완료")
    
    # 10. 핵심 개념 요약
    print("\n[10] 핵심 개념 정리...")
    
    final_perplexity = perplexities[-1]
    
    print("   [GPT 핵심 구조]")
    print("   - Decoder-only 트랜스포머")
    print("   - Self-attention + Feed-forward")
    print("   - Causal masking (미래 토큰 차단)")
    print(f"   - 구현된 모델: {sum(p.numel() for p in model.parameters()):,} 파라미터")
    
    print("\n   [언어 모델링]")
    print("   - 다음 토큰 예측 태스크")
    print(f"   - 최종 손실: {losses[-1]:.4f}")
    print(f"   - 최종 퍼플렉시티: {final_perplexity:.2f}")
    
    print("\n   [텍스트 생성]")
    print("   - 자동회귀적 생성")
    print("   - Temperature 조절로 다양성 제어")
    print("   - 확률적 샘플링")
    
    print("\n   [프롬프트 엔지니어링]")
    print("   - Direct prompting")
    print("   - Instruction-based prompting")
    print("   - Few-shot learning")
    print("   - 컨텍스트 내 학습")
    
    print("\n   [스케일링 효과]")
    for stat in model_stats:
        params_mb = stat['params'] * 4 / 1024 / 1024
        print(f"   - {stat['name']}: {stat['params']:,} params (~{params_mb:.1f}MB)")
    
    print("\n" + "="*50)
    print("[완료] LLM 빠른 테스트 성공!")
    print("="*50)
    print("구현: 미니 GPT + 토크나이저 + 학습")
    print("생성: 자동회귀적 텍스트 생성")
    print("프롬프트: 4가지 엔지니어링 기법")
    print(f"성능: 퍼플렉시티 {final_perplexity:.1f}")
    print(f"핵심: Transformer Decoder + Next Token Prediction")

except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()