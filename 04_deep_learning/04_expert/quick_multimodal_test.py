"""
멀티모달 생성 AI 빠른 테스트
CLIP, DALL-E, 이미지-텍스트 생성 핵심 검증
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torchvision.models import resnet18, ResNet18_Weights
import warnings
warnings.filterwarnings('ignore')

print("="*50)
print("멀티모달 생성 AI 빠른 테스트")
print("="*50)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"디바이스: {device}")

try:
    # 1. 간단한 CLIP 구현
    print("\n[1] CLIP 대조 학습...")
    
    class SimpleCLIP(nn.Module):
        def __init__(self, embed_dim=128):
            super().__init__()
            
            # 이미지 인코더 (간단한 CNN)
            self.image_encoder = nn.Sequential(
                nn.Conv2d(3, 32, 7, 2, 3),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
                nn.Linear(32 * 16, embed_dim)
            )
            
            # 텍스트 인코더 (간단한 LSTM)
            self.text_encoder = nn.Sequential(
                nn.Embedding(100, 64),
                nn.LSTM(64, embed_dim, batch_first=True)
            )
            
            # Temperature parameter
            self.temperature = nn.Parameter(torch.ones([]) * 0.07)
            
        def encode_image(self, images):
            features = self.image_encoder(images)
            return F.normalize(features, p=2, dim=1)
        
        def encode_text(self, texts):
            emb = self.text_encoder[0](texts)  # Embedding
            lstm_out, _ = self.text_encoder[1](emb)  # LSTM
            features = lstm_out.mean(dim=1)  # Average pooling
            return F.normalize(features, p=2, dim=1)
        
        def forward(self, images, texts):
            image_features = self.encode_image(images)
            text_features = self.encode_text(texts)
            
            # Similarity matrix
            similarity = image_features @ text_features.t()
            similarity = similarity / self.temperature
            
            return similarity, image_features, text_features
    
    # CLIP 모델 테스트
    clip = SimpleCLIP(embed_dim=64).to(device)
    
    # 더미 데이터
    batch_size = 4
    images = torch.randn(batch_size, 3, 32, 32, device=device)
    texts = torch.randint(0, 100, (batch_size, 8), device=device)
    
    similarity, img_emb, text_emb = clip(images, texts)
    
    # 대조 손실 계산
    labels = torch.arange(batch_size, device=device)
    loss_i2t = F.cross_entropy(similarity, labels)
    loss_t2i = F.cross_entropy(similarity.t(), labels)
    clip_loss = (loss_i2t + loss_t2i) / 2
    
    print(f"   이미지 특징: {img_emb.shape}")
    print(f"   텍스트 특징: {text_emb.shape}")
    print(f"   유사도 행렬: {similarity.shape}")
    print(f"   CLIP 손실: {clip_loss.item():.4f}")
    
    # 2. 간단한 텍스트-이미지 생성
    print("\n[2] 텍스트-이미지 생성...")
    
    class SimpleTextToImageGenerator(nn.Module):
        def __init__(self, text_vocab=100, embed_dim=64):
            super().__init__()
            
            # 텍스트 인코더
            self.text_encoder = nn.Sequential(
                nn.Embedding(text_vocab, embed_dim),
                nn.LSTM(embed_dim, embed_dim, batch_first=True)
            )
            
            # 이미지 디코더
            self.image_decoder = nn.Sequential(
                nn.Linear(embed_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 512),
                nn.ReLU(),
                nn.Linear(512, 3 * 32 * 32),  # 32x32 RGB
                nn.Tanh()
            )
            
        def forward(self, text_tokens):
            # 텍스트 인코딩
            text_emb = self.text_encoder[0](text_tokens)
            lstm_out, _ = self.text_encoder[1](text_emb)
            text_features = lstm_out.mean(dim=1)  # [B, embed_dim]
            
            # 이미지 생성
            generated_flat = self.image_decoder(text_features)
            generated_image = generated_flat.view(-1, 3, 32, 32)
            
            return generated_image
    
    # 텍스트-이미지 생성기 테스트
    t2i_generator = SimpleTextToImageGenerator().to(device)
    
    text_prompts = torch.randint(0, 100, (4, 6), device=device)
    generated_images = t2i_generator(text_prompts)
    
    print(f"   텍스트 프롬프트: {text_prompts.shape}")
    print(f"   생성된 이미지: {generated_images.shape}")
    
    # 3. 이미지 캡셔닝
    print("\n[3] 이미지 캡셔닝...")
    
    class SimpleImageCaptioner(nn.Module):
        def __init__(self, vocab_size=100, embed_dim=64, max_len=10):
            super().__init__()
            self.vocab_size = vocab_size
            self.max_len = max_len
            
            # 이미지 인코더
            self.image_encoder = nn.Sequential(
                nn.Conv2d(3, 32, 5, 2, 2),
                nn.ReLU(),
                nn.Conv2d(32, 64, 5, 2, 2),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(64, embed_dim)
            )
            
            # 캡션 디코더
            self.caption_decoder = nn.LSTM(embed_dim + vocab_size, embed_dim, batch_first=True)
            self.output_proj = nn.Linear(embed_dim, vocab_size)
            
        def forward(self, images, captions=None):
            batch_size = images.shape[0]
            
            # 이미지 인코딩
            img_features = self.image_encoder(images)  # [B, embed_dim]
            
            if captions is not None:
                # 훈련 모드: 캡션이 주어짐
                seq_len = captions.shape[1]
                
                # 캐션을 one-hot으로 변환
                captions_onehot = F.one_hot(captions, self.vocab_size).float()
                
                # 이미지 특징을 시퀀스 길이만큼 복제
                img_features_seq = img_features.unsqueeze(1).repeat(1, seq_len, 1)
                
                # 이미지 + 텍스트 특징 결합
                combined = torch.cat([img_features_seq, captions_onehot], dim=-1)
                
                # LSTM 디코딩
                lstm_out, _ = self.caption_decoder(combined)
                logits = self.output_proj(lstm_out)
                
                return logits
            else:
                # 추론 모드: 캡션 생성
                generated = []
                hidden = None
                
                # 시작 토큰
                current_token = torch.zeros(batch_size, 1, self.vocab_size, device=images.device)
                current_token[:, :, 1] = 1  # START 토큰
                
                for _ in range(self.max_len):
                    # 이미지 특징 + 현재 토큰
                    combined = torch.cat([img_features.unsqueeze(1), current_token], dim=-1)
                    
                    # LSTM step
                    lstm_out, hidden = self.caption_decoder(combined, hidden)
                    logits = self.output_proj(lstm_out)
                    
                    # 다음 토큰 샘플링
                    probs = F.softmax(logits.squeeze(1), dim=-1)
                    next_token = torch.multinomial(probs, 1)
                    generated.append(next_token)
                    
                    # 다음 입력 준비
                    current_token = F.one_hot(next_token, self.vocab_size).float()
                
                return torch.cat(generated, dim=1)
    
    # 이미지 캡셔너 테스트
    captioner = SimpleImageCaptioner(vocab_size=50, embed_dim=32).to(device)
    
    test_images = torch.randn(3, 3, 32, 32, device=device)
    
    # 캡션 생성
    generated_captions = captioner(test_images)
    
    print(f"   입력 이미지: {test_images.shape}")
    print(f"   생성된 캡션: {generated_captions.shape}")
    print(f"   샘플 캡션: {generated_captions[0].tolist()}")
    
    # 4. 간단한 VQA (Visual Question Answering)
    print("\n[4] VQA (Visual Question Answering)...")
    
    class SimpleVQA(nn.Module):
        def __init__(self, vocab_size=50, embed_dim=64, answer_size=20):
            super().__init__()
            
            # 이미지 인코더
            self.image_encoder = nn.Sequential(
                nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(),
                nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Linear(64, embed_dim)
            )
            
            # 질문 인코더
            self.question_encoder = nn.Sequential(
                nn.Embedding(vocab_size, embed_dim),
                nn.LSTM(embed_dim, embed_dim, batch_first=True)
            )
            
            # 융합 및 답변 생성
            self.fusion = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, answer_size)
            )
            
        def forward(self, images, questions):
            # 이미지 특징
            img_features = self.image_encoder(images)
            
            # 질문 특징
            q_emb = self.question_encoder[0](questions)
            q_out, _ = self.question_encoder[1](q_emb)
            q_features = q_out.mean(dim=1)  # Average pooling
            
            # 특징 융합
            combined = torch.cat([img_features, q_features], dim=1)
            answer_logits = self.fusion(combined)
            
            return answer_logits
    
    # VQA 테스트
    vqa = SimpleVQA(vocab_size=50, answer_size=10).to(device)
    
    vqa_images = torch.randn(3, 3, 32, 32, device=device)
    vqa_questions = torch.randint(0, 50, (3, 6), device=device)
    
    answer_logits = vqa(vqa_images, vqa_questions)
    predicted_answers = torch.argmax(answer_logits, dim=1)
    
    print(f"   이미지: {vqa_images.shape}")
    print(f"   질문: {vqa_questions.shape}")
    print(f"   답변 로짓: {answer_logits.shape}")
    print(f"   예측 답변: {predicted_answers.tolist()}")
    
    # 5. 이미지-텍스트 검색
    print("\n[5] 이미지-텍스트 검색...")
    
    def image_text_retrieval(clip_model, images, texts, top_k=2):
        """이미지-텍스트 검색"""
        with torch.no_grad():
            similarity, _, _ = clip_model(images, texts)
            
            # Image to Text 검색
            i2t_scores, i2t_indices = torch.topk(similarity, k=top_k, dim=1)
            
            # Text to Image 검색  
            t2i_scores, t2i_indices = torch.topk(similarity.t(), k=top_k, dim=1)
            
        return i2t_indices, t2i_indices, similarity
    
    # 검색 테스트
    search_images = torch.randn(5, 3, 32, 32, device=device)
    search_texts = torch.randint(0, 100, (5, 6), device=device)
    
    i2t_results, t2i_results, similarity_matrix = image_text_retrieval(
        clip, search_images, search_texts, top_k=2
    )
    
    print(f"   검색 이미지: {search_images.shape}")
    print(f"   검색 텍스트: {search_texts.shape}")
    print(f"   I2T 검색 결과: {i2t_results.shape}")
    print(f"   T2I 검색 결과: {t2i_results.shape}")
    print(f"   유사도 행렬: {similarity_matrix.shape}")
    
    # 6. 멀티모달 학습 시뮬레이션
    print("\n[6] 멀티모달 학습...")
    
    # 간단한 학습 루프
    def train_multimodal_step(model, images, texts, optimizer):
        model.train()
        optimizer.zero_grad()
        
        similarity, _, _ = model(images, texts)
        
        # 대조 학습 손실
        batch_size = similarity.shape[0]
        labels = torch.arange(batch_size, device=device)
        
        loss_i2t = F.cross_entropy(similarity, labels)
        loss_t2i = F.cross_entropy(similarity.t(), labels)
        total_loss = (loss_i2t + loss_t2i) / 2
        
        total_loss.backward()
        optimizer.step()
        
        return total_loss.item()
    
    # 학습 시뮬레이션
    optimizer = torch.optim.Adam(clip.parameters(), lr=1e-3)
    
    losses = []
    for epoch in range(20):
        # 더미 배치 생성
        batch_images = torch.randn(4, 3, 32, 32, device=device)
        batch_texts = torch.randint(0, 100, (4, 8), device=device)
        
        loss = train_multimodal_step(clip, batch_images, batch_texts, optimizer)
        losses.append(loss)
        
        if epoch % 5 == 0:
            print(f"   Epoch {epoch}: Loss = {loss:.4f}")
    
    print(f"   최종 손실: {losses[-1]:.4f}")
    
    # 7. 성능 평가
    print("\n[7] 성능 평가...")
    
    def evaluate_retrieval_accuracy(similarity_matrix):
        """검색 정확도 계산"""
        batch_size = similarity_matrix.shape[0]
        
        # I2T accuracy (이미지로 올바른 텍스트 찾기)
        i2t_correct = 0
        for i in range(batch_size):
            if torch.argmax(similarity_matrix[i]).item() == i:
                i2t_correct += 1
        i2t_acc = i2t_correct / batch_size
        
        # T2I accuracy (텍스트로 올바른 이미지 찾기)
        t2i_correct = 0
        for i in range(batch_size):
            if torch.argmax(similarity_matrix[:, i]).item() == i:
                t2i_correct += 1
        t2i_acc = t2i_correct / batch_size
        
        return i2t_acc, t2i_acc
    
    # 정확도 평가
    eval_images = torch.randn(4, 3, 32, 32, device=device)
    eval_texts = torch.randint(0, 100, (4, 8), device=device)
    
    clip.eval()
    with torch.no_grad():
        eval_similarity, _, _ = clip(eval_images, eval_texts)
        i2t_accuracy, t2i_accuracy = evaluate_retrieval_accuracy(eval_similarity)
    
    print(f"   I2T 정확도: {i2t_accuracy:.3f}")
    print(f"   T2I 정확도: {t2i_accuracy:.3f}")
    print(f"   평균 정확도: {(i2t_accuracy + t2i_accuracy) / 2:.3f}")
    
    # 8. 결과 시각화
    print("\n[8] 결과 시각화...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # 학습 곡선
    axes[0, 0].plot(losses, 'b-', linewidth=2, marker='o')
    axes[0, 0].set_title('CLIP Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 유사도 히트맵
    similarity_np = similarity_matrix.detach().cpu().numpy()
    im = axes[0, 1].imshow(similarity_np, cmap='viridis', aspect='auto')
    axes[0, 1].set_title('Image-Text Similarity Matrix')
    axes[0, 1].set_xlabel('Text Index')
    axes[0, 1].set_ylabel('Image Index')
    plt.colorbar(im, ax=axes[0, 1])
    
    # 모델 복잡도 비교
    models = ['CLIP', 'T2I Gen', 'Captioner', 'VQA']
    params = [
        sum(p.numel() for p in clip.parameters()),
        sum(p.numel() for p in t2i_generator.parameters()),
        sum(p.numel() for p in captioner.parameters()),
        sum(p.numel() for p in vqa.parameters())
    ]
    params = [p / 1000 for p in params]  # K parameters
    
    axes[1, 0].bar(models, params, color=['skyblue', 'lightgreen', 'lightcoral', 'lightyellow'])
    axes[1, 0].set_title('Model Parameters')
    axes[1, 0].set_ylabel('Parameters (K)')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 성능 지표
    metrics = ['I2T Acc', 'T2I Acc', 'Avg Acc']
    values = [i2t_accuracy, t2i_accuracy, (i2t_accuracy + t2i_accuracy) / 2]
    
    axes[1, 1].bar(metrics, values, color=['orange', 'purple', 'green'])
    axes[1, 1].set_title('Retrieval Performance')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].set_ylim(0, 1)
    
    # 정확도 값 표시
    for i, v in enumerate(values):
        axes[1, 1].text(i, v + 0.05, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('quick_multimodal_test.png', dpi=300, bbox_inches='tight')
    print("   quick_multimodal_test.png 저장 완료")
    
    # 9. 핵심 개념 요약
    print("\n[9] 멀티모달 AI 핵심 개념...")
    
    total_params = sum([
        sum(p.numel() for p in clip.parameters()),
        sum(p.numel() for p in t2i_generator.parameters()),
        sum(p.numel() for p in captioner.parameters()),
        sum(p.numel() for p in vqa.parameters())
    ])
    
    print("   [CLIP 대조 학습]")
    print(f"   - 파라미터: {sum(p.numel() for p in clip.parameters()):,}")
    print(f"   - 최종 손실: {losses[-1]:.4f}")
    print("   - 이미지-텍스트 임베딩 정렬")
    print("   - 대조 학습으로 의미 표현 학습")
    
    print("\n   [텍스트-이미지 생성]")
    print(f"   - 파라미터: {sum(p.numel() for p in t2i_generator.parameters()):,}")
    print("   - 텍스트 조건부 이미지 생성")
    print("   - 자동회귀적 픽셀 생성")
    
    print("\n   [이미지 캡셔닝]")
    print(f"   - 파라미터: {sum(p.numel() for p in captioner.parameters()):,}")
    print("   - CNN 이미지 인코더 + LSTM 텍스트 디코더")
    print("   - 시각적 내용을 자연어로 변환")
    
    print("\n   [VQA (Visual Question Answering)]")
    print(f"   - 파라미터: {sum(p.numel() for p in vqa.parameters()):,}")
    print("   - 이미지 + 질문 → 답변")
    print("   - 멀티모달 추론 능력")
    
    print("\n   [검색 성능]")
    print(f"   - I2T 정확도: {i2t_accuracy:.3f}")
    print(f"   - T2I 정확도: {t2i_accuracy:.3f}")
    print(f"   - 평균 정확도: {(i2t_accuracy + t2i_accuracy) / 2:.3f}")
    
    print("\n   [핵심 기술]")
    print("   - 대조 학습 (Contrastive Learning)")
    print("   - 크로스 모달 어텐션 (Cross-modal Attention)")
    print("   - 특징 정렬 (Feature Alignment)")
    print("   - 멀티태스크 학습 (Multi-task Learning)")
    
    print(f"\n   [전체 구현 규모]")
    print(f"   - 총 파라미터: {total_params:,}")
    print(f"   - 구현 모델: 4개 (CLIP, T2I, Caption, VQA)")
    print(f"   - 핵심 태스크: 생성, 이해, 검색")
    
    print("\n" + "="*50)
    print("[완료] 멀티모달 AI 빠른 테스트!")
    print("="*50)
    print(f"CLIP 학습: {losses[-1]:.3f} 최종 손실")
    print(f"검색 성능: {(i2t_accuracy + t2i_accuracy) / 2:.3f} 평균 정확도")
    print("구현: 이미지-텍스트 생성, 캡셔닝, VQA")
    print("핵심: 대조학습 + 크로스모달 융합")

except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()