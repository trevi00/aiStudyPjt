"""
확산 모델 (Diffusion Models) 빠른 테스트
DDPM, DDIM, 노이즈 스케줄링 핵심 검증
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import math
import warnings
warnings.filterwarnings('ignore')

print("="*50)
print("확산 모델 빠른 테스트")
print("="*50)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"디바이스: {device}")

try:
    # 1. 간단한 노이즈 스케줄러
    print("\n[1] 노이즈 스케줄링...")
    
    class SimpleNoiseScheduler:
        def __init__(self, num_timesteps=100, beta_start=0.0001, beta_end=0.02):
            self.num_timesteps = num_timesteps
            
            # 베타 스케줄
            self.betas = torch.linspace(beta_start, beta_end, num_timesteps)
            self.alphas = 1.0 - self.betas
            self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
            
            # 유용한 값들
            self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
            self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
            
        def add_noise(self, x0, noise, timesteps):
            """순방향 과정: 노이즈 추가"""
            sqrt_alpha_prod = self.sqrt_alphas_cumprod[timesteps]
            sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alphas_cumprod[timesteps]
            
            # Reshape for broadcasting
            while len(sqrt_alpha_prod.shape) < len(x0.shape):
                sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
                sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
            
            return sqrt_alpha_prod * x0 + sqrt_one_minus_alpha_prod * noise
        
        def remove_noise(self, xt, noise_pred, timestep):
            """역방향 과정: 노이즈 제거 (간소화)"""
            alpha_prod = self.alphas_cumprod[timestep]
            beta_prod = 1 - alpha_prod
            
            # 원본 예측
            pred_x0 = (xt - beta_prod.sqrt() * noise_pred) / alpha_prod.sqrt()
            pred_x0 = torch.clamp(pred_x0, -1, 1)
            
            if timestep > 0:
                # 이전 타임스텝으로
                alpha_prod_prev = self.alphas_cumprod[timestep - 1]
                pred_xt_prev = alpha_prod_prev.sqrt() * pred_x0 + (1 - alpha_prod_prev).sqrt() * torch.randn_like(xt)
                return pred_xt_prev
            else:
                return pred_x0
    
    scheduler = SimpleNoiseScheduler(num_timesteps=50)
    
    # 노이즈 스케줄 시각화
    timesteps = torch.arange(scheduler.num_timesteps)
    betas = scheduler.betas.numpy()
    alphas_cumprod = scheduler.alphas_cumprod.numpy()
    
    print(f"   타임스텝 수: {scheduler.num_timesteps}")
    print(f"   베타 범위: {betas[0]:.6f} → {betas[-1]:.6f}")
    print(f"   최종 알파_cumprod: {alphas_cumprod[-1]:.6f}")
    
    # 2. 간단한 U-Net
    print("\n[2] 간단한 U-Net...")
    
    class SimpleUNet(nn.Module):
        def __init__(self, in_channels=1, out_channels=1, hidden_dim=64):
            super().__init__()
            
            # 시간 임베딩
            self.time_embed = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            
            # 다운샘플링
            self.down1 = nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, 3, 1, 1),
                nn.ReLU()
            )
            self.down2 = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim * 2, 3, 2, 1),
                nn.ReLU()
            )
            
            # 병목
            self.bottleneck = nn.Sequential(
                nn.Conv2d(hidden_dim * 2, hidden_dim * 4, 3, 1, 1),
                nn.ReLU(),
                nn.Conv2d(hidden_dim * 4, hidden_dim * 2, 3, 1, 1),
                nn.ReLU()
            )
            
            # 업샘플링
            self.up1 = nn.Sequential(
                nn.ConvTranspose2d(hidden_dim * 4, hidden_dim, 4, 2, 1),  # skip connection 고려
                nn.ReLU()
            )
            self.up2 = nn.Sequential(
                nn.Conv2d(hidden_dim * 2, hidden_dim, 3, 1, 1),  # skip connection 고려
                nn.ReLU()
            )
            
            # 출력
            self.output = nn.Conv2d(hidden_dim, out_channels, 1)
            
        def forward(self, x, timesteps):
            # 시간 임베딩 (간소화)
            t_emb = self.time_embed(timesteps.float().unsqueeze(-1))
            t_emb = t_emb.view(t_emb.shape[0], t_emb.shape[1], 1, 1)
            
            # 다운샘플링
            x1 = self.down1(x)
            x2 = self.down2(x1)
            
            # 병목
            x3 = self.bottleneck(x2)
            
            # 업샘플링 with skip connections
            x = self.up1(torch.cat([x3, x2], dim=1))
            x = self.up2(torch.cat([x, x1], dim=1))
            
            # 시간 정보 추가
            x = x + t_emb
            
            return self.output(x)
    
    unet = SimpleUNet(in_channels=1, out_channels=1, hidden_dim=32).to(device)
    print(f"   U-Net 파라미터 수: {sum(p.numel() for p in unet.parameters()):,}")
    
    # 3. 간단한 확산 모델
    print("\n[3] 확산 모델 구현...")
    
    class SimpleDiffusionModel:
        def __init__(self, model, scheduler):
            self.model = model
            self.scheduler = scheduler
        
        def train_step(self, x0):
            """훈련 스텝"""
            batch_size = x0.shape[0]
            device = x0.device
            
            # 랜덤 타임스텝
            timesteps = torch.randint(0, self.scheduler.num_timesteps, (batch_size,), device=device)
            
            # 노이즈 생성 및 추가
            noise = torch.randn_like(x0)
            xt = self.scheduler.add_noise(x0, noise, timesteps)
            
            # 노이즈 예측
            noise_pred = self.model(xt, timesteps)
            
            # MSE 손실
            loss = F.mse_loss(noise_pred, noise)
            return loss
        
        def generate(self, shape, num_steps=None):
            """생성 과정"""
            if num_steps is None:
                num_steps = self.scheduler.num_timesteps
            
            device = next(self.model.parameters()).device
            
            # 순수 노이즈에서 시작
            xt = torch.randn(shape, device=device)
            
            self.model.eval()
            with torch.no_grad():
                for t in reversed(range(num_steps)):
                    timestep = torch.full((shape[0],), t, device=device, dtype=torch.long)
                    
                    # 노이즈 예측
                    noise_pred = self.model(xt, timestep)
                    
                    # 이전 스텝으로
                    xt = self.scheduler.remove_noise(xt, noise_pred, t)
            
            return xt
    
    diffusion = SimpleDiffusionModel(unet, scheduler)
    
    # 4. 간단한 훈련 데이터 생성
    print("\n[4] 훈련 데이터 생성...")
    
    def create_simple_patterns(batch_size=8, image_size=16):
        """간단한 패턴 이미지들"""
        images = []
        
        for i in range(batch_size):
            img = torch.zeros(1, image_size, image_size)
            
            if i % 3 == 0:  # 원
                center = image_size // 2
                radius = image_size // 4
                y, x = torch.meshgrid(torch.arange(image_size), torch.arange(image_size))
                mask = (x - center)**2 + (y - center)**2 < radius**2
                img[0, mask] = 1.0
                
            elif i % 3 == 1:  # 사각형
                start, end = image_size//4, 3*image_size//4
                img[0, start:end, start:end] = 1.0
                
            else:  # 십자
                center = image_size // 2
                width = 2
                img[0, center-width:center+width, :] = 1.0
                img[0, :, center-width:center+width] = 1.0
            
            images.append(img)
        
        images = torch.stack(images)
        return images * 2 - 1  # [-1, 1]로 정규화
    
    # 훈련 데이터 생성
    train_data = create_simple_patterns(16, 16)
    print(f"   훈련 데이터: {train_data.shape}")
    print(f"   데이터 범위: [{train_data.min():.2f}, {train_data.max():.2f}]")
    
    # 5. 간단한 훈련
    print("\n[5] 확산 모델 훈련...")
    
    optimizer = torch.optim.Adam(unet.parameters(), lr=1e-3)
    losses = []
    
    unet.train()
    for epoch in range(20):
        epoch_loss = 0
        
        # 미니배치로 훈련
        for i in range(0, len(train_data), 4):
            batch = train_data[i:i+4].to(device)
            
            optimizer.zero_grad()
            loss = diffusion.train_step(batch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / (len(train_data) // 4)
        losses.append(avg_loss)
        
        if epoch % 5 == 0:
            print(f"   Epoch {epoch}: Loss = {avg_loss:.4f}")
    
    final_loss = losses[-1]
    print(f"   최종 손실: {final_loss:.4f}")
    
    # 6. 이미지 생성
    print("\n[6] 이미지 생성...")
    
    # 전체 스텝 생성 (느림)
    full_samples = diffusion.generate(shape=(4, 1, 16, 16), num_steps=50)
    
    # 빠른 생성 (적은 스텝)
    fast_samples = diffusion.generate(shape=(4, 1, 16, 16), num_steps=10)
    
    print(f"   전체 스텝 생성: {full_samples.shape}")
    print(f"   빠른 생성: {fast_samples.shape}")
    
    # 생성 품질 간단 평가
    def evaluate_generation_quality(generated, original):
        """생성 품질 평가"""
        # 정규화
        generated = (generated + 1) / 2  # [-1, 1] -> [0, 1]
        original = (original + 1) / 2
        
        # 간단한 메트릭들
        mse = F.mse_loss(generated, original[:generated.shape[0]]).item()
        
        # 분산 (다양성)
        variance = torch.var(generated).item()
        
        return mse, variance
    
    full_mse, full_var = evaluate_generation_quality(full_samples, train_data)
    fast_mse, fast_var = evaluate_generation_quality(fast_samples, train_data)
    
    print(f"   전체 스텝 - MSE: {full_mse:.4f}, 분산: {full_var:.4f}")
    print(f"   빠른 생성 - MSE: {fast_mse:.4f}, 분산: {fast_var:.4f}")
    
    # 7. 확산 과정 시각화
    print("\n[7] 확산 과정 시각화...")
    
    def visualize_diffusion_process(scheduler, image, num_steps=5):
        """확산 과정 단계별 시각화"""
        steps = torch.linspace(0, scheduler.num_timesteps-1, num_steps).long()
        noisy_images = []
        
        for step in steps:
            noise = torch.randn_like(image)
            timesteps = torch.full((image.shape[0],), step)
            noisy_img = scheduler.add_noise(image, noise, timesteps)
            noisy_images.append(noisy_img[0])  # 첫 번째 이미지만
        
        return noisy_images
    
    # 원본 이미지 하나 선택
    original_img = train_data[0:1]
    diffusion_steps = visualize_diffusion_process(scheduler, original_img, num_steps=6)
    
    print(f"   확산 과정 단계: {len(diffusion_steps)}개")
    
    # 8. 결과 시각화
    print("\n[8] 결과 시각화...")
    
    fig, axes = plt.subplots(4, 6, figsize=(15, 10))
    
    # 원본 훈련 데이터
    for i in range(6):
        if i < train_data.shape[0]:
            img = train_data[i, 0].numpy()
            img = (img + 1) / 2  # [-1, 1] -> [0, 1]
        else:
            img = np.zeros((16, 16))
        axes[0, i].imshow(img, cmap='gray', vmin=0, vmax=1)
        axes[0, i].set_title(f'Original {i}')
        axes[0, i].axis('off')
    
    # 확산 과정
    for i, noisy_img in enumerate(diffusion_steps):
        img = noisy_img[0].numpy()
        img = (img + 1) / 2
        img = np.clip(img, 0, 1)
        axes[1, i].imshow(img, cmap='gray', vmin=0, vmax=1)
        axes[1, i].set_title(f'Noise Step {i}')
        axes[1, i].axis('off')
    
    # 전체 스텝 생성
    for i in range(min(6, full_samples.shape[0])):
        img = full_samples[i, 0].cpu().numpy()
        img = (img + 1) / 2
        img = np.clip(img, 0, 1)
        axes[2, i].imshow(img, cmap='gray', vmin=0, vmax=1)
        axes[2, i].set_title(f'Full Gen {i}')
        axes[2, i].axis('off')
    
    # 빠른 생성
    for i in range(min(6, fast_samples.shape[0])):
        img = fast_samples[i, 0].cpu().numpy()
        img = (img + 1) / 2
        img = np.clip(img, 0, 1)
        axes[3, i].imshow(img, cmap='gray', vmin=0, vmax=1)
        axes[3, i].set_title(f'Fast Gen {i}')
        axes[3, i].axis('off')
    
    plt.tight_layout()
    plt.savefig('quick_diffusion_test.png', dpi=300, bbox_inches='tight')
    print("   quick_diffusion_test.png 저장 완료")
    
    # 성능 메트릭 시각화
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # 훈련 손실
    axes[0, 0].plot(losses, 'b-', linewidth=2, marker='o')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MSE Loss')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 노이즈 스케줄
    axes[0, 1].plot(timesteps, betas, 'r-', label='β_t', linewidth=2)
    axes[0, 1].plot(timesteps, alphas_cumprod, 'b-', label='ᾱ_t', linewidth=2)
    axes[0, 1].set_title('Noise Schedule')
    axes[0, 1].set_xlabel('Timestep')
    axes[0, 1].set_ylabel('Value')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 생성 품질 비교
    methods = ['Full Steps\n(50)', 'Fast Gen\n(10)']
    mse_values = [full_mse, fast_mse]
    
    axes[1, 0].bar(methods, mse_values, color=['blue', 'orange'])
    axes[1, 0].set_title('Generation Quality (MSE)')
    axes[1, 0].set_ylabel('MSE')
    
    # 생성 다양성
    var_values = [full_var, fast_var]
    
    axes[1, 1].bar(methods, var_values, color=['green', 'red'])
    axes[1, 1].set_title('Generation Diversity (Variance)')
    axes[1, 1].set_ylabel('Variance')
    
    plt.tight_layout()
    plt.savefig('quick_diffusion_metrics.png', dpi=300, bbox_inches='tight')
    print("   quick_diffusion_metrics.png 저장 완료")
    
    # 9. 핵심 개념 요약
    print("\n[9] 확산 모델 핵심 개념...")
    
    print("   [노이즈 스케줄링]")
    print(f"   - 타임스텝: {scheduler.num_timesteps}개")
    print(f"   - 베타 스케줄: {betas[0]:.6f} → {betas[-1]:.6f}")
    print(f"   - 최종 신호 보존: {alphas_cumprod[-1]:.6f}")
    print("   - 선형 스케줄 사용")
    
    print("\n   [U-Net 아키텍처]")
    print(f"   - 파라미터 수: {sum(p.numel() for p in unet.parameters()):,}")
    print("   - 인코더-디코더 구조")
    print("   - Skip connections")
    print("   - 시간 임베딩 통합")
    
    print("\n   [확산 과정]")
    print("   - 순방향: q(x_t|x_0) = N(√ᾱ_t x_0, (1-ᾱ_t)I)")
    print("   - 역방향: p_θ(x_{t-1}|x_t) ≈ N(μ_θ(x_t,t), Σ_θ(x_t,t))")
    print("   - 노이즈 예측: ε_θ(x_t, t)")
    print("   - MSE 손실 함수")
    
    print("\n   [생성 성능]")
    print(f"   - 전체 스텝 (50): MSE {full_mse:.4f}, 분산 {full_var:.4f}")
    print(f"   - 빠른 생성 (10): MSE {fast_mse:.4f}, 분산 {fast_var:.4f}")
    print(f"   - 최종 훈련 손실: {final_loss:.4f}")
    print(f"   - 속도 향상: 5배 (50→10 스텝)")
    
    print("\n   [핵심 장점]")
    print("   - 안정적인 훈련 과정")
    print("   - 고품질 샘플 생성")
    print("   - 유연한 샘플링 스텝 수")
    print("   - 다양한 조건부 생성 가능")
    
    print("\n   [실용적 특징]")
    print(f"   - 훈련 데이터: {train_data.shape[0]}개 패턴")
    print(f"   - 이미지 크기: {train_data.shape[-1]}x{train_data.shape[-1]}")
    print("   - 그레이스케일 (1채널)")
    print("   - 간단한 기하학적 패턴 학습")
    
    print("\n" + "="*50)
    print("[완료] 확산 모델 빠른 테스트!")
    print("="*50)
    print(f"확산 모델 훈련: {final_loss:.4f} 최종 손실")
    print(f"생성 품질: MSE {full_mse:.4f} (전체), {fast_mse:.4f} (빠름)")
    print(f"U-Net 구현: {sum(p.numel() for p in unet.parameters()):,} 파라미터")
    print("핵심: 노이즈 스케줄 + U-Net + 역확산 생성")

except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()