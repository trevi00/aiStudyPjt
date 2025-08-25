"""
4주차: 생성 적대 신경망 (GAN) 기초
- GAN의 원리와 게임 이론
- DCGAN과 안정적 훈련
- 조건부 GAN (cGAN) 
- 모드 붕괴와 해결책
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("4주차: 생성 적대 신경망 (GAN) 기초")
print("=" * 60)

class GANTheory:
    """GAN 이론 및 개념 설명"""
    
    def explain_gan_concept(self):
        """GAN 기본 개념 설명"""
        print("\n[GAN 기본 개념]")
        print("1. Generator (생성자): 노이즈에서 가짜 데이터 생성")
        print("2. Discriminator (판별자): 진짜와 가짜 데이터 구별")
        print("3. 적대적 학습: 두 네트워크가 서로 경쟁하며 학습")
        print("4. 목표: Generator가 진짜와 구별할 수 없는 데이터 생성")
        
        # GAN 손실 함수
        print("\n[GAN 손실 함수]")
        print("MinMax Game:")
        print("min_G max_D E[log(D(x))] + E[log(1-D(G(z)))]")
        print("- D는 진짜는 1, 가짜는 0으로 분류하려 함")
        print("- G는 D를 속이려 함 (D(G(z)) -> 1)")
        
    def explain_training_challenges(self):
        """GAN 훈련 문제점과 해결책"""
        print("\n[GAN 훈련 문제점]")
        print("1. 모드 붕괴 (Mode Collapse): 다양성 부족")
        print("2. 훈련 불안정성: Generator와 Discriminator 균형")
        print("3. 수렴 문제: Nash Equilibrium 달성 어려움")
        
        print("\n[해결책]")
        print("1. DCGAN: CNN 기반 안정적 아키텍처")
        print("2. Batch Normalization 사용")
        print("3. LeakyReLU 활성화 함수")
        print("4. 적절한 학습률과 옵티마이저 선택")

class SimpleGAN:
    """간단한 GAN 구현"""
    
    def __init__(self, latent_dim=100, img_shape=(28, 28, 1)):
        self.latent_dim = latent_dim
        self.img_shape = img_shape
        self.img_rows, self.img_cols, self.channels = img_shape
        
        # 옵티마이저
        optimizer = optimizers.Adam(0.0002, 0.5)
        
        # 판별자 빌드 및 컴파일
        self.discriminator = self.build_discriminator()
        self.discriminator.compile(
            loss='binary_crossentropy',
            optimizer=optimizer,
            metrics=['accuracy']
        )
        
        # 생성자 빌드
        self.generator = self.build_generator()
        
        # 결합 모델 (Generator + Discriminator)
        z = layers.Input(shape=(self.latent_dim,))
        img = self.generator(z)
        
        # GAN 훈련시에는 판별자 가중치 고정
        self.discriminator.trainable = False
        validity = self.discriminator(img)
        
        self.combined = models.Model(z, validity)
        self.combined.compile(loss='binary_crossentropy', optimizer=optimizer)
    
    def build_generator(self):
        """생성자 네트워크 구축"""
        model = models.Sequential([
            layers.Dense(256, input_dim=self.latent_dim),
            layers.LeakyReLU(alpha=0.2),
            layers.BatchNormalization(momentum=0.8),
            
            layers.Dense(512),
            layers.LeakyReLU(alpha=0.2),
            layers.BatchNormalization(momentum=0.8),
            
            layers.Dense(1024),
            layers.LeakyReLU(alpha=0.2),
            layers.BatchNormalization(momentum=0.8),
            
            layers.Dense(np.prod(self.img_shape), activation='tanh'),
            layers.Reshape(self.img_shape)
        ])
        
        return model
    
    def build_discriminator(self):
        """판별자 네트워크 구축"""
        model = models.Sequential([
            layers.Flatten(input_shape=self.img_shape),
            layers.Dense(512),
            layers.LeakyReLU(alpha=0.2),
            
            layers.Dense(256),
            layers.LeakyReLU(alpha=0.2),
            
            layers.Dense(1, activation='sigmoid')
        ])
        
        return model
    
    def train(self, X_train, epochs=1000, batch_size=32, save_interval=200):
        """GAN 훈련"""
        # 라벨 준비
        valid = np.ones((batch_size, 1))
        fake = np.zeros((batch_size, 1))
        
        d_losses = []
        g_losses = []
        
        for epoch in range(epochs):
            # ---------------------
            # 판별자 훈련
            # ---------------------
            
            # 진짜 이미지 배치 선택
            idx = np.random.randint(0, X_train.shape[0], batch_size)
            imgs = X_train[idx]
            
            # 가짜 이미지 생성
            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            gen_imgs = self.generator.predict(noise, verbose=0)
            
            # 판별자 훈련
            d_loss_real = self.discriminator.train_on_batch(imgs, valid)
            d_loss_fake = self.discriminator.train_on_batch(gen_imgs, fake)
            d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
            
            # ---------------------
            # 생성자 훈련
            # ---------------------
            
            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            g_loss = self.combined.train_on_batch(noise, valid)
            
            # 손실 기록
            d_losses.append(d_loss[0])
            g_losses.append(g_loss)
            
            # 진행 상황 출력
            if epoch % 100 == 0:
                print(f"Epoch {epoch}/{epochs} - D loss: {d_loss[0]:.4f}, "
                      f"D acc: {100*d_loss[1]:.2f}%, G loss: {g_loss:.4f}")
            
            # 이미지 저장
            if epoch % save_interval == 0:
                self.save_imgs(epoch)
        
        return d_losses, g_losses
    
    def save_imgs(self, epoch):
        """생성된 이미지 저장"""
        r, c = 2, 3
        noise = np.random.normal(0, 1, (r * c, self.latent_dim))
        gen_imgs = self.generator.predict(noise, verbose=0)
        
        # 이미지 정규화 [-1, 1] -> [0, 1]
        gen_imgs = 0.5 * gen_imgs + 0.5
        
        fig, axs = plt.subplots(r, c, figsize=(8, 6))
        cnt = 0
        for i in range(r):
            for j in range(c):
                if self.channels == 1:
                    axs[i,j].imshow(gen_imgs[cnt, :, :, 0], cmap='gray')
                else:
                    axs[i,j].imshow(gen_imgs[cnt])
                axs[i,j].axis('off')
                cnt += 1
        
        plt.suptitle(f'Generated Images - Epoch {epoch}')
        plt.tight_layout()
        plt.savefig(f'gan_images_epoch_{epoch}.png')
        plt.close()

class ConditionalGAN:
    """조건부 GAN (cGAN) 구현"""
    
    def __init__(self, latent_dim=100, num_classes=10, img_shape=(28, 28, 1)):
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.img_shape = img_shape
        
        optimizer = optimizers.Adam(0.0002, 0.5)
        
        # 판별자 빌드
        self.discriminator = self.build_discriminator()
        self.discriminator.compile(
            loss='binary_crossentropy',
            optimizer=optimizer,
            metrics=['accuracy']
        )
        
        # 생성자 빌드
        self.generator = self.build_generator()
        
        # 결합 모델
        noise = layers.Input(shape=(self.latent_dim,))
        label = layers.Input(shape=(1,))
        img = self.generator([noise, label])
        
        self.discriminator.trainable = False
        validity = self.discriminator([img, label])
        
        self.combined = models.Model([noise, label], validity)
        self.combined.compile(loss='binary_crossentropy', optimizer=optimizer)
    
    def build_generator(self):
        """조건부 생성자"""
        # 노이즈 입력
        noise = layers.Input(shape=(self.latent_dim,))
        
        # 라벨 입력
        label = layers.Input(shape=(1,), dtype='int32')
        label_embedding = layers.Embedding(self.num_classes, self.latent_dim)(label)
        label_embedding = layers.Flatten()(label_embedding)
        
        # 노이즈와 라벨 결합
        model_input = layers.Multiply()([noise, label_embedding])
        
        # 생성자 네트워크
        x = layers.Dense(256)(model_input)
        x = layers.LeakyReLU(alpha=0.2)(x)
        x = layers.BatchNormalization(momentum=0.8)(x)
        
        x = layers.Dense(512)(x)
        x = layers.LeakyReLU(alpha=0.2)(x)
        x = layers.BatchNormalization(momentum=0.8)(x)
        
        x = layers.Dense(1024)(x)
        x = layers.LeakyReLU(alpha=0.2)(x)
        x = layers.BatchNormalization(momentum=0.8)(x)
        
        x = layers.Dense(np.prod(self.img_shape), activation='tanh')(x)
        img = layers.Reshape(self.img_shape)(x)
        
        return models.Model([noise, label], img)
    
    def build_discriminator(self):
        """조건부 판별자"""
        # 이미지 입력
        img = layers.Input(shape=self.img_shape)
        
        # 라벨 입력
        label = layers.Input(shape=(1,), dtype='int32')
        label_embedding = layers.Embedding(self.num_classes, np.prod(self.img_shape))(label)
        label_embedding = layers.Flatten()(label_embedding)
        label_embedding = layers.Reshape(self.img_shape)(label_embedding)
        
        # 이미지와 라벨 결합
        concatenated = layers.Concatenate()([img, label_embedding])
        
        # 판별자 네트워크
        x = layers.Flatten()(concatenated)
        x = layers.Dense(512)(x)
        x = layers.LeakyReLU(alpha=0.2)(x)
        
        x = layers.Dense(256)(x)
        x = layers.LeakyReLU(alpha=0.2)(x)
        
        validity = layers.Dense(1, activation='sigmoid')(x)
        
        return models.Model([img, label], validity)

def demonstrate_gan():
    """GAN 데모 실행"""
    print("\n" + "=" * 50)
    print("GAN 실습 데모")
    print("=" * 50)
    
    try:
        # 이론 설명
        theory = GANTheory()
        theory.explain_gan_concept()
        theory.explain_training_challenges()
        
        # MNIST 데이터 로드 (간단한 테스트용)
        print("\n[1] 데이터 준비...")
        (X_train, y_train), _ = tf.keras.datasets.mnist.load_data()
        
        # 데이터 전처리
        X_train = X_train[:1000]  # 빠른 테스트를 위해 1000개만 사용
        X_train = (X_train.astype(np.float32) - 127.5) / 127.5  # [-1, 1] 정규화
        X_train = np.expand_dims(X_train, axis=3)
        
        print(f"   훈련 데이터 형태: {X_train.shape}")
        print(f"   데이터 범위: [{X_train.min():.2f}, {X_train.max():.2f}]")
        
        # Simple GAN 훈련
        print("\n[2] Simple GAN 훈련...")
        simple_gan = SimpleGAN()
        
        print(f"   생성자 파라미터: {simple_gan.generator.count_params():,}")
        print(f"   판별자 파라미터: {simple_gan.discriminator.count_params():,}")
        
        # 짧은 훈련 (데모용)
        d_losses, g_losses = simple_gan.train(X_train, epochs=500, batch_size=32, save_interval=200)
        
        # 훈련 결과 시각화
        print("\n[3] 훈련 결과 분석...")
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 손실 곡선
        axes[0, 0].plot(d_losses, label='Discriminator Loss', alpha=0.7)
        axes[0, 0].plot(g_losses, label='Generator Loss', alpha=0.7)
        axes[0, 0].set_title('Training Losses')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 실제 MNIST 샘플
        axes[0, 1].imshow(X_train[0, :, :, 0] * 0.5 + 0.5, cmap='gray')
        axes[0, 1].set_title('Real MNIST Sample')
        axes[0, 1].axis('off')
        
        # 생성된 샘플들
        noise = np.random.normal(0, 1, (4, simple_gan.latent_dim))
        generated = simple_gan.generator.predict(noise, verbose=0)
        generated = 0.5 * generated + 0.5  # [0, 1] 범위로 변환
        
        axes[1, 0].imshow(generated[0, :, :, 0], cmap='gray')
        axes[1, 0].set_title('Generated Sample 1')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(generated[1, :, :, 0], cmap='gray')
        axes[1, 1].set_title('Generated Sample 2')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig('gan_training_results.png')
        print("   gan_training_results.png 저장 완료")
        
        # GAN 성능 분석
        print("\n[4] GAN 성능 분석...")
        
        final_d_loss = np.mean(d_losses[-50:])
        final_g_loss = np.mean(g_losses[-50:])
        
        print(f"   최종 판별자 손실: {final_d_loss:.4f}")
        print(f"   최종 생성자 손실: {final_g_loss:.4f}")
        
        # 생성 품질 평가 (간단한 방법)
        test_noise = np.random.normal(0, 1, (100, simple_gan.latent_dim))
        test_generated = simple_gan.generator.predict(test_noise, verbose=0)
        
        # 생성 이미지의 다양성 측정 (표준편차)
        diversity = np.std(test_generated)
        print(f"   생성 이미지 다양성 (std): {diversity:.4f}")
        
        # 조건부 GAN 데모 (간단 버전)
        print("\n[5] 조건부 GAN (cGAN) 데모...")
        
        y_train_subset = y_train[:1000]
        cgan = ConditionalGAN()
        
        print(f"   cGAN 생성자 파라미터: {cgan.generator.count_params():,}")
        print(f"   cGAN 판별자 파라미터: {cgan.discriminator.count_params():,}")
        
        # 특정 숫자 생성 테스트
        target_digits = [0, 1, 2, 3, 4, 5]
        noise = np.random.normal(0, 1, (len(target_digits), cgan.latent_dim))
        labels = np.array(target_digits)
        
        # 초기 생성 (훈련 전)
        initial_generated = cgan.generator.predict([noise, labels], verbose=0)
        
        print(f"   조건부 생성 테스트: 숫자 {target_digits} 생성 시도")
        
        print("\n" + "=" * 50)
        print("[완료] GAN 기초 실습 성공!")
        print("=" * 50)
        print("주요 결과:")
        print(f"- Simple GAN 훈련 완료 (500 epochs)")
        print(f"- 최종 D Loss: {final_d_loss:.4f}, G Loss: {final_g_loss:.4f}")
        print(f"- 생성 이미지 다양성: {diversity:.4f}")
        print(f"- 조건부 GAN 구조 구현 완료")
        print("생성된 파일:")
        print("- gan_training_results.png")
        print("- gan_images_epoch_*.png")
        
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    demonstrate_gan()