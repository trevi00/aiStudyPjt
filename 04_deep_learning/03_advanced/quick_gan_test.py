"""
GAN 빠른 테스트: 간단한 생성 모델
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("GAN 기초 - 생성 모델 빠른 테스트")
print("=" * 50)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers
    
    print(f"TensorFlow {tf.__version__} 사용")
    
    # 간단한 1D 데이터로 GAN 개념 데모
    print("\n[1] 간단한 1D GAN 데모...")
    
    # 실제 데이터: 가우시안 분포
    real_data = np.random.normal(4, 1.5, 1000)
    
    # 간단한 생성자
    def build_generator():
        model = models.Sequential([
            layers.Dense(16, activation='relu', input_shape=(10,)),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='linear')
        ])
        return model
    
    # 간단한 판별자
    def build_discriminator():
        model = models.Sequential([
            layers.Dense(32, activation='relu', input_shape=(1,)),
            layers.Dense(16, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        return model
    
    # 모델 생성
    generator = build_generator()
    discriminator = build_discriminator()
    
    print(f"   생성자 파라미터: {generator.count_params()}")
    print(f"   판별자 파라미터: {discriminator.count_params()}")
    
    # 옵티마이저
    g_optimizer = optimizers.Adam(0.001)
    d_optimizer = optimizers.Adam(0.001)
    
    # 훈련 함수
    @tf.function
    def train_step(real_data_batch):
        batch_size = tf.shape(real_data_batch)[0]
        
        # 노이즈 생성
        noise = tf.random.normal([batch_size, 10])
        
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            # 가짜 데이터 생성
            generated_data = generator(noise, training=True)
            
            # 판별자 예측
            real_output = discriminator(real_data_batch, training=True)
            fake_output = discriminator(generated_data, training=True)
            
            # 손실 계산
            gen_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.ones_like(fake_output), logits=fake_output))
            
            disc_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.ones_like(real_output), logits=real_output)) + \
                       tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.zeros_like(fake_output), logits=fake_output))
        
        # 그래디언트 적용
        gen_gradients = gen_tape.gradient(gen_loss, generator.trainable_variables)
        disc_gradients = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
        
        g_optimizer.apply_gradients(zip(gen_gradients, generator.trainable_variables))
        d_optimizer.apply_gradients(zip(disc_gradients, discriminator.trainable_variables))
        
        return gen_loss, disc_loss
    
    # 훈련
    print("\n[2] 1D GAN 훈련...")
    
    epochs = 200
    batch_size = 32
    
    gen_losses = []
    disc_losses = []
    
    for epoch in range(epochs):
        # 배치 생성
        idx = np.random.randint(0, len(real_data), batch_size)
        real_batch = real_data[idx].reshape(-1, 1).astype(np.float32)
        
        # 훈련 단계
        g_loss, d_loss = train_step(real_batch)
        
        gen_losses.append(float(g_loss))
        disc_losses.append(float(d_loss))
        
        if epoch % 50 == 0:
            print(f"   Epoch {epoch}: G_loss={g_loss:.4f}, D_loss={d_loss:.4f}")
    
    print("   1D GAN 훈련 완료")
    
    # 이미지 GAN (간단 버전)
    print("\n[3] 간단한 이미지 GAN...")
    
    # MNIST 데이터 (일부만)
    (x_train, _), _ = tf.keras.datasets.mnist.load_data()
    x_train = x_train[:500]  # 빠른 테스트용
    x_train = (x_train.astype('float32') - 127.5) / 127.5  # [-1, 1]
    x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
    
    print(f"   MNIST 데이터: {x_train.shape}")
    
    # 이미지 생성자
    def build_image_generator():
        model = models.Sequential([
            layers.Dense(7*7*64, input_shape=(100,)),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            layers.Reshape((7, 7, 64)),
            
            layers.Conv2DTranspose(32, (5, 5), strides=(2, 2), 
                                 padding='same', use_bias=False),
            layers.BatchNormalization(),
            layers.LeakyReLU(),
            
            layers.Conv2DTranspose(1, (5, 5), strides=(2, 2), 
                                 padding='same', use_bias=False, 
                                 activation='tanh')
        ])
        return model
    
    # 이미지 판별자
    def build_image_discriminator():
        model = models.Sequential([
            layers.Conv2D(32, (5, 5), strides=(2, 2), 
                         padding='same', input_shape=[28, 28, 1]),
            layers.LeakyReLU(),
            layers.Dropout(0.3),
            
            layers.Conv2D(64, (5, 5), strides=(2, 2), padding='same'),
            layers.LeakyReLU(),
            layers.Dropout(0.3),
            
            layers.Flatten(),
            layers.Dense(1)
        ])
        return model
    
    img_generator = build_image_generator()
    img_discriminator = build_image_discriminator()
    
    print(f"   이미지 생성자 파라미터: {img_generator.count_params():,}")
    print(f"   이미지 판별자 파라미터: {img_discriminator.count_params():,}")
    
    # 간단한 이미지 생성 테스트
    print("\n[4] 이미지 생성 테스트...")
    
    # 초기 생성 (훈련 전)
    test_noise = tf.random.normal([9, 100])
    initial_generated = img_generator(test_noise, training=False)
    
    print(f"   생성된 이미지 형태: {initial_generated.shape}")
    
    # 결과 시각화
    print("\n[5] 결과 시각화...")
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    
    # 1D GAN 결과
    axes[0, 0].hist(real_data, bins=50, alpha=0.7, label='Real Data')
    
    # 생성된 1D 데이터
    noise = np.random.normal(0, 1, (1000, 10))
    generated_1d = generator.predict(noise, verbose=0).flatten()
    axes[0, 0].hist(generated_1d, bins=50, alpha=0.7, label='Generated Data')
    axes[0, 0].set_title('1D GAN: Real vs Generated')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 1D GAN 훈련 과정
    axes[0, 1].plot(gen_losses, label='Generator Loss')
    axes[0, 1].plot(disc_losses, label='Discriminator Loss')
    axes[0, 1].set_title('1D GAN Training')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 실제 MNIST 샘플
    axes[0, 2].imshow(x_train[0, :, :, 0], cmap='gray')
    axes[0, 2].set_title('Real MNIST')
    axes[0, 2].axis('off')
    
    # 생성된 이미지들 (초기)
    for i in range(6):
        row = (i // 3) + 1
        col = i % 3
        img = (initial_generated[i, :, :, 0] + 1) / 2  # [-1,1] -> [0,1]
        axes[row, col].imshow(img, cmap='gray')
        axes[row, col].set_title(f'Generated Image {i+1}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig('quick_gan_test.png')
    print("   quick_gan_test.png 저장 완료")
    
    # GAN 핵심 개념 요약
    print("\n[6] GAN 핵심 개념 요약...")
    
    print("   [게임 이론적 관점]")
    print("   - 생성자: 가짜 데이터로 판별자를 속이려 함")
    print("   - 판별자: 진짜와 가짜를 구별하려 함")
    print("   - 균형점: 생성자가 진짜 같은 데이터 생성")
    
    print("\n   [훈련 안정성]")
    print(f"   - 최종 생성자 손실: {gen_losses[-1]:.4f}")
    print(f"   - 최종 판별자 손실: {disc_losses[-1]:.4f}")
    print(f"   - 손실 비율: {gen_losses[-1]/disc_losses[-1]:.2f}")
    
    # 생성 품질 평가
    real_mean = np.mean(real_data)
    generated_mean = np.mean(generated_1d)
    real_std = np.std(real_data)
    generated_std = np.std(generated_1d)
    
    print("\n   [생성 품질 (1D)]")
    print(f"   - 실제 데이터: 평균={real_mean:.2f}, 표준편차={real_std:.2f}")
    print(f"   - 생성 데이터: 평균={generated_mean:.2f}, 표준편차={generated_std:.2f}")
    print(f"   - 평균 오차: {abs(real_mean - generated_mean):.2f}")
    print(f"   - 표준편차 오차: {abs(real_std - generated_std):.2f}")
    
    print("\n" + "=" * 50)
    print("[완료] GAN 기초 테스트 성공!")
    print("=" * 50)
    print("생성된 파일: quick_gan_test.png")
    print(f"1D GAN: {generator.count_params()} 파라미터")
    print(f"Image GAN: {img_generator.count_params():,} 파라미터")
    print(f"1D 생성 품질: 평균 오차 {abs(real_mean - generated_mean):.3f}")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()