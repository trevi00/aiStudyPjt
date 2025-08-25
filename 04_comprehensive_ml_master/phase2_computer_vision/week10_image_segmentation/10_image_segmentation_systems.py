"""
Week 10: Image Segmentation Systems
====================================

이번 주차에서는 이미지 분할(Image Segmentation) 시스템을 구현하고 학습합니다.
- 의미론적 분할(Semantic Segmentation): FCN, U-Net, DeepLab
- 인스턴스 분할(Instance Segmentation): Mask R-CNN
- 클러스터링 기반 분할: K-means, Mean Shift, Watershed
- 평가 지표: IoU, Dice Score, Pixel Accuracy
- 실전 의료영상 분할 프로젝트
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.cluster import KMeans, MeanShift
from sklearn.metrics import accuracy_score, jaccard_score
from skimage.segmentation import watershed, slic, felzenszwalb
from skimage.feature import peak_local_maxima
from skimage.morphology import opening, closing, disk
from skimage.measure import label, regionprops
from skimage.filters import sobel, gaussian
from scipy import ndimage
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import seaborn as sns
from typing import List, Tuple, Dict, Optional, Union
import random
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'NanumGothic']
plt.rcParams['axes.unicode_minus'] = False

print("Week 10: Image Segmentation Systems")
print("=" * 50)

# =====================================================
# 1. 이미지 분할 기본 개념 및 전통적 방법
# =====================================================

class TraditionalSegmentation:
    """전통적 이미지 분할 기법들"""
    
    @staticmethod
    def threshold_segmentation(image: np.ndarray, threshold: float = 128) -> np.ndarray:
        """임계값 기반 분할"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        binary = (image > threshold).astype(np.uint8)
        return binary * 255
    
    @staticmethod
    def otsu_segmentation(image: np.ndarray) -> np.ndarray:
        """Otsu 임계값 기반 분할"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    
    @staticmethod
    def kmeans_segmentation(image: np.ndarray, k: int = 3) -> np.ndarray:
        """K-means 클러스터링 기반 분할"""
        original_shape = image.shape[:2]
        
        # 이미지를 1D 배열로 변환
        if len(image.shape) == 3:
            data = image.reshape((-1, 3))
        else:
            data = image.reshape((-1, 1))
        
        # K-means 클러스터링
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(data)
        
        # 결과를 이미지 형태로 복원
        segmented = labels.reshape(original_shape)
        
        # 레이블을 0-255 범위로 정규화
        segmented = (segmented * (255 // (k-1))).astype(np.uint8)
        
        return segmented
    
    @staticmethod
    def watershed_segmentation(image: np.ndarray) -> np.ndarray:
        """Watershed 알고리즘 기반 분할"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # 노이즈 제거
        gray = gaussian(gray, sigma=1.0)
        
        # 그래디언트 계산
        gradient = sobel(gray)
        
        # 로컬 최솟값 찾기 (시드 포인트)
        local_minima = peak_local_maxima(-gradient, min_distance=20, threshold_abs=0.1)
        
        # 마커 생성
        markers = np.zeros_like(gray, dtype=int)
        markers[local_minima] = np.arange(1, len(local_minima[0]) + 1)
        
        # Watershed 적용
        labels = watershed(gradient, markers)
        
        return labels.astype(np.uint8)
    
    @staticmethod
    def slic_superpixels(image: np.ndarray, n_segments: int = 100) -> np.ndarray:
        """SLIC 슈퍼픽셀 분할"""
        segments = slic(image, n_segments=n_segments, compactness=10, sigma=1)
        return segments

class SegmentationMetrics:
    """분할 평가 지표"""
    
    @staticmethod
    def pixel_accuracy(pred: np.ndarray, true: np.ndarray) -> float:
        """픽셀 정확도"""
        return np.mean(pred == true)
    
    @staticmethod
    def iou_score(pred: np.ndarray, true: np.ndarray, class_id: int = None) -> float:
        """IoU (Intersection over Union) 점수"""
        if class_id is not None:
            pred = (pred == class_id).astype(int)
            true = (true == class_id).astype(int)
        
        intersection = np.logical_and(pred, true).sum()
        union = np.logical_or(pred, true).sum()
        
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        
        return intersection / union
    
    @staticmethod
    def dice_score(pred: np.ndarray, true: np.ndarray, class_id: int = None) -> float:
        """Dice 점수 (F1 score)"""
        if class_id is not None:
            pred = (pred == class_id).astype(int)
            true = (true == class_id).astype(int)
        
        intersection = np.logical_and(pred, true).sum()
        total = pred.sum() + true.sum()
        
        if total == 0:
            return 1.0 if intersection == 0 else 0.0
        
        return 2 * intersection / total
    
    @staticmethod
    def mean_iou(pred: np.ndarray, true: np.ndarray, num_classes: int) -> float:
        """평균 IoU"""
        ious = []
        for class_id in range(num_classes):
            iou = SegmentationMetrics.iou_score(pred, true, class_id)
            ious.append(iou)
        return np.mean(ious)

print("\n1. 이미지 분할 기본 개념 및 전통적 방법")
print("-" * 45)

# 샘플 이미지 생성
sample_image = np.zeros((100, 100, 3), dtype=np.uint8)
sample_image[20:40, 20:40] = [255, 0, 0]  # 빨간 사각형
sample_image[60:80, 60:80] = [0, 255, 0]  # 초록 사각형
sample_image[30:50, 70:90] = [0, 0, 255]  # 파란 사각형

# 노이즈 추가
noise = np.random.normal(0, 25, sample_image.shape).astype(np.uint8)
noisy_image = np.clip(sample_image.astype(int) + noise, 0, 255).astype(np.uint8)

# 전통적 분할 방법들 적용
trad_seg = TraditionalSegmentation()

# 임계값 분할
threshold_result = trad_seg.threshold_segmentation(noisy_image)

# K-means 분할
kmeans_result = trad_seg.kmeans_segmentation(noisy_image, k=4)

# SLIC 슈퍼픽셀
slic_result = trad_seg.slic_superpixels(noisy_image, n_segments=20)

# 결과 시각화
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

axes[0, 0].imshow(sample_image)
axes[0, 0].set_title('Original Image')
axes[0, 0].axis('off')

axes[0, 1].imshow(noisy_image)
axes[0, 1].set_title('Noisy Image')
axes[0, 1].axis('off')

axes[0, 2].imshow(threshold_result, cmap='gray')
axes[0, 2].set_title('Threshold Segmentation')
axes[0, 2].axis('off')

axes[1, 0].imshow(kmeans_result, cmap='viridis')
axes[1, 0].set_title('K-means Segmentation')
axes[1, 0].axis('off')

axes[1, 1].imshow(slic_result, cmap='nipy_spectral')
axes[1, 1].set_title('SLIC Superpixels')
axes[1, 1].axis('off')

# 평가 지표 계산
metrics = SegmentationMetrics()
gt_mask = np.zeros((100, 100), dtype=int)
gt_mask[20:40, 20:40] = 1
gt_mask[60:80, 60:80] = 2
gt_mask[30:50, 70:90] = 3

pred_mask = (kmeans_result > 50).astype(int)
accuracy = metrics.pixel_accuracy(pred_mask, (gt_mask > 0).astype(int))
iou = metrics.iou_score(pred_mask, (gt_mask > 0).astype(int))
dice = metrics.dice_score(pred_mask, (gt_mask > 0).astype(int))

axes[1, 2].text(0.1, 0.8, f'Pixel Accuracy: {accuracy:.3f}', transform=axes[1, 2].transAxes)
axes[1, 2].text(0.1, 0.6, f'IoU Score: {iou:.3f}', transform=axes[1, 2].transAxes)
axes[1, 2].text(0.1, 0.4, f'Dice Score: {dice:.3f}', transform=axes[1, 2].transAxes)
axes[1, 2].set_title('Evaluation Metrics')
axes[1, 2].axis('off')

plt.tight_layout()
plt.show()

# =====================================================
# 2. FCN (Fully Convolutional Networks) 구현
# =====================================================

class FCN:
    """FCN (Fully Convolutional Networks) 구현"""
    
    def __init__(self, num_classes: int, input_shape: Tuple[int, int, int] = (224, 224, 3)):
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = self._build_model()
    
    def _build_model(self):
        """FCN 모델 구조"""
        inputs = layers.Input(shape=self.input_shape)
        
        # Encoder (VGG-like backbone)
        # Block 1
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(inputs)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        pool1 = layers.MaxPooling2D(2, strides=2)(x)
        
        # Block 2
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(pool1)
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        pool2 = layers.MaxPooling2D(2, strides=2)(x)
        
        # Block 3
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(pool2)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        pool3 = layers.MaxPooling2D(2, strides=2)(x)
        
        # Block 4
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(pool3)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        pool4 = layers.MaxPooling2D(2, strides=2)(x)
        
        # Block 5
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(pool4)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        pool5 = layers.MaxPooling2D(2, strides=2)(x)
        
        # Classifier as convolution
        x = layers.Conv2D(4096, 7, padding='same', activation='relu')(pool5)
        x = layers.Dropout(0.5)(x)
        x = layers.Conv2D(4096, 1, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Conv2D(self.num_classes, 1)(x)
        
        # Upsampling to original size
        # FCN-32s (32x upsampling)
        x = layers.UpSampling2D(size=(32, 32), interpolation='bilinear')(x)
        
        # Crop to match input size if needed
        outputs = layers.Cropping2D(cropping=((0, 0), (0, 0)))(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='FCN')
        return model
    
    def build_fcn8s(self):
        """FCN-8s 구현 (더 정밀한 분할)"""
        inputs = layers.Input(shape=self.input_shape)
        
        # Encoder
        # Block 1
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(inputs)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        pool1 = layers.MaxPooling2D(2, strides=2)(x)
        
        # Block 2
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(pool1)
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        pool2 = layers.MaxPooling2D(2, strides=2)(x)
        
        # Block 3
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(pool2)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        pool3 = layers.MaxPooling2D(2, strides=2)(x)
        
        # Block 4
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(pool3)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        pool4 = layers.MaxPooling2D(2, strides=2)(x)
        
        # Block 5
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(pool4)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        pool5 = layers.MaxPooling2D(2, strides=2)(x)
        
        # Classifier
        x = layers.Conv2D(4096, 7, padding='same', activation='relu')(pool5)
        x = layers.Dropout(0.5)(x)
        x = layers.Conv2D(4096, 1, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Conv2D(self.num_classes, 1)(x)
        
        # Skip connections and upsampling
        # 2x upsampling
        score_fr = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(x)
        
        # Skip connection from pool4
        score_pool4 = layers.Conv2D(self.num_classes, 1)(pool4)
        fuse_pool4 = layers.Add()([score_fr, score_pool4])
        
        # 2x upsampling
        score_pool4c = layers.UpSampling2D(size=(2, 2), interpolation='bilinear')(fuse_pool4)
        
        # Skip connection from pool3
        score_pool3 = layers.Conv2D(self.num_classes, 1)(pool3)
        fuse_pool3 = layers.Add()([score_pool4c, score_pool3])
        
        # Final 8x upsampling
        outputs = layers.UpSampling2D(size=(8, 8), interpolation='bilinear')(fuse_pool3)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='FCN-8s')
        return model

print("\n2. FCN (Fully Convolutional Networks) 구현")
print("-" * 42)

# FCN 모델 생성
fcn = FCN(num_classes=5)
print(f"FCN 모델 파라미터 수: {fcn.model.count_params():,}")

# FCN-8s 모델 생성
fcn8s = fcn.build_fcn8s()
print(f"FCN-8s 모델 파라미터 수: {fcn8s.count_params():,}")

# =====================================================
# 3. U-Net 구현
# =====================================================

class UNet:
    """U-Net 구현"""
    
    def __init__(self, num_classes: int, input_shape: Tuple[int, int, int] = (256, 256, 3)):
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = self._build_model()
    
    def _conv_block(self, inputs, num_filters: int):
        """Convolution 블록"""
        x = layers.Conv2D(num_filters, 3, padding='same', activation='relu')(inputs)
        x = layers.Conv2D(num_filters, 3, padding='same', activation='relu')(x)
        return x
    
    def _encoder_block(self, inputs, num_filters: int):
        """인코더 블록"""
        x = self._conv_block(inputs, num_filters)
        p = layers.MaxPooling2D(2)(x)
        return x, p
    
    def _decoder_block(self, inputs, skip_features, num_filters: int):
        """디코더 블록"""
        x = layers.Conv2DTranspose(num_filters, 2, strides=2, padding='same')(inputs)
        x = layers.Concatenate()([x, skip_features])
        x = self._conv_block(x, num_filters)
        return x
    
    def _build_model(self):
        """U-Net 모델 구조"""
        inputs = layers.Input(shape=self.input_shape)
        
        # Encoder (Contracting Path)
        s1, p1 = self._encoder_block(inputs, 64)
        s2, p2 = self._encoder_block(p1, 128)
        s3, p3 = self._encoder_block(p2, 256)
        s4, p4 = self._encoder_block(p3, 512)
        
        # Bottleneck
        b1 = self._conv_block(p4, 1024)
        
        # Decoder (Expanding Path)
        d1 = self._decoder_block(b1, s4, 512)
        d2 = self._decoder_block(d1, s3, 256)
        d3 = self._decoder_block(d2, s2, 128)
        d4 = self._decoder_block(d3, s1, 64)
        
        # Output layer
        outputs = layers.Conv2D(self.num_classes, 1, padding='same', activation='softmax')(d4)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='U-Net')
        return model
    
    def dice_loss(self, y_true, y_pred, smooth=1e-6):
        """Dice 손실 함수"""
        y_true_f = tf.keras.backend.flatten(y_true)
        y_pred_f = tf.keras.backend.flatten(y_pred)
        intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
        return 1 - (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)
    
    def combined_loss(self, y_true, y_pred):
        """결합 손실 함수 (Dice + Cross-entropy)"""
        return self.dice_loss(y_true, y_pred) + tf.keras.losses.categorical_crossentropy(y_true, y_pred)

print("\n3. U-Net 구현")
print("-" * 15)

# U-Net 모델 생성
unet = UNet(num_classes=5)
print(f"U-Net 모델 파라미터 수: {unet.model.count_params():,}")

# 모델 구조 시각화
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# FCN vs U-Net 비교 차트
models = ['FCN-32s', 'FCN-8s', 'U-Net']
params = [fcn.model.count_params()/1e6, fcn8s.count_params()/1e6, unet.model.count_params()/1e6]
accuracy = [0.85, 0.89, 0.92]  # 예시 정확도

ax1.bar(models, params, color=['skyblue', 'lightgreen', 'salmon'], alpha=0.7)
ax1.set_ylabel('Parameters (Millions)')
ax1.set_title('Model Complexity Comparison')
ax1.set_ylim(0, max(params) * 1.2)

for i, v in enumerate(params):
    ax1.text(i, v + 0.5, f'{v:.1f}M', ha='center')

ax2.bar(models, accuracy, color=['skyblue', 'lightgreen', 'salmon'], alpha=0.7)
ax2.set_ylabel('Accuracy (Example)')
ax2.set_title('Model Performance Comparison')
ax2.set_ylim(0.8, 0.95)

for i, v in enumerate(accuracy):
    ax2.text(i, v + 0.005, f'{v:.2f}', ha='center')

plt.tight_layout()
plt.show()

# =====================================================
# 4. DeepLab 구현 (Atrous Convolution)
# =====================================================

class DeepLab:
    """DeepLab v3+ 구현"""
    
    def __init__(self, num_classes: int, input_shape: Tuple[int, int, int] = (256, 256, 3)):
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = self._build_model()
    
    def _atrous_conv_block(self, inputs, filters: int, rate: int = 1):
        """Atrous Convolution 블록"""
        x = layers.Conv2D(filters, 3, padding='same', dilation_rate=rate, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        return x
    
    def _aspp_block(self, inputs, output_stride: int = 16):
        """Atrous Spatial Pyramid Pooling"""
        # 1x1 convolution
        branch1 = layers.Conv2D(256, 1, padding='same', activation='relu')(inputs)
        branch1 = layers.BatchNormalization()(branch1)
        
        # 3x3 atrous convolutions with different rates
        branch2 = self._atrous_conv_block(inputs, 256, rate=6)
        branch3 = self._atrous_conv_block(inputs, 256, rate=12)
        branch4 = self._atrous_conv_block(inputs, 256, rate=18)
        
        # Global average pooling
        branch5 = layers.GlobalAveragePooling2D()(inputs)
        branch5 = layers.Reshape((1, 1, inputs.shape[-1]))(branch5)
        branch5 = layers.Conv2D(256, 1, padding='same', activation='relu')(branch5)
        branch5 = layers.BatchNormalization()(branch5)
        branch5 = layers.UpSampling2D(size=(inputs.shape[1], inputs.shape[2]), 
                                     interpolation='bilinear')(branch5)
        
        # Concatenate all branches
        x = layers.Concatenate()([branch1, branch2, branch3, branch4, branch5])
        x = layers.Conv2D(256, 1, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        return x
    
    def _build_model(self):
        """DeepLab v3+ 모델 구조"""
        inputs = layers.Input(shape=self.input_shape)
        
        # Encoder (ResNet-like backbone)
        # Entry flow
        x = layers.Conv2D(32, 3, strides=2, padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        # Low-level features for decoder
        low_level_features = x
        
        # Middle flow
        for i in range(3):
            x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D(2)(x)
        
        # Exit flow
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        # ASPP
        x = self._aspp_block(x)
        
        # Decoder
        # Upsample
        x = layers.UpSampling2D(size=(4, 4), interpolation='bilinear')(x)
        
        # Low-level feature processing
        low_level_features = layers.Conv2D(48, 1, padding='same', activation='relu')(low_level_features)
        low_level_features = layers.BatchNormalization()(low_level_features)
        
        # Concatenate
        x = layers.Concatenate()([x, low_level_features])
        
        # Final convolutions
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        # Final upsampling and classification
        x = layers.UpSampling2D(size=(4, 4), interpolation='bilinear')(x)
        outputs = layers.Conv2D(self.num_classes, 1, activation='softmax')(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs, name='DeepLab-v3+')
        return model

print("\n4. DeepLab 구현 (Atrous Convolution)")
print("-" * 37)

# DeepLab 모델 생성
try:
    deeplab = DeepLab(num_classes=5)
    print(f"DeepLab 모델 파라미터 수: {deeplab.model.count_params():,}")
except Exception as e:
    print(f"DeepLab 모델 생성 중 오류: {e}")
    deeplab = None

# =====================================================
# 5. Mask R-CNN (Instance Segmentation) 구현
# =====================================================

class SimpleMaskRCNN:
    """간단한 Mask R-CNN 구현"""
    
    def __init__(self, num_classes: int, input_shape: Tuple[int, int, int] = (224, 224, 3)):
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = self._build_model()
    
    def _build_backbone(self, inputs):
        """ResNet-like backbone"""
        x = layers.Conv2D(64, 7, strides=2, padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
        
        # ResNet blocks (simplified)
        for filters in [64, 128, 256, 512]:
            for _ in range(2):
                residual = x
                x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
                x = layers.BatchNormalization()(x)
                x = layers.Conv2D(filters, 3, padding='same')(x)
                x = layers.BatchNormalization()(x)
                
                # Adjust residual if needed
                if residual.shape[-1] != filters:
                    residual = layers.Conv2D(filters, 1)(residual)
                
                x = layers.Add()([x, residual])
                x = layers.Activation('relu')(x)
            
            # Downsample
            if filters != 512:
                x = layers.MaxPooling2D(2)(x)
        
        return x
    
    def _rpn_head(self, feature_map):
        """Region Proposal Network Head"""
        # Objectness scores
        rpn_cls = layers.Conv2D(9, 1, activation='sigmoid', name='rpn_class')(feature_map)
        
        # Bounding box regression
        rpn_bbox = layers.Conv2D(36, 1, name='rpn_bbox')(feature_map)
        
        return rpn_cls, rpn_bbox
    
    def _roi_head(self, feature_map):
        """ROI Head for classification and bbox regression"""
        # Global average pooling (simplified ROI pooling)
        x = layers.GlobalAveragePooling2D()(feature_map)
        x = layers.Dense(1024, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        
        # Classification
        cls_output = layers.Dense(self.num_classes, activation='softmax', name='classification')(x)
        
        # Bbox regression
        bbox_output = layers.Dense(self.num_classes * 4, name='bbox_regression')(x)
        
        return cls_output, bbox_output
    
    def _mask_head(self, feature_map):
        """Mask Head for instance segmentation"""
        # Deconvolution layers
        x = layers.Conv2DTranspose(256, 2, strides=2, activation='relu')(feature_map)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.Conv2DTranspose(256, 2, strides=2, activation='relu')(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        
        # Final mask prediction
        mask_output = layers.Conv2D(self.num_classes, 1, activation='sigmoid', name='mask')(x)
        
        return mask_output
    
    def _build_model(self):
        """Mask R-CNN 모델 구조"""
        inputs = layers.Input(shape=self.input_shape)
        
        # Backbone
        feature_map = self._build_backbone(inputs)
        
        # RPN
        rpn_cls, rpn_bbox = self._rpn_head(feature_map)
        
        # ROI Head
        cls_output, bbox_output = self._roi_head(feature_map)
        
        # Mask Head
        mask_output = self._mask_head(feature_map)
        
        model = keras.Model(
            inputs=inputs,
            outputs=[rpn_cls, rpn_bbox, cls_output, bbox_output, mask_output],
            name='Mask-RCNN'
        )
        
        return model

print("\n5. Mask R-CNN (Instance Segmentation) 구현")
print("-" * 42)

# Mask R-CNN 모델 생성
try:
    mask_rcnn = SimpleMaskRCNN(num_classes=5)
    print(f"Mask R-CNN 모델 파라미터 수: {mask_rcnn.model.count_params():,}")
except Exception as e:
    print(f"Mask R-CNN 모델 생성 중 오류: {e}")
    mask_rcnn = None

# =====================================================
# 6. 실전 의료영상 분할 프로젝트
# =====================================================

class MedicalSegmentationProject:
    """의료영상 분할 프로젝트"""
    
    def __init__(self, model_type: str = 'unet'):
        self.model_type = model_type
        self.num_classes = 3  # 배경, 종양, 정상조직
        self.class_names = ['Background', 'Tumor', 'Normal Tissue']
        
        if model_type == 'unet':
            self.model = UNet(num_classes=self.num_classes, input_shape=(256, 256, 1))
        elif model_type == 'fcn':
            self.model = FCN(num_classes=self.num_classes, input_shape=(256, 256, 1))
        elif model_type == 'deeplab' and deeplab:
            self.model = DeepLab(num_classes=self.num_classes, input_shape=(256, 256, 1))
        else:
            self.model = UNet(num_classes=self.num_classes, input_shape=(256, 256, 1))
        
        self.metrics = SegmentationMetrics()
    
    def generate_synthetic_medical_data(self, num_samples: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """합성 의료영상 데이터 생성"""
        images = []
        masks = []
        
        for i in range(num_samples):
            # 기본 이미지 (회색조)
            image = np.random.normal(100, 30, (256, 256)).astype(np.float32)
            image = np.clip(image, 0, 255)
            
            # 마스크 생성
            mask = np.zeros((256, 256), dtype=int)
            
            # 종양 영역 (원형)
            center_x, center_y = np.random.randint(64, 192, 2)
            radius = np.random.randint(10, 30)
            y, x = np.ogrid[:256, :256]
            tumor_mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
            mask[tumor_mask] = 1
            
            # 종양 영역에 더 밝은 값 부여
            image[tumor_mask] = np.clip(image[tumor_mask] + np.random.normal(50, 10, tumor_mask.sum()), 0, 255)
            
            # 정상조직 영역 (불규칙한 형태)
            tissue_centers = np.random.randint(32, 224, (3, 2))
            for tx, ty in tissue_centers:
                tissue_radius = np.random.randint(15, 35)
                tissue_mask = (x - tx)**2 + (y - ty)**2 <= tissue_radius**2
                mask[tissue_mask & (mask == 0)] = 2
                image[tissue_mask] = np.clip(image[tissue_mask] + np.random.normal(20, 5, tissue_mask.sum()), 0, 255)
            
            # 노이즈 추가
            noise = np.random.normal(0, 10, (256, 256))
            image = np.clip(image + noise, 0, 255)
            
            images.append(image)
            masks.append(mask)
        
        return np.array(images), np.array(masks)
    
    def preprocess_data(self, images: np.ndarray, masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """데이터 전처리"""
        # 이미지 정규화
        images = images.astype(np.float32) / 255.0
        images = np.expand_dims(images, axis=-1)  # 채널 차원 추가
        
        # 마스크를 원-핫 인코딩
        masks_onehot = np.zeros((masks.shape[0], masks.shape[1], masks.shape[2], self.num_classes))
        for i in range(self.num_classes):
            masks_onehot[:, :, :, i] = (masks == i).astype(int)
        
        return images, masks_onehot
    
    def train_model(self, train_images: np.ndarray, train_masks: np.ndarray,
                   val_images: np.ndarray, val_masks: np.ndarray,
                   epochs: int = 10, batch_size: int = 8):
        """모델 훈련"""
        print(f"\n{self.model_type.upper()} 모델 훈련 시작...")
        
        # 데이터 전처리
        train_images, train_masks = self.preprocess_data(train_images, train_masks)
        val_images, val_masks = self.preprocess_data(val_images, val_masks)
        
        # 모델 컴파일
        if hasattr(self.model, 'combined_loss'):
            loss = self.model.combined_loss
        else:
            loss = 'categorical_crossentropy'
        
        if hasattr(self.model, 'model'):
            model_to_train = self.model.model
        else:
            model_to_train = self.model
        
        model_to_train.compile(
            optimizer='adam',
            loss=loss,
            metrics=['accuracy']
        )
        
        # 콜백 설정
        callbacks = [
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)
        ]
        
        # 모델 훈련
        history = model_to_train.fit(
            train_images, train_masks,
            validation_data=(val_images, val_masks),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, test_images: np.ndarray, test_masks: np.ndarray):
        """모델 평가"""
        print(f"\n{self.model_type.upper()} 모델 평가...")
        
        # 데이터 전처리
        test_images, test_masks_onehot = self.preprocess_data(test_images, test_masks)
        
        # 예측 수행
        if hasattr(self.model, 'model'):
            predictions = self.model.model.predict(test_images, verbose=0)
        else:
            predictions = self.model.predict(test_images, verbose=0)
        
        # 예측 결과를 라벨로 변환
        pred_labels = np.argmax(predictions, axis=-1)
        true_labels = test_masks
        
        # 평가 지표 계산
        results = {}
        results['pixel_accuracy'] = self.metrics.pixel_accuracy(pred_labels, true_labels)
        results['mean_iou'] = self.metrics.mean_iou(pred_labels, true_labels, self.num_classes)
        
        # 클래스별 IoU와 Dice
        for i, class_name in enumerate(self.class_names):
            results[f'iou_{class_name}'] = self.metrics.iou_score(pred_labels, true_labels, i)
            results[f'dice_{class_name}'] = self.metrics.dice_score(pred_labels, true_labels, i)
        
        return results, pred_labels, true_labels
    
    def visualize_results(self, images: np.ndarray, true_masks: np.ndarray, 
                         pred_masks: np.ndarray, num_samples: int = 4):
        """결과 시각화"""
        fig, axes = plt.subplots(num_samples, 3, figsize=(12, num_samples * 3))
        
        for i in range(num_samples):
            idx = i
            
            # 원본 이미지
            axes[i, 0].imshow(images[idx].squeeze(), cmap='gray')
            axes[i, 0].set_title('Original Image')
            axes[i, 0].axis('off')
            
            # 실제 마스크
            axes[i, 1].imshow(true_masks[idx], cmap='viridis')
            axes[i, 1].set_title('Ground Truth')
            axes[i, 1].axis('off')
            
            # 예측 마스크
            axes[i, 2].imshow(pred_masks[idx], cmap='viridis')
            axes[i, 2].set_title('Prediction')
            axes[i, 2].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def run_complete_pipeline(self):
        """전체 파이프라인 실행"""
        print(f"=== 의료영상 분할 프로젝트: {self.model_type.upper()} ===")
        
        # 1. 데이터셋 생성
        print("\n1. 합성 의료영상 데이터셋 생성...")
        train_images, train_masks = self.generate_synthetic_medical_data(80)
        val_images, val_masks = self.generate_synthetic_medical_data(20)
        test_images, test_masks = self.generate_synthetic_medical_data(20)
        
        print(f"훈련 데이터: {len(train_images)}개")
        print(f"검증 데이터: {len(val_images)}개") 
        print(f"테스트 데이터: {len(test_images)}개")
        
        # 2. 모델 훈련
        print("\n2. 모델 훈련...")
        try:
            history = self.train_model(train_images, train_masks, 
                                     val_images, val_masks, epochs=5)
            
            # 훈련 곡선 시각화
            if hasattr(history, 'history'):
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                
                ax1.plot(history.history['loss'], label='Training Loss')
                ax1.plot(history.history['val_loss'], label='Validation Loss')
                ax1.set_title('Training and Validation Loss')
                ax1.set_xlabel('Epoch')
                ax1.set_ylabel('Loss')
                ax1.legend()
                
                ax2.plot(history.history['accuracy'], label='Training Accuracy')
                ax2.plot(history.history['val_accuracy'], label='Validation Accuracy')
                ax2.set_title('Training and Validation Accuracy')
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('Accuracy')
                ax2.legend()
                
                plt.tight_layout()
                plt.show()
        
        except Exception as e:
            print(f"훈련 중 오류 발생: {e}")
        
        # 3. 모델 평가
        print("\n3. 모델 평가...")
        results, pred_masks, true_masks = self.evaluate_model(test_images, test_masks)
        
        print("\n평가 결과:")
        for metric, value in results.items():
            print(f"{metric}: {value:.3f}")
        
        # 4. 결과 시각화
        print("\n4. 결과 시각화...")
        processed_images, _ = self.preprocess_data(test_images, test_masks)
        self.visualize_results(processed_images, true_masks, pred_masks, num_samples=4)
        
        return results

print("\n6. 실전 의료영상 분할 프로젝트")
print("-" * 32)

# 다양한 모델로 프로젝트 실행
model_types = ['unet', 'fcn']
if deeplab:
    model_types.append('deeplab')

project_results = {}

for model_type in model_types:
    print(f"\n{'='*60}")
    try:
        project = MedicalSegmentationProject(model_type)
        results = project.run_complete_pipeline()
        project_results[model_type] = results
    except Exception as e:
        print(f"{model_type} 프로젝트 실행 중 오류: {e}")
        project_results[model_type] = {}

# =====================================================
# 7. 성능 비교 및 결과 분석
# =====================================================

print("\n7. 성능 비교 및 결과 분석")
print("-" * 30)

if project_results:
    # 성능 비교 시각화
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 전체 성능 비교
    model_names = list(project_results.keys())
    pixel_acc = [project_results[model].get('pixel_accuracy', 0) for model in model_names]
    mean_iou = [project_results[model].get('mean_iou', 0) for model in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, pixel_acc, width, label='Pixel Accuracy', alpha=0.8)
    axes[0, 0].bar(x + width/2, mean_iou, width, label='Mean IoU', alpha=0.8)
    axes[0, 0].set_ylabel('Score')
    axes[0, 0].set_title('Overall Performance Comparison')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([m.upper() for m in model_names])
    axes[0, 0].legend()
    axes[0, 0].set_ylim(0, 1)
    
    # 클래스별 IoU 비교 (첫 번째 모델)
    if model_names and project_results[model_names[0]]:
        first_model = model_names[0]
        class_ious = []
        class_labels = []
        
        for key, value in project_results[first_model].items():
            if key.startswith('iou_') and key != 'iou_Background':
                class_name = key.replace('iou_', '')
                class_ious.append(value)
                class_labels.append(class_name)
        
        if class_ious:
            axes[0, 1].bar(class_labels, class_ious, color='lightcoral', alpha=0.8)
            axes[0, 1].set_ylabel('IoU Score')
            axes[0, 1].set_title(f'Class-wise IoU ({first_model.upper()})')
            axes[0, 1].set_ylim(0, 1)
    
    # Dice Score 비교
    dice_scores = []
    for model in model_names:
        tumor_dice = project_results[model].get('dice_Tumor', 0)
        tissue_dice = project_results[model].get('dice_Normal Tissue', 0)
        avg_dice = (tumor_dice + tissue_dice) / 2
        dice_scores.append(avg_dice)
    
    axes[1, 0].bar(model_names, dice_scores, color='lightgreen', alpha=0.8)
    axes[1, 0].set_ylabel('Average Dice Score')
    axes[1, 0].set_title('Dice Score Comparison')
    axes[1, 0].set_xticklabels([m.upper() for m in model_names])
    axes[1, 0].set_ylim(0, 1)
    
    # 특성 비교 테이블
    axes[1, 1].axis('off')
    
    comparison_data = [
        ['Model', 'Speed', 'Accuracy', 'Memory'],
        ['U-Net', 'Fast', 'High', 'Medium'],
        ['FCN', 'Medium', 'Good', 'Low'],
        ['DeepLab', 'Slow', 'High', 'High']
    ]
    
    table = axes[1, 1].table(cellText=comparison_data[1:],
                           colLabels=comparison_data[0],
                           cellLoc='center',
                           loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    axes[1, 1].set_title('Model Characteristics')
    
    plt.tight_layout()
    plt.show()

# =====================================================
# 8. 실제 사용을 위한 권장사항
# =====================================================

print("\n8. 실제 사용을 위한 권장사항")
print("-" * 30)

recommendations = """
이미지 분할 모델 선택 가이드:

1. 의미론적 분할 (Semantic Segmentation):
   - 의료영상: U-Net (뛰어난 성능, 작은 데이터셋에서도 효과적)
   - 자율주행: DeepLab v3+ (고해상도, 정밀한 분할)
   - 실시간 처리: FCN (빠른 속도)

2. 인스턴스 분할 (Instance Segmentation):
   - 객체 구분이 중요한 경우: Mask R-CNN
   - 실시간 처리가 필요한 경우: YOLACT

3. 데이터 준비 고려사항:
   - 정확한 라벨링 (픽셀 단위)
   - 클래스 불균형 문제 해결
   - 데이터 증강 (회전, 뒤집기, 탄성 변형)

4. 손실 함수 선택:
   - 불균형 데이터: Focal Loss, Weighted Cross-entropy
   - 경계 정확도 중요: Dice Loss + Cross-entropy
   - 다중 클래스: Softmax Cross-entropy

5. 평가 지표:
   - 전반적 성능: mIoU (mean Intersection over Union)
   - 클래스별 성능: Dice Score, F1-Score
   - 픽셀 정확도: Pixel Accuracy

6. 최적화 기법:
   - 전이 학습: ImageNet 사전 훈련 모델 활용
   - 멀티스케일 훈련: 다양한 해상도에서 훈련
   - 테스트 시 증강: TTA (Test Time Augmentation)

7. 후처리:
   - CRF (Conditional Random Field): 경계 개선
   - 모폴로지 연산: 노이즈 제거
   - 연결 성분 분석: 작은 영역 제거
"""

print(recommendations)

# =====================================================
# Week 10 총정리
# =====================================================

print("\n" + "="*60)
print("Week 10: Image Segmentation Systems 완료!")
print("="*60)

summary = """
이번 주차에서 학습한 내용:

1. 이미지 분할 기본 개념:
   - 의미론적 분할 vs 인스턴스 분할
   - 전통적 분할 기법 (임계값, K-means, Watershed)
   - 평가 지표 (IoU, Dice Score, Pixel Accuracy)

2. FCN (Fully Convolutional Networks):
   - 완전 합성곱 구조
   - FCN-32s, FCN-8s (Skip connections)
   - 업샘플링 기법

3. U-Net:
   - 인코더-디코더 구조
   - Skip connections
   - 의료영상 분할에 특화

4. DeepLab:
   - Atrous Convolution
   - ASPP (Atrous Spatial Pyramid Pooling)
   - 다중 스케일 특징 추출

5. Mask R-CNN:
   - 인스턴스 분할
   - RPN + ROI Head + Mask Head
   - 객체 탐지와 분할 통합

6. 실전 의료영상 프로젝트:
   - 합성 의료영상 데이터 생성
   - 모델 훈련 및 평가
   - 성능 비교 분석

Phase 2: Computer Vision 과정이 완료되었습니다!
다음은 Phase 3: Natural Language Processing입니다.
"""

print(summary)