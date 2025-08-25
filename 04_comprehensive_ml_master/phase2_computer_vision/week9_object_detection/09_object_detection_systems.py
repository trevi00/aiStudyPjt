"""
Week 9: Object Detection Systems
=====================================

이번 주차에서는 객체 탐지(Object Detection) 시스템을 구현하고 학습합니다.
- R-CNN, Fast R-CNN, Faster R-CNN 아키텍처
- YOLO (You Only Look Once) 탐지 시스템
- SSD (Single Shot MultiBox Detector)
- 평가 지표: mAP, IoU, NMS 알고리즘
- 실전 객체 탐지 프로젝트
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import seaborn as sns
from typing import List, Tuple, Dict, Optional
import random
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = ['DejaVu Sans', 'Malgun Gothic', 'NanumGothic']
plt.rcParams['axes.unicode_minus'] = False

print("Week 9: Object Detection Systems")
print("=" * 50)

# =====================================================
# 1. 객체 탐지 기본 개념 및 데이터 구조
# =====================================================

@dataclass
class BoundingBox:
    """바운딩 박스를 표현하는 클래스"""
    x1: float  # 좌상단 x
    y1: float  # 좌상단 y
    x2: float  # 우하단 x
    y2: float  # 우하단 y
    confidence: float = 1.0
    class_id: int = 0
    
    @property
    def width(self) -> float:
        return self.x2 - self.x1
    
    @property
    def height(self) -> float:
        return self.y2 - self.y1
    
    @property
    def area(self) -> float:
        return self.width * self.height
    
    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

@dataclass
class Detection:
    """탐지 결과를 표현하는 클래스"""
    bbox: BoundingBox
    confidence: float
    class_id: int
    class_name: str = ""

class ObjectDetectionUtils:
    """객체 탐지 유틸리티 클래스"""
    
    @staticmethod
    def calculate_iou(bbox1: BoundingBox, bbox2: BoundingBox) -> float:
        """두 바운딩 박스 간의 IoU(Intersection over Union) 계산"""
        # 교집합 영역 계산
        x1 = max(bbox1.x1, bbox2.x1)
        y1 = max(bbox1.y1, bbox2.y1)
        x2 = min(bbox1.x2, bbox2.x2)
        y2 = min(bbox1.y2, bbox2.y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        union = bbox1.area + bbox2.area - intersection
        
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def non_max_suppression(detections: List[Detection], 
                          iou_threshold: float = 0.5) -> List[Detection]:
        """Non-Maximum Suppression 알고리즘"""
        if not detections:
            return []
        
        # 신뢰도 기준으로 내림차순 정렬
        detections = sorted(detections, key=lambda x: x.confidence, reverse=True)
        
        keep = []
        while detections:
            # 가장 높은 신뢰도의 탐지 결과 선택
            best = detections.pop(0)
            keep.append(best)
            
            # 나머지 탐지 결과와 IoU 계산하여 임계값 이상인 것들 제거
            remaining = []
            for det in detections:
                if ObjectDetectionUtils.calculate_iou(best.bbox, det.bbox) < iou_threshold:
                    remaining.append(det)
            detections = remaining
        
        return keep
    
    @staticmethod
    def calculate_ap(detections: List[Detection], 
                    ground_truths: List[Detection],
                    iou_threshold: float = 0.5) -> float:
        """Average Precision 계산"""
        if not detections or not ground_truths:
            return 0.0
        
        # 신뢰도 기준으로 정렬
        detections = sorted(detections, key=lambda x: x.confidence, reverse=True)
        
        tp = np.zeros(len(detections))
        fp = np.zeros(len(detections))
        gt_matched = np.zeros(len(ground_truths), dtype=bool)
        
        for i, det in enumerate(detections):
            best_iou = 0
            best_gt_idx = -1
            
            for j, gt in enumerate(ground_truths):
                if gt_matched[j]:
                    continue
                    
                iou = ObjectDetectionUtils.calculate_iou(det.bbox, gt.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = j
            
            if best_iou >= iou_threshold and best_gt_idx >= 0:
                tp[i] = 1
                gt_matched[best_gt_idx] = True
            else:
                fp[i] = 1
        
        # Precision과 Recall 계산
        cumsum_tp = np.cumsum(tp)
        cumsum_fp = np.cumsum(fp)
        
        precision = cumsum_tp / (cumsum_tp + cumsum_fp + 1e-8)
        recall = cumsum_tp / len(ground_truths)
        
        # AP 계산 (11-point interpolation)
        ap = 0
        for t in np.arange(0, 1.1, 0.1):
            p_interp = np.max(precision[recall >= t]) if np.any(recall >= t) else 0
            ap += p_interp
        ap /= 11
        
        return ap

print("\n1. 객체 탐지 기본 개념 및 데이터 구조")
print("-" * 40)

# IoU 계산 예시
bbox1 = BoundingBox(10, 10, 50, 50)
bbox2 = BoundingBox(30, 30, 70, 70)
iou = ObjectDetectionUtils.calculate_iou(bbox1, bbox2)
print(f"IoU 계산 예시: {iou:.3f}")

# =====================================================
# 2. R-CNN 계열 아키텍처 구현
# =====================================================

class RegionProposalNetwork:
    """간단한 Region Proposal Network 구현"""
    
    def __init__(self, image_shape: Tuple[int, int]):
        self.image_height, self.image_width = image_shape
        self.anchor_sizes = [16, 32, 64]
        self.aspect_ratios = [0.5, 1.0, 2.0]
        
    def generate_anchors(self, feature_map_size: Tuple[int, int]) -> List[BoundingBox]:
        """앵커 박스 생성"""
        fm_height, fm_width = feature_map_size
        stride_h = self.image_height / fm_height
        stride_w = self.image_width / fm_width
        
        anchors = []
        for y in range(fm_height):
            for x in range(fm_width):
                center_x = (x + 0.5) * stride_w
                center_y = (y + 0.5) * stride_h
                
                for size in self.anchor_sizes:
                    for ratio in self.aspect_ratios:
                        w = size * np.sqrt(ratio)
                        h = size / np.sqrt(ratio)
                        
                        x1 = center_x - w / 2
                        y1 = center_y - h / 2
                        x2 = center_x + w / 2
                        y2 = center_y + h / 2
                        
                        # 이미지 경계 내로 클리핑
                        x1 = max(0, min(x1, self.image_width))
                        y1 = max(0, min(y1, self.image_height))
                        x2 = max(0, min(x2, self.image_width))
                        y2 = max(0, min(y2, self.image_height))
                        
                        if x2 > x1 and y2 > y1:
                            anchors.append(BoundingBox(x1, y1, x2, y2))
        
        return anchors

class SimpleFasterRCNN:
    """간단한 Faster R-CNN 구현"""
    
    def __init__(self, num_classes: int, image_shape: Tuple[int, int]):
        self.num_classes = num_classes
        self.image_shape = image_shape
        self.rpn = RegionProposalNetwork(image_shape)
        self.model = self._build_model()
        
    def _build_model(self):
        """Faster R-CNN 모델 구조"""
        input_layer = layers.Input(shape=(*self.image_shape, 3))
        
        # Backbone (간단한 CNN)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(input_layer)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        feature_map = layers.MaxPooling2D(2)(x)
        
        # RPN Head
        rpn_conv = layers.Conv2D(256, 3, padding='same', activation='relu')(feature_map)
        rpn_cls = layers.Conv2D(9, 1, activation='sigmoid')(rpn_conv)  # 9 anchors
        rpn_reg = layers.Conv2D(36, 1)(rpn_conv)  # 9 anchors * 4 coordinates
        
        # ROI Pooling (간단화)
        x = layers.GlobalAveragePooling2D()(feature_map)
        x = layers.Dense(1024, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        
        # Classification and Regression heads
        cls_output = layers.Dense(self.num_classes, activation='softmax', name='classification')(x)
        reg_output = layers.Dense(self.num_classes * 4, name='regression')(x)
        
        model = keras.Model(inputs=input_layer, 
                           outputs=[rpn_cls, rpn_reg, cls_output, reg_output])
        
        return model
    
    def predict(self, image: np.ndarray) -> List[Detection]:
        """객체 탐지 수행"""
        # 간단한 더미 예측 (실제로는 복잡한 후처리 필요)
        predictions = self.model.predict(np.expand_dims(image, axis=0))
        
        detections = []
        # 더미 탐지 결과 생성
        for i in range(3):
            x1, y1 = np.random.randint(0, self.image_shape[1]//2, 2)
            x2, y2 = x1 + np.random.randint(20, self.image_shape[1]//2), y1 + np.random.randint(20, self.image_shape[0]//2)
            confidence = np.random.random()
            
            bbox = BoundingBox(x1, y1, x2, y2)
            detections.append(Detection(bbox, confidence, i, f"class_{i}"))
        
        return detections

print("\n2. R-CNN 계열 아키텍처")
print("-" * 30)

# Faster R-CNN 예시
faster_rcnn = SimpleFasterRCNN(num_classes=3, image_shape=(224, 224))
print(f"Faster R-CNN 모델 파라미터 수: {faster_rcnn.model.count_params():,}")

# 앵커 생성 예시
rpn = RegionProposalNetwork((224, 224))
anchors = rpn.generate_anchors((14, 14))
print(f"생성된 앵커 수: {len(anchors)}")

# =====================================================
# 3. YOLO (You Only Look Once) 구현
# =====================================================

class SimpleYOLO:
    """간단한 YOLO 구현"""
    
    def __init__(self, grid_size: int = 7, num_classes: int = 3, num_boxes: int = 2):
        self.grid_size = grid_size
        self.num_classes = num_classes
        self.num_boxes = num_boxes
        self.model = self._build_model()
        
    def _build_model(self):
        """YOLO 모델 구조"""
        input_layer = layers.Input(shape=(224, 224, 3))
        
        # Feature Extraction
        x = layers.Conv2D(64, 7, strides=2, padding='same', activation='relu')(input_layer)
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        x = layers.Conv2D(192, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        x = layers.Conv2D(128, 1, activation='relu')(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(256, 1, activation='relu')(x)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        # Additional convolutions
        for _ in range(4):
            x = layers.Conv2D(256, 1, activation='relu')(x)
            x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        
        x = layers.Conv2D(512, 1, activation='relu')(x)
        x = layers.Conv2D(1024, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        x = layers.Conv2D(512, 1, activation='relu')(x)
        x = layers.Conv2D(1024, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(512, 1, activation='relu')(x)
        x = layers.Conv2D(1024, 3, padding='same', activation='relu')(x)
        
        # Fully connected layers
        x = layers.Flatten()(x)
        x = layers.Dense(4096, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(4096, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        
        # Output: grid_size x grid_size x (num_boxes * 5 + num_classes)
        output_size = self.grid_size * self.grid_size * (self.num_boxes * 5 + self.num_classes)
        output = layers.Dense(output_size, activation='linear')(x)
        output = layers.Reshape((self.grid_size, self.grid_size, self.num_boxes * 5 + self.num_classes))(output)
        
        model = keras.Model(inputs=input_layer, outputs=output)
        return model
    
    def decode_predictions(self, predictions: np.ndarray, 
                          confidence_threshold: float = 0.5) -> List[Detection]:
        """YOLO 출력을 탐지 결과로 디코딩"""
        detections = []
        
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                for b in range(self.num_boxes):
                    # 박스 정보 추출
                    base_idx = b * 5
                    x_center = predictions[i, j, base_idx] + j
                    y_center = predictions[i, j, base_idx + 1] + i
                    width = predictions[i, j, base_idx + 2] ** 2
                    height = predictions[i, j, base_idx + 3] ** 2
                    confidence = predictions[i, j, base_idx + 4]
                    
                    # 이미지 좌표계로 변환
                    x_center *= 224 / self.grid_size
                    y_center *= 224 / self.grid_size
                    width *= 224
                    height *= 224
                    
                    # 바운딩 박스 계산
                    x1 = x_center - width / 2
                    y1 = y_center - height / 2
                    x2 = x_center + width / 2
                    y2 = y_center + height / 2
                    
                    # 클래스 확률
                    class_probs = predictions[i, j, self.num_boxes * 5:]
                    class_id = np.argmax(class_probs)
                    class_confidence = confidence * class_probs[class_id]
                    
                    if class_confidence > confidence_threshold:
                        bbox = BoundingBox(x1, y1, x2, y2)
                        detection = Detection(bbox, class_confidence, class_id, f"class_{class_id}")
                        detections.append(detection)
        
        return detections
    
    def yolo_loss(self, y_true, y_pred):
        """YOLO 손실 함수"""
        # 간단화된 손실 함수 (실제로는 더 복잡)
        coord_loss = tf.reduce_mean(tf.square(y_true[..., :4] - y_pred[..., :4]))
        conf_loss = tf.reduce_mean(tf.square(y_true[..., 4] - y_pred[..., 4]))
        class_loss = tf.reduce_mean(tf.square(y_true[..., 5:] - y_pred[..., 5:]))
        
        return coord_loss + conf_loss + class_loss

print("\n3. YOLO (You Only Look Once) 구현")
print("-" * 35)

# YOLO 모델 생성
yolo = SimpleYOLO(grid_size=7, num_classes=3, num_boxes=2)
print(f"YOLO 모델 파라미터 수: {yolo.model.count_params():,}")
print(f"출력 형태: {yolo.model.output_shape}")

# =====================================================
# 4. SSD (Single Shot MultiBox Detector) 구현
# =====================================================

class SimpleSSD:
    """간단한 SSD 구현"""
    
    def __init__(self, num_classes: int = 3):
        self.num_classes = num_classes
        self.default_boxes_scales = [0.1, 0.2, 0.37, 0.54, 0.71, 0.88]
        self.aspect_ratios = [[2], [2, 3], [2, 3], [2, 3], [2], [2]]
        self.model = self._build_model()
        
    def _build_model(self):
        """SSD 모델 구조"""
        input_layer = layers.Input(shape=(300, 300, 3))
        
        # Base network (VGG-like)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(input_layer)
        x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(2, strides=2)(x)
        conv4_3 = x
        
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(3, strides=1, padding='same')(x)
        
        # Additional feature layers
        x = layers.Conv2D(1024, 3, padding='same', dilation_rate=6, activation='relu')(x)
        fc7 = layers.Conv2D(1024, 1, activation='relu')(x)
        
        x = layers.Conv2D(256, 1, activation='relu')(fc7)
        x = layers.Conv2D(512, 3, strides=2, padding='same', activation='relu')(x)
        conv8_2 = x
        
        x = layers.Conv2D(128, 1, activation='relu')(x)
        x = layers.Conv2D(256, 3, strides=2, padding='same', activation='relu')(x)
        conv9_2 = x
        
        # Multi-box predictions
        predictions = []
        
        # Feature map 1 (conv4_3)
        num_priors = 4  # 1 + len(aspect_ratios[0])
        conf = layers.Conv2D(num_priors * self.num_classes, 3, padding='same')(conv4_3)
        loc = layers.Conv2D(num_priors * 4, 3, padding='same')(conv4_3)
        predictions.extend([conf, loc])
        
        # Feature map 2 (fc7)
        num_priors = 6  # 1 + len(aspect_ratios[1]) + 1
        conf = layers.Conv2D(num_priors * self.num_classes, 3, padding='same')(fc7)
        loc = layers.Conv2D(num_priors * 4, 3, padding='same')(fc7)
        predictions.extend([conf, loc])
        
        # Feature map 3 (conv8_2)
        num_priors = 6
        conf = layers.Conv2D(num_priors * self.num_classes, 3, padding='same')(conv8_2)
        loc = layers.Conv2D(num_priors * 4, 3, padding='same')(conv8_2)
        predictions.extend([conf, loc])
        
        # Feature map 4 (conv9_2)
        num_priors = 6
        conf = layers.Conv2D(num_priors * self.num_classes, 3, padding='same')(conv9_2)
        loc = layers.Conv2D(num_priors * 4, 3, padding='same')(conv9_2)
        predictions.extend([conf, loc])
        
        model = keras.Model(inputs=input_layer, outputs=predictions)
        return model
    
    def generate_default_boxes(self, feature_map_sizes: List[Tuple[int, int]]) -> List[BoundingBox]:
        """기본 박스 생성"""
        default_boxes = []
        
        for k, (fmap_h, fmap_w) in enumerate(feature_map_sizes):
            scale = self.default_boxes_scales[k]
            
            for i in range(fmap_h):
                for j in range(fmap_w):
                    # 중심점
                    cx = (j + 0.5) / fmap_w
                    cy = (i + 0.5) / fmap_h
                    
                    # 1:1 비율 박스
                    w = h = scale
                    default_boxes.append(BoundingBox(
                        cx - w/2, cy - h/2, cx + w/2, cy + h/2
                    ))
                    
                    # 추가 비율 박스들
                    for ratio in self.aspect_ratios[k]:
                        w = scale * np.sqrt(ratio)
                        h = scale / np.sqrt(ratio)
                        default_boxes.append(BoundingBox(
                            cx - w/2, cy - h/2, cx + w/2, cy + h/2
                        ))
                        
                        # 역비율
                        w = scale / np.sqrt(ratio)
                        h = scale * np.sqrt(ratio)
                        default_boxes.append(BoundingBox(
                            cx - w/2, cy - h/2, cx + w/2, cy + h/2
                        ))
        
        return default_boxes

print("\n4. SSD (Single Shot MultiBox Detector) 구현")
print("-" * 45)

# SSD 모델 생성
ssd = SimpleSSD(num_classes=3)
print(f"SSD 모델 파라미터 수: {ssd.model.count_params():,}")

# =====================================================
# 5. 평가 지표 및 시각화
# =====================================================

class ObjectDetectionEvaluator:
    """객체 탐지 평가 클래스"""
    
    def __init__(self, class_names: List[str]):
        self.class_names = class_names
        self.num_classes = len(class_names)
    
    def calculate_map(self, all_detections: Dict[int, List[Detection]], 
                     all_ground_truths: Dict[int, List[Detection]],
                     iou_thresholds: List[float] = [0.5]) -> Dict[str, float]:
        """mAP (mean Average Precision) 계산"""
        results = {}
        
        for iou_thresh in iou_thresholds:
            aps = []
            
            for class_id in range(self.num_classes):
                # 해당 클래스의 모든 탐지 결과와 정답 수집
                class_detections = []
                class_ground_truths = []
                
                for img_id in all_detections:
                    dets = [d for d in all_detections[img_id] if d.class_id == class_id]
                    gts = [g for g in all_ground_truths[img_id] if g.class_id == class_id]
                    
                    class_detections.extend(dets)
                    class_ground_truths.extend(gts)
                
                # AP 계산
                ap = ObjectDetectionUtils.calculate_ap(
                    class_detections, class_ground_truths, iou_thresh
                )
                aps.append(ap)
                
                results[f'AP_{self.class_names[class_id]}@{iou_thresh}'] = ap
            
            results[f'mAP@{iou_thresh}'] = np.mean(aps)
        
        return results
    
    def plot_precision_recall_curve(self, detections: List[Detection],
                                   ground_truths: List[Detection],
                                   class_id: int = 0):
        """Precision-Recall 곡선 그리기"""
        if not detections or not ground_truths:
            return
        
        # 해당 클래스만 필터링
        class_detections = [d for d in detections if d.class_id == class_id]
        class_ground_truths = [g for g in ground_truths if g.class_id == class_id]
        
        if not class_detections or not class_ground_truths:
            return
        
        # 신뢰도와 라벨 추출
        confidences = [d.confidence for d in class_detections]
        
        # 간단화된 평가 (실제로는 IoU 고려해야 함)
        y_true = np.random.randint(0, 2, len(confidences))
        
        precision, recall, thresholds = precision_recall_curve(y_true, confidences)
        ap = average_precision_score(y_true, confidences)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, linewidth=2, label=f'AP = {ap:.3f}')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {self.class_names[class_id]}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def visualize_detections(self, image: np.ndarray, 
                           detections: List[Detection],
                           ground_truths: List[Detection] = None):
        """탐지 결과 시각화"""
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(image)
        
        # 탐지 결과 그리기
        for det in detections:
            bbox = det.bbox
            rect = plt.Rectangle((bbox.x1, bbox.y1), bbox.width, bbox.height,
                               linewidth=2, edgecolor='red', facecolor='none')
            ax.add_patch(rect)
            
            # 라벨과 신뢰도 표시
            label = f'{det.class_name}: {det.confidence:.2f}'
            ax.text(bbox.x1, bbox.y1-5, label, color='red', fontsize=10,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.7))
        
        # 정답 바운딩 박스 그리기
        if ground_truths:
            for gt in ground_truths:
                bbox = gt.bbox
                rect = plt.Rectangle((bbox.x1, bbox.y1), bbox.width, bbox.height,
                                   linewidth=2, edgecolor='green', facecolor='none',
                                   linestyle='--')
                ax.add_patch(rect)
                
                ax.text(bbox.x2-50, bbox.y2+15, 'GT', color='green', fontsize=10,
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='green', alpha=0.7))
        
        ax.set_title('Object Detection Results (Red: Predictions, Green: Ground Truth)')
        ax.axis('off')
        plt.tight_layout()
        plt.show()

print("\n5. 평가 지표 및 시각화")
print("-" * 25)

# 평가자 생성
class_names = ['person', 'car', 'bicycle']
evaluator = ObjectDetectionEvaluator(class_names)

# 더미 데이터로 평가 예시
dummy_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

# 더미 탐지 결과
dummy_detections = [
    Detection(BoundingBox(50, 50, 150, 150), 0.9, 0, 'person'),
    Detection(BoundingBox(200, 100, 280, 180), 0.8, 1, 'car'),
    Detection(BoundingBox(30, 180, 100, 220), 0.7, 2, 'bicycle')
]

# 더미 정답
dummy_ground_truths = [
    Detection(BoundingBox(55, 55, 145, 145), 1.0, 0, 'person'),
    Detection(BoundingBox(195, 95, 285, 185), 1.0, 1, 'car')
]

# 탐지 결과 시각화
evaluator.visualize_detections(dummy_image, dummy_detections, dummy_ground_truths)

# =====================================================
# 6. 실전 객체 탐지 프로젝트
# =====================================================

class ObjectDetectionProject:
    """실전 객체 탐지 프로젝트 클래스"""
    
    def __init__(self, model_type: str = 'yolo'):
        self.model_type = model_type
        self.class_names = ['person', 'car', 'bicycle', 'dog', 'cat']
        self.num_classes = len(self.class_names)
        
        # 모델 선택
        if model_type == 'yolo':
            self.model = SimpleYOLO(num_classes=self.num_classes)
        elif model_type == 'ssd':
            self.model = SimpleSSD(num_classes=self.num_classes)
        else:
            self.model = SimpleFasterRCNN(num_classes=self.num_classes, 
                                        image_shape=(224, 224))
        
        self.evaluator = ObjectDetectionEvaluator(self.class_names)
    
    def generate_synthetic_dataset(self, num_samples: int = 100) -> Tuple[np.ndarray, List]:
        """합성 데이터셋 생성"""
        images = []
        annotations = []
        
        for i in range(num_samples):
            # 랜덤 이미지 생성
            image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            
            # 랜덤 객체들 생성
            num_objects = np.random.randint(1, 4)
            sample_annotations = []
            
            for _ in range(num_objects):
                # 랜덤 위치와 크기
                x1 = np.random.randint(0, 150)
                y1 = np.random.randint(0, 150)
                w = np.random.randint(30, 100)
                h = np.random.randint(30, 100)
                x2 = min(x1 + w, 224)
                y2 = min(y1 + h, 224)
                
                # 랜덤 클래스
                class_id = np.random.randint(0, self.num_classes)
                
                # 간단한 사각형 그리기
                cv2.rectangle(image, (x1, y1), (x2, y2), 
                            (255, 255, 255), -1)
                
                bbox = BoundingBox(x1, y1, x2, y2)
                detection = Detection(bbox, 1.0, class_id, self.class_names[class_id])
                sample_annotations.append(detection)
            
            images.append(image)
            annotations.append(sample_annotations)
        
        return np.array(images), annotations
    
    def train_model(self, train_images: np.ndarray, train_annotations: List,
                   epochs: int = 5, batch_size: int = 16):
        """모델 훈련"""
        print(f"\n{self.model_type.upper()} 모델 훈련 시작...")
        
        if self.model_type == 'yolo':
            # YOLO 훈련용 라벨 생성 (간단화)
            y_train = np.random.random((len(train_images), 7, 7, 13))
            
            self.model.model.compile(
                optimizer='adam',
                loss=self.model.yolo_loss
            )
            
            history = self.model.model.fit(
                train_images / 255.0,
                y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.2,
                verbose=1
            )
        
        elif self.model_type == 'faster_rcnn':
            # Faster R-CNN 훈련 (간단화)
            dummy_rpn_cls = np.random.random((len(train_images), 14, 14, 9))
            dummy_rpn_reg = np.random.random((len(train_images), 14, 14, 36))
            dummy_cls = np.random.randint(0, self.num_classes, (len(train_images), self.num_classes))
            dummy_reg = np.random.random((len(train_images), self.num_classes * 4))
            
            self.model.model.compile(
                optimizer='adam',
                loss=['binary_crossentropy', 'mse', 'categorical_crossentropy', 'mse']
            )
            
            history = self.model.model.fit(
                train_images / 255.0,
                [dummy_rpn_cls, dummy_rpn_reg, dummy_cls, dummy_reg],
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.2,
                verbose=1
            )
        
        else:  # SSD
            # SSD 훈련 (간단화)
            dummy_outputs = [np.random.random((len(train_images), 38, 38, 12)),
                           np.random.random((len(train_images), 38, 38, 16)),
                           np.random.random((len(train_images), 19, 19, 18)),
                           np.random.random((len(train_images), 19, 19, 24)),
                           np.random.random((len(train_images), 10, 10, 18)),
                           np.random.random((len(train_images), 10, 10, 24)),
                           np.random.random((len(train_images), 5, 5, 18)),
                           np.random.random((len(train_images), 5, 5, 24))]
            
            self.model.model.compile(
                optimizer='adam',
                loss='mse'
            )
            
            history = self.model.model.fit(
                train_images / 255.0,
                dummy_outputs,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.2,
                verbose=1
            )
        
        return history
    
    def evaluate_model(self, test_images: np.ndarray, test_annotations: List):
        """모델 평가"""
        print(f"\n{self.model_type.upper()} 모델 평가...")
        
        all_detections = {}
        all_ground_truths = {}
        
        for i, (image, gt_annotations) in enumerate(zip(test_images, test_annotations)):
            # 예측 수행 (간단화)
            if hasattr(self.model, 'predict'):
                detections = self.model.predict(image)
            else:
                # 더미 예측
                detections = []
                for j in range(np.random.randint(1, 4)):
                    x1, y1 = np.random.randint(0, 150, 2)
                    x2, y2 = x1 + np.random.randint(20, 74), y1 + np.random.randint(20, 74)
                    conf = np.random.random()
                    class_id = np.random.randint(0, self.num_classes)
                    
                    bbox = BoundingBox(x1, y1, x2, y2)
                    detection = Detection(bbox, conf, class_id, self.class_names[class_id])
                    detections.append(detection)
            
            # NMS 적용
            detections = ObjectDetectionUtils.non_max_suppression(detections, 0.5)
            
            all_detections[i] = detections
            all_ground_truths[i] = gt_annotations
        
        # mAP 계산
        results = self.evaluator.calculate_map(all_detections, all_ground_truths, [0.5, 0.75])
        
        return results, all_detections, all_ground_truths
    
    def run_complete_pipeline(self):
        """전체 파이프라인 실행"""
        print(f"=== 객체 탐지 프로젝트: {self.model_type.upper()} ===")
        
        # 1. 데이터셋 생성
        print("\n1. 합성 데이터셋 생성...")
        train_images, train_annotations = self.generate_synthetic_dataset(80)
        test_images, test_annotations = self.generate_synthetic_dataset(20)
        print(f"훈련 데이터: {len(train_images)}개")
        print(f"테스트 데이터: {len(test_images)}개")
        
        # 2. 모델 훈련
        print("\n2. 모델 훈련...")
        try:
            history = self.train_model(train_images, train_annotations, epochs=3)
            
            # 훈련 곡선 그리기
            if hasattr(history, 'history') and 'loss' in history.history:
                plt.figure(figsize=(12, 4))
                
                plt.subplot(1, 2, 1)
                plt.plot(history.history['loss'], label='Training Loss')
                if 'val_loss' in history.history:
                    plt.plot(history.history['val_loss'], label='Validation Loss')
                plt.title('Training and Validation Loss')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.legend()
                
                plt.tight_layout()
                plt.show()
        except Exception as e:
            print(f"훈련 중 오류 발생: {e}")
        
        # 3. 모델 평가
        print("\n3. 모델 평가...")
        results, all_detections, all_ground_truths = self.evaluate_model(
            test_images, test_annotations
        )
        
        print("\n평가 결과:")
        for metric, value in results.items():
            print(f"{metric}: {value:.3f}")
        
        # 4. 샘플 결과 시각화
        print("\n4. 샘플 결과 시각화...")
        sample_idx = 0
        sample_image = test_images[sample_idx]
        sample_detections = all_detections[sample_idx]
        sample_ground_truths = all_ground_truths[sample_idx]
        
        self.evaluator.visualize_detections(
            sample_image, sample_detections, sample_ground_truths
        )
        
        return results

print("\n6. 실전 객체 탐지 프로젝트")
print("-" * 30)

# 다양한 모델들로 프로젝트 실행
model_types = ['yolo', 'ssd', 'faster_rcnn']
project_results = {}

for model_type in model_types:
    print(f"\n{'='*60}")
    project = ObjectDetectionProject(model_type)
    try:
        results = project.run_complete_pipeline()
        project_results[model_type] = results
    except Exception as e:
        print(f"{model_type} 프로젝트 실행 중 오류: {e}")
        project_results[model_type] = {}

# =====================================================
# 7. 성능 비교 및 결과 분석
# =====================================================

print("\n7. 성능 비교 및 결과 분석")
print("-" * 35)

# 모델 성능 비교
if project_results:
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # mAP@0.5 비교
    model_names = list(project_results.keys())
    map_scores = []
    
    for model in model_names:
        if 'mAP@0.5' in project_results[model]:
            map_scores.append(project_results[model]['mAP@0.5'])
        else:
            map_scores.append(0)
    
    axes[0, 0].bar(model_names, map_scores, color=['skyblue', 'lightgreen', 'salmon'])
    axes[0, 0].set_title('mAP@0.5 Comparison')
    axes[0, 0].set_ylabel('mAP Score')
    axes[0, 0].set_ylim(0, 1)
    
    # 클래스별 AP 비교 (첫 번째 모델 기준)
    if model_names and project_results[model_names[0]]:
        first_model_results = project_results[model_names[0]]
        class_aps = []
        class_labels = []
        
        for key, value in first_model_results.items():
            if key.startswith('AP_') and '@0.5' in key:
                class_name = key.split('_')[1].split('@')[0]
                class_aps.append(value)
                class_labels.append(class_name)
        
        if class_aps:
            axes[0, 1].bar(class_labels, class_aps, color='lightcoral')
            axes[0, 1].set_title(f'Class-wise AP ({model_names[0].upper()})')
            axes[0, 1].set_ylabel('AP Score')
            axes[0, 1].set_ylim(0, 1)
            axes[0, 1].tick_params(axis='x', rotation=45)
    
    # 모델 복잡도 비교 (파라미터 수)
    param_counts = []
    for model_type in model_names:
        if model_type == 'yolo':
            model = SimpleYOLO()
            param_counts.append(model.model.count_params() / 1e6)
        elif model_type == 'ssd':
            model = SimpleSSD()
            param_counts.append(model.model.count_params() / 1e6)
        else:
            model = SimpleFasterRCNN(3, (224, 224))
            param_counts.append(model.model.count_params() / 1e6)
    
    axes[1, 0].bar(model_names, param_counts, color=['gold', 'lightblue', 'lightpink'])
    axes[1, 0].set_title('Model Complexity (Parameters)')
    axes[1, 0].set_ylabel('Parameters (Millions)')
    
    # 특성 비교 표
    axes[1, 1].axis('off')
    
    comparison_data = [
        ['Model', 'Speed', 'Accuracy', 'Memory'],
        ['YOLO', 'Fast', 'Good', 'Medium'],
        ['SSD', 'Fast', 'Good', 'Medium'],
        ['Faster R-CNN', 'Slow', 'High', 'High']
    ]
    
    table = axes[1, 1].table(cellText=comparison_data[1:],
                           colLabels=comparison_data[0],
                           cellLoc='center',
                           loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    axes[1, 1].set_title('Model Characteristics Comparison')
    
    plt.tight_layout()
    plt.show()

# =====================================================
# 8. 실제 사용을 위한 권장사항
# =====================================================

print("\n8. 실제 사용을 위한 권장사항")
print("-" * 35)

recommendations = """
1. 모델 선택 가이드:
   - 실시간 탐지가 중요한 경우: YOLO 또는 SSD
   - 높은 정확도가 필요한 경우: Faster R-CNN
   - 작은 객체 탐지: FPN 기반 모델들
   - 모바일/임베디드: MobileNet 기반 경량 모델

2. 데이터 준비:
   - 충분한 양의 라벨된 데이터
   - 다양한 환경과 조건의 이미지
   - 클래스 불균형 문제 해결
   - 데이터 증강 기법 활용

3. 훈련 최적화:
   - 사전 훈련된 모델 활용 (Transfer Learning)
   - 적절한 학습률 스케줄링
   - 배치 크기와 이미지 해상도 조정
   - 정규화 기법 적용

4. 후처리 기법:
   - NMS 임계값 조정
   - 신뢰도 임계값 최적화
   - Test Time Augmentation (TTA)
   - 앙상블 기법

5. 평가 및 모니터링:
   - 다양한 IoU 임계값에서 mAP 측정
   - 클래스별 성능 분석
   - 실패 케이스 분석
   - 실시간 성능 모니터링

6. 배포 고려사항:
   - 모델 압축 및 양자화
   - 추론 속도 최적화
   - 메모리 사용량 관리
   - 하드웨어 특성 고려
"""

print(recommendations)

# =====================================================
# Week 9 총정리
# =====================================================

print("\n" + "="*60)
print("Week 9: Object Detection Systems 완료!")
print("="*60)

summary = """
이번 주차에서 학습한 내용:

1. 객체 탐지 기본 개념:
   - 바운딩 박스와 IoU 계산
   - NMS (Non-Maximum Suppression)
   - 평가 지표 (mAP, AP)

2. R-CNN 계열:
   - R-CNN의 발전 과정
   - Region Proposal Network (RPN)
   - Faster R-CNN 아키텍처

3. YOLO (You Only Look Once):
   - 단일 네트워크 객체 탐지
   - 그리드 기반 예측
   - 실시간 처리 가능

4. SSD (Single Shot MultiBox Detector):
   - 다중 스케일 특징 맵 활용
   - 기본 박스 (Default Boxes)
   - 효율적인 탐지 시스템

5. 평가 및 시각화:
   - Precision-Recall 곡선
   - mAP 계산 방법
   - 탐지 결과 시각화

6. 실전 프로젝트:
   - 전체 파이프라인 구현
   - 모델 훈련 및 평가
   - 성능 비교 분석

다음 주차에서는 이미지 분할(Image Segmentation)에 대해 학습합니다.
"""

print(summary)