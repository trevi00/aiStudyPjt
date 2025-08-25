"""
1주차: YOLO 객체 탐지 시스템
You Only Look Once - 실시간 객체 탐지 구현
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model
    TF_AVAILABLE = True
    print(f"TensorFlow 버전: {tf.__version__}")
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow를 사용할 수 없습니다.")

plt.rcParams['font.family'] = ['DejaVu Sans']


class YOLOTheory:
    """YOLO 이론 및 개념"""
    
    @staticmethod
    def explain_object_detection():
        """객체 탐지 개념 설명"""
        print("\n" + "="*60)
        print("객체 탐지 (Object Detection)")
        print("="*60)
        print("""
        객체 탐지 = 분류(Classification) + 위치 추정(Localization)
        
        주요 작업:
        1. 분류: "무엇인가?" - 클래스 예측
        2. 위치 추정: "어디에 있는가?" - 바운딩 박스 좌표
        
        평가 지표:
        - IoU (Intersection over Union): 예측 박스와 실제 박스 겹침 비율
        - mAP (mean Average Precision): 여러 IoU 임계값에서 평균 정확도
        
        YOLO의 핵심 아이디어:
        - 이미지를 그리드로 나누어 각 셀에서 객체 예측
        - 단일 신경망으로 한 번의 순전파로 모든 객체 탐지
        - 실시간 처리 가능한 속도
        """)
    
    @staticmethod
    def visualize_yolo_concept():
        """YOLO 개념 시각화"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 원본 이미지 (가상)
        axes[0].add_patch(patches.Rectangle((0.2, 0.3), 0.3, 0.4, 
                                          linewidth=2, edgecolor='red', facecolor='none'))
        axes[0].add_patch(patches.Rectangle((0.6, 0.1), 0.25, 0.35,
                                          linewidth=2, edgecolor='blue', facecolor='none'))
        axes[0].text(0.35, 0.5, 'Car', ha='center', color='red')
        axes[0].text(0.725, 0.275, 'Person', ha='center', color='blue')
        axes[0].set_title('입력 이미지')
        axes[0].set_xlim(0, 1)
        axes[0].set_ylim(0, 1)
        
        # 그리드 분할
        for i in range(8):
            axes[1].axvline(x=i/7, color='gray', alpha=0.5)
            axes[1].axhline(y=i/7, color='gray', alpha=0.5)
        axes[1].set_title('7×7 그리드 분할')
        axes[1].set_xlim(0, 1)
        axes[1].set_ylim(0, 1)
        
        # 예측 결과
        # 각 그리드 셀에서 바운딩 박스 예측
        grid_centers_x = np.linspace(1/14, 13/14, 7)
        grid_centers_y = np.linspace(1/14, 13/14, 7)
        
        for i, x in enumerate(grid_centers_x[1:6]):
            for j, y in enumerate(grid_centers_y[2:6]):
                if (i == 1 and j == 1) or (i == 3 and j == 0):  # 객체가 있는 셀
                    color = 'red' if i == 1 else 'blue'
                    axes[2].add_patch(patches.Rectangle((x-0.05, y-0.05), 0.1, 0.1,
                                                      linewidth=2, edgecolor=color, 
                                                      facecolor='none'))
        
        axes[2].set_title('YOLO 예측')
        axes[2].set_xlim(0, 1)
        axes[2].set_ylim(0, 1)
        
        plt.tight_layout()
        plt.savefig('yolo_concept.png')
        plt.show()


class YOLOUtils:
    """YOLO 유틸리티 함수들"""
    
    @staticmethod
    def compute_iou(box1, box2):
        """IoU (Intersection over Union) 계산"""
        # box format: [x1, y1, x2, y2]
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])
        
        # 교집합 계산
        if x2_inter > x1_inter and y2_inter > y1_inter:
            intersection = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        else:
            intersection = 0
        
        # 합집합 계산
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    @staticmethod
    def non_max_suppression(boxes, scores, iou_threshold=0.5):
        """Non-Maximum Suppression"""
        if len(boxes) == 0:
            return []
        
        # 점수 순으로 정렬
        indices = np.argsort(scores)[::-1]
        keep = []
        
        while len(indices) > 0:
            # 최고 점수 박스 선택
            current = indices[0]
            keep.append(current)
            
            if len(indices) == 1:
                break
            
            # 나머지 박스들과 IoU 계산
            current_box = boxes[current]
            remaining_indices = []
            
            for i in indices[1:]:
                iou = YOLOUtils.compute_iou(current_box, boxes[i])
                if iou < iou_threshold:
                    remaining_indices.append(i)
            
            indices = remaining_indices
        
        return keep
    
    @staticmethod
    def convert_yolo_to_corners(yolo_output, grid_size=7, num_boxes=2):
        """YOLO 출력을 코너 좌표로 변환"""
        batch_size = yolo_output.shape[0]
        boxes_per_image = []
        
        for b in range(batch_size):
            boxes = []
            for i in range(grid_size):
                for j in range(grid_size):
                    for box_id in range(num_boxes):
                        # YOLO 출력에서 박스 정보 추출
                        base_idx = box_id * 5  # x, y, w, h, confidence
                        
                        if len(yolo_output.shape) == 4:  # (batch, grid, grid, channels)
                            cell_output = yolo_output[b, i, j, base_idx:base_idx+5]
                        else:  # flattened output
                            cell_idx = (i * grid_size + j) * (num_boxes * 5 + num_classes)
                            cell_output = yolo_output[b, cell_idx+base_idx:cell_idx+base_idx+5]
                        
                        x, y, w, h, conf = cell_output
                        
                        if conf > 0.5:  # confidence threshold
                            # 그리드 좌표를 이미지 좌표로 변환
                            x_center = (j + x) / grid_size
                            y_center = (i + y) / grid_size
                            width = w
                            height = h
                            
                            # 코너 좌표로 변환
                            x1 = x_center - width/2
                            y1 = y_center - height/2
                            x2 = x_center + width/2
                            y2 = y_center + height/2
                            
                            boxes.append([x1, y1, x2, y2, conf])
            
            boxes_per_image.append(boxes)
        
        return boxes_per_image


class SimpleYOLO:
    """간단한 YOLO 구현"""
    
    def __init__(self, input_shape=(448, 448, 3), grid_size=7, num_boxes=2, num_classes=20):
        self.input_shape = input_shape
        self.grid_size = grid_size
        self.num_boxes = num_boxes
        self.num_classes = num_classes
        self.model = None
        
    def build_model(self):
        """YOLO 모델 구축"""
        inputs = layers.Input(shape=self.input_shape)
        
        # 백본 네트워크 (간단한 CNN)
        x = layers.Conv2D(64, 7, strides=2, padding='same', activation='relu')(inputs)
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        x = layers.Conv2D(192, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        # Inception-like 블록들
        for filters in [256, 512, 512, 1024]:
            x = layers.Conv2D(filters//2, 1, activation='relu')(x)
            x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
            if filters <= 512:
                x = layers.MaxPooling2D(2, strides=2)(x)
        
        # 추가 컨볼루션 층들
        x = layers.Conv2D(1024, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(1024, 3, strides=2, padding='same', activation='relu')(x)
        
        x = layers.Conv2D(1024, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(1024, 3, padding='same', activation='relu')(x)
        
        # Fully Connected Layers
        x = layers.Flatten()(x)
        x = layers.Dense(4096, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        
        # Output layer
        # 각 그리드 셀당: (B * 5 + C) 출력
        # B=박스수, 5=(x,y,w,h,confidence), C=클래스수
        output_size = self.grid_size * self.grid_size * (self.num_boxes * 5 + self.num_classes)
        outputs = layers.Dense(output_size)(x)
        
        # Reshape to (grid_size, grid_size, num_boxes*5 + num_classes)
        outputs = layers.Reshape((self.grid_size, self.grid_size, 
                                self.num_boxes * 5 + self.num_classes))(outputs)
        
        self.model = Model(inputs=inputs, outputs=outputs, name='SimpleYOLO')
        
        print(f"\n=== Simple YOLO 모델 ===")
        print(f"입력 크기: {self.input_shape}")
        print(f"그리드 크기: {self.grid_size}x{self.grid_size}")
        print(f"박스 수: {self.num_boxes}")
        print(f"클래스 수: {self.num_classes}")
        print(f"총 파라미터: {self.model.count_params():,}")
        
        return self.model
    
    def yolo_loss(self, y_true, y_pred):
        """YOLO 손실 함수"""
        # 좌표 손실 가중치
        lambda_coord = 5.0
        # 객체 없는 셀의 confidence 손실 가중치
        lambda_noobj = 0.5
        
        batch_size = tf.shape(y_pred)[0]
        grid_size = self.grid_size
        num_boxes = self.num_boxes
        num_classes = self.num_classes
        
        # 예측값과 실제값 분리
        pred_boxes = y_pred[..., :num_boxes*5]
        pred_classes = y_pred[..., num_boxes*5:]
        
        true_boxes = y_true[..., :num_boxes*5] 
        true_classes = y_true[..., num_boxes*5:]
        
        # 박스별로 분리
        pred_box_xy = pred_boxes[..., :2]
        pred_box_wh = pred_boxes[..., 2:4]
        pred_box_conf = pred_boxes[..., 4:5]
        
        true_box_xy = true_boxes[..., :2]
        true_box_wh = true_boxes[..., 2:4]
        true_box_conf = true_boxes[..., 4:5]
        
        # 좌표 손실 (객체가 있는 셀만)
        coord_mask = true_box_conf
        coord_loss = lambda_coord * coord_mask * (
            tf.reduce_sum(tf.square(true_box_xy - pred_box_xy), axis=-1, keepdims=True) +
            tf.reduce_sum(tf.square(tf.sqrt(true_box_wh) - tf.sqrt(pred_box_wh)), axis=-1, keepdims=True)
        )
        
        # Confidence 손실
        conf_loss_obj = coord_mask * tf.square(true_box_conf - pred_box_conf)
        conf_loss_noobj = lambda_noobj * (1 - coord_mask) * tf.square(true_box_conf - pred_box_conf)
        
        # 클래스 손실
        class_loss = coord_mask[..., 0:1] * tf.reduce_sum(
            tf.square(true_classes - pred_classes), axis=-1, keepdims=True
        )
        
        # 총 손실
        total_loss = tf.reduce_mean(coord_loss + conf_loss_obj + conf_loss_noobj + class_loss)
        
        return total_loss


class YOLODataGenerator:
    """YOLO 데이터 생성기"""
    
    def __init__(self, grid_size=7, num_classes=20):
        self.grid_size = grid_size
        self.num_classes = num_classes
        
    def generate_synthetic_data(self, batch_size=32, num_samples=1000):
        """합성 데이터 생성"""
        images = np.random.rand(num_samples, 448, 448, 3)
        
        # 각 이미지에 대해 랜덤 바운딩 박스 생성
        labels = []
        
        for _ in range(num_samples):
            # 그리드 기반 라벨 초기화
            label = np.zeros((self.grid_size, self.grid_size, 2*5 + self.num_classes))
            
            # 랜덤 객체 1-3개 생성
            num_objects = np.random.randint(1, 4)
            
            for _ in range(num_objects):
                # 랜덤 바운딩 박스
                x_center = np.random.rand()
                y_center = np.random.rand()
                width = np.random.uniform(0.1, 0.4)
                height = np.random.uniform(0.1, 0.4)
                
                # 어느 그리드 셀에 속하는지 계산
                grid_x = int(x_center * self.grid_size)
                grid_y = int(y_center * self.grid_size)
                
                # 그리드 내 상대 좌표
                rel_x = x_center * self.grid_size - grid_x
                rel_y = y_center * self.grid_size - grid_y
                
                # 라벨 할당 (첫 번째 박스에만)
                if label[grid_y, grid_x, 4] == 0:  # 아직 객체가 할당되지 않은 셀
                    label[grid_y, grid_x, 0] = rel_x
                    label[grid_y, grid_x, 1] = rel_y
                    label[grid_y, grid_x, 2] = width
                    label[grid_y, grid_x, 3] = height
                    label[grid_y, grid_x, 4] = 1.0  # confidence
                    
                    # 랜덤 클래스
                    class_idx = np.random.randint(0, self.num_classes)
                    label[grid_y, grid_x, 10 + class_idx] = 1.0
            
            labels.append(label)
        
        return images, np.array(labels)


def quick_yolo_demo():
    """빠른 YOLO 데모"""
    print("\n" + "="*60)
    print("YOLO 객체 탐지 빠른 데모")
    print("="*60)
    
    # YOLO 개념 설명 및 시각화
    theory = YOLOTheory()
    theory.explain_object_detection()
    theory.visualize_yolo_concept()
    
    if not TF_AVAILABLE:
        print("TensorFlow가 필요합니다.")
        return
    
    # 간단한 YOLO 모델 생성
    print("\n[1] YOLO 모델 생성...")
    yolo = SimpleYOLO(input_shape=(224, 224, 3), grid_size=7, num_boxes=2, num_classes=5)
    model = yolo.build_model()
    
    # 모델 컴파일
    model.compile(
        optimizer='adam',
        loss=yolo.yolo_loss,
        metrics=['mae']
    )
    
    # 합성 데이터 생성
    print("\n[2] 합성 데이터 생성...")
    data_gen = YOLODataGenerator(grid_size=7, num_classes=5)
    X_train, y_train = data_gen.generate_synthetic_data(num_samples=100)
    
    # 입력 크기 조정
    X_train_resized = tf.image.resize(X_train, (224, 224))
    
    print(f"   훈련 데이터: {X_train_resized.shape}")
    print(f"   라벨 데이터: {y_train.shape}")
    
    # 간단한 훈련
    print("\n[3] 모델 훈련...")
    try:
        history = model.fit(
            X_train_resized, y_train,
            batch_size=8,
            epochs=3,
            validation_split=0.2,
            verbose=1
        )
        print("   훈련 완료!")
    except Exception as e:
        print(f"   훈련 중 오류: {e}")
        print("   데모를 위해 사전 훈련된 가중치 없이 진행...")
    
    # IoU 계산 예시
    print("\n[4] IoU 계산 예시...")
    box1 = [0.2, 0.3, 0.7, 0.8]  # [x1, y1, x2, y2]
    box2 = [0.4, 0.4, 0.9, 0.9]
    iou = YOLOUtils.compute_iou(box1, box2)
    print(f"   박스1: {box1}")
    print(f"   박스2: {box2}")
    print(f"   IoU: {iou:.3f}")
    
    # NMS 예시
    print("\n[5] Non-Maximum Suppression 예시...")
    boxes = np.array([
        [0.1, 0.1, 0.5, 0.5],
        [0.15, 0.15, 0.55, 0.55],
        [0.7, 0.7, 0.9, 0.9]
    ])
    scores = np.array([0.9, 0.8, 0.95])
    
    keep_indices = YOLOUtils.non_max_suppression(boxes, scores, iou_threshold=0.3)
    print(f"   원본 박스 수: {len(boxes)}")
    print(f"   NMS 후 박스 수: {len(keep_indices)}")
    print(f"   유지된 인덱스: {keep_indices}")
    
    # YOLO 시각화
    print("\n[6] YOLO 결과 시각화...")
    
    # 가상의 탐지 결과 시각화
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Before NMS
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].add_patch(patches.Rectangle((0.1, 0.1), 0.4, 0.4,
                                       linewidth=2, edgecolor='red', 
                                       facecolor='none', alpha=0.7))
    axes[0].add_patch(patches.Rectangle((0.15, 0.15), 0.4, 0.4,
                                       linewidth=2, edgecolor='blue', 
                                       facecolor='none', alpha=0.7))
    axes[0].add_patch(patches.Rectangle((0.7, 0.7), 0.2, 0.2,
                                       linewidth=2, edgecolor='green', 
                                       facecolor='none', alpha=0.7))
    axes[0].set_title('Before NMS\n(Multiple Overlapping Boxes)')
    axes[0].text(0.3, 0.3, '0.9', color='red', fontsize=12)
    axes[0].text(0.35, 0.35, '0.8', color='blue', fontsize=12)
    axes[0].text(0.8, 0.8, '0.95', color='green', fontsize=12)
    
    # After NMS
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    for idx in keep_indices:
        if idx == 0:
            color, x, y, w, h = 'red', 0.1, 0.1, 0.4, 0.4
            score = 0.9
        elif idx == 2:
            color, x, y, w, h = 'green', 0.7, 0.7, 0.2, 0.2
            score = 0.95
        else:
            continue
            
        axes[1].add_patch(patches.Rectangle((x, y), w, h,
                                           linewidth=2, edgecolor=color, 
                                           facecolor='none'))
        axes[1].text(x+w/2, y+h/2, f'{score}', color=color, 
                    ha='center', va='center', fontsize=12)
    
    axes[1].set_title('After NMS\n(Non-overlapping Boxes)')
    
    plt.tight_layout()
    plt.savefig('yolo_nms_demo.png')
    plt.show()
    
    print("\n[완료] YOLO 데모 완료!")
    print("생성된 파일:")
    print("- yolo_concept.png: YOLO 개념 시각화")
    print("- yolo_nms_demo.png: NMS 과정 시각화")


def main():
    """메인 실행 함수"""
    print("="*60)
    print("1주차: YOLO 객체 탐지 시스템")
    print("="*60)
    
    quick_yolo_demo()


if __name__ == "__main__":
    main()