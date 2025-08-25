"""
YOLO 빠른 테스트: 기본 객체 탐지 데모
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("YOLO 기초 - 객체 탐지 빠른 테스트")
print("=" * 50)

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    
    print(f"TensorFlow {tf.__version__} 사용")
    
    # YOLO 핵심 함수들
    print("\n[1] YOLO 핵심 함수 구현...")
    
    def calculate_iou(box1, box2):
        """IoU 계산 (x1, y1, x2, y2 형태)"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def non_max_suppression(boxes, scores, iou_threshold=0.5):
        """비최대 억제"""
        if len(boxes) == 0:
            return []
        
        # 점수 순으로 정렬
        indices = np.argsort(scores)[::-1]
        keep = []
        
        while len(indices) > 0:
            current = indices[0]
            keep.append(current)
            
            if len(indices) == 1:
                break
            
            # 현재 박스와 나머지 박스들의 IoU 계산
            ious = []
            for i in indices[1:]:
                iou = calculate_iou(boxes[current], boxes[i])
                ious.append(iou)
            
            # IoU 임계값 미만인 박스들만 유지
            ious = np.array(ious)
            indices = indices[1:][ious < iou_threshold]
        
        return keep
    
    print("   IoU 및 NMS 함수 구현 완료")
    
    # 간단한 YOLO 모델
    print("\n[2] 간단한 YOLO 모델 생성...")
    
    def create_simple_yolo(input_shape=(64, 64, 3), grid_size=4, num_classes=3):
        """간단한 YOLO 모델 생성"""
        model = models.Sequential([
            # 특징 추출부
            layers.Conv2D(16, 3, activation='relu', input_shape=input_shape),
            layers.MaxPooling2D(2),
            layers.Conv2D(32, 3, activation='relu'),
            layers.MaxPooling2D(2),
            layers.Conv2D(64, 3, activation='relu'),
            layers.MaxPooling2D(2),
            
            # YOLO 출력부 (grid_size x grid_size x (5 + num_classes))
            # 5 = x, y, w, h, confidence
            layers.Conv2D(5 + num_classes, 1, activation='sigmoid'),
            layers.GlobalAveragePooling2D(),
            layers.Dense(grid_size * grid_size * (5 + num_classes), activation='sigmoid'),
            layers.Reshape((grid_size, grid_size, 5 + num_classes))
        ])
        return model
    
    model = create_simple_yolo()
    print(f"   파라미터: {model.count_params():,}")
    print(f"   출력 형태: {model.output_shape}")
    
    # 합성 데이터 생성
    print("\n[3] 합성 데이터 생성...")
    
    def generate_synthetic_data(num_samples=100, img_size=64, grid_size=4):
        """합성 객체 탐지 데이터 생성"""
        images = []
        labels = []
        
        for _ in range(num_samples):
            # 빈 이미지
            img = np.zeros((img_size, img_size, 3))
            label = np.zeros((grid_size, grid_size, 8))  # 5 + 3 classes
            
            # 랜덤 객체 1-2개 생성
            num_objects = np.random.randint(1, 3)
            
            for _ in range(num_objects):
                # 객체 위치와 크기
                x = np.random.randint(10, img_size - 20)
                y = np.random.randint(10, img_size - 20)
                w = np.random.randint(8, 20)
                h = np.random.randint(8, 20)
                
                # 객체 클래스 (0: 빨강, 1: 초록, 2: 파랑)
                obj_class = np.random.randint(0, 3)
                colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
                color = colors[obj_class]
                
                # 이미지에 직사각형 그리기
                img[y:y+h, x:x+w] = color
                
                # 그리드 셀 계산
                grid_x = int((x + w/2) / img_size * grid_size)
                grid_y = int((y + h/2) / img_size * grid_size)
                grid_x = min(grid_x, grid_size - 1)
                grid_y = min(grid_y, grid_size - 1)
                
                # 라벨 설정 (정규화된 좌표)
                center_x = (x + w/2) / img_size
                center_y = (y + h/2) / img_size
                norm_w = w / img_size
                norm_h = h / img_size
                
                label[grid_y, grid_x, 0] = center_x
                label[grid_y, grid_x, 1] = center_y
                label[grid_y, grid_x, 2] = norm_w
                label[grid_y, grid_x, 3] = norm_h
                label[grid_y, grid_x, 4] = 1.0  # confidence
                label[grid_y, grid_x, 5 + obj_class] = 1.0  # class
            
            images.append(img)
            labels.append(label)
        
        return np.array(images), np.array(labels)
    
    X, y = generate_synthetic_data(200)
    print(f"   생성된 데이터: {X.shape}, {y.shape}")
    
    # 훈련
    print("\n[4] 모델 훈련...")
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    # 간단한 훈련
    history = model.fit(X, y, 
                       epochs=5,
                       batch_size=16,
                       validation_split=0.2,
                       verbose=1)
    
    print("   훈련 완료")
    
    # 예측 테스트
    print("\n[5] 예측 테스트...")
    
    # 테스트 이미지 생성
    test_img = np.zeros((1, 64, 64, 3))
    # 빨간 사각형
    test_img[0, 20:40, 15:35] = [1, 0, 0]
    # 초록 사각형  
    test_img[0, 10:25, 40:55] = [0, 1, 0]
    
    # 예측
    prediction = model.predict(test_img, verbose=0)
    print(f"   예측 형태: {prediction.shape}")
    
    # 결과 시각화
    print("\n[6] 결과 시각화...")
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    # 원본 합성 데이터 샘플
    sample_idx = 0
    axes[0, 0].imshow(X[sample_idx])
    axes[0, 0].set_title('Sample Training Image')
    axes[0, 0].axis('off')
    
    # 훈련 과정
    axes[0, 1].plot(history.history['loss'], label='Loss')
    axes[0, 1].plot(history.history['val_loss'], label='Val Loss')
    axes[0, 1].set_title('Training History')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 테스트 이미지
    axes[1, 0].imshow(test_img[0])
    axes[1, 0].set_title('Test Image')
    axes[1, 0].axis('off')
    
    # IoU 테스트
    box1 = [10, 10, 30, 30]
    box2 = [20, 20, 40, 40]
    iou = calculate_iou(box1, box2)
    
    # 박스 시각화
    axes[1, 1].add_patch(plt.Rectangle((10, 10), 20, 20, 
                                      fill=False, edgecolor='red', linewidth=2))
    axes[1, 1].add_patch(plt.Rectangle((20, 20), 20, 20, 
                                      fill=False, edgecolor='blue', linewidth=2))
    axes[1, 1].set_xlim(0, 50)
    axes[1, 1].set_ylim(0, 50)
    axes[1, 1].set_title(f'IoU Test: {iou:.3f}')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('quick_yolo_test.png')
    print("   quick_yolo_test.png 저장 완료")
    
    # NMS 테스트
    print("\n[7] NMS 테스트...")
    
    # 테스트 박스들
    test_boxes = [
        [10, 10, 30, 30],  # 박스 1
        [15, 15, 35, 35],  # 박스 2 (겹침)
        [40, 40, 60, 60],  # 박스 3 (분리됨)
        [12, 12, 32, 32],  # 박스 4 (박스 1과 많이 겹침)
    ]
    test_scores = [0.9, 0.7, 0.8, 0.6]
    
    kept_indices = non_max_suppression(test_boxes, test_scores, 0.5)
    
    print(f"   원본 박스 수: {len(test_boxes)}")
    print(f"   NMS 후 박스 수: {len(kept_indices)}")
    print(f"   유지된 박스 인덱스: {kept_indices}")
    
    # 모델 요약
    print("\n[8] 모델 요약...")
    confidence_scores = prediction[0, :, :, 4]  # confidence 채널
    max_confidence = np.max(confidence_scores)
    print(f"   최대 confidence: {max_confidence:.4f}")
    print(f"   활성화된 그리드 셀 수: {np.sum(confidence_scores > 0.1)}")
    
    print("\n" + "=" * 50)
    print("[완료] YOLO 기초 테스트 성공!")
    print("=" * 50)
    print("생성된 파일: quick_yolo_test.png")
    print(f"모델 파라미터: {model.count_params():,}")
    print(f"IoU 함수 테스트: {iou:.3f}")
    print(f"NMS 테스트: {len(test_boxes)} -> {len(kept_indices)} 박스")
    
except Exception as e:
    print(f"오류 발생: {e}")
    import traceback
    traceback.print_exc()