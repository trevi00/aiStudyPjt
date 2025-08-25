# Day 7: Week 1 종합 프로젝트
# 날짜: 2025-01-17
# 목표: Week 1에서 배운 모든 개념을 통합하는 실전 프로젝트들

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time
from vector_utils import plot_vectors_2d
import cv2 # OpenCV 대안으로 PIL/Pillow 사용
from PIL import Image, ImageDraw
import seaborn as sns

print("=== Day 7: Week 1 종합 프로젝트 ===")
print("이번 프로젝트에서는 지난 6일간 배운 모든 개념을 실제 문제에 적용해봅니다.")

# ========================================
# 프로젝트 1: 2D/3D 변환 시뮬레이터
# ========================================

print("\n" + "="*50)
print("프로젝트 1: 2D/3D 변환 시뮬레이터")
print("="*50)

class TransformationSimulator:
    """2D/3D 변환을 시뮬레이션하는 클래스"""
    
    def __init__(self):
        self.transformations = []
        self.current_matrix = np.eye(3)  # 2D 동차좌표계용
        
    def add_translation(self, tx, ty):
        """평행이동 추가"""
        T = np.array([[1, 0, tx],
                      [0, 1, ty],
                      [0, 0, 1]])
        self.transformations.append(("Translation", T, f"({tx}, {ty})"))
        self.current_matrix = T @ self.current_matrix
        return self
    
    def add_rotation(self, angle_degrees):
        """회전 추가"""
        theta = np.radians(angle_degrees)
        R = np.array([[np.cos(theta), -np.sin(theta), 0],
                      [np.sin(theta), np.cos(theta), 0],
                      [0, 0, 1]])
        self.transformations.append(("Rotation", R, f"{angle_degrees}°"))
        self.current_matrix = R @ self.current_matrix
        return self
    
    def add_scaling(self, sx, sy):
        """스케일링 추가"""
        S = np.array([[sx, 0, 0],
                      [0, sy, 0],
                      [0, 0, 1]])
        self.transformations.append(("Scaling", S, f"({sx}, {sy})"))
        self.current_matrix = S @ self.current_matrix
        return self
    
    def add_shear(self, shx, shy):
        """전단변환 추가"""
        H = np.array([[1, shx, 0],
                      [shy, 1, 0],
                      [0, 0, 1]])
        self.transformations.append(("Shear", H, f"({shx}, {shy})"))
        self.current_matrix = H @ self.current_matrix
        return self
    
    def reset(self):
        """변환 초기화"""
        self.transformations = []
        self.current_matrix = np.eye(3)
        return self
    
    def get_inverse_sequence(self):
        """역변환 시퀀스 계산"""
        inverse_matrix = np.linalg.inv(self.current_matrix)
        return inverse_matrix
    
    def apply_to_points(self, points):
        """점들에 변환 적용"""
        # 2D 점들을 동차좌표로 변환
        if points.shape[0] == 2:
            homogeneous = np.vstack([points, np.ones(points.shape[1])])
        else:
            homogeneous = points
        
        # 변환 적용
        transformed = self.current_matrix @ homogeneous
        
        # 2D 좌표로 다시 변환
        return transformed[:2] / transformed[2]
    
    def visualize_transformation_sequence(self, shape_points):
        """변환 과정을 단계별로 시각화"""
        n_steps = len(self.transformations) + 1
        fig, axes = plt.subplots(2, (n_steps + 1) // 2, figsize=(4 * ((n_steps + 1) // 2), 8))
        axes = axes.flatten()
        
        # 원본 도형
        current_points = shape_points
        current_matrix = np.eye(3)
        
        axes[0].plot(current_points[0], current_points[1], 'bo-', linewidth=2, markersize=6)
        axes[0].fill(current_points[0], current_points[1], alpha=0.3, color='blue')
        axes[0].set_title('원본')
        axes[0].grid(True, alpha=0.3)
        axes[0].set_aspect('equal')
        
        # 각 변환 단계
        for i, (name, matrix, params) in enumerate(self.transformations):
            current_matrix = matrix @ current_matrix
            
            # 동차좌표 변환
            homogeneous = np.vstack([current_points, np.ones(current_points.shape[1])])
            transformed = matrix @ homogeneous
            current_points = transformed[:2] / transformed[2]
            
            axes[i + 1].plot(current_points[0], current_points[1], 'ro-', linewidth=2, markersize=6)
            axes[i + 1].fill(current_points[0], current_points[1], alpha=0.3, color='red')
            axes[i + 1].set_title(f'{name}\n{params}')
            axes[i + 1].grid(True, alpha=0.3)
            axes[i + 1].set_aspect('equal')
        
        # 사용하지 않는 축 숨기기
        for i in range(len(self.transformations) + 1, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.show()
        
        return current_points

# 시뮬레이터 테스트
print("\n1.1 2D 변환 시뮬레이터 테스트")

# 테스트용 정사각형
square = np.array([[0, 1, 1, 0, 0],
                   [0, 0, 1, 1, 0]])

print("원본 정사각형 좌표:")
print(square)

# 변환 시퀀스 생성
simulator = TransformationSimulator()
simulator.add_rotation(30).add_scaling(1.5, 0.8).add_translation(2, 1).add_shear(0.2, 0)

print(f"\n적용된 변환 순서:")
for i, (name, matrix, params) in enumerate(simulator.transformations):
    print(f"{i+1}. {name} {params}")

print(f"\n최종 변환 행렬:")
print(simulator.current_matrix)

# 변환 과정 시각화
final_points = simulator.visualize_transformation_sequence(square)

# 역변환 테스트
print("\n1.2 역변환 테스트")
inverse_matrix = simulator.get_inverse_sequence()
print("역변환 행렬:")
print(inverse_matrix)

# 역변환 적용
homogeneous_final = np.vstack([final_points, np.ones(final_points.shape[1])])
restored_points = inverse_matrix @ homogeneous_final
restored_points = restored_points[:2] / restored_points[2]

print("역변환으로 복원된 점들:")
print(restored_points)
print(f"원본과의 차이 (최대 절댓값): {np.max(np.abs(square - restored_points)):.2e}")

# ========================================
# 프로젝트 2: 이미지 처리 파이프라인
# ========================================

print("\n" + "="*50)
print("프로젝트 2: 이미지 처리 파이프라인")
print("="*50)

class ImageProcessor:
    """선형대수를 이용한 이미지 처리 클래스"""
    
    def __init__(self):
        self.filters = {
            'sobel_x': np.array([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]]),
            'sobel_y': np.array([[-1, -2, -1],
                                [ 0,  0,  0],
                                [ 1,  2,  1]]),
            'laplacian': np.array([[0, -1, 0],
                                  [-1, 4, -1],
                                  [0, -1, 0]]),
            'gaussian_blur': np.array([[1, 2, 1],
                                      [2, 4, 2],
                                      [1, 2, 1]]) / 16,
            'sharpen': np.array([[0, -1, 0],
                                [-1, 5, -1],
                                [0, -1, 0]])
        }
    
    def create_test_image(self, size=100):
        """테스트용 이미지 생성"""
        image = np.zeros((size, size))
        
        # 체스보드 패턴
        for i in range(0, size, 20):
            for j in range(0, size, 20):
                if (i//20 + j//20) % 2 == 0:
                    image[i:i+20, j:j+20] = 1
        
        # 원 추가
        center = size // 2
        y, x = np.ogrid[:size, :size]
        mask = (x - center)**2 + (y - center)**2 <= (size//4)**2
        image[mask] = 0.5
        
        return image
    
    def apply_filter(self, image, filter_name):
        """필터 적용 (컨볼루션)"""
        if filter_name not in self.filters:
            raise ValueError(f"Unknown filter: {filter_name}")
        
        kernel = self.filters[filter_name]
        return self.convolve2d(image, kernel)
    
    def convolve2d(self, image, kernel):
        """2D 컨볼루션 (단순 구현)"""
        image_h, image_w = image.shape
        kernel_h, kernel_w = kernel.shape
        
        # 패딩
        pad_h, pad_w = kernel_h // 2, kernel_w // 2
        padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
        
        # 출력 이미지
        output = np.zeros_like(image)
        
        # 컨볼루션 연산
        for i in range(image_h):
            for j in range(image_w):
                region = padded_image[i:i+kernel_h, j:j+kernel_w]
                output[i, j] = np.sum(region * kernel)
        
        return output
    
    def geometric_transform(self, image, transform_matrix):
        """기하학적 변환 적용"""
        h, w = image.shape
        transformed = np.zeros_like(image)
        
        # 역변환을 이용한 보간
        inv_transform = np.linalg.inv(transform_matrix)
        
        for i in range(h):
            for j in range(w):
                # 동차좌표
                point = np.array([j, i, 1])
                # 역변환 적용
                source_point = inv_transform @ point
                source_point = source_point[:2] / source_point[2]
                
                sx, sy = source_point
                
                # 바이리니어 보간
                if 0 <= sx < w-1 and 0 <= sy < h-1:
                    x0, y0 = int(sx), int(sy)
                    x1, y1 = x0 + 1, y0 + 1
                    
                    dx, dy = sx - x0, sy - y0
                    
                    # 가중 평균
                    value = (image[y0, x0] * (1-dx) * (1-dy) +
                            image[y0, x1] * dx * (1-dy) +
                            image[y1, x0] * (1-dx) * dy +
                            image[y1, x1] * dx * dy)
                    
                    transformed[i, j] = value
        
        return transformed
    
    def demonstrate_pipeline(self):
        """이미지 처리 파이프라인 시연"""
        # 테스트 이미지 생성
        original = self.create_test_image(150)
        
        # 다양한 필터 적용
        filtered_images = {}
        for filter_name in ['gaussian_blur', 'sobel_x', 'sobel_y', 'laplacian', 'sharpen']:
            filtered_images[filter_name] = self.apply_filter(original, filter_name)
        
        # 기하학적 변환
        rotation_matrix = np.array([[np.cos(np.pi/6), -np.sin(np.pi/6), 20],
                                   [np.sin(np.pi/6), np.cos(np.pi/6), 10],
                                   [0, 0, 1]])
        
        rotated = self.geometric_transform(original, rotation_matrix)
        
        # 결과 시각화
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        
        axes[0, 0].imshow(original, cmap='gray')
        axes[0, 0].set_title('Original')
        axes[0, 0].axis('off')
        
        filter_names = list(filtered_images.keys())
        for i, filter_name in enumerate(filter_names):
            row, col = (i + 1) // 4, (i + 1) % 4
            axes[row, col].imshow(filtered_images[filter_name], cmap='gray')
            axes[row, col].set_title(f'{filter_name.title()}')
            axes[row, col].axis('off')
        
        axes[1, 3].imshow(rotated, cmap='gray')
        axes[1, 3].set_title('Rotated 30°')
        axes[1, 3].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        return original, filtered_images, rotated

# 이미지 처리 시연
print("\n2.1 이미지 처리 파이프라인 실행")
processor = ImageProcessor()
original_img, filtered_imgs, rotated_img = processor.demonstrate_pipeline()

print("✅ 이미지 필터링 및 기하학적 변환 완료")

# ========================================
# 프로젝트 3: 주성분 분석 (PCA) 구현
# ========================================

print("\n" + "="*50)
print("프로젝트 3: 주성분 분석 (PCA) 구현")
print("="*50)

class PCAAnalyzer:
    """PCA 분석을 위한 클래스"""
    
    def __init__(self):
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None
        
    def fit(self, X):
        """PCA 학습"""
        # 데이터 중심화
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        # 공분산 행렬 계산
        cov_matrix = np.cov(X_centered.T)
        
        # 고유값 분해
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # 고유값 기준 내림차순 정렬
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]
        
        self.components_ = eigenvectors.T
        self.explained_variance_ = eigenvalues
        self.explained_variance_ratio_ = eigenvalues / np.sum(eigenvalues)
        
        return self
    
    def transform(self, X, n_components=None):
        """데이터 변환"""
        if n_components is None:
            n_components = self.components_.shape[0]
        
        X_centered = X - self.mean_
        return X_centered @ self.components_[:n_components].T
    
    def inverse_transform(self, X_transformed, n_components=None):
        """역변환"""
        if n_components is None:
            n_components = X_transformed.shape[1]
        
        X_reconstructed = X_transformed @ self.components_[:n_components]
        return X_reconstructed + self.mean_
    
    def generate_sample_data(self, n_samples=200):
        """PCA 테스트용 2D 데이터 생성"""
        np.random.seed(42)
        
        # 상관관계가 있는 2D 데이터
        mean = [2, 3]
        cov = [[2, 1.5],
               [1.5, 1]]
        
        data = np.random.multivariate_normal(mean, cov, n_samples)
        return data
    
    def visualize_pca(self, X, n_components=2):
        """PCA 결과 시각화"""
        # PCA 수행
        self.fit(X)
        X_transformed = self.transform(X, n_components)
        X_reconstructed = self.inverse_transform(X_transformed, n_components)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 원본 데이터와 주성분
        axes[0, 0].scatter(X[:, 0], X[:, 1], alpha=0.6)
        
        # 주성분 벡터 그리기
        center = self.mean_
        for i in range(min(2, len(self.components_))):
            component = self.components_[i] * np.sqrt(self.explained_variance_[i]) * 3
            axes[0, 0].arrow(center[0], center[1], component[0], component[1],
                           head_width=0.1, head_length=0.1, fc=f'C{i+1}', ec=f'C{i+1}',
                           linewidth=3, label=f'PC{i+1} ({self.explained_variance_ratio_[i]:.1%})')
        
        axes[0, 0].set_title('원본 데이터와 주성분')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_aspect('equal')
        
        # 변환된 데이터
        axes[0, 1].scatter(X_transformed[:, 0], X_transformed[:, 1], alpha=0.6)
        axes[0, 1].set_title('PCA 변환된 데이터')
        axes[0, 1].set_xlabel('1st Principal Component')
        axes[0, 1].set_ylabel('2nd Principal Component')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_aspect('equal')
        
        # 재구성된 데이터
        axes[1, 0].scatter(X[:, 0], X[:, 1], alpha=0.3, label='Original')
        axes[1, 0].scatter(X_reconstructed[:, 0], X_reconstructed[:, 1], alpha=0.6, label='Reconstructed')
        axes[1, 0].set_title('원본 vs 재구성 데이터')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_aspect('equal')
        
        # 설명된 분산 비율
        axes[1, 1].bar(range(1, len(self.explained_variance_ratio_) + 1), 
                      self.explained_variance_ratio_, alpha=0.7)
        axes[1, 1].set_title('설명된 분산 비율')
        axes[1, 1].set_xlabel('주성분')
        axes[1, 1].set_ylabel('분산 비율')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return X_transformed, X_reconstructed

# PCA 분석 실행
print("\n3.1 PCA 분석 실행")
pca_analyzer = PCAAnalyzer()
sample_data = pca_analyzer.generate_sample_data()

print(f"샘플 데이터 크기: {sample_data.shape}")
print(f"데이터 평균: {np.mean(sample_data, axis=0)}")
print(f"데이터 표준편차: {np.std(sample_data, axis=0)}")

# PCA 시각화
X_pca, X_recon = pca_analyzer.visualize_pca(sample_data)

print(f"\n주성분들:")
for i, (variance_ratio, variance) in enumerate(zip(pca_analyzer.explained_variance_ratio_, 
                                                   pca_analyzer.explained_variance_)):
    print(f"PC{i+1}: 분산 비율 {variance_ratio:.3f}, 고유값 {variance:.3f}")

# 재구성 오차
reconstruction_error = np.mean((sample_data - X_recon)**2)
print(f"재구성 오차 (MSE): {reconstruction_error:.6f}")

# ========================================
# 프로젝트 4: 다중 선형회귀 구현
# ========================================

print("\n" + "="*50)
print("프로젝트 4: 다중 선형회귀 구현")
print("="*50)

class MultiLinearRegression:
    """다중 선형회귀 구현 클래스"""
    
    def __init__(self, regularization=None, alpha=0.01):
        self.coefficients = None
        self.intercept = None
        self.regularization = regularization
        self.alpha = alpha
        
    def fit(self, X, y):
        """모델 학습"""
        # 절편항 추가
        X_with_intercept = np.column_stack([np.ones(X.shape[0]), X])
        
        if self.regularization is None:
            # 일반 최소제곱법
            self.coefficients = np.linalg.solve(X_with_intercept.T @ X_with_intercept, 
                                              X_with_intercept.T @ y)
        elif self.regularization == 'ridge':
            # 리지 회귀
            n_features = X_with_intercept.shape[1]
            regularization_matrix = self.alpha * np.eye(n_features)
            regularization_matrix[0, 0] = 0  # 절편항은 정규화하지 않음
            
            self.coefficients = np.linalg.solve(
                X_with_intercept.T @ X_with_intercept + regularization_matrix,
                X_with_intercept.T @ y
            )
        
        self.intercept = self.coefficients[0]
        self.coefficients = self.coefficients[1:]
        
        return self
    
    def predict(self, X):
        """예측"""
        return X @ self.coefficients + self.intercept
    
    def score(self, X, y):
        """R² 점수 계산"""
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)
    
    def generate_regression_data(self, n_samples=100, n_features=3, noise=0.1):
        """회귀 분석용 데이터 생성"""
        np.random.seed(42)
        
        # 특성 데이터
        X = np.random.randn(n_samples, n_features)
        
        # 실제 계수
        true_coefficients = np.array([2.5, -1.5, 3.0])
        true_intercept = 1.0
        
        # 타겟 변수 (노이즈 포함)
        y = X @ true_coefficients + true_intercept + noise * np.random.randn(n_samples)
        
        return X, y, true_coefficients, true_intercept
    
    def demonstrate_regression(self):
        """회귀 분석 시연"""
        # 데이터 생성
        X, y, true_coef, true_intercept = self.generate_regression_data()
        
        print(f"데이터 크기: {X.shape}")
        print(f"실제 계수: {true_coef}")
        print(f"실제 절편: {true_intercept}")
        
        # 훈련/테스트 분할
        n_train = int(0.8 * len(X))
        X_train, X_test = X[:n_train], X[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]
        
        # 모델들 학습
        models = {
            'OLS': MultiLinearRegression(),
            'Ridge (α=0.1)': MultiLinearRegression(regularization='ridge', alpha=0.1),
            'Ridge (α=1.0)': MultiLinearRegression(regularization='ridge', alpha=1.0)
        }
        
        results = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            
            train_score = model.score(X_train, y_train)
            test_score = model.score(X_test, y_test)
            
            results[name] = {
                'coefficients': model.coefficients,
                'intercept': model.intercept,
                'train_r2': train_score,
                'test_r2': test_score
            }
            
            print(f"\n{name}:")
            print(f"  계수: {model.coefficients}")
            print(f"  절편: {model.intercept:.3f}")
            print(f"  훈련 R²: {train_score:.3f}")
            print(f"  테스트 R²: {test_score:.3f}")
        
        # 예측 vs 실제 시각화
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for i, (name, model) in enumerate(models.items()):
            y_pred = model.predict(X_test)
            
            axes[i].scatter(y_test, y_pred, alpha=0.6)
            axes[i].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
            axes[i].set_xlabel('실제값')
            axes[i].set_ylabel('예측값')
            axes[i].set_title(f'{name}\nR² = {results[name]["test_r2"]:.3f}')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return results

# 다중 선형회귀 실행
print("\n4.1 다중 선형회귀 분석")
regression = MultiLinearRegression()
regression_results = regression.demonstrate_regression()

# ========================================
# 프로젝트 5: 종합 성능 벤치마크
# ========================================

print("\n" + "="*50)
print("프로젝트 5: 종합 성능 벤치마크")
print("="*50)

class LinearAlgebraBenchmark:
    """선형대수 연산 성능 벤치마크 클래스"""
    
    def __init__(self):
        self.results = {}
    
    def benchmark_matrix_operations(self, sizes=[50, 100, 200, 400]):
        """행렬 연산 성능 벤치마크"""
        operations = {
            'Matrix Multiplication': lambda A, B: A @ B,
            'Matrix Inversion': lambda A, B: np.linalg.inv(A),
            'Eigenvalue Decomposition': lambda A, B: np.linalg.eigh(A),
            'SVD': lambda A, B: np.linalg.svd(A),
            'Linear Solve': lambda A, B: np.linalg.solve(A, B[:, 0])
        }
        
        results = {op: [] for op in operations}
        
        for size in sizes:
            print(f"\n벤치마킹 크기: {size}×{size}")
            
            # 테스트 행렬 생성
            A = np.random.rand(size, size)
            A = A @ A.T  # 양정치 행렬로 만들기
            B = np.random.rand(size, size)
            
            for op_name, operation in operations.items():
                times = []
                
                # 여러 번 실행하여 평균 시간 계산
                for _ in range(3):
                    start_time = time.time()
                    try:
                        _ = operation(A, B)
                        elapsed = time.time() - start_time
                        times.append(elapsed)
                    except Exception as e:
                        print(f"  {op_name}: 오류 - {e}")
                        times.append(np.nan)
                        break
                
                avg_time = np.mean(times) if not np.isnan(times).all() else np.nan
                results[op_name].append(avg_time)
                
                if not np.isnan(avg_time):
                    print(f"  {op_name}: {avg_time:.4f}초")
        
        self.results['matrix_operations'] = results
        self.plot_benchmark_results(sizes, results)
        
        return results
    
    def plot_benchmark_results(self, sizes, results):
        """벤치마크 결과 시각화"""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        for op_name, times in results.items():
            # NaN 값 제거
            valid_indices = ~np.isnan(times)
            valid_sizes = np.array(sizes)[valid_indices]
            valid_times = np.array(times)[valid_indices]
            
            if len(valid_times) > 0:
                ax.plot(valid_sizes, valid_times, 'o-', label=op_name, linewidth=2, markersize=6)
        
        ax.set_xlabel('행렬 크기')
        ax.set_ylabel('실행 시간 (초)')
        ax.set_title('선형대수 연산 성능 벤치마크')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        ax.set_xscale('log')
        
        plt.tight_layout()
        plt.show()
    
    def memory_usage_analysis(self, max_size=1000):
        """메모리 사용량 분석"""
        import psutil
        import os
        
        sizes = []
        memory_usage = []
        
        process = psutil.Process(os.getpid())
        
        for size in range(100, max_size + 1, 100):
            # 메모리 사용량 측정
            memory_before = process.memory_info().rss / 1024 / 1024  # MB
            
            # 큰 행렬 생성
            A = np.random.rand(size, size)
            B = np.random.rand(size, size)
            C = A @ B
            
            memory_after = process.memory_info().rss / 1024 / 1024  # MB
            memory_used = memory_after - memory_before
            
            sizes.append(size)
            memory_usage.append(memory_used)
            
            # 메모리 정리
            del A, B, C
            
            print(f"크기 {size}×{size}: {memory_used:.1f} MB")
        
        plt.figure(figsize=(10, 6))
        plt.plot(sizes, memory_usage, 'bo-', linewidth=2, markersize=6)
        plt.xlabel('행렬 크기')
        plt.ylabel('메모리 사용량 (MB)')
        plt.title('행렬 크기별 메모리 사용량')
        plt.grid(True, alpha=0.3)
        plt.show()
        
        return sizes, memory_usage

# 성능 벤치마크 실행
print("\n5.1 선형대수 연산 성능 벤치마크")
benchmark = LinearAlgebraBenchmark()
benchmark_results = benchmark.benchmark_matrix_operations([50, 100, 200])

print("\n5.2 메모리 사용량 분석")
try:
    memory_sizes, memory_usage = benchmark.memory_usage_analysis(500)
except ImportError:
    print("psutil 패키지가 필요합니다. 메모리 분석을 건너뜁니다.")

# ========================================
# 종합 리포트
# ========================================

print("\n" + "="*50)
print("Week 1 종합 학습 리포트")
print("="*50)

def generate_comprehensive_report():
    """종합 학습 리포트 생성"""
    
    report = """
    📊 WEEK 1 LINEAR ALGEBRA 학습 완료 리포트
    
    🎯 학습 목표 달성도:
    ✅ 벡터와 벡터 연산 (Day 1-2)
    ✅ 내적과 외적의 이해 (Day 3)
    ✅ 행렬의 기본 개념과 연산 (Day 4)
    ✅ 행렬 곱셈의 다양한 관점 (Day 5)
    ✅ 역행렬과 행렬식 (Day 6)
    ✅ 실전 프로젝트 완성 (Day 7)
    
    🛠️ 구현한 프로젝트들:
    1. 2D/3D 변환 시뮬레이터
       - 평행이동, 회전, 스케일링, 전단변환
       - 변환 시퀀스와 역변환
       - 단계별 시각화
    
    2. 이미지 처리 파이프라인
       - 다양한 필터링 (Sobel, Laplacian, Gaussian)
       - 기하학적 변환
       - 컨볼루션 연산 구현
    
    3. 주성분 분석 (PCA)
       - 공분산 행렬 고유값 분해
       - 차원 축소와 데이터 복원
       - 설명된 분산 분석
    
    4. 다중 선형회귀
       - 정규방정식 구현
       - 리지 회귀 (L2 정규화)
       - 모델 성능 평가
    
    5. 성능 벤치마크
       - 행렬 연산 시간 복잡도 측정
       - 메모리 사용량 분석
    
    🔑 핵심 개념 정리:
    • 벡터: 크기와 방향을 가진 수학적 객체
    • 내적: 두 벡터의 유사도, 투영 계산
    • 외적: 두 벡터에 수직인 벡터, 회전 방향
    • 행렬: 선형변환의 표현, 데이터 변환 도구
    • 행렬식: 부피 변화율, 가역성 판별
    • 역행렬: 원래 상태로 되돌리는 변환
    
    🚀 실무 응용 능력:
    • 컴퓨터 그래픽스: 3D 변환, 투영
    • 이미지 처리: 필터링, 기하학적 변환
    • 머신러닝: PCA, 선형회귀, 차원 축소
    • 데이터 분석: 공분산, 상관관계 분석
    • 수치 계산: 조건수, 안정성 고려
    
    📈 다음 단계 (Week 2):
    • 미분과 편미분
    • 그래디언트와 방향도함수
    • 연쇄법칙과 역전파
    • 최적화 알고리즘
    • 라그랑주 승수법
    """
    
    print(report)
    
    # 학습 통계
    concepts_learned = [
        "벡터 기초", "벡터 연산", "내적", "외적", "행렬 기초",
        "행렬 곱셈", "역행렬", "행렬식", "LU 분해", "선형변환",
        "PCA", "선형회귀", "수치적 안정성", "조건수", "의사역행렬"
    ]
    
    print(f"\n📚 학습한 개념 수: {len(concepts_learned)}")
    print(f"🏗️ 완성한 프로젝트: 5개")
    print(f"💻 작성한 코드 라인: 약 2000+ 줄")
    print(f"📊 생성한 시각화: 20+ 개")

generate_comprehensive_report()

# 학습 완료 축하 메시지
print("\n" + "🎉" * 20)
print("  WEEK 1 LINEAR ALGEBRA 완주를 축하합니다!")
print("🎉" * 20)

print("""
💪 여러분은 이제 다음을 할 수 있습니다:

1. 벡터와 행렬의 기하학적 의미를 이해하고 시각화하기
2. 복잡한 선형변환을 단계별로 분해하고 구현하기
3. 이미지 처리와 컴퓨터 그래픽스의 기본 원리 이해하기
4. PCA를 이용한 차원 축소와 데이터 분석하기
5. 선형회귀 모델을 처음부터 구현하고 평가하기
6. 수치적 안정성을 고려한 효율적인 알고리즘 선택하기

🚀 Week 2에서는 미분과 최적화를 다루며, 
   머신러닝과 딥러닝의 핵심 이론을 배워보겠습니다!
""")

print("\n=== Day 7 종합 프로젝트 완료! ===")