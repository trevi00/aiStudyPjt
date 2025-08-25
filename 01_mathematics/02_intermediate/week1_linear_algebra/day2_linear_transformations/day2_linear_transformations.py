#!/usr/bin/env python3
"""
Day 2 실습: 선형변환 완전 구현
선형변환의 기본 개념부터 3D 변환과 머신러닝 응용까지 포괄적 실습
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
import seaborn as sns
from scipy.spatial.transform import Rotation
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['animation.html'] = 'jshtml'

class LinearTransformations:
    """선형변환 클래스"""
    
    @staticmethod
    def identity_matrix(n):
        """n차원 항등변환"""
        return np.eye(n)
    
    @staticmethod
    def scaling_matrix(sx, sy=None):
        """스케일링 변환 행렬"""
        if sy is None:
            sy = sx  # 균등 스케일링
        return np.array([[sx, 0],
                        [0, sy]])
    
    @staticmethod
    def rotation_matrix(theta):
        """2D 회전변환 행렬 (반시계방향)"""
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s],
                        [s,  c]])
    
    @staticmethod
    def reflection_matrix(axis='x'):
        """반사변환 행렬"""
        if axis == 'x':
            return np.array([[1, 0],
                           [0, -1]])
        elif axis == 'y':
            return np.array([[-1, 0],
                           [0, 1]])
        elif axis == 'origin':
            return np.array([[-1, 0],
                           [0, -1]])
        elif axis == 'y=x':
            return np.array([[0, 1],
                           [1, 0]])
        else:
            raise ValueError("axis must be 'x', 'y', 'origin', or 'y=x'")
    
    @staticmethod
    def shear_matrix(shear_x=0, shear_y=0):
        """전단변환 행렬"""
        return np.array([[1, shear_x],
                        [shear_y, 1]])
    
    @staticmethod
    def projection_matrix(axis='x'):
        """투영변환 행렬"""
        if axis == 'x':
            return np.array([[1, 0],
                           [0, 0]])
        elif axis == 'y':
            return np.array([[0, 0],
                           [0, 1]])
        else:
            raise ValueError("axis must be 'x' or 'y'")
    
    @staticmethod
    def custom_reflection(normal_vector):
        """임의 직선에 대한 반사변환"""
        n = np.array(normal_vector) / np.linalg.norm(normal_vector)
        return np.eye(2) - 2 * np.outer(n, n)
    
    @staticmethod
    def line_reflection(angle):
        """원점을 지나는 직선에 대한 반사 (각도 입력)"""
        return np.array([[np.cos(2*angle), np.sin(2*angle)],
                        [np.sin(2*angle), -np.cos(2*angle)]])

class Transform3D:
    """3D 변환 클래스"""
    
    @staticmethod
    def rotation_x(theta):
        """x축 중심 회전"""
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[1, 0, 0],
                        [0, c, -s],
                        [0, s, c]])
    
    @staticmethod
    def rotation_y(theta):
        """y축 중심 회전"""
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, 0, s],
                        [0, 1, 0],
                        [-s, 0, c]])
    
    @staticmethod
    def rotation_z(theta):
        """z축 중심 회전"""
        c, s = np.cos(theta), np.sin(theta)
        return np.array([[c, -s, 0],
                        [s, c, 0],
                        [0, 0, 1]])
    
    @staticmethod
    def euler_rotation(alpha, beta, gamma, sequence='ZYX'):
        """오일러 각을 이용한 3D 회전"""
        if sequence == 'ZYX':
            return (Transform3D.rotation_z(alpha) @ 
                   Transform3D.rotation_y(beta) @ 
                   Transform3D.rotation_x(gamma))
        else:
            raise NotImplementedError("Only ZYX sequence implemented")
    
    @staticmethod
    def rodrigues_rotation(axis, angle):
        """로드리게스 공식을 이용한 임의 축 회전"""
        axis = np.array(axis) / np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]],
                     [axis[2], 0, -axis[0]],
                     [-axis[1], axis[0], 0]])
        
        return (np.eye(3) + 
                np.sin(angle) * K + 
                (1 - np.cos(angle)) * K @ K)

class HomogeneousCoordinates:
    """동차좌표 변환 클래스"""
    
    @staticmethod
    def to_homogeneous_2d(points):
        """2D 점을 동차좌표로 변환"""
        if points.ndim == 1:
            return np.append(points, 1)
        return np.vstack([points.T, np.ones(points.shape[0])]).T
    
    @staticmethod
    def from_homogeneous_2d(points):
        """동차좌표를 2D 점으로 변환"""
        if points.ndim == 1:
            return points[:2] / points[2]
        return (points[:, :2].T / points[:, 2]).T
    
    @staticmethod
    def affine_transform_2d(rotation_angle=0, scale=(1, 1), translation=(0, 0)):
        """2D 아핀변환 행렬 (동차좌표)"""
        # 회전 행렬
        c, s = np.cos(rotation_angle), np.sin(rotation_angle)
        R = np.array([[c, -s], [s, c]])
        
        # 스케일링
        S = np.diag(scale)
        
        # 변환 행렬
        RS = R @ S
        t = np.array(translation)
        
        # 3x3 동차좌표 행렬
        return np.array([[RS[0, 0], RS[0, 1], t[0]],
                        [RS[1, 0], RS[1, 1], t[1]],
                        [0, 0, 1]])

def demonstrate_basic_transformations():
    """기본 변환들 시연"""
    print("=== 기본 선형변환 시연 ===\n")
    
    # 테스트 벡터들
    vectors = np.array([[1, 0], [0, 1], [1, 1], [-1, 1]]).T
    print(f"원본 벡터들:\n{vectors}")
    
    # 다양한 변환들
    transformations = {
        '항등변환': LinearTransformations.identity_matrix(2),
        '2배 스케일링': LinearTransformations.scaling_matrix(2),
        '비균등 스케일링 (2×, 0.5×)': LinearTransformations.scaling_matrix(2, 0.5),
        '45도 회전': LinearTransformations.rotation_matrix(np.pi/4),
        'x축 반사': LinearTransformations.reflection_matrix('x'),
        'y=x 반사': LinearTransformations.reflection_matrix('y=x'),
        '수평 전단': LinearTransformations.shear_matrix(shear_x=0.5),
        'x축 투영': LinearTransformations.projection_matrix('x')
    }
    
    print("\n변환 결과:")
    print("-" * 60)
    
    for name, transform in transformations.items():
        transformed = transform @ vectors
        det = np.linalg.det(transform)
        
        print(f"\n{name}:")
        print(f"변환 행렬:\n{transform}")
        print(f"determinant: {det:.3f}")
        print(f"변환된 벡터들:\n{transformed}")
        
        # 기하학적 성질
        if abs(det) > 1e-10:
            if det > 0:
                orientation = "방향 보존"
            else:
                orientation = "방향 뒤바뀜"
            area_change = f"면적 {abs(det):.3f}배"
        else:
            orientation = "차원 축소"
            area_change = "면적 0"
        
        print(f"성질: {orientation}, {area_change}")

def analyze_transformation_properties():
    """변환의 성질 분석"""
    print("\n=== 변환 성질 분석 ===\n")
    
    # 테스트할 변환들
    transforms = {
        '회전 (30°)': LinearTransformations.rotation_matrix(np.pi/6),
        '스케일링 (2×, 3×)': LinearTransformations.scaling_matrix(2, 3),
        '전단 (k=1)': LinearTransformations.shear_matrix(shear_x=1),
        '반사 (x축)': LinearTransformations.reflection_matrix('x')
    }
    
    print(f"{'변환':<15} {'det':<8} {'trace':<8} {'eigenvalues':<20} {'성질'}")
    print("-" * 70)
    
    for name, T in transforms.items():
        det = np.linalg.det(T)
        trace = np.trace(T)
        eigenvals = np.linalg.eigvals(T)
        
        # 성질 분석
        properties = []
        if np.allclose(T @ T.T, np.eye(2)):
            properties.append("직교")
        if np.allclose(T, T.T):
            properties.append("대칭")
        if abs(det - 1) < 1e-10:
            properties.append("면적보존")
        if det > 0:
            properties.append("방향보존")
        
        eigenvals_str = f"[{eigenvals[0]:.3f}, {eigenvals[1]:.3f}]"
        props_str = ", ".join(properties) if properties else "일반"
        
        print(f"{name:<15} {det:<8.3f} {trace:<8.3f} {eigenvals_str:<20} {props_str}")

def demonstrate_transformation_composition():
    """변환의 합성 시연"""
    print("\n=== 변환 합성 ===\n")
    
    # 개별 변환들
    rotation = LinearTransformations.rotation_matrix(np.pi/4)
    scaling = LinearTransformations.scaling_matrix(2, 0.5)
    shear = LinearTransformations.shear_matrix(shear_x=0.5)
    
    print("개별 변환들:")
    print(f"회전 (45°):\n{rotation}\n")
    print(f"스케일링 (2×, 0.5×):\n{scaling}\n")
    print(f"전단 (k=0.5):\n{shear}\n")
    
    # 합성 순서의 중요성
    comp1 = rotation @ scaling  # 스케일링 후 회전
    comp2 = scaling @ rotation  # 회전 후 스케일링
    comp3 = shear @ rotation @ scaling  # 스케일링 → 회전 → 전단
    
    print("합성 변환들:")
    print(f"회전 ∘ 스케일링:\n{comp1}\n")
    print(f"스케일링 ∘ 회전:\n{comp2}\n")
    print(f"전단 ∘ 회전 ∘ 스케일링:\n{comp3}\n")
    
    # 교환법칙 확인
    is_commutative = np.allclose(comp1, comp2)
    print(f"회전과 스케일링의 교환법칙: {is_commutative}")
    
    # 테스트 벡터
    test_vector = np.array([1, 0])
    print(f"\n테스트 벡터 {test_vector}에 대한 결과:")
    print(f"회전 ∘ 스케일링: {comp1 @ test_vector}")
    print(f"스케일링 ∘ 회전: {comp2 @ test_vector}")
    
    # 역변환
    try:
        inv_comp3 = np.linalg.inv(comp3)
        verification = comp3 @ inv_comp3
        print(f"\n복합변환의 역변환 검증:")
        print(f"T × T^(-1):\n{verification}")
        print(f"단위행렬과의 근사: {np.allclose(verification, np.eye(2))}")
    except np.linalg.LinAlgError:
        print("역변환이 존재하지 않습니다 (특이행렬)")

def visualize_2d_transformations():
    """2D 변환 시각화"""
    print("\n=== 2D 변환 시각화 ===")
    
    # 기본 도형들 정의
    # 단위 정사각형
    square = np.array([[0, 1, 1, 0, 0],
                      [0, 0, 1, 1, 0]])
    
    # 단위원 (근사)
    theta = np.linspace(0, 2*np.pi, 50)
    circle = np.array([np.cos(theta), np.sin(theta)])
    
    # L자 모양
    L_shape = np.array([[0, 1, 1, 2, 2, 0, 0],
                       [0, 0, 1, 1, 2, 2, 0]])
    
    # 변환들
    transforms = {
        '항등변환': np.eye(2),
        '스케일링 (1.5×, 0.8×)': LinearTransformations.scaling_matrix(1.5, 0.8),
        '회전 (45°)': LinearTransformations.rotation_matrix(np.pi/4),
        '전단 (수평)': LinearTransformations.shear_matrix(shear_x=0.7),
        '반사 (y=x)': LinearTransformations.reflection_matrix('y=x'),
        '복합 (회전+스케일링)': (LinearTransformations.rotation_matrix(np.pi/6) @ 
                              LinearTransformations.scaling_matrix(1.5, 0.7))
    }
    
    # 그래프 생성
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    colors = ['blue', 'red', 'green']
    shapes = [square, circle, L_shape]
    shape_names = ['Square', 'Circle', 'L-shape']
    
    for i, (name, transform) in enumerate(transforms.items()):
        ax = axes[i]
        
        # 격자 그리기 (변환 전후)
        for x in range(-2, 4):
            for y in range(-2, 4):
                # 수직선
                line_v = np.array([[x, x], [-3, 3]])
                line_h = np.array([[-3, 3], [y, y]])
                
                # 원본 격자 (옅게)
                ax.plot(line_v[0], line_v[1], 'k-', alpha=0.2, linewidth=0.5)
                ax.plot(line_h[0], line_h[1], 'k-', alpha=0.2, linewidth=0.5)
                
                # 변환된 격자
                if abs(np.linalg.det(transform)) > 1e-10:  # 비특이행렬인 경우
                    transformed_v = transform @ line_v
                    transformed_h = transform @ line_h
                    ax.plot(transformed_v[0], transformed_v[1], 'gray', alpha=0.4, linewidth=0.5)
                    ax.plot(transformed_h[0], transformed_h[1], 'gray', alpha=0.4, linewidth=0.5)
        
        # 도형들 변환 및 그리기
        for j, (shape, color, shape_name) in enumerate(zip(shapes, colors, shape_names)):
            # 원본 도형
            ax.plot(shape[0], shape[1], color=color, alpha=0.5, linewidth=2, 
                   label=f'Original {shape_name}')
            
            # 변환된 도형
            transformed_shape = transform @ shape
            ax.plot(transformed_shape[0], transformed_shape[1], color=color, 
                   linewidth=2, linestyle='--', label=f'Transformed {shape_name}')
        
        # 축과 원점 표시
        ax.axhline(y=0, color='k', linewidth=0.8)
        ax.axvline(x=0, color='k', linewidth=0.8)
        ax.plot(0, 0, 'ko', markersize=6)
        
        # 변환 정보
        det = np.linalg.det(transform)
        ax.text(0.05, 0.95, f'det = {det:.3f}', transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
        
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'{name}\n{transform}', fontsize=10)
        
        if i == 0:  # 범례는 첫 번째 그래프에만
            ax.legend(fontsize=8, loc='upper right')
    
    plt.tight_layout()
    plt.show()

def demonstrate_3d_transformations():
    """3D 변환 시연"""
    print("\n=== 3D 변환 ===\n")
    
    # 3D 테스트 점
    cube_vertices = np.array([
        [0, 1, 1, 0, 0, 1, 1, 0],  # x 좌표
        [0, 0, 1, 1, 0, 0, 1, 1],  # y 좌표
        [0, 0, 0, 0, 1, 1, 1, 1]   # z 좌표
    ])
    
    print(f"3D 정육면체 꼭짓점:\n{cube_vertices}")
    
    # 3D 변환들
    transforms_3d = {
        'x축 회전 (45°)': Transform3D.rotation_x(np.pi/4),
        'y축 회전 (30°)': Transform3D.rotation_y(np.pi/6),
        'z축 회전 (60°)': Transform3D.rotation_z(np.pi/3),
        '오일러 회전 (30°, 45°, 60°)': Transform3D.euler_rotation(np.pi/6, np.pi/4, np.pi/3)
    }
    
    for name, transform in transforms_3d.items():
        transformed = transform @ cube_vertices
        det = np.linalg.det(transform)
        
        print(f"\n{name}:")
        print(f"변환 행렬:\n{transform}")
        print(f"determinant: {det:.6f}")
        print(f"직교성 확인: {np.allclose(transform @ transform.T, np.eye(3))}")
        
        # 첫 번째 점의 변환 예시
        original_point = cube_vertices[:, 0]
        transformed_point = transformed[:, 0]
        print(f"점 {original_point} → {transformed_point}")

def visualize_3d_transformations():
    """3D 변환 시각화"""
    print("\n=== 3D 변환 시각화 ===")
    
    # 3D 정육면체 정의
    vertices = np.array([
        [0, 1, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 0, 0, 1, 1],
        [0, 0, 0, 0, 1, 1, 1, 1]
    ])
    
    # 정육면체의 모서리 정의
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # 아래면
        [4, 5], [5, 6], [6, 7], [7, 4],  # 위면
        [0, 4], [1, 5], [2, 6], [3, 7]   # 수직 모서리
    ]
    
    # 변환들
    transforms = {
        '원본': np.eye(3),
        'X축 회전': Transform3D.rotation_x(np.pi/4),
        'Y축 회전': Transform3D.rotation_y(np.pi/6),
        'XYZ 복합 회전': (Transform3D.rotation_z(np.pi/6) @ 
                        Transform3D.rotation_y(np.pi/4) @ 
                        Transform3D.rotation_x(np.pi/6))
    }
    
    # 3D 플롯
    fig = plt.figure(figsize=(20, 5))
    
    for i, (name, transform) in enumerate(transforms.items()):
        ax = fig.add_subplot(1, 4, i+1, projection='3d')
        
        # 변환 적용
        transformed_vertices = transform @ vertices
        
        # 정육면체 그리기
        for edge in edges:
            start, end = edge
            ax.plot([transformed_vertices[0, start], transformed_vertices[0, end]],
                   [transformed_vertices[1, start], transformed_vertices[1, end]],
                   [transformed_vertices[2, start], transformed_vertices[2, end]], 
                   'b-', linewidth=2)
        
        # 꼭짓점 표시
        ax.scatter(transformed_vertices[0], transformed_vertices[1], transformed_vertices[2], 
                  c='red', s=50)
        
        # 좌표축
        ax.plot([0, 1], [0, 0], [0, 0], 'r-', linewidth=3, alpha=0.7, label='X')
        ax.plot([0, 0], [0, 1], [0, 0], 'g-', linewidth=3, alpha=0.7, label='Y')  
        ax.plot([0, 0], [0, 0], [0, 1], 'b-', linewidth=3, alpha=0.7, label='Z')
        
        # 변환된 좌표축
        if name != '원본':
            axis_x = transform @ np.array([1, 0, 0])
            axis_y = transform @ np.array([0, 1, 0])
            axis_z = transform @ np.array([0, 0, 1])
            
            ax.plot([0, axis_x[0]], [0, axis_x[1]], [0, axis_x[2]], 
                   'r--', linewidth=2, alpha=0.7, label='X\'')
            ax.plot([0, axis_y[0]], [0, axis_y[1]], [0, axis_y[2]], 
                   'g--', linewidth=2, alpha=0.7, label='Y\'')
            ax.plot([0, axis_z[0]], [0, axis_z[1]], [0, axis_z[2]], 
                   'b--', linewidth=2, alpha=0.7, label='Z\'')
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'{name}')
        ax.legend()
        
        # 같은 스케일로 설정
        ax.set_xlim([-1.5, 1.5])
        ax.set_ylim([-1.5, 1.5])
        ax.set_zlim([-1.5, 1.5])
    
    plt.tight_layout()
    plt.show()

def demonstrate_homogeneous_coordinates():
    """동차좌표 시연"""
    print("\n=== 동차좌표 변환 ===\n")
    
    # 2D 점들
    points = np.array([[1, 0], [0, 1], [1, 1], [-1, 1]])
    print(f"원본 2D 점들:\n{points}")
    
    # 동차좌표로 변환
    homo_points = HomogeneousCoordinates.to_homogeneous_2d(points)
    print(f"\n동차좌표:\n{homo_points}")
    
    # 아핀변환 (회전 + 스케일링 + 평행이동)
    affine_matrix = HomogeneousCoordinates.affine_transform_2d(
        rotation_angle=np.pi/6,  # 30도 회전
        scale=(1.5, 0.8),        # 스케일링
        translation=(2, 1)        # 평행이동
    )
    
    print(f"\n아핀변환 행렬 (3x3):\n{affine_matrix}")
    
    # 변환 적용
    transformed_homo = affine_matrix @ homo_points.T
    transformed_points = HomogeneousCoordinates.from_homogeneous_2d(transformed_homo.T)
    
    print(f"\n변환된 점들:\n{transformed_points}")
    
    # 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 원본
    ax1.scatter(points[:, 0], points[:, 1], c='blue', s=100, label='Original points')
    for i, point in enumerate(points):
        ax1.annotate(f'P{i+1}({point[0]:.1f}, {point[1]:.1f})', 
                    (point[0], point[1]), xytext=(5, 5), 
                    textcoords='offset points')
    
    ax1.set_xlim(-3, 3)
    ax1.set_ylim(-3, 3)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')
    ax1.set_title('Original Points')
    ax1.legend()
    
    # 변환됨
    ax2.scatter(points[:, 0], points[:, 1], c='blue', s=100, alpha=0.5, label='Original')
    ax2.scatter(transformed_points[:, 0], transformed_points[:, 1], 
               c='red', s=100, label='Transformed')
    
    # 화살표로 변환 표시
    for i in range(len(points)):
        ax2.annotate('', xy=transformed_points[i], xytext=points[i],
                    arrowprops=dict(arrowstyle='->', color='green', alpha=0.7))
    
    for i, point in enumerate(transformed_points):
        ax2.annotate(f'P{i+1}\'({point[0]:.1f}, {point[1]:.1f})', 
                    (point[0], point[1]), xytext=(5, 5), 
                    textcoords='offset points')
    
    ax2.set_xlim(-1, 4)
    ax2.set_ylim(-2, 3)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')
    ax2.set_title('Affine Transformation\n(Rotation + Scale + Translation)')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

def analyze_invariants():
    """변환 불변량 분석"""
    print("\n=== 변환 불변량 분석 ===\n")
    
    # 테스트 벡터들
    v1 = np.array([3, 4])
    v2 = np.array([1, 2])
    
    print(f"벡터 1: {v1}")
    print(f"벡터 2: {v2}")
    print(f"원본 거리: {np.linalg.norm(v1 - v2):.3f}")
    print(f"원본 각도: {np.degrees(np.arccos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))):.1f}°")
    print(f"원본 면적 (외적): {abs(v1[0]*v2[1] - v1[1]*v2[0]):.3f}")
    
    # 다양한 변환들
    transforms = {
        '회전 (30°)': LinearTransformations.rotation_matrix(np.pi/6),
        '반사 (x축)': LinearTransformations.reflection_matrix('x'),
        '균등 스케일링 (2×)': LinearTransformations.scaling_matrix(2),
        '비균등 스케일링': LinearTransformations.scaling_matrix(2, 0.5),
        '전단': LinearTransformations.shear_matrix(shear_x=1)
    }
    
    print("\n" + "="*80)
    print(f"{'변환':<15} {'거리비':<10} {'각도보존':<10} {'면적비':<10} {'특성'}")
    print("="*80)
    
    for name, T in transforms.items():
        # 변환 적용
        v1_t = T @ v1
        v2_t = T @ v2
        
        # 불변량 계산
        distance_ratio = np.linalg.norm(v1_t - v2_t) / np.linalg.norm(v1 - v2)
        
        # 각도 보존 확인
        cos_original = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_transformed = np.dot(v1_t, v2_t) / (np.linalg.norm(v1_t) * np.linalg.norm(v2_t))
        angle_preserved = abs(cos_original - cos_transformed) < 1e-10
        
        # 면적 변화
        area_ratio = abs(np.linalg.det(T))
        
        # 특성 분석
        characteristics = []
        if abs(distance_ratio - 1) < 1e-10:
            characteristics.append("등거리")
        if angle_preserved:
            characteristics.append("등각")
        if abs(area_ratio - 1) < 1e-10:
            characteristics.append("면적보존")
        
        char_str = ", ".join(characteristics) if characteristics else "일반"
        
        print(f"{name:<15} {distance_ratio:<10.3f} {str(angle_preserved):<10} {area_ratio:<10.3f} {char_str}")

def ml_applications():
    """머신러닝 응용 예제"""
    print("\n=== 머신러닝에서의 선형변환 ===\n")
    
    # 1. 데이터 정규화
    print("1. 데이터 정규화 변환")
    
    # 가상 데이터
    np.random.seed(42)
    data = np.random.randn(100, 2) * [5, 10] + [20, 100]
    
    print(f"원본 데이터 평균: {np.mean(data, axis=0)}")
    print(f"원본 데이터 표준편차: {np.std(data, axis=0)}")
    
    # 표준화 변환
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    standardized_data = (data - mean) / std
    
    print(f"표준화된 데이터 평균: {np.mean(standardized_data, axis=0)}")
    print(f"표준화된 데이터 표준편차: {np.std(standardized_data, axis=0)}")
    
    # 2. 주성분분석 (간단한 예제)
    print(f"\n2. 주성분분석 (PCA) 예고")
    
    # 공분산 행렬
    cov_matrix = np.cov(standardized_data.T)
    print(f"공분산 행렬:\n{cov_matrix}")
    
    # 고유값, 고유벡터 (Day 3에서 자세히)
    eigenvals, eigenvecs = np.linalg.eig(cov_matrix)
    print(f"고유값: {eigenvals}")
    print(f"고유벡터:\n{eigenvecs}")
    
    # 주성분 방향으로 데이터 변환
    pca_transformed = standardized_data @ eigenvecs
    
    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 원본 데이터
    axes[0].scatter(data[:, 0], data[:, 1], alpha=0.7)
    axes[0].set_title('Original Data')
    axes[0].set_xlabel('Feature 1')
    axes[0].set_ylabel('Feature 2')
    axes[0].grid(True, alpha=0.3)
    
    # 표준화된 데이터
    axes[1].scatter(standardized_data[:, 0], standardized_data[:, 1], alpha=0.7, color='orange')
    axes[1].set_title('Standardized Data')
    axes[1].set_xlabel('Standardized Feature 1')
    axes[1].set_ylabel('Standardized Feature 2')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_aspect('equal')
    
    # 주성분 방향 표시
    for i, (val, vec) in enumerate(zip(eigenvals, eigenvecs.T)):
        axes[1].arrow(0, 0, vec[0]*np.sqrt(val)*2, vec[1]*np.sqrt(val)*2, 
                     head_width=0.1, head_length=0.1, fc=f'C{i+2}', ec=f'C{i+2}',
                     label=f'PC{i+1} (λ={val:.2f})')
    axes[1].legend()
    
    # PCA 변환된 데이터
    axes[2].scatter(pca_transformed[:, 0], pca_transformed[:, 1], alpha=0.7, color='green')
    axes[2].set_title('PCA Transformed Data')
    axes[2].set_xlabel('First Principal Component')
    axes[2].set_ylabel('Second Principal Component')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_aspect('equal')
    
    plt.tight_layout()
    plt.show()
    
    # 3. 이미지 변환 시뮬레이션
    print(f"\n3. 이미지 변환 시뮬레이션")
    
    # 간단한 패턴 생성
    x = np.linspace(-2, 2, 20)
    y = np.linspace(-2, 2, 20)
    X, Y = np.meshgrid(x, y)
    pattern = np.exp(-(X**2 + Y**2))
    
    # 좌표를 벡터로 변환
    coords = np.column_stack([X.ravel(), Y.ravel()])
    
    # 회전 변환
    rotation_45 = LinearTransformations.rotation_matrix(np.pi/4)
    rotated_coords = coords @ rotation_45.T
    
    # 변환된 좌표를 다시 격자로
    X_rot = rotated_coords[:, 0].reshape(X.shape)
    Y_rot = rotated_coords[:, 1].reshape(Y.shape)
    
    # 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # 원본
    im1 = ax1.contourf(X, Y, pattern, levels=20, cmap='viridis')
    ax1.set_title('Original Pattern')
    ax1.set_aspect('equal')
    plt.colorbar(im1, ax=ax1)
    
    # 회전된 좌표계에서의 패턴
    im2 = ax2.contourf(X_rot, Y_rot, pattern, levels=20, cmap='viridis')
    ax2.set_title('45° Rotated Coordinate System')
    ax2.set_aspect('equal')
    plt.colorbar(im2, ax=ax2)
    
    plt.tight_layout()
    plt.show()

def performance_analysis():
    """변환 성능 분석"""
    print("\n=== 성능 분석 ===\n")
    
    import time
    
    # 다양한 크기의 데이터에서 변환 성능 측정
    sizes = [100, 1000, 5000, 10000]
    
    print("행렬-벡터 곱셈 성능 (시간 단위: 초):")
    print(f"{'크기':<8} {'NumPy @':<12} {'np.dot':<12} {'수동구현':<12}")
    print("-" * 50)
    
    for n in sizes:
        # 랜덤 행렬과 벡터
        A = np.random.randn(n, n)
        x = np.random.randn(n)
        
        # NumPy @ 연산자
        start = time.time()
        result1 = A @ x
        time_at = time.time() - start
        
        # np.dot
        start = time.time()
        result2 = np.dot(A, x)
        time_dot = time.time() - start
        
        # 수동 구현 (작은 크기만)
        if n <= 1000:
            def manual_matvec(A, x):
                return np.array([np.sum(A[i] * x) for i in range(A.shape[0])])
            
            start = time.time()
            result3 = manual_matvec(A, x)
            time_manual = time.time() - start
        else:
            time_manual = float('inf')
        
        print(f"{n:<8} {time_at:<12.6f} {time_dot:<12.6f} {time_manual:<12.6f}")
    
    # 메모리 효율성
    print(f"\n메모리 사용량 분석:")
    n = 1000
    A = np.random.randn(n, n)
    
    print(f"{n}x{n} 행렬 메모리: {A.nbytes / 1024:.1f} KB")
    print(f"float64 vs float32 비교:")
    A32 = A.astype(np.float32)
    print(f"float64: {A.nbytes / 1024:.1f} KB")
    print(f"float32: {A32.nbytes / 1024:.1f} KB (절약: {(1 - A32.nbytes/A.nbytes)*100:.1f}%)")

def main():
    """메인 실행 함수"""
    print("🔄 Day 2: 선형변환 완전 실습")
    print("=" * 70)
    
    # 기본 변환 시연
    demonstrate_basic_transformations()
    
    # 변환 성질 분석
    analyze_transformation_properties()
    
    # 변환 합성
    demonstrate_transformation_composition()
    
    # 2D 시각화
    visualize_2d_transformations()
    
    # 3D 변환
    demonstrate_3d_transformations()
    visualize_3d_transformations()
    
    # 동차좌표
    demonstrate_homogeneous_coordinates()
    
    # 불변량 분석
    analyze_invariants()
    
    # ML 응용
    ml_applications()
    
    # 성능 분석
    performance_analysis()
    
    print("\n" + "=" * 70)
    print("🎯 Day 2 실습 완료!")
    print("\n주요 학습 내용:")
    print("1. 기본 선형변환 (회전, 반사, 스케일링, 전단)")
    print("2. 변환의 합성과 비가환성")
    print("3. 3D 변환과 오일러 각")
    print("4. 동차좌표와 아핀변환")
    print("5. 변환 불변량과 기하학적 성질")
    print("6. 머신러닝에서의 응용")
    
    print("\n💡 핵심 인사이트:")
    print("- 선형변환 = 행렬곱으로 표현 가능한 기하학적 변환")
    print("- 행렬의 determinant = 면적/부피 변화율")
    print("- 직교행렬 = 거리와 각도를 보존하는 강체변환")
    print("- 변환의 합성 = 행렬곱 (순서 중요!)")
    print("- 동차좌표 = 평행이동을 포함한 통합적 변환 표현")
    print("- 고유벡터 = 변환에서 방향이 보존되는 특별한 방향")

if __name__ == "__main__":
    main()