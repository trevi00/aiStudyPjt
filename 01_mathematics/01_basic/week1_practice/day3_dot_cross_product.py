# Day 3: 내적과 외적
# 날짜: 2025-01-17
# 목표: 내적과 외적의 개념을 이해하고 벡터 간의 관계를 분석하기

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from vector_utils import plot_vectors_2d, vector_info

print("=== Day 3: 내적과 외적 실습 ===")

# 1. 내적(Dot Product) 기초
print("\n1. 내적(Dot Product) 기초")

v1 = np.array([3, 4])
v2 = np.array([2, 1])

print(f"v1 = {v1}")
print(f"v2 = {v2}")

# 내적 계산 (여러 방법)
dot_numpy = np.dot(v1, v2)
dot_manual = v1[0]*v2[0] + v1[1]*v2[1]
dot_at = v1 @ v2  # @ 연산자 사용

print(f"\n내적 계산:")
print(f"np.dot(v1, v2) = {dot_numpy}")
print(f"수동 계산: {dot_manual}")
print(f"@ 연산자: {dot_at}")

# 내적의 기하학적 의미
magnitude_v1 = np.linalg.norm(v1)
magnitude_v2 = np.linalg.norm(v2)
cos_theta = dot_numpy / (magnitude_v1 * magnitude_v2)
theta_rad = np.arccos(cos_theta)
theta_deg = np.degrees(theta_rad)

print(f"\n기하학적 의미:")
print(f"|v1| = {magnitude_v1:.3f}")
print(f"|v2| = {magnitude_v2:.3f}")
print(f"cos(θ) = {cos_theta:.3f}")
print(f"θ = {theta_deg:.2f}도 ({theta_rad:.3f} 라디안)")

# 내적 시각화
fig, ax = plot_vectors_2d([v1, v2], 
                         labels=['v1', 'v2'],
                         colors=['red', 'blue'],
                         title=f'내적 = {dot_numpy}, 각도 = {theta_deg:.1f}°')

# 각도 표시를 위한 호 그리기
theta_range = np.linspace(0, theta_rad, 100)
arc_radius = 1
arc_x = arc_radius * np.cos(theta_range)
arc_y = arc_radius * np.sin(theta_range)
ax.plot(arc_x, arc_y, 'g--', linewidth=1, alpha=0.7)
ax.text(0.5, 0.3, f'{theta_deg:.1f}°', fontsize=10, color='green')

plt.show()

# 2. 내적의 의미와 응용
print("\n2. 내적의 의미와 응용")

# 내적의 부호에 따른 의미
test_vectors = [
    (np.array([1, 1]), np.array([1, 1])),     # 예각
    (np.array([1, 0]), np.array([0, 1])),     # 직각
    (np.array([1, 1]), np.array([-1, -1])),   # 둔각
    (np.array([1, 0]), np.array([-1, 0]))     # 180도
]

test_labels = ["예각 (0° < θ < 90°)", "직각 (θ = 90°)", "둔각 (90° < θ < 180°)", "180도 (θ = 180°)"]

for i, ((v_a, v_b), label) in enumerate(zip(test_vectors, test_labels)):
    dot_product = np.dot(v_a, v_b)
    angle = np.degrees(np.arccos(dot_product / (np.linalg.norm(v_a) * np.linalg.norm(v_b))))
    
    print(f"{label}:")
    print(f"  벡터: {v_a}, {v_b}")
    print(f"  내적: {dot_product}")
    print(f"  각도: {angle:.1f}°")
    print()

# 3. 직교성(Orthogonality) 확인
print("3. 직교성(Orthogonality) 확인")

# 직교 벡터들
ortho_v1 = np.array([3, 4])
ortho_v2 = np.array([-4, 3])  # v1에 수직인 벡터

print(f"v1 = {ortho_v1}")
print(f"v2 = {ortho_v2} (v1에 수직)")
print(f"내적: {np.dot(ortho_v1, ortho_v2)}")

# 직교 벡터 시각화
fig, ax = plot_vectors_2d([ortho_v1, ortho_v2],
                         labels=['v1', 'v2 (수직)'],
                         colors=['red', 'blue'],
                         title='직교 벡터 (내적 = 0)')

# 직각 표시
ax.plot([0, 0.5, 0.5, 0], [0, 0, 0.5, 0.5], 'g-', linewidth=1)
plt.show()

# 4. 벡터의 투영(Projection)
print("\n4. 벡터의 투영(Projection)")

# 벡터 a를 벡터 b에 투영
a = np.array([4, 3])
b = np.array([5, 0])  # x축 방향 벡터

# 투영 계산
projection_scalar = np.dot(a, b) / np.dot(b, b)
projection_vector = projection_scalar * b

print(f"벡터 a = {a}")
print(f"벡터 b = {b}")
print(f"a를 b에 투영한 스칼라: {projection_scalar}")
print(f"a를 b에 투영한 벡터: {projection_vector}")

# 투영 시각화
fig, ax = plt.subplots(figsize=(10, 6))

# 원래 벡터들
ax.arrow(0, 0, a[0], a[1], head_width=0.2, head_length=0.3, 
         fc='red', ec='red', linewidth=2, label='벡터 a')
ax.arrow(0, 0, b[0], b[1], head_width=0.2, head_length=0.3, 
         fc='blue', ec='blue', linewidth=2, label='벡터 b')

# 투영 벡터
ax.arrow(0, 0, projection_vector[0], projection_vector[1], 
         head_width=0.2, head_length=0.3, 
         fc='green', ec='green', linewidth=2, label='투영')

# 투영선 (수직선)
ax.plot([a[0], projection_vector[0]], [a[1], projection_vector[1]], 
        'g--', linewidth=1, alpha=0.7, label='수직선')

ax.set_xlim(-1, 6)
ax.set_ylim(-1, 4)
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')
ax.legend()
ax.set_title('벡터 투영')
plt.show()

# 5. 외적(Cross Product) - 3D 벡터
print("\n5. 외적(Cross Product) - 3D 벡터")

# 3D 벡터들
v3d_1 = np.array([1, 2, 3])
v3d_2 = np.array([4, 5, 6])

print(f"3D 벡터 1: {v3d_1}")
print(f"3D 벡터 2: {v3d_2}")

# 외적 계산
cross_product = np.cross(v3d_1, v3d_2)
print(f"외적: {cross_product}")

# 외적의 크기 (평행사변형의 넓이)
cross_magnitude = np.linalg.norm(cross_product)
print(f"외적의 크기 (평행사변형 넓이): {cross_magnitude:.3f}")

# 수동으로 외적 계산
cross_manual = np.array([
    v3d_1[1]*v3d_2[2] - v3d_1[2]*v3d_2[1],  # i 성분
    v3d_1[2]*v3d_2[0] - v3d_1[0]*v3d_2[2],  # j 성분
    v3d_1[0]*v3d_2[1] - v3d_1[1]*v3d_2[0]   # k 성분
])
print(f"수동 계산 외적: {cross_manual}")

# 3D 외적 시각화
fig = plt.figure(figsize=(12, 5))

# 첫 번째 서브플롯: 원래 벡터들
ax1 = fig.add_subplot(121, projection='3d')
ax1.quiver(0, 0, 0, v3d_1[0], v3d_1[1], v3d_1[2], 
           color='red', arrow_length_ratio=0.1, linewidth=3, label='벡터 1')
ax1.quiver(0, 0, 0, v3d_2[0], v3d_2[1], v3d_2[2], 
           color='blue', arrow_length_ratio=0.1, linewidth=3, label='벡터 2')

ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Z')
ax1.set_title('원래 벡터들')
ax1.legend()

# 두 번째 서브플롯: 외적 결과
ax2 = fig.add_subplot(122, projection='3d')
ax2.quiver(0, 0, 0, v3d_1[0], v3d_1[1], v3d_1[2], 
           color='red', arrow_length_ratio=0.1, linewidth=2, alpha=0.5, label='벡터 1')
ax2.quiver(0, 0, 0, v3d_2[0], v3d_2[1], v3d_2[2], 
           color='blue', arrow_length_ratio=0.1, linewidth=2, alpha=0.5, label='벡터 2')
ax2.quiver(0, 0, 0, cross_product[0], cross_product[1], cross_product[2], 
           color='green', arrow_length_ratio=0.1, linewidth=3, label='외적')

ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_zlabel('Z')
ax2.set_title('외적 결과 (두 벡터에 수직)')
ax2.legend()

plt.tight_layout()
plt.show()

# 6. 외적의 성질 확인
print("\n6. 외적의 성질 확인")

# 외적은 두 벡터에 모두 수직
dot_with_v1 = np.dot(cross_product, v3d_1)
dot_with_v2 = np.dot(cross_product, v3d_2)

print(f"외적 · 벡터1 = {dot_with_v1} (0에 가까우면 수직)")
print(f"외적 · 벡터2 = {dot_with_v2} (0에 가까우면 수직)")

# 반교환법칙: a × b = -(b × a)
cross_reverse = np.cross(v3d_2, v3d_1)
print(f"v1 × v2 = {cross_product}")
print(f"v2 × v1 = {cross_reverse}")
print(f"반교환법칙 확인: {np.allclose(cross_product, -cross_reverse)}")

# 7. 2D에서의 외적 (스칼라)
print("\n7. 2D에서의 외적 (스칼라 - 부호 있는 넓이)")

v2d_1 = np.array([3, 2])
v2d_2 = np.array([1, 4])

# 2D 외적 (det([[a1, a2], [b1, b2]]) = a1*b2 - a2*b1)
cross_2d = v2d_1[0]*v2d_2[1] - v2d_1[1]*v2d_2[0]
print(f"2D 벡터 1: {v2d_1}")
print(f"2D 벡터 2: {v2d_2}")
print(f"2D 외적 (스칼라): {cross_2d}")
print(f"평행사변형의 넓이: {abs(cross_2d)}")

# 2D 외적 시각화 (평행사변형)
fig, ax = plot_vectors_2d([v2d_1, v2d_2],
                         labels=['v1', 'v2'],
                         colors=['red', 'blue'],
                         title=f'2D 외적 = {cross_2d} (평행사변형 넓이 = {abs(cross_2d)})')

# 평행사변형 그리기
parallelogram_x = [0, v2d_1[0], v2d_1[0]+v2d_2[0], v2d_2[0], 0]
parallelogram_y = [0, v2d_1[1], v2d_1[1]+v2d_2[1], v2d_2[1], 0]
ax.plot(parallelogram_x, parallelogram_y, 'g--', alpha=0.7, linewidth=1)
ax.fill(parallelogram_x, parallelogram_y, alpha=0.2, color='yellow')

plt.show()

# 8. 실제 응용: 회전 방향 판단
print("\n8. 실제 응용: 회전 방향 판단")

def rotation_direction(v1, v2):
    """두 벡터의 회전 방향을 판단하는 함수"""
    cross = v1[0]*v2[1] - v1[1]*v2[0]
    if cross > 0:
        return "반시계방향"
    elif cross < 0:
        return "시계방향"
    else:
        return "평행"

# 여러 벡터 쌍의 회전 방향 확인
test_pairs = [
    (np.array([1, 0]), np.array([0, 1])),    # 90도 반시계
    (np.array([1, 0]), np.array([0, -1])),   # 90도 시계
    (np.array([1, 1]), np.array([2, 2])),    # 평행
    (np.array([1, 0]), np.array([-1, 1]))    # 135도 반시계
]

for i, (v_a, v_b) in enumerate(test_pairs):
    direction = rotation_direction(v_a, v_b)
    cross_val = v_a[0]*v_b[1] - v_a[1]*v_b[0]
    print(f"벡터 쌍 {i+1}: {v_a} → {v_b}")
    print(f"외적값: {cross_val}, 방향: {direction}")
    print()

# 9. 내적과 외적을 이용한 벡터 분석 함수
print("9. 벡터 분석 종합 함수")

def analyze_vectors(v1, v2, names=("v1", "v2")):
    """두 벡터를 종합 분석하는 함수"""
    print(f"\n=== {names[0]}와 {names[1]} 벡터 분석 ===")
    
    # 기본 정보
    print(f"{names[0]} = {v1}")
    print(f"{names[1]} = {v2}")
    
    # 크기
    mag1, mag2 = np.linalg.norm(v1), np.linalg.norm(v2)
    print(f"|{names[0]}| = {mag1:.3f}")
    print(f"|{names[1]}| = {mag2:.3f}")
    
    # 내적과 각도
    dot_prod = np.dot(v1, v2)
    if mag1 > 0 and mag2 > 0:
        angle = np.degrees(np.arccos(dot_prod / (mag1 * mag2)))
        print(f"내적 = {dot_prod:.3f}")
        print(f"각도 = {angle:.1f}°")
        
        # 관계 분석
        if abs(dot_prod) < 1e-10:
            relationship = "직교 (수직)"
        elif angle < 90:
            relationship = "예각"
        elif angle == 90:
            relationship = "직각"
        else:
            relationship = "둔각"
        print(f"관계: {relationship}")
    
    # 2D 외적 (면적)
    if len(v1) == 2 and len(v2) == 2:
        cross_2d = v1[0]*v2[1] - v1[1]*v2[0]
        print(f"2D 외적 = {cross_2d:.3f}")
        print(f"평행사변형 넓이 = {abs(cross_2d):.3f}")
        print(f"회전 방향: {rotation_direction(v1, v2)}")

# 벡터 분석 예시
example_vectors = [
    (np.array([3, 4]), np.array([4, -3])),    # 수직
    (np.array([1, 1]), np.array([2, 3])),     # 예각
    (np.array([1, 0]), np.array([-1, 2]))     # 둔각
]

for v_a, v_b in example_vectors:
    analyze_vectors(v_a, v_b)

print("\n=== Day 3 실습 완료! ===")
print("중요한 개념들:")
print("1. 내적 = |a||b|cos(θ) - 벡터 간의 각도와 관련")
print("2. 내적 = 0 이면 두 벡터는 수직(직교)")
print("3. 외적은 두 벡터에 모두 수직인 벡터")
print("4. 2D 외적은 평행사변형의 부호 있는 넓이")
print("5. 내적은 투영과 관련, 외적은 회전과 관련")

print("\n내일은 행렬의 기초를 배워보겠습니다!")

# 과제
print("\n=== 과제 ===")
print("1. 벡터 [1, 2]와 [3, -1]의 내적을 계산하고 각도를 구하세요")
print("2. 서로 수직인 두 벡터를 하나 만들어보세요")
print("3. 3D 벡터 [1, 0, 0]과 [0, 1, 0]의 외적을 계산해보세요")