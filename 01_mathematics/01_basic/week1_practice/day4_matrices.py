# Day 4: 행렬 기초
# 날짜: 2025-01-17
# 목표: 행렬의 기본 개념과 종류를 이해하고 선형변환을 시각화하기

import numpy as np
import matplotlib.pyplot as plt
from vector_utils import plot_vectors_2d

print("=== Day 4: 행렬 기초 실습 ===")

# 1. 행렬 생성과 기본 정보
print("\n1. 행렬 생성과 기본 정보")

# 다양한 방법으로 행렬 생성
A = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

B = np.array([[2, 0],
              [1, 3]])

print("행렬 A:")
print(A)
print(f"A의 크기(shape): {A.shape}")
print(f"A의 차원(ndim): {A.ndim}")
print(f"A의 전체 원소 개수: {A.size}")

print("\n행렬 B:")
print(B)
print(f"B의 크기: {B.shape}")

# 행렬 원소 접근
print(f"\nA[0,0] = {A[0,0]}")
print(f"A의 첫 번째 행: {A[0,:]}")
print(f"A의 첫 번째 열: {A[:,0]}")
print(f"A의 대각선 원소: {np.diag(A)}")

# 2. 특수 행렬들
print("\n2. 특수 행렬들")

# 영행렬
zeros_matrix = np.zeros((3, 3))
print("3×3 영행렬:")
print(zeros_matrix)

# 일행렬
ones_matrix = np.ones((2, 4))
print("\n2×4 일행렬:")
print(ones_matrix)

# 단위행렬
identity_3 = np.eye(3)
print("\n3×3 단위행렬:")
print(identity_3)

# 대각행렬
diagonal_values = [2, 3, 5]
diagonal_matrix = np.diag(diagonal_values)
print(f"\n대각행렬 (대각선: {diagonal_values}):")
print(diagonal_matrix)

# 랜덤 행렬
np.random.seed(42)  # 재현 가능한 결과를 위해
random_matrix = np.random.randint(0, 10, (3, 3))
print("\n3×3 랜덤 행렬 (0-9):")
print(random_matrix)

# 상삼각행렬과 하삼각행렬
upper_triangular = np.triu(A)  # Upper triangular
lower_triangular = np.tril(A)  # Lower triangular

print("\nA의 상삼각행렬:")
print(upper_triangular)
print("\nA의 하삼각행렬:")
print(lower_triangular)

# 3. 행렬의 기본 연산
print("\n3. 행렬의 기본 연산")

# 같은 크기 행렬 생성
C = np.array([[1, 2],
              [3, 4]])
D = np.array([[5, 6],
              [7, 8]])

print("행렬 C:")
print(C)
print("\n행렬 D:")
print(D)

# 덧셈과 뺄셈
addition = C + D
subtraction = C - D

print("\nC + D:")
print(addition)
print("\nC - D:")
print(subtraction)

# 스칼라 곱
scalar = 3
scalar_mult = scalar * C

print(f"\n{scalar} × C:")
print(scalar_mult)

# 전치행렬
C_transpose = C.T
print("\nC의 전치행렬 (C^T):")
print(C_transpose)

# 원소별 곱셈 (Hadamard product)
hadamard = C * D
print("\nC와 D의 원소별 곱셈 (C ∘ D):")
print(hadamard)

# 4. 대칭행렬 확인
print("\n4. 대칭행렬 확인")

# 대칭행렬 생성
symmetric = np.array([[1, 2, 3],
                      [2, 4, 5],
                      [3, 5, 6]])

print("대칭행렬 후보:")
print(symmetric)
print("전치행렬:")
print(symmetric.T)

# 대칭성 확인
is_symmetric = np.array_equal(symmetric, symmetric.T)
print(f"대칭행렬인가? {is_symmetric}")

# 일반 행렬을 대칭행렬로 만들기
any_matrix = np.random.rand(3, 3)
symmetric_from_any = (any_matrix + any_matrix.T) / 2
print("\n임의의 행렬을 대칭행렬로 변환:")
print("변환 후:")
print(symmetric_from_any)
print(f"대칭성 확인: {np.allclose(symmetric_from_any, symmetric_from_any.T)}")

# 5. 행렬-벡터 곱셈
print("\n5. 행렬-벡터 곱셈")

# 2×2 행렬과 2×1 벡터
matrix_2x2 = np.array([[2, 1],
                       [1, 3]])
vector_2x1 = np.array([4, 2])

print("행렬 (2×2):")
print(matrix_2x2)
print(f"\n벡터 (2×1): {vector_2x1}")

# 행렬-벡터 곱
result_vector = matrix_2x2 @ vector_2x1
print(f"\n행렬 × 벡터 = {result_vector}")

# 수동으로 계산해보기
manual_calc = np.array([
    matrix_2x2[0,0]*vector_2x1[0] + matrix_2x2[0,1]*vector_2x1[1],
    matrix_2x2[1,0]*vector_2x1[0] + matrix_2x2[1,1]*vector_2x1[1]
])
print(f"수동 계산 결과: {manual_calc}")

# 6. 선형변환 시각화
print("\n6. 선형변환 시각화")

def plot_transformation(matrix, title="선형변환"):
    """선형변환을 시각화하는 함수"""
    
    # 단위 벡터들
    unit_vectors = np.array([[1, 0], [0, 1]])
    
    # 변환 후 벡터들
    transformed = (matrix @ unit_vectors.T).T
    
    # 격자점들 (더 많은 벡터로 변환 효과 확인)
    grid_points = []
    transformed_points = []
    
    for i in range(-2, 3):
        for j in range(-2, 3):
            if i != 0 or j != 0:  # 원점 제외
                point = np.array([i, j])
                grid_points.append(point)
                transformed_points.append(matrix @ point)
    
    # 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # 원래 공간
    ax1.set_title("원래 공간")
    ax1.scatter([p[0] for p in grid_points], [p[1] for p in grid_points], 
                alpha=0.6, color='blue')
    ax1.arrow(0, 0, 1, 0, head_width=0.1, head_length=0.1, fc='red', ec='red', label='e₁')
    ax1.arrow(0, 0, 0, 1, head_width=0.1, head_length=0.1, fc='green', ec='green', label='e₂')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(-3, 3)
    ax1.set_ylim(-3, 3)
    ax1.set_aspect('equal')
    ax1.legend()
    
    # 변환된 공간
    ax2.set_title(f"{title}")
    ax2.scatter([p[0] for p in transformed_points], [p[1] for p in transformed_points], 
                alpha=0.6, color='blue')
    ax2.arrow(0, 0, transformed[0,0], transformed[0,1], 
              head_width=0.1, head_length=0.1, fc='red', ec='red', label="T(e₁)")
    ax2.arrow(0, 0, transformed[1,0], transformed[1,1], 
              head_width=0.1, head_length=0.1, fc='green', ec='green', label="T(e₂)")
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(-3, 3)
    ax2.set_ylim(-3, 3)
    ax2.set_aspect('equal')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()

# 6.1 스케일링 변환
print("\n6.1 스케일링 변환")
scaling_matrix = np.array([[2, 0],
                          [0, 0.5]])
print("스케일링 행렬 (x방향 2배, y방향 0.5배):")
print(scaling_matrix)
plot_transformation(scaling_matrix, "스케일링 변환")

# 6.2 회전 변환
print("\n6.2 회전 변환")
theta = np.pi/4  # 45도
rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)],
                           [np.sin(theta),  np.cos(theta)]])
print(f"회전 행렬 ({np.degrees(theta)}도):")
print(rotation_matrix)
plot_transformation(rotation_matrix, "45도 회전 변환")

# 6.3 반사 변환
print("\n6.3 반사 변환")
reflection_matrix = np.array([[1, 0],
                             [0, -1]])
print("x축에 대한 반사 행렬:")
print(reflection_matrix)
plot_transformation(reflection_matrix, "x축 반사 변환")

# 6.4 전단 변환
print("\n6.4 전단 변환")
shear_matrix = np.array([[1, 0.5],
                        [0, 1]])
print("x방향 전단 변환 행렬:")
print(shear_matrix)
plot_transformation(shear_matrix, "x방향 전단 변환")

# 7. 변환의 합성
print("\n7. 변환의 합성")

# 먼저 회전하고 그 다음 스케일링
combined_transform = scaling_matrix @ rotation_matrix

print("합성 변환 행렬 (회전 → 스케일링):")
print(combined_transform)

# 단계별 변환 확인
test_vector = np.array([1, 1])
print(f"\n원래 벡터: {test_vector}")

step1 = rotation_matrix @ test_vector
print(f"1단계 (회전): {step1}")

step2 = scaling_matrix @ step1
print(f"2단계 (스케일링): {step2}")

direct = combined_transform @ test_vector
print(f"직접 계산: {direct}")

print(f"결과가 같은가? {np.allclose(step2, direct)}")

plot_transformation(combined_transform, "합성 변환 (회전 → 스케일링)")

# 8. 행렬의 성질 확인
print("\n8. 행렬의 성질 확인")

# 교환법칙이 성립하지 않음을 확인
E = np.array([[1, 2], [3, 4]])
F = np.array([[0, 1], [1, 0]])

EF = E @ F
FE = F @ E

print("행렬 E:")
print(E)
print("\n행렬 F:")
print(F)
print("\nE × F:")
print(EF)
print("\nF × E:")
print(FE)
print(f"\n교환법칙 성립? {np.array_equal(EF, FE)}")

# 결합법칙은 성립함을 확인
G = np.array([[2, 1], [0, 3]])

left_assoc = (E @ F) @ G
right_assoc = E @ (F @ G)

print(f"\n결합법칙 확인:")
print(f"(E × F) × G와 E × (F × G)가 같은가? {np.allclose(left_assoc, right_assoc)}")

# 9. 실제 데이터에서의 행렬
print("\n9. 실제 데이터에서의 행렬")

# 가상의 학생 성적 데이터
# 행: 학생, 열: 과목(수학, 과학, 영어)
grades = np.array([[85, 92, 78],    # 학생 1
                   [79, 85, 91],    # 학생 2
                   [92, 88, 85],    # 학생 3
                   [76, 79, 88],    # 학생 4
                   [88, 91, 82]])   # 학생 5

subjects = ['수학', '과학', '영어']
students = ['학생1', '학생2', '학생3', '학생4', '학생5']

print("학생 성적 데이터 (행:학생, 열:과목):")
print("     수학  과학  영어")
for i, student in enumerate(students):
    print(f"{student}: {grades[i]}")

# 기본 통계
print(f"\n각 과목별 평균 점수: {np.mean(grades, axis=0)}")
print(f"각 학생별 평균 점수: {np.mean(grades, axis=1)}")
print(f"전체 평균: {np.mean(grades):.2f}")

# 가중치를 적용한 점수 계산 (수학:40%, 과학:30%, 영어:30%)
weights = np.array([0.4, 0.3, 0.3])
weighted_scores = grades @ weights

print(f"\n가중 평균 점수 (수학 40%, 과학 30%, 영어 30%):")
for i, student in enumerate(students):
    print(f"{student}: {weighted_scores[i]:.2f}")

# 10. 행렬 분석 함수
print("\n10. 행렬 분석 함수")

def analyze_matrix(matrix, name="행렬"):
    """행렬의 기본 성질을 분석하는 함수"""
    print(f"\n=== {name} 분석 ===")
    print(f"크기: {matrix.shape}")
    print(f"행렬식(2×2인 경우): {np.linalg.det(matrix) if matrix.shape == (2,2) else 'N/A'}")
    
    if matrix.shape[0] == matrix.shape[1]:  # 정사각행렬
        print("정사각행렬입니다.")
        
        # 대칭성 확인
        is_symmetric = np.allclose(matrix, matrix.T)
        print(f"대칭행렬: {is_symmetric}")
        
        # 대각선 우세성 확인 (Diagonally dominant)
        if matrix.shape[0] > 1:
            diag_elements = np.abs(np.diag(matrix))
            off_diag_sums = np.sum(np.abs(matrix), axis=1) - diag_elements
            is_diag_dominant = np.all(diag_elements >= off_diag_sums)
            print(f"대각선 우세: {is_diag_dominant}")
    else:
        print("직사각행렬입니다.")
    
    print(f"최대값: {np.max(matrix)}")
    print(f"최소값: {np.min(matrix)}")
    print(f"평균: {np.mean(matrix):.3f}")

# 여러 행렬 분석
test_matrices = [
    (np.array([[2, 1], [1, 3]]), "대칭행렬"),
    (np.array([[4, 1], [2, 3]]), "일반행렬"),
    (np.array([[1, 2, 3], [4, 5, 6]]), "직사각행렬"),
    (np.eye(3), "단위행렬")
]

for matrix, name in test_matrices:
    analyze_matrix(matrix, name)

print("\n=== Day 4 실습 완료! ===")
print("중요한 개념들:")
print("1. 행렬은 선형변환을 표현하는 도구")
print("2. 행렬 곱셈은 변환의 합성을 의미")
print("3. 교환법칙은 성립하지 않지만 결합법칙은 성립")
print("4. 특수 행렬들은 특별한 변환을 나타냄")
print("5. 실제 데이터는 행렬로 표현하여 처리 가능")

print("\n내일은 행렬 곱셈에 대해 자세히 배워보겠습니다!")

# 과제
print("\n=== 과제 ===")
print("1. 60도 회전 변환 행렬을 만들고 시각화해보세요")
print("2. 임의의 3×3 행렬이 대칭행렬인지 확인하는 함수를 작성하세요")
print("3. 두 변환을 합성했을 때 순서가 바뀌면 결과가 어떻게 달라지는지 확인해보세요")