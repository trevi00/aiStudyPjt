# Week 1: 벡터와 행렬 기초

## 🎯 학습 목표
- 벡터와 행렬의 기본 개념을 이해한다
- NumPy를 활용한 벡터/행렬 연산을 할 수 있다
- AI/ML에서 왜 선형대수가 중요한지 이해한다

## 📅 일간 학습 계획

### Day 1: 벡터 기초
**이론 학습 (30분)**
- 벡터란 무엇인가?
- 벡터의 표현과 좌표계
- 벡터의 크기(magnitude)와 방향

**실습 (60분)**
```python
import numpy as np
import matplotlib.pyplot as plt

# 벡터 생성
v1 = np.array([3, 4])
v2 = np.array([1, 2])

print(f"벡터 v1: {v1}")
print(f"벡터 v2: {v2}")

# 벡터의 크기 계산
magnitude_v1 = np.linalg.norm(v1)
print(f"v1의 크기: {magnitude_v1}")

# 벡터 시각화
plt.figure(figsize=(8, 6))
plt.arrow(0, 0, v1[0], v1[1], head_width=0.2, head_length=0.2, fc='red', ec='red', label='v1')
plt.arrow(0, 0, v2[0], v2[1], head_width=0.2, head_length=0.2, fc='blue', ec='blue', label='v2')
plt.grid(True)
plt.axis('equal')
plt.legend()
plt.title('벡터 시각화')
plt.show()
```

**과제**: 3차원 벡터 [2, 3, 1]의 크기를 계산하고 시각화

### Day 2: 벡터 연산
**이론 학습 (30분)**
- 벡터의 덧셈과 뺄셈
- 스칼라 곱
- 단위벡터

**실습 (60분)**
```python
# 벡터 연산
v1 = np.array([3, 4])
v2 = np.array([1, 2])

# 벡터 덧셈
v_add = v1 + v2
print(f"v1 + v2 = {v_add}")

# 벡터 뺄셈
v_sub = v1 - v2
print(f"v1 - v2 = {v_sub}")

# 스칼라 곱
scalar = 2
v_scalar = scalar * v1
print(f"{scalar} * v1 = {v_scalar}")

# 단위벡터 계산
v1_unit = v1 / np.linalg.norm(v1)
print(f"v1의 단위벡터: {v1_unit}")
print(f"단위벡터의 크기: {np.linalg.norm(v1_unit)}")

# 시각화
plt.figure(figsize=(10, 8))
plt.arrow(0, 0, v1[0], v1[1], head_width=0.2, head_length=0.2, fc='red', ec='red', label='v1')
plt.arrow(0, 0, v2[0], v2[1], head_width=0.2, head_length=0.2, fc='blue', ec='blue', label='v2')
plt.arrow(0, 0, v_add[0], v_add[1], head_width=0.2, head_length=0.2, fc='green', ec='green', label='v1+v2')
plt.grid(True)
plt.axis('equal')
plt.legend()
plt.title('벡터 연산 시각화')
plt.show()
```

**과제**: 벡터 연산의 기하학적 의미를 설명하는 그래프 그리기

### Day 3: 내적과 외적
**이론 학습 (30분)**
- 내적(dot product)의 정의와 의미
- 외적(cross product)의 정의와 의미
- 벡터 간의 각도 계산

**실습 (60분)**
```python
# 내적 계산
v1 = np.array([3, 4])
v2 = np.array([1, 2])

# 내적
dot_product = np.dot(v1, v2)
print(f"v1 · v2 = {dot_product}")

# 다른 방법으로 내적 계산
dot_product2 = v1[0]*v2[0] + v1[1]*v2[1]
print(f"수동 계산: {dot_product2}")

# 벡터 간 각도 계산
cos_theta = dot_product / (np.linalg.norm(v1) * np.linalg.norm(v2))
theta_rad = np.arccos(cos_theta)
theta_deg = np.degrees(theta_rad)
print(f"두 벡터 사이의 각도: {theta_deg:.2f}도")

# 3D 벡터의 외적
v3d_1 = np.array([1, 2, 3])
v3d_2 = np.array([4, 5, 6])
cross_product = np.cross(v3d_1, v3d_2)
print(f"외적 결과: {cross_product}")

# 내적이 0인 직교 벡터 확인
v_ortho1 = np.array([1, 0])
v_ortho2 = np.array([0, 1])
print(f"직교 벡터의 내적: {np.dot(v_ortho1, v_ortho2)}")
```

**과제**: 두 벡터가 수직인지 확인하는 함수 작성

### Day 4: 행렬 기초
**이론 학습 (30분)**
- 행렬의 정의와 표현
- 행렬의 크기와 원소 접근
- 특수 행렬 (단위행렬, 영행렬, 대각행렬)

**실습 (60분)**
```python
# 행렬 생성
A = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

B = np.array([[9, 8, 7],
              [6, 5, 4],
              [3, 2, 1]])

print("행렬 A:")
print(A)
print(f"A의 크기: {A.shape}")

# 행렬 원소 접근
print(f"A[0,0]: {A[0,0]}")
print(f"A의 첫 번째 행: {A[0,:]}")
print(f"A의 첫 번째 열: {A[:,0]}")

# 특수 행렬들
identity = np.eye(3)  # 3x3 단위행렬
zeros = np.zeros((3, 3))  # 3x3 영행렬
ones = np.ones((3, 3))    # 3x3 일행렬

print("단위행렬:")
print(identity)

# 대각행렬
diagonal = np.diag([1, 2, 3])
print("대각행렬:")
print(diagonal)

# 랜덤 행렬
random_matrix = np.random.rand(3, 3)
print("랜덤 행렬:")
print(random_matrix)
```

**과제**: 5x5 체스판 패턴 행렬 만들기

### Day 5: 행렬 연산
**이론 학습 (30분)**
- 행렬의 덧셈과 뺄셈
- 스칼라와 행렬의 곱
- 행렬의 전치(transpose)

**실습 (60분)**
```python
# 행렬 연산
A = np.array([[1, 2],
              [3, 4]])

B = np.array([[5, 6],
              [7, 8]])

# 행렬 덧셈
C = A + B
print("A + B:")
print(C)

# 행렬 뺄셈
D = A - B
print("A - B:")
print(D)

# 스칼라 곱
E = 2 * A
print("2 * A:")
print(E)

# 전치행렬
A_T = A.T  # 또는 np.transpose(A)
print("A의 전치:")
print(A_T)

# 대칭행렬 확인
symmetric = np.array([[1, 2, 3],
                      [2, 4, 5],
                      [3, 5, 6]])
print("대칭행렬:")
print(symmetric)
print("전치 = 원래 행렬:", np.array_equal(symmetric, symmetric.T))

# 원소별 곱 (Hadamard product)
element_wise = A * B
print("원소별 곱:")
print(element_wise)
```

**과제**: 임의의 행렬이 대칭행렬인지 확인하는 함수 작성

### Day 6: 행렬 곱셈
**이론 학습 (30분)**
- 행렬 곱셈의 정의와 조건
- 행렬 곱셈의 기하학적 의미
- 행렬 곱셈의 성질

**실습 (60분)**
```python
# 행렬 곱셈
A = np.array([[1, 2],
              [3, 4]])

B = np.array([[5, 6],
              [7, 8]])

# 행렬 곱셈 (여러 방법)
C1 = np.dot(A, B)
C2 = A @ B
C3 = np.matmul(A, B)

print("행렬 곱셈 결과:")
print(C1)

# 수동으로 행렬 곱셈 구현
def matrix_multiply(A, B):
    rows_A, cols_A = A.shape
    rows_B, cols_B = B.shape
    
    if cols_A != rows_B:
        raise ValueError("행렬 곱셈 불가능: 차원이 맞지 않음")
    
    C = np.zeros((rows_A, cols_B))
    
    for i in range(rows_A):
        for j in range(cols_B):
            for k in range(cols_A):
                C[i,j] += A[i,k] * B[k,j]
    
    return C

# 수동 구현 테스트
C_manual = matrix_multiply(A, B)
print("수동 구현 결과:")
print(C_manual)

# 행렬 곱셈의 순서 중요성
print("A @ B:")
print(A @ B)
print("B @ A:")
print(B @ A)
print("교환법칙 성립:", np.array_equal(A @ B, B @ A))

# 단위행렬과의 곱
I = np.eye(2)
print("A @ I:")
print(A @ I)
print("A와 같은가:", np.array_equal(A, A @ I))
```

**과제**: 연속적인 행렬 곱셈의 결합법칙 확인하기

### Day 7: 역행렬과 종합 실습
**이론 학습 (30분)**
- 역행렬의 개념과 조건
- 행렬식(determinant)의 의미
- 선형 연립방정식 해결

**실습 (60분)**
```python
# 역행렬
A = np.array([[2, 1],
              [1, 1]], dtype=float)

print("원래 행렬 A:")
print(A)

# 행렬식 계산
det_A = np.linalg.det(A)
print(f"A의 행렬식: {det_A}")

# 역행렬이 존재하는지 확인
if det_A != 0:
    A_inv = np.linalg.inv(A)
    print("A의 역행렬:")
    print(A_inv)
    
    # 역행렬 확인
    identity_check = A @ A_inv
    print("A @ A_inv (단위행렬이어야 함):")
    print(identity_check)
else:
    print("역행렬이 존재하지 않습니다.")

# 선형 연립방정식 해결
# 2x + y = 5
# x + y = 3
A_sys = np.array([[2, 1],
                  [1, 1]])
b = np.array([5, 3])

# 해 구하기
x = np.linalg.solve(A_sys, b)
print(f"연립방정식의 해: x = {x[0]}, y = {x[1]}")

# 검증
result = A_sys @ x
print(f"검증: A @ x = {result}, b = {b}")
```

**주간 종합 프로젝트**: 2D 회전 변환 구현
```python
import matplotlib.pyplot as plt

def rotation_matrix(theta):
    """각도 theta(라디안)만큼 회전하는 회전행렬 생성"""
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    return np.array([[cos_theta, -sin_theta],
                     [sin_theta,  cos_theta]])

# 원래 점들
points = np.array([[1, 0],
                   [0, 1],
                   [-1, 0],
                   [0, -1]]).T

# 45도 회전
theta = np.pi/4  # 45도를 라디안으로
R = rotation_matrix(theta)
rotated_points = R @ points

# 시각화
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.scatter(points[0], points[1], color='blue', s=100, label='Original')
plt.grid(True)
plt.axis('equal')
plt.title('원래 점들')
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(points[0], points[1], color='blue', s=100, label='Original', alpha=0.5)
plt.scatter(rotated_points[0], rotated_points[1], color='red', s=100, label='Rotated')
plt.grid(True)
plt.axis('equal')
plt.title('45도 회전 후')
plt.legend()

plt.tight_layout()
plt.show()
```

## 📝 주간 평가

### 이해도 체크리스트
- [ ] 벡터의 기본 개념과 연산을 이해했다
- [ ] 내적과 외적의 의미를 알고 계산할 수 있다
- [ ] 행렬의 기본 연산을 수행할 수 있다
- [ ] 행렬 곱셈의 조건과 의미를 이해했다
- [ ] 역행렬의 개념을 이해하고 계산할 수 있다
- [ ] NumPy를 활용한 선형대수 연산이 가능하다

### 실습 과제 점검
1. 벡터 크기 계산 및 시각화 ✓
2. 벡터 연산 기하학적 의미 설명 ✓
3. 직교 벡터 확인 함수 ✓
4. 체스판 패턴 행렬 ✓
5. 대칭행렬 확인 함수 ✓
6. 행렬 곱셈 결합법칙 확인 ✓
7. 2D 회전 변환 프로젝트 ✓

## 🚀 다음 주 준비

Week 2에서는 **미분 기초**를 배웁니다:
- 극한과 도함수의 개념
- 수치 미분 구현
- 최적화 문제 해결

AI/ML에서 경사하강법의 수학적 기초가 되는 중요한 내용입니다!