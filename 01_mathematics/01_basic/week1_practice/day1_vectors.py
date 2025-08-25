# Day 1: 벡터 기초
# 날짜: 2025-01-17
# 목표: 벡터의 기본 개념과 NumPy 사용법 익히기

import numpy as np
import matplotlib.pyplot as plt

print("=== Day 1: 벡터 기초 실습 ===")

# 1. 벡터 생성
print("\n1. 벡터 생성")
v1 = np.array([3, 4])
v2 = np.array([1, 2])

print(f"벡터 v1: {v1}")
print(f"벡터 v2: {v2}")

# 2. 벡터의 크기 계산
print("\n2. 벡터의 크기(magnitude) 계산")
magnitude_v1 = np.linalg.norm(v1)
magnitude_v2 = np.linalg.norm(v2)

print(f"v1의 크기: {magnitude_v1:.2f}")
print(f"v2의 크기: {magnitude_v2:.2f}")

# 수동으로 크기 계산 (공식: √(x² + y²))
magnitude_v1_manual = np.sqrt(v1[0]**2 + v1[1]**2)
print(f"v1의 크기 (수동 계산): {magnitude_v1_manual:.2f}")

# 3. 벡터 시각화 (함수 사용)
print("\n3. 벡터 시각화")

# vector_utils에서 함수 가져오기
from vector_utils import plot_vectors_2d, vector_info

# 간단하게 벡터 시각화
fig, ax = plot_vectors_2d([v1, v2], 
                         labels=['v1 = [3, 4]', 'v2 = [1, 2]'],
                         colors=['red', 'blue'],
                         title='벡터 시각화 (함수 사용)')
plt.show()

# 4. 3차원 벡터 (과제)
print("\n4. 3차원 벡터 실습")
v3d = np.array([2, 3, 1])

# vector_utils 함수로 3D 벡터 정보 출력
from vector_utils import plot_vector_3d
vector_info(v3d, "3D 벡터")

# 3D 벡터 시각화 (함수 사용)
fig, ax = plot_vector_3d(v3d, 
                        label='3D 벡터 [2, 3, 1]',
                        color='green',
                        title='3D 벡터 시각화 (함수 사용)')
plt.show()

# 5. 연습 문제
print("\n5. 연습 문제")
print("다음 벡터들의 크기를 계산해보세요:")

vectors = [
    np.array([1, 1]),
    np.array([0, 5]),
    np.array([-3, 4]),
    np.array([2, -2])
]

for i, v in enumerate(vectors):
    magnitude = np.linalg.norm(v)
    print(f"벡터 {v}의 크기: {magnitude:.2f}")

print("\n=== Day 1 실습 완료! ===")
print("내일은 벡터 연산(덧셈, 뺄셈, 스칼라 곱)을 배워보겠습니다.")

# 실행 후 결과를 확인하고 다음 질문에 답해보세요:
# 1. 벡터 [3, 4]의 크기가 5인 이유는?
# 2. 3D 벡터 [2, 3, 1]에서 어느 성분이 가장 큰가?
# 3. 벡터의 방향은 어떻게 표현할 수 있을까?