# function_examples.py
# vector_utils.py 함수들의 사용 예시

import numpy as np
import matplotlib.pyplot as plt
from vector_utils import plot_vectors_2d, plot_vector_3d, plot_vector_operations, vector_info

print("=== 벡터 시각화 함수 사용 예시 ===")

# 예시 1: 간단한 벡터 시각화
print("\n1. 간단한 벡터 시각화")
v1 = np.array([3, 4])
v2 = np.array([1, 2])

fig, ax = plot_vectors_2d([v1, v2])
plt.show()

# 예시 2: 커스텀 설정으로 벡터 시각화
print("\n2. 커스텀 설정으로 벡터 시각화")
vectors = [np.array([2, 3]), np.array([-1, 2]), np.array([3, -1])]
labels = ['속도벡터', '가속도벡터', '힘벡터']
colors = ['red', 'blue', 'green']

fig, ax = plot_vectors_2d(vectors, 
                         labels=labels,
                         colors=colors,
                         title='물리학 벡터 예시',
                         figsize=(10, 8))
plt.show()

# 예시 3: 벡터 연산 시각화
print("\n3. 벡터 연산 시각화")
v_a = np.array([2, 1])
v_b = np.array([1, 3])

# 덧셈만
fig, ax = plot_vector_operations(v_a, v_b, operation='add')
plt.show()

# 덧셈과 뺄셈 모두
fig, ax = plot_vector_operations(v_a, v_b, operation='both')
plt.show()

# 예시 4: 3D 벡터 시각화
print("\n4. 3D 벡터 시각화")
v_3d = np.array([2, 3, 1])
fig, ax = plot_vector_3d(v_3d, 
                        label='힘 벡터',
                        color='purple',
                        title='3차원 힘 벡터')
plt.show()

# 예시 5: 벡터 정보 출력
print("\n5. 벡터 정보 분석")
test_vectors = [
    np.array([1, 1]),
    np.array([3, 4]), 
    np.array([-2, 1]),
    np.array([0, 5])
]

for i, v in enumerate(test_vectors):
    vector_info(v, f"테스트 벡터 {i+1}")

# 예시 6: 여러 벡터를 한 번에 시각화
print("\n6. 여러 벡터 한 번에 시각화")
fig, ax = plot_vectors_2d(test_vectors,
                         labels=[f'v{i+1}' for i in range(len(test_vectors))],
                         title='여러 벡터 비교')
plt.show()

print("\n=== 함수 사용법 요약 ===")
print("plot_vectors_2d(벡터리스트, labels=라벨리스트, colors=색상리스트)")
print("plot_vector_3d(벡터3D, label=라벨, color=색상)")
print("plot_vector_operations(벡터1, 벡터2, operation='add'/'subtract'/'both')")
print("vector_info(벡터, name=이름)")