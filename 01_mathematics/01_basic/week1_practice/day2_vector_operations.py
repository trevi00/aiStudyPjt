# Day 2: 벡터 연산
# 날짜: 2025-01-17
# 목표: 벡터의 덧셈, 뺄셈, 스칼라 곱을 이해하고 시각화하기

import numpy as np
import matplotlib.pyplot as plt
from vector_utils import plot_vectors_2d, plot_vector_operations, vector_info

print("=== Day 2: 벡터 연산 실습 ===")

# 1. 벡터 덧셈
print("\n1. 벡터 덧셈")
v1 = np.array([3, 2])
v2 = np.array([1, 4])

# 벡터 덧셈 계산
v_add = v1 + v2
print(f"v1 = {v1}")
print(f"v2 = {v2}")
print(f"v1 + v2 = {v_add}")

# 수동으로 덧셈 계산
v_add_manual = np.array([v1[0] + v2[0], v1[1] + v2[1]])
print(f"수동 계산: {v_add_manual}")

# 벡터 덧셈 시각화
print("벡터 덧셈 시각화...")
fig, ax = plot_vector_operations(v1, v2, operation='add')
plt.show()

# 평행사변형 법칙 시각화
print("평행사변형 법칙 시각화...")
plt.figure(figsize=(10, 8))

# 원래 벡터들
plt.arrow(0, 0, v1[0], v1[1], head_width=0.2, head_length=0.2, 
          fc='red', ec='red', linewidth=2, label='v1')
plt.arrow(0, 0, v2[0], v2[1], head_width=0.2, head_length=0.2, 
          fc='blue', ec='blue', linewidth=2, label='v2')

# v1에서 시작하는 v2 (평행사변형 완성)
plt.arrow(v1[0], v1[1], v2[0], v2[1], head_width=0.2, head_length=0.2, 
          fc='blue', ec='blue', linewidth=1, alpha=0.5, linestyle='--')

# v2에서 시작하는 v1 (평행사변형 완성)
plt.arrow(v2[0], v2[1], v1[0], v1[1], head_width=0.2, head_length=0.2, 
          fc='red', ec='red', linewidth=1, alpha=0.5, linestyle='--')

# 결과 벡터 (대각선)
plt.arrow(0, 0, v_add[0], v_add[1], head_width=0.3, head_length=0.3, 
          fc='green', ec='green', linewidth=3, label='v1 + v2')

plt.grid(True, alpha=0.3)
plt.axis('equal')
plt.xlim(-1, 6)
plt.ylim(-1, 7)
plt.xlabel('X축')
plt.ylabel('Y축')
plt.title('벡터 덧셈: 평행사변형 법칙')
plt.legend()
plt.show()

# 2. 벡터 뺄셈
print("\n2. 벡터 뺄셈")
v_sub = v1 - v2
print(f"v1 - v2 = {v_sub}")

# 뺄셈의 의미: v1 + (-v2)
minus_v2 = -v2
print(f"-v2 = {minus_v2}")
print(f"v1 + (-v2) = {v1 + minus_v2}")

# 벡터 뺄셈 시각화
print("벡터 뺄셈 시각화...")
fig, ax = plot_vector_operations(v1, v2, operation='subtract')
plt.show()

# 뺄셈을 덧셈으로 표현
print("뺄셈을 덧셈으로 표현...")
fig, ax = plot_vectors_2d([v1, v2, minus_v2, v_sub],
                         labels=['v1', 'v2', '-v2', 'v1 - v2'],
                         colors=['red', 'blue', 'lightblue', 'purple'],
                         title='벡터 뺄셈 = v1 + (-v2)')
plt.show()

# 3. 스칼라 곱
print("\n3. 스칼라 곱")
scalar_values = [0.5, 2, -1, -0.5]
original_vector = np.array([2, 3])

print(f"원래 벡터: {original_vector}")
vector_info(original_vector, "원래 벡터")

# 각 스칼라 곱 계산 및 시각화
scaled_vectors = []
labels = []
colors = ['red', 'blue', 'green', 'purple', 'orange']

scaled_vectors.append(original_vector)
labels.append('원래 벡터')

for i, scalar in enumerate(scalar_values):
    scaled = scalar * original_vector
    scaled_vectors.append(scaled)
    labels.append(f'{scalar} × v')
    
    print(f"{scalar} × v = {scaled}")
    print(f"크기: {np.linalg.norm(scaled):.2f}")

# 스칼라 곱 시각화
print("\n스칼라 곱 시각화...")
fig, ax = plot_vectors_2d(scaled_vectors, 
                         labels=labels,
                         colors=colors,
                         title='스칼라 곱의 효과',
                         xlim=(-4, 5),
                         ylim=(-4, 7))
plt.show()

# 4. 단위벡터
print("\n4. 단위벡터")
test_vector = np.array([6, 8])
print(f"테스트 벡터: {test_vector}")
print(f"크기: {np.linalg.norm(test_vector)}")

# 단위벡터 계산
unit_vector = test_vector / np.linalg.norm(test_vector)
print(f"단위벡터: {unit_vector}")
print(f"단위벡터의 크기: {np.linalg.norm(unit_vector):.6f}")

# 단위벡터 시각화
fig, ax = plot_vectors_2d([test_vector, unit_vector],
                         labels=['원래 벡터', '단위벡터'],
                         colors=['red', 'blue'],
                         title='벡터와 그 단위벡터')
plt.show()

# 5. 벡터 연산의 성질
print("\n5. 벡터 연산의 성질 확인")

# 교환법칙: v1 + v2 = v2 + v1
print("교환법칙 확인:")
print(f"v1 + v2 = {v1 + v2}")
print(f"v2 + v1 = {v2 + v1}")
print(f"교환법칙 성립: {np.array_equal(v1 + v2, v2 + v1)}")

# 결합법칙: (v1 + v2) + v3 = v1 + (v2 + v3)
v3 = np.array([2, 1])
left_side = (v1 + v2) + v3
right_side = v1 + (v2 + v3)
print(f"\n결합법칙 확인:")
print(f"(v1 + v2) + v3 = {left_side}")
print(f"v1 + (v2 + v3) = {right_side}")
print(f"결합법칙 성립: {np.array_equal(left_side, right_side)}")

# 분배법칙: a(v1 + v2) = av1 + av2
a = 3
left_dist = a * (v1 + v2)
right_dist = a * v1 + a * v2
print(f"\n분배법칙 확인:")
print(f"a(v1 + v2) = {left_dist}")
print(f"av1 + av2 = {right_dist}")
print(f"분배법칙 성립: {np.array_equal(left_dist, right_dist)}")

# 6. 실제 응용 예시
print("\n6. 실제 응용 예시: 물체의 운동")

# 초기 위치, 속도, 가속도
position = np.array([0, 0])      # 초기 위치
velocity = np.array([5, 3])      # 속도 벡터 (m/s)
acceleration = np.array([0, -2]) # 중력 가속도 (m/s²)

print(f"초기 위치: {position}")
print(f"속도: {velocity}")
print(f"가속도: {acceleration}")

# 1초 후 위치 계산 (간단한 운동학)
dt = 1  # 시간 간격 (초)
new_velocity = velocity + acceleration * dt
new_position = position + velocity * dt + 0.5 * acceleration * dt**2

print(f"\n1초 후:")
print(f"새로운 속도: {new_velocity}")
print(f"새로운 위치: {new_position}")

# 운동 시각화
trajectory_vectors = [position, velocity, acceleration, new_position]
trajectory_labels = ['초기위치', '속도', '가속도', '1초후 위치']
trajectory_colors = ['black', 'blue', 'red', 'green']

fig, ax = plot_vectors_2d(trajectory_vectors,
                         labels=trajectory_labels,
                         colors=trajectory_colors,
                         title='물체의 운동 (벡터로 표현)',
                         xlim=(-1, 8),
                         ylim=(-3, 4))
plt.show()

# 7. 연습 문제
print("\n7. 연습 문제")
print("다음 벡터 연산을 계산하고 시각화해보세요:")

# 문제 벡터들
a = np.array([2, 5])
b = np.array([3, 1])
c = np.array([1, 4])

print(f"a = {a}")
print(f"b = {b}")
print(f"c = {c}")

# 연습 문제들
problems = [
    ("a + b", a + b),
    ("a - b", a - b),
    ("2a", 2 * a),
    ("a + 2b", a + 2 * b),
    ("a + b + c", a + b + c)
]

print("\n연습 문제 답:")
for problem, answer in problems:
    print(f"{problem} = {answer}")

# 연습 문제 시각화
exercise_vectors = [a, b, c] + [answer for _, answer in problems]
exercise_labels = ['a', 'b', 'c'] + [problem for problem, _ in problems]

fig, ax = plot_vectors_2d(exercise_vectors,
                         labels=exercise_labels,
                         title='연습 문제 결과들',
                         figsize=(12, 10))
plt.show()

print("\n=== Day 2 실습 완료! ===")
print("다음 학습 포인트:")
print("1. 벡터 덧셈은 평행사변형 법칙을 따른다")
print("2. 벡터 뺄셈은 v1 + (-v2)와 같다")
print("3. 스칼라 곱은 벡터의 크기와 방향을 바꾼다")
print("4. 단위벡터는 크기가 1인 벡터다")
print("5. 벡터 연산은 교환법칙, 결합법칙, 분배법칙을 만족한다")

print("\n내일은 내적과 외적을 배워보겠습니다!")

# 과제: 다음 질문에 답해보세요
print("\n=== 과제 ===")
print("1. 벡터 [3, 4]에 스칼라 -2를 곱하면 어떻게 될까요?")
print("2. 두 벡터 [1, 2]와 [3, 1]을 더한 결과를 평행사변형으로 그려보세요")
print("3. 벡터 [5, 12]의 단위벡터를 계산해보세요")