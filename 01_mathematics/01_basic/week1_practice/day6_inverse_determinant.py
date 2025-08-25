# Day 6: 역행렬과 행렬식
# 날짜: 2025-01-17
# 목표: 역행렬과 행렬식의 개념을 이해하고 실제 계산 및 응용 실습하기

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve, lu, solve_triangular, inv, det
import time
import warnings
warnings.filterwarnings('ignore')

print("=== Day 6: 역행렬과 행렬식 실습 ===")

# 1. 행렬식 기본 계산
print("\n1. 행렬식 기본 계산")

# 1.1 2×2 행렬
print("\n1.1 2×2 행렬의 행렬식")

A_2x2 = np.array([[3, 2],
                  [1, 4]])

print(f"2×2 행렬 A:")
print(A_2x2)

# 수동 계산
det_manual = A_2x2[0,0] * A_2x2[1,1] - A_2x2[0,1] * A_2x2[1,0]
det_numpy = np.linalg.det(A_2x2)

print(f"수동 계산: det(A) = {A_2x2[0,0]}×{A_2x2[1,1]} - {A_2x2[0,1]}×{A_2x2[1,0]} = {det_manual}")
print(f"NumPy 계산: det(A) = {det_numpy}")
print(f"일치 여부: {np.isclose(det_manual, det_numpy)}")

# 1.2 3×3 행렬
print("\n1.2 3×3 행렬의 행렬식")

A_3x3 = np.array([[2, 1, 3],
                  [1, 0, 1],
                  [1, 2, 1]])

print(f"3×3 행렬 A:")
print(A_3x3)

# 여인수 전개 (첫 번째 행)
def det_3x3_manual(A):
    """3×3 행렬의 행렬식을 여인수 전개로 계산"""
    a11, a12, a13 = A[0, :]
    
    # 2×2 소행렬식들
    M11 = A[1,1] * A[2,2] - A[1,2] * A[2,1]  # A[1:,1:]의 행렬식
    M12 = A[1,0] * A[2,2] - A[1,2] * A[2,0]  # A[1:,[0,2]]의 행렬식
    M13 = A[1,0] * A[2,1] - A[1,1] * A[2,0]  # A[1:,:2]의 행렬식
    
    # 여인수들 (체스판 부호)
    C11 = M11
    C12 = -M12
    C13 = M13
    
    det = a11*C11 + a12*C12 + a13*C13
    return det, (M11, M12, M13), (C11, C12, C13)

det_manual_3x3, minors, cofactors = det_3x3_manual(A_3x3)
det_numpy_3x3 = np.linalg.det(A_3x3)

print(f"여인수 전개 계산:")
print(f"  소행렬식들: M11={minors[0]}, M12={minors[1]}, M13={minors[2]}")
print(f"  여인수들: C11={cofactors[0]}, C12={cofactors[1]}, C13={cofactors[2]}")
print(f"  det(A) = {A_3x3[0,0]}×{cofactors[0]} + {A_3x3[0,1]}×{cofactors[1]} + {A_3x3[0,2]}×{cofactors[2]} = {det_manual_3x3}")
print(f"NumPy 계산: det(A) = {det_numpy_3x3}")
print(f"일치 여부: {np.isclose(det_manual_3x3, det_numpy_3x3)}")

# 1.3 사뤼스 규칙
print("\n1.3 사뤼스 규칙으로 3×3 행렬식 계산")

def sarrus_rule(A):
    """사뤼스 규칙으로 3×3 행렬식 계산"""
    # 양의 대각선들
    pos1 = A[0,0] * A[1,1] * A[2,2]
    pos2 = A[0,1] * A[1,2] * A[2,0]
    pos3 = A[0,2] * A[1,0] * A[2,1]
    
    # 음의 대각선들
    neg1 = A[0,2] * A[1,1] * A[2,0]
    neg2 = A[0,0] * A[1,2] * A[2,1]
    neg3 = A[0,1] * A[1,0] * A[2,2]
    
    det = (pos1 + pos2 + pos3) - (neg1 + neg2 + neg3)
    
    return det, (pos1, pos2, pos3), (neg1, neg2, neg3)

det_sarrus, positives, negatives = sarrus_rule(A_3x3)

print(f"양의 대각선들: {positives[0]} + {positives[1]} + {positives[2]} = {sum(positives)}")
print(f"음의 대각선들: {negatives[0]} + {negatives[1]} + {negatives[2]} = {sum(negatives)}")
print(f"사뤼스 규칙: det(A) = {sum(positives)} - {sum(negatives)} = {det_sarrus}")
print(f"일치 여부: {np.isclose(det_sarrus, det_numpy_3x3)}")

# 2. 역행렬 계산
print("\n2. 역행렬 계산")

# 2.1 2×2 역행렬
print("\n2.1 2×2 역행렬")

print(f"원래 행렬 A:")
print(A_2x2)
print(f"det(A) = {det_numpy}")

if abs(det_numpy) > 1e-10:  # 특이행렬이 아닌 경우
    # 수동 계산
    inv_manual_2x2 = (1/det_numpy) * np.array([[A_2x2[1,1], -A_2x2[0,1]],
                                               [-A_2x2[1,0], A_2x2[0,0]]])
    
    # NumPy 계산
    inv_numpy_2x2 = np.linalg.inv(A_2x2)
    
    print(f"수동 계산 A⁻¹:")
    print(inv_manual_2x2)
    print(f"NumPy 계산 A⁻¹:")
    print(inv_numpy_2x2)
    print(f"일치 여부: {np.allclose(inv_manual_2x2, inv_numpy_2x2)}")
    
    # 검증: A × A⁻¹ = I
    identity_check = A_2x2 @ inv_numpy_2x2
    print(f"A × A⁻¹:")
    print(identity_check)
    print(f"단위행렬인가? {np.allclose(identity_check, np.eye(2))}")
else:
    print("특이행렬입니다. 역행렬이 존재하지 않습니다.")

# 2.2 가우스-조던 소거법
print("\n2.2 가우스-조던 소거법으로 역행렬 계산")

def gauss_jordan_inverse(A):
    """가우스-조던 소거법으로 역행렬 계산"""
    n = A.shape[0]
    # 확대행렬 [A | I] 생성
    augmented = np.hstack([A.astype(float), np.eye(n)])
    
    print(f"초기 확대행렬 [A | I]:")
    print(augmented)
    
    # 전진 소거
    for i in range(n):
        # 피벗팅 (필요한 경우)
        max_row = i + np.argmax(np.abs(augmented[i:, i]))
        if max_row != i:
            augmented[[i, max_row]] = augmented[[max_row, i]]
            print(f"\n행 {i+1}과 행 {max_row+1} 교환")
        
        # 피벗으로 나누기
        pivot = augmented[i, i]
        if abs(pivot) < 1e-10:
            raise ValueError("특이행렬입니다.")
        
        augmented[i] = augmented[i] / pivot
        print(f"\n행 {i+1}을 피벗 {pivot:.3f}로 나누기:")
        print(augmented)
        
        # 다른 행들에서 이 열을 0으로 만들기
        for j in range(n):
            if i != j:
                factor = augmented[j, i]
                augmented[j] = augmented[j] - factor * augmented[i]
        
        print(f"다른 행들에서 열 {i+1} 소거:")
        print(augmented)
    
    # 오른쪽 절반이 역행렬
    inverse = augmented[:, n:]
    return inverse

# 3×3 행렬로 테스트
test_matrix = np.array([[2, 1, 1],
                       [1, 3, 2],
                       [1, 0, 0]], dtype=float)

print(f"테스트 행렬:")
print(test_matrix)

if abs(np.linalg.det(test_matrix)) > 1e-10:
    inv_gauss_jordan = gauss_jordan_inverse(test_matrix)
    inv_numpy_test = np.linalg.inv(test_matrix)
    
    print(f"\n가우스-조던 결과:")
    print(inv_gauss_jordan)
    print(f"NumPy 결과:")
    print(inv_numpy_test)
    print(f"일치 여부: {np.allclose(inv_gauss_jordan, inv_numpy_test)}")

# 3. 선형시스템 해결
print("\n3. 선형시스템 해결")

# 3.1 직접 역행렬 vs solve 함수
print("\n3.1 성능 비교: 직접 역행렬 vs solve 함수")

# 시스템: Ax = b
A_system = np.random.rand(100, 100)
b_system = np.random.rand(100)

print(f"시스템 크기: {A_system.shape[0]}×{A_system.shape[1]}")

# 방법 1: 직접 역행렬 계산
start_time = time.time()
x_inv = np.linalg.inv(A_system) @ b_system
time_inv = time.time() - start_time

# 방법 2: solve 함수 사용
start_time = time.time()
x_solve = np.linalg.solve(A_system, b_system)
time_solve = time.time() - start_time

print(f"역행렬 방법: {time_inv:.6f}초")
print(f"solve 방법: {time_solve:.6f}초")
print(f"속도 향상: {time_inv/time_solve:.1f}배")
print(f"해의 일치도: {np.allclose(x_inv, x_solve)}")

# 정확도 비교
residual_inv = np.linalg.norm(A_system @ x_inv - b_system)
residual_solve = np.linalg.norm(A_system @ x_solve - b_system)

print(f"역행렬 방법 잔차: {residual_inv:.2e}")
print(f"solve 방법 잔차: {residual_solve:.2e}")

# 3.2 LU 분해
print("\n3.2 LU 분해")

A_lu = np.array([[4, 3, 2],
                 [3, 4, 1],
                 [2, 1, 3]], dtype=float)

print(f"원래 행렬 A:")
print(A_lu)

# LU 분해 수행
P, L, U = lu(A_lu)

print(f"\n순열행렬 P:")
print(P)
print(f"하삼각행렬 L:")
print(L)
print(f"상삼각행렬 U:")
print(U)

# 검증: PA = LU
PA = P @ A_lu
LU = L @ U

print(f"PA:")
print(PA)
print(f"LU:")
print(LU)
print(f"PA = LU 검증: {np.allclose(PA, LU)}")

# LU 분해를 이용한 선형시스템 해결
b_lu = np.array([1, 2, 3])

print(f"\n시스템: Ax = b, b = {b_lu}")

# 1단계: Ly = Pb 해결
Pb = P @ b_lu
y = solve_triangular(L, Pb, lower=True)

# 2단계: Ux = y 해결
x_lu = solve_triangular(U, y, lower=False)

print(f"1단계 (Ly = Pb): y = {y}")
print(f"2단계 (Ux = y): x = {x_lu}")

# 검증
x_direct = np.linalg.solve(A_lu, b_lu)
print(f"직접 해결: x = {x_direct}")
print(f"LU 해와 일치: {np.allclose(x_lu, x_direct)}")

# 4. 조건수와 수치적 안정성
print("\n4. 조건수와 수치적 안정성")

# 4.1 조건수 계산
print("\n4.1 조건수 계산")

# 잘 조건화된 행렬
well_conditioned = np.array([[2, 1],
                            [1, 2]])

# 병조건 행렬
ill_conditioned = np.array([[1, 1],
                           [1, 1.0001]])

matrices = [
    (well_conditioned, "잘 조건화된 행렬"),
    (ill_conditioned, "병조건 행렬")
]

for matrix, name in matrices:
    cond_num = np.linalg.cond(matrix)
    det_val = np.linalg.det(matrix)
    
    print(f"\n{name}:")
    print(matrix)
    print(f"조건수: {cond_num:.2e}")
    print(f"행렬식: {det_val:.2e}")
    
    if cond_num < 1e12:  # 머신 정밀도 고려
        print("✅ 수치적으로 안정")
    else:
        print("⚠️ 수치적으로 불안정")

# 4.2 섭동에 대한 민감도
print("\n4.2 섭동에 대한 민감도")

def test_perturbation_sensitivity(A, b, noise_level=1e-10):
    """섭동에 대한 민감도 테스트"""
    # 원래 해
    x_original = np.linalg.solve(A, b)
    
    # 우변에 작은 섭동 추가
    b_perturbed = b + noise_level * np.random.randn(*b.shape)
    x_perturbed = np.linalg.solve(A, b_perturbed)
    
    # 상대 오차 계산
    relative_error_b = np.linalg.norm(b_perturbed - b) / np.linalg.norm(b)
    relative_error_x = np.linalg.norm(x_perturbed - x_original) / np.linalg.norm(x_original)
    
    # 증폭 인수
    amplification = relative_error_x / relative_error_b
    
    return relative_error_b, relative_error_x, amplification

# 테스트
b_test = np.array([1, 1])

for matrix, name in matrices:
    rel_err_b, rel_err_x, amp = test_perturbation_sensitivity(matrix, b_test)
    cond_num = np.linalg.cond(matrix)
    
    print(f"\n{name} 섭동 테스트:")
    print(f"우변 상대오차: {rel_err_b:.2e}")
    print(f"해 상대오차: {rel_err_x:.2e}")
    print(f"증폭 인수: {amp:.2e}")
    print(f"조건수: {cond_num:.2e}")
    print(f"이론적 증폭 한계: ~{cond_num:.2e}")

# 5. 기하학적 해석
print("\n5. 기하학적 해석")

# 5.1 행렬식과 넓이/부피
print("\n5.1 행렬식과 넓이/부피")

def visualize_determinant_area():
    """행렬식의 기하학적 의미 시각화"""
    # 2×2 행렬 정의
    A = np.array([[3, 1],
                  [1, 2]])
    
    det_A = np.linalg.det(A)
    
    # 단위 정사각형의 꼭짓점
    unit_square = np.array([[0, 1, 1, 0, 0],
                           [0, 0, 1, 1, 0]])
    
    # 변환된 평행사변형
    transformed = A @ unit_square
    
    # 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # 원래 단위정사각형
    ax1.plot(unit_square[0], unit_square[1], 'b-', linewidth=2, label='단위정사각형')
    ax1.fill(unit_square[0], unit_square[1], alpha=0.3, color='blue')
    ax1.set_xlim(-0.5, 1.5)
    ax1.set_ylim(-0.5, 1.5)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.set_title('원래 도형 (넓이 = 1)')
    ax1.legend()
    
    # 변환된 평행사변형
    ax2.plot(transformed[0], transformed[1], 'r-', linewidth=2, label='변환된 평행사변형')
    ax2.fill(transformed[0], transformed[1], alpha=0.3, color='red')
    ax2.set_xlim(-1, 5)
    ax2.set_ylim(-1, 4)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.set_title(f'변환된 도형 (넓이 = |det(A)| = {abs(det_A):.1f})')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()
    
    print(f"변환 행렬 A:")
    print(A)
    print(f"det(A) = {det_A}")
    print(f"넓이 변화: 1 → {abs(det_A)}")

visualize_determinant_area()

# 5.2 역변환 시각화
print("\n5.2 역변환 시각화")

def visualize_inverse_transformation():
    """역변환의 기하학적 의미 시각화"""
    # 회전 + 스케일링 변환
    theta = np.pi/6  # 30도
    scale_x, scale_y = 2, 0.5
    
    # 변환 행렬
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]])
    S = np.array([[scale_x, 0],
                  [0, scale_y]])
    A = S @ R
    
    # 역변환 행렬
    A_inv = np.linalg.inv(A)
    
    # 테스트 도형 (원)
    t = np.linspace(0, 2*np.pi, 100)
    circle = np.array([np.cos(t), np.sin(t)])
    
    # 변환 적용
    transformed = A @ circle
    back_transformed = A_inv @ transformed
    
    # 시각화
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 원래 도형
    axes[0].plot(circle[0], circle[1], 'b-', linewidth=2, label='원래 원')
    axes[0].set_xlim(-3, 3)
    axes[0].set_ylim(-3, 3)
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title('원래 도형')
    axes[0].legend()
    
    # 변환된 도형
    axes[1].plot(transformed[0], transformed[1], 'r-', linewidth=2, label='변환된 타원')
    axes[1].set_xlim(-3, 3)
    axes[1].set_ylim(-3, 3)
    axes[1].set_aspect('equal')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_title('A로 변환')
    axes[1].legend()
    
    # 역변환된 도형
    axes[2].plot(back_transformed[0], back_transformed[1], 'g-', linewidth=2, label='역변환된 원')
    axes[2].plot(circle[0], circle[1], 'b--', alpha=0.5, label='원래 원')
    axes[2].set_xlim(-3, 3)
    axes[2].set_ylim(-3, 3)
    axes[2].set_aspect('equal')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_title('A⁻¹로 역변환')
    axes[2].legend()
    
    plt.tight_layout()
    plt.show()
    
    print(f"변환 행렬 A:")
    print(A)
    print(f"역변환 행렬 A⁻¹:")
    print(A_inv)
    print(f"A × A⁻¹ = I 검증: {np.allclose(A @ A_inv, np.eye(2))}")

visualize_inverse_transformation()

# 6. 실제 응용: 선형 회귀
print("\n6. 실제 응용: 선형 회귀")

# 6.1 정규방정식을 이용한 선형 회귀
print("\n6.1 정규방정식을 이용한 선형 회귀")

# 가상 데이터 생성
np.random.seed(42)
n_samples = 50
x = np.linspace(0, 2, n_samples)
y_true = 2 * x + 1  # 진짜 관계: y = 2x + 1
y = y_true + 0.3 * np.random.randn(n_samples)  # 노이즈 추가

# 설계 행렬 X (절편항 포함)
X = np.column_stack([np.ones(n_samples), x])

print(f"데이터 크기: {n_samples}개 샘플")
print(f"설계 행렬 X 크기: {X.shape}")

# 정규방정식: β = (X^T X)^(-1) X^T y
XTX = X.T @ X
XTy = X.T @ y

print(f"X^T X:")
print(XTX)
print(f"det(X^T X) = {np.linalg.det(XTX):.3f}")
print(f"cond(X^T X) = {np.linalg.cond(XTX):.3f}")

# 역행렬 방법
beta_inv = np.linalg.inv(XTX) @ XTy

# solve 방법  
beta_solve = np.linalg.solve(XTX, XTy)

# NumPy의 lstsq (최소제곱법)
beta_lstsq, residuals, rank, s = np.linalg.lstsq(X, y, rcond=None)

print(f"\n회귀 계수:")
print(f"역행렬 방법: β = [{beta_inv[0]:.3f}, {beta_inv[1]:.3f}]")
print(f"solve 방법: β = [{beta_solve[0]:.3f}, {beta_solve[1]:.3f}]")
print(f"lstsq 방법: β = [{beta_lstsq[0]:.3f}, {beta_lstsq[1]:.3f}]")
print(f"참값: β = [1.000, 2.000]")

# 예측
y_pred = X @ beta_solve

# 시각화
plt.figure(figsize=(10, 6))
plt.scatter(x, y, alpha=0.6, label='관측 데이터')
plt.plot(x, y_true, 'g-', linewidth=2, label='참값: y = 2x + 1')
plt.plot(x, y_pred, 'r-', linewidth=2, label=f'예측: y = {beta_solve[1]:.2f}x + {beta_solve[0]:.2f}')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True, alpha=0.3)
plt.title('선형 회귀: 정규방정식 방법')
plt.show()

# 성능 평가
mse = np.mean((y - y_pred)**2)
r_squared = 1 - np.sum((y - y_pred)**2) / np.sum((y - np.mean(y))**2)

print(f"\n성능 평가:")
print(f"MSE: {mse:.4f}")
print(f"R²: {r_squared:.4f}")

# 7. 특이행렬과 의사역행렬
print("\n7. 특이행렬과 의사역행렬")

# 7.1 특이행렬 예시
print("\n7.1 특이행렬 처리")

# 특이행렬 생성 (계수가 부족한 행렬)
singular_matrix = np.array([[1, 2, 3],
                           [2, 4, 6],
                           [1, 2, 3]])

print(f"특이행렬:")
print(singular_matrix)
print(f"det = {np.linalg.det(singular_matrix):.2e}")
print(f"rank = {np.linalg.matrix_rank(singular_matrix)}")

# 의사역행렬 계산
pseudo_inv = np.linalg.pinv(singular_matrix)

print(f"\n의사역행렬:")
print(pseudo_inv)

# 검증: A × A⁺ × A = A
verification = singular_matrix @ pseudo_inv @ singular_matrix
print(f"A × A⁺ × A:")
print(verification)
print(f"A = A × A⁺ × A 성립: {np.allclose(singular_matrix, verification)}")

# 7.2 과결정 시스템 (overdetermined system)
print("\n7.2 과결정 시스템")

# m > n인 시스템 (방정식이 미지수보다 많음)
A_over = np.random.rand(6, 3)  # 6개 방정식, 3개 미지수
x_true = np.array([1, 2, 3])
b_over = A_over @ x_true + 0.1 * np.random.randn(6)  # 약간의 노이즈

print(f"과결정 시스템: {A_over.shape[0]}개 방정식, {A_over.shape[1]}개 미지수")

# 최소제곱해
x_lstsq = np.linalg.lstsq(A_over, b_over, rcond=None)[0]

# 정규방정식으로도 계산
x_normal = np.linalg.solve(A_over.T @ A_over, A_over.T @ b_over)

print(f"참값: x = {x_true}")
print(f"최소제곱해: x = {x_lstsq}")
print(f"정규방정식해: x = {x_normal}")
print(f"일치 여부: {np.allclose(x_lstsq, x_normal)}")

# 잔차
residual = A_over @ x_lstsq - b_over
print(f"잔차 노름: {np.linalg.norm(residual):.4f}")

# 8. 성능 최적화
print("\n8. 성능 최적화")

# 8.1 다양한 분해 방법 성능 비교
print("\n8.1 분해 방법 성능 비교")

def benchmark_decompositions(size=200):
    """다양한 분해 방법의 성능 비교"""
    A = np.random.rand(size, size)
    b = np.random.rand(size)
    
    methods = {
        "직접 역행렬": lambda: np.linalg.inv(A) @ b,
        "LU 분해": lambda: solve(*lu(A, permute_l=True), b),
        "일반 solve": lambda: np.linalg.solve(A, b),
        "scipy solve": lambda: solve(A, b)
    }
    
    results = {}
    
    for name, method in methods.items():
        try:
            # 워밍업
            _ = method()
            
            # 측정
            start = time.time()
            solution = method()
            elapsed = time.time() - start
            
            # 정확도 확인
            residual = np.linalg.norm(A @ solution - b)
            
            results[name] = (elapsed, residual)
            print(f"{name}: {elapsed:.4f}초, 잔차: {residual:.2e}")
            
        except Exception as e:
            print(f"{name}: 오류 - {e}")
    
    return results

benchmark_results = benchmark_decompositions()

# 9. 종합 분석 함수
print("\n9. 종합 분석 함수")

def comprehensive_matrix_analysis(A, name="행렬"):
    """행렬의 종합적 분석"""
    print(f"\n=== {name} 종합 분석 ===")
    
    print(f"크기: {A.shape}")
    
    if A.shape[0] == A.shape[1]:  # 정사각행렬인 경우
        det_val = np.linalg.det(A)
        rank_val = np.linalg.matrix_rank(A)
        
        print(f"행렬식: {det_val:.6f}")
        print(f"계수(rank): {rank_val}")
        
        # 특이성 확인
        if abs(det_val) < 1e-10:
            print("⚠️ 특이행렬 (역행렬 존재하지 않음)")
            
            # 의사역행렬
            pinv = np.linalg.pinv(A)
            print(f"의사역행렬 계산 완료")
            
        else:
            print("✅ 비특이행렬 (역행렬 존재)")
            
            # 조건수
            cond_num = np.linalg.cond(A)
            print(f"조건수: {cond_num:.2e}")
            
            if cond_num < 1e12:
                print("✅ 수치적으로 안정")
            else:
                print("⚠️ 병조건 (수치적으로 불안정)")
            
            # 역행렬
            try:
                inv_A = np.linalg.inv(A)
                verification = np.allclose(A @ inv_A, np.eye(A.shape[0]))
                print(f"역행렬 검증: {'✅' if verification else '❌'}")
            except:
                print("❌ 역행렬 계산 실패")
        
        # 대칭성 확인
        is_symmetric = np.allclose(A, A.T)
        print(f"대칭성: {'✅' if is_symmetric else '❌'}")
        
        # 직교성 확인 (정사각행렬인 경우)
        if A.shape[0] == A.shape[1]:
            is_orthogonal = np.allclose(A @ A.T, np.eye(A.shape[0]))
            print(f"직교성: {'✅' if is_orthogonal else '❌'}")
    
    else:
        print("직사각행렬")
        rank_val = np.linalg.matrix_rank(A)
        print(f"계수(rank): {rank_val}")
    
    # 기본 통계
    print(f"최대값: {np.max(A):.3f}")
    print(f"최소값: {np.min(A):.3f}")
    print(f"평균: {np.mean(A):.3f}")
    print(f"표준편차: {np.std(A):.3f}")

# 다양한 행렬 분석
test_matrices = [
    (np.array([[2, 1], [1, 3]]), "대칭 양정치 행렬"),
    (np.array([[1, 1], [1, 1.0001]]), "병조건 행렬"),
    (np.array([[1, 0], [0, 1]]), "단위행렬"),
    (np.array([[0, 1], [-1, 0]]), "반대칭 행렬"),
    (np.random.rand(4, 3), "직사각행렬")
]

for matrix, name in test_matrices:
    comprehensive_matrix_analysis(matrix, name)

print("\n=== Day 6 실습 완료! ===")
print("핵심 개념 정리:")
print("1. 행렬식 = 부피 변화율, det(A) ≠ 0 ⟺ 역행렬 존재")
print("2. 역행렬 계산: 가우스-조던 > 수반행렬법")
print("3. 선형시스템: solve() > 직접 역행렬")
print("4. LU 분해: 효율적이고 안정적")
print("5. 조건수: 수치적 안정성의 척도")
print("6. 의사역행렬: 특이행렬의 해결책")

print("\n내일은 Week 1의 종합 프로젝트를 진행하겠습니다!")

# 과제
print("\n=== 과제 ===")
print("1. 4×4 행렬의 행렬식을 여인수 전개로 계산해보세요")
print("2. 조건수가 매우 큰 행렬을 만들고 수치적 문제를 관찰해보세요")
print("3. 간단한 2차 곡선 회전 문제를 역행렬로 해결해보세요")