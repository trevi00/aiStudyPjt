# Day 46: 고급 행렬 분해 기법 (Advanced Matrix Decompositions)
## Advanced Linear Algebra: Comprehensive Matrix Factorization Theory

### 개요
행렬 분해(Matrix Decomposition)는 복잡한 행렬을 **구조적으로 더 간단한 행렬들의 곱**으로 표현하는 핵심 기법입니다. 이전에 다룬 SVD를 넘어서, **극분해(Polar Decomposition)**, **슈르 분해(Schur Decomposition)**, **조던 표준형(Jordan Normal Form)**, **촐레스키 분해(Cholesky Decomposition)**, **LDL 분해**, **헤센베르크 분해(Hessenberg Decomposition)** 등 고급 분해 기법들을 다룹니다. 이들은 수치해석, 최적화, 제어이론, 신호처리, 양자역학 등에서 행렬의 **구조적 특성**을 활용한 효율적 계산과 깊은 이론적 통찰을 제공합니다.

---

## 1. 극분해 (Polar Decomposition)

### 1.1 극분해의 정의

**정리 1.1** (극분해): 임의의 복소행렬 $A \in \mathbb{C}^{m \times n}$에 대해 다음과 같은 **유일한** 분해가 존재합니다:

#### 우극분해 (Right Polar Decomposition)
$$A = UP$$

#### 좌극분해 (Left Polar Decomposition)  
$$A = QU$$

여기서:
- $U \in \mathbb{C}^{m \times n}$: **부분등거리행렬** (partial isometry)
- $P \in \mathbb{C}^{n \times n}$: **양반정치 에르미트 행렬** ($P \geq 0$, $P^* = P$)
- $Q \in \mathbb{C}^{m \times m}$: **양반정치 에르미트 행렬** ($Q \geq 0$, $Q^* = Q$)

### 1.2 SVD와의 관계

$A$의 SVD가 $A = U_0 \Sigma V_0^*$일 때:

#### 우극분해 구성
- $U = U_0 V_0^*$ (부분등거리행렬)
- $P = V_0 \Sigma V_0^*$ (양반정치)

#### 좌극분해 구성
- $U = U_0 V_0^*$ (동일)
- $Q = U_0 \Sigma U_0^*$ (양반정치)

### 1.3 기하학적 해석

극분해는 선형변환을 **변형 + 회전**으로 분해합니다:

**우극분해**: $A = UP$
1. **변형**: $P$에 의한 스트레칭/압축 (고유벡터 방향)
2. **회전**: $U$에 의한 등거리 변환

**좌극분해**: $A = QU$  
1. **회전**: $U$에 의한 등거리 변환
2. **변형**: $Q$에 의한 스트레칭/압축

### 1.4 양반정치 부분의 성질

**정리 1.2**: 극분해에서 양반정치 부분들은:
- $P = \sqrt{A^* A}$ (행렬의 제곱근)
- $Q = \sqrt{AA^*}$ 
- $P$와 $Q$는 **유일하게** 결정됩니다.

**증명**: $A = UP$에서 $A^* A = P U^* U P = P^2$ (부분등거리 성질에 의해). 
양반정치 행렬의 제곱근은 유일하므로 $P = \sqrt{A^* A}$ □

---

## 2. 슈르 분해 (Schur Decomposition)

### 2.1 슈르 정리

**정리 2.1** (슈르 분해): 임의의 정방행렬 $A \in \mathbb{C}^{n \times n}$에 대해 유니타리 행렬 $Q \in \mathbb{C}^{n \times n}$가 존재하여:

$$A = QTQ^*$$

여기서 $T$는 **상삼각행렬**이고, $T$의 대각원소들은 $A$의 고유값들입니다.

### 2.2 실슈르 분해 (Real Schur Decomposition)

**정리 2.2**: 실행렬 $A \in \mathbb{R}^{n \times n}$에 대해 직교행렬 $Q \in \mathbb{R}^{n \times n}$가 존재하여:

$$A = QTQ^T$$

여기서 $T$는 **준상삼각행렬** (quasi-upper triangular):
- 대각원소: 실고유값
- $2 \times 2$ 대각블록: 복소켤레 고유값 쌍

### 2.3 슈르 분해의 계산

**QR 알고리즘**을 이용한 계산:

1. **헤센베르크 축약**: $A \to H$ (상헤센베르크 형태)
2. **QR 반복**: $H_k = Q_k R_k$, $H_{k+1} = R_k Q_k$
3. **수렴**: $H_k \to T$ (상삼각)

### 2.4 응용: 행렬함수 계산

슈르 분해를 이용한 행렬함수 $f(A)$ 계산:

$$f(A) = Q f(T) Q^*$$

여기서 $f(T)$는 상삼각행렬이므로 **재귀적 계산** 가능:

$$[f(T)]_{ij} = \begin{cases}
f(\lambda_i) & \text{if } i = j \\
\frac{T_{ij}[f(T_{jj}) - f(T_{ii})]}{T_{jj} - T_{ii}} & \text{if } i < j \text{ and } T_{ii} \neq T_{jj}
\end{cases}$$

---

## 3. 조던 표준형 (Jordan Normal Form)

### 3.1 조던 블록

**조던 블록**: 고유값 $\lambda$에 대한 $k \times k$ 조던 블록:

$$J_k(\lambda) = \begin{pmatrix}
\lambda & 1 & 0 & \cdots & 0 \\
0 & \lambda & 1 & \cdots & 0 \\
\vdots & \vdots & \ddots & \ddots & \vdots \\
0 & 0 & \cdots & \lambda & 1 \\
0 & 0 & \cdots & 0 & \lambda
\end{pmatrix}$$

### 3.2 조던 표준형 정리

**정리 3.1**: 임의의 정방행렬 $A \in \mathbb{C}^{n \times n}$에 대해 가역행렬 $P$가 존재하여:

$$A = PJP^{-1}$$

여기서 $J$는 **조던 표준형**:

$$J = \begin{pmatrix}
J_{k_1}(\lambda_1) & & & \\
& J_{k_2}(\lambda_2) & & \\
& & \ddots & \\
& & & J_{k_r}(\lambda_r)
\end{pmatrix}$$

### 3.3 조던 표준형의 유일성

**정리 3.2**: 조던 표준형에서 조던 블록들의 크기와 고유값들의 배치는 **유일합니다** (순서 제외).

### 3.4 일반화 고유벡터

고유값 $\lambda$에 대한 **일반화 고유벡터**:

$$(A - \lambda I)^k v = 0 \text{ but } (A - \lambda I)^{k-1} v \neq 0$$

**계수**: $k$는 벡터 $v$의 **계수(index)**

### 3.5 최소다항식과의 관계

**정리 3.3**: 행렬 $A$의 최소다항식은:

$$m_A(x) = \prod_i (x - \lambda_i)^{s_i}$$

여기서 $s_i$는 고유값 $\lambda_i$에 대한 **가장 큰 조던 블록의 크기**입니다.

---

## 4. 촐레스키 분해 (Cholesky Decomposition)

### 4.1 촐레스키 분해 정리

**정리 4.1**: 양정치 행렬 $A \in \mathbb{R}^{n \times n}$ ($A > 0$)에 대해 유일한 하삼각행렬 $L$이 존재하여:

$$A = LL^T$$

여기서 $L$의 대각원소들은 모두 양수입니다.

### 4.2 LDL 분해

**정리 4.2**: 대칭행렬 $A \in \mathbb{R}^{n \times n}$에 대해:

$$A = LDL^T$$

여기서:
- $L$: 대각원소가 1인 하삼각행렬
- $D$: 대각행렬

**관계**: 촐레스키 분해와 LDL 분해는 $L_{\text{Chol}} = L\sqrt{D}$로 연결됩니다.

### 4.3 Pivoting을 통한 일반화

**LDLT 분해 with Pivoting**:

$$PAP^T = LDL^T$$

여기서 $P$는 **순열행렬**로, 수치적 안정성을 위한 pivoting을 나타냅니다.

### 4.4 계산 알고리즘

**외적 형태 알고리즘**:
```
for k = 1 to n:
    L[k,k] = sqrt(A[k,k] - sum(L[k,1:k-1]^2))
    for i = k+1 to n:
        L[i,k] = (A[i,k] - sum(L[i,1:k-1] * L[k,1:k-1])) / L[k,k]
```

**시간복잡도**: $O(n^3/3)$ (LU 분해의 절반)

---

## 5. 헤센베르크 분해 (Hessenberg Decomposition)

### 5.1 헤센베르크 행렬

**상헤센베르크 행렬**: $H_{ij} = 0$ for $i > j + 1$

$$H = \begin{pmatrix}
* & * & * & * \\
* & * & * & * \\
0 & * & * & * \\
0 & 0 & * & *
\end{pmatrix}$$

**하헤센베르크 행렬**: $H_{ij} = 0$ for $i < j - 1$

### 5.2 헤센베르크 분해 정리

**정리 5.1**: 임의의 정방행렬 $A \in \mathbb{C}^{n \times n}$에 대해 유니타리 행렬 $Q$가 존재하여:

$$A = QHQ^*$$

여기서 $H$는 상헤센베르크 행렬입니다.

### 5.3 하우스홀더 변환을 이용한 계산

**알고리즘**:
1. 첫 번째 열 아래 부분을 0으로 만드는 하우스홀더 변환 적용
2. 두 번째 열의 두 번째 원소 아래 부분을 0으로 만듦
3. 이 과정을 반복

**장점**: 
- QR 알고리즘의 전처리로 사용
- 고유값 계산의 효율성 크게 증대

---

## 6. 특이값 분해의 일반화

### 6.1 일반화 특이값 분해 (GSVD)

두 행렬 $A \in \mathbb{R}^{m \times n}$, $B \in \mathbb{R}^{p \times n}$에 대해:

$$A = U \Sigma_1 [0 \quad R] Q^T$$
$$B = V \Sigma_2 [0 \quad R] Q^T$$

여기서:
- $U, V, Q$: 직교행렬
- $\Sigma_1, \Sigma_2$: 대각행렬
- $R$: 상삼각행렬

### 6.2 CS 분해 (Cosine-Sine Decomposition)

블록 행렬에 대한 분해:

$$\begin{pmatrix} A \\ B \end{pmatrix} = \begin{pmatrix} U_1 & \\ & U_2 \end{pmatrix} \begin{pmatrix} C \\ S \end{pmatrix} V^T$$

여기서 $C^2 + S^2 = I$ (코사인-사인 관계)

---

## 7. 희소행렬 분해

### 7.1 희소 LU 분해

**Fill-in 최소화**: 분해 과정에서 생성되는 0이 아닌 원소들을 최소화

**순서 정렬 방법**:
- **Minimum Degree**: 차수가 가장 작은 노드부터 제거
- **Nested Dissection**: 그래프를 재귀적으로 분할
- **Approximate Minimum Fill**: 근사적 fill-in 최소화

### 7.2 희소 QR 분해

**다중 프론탈 방법** (Multifrontal Method):
- 제거 트리(elimination tree) 구성
- 각 노드에서 부분 QR 분해 수행
- 병렬 처리 가능

### 7.3 불완전 분해 (Incomplete Factorization)

**ILU(k)**: $k$-레벨 fill-in을 허용하는 불완전 LU 분해
**ILUT**: 임계값 기반 불완전 분해

**용도**: 반복법의 전처리자로 사용

---

## 8. 랜덤화 행렬 분해

### 8.1 랜덤화 SVD

**알고리즘**:
1. **랜덤 스케칭**: $Y = A\Omega$ ($\Omega$: 랜덤 행렬)
2. **QR 분해**: $Y = QR$
3. **투영**: $B = Q^T A$
4. **SVD**: $B = \tilde{U}\Sigma V^T$
5. **복원**: $U = Q\tilde{U}$

**장점**: $O(mn\log k)$ 시간에 상위 $k$개 특이값 근사

### 8.2 랜덤화 저계수 근사

**Johnson-Lindenstrauss** 보조정리 활용:
- 고차원 데이터를 저차원으로 매핑
- 거리 보존 성질 유지
- 빠른 변환 행렬 구성

---

## 9. 텐서 분해와의 연결

### 9.1 고차 특이값 분해 (HOSVD)

3차 텐서 $\mathcal{T} \in \mathbb{R}^{I \times J \times K}$에 대해:

$$\mathcal{T} = \mathcal{S} \times_1 U^{(1)} \times_2 U^{(2)} \times_3 U^{(3)}$$

여기서 $U^{(i)}$들은 각 모드의 직교행렬입니다.

### 9.2 CP 분해 (CANDECOMP/PARAFAC)

$$\mathcal{T} = \sum_{r=1}^R \lambda_r \mathbf{a}_r \circ \mathbf{b}_r \circ \mathbf{c}_r$$

**외적의 합** 형태로 텐서 분해

---

## 10. 수치적 고려사항

### 10.1 분해별 수치적 안정성

| 분해 방법 | 안정성 | 조건 | 비고 |
|----------|--------|------|------|
| LU | 불안정 | pivoting 필요 | $O(n^3)$ |
| QR | 안정 | 항상 | $O(mn^2)$ |
| SVD | 매우 안정 | 항상 | $O(mn^2)$ |
| Cholesky | 안정 | 양정치 | $O(n^3/3)$ |
| Schur | 안정 | QR 기반 | $O(n^3)$ |

### 10.2 조건수와 perturbation 분석

**Perturbation bound**: 입력의 작은 변화가 분해 결과에 미치는 영향

**조건수**: $\kappa(A) = \|A\| \|A^{-1}\|$

**후진 안정성**: 계산된 분해가 약간 perturbation된 원래 행렬의 정확한 분해

---

## 11. 병렬 행렬 분해

### 11.1 분산 메모리 알고리즘

**ScaLAPACK**: 병렬 선형대수 라이브러리
- 2D 블록 순환 분포
- PBLAS (Parallel BLAS) 기반

### 11.2 GPU 가속

**MAGMA**: GPU 가속 선형대수
- CPU-GPU 하이브리드 알고리즘
- 대용량 행렬 처리

**cuSOLVER**: NVIDIA의 GPU 솔버
- 배치 처리 지원
- 스트림 기반 병렬 처리

---

## 12. 응용 분야

### 12.1 최적화에서의 응용

**내부점 방법**: 촐레스키 분해를 이용한 뉴턴 시스템 해결
**준뉴턴 방법**: BFGS 업데이트에서 촐레스키 분해 활용

### 12.2 제어 이론

**Riccati 방정식**: 슈르 분해를 이용한 안정해 계산
**Kalman 필터**: 촐레스키 분해를 이용한 수치적 안정성

### 12.3 신호처리

**스펙트럼 분석**: 고유값 분해를 이용한 주파수 추정
**적응 필터링**: QR 분해를 이용한 RLS 알고리즘

### 12.4 머신러닝

**PCA**: SVD를 이용한 주성분 분석
**NMF**: 비음수 행렬 분해
**딥러닝**: 가중치 행렬의 저계수 근사

---

## 13. 특수 구조 행렬 분해

### 13.1 대역행렬 (Banded Matrix)

**LU 분해**: $O(nb^2)$ 시간 ($b$: 대역폭)
**촐레스키 분해**: $O(nb^2/2)$ 시간

### 13.2 토플리츠 행렬 (Toeplitz Matrix)

**Levinson-Durbin 알고리즘**: $O(n^2)$ 시간
**분할 정복 방법**: $O(n \log^2 n)$ 시간

### 13.3 순환행렬 (Circulant Matrix)

**FFT 기반 분해**: $O(n \log n)$ 시간
**고유값**: DFT의 계수들

---

## 14. 근사 분해 방법

### 14.1 CUR 분해

$$A \approx CUR$$

여기서:
- $C$: $A$의 선택된 열들
- $R$: $A$의 선택된 행들  
- $U$: 연결 행렬

**해석가능성**: 원본 데이터의 부분집합 사용

### 14.2 Interpolative 분해

$$A \approx A[:, J] \cdot T$$

여기서 $J$는 선택된 열 인덱스, $T$는 보간 행렬

---

## 15. 현대적 발전

### 15.1 구조화 행렬 학습

**딥러닝에서의 구조화**: 
- 저계수 제약
- 희소성 정규화
- 텐서 분해 기반 압축

### 15.2 양자 행렬 분해

**양자 SVD**: 양자 컴퓨터에서의 특이값 분해
**HHL 알고리즘**: 양자 선형시스템 해결

### 15.3 연합학습에서의 분산 분해

**프라이버시 보존**: 데이터를 공유하지 않고 분해
**통신 효율성**: 최소한의 정보 교환

---

## 결론

고급 행렬 분해는 **선형대수의 가장 강력한 도구들**입니다.

**이론적 중요성**:
- 행렬 구조의 깊은 이해
- 고유값 문제의 통합적 접근
- 기하학적 변환의 분해

**계산적 중요성**:
- 효율적 알고리즘 설계
- 수치적 안정성 보장
- 병렬화와 최적화

**응용적 가치**:
- 최적화와 제어 이론
- 신호처리와 데이터 분석
- 머신러닝과 딥러닝
- 양자 계산과 현대 물리학

각 분해 방법은 **특정 구조나 성질**을 활용하여 계산의 효율성과 수치적 안정성을 달성합니다. 문제의 특성에 맞는 적절한 분해 방법을 선택하는 것이 성공적인 수치 계산의 핵심입니다.

다음 Day 47에서는 **텐서와 다중선형대수**를 통해 행렬 개념을 고차원으로 확장하며, 현대 딥러닝과 다차원 데이터 분석의 수학적 기초를 탐구할 것입니다.