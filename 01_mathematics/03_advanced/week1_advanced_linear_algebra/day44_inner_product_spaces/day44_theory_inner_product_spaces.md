# Day 44: 내적공간과 정규직교기저 (Inner Product Spaces and Orthonormal Bases)
## Advanced Linear Algebra: Geometric Structure in Vector Spaces

### 개요
내적공간(Inner Product Space)은 벡터 공간에 **기하학적 구조**를 추가한 것으로, 길이(노름), 각도, 직교성 등의 개념을 추상적인 벡터 공간에서 다룰 수 있게 합니다. 이는 함수해석학, 양자역학, 신호처리, 머신러닝 등에서 핵심적인 역할을 하며, 특히 **힐베르트 공간**(Hilbert Space)의 이론적 토대가 됩니다. 무한차원으로 확장하면 연속함수, 확률분포, 신호 등을 기하학적으로 분석할 수 있습니다.

---

## 1. 내적공간의 정의와 성질

### 1.1 내적의 공리적 정의

**정의**: 실벡터 공간 $V$에서 **내적(Inner Product)**은 함수 $\langle \cdot, \cdot \rangle : V \times V \to \mathbb{R}$로 다음을 만족:

#### 내적의 공리
1. **양정치성 (Positive Definiteness)**: 
   $$\langle v, v \rangle \geq 0 \text{ for all } v \in V$$
   $$\langle v, v \rangle = 0 \Leftrightarrow v = 0$$

2. **대칭성 (Symmetry)**:
   $$\langle u, v \rangle = \langle v, u \rangle \text{ for all } u, v \in V$$

3. **첫 번째 인수의 선형성 (Linearity in First Argument)**:
   $$\langle au + bw, v \rangle = a\langle u, v \rangle + b\langle w, v \rangle$$
   for all $a, b \in \mathbb{R}$ and $u, v, w \in V$

**복소수체**에서는 **에르미트 내적(Hermitian Inner Product)**을 사용:
$$\langle u, v \rangle = \overline{\langle v, u \rangle}$$

### 1.2 내적에서 유도되는 개념들

#### 노름 (Norm)
$$\|v\| = \sqrt{\langle v, v \rangle}$$

#### 단위벡터 (Unit Vector)
$$\|v\| = 1$$

#### 거리 (Distance)
$$d(u, v) = \|u - v\| = \sqrt{\langle u - v, u - v \rangle}$$

#### 각도 (Angle)
$$\cos \theta = \frac{\langle u, v \rangle}{\|u\| \|v\|}$$

### 1.3 기본적인 부등식들

#### 코시-슈바르츠 부등식 (Cauchy-Schwarz Inequality)
**정리 1.1**: 내적공간에서 모든 $u, v \in V$에 대해:
$$|\langle u, v \rangle| \leq \|u\| \|v\|$$

등호는 $u$와 $v$가 **선형종속**일 때 성립합니다.

**증명**: $t \in \mathbb{R}$에 대해 함수 $f(t) = \|u + tv\|^2$를 고려하면:
$$f(t) = \langle u + tv, u + tv \rangle = \|u\|^2 + 2t\langle u, v \rangle + t^2\|v\|^2$$

$f(t) \geq 0$이므로 판별식 $D \leq 0$:
$$D = 4\langle u, v \rangle^2 - 4\|u\|^2\|v\|^2 \leq 0$$
따라서 $|\langle u, v \rangle|^2 \leq \|u\|^2\|v\|^2$ □

#### 삼각부등식 (Triangle Inequality)
**정리 1.2**: 
$$\|u + v\| \leq \|u\| + \|v\|$$

**증명**: 
$$\|u + v\|^2 = \|u\|^2 + 2\langle u, v \rangle + \|v\|^2$$
코시-슈바르츠에 의해:
$$\leq \|u\|^2 + 2|\langle u, v \rangle| + \|v\|^2 \leq \|u\|^2 + 2\|u\|\|v\| + \|v\|^2 = (\|u\| + \|v\|)^2$$

#### 평행사변형 법칙 (Parallelogram Law)
**정리 1.3**:
$$\|u + v\|^2 + \|u - v\|^2 = 2(\|u\|^2 + \|v\|^2)$$

---

## 2. 직교성과 직교여집합

### 2.1 직교성의 정의

**정의**: 벡터 $u, v \in V$가 **직교(orthogonal)**한다면:
$$\langle u, v \rangle = 0$$
기호로 $u \perp v$

### 2.2 직교집합과 직교기저

**정의**: 집합 $S = \{v_1, v_2, \ldots, v_k\}$가 **직교집합(orthogonal set)**이라면:
- $v_i \neq 0$ for all $i$
- $\langle v_i, v_j \rangle = 0$ for all $i \neq j$

**정규직교집합(orthonormal set)**이라면:
- 직교집합이면서
- $\|v_i\| = 1$ for all $i$

**정리 2.1**: 직교집합은 선형독립입니다.

**증명**: $c_1v_1 + c_2v_2 + \cdots + c_kv_k = 0$이라 하고, 양변에 $v_i$와의 내적을 취하면:
$$\langle c_1v_1 + \cdots + c_kv_k, v_i \rangle = \langle 0, v_i \rangle = 0$$
$$c_i\langle v_i, v_i \rangle = 0$$
$v_i \neq 0$이므로 $c_i = 0$ □

### 2.3 직교여집합 (Orthogonal Complement)

**정의**: 부분공간 $W \subset V$에 대해 **직교여집합**은:
$$W^\perp = \{v \in V : \langle v, w \rangle = 0 \text{ for all } w \in W\}$$

**정리 2.2**: $W^\perp$는 $V$의 부분공간입니다.

**정리 2.3**: 유한차원에서:
1. $(W^\perp)^\perp = W$
2. $\dim(W) + \dim(W^\perp) = \dim(V)$
3. $V = W \oplus W^\perp$ (직교직합)

---

## 3. 그람-슈미트 정규직교화 과정

### 3.1 알고리즘

선형독립인 벡터들 $\{v_1, v_2, \ldots, v_k\}$로부터 정규직교 벡터들 $\{u_1, u_2, \ldots, u_k\}$를 구성:

**Step 1**: $u_1 = \frac{v_1}{\|v_1\|}$

**Step 2**: 
$$w_2 = v_2 - \langle v_2, u_1 \rangle u_1$$
$$u_2 = \frac{w_2}{\|w_2\|}$$

**Step k**: 
$$w_k = v_k - \sum_{i=1}^{k-1} \langle v_k, u_i \rangle u_i$$
$$u_k = \frac{w_k}{\|w_k\|}$$

### 3.2 기하학적 해석

각 단계에서 $v_k$를 이전에 구성된 정규직교 부분공간 $\text{Span}\{u_1, \ldots, u_{k-1}\}$에 **직교 투영**한 후, 그 **수직 성분**을 정규화합니다.

### 3.3 QR 분해

그람-슈미트 과정은 **QR 분해**를 제공합니다:
$$A = QR$$

여기서:
- $A = [v_1 | v_2 | \cdots | v_k]$ (원래 벡터들)
- $Q = [u_1 | u_2 | \cdots | u_k]$ (정규직교 벡터들)
- $R$은 **상삼각행렬**:

$$R = \begin{pmatrix}
\|v_1\| & \langle v_2, u_1 \rangle & \langle v_3, u_1 \rangle & \cdots \\
0 & \|w_2\| & \langle v_3, u_2 \rangle & \cdots \\
0 & 0 & \|w_3\| & \cdots \\
\vdots & \vdots & \vdots & \ddots
\end{pmatrix}$$

---

## 4. 직교투영과 최소제곱 근사

### 4.1 직교투영 정리

**정리 4.1**: $W$가 $V$의 유한차원 부분공간이고 $\{u_1, u_2, \ldots, u_k\}$가 $W$의 정규직교기저라면, $v \in V$의 $W$로의 **직교투영**은:

$$\text{proj}_W(v) = \sum_{i=1}^k \langle v, u_i \rangle u_i$$

**직교성**: $v - \text{proj}_W(v) \perp W$

### 4.2 최적 근사 성질

**정리 4.2**: 모든 $w \in W$에 대해:
$$\|v - \text{proj}_W(v)\| \leq \|v - w\|$$

즉, $\text{proj}_W(v)$는 $v$에 가장 가까운 $W$의 원소입니다.

### 4.3 최소제곱 문제

연립방정식 $Ax = b$가 해가 없을 때, **최소제곱해**는:
$$x^* = \arg\min_x \|Ax - b\|^2$$

**정리 4.3**: $A$의 열들이 선형독립이면:
$$x^* = (A^T A)^{-1} A^T b$$

이때 $Ax^*$는 $b$의 $\text{Col}(A)$로의 직교투영입니다.

---

## 5. 정규직교기저의 성질과 이점

### 5.1 좌표 표현의 간단성

정규직교기저 $\{u_1, u_2, \ldots, u_n\}$에서 벡터 $v$의 좌표:
$$v = \sum_{i=1}^n \langle v, u_i \rangle u_i$$

**계수**: $c_i = \langle v, u_i \rangle$ (단순한 내적!)

### 5.2 파스발의 정리 (Parseval's Theorem)

**정리 5.1**: 정규직교기저에서:
$$\|v\|^2 = \sum_{i=1}^n |\langle v, u_i \rangle|^2$$

**증명**:
$$\|v\|^2 = \left\langle \sum_{i=1}^n c_i u_i, \sum_{j=1}^n c_j u_j \right\rangle = \sum_{i=1}^n \sum_{j=1}^n c_i c_j \langle u_i, u_j \rangle = \sum_{i=1}^n c_i^2$$

### 5.3 베셀의 부등식 (Bessel's Inequality)

**정리 5.2**: $\{u_1, \ldots, u_k\}$가 정규직교집합이면:
$$\sum_{i=1}^k |\langle v, u_i \rangle|^2 \leq \|v\|^2$$

등호는 $v \in \text{Span}\{u_1, \ldots, u_k\}$일 때 성립합니다.

---

## 6. 다양한 내적공간의 예시

### 6.1 유클리드 공간 $\mathbb{R}^n$

**표준 내적**: $\langle x, y \rangle = \sum_{i=1}^n x_i y_i = x^T y$

**표준 정규직교기저**: $\{e_1, e_2, \ldots, e_n\}$

### 6.2 가중 내적공간

**가중 내적**: $\langle x, y \rangle_W = x^T W y$ (단, $W$는 양정치행렬)

**타원체 기하학**: 가중치에 따라 거리와 각도의 개념이 변형

### 6.3 함수공간 $C[a, b]$

**$L^2$ 내적**: 
$$\langle f, g \rangle = \int_a^b f(x) g(x) dx$$

**직교함수들**: 삼각함수, 르장드르 다항식, 체비셰프 다항식 등

### 6.4 확률분포공간

**피셔 내적**: 
$$\langle f, g \rangle = \int f(x) g(x) \mu(dx)$$

통계적 다양체에서 중요한 역할

### 6.5 행렬공간에서의 프로베니우스 내적

**프로베니우스 내적**: 
$$\langle A, B \rangle_F = \text{trace}(A^T B) = \sum_{i,j} A_{ij} B_{ij}$$

**프로베니우스 노름**: $\|A\|_F = \sqrt{\text{trace}(A^T A)}$

---

## 7. 직교변환과 등거리 변환

### 7.1 직교행렬

**정의**: 행렬 $Q$가 **직교행렬**이라면:
$$Q^T Q = I \Leftrightarrow Q^{-1} = Q^T$$

**성질**:
1. 열벡터들이 정규직교집합
2. $\|Qx\| = \|x\|$ (길이보존)
3. $\langle Qx, Qy \rangle = \langle x, y \rangle$ (내적보존)
4. $\det(Q) = \pm 1$

### 7.2 회전과 반사

**회전행렬**: $\det(Q) = 1$인 직교행렬
**반사행렬**: $\det(Q) = -1$인 직교행렬

**2차원 회전**:
$$R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}$$

### 7.3 하우스홀더 반사 (Householder Reflection)

벡터 $v$에 수직인 초평면에 대한 반사:
$$H = I - 2\frac{vv^T}{\|v\|^2}$$

**성질**: $H$는 대칭이면서 직교행렬 ($H^2 = I$)

---

## 8. 스펙트럼 정리와 대칭행렬

### 8.1 대칭행렬의 대각화

**정리 8.1** (스펙트럼 정리): 실대칭행렬 $A$는 직교행렬 $Q$에 의해 대각화됩니다:
$$A = Q \Lambda Q^T$$

여기서 $\Lambda = \text{diag}(\lambda_1, \ldots, \lambda_n)$는 고유값들입니다.

### 8.2 주축 정리 (Principal Axis Theorem)

**기하학적 해석**: 대칭행렬은 주축을 따라 스케일링하는 변환을 나타냅니다.

**이차형식**: $q(x) = x^T A x$는 주축에서 다음과 같이 단순화:
$$q(x) = \lambda_1 y_1^2 + \lambda_2 y_2^2 + \cdots + \lambda_n y_n^2$$

여기서 $y = Q^T x$는 주축 좌표입니다.

### 8.3 양정치 행렬

**정의**: 행렬 $A$가 **양정치(positive definite)**라면:
$$x^T A x > 0 \text{ for all } x \neq 0$$

**동치조건**:
1. 모든 고유값이 양수
2. $A = B^T B$ (어떤 가역행렬 $B$에 대해)
3. 모든 leading principal minor가 양수

---

## 9. 특이값 분해 (Singular Value Decomposition)

### 9.1 SVD의 내적공간적 해석

임의의 행렬 $A \in \mathbb{R}^{m \times n}$에 대해:
$$A = U \Sigma V^T$$

여기서:
- $U \in \mathbb{R}^{m \times m}$: 직교행렬 ($AA^T$의 고유벡터들)
- $V \in \mathbb{R}^{n \times n}$: 직교행렬 ($A^T A$의 고유벡터들)
- $\Sigma$: 대각행렬 (특이값들)

### 9.2 기하학적 해석

SVD는 선형변환 $A$를 다음과 같이 분해:
1. **회전**: $V^T$ (입력공간에서)
2. **스케일링**: $\Sigma$ (주축을 따라)
3. **회전**: $U$ (출력공간에서)

### 9.3 최적 저차원 근사

**Eckart-Young 정리**: $\text{rank}(B) = k$인 행렬 $B$ 중에서:
$$\min_B \|A - B\|_F$$
의 해는 $A$의 상위 $k$개 특이값만 사용한 SVD 근사입니다.

---

## 10. 무한차원으로의 확장

### 10.1 힐베르트 공간

**정의**: **힐베르트 공간**은 완비 내적공간입니다.

**완비성**: 모든 코시 수열이 수렴합니다.

### 10.2 연속함수공간 $L^2[a, b]$

**내적**: $\langle f, g \rangle = \int_a^b f(x) g(x) dx$

**노름**: $\|f\|_2 = \sqrt{\int_a^b |f(x)|^2 dx}$

### 10.3 푸리에 급수

**정리 10.1**: $L^2[-\pi, \pi]$에서 $\{1, \cos x, \sin x, \cos 2x, \sin 2x, \ldots\}$는 정규직교기저입니다.

**푸리에 전개**:
$$f(x) = \frac{a_0}{2} + \sum_{n=1}^{\infty} (a_n \cos nx + b_n \sin nx)$$

여기서:
$$a_n = \frac{1}{\pi} \int_{-\pi}^{\pi} f(x) \cos nx \, dx$$
$$b_n = \frac{1}{\pi} \int_{-\pi}^{\pi} f(x) \sin nx \, dx$$

---

## 11. 머신러닝에서의 응용

### 11.1 주성분 분석 (PCA)

데이터 행렬 $X$의 공분산 행렬 $C = \frac{1}{n-1}X^T X$에 대해:
- **주성분**: $C$의 고유벡터들 (정규직교)
- **분산**: 고유값들
- **차원축소**: 상위 $k$개 주성분 사용

### 11.2 커널 방법

**커널 함수**: $k(x, y) = \langle \phi(x), \phi(y) \rangle_H$

여기서 $\phi: \mathcal{X} \to H$는 특성공간으로의 매핑이고 $H$는 힐베르트 공간입니다.

**재생핵 힐베르트 공간 (RKHS)**: 평가 함수가 연속인 함수 힐베르트 공간

### 11.3 서포트 벡터 머신

**최적화 문제**:
$$\min_{w, b} \frac{1}{2}\|w\|^2$$
subject to $y_i(\langle w, x_i \rangle + b) \geq 1$

여기서 $\|w\|$는 분리 초평면의 법선벡터의 노름입니다.

---

## 12. 양자역학에서의 내적공간

### 12.1 상태공간

**양자 상태**: 복소 힐베르트 공간의 단위벡터 $|\psi\rangle$

**내적**: $\langle \psi | \phi \rangle$ (브라-켓 표기법)

**확률 해석**: $|\langle \psi | \phi \rangle|^2$는 전이확률

### 12.2 관측량과 에르미트 연산자

**관측량**: 에르미트 연산자 $\hat{A}$ ($\hat{A}^\dagger = \hat{A}$)

**기댓값**: $\langle \hat{A} \rangle = \langle \psi | \hat{A} | \psi \rangle$

**불확정성 원리**: $\Delta A \cdot \Delta B \geq \frac{1}{2}|\langle [\hat{A}, \hat{B}] \rangle|$

---

## 13. 신호처리에서의 응용

### 13.1 이산 푸리에 변환 (DFT)

**DFT 행렬**: $F$는 단위원 위의 $n$-th roots of unity로 구성:
$$F_{jk} = \frac{1}{\sqrt{n}} e^{-2\pi i jk/n}$$

$F$는 **유니타리 행렬**: $F^* F = I$

### 13.2 웨이브렛 변환

**스케일링과 이동**: $\psi_{a,b}(t) = \frac{1}{\sqrt{a}} \psi\left(\frac{t-b}{a}\right)$

**웨이브렛 계수**: $W_\psi f(a, b) = \langle f, \psi_{a,b} \rangle$

### 13.3 압축 센싱

**희소 표현**: $x = \sum_{i=1}^n c_i \psi_i$ (대부분의 $c_i$는 0)

**측정 행렬**: 무작위 직교행렬 사용으로 효율적 복원

---

## 14. 계산상 고려사항

### 14.1 수치적 안정성

**그람-슈미트의 개선**:
- **Modified Gram-Schmidt**: 수치적으로 더 안정
- **하우스홀더 반사**: 후향 안정성 보장

### 14.2 대규모 행렬에서의 QR 분해

**점진적 QR**: 새로운 열이 추가될 때마다 업데이트
**병렬 QR**: 분산 컴퓨팅 환경에서의 효율적 구현

### 14.3 근사 방법

**무작위 SVD**: 큰 행렬에서 상위 특이값들의 근사
**Krylov 부분공간**: 반복적 방법으로 고유벡터 근사

---

## 결론

내적공간 이론은 **추상적 벡터 공간에 기하학적 직관을 부여**하는 핵심 도구입니다.

**주요 성과**:
- **기하학적 개념의 일반화**: 길이, 각도, 직교성
- **최적화 문제의 기하학적 해석**: 직교투영과 최소제곱
- **구조 보존 변환**: 직교행렬과 유니타리 행렬
- **스펙트럼 이론**: 대칭행렬의 대각화
- **무한차원 확장**: 힐베르트 공간과 함수해석학

**현대적 응용**:
- **머신러닝**: PCA, 커널방법, SVM
- **신호처리**: 푸리에 변환, 웨이브렛
- **양자역학**: 상태공간과 관측량
- **통계학**: 다변량 분석과 차원축소
- **최적화**: 제약조건과 라그랑주 승수법

내적공간의 이론은 단순한 기하학적 직관을 넘어서 **현대 수학과 과학의 언어**가 되었으며, 다음 단계인 **의사역행렬과 무어-펜로즈 역행렬**에서는 이러한 기하학적 관점이 선형대수의 더욱 깊은 문제들을 해결하는 데 어떻게 활용되는지 보게 될 것입니다.