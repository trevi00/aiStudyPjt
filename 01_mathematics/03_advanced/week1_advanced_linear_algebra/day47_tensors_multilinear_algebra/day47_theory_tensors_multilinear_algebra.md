# Day 47: 텐서와 다중선형대수 (Tensors and Multilinear Algebra)
## Advanced Linear Algebra: Higher-Dimensional Extensions

### 개요
텐서(Tensor)는 **벡터와 행렬의 고차원 일반화**로, 현대 수학과 물리학, 딥러닝의 핵심 개념입니다. 다중선형대수(Multilinear Algebra)는 여러 변수에 대해 선형인 함수들을 다루며, **텐서곱(Tensor Product)**, **텐서 분해(Tensor Decomposition)**, **텐서 수축(Tensor Contraction)** 등을 통해 복잡한 다차원 구조를 효율적으로 분석합니다. 이는 일반상대성이론의 곡률 텐서, 딥러닝의 고차원 가중치, 신호처리의 다차원 데이터, 양자역학의 얽힘 상태 등에서 필수적입니다.

---

## 1. 텐서의 정의와 기본 개념

### 1.1 텐서의 수학적 정의

**정의 1.1** (추상적 텐서): 벡터 공간 $V$ 위의 **$(r,s)$-텐서**는 다음과 같은 다중선형 함수입니다:

$$T: \underbrace{V^* \times \cdots \times V^*}_{r \text{ copies}} \times \underbrace{V \times \cdots \times V}_{s \text{ copies}} \to \mathbb{F}$$

여기서:
- $r$: **반변(contravariant) 계수** (상첨자)
- $s$: **공변(covariant) 계수** (하첨자)
- $(r + s)$: **텐서의 계수(rank/order)**

### 1.2 좌표 표현

기저 $\{e_1, \ldots, e_n\}$와 쌍대기저 $\{e^1, \ldots, e^n\}$에서:

$$T = T^{i_1 \cdots i_r}_{j_1 \cdots j_s} e_{i_1} \otimes \cdots \otimes e_{i_r} \otimes e^{j_1} \otimes \cdots \otimes e^{j_s}$$

**성분**: $T^{i_1 \cdots i_r}_{j_1 \cdots j_s} = T(e^{i_1}, \ldots, e^{i_r}, e_{j_1}, \ldots, e_{j_s})$

### 1.3 특수한 경우들

- **스칼라**: $(0,0)$-텐서
- **벡터**: $(1,0)$-텐서 또는 $(0,1)$-텐서
- **행렬**: $(1,1)$-텐서
- **이선형 형식**: $(0,2)$-텐서
- **삼선형 형식**: $(0,3)$-텐서

### 1.4 좌표 변환 법칙

기저 변환 $e'_i = A^j_i e_j$에서 텐서 성분의 변환:

$$T'^{i'_1 \cdots i'_r}_{j'_1 \cdots j'_s} = (A^{-1})^{i'_1}_{i_1} \cdots (A^{-1})^{i'_r}_{i_r} A^{j_1}_{j'_1} \cdots A^{j_s}_{j'_s} T^{i_1 \cdots i_r}_{j_1 \cdots j_s}$$

이 변환 법칙이 **텐서의 본질적 정의**입니다.

---

## 2. 텐서곱 (Tensor Product)

### 2.1 벡터 공간의 텐서곱

**정의 2.1**: 벡터 공간 $U, V$의 **텐서곱** $U \otimes V$는 다음 보편성질을 만족하는 벡터 공간입니다:

이중선형 함수 $f: U \times V \to W$에 대해 유일한 선형함수 $\tilde{f}: U \otimes V \to W$가 존재하여 다음 도표가 가환:

```
U × V ----f----> W
  |              ^
  |              |
  v              |
U ⊗ V ----f̃----->
```

### 2.2 텐서곱의 구성

**기저**: $\{u_i\}$가 $U$의 기저, $\{v_j\}$가 $V$의 기저이면 $\{u_i \otimes v_j\}$가 $U \otimes V$의 기저

**차원**: $\dim(U \otimes V) = \dim(U) \cdot \dim(V)$

### 2.3 텐서곱의 성질

1. **결합법칙**: $(U \otimes V) \otimes W \cong U \otimes (V \otimes W) \cong U \otimes V \otimes W$
2. **분배법칙**: $U \otimes (V \oplus W) \cong (U \otimes V) \oplus (U \otimes W)$
3. **교환법칙**: $U \otimes V \cong V \otimes U$ (표준적이지 않음)

### 2.4 혼합 텐서곱

벡터와 공벡터의 텐서곱:

$$T^r_s = \underbrace{V \otimes \cdots \otimes V}_{r} \otimes \underbrace{V^* \otimes \cdots \otimes V^*}_{s}$$

---

## 3. 텐서 연산

### 3.1 텐서 수축 (Tensor Contraction)

**정의 3.1**: $(r,s)$-텐서에서 상첨자와 하첨자를 **동일하게 놓고 합**하는 연산:

$$\text{Contraction}: T^{i_1 \cdots i_k \cdots i_r}_{j_1 \cdots j_l \cdots j_s} \mapsto \sum_{m} T^{i_1 \cdots m \cdots i_r}_{j_1 \cdots m \cdots j_s}$$

**결과**: $(r-1, s-1)$-텐서

### 3.2 아인슈타인 합 규약 (Einstein Summation)

반복되는 인덱스에 대한 자동 합:

$$T^i_{i} = \sum_i T^i_i \text{ (trace)}$$
$$A^{ij} B_{jk} = \sum_j A^{ij} B_{jk}$$

### 3.3 텐서의 곱 (Tensor Multiplication)

두 텐서 $S, T$의 텐서곱:

$$(S \otimes T)^{i_1 \cdots i_r j_1 \cdots j_p}_{k_1 \cdots k_s l_1 \cdots l_q} = S^{i_1 \cdots i_r}_{k_1 \cdots k_s} \cdot T^{j_1 \cdots j_p}_{l_1 \cdots l_q}$$

### 3.4 외적 (Exterior Product)

반대칭 텐서곱:

$$u \wedge v = u \otimes v - v \otimes u$$

**성질**: $u \wedge v = -v \wedge u$, $u \wedge u = 0$

---

## 4. 대칭 텐서와 반대칭 텐서

### 4.1 대칭화와 반대칭화

**대칭화 연산자**:
$$\text{Sym}(T)^{i_1 \cdots i_r} = \frac{1}{r!} \sum_{\sigma \in S_r} T^{i_{\sigma(1)} \cdots i_{\sigma(r)}}$$

**반대칭화 연산자**:
$$\text{Alt}(T)^{i_1 \cdots i_r} = \frac{1}{r!} \sum_{\sigma \in S_r} \text{sgn}(\sigma) T^{i_{\sigma(1)} \cdots i_{\sigma(r)}}$$

### 4.2 대칭 텐서 공간

**대칭 텐서곱**: $S^r(V) = \text{Sym}(V^{\otimes r})$

**차원**: $\dim(S^r(V)) = \binom{n+r-1}{r}$ (단, $\dim(V) = n$)

### 4.3 외대수 (Exterior Algebra)

**반대칭 텐서곱**: $\Lambda^r(V) = \text{Alt}(V^{\otimes r})$

**차원**: $\dim(\Lambda^r(V)) = \binom{n}{r}$

**그레이드 대수**: $\Lambda(V) = \bigoplus_{r=0}^n \Lambda^r(V)$

---

## 5. 텐서 분해 (Tensor Decomposition)

### 5.1 CP 분해 (CANDECOMP/PARAFAC)

3차 텐서 $\mathcal{T} \in \mathbb{R}^{I \times J \times K}$의 분해:

$$\mathcal{T} = \sum_{r=1}^R \lambda_r \mathbf{a}_r \circ \mathbf{b}_r \circ \mathbf{c}_r$$

여기서 $\circ$는 **외적(outer product)**

**장점**: 
- 해석가능성 높음
- 유일성 (일반적 조건하에서)

**단점**: 
- NP-hard 문제
- 수치적 불안정성

### 5.2 터커 분해 (Tucker Decomposition)

$$\mathcal{T} = \mathcal{G} \times_1 \mathbf{A} \times_2 \mathbf{B} \times_3 \mathbf{C}$$

여기서:
- $\mathcal{G}$: **핵심 텐서** (core tensor)
- $\mathbf{A}, \mathbf{B}, \mathbf{C}$: **모드 행렬들**
- $\times_n$: **n-모드 곱**

### 5.3 고차 특이값 분해 (HOSVD)

터커 분해의 특수 경우로, 모드 행렬들이 각각 SVD로부터:

$$\mathbf{A} = \mathbf{U}^{(1)}, \mathbf{B} = \mathbf{U}^{(2)}, \mathbf{C} = \mathbf{U}^{(3)}$$

### 5.4 텐서 트레인 분해 (Tensor Train)

$$\mathcal{T}_{i_1 i_2 \cdots i_d} = \mathbf{G}^{[1]}_{i_1} \mathbf{G}^{[2]}_{i_2} \cdots \mathbf{G}^{[d]}_{i_d}$$

여기서 $\mathbf{G}^{[k]}_{i_k}$는 **$r_{k-1} \times r_k$ 행렬**

**장점**: 
- 지수적 압축 가능
- 계산 효율성

---

## 6. 다중선형 형식 (Multilinear Forms)

### 6.1 k-선형 형식

**정의**: $k$개 변수에 대해 각각 선형인 함수

$$f: V_1 \times V_2 \times \cdots \times V_k \to \mathbb{F}$$

**성질**: $f(v_1, \ldots, av_i + bw_i, \ldots, v_k) = af(v_1, \ldots, v_i, \ldots, v_k) + bf(v_1, \ldots, w_i, \ldots, v_k)$

### 6.2 이중선형 형식 (Bilinear Forms)

**일반형**: $B(x, y) = x^T A y$ (행렬 $A$로 표현)

**중요한 예시들**:
- **내적**: $\langle x, y \rangle = x^T y$
- **이차형식**: $Q(x) = x^T A x$
- **교대형식**: $B(x, y) = -B(y, x)$

### 6.3 다중선형성의 확장

**텐서로의 자연스러운 확장**:
$$\text{Multilinear}(V_1, \ldots, V_k; W) \cong \text{Linear}(V_1 \otimes \cdots \otimes V_k, W)$$

---

## 7. 미분기하학에서의 텐서

### 7.1 다양체 위의 텐서장

**정의**: 매끄러운 다양체 $M$의 각 점에서 텐서를 대응시키는 함수

$$T: M \to T^r_s(T_p M)$$

### 7.2 공변 미분 (Covariant Derivative)

접속 $\nabla$에 대한 텐서장의 미분:

$$(\nabla_X T)^{i_1 \cdots i_r}_{j_1 \cdots j_s} = X(T^{i_1 \cdots i_r}_{j_1 \cdots j_s}) + \sum \Gamma^{i_k}_{ml} X^m T^{i_1 \cdots l \cdots i_r}_{j_1 \cdots j_s} - \sum \Gamma^{l}_{m j_k} X^m T^{i_1 \cdots i_r}_{j_1 \cdots l \cdots j_s}$$

### 7.3 곡률 텐서 (Curvature Tensor)

**리만 곡률 텐서**:
$$R(X, Y)Z = \nabla_X \nabla_Y Z - \nabla_Y \nabla_X Z - \nabla_{[X,Y]} Z$$

**성분**: $R^i_{jkl}$

**대칭성들**:
- $R_{ijkl} = -R_{jikl}$
- $R_{ijkl} = -R_{ijlk}$
- $R_{ijkl} = R_{klij}$
- $R_{ijkl} + R_{iklj} + R_{iljk} = 0$ (Bianchi 항등식)

---

## 8. 양자역학에서의 텐서

### 8.1 복합 시스템

두 양자 시스템의 합성:

$$\mathcal{H}_{\text{total}} = \mathcal{H}_1 \otimes \mathcal{H}_2$$

**상태**: $|\psi\rangle = \sum_{ij} c_{ij} |i\rangle_1 \otimes |j\rangle_2$

### 8.2 얽힘 (Entanglement)

**분리가능 상태**: $|\psi\rangle = |\phi\rangle_1 \otimes |\chi\rangle_2$

**얽힌 상태**: 분리가능하지 않은 상태

**Schmidt 분해**: $|\psi\rangle = \sum_i \sqrt{\lambda_i} |u_i\rangle_1 \otimes |v_i\rangle_2$

### 8.3 밀도 행렬의 텐서곱

**곱 상태**: $\rho = \rho_1 \otimes \rho_2$

**부분 대각합** (Partial Trace): $\rho_1 = \text{Tr}_2(\rho)$

---

## 9. 딥러닝에서의 텐서

### 9.1 텐서 네트워크

**다차원 데이터의 표현**:
- 이미지: 3차 텐서 (높이 × 너비 × 채널)
- 비디오: 4차 텐서 (시간 × 높이 × 너비 × 채널)
- 배치: +1 차원 (배치 크기)

### 9.2 텐서 분해를 통한 압축

**가중치 행렬의 저계수 근사**:
$$W \approx U \Sigma V^T \text{ (SVD)}$$

**텐서 트레인을 이용한 FC 층 압축**:
$$W_{i_1 i_2 \cdots i_d, j} = \text{TT}(\mathbf{G}^{[1]}, \ldots, \mathbf{G}^{[d]})$$

### 9.3 어텐션 메커니즘

**멀티헤드 어텐션**:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

이는 3차 텐서 연산으로 해석 가능

---

## 10. 텐서 네트워크 (Tensor Networks)

### 10.1 그래프적 표기법

**텐서 다이어그램**:
- 텐서: 노드
- 인덱스: 엣지
- 수축: 연결된 엣지

### 10.2 행렬 곱 상태 (Matrix Product States)

1차원 양자 시스템의 효율적 표현:

$$|\psi\rangle = \sum_{i_1, \ldots, i_N} A^{[1]}_{i_1} A^{[2]}_{i_2} \cdots A^{[N]}_{i_N} |i_1 i_2 \cdots i_N\rangle$$

### 10.3 투영 얽힌 쌍 상태 (PEPS)

2차원 시스템으로의 확장

### 10.4 다중 스케일 얽힘 재정규화 이론 (MERA)

**계층적 구조**로 임계 시스템 표현

---

## 11. 계산 복잡도와 알고리즘

### 11.1 텐서 수축의 복잡도

**일반적인 n차 텐서 수축**: $O(d^n)$ (지수적 복잡도)

**최적 수축 순서 찾기**: NP-complete 문제

### 11.2 근사 알고리즘

**반복적 방법들**:
- **Alternating Least Squares (ALS)**
- **Gradient Descent**
- **DMRG** (Density Matrix Renormalization Group)

### 11.3 랜덤화 기법

**랜덤 프로젝션**을 이용한 텐서 분해 가속

**Johnson-Lindenstrauss** 보조정리의 텐서 버전

---

## 12. 대수적 구조

### 12.1 텐서 대수 (Tensor Algebra)

**자유 대수**: $T(V) = \bigoplus_{r=0}^{\infty} V^{\otimes r}$

**곱셈**: 텐서곱

**단위원**: $1 \in V^{\otimes 0} = \mathbb{F}$

### 12.2 호프 대수 (Hopf Algebra)

텐서 대수의 추가 구조:
- **여곱** (Coproduct): $\Delta: A \to A \otimes A$
- **여단위** (Counit): $\varepsilon: A \to \mathbb{F}$
- **대극** (Antipode): $S: A \to A$

### 12.3 양자군 (Quantum Groups)

호프 대수의 특수한 예로, 양자역학과 통계역학에서 중요

---

## 13. 응용 분야

### 13.1 신호처리

**다차원 신호 분석**:
- 이미지/비디오 압축
- 하이퍼스펙트럴 이미징
- EEG/fMRI 데이터 분석

### 13.2 데이터 분석

**고차원 데이터마이닝**:
- 추천 시스템 (사용자 × 아이템 × 시간)
- 소셜 네트워크 분석
- 생물정보학 (유전자 × 조건 × 시간)

### 13.3 물리학

**응집물질 물리**:
- 양자 다체 시스템
- 상전이 현상
- 위상 질서

**고에너지 물리**:
- 게이지 이론
- 문자열 이론
- AdS/CFT 대응

### 13.4 최적화

**다변수 최적화**:
- 제약 최적화에서 라그랑주 승수
- 변분법과 오일러-라그랑주 방정식

---

## 14. 수치적 방법

### 14.1 텐서 분해 알고리즘

**CP 분해**: 
- ALS (Alternating Least Squares)
- 직접 최적화 방법

**터커 분해**:
- HOOI (Higher-Order Orthogonal Iteration)
- 다중선형 SVD

### 14.2 텐서 완성 (Tensor Completion)

**문제**: 부분적으로 관측된 텐서에서 결측값 복원

**방법**: 
- 핵심 노름 최소화
- 저계수 텐서 분해
- Bayesian 접근

### 14.3 대규모 텐서 처리

**분산 알고리즘**:
- MapReduce 기반 텐서 연산
- 블록 좌표 하강법
- 확률적 경사하강법

---

## 15. 현대적 발전

### 15.1 기하 딥러닝 (Geometric Deep Learning)

**그래프와 다양체에서의 합성곱**:
- 그래프 신경망 (GNN)
- 구면 조화함수 CNN
- 측지선 CNN

### 15.2 변분 양자 알고리즘

**텐서 네트워크 기반 양자 알고리즘**:
- VQE (Variational Quantum Eigensolver)
- QAOA (Quantum Approximate Optimization Algorithm)

### 15.3 자동 미분과 텐서

**역전파 알고리즘의 텐서 일반화**:
- 고차 미분
- 텐서 네트워크의 기울기 계산

---

## 16. 카테고리 이론적 관점

### 16.1 모노이달 카테고리

텐서곱의 추상적 구조:

**모노이달 카테고리** $(C, \otimes, I)$:
- 함자 $\otimes: C \times C \to C$
- 단위 대상 $I$
- 결합법칙과 단위법칙

### 16.2 대칭 모노이달 카테고리

**대칭 구조**: $\tau_{A,B}: A \otimes B \to B \otimes A$

**브레이드 구조**: Yang-Baxter 방정식

### 16.3 닫힌 모노이달 카테고리

**내부 hom**: $[A, B]$와 $A \otimes [A, B] \to B$ 사이의 자연 동형

---

## 결론

텐서와 다중선형대수는 **고차원 구조의 수학적 언어**입니다.

**이론적 중요성**:
- 선형대수의 자연스러운 일반화
- 기하학, 물리학의 기본 도구
- 대수적 구조의 통합적 관점

**계산적 혁신**:
- 차원의 저주 극복
- 구조적 정보 활용
- 병렬 처리와 최적화

**응용의 폭**:
- 딥러닝과 AI
- 양자 컴퓨팅
- 데이터 과학
- 물리학과 공학

텐서는 단순한 다차원 배열이 아니라 **구조와 대칭성을 보존하는 기하학적 객체**입니다. 이러한 관점에서 복잡한 고차원 문제들을 효율적으로 해결할 수 있으며, 현대 과학기술의 핵심 도구가 되었습니다.

다음 Day 48에서는 **행렬 함수와 매트릭스 지수**를 다루며, 텐서 이론을 바탕으로 동적 시스템과 미분방정식의 선형대수적 해법을 탐구할 것입니다.