# Day 52: 다양체와 접촉공간 (Manifolds and Tangent Spaces)
## Week 2: Differential Geometry and Manifolds

### 개요
다양체(Manifold) 이론은 **현대 미분기하학의 핵심**으로, 곡선과 곡면의 개념을 **임의의 차원으로 일반화**한 것입니다. 다양체는 국소적으로는 **유클리드 공간과 같지만 전역적으로는 복잡한 구조**를 가질 수 있는 기하학적 객체입니다. **접촉공간(Tangent Space)**과 **접촉다발(Tangent Bundle)**을 통해 다양체 위에서의 **미분**, **벡터장**, **텐서장**을 정의할 수 있으며, 이는 **일반상대성이론**, **양자장론**, **제어이론**, **로봇공학**, **머신러닝의 매니폴드 학습**, **데이터 분석의 차원축소** 등에서 필수적인 수학적 토대를 제공합니다. 특히 **차트(Chart)**와 **아틀라스(Atlas)** 개념을 통해 복잡한 기하학적 객체를 체계적으로 다룰 수 있습니다.

---

## 1. 다양체의 정의와 기본 개념

### 1.1 위상다양체 (Topological Manifold)

**정의 1.1**: $n$차원 **위상다양체**는 다음을 만족하는 위상공간 $M$입니다:

1. **하우스도르프**: 서로 다른 두 점을 분리하는 열린집합들이 존재
2. **제2가산공리**: 가산개의 기저를 갖는 위상
3. **국소 유클리드성**: 모든 점 $p \in M$에 대해 근방 $U$와 동형사상 $\phi: U \to \mathbb{R}^n$의 열린집합 $\phi(U)$가 존재

### 1.2 차트와 좌표계

**정의 1.2**: **차트(Chart)**는 쌍 $(U, \phi)$입니다:
- $U \subset M$: 열린집합 (좌표근방)
- $\phi: U \to \mathbb{R}^n$: 동형사상 (좌표함수)

$p \in U$에 대해 $\phi(p) = (x^1(p), x^2(p), \ldots, x^n(p))$를 **국소좌표**라 합니다.

### 1.3 아틀라스와 호환성

**정의 1.3**: **아틀라스(Atlas)**는 차트들의 모음 $\{(U_\alpha, \phi_\alpha)\}$로서 $\bigcup_\alpha U_\alpha = M$을 만족합니다.

**좌표변환**: 차트 $(U_\alpha, \phi_\alpha)$와 $(U_\beta, \phi_\beta)$가 $U_\alpha \cap U_\beta \neq \emptyset$일 때:
$$\phi_\beta \circ \phi_\alpha^{-1}: \phi_\alpha(U_\alpha \cap U_\beta) \to \phi_\beta(U_\alpha \cap U_\beta)$$

### 1.4 매끄러운 다양체 (Smooth Manifold)

**정의 1.4**: **$C^k$ 다양체**는 모든 좌표변환이 $C^k$ 함수인 위상다양체입니다.

**$C^\infty$ 다양체** (매끄러운 다양체): 모든 좌표변환이 무한번 미분가능한 다양체

**예시**:
- **유클리드 공간**: $\mathbb{R}^n$
- **구면**: $S^n = \{x \in \mathbb{R}^{n+1} : \|x\| = 1\}$
- **원환체**: $T^n = S^1 \times \cdots \times S^1$
- **사영공간**: $\mathbb{RP}^n, \mathbb{CP}^n$

---

## 2. 다양체 위의 함수와 사상

### 2.1 매끄러운 함수

**정의 2.1**: 함수 $f: M \to \mathbb{R}$이 점 $p \in M$에서 **매끄럽다**면, 차트 $(U, \phi)$에서 $f \circ \phi^{-1}$이 $\phi(p)$에서 매끄럽습니다.

**함수환**: $C^\infty(M) = \{f: M \to \mathbb{R} : f \text{는 매끄러움}\}$

### 2.2 다양체 사이의 매끄러운 사상

**정의 2.2**: 사상 $F: M \to N$이 **매끄럽다**면, 모든 차트에서 좌표 표현이 매끄럽습니다.

**국소 표현**: 차트 $(U, \phi)$, $(V, \psi)$에서
$$\psi \circ F \circ \phi^{-1}: \phi(U \cap F^{-1}(V)) \to \psi(V)$$
가 매끄러운 함수입니다.

### 2.3 미분동형사상 (Diffeomorphism)

**정의 2.3**: 매끄러운 사상 $F: M \to N$이 **미분동형사상**이라면:
1. $F$는 전사 동형사상
2. $F^{-1}: N \to M$도 매끄러움

**기하학적 의미**: 두 다양체가 매끄러운 구조를 보존하며 본질적으로 같음

---

## 3. 접촉공간과 접촉벡터

### 3.1 곡선을 통한 접촉벡터의 정의

**정의 3.1**: 점 $p \in M$에서의 **접촉벡터**는 $p$를 지나는 매끄러운 곡선들의 동치류입니다.

곡선 $\gamma: (-\epsilon, \epsilon) \to M$에서 $\gamma(0) = p$일 때, **속도벡터**:
$$\dot{\gamma}(0) = \lim_{t \to 0} \frac{\gamma(t) - \gamma(0)}{t} \quad \text{(형식적)}$$

### 3.2 미분작용소로서의 접촉벡터

**정의 3.2**: 점 $p$에서의 **접촉벡터**는 선형 작용소 $v: C^\infty(M) \to \mathbb{R}$로서:

1. **선형성**: $v(af + bg) = av(f) + bv(g)$
2. **라이프니츠 규칙**: $v(fg) = v(f)g(p) + f(p)v(g)$

**해석**: 접촉벡터는 함수의 방향미분을 나타냄

### 3.3 접촉공간의 구조

**정의 3.3**: 점 $p \in M$에서의 **접촉공간** $T_p M$은 $p$에서의 모든 접촉벡터들의 집합입니다.

**벡터공간 구조**: 
- **덧셈**: $(v + w)(f) = v(f) + w(f)$
- **스칼라 곱**: $(av)(f) = a \cdot v(f)$

**차원**: $\dim T_p M = \dim M = n$

### 3.4 좌표 기저

차트 $(U, \phi)$에서 좌표 $(x^1, \ldots, x^n)$일 때, **좌표 기저**:
$$\frac{\partial}{\partial x^i}\bigg|_p : C^\infty(M) \to \mathbb{R}, \quad \frac{\partial}{\partial x^i}\bigg|_p (f) = \frac{\partial(f \circ \phi^{-1})}{\partial x^i}\bigg|_{\phi(p)}$$

**기저 성질**: $\left\{\frac{\partial}{\partial x^1}\bigg|_p, \ldots, \frac{\partial}{\partial x^n}\bigg|_p\right\}$는 $T_p M$의 기저

**일반 접촉벡터**: $v = v^i \frac{\partial}{\partial x^i}\bigg|_p$ (아인슈타인 합 규약)

---

## 4. 접촉다발과 벡터장

### 4.1 접촉다발 (Tangent Bundle)

**정의 4.1**: **접촉다발** $TM$은 모든 접촉공간들의 합집합:
$$TM = \bigcup_{p \in M} T_p M = \{(p, v) : p \in M, v \in T_p M\}$$

**자연스러운 투영**: $\pi: TM \to M, \quad \pi(p, v) = p$

### 4.2 접촉다발의 매끄러운 구조

차트 $(U, \phi)$에서 **유도된 차트** $(TU, T\phi)$:
$$T\phi: TU \to \mathbb{R}^{2n}, \quad T\phi(p, v) = (\phi(p), v^1, \ldots, v^n)$$

여기서 $v = v^i \frac{\partial}{\partial x^i}\bigg|_p$입니다.

### 4.3 벡터장 (Vector Field)

**정의 4.3**: **벡터장**은 매끄러운 단면 $X: M \to TM$으로서 $\pi \circ X = \text{id}_M$을 만족합니다.

즉, 각 점 $p \in M$에 접촉벡터 $X(p) \in T_p M$을 할당하는 매끄러운 방식

**국소 표현**: $X = X^i \frac{\partial}{\partial x^i}$ (성분함수 $X^i$는 매끄러움)

### 4.4 벡터장의 대수구조

**벡터공간**: $\mathfrak{X}(M) = \{\text{매끄러운 벡터장들}\}$

**$C^\infty(M)$-모듈**: $(fX)(p) = f(p)X(p)$

**라이 브래킷**: $[X, Y] = XY - YX$ (함수에 작용할 때)
$$[X, Y](f) = X(Y(f)) - Y(X(f))$$

---

## 5. 사상의 미분과 푸시포워드

### 5.1 사상의 미분 (Differential)

**정의 5.1**: 매끄러운 사상 $F: M \to N$의 점 $p$에서의 **미분**:
$$dF_p: T_p M \to T_{F(p)} N$$

**정의**: $v \in T_p M$에 대해
$$dF_p(v)(g) = v(g \circ F) \quad \text{for } g \in C^\infty(N)$$

### 5.2 푸시포워드 (Pushforward)

**성질**:
1. **선형성**: $dF_p$는 선형변환
2. **연쇄규칙**: $d(G \circ F)_p = dG_{F(p)} \circ dF_p$
3. **항등사상**: $d(\text{id}_M)_p = \text{id}_{T_p M}$

**좌표 표현**: 좌표 $(x^i)$, $(y^j)$에서
$$dF_p\left(\frac{\partial}{\partial x^i}\bigg|_p\right) = \frac{\partial F^j}{\partial x^i}\bigg|_p \frac{\partial}{\partial y^j}\bigg|_{F(p)}$$

### 5.3 벡터장의 푸시포워드

미분동형사상 $F: M \to N$에 대해 벡터장 $X \in \mathfrak{X}(M)$의 **푸시포워드**:
$$F_* X \in \mathfrak{X}(N), \quad (F_* X)(F(p)) = dF_p(X(p))$$

**성질**: $F_*[X, Y] = [F_* X, F_* Y]$ (라이 브래킷 보존)

---

## 6. 여접촉공간과 미분형식

### 6.1 여접촉공간 (Cotangent Space)

**정의 6.1**: 점 $p$에서의 **여접촉공간** $T^*_p M$은 $T_p M$의 쌍대공간:
$$T^*_p M = (T_p M)^* = \{\omega: T_p M \to \mathbb{R} : \omega \text{는 선형}\}$$

**기저**: 좌표 기저 $\{dx^i|_p\}$는 $\left\{\frac{\partial}{\partial x^j}\bigg|_p\right\}$의 쌍대 기저
$$dx^i\left(\frac{\partial}{\partial x^j}\bigg|_p\right) = \delta^i_j$$

### 6.2 1-형식 (1-form)

**정의 6.2**: **1-형식**은 각 점에서 여접촉벡터를 매끄럽게 할당하는 함수:
$$\omega: M \to T^*M, \quad \omega(p) \in T^*_p M$$

**국소 표현**: $\omega = \omega_i dx^i$ (성분함수 $\omega_i$는 매끄러움)

### 6.3 함수의 미분 (Exterior Derivative)

함수 $f \in C^\infty(M)$의 **미분** $df$는 1-형식:
$$df_p(v) = v(f) \quad \text{for } v \in T_p M$$

**좌표 표현**: $df = \frac{\partial f}{\partial x^i} dx^i$

---

## 7. 부분다양체 (Submanifold)

### 7.1 매장된 부분다양체

**정의 7.1**: $N \subset M$이 **$k$차원 매장된 부분다양체**라면:
1. $N$은 위상적으로 $M$의 부분집합
2. 각 $p \in N$에 대해 차트 $(U, \phi)$가 존재하여
   $$\phi(U \cap N) = \{(x^1, \ldots, x^n) \in \phi(U) : x^{k+1} = \cdots = x^n = 0\}$$

### 7.2 정칙값 정리

**정리 7.1**: $F: M \to N$이 매끄러운 사상이고 $q \in N$이 **정칙값**(모든 $p \in F^{-1}(q)$에서 $dF_p$가 전사)이면, $F^{-1}(q)$는 $M$의 부분다양체입니다.

**차원**: $\dim F^{-1}(q) = \dim M - \dim N$

### 7.3 접촉공간의 관계

부분다양체 $i: N \hookrightarrow M$에 대해:
$$di_p: T_p N \to T_p M \text{은 단사}$$

$T_p N$을 $T_p M$의 부분공간으로 간주할 수 있습니다.

---

## 8. 라이군과 라이대수

### 8.1 라이군 (Lie Group)

**정의 8.1**: **라이군** $G$는 다음을 만족하는 매끄러운 다양체:
1. $G$는 군 구조를 가짐
2. 군 연산 $\mu: G \times G \to G$가 매끄러움
3. 역원 $\iota: G \to G$가 매끄러움

**예시**:
- **선형군**: $GL(n, \mathbb{R})$, $SL(n, \mathbb{R})$, $O(n)$, $SO(n)$
- **원환군**: $T^n = (S^1)^n$
- **행렬군**: $U(n)$, $SU(n)$

### 8.2 라이대수 (Lie Algebra)

**정의 8.2**: 라이군 $G$의 **라이대수** $\mathfrak{g}$는 항등원 $e$에서의 접촉공간:
$$\mathfrak{g} = T_e G$$

**구조**: 라이 브래킷 $[\cdot, \cdot]: \mathfrak{g} \times \mathfrak{g} \to \mathfrak{g}$

### 8.3 지수사상 (Exponential Map)

**정의**: **지수사상** $\exp: \mathfrak{g} \to G$
$$\exp(X) = \gamma_X(1)$$

여기서 $\gamma_X(t)$는 $\gamma_X'(0) = X$를 만족하는 1-매개변수 부군입니다.

**성질**: $\exp(tX)$는 $X$ 방향의 측지선

---

## 9. 접촉분포와 가적분성

### 9.1 분포 (Distribution)

**정의 9.1**: $M$ 위의 **$k$차원 분포** $\Delta$는 각 점에서 $k$차원 부분공간을 매끄럽게 할당:
$$\Delta: p \mapsto \Delta_p \subset T_p M$$

**국소 기저**: $\Delta_p = \text{span}\{X_1(p), \ldots, X_k(p)\}$

### 9.2 프로베니우스 정리

**정의**: 분포 $\Delta$가 **가적분가능**하다면, $\Delta$의 **적분다양체**들이 존재합니다.

**정리 9.1** (프로베니우스): 분포 $\Delta$가 가적분가능할 필요충분조건은 **닫혀있음**입니다:
$$X, Y \in \Gamma(\Delta) \Rightarrow [X, Y] \in \Gamma(\Delta)$$

### 9.3 접촉기하학 (Contact Geometry)

**접촉분포**: $(2n+1)$차원 다양체에서 $2n$차원 분포로서 완전히 비가적분가능

**접촉형식**: $\alpha \in \Omega^1(M)$에서 $\alpha \wedge (d\alpha)^n \neq 0$

---

## 10. 리만 계량과 계량 다양체

### 10.1 리만 계량 (Riemannian Metric)

**정의 10.1**: **리만 계량** $g$는 각 접촉공간에서 내적을 매끄럽게 할당:
$$g_p: T_p M \times T_p M \to \mathbb{R}$$

**성질**:
1. **쌍선형성**: 각 변수에 대해 선형
2. **대칭성**: $g_p(v, w) = g_p(w, v)$
3. **양정치성**: $g_p(v, v) > 0$ (for $v \neq 0$)

### 10.2 계량 텐서

**좌표 표현**: $g = g_{ij} dx^i \otimes dx^j$

**계량 행렬**: $(g_{ij})$는 양정치 대칭행렬

**역계량**: $g^{ij}$는 $(g_{ij})$의 역행렬 성분

### 10.3 길이와 각도

**벡터의 길이**: $\|v\|_g = \sqrt{g_p(v, v)}$

**각도**: $\cos \theta = \frac{g_p(v, w)}{\|v\|_g \|w\|_g}$

**곡선의 길이**: $L(\gamma) = \int_a^b \|\gamma'(t)\|_g dt$

---

## 11. 공변미분과 연결

### 11.1 아핀 연결 (Affine Connection)

**정의 11.1**: **아핀 연결** $\nabla$는 벡터장의 공변미분을 정의:
$$\nabla: \mathfrak{X}(M) \times \mathfrak{X}(M) \to \mathfrak{X}(M)$$
$$\nabla_X Y \text{ (X 방향에서 Y의 공변미분)}$$

**성질**:
1. $\nabla_{fX + gY} Z = f\nabla_X Z + g\nabla_Y Z$
2. $\nabla_X(fY) = f\nabla_X Y + X(f)Y$

### 11.2 크리스토펠 기호

**좌표 표현**: 
$$\nabla_{\frac{\partial}{\partial x^i}} \frac{\partial}{\partial x^j} = \Gamma^k_{ij} \frac{\partial}{\partial x^k}$$

$\Gamma^k_{ij}$를 **크리스토펠 기호**라 합니다.

**일반 공변미분**: 
$$\nabla_X Y = X^i \left(\frac{\partial Y^k}{\partial x^i} + \Gamma^k_{ij} Y^j\right) \frac{\partial}{\partial x^k}$$

### 11.3 레비-치비타 연결

**정의**: 리만 다양체 $(M, g)$에서 **레비-치비타 연결**은 유일한 연결로서:
1. **계량 호환**: $\nabla g = 0$
2. **비틀림 없음**: $\nabla_X Y - \nabla_Y X = [X, Y]$

**크리스토펠 공식**: 
$$\Gamma^k_{ij} = \frac{1}{2} g^{kl} \left(\frac{\partial g_{il}}{\partial x^j} + \frac{\partial g_{jl}}{\partial x^i} - \frac{\partial g_{ij}}{\partial x^l}\right)$$

---

## 12. 측지선과 지수사상

### 12.1 측지선 (Geodesic)

**정의 12.1**: 곡선 $\gamma(t)$가 **측지선**이라면:
$$\nabla_{\gamma'} \gamma' = 0$$

**좌표 방정식**: 
$$\frac{d^2 x^k}{dt^2} + \Gamma^k_{ij} \frac{dx^i}{dt} \frac{dx^j}{dt} = 0$$

### 12.2 지수사상

**정의**: **지수사상** $\exp_p: T_p M \to M$
$$\exp_p(v) = \gamma_v(1)$$

여기서 $\gamma_v(t)$는 $\gamma_v(0) = p$, $\gamma_v'(0) = v$를 만족하는 측지선입니다.

**성질**: $\exp_p$는 원점 근방에서 미분동형사상

---

## 13. 곡률과 위상

### 13.1 곡률의 개념

**섹션 곡률**: 2차원 부분공간에서의 가우스 곡률

**리치 곡률**: 섹션 곡률들의 평균

**스칼라 곡률**: 리치 곡률의 대각합

### 13.2 곡률과 위상의 관계

**가우스-보네 정리**: 
$$\int_M K \, dV = 2\pi \chi(M)$$

여기서 $\chi(M)$은 오일러 특성수입니다.

**Cartan-Hadamard 정리**: 완비 단순연결 비양곡률 다양체는 유클리드 공간과 미분동형

---

## 14. 현대적 응용

### 14.1 머신러닝과 데이터 분석

**매니폴드 학습**: 고차원 데이터에 숨어있는 저차원 다양체 구조 발견

**주성분 분석**: 선형 차원축소의 다양체 일반화

**Isomap, LLE**: 비선형 차원축소 알고리즘

### 14.2 제어이론과 로봇공학

**구성공간**: 로봇의 관절각도들이 이루는 다양체

**위상최적화**: 제약조건 하에서의 최적 경로 탐색

**비선형 제어**: 다양체 위에서의 제어시스템

### 14.3 물리학에서의 응용

**일반상대성이론**: 시공간을 4차원 로렌츠 다양체로 모델링

**양자역학**: 상태공간을 힐버트 공간의 사영다양체로 해석

**게이지 이론**: 주다발과 연결의 물리학적 응용

---

## 15. 계산 다양체 기하학

### 15.1 수치적 방법

**차트 전환**: 좌표계 변환의 수치적 구현

**측지선 계산**: 측지선 방정식의 수치해법

**곡률 계산**: 크리스토펠 기호와 곡률 텐서의 수치계산

### 15.2 이산 다양체

**단체 복합체**: 삼각분할을 통한 다양체 근사

**메시 처리**: 다각형 메시에서의 기하학적 량 계산

**위상 데이터 분석**: 데이터의 다양체 구조 추출

### 15.3 소프트웨어 도구

**Mathematica/Maple**: 기호적 계산

**Python**: NumPy, SciPy, scikit-learn

**전문 라이브러리**: CGAL, OpenMesh, Gudhi

---

## 결론

다양체 이론은 **현대 수학과 물리학의 통합 언어**입니다.

**수학적 우아함**:
- 국소성과 전역성의 조화
- 좌표계의 독립성
- 대수, 해석, 기하의 통합

**물리적 근본성**:
- 시공간의 수학적 기술
- 대칭성과 보존법칙
- 장론의 기하학적 토대

**계산적 혁신**:
- 고차원 데이터의 기하학적 이해
- 비선형 최적화의 기하학적 방법
- 머신러닝의 기하학적 접근

**현대적 중요성**:
- 데이터과학의 이론적 토대
- 인공지능의 수학적 기반
- 로봇공학과 제어이론
- 컴퓨터 비전과 그래픽스

다양체에서 배운 **접촉공간과 곡률의 개념**은 Day 53에서 다룰 **리만 기하학과 리만 텐서**로 자연스럽게 발전하며, 더 나아가 **아인슈타인의 일반상대성이론**과 **양자장론의 기하학적 구조**까지 이어집니다.

미분기하학은 추상적 수학에서 시작하여 우리가 살고 있는 물리적 현실의 가장 깊은 구조를 이해하는 도구가 되었으며, 21세기 과학기술 발전의 **수학적 엔진** 역할을 하고 있습니다.