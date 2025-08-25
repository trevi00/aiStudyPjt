# Day 56: 대수적 위상학과 코호몰로지 (Algebraic Topology and Cohomology)
## Week 2: Differential Geometry and Manifolds

### 개요
대수적 위상학(Algebraic Topology)은 **위상공간의 기하학적 성질을 대수적 불변량으로 연구**하는 분야로, **코호몰로지(Cohomology)**는 그 핵심 도구입니다. **드 람 코호몰로지(de Rham Cohomology)**는 미분형식을 통해 다양체의 위상적 성질을 분석하며, **체흐 코호몰로지(Čech Cohomology)**와 **층 코호몰로지(Sheaf Cohomology)**는 더 일반적인 관점을 제공합니다. 이는 **대수기하학**, **수론기하학**, **표현론**, **끈이론**, **양자장론**, **응축물질물리학의 위상적 상**, **데이터 분석의 위상적 데이터 분석(TDA)**, **컴퓨터 비전**, **네트워크 분석** 등에서 강력한 도구로 활용됩니다. 특히 **밀러 도구(Milnor Tools)**와 **아티야-싱어 인덱스 정리**는 현대 수학과 물리학의 깊은 연결을 보여줍니다.

---

## 1. 호몰로지와 코호몰로지의 기본 개념

### 1.1 체인 복합체와 호몰로지

**정의 1.1**: **체인 복합체(Chain Complex)**는 아벨군들의 수열:
$$\cdots \to C_{n+1} \xrightarrow{\partial_{n+1}} C_n \xrightarrow{\partial_n} C_{n-1} \to \cdots$$

**조건**: $\partial_n \circ \partial_{n+1} = 0$ (경계의 경계는 0)

**호몰로지**: $H_n(C) = \ker(\partial_n) / \text{im}(\partial_{n+1})$
- **$n$-사이클**: $Z_n = \ker(\partial_n)$ (경계가 없는 체인)
- **$n$-경계**: $B_n = \text{im}(\partial_{n+1})$ (다른 체인의 경계)

### 1.2 코체인 복합체와 코호몰로지

**정의 1.2**: **코체인 복합체(Cochain Complex)**는 아벨군들의 수열:
$$\cdots \to C^{n-1} \xrightarrow{d^{n-1}} C^n \xrightarrow{d^n} C^{n+1} \to \cdots$$

**조건**: $d^n \circ d^{n-1} = 0$

**코호몰로지**: $H^n(C) = \ker(d^n) / \text{im}(d^{n-1})$
- **$n$-코사이클**: $Z^n = \ker(d^n)$
- **$n$-코경계**: $B^n = \text{im}(d^{n-1})$

### 1.3 호몰로지와 코호몰로지의 관계

**범용 계수 정리**: 호몰로지와 코호몰로지의 관계
$$H^n(X; G) \cong \text{Hom}(H_n(X), G) \oplus \text{Ext}(H_{n-1}(X), G)$$

**푸앵카레 쌍대**: 방향화된 $n$차원 닫힌 다양체에서
$$H^k(M) \cong H_{n-k}(M)$$

---

## 2. 단체적 호몰로지와 코호몰로지

### 2.1 단체 복합체

**정의 2.1**: **추상 단체 복합체(Abstract Simplicial Complex)** $K$는 집합들의 모음으로:
1. $\{v\} \in K$ for all vertex $v$
2. $\tau \subset \sigma \in K \Rightarrow \tau \in K$

**기하학적 실현**: $|K| = $ 단체들의 합집합 (위상공간)

### 2.2 단체적 체인과 호몰로지

**$n$-체인**: $C_n(K) = $ $n$-단체들의 정수 선형결합

**경계 연산자**: $\partial_n: C_n(K) \to C_{n-1}(K)$
$$\partial_n[v_0, v_1, \ldots, v_n] = \sum_{i=0}^n (-1)^i [v_0, \ldots, \hat{v_i}, \ldots, v_n]$$

**단체적 호몰로지**: $H_n(K) = H_n(C_*(K), \partial)$

### 2.3 단체적 코호몰로지

**$n$-코체인**: $C^n(K) = \text{Hom}(C_n(K), \mathbb{Z})$

**코경계 연산자**: $\delta^n: C^n(K) \to C^{n+1}(K)$
$$(\delta^n \phi)(\sigma) = \sum_{i=0}^{n+1} (-1)^i \phi(\partial_i \sigma)$$

**단체적 코호몰로지**: $H^n(K) = H^n(C^*(K), \delta)$

---

## 3. 드 람 코호몰로지

### 3.1 미분형식과 외미분

**정의 3.1**: $n$차원 다양체 $M$에서 **$k$-형식**들의 공간:
$$\Omega^k(M) = \Gamma(\Lambda^k T^*M)$$

**외미분**: $d: \Omega^k(M) \to \Omega^{k+1}(M)$

**성질**:
1. $d^2 = 0$ (닐포텐트)
2. $d(\omega \wedge \eta) = d\omega \wedge \eta + (-1)^{\deg \omega} \omega \wedge d\eta$

### 3.2 드 람 복합체

**드 람 복합체**: 
$$0 \to \Omega^0(M) \xrightarrow{d} \Omega^1(M) \xrightarrow{d} \cdots \xrightarrow{d} \Omega^n(M) \to 0$$

**드 람 코호몰로지**: $H^k_{dR}(M) = \ker(d: \Omega^k \to \Omega^{k+1}) / \text{im}(d: \Omega^{k-1} \to \Omega^k)$

### 3.3 드 람 정리

**정리 3.1** (드 람): 매끄러운 다양체 $M$에 대해 표준적 동형사상이 존재:
$$H^k_{dR}(M) \cong H^k(M; \mathbb{R})$$

**증명의 핵심**: 
- 층 이론과 아치형 덮개(acyclic cover)
- 마이어-비에토리스 수열

### 3.4 드 람 코호몰로지의 계산

**계약가능한 다양체**: $H^k_{dR}(M) = 0$ for $k > 0$, $H^0_{dR}(M) = \mathbb{R}$

**구면**: $H^k_{dR}(S^n) = \begin{cases} \mathbb{R} & k = 0, n \\ 0 & \text{otherwise} \end{cases}$

**원환체**: $H^k_{dR}(T^n) = \mathbb{R}^{\binom{n}{k}}$

---

## 4. 체흐 코호몰로지

### 4.1 체흐 복합체

**열린 덮개**: $\mathcal{U} = \{U_\alpha\}_{\alpha \in A}$가 위상공간 $X$를 덮음

**체흐 $k$-코체인**: 
$$C^k(\mathcal{U}, \mathcal{F}) = \prod_{\alpha_0 < \cdots < \alpha_k} \mathcal{F}(U_{\alpha_0} \cap \cdots \cap U_{\alpha_k})$$

**체흐 코경계**: $\delta: C^k(\mathcal{U}, \mathcal{F}) \to C^{k+1}(\mathcal{U}, \mathcal{F})$
$$(\delta s)_{\alpha_0 \cdots \alpha_{k+1}} = \sum_{i=0}^{k+1} (-1)^i s_{\alpha_0 \cdots \hat{\alpha_i} \cdots \alpha_{k+1}}$$

### 4.2 체흐 코호몰로지

**체흐 코호몰로지**: $\check{H}^k(\mathcal{U}, \mathcal{F}) = H^k(C^*(\mathcal{U}, \mathcal{F}), \delta)$

**정제의 극한**: $\check{H}^k(X, \mathcal{F}) = \varinjlim_{\mathcal{U}} \check{H}^k(\mathcal{U}, \mathcal{F})$

### 4.3 체흐-드 람 동형사상

**정리 4.1**: 매끄러운 다양체에서 상수층 $\mathbb{R}$에 대해:
$$\check{H}^k(M, \mathbb{R}) \cong H^k_{dR}(M)$$

---

## 5. 층 코호몰로지

### 5.1 층의 정의

**정의 5.1**: 위상공간 $X$ 위의 **층(Sheaf)** $\mathcal{F}$는:
1. 각 열린집합 $U$에 아벨군 $\mathcal{F}(U)$ 할당
2. 제한 사상들: $\text{res}_{V,U}: \mathcal{F}(U) \to \mathcal{F}(V)$ for $V \subset U$
3. 층 공리들: 국소성과 아교질 성질

**예시**:
- 상수층: $\underline{\mathbb{R}}_X$
- 연속함수층: $\mathcal{C}^0_X$
- 매끄러운 함수층: $\mathcal{C}^{\infty}_X$
- 미분형식층: $\Omega^k_X$

### 5.2 층의 코호몰로지

**연접 분해**: $0 \to \mathcal{F} \to \mathcal{I}^0 \to \mathcal{I}^1 \to \cdots$

**층 코호몰로지**: $H^k(X, \mathcal{F}) = H^k(\Gamma(X, \mathcal{I}^*))$

### 5.3 레레이 정리

**정리 5.1** (레레이): 연접층들에 대한 아치형 분해가 존재

**적용**: 드 람 정리의 일반화

---

## 6. 스펙트럼 수열

### 6.1 필터된 복합체

**필터**: $F_p C^* \subset F_{p-1} C^* \subset \cdots$

**관련 등급군**: $E_r^{p,q}$

**미분**: $d_r: E_r^{p,q} \to E_r^{p+r, q-r+1}$

### 6.2 레레이-세르 스펙트럼 수열

**섬유화**: $F \to E \to B$

**$E_2$-항**: $E_2^{p,q} = H^p(B; H^q(F))$

**수렴**: $E_\infty^{p,q} \Rightarrow H^{p+q}(E)$

### 6.3 응용: 구면의 호모토피 군

**홉프 섬유화**: $S^1 \to S^3 \to S^2$

**호모토피 군 계산**: $\pi_3(S^2) = \mathbb{Z}$

---

## 7. 특성류와 체른-웨일 이론

### 7.1 체른 클래스

**복소 벡터 번들**: $E \to M$

**체른 클래스**: $c_k(E) \in H^{2k}(M; \mathbb{Z})$

**공리**:
1. $c_0(E) = 1$
2. $c_k(E \oplus F) = \sum_{i+j=k} c_i(E) \cup c_j(F)$
3. $f^* c_k(E) = c_k(f^* E)$

### 7.2 체른-웨일 구성

**연결**: $\nabla: \Gamma(E) \to \Omega^1(M, E)$

**곡률**: $F_\nabla \in \Omega^2(M, \text{End}(E))$

**체른 형식**: $c_k(E, \nabla) = \frac{1}{k!(2\pi i)^k} \text{tr}(F_\nabla^k)$

**정리**: $[c_k(E, \nabla)] = c_k(E) \in H^{2k}_{dR}(M)$

### 7.3 다른 특성류들

**폰트랴긴 클래스**: 실 벡터 번들에 대해
$$p_k(E) = (-1)^k c_k(E \otimes \mathbb{C}) \in H^{4k}(M; \mathbb{Q})$$

**오일러 클래스**: 방향화된 벡터 번들
$$e(E) \in H^{\text{rank}(E)}(M; \mathbb{Z})$$

**스티펠-휘트니 클래스**: mod 2 계수
$$w_k(E) \in H^k(M; \mathbb{Z}/2\mathbb{Z})$$

---

## 8. 인덱스 정리

### 8.1 아티야-싱어 인덱스 정리

**타원 연산자**: $D: \Gamma(E) \to \Gamma(F)$

**해석적 인덱스**: $\text{ind}(D) = \dim \ker D - \dim \text{coker} D$

**위상적 인덱스**: $\int_M \text{td}(TM) \text{ch}(E - F)$

**정리**: $\text{ind}(D) = \int_M \text{td}(TM) \text{ch}(E - F)$

### 8.2 토드 클래스와 체른 특성

**토드 클래스**: $\text{td}(E) = \prod \frac{x_i}{1 - e^{-x_i}}$

**체른 특성**: $\text{ch}(E) = \sum e^{x_i}$

### 8.3 응용들

**리만-로흐 정리**: 대수기하학에서의 인덱스 정리

**디랙 연산자**: $\text{ind}(\mathit{D}\mkern-2.5mu\llap{\scriptsize/}) = \int_M \hat{A}(TM)$

---

## 9. K-이론

### 9.1 위상적 K-이론

**K-군**: $K^0(X) = $ 벡터 번들들의 그로텐디크 군

**주기성**: $K^{i+2}(X) \cong K^i(X)$ (보트 주기성)

**베르나르-플러커 정리**: $K^0(\text{pt}) = \mathbb{Z}$

### 9.2 K-이론과 코호몰로지

**체른 특성**: $\text{ch}: K^0(X) \to H^{\text{even}}(X; \mathbb{Q})$

**리만-로흐-히르체브루치**: 
$$\text{ch}(f_! E) = f_*(\text{ch}(E) \cup \text{td}(T_f))$$

### 9.3 연산자 K-이론

**$C^*$-대수**: 연산자 대수의 K-이론

**바움-콘스 추측**: 군 $C^*$-대수의 K-이론

---

## 10. 비가환 기하학

### 10.1 콘스의 비가환 기하학

**스펙트럼 삼중체**: $(A, H, D)$
- $A$: 비가환 대수
- $H$: 힐버트 공간
- $D$: 디랙 연산자

**체른 특성**: 순환 코호몰로지를 통한 정의

### 10.2 순환 코호몰로지

**호흐실트 복합체**: $C_n(\mathcal{A}) = \mathcal{A}^{\otimes (n+1)}$

**순환 복합체**: 호흐실트 복합체의 변형

**순환 코호몰로지**: $HC^*(\mathcal{A})$

### 10.3 지수 공식

**비가환 지수 정리**: 스펙트럼 삼중체에서의 인덱스 공식

**표준모델**: 입자물리학의 비가환 기하학적 모델

---

## 11. 위상적 데이터 분석

### 11.1 지속적 호몰로지

**필터**: $X_0 \subset X_1 \subset \cdots \subset X_n$

**지속적 호몰로지**: $H_k(X_i) \to H_k(X_j)$ for $i \leq j$

**바코드**: 위상적 특징들의 생성과 소멸

### 11.2 리프스 복합체

**점 구름**: $P \subset \mathbb{R}^d$

**리프스 복합체**: $R(P, \epsilon) = $ 거리 $\leq \epsilon$인 점들의 단체 복합체

**체흐 복합체**: 공들의 교집합에 기반

### 11.3 응용들

**데이터 과학**: 고차원 데이터의 형태 분석

**생물정보학**: 단백질 구조의 위상적 분석

**신경과학**: 뇌 네트워크의 위상적 구조

---

## 12. 양자 코호몰로지

### 12.1 양자 변형

**양자 매개변수**: $q \in \mathbb{C}^*$

**양자 코호몰로지**: $QH^*(M)$

**Gromov-Witten 불변량**: 사상 $f: C \to M$의 모듈라이

### 12.2 미러 대칭성

**A-모델**: 심플렉틱 기하학

**B-모델**: 복소 기하학

**동형사상**: $QH^*(X) \cong H^*(Y)$ (거울 다양체들)

### 12.3 끈이론과의 연결

**위상적 끈이론**: 양자 코호몰로지의 물리적 해석

**플럭스 컴팩화**: 고차원에서의 차원 축소

---

## 13. 동기적 코호몰로지

### 13.1 동기

**그로텐디크의 동기**: 여러 코호몰로지 이론의 통합

**순수 동기**: 매끄러운 사영 다양체들의 범주

**표준 추측들**: 호지, 테이트, 쿤네트 추측

### 13.2 실현 함자들

**베티 실현**: $H_B: \text{Mot} \to \text{VecSp}_\mathbb{Q}$

**드 람 실현**: $H_{dR}: \text{Mot} \to \text{VecSp}_k$

**$l$-진 실현**: $H_l: \text{Mot} \to \text{VecSp}_{\mathbb{Q}_l}$

### 13.3 주기와 특수값

**주기 적분**: $\int_\gamma \omega$ (대수적 미분형식)

**$L$-함수의 특수값**: 동기와의 연결

---

## 14. 호모토피 이론

### 14.1 모델 카테고리

**약동형사상**: 호모토피 동형사상을 유도하는 사상

**섬유화와 여섬유화**: 호모토피론적 구조

**퀼런 공리**: 추상적 호모토피 이론

### 14.2 안정 호모토피 이론

**스펙트럼**: 안정 호모토피 범주의 객체

**Adams 스펙트럼 수열**: 안정 호모토피 군 계산

**크로모토피 이론**: 형식군과 안정 호모토피

### 14.3 고차 카테고리

**$\infty$-카테고리**: 호모토피 이론의 언어

**유도 범주**: 삼각범주의 일반화

**호모토피 타입 이론**: 컴퓨터 과학과의 연결

---

## 15. 계산 코호몰로지

### 15.1 알고리즘적 방법

**스미스 표준형**: 호몰로지 계산

**감축**: 단체 복합체의 크기 감소

**지속적 호몰로지 알고리즘**: 효율적인 바코드 계산

### 15.2 소프트웨어 도구

**SAGE**: 일반적인 수학 소프트웨어

**GUDHI**: 위상적 데이터 분석

**Perseus**: 지속적 호몰로지 계산

**Ripser**: 빠른 지속적 호몰로지

### 15.3 복잡도 분석

**시간 복잡도**: 매트릭스 감축의 복잡도

**공간 복잡도**: 메모리 효율적인 알고리즘

**근사 알고리즘**: 대규모 데이터를 위한 근사

---

## 결론

대수적 위상학과 코호몰로지는 **현대 수학의 통합 언어**가 되었습니다.

**이론적 깊이**:
- 기하학과 대수학의 완벽한 융합
- 국소와 전역의 미묘한 상호작용
- 추상화의 힘과 구체적 계산의 조화

**물리적 근본성**:
- 양자장론의 위상적 불변량
- 끈이론의 기하학적 구조
- 응축물질의 위상적 상
- 표준모델의 게이지 이상 현상

**계산적 혁신**:
- 위상적 데이터 분석의 발전
- 대규모 네트워크 분석
- 기계학습의 기하학적 접근
- 양자 컴퓨팅의 위상적 보호

**현대적 중요성**:
- 빅데이터의 위상적 구조 이해
- 생명과학의 복잡한 네트워크
- 신경과학의 뇌 연결성 분석
- 인공지능의 매니폴드 학습

코호몰로지에서 배운 **위상적 불변량의 개념**은 Week 2의 미분기하학을 완성하며, Week 3에서 다룰 **함수해석학과 최적화**로 자연스럽게 이어집니다.

대수적 위상학은 **추상적 사고의 최고봉**에서 출발하여 **현실 세계의 가장 복잡한 구조**를 이해하는 도구가 되었습니다. 21세기에는 **데이터의 형태를 읽는 수학**이 되어, **정보의 기하학**을 탐구하는 새로운 수학의 영역을 열고 있습니다.