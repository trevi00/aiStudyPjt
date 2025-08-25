# Day 59: 변분법과 오일러-라그랑주 방정식 (Calculus of Variations and Euler-Lagrange Equations)
## Week 3: Functional Analysis and Optimization

### 개요
변분법(Calculus of Variations)은 **함수공간에서의 최적화 이론**으로, 주어진 **범함수(Functional)**를 최적화하는 **함수**를 찾는 수학 분야입니다. **오일러-라그랑주 방정식**은 변분 문제의 **필요조건**을 제공하며, **물리학**, **공학**, **경제학**, **기계학습** 등에서 핵심적인 역할을 합니다. **브라키스토크론 문제**, **측지선**, **최소면**, **조화함수**, **최적제어**, **양자역학의 경로적분**, **딥러닝의 손실함수 최적화** 등은 모두 변분법의 응용입니다. **직접법**, **간접법**, **해밀턴 원리**, **뇌터 정리**, **임계점 이론** 등의 현대적 발전은 **편미분방정식**, **미분기하학**, **수리물리학**과 깊이 연결되어 있습니다.

---

## 1. 변분법의 기본 개념

### 1.1 범함수와 변분

**정의 1.1**: **범함수(Functional)**는 함수공간에서 실수로의 사상입니다:
$$J[y] = \int_a^b F(x, y(x), y'(x)) dx$$

여기서 $F(x, y, p)$는 **라그랑지안(Lagrangian)**

**변분(Variation)**: $y(x) + \epsilon \eta(x)$에서 $\epsilon \to 0$일 때의 1차 변화
$$\delta J = \lim_{\epsilon \to 0} \frac{d}{d\epsilon} J[y + \epsilon \eta]\bigg|_{\epsilon=0}$$

**기본 변분 문제**: 경계조건 $y(a) = A$, $y(b) = B$ 하에서 $J[y]$를 최소화

### 1.2 가토 미분과 프레셰 미분

**가토 미분**: 방향 $\eta$에서의 미분
$$DJ[y](\eta) = \lim_{\epsilon \to 0} \frac{J[y + \epsilon \eta] - J[y]}{\epsilon}$$

**프레셰 미분**: 강한 의미의 미분
$$J[y + h] = J[y] + DJ[y](h) + o(\|h\|)$$

**범함수의 연속성**: 적절한 함수공간에서의 위상적 성질

### 1.3 변분의 기본 공식

**1차 변분**: $\delta J = \int_a^b \left( \frac{\partial F}{\partial y} \eta + \frac{\partial F}{\partial y'} \eta' \right) dx$

**부분적분**: $\int_a^b \frac{\partial F}{\partial y'} \eta' dx = \left[ \frac{\partial F}{\partial y'} \eta \right]_a^b - \int_a^b \frac{d}{dx}\frac{\partial F}{\partial y'} \eta dx$

**기본 보조정리**: $\int_a^b g(x) \eta(x) dx = 0$ for all $\eta \in C_0^1[a,b] \Rightarrow g(x) = 0$

---

## 2. 오일러-라그랑주 방정식

### 2.1 기본 오일러-라그랑주 방정식

**정리 2.1**: 범함수 $J[y] = \int_a^b F(x, y, y') dx$가 $y = y^*(x)$에서 극값을 가지면:
$$\frac{\partial F}{\partial y} - \frac{d}{dx}\frac{\partial F}{\partial y'} = 0$$

이것이 **오일러-라그랑주 방정식**입니다.

**경계조건**: 
- **고정 경계**: $y(a) = A$, $y(b) = B$
- **자유 경계**: $\frac{\partial F}{\partial y'}\bigg|_{x=a,b} = 0$
- **혼합 경계**: 일부는 고정, 일부는 자유

### 2.2 다변수 함수의 경우

**다변수 범함수**: $J[u] = \int_\Omega F(x, u, \nabla u) dx$

**오일러-라그랑주 방정식**: 
$$\frac{\partial F}{\partial u} - \sum_{i=1}^n \frac{\partial}{\partial x_i}\frac{\partial F}{\partial u_{x_i}} = 0$$

**경계조건**: 
- **디리클레**: $u|_{\partial \Omega} = g$
- **노이만**: $\frac{\partial F}{\partial \nabla u} \cdot \nu|_{\partial \Omega} = 0$

### 2.3 고차 도함수를 포함하는 경우

**범함수**: $J[y] = \int_a^b F(x, y, y', y'') dx$

**오일러-포아송 방정식**: 
$$\frac{\partial F}{\partial y} - \frac{d}{dx}\frac{\partial F}{\partial y'} + \frac{d^2}{dx^2}\frac{\partial F}{\partial y''} = 0$$

**경계조건**: $y(a)$, $y'(a)$, $y(b)$, $y'(b)$ 중 일부 고정

---

## 3. 고전적인 변분 문제들

### 3.1 브라키스토크론 문제

**문제**: 중력장에서 두 점을 잇는 최속강하곡선

**설정**: $y$축이 아래 방향, 시작점 $(0,0)$, 끝점 $(a,b)$

**범함수**: $T = \int_0^a \frac{\sqrt{1 + (y')^2}}{\sqrt{2gy}} dx$ (시간 최소화)

**해**: 사이클로이드 곡선
$$x = r(\theta - \sin \theta), \quad y = r(1 - \cos \theta)$$

### 3.2 측지선 문제

**문제**: 곡면에서 두 점 사이의 최단거리

**유클리드 공간**: $J[y] = \int_a^b \sqrt{1 + (y')^2} dx$

**오일러-라그랑주**: $\frac{d}{dx}\frac{y'}{\sqrt{1 + (y')^2}} = 0$

**해**: 직선 $y = cx + d$

### 3.3 최소면 문제

**회전면의 최소면적**: $J[y] = 2\pi \int_a^b y\sqrt{1 + (y')^2} dx$

**오일러-라그랑주**: $\frac{d}{dx}\frac{yy'}{\sqrt{1 + (y')^2}} = \frac{\sqrt{1 + (y')^2}}{1}$

**해**: 현수선(catenoid) $y = c \cosh\left(\frac{x}{c}\right)$

### 3.4 등주문제

**문제**: 주어진 둘레로 둘러싸인 최대 면적

**범함수**: $A = \frac{1}{2}\int_0^{2\pi} r^2 d\theta$ (제약: $\int_0^{2\pi} \sqrt{r^2 + (r')^2} d\theta = L$)

**라그랑주 승수법**: $F = \frac{1}{2}r^2 + \lambda \sqrt{r^2 + (r')^2}$

**해**: 원 $r = $ 상수

---

## 4. 제약조건이 있는 변분 문제

### 4.1 등주변분 문제

**일반 형태**: $J[y]$ 최적화, 제약 $K[y] = 0$

**라그랑주 승수법**: $L[y] = J[y] + \lambda K[y]$

**필요조건**: $\frac{\delta L}{\delta y} = 0$, $K[y] = 0$

### 4.2 홀로노믹 제약

**점 제약**: $\phi(x, y(x)) = 0$

**적분 제약**: $\int_a^b G(x, y, y') dx = C$

**미분 제약**: $\psi(x, y, y') = 0$

### 4.3 변분 원리의 응용

**페르마 원리**: 빛의 경로는 광학적 거리를 최소화
$$J[y] = \int_a^b n(x, y)\sqrt{1 + (y')^2} dx$$

**해밀턴 원리**: 작용적분 $S = \int L dt$의 정류값
$$L = T - V = \frac{1}{2}m\dot{q}^2 - V(q)$$

---

## 5. 뇌터 정리와 보존법칙

### 5.1 연속 대칭성과 보존법칙

**뇌터 정리**: 작용 $S = \int L(q, \dot{q}, t) dt$가 연속변환군에 대해 불변이면, 대응하는 보존량이 존재

**시간 평행이동**: $t \to t + \epsilon$ $\Rightarrow$ 에너지 보존
$$E = \sum_i \frac{\partial L}{\partial \dot{q}_i}\dot{q}_i - L = \text{const}$$

**공간 평행이동**: $q \to q + \epsilon$ $\Rightarrow$ 운동량 보존
$$p_i = \frac{\partial L}{\partial \dot{q}_i} = \text{const}$$

**회전 대칭**: 각운동량 보존

### 5.2 일반화된 뇌터 정리

**게이지 대칭성**: 국소 변환에 대한 불변성

**응력-에너지 텐서**: $T_{\mu\nu} = \frac{2}{\sqrt{-g}}\frac{\delta S}{\delta g^{\mu\nu}}$

**워드-다카하시 항등식**: 양자장론에서의 대칭성

### 5.3 위상적 보존법칙

**위상적 전하**: $Q = \int \omega$ (위상적 불변량)

**솔리톤**: 위상적으로 보호된 해

**인스탄톤**: 가상시간에서의 고전해

---

## 6. 해밀턴 정식과 상공간

### 6.1 르장드르 변환

**일반화된 운동량**: $p_i = \frac{\partial L}{\partial \dot{q}_i}$

**해밀토니안**: $H(q, p, t) = \sum_i p_i \dot{q}_i - L(q, \dot{q}, t)$

**르장드르 변환의 조건**: $\det\left(\frac{\partial^2 L}{\partial \dot{q}_i \partial \dot{q}_j}\right) \neq 0$

### 6.2 해밀턴 방정식

**정준 방정식**: 
$$\dot{q}_i = \frac{\partial H}{\partial p_i}, \quad \dot{p}_i = -\frac{\partial H}{\partial q_i}$$

**상공간**: $(q, p) \in \mathbb{R}^{2n}$

**심플렉틱 구조**: $\omega = \sum_i dq_i \wedge dp_i$

### 6.3 정준변환

**생성함수**: $F(q, Q, t)$, $F(q, P, t)$, $F(p, Q, t)$, $F(p, P, t)$

**변환 방정식**: 
$$p_i = \frac{\partial F}{\partial q_i}, \quad P_i = -\frac{\partial F}{\partial Q_i}$$

**리우빌 정리**: 위상공간 부피의 보존

---

## 7. 직접법과 리츠 방법

### 7.1 직접법의 원리

**아이디어**: 함수공간에서의 최소화를 유한차원 최적화로 근사

**허용함수**: 경계조건을 만족하는 함수들의 집합

**근사 함수**: $y_n(x) = \sum_{i=1}^n a_i \phi_i(x)$ (기저함수 $\{\phi_i\}$)

### 7.2 리츠 방법

**절차**:
1. 기저함수 $\{\phi_i\}$ 선택
2. $J[y_n] = J\left(\sum a_i \phi_i\right)$ 계산
3. $\frac{\partial J}{\partial a_i} = 0$ 해결

**수렴성**: 적절한 조건 하에서 $y_n \to y^*$ in appropriate norm

### 7.3 갤러킨 방법

**약형식**: $\int_a^b \left(\frac{\partial F}{\partial y} - \frac{d}{dx}\frac{\partial F}{\partial y'}\right) \phi_i dx = 0$

**가중잔차법**: 잔차를 기저함수들과 직교화

**유한요소법**: 조각별 다항식 기저 사용

---

## 8. 이계 변분과 안정성

### 8.1 이계 변분

**이계 변분**: 
$$\delta^2 J = \int_a^b \left( F_{yy}\eta^2 + 2F_{yy'}\eta\eta' + F_{y'y'}\eta'^2 \right) dx$$

**르장드르 조건**: $F_{y'y'} \geq 0$ (약한 조건)

**강한 르장드르 조건**: $F_{y'y'} > 0$

### 8.2 야코비 조건

**야코비 방정식**: 
$$\frac{d}{dx}\left(F_{y'y'}\eta'\right) - F_{yy}\eta = 0$$

**켤레점**: 야코비 방정식의 비자명해가 경계에서 0이 되는 점

**야코비 조건**: 구간 내에 켤레점이 없어야 함

### 8.3 바이어슈트라스 조건

**바이어슈트라스 함수**: $E(x, y, p, q) = F(x, y, q) - F(x, y, p) - (q-p)F_p(x, y, p)$

**바이어슈트라스 조건**: $E(x, y^*, y'^*, q) \geq 0$ for all $q$

**강최소**: 모든 이웃 함수에 대해 최소

---

## 9. 현대적 변분법

### 9.1 임계점 이론

**산고개 정리**: 두 점을 연결하는 경로의 최대값의 최소값

**미니맥스 특성화**: $\inf_\gamma \max_{t \in [0,1]} J[\gamma(t)]$

**몰스 이론**: 임계점의 인덱스와 위상적 성질

### 9.2 단조법과 변분 부등식

**단조 연산자**: $\langle Au - Av, u - v \rangle \geq 0$

**변분 부등식**: $\langle Au^*, v - u^* \rangle \geq 0$ for all $v \in K$

**보완성 문제**: $0 \leq u \perp Au \geq 0$

### 9.3 Γ-수렴성

**Γ-극한**: 범함수열의 일반화된 수렴성

**균일화**: 주기적 구조의 극한 거동

**자유불연속 문제**: 불연속성을 허용하는 변분 문제

---

## 10. 기하학적 변분 문제

### 10.1 최소면과 평균곡률

**최소면 방정식**: $\Delta u = 0$ (등온 좌표계에서)

**평균곡률**: $H = \frac{1}{2}\text{tr}(\text{II})$ (제2기본형식의 trace)

**가우스 지도**: $N: M \to S^2$

### 10.2 조화지도

**에너지 범함수**: $E[\phi] = \frac{1}{2}\int_M |\nabla \phi|^2 dV$

**조화지도 방정식**: $\Delta \phi + \text{connection terms} = 0$

**사키-우를렌벡 정리**: 호모토피 클래스에서의 에너지 최소화

### 10.3 야마베 문제

**야마베 범함수**: $J[u] = \frac{\int_M |\nabla u|^2 + \frac{n-2}{4(n-1)}R u^2}{\left(\int_M |u|^{2^*}\right)^{2/2^*}}$

**야마베 방정식**: $\Delta u + \frac{n-2}{4(n-1)}R u = u^{2^*-1}$

**소볼레프 임계지수**: $2^* = \frac{2n}{n-2}$

---

## 11. 물리학에서의 변분 원리

### 11.1 고전역학

**해밀턴 원리**: $\delta S = \delta \int_{t_1}^{t_2} L dt = 0$

**최소작용 원리**: 실제 경로는 작용적분을 극값화

**라그랑주 역학**: 일반화 좌표계에서의 운동방정식

### 11.2 장론

**클라인-고든 방정식**: $\square \phi + m^2 \phi = 0$

**양-밀스 방정식**: $D_\mu F^{\mu\nu} = 0$

**아인슈타인 방정식**: $R_{\mu\nu} - \frac{1}{2}Rg_{\mu\nu} = 8\pi T_{\mu\nu}$

### 11.3 양자역학

**경로적분**: $\langle q_f | q_i \rangle = \int \mathcal{D}q \exp\left(\frac{i}{\hbar}S[q]\right)$

**정류위상근사**: $\hbar \to 0$ 극한에서 고전경로

**인스탄톤**: 터널링 진폭의 계산

---

## 12. 수치적 방법

### 12.1 유한요소법

**약형식**: $\int_\Omega \nabla u \cdot \nabla v dx = \int_\Omega f v dx$

**갤러킨 이산화**: $u_h = \sum_i u_i \phi_i$

**강성행렬**: $K_{ij} = \int_\Omega \nabla \phi_i \cdot \nabla \phi_j dx$

### 12.2 스펙트럼 방법

**푸리에 방법**: 주기적 경계조건

**체비셰프 방법**: 체비셰프 다항식 기저

**르장드르 방법**: 르장드르 다항식 기저

### 12.3 적응적 방법

**오차 추정**: 사후 오차 지시자

**메시 개선**: $h$-개선과 $p$-개선

**멀티그리드**: 다중해상도 해법

---

## 13. 최적제어 이론

### 13.1 변분 접근법

**최적제어 문제**: $\min_{u} J[x, u] = \int_0^T L(x(t), u(t), t) dt + \phi(x(T))$

**제약**: $\dot{x} = f(x, u, t)$, $x(0) = x_0$

**해밀토니안**: $H = L + \lambda^T f$

### 13.2 폰트랴긴 최대원리

**필요조건**: 
- $\dot{x} = \frac{\partial H}{\partial \lambda}$
- $\dot{\lambda} = -\frac{\partial H}{\partial x}$
- $\frac{\partial H}{\partial u} = 0$ (내부해의 경우)

**경계조건**: $\lambda(T) = \frac{\partial \phi}{\partial x}(x(T))$

### 13.3 동적 계획법

**벨만 방정식**: $\frac{\partial V}{\partial t} + \min_u \left[ L + \frac{\partial V}{\partial x} f \right] = 0$

**해밀턴-야코비-벨만**: 최적 궤환제어

**점성해**: 일반화된 해의 개념

---

## 14. 기계학습에서의 변분법

### 14.1 경험적 위험 최소화

**손실함수**: $L(y, f(x))$

**정규화**: $J[f] = \frac{1}{n}\sum_{i=1}^n L(y_i, f(x_i)) + \lambda R[f]$

**RKHS**: 재생핵 힐버트 공간에서의 정규화

### 14.2 변분 베이즈

**증거 하한**: $\log p(x) \geq \mathcal{L}(q) = \mathbb{E}_q[\log p(x,z)] - \mathbb{E}_q[\log q(z)]$

**KL 발산**: $D_{KL}(q||p) = \int q \log \frac{q}{p}$

**평균장 근사**: $q(z) = \prod_i q_i(z_i)$

### 14.3 생성모델

**VAE**: $\mathcal{L} = \mathbb{E}_{q(z|x)}[\log p(x|z)] - D_{KL}(q(z|x)||p(z))$

**GAN**: $\min_G \max_D V(D,G) = \mathbb{E}_{x}[\log D(x)] + \mathbb{E}_{z}[\log(1-D(G(z)))]$

**최적 수송**: 와서슈타인 거리의 최소화

---

## 15. 현대적 발전과 응용

### 15.1 자유경계 문제

**장애물 문제**: $\min \int \frac{1}{2}|\nabla u|^2 dx$ subject to $u \geq \psi$

**자유경계**: $\{x : u(x) = \psi(x)\}$의 경계

**정칙성 이론**: 자유경계의 매끄러움

### 15.2 비국소 변분 문제

**분수 라플라시안**: $(-\Delta)^s u = C \int \frac{u(x) - u(y)}{|x-y|^{n+2s}} dy$

**페리드미터**: $P(E) = \int_{\partial E} 1 dS$

**비국소 평균곡률**: 장거리 상호작용을 갖는 계면

### 15.3 확률적 변분법

**확률적 최적제어**: 브라운 운동을 포함하는 시스템

**말리아뱅 계산법**: 무한차원에서의 확률적 변분법

**거대편차 원리**: 확률적 시스템의 드문 사건

### 15.4 양자 변분법

**밀도범함수 이론**: $E[n] = T[n] + V[n] + E_{xc}[n]$

**하트리-폭 방법**: 다체 파동함수의 변분적 근사

**양자 몬테카를로**: 변분 원리를 이용한 기저상태 계산

---

## 결론

변분법은 **현대 수학과 물리학의 통합 언어**가 되었습니다.

**수학적 우아함**:
- 기하학적 직관과 해석적 엄밀성의 완벽한 조화
- 유한차원 최적화의 자연스러운 일반화
- 대칭성과 보존법칙의 깊은 연결

**물리적 근본성**:
- 자연의 최소원리와 변분 원리
- 고전역학에서 양자장론까지의 통일된 관점
- 대칭성이 물리법칙을 결정하는 뇌터의 통찰

**계산적 혁신**:
- 유한요소법과 스펙트럼 방법의 이론적 토대
- 최적제어와 동적 계획법
- 기계학습의 최적화 알고리즘

**현대적 중요성**:
- 딥러닝의 손실함수 최적화
- 영상처리의 변분 모델
- 경제학의 최적화 이론
- 생물학의 진화적 최적화

변분법에서 배운 **최적화의 필요조건과 충분조건**은 Day 60에서 다룰 **볼록 해석학과 최적화 이론**으로 자연스럽게 이어지며, 더 나아가 **현대 최적화의 모든 분야**의 토대가 됩니다.

변분법은 **아름다움과 유용성**을 완벽하게 결합한 수학의 보석입니다. 17세기 베르누이 형제의 브라키스토크론 문제에서 시작되어, 21세기에는 **인공지능과 양자기술**의 핵심 도구가 되었습니다. 자연이 따르는 **최소원리**를 수학적으로 정형화한 변분법은, 이제 **인공지능이 학습하는 원리**까지 설명하는 보편적 이론이 되었습니다.