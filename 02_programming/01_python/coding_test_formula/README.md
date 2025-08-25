# 🎯 코딩테스트 알고리즘 공식집 (Coding Test Formula Book)

## 📚 목차
1. [시간복잡도 빠른 판단법](#1-시간복잡도-빠른-판단법)
2. [자료구조 선택 공식](#2-자료구조-선택-공식)
3. [정렬 알고리즘 선택 공식](#3-정렬-알고리즘-선택-공식)
4. [탐색 알고리즘 패턴](#4-탐색-알고리즘-패턴)
5. [그래프 문제 접근법](#5-그래프-문제-접근법)
6. [DP 문제 판별 및 해결법](#6-dp-문제-판별-및-해결법)
7. [그리디 적용 조건](#7-그리디-적용-조건)
8. [문자열 처리 패턴](#8-문자열-처리-패턴)
9. [수학/정수론 공식](#9-수학정수론-공식)
10. [최적화 테크닉](#10-최적화-테크닉)

---

## 1. 시간복잡도 빠른 판단법

### ⏱️ 입력 크기별 허용 복잡도 (1초 기준)
```
N ≤ 10        → O(N!)     가능
N ≤ 20        → O(2^N)    가능
N ≤ 100       → O(N^4)    가능
N ≤ 500       → O(N^3)    가능
N ≤ 5,000     → O(N^2)    가능
N ≤ 100,000   → O(N log N) 가능
N ≤ 1,000,000 → O(N)      가능
N > 10,000,000 → O(log N)  또는 O(1) 필요
```

### 📊 연산 횟수 계산 공식
```python
# 1초 = 약 10^8 연산
# 시간제한(초) × 10^8 = 허용 연산 횟수
```

---

## 2. 자료구조 선택 공식

### 🗂️ 상황별 최적 자료구조
```
빠른 삽입/삭제 (양 끝)     → deque
빠른 삽입/삭제 (중간)      → linked list
빠른 검색 (key-value)     → dict (해시맵)
빠른 검색 (존재 여부)      → set
자동 정렬 유지            → heapq (최소힙)
범위 검색                → BST, Segment Tree
순서 유지 + 빠른 검색     → OrderedDict
중복 허용 + 정렬          → list + sort
우선순위 큐              → heapq
```

---

## 3. 정렬 알고리즘 선택 공식

### 🔀 상황별 정렬 선택
```
기본 정렬               → sorted() / sort()     O(N log N)
부분 정렬 (K개만)       → heapq.nlargest()      O(N log K)
거의 정렬된 데이터      → 삽입정렬              O(N)
안정정렬 필요          → merge sort            O(N log N)
메모리 제약            → heap sort             O(N log N)
특정 범위 정수         → counting sort         O(N + K)
```

---

## 4. 탐색 알고리즘 패턴

### 🔍 탐색 문제 판별법
```python
# 이진 탐색 조건
- 정렬된 데이터
- 특정 값 찾기
- "최소값의 최대" or "최대값의 최소"

# BFS 사용 조건
- 최단 경로 (가중치 없음)
- 레벨별 탐색
- 최소 횟수

# DFS 사용 조건
- 모든 경로 탐색
- 백트래킹
- 사이클 검출
```

---

## 5. 그래프 문제 접근법

### 🔗 그래프 알고리즘 선택
```
최단 경로 (가중치 X)        → BFS
최단 경로 (가중치 O, 양수)   → Dijkstra
최단 경로 (음수 가능)       → Bellman-Ford
모든 정점 최단 경로         → Floyd-Warshall
최소 신장 트리             → Kruskal / Prim
위상 정렬                 → DFS / BFS (진입차수)
강한 연결 요소             → Kosaraju / Tarjan
```

---

## 6. DP 문제 판별 및 해결법

### 💎 DP 적용 신호
```
1. "경우의 수" 구하기
2. "최적값" (최대/최소) 구하기
3. 부분 문제가 겹침
4. 최적 부분 구조

DP 접근 공식:
1) 상태 정의: dp[i] = ?
2) 점화식 도출: dp[i] = f(dp[i-1], ...)
3) 초기값 설정: dp[0] = ?
4) 구현 (Top-down or Bottom-up)
```

### 📝 대표 DP 패턴
```python
# 1차원 DP
dp[i] = max(dp[i-1], dp[i-2] + arr[i])  # 계단 오르기

# 2차원 DP
dp[i][j] = dp[i-1][j] + dp[i][j-1]      # 경로의 수

# 배낭 문제
dp[i][w] = max(dp[i-1][w], dp[i-1][w-weight[i]] + value[i])
```

---

## 7. 그리디 적용 조건

### 🎯 그리디 검증 공식
```
1. 탐욕 선택 속성: 현재 최선 = 전체 최선
2. 최적 부분 구조: 부분 최적해 → 전체 최적해

그리디 적용 가능 신호:
- "가장 큰/작은 것부터"
- "정렬 후 순서대로"
- 활동 선택 문제
- 거스름돈 문제 (화폐 단위가 배수)
```

---

## 8. 문자열 처리 패턴

### 📝 문자열 알고리즘
```python
# 팰린드롬 검사
s == s[::-1]

# 부분 문자열 검색
- 단순: in 연산자           O(NM)
- KMP: 패턴 매칭           O(N+M)
- Rabin-Karp: 해시 기반    O(N+M)

# 접두사/접미사
s.startswith() / s.endswith()

# 아나그램
sorted(s1) == sorted(s2)
Counter(s1) == Counter(s2)
```

---

## 9. 수학/정수론 공식

### 🔢 필수 수학 공식
```python
# 소수 판별
def is_prime(n):
    if n < 2: return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0: return False
    return True

# 에라토스테네스의 체
def sieve(n):
    prime = [True] * (n + 1)
    prime[0] = prime[1] = False
    for i in range(2, int(n**0.5) + 1):
        if prime[i]:
            for j in range(i*i, n+1, i):
                prime[j] = False
    return prime

# 최대공약수 (유클리드 호제법)
def gcd(a, b):
    while b:
        a, b = b, a % b
    return a

# 최소공배수
def lcm(a, b):
    return a * b // gcd(a, b)

# 조합 (nCr)
from math import comb
# 또는
dp[n][r] = dp[n-1][r-1] + dp[n-1][r]

# 순열 (nPr)
from math import perm
# 또는
n! / (n-r)!
```

---

## 10. 최적화 테크닉

### ⚡ 파이썬 최적화 공식

#### 1. 입출력 최적화
```python
import sys
input = sys.stdin.readline
print = sys.stdout.write
```

#### 2. 자료구조 최적화
```python
# 리스트 대신 deque (양끝 작업)
from collections import deque

# 리스트 컴프리헨션 사용
result = [x*2 for x in arr]  # map보다 빠름

# set/dict for O(1) lookup
if x in seen_set:  # list는 O(N), set은 O(1)
```

#### 3. 연산 최적화
```python
# 비트 연산 활용
x * 2   → x << 1
x // 2  → x >> 1
x % 2   → x & 1

# 다중 할당
a, b = b, a  # swap

# enumerate 사용
for i, val in enumerate(arr):
    # index와 value 동시 사용
```

#### 4. 메모이제이션
```python
from functools import lru_cache

@lru_cache(maxsize=None)
def dp(n):
    if n <= 1: return n
    return dp(n-1) + dp(n-2)
```

#### 5. 자주 사용하는 임포트
```python
import sys
from collections import deque, defaultdict, Counter
from itertools import combinations, permutations, product
from heapq import heappush, heappop, heapify
from bisect import bisect_left, bisect_right
from math import gcd, lcm, ceil, floor, sqrt
```

---

## 🎯 문제 유형별 접근 공식

### 배열/리스트
- 투 포인터: 정렬 → 양끝에서 시작
- 슬라이딩 윈도우: 고정 크기 구간
- 누적합: prefix_sum[i] - prefix_sum[j]

### 스택/큐
- 괄호 매칭 → 스택
- 레벨 순회 → 큐
- 히스토그램 최대 넓이 → 스택

### 트리
- 순회: 전위(NLR), 중위(LNR), 후위(LRN)
- LCA: 최소 공통 조상
- 지름: 두 번의 DFS

### 그래프
- 연결 요소: DFS/BFS로 방문 체크
- 사이클: 방문 상태 3가지 (미방문, 방문중, 완료)
- 이분 그래프: 색칠하기 (2-coloring)

---

## 📋 코딩테스트 체크리스트

### 문제 읽기
- [ ] 입력 범위 확인 (N의 크기)
- [ ] 시간 제한 확인
- [ ] 메모리 제한 확인
- [ ] 예외 케이스 확인

### 알고리즘 선택
- [ ] 시간복잡도 계산
- [ ] 공간복잡도 계산
- [ ] 자료구조 선택
- [ ] 알고리즘 패턴 매칭

### 구현
- [ ] 엣지 케이스 처리
- [ ] 인덱스 범위 체크
- [ ] 초기값 설정
- [ ] 반환값 확인

### 최적화
- [ ] 불필요한 연산 제거
- [ ] 중복 계산 제거 (메모이제이션)
- [ ] 입출력 최적화
- [ ] 자료구조 최적화

---

이 공식집을 참고하여 코딩테스트 문제를 체계적으로 접근하세요!