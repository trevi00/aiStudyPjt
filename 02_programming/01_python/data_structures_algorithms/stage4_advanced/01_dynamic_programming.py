"""
데이터 구조와 알고리즘 4단계: 심화 (Advanced)
Week 1-3 - 동적 계획법 (Dynamic Programming)

학습 목표:
1. 동적 계획법의 기본 원리와 설계 패턴
2. 메모이제이션과 테이블화 기법
3. 최적 부분 구조와 중복 부분 문제 이해
4. 실제 문제에 DP 적용 (피보나치, 배낭, LCS 등)
"""

import time
from typing import List, Dict, Tuple, Any, Optional
from functools import lru_cache
import sys


class DynamicProgrammingAnalyzer:
    """동적 계획법 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
        self.memo_cache = {}
    
    def dp_concepts(self):
        """동적 계획법 기본 개념"""
        print("=== 동적 계획법 (Dynamic Programming) 기본 개념 ===")
        print()
        print("💡 동적 계획법이란?")
        print("- 복잡한 문제를 작은 하위 문제들로 분할하여 해결")
        print("- 하위 문제의 해를 저장하여 중복 계산 방지")
        print("- 최적화 문제 해결에 주로 사용")
        print("- 시간 복잡도를 지수에서 다항시간으로 개선")
        print()
        
        print("🔑 동적 계획법의 필수 조건:")
        conditions = [
            ("최적 부분 구조", "전체 문제의 최적해가 부분 문제의 최적해로 구성"),
            ("중복 부분 문제", "같은 부분 문제가 여러 번 발생"),
            ("무후효성", "현재 상태가 미래 결정에만 영향을 미침")
        ]
        
        for condition, description in conditions:
            print(f"   • {condition:12}: {description}")
        print()
        
        print("🛠️ DP 구현 방법:")
        print("1. 메모이제이션 (Memoization) - Top-down")
        print("   - 재귀 함수에 캐싱 추가")
        print("   - 필요한 하위 문제만 계산")
        print("   - 구현이 직관적")
        print()
        print("2. 테이블화 (Tabulation) - Bottom-up")
        print("   - 반복문으로 작은 문제부터 해결")
        print("   - 모든 하위 문제를 계산")
        print("   - 공간 최적화 용이")
        print()
        
        self.examples_run.append("dp_concepts")
    
    def fibonacci_dp_demo(self):
        """피보나치 수열을 통한 DP 기법 비교"""
        print("=== 피보나치 수열로 배우는 DP 기법 ===")
        print()
        
        n = 35
        print(f"🔢 피보나치 {n}번째 수 계산 비교")
        print()
        
        # 1. 순수 재귀 (비효율적)
        print("1️⃣ 순수 재귀 방식:")
        start_time = time.time()
        result_naive = self.fibonacci_naive(min(n, 30))  # 시간 절약을 위해 작은 수로
        naive_time = time.time() - start_time
        print(f"   결과: {result_naive}")
        print(f"   시간: {naive_time:.4f}초")
        print(f"   시간복잡도: O(2^n) - 지수 시간")
        print()
        
        # 2. 메모이제이션 (Top-down)
        print("2️⃣ 메모이제이션 (Top-down):")
        self.memo_cache.clear()
        start_time = time.time()
        result_memo = self.fibonacci_memoization(n)
        memo_time = time.time() - start_time
        print(f"   결과: {result_memo}")
        print(f"   시간: {memo_time:.4f}초")
        print(f"   캐시 크기: {len(self.memo_cache)}")
        print(f"   시간복잡도: O(n)")
        print()
        
        # 3. 테이블화 (Bottom-up)
        print("3️⃣ 테이블화 (Bottom-up):")
        start_time = time.time()
        result_table = self.fibonacci_tabulation(n)
        table_time = time.time() - start_time
        print(f"   결과: {result_table}")
        print(f"   시간: {table_time:.4f}초")
        print(f"   시간복잡도: O(n), 공간복잡도: O(n)")
        print()
        
        # 4. 공간 최적화된 버전
        print("4️⃣ 공간 최적화 (O(1) 공간):")
        start_time = time.time()
        result_optimized = self.fibonacci_space_optimized(n)
        optimized_time = time.time() - start_time
        print(f"   결과: {result_optimized}")
        print(f"   시간: {optimized_time:.4f}초")
        print(f"   공간복잡도: O(1)")
        print()
        
        # 성능 비교 시각화
        print("📊 성능 개선 효과:")
        if naive_time > 0:
            memo_speedup = naive_time / memo_time if memo_time > 0 else float('inf')
            print(f"   메모이제이션 속도 향상: {memo_speedup:.0f}배")
        
        print(f"   메모리 사용량 비교:")
        print(f"   - 순수 재귀: O(n) (재귀 스택)")
        print(f"   - 메모이제이션: O(n) (캐시 + 재귀 스택)")
        print(f"   - 테이블화: O(n) (테이블)")
        print(f"   - 공간 최적화: O(1)")
        
        print()
        self.examples_run.append("fibonacci_dp_demo")
    
    def fibonacci_naive(self, n: int) -> int:
        """순수 재귀 피보나치 (비효율적)"""
        if n <= 1:
            return n
        return self.fibonacci_naive(n-1) + self.fibonacci_naive(n-2)
    
    def fibonacci_memoization(self, n: int) -> int:
        """메모이제이션을 사용한 피보나치"""
        if n in self.memo_cache:
            return self.memo_cache[n]
        
        if n <= 1:
            result = n
        else:
            result = self.fibonacci_memoization(n-1) + self.fibonacci_memoization(n-2)
        
        self.memo_cache[n] = result
        return result
    
    def fibonacci_tabulation(self, n: int) -> int:
        """테이블화를 사용한 피보나치"""
        if n <= 1:
            return n
        
        dp = [0] * (n + 1)
        dp[1] = 1
        
        for i in range(2, n + 1):
            dp[i] = dp[i-1] + dp[i-2]
        
        return dp[n]
    
    def fibonacci_space_optimized(self, n: int) -> int:
        """공간 최적화된 피보나치"""
        if n <= 1:
            return n
        
        prev2, prev1 = 0, 1
        
        for i in range(2, n + 1):
            current = prev1 + prev2
            prev2 = prev1
            prev1 = current
        
        return prev1
    
    def longest_common_subsequence(self):
        """최장 공통 부분 수열 (LCS) 문제"""
        print("=== 최장 공통 부분 수열 (LCS) ===")
        print()
        print("📝 문제 정의:")
        print("- 두 문자열에서 공통으로 나타나는 가장 긴 부분 수열 찾기")
        print("- 부분 수열: 원소들의 순서를 유지하며 일부 원소 제거")
        print("- 응용: 텍스트 비교, DNA 서열 분석, 파일 diff")
        print()
        
        # 예시 문자열
        text1 = "ABCDGH"
        text2 = "AEDFHR"
        
        print(f"🔤 예시:")
        print(f"   문자열 1: {text1}")
        print(f"   문자열 2: {text2}")
        print()
        
        # LCS 길이 계산
        lcs_length = self.lcs_length_dp(text1, text2)
        print(f"📏 LCS 길이: {lcs_length}")
        
        # 실제 LCS 문자열 구성
        lcs_string = self.lcs_construct(text1, text2)
        print(f"📄 LCS 문자열: '{lcs_string}'")
        print()
        
        # DP 테이블 시각화
        print("🔢 DP 테이블 시각화:")
        self.visualize_lcs_table(text1, text2)
        
        # 다른 예시로 더 복잡한 케이스 테스트
        print("\n🧮 복잡한 예시:")
        complex_text1 = "PROGRAMMING"
        complex_text2 = "ALGORITHMS"
        
        complex_lcs_length = self.lcs_length_dp(complex_text1, complex_text2)
        complex_lcs_string = self.lcs_construct(complex_text1, complex_text2)
        
        print(f"   문자열 1: {complex_text1}")
        print(f"   문자열 2: {complex_text2}")
        print(f"   LCS 길이: {complex_lcs_length}")
        print(f"   LCS 문자열: '{complex_lcs_string}'")
        
        print()
        self.examples_run.append("longest_common_subsequence")
    
    def lcs_length_dp(self, text1: str, text2: str) -> int:
        """LCS 길이 계산 (Bottom-up DP)"""
        m, n = len(text1), len(text2)
        
        # DP 테이블 초기화
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        # DP 테이블 채우기
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if text1[i-1] == text2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    def lcs_construct(self, text1: str, text2: str) -> str:
        """실제 LCS 문자열 구성"""
        m, n = len(text1), len(text2)
        
        # DP 테이블 구성
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if text1[i-1] == text2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        # LCS 역추적
        lcs = []
        i, j = m, n
        
        while i > 0 and j > 0:
            if text1[i-1] == text2[j-1]:
                lcs.append(text1[i-1])
                i -= 1
                j -= 1
            elif dp[i-1][j] > dp[i][j-1]:
                i -= 1
            else:
                j -= 1
        
        return ''.join(reversed(lcs))
    
    def visualize_lcs_table(self, text1: str, text2: str):
        """LCS DP 테이블 시각화"""
        m, n = len(text1), len(text2)
        
        # DP 테이블 구성
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if text1[i-1] == text2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        # 테이블 출력
        print("     ", end="")
        for char in text2:
            print(f"{char:3}", end="")
        print()
        
        for i in range(m + 1):
            if i == 0:
                print("   ", end="")
            else:
                print(f"{text1[i-1]:3}", end="")
            
            for j in range(n + 1):
                print(f"{dp[i][j]:3}", end="")
            print()
    
    def knapsack_problem(self):
        """배낭 문제 (0/1 Knapsack)"""
        print("=== 배낭 문제 (0/1 Knapsack) ===")
        print()
        print("🎒 문제 정의:")
        print("- 용량이 제한된 배낭에 최대 가치의 물건들을 담기")
        print("- 각 물건은 가져가거나 두고 가거나 (0/1)")
        print("- 물건을 쪼갤 수 없음")
        print("- 최적화 문제의 대표적 예")
        print()
        
        # 예시 데이터
        items = [
            ("보석", 10, 60),    # (이름, 무게, 가치)
            ("금괴", 20, 100),
            ("은괴", 30, 120),
            ("동전", 15, 80),
            ("시계", 5, 40)
        ]
        
        capacity = 50
        
        print(f"📦 배낭 용량: {capacity}")
        print("📋 물건 목록:")
        print(f"{'물건':8} | {'무게':6} | {'가치':6} | {'가치밀도':8}")
        print("-" * 35)
        
        for name, weight, value in items:
            density = value / weight
            print(f"{name:8} | {weight:6} | {value:6} | {density:8.2f}")
        print()
        
        # DP로 해결
        max_value, selected_items = self.knapsack_dp(items, capacity)
        
        print("🎯 최적해:")
        print(f"   최대 가치: {max_value}")
        print("   선택된 물건:")
        
        total_weight = 0
        for item in selected_items:
            name, weight, value = item
            print(f"   - {name}: 무게 {weight}, 가치 {value}")
            total_weight += weight
        
        print(f"   총 무게: {total_weight}/{capacity}")
        print()
        
        # Greedy vs DP 비교
        print("🔄 탐욕 알고리즘과 비교:")
        greedy_value, greedy_items = self.knapsack_greedy(items, capacity)
        
        print(f"   탐욕 알고리즘 결과: {greedy_value}")
        print(f"   DP 결과: {max_value}")
        print(f"   개선 효과: {max_value - greedy_value} 만큼 더 좋음")
        
        print()
        self.examples_run.append("knapsack_problem")
    
    def knapsack_dp(self, items: List[Tuple[str, int, int]], capacity: int) -> Tuple[int, List[Tuple[str, int, int]]]:
        """0/1 배낭 문제 DP 해결"""
        n = len(items)
        
        # DP 테이블: dp[i][w] = 처음 i개 물건으로 무게 w 이하에서 얻을 수 있는 최대 가치
        dp = [[0] * (capacity + 1) for _ in range(n + 1)]
        
        # DP 테이블 채우기
        for i in range(1, n + 1):
            name, weight, value = items[i-1]
            
            for w in range(capacity + 1):
                # 현재 물건을 넣지 않는 경우
                dp[i][w] = dp[i-1][w]
                
                # 현재 물건을 넣는 경우
                if weight <= w:
                    dp[i][w] = max(dp[i][w], dp[i-1][w-weight] + value)
        
        # 선택된 물건들 역추적
        selected_items = []
        w = capacity
        
        for i in range(n, 0, -1):
            if dp[i][w] != dp[i-1][w]:
                selected_items.append(items[i-1])
                w -= items[i-1][1]  # 무게 차감
        
        return dp[n][capacity], selected_items
    
    def knapsack_greedy(self, items: List[Tuple[str, int, int]], capacity: int) -> Tuple[int, List[Tuple[str, int, int]]]:
        """탐욕 알고리즘으로 배낭 문제 (비교용)"""
        # 가치 밀도 기준으로 정렬
        sorted_items = sorted(items, key=lambda x: x[2]/x[1], reverse=True)
        
        selected_items = []
        total_weight = 0
        total_value = 0
        
        for item in sorted_items:
            name, weight, value = item
            
            if total_weight + weight <= capacity:
                selected_items.append(item)
                total_weight += weight
                total_value += value
        
        return total_value, selected_items
    
    def edit_distance(self):
        """편집 거리 (Edit Distance) 문제"""
        print("=== 편집 거리 (Edit Distance) ===")
        print()
        print("✏️ 문제 정의:")
        print("- 두 문자열 간의 최소 편집 연산 횟수")
        print("- 연산: 삽입(Insert), 삭제(Delete), 치환(Replace)")
        print("- 응용: 맞춤법 검사, DNA 서열 비교, 자동완성")
        print()
        
        # 예시
        word1 = "kitten"
        word2 = "sitting"
        
        print(f"🔤 예시:")
        print(f"   문자열 1: '{word1}'")
        print(f"   문자열 2: '{word2}'")
        print()
        
        distance = self.edit_distance_dp(word1, word2)
        operations = self.edit_distance_with_operations(word1, word2)
        
        print(f"📏 최소 편집 거리: {distance}")
        print("🔧 변환 과정:")
        
        current_word = word1
        for i, (op, char, pos) in enumerate(operations):
            if op == "replace":
                current_word = current_word[:pos] + char + current_word[pos+1:]
                print(f"   {i+1}. '{current_word}' (위치 {pos}를 '{char}'로 치환)")
            elif op == "insert":
                current_word = current_word[:pos] + char + current_word[pos:]
                print(f"   {i+1}. '{current_word}' (위치 {pos}에 '{char}' 삽입)")
            elif op == "delete":
                current_word = current_word[:pos] + current_word[pos+1:]
                print(f"   {i+1}. '{current_word}' (위치 {pos} 삭제)")
        
        print()
        
        # 다른 예시들
        examples = [
            ("hello", "hallo"),
            ("algorithm", "altruistic"),
            ("python", "java"),
            ("", "abc"),
            ("abc", "")
        ]
        
        print("📚 다양한 예시:")
        for w1, w2 in examples:
            dist = self.edit_distance_dp(w1, w2)
            print(f"   '{w1}' → '{w2}': {dist}")
        
        print()
        self.examples_run.append("edit_distance")
    
    def edit_distance_dp(self, word1: str, word2: str) -> int:
        """편집 거리 DP 계산"""
        m, n = len(word1), len(word2)
        
        # DP 테이블 초기화
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        # 기저 조건
        for i in range(m + 1):
            dp[i][0] = i  # word1[0:i] → "" 는 i번의 삭제
        
        for j in range(n + 1):
            dp[0][j] = j  # "" → word2[0:j] 는 j번의 삽입
        
        # DP 테이블 채우기
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if word1[i-1] == word2[j-1]:
                    dp[i][j] = dp[i-1][j-1]  # 문자가 같으면 연산 불필요
                else:
                    dp[i][j] = 1 + min(
                        dp[i-1][j],    # 삭제
                        dp[i][j-1],    # 삽입
                        dp[i-1][j-1]   # 치환
                    )
        
        return dp[m][n]
    
    def edit_distance_with_operations(self, word1: str, word2: str) -> List[Tuple[str, str, int]]:
        """편집 거리와 실제 연산 과정"""
        m, n = len(word1), len(word2)
        
        # DP 테이블 구성
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if word1[i-1] == word2[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
        
        # 연산 역추적
        operations = []
        i, j = m, n
        
        while i > 0 or j > 0:
            if i > 0 and j > 0 and word1[i-1] == word2[j-1]:
                i -= 1
                j -= 1
            elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
                operations.append(("replace", word2[j-1], i-1))
                i -= 1
                j -= 1
            elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
                operations.append(("delete", word1[i-1], i-1))
                i -= 1
            elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
                operations.append(("insert", word2[j-1], i))
                j -= 1
        
        return list(reversed(operations))
    
    def coin_change_problem(self):
        """동전 교환 문제"""
        print("=== 동전 교환 문제 ===")
        print()
        print("🪙 문제 정의:")
        print("- 주어진 금액을 만들기 위한 최소 동전 개수")
        print("- 동전의 종류와 개수는 무제한")
        print("- 그리디로 해결할 수 없는 경우 존재")
        print()
        
        coins = [1, 3, 4]
        amount = 6
        
        print(f"💰 동전 종류: {coins}")
        print(f"🎯 목표 금액: {amount}")
        print()
        
        # DP 해결
        min_coins = self.coin_change_dp(coins, amount)
        coin_combination = self.coin_change_combination(coins, amount)
        
        if min_coins != -1:
            print(f"📊 최소 동전 개수: {min_coins}개")
            print(f"💡 동전 조합: {coin_combination}")
        else:
            print("❌ 해당 금액을 만들 수 없습니다.")
        print()
        
        # 그리디와 비교
        print("🔄 그리디 알고리즘과 비교:")
        greedy_result = self.coin_change_greedy(coins, amount)
        
        if greedy_result != -1:
            print(f"   그리디 결과: {greedy_result}개")
            print(f"   DP 결과: {min_coins}개")
            if min_coins < greedy_result:
                print(f"   DP가 {greedy_result - min_coins}개 더 효율적!")
        else:
            print("   그리디로는 해결 불가능")
        
        print()
        
        # 다양한 예시 테스트
        test_cases = [
            ([1, 3, 4], 6),
            ([2], 3),
            ([1, 5, 10, 25], 67),
            ([1, 4, 5], 8)
        ]
        
        print("📚 다양한 테스트 케이스:")
        for coins_test, amount_test in test_cases:
            result = self.coin_change_dp(coins_test, amount_test)
            if result != -1:
                print(f"   동전 {coins_test}, 금액 {amount_test}: {result}개")
            else:
                print(f"   동전 {coins_test}, 금액 {amount_test}: 불가능")
        
        print()
        self.examples_run.append("coin_change_problem")
    
    def coin_change_dp(self, coins: List[int], amount: int) -> int:
        """동전 교환 DP 해결"""
        if amount == 0:
            return 0
        
        # dp[i] = 금액 i를 만드는 최소 동전 개수
        dp = [float('inf')] * (amount + 1)
        dp[0] = 0
        
        for i in range(1, amount + 1):
            for coin in coins:
                if coin <= i:
                    dp[i] = min(dp[i], dp[i - coin] + 1)
        
        return dp[amount] if dp[amount] != float('inf') else -1
    
    def coin_change_combination(self, coins: List[int], amount: int) -> List[int]:
        """실제 동전 조합 구성"""
        if amount == 0:
            return []
        
        dp = [float('inf')] * (amount + 1)
        parent = [-1] * (amount + 1)
        dp[0] = 0
        
        for i in range(1, amount + 1):
            for coin in coins:
                if coin <= i and dp[i - coin] + 1 < dp[i]:
                    dp[i] = dp[i - coin] + 1
                    parent[i] = coin
        
        if dp[amount] == float('inf'):
            return []
        
        # 조합 역추적
        combination = []
        current = amount
        
        while current > 0:
            coin = parent[current]
            combination.append(coin)
            current -= coin
        
        return sorted(combination)
    
    def coin_change_greedy(self, coins: List[int], amount: int) -> int:
        """그리디 알고리즘으로 동전 교환 (비교용)"""
        sorted_coins = sorted(coins, reverse=True)
        count = 0
        
        for coin in sorted_coins:
            while amount >= coin:
                amount -= coin
                count += 1
        
        return count if amount == 0 else -1
    
    def longest_increasing_subsequence(self):
        """최장 증가 부분 수열 (LIS)"""
        print("=== 최장 증가 부분 수열 (LIS) ===")
        print()
        print("📈 문제 정의:")
        print("- 주어진 수열에서 증가하는 가장 긴 부분 수열")
        print("- 부분 수열의 원소들이 순서대로 증가")
        print("- 응용: 주식 가격 분석, 데이터 트렌드 분석")
        print()
        
        # 예시 수열
        sequence = [10, 22, 9, 33, 21, 50, 41, 60, 80]
        
        print(f"🔢 예시 수열: {sequence}")
        print()
        
        # O(n²) DP 해결
        lis_length_n2, lis_sequence_n2 = self.lis_dp_n2(sequence)
        
        print(f"📏 LIS 길이: {lis_length_n2}")
        print(f"📄 LIS 수열: {lis_sequence_n2}")
        print()
        
        # O(n log n) 최적화 해결
        lis_length_nlogn = self.lis_binary_search(sequence)
        
        print(f"🚀 최적화된 알고리즘 결과: {lis_length_nlogn}")
        print()
        
        # 다양한 예시
        test_sequences = [
            [3, 1, 4, 1, 5, 9, 2, 6],
            [1, 2, 3, 4, 5],
            [5, 4, 3, 2, 1],
            [1, 3, 2, 4, 3, 5]
        ]
        
        print("📚 다양한 예시:")
        for i, seq in enumerate(test_sequences, 1):
            length, subsequence = self.lis_dp_n2(seq)
            print(f"   {i}. {seq}")
            print(f"      LIS: {subsequence} (길이: {length})")
            print()
        
        self.examples_run.append("longest_increasing_subsequence")
    
    def lis_dp_n2(self, sequence: List[int]) -> Tuple[int, List[int]]:
        """O(n²) DP로 LIS 해결"""
        n = len(sequence)
        if n == 0:
            return 0, []
        
        # dp[i] = sequence[i]로 끝나는 LIS의 길이
        dp = [1] * n
        parent = [-1] * n
        
        for i in range(1, n):
            for j in range(i):
                if sequence[j] < sequence[i] and dp[j] + 1 > dp[i]:
                    dp[i] = dp[j] + 1
                    parent[i] = j
        
        # 최대 길이와 그 인덱스 찾기
        max_length = max(dp)
        max_index = dp.index(max_length)
        
        # LIS 역추적
        lis = []
        current = max_index
        
        while current != -1:
            lis.append(sequence[current])
            current = parent[current]
        
        return max_length, list(reversed(lis))
    
    def lis_binary_search(self, sequence: List[int]) -> int:
        """O(n log n) 이진 탐색으로 LIS 길이만 계산"""
        if not sequence:
            return 0
        
        tails = []  # tails[i] = 길이 i+1인 LIS의 가장 작은 마지막 원소
        
        for num in sequence:
            # 이진 탐색으로 위치 찾기
            left, right = 0, len(tails)
            
            while left < right:
                mid = (left + right) // 2
                if tails[mid] < num:
                    left = mid + 1
                else:
                    right = mid
            
            if left == len(tails):
                tails.append(num)
            else:
                tails[left] = num
        
        return len(tails)
    
    def dp_optimization_techniques(self):
        """DP 최적화 기법들"""
        print("=== DP 최적화 기법 ===")
        print()
        
        print("🚀 주요 최적화 기법:")
        
        techniques = [
            ("공간 압축", [
                "이전 행/열의 정보만 필요한 경우",
                "2차원 배열을 1차원으로 축소",
                "예: 피보나치, LCS 공간 최적화"
            ]),
            
            ("상태 압축", [
                "비트마스킹으로 상태 표현",
                "집합의 부분집합을 비트로 표현",
                "예: TSP, 부분집합 DP"
            ]),
            
            ("단조성 활용", [
                "Divide and Conquer Optimization",
                "Convex Hull Optimization",
                "Knuth-Yao Speedup"
            ]),
            
            ("메모이제이션 최적화", [
                "@lru_cache 데코레이터 활용",
                "딕셔너리 기반 캐싱",
                "필요한 상태만 계산"
            ])
        ]
        
        for technique, details in techniques:
            print(f"📌 {technique}:")
            for detail in details:
                print(f"   • {detail}")
            print()
        
        # 공간 압축 예시 - LCS
        print("🔍 공간 압축 예시 (LCS):")
        text1, text2 = "ABCDGH", "AEDFHR"
        
        # 일반 DP
        normal_space = len(text1) * len(text2) * 4  # 대략적 메모리 (bytes)
        
        # 공간 압축 DP
        compressed_length = self.lcs_space_optimized(text1, text2)
        compressed_space = len(text2) * 4 * 2  # 두 개의 행만 사용
        
        print(f"   일반 LCS DP: {normal_space} bytes")
        print(f"   공간 압축 DP: {compressed_space} bytes")
        print(f"   메모리 절약: {(normal_space - compressed_space) / normal_space * 100:.1f}%")
        print(f"   결과 (길이): {compressed_length}")
        
        print()
        self.examples_run.append("dp_optimization_techniques")
    
    def lcs_space_optimized(self, text1: str, text2: str) -> int:
        """공간 최적화된 LCS (O(min(m,n)) 공간)"""
        m, n = len(text1), len(text2)
        
        # 더 짧은 문자열을 열로 사용
        if m < n:
            text1, text2 = text2, text1
            m, n = n, m
        
        # 두 개의 행만 사용
        prev = [0] * (n + 1)
        curr = [0] * (n + 1)
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if text1[i-1] == text2[j-1]:
                    curr[j] = prev[j-1] + 1
                else:
                    curr[j] = max(prev[j], curr[j-1])
            
            prev, curr = curr, prev
        
        return prev[n]
    
    def dp_practice_problems(self):
        """DP 연습 문제들"""
        print("=== DP 실전 연습 문제 ===")
        print()
        
        problems = [
            ("계단 오르기", "1칸 또는 2칸씩 오를 수 있는 계단의 경우의 수"),
            ("집 도둑", "인접하지 않은 집들의 최대 수익"),
            ("주식 매매", "한 번의 매매로 최대 수익"),
            ("팰린드롬 분할", "문자열을 팰린드롬들로 분할하는 최소 횟수"),
            ("정규 표현식", "와일드카드 패턴 매칭"),
            ("행렬 연쇄 곱셈", "행렬 곱셈의 최소 연산 횟수")
        ]
        
        print("📚 주요 DP 문제 유형:")
        for i, (name, description) in enumerate(problems, 1):
            print(f"   {i}. {name:12}: {description}")
        
        print()
        
        # 계단 오르기 문제 구현
        print("🚀 예시: 계단 오르기 문제")
        n = 5
        ways = self.climb_stairs(n)
        print(f"   {n}층 계단을 오르는 방법: {ways}가지")
        
        # 집 도둑 문제 구현
        houses = [2, 7, 9, 3, 1]
        max_money = self.house_robber(houses)
        print(f"   집 도둑 문제 ({houses}): 최대 {max_money}")
        
        print()
        print("💡 DP 문제 해결 전략:")
        strategies = [
            "1. 부분 문제 정의하기",
            "2. 점화식 도출하기",
            "3. 기저 조건 설정하기",
            "4. 계산 순서 결정하기",
            "5. 공간/시간 최적화하기"
        ]
        
        for strategy in strategies:
            print(f"   {strategy}")
        
        print()
        self.examples_run.append("dp_practice_problems")
    
    def climb_stairs(self, n: int) -> int:
        """계단 오르기 문제"""
        if n <= 2:
            return n
        
        prev2, prev1 = 1, 2
        
        for i in range(3, n + 1):
            current = prev1 + prev2
            prev2 = prev1
            prev1 = current
        
        return prev1
    
    def house_robber(self, houses: List[int]) -> int:
        """집 도둑 문제"""
        if not houses:
            return 0
        if len(houses) == 1:
            return houses[0]
        
        prev2 = houses[0]
        prev1 = max(houses[0], houses[1])
        
        for i in range(2, len(houses)):
            current = max(prev1, prev2 + houses[i])
            prev2 = prev1
            prev1 = current
        
        return prev1
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("⚡ 데이터 구조와 알고리즘 4단계: 심화 - 동적 계획법")
        print("=" * 65)
        
        self.dp_concepts()
        self.fibonacci_dp_demo()
        self.longest_common_subsequence()
        self.knapsack_problem()
        self.edit_distance()
        self.coin_change_problem()
        self.longest_increasing_subsequence()
        self.dp_optimization_techniques()
        self.dp_practice_problems()
        
        print("=" * 65)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 동적 계획법 학습을 완료했습니다!")
        print()
        print("💡 학습 요약:")
        print("- DP 핵심: 최적 부분 구조 + 중복 부분 문제")
        print("- 메모이제이션(Top-down) vs 테이블화(Bottom-up)")
        print("- 공간/시간 복잡도 최적화 기법")
        print("- 실전 문제: LCS, 배낭, 편집거리, 동전교환, LIS")
        print()
        print("🚀 다음 학습 내용:")
        print("- 그리디 알고리즘과 탐욕적 선택")
        print("- 백트래킹과 분할 정복")


if __name__ == "__main__":
    # 메인 실행부
    analyzer = DynamicProgrammingAnalyzer()
    analyzer.run_all_examples()
    
    print("\n🎯 실습 과제:")
    print("1. 행렬 연쇄 곱셈 (Matrix Chain Multiplication) 구현")
    print("2. 팰린드롬 부분 문자열 개수 구하기")
    print("3. 주식 매매 최대 수익 (여러 변형) 구현")
    print("4. DP 상태 압축을 활용한 비트마스킹 문제")