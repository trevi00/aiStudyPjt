"""
코딩테스트 공식집 - 6. DP 문제 판별 및 해결 공식
Dynamic Programming Problem Identification and Solution Formula
"""

from functools import lru_cache
from typing import List, Dict, Tuple, Optional
import sys


class DPFormula:
    """DP 문제 판별 및 해결 공식"""
    
    @staticmethod
    def is_dp_problem(problem_description: str) -> dict:
        """DP 문제인지 판별하는 신호들"""
        dp_signals = {
            "경우의 수": "조합론적 DP",
            "최댓값": "최적화 DP",
            "최솟값": "최적화 DP", 
            "가능한가": "존재성 DP",
            "부분 문자열": "문자열 DP",
            "부분 배열": "구간 DP",
            "연속/불연속": "상태 DP",
            "K번째": "확률 DP",
            "배낭": "배낭 DP",
            "최장": "LIS/LCS DP",
            "계단": "기본 DP",
            "경로": "격자 DP"
        }
        
        detected_patterns = []
        for signal, dp_type in dp_signals.items():
            if signal in problem_description:
                detected_patterns.append(dp_type)
        
        return {
            "is_dp": len(detected_patterns) > 0,
            "patterns": detected_patterns,
            "approach": "DP를 고려해보세요" if detected_patterns else "다른 알고리즘 검토"
        }
    
    @staticmethod
    def dp_design_steps() -> list:
        """DP 설계 4단계"""
        return [
            "1. 상태 정의: dp[i] 또는 dp[i][j]는 무엇을 의미하는가?",
            "2. 점화식 도출: dp[i] = f(dp[i-1], dp[i-2], ...)",
            "3. 초기값 설정: dp[0], dp[1] = ?",
            "4. 구현 방식: Top-down(재귀) vs Bottom-up(반복)"
        ]


class BasicDPPatterns:
    """기본 DP 패턴"""
    
    @staticmethod
    def fibonacci_dp():
        """피보나치 - 기본 DP"""
        print("\n🔢 피보나치 수열 DP")
        print("-" * 40)
        
        def fib_recursive(n):
            """순수 재귀 - O(2^n)"""
            if n <= 1:
                return n
            return fib_recursive(n-1) + fib_recursive(n-2)
        
        @lru_cache(maxsize=None)
        def fib_memoization(n):
            """메모이제이션 - O(n)"""
            if n <= 1:
                return n
            return fib_memoization(n-1) + fib_memoization(n-2)
        
        def fib_tabulation(n):
            """테뷸레이션 - O(n)"""
            if n <= 1:
                return n
            
            dp = [0] * (n + 1)
            dp[1] = 1
            
            for i in range(2, n + 1):
                dp[i] = dp[i-1] + dp[i-2]
            
            return dp[n]
        
        def fib_space_optimized(n):
            """공간 최적화 - O(1)"""
            if n <= 1:
                return n
            
            prev2, prev1 = 0, 1
            for _ in range(2, n + 1):
                current = prev1 + prev2
                prev2, prev1 = prev1, current
            
            return prev1
        
        n = 10
        print(f"F({n}):")
        print(f"  메모이제이션: {fib_memoization(n)}")
        print(f"  테뷸레이션:   {fib_tabulation(n)}")
        print(f"  공간 최적화:  {fib_space_optimized(n)}")
        
        return fib_tabulation(n)
    
    @staticmethod
    def climbing_stairs():
        """계단 오르기"""
        print("\n🪜 계단 오르기 DP")
        print("-" * 40)
        
        def climb_stairs(n: int) -> int:
            """n개 계단을 1칸 또는 2칸씩 오르는 경우의 수"""
            if n <= 2:
                return n
            
            dp = [0] * (n + 1)
            dp[1], dp[2] = 1, 2
            
            for i in range(3, n + 1):
                dp[i] = dp[i-1] + dp[i-2]
            
            return dp[n]
        
        def climb_with_cost(cost: List[int]) -> int:
            """비용이 있는 계단 오르기 - 최소 비용"""
            n = len(cost)
            if n <= 2:
                return min(cost)
            
            dp = [0] * n
            dp[0], dp[1] = cost[0], cost[1]
            
            for i in range(2, n):
                dp[i] = cost[i] + min(dp[i-1], dp[i-2])
            
            # 마지막에서 1칸 또는 2칸 전에서 도착
            return min(dp[n-1], dp[n-2])
        
        n = 5
        print(f"계단 {n}개 오르기: {climb_stairs(n)}가지")
        
        cost = [10, 15, 20, 25, 30]
        print(f"비용 계단 {cost}: 최소 비용 {climb_with_cost(cost)}")
        
        return climb_stairs(n)
    
    @staticmethod
    def house_robber():
        """집 도둑질"""
        print("\n🏠 집 도둑질 DP")
        print("-" * 40)
        
        def rob_linear(nums: List[int]) -> int:
            """일직선 집들"""
            if not nums:
                return 0
            if len(nums) <= 2:
                return max(nums)
            
            dp = [0] * len(nums)
            dp[0] = nums[0]
            dp[1] = max(nums[0], nums[1])
            
            for i in range(2, len(nums)):
                dp[i] = max(dp[i-1], dp[i-2] + nums[i])
            
            return dp[-1]
        
        def rob_circular(nums: List[int]) -> int:
            """원형 집들 - 첫 집과 마지막 집이 인접"""
            if len(nums) == 1:
                return nums[0]
            
            # Case 1: 첫 번째 집 포함, 마지막 집 제외
            case1 = rob_linear(nums[:-1])
            
            # Case 2: 첫 번째 집 제외, 마지막 집 포함
            case2 = rob_linear(nums[1:])
            
            return max(case1, case2)
        
        linear_houses = [2, 7, 9, 3, 1]
        print(f"일직선 집 {linear_houses}: {rob_linear(linear_houses)}")
        
        circular_houses = [2, 3, 2]
        print(f"원형 집 {circular_houses}: {rob_circular(circular_houses)}")
        
        return rob_linear(linear_houses)


class KnapsackDP:
    """배낭 문제 DP"""
    
    @staticmethod
    def knapsack_01():
        """0-1 배낭 문제"""
        print("\n🎒 0-1 배낭 문제")
        print("-" * 40)
        
        def knapsack(weights: List[int], values: List[int], capacity: int) -> int:
            """0-1 배낭 - 각 물건을 0개 또는 1개"""
            n = len(weights)
            dp = [[0] * (capacity + 1) for _ in range(n + 1)]
            
            for i in range(1, n + 1):
                for w in range(capacity + 1):
                    # 현재 물건을 담지 않는 경우
                    dp[i][w] = dp[i-1][w]
                    
                    # 현재 물건을 담는 경우 (무게가 허용하면)
                    if weights[i-1] <= w:
                        dp[i][w] = max(dp[i][w], dp[i-1][w-weights[i-1]] + values[i-1])
            
            return dp[n][capacity]
        
        def knapsack_optimized(weights: List[int], values: List[int], capacity: int) -> int:
            """공간 최적화 버전"""
            dp = [0] * (capacity + 1)
            
            for i in range(len(weights)):
                # 뒤에서부터 업데이트 (중복 사용 방지)
                for w in range(capacity, weights[i] - 1, -1):
                    dp[w] = max(dp[w], dp[w - weights[i]] + values[i])
            
            return dp[capacity]
        
        def print_knapsack_items(weights: List[int], values: List[int], capacity: int):
            """배낭에 담은 물건들 출력"""
            n = len(weights)
            dp = [[0] * (capacity + 1) for _ in range(n + 1)]
            
            # DP 테이블 채우기
            for i in range(1, n + 1):
                for w in range(capacity + 1):
                    dp[i][w] = dp[i-1][w]
                    if weights[i-1] <= w:
                        dp[i][w] = max(dp[i][w], dp[i-1][w-weights[i-1]] + values[i-1])
            
            # 역추적으로 물건 찾기
            w = capacity
            selected = []
            for i in range(n, 0, -1):
                if dp[i][w] != dp[i-1][w]:
                    selected.append(i-1)
                    w -= weights[i-1]
            
            return selected[::-1]
        
        weights = [10, 20, 30]
        values = [60, 100, 120]
        capacity = 50
        
        max_value = knapsack(weights, values, capacity)
        max_value_opt = knapsack_optimized(weights, values, capacity)
        selected = print_knapsack_items(weights, values, capacity)
        
        print(f"물건들: 무게={weights}, 가치={values}")
        print(f"배낭 용량: {capacity}")
        print(f"최대 가치: {max_value}")
        print(f"최적화 버전: {max_value_opt}")
        print(f"선택된 물건: {[i for i in selected]}")
        
        return max_value
    
    @staticmethod
    def unbounded_knapsack():
        """무한 배낭 문제"""
        print("\n🎒 무한 배낭 문제")
        print("-" * 40)
        
        def unbounded_knapsack(weights: List[int], values: List[int], capacity: int) -> int:
            """무한 배낭 - 각 물건을 무한히 사용 가능"""
            dp = [0] * (capacity + 1)
            
            for w in range(1, capacity + 1):
                for i in range(len(weights)):
                    if weights[i] <= w:
                        dp[w] = max(dp[w], dp[w - weights[i]] + values[i])
            
            return dp[capacity]
        
        weights = [1, 3, 4, 5]
        values = [1, 4, 5, 7]
        capacity = 7
        
        result = unbounded_knapsack(weights, values, capacity)
        print(f"물건들: 무게={weights}, 가치={values}")
        print(f"배낭 용량: {capacity}")
        print(f"최대 가치: {result}")
        
        return result


class SequenceDP:
    """수열 DP"""
    
    @staticmethod
    def longest_increasing_subsequence():
        """최장 증가 부분 수열 (LIS)"""
        print("\n📈 최장 증가 부분 수열 (LIS)")
        print("-" * 40)
        
        def lis_n2(arr: List[int]) -> int:
            """O(n²) 해법"""
            n = len(arr)
            dp = [1] * n
            
            for i in range(1, n):
                for j in range(i):
                    if arr[j] < arr[i]:
                        dp[i] = max(dp[i], dp[j] + 1)
            
            return max(dp) if dp else 0
        
        def lis_nlogn(arr: List[int]) -> int:
            """O(n log n) 해법 - 이진 탐색"""
            from bisect import bisect_left
            
            tails = []
            for num in arr:
                pos = bisect_left(tails, num)
                if pos == len(tails):
                    tails.append(num)
                else:
                    tails[pos] = num
            
            return len(tails)
        
        def print_lis(arr: List[int]) -> List[int]:
            """실제 LIS 수열 출력"""
            n = len(arr)
            dp = [1] * n
            parent = [-1] * n
            
            for i in range(1, n):
                for j in range(i):
                    if arr[j] < arr[i] and dp[j] + 1 > dp[i]:
                        dp[i] = dp[j] + 1
                        parent[i] = j
            
            # LIS 길이와 끝 인덱스 찾기
            max_length = max(dp)
            max_idx = dp.index(max_length)
            
            # 역추적
            lis = []
            idx = max_idx
            while idx != -1:
                lis.append(arr[idx])
                idx = parent[idx]
            
            return lis[::-1]
        
        arr = [10, 9, 2, 5, 3, 7, 101, 18]
        lis_length = lis_n2(arr)
        lis_length_fast = lis_nlogn(arr)
        actual_lis = print_lis(arr)
        
        print(f"배열: {arr}")
        print(f"LIS 길이 (O(n²)): {lis_length}")
        print(f"LIS 길이 (O(n log n)): {lis_length_fast}")
        print(f"실제 LIS: {actual_lis}")
        
        return lis_length
    
    @staticmethod
    def longest_common_subsequence():
        """최장 공통 부분 수열 (LCS)"""
        print("\n🔗 최장 공통 부분 수열 (LCS)")
        print("-" * 40)
        
        def lcs_length(text1: str, text2: str) -> int:
            """LCS 길이"""
            m, n = len(text1), len(text2)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if text1[i-1] == text2[j-1]:
                        dp[i][j] = dp[i-1][j-1] + 1
                    else:
                        dp[i][j] = max(dp[i-1][j], dp[i][j-1])
            
            return dp[m][n]
        
        def print_lcs(text1: str, text2: str) -> str:
            """실제 LCS 출력"""
            m, n = len(text1), len(text2)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if text1[i-1] == text2[j-1]:
                        dp[i][j] = dp[i-1][j-1] + 1
                    else:
                        dp[i][j] = max(dp[i-1][j], dp[i][j-1])
            
            # 역추적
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
        
        text1 = "abcde"
        text2 = "ace"
        
        lcs_len = lcs_length(text1, text2)
        actual_lcs = print_lcs(text1, text2)
        
        print(f"문자열 1: '{text1}'")
        print(f"문자열 2: '{text2}'")
        print(f"LCS 길이: {lcs_len}")
        print(f"실제 LCS: '{actual_lcs}'")
        
        return lcs_len


class GridDP:
    """격자 DP"""
    
    @staticmethod
    def unique_paths():
        """격자 경로 개수"""
        print("\n🗺️ 격자 경로 개수")
        print("-" * 40)
        
        def unique_paths_basic(m: int, n: int) -> int:
            """기본 격자 경로"""
            dp = [[1] * n for _ in range(m)]
            
            for i in range(1, m):
                for j in range(1, n):
                    dp[i][j] = dp[i-1][j] + dp[i][j-1]
            
            return dp[m-1][n-1]
        
        def unique_paths_with_obstacles(grid: List[List[int]]) -> int:
            """장애물이 있는 격자 경로"""
            if not grid or grid[0][0] == 1:
                return 0
            
            m, n = len(grid), len(grid[0])
            dp = [[0] * n for _ in range(m)]
            dp[0][0] = 1
            
            # 첫 번째 행
            for j in range(1, n):
                dp[0][j] = dp[0][j-1] if grid[0][j] == 0 else 0
            
            # 첫 번째 열
            for i in range(1, m):
                dp[i][0] = dp[i-1][0] if grid[i][0] == 0 else 0
            
            # 나머지 칸들
            for i in range(1, m):
                for j in range(1, n):
                    if grid[i][j] == 0:
                        dp[i][j] = dp[i-1][j] + dp[i][j-1]
            
            return dp[m-1][n-1]
        
        def min_path_sum(grid: List[List[int]]) -> int:
            """최소 경로 합"""
            m, n = len(grid), len(grid[0])
            dp = [[0] * n for _ in range(m)]
            dp[0][0] = grid[0][0]
            
            # 첫 번째 행
            for j in range(1, n):
                dp[0][j] = dp[0][j-1] + grid[0][j]
            
            # 첫 번째 열
            for i in range(1, m):
                dp[i][0] = dp[i-1][0] + grid[i][0]
            
            # 나머지 칸들
            for i in range(1, m):
                for j in range(1, n):
                    dp[i][j] = min(dp[i-1][j], dp[i][j-1]) + grid[i][j]
            
            return dp[m-1][n-1]
        
        m, n = 3, 7
        paths = unique_paths_basic(m, n)
        print(f"{m}×{n} 격자 경로 수: {paths}")
        
        obstacle_grid = [
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0]
        ]
        paths_with_obstacles = unique_paths_with_obstacles(obstacle_grid)
        print(f"장애물 있는 격자 경로 수: {paths_with_obstacles}")
        
        cost_grid = [
            [1, 3, 1],
            [1, 5, 1],
            [4, 2, 1]
        ]
        min_cost = min_path_sum(cost_grid)
        print(f"최소 경로 합: {min_cost}")
        
        return paths


def demonstrate_dp_formula():
    """DP 공식 시연"""
    
    print("=" * 80)
    print("코딩테스트 DP 문제 판별 및 해결 공식")
    print("=" * 80)
    
    formula = DPFormula()
    
    # 1. DP 문제 판별
    print("\n1. DP 문제 판별 신호")
    print("-" * 60)
    
    test_problems = [
        "피보나치 수열의 N번째 항을 구하세요",
        "배낭에 넣을 수 있는 물건의 최댓값을 구하세요",
        "문자열의 가장 긴 공통 부분 문자열을 찾으세요",
        "두 점 사이의 최단 경로를 구하세요"
    ]
    
    for problem in test_problems:
        result = formula.is_dp_problem(problem)
        print(f"\n문제: {problem}")
        print(f"  DP 여부: {result['is_dp']}")
        print(f"  패턴: {result['patterns']}")
        print(f"  접근: {result['approach']}")
    
    # 2. DP 설계 단계
    print("\n2. DP 설계 4단계")
    print("-" * 60)
    
    steps = formula.dp_design_steps()
    for step in steps:
        print(f"  {step}")
    
    # 3. 기본 DP 패턴
    print("\n3. 기본 DP 패턴")
    print("-" * 60)
    
    basic = BasicDPPatterns()
    basic.fibonacci_dp()
    basic.climbing_stairs()
    basic.house_robber()
    
    # 4. 배낭 문제
    print("\n4. 배낭 문제 DP")
    print("-" * 60)
    
    knapsack = KnapsackDP()
    knapsack.knapsack_01()
    knapsack.unbounded_knapsack()
    
    # 5. 수열 DP
    print("\n5. 수열 DP")
    print("-" * 60)
    
    sequence = SequenceDP()
    sequence.longest_increasing_subsequence()
    sequence.longest_common_subsequence()
    
    # 6. 격자 DP
    print("\n6. 격자 DP")
    print("-" * 60)
    
    grid = GridDP()
    grid.unique_paths()
    
    # 7. 실전 팁
    print("\n7. DP 문제 해결 실전 팁")
    print("-" * 60)
    print("""
    ✅ "경우의 수", "최댓값/최솟값" → DP 의심
    ✅ 부분 문제가 겹치는가? → 메모이제이션
    ✅ 최적 부분 구조인가? → DP 적용
    ✅ 상태 정의를 명확히 하자
    ✅ 점화식 도출 후 초기값 설정
    ✅ Top-down vs Bottom-up 선택
    ✅ 공간 최적화 고려 (필요시)
    """)


if __name__ == "__main__":
    demonstrate_dp_formula()