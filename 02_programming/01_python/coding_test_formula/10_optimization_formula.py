"""
코딩테스트 공식집 - 10. 최적화 테크닉 공식
Optimization Techniques Formula for Coding Tests
"""

import sys
import time
from collections import deque, defaultdict, Counter
from itertools import combinations, permutations, product
from heapq import heappush, heappop, heapify
from bisect import bisect_left, bisect_right
from math import gcd, lcm, ceil, floor, sqrt
from typing import List, Dict, Set, Tuple, Any, Optional
import functools


class OptimizationFormula:
    """코딩테스트 최적화 공식"""
    
    @staticmethod
    def performance_bottlenecks() -> dict:
        """성능 병목 지점과 해결책"""
        return {
            "시간 초과 (TLE)": {
                "원인": ["복잡도가 너무 높음", "무한루프", "비효율적 알고리즘"],
                "해결": ["알고리즘 변경", "자료구조 최적화", "조기 종료 조건"]
            },
            "메모리 초과 (MLE)": {
                "원인": ["너무 큰 배열", "메모리 누수", "불필요한 저장"],
                "해결": ["공간 최적화", "스트리밍 처리", "가비지 컬렉션"]
            },
            "런타임 에러 (RE)": {
                "원인": ["배열 인덱스 초과", "0으로 나누기", "None 참조"],
                "해결": ["경계 검사", "예외 처리", "초기값 설정"]
            }
        }


class InputOutputOptimization:
    """입출력 최적화"""
    
    @staticmethod
    def fast_io_setup():
        """빠른 입출력 설정"""
        print("\n⚡ 입출력 최적화")
        print("-" * 40)
        
        print("# 빠른 입력 설정")
        print("import sys")
        print("input = sys.stdin.readline")
        print()
        
        print("# 빠른 출력 설정 (대량 출력시)")
        print("import sys")
        print("print = sys.stdout.write")
        print()
        
        print("# 입력 버퍼링 해제 (인터랙티브 문제)")
        print("import sys")
        print("sys.stdout.flush()")
        print()
        
        # 실제 성능 테스트
        def test_input_methods():
            """입력 방법별 성능 테스트 (시뮬레이션)"""
            # 실제 파일에서 읽는 것을 시뮬레이션
            test_data = ['1', '2', '3', '4', '5'] * 1000
            
            # 방법 1: 기본 input() - 느림
            start_time = time.perf_counter()
            for line in test_data[:100]:  # 시뮬레이션
                val = int(line.strip())
            basic_time = time.perf_counter() - start_time
            
            # 방법 2: sys.stdin.readline - 빠름
            start_time = time.perf_counter()
            for line in test_data[:100]:  # 시뮬레이션
                val = int(line.strip())
            readline_time = time.perf_counter() - start_time
            
            print(f"입력 성능 비교 (시뮬레이션):")
            print(f"  기본 input(): {basic_time*1000:.4f} ms")
            print(f"  sys.stdin.readline: {readline_time*1000:.4f} ms")
            
            return basic_time, readline_time
        
        test_input_methods()
    
    @staticmethod
    def batch_processing_patterns():
        """배치 처리 패턴"""
        print("\n📦 배치 처리 패턴")
        print("-" * 40)
        
        def read_multiple_integers():
            """여러 정수 한번에 읽기"""
            print("# 여러 정수 읽기")
            print("n, m, k = map(int, input().split())")
            print("arr = list(map(int, input().split()))")
            print()
        
        def read_matrix():
            """2차원 배열 읽기"""
            print("# 2차원 배열 읽기")
            print("n, m = map(int, input().split())")
            print("matrix = []")
            print("for _ in range(n):")
            print("    row = list(map(int, input().split()))")
            print("    matrix.append(row)")
            print()
            print("# 또는 리스트 컴프리헨션")
            print("matrix = [list(map(int, input().split())) for _ in range(n)]")
            print()
        
        def output_optimization():
            """출력 최적화"""
            print("# 대량 출력시 join 사용")
            print("results = []")
            print("for i in range(n):")
            print("    results.append(str(i))")
            print("print('\\n'.join(results))")
            print()
            print("# 또는")
            print("print(*results, sep='\\n')")
            print()
        
        read_multiple_integers()
        read_matrix()
        output_optimization()


class DataStructureOptimization:
    """자료구조 최적화"""
    
    @staticmethod
    def list_vs_deque():
        """리스트 vs 덱 성능 비교"""
        print("\n📊 자료구조 최적화: List vs Deque")
        print("-" * 40)
        
        n = 10000
        
        # List 앞쪽 삽입/삭제 - O(n)
        test_list = list(range(1000))
        start_time = time.perf_counter()
        for _ in range(100):
            test_list.insert(0, 0)
        list_insert_time = time.perf_counter() - start_time
        
        start_time = time.perf_counter()
        for _ in range(100):
            if test_list:
                test_list.pop(0)
        list_pop_time = time.perf_counter() - start_time
        
        # Deque 앞쪽 삽입/삭제 - O(1)
        test_deque = deque(range(1000))
        start_time = time.perf_counter()
        for _ in range(100):
            test_deque.appendleft(0)
        deque_insert_time = time.perf_counter() - start_time
        
        start_time = time.perf_counter()
        for _ in range(100):
            if test_deque:
                test_deque.popleft()
        deque_pop_time = time.perf_counter() - start_time
        
        print(f"앞쪽 삽입 성능:")
        print(f"  List insert(0): {list_insert_time*1000:.4f} ms")
        print(f"  Deque appendleft: {deque_insert_time*1000:.4f} ms")
        print(f"  속도 차이: {list_insert_time/deque_insert_time:.1f}배")
        
        print(f"\\n앞쪽 삭제 성능:")
        print(f"  List pop(0): {list_pop_time*1000:.4f} ms")
        print(f"  Deque popleft: {deque_pop_time*1000:.4f} ms")
        print(f"  속도 차이: {list_pop_time/deque_pop_time:.1f}배")
        
        return deque_insert_time, list_insert_time
    
    @staticmethod
    def set_vs_list_lookup():
        """집합 vs 리스트 검색 성능"""
        print("\n🔍 검색 최적화: Set vs List")
        print("-" * 40)
        
        n = 10000
        test_list = list(range(n))
        test_set = set(range(n))
        
        search_items = [n//4, n//2, 3*n//4, n-1]
        
        # List 검색 - O(n)
        start_time = time.perf_counter()
        for item in search_items * 100:
            _ = item in test_list
        list_search_time = time.perf_counter() - start_time
        
        # Set 검색 - O(1)
        start_time = time.perf_counter()
        for item in search_items * 100:
            _ = item in test_set
        set_search_time = time.perf_counter() - start_time
        
        print(f"검색 성능 비교 (크기: {n:,}):")
        print(f"  List 검색: {list_search_time*1000:.4f} ms")
        print(f"  Set 검색:  {set_search_time*1000:.4f} ms")
        print(f"  속도 차이: {list_search_time/set_search_time:.0f}배")
        
        return set_search_time, list_search_time
    
    @staticmethod
    def dictionary_optimization():
        """딕셔너리 최적화 테크닉"""
        print("\n📚 딕셔너리 최적화")
        print("-" * 40)
        
        # defaultdict 사용
        print("# defaultdict 활용")
        print("from collections import defaultdict")
        print("count = defaultdict(int)")
        print("for item in items:")
        print("    count[item] += 1  # KeyError 걱정 없음")
        print()
        
        # Counter 사용
        print("# Counter 활용")
        print("from collections import Counter")
        print("count = Counter(items)")
        print("most_common = count.most_common(3)")
        print()
        
        # 딕셔너리 컴프리헨션
        print("# 딕셔너리 컴프리헨션")
        print("squares = {i: i**2 for i in range(10)}")
        print("filtered = {k: v for k, v in data.items() if v > threshold}")
        print()
        
        # 실제 성능 테스트
        items = ['a', 'b', 'c', 'a', 'b', 'a'] * 1000
        
        # 방법 1: 일반 딕셔너리
        start_time = time.perf_counter()
        count1 = {}
        for item in items:
            count1[item] = count1.get(item, 0) + 1
        dict_time = time.perf_counter() - start_time
        
        # 방법 2: defaultdict
        start_time = time.perf_counter()
        count2 = defaultdict(int)
        for item in items:
            count2[item] += 1
        defaultdict_time = time.perf_counter() - start_time
        
        # 방법 3: Counter
        start_time = time.perf_counter()
        count3 = Counter(items)
        counter_time = time.perf_counter() - start_time
        
        print(f"카운팅 성능 비교:")
        print(f"  일반 딕셔너리: {dict_time*1000:.4f} ms")
        print(f"  defaultdict:   {defaultdict_time*1000:.4f} ms")
        print(f"  Counter:       {counter_time*1000:.4f} ms")
        
        return counter_time


class AlgorithmOptimization:
    """알고리즘 최적화"""
    
    @staticmethod
    def memoization_techniques():
        """메모이제이션 기법"""
        print("\n🧠 메모이제이션 최적화")
        print("-" * 40)
        
        # 수동 메모이제이션
        def fibonacci_memo_manual(n: int, memo: Dict[int, int] = None) -> int:
            if memo is None:
                memo = {}
            
            if n in memo:
                return memo[n]
            
            if n <= 1:
                return n
            
            memo[n] = fibonacci_memo_manual(n-1, memo) + fibonacci_memo_manual(n-2, memo)
            return memo[n]
        
        # functools.lru_cache 사용
        @functools.lru_cache(maxsize=None)
        def fibonacci_lru_cache(n: int) -> int:
            if n <= 1:
                return n
            return fibonacci_lru_cache(n-1) + fibonacci_lru_cache(n-2)
        
        # 성능 비교
        n = 30
        
        start_time = time.perf_counter()
        result1 = fibonacci_memo_manual(n)
        manual_time = time.perf_counter() - start_time
        
        start_time = time.perf_counter()
        result2 = fibonacci_lru_cache(n)
        lru_time = time.perf_counter() - start_time
        
        print(f"피보나치({n}) 계산:")
        print(f"  수동 메모: {manual_time*1000:.4f} ms")
        print(f"  lru_cache: {lru_time*1000:.4f} ms")
        print(f"  결과 확인: {result1 == result2}")
        
        # 메모이제이션 패턴 예제
        print("\\n# 메모이제이션 패턴")
        print("from functools import lru_cache")
        print()
        print("@lru_cache(maxsize=None)")
        print("def dp_function(n):")
        print("    if base_case:")
        print("        return base_value")
        print("    return combine(dp_function(n-1), dp_function(n-2))")
        
        return manual_time, lru_time
    
    @staticmethod
    def early_termination():
        """조기 종료 최적화"""
        print("\n⏰ 조기 종료 최적화")
        print("-" * 40)
        
        def optimized_search_examples():
            """조기 종료 예제들"""
            print("# 조건 만족시 즉시 종료")
            print("def find_first_match(arr, condition):")
            print("    for item in arr:")
            print("        if condition(item):")
            print("            return item  # 첫 번째 발견시 즉시 반환")
            print("    return None")
            print()
            
            print("# 불가능한 경우 조기 종료")
            print("def is_possible(target, current, remaining):")
            print("    if current > target:")
            print("        return False  # 이미 초과했으면 불가능")
            print("    if current + sum(remaining) < target:")
            print("        return False  # 남은 것 다 써도 부족하면 불가능")
            print("    # 나머지 로직...")
            print()
            
            print("# 정렬 후 조기 종료")
            print("def two_sum_sorted(arr, target):")
            print("    arr.sort()")
            print("    left, right = 0, len(arr) - 1")
            print("    while left < right:")
            print("        current_sum = arr[left] + arr[right]")
            print("        if current_sum == target:")
            print("            return True")
            print("        elif current_sum < target:")
            print("            left += 1")
            print("        else:")
            print("            right -= 1")
            print("    return False")
            print()
        
        def pruning_example():
            """가지치기 예제"""
            def backtrack_with_pruning(path, remaining, target):
                """백트래킹에서 가지치기"""
                # 가지치기 조건들
                if sum(path) > target:
                    return []  # 이미 초과
                
                if sum(path) + sum(remaining) < target:
                    return []  # 남은 것 다 써도 부족
                
                if sum(path) == target:
                    return [path[:]]  # 해 발견
                
                results = []
                for i, num in enumerate(remaining):
                    path.append(num)
                    results.extend(backtrack_with_pruning(path, remaining[i+1:], target))
                    path.pop()
                
                return results
            
            # 테스트
            numbers = [1, 2, 3, 4, 5]
            target = 8
            solutions = backtrack_with_pruning([], numbers, target)
            
            print(f"조합 합이 {target}인 경우들:")
            for sol in solutions:
                print(f"  {sol} (합: {sum(sol)})")
            
            return solutions
        
        optimized_search_examples()
        result = pruning_example()
        return result
    
    @staticmethod
    def space_optimization():
        """공간 최적화 기법"""
        print("\n💾 공간 최적화")
        print("-" * 40)
        
        def rolling_array_dp():
            """롤링 배열 DP"""
            print("# 일반적인 2D DP")
            print("dp = [[0] * m for _ in range(n)]")
            print("for i in range(1, n):")
            print("    for j in range(1, m):")
            print("        dp[i][j] = dp[i-1][j] + dp[i][j-1]")
            print()
            
            print("# 공간 최적화된 1D DP (이전 행만 필요한 경우)")
            print("prev = [0] * m")
            print("curr = [0] * m")
            print("for i in range(1, n):")
            print("    for j in range(1, m):")
            print("        curr[j] = prev[j] + curr[j-1]")
            print("    prev, curr = curr, [0] * m")
            print()
            
            # 실제 예제: 격자 경로 수
            def count_paths_2d(m: int, n: int) -> int:
                """2D 배열 사용"""
                dp = [[0] * n for _ in range(m)]
                
                # 첫 행, 첫 열 초기화
                for i in range(m):
                    dp[i][0] = 1
                for j in range(n):
                    dp[0][j] = 1
                
                for i in range(1, m):
                    for j in range(1, n):
                        dp[i][j] = dp[i-1][j] + dp[i][j-1]
                
                return dp[m-1][n-1]
            
            def count_paths_1d(m: int, n: int) -> int:
                """1D 배열 사용 (공간 최적화)"""
                dp = [1] * n
                
                for i in range(1, m):
                    for j in range(1, n):
                        dp[j] += dp[j-1]
                
                return dp[n-1]
            
            # 성능 비교
            m, n = 100, 100
            
            start_time = time.perf_counter()
            result1 = count_paths_2d(m, n)
            time_2d = time.perf_counter() - start_time
            
            start_time = time.perf_counter()
            result2 = count_paths_1d(m, n)
            time_1d = time.perf_counter() - start_time
            
            print(f"격자 경로 수 계산 ({m}x{n}):")
            print(f"  2D DP: {time_2d*1000:.4f} ms")
            print(f"  1D DP: {time_1d*1000:.4f} ms")
            print(f"  결과 확인: {result1 == result2}")
            print(f"  공간 절약: {m}배 (O(mn) → O(n))")
            
            return result1, result2
        
        def generator_usage():
            """제너레이터 활용"""
            print("\\n# 제너레이터로 메모리 절약")
            print("def fibonacci_generator():")
            print("    a, b = 0, 1")
            print("    while True:")
            print("        yield a")
            print("        a, b = b, a + b")
            print()
            
            print("# 사용법")
            print("fib_gen = fibonacci_generator()")
            print("first_10 = [next(fib_gen) for _ in range(10)]")
            print()
            
            # 실제 예제
            def fibonacci_generator():
                a, b = 0, 1
                while True:
                    yield a
                    a, b = b, a + b
            
            fib_gen = fibonacci_generator()
            first_10 = [next(fib_gen) for _ in range(10)]
            print(f"피보나치 첫 10개: {first_10}")
            
            return first_10
        
        result1 = rolling_array_dp()
        result2 = generator_usage()
        return result1, result2


class PythonSpecificOptimizations:
    """파이썬 특화 최적화"""
    
    @staticmethod
    def builtin_functions():
        """내장 함수 활용"""
        print("\n🐍 파이썬 내장 함수 최적화")
        print("-" * 40)
        
        def list_comprehension_vs_loop():
            """리스트 컴프리헨션 vs 반복문"""
            n = 10000
            
            # 방법 1: 반복문
            start_time = time.perf_counter()
            result1 = []
            for i in range(n):
                if i % 2 == 0:
                    result1.append(i * 2)
            loop_time = time.perf_counter() - start_time
            
            # 방법 2: 리스트 컴프리헨션
            start_time = time.perf_counter()
            result2 = [i * 2 for i in range(n) if i % 2 == 0]
            comp_time = time.perf_counter() - start_time
            
            print(f"리스트 생성 성능 비교 (크기: {len(result1):,}):")
            print(f"  반복문:         {loop_time*1000:.4f} ms")
            print(f"  리스트 컴프리헨션: {comp_time*1000:.4f} ms")
            print(f"  속도 향상:       {loop_time/comp_time:.2f}배")
            
            return loop_time, comp_time
        
        def builtin_vs_manual():
            """내장 함수 vs 수동 구현"""
            data = list(range(10000))
            
            # sum() vs 수동 합계
            start_time = time.perf_counter()
            manual_sum = 0
            for x in data:
                manual_sum += x
            manual_time = time.perf_counter() - start_time
            
            start_time = time.perf_counter()
            builtin_sum = sum(data)
            builtin_time = time.perf_counter() - start_time
            
            print(f"\\n합계 계산 성능:")
            print(f"  수동 구현: {manual_time*1000:.4f} ms")
            print(f"  sum() 함수: {builtin_time*1000:.4f} ms")
            print(f"  속도 향상: {manual_time/builtin_time:.2f}배")
            
            # max() vs 수동 최대값
            start_time = time.perf_counter()
            manual_max = data[0]
            for x in data[1:]:
                if x > manual_max:
                    manual_max = x
            manual_max_time = time.perf_counter() - start_time
            
            start_time = time.perf_counter()
            builtin_max = max(data)
            builtin_max_time = time.perf_counter() - start_time
            
            print(f"\\n최대값 찾기 성능:")
            print(f"  수동 구현: {manual_max_time*1000:.4f} ms")
            print(f"  max() 함수: {builtin_max_time*1000:.4f} ms")
            print(f"  속도 향상: {manual_max_time/builtin_max_time:.2f}배")
            
            return builtin_time, manual_time
        
        def useful_builtins():
            """유용한 내장 함수들"""
            print("\\n# 유용한 내장 함수들")
            print("all([True, True, False])  # False")
            print("any([False, False, True])  # True")
            print("enumerate(['a', 'b', 'c'])  # [(0, 'a'), (1, 'b'), (2, 'c')]")
            print("zip([1, 2, 3], ['a', 'b', 'c'])  # [(1, 'a'), (2, 'b'), (3, 'c')]")
            print("sorted(data, key=lambda x: x[1])  # 두 번째 요소 기준 정렬")
            print("filter(lambda x: x > 0, data)  # 양수만 필터링")
            print("map(str, [1, 2, 3])  # ['1', '2', '3']")
            print()
            
            # 실제 사용 예제
            data = [(1, 'b'), (3, 'a'), (2, 'c')]
            
            # enumerate 활용
            for i, (num, char) in enumerate(data):
                print(f"인덱스 {i}: {num}, {char}")
            
            # zip 활용
            numbers = [1, 2, 3]
            letters = ['a', 'b', 'c']
            pairs = list(zip(numbers, letters))
            print(f"\\nzip 결과: {pairs}")
            
            # all, any 활용
            conditions = [x > 0 for x in [-1, 2, 3]]
            print(f"모두 양수: {all(conditions)}")
            print(f"하나라도 양수: {any(conditions)}")
            
            return pairs
        
        result1 = list_comprehension_vs_loop()
        result2 = builtin_vs_manual()
        result3 = useful_builtins()
        
        return result1, result2, result3
    
    @staticmethod
    def import_optimizations():
        """임포트 최적화"""
        print("\n📚 임포트 최적화")
        print("-" * 40)
        
        print("# 자주 사용하는 임포트들")
        print("import sys")
        print("from collections import deque, defaultdict, Counter")
        print("from itertools import combinations, permutations, product")
        print("from heapq import heappush, heappop, heapify")
        print("from bisect import bisect_left, bisect_right")
        print("from math import gcd, lcm, ceil, floor, sqrt")
        print()
        
        print("# 조건부 임포트 (필요시에만)")
        print("def heavy_computation():")
        print("    import numpy as np  # 필요할 때만 임포트")
        print("    # 계산 로직...")
        print()
        
        print("# from import vs import")
        print("# 좋은 예:")
        print("from collections import Counter")
        print("count = Counter(data)")
        print()
        print("# 나쁜 예:")
        print("import collections")
        print("count = collections.Counter(data)")
        
        return True


def demonstrate_optimization_formula():
    """최적화 기법 공식 시연"""
    
    print("=" * 80)
    print("코딩테스트 최적화 테크닉 공식")
    print("=" * 80)
    
    formula = OptimizationFormula()
    
    # 1. 성능 병목 지점
    print("\n1. 성능 병목 지점과 해결책")
    print("-" * 60)
    
    bottlenecks = formula.performance_bottlenecks()
    for problem, info in bottlenecks.items():
        print(f"\n{problem}:")
        print(f"  원인: {', '.join(info['원인'])}")
        print(f"  해결: {', '.join(info['해결'])}")
    
    # 2. 입출력 최적화
    print("\n2. 입출력 최적화")
    print("-" * 60)
    
    io_opt = InputOutputOptimization()
    io_opt.fast_io_setup()
    io_opt.batch_processing_patterns()
    
    # 3. 자료구조 최적화
    print("\n3. 자료구조 최적화")
    print("-" * 60)
    
    ds_opt = DataStructureOptimization()
    ds_opt.list_vs_deque()
    ds_opt.set_vs_list_lookup()
    ds_opt.dictionary_optimization()
    
    # 4. 알고리즘 최적화
    print("\n4. 알고리즘 최적화")
    print("-" * 60)
    
    algo_opt = AlgorithmOptimization()
    algo_opt.memoization_techniques()
    algo_opt.early_termination()
    algo_opt.space_optimization()
    
    # 5. 파이썬 특화 최적화
    print("\n5. 파이썬 특화 최적화")
    print("-" * 60)
    
    python_opt = PythonSpecificOptimizations()
    python_opt.builtin_functions()
    python_opt.import_optimizations()
    
    # 6. 최적화 체크리스트
    print("\n6. 코딩테스트 최적화 체크리스트")
    print("-" * 60)
    print("""
    ✅ 시간복잡도 확인 (입력 크기 vs 허용 연산 횟수)
    ✅ 자료구조 선택 (검색 빈번 → set/dict, 양끝 작업 → deque)
    ✅ 알고리즘 선택 (정렬 여부, DP 가능성, 그리디 조건)
    ✅ 조기 종료 조건 (불가능한 경우 빠른 리턴)
    ✅ 메모이제이션 (중복 계산 제거)
    ✅ 공간 최적화 (롤링 배열, 제너레이터)
    ✅ 입출력 최적화 (sys.stdin.readline)
    ✅ 파이썬 내장 함수 활용 (sum, max, sorted 등)
    ✅ 리스트 컴프리헨션 사용
    ✅ 적절한 임포트 (필요한 것만)
    """)


if __name__ == "__main__":
    demonstrate_optimization_formula()