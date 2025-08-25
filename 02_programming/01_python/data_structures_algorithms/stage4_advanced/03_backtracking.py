"""
데이터 구조와 알고리즘 4단계: 심화 (Advanced)
Week 1-3 - 백트래킹과 분할 정복

학습 목표:
1. 백트래킹의 원리와 가지치기 전략
2. 분할 정복 알고리즘 설계와 구현
3. N-Queens, 스도쿠, 부분집합 등 실제 문제 해결
4. 시간복잡도 분석과 최적화 기법
"""

import time
from typing import List, Tuple, Set, Optional, Any
import copy


class BacktrackingAnalyzer:
    """백트래킹과 분할 정복 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
        self.solution_count = 0
        self.backtrack_count = 0
    
    def backtracking_concepts(self):
        """백트래킹 기본 개념"""
        print("=== 백트래킹 (Backtracking) 기본 개념 ===")
        print()
        print("🔄 백트래킹이란?")
        print("- 해를 찾을 때까지 가능한 모든 방법을 체계적으로 시도")
        print("- 막다른 길에 도달하면 되돌아가서 다른 경로 시도")
        print("- 가지치기(pruning)를 통해 불필요한 탐색 제거")
        print("- DFS + 조건 검사 + 되돌리기")
        print()
        
        print("🌳 백트래킹 알고리즘 구조:")
        algorithm_structure = [
            "1. 현재 상태가 유효한지 검사",
            "2. 목표에 도달했으면 해를 기록",
            "3. 가능한 다음 선택들을 시도",
            "4. 각 선택에 대해 재귀 호출",
            "5. 되돌아가서 선택을 취소 (백트래킹)"
        ]
        
        for step in algorithm_structure:
            print(f"   {step}")
        print()
        
        print("✂️ 가지치기 전략:")
        pruning_strategies = [
            ("제약 조건 검사", "현재 부분해가 제약을 위반하면 즉시 포기"),
            ("경계 검사", "현재까지의 해가 최적해보다 나쁘면 포기"),
            ("대칭성 제거", "대칭적인 해들 중 하나만 탐색"),
            ("순서 강제", "특정 순서로만 선택하여 중복 탐색 방지")
        ]
        
        for strategy, description in pruning_strategies:
            print(f"   • {strategy:12}: {description}")
        
        print()
        print("⚡ 시간복잡도:")
        print("- 최악의 경우: O(b^d) - 지수시간")
        print("- b: 각 노드의 분기 수")
        print("- d: 트리의 깊이")
        print("- 가지치기로 실제로는 훨씬 빠름")
        
        print()
        self.examples_run.append("backtracking_concepts")
    
    def n_queens_problem(self):
        """N-Queens 문제 - 백트래킹의 대표적 예"""
        print("=== N-Queens 문제 ===")
        print()
        print("♛ 문제 정의:")
        print("- N×N 체스판에 N개의 퀸을 배치")
        print("- 퀸들이 서로 공격할 수 없도록 배치")
        print("- 퀸은 상하좌우, 대각선으로 공격 가능")
        print("- 백트래킹의 고전적 문제")
        print()
        
        # 4-Queens 문제 해결
        n = 4
        print(f"🎯 {n}-Queens 문제 해결:")
        
        self.solution_count = 0
        self.backtrack_count = 0
        
        solutions = self.solve_n_queens(n)
        
        print(f"\n📊 탐색 통계:")
        print(f"   총 해의 개수: {len(solutions)}")
        print(f"   백트래킹 횟수: {self.backtrack_count}")
        print(f"   탐색 노드 수: {self.solution_count}")
        
        print(f"\n🏆 해 출력:")
        for i, solution in enumerate(solutions):
            print(f"\n해 {i+1}:")
            self.print_chess_board(solution, n)
        
        # 8-Queens 성능 테스트
        print(f"\n⚡ 8-Queens 성능 테스트:")
        start_time = time.time()
        solutions_8 = self.solve_n_queens(8)
        end_time = time.time()
        
        print(f"   8-Queens 해의 개수: {len(solutions_8)}")
        print(f"   실행 시간: {(end_time - start_time)*1000:.2f}ms")
        
        print()
        self.examples_run.append("n_queens_problem")
    
    def solve_n_queens(self, n: int) -> List[List[int]]:
        """N-Queens 백트래킹 해결"""
        solutions = []
        board = [-1] * n  # board[i] = j : i번째 행의 퀸이 j번째 열에 있음
        
        def is_safe(row: int, col: int) -> bool:
            """현재 위치에 퀸을 놓을 수 있는지 확인"""
            for prev_row in range(row):
                prev_col = board[prev_row]
                
                # 같은 열에 있는지 확인
                if prev_col == col:
                    return False
                
                # 대각선에 있는지 확인
                if abs(prev_row - row) == abs(prev_col - col):
                    return False
            
            return True
        
        def backtrack(row: int):
            """백트래킹으로 해 탐색"""
            self.solution_count += 1
            
            if row == n:
                # 모든 퀸을 배치했으면 해를 저장
                solutions.append(board.copy())
                return
            
            for col in range(n):
                if is_safe(row, col):
                    board[row] = col  # 퀸 배치
                    backtrack(row + 1)  # 다음 행으로
                    board[row] = -1  # 백트래킹 (퀸 제거)
                else:
                    self.backtrack_count += 1
        
        backtrack(0)
        return solutions
    
    def print_chess_board(self, solution: List[int], n: int):
        """체스판 출력"""
        for row in range(n):
            line = ""
            for col in range(n):
                if solution[row] == col:
                    line += "♛ "
                else:
                    line += "□ "
            print(f"     {line}")
    
    def sudoku_solver(self):
        """스도쿠 해결 - 백트래킹 응용"""
        print("=== 스도쿠 해결기 ===")
        print()
        print("🔢 문제 정의:")
        print("- 9×9 격자에 1-9 숫자 채우기")
        print("- 각 행, 열, 3×3 박스에 1-9가 한 번씩만 등장")
        print("- 백트래킹으로 빈 칸을 하나씩 채우기")
        print()
        
        # 예시 스도쿠 퍼즐 (0은 빈 칸)
        sudoku_puzzle = [
            [5, 3, 0, 0, 7, 0, 0, 0, 0],
            [6, 0, 0, 1, 9, 5, 0, 0, 0],
            [0, 9, 8, 0, 0, 0, 0, 6, 0],
            [8, 0, 0, 0, 6, 0, 0, 0, 3],
            [4, 0, 0, 8, 0, 3, 0, 0, 1],
            [7, 0, 0, 0, 2, 0, 0, 0, 6],
            [0, 6, 0, 0, 0, 0, 2, 8, 0],
            [0, 0, 0, 4, 1, 9, 0, 0, 5],
            [0, 0, 0, 0, 8, 0, 0, 7, 9]
        ]
        
        print("🎯 초기 퍼즐:")
        self.print_sudoku(sudoku_puzzle)
        
        # 스도쿠 해결
        start_time = time.time()
        solved = self.solve_sudoku(copy.deepcopy(sudoku_puzzle))
        end_time = time.time()
        
        if solved:
            print("\n✅ 해결된 스도쿠:")
            self.print_sudoku(sudoku_puzzle)
            print(f"\n⏱️ 해결 시간: {(end_time - start_time)*1000:.2f}ms")
        else:
            print("\n❌ 해결할 수 없는 퍼즐입니다.")
        
        print()
        self.examples_run.append("sudoku_solver")
    
    def solve_sudoku(self, board: List[List[int]]) -> bool:
        """스도쿠 백트래킹 해결"""
        
        def is_valid(board: List[List[int]], row: int, col: int, num: int) -> bool:
            """숫자를 놓을 수 있는지 확인"""
            
            # 행 검사
            for x in range(9):
                if board[row][x] == num:
                    return False
            
            # 열 검사
            for x in range(9):
                if board[x][col] == num:
                    return False
            
            # 3×3 박스 검사
            start_row = row - row % 3
            start_col = col - col % 3
            
            for i in range(3):
                for j in range(3):
                    if board[i + start_row][j + start_col] == num:
                        return False
            
            return True
        
        def solve() -> bool:
            """백트래킹으로 스도쿠 해결"""
            for row in range(9):
                for col in range(9):
                    if board[row][col] == 0:  # 빈 칸 발견
                        for num in range(1, 10):  # 1-9 시도
                            if is_valid(board, row, col, num):
                                board[row][col] = num  # 숫자 배치
                                
                                if solve():  # 재귀 호출
                                    return True
                                
                                board[row][col] = 0  # 백트래킹
                        
                        return False  # 1-9 모두 불가능
            
            return True  # 모든 칸이 채워짐
        
        return solve()
    
    def print_sudoku(self, board: List[List[int]]):
        """스도쿠 보드 출력"""
        for i in range(9):
            if i % 3 == 0 and i != 0:
                print("   ------+-------+------")
            
            line = "   "
            for j in range(9):
                if j % 3 == 0 and j != 0:
                    line += "| "
                
                if board[i][j] == 0:
                    line += ". "
                else:
                    line += f"{board[i][j]} "
            
            print(line)
    
    def subset_sum_problem(self):
        """부분집합 합 문제"""
        print("=== 부분집합 합 문제 ===")
        print()
        print("🎯 문제 정의:")
        print("- 주어진 집합에서 부분집합을 선택")
        print("- 선택된 원소들의 합이 목표값과 일치")
        print("- 가능한 모든 부분집합 또는 하나의 해 찾기")
        print()
        
        # 예시 데이터
        numbers = [3, 34, 4, 12, 5, 2]
        target = 9
        
        print(f"📋 주어진 집합: {numbers}")
        print(f"🎯 목표 합: {target}")
        print()
        
        # 모든 해 찾기
        all_solutions = self.find_all_subset_sums(numbers, target)
        
        print(f"🔍 모든 해:")
        if all_solutions:
            for i, solution in enumerate(all_solutions):
                print(f"   해 {i+1}: {solution} (합: {sum(solution)})")
        else:
            print("   해가 존재하지 않습니다.")
        
        # 하나의 해만 찾기 (더 빠름)
        print(f"\n⚡ 첫 번째 해만 찾기:")
        first_solution = self.find_one_subset_sum(numbers, target)
        
        if first_solution:
            print(f"   해: {first_solution} (합: {sum(first_solution)})")
        else:
            print("   해가 존재하지 않습니다.")
        
        # 큰 데이터로 성능 테스트
        print(f"\n📊 성능 테스트:")
        large_numbers = [i for i in range(1, 21)]  # 1-20
        large_target = 50
        
        start_time = time.time()
        large_solution = self.find_one_subset_sum(large_numbers, large_target)
        end_time = time.time()
        
        print(f"   집합 크기: {len(large_numbers)}")
        print(f"   목표값: {large_target}")
        print(f"   실행시간: {(end_time - start_time)*1000:.2f}ms")
        print(f"   결과: {'찾음' if large_solution else '없음'}")
        
        print()
        self.examples_run.append("subset_sum_problem")
    
    def find_all_subset_sums(self, numbers: List[int], target: int) -> List[List[int]]:
        """모든 부분집합 합 해 찾기"""
        solutions = []
        
        def backtrack(index: int, current_subset: List[int], current_sum: int):
            if current_sum == target:
                solutions.append(current_subset.copy())
                return
            
            if index >= len(numbers) or current_sum > target:
                return
            
            # 현재 숫자 포함
            current_subset.append(numbers[index])
            backtrack(index + 1, current_subset, current_sum + numbers[index])
            current_subset.pop()  # 백트래킹
            
            # 현재 숫자 제외
            backtrack(index + 1, current_subset, current_sum)
        
        backtrack(0, [], 0)
        return solutions
    
    def find_one_subset_sum(self, numbers: List[int], target: int) -> Optional[List[int]]:
        """하나의 부분집합 합 해 찾기"""
        
        def backtrack(index: int, current_subset: List[int], current_sum: int) -> bool:
            if current_sum == target:
                return True
            
            if index >= len(numbers) or current_sum > target:
                return False
            
            # 현재 숫자 포함
            current_subset.append(numbers[index])
            if backtrack(index + 1, current_subset, current_sum + numbers[index]):
                return True
            current_subset.pop()  # 백트래킹
            
            # 현재 숫자 제외
            if backtrack(index + 1, current_subset, current_sum):
                return True
            
            return False
        
        result = []
        if backtrack(0, result, 0):
            return result
        else:
            return None
    
    def divide_and_conquer_concepts(self):
        """분할 정복 기본 개념"""
        print("=== 분할 정복 (Divide and Conquer) ===")
        print()
        print("⚔️ 분할 정복이란?")
        print("- 큰 문제를 작은 부분 문제들로 분할")
        print("- 부분 문제들을 재귀적으로 해결")
        print("- 부분 해들을 결합하여 전체 해 구성")
        print("- Master Theorem으로 시간복잡도 분석")
        print()
        
        print("🔄 분할 정복 알고리즘 구조:")
        structure_steps = [
            "1. 분할(Divide): 문제를 더 작은 부분 문제들로 분할",
            "2. 정복(Conquer): 부분 문제들을 재귀적으로 해결",
            "3. 결합(Combine): 부분 해들을 합쳐 전체 해 구성"
        ]
        
        for step in structure_steps:
            print(f"   {step}")
        print()
        
        print("📊 대표적인 분할 정복 알고리즘:")
        examples = [
            ("머지 소트", "O(n log n)", "배열을 반으로 나누어 정렬 후 병합"),
            ("퀵 소트", "O(n log n) 평균", "피벗 기준으로 분할 후 정렬"),
            ("이진 탐색", "O(log n)", "중간값과 비교하여 반으로 줄임"),
            ("거듭제곱", "O(log n)", "지수를 반으로 나누어 계산"),
            ("행렬 곱셈", "O(n^2.81)", "Strassen 알고리즘")
        ]
        
        print(f"{'알고리즘':12} | {'시간복잡도':12} | {'설명':20}")
        print("-" * 50)
        
        for name, complexity, description in examples:
            print(f"{name:12} | {complexity:12} | {description}")
        
        print()
        self.examples_run.append("divide_and_conquer_concepts")
    
    def merge_sort_detailed(self):
        """머지소트 상세 분석"""
        print("=== 머지소트 분할 정복 분석 ===")
        print()
        
        arr = [38, 27, 43, 3, 9, 82, 10]
        print(f"🔢 정렬할 배열: {arr}")
        print()
        
        print("🔄 분할 정복 과정:")
        sorted_arr = self.merge_sort_with_trace(arr.copy(), 0)
        
        print(f"\n✅ 최종 결과: {sorted_arr}")
        print()
        
        # 성능 분석
        print("📊 성능 분석:")
        sizes = [100, 1000, 10000]
        
        for size in sizes:
            test_arr = list(range(size, 0, -1))  # 역순 정렬
            
            start_time = time.time()
            self.merge_sort_simple(test_arr)
            end_time = time.time()
            
            print(f"   크기 {size:5d}: {(end_time - start_time)*1000:6.2f}ms")
        
        print()
        print("💡 머지소트의 분할 정복 특성:")
        print("   - T(n) = 2T(n/2) + O(n)")
        print("   - Master Theorem: O(n log n)")
        print("   - 안정 정렬, 예측 가능한 성능")
        print("   - 추가 메모리 O(n) 필요")
        
        print()
        self.examples_run.append("merge_sort_detailed")
    
    def merge_sort_with_trace(self, arr: List[int], depth: int) -> List[int]:
        """추적 기능이 있는 머지소트"""
        indent = "  " * depth
        print(f"{indent}분할: {arr}")
        
        if len(arr) <= 1:
            print(f"{indent}기저: {arr}")
            return arr
        
        mid = len(arr) // 2
        left = arr[:mid]
        right = arr[mid:]
        
        print(f"{indent}왼쪽: {left}")
        print(f"{indent}오른쪽: {right}")
        
        # 재귀 호출
        left_sorted = self.merge_sort_with_trace(left, depth + 1)
        right_sorted = self.merge_sort_with_trace(right, depth + 1)
        
        # 병합
        merged = self.merge_arrays_simple(left_sorted, right_sorted)
        print(f"{indent}병합: {merged}")
        
        return merged
    
    def merge_sort_simple(self, arr: List[int]):
        """간단한 머지소트 (성능 측정용)"""
        if len(arr) <= 1:
            return arr
        
        mid = len(arr) // 2
        left = self.merge_sort_simple(arr[:mid])
        right = self.merge_sort_simple(arr[mid:])
        
        return self.merge_arrays_simple(left, right)
    
    def merge_arrays_simple(self, left: List[int], right: List[int]) -> List[int]:
        """두 배열 병합"""
        result = []
        i = j = 0
        
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                result.append(left[i])
                i += 1
            else:
                result.append(right[j])
                j += 1
        
        result.extend(left[i:])
        result.extend(right[j:])
        
        return result
    
    def fast_power_algorithm(self):
        """고속 거듭제곱 - 분할 정복 응용"""
        print("=== 고속 거듭제곱 알고리즘 ===")
        print()
        print("⚡ 문제 정의:")
        print("- x^n을 효율적으로 계산")
        print("- 단순 반복: O(n)")
        print("- 분할 정복: O(log n)")
        print()
        
        # 예시 계산
        base = 2
        exponent = 10
        
        print(f"🧮 예시: {base}^{exponent} 계산")
        print()
        
        # 단순 방법
        start_time = time.time()
        simple_result = self.power_simple(base, exponent)
        simple_time = time.time() - start_time
        
        # 분할 정복 방법
        start_time = time.time()
        fast_result = self.power_fast(base, exponent)
        fast_time = time.time() - start_time
        
        print(f"단순 방법 결과: {simple_result}")
        print(f"고속 방법 결과: {fast_result}")
        print(f"결과 일치: {'✅' if simple_result == fast_result else '❌'}")
        print()
        
        # 큰 지수로 성능 비교
        print("📊 성능 비교 (큰 지수):")
        large_exponents = [100, 1000, 10000]
        
        for exp in large_exponents:
            # 단순 방법은 너무 느려서 스킵
            start_time = time.time()
            fast_result = self.power_fast(2, exp)
            fast_time = time.time() - start_time
            
            print(f"   2^{exp}: {fast_time*1000:.4f}ms")
        
        print()
        print("🔍 분할 정복 과정 추적:")
        self.power_fast_with_trace(3, 8, 0)
        
        print()
        self.examples_run.append("fast_power_algorithm")
    
    def power_simple(self, base: int, exp: int) -> int:
        """단순한 거듭제곱 O(n)"""
        result = 1
        for _ in range(exp):
            result *= base
        return result
    
    def power_fast(self, base: int, exp: int) -> int:
        """고속 거듭제곱 O(log n)"""
        if exp == 0:
            return 1
        if exp == 1:
            return base
        
        if exp % 2 == 0:
            half = self.power_fast(base, exp // 2)
            return half * half
        else:
            return base * self.power_fast(base, exp - 1)
    
    def power_fast_with_trace(self, base: int, exp: int, depth: int) -> int:
        """추적 기능이 있는 고속 거듭제곱"""
        indent = "  " * depth
        print(f"{indent}계산: {base}^{exp}")
        
        if exp == 0:
            print(f"{indent}기저: 1")
            return 1
        if exp == 1:
            print(f"{indent}기저: {base}")
            return base
        
        if exp % 2 == 0:
            print(f"{indent}짝수: {base}^{exp} = ({base}^{exp//2})^2")
            half = self.power_fast_with_trace(base, exp // 2, depth + 1)
            result = half * half
            print(f"{indent}결과: {result}")
            return result
        else:
            print(f"{indent}홀수: {base}^{exp} = {base} * {base}^{exp-1}")
            recursive_result = self.power_fast_with_trace(base, exp - 1, depth + 1)
            result = base * recursive_result
            print(f"{indent}결과: {result}")
            return result
    
    def closest_pair_problem(self):
        """최근접 점 쌍 - 분할 정복 기하 알고리즘"""
        print("=== 최근접 점 쌍 문제 ===")
        print()
        print("📍 문제 정의:")
        print("- 2차원 평면의 n개 점에서 가장 가까운 점 쌍 찾기")
        print("- 단순 방법: O(n²)")
        print("- 분할 정복: O(n log n)")
        print()
        
        # 예시 점들
        points = [
            (2, 3), (12, 30), (40, 50), (5, 1), (12, 10), (3, 4)
        ]
        
        print(f"📋 점들: {points}")
        
        # 최근접 점 쌍 찾기
        min_distance, closest_pair = self.closest_pair_divide_conquer(points)
        
        print(f"\n🎯 결과:")
        print(f"   최근접 점 쌍: {closest_pair}")
        print(f"   거리: {min_distance:.4f}")
        
        # 단순 방법과 비교
        simple_distance, simple_pair = self.closest_pair_brute_force(points)
        
        print(f"\n🔍 검증 (단순 방법):")
        print(f"   최근접 점 쌍: {simple_pair}")
        print(f"   거리: {simple_distance:.4f}")
        print(f"   결과 일치: {'✅' if abs(min_distance - simple_distance) < 1e-9 else '❌'}")
        
        # 성능 비교
        print(f"\n📊 성능 비교:")
        sizes = [100, 500, 1000]
        
        import random
        
        for size in sizes:
            # 랜덤 점들 생성
            random_points = [(random.uniform(0, 100), random.uniform(0, 100)) for _ in range(size)]
            
            # 분할 정복 방법
            start_time = time.time()
            dc_distance, _ = self.closest_pair_divide_conquer(random_points)
            dc_time = time.time() - start_time
            
            print(f"   크기 {size:4d}: {dc_time*1000:6.2f}ms")
        
        print()
        self.examples_run.append("closest_pair_problem")
    
    def closest_pair_divide_conquer(self, points: List[Tuple[float, float]]) -> Tuple[float, Tuple[Tuple[float, float], Tuple[float, float]]]:
        """분할 정복으로 최근접 점 쌍 찾기"""
        
        def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
            return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5
        
        def closest_pair_rec(px: List[Tuple[float, float]], py: List[Tuple[float, float]]) -> Tuple[float, Tuple[Tuple[float, float], Tuple[float, float]]]:
            n = len(px)
            
            # 기저 사례: 3개 이하는 브루트 포스
            if n <= 3:
                return self.closest_pair_brute_force(px)
            
            # 중점으로 분할
            mid = n // 2
            midpoint = px[mid]
            
            pxl = px[:mid]
            pxr = px[mid:]
            
            pyl = [point for point in py if point[0] <= midpoint[0]]
            pyr = [point for point in py if point[0] > midpoint[0]]
            
            # 재귀 호출
            dl, pairl = closest_pair_rec(pxl, pyl)
            dr, pairr = closest_pair_rec(pxr, pyr)
            
            # 최소값 선택
            if dl <= dr:
                d = dl
                min_pair = pairl
            else:
                d = dr
                min_pair = pairr
            
            # 중앙 스트립에서 더 가까운 쌍 찾기
            strip = [point for point in py if abs(point[0] - midpoint[0]) < d]
            
            for i in range(len(strip)):
                j = i + 1
                while j < len(strip) and (strip[j][1] - strip[i][1]) < d:
                    dist = distance(strip[i], strip[j])
                    if dist < d:
                        d = dist
                        min_pair = (strip[i], strip[j])
                    j += 1
            
            return d, min_pair
        
        # 점들을 x, y 좌표로 각각 정렬
        px = sorted(points, key=lambda p: p[0])
        py = sorted(points, key=lambda p: p[1])
        
        return closest_pair_rec(px, py)
    
    def closest_pair_brute_force(self, points: List[Tuple[float, float]]) -> Tuple[float, Tuple[Tuple[float, float], Tuple[float, float]]]:
        """브루트 포스로 최근접 점 쌍 찾기"""
        min_distance = float('inf')
        closest_pair = None
        
        def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
            return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5
        
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                dist = distance(points[i], points[j])
                if dist < min_distance:
                    min_distance = dist
                    closest_pair = (points[i], points[j])
        
        return min_distance, closest_pair
    
    def optimization_techniques(self):
        """백트래킹과 분할정복 최적화 기법"""
        print("=== 최적화 기법 ===")
        print()
        
        print("✂️ 백트래킹 최적화:")
        backtracking_optimizations = [
            ("조기 가지치기", "제약 조건을 빨리 확인하여 불가능한 경로 제거"),
            ("제약 전파", "하나의 선택이 다른 선택에 미치는 영향 미리 계산"),
            ("변수 순서", "제약이 많은 변수부터 먼저 할당"),
            ("값 순서", "실패 확률이 낮은 값부터 시도"),
            ("대칭성 제거", "대칭적인 해를 하나로 통합")
        ]
        
        for technique, description in backtracking_optimizations:
            print(f"   • {technique:12}: {description}")
        print()
        
        print("⚡ 분할 정복 최적화:")
        divide_conquer_optimizations = [
            ("임계값 설정", "작은 문제는 간단한 방법 사용"),
            ("메모이제이션", "중복 계산 결과 저장"),
            ("반복적 구현", "재귀 대신 반복문으로 스택 오버플로우 방지"),
            ("병렬화", "독립적인 부분 문제들을 병렬 처리"),
            ("캐시 효율성", "메모리 접근 패턴 최적화")
        ]
        
        for technique, description in divide_conquer_optimizations:
            print(f"   • {technique:12}: {description}")
        print()
        
        # 임계값 최적화 예시
        print("🔍 임계값 최적화 예시 (머지소트):")
        
        def optimized_merge_sort(arr: List[int], threshold: int = 10) -> List[int]:
            if len(arr) <= threshold:
                # 작은 배열은 삽입 정렬
                return sorted(arr)
            
            mid = len(arr) // 2
            left = optimized_merge_sort(arr[:mid], threshold)
            right = optimized_merge_sort(arr[mid:], threshold)
            
            return self.merge_arrays_simple(left, right)
        
        # 성능 비교
        test_arr = [random.randint(1, 1000) for _ in range(1000)]
        
        start_time = time.time()
        result1 = self.merge_sort_simple(test_arr.copy())
        time1 = time.time() - start_time
        
        start_time = time.time()
        result2 = optimized_merge_sort(test_arr.copy())
        time2 = time.time() - start_time
        
        print(f"   일반 머지소트: {time1*1000:.2f}ms")
        print(f"   최적화 버전: {time2*1000:.2f}ms")
        print(f"   개선 효과: {((time1-time2)/time1)*100:.1f}%")
        
        print()
        self.examples_run.append("optimization_techniques")
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🔄 데이터 구조와 알고리즘 4단계: 심화 - 백트래킹과 분할 정복")
        print("=" * 70)
        
        self.backtracking_concepts()
        self.n_queens_problem()
        self.sudoku_solver()
        self.subset_sum_problem()
        self.divide_and_conquer_concepts()
        self.merge_sort_detailed()
        self.fast_power_algorithm()
        self.closest_pair_problem()
        self.optimization_techniques()
        
        print("=" * 70)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 백트래킹과 분할 정복 학습을 완료했습니다!")
        print()
        print("🔄 학습 요약:")
        print("- 백트래킹: 체계적 탐색 + 가지치기로 해공간 효율적 탐색")
        print("- 분할정복: 큰 문제를 작은 문제로 나누어 해결")
        print("- 응용: N-Queens, 스도쿠, 머지소트, 고속거듭제곱")
        print("- 최적화: 가지치기, 임계값, 메모이제이션")
        print()
        print("🚀 다음 학습 내용:")
        print("- 5단계 확장: AVL트리, Red-Black트리, B-트리")
        print("- 고급 그래프 알고리즘 (최단경로, 네트워크플로우)")


if __name__ == "__main__":
    # 메인 실행부
    analyzer = BacktrackingAnalyzer()
    analyzer.run_all_examples()
    
    print("\n🎯 실습 과제:")
    print("1. 그래프 색칠 문제 (Graph Coloring) 백트래킹 구현")
    print("2. 단어 퍼즐 해결기 (Word Search) 구현")
    print("3. Strassen 행렬 곱셈 알고리즘 구현")
    print("4. 큰 수 곱셈 (Karatsuba) 알고리즘 구현")