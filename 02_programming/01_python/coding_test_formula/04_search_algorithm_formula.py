"""
코딩테스트 공식집 - 4. 탐색 알고리즘 패턴 공식
Search Algorithm Pattern Formula for Coding Tests
"""

import time
from collections import deque
from typing import List, Tuple, Optional, Set
import bisect


class SearchFormula:
    """탐색 알고리즘 선택 공식"""
    
    @staticmethod
    def select_search_algorithm(problem_type: str) -> dict:
        """문제 유형별 탐색 알고리즘 선택"""
        patterns = {
            "정렬된 배열에서 값 찾기": {
                "알고리즘": "이진 탐색",
                "복잡도": "O(log N)",
                "조건": "배열이 정렬되어 있어야 함"
            },
            "최단 경로 (가중치 X)": {
                "알고리즘": "BFS",
                "복잡도": "O(V + E)",
                "조건": "모든 간선의 가중치가 동일"
            },
            "모든 경로 탐색": {
                "알고리즘": "DFS",
                "복잡도": "O(V + E)",
                "조건": "백트래킹, 순환 탐지"
            },
            "최소값의 최대/최대값의 최소": {
                "알고리즘": "이진 탐색 (파라메트릭)",
                "복잡도": "O(log N × 검증)",
                "조건": "결정 문제로 변환 가능"
            },
            "K번째 원소": {
                "알고리즘": "퀵셀렉트 / 이진 탐색",
                "복잡도": "O(N) 평균 / O(log N)",
                "조건": "부분 정렬 또는 전체 정렬"
            }
        }
        return patterns.get(problem_type, {"알고리즘": "선형 탐색", "복잡도": "O(N)"})


class BinarySearchPatterns:
    """이진 탐색 패턴"""
    
    @staticmethod
    def basic_binary_search(arr: List[int], target: int) -> int:
        """기본 이진 탐색 - O(log N)"""
        left, right = 0, len(arr) - 1
        
        while left <= right:
            mid = (left + right) // 2
            
            if arr[mid] == target:
                return mid
            elif arr[mid] < target:
                left = mid + 1
            else:
                right = mid - 1
        
        return -1
    
    @staticmethod
    def lower_bound(arr: List[int], target: int) -> int:
        """target 이상인 첫 번째 원소의 인덱스"""
        left, right = 0, len(arr)
        
        while left < right:
            mid = (left + right) // 2
            if arr[mid] < target:
                left = mid + 1
            else:
                right = mid
        
        return left
    
    @staticmethod
    def upper_bound(arr: List[int], target: int) -> int:
        """target 초과인 첫 번째 원소의 인덱스"""
        left, right = 0, len(arr)
        
        while left < right:
            mid = (left + right) // 2
            if arr[mid] <= target:
                left = mid + 1
            else:
                right = mid
        
        return left
    
    @staticmethod
    def parametric_search_example():
        """파라메트릭 서치 예제: 나무 자르기"""
        print("\n🔍 파라메트릭 서치: 나무 자르기")
        print("-" * 40)
        
        def can_cut_trees(trees: List[int], height: int, required: int) -> bool:
            """주어진 높이로 잘랐을 때 필요한 양을 얻을 수 있는가?"""
            total = sum(max(0, tree - height) for tree in trees)
            return total >= required
        
        trees = [20, 15, 10, 17]
        required = 7
        
        # 이진 탐색으로 최적 높이 찾기
        left, right = 0, max(trees)
        result = 0
        
        while left <= right:
            mid = (left + right) // 2
            
            if can_cut_trees(trees, mid, required):
                result = mid
                left = mid + 1  # 더 높은 높이 시도
            else:
                right = mid - 1  # 낮은 높이 시도
        
        print(f"나무 높이: {trees}")
        print(f"필요한 나무: {required}m")
        print(f"최적 절단 높이: {result}m")
        
        # 검증
        cut_amount = sum(max(0, tree - result) for tree in trees)
        print(f"얻을 수 있는 나무: {cut_amount}m")
        
        return result
    
    @staticmethod
    def bisect_module_example():
        """bisect 모듈 활용"""
        print("\n📦 bisect 모듈 활용")
        print("-" * 40)
        
        arr = [1, 3, 3, 3, 5, 7, 9]
        print(f"배열: {arr}")
        
        # bisect_left: target 이상인 첫 위치
        idx_left = bisect.bisect_left(arr, 3)
        print(f"bisect_left(3): {idx_left} (인덱스)")
        
        # bisect_right: target 초과인 첫 위치
        idx_right = bisect.bisect_right(arr, 3)
        print(f"bisect_right(3): {idx_right} (인덱스)")
        
        # 3의 개수
        count = idx_right - idx_left
        print(f"3의 개수: {count}")
        
        # 삽입 위치 찾기
        insert_pos = bisect.bisect_left(arr, 4)
        print(f"4를 삽입할 위치: {insert_pos}")
        
        # insort: 정렬 유지하며 삽입
        bisect.insort(arr, 4)
        print(f"4 삽입 후: {arr}")


class BFSDFSPatterns:
    """BFS/DFS 패턴"""
    
    @staticmethod
    def bfs_shortest_path():
        """BFS로 최단 경로 찾기"""
        print("\n🚶 BFS: 미로 최단 경로")
        print("-" * 40)
        
        # 미로 (0: 빈 칸, 1: 벽)
        maze = [
            [0, 0, 0, 0],
            [1, 1, 0, 1],
            [0, 0, 0, 0],
            [0, 1, 1, 0]
        ]
        
        def bfs_maze(maze: List[List[int]], start: Tuple[int, int], end: Tuple[int, int]) -> int:
            """미로에서 최단 경로 길이 찾기"""
            rows, cols = len(maze), len(maze[0])
            queue = deque([(start[0], start[1], 0)])  # (row, col, distance)
            visited = set()
            visited.add(start)
            
            directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # 상하좌우
            
            while queue:
                row, col, dist = queue.popleft()
                
                if (row, col) == end:
                    return dist
                
                for dr, dc in directions:
                    new_row, new_col = row + dr, col + dc
                    
                    if (0 <= new_row < rows and 
                        0 <= new_col < cols and 
                        maze[new_row][new_col] == 0 and 
                        (new_row, new_col) not in visited):
                        
                        visited.add((new_row, new_col))
                        queue.append((new_row, new_col, dist + 1))
            
            return -1  # 경로 없음
        
        start = (0, 0)
        end = (3, 3)
        distance = bfs_maze(maze, start, end)
        
        # 미로 출력
        for i, row in enumerate(maze):
            row_str = ""
            for j, cell in enumerate(row):
                if (i, j) == start:
                    row_str += "S "
                elif (i, j) == end:
                    row_str += "E "
                elif cell == 1:
                    row_str += "■ "
                else:
                    row_str += "□ "
            print(row_str)
        
        print(f"\n최단 거리: {distance}")
        return distance
    
    @staticmethod
    def dfs_all_paths():
        """DFS로 모든 경로 찾기"""
        print("\n🌳 DFS: 모든 경로 탐색")
        print("-" * 40)
        
        def dfs_paths(graph: dict, start: str, end: str, path: List[str] = None) -> List[List[str]]:
            """그래프에서 모든 경로 찾기"""
            if path is None:
                path = []
            
            path = path + [start]
            
            if start == end:
                return [path]
            
            paths = []
            for node in graph.get(start, []):
                if node not in path:  # 순환 방지
                    new_paths = dfs_paths(graph, node, end, path)
                    paths.extend(new_paths)
            
            return paths
        
        # 그래프 정의
        graph = {
            'A': ['B', 'C'],
            'B': ['D', 'E'],
            'C': ['F'],
            'D': ['F'],
            'E': ['F'],
            'F': []
        }
        
        all_paths = dfs_paths(graph, 'A', 'F')
        
        print("그래프:")
        for node, neighbors in graph.items():
            print(f"  {node} → {neighbors}")
        
        print(f"\nA에서 F로 가는 모든 경로:")
        for i, path in enumerate(all_paths, 1):
            print(f"  경로 {i}: {' → '.join(path)}")
        
        return all_paths
    
    @staticmethod
    def dfs_backtracking():
        """DFS 백트래킹: N-Queens"""
        print("\n♛ DFS 백트래킹: N-Queens")
        print("-" * 40)
        
        def solve_n_queens(n: int) -> List[List[str]]:
            """N-Queens 문제 해결"""
            def is_safe(board: List[int], row: int, col: int) -> bool:
                """퀸을 놓을 수 있는지 확인"""
                for i in range(row):
                    if board[i] == col or \
                       board[i] - i == col - row or \
                       board[i] + i == col + row:
                        return False
                return True
            
            def dfs(board: List[int], row: int):
                """DFS로 해 찾기"""
                if row == n:
                    solutions.append(board[:])
                    return
                
                for col in range(n):
                    if is_safe(board, row, col):
                        board[row] = col
                        dfs(board, row + 1)
                        board[row] = -1
            
            solutions = []
            board = [-1] * n
            dfs(board, 0)
            
            # 보드 형태로 변환
            result = []
            for sol in solutions:
                board_str = []
                for row in sol:
                    line = '.' * row + 'Q' + '.' * (n - row - 1)
                    board_str.append(line)
                result.append(board_str)
            
            return result
        
        n = 4
        solutions = solve_n_queens(n)
        
        print(f"{n}×{n} 체스판의 N-Queens 해: {len(solutions)}개")
        
        if solutions:
            print("\n첫 번째 해:")
            for row in solutions[0]:
                print(f"  {row}")
        
        return solutions


class SpecialSearchPatterns:
    """특수 탐색 패턴"""
    
    @staticmethod
    def two_pointers_search():
        """투 포인터 탐색"""
        print("\n👆👆 투 포인터 탐색")
        print("-" * 40)
        
        def find_pair_with_sum(arr: List[int], target: int) -> Optional[Tuple[int, int]]:
            """정렬된 배열에서 합이 target인 두 수 찾기"""
            left, right = 0, len(arr) - 1
            
            while left < right:
                current_sum = arr[left] + arr[right]
                
                if current_sum == target:
                    return (arr[left], arr[right])
                elif current_sum < target:
                    left += 1
                else:
                    right -= 1
            
            return None
        
        arr = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        target = 10
        
        result = find_pair_with_sum(arr, target)
        print(f"배열: {arr}")
        print(f"목표 합: {target}")
        print(f"결과: {result}")
        
        return result
    
    @staticmethod
    def sliding_window_search():
        """슬라이딩 윈도우 탐색"""
        print("\n🪟 슬라이딩 윈도우 탐색")
        print("-" * 40)
        
        def longest_substring_k_distinct(s: str, k: int) -> int:
            """최대 k개의 서로 다른 문자를 포함하는 가장 긴 부분 문자열"""
            if not s or k == 0:
                return 0
            
            left = 0
            max_length = 0
            char_count = {}
            
            for right in range(len(s)):
                char = s[right]
                char_count[char] = char_count.get(char, 0) + 1
                
                while len(char_count) > k:
                    left_char = s[left]
                    char_count[left_char] -= 1
                    if char_count[left_char] == 0:
                        del char_count[left_char]
                    left += 1
                
                max_length = max(max_length, right - left + 1)
            
            return max_length
        
        s = "eceba"
        k = 2
        result = longest_substring_k_distinct(s, k)
        
        print(f"문자열: '{s}'")
        print(f"최대 {k}개 서로 다른 문자")
        print(f"가장 긴 부분 문자열 길이: {result}")
        
        # 실제 부분 문자열 찾기
        left = 0
        char_count = {}
        for right in range(len(s)):
            char = s[right]
            char_count[char] = char_count.get(char, 0) + 1
            
            while len(char_count) > k:
                left_char = s[left]
                char_count[left_char] -= 1
                if char_count[left_char] == 0:
                    del char_count[left_char]
                left += 1
            
            if right - left + 1 == result:
                print(f"부분 문자열: '{s[left:right+1]}'")
                break
        
        return result
    
    @staticmethod
    def ternary_search():
        """삼분 탐색 (단봉 함수)"""
        print("\n🔺 삼분 탐색 (단봉 함수)")
        print("-" * 40)
        
        def find_peak(func, left: float, right: float, epsilon: float = 1e-6) -> float:
            """단봉 함수의 최대값 위치 찾기"""
            while right - left > epsilon:
                mid1 = left + (right - left) / 3
                mid2 = right - (right - left) / 3
                
                if func(mid1) < func(mid2):
                    left = mid1
                else:
                    right = mid2
            
            return (left + right) / 2
        
        # 예제: -x^2 + 4x + 5 (최대값 x=2)
        def parabola(x):
            return -x**2 + 4*x + 5
        
        peak_x = find_peak(parabola, -10, 10)
        peak_y = parabola(peak_x)
        
        print(f"함수: f(x) = -x² + 4x + 5")
        print(f"최대값 위치: x = {peak_x:.4f}")
        print(f"최대값: f({peak_x:.4f}) = {peak_y:.4f}")
        
        return peak_x


def benchmark_search_algorithms():
    """탐색 알고리즘 성능 벤치마크"""
    print("\n" + "=" * 60)
    print("탐색 알고리즘 성능 비교")
    print("=" * 60)
    
    n = 100000
    arr = list(range(n))
    target = n // 2
    
    # 선형 탐색
    start = time.perf_counter()
    for i in range(len(arr)):
        if arr[i] == target:
            break
    linear_time = time.perf_counter() - start
    
    # 이진 탐색
    start = time.perf_counter()
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            break
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    binary_time = time.perf_counter() - start
    
    # bisect 모듈
    start = time.perf_counter()
    idx = bisect.bisect_left(arr, target)
    bisect_time = time.perf_counter() - start
    
    print(f"배열 크기: {n:,}")
    print(f"찾는 값: {target:,}")
    print(f"\n선형 탐색:   {linear_time*1000:.4f} ms")
    print(f"이진 탐색:   {binary_time*1000:.4f} ms")
    print(f"bisect 모듈: {bisect_time*1000:.4f} ms")
    print(f"\n속도 비교:")
    print(f"  이진 탐색이 선형 탐색보다 {linear_time/binary_time:.0f}배 빠름")


def demonstrate_search_formula():
    """탐색 알고리즘 패턴 공식 시연"""
    
    print("=" * 80)
    print("코딩테스트 탐색 알고리즘 패턴 공식")
    print("=" * 80)
    
    formula = SearchFormula()
    
    # 1. 문제 유형별 알고리즘 선택
    print("\n1. 문제 유형별 탐색 알고리즘 선택")
    print("-" * 60)
    
    problem_types = [
        "정렬된 배열에서 값 찾기",
        "최단 경로 (가중치 X)",
        "모든 경로 탐색",
        "최소값의 최대/최대값의 최소",
        "K번째 원소"
    ]
    
    for problem in problem_types:
        solution = formula.select_search_algorithm(problem)
        print(f"\n{problem}:")
        for key, value in solution.items():
            print(f"  {key}: {value}")
    
    # 2. 이진 탐색 패턴
    print("\n2. 이진 탐색 패턴")
    print("-" * 60)
    
    binary_patterns = BinarySearchPatterns()
    
    # 기본 이진 탐색
    arr = [1, 3, 5, 7, 9, 11, 13]
    target = 7
    idx = binary_patterns.basic_binary_search(arr, target)
    print(f"\n기본 이진 탐색:")
    print(f"  배열: {arr}")
    print(f"  찾는 값: {target}")
    print(f"  인덱스: {idx}")
    
    # Lower/Upper Bound
    arr = [1, 2, 2, 2, 3, 4, 5]
    print(f"\nBound 탐색:")
    print(f"  배열: {arr}")
    print(f"  lower_bound(2): {binary_patterns.lower_bound(arr, 2)}")
    print(f"  upper_bound(2): {binary_patterns.upper_bound(arr, 2)}")
    
    # 파라메트릭 서치
    binary_patterns.parametric_search_example()
    
    # bisect 모듈
    binary_patterns.bisect_module_example()
    
    # 3. BFS/DFS 패턴
    print("\n3. BFS/DFS 패턴")
    print("-" * 60)
    
    bfs_dfs = BFSDFSPatterns()
    
    # BFS 최단 경로
    bfs_dfs.bfs_shortest_path()
    
    # DFS 모든 경로
    bfs_dfs.dfs_all_paths()
    
    # DFS 백트래킹
    bfs_dfs.dfs_backtracking()
    
    # 4. 특수 탐색 패턴
    print("\n4. 특수 탐색 패턴")
    print("-" * 60)
    
    special = SpecialSearchPatterns()
    
    # 투 포인터
    special.two_pointers_search()
    
    # 슬라이딩 윈도우
    special.sliding_window_search()
    
    # 삼분 탐색
    special.ternary_search()
    
    # 5. 성능 벤치마크
    benchmark_search_algorithms()
    
    # 6. 실전 팁
    print("\n5. 탐색 알고리즘 실전 팁")
    print("-" * 60)
    print("""
    ✅ 정렬된 배열 → 이진 탐색
    ✅ 최단 경로 → BFS (가중치 없음)
    ✅ 모든 경로/조합 → DFS + 백트래킹
    ✅ 파라메트릭 서치 → "최소의 최대" 문제
    ✅ 투 포인터 → 정렬 후 양끝에서 접근
    ✅ 슬라이딩 윈도우 → 연속 부분 배열
    ✅ bisect 모듈 활용 → 빠른 구현
    """)


if __name__ == "__main__":
    demonstrate_search_formula()