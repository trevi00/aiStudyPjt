"""
코딩테스트 공식집 - 7. 그리디 적용 조건 공식
Greedy Algorithm Application Formula for Coding Tests
"""

import heapq
from typing import List, Tuple, Optional
from collections import Counter


class GreedyFormula:
    """그리디 알고리즘 적용 조건 공식"""
    
    @staticmethod
    def check_greedy_conditions(problem_description: str) -> dict:
        """그리디 적용 가능성 검사"""
        greedy_signals = {
            "가장 큰": "최대값 우선 선택",
            "가장 작은": "최소값 우선 선택", 
            "정렬": "정렬 후 순서대로",
            "활동 선택": "종료 시간 기준 정렬",
            "거스름돈": "큰 단위부터",
            "회의실": "끝나는 시간 기준",
            "최소 개수": "큰 것부터 선택",
            "최대 개수": "작은 것부터 선택"
        }
        
        detected = []
        for signal, strategy in greedy_signals.items():
            if signal in problem_description:
                detected.append(strategy)
        
        return {
            "applicable": len(detected) > 0,
            "strategies": detected,
            "verification_needed": "탐욕 선택 속성과 최적 부분 구조 확인 필요"
        }
    
    @staticmethod
    def greedy_properties() -> dict:
        """그리디 알고리즘의 두 가지 속성"""
        return {
            "탐욕 선택 속성": {
                "정의": "각 단계에서 최선의 선택이 전체 최적해로 이어짐",
                "확인법": "현재 최선 선택 + 나머지 부분문제 최적해 = 전체 최적해"
            },
            "최적 부분 구조": {
                "정의": "전체 문제의 최적해가 부분문제의 최적해를 포함",
                "확인법": "부분문제들을 최적으로 해결하면 전체도 최적"
            }
        }


class ClassicGreedyProblems:
    """고전적인 그리디 문제들"""
    
    @staticmethod
    def activity_selection():
        """활동 선택 문제"""
        print("\n📅 활동 선택 문제")
        print("-" * 40)
        
        def select_activities(start: List[int], finish: List[int]) -> List[int]:
            """끝나는 시간 기준으로 정렬 후 선택"""
            activities = list(zip(range(len(start)), start, finish))
            # 끝나는 시간 기준 정렬
            activities.sort(key=lambda x: x[2])
            
            selected = []
            last_finish_time = 0
            
            for idx, s, f in activities:
                if s >= last_finish_time:  # 겹치지 않으면 선택
                    selected.append(idx)
                    last_finish_time = f
            
            return selected
        
        start = [1, 3, 0, 5, 8, 5]
        finish = [2, 4, 6, 7, 9, 9]
        
        selected = select_activities(start, finish)
        print(f"활동: start={start}, finish={finish}")
        print(f"선택된 활동: {selected}")
        print(f"최대 활동 수: {len(selected)}")
        
        # 선택된 활동들 출력
        for i in selected:
            print(f"  활동 {i}: [{start[i]}, {finish[i]})")
        
        return selected
    
    @staticmethod
    def fractional_knapsack():
        """분할 가능 배낭 문제"""
        print("\n💰 분할 가능 배낭 문제")
        print("-" * 40)
        
        def fractional_knapsack(weights: List[int], values: List[int], capacity: int) -> float:
            """가치/무게 비율이 높은 것부터 선택"""
            items = []
            for i in range(len(weights)):
                items.append((values[i] / weights[i], weights[i], values[i], i))
            
            # 가치/무게 비율 기준 내림차순 정렬
            items.sort(reverse=True)
            
            total_value = 0
            remaining_capacity = capacity
            selected = []
            
            for ratio, weight, value, idx in items:
                if weight <= remaining_capacity:
                    # 전체 선택
                    total_value += value
                    remaining_capacity -= weight
                    selected.append((idx, 1.0))  # 100% 선택
                else:
                    # 부분 선택
                    fraction = remaining_capacity / weight
                    total_value += value * fraction
                    selected.append((idx, fraction))
                    break
            
            print(f"물건들: 무게={weights}, 가치={values}")
            print(f"배낭 용량: {capacity}")
            print(f"선택 결과:")
            for idx, fraction in selected:
                print(f"  물건 {idx}: {fraction:.2%} 선택")
            print(f"총 가치: {total_value:.2f}")
            
            return total_value
        
        weights = [10, 20, 30]
        values = [60, 100, 120]
        capacity = 50
        
        result = fractional_knapsack(weights, values, capacity)
        return result
    
    @staticmethod
    def coin_change_greedy():
        """그리디 거스름돈 문제"""
        print("\n🪙 그리디 거스름돈 문제")
        print("-" * 40)
        
        def coin_change(coins: List[int], amount: int) -> List[int]:
            """큰 단위부터 사용 (단, 화폐 단위가 배수 관계일 때만 최적)"""
            coins.sort(reverse=True)  # 큰 단위부터
            result = []
            
            for coin in coins:
                count = amount // coin
                if count > 0:
                    result.extend([coin] * count)
                    amount %= coin
            
            return result if amount == 0 else []
        
        # 한국 화폐 (배수 관계) - 그리디 최적
        korean_coins = [500, 100, 50, 10, 5, 1]
        amount1 = 1260
        result1 = coin_change(korean_coins, amount1)
        
        print(f"한국 화폐 {korean_coins}")
        print(f"거스름돈: {amount1}")
        print(f"사용 동전: {result1}")
        print(f"동전 개수: {len(result1)}")
        
        # 일반적인 경우 (배수 관계 아님) - 그리디가 최적이 아닐 수 있음
        general_coins = [4, 3, 1]
        amount2 = 6
        result2 = coin_change(general_coins, amount2)
        
        print(f"\n일반 화폐 {general_coins}")
        print(f"거스름돈: {amount2}")
        print(f"그리디 결과: {result2} (개수: {len(result2)})")
        print(f"최적해: [3, 3] (개수: 2)")
        print("→ 그리디가 항상 최적은 아님!")
        
        return result1


class GreedyOptimizationProblems:
    """최적화 그리디 문제들"""
    
    @staticmethod
    def huffman_coding():
        """허프만 코딩"""
        print("\n📡 허프만 코딩")
        print("-" * 40)
        
        class Node:
            def __init__(self, char, freq):
                self.char = char
                self.freq = freq
                self.left = None
                self.right = None
            
            def __lt__(self, other):
                return self.freq < other.freq
        
        def build_huffman_tree(frequencies: dict) -> Node:
            """빈도가 낮은 것부터 결합"""
            heap = [Node(char, freq) for char, freq in frequencies.items()]
            heapq.heapify(heap)
            
            while len(heap) > 1:
                left = heapq.heappop(heap)
                right = heapq.heappop(heap)
                
                merged = Node(None, left.freq + right.freq)
                merged.left = left
                merged.right = right
                
                heapq.heappush(heap, merged)
            
            return heap[0]
        
        def get_codes(root: Node) -> dict:
            """허프만 코드 생성"""
            if not root:
                return {}
            
            codes = {}
            
            def dfs(node, code):
                if node.char is not None:  # 리프 노드
                    codes[node.char] = code or "0"
                    return
                
                if node.left:
                    dfs(node.left, code + "0")
                if node.right:
                    dfs(node.right, code + "1")
            
            dfs(root, "")
            return codes
        
        # 문자 빈도
        frequencies = {'A': 5, 'B': 9, 'C': 12, 'D': 13, 'E': 16, 'F': 45}
        
        root = build_huffman_tree(frequencies)
        codes = get_codes(root)
        
        print(f"문자 빈도: {frequencies}")
        print("허프만 코드:")
        for char, code in sorted(codes.items()):
            print(f"  {char}: {code}")
        
        # 압축 효율 계산
        total_freq = sum(frequencies.values())
        original_bits = total_freq * 3  # 고정 길이 (log₂6 ≈ 3)
        compressed_bits = sum(frequencies[char] * len(codes[char]) for char in codes)
        
        print(f"\n원본 크기: {original_bits} bits")
        print(f"압축 크기: {compressed_bits} bits")
        print(f"압축률: {(1 - compressed_bits/original_bits)*100:.1f}%")
        
        return codes
    
    @staticmethod
    def job_scheduling():
        """작업 스케줄링"""
        print("\n⏰ 작업 스케줄링")
        print("-" * 40)
        
        def shortest_job_first(jobs: List[Tuple[str, int]]) -> List[str]:
            """최단 작업 우선 (SJF) - 평균 대기시간 최소화"""
            # 작업 시간 기준 정렬
            sorted_jobs = sorted(jobs, key=lambda x: x[1])
            
            schedule = []
            current_time = 0
            total_waiting = 0
            
            for name, duration in sorted_jobs:
                schedule.append((name, current_time, current_time + duration))
                total_waiting += current_time
                current_time += duration
            
            average_waiting = total_waiting / len(jobs)
            
            print("작업들:", jobs)
            print("SJF 스케줄:")
            for name, start, end in schedule:
                print(f"  {name}: {start} ~ {end}")
            print(f"평균 대기시간: {average_waiting:.2f}")
            
            return [item[0] for item in schedule]
        
        def job_with_deadline(jobs: List[Tuple[str, int, int]]) -> List[str]:
            """데드라인이 있는 작업 스케줄링 - 이익 최대화"""
            # 이익 기준 내림차순 정렬
            sorted_jobs = sorted(jobs, key=lambda x: x[2], reverse=True)
            
            # 최대 데드라인 찾기
            max_deadline = max(job[1] for job in jobs)
            schedule = [None] * max_deadline
            selected = []
            total_profit = 0
            
            for name, deadline, profit in sorted_jobs:
                # 데드라인 전에 빈 슬롯 찾기
                for slot in range(min(deadline, max_deadline) - 1, -1, -1):
                    if schedule[slot] is None:
                        schedule[slot] = name
                        selected.append((name, slot + 1, profit))
                        total_profit += profit
                        break
            
            print(f"\\n데드라인 작업들: {jobs}")
            print("선택된 작업들:")
            for name, slot, profit in selected:
                print(f"  {name}: 시간슬롯 {slot}, 이익 {profit}")
            print(f"총 이익: {total_profit}")
            
            return [item[0] for item in selected]
        
        # SJF 예제
        sjf_jobs = [("A", 6), ("B", 8), ("C", 7), ("D", 3)]
        sjf_result = shortest_job_first(sjf_jobs)
        
        # 데드라인 작업 예제 (이름, 데드라인, 이익)
        deadline_jobs = [("J1", 2, 100), ("J2", 1, 19), ("J3", 2, 27), ("J4", 1, 25), ("J5", 3, 15)]
        deadline_result = job_with_deadline(deadline_jobs)
        
        return sjf_result, deadline_result
    
    @staticmethod
    def minimum_spanning_tree_greedy():
        """최소 신장 트리 (크루스칼)"""
        print("\n🌳 최소 신장 트리 (크루스칼)")
        print("-" * 40)
        
        class UnionFind:
            def __init__(self, n):
                self.parent = list(range(n))
                self.rank = [0] * n
            
            def find(self, x):
                if self.parent[x] != x:
                    self.parent[x] = self.find(self.parent[x])
                return self.parent[x]
            
            def union(self, x, y):
                px, py = self.find(x), self.find(y)
                if px == py:
                    return False
                
                if self.rank[px] < self.rank[py]:
                    px, py = py, px
                
                self.parent[py] = px
                if self.rank[px] == self.rank[py]:
                    self.rank[px] += 1
                
                return True
        
        def kruskal(n: int, edges: List[Tuple[int, int, int]]) -> Tuple[int, List[Tuple[int, int, int]]]:
            """가중치가 작은 간선부터 선택"""
            # 간선을 가중치 기준 정렬
            edges.sort(key=lambda x: x[2])
            
            uf = UnionFind(n)
            mst_edges = []
            mst_weight = 0
            
            for u, v, w in edges:
                if uf.union(u, v):  # 사이클이 생기지 않으면
                    mst_edges.append((u, v, w))
                    mst_weight += w
                    
                    if len(mst_edges) == n - 1:  # MST 완성
                        break
            
            return mst_weight, mst_edges
        
        # 그래프 (정점, 정점, 가중치)
        edges = [
            (0, 1, 4), (0, 2, 3), (1, 2, 1), (1, 3, 2),
            (2, 3, 5), (3, 4, 1), (2, 4, 6)
        ]
        n = 5
        
        mst_weight, mst_edges = kruskal(n, edges)
        
        print(f"그래프 간선들: {edges}")
        print(f"MST 간선들: {mst_edges}")
        print(f"MST 총 가중치: {mst_weight}")
        
        return mst_edges


class GreedyVerification:
    """그리디 해법 검증"""
    
    @staticmethod
    def verify_greedy_choice():
        """탐욕 선택 속성 검증 예제"""
        print("\n✅ 탐욕 선택 속성 검증")
        print("-" * 40)
        
        # 활동 선택 문제 검증
        print("활동 선택 문제:")
        print("1. 끝나는 시간이 가장 빠른 활동을 선택")
        print("2. 이 선택이 나머지 부분문제의 최적해와 결합하여 전체 최적해를 만든다")
        print("3. 증명: 최적해에서 다른 활동을 선택했다면, 그것을 가장 빠른 활동으로 교체해도")
        print("   해의 품질이 나빠지지 않는다 (같은 개수 또는 더 많은 활동 선택 가능)")
        
        print("\n거스름돈 문제 (배수 관계):")
        print("1. 가장 큰 단위의 동전을 최대한 사용")
        print("2. 이 선택이 항상 최적인 이유: 큰 단위가 작은 단위들의 배수이므로")
        print("   큰 단위를 사용하지 않으면 더 많은 동전이 필요하다")
        
        return True
    
    @staticmethod
    def counter_example():
        """그리디가 실패하는 반례"""
        print("\n❌ 그리디 실패 반례")
        print("-" * 40)
        
        # 0-1 배낭 문제
        print("0-1 배낭 문제 반례:")
        weights = [10, 20, 30]
        values = [60, 100, 120]
        capacity = 50
        
        print(f"물건들: 무게={weights}, 가치={values}")
        print(f"배낭 용량: {capacity}")
        
        # 그리디 (가치/무게 비율 기준)
        ratios = [v/w for v, w in zip(values, weights)]
        print(f"가치/무게 비율: {ratios}")
        print("그리디 선택: 물건 0 (비율 6.0) → 가치 60")
        print("최적 선택: 물건 1, 2 → 가치 220")
        print("→ 0-1 배낭에서는 그리디가 최적이 아님!")
        
        # 동전 문제 (배수 관계 아님)
        print("\n동전 문제 반례:")
        coins = [4, 3, 1]
        amount = 6
        print(f"동전: {coins}, 거스름돈: {amount}")
        print("그리디: 4 + 1 + 1 = 3개")
        print("최적: 3 + 3 = 2개")
        print("→ 배수 관계가 아니면 그리디가 최적이 아님!")
        
        return True


def demonstrate_greedy_formula():
    """그리디 공식 시연"""
    
    print("=" * 80)
    print("코딩테스트 그리디 적용 조건 공식")
    print("=" * 80)
    
    formula = GreedyFormula()
    
    # 1. 그리디 적용 조건
    print("\n1. 그리디 적용 조건 검사")
    print("-" * 60)
    
    test_problems = [
        "가장 큰 수부터 선택하여 최소 개수로 만들기",
        "회의실을 가장 많이 사용하는 방법",
        "거스름돈을 최소 개수의 동전으로 만들기",
        "최단 경로를 찾는 문제"
    ]
    
    for problem in test_problems:
        result = formula.check_greedy_conditions(problem)
        print(f"\n문제: {problem}")
        print(f"  적용 가능: {result['applicable']}")
        print(f"  전략: {result['strategies']}")
        print(f"  주의: {result['verification_needed']}")
    
    # 2. 그리디 속성
    print("\n2. 그리디 알고리즘의 두 가지 속성")
    print("-" * 60)
    
    properties = formula.greedy_properties()
    for prop, info in properties.items():
        print(f"\n{prop}:")
        print(f"  정의: {info['정의']}")
        print(f"  확인법: {info['확인법']}")
    
    # 3. 고전적 그리디 문제
    print("\n3. 고전적 그리디 문제")
    print("-" * 60)
    
    classic = ClassicGreedyProblems()
    classic.activity_selection()
    classic.fractional_knapsack()
    classic.coin_change_greedy()
    
    # 4. 최적화 그리디 문제
    print("\n4. 고급 그리디 문제")
    print("-" * 60)
    
    optimization = GreedyOptimizationProblems()
    optimization.huffman_coding()
    optimization.job_scheduling()
    optimization.minimum_spanning_tree_greedy()
    
    # 5. 그리디 검증
    print("\n5. 그리디 해법 검증")
    print("-" * 60)
    
    verification = GreedyVerification()
    verification.verify_greedy_choice()
    verification.counter_example()
    
    # 6. 실전 팁
    print("\n6. 그리디 알고리즘 실전 팁")
    print("-" * 60)
    print("""
    ✅ "가장 큰/작은", "정렬" 키워드 → 그리디 고려
    ✅ 탐욕 선택 속성과 최적 부분 구조 확인 필수
    ✅ 반례 검증: 그리디가 최적이 아닌 경우 찾기
    ✅ 정렬 기준을 잘못 정하면 실패할 수 있음
    ✅ 증명 없이는 그리디 사용하지 말 것
    ✅ DP와 혼동하지 않기: 그리디는 이전 선택 무시
    ✅ 활동선택, MST, 허프만코딩은 그리디 확실
    """)


if __name__ == "__main__":
    demonstrate_greedy_formula()