"""
데이터 구조와 알고리즘 4단계: 심화 (Advanced)
Week 1-3 - 그리디 알고리즘 (Greedy Algorithms)

학습 목표:
1. 그리디 알고리즘의 원리와 탐욕적 선택
2. 최적 부분 구조와 탐욕 선택 속성
3. 활동 선택, 허프만 코딩, 최소 신장 트리
4. 그리디 vs DP 비교와 적용 시점
"""

import time
import heapq
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Any, Optional, Set
import random


class GreedyAlgorithmAnalyzer:
    """그리디 알고리즘 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
    
    def greedy_concepts(self):
        """그리디 알고리즘 기본 개념"""
        print("=== 그리디 알고리즘 기본 개념 ===")
        print()
        print("🎯 그리디 알고리즘이란?")
        print("- 매 단계에서 당장 가장 좋아 보이는 선택을 하는 알고리즘")
        print("- 전체적인 최적해를 보장하지 않지만, 특정 조건에서 최적해 도출")
        print("- 빠른 실행 시간과 간단한 구현")
        print("- 근사 알고리즘으로도 활용")
        print()
        
        print("✅ 그리디 알고리즘이 최적해를 보장하는 조건:")
        conditions = [
            ("탐욕적 선택 속성", "매 단계의 지역 최적 선택이 전역 최적해로 이어짐"),
            ("최적 부분 구조", "문제의 최적해가 부분 문제의 최적해를 포함"),
            ("무후효성", "이전 선택이 이후 선택에 영향을 주지 않음")
        ]
        
        for condition, description in conditions:
            print(f"   • {condition:12}: {description}")
        print()
        
        print("🔄 그리디 vs 동적 계획법:")
        comparisons = [
            ("특성", "그리디", "동적 계획법"),
            ("선택 방식", "지역 최적", "전역 최적 고려"),
            ("되돌아가기", "불가능", "가능 (메모이제이션)"),
            ("시간복잡도", "일반적으로 빠름", "상대적으로 느림"),
            ("공간복잡도", "적음", "많음 (테이블 저장)"),
            ("최적해 보장", "조건부", "항상")
        ]
        
        print(f"{'항목':12} | {'그리디':15} | {'DP':15}")
        print("-" * 45)
        
        for comparison in comparisons:
            print(f"{comparison[0]:12} | {comparison[1]:15} | {comparison[2]:15}")
        
        print()
        self.examples_run.append("greedy_concepts")
    
    def activity_selection_problem(self):
        """활동 선택 문제 - 그리디의 대표적 예"""
        print("=== 활동 선택 문제 (Activity Selection) ===")
        print()
        print("📅 문제 정의:")
        print("- n개의 활동과 각각의 시작/종료 시간이 주어짐")
        print("- 시간이 겹치지 않는 최대 개수의 활동 선택")
        print("- 회의실 예약, 작업 스케줄링 등에 응용")
        print()
        
        # 활동 목록 (시작 시간, 종료 시간, 활동명)
        activities = [
            (1, 3, "회의 A"),
            (2, 5, "회의 B"),
            (4, 6, "회의 C"),
            (6, 7, "회의 D"),
            (5, 8, "회의 E"),
            (8, 9, "회의 F"),
            (9, 10, "회의 G"),
            (0, 2, "회의 H")
        ]
        
        print("📋 활동 목록:")
        print(f"{'활동':10} | {'시작':6} | {'종료':6}")
        print("-" * 26)
        
        for start, end, name in activities:
            print(f"{name:10} | {start:6} | {end:6}")
        print()
        
        # 그리디 해결
        selected_activities = self.activity_selection_greedy(activities)
        
        print("🎯 그리디 선택 결과:")
        print("선택된 활동들 (종료 시간 순 정렬):")
        
        total_time = 0
        for start, end, name in selected_activities:
            print(f"   {name}: {start}시 ~ {end}시")
            total_time += (end - start)
        
        print(f"\n📊 결과 요약:")
        print(f"   선택된 활동 수: {len(selected_activities)}개")
        print(f"   총 활용 시간: {total_time}시간")
        print()
        
        # 다른 전략들과 비교
        print("🔄 다른 전략들과 비교:")
        
        # 가장 짧은 활동부터 선택
        shortest_first = self.activity_selection_shortest_first(activities)
        print(f"   가장 짧은 활동 우선: {len(shortest_first)}개")
        
        # 가장 빠른 시작 시간부터 선택
        earliest_start = self.activity_selection_earliest_start(activities)
        print(f"   가장 빠른 시작 시간: {len(earliest_start)}개")
        
        # 가장 적은 충돌부터 선택
        least_conflicts = self.activity_selection_least_conflicts(activities)
        print(f"   가장 적은 충돌 우선: {len(least_conflicts)}개")
        
        print(f"\n💡 그리디 (종료 시간 우선)가 최적해를 보장하는 이유:")
        print("   - 종료가 빠른 활동을 선택하면 남은 시간이 최대화됨")
        print("   - 탐욕적 선택 속성과 최적 부분 구조를 만족")
        
        print()
        self.examples_run.append("activity_selection_problem")
    
    def activity_selection_greedy(self, activities: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
        """그리디 방식: 종료 시간이 빠른 순으로 선택"""
        # 종료 시간 기준으로 정렬
        sorted_activities = sorted(activities, key=lambda x: x[1])
        
        selected = []
        last_end_time = 0
        
        for start, end, name in sorted_activities:
            if start >= last_end_time:  # 이전 활동과 겹치지 않음
                selected.append((start, end, name))
                last_end_time = end
        
        return selected
    
    def activity_selection_shortest_first(self, activities: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
        """가장 짧은 활동부터 선택 (차선책)"""
        # 활동 시간 기준으로 정렬
        sorted_activities = sorted(activities, key=lambda x: x[1] - x[0])
        
        selected = []
        
        for start, end, name in sorted_activities:
            # 기존 선택된 활동들과 겹치지 않는지 확인
            conflict = False
            for sel_start, sel_end, _ in selected:
                if not (end <= sel_start or start >= sel_end):
                    conflict = True
                    break
            
            if not conflict:
                selected.append((start, end, name))
        
        return selected
    
    def activity_selection_earliest_start(self, activities: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
        """가장 빠른 시작 시간부터 선택 (차선책)"""
        # 시작 시간 기준으로 정렬
        sorted_activities = sorted(activities, key=lambda x: x[0])
        
        selected = []
        
        for start, end, name in sorted_activities:
            # 기존 선택된 활동들과 겹치지 않는지 확인
            conflict = False
            for sel_start, sel_end, _ in selected:
                if not (end <= sel_start or start >= sel_end):
                    conflict = True
                    break
            
            if not conflict:
                selected.append((start, end, name))
        
        return selected
    
    def activity_selection_least_conflicts(self, activities: List[Tuple[int, int, str]]) -> List[Tuple[int, int, str]]:
        """가장 적은 충돌을 가진 활동부터 선택 (차선책)"""
        # 각 활동의 충돌 개수 계산
        conflicts = []
        
        for i, (start1, end1, name1) in enumerate(activities):
            conflict_count = 0
            for j, (start2, end2, name2) in enumerate(activities):
                if i != j and not (end1 <= start2 or start1 >= end2):
                    conflict_count += 1
            conflicts.append((conflict_count, start1, end1, name1))
        
        # 충돌이 적은 순으로 정렬
        conflicts.sort()
        
        selected = []
        
        for _, start, end, name in conflicts:
            # 기존 선택된 활동들과 겹치지 않는지 확인
            conflict = False
            for sel_start, sel_end, _ in selected:
                if not (end <= sel_start or start >= sel_end):
                    conflict = True
                    break
            
            if not conflict:
                selected.append((start, end, name))
        
        return selected
    
    def fractional_knapsack(self):
        """분수 배낭 문제 - 그리디로 해결 가능"""
        print("=== 분수 배낭 문제 (Fractional Knapsack) ===")
        print()
        print("🎒 문제 정의:")
        print("- 0/1 배낭과 달리 물건을 쪼갤 수 있음")
        print("- 가치 밀도가 높은 물건부터 탐욕적으로 선택")
        print("- 그리디 알고리즘으로 최적해 보장")
        print()
        
        # 물건들 (무게, 가치, 이름)
        items = [
            (10, 60, "보석"),
            (20, 100, "금괴"),
            (30, 120, "은괴"),
            (15, 90, "시계"),
            (25, 80, "동전")
        ]
        
        capacity = 50
        
        print(f"🎯 배낭 용량: {capacity}kg")
        print("📋 물건 목록:")
        print(f"{'물건':8} | {'무게':6} | {'가치':6} | {'밀도':8}")
        print("-" * 35)
        
        for weight, value, name in items:
            density = value / weight
            print(f"{name:8} | {weight:6} | {value:6} | {density:8.2f}")
        print()
        
        # 그리디 해결
        max_value, selected_items = self.fractional_knapsack_greedy(items, capacity)
        
        print("🎯 그리디 선택 결과:")
        total_weight = 0
        
        for weight, value, name, fraction in selected_items:
            actual_weight = weight * fraction
            actual_value = value * fraction
            total_weight += actual_weight
            
            if fraction == 1.0:
                print(f"   {name}: 전체 선택 (무게 {actual_weight:.1f}kg, 가치 {actual_value:.1f})")
            else:
                print(f"   {name}: {fraction:.1%} 선택 (무게 {actual_weight:.1f}kg, 가치 {actual_value:.1f})")
        
        print(f"\n📊 결과 요약:")
        print(f"   최대 가치: {max_value:.1f}")
        print(f"   총 무게: {total_weight:.1f}kg / {capacity}kg")
        print(f"   무게 활용률: {total_weight/capacity:.1%}")
        
        print()
        print("💡 분수 배낭에서 그리디가 최적인 이유:")
        print("   - 가치 밀도 순으로 선택하면 항상 최적해")
        print("   - 물건을 쪼갤 수 있어서 탐욕적 선택이 유효")
        print("   - 0/1 배낭에서는 그리디가 최적해를 보장하지 않음")
        
        print()
        self.examples_run.append("fractional_knapsack")
    
    def fractional_knapsack_greedy(self, items: List[Tuple[int, int, str]], capacity: int) -> Tuple[float, List[Tuple[int, int, str, float]]]:
        """분수 배낭 그리디 해결"""
        # 가치 밀도 기준으로 내림차순 정렬
        items_with_density = [(weight, value, name, value/weight) for weight, value, name in items]
        items_with_density.sort(key=lambda x: x[3], reverse=True)
        
        selected_items = []
        total_value = 0.0
        remaining_capacity = capacity
        
        for weight, value, name, density in items_with_density:
            if remaining_capacity >= weight:
                # 전체 선택
                selected_items.append((weight, value, name, 1.0))
                total_value += value
                remaining_capacity -= weight
            elif remaining_capacity > 0:
                # 부분 선택
                fraction = remaining_capacity / weight
                selected_items.append((weight, value, name, fraction))
                total_value += value * fraction
                remaining_capacity = 0
                break
        
        return total_value, selected_items
    
    def huffman_coding(self):
        """허프만 코딩 - 그리디로 최적 접두사 코드 생성"""
        print("=== 허프만 코딩 (Huffman Coding) ===")
        print()
        print("📡 문제 정의:")
        print("- 문자의 빈도수를 이용해 최적의 접두사 코드 생성")
        print("- 자주 나오는 문자는 짧은 코드, 드문 문자는 긴 코드")
        print("- 데이터 압축의 기본 원리")
        print("- 그리디 알고리즘으로 최적해 보장")
        print()
        
        # 예시 텍스트
        text = "this is an example of huffman tree"
        
        print(f"📝 예시 텍스트: \"{text}\"")
        
        # 문자 빈도수 계산
        frequency = Counter(text)
        
        print("\n📊 문자 빈도수:")
        for char, freq in sorted(frequency.items()):
            char_display = repr(char) if char == ' ' else char
            print(f"   {char_display}: {freq}회")
        
        # 허프만 코딩 적용
        huffman_tree, codes = self.build_huffman_tree(frequency)
        
        print("\n🌳 허프만 코드:")
        for char, code in sorted(codes.items()):
            char_display = repr(char) if char == ' ' else char
            print(f"   {char_display}: {code}")
        
        # 압축 효과 계산
        original_bits = len(text) * 8  # ASCII 8비트
        compressed_bits = sum(len(codes[char]) * freq for char, freq in frequency.items())
        
        print(f"\n📈 압축 효과:")
        print(f"   원본 크기: {original_bits} bits")
        print(f"   압축 크기: {compressed_bits} bits")
        print(f"   압축률: {(1 - compressed_bits/original_bits)*100:.1f}%")
        
        # 인코딩/디코딩 예시
        encoded = self.huffman_encode(text, codes)
        decoded = self.huffman_decode(encoded, huffman_tree)
        
        print(f"\n🔄 인코딩/디코딩 검증:")
        print(f"   인코딩: {encoded[:50]}..." if len(encoded) > 50 else f"   인코딩: {encoded}")
        print(f"   디코딩: \"{decoded}\"")
        print(f"   일치 여부: {'✓' if text == decoded else '✗'}")
        
        print()
        self.examples_run.append("huffman_coding")
    
    def build_huffman_tree(self, frequency: Dict[str, int]) -> Tuple[Any, Dict[str, str]]:
        """허프만 트리 구축"""
        # 우선순위 큐 (최소 힙) 초기화
        heap = []
        node_counter = 0
        
        # 리프 노드들을 힙에 추가
        for char, freq in frequency.items():
            heapq.heappush(heap, (freq, node_counter, {'char': char, 'left': None, 'right': None}))
            node_counter += 1
        
        # 허프만 트리 구축
        while len(heap) > 1:
            # 빈도수가 가장 작은 두 노드 선택
            freq1, _, node1 = heapq.heappop(heap)
            freq2, _, node2 = heapq.heappop(heap)
            
            # 새로운 내부 노드 생성
            merged_freq = freq1 + freq2
            merged_node = {
                'char': None,
                'left': node1,
                'right': node2
            }
            
            heapq.heappush(heap, (merged_freq, node_counter, merged_node))
            node_counter += 1
        
        # 루트 노드
        root = heap[0][2] if heap else None
        
        # 허프만 코드 생성
        codes = {}
        if root:
            self._generate_codes(root, "", codes)
        
        return root, codes
    
    def _generate_codes(self, node: Dict, code: str, codes: Dict[str, str]):
        """허프만 코드 생성 (재귀)"""
        if node['char'] is not None:  # 리프 노드
            codes[node['char']] = code if code else "0"  # 루트만 있는 경우
        else:
            if node['left']:
                self._generate_codes(node['left'], code + "0", codes)
            if node['right']:
                self._generate_codes(node['right'], code + "1", codes)
    
    def huffman_encode(self, text: str, codes: Dict[str, str]) -> str:
        """허프만 인코딩"""
        return ''.join(codes[char] for char in text)
    
    def huffman_decode(self, encoded: str, root: Dict) -> str:
        """허프만 디코딩"""
        if not root:
            return ""
        
        decoded = []
        current = root
        
        for bit in encoded:
            if bit == '0':
                current = current['left']
            else:
                current = current['right']
            
            if current['char'] is not None:  # 리프 노드 도달
                decoded.append(current['char'])
                current = root
        
        return ''.join(decoded)
    
    def minimum_spanning_tree_prim(self):
        """최소 신장 트리 - Prim 알고리즘"""
        print("=== 최소 신장 트리 - Prim 알고리즘 ===")
        print()
        print("🌳 문제 정의:")
        print("- 가중 그래프에서 모든 정점을 연결하는 최소 비용 트리")
        print("- 네트워크 설계, 도로 건설 등에 활용")
        print("- Prim: 정점 기준 그리디 선택")
        print("- Kruskal: 간선 기준 그리디 선택")
        print()
        
        # 예시 그래프 (정점, 인접 정점과 가중치)
        graph = {
            'A': [('B', 4), ('H', 8)],
            'B': [('A', 4), ('C', 8), ('H', 11)],
            'C': [('B', 8), ('D', 7), ('F', 4), ('I', 2)],
            'D': [('C', 7), ('E', 9), ('F', 14)],
            'E': [('D', 9), ('F', 10)],
            'F': [('C', 4), ('D', 14), ('E', 10), ('G', 2)],
            'G': [('F', 2), ('H', 1), ('I', 6)],
            'H': [('A', 8), ('B', 11), ('G', 1), ('I', 7)],
            'I': [('C', 2), ('G', 6), ('H', 7)]
        }
        
        print("🗺️ 그래프 구조:")
        total_edges = sum(len(neighbors) for neighbors in graph.values()) // 2
        print(f"   정점 수: {len(graph)}")
        print(f"   간선 수: {total_edges}")
        
        print("\n📋 간선 목록:")
        edges_shown = set()
        for vertex, neighbors in graph.items():
            for neighbor, weight in neighbors:
                edge = tuple(sorted([vertex, neighbor]))
                if edge not in edges_shown:
                    print(f"   {edge[0]}-{edge[1]}: {weight}")
                    edges_shown.add(edge)
        
        # Prim 알고리즘 실행
        mst_edges, total_cost = self.prim_algorithm(graph, 'A')
        
        print(f"\n🌳 Prim 알고리즘 결과:")
        print(f"선택된 간선들:")
        
        for u, v, weight in mst_edges:
            print(f"   {u}-{v}: {weight}")
        
        print(f"\n📊 결과 요약:")
        print(f"   MST 간선 수: {len(mst_edges)}")
        print(f"   총 비용: {total_cost}")
        print(f"   연결된 정점 수: {len(mst_edges) + 1}")
        
        print()
        print("💡 Prim 알고리즘의 탐욕적 선택:")
        print("   - 현재 MST에서 가장 가까운 정점을 선택")
        print("   - 사이클을 만들지 않는 최소 비용 간선 선택")
        print("   - Cut property에 의해 최적해 보장")
        
        print()
        self.examples_run.append("minimum_spanning_tree_prim")
    
    def prim_algorithm(self, graph: Dict[str, List[Tuple[str, int]]], start: str) -> Tuple[List[Tuple[str, str, int]], int]:
        """Prim 알고리즘으로 MST 구성"""
        mst_edges = []
        visited = {start}
        total_cost = 0
        
        # 우선순위 큐: (가중치, 시작 정점, 끝 정점)
        priority_queue = []
        
        # 시작 정점의 모든 간선을 큐에 추가
        for neighbor, weight in graph[start]:
            heapq.heappush(priority_queue, (weight, start, neighbor))
        
        while priority_queue and len(visited) < len(graph):
            weight, u, v = heapq.heappop(priority_queue)
            
            if v in visited:
                continue  # 이미 MST에 포함된 정점
            
            # MST에 간선 추가
            mst_edges.append((u, v, weight))
            visited.add(v)
            total_cost += weight
            
            # 새로 추가된 정점의 간선들을 큐에 추가
            for neighbor, edge_weight in graph[v]:
                if neighbor not in visited:
                    heapq.heappush(priority_queue, (edge_weight, v, neighbor))
        
        return mst_edges, total_cost
    
    def job_scheduling_problem(self):
        """작업 스케줄링 문제"""
        print("=== 작업 스케줄링 문제 ===")
        print()
        print("⏰ 문제 정의:")
        print("- 각 작업에 데드라인과 수익이 주어짐")
        print("- 데드라인 내에 완료하면 수익 획득")
        print("- 최대 수익을 얻는 작업 순서 결정")
        print("- 그리디: 수익이 높은 작업부터 선택")
        print()
        
        # 작업 목록 (수익, 데드라인, 작업명)
        jobs = [
            (100, 2, "작업 A"),
            (19, 1, "작업 B"),
            (27, 2, "작업 C"),
            (25, 1, "작업 D"),
            (15, 3, "작업 E")
        ]
        
        print("📋 작업 목록:")
        print(f"{'작업':10} | {'수익':6} | {'데드라인':8}")
        print("-" * 28)
        
        for profit, deadline, name in jobs:
            print(f"{name:10} | {profit:6} | {deadline:8}")
        print()
        
        # 그리디 스케줄링
        scheduled_jobs, total_profit = self.job_scheduling_greedy(jobs)
        
        print("🎯 스케줄링 결과:")
        print("선택된 작업들 (시간순):")
        
        for slot, (profit, deadline, name) in enumerate(scheduled_jobs, 1):
            print(f"   시간 {slot}: {name} (수익: {profit}, 데드라인: {deadline})")
        
        print(f"\n📊 결과 요약:")
        print(f"   완료된 작업 수: {len(scheduled_jobs)}개")
        print(f"   총 수익: {total_profit}")
        print(f"   전체 작업 대비: {len(scheduled_jobs)}/{len(jobs)}")
        
        print()
        print("💡 작업 스케줄링의 탐욕적 전략:")
        print("   - 수익이 높은 작업부터 우선 선택")
        print("   - 데드라인 내에서 가능한 가장 늦은 시점에 배치")
        print("   - Union-Find로 시간 슬롯 관리 최적화 가능")
        
        print()
        self.examples_run.append("job_scheduling_problem")
    
    def job_scheduling_greedy(self, jobs: List[Tuple[int, int, str]]) -> Tuple[List[Tuple[int, int, str]], int]:
        """작업 스케줄링 그리디 해결"""
        # 수익 기준으로 내림차순 정렬
        sorted_jobs = sorted(jobs, key=lambda x: x[0], reverse=True)
        
        # 최대 데드라인 확인
        max_deadline = max(job[1] for job in jobs)
        
        # 시간 슬롯 초기화 (1부터 max_deadline까지)
        schedule = [None] * (max_deadline + 1)
        scheduled_jobs = []
        total_profit = 0
        
        for profit, deadline, name in sorted_jobs:
            # 데드라인부터 거꾸로 확인하여 가능한 가장 늦은 시점에 배치
            for slot in range(deadline, 0, -1):
                if schedule[slot] is None:
                    schedule[slot] = (profit, deadline, name)
                    scheduled_jobs.append((profit, deadline, name))
                    total_profit += profit
                    break
        
        # 시간순으로 정렬
        scheduled_jobs_ordered = []
        for slot in range(1, len(schedule)):
            if schedule[slot] is not None:
                scheduled_jobs_ordered.append(schedule[slot])
        
        return scheduled_jobs_ordered, total_profit
    
    def greedy_vs_dp_comparison(self):
        """그리디 vs DP 상세 비교"""
        print("=== 그리디 vs 동적 계획법 상세 비교 ===")
        print()
        
        # 동전 교환 문제로 비교
        print("🪙 동전 교환 문제로 비교:")
        
        test_cases = [
            ([1, 5, 10, 25], 67, "일반적인 동전"),
            ([1, 3, 4], 6, "그리디 실패 케이스"),
            ([1, 2, 5], 11, "그리디 성공 케이스")
        ]
        
        for coins, amount, description in test_cases:
            print(f"\n📋 {description}:")
            print(f"   동전: {coins}, 금액: {amount}")
            
            # 그리디 결과
            greedy_result = self.coin_change_greedy(coins, amount)
            
            # DP 결과 (정확한 최적해)
            dp_result = self.coin_change_dp(coins, amount)
            
            print(f"   그리디 결과: {greedy_result if greedy_result != -1 else '불가능'}")
            print(f"   DP 결과: {dp_result if dp_result != -1 else '불가능'}")
            
            if greedy_result != -1 and dp_result != -1:
                if greedy_result == dp_result:
                    print(f"   ✅ 그리디가 최적해 달성")
                else:
                    print(f"   ❌ 그리디 실패 (차이: {greedy_result - dp_result})")
        
        print()
        print("🎯 언제 그리디를 사용할까?")
        
        decision_guide = [
            ("사용 가능한 경우", [
                "탐욕적 선택 속성이 증명된 문제",
                "최적 부분 구조를 가진 문제",
                "빠른 근사해가 필요한 경우",
                "활동 선택, MST, 허프만 코딩 등"
            ]),
            
            ("주의해야 할 경우", [
                "0/1 배낭 문제 (분수 배낭은 OK)",
                "최단 경로 (음수 가중치 있는 경우)",
                "동전 교환 (특정 동전 시스템)",
                "전역 최적해가 반드시 필요한 경우"
            ]),
            
            ("대안으로 고려", [
                "동적 계획법 (정확한 최적해)",
                "백트래킹 (모든 가능성 탐색)",
                "분기 한정법 (효율적 탐색)",
                "휴리스틱 알고리즘 (근사해)"
            ])
        ]
        
        for category, items in decision_guide:
            print(f"📌 {category}:")
            for item in items:
                print(f"   • {item}")
            print()
        
        self.examples_run.append("greedy_vs_dp_comparison")
    
    def coin_change_greedy(self, coins: List[int], amount: int) -> int:
        """그리디 동전 교환"""
        sorted_coins = sorted(coins, reverse=True)
        count = 0
        
        for coin in sorted_coins:
            while amount >= coin:
                amount -= coin
                count += 1
        
        return count if amount == 0 else -1
    
    def coin_change_dp(self, coins: List[int], amount: int) -> int:
        """DP 동전 교환 (정확한 해)"""
        if amount == 0:
            return 0
        
        dp = [float('inf')] * (amount + 1)
        dp[0] = 0
        
        for i in range(1, amount + 1):
            for coin in coins:
                if coin <= i:
                    dp[i] = min(dp[i], dp[i - coin] + 1)
        
        return dp[amount] if dp[amount] != float('inf') else -1
    
    def approximation_algorithms(self):
        """근사 알고리즘으로서의 그리디"""
        print("=== 근사 알고리즘으로서의 그리디 ===")
        print()
        print("🎯 근사 알고리즘이란?")
        print("- 최적해를 보장하지는 않지만 합리적인 시간에 좋은 해를 제공")
        print("- NP-hard 문제들에 대한 실용적 접근")
        print("- 근사비(approximation ratio)로 품질 평가")
        print()
        
        # 집합 커버 문제 예시
        print("📚 예시: 집합 커버 문제")
        print("- 전체 원소들을 커버하는 최소 집합 개수 찾기")
        print("- NP-hard 문제이지만 그리디로 ln(n) 근사 가능")
        print()
        
        # 예시 데이터
        universe = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
        sets = {
            'S1': {1, 2, 3, 8},
            'S2': {1, 2, 5, 6},
            'S3': {2, 3, 4, 5, 7},
            'S4': {5, 6, 7},
            'S5': {6, 7, 8, 9, 10},
            'S6': {1, 4, 9, 10}
        }
        
        print(f"전체 원소: {sorted(universe)}")
        print("집합들:")
        for set_name, elements in sets.items():
            print(f"   {set_name}: {sorted(elements)}")
        
        # 그리디 집합 커버
        selected_sets, covered_elements = self.set_cover_greedy(universe, sets)
        
        print(f"\n🎯 그리디 집합 커버 결과:")
        print(f"선택된 집합: {selected_sets}")
        print(f"커버된 원소: {sorted(covered_elements)}")
        print(f"사용된 집합 수: {len(selected_sets)}")
        
        # 최적해와 비교 (브루트 포스)
        optimal_sets = self.set_cover_optimal(universe, sets)
        print(f"최적해: {len(optimal_sets)}개 집합")
        
        approximation_ratio = len(selected_sets) / len(optimal_sets)
        print(f"근사비: {approximation_ratio:.2f}")
        
        print()
        print("💡 그리디 근사 알고리즘의 장점:")
        print("   - 빠른 실행 시간")
        print("   - 구현이 간단")
        print("   - 이론적 성능 보장")
        print("   - 실제로는 평균 성능이 이론적 최악보다 훨씬 좋음")
        
        print()
        self.examples_run.append("approximation_algorithms")
    
    def set_cover_greedy(self, universe: Set[int], sets: Dict[str, Set[int]]) -> Tuple[List[str], Set[int]]:
        """그리디 집합 커버"""
        uncovered = universe.copy()
        selected_sets = []
        
        while uncovered:
            # 가장 많은 미커버 원소를 가진 집합 선택
            best_set = None
            max_new_coverage = 0
            
            for set_name, set_elements in sets.items():
                new_coverage = len(set_elements & uncovered)
                if new_coverage > max_new_coverage:
                    max_new_coverage = new_coverage
                    best_set = set_name
            
            if best_set is None:
                break
            
            selected_sets.append(best_set)
            uncovered -= sets[best_set]
        
        covered_elements = universe - uncovered
        return selected_sets, covered_elements
    
    def set_cover_optimal(self, universe: Set[int], sets: Dict[str, Set[int]]) -> List[str]:
        """최적 집합 커버 (브루트 포스 - 작은 입력용)"""
        from itertools import combinations
        
        set_names = list(sets.keys())
        
        # 1개부터 모든 집합까지 시도
        for size in range(1, len(set_names) + 1):
            for combination in combinations(set_names, size):
                covered = set()
                for set_name in combination:
                    covered.update(sets[set_name])
                
                if covered >= universe:  # 모든 원소를 커버
                    return list(combination)
        
        return list(set_names)  # 최악의 경우 모든 집합 선택
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🎯 데이터 구조와 알고리즘 4단계: 심화 - 그리디 알고리즘")
        print("=" * 65)
        
        self.greedy_concepts()
        self.activity_selection_problem()
        self.fractional_knapsack()
        self.huffman_coding()
        self.minimum_spanning_tree_prim()
        self.job_scheduling_problem()
        self.greedy_vs_dp_comparison()
        self.approximation_algorithms()
        
        print("=" * 65)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 그리디 알고리즘 학습을 완료했습니다!")
        print()
        print("🎯 학습 요약:")
        print("- 그리디: 매 단계 지역 최적 선택으로 전역 최적해 추구")
        print("- 조건: 탐욕적 선택 속성 + 최적 부분 구조")
        print("- 장점: 빠른 실행시간, 간단한 구현")
        print("- 응용: 활동선택, MST, 허프만코딩, 근사알고리즘")
        print()
        print("🚀 다음 학습 내용:")
        print("- 백트래킹과 분할 정복")
        print("- 최단 경로 알고리즘")


if __name__ == "__main__":
    # 메인 실행부
    analyzer = GreedyAlgorithmAnalyzer()
    analyzer.run_all_examples()
    
    print("\n🎯 실습 과제:")
    print("1. Kruskal 알고리즘으로 MST 구현")
    print("2. 가스 주유소 문제 (Gas Station) 해결")
    print("3. 회의실 배정 문제의 다양한 변형")
    print("4. 그리디 근사 알고리즘들 (TSP, Vertex Cover) 구현")