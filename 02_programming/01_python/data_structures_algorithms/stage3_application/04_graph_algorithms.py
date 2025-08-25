"""
데이터 구조와 알고리즘 3단계: 응용 (Application)
Week 1-3 - 그래프 기초와 탐색 알고리즘

학습 목표:
1. 그래프의 기본 개념과 표현 방법
2. 깊이 우선 탐색(DFS)과 너비 우선 탐색(BFS)
3. 그래프 탐색의 응용 (경로 찾기, 연결성 확인)
4. 실제 문제에서의 그래프 활용
"""

import time
from collections import deque, defaultdict
from typing import List, Dict, Set, Optional, Tuple, Any
import random


class Graph:
    """그래프 기본 클래스 (인접 리스트 표현)"""
    
    def __init__(self, directed: bool = False):
        self.directed = directed
        self.vertices: Set[Any] = set()
        self.adj_list: Dict[Any, List[Any]] = defaultdict(list)
        self.edge_count = 0
    
    def add_vertex(self, vertex: Any) -> None:
        """정점 추가"""
        self.vertices.add(vertex)
        if vertex not in self.adj_list:
            self.adj_list[vertex] = []
    
    def add_edge(self, u: Any, v: Any) -> None:
        """간선 추가"""
        self.add_vertex(u)
        self.add_vertex(v)
        
        self.adj_list[u].append(v)
        self.edge_count += 1
        
        if not self.directed:
            self.adj_list[v].append(u)
    
    def remove_edge(self, u: Any, v: Any) -> bool:
        """간선 제거"""
        try:
            self.adj_list[u].remove(v)
            self.edge_count -= 1
            
            if not self.directed:
                self.adj_list[v].remove(u)
            
            return True
        except ValueError:
            return False
    
    def get_neighbors(self, vertex: Any) -> List[Any]:
        """인접 정점들 반환"""
        return self.adj_list.get(vertex, [])
    
    def has_edge(self, u: Any, v: Any) -> bool:
        """간선 존재 여부 확인"""
        return v in self.adj_list.get(u, [])
    
    def vertex_count(self) -> int:
        """정점 수 반환"""
        return len(self.vertices)
    
    def edge_count_total(self) -> int:
        """간선 수 반환"""
        if self.directed:
            return self.edge_count
        else:
            return self.edge_count // 2  # 무방향 그래프는 중복 카운트 제거
    
    def get_vertices(self) -> List[Any]:
        """모든 정점 반환"""
        return list(self.vertices)
    
    def display(self) -> None:
        """그래프 출력"""
        print(f"그래프 ({'방향' if self.directed else '무방향'}):")
        print(f"정점 수: {self.vertex_count()}, 간선 수: {self.edge_count_total()}")
        
        for vertex in sorted(self.vertices):
            neighbors = sorted(self.get_neighbors(vertex))
            arrow = " → " if self.directed else " ↔ "
            print(f"  {vertex}:{arrow}{neighbors}")


class WeightedGraph(Graph):
    """가중 그래프 클래스"""
    
    def __init__(self, directed: bool = False):
        super().__init__(directed)
        self.weights: Dict[Tuple[Any, Any], float] = {}
    
    def add_edge(self, u: Any, v: Any, weight: float = 1.0) -> None:
        """가중 간선 추가"""
        super().add_edge(u, v)
        self.weights[(u, v)] = weight
        
        if not self.directed:
            self.weights[(v, u)] = weight
    
    def get_weight(self, u: Any, v: Any) -> Optional[float]:
        """간선 가중치 반환"""
        return self.weights.get((u, v))
    
    def display(self) -> None:
        """가중 그래프 출력"""
        print(f"가중 그래프 ({'방향' if self.directed else '무방향'}):")
        print(f"정점 수: {self.vertex_count()}, 간선 수: {self.edge_count_total()}")
        
        for vertex in sorted(self.vertices):
            neighbors = []
            for neighbor in sorted(self.get_neighbors(vertex)):
                weight = self.get_weight(vertex, neighbor)
                neighbors.append(f"{neighbor}({weight})")
            
            arrow = " → " if self.directed else " ↔ "
            print(f"  {vertex}:{arrow}{neighbors}")


class GraphAlgorithmAnalyzer:
    """그래프 알고리즘 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
    
    def graph_concepts(self):
        """그래프 기본 개념"""
        print("=== 그래프 기본 개념 ===")
        print()
        print("📊 그래프란?")
        print("- 정점(Vertex)과 간선(Edge)으로 구성된 자료구조")
        print("- G = (V, E): V는 정점 집합, E는 간선 집합")
        print("- 관계나 연결을 표현하는 데 사용")
        print("- 비선형 자료구조의 대표적 예")
        print()
        
        print("🔢 그래프 종류:")
        graph_types = [
            ("방향성", [
                ("방향 그래프", "간선에 방향이 있음"),
                ("무방향 그래프", "간선에 방향이 없음")
            ]),
            
            ("가중치", [
                ("가중 그래프", "간선에 가중치(비용)가 있음"),
                ("비가중 그래프", "모든 간선의 가중치가 동일")
            ]),
            
            ("연결성", [
                ("연결 그래프", "모든 정점이 연결됨"),
                ("비연결 그래프", "일부 정점이 분리됨")
            ]),
            
            ("특수 형태", [
                ("완전 그래프", "모든 정점 쌍이 연결"),
                ("이분 그래프", "정점을 두 집합으로 분할 가능"),
                ("순환 그래프", "사이클이 존재"),
                ("DAG", "방향 비순환 그래프")
            ])
        ]
        
        for category, types in graph_types:
            print(f"📌 {category}:")
            for type_name, description in types:
                print(f"   • {type_name:12}: {description}")
            print()
        
        print("💾 그래프 표현 방법:")
        representations = [
            ("인접 행렬", "2차원 배열, 공간 O(V²), 간선 확인 O(1)"),
            ("인접 리스트", "연결 리스트, 공간 O(V+E), 간선 확인 O(degree)"),
            ("간선 리스트", "간선들의 배열, 공간 O(E), 간선 확인 O(E)")
        ]
        
        for rep_name, description in representations:
            print(f"   • {rep_name:8}: {description}")
        
        print()
        self.examples_run.append("graph_concepts")
    
    def graph_representation_demo(self):
        """그래프 표현 방법 시연"""
        print("=== 그래프 표현 방법 시연 ===")
        print()
        
        # 예시 그래프 생성
        graph = Graph(directed=False)
        edges = [('A', 'B'), ('A', 'C'), ('B', 'D'), ('C', 'D'), ('C', 'E'), ('D', 'E')]
        
        for u, v in edges:
            graph.add_edge(u, v)
        
        print("🔄 예시 그래프:")
        graph.display()
        print()
        
        # 1. 인접 리스트 (이미 구현됨)
        print("1️⃣ 인접 리스트 표현:")
        for vertex in sorted(graph.vertices):
            neighbors = sorted(graph.get_neighbors(vertex))
            print(f"   {vertex}: {neighbors}")
        print()
        
        # 2. 인접 행렬 표현
        print("2️⃣ 인접 행렬 표현:")
        vertices = sorted(list(graph.vertices))
        matrix = self.create_adjacency_matrix(graph, vertices)
        
        print("     ", end="")
        for v in vertices:
            print(f"{v:3}", end="")
        print()
        
        for i, u in enumerate(vertices):
            print(f"  {u}: ", end="")
            for j in range(len(vertices)):
                print(f"{matrix[i][j]:3}", end="")
            print()
        print()
        
        # 3. 간선 리스트 표현
        print("3️⃣ 간선 리스트 표현:")
        edge_list = []
        for u in graph.vertices:
            for v in graph.get_neighbors(u):
                if u < v:  # 무방향 그래프에서 중복 제거
                    edge_list.append((u, v))
        
        edge_list.sort()
        for i, (u, v) in enumerate(edge_list):
            print(f"   간선 {i}: ({u}, {v})")
        print()
        
        # 메모리 사용량 분석
        print("💾 메모리 사용량 비교:")
        v_count = graph.vertex_count()
        e_count = len(edge_list)
        
        adj_list_space = v_count + 2 * e_count  # 각 간선이 두 번 저장됨
        adj_matrix_space = v_count * v_count
        edge_list_space = 2 * e_count
        
        print(f"   인접 리스트: O(V + E) = {v_count} + {2*e_count} = {adj_list_space}")
        print(f"   인접 행렬:   O(V²)    = {v_count}² = {adj_matrix_space}")
        print(f"   간선 리스트: O(E)     = 2 × {e_count} = {edge_list_space}")
        
        print()
        self.examples_run.append("graph_representation_demo")
    
    def create_adjacency_matrix(self, graph: Graph, vertices: List[Any]) -> List[List[int]]:
        """인접 행렬 생성"""
        n = len(vertices)
        matrix = [[0] * n for _ in range(n)]
        
        vertex_to_index = {v: i for i, v in enumerate(vertices)}
        
        for u in vertices:
            for v in graph.get_neighbors(u):
                i, j = vertex_to_index[u], vertex_to_index[v]
                matrix[i][j] = 1
        
        return matrix
    
    def dfs_concepts_and_demo(self):
        """깊이 우선 탐색 (DFS) 개념과 구현"""
        print("=== 깊이 우선 탐색 (DFS) ===")
        print()
        print("🏊 DFS의 특징:")
        print("- 한 방향으로 최대한 깊이 탐색")
        print("- 더 이상 갈 곳이 없으면 백트래킹")
        print("- 스택 또는 재귀로 구현")
        print("- 시간복잡도: O(V + E)")
        print("- 공간복잡도: O(V) - 재귀 스택 또는 방문 배열")
        print()
        
        # 예시 그래프로 DFS 시연
        graph = Graph(directed=False)
        edges = [('A', 'B'), ('A', 'C'), ('B', 'D'), ('B', 'E'), 
                ('C', 'F'), ('E', 'G'), ('F', 'G')]
        
        for u, v in edges:
            graph.add_edge(u, v)
        
        print("🔄 DFS 시연용 그래프:")
        graph.display()
        print()
        
        # 재귀적 DFS
        print("1️⃣ 재귀적 DFS:")
        visited_recursive = set()
        path_recursive = []
        self.dfs_recursive(graph, 'A', visited_recursive, path_recursive)
        print(f"   방문 순서: {path_recursive}")
        print()
        
        # 반복적 DFS (스택 사용)
        print("2️⃣ 반복적 DFS (스택 사용):")
        path_iterative = self.dfs_iterative(graph, 'A')
        print(f"   방문 순서: {path_iterative}")
        print()
        
        print("📚 DFS의 응용:")
        applications = [
            "경로 찾기 (미로 탐색)",
            "연결 요소 찾기",
            "위상 정렬",
            "사이클 검출",
            "강연결 요소 찾기"
        ]
        
        for i, app in enumerate(applications, 1):
            print(f"   {i}. {app}")
        
        print()
        self.examples_run.append("dfs_concepts_and_demo")
    
    def dfs_recursive(self, graph: Graph, start: Any, visited: Set[Any], path: List[Any]) -> None:
        """재귀적 DFS 구현"""
        visited.add(start)
        path.append(start)
        print(f"      방문: {start}")
        
        for neighbor in sorted(graph.get_neighbors(start)):  # 정렬로 일관된 결과
            if neighbor not in visited:
                self.dfs_recursive(graph, neighbor, visited, path)
    
    def dfs_iterative(self, graph: Graph, start: Any) -> List[Any]:
        """반복적 DFS 구현"""
        visited = set()
        stack = [start]
        path = []
        
        while stack:
            current = stack.pop()
            
            if current not in visited:
                visited.add(current)
                path.append(current)
                print(f"      방문: {current}")
                
                # 이웃들을 역순으로 스택에 추가 (정렬된 순서로 방문하기 위해)
                neighbors = sorted(graph.get_neighbors(current), reverse=True)
                for neighbor in neighbors:
                    if neighbor not in visited:
                        stack.append(neighbor)
        
        return path
    
    def bfs_concepts_and_demo(self):
        """너비 우선 탐색 (BFS) 개념과 구현"""
        print("=== 너비 우선 탐색 (BFS) ===")
        print()
        print("🌊 BFS의 특징:")
        print("- 시작점에서 가까운 정점부터 탐색")
        print("- 같은 거리의 정점들을 동시에 탐색")
        print("- 큐를 사용하여 구현")
        print("- 최단 경로 보장 (비가중 그래프)")
        print("- 시간복잡도: O(V + E)")
        print("- 공간복잡도: O(V) - 큐와 방문 배열")
        print()
        
        # 같은 그래프로 BFS 시연
        graph = Graph(directed=False)
        edges = [('A', 'B'), ('A', 'C'), ('B', 'D'), ('B', 'E'), 
                ('C', 'F'), ('E', 'G'), ('F', 'G')]
        
        for u, v in edges:
            graph.add_edge(u, v)
        
        print("🔄 BFS 시연용 그래프:")
        graph.display()
        print()
        
        # BFS 구현
        print("🔄 BFS 실행:")
        path, distances = self.bfs_with_distance(graph, 'A')
        print(f"   방문 순서: {path}")
        print(f"   각 정점까지의 거리:")
        for vertex, distance in sorted(distances.items()):
            print(f"      {vertex}: {distance}")
        print()
        
        print("📚 BFS의 응용:")
        applications = [
            "최단 경로 찾기 (비가중 그래프)",
            "레벨 순서 탐색",
            "연결 요소 찾기",
            "이분 그래프 검사",
            "소셜 네트워크 분석 (친구 추천)"
        ]
        
        for i, app in enumerate(applications, 1):
            print(f"   {i}. {app}")
        
        print()
        self.examples_run.append("bfs_concepts_and_demo")
    
    def bfs_with_distance(self, graph: Graph, start: Any) -> Tuple[List[Any], Dict[Any, int]]:
        """거리 정보를 포함한 BFS"""
        visited = set()
        queue = deque([(start, 0)])  # (정점, 거리)
        path = []
        distances = {}
        
        while queue:
            current, distance = queue.popleft()
            
            if current not in visited:
                visited.add(current)
                path.append(current)
                distances[current] = distance
                print(f"      방문: {current} (거리: {distance})")
                
                # 이웃들을 큐에 추가
                neighbors = sorted(graph.get_neighbors(current))
                for neighbor in neighbors:
                    if neighbor not in visited:
                        queue.append((neighbor, distance + 1))
        
        return path, distances
    
    def dfs_vs_bfs_comparison(self):
        """DFS vs BFS 비교"""
        print("=== DFS vs BFS 상세 비교 ===")
        print()
        
        # 비교 테이블
        comparisons = [
            ("특성", "DFS", "BFS"),
            ("탐색 방식", "깊이 우선", "너비 우선"),
            ("자료구조", "스택 (재귀)", "큐"),
            ("메모리 사용", "O(h) - 높이", "O(w) - 너비"),
            ("최단 경로", "보장 안함", "보장 (비가중)"),
            ("완전성", "무한 그래프에서 불완전", "완전"),
            ("시간복잡도", "O(V + E)", "O(V + E)"),
            ("구현 난이도", "쉬움 (재귀)", "보통")
        ]
        
        print(f"{'항목':15} | {'DFS':20} | {'BFS':20}")
        print("-" * 60)
        
        for comparison in comparisons:
            print(f"{comparison[0]:15} | {comparison[1]:20} | {comparison[2]:20}")
        
        print()
        
        # 실제 성능 비교
        print("⚡ 성능 비교 (다양한 그래프 구조):")
        
        graph_types = [
            ("선형 그래프", self.create_linear_graph(100)),
            ("완전 그래프", self.create_complete_graph(20)),
            ("트리 구조", self.create_tree_graph(100))
        ]
        
        for graph_name, test_graph in graph_types:
            print(f"\n📊 {graph_name}:")
            
            # DFS 성능
            start_time = time.time()
            visited_dfs = set()
            path_dfs = []
            if test_graph.vertices:
                start_vertex = list(test_graph.vertices)[0]
                self.dfs_recursive(test_graph, start_vertex, visited_dfs, path_dfs)
            dfs_time = time.time() - start_time
            
            # BFS 성능
            start_time = time.time()
            if test_graph.vertices:
                path_bfs, _ = self.bfs_with_distance(test_graph, start_vertex)
            bfs_time = time.time() - start_time
            
            print(f"   DFS 시간: {dfs_time*1000:.2f}ms, 방문 정점: {len(path_dfs)}")
            print(f"   BFS 시간: {bfs_time*1000:.2f}ms, 방문 정점: {len(path_bfs)}")
        
        print()
        self.examples_run.append("dfs_vs_bfs_comparison")
    
    def create_linear_graph(self, size: int) -> Graph:
        """선형 그래프 생성 (1-2-3-...-n)"""
        graph = Graph(directed=False)
        for i in range(size - 1):
            graph.add_edge(i, i + 1)
        return graph
    
    def create_complete_graph(self, size: int) -> Graph:
        """완전 그래프 생성"""
        graph = Graph(directed=False)
        for i in range(size):
            for j in range(i + 1, size):
                graph.add_edge(i, j)
        return graph
    
    def create_tree_graph(self, size: int) -> Graph:
        """트리 구조 그래프 생성"""
        graph = Graph(directed=False)
        for i in range(1, size):
            parent = (i - 1) // 2
            graph.add_edge(parent, i)
        return graph
    
    def graph_traversal_applications(self):
        """그래프 순회의 실제 응용"""
        print("=== 그래프 순회의 실제 응용 ===")
        print()
        
        # 1. 미로 탐색
        print("1️⃣ 미로 탐색 (DFS 활용):")
        maze = self.create_maze_graph()
        print("미로 구조:")
        maze.display()
        
        path_found = self.find_path_dfs(maze, 'Start', 'End')
        if path_found:
            print(f"경로 발견: {' → '.join(path_found)}")
        else:
            print("경로를 찾을 수 없습니다.")
        print()
        
        # 2. 친구 추천 시스템 (BFS 활용)
        print("2️⃣ 소셜 네트워크 친구 추천 (BFS 활용):")
        social_graph = self.create_social_network()
        print("소셜 네트워크:")
        social_graph.display()
        
        recommendations = self.recommend_friends(social_graph, 'Alice', max_distance=2)
        print(f"Alice에게 추천할 친구들: {recommendations}")
        print()
        
        # 3. 연결 요소 찾기
        print("3️⃣ 연결 요소 찾기:")
        disconnected_graph = self.create_disconnected_graph()
        print("비연결 그래프:")
        disconnected_graph.display()
        
        components = self.find_connected_components(disconnected_graph)
        print(f"연결 요소들:")
        for i, component in enumerate(components, 1):
            print(f"   요소 {i}: {sorted(component)}")
        print()
        
        # 4. 사이클 검출
        print("4️⃣ 사이클 검출:")
        cyclic_graph = self.create_cyclic_graph()
        print("사이클이 있는 그래프:")
        cyclic_graph.display()
        
        has_cycle = self.detect_cycle(cyclic_graph)
        print(f"사이클 존재: {'예' if has_cycle else '아니오'}")
        print()
        
        # 5. 이분 그래프 검사
        print("5️⃣ 이분 그래프 검사 (BFS 활용):")
        bipartite_graph = self.create_bipartite_graph()
        print("이분 그래프 후보:")
        bipartite_graph.display()
        
        is_bipartite, coloring = self.check_bipartite(bipartite_graph)
        print(f"이분 그래프 여부: {'예' if is_bipartite else '아니오'}")
        if is_bipartite:
            print("정점 색칠:")
            for vertex, color in sorted(coloring.items()):
                print(f"   {vertex}: {'빨강' if color == 0 else '파랑'}")
        print()
        
        self.examples_run.append("graph_traversal_applications")
    
    def create_maze_graph(self) -> Graph:
        """미로 그래프 생성"""
        maze = Graph(directed=False)
        
        # 간단한 미로 구조
        connections = [
            ('Start', 'A'), ('A', 'B'), ('A', 'C'),
            ('B', 'D'), ('C', 'E'), ('D', 'End'),
            ('E', 'F'), ('F', 'End')
        ]
        
        for u, v in connections:
            maze.add_edge(u, v)
        
        return maze
    
    def find_path_dfs(self, graph: Graph, start: Any, end: Any) -> Optional[List[Any]]:
        """DFS를 사용한 경로 찾기"""
        visited = set()
        path = []
        
        def dfs_path(current: Any) -> bool:
            visited.add(current)
            path.append(current)
            
            if current == end:
                return True
            
            for neighbor in graph.get_neighbors(current):
                if neighbor not in visited:
                    if dfs_path(neighbor):
                        return True
            
            path.pop()  # 백트래킹
            return False
        
        if dfs_path(start):
            return path
        return None
    
    def create_social_network(self) -> Graph:
        """소셜 네트워크 그래프 생성"""
        social = Graph(directed=False)
        
        # 친구 관계
        friendships = [
            ('Alice', 'Bob'), ('Alice', 'Carol'),
            ('Bob', 'David'), ('Carol', 'Eve'),
            ('David', 'Frank'), ('Eve', 'Grace'),
            ('Frank', 'Henry')
        ]
        
        for u, v in friendships:
            social.add_edge(u, v)
        
        return social
    
    def recommend_friends(self, graph: Graph, user: Any, max_distance: int = 2) -> List[Any]:
        """친구 추천 (BFS 기반)"""
        visited = {user}
        queue = deque([(user, 0)])
        recommendations = []
        
        while queue:
            current, distance = queue.popleft()
            
            if distance == max_distance:
                continue
            
            for neighbor in graph.get_neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, distance + 1))
                    
                    if distance + 1 == max_distance:
                        recommendations.append(neighbor)
        
        return recommendations
    
    def create_disconnected_graph(self) -> Graph:
        """비연결 그래프 생성"""
        graph = Graph(directed=False)
        
        # 두 개의 분리된 연결 요소
        component1 = [('A', 'B'), ('B', 'C'), ('C', 'A')]
        component2 = [('D', 'E'), ('E', 'F')]
        
        for edges in [component1, component2]:
            for u, v in edges:
                graph.add_edge(u, v)
        
        # 독립된 정점
        graph.add_vertex('G')
        
        return graph
    
    def find_connected_components(self, graph: Graph) -> List[Set[Any]]:
        """연결 요소 찾기 (DFS 사용)"""
        visited = set()
        components = []
        
        def dfs_component(start: Any, component: Set[Any]):
            visited.add(start)
            component.add(start)
            
            for neighbor in graph.get_neighbors(start):
                if neighbor not in visited:
                    dfs_component(neighbor, component)
        
        for vertex in graph.vertices:
            if vertex not in visited:
                component = set()
                dfs_component(vertex, component)
                components.append(component)
        
        return components
    
    def create_cyclic_graph(self) -> Graph:
        """사이클이 있는 그래프 생성"""
        graph = Graph(directed=False)
        
        # 사이클: A-B-C-D-A
        edges = [('A', 'B'), ('B', 'C'), ('C', 'D'), ('D', 'A'), ('A', 'E')]
        
        for u, v in edges:
            graph.add_edge(u, v)
        
        return graph
    
    def detect_cycle(self, graph: Graph) -> bool:
        """사이클 검출 (무방향 그래프, DFS 사용)"""
        visited = set()
        
        def has_cycle_dfs(current: Any, parent: Any) -> bool:
            visited.add(current)
            
            for neighbor in graph.get_neighbors(current):
                if neighbor not in visited:
                    if has_cycle_dfs(neighbor, current):
                        return True
                elif neighbor != parent:  # 백 엣지 발견
                    return True
            
            return False
        
        for vertex in graph.vertices:
            if vertex not in visited:
                if has_cycle_dfs(vertex, None):
                    return True
        
        return False
    
    def create_bipartite_graph(self) -> Graph:
        """이분 그래프 생성"""
        graph = Graph(directed=False)
        
        # 이분 그래프: 왼쪽 {A, B, C}, 오른쪽 {D, E, F}
        edges = [('A', 'D'), ('A', 'E'), ('B', 'D'), ('B', 'F'), ('C', 'E'), ('C', 'F')]
        
        for u, v in edges:
            graph.add_edge(u, v)
        
        return graph
    
    def check_bipartite(self, graph: Graph) -> Tuple[bool, Dict[Any, int]]:
        """이분 그래프 검사 (BFS 사용)"""
        coloring = {}
        
        for start_vertex in graph.vertices:
            if start_vertex not in coloring:
                queue = deque([start_vertex])
                coloring[start_vertex] = 0  # 0번 색으로 시작
                
                while queue:
                    current = queue.popleft()
                    current_color = coloring[current]
                    
                    for neighbor in graph.get_neighbors(current):
                        if neighbor not in coloring:
                            coloring[neighbor] = 1 - current_color  # 다른 색
                            queue.append(neighbor)
                        elif coloring[neighbor] == current_color:
                            return False, {}  # 같은 색이면 이분 그래프 아님
        
        return True, coloring
    
    def weighted_graph_demo(self):
        """가중 그래프 시연"""
        print("=== 가중 그래프 시연 ===")
        print()
        
        # 가중 그래프 생성
        wg = WeightedGraph(directed=False)
        
        # 도시 간 거리
        city_distances = [
            ('Seoul', 'Busan', 325),
            ('Seoul', 'Daegu', 237),
            ('Seoul', 'Gwangju', 267),
            ('Busan', 'Daegu', 90),
            ('Daegu', 'Gwangju', 120),
            ('Gwangju', 'Busan', 180)
        ]
        
        for city1, city2, distance in city_distances:
            wg.add_edge(city1, city2, distance)
        
        print("🗺️ 도시 간 거리 그래프:")
        wg.display()
        print()
        
        print("🔍 가중 그래프 특성:")
        print("- 간선에 가중치(비용, 거리, 시간 등) 존재")
        print("- 최단 경로 문제의 기본")
        print("- 다익스트라, 플로이드 와샬 알고리즘 등에 활용")
        print("- 네트워크, 교통, 통신 시스템 모델링")
        
        print()
        self.examples_run.append("weighted_graph_demo")
    
    def graph_complexity_analysis(self):
        """그래프 알고리즘 복잡도 분석"""
        print("=== 그래프 알고리즘 복잡도 분석 ===")
        print()
        
        # 복잡도 비교 테이블
        algorithms = [
            ("알고리즘", "시간복잡도", "공간복잡도", "비고"),
            ("DFS", "O(V + E)", "O(V)", "재귀 스택 또는 방문 배열"),
            ("BFS", "O(V + E)", "O(V)", "큐와 방문 배열"),
            ("연결 요소", "O(V + E)", "O(V)", "DFS/BFS 기반"),
            ("사이클 검출", "O(V + E)", "O(V)", "DFS 기반"),
            ("이분 그래프", "O(V + E)", "O(V)", "BFS 기반")
        ]
        
        print("📊 주요 그래프 알고리즘 복잡도:")
        for alg in algorithms:
            print(f"{'':3}{alg[0]:12} | {alg[1]:12} | {alg[2]:12} | {alg[3]}")
        
        print()
        
        # 그래프 표현 방법별 연산 복잡도
        print("💾 그래프 표현 방법별 연산 복잡도:")
        operations = [
            ("연산", "인접 리스트", "인접 행렬"),
            ("간선 존재 확인", "O(degree)", "O(1)"),
            ("정점의 모든 인접 정점", "O(degree)", "O(V)"),
            ("간선 추가", "O(1)", "O(1)"),
            ("간선 제거", "O(degree)", "O(1)"),
            ("공간 사용량", "O(V + E)", "O(V²)")
        ]
        
        for op in operations:
            print(f"{'':3}{op[0]:20} | {op[1]:12} | {op[2]:12}")
        
        print()
        
        # 실제 성능 측정
        print("⚡ 실제 성능 측정:")
        sizes = [100, 500, 1000]
        
        for size in sizes:
            print(f"\n📈 그래프 크기: {size} 정점")
            
            # 희소 그래프 (E ≈ V)
            sparse_graph = self.create_random_graph(size, size)
            
            # 조밀 그래프 (E ≈ V²/4)
            dense_graph = self.create_random_graph(size, size * size // 4)
            
            # DFS 성능 측정
            start_vertex = 0
            
            # 희소 그래프 DFS
            start_time = time.time()
            visited = set()
            path = []
            self.dfs_recursive(sparse_graph, start_vertex, visited, path)
            sparse_dfs_time = time.time() - start_time
            
            # 조밀 그래프 DFS
            start_time = time.time()
            visited = set()
            path = []
            self.dfs_recursive(dense_graph, start_vertex, visited, path)
            dense_dfs_time = time.time() - start_time
            
            print(f"   희소 그래프 DFS: {sparse_dfs_time*1000:.2f}ms")
            print(f"   조밀 그래프 DFS: {dense_dfs_time*1000:.2f}ms")
        
        print()
        self.examples_run.append("graph_complexity_analysis")
    
    def create_random_graph(self, vertices: int, edges: int) -> Graph:
        """랜덤 그래프 생성"""
        graph = Graph(directed=False)
        
        # 정점 추가
        for i in range(vertices):
            graph.add_vertex(i)
        
        # 랜덤 간선 추가
        added_edges = 0
        while added_edges < edges:
            u = random.randint(0, vertices - 1)
            v = random.randint(0, vertices - 1)
            
            if u != v and not graph.has_edge(u, v):
                graph.add_edge(u, v)
                added_edges += 1
        
        return graph
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🚀 데이터 구조와 알고리즘 3단계: 응용 - 그래프와 탐색 알고리즘")
        print("=" * 70)
        
        self.graph_concepts()
        self.graph_representation_demo()
        self.dfs_concepts_and_demo()
        self.bfs_concepts_and_demo()
        self.dfs_vs_bfs_comparison()
        self.graph_traversal_applications()
        self.weighted_graph_demo()
        self.graph_complexity_analysis()
        
        print("=" * 70)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 그래프와 탐색 알고리즘 학습을 완료했습니다!")
        print()
        print("📊 학습 요약:")
        print("- 그래프: 정점과 간선으로 이루어진 비선형 자료구조")
        print("- DFS: 깊이 우선, 스택/재귀, 경로 찾기에 적합")
        print("- BFS: 너비 우선, 큐, 최단 경로 보장 (비가중)")
        print("- 응용: 미로, 소셜 네트워크, 연결성, 사이클 검출")
        print()
        print("🚀 다음 학습 내용:")
        print("- 4단계 심화: 동적 계획법과 그리디 알고리즘")
        print("- 최단 경로 알고리즘 (다익스트라, 플로이드-와샬)")


if __name__ == "__main__":
    # 메인 실행부
    analyzer = GraphAlgorithmAnalyzer()
    analyzer.run_all_examples()
    
    print("\n🎯 실습 과제:")
    print("1. 위상 정렬 (Topological Sort) 구현")
    print("2. 강연결 요소 (Strongly Connected Components) 구현")
    print("3. 최소 신장 트리 (MST) 알고리즘 구현")
    print("4. A* 경로 찾기 알고리즘 구현")