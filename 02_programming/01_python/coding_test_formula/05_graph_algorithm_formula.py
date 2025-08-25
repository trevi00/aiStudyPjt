"""
코딩테스트 공식집 - 5. 그래프 문제 접근 공식
Graph Algorithm Formula for Coding Tests
"""

import heapq
from collections import deque, defaultdict
from typing import List, Dict, Set, Tuple, Optional
import sys


class GraphFormula:
    """그래프 알고리즘 선택 공식"""
    
    @staticmethod
    def select_graph_algorithm(problem_type: str) -> dict:
        """문제 유형별 그래프 알고리즘 선택"""
        algorithms = {
            "최단 경로 (가중치 없음)": {
                "알고리즘": "BFS",
                "복잡도": "O(V + E)",
                "특징": "가중치가 모두 1일 때"
            },
            "최단 경로 (양의 가중치)": {
                "알고리즘": "Dijkstra",
                "복잡도": "O((V + E) log V)",
                "특징": "음수 가중치 불가"
            },
            "최단 경로 (음의 가중치)": {
                "알고리즘": "Bellman-Ford",
                "복잡도": "O(VE)",
                "특징": "음수 사이클 감지 가능"
            },
            "모든 쌍 최단 경로": {
                "알고리즘": "Floyd-Warshall",
                "복잡도": "O(V³)",
                "특징": "모든 정점 쌍의 최단 거리"
            },
            "최소 신장 트리": {
                "알고리즘": "Kruskal / Prim",
                "복잡도": "O(E log E) / O(E log V)",
                "특징": "연결된 최소 비용 트리"
            },
            "위상 정렬": {
                "알고리즘": "DFS / BFS (진입차수)",
                "복잡도": "O(V + E)",
                "특징": "DAG에서 순서 정하기"
            },
            "사이클 검출": {
                "알고리즘": "DFS / Union-Find",
                "복잡도": "O(V + E)",
                "특징": "방향/무방향 그래프"
            },
            "강한 연결 요소": {
                "알고리즘": "Kosaraju / Tarjan",
                "복잡도": "O(V + E)",
                "특징": "SCC 찾기"
            }
        }
        return algorithms.get(problem_type, {})


class GraphRepresentation:
    """그래프 표현 방법"""
    
    @staticmethod
    def adjacency_list_example():
        """인접 리스트 표현"""
        print("\n📋 인접 리스트 표현")
        print("-" * 40)
        
        # 무방향 그래프
        graph = defaultdict(list)
        edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
        
        for u, v in edges:
            graph[u].append(v)
            graph[v].append(u)
        
        print("무방향 그래프:")
        for node in sorted(graph.keys()):
            print(f"  {node}: {graph[node]}")
        
        # 가중치 그래프
        weighted_graph = defaultdict(list)
        weighted_edges = [(0, 1, 4), (0, 2, 3), (1, 2, 1), (1, 3, 2), (2, 3, 5)]
        
        for u, v, w in weighted_edges:
            weighted_graph[u].append((v, w))
            weighted_graph[v].append((u, w))
        
        print("\n가중치 그래프:")
        for node in sorted(weighted_graph.keys()):
            print(f"  {node}: {weighted_graph[node]}")
        
        return graph, weighted_graph
    
    @staticmethod
    def adjacency_matrix_example():
        """인접 행렬 표현"""
        print("\n📊 인접 행렬 표현")
        print("-" * 40)
        
        n = 4
        # 무방향 그래프
        matrix = [[0] * n for _ in range(n)]
        edges = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
        
        for u, v in edges:
            matrix[u][v] = 1
            matrix[v][u] = 1
        
        print("인접 행렬:")
        print("    ", end="")
        for i in range(n):
            print(f"{i:2}", end=" ")
        print()
        
        for i in range(n):
            print(f"{i:2}: ", end="")
            for j in range(n):
                print(f"{matrix[i][j]:2}", end=" ")
            print()
        
        return matrix


class ShortestPathAlgorithms:
    """최단 경로 알고리즘"""
    
    @staticmethod
    def bfs_shortest_path(graph: Dict[int, List[int]], start: int, end: int) -> Tuple[int, List[int]]:
        """BFS 최단 경로 (가중치 없음)"""
        queue = deque([(start, [start])])
        visited = {start}
        
        while queue:
            node, path = queue.popleft()
            
            if node == end:
                return len(path) - 1, path
            
            for neighbor in graph[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        
        return -1, []
    
    @staticmethod
    def dijkstra(graph: Dict[int, List[Tuple[int, int]]], start: int) -> Dict[int, int]:
        """다익스트라 알고리즘"""
        distances = defaultdict(lambda: float('inf'))
        distances[start] = 0
        pq = [(0, start)]
        
        while pq:
            current_dist, current = heapq.heappop(pq)
            
            if current_dist > distances[current]:
                continue
            
            for neighbor, weight in graph[current]:
                distance = current_dist + weight
                
                if distance < distances[neighbor]:
                    distances[neighbor] = distance
                    heapq.heappush(pq, (distance, neighbor))
        
        return dict(distances)
    
    @staticmethod
    def bellman_ford(edges: List[Tuple[int, int, int]], n: int, start: int) -> Tuple[Dict[int, int], bool]:
        """벨만-포드 알고리즘"""
        distances = {i: float('inf') for i in range(n)}
        distances[start] = 0
        
        # V-1번 반복
        for _ in range(n - 1):
            for u, v, w in edges:
                if distances[u] != float('inf') and distances[u] + w < distances[v]:
                    distances[v] = distances[u] + w
        
        # 음수 사이클 검출
        has_negative_cycle = False
        for u, v, w in edges:
            if distances[u] != float('inf') and distances[u] + w < distances[v]:
                has_negative_cycle = True
                break
        
        return distances, has_negative_cycle
    
    @staticmethod
    def floyd_warshall(n: int, edges: List[Tuple[int, int, int]]) -> List[List[int]]:
        """플로이드-워셜 알고리즘"""
        INF = float('inf')
        dist = [[INF] * n for _ in range(n)]
        
        # 자기 자신으로의 거리는 0
        for i in range(n):
            dist[i][i] = 0
        
        # 간선 정보 입력
        for u, v, w in edges:
            dist[u][v] = min(dist[u][v], w)
        
        # 플로이드-워셜
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
        
        return dist
    
    @staticmethod
    def demonstrate_shortest_path():
        """최단 경로 알고리즘 시연"""
        print("\n🛤️ 최단 경로 알고리즘")
        print("-" * 40)
        
        # 그래프 생성
        # BFS용 (가중치 없음)
        unweighted = {
            0: [1, 2],
            1: [0, 2, 3],
            2: [0, 1, 3],
            3: [1, 2, 4],
            4: [3]
        }
        
        # Dijkstra용 (가중치 있음)
        weighted = {
            0: [(1, 4), (2, 3)],
            1: [(0, 4), (2, 1), (3, 2)],
            2: [(0, 3), (1, 1), (3, 5)],
            3: [(1, 2), (2, 5), (4, 1)],
            4: [(3, 1)]
        }
        
        # BFS
        dist, path = ShortestPathAlgorithms.bfs_shortest_path(unweighted, 0, 4)
        print(f"BFS (0→4): 거리={dist}, 경로={path}")
        
        # Dijkstra
        distances = ShortestPathAlgorithms.dijkstra(weighted, 0)
        print(f"Dijkstra from 0: {distances}")
        
        # Bellman-Ford
        edges = [(0, 1, 4), (0, 2, 3), (1, 2, 1), (1, 3, 2), (2, 3, 5), (3, 4, 1)]
        distances, has_cycle = ShortestPathAlgorithms.bellman_ford(edges, 5, 0)
        print(f"Bellman-Ford from 0: {distances}")
        print(f"음수 사이클: {'있음' if has_cycle else '없음'}")
        
        # Floyd-Warshall
        dist_matrix = ShortestPathAlgorithms.floyd_warshall(5, edges)
        print("Floyd-Warshall 전체 최단 거리:")
        for i in range(5):
            row = [str(d) if d != float('inf') else 'INF' for d in dist_matrix[i]]
            print(f"  from {i}: {row}")


class MinimumSpanningTree:
    """최소 신장 트리"""
    
    @staticmethod
    def kruskal(n: int, edges: List[Tuple[int, int, int]]) -> Tuple[int, List[Tuple[int, int, int]]]:
        """크루스칼 알고리즘"""
        # Union-Find
        parent = list(range(n))
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py
                return True
            return False
        
        # 간선을 가중치 순으로 정렬
        edges.sort(key=lambda x: x[2])
        
        mst_weight = 0
        mst_edges = []
        
        for u, v, w in edges:
            if union(u, v):
                mst_weight += w
                mst_edges.append((u, v, w))
                
                if len(mst_edges) == n - 1:
                    break
        
        return mst_weight, mst_edges
    
    @staticmethod
    def prim(graph: Dict[int, List[Tuple[int, int]]], start: int = 0) -> Tuple[int, List[Tuple[int, int]]]:
        """프림 알고리즘"""
        mst_weight = 0
        mst_edges = []
        visited = {start}
        edges = [(w, start, v) for v, w in graph[start]]
        heapq.heapify(edges)
        
        while edges and len(visited) < len(graph):
            weight, u, v = heapq.heappop(edges)
            
            if v not in visited:
                visited.add(v)
                mst_weight += weight
                mst_edges.append((u, v))
                
                for next_v, next_w in graph[v]:
                    if next_v not in visited:
                        heapq.heappush(edges, (next_w, v, next_v))
        
        return mst_weight, mst_edges


class TopologicalSort:
    """위상 정렬"""
    
    @staticmethod
    def topological_sort_dfs(graph: Dict[int, List[int]]) -> List[int]:
        """DFS 기반 위상 정렬"""
        visited = set()
        stack = []
        
        def dfs(node):
            visited.add(node)
            for neighbor in graph.get(node, []):
                if neighbor not in visited:
                    dfs(neighbor)
            stack.append(node)
        
        # 모든 노드에서 DFS 시작
        for node in graph:
            if node not in visited:
                dfs(node)
        
        return stack[::-1]
    
    @staticmethod
    def topological_sort_bfs(graph: Dict[int, List[int]], n: int) -> List[int]:
        """BFS 기반 위상 정렬 (Kahn's Algorithm)"""
        # 진입 차수 계산
        in_degree = [0] * n
        for node in graph:
            for neighbor in graph[node]:
                in_degree[neighbor] += 1
        
        # 진입 차수가 0인 노드를 큐에 추가
        queue = deque([i for i in range(n) if in_degree[i] == 0])
        result = []
        
        while queue:
            node = queue.popleft()
            result.append(node)
            
            for neighbor in graph.get(node, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        
        # 사이클 검출
        if len(result) != n:
            return []  # 사이클 존재
        
        return result


class GraphPatterns:
    """그래프 문제 패턴"""
    
    @staticmethod
    def cycle_detection():
        """사이클 검출"""
        print("\n🔄 사이클 검출")
        print("-" * 40)
        
        def has_cycle_undirected(graph: Dict[int, List[int]]) -> bool:
            """무방향 그래프 사이클 검출"""
            visited = set()
            
            def dfs(node, parent):
                visited.add(node)
                
                for neighbor in graph[node]:
                    if neighbor not in visited:
                        if dfs(neighbor, node):
                            return True
                    elif parent != neighbor:
                        return True
                
                return False
            
            for node in graph:
                if node not in visited:
                    if dfs(node, -1):
                        return True
            
            return False
        
        def has_cycle_directed(graph: Dict[int, List[int]]) -> bool:
            """방향 그래프 사이클 검출"""
            WHITE, GRAY, BLACK = 0, 1, 2
            color = defaultdict(lambda: WHITE)
            
            def dfs(node):
                if color[node] == GRAY:
                    return True
                if color[node] == BLACK:
                    return False
                
                color[node] = GRAY
                for neighbor in graph.get(node, []):
                    if dfs(neighbor):
                        return True
                color[node] = BLACK
                
                return False
            
            for node in graph:
                if color[node] == WHITE:
                    if dfs(node):
                        return True
            
            return False
        
        # 무방향 그래프 (사이클 있음)
        undirected = {
            0: [1, 2],
            1: [0, 2],
            2: [0, 1, 3],
            3: [2]
        }
        
        # 방향 그래프 (사이클 있음)
        directed = {
            0: [1],
            1: [2],
            2: [3],
            3: [1]  # 사이클
        }
        
        print(f"무방향 그래프 사이클: {has_cycle_undirected(undirected)}")
        print(f"방향 그래프 사이클: {has_cycle_directed(directed)}")
        
        return has_cycle_undirected, has_cycle_directed
    
    @staticmethod
    def connected_components():
        """연결 요소"""
        print("\n🔗 연결 요소 찾기")
        print("-" * 40)
        
        def find_components(graph: Dict[int, List[int]]) -> List[List[int]]:
            """연결 요소 찾기"""
            visited = set()
            components = []
            
            def dfs(node, component):
                visited.add(node)
                component.append(node)
                
                for neighbor in graph.get(node, []):
                    if neighbor not in visited:
                        dfs(neighbor, component)
            
            for node in graph:
                if node not in visited:
                    component = []
                    dfs(node, component)
                    components.append(component)
            
            return components
        
        # 여러 연결 요소를 가진 그래프
        graph = {
            0: [1],
            1: [0, 2],
            2: [1],
            3: [4],
            4: [3],
            5: []
        }
        
        components = find_components(graph)
        print(f"연결 요소 개수: {len(components)}")
        for i, comp in enumerate(components):
            print(f"  요소 {i+1}: {sorted(comp)}")
        
        return components
    
    @staticmethod
    def bipartite_graph():
        """이분 그래프"""
        print("\n🎨 이분 그래프 판별")
        print("-" * 40)
        
        def is_bipartite(graph: Dict[int, List[int]]) -> bool:
            """이분 그래프 판별 (2-coloring)"""
            color = {}
            
            def bfs(start):
                queue = deque([start])
                color[start] = 0
                
                while queue:
                    node = queue.popleft()
                    
                    for neighbor in graph[node]:
                        if neighbor not in color:
                            color[neighbor] = 1 - color[node]
                            queue.append(neighbor)
                        elif color[neighbor] == color[node]:
                            return False
                
                return True
            
            for node in graph:
                if node not in color:
                    if not bfs(node):
                        return False
            
            return True
        
        # 이분 그래프
        bipartite = {
            0: [1, 3],
            1: [0, 2],
            2: [1, 3],
            3: [0, 2]
        }
        
        # 이분 그래프가 아님
        not_bipartite = {
            0: [1, 2],
            1: [0, 2],
            2: [0, 1]
        }
        
        print(f"그래프 1 이분 그래프: {is_bipartite(bipartite)}")
        print(f"그래프 2 이분 그래프: {is_bipartite(not_bipartite)}")
        
        return is_bipartite


def demonstrate_graph_formula():
    """그래프 알고리즘 공식 시연"""
    
    print("=" * 80)
    print("코딩테스트 그래프 문제 접근 공식")
    print("=" * 80)
    
    formula = GraphFormula()
    
    # 1. 문제 유형별 알고리즘
    print("\n1. 문제 유형별 그래프 알고리즘")
    print("-" * 60)
    
    problem_types = [
        "최단 경로 (가중치 없음)",
        "최단 경로 (양의 가중치)",
        "최단 경로 (음의 가중치)",
        "모든 쌍 최단 경로",
        "최소 신장 트리",
        "위상 정렬",
        "사이클 검출",
        "강한 연결 요소"
    ]
    
    for problem in problem_types:
        solution = formula.select_graph_algorithm(problem)
        if solution:
            print(f"\n{problem}:")
            for key, value in solution.items():
                print(f"  {key}: {value}")
    
    # 2. 그래프 표현
    print("\n2. 그래프 표현 방법")
    print("-" * 60)
    
    rep = GraphRepresentation()
    rep.adjacency_list_example()
    rep.adjacency_matrix_example()
    
    # 3. 최단 경로 알고리즘
    print("\n3. 최단 경로 알고리즘")
    print("-" * 60)
    
    ShortestPathAlgorithms.demonstrate_shortest_path()
    
    # 4. 최소 신장 트리
    print("\n4. 최소 신장 트리")
    print("-" * 60)
    
    edges = [(0, 1, 4), (0, 2, 3), (1, 2, 1), (1, 3, 2), (2, 3, 5)]
    
    # Kruskal
    mst_weight, mst_edges = MinimumSpanningTree.kruskal(4, edges.copy())
    print(f"Kruskal MST:")
    print(f"  총 가중치: {mst_weight}")
    print(f"  간선: {mst_edges}")
    
    # Prim
    graph = defaultdict(list)
    for u, v, w in edges:
        graph[u].append((v, w))
        graph[v].append((u, w))
    
    mst_weight, mst_edges = MinimumSpanningTree.prim(graph)
    print(f"\nPrim MST:")
    print(f"  총 가중치: {mst_weight}")
    print(f"  간선: {mst_edges}")
    
    # 5. 위상 정렬
    print("\n5. 위상 정렬")
    print("-" * 60)
    
    dag = {
        0: [1, 2],
        1: [3],
        2: [3, 4],
        3: [4],
        4: []
    }
    
    # DFS 기반
    topo_dfs = TopologicalSort.topological_sort_dfs(dag)
    print(f"DFS 위상 정렬: {topo_dfs}")
    
    # BFS 기반
    topo_bfs = TopologicalSort.topological_sort_bfs(dag, 5)
    print(f"BFS 위상 정렬: {topo_bfs}")
    
    # 6. 그래프 패턴
    print("\n6. 그래프 문제 패턴")
    print("-" * 60)
    
    patterns = GraphPatterns()
    patterns.cycle_detection()
    patterns.connected_components()
    patterns.bipartite_graph()
    
    # 7. 실전 팁
    print("\n7. 그래프 문제 실전 팁")
    print("-" * 60)
    print("""
    ✅ 가중치 없으면 BFS, 있으면 Dijkstra
    ✅ 음수 가중치는 Bellman-Ford
    ✅ 모든 쌍은 Floyd-Warshall (V ≤ 400)
    ✅ MST는 Kruskal (간선 적음) 또는 Prim (정점 적음)
    ✅ 순서가 있으면 위상 정렬
    ✅ Union-Find로 연결성 확인
    ✅ 2차원 격자는 상하좌우 이동
    """)


if __name__ == "__main__":
    demonstrate_graph_formula()