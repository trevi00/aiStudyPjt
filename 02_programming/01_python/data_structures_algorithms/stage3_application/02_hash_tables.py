"""
데이터 구조와 알고리즘 3단계: 응용 (Application)
Week 1-3 - 해시 테이블과 해싱

학습 목표:
1. 해시 테이블의 원리와 해시 함수 이해
2. 충돌 해결 방법 (체이닝, 선형 탐사)
3. 동적 해싱과 재해싱 구현
4. 해시 테이블의 실제 응용과 최적화
"""

import time
import random
import hashlib
from typing import Any, Optional, List, Tuple, Iterator
from collections import defaultdict


class HashNode:
    """해시 테이블 노드 (체이닝용)"""
    
    def __init__(self, key: Any, value: Any):
        self.key = key
        self.value = value
        self.next: Optional['HashNode'] = None
    
    def __str__(self) -> str:
        return f"({self.key}: {self.value})"


class HashTable:
    """해시 테이블 구현 (체이닝 방식)"""
    
    def __init__(self, initial_capacity: int = 16, load_factor_threshold: float = 0.75):
        self.capacity = initial_capacity
        self.size = 0
        self.load_factor_threshold = load_factor_threshold
        self.buckets: List[Optional[HashNode]] = [None] * self.capacity
        self.collision_count = 0
    
    def _hash(self, key: Any) -> int:
        """해시 함수 - 문자열과 숫자 모두 처리"""
        if isinstance(key, int):
            # 곱셈 방법 사용
            A = 0.6180339887  # (√5 - 1) / 2 (황금비)
            return int(self.capacity * ((key * A) % 1))
        elif isinstance(key, str):
            # 다항식 방법 사용
            hash_value = 0
            for char in key:
                hash_value = (hash_value * 31 + ord(char)) % self.capacity
            return hash_value
        else:
            # 파이썬 내장 해시 사용
            return hash(key) % self.capacity
    
    def put(self, key: Any, value: Any) -> None:
        """키-값 쌍 삽입 - O(1) 평균, O(n) 최악"""
        
        # 로드 팩터 확인 및 재해싱
        if (self.size + 1) / self.capacity > self.load_factor_threshold:
            self._resize()
        
        index = self._hash(key)
        
        # 빈 버킷인 경우
        if self.buckets[index] is None:
            self.buckets[index] = HashNode(key, value)
            self.size += 1
            return
        
        # 체이닝으로 충돌 처리
        current = self.buckets[index]
        
        # 키가 이미 존재하는지 확인
        while current:
            if current.key == key:
                current.value = value  # 값 업데이트
                return
            
            if current.next is None:
                break
            current = current.next
        
        # 새 노드를 체인의 끝에 추가
        current.next = HashNode(key, value)
        self.collision_count += 1
        self.size += 1
    
    def get(self, key: Any) -> Any:
        """값 조회 - O(1) 평균, O(n) 최악"""
        index = self._hash(key)
        current = self.buckets[index]
        
        while current:
            if current.key == key:
                return current.value
            current = current.next
        
        raise KeyError(f"Key '{key}' not found")
    
    def delete(self, key: Any) -> bool:
        """키-값 쌍 삭제 - O(1) 평균, O(n) 최악"""
        index = self._hash(key)
        current = self.buckets[index]
        
        # 첫 번째 노드가 삭제 대상인 경우
        if current and current.key == key:
            self.buckets[index] = current.next
            self.size -= 1
            return True
        
        # 체인에서 노드 찾아서 삭제
        while current and current.next:
            if current.next.key == key:
                current.next = current.next.next
                self.size -= 1
                return True
            current = current.next
        
        return False
    
    def _resize(self) -> None:
        """해시 테이블 크기 조정 및 재해싱"""
        old_buckets = self.buckets
        old_capacity = self.capacity
        
        # 용량 2배 증가
        self.capacity *= 2
        self.buckets = [None] * self.capacity
        old_size = self.size
        self.size = 0
        self.collision_count = 0
        
        # 모든 원소 재삽입
        for bucket in old_buckets:
            current = bucket
            while current:
                self.put(current.key, current.value)
                current = current.next
        
        print(f"📈 해시 테이블 크기 조정: {old_capacity} → {self.capacity} (원소 {old_size}개)")
    
    def load_factor(self) -> float:
        """로드 팩터 계산"""
        return self.size / self.capacity if self.capacity > 0 else 0
    
    def get_stats(self) -> dict:
        """해시 테이블 통계"""
        chain_lengths = []
        empty_buckets = 0
        
        for bucket in self.buckets:
            if bucket is None:
                empty_buckets += 1
                chain_lengths.append(0)
            else:
                length = 0
                current = bucket
                while current:
                    length += 1
                    current = current.next
                chain_lengths.append(length)
        
        max_chain = max(chain_lengths) if chain_lengths else 0
        avg_chain = sum(chain_lengths) / len(chain_lengths) if chain_lengths else 0
        
        return {
            'capacity': self.capacity,
            'size': self.size,
            'load_factor': self.load_factor(),
            'empty_buckets': empty_buckets,
            'max_chain_length': max_chain,
            'avg_chain_length': avg_chain,
            'collisions': self.collision_count
        }
    
    def display_distribution(self) -> None:
        """해시 분포 시각화"""
        print("해시 분포:")
        for i, bucket in enumerate(self.buckets):
            chain_length = 0
            current = bucket
            while current:
                chain_length += 1
                current = current.next
            
            bar = '█' * chain_length
            print(f"Bucket {i:2d}: {bar} ({chain_length})")
    
    def __contains__(self, key: Any) -> bool:
        """'in' 연산자 지원"""
        try:
            self.get(key)
            return True
        except KeyError:
            return False
    
    def __len__(self) -> int:
        """len() 함수 지원"""
        return self.size
    
    def items(self) -> Iterator[Tuple[Any, Any]]:
        """키-값 쌍 반복자"""
        for bucket in self.buckets:
            current = bucket
            while current:
                yield (current.key, current.value)
                current = current.next


class LinearProbingHashTable:
    """선형 탐사 방식 해시 테이블"""
    
    def __init__(self, initial_capacity: int = 16):
        self.capacity = initial_capacity
        self.size = 0
        self.keys: List[Optional[Any]] = [None] * self.capacity
        self.values: List[Optional[Any]] = [None] * self.capacity
        self.deleted: List[bool] = [False] * self.capacity  # 삭제 마커
    
    def _hash(self, key: Any) -> int:
        """해시 함수"""
        if isinstance(key, int):
            return key % self.capacity
        elif isinstance(key, str):
            hash_value = 0
            for char in key:
                hash_value = (hash_value * 31 + ord(char)) % self.capacity
            return hash_value
        else:
            return hash(key) % self.capacity
    
    def put(self, key: Any, value: Any) -> None:
        """키-값 쌍 삽입"""
        if self.size >= self.capacity * 0.75:  # 로드 팩터 체크
            self._resize()
        
        index = self._hash(key)
        original_index = index
        
        while True:
            # 빈 슬롯이거나 삭제된 슬롯 찾기
            if self.keys[index] is None or self.deleted[index]:
                self.keys[index] = key
                self.values[index] = value
                self.deleted[index] = False
                self.size += 1
                return
            
            # 동일한 키인 경우 값 업데이트
            if self.keys[index] == key and not self.deleted[index]:
                self.values[index] = value
                return
            
            # 선형 탐사
            index = (index + 1) % self.capacity
            
            # 테이블이 가득 찬 경우 (실제로는 resize로 방지)
            if index == original_index:
                raise Exception("Hash table is full")
    
    def get(self, key: Any) -> Any:
        """값 조회"""
        index = self._hash(key)
        original_index = index
        
        while self.keys[index] is not None:
            if self.keys[index] == key and not self.deleted[index]:
                return self.values[index]
            
            index = (index + 1) % self.capacity
            
            if index == original_index:
                break
        
        raise KeyError(f"Key '{key}' not found")
    
    def delete(self, key: Any) -> bool:
        """키-값 쌍 삭제 (지연 삭제)"""
        index = self._hash(key)
        original_index = index
        
        while self.keys[index] is not None:
            if self.keys[index] == key and not self.deleted[index]:
                self.deleted[index] = True
                self.size -= 1
                return True
            
            index = (index + 1) % self.capacity
            
            if index == original_index:
                break
        
        return False
    
    def _resize(self) -> None:
        """해시 테이블 크기 조정"""
        old_keys = self.keys
        old_values = self.values
        old_deleted = self.deleted
        old_capacity = self.capacity
        
        self.capacity *= 2
        self.keys = [None] * self.capacity
        self.values = [None] * self.capacity
        self.deleted = [False] * self.capacity
        old_size = self.size
        self.size = 0
        
        # 삭제되지 않은 원소들만 재삽입
        for i in range(old_capacity):
            if old_keys[i] is not None and not old_deleted[i]:
                self.put(old_keys[i], old_values[i])
        
        print(f"📈 선형 탐사 테이블 크기 조정: {old_capacity} → {self.capacity}")
    
    def load_factor(self) -> float:
        """로드 팩터 계산"""
        return self.size / self.capacity if self.capacity > 0 else 0


class HashAnalyzer:
    """해시 테이블 분석 클래스"""
    
    def __init__(self):
        self.examples_run = []
    
    def hash_concepts(self):
        """해시의 기본 개념"""
        print("=== 해시 테이블 기본 개념 ===")
        print()
        print("🔑 해시 테이블이란?")
        print("- 키-값 쌍을 저장하는 자료구조")
        print("- 해시 함수를 사용해 키를 배열 인덱스로 변환")
        print("- 평균 O(1) 시간에 삽입, 삭제, 탐색 가능")
        print("- 딕셔너리, 맵, 연관 배열이라고도 함")
        print()
        
        print("🧮 해시 함수의 특성:")
        print("- 결정적: 같은 입력에 같은 출력")
        print("- 균등 분산: 해시값이 고르게 분포")
        print("- 빠른 계산: 효율적인 연산")
        print("- 낮은 충돌: 서로 다른 키가 같은 해시값을 갖는 확률 최소화")
        print()
        
        print("⚔️ 해시 충돌과 해결 방법:")
        collision_methods = [
            ("체이닝 (Chaining)", [
                "각 슬롯에 연결 리스트 사용",
                "충돌 시 같은 슬롯에 연결",
                "구현 간단, 삭제 용이",
                "추가 메모리 필요"
            ]),
            
            ("개방 주소법 (Open Addressing)", [
                "충돌 시 다른 빈 슬롯 탐색",
                "선형 탐사, 이차 탐사, 더블 해싱",
                "메모리 효율적",
                "삭제 복잡, 클러스터링 문제"
            ])
        ]
        
        for method, characteristics in collision_methods:
            print(f"📌 {method}:")
            for char in characteristics:
                print(f"   • {char}")
            print()
        
        self.examples_run.append("hash_concepts")
    
    def hash_functions_demo(self):
        """해시 함수 비교 시연"""
        print("=== 다양한 해시 함수 비교 ===")
        print()
        
        # 테스트 데이터
        test_keys = ["apple", "banana", "cherry", "date", "elderberry", 
                    "fig", "grape", "honeydew", "kiwi", "lemon"]
        
        table_size = 13  # 소수 크기
        
        print(f"테스트 키: {test_keys}")
        print(f"테이블 크기: {table_size}")
        print()
        
        # 다양한 해시 함수들
        hash_functions = {
            "나머지 방법": lambda key: sum(ord(c) for c in key) % table_size,
            "다항식 방법": lambda key: sum(ord(c) * (31 ** i) for i, c in enumerate(key)) % table_size,
            "FNV-1a": self._fnv1a_hash,
            "djb2": self._djb2_hash
        }
        
        for name, hash_func in hash_functions.items():
            print(f"🔍 {name}:")
            hash_values = []
            
            for key in test_keys:
                if name in ["FNV-1a", "djb2"]:
                    hash_val = hash_func(key, table_size)
                else:
                    hash_val = hash_func(key)
                hash_values.append(hash_val)
                print(f"  {key:12} → {hash_val:2d}")
            
            # 충돌 계산
            unique_values = len(set(hash_values))
            collisions = len(hash_values) - unique_values
            print(f"  충돌 횟수: {collisions}, 분산도: {unique_values}/{len(test_keys)}")
            print()
        
        self.examples_run.append("hash_functions_demo")
    
    def _fnv1a_hash(self, key: str, table_size: int) -> int:
        """FNV-1a 해시 함수"""
        FNV_PRIME = 0x01000193
        FNV_OFFSET_BASIS = 0x811c9dc5
        
        hash_value = FNV_OFFSET_BASIS
        for byte in key.encode():
            hash_value ^= byte
            hash_value = (hash_value * FNV_PRIME) & 0xffffffff
        
        return hash_value % table_size
    
    def _djb2_hash(self, key: str, table_size: int) -> int:
        """djb2 해시 함수"""
        hash_value = 5381
        for char in key:
            hash_value = ((hash_value << 5) + hash_value) + ord(char)
        
        return hash_value % table_size
    
    def chaining_demo(self):
        """체이닝 방식 해시 테이블 시연"""
        print("=== 체이닝 방식 해시 테이블 시연 ===")
        print()
        
        ht = HashTable(initial_capacity=7)  # 작은 크기로 충돌 유도
        
        # 데이터 삽입
        data = [("name", "Alice"), ("age", 25), ("city", "Seoul"), 
                ("job", "Engineer"), ("hobby", "Reading"), ("color", "Blue"),
                ("food", "Pizza"), ("animal", "Cat")]
        
        print("🔄 데이터 삽입 과정:")
        for key, value in data:
            ht.put(key, value)
            print(f"삽입: {key} → {value}")
            if len(ht) <= 4:  # 처음 몇 개만 상세히 보기
                ht.display_distribution()
                print()
        
        print("최종 해시 테이블:")
        ht.display_distribution()
        
        stats = ht.get_stats()
        print(f"\n📊 해시 테이블 통계:")
        print(f"  용량: {stats['capacity']}")
        print(f"  크기: {stats['size']}")
        print(f"  로드 팩터: {stats['load_factor']:.3f}")
        print(f"  빈 버킷: {stats['empty_buckets']}")
        print(f"  최대 체인 길이: {stats['max_chain_length']}")
        print(f"  평균 체인 길이: {stats['avg_chain_length']:.2f}")
        print(f"  충돌 횟수: {stats['collisions']}")
        
        # 조회 테스트
        print(f"\n🔍 조회 테스트:")
        for key in ["name", "age", "unknown"]:
            try:
                value = ht.get(key)
                print(f"  {key} → {value}")
            except KeyError as e:
                print(f"  {key} → {e}")
        
        # 삭제 테스트
        print(f"\n🗑️ 삭제 테스트:")
        ht.delete("hobby")
        print("'hobby' 삭제 후:")
        ht.display_distribution()
        
        print()
        self.examples_run.append("chaining_demo")
    
    def linear_probing_demo(self):
        """선형 탐사 방식 시연"""
        print("=== 선형 탐사 방식 해시 테이블 시연 ===")
        print()
        
        lp_ht = LinearProbingHashTable(initial_capacity=11)
        
        # 충돌을 유도하는 데이터
        data = [(11, "A"), (22, "B"), (33, "C"), (44, "D"), (55, "E")]
        
        print("🔄 선형 탐사 삽입 과정:")
        for key, value in data:
            hash_val = key % lp_ht.capacity
            print(f"삽입: {key} → {value} (해시값: {hash_val})")
            lp_ht.put(key, value)
            
            # 현재 상태 출력
            print("  현재 상태:", end=" ")
            for i in range(lp_ht.capacity):
                if lp_ht.keys[i] is not None and not lp_ht.deleted[i]:
                    print(f"[{i}]:{lp_ht.keys[i]}", end=" ")
                else:
                    print(f"[{i}]:_", end=" ")
            print()
            print()
        
        # 조회 과정 시연
        print("🔍 조회 과정 시연:")
        search_key = 33
        hash_val = search_key % lp_ht.capacity
        print(f"조회: {search_key} (초기 해시값: {hash_val})")
        
        index = hash_val
        steps = 0
        while lp_ht.keys[index] is not None:
            steps += 1
            print(f"  단계 {steps}: 인덱스 {index} → {lp_ht.keys[index]}")
            if lp_ht.keys[index] == search_key and not lp_ht.deleted[index]:
                print(f"  찾음! {steps}번의 탐사로 발견")
                break
            index = (index + 1) % lp_ht.capacity
        
        print()
        self.examples_run.append("linear_probing_demo")
    
    def performance_comparison(self):
        """성능 비교: 해시 테이블 vs 다른 자료구조"""
        print("=== 성능 비교 ===")
        print()
        
        sizes = [1000, 5000, 10000]
        
        for size in sizes:
            print(f"📊 데이터 크기: {size:,}")
            
            # 테스트 데이터 생성
            keys = [f"key_{i:06d}" for i in range(size)]
            values = [f"value_{i}" for i in range(size)]
            random.shuffle(keys)  # 순서 섞기
            
            # 해시 테이블
            ht = HashTable()
            start = time.time()
            for key, value in zip(keys, values):
                ht.put(key, value)
            ht_insert_time = time.time() - start
            
            # 파이썬 딕셔너리 (비교용)
            py_dict = {}
            start = time.time()
            for key, value in zip(keys, values):
                py_dict[key] = value
            dict_insert_time = time.time() - start
            
            # 리스트 (비교용)
            py_list = []
            start = time.time()
            for key, value in zip(keys, values):
                py_list.append((key, value))
            list_insert_time = time.time() - start
            
            print(f"  삽입 시간:")
            print(f"    해시 테이블: {ht_insert_time*1000:.2f}ms")
            print(f"    Python dict: {dict_insert_time*1000:.2f}ms")
            print(f"    Python list: {list_insert_time*1000:.2f}ms")
            
            # 조회 성능 비교
            search_keys = random.sample(keys, min(100, size//10))
            
            # 해시 테이블 조회
            start = time.time()
            for key in search_keys:
                try:
                    ht.get(key)
                except KeyError:
                    pass
            ht_search_time = time.time() - start
            
            # 파이썬 딕셔너리 조회
            start = time.time()
            for key in search_keys:
                _ = py_dict.get(key)
            dict_search_time = time.time() - start
            
            # 리스트 선형 탐색
            start = time.time()
            for key in search_keys:
                for k, v in py_list:
                    if k == key:
                        break
            list_search_time = time.time() - start
            
            print(f"  조회 시간 ({len(search_keys)}회):")
            print(f"    해시 테이블: {ht_search_time*1000:.2f}ms")
            print(f"    Python dict: {dict_search_time*1000:.2f}ms")
            print(f"    Python list: {list_search_time*1000:.2f}ms")
            
            # 해시 테이블 통계
            stats = ht.get_stats()
            print(f"  해시 테이블 상태:")
            print(f"    로드 팩터: {stats['load_factor']:.3f}")
            print(f"    평균 체인 길이: {stats['avg_chain_length']:.2f}")
            print()
        
        self.examples_run.append("performance_comparison")
    
    def real_world_applications(self):
        """실제 응용 예시"""
        print("=== 해시 테이블의 실제 응용 ===")
        print()
        
        applications = [
            ("데이터베이스", [
                "인덱스 구조",
                "조인 연산 최적화",
                "캐싱 시스템"
            ]),
            
            ("웹 개발", [
                "세션 관리",
                "캐시 구현",
                "URL 라우팅"
            ]),
            
            ("컴파일러", [
                "심볼 테이블",
                "변수명 해결",
                "키워드 인식"
            ]),
            
            ("네트워크", [
                "라우팅 테이블",
                "DNS 캐시",
                "NAT 테이블"
            ]),
            
            ("보안", [
                "패스워드 해싱",
                "디지털 서명",
                "무결성 검증"
            ])
        ]
        
        for domain, examples in applications:
            print(f"📌 {domain}:")
            for example in examples:
                print(f"   • {example}")
            print()
        
        # 실제 예시: 단어 빈도 계산
        print("🚀 실제 예시: 단어 빈도 계산기")
        text = """
        해시 테이블은 매우 유용한 자료구조입니다.
        해시 함수를 사용하여 빠른 검색이 가능합니다.
        해시 충돌을 해결하는 방법도 중요합니다.
        해시 테이블의 성능은 해시 함수의 품질에 달려있습니다.
        """
        
        word_freq = self.count_word_frequency(text)
        print("\n단어 빈도:")
        for word, count in sorted(word_freq.items(), key=lambda x: x[1], reverse=True):
            print(f"  '{word}': {count}회")
        
        print()
        
        # LRU 캐시 예시
        print("🚀 실제 예시: LRU 캐시 구현")
        lru_cache = self.create_lru_cache(3)
        
        operations = [
            ("put", 1, "A"), ("put", 2, "B"), ("put", 3, "C"),
            ("get", 2, None), ("put", 4, "D"), ("get", 1, None),
            ("get", 3, None), ("get", 4, None)
        ]
        
        for op, key, value in operations:
            if op == "put":
                lru_cache.put(key, value)
                print(f"PUT({key}, {value}) → 캐시: {lru_cache.get_items()}")
            else:
                try:
                    result = lru_cache.get(key)
                    print(f"GET({key}) → {result} → 캐시: {lru_cache.get_items()}")
                except KeyError:
                    print(f"GET({key}) → 없음 → 캐시: {lru_cache.get_items()}")
        
        print()
        self.examples_run.append("real_world_applications")
    
    def count_word_frequency(self, text: str) -> dict:
        """단어 빈도 계산"""
        word_freq = HashTable()
        
        # 텍스트 전처리
        import re
        words = re.findall(r'\b\w+\b', text.lower())
        
        for word in words:
            try:
                current_count = word_freq.get(word)
                word_freq.put(word, current_count + 1)
            except KeyError:
                word_freq.put(word, 1)
        
        # 딕셔너리로 변환
        result = {}
        for key, value in word_freq.items():
            result[key] = value
        
        return result
    
    def create_lru_cache(self, capacity: int):
        """간단한 LRU 캐시 구현"""
        
        class LRUCache:
            def __init__(self, capacity: int):
                self.capacity = capacity
                self.cache = {}
                self.order = []  # 사용 순서 추적
            
            def get(self, key: Any) -> Any:
                if key in self.cache:
                    # 최근 사용으로 이동
                    self.order.remove(key)
                    self.order.append(key)
                    return self.cache[key]
                else:
                    raise KeyError(f"Key {key} not found")
            
            def put(self, key: Any, value: Any) -> None:
                if key in self.cache:
                    # 기존 키 업데이트
                    self.cache[key] = value
                    self.order.remove(key)
                    self.order.append(key)
                else:
                    # 새 키 추가
                    if len(self.cache) >= self.capacity:
                        # 가장 오래된 항목 제거
                        oldest = self.order.pop(0)
                        del self.cache[oldest]
                    
                    self.cache[key] = value
                    self.order.append(key)
            
            def get_items(self) -> list:
                return [(key, self.cache[key]) for key in self.order]
        
        return LRUCache(capacity)
    
    def advanced_hashing_techniques(self):
        """고급 해싱 기법"""
        print("=== 고급 해싱 기법 ===")
        print()
        
        print("🔧 해시 테이블 최적화 기법:")
        techniques = [
            ("로빈 후드 해싱", "부유한 해시값에서 가난한 해시값으로 재배치"),
            ("쿠쿠 해싱", "두 개의 해시 함수 사용, 최악의 경우도 O(1) 보장"),
            ("일관성 해싱", "분산 시스템에서 노드 추가/제거 시 재해싱 최소화"),
            ("블룸 필터", "메모리 효율적인 집합 멤버십 테스트"),
            ("카운트-민 스케치", "스트림 데이터의 빈도 추정"),
            ("하이퍼로그로그", "고유 원소 개수 추정")
        ]
        
        for technique, description in techniques:
            print(f"📌 {technique}:")
            print(f"   {description}")
            print()
        
        # 블룸 필터 간단 구현 예시
        print("🚀 블룸 필터 간단 예시:")
        bloom_filter = self.create_simple_bloom_filter(100)
        
        # 요소 추가
        words = ["apple", "banana", "cherry"]
        for word in words:
            bloom_filter.add(word)
            print(f"'{word}' 추가")
        
        # 멤버십 테스트
        test_words = ["apple", "banana", "grape", "cherry", "durian"]
        print("\n멤버십 테스트:")
        for word in test_words:
            is_member = bloom_filter.might_contain(word)
            actual = word in words
            status = "✓" if is_member else "✗"
            accuracy = "정확" if is_member == actual else "위양성" if is_member else "정확"
            print(f"  '{word}': {status} ({accuracy})")
        
        print()
        self.examples_run.append("advanced_hashing_techniques")
    
    def create_simple_bloom_filter(self, size: int):
        """간단한 블룸 필터 구현"""
        
        class SimpleBloomFilter:
            def __init__(self, size: int):
                self.size = size
                self.bit_array = [0] * size
            
            def _hash1(self, item: str) -> int:
                return hash(item) % self.size
            
            def _hash2(self, item: str) -> int:
                return hash(item + "salt") % self.size
            
            def add(self, item: str) -> None:
                h1 = self._hash1(item)
                h2 = self._hash2(item)
                self.bit_array[h1] = 1
                self.bit_array[h2] = 1
            
            def might_contain(self, item: str) -> bool:
                h1 = self._hash1(item)
                h2 = self._hash2(item)
                return self.bit_array[h1] == 1 and self.bit_array[h2] == 1
        
        return SimpleBloomFilter(size)
    
    def run_all_examples(self):
        """모든 예시 실행"""
        print("🚀 데이터 구조와 알고리즘 3단계: 응용 - 해시 테이블과 해싱")
        print("=" * 65)
        
        self.hash_concepts()
        self.hash_functions_demo()
        self.chaining_demo()
        self.linear_probing_demo()
        self.performance_comparison()
        self.real_world_applications()
        self.advanced_hashing_techniques()
        
        print("=" * 65)
        print(f"완료된 예시들: {', '.join(self.examples_run)}")
        print("🎉 해시 테이블과 해싱 학습을 완료했습니다!")
        print()
        print("🔑 학습 요약:")
        print("- 해시 테이블: 평균 O(1) 성능의 키-값 저장소")
        print("- 체이닝: 충돌 처리 간단, 메모리 오버헤드")
        print("- 개방 주소법: 메모리 효율적, 구현 복잡")
        print("- 응용: 데이터베이스, 캐시, 컴파일러 등")
        print()
        print("🚀 다음 학습 내용:")
        print("- 고급 정렬 알고리즘 (퀵, 머지, 힙 정렬)")
        print("- 그래프 기초와 탐색 알고리즘")


if __name__ == "__main__":
    # 메인 실행부
    analyzer = HashAnalyzer()
    analyzer.run_all_examples()
    
    print("\n🎯 실습 과제:")
    print("1. 이차 탐사(Quadratic Probing) 해시 테이블 구현")
    print("2. 더블 해싱(Double Hashing) 구현")
    print("3. 일관성 해싱(Consistent Hashing) 구현")
    print("4. 분산 해시 테이블 시뮬레이터 구현")