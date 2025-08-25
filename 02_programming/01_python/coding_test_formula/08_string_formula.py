"""
코딩테스트 공식집 - 8. 문자열 처리 패턴 공식
String Processing Pattern Formula for Coding Tests
"""

from collections import Counter, defaultdict
from typing import List, Dict, Set, Tuple, Optional
import re


class StringFormula:
    """문자열 처리 공식"""
    
    @staticmethod
    def string_pattern_detection(problem: str) -> dict:
        """문자열 문제 패턴 감지"""
        patterns = {
            "팰린드롬": "회문 검사 알고리즘",
            "부분 문자열": "슬라이딩 윈도우 또는 DP",
            "아나그램": "문자 개수 비교 (Counter)",
            "접두사": "Trie 또는 문자열 매칭",
            "접미사": "접미사 배열",
            "패턴 매칭": "KMP, 라빈-카프",
            "최장 공통": "LCS 알고리즘",
            "편집 거리": "편집 거리 DP",
            "문자 빈도": "해시맵 (Counter)",
            "정규식": "re 모듈",
            "문자열 변환": "DFS/BFS"
        }
        
        detected = []
        for pattern, solution in patterns.items():
            if pattern in problem:
                detected.append((pattern, solution))
        
        return {
            "patterns": detected,
            "recommended": "문자열 특성에 맞는 자료구조와 알고리즘 선택"
        }


class BasicStringPatterns:
    """기본 문자열 패턴"""
    
    @staticmethod
    def palindrome_check():
        """팰린드롬 검사"""
        print("\n🔄 팰린드롬 검사")
        print("-" * 40)
        
        def is_palindrome_simple(s: str) -> bool:
            """단순 비교"""
            return s == s[::-1]
        
        def is_palindrome_two_pointer(s: str) -> bool:
            """투 포인터"""
            left, right = 0, len(s) - 1
            while left < right:
                if s[left] != s[right]:
                    return False
                left += 1
                right -= 1
            return True
        
        def is_palindrome_alphanumeric(s: str) -> bool:
            """영숫자만 고려한 팰린드롬"""
            cleaned = ''.join(c.lower() for c in s if c.isalnum())
            return cleaned == cleaned[::-1]
        
        def longest_palindrome_substring(s: str) -> str:
            """가장 긴 팰린드롬 부분 문자열"""
            def expand_center(left: int, right: int) -> str:
                while left >= 0 and right < len(s) and s[left] == s[right]:
                    left -= 1
                    right += 1
                return s[left + 1:right]
            
            longest = ""
            for i in range(len(s)):
                # 홀수 길이 팰린드롬
                odd_palindrome = expand_center(i, i)
                # 짝수 길이 팰린드롬
                even_palindrome = expand_center(i, i + 1)
                
                current_longest = odd_palindrome if len(odd_palindrome) > len(even_palindrome) else even_palindrome
                if len(current_longest) > len(longest):
                    longest = current_longest
            
            return longest
        
        test_strings = ["racecar", "hello", "A man a plan a canal Panama"]
        
        for s in test_strings:
            simple = is_palindrome_simple(s)
            two_ptr = is_palindrome_two_pointer(s)
            alpha_only = is_palindrome_alphanumeric(s)
            longest = longest_palindrome_substring(s)
            
            print(f"'{s}':")
            print(f"  단순 검사: {simple}")
            print(f"  투 포인터: {two_ptr}")
            print(f"  영숫자만: {alpha_only}")
            print(f"  가장 긴 팰린드롬: '{longest}'")
        
        return longest_palindrome_substring("babad")
    
    @staticmethod
    def anagram_detection():
        """아나그램 검출"""
        print("\n🔀 아나그램 검출")
        print("-" * 40)
        
        def is_anagram(s1: str, s2: str) -> bool:
            """두 문자열이 아나그램인지 검사"""
            return Counter(s1) == Counter(s2)
        
        def is_anagram_sorted(s1: str, s2: str) -> bool:
            """정렬을 이용한 아나그램 검사"""
            return sorted(s1) == sorted(s2)
        
        def group_anagrams(words: List[str]) -> List[List[str]]:
            """아나그램끼리 그룹핑"""
            groups = defaultdict(list)
            
            for word in words:
                # 정렬된 문자열을 키로 사용
                key = ''.join(sorted(word))
                groups[key].append(word)
            
            return list(groups.values())
        
        def find_anagrams(s: str, p: str) -> List[int]:
            """문자열 s에서 p의 아나그램인 부분 문자열의 시작 인덱스들"""
            if len(p) > len(s):
                return []
            
            p_count = Counter(p)
            window_count = Counter()
            result = []
            
            for i in range(len(s)):
                # 윈도우에 문자 추가
                window_count[s[i]] += 1
                
                # 윈도우 크기가 p보다 크면 왼쪽 제거
                if i >= len(p):
                    left_char = s[i - len(p)]
                    window_count[left_char] -= 1
                    if window_count[left_char] == 0:
                        del window_count[left_char]
                
                # 아나그램 확인
                if window_count == p_count:
                    result.append(i - len(p) + 1)
            
            return result
        
        # 기본 아나그램 검사
        pairs = [("listen", "silent"), ("hello", "world"), ("anagram", "nagaram")]
        for s1, s2 in pairs:
            result = is_anagram(s1, s2)
            print(f"'{s1}' & '{s2}': {result}")
        
        # 아나그램 그룹핑
        words = ["eat", "tea", "tan", "ate", "nat", "bat"]
        groups = group_anagrams(words)
        print(f"\\n아나그램 그룹: {groups}")
        
        # 아나그램 인덱스 찾기
        s = "abab"
        p = "ab"
        indices = find_anagrams(s, p)
        print(f"\\n'{s}'에서 '{p}'의 아나그램 인덱스: {indices}")
        
        return groups
    
    @staticmethod
    def substring_problems():
        """부분 문자열 문제"""
        print("\n📐 부분 문자열 문제")
        print("-" * 40)
        
        def longest_substring_without_repeat(s: str) -> int:
            """중복 없는 가장 긴 부분 문자열"""
            char_index = {}
            max_length = 0
            start = 0
            
            for end in range(len(s)):
                if s[end] in char_index and char_index[s[end]] >= start:
                    start = char_index[s[end]] + 1
                
                char_index[s[end]] = end
                max_length = max(max_length, end - start + 1)
            
            return max_length
        
        def min_window_substring(s: str, t: str) -> str:
            """t의 모든 문자를 포함하는 s의 최소 윈도우"""
            if len(t) > len(s):
                return ""
            
            t_count = Counter(t)
            required = len(t_count)
            formed = 0
            window_counts = {}
            
            left = right = 0
            ans = float('inf'), None, None
            
            while right < len(s):
                char = s[right]
                window_counts[char] = window_counts.get(char, 0) + 1
                
                if char in t_count and window_counts[char] == t_count[char]:
                    formed += 1
                
                while left <= right and formed == required:
                    char = s[left]
                    
                    if right - left + 1 < ans[0]:
                        ans = (right - left + 1, left, right)
                    
                    window_counts[char] -= 1
                    if char in t_count and window_counts[char] < t_count[char]:
                        formed -= 1
                    
                    left += 1
                
                right += 1
            
            return "" if ans[0] == float('inf') else s[ans[1]:ans[2] + 1]
        
        def all_substrings(s: str) -> List[str]:
            """모든 부분 문자열 생성"""
            substrings = []
            for i in range(len(s)):
                for j in range(i + 1, len(s) + 1):
                    substrings.append(s[i:j])
            return substrings
        
        # 테스트
        test_string = "abcabcbb"
        max_unique = longest_substring_without_repeat(test_string)
        print(f"'{test_string}'에서 중복 없는 최장 부분 문자열 길이: {max_unique}")
        
        s, t = "ADOBECODEBANC", "ABC"
        min_window = min_window_substring(s, t)
        print(f"'{s}'에서 '{t}'를 포함하는 최소 윈도우: '{min_window}'")
        
        small_string = "abc"
        all_subs = all_substrings(small_string)
        print(f"'{small_string}'의 모든 부분 문자열: {all_subs}")
        
        return max_unique


class AdvancedStringPatterns:
    """고급 문자열 패턴"""
    
    @staticmethod
    def string_matching():
        """문자열 매칭 알고리즘"""
        print("\n🔍 문자열 매칭 알고리즘")
        print("-" * 40)
        
        def naive_search(text: str, pattern: str) -> List[int]:
            """순진한 문자열 검색 - O(nm)"""
            positions = []
            for i in range(len(text) - len(pattern) + 1):
                if text[i:i + len(pattern)] == pattern:
                    positions.append(i)
            return positions
        
        def kmp_search(text: str, pattern: str) -> List[int]:
            """KMP 알고리즘 - O(n + m)"""
            def compute_lps(pattern):
                """Longest Proper Prefix which is also Suffix"""
                lps = [0] * len(pattern)
                length = 0
                i = 1
                
                while i < len(pattern):
                    if pattern[i] == pattern[length]:
                        length += 1
                        lps[i] = length
                        i += 1
                    else:
                        if length != 0:
                            length = lps[length - 1]
                        else:
                            lps[i] = 0
                            i += 1
                
                return lps
            
            if not pattern:
                return []
            
            lps = compute_lps(pattern)
            positions = []
            
            i = j = 0
            while i < len(text):
                if pattern[j] == text[i]:
                    i += 1
                    j += 1
                
                if j == len(pattern):
                    positions.append(i - j)
                    j = lps[j - 1]
                elif i < len(text) and pattern[j] != text[i]:
                    if j != 0:
                        j = lps[j - 1]
                    else:
                        i += 1
            
            return positions
        
        def rabin_karp_search(text: str, pattern: str, prime: int = 101) -> List[int]:
            """라빈-카프 알고리즘 - 평균 O(n + m)"""
            def hash_value(s, prime):
                h = 0
                for char in s:
                    h = (h * 256 + ord(char)) % prime
                return h
            
            if len(pattern) > len(text):
                return []
            
            positions = []
            pattern_hash = hash_value(pattern, prime)
            text_hash = hash_value(text[:len(pattern)], prime)
            
            # 첫 번째 윈도우 검사
            if pattern_hash == text_hash and text[:len(pattern)] == pattern:
                positions.append(0)
            
            # 롤링 해시
            h = pow(256, len(pattern) - 1) % prime
            for i in range(len(pattern), len(text)):
                # 이전 문자 제거하고 새 문자 추가
                text_hash = (256 * (text_hash - ord(text[i - len(pattern)]) * h) + ord(text[i])) % prime
                
                if pattern_hash == text_hash and text[i - len(pattern) + 1:i + 1] == pattern:
                    positions.append(i - len(pattern) + 1)
            
            return positions
        
        # 테스트
        text = "ABABDABACDABABCABCABCABCABC"
        pattern = "ABABCABCABCABC"
        
        naive_result = naive_search(text, pattern)
        kmp_result = kmp_search(text, pattern)
        rk_result = rabin_karp_search(text, pattern)
        
        print(f"텍스트: {text}")
        print(f"패턴: {pattern}")
        print(f"순진한 검색: {naive_result}")
        print(f"KMP 검색: {kmp_result}")
        print(f"라빈-카프 검색: {rk_result}")
        
        return kmp_result
    
    @staticmethod
    def edit_distance():
        """편집 거리"""
        print("\n✏️ 편집 거리 (레벤슈타인 거리)")
        print("-" * 40)
        
        def edit_distance_dp(word1: str, word2: str) -> int:
            """동적 계획법으로 편집 거리 계산"""
            m, n = len(word1), len(word2)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            
            # 초기화
            for i in range(m + 1):
                dp[i][0] = i  # word1[0:i] → ""
            for j in range(n + 1):
                dp[0][j] = j  # "" → word2[0:j]
            
            # DP 채우기
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if word1[i - 1] == word2[j - 1]:
                        dp[i][j] = dp[i - 1][j - 1]  # 일치하면 비용 없음
                    else:
                        dp[i][j] = 1 + min(
                            dp[i - 1][j],      # 삭제
                            dp[i][j - 1],      # 삽입
                            dp[i - 1][j - 1]   # 교체
                        )
            
            return dp[m][n]
        
        def edit_distance_operations(word1: str, word2: str) -> List[str]:
            """편집 연산 과정도 반환"""
            m, n = len(word1), len(word2)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            
            for i in range(m + 1):
                dp[i][0] = i
            for j in range(n + 1):
                dp[0][j] = j
            
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if word1[i - 1] == word2[j - 1]:
                        dp[i][j] = dp[i - 1][j - 1]
                    else:
                        dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
            
            # 역추적으로 연산 찾기
            operations = []
            i, j = m, n
            
            while i > 0 or j > 0:
                if i > 0 and j > 0 and word1[i - 1] == word2[j - 1]:
                    i -= 1
                    j -= 1
                elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
                    operations.append(f"교체: '{word1[i - 1]}' → '{word2[j - 1]}'")
                    i -= 1
                    j -= 1
                elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
                    operations.append(f"삭제: '{word1[i - 1]}'")
                    i -= 1
                elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
                    operations.append(f"삽입: '{word2[j - 1]}'")
                    j -= 1
            
            return operations[::-1]
        
        # 테스트
        pairs = [("horse", "ros"), ("intention", "execution")]
        
        for word1, word2 in pairs:
            distance = edit_distance_dp(word1, word2)
            operations = edit_distance_operations(word1, word2)
            
            print(f"'{word1}' → '{word2}':")
            print(f"  편집 거리: {distance}")
            print(f"  연산 과정: {operations}")
        
        return distance
    
    @staticmethod
    def trie_implementation():
        """트라이 (접두사 트리) 구현"""
        print("\n🌲 트라이 (접두사 트리)")
        print("-" * 40)
        
        class TrieNode:
            def __init__(self):
                self.children = {}
                self.is_end_of_word = False
        
        class Trie:
            def __init__(self):
                self.root = TrieNode()
            
            def insert(self, word: str):
                """단어 삽입"""
                node = self.root
                for char in word:
                    if char not in node.children:
                        node.children[char] = TrieNode()
                    node = node.children[char]
                node.is_end_of_word = True
            
            def search(self, word: str) -> bool:
                """단어 검색"""
                node = self.root
                for char in word:
                    if char not in node.children:
                        return False
                    node = node.children[char]
                return node.is_end_of_word
            
            def starts_with(self, prefix: str) -> bool:
                """접두사로 시작하는 단어가 있는지"""
                node = self.root
                for char in prefix:
                    if char not in node.children:
                        return False
                    node = node.children[char]
                return True
            
            def words_with_prefix(self, prefix: str) -> List[str]:
                """접두사로 시작하는 모든 단어"""
                node = self.root
                for char in prefix:
                    if char not in node.children:
                        return []
                    node = node.children[char]
                
                words = []
                self._collect_words(node, prefix, words)
                return words
            
            def _collect_words(self, node: TrieNode, prefix: str, words: List[str]):
                """재귀적으로 단어 수집"""
                if node.is_end_of_word:
                    words.append(prefix)
                
                for char, child_node in node.children.items():
                    self._collect_words(child_node, prefix + char, words)
        
        # 사용 예제
        trie = Trie()
        words = ["apple", "app", "apricot", "banana", "band", "bandana"]
        
        print("삽입할 단어:", words)
        for word in words:
            trie.insert(word)
        
        # 검색 테스트
        search_words = ["app", "apple", "application"]
        for word in search_words:
            found = trie.search(word)
            print(f"'{word}' 검색: {found}")
        
        # 접두사 테스트
        prefixes = ["app", "ban", "cat"]
        for prefix in prefixes:
            has_prefix = trie.starts_with(prefix)
            words_with_prefix = trie.words_with_prefix(prefix)
            print(f"접두사 '{prefix}': 존재={has_prefix}, 단어들={words_with_prefix}")
        
        return trie


class StringUtilities:
    """문자열 유틸리티"""
    
    @staticmethod
    def string_transformations():
        """문자열 변환"""
        print("\n🔄 문자열 변환")
        print("-" * 40)
        
        def to_camel_case(s: str) -> str:
            """케밥케이스를 카멜케이스로"""
            components = s.split('-')
            return components[0] + ''.join(x.title() for x in components[1:])
        
        def to_snake_case(s: str) -> str:
            """카멜케이스를 스네이크케이스로"""
            result = []
            for char in s:
                if char.isupper():
                    result.append('_' + char.lower())
                else:
                    result.append(char)
            return ''.join(result).lstrip('_')
        
        def reverse_words(s: str) -> str:
            """단어 순서 뒤집기"""
            return ' '.join(s.split()[::-1])
        
        def compress_string(s: str) -> str:
            """연속 문자 압축"""
            if not s:
                return ""
            
            result = []
            count = 1
            prev_char = s[0]
            
            for i in range(1, len(s)):
                if s[i] == prev_char:
                    count += 1
                else:
                    result.append(prev_char + (str(count) if count > 1 else ''))
                    prev_char = s[i]
                    count = 1
            
            result.append(prev_char + (str(count) if count > 1 else ''))
            return ''.join(result)
        
        # 테스트
        transformations = [
            ("hello-world-example", "케밥 → 카멜", to_camel_case),
            ("helloWorldExample", "카멜 → 스네이크", to_snake_case),
            ("hello world python", "단어 순서 뒤집기", reverse_words),
            ("aaabbbcccdddeeefffaaa", "문자열 압축", compress_string)
        ]
        
        for original, description, func in transformations:
            result = func(original)
            print(f"{description}: '{original}' → '{result}'")
        
        return compress_string("aaabbbcccdddeeefffaaa")
    
    @staticmethod
    def regex_patterns():
        """정규식 패턴"""
        print("\n🔣 정규식 패턴")
        print("-" * 40)
        
        def validate_email(email: str) -> bool:
            """이메일 유효성 검사"""
            pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
            return re.match(pattern, email) is not None
        
        def validate_phone(phone: str) -> bool:
            """전화번호 유효성 검사"""
            pattern = r'^(\+\d{1,3}[- ]?)?\d{10}$'
            return re.match(pattern, phone.replace('-', '').replace(' ', '')) is not None
        
        def extract_numbers(text: str) -> List[str]:
            """텍스트에서 숫자 추출"""
            pattern = r'\d+'
            return re.findall(pattern, text)
        
        def extract_urls(text: str) -> List[str]:
            """텍스트에서 URL 추출"""
            pattern = r'https?://[^\s<>"{}|\\^`[\]]*'
            return re.findall(pattern, text)
        
        def replace_multiple_spaces(text: str) -> str:
            """연속 공백을 하나로"""
            return re.sub(r'\s+', ' ', text).strip()
        
        # 테스트
        test_cases = [
            ("user@example.com", "이메일", validate_email),
            ("invalid-email", "이메일", validate_email),
            ("010-1234-5678", "전화번호", validate_phone),
            ("123-456-7890", "전화번호", validate_phone)
        ]
        
        for test_input, test_type, validator in test_cases:
            result = validator(test_input)
            print(f"{test_type} '{test_input}': {result}")
        
        text_sample = "Call me at 123-456-7890 or visit https://example.com for more info. Price: $299."
        numbers = extract_numbers(text_sample)
        urls = extract_urls(text_sample)
        
        print(f"\\n텍스트에서 추출:")
        print(f"  원본: {text_sample}")
        print(f"  숫자: {numbers}")
        print(f"  URL: {urls}")
        
        messy_text = "This    has     multiple   spaces."
        clean_text = replace_multiple_spaces(messy_text)
        print(f"  공백 정리: '{messy_text}' → '{clean_text}'")
        
        return clean_text


def demonstrate_string_formula():
    """문자열 처리 공식 시연"""
    
    print("=" * 80)
    print("코딩테스트 문자열 처리 패턴 공식")
    print("=" * 80)
    
    formula = StringFormula()
    
    # 1. 문자열 패턴 감지
    print("\n1. 문자열 문제 패턴 감지")
    print("-" * 60)
    
    test_problems = [
        "주어진 문자열이 팰린드롬인지 확인하세요",
        "두 문자열이 아나그램인지 판별하세요",
        "문자열에서 특정 패턴을 찾는 알고리즘을 구현하세요",
        "가장 긴 공통 부분 문자열을 찾으세요"
    ]
    
    for problem in test_problems:
        result = formula.string_pattern_detection(problem)
        print(f"\n문제: {problem}")
        print(f"  감지된 패턴: {result['patterns']}")
        print(f"  추천: {result['recommended']}")
    
    # 2. 기본 문자열 패턴
    print("\n2. 기본 문자열 패턴")
    print("-" * 60)
    
    basic = BasicStringPatterns()
    basic.palindrome_check()
    basic.anagram_detection()
    basic.substring_problems()
    
    # 3. 고급 문자열 패턴
    print("\n3. 고급 문자열 패턴")
    print("-" * 60)
    
    advanced = AdvancedStringPatterns()
    advanced.string_matching()
    advanced.edit_distance()
    advanced.trie_implementation()
    
    # 4. 문자열 유틸리티
    print("\n4. 문자열 유틸리티")
    print("-" * 60)
    
    utils = StringUtilities()
    utils.string_transformations()
    utils.regex_patterns()
    
    # 5. 실전 팁
    print("\n5. 문자열 처리 실전 팁")
    print("-" * 60)
    print("""
    ✅ 팰린드롬 → 투 포인터 또는 문자열 뒤집기
    ✅ 아나그램 → Counter 또는 정렬 비교
    ✅ 부분 문자열 → 슬라이딩 윈도우
    ✅ 패턴 매칭 → KMP (효율) 또는 내장함수 (구현 간단)
    ✅ 편집 거리 → DP (2차원 테이블)
    ✅ 접두사 검색 → Trie 자료구조
    ✅ 문자 빈도 → collections.Counter
    ✅ 정규식 → re 모듈 적극 활용
    ✅ 문자열 변환 → split, join, replace 조합
    """)


if __name__ == "__main__":
    demonstrate_string_formula()