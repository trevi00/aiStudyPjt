"""
코딩테스트 공식집 - 9. 수학/정수론 공식
Mathematics and Number Theory Formula for Coding Tests
"""

import math
from typing import List, Tuple, Dict, Set
from collections import defaultdict


class MathFormula:
    """수학/정수론 공식 모음"""
    
    @staticmethod
    def identify_math_problem(description: str) -> dict:
        """수학 문제 유형 식별"""
        patterns = {
            "소수": "에라토스테네스의 체, 소수 판별",
            "최대공약수": "유클리드 호제법",
            "최소공배수": "GCD를 이용한 LCM",
            "조합": "nCr 계산, DP 또는 팩토리얼",
            "순열": "nPr 계산",
            "피보나치": "DP 또는 행렬 거듭제곱",
            "거듭제곱": "분할정복, 모듈러 지수",
            "약수": "약수 개수, 약수 합",
            "진법": "진법 변환",
            "기하": "좌표, 거리, 넓이 계산"
        }
        
        detected = []
        for pattern, method in patterns.items():
            if pattern in description:
                detected.append((pattern, method))
        
        return {
            "patterns": detected,
            "recommendation": "수학적 성질과 공식 활용"
        }


class BasicMath:
    """기본 수학 연산"""
    
    @staticmethod
    def gcd_lcm():
        """최대공약수와 최소공배수"""
        print("\n🔢 최대공약수(GCD)와 최소공배수(LCM)")
        print("-" * 40)
        
        def gcd(a: int, b: int) -> int:
            """유클리드 호제법"""
            while b:
                a, b = b, a % b
            return a
        
        def extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
            """확장 유클리드 호제법 - ax + by = gcd(a,b)의 해 구하기"""
            if b == 0:
                return a, 1, 0
            
            gcd_val, x1, y1 = extended_gcd(b, a % b)
            x = y1
            y = x1 - (a // b) * y1
            
            return gcd_val, x, y
        
        def lcm(a: int, b: int) -> int:
            """최소공배수"""
            return a * b // gcd(a, b)
        
        def gcd_multiple(numbers: List[int]) -> int:
            """여러 수의 최대공약수"""
            result = numbers[0]
            for i in range(1, len(numbers)):
                result = gcd(result, numbers[i])
            return result
        
        def lcm_multiple(numbers: List[int]) -> int:
            """여러 수의 최소공배수"""
            result = numbers[0]
            for i in range(1, len(numbers)):
                result = lcm(result, numbers[i])
            return result
        
        # 테스트
        test_pairs = [(48, 18), (17, 13), (100, 25)]
        
        for a, b in test_pairs:
            g = gcd(a, b)
            l = lcm(a, b)
            gcd_val, x, y = extended_gcd(a, b)
            
            print(f"gcd({a}, {b}) = {g}")
            print(f"lcm({a}, {b}) = {l}")
            print(f"확장: {a}×{x} + {b}×{y} = {gcd_val}")
            print()
        
        numbers = [12, 18, 24]
        multi_gcd = gcd_multiple(numbers)
        multi_lcm = lcm_multiple(numbers)
        print(f"gcd{numbers} = {multi_gcd}")
        print(f"lcm{numbers} = {multi_lcm}")
        
        return g, l
    
    @staticmethod
    def prime_numbers():
        """소수 관련 알고리즘"""
        print("\n🔍 소수 관련 알고리즘")
        print("-" * 40)
        
        def is_prime_simple(n: int) -> bool:
            """단순한 소수 판별"""
            if n < 2:
                return False
            for i in range(2, int(n**0.5) + 1):
                if n % i == 0:
                    return False
            return True
        
        def sieve_of_eratosthenes(limit: int) -> List[bool]:
            """에라토스테네스의 체"""
            is_prime = [True] * (limit + 1)
            is_prime[0] = is_prime[1] = False
            
            for i in range(2, int(limit**0.5) + 1):
                if is_prime[i]:
                    for j in range(i*i, limit + 1, i):
                        is_prime[j] = False
            
            return is_prime
        
        def prime_factorization(n: int) -> Dict[int, int]:
            """소인수분해"""
            factors = defaultdict(int)
            d = 2
            
            while d * d <= n:
                while n % d == 0:
                    factors[d] += 1
                    n //= d
                d += 1
            
            if n > 1:
                factors[n] += 1
            
            return dict(factors)
        
        def prime_factors_list(n: int) -> List[int]:
            """소인수 리스트"""
            factors = []
            d = 2
            
            while d * d <= n:
                while n % d == 0:
                    factors.append(d)
                    n //= d
                d += 1
            
            if n > 1:
                factors.append(n)
            
            return factors
        
        def count_primes(n: int) -> int:
            """n 이하의 소수 개수"""
            if n < 2:
                return 0
            
            is_prime = sieve_of_eratosthenes(n)
            return sum(is_prime)
        
        # 테스트
        print("소수 판별:")
        test_numbers = [2, 17, 25, 97, 100]
        for num in test_numbers:
            result = is_prime_simple(num)
            print(f"  {num}: {'소수' if result else '합성수'}")
        
        print(f"\\n100 이하 소수 개수: {count_primes(100)}")
        
        print("\\n소인수분해:")
        factor_test = [12, 60, 97, 100]
        for num in factor_test:
            factors = prime_factorization(num)
            factors_list = prime_factors_list(num)
            print(f"  {num} = {factors} = {' × '.join(map(str, factors_list))}")
        
        return count_primes(100)
    
    @staticmethod
    def modular_arithmetic():
        """모듈러 연산"""
        print("\n⚡ 모듈러 연산")
        print("-" * 40)
        
        def mod_pow(base: int, exp: int, mod: int) -> int:
            """모듈러 거듭제곱 - O(log exp)"""
            result = 1
            base = base % mod
            
            while exp > 0:
                if exp % 2 == 1:
                    result = (result * base) % mod
                exp = exp >> 1
                base = (base * base) % mod
            
            return result
        
        def mod_inverse(a: int, mod: int) -> int:
            """모듈러 역원 (페르마의 소정리 이용, mod는 소수)"""
            return mod_pow(a, mod - 2, mod)
        
        def chinese_remainder_theorem(remainders: List[int], moduli: List[int]) -> int:
            """중국인의 나머지 정리"""
            def gcd_extended(a, b):
                if b == 0:
                    return a, 1, 0
                gcd_val, x1, y1 = gcd_extended(b, a % b)
                x = y1
                y = x1 - (a // b) * y1
                return gcd_val, x, y
            
            total = 0
            prod = 1
            for m in moduli:
                prod *= m
            
            for r, m in zip(remainders, moduli):
                p = prod // m
                _, inv, _ = gcd_extended(p, m)
                total += r * inv * p
            
            return total % prod
        
        # 테스트
        print("모듈러 거듭제곱:")
        test_cases = [(2, 10, 1000), (3, 4, 7), (5, 100, 13)]
        for base, exp, mod in test_cases:
            result = mod_pow(base, exp, mod)
            print(f"  {base}^{exp} mod {mod} = {result}")
        
        print("\\n모듈러 역원 (mod 7):")
        for i in range(1, 7):
            inv = mod_inverse(i, 7)
            verification = (i * inv) % 7
            print(f"  {i}의 역원: {inv} (검증: {i}×{inv} ≡ {verification} mod 7)")
        
        # 중국인의 나머지 정리
        remainders = [2, 3, 2]
        moduli = [3, 5, 7]
        crt_result = chinese_remainder_theorem(remainders, moduli)
        print(f"\\n중국인의 나머지 정리:")
        print(f"  x ≡ 2 (mod 3), x ≡ 3 (mod 5), x ≡ 2 (mod 7)")
        print(f"  해: x = {crt_result}")
        
        return crt_result


class Combinatorics:
    """조합론"""
    
    @staticmethod
    def combinations_permutations():
        """조합과 순열"""
        print("\n🎲 조합과 순열")
        print("-" * 40)
        
        def factorial(n: int) -> int:
            """팩토리얼"""
            if n <= 1:
                return 1
            result = 1
            for i in range(2, n + 1):
                result *= i
            return result
        
        def combination(n: int, r: int) -> int:
            """조합 nCr"""
            if r > n or r < 0:
                return 0
            if r == 0 or r == n:
                return 1
            
            # 효율을 위해 r = min(r, n-r)
            r = min(r, n - r)
            
            result = 1
            for i in range(r):
                result = result * (n - i) // (i + 1)
            
            return result
        
        def permutation(n: int, r: int) -> int:
            """순열 nPr"""
            if r > n or r < 0:
                return 0
            
            result = 1
            for i in range(n, n - r, -1):
                result *= i
            
            return result
        
        def combination_with_repetition(n: int, r: int) -> int:
            """중복조합 nHr = C(n+r-1, r)"""
            return combination(n + r - 1, r)
        
        def pascals_triangle(n: int) -> List[List[int]]:
            """파스칼의 삼각형 (조합 테이블)"""
            triangle = []
            for i in range(n + 1):
                row = [1]
                for j in range(1, i):
                    row.append(triangle[i-1][j-1] + triangle[i-1][j])
                if i > 0:
                    row.append(1)
                triangle.append(row)
            
            return triangle
        
        def derangement(n: int) -> int:
            """완전순열 (derangement) - 모든 원소가 원래 위치에 없는 순열"""
            if n == 0:
                return 1
            if n == 1:
                return 0
            if n == 2:
                return 1
            
            # D(n) = (n-1) * [D(n-1) + D(n-2)]
            dp = [0] * (n + 1)
            dp[0] = 1
            dp[1] = 0
            dp[2] = 1
            
            for i in range(3, n + 1):
                dp[i] = (i - 1) * (dp[i-1] + dp[i-2])
            
            return dp[n]
        
        # 테스트
        print("팩토리얼:")
        for i in range(6):
            print(f"  {i}! = {factorial(i)}")
        
        print("\\n조합과 순열:")
        test_cases = [(5, 2), (8, 3), (10, 0)]
        for n, r in test_cases:
            c = combination(n, r)
            p = permutation(n, r)
            h = combination_with_repetition(n, r)
            print(f"  C({n}, {r}) = {c}, P({n}, {r}) = {p}, H({n}, {r}) = {h}")
        
        print("\\n파스칼 삼각형 (5단):")
        triangle = pascals_triangle(5)
        for i, row in enumerate(triangle):
            spaces = "  " * (5 - i)
            numbers = "    ".join(f"{x:2d}" for x in row)
            print(f"{spaces}{numbers}")
        
        print("\\n완전순열:")
        for i in range(6):
            d = derangement(i)
            print(f"  D({i}) = {d}")
        
        return triangle
    
    @staticmethod
    def probability_counting():
        """확률과 경우의 수"""
        print("\n🎯 확률과 경우의 수")
        print("-" * 40)
        
        def catalan_number(n: int) -> int:
            """카탈란 수 - C_n = (2n)! / ((n+1)! * n!)"""
            if n <= 1:
                return 1
            
            # DP로 계산
            catalan = [0] * (n + 1)
            catalan[0] = catalan[1] = 1
            
            for i in range(2, n + 1):
                for j in range(i):
                    catalan[i] += catalan[j] * catalan[i-1-j]
            
            return catalan[n]
        
        def stirling_second_kind(n: int, k: int) -> int:
            """제2종 스털링 수 - n개 원소를 k개 비어있지 않은 부분집합으로 분할"""
            if n == 0 and k == 0:
                return 1
            if n == 0 or k == 0 or k > n:
                return 0
            if k == 1 or k == n:
                return 1
            
            # DP 테이블
            dp = [[0] * (k + 1) for _ in range(n + 1)]
            
            # 기저 조건
            for i in range(n + 1):
                dp[i][0] = 0
            for j in range(k + 1):
                dp[0][j] = 0
            dp[0][0] = 1
            
            # DP 점화식: S(n,k) = k*S(n-1,k) + S(n-1,k-1)
            for i in range(1, n + 1):
                for j in range(1, min(i + 1, k + 1)):
                    if j == 1 or j == i:
                        dp[i][j] = 1
                    else:
                        dp[i][j] = j * dp[i-1][j] + dp[i-1][j-1]
            
            return dp[n][k]
        
        def bell_number(n: int) -> int:
            """벨 수 - n개 원소 집합의 분할 방법 수"""
            if n == 0:
                return 1
            
            # 벨 삼각형 이용
            bell = [[0 for _ in range(n + 1)] for _ in range(n + 1)]
            bell[0][0] = 1
            
            for i in range(1, n + 1):
                bell[i][0] = bell[i-1][i-1]
                for j in range(1, i + 1):
                    bell[i][j] = bell[i-1][j-1] + bell[i][j-1]
            
            return bell[n][0]
        
        def fibonacci_counting(n: int) -> int:
            """피보나치 수 (계산 문제에서 자주 등장)"""
            if n <= 1:
                return n
            
            a, b = 0, 1
            for _ in range(2, n + 1):
                a, b = b, a + b
            
            return b
        
        # 테스트
        print("카탈란 수 (올바른 괄호 쌍의 개수 등):")
        for i in range(6):
            cat = catalan_number(i)
            print(f"  C_{i} = {cat}")
        
        print("\\n제2종 스털링 수:")
        for n in range(1, 5):
            stirling_row = []
            for k in range(1, n + 1):
                s = stirling_second_kind(n, k)
                stirling_row.append(str(s))
            print(f"  S({n}, k) = [{', '.join(stirling_row)}]")
        
        print("\\n벨 수:")
        for i in range(6):
            bell = bell_number(i)
            print(f"  B_{i} = {bell}")
        
        print("\\n피보나치 수:")
        fib_sequence = []
        for i in range(10):
            fib = fibonacci_counting(i)
            fib_sequence.append(str(fib))
        print(f"  F_n = [{', '.join(fib_sequence)}]")
        
        return catalan_number(5)


class Geometry:
    """기하학"""
    
    @staticmethod
    def coordinate_geometry():
        """좌표 기하"""
        print("\n📐 좌표 기하")
        print("-" * 40)
        
        def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
            """두 점 사이의 거리"""
            return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
        
        def triangle_area(p1: Tuple[float, float], p2: Tuple[float, float], p3: Tuple[float, float]) -> float:
            """삼각형 넓이 (신발끈 공식)"""
            return abs((p1[0]*(p2[1] - p3[1]) + p2[0]*(p3[1] - p1[1]) + p3[0]*(p1[1] - p2[1])) / 2.0)
        
        def polygon_area(points: List[Tuple[float, float]]) -> float:
            """다각형 넓이 (신발끈 공식)"""
            n = len(points)
            area = 0.0
            
            for i in range(n):
                j = (i + 1) % n
                area += points[i][0] * points[j][1]
                area -= points[j][0] * points[i][1]
            
            return abs(area) / 2.0
        
        def point_in_polygon(point: Tuple[float, float], polygon: List[Tuple[float, float]]) -> bool:
            """점이 다각형 내부에 있는지 (Ray casting)"""
            x, y = point
            n = len(polygon)
            inside = False
            
            p1x, p1y = polygon[0]
            for i in range(1, n + 1):
                p2x, p2y = polygon[i % n]
                if y > min(p1y, p2y):
                    if y <= max(p1y, p2y):
                        if x <= max(p1x, p2x):
                            if p1y != p2y:
                                xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                            if p1x == p2x or x <= xinters:
                                inside = not inside
                p1x, p1y = p2x, p2y
            
            return inside
        
        def convex_hull(points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
            """볼록껍질 (Graham scan)"""
            def cross(O, A, B):
                return (A[0] - O[0]) * (B[1] - O[1]) - (A[1] - O[1]) * (B[0] - O[0])
            
            points = sorted(set(points))
            if len(points) <= 1:
                return points
            
            # 하부 껍질
            lower = []
            for p in points:
                while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                    lower.pop()
                lower.append(p)
            
            # 상부 껍질
            upper = []
            for p in reversed(points):
                while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                    upper.pop()
                upper.append(p)
            
            return lower[:-1] + upper[:-1]
        
        # 테스트
        p1, p2, p3 = (0, 0), (3, 4), (6, 0)
        
        dist = distance(p1, p2)
        area = triangle_area(p1, p2, p3)
        
        print(f"점 {p1}과 {p2} 사이의 거리: {dist:.2f}")
        print(f"삼각형 {p1}, {p2}, {p3}의 넓이: {area:.2f}")
        
        # 다각형 넓이
        square = [(0, 0), (0, 2), (2, 2), (2, 0)]
        square_area = polygon_area(square)
        print(f"정사각형 넓이: {square_area}")
        
        # 점이 다각형 내부에 있는지
        test_point = (1, 1)
        is_inside = point_in_polygon(test_point, square)
        print(f"점 {test_point}이 정사각형 내부에 있는가: {is_inside}")
        
        # 볼록껍질
        random_points = [(0, 3), (1, 1), (2, 2), (4, 4), (0, 0), (1, 2), (3, 1), (3, 3)]
        hull = convex_hull(random_points)
        print(f"점들의 볼록껍질: {hull}")
        
        return hull


def demonstrate_math_formula():
    """수학/정수론 공식 시연"""
    
    print("=" * 80)
    print("코딩테스트 수학/정수론 공식")
    print("=" * 80)
    
    formula = MathFormula()
    
    # 1. 수학 문제 유형 식별
    print("\n1. 수학 문제 유형 식별")
    print("-" * 60)
    
    test_problems = [
        "주어진 수가 소수인지 판별하세요",
        "두 수의 최대공약수를 구하세요",
        "n개 중 r개를 선택하는 조합의 수를 구하세요",
        "피보나치 수열의 n번째 항을 구하세요"
    ]
    
    for problem in test_problems:
        result = formula.identify_math_problem(problem)
        print(f"\n문제: {problem}")
        print(f"  감지된 패턴: {result['patterns']}")
        print(f"  추천: {result['recommendation']}")
    
    # 2. 기본 수학 연산
    print("\n2. 기본 수학 연산")
    print("-" * 60)
    
    basic = BasicMath()
    basic.gcd_lcm()
    basic.prime_numbers()
    basic.modular_arithmetic()
    
    # 3. 조합론
    print("\n3. 조합론")
    print("-" * 60)
    
    combinatorics = Combinatorics()
    combinatorics.combinations_permutations()
    combinatorics.probability_counting()
    
    # 4. 기하학
    print("\n4. 기하학")
    print("-" * 60)
    
    geometry = Geometry()
    geometry.coordinate_geometry()
    
    # 5. 실전 팁
    print("\n5. 수학/정수론 실전 팁")
    print("-" * 60)
    print("""
    ✅ 소수 → 에라토스테네스의 체 (범위가 클 때)
    ✅ GCD/LCM → 유클리드 호제법
    ✅ 조합 → DP 또는 파스칼 삼각형
    ✅ 거듭제곱 → 분할정복 (mod 연산 시 특히 중요)
    ✅ 큰 수 계산 → 모듈러 연산 활용
    ✅ 기하 문제 → 신발끈 공식, 외적 활용
    ✅ 수학 공식 암기보다는 원리 이해
    ✅ Python의 math 모듈 적극 활용
    """)


if __name__ == "__main__":
    demonstrate_math_formula()