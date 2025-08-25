"""
코딩테스트 공식집 - 전체 실행 스크립트
Coding Test Formula Book - Complete Execution Script
"""

def run_all_formulas():
    """모든 공식들을 순서대로 실행"""
    
    print("🎯" * 30)
    print("코딩테스트 알고리즘 공식집 - 전체 실행")
    print("🎯" * 30)
    
    formulas = [
        ("시간복잡도 빠른 판단법", "01_time_complexity_formula"),
        ("자료구조 선택 공식", "02_data_structure_formula"),
        ("정렬 알고리즘 선택 공식", "03_sorting_algorithm_formula"),
        ("탐색 알고리즘 패턴 공식", "04_search_algorithm_formula"),
        ("그래프 문제 접근 공식", "05_graph_algorithm_formula"),
        ("DP 문제 판별 및 해결 공식", "06_dp_formula"),
        ("그리디 적용 조건 공식", "07_greedy_formula"),
        ("문자열 처리 패턴 공식", "08_string_formula"),
        ("수학/정수론 공식", "09_math_formula"),
        ("최적화 테크닉 공식", "10_optimization_formula")
    ]
    
    for i, (title, module_name) in enumerate(formulas, 1):
        print(f"\n{'='*20} {i}. {title} {'='*20}")
        
        try:
            # 동적 임포트 및 실행
            module = __import__(module_name)
            
            if hasattr(module, 'demonstrate_time_complexity_formula'):
                module.demonstrate_time_complexity_formula()
            elif hasattr(module, 'demonstrate_data_structure_formula'):
                module.demonstrate_data_structure_formula()
            elif hasattr(module, 'demonstrate_sorting_formula'):
                module.demonstrate_sorting_formula()
            elif hasattr(module, 'demonstrate_search_formula'):
                module.demonstrate_search_formula()
            elif hasattr(module, 'demonstrate_graph_formula'):
                module.demonstrate_graph_formula()
            elif hasattr(module, 'demonstrate_dp_formula'):
                module.demonstrate_dp_formula()
            elif hasattr(module, 'demonstrate_greedy_formula'):
                module.demonstrate_greedy_formula()
            elif hasattr(module, 'demonstrate_string_formula'):
                module.demonstrate_string_formula()
            elif hasattr(module, 'demonstrate_math_formula'):
                module.demonstrate_math_formula()
            elif hasattr(module, 'demonstrate_optimization_formula'):
                module.demonstrate_optimization_formula()
            
        except ImportError as e:
            print(f"❌ 모듈 {module_name} 임포트 실패: {e}")
        except Exception as e:
            print(f"❌ {title} 실행 중 오류: {e}")
        
        if i < len(formulas):
            print(f"\n{'🔄'*10} 다음 공식으로 이동... {'🔄'*10}")
    
    print("\n" + "🎉" * 30)
    print("코딩테스트 알고리즘 공식집 - 전체 실행 완료!")
    print("🎉" * 30)


def show_formula_menu():
    """공식별 개별 실행 메뉴"""
    
    formulas = {
        '1': ("시간복잡도 빠른 판단법", "01_time_complexity_formula", "demonstrate_time_complexity_formula"),
        '2': ("자료구조 선택 공식", "02_data_structure_formula", "demonstrate_data_structure_formula"),
        '3': ("정렬 알고리즘 선택 공식", "03_sorting_algorithm_formula", "demonstrate_sorting_formula"),
        '4': ("탐색 알고리즘 패턴 공식", "04_search_algorithm_formula", "demonstrate_search_formula"),
        '5': ("그래프 문제 접근 공식", "05_graph_algorithm_formula", "demonstrate_graph_formula"),
        '6': ("DP 문제 판별 및 해결 공식", "06_dp_formula", "demonstrate_dp_formula"),
        '7': ("그리디 적용 조건 공식", "07_greedy_formula", "demonstrate_greedy_formula"),
        '8': ("문자열 처리 패턴 공식", "08_string_formula", "demonstrate_string_formula"),
        '9': ("수학/정수론 공식", "09_math_formula", "demonstrate_math_formula"),
        '10': ("최적화 테크닉 공식", "10_optimization_formula", "demonstrate_optimization_formula"),
        '0': ("전체 실행", None, None)
    }
    
    while True:
        print("\n" + "📚" * 30)
        print("코딩테스트 알고리즘 공식집 - 메뉴")
        print("📚" * 30)
        
        for key, (title, _, _) in formulas.items():
            print(f"{key:2}. {title}")
        
        print(" q. 종료")
        print("-" * 60)
        
        choice = input("실행할 공식 번호를 선택하세요: ").strip()
        
        if choice.lower() == 'q':
            print("👋 공식집을 종료합니다.")
            break
        
        if choice == '0':
            run_all_formulas()
            continue
        
        if choice in formulas and choice != '0':
            title, module_name, func_name = formulas[choice]
            print(f"\n{'='*20} {title} {'='*20}")
            
            try:
                module = __import__(module_name)
                if hasattr(module, func_name):
                    getattr(module, func_name)()
                else:
                    print(f"❌ 함수 {func_name}을 찾을 수 없습니다.")
            except ImportError as e:
                print(f"❌ 모듈 {module_name} 임포트 실패: {e}")
            except Exception as e:
                print(f"❌ {title} 실행 중 오류: {e}")
        
        else:
            print("❌ 잘못된 선택입니다. 다시 선택해주세요.")
        
        input("\n⏸️ 계속하려면 Enter를 누르세요...")


def show_quick_reference():
    """빠른 참조 가이드"""
    
    print("\n" + "⚡" * 30)
    print("코딩테스트 빠른 참조 가이드")
    print("⚡" * 30)
    
    quick_guide = {
        "시간복잡도 판단": {
            "N ≤ 10": "O(N!) - 완전탐색",
            "N ≤ 20": "O(2^N) - 비트마스크",
            "N ≤ 500": "O(N^3) - 3중 반복문",
            "N ≤ 5,000": "O(N^2) - 2중 반복문",
            "N ≤ 100,000": "O(N log N) - 정렬",
            "N ≤ 1,000,000": "O(N) - 선형탐색"
        },
        "자료구조 선택": {
            "빠른 검색": "set, dict",
            "양끝 작업": "deque",
            "우선순위": "heapq",
            "빈도 계산": "Counter",
            "기본값 필요": "defaultdict"
        },
        "알고리즘 패턴": {
            "최댓값/최솟값": "DP, 그리디",
            "경우의 수": "DP, 조합론",
            "최단 경로": "BFS, Dijkstra",
            "모든 경로": "DFS, 백트래킹",
            "정렬된 배열": "이진 탐색"
        },
        "최적화 팁": {
            "입력": "sys.stdin.readline",
            "출력": "join() 사용",
            "반복문": "리스트 컴프리헨션",
            "메모화": "@lru_cache",
            "조기 종료": "break, return"
        }
    }
    
    for category, tips in quick_guide.items():
        print(f"\n📌 {category}:")
        for condition, solution in tips.items():
            print(f"   {condition:15} → {solution}")
    
    print("\n" + "⚡" * 30)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == 'all':
            run_all_formulas()
        elif sys.argv[1] == 'quick':
            show_quick_reference()
        elif sys.argv[1].isdigit():
            # 특정 공식 번호로 직접 실행
            formula_num = sys.argv[1]
            formulas = {
                '1': "01_time_complexity_formula",
                '2': "02_data_structure_formula",
                '3': "03_sorting_algorithm_formula",
                '4': "04_search_algorithm_formula",
                '5': "05_graph_algorithm_formula",
                '6': "06_dp_formula",
                '7': "07_greedy_formula",
                '8': "08_string_formula",
                '9': "09_math_formula",
                '10': "10_optimization_formula"
            }
            
            if formula_num in formulas:
                module = __import__(formulas[formula_num])
                func_name = f"demonstrate_{formulas[formula_num].split('_', 1)[1]}"
                if hasattr(module, func_name):
                    getattr(module, func_name)()
            else:
                print(f"❌ 잘못된 공식 번호: {formula_num}")
        else:
            print("사용법:")
            print("  python run_all_formulas.py        # 메뉴 실행")
            print("  python run_all_formulas.py all    # 전체 실행")
            print("  python run_all_formulas.py quick  # 빠른 참조")
            print("  python run_all_formulas.py [1-10] # 특정 공식 실행")
    else:
        # 메뉴 실행
        show_quick_reference()
        show_formula_menu()