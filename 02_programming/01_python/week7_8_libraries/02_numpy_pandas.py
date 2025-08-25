"""
Python Week 7-8: 라이브러리와 프레임워크 - NumPy와 Pandas

NumPy와 Pandas는 Python 데이터 과학의 핵심 라이브러리입니다.
NumPy는 고성능 수치 계산을, Pandas는 데이터 조작과 분석을 담당합니다.

주요 학습 내용:
1. NumPy 기초 - 배열 생성, 인덱싱, 슬라이싱
2. NumPy 고급 - 브로드캐스팅, 유니버설 함수, 선형대수
3. Pandas 기초 - Series, DataFrame 생성과 조작
4. Pandas 고급 - 데이터 정제, 그룹화, 병합
5. 실무 데이터 분석 프로젝트
6. 성능 최적화 기법

설치 필요: pip install numpy pandas openpyxl
"""

import numpy as np
import pandas as pd
import time
import random
from typing import List, Dict, Any, Tuple, Optional
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 시드 설정으로 재현 가능한 결과
np.random.seed(42)
random.seed(42)


# =============================================================================
# 1. NumPy 기초
# =============================================================================

class NumPyBasics:
    """NumPy 기본 연산 학습"""
    
    @staticmethod
    def array_creation_demo():
        """배열 생성 방법들"""
        print("NumPy 배열 생성 방법")
        print("=" * 50)
        
        # 1. 리스트에서 배열 생성
        list_arr = np.array([1, 2, 3, 4, 5])
        print(f"리스트에서 생성: {list_arr}")
        print(f"  데이터 타입: {list_arr.dtype}")
        print(f"  모양: {list_arr.shape}")
        print(f"  차원: {list_arr.ndim}")
        
        # 2. 2차원 배열
        matrix = np.array([[1, 2, 3], [4, 5, 6]])
        print(f"\n2차원 배열: \n{matrix}")
        print(f"  모양: {matrix.shape}")
        print(f"  전체 원소 수: {matrix.size}")
        
        # 3. 특수 배열들
        zeros = np.zeros((3, 4))
        ones = np.ones((2, 3))
        identity = np.eye(3)
        arange_arr = np.arange(0, 10, 2)
        linspace_arr = np.linspace(0, 1, 5)
        
        print(f"\n영 배열 (3x4): \n{zeros}")
        print(f"\n일 배열 (2x3): \n{ones}")
        print(f"\n단위 행렬 (3x3): \n{identity}")
        print(f"\narange(0, 10, 2): {arange_arr}")
        print(f"linspace(0, 1, 5): {linspace_arr}")
        
        # 4. 랜덤 배열
        random_arr = np.random.random((2, 3))
        normal_arr = np.random.normal(0, 1, (2, 3))
        randint_arr = np.random.randint(1, 10, (2, 3))
        
        print(f"\n랜덤 배열 (0~1): \n{random_arr}")
        print(f"\n정규분포 배열: \n{normal_arr}")
        print(f"\n정수 랜덤 배열: \n{randint_arr}")
    
    @staticmethod
    def indexing_slicing_demo():
        """인덱싱과 슬라이싱"""
        print("\nNumPy 인덱싱과 슬라이싱")
        print("=" * 50)
        
        # 1차원 배열
        arr1d = np.arange(10)
        print(f"1차원 배열: {arr1d}")
        print(f"인덱스 3: {arr1d[3]}")
        print(f"슬라이스 [2:7]: {arr1d[2:7]}")
        print(f"역순: {arr1d[::-1]}")
        
        # 2차원 배열
        arr2d = np.arange(12).reshape(3, 4)
        print(f"\n2차원 배열: \n{arr2d}")
        print(f"[1, 2] 원소: {arr2d[1, 2]}")
        print(f"첫 번째 행: {arr2d[0, :]}")
        print(f"두 번째 열: {arr2d[:, 1]}")
        print(f"서브 배열 [0:2, 1:3]: \n{arr2d[0:2, 1:3]}")
        
        # 불린 인덱싱
        mask = arr1d > 5
        print(f"\n5보다 큰 마스크: {mask}")
        print(f"5보다 큰 원소들: {arr1d[mask]}")
        
        # 팬시 인덱싱
        indices = [1, 3, 5]
        print(f"인덱스 {indices}의 원소들: {arr1d[indices]}")
    
    @staticmethod
    def array_operations_demo():
        """배열 연산"""
        print("\nNumPy 배열 연산")
        print("=" * 50)
        
        arr1 = np.array([1, 2, 3, 4])
        arr2 = np.array([5, 6, 7, 8])
        
        print(f"배열 1: {arr1}")
        print(f"배열 2: {arr2}")
        
        # 기본 연산
        print(f"\n덧셈: {arr1 + arr2}")
        print(f"뺄셈: {arr1 - arr2}")
        print(f"곱셈: {arr1 * arr2}")
        print(f"나눗셈: {arr1 / arr2}")
        print(f"거듭제곱: {arr1 ** 2}")
        
        # 스칼라 연산
        print(f"\n스칼라 덧셈: {arr1 + 10}")
        print(f"스칼라 곱셈: {arr1 * 3}")
        
        # 수학 함수
        print(f"\n제곱근: {np.sqrt(arr1)}")
        print(f"지수함수: {np.exp(arr1)}")
        print(f"로그: {np.log(arr1)}")
        print(f"사인: {np.sin(arr1)}")
        
        # 통계 함수
        data = np.random.normal(10, 2, 100)
        print(f"\n통계 (평균±표준편차 = 10±2인 100개 데이터):")
        print(f"평균: {np.mean(data):.2f}")
        print(f"표준편차: {np.std(data):.2f}")
        print(f"최댓값: {np.max(data):.2f}")
        print(f"최솟값: {np.min(data):.2f}")
        print(f"중앙값: {np.median(data):.2f}")


class NumPyAdvanced:
    """NumPy 고급 기능"""
    
    @staticmethod
    def broadcasting_demo():
        """브로드캐스팅"""
        print("\nNumPy 브로드캐스팅")
        print("=" * 50)
        
        # 서로 다른 크기의 배열 연산
        arr = np.arange(12).reshape(3, 4)
        row_vector = np.array([1, 2, 3, 4])
        col_vector = np.array([[1], [2], [3]])
        
        print(f"기본 배열 (3x4): \n{arr}")
        print(f"행 벡터 (1x4): {row_vector}")
        print(f"열 벡터 (3x1): \n{col_vector}")
        
        # 브로드캐스팅 연산
        result1 = arr + row_vector
        result2 = arr + col_vector
        
        print(f"\n배열 + 행벡터: \n{result1}")
        print(f"\n배열 + 열벡터: \n{result2}")
        
        # 복잡한 브로드캐스팅
        a = np.arange(3).reshape(3, 1)
        b = np.arange(3)
        result3 = a + b
        
        print(f"\na (3x1): \n{a}")
        print(f"b (3,): {b}")
        print(f"a + b: \n{result3}")
    
    @staticmethod
    def linear_algebra_demo():
        """선형대수 연산"""
        print("\nNumPy 선형대수")
        print("=" * 50)
        
        # 행렬 생성
        A = np.array([[1, 2], [3, 4]])
        B = np.array([[5, 6], [7, 8]])
        v = np.array([1, 2])
        
        print(f"행렬 A: \n{A}")
        print(f"행렬 B: \n{B}")
        print(f"벡터 v: {v}")
        
        # 행렬 곱셈
        print(f"\n행렬 곱 A @ B: \n{A @ B}")
        print(f"행렬-벡터 곱 A @ v: {A @ v}")
        
        # 전치, 역행렬, 행렬식
        print(f"\nA의 전치: \n{A.T}")
        print(f"A의 역행렬: \n{np.linalg.inv(A)}")
        print(f"A의 행렬식: {np.linalg.det(A):.2f}")
        
        # 고유값과 고유벡터
        eigenvals, eigenvecs = np.linalg.eig(A)
        print(f"\nA의 고유값: {eigenvals}")
        print(f"A의 고유벡터: \n{eigenvecs}")
        
        # SVD (특이값 분해)
        U, s, Vt = np.linalg.svd(A)
        print(f"\nSVD 결과:")
        print(f"U: \n{U}")
        print(f"특이값: {s}")
        print(f"V^T: \n{Vt}")
    
    @staticmethod
    def performance_comparison():
        """NumPy vs Python 성능 비교"""
        print("\nNumPy vs Python 성능 비교")
        print("=" * 50)
        
        size = 1000000
        
        # Python 리스트
        python_list = list(range(size))
        start_time = time.time()
        python_result = [x * 2 for x in python_list]
        python_time = time.time() - start_time
        
        # NumPy 배열
        numpy_array = np.arange(size)
        start_time = time.time()
        numpy_result = numpy_array * 2
        numpy_time = time.time() - start_time
        
        print(f"데이터 크기: {size:,}")
        print(f"Python 리스트 처리 시간: {python_time:.4f}초")
        print(f"NumPy 배열 처리 시간: {numpy_time:.4f}초")
        print(f"NumPy 속도 향상: {python_time / numpy_time:.1f}배")
        
        # 메모리 사용량 비교
        import sys
        python_memory = sys.getsizeof(python_list)
        numpy_memory = numpy_array.nbytes
        
        print(f"\nPython 리스트 메모리: {python_memory:,} bytes")
        print(f"NumPy 배열 메모리: {numpy_memory:,} bytes")
        print(f"메모리 효율성: {python_memory / numpy_memory:.1f}배")


# =============================================================================
# 2. Pandas 기초
# =============================================================================

class PandasBasics:
    """Pandas 기본 연산 학습"""
    
    @staticmethod
    def series_demo():
        """Series 기본 사용법"""
        print("\nPandas Series")
        print("=" * 50)
        
        # Series 생성
        s1 = pd.Series([1, 2, 3, 4, 5])
        s2 = pd.Series([1, 2, 3, 4, 5], index=['a', 'b', 'c', 'd', 'e'])
        s3 = pd.Series({'A': 10, 'B': 20, 'C': 30})
        
        print(f"기본 Series:\n{s1}")
        print(f"\n인덱스 지정 Series:\n{s2}")
        print(f"\n딕셔너리에서 생성:\n{s3}")
        
        # Series 속성
        print(f"\ns2의 값들: {s2.values}")
        print(f"s2의 인덱스: {s2.index}")
        print(f"s2의 크기: {s2.size}")
        print(f"s2의 데이터 타입: {s2.dtype}")
        
        # Series 인덱싱
        print(f"\ns2['c']: {s2['c']}")
        print(f"s2[['a', 'c']]: \n{s2[['a', 'c']]}")
        print(f"s2[s2 > 2]: \n{s2[s2 > 2]}")
        
        # Series 연산
        print(f"\ns2 + 10: \n{s2 + 10}")
        print(f"s2 * 2: \n{s2 * 2}")
        print(f"s2.sum(): {s2.sum()}")
        print(f"s2.mean(): {s2.mean():.2f}")
    
    @staticmethod
    def dataframe_creation_demo():
        """DataFrame 생성 방법들"""
        print("\nPandas DataFrame 생성")
        print("=" * 50)
        
        # 1. 딕셔너리에서 생성
        data1 = {
            'Name': ['Alice', 'Bob', 'Charlie', 'Diana'],
            'Age': [25, 30, 35, 28],
            'City': ['Seoul', 'Busan', 'Seoul', 'Incheon'],
            'Salary': [50000, 60000, 75000, 55000]
        }
        df1 = pd.DataFrame(data1)
        print("딕셔너리에서 생성:")
        print(df1)
        
        # 2. 리스트의 리스트에서 생성
        data2 = [
            ['Alice', 25, 'Seoul', 50000],
            ['Bob', 30, 'Busan', 60000],
            ['Charlie', 35, 'Seoul', 75000],
            ['Diana', 28, 'Incheon', 55000]
        ]
        df2 = pd.DataFrame(data2, columns=['Name', 'Age', 'City', 'Salary'])
        print(f"\n리스트에서 생성 (같은 결과):")
        print(df2.equals(df1))
        
        # 3. NumPy 배열에서 생성
        np_data = np.random.randn(4, 3)
        df3 = pd.DataFrame(np_data, 
                          columns=['A', 'B', 'C'],
                          index=['Row1', 'Row2', 'Row3', 'Row4'])
        print(f"\nNumPy 배열에서 생성:")
        print(df3)
        
        # DataFrame 정보
        print(f"\nDataFrame 정보:")
        print(f"모양: {df1.shape}")
        print(f"컬럼: {list(df1.columns)}")
        print(f"인덱스: {list(df1.index)}")
        print(f"데이터 타입:\n{df1.dtypes}")
        
        return df1
    
    @staticmethod
    def dataframe_operations_demo():
        """DataFrame 기본 연산"""
        print("\nDataFrame 기본 연산")
        print("=" * 50)
        
        # 샘플 데이터 생성
        df = PandasBasics.dataframe_creation_demo()
        
        # 컬럼 선택
        print(f"\n이름 컬럼:")
        print(df['Name'])
        
        print(f"\n여러 컬럼 선택:")
        print(df[['Name', 'Salary']])
        
        # 행 선택
        print(f"\n첫 번째 행 (iloc):")
        print(df.iloc[0])
        
        print(f"\n인덱스 0인 행 (loc):")
        print(df.loc[0])
        
        # 조건부 선택
        high_salary = df[df['Salary'] > 55000]
        print(f"\n급여가 55000 이상인 사람들:")
        print(high_salary)
        
        seoul_people = df[df['City'] == 'Seoul']
        print(f"\n서울 거주자:")
        print(seoul_people)
        
        # 복합 조건
        young_high_earners = df[(df['Age'] < 30) & (df['Salary'] > 55000)]
        print(f"\n30세 미만 고소득자:")
        print(young_high_earners)
        
        # 새 컬럼 추가
        df['Bonus'] = df['Salary'] * 0.1
        df['Category'] = df['Age'].apply(lambda x: 'Young' if x < 30 else 'Senior')
        print(f"\n새 컬럼 추가 후:")
        print(df)
        
        # 기본 통계
        print(f"\n기본 통계:")
        print(df.describe())
        
        return df


class PandasAdvanced:
    """Pandas 고급 기능"""
    
    @staticmethod
    def create_sample_dataset():
        """실무용 샘플 데이터셋 생성"""
        # 더 현실적인 데이터셋 생성
        np.random.seed(42)
        n_employees = 1000
        
        departments = ['Engineering', 'Sales', 'Marketing', 'HR', 'Finance']
        positions = ['Junior', 'Senior', 'Lead', 'Manager', 'Director']
        cities = ['Seoul', 'Busan', 'Incheon', 'Daegu', 'Gwangju']
        
        data = {
            'employee_id': range(1, n_employees + 1),
            'name': [f'Employee_{i}' for i in range(1, n_employees + 1)],
            'department': np.random.choice(departments, n_employees),
            'position': np.random.choice(positions, n_employees),
            'city': np.random.choice(cities, n_employees),
            'age': np.random.normal(35, 8, n_employees).astype(int).clip(22, 65),
            'salary': np.random.normal(60000, 20000, n_employees).astype(int).clip(30000, 150000),
            'years_experience': np.random.normal(8, 5, n_employees).astype(int).clip(0, 40),
            'hire_date': pd.date_range('2010-01-01', '2023-12-31', periods=n_employees),
            'performance_score': np.random.normal(7.5, 1.5, n_employees).clip(1, 10)
        }
        
        df = pd.DataFrame(data)
        
        # 현실적인 관계 만들기
        # 경험이 많을수록 급여가 높아지도록
        experience_bonus = df['years_experience'] * 1000
        df['salary'] = df['salary'] + experience_bonus
        
        # 매니저급은 급여가 더 높도록
        manager_mask = df['position'].isin(['Manager', 'Director'])
        df.loc[manager_mask, 'salary'] *= 1.3
        
        # 나이와 경험의 상관관계
        df['years_experience'] = np.minimum(df['years_experience'], df['age'] - 22)
        
        return df
    
    @staticmethod
    def data_cleaning_demo():
        """데이터 정제"""
        print("\n데이터 정제 (Data Cleaning)")
        print("=" * 50)
        
        # 결측값이 있는 데이터 생성
        df = PandasAdvanced.create_sample_dataset()
        
        # 인위적으로 결측값 추가
        missing_indices = np.random.choice(df.index, 50, replace=False)
        df.loc[missing_indices, 'salary'] = np.nan
        
        missing_indices2 = np.random.choice(df.index, 30, replace=False)
        df.loc[missing_indices2, 'performance_score'] = np.nan
        
        print(f"원본 데이터 크기: {df.shape}")
        print(f"결측값 정보:")
        print(df.isnull().sum())
        
        # 결측값 처리 방법들
        print(f"\n1. 결측값 제거:")
        df_dropped = df.dropna()
        print(f"제거 후 크기: {df_dropped.shape}")
        
        print(f"\n2. 평균값으로 채우기:")
        df_filled_mean = df.copy()
        df_filled_mean['salary'].fillna(df['salary'].mean(), inplace=True)
        df_filled_mean['performance_score'].fillna(df['performance_score'].mean(), inplace=True)
        print(f"채운 후 결측값: {df_filled_mean.isnull().sum().sum()}")
        
        print(f"\n3. 전방 채우기 (forward fill):")
        df_ffill = df.copy()
        df_ffill.fillna(method='ffill', inplace=True)
        print(f"채운 후 결측값: {df_ffill.isnull().sum().sum()}")
        
        # 중복값 처리
        df_with_duplicates = pd.concat([df.head(10), df.head(5)])
        print(f"\n중복값 처리:")
        print(f"중복 추가 전: {df.shape[0]}행")
        print(f"중복 추가 후: {df_with_duplicates.shape[0]}행")
        print(f"중복 제거 후: {df_with_duplicates.drop_duplicates().shape[0]}행")
        
        # 이상값 탐지
        Q1 = df['salary'].quantile(0.25)
        Q3 = df['salary'].quantile(0.75)
        IQR = Q3 - Q1
        outlier_threshold = 1.5 * IQR
        
        outliers = df[(df['salary'] < Q1 - outlier_threshold) | 
                     (df['salary'] > Q3 + outlier_threshold)]
        
        print(f"\n이상값 탐지 (IQR 방법):")
        print(f"전체 데이터: {len(df)}개")
        print(f"이상값: {len(outliers)}개 ({len(outliers)/len(df)*100:.1f}%)")
        
        return df_filled_mean
    
    @staticmethod
    def groupby_analysis_demo():
        """그룹화 분석"""
        print("\n그룹화 분석 (GroupBy)")
        print("=" * 50)
        
        df = PandasAdvanced.data_cleaning_demo()
        
        # 부서별 통계
        dept_stats = df.groupby('department').agg({
            'salary': ['mean', 'std', 'min', 'max', 'count'],
            'age': 'mean',
            'years_experience': 'mean',
            'performance_score': 'mean'
        }).round(2)
        
        print("부서별 통계:")
        print(dept_stats)
        
        # 포지션별 통계
        position_stats = df.groupby('position')['salary'].describe()
        print(f"\n포지션별 급여 통계:")
        print(position_stats)
        
        # 복합 그룹화
        dept_position_stats = df.groupby(['department', 'position'])['salary'].mean().unstack()
        print(f"\n부서-포지션별 평균 급여:")
        print(dept_position_stats.round(0))
        
        # 조건부 그룹화
        high_performers = df[df['performance_score'] > 8]
        hp_stats = high_performers.groupby('department')['salary'].mean()
        print(f"\n고성과자들의 부서별 평균 급여:")
        print(hp_stats.round(0))
        
        # 나이대별 분석
        df['age_group'] = pd.cut(df['age'], bins=[20, 30, 40, 50, 65], 
                               labels=['20s', '30s', '40s', '50s+'])
        
        age_analysis = df.groupby('age_group').agg({
            'salary': 'mean',
            'performance_score': 'mean',
            'years_experience': 'mean'
        }).round(2)
        
        print(f"\n나이대별 분석:")
        print(age_analysis)
        
        return df
    
    @staticmethod
    def data_merging_demo():
        """데이터 병합"""
        print("\n데이터 병합 (Merging)")
        print("=" * 50)
        
        # 기본 직원 데이터
        employees = pd.DataFrame({
            'emp_id': [1, 2, 3, 4, 5],
            'name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
            'dept_id': [1, 2, 1, 3, 2]
        })
        
        # 부서 정보
        departments = pd.DataFrame({
            'dept_id': [1, 2, 3, 4],
            'dept_name': ['Engineering', 'Sales', 'Marketing', 'HR'],
            'budget': [1000000, 500000, 300000, 200000]
        })
        
        # 급여 정보
        salaries = pd.DataFrame({
            'emp_id': [1, 2, 3, 4, 6],  # 6번 직원은 employees에 없음
            'salary': [75000, 60000, 80000, 55000, 70000],
            'bonus': [7500, 6000, 8000, 5500, 7000]
        })
        
        print("직원 데이터:")
        print(employees)
        print(f"\n부서 데이터:")
        print(departments)
        print(f"\n급여 데이터:")
        print(salaries)
        
        # Inner Join
        inner_merge = pd.merge(employees, salaries, on='emp_id', how='inner')
        print(f"\nInner Join (교집합):")
        print(inner_merge)
        
        # Left Join
        left_merge = pd.merge(employees, salaries, on='emp_id', how='left')
        print(f"\nLeft Join:")
        print(left_merge)
        
        # Right Join
        right_merge = pd.merge(employees, salaries, on='emp_id', how='right')
        print(f"\nRight Join:")
        print(right_merge)
        
        # Outer Join
        outer_merge = pd.merge(employees, salaries, on='emp_id', how='outer')
        print(f"\nOuter Join (합집합):")
        print(outer_merge)
        
        # 다중 테이블 병합
        full_data = pd.merge(inner_merge, departments, on='dept_id')
        print(f"\n3개 테이블 병합:")
        print(full_data)
        
        # 인덱스 기반 병합
        df1 = pd.DataFrame({'A': [1, 2, 3]}, index=[1, 2, 3])
        df2 = pd.DataFrame({'B': [4, 5, 6]}, index=[1, 2, 4])
        
        index_merge = pd.merge(df1, df2, left_index=True, right_index=True, how='outer')
        print(f"\n인덱스 기반 병합:")
        print(index_merge)
        
        return full_data
    
    @staticmethod
    def pivot_table_demo():
        """피벗 테이블"""
        print("\n피벗 테이블 (Pivot Table)")
        print("=" * 50)
        
        df = PandasAdvanced.create_sample_dataset()
        
        # 기본 피벗 테이블
        pivot1 = pd.pivot_table(df, 
                               values='salary', 
                               index='department', 
                               columns='position', 
                               aggfunc='mean')
        
        print("부서별-포지션별 평균 급여:")
        print(pivot1.round(0))
        
        # 다중 값 피벗 테이블
        pivot2 = pd.pivot_table(df,
                               values=['salary', 'performance_score'],
                               index='department',
                               columns='position',
                               aggfunc={'salary': 'mean', 'performance_score': 'mean'})
        
        print(f"\n다중 값 피벗 테이블 (일부):")
        print(pivot2.head())
        
        # 다중 집계 함수
        pivot3 = pd.pivot_table(df,
                               values='salary',
                               index='department',
                               aggfunc=['count', 'mean', 'std'])
        
        print(f"\n부서별 급여 다중 통계:")
        print(pivot3.round(2))
        
        # 크로스탭
        cross_tab = pd.crosstab(df['department'], df['position'], normalize='index')
        print(f"\n부서별 포지션 분포 비율:")
        print(cross_tab.round(3))
        
        return pivot1


# =============================================================================
# 3. 실무 데이터 분석 프로젝트
# =============================================================================

class DataAnalysisProject:
    """실무 데이터 분석 프로젝트"""
    
    @staticmethod
    def sales_analysis_project():
        """매출 분석 프로젝트"""
        print("\n실무 프로젝트: 매출 분석")
        print("=" * 50)
        
        # 매출 데이터 생성
        np.random.seed(42)
        
        # 날짜 범위
        date_range = pd.date_range('2023-01-01', '2023-12-31', freq='D')
        
        # 상품 카테고리
        categories = ['Electronics', 'Clothing', 'Books', 'Home', 'Sports']
        
        # 계절성을 고려한 매출 데이터 생성
        sales_data = []
        
        for date in date_range:
            # 주말 효과
            weekend_multiplier = 1.3 if date.weekday() >= 5 else 1.0
            
            # 계절 효과
            month = date.month
            if month in [11, 12]:  # 연말
                seasonal_multiplier = 1.5
            elif month in [6, 7, 8]:  # 여름
                seasonal_multiplier = 1.2
            else:
                seasonal_multiplier = 1.0
            
            # 각 카테고리별 판매
            for category in categories:
                base_sales = np.random.poisson(50)  # 기본 판매량
                
                # 카테고리별 특성
                if category == 'Electronics':
                    category_multiplier = 1.2
                elif category == 'Clothing':
                    category_multiplier = 1.1
                else:
                    category_multiplier = 1.0
                
                sales_amount = base_sales * weekend_multiplier * seasonal_multiplier * category_multiplier
                unit_price = np.random.normal(50, 15)  # 평균 50, 표준편차 15
                
                sales_data.append({
                    'date': date,
                    'category': category,
                    'units_sold': int(sales_amount),
                    'unit_price': max(10, unit_price),  # 최소 10원
                    'total_sales': int(sales_amount) * max(10, unit_price)
                })
        
        df = pd.DataFrame(sales_data)
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        df['weekday'] = df['date'].dt.day_name()
        
        print(f"매출 데이터 생성 완료: {len(df):,}개 레코드")
        print(f"기간: {df['date'].min()} ~ {df['date'].max()}")
        print(f"카테고리: {df['category'].unique()}")
        
        # 1. 월별 매출 트렌드
        monthly_sales = df.groupby('month')['total_sales'].sum()
        print(f"\n월별 총 매출:")
        for month, sales in monthly_sales.items():
            print(f"  {month}월: {sales:,.0f}원")
        
        # 2. 카테고리별 성과
        category_performance = df.groupby('category').agg({
            'total_sales': 'sum',
            'units_sold': 'sum',
            'unit_price': 'mean'
        }).round(2)
        
        category_performance['avg_order_value'] = (
            category_performance['total_sales'] / category_performance['units_sold']
        ).round(2)
        
        print(f"\n카테고리별 성과:")
        print(category_performance)
        
        # 3. 요일별 매출 패턴
        weekday_pattern = df.groupby('weekday')['total_sales'].mean()
        weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        weekday_pattern = weekday_pattern.reindex(weekday_order)
        
        print(f"\n요일별 평균 매출:")
        for day, sales in weekday_pattern.items():
            print(f"  {day}: {sales:,.0f}원")
        
        # 4. 분기별 성장률
        quarterly_sales = df.groupby('quarter')['total_sales'].sum()
        quarterly_growth = quarterly_sales.pct_change() * 100
        
        print(f"\n분기별 성장률:")
        for quarter, growth in quarterly_growth.items():
            if not pd.isna(growth):
                print(f"  Q{quarter}: {growth:+.1f}%")
        
        # 5. 상위 판매일 분석
        daily_sales = df.groupby('date')['total_sales'].sum().sort_values(ascending=False)
        top_days = daily_sales.head(5)
        
        print(f"\n상위 매출일:")
        for date, sales in top_days.items():
            print(f"  {date.strftime('%Y-%m-%d')} ({date.strftime('%A')}): {sales:,.0f}원")
        
        return df
    
    @staticmethod
    def customer_segmentation_project():
        """고객 세분화 프로젝트"""
        print("\n실무 프로젝트: 고객 세분화 (RFM 분석)")
        print("=" * 50)
        
        # 고객 거래 데이터 생성
        np.random.seed(42)
        
        n_customers = 1000
        n_transactions = 5000
        
        # 고객 데이터
        customers = pd.DataFrame({
            'customer_id': range(1, n_customers + 1),
            'age': np.random.normal(40, 15, n_customers).astype(int).clip(18, 80),
            'gender': np.random.choice(['M', 'F'], n_customers),
            'city': np.random.choice(['Seoul', 'Busan', 'Incheon', 'Daegu'], n_customers),
            'signup_date': pd.date_range('2020-01-01', '2023-06-30', periods=n_customers)
        })
        
        # 거래 데이터
        transactions = []
        for _ in range(n_transactions):
            customer_id = np.random.choice(customers['customer_id'])
            transaction_date = pd.Timestamp('2023-01-01') + pd.Timedelta(days=np.random.randint(0, 365))
            amount = np.random.lognormal(4, 1)  # 로그정규분포로 현실적인 금액 분포
            
            transactions.append({
                'customer_id': customer_id,
                'transaction_date': transaction_date,
                'amount': amount
            })
        
        transactions_df = pd.DataFrame(transactions)
        
        print(f"고객 수: {len(customers):,}명")
        print(f"거래 수: {len(transactions_df):,}건")
        
        # RFM 분석
        analysis_date = pd.Timestamp('2023-12-31')
        
        rfm = transactions_df.groupby('customer_id').agg({
            'transaction_date': lambda x: (analysis_date - x.max()).days,  # Recency
            'amount': ['count', 'sum']  # Frequency, Monetary
        }).round(2)
        
        rfm.columns = ['Recency', 'Frequency', 'Monetary']
        rfm['customer_id'] = rfm.index
        
        # RFM 점수 계산 (1-5 스케일)
        rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5,4,3,2,1])  # 최근일수록 높은 점수
        rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1,2,3,4,5])
        rfm['M_Score'] = pd.qcut(rfm['Monetary'], 5, labels=[1,2,3,4,5])
        
        # RFM 점수를 문자열로 결합
        rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)
        
        # 고객 세그먼트 정의
        def assign_segment(rfm_score):
            if rfm_score in ['555', '554', '544', '545', '454', '455', '445']:
                return 'Champions'
            elif rfm_score in ['543', '444', '435', '355', '354', '345', '344', '335']:
                return 'Loyal Customers'
            elif rfm_score in ['512', '511', '422', '421', '412', '411', '311']:
                return 'Potential Loyalists'
            elif rfm_score in ['155', '154', '144', '214', '215', '115', '114']:
                return 'New Customers'
            elif rfm_score in ['155', '254', '245', '253', '252', '243', '242']:
                return 'Promising'
            elif rfm_score in ['515', '514', '413', '414', '313', '314']:
                return 'Need Attention'
            elif rfm_score in ['155', '233', '232', '223', '222', '132', '123']:
                return 'About to Sleep'
            elif rfm_score in ['155', '124', '113', '112', '121', '131', '141']:
                return 'At Risk'
            elif rfm_score in ['111', '112', '121', '131', '141', '151']:
                return 'Cannot Lose Them'
            else:
                return 'Lost'
        
        rfm['Segment'] = rfm['RFM_Score'].apply(assign_segment)
        
        # 세그먼트별 분석
        segment_analysis = rfm.groupby('Segment').agg({
            'Recency': 'mean',
            'Frequency': 'mean',
            'Monetary': 'mean',
            'customer_id': 'count'
        }).round(2)
        
        segment_analysis.columns = ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary', 'Customer_Count']
        segment_analysis['Percentage'] = (segment_analysis['Customer_Count'] / len(rfm) * 100).round(1)
        
        print(f"\n고객 세그먼트 분석:")
        print(segment_analysis.sort_values('Customer_Count', ascending=False))
        
        # 세그먼트별 전략 제안
        strategies = {
            'Champions': '최고 고객들을 위한 VIP 프로그램과 독점 혜택 제공',
            'Loyal Customers': '장기 고객을 위한 리워드 프로그램과 개인화된 서비스',
            'Potential Loyalists': '구매 빈도 증가를 위한 할인 쿠폰과 멤버십 혜택',
            'New Customers': '온보딩 프로그램과 첫 구매 후 팔로업',
            'Promising': '신규 고객 유지를 위한 교육 콘텐츠와 가이드 제공',
            'Need Attention': '재구매 유도를 위한 개인화된 추천과 할인',
            'About to Sleep': '이탈 방지를 위한 재구매 인센티브와 설문조사',
            'At Risk': '고가치 고객 복귀를 위한 특별 오퍼와 1:1 컨설팅',
            'Cannot Lose Them': '최우선 관리 대상으로 개인 담당자 배정',
            'Lost': '재활성화 캠페인과 특별 복귀 혜택'
        }
        
        print(f"\n세그먼트별 마케팅 전략:")
        for segment in segment_analysis.index:
            count = segment_analysis.loc[segment, 'Customer_Count']
            percentage = segment_analysis.loc[segment, 'Percentage']
            strategy = strategies.get(segment, '전략 수립 필요')
            print(f"\n{segment} ({count}명, {percentage}%):")
            print(f"  전략: {strategy}")
        
        return rfm, customers, transactions_df


# =============================================================================
# 실행 함수들
# =============================================================================

def demonstrate_numpy():
    """NumPy 시연"""
    print("NumPy 라이브러리 학습")
    print("=" * 70)
    
    NumPyBasics.array_creation_demo()
    NumPyBasics.indexing_slicing_demo()
    NumPyBasics.array_operations_demo()
    
    NumPyAdvanced.broadcasting_demo()
    NumPyAdvanced.linear_algebra_demo()
    NumPyAdvanced.performance_comparison()


def demonstrate_pandas():
    """Pandas 시연"""
    print("\nPandas 라이브러리 학습")
    print("=" * 70)
    
    PandasBasics.series_demo()
    PandasBasics.dataframe_creation_demo()
    df = PandasBasics.dataframe_operations_demo()
    
    PandasAdvanced.data_cleaning_demo()
    PandasAdvanced.groupby_analysis_demo()
    PandasAdvanced.data_merging_demo()
    PandasAdvanced.pivot_table_demo()


def demonstrate_projects():
    """실무 프로젝트 시연"""
    print("\n실무 데이터 분석 프로젝트")
    print("=" * 70)
    
    # 매출 분석
    sales_df = DataAnalysisProject.sales_analysis_project()
    
    # 고객 세분화
    rfm, customers, transactions = DataAnalysisProject.customer_segmentation_project()


def performance_tips():
    """성능 최적화 팁"""
    print("\n성능 최적화 팁")
    print("=" * 50)
    
    # 큰 데이터셋 생성
    size = 100000
    df = pd.DataFrame({
        'A': np.random.randn(size),
        'B': np.random.randn(size),
        'C': np.random.choice(['X', 'Y', 'Z'], size),
        'D': np.random.randint(1, 100, size)
    })
    
    print(f"테스트 데이터: {size:,}행")
    
    # 1. 벡터화 연산 vs 반복문
    print("\n1. 벡터화 연산 vs 반복문")
    
    # 반복문 방식
    start_time = time.time()
    result_loop = []
    for val in df['A']:
        result_loop.append(val * 2)
    loop_time = time.time() - start_time
    
    # 벡터화 방식
    start_time = time.time()
    result_vectorized = df['A'] * 2
    vectorized_time = time.time() - start_time
    
    print(f"반복문: {loop_time:.4f}초")
    print(f"벡터화: {vectorized_time:.4f}초")
    print(f"속도 향상: {loop_time / vectorized_time:.1f}배")
    
    # 2. query vs boolean indexing
    print(f"\n2. Query vs Boolean Indexing")
    
    # Boolean indexing
    start_time = time.time()
    result_bool = df[(df['D'] > 50) & (df['C'] == 'X')]
    bool_time = time.time() - start_time
    
    # Query 방식
    start_time = time.time()
    result_query = df.query("D > 50 and C == 'X'")
    query_time = time.time() - start_time
    
    print(f"Boolean indexing: {bool_time:.4f}초")
    print(f"Query: {query_time:.4f}초")
    print(f"결과 동일성: {result_bool.equals(result_query)}")
    
    # 3. 메모리 사용량 최적화
    print(f"\n3. 메모리 최적화")
    
    # 데이터 타입 최적화 전
    memory_before = df.memory_usage(deep=True).sum()
    
    # 정수 컬럼 최적화
    df['D'] = pd.to_numeric(df['D'], downcast='integer')
    
    # 카테고리 컬럼 최적화
    df['C'] = df['C'].astype('category')
    
    memory_after = df.memory_usage(deep=True).sum()
    
    print(f"최적화 전 메모리: {memory_before:,} bytes")
    print(f"최적화 후 메모리: {memory_after:,} bytes")
    print(f"메모리 절약: {(memory_before - memory_after) / memory_before * 100:.1f}%")
    
    # 4. Chunking으로 대용량 데이터 처리
    print(f"\n4. 청킹 처리 시뮬레이션")
    
    # 가상의 대용량 데이터 처리
    chunk_size = 10000
    total_sum = 0
    chunk_count = 0
    
    for i in range(0, len(df), chunk_size):
        chunk = df.iloc[i:i+chunk_size]
        chunk_sum = chunk['A'].sum()
        total_sum += chunk_sum
        chunk_count += 1
    
    direct_sum = df['A'].sum()
    
    print(f"청킹 처리 결과: {total_sum:.4f} ({chunk_count}개 청크)")
    print(f"직접 계산 결과: {direct_sum:.4f}")
    print(f"결과 차이: {abs(total_sum - direct_sum):.10f}")


if __name__ == "__main__":
    print("NumPy와 Pandas를 이용한 데이터 처리 학습")
    print("=" * 70)
    
    try:
        demonstrate_numpy()
        demonstrate_pandas()
        demonstrate_projects()
        performance_tips()
        
        print(f"\n학습 완료! 다음 단계:")
        print("- 시각화: Matplotlib, Seaborn")
        print("- 웹 스크래핑: Requests, BeautifulSoup")
        print("- 웹 프레임워크: Flask")
        
    except ImportError as e:
        print(f"라이브러리 설치 필요: {e}")
        print("다음 명령어로 설치하세요:")
        print("pip install numpy pandas openpyxl")