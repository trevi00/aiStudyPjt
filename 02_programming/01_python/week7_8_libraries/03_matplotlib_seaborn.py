"""
Python Week 7-8: 라이브러리와 프레임워크 - Matplotlib과 Seaborn 시각화

데이터 시각화는 데이터 분석의 핵심입니다. Matplotlib은 기본적인 플롯을,
Seaborn은 통계적 시각화를 쉽고 아름답게 만들어줍니다.

주요 학습 내용:
1. Matplotlib 기초 - 기본 플롯, 스타일링, 레이아웃
2. Matplotlib 고급 - 서브플롯, 애니메이션, 인터랙티브
3. Seaborn 기초 - 통계 플롯, 테마, 팔레트
4. Seaborn 고급 - 다변량 분석, 회귀 분석, 분포 분석
5. 실무 대시보드 구현
6. 시각화 최적화 및 내보내기

설치 필요: pip install matplotlib seaborn
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
import seaborn as sns
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# 시각화 품질 설정
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300

# 시드 설정
np.random.seed(42)


# =============================================================================
# 1. Matplotlib 기초
# =============================================================================

class MatplotlibBasics:
    """Matplotlib 기본 사용법"""
    
    @staticmethod
    def basic_plots_demo():
        """기본 플롯 유형들"""
        print("Matplotlib 기본 플롯")
        print("=" * 50)
        
        # 데이터 준비
        x = np.linspace(0, 10, 100)
        y1 = np.sin(x)
        y2 = np.cos(x)
        y3 = np.sin(x) * np.exp(-x/5)
        
        # 서브플롯 생성
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Matplotlib 기본 플롯 유형들', fontsize=16, fontweight='bold')
        
        # 1. 라인 플롯
        axes[0, 0].plot(x, y1, 'b-', label='sin(x)', linewidth=2)
        axes[0, 0].plot(x, y2, 'r--', label='cos(x)', linewidth=2)
        axes[0, 0].set_title('Line Plot')
        axes[0, 0].set_xlabel('X')
        axes[0, 0].set_ylabel('Y')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 산점도
        n_points = 50
        x_scatter = np.random.randn(n_points)
        y_scatter = x_scatter + np.random.randn(n_points) * 0.5
        colors = np.random.rand(n_points)
        
        scatter = axes[0, 1].scatter(x_scatter, y_scatter, c=colors, alpha=0.7, s=60)
        axes[0, 1].set_title('Scatter Plot')
        axes[0, 1].set_xlabel('X')
        axes[0, 1].set_ylabel('Y')
        plt.colorbar(scatter, ax=axes[0, 1])
        
        # 3. 히스토그램
        data = np.random.normal(100, 15, 1000)
        axes[1, 0].hist(data, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[1, 0].axvline(np.mean(data), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(data):.1f}')
        axes[1, 0].set_title('Histogram')
        axes[1, 0].set_xlabel('Value')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        
        # 4. 바 차트
        categories = ['A', 'B', 'C', 'D', 'E']
        values = [23, 45, 56, 78, 32]
        colors_bar = ['red', 'green', 'blue', 'orange', 'purple']
        
        bars = axes[1, 1].bar(categories, values, color=colors_bar, alpha=0.7)
        axes[1, 1].set_title('Bar Chart')
        axes[1, 1].set_xlabel('Category')
        axes[1, 1].set_ylabel('Value')
        
        # 바 위에 값 표시
        for bar, value in zip(bars, values):
            height = bar.get_height()
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + 1,
                           f'{value}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('matplotlib_basic_plots.png', bbox_inches='tight')
        plt.show()
        
        print("기본 플롯 생성 완료")
        return fig
    
    @staticmethod
    def styling_demo():
        """스타일링과 커스터마이징"""
        print("\n스타일링과 커스터마이징")
        print("=" * 50)
        
        # 데이터 준비
        x = np.linspace(0, 2*np.pi, 100)
        y1 = np.sin(x)
        y2 = np.cos(x)
        
        # 스타일 설정
        plt.style.use('seaborn-v0_8')  # 스타일 테마 적용
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 왼쪽: 기본 스타일
        ax1.plot(x, y1, label='sin(x)')
        ax1.plot(x, y2, label='cos(x)')
        ax1.set_title('기본 스타일')
        ax1.legend()
        
        # 오른쪽: 커스텀 스타일
        ax2.plot(x, y1, color='#FF6B6B', linewidth=3, linestyle='-', 
                marker='o', markersize=4, markevery=10, label='sin(x)')
        ax2.plot(x, y2, color='#4ECDC4', linewidth=3, linestyle='--', 
                marker='s', markersize=4, markevery=10, label='cos(x)')
        
        ax2.set_title('커스텀 스타일', fontsize=14, fontweight='bold', color='darkblue')
        ax2.set_xlabel('X 축', fontsize=12, color='darkgreen')
        ax2.set_ylabel('Y 축', fontsize=12, color='darkgreen')
        
        # 배경 색상 설정
        ax2.set_facecolor('#F8F8FF')
        
        # 그리드 커스터마이징
        ax2.grid(True, linestyle=':', alpha=0.7, color='gray')
        
        # 범례 커스터마이징
        legend = ax2.legend(frameon=True, shadow=True, framealpha=0.9, 
                           fancybox=True, borderpad=1)
        legend.get_frame().set_facecolor('white')
        
        # 축 범위와 눈금 설정
        ax2.set_xlim(0, 2*np.pi)
        ax2.set_ylim(-1.2, 1.2)
        ax2.set_xticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
        ax2.set_xticklabels(['0', 'π/2', 'π', '3π/2', '2π'])
        
        plt.tight_layout()
        plt.savefig('matplotlib_styling.png', bbox_inches='tight')
        plt.show()
        
        # 사용 가능한 스타일 출력
        print("사용 가능한 스타일:")
        for style in plt.style.available[:10]:  # 처음 10개만 출력
            print(f"  - {style}")
        
        plt.style.use('default')  # 기본 스타일로 복원
        
        return fig
    
    @staticmethod
    def advanced_layouts_demo():
        """고급 레이아웃"""
        print("\n고급 레이아웃")
        print("=" * 50)
        
        # GridSpec을 이용한 복잡한 레이아웃
        fig = plt.figure(figsize=(15, 10))
        gs = GridSpec(3, 4, figure=fig, height_ratios=[1, 2, 1], width_ratios=[1, 1, 1, 1])
        
        # 제목
        fig.suptitle('복잡한 레이아웃 예제', fontsize=16, fontweight='bold')
        
        # 상단 전체 영역
        ax1 = fig.add_subplot(gs[0, :])
        x = np.linspace(0, 10, 100)
        ax1.plot(x, np.sin(x), 'b-', linewidth=2)
        ax1.set_title('전체 너비 플롯')
        ax1.set_ylabel('sin(x)')
        
        # 중간 왼쪽 2x2
        ax2 = fig.add_subplot(gs[1, :2])
        data = np.random.randn(1000)
        ax2.hist(data, bins=30, alpha=0.7, color='green')
        ax2.set_title('히스토그램 (2칸 너비)')
        ax2.set_ylabel('빈도')
        
        # 중간 오른쪽 위
        ax3 = fig.add_subplot(gs[1, 2])
        categories = ['A', 'B', 'C', 'D']
        values = [20, 35, 30, 35]
        ax3.pie(values, labels=categories, autopct='%1.1f%%')
        ax3.set_title('파이 차트')
        
        # 중간 오른쪽 아래
        ax4 = fig.add_subplot(gs[1, 3])
        x_scatter = np.random.randn(50)
        y_scatter = np.random.randn(50)
        ax4.scatter(x_scatter, y_scatter, alpha=0.6)
        ax4.set_title('산점도')
        
        # 하단 영역들
        ax5 = fig.add_subplot(gs[2, 0])
        ax5.bar(['X', 'Y'], [10, 15], color=['red', 'blue'])
        ax5.set_title('바 차트 1')
        
        ax6 = fig.add_subplot(gs[2, 1])
        ax6.bar(['P', 'Q'], [8, 12], color=['orange', 'purple'])
        ax6.set_title('바 차트 2')
        
        ax7 = fig.add_subplot(gs[2, 2:])
        x_line = np.linspace(0, 5, 50)
        ax7.plot(x_line, x_line**2, 'r-', label='x²')
        ax7.plot(x_line, x_line**3, 'g--', label='x³')
        ax7.legend()
        ax7.set_title('다항식 함수')
        ax7.set_xlabel('x')
        
        plt.tight_layout()
        plt.savefig('matplotlib_advanced_layout.png', bbox_inches='tight')
        plt.show()
        
        return fig


class MatplotlibAdvanced:
    """Matplotlib 고급 기능"""
    
    @staticmethod
    def interactive_plots_demo():
        """인터랙티브 플롯"""
        print("\n인터랙티브 플롯")
        print("=" * 50)
        
        # 3D 플롯
        fig = plt.figure(figsize=(15, 5))
        
        # 3D 서피스 플롯
        ax1 = fig.add_subplot(131, projection='3d')
        
        x = np.linspace(-5, 5, 50)
        y = np.linspace(-5, 5, 50)
        X, Y = np.meshgrid(x, y)
        Z = np.sin(np.sqrt(X**2 + Y**2))
        
        surf = ax1.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
        ax1.set_title('3D Surface Plot')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        fig.colorbar(surf, ax=ax1, shrink=0.5)
        
        # 컨투어 플롯
        ax2 = fig.add_subplot(132)
        contour = ax2.contourf(X, Y, Z, levels=20, cmap='viridis')
        ax2.contour(X, Y, Z, levels=20, colors='black', alpha=0.4, linewidths=0.5)
        ax2.set_title('Contour Plot')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        fig.colorbar(contour, ax=ax2)
        
        # 히트맵
        ax3 = fig.add_subplot(133)
        data_heatmap = np.random.randn(10, 10)
        im = ax3.imshow(data_heatmap, cmap='RdYlBu', aspect='auto')
        ax3.set_title('Heatmap')
        ax3.set_xlabel('X Index')
        ax3.set_ylabel('Y Index')
        fig.colorbar(im, ax=ax3)
        
        plt.tight_layout()
        plt.savefig('matplotlib_interactive.png', bbox_inches='tight')
        plt.show()
        
        return fig
    
    @staticmethod
    def create_animated_plot():
        """애니메이션 플롯 생성"""
        print("\n애니메이션 플롯")
        print("=" * 50)
        
        # 데이터 준비
        x = np.linspace(0, 2*np.pi, 100)
        
        # 애니메이션 설정
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_xlim(0, 2*np.pi)
        ax.set_ylim(-2, 2)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title('사인파 애니메이션')
        ax.grid(True, alpha=0.3)
        
        line1, = ax.plot([], [], 'b-', linewidth=2, label='sin(x + φ)')
        line2, = ax.plot([], [], 'r-', linewidth=2, label='cos(x + φ)')
        ax.legend()
        
        def animate(frame):
            # 위상 변화
            phase = frame * 0.1
            y1 = np.sin(x + phase)
            y2 = np.cos(x + phase)
            
            line1.set_data(x, y1)
            line2.set_data(x, y2)
            
            return line1, line2
        
        # 애니메이션 생성 (실제 실행시에는 주석 해제)
        # anim = animation.FuncAnimation(fig, animate, frames=200, interval=50, blit=True)
        # anim.save('sine_animation.gif', writer='pillow', fps=20)
        
        # 정적 프레임 몇 개 보여주기
        for i in range(0, 4):
            phase = i * np.pi/4
            y1 = np.sin(x + phase)
            y2 = np.cos(x + phase)
            
            if i == 0:
                ax.plot(x, y1, 'b-', linewidth=2, alpha=0.3)
                ax.plot(x, y2, 'r-', linewidth=2, alpha=0.3)
            else:
                ax.plot(x, y1, 'b-', linewidth=1, alpha=0.2)
                ax.plot(x, y2, 'r-', linewidth=1, alpha=0.2)
        
        plt.savefig('matplotlib_animation_frames.png', bbox_inches='tight')
        plt.show()
        
        print("애니메이션 프레임 생성 완료")
        return fig
    
    @staticmethod
    def custom_annotations_demo():
        """주석과 텍스트 추가"""
        print("\n주석과 텍스트 추가")
        print("=" * 50)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 왼쪽: 주식 차트 스타일
        dates = pd.date_range('2023-01-01', periods=100)
        prices = 100 + np.cumsum(np.random.randn(100) * 0.5)
        
        ax1.plot(dates, prices, 'b-', linewidth=2)
        ax1.set_title('주식 가격 차트', fontsize=14, fontweight='bold')
        ax1.set_ylabel('가격 ($)')
        
        # 최고점과 최저점 표시
        max_idx = np.argmax(prices)
        min_idx = np.argmin(prices)
        
        ax1.annotate(f'최고점\n${prices[max_idx]:.2f}', 
                    xy=(dates[max_idx], prices[max_idx]),
                    xytext=(dates[max_idx], prices[max_idx] + 5),
                    arrowprops=dict(arrowstyle='->', color='red', lw=2),
                    fontsize=10, ha='center', color='red',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.7))
        
        ax1.annotate(f'최저점\n${prices[min_idx]:.2f}', 
                    xy=(dates[min_idx], prices[min_idx]),
                    xytext=(dates[min_idx], prices[min_idx] - 5),
                    arrowprops=dict(arrowstyle='->', color='blue', lw=2),
                    fontsize=10, ha='center', color='blue',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))
        
        # 회전된 날짜 레이블
        ax1.tick_params(axis='x', rotation=45)
        
        # 오른쪽: 수학 함수 설명
        x = np.linspace(-2*np.pi, 2*np.pi, 1000)
        y1 = np.sin(x)
        y2 = np.cos(x)
        y3 = np.tan(x)
        
        ax2.plot(x, y1, 'b-', label='sin(x)', linewidth=2)
        ax2.plot(x, y2, 'r-', label='cos(x)', linewidth=2)
        ax2.plot(x, np.clip(y3, -3, 3), 'g-', label='tan(x)', linewidth=2)
        
        ax2.set_title('삼각함수', fontsize=14, fontweight='bold')
        ax2.set_xlabel('x (라디안)')
        ax2.set_ylabel('y')
        ax2.set_ylim(-3, 3)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 특정 점들 표시
        special_points = [0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi]
        point_labels = ['0', 'π/2', 'π', '3π/2', '2π']
        
        for point, label in zip(special_points, point_labels):
            ax2.axvline(x=point, color='gray', linestyle='--', alpha=0.5)
            ax2.text(point, -2.5, label, ha='center', va='center', 
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
        
        # 수식 텍스트 추가
        ax2.text(-5, 2.5, r'$y = \sin(x)$', fontsize=12, color='blue',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))
        ax2.text(-5, 2, r'$y = \cos(x)$', fontsize=12, color='red',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightcoral', alpha=0.7))
        ax2.text(-5, 1.5, r'$y = \tan(x)$', fontsize=12, color='green',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.7))
        
        plt.tight_layout()
        plt.savefig('matplotlib_annotations.png', bbox_inches='tight')
        plt.show()
        
        return fig


# =============================================================================
# 2. Seaborn 기초
# =============================================================================

class SeabornBasics:
    """Seaborn 기본 사용법"""
    
    @staticmethod
    def create_sample_dataset():
        """분석용 샘플 데이터셋 생성"""
        np.random.seed(42)
        
        n_samples = 1000
        
        # 고객 데이터
        ages = np.random.normal(35, 12, n_samples).astype(int).clip(18, 70)
        genders = np.random.choice(['Male', 'Female'], n_samples)
        education_levels = np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], 
                                          n_samples, p=[0.3, 0.4, 0.25, 0.05])
        cities = np.random.choice(['Seoul', 'Busan', 'Incheon', 'Daegu', 'Gwangju'], 
                                 n_samples, p=[0.4, 0.2, 0.15, 0.15, 0.1])
        
        # 소득 (교육 수준과 연령에 따라 결정)
        base_income = 30000
        education_bonus = {'High School': 0, 'Bachelor': 15000, 'Master': 30000, 'PhD': 50000}
        age_bonus = (ages - 18) * 800  # 나이에 따른 경력 보너스
        
        incomes = []
        for i in range(n_samples):
            income = (base_income + 
                     education_bonus[education_levels[i]] + 
                     age_bonus[i] + 
                     np.random.normal(0, 8000))
            incomes.append(max(20000, income))  # 최소 소득 보장
        
        # 소비 (소득의 60-90%)
        spending_ratios = np.random.uniform(0.6, 0.9, n_samples)
        spendings = [income * ratio for income, ratio in zip(incomes, spending_ratios)]
        
        # 만족도 (소득과 양의 상관관계)
        satisfaction_base = (np.array(incomes) - 20000) / 80000 * 7 + 3  # 3-10 범위
        satisfactions = satisfaction_base + np.random.normal(0, 1, n_samples)
        satisfactions = np.clip(satisfactions, 1, 10)
        
        # 제품 카테고리별 선호도
        categories = ['Electronics', 'Fashion', 'Food', 'Travel', 'Books']
        preferences = {}
        for category in categories:
            preferences[category] = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
        
        # DataFrame 생성
        df = pd.DataFrame({
            'age': ages,
            'gender': genders,
            'education': education_levels,
            'city': cities,
            'income': incomes,
            'spending': spendings,
            'satisfaction': satisfactions
        })
        
        # 선호도 컬럼 추가
        for category, pref in preferences.items():
            df[f'prefers_{category.lower()}'] = pref
        
        return df
    
    @staticmethod
    def distribution_plots_demo():
        """분포 플롯"""
        print("\nSeaborn 분포 플롯")
        print("=" * 50)
        
        df = SeabornBasics.create_sample_dataset()
        
        # 스타일 설정
        sns.set_style("whitegrid")
        sns.set_palette("husl")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Seaborn 분포 플롯', fontsize=16, fontweight='bold')
        
        # 1. 히스토그램
        sns.histplot(data=df, x='income', kde=True, ax=axes[0, 0])
        axes[0, 0].set_title('소득 분포 (히스토그램 + KDE)')
        axes[0, 0].set_xlabel('소득')
        
        # 2. 박스플롯
        sns.boxplot(data=df, x='education', y='income', ax=axes[0, 1])
        axes[0, 1].set_title('교육 수준별 소득 (박스플롯)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. 바이올린 플롯
        sns.violinplot(data=df, x='gender', y='satisfaction', ax=axes[0, 2])
        axes[0, 2].set_title('성별 만족도 (바이올린 플롯)')
        
        # 4. 스트립 플롯
        sns.stripplot(data=df.sample(200), x='city', y='spending', 
                     size=4, alpha=0.7, ax=axes[1, 0])
        axes[1, 0].set_title('도시별 소비 (스트립 플롯)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. 스웜 플롯
        sns.swarmplot(data=df.sample(300), x='education', y='age', 
                     size=3, ax=axes[1, 1])
        axes[1, 1].set_title('교육 수준별 나이 (스웜 플롯)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 6. KDE 플롯
        sns.kdeplot(data=df, x='income', y='spending', ax=axes[1, 2])
        axes[1, 2].set_title('소득-소비 밀도 (KDE)')
        
        plt.tight_layout()
        plt.savefig('seaborn_distributions.png', bbox_inches='tight')
        plt.show()
        
        print("분포 플롯 생성 완료")
        return df
    
    @staticmethod
    def categorical_plots_demo():
        """범주형 데이터 플롯"""
        print("\n범주형 데이터 플롯")
        print("=" * 50)
        
        df = SeabornBasics.create_sample_dataset()
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Seaborn 범주형 플롯', fontsize=16, fontweight='bold')
        
        # 1. 카운트 플롯
        sns.countplot(data=df, x='education', ax=axes[0, 0])
        axes[0, 0].set_title('교육 수준 분포')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. 바 플롯
        sns.barplot(data=df, x='city', y='income', ax=axes[0, 1])
        axes[0, 1].set_title('도시별 평균 소득')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. 포인트 플롯
        sns.pointplot(data=df, x='education', y='satisfaction', 
                     hue='gender', ax=axes[0, 2])
        axes[0, 2].set_title('교육-만족도 (성별)')
        axes[0, 2].tick_params(axis='x', rotation=45)
        
        # 4. 히트맵 (상관관계)
        numeric_cols = ['age', 'income', 'spending', 'satisfaction']
        correlation_matrix = df[numeric_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', 
                   center=0, ax=axes[1, 0])
        axes[1, 0].set_title('수치형 변수 상관관계')
        
        # 5. 클러스터맵 준비를 위한 피벗 테이블
        pivot_data = df.groupby(['education', 'city'])['income'].mean().unstack()
        sns.heatmap(pivot_data, annot=True, fmt='.0f', cmap='viridis', ax=axes[1, 1])
        axes[1, 1].set_title('교육-도시별 평균 소득')
        
        # 6. 선호도 히트맵
        pref_cols = [col for col in df.columns if col.startswith('prefers_')]
        pref_by_education = df.groupby('education')[pref_cols].mean()
        pref_by_education.columns = [col.replace('prefers_', '') for col in pref_cols]
        sns.heatmap(pref_by_education, annot=True, cmap='YlOrRd', ax=axes[1, 2])
        axes[1, 2].set_title('교육 수준별 선호도')
        
        plt.tight_layout()
        plt.savefig('seaborn_categorical.png', bbox_inches='tight')
        plt.show()
        
        return df


class SeabornAdvanced:
    """Seaborn 고급 기능"""
    
    @staticmethod
    def regression_plots_demo():
        """회귀 분석 플롯"""
        print("\nSeaborn 회귀 분석 플롯")
        print("=" * 50)
        
        df = SeabornBasics.create_sample_dataset()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Seaborn 회귀 분석 플롯', fontsize=16, fontweight='bold')
        
        # 1. 기본 회귀 플롯
        sns.regplot(data=df, x='income', y='spending', ax=axes[0, 0])
        axes[0, 0].set_title('소득-소비 회귀 분석')
        
        # 2. 범주별 회귀 플롯
        sns.lmplot(data=df.sample(400), x='age', y='income', hue='gender', 
                  height=5, aspect=1.2)
        plt.title('나이-소득 (성별)')
        plt.savefig('seaborn_lmplot.png', bbox_inches='tight')
        plt.show()
        
        # 3. 잔차 플롯
        sns.residplot(data=df, x='income', y='spending', ax=axes[0, 1])
        axes[0, 1].set_title('소득-소비 잔차 플롯')
        
        # 4. 다항 회귀
        sns.regplot(data=df, x='age', y='satisfaction', order=2, ax=axes[1, 0])
        axes[1, 0].set_title('나이-만족도 (2차 다항식)')
        
        # 5. 로버스트 회귀
        sns.regplot(data=df, x='income', y='spending', robust=True, ax=axes[1, 1])
        axes[1, 1].set_title('소득-소비 (로버스트 회귀)')
        
        plt.tight_layout()
        plt.savefig('seaborn_regression.png', bbox_inches='tight')
        plt.show()
        
        return df
    
    @staticmethod
    def multivariate_plots_demo():
        """다변량 분석 플롯"""
        print("\n다변량 분석 플롯")
        print("=" * 50)
        
        df = SeabornBasics.create_sample_dataset()
        
        # 1. 페어플롯
        numeric_cols = ['age', 'income', 'spending', 'satisfaction']
        sample_df = df[numeric_cols + ['gender', 'education']].sample(300)
        
        g = sns.pairplot(sample_df, hue='gender', diag_kind='kde')
        g.fig.suptitle('변수 간 관계 (성별)', y=1.02)
        plt.savefig('seaborn_pairplot.png', bbox_inches='tight')
        plt.show()
        
        # 2. 패싯그리드
        g = sns.FacetGrid(df.sample(400), col='education', row='gender', 
                         margin_titles=True, height=4)
        g.map(sns.scatterplot, 'income', 'spending', alpha=0.7)
        g.add_legend(title='교육 x 성별')
        plt.savefig('seaborn_facetgrid.png', bbox_inches='tight')
        plt.show()
        
        # 3. 조인트플롯
        g = sns.jointplot(data=df, x='income', y='spending', kind='hex', height=8)
        g.fig.suptitle('소득-소비 조인트플롯')
        plt.savefig('seaborn_jointplot.png', bbox_inches='tight')
        plt.show()
        
        return df
    
    @staticmethod
    def custom_styling_demo():
        """커스텀 스타일링"""
        print("\n커스텀 스타일링")
        print("=" * 50)
        
        df = SeabornBasics.create_sample_dataset()
        
        # 커스텀 팔레트 생성
        custom_palette = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A", "#98D8C8"]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Seaborn 커스텀 스타일링', fontsize=16, fontweight='bold')
        
        # 1. 커스텀 컬러 팔레트
        sns.boxplot(data=df, x='city', y='income', palette=custom_palette, ax=axes[0, 0])
        axes[0, 0].set_title('커스텀 컬러 팔레트')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. 다양한 스타일
        with sns.axes_style("darkgrid"):
            sns.violinplot(data=df, x='education', y='satisfaction', 
                          palette="Set2", ax=axes[0, 1])
            axes[0, 1].set_title('Dark Grid 스타일')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. 컨텍스트 설정
        with sns.plotting_context("talk"):
            sns.scatterplot(data=df.sample(200), x='age', y='income', 
                           hue='gender', s=60, alpha=0.7, ax=axes[1, 0])
            axes[1, 0].set_title('Talk 컨텍스트 (큰 폰트)')
        
        # 4. 커스텀 테마
        sns.set_style("whitegrid", {"grid.color": ".6", "grid.linestyle": ":"})
        sns.barplot(data=df, x='education', y='income', 
                   palette="viridis", ax=axes[1, 1])
        axes[1, 1].set_title('커스텀 그리드 스타일')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('seaborn_custom_styling.png', bbox_inches='tight')
        plt.show()
        
        # 사용 가능한 팔레트 보기
        print("\n사용 가능한 팔레트:")
        palettes = ['deep', 'muted', 'pastel', 'bright', 'dark', 'colorblind']
        for palette in palettes:
            print(f"  - {palette}")
        
        return df


# =============================================================================
# 3. 실무 대시보드 구현
# =============================================================================

class BusinessDashboard:
    """실무 비즈니스 대시보드"""
    
    @staticmethod
    def create_comprehensive_dataset():
        """종합 비즈니스 데이터셋 생성"""
        np.random.seed(42)
        
        # 6개월간의 일별 데이터
        dates = pd.date_range('2023-07-01', '2023-12-31', freq='D')
        
        # 제품 카테고리
        categories = ['Electronics', 'Fashion', 'Home', 'Sports', 'Books']
        
        # 지역
        regions = ['Seoul', 'Busan', 'Incheon', 'Daegu', 'Others']
        
        # 고객 세그먼트
        segments = ['Premium', 'Standard', 'Budget']
        
        # 데이터 생성
        data = []
        
        for date in dates:
            # 요일 효과
            weekday = date.weekday()
            weekend_multiplier = 1.3 if weekday >= 5 else 1.0
            
            # 계절 효과
            month = date.month
            if month in [11, 12]:  # 연말
                seasonal_multiplier = 1.4
            elif month in [7, 8]:  # 여름
                seasonal_multiplier = 1.1
            else:
                seasonal_multiplier = 1.0
            
            for category in categories:
                for region in regions:
                    for segment in segments:
                        # 기본 판매량
                        base_sales = np.random.poisson(20)
                        
                        # 카테고리별 특성
                        if category == 'Electronics':
                            category_mult = 1.5
                        elif category == 'Fashion':
                            category_mult = 1.2
                        else:
                            category_mult = 1.0
                        
                        # 지역별 특성
                        if region == 'Seoul':
                            region_mult = 1.8
                        elif region == 'Busan':
                            region_mult = 1.2
                        else:
                            region_mult = 1.0
                        
                        # 세그먼트별 특성
                        if segment == 'Premium':
                            segment_mult = 0.7  # 적은 수량, 높은 가격
                            avg_price = 150
                        elif segment == 'Standard':
                            segment_mult = 1.0
                            avg_price = 80
                        else:  # Budget
                            segment_mult = 1.5  # 많은 수량, 낮은 가격
                            avg_price = 40
                        
                        # 최종 판매량 계산
                        sales_qty = int(base_sales * weekend_multiplier * seasonal_multiplier * 
                                      category_mult * region_mult * segment_mult)
                        
                        # 가격 변동
                        price = avg_price + np.random.normal(0, avg_price * 0.1)
                        price = max(10, price)  # 최소 가격
                        
                        # 수익률
                        profit_margin = np.random.uniform(0.15, 0.35)
                        
                        data.append({
                            'date': date,
                            'category': category,
                            'region': region,
                            'segment': segment,
                            'sales_qty': sales_qty,
                            'unit_price': price,
                            'revenue': sales_qty * price,
                            'profit_margin': profit_margin,
                            'profit': sales_qty * price * profit_margin
                        })
        
        df = pd.DataFrame(data)
        df['month'] = df['date'].dt.month
        df['weekday'] = df['date'].dt.day_name()
        df['week'] = df['date'].dt.isocalendar().week
        
        return df
    
    @staticmethod
    def create_executive_dashboard():
        """임원진 대시보드"""
        print("\n임원진 대시보드 생성")
        print("=" * 50)
        
        df = BusinessDashboard.create_comprehensive_dataset()
        
        # 대시보드 레이아웃
        fig = plt.figure(figsize=(20, 15))
        gs = GridSpec(4, 4, figure=fig, hspace=0.3, wspace=0.3)
        
        # 제목
        fig.suptitle('Executive Dashboard - 2023 Q3-Q4', fontsize=24, fontweight='bold', y=0.95)
        
        # 1. KPI 카드들 (상단)
        total_revenue = df['revenue'].sum()
        total_profit = df['profit'].sum()
        avg_margin = df['profit_margin'].mean()
        total_qty = df['sales_qty'].sum()
        
        # KPI 텍스트
        kpi_ax = fig.add_subplot(gs[0, :])
        kpi_ax.axis('off')
        
        kpi_text = f"""
        총 매출: ${total_revenue:,.0f}    총 이익: ${total_profit:,.0f}    평균 이익률: {avg_margin:.1%}    총 판매량: {total_qty:,}개
        """
        kpi_ax.text(0.5, 0.5, kpi_text, ha='center', va='center', fontsize=16, 
                   bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.7))
        
        # 2. 월별 매출 트렌드
        ax1 = fig.add_subplot(gs[1, :2])
        monthly_revenue = df.groupby('month')['revenue'].sum()
        ax1.plot(monthly_revenue.index, monthly_revenue.values, 'o-', linewidth=3, markersize=8)
        ax1.set_title('월별 매출 트렌드', fontsize=14, fontweight='bold')
        ax1.set_xlabel('월')
        ax1.set_ylabel('매출 ($)')
        ax1.grid(True, alpha=0.3)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
        
        # 3. 카테고리별 매출 비중
        ax2 = fig.add_subplot(gs[1, 2:])
        category_revenue = df.groupby('category')['revenue'].sum()
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
        wedges, texts, autotexts = ax2.pie(category_revenue.values, labels=category_revenue.index, 
                                          autopct='%1.1f%%', colors=colors, startangle=90)
        ax2.set_title('카테고리별 매출 비중', fontsize=14, fontweight='bold')
        
        # 4. 지역별 성과
        ax3 = fig.add_subplot(gs[2, :2])
        region_data = df.groupby('region').agg({'revenue': 'sum', 'profit': 'sum'}).reset_index()
        x = np.arange(len(region_data))
        width = 0.35
        
        bars1 = ax3.bar(x - width/2, region_data['revenue'], width, label='매출', alpha=0.8)
        bars2 = ax3.bar(x + width/2, region_data['profit'], width, label='이익', alpha=0.8)
        
        ax3.set_title('지역별 매출 vs 이익', fontsize=14, fontweight='bold')
        ax3.set_xlabel('지역')
        ax3.set_xticks(x)
        ax3.set_xticklabels(region_data['region'])
        ax3.legend()
        ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
        
        # 5. 세그먼트별 이익률
        ax4 = fig.add_subplot(gs[2, 2:])
        segment_margin = df.groupby('segment')['profit_margin'].mean()
        bars = ax4.bar(segment_margin.index, segment_margin.values, 
                      color=['gold', 'silver', 'lightcoral'])
        ax4.set_title('세그먼트별 평균 이익률', fontsize=14, fontweight='bold')
        ax4.set_ylabel('이익률')
        ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1%}'))
        
        # 바 위에 값 표시
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.1%}', ha='center', va='bottom')
        
        # 6. 요일별 판매 패턴
        ax5 = fig.add_subplot(gs[3, :2])
        weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        weekday_sales = df.groupby('weekday')['sales_qty'].mean().reindex(weekday_order)
        
        colors_weekday = ['lightblue' if day in ['Saturday', 'Sunday'] else 'lightsteelblue' 
                         for day in weekday_order]
        bars = ax5.bar(range(len(weekday_order)), weekday_sales.values, color=colors_weekday)
        ax5.set_title('요일별 평균 판매량', fontsize=14, fontweight='bold')
        ax5.set_xlabel('요일')
        ax5.set_ylabel('평균 판매량')
        ax5.set_xticks(range(len(weekday_order)))
        ax5.set_xticklabels([day[:3] for day in weekday_order])
        
        # 7. 상위 성과 제품-지역 조합
        ax6 = fig.add_subplot(gs[3, 2:])
        top_combinations = df.groupby(['category', 'region'])['revenue'].sum().nlargest(10)
        
        y_pos = np.arange(len(top_combinations))
        bars = ax6.barh(y_pos, top_combinations.values)
        ax6.set_title('상위 10개 제품-지역 조합', fontsize=14, fontweight='bold')
        ax6.set_xlabel('매출 ($)')
        ax6.set_yticks(y_pos)
        ax6.set_yticklabels([f"{cat}-{reg}" for cat, reg in top_combinations.index])
        ax6.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
        
        plt.savefig('executive_dashboard.png', bbox_inches='tight', dpi=300)
        plt.show()
        
        return df
    
    @staticmethod
    def create_marketing_dashboard():
        """마케팅 대시보드"""
        print("\n마케팅 대시보드 생성")
        print("=" * 50)
        
        df = BusinessDashboard.create_comprehensive_dataset()
        
        # 마케팅 지표 계산
        df['aov'] = df['revenue'] / df['sales_qty']  # Average Order Value
        
        # 고객 세그먼트별 분석
        segment_analysis = df.groupby('segment').agg({
            'sales_qty': 'sum',
            'revenue': 'sum',
            'aov': 'mean',
            'profit_margin': 'mean'
        }).round(2)
        
        # 시각화
        sns.set_style("whitegrid")
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Marketing Dashboard - Customer Insights', fontsize=16, fontweight='bold')
        
        # 1. 세그먼트별 매출 비교
        sns.barplot(x=segment_analysis.index, y=segment_analysis['revenue'], 
                   palette='viridis', ax=axes[0, 0])
        axes[0, 0].set_title('세그먼트별 총 매출')
        axes[0, 0].set_ylabel('매출 ($)')
        
        # 2. AOV 비교
        sns.barplot(x=segment_analysis.index, y=segment_analysis['aov'], 
                   palette='plasma', ax=axes[0, 1])
        axes[0, 1].set_title('세그먼트별 평균 주문 가치')
        axes[0, 1].set_ylabel('AOV ($)')
        
        # 3. 이익률 비교
        sns.barplot(x=segment_analysis.index, y=segment_analysis['profit_margin'], 
                   palette='coolwarm', ax=axes[0, 2])
        axes[0, 2].set_title('세그먼트별 평균 이익률')
        axes[0, 2].set_ylabel('이익률')
        
        # 4. 카테고리-세그먼트 히트맵
        pivot_revenue = df.pivot_table(values='revenue', index='category', 
                                     columns='segment', aggfunc='sum')
        sns.heatmap(pivot_revenue, annot=True, fmt='.0f', cmap='YlOrRd', ax=axes[1, 0])
        axes[1, 0].set_title('카테고리-세그먼트별 매출')
        
        # 5. 월별 트렌드 (세그먼트별)
        monthly_segment = df.groupby(['month', 'segment'])['revenue'].sum().unstack()
        monthly_segment.plot(kind='line', marker='o', ax=axes[1, 1])
        axes[1, 1].set_title('월별 세그먼트 매출 트렌드')
        axes[1, 1].set_xlabel('월')
        axes[1, 1].set_ylabel('매출 ($)')
        axes[1, 1].legend(title='Segment')
        
        # 6. 지역별 세그먼트 분포
        region_segment = df.groupby(['region', 'segment'])['sales_qty'].sum().unstack()
        region_segment_pct = region_segment.div(region_segment.sum(axis=1), axis=0)
        region_segment_pct.plot(kind='bar', stacked=True, ax=axes[1, 2])
        axes[1, 2].set_title('지역별 세그먼트 분포 비율')
        axes[1, 2].set_xlabel('지역')
        axes[1, 2].set_ylabel('비율')
        axes[1, 2].legend(title='Segment', bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('marketing_dashboard.png', bbox_inches='tight', dpi=300)
        plt.show()
        
        # 인사이트 출력
        print("\n마케팅 인사이트:")
        print(f"• 가장 높은 AOV: {segment_analysis['aov'].idxmax()} (${segment_analysis['aov'].max():.2f})")
        print(f"• 가장 높은 이익률: {segment_analysis['profit_margin'].idxmax()} ({segment_analysis['profit_margin'].max():.1%})")
        print(f"• 총 매출 기여도가 가장 높은 세그먼트: {segment_analysis['revenue'].idxmax()}")
        
        return df


# =============================================================================
# 실행 함수들
# =============================================================================

def demonstrate_matplotlib():
    """Matplotlib 시연"""
    print("Matplotlib 시각화 라이브러리 학습")
    print("=" * 70)
    
    MatplotlibBasics.basic_plots_demo()
    MatplotlibBasics.styling_demo()
    MatplotlibBasics.advanced_layouts_demo()
    
    MatplotlibAdvanced.interactive_plots_demo()
    MatplotlibAdvanced.create_animated_plot()
    MatplotlibAdvanced.custom_annotations_demo()


def demonstrate_seaborn():
    """Seaborn 시연"""
    print("\nSeaborn 통계 시각화 라이브러리 학습")
    print("=" * 70)
    
    df = SeabornBasics.distribution_plots_demo()
    SeabornBasics.categorical_plots_demo()
    
    SeabornAdvanced.regression_plots_demo()
    SeabornAdvanced.multivariate_plots_demo()
    SeabornAdvanced.custom_styling_demo()


def demonstrate_dashboards():
    """실무 대시보드 시연"""
    print("\n실무 대시보드 구현")
    print("=" * 70)
    
    df = BusinessDashboard.create_executive_dashboard()
    BusinessDashboard.create_marketing_dashboard()


def visualization_best_practices():
    """시각화 모범 사례"""
    print("\n시각화 모범 사례")
    print("=" * 50)
    
    tips = [
        "1. 목적에 맞는 차트 선택",
        "   - 비교: 막대 차트",
        "   - 분포: 히스토그램, 박스플롯",
        "   - 관계: 산점도",
        "   - 트렌드: 선 그래프",
        "",
        "2. 색상 사용 원칙",
        "   - 색맹 친화적 팔레트 사용",
        "   - 의미 있는 색상 구분",
        "   - 과도한 색상 사용 금지",
        "",
        "3. 텍스트와 레이블",
        "   - 명확한 제목과 축 레이블",
        "   - 적절한 폰트 크기",
        "   - 범례의 효과적 활용",
        "",
        "4. 데이터 밀도",
        "   - 과도한 정보 표시 피하기",
        "   - 중요한 정보 강조",
        "   - 적절한 여백 확보",
        "",
        "5. 상호작용성",
        "   - 드릴다운 기능",
        "   - 필터링 옵션",
        "   - 툴팁 정보 제공"
    ]
    
    for tip in tips:
        print(tip)
    
    # 예시: 좋은 vs 나쁜 시각화
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 나쁜 예시
    data_bad = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    colors_bad = ['red', 'green', 'blue', 'yellow', 'purple', 
                  'orange', 'pink', 'brown', 'gray', 'cyan']
    ax1.bar(range(10), data_bad, color=colors_bad)
    ax1.set_title('Bad: Too Many Colors, No Clear Message')
    
    # 좋은 예시
    categories = ['Q1', 'Q2', 'Q3', 'Q4']
    current_year = [85, 92, 78, 95]
    last_year = [80, 87, 75, 88]
    
    x = np.arange(len(categories))
    width = 0.35
    
    ax2.bar(x - width/2, current_year, width, label='2023', color='steelblue', alpha=0.8)
    ax2.bar(x + width/2, last_year, width, label='2022', color='lightcoral', alpha=0.8)
    
    ax2.set_title('Good: Clear Comparison with Consistent Colors')
    ax2.set_xlabel('Quarter')
    ax2.set_ylabel('Sales ($M)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('visualization_best_practices.png', bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    print("Matplotlib과 Seaborn을 이용한 데이터 시각화 학습")
    print("=" * 70)
    
    try:
        demonstrate_matplotlib()
        demonstrate_seaborn()
        demonstrate_dashboards()
        visualization_best_practices()
        
        print(f"\n학습 완료! 생성된 파일들:")
        print("- matplotlib_basic_plots.png")
        print("- matplotlib_styling.png")
        print("- matplotlib_advanced_layout.png")
        print("- matplotlib_interactive.png")
        print("- matplotlib_animation_frames.png")
        print("- matplotlib_annotations.png")
        print("- seaborn_distributions.png")
        print("- seaborn_categorical.png")
        print("- seaborn_lmplot.png")
        print("- seaborn_regression.png")
        print("- seaborn_pairplot.png")
        print("- seaborn_facetgrid.png")
        print("- seaborn_jointplot.png")
        print("- seaborn_custom_styling.png")
        print("- executive_dashboard.png")
        print("- marketing_dashboard.png")
        print("- visualization_best_practices.png")
        
        print(f"\n다음 단계:")
        print("- 웹 스크래핑: Requests, BeautifulSoup")
        print("- 웹 프레임워크: Flask")
        
    except ImportError as e:
        print(f"라이브러리 설치 필요: {e}")
        print("다음 명령어로 설치하세요:")
        print("pip install matplotlib seaborn")