# vector_utils.py
# 벡터 시각화 유틸리티 함수들
# 재사용 가능한 벡터 그리기 함수 모음

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def plot_vectors_2d(vectors, labels=None, colors=None, origin=(0, 0), 
                   figsize=(8, 6), title="벡터 시각화", 
                   xlim=None, ylim=None, grid=True, show_origin=True):
    """
    2D 벡터들을 화살표로 시각화하는 함수
    
    Parameters:
    -----------
    vectors : list of numpy arrays
        그릴 벡터들의 리스트 (각 벡터는 [x, y] 형태)
    labels : list of str, optional
        각 벡터의 라벨
    colors : list of str, optional
        각 벡터의 색상 (기본값: ['red', 'blue', 'green', 'orange', 'purple'])
    origin : tuple, optional
        벡터들의 시작점 (기본값: (0, 0))
    figsize : tuple, optional
        그래프 크기 (기본값: (8, 6))
    title : str, optional
        그래프 제목 (기본값: "벡터 시각화")
    xlim, ylim : tuple, optional
        x, y축 범위 (기본값: 자동 계산)
    grid : bool, optional
        격자 표시 여부 (기본값: True)
    show_origin : bool, optional
        원점 표시 여부 (기본값: True)
    
    Returns:
    --------
    fig, ax : matplotlib figure and axes objects
    """
    
    # 기본 색상 리스트
    default_colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
    
    # 벡터를 numpy array로 변환
    if not isinstance(vectors, list):
        vectors = [vectors]
    
    vectors = [np.array(v) for v in vectors]
    
    # 라벨 설정
    if labels is None:
        labels = [f'v{i+1}' for i in range(len(vectors))]
    
    # 색상 설정
    if colors is None:
        colors = default_colors[:len(vectors)]
    
    # 그래프 생성
    fig, ax = plt.subplots(figsize=figsize)
    
    # 각 벡터 그리기
    for i, (vector, label, color) in enumerate(zip(vectors, labels, colors)):
        if len(vector) != 2:
            raise ValueError(f"벡터 {i+1}은 2D 벡터가 아닙니다: {vector}")
        
        # 화살표 그리기
        ax.arrow(origin[0], origin[1], vector[0], vector[1],
                head_width=0.15, head_length=0.15,
                fc=color, ec=color, linewidth=2, label=label)
        
        # 벡터 끝점에 좌표 표시
        ax.annotate(f'({vector[0]:.1f}, {vector[1]:.1f})', 
                   xy=(origin[0] + vector[0], origin[1] + vector[1]),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=9, alpha=0.7)
    
    # 원점 표시
    if show_origin:
        ax.plot(origin[0], origin[1], 'ko', markersize=8, label='원점')
    
    # 축 범위 설정
    if xlim is None or ylim is None:
        # 모든 벡터를 고려한 자동 범위 계산
        all_x = [origin[0]] + [origin[0] + v[0] for v in vectors]
        all_y = [origin[1]] + [origin[1] + v[1] for v in vectors]
        
        margin = 0.5
        xlim = xlim or (min(all_x) - margin, max(all_x) + margin)
        ylim = ylim or (min(all_y) - margin, max(all_y) + margin)
    
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    
    # 그래프 설정
    if grid:
        ax.grid(True, alpha=0.3)
    
    ax.set_aspect('equal')
    ax.set_xlabel('X축')
    ax.set_ylabel('Y축')
    ax.set_title(title, fontsize=14)
    ax.legend()
    
    return fig, ax


def plot_vector_3d(vector, label=None, color='red', origin=(0, 0, 0),
                  figsize=(8, 6), title="3D 벡터", show_origin=True):
    """
    3D 벡터를 시각화하는 함수
    
    Parameters:
    -----------
    vector : numpy array
        3D 벡터 [x, y, z]
    label : str, optional
        벡터 라벨
    color : str, optional
        벡터 색상 (기본값: 'red')
    origin : tuple, optional
        벡터 시작점 (기본값: (0, 0, 0))
    figsize : tuple, optional
        그래프 크기
    title : str, optional
        그래프 제목
    show_origin : bool, optional
        원점 표시 여부
    
    Returns:
    --------
    fig, ax : matplotlib figure and axes objects
    """
    
    vector = np.array(vector)
    if len(vector) != 3:
        raise ValueError(f"3D 벡터가 아닙니다: {vector}")
    
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    # 벡터 그리기
    ax.quiver(origin[0], origin[1], origin[2], 
              vector[0], vector[1], vector[2],
              color=color, arrow_length_ratio=0.1, linewidth=3,
              label=label or f'벡터 {vector}')
    
    # 벡터 끝점 표시
    endpoint = (origin[0] + vector[0], origin[1] + vector[1], origin[2] + vector[2])
    ax.scatter(*endpoint, color='red', s=100)
    
    # 좌표 표시
    ax.text(endpoint[0], endpoint[1], endpoint[2], 
            f'  ({vector[0]:.1f}, {vector[1]:.1f}, {vector[2]:.1f})',
            fontsize=10)
    
    # 원점 표시
    if show_origin:
        ax.scatter(*origin, color='black', s=100, label='원점')
    
    # 축 설정
    ax.set_xlabel('X축')
    ax.set_ylabel('Y축')
    ax.set_zlabel('Z축')
    ax.set_title(title)
    ax.legend()
    
    return fig, ax


def plot_vector_operations(v1, v2, operation='add', figsize=(10, 8)):
    """
    벡터 연산 결과를 시각화하는 함수
    
    Parameters:
    -----------
    v1, v2 : numpy arrays
        입력 벡터들
    operation : str
        연산 종류 ('add', 'subtract', 'both')
    figsize : tuple
        그래프 크기
    
    Returns:
    --------
    fig, ax : matplotlib figure and axes objects
    """
    
    v1 = np.array(v1)
    v2 = np.array(v2)
    
    if operation == 'add':
        result = v1 + v2
        vectors = [v1, v2, result]
        labels = ['v1', 'v2', 'v1 + v2']
        colors = ['red', 'blue', 'green']
        title = '벡터 덧셈'
        
    elif operation == 'subtract':
        result = v1 - v2
        vectors = [v1, v2, result]
        labels = ['v1', 'v2', 'v1 - v2']
        colors = ['red', 'blue', 'purple']
        title = '벡터 뺄셈'
        
    elif operation == 'both':
        add_result = v1 + v2
        sub_result = v1 - v2
        vectors = [v1, v2, add_result, sub_result]
        labels = ['v1', 'v2', 'v1 + v2', 'v1 - v2']
        colors = ['red', 'blue', 'green', 'purple']
        title = '벡터 덧셈과 뺄셈'
    
    return plot_vectors_2d(vectors, labels, colors, title=title, figsize=figsize)


def vector_info(vector, name="벡터"):
    """
    벡터의 정보를 출력하는 함수
    
    Parameters:
    -----------
    vector : numpy array
        분석할 벡터
    name : str
        벡터 이름
    """
    
    vector = np.array(vector)
    magnitude = np.linalg.norm(vector)
    
    print(f"\n=== {name} 정보 ===")
    print(f"벡터: {vector}")
    print(f"차원: {len(vector)}D")
    print(f"크기: {magnitude:.4f}")
    
    if len(vector) == 2:
        angle_rad = np.arctan2(vector[1], vector[0])
        angle_deg = np.degrees(angle_rad)
        print(f"각도: {angle_deg:.2f}° ({angle_rad:.4f} 라디안)")
        
        # 단위벡터
        unit_vector = vector / magnitude if magnitude != 0 else vector
        print(f"단위벡터: [{unit_vector[0]:.4f}, {unit_vector[1]:.4f}]")


# 사용 예시 함수
def demo_vector_functions():
    """벡터 유틸리티 함수들의 사용 예시"""
    
    print("=== 벡터 시각화 함수 데모 ===")
    
    # 2D 벡터들
    v1 = np.array([3, 4])
    v2 = np.array([1, 2])
    v3 = np.array([-2, 3])
    
    # 벡터 정보 출력
    vector_info(v1, "v1")
    vector_info(v2, "v2")
    
    # 여러 벡터 시각화
    fig, ax = plot_vectors_2d([v1, v2, v3], 
                             labels=['벡터1', '벡터2', '벡터3'],
                             title="여러 벡터 시각화")
    plt.show()
    
    # 벡터 연산 시각화
    fig, ax = plot_vector_operations(v1, v2, operation='both')
    plt.show()
    
    # 3D 벡터 시각화
    v3d = np.array([2, 3, 1])
    vector_info(v3d, "3D 벡터")
    fig, ax = plot_vector_3d(v3d, label="3D 벡터 예시")
    plt.show()


if __name__ == "__main__":
    # 이 파일을 직접 실행하면 데모가 실행됩니다
    demo_vector_functions()