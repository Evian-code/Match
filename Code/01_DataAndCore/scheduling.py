"""AG / RR 的独立赛程模块：不依赖真实实力、比赛胜负和排名。"""
import networkx as nx
import numpy as np


Pair = tuple[int, int]
Round = tuple[Pair, ...]


def canonical_pair(a: int, b: int) -> Pair:
    if a == b:
        raise ValueError("不允许选手与自己比赛")
    return (a, b) if a < b else (b, a)


def rr_schedule(n: int, schedule_seed: int) -> tuple[Round, ...]:
    """Circle method：同一初始排列固定，生成 n-1 轮完整无重复单循环。"""
    if n < 4 or n % 2:
        raise ValueError("当前实验只支持偶数 n>=4")
    positions = list(map(int, np.random.default_rng(schedule_seed).permutation(n)))
    rounds = []
    for _ in range(n - 1):
        pairs = [canonical_pair(positions[k], positions[n - 1 - k]) for k in range(n // 2)]
        rounds.append(tuple(sorted(pairs)))
        positions = [positions[0], positions[-1], *positions[1:-1]]
    validate_schedule(tuple(rounds), n, require_complete=True)
    return tuple(rounds)


def _spectral_scores(adjacency: np.ndarray) -> np.ndarray:
    """归一化 Laplacian 的完整 lambda_2 特征子空间上的基不变距离。"""
    degrees = adjacency.sum(axis=1)
    if (degrees <= 0).any():
        raise ValueError("AG 两轮预热后不应存在孤立节点")
    inv_sqrt = 1.0 / np.sqrt(degrees)
    normalized_laplacian = np.eye(len(degrees)) - inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(normalized_laplacian)
    if eigenvalues[1] <= 1e-10:
        raise ValueError("预热后的比较图不连通：不能计算连通图的 Fiedler 评分")
    # 包含所有与 lambda_2 数值相同的特征向量，避免因重数而依赖单个特征向量选择。
    tolerance = 1e-9 * max(1.0, abs(float(eigenvalues[1])))
    indices = np.where(np.abs(eigenvalues - eigenvalues[1]) <= tolerance)[0]
    basis = eigenvectors[:, indices]
    projector = basis @ basis.T
    diag = np.diag(projector)
    scores = diag[:, None] + diag[None, :] - 2.0 * projector
    return np.maximum(scores, 0.0)


def validate_schedule(schedule: tuple[Round, ...], n: int, require_complete: bool = False) -> None:
    """独立检查每轮无共享端点、无重复边、最终覆盖所有选手对。"""
    seen = set()
    for round_number, pairs in enumerate(schedule, start=1):
        touched = set()
        for pair in pairs:
            a, b = pair
            if a < 0 or b >= n or a >= b or a in touched or b in touched:
                raise ValueError(f"第 {round_number} 轮存在非法选手对或重复参赛")
            if pair in seen:
                raise ValueError(f"重复交手 {pair}")
            seen.add(pair)
            touched.update((a, b))
    if require_complete and len(seen) != n * (n - 1) // 2:
        raise ValueError(f"赛程未覆盖全部选手对：{len(seen)}")
