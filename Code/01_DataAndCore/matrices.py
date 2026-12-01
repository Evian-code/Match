"""真实排名位置的经验胜率矩阵：读取、核验并显式处理缺失观测。"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DATASETS = (
    "Arena", "Badminton", "Codeforces", "Football", "Go",
    "Lichess", "StarCraft", "TableTennis", "Tennis",
)


@dataclass(frozen=True)
class EmpiricalMatrix:
    name: str
    probability: np.ndarray
    counts: np.ndarray
    observed: np.ndarray
    missing_pairs: int
    count_file: Path
    probability_file: Path


def _read_square_csv(path: Path) -> np.ndarray:
    frame = pd.read_csv(path, index_col=0)
    if frame.shape != (32, 32):
        raise ValueError(f"{path}: 期望 32x32，实际 {frame.shape}")
    expected = [str(i) for i in range(1, 33)]
    if list(map(str, frame.index)) != expected or list(map(str, frame.columns)) != expected:
        raise ValueError(f"{path}: 行列标签应为 1..32，且顺序一致")
    return frame.to_numpy(dtype=float)


def load_matrix(data_root: Path, name: str, missing_policy: str = "error") -> EmpiricalMatrix:
    """读取单数据集；默认禁止使用历史文件中的隐式 0.5 缺失填充。"""
    if name not in DATASETS:
        raise ValueError(f"未知数据集：{name}")
    if missing_policy not in {"error", "neutral"}:
        raise ValueError("missing_policy 只能是 error 或 neutral")
    directory = Path(data_root) / "WinMatrix" / "Winning_Matrix_process" / name
    count_files = sorted(directory.glob("31_win_matrix*.csv"))
    ratio_files = sorted(directory.glob("31_win_ratio_matrix*.csv"))
    if len(count_files) != 1 or len(ratio_files) != 1:
        raise FileNotFoundError(f"{name} 的胜场矩阵和概率矩阵必须各恰好存在一个")
    counts = _read_square_csv(count_files[0])
    raw_prob = _read_square_csv(ratio_files[0])
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError(f"{name}: 历史胜场数含非法值")
    if not np.isfinite(raw_prob).all() or ((raw_prob < 0) | (raw_prob > 1)).any():
        raise ValueError(f"{name}: 经验概率含非法值")
    # 历史文件的对角计数（同排名位置或合并组内部）保留但不参与不同节点的模拟。
    if not np.allclose(np.diag(raw_prob), 0.5):
        raise ValueError(f"{name}: 概率矩阵对角线不为 0.5")
    total = counts + counts.T
    observed = total > 0
    np.fill_diagonal(observed, False)
    valid = np.triu(observed, k=1)
    upper = np.triu(np.ones((32, 32), dtype=bool), k=1)
    missing = int(np.count_nonzero(upper & ~observed))
    if not np.allclose(raw_prob[observed], (counts / np.where(total > 0, total, 1))[observed], atol=1e-12):
        raise ValueError(f"{name}: 概率与历史胜负计数不一致")
    if not np.allclose((raw_prob + raw_prob.T)[observed], 1.0, atol=1e-12):
        raise ValueError(f"{name}: 概率矩阵不满足 P_ij+P_ji=1")
    if missing and missing_policy == "error":
        raise ValueError(
            f"{name}: {missing} 对选手没有历史比赛；原 CSV 的 0.5 是填充值。"
            "正式运行前需单独确定处理政策，或显式选择 --missing-policy neutral。"
        )
    if missing and missing_policy == "neutral":
        # 显式政策：没有历史记录的选手对暂按中性概率 0.5；不得称为经验观察值。
        raw_prob[~observed] = 0.5
    return EmpiricalMatrix(name, raw_prob, counts, observed, missing, count_files[0], ratio_files[0])


def audit_all(data_root: Path) -> pd.DataFrame:
    """审计时不假装缺失观测有效；仅为核验文件内容临时读取中性填充值。"""
    rows = []
    for name in DATASETS:
        p = load_matrix(data_root, name, missing_policy="neutral")
        rows.append({
            "dataset": name,
            "n_players": 32,
            "observed_pairs": 496 - p.missing_pairs,
            "missing_pairs": p.missing_pairs,
            "historical_games": int(np.triu(p.counts + p.counts.T, k=1).sum()),
            "diagonal_counts_ignored": int(np.diag(p.counts).sum()),
            "has_complete_empirical_probability": p.missing_pairs == 0,
            "default_run_eligible": p.missing_pairs == 0,
            "missing_originally_filled_with": "0.5" if p.missing_pairs else "none",
            "count_file": str(p.count_file),
            "probability_file": str(p.probability_file),
        })
    return pd.DataFrame(rows)
