"""共享潜在胜负矩阵及完整轮次执行；赛程不得读取潜在结果。"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from scheduling import Round


@dataclass(frozen=True)
class CompetitionWorld:
    rank_by_player: np.ndarray
    winner_by_pair: dict[tuple[int, int], int]
    outcome_table: pd.DataFrame


def generate_world(probability: np.ndarray, seed: int, dataset_code: int) -> CompetitionWorld:
    """同种子、同数据集得到共享胜负世界，AG/RR 仅揭示交手的部分。"""
    n = probability.shape[0]
    rng_position = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    rng_outcome = np.random.default_rng(np.random.SeedSequence([seed, 3, dataset_code]))
    # 第 i 个参赛编号对应哪个历史排名位置（1..n），与赛程初始排列独立。
    rank_by_player = np.asarray(rng_position.permutation(n) + 1, dtype=int)
    winner_by_pair = {}
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            p = float(probability[rank_by_player[i] - 1, rank_by_player[j] - 1])
            u = float(rng_outcome.random())
            winner = i if u < p else j
            winner_by_pair[(i, j)] = winner
            rows.append({
                "player_i": i, "player_j": j, "rank_i": int(rank_by_player[i]),
                "rank_j": int(rank_by_player[j]), "p_i_win": p,
                "uniform_draw": u, "winner": winner,
            })
    return CompetitionWorld(rank_by_player, winner_by_pair, pd.DataFrame(rows))


def outcome_for_round(pairs: Round, world: CompetitionWorld) -> list[tuple[int, int, int]]:
    return [(i, j, world.winner_by_pair[(i, j)]) for i, j in pairs]
