# Match_Code7 — 完整赛程与可重算预算分析

本版本直接修改用户提供的 Match_Code7.zip。保留 RR、RES、ERG 和 AG（原 AG-Ice）四种主赛程，固定原 Keener-style 排名器和原 Setting A。图表中不重复标注固定排名器、场景；正式方法名为 AG。删除原分组偏置实验、其他排名器和旧版结果/绘图逻辑；原输入 ZIP 不受影响。由于新协议扩展了完整赛程和每场检查点，旧的 160 场结果不冒充本次运行结果。未筛选种子或窗口。

## 1. 环境与运行

依赖版本沿用原项目（见 Code/requirements.txt）。Python 3.11 或以上（以能够安装固定依赖为准；本次测试 Python 3.13）。CPU 计算，无 GPU 要求。项目根目录执行下列命令。若已有 Match 虚拟环境，可直接激活后安装依赖。

```shell
python -m pip install -r Code/requirements.txt
```

Windows PowerShell（前台实时输出并追加日志）：

```powershell
New-Item -ItemType Directory -Force Result | Out-Null
python -u Code/run_all.py --run-id full_seed789_1788 --workers 8 --main-seeds 1000 --extra-seeds 200 --seed-start 789 2>&1 | Tee-Object -FilePath Result/full_seed789_1788_console.log -Append
```

Linux Bash（后台运行）：

```bash
mkdir -p Result
setsid python -u Code/run_all.py --run-id full_seed789_1788 --workers 8 --main-seeds 1000 --extra-seeds 200 --seed-start 789 >> Result/full_seed789_1788_console.log 2>&1 < /dev/null &
tail -f Result/full_seed789_1788_console.log
```

也可在任一平台前台直接运行 `python -u Code/run_all.py --run-id full_seed789_1788 --workers 8 --main-seeds 1000 --extra-seeds 200 --seed-start 789`。程序依次执行主实验（1000 种子）、消融（200 种子）和数据稳健性（200 种子），自动生成 16–496 场全部图表。完整实验未在交付前运行；计算量大于此前 160 场项目，受硬件和后缀分解难度影响。

中断后，确保旧进程已停止，以相同 run-id、种子起点和数量重新执行原命令；已完成的实验与种子不重算。worker 数可改变。配置、核心代码、数据或依赖发生改变时需用新 run-id。不应同时启动两个相同 run-id 的运行。单独运行某个实验可指定 `--experiment 1`、`2`、`3`；三个完成后可执行 `--experiment paper`。

## 2. 无须重跑，任意预算区间生成图表

PowerShell 和 Bash 均可直接执行以下单行命令：

```shell
python Code/run_all.py --experiment paper --run-id full_seed789_1788 --start 16 --end 96
python Code/run_all.py --experiment paper --run-id full_seed789_1788 --start 32 --end 160
python Code/run_all.py --experiment paper --run-id full_seed789_1788 --start 32 --end 320
python Code/run_all.py --experiment paper --run-id full_seed789_1788 --start 160 --end 320
python Code/run_all.py --experiment paper --run-id full_seed789_1788 --start 16 --end 496
```

任意整数端点 `16 <= start < end <= 496` 均可。默认 `--grid round` 沿用旧 AUSC 采样口径：区间内 16 的倍数检查点，加上确切区间起终点；每种子使用实际横坐标进行归一化梯形积分，即 `sum((rho_t+rho_next)/2 * (m_next-m_t))/(end-start)`。非整轮端点来自真实逐场计算，不插值。若希望所有整数场数都参加曲线和积分，指定 `--grid game`，例如：

```shell
python Code/run_all.py --experiment paper --run-id full_seed789_1788 --start 37 --end 113 --grid game
```

默认区间输出 `PaperAssets/<run-id>/games_<start>_<end>/`；逐场模式输出 `games_<start>_<end>_per_game/`，不同区间/网格不覆盖。同一区间重画会刷新该区间图表，不修改原始结果。两种网格的 AUSC 可能不同；不应根据结果事后挑选网格。逐场模式下，同轮内部顺序使用算法返回的固定边序（普通匹配为排序后的边，Ice 为锁定顺序），不是现实中同时进行的比赛的实际先后时间；跨方法整轮公平比较以默认网格为准。设计原理图和静态数据体检不随区间变化；设计图基于首个种子的初始图与原评分的候选匹配，仅为算法示意，不宣称是经后缀修复后的实际赛程。

## 3. 完整31轮的可行性保障

原版评分与破冰机制不变：ERG 使用精确单边 Kirchhoff 指标降幅；AG 使用 q=2、alpha=0.01 的软谱核，圆环触发一次组合 Laplacian 滚动匹配，轮内阻尼固定为轮开始时的 alpha*d。原排名代码 keener.py、原 Ice 实现 ice.py 和 18 个经验矩阵 CSV 字节级保持不变；rho 实现不变。RR 的两轮预热、RES 的独立随机无放回种子流、潜在胜负世界生成及数据填补方式均沿用原版。旧派生缓存只保留活跃场景的严格前十轮/160场，删除其他场景和旧版后期不完整批次；原经验数据未改动。

原版逐轮贪心 MWPM 并不保证剩余图有完美匹配：例如剩余 2-正则图可能包含奇环。新机制在 `design.py` 中，所有优化型主方法及消融一致使用：

1. 从原两轮 RR 预热（或原项目指定的有效缓存前缀）开始，按原算法生成候选完整赛程，逐轮严格完美匹配；若直接完成 31 轮，不改动任何边。
2. 若某轮无法生成完美匹配，回退最后一个已计划轮次，检验剩余未赛图能否分解为完整完美匹配集合。先尝试确定性的无权匹配分解；若失败，使用现有 SciPy/HiGHS MILP 对剩余边做可行性求解。二元变量 x[e,r] 表示边 e 是否在剩余第 r 轮；每条剩余边恰好使用一次，每个节点每轮恰好出现一次。固定节点0关联边的颜色顺序只消除轮次标签对称性。求解节点上限1000是计算资源控制，不是调优参数。求解未返回合法证书时继续回退，不能称为证明图无解。
3. 任何证书必须经过独立的完整覆盖、无重复、每轮完美匹配验证。若一直回退至原两轮预热，则原 RR 剩余29轮天然构成已知证书。因此在算法正常执行、求解器返回或明确失败的情况下，总有可用的完整分解，不需要放宽约束。若外部库或程序异常则报错而非静默跳过。
4. 在证书的剩余匹配集合中，逐轮使用各方法原有冻结评分，选择总分最高的一个匹配。移除该匹配后，剩余证书仍覆盖全部剩余边。此处是保证可行的后缀修复，而非全局最优可行匹配搜索；它可能改变被回退轮次及后续安排。若极端情况下回退到很早阶段，消融的破冰或2-Opt也可能被证书替代，因此不可将后缀性能全部归因于原谱评分。每种子每方法记录首次失败轮和回退轮数，图表中报告首次可能改变的轮次。

最终检查：RR、ERG、AG及所有匹配消融均为31轮，每轮16场、覆盖32名选手一次，496个不同选手对；RES 为496个不同选手对的随机排列，不保证16场块每人一次。赛程模块仅接收种子、已有对阵关系与固定算法参数，先生成全部赛程，再生成真实排名和潜在胜负。每个种子和数据集所有方法读取同一潜在结果矩阵。最终矩阵和每名选手的实际 midrank 均要求逐元素相等，不一致则报错。

与旧实验的关系：原 Windows 结果与本次 Linux 测试的 AG 曲线存在差异；圆环高度对称时，谱分解浮点差异和并列权重处理会改变匹配。原算法未变，同环境中旧版与新版前160场赛程逐边相同（测试种子988、989）。不承诺跨系统/BLAS 后端逐位复现原 Windows 的 AG 结果。保留原缓存策略以复现已有基线前缀。正式结果应以同一环境下完整新运行所得为准，不拼接旧曲线。

## 4. 实验和保存格式

| 目录 | 内容 | 默认种子 |
|---|---|---|
| 02_MainMatrix | RR、RES、ERG、AG，九数据集 | 789–1788 |
| 03_Ablation | 原硬谱、冻结AG、ERG+Ice、AG、原 q/alpha 单因素配置、AG+2-Opt | 789–988 |
| 04_DataRobustness | 三个有缺失对阵数据集的中性填补与 BT 填补比较，合并九数据集 | 789–988 |

删除原 03_StrengthBias 后，消融和稳健性目录依次前移，保持 Code/Result 同号同名且连续编号。保留根目录 Code/、Data/、Result/、PaperAssets/、README.md 及 Code/00_ResearchNotes。运行后每个 Result 实验目录按 run-id 保存 config.yaml（哈希/环境/配置）、metadata.json、metrics.json、run.log、raw.npz。每个种子临时写一个压缩 checkpoint，成功合并后自动删除。raw.npz 仅保存 seeds、budgets（16..496）、values（seed×method×dataset_policy×budget）、topo（seed×method×budget×metric）、repair（seed×method×2）。不保存每个种子的潜在胜负矩阵或逐场邻接矩阵。结果只保存一个原始指标数组，不为每个区间复制。拓扑指标：组合 Laplacian lambda2/3/4、连通图逆迹、四元环数、连通分量数。断连时逆迹不定义，以 NaN 保留并报告有效样本数，不将其伪造为0。

所有 AUSC 和配对差值按种子计算，然后按九数据集等权宏平均。相对增益为配对样本均值差/基线配对样本均值。置信区间为双侧95% t 区间，配对 t 检验，Holm 在同一区间、种子子集、填补策略和数据集（含宏平均）内跨基线校正。探索/后续种子分界固定989，未因结果变动；旧项目已经看过后续种子，不能称为本次新独立留出验证。多个事后检查区间的 p 值没有跨区间额外校正。未定义 Spearman 保留为 NaN，并报告实际 n；配对统计只使用该项两方法均有定义的种子，不选择有利种子。全程测试中没有未定义 Spearman。

## 5. 图表

全部图为矢量 PDF；每张数值表同时 CSV/LaTeX。默认自动输出完整赛程区间：

- Figure1_Design：冻结匹配与滚动破冰的候选边、软谱权重示意。
- Figure2_Recovery：四种方法宏平均恢复曲线。
- Figure3_DatasetRecovery：九个数据集恢复曲线（3×3）。
- Figure4_Performance：AUSC、AG 相对三基线的配对差值及95% CI。
- Figure5_Ablation：方法与参数消融（包括 ERG+Ice 公平对照）。
- Figure6_Topology：完整拓扑轨迹。
- Figure7_DataRobustness：两种缺失填补策略下九数据集配对增益。

表格包含数据诊断、主结果、增益、各方法在每个数据集第10/20/31轮（160/320/496场）的累计AUSC、逐数据集结果、全部配对检验、种子子集、消融及其拓扑、缺失填补、恢复曲线源数据、拓扑源数据、逐种子回退审计等。`Table_DatasetAUSC_Budgets` 固定取10、20、31轮，不受命令行绘图区间影响；约定初始相关系数 $\rho_0=0$，按种子从0积分至相应预算并归一化，再报告跨种子均值。分析配置 analysis.json 记录计算网格、区间和统计规则。图表中没有重复标注固定的排名器和场景名称；AG-Ice 正式统一标作 AG。BT 填补是数据稳健性方法，不是额外排名器。

## 6. 小规模验证

本次在 Linux、Python 3.13、固定 requirements 环境中执行两种子（988–989）完整端到端运行；见 Code/00_ResearchNotes/RESEARCH_LOG.md 最新记录。小规模测试输出不混入交付的正式结果。正式1000/200种子尚未运行，不能将测试结果解释为正式性能。Windows 原生环境未实跑；命令使用 PowerShell 兼容语法，另以 spawn 测试多进程。
