# Experiment registry

Historical E026 (four schedules, Keener, 1000/500 nested seeds), E027 (data diagnostics), E028 (200-seed crossed comparison), E029 (200-seed soft-kernel and 2-opt tests) are in the separately supplied `AG_E027_E029_Complete.zip`. Some historical results and schedules used different library versions; active historical prefixes are retained as input. They are not claimed as new experiment results.

| Active code/result directory | Experiment | Seeds | Status |
|---|---|---|---|
| 02_MainMatrix | Exp1 | 789–1788 | Implemented; 2-seed smoke passed; formal not run |
| 03_StrengthBias | Exp2 | 789–988 | Implemented; 2-seed smoke passed; formal not run |
| 04_Ablation | Exp3 | 789–988 | Implemented; 2-seed smoke passed; formal not run |
| 05_DataRobustness | Exp4 | 789–988 | Implemented; 2-seed smoke passed; formal not run |

E030/E031 rolling and Ice exploration are in separately delivered archives. This package promotes the E031 Ice algorithm to the main method and adds frozen AG and ERG-Ice to the ablation.

## Active registry, 2026-11-26 (supersedes above)

| Directory | Seeds | Status |
|---|---|---|
| 02_MainMatrix | 789–1788 | Full 31-round implementation; smoke 988–989 passed; formal not run |
| 03_Ablation | 789–988 | Full 31-round implementation; smoke 988–989 passed; formal not run |
| 04_DataRobustness | 789–988 | Full 31-round implementation; smoke 988–989 passed; formal not run |

Previous 03_StrengthBias removed; later directories renumbered consecutively. Topology is collected in the corresponding experiment, not a duplicate execution. Analysis results separated by interval and grid.
