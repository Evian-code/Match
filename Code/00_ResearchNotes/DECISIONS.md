# Decisions

- Main methods frozen: RR, RES, ERG-Frozen (label ERG), AG-Ice (label AG). Original hard AG, AG-Frozen, AG+, and ERG-Ice only for internal ablation. External spectral comparisons omitted per user decision; prior archives unchanged.
- A is complete tournament design, B is common-initial-graph augmentation. B RR is Divisional-RR; Global-RR is a cross-scenario reference. Equal game budgets; all ten evaluated matched rounds must be perfect; no late partial-round extension.
- Fixed main q=2, alpha=.01; OFAT sensitivity only, no tuning on the confirmation subset. Fixed BT regularization .01 and Keener epsilon .01.
- 1000 main seeds, first 200 exploration and remaining 800 confirmation; 200 seeds for other experiments. Holm-adjusted confirmatory AG−ERG claims across the eight setting/ranker contrasts per window. All reported effects are data-derived.
- Historical cache retains active schedules and internal variants only. Data and code hashes recorded. Formal outputs generated only by completed runs; smoke outputs excluded from ZIP.

- E031 Ice uses fixed round-start damping, not a changing average-degree damping. Score remains an appendix diagnostic. Main evaluation keeps 160 games and additionally reports 96, 112 and 128. No seed selection based on performance.

## 2026-11-26 active protocol (supersedes earlier scope)
- Fixed original ranking estimator and original standard opening; four primary schedules. Removed the group-strength experiment and other rankers from executable code and generated outputs. Preserve historical records separately in original ZIP.
- Full 31 perfect rounds for RR/ERG/AG and every matched ablation; RES unchanged. Same outcome-blind certified suffix rollback for all optimized schedulers. No score/kernel or ranking changes; fallback is explicit and audited.
- Main 1000 seeds, supplementary 200 seeds, all 481 integer checkpoints. Default round-grid AUSC retains the old convention with exact requested endpoints; optional game-grid, separate output path. Never optimize the analysis interval against results.
