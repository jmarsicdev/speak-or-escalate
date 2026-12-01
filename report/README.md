# EgoGate report (CVPR 2026 template, ITCS 8169)

LaTeX source of the course report, in the same layout as the other group report: `main.tex`, `preamble.tex`, `sec/0_abstract` ... `sec/7_discussion`,
`sec/X_suppl` (prompts and extra tables), `refs.bib`, and `fig/` (TikZ and pgfplots figures drawn from the numbers in the tables, so they stay vector and editable).
`cvpr.sty` and `ieeenat_fullname.bst` are from the CVPR author kit, tag `CVPR2026-v1(latex)` (https://github.com/cvpr-org/author-kit).

Build: `cd report && latexmk -pdf main.tex` (needs texlive with pgfplots and tikz). `main.pdf` is the built copy.

## Before submitting
- Fill in author names and emails in `main.tex` (the repository's second contributor works on branch `jmarsic`).
- `sec/7_discussion.tex` has a red TODO to cite the companion report on system costs, if the two are submitted together.
- Section 6.5 and Appendix Table 5 use the Opus 5.5 routing grid (D28), whose scripts and stored scores are on branch `jmarsic`, not `abhi`.
- The `[email]` placeholder and the second author block are intentionally left for the authors.

## Where each number comes from (`docs/RATIONALE.md`, section 9a, and `docs/ARCHITECTURE_REPORT.md`)
| Report item | Source |
|---|---|
| Held-out table (T1-T3, E1-E3) | D26 (OVO test, EGO sample B) |
| Response rules, recall at fixed false-alarm rates | D26 checks, "Recall at equal false-alarm rates" |
| Components that did not help (Tab. 3) | Rows 2 to 5, step A, SigLIP2, X-CLIP, larger deciders, history, D24, D25 B and C |
| Calibration | D26 checks, calibration |
| Routing (Tab. 4, Fig. 3, Appendix) | D25 A, D27 final, D28 grid |
| Timing (Fig. 4) | "Why exact timing is weak" and the D26 start/end analysis |
| Evaluation choices (Tab. 5) | section 5 of the rationale, 9a rescoring, second-machine run |

Everything in the report is a number already stored in the repository; none was recomputed for the paper. The repository's claim that decisions D24 to D27
were written before their results is checked against the git history (the decision entries are committed ahead of the result commits).
