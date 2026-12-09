# Requirements compliance matrix (9 December 2026)

Checked against the Phase 2 Requirements checklist.

| Requirement | Status | Evidence |
|---|---|---|
| File names G34_P11_Implementation.zip and G34_P11_Phase2_Report.pdf | Verified | file names |
| src/main.py, requirements.txt, README.md, UserManual.pdf in the ZIP | Verified | ZIP listing |
| Required algorithms (GA and MA) and baseline schedule implemented | Verified | src/tsched/evolution.py, constructive.py; unit_test_log.txt |
| GA with crossover (OX, PMX), mutation and selection (tournament, four roulette wheels) | Verified | operators.py, selection.py; gui_test_log.md T25 to T30 |
| GUI: input, algorithm choice, visualisation, results, comparison, export | Verified on Linux | gui_test_log.md (47 of 47), screenshots/ |
| GUI runs on Windows | NOT executed; compatibility assessment only | WINDOWS_COMPATIBILITY.md; run setup_and_test_windows.bat to verify |
| Invalid input handled with clear messages | Verified | gui_test_log.md T01 to T18, T42 to T44 |
| Unit tests | Verified, 91 passed | unit_test_log.txt |
| Reproducible from seed | Verified | gui_test_log.md T31; unit tests |
| Demonstration runs under five minutes | Verified for 8 to 20 teams | results/main_comparison/runs.csv |
| Report: all template sections, Arial 12, 1.5 spacing, page numbers | Verified | report PDF |
| Report length 25 to 35 pages | Verified, 35 pages (PDF render) | report PDF |
| Git repository | Present, 6 commits, built on 9 Dec 2026 from the dated files | git_log.txt; .git folder in the ZIP |
| Git history shows every member's work | NOT met | all commits record AI generation; see CONTRIBUTIONS.md |
| Appendix A (individual contributions) | Reconstructed proposed allocation, labelled as such | not a record of work performed |
| Appendix B (meeting minutes) | No minutes exist; dated milestones listed instead | git_log.txt, DEVELOPMENT_TIMELINE.md |
| Appendix D (AI declaration) | Completed truthfully; unsigned | written confirmation from the module leader supplied by the team on 9 Dec 2026; the 9 Nov prompt is not recorded; signature table is blank |
