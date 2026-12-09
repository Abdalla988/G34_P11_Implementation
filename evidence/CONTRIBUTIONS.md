# Contribution record (Group 34, Project 11)

Compiled on 9 December 2026 from the project records that exist: the dated source files,
the Phase 1 report, the Phase 1 feedback sheet and the AI declarations.

## Group 34 contribution statement

According to the submitting team member, Abdelrahman Waheed, Abdalla Hassan, Abdelrahman Amr, Ali Amr and Malak Waleed contributed equally to the project overall. The submitting member disputes the author attribution in the reconstructed Git history. Individual commit authorship remains unconfirmed.

## Attribution in the original project records

| Date | Work | Produced by | Record |
|---|---|---|---|
| 9 Nov 2026 | Python package tsched, unit tests, instances, experiments E1 to E5 and results | Generative AI (Claude Opus 5.5) | File dates in the project archive; Git commit 1; Appendix D |
| 11 Nov 2026 | Phase 1 report draft | Generative AI (Claude Opus 5.5) | Phase 1 report, Appendix B |
| 8 Dec 2026 | GUI, main.py, E6, E7, README, user manual, Phase 2 report draft | Generative AI (Claude Fable 5.2) | Git commit 2; Appendix D |
| 9 Dec 2026 | Roulette-wheel selection, E8, automated GUI test, evidence folder | Generative AI (Claude Fable 5.2) | Git commits 3 to 6; Appendix D |

## Team members

| Member | Student ID | Verified from records |
|---|---|---|
| Abdelrahman Waheed (team leader) | 251842 | Phase 1 paper allocation: Nemhauser and Trick (1998); Van Bulck and Goossens (2023) |
| Abdalla Hassan | 252212 | Phase 1 paper allocation: Rosati et al. (2022); Régin (2001) |
| Abdelrahman Amr | 254083 | Phase 1 paper allocation: Kirkpatrick et al. (1983); Khelifa et al. (2021) |
| Ali Amr | 252680 | Phase 1 paper allocation: Verduin et al. (2023); Krasnogor and Smith (2005) |
| Malak Waleed | 252304 | Phase 1 paper allocation: Kuramata et al. (2022); Van Bulck et al. (2024) |

The Phase 1 report lists these allocations as "proposed", and the Phase 1 feedback asked the
team to state what each person really did. No record available to this compilation (no
commit by a member, no meeting minutes, no task log) verifies an individual contribution
to the Phase 2 code, experiments or report. Those entries must come from the members
themselves and are left open in Appendices A and B of the report.

## Not verified

- Individual Phase 2 contributions of the five members.
- Meeting dates, attendees and decisions.
- Execution of the GUI on Windows (see WINDOWS_COMPATIBILITY.md for the setup attempt and solver runs).

## Reconstructed proposed allocation (Phase 2)

Derived from the Phase 1 allocation and the module structure. It is a proposed split of
review responsibility, NOT a record of work performed.

| Member | Code to review | Experiments | Report sections |
|---|---|---|---|
| Abdelrahman Waheed | constructive.py (backtracking), main.py | E7 | 1, 2, 7 |
| Abdalla Hassan | constraints.py, instance.py, baselines | E4, E5 | 3.1, 4 |
| Abdelrahman Amr | operators.py, selection.py | E2, E8 | 3.2 |
| Ali Amr | fastls.py, evolution.py | E1, E3 | 3.3, 5 |
| Malak Waleed | gui.py, report_io.py, user manual | E6, GUI test | 6, appendices |
