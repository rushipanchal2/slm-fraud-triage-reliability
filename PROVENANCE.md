# Provenance

This repository is a curated copy of a private development repository. It starts with a new history. The development history stays in the private repository, which can be shown to examiners on request.

| Evidence | In the private repository |
|---|---|
| Hypotheses H1–H14 committed before analysis code and results | commit `eb1922c`, 4 October 2026 |
| Code of the final run | tag `final-v2` |
| Analysed results | tag `results-final` |
| Blind human labels merged (H11) | commit `619373b`, 31 October 2026 |
| Source of this copy | commit `ea6c21a`, 25 November 2026 |

Dates in this repository's own history are the date of publication, not of the work. The `git_commit` values inside result files refer to the private repository.

## What differs from the development repository
- **Unchanged:** `src/`, prompts and prompt lock, and every published file under `thesis_results/final/` except the kappa sheets. `configs/` is also unchanged. `src/` is byte-identical. Path references in comments of other files were updated.
- **Worker names:** the worker column of table TB4 lists "two notebook workers" instead of the internal worker names; no value changed.
- **Kappa sheets:** only item number and human label are published (`labels.csv`). Case text and rationales are omitted because they contain dataset values. The hashes in `hashes.json` refer to the full sheets.
- **Left out:** raw data, case sets and raw result rows; interim results and run heartbeats; project management files, thesis drafts and slides; Colab, AWS and scheduler set-up; app pages for project management; the tests for those parts; the offline prediction bundle.
- **Added:** this file, `AI_USE.md`, a shorter run guide, checksums and a single CI workflow.
