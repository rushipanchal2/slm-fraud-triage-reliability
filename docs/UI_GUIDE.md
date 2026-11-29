# Demonstration app: install, use and reproduce

This guide shows a new user how to install the repository, open the demonstration app, use each page, and reproduce the results.
All commands run from the repository root. Tested on macOS and Linux with Python 3.11.

## 1. Install and open the app (one command)
```bash
git clone https://github.com/rushipanchal2/slm-fraud-triage-reliability.git
cd slm-fraud-triage-reliability
bash scripts/run_ui.sh
```
The first run creates `.venv-ui/` and installs the packages (about 3 minutes, CPU only, no GPU or model download).
The app then opens at http://localhost:8501. Later runs start in a few seconds. Use `PORT=8600 bash scripts/run_ui.sh` to pick another port.

To install without opening the app: `bash scripts/run_ui.sh --install-only`.

## 2. Data sources (sidebar)
The sidebar shows which results are on screen. Press **Change data source** to switch.

| Source | What it is | Available after |
|---|---|---|
| **Final (thesis)** | The frozen thesis results: verdicts, scorecard, tables and figures in `thesis_results/final/` | Cloning (always present) |
| **Smoke (mock model)** | Every pipeline stage run on a deterministic mock model, with per-case rows | `bash scripts/smoke_test.sh` (section 4) |
| **Simulation · …** | Your own Fault-lab runs, saved in `results_ui/` | Pressing **Run simulation** in the Fault lab |

Only **Final** is thesis evidence. Every other source carries a red banner: *NOT THESIS RESULTS*.
**Expert mode (statistics)** adds confidence intervals, test details and raw numbers to every page.

## 3. The pages

### 3.1 The experiment in 60 s (home)
The research questions answered in plain words, one card per question, with coloured dots for the pre-registered hypotheses behind each answer (green supported, red not supported, grey inconclusive). **Show me the evidence →** opens the matching results view. Below: how the three-agent pipeline works and the four injected faults.

![Home page](ui_screenshots/01_home.jpg)

### 3.2 Learn the words
A searchable glossary of every term the app uses (agent, SLM, PR-AUC, GNN, seed …), the colour key used on every chart, and the condition codes (C0, C1, C2a–d, C3a–d, O1, O2a–d, G0/G1).

![Learn the words](ui_screenshots/02_learn.jpg)

### 3.3 Fault lab (simulator)
Break the pipeline yourself on the mock model, in seconds, on a laptop.
1. The first time, press **Prepare sandbox** (mock data and a watchdog model, 1–3 minutes).
2. Choose the **team design** (single, linear, orchestrator), the **fault** (none, a–d), the **watchdog** (none, GraphSAGE, GCN), the share of faulted cases, the number of cases and the repeats (seeds).
3. Press **Run simulation**. Use *Sweep the fault rate* to run the same setup at several fault rates.

![Fault lab setup](ui_screenshots/03_fault_lab_setup.jpg)

The result shows F1 without the fault, with the fault and with the watchdog, the share of broken agents the watchdog found, a one-sentence summary and a chart. Setups can be saved as presets; the generated configs can be downloaded as YAML. **Run history** lists earlier runs, which also appear as data sources.

![Fault lab result](ui_screenshots/04_fault_lab_result.jpg)

### 3.4 Follow one transaction
Replays exactly what each agent said for one case, turn by turn. No model is called. Pick the dataset, the setup and a filter (*fault fooled it*, *watchdog caught it*, any fraud, any), or press **Random case**. The page shows the truth, the system's verdict, the fault, the conversation (step through it with the slider), a side-by-side view of what the fault changed, what the watchdog sees, and the same case under other setups.
Needs per-case rows: use the Smoke source or a simulation.

![Follow one transaction](ui_screenshots/05_follow_transaction.jpg)

### 3.5 Compare A vs B
Pick any two setups from any source with matching cases. The app pairs the same cases and estimates the difference in F1, PR-AUC, recall or precision with a 95% bootstrap range, then says in one sentence whether the difference is clear.

![Compare A vs B](ui_screenshots/06_compare.jpg)

### 3.6 What did we find?
All results of the selected source, in ten views:

| View | Shows |
|---|---|
| Hypotheses | H1–H14 verdict counts and one card per hypothesis, filterable by dataset, verdict and research question |
| Scorecard | Every condition's scores per dataset |
| Charts | Interactive score charts per dataset and metric, with case flows through a hardened setup |
| Faithfulness | Judge scores and agreement with the blind human labels (κ) |
| Cost & speed | Model calls and latency per setup |
| Linear vs orchestrator | The supplementary topology comparison |
| Stability | Spread across seeds |
| Watchdog | Detector precision, recall and false isolation |
| Threshold what-if | Move the decision threshold and watch precision and recall change |
| Thesis figures | Every thesis figure, each with a PNG download |

![What did we find?](ui_screenshots/07_results.jpg)

### 3.7 Export
**Build snapshot** creates one self-contained HTML page (hypotheses, scorecard, figures, an optional note) that opens offline and prints to PDF. The 📌 buttons on hypotheses, charts and cases collect an evidence list, downloadable as Markdown. Every interactive chart has a camera icon (top right on hover) that saves a high-resolution PNG.

![Export](ui_screenshots/08_export.jpg)

## 4. Reproduce the results

### 4.1 Check the whole pipeline without a GPU (about 5 minutes)
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ci.txt
bash scripts/smoke_test.sh
```
This runs every stage (data, clean and faulted runs, GNN hardening, faithfulness judge, analysis, audit) on the mock model, then the test suite. It ends with `SMOKE TEST PASSED`. The output in `results_smoke/` becomes the **Smoke** source in the app. Mock numbers check the machinery; they are never results.

### 4.2 Inspect the frozen thesis results
No installation is needed beyond the app:

| What | Where |
|---|---|
| Verdicts H1–H14 | `thesis_results/final/analysis/FINDINGS.md`, `findings.json` |
| Scorecard | `thesis_results/final/analysis/SCORECARD.md`, `scorecard.csv` |
| Thesis tables and figures | `thesis_results/final/analysis/tables/`, `figures/` (index: `INDEX.md`) |
| Results audit | `thesis_results/final/AUDIT.md` |
| Pre-registered hypotheses and rules | `configs/hypotheses.yaml`, `docs/decision_log.md` |

### 4.3 Re-run the real experiment (T4 GPU or better)
1. `pip install -r requirements.txt` and install [Ollama](https://ollama.com).
2. Pull the models in `configs/models.yaml`; check the digests against `docs/RUNBOOK.md` section 5.
3. Download both datasets into `data/raw/` under their own terms: [IEEE-CIS](https://www.kaggle.com/c/ieee-fraud-detection) (accept the competition rules first) and [Elliptic](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set).
4. Run:
   ```bash
   python pipeline.py --stage all --profile final
   ```
   Every stage resumes where it stopped. The seeds (11, 22, 33) and the bootstrap seed (20261004) are fixed in the configs.
5. Recompute the tables, figures and verdicts:
   ```bash
   python -m src.analysis.run --profile final --results results_final --out thesis_results/final/analysis
   ```
6. Open the app: the **Final (thesis)** source now has per-case rows, so *Follow one transaction* and *Compare A vs B* work on the real results too.

Small numeric differences can come from GPU non-determinism and LightGBM thread counts; both are discussed in the thesis limitations.

## 5. Troubleshooting
| Problem | Fix |
|---|---|
| `python3.11` not found | Install Python 3.11 (`brew install python@3.11` on macOS); `run_ui.sh` also accepts 3.12 |
| Port 8501 in use | `PORT=8600 bash scripts/run_ui.sh` |
| "No per-case rows in this source" | Pick the Smoke source or a simulation, or run section 4.1 first |
| Fault lab asks to prepare the sandbox | Press **Prepare sandbox** once (1–3 minutes) |
| Start again from a clean state | Delete `.venv-ui/` and `results_ui/`, then run `bash scripts/run_ui.sh` |
