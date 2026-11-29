# Run guide

All commands run from the repository root with Python 3.11.

## 1. Check everything without a GPU (about 5 minutes)
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ci.txt
bash scripts/smoke_test.sh
```
This runs every stage on a deterministic **mock model** with tiny synthetic data, then the tests. Mock numbers are never results.

## 2. Demonstration app
```bash
bash scripts/run_ui.sh
```
Opens http://localhost:8501. *Fault lab* runs the mock pipeline; press **Prepare sandbox** the first time. *What did we find?* shows the frozen final results. Full page guide: [`UI_GUIDE.md`](UI_GUIDE.md).

## 3. Real run (T4 GPU or better)
1. `pip install -r requirements.txt`; install Ollama.
2. Pull the models named in `configs/models.yaml`. Agent model digests are in section 5.
3. Accept the IEEE-CIS competition rules on Kaggle and download both datasets into `data/raw/` (links in the README).
4. `python pipeline.py --stage all --profile final`

Every stage resumes where it stopped. One result row is written per case, condition and seed. The final run took 26,800 case executions over several free-GPU sessions.

`kaggle/worker.py` and `scripts/orchestrate.py` are the unattended compute pool described in thesis Section 4.6. They are included for inspection; no scheduled workflow is active here.

## 4. Recompute tables and figures
```bash
python -m src.analysis.run --profile final --results results_final --out thesis_results/final/analysis
```
This needs the raw result rows (`results_final/`). They contain case text from the source datasets, so they are not published here. Access can be requested for examination.

## 5. Identity of the final run
| Item | Value |
|---|---|
| Qwen3-4B-Instruct-2507, GGUF Q4_K_M (48 condition runs) | `835c4e71a3ac9703263e9209e1a3484824acda01e6882257ac90409ea3d0b829` |
| Gemma 3 4B | `a2af6cc3eb7fa8be8504abaf9b04e88f17a119ec3f04a3addf55f92841195f5a` |
| Judge | `llama3.1:8b` (digest not recorded, a stated limitation) |
| Seeds | 11, 22, 33 |
| Bootstrap | 2,000 resamples, seed 20261004 |
