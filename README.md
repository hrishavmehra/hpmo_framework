# HPMO: Machine Learning-Driven Adaptive Memory Allocation Framework for HPC Systems

**Department of Information Technology — Acropolis Institute of Technology and Research**

## What This Project Does (In Simple Words)
In shared supercomputers (HPC clusters running **Slurm**), users have to guess how much RAM their program needs before it starts. Because asking for too little RAM causes the system to kill their job, users play it safe and over-request huge amounts of RAM—wasting cluster capacity.

Existing ML tools (like **AMPRO-HPCC**) predict how much RAM a job will use, but giving only the raw prediction still crashes jobs whenever actual usage is slightly higher than the prediction.

**HPMO** solves this by adding an **Adaptive Memory Allocation Layer** after the ML prediction:
1. **ML Prediction (`src/models.py`)**: Uses **LightGBM** (with Decision Tree and Random Forest baselines) to predict actual peak memory (`MaxRSS`).
2. **Adaptive Safety Buffer (`src/allocator.py`)**: Checks how uncertain the model is and how much prediction error happens for similar jobs, then adds a smart safety margin tuned by one trade-off setting (`failure_cost_weight`).
3. **Cold-Start Fallback**: If a brand-new user or never-seen job type appears, it automatically falls back to a safe cluster-wide conservative margin.
4. **Simulated HPC Environment (`src/simulator.py`)**: Replays historical job records on a normal laptop to compare **User-Requested**, **Raw ML (AMPRO-HPCC style)**, **Fixed-Margin ML**, and **Proposed Adaptive HPMO** on identical workloads.

---

## Easiest Ways to Run the Project (UI)

### Option A: Simple Web Dashboard (Recommended)
Double-click **`Start_Web_UI.bat`** or run:
```bash
python -m streamlit run app_web.py
```
This opens a clean browser dashboard with 3 tabs:
- **Smart RAM Calculator**: Pick a preset or enter job details, adjust the Safety vs. Saving slider, get the exact RAM recommendation and copyable `sbatch` command.
- **Policy Simulator & Trade-Off**: Compare all 4 policies live on 1,500 test jobs (or upload your own Slurm CSV) and see the wastage-vs-failure trade-off curve.
- **ML Models & Architecture**: View Decision Tree vs. Random Forest vs. LightGBM accuracy, top memory drivers, and system pipeline.

### Option B: Standalone Desktop Window (Tkinter GUI)
Double-click **`Start_Desktop_UI.bat`** or run:
```bash
python app_gui.py
```

---

## Command-Line Tools & Tests

### 1. Install dependencies (if needed)
```bash
pip install -r requirements.txt
```

### 2. Run the full experiment & regenerate all charts
Double-click **`Run_Experiments.bat`** or run:
```bash
python run_all.py
```
*(Optional: pass your own Slurm `sacct` CSV using `python run_all.py --csv path/to/jobs.csv`, or adjust the trade-off knob with `--weight 15`.)*

### 3. Run the live job-submission CLI demo (for viva)
```bash
python demo_cli.py --preset
```
Or interactive mode:
```bash
python demo_cli.py
```

### 4. Run automated verification tests
```bash
python -m unittest discover -s tests -v
```
