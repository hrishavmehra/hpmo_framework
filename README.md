# HPMO-RAG: Retrieval-Augmented Adaptive Memory Allocation Framework for HPC Systems

**Department of Information Technology — Acropolis Institute of Technology and Research**

## What This Project Does
In shared HPC clusters running **Slurm**, users estimate how much RAM their job needs before execution. Asking for too little RAM triggers an Out-Of-Memory (OOM) kill, so users heavily over-request memory—wasting cluster capacity.

**HPMO-RAG** replaces static LightGBM regression with a **2-stage Retrieval-Augmented Generation (RAG) + Adaptive Safety Buffer** architecture trained and evaluated on **10,000 stratified real jobs from the CC-IN2P3 2024 HPC Workload Dataset**:

1. **Offline Pipeline — Knowledge Base Construction (`scripts/import_in2p3_2024.py`, `src/rag_model.py`)**:
   - Imports **10,000 best stratified jobs** from the IN2P3 2024 workload trace (`data/in2p3_2024_10k.csv`), preserving the target utilization distribution (`20% <50%`, `50% 50–80%`, `20% 80–100%`, `10% >100%`) across all CPU tiers (`1` to `65+` CPUs), RAM tiers (`0–1 GB` to `256+ GB`), and cluster partitions (`htc`, `hpc`, `htc_highmem`, `gpu`, etc.).
   - Converts historical job records into structured documents with metadata (`user_id`, `account`, `partition`, `command`, `req_cpus`, `req_mem_gb`, `actual_max_rss_gb`, `utilization_pct`) and indexes them into **ChromaDB** (`outputs/chroma_db/`) using either local hybrid embeddings or Google Embeddings (`gemini-embedding-001` via `google-genai`).
2. **Runtime Pipeline — Retrieve, Reason & Recommend (`src/rag_model.py`, `src/allocator.py`)**:
   - Embeds incoming job details with the same model and retrieves top-*k* similar historical jobs from **ChromaDB**.
   - Performs context reasoning (similarity-weighted log-space reasoning offline, or **Gemini LLM** reasoning when `GEMINI_API_KEY` is provided) to estimate peak memory (`MaxRSS`) and retrieval uncertainty.
   - Applies the **Adaptive Safety Buffer** (`failure_cost_weight` trade-off + cold-start fallback) and evaluates **User-Requested**, **Raw RAG**, **Fixed +25% RAG**, and **Proposed Adaptive RAG (HPMO)** on identical workloads in the **HPMO Simulator** (`src/simulator.py`).

---

## Easiest Ways to Run the Project

### Option A: Web Dashboard (Streamlit — Recommended)
Double-click **`Start_Web_UI.bat`** or run:
```bash
python -m streamlit run app_web.py
```
Features 3 tabs:
- **Smart RAG Calculator**: Pick an IN2P3 preset or enter job details, optionally enable Gemini LLM reasoning, view the retrieved ChromaDB neighbor jobs, and copy the recommended `sbatch` command.
- **Policy Simulator & Trade-Off**: Compare all 4 policies live on 2,000 IN2P3 2024 test jobs (or upload a custom CSV) and explore the wastage-vs-failure trade-off curve.
- **RAG Architecture & Metrics**: View ChromaDB RAG accuracy (`HPMO-RAG` vs `RAG Mean` vs `RAG Top-1`), top IN2P3 memory drivers, and the 2-pipeline architecture.

### Option B: Standalone Desktop Window (Tkinter GUI)
Double-click **`Start_Desktop_UI.bat`** or run:
```bash
python app_gui.py
```

---

## Command-Line Tools & Tests

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```
2. **Curate 10,000 stratified jobs from a raw IN2P3 2024 `.tsv.tar.gz` archive** *(optional — `data/in2p3_2024_10k.csv` is already included)*:
```bash
python scripts/import_in2p3_2024.py --tar data/raw/08.tsv.tar.gz --out data/in2p3_2024_10k.csv
```
3. **Run the full RAG pipeline & regenerate all charts**:
```bash
python run_all.py
```
4. **Run the live job-submission CLI demo**:
```bash
python demo_cli.py --preset
```
5. **Run automated verification tests**:
```bash
python -m unittest discover -s tests -v
```
