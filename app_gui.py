"""HPMO-RAG Desktop Application (GUI) — ChromaDB Retrieval-Augmented HPC Memory Allocator."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
from pathlib import Path

# Configure environment before importing joblib/matplotlib/chromadb
os.environ["HPMO_GUI_MODE"] = "1"
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hpmo_mplconfig"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import joblib
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image, ImageTk

from src.allocator import (
    AdaptiveHPMOPolicy,
    FixedMarginPolicy,
    RawRAGPolicy,
    UserRequestedPolicy,
)
from src.data_pipeline import (
    DEFAULT_DATASET_PATH,
    assign_cpu_group,
    assign_ram_group,
    load_and_split_dataset,
)
from src.plots import (
    plot_policy_comparison,
    plot_rag_models_and_drivers,
    plot_sample_jobs,
    plot_tradeoff_curve,
)
from src.rag_model import RAGMemoryPredictor
from src.simulator import compare_policies, simulate_policy


def get_bundle_root() -> Path:
    """Return read-only asset root (supports both source and PyInstaller .exe)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def get_writable_output_root() -> Path:
    """Return writable folder for saving simulation CSVs, models, ChromaDB, and charts."""
    if getattr(sys, "frozen", False):
        candidate = Path(sys.executable).resolve().parent / "hpmo_outputs"
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            test_file = candidate / ".write_test"
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink()
            return candidate
        except OSError:
            fallback = Path.home() / "HPMO_Outputs"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


class HPMOApp:
    """Modern desktop GUI for HPMO-RAG Memory Allocation (IN2P3 2024)."""

    COMMANDS = [
        "htc_1cpu_1-4gb",
        "htc_1cpu_4-16gb",
        "htc_2-4cpus_4-16gb",
        "htc_highmem_5-8cpus_16-64gb",
        "hpc_9-16cpus_16-64gb",
        "gpu_2-4cpus_16-64gb",
        "unseen_hpc_workflow",
    ]
    PARTITIONS = ["htc", "hpc", "htc_highmem", "gpu", "htc_daemon", "htc_interactive", "gpu_interactive", "flash"]
    ACCOUNTS = ["account035", "account001", "account012", "account018", "account021", "account044"]
    CPUS = ["1", "2", "4", "8", "16", "32", "64"]

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("HPMO-RAG — Smart HPC Memory Allocator (IN2P3 2024)")
        self.root.geometry("1180x780")
        self.root.minsize(1020, 680)
        self.root.configure(bg="#f1f5f9")

        self.bundle_root = get_bundle_root()
        self.output_root = get_writable_output_root()

        self.rag_model: RAGMemoryPredictor | None = None
        self.runtime_bundle: dict | None = None
        self.cal_df: pd.DataFrame | None = None
        self.cal_preds: np.ndarray | None = None
        self.cal_unc: np.ndarray | None = None
        self.chart_photo: ImageTk.PhotoImage | None = None
        self.last_sbatch_cmd: str = ""

        self._setup_styles()
        self._build_header()
        self._build_tabs()
        self._load_initial_models()

    def _setup_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TNotebook", background="#f1f5f9", borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            font=("Segoe UI", 10, "bold"),
            padding=(18, 9),
            background="#e2e8f0",
            foreground="#334155",
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#ffffff")],
            foreground=[("selected", "#0f172a")],
        )
        style.configure("Treeview", font=("Segoe UI", 10), rowheight=28, background="#ffffff", fieldbackground="#ffffff")
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"), background="#e2e8f0", foreground="#0f172a")

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg="#0f172a", height=84)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        left = tk.Frame(header, bg="#0f172a")
        left.pack(side="left", padx=22, pady=10)

        tk.Label(
            left,
            text="HPMO-RAG — Smart HPC Memory Allocator",
            font=("Segoe UI", 16, "bold"),
            fg="#ffffff",
            bg="#0f172a",
        ).pack(anchor="w")
        tk.Label(
            left,
            text="ChromaDB Retrieval-Augmented Adaptive Memory Allocation (IN2P3 2024 Dataset)",
            font=("Segoe UI", 10),
            fg="#94a3b8",
            bg="#0f172a",
        ).pack(anchor="w")

        self.status_badge = tk.Label(
            header,
            text="Loading ChromaDB RAG...",
            font=("Segoe UI", 9, "bold"),
            fg="#ecfdf5",
            bg="#065f46",
            padx=12,
            pady=5,
        )
        self.status_badge.pack(side="right", padx=22)

    def _build_tabs(self) -> None:
        container = tk.Frame(self.tab_parent if hasattr(self, "tab_parent") else self.root, bg="#f1f5f9")
        container.pack(fill="both", expand=True, padx=16, pady=14)

        self.notebook = ttk.Notebook(container)
        self.notebook.pack(fill="both", expand=True)

        self.tab_calc = tk.Frame(self.notebook, bg="#f1f5f9")
        self.tab_sim = tk.Frame(self.notebook, bg="#f1f5f9")
        self.tab_charts = tk.Frame(self.notebook, bg="#f1f5f9")

        self.notebook.add(self.tab_calc, text="  ⚡ RAG RAM Calculator  ")
        self.notebook.add(self.tab_sim, text="  🔬 Full Simulation & CSV  ")
        self.notebook.add(self.tab_charts, text="  📊 Visual Charts  ")

        self._build_calculator_tab()
        self._build_simulation_tab()
        self._build_charts_tab()

    # ------------------------------------------------------------------
    # TAB 1: RAM Calculator
    # ------------------------------------------------------------------
    def _build_calculator_tab(self) -> None:
        pane = tk.Frame(self.tab_calc, bg="#f1f5f9")
        pane.pack(fill="both", expand=True, pady=10)
        pane.columnconfigure(0, weight=5)
        pane.columnconfigure(1, weight=7)
        pane.rowconfigure(0, weight=1)

        left_card = tk.Frame(pane, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        tk.Label(
            left_card,
            text="1. Incoming IN2P3 Job Details",
            font=("Segoe UI", 12, "bold"),
            fg="#0f172a",
            bg="#ffffff",
        ).pack(anchor="w", padx=18, pady=(16, 4))
        tk.Label(
            left_card,
            text="Query ChromaDB for similar historical jobs. Tip: try `new_in2p3_user` to test Cold-Start mode!",
            font=("Segoe UI", 9),
            fg="#64748b",
            bg="#ffffff",
            wraplength=360,
            justify="left",
        ).pack(anchor="w", padx=18, pady=(0, 12))

        form = tk.Frame(left_card, bg="#ffffff")
        form.pack(fill="x", padx=18)
        form.columnconfigure(1, weight=1)

        self.var_user = tk.StringVar(value="user0137")
        self.var_cmd = tk.StringVar(value="htc_1cpu_1-4gb")
        self.var_part = tk.StringVar(value="htc")
        self.var_acct = tk.StringVar(value="account035")
        self.var_cpus = tk.StringVar(value="1")
        self.var_time = tk.StringVar(value="600")
        self.var_req_mem = tk.StringVar(value="3.0")
        self.var_weight = tk.DoubleVar(value=12.0)

        self.combo_user = ttk.Combobox(form, textvariable=self.var_user, values=["user0137", "user0005", "new_in2p3_user"])
        self.combo_cmd = ttk.Combobox(form, textvariable=self.var_cmd, values=self.COMMANDS)
        self.combo_part = ttk.Combobox(form, textvariable=self.var_part, values=self.PARTITIONS, state="readonly")
        self.combo_acct = ttk.Combobox(form, textvariable=self.var_acct, values=self.ACCOUNTS)

        rows = [
            ("User ID:", self.combo_user),
            ("Workload Profile:", self.combo_cmd),
            ("Cluster Partition:", self.combo_part),
            ("Project Account:", self.combo_acct),
            ("CPUs Requested:", ttk.Combobox(form, textvariable=self.var_cpus, values=self.CPUS, state="readonly")),
            ("Time Limit (minutes):", ttk.Spinbox(form, from_=1, to=20160, increment=30, textvariable=self.var_time)),
            ("User Requested RAM (GB):", ttk.Spinbox(form, from_=0.5, to=512, increment=1, textvariable=self.var_req_mem)),
        ]

        for idx, (label_text, widget) in enumerate(rows):
            tk.Label(form, text=label_text, font=("Segoe UI", 10, "bold"), fg="#334155", bg="#ffffff").grid(
                row=idx, column=0, sticky="w", pady=6, padx=(0, 10)
            )
            widget.grid(row=idx, column=1, sticky="ew", pady=6)

        slider_box = tk.Frame(left_card, bg="#f8fafc", highlightbackground="#e2e8f0", highlightthickness=1)
        slider_box.pack(fill="x", padx=18, pady=(14, 10))

        self.lbl_slider = tk.Label(
            slider_box,
            text="Safety vs. Saving (Weight: 12 — Balanced)",
            font=("Segoe UI", 9, "bold"),
            fg="#0f172a",
            bg="#f8fafc",
        )
        self.lbl_slider.pack(anchor="w", padx=12, pady=(8, 2))

        slider = tk.Scale(
            slider_box,
            from_=2,
            to=45,
            orient="horizontal",
            variable=self.var_weight,
            bg="#f8fafc",
            highlightthickness=0,
            troughcolor="#cbd5e1",
            activebackground="#059669",
            command=self._on_slider_move,
        )
        slider.pack(fill="x", padx=12)
        slider.bind("<ButtonRelease-1>", lambda _e: self.calculate_single_job())

        hint_row = tk.Frame(slider_box, bg="#f8fafc")
        hint_row.pack(fill="x", padx=12, pady=(0, 8))
        tk.Label(hint_row, text="← Save More RAM", font=("Segoe UI", 8), fg="#64748b", bg="#f8fafc").pack(side="left")
        tk.Label(hint_row, text="Ultra Safe (Zero OOM) →", font=("Segoe UI", 8), fg="#64748b", bg="#f8fafc").pack(side="right")

        btn_row = tk.Frame(left_card, bg="#ffffff")
        btn_row.pack(fill="x", padx=18, pady=(6, 16))

        tk.Button(
            btn_row,
            text="Recommend RAM",
            font=("Segoe UI", 10, "bold"),
            fg="#ffffff",
            bg="#059669",
            activebackground="#047857",
            relief="flat",
            cursor="hand2",
            pady=8,
            command=self.calculate_single_job,
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))

        tk.Button(
            btn_row,
            text="Sample Job",
            font=("Segoe UI", 9, "bold"),
            fg="#1e293b",
            bg="#e2e8f0",
            activebackground="#cbd5e1",
            relief="flat",
            cursor="hand2",
            padx=10,
            pady=8,
            command=self._fill_random_sample,
        ).pack(side="right")

        right_card = tk.Frame(pane, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        right_card.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right_card,
            text="2. HPMO-RAG Memory Recommendation",
            font=("Segoe UI", 12, "bold"),
            fg="#0f172a",
            bg="#ffffff",
        ).pack(anchor="w", padx=18, pady=(16, 10))

        hero = tk.Frame(right_card, bg="#ecfdf5", highlightbackground="#6ee7b7", highlightthickness=1)
        hero.pack(fill="x", padx=18)

        hero_left = tk.Frame(hero, bg="#ecfdf5")
        hero_left.pack(side="left", padx=16, pady=12)
        tk.Label(hero_left, text="Recommended RAM Grant", font=("Segoe UI", 10, "bold"), fg="#065f46", bg="#ecfdf5").pack(anchor="w")
        self.lbl_hero_grant = tk.Label(hero_left, text="-- GB", font=("Segoe UI", 26, "bold"), fg="#047857", bg="#ecfdf5")
        self.lbl_hero_grant.pack(anchor="w")

        hero_right = tk.Frame(hero, bg="#ecfdf5")
        hero_right.pack(side="right", padx=16, pady=12)
        self.lbl_hero_saved = tk.Label(hero_right, text="RAM Saved: --", font=("Segoe UI", 12, "bold"), fg="#065f46", bg="#ecfdf5")
        self.lbl_hero_saved.pack(anchor="e")
        self.lbl_cold_badge = tk.Label(hero_right, text="Mode: --", font=("Segoe UI", 9, "bold"), fg="#1e293b", bg="#d1fae5", padx=8, pady=3)
        self.lbl_cold_badge.pack(anchor="e", pady=(6, 0))

        metrics_grid = tk.Frame(right_card, bg="#ffffff")
        metrics_grid.pack(fill="x", padx=18, pady=10)
        for c in range(3):
            metrics_grid.columnconfigure(c, weight=1)

        self.lbl_m_user = self._make_stat_box(metrics_grid, 0, "User Asked For", "-- GB", "#64748b")
        self.lbl_m_raw = self._make_stat_box(metrics_grid, 1, "RAG Estimate (ChromaDB)", "-- GB", "#d97706")
        self.lbl_m_buf = self._make_stat_box(metrics_grid, 2, "Smart Safety Buffer", "+-- GB", "#059669")

        self.lbl_reasoning = tk.Label(
            right_card,
            text="RAG reasoning summary will appear here.",
            font=("Segoe UI", 9),
            fg="#334155",
            bg="#f8fafc",
            highlightbackground="#e2e8f0",
            highlightthickness=1,
            wraplength=590,
            justify="left",
            padx=10,
            pady=6,
        )
        self.lbl_reasoning.pack(fill="x", padx=18, pady=(0, 8))

        cmd_box = tk.Frame(right_card, bg="#f8fafc", highlightbackground="#e2e8f0", highlightthickness=1)
        cmd_box.pack(fill="x", padx=18, pady=(0, 8))
        tk.Label(cmd_box, text="Ready-to-use Slurm Command:", font=("Segoe UI", 9, "bold"), fg="#475569", bg="#f8fafc").pack(anchor="w", padx=10, pady=(6, 2))
        cmd_inner = tk.Frame(cmd_box, bg="#f8fafc")
        cmd_inner.pack(fill="x", padx=10, pady=(0, 8))
        self.lbl_sbatch = tk.Label(cmd_inner, text="sbatch --mem=--G ...", font=("Consolas", 10), fg="#0f172a", bg="#f8fafc")
        self.lbl_sbatch.pack(side="left")
        tk.Button(
            cmd_inner,
            text="Copy",
            font=("Segoe UI", 9, "bold"),
            bg="#e2e8f0",
            relief="flat",
            cursor="hand2",
            padx=10,
            command=self._copy_sbatch,
        ).pack(side="right")

        self.calc_fig = Figure(figsize=(5.6, 2.0), dpi=96, facecolor="#ffffff")
        self.calc_ax = self.calc_fig.add_subplot(111)
        self.calc_canvas = FigureCanvasTkAgg(self.calc_fig, master=right_card)
        self.calc_canvas.get_tk_widget().pack(fill="both", expand=True, padx=18, pady=(2, 12))

    def _make_stat_box(self, parent: tk.Frame, col: int, title: str, val: str, accent: str) -> tk.Label:
        box = tk.Frame(parent, bg="#f8fafc", highlightbackground="#e2e8f0", highlightthickness=1)
        box.grid(row=0, column=col, sticky="ew", padx=4)
        tk.Label(box, text=title, font=("Segoe UI", 9), fg="#64748b", bg="#f8fafc").pack(anchor="w", padx=10, pady=(8, 2))
        lbl = tk.Label(box, text=val, font=("Segoe UI", 13, "bold"), fg=accent, bg="#f8fafc")
        lbl.pack(anchor="w", padx=10, pady=(0, 8))
        return lbl

    # ------------------------------------------------------------------
    # TAB 2: Full Simulation & Custom CSV
    # ------------------------------------------------------------------
    def _build_simulation_tab(self) -> None:
        top_card = tk.Frame(self.tab_sim, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        top_card.pack(fill="x", pady=(10, 10))

        tk.Label(
            top_card,
            text="Test & Compare All 4 Policies on Identical IN2P3 2024 Workload",
            font=("Segoe UI", 12, "bold"),
            fg="#0f172a",
            bg="#ffffff",
        ).pack(anchor="w", padx=18, pady=(14, 4))
        tk.Label(
            top_card,
            text="Rebuild ChromaDB knowledge base + run simulated HPC replay on the 10,000-job IN2P3 2024 trace, or load your own CSV.",
            font=("Segoe UI", 9),
            fg="#64748b",
            bg="#ffffff",
        ).pack(anchor="w", padx=18, pady=(0, 12))

        controls = tk.Frame(top_card, bg="#ffffff")
        controls.pack(fill="x", padx=18, pady=(0, 14))

        self.btn_run_sim = tk.Button(
            controls,
            text="▶ Run Full RAG Simulation (IN2P3 10k)",
            font=("Segoe UI", 10, "bold"),
            fg="#ffffff",
            bg="#059669",
            activebackground="#047857",
            relief="flat",
            cursor="hand2",
            padx=14,
            pady=8,
            command=lambda: self._start_simulation_thread(None),
        )
        self.btn_run_sim.pack(side="left", padx=(0, 10))

        self.btn_upload_csv = tk.Button(
            controls,
            text="📂 Load Your Own CSV File...",
            font=("Segoe UI", 10, "bold"),
            fg="#0f172a",
            bg="#e2e8f0",
            activebackground="#cbd5e1",
            relief="flat",
            cursor="hand2",
            padx=14,
            pady=8,
            command=self._choose_custom_csv,
        )
        self.btn_upload_csv.pack(side="left", padx=(0, 14))

        self.lbl_sim_status = tk.Label(
            controls,
            text="Showing latest simulation results.",
            font=("Segoe UI", 10, "italic"),
            fg="#334155",
            bg="#ffffff",
        )
        self.lbl_sim_status.pack(side="left")

        table_card = tk.Frame(self.tab_sim, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        table_card.pack(fill="both", expand=True)

        tk.Label(table_card, text="Policy Comparison Results", font=("Segoe UI", 11, "bold"), fg="#0f172a", bg="#ffffff").pack(
            anchor="w", padx=18, pady=(14, 6)
        )

        cols = ("policy", "fail_rate", "utilization", "wasted_gb", "waste_saved", "cold_jobs")
        self.tree_policies = ttk.Treeview(table_card, columns=cols, show="headings", height=5)
        headings = {
            "policy": "Allocation Policy",
            "fail_rate": "Job Failure Rate",
            "utilization": "Memory Utilization",
            "wasted_gb": "Total Wasted RAM (GB)",
            "waste_saved": "Waste Saved vs. User",
            "cold_jobs": "Cold-Start Jobs",
        }
        widths = {"policy": 260, "fail_rate": 130, "utilization": 150, "wasted_gb": 165, "waste_saved": 155, "cold_jobs": 120}
        for c in cols:
            self.tree_policies.heading(c, text=headings[c])
            self.tree_policies.column(c, width=widths[c], anchor="center" if c != "policy" else "w")
        self.tree_policies.pack(fill="x", padx=18, pady=(0, 14))

        tk.Label(table_card, text="ChromaDB RAG Prediction Accuracy (Test Set)", font=("Segoe UI", 11, "bold"), fg="#0f172a", bg="#ffffff").pack(
            anchor="w", padx=18, pady=(6, 6)
        )

        mcols = ("model", "r2", "mae", "rmse")
        self.tree_models = ttk.Treeview(table_card, columns=mcols, show="headings", height=4)
        mheads = {"model": "RAG Strategy", "r2": "R² Accuracy Score", "mae": "MAE (GB)", "rmse": "RMSE (GB)"}
        for c in mcols:
            self.tree_models.heading(c, text=mheads[c])
            self.tree_models.column(c, width=220, anchor="center" if c != "model" else "w")
        self.tree_models.pack(fill="x", padx=18, pady=(0, 14))

    # ------------------------------------------------------------------
    # TAB 3: Visual Charts
    # ------------------------------------------------------------------
    def _build_charts_tab(self) -> None:
        bar = tk.Frame(self.tab_charts, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        bar.pack(fill="x", pady=(10, 10))

        self.chart_files = [
            ("Policy Comparison", "02_policy_comparison.png"),
            ("RAG Accuracy & Drivers", "01_ml_model_comparison.png"),
            ("Wastage vs. Failure Trade-Off", "03_tradeoff_curve.png"),
            ("Sample Job Examples", "04_sample_job_allocations.png"),
        ]

        btn_wrap = tk.Frame(bar, bg="#ffffff")
        btn_wrap.pack(fill="x", padx=14, pady=10)

        for label, fname in self.chart_files:
            tk.Button(
                btn_wrap,
                text=label,
                font=("Segoe UI", 9, "bold"),
                fg="#0f172a",
                bg="#e2e8f0",
                activebackground="#cbd5e1",
                relief="flat",
                cursor="hand2",
                padx=12,
                pady=6,
                command=lambda f=fname: self._show_chart(f),
            ).pack(side="left", padx=(0, 8))

        tk.Button(
            btn_wrap,
            text="📁 Open Outputs Folder",
            font=("Segoe UI", 9, "bold"),
            fg="#ffffff",
            bg="#1e293b",
            relief="flat",
            cursor="hand2",
            padx=12,
            pady=6,
            command=self._open_outputs_folder,
        ).pack(side="right")

        viewer = tk.Frame(self.tab_charts, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        viewer.pack(fill="both", expand=True)

        self.lbl_chart_view = tk.Label(viewer, text="Select a chart above.", bg="#ffffff", fg="#64748b", font=("Segoe UI", 11))
        self.lbl_chart_view.pack(fill="both", expand=True, padx=12, pady=12)

    # ------------------------------------------------------------------
    # Logic & Data Loading
    # ------------------------------------------------------------------
    def _find_existing_file(self, relative: str) -> Path | None:
        for base in (self.output_root, self.bundle_root / "outputs"):
            p = base / relative
            if p.exists():
                return p
        return None

    def _load_initial_models(self) -> None:
        rag_path = self._find_existing_file("models/rag_predictor.joblib")
        runtime_path = self._find_existing_file("models/hpmo_runtime.joblib")

        if rag_path and runtime_path:
            self.rag_model = joblib.load(rag_path)
            self.runtime_bundle = joblib.load(runtime_path)
            self._sync_dropdown_options()
            self._prepare_cal_cache()
            self._populate_tables_from_disk()
            self._show_chart("02_policy_comparison.png")
            self.status_badge.config(text="Ready • ChromaDB RAG + IN2P3 2024", bg="#065f46")
            self.calculate_single_job()
        else:
            self.status_badge.config(text="Building ChromaDB RAG...", bg="#b45309")
            self._start_simulation_thread(None)

    def _sync_dropdown_options(self) -> None:
        if self.runtime_bundle is None:
            return
        full_df: pd.DataFrame = self.runtime_bundle["full_df"]
        top_users = full_df["user_id"].value_counts().head(20).index.tolist() + ["new_in2p3_user"]
        self.combo_user["values"] = top_users
        self.combo_cmd["values"] = sorted(full_df["command"].astype(str).unique().tolist())
        self.combo_part["values"] = sorted(full_df["partition"].astype(str).unique().tolist())
        self.combo_acct["values"] = sorted(full_df["account"].astype(str).unique().tolist()[:40])
        if top_users:
            u0 = str(top_users[0])
            row0 = full_df[full_df["user_id"] == u0].iloc[0]
            self.var_user.set(u0)
            self.var_cmd.set(str(row0["command"]))
            self.var_part.set(str(row0["partition"]))
            self.var_acct.set(str(row0["account"]))
            self.var_cpus.set(str(int(row0["req_cpus"])))
            self.var_req_mem.set(str(round(float(row0["req_mem_gb"]), 1)))

    def _prepare_cal_cache(self) -> None:
        if self.rag_model is None or self.runtime_bundle is None:
            return
        full_df: pd.DataFrame = self.runtime_bundle["full_df"]
        n = len(full_df)
        cal_df = full_df.iloc[int(n * 0.60) : int(n * 0.80)].copy().reset_index(drop=True)
        self.cal_df = cal_df
        self.cal_preds, self.cal_unc = self.rag_model.predict_with_uncertainty(cal_df)

    def _on_slider_move(self, val: str) -> None:
        w = float(val)
        tag = "Aggressive RAM Saving" if w < 6 else ("Balanced" if w <= 18 else "Ultra Safe")
        self.lbl_slider.config(text=f"Safety vs. Saving (Weight: {w:.0f} — {tag})")

    def _fill_random_sample(self) -> None:
        if self.runtime_bundle is not None:
            full_df: pd.DataFrame = self.runtime_bundle["full_df"]
            rng = np.random.default_rng()
            if rng.random() < 0.25:
                self.var_user.set("new_in2p3_user")
                self.var_cmd.set("unseen_hpc_workflow")
                self.var_part.set("hpc")
                self.var_acct.set("account_new")
                self.var_cpus.set("8")
                self.var_time.set("240")
                self.var_req_mem.set("48.0")
            else:
                row = full_df.sample(1).iloc[0]
                self.var_user.set(str(row["user_id"]))
                self.var_cmd.set(str(row["command"]))
                self.var_part.set(str(row["partition"]))
                self.var_acct.set(str(row["account"]))
                self.var_cpus.set(str(int(row["req_cpus"])))
                self.var_time.set(str(int(round(float(row["req_timelimit_min"])))))
                self.var_req_mem.set(str(round(float(row["req_mem_gb"]), 2)))
        self.calculate_single_job()

    def _build_single_job_df(self) -> pd.DataFrame:
        full_df: pd.DataFrame = self.runtime_bundle["full_df"]
        category_maps: dict[str, dict[str, int]] = self.runtime_bundle["category_maps"]

        user_id = self.var_user.get().strip() or "new_user"
        command = self.var_cmd.get().strip()
        partition = self.var_part.get().strip()
        account = self.var_acct.get().strip()
        req_cpus = max(1, int(float(self.var_cpus.get())))
        req_time = max(1, int(float(self.var_time.get())))
        req_mem = max(0.1, float(self.var_req_mem.get()))

        user_hist = full_df[full_df["user_id"] == user_id]["actual_max_rss_gb"]
        cmd_hist = full_df[full_df["command"] == command]["actual_max_rss_gb"]
        global_median = float(full_df["actual_max_rss_gb"].median())
        cpu_grp = str(assign_cpu_group(pd.Series([float(req_cpus)])).iloc[0])
        ram_grp = str(assign_ram_group(pd.Series([float(req_mem)])).iloc[0])

        return pd.DataFrame(
            [
                {
                    "user_id": user_id,
                    "account": account,
                    "partition": partition,
                    "command": command,
                    "cpu_group": cpu_grp,
                    "ram_group": ram_grp,
                    "req_cpus": float(req_cpus),
                    "req_gpus": 1.0 if "gpu" in partition else 0.0,
                    "el9": 0.0,
                    "req_timelimit_min": float(req_time),
                    "req_mem_gb": float(req_mem),
                    "req_mem_per_cpu": float(req_mem) / req_cpus,
                    "log_req_mem": float(np.log1p(req_mem)),
                    "submit_hour": 14.0,
                    "day_of_week": 2.0,
                    "queue_load": float(full_df["queue_load"].median()),
                    "user_hist_count": float(len(user_hist)),
                    "user_hist_mean_mem": float(user_hist.mean()) if len(user_hist) > 0 else global_median,
                    "user_hist_std_mem": float(user_hist.std(ddof=1)) if len(user_hist) > 1 else 0.0,
                    "cmd_hist_count": float(len(cmd_hist)),
                    "cmd_hist_mean_mem": float(cmd_hist.mean()) if len(cmd_hist) > 0 else global_median,
                    "cmd_hist_std_mem": float(cmd_hist.std(ddof=1)) if len(cmd_hist) > 1 else 0.0,
                    "account_code": category_maps["account"].get(account, -1),
                    "partition_code": category_maps["partition"].get(partition, -1),
                    "command_code": category_maps["command"].get(command, -1),
                    "user_code": category_maps["user_id"].get(user_id, -1),
                }
            ]
        )

    def calculate_single_job(self) -> None:
        if self.rag_model is None or self.runtime_bundle is None:
            return
        try:
            job_df = self._build_single_job_df()
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter valid numbers for CPUs, Time Limit, and RAM.")
            return

        weight = float(self.var_weight.get())
        policy: AdaptiveHPMOPolicy = self.runtime_bundle["policy"]
        if abs(policy.failure_cost_weight - weight) > 0.25 and self.cal_df is not None:
            policy = AdaptiveHPMOPolicy(
                failure_cost_weight=weight,
                uncertainty_weight=0.35,
                min_history=5,
                cold_start_quantile=0.90,
            ).fit(self.cal_df, self.cal_preds, self.cal_unc)
            self.runtime_bundle["policy"] = policy

        use_llm = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        explanation = self.rag_model.explain_single_job(job_df, use_llm=use_llm)
        pred_gb = np.array([explanation.predicted_mem_gb], dtype=float)
        unc_gb = np.array([explanation.uncertainty_gb], dtype=float)
        alloc = policy.allocate(job_df, pred_gb, unc_gb)

        user_req = float(job_df["req_mem_gb"].iloc[0])
        raw_pred = explanation.predicted_mem_gb
        unc = explanation.uncertainty_gb
        margin = float(alloc.safety_margin_gb[0])
        final_grant = float(alloc.granted_mem_gb[0])
        is_cold = bool(alloc.is_cold_start[0])

        self.lbl_hero_grant.config(text=f"{final_grant:.2f} GB")
        saved = user_req - final_grant
        if saved >= 0:
            pct = 100.0 * saved / max(user_req, 0.1)
            self.lbl_hero_saved.config(text=f"RAM Saved: {saved:.2f} GB ({pct:.0f}% less)", fg="#065f46")
        else:
            self.lbl_hero_saved.config(text=f"Extra Safety: +{-saved:.2f} GB (Prevents OOM)", fg="#b45309")

        if is_cold:
            self.lbl_cold_badge.config(text=f"Mode: Cold-Start | Risk: {explanation.risk_level}", bg="#fef3c7", fg="#92400e")
        else:
            self.lbl_cold_badge.config(text=f"Mode: Adaptive RAG | Risk: {explanation.risk_level}", bg="#d1fae5", fg="#065f46")

        self.lbl_m_user.config(text=f"{user_req:.2f} GB")
        self.lbl_m_raw.config(text=f"{raw_pred:.2f} GB (±{unc:.2f})")
        self.lbl_m_buf.config(text=f"+{margin:.2f} GB")
        self.lbl_reasoning.config(text=f"{explanation.reasoning_mode}: {explanation.reasoning_summary}")

        mem_int = max(1, int(round(final_grant)))
        cpus_int = int(float(self.var_cpus.get()))
        cmd_name = self.var_cmd.get()
        part_name = self.var_part.get()
        self.last_sbatch_cmd = f"sbatch --partition={part_name} --cpus-per-task={cpus_int} --mem={mem_int}G {cmd_name}.sh"
        self.lbl_sbatch.config(text=self.last_sbatch_cmd)

        self.calc_ax.clear()
        labels = ["Proposed HPMO-RAG", "Raw RAG Estimate", "User Request"]
        vals = [final_grant, raw_pred, user_req]
        colors = ["#059669", "#d97706", "#64748b"]
        bars = self.calc_ax.barh(labels, vals, color=colors, height=0.52)
        max_x = max(vals) * 1.24 if max(vals) > 0 else 10
        self.calc_ax.set_xlim(0, max_x)
        self.calc_ax.set_xlabel("Memory (GB)", fontsize=9)
        self.calc_ax.set_title("Comparison for This Job", fontsize=10, fontweight="bold")
        self.calc_ax.grid(axis="x", alpha=0.3)
        for bar, v in zip(bars, vals):
            self.calc_ax.text(v + max_x * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.2f} GB", va="center", fontsize=9, fontweight="bold")
        self.calc_fig.tight_layout()
        self.calc_canvas.draw()

    def _copy_sbatch(self) -> None:
        if self.last_sbatch_cmd:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.last_sbatch_cmd)
            self.status_badge.config(text="Copied sbatch command!", bg="#0284c7")
            self.root.after(2000, lambda: self.status_badge.config(text="Ready • ChromaDB RAG + IN2P3 2024", bg="#065f46"))

    # ------------------------------------------------------------------
    # Simulation Runner
    # ------------------------------------------------------------------
    def _choose_custom_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Select IN2P3 / Slurm Job History CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self._start_simulation_thread(Path(path))

    def _start_simulation_thread(self, csv_path: Path | None) -> None:
        self.btn_run_sim.config(state="disabled")
        self.btn_upload_csv.config(state="disabled")
        self.lbl_sim_status.config(text="Indexing ChromaDB & running HPMO-RAG simulation... (~15s)")
        self.status_badge.config(text="Running RAG Simulation...", bg="#b45309")
        thread = threading.Thread(target=self._run_simulation_worker, args=(csv_path,), daemon=True)
        thread.start()

    def _run_simulation_worker(self, csv_path: Path | None) -> None:
        try:
            bundle_csv = self.bundle_root / "data" / "in2p3_2024_10k.csv"
            target_csv = csv_path if csv_path is not None else (bundle_csv if bundle_csv.exists() else DEFAULT_DATASET_PATH)

            splits = load_and_split_dataset(csv_path=target_csv, seed=42)
            chroma_dir = self.output_root / "chroma_db"
            rag_model = RAGMemoryPredictor(chroma_dir=chroma_dir, top_k=12, seed=42)
            rag_model.fit(splits.train_df)

            model_eval_df = rag_model.evaluate_all(splits.test_df)
            feat_imp_df = rag_model.get_feature_importances()

            cal_preds, cal_unc = rag_model.predict_with_uncertainty(splits.cal_df)
            test_preds, test_unc = rag_model.predict_with_uncertainty(splits.test_df)

            weight = float(self.var_weight.get())
            hpmo_policy = AdaptiveHPMOPolicy(
                failure_cost_weight=weight,
                uncertainty_weight=0.35,
                min_history=5,
                cold_start_quantile=0.90,
            ).fit(splits.cal_df, cal_preds, cal_unc)

            policies = [UserRequestedPolicy(), RawRAGPolicy(), FixedMarginPolicy(0.25), hpmo_policy]
            summary_df, details_dict = compare_policies(splits.test_df, test_preds, test_unc, policies)

            sweep_rows = []
            for w in [1.5, 3.0, 5.0, 8.0, 12.0, 18.0, 28.0, 45.0]:
                sp = AdaptiveHPMOPolicy(
                    failure_cost_weight=w,
                    uncertainty_weight=0.35,
                    min_history=5,
                    cold_start_quantile=0.90,
                ).fit(splits.cal_df, cal_preds, cal_unc)
                summ, _ = simulate_policy(splits.test_df, sp.allocate(splits.test_df, test_preds, test_unc))
                summ["failure_cost_weight"] = w
                sweep_rows.append(summ)
            sweep_df = pd.DataFrame(sweep_rows)

            fig_dir = self.output_root / "figures"
            model_dir = self.output_root / "models"
            fig_dir.mkdir(parents=True, exist_ok=True)
            model_dir.mkdir(parents=True, exist_ok=True)

            model_eval_df.to_csv(self.output_root / "ml_model_metrics.csv", index=False)
            feat_imp_df.to_csv(self.output_root / "feature_importances.csv", index=False)
            summary_df.to_csv(self.output_root / "policy_comparison.csv", index=False)
            sweep_df.to_csv(self.output_root / "tradeoff_sweep.csv", index=False)
            rag_model.save(model_dir / "rag_predictor.joblib")
            runtime_bundle = {
                "policy": hpmo_policy,
                "category_maps": splits.category_maps,
                "full_df": splits.full_df,
                "dataset_name": target_csv.name if target_csv else "in2p3_2024_10k.csv",
            }
            joblib.dump(runtime_bundle, model_dir / "hpmo_runtime.joblib")

            plot_rag_models_and_drivers(model_eval_df, feat_imp_df, fig_dir / "01_ml_model_comparison.png")
            plot_policy_comparison(summary_df, fig_dir / "02_policy_comparison.png")
            plot_tradeoff_curve(sweep_df, weight, fig_dir / "03_tradeoff_curve.png")
            plot_sample_jobs(details_dict, fig_dir / "04_sample_job_allocations.png")

            self.root.after(0, lambda: self._on_simulation_done(rag_model, runtime_bundle, summary_df, model_eval_df))
        except Exception as exc:  # noqa: BLE001
            self.root.after(0, lambda err=str(exc): self._on_simulation_error(err))

    def _on_simulation_done(
        self,
        rag_model: RAGMemoryPredictor,
        runtime_bundle: dict,
        summary_df: pd.DataFrame,
        model_eval_df: pd.DataFrame,
    ) -> None:
        self.rag_model = rag_model
        self.runtime_bundle = runtime_bundle
        self._sync_dropdown_options()
        self._prepare_cal_cache()
        self._fill_policy_table(summary_df)
        self._fill_model_table(model_eval_df)
        self._show_chart("02_policy_comparison.png")
        self.calculate_single_job()
        self.btn_run_sim.config(state="normal")
        self.btn_upload_csv.config(state="normal")
        self.lbl_sim_status.config(text=f"Done! Saved ChromaDB, reports & charts to: {self.output_root}")
        self.status_badge.config(text="Ready • ChromaDB RAG + IN2P3 2024", bg="#065f46")

    def _on_simulation_error(self, err: str) -> None:
        self.btn_run_sim.config(state="normal")
        self.btn_upload_csv.config(state="normal")
        self.lbl_sim_status.config(text="Simulation failed.")
        self.status_badge.config(text="Error", bg="#b91c1c")
        messagebox.showerror("Simulation Error", f"Could not run simulation:\n{err}")

    def _populate_tables_from_disk(self) -> None:
        pol_csv = self._find_existing_file("policy_comparison.csv")
        mod_csv = self._find_existing_file("ml_model_metrics.csv")
        if pol_csv:
            self._fill_policy_table(pd.read_csv(pol_csv))
        if mod_csv:
            self._fill_model_table(pd.read_csv(mod_csv))

    def _fill_policy_table(self, df: pd.DataFrame) -> None:
        for item in self.tree_policies.get_children():
            self.tree_policies.delete(item)
        for _, r in df.iterrows():
            self.tree_policies.insert(
                "",
                "end",
                values=(
                    r["policy"],
                    f"{r['job_failure_rate_pct']:.2f}%",
                    f"{r['effective_utilization_pct']:.2f}%",
                    f"{r['total_wasted_gb']:,.1f}",
                    f"{r.get('waste_reduction_vs_user_pct', 0.0):.2f}%",
                    int(r["cold_start_jobs"]),
                ),
            )

    def _fill_model_table(self, df: pd.DataFrame) -> None:
        for item in self.tree_models.get_children():
            self.tree_models.delete(item)
        for _, r in df.iterrows():
            self.tree_models.insert(
                "",
                "end",
                values=(r["model"], f"{r['r2']:.3f}", f"{r['mae_gb']:.2f} GB", f"{r['rmse_gb']:.2f} GB"),
            )

    def _show_chart(self, filename: str) -> None:
        chart_path = self._find_existing_file(f"figures/{filename}")
        if chart_path is None:
            self.lbl_chart_view.config(text=f"Chart {filename} not found yet. Run simulation first.", image="")
            return
        img = Image.open(chart_path)
        img.thumbnail((1040, 560), Image.Resampling.LANCZOS)
        self.chart_photo = ImageTk.PhotoImage(img)
        self.lbl_chart_view.config(image=self.chart_photo, text="")

    def _open_outputs_folder(self) -> None:
        self.output_root.mkdir(parents=True, exist_ok=True)
        os.startfile(str(self.output_root))


def main() -> None:
    smoke = "--smoke-test" in sys.argv
    root = tk.Tk()
    if smoke:
        root.withdraw()
    app = HPMOApp(root)
    if smoke:
        app.calculate_single_job()
        assert "sbatch" in app.last_sbatch_cmd
        assert app.lbl_hero_grant.cget("text").endswith("GB")
        print("GUI_SMOKE_TEST_OK:", app.lbl_hero_grant.cget("text"), "|", app.last_sbatch_cmd)
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
