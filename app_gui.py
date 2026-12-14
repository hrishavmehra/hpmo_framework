"""HPMO Desktop Application (GUI) — Easy-to-use Smart HPC Memory Allocator."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
from pathlib import Path

# Configure environment before importing joblib/matplotlib/sklearn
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
    RawMLPolicy,
    UserRequestedPolicy,
)
from src.data_pipeline import load_and_split_dataset
from src.models import MemoryPredictorSuite
from src.plots import (
    plot_ml_models_and_features,
    plot_policy_comparison,
    plot_sample_jobs,
    plot_tradeoff_curve,
)
from src.simulator import compare_policies, simulate_policy


def get_bundle_root() -> Path:
    """Return read-only asset root (supports both source and PyInstaller .exe)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


def get_writable_output_root() -> Path:
    """Return writable folder for saving simulation CSVs, models, and charts."""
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
    """Modern desktop GUI for HPMO Memory Allocation."""

    COMMANDS = [
        "genome_assembly",
        "blast_align",
        "pytorch_train",
        "llm_infer",
        "cfd_sim",
        "molecular_dyn",
        "spark_etl",
        "montecarlo_sim",
        "rna_seq_novo",
    ]
    PARTITIONS = ["compute", "highmem", "gpu", "debug"]
    ACCOUNTS = ["bioinfo", "ai_lab", "physics", "analytics"]
    CPUS = ["2", "4", "8", "16", "32", "64"]

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("HPMO — Smart HPC Memory Allocator")
        self.root.geometry("1160x760")
        self.root.minsize(1020, 680)
        self.root.configure(bg="#f1f5f9")

        self.bundle_root = get_bundle_root()
        self.output_root = get_writable_output_root()

        self.suite: MemoryPredictorSuite | None = None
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
        header = tk.Frame(self.root, bg="#0f172a", height=74)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        left = tk.Frame(header, bg="#0f172a")
        left.pack(side="left", padx=22, pady=12)

        tk.Label(
            left,
            text="HPMO — Smart HPC Memory Allocator",
            font=("Segoe UI", 16, "bold"),
            fg="#ffffff",
            bg="#0f172a",
        ).pack(anchor="w")
        tk.Label(
            left,
            text="Machine Learning-Driven Adaptive Memory Allocation Framework",
            font=("Segoe UI", 10),
            fg="#94a3b8",
            bg="#0f172a",
        ).pack(anchor="w")

        self.status_badge = tk.Label(
            header,
            text="Loading models...",
            font=("Segoe UI", 9, "bold"),
            fg="#ecfdf5",
            bg="#065f46",
            padx=12,
            pady=5,
        )
        self.status_badge.pack(side="right", padx=22)

    def _build_tabs(self) -> None:
        container = tk.Frame(self.root, bg="#f1f5f9")
        container.pack(fill="both", expand=True, padx=16, pady=14)

        self.notebook = ttk.Notebook(container)
        self.notebook.pack(fill="both", expand=True)

        self.tab_calc = tk.Frame(self.notebook, bg="#f1f5f9")
        self.tab_sim = tk.Frame(self.notebook, bg="#f1f5f9")
        self.tab_charts = tk.Frame(self.notebook, bg="#f1f5f9")

        self.notebook.add(self.tab_calc, text="  ⚡ RAM Calculator  ")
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

        # Left Form Card
        left_card = tk.Frame(pane, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        tk.Label(
            left_card,
            text="1. Enter Job Details",
            font=("Segoe UI", 12, "bold"),
            fg="#0f172a",
            bg="#ffffff",
        ).pack(anchor="w", padx=18, pady=(16, 4))
        tk.Label(
            left_card,
            text="Fill in what you want to run. Tip: try typing a new User ID to test Cold-Start mode!",
            font=("Segoe UI", 9),
            fg="#64748b",
            bg="#ffffff",
            wraplength=360,
            justify="left",
        ).pack(anchor="w", padx=18, pady=(0, 12))

        form = tk.Frame(left_card, bg="#ffffff")
        form.pack(fill="x", padx=18)
        form.columnconfigure(1, weight=1)

        self.var_user = tk.StringVar(value="user_005")
        self.var_cmd = tk.StringVar(value="genome_assembly")
        self.var_part = tk.StringVar(value="highmem")
        self.var_acct = tk.StringVar(value="bioinfo")
        self.var_cpus = tk.StringVar(value="16")
        self.var_time = tk.StringVar(value="240")
        self.var_req_mem = tk.StringVar(value="128")
        self.var_weight = tk.DoubleVar(value=12.0)

        rows = [
            ("User ID:", ttk.Combobox(form, textvariable=self.var_user, values=[f"user_{i:03d}" for i in range(1, 21)] + ["new_student"])),
            ("Program / Job Type:", ttk.Combobox(form, textvariable=self.var_cmd, values=self.COMMANDS, state="readonly")),
            ("Cluster Queue:", ttk.Combobox(form, textvariable=self.var_part, values=self.PARTITIONS, state="readonly")),
            ("Department / Account:", ttk.Combobox(form, textvariable=self.var_acct, values=self.ACCOUNTS, state="readonly")),
            ("CPUs Requested:", ttk.Combobox(form, textvariable=self.var_cpus, values=self.CPUS, state="readonly")),
            ("Time Limit (minutes):", ttk.Spinbox(form, from_=15, to=2880, increment=30, textvariable=self.var_time)),
            ("User's Usual Request (GB):", ttk.Spinbox(form, from_=2, to=512, increment=4, textvariable=self.var_req_mem)),
        ]

        for idx, (label_text, widget) in enumerate(rows):
            tk.Label(form, text=label_text, font=("Segoe UI", 10, "bold"), fg="#334155", bg="#ffffff").grid(
                row=idx, column=0, sticky="w", pady=6, padx=(0, 10)
            )
            widget.grid(row=idx, column=1, sticky="ew", pady=6)

        # Trade-off Slider
        slider_box = tk.Frame(left_card, bg="#f8fafc", highlightbackground="#e2e8f0", highlightthickness=1)
        slider_box.pack(fill="x", padx=18, pady=(14, 10))

        self.lbl_slider = tk.Label(
            slider_box,
            text="Safety vs. Saving Slider (Weight: 12 — Balanced)",
            font=("Segoe UI", 10, "bold"),
            fg="#0f172a",
            bg="#f8fafc",
        )
        self.lbl_slider.pack(anchor="w", padx=12, pady=(8, 2))

        slider = tk.Scale(
            slider_box,
            from_=2,
            to=40,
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
        tk.Label(hint_row, text="Ultra Safe (Zero Crash) →", font=("Segoe UI", 8), fg="#64748b", bg="#f8fafc").pack(side="right")

        # Action Buttons
        btn_row = tk.Frame(left_card, bg="#ffffff")
        btn_row.pack(fill="x", padx=18, pady=(6, 16))

        tk.Button(
            btn_row,
            text="Calculate Smart RAM",
            font=("Segoe UI", 11, "bold"),
            fg="#ffffff",
            bg="#059669",
            activebackground="#047857",
            relief="flat",
            cursor="hand2",
            pady=9,
            command=self.calculate_single_job,
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))

        tk.Button(
            btn_row,
            text="Try Sample Job",
            font=("Segoe UI", 10, "bold"),
            fg="#1e293b",
            bg="#e2e8f0",
            activebackground="#cbd5e1",
            relief="flat",
            cursor="hand2",
            padx=12,
            pady=9,
            command=self._fill_random_sample,
        ).pack(side="right")

        # Right Result Card
        right_card = tk.Frame(pane, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        right_card.grid(row=0, column=1, sticky="nsew")

        tk.Label(
            right_card,
            text="2. HPMO Smart Memory Recommendation",
            font=("Segoe UI", 12, "bold"),
            fg="#0f172a",
            bg="#ffffff",
        ).pack(anchor="w", padx=18, pady=(16, 10))

        # Hero Banner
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

        # Breakdown Grid
        metrics_grid = tk.Frame(right_card, bg="#ffffff")
        metrics_grid.pack(fill="x", padx=18, pady=12)
        for c in range(3):
            metrics_grid.columnconfigure(c, weight=1)

        self.lbl_m_user = self._make_stat_box(metrics_grid, 0, "User Asked For", "-- GB", "#64748b")
        self.lbl_m_raw = self._make_stat_box(metrics_grid, 1, "AI Raw Guess (LightGBM)", "-- GB", "#d97706")
        self.lbl_m_buf = self._make_stat_box(metrics_grid, 2, "Smart Safety Buffer", "+-- GB", "#059669")

        # Slurm Command Copy Box
        cmd_box = tk.Frame(right_card, bg="#f8fafc", highlightbackground="#e2e8f0", highlightthickness=1)
        cmd_box.pack(fill="x", padx=18, pady=(0, 10))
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

        # Embedded Mini Comparison Chart
        self.calc_fig = Figure(figsize=(5.8, 2.55), dpi=100, facecolor="#ffffff")
        self.calc_ax = self.calc_fig.add_subplot(111)
        self.calc_canvas = FigureCanvasTkAgg(self.calc_fig, master=right_card)
        self.calc_canvas.get_tk_widget().pack(fill="both", expand=True, padx=18, pady=(2, 14))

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
            text="Test & Compare All 4 Policies on Identical Workload",
            font=("Segoe UI", 12, "bold"),
            fg="#0f172a",
            bg="#ffffff",
        ).pack(anchor="w", padx=18, pady=(14, 4))
        tk.Label(
            top_card,
            text="Run the full ML training + simulated HPC replay on the built-in 7,500-job dataset, or load your own Slurm CSV.",
            font=("Segoe UI", 9),
            fg="#64748b",
            bg="#ffffff",
        ).pack(anchor="w", padx=18, pady=(0, 12))

        controls = tk.Frame(top_card, bg="#ffffff")
        controls.pack(fill="x", padx=18, pady=(0, 14))

        self.btn_run_sim = tk.Button(
            controls,
            text="▶ Run Full Simulation (Built-in Dataset)",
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

        # Results Tables Card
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

        tk.Label(table_card, text="ML Memory Prediction Accuracy (Test Set)", font=("Segoe UI", 11, "bold"), fg="#0f172a", bg="#ffffff").pack(
            anchor="w", padx=18, pady=(6, 6)
        )

        mcols = ("model", "r2", "mae", "rmse")
        self.tree_models = ttk.Treeview(table_card, columns=mcols, show="headings", height=4)
        mheads = {"model": "ML Model", "r2": "R² Accuracy Score", "mae": "MAE (GB)", "rmse": "RMSE (GB)"}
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
            ("ML Model Accuracy & Drivers", "01_ml_model_comparison.png"),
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
        suite_path = self._find_existing_file("models/predictor_suite.joblib")
        runtime_path = self._find_existing_file("models/hpmo_runtime.joblib")

        if suite_path and runtime_path:
            self.suite = joblib.load(suite_path)
            self.runtime_bundle = joblib.load(runtime_path)
            self._prepare_cal_cache()
            self._populate_tables_from_disk()
            self._show_chart("02_policy_comparison.png")
            self.status_badge.config(text="Ready • LightGBM Model Loaded", bg="#065f46")
            self.calculate_single_job()
        else:
            self.status_badge.config(text="Preparing initial models...", bg="#b45309")
            self._start_simulation_thread(None)

    def _prepare_cal_cache(self) -> None:
        if self.suite is None or self.runtime_bundle is None:
            return
        full_df: pd.DataFrame = self.runtime_bundle["full_df"]
        n = len(full_df)
        cal_df = full_df.iloc[int(n * 0.60) : int(n * 0.80)].copy().reset_index(drop=True)
        self.cal_df = cal_df
        self.cal_preds, self.cal_unc = self.suite.predict_with_uncertainty(cal_df)

    def _on_slider_move(self, val: str) -> None:
        w = float(val)
        tag = "Aggressive RAM Saving" if w < 6 else ("Balanced" if w <= 18 else "Ultra Safe")
        self.lbl_slider.config(text=f"Safety vs. Saving Slider (Weight: {w:.0f} — {tag})")

    def _fill_random_sample(self) -> None:
        rng = np.random.default_rng()
        samples = [
            ("user_005", "genome_assembly", "highmem", "bioinfo", "16", "240", "128"),
            ("user_012", "pytorch_train", "gpu", "ai_lab", "8", "120", "64"),
            ("user_008", "cfd_sim", "compute", "physics", "32", "480", "192"),
            ("new_student", "rna_seq_novo", "compute", "bioinfo", "8", "180", "96"),
        ]
        choice = samples[int(rng.integers(0, len(samples)))]
        self.var_user.set(choice[0])
        self.var_cmd.set(choice[1])
        self.var_part.set(choice[2])
        self.var_acct.set(choice[3])
        self.var_cpus.set(choice[4])
        self.var_time.set(choice[5])
        self.var_req_mem.set(choice[6])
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
        req_mem = max(1.0, float(self.var_req_mem.get()))

        user_hist = full_df[full_df["user_id"] == user_id]["actual_max_rss_gb"]
        cmd_hist = full_df[full_df["command"] == command]["actual_max_rss_gb"]
        global_median = float(full_df["actual_max_rss_gb"].median())

        return pd.DataFrame(
            [
                {
                    "user_id": user_id,
                    "account": account,
                    "partition": partition,
                    "command": command,
                    "req_cpus": float(req_cpus),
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
        if self.suite is None or self.runtime_bundle is None:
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
                min_history=8,
                cold_start_quantile=0.94,
            ).fit(self.cal_df, self.cal_preds, self.cal_unc)
            self.runtime_bundle["policy"] = policy

        pred_gb, unc_gb = self.suite.predict_with_uncertainty(job_df)
        alloc = policy.allocate(job_df, pred_gb, unc_gb)

        user_req = float(job_df["req_mem_gb"].iloc[0])
        raw_pred = float(pred_gb[0])
        unc = float(unc_gb[0])
        margin = float(alloc.safety_margin_gb[0])
        final_grant = float(alloc.granted_mem_gb[0])
        is_cold = bool(alloc.is_cold_start[0])

        self.lbl_hero_grant.config(text=f"{final_grant:.1f} GB")
        saved = user_req - final_grant
        if saved >= 0:
            pct = 100.0 * saved / max(user_req, 0.1)
            self.lbl_hero_saved.config(text=f"RAM Saved: {saved:.1f} GB ({pct:.0f}% less)", fg="#065f46")
        else:
            self.lbl_hero_saved.config(text=f"Extra Safety: +{-saved:.1f} GB (Prevents Crash)", fg="#b45309")

        if is_cold:
            self.lbl_cold_badge.config(text="Mode: Cold-Start Safe Fallback", bg="#fef3c7", fg="#92400e")
        else:
            self.lbl_cold_badge.config(text="Mode: Adaptive Historical Profile", bg="#d1fae5", fg="#065f46")

        self.lbl_m_user.config(text=f"{user_req:.1f} GB")
        self.lbl_m_raw.config(text=f"{raw_pred:.1f} GB (±{unc:.1f})")
        self.lbl_m_buf.config(text=f"+{margin:.1f} GB")

        mem_int = max(1, int(round(final_grant)))
        cpus_int = int(float(self.var_cpus.get()))
        cmd_name = self.var_cmd.get()
        part_name = self.var_part.get()
        self.last_sbatch_cmd = f"sbatch --partition={part_name} --cpus-per-task={cpus_int} --mem={mem_int}G {cmd_name}.sh"
        self.lbl_sbatch.config(text=self.last_sbatch_cmd)

        # Update mini bar chart
        self.calc_ax.clear()
        labels = ["Proposed HPMO", "Raw AI Guess", "User Request"]
        vals = [final_grant, raw_pred, user_req]
        colors = ["#059669", "#d97706", "#64748b"]
        bars = self.calc_ax.barh(labels, vals, color=colors, height=0.52)
        max_x = max(vals) * 1.24 if max(vals) > 0 else 10
        self.calc_ax.set_xlim(0, max_x)
        self.calc_ax.set_xlabel("Memory (GB)", fontsize=9)
        self.calc_ax.set_title("Comparison for This Job", fontsize=10, fontweight="bold")
        self.calc_ax.grid(axis="x", alpha=0.3)
        for bar, v in zip(bars, vals):
            self.calc_ax.text(v + max_x * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.1f} GB", va="center", fontsize=9, fontweight="bold")
        self.calc_fig.tight_layout()
        self.calc_canvas.draw()

    def _copy_sbatch(self) -> None:
        if self.last_sbatch_cmd:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.last_sbatch_cmd)
            self.status_badge.config(text="Copied sbatch command!", bg="#0284c7")
            self.root.after(2000, lambda: self.status_badge.config(text="Ready • LightGBM Model Loaded", bg="#065f46"))

    # ------------------------------------------------------------------
    # Simulation Runner
    # ------------------------------------------------------------------
    def _choose_custom_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Slurm Job History CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if path:
            self._start_simulation_thread(Path(path))

    def _start_simulation_thread(self, csv_path: Path | None) -> None:
        self.btn_run_sim.config(state="disabled")
        self.btn_upload_csv.config(state="disabled")
        self.lbl_sim_status.config(text="Running ML training and HPC simulation... please wait (~5s)")
        self.status_badge.config(text="Running Simulation...", bg="#b45309")
        thread = threading.Thread(target=self._run_simulation_worker, args=(csv_path,), daemon=True)
        thread.start()

    def _run_simulation_worker(self, csv_path: Path | None) -> None:
        try:
            default_csv = self.bundle_root / "data" / "slurm_jobs.csv"
            target_csv = csv_path if csv_path is not None else (default_csv if default_csv.exists() else (self.output_root / "slurm_jobs.csv"))

            splits = load_and_split_dataset(csv_path=target_csv, n_synthetic_jobs=7500, seed=42)
            suite = MemoryPredictorSuite(feature_cols=splits.feature_cols, seed=42)
            suite.fit(splits.train_df)

            model_eval_df = suite.evaluate_all(splits.test_df)
            feat_imp_df = suite.get_feature_importances("LightGBM")

            cal_preds, cal_unc = suite.predict_with_uncertainty(splits.cal_df)
            test_preds, test_unc = suite.predict_with_uncertainty(splits.test_df)

            weight = float(self.var_weight.get())
            hpmo_policy = AdaptiveHPMOPolicy(
                failure_cost_weight=weight,
                uncertainty_weight=0.35,
                min_history=8,
                cold_start_quantile=0.94,
            ).fit(splits.cal_df, cal_preds, cal_unc)

            policies = [UserRequestedPolicy(), RawMLPolicy(), FixedMarginPolicy(0.25), hpmo_policy]
            summary_df, details_dict = compare_policies(splits.test_df, test_preds, test_unc, policies)

            sweep_rows = []
            for w in [1.5, 3.0, 5.0, 8.0, 12.0, 18.0, 28.0, 45.0]:
                sp = AdaptiveHPMOPolicy(failure_cost_weight=w, uncertainty_weight=0.35, min_history=8, cold_start_quantile=0.94).fit(
                    splits.cal_df, cal_preds, cal_unc
                )
                summ, _ = simulate_policy(splits.test_df, sp.allocate(splits.test_df, test_preds, test_unc))
                summ["failure_cost_weight"] = w
                sweep_rows.append(summ)
            sweep_df = pd.DataFrame(sweep_rows)

            fig_dir = self.output_root / "figures"
            model_dir = self.output_root / "models"
            fig_dir.mkdir(parents=True, exist_ok=True)
            model_dir.mkdir(parents=True, exist_ok=True)

            model_eval_df.to_csv(self.output_root / "ml_model_metrics.csv", index=False)
            summary_df.to_csv(self.output_root / "policy_comparison.csv", index=False)
            sweep_df.to_csv(self.output_root / "tradeoff_sweep.csv", index=False)
            suite.save(model_dir / "predictor_suite.joblib")
            runtime_bundle = {"policy": hpmo_policy, "category_maps": splits.category_maps, "full_df": splits.full_df}
            joblib.dump(runtime_bundle, model_dir / "hpmo_runtime.joblib")

            plot_ml_models_and_features(model_eval_df, feat_imp_df, fig_dir / "01_ml_model_comparison.png")
            plot_policy_comparison(summary_df, fig_dir / "02_policy_comparison.png")
            plot_tradeoff_curve(sweep_df, weight, fig_dir / "03_tradeoff_curve.png")
            plot_sample_jobs(details_dict, fig_dir / "04_sample_job_allocations.png")

            self.root.after(0, lambda: self._on_simulation_done(suite, runtime_bundle, summary_df, model_eval_df))
        except Exception as exc:  # noqa: BLE001
            self.root.after(0, lambda err=str(exc): self._on_simulation_error(err))

    def _on_simulation_done(
        self,
        suite: MemoryPredictorSuite,
        runtime_bundle: dict,
        summary_df: pd.DataFrame,
        model_eval_df: pd.DataFrame,
    ) -> None:
        self.suite = suite
        self.runtime_bundle = runtime_bundle
        self._prepare_cal_cache()
        self._fill_policy_table(summary_df)
        self._fill_model_table(model_eval_df)
        self._show_chart("02_policy_comparison.png")
        self.calculate_single_job()
        self.btn_run_sim.config(state="normal")
        self.btn_upload_csv.config(state="normal")
        self.lbl_sim_status.config(text=f"Done! Saved reports & charts to: {self.output_root}")
        self.status_badge.config(text="Ready • LightGBM Model Loaded", bg="#065f46")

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
