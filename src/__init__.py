"""HPMO: Machine Learning-Driven Adaptive Memory Allocation Framework for HPC Systems."""

import os

# Avoid Windows wmic lookup warning in joblib/loky when counting physical cores
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
