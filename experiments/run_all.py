"""Runs every experiment in order.  About 10-15 minutes on a laptop.
QUICK=1 python experiments/run_all.py does a tiny version (~1 min) for CI."""
import importlib
import time

STEPS = ["e01_data_audit", "e02_stationary_benchmark", "e03_sensitivity",
         "e04_batched_feedback", "e05_creative_fatigue", "e06_contextual",
         "e07_offline_replay", "e08_ctr_model"]

if __name__ == "__main__":
    for name in STEPS:
        t = time.time()
        print(f"\n== {name}")
        importlib.import_module(name).main()
        print(f"   done in {time.time() - t:.0f}s")
