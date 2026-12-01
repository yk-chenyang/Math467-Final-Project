"""Run every experiment and regenerate all figures/ and results/ files.

    python run_all.py            # everything (~2 minutes)
    python run_all.py e2 e4      # only some experiments
"""

import importlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "experiments"))

EXPERIMENTS = ["e1_paths", "e2_fixed_step", "e3_sd_rate", "e4_n_step",
               "e5_convergence_order", "e6_rosenbrock_race", "e7_final_round"]

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for name in EXPERIMENTS:
        if wanted and not any(name.startswith(w) for w in wanted):
            continue
        t0 = time.perf_counter()
        importlib.import_module(name).main()
        print(f"[{name} done in {time.perf_counter() - t0:.1f}s]")
