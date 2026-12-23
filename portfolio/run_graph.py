"""Reproduce the graph experiments on CPU from the Bihar CSV files."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", MPLBACKEND="Agg")

    def run(*args):
        subprocess.run([sys.executable, *args], cwd=root, env=env, check=True)

    run("prepare.py")
    ablations = ["geo-hourly", "geo-daily", "geo-summary"]
    run("graph_experiment.py", "geo", "peer", "tcn", "tcn_geo", "tcn_peer",
        "dense", "spatial_geo", "spatial_peer", *ablations)
    run("graph_experiment.py", "--lead", "3", "geo", "dense", *ablations)
    for lead in ("1", "6", "12"):
        run("graph_experiment.py", "--lead", lead, "geo")
    for script in ("graph_leads.py", "graph_ablate.py", "graph_scores.py"):
        run(script)
    run("-m", "unittest")


if __name__ == "__main__":
    main()
