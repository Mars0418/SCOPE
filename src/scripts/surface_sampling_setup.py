
"""Stage runner for smoke gates and shared full GT-only experiment setup."""
import argparse
from cvgte.surface_experiment import setup,coverage,smoke_train
from cvgte.surface_visualize import candidate_gallery
p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');a=p.parse_args()
setup(a.smoke);coverage(a.smoke);candidate_gallery(a.smoke)
if a.smoke:smoke_train()
