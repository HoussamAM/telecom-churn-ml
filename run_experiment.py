"""Run from the repository root: python run_experiment.py."""
from src.churn import ROOT, run

if __name__ == '__main__':
    run(ROOT / 'data/raw/Customer Churn.csv', ROOT / 'outputs')
