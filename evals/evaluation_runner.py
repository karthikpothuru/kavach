"""Run the independent offline golden scenarios."""

from insurance_poc.config import Settings
from insurance_poc.evaluation import evaluate

if __name__ == "__main__":
    raise SystemExit(evaluate(Settings()))
