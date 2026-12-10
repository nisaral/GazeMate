import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "sim" / "biped"), str(ROOT / "sim" / "biped" / "mcu")]


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs whole simulated episodes (skip with -m 'not slow')")
