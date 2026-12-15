"""Local design, Hydra registration and execution."""
from pathlib import Path
import sys
import time

start = time.monotonic()
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

if __name__=='__main__':
    from hlt_classification.run3_hydra.cli import main
    main(start)
