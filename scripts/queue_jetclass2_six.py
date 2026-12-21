"""Hydra login-node CLI. The default upload cannot submit the full experiment."""
import sys
from pathlib import Path

project=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project/"src"))

if __name__=="__main__":
    from hlt_classification.jetclass2_six.controller import main
    main(project)
