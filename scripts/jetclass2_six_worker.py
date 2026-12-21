"""Initialize the qualified Hydra stack before importing Torch."""
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project/"src"))

if __name__ == "__main__":
    root, task, release, card = sys.argv[1:]
    with ExitStack() as stack:
        if card == "pro6000":
            # The existing cu118 environment is shared with active studies.
            # Install to private node-local scratch, removed after this one job.
            tmp = Path(stack.enter_context(TemporaryDirectory(prefix="jc2_blackwell_")))
            if shutil.disk_usage(tmp).free < 18*2**30:
                raise OSError("Insufficient temporary disk for Blackwell")
            print("Staging temporary PyTorch 2.7.1+cu128 for Blackwell", flush=True)
            subprocess.run([sys.executable, "-I", "-B", "-m", "pip", "--isolated",
                            "install", "--disable-pip-version-check", "--no-cache-dir",
                            "--only-binary=:all:", "--no-compile", "--target", str(tmp),
                            "--index-url", "https://download.pytorch.org/whl/cu128",
                            "torch==2.7.1+cu128"], timeout=600, check=True)
            sys.path.insert(0, str(tmp))
            import torch
            if (torch.__version__ != "2.7.1+cu128" or not Path(torch.__file__).is_relative_to(tmp)
                    or "sm_120" not in torch.cuda.get_arch_list()):
                raise RuntimeError("Missing Blackwell support")
        from hlt_classification.jetclass2_six.worker import run
        run(project, Path(root), task, release, card)
