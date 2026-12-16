"""Exercise the real spawn/shutdown path with only the Python standard library."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

from hlt_classification.run3_hydra import host_memory as hm


def _start(slots,barrier):
    hm._init_loader(slots)
    barrier.wait(timeout=45)


def _allocate():
    return os.getpid(), bytearray(4 * 1024**2)


@unittest.skipUnless(sys.platform.startswith('linux'), 'Requires Linux procfs')
class LoaderPeaks(unittest.TestCase):
    def test_real_spawn_and_shutdown(self):
        ctx = multiprocessing.get_context('spawn')
        # Reproduce a large parent calling spawn. Only the membership file
        # and Slurm identity are simulated. All peak readings are real.
        ballast = bytearray(128 * 1024**2)
        with tempfile.TemporaryDirectory() as root:
            membership = Path(root)/'membership'
            membership.write_text('12:freezer:/slurm_gpu1801/uid_42/job_365050/step_batch\n'
                                  '10:memory:/system.slice/slurmd.service\n'
                                  '0::/system.slice/slurmd.service\n')
            read = hm.read
            with (patch.dict(os.environ,SLURM_JOB_ID='365050'),
                  patch.object(hm,'_identity',return_value=('gpu1801',42)),
                  patch.object(hm,'read',lambda:read(membership,Path(root))),
                  hm.capture_loaders()):
                initial = hm.read()
                for _ in range(6):
                    with hm.loader_options(ctx,4) as options:
                        # Force four simultaneous loaders even on a single CPU.
                        self.assertIs(options['initializer'],hm._init_loader)
                        with ProcessPoolExecutor(4,mp_context=ctx,initializer=_start,
                                                 initargs=(*options['initargs'],ctx.Barrier(4))) as pool:
                            jobs = [pool.submit(_allocate) for _ in range(4)]
                            pids = {j.result(timeout=60)[0] for j in jobs}
                            del jobs
                    rows = hm.read()['loader_pools'][-1]
                    self.assertEqual(len(rows),4)
                    self.assertTrue(pids.issubset({r['pid'] for r in rows}))
                    self.assertTrue(all(r['vmhwm_kib']>4096 for r in rows if r['pid'] in pids))
                row = hm.final(initial)
                self.assertEqual(initial['loader_pools'],[])
                self.assertGreaterEqual(row['self_kib'],len(ballast)//1024)
                self.assertLess(row['loader_peak_kib'],row['self_kib'])
                print('Linux RSS KiB', {k:row[k] for k in
                      ('self_kib','largest_child_kib','loader_peak_kib')},flush=True)
            self.assertIsNone(hm._POOLS.get())


if __name__=='__main__':
    unittest.main()
