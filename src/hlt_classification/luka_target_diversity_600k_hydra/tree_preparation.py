"""Bounded spawn workers for exact CPU tree descriptors, ordered before moments."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os

from . import trees


def _chunk(values):
    result=[]
    for p4 in values:
        tree=trees.cluster(p4)
        result.append((tree,trees.relations(tree)))
    return result


def _single_thread():
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[name]="1"
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def descriptors(physical,*,workers=None):
    if workers is None: workers=max(1,int(os.environ.get("SLURM_CPUS_PER_TASK","1"))-1)
    if type(workers) is not int or workers<1: raise ValueError("Invalid bounded tree worker count")
    if workers==1:
        for i in range(len(physical)):
            tree=trees.cluster(physical.particle(i).p4)
            yield tree,trees.relations(tree)
        return
    # Spawn is safe after CUDA initialization. At most 2*workers chunks are
    # in flight, and results/moments retain canonical original row order.
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),initializer=_single_thread) as pool:
        pending=deque(); cursor=0
        def submit():
            nonlocal cursor
            values=[physical.particle(i).p4 for i in range(cursor,min(cursor+32,len(physical)))]
            cursor+=len(values); pending.append(pool.submit(_chunk,values))
        for _ in range(min(2*workers,(len(physical)+31)//32)): submit()
        while pending:
            result=pending.popleft().result()
            if cursor<len(physical): submit()
            yield from result
