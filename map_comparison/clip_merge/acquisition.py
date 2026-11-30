"""Visible progress for the existing exact CLIP acquisition calculation."""

from contextlib import contextmanager
import multiprocessing
import os
import pickle
import threading
import time

import torch
from botorch.acquisition.multi_objective.logei import qLogNoisyExpectedHypervolumeImprovement
from botorch.acquisition.multi_objective.utils import prune_inferior_points_multi_objective
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning

from clip_merge.partition_worker import initialize_worker, partition_sample


@contextmanager
def cpu_partition_pool(workers):
    # Set these before child imports initialize BLAS/OpenMP. Restore the parent
    # environment immediately; merging and evaluation keep their own settings.
    overrides = dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                     NUMEXPR_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        pool = multiprocessing.get_context("spawn").Pool(workers, initializer=initialize_worker)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    # Pool's context manager terminates and joins children on both normal exit
    # and exceptions, including Ctrl+C while a partition is still computing.
    with pool:
        yield pool


class DeferredPartition(torch.nn.Module):
    """Let BoTorch enqueue all samples before requesting their ordered results."""

    def __init__(self, result, workers):
        super().__init__()
        self._result = result
        self._workers = workers
        self._partition = None

    def _resolve(self):
        if self._partition is None:
            while True:
                try:
                    payload, _, _, _, _ = self._result.get(timeout=1)
                    break
                except multiprocessing.TimeoutError:
                    failed = [p for p in self._workers if p.exitcode is not None]
                    if failed:
                        raise RuntimeError(
                            "A partition worker exited before returning its result "
                            f"(PID {failed[0].pid}, exit {failed[0].exitcode}). "
                            "Try fewer ACQ_PARTITION_WORKERS if memory was exhausted."
                        )
            self._partition = pickle.loads(payload)
            self._result = None
            self._workers = ()
        return self._partition

    def get_hypercell_bounds(self):
        return self._resolve().get_hypercell_bounds()

    def compute_hypervolume(self):
        return self._resolve().compute_hypervolume()

    @property
    def pareto_Y(self):
        return self._resolve().pareto_Y

    @property
    def ref_point(self):
        return self._resolve().ref_point

    def update(self, Y):
        return self._resolve().update(Y)


@contextmanager
def report_elapsed(label, interval=30):
    """Report long-running stages without changing their computation."""
    started = time.perf_counter()
    finished = threading.Event()

    def heartbeat():
        while not finished.wait(interval):
            print(f"[acq] {label}: {time.perf_counter() - started:.0f}s elapsed", flush=True)

    reporter = threading.Thread(target=heartbeat, daemon=True)
    reporter.start()
    try:
        yield
    finally:
        finished.set()
        reporter.join()


class ProgressLogNEHVI(qLogNoisyExpectedHypervolumeImprovement):
    def __init__(self, *args, partition_workers=1, **kwargs):
        if partition_workers < 1:
            raise ValueError("partition_workers must be a positive integer")
        self.partition_workers = partition_workers
        super().__init__(*args, **kwargs)

    def _set_cell_bounds(self, num_new_points):
        # BoTorch chooses the exact/approximate class before calling this method.
        # Wrap that chosen class on this instance; leave the algorithm unchanged.
        partition_class = self.p_class
        total = self.sampler.sample_shape.numel()
        completed = 0

        if self.partition_workers > 1 and self.ref_point.numel() > 2:
            if partition_class is not FastNondominatedPartitioning:
                raise ValueError("Parallel partitions require exact FastNondominatedPartitioning")
            workers = min(self.partition_workers, total)
            print(f"[acq] partition pool: {workers} CPU workers, 1 thread each; "
                  f"{total} exact partitions", flush=True)
            queued = 0
            lock = threading.Lock()

            def report_done(index, result):
                nonlocal completed
                _, seconds, cells, _, _ = result
                with lock:
                    completed += 1
                    # An output pipe closing must not kill Pool's result thread.
                    try:
                        print(f"[acq] partitions completed {completed}/{total}: "
                              f"sample {index} in {seconds:.1f}s; {cells} cells", flush=True)
                    except OSError:
                        pass

            with cpu_partition_pool(workers) as pool:
                # Pool may replace crashed workers silently; retain the original
                # Process handles so waiting for a lost task fails instead of hangs.
                worker_processes = tuple(pool._pool)
                def submit_partition(*args, **kwargs):
                    nonlocal queued
                    queued += 1
                    index = queued
                    result = pool.apply_async(
                        partition_sample,
                        (kwargs["ref_point"].detach().cpu().numpy(),
                         kwargs["Y"].detach().cpu().numpy()),
                        callback=lambda result: report_done(index, result),
                    )
                    return DeferredPartition(result, worker_processes)

                self.p_class = submit_partition
                try:
                    with report_elapsed("parallel posterior sampling / box decomposition"):
                        return super()._set_cell_bounds(num_new_points)
                finally:
                    self.p_class = partition_class

        def partition_with_progress(*args, **kwargs):
            nonlocal completed
            Y = kwargs["Y"]
            # More than two objectives use one CPU partition per posterior sample;
            # two objectives use one batched call for all samples.
            count = Y.shape[0] if Y.ndim == 3 else 1
            label = f"partition {completed + 1}-{completed + count}/{total}"
            print(f"[acq] {label}: starting", flush=True)
            started = time.perf_counter()
            with report_elapsed(label):
                partition = partition_class(*args, **kwargs)
            completed += count
            cells = partition.get_hypercell_bounds().shape[-2]
            print(f"[acq] {label}: done in {time.perf_counter() - started:.1f}s; "
                  f"{cells} cells", flush=True)
            return partition

        self.p_class = partition_with_progress
        try:
            with report_elapsed("posterior sampling / box decomposition"):
                return super()._set_cell_bounds(num_new_points)
        finally:
            self.p_class = partition_class


def build_acquisition(model, train_X, train_Y, ref_point, *, mc_samples=128, partition_workers=1):
    reference = torch.tensor(ref_point, dtype=train_Y.dtype, device=train_Y.device)
    # The original call creates its sampler before the constructor prunes the
    # baseline. Preserve that ordering because both operations consume RNG state.
    sampler = SobolQMCNormalSampler(sample_shape=torch.Size([mc_samples]))
    print(f"[acq] qLogNEHVI: exact partitioning, mc_samples={mc_samples}, "
          f"partition_workers={partition_workers}", flush=True)
    started = time.perf_counter()
    print(f"[acq] pruning {len(train_X)} baseline points", flush=True)
    with report_elapsed("baseline pruning"):
        baseline = prune_inferior_points_multi_objective(
            model=model, X=train_X, ref_point=reference,
        )
    print(f"[acq] pruning done: kept {len(baseline)}/{len(train_X)} points "
          f"in {time.perf_counter() - started:.1f}s", flush=True)
    acquisition = ProgressLogNEHVI(
        model=model, ref_point=reference, X_baseline=baseline,
        prune_baseline=False, alpha=0.0,
        sampler=sampler,
        partition_workers=partition_workers,
    )
    print(f"[acq] construction complete in {time.perf_counter() - started:.1f}s", flush=True)
    return acquisition
