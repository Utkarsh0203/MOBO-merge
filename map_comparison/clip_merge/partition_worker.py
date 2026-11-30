"""CPU-only worker functions; deliberately do not import the experiment runner."""

import os
import pickle
import signal
import time

import torch
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning


def initialize_worker():
    # The parent handles Ctrl+C and terminates its pool on interruption.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def partition_sample(ref_point, values):
    started = time.perf_counter()
    partition = FastNondominatedPartitioning(
        ref_point=torch.from_numpy(ref_point), Y=torch.from_numpy(values),
    )
    cells = partition.get_hypercell_bounds().shape[-2]
    # Plain bytes avoid multiprocessing's tensor shared-memory/file-descriptor
    # transport. Retain the complete BoTorch object, including its HV methods.
    payload = pickle.dumps(partition, protocol=pickle.HIGHEST_PROTOCOL)
    return payload, time.perf_counter() - started, cells, os.getpid(), torch.get_num_threads()
