"""Official entry-balanced training with a CUDA allocator bound and scalar AdamW updates.

The official gradient-accumulation argument is forwarded unchanged. This module
changes memory execution only; observations, targets and the sampler are intact.
"""
import argparse
import math
import os
from pathlib import Path
import runpy
import sys


def configure_memory(torch, trainer_class, limit_gib, disable_foreach):
    if not math.isfinite(limit_gib) or limit_gib <= 0:
        raise ValueError('positive finite allocator bound required')
    if torch.cuda.device_count() != 1:
        raise ValueError('memory-bounded training requires exactly one visible GPU')
    capacity = torch.cuda.get_device_properties(0).total_memory
    fraction = limit_gib*2**30/capacity
    if not 0 < fraction <= 1:
        raise ValueError('allocator bound exceeds the visible GPU capacity')
    torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    if disable_foreach:
        original = trainer_class.create_optimizer
        def create_optimizer(trainer):
            optimizer = original(trainer)
            for group in optimizer.param_groups:
                group['foreach'] = False
            optimizer.defaults['foreach'] = False
            return optimizer
        trainer_class.create_optimizer = create_optimizer


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--memory_limit_gib', type=float, required=True)
    parser.add_argument('--disable_optimizer_foreach', action='store_true')
    args, remaining = parser.parse_known_args()
    # Set before importing Torch or constructing any CUDA context.
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    import torch
    from gr00t.experiment.trainer import DualBrainTrainer
    configure_memory(torch, DualBrainTrainer, args.memory_limit_gib, args.disable_optimizer_foreach)
    entry = Path(__file__).with_name('finetune_entry_balanced.py')
    sys.argv = [str(entry), *remaining]
    runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    main()
