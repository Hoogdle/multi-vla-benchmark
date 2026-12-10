"""Official GR00T training with lossless 100 Hz target windows.

Physical targets are unchanged. Sampling starts at real 50 Hz observations,
and verified completed holds use the existing pending-done memory augmentation.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--official_script', type=Path, required=True)
    parser.add_argument('--critical_fraction', type=float, default=.5)
    parser.add_argument('--entry_fraction', type=float, default=.05)
    parser.add_argument('--memory_limit_gib', type=float, default=22.)
    parser.add_argument('--diagnostic_training', action='store_true')
    args, remaining = parser.parse_known_args()
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    import torch
    import tyro
    from gr00t.experiment.trainer import BaseSampler, DualBrainTrainer
    from TakingBalls.finetune_memory_bounded import configure_memory
    from .dataset import PhysicsDataset
    from .sampling import dataset_weights
    configure_memory(torch, DualBrainTrainer, args.memory_limit_gib, True)
    spec = importlib.util.spec_from_file_location('takingballs_physics100_official', args.official_script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    config = tyro.cli(module.ArgsConfig, args=remaining)
    if config.num_gpus != 1 or len(config.dataset_path) != 1:
        raise ValueError('Requires one robot dataset and one visible GPU')
    dataset_path = Path(config.dataset_path[0])
    manifest = json.loads((dataset_path.parent/'manifest.json').read_text())
    if (manifest.get('representation') != 'absolute_joint_100hz'
            or manifest.get('valid_window_start_stride') != 2):
        raise ValueError('Wrong dataset time axis')
    if not args.diagnostic_training and manifest.get('training_dataset_ready') is not True:
        raise ValueError('Full training requires all 60 recovered sources and three runtime replay passes')
    agent = dataset_path.name
    expected = {'north':'TakingBallsPhysics100.memory_config:NorthDataConfig',
                'south':'TakingBallsPhysics100.memory_config:SouthDataConfig'}
    if agent not in expected or config.data_config != expected[agent]:
        raise ValueError('Wrong robot or physics/memory transform configuration')

    class PhaseSampler(BaseSampler):
        def __init__(self, dataset, seed):
            super().__init__(dataset, shuffle=True, seed=seed)
            weights, self.report = dataset_weights(dataset.dataset_path, dataset.all_steps,
                args.critical_fraction, args.entry_fraction)
            self.weights = torch.as_tensor(weights, dtype=torch.double)

        def __iter__(self):
            generator = torch.Generator().manual_seed(self.seed+self.epoch)
            return iter(torch.multinomial(self.weights, len(self.data_source), replacement=True,
                generator=generator).tolist())

    def get_train_sampler(trainer):
        if not isinstance(trainer.train_dataset, PhysicsDataset) or trainer.args.world_size != 1:
            raise ValueError('Official trainer bypassed the real-observation dataset contract')
        sampler = PhaseSampler(trainer.train_dataset, trainer.args.seed)
        output = Path(trainer.args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output/'physics100_training_contract.json').write_text(json.dumps(dict(
            diagnostic_training=args.diagnostic_training, physics_hz=100, observation_hz=50,
            memory_limit_gib=args.memory_limit_gib, pending_done_memory_augmentation=True,
            sampler=sampler.report), indent=2))
        return sampler

    # Patches are local to this training process. Official source files and
    # ongoing 10 Hz baseline runs are preserved.
    module.LeRobotSingleDataset = PhysicsDataset
    DualBrainTrainer._get_train_sampler = get_train_sampler
    module.main(config)


if __name__ == '__main__':
    main()
