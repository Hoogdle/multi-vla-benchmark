"""Official GR00T training with additional mass on recorded access-start frames."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch
import tyro
from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.experiment.trainer import BaseSampler, DualBrainTrainer
from temporal_entry_sampling import dataset_weights


class PhaseSampler(BaseSampler):
    def __init__(self, dataset, seed, critical_fraction=.5, entry_fraction=.05):
        super().__init__(dataset, shuffle=True, seed=seed)
        weights, self.report = dataset_weights(dataset.dataset_path, dataset.all_steps, critical_fraction, entry_fraction)
        self.weights = torch.as_tensor(weights, dtype=torch.double)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed+self.epoch)
        return iter(torch.multinomial(self.weights, len(self.data_source), replacement=True,
                                      generator=generator).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--official_script", type=Path, required=True)
    parser.add_argument("--critical_fraction", type=float, default=.5)
    parser.add_argument("--entry_fraction", type=float, default=.05)
    args, remaining = parser.parse_known_args()
    if not (0 < args.critical_fraction < 1 and 0 < args.entry_fraction < 1-args.critical_fraction):
        raise ValueError("preserve positive sampling probability for every original frame")
    spec = importlib.util.spec_from_file_location("takingballs_official_finetune", args.official_script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    config = tyro.cli(module.ArgsConfig, args=remaining)
    if config.num_gpus != 1 or len(config.dataset_path) != 1:
        raise ValueError("phase sampling currently requires one GPU and one dataset")

    def get_train_sampler(trainer):
        if not isinstance(trainer.train_dataset, LeRobotSingleDataset) or trainer.args.world_size != 1:
            raise ValueError("unsupported training dataset or distributed configuration")
        sampler = PhaseSampler(trainer.train_dataset, trainer.args.seed, args.critical_fraction, args.entry_fraction)
        report = Path(trainer.args.output_dir)/"phase_sampling.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(sampler.report, indent=2))
        print(json.dumps(sampler.report), flush=True)
        return sampler

    # The patch exists only in this training process. Official code on disk and
    # its inference entry point are unchanged. BaseSampler's set_epoch behavior
    # is retained, including forwarding the epoch to the dataset.
    DualBrainTrainer._get_train_sampler = get_train_sampler
    module.main(config)


if __name__ == "__main__":
    main()
