"""Verify dense OpenPI weighted batches before loading trainable model weights."""
import argparse
import json
from pathlib import Path
import numpy as np
from openpi.training import data_loader
from .config import make_config
from .sampling import verified_subset,install_loader


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    args=parser.parse_args()
    root=args.prepared.resolve()
    reports={}
    for agent in ('north','south'):
        audit=json.loads((root/f'{agent}_dataset_audit.json').read_text())
        cfg=make_config(agent,audit['source'],root,root/'untrained')
        dc=cfg.data.create(cfg.assets_dirs,cfg.model)
        raw=data_loader.create_torch_dataset(dc,16,cfg.model)
        subset,weights,report=verified_subset(raw,root,agent)
        if len(subset)!=audit['valid_observation_windows'] or not np.isclose(weights.sum(),1):
            raise ValueError('Invalid dense observation sampler')
        original=install_loader(root,agent,root/f'{agent}_preflight_sampling.json')
        try:
            loader=data_loader.create_torch_data_loader(dc,cfg.model,16,2,shuffle=True,
                num_batches=1,num_workers=0,seed=42)
            observation,actions=next(iter(loader))
            if actions.shape!=(2,16,32) or observation.state.shape!=(2,32) or not np.isfinite(np.asarray(actions)).all():
                raise ValueError('Wrong normalized/padded OpenPI batch')
        finally:data_loader.create_torch_data_loader=original
        reports[agent]=dict(valid_observations=len(subset),action_batch_shape=list(actions.shape),sampling=report)
    with (root/'sampling_preflight.json').open('x') as stream:
        json.dump(dict(passed=True,agents=reports,learned_task_success_measured=False),stream,indent=2)
    print(json.dumps(dict(passed=True,valid_observations={a:r['valid_observations'] for a,r in reports.items()})))


if __name__=='__main__':main()
