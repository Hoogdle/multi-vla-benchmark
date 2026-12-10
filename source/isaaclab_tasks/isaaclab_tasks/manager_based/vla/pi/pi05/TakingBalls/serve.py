"""Serve a completed TakingBalls PI0.5 checkpoint with explicit backend metadata."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from serve_pi05 import DeterministicNoisePolicy
from . import base_config as base


class TakingBallsNoisePolicy(DeterministicNoisePolicy):
    @property
    def metadata(self):
        return dict(super().metadata, policy_backend='pi05')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent',choices=('north','south'),required=True)
    parser.add_argument('--port',type=int,required=True)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != {'north':'1','south':'2'}[args.agent]:
        raise ValueError('PI0.5 server must use its assigned physical GPU1/2')
    record = json.loads((base.run_root()/f'{args.agent}_training_complete.json').read_text())
    if record.get('completed') is not True or record.get('initial_weights') != 'gs://openpi-assets/checkpoints/pi05_base/params':
        raise ValueError('A completed original-base training record is required')
    if record.get('source_manifest_sha256') != base.SOURCE_SHA256 or record.get('action_representation') != 'absolute_joint_10hz':
        raise ValueError('Wrong training data or action representation')
    for filename,sha in record['source_sha256'].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != sha:
            raise ValueError(f'Training source changed since checkpoint creation: {filename}')
    checkpoint = Path(record['checkpoint']).resolve()
    if not (checkpoint/'params').is_dir() or not (checkpoint/'assets').is_dir():
        raise ValueError('Incomplete inference checkpoint')
    config = base.make_train_config(args.agent,num_train_steps=record['steps'],batch_size=record['batch_size'])
    policy = policy_config.create_trained_policy(config,checkpoint,sample_kwargs={'num_steps':10})
    wrapped = TakingBallsNoisePolicy(policy,checkpoint,model_action_horizon=16,model_action_dim=32,dataset_action_dim=10)
    print(json.dumps(dict(stage='serving',agent=args.agent,port=args.port,checkpoint=str(checkpoint))),flush=True)
    WebsocketPolicyServer(policy=wrapped,host='127.0.0.1',port=args.port,metadata=wrapped.metadata).serve_forever()


if __name__ == '__main__':
    main()
