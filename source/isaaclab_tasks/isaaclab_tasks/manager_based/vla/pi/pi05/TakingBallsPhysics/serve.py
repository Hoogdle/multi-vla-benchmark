"""Serve a completed dense-physics PI0.5 checkpoint on its assigned GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from openpi.policies import policy_config
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from TakingBalls.serve import TakingBallsNoisePolicy
from .config import make_config,source_metadata


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training_run',type=Path,required=True)
    parser.add_argument('--agent',choices=('north','south'),required=True)
    parser.add_argument('--port',type=int,required=True)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!={'north':'1','south':'2'}[args.agent]:
        raise ValueError('PI0.5 inference must use its assigned GPU1 or GPU2')
    run=args.training_run.resolve()
    record=json.loads((run/f'{args.agent}_training_complete.json').read_text())
    if (not record['completed'] or record['steps']!=24000 or record['action_representation']!='absolute_joint_100hz'
            or record['initial_weights']!='gs://openpi-assets/checkpoints/pi05_base/params'):
        raise ValueError('Requires a completed full dense-physics candidate')
    _,checksum=source_metadata(record['source_dataset'])
    if checksum!=record['source_manifest_sha256']:
        raise ValueError('Dataset manifest changed after training')
    for filename,expected in record['source_sha256'].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Training source changed: {filename}')
    checkpoint=Path(record['checkpoint'])
    if not (checkpoint/'params').is_dir() or not json.loads((checkpoint/'_CHECKPOINT_METADATA').read_text()).get('commit_timestamp_nsecs'):
        raise ValueError('Checkpoint transaction is incomplete')
    cfg=make_config(args.agent,record['source_dataset'],record['prepared_root'],run)
    norm=checkpoint/'assets'/cfg.data.repo_id/'norm_stats.json'
    if hashlib.sha256(norm.read_bytes()).hexdigest()!=record['norm_stats_sha256']:
        raise ValueError('Checkpoint normalization changed')
    policy=policy_config.create_trained_policy(cfg,checkpoint,sample_kwargs={'num_steps':10})
    wrapped=TakingBallsNoisePolicy(policy,checkpoint,model_action_horizon=16,model_action_dim=32,dataset_action_dim=10)
    WebsocketPolicyServer(policy=wrapped,host='127.0.0.1',port=args.port,metadata=wrapped.metadata).serve_forever()


if __name__=='__main__':main()
