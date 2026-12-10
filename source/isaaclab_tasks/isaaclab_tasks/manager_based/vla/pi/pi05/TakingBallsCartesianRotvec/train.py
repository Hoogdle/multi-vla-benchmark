
from mavla_paths import resolve_path as _mavla_path
import argparse,hashlib,importlib.util,json,os
from pathlib import Path
from .config import BATCH_SIZE,EPOCHS,STEPS_PER_EPOCH,TRAIN_STEPS,make_config,source_metadata


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument("--prepared",type=Path,required=True);p.add_argument("--training_run",type=Path,required=True)
    p.add_argument("--agent",choices=("north","south"),required=True);args=p.parse_args();gpu={"north":"1","south":"2"}[args.agent]
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=gpu:raise ValueError(f"{args.agent} requires GPU{gpu}")
    prepared,run=args.prepared.resolve(),args.training_run.resolve();audit_path=prepared/f"{args.agent}_dataset_audit.json"
    audit=json.loads(audit_path.read_text());source=Path(audit["source"]);_,checksum=source_metadata(source)
    if not audit.get("passed") or audit["source_manifest_sha256"]!=checksum:raise ValueError("Stale preparation audit")
    cfg=make_config(args.agent,source,prepared,run);package=Path(__file__).resolve().parent
    record=dict(agent=args.agent,gpu=int(gpu),epochs=EPOCHS,steps=TRAIN_STEPS,steps_per_epoch=STEPS_PER_EPOCH,
        batch_size=BATCH_SIZE,completed=False,prepared_root=str(prepared),source_dataset=str(source),
        source_manifest_sha256=checksum,dataset_audit_sha256=digest(audit_path),
        source_sha256={str(x):digest(x) for x in sorted(package.glob("*.py"))},
        initial_weights="gs://openpi-assets/checkpoints/pi05_base/params",
        action_representation="relative_ee_axis_angle_50hz",runtime_ik=True,model="pi0.5",adaptation="LoRA")
    if cfg.checkpoint_dir.exists() or (run/f"{args.agent}_training_started.json").exists():raise FileExistsError("Run exists")
    run.mkdir(parents=True,exist_ok=True);(run/f"{args.agent}_training_started.json").write_text(json.dumps(record,indent=2))
    path=Path(_mavla_path('openpi', 'scripts/train.py'));spec=importlib.util.spec_from_file_location("takingballs_rotvec_train",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.main(cfg)


if __name__=="__main__":main()
