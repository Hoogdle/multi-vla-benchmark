import argparse,hashlib,json,os,shutil
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from openpi import transforms
from openpi.shared import normalize
from openpi.training import data_loader
from prepare_pi05_dataset import install_cache_link
from .config import EPISODES,FRAMES,STEPS_PER_EPOCH,dataset_repo_id,make_config,source_metadata


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--agent",choices=("north","south"),required=True);args=p.parse_args()
    source,output=args.source.resolve(),args.output.resolve();manifest,checksum=source_metadata(source)
    audit=json.loads((source/"audit.json").read_text())
    if not audit.get("passed") or audit.get("manifest_sha256")!=checksum: raise ValueError("Stale official loader audit")
    original=source/args.agent;root=output/"dataset"/args.agent;root.mkdir(parents=True,exist_ok=False)
    tables=[];hashes={}
    for path in sorted(original.rglob("*")):
        if not path.is_file():continue
        rel=path.relative_to(original);dst=root/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        if rel.parts[0]=="videos":os.link(path,dst)
        elif path.suffix==".parquet":
            raw=pq.read_table(path).replace_schema_metadata(None);pq.write_table(raw,dst,compression="zstd")
            if not raw.equals(pq.read_table(dst).replace_schema_metadata(None)):raise ValueError("Repack changed data")
            tables.append(raw)
        else:shutil.copyfile(path,dst)
        hashes[str(rel)]=digest(dst)
    info=json.loads((root/"meta/info.json").read_text())
    if (len(tables),info["total_episodes"],info["total_frames"],info["fps"])!=(EPISODES,EPISODES,FRAMES,50):
        raise ValueError("Count/clock mismatch")
    repo=dataset_repo_id(args.agent,source,output);install_cache_link(root,repo)
    cfg=make_config(args.agent,source,output,output/"untrained");dc=cfg.data.create(cfg.assets_dirs,cfg.model)
    dataset=data_loader.create_torch_dataset(dc,16,cfg.model)
    transform=transforms.compose([*dc.repack_transforms.inputs,*dc.data_transforms.inputs])
    states=[];chunks=[];offset=probes=0
    for episode,table in enumerate(tables):
        state=np.asarray(table["observation.state"].to_pylist(),dtype=np.float32)
        action=np.asarray(table["action"].to_pylist(),dtype=np.float32);n=len(state)
        sequence=action[np.minimum(np.arange(n)[:,None]+np.arange(16),n-1)]
        for index in (0,n//2,n-1):
            sample=transform(dataset[offset+index])
            if not np.array_equal(sample["state"],state[index]) or not np.array_equal(sample["actions"],sequence[index]):
                raise ValueError(f"OpenPI clock/value mismatch {episode}/{index}")
            if not sample["prompt"]:raise ValueError("Missing ground-truth prompt")
            probes+=1
        states.append(state);chunks.append(sequence.reshape(-1,9));offset+=n
    if offset!=FRAMES or len(dataset)!=FRAMES:raise ValueError("Incomplete loader audit")
    norms={}
    for key,pieces,discrete in (("state",states,9),("actions",chunks,6)):
        values=np.concatenate(pieces).astype(np.float64);q01,q99=np.quantile(values,[.01,.99],axis=0)
        q01[discrete:],q99[discrete:]=values.min(0)[discrete:],values.max(0)[discrete:]
        if not np.isfinite(values).all() or (q99[discrete:]<=q01[discrete:]).any():raise ValueError("Bad normalization support")
        norms[key]=normalize.NormStats(mean=values.mean(0),std=values.std(0),q01=q01,q99=q99)
    stats_dir=cfg.assets_dirs/repo;normalize.save(stats_dir,norms)
    dc=cfg.data.create(cfg.assets_dirs,cfg.model);transformed=data_loader.transform_dataset(dataset,dc)
    for index in (0,FRAMES//2,FRAMES-1):
        sample=transformed[index]
        if sample["actions"].shape!=(16,32) or not np.isfinite(sample["actions"]).all():raise ValueError("Bad model tensor")
        if np.asarray(sample["tokenized_prompt_mask"]).all():raise ValueError("Prompt truncated")
    report=dict(passed=True,agent=args.agent,source=str(source),output=str(root),repo_id=repo,
        source_manifest_sha256=checksum,episodes=EPISODES,frames=FRAMES,loader_probes=probes,fps=50,
        action_dim=9,steps_per_epoch=STEPS_PER_EPOCH,action_representation="relative_ee_axis_angle_50hz",
        runtime_ik=False,norm_stats=str(stats_dir/"norm_stats.json"),norm_stats_sha256=digest(stats_dir/"norm_stats.json"),
        source_values_preserved=True,dataset_sha256=hashes)
    output.mkdir(parents=True,exist_ok=True);(output/f"{args.agent}_dataset_audit.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="dataset_sha256"},indent=2))


if __name__=="__main__":main()
