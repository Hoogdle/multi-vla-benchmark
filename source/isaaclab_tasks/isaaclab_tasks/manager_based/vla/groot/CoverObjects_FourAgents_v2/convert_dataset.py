"""Package 40 verified native base-frame 6D relative EE demonstrations."""
import argparse
import hashlib
import json
from pathlib import Path

from .paths import artifact_path, configure_caches
from .task_contract import (
    ACTION_DIM,
    RAW_ACTION_DIM,
    NATIVE_EE_RAW_ACTION_DIM,
    AGENTS,
    CAMERAS,
    COVER_ASSEMBLY_WARMUP_FRAMES,
    FPS,
    PHASES,
    SCHEMA,
    STATE_DIM,
    TRAINING_ACTION_DIM,
)
from .dataset_contract import validate_manifest, validate_dataset, validate_validation_manifest
from .ee_delta import EE_ACTION_SCALE, MAX_ROTATION_STEP_RAD, MAX_TRANSLATION_STEP_M


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def temporal_plan(samples):
    """Return deterministic source rows omitted from policy time and their phase IDs."""
    if not samples:
        raise ValueError("Empty raw episode")
    phase_ids = []
    for index, sample in enumerate(samples):
        bits = sample.get("memory", [])[:len(PHASES)]
        if len(bits) != len(PHASES) or any(value not in (0, 0., 1, 1.) for value in bits) or sum(bits) != 1:
            raise ValueError(f"Invalid phase memory at raw frame {index}")
        phase_ids.append(bits.index(1) if 1 in bits else bits.index(1.))
    dropped = []
    for phase, allowed in (("object_transfer", (0, 10)),
                           ("cover_assembly", (COVER_ASSEMBLY_WARMUP_FRAMES,))):
        phase_id = PHASES.index(phase)
        starts = [i for i, value in enumerate(phase_ids)
                  if value == phase_id and (i == 0 or phase_ids[i - 1] != value)]
        if len(starts) != 1 or starts[0] == 0:
            raise ValueError(f"Expected one noninitial {phase} transition")
        start = starts[0]
        action_length = len(samples[0]["agents"][AGENTS[0]]["action"])
        motor_dim = 7 if action_length == NATIVE_EE_RAW_ACTION_DIM else 8
        native_ee = action_length == NATIVE_EE_RAW_ACTION_DIM
        reference = {agent: samples[start - 1]["agents"][agent]["action"][:motor_dim]
                     for agent in AGENTS}
        count = 0
        for index in range(start, len(samples)):
            if phase_ids[index] != phase_id:
                break
            current = {
                agent: samples[index]["agents"][agent]["action"][:motor_dim]
                for agent in AGENTS
            }
            same = (
                all(
                    all(abs(float(value) - float(expected)) <= 1e-5
                        for value, expected in zip(current[agent], reference[agent]))
                    for agent in AGENTS
                )
                if native_ee
                else all(current[agent] == reference[agent] for agent in AGENTS)
            )
            if not same:
                break
            count += 1
        if count not in allowed:
            raise ValueError(f"Unexpected {phase} stationary prefix: {count} frames")
        if count:
            dropped.append(dict(phase=phase, start=start, end=start + count,
                                frames=count, reason="physics_settle_not_policy_time"))
    omitted = {index for span in dropped for index in range(span["start"], span["end"])}
    retained = [index for index in range(len(samples)) if index not in omitted]
    if len(retained) + len(omitted) != len(samples):
        raise RuntimeError("Temporal preprocessing lost source rows")
    return dict(source_frames=len(samples), converted_frames=len(retained),
                dropped_ranges=dropped, retained_indices=retained, phase_ids=phase_ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--normalization-source", help="Create the held-out validation dataset using this audited training dataset's statistics")
    args = parser.parse_args()
    configure_caches()
    sources = [artifact_path(path) for path in args.episodes]
    output = artifact_path(args.output)
    training_root = artifact_path(args.normalization_source) if args.normalization_source else None
    training_manifest, training_digest = validate_dataset(training_root) if training_root else (None, None)
    split = "validation" if training_root else "train"
    if output.exists():
        raise FileExistsError(output)
    metadata = [json.loads((source/"episode.json").read_text()) for source in sources]
    if any(meta.get("action_representation") != "relative_ee_cartesian_axis_angle_10hz"
           or meta.get("action_label_source") != "executed_relative_ee_command"
           or meta.get("joint_label_source") is not None for meta in metadata):
        raise ValueError("Training conversion accepts only actions executed through the native EE runtime")
    # Build compact index plans one episode at a time.  Keeping all raw JSON
    # dictionaries resident would multiply memory during the four-agent spawn.
    temporal_plans = [temporal_plan([json.loads(line) for line in
                                     (source/"frames.jsonl").read_text().splitlines()])
                      for source in sources]
    profiles = [dict(initialization=meta.get("initialization"),
                     control_configuration=meta.get("control_configuration"),
                     object_scale=meta.get("result", {}).get("object_scale")) for meta in metadata]
    if not profiles or any(not p["initialization"] or not p["control_configuration"]
                           or p["object_scale"] != 1.0 for p in profiles):
        raise ValueError("Recordings must identify their initialization and actuator configuration")
    if any(profile != profiles[0] for profile in profiles[1:]):
        raise ValueError("Do not combine different initialization/actuator profiles into one training run")
    episodes = []
    for source, meta in zip(sources,metadata):
        if meta.get("schema") != SCHEMA or meta.get("fps") != FPS or meta.get("object_attachment") is not False:
            raise ValueError(f"Unsupported recording: {source}")
        if meta.get("result",{}).get("task_success_measured") is not True:
            raise ValueError(f"A grasp/lift diagnostic is not a full demonstration: {source}")
        hashes = meta.get("files_sha256",{})
        expected = {"frames.jsonl", *(f"{a}_wrist.mp4" for a in AGENTS), "external_north.mp4", "external_south.mp4"}
        if not expected.issubset(hashes):
            raise ValueError("Incomplete synchronized raw recording")
        for relative,digest in hashes.items():
            path = artifact_path(source/relative)
            if not path.is_relative_to(source) or file_hash(path) != digest:
                raise ValueError(f"Changed source recording: {path}")
        if hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest() != meta["source_sha256"]:
            raise ValueError("Source digest does not match its files")
        plan = temporal_plans[len(episodes)]
        episodes.append({k:meta[k] for k in ("episode_id","shape","spawn_seed","source_sha256","success","dispatch_verified")}
                        | {"split":split, "source":str(source), "geometry":meta["geometry"],
                           "source_frames":plan["source_frames"], "converted_frames":plan["converted_frames"],
                           "dropped_ranges":plan["dropped_ranges"]})
    manifest = dict(schema=SCHEMA,representation="relative_ee_cartesian_axis_angle_10hz",fps=FPS,state_dim=STATE_DIM,
                    action_dim=ACTION_DIM,stored_action_dim=TRAINING_ACTION_DIM,
                    ee_label_source="executed_relative_ee_command",native_ee_execution=True,
                    ee_delta_frame="robot_base", ee_rotation="axis_angle_rotation_vector_radians",
                    ee_action_scale=EE_ACTION_SCALE,
                    ee_translation_norm_limit_m=MAX_TRANSLATION_STEP_M,
                    ee_rotation_norm_limit_rad=MAX_ROTATION_STEP_RAD,
                    instruction_label_source="recorded_simulator_oracle_phase_instruction",
                    vlm_output_in_vla_dataset=False,
                    object_scale=1.0,
                    normalization_split="train",agents=list(AGENTS),episodes=episodes,
                    environment_profile=profiles[0], dataset_split=split,
                    temporal_preprocessing={
                        "schema":"coverobjects_temporal_contract_v2",
                        "training_phase_guard":"stored_last_dimension_not_model_output",
                        "cross_phase_future_actions":"masked_from_loss",
                        "cover_assembly_physics_settle_frames_removed":COVER_ASSEMBLY_WARMUP_FRAMES,
                        "runtime_contract":"hold_without_policy_calls_during_cover_assembly_physics_settle",
                    })
    if training_root:
        manifest["normalization_source_sha256"] = training_digest
        validate_validation_manifest(manifest, training_manifest, training_digest)
    else:
        validate_manifest(manifest)  # before creating any converted dataset files
    import av
    import numpy as np
    import pyarrow.parquet as pq
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    temporary = artifact_path(output.with_name(output.name+".partial"))
    temporary.mkdir(parents=True,exist_ok=False)
    features = {"observation.state":{"dtype":"float32","shape":(STATE_DIM,),"names":None},
                "action":{"dtype":"float32","shape":(TRAINING_ACTION_DIM,),"names":[
                    "dx_base_scaled","dy_base_scaled","dz_base_scaled","rx_base_scaled","ry_base_scaled",
                    "rz_base_scaled","gripper","READY","CLEAR","DONE","training_phase_guard"]},
                **{f"observation.images.{c}":{"dtype":"video","shape":(224,224,3),
                   "names":["height","width","channel"]} for c in CAMERAS}}
    modality = {"state":{"arm_joints":{"start":0,"end":7},"gripper_joints":{"start":7,"end":9},
                         "shared_memory":{"start":9,"end":STATE_DIM}},
                "action":{name:{"start":start,"end":end} for name,start,end in
                          (("cartesian_translation",0,3),("cartesian_rotation",3,6),
                           ("gripper",6,7),("ready",7,8),("clear",8,9),("done",9,10),
                           ("training_phase_guard",10,11))},
                "video":{c:{"original_key":f"observation.images.{c}"} for c in CAMERAS},
                "annotation":{"human.action.task_description":{"original_key":"annotation.human.action.task_description"}}}
    for group in ("state","action"):
        for segment in modality[group].values():
            segment.update(absolute=True,dtype="float32")
    checks = []
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(convert_agent, agent, temporary, sources, metadata, temporal_plans,
                            features, modality, training_root)
                for agent in AGENTS]
        checks = [job.result() for job in as_completed(jobs)]
    checks.sort(key=lambda row: AGENTS.index(row["agent"]))
    raw = json.dumps(manifest,indent=2).encode()
    (temporary/"manifest.json").write_bytes(raw)
    hashes = {str(path.relative_to(temporary)):file_hash(path) for path in temporary.rglob("*") if path.is_file() and path.name!="manifest.json"}
    (temporary/"audit.json").write_text(json.dumps({"passed":True,"manifest_sha256":hashlib.sha256(raw).hexdigest(),
        "files_sha256":hashes,"checks":checks},indent=2))
    validate_dataset(temporary, training_root=training_root)
    temporary.rename(output)
    print(json.dumps({"dataset":str(output),"verified_ee_episodes":len(episodes),"agents":list(AGENTS)}),flush=True)


def convert_agent(agent, temporary, sources, metadata, temporal_plans, features, modality, training_root):
    import av
    import os
    import time
    import numpy as np
    import pyarrow.parquet as pq
    import lerobot.common.datasets.lerobot_dataset as lerobot_dataset_module
    from concurrent.futures import ThreadPoolExecutor
    import glob
    from PIL import Image
    from types import MethodType
    from lerobot.common.datasets.compute_stats import get_feature_stats, sample_indices
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    # AV1 is needlessly slow for this server-side training cache and caused
    # severe encoder contention across four synchronized agents.  H.264 is an
    # officially supported LeRobot codec and preserves the exact frame grid.
    def encode_h264_fast(imgs_dir, video_path, fps, overwrite=False, **_):
        """Encode the audited PNG grid with low-overhead, lossless-timing H.264."""
        inputs = sorted(glob.glob(str(Path(imgs_dir) / "frame_[0-9][0-9][0-9][0-9][0-9][0-9].png")))
        if not inputs:
            raise FileNotFoundError(imgs_dir)
        video_path = Path(video_path)
        video_path.parent.mkdir(parents=True, exist_ok=overwrite)
        with Image.open(inputs[0]) as first:
            width, height = first.size
        with av.open(str(video_path), "w") as encoded:
            stream = encoded.add_stream("libx264", fps, options={
                "g": "2", "crf": "20", "preset": "ultrafast", "threads": "2"})
            stream.pix_fmt = "yuv420p"; stream.width = width; stream.height = height
            for path in inputs:
                with Image.open(path) as picture:
                    frame = av.VideoFrame.from_image(picture.convert("RGB"))
                for packet in stream.encode(frame):
                    encoded.mux(packet)
            for packet in stream.encode():
                encoded.mux(packet)
        if not video_path.is_file():
            raise OSError(f"Video encoding did not create {video_path}")

    lerobot_dataset_module.encode_video_frames = encode_h264_fast
    root = temporary/agent
    repo_id = f"isaaclab/coverobjects_four_{agent}_temporal_v2"
    dataset = LeRobotDataset.create(repo_id,FPS,root=root,robot_type="franka",features=features,
                                    image_writer_threads=4,video_backend="pyav")
    def skip_intermediate_png(self, image, path):
        # Frames are encoded directly below.  Per-episode image statistics use
        # the same deterministic LeRobot sample indices in memory.
        return None

    dataset._save_image = MethodType(skip_intermediate_png, dataset)
    original_compute_episode_stats = lerobot_dataset_module.compute_episode_stats

    def compute_episode_stats_in_memory(episode_data, current_features):
        nonvideo_features = {key:value for key,value in current_features.items()
                             if value["dtype"] not in ("image", "video")}
        nonvideo_data = {key:value for key,value in episode_data.items()
                         if key in nonvideo_features}
        result = original_compute_episode_stats(nonvideo_data, nonvideo_features)
        for key, samples in dataset._coverobjects_video_stats_samples.items():
            array = np.stack(samples).transpose(0, 3, 1, 2)
            values = get_feature_stats(array, axis=(0, 2, 3), keepdims=True)
            result[key] = {name:(value if name == "count" else np.squeeze(value / 255.0, axis=0))
                           for name,value in values.items()}
        return result

    lerobot_dataset_module.compute_episode_stats = compute_episode_stats_in_memory

    def encode_episode_videos_parallel(self, episode_index):
        jobs, paths = [], {}
        with ThreadPoolExecutor(max_workers=len(self.meta.video_keys)) as pool:
            for key in self.meta.video_keys:
                video_path = self.root / self.meta.get_video_file_path(episode_index, key)
                paths[key] = str(video_path)
                if video_path.is_file():
                    continue
                # Both external views are byte-identical across the four agent
                # datasets.  Encode them once in north_left, then hard-link the
                # completed files.  Wrist streams remain independently encoded.
                if agent != "north_left" and key in (
                        "observation.images.external_north", "observation.images.external_south"):
                    continue
                image_dir = self._get_image_file_path(
                    episode_index=episode_index, image_key=key, frame_index=0).parent
                jobs.append(pool.submit(lerobot_dataset_module.encode_video_frames,
                                        image_dir, video_path, self.fps, overwrite=True))
            for job in jobs:
                job.result()
        marker = temporary / f".external_videos_episode_{episode_index:06d}.ready"
        if agent == "north_left":
            marker.write_text("external videos encoded and closed\n")
        else:
            deadline = time.monotonic() + 1800
            while not marker.is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for shared external videos, episode {episode_index}")
                time.sleep(.2)
            for key in ("observation.images.external_north", "observation.images.external_south"):
                video_path = Path(paths[key])
                reference = temporary / "north_left" / self.meta.get_video_file_path(episode_index, key)
                if not reference.is_file():
                    raise FileNotFoundError(reference)
                video_path.parent.mkdir(parents=True, exist_ok=True)
                os.link(reference, video_path)
        return paths

    dataset.encode_episode_videos = MethodType(encode_episode_videos_parallel, dataset)
    states, actions = [], []
    for index,(source,meta,plan) in enumerate(zip(sources,metadata,temporal_plans)):
        samples = [json.loads(line) for line in (source/"frames.jsonl").read_text().splitlines()]
        if len(samples) != meta["frames"] or not samples:
            raise ValueError("Raw frame count mismatch")
        containers = {c:av.open(str(source/(f"{agent}_wrist.mp4" if c=="own_wrist" else c+".mp4"))) for c in CAMERAS}
        readers = {c:iter(container.decode(video=0)) for c,container in containers.items()}
        dataset._coverobjects_stats_sample_indices = set(sample_indices(plan["converted_frames"]))
        dataset._coverobjects_video_stats_samples = {
            f"observation.images.{camera}": [] for camera in CAMERAS}
        encoded = {}
        encode_cameras = ["own_wrist", *(CAMERAS[1:] if agent == "north_left" else ())]
        for camera in encode_cameras:
            key = f"observation.images.{camera}"
            video_path = root / dataset.meta.get_video_file_path(index, key)
            video_path.parent.mkdir(parents=True, exist_ok=True)
            container = av.open(str(video_path), "w")
            stream = container.add_stream("libx264", FPS, options={
                "g": "2", "crf": "20", "preset": "ultrafast", "threads": "2"})
            stream.pix_fmt = "yuv420p"; stream.width = stream.height = 224
            encoded[camera] = [container, stream]
        try:
            retained = set(plan["retained_indices"])
            converted = 0
            for frame_index,sample in enumerate(samples):
                if sample["frame"] != frame_index or abs(sample["timestamp"]-frame_index/FPS) > 1e-6:
                    raise ValueError("Raw observation/action timestamps are not synchronized")
                if frame_index and sample["control_step"]-samples[frame_index-1]["control_step"] != 5:
                    raise ValueError("Raw control interval changed")
                state = np.asarray(sample["agents"][agent]["state"],dtype=np.float32)
                raw_action = np.asarray(sample["agents"][agent]["action"],dtype=np.float32)
                if state.shape != (STATE_DIM,) or raw_action.shape != (NATIVE_EE_RAW_ACTION_DIM,) or not np.isfinite(np.r_[state,raw_action]).all():
                    raise ValueError("Invalid numeric training frame")
                if not np.array_equal(state[9:],np.asarray(sample["memory"],dtype=np.float32)):
                    raise ValueError("Agent observation does not contain the recorded causal memory")
                images = {}
                for camera,reader in readers.items():
                    picture = next(reader)
                    if picture.time is None or abs(picture.time-frame_index/FPS) > .002:
                        raise ValueError("Raw video PTS does not match the action frame")
                    images[f"observation.images.{camera}"] = picture.reformat(width=224,height=224,format="rgb24").to_ndarray()
                if frame_index not in retained:
                    continue
                for camera, (container, stream) in encoded.items():
                    frame = av.VideoFrame.from_ndarray(
                        images[f"observation.images.{camera}"], format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                if converted in dataset._coverobjects_stats_sample_indices:
                    for key, image in images.items():
                        dataset._coverobjects_video_stats_samples[key].append(image)
                action = raw_action.astype(np.float32, copy=True)
                if action.shape != (ACTION_DIM,) or not np.isfinite(action).all():
                    raise ValueError("Invalid converted relative EE command")
                stored_action = np.r_[action, np.float32(plan["phase_ids"][frame_index])].astype(np.float32)
                dataset.add_frame({"observation.state":state,"action":stored_action,
                                   "task":sample["agents"][agent]["instruction"],**images})
                states.append(state);actions.append(stored_action);converted += 1
            if any(next(reader,None) is not None for reader in readers.values()):
                raise ValueError("Raw video contains extra frames")
            for container, stream in encoded.values():
                for packet in stream.encode():
                    container.mux(packet)
                container.close()
            encoded.clear()
            dataset.save_episode()
        finally:
            for container, stream in encoded.values():
                try:
                    for packet in stream.encode():
                        container.mux(packet)
                    container.close()
                except Exception:
                    pass
            for container in containers.values():
                container.close()
        if converted != plan["converted_frames"]:
            raise RuntimeError("Converted frame count differs from temporal plan")
        print(json.dumps({"agent":agent,"converted_episodes":index+1,
                          "source_frames":len(samples),"converted_frames":converted}),flush=True)
    for path in root.glob("data/**/*.parquet"):
        table = pq.read_table(path)
        table = table.append_column("annotation.human.action.task_description",table["task_index"])
        pq.write_table(table,path)
    info = json.loads((root/"meta/info.json").read_text())
    info["features"]["annotation.human.action.task_description"] = {"dtype":"int64","shape":[1],"names":None}
    (root/"meta/info.json").write_text(json.dumps(info,indent=2))
    (root/"meta/modality.json").write_text(json.dumps(modality,indent=2))
    stats = {}
    for key,array in (("observation.state",np.asarray(states)),("action",np.asarray(actions))):
        stats[key] = {"min":array.min(0).tolist(),"max":array.max(0).tolist(),"mean":array.mean(0).tolist(),
                      "std":array.std(0).tolist(),"q01":np.quantile(array,.01,axis=0).tolist(),
                      "q99":np.quantile(array,.99,axis=0).tolist()}
        if key == "observation.state":
            stats[key]["min"][9:] = [0.]*(array.shape[1]-9)
            stats[key]["max"][9:] = [1.]*(array.shape[1]-9)
        else:
            stats[key]["min"][7:10] = [0.]*3
            stats[key]["max"][7:10] = [1.]*3
    if training_root:
        # The writer's held-out statistics must never fit a normalization used by a policy.
        (root/"meta/stats.json").write_bytes((training_root/agent/"meta/stats.json").read_bytes())
    else:
        (root/"meta/stats.json").write_text(json.dumps(stats,indent=2))
    # Open the written files through the official reader, including RGB decode.
    reader = LeRobotDataset(repo_id,root=root,video_backend="pyav")
    for episode in reader.meta.episodes.values():
        offset = int(reader.episode_data_index["from"][episode["episode_index"]])
        for frame_index in (offset,offset+episode["length"]-1):
            sample = reader[frame_index]
            if (tuple(sample["observation.state"].shape) != (STATE_DIM,)
                    or tuple(sample["action"].shape) != (TRAINING_ACTION_DIM,)):
                raise ValueError("Official LeRobot reader found invalid numeric dimensions")
            if any(tuple(sample[f"observation.images.{c}"].shape) != (3,224,224) for c in CAMERAS):
                raise ValueError("Official LeRobot reader found invalid RGB dimensions")
    return {"agent":agent,"official_lerobot_read":True,"frames":len(reader)}


if __name__ == "__main__":
    main()
