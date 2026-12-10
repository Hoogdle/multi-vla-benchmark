"""LeRobot v3 데이터셋을 GR00T N1.5 공식 loader용 v2 구조로 재포장한다.

이 스크립트는 새로운 시연을 만들거나 기존 state/action을 보간하지 않는다.
task 폴더의 수집기가 만든 parquet row와 RGB frame을 그대로 episode별 파일로
나누고, GR00T N1.5가 요구하는 ``modality.json``과 language annotation column만
추가한다.

왜 필요한가
-----------
서버의 LeRobot 0.4.4는 한 chunk 파일에 여러 episode를 넣는 v3 구조를 쓴다.
반면 NVIDIA Isaac-GR00T ``n1.5-release``의 ``LeRobotSingleDataset``은
episode별 parquet/video와 ``meta/modality.json``이 있는 v2 구조를 읽는다.
두 형식은 담고 있는 trajectory가 같아도 디스크 배치와 metadata가 다르므로,
공식 TrainRunner를 쓰려면 이 명시적인 무손실 재포장 단계가 필요하다.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


MAX_DATASET_EPISODES = 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="수집된 LeRobot v3 root")
    parser.add_argument("--output", type=Path, required=True, help="새 GR00T v2 root")
    modality_source = parser.add_mutually_exclusive_group(required=True)
    modality_source.add_argument(
        "--modality",
        type=Path,
        help="기존 task의 GR00T v2 modality.json 원본",
    )
    modality_source.add_argument(
        "--modality_factory",
        help=(
            "modality dict를 반환하는 Python callable(module:function). "
            "새 task는 JSON 수동 편집 대신 이 방식을 권장합니다."
        ),
    )
    language_source = parser.add_mutually_exclusive_group(required=True)
    language_source.add_argument(
        "--task",
        help="모든 frame에 연결할 task 언어 명령. 공통 변환기는 task 문장을 추측하지 않습니다.",
    )
    language_source.add_argument(
        "--tasks_from_source",
        action="store_true",
        help=(
            "LeRobot v3 meta/tasks.parquet와 frame task_index를 그대로 보존한다. "
            "episode별 VLM/oracle language가 다를 때 사용한다."
        ),
    )
    return parser.parse_args()


def load_modality(args: argparse.Namespace) -> tuple[dict, str]:
    """JSON 파일 또는 task Python contract에서 modality schema를 읽는다."""

    if args.modality is not None:
        path = args.modality.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Task modality JSON not found: {path}")
        return json.loads(path.read_text()), str(path)

    module_name, separator, callable_name = args.modality_factory.partition(":")
    if not separator or not module_name or not callable_name:
        raise ValueError("--modality_factory must use module:function syntax")
    factory = getattr(importlib.import_module(module_name), callable_name)
    modality = factory()
    if not isinstance(modality, dict):
        raise TypeError(
            f"Modality factory {args.modality_factory} returned {type(modality)}, expected dict"
        )
    return modality, args.modality_factory


def write_json(path: Path, value: object) -> None:
    """사람이 읽을 수 있는 JSON을 마지막 newline과 함께 기록한다."""

    path.write_text(json.dumps(value, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """GR00T v2 metadata가 요구하는 JSON Lines 파일을 기록한다."""

    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def source_tasks(source: Path) -> dict[int, str]:
    """LeRobot v3 tasks.parquet의 index->language mapping을 읽는다."""

    path = source / "meta" / "tasks.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Source task metadata not found: {path}")
    table = pq.read_table(path)
    if "task_index" not in table.column_names or "__index_level_0__" not in table.column_names:
        raise RuntimeError(f"Unexpected LeRobot v3 tasks schema: {table.schema}")
    indices = [int(value) for value in table["task_index"].to_pylist()]
    texts = [str(value) for value in table["__index_level_0__"].to_pylist()]
    mapping = dict(zip(indices, texts, strict=True))
    if len(mapping) != len(indices) or set(mapping) != set(range(len(mapping))):
        raise RuntimeError(f"Task indices must be unique contiguous 0..N-1, got {indices}")
    if any(not text.strip() for text in mapping.values()):
        raise RuntimeError("Source tasks contain an empty language string")
    return mapping


def episode_tables(
    source: Path,
    total_episodes: int,
    *,
    preserve_task_indices: bool,
) -> tuple[list[pa.Table], list[int], list[list[int]]]:
    """v3의 통합 parquet를 episode 순서대로 나누고 language index를 추가한다.

    반환되는 모든 low-dimensional 값은 source Arrow column을 그대로 slice한다.
    ``annotation.human.action.task_description``만 공식 GR00T language loader가
    요구해서 ``task_index``와 같은 int64 값으로 새로 붙인다.
    """

    parquet_paths = sorted((source / "data").glob("**/*.parquet"))
    if not parquet_paths:
        raise FileNotFoundError(f"No parquet files below {source / 'data'}")
    merged = pa.concat_tables([pq.read_table(path) for path in parquet_paths])
    if "episode_index" not in merged.column_names or "task_index" not in merged.column_names:
        raise RuntimeError("Source parquet is missing episode_index or task_index")

    tables: list[pa.Table] = []
    lengths: list[int] = []
    episode_task_indices: list[list[int]] = []
    for episode_index in range(total_episodes):
        mask = pc.equal(merged["episode_index"], pa.scalar(episode_index, pa.int64()))
        table = merged.filter(mask)
        if table.num_rows == 0:
            raise RuntimeError(f"Episode {episode_index} has no rows")

        # frame_index와 timestamp가 episode 안에서 단조 증가해야 video frame과
        # parquet action의 시간축을 안전하게 같은 범위로 자를 수 있다.
        frame_indices = table["frame_index"].to_pylist()
        if frame_indices != list(range(table.num_rows)):
            raise RuntimeError(
                f"Episode {episode_index} frame_index is not 0..{table.num_rows - 1}"
            )
        source_task_indices = [int(value) for value in table["task_index"].to_pylist()]
        output_task_indices = source_task_indices if preserve_task_indices else [0] * table.num_rows
        annotation = pa.array(output_task_indices, type=pa.int64())
        table = table.append_column("annotation.human.action.task_description", annotation)
        tables.append(table)
        lengths.append(table.num_rows)
        # episodes.jsonl에는 해당 episode에서 실제 사용된 task들을 첫 등장 순서로
        # 한 번씩 기록한다. frame별 annotation은 위 Arrow column에 그대로 보존된다.
        episode_task_indices.append(list(dict.fromkeys(output_task_indices)))
    return tables, lengths, episode_task_indices


def encode_episode_videos(
    source_videos: list[Path],
    output_pattern: Path,
    lengths: list[int],
    fps: int,
    width: int,
    height: int,
) -> None:
    """순서대로 이어지는 v3 MP4들을 decode해 episode별 H.264 MP4로 나눈다.

    ``-ss`` 기반 시간 자르기는 keyframe 위치 때문에 첫/마지막 frame이 어긋날 수
    있다. 여기서는 decode된 frame 개수를 authoritative하게 세고 episode 경계에서
    encoder를 닫아 각 출력의 frame 수가 parquet length와 정확히 같게 만든다.
    LeRobot v3는 dataset이 커지면 한 modality를 ``file-000.mp4``,
    ``file-001.mp4``처럼 여러 파일로 자동 분할하므로 모든 파일을 이름순으로
    이어 읽어야 한다.
    """

    output_pattern.parent.mkdir(parents=True, exist_ok=True)
    expected_total = sum(lengths)
    episode_index = -1
    local_frame_index = 0
    decoded_frames = 0
    output_container = None
    output_stream = None

    def open_episode(index: int):
        path = Path(str(output_pattern).format(episode_index=index))
        container = av.open(str(path), mode="w")
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "medium"}
        return container, stream

    def close_episode(container, stream) -> None:
        if container is None or stream is None:
            return
        for packet in stream.encode():
            container.mux(packet)
        container.close()

    try:
        for source_video in source_videos:
            with av.open(str(source_video), mode="r") as input_container:
                for frame in input_container.decode(video=0):
                    if episode_index < 0 or local_frame_index == lengths[episode_index]:
                        close_episode(output_container, output_stream)
                        episode_index += 1
                        if episode_index >= len(lengths):
                            raise RuntimeError(
                                "Videos have more than the expected "
                                f"{expected_total} frames: {source_videos}"
                            )
                        output_container, output_stream = open_episode(episode_index)
                        local_frame_index = 0

                    # Decoder의 원본 PTS는 v3 file/chunk의 시간이다. episode별 MP4는
                    # 0초부터 시작해야 하므로 local frame number로 PTS를 다시 지정한다.
                    encoded_frame = frame.reformat(width=width, height=height, format="yuv420p")
                    encoded_frame.pts = local_frame_index
                    encoded_frame.time_base = Fraction(1, fps)
                    for packet in output_stream.encode(encoded_frame):
                        output_container.mux(packet)
                    local_frame_index += 1
                    decoded_frames += 1
    finally:
        close_episode(output_container, output_stream)

    if decoded_frames != expected_total:
        raise RuntimeError(
            f"Decoded {decoded_frames} frames but parquet contains {expected_total}: "
            f"{source_videos}"
        )
    if episode_index != len(lengths) - 1 or local_frame_index != lengths[-1]:
        raise RuntimeError("The last video episode did not end at the expected boundary")

    # Encoder가 실제로 각 파일에 원하는 frame 수를 썼는지 다시 decode해 확인한다.
    for index, expected_length in enumerate(lengths):
        path = Path(str(output_pattern).format(episode_index=index))
        with av.open(str(path), mode="r") as container:
            actual_length = sum(1 for _ in container.decode(video=0))
        if actual_length != expected_length:
            raise RuntimeError(
                f"{path} has {actual_length} frames; expected {expected_length}"
            )


def build_info(
    source_info: dict,
    modality: dict,
    total_episodes: int,
    total_frames: int,
    total_tasks: int,
    fps: int,
) -> dict:
    """N1.5 loader가 이해하는 v2 ``info.json``을 만든다."""

    keep_keys = ("observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index")
    features = {key: source_info["features"][key] for key in keep_keys}
    for video_spec in modality["video"].values():
        source_key = video_spec["original_key"]
        source_feature = source_info["features"][source_key]
        features[source_key] = {
            "dtype": "video",
            "shape": source_feature["shape"],
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.fps": float(fps),
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }
    features["annotation.human.action.task_description"] = {
        "dtype": "int64",
        "shape": [1],
    }
    return {
        "codebase_version": "v2.0",
        "robot_type": source_info["robot_type"],
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": total_tasks,
        "total_videos": len(modality["video"]),
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": float(fps),
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        ),
        "features": features,
    }


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    info_path = source / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Source info.json not found: {info_path}")
    source_info = json.loads(info_path.read_text())
    modality, modality_source = load_modality(args)
    required_modality_groups = {"state", "action", "video", "annotation"}
    if set(modality) != required_modality_groups:
        raise RuntimeError(
            f"Modality groups must be {sorted(required_modality_groups)}, got {sorted(modality)}"
        )
    total_episodes = int(source_info["total_episodes"])
    total_frames = int(source_info["total_frames"])
    fps = int(source_info["fps"])
    if total_episodes > MAX_DATASET_EPISODES:
        raise RuntimeError(
            f"Dataset has {total_episodes} episodes; hard maximum is {MAX_DATASET_EPISODES}"
        )
    if total_episodes <= 0:
        raise RuntimeError("Dataset must contain at least one episode")
    if args.tasks_from_source:
        tasks = source_tasks(source)
    else:
        tasks = {0: str(args.task)}

    # output과 같은 filesystem에 임시 폴더를 만든 뒤 모든 검증이 끝난 경우에만
    # rename한다. 중간 실패가 최종 경로에 반쪽짜리 dataset을 남기지 않게 한다.
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(prefix=output.name + ".tmp.", dir=output.parent))
    try:
        (temp_root / "meta").mkdir()
        (temp_root / "data" / "chunk-000").mkdir(parents=True)
        tables, lengths, episode_task_indices = episode_tables(
            source,
            total_episodes,
            preserve_task_indices=args.tasks_from_source,
        )
        if sum(lengths) != total_frames:
            raise RuntimeError(f"Episode rows sum to {sum(lengths)}, info.json says {total_frames}")
        unknown_task_indices = {
            task_index
            for episode_tasks in episode_task_indices
            for task_index in episode_tasks
        } - set(tasks)
        if unknown_task_indices:
            raise RuntimeError(
                f"Frame data references task indices absent from tasks metadata: "
                f"{sorted(unknown_task_indices)}"
            )

        for episode_index, table in enumerate(tables):
            pq.write_table(
                table,
                temp_root / "data" / "chunk-000" / f"episode_{episode_index:06d}.parquet",
            )

        write_json(
            temp_root / "meta" / "info.json",
            build_info(
                source_info,
                modality,
                total_episodes,
                total_frames,
                len(tasks),
                fps,
            ),
        )
        write_jsonl(
            temp_root / "meta" / "tasks.jsonl",
            [
                {"task_index": task_index, "task": tasks[task_index]}
                for task_index in sorted(tasks)
            ],
        )
        write_jsonl(
            temp_root / "meta" / "episodes.jsonl",
            [
                {
                    "episode_index": index,
                    "tasks": [tasks[task_index] for task_index in episode_task_indices[index]],
                    "length": length,
                }
                for index, length in enumerate(lengths)
            ],
        )
        write_json(temp_root / "meta" / "modality.json", modality)

        # 공식 loader는 state/action의 여섯 vector 통계만 사용한다. LeRobot v3는
        # 여기에 shape=(1,)인 ``count``도 넣지만 N1.5 loader는 각 vector 통계와 같은
        # 차원이라고 가정해 modality slice를 적용한다. 따라서 수치 vector 여섯 개만
        # 명시적으로 복사하며 값 자체는 원본 전체 frame 통계와 동일하다.
        source_stats = json.loads((source / "meta" / "stats.json").read_text())
        statistic_names = ("mean", "std", "min", "max", "q01", "q99")
        write_json(
            temp_root / "meta" / "stats.json",
            {
                key: {name: source_stats[key][name] for name in statistic_names}
                for key in ("observation.state", "action")
            },
        )

        for video_spec in modality["video"].values():
            source_key = video_spec["original_key"]
            feature_shape = source_info["features"][source_key]["shape"]
            height, width = int(feature_shape[0]), int(feature_shape[1])
            source_videos = sorted((source / "videos" / source_key).glob("**/*.mp4"))
            if not source_videos:
                raise FileNotFoundError(
                    f"Source videos not found below: {source / 'videos' / source_key}"
                )
            encode_episode_videos(
                source_videos,
                temp_root
                / "videos"
                / "chunk-000"
                / source_key
                / "episode_{episode_index:06d}.mp4",
                lengths,
                fps,
                width,
                height,
            )

        temp_root.rename(output)
    except Exception:
        shutil.rmtree(temp_root, ignore_errors=True)
        raise

    print(
        json.dumps(
            {
                "status": "ok",
                "source": str(source),
                "output": str(output),
                "episodes": total_episodes,
                "frames": total_frames,
                "language_source": (
                    "source meta/tasks.parquet" if args.tasks_from_source else "fixed --task"
                ),
                "tasks": tasks,
                "modality_source": modality_source,
                "schema": "GR00T LeRobot v2",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
