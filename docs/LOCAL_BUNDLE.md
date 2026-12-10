# 서버의 독립 실행 보관본

이 서버에서는 `/home/delee/multiagent_vla` 안에 공개 배포 코드, 보존 데이터셋·체크포인트, 기존 migration 아카이브와 실행 환경을 함께 보관합니다. 독립 실행용 코드·환경을 복제했고, 기존 IsaacLab 전체와 이전 모델 저장소·원래 실행 환경도 내부로 옮겼습니다. 기존 위치에는 호환용 심볼릭 링크만 남아 있습니다.

```bash
cd /home/delee/multiagent_vla
./standalone doctor --runtime
./standalone run --task FlipBoxes --dry-run -- --headless --max_steps 20
./standalone exec .support/envs/isaaclab/bin/python tools/check_local_bundle.py
```

`standalone`은 내부 환경 설정을 적용합니다. 기존 `.bashrc`, 외부 conda 활성화 또는 예전 workspace 경로 대신 이 진입점을 사용하세요. 임의 명령은 `./standalone exec <command> ...`로 실행할 수 있습니다. GR00T용 Python은 `.support/envs/groot/bin/python`, OpenPI용 Python은 `.support/envs/pi05/bin/python`입니다. 각 task의 원래 학습·추론 옵션은 그대로 전달해야 합니다.

| 위치 | 용도 |
| --- | --- |
| `source/`, `scripts/`, `mavla/` | 공개 method, task, 수집·학습·평가 코드 |
| `datasets/`, `checkpoints/` | 보존한 학습 자료와 최신/논문 체크포인트 |
| `.support/archives/migration/` | 기존 migration 전체, 논문 평가 원본과 과거 실험 |
| `.support/archives/isaaclab_worktree/` | 기존 IsaacLab의 Git 변경 내역 |
| `.support/archives/previous_locations/isaaclab_vla_remaining/` | 기존 VLA 폴더 전체, StackCube 코드·데이터·체크포인트 포함 |
| `.support/archives/previous_locations/IsaacLab/` | 그 밖의 기존 IsaacLab 전체, Wrench·렌더링 결과 등도 보존 |
| `.support/archives/previous_locations/`의 나머지 폴더 | 이전 GR00T·OpenPI·Qwen·LeRobot 저장소와 원래 Python 환경 |
| `.support/archives/environment_differences/` | 실행용 복제본과 다른 원래 환경 파일·사용자 Kit 데이터; 동일한 환경 파일은 현재 환경으로 연결 |
| `.support/software/` | IsaacLab, Isaac-GR00T, OpenPI, Qwen, LeRobot 코드 |
| `.support/envs/`, `.support/python/` | 독립 복제하고 경로를 고친 실행 환경 |
| `.support/caches/` | GR00T·OpenPI 기반 모델, tokenizer와 내부 실행 캐시 |
| `.support/consolidation/` | 이관 목록, 검증 결과, 장면 실행 로그 |
| `.runtime/artifacts/` | 원본을 수정하지 않는 실행용 메타데이터 뷰 |

**`.support/`는 영구 보관 영역입니다. 삭제하면 실행 환경과 과거 실험이 사라집니다.** GitHub에는 올라가지 않도록 `.gitignore`에 제외했습니다. 공개 저장소를 받은 다른 사용자는 `INSTALLATION.md`에 따라 환경을 설치합니다. `.runtime/`은 재생성 가능한 영역입니다.

기존 `/home/delee/multiagent_vla_migration`은 실제 폴더를 내부로 옮긴 뒤 남긴 호환용 심볼릭 링크입니다. 기존 IsaacLab 및 프로젝트 service의 546개 링크도 내부 보관본으로 직접 연결했습니다. 원본 아카이브의 파일 내용은 수정하지 않았으며 이동 전후 88,452개 항목의 inode·크기 등을 대조했습니다. 과거부터 대상이 없었던 29개 링크는 이관 보고서에 따로 기록했습니다. 현재 보존한 체크포인트·데이터의 실행 경로와는 별개입니다.

## 삭제 범위

기존 IsaacLab·Isaac-GR00T·OpenPI·Qwen2.5-VL·LeRobot과 원래 Isaac/GR00T 환경의 실제 파일은 모두 내부 보관 영역으로 옮겼습니다. StackCube처럼 논문 다섯 task에 포함되지 않는 기존 자료도 버리지 않고 함께 보존했습니다. 위치별 이동 목록과 파일 대조 결과는 `.support/consolidation/remaining_locations_relocation.json`에 있습니다.

기존 경로를 정리할 때는 **심볼릭 링크 자체만 제거하세요.** 링크를 따라 들어가 하위 파일을 삭제하면 내부 보관본이 삭제됩니다. 특히 `rm -rf 기존경로/*`처럼 하위 내용을 지우는 명령은 사용하지 마세요. `.support/` 전체를 포함한 통합 폴더는 보존해야 합니다.

계정의 그 밖의 연구 폴더, `.ssh`, 인증 정보, 드라이버와 운영체제는 이 VLA 프로젝트 정리의 대상에 포함하지 않았습니다. 해당 자료의 삭제 허용 여부를 이 문서에서 보장하지 않습니다.

기존 아카이브 전체가 내부에 있으므로 그 안의 오래된 문서·로그도 비공개 보존됩니다. 공개 배포 파일 목록과 대용량 artifact 목록은 각각 `release_manifest.json`, `artifact_manifest.json`에서 관리합니다. 학습 재개의 optimizer 보존 여부는 `artifact_catalog.json`의 `resume` 항목을 확인하세요. 이미 없던 optimizer를 새로 만들어 복원했다고 주장하지 않습니다.

이 서버의 복제 환경은 현재 절대 경로에 맞춰 이관했습니다. 이 폴더를 다른 경로·서버로 통째로 복사할 때는 실행 환경의 경로를 다시 이관하거나 환경을 재설치해야 합니다. Linux·GPU 드라이버·시스템 라이브러리는 계속 필요합니다.

검증 결과는 `.support/consolidation/`에 있습니다. 소스·경로·모델 processor 로딩과 짧은 장면 실행은 전체 학습 재개나 논문 성공률 재현 검증을 대신하지 않습니다.

## 용량을 줄인 보관 방식

SHA-256이 같은 대용량 데이터·체크포인트는 읽기 전용 하드링크로 디스크 블록을 공유합니다. 파일 경로와 내용은 유지되며, 독립적인 백업 사본은 아닙니다. **보존된 체크포인트를 직접 덮어쓰지 말고 학습 재개 결과는 새 출력 폴더에 저장하세요.** 하드링크 중 한 경로를 제거해도 나머지 경로가 있으면 데이터는 남습니다. 모두 제거하면 실제 공간이 회수됩니다.

큰 0 값 구간은 희소 파일로 바꿨습니다. 파일 크기·SHA-256·텐서·optimizer 값은 그대로입니다. `du`는 실제 할당 공간을, `du --apparent-size`는 논리적인 파일 크기를 표시합니다. 하드링크는 한 번의 `du` 실행에서 처음 만난 경로에 용량이 집계되므로 폴더별 숫자를 따로 측정해 더하면 중복 계산할 수 있습니다.

이전 Python 환경은 현재 환경과 파일 내용을 대조했습니다. 동일한 복제본은 제거하고 현재 환경을 가리키도록 연결했으며, 다른 파일과 사용자 Kit 데이터는 `environment_differences/`에 보존했습니다. 검사 전용 IsaacLab·빌드 복사본, 생성된 bytecode와 대용량 syscall trace는 제거했습니다. 실행용 `.runtime/artifacts/` 메타데이터 뷰는 유지합니다.

업로드용 `artifact_parts/`와 해당 Git LFS 캐시는 로컬 실행에 필요하지 않아 정리했습니다. **GitHub에 전체 데이터·모델을 올리기 전에는** 다음 명령으로 정확히 재생성하세요. 이 명령 자체는 업로드하지 않습니다.

```bash
bash scripts/prepare_github_artifacts.sh
python tools/manage_artifacts.py check-transport
```

배포 후 다시 공간을 줄이려면 `python tools/manage_artifacts.py compact-lfs --apply`를 사용합니다. 원본을 해시로 검증한 뒤 재생성 가능한 전송 복사본만 제거합니다. 최종 정리 결과와 전후 용량은 `.support/consolidation/storage_optimization/`에 보관합니다.
