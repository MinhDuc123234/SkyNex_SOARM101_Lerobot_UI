"""Long dataset operations for the SkyNex dataset manager, run in their own process so they can be stopped.

    python dataset_jobs.py merge  OUT_REPO OUT_ROOT SRC_REPO SRC_ROOT [SRC_REPO SRC_ROOT ...]
    python dataset_jobs.py delete SRC_REPO SRC_ROOT OUT_REPO OUT_ROOT EPISODES(comma separated)
    python dataset_jobs.py upload REPO ROOT PRIVATE(0/1) VERSION_TAG

Lines starting with 'MSG ' are shown to the user; everything else is kept as log.
"""
import sys
from pathlib import Path

UPLOAD_IGNORE = ['.cache/**', 'images/**', '*.tmp', '*.lock']


def say(text):
    print('MSG ' + text, flush=True)


def load(repo, root):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    return LeRobotDataset(repo, root=root)


def merge(out_repo, out_root, pairs):
    from lerobot.datasets.dataset_tools import merge_datasets
    sources = []
    for i, (repo, root) in enumerate(pairs, 1):
        say(f'Đang đọc dataset {i}/{len(pairs)}: {repo}')
        sources.append(load(repo, root))
    say(f'Đang gộp {len(sources)} dataset → {out_repo} (chép dữ liệu và video)…')
    merged = merge_datasets(sources, output_repo_id=out_repo, output_dir=out_root)
    say(f'Đã gộp xong: {merged.meta.total_episodes} episode, {merged.meta.total_frames} frame')


def delete(src_repo, src_root, out_repo, out_root, episodes):
    from lerobot.datasets.dataset_tools import delete_episodes
    say(f'Đang đọc {src_repo}…')
    source = load(src_repo, src_root)
    say(f'Đang tạo bản sao không có {len(episodes)} episode (có thể phải mã hoá lại video)…')
    cleaned = delete_episodes(source, episode_indices=episodes, output_dir=out_root, repo_id=out_repo)
    say(f'Đã tạo {out_repo}: còn {cleaned.meta.total_episodes} episode')


def upload(repo, root, private, version):
    from huggingface_hub import HfApi
    api = HfApi()
    say('Đang chuẩn bị repo trên Hugging Face…')
    api.create_repo(repo, repo_type='dataset', private=private, exist_ok=True)
    say('Đang upload (có thể dừng và tiếp tục sau)…')
    api.upload_large_folder(repo_id=repo, folder_path=root, repo_type='dataset', private=private,
                            ignore_patterns=UPLOAD_IGNORE, print_report=True, print_report_every=15)
    if version:
        say(f'Đang gắn tag {version}…')
        refs = api.list_repo_refs(repo, repo_type='dataset')
        if any(tag.name == version for tag in refs.tags):
            api.delete_tag(repo, tag=version, repo_type='dataset')  # LeRobot loads this tag: point it at the new data
        api.create_tag(repo, tag=version, repo_type='dataset')
    say('Upload xong')


def main(argv):
    kind = argv[1]
    if kind == 'merge':
        rest = argv[4:]
        merge(argv[2], argv[3], list(zip(rest[0::2], rest[1::2])))
    elif kind == 'delete':
        delete(argv[2], argv[3], argv[4], argv[5], [int(x) for x in argv[6].split(',') if x])
    elif kind == 'upload':
        upload(argv[2], argv[3], argv[4] == '1', argv[5] if len(argv) > 5 else '')
    else:
        raise SystemExit(f'unknown job {kind}')


if __name__ == '__main__':
    main(sys.argv)
