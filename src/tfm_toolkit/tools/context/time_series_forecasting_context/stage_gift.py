"""Stage exact GIFT-Eval Arrow inputs for selected benchmark configurations."""

import argparse
from pathlib import Path

from .gift_eval import DATA_REVISION, dataset_path, manifest


def source_paths(configurations):
    """Deduplicate the source datasets shared by the short, medium and long tracks."""
    return sorted({dataset_path(name)[0] for name in configurations})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gift-repo", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, help="Worker-accessible download directory")
    parser.add_argument("--configuration", action="append", help="Repeat for a pilot or shard")
    parser.add_argument("--workers", type=int, default=2, help="Maximum concurrent downloads")
    parser.add_argument("--list", action="store_true", help="Print source directories without downloading")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.list and args.data_root is None:
        parser.error("--data-root is required to stage inputs")
    names = manifest(args.gift_repo)
    selected = args.configuration or names
    if not set(selected).issubset(names):
        parser.error("Select configurations from the official GIFT-Eval manifest")
    paths = source_paths(selected)
    if args.list:
        print("\n".join(paths))
        return

    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(
        repo_id="Salesforce/GiftEval",
        repo_type="dataset",
        revision=DATA_REVISION,
        local_dir=args.data_root,
        allow_patterns=[f"{path}/*" for path in paths],
        max_workers=args.workers,
    ))
    for path in paths:
        if not (root / path / "dataset_info.json").is_file() or not (root / path / "state.json").is_file():
            raise RuntimeError(f"The pinned snapshot does not contain a complete Arrow dataset at {path}")
    print(root.resolve())


if __name__ == "__main__":
    main()
