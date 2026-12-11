import os
import re
import sys
import time
from pathlib import Path

from gwlandscape_python import GWLandscape

AUTHOR_SEARCH = "Boesky"
OUTPUT_ROOT = Path("./COMPAS_data")

def safe_name(dataset) -> str:
    """Turn a Dataset's model string into a filesystem-safe folder name."""
    model_str = str(getattr(dataset, "model", dataset))
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", model_str).strip("_")
    return cleaned or "dataset"


def already_downloaded(dataset, root: Path) -> bool:
    """Best-effort check: does every file in this dataset already exist
    locally with the correct size? If so, skip re-downloading it."""
    if not root.exists():
        return False
    try:
        files = dataset.get_data_file_list()
    except Exception as e:
        print(f"  [warn] could not list files for {dataset}: {e}")
        return False

    for f in files:
        local_path = root / f.path
        if not local_path.exists():
            return False
        if local_path.stat().st_size != f.file_size:
            return False
    return True


def main():
    token = "6799b3d8-19da-4a2a-a891-1c05563ad3d7"
    if not token:
        print(
            "ERROR: set the GWLANDSCAPE_TOKEN environment variable first, e.g.\n"
            "  export GWLANDSCAPE_TOKEN='your_token_here'"
        )
        sys.exit(1)

    gwl = GWLandscape(token=token)

    print("Fetching publication...")
    pubs = gwl.get_publications(author=AUTHOR_SEARCH)
    if not pubs:
        print(f"No publications found for author search '{AUTHOR_SEARCH}'")
        sys.exit(1)
    pub = pubs[0]
    print(f"Found: {pub}")

    print("Fetching dataset list...")
    datasets = gwl.get_datasets(publication=pub)
    print(f"Found {len(datasets)} datasets\n")

    # Size check pass first, so we know the full scope before downloading anything
    print("Checking sizes before downloading...")
    total_bytes = 0
    sizes = []  # list of (dataset, size) tuples, since Dataset isn't hashable
    for d in datasets:
        files = d.get_data_file_list()
        size = files.get_total_bytes()
        sizes.append((d, size))
        total_bytes += size
        print(f"  {d} -> {size / 1e9:.2f} GB")
    print(f"\nTOTAL: {total_bytes / 1e9:.2f} GB across {len(datasets)} datasets\n")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    WANTED = ["alpha = 2.0, beta = 0.5", ]

    selected = [d for d in datasets if any(w in str(d.model) for w in WANTED)]
    print(f"Downloading {len(selected)} of {len(datasets)} datasets: {[str(d.model) for d in selected]}")

    # Download pass
    for i, d in enumerate(selected, 1):
        root = OUTPUT_ROOT / safe_name(d)
        print(f"[{i}/{len(datasets)}] {d}")

        if already_downloaded(d, root):
            print(f"  Already downloaded, skipping: {root}")
            continue

        root.mkdir(parents=True, exist_ok=True)
        start = time.time()
        try:
            d.save_data_files(root_path=str(root))
        except Exception as e:
            print(f"  [ERROR] failed to download {d}: {e}")
            print("  Continuing with next dataset...")
            continue
        elapsed = time.time() - start
        print(f"  Done in {elapsed / 60:.1f} min -> {root}")

    print("\nAll datasets processed.")


if __name__ == "__main__":
    main()