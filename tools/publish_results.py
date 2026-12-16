import argparse
import hashlib
import json
from pathlib import Path

PROJECT = next((root for root in Path(__file__).resolve().parents if (root/"pyproject.toml").exists()), None)
if PROJECT is None:
    raise SystemExit("Run this tool from inside the nooa-guarded-replay checkout")
MANIFEST = PROJECT/"results/PUBLISHED_FILES.json"
GITIGNORE = PROJECT/".gitignore"
EXCLUDED_SUFFIXES = (".sqlite", ".sqlite-wal", ".sqlite-shm", ".log")


def main(runs):
    manifest = json.loads(MANIFEST.read_text())
    files = manifest["files"]
    added = []
    for run in runs:
        run = run.resolve()
        if PROJECT/"results" not in run.parents or not run.is_dir():
            raise SystemExit(f"Not a run directory under results/: {run}")
        for path in sorted(p for p in run.rglob("*") if p.is_file()):
            if path.name.endswith(EXCLUDED_SUFFIXES) or path.name == ".DS_Store":
                continue
            name = path.relative_to(PROJECT).as_posix()
            data = path.read_bytes()
            record = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            if name not in files:
                added.append(name)
            files[name] = record
    manifest["files"] = dict(sorted(files.items()))
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    allowed = set(GITIGNORE.read_text().splitlines())
    new_lines = [f"!/{name}" for name in sorted(added) if f"!/{name}" not in allowed]
    if new_lines:
        text = GITIGNORE.read_text()
        GITIGNORE.write_text(text + ("" if text.endswith("\n") else "\n") + "\n".join(new_lines) + "\n")
    print(f"{len(added)} files added to {MANIFEST.relative_to(PROJECT)}; {len(new_lines)} allow-list lines added")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    main(parser.parse_args().runs)
