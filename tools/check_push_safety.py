import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess


PATTERNS = {
    "NVIDIA API key": re.compile(rb"nvapi-[A-Za-z0-9_-]{20,}"),
    "OpenAI-style API key": re.compile(rb"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}"),
    "GitHub token": re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,})"),
    "AWS access key": re.compile(rb"(?:AKIA|ASIA)[A-Z0-9]{16}"),
    "private key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "credential in URL": re.compile(rb"https?://[^\s/@:]+:[^\s/@]+@"),
}
CREDENTIAL_NAME = rb"[A-Za-z0-9_]*(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|secret[_-]?key|password)"
ASSIGNMENT = re.compile(
    rb'''(?i)["']?''' + CREDENTIAL_NAME + rb'''["']?\s*[:=]\s*["']([^"'\r\n]{8,})["']'''
)
UNQUOTED_ASSIGNMENT = re.compile(
    rb"(?im)^[ \t]*(?:export[ \t]+)?" + CREDENTIAL_NAME + rb"[ \t]*[:=][ \t]*([^\s\"'#()\[\]{}]{8,})[ \t]*$"
)
PLACEHOLDERS = {b"offline-not-a-real-key", b"your-api-key", b"your_api_key", b"changeme", b"replace-me", b"placeholder"}
PRIVATE_NAMES = {"secrets.yaml", "secrets.yml", "secrets.json", "credentials.json", "credentials.yaml", "credentials.yml",
                 "llm_config.yaml", "llm_config.yml", ".envrc", ".netrc", ".git-credentials", ".npmrc", "auth.json"}
LOCAL_DIRS = {".venv", "venv", "__pycache__", "results", "work", "outputs", ".pytest_cache", ".mypy_cache",
              ".cache", "traces", ".ruff_cache", ".tox", ".nox", ".ipynb_checkpoints", ".nooa", ".aws", ".ssh"}


def blocked_path(path, reviewed_results=()):
    parts = PurePosixPath(path).parts
    name = parts[-1].lower()
    reviewed = path in reviewed_results
    if any(part in LOCAL_DIRS and not (reviewed and part in {"results", "traces"}) for part in parts[:-1]):
        return True
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return True
    if name.endswith(".nooa.jsonl") and reviewed:
        return False
    return (name in PRIVATE_NAMES or name == ".ds_store"
            or name.startswith(("id_rsa", "id_ed25519", "service-account"))
            or name.endswith((".pem", ".key", ".p12", ".pfx", ".sqlite", ".sqlite3", ".db", ".log", ".pyc", ".swp", ".swo", ".nooa.jsonl", ".zip", ".tar", ".gz", ".tgz", ".7z"))
            or ".sqlite-" in name or ".sqlite3-" in name)


def findings(data, known_values=()):
    labels = {label for label, pattern in PATTERNS.items() if pattern.search(data)}
    for match in (*ASSIGNMENT.finditer(data), *UNQUOTED_ASSIGNMENT.finditer(data)):
        value = match.group(1)
        if value.lower() not in PLACEHOLDERS and not value.startswith((b"YOUR_", b"${", b"$")):
            labels.add("hardcoded credential assignment")
    if any(value and value in data for value in known_values):
        labels.add("exact environment credential match")
    return sorted(labels)


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def scan(root, staged=False):
    manifest_name = "results/PUBLISHED_FILES.json"
    manifest = None
    try:
        raw = git(root, "show", ":" + manifest_name) if staged else (root/manifest_name).read_bytes()
        manifest = json.loads(raw)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    except (ValueError, TypeError):
        return [], [(manifest_name, ["invalid publication manifest"])]
    reviewed = {}
    if manifest is not None:
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), dict):
            return [], [(manifest_name, ["invalid publication manifest"])]
        for name, record in manifest["files"].items():
            if (not name.startswith("results/") or ".." in PurePosixPath(name).parts
                    or not isinstance(record, dict) or not isinstance(record.get("sha256"), str)):
                return [], [(manifest_name, ["invalid publication entry"])]
            reviewed[name] = record
        reviewed[manifest_name] = None
    if staged:
        names = git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMRT", "-z").split(b"\0")
    else:
        names = git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z").split(b"\0")
    names = sorted({os.fsdecode(name) for name in names if name})
    values = [value.encode() for key, value in os.environ.items()
              if any(marker in key.upper() for marker in ("API_KEY", "ACCESS_TOKEN", "AUTH_TOKEN")) and len(value) > 15]
    problems = []
    for name in names:
        if blocked_path(name, reviewed):
            problems.append((name, ["local artifact or credential filename"]))
            continue
        if staged:
            data = git(root, "show", ":" + name)
        else:
            path = root / name
            if path.is_symlink():
                problems.append((name, ["symlink requires manual review"]))
                continue
            if not path.is_file():
                continue
            data = path.read_bytes()
        labels = findings(data, values)
        if name in reviewed and reviewed[name] is not None and hashlib.sha256(data).hexdigest() != reviewed[name]["sha256"]:
            labels.append("published result differs from reviewed manifest")
        if labels:
            problems.append((name, labels))
    return names, problems


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--staged", action="store_true")
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    names, problems = scan(root, staged=args.staged)
    if problems:
        print("Push-safety check failed. Credential values are withheld:")
        for name, labels in problems:
            print(f"  {name}: {', '.join(labels)}")
        print("Remove sensitive/local files from staging and review the flagged content.")
        return 1
    print(f"Push-safety check passed: {len(names)} {'staged' if args.staged else 'candidate'} files checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
