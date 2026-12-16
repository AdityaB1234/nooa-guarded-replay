import importlib.util
from pathlib import Path
import subprocess
import tempfile
import shutil
import unittest

SPEC = importlib.util.spec_from_file_location("push_safety", Path(__file__).resolve().parents[1]/"tools/check_push_safety.py")
safety = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(safety)


class PushSafetyTests(unittest.TestCase):
    def test_common_credentials_are_detected(self):
        for prefix in (b"nvapi-", b"sk-proj-", b"ghp_"):
            with self.subTest(prefix=prefix):
                self.assertTrue(safety.findings(prefix + b"A" * 40))
        self.assertTrue(safety.findings(b"-----BEGIN " + b"PRIVATE KEY-----"))

    def test_unknown_format_assignment_and_environment_match(self):
        self.assertIn("hardcoded credential assignment", safety.findings(b'api_key="' + b"sensitive-value-123" + b'"'))
        self.assertTrue(safety.findings(b"something sensitive", [b"sensitive"]))

    def test_prefixed_unquoted_and_yaml_assignments_are_detected(self):
        fake = b"Zx9" + b"Qw7Lm2Pk4Rt8"
        for line in (b'NVIDIA_API_KEY = "custom-' + fake + b'"', b"OPENAI_API_KEY" + b"=" + fake,
                     b"export NVIDIA_API_KEY" + b"=" + fake, b"  api_key" + b": " + fake):
            with self.subTest(line=line):
                self.assertIn("hardcoded credential assignment", safety.findings(line))
        self.assertFalse(safety.findings(b"api_key = load_key_from_store(name)"))

    def test_dummy_client_and_env_lookup_are_allowed(self):
        self.assertFalse(safety.findings(b'api_key="offline-not-a-real-key"'))
        self.assertFalse(safety.findings(b'api_key=os.environ["NVIDIA_API_KEY"]'))
        self.assertFalse(safety.findings(b'api_key="YOUR_NVIDIA_API_KEY"'))

    def test_private_paths_and_local_artifacts_are_blocked(self):
        for path in (".env", "x/.env.production", "results/a.json", "cache.sqlite-wal", "id_ed25519", "secrets.yaml", "nested/key.pem"):
            with self.subTest(path=path):
                self.assertTrue(safety.blocked_path(path))
        self.assertFalse(safety.blocked_path(".env.example"))
        self.assertFalse(safety.blocked_path("src/agent.py"))

    def test_staged_blob_is_scanned_even_when_working_copy_is_clean(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            path = root/"config.py"
            path.write_bytes(b'api_key="' + b"sensitive-value-123" + b'"')
            subprocess.run(["git", "-C", str(root), "add", "config.py"], check=True)
            path.write_text("# clean working copy\n")
            self.assertTrue(safety.scan(root, staged=True)[1])
            self.assertFalse(safety.scan(root, staged=False)[1])

    def test_force_added_ignored_credentials_are_blocked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root/".gitignore").write_text(".env\n")
            (root/".env").write_text("PRIVATE=example\n")
            subprocess.run(["git", "-C", str(root), "add", "-f", ".env"], check=True)
            self.assertTrue(safety.scan(root, staged=True)[1])

    def test_installed_hook_blocks_bad_commit_and_allows_clean_commit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root/"tools").mkdir()
            (root/".githooks").mkdir()
            project = Path(__file__).resolve().parents[1]
            shutil.copyfile(project/"tools/check_push_safety.py",root/"tools/check_push_safety.py")
            hook = root/".githooks/pre-commit"
            shutil.copyfile(project/".githooks/pre-commit",hook)
            hook.chmod(0o755)
            subprocess.run(["git","-C",str(root),"config","core.hooksPath",".githooks"],check=True)
            path=root/"config.py"
            path.write_bytes(b'api_key="' + b"sensitive-value-123" + b'"')
            subprocess.run(["git","-C",str(root),"add","config.py"],check=True)
            command=["git","-C",str(root),"-c","commit.gpgsign=false","-c","user.name=Offline Test",
                     "-c","user.email=offline@example.invalid","commit","-m","Test local hook"]
            rejected=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(rejected.returncode,0)
            self.assertIn("Push-safety check failed",rejected.stdout+rejected.stderr)
            self.assertNotIn("sensitive-value-123",rejected.stdout+rejected.stderr)
            path.write_text("# no credentials\n")
            subprocess.run(["git","-C",str(root),"add","config.py"],check=True)
            accepted=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(accepted.returncode,0,accepted.stdout+accepted.stderr)
