"""scripts/history_scan.py on a tiny git repo made in a temp folder. Read-only: it never changes the repo.

Every secret here is made up at run time from a hash, so this file holds none that a scan could find."""

from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
GIT = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false",
       "-c", "init.defaultBranch=main", "-c", "core.hooksPath=/dev/null"]


@pytest.fixture(scope="module")
def hs() -> ModuleType:
    spec = importlib.util.spec_from_file_location("history_scan", SCRIPTS / "history_scan.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up while it loads
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


def made_up(seed: str, n: int = 64) -> str:
    """A key-like string from a hash: letters and digits, never a real key."""
    out = ""
    while len(out) < n:
        out += hashlib.sha256((seed + out).encode()).hexdigest()
    return out[:n]


ANTHROPIC = "sk-" + "ant-" + "api03-" + made_up("anthropic", 90)
GENERIC_VALUE = made_up("generic", 32)


def git(repo: Path, *args: str) -> str:
    return subprocess.run([*GIT, "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def commit(repo: Path, files: dict[str, bytes | str | None], message: str) -> str:
    for name, data in files.items():
        path = repo / name
        if data is None:
            git(repo, "rm", "-q", name)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
        git(repo, "add", name)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD").strip()


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    commit(r, {"README.md": "# Demo\n", "data/labels/labels.csv": "clip,swing\nIMG_1,s1\n",
               "services/x/tests/fixture.csv": "a,b\n1,2\n", ".env.example": "ANTHROPIC_API_KEY=\n"}, "start")
    return r


def scan(hs: ModuleType, repo: Path, big: int = 5 * 1024 * 1024) -> list:
    findings, counts = hs.scan(repo, big=big)
    assert counts["commits"] >= 1 and counts["blobs"] >= 1
    return findings


def summary(findings: list) -> set[tuple[str, str, str]]:
    return {(f.rule, f.status, f.path.split(":")[0]) for f in findings}


def test_small_files_in_fixture_folders_are_listed_not_failed(hs: ModuleType, repo: Path,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    assert summary(scan(hs, repo)) == {("never-commit file", "FIXTURE", "data/labels/labels.csv"),
                                       ("never-commit file", "FIXTURE", "services/x/tests/fixture.csv")}
    assert hs.main(["--repo", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "Result: PASS (nothing fails; 2 fixtures and 0 placeholders listed)." in out
    assert "FIXTURE     data/labels/labels.csv" in out and "still in HEAD" in out


def test_media_data_and_weights_fail_even_after_deletion(hs: ModuleType, repo: Path) -> None:
    first = commit(repo, {"clip.MOV": b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00", "model/w.onnx": b"\x08\x01",
                          "data/raw/session.yaml": "hand: right\n", "data/labels/take.wav": b"RIFF\x00\x00\x00\x00WAVE",
                          "public/big.csv": "x\n" * 600_000}, "oops")
    commit(repo, {"clip.MOV": None, "model/w.onnx": None, "data/raw/session.yaml": None}, "remove them")
    findings = {f.path: f for f in scan(hs, repo) if f.rule == "never-commit file"}
    assert findings["clip.MOV"].status == "FAIL" and findings["clip.MOV"].detail.startswith("video")
    assert findings["clip.MOV"].commit == first and not findings["clip.MOV"].in_head  # history only
    assert findings["model/w.onnx"].status == "FAIL" and "model weights" in findings["model/w.onnx"].detail
    assert findings["data/raw/session.yaml"].status == "FAIL"  # anything under data/raw
    assert findings["data/labels/take.wav"].status == "FAIL"  # audio is never a fixture, wherever it is
    assert findings["public/big.csv"].status == "FAIL"  # over 1 MB is never a fixture


def test_a_renamed_clip_is_caught_by_its_first_bytes(hs: ModuleType, repo: Path) -> None:
    commit(repo, {"notes/readme.txt": b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom",
                  "docs/photo.heic": b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00", "docs/pack.bin2": b"PK\x03\x04rest"},
           "renamed")
    found = {f.path: f.detail.split(",")[0] for f in scan(hs, repo) if f.status == "FAIL"}
    assert found == {"notes/readme.txt": "video", "docs/pack.bin2": "archive"}  # a HEIC photo is not a clip


def test_big_blobs_fail(hs: ModuleType, repo: Path) -> None:
    commit(repo, {"public/swings/huge.json": "[" + "1," * 2000 + "1]"}, "big")
    big = [f for f in scan(hs, repo, big=1000) if f.rule == "big blob"]
    assert [(f.path, f.status) for f in big] == [("public/swings/huge.json", "FAIL")]


def test_env_and_credential_files_fail_but_env_example_does_not(hs: ModuleType, repo: Path) -> None:
    commit(repo, {".env.local": "X=1\n", "deploy/server.pem": "pem\n"}, "keys")
    creds = {f.path for f in scan(hs, repo) if f.rule == "credential file"}
    assert creds == {".env.local", "deploy/server.pem"}


def test_secrets_are_found_masked_and_never_printed(hs: ModuleType, repo: Path,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    name = "MY_SERVICE_" + "TOKEN"
    leak = commit(repo, {"services/config.py": f'import os\nKEY = "{ANTHROPIC}"\n',
                         "app/settings.env": f"{name}={GENERIC_VALUE}\n"}, "leak")
    commit(repo, {"services/config.py": "import os\nKEY = os.environ['ANTHROPIC_API_KEY']\n",
                  "app/settings.env": None}, "fix the leak")
    secrets = {f.detail.split(":")[0]: f for f in scan(hs, repo) if f.rule == "secret"}
    assert set(secrets) == {"Anthropic API key", "long *_KEY value"}
    a = secrets["Anthropic API key"]
    assert (a.status, a.path, a.commit, a.in_head) == ("FAIL", "services/config.py:2", leak, False)
    assert a.detail == f"Anthropic API key: sk-a... ({len(ANTHROPIC)} chars)"
    assert secrets["long *_KEY value"].detail == f"long *_KEY value: {name}={GENERIC_VALUE[:4]}... (32 chars)"
    assert hs.main(["--repo", str(repo)]) == 1
    out = capsys.readouterr().out
    assert ANTHROPIC not in out and GENERIC_VALUE not in out and ANTHROPIC[:12] not in out
    assert "Result: FAIL (2 to look at)" in out and "Don't touch the history without asking aryan" in out
    for word in ("filter-branch", "filter-repo", "push --force", "rebase", "reset --hard", "bfg"):
        assert word not in out


def test_placeholders_and_code_are_not_failures(hs: ModuleType, repo: Path) -> None:
    name = "OTHER_API_" + "KEY"
    commit(repo, {"docs/setup.md": f"{name}=your-key-goes-here-1234567890\n",
                  "app/route.ts": "const key = process.env.ANTHROPIC_API_KEY;\nconst ELEVENLABS_API_KEY = "
                                  "process.env.ELEVENLABS_API_KEY_FROM_THE_ENVIRONMENT;\n",
                  "lib/short.ts": "const x = 'sk-' + 'ant-test-123';\n"}, "docs")
    secrets = [f for f in scan(hs, repo) if f.rule == "secret"]
    assert [(f.status, f.path) for f in secrets] == [("PLACEHOLDER", "docs/setup.md:1")]


def test_a_planted_key_that_says_it_is_not_real_is_a_placeholder(hs: ModuleType, repo: Path) -> None:
    # The shape the remote route's test plants to prove a key never leaks (built in pieces, so this file holds none).
    planted = "sk-" + "ant-" + "api03-" + "PLANTED-not-a-real-key"
    named = "ANTHROPIC_API_" + "KEY=" + "Not_A_Real_Value_1234567890"
    commit(repo, {"services/tests/test_route.py": f"PLANTED = {planted!r}\n", "docs/env.md": named + "\n"}, "planted")
    secrets = [f for f in scan(hs, repo) if f.rule == "secret"]
    assert sorted((f.status, f.path) for f in secrets) == [("PLACEHOLDER", "docs/env.md:1"),
                                                           ("PLACEHOLDER", "services/tests/test_route.py:1")]


def test_private_key_blocks_show_only_their_header(hs: ModuleType, repo: Path) -> None:
    body = made_up("pem", 64)
    header = "-----BEGIN OPENSSH " + "PRIVATE KEY-----"  # split, so this file holds no key header
    commit(repo, {"keys/id.txt": f"{header}\n{body}\n-----END OPENSSH PRIVATE KEY-----\n"}, "key")
    found = [f for f in scan(hs, repo) if f.rule == "secret"]
    assert [(f.status, f.detail) for f in found] == [("FAIL", f"private key block: {header} (header only)")]
    assert body not in hs.report(repo, found, {"refs": 1, "commits": 1, "blobs": 1})


def test_every_branch_is_scanned(hs: ModuleType, repo: Path) -> None:
    git(repo, "checkout", "-q", "-b", "side")
    commit(repo, {"side/clip.mp4": b"\x00\x00\x00\x18ftypisom"}, "on a side branch")
    git(repo, "checkout", "-q", "main")
    assert ("never-commit file", "FAIL", "side/clip.mp4") in summary(scan(hs, repo))


def test_a_shallow_clone_fails_and_says_how_to_get_a_full_one(hs: ModuleType, repo: Path, tmp_path: Path,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    commit(repo, {"README.md": "# Demo 2\n"}, "second")
    shallow = tmp_path / "shallow"
    subprocess.run([*GIT, "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow)], check=True)
    assert hs.main(["--repo", str(shallow)]) == 1
    out = capsys.readouterr().out
    assert "shallow clone" in out and "git clone --mirror" in out and "Result: FAIL (history incomplete)" in out


def test_not_a_repo_exits_2(hs: ModuleType, tmp_path: Path) -> None:
    assert hs.main(["--repo", str(tmp_path)]) == 2


def test_the_scan_changes_nothing(hs: ModuleType, repo: Path) -> None:
    before = (git(repo, "for-each-ref"), git(repo, "status", "--porcelain"), git(repo, "rev-list", "--all"))
    scan(hs, repo)
    assert (git(repo, "for-each-ref"), git(repo, "status", "--porcelain"), git(repo, "rev-list", "--all")) == before
