"""Scan the whole git history for files that must never be committed, and for secrets (Prompt 13, B2). Read-only.

From the repo root, with the Python environment active (standard library only):

    python scripts/history_scan.py                 # this clone: every commit reachable from any ref
    python scripts/history_scan.py --repo PATH     # another clone, e.g. a fresh mirror of GitHub

What it reads: every blob in the history. `git rev-list --objects --all` with `git cat-file --batch-check` lists
them, and `git log --all -m --root --raw` says every path each one was committed at and the commit that brought
it in. "--all" means every branch, tag and remote-tracking ref this clone has. A mirror clone
(`git clone --mirror`) also has GitHub's pull-request refs, so it sees everything anyone can fetch. A shallow
clone fails the scan: its history is cut off, and the scan says how to get a full one.

The rules:

1. Never-commit files (CLAUDE.md rule 2): video (mp4, mov, m4v, avi, mkv, webm, hevc), audio (wav, m4a, aac,
   mp3, caf, aif, aiff, flac, ogg, opus), table data (csv, tsv, jsonl, ndjson, parquet, feather), archives (zip,
   tar, gz, tgz, bz2, xz, 7z, rar) and model weights (pt, pth, onnx, pkl, pickle, joblib, safetensors, h5, hdf5,
   tflite, task, npz, npy, ckpt, keras, pb, mlmodel, gguf, bin), by the path's extension, or by the blob's first
   bytes whatever its name (an MP4 or MOV, WAV, MP3, CAF, FLAC, OGG, Matroska, zip, gzip, Parquet, NumPy or HDF5
   header), so a renamed clip is caught too. Anything under data/raw/ or data/processed/ is one as well.
   A flagged file is a committed fixture, listed but not a failure, when all of these hold:
   - every path it was ever committed at is inside data/labels/, data/samples/, public/ or a tests/ folder
     (the places the repo keeps small files on purpose; .gitignore names data/labels/ and data/samples/);
   - it is 1 MB or less;
   - it is not a video, audio or model-weights file: those are never fixtures.
   Anything else flagged here fails.
2. Big blobs: any blob over 5 MB fails, whatever it is.
3. Env and credential files: a path named .env or .env.<anything> (except .env.example), *.pem, *.p12, *.pfx,
   *.key, id_rsa or id_ed25519, or credentials.json, fails.
4. Secret-like strings, in every text blob up to 20 MB: an Anthropic key (sk-ant-...), an ElevenLabs key (sk_
   and 40 or more hex characters, or a long value given to ELEVENLABS_API_KEY or XI_API_KEY), an AWS access key id
   (AKIA... or ASIA...) or secret access key, a GitHub token (ghp_..., github_pat_...), a private key block
   (-----BEGIN ... PRIVATE KEY-----), or a generic NAME_KEY, NAME_SECRET, NAME_TOKEN or NAME_PASSWORD given a
   value of 16 or more key-like characters (letters, digits, _ - + / =; at least one letter and one digit; so code
   such as process.env.ANTHROPIC_API_KEY is not one). A match whose value says it is not real (it contains
   example, placeholder, your, changeme, dummy, fake, test, mock, sample, redacted, xxxx, replace, planted or
   not-a-real, or uses 4 or fewer different characters) is listed as a placeholder and does not fail. Every other
   match fails.

Every secret it prints is masked: its first 4 characters and its length, with the commit and the path and line.
It never prints a whole secret and never writes one to a file. A private key block shows only its header.

It never rewrites history, and it prints no command that would. If something fails, rotate a leaked key at its
provider first, then ask aryan before anything touches the history.

Exit 0 when nothing fails, 1 when something does (or the clone is shallow), 2 when git can't read the repo.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
BIG_BYTES = 5 * 1024 * 1024
FIXTURE_MAX_BYTES = 1024 * 1024
SECRET_SCAN_MAX_BYTES = 20 * 1024 * 1024
FIXTURE_DIRS = ("data/labels/", "data/samples/", "public/")
NEVER_FIXTURES = {"video", "audio", "model weights"}
FORBIDDEN_DIRS = ("data/raw/", "data/processed/")

KINDS: dict[str, set[str]] = {
    "video": {"mp4", "mov", "m4v", "avi", "mkv", "webm", "hevc", "3gp"},
    "audio": {"wav", "m4a", "aac", "mp3", "caf", "aif", "aiff", "flac", "ogg", "opus"},
    "table data": {"csv", "tsv", "jsonl", "ndjson", "parquet", "feather"},
    "archive": {"zip", "tar", "gz", "tgz", "bz2", "xz", "7z", "rar"},
    "model weights": {"pt", "pth", "onnx", "pkl", "pickle", "joblib", "safetensors", "h5", "hdf5", "tflite", "task",
                      "npz", "npy", "ckpt", "keras", "pb", "mlmodel", "gguf", "bin"},
}
BY_EXTENSION = {ext: kind for kind, exts in KINDS.items() for ext in exts}
IMAGE_BRANDS = (b"heic", b"heix", b"hevc", b"mif1", b"msf1", b"avif")
CREDENTIAL_FILE = re.compile(r"(?:^|/)(?:\.env(?:\.[^/]+)?|[^/]+\.(?:pem|p12|pfx|key)|id_rsa|id_ed25519|"
                             r"credentials\.json)$")

SECRETS: list[tuple[str, re.Pattern[str]]] = [
    ("Anthropic API key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("ElevenLabs API key", re.compile(r"\bsk_[0-9a-f]{40,}\b")),
    ("ElevenLabs API key", re.compile(r"\b(?:ELEVEN_?LABS|XI)_API_KEY[\"']?\s*[:=]\s*[\"']?"
                                      r"(?P<v>[A-Za-z0-9_\-]{20,})")),
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("AWS secret access key", re.compile(r"(?i)aws_secret_access_key[\"']?\s*[:=]\s*[\"']?(?P<v>[A-Za-z0-9/+=]{40})")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b|\bgithub_pat_[A-Za-z0-9_]{50,}")),
    ("private key block", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")),
    ("long *_KEY value", re.compile(r"\b(?P<name>[A-Z][A-Z0-9_]*(?:_KEY|_SECRET|_TOKEN|_PASSWORD))[\"']?\s*[:=]\s*"
                                    r"[\"']?(?P<v>[A-Za-z0-9_\-+/=]{16,})(?![A-Za-z0-9_\-+/=.(\[])")),
]
# "planted" and "not-a-real" (any separator): a test plants a key-shaped string to prove it never leaks, e.g. the
# remote route's test (services/pipeline/tests/test_remote_route.py), in the history for good.
PLACEHOLDER_WORDS = ("example", "placeholder", "your", "changeme", "dummy", "fake", "test", "mock", "sample",
                     "redacted", "xxxx", "replace", "planted", "notareal", "notreal")


class ScanError(Exception):
    """git can't read the repo."""


@dataclass
class Blob:
    sha: str
    size: int
    paths: set[str] = field(default_factory=set)
    commits: list[tuple[str, str]] = field(default_factory=list)  # (commit, path) that brought it in

    def first(self) -> tuple[str, str]:
        if self.commits:
            return self.commits[0]
        return "?", min(self.paths) if self.paths else "?"


@dataclass(frozen=True)
class Finding:
    rule: str  # "never-commit file", "big blob", "credential file", "secret"
    status: str  # "FAIL", "FIXTURE" or "PLACEHOLDER"
    path: str
    commit: str
    detail: str
    in_head: bool = False


# ---- reading the repo -----------------------------------------------------------------------------------

def git(repo: Path, *args: str, stdin: bytes | None = None) -> bytes:
    try:
        done = subprocess.run(["git", "-C", str(repo), *args], input=stdin, capture_output=True, check=False)
    except OSError as exc:
        raise ScanError(f"can't run git: {exc}") from exc
    if done.returncode != 0:
        raise ScanError(f"git {' '.join(args[:3])} failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def is_shallow(repo: Path) -> bool:
    return git(repo, "rev-parse", "--is-shallow-repository").strip() == b"true"


def list_blobs(repo: Path) -> dict[str, Blob]:
    """Every blob reachable from any ref, with every path and the commits that brought it in."""
    objects = git(repo, "rev-list", "--objects", "--all")
    checked = git(repo, "cat-file", "--batch-check=%(objectname) %(objecttype) %(objectsize) %(rest)", stdin=objects)
    blobs: dict[str, Blob] = {}
    for line in checked.decode("utf-8", errors="replace").splitlines():
        parts = line.split(" ", 3)
        if len(parts) >= 3 and parts[1] == "blob":
            b = blobs.setdefault(parts[0], Blob(parts[0], int(parts[2])))
            if len(parts) == 4 and parts[3]:
                b.paths.add(parts[3])
    log = git(repo, "log", "--all", "-m", "--root", "--no-renames", "--raw", "--no-abbrev", "--format=commit %H")
    commit = "?"
    for raw in log.decode("utf-8", errors="replace").splitlines():
        if raw.startswith("commit "):
            commit = raw[7:].strip()
        elif raw.startswith(":"):
            meta, _, path = raw.partition("\t")
            fields = meta.split()
            if len(fields) < 5 or fields[1] == "160000" or set(fields[3]) == {"0"}:
                continue  # a deletion or a submodule
            b = blobs.get(fields[3])
            if b is not None:
                b.paths.add(path)
                if (commit, path) not in b.commits:
                    b.commits.append((commit, path))
    for b in blobs.values():
        b.commits.reverse()  # git log is newest first: the first entry is now the oldest commit that brought it in
    return blobs


def head_blobs(repo: Path) -> set[str]:
    try:
        out = git(repo, "ls-tree", "-r", "HEAD")
    except ScanError:
        return set()
    return {line.split()[2] for line in out.decode("utf-8", errors="replace").splitlines() if " blob " in line}


def blob_contents(repo: Path, shas: list[str]) -> Iterator[tuple[str, bytes]]:
    """(sha, content) for each blob, streamed through one `git cat-file --batch`."""
    if not shas:
        return
    proc = subprocess.Popen(["git", "-C", str(repo), "cat-file", "--batch"], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None and proc.stdout is not None
    try:
        for sha in shas:
            proc.stdin.write(sha.encode() + b"\n")
            proc.stdin.flush()
            header = proc.stdout.readline().split()
            if len(header) < 3 or header[1] == b"missing":
                continue
            size = int(header[2])
            data = proc.stdout.read(size)
            proc.stdout.read(1)  # the newline after each object
            yield sha, data
    finally:
        proc.stdin.close()
        proc.stdout.close()
        proc.wait()


# ---- the rules ------------------------------------------------------------------------------------------

def kind_by_path(path: str) -> str | None:
    p = PurePosixPath(path)
    if any(path.startswith(d) for d in FORBIDDEN_DIRS):
        return "data folder file"
    return BY_EXTENSION.get(p.suffix.lower().lstrip(".")) if p.suffix else None


def kind_by_content(head: bytes) -> str | None:
    """What the first bytes say the blob is, for the kinds that must never be committed."""
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in IMAGE_BRANDS:
            return None
        return "audio" if brand.startswith(b"M4A") else "video"
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "audio"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "video"
    if head[:3] == b"ID3" or head[:4] in (b"caff", b"fLaC", b"OggS"):
        return "audio"
    if head[:4] == b"\x1aE\xdf\xa3":
        return "video"
    if head[:4] == b"PK\x03\x04" or head[:2] == b"\x1f\x8b":
        return "archive"
    if head[:4] == b"PAR1":
        return "table data"
    if head[:6] == b"\x93NUMPY" or head[:8] == b"\x89HDF\r\n\x1a\n":
        return "model weights"
    return None


def is_fixture(blob: Blob, kind: str) -> bool:
    if kind in NEVER_FIXTURES or kind == "data folder file" or blob.size > FIXTURE_MAX_BYTES or not blob.paths:
        return False
    return all(p.startswith(FIXTURE_DIRS) or "/tests/" in f"/{p}" for p in blob.paths)


def mask(secret: str) -> str:
    return f"{secret[:4]}... ({len(secret)} chars)"


def placeholder(value: str) -> bool:
    low = value.lower()
    squashed = re.sub(r"[^a-z0-9]", "", low)  # not-a-real, not_a_real and NotAReal all read notareal
    return any(w in low or w in squashed for w in PLACEHOLDER_WORDS) or len(set(value)) <= 4


def secrets_in(text: str) -> Iterator[tuple[str, str, int, bool]]:
    """(kind, masked secret, line number, placeholder?) for every secret-like string in text. Never the secret."""
    for kind, rx in SECRETS:
        for m in rx.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            if kind == "private key block":
                yield kind, m.group(0) + " (header only)", line, False
                continue
            value = m.group("v") if "v" in rx.groupindex else m.group(0)
            if kind == "long *_KEY value":
                if not (re.search(r"[A-Za-z]", value) and re.search(r"\d", value)):
                    continue
                if any(rx2.search(m.group(0)) for k2, rx2 in SECRETS[:-2] if k2 != kind):
                    continue  # already reported by its own pattern
                shown = f"{m.group('name')}={mask(value)}"
            else:
                shown = mask(value)
            yield kind, shown, line, placeholder(value)


def scan(repo: Path, big: int = BIG_BYTES) -> tuple[list[Finding], dict[str, int]]:
    blobs = list_blobs(repo)
    in_head = head_blobs(repo)
    findings: list[Finding] = []
    for b in blobs.values():
        commit, path = b.first()
        for p in sorted(b.paths):
            if CREDENTIAL_FILE.search(p) and not p.endswith(".env.example"):
                findings.append(Finding("credential file", "FAIL", p, commit, f"{b.size} bytes", b.sha in in_head))
        if b.size > big:
            findings.append(Finding("big blob", "FAIL", path, commit, f"{b.size / 1e6:.1f} MB", b.sha in in_head))
    to_read = sorted(sha for sha, b in blobs.items() if b.size <= SECRET_SCAN_MAX_BYTES)
    flagged: dict[str, str] = {}
    for sha, data in blob_contents(repo, to_read):
        b = blobs[sha]
        kinds = {k for p in b.paths if (k := kind_by_path(p))}
        sniffed = kind_by_content(data[:16])
        if sniffed:
            kinds.add(sniffed)
        if kinds:
            flagged[sha] = sorted(kinds, key=lambda k: (k not in NEVER_FIXTURES, k))[0]
        if b"\0" in data[:8000]:
            continue
        text = data.decode("utf-8", errors="replace")
        commit, path = b.first()
        for kind, shown, line, fake in secrets_in(text):
            findings.append(Finding("secret", "PLACEHOLDER" if fake else "FAIL", f"{path}:{line}", commit,
                                    f"{kind}: {shown}", sha in in_head))
    for sha, b in blobs.items():
        if sha not in flagged and b.size > SECRET_SCAN_MAX_BYTES:
            kinds = {k for p in b.paths if (k := kind_by_path(p))}
            if kinds:
                flagged[sha] = sorted(kinds)[0]
    for sha, kind in flagged.items():
        b = blobs[sha]
        commit, path = b.first()
        others = sorted(b.paths - {path})
        detail = f"{kind}, {b.size:,} bytes" + (f", also at {', '.join(others)}" if others else "")
        findings.append(Finding("never-commit file", "FIXTURE" if is_fixture(b, kind) else "FAIL", path, commit,
                                detail, sha in in_head))
    refs = len(git(repo, "for-each-ref", "--format=%(refname)").splitlines())
    commits = len(git(repo, "rev-list", "--all").splitlines())
    order = {"FAIL": 0, "PLACEHOLDER": 1, "FIXTURE": 2}
    findings.sort(key=lambda f: (f.rule, order[f.status], f.path))
    return findings, {"refs": refs, "commits": commits, "blobs": len(blobs)}


# ---- the report -----------------------------------------------------------------------------------------

SECTIONS = (("never-commit file", "Never-commit files (video, audio, table data, archives, model weights, data/)"),
            ("big blob", f"Big blobs (over {BIG_BYTES // (1024 * 1024)} MB)"),
            ("credential file", "Env and credential files"),
            ("secret", "Secret-like strings (masked: first 4 characters and the length)"))


def report(repo: Path, findings: list[Finding], counts: dict[str, int]) -> str:
    lines = [f"History scan of {repo}: {counts['refs']} refs, {counts['commits']} commits, {counts['blobs']} blobs.",
             ""]
    by_rule: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        by_rule[f.rule].append(f)
    for rule, title in SECTIONS:
        lines.append(f"{title}:")
        if not by_rule[rule]:
            lines.append("  none")
        for f in by_rule[rule]:
            where = "still in HEAD" if f.in_head else "history only"
            lines.append(f"  {f.status:<11} {f.path}  ({f.detail}; first commit {f.commit[:10]}; {where})")
        lines.append("")
    fails = sum(f.status == "FAIL" for f in findings)
    fixtures = sum(f.status == "FIXTURE" for f in findings)
    fakes = sum(f.status == "PLACEHOLDER" for f in findings)
    if fixtures:
        lines.append("FIXTURE: a small file kept on purpose in data/labels/, data/samples/, public/ or a tests/ folder "
                     "(rule 1 in the docstring). Listed, not a failure.")
    if fakes:
        lines.append("PLACEHOLDER: a secret-like string whose value says it is not real. Listed, not a failure: "
                     "look at it once.")
    if fails:
        lines.append(f"Result: FAIL ({fails} to look at). Rotate any real key at its provider first. Don't touch the "
                     "history without asking aryan.")
    else:
        lines.append(f"Result: PASS (nothing fails; {fixtures} fixture{'s' * (fixtures != 1)} and {fakes} "
                     f"placeholder{'s' * (fakes != 1)} listed).")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Scan the whole git history for never-commit files and secrets "
                                             "(read-only).")
    ap.add_argument("--repo", type=Path, default=ROOT, help="the clone to scan (default: this one)")
    args = ap.parse_args(argv)
    try:
        if is_shallow(args.repo):
            print(f"{args.repo} is a shallow clone: its older history isn't here, so the scan can't vouch for it.\n"
                  "Scan a full clone instead, for example a mirror of GitHub in a temporary folder:\n"
                  "  git clone --mirror https://github.com/Programmer-123/ghost.git /tmp/ghost-mirror.git\n"
                  "  python scripts/history_scan.py --repo /tmp/ghost-mirror.git\n"
                  "Result: FAIL (history incomplete)")
            return 1
        findings, counts = scan(args.repo)
    except ScanError as exc:
        print(f"Not scanned: {exc}", file=sys.stderr)
        return 2
    print(report(args.repo, findings, counts))
    return 1 if any(f.status == "FAIL" for f in findings) else 0


if __name__ == "__main__":
    raise SystemExit(main())
