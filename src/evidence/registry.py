"""Deterministic Evidence Registry matching starter-kit reference resolution."""

import os
import re
import subprocess
from typing import Dict, List, Optional, Tuple


_SPACE_RUN = re.compile(r"[ \t\r\n]+")
_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")
_REGULAR_FILE_MODES = (b"100644", b"100755")
MAX_REPO_FILES = 4000
MAX_BLOB_BYTES = 1_048_576
MAX_REPO_BLOB_BYTES = 24 * 1024 * 1024
MAX_BUILD_LOG_BYTES = 1_048_576


def normalize_whitespace(text: str) -> str:
    """Normalize runs of spaces/tabs/newlines identically to harness/reference.py."""
    return _SPACE_RUN.sub(" ", text).strip(" ")


def read_utf8_text(path: str) -> str:
    """Read file bytes as UTF-8 with replacement, matching the harness."""
    with open(path, "rb") as handle:
        return handle.read(MAX_BUILD_LOG_BYTES).decode("utf-8", "replace")


def _clean_git_env() -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    return env


def git_run(repo_path: str, *args: str) -> bytes:
    """Execute git safely against read-only /data repositories."""
    cmd = ["git", "-c", "safe.directory=*", "--literal-pathspecs", "-C", repo_path] + list(args)
    done = subprocess.run(
        cmd,
        env=_clean_git_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=20,
    )
    if done.returncode != 0:
        err = done.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"git {args[0] if args else ''} failed: {err}")
    if len(done.stdout) > MAX_REPO_BLOB_BYTES:
        raise RuntimeError("git output exceeds the 24 MiB analysis limit")
    return done.stdout


def git_text(repo_path: str, *args: str) -> str:
    """Execute git and decode stdout as UTF-8."""
    return git_run(repo_path, *args).decode("utf-8", "replace")


class EvidenceRegistry:
    """Indexes repo files/commits/texts and guarantees every emitted evidence item resolves."""

    def __init__(
        self,
        resume_text: str,
        job_description_text: str,
        repos: List[Dict[str, str]],
        build_results: List[Dict[str, object]],
    ) -> None:
        self.resume_raw = resume_text
        self.resume_norm = normalize_whitespace(resume_text)
        self.jd_raw = job_description_text
        self.jd_norm = normalize_whitespace(job_description_text)

        self.repo_paths: Dict[str, str] = {r["name"]: r["path"] for r in repos}
        self._file_lists: Dict[str, List[str]] = {}
        self._line_counts: Dict[Tuple[str, str], int] = {}
        self._blob_texts: Dict[Tuple[str, str], str] = {}
        self._commits: Dict[str, set] = {}
        self._build_raw: Dict[str, List[str]] = {}
        self._build_norm: Dict[str, List[str]] = {}
        self.incomplete_reasons: List[str] = []
        self._answers_raw: Dict[int, str] = {}
        self._answers_norm: Dict[int, str] = {}

        for repo in repos:
            self._index_repo(repo["name"], repo["path"])
        for br in build_results:
            self._index_build(br)

    def _preload_blobs(self, name: str, path: str, files: List[str]) -> None:
        safe_files = [rel for rel in files if "\n" not in rel and "\r" not in rel
                      and not rel.startswith("/") and ".." not in rel.split("/")]
        if not safe_files:
            return
        if len(safe_files) > MAX_REPO_FILES:
            self.incomplete_reasons.append(f"{name}: file count exceeded {MAX_REPO_FILES}; remaining files skipped")
            safe_files = safe_files[:MAX_REPO_FILES]
        size_cmd = ["git", "-c", "safe.directory=*", "--literal-pathspecs", "-C", path, "cat-file", "--batch-check"]
        size_done = subprocess.run(size_cmd, env=_clean_git_env(), input=("\n".join(
            f"main:{rel}" for rel in safe_files) + "\n").encode("utf-8"), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=False, timeout=20)
        if size_done.returncode != 0:
            self.incomplete_reasons.append(f"{name}: blob size index unavailable")
            return
        eligible = []
        total = 0
        for rel, line in zip(safe_files, size_done.stdout.decode("utf-8", "replace").splitlines()):
            parts = line.split()
            try:
                size = int(parts[-1]) if len(parts) >= 3 and parts[-2] == "blob" else -1
            except ValueError:
                size = -1
            if size < 0 or size > MAX_BLOB_BYTES or total + size > MAX_REPO_BLOB_BYTES:
                self.incomplete_reasons.append(f"{name}:{rel}: skipped blob over analysis size budget")
                continue
            total += size
            eligible.append(rel)
        safe_files = eligible
        if not safe_files:
            return
        cmd = ["git", "-c", "safe.directory=*", "--literal-pathspecs", "-C", path, "cat-file", "--batch"]
        payload = ("\n".join(f"main:{rel}" for rel in safe_files) + "\n").encode("utf-8")
        done = subprocess.run(
            cmd,
            env=_clean_git_env(),
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=20,
        )
        if done.returncode != 0:
            return
        buf = done.stdout
        pos = 0
        for rel in safe_files:
            nl = buf.find(b"\n", pos)
            if nl == -1:
                break
            header = buf[pos:nl].decode("utf-8", "replace")
            pos = nl + 1
            parts = header.split(" ")
            if len(parts) < 3 or parts[1] != "blob":
                continue
            try:
                size = int(parts[2])
            except ValueError:
                continue
            blob = buf[pos : pos + size]
            pos += size + 1  # trailing newline emitted by git cat-file --batch
            lines = blob.split(b"\n")
            if lines and lines[-1] == b"":
                lines.pop()
            key = (name, rel)
            self._line_counts[key] = len(lines)
            self._blob_texts[key] = blob.decode("utf-8", "replace")

    def _index_repo(self, name: str, path: str) -> None:
        raw_tree = git_run(path, "ls-tree", "-r", "-z", "main")
        files: List[str] = []
        for entry in raw_tree.split(b"\0"):
            if not entry:
                continue
            meta, _sep, rel = entry.partition(b"\t")
            mode = meta.split(b" ")[0]
            if mode not in _REGULAR_FILE_MODES:
                continue
            try:
                files.append(rel.decode("utf-8"))
            except UnicodeDecodeError:
                continue
        if len(files) > MAX_REPO_FILES:
            self.incomplete_reasons.append(f"{name}: file count exceeded {MAX_REPO_FILES}; analysis truncated")
        self._file_lists[name] = files[:MAX_REPO_FILES]
        self._preload_blobs(name, path, self._file_lists[name])

        rev_lines = git_text(path, "rev-list", "--max-count=10000", "main").splitlines()
        if len(rev_lines) >= 10000:
            self.incomplete_reasons.append(f"{name}: history limited to latest 10000 commits")
        self._commits[name] = {sha.strip() for sha in rev_lines if sha.strip()}

    def _index_build(self, build_result: Dict[str, object]) -> None:
        repo = str(build_result["repo"])
        raw_texts: List[str] = []
        norm_texts: List[str] = []
        for key in ("build_log_path", "run_output_path"):
            p = build_result.get(key)
            if isinstance(p, str) and os.path.isfile(p):
                try:
                    if os.path.getsize(p) > MAX_BUILD_LOG_BYTES:
                        self.incomplete_reasons.append(f"{repo}: build/run log truncated to 1 MiB")
                except OSError:
                    self.incomplete_reasons.append(f"{repo}: build/run log size could not be checked")
                txt = read_utf8_text(p)
                raw_texts.append(txt)
                norm_texts.append(normalize_whitespace(txt))
        self._build_raw[repo] = raw_texts
        self._build_norm[repo] = norm_texts

    def repo_files(self, repo: str) -> List[str]:
        return list(self._file_lists.get(repo, []))

    def read_blob(self, repo: str, rel_path: str) -> str:
        key = (repo, rel_path)
        if key not in self._blob_texts:
            if rel_path not in self._file_lists.get(repo, []) or rel_path.startswith("/") or ".." in rel_path.split("/"):
                return ""
            blob = git_run(self.repo_paths[repo], "cat-file", "blob", "main:" + rel_path)
            if len(blob) > MAX_BLOB_BYTES:
                self.incomplete_reasons.append(f"{repo}:{rel_path}: skipped blob over 1 MiB")
                return ""
            lines = blob.split(b"\n")
            if lines and lines[-1] == b"":
                lines.pop()
            self._line_counts[key] = len(lines)
            self._blob_texts[key] = blob.decode("utf-8", "replace")
        return self._blob_texts[key]

    def line_count(self, repo: str, rel_path: str) -> int:
        key = (repo, rel_path)
        if key not in self._line_counts:
            if rel_path not in self._file_lists.get(repo, []):
                return 0
            self.read_blob(repo, rel_path)
        return self._line_counts.get(key, 0)

    def build_texts_raw(self, repo: str) -> List[str]:
        return list(self._build_raw.get(repo, []))

    def record_answer(self, turn: int, answer: str) -> None:
        self._answers_raw[turn] = answer
        self._answers_norm[turn] = normalize_whitespace(answer)

    def make_code_evidence(
        self, repo: str, rel_path: str, start_line: int, end_line: int
    ) -> Optional[Dict[str, object]]:
        count = self.line_count(repo, rel_path)
        if count <= 0:
            return None
        s = max(1, min(int(start_line), count))
        e = max(s, min(int(end_line), count))
        return {"type": "code", "repo": repo, "path": rel_path, "start_line": s, "end_line": e}

    def make_commit_evidence(self, repo: str, commit_sha: str) -> Optional[Dict[str, str]]:
        sha = commit_sha.strip()
        if not _COMMIT_RE.fullmatch(sha):
            return None
        commits = self._commits.get(repo, set())
        if sha in commits or any(c.startswith(sha) for c in commits):
            return {"type": "commit", "repo": repo, "commit": sha}
        return None

    def make_build_evidence(self, repo: str, quote: Optional[str] = None) -> Optional[Dict[str, str]]:
        if repo not in self.repo_paths:
            return None
        if quote is not None:
            q_norm = normalize_whitespace(quote)
            if q_norm and any(q_norm in src for src in self._build_norm.get(repo, [])):
                return {"type": "build", "repo": repo, "quote": q_norm}
        return {"type": "build", "repo": repo}

    def make_resume_evidence(self, quote: str) -> Optional[Dict[str, str]]:
        q_norm = normalize_whitespace(quote)
        if q_norm and q_norm in self.resume_norm:
            return {"type": "resume", "quote": q_norm}
        return None

    def make_jd_evidence(self, quote: str) -> Optional[Dict[str, str]]:
        q_norm = normalize_whitespace(quote)
        if q_norm and q_norm in self.jd_norm:
            return {"type": "job_description", "quote": q_norm}
        return None

    def make_answer_evidence(
        self, turn: int, quote: Optional[str] = None, max_words: int = 12
    ) -> Optional[Dict[str, object]]:
        ans_norm = self._answers_norm.get(turn, "")
        if not ans_norm:
            return None
        if quote is not None:
            q_norm = normalize_whitespace(quote)
            if q_norm and q_norm in ans_norm:
                return {"type": "answer", "turn": int(turn), "quote": q_norm}
        words = ans_norm.split(" ")
        excerpt = " ".join(words[:max_words]).strip()
        if not excerpt:
            return None
        return {"type": "answer", "turn": int(turn), "quote": excerpt}

    def verify(self, item: Dict[str, object]) -> bool:
        """Verify an evidence object against the exact same rules as harness/validate.py."""
        if not isinstance(item, dict):
            return False
        kind = item.get("type")
        if kind == "code":
            repo = item.get("repo")
            path = item.get("path")
            s = item.get("start_line")
            e = item.get("end_line")
            if not (isinstance(repo, str) and isinstance(path, str)):
                return False
            if not (isinstance(s, int) and not isinstance(s, bool) and isinstance(e, int) and not isinstance(e, bool)):
                return False
            count = self.line_count(repo, path)
            return count > 0 and 1 <= s <= e <= count
        if kind == "commit":
            repo = item.get("repo")
            sha = item.get("commit")
            if not (isinstance(repo, str) and isinstance(sha, str) and _COMMIT_RE.fullmatch(sha)):
                return False
            commits = self._commits.get(repo, set())
            return sha in commits or any(c.startswith(sha) for c in commits)
        if kind == "build":
            repo = item.get("repo")
            if not isinstance(repo, str) or repo not in self.repo_paths:
                return False
            if "quote" not in item:
                return True
            q = item.get("quote")
            if not isinstance(q, str):
                return False
            q_norm = normalize_whitespace(q)
            return bool(q_norm) and any(q_norm in src for src in self._build_norm.get(repo, []))
        if kind == "answer":
            turn = item.get("turn")
            q = item.get("quote")
            if not (isinstance(turn, int) and not isinstance(turn, bool) and turn >= 1 and isinstance(q, str)):
                return False
            ans_norm = self._answers_norm.get(turn, "")
            q_norm = normalize_whitespace(q)
            return bool(ans_norm) and bool(q_norm) and q_norm in ans_norm
        if kind == "resume":
            q = item.get("quote")
            q_norm = normalize_whitespace(q) if isinstance(q, str) else ""
            return bool(q_norm) and q_norm in self.resume_norm
        if kind == "job_description":
            q = item.get("quote")
            q_norm = normalize_whitespace(q) if isinstance(q, str) else ""
            return bool(q_norm) and q_norm in self.jd_norm
        return False

    def filter_valid(self, items: List[Dict[str, object]]) -> List[Dict[str, object]]:
        """Filter and deduplicate evidence objects, preserving order."""
        seen = set()
        out: List[Dict[str, object]] = []
        for item in items:
            if self.verify(item):
                key = tuple(sorted(item.items()))
                if key not in seen:
                    seen.add(key)
                    out.append(item)
        return out
