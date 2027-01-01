"""Git commit history, author attribution, and build/run log forensics."""

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Set
from urllib.parse import urlparse

from src.evidence.registry import EvidenceRegistry, git_text, normalize_whitespace


_EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_UNITTEST_RE = re.compile(r"Ran\s+(\d+)\s+tests?\b")
_PYTEST_RE = re.compile(r"\b(\d+)\s+passed(?:,\s+(\d+)\s+failed)?\b")
_JAVA_TEST_RE = re.compile(r"\b(\d+)\s+passed,\s+(\d+)\s+failed\b")
_NODE_TEST_PASS_RE = re.compile(r"#\s*pass\s+(\d+)")
_NODE_TEST_FAIL_RE = re.compile(r"#\s*fail\s+(\d+)")
_ERROR_LINE_RE = re.compile(
    r"(?:fatal error:|error:|traceback|exception|undefined reference|cannot find|no such file|\bfailed\b)",
    re.I,
)
_BENIGN_ZERO_FAIL_RE = re.compile(
    r"\b(?:0\s+failed|failed\s*[:=]\s*0|failures\s*[:=]\s*0|#\s*fail\s+0)\b",
    re.I,
)
_RENAME_BRACE_RE = re.compile(r"\{[^{}]*=>\s*([^{}]*)\}")


def _normalize_numstat_path(fpath: str) -> str:
    """Normalize git --numstat rename notation to the resulting destination path."""
    if "=>" not in fpath:
        return fpath
    if _RENAME_BRACE_RE.search(fpath):
        return _RENAME_BRACE_RE.sub(lambda m: m.group(1).strip(), fpath).replace("//", "/")
    return fpath.split("=>")[-1].strip()


@dataclass(frozen=True)
class CandidateIdentity:
    """Normalized identity tokens extracted from resume text and repo URLs."""

    display_name: str
    name_tokens: Set[str]
    email_locals: Set[str]
    handles: Set[str]


@dataclass
class AuthorStats:
    """Aggregated git contribution metrics for one author identity."""

    name: str
    email: str
    commits: int = 0
    lines_added: int = 0
    lines_deleted: int = 0
    files_touched: Set[str] = field(default_factory=set)
    matches_candidate: bool = False


@dataclass
class RepoForensics:
    """Deterministic git forensics summary for one repository on branch main."""

    repo: str
    total_commits: int
    head_sha: str
    earliest_sha: str
    earliest_ts: int
    latest_ts: int
    active_span_days: float
    unique_commit_days: int
    authors: List[AuthorStats]
    is_multi_author: bool
    candidate_commit_count: int
    candidate_commit_share: float
    candidate_files: Set[str]
    other_author_only_files: Set[str]
    commit_messages: List[Dict[str, object]]
    heuristics: List[Dict[str, object]]


@dataclass
class BuildForensics:
    """Parsed build and execution status, diagnostics, and test metrics."""

    repo: str
    build_status: str
    build_exit_code: int
    run_exit_code: Optional[int]
    run_passed: Optional[bool]
    observed_test_count: Optional[int]
    observed_test_failures: Optional[int]
    error_quotes: List[str]
    summary_quote: Optional[str]


_URL_HANDLE_RE = re.compile(r"(?:https?://)?[A-Za-z0-9.-]+\.[A-Za-z]{2,}/([A-Za-z0-9_.-]+)")


def extract_candidate_identity(resume_text: str, repos: List[Dict[str, str]]) -> CandidateIdentity:
    """Extract candidate name tokens, email locals, and git handles from inputs."""
    lines = [ln.strip() for ln in resume_text.splitlines() if ln.strip()]
    display_name = lines[0] if lines else ""
    name_tokens = {
        tok.lower() for tok in re.findall(r"[A-Za-z]{2,}", display_name)
    }
    email_locals = {m.group(1).lower() for m in _EMAIL_RE.finditer(resume_text)}
    handles: Set[str] = set()
    for repo in repos:
        url = repo.get("url", "")
        parsed = urlparse(url if "://" in url else "https://" + url)
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2:
            handles.add(parts[0].lower())
    for m in _URL_HANDLE_RE.finditer(resume_text):
        handles.add(m.group(1).lower())
    return CandidateIdentity(
        display_name=display_name,
        name_tokens=name_tokens,
        email_locals=email_locals,
        handles=handles,
    )


def _author_matches(name: str, email: str, identity: CandidateIdentity) -> bool:
    name_l = name.lower()
    email_local = email.split("@", 1)[0].lower() if "@" in email else email.lower()
    if email_local in identity.email_locals or email_local in identity.handles:
        return True
    author_tokens = {tok.lower() for tok in re.findall(r"[A-Za-z]{2,}", name_l)}
    if identity.name_tokens and len(identity.name_tokens & author_tokens) >= min(2, len(identity.name_tokens)):
        return True
    if identity.handles and any(h in email_local or h in name_l for h in identity.handles):
        return True
    return False


def analyze_repo_git(
    repo_name: str,
    repo_path: str,
    identity: CandidateIdentity,
) -> RepoForensics:
    """Analyze commit history, timestamps, and per-author file ownership on main."""
    raw = git_text(
        repo_path,
        "log",
        "main",
        "-n",
        "10000",
        "--numstat",
        "--format=__COMMIT__%x00%H%x00%an%x00%ae%x00%at%x00%s",
    )

    author_map: Dict[str, AuthorStats] = {}
    commits: List[Dict[str, object]] = []
    current: Optional[Dict[str, object]] = None

    for line in raw.splitlines():
        if line.startswith("__COMMIT__\x00"):
            parts = line.split("\x00", 5)
            sha, aname, aemail, ts_str, subject = parts[1], parts[2], parts[3], parts[4], parts[5]
            ts = int(ts_str) if ts_str.isdigit() else 0
            current = {
                "sha": sha,
                "name": aname,
                "email": aemail,
                "ts": ts,
                "subject": subject,
                "files": [],
            }
            commits.append(current)
            key = f"{aname.strip().lower()}|{aemail.strip().lower()}"
            if key not in author_map:
                author_map[key] = AuthorStats(
                    name=aname.strip(),
                    email=aemail.strip(),
                    matches_candidate=_author_matches(aname, aemail, identity),
                )
            author_map[key].commits += 1
        elif line.strip() and current is not None and "\t" in line:
            cols = line.split("\t", 2)
            if len(cols) == 3:
                added_s, del_s, raw_fpath = cols
                fpath = _normalize_numstat_path(raw_fpath)
                added = int(added_s) if added_s.isdigit() else 0
                deleted = int(del_s) if del_s.isdigit() else 0
                key = f"{str(current['name']).strip().lower()}|{str(current['email']).strip().lower()}"
                stats = author_map[key]
                stats.lines_added += added
                stats.lines_deleted += deleted
                stats.files_touched.add(fpath)
                current["files"].append(fpath)

    total_commits = len(commits)
    head_sha = str(commits[0]["sha"]) if commits else ""
    earliest_sha = str(commits[-1]["sha"]) if commits else ""
    timestamps = [int(c["ts"]) for c in commits if int(c["ts"]) > 0]
    earliest_ts = min(timestamps) if timestamps else 0
    latest_ts = max(timestamps) if timestamps else 0
    span_days = round((latest_ts - earliest_ts) / 86400.0, 2) if timestamps else 0.0
    unique_days = len({ts // 86400 for ts in timestamps})

    authors = sorted(author_map.values(), key=lambda a: (-a.commits, a.name))
    candidate_commits = sum(a.commits for a in authors if a.matches_candidate)
    # If no identity matched (e.g., anonymous git config on single-author repo), avoid false accusation.
    if candidate_commits == 0 and len(authors) == 1 and not identity.name_tokens:
        authors[0].matches_candidate = True
        candidate_commits = authors[0].commits

    candidate_share = round(candidate_commits / total_commits, 4) if total_commits > 0 else 0.0
    candidate_files: Set[str] = set()
    other_files: Set[str] = set()
    for a in authors:
        if a.matches_candidate:
            candidate_files |= a.files_touched
        else:
            other_files |= a.files_touched
    other_only_files = other_files - candidate_files

    is_multi = len(authors) > 1
    heuristics: List[Dict[str, object]] = [
        {
            "name": f"Author commit share on main in {repo_name}",
            "raw_value": candidate_share,
            "threshold": 0.5,
            "verdict": (
                "Single-author or majority commit share; verify code comprehension in interview"
                if candidate_share >= 0.5
                else "Minority commit share in multi-author repository; probe module boundaries"
            ),
            "source": "Collaboration attribution baseline (50% commit share separates sole/majority author from minority contributor; never auto-determines Not Author).",
        },
        {
            "name": f"Commit count on main in {repo_name}",
            "raw_value": total_commits,
            "threshold": 3,
            "verdict": (
                "Multiple iterative commits observed"
                if total_commits >= 3
                else "Low commit count (possible squashed/bulk push); probe development process"
            ),
            "source": "Iterative history probe threshold (>=3 commits indicates multi-step history; <3 is inconclusive alone because squashed pushes occur legitimately).",
        },
        {
            "name": f"Active commit history span in days in {repo_name}",
            "raw_value": span_days,
            "threshold": 1,
            "verdict": (
                "Commits span multiple days"
                if span_days >= 1.0
                else "All commits fall within a single 24-hour window; probe timeline claims"
            ),
            "source": "Temporal commit spread indicator (1-day span flags single-sitting or squashed pushes for interview verification).",
        },
    ]

    commit_messages = [
        {
            "sha": str(c["sha"]), "author": str(c["name"]), "subject": str(c["subject"]),
            "paths": tuple(c["files"]),
            # Never turn display-name overlap into ownership evidence. The
            # broader identity heuristic is for choosing interview probes only.
            "matched_identity": str(c["email"]).split("@", 1)[0].lower() in (
                identity.email_locals | identity.handles
            ),
        }
        for c in commits
    ]

    return RepoForensics(
        repo=repo_name,
        total_commits=total_commits,
        head_sha=head_sha,
        earliest_sha=earliest_sha,
        earliest_ts=earliest_ts,
        latest_ts=latest_ts,
        active_span_days=span_days,
        unique_commit_days=unique_days,
        authors=authors,
        is_multi_author=is_multi,
        candidate_commit_count=candidate_commits,
        candidate_commit_share=candidate_share,
        candidate_files=candidate_files,
        other_author_only_files=other_only_files,
        commit_messages=commit_messages,
        heuristics=heuristics,
    )


def analyze_build_log(
    build_result: Dict[str, object],
    registry: EvidenceRegistry,
) -> BuildForensics:
    """Parse build status, run status, error diagnostics, and test counts."""
    repo = str(build_result["repo"])
    status = str(build_result["status"])
    build_exit = int(build_result["build_exit_code"])
    run_exit_raw = build_result.get("run_exit_code")
    run_exit = int(run_exit_raw) if isinstance(run_exit_raw, int) else None
    run_passed = (run_exit == 0) if run_exit is not None else None

    texts = registry.build_texts_raw(repo)
    combined = "\n".join(texts)

    error_quotes: List[str] = []
    non_empty_lines: List[str] = []
    for txt in texts:
        for raw_line in txt.splitlines():
            line = normalize_whitespace(raw_line)
            if not line:
                continue
            non_empty_lines.append(line)
            if (
                _ERROR_LINE_RE.search(line)
                and not _BENIGN_ZERO_FAIL_RE.search(line)
                and line[:140] not in error_quotes
            ):
                error_quotes.append(line[:140])

    observed_tests: Optional[int] = None
    observed_failures: Optional[int] = None

    if m := _UNITTEST_RE.search(combined):
        observed_tests = int(m.group(1))
        observed_failures = 0 if "OK" in combined else None
    elif m := _JAVA_TEST_RE.search(combined):
        passed = int(m.group(1))
        failed = int(m.group(2))
        observed_tests = passed + failed
        observed_failures = failed
    elif (mp := _NODE_TEST_PASS_RE.search(combined)) and (mf := _NODE_TEST_FAIL_RE.search(combined)):
        passed = int(mp.group(1))
        failed = int(mf.group(1))
        observed_tests = passed + failed
        observed_failures = failed
    elif m := re.search(r"\b(\d+)\s+failed,\s+(\d+)\s+passed\b", combined):
        observed_failures = int(m.group(1))
        observed_tests = observed_failures + int(m.group(2))
    elif m := _PYTEST_RE.search(combined):
        passed = int(m.group(1))
        failed = int(m.group(2)) if m.group(2) else 0
        observed_tests = passed + failed
        observed_failures = failed

    summary_quote = error_quotes[0] if error_quotes else (non_empty_lines[0][:140] if non_empty_lines else None)

    return BuildForensics(
        repo=repo,
        build_status=status,
        build_exit_code=build_exit,
        run_exit_code=run_exit,
        run_passed=run_passed,
        observed_test_count=observed_tests,
        observed_test_failures=observed_failures,
        error_quotes=error_quotes[:5],
        summary_quote=summary_quote,
    )
