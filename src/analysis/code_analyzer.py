"""Deterministic parsers for resumes, JDs, and code-vs-docs repository inspection."""

import ast
from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Tuple

from src.evidence.registry import EvidenceRegistry, normalize_whitespace
from src.llm.evidence_binder import executable_line, terms
from src.forensics.repo_forensics import BuildForensics, RepoForensics


_BULLET_RE = re.compile(r"[-*\u2022][ \t]+(\S.*)")
_HEADING_RE = re.compile(r"(#+)[ \t]+(\S.*)")
_TITLE_END_RE = re.compile(r"\s+[-|\u2013\u2014]+(?:\s+|$)")
_UNCHECKED_TODO_RE = re.compile(r"^\s*[-*]\s+\[\s\]\s+(.+)$")
_CHECKED_TODO_RE = re.compile(r"^\s*[-*]\s+\[[xX]\]\s+(.+)$")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "using", "only",
    "your", "have", "each", "when", "what", "which", "about", "you", "can", "are",
    "built", "wrote", "added", "used", "own", "one", "two", "all", "not", "but",
})


@dataclass
class JDRequirement:
    """One concrete requirement extracted from job_description.md."""

    text: str
    quote: str
    tier: str  # "must_have", "nice_to_have", or "general"
    keywords: List[str]
    requirement_id: str = ""
    explicit: bool = True


@dataclass
class ResumeProject:
    """Project matched from resume text to a candidate repository."""

    name: str
    repo: Optional[str]
    claims: List[Tuple[str, str]]  # list of (clean_claim_text, exact_resume_line_quote)


@dataclass
class CodeUnit:
    """A parsed source or test file span on main."""

    path: str
    category: str  # "source", "test", "config_build", "docs", "other"
    line_count: int
    imports: List[str]
    symbols: List[str]
    summary_span: Tuple[int, int]


@dataclass
class ProjectAnalysis:
    """Complete deterministic analysis of one project."""

    name: str
    repo: Optional[str]
    overview: str
    relevance_text: str
    relevance_score: float
    build_status: str
    claims: List[Dict[str, object]]
    statements: List[Dict[str, object]]
    code_units: List[CodeUnit]
    readme_unchecked_todos: List[str]
    source_tokens: set
    primary_code_evidence: List[Dict[str, object]]
    forensics: Optional[RepoForensics] = None
    build: Optional[BuildForensics] = None


def _bullet_text(line: str) -> Optional[str]:
    m = _BULLET_RE.fullmatch(line.strip())
    return m.group(1) if m else None


def _collect_bullets(lines: List[str]) -> List[str]:
    items: List[str] = []
    wrapped = False
    for line in lines:
        if _bullet_text(line) is not None:
            items.append(line.strip())
            wrapped = True
        elif wrapped and line[:1] in (" ", "\t") and line.strip():
            items[-1] += " " + line.strip()
        else:
            wrapped = False
    return items


def _keywords(text: str) -> List[str]:
    tokens = re.findall(r"[A-Za-z0-9_+#.-]{2,}", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) >= 2]


_REQ_HEADING_PREFIXES = ("requirements", "qualifications", "what we look for", "skills required")
_TODO_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(?:todo|to-do|roadmap|planned|future|upcoming)\b", re.I)


def extract_jd_requirements(jd_text: str) -> List[JDRequirement]:
    """Extract stable, deduplicated requirements from list and prose formats."""
    lines = jd_text.splitlines()
    reqs: List[JDRequirement] = []
    in_req = False
    req_level = 99
    current_tier = "general"
    section_lines: List[Tuple[str, str]] = []
    has_req_heading = False

    for line in lines:
        stripped = line.strip()
        heading = _HEADING_RE.fullmatch(stripped)
        if heading:
            lvl = len(heading.group(1))
            title = heading.group(2).lower()
            if in_req and lvl <= req_level:
                in_req = False
            if not in_req and any(title.startswith(p) for p in _REQ_HEADING_PREFIXES):
                in_req = True
                req_level = lvl
                has_req_heading = True
                current_tier = "general"
            continue
        if in_req:
            low = stripped.lower()
            if low.startswith("must have"):
                current_tier = "must_have"
            elif low.startswith("nice to have"):
                current_tier = "nice_to_have"
            else:
                section_lines.append((line, current_tier))

    if not has_req_heading:
        section_lines = [(line, "general") for line in lines]
        has_req_heading = True

    # Preserve tier per bullet
    buf_lines: List[str] = []
    buf_tiers: List[str] = []
    buf_explicit: List[bool] = []
    wrapped = False
    for raw_line, tier in section_lines:
        bullet = _bullet_text(raw_line)
        numbered = re.match(r"^\s*\d+[.)]\s+(\S.*)$", raw_line)
        if bullet is not None or numbered:
            item_text = bullet or numbered.group(1)
            item_tier = tier
            if re.search(r"\b(must|required|minimum|essential|mandatory)\b", item_text, re.I):
                item_tier = "must_have"
            elif re.search(r"\b(preferred|desirable|nice to have|bonus)\b", item_text, re.I):
                item_tier = "nice_to_have"
            buf_lines.append(raw_line.strip())
            buf_tiers.append(item_tier)
            buf_explicit.append(True)
            wrapped = True
        elif wrapped and raw_line[:1] in (" ", "\t") and raw_line.strip():
            buf_lines[-1] += " " + raw_line.strip()
        else:
            wrapped = False
            # Prose is a requirement when it expresses a qualification or
            # responsibility. Keep exact source text for evidence validation.
            prose = raw_line.strip()
            if len(_keywords(prose)) >= 3 and not _HEADING_RE.fullmatch(prose):
                inferred_tier = tier
                if re.search(r"\b(must|required|minimum|essential|mandatory)\b", prose, re.I):
                    inferred_tier = "must_have"
                elif re.search(r"\b(preferred|desirable|nice to have|bonus)\b", prose, re.I):
                    inferred_tier = "nice_to_have"
                buf_lines.append(prose)
                buf_tiers.append(inferred_tier)
                buf_explicit.append(bool(re.search(
                    r"\b(must|required|essential|mandatory|should|need to|expected to|responsible for|"
                    r"experience|proficient|qualification|ability to|candidates? will)\b",
                    prose, re.I,
                )))

    seen = {}
    for raw_b, tier, explicit in zip(buf_lines, buf_tiers, buf_explicit):
        clean = _bullet_text(raw_b) or re.sub(r"^\s*\d+[.)]\s+", "", raw_b)
        clean = normalize_whitespace(clean)
        key = " ".join(w.strip(".-") for w in _keywords(clean)
                       if w not in {"must", "required", "minimum", "essential", "mandatory",
                                    "preferred", "desirable", "bonus"})
        if not key:
            continue
        if key in seen:
            old = reqs[seen[key]]
            priority = {"general": 0, "nice_to_have": 1, "must_have": 2}
            if priority.get(tier, 0) > priority.get(old.tier, 0):
                old.tier = tier
            old.explicit = old.explicit or explicit
            continue
        seen[key] = len(reqs)
        reqs.append(JDRequirement(text=clean, quote=raw_b, tier=tier,
                                  keywords=_keywords(clean), requirement_id=f"R{len(reqs)+1}",
                                  explicit=explicit))
    return reqs


_SECTION_HEADER_RE = re.compile(r"^(?:EDUCATION|SKILLS|PROJECTS|EXPERIENCE|WORK EXPERIENCE|ACHIEVEMENTS|ACTIVITIES|CERTIFICATIONS|PUBLICATIONS)\b")


def match_resume_projects(resume_text: str, repos: List[Dict[str, str]]) -> List[ResumeProject]:
    """Match resume project sections to supplied repos and detect unlinked resume projects."""
    lines = resume_text.splitlines()
    matched: List[ResumeProject] = []
    used_names: set = set()
    claimed_line_indices: set = set()

    for repo in repos:
        url = repo.get("url", "")
        bare_url = re.sub(r"^https?://", "", url)
        url_re = re.compile(
            r"(?:" + re.escape(url) + r"|" + re.escape(bare_url) + r")(?![\w-])"
        )
        found_idx: Optional[int] = None
        match_start = 0
        for idx, line in enumerate(lines):
            m = url_re.search(line)
            if m:
                found_idx = idx
                match_start = m.start()
                break

        if found_idx is None:
            name_re = re.compile(r"\b" + re.escape(repo["name"]) + r"\b", re.I)
            for idx, line in enumerate(lines):
                if idx > 1 and name_re.search(line):
                    found_idx = idx
                    match_start = 0
                    break

        if found_idx is not None:
            claimed_line_indices.add(found_idx)
            title = lines[found_idx][:match_start].strip()
            if not title and found_idx > 0:
                title = lines[found_idx - 1].strip()
                claimed_line_indices.add(found_idx - 1)
            name = _TITLE_END_RE.split(title)[0].strip(" \t:(") or repo["name"]
            below: List[str] = []
            for offset, following in enumerate(lines[found_idx + 1 :], 1):
                is_wrapped = bool(below) and following[:1] in (" ", "\t") and bool(following.strip())
                if _bullet_text(following) is None and not is_wrapped:
                    if not following.strip() and not below:
                        continue
                    break
                below.append(following)
                claimed_line_indices.add(found_idx + offset)
            raw_bullets = _collect_bullets(below)
            claims = [(_bullet_text(b) or b, b) for b in raw_bullets]
        else:
            name = repo["name"]
            claims = []

        while name in used_names:
            name = f"{name} ({repo['name']})"
        used_names.add(name)
        matched.append(ResumeProject(name=name, repo=repo["name"], claims=claims))

    # Detect additional projects listed under PROJECTS section without a supplied repository
    in_projects = False
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if _SECTION_HEADER_RE.match(stripped):
            in_projects = stripped.startswith("PROJECTS")
            idx += 1
            continue
        if in_projects and idx not in claimed_line_indices and stripped and _bullet_text(lines[idx]) is None:
            # Skip standalone URL lines already handled or stray dates
            if not re.match(r"^https?://", stripped):
                proj_title = _TITLE_END_RE.split(stripped)[0].strip(" \t:(")
                below = []
                j = idx + 1
                while j < len(lines):
                    if j in claimed_line_indices:
                        break
                    nxt = lines[j]
                    if _SECTION_HEADER_RE.match(nxt.strip()):
                        break
                    if re.match(r"^https?://", nxt.strip()) and not below:
                        j += 1
                        continue
                    is_wrapped = bool(below) and nxt[:1] in (" ", "\t") and bool(nxt.strip())
                    if _bullet_text(nxt) is None and not is_wrapped:
                        if not nxt.strip() and not below:
                            j += 1
                            continue
                        break
                    below.append(nxt)
                    j += 1
                if below and proj_title:
                    raw_bullets = _collect_bullets(below)
                    claims = [(_bullet_text(b) or b, b) for b in raw_bullets]
                    while proj_title in used_names:
                        proj_title = f"{proj_title} (no-repo)"
                    used_names.add(proj_title)
                    matched.append(ResumeProject(name=proj_title, repo=None, claims=claims))
                    idx = j
                    continue
        idx += 1

    return matched


def _classify_path(path: str) -> str:
    low = path.lower()
    name = low.rsplit("/", 1)[-1]
    if (
        low.startswith("test")
        or "/test" in low
        or "/__tests__/" in low
        or name.startswith("test_")
        or name in ("tests.py", "test.py")
        or name.endswith(("_test.py", "_test.go", "test.java", "tests.java"))
        or ".test." in name
        or ".spec." in name
        or "testrunner" in name
    ):
        return "test"
    if low.endswith((".md", ".txt", ".rst")) or name in ("license", "copying"):
        return "docs"
    if (
        name in (
            "makefile",
            "dockerfile",
            "package.json",
            "requirements.txt",
            "pyproject.toml",
            "build.sh",
            "cmakelists.txt",
            "go.mod",
            "cargo.toml",
            "pom.xml",
            "build.gradle",
            "build.gradle.kts",
        )
        or name.endswith((".json", ".yml", ".yaml", ".toml", ".sql"))
    ):
        return "config_build"
    if low.endswith((".py", ".js", ".ts", ".java", ".c", ".cpp", ".cc", ".h", ".hpp", ".go", ".rs")):
        return "source"
    return "other"


def _extract_symbols(rel_path: str, content: str) -> Tuple[List[str], List[str]]:
    imports: List[str] = []
    symbols: List[str] = []
    low = rel_path.lower()

    if low.endswith(".py"):
        try:
            tree = ast.parse(content)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)
                elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.append(node.name)
            return imports, symbols
        except SyntaxError:
            pass

    for line in content.splitlines():
        s = line.strip()
        if m := re.match(r"^(?:import|from)\s+([A-Za-z0-9_.*]+)", s):
            imports.append(m.group(1))
        elif m := re.match(r'^#include\s+[<"]([^>"]+)[>"]', s):
            imports.append(m.group(1))
        elif m := re.match(r"^(?:export\s+)?(?:async\s+)?function\s+([A-Za-z0-9_]+)", s):
            symbols.append(m.group(1))
        elif m := re.match(r"^(?:public|private|protected)?\s*(?:class|interface|struct|enum)\s+([A-Za-z0-9_]+)", s):
            symbols.append(m.group(1))

    return imports, symbols


_GENERIC_CLAIM_WORDS = frozenset({
    "python", "java", "javascript", "typescript", "node", "nodejs", "cpp", "golang", "rust",
    "code", "file", "files", "unit", "test", "tests", "testing", "app", "application",
    "project", "tool", "system", "data", "build", "built", "run", "running", "layer",
    "mode", "api", "json", "http", "web", "service", "services", "basic", "simple",
    "fast", "full", "new", "custom", "local", "core", "main", "clean", "modular",
    "support", "supports", "features", "feature", "implemented", "created", "designed",
    "developed", "added", "wrote", "also", "without", "using", "across", "multiple",
})

_SPECIFIC_TECH_TOKENS = frozenset({
    "raft", "paxos", "redis", "memcached", "graphql", "grpc", "kafka", "rabbitmq",
    "kubernetes", "k8s", "docker", "postgres", "postgresql", "mysql", "mongodb",
    "dynamodb", "cassandra", "elasticsearch", "spark", "flink", "airflow", "celery",
    "prometheus", "grafana", "terraform", "ansible", "oauth", "oauth2", "jwt",
    "websocket", "websockets", "webrtc", "pytorch", "tensorflow", "keras", "cuda",
    "scikit", "xgboost", "react", "nextjs", "angular", "vue", "django", "flask", "fastapi",
})


def _keyword_in_text(kw: str, token_set: set, blob_lower: str) -> bool:
    if re.fullmatch(r"[a-z0-9_]+", kw):
        return kw in token_set
    return kw in blob_lower


def claim_category(text: str) -> str:
    """Classify a claim for evidence policy; this is routing, never a verdict."""
    low = text.lower()
    if re.search(r"\b(owned|ownership|authored|personally|contributed|led|developed by me)\b", low):
        return "ownership"
    if re.search(r"\b(\d+(?:\.\d+)?\s*(?:ms|seconds?|%|x|requests|qps|users)|latency|throughput|benchmark|performance)\b", low):
        return "quantitative"
    if re.search(r"\b(tests?|test suite|coverage|passed|passing|validated)\b", low):
        return "testing"
    if re.search(r"\b(build|compiled|deployed|ran successfully|execution|executed)\b", low):
        return "execution"
    if re.search(r"\b(architecture|service|backend|frontend|database|pipeline|microservice|layer)\b", low):
        return "architecture"
    if re.search(r"\b(algorithm|fixed.?step|timestep|seeded|randomness|replay|sorting|search|consensus|cache)\b", low):
        return "algorithm"
    if re.search(r"\b(implemented|integrated|built|feature|functionality|supports)\b", low):
        return "feature"
    return "technology"


def _claim_support_lines(claim: str, text: str, category: str) -> List[int]:
    """Return precise candidate lines that satisfy category-specific cues.

    Token overlap only retrieves candidates. Promotion requires semantic-shaped
    structural cues below; it does not establish entailment or authorship.
    """
    lines = text.splitlines()
    low = claim.lower()
    cues = {
        "algorithm": (r"\b(step|tick|accumulator|dt|delta|seed|random|rng|replay|algorithm|sort|search|consensus|cache)\b",),
        "feature": (r"\b(def|function|class|return|route|handler|create|update|process|implement|execute)\b",),
        "architecture": (r"\b(class|def|function|router|service|repository|controller|client|server|database|queue)\b",),
        "technology": (r"\b(import|from|require|dependency|dependencies|version|package|install)\b",
                       r"\b[A-Za-z0-9_.-]+\s*(?:==|>=|<=|~=|:)",),
    }.get(category, ())
    words = terms(claim)
    candidates = []
    for i, line in enumerate(lines, 1):
        clean = line.strip()
        if not executable_line(clean):
            continue
        line_words = terms(clean)
        if not words.intersection(line_words):
            continue
        if cues and not any(re.search(cue, clean, re.I) for cue in cues):
            continue
        candidates.append(i)
    # Algorithm claims require multiple distinct implementation lines, not a
    # comment/import or a single lexical coincidence.
    if category == "algorithm" and len(candidates) < 2:
        return []
    return candidates[:3]


def _verify_claim_deterministically(
    claim_text: str,
    source_tokens: set,
    source_blob_lower: str,
    readme_todos: List[str],
    code_units: List[CodeUnit],
    forensics: RepoForensics,
    build: Optional[BuildForensics],
    registry: EvidenceRegistry,
    repo_name: str,
    resume_quote: str,
) -> Tuple[str, List[Dict[str, object]]]:
    """Conservative claim verification separating source code from README TODOs."""
    ev: List[Dict[str, object]] = []
    r_ev = registry.make_resume_evidence(resume_quote)
    if r_ev:
        ev.append(r_ev)

    claim_kws = _keywords(claim_text)
    claim_kw_set = set(re.findall(r"[a-z0-9_]+", claim_text.lower())) - _GENERIC_CLAIM_WORDS
    # 1. Check explicit unchecked TODO contradiction (e.g., technology claimed as built but listed as [ ] TODO and absent in source)
    for todo in readme_todos:
        todo_kws = set(re.findall(r"[a-z0-9_]+", todo.lower())) - _GENERIC_CLAIM_WORDS
        overlap = claim_kw_set & todo_kws
        distinctive = [w for w in overlap if not _keyword_in_text(w, source_tokens, source_blob_lower)]
        if distinctive and len(overlap) >= 2:
            # Cite the README TODO lines as code evidence + resume quote
            for unit in code_units:
                if unit.path.lower().endswith(("readme.md", "todo.md")):
                    blob = registry.read_blob(repo_name, unit.path)
                    for ln_no, ln in enumerate(blob.splitlines(), 1):
                        if todo[:30].lower() in normalize_whitespace(ln).lower():
                            c_ev = registry.make_code_evidence(repo_name, unit.path, ln_no, ln_no)
                            if c_ev:
                                ev.append(c_ev)
                            break
            filtered = registry.filter_valid(ev)
            # A roadmap item is not conclusive proof that a resume claim is
            # false: it may be stale or refer to a partial implementation.
            # Keep the exact citation as a probe and continue checking direct
            # evidence such as a numeric result in a test log.

    category = claim_category(claim_text)
    # 2. Check test claims only against a parsed test result, not package commands.
    test_claim_m = re.search(r"\b(\d+)\s+(?:[A-Za-z0-9_.-]+\s+){0,2}tests?\b", claim_text, re.I)
    if category == "testing" and test_claim_m and build and build.observed_test_count is not None:
        claimed_n = int(test_claim_m.group(1))
        count_quote = next((line for txt in registry.build_texts_raw(repo_name)
                            for line in txt.splitlines() if re.search(
                                r"\b(?:Ran\s+\d+\s+tests?|\d+\s+(?:passed|failed)|#\s*pass\s+\d+)\b", line, re.I
                            )), None)
        b_ev = registry.make_build_evidence(repo_name, count_quote) if count_quote else None
        if b_ev:
            ev.append(b_ev)
            filtered = registry.filter_valid(ev)
            if claimed_n != build.observed_test_count:
                return "contradicted", filtered
            if build.observed_test_failures and re.search(
                r"\b(all|passed|successful|passing)\b", claim_text, re.I
            ):
                return "contradicted", filtered
            if re.search(r"\b" + str(claimed_n) + r"\b", count_quote):
                return "verified", filtered

    # 3. Guard against false verification when a specific named technology is absent from source/config
    named_tech = {w for w in claim_kw_set if w in _SPECIFIC_TECH_TOKENS}
    missing_tech = [t for t in named_tech if not _keyword_in_text(t, source_tokens, source_blob_lower)]
    if missing_tech:
        return "unverifiable", registry.filter_valid(ev)

    # Build/execution claims can only be verified by direct logs. A successful
    # build says nothing about who wrote the code.
    if category in ("ownership", "quantitative", "testing", "execution"):
        return "unverifiable", registry.filter_valid(ev)

    best = []
    for unit in code_units:
        if unit.category != "source":
            continue
        line_nums = _claim_support_lines(claim_text, registry.read_blob(repo_name, unit.path), category)
        if line_nums:
            best.append((unit.path, line_nums))
    # Technology presence is verified only by dependency manifests, never an
    # import statement. Feature/algorithm support remains conservative and
    # multiple cues are required to avoid arbitrary token matches.
    if category == "technology":
        manifests = [u for u in code_units if u.category == "config_build" and
                     u.path.lower().endswith(("pyproject.toml", "requirements.txt", "package.json", "go.mod", "cargo.toml"))]
        needle = next((w for w in terms(claim_text) if len(w) > 3), "")
        best = [(u.path, _claim_support_lines(claim_text, registry.read_blob(repo_name, u.path), "technology"))
                for u in manifests if needle and needle in registry.read_blob(repo_name, u.path).lower()]
        best = [(p, nums) for p, nums in best if nums]
    if best and category in ("feature", "algorithm", "architecture", "technology"):
        # Category support is intentionally only a candidate; model judgments
        # are separately checked against these same category rules.
        if category in ("feature", "architecture") and len(best[0][1]) < 1:
            return "unverifiable", registry.filter_valid(ev)
        for path, line_nums in best[:2]:
            for line_no in line_nums:
                citation = registry.make_code_evidence(repo_name, path, line_no, line_no)
                if citation:
                    ev.append(citation)
        return "unverifiable", registry.filter_valid(ev)

    return "unverifiable", registry.filter_valid(ev)


def analyze_project_code(
    resume_project: ResumeProject,
    forensics: RepoForensics,
    build: Optional[BuildForensics],
    jd_reqs: List[JDRequirement],
    registry: EvidenceRegistry,
) -> ProjectAnalysis:
    """Inspect source/test/doc files on main and align with resume & JD."""
    repo = forensics.repo
    paths = registry.repo_files(repo)
    code_units: List[CodeUnit] = []
    readme_todos: List[str] = []
    source_tokens: set = set()
    source_chunks: List[str] = []

    for rel in paths:
        cat = _classify_path(rel)
        blob = registry.read_blob(repo, rel)
        lcount = registry.line_count(repo, rel)
        imports, symbols = _extract_symbols(rel, blob) if cat in ("source", "test") else ([], [])
        span = (1, min(max(lcount, 1), 25)) if lcount > 0 else (1, 1)
        code_units.append(CodeUnit(
            path=rel,
            category=cat,
            line_count=lcount,
            imports=imports,
            symbols=symbols,
            summary_span=span,
        ))
        if cat == "docs" and rel.lower().endswith(("readme.md", "todo.md")):
            in_todo_section = rel.lower().endswith("todo.md")
            for line in blob.splitlines():
                if _HEADING_RE.fullmatch(line.strip()):
                    in_todo_section = bool(_TODO_HEADING_RE.match(line))
                    continue
                if m := _UNCHECKED_TODO_RE.match(line):
                    readme_todos.append(normalize_whitespace(m.group(1)))
                elif in_todo_section and (bt := _bullet_text(line)) is not None:
                    readme_todos.append(normalize_whitespace(bt))
        elif cat in ("source", "test", "config_build"):
            source_chunks.append(blob.lower())
            source_tokens.update(re.findall(r"[a-z0-9_]+", blob.lower()))

    source_blob_lower = "\n".join(source_chunks)

    # Primary evidence anchors (commit + first source/readme code span)
    primary_ev: List[Dict[str, object]] = []
    if forensics.head_sha:
        cm_ev = registry.make_commit_evidence(repo, forensics.head_sha)
        if cm_ev:
            primary_ev.append(cm_ev)

    prioritized_units = sorted(
        [u for u in code_units if u.line_count > 0],
        key=lambda u: (0 if u.category == "source" else 1 if u.category == "config_build" else 2, u.path),
    )
    if prioritized_units:
        u0 = prioritized_units[0]
        c_ev = registry.make_code_evidence(repo, u0.path, 1, min(u0.line_count, 10))
        if c_ev:
            primary_ev.append(c_ev)

    # Verify claims
    claim_entries: List[Dict[str, object]] = []
    for clean_claim, raw_quote in resume_project.claims:
        status, c_ev = _verify_claim_deterministically(
            clean_claim, source_tokens, source_blob_lower, readme_todos,
            code_units, forensics, build, registry, repo, raw_quote,
        )
        claim_entries.append({"claim": clean_claim, "status": status, "evidence": c_ev})

    # Compute JD relevance score strictly from source/test/config tokens + commit/build facts
    req_matches = 0
    matched_req_labels: List[str] = []
    for req in jd_reqs:
        hits = sum(1 for kw in set(req.keywords) if kw in source_tokens or kw in source_blob_lower)
        if hits >= 2 or (len(req.keywords) <= 2 and hits >= 1):
            req_matches += 1
            matched_req_labels.append(req.text.split(":", 1)[0][:40])
    rel_score = round(req_matches / max(len(jd_reqs), 1), 3)
    if matched_req_labels:
        rel_text = f"Matches {req_matches}/{len(jd_reqs)} JD requirements in source/config ({', '.join(matched_req_labels[:3])})."
    else:
        rel_text = f"Low direct overlap with JD requirements ({req_matches}/{len(jd_reqs)} matched in source code)."

    # Build source-cited statements for brief
    statements: List[Dict[str, object]] = []
    if forensics.head_sha:
        cm_ev = registry.make_commit_evidence(repo, forensics.head_sha)
        if cm_ev:
            author_desc = (
                f"{len(forensics.authors)} authors ({forensics.candidate_commit_count}/{forensics.total_commits} commits match candidate)"
                if forensics.is_multi_author
                else f"single author ({forensics.total_commits} commits over {forensics.active_span_days} day(s))"
            )
            statements.append({
                "text": f"Branch main has {forensics.total_commits} commit(s) ({author_desc}); HEAD is {forensics.head_sha[:10]}.",
                "evidence": [cm_ev],
            })

    src_count = sum(1 for u in code_units if u.category == "source")
    test_count = sum(1 for u in code_units if u.category == "test")
    if prioritized_units:
        u0 = prioritized_units[0]
        c_ev = registry.make_code_evidence(repo, u0.path, 1, min(u0.line_count, 10))
        if c_ev:
            statements.append({
                "text": f"Repository contains {len(paths)} files on main ({src_count} source, {test_count} test); entry inspected at {u0.path}.",
                "evidence": registry.filter_valid([c_ev] + primary_ev[:1]),
            })

    if build is not None:
        b_ev = registry.make_build_evidence(repo, build.summary_quote)
        if b_ev:
            run_part = (
                f"run exit code {build.run_exit_code}"
                if build.run_exit_code is not None
                else "not executed because build failed"
            )
            statements.append({
                "text": f"Build status is {build.build_status} (build exit code {build.build_exit_code}; {run_part}).",
                "evidence": [b_ev],
            })

    if readme_todos:
        for u in code_units:
            if u.path.lower().endswith(("readme.md", "todo.md")) and u.line_count > 0:
                c_ev = registry.make_code_evidence(repo, u.path, 1, u.line_count)
                if c_ev:
                    statements.append({
                        "text": f"{u.path} lists {len(readme_todos)} unchecked/planned TODO item(s), indicating unimplemented roadmap features.",
                        "evidence": [c_ev],
                    })
                break

    overview = (
        f"Repository {repo} has {src_count} source file(s), {test_count} test file(s), "
        f"and {forensics.total_commits} commit(s) on main."
    )

    return ProjectAnalysis(
        name=resume_project.name,
        repo=repo,
        overview=overview,
        relevance_text=rel_text,
        relevance_score=rel_score,
        build_status=build.build_status if build else "unknown",
        claims=claim_entries,
        statements=statements,
        code_units=code_units,
        readme_unchecked_todos=readme_todos,
        source_tokens=source_tokens,
        primary_code_evidence=registry.filter_valid(primary_ev),
        forensics=forensics,
        build=build,
    )


def analyze_unlinked_project(
    resume_project: ResumeProject,
    jd_reqs: List[JDRequirement],
    registry: EvidenceRegistry,
) -> ProjectAnalysis:
    """Build conservative analysis for a resume project without a supplied repository."""
    claim_entries: List[Dict[str, object]] = []
    claim_text_all = " ".join(c for c, _q in resume_project.claims).lower()
    for clean_claim, raw_quote in resume_project.claims:
        r_ev = registry.make_resume_evidence(raw_quote)
        claim_entries.append({
            "claim": clean_claim,
            "status": "unverifiable",
            "evidence": [r_ev] if r_ev else [],
        })

    req_matches = sum(
        1 for req in jd_reqs
        if sum(1 for kw in set(req.keywords) if kw in claim_text_all) >= 2
    )
    rel_score = round(0.5 * (req_matches / max(len(jd_reqs), 1)), 3)
    return ProjectAnalysis(
        name=resume_project.name,
        repo=None,
        overview="Project listed in resume without a supplied repository; cannot verify code or build.",
        relevance_text=f"Resume-only overlap with {req_matches}/{len(jd_reqs)} JD requirement(s); unverified.",
        relevance_score=rel_score,
        build_status="unknown",
        claims=claim_entries,
        statements=[],
        code_units=[],
        readme_unchecked_todos=[],
        source_tokens=set(),
        primary_code_evidence=[],
        forensics=None,
        build=None,
    )
