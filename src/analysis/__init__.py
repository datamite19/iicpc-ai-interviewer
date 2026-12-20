"""Resume, job description, and source-vs-docs deterministic analysis."""

from .code_analyzer import (
    JDRequirement,
    ProjectAnalysis,
    ResumeProject,
    analyze_project_code,
    analyze_unlinked_project,
    extract_jd_requirements,
    match_resume_projects,
)

__all__ = [
    "JDRequirement",
    "ProjectAnalysis",
    "ResumeProject",
    "analyze_project_code",
    "analyze_unlinked_project",
    "extract_jd_requirements",
    "match_resume_projects",
]
