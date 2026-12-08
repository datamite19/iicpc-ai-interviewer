"""Resume, job description, and source-vs-docs deterministic analysis."""

from .code_analyzer import (
    JDRequirement,
    ProjectAnalysis,
    ResumeProject,
    analyze_project_code,
    extract_jd_requirements,
    match_resume_projects,
)

__all__ = [
    "JDRequirement",
    "ProjectAnalysis",
    "ResumeProject",
    "analyze_project_code",
    "extract_jd_requirements",
    "match_resume_projects",
]
