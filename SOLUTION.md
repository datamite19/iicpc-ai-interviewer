AI Interviewer — Technical Solution
Let me begin by starting the technical implementation of this project as follows:

1. Overview
The AI Interviewer is an evidence-grounded technical assessment system that I built to analyze candidate projects, generates relevant interview questions, evaluates candidate responses and produces structured assessments and rankings.

The solution supports two operating modes:
- Copilot mode, in which a human interviewer can use AI-generated suggestions.
- AI-only mode, in which the system conducts the interview through its question-selection mechanism.
The application implements the official IICPC harness interface and supports local language-model inference.
2. System Architecture
```mermaid
flowchart TD
    A[Candidate Inputs] --> B[Repository Analysis]
    B --> C[Evidence Registry]
    C --> D[Adaptive Question Selection]
    D --> E[Candidate Response]
    E --> F[Local LLM Assessment]
    F --> G[Deterministic Validation]
    G --> H[Interview State]
    H --> D
    H --> I[Final Report]
    I --> J[Candidate Ranking]
```
Each module has a distinct responsibility, allowing repository analysis, model inference, validation and ranking to be tested independently.
3. Input Processing
The system receives candidate materials through the official harness.

These materials may include:
- Candidate information and resume claims.
- Source-code repositories.
- Repository history.
- Project execution and build information.
- Job-description requirements.
- Interview questions and candidate responses.
Candidate information is processed to identify projects, technical claims and relevant areas of investigation.
4. Repository Analysis and Forensics
The repository-analysis component identifies source files, tests and relevant implementation details.

The forensics component examines available Git history, including contribution patterns and commit information.

These observations help prioritize technical questions and identify claims that require further verification.

Commit ownership and repository history are not used as conclusive proof of personal authorship.
5. Evidence Registry
The evidence registry maintains references to information available for candidate assessment.

Evidence can include source-code excerpts, repository information, candidate statements and interview answers.

Each assessment is intended to remain traceable to its relevant project and conversation context.

The evidence-binding component verifies whether a proposed citation resolves to the available evidence and satisfies the required scope.
6. Official Interview Interface
The application exposes the seven methods required by the official harness.
Method	Responsibility
start	Initialize candidate analysis and prepare the interview
suggest	Generate the next interview question
asked	Record the question actually asked
record	Process and evaluate a candidate answer
notes	Return current verified, contradicted and unclear observations
report	Generate the final structured report
rank	Compare candidate reports against the job requirements
The system respects the official ten-question maximum.
7. Question Selection
Question selection uses candidate project information, job-description relevance and previous interview observations.

The interviewer attempts to probe different aspects of technical competence, including:
- Ownership and project contribution.
- Behavioral understanding.
- Implementation mechanisms.
- Design reasoning and trade-offs.
- Adaptation to new constraints.
- Job-related technical requirements.
Follow-up questions can be used when an answer provides insufficient information to establish understanding.
8. Language Model Configuration
The application uses Qwen2.5-Coder-7B-Instruct for local assessment and question-generation tasks.
Parameter	Configuration
Model family	Qwen2.5-Coder-7B-Instruct
Model format	GGUF
Quantization	Q5_K_M
Model size	Approximately 5.44 GB
Context length	4096
Configured maximum output tokens	384
Seed	42
GPU layers	-1, configured for full offload
GPU	Single Tesla T4
CUDA runtime	13.0
Inference library	llama-cpp-python 0.3.37
The exact model is identified by its repository, immutable revision and SHA-256 checksum.

Model revision:

13fb94bfda8c8cf22497dc57b78f391a9acb426a

Model checksum:

586844eac4d6d6321689f0192c8aa8e69cd8625974a5cc2d925b1a03366e4d16
9. Structured Model Inference
The language model generates structured responses for assessment tasks.

These responses may include:
- Technical outcome.
- Understanding level.
- Assessment rationale.
- Supporting evidence references.
- Candidate answer quotations.
- Relevant source-code quotations.
- Suggested follow-up questions.
The use of structured output allows model responses to be processed programmatically and checked against expected schemas.
10. Deterministic Validation
The deterministic validation layer acts as a safeguard between model generation and final assessment.

It checks:
- Response structure.
- Evidence identifier validity.
- Project and conversation scope.
- Exact quotation support.
- Required evidence types.
- Consistency with assessment requirements.
Invalid or unsupported assessments are rejected or handled conservatively.

This architecture reduces dependence on unrestricted model outputs, although it cannot guarantee complete semantic correctness.
11. Scoring and Authorship Assessment
The system aggregates validated interview observations into structured reports.

Assessment considers demonstrated understanding, ownership-related evidence, design reasoning and job-description requirements.

Authorship-related outcomes may remain inconclusive when the evidence is insufficient.

The system does not treat the existence of repository files, Git commit counts or a single correct interview answer as definitive proof of authorship.
12. Candidate Ranking
The ranking component compares candidate reports against job-description requirements.

The implementation uses deterministic ranking logic to improve reproducibility and provide traceable evaluation criteria.

Ranking effectiveness has not yet been independently validated against expert human judgments.
13. Security and Failure Handling
Candidate inputs and repository contents are treated as potentially untrusted.

The system includes safeguards intended to address prompt injection, malformed model outputs, invalid citations and unsupported assessment claims.

When model generation fails or produces an unacceptable response, deterministic fallback behavior allows the application to continue conservatively.

Fallback use is recorded separately and should not be interpreted as successful model reasoning.
14. Repository Structure
Path	Purpose
copilot.py	Official harness entry point
src/analysis/	Source-code analysis
src/forensics/	Repository inspection
src/evidence/	Evidence registration
src/interview/	Interview workflow and assessment
src/llm/	Model client, prompts and evidence binding
src/security/	Input safeguards
src/reporting/	Structured report generation
src/ranking/	Candidate ranking
tests/	Automated regression tests
benchmarks/	Performance and evaluation utilities
notebooks/	Kaggle execution notebooks
models/	Model source information and checksums
doc/LATENCY.md	GPU latency measurements
15. Deployment
The submitted application supports the Kaggle T4 execution route.

The submission notebook is:

notebooks/kaggle_submission.ipynb

The notebook embeds the application source and official harness. Dependencies and model weights are staged during setup and verified before execution.

The Kaggle environment may provide two T4 GPUs, but the application restricts visibility to one GPU.

The notebook configures local model inference and offline-related environment flags after model staging. Independent network-level isolation was not established.

The official harness entry point is:
from harness import run
run(AIInterviewerCopilot())
The demonstrated successful Kaggle execution is saved Version 2.

Docker is an alternative configured deployment route, but its GPU execution has not been verified.
16. Testing and Performance
The release implementation passed 124 automated tests and 12 subtests.

All six official candidate datasets passed input validation.

The production opening-latency experiment completed six candidate preparation and suggestion profiles without recorded fallbacks or latency violations.
Metric	Result
Mean opening suggestion latency	3.7278965 seconds
Maximum opening suggestion latency	4.947415 seconds
Maximum preparation latency	37.804732 seconds
Opening questions returned	6/6
The historical experimental full GPU profile completed 24 cold interviews, although strict acceptance failed due to fallback events.

The final saved Kaggle Version 2 example execution reported exit code 0, zero harness problems and zero warnings.

Detailed measurements and their provenance are recorded separately in doc/LATENCY.md.
17. Reproducibility
Reproducibility is supported through:
- Pinned model revision.
- SHA-256 model verification.
- Fixed inference seed.
- Dependency version configuration.
- Deterministic assessment aggregation and ranking.
- Saved benchmark artifacts.
- Official harness validation.
Local deterministic reproducibility checks passed in both modes. The original experimental GPU profile also reported reproducible outputs.

Also, this does not establish that every future model execution or unseen assessment will produce identical results.
18. Known Limitations
The application remains a research-oriented prototype.

Its principal limitations include incomplete independent accuracy evaluation, imperfect semantic understanding, potential inference fallbacks and uncertainty in authorship assessment.

The successful official harness example establishes protocol and application compatibility for the demonstrated run rather than general assessment validity.
19. Conclusion
The AI Interviewer provides a functional technical interviewing architecture combining repository analysis, local language-model inference, evidence validation, conservative assessment and deterministic ranking.

The implementation demonstrates practical deployment on a single T4 GPU and provides a foundation for further research into reliable, explainable and evidence-grounded technical assessment.


I hope I could gather all my understanding of the project here to present it.


Thanks!
