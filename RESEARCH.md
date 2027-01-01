Evidence-Grounded AI Interviewer
1. Introduction
The increasing adoption of artificial intelligence in software development has introduced new challenges in evaluating technical candidates. A candidate may possess a well-developed GitHub repository or an impressive resume without necessarily demonstrating an equivalent level of technical understanding.

Conversely, the use of AI-assisted development tools does not automatically imply that a candidate lacks technical competence or meaningful contributions.

This project explores an evidence-grounded technical interviewing system that evaluates candidates through repository analysis, adaptive questioning and structured assessment of their responses.

The objective is not to detect AI-generated code conclusively, but to investigate whether candidates demonstrate an understanding of the implementation, technical decisions, trade-offs and potential adaptations of the projects they claim to have developed.
2. Problem Statement
Traditional technical interviews depend heavily on the interviewer's available time, technical expertise and ability to inspect a candidate's previous work.

An automated interviewer powered entirely by a Large Language Model introduces additional challenges:
- Hallucinated technical judgments.
- Unsupported authorship conclusions.
- Inconsistent candidate evaluations.
- Invalid or fabricated evidence references.
- Vulnerability to prompt injection.
- Computational and deployment constraints.
The proposed system addresses these challenges through a hybrid architecture combining LLM-based reasoning with deterministic evidence validation.
3. Research Objectives
The central research question is:

Can an evidence-grounded AI interviewer produce useful, traceable and reproducible technical assessments while reducing unsupported judgments and operating within limited computational resources?

The research objectives include:
1. Developing an adaptive interviewing mechanism grounded in candidate projects.
2. Connecting technical judgments to relevant repository and conversation evidence.
3. Distinguishing different depths of technical understanding.
4. Handling uncertain or insufficient evidence conservatively.
5. Providing reproducible reports and candidate rankings.
6. Supporting offline inference on a single NVIDIA Tesla T4 GPU.
4. Proposed Methodology
The system follows a hybrid methodology consisting of deterministic repository analysis, evidence retrieval, LLM-based assessment and rule-based validation.
4.1 Repository Analysis
Candidate repositories are inspected to identify source files, implementation details, tests, project structure and Git history.

Repository information is used to identify relevant technical areas and support the selection of interview questions.

Commit patterns and repository metadata are treated as supporting indicators rather than conclusive evidence of authorship. A single-author repository does not necessarily prove that the candidate independently developed every component.
4.2 Evidence-Grounded Reasoning
Instead of allowing the language model to produce unrestricted assessments, the system provides relevant source-code and conversation evidence.

Model-generated judgments must contain references to the available evidence. These references are subsequently checked against the evidence registry.

The approach is intended to reduce unsupported conclusions and improve the traceability of assessments.
4.3 Adaptive Interviewing
The interviewer selects questions based on candidate projects, job-description requirements, previous responses and areas requiring further investigation.

The intended progression covers behavioral understanding, implementation mechanisms, design trade-offs and adaptation to new constraints.

The interview is limited to the maximum number of questions prescribed by the official harness.
4.4 Semantic Validation
A structured model response is not automatically accepted as a valid assessment.

The validation layer checks response structure, evidence scope, quotation accuracy and consistency with the assessment requirements.

If the available evidence does not justify a technical or authorship judgment, the system can return an uncertain or inconclusive assessment.
5. Model Selection and Computational Design
I selected "Qwen2.5-Coder-7B-Instruct" as the local language model because its code-oriented design is relevant to technical assessment tasks.

The "Q5_K_M" quantized GGUF variant was used to reduce memory requirements and enable deployment on resource-constrained GPU hardware.

The model file is approximately 5.44 GB, quite huge though, haha.

Inference is performed using llama-cpp-python with CUDA acceleration. This design removes the need for external inference APIs during candidate interviews.

The model revision, checksum, inference seed and runtime configuration are pinned to improve reproducibility.

The selection of Qwen was primarily a practical engineering decision that I took. A systematic comparison against alternative models was not completed and therefore the selected model is not claimed to be universally superior.

6. Experimental Methodology
The implementation was evaluated using:
- Automated regression tests.
- Official harness validation.
- Candidate input validation.
- Repeated interview execution.
- Adversarial and malformed-response tests.
- Structured model-generation experiments.
- GPU latency and resource measurements.
- Focused positive-control experiments.
The testing process distinguished deterministic fallback execution from actual local-model inference.

This distinction is important because successful application execution does not necessarily establish the correctness of the underlying model assessment.
7. Technical Challenges and Experimental Iterations
7.1 GPU Runtime Compatibility
The initial experiments encountered compatibility issues between the installed llama-cpp-python package and Kaggle's CUDA environment.

An isolated CUDA 13.0-compatible installation was subsequently established using llama-cpp-python 0.3.37.

Successful initialization on a Tesla T4 confirmed that native GPU inference was available.
7.2 Structured Generation
The original structured-generation configuration experienced native execution failures.

An alternative generation grammar was investigated while retaining the original response-validation requirements. This separated generation constraints from semantic acceptance rules.

So, the dditional work addressed excessive response lengths, incomplete generations and timeouts.
7.3 Evidence Validation
Some generated assessments contained references that were present in the evidence registry but did not satisfy the required semantic or scope conditions.

The implementation introduced explicit evidence-binding instructions and conservative validation rather than relaxing acceptance requirements.
7.4 Model Download Reliability
A saved Kaggle execution encountered an interrupted model download.

A separate saved Kaggle execution successfully completed the official example interview.
8. Experimental Results
8.1 Local Validation
The release implementation recorded:
- 124 passing automated tests.
- 12 passing subtests.
- Six valid official sample candidate datasets.
- Reproducible local harness outputs in both interview modes.
The local reproducibility experiments used deterministic fallback. 
(They do not establish real-model assessment accuracy)

8.2 Historical Full GPU Experiment
The historical experimental T4 profile recorded:
Metric	Result
Candidate and mode profiles completed	12/12
Independent cold interviews	24/24
Total execution time	3426.661 seconds
Maximum reported preparation latency	50.051 seconds
Maximum reported non-start latency	18.0008 seconds
Ranking latency	0.000421 seconds
Peak sampled whole-device VRAM	5685 MiB
Peak process RSS	5631.09 MB
Harness problems	0
Harness warnings	0
Reported fallback events	28
The experiment completed within the reported timing limits and produced reproducible outputs.

However, strict acceptance failed because of the recorded fallback events. These results relate to an experimental implementation snapshot rather than the final submitted snapshot.
8.3 Production Opening-Latency Experiment
A focused experiment measured one cold preparation call and one opening suggestion per candidate using the verified production snapshot.
Candidate	Preparation (s)	Opening suggestion (s)
Candidate 01	36.983784	4.156580
Candidate 02	34.895862	4.947415
Candidate 03	37.804732	4.811132
Candidate 04	16.574077	0.000144
Candidate 05	35.631688	4.324285
Candidate 06	36.047990	4.127823
All six candidates returned opening questions without recorded fallbacks or latency violations.

The mean opening suggestion latency was 3.7278965 seconds, while the maximum was 4.947415 seconds.

Candidate 04 returned a near-instantaneous suggestion. A separate CPU replay indicated that the input guard and queued-question path could explain this result, although the original GPU artifact does not contain a dispatch trace confirming that explanation.

These measurements represent opening suggestions only and should not be interpreted as full-interview latency statistics or pure model-generation latency.
8.4 Positive-Control Experiment
A focused real-model experiment evaluated an answer concerning seeded random-number generation.

The model produced a correct assessment with valid scoped code and answer evidence and no inference fallback.

However, it assigned level 1 rather than the provisional expected level 2. This revealed a limitation in distinguishing behavioral knowledge from mechanism-level understanding.

The experiment is therefore recorded as a failed provisional level-2 control rather than a complete positive-control success.
8.5 Final Kaggle Rehearsal
The saved Kaggle Version 2 completed the official example interview in 4 minutes and 2 seconds.

The harness reported:
- Exit code: 0.
- Problems: 0.
- Warnings: 0.
The three candidate answers were placeholders. The interviewer returned an Inconclusive authorship verdict and zero validated technical judgments.

This execution demonstrates successful application and harness operation for the example, rather than verified assessment accuracy.
9. Limitations
The project has several important limitations.

Firstly, valid citations do not guarantee that a technical interpretation is correct.

Secondly, repository metadata and interview responses cannot conclusively establish historical authorship.

Thirdly, the current evaluation does not contain a completed independently labeled comparative study. General accuracy, precision, recall and ranking effectiveness therefore remain unverified.

Finally, full production validation across complete interviews and all operating modes remains incomplete.

These limitations distinguish demonstrated engineering reliability from broader scientific effectiveness.
10. Future Research
Future development may investigate:
- Structural and cross-file evidence retrieval.
- Operation-aware semantic validation.
- Contradiction detection.
- Information-gain-inspired question selection.
- Better discrimination between behavioral and mechanism-level understanding.
- Calibrated uncertainty estimation.
- Independently labeled evaluation datasets.
- Controlled baseline comparisons and ablation studies.
- Fairness and sensitivity analysis for candidate ranking.
A separate experimental development branch explored some of these directions, but its results are not treated as validated features of the submitted production implementation.
11. Personal Research and Learning Experience
I come from a background in Data Science and Business Analytics, with experience in statistical analysis, applied machine learning and data engineering. I entered this hackathon with more familiarity with data pipelines and statistical evaluation than with local LLM infrastructure. Working on the interviewer gave me an opportunity to learn about the relationship between model reasoning, software validation and uncertainty.

Initially, I underestimated the complexity of developing an AI interviewer. I expected the main challenge to be asking useful technical questions and generating responses. As development progressed, I began to appreciate that evaluating the supporting evidence was at least as important as generating an assessment. A technically plausible explanation can still be incorrect, and a reference to a real source-code line does not automatically justify the conclusion drawn from it.

The seeded random-number generation positive control illustrated this problem particularly well. The model recognized a correct explanation and returned scoped code and answer evidence without a fallback, yet assigned level 1 instead of the provisional level 2. This prompted further investigation into the distinction between behavioral knowledge and explaining an implementation mechanism. I learned why a lower-than-expected result should be examined rather than simply changing the acceptance criterion.

Another important learning experience was separating successful engineering tests from model accuracy. The passing local tests and completed official harness rehearsal were encouraging, but the earlier experimental GPU run still contained fallbacks. The measured latency results also did not prove that every assessment was correct. My statistical background gives me a useful framework for thinking about evidence, repeatability, false acceptance and uncertainty. These are areas I want to investigate more rigorously.

I extensively relied on ChatGPT and Codex for architectural guidance, code generation, debugging and explanations. My role included coordinating development, executing the experiments, troubleshooting the Kaggle environment and preserving measurements. I am still developing a deeper understanding of the implementation. If I had additional time, I would prioritize an independently reviewed comparison of direct model assessment and evidence-grounded assessment, rather than judging the project solely by the number of passing tests.
12. Conclusion
The project demonstrates the feasibility of combining local language-model inference with traceable evidence and deterministic validation for technical interviewing.

The observed results establish functional deployment, reproducible experimental behavior and competitive opening-call performance on a Tesla T4 GPU.

