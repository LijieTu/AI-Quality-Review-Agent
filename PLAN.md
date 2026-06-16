# Quality Agent Plan

## Purpose

Build a scientific quality-review agent that helps reviewers validate answer packages before delivery. The agent should identify notebook execution problems, unsupported claims, answer/rubric mismatches, missing rubric criteria, reproducibility issues, and formatting gaps.

## Current Baseline

The repo now contains a runnable offline-first implementation:

- CLI: `quality-agent review`
- Artifact discovery for `answer.txt`, `rubric.txt`, `question.txt`, notebooks, and support files
- A planner agent that infers task type, required checks, and the specialist agents to run
- Modular reviewers for inventory, notebook quality, rubric quality, answer quality, consistency, and scientific interpretation
- Optional planner-routed notebook execution reviewer that reruns a temp project copy with `nbclient`
- Optional planner-routed LLM semantic reviewer with evidence-quote validation, out-of-project hash caching, capped severities, and capped scoring impact
- Evaluation harness with curated fixtures, neutral unlabeled emissions, audited precision/recall/F1, and calibration profile output
- Confidence-aware triage in every report, with opt-in triage exit codes
- Opt-in deterministic verifier rules for known false-positive classes
- JSON and Markdown reports with severity, confidence, evidence, and recommendations
- Unit tests for claim extraction and end-to-end consistency checks
- Sample reports generated against the provided take-home project

## High-Level Workflow

1. **Collect inputs**
   Discover or accept explicit paths for answer, rubric, prompt/question, notebook, and support artifacts.

2. **Parse artifacts**
   Load text files, parse notebook JSON, collect code cells, execution status, outputs, errors, figures, and referenced files.

3. **Plan the review**
   Infer the scientific task type, determine required checks, and select the specialist agents for the orchestrator to run.

4. **Run specialist reviewers**
   Each planner-selected reviewer checks one quality dimension and emits structured findings.

5. **Cross-check claims**
   Extract numeric/result claims from the answer and compare them against notebook execution outputs.

6. **Optionally execute the notebook**
   If enabled, copy the project to a temporary mirror and rerun the copied notebook without mutating the submitted project.

7. **Optionally verify findings**
   If enabled, refute known deterministic false positives before scoring while preserving an audit trail.

8. **Optionally run LLM semantic review**
   If enabled and gated in by policy, run `llm_judge` after deterministic agents over a bounded evidence pack.

9. **Aggregate results**
   Combine active findings into a verdict, overall score, confidence score, triage decision, JSON report, and Markdown review.

10. **Route for action**
   Use severity, score, calibrated confidence, and triage to decide whether the package auto-passes, needs human review, or auto-fails.

## Reviewer Modules

- **Planner agent**: infers task type, required validations, and planned specialist agents that the orchestrator consumes.
- **Inventory reviewer**: verifies required files exist.
- **Notebook analyzer**: checks parsing, execution counts, error outputs, stale execution order, missing data references, statistics, and visualization signals.
- **Notebook execution reviewer**: optional rerun check that copies the project to a temp mirror, executes the copied notebook with `nbclient`, and reports runtime errors, timeouts, missing execution dependencies, or copy-limit failures.
- **Rubric reviewer**: checks scoring clarity, major dimensions, credit bands, and statistical thresholds.
- **Answer reviewer**: checks prompt coverage, method details, result direction, overlap reporting, result listing, scan-friendly structure/formatting, and citation grounding.
- **Consistency checker**: compares task-specific result counts and generic scientific count/threshold claims with same-kind notebook outputs. Paper/study-attributed numbers are treated as external-reference claims rather than notebook-derived results.
- **Scientific verifier**: flags thin interpretation, overstrong claims, and ungrounded study comparisons.
- **LLM judge**: optional semantic reviewer that runs last, treats artifacts as untrusted data, requires exact evidence quotes, adapts raw model output into normal findings, caps model-emitted high/critical severities, and cannot raise the deterministic score or override deterministic verdict authority.
- **Deterministic verifier**: optional refutation pass for known false-positive patterns such as assay/platform tokens and generated figure outputs.
- **Evaluation harness**: benchmark runner that scores audited expected-present and expected-absent findings while keeping unlisted emissions neutral by default.

## Near-Term Improvements

- Add a result-table extractor for CSV/TSV outputs so the agent can validate full protein lists, not just summary counts.
- Add richer domain-specific extractors for biomarker, pathway, and differential-expression tasks.
- Expand the curated benchmark corpus with more labeled historical packages.
- Add configurable score thresholds and policy profiles for strict versus advisory review.
- Promote verifier rules to default only after eval confirms lower false positives without recall regression.

## Production Roadmap

- Run independent reviewers in parallel. The current CLI runner is sequential, but the agent/report contracts are designed for pipeline execution.
- Store parsed artifacts and report JSON by content hash.
- Add a review dashboard or queue for high/critical findings.
- Calibrate severity, confidence, triage, and score thresholds against human reviewer labels.
- Add retrieval-backed citation verification for scientific claims.
- Use deterministic reviewers as a cheap first pass and route only ambiguous/high-risk cases to LLM reviewers.

## Success Criteria

- The agent catches notebook execution errors and stale outputs before delivery.
- Notebook-derived scientific result counts, measured-feature counts, and statistical thresholds in answers match same-kind notebook evidence or are flagged; paper/study-attributed numeric claims are routed to citation/provenance review.
- Rubrics are complete enough for consistent grading.
- Findings are actionable, evidence-backed, and not overly noisy.
- The system is runnable locally and can also fit into CI or a review pipeline.
