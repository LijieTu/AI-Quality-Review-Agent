# Quality Agent System Design

## Goals

Quality Agent reviews scientific answer packages before delivery. It is designed to catch:

- unsupported scientific claims
- answer/rubric mismatches
- missing or incomplete grading criteria
- notebook execution and reproducibility issues
- inconsistent numeric results between answer and notebook outputs
- thin or overstrong biological interpretation
- formatting and artifact completeness issues

The system favors deterministic, inspectable checks first, with optional notebook execution and LLM reviewers for deeper validation.

## Architecture

```mermaid
flowchart TD
    A["Project folder"] --> B["Artifact discovery"]
    B --> C["Notebook parser"]
    B --> D["Review context"]
    C --> D
    D --> E["Planner agent"]
    E --> F["Inventory agent"]
    E --> G["Notebook analyzer"]
    E --> H["Rubric reviewer"]
    E --> I["Answer quality agent"]
    E --> J["Consistency checker"]
    E --> K["Scientific verifier"]
    E --> Q["Optional notebook execution"]
    K --> V["Optional deterministic verifier"]
    E --> P["Optional LLM judge"]
    F --> L["Aggregation and scoring"]
    G --> L
    H --> L
    I --> L
    J --> L
    K --> L
    Q --> L
    V --> L
    P --> L
    E --> L
    L --> M["JSON report"]
    L --> N["Markdown report"]
    L --> O["CI exit code"]
```

## Workflow

1. Discover artifacts from a project directory or explicit CLI paths.
2. Load text artifacts and parse the notebook JSON.
3. Run the planner agent to infer task type, required checks, and the review route.
4. Run the planner-selected deterministic reviewer agents over the shared context.
5. If enabled, run `notebook_execution` against a temporary project copy.
6. If enabled, run deterministic verifier rules to refute known false-positive classes before scoring.
7. If enabled and gated in by policy, run `llm_judge` last over a bounded evidence pack plus deterministic findings.
8. Convert each issue into a structured finding with severity, confidence, evidence, recommendation, and location.
9. Aggregate active findings into an overall score, verdict, and confidence-aware triage decision.
10. Emit JSON for automation and Markdown for human triage.

## Agent Design

Each reviewer implements `ReviewAgent.review(bundle, notebook, notebook_error)`.

- `planner`: task typing, required-check selection, and specialist-agent selection consumed by the orchestrator.
- `inventory`: presence and completeness of required artifacts.
- `notebook`: notebook parseability, clean execution, execution order, error outputs, plots, data path references, and expected statistical signals.
- `notebook_execution`: optional temp-copy rerun using `nbclient`; reports runtime errors, timeouts, missing execution dependencies, copy-limit failures, and execution-environment unavailability without mutating submitted artifacts.
- `rubric`: point total, credit bands, scientific dimensions, threshold clarity, and reporting criteria.
- `answer`: coverage of the prompt and rubric, method description, group comparisons, direction of change, result listing, scan-friendly structure/formatting, and citation grounding.
- `consistency`: task-specific count extraction, generic scientific numeric claim extraction, and same-kind answer-to-notebook-output validation. External paper/study numbers are not treated as notebook-derived claims.
- `scientific`: domain-aware heuristics for statistical evidence, interpretation strength, and external-reference provenance.
- `verifier`: optional deterministic refutation pass. It can remove known false-positive findings from scoring while retaining an auditable `verification.refuted_findings` trail.
- `llm_judge`: optional OpenAI-compatible semantic reviewer. It treats reviewed artifacts as untrusted data, requires exact evidence quotes from the evidence pack, caps model-emitted high/critical severities to medium, maps raw JSON into existing `Finding` objects, records hashes/cache metadata, and cannot increase the deterministic score or override deterministic verdict authority.

The design is intentionally modular and uses custom orchestration. A production deployment can add retrieval verifiers, citation checkers, or model-voting judges without changing the report schema.

## Tradeoffs

- Deterministic checks are reproducible and cheap, but they cannot fully judge nuanced scientific truth.
- LLM checks can catch semantic issues, but they require calibration, cost controls, prompt-injection guardrails, and evidence validation against hallucinated review findings. The current optional reviewer is gated by policy, temperature-zero by default, cached outside the reviewed project, and rejected unless findings cite exact evidence quotes.
- Notebook execution is not performed by default, because executing arbitrary notebooks can be slow, unsafe, and environment-dependent. The default analyzer validates saved execution state and outputs. The opt-in execution reviewer reruns a copied project in temp storage and requires the `execute` optional dependencies.
- Claim extraction combines task-specific result-count patterns with generic scientific count and threshold patterns. Generic claims must match same-kind notebook claims, not just the same numeric value. Paper/study-attributed numbers are routed to citation/provenance checks. The extractor is broader than the sample GAHT dataset, but it remains conservative and should be expanded with domain-specific extractors for richer domains such as pathways, survival models, or molecular structures.
- Triage is separate from the pass/review/fail verdict. The report always includes `auto_pass`, `needs_human`, or `auto_fail`; only `--triage-exit-code` changes process exit behavior.
- The evaluation harness treats unlabeled emitted findings as neutral by default. Precision and calibration are computed only from audited `findings_present` and `findings_absent` labels.

## Failure Modes

- A notebook may have correct hidden state but stale saved outputs. The default agent flags non-monotonic execution and missing outputs; opt-in rerun validation catches runtime failures in the current environment but can still be limited by local kernel permissions and installed packages.
- A correct answer may be penalized if results are stored only in images or external files with no printed summary. The recommendation is to export machine-readable result tables.
- A poor answer may pass simple lexical coverage checks if it repeats keywords without correct reasoning. Generic numeric extraction also will not validate every possible number, such as arbitrary dates or identifiers. This is why the optional LLM reviewer remains gated, evidence-bounded, and subject to future calibration; retrieval reviewers can still be added for citation verification.
- Biomedical nomenclature is noisy. Protein-symbol checks are conservative and treated as low/medium severity unless they conflict with numeric outputs.
- A rubric can be valid while not following the assumed 100-point format. The system treats non-100 totals as low severity when explicitly stated.
- Verifier rules can hide real issues if enabled too broadly, so they start opt-in and should become default only after eval shows false-positive reduction without recall loss.

## Scaling Considerations

- Current implementation: planner-selected agents run sequentially in the local CLI.
- Pipeline-ready design: agents use isolated report contracts, so independent reviewers can be run in parallel when deployed as a service.
- Store parsed notebooks and extracted claims as reusable intermediate artifacts.
- Use JSON reports as immutable review records.
- Route critical/high findings to human review queues.
- Cache LLM reviews outside the reviewed artifact folder by model, prompt, evidence, schema, system message, and runtime settings when semantic reviewers are enabled.
- Shard large notebook and artifact parsing by project ID.

## Cost Optimization

- Use deterministic agents as the default gate.
- Trigger LLM review only for review/fail verdicts, lower-confidence passes, borderline pass scores, missing core reviewers, or explicit high-value submissions.
- Summarize notebooks into compact evidence packs before any model call.
- Prefer small models for rubric/format checks and reserve stronger models for scientific verification.
- Cache retrieval results and model judgments by content hash.

## Evaluation Methodology

Evaluate the system with a labeled corpus of answer packages:

- clean packages that should pass
- packages with notebook execution errors
- packages with numeric mismatches between answer and notebook
- packages with incomplete rubrics
- packages with unsupported external claims
- packages with missing result tables or figures

The in-repo benchmark manifest supports `findings_present`, `findings_absent`, and `findings_allowed`. Deterministic findings are matched by exact id plus optional evidence/tag/location constraints; content-hashed LLM findings are scored separately by semantic tags, artifact, severity bucket, and evidence regex. Track audited precision/recall/F1 by finding id, label, and agent, plus neutral unlabeled emissions and false-positive watchlist hits. Calibrate confidence with audited labels only, not neutral emissions.
