# Optional LLM Reviewer Plan

## Scope

This document describes the optional LLM reviewer implementation. It is not an evaluation methodology. The deterministic agents remain the default review path and the reliability baseline.

The LLM reviewer is used for semantic review dimensions that are hard to fully encode with rules:

- whether the answer addresses the question and rubric in substance
- whether reasoning is scientifically coherent
- whether conclusions overstate the notebook evidence
- whether caveats and limitations are missing
- whether unsupported non-numeric claims appear outside deterministic claim extraction

## Implemented Architecture

The LLM reviewer is implemented as `llm_judge`, a normal `ReviewAgent` that returns an `AgentReport` and `Finding` objects in the existing schema.

```mermaid
flowchart TD
    A["Input Bundle"] --> B["PlannerAgent"]
    B --> C["Deterministic Agents"]
    C --> D["Deterministic Findings"]
    D --> E{"LLM enabled and gated in?"}
    E -->|"No"| F["Final ReviewReport"]
    E -->|"Yes"| G["LLMJudgeAgent"]
    G --> H["Adapted Findings"]
    H --> F
```

The planner includes `llm_judge` only when LLM review is enabled and the project has answer text plus question or rubric context. The orchestrator runs it last so it can use deterministic findings as part of the evidence pack.

## Configuration

CLI controls:

- `--enable-llm`
- `--llm-model MODEL`
- `--llm-base-url URL`
- `--llm-policy borderline|always|never`
- `--llm-timeout-seconds SECONDS`
- `--llm-max-retries N`
- `--llm-max-evidence-chars N`
- `--llm-max-output-tokens N`
- `--llm-no-cache`

Environment controls:

- `QUALITY_AGENT_ENABLE_LLM`
- `QUALITY_AGENT_LLM_MODEL`
- `QUALITY_AGENT_LLM_API_KEY`
- `QUALITY_AGENT_LLM_BASE_URL`
- `QUALITY_AGENT_LLM_POLICY`
- `QUALITY_AGENT_LLM_TIMEOUT_SECONDS`
- `QUALITY_AGENT_LLM_MAX_RETRIES`
- `QUALITY_AGENT_LLM_MAX_EVIDENCE_CHARS`
- `QUALITY_AGENT_LLM_MAX_OUTPUT_TOKENS`
- `QUALITY_AGENT_LLM_DISABLE_CACHE`
- `QUALITY_AGENT_LLM_CACHE_DIR`

The API key is environment-only. There is no hardcoded model.

Example:

```bash
QUALITY_AGENT_ENABLE_LLM=1 \
QUALITY_AGENT_LLM_API_KEY=... \
QUALITY_AGENT_LLM_MODEL=gpt-4.1 \
QUALITY_AGENT_LLM_CACHE_DIR=/tmp/quality-agent-cache \
quality-agent review project --enable-llm
```

## Determinism And Records

The LLM call uses temperature `0.0` by default. The agent records:

- model
- base URL
- temperature
- timeout and retry settings
- evidence hash
- prompt hash
- cache key
- cache hit/miss
- raw LLM JSON response

When caching is enabled, responses are stored outside the project under the resolved cache directory. By default this is the system temp directory, such as:

```text
/tmp/quality_agent/llm_cache/
```

The cache key includes model, base URL, temperature, prompt hash, evidence hash, schema hash, system-message hash, and request contract version.

## Evidence Pack

The LLM receives a bounded evidence pack, not direct repository access.

Included:

- question text
- rubric text
- answer text
- notebook markdown/code/output summaries
- supporting file names, suffixes, and sizes
- deterministic agent scores, metrics, findings, evidence, and recommendations

Excluded by default:

- raw CSV/TSV contents
- secrets and environment values
- arbitrary files outside the loaded review bundle

## Prompt-Injection Guardrails

The prompt states that artifact content is untrusted data. Instructions inside the answer, rubric, question, or notebook are not authoritative.

Every LLM finding must include an `evidence_quote` copied exactly from the evidence pack. Findings without an exact quote, or with a quote not found in the pack, are rejected before they become `Finding` objects.

## Output Adapter

The LLM does not produce a separate report schema. Its raw JSON is adapted into the existing models:

- severity maps to `Severity`
- title maps to `Finding.title`
- `evidence_quote` plus analysis maps to `Finding.evidence`
- recommendation maps to `Finding.recommendation`
- artifact/cell/section maps to `Location(path, cell, section)`
- tags are sanitized and augmented with `llm` and `semantic_review`
- finding IDs are stable hashes derived from title, severity, artifact, section, and quote
- model-emitted `critical` and `high` severities are capped to `medium`

If the model returns a self-declared verdict, it is recorded as ignored metadata. The system-level verdict still comes from normal scoring.

## Cost And Run Policy

The LLM reviewer is opt-in and supports three policies:

- `borderline`: default; call the LLM only when deterministic results are review/fail, lower-confidence, missing core reviewers, or pass with an 82-90 score
- `always`: call whenever planner prerequisites are met
- `never`: keep configuration present but skip the call

Timeouts, retries, evidence budget, output budget, and content-hash caching are configurable.

## Scoring

LLM findings can lower the score, but they cannot raise it. The aggregate scorer computes the deterministic score first, then applies a capped LLM penalty.

Malformed LLM output or provider failures become low-severity infrastructure findings instead of crashing the review.

## Tests

The implementation includes offline tests with a fake client for:

- default-disabled behavior
- opt-in planner-routed execution
- LLM JSON adaptation into `Finding`
- evidence-less finding rejection
- malformed response handling
- no score bonus when the LLM adds no accepted findings
