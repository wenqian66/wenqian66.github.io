# Configure assembly explorer

## Implemented behavior

The Configure stage opens an interactive, offline example when selected manually. A single canvas keeps the inputs, engine configuration and Helm values in view. Selecting a source or a YAML scalar highlights its route and opens its details. A path such as `config.EXTRA_ARGS[1]` identifies the field in the generated values object. YAML line numbers and scalar coordinates come from each fixture's exact serializer output.

The historical Configure presentation is available under **Recorded arguments**, including the observed command, argument provenance, missing artifacts and recheck explanation. Automatic recorded replay enters this tab. Opening Explore pauses an active recording. Resuming the recording or leaving Configure unmounts the explorer. The recording data, other five stages, approval boundary and Deploy timeline retain their original evidence.

## Source and fixture coverage

| Example | Verified context | Behavior |
|---|---|---|
| Base configuration only | 4096, 8192 | The resolver accepts the empty proposal list. The plan keeps its Base fields and all six per-model arguments. |
| Validated Expert addition | 4096, 8192 | Synthetic model-card evidence requires string content. The production digest-keyed schema accepts `--chat-template-content-format=string`. It appears once, after the six Base entries in `config.EXTRA_ARGS`. |
| Conflicting context | 4096 | Expert proposes 8192. The resolver returns `plan_conflict` because `--max-model-len` belongs to the plan. This happens before capacity rechecking. The driver readiness gate returns `CONFIG_NEEDS_REVIEW`. Playback terminates at Expert validation with no final plan, values or YAML. |

The fixture uses a synthetic model, revision and worker, with vLLM 0.29.0 in explicit profiling mode. It makes no estimate of deployment capacity. The harness ran the deterministic backend functions using local schema data, synthetic quoted evidence and temporary resolver caches. It compared each generated YAML document with its values object. The driver readiness gate was confirmed by source inspection. The complete per-operation mapping and reproduction command are in [the source contract](source-contract.md).

| Visible transformation | Source |
|---|---|
| Plan fields to ordered Base arguments | `DeployPlan`, `build_engine_args` |
| Proposed setting to disposition | `resolve_expert_args`, `_record_error`, `_validate_records` |
| Accepted setting to combined plan | `apply_expert_args` requires ready status and no pending recheck. Required extras are deduplicated in insertion order. |
| Combined plan to values | `gen_vllm` rebuilds Base arguments, filters chart-managed host and port, then appends safe extras. The model maps to `config.MODEL`; the served alias has its own flag. |
| Values to YAML | `generate` calls the engine generator, checks secrets, and serializes one mapping. Source metadata is attached to scalar spans alongside the YAML. |

## Playback and selection

A React reducer owns the selected fixture, step, selection and playback state. Play schedules one two-second timeout per step. Manual steps interrupt the clock. The timeout carries its example identity and expected next step. Pause settles movement, and restart clears selection. Replacing a fixture resets state and replaces the canvas while retaining the selectors. A blocking fixture disables unreachable steps.

Each transfer uses a 540 ms Web Animation between measured endpoints. At the writing step the transfer passes through the values-object path to the serialized scalar. Resize and contained scrolling update the selected SVG trace and settle active motion. Effect cleanup cancels handles, removes transient labels and releases observers and listeners. Narrow screens use local selection and field updates. Reduced-motion mode keeps the same step sequence without spatial travel.

## Focused automated verification

| Check | Result |
|---|---|
| `npm test -- src/components/deployment/ConfigureExplorer.test.tsx src/components/DeploymentWalkthrough.test.tsx` | 25 passed across the two selected files. Assertions cover exact arguments and YAML, scalar ownership, conflict termination, variant changes, timers, transfers, reduced motion, recording isolation and stage exits. |
| `npm run check` | Astro and TypeScript completed with zero errors, warnings and hints. |
| Offline capture with backend `.venv/bin/python -B` followed by `cmp` | All five cases reproduced the checked-in fixture bytes. Each successful case parsed as exactly one document equal to the values dictionary. |
| Exact index verification | The same focused tests and Astro check run in the isolated checkout populated from the reviewed cached patch. Only installed dependencies are copied across. Exact tree and patch comparisons are recorded in the backup receipt. |

## Browser observations

The local AI Infra route was exercised through the in-app browser.

- At 1280 × 850, the three regions appeared side by side. Play advanced through assembly and stopped on YAML. The model ID and 4096-token value moved from their inputs during the Base step. Pause held that step.
- Selecting Context highlighted its source, `--max-model-len=4096`, the values path and the matching YAML entry. Selecting the seventh argument in YAML showed the Expert format setting, evidence check and acceptance.
- Changing examples during playback returned to Inputs. Playing the conflict stopped on step three with **Generation blocked** and disabled combination and YAML controls.
- Arrow Right selected Recorded arguments and Home returned to Explore. At 390 × 844 the three regions shared a left edge and appeared in processing order. The page and viewport widths both measured 390 px. Enter on the 8192-token YAML fragment selected the Base context and displayed its transformation.

## Changed files

- `docs/audits/deployment-config-explainer/capture_fixtures.py`
- `docs/audits/deployment-config-explainer/source-contract.md`
- `docs/audits/deployment-config-explainer/implementation-report.md`
- `src/components/DeploymentWalkthrough.tsx`
- `src/components/DeploymentWalkthrough.test.tsx`
- `src/components/deployment/ConfigurationCanvas.tsx`
- `src/components/deployment/ConfigureExplorer.tsx`
- `src/components/deployment/ConfigureExplorer.test.tsx`
- `src/components/deployment/YamlPreview.tsx`
- `src/components/deployment/configure.css`
- `src/data/configurationExamples.ts`
- `src/data/configurationCaptures.json`

## Repository preservation and staging

| Repository | Initial branch and HEAD | Initial index | Working tree at start |
|---|---|---|---|
| Frontend | `main` at `c25c5c8c38ec1de17b44609973de457460956396` | Empty staged diff | One modified tracked file and three untracked files. All are outside the task. |
| Backend | `feat/measured-engine-selection` at `35dbf0d20dba8bd761fb30077d07d714780032e7` | Empty staged diff | 24 modified tracked files and 59 untracked files. Used read-only. |

The external preservation directory is `/var/folders/4t/w05mrsdn0r9d85szm0g3kg740000gn/T/configure-assembly-jf917uf2`. Its `frontend/` and `backend/` directories contain the initial HEAD, branch, porcelain status, untracked inventory, existing stash references and binary staged/unstaged patches. Neither repository had mixed staged/unstaged paths. Both edited frontend files were clean at entry.

<details>
<summary>Initial file states and existing stash references</summary>

### Frontend

```text
 M src/components/fit/canvas/KvCanvas.tsx
?? .claude/launch.json
?? docs/fit-calculator/frontend-behavior.md
?? src/components/fit/canvas/KvCanvas.test.tsx
stash@{0} a4e0f175f978712b1eeee5c836f5a3b16088b736 On (no branch): task-backup: fit-status-and-missing-value-display frontend 2026-12-12
stash@{1} c17e9164c0595eefd8a0653b2b3cf5661bafa967 On (no branch): task-backup: weights-runtime-fallback-display frontend 2026-12-12
```

### Backend

```text
 M agent/driver.py
 M fit_service/bundle.py
 M fit_service/estimator.py
 M fit_service/tests/test_estimator.py
 M fit_service/tests/test_recurrent_integration.py
 M local_engine_validation.py
 M tests/test_config_generator.py
 M tests/test_driver_e2e_quantization.py
 M tests/test_driver_round15.py
 M tests/test_engine_args.py
 M tests/test_engine_runtime.py
 M tests/test_muse_glimmer_nl.py
 M tests/test_quantized_weight.py
 M tests/test_runtime_weight.py
 M tests/test_runtime_weight_propagation.py
 M tests/test_sandbox.py
 M tests/test_vllm_attention_backend.py
 M tests/test_vllm_kv_adapter_ownership.py
 M tests/test_vram_pipeline.py
 M tools/config_generator.py
 M tools/engine_args.py
 M tools/engine_runtime.py
 M tools/memory_adapters/vllm.py
 M vram-calculation-flowcharts.md
?? docs/audits/activation-lower-bound-current-state/report.md
?? docs/audits/agent-vllm-launch-and-env-cli/report.md
?? docs/audits/capacity-lower-bound-cleanup-scope/report.md
?? docs/audits/cli-kv-reestimation-evidence.md
?? docs/audits/deployment-yaml-generation/report.md
?? docs/audits/fit-calculator-documentation-investigation/report.md
?? docs/audits/fit-decision-policy-audit.md
?? docs/audits/g14-current-state/report.md
?? docs/audits/gemma4-kv-qwen38-metadata/report.md
?? docs/audits/gemma4-post-unification-routing/fix-report.md
?? docs/audits/gemma4-post-unification-routing/report.md
?? docs/audits/hf-config-provenance/consumer_matrix.csv
?? docs/audits/hf-config-provenance/field_matrix.csv
?? docs/audits/hf-config-provenance/model_evidence.csv
?? docs/audits/hf-config-provenance/report.md
?? docs/audits/hf-config-provenance/source_manifest.md
?? docs/audits/kv-layout-guard/report.md
?? docs/audits/linear-backend-agent-environment/report.md
?? docs/audits/linear-backend-weight-flow/report.md
?? docs/audits/precise-accounting-inventory.md
?? docs/audits/qwen38-metadata-concurrency/fix-report.md
?? docs/audits/schema-environment-contract/report.md
?? docs/audits/ssm-state-and-weight-aggregation-audit.md
?? docs/audits/task-b-current-state-audit.md
?? docs/audits/vllm-v029-v035/audit-report-and-minimal-plan.md
?? docs/audits/vllm-v029-v035/checks/render_launch_config.py
?? docs/audits/vllm-v029-v035/checks/validate_dispatch_plan.py
?? docs/audits/vllm-v029-v035/code-reuse-and-schema-dispatch-plan.md
?? docs/audits/vllm-v029-v035/compatibility-matrix.md
?? docs/audits/vllm-v029-v035/evidence/backend-selection-findings.md
?? docs/audits/vllm-v029-v035/evidence/cli-schema-findings.md
?? docs/audits/vllm-v029-v035/evidence/flag-surface-diff.md
?? docs/audits/vllm-v029-v035/evidence/kv-cache-findings.md
?? docs/audits/vllm-v029-v035/evidence/render-check/report.json
?? docs/audits/vllm-v029-v035/evidence/runtime-instrumentation-findings.md
?? docs/audits/vllm-v029-v035/parameter-and-extraction-matrix.md
?? docs/audits/vllm-v029-v035/source-manifest.md
?? docs/audits/website-backend-image-environment/report.md
?? docs/audits/website-path-coverage/minimal-validation-plan.md
?? docs/audits/website-path-coverage/path-matrix.md
?? docs/audits/website-path-coverage/report.md
?? docs/audits/weights-paths-and-aggregation-audit.md
?? docs/fit-calculator/overview.md
?? docs/fit-calculator/presentation-10min.md
?? docs/fit-service/api-and-ui-contract.md
?? docs/fit-service/architecture.md
?? fit_service/tests/test_gemma4_kv_routing.py
?? fit_service/tests/test_hub_auth.py
?? fit_service/tests/test_language_model_only.py
?? fit_service/tests/test_metadata_concurrency.py
?? fit_service/tests/test_params_b_bundle.py
?? fit_service/tests/test_precise_accounting.py
?? fit_service/tests/test_processor_config.py
?? tests/test_expert_field_parsing.py
?? tests/test_kv_physical_layout.py
?? tests/test_language_model_only.py
?? tests/test_params_b.py
?? tests/test_vllm_multimodal.py
?? tests/test_vllm_recurrent_state_dtype.py
stash@{0} c40b4da62e1bfd1cd458068d3fe71ac083b1e852 On (no branch): task-backup: capacity-lower-bound-minimal-cleanup final 2026-12-13
stash@{1} e61e55a9798a8949461820a9d45ba8191c84bf39 On (no branch): task-backup: capacity-lower-bound-minimal-cleanup 2026-12-13
stash@{2} d0885ac077c46d05d57bf78bda7f73d6ceb9a368 On (no branch): task-backup: fit-status-and-missing-value-display backend final 2026-12-12
stash@{3} 5c58fe7efec6250847344a8f84c4d1f1a49242fd On (no branch): task-backup: fit-status-and-missing-value-display backend 2026-12-12
stash@{4} 56c3ce5191247cdc2085cdd1efd2501c18e0f710 On (no branch): task-backup: weights-runtime-fallback-display backend 2026-12-12
stash@{5} 2d2e5813b478826abc4edebb0ca06423e3519428 WIP on feat/measured-engine-selection: 8306b63 update docs
stash@{6} bcf535d9c158469fa53188945ae801178dad2208 On feat/measured-engine-selection: partial phase 1+2 from previous session
```

</details>

The frontend index contains the twelve task paths above. **Pre-existing staged entries included by a plain commit: none.** The active working tree keeps the changes present for review.

The reviewed binary patch is `reviewed.patch` in the external preservation directory. It is applied to the recorded frontend HEAD in a local isolated checkout with its own index. Git creates a stash from that package. Its complete tree, index-parent tree, base parent and binary patch are checked against the active staged package, including new files. The active stash list stores it under `task-backup: deployment-config-explainer frontend 2026-12-14`. The immutable object ID, patch hash and verified tree ID are written to [the external backup receipt](/var/folders/4t/w05mrsdn0r9d85szm0g3kg740000gn/T/configure-assembly-jf917uf2/stash-receipt.txt). Keeping the object ID outside the package allows the stash to contain this exact report.

The backend working-tree hashes for all 348 tracked/untracked files, its byte-level index hash, both binary diffs, untracked inventory, branch, HEAD and existing stash references matched the initial captures. The backend index SHA-256 is `0467b02120d47e19b50fb558381e966b996f5c61b7f09f75746bc5fe7942dd83`.

## Limits

Coverage ends at serialization of per-model vLLM values. The examples cover two fixed contexts, one non-resource-changing Expert addition and one ownership conflict. Resource-changing trials, other engines, Helm rendering, manifest checks, cluster actions and runtime inference are outside this demonstration. Historical intermediate artifacts remain unavailable.
