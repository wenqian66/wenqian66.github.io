# Configure source contract

These examples start at a synthetic vLLM deployment plan. The reference is the backend working tree at HEAD `35dbf0d20dba8bd761fb30077d07d714780032e7`, including its local edits. The preceding investigation is in the backend at `docs/audits/deployment-yaml-generation/report.md`. The historical Qwen startup log supplies none of the example outputs.

| Visual operation | Source symbol | Input | Output | Relevant validation or rejection behavior |
|---|---|---|---|---|
| Set Base inputs | `agent/driver.py::run` constructs `tools/config_generator.py::DeployPlan` | Resolved config/artifact identity, selected engine and node, effective runtime fields | Plan with revision, context, topology and chart settings | `DeployPlan.__post_init__` checks pinned SHA shape and matching vLLM config/artifact identities. Fixture values are explicit, not the result of planning or capacity estimation. |
| Build Base arguments | `tools/engine_args.py::build_engine_args`, `_vllm_engine_args`, `effective_config_value` | Plan and any effective overrides | Ordered current-argument dictionary, including served alias, host and port | Requires a served name. Complete KV evidence gates the exact-byte flag. Examples use explicit profiling mode with a utilization budget. |
| Check a proposal | `tools/expert_args_resolver.py::resolve_expert_args`, `_validate_records`, `_record_error`, `_result` | Current args, records, quoted evidence and digest-keyed schema | Validated required/optional records, unresolved items, capacity changes and readiness | Checks verbatim evidence, schema choices, plan ownership, special allowlist and conflicts. A same-valued existing special setting can be dropped. These fixtures exercise an empty proposal, a required string-format choice, and a plan-owned flag. |
| Gate resource changes | `_is_resource_changing`, `agent/driver.py::run` trial-plan branch | A validated change in `requires_capacity_recheck` | Trial configuration and deterministic capacity/placement decision | Unsupported changes or insufficient capacity stop the driver. None of these fixtures reaches this branch. The context proposal fails ownership first. |
| Stop a conflict | `_record_error`, `resolve_expert_args`, readiness gates in `run` before `apply_expert_args` | Expert requests 8192 while Base context is 4096 | `plan_conflict`, `needs-review`, `deployment_ready=False`; driver outcome `CONFIG_NEEDS_REVIEW` | The resolver rejects any Expert assignment of this plan-owned name. The driver returns before application or generation. |
| Combine contributions | `tools/expert_args_resolver.py::apply_expert_args`, `_partition_by_requirement` | Ready resolution and plan | Fresh plan with required vLLM entries in `extra_launch_flags` | Rejects unready or pending-recheck resolutions. Existing extras precede required additions. Exact rendered duplicates collapse in first-seen order. Optional records stay out of launch arguments. |
| Construct Helm values | `tools/config_generator.py::gen_vllm`, `_format_vllm_arg`, `split_extra_launch_flags`, `_image_override` | Combined plan | Per-model values dictionary with model, ordered argument list, node, ingress and image | Rebuilds Base args, applies profile/precise-KV rules, filters chart-managed flags and appends safe extras. Validates context, topology, pinned image and outstanding capacity changes. The vLLM chart's deployment template places MODEL after serve and supplies host/port. |
| Serialize one document | `tools/config_generator.py::generate`; caller `tools/chart_verifier.py::generate_config_output` | Final vLLM render plan | Two header comments and one YAML mapping | Calls the engine generator and checks for plaintext secrets before ordered block-style YAML dumping. The fixture stops at this boundary. Helm rendering and manifest checks follow in the driver. |

## Offline capture

`capture_fixtures.py` calls the real plan constructor, argument builder, public resolver cache-replay path, application function, engine generator and serializer. It injects synthetic model-card text in place of remote evidence collection, seeds a separate temporary cache for each case, uses the local production v0.29.0 schema, and asserts that the model-call path was never reached. The temporary cache contains the raw proposals for revalidation. No schema, allowlist, ownership or capacity rule is patched.

| Case | Contexts | Input and observed output |
|---|---|---|
| Base only | 4096, 8192 | Empty cache record list resolves ready. Applying it keeps the six per-model Base arguments. The two chart-managed listener arguments stay in the current-args dictionary. |
| Accepted addition | 4096, 8192 | A synthetic model card says the template requires string message content. The required `--chat-template-content-format=string` record matches the quote, the special-parameter list and a real schema choice. No capacity change is returned. The seventh list entry is the accepted setting. |
| Context conflict | 4096 | The synthetic proposal requests `--max-model-len=8192`. The resolver returns the ownership failure and no capacity change. The harness retains the failure and skips the generator. |

The model identifier, revision, worker, input constraints and requirement are synthetic. The image pin and parameter schema are real. Each ready capture includes the values object and exact serializer text, checked with `safe_load_all` for one matching document. Scalar coordinates come from that document's YAML node marks. The two context choices are independent captures.

From the backend root, this command reproduces the dataset outside the repository. Compare its stdout with the frontend file `src/data/configurationCaptures.json`.

```sh
.venv/bin/python -B /Users/wenqian/Desktop/projects/personal-website/docs/audits/deployment-config-explainer/capture_fixtures.py > /tmp/configuration-captures.json
```
