# Fit Calculator weight storage and recurrent-cache visualization

December 14, 2026

Ordinary weight pages now explain the counted subtotal from model-wide records. AWQ and GPTQ open on the runtime modules that produced their estimates. Qwen FP8 exposes both its counted non-module storage and the unresolved modules. Recurrent-cache views show the allocator candidate, the website's exclusion reason, and the physical groups that produced the candidate. All eight live requests returned the same component accounting, counted totals and fit result before and after the repair.

## Repository state and capture conditions

| Repository | Initial branch and HEAD | Initial index and working tree |
|---|---|---|
| personal-website | `main` at `24056288854ed60fa639bda03a4288f05d772164` | Empty index. Unstaged shared-pool interaction work in `KvCanvas.tsx`. Three untracked files covered launch settings, frontend behavior notes and a KV test. Six earlier stashes. |
| ai_infra_agent | `feat/measured-engine-selection` at `35dbf0d20dba8bd761fb30077d07d714780032e7` | 559 staged walkthrough paths, 24 unstaged tracked paths, 59 untracked paths and nine earlier stashes. Existing work included model admission, estimator guards, tests and workspace accounting in the vLLM adapter. |

The initial HEAD, branch, porcelain status, staged and unstaged names, untracked names, stash IDs, separate binary patches for index and working tree, and original dirty and untracked file contents were saved externally before editing. The local preservation directory is `/private/tmp/fit-viz-repair-1797258946997/{frontend,backend}`. The complete 559-path index inventory is included with this report. [Initial backend index](pre-existing-backend-index.txt)

The baseline used the running local website and fit service. Each estimate used 80 GiB available (85,899,345,920 B), 4,096 tokens and four concurrent requests on `a100-80gb-single`, CC 8.0, TP/PP/EP 1/1/1. The engine profile was `vllm-0.29.0-c2914767`, image `sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1`, source `98dff2a81d747d1dba01a47f939f48c3526d4206`. The profile records a source-parsed schema and `environment_verified=false`. The website sent both batch-invariant and Marlin input dtype controls as `default` and omitted the disabled-kernels override. The quantization records report all three effective environment variables as `confirmed_unset`.

The resolved scheduler budget was 2,048 tokens with chunked prefill enabled. Both storage and runtime dtype were FP16 for AWQ/GPTQ and BF16 for the other six. The general input display showed a block size of 16 tokens. The recurrent allocator returned its own unified block size of 784 or 528 tokens. Request payloads, full parsed HTTP responses before and after, metadata resolution and the fixed profile are archived together. The captures contain public metadata and no request headers. [Request captures and byte verifier](request-captures.zip)

| Capture | Model ID | Pinned revision |
|---|---|---|
| complete | Qwen/Qwen2.5-7B-Instruct | `a09a35458c702b33eeacc393d103063234e8bc28` |
| phi | microsoft/Phi-3-mini-4k-instruct | `f39ac1d28e925b323eae81227eaba4464caced4e` |
| hybrid | Qwen/Qwen3.8-27B | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` |
| awq | Qwen/Qwen2.5-7B-Instruct-AWQ | `b25037543e9394b818fdfca67ab2a00ecc7dd641` |
| gptq | Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 | `e9c932ac1893a49ae0fc497ad6e1e86e2e39af20` |
| fp8 | Qwen/Qwen3.8-27B-FP8 | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` |
| bamba | ibm-ai-platform/Bamba-9B-v2 | `b42852dc9eb96c8ae3359dc8df0e4c3f5c37eb21` |
| gptoss | openai/gpt-oss-120b | `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` |

The FP8 model ID was visible in the supplied screenshot. The ordinary crops did not establish their model IDs. Phi-3 and the non-FP8 Qwen hybrid were selected from frozen metadata because both reproduced the unavailable operand, fallback tensors and uncatalogued registered buffers. Phi-3 exposes fused checkpoint tensor names. The hybrid also exercises the language-model-only tower exclusion. The service used its public metadata preparation path for the missing GPTQ and Bamba bundles. All estimates used configuration and tensor headers.

## Before and after in exact bytes

Each cell gives the value returned **both before and after**. Numeric differences were zero. A dash in the counted KV column represents JSON null. A dash in the diagnostic column means the response did not need a separate excluded candidate. Weight fallback is the separate checkpoint-reference amount. Website total is the returned modeled subtotal across components.

| Capture | Counted weights (B) | Weight fallback (B) | Counted KV (B) | Excluded KV candidate (B) | Website total (B) |
|---|---:|---:|---:|---:|---:|
| complete | 15,239,622,080 | 0 | 940,441,600 | — | 16,427,548,096 |
| phi | 2,608,994,304 | 5,033,164,800 | 6,473,908,224 | — | 9,158,420,480 |
| hybrid | 43,412,427,776 | 11,228,967,936 | — | 3,134,193,664 | 43,825,980,416 |
| awq | 5,579,136,448 | 0 | 940,441,600 | — | 6,767,062,464 |
| gptq | 5,553,647,040 | 0 | 940,441,600 | — | 6,741,573,056 |
| fp8 | 11,701,597,664 | 19,165,065,600 | — | 3,134,193,664 | 12,115,150,304 |
| bamba | 13,628,301,312 | 5,932,169,472 | — | 992,673,792 | 13,865,562,112 |
| gptoss | 66,501,476,352 | 4,255,193,344 | 1,210,908,672 | — | 67,773,747,200 |

The only changed top-level response member was `explanation` for seven captures. The complete GPT-OSS response compared equal, including `explanation`. The new fields expose existing arithmetic and supply missing display inputs. Changes to the equations on screen reflect those inputs.

## Field ledger

Field paths for weights and KV below are relative to `explanation.weights` and `explanation.kv_cache`, respectively. The frontend's `postEstimate` reads JSON into the types in `src/lib/fitApi.ts`. The adapter preserves numeric zero and null.

| Meaning and scope | Producer and raw input | Classification and serialized field | Consumer and missing-value behavior |
|---|---|---|---|
| Counted weight subtotal, bytes on the request's rank | `VllmMemoryAdapter`, `_compute_weight_accounting`, component `weights.value_bytes` | `_weights_explanation` → `value_bytes`, also the website component row | `WeightCalculation` prints the returned result. An absent or unreconciled breakdown shows the reason without an equality. |
| Ordinary modeled tensor bytes, all eligible records | `_estimate_unquantized_weight_bytes` → full `tensor_records` with status, value source and runtime bytes | `_weight_calculation` filters the producer's excluded names, skips shared/skipped records and separates checkpoint fallback before catalog grouping → `calculation.terms`, `reconciled` | `WeightCalculation` checks the integer sum against the counted result. A missing numeric operand invalidates the equality. Browsing another layer cannot change it. |
| Dtype, padding, tying and registered buffers, rank bytes or step status | `per_tensor_breakdown`, vocabulary and tying steps, `weight_steps.registered_buffers` | Dtype conversion is in tensor runtime bytes. `padding_delta`, `tying_delta` and `buffer_bytes` have separate step statuses in `calculation.adjustments` | A modeled 0 B is shown as no adjustment. A missing rule is shown as unmodeled. Inapplicable tying carries its reason. An accumulator initialized to zero supplies no evidence of a modeled allocation. |
| Selected checkpoint tensor or runtime parameter, shape, dtype, bytes | Catalog record plus per-tensor loader record, sharding rule, stored and runtime bytes | `_group_tensors` → `tensors.layer_groups` or `tensors.other`, `value_source`, `accounting`, `checkpoint_fallback_bytes` | `TensorComparison` and `TensorStorageRule` show same-size results, verified dense arithmetic, one fallback reference, or a link to a containing module. Stored-only members have no independent runtime attribution. |
| Quantized module and physical storage, bytes per module | `_estimate_quantized_weight_bytes.module_bytes` → module records, backend selection, member names, dimensions, padded extent, `tensors`, stored widths and layout | `weight_calculation_records` → `_weight_calculation` → `runtime_modules[]`, `calculation.terms`. Stable ID is the complete fused or single module name | `RuntimeWeightModuleView` uses the selected module's actual layer and checks component products and sum. An empty index or removed zeros can have modeled 0 B. Unresolved modules have null runtime/components and an exact checkpoint reference. |
| Non-module storage and separate workspace | Nested unquantized loader → `non_module_records`; quantized provenance → `unattributed_storage` | `calculation.terms` identifies norm, vocab and any preserved unrecognized storage by record. Workspace stays under `quantized_layers.unattributed_storage` | Model equation plus selected module's workspace disclosure. A scratch allocation has a separate attribution and never enters the displayed module sum. |
| Website KV and excluded whole-pool candidate, bytes per rank across requests | `_kv_cache_bytes_per_layer_recurrent`, `_align_recurrent_allocator_blocks` → `kv_required_bytes_estimated`, `formula_inputs`. Adapter records `recurrent_pool_unverified` | `website_kv_result` → `_kv_cache_view` → nullable `value_bytes`, `diagnostic_value_bytes`, `not_modeled_reason/detail` | `ResultSummary`, `KvView`, `KvCanvas` identify the candidate and exclusion. The counted value and lower bound stay null. |
| Attention payload and physical grouping, tokens, layers, pages and bytes | Formula group → `block_size`, `per_token_bytes`, `raw_page_size_bytes`, `page_size_bytes`, `blocks_per_request`, `total_blocks_per_request`, `physical_group_count` | `_kv_explanation`, `_recurrent_layer_ranges` and `_group_layer_shape` → `cache_groups[]` plus validated descriptor dimensions | `KvCanvas` verifies logical payload, page extent, group totals and reserved block separately. Missing block size has an explicit unavailable state. |
| Recurrent state and evidence, per group, per request and all requests | Formula → conv/temporal shapes, dtype widths and byte sizes, per-group peak, groups, per-sequence subtotal | `_recurrent_state_views` → `recurrent_state` and `recurrent_state_evidence`. Group page counts and state bytes across requests are mapper products. Guard text comes from `guard_annotations[].message` or `.annotation` | `RecurrentState` checks shape products, raw/page padding and shared-pool identities. The UI derives presentation sums and padding differences. Conditions retain their recorded roles and truth values. |

## Diagnosis and implementation

### Ordinary tensors

The old “all runtime tensor records” operand was a frontend reconstruction. No stand-alone aggregate field had been withheld. The frontend's `recordSum` required an independent runtime value on every display record. The mapper deliberately cleared that field on checkpoint fallback. A single fallback therefore erased the UI operand despite a valid modeled subtotal. The old top equation still printed an equals sign. It also read accumulator defaults as if they established the status of the operation. The sidebar repeated model-wide categories regardless of which tensor was selected.

The mapper now aggregates full producer records before display grouping. The complete Qwen control reconciles as 15,231,233,024 B of modeled tensor storage plus 8,389,056 B of registered buffers. Vocabulary padding is a modeled zero and tying is inapplicable on this request. Conversion is already in each eligible record. A skipped checkpoint delta is relative to file storage, and shared or skipped parameters add no independent runtime allocation. Vocabulary record bytes precede separately counted padding. A tied parameter already reusing the embedding is counted once. Where the loader cannot establish re-tying from headers, its step remains unmodeled.

Phi-3 retains 64 fallback tensors outside the counted 2,608,994,304 B. The hybrid has 719 unrecognized records before filtering, a separate 921,460,192 B tower exclusion and 387 remaining fallback records. Bamba has 203 fallback tensors. Each case retains its known modeled operand. The new sidebar shows the selected tensor's storage and rule. Exact dense shape arithmetic is displayed only when the product matches the recorded bytes. The source catalog also preserves distinct layer-zero records from the language model and the MTP stack.

### AWQ and GPTQ runtime modules

The vLLM adapter groups source projections and computes the retained quantized storage in `tools/memory_adapters/vllm.py`, in `_estimate_quantized_weight_bytes` and its nested `module_bytes`. The old mapper grouped these into backend/status summary rows. Individual source members, storage operands and the attribution of the rest of the counted total did not reach the browser.

Open **Weights → Runtime modules**, choose a source layer, and choose a module. Each of these captures has four modules in each of 28 layers. A selected checkpoint member highlights its corresponding component when known. Selecting a component shows the retained extent and exact arithmetic. Both checkpoint tabs are available, with member links back to their runtime module. The sidebar uses the existing Marlin selection and layout, including explicit empty retained tensors.

| Counted contribution (B) | AWQ | GPTQ |
|---|---:|---:|
| 112 modeled Marlin modules | 3,390,349,312 | 3,364,859,904 |
| Non-module vocabulary parameters | 2,179,989,504 | 2,179,989,504 |
| Non-module normalization parameters | 408,576 | 408,576 |
| Registered buffers | 8,389,056 | 8,389,056 |
| **Counted weights** | **5,579,136,448** | **5,553,647,040** |

For layer zero's fused Q/K/V projection, 4,608 × 3,584 logical values at 4 bits occupy 8,257,536 B. Scales occupy 258,048 B and bias occupies 9,216 B. Both index terms have zero retained bytes. AWQ retains 64,512 B of zeros, giving 8,589,312 B in the module at checkpoint and runtime. GPTQ retains zero bytes of zeros, giving 8,524,800 B at runtime against 8,632,320 B at checkpoint. The component record distinguishes logical quantized values from actual storage shapes for scales, bias and packed zeros. The separate Marlin kernel workspace is recorded as four bytes per SM per module, an ordinary kernel attribute outside parameter storage. Its record also reports no engine-cost coverage on these requests.

### Qwen FP8

The counted 11,701,597,664 B consists of two vocabulary parameters at 2,542,796,800 B each, 1,383,680 B of recognized normalization storage, and **6,614,620,384 B for 863 unrecognized non-module tensors retained at checkpoint size**. The latter is a limitation of current counting policy. The nested unquantized loader adds these at stored size. Its records were absent from the top-level accounting filter that otherwise removes unrecognized/tower tensors. Forwarding them to that filter would change the estimate. They are exposed separately as provenance, with their actual counting status. Independent runtime attribution remains unavailable for these records.

The 164 unresolved modules retain 19,165,065,600 B of checkpoint references outside the counted subtotal. The combined weight reference is 30,866,663,264 B. In `resolve_fp8_backend`, after capability and activation-scheme checks, a non-null `weight_block_size` selects the unresolved block-quantized branch. The leading candidates are FlashInfer DeepGEMM and DeepGEMM. The pinned-source schema records backend choices, but the profile has no verified per-image availability for these kernels. The optional-package check for the later FP8 branch cannot answer that question. The configuration reached an unresolved selection, with no hardware rejection. The module card now gives the evidence gap and places the full reason and pinned-source location under **Backend selection details**.

### Recurrent cache

Both runs produced a numerical shared-pool allocation. The adapter marks a recurrent/SSM pool ineligible because its whole-pool contribution depends on an unverified per-request page count. The website classifier preserves this substantive exclusion and returns null counted KV and lower bound, while retaining the raw candidate. The earlier UI used counted KV as the answer to the candidate equation. Opening capacity details could also format null as an integer. Its guard summary expected `annotation`, while these admitted-partial records carry `message`.

The per-layer block size was present in both responses. The UI's source caption printed only the field name. Descriptor-to-group wiring separately required explicit real layer indices and missed valid attention dimensions on recurrent hybrids. The group summary also omitted the count across physical groups and used the per-group count in its place. The repaired response maps the computed counts and looks up attention dimensions only when cache type, real-layer count and descriptors agree.

| Candidate operand | Qwen3.8 FP8 | Bamba |
|---|---:|---:|
| Real attention / recurrent layers | 16 / 48 | 3 / 29 |
| Recurrent physical groups × slots, padded slots | 3 × 16, 0 | 10 × 3, 1 |
| Attention token payload per layer | 2 × 4 heads × 256 × 2 B = 4,096 B | 2 × 8 heads × 128 × 2 B = 4,096 B |
| Attention block tokens × payload = layer page | 784 × 4,096 = 3,211,264 B | 528 × 4,096 = 2,162,688 B |
| Recurrent conv + temporal state = raw layer page | 61,440 + 3,145,728 = 3,207,168 B | 50,688 + 2,097,152 = 2,147,840 B |
| Padding from raw state to unified layer page | 4,096 B | 14,848 B |
| One physical pool block | 16 × 3,211,264 = 51,380,224 B | 3 × 2,162,688 = 6,488,064 B |
| Attention + recurrent blocks per request | 6 + 3 × 3 = 15 | 8 + 3 × 10 = 38 |
| Physical blocks including reserved/null | 4 × 15 + 1 = 61 | 4 × 38 + 1 = 153 |
| Attention, recurrent, reserved portions (B) | 1,233,125,376 + 1,849,688,064 + 51,380,224 | 207,618,048 + 778,567,680 + 6,488,064 |
| **Whole-pool candidate (B)** | **3,134,193,664** | **992,673,792** |

The recurrent portions occupy 36 and 120 physical blocks across four requests. Each block already spans all layer slots in one group, including Bamba's padding slot where applicable. Adding an extra per-layer or recurrent subtotal would duplicate storage. Both captures use align mode, asynchronous scheduling with two batches, zero speculative/prefill-checkpoint blocks, a prefix-cache miss and a block that fits the 2,048-token budget. Aligned prefill chunks are 1,568 and 1,584 tokens respectively. The multi-block chunk condition holds as an annotated precondition. The evidence records formula applicability as exact under these inputs and the per-model state evidence as source-derived. Website eligibility is a separate decision. Feed-forward identification continues to have its own coverage status.

### Scope of the changes

- **Presentation.** The ordinary equation and sidebar, the runtime-module browser, and the recurrent summary, capacity and state detail cards now render the source and scope of the selected number.
- **Response and provenance.** The adapter supplies exact excluded names, nested non-module records, adjustment statuses, module membership and stored layouts. The mapper supplies model-wide operands and per-module detail alongside existing response fields.
- **Existing-data wiring.** The mapper preserves distinct model stacks and physical-group counts, and connects validated recurrent group ranges to attention descriptors. The UI consumes the diagnostic candidate, exclusion detail and admitted-partial guard message. Missing operands remain nullable.

## Focused verification and handoff

The frontend working tree passed 26 focused tests across the two changed test files and the prior untracked KV test. The exported staged frontend passed all 23 tests in the two staged test files, Astro type checking and the production build. Chrome exercised all eight cases at 1,440 × 1,000 and 390 × 1,000. Requests generated by the UI matched the captured payloads. The staged browser run replayed actual estimates. AWQ and Qwen FP8 also ran through the live local estimate endpoint at both widths. The checks selected modeled and fallback tensors, actual modules and components, linked source members, both checkpoint tabs and recurrent attention/state details. The desktop and narrow layouts fit the viewport. [Browser captures and image comparison](browser-evidence.zip)

The GPT-OSS control preserved the full response and the equation 66,501,476,352 B + 4,255,193,344 B = 70,756,669,696 B. All six expert selectors, packed-storage details, FFN highlights, one-expert/one-layer/all-layers sidebar, fallback disclosure and both checkpoint tabs were exercised. Nine of ten fixed before/after image pairs were pixel-identical. Four pixels differed within a 1 × 9 pixel area of the desktop fallback disclosure. All ten image dimensions matched.

The byte verifier checks the seven new decompositions, every module sum and exposed storage-shape product, disjoint membership, excluded fallback sums and recurrent allocator identities. It checks the full GPT-OSS response. Run `python3 verify.py` from the extracted request archive. All checks passed.

Backend focused mapper/recurrent checks gave 42 passes and one failure in the working tree. The same status expectation failed on its pre-task source. In the staged export, 39 passed and four failed. The original index reproduced all four failures. They concern two formula/layout mismatch cases, rejection of an unknown formula, and a status expectation of `needs_profile` versus the returned `estimated_fit`. Seven additional focused producer checks passed in the staged export, covering Marlin storage, index lifecycle, scratch separation, unresolved block FP8 and the protected expert size. No full-suite result is implied.

The staged backend could reproduce five of the eight captures. It rejected Qwen3.8-27B, Qwen3.8-27B-FP8 and Bamba during model admission. Reproducing these runs depends on the earlier unstaged `fit_service/bundle.py` admission work. The working tree also has prior changes in `fit_service/estimator.py` and the recurrent integration tests. The adapter's unrelated workspace-accounting hunk and the frontend's prior shared-pool interaction edits remain unstaged. The mixed files were staged from separately constructed task diffs.

**Frontend commit-ready — yes.** Its index contains nine reviewed source/test files and the four report/evidence files in this directory. It handles earlier responses that lack the new operands. Detailed module browsing requires the backend response additions.

**Backend commit-ready — no.** The task portion contains `fit_service/mapper.py`, `fit_service/tests/test_weight_runtime_fallback_mapping.py` and `tools/memory_adapters/vllm.py`. The existing 559 entries still share the index, including 549 walkthrough audit files, eight walkthrough helpers and two walkthrough tests. The exact prior staged patch was verified independently. Each repository has a task-only stash backup based on its initial HEAD, with the task diff in both its index and working trees. The immutable IDs are in the handoff. Both actual indexes were checked with `git diff --cached --check`.
