# MXFP4 Marlin expert-layout implementation

## Initial state

The frontend started on `main` at `3f6852d06cf2f0173e6287e0e84902c8127ae657`, two commits ahead of origin/main. HEAD already included the Configure deployment visualization. The index equaled HEAD. The unstaged tracked diff was 168 additions and 56 deletions to `src/components/fit/canvas/KvCanvas.tsx`. Untracked work comprised its test, `.claude/launch.json` and `docs/fit-calculator/frontend-behavior.md`. The weight-view sources were clean and the local project thread inventory showed no competing active weight-view task.

The external preservation directory is `/tmp/mxfp4-ui.co14Fk`. It contains the initial porcelain inventories, staged and unstaged binary patches and original copies of both existing weight-canvas files. There were no mixed task files. The read-only backend started on `feat/measured-engine-selection` at `35dbf0d20dba8bd761fb30077d07d714780032e7` with existing estimator, test and documentation changes. Its index equaled HEAD, with file SHA-256 `0467b02120d47e19b50fb558381e966b996f5c61b7f09f75746bc5fe7942dd83`. The external directory records its full status and hashes of tracked and non-ignored untracked files.

## Contract traced before implementation

`ResultPanel` mounts `WeightsCanvas` for the selected weights component. Its original expert tab required nonempty formula-baseline and runtime arrays under `explanation.weights.runtime_layout.expert_layout`. Its chips used `tensorIndex`, initially zero, indexed the baseline list, and found the runtime record by exact name. The first returned record in the audited example is `w13_weight`. The model equation uses `EquationTerm` and the sidebar used `AccBox`. The layer and other scopes browse `weights.tensors.layer_groups` and `weights.tensors.other`. The service mapper groups the stored catalog when ordinary runtime records are absent. `WeightsView` is a separate renderer from this interactive canvas.

Below, `layout` denotes that expert-layout object, `r` denotes its selected `tensors_runtime` entry and `w` denotes `explanation.weights`. The producer is `tools/memory_adapters/vllm.py` (`mxfp4_expert_tensors`, `estimate_runtime_weight_bytes` and MXFP4 weight accounting). The response projection is in `fit_service/mapper.py`.

| UI value | Actual field or derivation | Scope | Missing-value behavior |
|---|---|---|---|
| Selected tensor shape | `r.shape.slice(1)`, after the local expert axis | One expert | Omit illustration and arithmetic without usable dimensions |
| Storage dtype/item size | `r.dtype`, `r.bytes_per_element` | One storage element in one expert | Show unavailable field, never infer width from dtype |
| Selected tensor bytes | Product of the returned single-expert dimensions times the returned element width | One expert | Not available without all operands |
| Local expert count | `layout.num_experts` from `num_local_experts` | One layer | Omit unsupported multiplication |
| Applicable layer count | `layout.num_layers` from the uniform, TP=1 expert formula accepted by the producer's layer-layout guard | Model | Not available for all layers without this scope |
| Modeled expert total | `layout.padded_expert_bytes` | Model, six categories | Display missing value and avoid a counted claim without evidence |
| Checkpoint fallback | `layout.non_expert_bytes`, selected file bytes minus `layout.unpadded_expert_bytes` | Model | Omit unsupported subtraction |
| Mixed candidate | `w.candidate_bytes` | Model | Display missing value |

The producer defines `r.bytes` as the subtotal for one complete layer and explicitly multiplies the identical layers in this layout. The frontend can therefore multiply the selected layer subtotal by `layout.num_layers`. It cannot extend that assumption to an arbitrary MoE model. The cached GPT-OSS-120B bundle returned 66,501,476,352 B for both the padded experts and the counted weight component. Its only weight accounting exclusion was the 4,255,193,344 B file residual. The combined candidate was 70,756,669,696 B.

## Implementation and selection

The refined branch requires the existing `runtime_weight_estimate_marlin_mxfp4` method and nonempty runtime entries. Its chip list now comes directly from those entries, so a missing formula-baseline counterpart cannot hide a runtime entry. Both the chips and diagram resolve the exact record name into the existing `tensorIndex`. The shape illustration, checkpoint file panel, tab row, outer grid, responsive breakpoint and coverage statuses retain their roles.

| Selected record | Active diagram objects | Explanation |
|---|---|---|
| `w13_weight` | Gate and Up matrices | Fused storage and the two projections |
| `w2_weight` | Down matrix | Output projection |
| `w13_weight_scale` | Gate and Up scale strips | Interpretation of their quantized weights |
| `w2_weight_scale` | Down scale strip | Interpretation of its quantized weights |
| `w13_bias` | Gate and Up bias vectors | Additions of b1 and b3 |
| `w2_bias` | Down bias vector | Addition of b2 |

The logical diagram uses native buttons with named, pressed and disabled states. Fixed-size glyphs distinguish weights, scales and biases. Unknown records retain their metadata and subtotals. A projection part without a returned record is disabled. Only the two packed weights receive the FP4 packing note. The calculation disclosure displays returned original widths, padded widths and alignments.

The sidebar prefers `r.bytes` for one layer. When that subtotal is absent, derivation requires the computed one-expert bytes and a local count matching the record’s leading axis. The all-layer card uses the unrounded layer bytes and the applicable layer count. Missing operands yield “Not available” at the affected scope. Zero is valid. A layer formula is omitted if it disagrees with an explicit subtotal. Exact byte totals accompany formatted amounts as titles. The model equation checks the counted weight component against the explanatory subtotal and padded experts. It displays the actual counted status for a different contribution. The duplicate checkpoint residual is recognized by its returned role. Additional fallback roles retain their references.

The checkpoint scopes use the original catalog, layer selection and tensor navigation. Both show the stored shape, dtype and byte count. Their detail panels describe checkpoint metadata. No runtime counterpart or individual residual membership is inferred.

## Changed files

| Path | Change |
|---|---|
| `src/components/fit/canvas/WeightsCanvas.tsx` | Integrates the diagram, selected sidebar, checkpoint scopes and accounting disclosure |
| `src/components/fit/canvas/ExpertFfnDiagram.tsx` | Renders one logical expert and the selected explanation |
| `src/components/fit/canvas/ExpertTensorSummary.tsx` | Computes supported selected-record subtotals and formats the three cards |
| `src/components/fit/canvas/WeightsCanvas.test.tsx` | Exercises the Marlin branch and the existing ordinary-weight control |
| `docs/audits/mxfp4-expert-layout-ui/` | This report and the four browser captures below |

## Browser verification

Local Chrome opened the actual Astro Fit Calculator page at `/tools/fit-calculator/`. The verification replayed the profile, model and estimate JSON for the existing offline GPT-OSS-120B metadata bundle at revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`. The estimate used 80 GiB, a 4,096-token context, four sequences and the three backend-selection environment variables confirmed unset. This exercised the form, result panel and weight view without a live service or downloaded weights.

At 1,440 px, the three-column layout retained the checkpoint file panel, the diagram beside the blue extent, and the selected sidebar. Browser checks exercised all six chips, matched each pressed diagram part, checked sidebar selection, activated a scale with Enter, and opened both checkpoint tabs. The fixture exposed 687 checkpoint tensors and three other records. The API request count stayed constant during selection and navigation. At 390 px the cards stacked, the diagram retained its label sizes, and the document fit the viewport. A long coverage identifier wraps in this branch.

**Before the change**

![Original weight canvas in the local browser](before.png)

**Gate/up weights**

![Only the Gate and Up matrices selected](w13_weight.png)

**Down bias**

![Only the Down bias selected](w2_bias.png)

**Narrow viewport**

![Stacked cards with the diagram inside the selected layout](narrow.png)

## Checks, boundaries and packaging

The focused command is `npm test -- src/components/fit/canvas/WeightsCanvas.test.tsx` (16 tests). It covers all nine diagram controls, exact selection mapping, unknown and unavailable kinds, both checkpoint tabs, independent fallback roles, missing operands, zero and ordinary per-tensor rendering. The example yields 9,043,968 B per expert, 1,157,627,904 B per layer and 41,674,604,544 B for all 36 layers. The Astro/TypeScript command is `npm run check`.

For the release check, both commands run against a fresh export of the staged index with only the installed dependencies supplied separately. The reviewed package comprises exactly the nine paths above. The active index contained no previous staged changes. The task-only stash is constructed from the reviewed binary patch in an isolated checkout and index based on the recorded HEAD. Its base, staged tree, worktree tree and binary diff are compared with the reviewed package. The active checkout retains the staged changes. The immutable stash ID and verification hashes are in the [external receipt](/tmp/mxfp4-ui.co14Fk/stash-receipt.txt), so the report itself can be included in that exact stash.

The backend HEAD, index SHA-256, tracked diff and hashes of tracked and non-ignored untracked files matched the initial captures. Browser coverage uses one cached model and local Chrome at two widths. The diagram explains logical projections and adds no estimator coverage. Verification excludes the full suite, frozen-model matrix, inference and deployment.

The staged-source export passed all 16 focused tests. Astro checked 53 files with zero errors, warnings or hints. Each tracked file in the export matched its index blob. The active working-tree check included the unrelated untracked KV test and checked 54 files. The binary diff for the original KV work still matched its backup.
