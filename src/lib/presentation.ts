// Display helpers shared by the result views. Nothing here computes an
// estimator value; it only names, colors and groups what the service returned.
import type {
  AttentionBackendRecord,
  AttentionCandidate,
  Component,
  EstimateResponse,
  MoeBackendRecord,
} from "./fitApi";
import { humanize } from "./format";

export type ComponentKey = Component["key"];

export const COMPONENT_COLORS: Record<ComponentKey, string> = {
  weights: "var(--color-seg-weights)",
  kv_cache: "var(--color-seg-kv)",
  activation: "var(--color-seg-act)",
  cuda_graph: "var(--color-seg-graph)",
  engine_cost: "var(--color-seg-engine)",
};

/** Short names for estimator rule ids. The exact id stays in Technical details. */
const RULE_NAMES: Record<string, string> = {
  dense_mlp_activation: "MLP intermediate tensors",
  attention_activation: "Attention tensors",
  logits_fp32: "Output logits (FP32)",
  residual_stream: "Residual stream",
  workspace_manager_pool: "Shared workspace pool",
  mla_chunked_prefill_workspace: "MLA chunked-prefill workspace",
  flashinfer_workspace: "FlashInfer workspace",
  block_table: "Block table",
  slot_mapping: "Slot mapping",
};

export function ruleName(ruleId: string): string {
  return RULE_NAMES[ruleId] ?? humanize(ruleId);
}

export const STEP_LABELS: Record<string, string> = {
  dtype_conversion: "Dtype conversion",
  tp_sharding: "Tensor-parallel sharding",
  quant_transforms: "Quantization transforms",
  model_specific_loading: "Model-specific loading",
  registered_buffers: "Registered buffers",
  tying: "Embedding tying",
};

export function stepLabel(name: string): string {
  return STEP_LABELS[name] ?? humanize(name);
}

export const STEP_STATUS_LABELS: Record<string, string> = {
  modeled: "Modeled",
  not_applicable: "Not applicable",
  not_modeled: "Not modeled",
};

/** Human-facing names for weight estimator methods; raw ids remain available as provenance. */
export const WEIGHT_ESTIMATOR_LABELS: Record<string, string> = {
  per_tensor_unquantized_tp1_estimate: "Per-tensor runtime estimate · unquantized · TP=1",
  runtime_weight_estimate_marlin_mxfp4: "MXFP4 Marlin expert-layout estimate",
};

export function weightEstimatorLabel(method: string, path?: string): string {
  if (WEIGHT_ESTIMATOR_LABELS[method]) return WEIGHT_ESTIMATOR_LABELS[method];
  if (path === "unquantized_per_tensor") return "Per-tensor runtime estimate · unquantized";
  if (path === "quantized_per_tensor") return "Per-layer quantized runtime estimate";
  if (path === "checkpoint_bytes") return "Checkpoint-baseline weight estimate";
  return humanize(method);
}

/** Short label for a component, without the long service label. */
export function shortLabel(component: Component): string {
  return component.key === "activation"
    ? "Activation peak"
    : component.key === "engine_cost"
      ? "Engine buffers"
      : component.label;
}

/**
 * One-sentence summary of what the partial result leaves out, built from the
 * response's own gap lists. Returns null for a complete result.
 */
export function partialSummary(data: EstimateResponse): string | null {
  if (data.result.completeness !== "partial") return null;
  const unknown = data.components.filter((item) => item.value_bytes === null).map(shortLabel);
  const inside = data.gaps.blocking.length + data.gaps.optional.length > 0;
  const parts = [...unknown];
  if (inside) parts.push(unknown.length ? "some runtime memory" : "Some runtime memory");
  if (parts.length === 0) return "Some memory is not included.";
  const text = parts.length > 1 ? `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}` : parts[0];
  return `${text} ${parts.length > 1 ? "are" : "is"} not included.`;
}

/** Identity that must match for two responses to be compared. */
export function comparisonIdentity(data: EstimateResponse): string {
  return JSON.stringify([
    data.model.model_id,
    data.model.revision,
    data.model.bundle.manifest_sha256,
    data.profile.hardware.id,
    data.profile.engine.id,
    data.profile.engine.image_digest,
    data.profile.engine.schema_file_sha256,
    data.profile.identity.estimator_source_revision,
    data.profile.identity.uncommitted_source_changes,
    data.profile.identity.parser_versions,
    data.api_version,
  ]);
}

export interface Comparison {
  previous: EstimateResponse;
  /** Component keys whose returned value differs from the previous response. */
  changed: Set<ComponentKey>;
}

export function compareResponses(previous: EstimateResponse, current: EstimateResponse): Comparison | null {
  if (comparisonIdentity(previous) !== comparisonIdentity(current)) return null;
  const before = new Map(previous.components.map((item) => [item.key, item.value_bytes]));
  const changed = new Set<ComponentKey>();
  for (const item of current.components) {
    if (before.get(item.key) !== item.value_bytes) changed.add(item.key);
  }
  return { previous, changed };
}

/** One evaluated attention backend as display text: name and the resolver's own status/reasons. */
export function candidateText(candidate: AttentionCandidate): string {
  const name = candidate.backend ?? "unnamed backend";
  const status =
    candidate.compatible === true ? "compatible" : candidate.compatible === false ? "incompatible" : "conditional";
  const why = candidate.reasons.length ? candidate.reasons : candidate.conditions.length ? [`needs ${candidate.conditions.join(", ")}`] : [];
  return `${name} (${status}${why.length ? `: ${why.join("; ")}` : ""})`;
}

/**
 * Label for how the attention backend was obtained. A backend taken from the
 * deployment driver's rule is an assumption for this profile, not a vLLM
 * selection, and is labeled as such.
 */
export function attentionSourceLabel(record: AttentionBackendRecord | null | undefined): string | null {
  if (!record) return null;
  if (record.selection_source === "driver_sm80_mla_rule") return "Assumed (deployment-driver rule)";
  if (record.selection_source === "kv_cache_resolution") return "Selected by the KV cache dtype rules";
  if (record.value === null && record.selection_candidates.length > 1) return "Not selected (several candidates)";
  if (attentionSelectionNotRequired(record)) return ATTENTION_NOT_REQUIRED;
  return null;
}

/**
 * The KV resolver's status "not_required": its KV dtype support check is not
 * needed for this KV dtype. It says nothing about which attention backend the
 * estimator or the engine uses (explanation.backend_resolution.attention), so
 * it is never shown as "none selected", "not resolved" or "not needed".
 */
export const ATTENTION_NOT_REQUIRED = "KV dtype support check: not required";
export function attentionSelectionNotRequired(record: AttentionBackendRecord | null | undefined): boolean {
  return Boolean(record) && record!.value === null && record!.status === "not_required";
}

/** The effective MoE backend as display text; null when the response has none. */
export function moeBackendText(record: MoeBackendRecord | null | undefined): string | null {
  if (!record) return null;
  if (!record.resolved) {
    return record.value === "auto"
      ? "Automatic: the engine selects the MoE backend at runtime; it is not resolved during estimation."
      : `Not resolved during estimation (value: ${record.value ?? "none"}).`;
  }
  return `${record.value} (resolved)`;
}

/** Where an effective input value came from. */
export const ORIGIN_LABELS: Record<string, string> = {
  user: "You",
  model_config: "Model configuration",
  engine_rule: "Engine rule",
  fixed_profile: "Fixed profile",
};

export const COMPONENT_SHORT: Record<string, string> = {
  weights: "Weights",
  kv_cache: "KV cache",
  activation: "Activation peak",
  cuda_graph: "CUDA graph",
  engine_cost: "Engine buffers",
};

/** Request fields a visitor can change, with display names for change notes. */
export const INPUT_LABELS = {
  available_vram_gib: "budget",
  max_model_len: "context",
  max_num_seqs: "concurrent requests",
  runtime_dtype: "runtime dtype",
  kv_cache_dtype: "KV cache dtype",
  max_num_batched_tokens: "max batched tokens",
} as const;

export type InputKey = keyof typeof INPUT_LABELS;

function displayInput(key: InputKey, value: string | number | null): string {
  if (value === null || value === undefined) return "automatic";
  if (key === "available_vram_gib") return `${value} GiB`;
  return typeof value === "number" ? value.toLocaleString("en-US") : String(value);
}

/** Request fields that differ between two responses, as display strings. */
export function requestChanges(
  previous: EstimateResponse,
  current: EstimateResponse,
): { key: InputKey; text: string }[] {
  return (Object.keys(INPUT_LABELS) as InputKey[])
    .filter((key) => (previous.request[key] ?? null) !== (current.request[key] ?? null))
    .map((key) => ({
      key,
      text: `${INPUT_LABELS[key]} ${displayInput(key, previous.request[key] ?? null)} → ${displayInput(
        key,
        current.request[key] ?? null,
      )}`,
    }));
}

/**
 * Components the service says an input can affect (its `affects` list).
 * Request fields map to resolved-input rows by `request_field`; the budget
 * affects no component.
 */
export function affectedComponents(data: EstimateResponse, keys: InputKey[]): Set<ComponentKey> {
  const result = new Set<ComponentKey>();
  // The service's notes restrict two dependencies to specific branches; apply
  // them using the returned cache groups rather than claiming them everywhere.
  const groups = data.explanation.kv_cache.cache_groups;
  const sliding = groups.some((group) => group.blocks_basis === "sliding_window_retention");
  const recurrent = groups.some((group) => group.blocks_basis === "recurrent_align_chunk_peak");
  const mla = groups.some((group) => group.cache_type === "mla");
  for (const row of data.resolved_inputs) {
    const field = row.request_field ?? row.key;
    if (!keys.includes(field as InputKey)) continue;
    for (const component of row.affects) {
      if (field === "max_num_batched_tokens" && component === "kv_cache" && !sliding && !recurrent) continue;
      if (field === "max_model_len" && component === "activation" && !mla) continue;
      if (field === "runtime_dtype" && component === "engine_cost" && !mla) continue;
      result.add(component as ComponentKey);
    }
  }
  return result;
}
