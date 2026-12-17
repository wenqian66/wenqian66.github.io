// Typed client for the Fit Calculator service (fit_service in ai_infra_agent).
// The browser never recalculates estimator values; it only displays them.

export const API_BASE: string =
  (import.meta.env.PUBLIC_FIT_API_BASE as string | undefined)?.replace(/\/$/, "") ??
  "http://127.0.0.1:8000";

const PREFIX = "/api/fit/v1";

export interface Limits {
  available_vram_gib: { min_exclusive: number; max: number };
  max_model_len: { min: number; source: string };
  max_num_seqs: { min: number; max: number; source: string };
}

export interface Profile {
  hardware: { id: string; label: string; total_capacity_gib: number; capacity_note: string };
  engine: {
    id: string;
    label: string;
    engine_version: string;
    image_digest: string;
    source_commit: string;
    schema_generation_method: string;
    schema_file_sha256: string;
    environment_verified: boolean | null;
  };
  identity: {
    estimator_source_revision: string;
    uncommitted_source_changes: boolean | null;
    parser_versions: Record<string, string | null>;
  };
  limits: Limits;
  defaults: { max_model_len: number; max_num_seqs: number };
  examples: { model_id: string; revision: string; label: string }[];
}

export type WeightPath = "unquantized_per_tensor" | "quantized_per_tensor" | "checkpoint_bytes";

/** Accepted optional settings for one model, confirmed by the service's probe estimates. */
export interface SettingOptions {
  runtime_dtype: {
    automatic_value: string;
    automatic_reason: string;
    choices: string[];
    unavailable: { value: string; reason: string }[];
  };
  kv_cache_dtype: {
    automatic_rule: string | null;
    choices_by_runtime_dtype: Record<string, string[]>;
    unavailable: { value: string; reason: string }[];
  };
  max_num_batched_tokens: { min: number; max: number; source: string };
  /** Components each request field can affect, traced in the estimator. */
  affects: Record<string, { components: string[]; note: string }>;
}

/** Per-layer descriptor fields of one group of identical layers. */
export interface LayerVariant {
  id: string;
  layer_count: number;
  layer_ranges: [number, number][];
  layer_type: string | null;
  cache_type: string | null;
  shares_cache: boolean;
  mixer: {
    type: string;
    kv_heads?: number | null;
    head_dim?: number | null;
    sliding_window?: number | null;
    num_attention_heads?: number | null;
    kv_lora_rank?: number | null;
    qk_rope_head_dim?: number | null;
    qk_nope_head_dim?: number | null;
    v_head_dim?: number | null;
    q_lora_rank?: number | null;
  };
  ffn: {
    type: string;
    num_experts?: number | null;
    top_k?: number | null;
    moe_intermediate_size?: number | null;
    shared_expert_intermediate_size?: number | null;
  };
  assumptions: string[];
}

export interface ModelStructure {
  source: "per_layer_descriptors";
  num_hidden_layers: number;
  hidden_size: number | null;
  num_attention_heads: number | null;
  intermediate_size: number | null;
  vocab_size: number | null;
  tie_word_embeddings: boolean | null;
  variants: LayerVariant[];
}

export interface ModelInfo {
  model_id: string;
  revision: string;
  requested_revision: string;
  architecture: string | null;
  model_type: string | null;
  params_b: number | null;
  config_dtype: string | null;
  quantization: string | null;
  weight_path: WeightPath;
  layers_by_cache_type: Record<string, number>;
  structure: ModelStructure | null;
  checkpoint: { format: string; shard_count: number; total_bytes: number | null; tensor_count: number };
  context_limit: number;
  default_max_model_len: number;
  bundle: {
    source: string;
    prepared_at: string;
    manifest_sha256: string;
    alternate_quantization_metadata: {
      evidence: string;
      files: Record<string, string>;
      config_json_keys: Record<string, string>;
    };
  };
  support?: { status: "supported" };
  /**
   * Text-only deployment of a multimodal checkpoint (vLLM --language-model-only).
   * These fields are absent for text models.
   */
  deployment_mode?: "language_model_only";
  multimodal_inputs_enabled?: false;
  /** Weights count every checkpoint tensor, multimodal towers included. */
  weight_scope?: "full_checkpoint_conservative";
  engine_flags?: string[];
  deployment_mode_evidence?: Record<string, unknown>;
  /** Present on a resolve response. */
  settings?: SettingOptions;
}

export interface Gap {
  id: string;
  label: string;
  class?: "blocking" | "optional";
  components?: string[];
}

export interface Component {
  key: "weights" | "kv_cache" | "activation" | "cuda_graph" | "engine_cost";
  label: string;
  value_bytes: number | null;
  state: "estimated" | "unknown";
  source: string | null;
  coverage: string[];
  gaps: Gap[];
  overlap_risk: string[];
}

export interface RuleRecord {
  rule_id: string;
  category: string;
  status: string;
  value_bytes: number | null;
  coverage: string[];
  not_covered: string[];
  assumptions: string[];
  assumptions_truncated: boolean;
  source_references: string[];
}

export type InputOrigin = "user" | "model_config" | "engine_rule" | "fixed_profile";

export interface ResolvedInput {
  key: string;
  label: string;
  value: string | number | boolean | null;
  source: string | null;
  /** Where the effective value came from, for display. */
  origin: InputOrigin | null;
  detail: string;
  /** Components whose estimator rules read this input. */
  affects: string[];
  affects_note: string;
  /** The request field that overrides this input, if it is editable. */
  request_field: string | null;
}

export interface KvFormulaInputs {
  kv_formula_used?: string | null;
  grouping_path?: string | null;
  block_size?: number | null;
  bytes_per_element?: number | null;
  num_hidden_layers?: number | null;
  cache_type_counts?: Record<string, number> | null;
  layer_type_counts?: Record<string, number> | null;
  tokens_full?: number | null;
  max_num_batched_tokens?: number | null;
  max_concurrent_batches?: number | null;
  max_in_flight_tokens?: number | null;
  cache_group_count?: number | null;
  max_group_size?: number | null;
  per_request_blocks?: number | null;
  usable_pool_blocks_required?: number | null;
  null_blocks?: number | null;
  physical_pool_blocks_required?: number | null;
  bytes_per_pool_block?: number | null;
  recurrent_state_bytes_per_seq?: number | null;
  selected_group_size?: number | null;
  selected_group_size_reason?: string | null;
  padding_layers_by_bucket?: Record<string, number> | null;
}

/** One KV cache group as the estimator sized it. */
export interface KvCacheGroup {
  name: string | null;
  cache_type: string | null;
  layer_count: number | null;
  per_token_bytes: number | null;
  active_seq_cap: number | null;
  sliding_window: number | null;
  block_size: number | null;
  page_size_bytes: number | null;
  blocks_per_request: number | null;
  total_blocks_per_request?: number | null;
  physical_group_count?: number | null;
  group_id?: string | null;
  raw_page_size_bytes?: number | null;
  layer_ranges?: [number, number][] | null;
  /** Per-layer cache fields of this group's layers, when they all agree. */
  layer_shape?:
    | { cache_type: "standard_kv"; kv_heads: number; head_dim: number }
    | { cache_type: "mla"; kv_lora_rank: number; qk_rope_head_dim: number }
    | null;
  /** Inputs and outputs of the sliding-window retention bound (sliding groups only). */
  swa_retention?: {
    sliding_window: number;
    max_in_flight_tokens: number;
    max_model_len: number;
    retention_cap_tokens: number;
    retention_cap_blocks: number;
  } | null;
  padded_layer_count?: number | null;
  padding_layer_count?: number | null;
  allocation_unit?: string | null;
  grouping_strategy?: string | null;
  /** How the estimator counted blocks per request for this group. */
  blocks_basis?: "ceil_active_tokens_over_block_size" | "sliding_window_retention" | "recurrent_align_chunk_peak";
}

/** One recurrent (Mamba / Gated DeltaNet) state group (fit/v1 `explanation.kv_cache.recurrent_state.groups`). */
export interface RecurrentStateGroup {
  name: string | null;
  cache_type: string | null;
  layer_count: number | null;
  layer_ranges: [number, number][] | null;
  conv_state_shape: number[] | null;
  temporal_state_shape: number[] | null;
  /** Null when the dtype name could not be matched to the width the calculator used. */
  conv_state_dtype: string | null;
  temporal_state_dtype: string | null;
  conv_state_dtype_bytes: number | null;
  temporal_state_dtype_bytes: number | null;
  conv_state_bytes: number | null;
  temporal_state_bytes: number | null;
  raw_page_size_bytes: number | null;
  page_size_bytes: number | null;
  block_size: number | null;
  num_groups: number | null;
  cache_mode: string | null;
  aligned_prefill_chunk_tokens: number | null;
  pages_per_group_per_request: number | null;
  pages_per_request: number | null;
  page_count: number | null;
}

/** Recurrent state values; present only for models with recurrent state groups. */
export interface RecurrentState {
  conv_state_dtype: string | null;
  temporal_state_dtype: string | null;
  block_size: number | null;
  num_groups: number | null;
  page_count: number | null;
  pool_block_bytes: number | null;
  recurrent_state_bytes_per_seq: number | null;
  recurrent_state_bytes: number | null;
  max_num_seqs: number;
  bytes_basis: string;
  groups: RecurrentStateGroup[];
}

export interface RecurrentFormulaCondition {
  id: string;
  /** "branch_selector", "precondition_enforced" or "precondition_annotated". */
  role?: string;
  holds: boolean;
  value: unknown;
  condition: string;
  if_not: string;
}

/** How the recurrent state values are supported (no GPU measurement for this model). */
export interface RecurrentStateEvidence {
  status: string;
  has_gpu_measurement: boolean;
  measurement_source: string | null;
  annotation: string | null;
  reference_model: string | null;
  /** Why the reference measurement bears on this model, and what it does not cover. */
  reference_basis?: string | null;
  reference_scope: string | null;
  engine_version: string | null;
  engine_source_commit: string | null;
  formula: string | null;
  formula_conditions: RecurrentFormulaCondition[];
  /** "exact", "upper_bound" (single-block prefill chunks) or "conditions_not_met". */
  formula_applicability?: string;
}

/** A service guard that passed with an annotation instead of blocking (fit/v1 `guard_annotations`). */
export interface GuardAnnotation {
  guard: string;
  outcome?: string;
  annotation?: string;
  message?: string;
  status?: string;
  location: string | null;
  detail: Record<string, unknown>;
}

/** Dimensions and bytes the MXFP4 runtime-layout algorithm used. */
export interface ExpertLayout {
  layout_algorithm: string | null;
  num_layers: number | null;
  num_experts: number | null;
  hidden_size: number | null;
  intermediate_size: number | null;
  hidden_size_alignment: number | null;
  intermediate_size_alignment: number | null;
  hidden_size_padded?: number | null;
  intermediate_size_padded?: number | null;
  unpadded_expert_bytes: number | null;
  padded_expert_bytes: number | null;
  non_expert_bytes: number | null;
  tensors_checkpoint?: ExpertTensor[];
  tensors_runtime?: ExpertTensor[];
  checkpoint_reference_kind?: "formula_baseline";
  value_source?: "runtime_modeled";
}

/** Intermediates of tools.fit_calculator._aggregate_rule_component_values. */
export interface ActivationAggregation {
  category_peaks: Record<string, number>;
  residual_bytes: number;
  caller_phase_peaks?: { rule_id: string; bytes: number }[];
  other_layer_stage_peaks?: { rule_id: string; bytes: number }[];
  legacy_layer_lower_bound: number;
  layer_peak_basis: "caller_phase_metadata" | "legacy_lower_bound_only";
  layer_peak: number;
  logits_peak: number;
  transient_peak: number;
}

export interface StageGroup {
  first_layer: number;
  last_layer: number;
  stages: Record<string, number | null>;
}

export interface EngineCostAggregation {
  counted: { rule_id: string; bytes: number }[];
  counted_directly: { rule_id: string; category: string; bytes: number }[];
  skipped: { rule_id: string; bytes: number; reason: string }[];
  unresolved: { rule_id: string; category: string }[];
  total: number | null;
}

export interface TensorRecord {
  name: string;
  shape?: number[];
  dtype?: string;
  stored_bytes?: number;
  runtime_bytes?: number | null;
  checkpoint_fallback_bytes?: number | null;
  value_source?: "runtime_modeled" | "checkpoint_fallback";
  reason?: string | null;
  runtime_dtype?: string;
  status?: string;
  kind?: string | null;
  shard?: string | null;
  padding_bytes?: number;
  padded_rows?: number;
  scope?: string;
  expert_count?: number;
  expert_ids_uniform?: boolean;
  accounting?: "excluded" | "retained_checkpoint";
}

export interface TensorGroups {
  layer_groups: { first_layer: number; last_layer: number; tensors: TensorRecord[] }[];
  other: TensorRecord[];
  tensor_count: number;
  index_source: string;
}

export interface ExpertTensor {
  name: string;
  label: string;
  shape: number[];
  dtype: string;
  bytes_per_element: number;
  bytes: number;
}

export interface RuntimeWeightModule {
  id: string;
  role: string;
  layer_index: number | null;
  members: string[];
  status: string;
  selection_status: string | null;
  backend: string | null;
  parallel: string;
  layer: { K: number; N: number; K_part: number; N_part: number } | null;
  padded_nk: [number, number] | null;
  components: Record<string, number> | null;
  storage_layout?: Record<string, {
    logical_shape?: number[]; bits_per_value?: number;
    storage_shape?: number[]; element_bytes?: number;
  }> | null;
  runtime_bytes: number | null;
  checkpoint_bytes: number;
  reason: string | null;
}

export interface QuantizedLayerSummary {
  module_count: number;
  groups: {
    status: string | null;
    backend: string | null;
    reason: string;
    module_count: number;
    checkpoint_bytes: number | null;
    runtime_bytes: number | null;
    value_source: "runtime_modeled" | "checkpoint_fallback";
    examples: string[];
  }[];
  unattributed_storage: Record<string, unknown>;
}

/** One attention backend the KV resolver evaluated (fit/v1 `explanation.backends`). */
export interface AttentionCandidate {
  backend: string | null;
  /** Resolver status: "valid", "invalid" or "conditional". */
  status: string | null;
  /** true for valid, false for invalid, null when it depends on facts the estimator lacks. */
  compatible: boolean | null;
  reasons: string[];
  conditions: string[];
}

export interface AttentionBackendRecord {
  value: string | null;
  status: string | null;
  reason: string | null;
  selected_backend: string | null;
  selection_candidates: string[];
  /** "kv_cache_resolution", "driver_sm80_mla_rule" or null. */
  selection_source: string | null;
  selection_source_note: string | null;
  candidates: AttentionCandidate[];
}

export interface MoeBackendRecord {
  value: string | null;
  source: string | null;
  /** false while the value is "auto" (the engine chooses at runtime). */
  resolved: boolean;
}

/** Operation an entry resolves (core `OperationIdentity`). */
export interface BackendOperationIdentity {
  /** "attention", "linear", "moe" or "ssm". */
  branch: string;
  /** Attention group id, layer index, module path or layer-range group. */
  group_or_layer: string;
  module: string;
  /** "prefill", "decode" or "both". */
  phase: string;
  execution_stage: string | null;
}

/**
 * One backend selection the estimator made (core `BackendResolutionEntry`,
 * fit/v1 `explanation.backend_resolution.*[]`), passed through unchanged.
 */
export interface BackendResolutionEntry {
  identity: BackendOperationIdentity;
  /** "resolved", "conditional", "unresolved", "unsupported" or "not_applicable". */
  status: string;
  backend_class: string | null;
  /** Producer-specific trace items, e.g. [candidate, verdict, reason]. */
  candidates_tried: unknown[] | null;
  source_ref: string | null;
  /** A list of [description, bytes_or_formula, owner] items, or named effects (MoE). */
  storage_effects: unknown[] | Record<string, unknown> | null;
  uncovered_items: string[] | null;
  condition: string | null;
  fallback_backend: string | null;
  operation_fields: Record<string, unknown> | null;
}

/** Each key is null when the estimator recorded no entries for that branch. */
export interface BackendResolution {
  /** One entry per attention group and phase. */
  attention: BackendResolutionEntry[] | null;
  /** One entry per linear module. */
  linear: BackendResolutionEntry[] | null;
  /** One entry per MoE layer group. */
  moe: BackendResolutionEntry[] | null;
  /** One entry per recurrent layer group, phase and module. */
  ssm: BackendResolutionEntry[] | null;
}

/** Quantization provenance; every key may be absent in older responses. */
export interface QuantizationInfo {
  method?: string | null;
  vllm_method?: string | null;
  bits?: number | null;
  group_size?: number | null;
  desc_act?: boolean | null;
  linear_backend?: string | null;
  resolved_backends?: Record<string, unknown> | null;
  quantized_layer_count?: number | null;
  unresolved_layer_count?: number | null;
  /** Engine variables with no known value for the image; kernel selection stopped on them. */
  unknown_environment?: string[] | null;
  environment_source?: Record<string, string> | null;
  environment_note?: string | null;
  /** Pass-through counts and context (fit/v1, display v2); absent in older responses. */
  compute_capability?: number | null;
  quantized_tensor_count?: number | null;
  unquantized_layer_count?: number | null;
  expert_fallback_tensor_count?: number | null;
  total_checkpoint_bytes?: number | null;
  runtime_quantization?: unknown;
  is_partial?: boolean | null;
  [key: string]: unknown;
}

export interface WeightAssumptions {
  rule_record: string[];
  rule_record_truncated: boolean;
  unverified: string[];
}

/** Service guard behind an error response (fit/v1 `error.guard`). */
export interface GuardInfo {
  guard: string;
  location: string;
  condition: string;
  detail: Record<string, unknown>;
}

export interface Explanation {
  /** Absent in responses from services before this field was added. */
  backends?: { attention?: AttentionBackendRecord | null; moe?: MoeBackendRecord | null } | null;
  /** The estimator's actual backend selections; absent in older responses. */
  backend_resolution?: BackendResolution;
  /** Where the KV estimate's inputs came from (e.g. "adapter_calculated"); absent in older responses. */
  kv_input_source?: string | null;
  weights: {
    path: WeightPath;
    path_description: string | null;
    method: string;
    quantization?: QuantizationInfo;
    assumptions?: WeightAssumptions | null;
    runtime_layout?: Record<string, unknown> & { expert_layout?: ExpertLayout | null };
    boundary: string;
    rank_scope: string | null;
    value_bytes: number | null;
    candidate_bytes?: number | null;
    modeled_bytes?: number | null;
    checkpoint_fallback_bytes?: number;
    fallback_items?: {
      kind: string;
      name: string;
      checkpoint_bytes: number;
      reason: string;
      detail?: string | null;
      value_source: "checkpoint_fallback";
    }[];
    excluded_items?: { kind: string; name: string; bytes: number; reason: string }[];
    checkpoint: {
      format: string;
      selection_source: string;
      files: { file: string; size_bytes: number | null }[];
      tensor_count: number;
    };
    loading_steps: Record<string, Record<string, unknown>>;
    loading_adjustments: Record<string, unknown>;
    quantized_layers?: QuantizedLayerSummary | null;
    tensors?: TensorGroups | null;
    runtime_modules?: RuntimeWeightModule[];
    calculation?: {
      terms: { label: string; bytes: number | null }[];
      adjustments: { label: string; bytes: number | null; status: string | null; note: string | null }[];
      reconciled: boolean;
    };
    unrecognized_tensor_count: number;
    unrecognized_tensors: string[];
  };
  kv_cache: {
    method: string;
    value_bytes: number | null;
    diagnostic_value_bytes?: number | null;
    not_modeled_reason?: string;
    not_modeled_detail?: string;
    formula_inputs: KvFormulaInputs;
    cache_groups: KvCacheGroup[];
    /** Present only for models with recurrent state groups. */
    recurrent_state?: RecurrentState;
    recurrent_state_evidence?: RecurrentStateEvidence;
  };
  activation: {
    value_bytes: number | null;
    aggregation: string;
    rules: RuleRecord[];
    aggregation_evidence?: ActivationAggregation | null;
    stage_details?: Record<string, Record<string, StageGroup[]>> | null;
  };
  cuda_graph: { value_bytes: number | null; method: string | null; reason: string };
  engine_cost: {
    value_bytes: number | null;
    aggregation: string;
    rules: RuleRecord[];
    aggregation_evidence?: EngineCostAggregation | null;
  };
}

export interface EstimateResponse {
  api_version: string;
  profile: Omit<Profile, "examples" | "defaults" | "limits">;
  model: ModelInfo;
  request: {
    available_vram_gib: number;
    max_model_len: number;
    max_num_seqs: number;
    runtime_dtype: string | null;
    kv_cache_dtype: string | null;
    max_num_batched_tokens: number | null;
  };
  settings: SettingOptions | null;
  resolved_inputs: ResolvedInput[];
  result: { completeness: "partial" | "complete"; modeled_total_bytes: number };
  budget: {
    relation: "within" | "exceeds";
    modeled_total_bytes: number;
    available_bytes: number;
    available_minus_modeled_bytes: number;
    /** Present only when the recurrent state pages are an upper bound for this request. */
    recurrent_upper_bound?: RecurrentUpperBound;
  };
  components: Component[];
  gaps: { missing_components: Gap[]; blocking: Gap[]; optional: Gap[] };
  raw: {
    status: string;
    is_partial: boolean;
    missing_coverage: string[];
    unmodeled: string[];
    overlap_risk: unknown[];
    remaining_for_unmodeled: number;
    modeled_total_bytes: number;
  };
  explanation: Explanation;
  /** Guards that passed with an annotation; absent when every guard passed outright. */
  guard_annotations?: GuardAnnotation[];
}

export interface EstimateRequest {
  model_id: string;
  revision: string;
  hardware_profile_id: string;
  engine_profile_id: string;
  available_vram_gib: number;
  max_model_len: number;
  max_num_seqs: number;
  runtime_dtype?: string;
  kv_cache_dtype?: string;
  max_num_batched_tokens?: number;
  vllm_batch_invariant?: "default" | "enabled" | "disabled";
  vllm_marlin_input_dtype?: "default" | "int8" | "fp8";
  vllm_disabled_kernels?: string;
}

export interface BackendEnvironmentSelections {
  vllm_batch_invariant: "default" | "enabled" | "disabled";
  vllm_marlin_input_dtype: "default" | "int8" | "fp8";
  vllm_disabled_kernels: string;
}

/** Request fields for the website's selected vLLM environment scenario. */
export function backendEnvironmentRequestFields(
  values: BackendEnvironmentSelections,
): Pick<
  EstimateRequest,
  "vllm_batch_invariant" | "vllm_marlin_input_dtype" | "vllm_disabled_kernels"
> {
  const kernels = values.vllm_disabled_kernels
    .split(",")
    .map((item) => item.trim())
    .join(",");
  return {
    vllm_batch_invariant: values.vllm_batch_invariant,
    vllm_marlin_input_dtype: values.vllm_marlin_input_dtype,
    ...(kernels ? { vllm_disabled_kernels: kernels } : {}),
  };
}

export class ApiError extends Error {
  constructor(
    public code: string,
    message: string,
    public status: number,
    public fields: { field: string; message: string }[] = [],
    public reason?: string,
    /** Hugging Face access errors: the model's Hub page, to accept terms or request access. */
    public modelPage?: string,
    /** Hugging Face access errors: whether the request carried a token. */
    public tokenSupplied?: boolean,
    /** Service guard errors: which guard and the condition it tests. */
    public guard?: GuardInfo,
  ) {
    super(message);
  }
}

/** Request header carrying the optional Hugging Face token (fit_service.hub_auth). */
export const TOKEN_HEADER = "X-Hugging-Face-Token";
const MAX_TOKEN_LENGTH = 1024;

/**
 * The token to send, trimmed; "" means anonymous. Throws a message (never
 * containing the value) for one the service would reject. The token lives
 * only in page memory: callers pass it per request; nothing here stores it.
 */
export function checkedToken(raw: string): string {
  if (/[\r\n]/.test(raw)) throw new Error("The token must not contain line breaks.");
  const token = raw.trim();
  if (token.length > MAX_TOKEN_LENGTH) throw new Error("The token is too long.");
  if (token && !/^[\x21-\x7e]+$/.test(token)) {
    throw new Error("The token contains spaces or characters a Hugging Face token cannot have.");
  }
  return token;
}

function withToken(headers: Record<string, string>, token: string): Record<string, string> {
  return token ? { ...headers, [TOKEN_HEADER]: token } : headers;
}

/** Whether the service answers a simple (preflight-free) health request. */
async function serviceAnswers(): Promise<boolean> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 3000);
  try {
    await fetch(`${API_BASE}${PREFIX}/health`, { signal: controller.signal });
    return true;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

async function call<T>(path: string, init?: RequestInit, timeoutMs = 15000): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${PREFIX}${path}`, { ...init, signal: controller.signal });
  } catch (error) {
    clearTimeout(timer);
    const aborted = error instanceof DOMException && error.name === "AbortError";
    if (aborted) {
      throw new ApiError("timeout", "The calculator service did not respond in time.", 0);
    }
    // The browser reports a down service and a refused cross-origin (CORS)
    // preflight the same way. A simple GET /health needs no preflight: if it
    // answers, the service is up and this request itself was blocked.
    if (init?.method && init.method !== "GET" && (await serviceAnswers())) {
      throw new ApiError(
        "request_blocked",
        "The calculator service is running, but the browser blocked this request (its cross-origin " +
          "check failed). The service may be an older version that does not accept this request's " +
          "headers; restart it and try again.",
        0,
      );
    }
    throw new ApiError("unreachable", "The calculator service could not be reached.", 0);
  } finally {
    clearTimeout(timer);
  }
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const error = (
      body as {
        error?: {
          code?: string;
          reason?: string;
          message?: string;
          fields?: [];
          model_page?: string;
          token_supplied?: boolean;
          guard?: unknown;
        };
      } | null
    )?.error;
    throw new ApiError(
      error?.code ?? `http_${response.status}`,
      error?.message ?? `The service returned HTTP ${response.status}.`,
      response.status,
      error?.fields ?? [],
      error?.reason,
      typeof error?.model_page === "string" && error.model_page.startsWith("https://huggingface.co/")
        ? error.model_page
        : undefined,
      error?.token_supplied,
      asGuard(error?.guard),
    );
  }
  return body as T;
}

/** The error's guard description, only when it has the expected shape. */
function asGuard(value: unknown): GuardInfo | undefined {
  if (typeof value !== "object" || value === null) return undefined;
  const item = value as Record<string, unknown>;
  if (typeof item.guard !== "string" || typeof item.condition !== "string") return undefined;
  return {
    guard: item.guard,
    location: typeof item.location === "string" ? item.location : "",
    condition: item.condition,
    detail: typeof item.detail === "object" && item.detail !== null ? (item.detail as Record<string, unknown>) : {},
  };
}

export const fetchProfile = () => call<Profile>("/profile");

// Resolution may fetch and parse Hub metadata the first time, so it gets a
// longer client timeout than an estimate.
// ``token`` is the optional Hugging Face token ("" = anonymous). It travels
// only in the TOKEN_HEADER request header, never in the body or the URL.
export const resolveModel = (model_id: string, revision: string, token = "") =>
  call<ModelInfo>(
    "/models/resolve",
    {
      method: "POST",
      headers: withToken({ "Content-Type": "application/json" }, token),
      body: JSON.stringify({ model_id, revision }),
    },
    120000,
  );

// With a token the service re-reads the model's metadata from Hugging Face
// for every estimate (nothing credentialed is cached), so allow longer.
export const postEstimate = (request: EstimateRequest, token = "") =>
  call<EstimateResponse>(
    "/estimate",
    {
      method: "POST",
      headers: withToken({ "Content-Type": "application/json" }, token),
      body: JSON.stringify(request),
    },
    token ? 120000 : 15000,
  );

export interface RecurrentUpperBound {
  case: "within_conservative" | "exceeds_may_fit" | "exceeds_regardless";
  /** Set only when the "exceeds" relation may come from the recurrent overcount. */
  qualifier: string | null;
  note: string | null;
  recurrent_state_bytes: number | null;
  /** The modeled total with the recurrent state set to zero. */
  modeled_total_without_recurrent_bytes: number | null;
  basis: string;
}
