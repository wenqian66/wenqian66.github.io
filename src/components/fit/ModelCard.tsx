import type { EstimateResponse, ModelInfo } from "../../lib/fitApi";
import { formatBytes, formatInt } from "../../lib/format";
import { weightEstimatorLabel } from "../../lib/presentation";
import Disclosure from "./Disclosure";
import TextOnlyNote from "./TextOnlyNote";

export const WEIGHT_PATH_LABELS: Record<ModelInfo["weight_path"], string> = {
  unquantized_per_tensor: "Per-tensor (unquantized)",
  quantized_per_tensor: "Per-layer quantized",
  // The path id only says the estimate starts from checkpoint bytes; whether a
  // runtime layout replaces part of them is reported by the estimate itself.
  checkpoint_bytes: "Checkpoint bytes (quantized format)",
};

/** Compact summary of the loaded model, with the full facts on demand. */
export default function ModelCard({ model, weights = null }: { model: ModelInfo; weights?: EstimateResponse["explanation"]["weights"] | null }) {
  const pathLabel = weights ? weightEstimatorLabel(weights.method, weights.path) : WEIGHT_PATH_LABELS[model.weight_path];
  const rows: [string, string][] = [
    ["Pinned commit", model.revision],
    ["Requested revision", model.requested_revision],
    ["Architecture", model.architecture ?? "—"],
    ["Parameters", model.params_b ? `${model.params_b}B (config estimate)` : "—"],
    ["Weights", model.quantization ? `quantized (${model.quantization})` : (model.config_dtype ?? "—")],
    [
      "Checkpoint",
      `${model.checkpoint.shard_count} safetensors file${model.checkpoint.shard_count === 1 ? "" : "s"} · ${formatInt(
        model.checkpoint.tensor_count,
      )} tensors`,
    ],
    ["Max context", `${formatInt(model.context_limit)} tokens`],
    ["Weight path", pathLabel],
  ];
  return (
    <div className="rounded border border-line bg-canvas/60 p-3">
      <p className="truncate text-sm font-medium" title={model.model_id}>
        {model.model_id}
      </p>
      <p className="mt-0.5 text-xs text-muted">
        <span className="font-mono">@{model.revision.slice(0, 12)}</span>
        {model.requested_revision !== model.revision && <> (from “{model.requested_revision}”)</>} ·{" "}
        {formatBytes(model.checkpoint.total_bytes)} checkpoint · {formatInt(model.context_limit)} max context
      </p>
      <TextOnlyNote model={model} />
      <p className="mt-2 text-xs leading-relaxed text-muted">
        <span className="font-medium text-ink">Metadata provenance:</span>{" "}
        Pinned revision → model config → {model.checkpoint.shard_count} safetensors file{model.checkpoint.shard_count === 1 ? "" : "s"} →{" "}
        {formatInt(model.checkpoint.tensor_count)} tensor headers → {pathLabel}
      </p>
      {weights?.method === "runtime_weight_estimate_marlin_mxfp4" && (
        <p className="mt-1 text-xs text-muted">Non-expert checkpoint baseline plus padded runtime expert layout.</p>
      )}
      <div className="mt-1">
        <Disclosure level="inline" title="Model details">
          <dl className="space-y-0.5 text-xs">
            {rows.map(([label, value]) => (
              <div key={label} className="flex justify-between gap-3">
                <dt className="shrink-0 text-muted">{label}</dt>
                <dd className="min-w-0 text-right font-mono text-[11.5px] break-all">{value}</dd>
              </div>
            ))}
          </dl>
          {weights && (
            <p className="mt-2 break-all text-[11px] text-muted">
              Estimator identifier: <span className="font-mono">{weights.method}</span>
            </p>
          )}
        </Disclosure>
        {model.structure && model.structure.variants.length > 0 && (
          <Disclosure level="inline" title="Layer architecture">
            <LayerArchitecture model={model} />
          </Disclosure>
        )}
      </div>
    </div>
  );
}

const ranges = (items: [number, number][]) =>
  items.map(([a, b]) => (a === b ? `${a}` : `${a}–${b}`)).join(", ");

/** Present (non-null) fields of one returned descriptor part, as "label value" text. */
function fieldText(part: Record<string, unknown>, labels: Record<string, string>): string {
  return Object.entries(labels)
    .filter(([key]) => part[key] !== null && part[key] !== undefined)
    .map(([key, label]) => `${label} ${typeof part[key] === "number" ? formatInt(part[key] as number) : String(part[key])}`)
    .join(" · ");
}

const MIXER_LABELS: Record<string, string> = {
  num_attention_heads: "heads",
  kv_heads: "KV heads",
  head_dim: "head dim",
  sliding_window: "sliding window",
  kv_lora_rank: "KV LoRA rank",
  q_lora_rank: "Q LoRA rank",
  qk_rope_head_dim: "rope dim",
  qk_nope_head_dim: "nope dim",
  v_head_dim: "V head dim",
};
const FFN_LABELS: Record<string, string> = {
  num_experts: "experts",
  top_k: "top-k",
  moe_intermediate_size: "expert intermediate",
  shared_expert_intermediate_size: "shared-expert intermediate",
};

/** Per-layer descriptors grouped by the service into identical-layer variants. */
function LayerArchitecture({ model }: { model: ModelInfo }) {
  const s = model.structure!;
  const totals: [string, number | null][] = [
    ["Hidden size", s.hidden_size],
    ["Attention heads", s.num_attention_heads],
    ["Intermediate size", s.intermediate_size],
    ["Vocabulary", s.vocab_size],
  ];
  const caches = Object.entries(model.layers_by_cache_type ?? {});
  return (
    <div className="space-y-2 text-xs">
      <p className="text-muted">
        {formatInt(s.num_hidden_layers)} layers
        {caches.length > 0 && <> · cache types: {caches.map(([type, count]) => `${type} ×${count}`).join(", ")}</>}
      </p>
      <dl className="space-y-0.5">
        {totals.filter(([, value]) => value !== null && value !== undefined).map(([label, value]) => (
          <div key={label} className="flex justify-between gap-3">
            <dt className="text-muted">{label}</dt>
            <dd className="font-mono text-[11.5px]">{formatInt(value as number)}</dd>
          </div>
        ))}
        {s.tie_word_embeddings !== null && s.tie_word_embeddings !== undefined && (
          <div className="flex justify-between gap-3">
            <dt className="text-muted">Tied embeddings</dt>
            <dd className="font-mono text-[11.5px]">{s.tie_word_embeddings ? "yes" : "no"}</dd>
          </div>
        )}
      </dl>
      <ul className="space-y-1.5">
        {s.variants.map((variant) => {
          const mixer = fieldText(variant.mixer as Record<string, unknown>, MIXER_LABELS);
          const ffn = fieldText(variant.ffn as Record<string, unknown>, FFN_LABELS);
          return (
            <li key={variant.id} className="rounded border border-line p-2">
              <p className="font-medium">
                {formatInt(variant.layer_count)} × {variant.layer_type ?? "layer"}{" "}
                <span className="font-normal text-muted">(layers {ranges(variant.layer_ranges)})</span>
              </p>
              <p className="text-muted">
                Mixer: <span className="font-mono">{variant.mixer.type}</span>{mixer && <> · {mixer}</>}
              </p>
              <p className="text-muted">
                FFN: <span className="font-mono">{variant.ffn.type}</span>{ffn && <> · {ffn}</>}
              </p>
              {variant.cache_type && (
                <p className="text-muted">
                  Cache: <span className="font-mono">{variant.cache_type}</span>
                  {variant.shares_cache && " (shares another layer's cache)"}
                </p>
              )}
              {variant.assumptions.length > 0 && (
                <ul className="mt-0.5 list-disc pl-4 text-muted">
                  {variant.assumptions.map((item, index) => <li key={index}>{item}</li>)}
                </ul>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
