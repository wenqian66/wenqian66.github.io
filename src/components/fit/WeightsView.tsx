import { useState, type ReactNode } from "react";
import type { EstimateResponse, ExpertLayout } from "../../lib/fitApi";
import { formatBytes, formatInt, humanize } from "../../lib/format";
import { STEP_STATUS_LABELS, stepLabel } from "../../lib/presentation";
import { CardRow, StatusPill, type CardSpec } from "./CalcCards";
import Disclosure from "./Disclosure";
import KeyValues from "./KeyValues";

type Weights = EstimateResponse["explanation"]["weights"];
type Step = Record<string, unknown>;

/** Adjustment values the adapter reports, each tied to the loading step that owns it. */
const ADJUSTMENTS = [
  { key: "dtype_conversion_delta", label: "Dtype conversion", step: "dtype_conversion", kind: "delta" },
  { key: "padding_delta", label: "Vocabulary padding", step: "model_specific_loading", kind: "delta" },
  { key: "tying_delta", label: "Embedding tying", step: "model_specific_loading", nested: "tying", kind: "delta" },
  { key: "skipped_bytes", label: "Skipped checkpoint tensors", step: "model_specific_loading", kind: "removed" },
  { key: "buffer_bytes", label: "Registered buffers", step: "registered_buffers", kind: "added" },
] as const;

type AdjustmentState =
  | { state: "change"; value: number }
  | { state: "no_change" }
  | { state: "not_applicable" }
  | { state: "not_modeled"; value: number | null | undefined }
  | { state: "not_reported" }
  | { state: "unknown" };

const SHARDING_LABELS: Record<string, string> = {
  column: "Column-parallel",
  row_weight: "Row-parallel weights",
  row_bias: "Row-parallel biases",
  replicated: "Replicated",
  vocab: "Vocabulary",
  expert: "MoE experts",
  unrecognized: "Unrecognized",
};

function stepStatus(steps: Weights["loading_steps"], name: string, nested?: string): string | undefined {
  const step = steps[name] as Step | undefined;
  if (!step) return undefined;
  const inner = nested ? (step[nested] as Step | undefined) : undefined;
  return (inner?.status as string | undefined) ?? (step.status as string | undefined);
}

function adjustmentState(weights: Weights, item: (typeof ADJUSTMENTS)[number]): AdjustmentState {
  const status = stepStatus(weights.loading_steps, item.step, "nested" in item ? item.nested : undefined);
  if (status === "not_applicable") return { state: "not_applicable" };
  if (!(item.key in weights.loading_adjustments)) {
    return status === "not_modeled" ? { state: "not_modeled", value: undefined } : { state: "not_reported" };
  }
  const value = weights.loading_adjustments[item.key] as number | null;
  if (status === "not_modeled") return { state: "not_modeled", value };
  if (value === null || value === undefined) return { state: "unknown" };
  return value === 0 ? { state: "no_change" } : { state: "change", value };
}

function adjustmentText(item: (typeof ADJUSTMENTS)[number], state: AdjustmentState): string {
  switch (state.state) {
    case "change":
      if (item.kind === "removed") return `${formatBytes(state.value)} not loaded`;
      return `${state.value > 0 ? "+" : ""}${formatBytes(state.value)}`;
    case "no_change":
      return "No change";
    case "not_applicable":
      return "Not applicable";
    case "not_modeled":
      return "Not modeled";
    case "not_reported":
      return "Not reported";
    case "unknown":
      return "Unknown";
  }
}

function joinNames(names: string[]): string {
  return names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}` : names[0];
}

export default function WeightsView({ data }: { data: EstimateResponse }) {
  const weights = data.explanation.weights;
  const [card, setCard] = useState<string | null>(null);
  const files = weights.checkpoint.files;
  const fileBytes = files.every((file) => file.size_bytes !== null)
    ? files.reduce((sum, file) => sum + (file.size_bytes ?? 0), 0)
    : null;
  const tensorBytes = weights.loading_adjustments.checkpoint_total_bytes as number | undefined;
  const states = ADJUSTMENTS.map((item) => ({ item, state: adjustmentState(weights, item) }));
  const changes = states.filter((entry) => entry.state.state === "change");
  const steps = Object.entries(weights.loading_steps);
  const notModeled = steps.filter(([, step]) => step.status === "not_modeled");
  const gaps = data.components.find((item) => item.key === "weights")?.gaps ?? [];

  const cards: CardSpec[] = [
    {
      id: "checkpoint",
      title: "Checkpoint",
      value: `${files.length} ${files.length === 1 ? "file" : "files"}`,
      sub: fileBytes !== null ? `${formatBytes(fileBytes)} on disk` : weights.checkpoint.format,
    },
    {
      id: "tensors",
      title: "Tensor metadata",
      value: `${formatInt(weights.checkpoint.tensor_count)} tensors`,
      sub: tensorBytes !== undefined ? `${formatBytes(tensorBytes)} stored` : "read from headers",
    },
    {
      id: "adjustments",
      title: "Loading adjustments",
      value:
        changes.length > 0
          ? changes.map(({ item, state }) => adjustmentText(item, state)).join(", ")
          : notModeled.length > 0
            ? "Partly not modeled"
            : "No size change",
      sub:
        changes.length > 0
          ? joinNames(changes.map(({ item }) => item.label.toLowerCase()))
          : notModeled.length > 0
            ? `${notModeled.length} of ${steps.length} steps not modeled`
            : "reported for every applicable step",
      tone: notModeled.length > 0 ? "warn" : undefined,
    },
    {
      id: "runtime",
      title: "Runtime modeled",
      value: formatBytes(weights.value_bytes),
      sub: gaps.length > 0 ? "partial: some steps not modeled" : "estimator result",
      tone: gaps.length > 0 ? "warn" : undefined,
      result: true,
    },
    ...(typeof weights.candidate_bytes === "number" ? [{
      id: "candidate",
      title: "Weight candidate",
      value: formatBytes(weights.candidate_bytes),
      sub: (weights.checkpoint_fallback_bytes ?? 0) > 0
        ? `${formatBytes(weights.checkpoint_fallback_bytes)} checkpoint fallback`
        : "fully runtime modeled",
      tone: (weights.checkpoint_fallback_bytes ?? 0) > 0 ? "warn" as const : undefined,
    }] : []),
  ];

  let detail: ReactNode = null;
  if (card === "checkpoint") {
    detail = (
      <div className="space-y-2">
        <p className="text-muted">
          {files.length} {weights.checkpoint.format} {files.length === 1 ? "file" : "files"} selected{" "}
          {weights.checkpoint.selection_source === "index_weight_map"
            ? "from the checkpoint's safetensors index"
            : `by ${humanize(weights.checkpoint.selection_source).toLowerCase()}`}{" "}
          at commit <span className="font-mono text-[13px]">{data.model.revision.slice(0, 12)}</span>.
        </p>
        <ul className="space-y-0.5 font-mono text-[12.5px]">
          {files.map((file) => (
            <li key={file.file} className="flex flex-wrap justify-between gap-x-3">
              <span className="break-all">{file.file}</span>
              <span className="text-muted">{formatBytes(file.size_bytes)}</span>
            </li>
          ))}
        </ul>
        <p className="text-xs text-muted">File sizes include each file's header, so they are not tensor bytes.</p>
      </div>
    );
  } else if (card === "tensors") {
    const summary = weights.loading_adjustments.sharding_summary as Record<string, number> | undefined;
    const summaryTotal = summary ? Object.values(summary).reduce((sum, value) => sum + value, 0) : null;
    // Category counts are shown only when they account for every tensor; on
    // quantized checkpoints they cover only the unquantized tensors.
    const showCategories =
      weights.path === "unquantized_per_tensor" && summary && summaryTotal === weights.checkpoint.tensor_count;
    detail = (
      <div className="space-y-2">
        <p className="text-muted">
          {formatInt(weights.checkpoint.tensor_count)} tensors were read from the safetensors headers. Only names,
          shapes and dtypes are read; weight data is never downloaded.
        </p>
        {tensorBytes !== undefined && (
          <p className="text-muted">
            Stored tensor bytes: <span className="text-ink">{formatBytes(tensorBytes)}</span> (
            {formatInt(tensorBytes)} bytes)
            {fileBytes !== null && fileBytes !== tensorBytes && (
              <>; the files total {formatInt(fileBytes)} bytes because they also hold headers</>
            )}
            .
          </p>
        )}
        {showCategories && summary && (
          <div>
            <p className="text-xs text-muted">Tensors by sharding category (counts, not bytes):</p>
            <ul className="mt-1 flex flex-wrap gap-1.5">
              {Object.entries(summary)
                .filter(([, count]) => count > 0)
                .map(([key, count]) => (
                  <li key={key} className="rounded border border-line px-2 py-0.5 text-xs">
                    {SHARDING_LABELS[key] ?? humanize(key)} <span className="tabular-nums text-muted">{formatInt(count)}</span>
                  </li>
                ))}
            </ul>
          </div>
        )}
        {weights.unrecognized_tensor_count > 0 && (
          <p className="text-warn">
            {formatInt(weights.unrecognized_tensor_count)} tensors matched no loading rule; they are listed in
            Technical details.
          </p>
        )}
      </div>
    );
  } else if (card === "adjustments") {
    const withValue = new Set<string>(ADJUSTMENTS.map((item) => item.step));
    const noChange = states.filter((entry) => entry.state.state === "no_change").map((entry) => entry.item.label);
    const notApplicable = [
      ...states.filter((entry) => entry.state.state === "not_applicable").map((entry) => entry.item.label),
      ...steps
        .filter(([name, step]) => !withValue.has(name) && step.status === "not_applicable")
        .map(([name]) => stepLabel(name)),
    ];
    // Modeled steps whose size is part of the result but not reported separately.
    const modeledInResult = steps.filter(([name, step]) => !withValue.has(name) && step.status === "modeled");
    detail = (
      <div className="space-y-3">
        {modeledInResult.length > 0 && (
          <ul className="space-y-0.5">
            {modeledInResult.map(([name, step]) => (
              <li key={name}>
                {stepLabel(name)}: <strong>modeled</strong>, included in the runtime result
                {step.note ? <span className="text-muted"> ({String(step.note)})</span> : null}
              </li>
            ))}
          </ul>
        )}
        {changes.length > 0 && (
          <ul className="space-y-0.5">
            {changes.map(({ item, state }) => (
              <li key={item.key}>
                {item.label}: <strong className="tabular-nums">{adjustmentText(item, state)}</strong>
              </li>
            ))}
          </ul>
        )}
        {noChange.length > 0 && <p className="text-muted">No size change: {joinNames(noChange).toLowerCase()}.</p>}
        {notApplicable.length > 0 && (
          <p className="text-muted">Not applicable: {joinNames(notApplicable).toLowerCase()}.</p>
        )}
        {notModeled.length > 0 && (
          <div className="rounded border border-warn/40 bg-warn-soft px-3 py-2">
            <p className="font-medium text-warn">Not modeled or retained through fallback</p>
            <ul className="mt-1 space-y-1">
              {notModeled.map(([name, step]) => (
                <li key={name}>
                  {stepLabel(name)}
                  {step.note ? <span className="block text-xs text-muted">{String(step.note)}</span> : null}
                </li>
              ))}
            </ul>
          </div>
        )}
        <Disclosure level="inline" title="All loading steps">
          <ul className="space-y-2">
            {steps.map(([name, step]) => (
              <li key={name}>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-medium">{stepLabel(name)}</span>
                  <StatusPill status={String(step.status)} label={STEP_STATUS_LABELS[String(step.status)]} />
                </div>
                {Boolean(step.note || step.reason) && (
                  <p className="text-xs text-muted">{String(step.note ?? step.reason)}</p>
                )}
                <ul className="mt-0.5 text-xs">
                  {states
                    .filter((entry) => entry.item.step === name)
                    .map(({ item, state }) => (
                      <li key={item.key} className="text-muted">
                        {item.label}: <span className="text-ink">{adjustmentText(item, state)}</span>
                        {state.state === "not_modeled" && typeof state.value === "number" && (
                          <> (partial value reported: {formatBytes(state.value)})</>
                        )}
                      </li>
                    ))}
                </ul>
              </li>
            ))}
          </ul>
        </Disclosure>
      </div>
    );
  } else if (card === "runtime") {
    detail = (
      <div className="space-y-3">
        {weights.path_description && <p className="text-muted">{weights.path_description}</p>}
        <p>
          Result: <strong>{formatBytes(weights.value_bytes)}</strong>{" "}
          <span className="font-mono text-[12.5px] text-muted">({typeof weights.value_bytes === "number" ? `${formatInt(weights.value_bytes)} bytes, per GPU` : "no eligible modeled subtotal"})</span>
        </p>
        <p className="text-xs text-muted">
          This is the estimator's own result, not a sum of the rounded values above.
        </p>
        {gaps.length > 0 ? (
          <p className="text-warn">Not included: {joinNames(gaps.map((gap) => gap.label))}.</p>
        ) : (
          <p className="text-muted">No weight-loading gap was reported for this checkpoint.</p>
        )}
        {weights.quantization && (
          <Disclosure level="inline" title="Quantization environment">
            <p className="mb-2 text-xs text-muted">
              Kernel choice depends on engine environment variables. Values marked unknown were not verified against
              the engine image.
            </p>
            <KeyValues rows={Object.entries(weights.quantization).map(([key, value]) => [humanize(key), value])} />
          </Disclosure>
        )}
        {weights.runtime_layout?.expert_layout && typeof weights.candidate_bytes === "number" && (
          <ExpertLayoutView
            layout={weights.runtime_layout.expert_layout}
            backend={String(weights.runtime_layout.backend ?? "selected")}
            runtimeBytes={weights.candidate_bytes}
          />
        )}
        {weights.runtime_layout && (
          <Disclosure level="inline" title="Runtime weight layout">
            <KeyValues
              rows={Object.entries(weights.runtime_layout)
                .filter(([key]) => key !== "selection_trace" && key !== "expert_layout")
                .map(([key, value]) => [humanize(key), value])}
            />
          </Disclosure>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-4 text-sm">
      <CardRow label="Weight calculation steps" cards={cards} selected={card} onSelect={setCard} />
      {detail ? (
        <div className="rounded border border-line bg-panel p-3">{detail}</div>
      ) : (
        <p className="text-xs text-muted">Select a step to see where its number comes from.</p>
      )}
    </div>
  );
}

/**
 * The quantized expert layout the estimator used for this model and backend.
 * Every number is a returned field; the only arithmetic is the difference of
 * two byte counts produced by the same layout algorithm.
 */
function ExpertLayoutView({
  layout,
  backend,
  runtimeBytes,
}: {
  layout: ExpertLayout;
  backend: string;
  runtimeBytes: number;
}) {
  const rows: [string, number | null, number | null | undefined, number | null][] = [
    ["Hidden size", layout.hidden_size, layout.hidden_size_padded, layout.hidden_size_alignment],
    ["Expert intermediate size", layout.intermediate_size, layout.intermediate_size_padded, layout.intermediate_size_alignment],
  ];
  const delta =
    layout.padded_expert_bytes !== null && layout.unpadded_expert_bytes !== null
      ? layout.padded_expert_bytes - layout.unpadded_expert_bytes
      : null;
  const adds =
    layout.non_expert_bytes !== null &&
    layout.padded_expert_bytes !== null &&
    layout.non_expert_bytes + layout.padded_expert_bytes === runtimeBytes;
  return (
    <div className="rounded border border-line p-3">
      <p className="font-medium">Expert layout for the {backend} kernel</p>
      <p className="mt-0.5 text-xs text-muted">
        {layout.num_layers ?? "?"} layers × {layout.num_experts ?? "?"} experts. The kernel rounds each expert dimension up
        to a multiple of its alignment. The unpadded dimensions are formula inputs,
        not a matched checkpoint tensor subtotal
        {delta !== null && delta > 0
          ? ", and the modeled runtime layout includes that padding."
          : delta === 0
            ? "; these dimensions needed no padding."
            : "."}
      </p>
      <div className="mt-2 overflow-x-auto">
        <table className="w-full text-left text-[13px]">
          <thead className="text-xs text-muted">
            <tr>
              {["Dimension", "Formula input", "Runtime layout", "Multiple of"].map((h) => (
                <th key={h} className="py-1 pr-3 font-normal">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(([label, before, after, align]) => (
              <tr key={label} className="border-t border-line tabular-nums">
                <td className="py-1 pr-3">{label}</td>
                <td className="py-1 pr-3">{before === null ? "not reported" : formatInt(before)}</td>
                <td className="py-1 pr-3">
                  {after === null || after === undefined ? "not reported" : formatInt(after)}
                  {after !== null && after !== undefined && before !== null && after !== before && (
                    <span className="ml-1 text-xs text-warn">+{formatInt(after - before)}</span>
                  )}
                </td>
                <td className="py-1">{align === null ? "—" : formatInt(align)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <dl className="mt-2 grid grid-cols-[1fr_auto] gap-x-4 gap-y-0.5 text-sm tabular-nums">
        <dt className="text-muted">Formula-derived unpadded expert baseline</dt>
        <dd className="text-right">{formatBytes(layout.unpadded_expert_bytes)}</dd>
        <dt className="text-muted">Expert weights after padding</dt>
        <dd className="text-right">{formatBytes(layout.padded_expert_bytes)}</dd>
        <dt className="text-muted">Padding adds</dt>
        <dd className="text-right font-medium">{formatBytes(delta)}</dd>
        <dt className="text-muted">Checkpoint residual fallback</dt>
        <dd className="text-right">{formatBytes(layout.non_expert_bytes)}</dd>
      </dl>
      <p className="mt-2 text-xs text-muted">
        {adds
          ? "The checkpoint residual plus modeled runtime experts equals the mixed weight candidate."
          : "These parts are shown as returned; they are not claimed to add up to the mixed candidate."}{" "}
        This applies to this checkpoint, this kernel and the pinned profile only.
      </p>
    </div>
  );
}
