import { useState } from "react";
import type { EstimateResponse, ExpertTensor, Gap, QuantizationInfo, TensorRecord } from "../../../lib/fitApi";
import { formatBytes, formatInt } from "../../../lib/format";
import { COMPONENT_COLORS, STEP_STATUS_LABELS, stepLabel, weightEstimatorLabel } from "../../../lib/presentation";
import ExpertFfnDiagram from "./ExpertFfnDiagram";
import ExpertTensorSummary from "./ExpertTensorSummary";
import Disclosure from "../Disclosure";
import { CanvasFrame, DetailPanel, Stack, shown, type Detail } from "./Primitives";

/*
 * Weights. Per-tensor records come from tools/memory_adapters/vllm.py
 * _estimate_unquantized_weight_bytes (written where each tensor's runtime
 * bytes are added); paths without them show the stored catalog only. MXFP4
 * expert tensors come from mxfp4_expert_tensors via estimate_runtime_weight_bytes
 * (checkpoint and padded dimensions). Accounting totals are returned values.
 */

const COLOR = COMPONENT_COLORS.weights;
const fmt = (value: number) => formatInt(value);

/** A 2-D extent drawn to scale from real dimensions; added rows/columns hatched. */
function Extent({ rows, cols, padRows = 0, padCols = 0, label }: { rows: number; cols: number; padRows?: number; padCols?: number; label: string }) {
  const R = rows + padRows;
  const C = cols + padCols;
  const W = 240;
  const scale = W / Math.max(R, C);
  // Keep vectors and narrow matrices visible. The caption explicitly says the
  // illustration is not to scale when this minimum display extent is used.
  const w = Math.max(18, C * scale);
  const h = Math.max(18, R * scale);
  return (
    <svg viewBox={`0 0 ${w + 2} ${h + 2}`} className="max-h-56 w-full max-w-xs" role="img" aria-label={label}>
      <defs>
        <pattern id="w-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="3" height="6" fill={COLOR} opacity="0.6" />
        </pattern>
      </defs>
      <rect x={1} y={1} width={w} height={h} fill="url(#w-hatch)" stroke={COLOR} />
      <rect x={1} y={1} width={cols * scale} height={rows * scale} fill={COLOR} opacity={0.85} />
    </svg>
  );
}

function shapeText(shape?: number[]) {
  return shape && shape.length ? `[${shape.map(fmt).join(", ")}]` : "not returned";
}

function dtypeText(dtype?: string) {
  if (!dtype) return "not returned";
  const normalized = dtype.toLowerCase().replace(/^torch\./, "");
  if (normalized === "bfloat16" || normalized === "bf16") return "BF16";
  if (normalized === "float16" || normalized === "fp16" || normalized === "half") return "FP16";
  if (normalized === "float32" || normalized === "fp32" || normalized === "float") return "FP32";
  return dtype.toUpperCase();
}

function tensorAction(tensor: TensorRecord): string {
  if (tensor.status === "stored_only") return "Runtime size is not estimated per tensor on this path; the model total follows the selected estimator boundary.";
  if (tensor.value_source === "checkpoint_fallback") return tensor.reason ?? "The runtime loading rule is unavailable, so only the checkpoint reference is shown.";
  if (tensor.padding_bytes) return "Vocabulary rows are padded to the vLLM runtime boundary.";
  if (tensor.dtype && tensor.runtime_dtype && dtypeText(tensor.dtype) !== dtypeText(tensor.runtime_dtype)) {
    return `Cast from ${dtypeText(tensor.dtype)} to ${dtypeText(tensor.runtime_dtype)} for runtime storage.`;
  }
  if (tensor.shard && tensor.shard !== "replicated") return "Sharded according to the returned tensor-parallel loading record.";
  if (tensor.stored_bytes === tensor.runtime_bytes) return "Runtime calculated — same size.";
  return "Included in the runtime tensor records.";
}

function sameShape(left?: number[], right?: number[]): boolean {
  if (!left || !right || left.length !== right.length) return false;
  return left.every((value, index) => value === right[index]);
}

function TensorComparison({ tensor }: { tensor: TensorRecord }) {
  const fallback = tensor.value_source === "checkpoint_fallback";
  const hasCheckpoint = typeof tensor.stored_bytes === "number";
  const hasRuntime = typeof tensor.runtime_bytes === "number" && !fallback;
  if (fallback) {
    return (
      <div className="rounded border border-warn/50 bg-warn-soft/40 p-3 text-xs">
        <p className="font-medium">Checkpoint fallback</p>
        <p className="mt-1 font-mono">{shown(tensor.checkpoint_fallback_bytes ?? tensor.stored_bytes, fmt)} B</p>
        <p className="mt-1 text-muted">{tensorAction(tensor)}</p>
      </div>
    );
  }
  if (!hasCheckpoint && hasRuntime) {
    return (
      <div className="rounded border border-line bg-canvas/60 p-3 text-xs">
        <p className="font-medium">Modeled runtime</p>
        <p className="mt-1 font-mono">{shown(tensor.runtime_bytes, fmt)} B</p>
      </div>
    );
  }
  const checkpointShape = tensor.shape;
  const runtimeShape = tensor.status === "stored_only"
    ? undefined
    : tensor.padded_rows && checkpointShape?.length
      ? [tensor.padded_rows, ...checkpointShape.slice(1)]
      : checkpointShape;
  const shapeChanged = Boolean(checkpointShape && runtimeShape && !sameShape(checkpointShape, runtimeShape));
  const dtypeChanged = Boolean(tensor.dtype && tensor.runtime_dtype && dtypeText(tensor.dtype) !== dtypeText(tensor.runtime_dtype));
  const sizeChanged = typeof tensor.stored_bytes === "number" && typeof tensor.runtime_bytes === "number"
    ? tensor.stored_bytes !== tensor.runtime_bytes
    : false;
  const changedCell = "bg-warn-soft font-medium text-ink";
  const runtimeUnavailable = tensor.status === "stored_only" || !hasRuntime;
  const result = runtimeUnavailable
    ? "Runtime size not estimated"
    : typeof tensor.stored_bytes !== "number" || typeof tensor.runtime_bytes !== "number"
      ? "Size comparison unavailable"
      : sizeChanged
        ? "Size changed"
        : "Runtime calculated — same size";
  const anyChanged = shapeChanged || dtypeChanged || sizeChanged;

  return (
    <div className="overflow-x-auto rounded border border-line bg-canvas/60 p-2 text-xs">
      <table className="w-full border-collapse" aria-label="Checkpoint and estimated runtime tensor comparison">
        <thead>
          <tr className="border-b border-line text-left">
            <th scope="col" className="px-2 py-1 font-medium">Field</th>
            <th scope="col" className="px-2 py-1 font-medium">Checkpoint</th>
            <th scope="col" className="px-2 py-1 font-medium">Estimated runtime</th>
          </tr>
        </thead>
        <tbody>
          <tr className="border-b border-line/60">
            <th scope="row" className="px-2 py-1 text-left font-medium">Shape</th>
            <td className="px-2 py-1 font-mono">{shapeText(checkpointShape)}</td>
            <td data-changed={shapeChanged || undefined} className={`px-2 py-1 font-mono ${shapeChanged ? changedCell : ""}`}>
              {runtimeUnavailable ? "not estimated" : shapeText(runtimeShape)}
            </td>
          </tr>
          <tr className="border-b border-line/60">
            <th scope="row" className="px-2 py-1 text-left font-medium">Dtype</th>
            <td className="px-2 py-1 font-mono">{dtypeText(tensor.dtype)}</td>
            <td data-changed={dtypeChanged || undefined} className={`px-2 py-1 font-mono ${dtypeChanged ? changedCell : ""}`}>
              {runtimeUnavailable ? "not estimated" : dtypeText(tensor.runtime_dtype)}
            </td>
          </tr>
          <tr>
            <th scope="row" className="px-2 py-1 text-left font-medium">Size</th>
            <td className="px-2 py-1 font-mono">{shown(tensor.stored_bytes, fmt)} B</td>
            <td data-changed={sizeChanged || undefined} className={`px-2 py-1 font-mono ${sizeChanged ? changedCell : ""}`}>
              {runtimeUnavailable ? "not estimated" : `${shown(tensor.runtime_bytes, fmt)} B`}
            </td>
          </tr>
        </tbody>
      </table>
      <p className="mt-2 font-medium">{result}</p>
      {anyChanged && <p className="mt-1 text-muted">{tensorAction(tensor)}</p>}
    </div>
  );
}

export default function WeightsCanvas({ data, previous }: { data: EstimateResponse; previous: EstimateResponse | null }) {
  const w = data.explanation.weights;
  const groups = w.tensors?.layer_groups ?? [];
  const other = w.tensors?.other ?? [];
  const layout = w.runtime_layout?.expert_layout ?? null;
  const hasExpertLayout = w.method === "runtime_weight_estimate_marlin_mxfp4" && Boolean(layout?.tensors_runtime?.length);
  const layerCount = groups.length ? Math.max(...groups.map((g) => g.last_layer)) + 1 : 0;
  const [scope, setScope] = useState<"layer" | "other" | "experts">(hasExpertLayout ? "experts" : "layer");
  const [layer, setLayer] = useState(0);
  const [tensorIndex, setTensorIndex] = useState(0);
  const [expert, setExpert] = useState(0);
  const [sel, setSel] = useState<string>("tensor");
  const files = w.checkpoint.files;
  const fileBytes = files.every((file) => typeof file.size_bytes === "number")
    ? files.reduce((sum, file) => sum + (file.size_bytes as number), 0)
    : null;
  const adj = w.loading_adjustments as Record<string, number | undefined>;
  const prevValue = previous?.explanation.weights.value_bytes;
  const weightComponent = data.components.find((item) => item.key === "weights");
  const weightGaps = weightComponent?.gaps ?? [];
  const blockingWeightGaps = weightGaps.filter((gap) => gap.class === "blocking");
  const pathLabel = weightEstimatorLabel(w.method, w.path);

  const group = groups.find((g) => layer >= g.first_layer && layer <= g.last_layer);
  const list: TensorRecord[] = scope === "layer" ? group?.tensors ?? [] : other;
  const tensor = list[Math.min(tensorIndex, Math.max(0, list.length - 1))];
  const runtimeTensors = layout?.tensors_runtime ?? [];
  const xRt: ExpertTensor | undefined = runtimeTensors[Math.min(tensorIndex, runtimeTensors.length - 1)];
  const layoutDimensions = [
    ["Hidden width", layout?.hidden_size, layout?.hidden_size_padded, layout?.hidden_size_alignment],
    ["Intermediate width", layout?.intermediate_size, layout?.intermediate_size_padded, layout?.intermediate_size_alignment],
  ] as const;
  const availableDimensions = layoutDimensions.filter(([, ...values]) => values.some(value => value != null));
  const checkpointNote = "Checkpoint metadata only. Runtime weights are estimated through the expert-layout path.";
  const numExperts = layout?.num_experts ?? null;

  // Accounting identities on returned values only.
  const recordSum = groups.length && groups.every((g) => g.tensors.every((t) => typeof t.runtime_bytes === "number"))
    ? groups.reduce((sum, g) => sum + (g.last_layer - g.first_layer + 1) * g.tensors.reduce((a, t) => a + (t.runtime_bytes as number) * (t.expert_count ?? 1), 0), 0)
      + other.reduce((sum, t) => sum + (typeof t.runtime_bytes === "number" ? t.runtime_bytes : NaN), 0)
    : null;
  const perTensorParts: [string, number | undefined][] = [["Vocabulary-padding adjustment", adj.padding_delta], ["Embedding tying adjustment", adj.tying_delta], ["Runtime registered buffers", adj.buffer_bytes]];
  const perTensorOperandsComplete = perTensorParts.every(([, value]) => typeof value === "number");
  const perTensorOk = recordSum !== null && !Number.isNaN(recordSum) && perTensorOperandsComplete
    && recordSum + perTensorParts.reduce((sum, [, value]) => sum + (value as number), 0) === w.value_bytes;
  const mxOk = layout && layout.non_expert_bytes !== null && layout.padded_expert_bytes !== null
    && layout.non_expert_bytes + layout.padded_expert_bytes === w.candidate_bytes;

  const countedBytes = weightComponent?.value_bytes;
  const expertCounted = typeof countedBytes === "number" && countedBytes === w.value_bytes
    && countedBytes === layout?.padded_expert_bytes;
  const accountingNote = expertCounted ? "Counted in weight estimate"
    : countedBytes == null ? "No counted weight subtotal returned" : `Counted weight subtotal: ${fmt(countedBytes)} B`;

  const select = (key: string) => setSel(key);
  const switchScope = (next: "layer" | "other" | "experts") => {
    setScope(next);
    setTensorIndex(0);
    setExpert(0);
    setSel("tensor");
  };

  // ---------- tensor view ----------
  let tensorView = null;
  if (hasExpertLayout && scope === "experts" && xRt) {
    const shape = xRt.shape?.slice(1) ?? [];
    const [rows, cols = 1] = shape;
    const selectRecord = (name: string) => {
      const index = runtimeTensors.findIndex(record => record.name === name);
      if (index >= 0) {
        setTensorIndex(index);
        select("tensor");
      }
    };
    tensorView = (
      <div className="@container min-w-0 rounded-lg border border-line bg-panel p-3 shadow-sm">
        <p className="text-xs text-muted">Selected expert tensor layout</p>
        <p className="mt-1 font-semibold">Representative expert layout · {xRt.label}</p>
        <p className="mt-1 text-[11px] text-muted">
          One expert layout · {shown(numExperts, fmt)} local experts per layer · {shown(layout?.num_layers, fmt)} applicable layers
        </p>
        <div className="mt-2 flex flex-wrap gap-1.5">
          {runtimeTensors.map(item => (
            <button key={item.name} type="button" aria-pressed={item.name === xRt.name} onClick={() => selectRecord(item.name)}
              className={`min-h-8 rounded border px-2 font-mono text-[11px] ${item.name === xRt.name ? "border-accent bg-accent-soft" : "border-line"}`}>{item.name}</button>
          ))}
        </div>
        <div className="mt-3 grid items-start gap-3 @min-[18rem]:grid-cols-[2rem_minmax(0,1fr)] @min-[24rem]:grid-cols-[4rem_minmax(0,1fr)]">
          {rows > 0 && cols > 0 && (
            <button type="button" onClick={() => select(availableDimensions.length ? "padding" : "tensor")}
              aria-label="Show Marlin runtime layout details" className="w-8 rounded @min-[24rem]:w-16 focus-visible:outline-2 focus-visible:outline-accent">
              <Extent rows={rows} cols={cols} label={`${xRt.name} modeled runtime layout for one expert: ${shapeText(shape)}`} />
            </button>
          )}
          <div className="min-w-0">
            <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
              <dt className="text-muted">Packed storage shape</dt><dd className="font-mono">{shapeText(shape)}</dd>
              <dt className="text-muted">Storage dtype</dt><dd className="font-mono">{xRt.dtype ?? "Not available"}</dd>
              <dt className="text-muted">Bytes per storage element</dt><dd className="font-mono">{xRt.bytes_per_element == null ? "Not available" : fmt(xRt.bytes_per_element) + " B"}</dd>
            </dl>
            {(xRt.name === "w13_weight" || xRt.name === "w2_weight") && <p className="mt-1 text-xs text-muted">Two FP4 weight values per byte.</p>}
            {availableDimensions.length > 0 && (
              <details className="mt-1 text-xs text-muted">
                <summary className="cursor-pointer">Show layout calculation</summary>
                {availableDimensions.map(([label, original, padded, alignment]) => (
                  <p key={label}>{label} · {shown(original, fmt)} → {shown(padded, fmt)}{alignment != null && ` · alignment ${fmt(alignment)}`}</p>
                ))}
              </details>
            )}
            <ExpertFfnDiagram selected={xRt.name} available={runtimeTensors.map(item => item.name)} onSelect={selectRecord} />
          </div>
        </div>
        <p className="mt-2 text-[11px] text-muted">Shape illustration · not to scale. The hatched extent shows the modeled {String(w.runtime_layout?.backend)} runtime layout.</p>
      </div>
    );
  } else if (tensor) {
    const shape = tensor.shape ?? [];
    const rows = shape[0] ?? 1;
    const cols = shape.length > 1 ? shape.slice(1).reduce((a, b) => a * b, 1) : 1;
    const padRows = !hasExpertLayout && tensor.padded_rows && tensor.padded_rows > rows ? tensor.padded_rows - rows : 0;
    const multi = tensor.expert_count && tensor.expert_count > 1 ? tensor.expert_count : 0;
    tensorView = (
      <Stack label="Tensor" index={Math.min(tensorIndex, list.length - 1)} count={list.length} onChange={(i) => { setTensorIndex(i); setExpert(0); select("tensor"); }}
        title={<span className="break-all font-mono text-xs">{tensor.name}</span>}
        note={multi ? `Expert ${expert + 1} of ${multi}: the ${multi} expert tensors in this layer have identical records, so one is shown.` : undefined}>
        {multi > 0 && (
          <div className="mb-2 flex items-center gap-1 text-xs">
            <span className="text-muted">Expert</span>
            <button type="button" aria-label="Previous expert" disabled={expert <= 0} onClick={() => setExpert(expert - 1)} className="h-8 w-8 rounded border border-line disabled:opacity-40">‹</button>
            <span className="tabular-nums">{expert + 1} of {multi}</span>
            <button type="button" aria-label="Next expert" disabled={expert >= multi - 1} onClick={() => setExpert(expert + 1)} className="h-8 w-8 rounded border border-line disabled:opacity-40">›</button>
          </div>
        )}
        {hasExpertLayout ? (
          <div className="rounded border border-line bg-canvas/60 p-3 text-xs">
            <p>{checkpointNote}</p>
            <p className="mt-1 font-mono">{dtypeText(tensor.dtype)} · {shown(tensor.stored_bytes, fmt)} B</p>
          </div>
        ) : <TensorComparison tensor={tensor} />}
        <div className="mt-2 flex flex-wrap items-start gap-4">
          {shape.length >= 1 && (
            <button type="button" onClick={() => select(padRows ? "vocab_padding" : "tensor")} className="rounded">
              <Extent rows={rows} cols={cols} padRows={padRows} label={`${tensor.name} ${shapeText(shape)}`} />
            </button>
          )}
          <dl className="grid grid-cols-[auto_auto] gap-x-3 gap-y-0.5 text-xs">
            <dt className="text-muted">Shape</dt><dd className="font-mono">{shapeText(shape)}</dd>
            {hasExpertLayout ? null : tensor.value_source === "checkpoint_fallback" ? (
              <><dt className="text-muted">Checkpoint fallback</dt><dd className="font-mono">{shown(tensor.checkpoint_fallback_bytes ?? tensor.stored_bytes, fmt)}</dd>
                <dt className="text-muted">Reason</dt><dd className="text-warn">{tensor.reason ?? "runtime loading rule unavailable"}</dd></>
            ) : tensor.status === "stored_only" ? (
              <><dt className="text-muted">Runtime</dt><dd className="text-warn">not estimated per tensor on this path</dd></>
            ) : (
              <><dt className="text-muted">Estimated runtime dtype</dt><dd className="font-mono">{dtypeText(tensor.runtime_dtype)}</dd>
                <dt className="text-muted">Runtime bytes</dt><dd className="font-mono">{shown(tensor.runtime_bytes, fmt)}</dd>
                {tensor.padding_bytes ? <><dt className="text-muted">Vocab padding</dt><dd className="font-mono">+{fmt(tensor.padding_bytes)} ({fmt(tensor.padded_rows ?? 0)} rows)</dd></> : null}
                <dt className="text-muted">Status</dt><dd className="font-mono">{tensor.status}</dd></>
            )}
          </dl>
        </div>
        <p className="mt-1 text-[11px] text-muted">Shape illustration · not to scale.</p>
      </Stack>
    );
  }

  // ---------- details ----------
  const details: Record<string, Detail> = {
    files: { title: "Selected checkpoint files on disk", meaning: "Bytes of the selected safetensors files. They include file headers; the headers are metadata, not GPU-resident tensors.", values: [["Files", fmt(files.length)], ["File bytes", shown(fileBytes, fmt)]], source: "tools.weight_gib (file selection)" },
    records: { title: "Runtime tensor records · model total", meaning: "Model-wide runtime tensor bytes derived from safetensors header metadata and the pinned loading rules; no weight payload was downloaded.", values: [["Bytes", shown(recordSum, fmt)]], source: "tensor_records" },
    runtime: {
      title: "Runtime-modeled weight subtotal", meaning: w.path_description ?? "The estimator's eligible runtime-modeled weight subtotal, not measured GPU memory.",
      values: [["Bytes", shown(w.value_bytes, fmt)], ["Boundary", w.boundary], ...(prevValue !== undefined && prevValue !== w.value_bytes ? ([["Previous", shown(prevValue, fmt)]] as [string, string][]) : [])],
      step: mxOk ? <>{fmt(layout!.padded_expert_bytes!)} modeled + {fmt(layout!.non_expert_bytes!)} fallback = {fmt(w.candidate_bytes!)}</>
        : perTensorOk ? <>{fmt(recordSum!)} (all runtime tensor records){perTensorParts.map(([label, v]) => ` + ${fmt(v!)} ${label.toLowerCase()}`).join("")} = {shown(w.value_bytes, fmt)}</> : undefined,
      source: w.method,
    },
  };
  if (tensor && scope !== "experts") {
    const tensorValues: [string, string][] = hasExpertLayout
      ? [["Checkpoint", `${dtypeText(tensor.dtype)} · ${shown(tensor.stored_bytes, fmt)} B`]]
      : tensor.value_source === "checkpoint_fallback"
      ? [["Checkpoint fallback", `${dtypeText(tensor.dtype)} · ${shown(tensor.checkpoint_fallback_bytes ?? tensor.stored_bytes, fmt)} B`]]
      : [["Checkpoint", `${dtypeText(tensor.dtype)} · ${shown(tensor.stored_bytes, fmt)} B`], ["Estimated runtime", tensor.status === "stored_only" ? "not estimated" : `${dtypeText(tensor.runtime_dtype)} · ${shown(tensor.runtime_bytes, fmt)} B`]];
    details.tensor = { title: tensor.name, meaning: hasExpertLayout ? "Stored checkpoint tensor." : tensorAction(tensor), values: [...tensorValues, ["Layer index from", w.tensors?.index_source ?? "—"]], source: "tensor_records" };
    if (tensor.padding_bytes) details.vocab_padding = { title: "Vocab padding", meaning: "Embedding and output-head rows are padded to the profile's vocab padding size; the added rows are counted as padding, separately from the tensor's own bytes.", values: [["Rows", fmt(shapeRows(tensor))], ["Padded rows", fmt(tensor.padded_rows ?? 0)], ["Added bytes", fmt(tensor.padding_bytes)]], source: "_estimate_unquantized_weight_bytes (vocab padding)" };
  }
  if (hasExpertLayout && scope === "experts" && xRt && layout) {
    details.tensor = { title: `${xRt.label} (${xRt.name})`, meaning: "A representative modeled MXFP4 runtime tensor. The estimator applies this layout formula to identical experts; it does not measure each expert.", values: [["Modeled runtime shape", shapeText(xRt.shape)], ["Element", `${dtypeText(xRt.dtype)}, ${shown(xRt.bytes_per_element, fmt)} B`], ["All experts, one layer", shown(xRt.bytes, fmt)]], source: "vllm.mxfp4_expert_tensors" };
    details.padding = {
      title: "Kernel padding of this tensor",
      meaning: "The layout uses the returned hidden and intermediate widths.",
      values: availableDimensions.map(([label, original, padded]) => [label, `${shown(original, fmt)} → ${shown(padded, fmt)}`]),
      source: "estimate_mxfp4_marlin_expert_bytes",
    };
  }
  perTensorParts.forEach(([label, value]) => {
    details[`p:${label}`] = {
      title: `${label} · model-wide adjustment`,
      meaning: typeof value === "number" ? (value === 0 ? "No additional bytes were reported for this adjustment." : "The backend reported this model-wide adjustment as part of the runtime estimate.") : "This adjustment was not returned; it is not treated as zero.",
      values: [["Bytes", typeof value === "number" ? fmt(value) : "not returned"]],
      source: "loading_adjustments",
    };
  });
  const q = w.quantization;
  const quantMeta = q ? quantMetaText(q) : null;
  const unknownEnv = q?.unknown_environment?.length ? q.unknown_environment : null;
  // Engine variables with no known value for this image, stated as a fact; why
  // each group stopped is its own reason. Supplying them is not known to be
  // sufficient (other image facts can also be required), so it is not implied.
  const unknownEnvNote = unknownEnv
    ? `Unknown environment variables for this image: ${unknownEnv.join(", ")}. Other facts about the image may also be required.`
    : null;
  // Whole-checkpoint counts from the same quantization provenance; each row
  // only when the response carries the field (older responses do not).
  const num = (value: unknown): value is number => typeof value === "number";
  const quantCountRows: [string, string][] = q
    ? [
        // Units differ per field (tools/memory_adapters/vllm.py): *_tensor_count
        // counts checkpoint tensors; *_layer_count counts fused linear modules
        // (one per layer and fused projection, e.g. layers.0 qkv_proj).
        ...(num(q.quantized_tensor_count) ? ([["Quantized checkpoint tensors", fmt(q.quantized_tensor_count)]] as [string, string][]) : []),
        ...(num(q.quantized_layer_count) ? ([["Quantized linear modules (fused)", fmt(q.quantized_layer_count)]] as [string, string][]) : []),
        ...(num(q.unquantized_layer_count) ? ([["Linear modules left unquantized", fmt(q.unquantized_layer_count)]] as [string, string][]) : []),
        ...(num(q.unresolved_layer_count) ? ([["Linear modules with no resolved kernel", fmt(q.unresolved_layer_count)]] as [string, string][]) : []),
        ...(num(q.expert_fallback_tensor_count) && q.expert_fallback_tensor_count > 0 ? ([["Expert tensors on fallback", fmt(q.expert_fallback_tensor_count)]] as [string, string][]) : []),
        ...(num(q.compute_capability) ? ([["Compute capability the rules used", String(q.compute_capability)]] as [string, string][]) : []),
        ...(num(q.total_checkpoint_bytes) ? ([["Checkpoint bytes (all tensors)", fmt(q.total_checkpoint_bytes)]] as [string, string][]) : []),
        ...(typeof q.is_partial === "boolean" ? ([["Quantized estimate complete", q.is_partial ? "no (partial)" : "yes"]] as [string, string][]) : []),
      ]
    : [];
  (w.quantized_layers?.groups ?? []).forEach((g, i) => {
    details[`q:${i}`] = {
      title: `Quantized modules · ${g.status ?? "status not returned"}`,
      meaning: g.value_source === "checkpoint_fallback"
        ? "The runtime storage calculation did not complete, so this group is shown only at its checkpoint reference."
        : g.backend
        ? `The pinned rules resolved the ${g.backend} kernel for these modules.`
        // The group's own stop reason is its "Reason" row below; the image-wide
        // unknown variables are shown once under the group list, not per group.
        : "The pinned rules did not resolve a kernel for these modules; their kernel weight layout is not modeled.",
      values: [
        ...(quantMeta ? ([["Quantization", quantMeta]] as [string, string][]) : []),
        ...quantCountRows,
        ["Modules", fmt(g.module_count)],
        ["Kernel", g.backend ?? "not resolved"],
        ...(g.reason ? ([["Reason", g.reason]] as [string, string][]) : []),
        ...(g.value_source === "checkpoint_fallback"
          ? ([['Checkpoint fallback', fmt(g.checkpoint_bytes)]] as [string, string][])
          : ([["Checkpoint → runtime", `${fmt(g.checkpoint_bytes)} → ${fmt(g.runtime_bytes!)}`]] as [string, string][])),
        ...(g.examples.length ? ([["Examples", g.examples.join(", ")]] as [string, string][]) : []),
      ],
      tone: g.backend ? undefined : "warn",
      source: "per_tensor_breakdown.layer_breakdown",
    };
  });
  for (const [name, step] of Object.entries(w.loading_steps)) {
    const record = step as Record<string, unknown>;
    details[`step:${name}`] = { title: stepLabel(name), meaning: record.status === "not_modeled" ? "The effect is unknown or retained through the backend's documented fallback; it is not a confirmed zero." : record.status === "not_applicable" ? "Marked not applicable by the loading rules; this is not missing memory." : "Modeled; its known contribution is represented according to the backend result.", values: [["Status", STEP_STATUS_LABELS[String(record.status)] ?? String(record.status)], ["Note", String(record.note ?? record.reason ?? "—")]], tone: record.status === "not_modeled" ? "warn" : undefined, source: "weight_steps" };
  }

  const AccBox = ({ id, title, value, note }: { id: string; title: string; value: string; note?: string }) => (
    <button type="button" aria-pressed={sel === id} onClick={() => select(id)}
      className={`block w-full rounded border px-3 py-2 text-left ${sel === id ? "border-accent bg-accent-soft" : "border-line bg-panel hover:border-accent"}`}>
      <span className="block text-xs text-muted">{title}</span>
      <span className="font-mono text-sm">{value}</span>
      {note && <span className="block text-[11px] text-muted">{note}</span>}
    </button>
  );

  return (
    <CanvasFrame title="How checkpoint weights become estimated runtime weights" branch={pathLabel}
      caption={<>Technical path: <span className="font-mono">{w.method}</span> · boundary: <span className="font-mono">{w.boundary}</span></>}>
      <div className={hasExpertLayout ? "space-y-3 wrap-anywhere" : "space-y-3"}>
        <p className="rounded border border-line bg-canvas/60 px-3 py-2 text-sm leading-relaxed">
          This estimate uses the model configuration and safetensors headers. It does not download weight data or measure GPU memory.
        </p>
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <p className="text-muted">
            <span className="font-medium text-ink">Selected estimator path:</span> {pathLabel}.{" "}
            {w.path_description ?? "The backend did not return a more specific path explanation."}
          </p>
          <span className={`rounded-full border px-2 py-1 font-medium ${blockingWeightGaps.length ? "border-warn/50 bg-warn-soft text-warn" : "border-line bg-panel"}`}>
            Coverage: {blockingWeightGaps.length ? `Partial, ${blockingWeightGaps.length} not counted` : "Complete"}
          </span>
        </div>
        <div className="rounded border border-line bg-panel p-3 text-xs">
          <p className="font-medium">Model-level checkpoint → runtime calculation</p>
          {layout && hasExpertLayout ? (
            <div className="mt-2 grid gap-1 sm:grid-cols-[1fr_auto_1fr_auto_1fr_auto_1fr] sm:items-center">
              <EquationTerm label="Modeled expert runtime" value={layout.padded_expert_bytes}
                note={accountingNote} />
              <span aria-hidden="true">+</span>
              <EquationTerm label="Checkpoint fallback" value={layout.non_expert_bytes} note="Reference only · not counted" />
              <span aria-hidden="true">{mxOk ? "=" : "→"}</span>
              <EquationTerm label="Combined reference" value={w.candidate_bytes} strong
                note={mxOk ? "Runtime estimate + checkpoint fallback" : "Returned model-level candidate"} />
            </div>
          ) : w.path === "unquantized_per_tensor" ? (
            <div className="mt-2 grid gap-1 sm:grid-cols-[1fr_auto_1fr_auto_1fr_auto_1fr_auto_1fr] sm:items-center">
              <EquationTerm label="All runtime tensor records · model total" value={recordSum} />
              <span aria-hidden="true">+</span>
              {perTensorParts.map(([label, value], index) => (
                <div key={label} className="contents">
                  <EquationTerm label={label} value={value} />
                  <span aria-hidden="true">{index === perTensorParts.length - 1 ? "=" : "+"}</span>
                </div>
              ))}
              <EquationTerm label="Runtime-modeled weight subtotal" value={w.value_bytes} strong />
            </div>
          ) : (
            <div className="mt-2 grid gap-1 sm:grid-cols-[1fr_auto_1fr] sm:items-center">
              <div className="rounded border border-line bg-canvas/60 px-2 py-1.5">
                <span className="block text-[11px] text-muted">Selected estimator path</span>
                <span>{pathLabel}</span>
              </div>
              <span aria-hidden="true">→</span>
              <EquationTerm label="Runtime-modeled weight subtotal" value={w.value_bytes} strong />
            </div>
          )}
          {hasExpertLayout && layout ? (
            <details className="mt-2">
              <summary className="cursor-pointer">How is the checkpoint fallback obtained?</summary>
              <p className="mt-1 text-muted">Selected checkpoint-file bytes minus the formula-derived expert checkpoint bytes. Runtime storage for this remainder has not been modeled.</p>
              {fileBytes != null && files.length > 0 && layout.unpadded_expert_bytes != null && layout.non_expert_bytes === fileBytes - layout.unpadded_expert_bytes && (
                <p className="mt-1 font-mono">{fmt(fileBytes)} B − {fmt(layout.unpadded_expert_bytes)} B = {fmt(layout.non_expert_bytes)} B</p>
              )}
              {w.fallback_items?.filter(item => item.kind !== "checkpoint_residual").map((item, index) => (
                <p key={index} className="mt-1 text-muted">Additional checkpoint fallback · {item.name} · {fmt(item.checkpoint_bytes)} B</p>
              ))}
            </details>
          ) : <p className="mt-2 text-muted">Every number above is a backend-returned operand or total. Checkpoint-file bytes and estimated GPU tensor bytes have different boundaries even when their rounded GiB labels match.</p>}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {hasExpertLayout && <ScopeChip on={scope === "experts"} onClick={() => switchScope("experts")}>Expert runtime layout</ScopeChip>}
          <ScopeChip on={scope === "layer"} onClick={() => switchScope("layer")}>{hasExpertLayout ? "Checkpoint layer tensors" : "Layer tensors"}</ScopeChip>
          <ScopeChip on={scope === "other"} onClick={() => switchScope("other")}>{hasExpertLayout ? "Checkpoint other tensors" : "Other tensors"} ({other.length})</ScopeChip>
          <span className="ml-auto text-[11px] text-muted">{w.tensors ? `${fmt(w.tensors.tensor_count)} checkpoint tensors` : hasExpertLayout ? `${fmt(w.checkpoint.tensor_count)} checkpoint tensors` : "tensor records not returned"}</span>
        </div>
        {scope === "layer" && layerCount > 0 && (
          <div className="flex items-center gap-2">
            <span className="text-xs text-muted">Layer</span>
            <div className="grid flex-1 gap-[2px]" style={{ gridTemplateColumns: `repeat(${Math.min(layerCount, 64)}, minmax(0,1fr))` }}>
              {Array.from({ length: layerCount }, (_, i) => (
                <button key={i} type="button" aria-label={`Select layer ${i + 1} of ${layerCount}, source index ${i}`} aria-pressed={i === layer} onClick={() => { setLayer(i); setTensorIndex(0); setSel("tensor"); }}
                  className={`h-3 rounded-[2px] ${i === layer ? "bg-accent" : "bg-line hover:bg-muted"}`} />
              ))}
            </div>
            <span className="w-40 text-right text-xs tabular-nums">Layer {layer + 1} of {layerCount} · source index {layer}</span>
          </div>
        )}
        <div className="grid gap-4 lg:grid-cols-[9rem_minmax(0,1fr)_15rem]">
          <AccBox id="files" title={`Checkpoint files on disk · includes file headers (${files.length})`} value={formatBytes(fileBytes)} note={`${shown(fileBytes, fmt)} exact bytes; headers are not GPU-resident tensors`} />
          <div className="min-w-0">{tensorView ?? <p className="text-sm text-muted">No tensors in this scope.</p>}</div>
          {hasExpertLayout && layout ? (
            scope === "experts" && xRt ? <ExpertTensorSummary record={xRt} layout={layout} /> : null
          ) : (
            <div className="space-y-2">
              {w.quantized_layers ? (
                <>
                {quantMeta && <p className="text-[11px] text-muted">{quantMeta}</p>}
                {w.quantized_layers.groups.map((g, i) => (
                  <AccBox key={i} id={`q:${i}`} title={`${g.module_count} modules · ${g.status ?? "status ?"}`} value={g.value_source === "checkpoint_fallback" ? `Checkpoint fallback ${formatBytes(g.checkpoint_bytes)}` : `${formatBytes(g.checkpoint_bytes)} → ${formatBytes(g.runtime_bytes)}`}
                    note={g.backend ? (g.reason ? `${g.backend} · ${g.reason}` : g.backend) : g.reason ? `Kernel not resolved: ${g.reason}` : "Kernel not resolved"} />
                ))}
                {unknownEnvNote && w.quantized_layers.groups.some((g) => !g.backend) && (
                  <p className="text-[11px] text-warn">{unknownEnvNote}</p>
                )}
                </>
              ) : (
                <>
                  <AccBox id="records" title="Runtime tensor records · derived from header metadata · model total" value={recordSum !== null && !Number.isNaN(recordSum) ? formatBytes(recordSum) : "not complete"} />
                  {perTensorParts.map(([label, v]) => <AccBox key={label} id={`p:${label}`} title={`${label} · model-wide`} value={v === undefined ? "not returned" : v === 0 ? "None" : `${v > 0 ? "+" : ""}${formatBytes(v)}`} note={v === 0 ? "0 B exact" : undefined} />)}
                </>
              )}
              {(w.fallback_items ?? []).map((item, index) => (
                <AccBox key={`${item.kind}:${item.name}:${index}`} id={`fallback:${index}`} title={`Checkpoint fallback · ${item.name}`} value={formatBytes(item.checkpoint_bytes)} note={item.detail ?? item.reason} />
              ))}
              <AccBox id="runtime" title={`Runtime-modeled weight subtotal${mxOk || perTensorOk ? " (=)" : ""}`} value={formatBytes(w.value_bytes)} note={prevValue !== undefined && prevValue !== w.value_bytes ? `was ${formatBytes(prevValue)}` : undefined} />
              {typeof w.candidate_bytes === "number" && <AccBox id="candidate" title="Mixed weight candidate" value={formatBytes(w.candidate_bytes)} note="runtime-modeled subtotal plus checkpoint fallback" />}
            </div>
          )}
        </div>
        <div className="flex flex-wrap gap-1.5">
          {Object.entries(w.loading_steps).map(([name, step]) => {
            const status = String((step as Record<string, unknown>).status);
            return (
              <button key={name} type="button" aria-pressed={sel === `step:${name}`} onClick={() => select(`step:${name}`)}
                className={`min-h-8 rounded-full border px-2.5 text-xs ${sel === `step:${name}` ? "border-accent bg-accent-soft" : "border-line"} ${status === "not_modeled" ? "text-warn" : status === "not_applicable" ? "text-muted" : ""}`}>
                {stepLabel(name)} · {STEP_STATUS_LABELS[status] ?? status}
              </button>
            );
          })}
        </div>
        <details className="rounded border border-line px-3 py-2 text-xs">
          <summary className="cursor-pointer font-medium">What the coverage statuses mean</summary>
          <dl className="mt-2 space-y-1">
            <div><dt className="inline font-medium">Modeled:</dt> <dd className="inline text-muted">the estimator calculated this step and represents its known contribution according to the backend result.</dd></div>
            <div><dt className="inline font-medium">Not applicable:</dt> <dd className="inline text-muted">the step does not apply to this model and configuration; it is not missing memory.</dd></div>
            <div><dt className="inline font-medium text-warn">Not modeled:</dt> <dd className="inline text-muted">the effect is unknown or retained through a documented fallback; the displayed total is not a confirmed complete runtime allocation.</dd></div>
          </dl>
        </details>
        <DetailPanel detail={details[sel] ?? details.runtime} accent={COLOR} />
        {blockingWeightGaps.length > 0 && <WeightGapList gaps={blockingWeightGaps} />}
        <Disclosure level="inline" title="What this weight estimate includes">
          <WeightAssumptionList w={w} />
        </Disclosure>
        {numExperts !== null && (!hasExpertLayout || expertCounted) && (
          <p className="text-[11px] text-muted">{fmt(numExperts)} experts per layer are resident and counted in weights. Which experts a token is routed to is not modeled; routing does not change the resident weights.</p>
        )}
      </div>
    </CanvasFrame>
  );
}

function EquationTerm({ label, value, note, strong = false }: { label: string; note?: string; value: number | null | undefined; strong?: boolean }) {
  return (
    <div className={`rounded border px-2 py-1.5 ${strong ? "border-accent bg-accent-soft" : "border-line bg-canvas/60"}`}>
      <span className="block text-[11px] text-muted">{label}</span>
      <span className={`block font-mono tabular-nums ${strong ? "font-semibold" : ""}`}>
        {typeof value === "number" ? <>{formatBytes(value)} <span className="text-[10px] text-muted">({fmt(value)} B)</span></> : "not returned"}
      </span>
      {note && <span className="block text-[11px] text-muted">{note}</span>}
    </div>
  );
}

function gapGroup(gap: Gap): "Canonical loading-step gaps" | "Backend-selection or layout gaps" | "Other scoped coverage items" {
  const text = `${gap.id} ${gap.label}`.toLowerCase();
  if (["dtype", "sharding", "quant", "model_specific", "registered_buffer"].some((token) => text.includes(token))) {
    return "Canonical loading-step gaps";
  }
  if (["backend", "kernel", "layout", "workspace"].some((token) => text.includes(token))) {
    return "Backend-selection or layout gaps";
  }
  return "Other scoped coverage items";
}

function WeightGapList({ gaps }: { gaps: Gap[] }) {
  const headings = ["Canonical loading-step gaps", "Backend-selection or layout gaps", "Other scoped coverage items"] as const;
  return (
    <section className="rounded border border-warn/50 bg-warn-soft p-3 text-xs" aria-labelledby="partial-weights-heading">
      <h3 id="partial-weights-heading" className="font-semibold text-warn">Why this estimate is partial · {gaps.length} not counted</h3>
      <p className="mt-1 text-muted">Every weight-related backend coverage item behind this count is listed separately.</p>
      <div className="mt-2 grid gap-2 sm:grid-cols-3">
        {headings.map((heading) => {
          const items = gaps.filter((gap) => gapGroup(gap) === heading);
          if (!items.length) return null;
          return (
            <div key={heading}>
              <h4 className="font-medium">{heading}</h4>
              <ul className="mt-1 list-disc space-y-1 pl-4">
                {items.map((gap) => <li key={gap.id}>{gap.label}<span className="block break-all font-mono text-[10px] text-muted">{gap.id}</span></li>)}
              </ul>
            </div>
          );
        })}
      </div>
    </section>
  );
}

/**
 * Loading steps grouped by the status the estimator gave them, plus the
 * weights rule record's own notes and any unverified assumptions (when the
 * response carries them; older responses have only the steps).
 */
function WeightAssumptionList({ w }: { w: EstimateResponse["explanation"]["weights"] }) {
  const steps = Object.entries(w.loading_steps).map(([name, step]) => ({
    name,
    status: String((step as Record<string, unknown>).status),
    note: (step as Record<string, unknown>).note ?? (step as Record<string, unknown>).reason,
  }));
  const groups: [string, string][] = [
    ["modeled", "Included"],
    ["not_modeled", "Not modeled or retained through fallback"],
    ["not_applicable", "Not applicable"],
  ];
  const known = new Set(groups.map(([status]) => status));
  const other = steps.filter((step) => !known.has(step.status));
  const notes = w.assumptions?.rule_record ?? [];
  const unverified = w.assumptions?.unverified ?? [];
  return (
    <div className="space-y-2 text-xs">
      {[...groups, ...(other.length ? ([["__other", "Other status"]] as [string, string][]) : [])].map(([status, label]) => {
        const items = status === "__other" ? other : steps.filter((step) => step.status === status);
        if (!items.length) return null;
        return (
          <div key={status}>
            <p className={status === "not_modeled" ? "text-warn" : "text-muted"}>{label}</p>
            <ul className="list-disc pl-5">
              {items.map((step) => (
                <li key={step.name}>
                  {stepLabel(step.name)}
                  {status === "__other" && ` (${step.status})`}
                  {step.note ? <span className="text-muted"> — {String(step.note)}</span> : null}
                </li>
              ))}
            </ul>
          </div>
        );
      })}
      {notes.length > 0 && (
        <div>
          <p className="text-muted">Estimator rule record</p>
          <ul className="list-disc pl-5 font-mono text-[11px] break-all">
            {notes.map((item, index) => <li key={index}>{item}</li>)}
            {w.assumptions?.rule_record_truncated && <li>…more in the estimator's rule record</li>}
          </ul>
        </div>
      )}
      {unverified.length > 0 && (
        <div>
          <p className="text-warn">Unverified assumptions</p>
          <ul className="list-disc pl-5">{unverified.map((item, index) => <li key={index}>{item}</li>)}</ul>
        </div>
      )}
      {!steps.length && !notes.length && !unverified.length && <p className="text-muted">This response lists no loading steps or assumptions.</p>}
    </div>
  );
}

/** "awq · auto_awq · 4-bit · group 128" from the returned quantization fields that are present. */
function quantMetaText(q: QuantizationInfo): string | null {
  const parts = [
    q.method ?? null,
    q.vllm_method && q.vllm_method !== q.method ? q.vllm_method : null,
    typeof q.bits === "number" ? `${q.bits}-bit` : null,
    typeof q.group_size === "number" ? `group ${q.group_size}` : null,
    q.linear_backend ? `linear backend ${q.linear_backend}` : null,
  ].filter((part): part is string => Boolean(part));
  return parts.length ? parts.join(" · ") : null;
}

function shapeRows(tensor: TensorRecord): number {
  return tensor.shape?.[0] ?? 0;
}

function ScopeChip({ on, onClick, children }: { on: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button type="button" aria-pressed={on} onClick={onClick}
      className={`min-h-9 rounded border px-3 text-sm ${on ? "border-accent bg-accent-soft font-medium" : "border-line"}`}>{children}</button>
  );
}
