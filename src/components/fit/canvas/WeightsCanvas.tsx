import { useState } from "react";
import type { EstimateResponse, ExpertTensor, QuantizationInfo, TensorRecord } from "../../../lib/fitApi";
import { formatBytes, formatInt } from "../../../lib/format";
import { COMPONENT_COLORS, STEP_STATUS_LABELS, stepLabel } from "../../../lib/presentation";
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
const HATCH = `repeating-linear-gradient(45deg, ${COLOR} 0 3px, transparent 3px 6px)`;

/** A 2-D extent drawn to scale from real dimensions; added rows/columns hatched. */
function Extent({ rows, cols, padRows = 0, padCols = 0, label }: { rows: number; cols: number; padRows?: number; padCols?: number; label: string }) {
  const R = rows + padRows;
  const C = cols + padCols;
  const W = 240;
  const scale = W / Math.max(R, C);
  const w = Math.max(4, C * scale);
  const h = Math.max(4, R * scale);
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

/** Zoom on the corner where padding is added: the last k rows and columns. */
function CornerZoom({ padRows, padCols }: { padRows: number; padCols: number }) {
  const k = Math.max(padRows, padCols, 1) * 4;
  const S = 120;
  const u = S / k;
  return (
    <figure className="rounded border border-warn/50 bg-warn-soft/40 p-2">
      <svg viewBox={`0 0 ${S + 2} ${S + 2}`} className="h-32 w-32" role="img"
        aria-label={`Corner zoom: last ${k} rows and columns, ${padRows} rows and ${padCols} columns added`}>
        <rect x={1} y={1} width={S} height={S} fill="url(#w-hatch)" stroke={COLOR} />
        <rect x={1} y={1} width={(k - padCols) * u} height={(k - padRows) * u} fill={COLOR} opacity={0.85} />
      </svg>
      <figcaption className="text-[11px] text-muted">Corner zoom: last {fmt(k)} rows and columns. Added: {fmt(padRows)} rows, {fmt(padCols)} columns.</figcaption>
    </figure>
  );
}

function shapeText(shape?: number[]) {
  return shape && shape.length ? `[${shape.map(fmt).join(", ")}]` : "not returned";
}

export default function WeightsCanvas({ data, previous }: { data: EstimateResponse; previous: EstimateResponse | null }) {
  const w = data.explanation.weights;
  const groups = w.tensors?.layer_groups ?? [];
  const other = w.tensors?.other ?? [];
  const layout = w.runtime_layout?.expert_layout ?? null;
  const hasExpertLayout = Boolean(layout?.tensors_checkpoint?.length && layout?.tensors_runtime?.length);
  const layerCount = groups.length ? Math.max(...groups.map((g) => g.last_layer)) + 1 : 0;
  const [scope, setScope] = useState<"layer" | "other" | "experts">(hasExpertLayout ? "experts" : "layer");
  const [layer, setLayer] = useState(0);
  const [tensorIndex, setTensorIndex] = useState(0);
  const [expert, setExpert] = useState(0);
  const [form, setForm] = useState<"stored" | "runtime">("runtime");
  const [sel, setSel] = useState<string>("tensor");
  const files = w.checkpoint.files.filter((file) => typeof file.size_bytes === "number") as { file: string; size_bytes: number }[];
  const fileBytes = files.reduce((sum, file) => sum + file.size_bytes, 0);
  const adj = w.loading_adjustments as Record<string, number | undefined>;
  const prevValue = previous?.explanation.weights.value_bytes;

  const group = groups.find((g) => layer >= g.first_layer && layer <= g.last_layer);
  const list: TensorRecord[] = scope === "layer" ? group?.tensors ?? [] : other;
  const tensor = list[Math.min(tensorIndex, Math.max(0, list.length - 1))];
  const expertTensorsCk = layout?.tensors_checkpoint ?? [];
  const expertTensorsRt = layout?.tensors_runtime ?? [];
  const xIndex = Math.min(tensorIndex, Math.max(0, expertTensorsCk.length - 1));
  const xCk: ExpertTensor | undefined = expertTensorsCk[xIndex];
  const xRt: ExpertTensor | undefined = expertTensorsRt.find((item) => item.name === xCk?.name);
  const numExperts = layout?.num_experts ?? null;

  // Accounting identities on returned values only.
  const recordSum = groups.length && groups.every((g) => g.tensors.every((t) => typeof t.runtime_bytes === "number"))
    ? groups.reduce((sum, g) => sum + (g.last_layer - g.first_layer + 1) * g.tensors.reduce((a, t) => a + (t.runtime_bytes as number) * (t.expert_count ?? 1), 0), 0)
      + other.reduce((sum, t) => sum + (typeof t.runtime_bytes === "number" ? t.runtime_bytes : NaN), 0)
    : null;
  const perTensorParts: [string, number | undefined][] = [["Vocab padding", adj.padding_delta], ["Tying", adj.tying_delta], ["Registered buffers", adj.buffer_bytes]];
  const perTensorOk = recordSum !== null && !Number.isNaN(recordSum)
    && recordSum + perTensorParts.reduce((sum, [, v]) => sum + (v ?? 0), 0) === w.value_bytes;
  const mxOk = layout && layout.non_expert_bytes !== null && layout.padded_expert_bytes !== null && layout.non_expert_bytes + layout.padded_expert_bytes === w.value_bytes;

  const select = (key: string) => setSel(key);

  // ---------- tensor view ----------
  let tensorView = null;
  if (scope === "experts" && xCk && xRt) {
    const [, r0, c0] = xCk.shape;
    const [, r1, c1] = xRt.shape;
    tensorView = (
      <Stack label="Expert" index={expert} count={numExperts ?? 1} onChange={setExpert}
        title={<>{xCk.label} <span className="font-normal text-muted">· expert {expert + 1}</span></>}
        note={`Representative: all ${numExperts ?? "?"} experts of every layer have this same tensor shape in the layout formula; they are not individually measured.`}>
        <div className="flex flex-wrap gap-1.5">
          {expertTensorsCk.map((item, index) => (
            <button key={item.name} type="button" aria-pressed={index === xIndex} onClick={() => { setTensorIndex(index); select("tensor"); }}
              className={`min-h-8 rounded border px-2 font-mono text-[11px] ${index === xIndex ? "border-accent bg-accent-soft" : "border-line"}`}>{item.name}</button>
          ))}
        </div>
        <div className="mt-3 flex flex-wrap items-start gap-4">
          <button type="button" onClick={() => select("padding")} aria-pressed={sel === "padding"} className="rounded focus-visible:outline">
            <Extent rows={r0} cols={c0} padRows={(r1 ?? r0) - r0} padCols={(c1 ?? c0) - c0}
              label={`${xCk.name} for one expert: ${r0} by ${c0} at checkpoint dimensions, ${r1} by ${c1} after padding`} />
          </button>
          {sel === "padding" && <CornerZoom padRows={(r1 ?? r0) - r0} padCols={(c1 ?? c0) - c0} />}
          <dl className="grid grid-cols-[auto_auto] gap-x-3 gap-y-0.5 text-xs">
            <dt className="text-muted">One expert, checkpoint</dt><dd className="font-mono">[{fmt(r0)}, {c0 !== undefined ? fmt(c0) : "—"}]</dd>
            <dt className="text-muted">One expert, runtime</dt><dd className="font-mono">[{fmt(r1)}, {c1 !== undefined ? fmt(c1) : "—"}]</dd>
            <dt className="text-muted">Storage</dt><dd className="font-mono">{xCk.dtype} · {xCk.bytes_per_element} B</dd>
            <dt className="text-muted">All experts, one layer</dt><dd className="font-mono">{formatBytes(xCk.bytes)} → {formatBytes(xRt.bytes)}</dd>
          </dl>
        </div>
        <p className="mt-1 text-[11px] text-muted">Solid: checkpoint extent · hatched: rows/columns added for the {String(w.runtime_layout?.backend)} kernel. Select the drawing for the padding detail.</p>
      </Stack>
    );
  } else if (tensor) {
    const shape = tensor.shape ?? [];
    const rows = shape[0] ?? 1;
    const cols = shape.length > 1 ? shape.slice(1).reduce((a, b) => a * b, 1) : 1;
    const padRows = form === "runtime" && tensor.padded_rows && tensor.padded_rows > rows ? tensor.padded_rows - rows : 0;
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
        <div role="tablist" aria-label="Representation" className="inline-flex rounded border border-line text-xs">
          {(["stored", "runtime"] as const).map((item) => (
            <button key={item} role="tab" aria-selected={form === item} type="button" onClick={() => setForm(item)}
              className={`min-h-8 px-3 ${form === item ? "bg-accent text-white" : ""}`}>{item === "stored" ? "Stored" : "Runtime"}</button>
          ))}
        </div>
        <div className="mt-2 flex flex-wrap items-start gap-4">
          {shape.length >= 1 && (
            <button type="button" onClick={() => select(padRows ? "vocab_padding" : "tensor")} className="rounded">
              <Extent rows={rows} cols={cols} padRows={padRows} label={`${tensor.name} ${shapeText(shape)}`} />
            </button>
          )}
          <dl className="grid grid-cols-[auto_auto] gap-x-3 gap-y-0.5 text-xs">
            <dt className="text-muted">Shape</dt><dd className="font-mono">{shapeText(shape)}</dd>
            {form === "stored" ? (
              <><dt className="text-muted">Stored dtype</dt><dd className="font-mono">{tensor.dtype ?? "not returned"}</dd>
                <dt className="text-muted">Stored bytes</dt><dd className="font-mono">{shown(tensor.stored_bytes, fmt)}</dd></>
            ) : tensor.status === "stored_only" ? (
              <><dt className="text-muted">Runtime</dt><dd className="text-warn">not estimated per tensor on this path</dd></>
            ) : (
              <><dt className="text-muted">Runtime dtype</dt><dd className="font-mono">{tensor.runtime_dtype ?? "not returned"}</dd>
                <dt className="text-muted">Runtime bytes</dt><dd className="font-mono">{shown(tensor.runtime_bytes, fmt)}</dd>
                {tensor.padding_bytes ? <><dt className="text-muted">Vocab padding</dt><dd className="font-mono">+{fmt(tensor.padding_bytes)} ({fmt(tensor.padded_rows ?? 0)} rows)</dd></> : null}
                <dt className="text-muted">Status</dt><dd className="font-mono">{tensor.status}</dd></>
            )}
          </dl>
        </div>
      </Stack>
    );
  }

  // ---------- details ----------
  const details: Record<string, Detail> = {
    files: { title: "Selected checkpoint files", meaning: "Bytes of the selected safetensors files. They include each file's header.", values: [["Files", fmt(files.length)], ["File bytes", fmt(fileBytes)]], source: "tools.weight_gib (file selection)" },
    runtime: {
      title: "Runtime weights", meaning: w.path_description ?? "The estimator's weight result.",
      values: [["Bytes", fmt(w.value_bytes)], ["Boundary", w.boundary], ...(prevValue !== undefined && prevValue !== w.value_bytes ? ([["Previous", fmt(prevValue)]] as [string, string][]) : [])],
      step: mxOk ? <>{fmt(layout!.non_expert_bytes!)} + {fmt(layout!.padded_expert_bytes!)} = {fmt(w.value_bytes)}</>
        : perTensorOk ? <>{fmt(recordSum!)} (tensor records){perTensorParts.map(([label, v]) => ` + ${fmt(v ?? 0)} ${label.toLowerCase()}`).join("")} = {fmt(w.value_bytes)}</> : undefined,
      source: w.method,
    },
  };
  if (tensor && scope !== "experts") {
    details.tensor = { title: tensor.name, meaning: tensor.status === "stored_only" ? "A checkpoint tensor. This weight path does not estimate runtime bytes per tensor." : `How this tensor is loaded: ${tensor.status}.`, values: [["Stored", `${tensor.dtype ?? "?"} · ${shown(tensor.stored_bytes, fmt)} B`], ["Runtime", tensor.status === "stored_only" ? "not estimated" : `${tensor.runtime_dtype ?? "?"} · ${shown(tensor.runtime_bytes, fmt)} B`], ["Layer index from", w.tensors?.index_source ?? "—"]], source: "tensor_records" };
    if (tensor.padding_bytes) details.vocab_padding = { title: "Vocab padding", meaning: "Embedding and output-head rows are padded to the profile's vocab padding size; the added rows are counted as padding, separately from the tensor's own bytes.", values: [["Rows", fmt(shapeRows(tensor))], ["Padded rows", fmt(tensor.padded_rows ?? 0)], ["Added bytes", fmt(tensor.padding_bytes)]], source: "_estimate_unquantized_weight_bytes (vocab padding)" };
  }
  if (xCk && xRt && layout) {
    details.tensor = { title: `${xCk.label} (${xCk.name})`, meaning: "A packed MXFP4 expert tensor as the layout formula sizes it, for all experts of one layer.", values: [["Shape, checkpoint", shapeText(xCk.shape)], ["Shape, runtime", shapeText(xRt.shape)], ["Element", `${xCk.dtype}, ${xCk.bytes_per_element} B`], ["Bytes per layer", `${fmt(xCk.bytes)} → ${fmt(xRt.bytes)}`]], source: "vllm.mxfp4_expert_tensors" };
    details.padding = { title: "Kernel padding of this tensor", meaning: `The ${String(w.runtime_layout?.backend)} layout rounds hidden ${fmt(layout.hidden_size ?? 0)} → ${fmt(layout.hidden_size_padded ?? 0)} (multiple of ${layout.hidden_size_alignment}) and intermediate ${fmt(layout.intermediate_size ?? 0)} → ${fmt(layout.intermediate_size_padded ?? 0)} (multiple of ${layout.intermediate_size_alignment}).`, values: [["Per layer, checkpoint", fmt(xCk.bytes)], ["Per layer, runtime", fmt(xRt.bytes)], ["Layers", shown(layout.num_layers, fmt)]], source: `estimate_mxfp4_marlin_expert_bytes · ${String(w.runtime_layout?.profile_id)}` };
    details.experts = { title: "Expert tensors: checkpoint → runtime", meaning: "Before and after the kernel layout. The runtime value already includes the padding; it is not added again.", values: [["Checkpoint dimensions", shown(layout.unpadded_expert_bytes, fmt)], ["Runtime layout", shown(layout.padded_expert_bytes, fmt)], ["Of which padding", layout.padded_expert_bytes !== null && layout.unpadded_expert_bytes !== null ? fmt(layout.padded_expert_bytes - layout.unpadded_expert_bytes) : "not returned"]], source: "expert_layout" };
    details.residual = { title: "Checkpoint bytes not assigned to experts", meaning: "Selected file bytes minus the expert bytes at checkpoint dimensions. This share includes file headers; it is not a verified sum of non-expert tensors.", values: [["Bytes", shown(layout.non_expert_bytes, fmt)]], source: "estimate_runtime_weight_bytes" };
  }
  const q = w.quantization;
  const quantMeta = q ? quantMetaText(q) : null;
  const unknownEnv = q?.unknown_environment?.length ? q.unknown_environment : null;
  // Variables the kernel selection stopped on. Supplying them is not known to
  // be sufficient (other image facts can also be required), so it is not implied.
  const unknownEnvNote = unknownEnv
    ? `Kernel selection stopped on engine variables with no known value for this image: ${unknownEnv.join(", ")}. Other facts about the image may also be required.`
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
      meaning: g.backend
        ? `The pinned rules resolved the ${g.backend} kernel for these modules.`
        : `The pinned rules did not resolve a kernel for these modules; their kernel weight layout is not modeled.${unknownEnvNote ? ` ${unknownEnvNote}` : ""}`,
      values: [
        ...(quantMeta ? ([["Quantization", quantMeta]] as [string, string][]) : []),
        ...quantCountRows,
        ["Modules", fmt(g.module_count)],
        ["Kernel", g.backend ?? "not resolved"],
        ...(g.reason ? ([["Reason", g.reason]] as [string, string][]) : []),
        ["Checkpoint → runtime", `${fmt(g.checkpoint_bytes)} → ${fmt(g.runtime_bytes)}`],
        ...(g.examples.length ? ([["Examples", g.examples.join(", ")]] as [string, string][]) : []),
      ],
      tone: g.backend ? undefined : "warn",
      source: "per_tensor_breakdown.layer_breakdown",
    };
  });
  for (const [name, step] of Object.entries(w.loading_steps)) {
    const record = step as Record<string, unknown>;
    details[`step:${name}`] = { title: stepLabel(name), meaning: record.status === "not_modeled" ? "Not modeled on this path; its effect is not in the result." : record.status === "not_applicable" ? "Marked not applicable by the loading rules." : "Modeled; included in the result.", values: [["Status", STEP_STATUS_LABELS[String(record.status)] ?? String(record.status)], ["Note", String(record.note ?? record.reason ?? "—")]], tone: record.status === "not_modeled" ? "warn" : undefined, source: "weight_steps" };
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
    <CanvasFrame title="Inspect how a weight tensor is loaded" branch={w.method}
      caption="Shapes and bytes are the estimator's records from checkpoint metadata, not a GPU measurement.">
      <div className="space-y-3">
        <div className="flex flex-wrap items-center gap-1.5">
          {hasExpertLayout && <ScopeChip on={scope === "experts"} onClick={() => { setScope("experts"); setTensorIndex(0); setSel("tensor"); }}>Expert runtime layout</ScopeChip>}
          <ScopeChip on={scope === "layer"} onClick={() => { setScope("layer"); setTensorIndex(0); setSel("tensor"); }}>Layer tensors</ScopeChip>
          <ScopeChip on={scope === "other"} onClick={() => { setScope("other"); setTensorIndex(0); setSel("tensor"); }}>Other tensors ({other.length})</ScopeChip>
          <span className="ml-auto text-[11px] text-muted">{w.tensors ? `${fmt(w.tensors.tensor_count)} checkpoint tensors` : "tensor records not returned"}</span>
        </div>
        {scope === "layer" && layerCount > 0 && (
          <div className="flex items-center gap-2">
            <span className="text-xs text-muted">Layer</span>
            <div className="grid flex-1 gap-[2px]" style={{ gridTemplateColumns: `repeat(${Math.min(layerCount, 64)}, minmax(0,1fr))` }}>
              {Array.from({ length: layerCount }, (_, i) => (
                <button key={i} type="button" aria-label={`Layer ${i}`} aria-pressed={i === layer} onClick={() => { setLayer(i); setTensorIndex(0); }}
                  className={`h-3 rounded-[2px] ${i === layer ? "bg-accent" : "bg-line hover:bg-muted"}`} />
              ))}
            </div>
            <span className="w-20 text-right text-xs tabular-nums">{layer} of {layerCount - 1}</span>
          </div>
        )}
        <div className="grid gap-4 lg:grid-cols-[9rem_minmax(0,1fr)_15rem]">
          <AccBox id="files" title={`Checkpoint files (${files.length})`} value={formatBytes(fileBytes)} note="includes file headers" />
          <div className="min-w-0">{tensorView ?? <p className="text-sm text-muted">No tensors in this scope.</p>}</div>
          <div className="space-y-2">
            {layout && hasExpertLayout ? (
              <>
                <AccBox id="experts" title="Expert tensors" value={`${formatBytes(layout.unpadded_expert_bytes)} → ${formatBytes(layout.padded_expert_bytes)}`}
                  note={layout.padded_expert_bytes !== null && layout.unpadded_expert_bytes !== null ? `runtime includes +${formatBytes(layout.padded_expert_bytes - layout.unpadded_expert_bytes)} padding` : undefined} />
                <AccBox id="residual" title="Checkpoint bytes not assigned to experts" value={formatBytes(layout.non_expert_bytes)} note="includes file headers" />
              </>
            ) : w.quantized_layers ? (
              <>
              {quantMeta && <p className="text-[11px] text-muted">{quantMeta}</p>}
              {w.quantized_layers.groups.map((g, i) => (
                <AccBox key={i} id={`q:${i}`} title={`${g.module_count} modules · ${g.status ?? "status ?"}`} value={`${formatBytes(g.checkpoint_bytes)} → ${formatBytes(g.runtime_bytes)}`}
                  note={g.backend ? (g.reason ? `${g.backend} · ${g.reason}` : g.backend) : g.reason ? `Kernel not resolved: ${g.reason}` : "Kernel not resolved"} />
              ))}
              {unknownEnvNote && w.quantized_layers.groups.some((g) => !g.backend) && (
                <p className="text-[11px] text-warn">{unknownEnvNote}</p>
              )}
              </>
            ) : (
              <>
                <AccBox id="records" title="Tensor records (runtime)" value={recordSum !== null && !Number.isNaN(recordSum) ? formatBytes(recordSum) : "not complete"} />
                {perTensorParts.map(([label, v]) => <AccBox key={label} id={`p:${label}`} title={label} value={v === undefined ? "not returned" : v === 0 ? "0 B" : `+${formatBytes(v)}`} />)}
              </>
            )}
            <AccBox id="runtime" title={`Runtime weights${mxOk || perTensorOk ? " (=)" : ""}`} value={formatBytes(w.value_bytes)} note={prevValue !== undefined && prevValue !== w.value_bytes ? `was ${formatBytes(prevValue)}` : undefined} />
          </div>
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
        <DetailPanel detail={details[sel] ?? details.runtime} accent={COLOR} />
        <Disclosure level="inline" title="What this weight estimate includes">
          <WeightAssumptionList w={w} />
        </Disclosure>
        {numExperts !== null && (
          <p className="text-[11px] text-muted">{fmt(numExperts)} experts per layer are resident and counted in weights. Which experts a token is routed to is not modeled; routing does not change the resident weights.</p>
        )}
      </div>
    </CanvasFrame>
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
    ["not_modeled", "Not included (not modeled)"],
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
