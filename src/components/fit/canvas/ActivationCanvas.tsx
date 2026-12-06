import { useState } from "react";
import type { EstimateResponse, StageGroup } from "../../../lib/fitApi";
import { formatBytesFine as formatBytes, formatInt } from "../../../lib/format";
import { COMPONENT_COLORS } from "../../../lib/presentation";
import { CanvasFrame, DetailPanel, type Detail } from "./Primitives";

/*
 * Activation. Terms are recorded by the rules in tools/fit_calculator.py at
 * the expressions that size them (_act_term): dense and MoE feed-forward
 * stages and caller compositions in _compute_dense_mlp_activation, token
 * mixing in _compute_mixer_activation (attention terms, or named stage
 * alternatives for MLA), and the caller-phase / other-stage compositions of
 * the attention rule. Aggregation: _aggregate_rule_component_values. The
 * drawing places those objects; it never invents tensors or sums.
 */

const COLOR = COMPONENT_COLORS.activation;
const fmt = (value: number) => formatInt(value);

interface Term {
  id: string;
  label: string;
  dims: { name: string; value: number }[];
  bytes_per_value: number;
  multiplicity: number;
  bytes: number;
}

interface Candidate {
  id: string;
  label: string;
  scope: string;
  value: number | null;
  relation: string;
  terms: Term[];
  /** Region ids highlighted when no individual terms exist. */
  regions: string[];
  estimatorSelected: boolean;
}

const asTerms = (value: unknown): Term[] => (Array.isArray(value) ? (value as Term[]) : []);
const inGroup = (groups: StageGroup[] | undefined, layer: number) => groups?.find((g) => layer >= g.first_layer && layer <= g.last_layer);
const sum = (terms: Term[]) => terms.reduce((total, term) => total + term.bytes, 0);
const STAGE_LABEL: Record<string, string> = {
  gate_up_projection: "gate/up projection",
  gate_activation: "gate activation",
  down_projection: "down projection",
  routing: "routing",
  expert_execution: "expert execution",
};

export default function ActivationCanvas({ data, previous }: { data: EstimateResponse; previous: EstimateResponse | null }) {
  const act = data.explanation.activation;
  const ev = act.aggregation_evidence;
  const details = act.stage_details ?? {};
  const structure = data.model.structure;
  const layers = structure?.num_hidden_layers ?? 0;
  const [layer, setLayer] = useState(0);
  const [candidateId, setCandidateId] = useState<string | null>(null);
  const [termKey, setTermKey] = useState<string | null>(null);
  const [showAggregation, setShowAggregation] = useState(false);
  if (!ev) return <p className="text-sm text-muted">This response has no activation aggregation evidence.</p>;

  const mixerRule = details["attention_activation"] ?? {};
  const ffnRule = details["dense_mlp_activation"] ?? {};
  const mixer = inGroup(mixerRule.layer_mixer_details as StageGroup[] | undefined, layer)?.stages as Record<string, unknown> | undefined;
  const ffnGroup = inGroup(ffnRule.layer_stage_terms as StageGroup[] | undefined, layer);
  const ffnStages = (ffnGroup?.stages as { stages?: Record<string, unknown> } | undefined)?.stages ?? null;
  const ffnCaller = inGroup(ffnRule.layer_caller_composition as StageGroup[] | undefined, layer)?.stages as Record<string, unknown> | undefined;
  const variant = structure?.variants.find((v) => v.layer_ranges.some(([a, b]) => layer >= a && layer <= b));
  const mixerTerms = mixer?.type === "attention" ? asTerms(mixer.terms) : [];
  const mixerStages = mixer && mixer.type !== "attention" && mixer.stages && typeof mixer.stages === "object" ? (mixer.stages as Record<string, number>) : null;
  const callerPhase = (mixerRule as Record<string, unknown>).caller_phase_composition as { operator_peak_bytes: number; added: Term[] } | null | undefined;
  const otherStage = (mixerRule as Record<string, unknown>).other_layer_stage_composition as { added: Term[] } | null | undefined;
  const ruleValue = (category: string) => act.rules.find((r) => r.category === category)?.value_bytes ?? null;
  const residualRule = act.rules.find((r) => r.category === "residual_stream")?.value_bytes ?? null;

  // FFN objects: unique terms across stages, in first-seen order.
  const ffnTerms: Term[] = [];
  for (const stage of Object.values(ffnStages ?? {})) for (const term of asTerms(stage)) if (!ffnTerms.some((t) => t.id === term.id)) ffnTerms.push(term);
  const heldTerms: Term[] = [
    ...(callerPhase ? callerPhase.added : []),
    ...(otherStage ? otherStage.added : []),
  ];

  const isPeak = (value: number | null) => value !== null && value === ev.layer_peak;
  const candidates: Candidate[] = [];
  if (mixerTerms.length) candidates.push({ id: "mix", label: "Token-mixing operator", scope: `layer ${layer}`, value: sum(mixerTerms), relation: "sum of terms", terms: mixerTerms, regions: [], estimatorSelected: false });
  if (mixerStages) candidates.push({ id: "mixstages", label: "Token-mixing stages (largest kept)", scope: `layer ${layer}`, value: Math.max(...Object.values(mixerStages)), relation: "largest of named stages; per-tensor terms not recorded for this branch", terms: [], regions: ["mixer"], estimatorSelected: false });
  for (const [stage, terms] of Object.entries(ffnStages ?? {})) {
    candidates.push({ id: `ffn:${stage}`, label: `Feed-forward ${STAGE_LABEL[stage] ?? stage}`, scope: `layer ${layer}`, value: sum(asTerms(terms)), relation: "sum of terms; the rule keeps the largest stage", terms: asTerms(terms), regions: [], estimatorSelected: false });
  }
  const phase = (ruleId: string) => ev.caller_phase_peaks?.find((p) => p.rule_id === ruleId)?.bytes ?? null;
  if (callerPhase) {
    const value = phase("attention_activation");
    candidates.push({ id: "mixphase", label: "Token-mixing whole phase", scope: "model-wide (largest layer)", value, relation: "operator peak + terms held by the caller", terms: callerPhase.added, regions: ["mixer"], estimatorSelected: isPeak(value) });
  }
  if (ffnCaller) {
    const value = phase("dense_mlp_activation");
    const terms = ffnCaller.form === "operator_plus" ? asTerms(ffnCaller.added) : [];
    candidates.push({ id: "ffnphase", label: "Feed-forward whole phase", scope: "model-wide (largest layer)", value, relation: ffnCaller.form === "operator_plus" ? "operator peak + terms held by the caller" : "largest caller-inclusive stage", terms, regions: ["ffn"], estimatorSelected: isPeak(value) });
  }
  if (otherStage) {
    const value = ev.other_layer_stage_peaks?.find((p) => p.rule_id === "attention_activation")?.bytes ?? sum(otherStage.added);
    candidates.push({ id: "other", label: "Post-norm residual addition", scope: "model-wide", value, relation: "sum of terms", terms: otherStage.added, regions: [], estimatorSelected: isPeak(value) });
  }
  candidates.push({ id: "lower", label: "Residual + larger rule", scope: "model-wide", value: ev.legacy_layer_lower_bound, relation: "residual rule + max(feed-forward rule, token-mixing rule)", terms: [], regions: ["residual", (ruleValue("mlp_activation") ?? 0) >= (ruleValue("attention_activation") ?? 0) ? "ffn" : "mixer"], estimatorSelected: isPeak(ev.legacy_layer_lower_bound) });
  // Logits: the returned rule record, plus any numeric stage values the
  // estimator recorded for it (stage_details is empty for logits today).
  const logitsRule = act.rules.find((r) => r.category === "logits_activation") ?? null;
  const logitsStages = logitsRule ? details[logitsRule.rule_id] ?? {} : {};
  const logitsRows: [string, string][] = [
    ...Object.entries(logitsStages as Record<string, unknown>)
      .filter((entry): entry is [string, number] => typeof entry[1] === "number")
      .map(([k, v]) => [k.replace(/_/g, " "), fmt(v)] as [string, string]),
    ...(logitsRule?.coverage.length ? ([["Covers", logitsRule.coverage.join(", ")]] as [string, string][]) : []),
    ...(logitsRule?.not_covered.length ? ([["Not covered", logitsRule.not_covered.join(", ")]] as [string, string][]) : []),
    ...(logitsRule?.assumptions.length ? ([["Inputs and assumptions", logitsRule.assumptions.join("; ")]] as [string, string][]) : []),
  ];
  candidates.push({ id: "logits", label: "Logits", scope: "model-wide", value: ev.logits_peak, relation: "compared with the in-layer peak", terms: [], regions: ["logits"], estimatorSelected: ev.logits_peak === ev.transient_peak && ev.logits_peak > ev.layer_peak });
  const candidate = candidates.find((c) => c.id === candidateId) ?? null;
  const highlighted = new Set(candidate?.terms.map((t) => t.id) ?? []);
  const regionOn = (region: string) => candidate?.regions.includes(region) ?? false;

  // ---------- SVG layout ----------
  type Obj = { key: string; term: Term; x: number; y: number; w: number; h: number; region: string };
  const objs: Obj[] = [];
  const place = (terms: Term[], region: string, x0: number, y0: number, maxW: number) => {
    let x = x0;
    const widths = terms.map((t) => t.dims[t.dims.length - 1]?.value ?? 1);
    const top = Math.max(...widths, 1);
    terms.forEach((term, i) => {
      const w = Math.max(54, Math.min(maxW, (Math.log2(widths[i] + 1) / Math.log2(top + 1)) * maxW));
      objs.push({ key: `${region}:${term.id}`, term, x, y: y0 + (i % 2) * 0, w, h: 46, region });
      x += w + 16;
    });
    return x;
  };
  const mixEnd = place(mixerTerms, "mixer", 162, 62, 96);
  const ffnStart = Math.max(mixEnd, 320) + 30;
  const ffnEnd = place(ffnTerms, "ffn", ffnStart + 44, 62, 90);
  const W = Math.max(ffnEnd + 120, 760);
  place(heldTerms, "residual", 120, 182, 96);
  const selectedObj = objs.find((o) => o.key === termKey) ?? null;

  const detail: Detail | null = selectedObj
    ? {
        title: selectedObj.term.label,
        meaning: highlighted.has(selectedObj.term.id) ? "Counted by the selected candidate." : candidate ? "Not part of the selected candidate." : "A tensor the activation rules size.",
        values: [
          ["Shape", `[${selectedObj.term.dims.map((d) => `${d.name} ${fmt(d.value)}`).join(", ")}]`],
          ["Bytes per value", fmt(selectedObj.term.bytes_per_value)],
          ...(selectedObj.term.multiplicity > 1 ? ([["Copies", fmt(selectedObj.term.multiplicity)]] as [string, string][]) : []),
          ["Bytes", fmt(selectedObj.term.bytes)],
        ],
        source: `term ${selectedObj.term.id}`,
      }
    : candidate
      ? {
          title: candidate.label,
          meaning: `${candidate.relation}. Scope: ${candidate.scope}.${candidate.estimatorSelected ? " The estimator's aggregation selects this value as the in-layer peak." : ""}`,
          values: [
            ...candidate.terms.map((t) => [t.label + (t.multiplicity > 1 ? ` ×${t.multiplicity}` : ""), fmt(t.bytes)] as [string, string]),
            ...(candidate.id === "mixphase" && callerPhase ? ([["Operator peak (largest layer)", fmt(callerPhase.operator_peak_bytes)]] as [string, string][]) : []),
            ...(candidate.id === "ffnphase" && ffnCaller?.form === "operator_plus" ? ([["Operator peak (this layer)", fmt(Number(ffnCaller.operator_peak_bytes))]] as [string, string][]) : []),
            ...(candidate.id === "mixstages" && mixerStages ? Object.entries(mixerStages).map(([k, v]) => [k.replace(/_/g, " "), fmt(v)] as [string, string]) : []),
            ...(candidate.id === "logits" ? logitsRows : []),
            ["Candidate value", candidate.value === null ? "not returned" : fmt(candidate.value)],
          ],
          source: candidate.id === "logits" && logitsRule ? `rule ${logitsRule.rule_id} · aggregation_evidence` : "stage_details · aggregation_evidence",
        }
      : null;

  const Obj = ({ o }: { o: Obj }) => {
    const on = highlighted.has(o.term.id);
    const dim = candidate !== null && !on;
    return (
      <g role="button" tabIndex={0} aria-pressed={termKey === o.key} aria-label={`${o.term.label}, ${formatBytes(o.term.bytes)}`}
        onClick={() => setTermKey(termKey === o.key ? null : o.key)}
        onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setTermKey(termKey === o.key ? null : o.key); } }}
        className="cursor-pointer outline-none" opacity={dim ? 0.35 : 1}>
        <rect x={o.x} y={o.y} width={o.w} height={o.h} rx={3} fill={COLOR} fillOpacity={on ? 0.55 : 0.25}
          stroke={termKey === o.key ? "var(--color-accent)" : on ? COLOR : "var(--color-line)"} strokeWidth={termKey === o.key || on ? 2.5 : 1} />
        {Array.from({ length: 3 }, (_, i) => <line key={i} x1={o.x} x2={o.x + o.w} y1={o.y + ((i + 1) * o.h) / 4} y2={o.y + ((i + 1) * o.h) / 4} stroke="var(--color-panel)" strokeOpacity={0.6} />)}
        <text x={o.x} y={o.y - 5} fontSize={10} fill="var(--color-ink)">{(() => { const max = Math.max(6, Math.floor(o.w / 5.6) - (o.term.multiplicity > 1 ? 3 : 0)); return o.term.label.length > max ? `${o.term.label.slice(0, max - 1)}…` : o.term.label; })()}{o.term.multiplicity > 1 ? ` ×${o.term.multiplicity}` : ""}</text>
        <text x={o.x} y={o.y + o.h + 12} fontSize={9} fill="var(--color-muted)">[{o.term.dims.map((d) => fmt(d.value)).join("×")}]</text>
      </g>
    );
  };
  const Weight = ({ x, y, label }: { x: number; y: number; label: string }) => (
    <g aria-hidden="true">
      {[6, 3, 0].map((d) => <rect key={d} x={x + d} y={y - d} width={30} height={36} fill="var(--color-panel)" stroke="var(--color-muted)" strokeDasharray="3 2" />)}
      <text x={x} y={y + 50} fontSize={9} fill="var(--color-muted)">{label}</text>
    </g>
  );
  const mixerLabel = mixer?.type === "attention" ? (variant?.layer_type === "sliding_attention" ? "Sliding-window attention" : "Attention") : mixer?.type === "mla" ? "MLA attention" : `Token mixing: ${String(mixer?.type ?? "not identified")}`;
  const ffnLabel = variant?.ffn.type === "moe" ? `MoE feed-forward (${variant.ffn.num_experts} experts, top ${variant.ffn.top_k})` : variant?.ffn.type === "dense_gated" ? "Gated feed-forward" : `Feed-forward: ${variant?.ffn.type ?? "not identified"}`;

  return (
    <CanvasFrame title="Activation · inspect the tensors counted" branch={ev.layer_peak_basis}
      caption="Objects are the tensors the activation rules size. Weights are context only and never counted here. No allocation timeline is modeled.">
      <div className="space-y-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-muted">Layer</span>
          <button type="button" aria-label="Previous layer" disabled={layer <= 0} onClick={() => { setLayer(layer - 1); setTermKey(null); }} className="h-8 w-8 rounded border border-line disabled:opacity-40">‹</button>
          <div className="grid min-w-40 flex-1 gap-[2px]" style={{ gridTemplateColumns: `repeat(${Math.max(1, Math.min(layers, 64))}, minmax(0,1fr))` }}>
            {Array.from({ length: layers }, (_, i) => {
              const v = structure?.variants.find((item) => item.layer_ranges.some(([a, b]) => i >= a && i <= b));
              const tone = structure ? structure.variants.indexOf(v!) : 0;
              return <button key={i} type="button" aria-label={`Layer ${i}`} aria-pressed={i === layer} onClick={() => { setLayer(i); setTermKey(null); }}
                className={`h-4 rounded-[2px] ${i === layer ? "ring-2 ring-accent" : ""}`} style={{ background: COLOR, opacity: 0.35 + 0.3 * (tone % 3) }} />;
            })}
          </div>
          <button type="button" aria-label="Next layer" disabled={layer >= layers - 1} onClick={() => { setLayer(layer + 1); setTermKey(null); }} className="h-8 w-8 rounded border border-line disabled:opacity-40">›</button>
          <span className="text-xs tabular-nums">layer {layer} of {Math.max(0, layers - 1)}</span>
          <span className="rounded bg-accent-soft px-2 py-0.5 text-xs">{mixerLabel} + {ffnLabel}</span>
        </div>

        <div className="overflow-x-auto rounded border border-line bg-canvas/40">
          <svg viewBox={`0 0 ${W} 250`} className="w-full" style={{ minWidth: Math.min(W, 1100) }} role="group" aria-label={`Layer ${layer} tensors`}>
            <g aria-hidden="true">
              <rect x={10} y={60} width={60} height={46} rx={3} fill="var(--color-line)" />
              <text x={10} y={54} fontSize={10} fill="var(--color-muted)">layer input</text>
              <rect x={110} y={24} width={Math.max(mixEnd - 100, 150)} height={110} rx={10} fill={regionOn("mixer") ? COLOR : "none"} fillOpacity={0.12} stroke={regionOn("mixer") ? COLOR : "var(--color-line)"} strokeDasharray="4 3" />
              <text x={118} y={38} fontSize={11} fill="var(--color-ink)">{mixerLabel}</text>
              <rect x={ffnStart - 10} y={24} width={Math.max(ffnEnd - ffnStart + 10, 150)} height={110} rx={10} fill={regionOn("ffn") ? COLOR : "none"} fillOpacity={0.12} stroke={regionOn("ffn") ? COLOR : "var(--color-line)"} strokeDasharray="4 3" />
              <text x={ffnStart - 2} y={38} fontSize={11} fill="var(--color-ink)">{ffnLabel}</text>
              <line x1={40} x2={W - 40} y1={200} y2={200} stroke={regionOn("residual") ? COLOR : "var(--color-muted)"} strokeWidth={regionOn("residual") ? 3 : 1.5} />
              <text x={W - 250} y={222} fontSize={10} fill="var(--color-muted)">residual stream{residualRule !== null ? ` · rule ${formatBytes(residualRule)}` : ""}</text>
              <rect x={W - 90} y={60} width={60} height={46} rx={3} fill={regionOn("logits") ? COLOR : "var(--color-line)"} fillOpacity={regionOn("logits") ? 0.5 : 1} />
              <text x={W - 90} y={54} fontSize={10} fill="var(--color-muted)">logits (model)</text>
              {mixerTerms.length > 0 && <Weight x={118} y={70} label="weights" />}
              {ffnTerms.length > 0 && <Weight x={ffnStart} y={70} label={variant?.ffn.type === "moe" ? "experts" : "weights"} />}
            </g>
            {mixerStages && (
              <g aria-hidden="true">
                {Object.entries(mixerStages).slice(0, 8).map(([name, value], i) => (
                  <text key={name} x={118} y={58 + i * 10} fontSize={9} fill="var(--color-ink)">{name.replace(/_/g, " ")}: {formatBytes(value)}</text>
                ))}
              </g>
            )}
            {!mixer && <text x={118} y={80} fontSize={10} fill="var(--color-warn)">token-mixing terms not returned</text>}
            {!ffnStages && <text x={ffnStart} y={80} fontSize={10} fill="var(--color-warn)">feed-forward terms not recorded for this layer type</text>}
            {objs.map((o) => <Obj key={o.key} o={o} />)}
          </svg>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-xs text-muted">Inspect candidate:</span>
          {candidates.map((c, i) => (
            <button key={c.id} type="button" aria-pressed={candidateId === c.id} onClick={() => { setCandidateId(candidateId === c.id ? null : c.id); setTermKey(null); }}
              className={`min-h-9 rounded-full border px-2.5 text-xs ${candidateId === c.id ? "border-accent bg-accent-soft" : "border-line"}`}>
              <span className="mr-1 rounded bg-warn-soft px-1 font-mono text-warn">{String.fromCharCode(65 + i)}</span>
              {c.label} · {c.value === null ? "not returned" : formatBytes(c.value)}
              {c.estimatorSelected && <span className="ml-1 font-semibold">· estimator's peak</span>}
            </button>
          ))}
        </div>

        <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <DetailPanel detail={detail} accent={COLOR} />
          <div className="rounded border border-line p-3 text-xs">
            <button type="button" aria-expanded={showAggregation} onClick={() => setShowAggregation(!showAggregation)} className="min-h-8 font-medium">
              Final aggregation {showAggregation ? "▾" : "▸"}
            </button>
            {showAggregation && (
              <div className="mt-2 space-y-1 font-mono">
                <p>in-layer peak = max({[...(ev.caller_phase_peaks ?? []).map((p) => p.bytes), ...(ev.other_layer_stage_peaks ?? []).map((p) => p.bytes), ev.residual_bytes, ev.legacy_layer_lower_bound].map(fmt).join(", ")}) = {fmt(ev.layer_peak)}</p>
                <p>lower bound = {fmt(ev.residual_bytes)} + max({fmt(ev.category_peaks.mlp_activation ?? 0)}, {fmt(ev.category_peaks.attention_activation ?? 0)}) = {fmt(ev.legacy_layer_lower_bound)}</p>
                <p>result = max({fmt(ev.layer_peak)}, {fmt(ev.logits_peak)}) = {fmt(ev.transient_peak)}{previous?.explanation.activation.aggregation_evidence && previous.explanation.activation.aggregation_evidence.transient_peak !== ev.transient_peak ? ` (was ${fmt(previous.explanation.activation.aggregation_evidence.transient_peak)})` : ""}</p>
                <p className="font-sans text-muted">Rule values are compared; only the lower bound adds. Each rule's value is its largest layer and stage.</p>
              </div>
            )}
          </div>
        </div>
      </div>
    </CanvasFrame>
  );
}
