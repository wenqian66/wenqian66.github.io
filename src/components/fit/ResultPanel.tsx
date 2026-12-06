import type { Component, EstimateResponse } from "../../lib/fitApi";
import { formatBytes, formatInt } from "../../lib/format";
import {
  affectedComponents,
  COMPONENT_COLORS,
  partialSummary,
  requestChanges,
  shortLabel,
  type Comparison,
  type ComponentKey,
  type InputKey,
} from "../../lib/presentation";
import ActivationCanvas from "./canvas/ActivationCanvas";
import KvCanvas from "./canvas/KvCanvas";
import { CudaGraphCanvas, EngineCanvas } from "./canvas/RuntimeCanvas";
import WeightsCanvas from "./canvas/WeightsCanvas";
import ChangeExplanation from "./ChangeExplanation";
import Coverage from "./Coverage";
import Disclosure from "./Disclosure";
import Evidence from "./Evidence";
import MemoryBar from "./MemoryBar";

function rowNote(component: Component): { text: string; tone: string; title?: string } | null {
  if (component.value_bytes === null) return { text: "Not estimated", tone: "text-warn" };
  const blocking = component.gaps.filter((gap) => gap.class === "blocking");
  const optional = component.gaps.filter((gap) => gap.class !== "blocking");
  // The tooltip lists every returned gap label for this component: required
  // first, then optional. The count in the text stays the required ones only.
  if (blocking.length > 0) {
    return {
      text: `Partly modeled · ${blocking.length} not counted`,
      tone: "text-warn",
      title: [
        `Not counted: ${blocking.map((gap) => gap.label).join("; ")}`,
        ...(optional.length ? [`Not counted (optional): ${optional.map((gap) => gap.label).join("; ")}`] : []),
      ].join("\n"),
    };
  }
  if (component.gaps.length > 0) {
    return {
      text: "Optional items not counted",
      tone: "text-muted",
      title: `Not counted (optional): ${component.gaps.map((gap) => gap.label).join("; ")}`,
    };
  }
  return null;
}

function changeText(before: number | null, after: number | null): string {
  const a = formatBytes(before);
  const b = formatBytes(after);
  return a === b && before !== null && after !== null ? `was ${formatInt(before)} B` : `was ${a}`;
}

const humanizeGuard = (guard: string) => guard.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());

/** Totals, budget, and the component selector. */
export function ResultSummary({
  data,
  stale,
  comparison,
  pendingInputs = [],
  selected,
  onSelect,
  onShowCoverage,
}: {
  data: EstimateResponse;
  stale: boolean;
  comparison: Comparison | null;
  pendingInputs?: InputKey[];
  selected: ComponentKey;
  onSelect: (key: ComponentKey) => void;
  onShowCoverage: () => void;
}) {
  const exceeds = data.budget.relation === "exceeds";
  const upperBound = data.budget.recurrent_upper_bound;
  const mayFit = exceeds && upperBound?.case === "exceeds_may_fit";
  const summary = partialSummary(data);
  const previousValues = new Map(comparison?.previous.components.map((item) => [item.key, item.value_bytes]));
  const pendingComponents = affectedComponents(data, pendingInputs);

  return (
    <div className={stale ? "opacity-60" : ""}>
      <section aria-labelledby="result-heading">
        <h3 id="result-heading" className="sr-only">Result</h3>
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
          <p className={`rounded px-2 py-0.5 text-xs font-semibold uppercase tracking-wide ${summary ? "bg-warn-soft text-warn" : "bg-line/60 text-ink"}`}>
            {summary ? "Partial estimate" : "Estimate"}
          </p>
          <p className="text-3xl font-semibold tracking-tight tabular-nums">
            {formatBytes(data.result.modeled_total_bytes)}
            <span className="ml-2 text-base font-normal text-muted">modeled</span>
          </p>
          <p className="text-sm text-muted">of your {formatBytes(data.budget.available_bytes)} budget</p>
        </div>
        {summary && (
          <p className="mt-2 text-sm">
            {summary}{" "}
            <button type="button" onClick={onShowCoverage} className="text-accent underline underline-offset-2">
              What's missing
            </button>
          </p>
        )}
        <p className={`mt-2 rounded border px-3 py-2 text-sm ${mayFit ? "border-warn/40 bg-warn-soft text-ink" : exceeds ? "border-bad/40 bg-bad-soft text-bad" : "border-line bg-canvas text-ink"}`}>
          {mayFit
            ? "The modeled memory exceeds your budget, but only because of a conservative recurrent state estimate."
            : exceeds
            ? "The modeled memory alone exceeds your budget."
            : summary
              ? "The modeled memory is within your budget. This is not a confirmed fit: the memory that is not modeled also needs room."
              : "The modeled memory is within your budget."}
        </p>
        {upperBound && (upperBound.qualifier ?? upperBound.note) && (
          <p role="note" aria-label="Recurrent state upper bound" className="mt-2 rounded border border-warn/40 bg-warn-soft px-3 py-2 text-sm">
            {upperBound.qualifier ?? upperBound.note}
            {mayFit && upperBound.modeled_total_without_recurrent_bytes !== null && (
              <span className="text-muted">
                {" "}Without the recurrent state: {formatBytes(upperBound.modeled_total_without_recurrent_bytes)} modeled.
              </span>
            )}
          </p>
        )}
        {data.guard_annotations?.map((item) => (
          <p key={item.guard} role="note" className="mt-2 rounded border border-warn/40 bg-warn-soft px-3 py-2 text-sm">
            <span className="font-medium">
              {item.guard === "recurrent_state_unverified" ? "Recurrent state" : humanizeGuard(item.guard)}:
            </span>{" "}
            {item.annotation}.
            {typeof item.detail.reference_model === "string" && (
              <span className="text-muted"> Reference: {item.detail.reference_model} GPU measurement.</span>
            )}{" "}
            <button type="button" onClick={() => onSelect("kv_cache")} className="text-accent underline underline-offset-2">
              Details
            </button>
          </p>
        ))}
        <MemoryBar components={data.components} availableBytes={data.budget.available_bytes} selected={selected} onSelect={onSelect} />
      </section>

      <div role="group" aria-label="Memory components" className="mt-3 grid grid-cols-2 gap-1.5 sm:grid-cols-3 lg:grid-cols-5">
        {data.components.map((component) => {
          const note = rowNote(component);
          const isSelected = selected === component.key;
          const changed = comparison?.changed.has(component.key) ?? false;
          return (
            <button key={component.key} type="button" aria-pressed={isSelected} onClick={() => onSelect(component.key)}
              className={`min-h-11 rounded border px-2.5 py-1.5 text-left text-sm transition-colors ${isSelected ? "border-accent bg-accent-soft" : "border-line hover:border-accent"}`}>
              <span className="flex items-center gap-1.5">
                <span aria-hidden="true" className={`h-2.5 w-2.5 shrink-0 rounded-sm ${component.value_bytes === null ? "border border-dashed border-muted" : ""}`}
                  style={component.value_bytes === null ? undefined : { background: COMPONENT_COLORS[component.key] }} />
                <span className="text-xs font-medium leading-tight">{shortLabel(component)}</span>
              </span>
              <span className={`mt-0.5 block font-mono text-sm tabular-nums ${component.value_bytes === null ? "text-warn" : ""} ${changed ? "font-semibold text-accent" : ""}`}>
                {formatBytes(component.value_bytes)}
              </span>
              {changed && <span className="block text-[11px] text-muted">{changeText(previousValues.get(component.key) ?? null, component.value_bytes)}</span>}
              {pendingComponents.has(component.key) && <span className="block text-[11px] text-warn">may change</span>}
              {!changed && !pendingComponents.has(component.key) && note && <span className={`block text-[11px] ${note.tone}`} title={note.title}>{note.text}</span>}
            </button>
          );
        })}
      </div>
      {pendingInputs.length > 0 && (
        <p className="mt-2 text-xs text-warn">
          {pendingComponents.size > 0
            ? `Your edits can change: ${[...pendingComponents].map((key) => shortLabel(data.components.find((item) => item.key === key)!)).join(", ")}. Recalculate to see new values.`
            : "Your edits change only the budget line, not the modeled memory. Recalculate to update it."}
        </p>
      )}
    </div>
  );
}

/** The full-width calculation canvas for the selected component. */
export function Playground({
  data,
  stale,
  comparison,
  selected,
  coverageOpen,
  onCoverageToggle,
  coverageId,
}: {
  data: EstimateResponse;
  stale: boolean;
  comparison: Comparison | null;
  selected: ComponentKey;
  coverageOpen: boolean;
  onCoverageToggle: (open: boolean) => void;
  coverageId: string;
}) {
  const previous = comparison?.previous ?? null;
  const key = `${data.model.model_id}@${data.model.revision}`;
  return (
    <div className={stale ? "opacity-60" : ""}>
      <section aria-label="Calculation" className="rounded-lg border border-line bg-panel p-3 sm:p-4">
        {selected === "weights" && <WeightsCanvas key={key} data={data} previous={previous} />}
        {selected === "kv_cache" && <KvCanvas key={key} data={data} previous={previous} />}
        {selected === "activation" && <ActivationCanvas key={key} data={data} previous={previous} />}
        {selected === "engine_cost" && <EngineCanvas key={key} data={data} previous={previous} />}
        {selected === "cuda_graph" && <CudaGraphCanvas key={key} data={data} />}
      </section>
      {comparison && requestChanges(comparison.previous, data).length > 0 && (
        <div className="mt-3">
          <ChangeExplanation previous={comparison.previous} current={data} />
        </div>
      )}
      <div className="mt-3">
        <Disclosure id={coverageId} title="What's missing" open={coverageOpen} onToggle={onCoverageToggle}>
          <Coverage data={data} />
        </Disclosure>
        <Disclosure title="Technical details">
          <Evidence data={data} />
        </Disclosure>
      </div>
    </div>
  );
}
