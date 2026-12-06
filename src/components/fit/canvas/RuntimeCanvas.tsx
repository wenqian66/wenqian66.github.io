import { useState } from "react";
import type { EstimateResponse, RuleRecord } from "../../../lib/fitApi";
import { formatBytesFine as formatBytes, formatInt } from "../../../lib/format";
import { COMPONENT_COLORS, moeBackendText, ruleName } from "../../../lib/presentation";
import { CanvasFrame, DetailPanel, type Detail } from "./Primitives";

/*
 * Engine buffers: _aggregate_rule_component_values sorts engine-cost rules by
 * coverage size, skips a rule whose coverage is already counted, and adds the
 * rest. A rule returning null is unresolved and adds nothing. CUDA graph:
 * this profile has no formula and history is disabled, so it is unknown.
 */

const ENGINE = COMPONENT_COLORS.engine_cost;

const UNRESOLVED_INPUTS = /unresolved applicability input\(s\):\s*(.+)$/;

/**
 * Why a rule returned no value, from its own assumption records: the
 * estimator writes "unresolved applicability input(s): <keys>" when a rule
 * depends on an input it could not resolve. Each key is described with the
 * matching resolved-input row (its label and whether it has a value).
 */
function unresolvedReason(rule: RuleRecord, data: EstimateResponse): string | null {
  const keys = rule.assumptions
    .map((item) => UNRESOLVED_INPUTS.exec(item)?.[1])
    .filter((item): item is string => Boolean(item))
    .flatMap((item) => item.split(",").map((key) => key.trim()))
    .filter(Boolean);
  if (!keys.length) return null;
  const parts = keys.map((key) => {
    const row = data.resolved_inputs.find((item) => item.key === key);
    const label = row?.label ?? key;
    return row && row.value === null ? `${label} not selected` : `${label} not resolved for this rule`;
  });
  return `${parts.join("; ")} — this buffer's size depends on that choice, so no value is counted.`;
}

export function EngineCanvas({ data, previous }: { data: EstimateResponse; previous: EstimateResponse | null }) {
  const ec = data.explanation.engine_cost;
  const ev = ec.aggregation_evidence;
  const component = data.components.find((item) => item.key === "engine_cost");
  const prevRules = new Map(previous?.explanation.engine_cost.rules.map((rule) => [rule.rule_id, rule.value_bytes]));
  const [sel, setSel] = useState("total");
  const counted = [...(ev?.counted ?? []), ...(ev?.counted_directly ?? [])];
  const positive = counted.filter((item) => item.bytes > 0);
  const zero = counted.filter((item) => item.bytes === 0);
  const total = ec.value_bytes;
  const sumOk = ev && total !== null && counted.reduce((sum, item) => sum + item.bytes, 0) === total;
  const gaps = component?.gaps ?? [];

  const details: Record<string, Detail> = {
    total: {
      title: "Engine buffers (result)",
      meaning: "The sum of the counted rules. Unresolved rules and unmodeled items add nothing here; they are listed as missing.",
      values: [["Counted rules", formatInt(counted.length)], ["Bytes", total === null ? "Unknown" : formatInt(total)]],
      step: sumOk ? <>{counted.map((item) => formatInt(item.bytes)).join(" + ")} = {formatInt(total!)}</> : undefined,
      source: "fit_calculator._aggregate_rule_component_values",
    },
  };
  for (const rule of ec.rules) {
    const isCounted = counted.some((item) => item.rule_id === rule.rule_id);
    const skipped = ev?.skipped.find((item) => item.rule_id === rule.rule_id);
    details[rule.rule_id] = {
      title: ruleName(rule.rule_id),
      meaning:
        rule.value_bytes === null
          ? unresolvedReason(rule, data) ?? "Unresolved: the rule could not compute a value for this configuration. Not counted, and not shown as zero."
          : skipped
            ? "Computed but skipped: everything it covers is already counted by a broader rule."
            : rule.value_bytes === 0
              ? "Returned 0 B for this configuration. That is the rule's result, not proof that the buffer does not apply."
              : isCounted
                ? "Counted in the engine-buffer total."
                : "Returned by the rule.",
      values: [
        ["Bytes", rule.value_bytes === null ? "Unknown" : formatInt(rule.value_bytes)],
        ...(prevRules.has(rule.rule_id) && prevRules.get(rule.rule_id) !== rule.value_bytes
          ? ([["Previous", formatBytes(prevRules.get(rule.rule_id) ?? null)]] as [string, string][])
          : []),
        ["Covers", rule.coverage.join(", ") || "—"],
        ["Not covered", rule.not_covered.join(", ") || "—"],
      ],
      step: rule.assumptions.length ? <>{rule.assumptions.slice(0, 3).join(" · ")}</> : undefined,
      source: rule.source_references[0],
      tone: rule.value_bytes === null ? "warn" : undefined,
    };
  }
  for (const gap of gaps) {
    // A gap listed as not covered by an unresolved rule takes that rule's reason.
    const owner = ec.rules.find((rule) => rule.value_bytes === null && rule.not_covered.includes(gap.id));
    // The estimator emits this gap id when the MoE backend is unresolved
    // (tools/fit_calculator.py); the response's MoE backend says which value it had.
    const moeText = gap.id === "moe_workspace_backend" ? moeBackendText(data.explanation.backends?.moe) : null;
    const ownerReason = owner ? unresolvedReason(owner, data) : moeText ? `MoE workspace requires backend selection. ${moeText}` : null;
    details[`gap:${gap.id}`] = {
      title: gap.label,
      meaning: gap.class === "optional"
        ? "Declared optional by the estimator; not counted and not blocking."
        : ownerReason && owner
          ? `Not counted: the ${ruleName(owner.rule_id)} rule has no value. ${ownerReason}`
          : ownerReason
            ? `Not counted. ${ownerReason}`
            : "Not modeled: no value is counted for it, so the estimate is partial.",
      values: [["Identifier", gap.id], ...(owner ? ([["Rule", owner.rule_id]] as [string, string][]) : [])],
      tone: "warn",
      source: "component gaps",
    };
  }
  const scale = Math.max(1, ...positive.map((item) => item.bytes));

  return (
    <CanvasFrame title="How the engine buffers are counted" branch="engine-cost rules · coverage-deduplicated sum">
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <div className="min-w-0 space-y-3">
          <section>
            <p className="text-[11px] font-medium text-muted">Counted (bar = bytes, own scale)</p>
            {positive.map((item) => (
              <button key={item.rule_id} type="button" aria-pressed={sel === item.rule_id} onClick={() => setSel(item.rule_id)}
                className={`block min-h-10 w-full rounded px-2 py-1 text-left ${sel === item.rule_id ? "bg-accent-soft" : "hover:bg-canvas"}`}>
                <span className="flex justify-between gap-2 text-xs"><span>{ruleName(item.rule_id)}</span><span className="font-mono">{formatBytes(item.bytes)}</span></span>
                <span className="mt-0.5 block h-3 rounded-sm" style={{ width: `${Math.max(1, (item.bytes / scale) * 100)}%`, background: ENGINE }} aria-hidden="true" />
              </button>
            ))}
            {zero.length > 0 && (
              <div className="mt-1 flex flex-wrap gap-1.5">
                {zero.map((item) => (
                  <button key={item.rule_id} type="button" aria-pressed={sel === item.rule_id} onClick={() => setSel(item.rule_id)}
                    className={`min-h-8 rounded-full border px-2.5 text-xs ${sel === item.rule_id ? "border-accent bg-accent-soft" : "border-line"}`}>
                    {ruleName(item.rule_id)} · returned 0 B
                  </button>
                ))}
              </div>
            )}
          </section>
          {(ev?.skipped.length ?? 0) > 0 && (
            <section>
              <p className="text-[11px] font-medium text-muted">Skipped (coverage already counted)</p>
              <div className="mt-1 flex flex-wrap gap-1.5">
                {ev!.skipped.map((item) => (
                  <button key={item.rule_id} type="button" aria-pressed={sel === item.rule_id} onClick={() => setSel(item.rule_id)}
                    className="min-h-8 rounded-full border border-line px-2.5 text-xs text-muted line-through">{ruleName(item.rule_id)}</button>
                ))}
              </div>
            </section>
          )}
          {(ev?.unresolved.length ?? 0) > 0 && (
            <section>
              <p className="text-[11px] font-medium text-muted">Unresolved (no value, no area)</p>
              <div className="mt-1 flex flex-wrap gap-1.5">
                {ev!.unresolved.map((item) => (
                  <button key={item.rule_id} type="button" aria-pressed={sel === item.rule_id} onClick={() => setSel(item.rule_id)}
                    className={`min-h-8 rounded-full border border-dashed border-warn px-2.5 text-xs text-warn ${sel === item.rule_id ? "bg-warn-soft" : ""}`}>
                    {ruleName(item.rule_id)} · Unknown
                  </button>
                ))}
              </div>
            </section>
          )}
          {gaps.length > 0 && (
            <section>
              <p className="text-[11px] font-medium text-muted">Not modeled ({gaps.length} items in this response)</p>
              <div className="mt-1 flex flex-wrap gap-1.5">
                {gaps.map((gap) => (
                  <button key={gap.id} type="button" aria-pressed={sel === `gap:${gap.id}`} onClick={() => setSel(`gap:${gap.id}`)}
                    className={`min-h-8 rounded-full border border-dashed px-2.5 text-xs ${gap.class === "optional" ? "border-line text-muted" : "border-warn text-warn"} ${sel === `gap:${gap.id}` ? "bg-warn-soft" : ""}`}>
                    {gap.label}
                  </button>
                ))}
              </div>
            </section>
          )}
          <button type="button" aria-pressed={sel === "total"} onClick={() => setSel("total")}
            className={`flex min-h-10 w-full items-center justify-between rounded border px-3 text-sm ${sel === "total" ? "border-accent bg-accent-soft" : "border-line"}`}>
            <span>Engine buffers (result)</span>
            <span className="font-mono">{formatBytes(total)}{previous && previous.explanation.engine_cost.value_bytes !== total ? ` · was ${formatBytes(previous.explanation.engine_cost.value_bytes)}` : ""}</span>
          </button>
        </div>
        <DetailPanel detail={details[sel] ?? null} accent={ENGINE} />
      </div>
    </CanvasFrame>
  );
}

export function CudaGraphCanvas({ data }: { data: EstimateResponse }) {
  const cg = data.explanation.cuda_graph;
  return (
    <CanvasFrame title="CUDA graph memory" branch={cg.method ?? "no method"}>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <div className="flex min-h-28 items-center justify-center rounded border-2 border-dashed border-warn/60 p-4 text-center">
          <div>
            <p className="font-mono text-lg text-warn">{cg.value_bytes === null ? "Unknown" : formatBytes(cg.value_bytes)}</p>
            <p className="mt-1 text-xs text-muted">No area is drawn: an unknown value has no size to show.</p>
          </div>
        </div>
        <DetailPanel accent={COMPONENT_COLORS.cuda_graph} detail={{
          title: "Why it is unknown",
          meaning: cg.reason,
          values: [["Value", cg.value_bytes === null ? "Unknown (not 0)" : formatInt(cg.value_bytes)], ["Method", cg.method ?? "—"]],
          source: "compute_component_estimates → effective_config cuda_graph_bytes",
          tone: "warn",
        }} />
      </div>
    </CanvasFrame>
  );
}
