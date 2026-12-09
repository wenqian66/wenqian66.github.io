import { useState, type ReactNode } from "react";
import type { RecurrentState, RecurrentStateEvidence, RecurrentStateGroup } from "../../lib/fitApi";
import { displayValue, formatBytes, formatInt, humanize } from "../../lib/format";
import { CardRow, type CardSpec } from "./CalcCards";

/*
 * Recurrent (Gated DeltaNet / Mamba) state, from fit/v1
 * explanation.kv_cache.recurrent_state and recurrent_state_evidence. Rendered
 * only when the service returns those fields. Every number is a returned
 * value; the browser checks returned identities before it draws an "=".
 */

const int = (value: unknown): value is number => typeof value === "number" && Number.isInteger(value);
const product = (shape: number[] | null) => (shape && shape.length ? shape.reduce((a, b) => a * b, 1) : null);
const shapeText = (shape: number[] | null) => (shape ? `[${shape.map(formatInt).join(", ")}]` : "not returned");
const dtypeText = (name: string | null, bytes: number | null) =>
  `${name ?? "dtype not matched"}${int(bytes) ? ` (${bytes} B)` : ""}`;

/** fit/v1 formula_conditions[].role, in words. */
const ROLE_LABEL: Record<string, string> = {
  branch_selector: "Branch selector",
  precondition_enforced: "Precondition, enforced",
  precondition_annotated: "Precondition, annotated",
};

/**
 * A condition's returned value as text: booleans and strings literally (false
 * stays "false", "" stays visible), numbers formatted, arrays and objects
 * field by field.
 */
const conditionValueText = (value: unknown): string =>
  typeof value === "boolean"
    ? String(value)
    : typeof value === "string"
      ? value === "" ? '""' : value
      : displayValue(value);

const GROUP_LABEL: Record<string, string> = {
  linear_attention: "Gated DeltaNet",
  mamba: "Mamba",
};
export const recurrentGroupLabel = (group: { name: string | null }) =>
  GROUP_LABEL[group.name ?? ""] ?? humanize(String(group.name));

/** Evidence indicator: how the recurrent values are supported. */
export function RecurrentEvidence({ evidence }: { evidence: RecurrentStateEvidence }) {
  const [open, setOpen] = useState(false);
  const derived = evidence.status === "source_code_derived";
  return (
    <div role="note" aria-label="Recurrent state evidence" className="rounded border border-warn/40 bg-warn-soft px-3 py-2 text-sm">
      <p className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <span className="rounded bg-warn/15 px-1.5 py-0.5 text-[11px] font-semibold uppercase tracking-wide text-warn">
          {derived ? "Source-code derivation" : humanize(evidence.status)}
        </span>
        {!evidence.has_gpu_measurement && <strong className="font-medium">No GPU measurement for this model.</strong>}
      </p>
      <p className="mt-1 text-xs">
        The recurrent state pages follow the pinned engine source
        {evidence.engine_version ? ` (vLLM ${evidence.engine_version})` : ""}.
        {evidence.reference_model && (
          <>
            {" "}Reference: <strong className="font-medium">{evidence.reference_model}</strong> GPU measurement
            {evidence.reference_scope ? ` — ${evidence.reference_scope}` : "."}
          </>
        )}
      </p>
      {evidence.reference_model && evidence.reference_basis && (
        <p className="mt-1 text-xs text-muted">Why the reference applies: {evidence.reference_basis}</p>
      )}
      {evidence.formula_applicability === "upper_bound" && (
        <p className="mt-1 text-xs font-medium text-warn">
          Upper bound for this request: each prefill chunk is a single block, so the recurrent page count overestimates
          the engine's peak.
        </p>
      )}
      {evidence.formula_conditions.length > 0 && (
        <div className="mt-1">
          <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}
            className="min-h-8 text-xs text-accent underline underline-offset-2">
            {open ? "Hide" : "Show"} the formula's conditions for this request
          </button>
          {open && (
            <ul className="mt-1 space-y-1 text-xs">
              {evidence.formula_conditions.map((item) => (
                <li key={item.id} className="flex gap-2">
                  <span aria-hidden="true" className={item.holds ? "text-ink" : "text-warn"}>{item.holds ? "✓" : "✗"}</span>
                  <span>
                    <span className="sr-only">{item.holds ? "Holds: " : "Does not hold: "}</span>
                    {item.condition}
                    {item.value !== null && item.value !== undefined && (
                      <span className="ml-1.5 text-muted">
                        value: <span className="font-mono text-ink">{conditionValueText(item.value)}</span>
                      </span>
                    )}
                    {item.role && (
                      <span className="ml-1.5 rounded bg-warn/10 px-1 py-px text-[10px] font-medium uppercase tracking-wide text-muted">
                        {ROLE_LABEL[item.role] ?? humanize(item.role)}
                      </span>
                    )}
                    {!item.holds && <span className="block text-muted">{item.if_not}</span>}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}

function groupChecks(group: RecurrentStateGroup) {
  const convElements = product(group.conv_state_shape);
  const temporalElements = product(group.temporal_state_shape);
  return {
    convOk: convElements !== null && int(group.conv_state_dtype_bytes) && convElements * group.conv_state_dtype_bytes === group.conv_state_bytes,
    temporalOk:
      temporalElements !== null && int(group.temporal_state_dtype_bytes) && temporalElements * group.temporal_state_dtype_bytes === group.temporal_state_bytes,
    pageOk: int(group.conv_state_bytes) && int(group.temporal_state_bytes) && group.conv_state_bytes + group.temporal_state_bytes === group.raw_page_size_bytes,
    perRequestOk:
      int(group.pages_per_group_per_request) && int(group.num_groups) && group.pages_per_group_per_request * group.num_groups === group.pages_per_request,
    convElements,
    temporalElements,
  };
}

/** Request → layer descriptor → state page → bytes, for one recurrent group. */
export function RecurrentStateChain({ state, maxModelLen }: { state: RecurrentState; maxModelLen: number }) {
  const [index, setIndex] = useState(0);
  const [card, setCard] = useState<string | null>(null);
  const group = state.groups[Math.min(index, state.groups.length - 1)];
  if (!group) return null;
  const seqs = state.max_num_seqs;
  const c = groupChecks(group);
  const countOk = int(group.pages_per_request) && group.pages_per_request * seqs === group.page_count;
  const single = state.groups.length === 1;
  const bytesOk =
    single && int(state.page_count) && int(state.pool_block_bytes) && state.page_count * state.pool_block_bytes === state.recurrent_state_bytes;
  const eq = (ok: boolean) => (ok ? "=" : "→");

  const cards: CardSpec[] = [
    {
      id: "request",
      title: "Request",
      value: `${int(group.pages_per_request) ? formatInt(group.pages_per_request) : "?"} state pages`,
      sub: `per request · ${formatInt(seqs)} requests`,
    },
    {
      id: "descriptor",
      title: "Layer descriptor",
      value: `${int(group.layer_count) ? formatInt(group.layer_count) : "?"} ${recurrentGroupLabel(group)} layers`,
      sub: `conv ${shapeText(group.conv_state_shape)} · temporal ${shapeText(group.temporal_state_shape)}`,
    },
    {
      id: "page",
      title: "State / page",
      value: formatBytes(group.raw_page_size_bytes),
      sub: `conv ${dtypeText(group.conv_state_dtype, group.conv_state_dtype_bytes)} · temporal ${dtypeText(group.temporal_state_dtype, group.temporal_state_dtype_bytes)}`,
    },
    {
      id: "bytes",
      title: "Recurrent state",
      value: formatBytes(single ? state.recurrent_state_bytes : null),
      sub: `${int(state.page_count) ? formatInt(state.page_count) : "?"} pages · part of the KV total`,
      result: true,
    },
  ];

  let detail: ReactNode = null;
  if (card === "request") {
    detail = (
      <div className="space-y-1">
        <p>
          Each request's prompt (up to {formatInt(maxModelLen)} tokens) is prefilled in chunks of{" "}
          <strong>{int(group.aligned_prefill_chunk_tokens) ? formatInt(group.aligned_prefill_chunk_tokens) : "?"}</strong> tokens
          (the batch-token budget rounded down to whole {int(group.block_size) ? formatInt(group.block_size) : "?"}-token blocks).
          In {group.cache_mode ?? "the engine's"} mode one state page per chunk stays resident until decode:{" "}
          <strong>{int(group.pages_per_group_per_request) ? formatInt(group.pages_per_group_per_request) : "?"}</strong> pages per group.
        </p>
        <p>
          {formatInt(group.pages_per_group_per_request ?? 0)} pages × {formatInt(group.num_groups ?? 0)} groups {eq(c.perRequestOk)}{" "}
          <strong>{formatInt(group.pages_per_request ?? 0)}</strong> pages per request; × {formatInt(seqs)} requests {eq(countOk)}{" "}
          <strong>{formatInt(group.page_count ?? 0)}</strong> pages.
        </p>
      </div>
    );
  } else if (card === "descriptor") {
    detail = (
      <p>
        {formatInt(group.layer_count ?? 0)} layers keep a fixed-size state per request instead of per-token K/V: a convolution
        state of shape {shapeText(group.conv_state_shape)} and a temporal (recurrent) state of shape{" "}
        {shapeText(group.temporal_state_shape)}. The layers are split into {formatInt(group.num_groups ?? 0)} groups that each
        hold their own pages.
      </p>
    );
  } else if (card === "page") {
    detail = (
      <div className="space-y-1">
        <p>
          Conv: {c.convElements !== null ? formatInt(c.convElements) : "?"} values × {group.conv_state_dtype_bytes ?? "?"} B ({group.conv_state_dtype ?? "dtype not matched"}) {eq(c.convOk)}{" "}
          {formatInt(group.conv_state_bytes ?? 0)} B
        </p>
        <p>
          Temporal: {c.temporalElements !== null ? formatInt(c.temporalElements) : "?"} values × {group.temporal_state_dtype_bytes ?? "?"} B ({group.temporal_state_dtype ?? "dtype not matched"}) {eq(c.temporalOk)}{" "}
          {formatInt(group.temporal_state_bytes ?? 0)} B
        </p>
        <p>
          One layer's state page: {formatInt(group.conv_state_bytes ?? 0)} + {formatInt(group.temporal_state_bytes ?? 0)} {eq(c.pageOk)}{" "}
          <strong>{formatInt(group.raw_page_size_bytes ?? 0)} B</strong>
          {int(group.page_size_bytes) && group.page_size_bytes !== group.raw_page_size_bytes && (
            <span className="text-muted">, stored in a {formatInt(group.page_size_bytes)} B page so every pool page has one size</span>
          )}
          .
        </p>
      </div>
    );
  } else if (card === "bytes") {
    detail = (
      <div className="space-y-1">
        <p>
          {formatInt(state.page_count ?? 0)} pages × {formatInt(state.pool_block_bytes ?? 0)} B per pool block {eq(bytesOk)}{" "}
          <strong>{formatInt(state.recurrent_state_bytes ?? 0)} B</strong> ({formatBytes(state.recurrent_state_bytes)}).
        </p>
        <p className="text-muted">{state.bytes_basis}</p>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {state.groups.length > 1 && (
        <div className="flex flex-wrap gap-1.5">
          {state.groups.map((item, i) => (
            <button key={i} type="button" aria-pressed={i === index} onClick={() => { setIndex(i); setCard(null); }}
              className={`min-h-9 rounded-full border px-3 text-xs ${i === index ? "border-accent bg-accent-soft" : "border-line"}`}>
              {recurrentGroupLabel(item)}
            </button>
          ))}
        </div>
      )}
      <CardRow label="Recurrent state calculation steps" cards={cards} selected={card} onSelect={setCard} />
      {detail ? (
        <div className="rounded border border-line bg-panel p-3 text-sm">{detail}</div>
      ) : (
        <p className="text-xs text-muted">Select a step to see the arithmetic with this model's values.</p>
      )}
    </div>
  );
}
