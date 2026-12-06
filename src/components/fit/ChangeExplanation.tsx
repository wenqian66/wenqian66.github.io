import type { EstimateResponse, KvFormulaInputs, RuleRecord } from "../../lib/fitApi";
import { displayValue, formatBytes } from "../../lib/format";
import { requestChanges, ruleName, shortLabel } from "../../lib/presentation";

/*
 * Before/after evidence for a recalculation. Every line compares two values
 * that both responses returned; nothing is computed or predicted here.
 */

const KV_FIELDS: [keyof KvFormulaInputs, string, "bytes" | "count"][] = [
  ["bytes_per_element", "KV bytes per element", "count"],
  ["max_in_flight_tokens", "Tokens in flight (batched tokens × concurrent batches)", "count"],
  ["per_request_blocks", "Blocks per request", "count"],
  ["usable_pool_blocks_required", "Blocks for all requests", "count"],
  ["physical_pool_blocks_required", "Pool blocks including the null block", "count"],
  ["bytes_per_pool_block", "Bytes per pool block", "bytes"],
];

function show(value: unknown, kind: "bytes" | "count"): string {
  if (value === null || value === undefined) return "not reported";
  return kind === "bytes" && typeof value === "number" ? formatBytes(value) : displayValue(value);
}

function ruleDiffs(before: RuleRecord[], after: RuleRecord[]) {
  const previous = new Map(before.map((rule) => [rule.rule_id, rule.value_bytes]));
  return after
    .filter((rule) => previous.has(rule.rule_id) && previous.get(rule.rule_id) !== rule.value_bytes)
    .map((rule) => ({ id: rule.rule_id, before: previous.get(rule.rule_id) ?? null, after: rule.value_bytes }));
}

export default function ChangeExplanation({
  previous,
  current,
}: {
  previous: EstimateResponse;
  current: EstimateResponse;
}) {
  const inputs = requestChanges(previous, current);
  const before = new Map(previous.resolved_inputs.map((row) => [row.key, row]));
  const resolved = current.resolved_inputs.filter((row) => {
    const old = before.get(row.key);
    return old !== undefined && (old.value !== row.value || old.origin !== row.origin);
  });
  const kvBefore = previous.explanation.kv_cache.formula_inputs;
  const kvAfter = current.explanation.kv_cache.formula_inputs;
  const kv = KV_FIELDS.filter(([key]) => kvBefore[key] !== kvAfter[key]);
  const groupsBefore = new Map(previous.explanation.kv_cache.cache_groups.map((group) => [group.group_id ?? group.name, group]));
  const groups = current.explanation.kv_cache.cache_groups
    .map((group) => ({ group, old: groupsBefore.get(group.group_id ?? group.name) }))
    .filter(({ group, old }) => old && (old.blocks_per_request !== group.blocks_per_request || old.active_seq_cap !== group.active_seq_cap));
  const activation = ruleDiffs(previous.explanation.activation.rules, current.explanation.activation.rules);
  const engine = ruleDiffs(previous.explanation.engine_cost.rules, current.explanation.engine_cost.rules);
  const components = current.components.filter(
    (item) => previous.components.find((old) => old.key === item.key)?.value_bytes !== item.value_bytes,
  );
  const budgetOnly = inputs.length > 0 && inputs.every((item) => item.key === "available_vram_gib");

  return (
    <section aria-label="What changed" className="mt-4 rounded border border-line p-3 text-sm">
      <p className="font-medium">What changed since your previous estimate</p>
      <p className="mt-0.5 text-xs text-muted">Inputs: {inputs.map((item) => item.text).join(", ")}.</p>
      {budgetOnly ? (
        <p className="mt-2">
          Only the budget changed. The modeled memory is{" "}
          {previous.result.modeled_total_bytes === current.result.modeled_total_bytes
            ? "the same; only the budget line moved."
            : `different (${formatBytes(previous.result.modeled_total_bytes)} → ${formatBytes(
                current.result.modeled_total_bytes,
              )}).`}
        </p>
      ) : (
        <div className="mt-2 space-y-2 text-xs">
          {components.length > 0 && (
            <div>
              <p className="font-medium text-ink">Component values</p>
              <ul className="mt-0.5 space-y-0.5">
                {components.map((item) => {
                  const old = previous.components.find((entry) => entry.key === item.key);
                  return (
                    <li key={item.key} className="tabular-nums">
                      {shortLabel(item)}: {formatBytes(old?.value_bytes ?? null)} → {formatBytes(item.value_bytes)}
                    </li>
                  );
                })}
              </ul>
            </div>
          )}
          {resolved.length > 0 && (
            <div>
              <p className="font-medium text-ink">Resolved settings</p>
              <ul className="mt-0.5 space-y-0.5">
                {resolved.map((row) => (
                  <li key={row.key}>
                    {row.label}: {displayValue(before.get(row.key)?.value)} → {displayValue(row.value)}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {(kv.length > 0 || groups.length > 0) && (
            <div>
              <p className="font-medium text-ink">KV cache calculation</p>
              <ul className="mt-0.5 space-y-0.5 tabular-nums">
                {kv.map(([key, label, kind]) => (
                  <li key={key}>
                    {label}: {show(kvBefore[key], kind)} → {show(kvAfter[key], kind)}
                  </li>
                ))}
                {groups.map(({ group, old }) => (
                  <li key={group.group_id ?? group.name}>
                    {group.name} group: {displayValue(old?.blocks_per_request)} → {displayValue(group.blocks_per_request)}{" "}
                    blocks per request (token capacity {displayValue(old?.active_seq_cap)} →{" "}
                    {displayValue(group.active_seq_cap)})
                  </li>
                ))}
              </ul>
            </div>
          )}
          {activation.length > 0 && (
            <div>
              <p className="font-medium text-ink">Activation rule estimates (inputs to the peak, not parts of a sum)</p>
              <ul className="mt-0.5 space-y-0.5 tabular-nums">
                {activation.map((item) => (
                  <li key={item.id}>
                    {ruleName(item.id)}: {formatBytes(item.before)} → {formatBytes(item.after)}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {engine.length > 0 && (
            <div>
              <p className="font-medium text-ink">Engine buffer rules</p>
              <ul className="mt-0.5 space-y-0.5 tabular-nums">
                {engine.map((item) => (
                  <li key={item.id}>
                    {ruleName(item.id)}: {formatBytes(item.before)} → {formatBytes(item.after)}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {components.length === 0 && <p>No component value changed.</p>}
        </div>
      )}
    </section>
  );
}
