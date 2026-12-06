import type { EstimateResponse, RuleRecord } from "../../lib/fitApi";
import { formatBytes } from "../../lib/format";
import { ruleName } from "../../lib/presentation";
import { StatusPill } from "./CalcCards";
import Disclosure from "./Disclosure";

function RuleLine({ rule }: { rule: RuleRecord }) {
  return (
    <li className="flex flex-wrap items-baseline justify-between gap-x-3 border-t border-line py-1.5 first:border-t-0">
      <span>{ruleName(rule.rule_id)}</span>
      <span className="tabular-nums">
        {rule.value_bytes === null ? <StatusPill status="unsupported" label="Unknown" /> : formatBytes(rule.value_bytes)}
      </span>
    </li>
  );
}

/** Activation: the total, the rule inputs, and an explicit note on aggregation. */
export function ActivationView({ data }: { data: EstimateResponse }) {
  const activation = data.explanation.activation;
  const gaps = data.components.find((item) => item.key === "activation")?.gaps ?? [];
  return (
    <div className="space-y-3 text-sm">
      <p>
        Temporary activation peak: <strong>{formatBytes(activation.value_bytes)}</strong>
      </p>
      <p className="text-muted">{activation.aggregation}</p>
      <div>
        <p className="text-xs text-muted">Rule estimates (inputs, not parts of a sum)</p>
        <ul className="mt-1 rounded border border-line px-3">
          {activation.rules.map((rule) => (
            <RuleLine key={rule.rule_id} rule={rule} />
          ))}
        </ul>
      </div>
      {gaps.length > 0 && (
        <p className="text-warn">Not modeled: {gaps.map((gap) => gap.label).join("; ")}.</p>
      )}
    </div>
  );
}

/**
 * Engine buffers: counted rules, rules that returned 0 B, and unresolved rules.
 * Applicability is not reported by the estimator, so a 0 B rule is not called
 * "not applicable".
 */
export function EngineCostView({ data }: { data: EstimateResponse }) {
  const engine = data.explanation.engine_cost;
  const component = data.components.find((item) => item.key === "engine_cost");
  const counted = engine.rules.filter((rule) => rule.value_bytes !== null && rule.value_bytes > 0);
  const zero = engine.rules.filter((rule) => rule.value_bytes === 0);
  const unresolved = engine.rules.filter((rule) => rule.value_bytes === null);
  const blocking = (component?.gaps ?? []).filter((gap) => gap.class === "blocking");
  const optional = (component?.gaps ?? []).filter((gap) => gap.class === "optional");
  return (
    <div className="space-y-3 text-sm">
      <p>
        Engine buffers: <strong>{formatBytes(engine.value_bytes)}</strong>{" "}
        {blocking.length + optional.length > 0 && <span className="text-warn">(partial)</span>}
      </p>
      <p className="text-muted">{engine.aggregation}</p>
      {counted.length > 0 && (
        <div>
          <p className="text-xs text-muted">Counted</p>
          <ul className="mt-1 rounded border border-line px-3">
            {counted.map((rule) => (
              <RuleLine key={rule.rule_id} rule={rule} />
            ))}
          </ul>
        </div>
      )}
      {unresolved.length > 0 && (
        <div>
          <p className="text-xs text-muted">Unresolved (a required input is missing; not counted)</p>
          <ul className="mt-1 rounded border border-warn/40 px-3">
            {unresolved.map((rule) => (
              <RuleLine key={rule.rule_id} rule={rule} />
            ))}
          </ul>
        </div>
      )}
      {blocking.length > 0 && (
        <p className="text-warn">Not modeled: {blocking.map((gap) => gap.label).join("; ")}.</p>
      )}
      {optional.length > 0 && (
        <p className="text-muted">Also not counted (optional): {optional.map((gap) => gap.label).join("; ")}.</p>
      )}
      {zero.length > 0 && (
        <Disclosure level="inline" title={`${zero.length} ${zero.length === 1 ? "rule" : "rules"} returned 0 B`}>
          <ul className="rounded border border-line px-3">
            {zero.map((rule) => (
              <RuleLine key={rule.rule_id} rule={rule} />
            ))}
          </ul>
        </Disclosure>
      )}
    </div>
  );
}

export function CudaGraphView({ data }: { data: EstimateResponse }) {
  const graph = data.explanation.cuda_graph;
  return (
    <div className="space-y-2 text-sm">
      <p>
        CUDA graph: <strong>{formatBytes(graph.value_bytes)}</strong>
      </p>
      <p className="text-muted">
        {graph.value_bytes === null
          ? graph.reason
          : "Estimated for this configuration; see Technical details for the method."}
      </p>
    </div>
  );
}
