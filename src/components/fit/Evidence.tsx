import type { EstimateResponse, RuleRecord } from "../../lib/fitApi";
import { displayValue, formatInt, humanize, sourceLabel } from "../../lib/format";
import {
  ORIGIN_LABELS,
  STEP_STATUS_LABELS,
  attentionSelectionNotRequired,
  attentionSourceLabel,
  candidateText,
  moeBackendText,
  ruleName,
  stepLabel,
} from "../../lib/presentation";
import BackendResolutionList from "./BackendResolution";
import Disclosure from "./Disclosure";
import KeyValues from "./KeyValues";
import { KvTable } from "./KvView";
import { RecurrentEvidence } from "./RecurrentState";

function RuleRecords({ rules }: { rules: RuleRecord[] }) {
  return (
    <div className="space-y-3">
      {rules.map((rule) => (
        <div key={rule.rule_id} className="rounded border border-line p-3 text-xs">
          <p className="text-sm font-medium">{ruleName(rule.rule_id)}</p>
          <KeyValues
            rows={[
              ["Rule id", rule.rule_id],
              ["Category", rule.category],
              ["Status", rule.status],
              ["Bytes", rule.value_bytes === null ? "Unknown" : rule.value_bytes],
              ["Covers", rule.coverage],
              ["Not covered", rule.not_covered],
            ]}
          />
          {rule.assumptions.length > 0 && (
            <>
              <p className="mt-2 text-muted">Assumptions</p>
              <ul className="list-disc pl-5">
                {rule.assumptions.map((item, index) => (
                  <li key={index}>{item}</li>
                ))}
                {rule.assumptions_truncated && <li>…more in the estimator's rule record</li>}
              </ul>
            </>
          )}
          {rule.source_references.length > 0 && (
            <>
              <p className="mt-2 text-muted">Source references</p>
              <ul className="font-mono text-[11px] break-all">
                {rule.source_references.map((item, index) => (
                  <li key={index}>{item}</li>
                ))}
              </ul>
            </>
          )}
        </div>
      ))}
    </div>
  );
}

/**
 * Mapper prefixes on the attention row's detail when the KV resolver's status
 * is not_required: the current one, and the one cached responses still carry.
 * Both are replaced by the KV dtype check framing; the reason is kept.
 */
const NOT_REQUIRED_PREFIXES = ["Not needed for this estimate: ", "Not resolved for this profile: "];

function attentionDetail(detail: string): string {
  const prefix = NOT_REQUIRED_PREFIXES.find((item) => detail.startsWith(item));
  return prefix === undefined ? detail : `Reason: ${detail.slice(prefix.length)}`;
}

/** Every field the service returns, kept in one place and out of the overview. */
export default function Evidence({ data }: { data: EstimateResponse }) {
  const e = data.explanation;
  const w = e.weights;
  const attention = e.backends?.attention ?? null;
  const moe = e.backends?.moe ?? null;
  const selections = e.backend_resolution ?? null;
  return (
    <div className="space-y-2 text-sm">
      <Disclosure level="inline" title="Resolved inputs and sources">
        <div className="relative overflow-x-auto">
          <table className="w-full text-left">
            <thead className="text-xs text-muted">
              <tr>
                <th className="py-1 pr-3 font-normal">Setting</th>
                <th className="py-1 pr-3 font-normal">Value</th>
                <th className="py-1 font-normal">Source</th>
              </tr>
            </thead>
            <tbody>
              {data.resolved_inputs.map((item) => (
                <tr key={item.key} className="border-t border-line align-top">
                  <td className="py-1.5 pr-3">{item.label}</td>
                  <td className="py-1.5 pr-3 font-mono text-[13px]">
                    {item.value !== null
                      ? String(item.value)
                      : item.key === "attention_backend" && attentionSelectionNotRequired(attention)
                        ? "not set"
                        : "not resolved"}
                  </td>
                  <td className="py-1.5">
                    {(item.key === "attention_backend" && attentionSourceLabel(attention)) || sourceLabel(item.source)}
                    {item.detail && (
                      <span className="block text-xs text-muted">
                        {/* not_required is the KV dtype support check's status, not a statement that no
                            attention backend is used; keep the reason, fix the framing. */}
                        {item.key === "attention_backend" && attentionSelectionNotRequired(attention)
                          ? attentionDetail(item.detail)
                          : item.detail}
                      </span>
                    )}
                    {item.origin !== null && item.origin !== undefined && (
                      <span className="block text-xs text-muted">Origin: {ORIGIN_LABELS[item.origin] ?? item.origin}</span>
                    )}
                    {/* The service sends "" when it has no note for this input. */}
                    {item.affects_note !== null && item.affects_note !== undefined && item.affects_note !== "" && (
                      <span className="block text-xs text-muted">Effect note: {item.affects_note}</span>
                    )}
                    {item.key === "attention_backend" && attention?.selection_source_note && (
                      <span className="block text-xs text-muted">{attention.selection_source_note}</span>
                    )}
                    {item.key === "attention_backend" && attention && attention.candidates.length > 0 && (
                      <span className="block text-xs text-muted">
                        {attention.selected_backend ? "Evaluated: " : "Candidates: "}
                        {attention.candidates.map(candidateText).join(", ")}
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <BackendResolutionList title="Attention backend selection (estimator)" entries={selections?.attention} />
        {moe && (
          <p className="mt-2 text-xs">
            <span className="text-muted">MoE backend: </span>
            <span className="font-mono">{moe.value ?? "none"}</span> · {moeBackendText(moe)}
            {moe.source && <span className="text-muted"> ({sourceLabel(moe.source)})</span>}
          </p>
        )}
        <BackendResolutionList title="MoE backend selection (estimator)" entries={selections?.moe} />
      </Disclosure>

      <Disclosure level="inline" title="Identity: model, engine, code and metadata">
        <KeyValues
          rows={[
            ["Model and commit", `${data.model.model_id}@${data.model.revision}`],
            ["Requested revision", data.model.requested_revision],
            ["Model maximum context", `${formatInt(data.model.context_limit)} tokens (from its config)`],
            ["Hardware profile", `${data.profile.hardware.label} (${data.profile.hardware.id})`],
            ["Engine", `${data.profile.engine.label} (${data.profile.engine.id})`],
            ["Engine image digest", data.profile.engine.image_digest],
            ["Engine source commit", data.profile.engine.source_commit],
            ["Engine schema", `${data.profile.engine.schema_generation_method} · sha256 ${data.profile.engine.schema_file_sha256}`],
            [
              "Image environment",
              data.profile.engine.environment_verified
                ? "Verified against the image"
                : "Not verified against the image (schema parsed from pinned source)",
            ],
            [
              "Estimator source",
              `${data.profile.identity.estimator_source_revision}${
                data.profile.identity.uncommitted_source_changes ? " + uncommitted changes" : ""
              }`,
            ],
            ["Parsers", data.profile.identity.parser_versions],
            ["Metadata bundle", `${data.model.bundle.source}, prepared ${data.model.bundle.prepared_at}`],
            ["Bundle manifest sha256", data.model.bundle.manifest_sha256],
            ["API version", data.api_version],
          ]}
        />
      </Disclosure>

      <Disclosure level="inline" title="Weights: method and loading evidence">
        <div className="space-y-3">
          <KeyValues
            rows={[
              ["Path", w.path],
              ["Method", w.method],
              ["Boundary", w.boundary],
              ["Rank scope", w.rank_scope],
              ["Result bytes", w.value_bytes],
              ["File selection", w.checkpoint.selection_source],
              ...Object.entries(w.loading_adjustments).map(
                ([key, value]) => [humanize(key), value] as [string, unknown],
              ),
            ]}
          />
          <ul className="space-y-1.5">
            {Object.entries(w.loading_steps).map(([name, step]) => (
              <li key={name} className="text-xs">
                <span className="text-sm font-medium">{stepLabel(name)}</span> ·{" "}
                {STEP_STATUS_LABELS[String(step.status)] ?? String(step.status)}
                {Boolean(step.note || step.reason) && <span className="block text-muted">{String(step.note ?? step.reason)}</span>}
                {Object.entries(step)
                  .filter(([, value]) => typeof value === "object" && value !== null)
                  .map(([nested, value]) => (
                    <span key={nested} className="block text-muted">
                      {stepLabel(nested)}: {displayValue(value)}
                    </span>
                  ))}
              </li>
            ))}
          </ul>
          {w.unrecognized_tensor_count > 0 && (
            <div className="text-xs">
              <p className="text-muted">Unrecognized tensors ({formatInt(w.unrecognized_tensor_count)})</p>
              <ul className="font-mono break-all">
                {w.unrecognized_tensors.map((name) => (
                  <li key={name}>{name}</li>
                ))}
                {w.unrecognized_tensors.length < w.unrecognized_tensor_count && <li>…</li>}
              </ul>
            </div>
          )}
          {w.quantization && <KeyValues rows={Object.entries(w.quantization).map(([k, v]) => [`Quantization: ${humanize(k)}`, v])} />}
          {w.runtime_layout && (
            <KeyValues rows={Object.entries(w.runtime_layout).map(([k, v]) => [`Runtime layout: ${humanize(k)}`, v])} />
          )}
          <BackendResolutionList title="Linear backend selection (estimator)" entries={selections?.linear} />
        </div>
      </Disclosure>

      <Disclosure level="inline" title="KV cache: all intermediate values">
        <div className="space-y-3">
          <KeyValues
            rows={[
              ["Method", e.kv_cache.method],
              ...(e.kv_input_source !== null && e.kv_input_source !== undefined && e.kv_input_source !== ""
                ?([["Input source", e.kv_input_source]] as [string, unknown][])
                : []),
              ...Object.entries(e.kv_cache.formula_inputs).map(([key, value]) => [key, value] as [string, unknown]),
            ]}
          />
          <KvTable data={data} />
          {e.kv_cache.recurrent_state_evidence && <RecurrentEvidence evidence={e.kv_cache.recurrent_state_evidence} />}
          {e.kv_cache.recurrent_state && (
            <KeyValues
              rows={Object.entries(e.kv_cache.recurrent_state)
                .filter(([key]) => key !== "groups")
                .map(([key, value]) => [`Recurrent state: ${humanize(key)}`, value] as [string, unknown])}
            />
          )}
          <BackendResolutionList title="Recurrent (SSM) backend selection (estimator)" entries={selections?.ssm} />
        </div>
      </Disclosure>

      <Disclosure level="inline" title="Activation: rule records">
        <RuleRecords rules={e.activation.rules} />
      </Disclosure>

      <Disclosure level="inline" title="Engine buffers: rule records">
        <RuleRecords rules={e.engine_cost.rules} />
      </Disclosure>

      <Disclosure level="inline" title="Scope and limitations">
        <ul className="list-disc space-y-1 pl-5 text-muted">
          <li>Single GPU, tensor and pipeline parallel size 1. No speculative decoding, LoRA, or offload.</li>
          <li>Measurement history is disabled: every value comes from the estimator's formulas.</li>
          <li>
            CUDA graph memory is unknown, so the known overlap between graph pools and activation workspace is not
            evaluated.
          </li>
          <li>These figures have not been validated against a GPU run for this configuration.</li>
          <li>
            A supported model falls within the estimator's paths for this engine version; that does not mean every
            component is modeled.
          </li>
          <li>
            {data.profile.hardware.total_capacity_gib} GiB is the profile's nominal capacity used for input limits,
            not detected free memory.
          </li>
        </ul>
      </Disclosure>

      <Disclosure level="inline" title="Raw estimator status and coverage">
        <pre className="overflow-x-auto rounded bg-canvas p-3 font-mono text-[12px] leading-relaxed">
          {JSON.stringify({ raw: data.raw, gaps: data.gaps, components: data.components }, null, 2)}
        </pre>
      </Disclosure>
    </div>
  );
}
