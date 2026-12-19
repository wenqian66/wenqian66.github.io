import { Fragment, useId, useState } from "react";
import recordings from "../../data/offlineWalkthrough/simulation/catalog/planEvidence.json";
import type { Run } from "./OfflineWalkthrough";
import { engineName, shortModelName } from "./WalkthroughHeader";
import { replayNode, replayNodeText } from "./replayNode";
import "./Plan.css";

type Evidence = typeof recordings[keyof typeof recordings];
const evidenceByRun: Readonly<Record<string, Evidence | undefined>> = recordings;
const steps = ["Discover fleet", "Resolve dtype", "Engine candidates", "Weights & scheduler", "Check placement", "Initial DeployPlan"];
const missing = "Not recorded";
const gib = 1024 ** 3;
const number = (value: number | null | undefined) => value == null ? missing : value.toLocaleString("en-US");
const memory = (bytes: number) => (bytes / gib).toFixed(2) + " GiB";
const dtypeLabel: Record<string, string> = { bfloat16: "BF16", float16: "FP16", float32: "FP32" };
const engineLabel = (name: string | null) => name === "tensorrt-llm" ? "TensorRT-LLM" : engineName(name);

const otherFleetNodes = [
  { node: "dsrs-naboo-worker-a100-03", free: 3.8 },
  { node: "dsrs-naboo-worker-a100-02", free: 3.0 },
  { node: "dsrs-naboo-worker-a100-01", free: 1.1 },
];
const fleetTotal = 79.2;

function Fleet({ budgetGiB }: { budgetGiB: number }) {
  const fleet = [{ node: replayNode, free: budgetGiB }, ...otherFleetNodes];
  return <>
    <header><h3>GPU snapshot</h3><small>Deployment replay</small></header>
    <div className="plan-scroll"><table className="plan-fleet">
      <thead><tr><th>Node</th><th>GPU</th><th colSpan={2} aria-sort="descending">Free VRAM per GPU ↓</th></tr></thead>
      <tbody>{fleet.map(({ node, free }) => <tr key={node}>
        <th scope="row"><code>{node}</code></th><td>A100</td>
        <td><div className="plan-meter" aria-hidden="true"><i style={{ width: free / fleetTotal * 100 + "%" }} /></div></td>
        <td>{node === replayNode ? number(free) : free.toFixed(1)} / {fleetTotal} GiB</td>
      </tr>)}</tbody>
    </table></div>
  </>;
}

function Dtype({ evidence, gpu }: { evidence: Evidence; gpu: string }) {
  const { dtype, plan } = evidence;
  const rules = [
    ["request", "Requested dtype", dtype.decision === "request" ? dtype.runtime : "Not set"],
    ["gpu", "GPU supports", gpu],
    ["quantization", "Quantization", dtype.quantization?.toUpperCase() ?? "None"],
    ["restriction", "Model restriction", dtype.decision === "restriction" ? "Requires BF16" : "No FP16 block"],
    ["config", "Use model dtype?", "Supported"],
    ["fallback", "Fallback", "First supported dtype"],
  ];
  const stop = rules.findIndex(([key]) => key === dtype.decision);
  const source = ({
    request: ["User request", dtype.runtime],
    quantization: [dtype.quantization?.toUpperCase() + " priority", dtype.methodDtypes.join(" → ")],
    restriction: ["Model requires", "bfloat16"],
    config: ["config.json", dtype.config],
    fallback: ["Fallback priority", "bfloat16 → float16 → float32"],
  })[dtype.decision];
  return <>
    <header><h3>Runtime dtype decision</h3><small>{engineLabel(plan.engine)} {plan.engine_version}</small></header>
    <div className="plan-scroll" tabIndex={0} aria-label="Runtime dtype decision path">
      <div className="plan-rules">
        {rules.map(([key, label, value], index) => <div key={key} className="plan-rule"
          data-state={index === stop ? "match" : index > stop ? "skipped" : "visited"}>
          <strong>{label}</strong>
          <span>{index > stop ? (key === "fallback" ? "BF16 → FP16 → FP32" : "—") : value}</span>
          {key === "gpu" && index < stop && <small>{dtype.supported.map(v => dtypeLabel[v] ?? v).join(" · ")}</small>}
        </div>)}
        <div className="plan-dtype-result" style={{ gridColumn: stop < 2 ? "1 / span 4" : stop < 4 ? "2 / span 4" : "3 / span 4" }}>
          <div><small>{source?.[0]}</small><code>{source?.[1] ?? missing}</code></div>
          {stop > 0 && <><span aria-hidden="true">→</span><div><small>GPU supports</small><div className="plan-types">
            {dtype.supported.map(value => <code key={value} data-match={value === dtype.runtime}>{value}</code>)}
          </div></div></>}
          <span aria-hidden="true">→</span><div><small>Runtime dtype</small><strong><code>{dtype.runtime}</code></strong></div>
        </div>
      </div>
    </div>
  </>;
}

function Candidates({ evidence, requested }: { evidence: Evidence; requested: string | null }) {
  const rows = evidence.candidates.map(candidate => {
    const named = candidate.available && requested != null ? requested === candidate.engine : null;
    return { ...candidate, named, retained: candidate.available && candidate.compatible && named !== false };
  });
  const retained = rows.filter(row => row.retained);
  return <>
    <header><h3>Filter engine candidates</h3><small>009-candidates</small></header>
    {evidence.candidates.length > 1 && <p className="plan-constraint"><strong>Hard-constraint check</strong> GPU target · no single-engine restriction</p>}
    <div className="plan-scroll"><table className="plan-candidates">
      <thead><tr><th>Engine</th><th>Deployment chart</th><th>Named in the user request?</th><th>Outcome</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.engine} data-retained={row.retained}>
        <th scope="row">{engineLabel(row.engine)}</th><td>{row.available ? "Available" : "Unavailable"}</td>
        <td>{row.named == null ? "—" : row.named ? "Yes" : "No"}</td><td>{row.retained ? "Retained" : "Excluded"}</td>
      </tr>)}</tbody>
    </table></div>
    {retained.length === 1 && <footer>Only {engineLabel(retained[0].engine)} remains. Continue to estimate its GPU memory requirements.</footer>}
  </>;
}

function Weights({ evidence, gpu }: { evidence: Evidence; gpu: string }) {
  const { plan, weights, scheduler } = evidence;
  const defaultSource = engineLabel(plan.engine) + " default for " + gpu;
  return <>
    <header><h3>Inputs for the GPU memory estimate</h3></header>
    <div className="plan-columns"><div>
      <h4>Model weight files</h4><p>Hugging Face · {plan.artifact_repo}</p>
      <small title={plan.artifact_revision}>Pinned revision {plan.artifact_revision.slice(0, 12)}…</small>
      <div className="plan-weight-total"><small>Total from Hugging Face file sizes</small>
        <div><strong>{memory(weights.bytes)}</strong><small>{weights.files} {weights.format === "safetensors" ? "SafeTensors" : weights.format} files{weights.source === "index_weight_map" && " · checkpoint index"}</small></div>
      </div>
    </div><div><h4>Workload used for sizing</h4>
      <dl className="plan-workload">
        <div><dt>Max tokens per scheduling step</dt><dd>{number(scheduler.tokens)}<small>{scheduler.requestedTokens == null ? defaultSource : "From the request"}</small></dd></div>
        <div><dt>Max concurrent sequences</dt><dd>{number(scheduler.sequences)}<small>{scheduler.requestedSequences == null ? defaultSource : "From the request"}</small></dd></div>
      </dl>
    </div></div>
  </>;
}

function Placement({ evidence, run }: { evidence: Evidence; run: Run }) {
  const { placement } = evidence;
  const estimate = run.estimates.find(row => row.reason === "initial candidate");
  if (!estimate) return <p>{missing}</p>;
  const { memory: bytes, coverage } = estimate;
  const total = bytes.modeled_total_bytes;
  const segments = [
    { label: coverage.weights === "partial" ? "Known weights" : "Weights", bytes: bytes.weight_bytes, color: "weights" },
    { label: "KV cache", bytes: bytes.kv_cache_bytes, color: "kv" },
    { label: "Other modeled", bytes: total == null ? null : total - (bytes.weight_bytes ?? 0) - (bytes.kv_cache_bytes ?? 0), color: "other" },
  ].filter(segment => segment.bytes != null && segment.bytes > 0);
  const notes = [
    estimate.partial ? "Partial coverage" : "Complete coverage",
    coverage.weights === "not_modeled" ? "Weight memory is unknown" : coverage.weights === "partial" ? "Weight memory is partially modeled" : null,
    bytes.cuda_graph_bytes == null ? "CUDA graph memory is unknown" : null,
  ].filter(Boolean);
  return <>
    <header><h3>{placement.gpus === 1 ? "Single-GPU capacity check" : "Capacity check"}</h3><small>Recorded placement</small></header>
    <p>{run.verified.target_node?.value
      ? "The planner checks the GPU memory available on the requested node."
      : "The planner checks the GPU with the most free memory first."}</p>
    <div className="plan-line plan-budget"><strong>{total == null ? missing : memory(total)} {coverage.weights === "complete" ? "modeled" : "known subtotal"}</strong><span>{number(placement.budgetGiB)} GiB available</span></div>
    <div className="plan-meter plan-capacity" aria-hidden="true">{segments.map(segment => <i key={segment.color} data-part={segment.color}
      style={{ width: Math.min(100, segment.bytes! / (placement.budgetGiB * gib) * 100) + "%" }} />)}</div>
    <div className="plan-line"><div className="plan-legend">{segments.map(s => <small key={s.color}><i data-part={s.color} />{s.label}</small>)}</div>
      {bytes.remaining_for_unmodeled != null && <small>{memory(bytes.remaining_for_unmodeled)} before unmodeled costs</small>}</div>
    <footer className="plan-line"><div><strong>{estimate.fit === "estimated_fit" ? "Estimated fit" : estimate.fit.replaceAll("_", " ")} · candidate {placement.feasible ? "retained" : "excluded"}</strong>
      <small>{notes.join(" · ")}</small></div><a href="/tools/fit-calculator/">Open Fit Calculator ↗</a></footer>
  </>;
}

function Output({ evidence }: { evidence: Evidence }) {
  const { plan, selection } = evidence;
  const digest = plan.image.split("@sha256:")[1];
  const imageSummary = engineLabel(plan.engine) + " " + plan.engine_version + (digest ? " · " + digest.slice(0, 12) + "…" : "");
  const fields = [
    ["Engine image", <details><summary>{imageSummary}</summary><code>{plan.image}</code></details>], ["Placement", replayNodeText(plan.node) + " · TP " + plan.tensor_parallel + " · PP " + plan.pipeline_parallel],
    ["Model revision", <details><summary>{plan.artifact_revision.slice(0, 12)}…</summary><code>{plan.artifact_revision}</code></details>], ["Runtime / KV dtype", plan.runtime_dtype + " / " + plan.kv_cache_dtype],
    ["Context / max sequences", number(plan.max_model_len) + " tokens / " + number(plan.max_num_seqs)],
    ["KV cache budget", plan.kv_budget_bytes_requested == null ? missing : number(plan.kv_budget_bytes_requested) + " B"],
  ] as const;
  return <>
    <header><h3>Output to Configure</h3><small>016-engine · 017-initial-plan</small></header>
    <p>{engineLabel(plan.engine)} selected · {selection.reason === "user_requested_engine" ? "Requested engine passed feasibility" : selection.reason} · {selection.benchmark ? "Benchmark run" : "No benchmark run"}</p>
    <dl className="plan-output">{fields.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value ?? missing}</dd></div>)}</dl>
    <footer>Stage 3 Configure <span aria-hidden="true">→</span> <strong>Build base arguments</strong></footer>
  </>;
}

export function Plan({ run }: { run: Run }) {
  const [selected, setSelected] = useState(0);
  const id = useId();
  const evidence = evidenceByRun[run.runId];
  if (!evidence) return <p>Plan evidence not recorded for this run.</p>;
  const engine = run.verified.engine;
  const requested = engine?.user_said && typeof engine.value === "string" ? engine.value : null;
  const gpu = run.resource.gpu.replace(/-\d+GB$/, "");
  const panels = [<Fleet budgetGiB={evidence.placement.budgetGiB} />, <Dtype evidence={evidence} gpu={gpu} />, <Candidates evidence={evidence} requested={requested} />,
    <Weights evidence={evidence} gpu={gpu} />, <Placement evidence={evidence} run={run} />, <Output evidence={evidence} />];
  return <div className="plan-stage">
    <div className="request-sentence"><strong>Verified request</strong><div className="plan-line">
      <span>{shortModelName(run.request.model)} · {run.caseLabel}</span>
      <span>{engineLabel(requested)} · {number(run.request.context)} tokens · {number(run.request.max_sequences)} sequences</span>
    </div></div>
    <div className="plan-scroll plan-tabs-scroll"><div role="tablist" aria-label="Plan steps" className="request-cards plan-tabs">
      {steps.map((step, index) => <Fragment key={step}>
        {index > 0 && <span className="request-connector" aria-hidden="true">→</span>}
        <button type="button" role="tab" id={id + "-tab-" + index} aria-controls={id + "-panel-" + index}
          aria-selected={selected === index} aria-expanded={selected === index} tabIndex={selected === index ? 0 : -1}
          onClick={() => setSelected(index)} onKeyDown={event => {
            const next = { Home: 0, End: steps.length - 1, ArrowRight: (index + 1) % steps.length, ArrowLeft: (index + steps.length - 1) % steps.length }[event.key];
            if (next === undefined) return;
            event.preventDefault();
            setSelected(next);
            document.getElementById(id + "-tab-" + next)?.focus();
          }}>{step}<span aria-hidden="true">{selected === index ? "⌃" : "⌄"}</span></button>
      </Fragment>)}
    </div></div>
    {steps.map((step, index) => <section key={step} role="tabpanel" hidden={selected !== index} id={id + "-panel-" + index}
      aria-labelledby={id + "-tab-" + index} tabIndex={0} className="plan-panel">{selected === index && panels[index]}</section>)}
  </div>;
}
