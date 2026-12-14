import { useEffect, useMemo, useState, type ReactNode } from "react";
import data from "../../data/offlineWalkthrough/runs.json";
import simulations from "../../data/offlineWalkthrough/simulation/runs.json";
import type { AssemblyTrace, ConfigItem, OutputFragment } from "../../data/configurationExamples";
import { ConfigureExplorer } from "./ConfigureExplorer";
import { StageNavigation } from "./StageNavigation";

type Scalar = string | number | boolean | null;
type Change = { before: unknown; after: unknown; previously_present: boolean; present: boolean };
interface Estimate {
  reason: string; fit: string; partial: boolean; memory: Record<string, number | null>;
  coverage: Record<string, string>; unmodeled: string[]; changes: Record<string, Change | undefined>;
}
type Simulation = typeof simulations.runs[number]["simulation"];
interface Run {
  simulation?: Simulation;
  id: string; runId: string; manifestHash: string; artifactHashes: Record<string, string>;
  request: { raw_request: string; model: string; intent: string; intended_features: string[];
    context: number; max_sequences: number; requested_dtype: string; image: string; feature_request?: string };
  verified: Record<string, { value: unknown; user_said: boolean; verified_by: string | null; chosen_by: string | null } | undefined>;
  model: { revision: string; facts: { architecture: string; quant_method: string | null }; bundleHash: string;
    schema: { engine_version: string; image_digest: string; schema_file_sha256: string }; chartHash: string };
  resource: { node: string; gpu: string; gpu_count: number; compute_capability: string;
    total_gib_per_gpu: number; available_gib_per_gpu: number; available_cpu_cores: number; available_host_memory_gib: number };
  estimates: Estimate[]; plan: Record<string, Scalar>; engineReason: string;
  configuration: { base: ConfigItem[]; expert: ConfigItem[]; summary: string; source: string | null;
    finalPlan: AssemblyTrace["finalPlan"]; combinedArguments: AssemblyTrace["combinedArguments"];
    fragments: OutputFragment[]; commandFragments: OutputFragment[]; evidence: string[]; status: string; cacheLookup: string; cacheDifferences: string[];
    validationRan: boolean; issues: string[]; notes: string[]; merge: Record<string, { before: unknown; after: unknown }> };
  checks: Record<string, boolean>; consistency: Record<string, boolean>; statuses: string[]; status: string; reason: string;
}
interface Documents { yaml: string; manifest: string }

export const offlineRuns = data.runs as Run[];
export const simulatedRuns = simulations.runs as Run[];
const documents = import.meta.glob<Documents>(
  ["../../data/offlineWalkthrough/documents/*.json", "../../data/offlineWalkthrough/simulation/documents/*.json"],
  { import: "default" },
);
const stageNames = ["Request", "Plan", "Configure", "Approve", "Deploy", "Verify"];
const btn = "rounded border border-line bg-panel px-3 py-2 text-sm disabled:opacity-40";
const panel = "min-w-0 rounded-lg border border-line bg-panel p-4";
const memoryNames: Record<string, string> = {
  weight_bytes: "Weights", kv_cache_bytes: "KV cache", transient_peak_bytes: "Activation peak",
  cuda_graph_bytes: "CUDA graph", engine_cost_bytes: "Engine cost", modeled_total_bytes: "Modeled total",
  remaining_for_unmodeled: "Remaining budget",
};

function show(value: unknown): string {
  return value == null ? "Unspecified" : typeof value === "object" ? JSON.stringify(value) : String(value);
}
function Facts({ rows }: { rows: [string, unknown][] }) {
  return <dl className="grid gap-x-5 sm:grid-cols-2">{rows.map(([name, value]) => <div key={name} className="min-w-0 border-b border-line py-2">
    <dt className="text-xs text-muted">{name}</dt><dd className="mt-1 break-words text-sm [overflow-wrap:anywhere]">{show(value)}</dd>
  </div>)}</dl>;
}

function ChangeTable({ comparison }: { comparison: typeof data.comparison }) {
  const [includeEqual, setIncludeEqual] = useState(false);
  return <details className={panel + " mt-4"}><summary className="cursor-pointer text-sm font-medium">Compare Qwen2.5 baseline and expanded</summary>
    <label className="my-3 flex items-center gap-2 text-sm"><input type="checkbox" checked={includeEqual}
      onChange={e => setIncludeEqual(e.target.checked)} />Include unchanged fields</label>
    <div tabIndex={0} className="max-h-96 overflow-auto"><table className="w-full text-left text-xs"><caption className="sr-only">
      Recorded requests, final estimates in bytes, coverage, plans and generated YAML</caption>
      <thead><tr>{["Stage / field", "Baseline", "Expanded", "Change"].map(h => <th key={h} scope="col" className="p-2">{h}</th>)}</tr></thead>
      <tbody>{comparison.filter(row => row.changed || includeEqual).map(row => <tr key={row.group + row.field}
        className={row.changed ? "border-t border-line bg-accent-soft" : "border-t border-line"}>
        <th scope="row" className="min-w-32 p-2 font-medium">{row.group}<br/><code>{row.field}</code></th>
        {[row.baseline, row.expanded, row.changed ? "Changed" : "Equal"].map((v, i) => <td key={i} className="p-2 [overflow-wrap:anywhere]">{v}</td>)}
      </tr>)}</tbody></table></div></details>;
}

function Plan({ run }: { run: Run }) {
  const { resource, estimates, plan } = run;
  return <div className="space-y-4">
    <div className="grid gap-3 lg:grid-cols-2"><section className={panel}><h3 className="font-semibold">Synthetic resource input</h3>
      <Facts rows={[["Node", resource.node], ["GPUs", resource.gpu_count + " × " + resource.gpu],
        ["Compute capability", resource.compute_capability], ["Budget per GPU", resource.available_gib_per_gpu + " of " + resource.total_gib_per_gpu + " GiB"],
        ["Available vCPUs", resource.available_cpu_cores], ["Available host memory", resource.available_host_memory_gib + " GiB"]]} />
    </section><section className={panel}><h3 className="font-semibold">Selected placement</h3>
      <p className="mt-2 text-sm">{run.engineReason}</p><Facts rows={[["Node", plan.node], ["Engine", plan.engine_version],
        ["Tensor parallelism", plan.tensor_parallel], ["Pipeline parallelism", plan.pipeline_parallel],
        ["Effective batch tokens", plan.effective_max_num_batched_tokens], ["Runtime dtype", plan.runtime_dtype]]} /></section></div>
    <section className={panel}><h3 className="font-semibold">Memory estimates</h3>
      <div className="mt-2 overflow-x-auto" tabIndex={0}><table className="w-full text-left text-sm">
        <thead><tr><th scope="col" className="p-2">Component</th>{estimates.map((e, i) => <th key={i} scope="col" className="p-2 capitalize">{e.reason}</th>)}</tr></thead>
        <tbody>{Object.entries(memoryNames).map(([key, label]) => <tr key={key} className="border-t border-line"><th scope="row" className="p-2 font-normal">{label}</th>
          {estimates.map((e, i) => <td key={i} className="p-2 tabular-nums">{e.memory[key] == null ? "Unknown" :
            e.memory[key].toLocaleString("en-US") + " B"}</td>)}</tr>)}</tbody>
      </table></div>{estimates.map((e, i) => <details className="mt-3 text-sm" key={i}>
        <summary className="cursor-pointer">{e.reason} · {e.fit} · {e.partial ? "partial coverage" : "complete coverage"}</summary>
        <Facts rows={Object.entries(e.coverage)} /><p className="mt-2 text-xs text-muted">Unmodeled terms · {e.unmodeled.join(", ") || "None recorded"}</p>
      </details>)}</section>
  </div>;
}

function Configure({ run, reducedMotion }: { run: Run; reducedMotion: boolean }) {
  const c = run.configuration;
  const [docs, setDocs] = useState<Documents>();
  const [failed, setFailed] = useState(false);
  const hasValues = Boolean(run.artifactHashes["artifacts/values.yaml"]);
  useEffect(() => {
    if (!hasValues) return;
    let current = true;
    const folder = run.simulation ? "simulation/documents/" : "documents/";
    const load = documents["../../data/offlineWalkthrough/" + folder + run.id + ".json"];
    if (load) load().then(result => { if (current) setDocs(result); }).catch(() => { if (current) setFailed(true); });
    else setFailed(true);
    return () => { current = false; };
  }, [hasValues, run.id, run.simulation]);
  const trace = useMemo<AssemblyTrace>(() => ({
    id: run.id, context: run.request.context, evidence: "Recorded configuration · " + run.model.schema.engine_version,
    outcome: hasValues ? "Generated" : "CONFIG_NEEDS_REVIEW",
    base: c.base, expert: c.expert, fragments: c.fragments, combinedArguments: c.combinedArguments,
    finalPlan: c.finalPlan, yaml: docs?.yaml ?? null, recording: { source: c.source,
      summary: c.validationRan ? "No additions needed." : "Proposal not generated.",
      manifest: docs?.manifest ?? null, commandFragments: c.commandFragments,
      refits: run.estimates.slice(1).map((e, i) => ({ reason: e.reason, changes: [
        "Modeled total (bytes) · " + run.estimates[i].memory.modeled_total_bytes + " → " + e.memory.modeled_total_bytes,
        "Weights (bytes) · " + (run.estimates[i].memory.weight_bytes ?? "Unknown") + " → " + (e.memory.weight_bytes ?? "Unknown"),
        ...Object.entries(e.changes)
        .filter(([key]) => !key.startsWith("source_refs."))
        .flatMap(([key, delta]) => delta ? [key + " · " + (delta.previously_present ? show(delta.before) : "Absent") + " → " + show(delta.after)] : [])] })) },
  }), [run, c, docs, hasValues]);
  if (hasValues && !docs) return <p role="status">{failed ? "The recorded document could not be opened." : "Opening recorded documents…"}</p>;
  return <div>{run.request.intended_features.length > 0 && <p className="mb-3 text-sm">
    <strong>Requested feature</strong> · {run.request.feature_request ?? run.request.intended_features.join(", ")}</p>}
    <ConfigureExplorer reducedMotion={reducedMotion} trace={trace} />
    <details className={panel + " mt-4"}><summary className="cursor-pointer text-sm font-medium">Expert evidence and merge</summary>
      <p className="mt-2 text-sm">{c.summary}</p>
      {run.simulation?.review.map(row => <div key={row.condition} className="mt-3 border-t border-line pt-2 text-sm">
        <strong>{row.condition}</strong><p>{row.disposition}{row.setting ? " · " + row.setting : ""}</p>
        <p className="break-words text-xs text-muted">{row.evidence}</p></div>)}
      <Facts rows={[["Proposal source", c.source ?? "Evidence collection stopped"], ["Resolver status", c.status], ["Resolver cache", c.cacheLookup + (c.cacheDifferences.length ? " · " + c.cacheDifferences.join(", ") : "")],
        ["Evidence files", c.evidence.join(", ") || "Collection incomplete"],
        ["Validation", c.validationRan ? "Executed" : "Not reached"],
        ["Applied changes", Object.keys(c.merge).length ? Object.keys(c.merge).join(", ") : c.validationRan ? "None" : "Not reached"]]} />
    </details>
    {Object.keys(run.checks).length > 0 && <details className={panel + " mt-3"}><summary className="cursor-pointer text-sm font-medium">Local manifest checks</summary>
      <Facts rows={Object.entries({ ...run.checks, ...run.consistency }).map(([k, ok]) => [k, ok ? "Passed" : "Failed"])} /></details>}
  </div>;
}

function RecordedRequest({ run }: { run: Run }) {
  return <div className={panel}><h3 className="font-semibold">Request and verified identity</h3>
    <blockquote className="my-3 border-l-2 border-accent pl-3 text-sm">{run.request.raw_request}</blockquote>
    <Facts rows={[["Model", run.request.model], ["Pinned revision", run.model.revision], ["Intent", run.request.feature_request ?? run.request.intent],
      ["Driver feature intent", run.request.intended_features.join(", ") || "None requested"],
      ["Requested dtype", run.request.requested_dtype], ["Verified architecture", run.model.facts.architecture],
      ["Checkpoint quantization", run.model.facts.quant_method ?? "None declared"], ["Image", run.request.image]]} />
    <details className="mt-3 text-sm"><summary className="cursor-pointer">Verified request fields</summary>
      <Facts rows={Object.entries(run.verified).flatMap(([k, v]): [string, string][] => v ? [[k, show(v.value) + " · " + (v.verified_by ?? v.chosen_by ?? "Verifier")]] : [])} /></details></div>;
}

function ApplyStage({ simulation, stage }: { simulation: Simulation; stage: number }) {
  const { approval, deployment } = simulation;
  if (stage === 3 && approval) return <section className={panel}>
    <h3 className="font-semibold">Simulated approval decision</h3>
    <Facts rows={[["Decision", approval.decision], ["Input source", approval.source],
      ["Release", approval.release_name], ["Namespace", approval.namespace], ["Context", approval.kube_context],
      ["Node", approval.node], ["Chart", approval.chart_path], ["Values file", approval.per_model_values_path],
      ["Selected download files", approval.fileCount], ["Download limit (GiB)", approval.download_cap_gib],
      ["Prepared payload SHA-256", approval.payloadSha256], ["Values SHA-256", approval.values_yaml_sha256],
      ["Chart SHA-256", approval.chart_dir_sha256],
      ["Downstream comparison", deployment?.reason ?? "Not reached"]]} />
  </section>;
  if (stage === 4 && deployment) return <section className={panel}>
    <h3 className="font-semibold">Deployment input check</h3>
    <p className="mt-2 text-sm">{deployment.reason}</p>
    <Facts rows={[["Operation entered", "tools.sandbox." + deployment.operation],
      ["Release", approval?.release_name], ["Only in approved callback input", deployment.executed_only.join(", ") || "None"],
      ["Only in recomputed payload", deployment.expected_only.join(", ") || "None"],
      ["Changed shared fields", deployment.changed.join(", ") || "None"],
      ["Chart and values fingerprints", deployment.matchingFingerprints ? "Match" : "Differ"],
      ["External deployment commands", deployment.externalRequests.length], ["Simulated command responses", deployment.externalResponses.length]]} />
  </section>;
  return null;
}

export function OfflineWalkthrough({ run, selector }: { run: Run; selector: ReactNode }) {
  const [stage, setStage] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const blocked = run.statuses.indexOf("Blocked");
  const end = blocked >= 0 ? blocked : stageNames.length - 1;
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return;
    const update = () => setReducedMotion(mq.matches);
    update(); mq.addEventListener?.("change", update);
    return () => mq.removeEventListener?.("change", update);
  }, []);
  useEffect(() => {
    if (!playing) return;
    if (stage >= end) { setPlaying(false); return; }
    const timer = window.setTimeout(() => setStage(s => s + 1), reducedMotion ? 0 : 1100);
    return () => window.clearTimeout(timer);
  }, [playing, stage, end, reducedMotion]);
  const select = (i: number) => { setPlaying(false); setStage(i); };
  const status = run.statuses[stage];
  return <div>
    <section className="rounded-xl border border-line bg-panel p-5 sm:p-6">
      <div className="flex flex-wrap items-end justify-between gap-3"><p className="text-sm font-medium text-accent">{run.simulation ? "Simulated deployment walkthrough" : "Offline planning run"}</p>{selector}</div>
      <div className="mt-3 grid grid-cols-1 gap-6 lg:grid-cols-[1.2fr_.8fr]"><div className="min-w-0"><h2 className="text-xl font-semibold [overflow-wrap:anywhere]">{run.request.model}</h2>
        <p className="mt-2 max-w-prose text-sm text-muted">{run.simulation ? "Agent decisions and configuration were produced by the project code. Cluster responses and approval input were simulated. Expert proposals were supplied by Codex and validated by the project." : blocked >= 0 ? "The agent planned this request with offline resource inputs. Evidence collection stopped before an Expert proposal could be prepared." :
          "Configuration produced by the agent code using offline resource inputs. Expert proposals were supplied by Codex and checked by the project's validator."} {run.simulation ? "No live deployment was performed." : "No deployment was performed."}</p>
        {blocked >= 0 && <p className="mt-3 text-sm text-warn [overflow-wrap:anywhere]"><strong>Stopped at {stageNames[blocked]}.</strong> {run.reason}</p>}
        <button type="button" className={"mt-4 " + btn} onClick={() => { setStage(0); setPlaying(true); }}>{run.simulation ? "Replay simulation" : "Replay planning run"}</button>
      </div><div className="rounded-lg border border-line bg-canvas p-4"><Facts rows={[["Context", run.request.context], ["Maximum sequences", run.request.max_sequences],
        ["Engine", run.model.schema.engine_version], ["Driver outcome", run.status]]} /></div></div>
    </section>
    {(run.id === "qwen25-baseline" || run.id === "qwen25-expanded") && <ChangeTable comparison={run.simulation ? simulations.comparison : data.comparison} />}
    <section className="mt-8"><div className="flex flex-wrap items-end justify-between gap-2"><h2 className="text-xl font-semibold">{run.simulation ? "Recorded apply attempt" : "Recorded planning pipeline"}</h2>
      <span className="text-xs text-muted" aria-live="polite">Playback {playing ? "playing" : "stopped"}</span></div>
      <StageNavigation stages={stageNames.map((label, i) => ({ id: label, label, status: run.statuses[i],
        style: (i === stage ? "ring-2 ring-accent " : "") + (run.statuses[i] === "Blocked" ? "border-warn bg-warn-soft text-warn" : "border-line bg-panel") }))}
        selected={stage} onSelect={select} />
      <div className="mt-4 flex flex-wrap gap-2" aria-label="Playback controls">
        <button type="button" className={btn} disabled={!playing} onClick={() => setPlaying(false)}>Pause</button>
        <button type="button" className={btn} disabled={playing || stage >= end} onClick={() => setPlaying(true)}>Resume</button>
        <button type="button" className={btn} disabled={!stage} onClick={() => select(stage - 1)}>Previous stage</button>
        <button type="button" className={btn} disabled={stage === 5} onClick={() => select(stage + 1)}>Next stage</button>
        <button type="button" className={btn} onClick={() => select(0)}>Restart</button>
      </div>
    </section>
    <section className="mt-6 min-w-0 rounded-xl border border-line bg-canvas p-4 sm:p-5" aria-labelledby="offline-stage">
      <header className="mb-4 flex items-center justify-between gap-3"><h2 id="offline-stage" className="text-xl font-semibold">{stageNames[stage]}</h2>
        <span className="rounded border border-line bg-panel px-2 py-1 text-xs">{run.simulation && "Simulation · "}{status}</span></header>
      {status === "Not reached" ? <p className={panel}>Not reached. The run stopped at {stageNames[blocked]}.</p> :
        stage === 0 ? <RecordedRequest run={run} /> : stage === 1 ? <Plan run={run} /> :
        stage === 2 ? <Configure run={run} reducedMotion={reducedMotion} /> :
        run.simulation ? <ApplyStage simulation={run.simulation} stage={stage} /> :
        <p className={panel}>{["Deployment approval", "Deployment", "Runtime verification"][stage - 3]} · {status}.</p>}
    </section>
    <details className={panel + " mt-4"}><summary className="cursor-pointer text-sm font-medium">Recording and artifact fingerprints</summary>
      <Facts rows={[["Run ID", run.runId], ...(run.simulation ? [["Parent planning run", run.simulation.parentRun],
        ["Material archive SHA-256", run.simulation.materials]] as [string, string][] : []), ["Run manifest SHA-256", run.manifestHash], ["Model bundle SHA-256", run.model.bundleHash],
        ["Schema SHA-256", run.model.schema.schema_file_sha256], ["Chart SHA-256", run.model.chartHash], ...Object.entries(run.artifactHashes)]} />
    </details>
  </div>;
}
