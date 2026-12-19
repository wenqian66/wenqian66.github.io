import { deploymentCommand } from "./DeploymentCommand";
import { DeployPanel, VerifyPanel, deployEvidence } from "./DeployVerify";
import { ApprovalReview, type ReplayDecision } from "./ApprovalReview";
import { Plan } from "./Plan";
import { Request } from "./Request";
import { fromExportedRun } from "./requestEvidence";
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import data from "../../data/offlineWalkthrough/runs.json";
import { ContainerCommand } from "./ContainerCommand";
import catalog from "../../data/offlineWalkthrough/simulation/catalog/runs.json";
import simulations from "../../data/offlineWalkthrough/simulation/runs.json";
import type { AssemblyTrace, CommandToken, ConfigItem, OutputFragment } from "../../data/configurationExamples";
import { ConfigureExplorer, type AssemblyPlayback } from "./ConfigureExplorer";
import { WalkthroughHeader, type WalkthroughFacts } from "./WalkthroughHeader";
import { StageNavigation } from "./StageNavigation";
import { replayNodeText } from "./replayNode";

type Scalar = string | number | boolean | null;
type Change = { before: unknown; after: unknown; previously_present: boolean; present: boolean };
interface Estimate {
  reason: string; fit: string; partial: boolean; memory: Record<string, number | null>;
  coverage: Record<string, string>; unmodeled: string[]; changes: Record<string, Change | undefined>;
}
type ExistingSimulation = typeof simulations.runs[number]["simulation"];
type Simulation = Omit<ExistingSimulation, "deployment" | "approval"> & {
  approval: ExistingSimulation["approval"] | null;
  deployment: ExistingSimulation["deployment"] | null;
  success?: { response?: unknown; installedCommand?: CommandToken[]; timeline: string[]; rollout: string; checks: { name: string; ok: boolean; detail: string }[] };
};
export interface Run {
  caseLabel?: string;
  precision?: Record<string, { value: string; chosen_by: string; user_said: boolean }>;
  simulation?: Simulation;
  id: string; runId: string; manifestHash: string; artifactHashes: Record<string, string>;
  request: { agent_argv?: string[]; raw_request: string; model: string; intent: string; intended_features: string[];
    deploy: boolean; release_name: string; context: number; max_sequences: number; requested_dtype: string; image: string; feature_request?: string };
  verified: Record<string, { value: unknown; user_said: boolean; verified_by: string | null; chosen_by: string | null } | undefined>;
  model: { revision: string; facts: { architecture: string; quant_method: string | null }; bundleHash: string;
    schema: { engine_version: string; image_digest: string; schema_file_sha256: string }; chartHash: string };
  resource: { node: string; gpu: string; gpu_count: number; compute_capability: string;
    total_gib_per_gpu: number; available_gib_per_gpu: number; available_cpu_cores: number; available_host_memory_gib: number };
  estimates: Estimate[]; plan: Record<string, Scalar>; engineReason: string;
  configuration: { command?: CommandToken[]; zeroEvidence?: NonNullable<AssemblyTrace["recording"]>["zeroEvidence"]; base: ConfigItem[]; expert: ConfigItem[]; summary: string; source: string | null;
    finalPlan: AssemblyTrace["finalPlan"]; combinedArguments: AssemblyTrace["combinedArguments"];
    fragments: OutputFragment[]; commandFragments: OutputFragment[]; evidence: string[]; status: string; cacheLookup: string; cacheDifferences: string[];
    validationRan: boolean; issues: string[]; notes: string[]; merge: Record<string, { before: unknown; after: unknown }> };
  checks: Record<string, boolean>; consistency: Record<string, boolean>; statuses: string[]; status: string; reason: string;
}
interface Documents { runId?: string; attempt?: string; yaml: string; manifest: string }

export const catalogRuns = catalog.runs as Run[];
export const offlineRuns = data.runs as Run[];
export const simulatedRuns = simulations.runs as Run[];
const documents = import.meta.glob<Documents>(
  ["../../data/offlineWalkthrough/documents/qwen25-baseline.json", "../../data/offlineWalkthrough/documents/qwen25-expanded.json", "../../data/offlineWalkthrough/simulation/documents/*.json", "../../data/offlineWalkthrough/simulation/catalog/documents/*.json"],
  { import: "default" },
);
const stageNames = ["Request", "Plan", "Configure", "Approve", "Deploy", "Verify"];
const statusLabels: Record<string, string> = { "Locally verified": "Verified", "Simulated allow": "Approved" };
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
    <dt className="text-xs text-muted">{name}</dt><dd className="mt-1 break-words text-sm [overflow-wrap:anywhere]">{replayNodeText(show(value))}</dd>
  </div>)}</dl>;
}

function changedTokens(run: Run) {
  const owners = new Set(run.configuration.expert.filter(item => item.disposition === "Accepted").map(item => item.id));
  if (run.verified.runtime_dtype?.user_said) owners.add("--dtype");
  return run.configuration.combinedArguments.filter(arg => owners.has(arg.item)).map(arg => arg.value);
}

function Precision({ run }: { run: Run }) {
  if (!run.verified.runtime_dtype?.user_said || !run.precision) return null;
  const basic = catalogRuns.find(r => r.caseLabel === "Basic" && r.request.model === run.request.model);
  return <div className="mt-3 text-sm">
    <p>Runtime dtype · <code>{basic?.plan.runtime_dtype}</code> (Basic) → <mark>{run.plan.runtime_dtype}</mark> (user request)</p>
    <p>KV cache dtype · <code>{run.precision.kv_cache_dtype.value}</code> · {run.precision.kv_cache_dtype.chosen_by}</p>
  </div>;
}
function LegacyPlan({ run }: { run: Run }) {
  const { resource, estimates, plan } = run;
  return <div className="space-y-4">
    <div className="grid gap-3 lg:grid-cols-2"><section className={panel}><h3 className="font-semibold">Available resources</h3>
      <Facts rows={[["Node", resource.node], ["GPUs", resource.gpu_count + " × " + resource.gpu],
        ["Compute capability", resource.compute_capability], ["Budget per GPU", resource.available_gib_per_gpu + " of " + resource.total_gib_per_gpu + " GiB"],
        ["Available vCPUs", resource.available_cpu_cores], ["Available host memory", resource.available_host_memory_gib + " GiB"]]} />
    </section><section className={panel}><h3 className="font-semibold">Selected placement</h3>
      <p className="mt-2 text-sm">{run.engineReason}</p><Facts rows={[["Node", plan.node], ["Engine", plan.engine_version],
        ["Tensor parallelism", plan.tensor_parallel], ["Pipeline parallelism", plan.pipeline_parallel],
        ["Effective batch tokens", plan.effective_max_num_batched_tokens], ["Runtime dtype", plan.runtime_dtype]]} /><Precision run={run} /></section></div>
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

function Configure({ run, reducedMotion, suppliedDocs, playback }: {
  run: Run; reducedMotion: boolean; suppliedDocs?: Documents; playback?: AssemblyPlayback;
}) {
  const c = run.configuration;
  const [docs, setDocs] = useState<Documents>();
  const [failed, setFailed] = useState(false);
  const hasValues = Boolean(run.artifactHashes["artifacts/values.yaml"]);
  useEffect(() => {
    setDocs(undefined);
    setFailed(false);
    if (suppliedDocs) { setDocs(suppliedDocs); return; }
    if (!hasValues) return;
    let current = true;
    const folder = run.caseLabel ? "simulation/catalog/documents/" : run.simulation ? "simulation/documents/" : "documents/";
    const load = documents["../../data/offlineWalkthrough/" + folder + run.id + ".json"];
    if (load) load().then(result => {
      if (!current) return;
      if ((run.caseLabel || run.simulation?.success) && (result.runId !== run.runId || result.attempt !== run.simulation?.attempt)) {
        setFailed(true);
        return;
      }
      setDocs(result);
    }).catch(() => { if (current) setFailed(true); });
    else setFailed(true);
    return () => { current = false; };
  }, [hasValues, run.caseLabel, run.id, run.runId, run.simulation, suppliedDocs]);
  const pauseAssembly = playback?.pause;
  const assemblyPlaying = playback?.playing;
  useEffect(() => {
    if (failed && assemblyPlaying) pauseAssembly?.();
  }, [failed, assemblyPlaying, pauseAssembly]);
  const trace = useMemo<AssemblyTrace>(() => ({
    id: run.id, context: run.request.context, evidence: "Recorded configuration · " + run.model.schema.engine_version,
    outcome: hasValues ? "Generated" : "CONFIG_NEEDS_REVIEW",
    base: c.base.map(item => item.id === "node"
      ? { ...item, value: replayNodeText(item.value), representation: replayNodeText(item.representation) } : item),
    expert: c.expert, fragments: c.fragments.map(part => part.item === "node" && typeof part.value === "string"
      ? { ...part, value: replayNodeText(part.value) } : part),
    combinedArguments: c.combinedArguments,
    finalPlan: c.finalPlan && { ...c.finalPlan, node: replayNodeText(c.finalPlan.node) },
    yaml: docs?.yaml ?? null, recording: { source: c.source,
      zeroEvidence: c.zeroEvidence, command: c.command, highlights: changedTokens(run),
      summary: c.zeroEvidence ? "No extra flags required" : c.status === "needs-review" || c.expert.some(item => item.disposition === "Accepted") ? c.summary : c.validationRan ? "No additions needed." : "Proposal not generated.",
      manifest: docs?.manifest ?? null, commandFragments: c.commandFragments,
      refits: run.estimates.slice(1).map((e, i) => ({ reason: e.reason, changes: [
        "Modeled total (bytes) · " + run.estimates[i].memory.modeled_total_bytes + " → " + e.memory.modeled_total_bytes,
        "Weights (bytes) · " + (run.estimates[i].memory.weight_bytes ?? "Unknown") + " → " + (e.memory.weight_bytes ?? "Unknown"),
        ...Object.entries(e.changes)
        .filter(([key]) => !key.startsWith("source_refs."))
        .flatMap(([key, delta]) => delta ? [key + " · " + (delta.previously_present ? show(delta.before) : "Absent") + " → " + show(delta.after)] : [])] })) },
  }), [run, c, docs, hasValues]);
  if (hasValues && !docs) return <p role="status">{failed ? "The recorded document could not be opened." : "Opening recorded documents…"}</p>;
  const feature = run.request.intended_features.length > 0
    ? run.request.feature_request ?? run.request.intended_features.join(", ") : undefined;
  return <div>{!playback && feature && <p className="mb-3 text-sm"><strong>Requested feature</strong> · {feature}</p>}
    {!playback && <Precision run={run} />}
    {run.status === "CONFIG_NEEDS_REVIEW" && <p className="my-3 rounded bg-warn-soft p-3 text-sm"><strong>Configure needs review.</strong> {run.reason}</p>}
    <ConfigureExplorer reducedMotion={reducedMotion} trace={trace} playback={playback} requestedFeature={playback ? feature : undefined} />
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
    {Object.keys(run.checks).length > 0 && <details className={panel + " mt-3"}><summary className="cursor-pointer text-sm font-medium">Manifest checks</summary>
      <Facts rows={Object.entries({ ...run.checks, ...run.consistency }).map(([k, ok]) => [k, ok ? "Passed" : "Failed"])} /></details>}
  </div>;
}

function RecordedRequest({ run, reducedMotion }: { run: Run; reducedMotion: boolean }) {
  return <Request record={fromExportedRun(run)} reducedMotion={reducedMotion} />;
}

function ApplyStage({ run, stage }: { run: Run; stage: number }) {
  const simulation = run.simulation!;
  const { approval, deployment } = simulation;
  if (stage === 3 && approval) return <section className={panel}>
    <h3 className="font-semibold">Approval decision</h3>
    <Facts rows={[["Decision", approval.decision],
      ["Release", approval.release_name], ["Namespace", approval.namespace], ["Context", approval.kube_context],
      ["Node", approval.node], ["Chart", approval.chart_path], ["Values file", approval.per_model_values_path],
      ["Selected download files", approval.fileCount], ["Download limit (GiB)", approval.download_cap_gib],
      ["Prepared payload SHA-256", approval.payloadSha256], ["Values SHA-256", approval.values_yaml_sha256],
      ["Chart SHA-256", approval.chart_dir_sha256],
      ["Downstream comparison", simulation.success?.timeline[0] ?? deployment?.reason ?? "Not reached"]]} />
    {run.configuration.command && <ContainerCommand title="Approved container command" tokens={run.configuration.command} highlight={changedTokens(run)} />}
  </section>;
  const evidence = deployEvidence[run.runId];
  if (evidence && simulation.success) {
    if (stage === 4 && approval) return <DeployPanel run={run} approval={approval} success={simulation.success}
      evidence={evidence} highlights={changedTokens(run)} />;
    if (stage === 5) return <VerifyPanel run={run} success={simulation.success} evidence={evidence} />;
  }
  if (simulation.success && stage === 4) return <section className={panel}>
    <h3 className="font-semibold">Deployment checks</h3>
    <ol className="mt-3 flex flex-wrap gap-4">{simulation.success.timeline.map(step =>
      <li key={step}><span className="text-green-700" aria-label="Passed">✓</span> {step}</li>)}</ol>
    {simulation.success.installedCommand && <ContainerCommand title="Installed container command" tokens={simulation.success.installedCommand} highlight={changedTokens(run)} />}
    <p className="mt-3 whitespace-pre-line text-sm text-muted">{simulation.success.rollout}</p>
  </section>;
  if (simulation.success && stage === 5) {
    const names: Record<string, string> = { health: "Health", models: "Model ID", chat_completion: "Chat response" };
    return <div className="grid gap-3 sm:grid-cols-3">{simulation.success.checks.map(check =>
      <section className={panel} key={check.name}><h3 className="font-medium">{names[check.name] ?? check.name}</h3>
        <p className="my-2 text-sm">{check.ok ? "✓ Passed" : "Failed"}</p><p className="text-sm text-muted">{check.detail}</p>
        {check.name === "chat_completion" && run.request.feature_request && <p className="mt-2 text-sm">{run.request.feature_request}</p>}
        {check.name === "chat_completion" && simulation.success?.response != null && <details className="mt-2 text-sm">
          <summary>Response detail</summary><pre className="mt-1 whitespace-pre-wrap break-all">{JSON.stringify(simulation.success.response, null, 2)}</pre>
        </details>}
      </section>)}</div>;
  }
  if (stage === 4 && deployment) return <section className={panel}>
    <h3 className="font-semibold">Deployment input check</h3>
    <p className="mt-2 text-sm">{deployment.reason}</p>
    <Facts rows={[["Operation entered", "tools.sandbox." + deployment.operation],
      ["Release", approval?.release_name], ["Only in approved callback input", deployment.executed_only.join(", ") || "None"],
      ["Only in recomputed payload", deployment.expected_only.join(", ") || "None"],
      ["Changed shared fields", deployment.changed.join(", ") || "None"],
      ["Chart and values fingerprints", deployment.matchingFingerprints ? "Match" : "Differ"],
      ["Deployment commands", deployment.externalRequests.length], ["Command responses", deployment.externalResponses.length]]} />
  </section>;
  return null;
}

export function OfflineWalkthrough({ run, selector, documents }: { run: Run; selector: ReactNode; documents?: Documents }) {
  const [stage, setStage] = useState(0);
  const [playback, setPlayback] = useState<"stopped" | "assembly" | "walkthrough">("stopped");
  const [reducedMotion, setReducedMotion] = useState(false);
  const [decision, setDecision] = useState<ReplayDecision | null>(null);
  const approval = run.caseLabel ? run.simulation?.approval : null;
  const needsApproval = Boolean(approval) && decision !== "Approved";
  const atGate = stage === 3 && needsApproval;
  const blocked = run.statuses.indexOf("Blocked");
  const end = blocked >= 0 ? blocked : stageNames.length - 1;
  const playing = playback !== "stopped";
  const configurePlayback = stage === 2 && Boolean(run.caseLabel) && run.statuses[stage] !== "Not reached";
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return;
    const update = () => setReducedMotion(mq.matches);
    update(); mq.addEventListener?.("change", update);
    return () => mq.removeEventListener?.("change", update);
  }, []);
  useEffect(() => {
    if (playback !== "walkthrough" || configurePlayback) return;
    if (atGate || stage >= end) { setPlayback("stopped"); return; }
    const timer = window.setTimeout(() => setStage(s => s + 1), reducedMotion ? 0 : 1100);
    return () => window.clearTimeout(timer);
  }, [playback, configurePlayback, stage, end, reducedMotion, atGate]);
  const select = (i: number) => {
    if (i === stage && configurePlayback) return;
    setPlayback(i === 2 && run.caseLabel && run.statuses[i] !== "Not reached" ? "assembly" : "stopped");
    setStage(i > 3 && needsApproval ? 3 : i);
  };
  const pause = useCallback(() => setPlayback("stopped"), []);
  const playAssembly = useCallback(() => setPlayback("assembly"), []);
  const finishAssembly = useCallback(() => {
    if (playback === "walkthrough" && stage < end) setStage(stage + 1);
    else pause();
  }, [playback, stage, end, pause]);
  const statuses = run.statuses.map(value => statusLabels[value] ?? value);
  if (approval) statuses[3] = decision ?? "Awaiting approval";
  const recordedChecks = run.simulation?.success?.checks;
  if (deployEvidence[run.runId] && statuses[5] === "Ready" &&
      !["health", "models", "chat_completion"].every(name => recordedChecks?.some(check => check.name === name && check.ok))) {
    statuses[5] = "Verification incomplete";
  }
  const status = statuses[stage];
  function restart(play: boolean) {
    setDecision(null);
    setStage(0);
    setPlayback(play ? "walkthrough" : "stopped");
  }
  function decide(answer: ReplayDecision) {
    setDecision(answer);
    if (answer === "Approved") {
      setStage(4);
      setPlayback("walkthrough");
    } else {
      pause();
    }
  }
  return <div>
    {run.configuration.source === "test_fixture" && <p className="mb-2 font-medium">Success layout test fixture</p>}
    <WalkthroughHeader facts={runFacts(run)} selector={selector} command={deploymentCommand(fromExportedRun(run))}
      onReplay={() => restart(true)} />
    <section className="mt-8"><div className="flex flex-wrap items-end justify-between gap-2"><h2 className="text-xl font-semibold">{run.request.deploy ? "Deployment stages" : "Planning stages"}</h2>
      <span className="text-xs text-muted" aria-live="polite">Playback {playing ? "playing" : "stopped"}</span></div>
      <StageNavigation stages={stageNames.map((label, i) => ({ id: label, label, status: statuses[i],
        style: (i === stage ? "ring-2 ring-accent " : "") + (run.statuses[i] === "Blocked" ? "border-warn bg-warn-soft text-warn" : "border-line bg-panel") }))}
        selected={stage} onSelect={select} />
      <div className="mt-4 flex flex-wrap gap-2" aria-label="Playback controls">
        <button type="button" className={btn} disabled={!playing} onClick={pause}>Pause</button>
        <button type="button" className={btn} disabled={atGate || playback === "walkthrough" || stage >= end} onClick={() => setPlayback("walkthrough")}>Resume</button>
        <button type="button" className={btn} disabled={!stage} onClick={() => select(stage - 1)}>Previous stage</button>
        <button type="button" className={btn} disabled={atGate || stage === 5} onClick={() => select(stage + 1)}>Next stage</button>
        <button type="button" className={btn} onClick={() => restart(false)}>Restart</button>
      </div>
    </section>
    <section className="mt-6 min-w-0 rounded-xl border border-line bg-canvas p-4 sm:p-5" aria-labelledby="offline-stage">
      <header className="mb-4 flex items-center justify-between gap-3"><h2 id="offline-stage" className="text-xl font-semibold">{stageNames[stage]}</h2>
        {stage >= 4 && deployEvidence[run.runId] && <small className="ml-auto text-muted">Offline replay</small>}
        <span className="rounded border border-line bg-panel px-2 py-1 text-xs">{status}</span></header>
      {status === "Not reached" ? <p className={panel}>Not reached. The run stopped at {stageNames[blocked]}.</p> :
        stage === 0 ? <RecordedRequest run={run} reducedMotion={reducedMotion} /> : stage === 1 ? (run.caseLabel ? <Plan key={run.runId} run={run} /> : <LegacyPlan run={run} />) :
        stage === 2 ? <Configure run={run} reducedMotion={reducedMotion} suppliedDocs={documents}
          playback={configurePlayback ? { playing, advance: playback === "walkthrough", play: playAssembly, pause, finish: finishAssembly } : undefined} /> :
        stage === 3 && approval ? <ApprovalReview run={run} approval={approval} decision={decision} onDecide={decide} /> :
        run.simulation ? <ApplyStage run={run} stage={stage} /> :
        <p className={panel}>{["Deployment approval", "Deployment", "Runtime verification"][stage - 3]} · {status}.</p>}
    </section>
    <details className={panel + " mt-4"}><summary className="cursor-pointer text-sm font-medium">Recording and artifact fingerprints</summary>
      <Facts rows={[["Run ID", run.runId], ...(run.simulation ? [["Parent planning run", run.simulation.parentRun],
        ["Material archive SHA-256", run.simulation.materials]] as [string, string][] : []), ...(run.simulation?.approval ? [["Approval source", run.simulation.approval.source]] as [string, string][] : []),
        ...(approval ? [["Prepared payload SHA-256", approval.payloadSha256], ["Approved values SHA-256", approval.values_yaml_sha256],
          ["Approved chart SHA-256", approval.chart_dir_sha256]] as [string, string][] : []),
        ["Run manifest SHA-256", run.manifestHash], ["Model bundle SHA-256", run.model.bundleHash],
        ["Schema SHA-256", run.model.schema.schema_file_sha256], ["Chart SHA-256", run.model.chartHash], ...Object.entries(run.artifactHashes)]} />
    </details>
  </div>;
}

export function runFacts(run: Run): WalkthroughFacts {
  const engine = run.plan.engine ?? run.verified.engine?.value;
  return {
    model: run.request.model,
    gpu: run.resource.gpu || null,
    engine: typeof engine === "string" ? engine : null,
    context: run.request.context,
    maxSequences: run.request.max_sequences,
    mode: run.request.deploy ? "Apply" : "Plan",
  };
}
