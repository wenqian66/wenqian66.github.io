import { OfflineWalkthrough, offlineRuns, simulatedRuns } from "./deployment/OfflineWalkthrough";
import { StageNavigation } from "./deployment/StageNavigation";
import { ConfigureExplorer } from "./deployment/ConfigureExplorer";
import { useEffect, useId, useMemo, useRef, useState } from "react";
import {
  deployEvents,
  launchArguments,
  provenanceLegend,
  recordedScenario,
  verifiedFields,
  type Provenance,
  type RecordedScenario,
  type PlaybackState,
  type StageState,
} from "../data/recordedDeployment";

const stateStyle: Record<StageState, string> = {
  Pending: "border-line bg-panel text-muted",
  Active: "border-accent bg-accent-soft text-ink",
  Passed: "border-good bg-good-soft text-good",
  Skipped: "border-line bg-canvas text-muted",
  Blocked: "border-warn bg-warn-soft text-warn",
  Failed: "border-bad bg-bad-soft text-bad",
  Unavailable: "border-line bg-canvas text-muted",
};

function Badge({ label }: { label: Provenance | string }) {
  const symbol = provenanceLegend.find((item) => item.label === label)?.symbol ?? "•";
  return <span className="inline-flex items-center gap-1 rounded-full border border-line bg-panel px-2 py-1 text-xs text-muted"><span aria-hidden="true" className="font-semibold text-ink">{symbol}</span>{label}</span>;
}

function Unavailable({ children = "Not present in this recording" }: { children?: React.ReactNode }) {
  return <div role="note" className="rounded-lg border border-dashed border-line bg-canvas p-3 text-sm text-muted"><span className="font-medium text-ink">Unavailable.</span> {children}</div>;
}

function KeyValue({ label, value, note }: { label: string; value: string; note?: string }) {
  return <div className="min-w-0 border-b border-line py-2 last:border-0"><dt className="text-xs font-medium uppercase tracking-wide text-muted">{label}</dt><dd className="mt-0.5 break-words text-sm font-medium">{value}</dd>{note && <p className="mt-0.5 text-xs text-muted">{note}</p>}</div>;
}

function RequestStage() {
  return <div className="space-y-5">
    <div className="rounded-lg border border-accent bg-accent-soft p-4">
      <p className="text-xs font-medium uppercase tracking-wide text-muted">Natural-language request</p>
      <p className="mt-2 font-medium">{recordedScenario.request}</p>
      <div className="mt-3"><Badge label="User supplied" /></div>
    </div>
    <div aria-label="Request verification flow" className="grid items-stretch gap-2 md:grid-cols-[1fr_auto_1fr_auto_1fr_auto_1fr]">
      {[{ title: "Natural-language request", badge: "User supplied" }, { title: "LLM draft", badge: "LLM draft" }, { title: "Deterministic verifier", badge: "Deterministically verified" }, { title: "Verified request", badge: "Deterministically verified" }].map((item, index) => <div key={item.title} className="contents">
        <div className="rounded-lg border border-line bg-panel p-3"><p className="text-sm font-medium">{item.title}</p><div className="mt-2"><Badge label={item.badge} /></div>{index === 1 && <p className="mt-2 text-xs text-muted">Draft only. It is not authoritative.</p>}{index === 2 && <p className="mt-2 text-xs text-muted">Validates fields and pins model identity.</p>}</div>
        {index < 3 && <div aria-hidden="true" className="hidden self-center text-muted md:block">→</div>}
      </div>)}</div>
    <div className="overflow-hidden rounded-lg border border-line bg-panel">
      <div className="border-b border-line px-4 py-3"><h3 className="font-medium">Verified fields</h3></div>
      <div className="divide-y divide-line">{verifiedFields.map((field) => <div key={field.label} className="grid gap-2 p-4 md:grid-cols-[10rem_1fr_13rem] md:items-center"><div><p className="text-xs text-muted">{field.label}</p><p className="break-words text-sm font-medium">{field.value}</p></div><div><Badge label={field.provenance} /><p className="mt-1 text-xs text-muted">{field.resolution}</p></div><p className="text-xs text-muted">Source: {field.source}</p></div>)}</div>
    </div>
    <div>
      <h3 className="font-medium">CLI flags and consumers</h3>
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        {[
          ["apply", "Enables deployment and runtime verification after approval"],
          ["--kube-context", "Fleet discovery and deployment context"],
          ["--release-name", "Configuration generation and deployment identity"],
          ["--image", "Image identity, schema, memory rules, configuration, and deployment"],
        ].map(([flag, route]) => <div key={flag} className="rounded-lg border border-line bg-panel p-3"><code className="text-sm font-semibold">{flag}</code><p className="mt-1 text-xs text-muted">routes to {route}</p><div className="mt-2"><Badge label="CLI flag" /></div></div>)}
      </div>
    </div>
  </div>;
}

function PlanStage() {
  const evidence = [
    { title: "Model identity", badge: "Hugging Face evidence", rows: [["Requested model", "Qwen/Qwen2.5-7B-Instruct"], ["Pinned revision", "a09a35458c702b33eeacc393d103063234e8bc28"], ["Architecture", "Qwen2ForCausalLM"], ["Model dtype", "bfloat16"], ["Quantization", "None"], ["Configuration source", "Pinned Hugging Face config fixture"]] },
    { title: "Runtime identity", badge: "Image schema", rows: [["Engine", "vLLM"], ["Image", "vllm/vllm-openai:v0.29.0"], ["Digest", "sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1"], ["Engine version", "v0.29.0 observed at startup"], ["Schema identity", "Digest-keyed vLLM schema"], ["Resolved dtype", "bfloat16"], ["Fit defaults", "block 16, batch tokens 2,048"]] },
    { title: "Fleet evidence", badge: "Fleet evidence", rows: [["Kubernetes context", "dsrs-naboo"], ["Requested node", "dsrs-naboo-worker-a100-01"], ["GPU model", "Not present in this recording"], ["Available capacity", "Not present in this recording"], ["Freshness", "No fleet snapshot retained"], ["Target verified", "Not present in this recording"]] },
  ];
  const memory = [["Weights", "14.185 GiB"], ["KV cache", "3.5 GiB"], ["Activation peak", "Unknown"], ["CUDA graph", "Unknown"], ["Engine cost", "Unknown"]];
  return <div className="space-y-5">
    <div className="grid gap-3 lg:grid-cols-3">{evidence.map((group) => <section key={group.title} className="min-w-0 rounded-lg border border-line bg-panel p-4"><div className="flex flex-wrap items-center justify-between gap-2"><h3 className="font-medium">{group.title}</h3><Badge label={group.badge} /></div><dl className="mt-3">{group.rows.map(([label, value]) => <KeyValue key={label} label={label} value={value} />)}</dl></section>)}</div>
    <section className="rounded-lg border border-line bg-panel p-4">
      <h3 className="font-medium">Planning result</h3>
      <div className="mt-3 grid gap-x-6 sm:grid-cols-2 lg:grid-cols-4">
        <KeyValue label="Effective configuration" value="Context 4,096, sequences 16, BF16" />
        <KeyValue label="Candidate compatibility" value="Runtime startup observed" note="Planning decision record not retained" />
        <KeyValue label="Fit status" value="Not present in this recording" />
        <KeyValue label="Known modeled memory" value="Not present in this recording" />
        <KeyValue label="Available memory" value="Not present in this recording" />
        <KeyValue label="Remaining headroom" value="Not present in this recording" />
        <KeyValue label="Unknown items" value="Activation, CUDA graph, engine cost, fleet headroom" />
        <KeyValue label="Placement" value="Requested node only; verification not retained" />
      </div>
      <div className="mt-3 rounded-lg border border-accent bg-accent-soft p-3 text-sm font-medium">vLLM selected from explicit user choice</div>
      <p className="mt-2 text-xs text-muted">No benchmark result is claimed. The current code bypasses benchmarking for an explicit engine choice, but this recording does not retain the branch trace.</p>
    </section>
    <section className="rounded-lg border border-line bg-panel p-4">
      <div className="flex flex-wrap items-center justify-between gap-3"><div><h3 className="font-medium">Compact memory summary</h3><p className="text-xs text-muted">Recorded prediction values only. Unknown components remain unknown.</p></div><a className="text-sm font-medium text-accent hover:underline" href="/tools/fit-calculator/">Open full calculation</a></div>
      <div className="mt-3 grid gap-2 sm:grid-cols-5">{memory.map(([label, value]) => <div key={label} className="rounded border border-line bg-canvas p-3"><p className="text-xs text-muted">{label}</p><p className="mt-1 text-sm font-medium">{value}</p></div>)}</div>
      <div className="mt-3"><Unavailable>Fit status, free VRAM, modeled total, and headroom were not retained for this run.</Unavailable></div>
    </section>
  </div>;
}

const configureViews = ["Explore configuration", "Recorded arguments"] as const;
type ConfigureView = typeof configureViews[number];

function ConfigurationTabs<T extends string>({ tabs, value, onChange, label, children }: {
  tabs: readonly T[]; value: T; onChange: (tab: T) => void; label: string; children: React.ReactNode;
}) {
  const id = useId();
  const active = tabs.indexOf(value);
  return <div>
    <div role="tablist" aria-label={label} className="flex flex-wrap gap-2">
      {tabs.map((tab, index) => <button key={tab} type="button" role="tab" id={id + "-tab-" + index}
        aria-controls={id + "-panel-" + index} aria-selected={value === tab} tabIndex={value === tab ? 0 : -1}
        className={`rounded px-3 py-2 text-sm ${value === tab ? "bg-ink text-canvas" : "bg-panel text-muted hover:text-ink"}`}
        onClick={() => onChange(tab)} onKeyDown={event => {
          const indexForKey: Record<string, number> = { ArrowRight: (index + 1) % tabs.length,
            ArrowLeft: (index + tabs.length - 1) % tabs.length, Home: 0, End: tabs.length - 1 };
          const next = indexForKey[event.key];
          if (next === undefined) return;
          event.preventDefault();
          onChange(tabs[next]);
          document.getElementById(id + "-tab-" + next)?.focus();
        }}>{tab}</button>)}
    </div>
    {tabs.map((tab, index) => <div role="tabpanel" key={tab} hidden={index !== active}
      id={id + "-panel-" + index} aria-labelledby={id + "-tab-" + index} className="mt-4">
      {index === active && children}
    </div>)}
  </div>;
}

function ConfigureStage({ view, onChange, reducedMotion }: {
  view: ConfigureView; onChange: (view: ConfigureView) => void; reducedMotion: boolean;
}) {
  return <ConfigurationTabs tabs={configureViews} value={view} onChange={onChange} label="Configure view">
    {view === "Explore configuration" ? <ConfigureExplorer reducedMotion={reducedMotion} /> : <RecordedArguments />}
  </ConfigurationTabs>;
}

function RecordedArguments() {
  const [selected, setSelected] = useState(0);
  const [tab, setTab] = useState("Launch arguments");
  const arg = launchArguments[selected];
  const tabs = ["Launch arguments", "DeployPlan summary", "Generated values", "Rendered manifest summary", "Verification checks"];
  const groups = ["User supplied", "Base engine arguments", "Plan derived", "Expert proposed", "Defaults from the pinned image schema"];
  return <div className="space-y-5">
    <div className="grid gap-4 lg:grid-cols-[1.25fr_.75fr]">
      <section className="rounded-lg border border-line bg-panel p-4"><h3 className="font-medium">Argument provenance</h3><p className="mt-1 text-xs text-muted">Select an observed launch argument.</p><div className="mt-3 space-y-3">{groups.map((group) => { const items = launchArguments.map((item, index) => ({ item, index })).filter(({ item }) => item.group === group); return <div key={group}><p className="text-xs font-medium uppercase tracking-wide text-muted">{group}</p>{items.length ? <div className="mt-1 flex flex-wrap gap-2">{items.map(({ item, index }) => <button key={item.flag} type="button" aria-pressed={selected === index} onClick={() => setSelected(index)} className={`rounded-lg border px-3 py-2 text-left text-sm ${selected === index ? "border-accent bg-accent-soft" : "border-line bg-panel hover:border-accent"}`}><code>{item.flag}</code><span className="ml-2 text-xs text-muted">{item.provenance}</span></button>)}</div> : <p className="mt-1 text-xs text-muted">Not present in this recording.</p>}</div>; })}</div><p className="mt-4 break-all rounded bg-ink p-3 font-mono text-xs text-canvas">vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len=4096 --max-num-seqs=16 --dtype=bfloat16 --revision=a09a35458c702b33eeacc393d103063234e8bc28 --kv-cache-memory-bytes=3758096384</p></section>
      <aside aria-live="polite" className="rounded-lg border border-line bg-canvas p-4"><p className="text-xs text-muted">Selected argument</p><p className="mt-1 break-all font-mono text-sm font-semibold">{arg.flag}={arg.value}</p><dl className="mt-3"><KeyValue label="Provenance" value={arg.provenance} /><KeyValue label="Validation" value={arg.validation} /><KeyValue label="Evidence" value={arg.source} /><KeyValue label="Can change resources" value={arg.resourceChanging ? "Yes" : "No"} /></dl></aside>
    </div>
    <div className="rounded-lg border border-line bg-panel p-4"><h3 className="font-medium">Assembly sequence</h3><div className="mt-3 flex flex-wrap items-center gap-2 text-sm">{["Launch arguments", "capacity recheck", "DeployPlan", "values.yaml", "rendered manifest", "manifest checks"].map((item, index) => <span key={item} className="contents"><span className="rounded border border-line bg-canvas px-2 py-1">{item}</span>{index < 5 && <span aria-hidden="true" className="text-muted">→</span>}</span>)}</div><p className="mt-3 text-xs text-muted">No expert-proposed addition is present in the observed runtime arguments. The resolver output for this specific run was not retained, so no stronger claim is made. Capacity recheck status is also unavailable.</p></div>
    <section className="rounded-lg border border-line bg-panel p-4"><ConfigurationTabs tabs={tabs} value={tab} onChange={setTab} label="Configuration artifacts">{tab === "Launch arguments" ? <div><p className="text-sm font-medium">Observed in the startup log</p><p className="mt-1 text-sm text-muted">The runtime identity and arguments above are preserved without credentials, internal addresses, or process identifiers.</p></div> : <Unavailable>{tab} was not retained for this recording.</Unavailable>}</ConfigurationTabs></section>
  </div>;
}

function ApproveStage({ scenario, onContinue }: { scenario: RecordedScenario; onContinue: () => void }) {
  const denied = scenario.approval.result === "denied";
  return <div className="grid gap-4 lg:grid-cols-[1fr_.8fr]">
    <section className="rounded-lg border border-line bg-panel p-4"><div className="flex flex-wrap items-center justify-between gap-2"><h3 className="font-medium">Deployment approval gate</h3><span className={`rounded-full border px-2 py-1 text-xs ${denied ? stateStyle.Failed : stateStyle.Unavailable}`}>{denied ? "Denied" : "Result unavailable"}</span></div><p className="mt-2 text-sm text-muted">Current code requires a <code>deploy_model</code> permission decision after configuration verification. The exact prompt payload and decision event were not retained with this recording.</p><div className="mt-4"><Unavailable>Approval payload, fit summary, configuration verification result, and created-resource list are missing.</Unavailable></div><dl className="mt-3 grid gap-x-6 sm:grid-cols-2"><KeyValue label="Model" value="Qwen/Qwen2.5-7B-Instruct @ a09a3545…" /><KeyValue label="Target" value="dsrs-naboo-worker-a100-01 (requested)" /><KeyValue label="Engine image" value="vLLM 0.29.0 @ c2914767…" /><KeyValue label="Release" value="wenqian-qwen25-7b-gpu" /><KeyValue label="Fit status" value="Not present in this recording" /><KeyValue label="Approval result" value={denied ? "Denied" : "Not present in this recording"} /></dl></section>
    <aside className="rounded-lg border border-warn bg-warn-soft p-4"><p className="font-medium">Human boundary</p><p className="mt-2 text-sm text-muted">Playback stops here. Continuing reveals only the later startup evidence already stored in the repository.</p>{!denied && <button type="button" onClick={onContinue} className="mt-4 w-full rounded bg-accent px-4 py-2.5 text-sm font-medium text-white hover:opacity-90">Continue recorded approval</button>}<p className="mt-2 text-xs font-medium text-warn">Playback only. No live cluster action.</p>{denied && <p className="mt-4 text-sm font-medium text-bad">This fixture terminates at denial and cannot continue to Deploy.</p>}</aside>
  </div>;
}

function DeployStage({ revealAll }: { revealAll: boolean }) {
  return <div className="space-y-4"><div><h3 className="font-medium">Recorded runtime timeline</h3><p className="mt-1 text-sm text-muted">Only startup-log events are shown. Helm installation, scheduling, and approval acceptance are not inferred.</p></div><ol className="relative space-y-3 border-l border-line pl-5">{deployEvents.map((event, index) => <li key={`${event.time}-${event.label}`} className={revealAll || index < 2 ? "" : "opacity-40"}><span className="absolute -left-1.5 mt-1.5 h-3 w-3 rounded-full border-2 border-panel bg-accent" aria-hidden="true" /><details className="rounded-lg border border-line bg-panel p-3"><summary className="cursor-pointer list-none"><div className="flex flex-wrap items-start justify-between gap-2"><div><p className="text-xs text-muted">{event.time} · {event.resource}</p><p className="text-sm font-medium">{event.label}</p></div><Badge label="Runtime observed" /></div></summary><p className="mt-3 border-t border-line pt-3 text-sm text-muted">{event.evidence}</p></details></li>)}</ol><Unavailable>Install or update command result, pod scheduling event, and rollout status were not retained. Runtime startup is observed, but the deployment stage cannot be marked passed from this artifact alone.</Unavailable></div>;
}

function VerifyStage() {
  const checks = [["Health", "The deployed endpoint returned its health response"], ["Model ID", "The served model identity matched the expected model"], ["Response", "A bounded inference request returned a valid response"]];
  return <div className="space-y-5"><div className="grid gap-3 md:grid-cols-3">{checks.map(([name, meaning]) => <section key={name} className="rounded-lg border border-line bg-panel p-4"><div className="flex items-center justify-between gap-2"><h3 className="font-medium">{name}</h3><span className={`rounded-full border px-2 py-1 text-xs ${stateStyle.Unavailable}`}>Unavailable</span></div><p className="mt-2 text-sm text-muted">{meaning}</p><dl className="mt-3"><KeyValue label="Expected" value={name === "Model ID" ? "Qwen/Qwen2.5-7B-Instruct" : name === "Health" ? "HTTP 200" : "Valid bounded response"} /><KeyValue label="Observed" value="Not present in run_eval recording" /></dl></section>)}</div><section className="rounded-lg border border-line bg-panel p-4"><h3 className="font-medium">Startup evidence</h3><p className="mt-2 text-sm text-muted">The startup log separately records an HTTP 200 health probe and the expected model in runtime configuration. These are not substituted for the three bounded <code>run_eval</code> checks.</p><div className="mt-3 grid gap-3 sm:grid-cols-3"><KeyValue label="Prediction record" value="predictions.jsonl line 25" /><KeyValue label="Prediction comparison" value="Not present" /><KeyValue label="Final terminal state" value="Recording incomplete" /></div></section><div className="rounded-lg border border-line bg-panel p-4"><p className="text-sm font-medium">Where the recording ends</p><p className="mt-1 text-sm text-muted">The recording ends before the final rollout outcome and run_eval output were retained, so the replay does not show a READY result.</p></div></div>;
}

export default function DeploymentWalkthrough({ scenario = recordedScenario }: { scenario?: RecordedScenario }) {
  const [caseId, setCaseId] = useState("historical");
  const picker = useRef<HTMLSelectElement>(null);
  const restoreFocus = useRef(false);
  useEffect(() => {
    if (restoreFocus.current) picker.current?.focus({ preventScroll: true });
    restoreFocus.current = false;
  }, [caseId]);
  const run = simulatedRuns.find(entry => "apply-01/" + entry.id === caseId)
    ?? offlineRuns.find(entry => entry.id === caseId);
  const selector = <label className="inline-grid max-w-full gap-1 text-xs font-medium text-muted">Scenario
    <select className="min-w-0 max-w-full rounded border border-line bg-canvas px-3 py-2 text-sm text-ink"
      ref={picker} value={caseId} onChange={event => { restoreFocus.current = true; setCaseId(event.target.value); }}>
      <option value="historical">Historical Qwen deployment</option>
      <optgroup label="Simulated apply attempts">{simulatedRuns.map(entry =>
        <option value={"apply-01/" + entry.id} key={entry.id}>{entry.id} · apply simulation</option>)}</optgroup>
      <optgroup label="Original offline plans">{offlineRuns.map(entry =>
        <option value={entry.id} key={entry.id}>{entry.id} · original plan</option>)}</optgroup>
    </select>
  </label>;
  return run ? <OfflineWalkthrough key={caseId} run={run} selector={selector} /> :
    <HistoricalWalkthrough scenario={scenario} selector={selector} />;
}

function HistoricalWalkthrough({ scenario, selector }: { scenario: RecordedScenario; selector: React.ReactNode }) {
  const [selected, setSelected] = useState(0);
  const [revealed, setRevealed] = useState(0);
  const [playback, setPlayback] = useState<PlaybackState>("Idle");
  const [reducedMotion, setReducedMotion] = useState(false);
  const [configureView, setConfigureView] = useState<ConfigureView>("Explore configuration");
  const stage = scenario.stages[selected];

  useEffect(() => {
    const media = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!media) return;
    const update = () => setReducedMotion(media.matches);
    update();
    media.addEventListener?.("change", update);
    return () => media.removeEventListener?.("change", update);
  }, []);

  useEffect(() => {
    if (playback !== "Playing") return;
    if (scenario.stages[revealed]?.state === "Failed") {
      setPlayback("Failed");
      return;
    }
    if (revealed === 3) {
      if (scenario.approval.result === "denied") setPlayback("Failed");
      else setPlayback("Waiting for recorded approval");
      setSelected(3);
      return;
    }
    if (revealed >= scenario.stages.length - 1) {
      setSelected(scenario.stages.length - 1);
      setPlayback("Completed");
      return;
    }
    const timer = window.setTimeout(() => {
      const next = revealed + 1;
      if (scenario.stages[next].id === "configure") setConfigureView("Recorded arguments");
      setRevealed(next);
      setSelected(next);
    }, reducedMotion ? 0 : 850);
    return () => window.clearTimeout(timer);
  }, [playback, reducedMotion, revealed, scenario]);

  const displayState = useMemo(() => scenario.stages.map((item, index) => index === selected ? "Active" : index <= revealed ? item.state : "Pending"), [revealed, scenario, selected]);
  const replay = () => { setSelected(0); setRevealed(0); setPlayback("Playing"); };
  const restart = () => { setSelected(0); setRevealed(0); setPlayback("Idle"); };
  const selectStage = (index: number) => { if (selected !== index) setConfigureView("Explore configuration"); setSelected(index); setRevealed((value) => Math.max(value, index)); if (playback === "Playing") setPlayback("Paused"); };
  const continueApproval = () => { if (scenario.approval.result === "denied") return; setRevealed(4); setSelected(4); setPlayback("Playing"); };
  const selectConfigureView = (view: ConfigureView) => {
    if (view === "Explore configuration" && playback === "Playing") setPlayback("Paused");
    setConfigureView(view);
  };
  const resumeRecording = () => {
    setConfigureView("Recorded arguments");
    setPlayback("Playing");
  };
  const exploring = stage.id === "configure" && configureView === "Explore configuration";
  const detail = [<RequestStage />, <PlanStage />, <ConfigureStage view={configureView} onChange={selectConfigureView} reducedMotion={reducedMotion} />, <ApproveStage scenario={scenario} onContinue={continueApproval} />, <DeployStage revealAll={revealed >= 5} />, <VerifyStage />][selected];

  return <div data-playback-state={playback} data-reduced-motion={reducedMotion ? "true" : "false"}>
    <section className="rounded-xl border border-line bg-panel p-5 sm:p-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <p className="text-sm font-medium text-accent">Recorded deployment walkthrough</p>{selector}
      </div>
      <div className="mt-3 grid gap-6 lg:grid-cols-[1.2fr_.8fr]">
        <div><h2 className="text-xl font-semibold">One request, traced to the edge of the recording</h2><p className="mt-2 text-sm text-muted">This replay uses static, sanitized repository evidence. It never contacts the agent, a model service, Kubernetes, Hugging Face, or the Fit Calculator backend.</p><div className="mt-4 flex flex-wrap gap-3"><button type="button" onClick={replay} className="rounded bg-accent px-4 py-2.5 text-sm font-medium text-white hover:opacity-90">Replay deployment</button><a href="/tools/fit-calculator/" className="rounded border border-line px-4 py-2.5 text-sm font-medium hover:border-accent">Open Fit Calculator</a></div></div>
        <dl className="grid grid-cols-2 gap-x-4 rounded-lg border border-line bg-canvas p-4">{[["Model", "Qwen/Qwen2.5-7B-Instruct"], ["Target", "dsrs-naboo-worker-a100-01"], ["Engine", "vLLM"], ["Context", "4,096"], ["Maximum sequences", "16"], ["Cluster", "dsrs-naboo"], ["Release", "wenqian-qwen25-7b-gpu"], ["Mode", "Apply"]].map(([label, value]) => <KeyValue key={label} label={label} value={value} />)}</dl>
      </div>
      <details className="mt-4 rounded-lg border border-line bg-canvas p-4"><summary className="cursor-pointer text-sm font-medium">Reproduce this run</summary><p className="mt-2 text-xs text-muted">Reference only. The page does not execute this command.</p><pre className="mt-3 overflow-x-auto whitespace-pre-wrap break-words rounded bg-ink p-3 text-xs text-canvas"><code>{scenario.command}</code></pre></details>
    </section>

    <section className="mt-8" aria-labelledby="pipeline-title"><div className="flex flex-wrap items-end justify-between gap-3"><div><h2 id="pipeline-title" className="text-xl font-semibold">Recorded apply pipeline</h2><p className="mt-1 text-sm text-muted">Recorded state is independent of playback progress.</p></div><span aria-live="polite" className="rounded-full border border-line bg-panel px-3 py-1.5 text-xs font-medium">Playback: {playback}</span></div>
      <StageNavigation stages={scenario.stages.map((item, index) => ({ ...item, status: displayState[index],
        style: stateStyle[displayState[index]] }))} selected={selected} onSelect={selectStage} />
      <div className="mt-4 flex flex-wrap gap-2 rounded-lg border border-line bg-panel p-3" aria-label="Playback controls"><button className="rounded border border-line px-3 py-2 text-sm disabled:opacity-40" disabled={playback !== "Playing"} onClick={() => setPlayback("Paused")}>Pause</button><button className="rounded border border-line px-3 py-2 text-sm disabled:opacity-40" disabled={playback !== "Paused"} onClick={resumeRecording}>Resume</button><button className="rounded border border-line px-3 py-2 text-sm disabled:opacity-40" disabled={selected === 0} onClick={() => selectStage(selected - 1)}>Previous stage</button><button className="rounded border border-line px-3 py-2 text-sm disabled:opacity-40" disabled={selected === scenario.stages.length - 1 || (selected === 3 && scenario.approval.result === "denied")} onClick={() => selectStage(selected + 1)}>Next stage</button><button className="rounded border border-line px-3 py-2 text-sm" onClick={restart}>Restart</button></div>
      <div className="mt-4 rounded-lg border border-line bg-panel p-4"><p className="text-sm font-medium">Recorded trace coverage</p><p className="mt-1 text-sm text-muted">This replay includes the request, planning, configuration, deployment startup, and an initial health check. The recording ends before final rollout and verification evidence, so the replay does not show a READY result.</p></div>
    </section>

    <section className="mt-6 rounded-xl border border-line bg-canvas p-4 sm:p-5" aria-labelledby="stage-title"><div className="flex flex-wrap items-center justify-between gap-2"><div><p className="text-xs font-medium uppercase tracking-wide text-muted">Selected stage</p><h2 id="stage-title" className="text-xl font-semibold">{stage.label}</h2></div><span className={`rounded-full border px-3 py-1 text-xs font-medium ${exploring ? "border-line bg-panel text-ink" : stateStyle[stage.state]}`}>{exploring ? "Interactive example" : "Recorded: " + stage.state}</span></div><div className="mt-5">{detail}</div></section>

    <details className="mt-6 rounded-lg border border-line bg-panel p-4"><summary className="cursor-pointer font-medium">Provenance legend</summary><div className="mt-3 flex flex-wrap gap-2">{provenanceLegend.map((item) => <Badge key={item.label} label={item.label} />)}</div><p className="mt-3 text-xs text-muted">Letters and text accompany color so provenance remains distinguishable without color.</p></details>
    <details className="mt-4 rounded-lg border border-line bg-panel p-4"><summary className="cursor-pointer font-medium">Scope and limitations</summary><ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-muted"><li>This replay is static and performs no live cluster action.</li><li>The Fit Calculator runs estimator formulas only. Its figures are not GPU measurements.</li><li>The compact memory view uses one recorded vLLM 0.29.0, single-GPU prediction. Unknown components remain unknown.</li><li>No accuracy percentage or performance comparison is claimed.</li><li>The apply trace, approval payload and result, fleet snapshot, generated values, rendered manifest, rollout result, and run_eval output are missing from this recording.</li></ul></details>
  </div>;
}
