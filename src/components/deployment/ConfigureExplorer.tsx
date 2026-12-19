import { useEffect, useReducer } from "react";
import {
  assemblySteps, configurationExamples, exampleLabels, type AssemblyTrace, type ConfigurationExample, type ExampleId,
} from "../../data/configurationExamples";
import { ContainerCommand } from "./ContainerCommand";
import { ConfigurationCanvas } from "./ConfigurationCanvas";
import "./configure.css";

interface AssemblyState {
  example: AssemblyTrace;
  step: number;
  playing: boolean;
  settled: boolean;
  selected: string | null;
}
export interface AssemblyPlayback {
  playing: boolean;
  advance: boolean;
  play: () => void;
  pause: () => void;
  finish: () => void;
}
type Action = { type: "visit"; step: number; auto?: AssemblyTrace; controlled?: boolean }
  | { type: "choose"; example: ConfigurationExample }
  | { type: "play" | "pause" | "restart" } | { type: "select"; id: string };
const initial: AssemblyState = { example: configurationExamples.find(item => item.id === "addition")!, step: 0, playing: false, settled: true, selected: null };
const delay = 2000;

function assemblyReducer(state: AssemblyState, action: Action): AssemblyState {
  const { example } = state;
  const last = example.outcome === "CONFIG_NEEDS_REVIEW" ? 2 : 4;
  switch (action.type) {
    case "visit": {
      if (action.auto && ((!action.controlled && !state.playing) || action.auto !== example || action.step !== state.step + 1)) return state;
      const step = Math.min(action.step, last);
      let selected = state.selected;
      if (step === 1 && !selected) selected = "--max-model-len";
      if (step === 2 || step === 3) selected = example.expert[0]?.id ?? selected;
      return { example, step, playing: Boolean(action.auto && step < last), settled: false, selected };
    }
    case "play": return { ...state, playing: state.step < last };
    case "pause": return { ...state, playing: false, settled: true };
    case "restart": return { ...initial, example };
    case "choose": return { ...initial, example: action.example };
    case "select": return { ...state, selected: action.id };
  }
}

export function ConfigureExplorer({ reducedMotion, trace, playback, requestedFeature }: {
  reducedMotion: boolean; trace?: AssemblyTrace; playback?: AssemblyPlayback; requestedFeature?: string;
}) {
  const [state, dispatch] = useReducer(assemblyReducer, trace, (record) => record
    ? { ...initial, example: record, step: playback ? 0 : record.yaml ? 4 : 2 } : initial);
  const { step, selected, example } = state;
  const playing = playback?.playing ?? state.playing;
  const controlled = Boolean(playback);
  const finish = playback?.finish;
  const advance = playback?.advance;
  const choose = (example: ConfigurationExample) => dispatch({ type: "choose", example });
  const last = example.outcome === "CONFIG_NEEDS_REVIEW" ? 2 : 4;
  const variants = configurationExamples.filter(item => item.id === example.id);
  const item = [...example.base, ...example.expert].find(item => item.id === selected);
  const parts = example.fragments.filter(part => part.item === selected);
  const evidenceStopped = Boolean(example.recording && !example.recording.source && last === 2);
  const steps = assemblySteps.map((name, i) => evidenceStopped && i === 2 ? "Expert evidence" : name);
  const validation = evidenceStopped ? "Evidence unavailable" : example.expert[0]?.disposition ?? "No additions";
  useEffect(() => {
    if (!playing) return;
    if (step === last && !advance) { finish?.(); return; }
    const timer = window.setTimeout(() => {
      if (step === last) finish?.();
      else dispatch({ type: "visit", step: step + 1, auto: example, controlled });
    }, delay);
    return () => window.clearTimeout(timer);
  }, [advance, controlled, example, finish, last, playing, step]);
  const pause = () => {
    playback?.pause();
    dispatch({ type: "pause" });
  };
  const visit = (index: number) => {
    playback?.pause();
    dispatch({ type: "visit", step: index });
  };
  const restart = () => {
    playback?.pause();
    dispatch({ type: "restart" });
  };
  const togglePlay = () => {
    if (playing) { pause(); return; }
    if (step === last) dispatch({ type: "restart" });
    if (playback) playback.play();
    else dispatch({ type: "play" });
  };

  return <div className="configure-explorer">
    {!playback && <p className="assembly-evidence">{example.evidence}{!trace && " · vLLM 0.29.0"}</p>}
    <div className="assembly-controls" role="group" aria-label="Assembly controls">
      {playback && <p className="assembly-handoff">Initial DeployPlan <span aria-hidden="true">→</span> Helm values <span aria-hidden="true">→</span> Kubernetes manifest</p>}
      {!trace && <label>Example<select value={example.id} onChange={event => choose(configurationExamples.find(item => item.id === event.target.value)!)}>
        {(Object.keys(exampleLabels) as ExampleId[]).map(id => <option value={id} key={id}>{exampleLabels[id]}</option>)}
      </select></label>}
      {variants.length > 1 && <label>Context<select value={example.context} onChange={event => choose(variants.find(item => item.context === Number(event.target.value))!)}>
        {variants.map(item => <option key={item.context} value={item.context}>{item.context} tokens</option>)}
      </select></label>}
      <div className="assembly-actions">
        <button className="assembly-play" type="button" disabled={!playback && step === last} onClick={togglePlay}>
          <span aria-hidden="true">{playing ? "Ⅱ" : "▶"}</span> {playing ? (playback ? "Pause assembly" : "Pause") : playback && step === last ? "Replay assembly" : "Play assembly"}
        </button>
        <button type="button" disabled={step === last} onClick={() => visit(step + 1)}>Next step</button>
        <button type="button" onClick={restart}>Restart</button>
      </div>
    </div>
    <nav className="assembly-steps" aria-label="Assembly steps">
      {steps.map((name, index) => <button type="button" key={name} aria-current={index === step ? "step" : undefined}
        disabled={index > last} onClick={() => visit(index)}>
        <span aria-hidden="true">{index + 1}</span>{name}</button>)}
    </nav>
    <p className="sr-only" role="status">Step {step + 1} of {assemblySteps.length}. {steps[step]}.{step === 2 && " " + validation + ". " + (example.expert[0]?.validation ?? "")}</p>
    {step === 2 && ["codex_cli", "configured_llm"].includes(example.recording?.source ?? "") &&
      <table className="mb-3 w-full text-left text-sm">
        <thead><tr><th>Proposal</th><th>Source</th><th>Decision</th></tr></thead>
        <tbody>{example.recording?.zeroEvidence && <tr><td>No extra flags required</td><td>
          <details><summary>{example.recording.zeroEvidence.source_path}</summary>
            <blockquote>{example.recording.zeroEvidence.source_text}</blockquote><p>{example.recording.zeroEvidence.reason}</p>
          </details></td><td>Validated</td></tr>}
          {example.expert.map(item => <tr key={item.id}><td><code>{item.representation}</code></td>
            <td><details><summary>{item.source}</summary><blockquote>{item.quote}</blockquote>{item.modelQuote && <blockquote>{item.modelQuote}</blockquote>}</details></td>
            <td>{item.disposition}</td></tr>)}</tbody>
      </table>}
    <ConfigurationCanvas key={example.id + "/" + example.context} example={example} step={step} selected={selected} settled={state.settled} reducedMotion={reducedMotion} requestedFeature={requestedFeature}
      onSelect={id => dispatch({ type: "select", id })} />
    {step >= 3 && example.recording?.command && <ContainerCommand title="Rendered container command"
      tokens={example.recording.command} highlight={item ? [item.representation] : example.recording.highlights ?? []} />}
    <section className="assembly-detail" aria-label="Selected configuration item">
      {item ? <>
        <header><span className="assembly-kind" data-origin={item.origin}>{item.origin}</span><h4>{item.name}</h4><code>{item.value}</code></header>
        <p>{item.operation} {item.origin === "Base" || step >= 2 ? item.validation : "Validation is pending."}</p>
        <details><summary>Source and destination</summary><dl>
          <dt>Evidence</dt><dd>{example.evidence}</dd>
          <dt>Original source</dt><dd><code>{item.source}</code></dd>
          {item.quote && <><dt>{trace ? "Quoted evidence" : "Fixture evidence"}</dt><dd>“{item.quote}”</dd></>}
          <dt>Operation</dt><dd><code>{item.origin === "Expert" ? "resolve_expert_args → " + (item.disposition === "Blocked" && step >= 2 ? "CONFIG_NEEDS_REVIEW" : step >= 3 ? "apply_expert_args" : "validation") : item.id.startsWith("--") ? "build_engine_args → gen_vllm" : "DeployPlan → gen_vllm"}</code></dd>
          <dt>Destination</dt><dd>{step === 4 ? [...parts, ...(example.recording?.commandFragments.filter(part => part.item === item.id) ?? [])].map(part => part.id).join(", ") || (item.origin === "Expert" ? "No output destination for this proposal" : "Chart-managed launch command") :
            step === 2 && last === 2 ? "Generation stopped at Expert validation." :
            step >= 3 && item.disposition === "Accepted" ? "DeployPlan.extra_launch_flags" : "Helm values pending"}</dd>
        </dl></details>
      </> : <><h4>Trace a value</h4><p>Select a field, argument or YAML value to inspect its source and transformation.</p></>}
    </section>
  </div>;
}
