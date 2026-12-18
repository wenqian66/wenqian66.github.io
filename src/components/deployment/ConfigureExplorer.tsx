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
type Action = { type: "visit"; step: number; auto?: AssemblyTrace }
  | { type: "choose"; example: ConfigurationExample }
  | { type: "play" | "pause" | "restart" } | { type: "select"; id: string };
const initial: AssemblyState = { example: configurationExamples.find(item => item.id === "addition")!, step: 0, playing: false, settled: true, selected: null };
const delay = 2000;

function assemblyReducer(state: AssemblyState, action: Action): AssemblyState {
  const { example } = state;
  const last = example.outcome === "CONFIG_NEEDS_REVIEW" ? 2 : 4;
  switch (action.type) {
    case "visit": {
      if (action.auto && (!state.playing || action.auto !== example || action.step !== state.step + 1)) return state;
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

export function ConfigureExplorer({ reducedMotion, trace }: { reducedMotion: boolean; trace?: AssemblyTrace }) {
  const [state, dispatch] = useReducer(assemblyReducer, trace, (record) => record
    ? { ...initial, example: record, step: record.yaml ? 4 : 2 } : initial);
  const { step, playing, selected, example } = state;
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
    const timer = window.setTimeout(() => dispatch({ type: "visit", step: step + 1, auto: example }), delay);
    return () => window.clearTimeout(timer);
  }, [example, playing, step]);

  return <div className="configure-explorer">
    <p className="assembly-evidence">{example.evidence}{!trace && " · vLLM 0.29.0"}</p>
    <div className="assembly-controls" role="group" aria-label="Assembly controls">
      {!trace && <label>Example<select value={example.id} onChange={event => choose(configurationExamples.find(item => item.id === event.target.value)!)}>
        {(Object.keys(exampleLabels) as ExampleId[]).map(id => <option value={id} key={id}>{exampleLabels[id]}</option>)}
      </select></label>}
      {variants.length > 1 && <label>Context<select value={example.context} onChange={event => choose(variants.find(item => item.context === Number(event.target.value))!)}>
        {variants.map(item => <option key={item.context} value={item.context}>{item.context} tokens</option>)}
      </select></label>}
      <div className="assembly-actions">
        <button className="assembly-play" type="button" disabled={step === last} onClick={() => dispatch({ type: playing ? "pause" : "play" })}>
          <span aria-hidden="true">{playing ? "Ⅱ" : "▶"}</span> {playing ? "Pause" : "Play assembly"}
        </button>
        <button type="button" disabled={step === last} onClick={() => dispatch({ type: "visit", step: step + 1 })}>Next step</button>
        <button type="button" onClick={() => dispatch({ type: "restart" })}>Restart</button>
      </div>
    </div>
    <nav className="assembly-steps" aria-label="Assembly steps">
      {steps.map((name, index) => <button type="button" key={name} aria-current={index === step ? "step" : undefined}
        disabled={index > last} onClick={() => dispatch({ type: "visit", step: index })}>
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
    <ConfigurationCanvas key={example.id + "/" + example.context} example={example} step={step} selected={selected} settled={state.settled} reducedMotion={reducedMotion}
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
