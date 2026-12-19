import { useLayoutEffect, useRef, useState } from "react";
import { compactValue, type AssemblyTrace, type ConfigItem } from "../../data/configurationExamples";
import { YamlPreview } from "./YamlPreview";

interface Props {
  example: AssemblyTrace;
  step: number;
  selected: string | null;
  settled: boolean;
  reducedMotion: boolean;
  requestedFeature?: string;
  onSelect: (id: string) => void;
}
interface Trace { key: string; d: string }
interface Edge { from: string; to: string; label: string; origin: string }

function routes(item: ConfigItem, example: AssemblyTrace, step: number): Edge[] {
  const input = "input/" + item.id;
  const combined = "combined/" + item.id;
  const check = "check/" + item.id;
  const edge = (from: string, to: string, label = compactValue(item.value)): Edge => ({ from, to, label, origin: item.origin });
  const edges: Edge[] = [];
  if (item.origin === "Base" && step >= 1) edges.push(edge(input, combined));
  if (item.origin === "Expert" && step >= 2) edges.push(edge(input, check));
  if (item.disposition === "Accepted" && step >= 3) edges.push(edge(check, combined));
  if (step === 4) {
    for (const part of example.fragments.filter(part => part.item === item.id)) {
      const value = String(part.value);
      edges.push(edge(combined, "value/" + part.id, compactValue(value)),
        edge("value/" + part.id, "yaml/" + part.id, compactValue(value)));
    }
  }
  return edges;
}

// Keep traces and moving labels in canvas coordinates, including after YAML scrolling.
function endpoints(root: HTMLElement, edge: Edge) {
  const locate = (id: string) => root.querySelector<HTMLElement>(`[data-anchor="${id}"]`);
  const from = locate(edge.from);
  const to = locate(edge.to);
  if (!from || !to) return null;
  const bounds = root.getBoundingClientRect();
  const a = from.getBoundingClientRect();
  const b = to.getBoundingClientRect();
  const clip = to.closest(".yaml-document")?.getBoundingClientRect();
  if (clip && (b.right <= clip.left || b.left >= clip.right)) return null;
  const across = b.left > a.right - 2;
  return {
    x: (across ? a.right : a.left + 8) - bounds.left,
    y: (across ? a.top + a.height / 2 : a.bottom) - bounds.top,
    endX: (across ? b.left : b.left + 8) - bounds.left,
    endY: (across ? b.top + b.height / 2 : b.top) - bounds.top,
  };
}

export function ConfigurationCanvas({ example, step, selected, settled, reducedMotion, requestedFeature, onSelect }: Props) {
  const root = useRef<HTMLDivElement>(null);
  const travel = useRef<HTMLDivElement>(null);
  const [paths, setPaths] = useState<Trace[]>([]);
  const generated = step === 4;
  const blocked = step === 2 && example.outcome === "CONFIG_NEEDS_REVIEW";
  const all = [...example.base, ...example.expert];
  const active = all.find(item => item.id === selected);
  useLayoutEffect(() => {
    const canvas = root.current!;
    const measure = () => {
      const paths: Trace[] = [];
      if (active && !window.matchMedia?.("(max-width: 959px)").matches) {
        for (const edge of routes(active, example, step)) {
          const p = endpoints(canvas, edge);
          if (!p) continue;
          const mid = (p.x + p.endX) / 2;
          paths.push({ key: edge.from + "/" + edge.to, d: `M ${p.x} ${p.y} C ${mid} ${p.y}, ${mid} ${p.endY}, ${p.endX} ${p.endY}` });
        }
      }
      setPaths(paths);
    };
    measure();
    const observer = typeof ResizeObserver !== "undefined" ? new ResizeObserver(measure) : null;
    observer?.observe(canvas);
    window.addEventListener("resize", measure);
    canvas.addEventListener("scroll", measure, true);
    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", measure);
      canvas.removeEventListener("scroll", measure, true);
    };
  }, [active, example, step]);

  useLayoutEffect(() => {
    const canvas = root.current!;
    const layer = travel.current!;
    if (settled || reducedMotion || window.matchMedia?.("(max-width: 959px)").matches || !layer.animate) return;
    const movements: { edge: Edge; delay: number }[] = [];
    // Each step demonstrates its own operation. Base rows keep their positions
    // during combination. Two successive transfers show object then YAML.
    const baseFocus = active?.origin === "Base" ? active.id : "--max-model-len";
    const focus = step === 1 ? example.base.filter(item => item.id === "model" || item.id === baseFocus)
      : step === 4 ? [...example.base.filter(item => item.id === baseFocus), ...example.expert]
      : example.expert;
    for (const [index, item] of focus.entries()) {
      const edges = routes(item, example, step);
      const current = edges.filter(edge => step === 1 ? edge.from.startsWith("input/")
        : step === 2 ? edge.to.startsWith("check/")
        : step === 3 ? edge.from.startsWith("check/")
        : step === 4 && (edge.to.startsWith("value/") || edge.to.startsWith("yaml/")));
      for (const edge of current) {
        movements.push({ edge, delay: index * 100 + (edge.to.startsWith("yaml/") ? 460 : 0) });
      }
    }
    const animations: Animation[] = [];
    for (const { edge, delay } of movements) {
      const p = endpoints(canvas, edge);
      if (!p) continue;
      const tag = document.createElement("span");
      tag.className = "assembly-transfer";
      tag.dataset.origin = edge.origin;
      tag.textContent = edge.label;
      layer.append(tag);
      const at = (x: number, y: number) => `translate(${x}px, ${y}px) translate(-50%, -50%)`;
      const animation = tag.animate([
        { transform: at(p.x, p.y), opacity: 0 },
        { opacity: 1, offset: 0.12 },
        { opacity: 1, offset: 0.85 },
        { transform: at(p.endX, p.endY), opacity: 0 },
      ], { duration: 540, delay, easing: "ease-in-out", fill: "both" });
      animations.push(animation);
      animation.onfinish = () => tag.remove();
    }
    const settle = () => {
      for (const animation of animations) { animation.onfinish = null; animation.cancel(); }
      layer.replaceChildren();
    };
    window.addEventListener("resize", settle);
    canvas.addEventListener("scroll", settle, true);
    return () => {
      settle();
      window.removeEventListener("resize", settle);
      canvas.removeEventListener("scroll", settle, true);
    };
  }, [example, step, settled, reducedMotion, active]);

  const buttonProps = (item: ConfigItem, place: string) => ({
    type: "button" as const, "data-anchor": place + "/" + item.id, "data-origin": item.origin,
    "data-muted": Boolean(selected && selected !== item.id), "aria-pressed": selected === item.id,
    onClick: () => onSelect(item.id),
  });
  const argItems = example.base.filter(item => item.id.startsWith("--") && !item.chartManaged);
  const fields = example.base.filter(item => !item.id.startsWith("--"));
  const planFields = example.finalPlan;
  const finalFieldValues: Record<string, string | boolean> = planFields ? {
    model: planFields.artifact_repo, node: planFields.node, ingress: planFields.ingress_enabled, image: planFields.image,
  } : {};
  const combinedRow = (item: ConfigItem, value: string) => <div key={item.id} className="assembly-config-row">
    <button {...buttonProps(item, "combined")} title={value}>
      {item.origin === "Expert" && <span className="assembly-kind">Expert </span>}
      <code>{fields.includes(item) && item.name + " = "}{compactValue(value)}</code>
    </button>
    {generated && example.fragments.filter(part => part.item === item.id).map(part =>
      <button key={part.id} type="button" className="assembly-path" data-anchor={"value/" + part.id}
        data-origin={item.origin} aria-pressed={selected === item.id} onClick={() => onSelect(item.id)}>{part.id}
        {String(part.value) !== value && <code> = {compactValue(String(part.value))}</code>}</button>)}
  </div>;
  return <div className="assembly-canvas" ref={root} data-settled={settled || reducedMotion}>
    <svg aria-hidden="true" className="assembly-traces" data-origin={active?.origin}>
      {paths.map(path => <path key={path.key} d={path.d} />)}
    </svg>
    <div className="assembly-travel" ref={travel} aria-hidden="true" />
    <section className="assembly-inputs" aria-label="Configuration inputs">
      <header className="assembly-section-title"><h4>Inputs</h4></header>
      {requestedFeature && <div><h5 className="assembly-label">Requested feature</h5><p className="assembly-note">{requestedFeature}</p></div>}
      <h5 className="assembly-label">Expert proposal</h5>
      {example.recording && <p className="assembly-note">{example.recording.source === "codex_offline" ? "Codex offline proposal" :
        example.recording.source === "codex_cli" ? "Codex CLI proposal" :
        example.recording.source === "configured_llm" ? "Configured LLM proposal" :
        example.recording.source === "cache" ? "Cached proposal" : "Evidence collection blocked"}</p>}
      {example.expert.map(item => <div className="assembly-proposal" key={item.id}>
        <button {...buttonProps(item, "input")}><code>{item.representation}</code></button>
        {step >= 2 && <button {...buttonProps(item, "check")} className="assembly-result" data-blocked={blocked}>
          <strong>{item.disposition}</strong><span>{example.recording ? item.validation : blocked ? "Context belongs to the plan." : "Schema choice · required · no recheck"}</span>
        </button>}
      </div>)}
      {!example.expert.length && <p className="assembly-note">{example.recording ? example.recording.summary : step >= 2 ? "Validated · no additions" : "No setting proposed"}</p>}
      <h5 className="assembly-label">Base fields</h5>
      <div className="assembly-fields">{example.base.map(item => <button key={item.id} {...buttonProps(item, "input")}
        title={item.value}><span>{item.name}{item.group && <small className="block text-muted">{item.group}</small>}</span><code>{compactValue(item.value)}</code></button>)}</div>
    </section>
    <section className="assembly-combined" aria-label="Configuration assembly">
      <header className="assembly-section-title"><h4>{step >= 3 ? "Combined configuration" : "Base configuration"}</h4></header>
      {step === 0 ? <div className="assembly-empty"><strong>Argument slots</strong><p>Build the Base arguments to see how the plan sets each value.</p></div> : <>
        <h5 className="assembly-label">Engine arguments</h5>
        <div className="assembly-arguments">{step >= 3
          ? example.combinedArguments.map(({ item, value }) => combinedRow(all.find(source => source.id === item)!, value))
          : argItems.map(item => combinedRow(item, item.representation))}</div>
        <h5 className="assembly-label">Chart-managed arguments</h5>
        <div>{example.base.filter(item => item.chartManaged).map(item => combinedRow(item, item.representation))}</div>
        <h5 className="assembly-label">Plan fields</h5>
        <div>{fields.map(item => combinedRow(item, step >= 3 ? String(finalFieldValues[item.id]) : item.value))}</div>
        {step >= 3 && example.recording?.refits.map((refit, i) => <details key={i} className="assembly-refit">
          <summary>{refit.reason}</summary>{refit.changes.map(change => <p key={change}>{change}</p>)}
        </details>)}
        {generated && <p className="assembly-note">Field paths show each destination in the values object.</p>}
      </>}
    </section>
    <YamlPreview example={example} generated={generated} blocked={blocked} selected={selected} onSelect={onSelect} />
  </div>;
}
