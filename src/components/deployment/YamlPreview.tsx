import { useEffect, useRef, useState } from "react";
import type { AssemblyTrace } from "../../data/configurationExamples";
import { replayNodeText } from "./replayNode";

interface Props {
  example: AssemblyTrace;
  generated: boolean;
  blocked: boolean;
  selected: string | null;
  onSelect: (id: string) => void;
}

export function YamlPreview({ example, generated, blocked, selected, onSelect }: Props) {
  const [showManifest, setShowManifest] = useState(false);
  const viewport = useRef<HTMLDivElement>(null);
  const record = example.recording;
  const chartManaged = example.base.some(item => item.id === selected && item.chartManaged);
  useEffect(() => {
    if (record && selected) setShowManifest(chartManaged);
  }, [record, selected, chartManaged]);
  const manifest = Boolean(showManifest && record?.manifest);
  const output = manifest ? record?.manifest : example.yaml;
  const fragments = manifest ? record!.commandFragments : example.fragments;
  useEffect(() => {
    const view = viewport.current;
    const focus = view?.querySelector<HTMLElement>('button[aria-pressed="true"]');
    if (!record || !view || !focus) return;
    const offset = focus.getBoundingClientRect().top - view.getBoundingClientRect().top;
    if (offset < 0 || offset > view.clientHeight - 28) view.scrollTop += offset - 28;
  }, [selected, record, manifest, generated]);
  return <section className="assembly-output" aria-label="Helm values YAML">
    <header className="assembly-section-title"><h4>{manifest ? "Rendered Kubernetes manifest" : "Helm values"}</h4>
      <code>{manifest ? "manifest.yaml" : "values.yaml"}</code></header>
    {generated && output ? <>
      {record?.manifest && <div className="assembly-actions mb-2" role="group" aria-label="Output document">
        <button type="button" aria-pressed={!manifest} onClick={() => setShowManifest(false)}>Values</button>
        <button type="button" aria-pressed={manifest} onClick={() => setShowManifest(true)}>Manifest</button>
      </div>}
      <div ref={viewport} className="yaml-document" data-recorded={Boolean(record)}
        aria-label={manifest ? "Rendered manifest document" : "Generated YAML document"} tabIndex={0}>
        {output.trimEnd().split("\n").map((line, index) => {
          const number = index + 1;
          const fragment = fragments.find(part => part.line === number);
          const origin = example.expert.some(item => item.id === fragment?.item) ? "Expert" : "Base";
          // Apply the display name after slicing at the recorded offsets.
          const value = fragment ? replayNodeText(line.slice(fragment.start, fragment.end)) : "";
          return <div key={number} className="yaml-line" data-comment={line.startsWith("#")}>
            <span className="yaml-number" aria-hidden="true">{number}</span>
            <span aria-hidden="true" className="yaml-owner" data-origin={origin}>{fragment ? origin : ""}</span>
            <code>{fragment ? <>{replayNodeText(line.slice(0, fragment.start))}<button type="button"
              data-anchor={"yaml/" + fragment.id} data-origin={origin}
              data-muted={Boolean(selected && selected !== fragment.item)}
              aria-label={fragment.id + ", " + value + ", " + origin}
              aria-pressed={selected === fragment.item}
              onClick={() => onSelect(fragment.item)}>{value}</button>{replayNodeText(line.slice(fragment.end))}</> : replayNodeText(line)}</code>
          </div>;
        })}
      </div>
      {!record && <p className="assembly-note">Next: Helm rendering and manifest checks</p>}
    </> : <div className="assembly-empty">
      <strong>{blocked ? "Generation blocked" : "Awaiting configuration"}</strong>
      <p>{blocked ? record?.summary ?? "The plan needs review before values can be written." : "The final step writes the Helm values as one YAML document."}</p>
    </div>}
  </section>;
}
