import type { ConfigurationExample } from "../../data/configurationExamples";

interface Props {
  example: ConfigurationExample;
  generated: boolean;
  blocked: boolean;
  selected: string | null;
  onSelect: (id: string) => void;
}

export function YamlPreview({ example, generated, blocked, selected, onSelect }: Props) {
  return <section className="assembly-output" aria-label="Helm values YAML">
    <header className="assembly-section-title"><h4>Helm values</h4><code>values.yaml</code></header>
    {generated && example.yaml ? <>
      <div className="yaml-document" aria-label="Generated YAML document" tabIndex={0}>
        {example.yaml.trimEnd().split("\n").map((line, index) => {
          const number = index + 1;
          const fragment = example.fragments.find(part => part.line === number);
          const origin = example.expert.some(item => item.id === fragment?.item) ? "Expert" : "Base";
          return <div key={number} className="yaml-line" data-comment={line.startsWith("#")}>
            <span className="yaml-number" aria-hidden="true">{number}</span>
            <span aria-hidden="true" className="yaml-owner" data-origin={origin}>{fragment ? origin : ""}</span>
            <code>{fragment ? <>{line.slice(0, fragment.start)}<button type="button"
              data-anchor={`yaml/${fragment.id}`} data-origin={origin}
              data-muted={Boolean(selected && selected !== fragment.item)}
              aria-label={`${fragment.id}, ${line.slice(fragment.start, fragment.end)}, ${origin}`}
              aria-pressed={selected === fragment.item}
              onClick={() => onSelect(fragment.item)}>{line.slice(fragment.start, fragment.end)}</button>{line.slice(fragment.end)}</> : line}</code>
          </div>;
        })}
      </div>
      <p className="assembly-note">Next: Helm rendering and manifest checks</p>
    </> : <div className="assembly-empty">
      <strong>{blocked ? "Generation blocked" : "Awaiting configuration"}</strong>
      <p>{blocked ? "The plan needs review before values can be written." : "The final step writes the Helm values as one YAML document."}</p>
    </div>}
  </section>;
}
