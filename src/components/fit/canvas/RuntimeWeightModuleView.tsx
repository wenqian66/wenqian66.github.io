import { useState } from "react";
import type { RuntimeWeightModule } from "../../../lib/fitApi";
import { formatInt } from "../../../lib/format";

const size = (n: number) => formatInt(n) + " B";
const chip = "min-h-8 rounded border border-line px-2 py-1 text-left aria-pressed:border-accent aria-pressed:bg-accent-soft";

export default function RuntimeWeightModuleView({ modules, selected, onSelect, workspace }: {
  modules: RuntimeWeightModule[];
  selected: RuntimeWeightModule;
  onSelect: (id: string) => void;
  workspace?: Record<string, unknown>;
}) {
  const m = selected;
  const parts = Object.entries(m.components ?? {});
  const [source, setSource] = useState<string | null>(null);
  const [component, setComponent] = useState<string | null>(parts.find(([, bytes]) => bytes !== 0)?.[0] ?? parts[0]?.[0] ?? null);
  const projections = [...new Set(m.members.map(name => name.split(".").at(-2)))];
  const bytes = component == null ? null : m.components?.[component];
  const storage = component ? m.storage_layout?.[component] : null;
  const dims = storage?.storage_shape ?? storage?.logical_shape;
  const width = storage?.element_bytes ?? storage?.bits_per_value;
  const packed = storage?.bits_per_value != null;
  const validProduct = dims && width != null && bytes != null
    && dims.reduce((a, b) => a * b, 1) * width === bytes * (packed ? 8 : 1);
  const fp8Gap = m.reason?.includes("DeepGEMM, whose presence in the image is not recorded");
  const layout = m.layer;
  const sumMatches = parts.length > 0 && parts.reduce((s, [, n]) => s + n, 0) === m.runtime_bytes;
  const workspaceEntry = workspace?.[m.backend + "_workspace"] as {bytes_each?: string; attribution?: string} | undefined;
  return <>
    <section className="min-w-0 space-y-3 rounded-lg border border-line bg-panel p-3 text-xs">
      <label className="block">Runtime module
        <select aria-label="Runtime module" className="mt-1 block w-full rounded border border-line bg-canvas p-2" value={m.id} onChange={e => onSelect(e.target.value)}>
          {modules.map(row => <option key={row.id} value={row.id}>{row.id}</option>)}
        </select>
      </label>
      <p>{projections.length > 1 ? <>{projections.join(" + ")} → <strong>{m.role}</strong> · fused projections</> : <>Single projection · {m.role}</>}</p>
      <div role="group" aria-label="Checkpoint members" className="space-y-1">
        <p className="text-muted">Checkpoint members</p>
        {m.members.map(name => <button key={name} type="button" className={chip + " mr-1 break-all"} aria-pressed={source === name} onClick={() => {
          setSource(name);
          const param = name.split(".").at(-1)!;
          setComponent(m.components && Object.hasOwn(m.components, param) ? param : null);
        }}>{name}</button>)}
      </div>
      {parts.length > 0 && <div role="group" aria-label="Runtime storage components" className="space-y-1">
        <p className="text-muted">Runtime storage components</p>
        {parts.map(([key, value]) => <button key={key} type="button" className={chip + " mr-1 font-mono"} aria-pressed={component === key}
          onClick={() => { setComponent(key); setSource(null); }}>{key} · {size(value)}</button>)}
      </div>}
      {sumMatches && <p className="rounded bg-canvas p-2 font-mono">{parts.map(([, v]) => formatInt(v)).join(" + ")} = {size(m.runtime_bytes!)}</p>}
    </section>
    <aside className="min-w-0 space-y-2 rounded-lg border border-line bg-panel p-3 text-xs" aria-label="Selected module details">
      <h3 className="break-all font-semibold">{m.role}</h3>
      <p>{m.backend ?? "Backend unresolved"} · {m.selection_status ?? m.status}</p>
      {layout && <p>Logical output × input · {formatInt(layout.N_part)} × {formatInt(layout.K_part)} per rank</p>}
      {m.padded_nk && <p>{m.backend} repacking · padded output × input · {m.padded_nk.map(formatInt).join(" × ")}</p>}
      {source && <p className="break-all">Selected source · {source}</p>}
      {component && bytes != null && <p className="font-medium">{component} · {size(bytes)}{bytes === 0 ? " · no retained storage" : ""}</p>}
      {validProduct && <p>{packed ? "Logical packed values" : "Storage shape"} · {dims.map(formatInt).join(" × ")} × {width} {packed ? "bits ÷ 8" : "B"} = {size(bytes!)}</p>}
      {m.runtime_bytes != null ? <>
        <p>Checkpoint module · {size(m.checkpoint_bytes)}</p><p>Runtime module · {size(m.runtime_bytes)}</p>
        {!sumMatches && <p>Storage component breakdown unavailable.</p>}
      </> : <>
        <p>Checkpoint fallback · {size(m.checkpoint_bytes)}</p>
        <p>{fp8Gap ? "Required FP8 kernel availability is not recorded for this image." : m.reason ?? "Module runtime calculation unavailable."}</p>
        {fp8Gap && <details><summary>Backend selection details</summary><p>{m.reason}</p></details>}
      </>}
      {workspaceEntry && <details><summary>Separate kernel workspace</summary>
        <p>{workspaceEntry.bytes_each} bytes per module · {workspaceEntry.attribution}. Excluded from weight parameter storage.</p>
      </details>}
    </aside>
  </>;
}
