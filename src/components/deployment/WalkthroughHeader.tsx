import { useId, useState, type ReactNode } from "react";

export interface WalkthroughFacts {
  model: string;
  gpu: string | null;
  engine: string | null;
  context: number;
  maxSequences: number;
  mode: "Plan" | "Apply";
}

export const shortModelName = (model: string) => model.split("/").at(-1)!;
export const engineName = (engine: string | null) =>
  engine ? ({ vllm: "vLLM", sglang: "SGLang" }[engine.toLowerCase()] ?? engine) : "Not recorded";

// Match shell words, including quoted segments, without treating flags inside
// a quoted request as command arguments. Only the release value is replaced.
function releaseArgument(command: string) {
  const words = [...command.matchAll(/(?:[^\s"'\\]|\\[\s\S]|"(?:[^"\\]|\\[\s\S])*"|'[^']*')+/g)]
    .filter(word => word[0] !== "\\\n");
  for (let index = 0; index < words.length; index++) {
    const word = words[index];
    if (word[0] === "--release-name") {
      const value = words[index + 1];
      if (value && !value[0].startsWith("--")) return { start: value.index!, end: value.index! + value[0].length };
    }
    if (word[0].startsWith("--release-name=")) {
      return { start: word.index! + "--release-name=".length, end: word.index! + word[0].length };
    }
  }
  return null;
}

export function ReproductionCommand({ command, releaseName }: { command: string; releaseName?: string }) {
  const [release, setRelease] = useState(releaseName ?? "");
  const inputId = useId();
  const argument = releaseArgument(command);
  const editable = argument && releaseName !== undefined;
  const quoted = "'" + (release || releaseName || "").replaceAll("'", "'\"'\"'") + "'";
  const displayed = editable ? command.slice(0, argument.start) + quoted + command.slice(argument.end) : command;
  return <details className="mt-4 rounded-lg border border-line bg-canvas p-4">
    <summary className="cursor-pointer text-sm font-medium">Reproduce this run</summary>
    <p className="mt-2 text-xs text-muted">Reference only. The page does not execute this command.</p>
    {editable && <div className="mt-3">
      <label htmlFor={inputId} className="block text-xs font-medium text-muted">Release name</label>
      <input id={inputId} value={release} onChange={event => setRelease(event.target.value)}
        className="mt-1 w-full rounded border border-line bg-panel px-3 py-2 text-sm sm:max-w-sm" />
    </div>}
    <pre className="mt-3 overflow-x-auto whitespace-pre-wrap break-words rounded bg-ink p-3 text-xs text-canvas"><code>{displayed}</code></pre>
  </details>;
}

export function WalkthroughHeader({ facts, selector, onReplay, command, releaseName }: {
  facts: WalkthroughFacts; selector: ReactNode; onReplay: () => void; command?: string; releaseName?: string;
}) {
  const engine = engineName(facts.engine);
  const rows = [
    ["Model", facts.model], ["GPU", facts.gpu || "Not recorded"], ["Engine", engine],
    ["Context length", facts.context.toLocaleString("en-US") + " tokens"],
    ["Max concurrent sequences", String(facts.maxSequences)], ["Mode", facts.mode],
  ];
  return <section aria-label="Recorded deployment walkthrough" className="rounded-xl border border-line bg-panel p-5 sm:p-6">
    <div className="flex flex-wrap items-end justify-between gap-3">
      <p className="text-sm font-medium text-accent">Recorded deployment walkthrough</p>{selector}
    </div>
    <div className="mt-3 grid gap-6 lg:grid-cols-[1.2fr_.8fr]">
      <div className="min-w-0">
        <h2 className="text-xl font-semibold [overflow-wrap:anywhere]">Deploying {shortModelName(facts.model)} on {engine}</h2>
        <p className="mt-2 text-sm text-muted">Replays a recorded deployment, no live calls to the cluster or any external service.</p>
        <div className="mt-4 flex flex-wrap gap-3">
          <button type="button" onClick={onReplay} className="rounded bg-accent px-4 py-2.5 text-sm font-medium text-white hover:opacity-90">Replay deployment</button>
          <a href="/tools/fit-calculator/" className="rounded border border-line px-4 py-2.5 text-sm font-medium hover:border-accent">Open Fit Calculator</a>
        </div>
      </div>
      <dl aria-label="Run facts" className="grid grid-cols-2 gap-x-4 rounded-lg border border-line bg-canvas p-4">
        {rows.map(([label, value]) => <div key={label} className="min-w-0 border-b border-line py-2">
          <dt className="text-xs font-medium text-muted">{label}</dt>
          <dd className="mt-1 break-words text-sm font-medium [overflow-wrap:anywhere]">{value}</dd>
        </div>)}
      </dl>
    </div>
    {command && <ReproductionCommand key={command} command={command} releaseName={releaseName} />}
  </section>;
}
