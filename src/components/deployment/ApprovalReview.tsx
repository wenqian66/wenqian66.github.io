import type { Run } from "./OfflineWalkthrough";
import { engineName, shortModelName } from "./WalkthroughHeader";
import { replayNodeText } from "./replayNode";
import { displayRequest } from "./requestEvidence";

export type ReplayDecision = "Approved" | "Declined";
type Approval = NonNullable<NonNullable<Run["simulation"]>["approval"]>;

const settingLabels: Record<string, string> = {
  "--enable-auto-tool-choice": "Enables automatic tool choice",
  "--tool-call-parser": "Parses tool calls from model output",
  "--reasoning-parser": "Separates reasoning from the final answer",
};

export function ApprovalReview({ run, approval, decision, onDecide }: {
  run: Run; approval: Approval; decision: ReplayDecision | null; onDecide: (answer: ReplayDecision) => void;
}) {
  const { request, plan, configuration } = run;
  const feature = request.intent === "tool_calling"
    ? "Accept automatic tool calls using the model’s native tool template."
    : request.feature_request;
  const settings = configuration.expert.filter(item => item.disposition === "Accepted").flatMap(item =>
    configuration.combinedArguments.filter(arg => arg.item === item.id).map(arg => ({
      flag: arg.value, label: settingLabels[item.name],
    })));
  return <section className="min-w-0 rounded-lg border border-line bg-panel p-4">
    <header className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="text-lg font-semibold">Review deployment</h3>
      <span className="text-xs text-muted">Offline replay</span>
    </header>
    <div className="mt-2 flex flex-wrap items-baseline gap-x-5 gap-y-1 pb-3">
      <strong>{shortModelName(request.model)}</strong>
      <span className="text-sm text-muted">{engineName(typeof plan.engine === "string" ? plan.engine : null)} {run.model.schema.engine_version}</span>
    </div>
    <div className="border-t border-line py-3">
      <h4 className="text-xs font-semibold text-muted">Request</h4>
      <p className="mt-1">{feature ?? displayRequest(request.raw_request)}</p>
      {feature && <p className="mt-1 text-sm text-muted">{request.context.toLocaleString("en-US")} tokens per sequence · {request.max_sequences} concurrent {request.max_sequences === 1 ? "sequence" : "sequences"}</p>}
    </div>
    <div className="border-t border-line py-3">
      <h4 className="font-semibold">Final deployment configuration</h4>
      <dl className="mt-2 grid gap-x-5 gap-y-3 text-sm md:grid-cols-[1fr_1fr_auto] [&_dt]:text-xs [&_dt]:text-muted [&_dd]:mt-1 [&_dd]:break-words">
        <div><dt>Target node</dt><dd>{replayNodeText(approval.node)}</dd></div>
        <div><dt>Release in {approval.namespace}</dt><dd>{approval.release_name}</dd></div>
        <div><dt>Runtime / KV cache dtype</dt><dd className="font-mono">{plan.runtime_dtype} / {plan.kv_cache_dtype}</dd></div>
      </dl>
    </div>
    {settings.length > 0 && <div className="border-t border-line py-3">
      <h4 className="font-semibold">Validated settings{run.caseLabel && " for " + run.caseLabel.toLowerCase()}</h4>
      <ul className="mt-2 grid gap-x-5 gap-y-2 text-sm sm:grid-cols-[auto_1fr]">
        {settings.map(({ flag, label }) => <li key={flag} className="grid items-baseline gap-1 sm:col-span-2 sm:grid-cols-subgrid">
          <code className="w-fit rounded bg-good-soft px-2 py-0.5 text-good">{flag}</code>
          <span className="text-muted">{label}</span>
        </li>)}
      </ul>
    </div>}
    <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-2 rounded-md bg-accent-soft px-3 py-2">
      <strong className="font-mono text-sm">{decision ?? "Approve? [y/N]:"}</strong>
      <span className="text-xs text-muted">Permission required for deploy_model</span>
      {!decision && <div className="ml-auto flex gap-2">
        <button type="button" aria-label="Decline" className="min-h-10 min-w-14 rounded border border-line bg-panel font-semibold" onClick={() => onDecide("Declined")}>n</button>
        <button type="button" aria-label="Approve" className="min-h-10 min-w-14 rounded bg-accent font-semibold text-canvas" onClick={() => onDecide("Approved")}>y</button>
      </div>}
    </div>
  </section>;
}
