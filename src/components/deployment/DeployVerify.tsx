import type { ReactNode } from "react";
import projection from "../../data/offlineWalkthrough/simulation/catalog/deployEvidence.json";
import { ContainerCommand } from "./ContainerCommand";
import type { Run } from "./OfflineWalkthrough";
import { replayNodeText } from "./replayNode";
import { shortModelName } from "./WalkthroughHeader";
import "./DeployVerify.css";

interface Evidence {
  releaseAvailable?: boolean;
  downloadDirectory?: string;
  listedModel?: string;
  prompt?: string;
}
export const deployEvidence: Record<string, Evidence | undefined> = projection;
type Simulation = NonNullable<Run["simulation"]>;
type Success = NonNullable<Simulation["success"]>;
type Props = { run: Run; evidence: Evidence; success: Success };
const missing = "Not recorded";

function ModelHeader({ run, children }: { run: Run; children: ReactNode }) {
  return <header className="dv-model"><h3>{shortModelName(run.request.model)}</h3>
    <span>{run.caseLabel}</span><div>{children}</div></header>;
}

function Check({ ok }: { ok?: boolean }) {
  return <span className="dv-check" data-result={ok} aria-label={ok == null ? missing : ok ? "Passed" : "Failed"}>
    {ok == null ? "–" : ok ? "✓" : "×"}</span>;
}

function Row({ name, passed, children }: { name: string; passed?: boolean; children: ReactNode }) {
  return <li className="dv-row"><h4><Check ok={passed} />{name}</h4><div>{children}</div></li>;
}

function Arrow() { return <span className="dv-arrow" aria-hidden="true">→</span>; }

function Rollout({ log }: { log: string }) {
  const counts = [...log.matchAll(/(\d+) of (\d+) replicas ready/g)];
  const complete = log.includes("successfully rolled out");
  if (!counts.length) return <>{complete ? "Rollout complete" : log || missing}</>;
  return <div className="dv-sequence">
    {counts.map(([text], i) => <span key={i}>{i > 0 && <Arrow />}{text}</span>)}
    {complete && <><Arrow /><strong className="text-good">Rollout complete</strong></>}
  </div>;
}

export function DeployPanel({ run, evidence, success, approval, highlights }: Props & {
  approval: NonNullable<Simulation["approval"]>; highlights: string[];
}) {
  const reached = (name: string) => success.timeline.includes(name);
  const matched = reached("Approved inputs match");
  const preflightResult = matched || evidence.releaseAvailable === false ? evidence.releaseAvailable : undefined;
  const reused = approval.download_required === false;
  const downloaded = !!evidence.downloadDirectory;
  const helm = [
    { label: "Dry-run", detail: "Chart renders", done: reached("Helm dry-run") },
    { label: "Install release", detail: "Helm reports deployed", done: reached("Helm install") },
    { label: "Check installed resources", detail: "Namespace and permissions", done: reached("Installed manifest checked") },
  ];
  return <div className="dv-panel">
    <ModelHeader run={run}><code>{replayNodeText(approval.node)}</code></ModelHeader>
    <dl className="dv-target"><dt>Release</dt><dd>{approval.release_name}</dd><dt>Namespace</dt><dd>{approval.namespace}</dd></dl>
    <ol>
      <Row name="Check before install" passed={preflightResult}>
        <div className="dv-preflight"><span>{matched ? "Chart and values match approval" : missing}</span>
          <span>{evidence.releaseAvailable == null ? missing : evidence.releaseAvailable ? "Release name is free" : "Release name in use"}</span></div>
      </Row>
      <Row name="Download weights" passed={reused || downloaded || undefined}>
        <div className="dv-sequence"><span>Hugging Face <code>@{approval.pinned_revision.slice(0, 12)}</code></span><Arrow />
          <span>{reused ? "Existing files reused" : evidence.downloadDirectory
            ? approval.fileCount + " files in " + evidence.downloadDirectory : missing}</span></div>
      </Row>
      <Row name="Deploy with Helm" passed={helm.every(step => step.done) || undefined}>
        <ol className="dv-helm">{helm.map((step, index) => <li key={step.label}>
          {index > 0 && <Arrow />}<div><strong>{step.label}</strong><small>{step.done ? step.detail : missing}</small></div>
        </li>)}</ol>
      </Row>
      <Row name="Wait for rollout" passed={reached("Rollout ready") || undefined}><Rollout log={success.rollout} /></Row>
    </ol>
    {success.installedCommand && <details><summary>View installed container command</summary>
      <ContainerCommand title="Installed container command" tokens={success.installedCommand} highlight={highlights} /></details>}
  </div>;
}

interface Reply {
  choices?: { message?: { content?: string; reasoning?: string; reasoning_content?: string;
    tool_calls?: { function?: { name: string; arguments: string } }[] } }[];
}
function formatCall(fn: { name: string; arguments: string }) {
  try {
    const args = Object.entries(JSON.parse(fn.arguments)).map(([key, value]) => key + "=" + JSON.stringify(value));
    return fn.name + "(" + args.join(", ") + ")";
  } catch {
    return fn.name + "(" + fn.arguments + ")";
  }
}

function ChatReply({ response, prompt }: { response: unknown; prompt?: string }) {
  const message = (response as Reply | null)?.choices?.[0]?.message;
  const reasoning = message?.reasoning || message?.reasoning_content;
  const calls = message?.tool_calls?.flatMap(call => call.function ? [formatCall(call.function)] : []) ?? [];
  return <>
    <div className="dv-chat"><span>{prompt ?? missing}</span><Arrow />
      <div>{calls.length > 0 && <><small>Tool call returned</small>{calls.map((call, i) => <code key={i}>{call}</code>)}</>}
        {reasoning && <><small>Reasoning</small><span>{reasoning}</span><small>Answer</small></>}
        {message?.content && <strong>{message.content}</strong>}
        {!message?.content && !reasoning && !calls.length && missing}</div></div>
    {response != null && <details><summary>Response detail</summary><pre>{JSON.stringify(response, null, 2)}</pre></details>}
  </>;
}

const endpoints = [
  { key: "health", title: "Health", path: "GET /health" },
  { key: "models", title: "Model ID", path: "GET /v1/models" },
  { key: "chat_completion", title: "Chat response", path: "POST /v1/chat/completions" },
];
export function VerifyPanel({ run, success, evidence }: Props) {
  const passed = success.checks.filter(check => check.ok).length;
  return <div className="dv-panel"><ModelHeader run={run}>
    <strong className={passed === endpoints.length ? "text-good" : ""}>{passed} of {endpoints.length} checks passed</strong>
  </ModelHeader><div className="dv-cards">{endpoints.map(({ key, title, path }) => {
    const check = success.checks.find(check => check.name === key);
    return <section key={key}><h4><Check ok={check?.ok} />{title}</h4><code className="dv-path">{path}</code>
      {!check?.ok ? <p>{check?.detail ?? missing}</p> : key === "health" ? <p>{check.detail === "HTTP 200" ? "200 OK" : check.detail}</p>
        : key === "models" ? <p><code>{evidence.listedModel ?? missing}</code></p>
        : <ChatReply prompt={evidence.prompt} response={success.response} />}
    </section>;
  })}</div></div>;
}
