import { Fragment } from "react";
import type { CommandToken } from "../../data/configurationExamples";

export function ContainerCommand({ tokens, highlight, title }: {
  tokens: CommandToken[]; highlight: string[]; title: string;
}) {
  return <section className="mt-4 min-w-0" aria-label={title}>
    <h4 className="mb-2 text-sm font-medium">{title}</h4>
    <pre className="whitespace-pre-wrap rounded bg-canvas p-3 text-xs leading-6"><code>
      {tokens.map((token, index) => <Fragment key={index}>{index > 0 && " "}<span className="inline-block max-w-full align-top [overflow-wrap:anywhere]">
        {highlight.includes(token.value) ? <mark className="rounded bg-accent-soft px-0.5 font-semibold text-accent">{token.text}</mark> : token.text}</span></Fragment>)}
    </code></pre>
  </section>;
}
