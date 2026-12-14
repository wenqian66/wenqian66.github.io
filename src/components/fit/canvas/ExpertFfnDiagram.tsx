const projections = {
  "Gate W1": { weight: "w13_weight", scale: "w13_weight_scale", bias: "w13_bias" },
  "Up W3": { weight: "w13_weight", scale: "w13_weight_scale", bias: "w13_bias" },
  "Down W2": { weight: "w2_weight", scale: "w2_weight_scale", bias: "w2_bias" },
} as const;

const explanations: Record<string, string> = {
  w13_weight: "W1 and W3 are stored together.",
  w2_weight: "W2 maps the intermediate result back to the model hidden width.",
  w13_weight_scale: "These scales interpret the quantized Gate W1 and Up W3 weights.",
  w2_weight_scale: "These scales interpret the quantized Down W2 weights.",
  w13_bias: "Gate adds b1 to W1 x. Up adds b3 to W3 x.",
  w2_bias: "Down adds b2 to W2 z to produce the output.",
};

type Props = { selected: string; available: string[]; onSelect: (name: string) => void };

export default function ExpertFfnDiagram({ selected, available, onSelect }: Props) {
  function projection(label: keyof typeof projections) {
    function part(type: "weight" | "scale" | "bias") {
      const name = projections[label][type];
      const active = selected === name;
      const rows = type === "scale" ? 1 : 3;
      const cols = type === "bias" ? 1 : 5;
      return (
        <button type="button" aria-label={label + " " + type} aria-pressed={active}
          disabled={!available.includes(name)} onClick={() => onSelect(name)}
          className={`flex min-h-6 flex-col items-center justify-center rounded px-1 text-[11px] leading-tight focus-visible:outline-2 focus-visible:outline-accent disabled:opacity-60 ${active ? "bg-accent-soft text-accent" : "text-muted hover:bg-canvas"}`}>
          {type !== "weight" && <span>{type}</span>}
          <svg aria-hidden="true" width={cols * 8} height={rows * 8}>
            {Array.from({ length: rows * cols }, (_, i) => (
              <rect key={i} x={i % cols * 8} y={Math.floor(i / cols) * 8} width="7" height="7" rx="1"
                fill="currentColor" opacity={active ? 1 : 0.46} />
            ))}
          </svg>
        </button>
      );
    }
    return (
      <div className="flex flex-col items-center">
        <span className="font-medium">{label}</span>
        <div className="grid grid-cols-[auto_auto_auto] items-end">
          {part("scale")}<div className="col-span-2" />
          {part("weight")}<span aria-hidden="true" className="self-center">+</span>{part("bias")}
        </div>
      </div>
    );
  }

  return (
    <div role="group" aria-label="Location inside one expert · logical structure" className="mt-3 text-xs">
      <p className="font-medium">Location inside one expert · logical structure</p>
      <div className="mx-auto mt-2 max-w-sm text-center">
        <p className="font-mono">Input x</p>
        <div aria-hidden="true" className="mx-auto h-2 w-px bg-muted" />
        <div aria-hidden="true" className="mx-auto h-2 w-1/2 border-x border-t border-muted" />
        <div className="grid grid-cols-2">{projection("Gate W1")}{projection("Up W3")}</div>
        <div aria-hidden="true" className="mx-auto mt-1 h-2 w-1/2 border-x border-b border-muted" />
        <p aria-hidden="true" className="leading-none text-muted">↓</p>
        <p>Gate combination</p>
        <p aria-hidden="true" className="leading-none text-muted">↓</p>
        {projection("Down W2")}
        <p aria-hidden="true" className="leading-none text-muted">↓</p>
        <p className="font-mono">Output y</p>
      </div>
      {Object.hasOwn(explanations, selected) && (
        <div className="mt-2 border-t border-line pt-2 text-muted">
          <p>{explanations[selected]}</p>
          {selected === "w13_weight" && <p className="font-mono">Gate: g = W1 x + b1<br />Up: u = W3 x + b3</p>}
          {selected === "w2_weight" && <p className="font-mono">Output: y = W2 z + b2</p>}
        </div>
      )}
    </div>
  );
}
