import { useId, useState } from "react";

export interface PipelineStep {
  title: string;
  summary: string;
  detail: string;
}

/** Selectable pipeline overview: short summaries, one detail panel at a time. */
export default function PipelineSteps({ steps }: { steps: PipelineStep[] }) {
  const [selected, setSelected] = useState<number | null>(null);
  const panelId = useId();
  const current = selected === null ? null : steps[selected];
  return (
    <div>
      <div role="group" aria-label="Pipeline steps" className="grid gap-2 sm:grid-cols-3">
        {steps.map((step, index) => (
          <button
            key={step.title}
            type="button"
            aria-pressed={selected === index}
            aria-controls={panelId}
            onClick={() => setSelected(selected === index ? null : index)}
            className={`min-h-11 rounded-lg border p-3 text-left transition-colors ${
              selected === index ? "border-accent bg-accent-soft" : "border-line bg-panel hover:border-accent"
            }`}
          >
            <span className="block text-xs text-muted">Step {index + 1}</span>
            <span className="block text-sm font-medium">{step.title}</span>
            <span className="mt-0.5 block text-xs text-muted">{step.summary}</span>
          </button>
        ))}
      </div>
      <div id={panelId} aria-live="polite">
        {current ? (
          <div className="mt-3 rounded-lg border border-line bg-panel p-4 text-sm">
            <p className="font-medium">{current.title}</p>
            <p className="mt-1 text-muted">{current.detail}</p>
          </div>
        ) : (
          <p className="mt-3 text-xs text-muted">Select a step for details.</p>
        )}
      </div>
    </div>
  );
}
