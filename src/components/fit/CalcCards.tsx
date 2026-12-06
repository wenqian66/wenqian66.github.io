import { Fragment } from "react";

export interface CardSpec {
  id: string;
  title: string;
  value: string;
  sub?: string;
  tone?: "warn";
  /** The final card: the estimator's own result. */
  result?: boolean;
}

/**
 * A short sequence of selectable calculation cards. Each card is an ordinary
 * toggle button, so it works with keyboard, touch and screen readers.
 */
export function CardRow({
  label,
  cards,
  selected,
  onSelect,
}: {
  label: string;
  cards: CardSpec[];
  selected: string | null;
  onSelect: (id: string | null) => void;
}) {
  return (
    <div role="group" aria-label={label} className="grid grid-cols-2 gap-2 sm:flex sm:items-stretch sm:gap-1">
      {cards.map((card, index) => (
        <Fragment key={card.id}>
          {index > 0 && (
            <span aria-hidden="true" className="hidden self-center px-0.5 text-muted sm:block">
              →
            </span>
          )}
          <button
            type="button"
            aria-pressed={selected === card.id}
            onClick={() => onSelect(selected === card.id ? null : card.id)}
            className={`min-h-11 min-w-0 flex-1 rounded border px-3 py-2 text-left transition-colors ${
              selected === card.id
                ? "border-accent bg-accent-soft"
                : card.result
                  ? "border-ink/40 hover:border-accent"
                  : "border-line hover:border-accent"
            }`}
          >
            <span className="block text-xs text-muted">{card.title}</span>
            <span className={`block font-semibold tabular-nums ${card.tone === "warn" ? "text-warn" : ""}`}>
              {card.value}
            </span>
            {card.sub && <span className="block text-xs text-muted">{card.sub}</span>}
          </button>
        </Fragment>
      ))}
    </div>
  );
}

export function StatusPill({ status, label }: { status: string; label?: string }) {
  const tone =
    status === "not_modeled" || status === "unsupported"
      ? "bg-warn-soft text-warn"
      : status === "not_applicable"
        ? "bg-line/60 text-muted"
        : "bg-accent-soft text-ink";
  return (
    <span className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${tone}`}>
      {label ?? status.replace(/_/g, " ")}
    </span>
  );
}
