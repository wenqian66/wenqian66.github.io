import type { ReactNode, KeyboardEvent } from "react";
import { formatBytes } from "../../../lib/format";

/*
 * Shared pieces for the calculation canvases. The canvases draw values the
 * service returned; these helpers only lay out, select and format them.
 */

export interface Detail {
  title: string;
  /** One plain sentence: what the object is. */
  meaning: string;
  /** Returned inputs and intermediates, with units. */
  values?: [string, ReactNode][];
  /** The calculation step, written with the returned values substituted. */
  step?: ReactNode;
  /** Estimator function or record the value comes from. */
  source?: string;
  tone?: "warn" | "muted";
}

export function DetailPanel({ detail, accent }: { detail: Detail | null; accent: string }) {
  return (
    <div aria-live="polite" className="min-w-0">
      {detail ? (
        <div className="rounded border-l-4 bg-canvas/70 p-3 text-sm" style={{ borderLeftColor: accent }}>
          <p className="font-semibold">{detail.title}</p>
          <p className={`mt-1 ${detail.tone === "warn" ? "text-warn" : "text-muted"}`}>{detail.meaning}</p>
          {detail.values && detail.values.length > 0 && (
            <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
              {detail.values.map(([label, value]) => (
                <div key={label} className="contents">
                  <dt className="text-muted">{label}</dt>
                  <dd className="text-right font-mono tabular-nums">{value}</dd>
                </div>
              ))}
            </dl>
          )}
          {detail.step && <div className="mt-2 rounded bg-panel px-2 py-1.5 font-mono text-xs leading-relaxed">{detail.step}</div>}
          {detail.source && <p className="mt-2 font-mono text-[11px] text-muted">{detail.source}</p>}
        </div>
      ) : (
        <p className="text-xs text-muted">Select a shape to see its values and calculation step.</p>
      )}
    </div>
  );
}

/** Keyboard and pointer activation for an SVG group acting as a toggle button. */
export function svgButton(label: string, pressed: boolean, onSelect: () => void) {
  return {
    role: "button",
    tabIndex: 0,
    "aria-pressed": pressed,
    "aria-label": label,
    onClick: onSelect,
    onKeyDown: (event: KeyboardEvent) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        onSelect();
      }
    },
    className: "cursor-pointer outline-none focus-visible:[&>.focus-ring]:opacity-100",
  } as const;
}

/** Invisible-until-focused ring for an SVG button group. */
export function FocusRing({ x, y, w, h }: { x: number; y: number; w: number; h: number }) {
  return (
    <rect
      className="focus-ring opacity-0"
      x={x - 3}
      y={y - 3}
      width={w + 6}
      height={h + 6}
      rx={4}
      fill="none"
      stroke="var(--color-accent)"
      strokeWidth={2}
    />
  );
}

/** "was X" marker for a value that differs from the previous comparable response. */
export function Was({ before, after }: { before: number | null | undefined; after: number | null | undefined }) {
  if (before === undefined || before === after) return null;
  return <span className="ml-1 rounded bg-accent-soft px-1 text-[11px] text-accent">was {formatBytes(before ?? null)}</span>;
}

export function wasText(before: number | null | undefined, after: number | null | undefined, format: (v: number) => string) {
  if (before === undefined || before === null || before === after) return "";
  return `was ${format(before)}`;
}

export function CanvasFrame({
  title,
  branch,
  children,
  caption,
}: {
  title: string;
  /** The estimator branch that produced this component, as returned. */
  branch: ReactNode;
  children: ReactNode;
  caption?: ReactNode;
}) {
  return (
    <figure className="min-w-0">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <figcaption className="text-sm font-semibold">{title}</figcaption>
        <span className="font-mono text-[11px] text-muted">{branch}</span>
      </div>
      <div className="mt-2">{children}</div>
      {caption && <p className="mt-2 text-xs text-muted">{caption}</p>}
    </figure>
  );
}

const FFN_LABEL: Record<string, string> = {
  dense_gated: "Dense gated",
  dense_non_gated: "Dense",
  moe: "Mixture of experts",
  none: "None",
  unknown: "Not identified",
};

/** One cell per layer, shaded by the feed-forward type in the layer descriptors. */
export function FfnStrip({ variants, layers, accent }: {
  variants: { ffn: { type: string; num_experts?: number | null; top_k?: number | null }; layer_ranges: [number, number][] }[];
  layers: number;
  accent: string;
}) {
  const types = Array.from(new Set(variants.map((variant) => variant.ffn.type)));
  const owner: (string | null)[] = Array.from({ length: layers }, () => null);
  for (const variant of variants) for (const [a, b] of variant.layer_ranges) for (let i = a; i <= b && i < layers; i += 1) owner[i] = variant.ffn.type;
  const tone = (type: string | null) => (type === null ? 0 : 1 - types.indexOf(type) * 0.45);
  return (
    <div>
      <div className="grid gap-[2px]" style={{ gridTemplateColumns: `repeat(${Math.min(layers, 48)}, minmax(0, 1fr))` }} aria-hidden="true">
        {owner.map((type, index) => (
          <span key={index} className="h-2.5 rounded-[2px]" style={{ background: type === null ? "var(--color-line)" : accent, opacity: tone(type) || 1 }} />
        ))}
      </div>
      <p className="mt-1 text-[11px] text-muted">
        Feed-forward by layer: {types.map((type) => {
          const count = owner.filter((item) => item === type).length;
          const moe = variants.find((variant) => variant.ffn.type === type && type === "moe")?.ffn;
          return `${FFN_LABEL[type] ?? type} ×${count}${moe ? ` (${moe.num_experts} experts, top ${moe.top_k})` : ""}`;
        }).join(" · ")}
      </p>
    </div>
  );
}

/** A compact stack: one foreground sheet, a few back outlines, and a counter. */
export function Stack({
  label,
  index,
  count,
  onChange,
  title,
  children,
  note,
}: {
  label: string;
  index: number;
  count: number;
  onChange: (index: number) => void;
  title: ReactNode;
  children: ReactNode;
  note?: ReactNode;
}) {
  const backs = Math.min(2, Math.max(0, count - 1));
  return (
    <div className="min-w-0">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs text-muted">{label}</span>
        <span className="flex items-center gap-1">
          <button type="button" aria-label={`Previous ${label.toLowerCase()}`} disabled={index <= 0}
            onClick={() => onChange(index - 1)}
            className="grid h-8 w-8 place-items-center rounded border border-line disabled:opacity-40">‹</button>
          <span className="min-w-16 text-center text-xs tabular-nums" aria-live="polite">{index + 1} of {count}</span>
          <button type="button" aria-label={`Next ${label.toLowerCase()}`} disabled={index >= count - 1}
            onClick={() => onChange(index + 1)}
            className="grid h-8 w-8 place-items-center rounded border border-line disabled:opacity-40">›</button>
        </span>
      </div>
      <div className="relative mt-2" style={{ paddingTop: backs * 5, paddingLeft: backs * 5 }}>
        {Array.from({ length: backs }, (_, i) => (
          <div key={i} aria-hidden="true" className="absolute rounded-lg border border-line bg-panel"
            style={{ top: i * 5, left: i * 5, right: (backs - i) * 5, bottom: (backs - i) * 5 }} />
        ))}
        <div className="relative rounded-lg border border-line bg-panel p-3 shadow-sm">
          <div className="text-sm font-semibold">{title}</div>
          <div className="mt-2">{children}</div>
        </div>
      </div>
      {note && <p className="mt-1 text-[11px] text-muted">{note}</p>}
    </div>
  );
}

/** Show a returned number, or say it was not returned. Real zeros stay zeros. */
export function shown(value: number | null | undefined, format: (v: number) => string): string {
  return typeof value === "number" ? format(value) : "not returned";
}
