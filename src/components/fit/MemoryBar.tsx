import type { Component } from "../../lib/fitApi";
import { formatBytes } from "../../lib/format";
import { COMPONENT_COLORS, type ComponentKey } from "../../lib/presentation";

interface Props {
  components: Component[];
  availableBytes: number;
  selected: ComponentKey | null;
  onSelect: (key: ComponentKey) => void;
}

/**
 * Stacked bar of numeric components only, on a scale that holds both the
 * modeled sum and the user's budget. Unknown components get no width, and the
 * rest of the track is left unlabelled: the total is partial, so it is not
 * free memory. Segments are a pointer shortcut only; the component list is the
 * accessible way to select a component.
 */
export default function MemoryBar({ components, availableBytes, selected, onSelect }: Props) {
  const numeric = components.filter((item) => item.value_bytes !== null);
  const modeled = numeric.reduce((sum, item) => sum + (item.value_bytes ?? 0), 0);
  const scale = Math.max(modeled, availableBytes);
  if (scale <= 0) return null;
  const budgetLeft = Math.min(100, (availableBytes / scale) * 100);

  return (
    <figure className="mt-5">
      <div className="relative h-6 w-full rounded bg-line/60" aria-hidden="true">
        <div className="flex h-full overflow-hidden rounded">
          {numeric.map((item) => {
            const width = ((item.value_bytes ?? 0) / scale) * 100;
            return (
              <button
                key={item.key}
                type="button"
                tabIndex={-1}
                onClick={() => onSelect(item.key)}
                className={`h-full shrink-0 transition-opacity ${
                  selected && selected !== item.key ? "opacity-40" : ""
                }`}
                style={{ width: `${width}%`, background: COMPONENT_COLORS[item.key] }}
              />
            );
          })}
        </div>
        <div className="absolute -inset-y-1 w-0.5 bg-ink" style={{ left: `calc(${budgetLeft}% - 1px)` }} />
      </div>
      <figcaption className="mt-1.5 text-xs text-muted">
        <span className="mr-1.5 inline-block h-3 w-0.5 translate-y-0.5 bg-ink" aria-hidden="true" />
        The line marks your budget ({formatBytes(availableBytes)}). Colored bars are modeled components only.
      </figcaption>
    </figure>
  );
}
