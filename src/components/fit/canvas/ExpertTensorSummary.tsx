import type { ExpertLayout, ExpertTensor } from "../../../lib/fitApi";
import { formatInt } from "../../../lib/format";

function isCount(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function product(factors: (number | null | undefined)[]) {
  if (!factors.length || !factors.every(isCount)) return null;
  const bytes = factors.reduce((total, factor) => total * factor, 1);
  return isCount(bytes) ? bytes : null;
}

function amount(bytes: number) {
  if (bytes < 1024 ** 2) return formatInt(bytes) + " B";
  const inGiB = bytes >= 1024 ** 3;
  const value = bytes / (inGiB ? 1024 ** 3 : 1024 ** 2);
  return value.toLocaleString("en-US", { maximumFractionDigits: 9 }) + (inGiB ? " GiB" : " MiB");
}

function Subtotal({ label, bytes, formula, exact = false }: {
  label: string; bytes: number | null; formula?: string; exact?: boolean;
}) {
  return (
    <div className="rounded border border-line bg-panel px-3 py-2 text-xs">
      <p>{label}</p>
      <p className="mt-1 font-mono text-sm" title={bytes === null ? undefined : formatInt(bytes) + " B"}>
        {bytes === null ? "Not available" : exact ? formatInt(bytes) + " B" : amount(bytes)}
      </p>
      {formula && <p className="mt-1 text-muted">{formula}</p>}
    </div>
  );
}

export default function ExpertTensorSummary({ record, layout }: { record: ExpertTensor; layout: ExpertLayout }) {
  const shape = record.shape?.slice(1) ?? [];
  const expert = shape.length ? product([...shape, record.bytes_per_element]) : null;
  const experts = layout.num_experts;
  const layers = layout.num_layers;
  const sameScope = record.shape?.[0] === experts;
  const derivedLayer = sameScope ? product([expert, experts]) : null;
  const layer = isCount(record.bytes) ? record.bytes : derivedLayer;
  const all = product([layer, layers]);
  return (
    <aside aria-label="Selected tensor subtotals" className="space-y-2">
      <h3 className="break-all text-sm font-semibold">Selected: {record.name}</h3>
      <Subtotal label="One expert" bytes={expert} exact
        formula={expert !== null ? [...shape, record.bytes_per_element].map(formatInt).join(" × ") + " B" : undefined} />
      <Subtotal label="One layer" bytes={layer}
        formula={expert !== null && experts !== null && derivedLayer !== null && layer === derivedLayer ? `${formatInt(expert)} B × ${formatInt(experts)} experts` : undefined} />
      <Subtotal label="All applicable layers" bytes={all}
        formula={all !== null && layer !== null && layers !== null ? `${amount(layer)} × ${formatInt(layers)} layers` : undefined} />
      <p className="text-[11px] text-muted">Selected tensor only.</p>
    </aside>
  );
}
