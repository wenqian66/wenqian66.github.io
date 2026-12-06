const GIB = 1024 ** 3;
const MIB = 1024 ** 2;
const KIB = 1024;

/** Human-readable binary size. Never invents a value for null. */
export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "Unknown";
  const sign = bytes < 0 ? "−" : "";
  const value = Math.abs(bytes);
  if (value >= 0.01 * GIB) return `${sign}${(value / GIB).toFixed(2)} GiB`;
  if (value >= MIB) return `${sign}${(value / MIB).toFixed(1)} MiB`;
  if (value >= KIB) return `${sign}${(value / KIB).toFixed(1)} KiB`;
  return `${sign}${value} B`;
}

export function formatGiB(bytes: number): string {
  return `${(bytes / GIB).toFixed(2)} GiB`;
}

export function formatInt(value: number): string {
  return value.toLocaleString("en-US");
}

export function humanize(identifier: string): string {
  const text = identifier.replace(/_/g, " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function displayValue(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "number") return formatInt(value);
  if (Array.isArray(value)) {
    if (!value.length) return "none";
    // Objects inside an array are rendered field by field, never coerced to
    // "[object Object]"; entries are separated so they stay distinguishable.
    const structured = value.some((item) => typeof item === "object" && item !== null);
    return value.map((item) => (structured ? `(${displayValue(item)})` : displayValue(item))).join(structured ? " " : ", ");
  }
  if (typeof value === "object") {
    if (Object.keys(value as Record<string, unknown>).length === 0) return "none";
    return Object.entries(value as Record<string, unknown>)
      .map(([key, item]) => `${key}: ${displayValue(item)}`)
      .join(" · ");
  }
  return String(value);
}

export const SOURCE_LABELS: Record<string, string> = {
  user_explicit: "You entered",
  auto: "Resolved by engine rules",
  version_default: "Engine image default",
  fixed_profile: "Fixed by this profile",
  formula: "Formula",
  historical: "Measurement history",
};

export function sourceLabel(source: string | null): string {
  if (!source) return "Not resolved";
  return SOURCE_LABELS[source] ?? humanize(source);
}

/** Like formatBytes, but values under 1 GiB stay in MiB/KiB so small rules are readable. */
export function formatBytesFine(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "Unknown";
  if (Math.abs(bytes) >= GIB) return formatBytes(bytes);
  if (Math.abs(bytes) >= MIB) return `${bytes < 0 ? "−" : ""}${(Math.abs(bytes) / MIB).toFixed(1)} MiB`;
  return formatBytes(bytes);
}
