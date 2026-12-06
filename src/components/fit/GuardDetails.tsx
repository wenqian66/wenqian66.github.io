import type { GuardInfo } from "../../lib/fitApi";
import { displayValue, humanize } from "../../lib/format";

/**
 * The service guard behind an error response, as the service describes it.
 * The service does not report which components would be estimable without
 * the guard (that needs the estimator to run past it), so nothing is implied.
 */
export default function GuardDetails({ guard }: { guard?: GuardInfo }) {
  if (!guard) return null;
  const detail = Object.entries(guard.detail ?? {});
  return (
    <div className="mt-2 rounded border border-line bg-panel/60 px-2 py-1.5 text-xs">
      <p>
        <span className="text-muted">Blocked by guard </span>
        <span className="font-mono">{guard.guard}</span>
        {guard.location && <span className="text-muted"> ({guard.location})</span>}
      </p>
      {/* The condition is the guard's fixed rule text (the same for every
          model); only `detail` carries values from this model. The error
          message is shown by the surrounding error box, so it is not repeated. */}
      <p className="mt-0.5">
        <span className="text-muted">General rule: </span>
        {guard.condition}
      </p>
      {detail.length > 0 && (
        <div className="mt-0.5">
          <p className="text-muted">This model:</p>
          <ul className="pl-3 text-muted">
            {detail.map(([key, value]) => (
              <li key={key}>
                {humanize(key)}: <span className="font-mono">{displayValue(value)}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
