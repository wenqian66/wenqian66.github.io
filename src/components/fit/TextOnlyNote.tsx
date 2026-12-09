import type { ModelInfo } from "../../lib/fitApi";
import { deploymentModeNote } from "../../lib/deploymentMode";

/** Short informational note shown only when the service reports text-only mode. */
export default function TextOnlyNote({ model }: { model: Pick<ModelInfo, "deployment_mode"> }) {
  const note = deploymentModeNote(model);
  if (note === null) return null;
  return (
    <p role="note" aria-label="Deployment mode" className="mt-2 rounded border border-line bg-accent-soft px-2.5 py-1.5 text-xs text-ink">
      {note}
    </p>
  );
}
