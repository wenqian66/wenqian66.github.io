// Deployment-mode note for the loaded model. The mode comes only from the
// service response (`model.deployment_mode`); nothing here infers it from the
// model name or architecture.
import type { ModelInfo } from "./fitApi";

export const TEXT_ONLY_NOTE =
  "Text-only mode: vision and audio inputs are disabled; checkpoint weights are estimated conservatively.";

/** The note to show for this model, or null when the service reported no text-only mode. */
export function deploymentModeNote(model: Pick<ModelInfo, "deployment_mode"> | null | undefined): string | null {
  return model?.deployment_mode === "language_model_only" ? TEXT_ONLY_NOTE : null;
}
