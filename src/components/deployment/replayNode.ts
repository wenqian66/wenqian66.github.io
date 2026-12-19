export const replayNode = "dsrs-naboo-worker-a100-04";

export function replayNodeText(text: string): string {
  return text.replaceAll("offline-a100-node", replayNode);
}
