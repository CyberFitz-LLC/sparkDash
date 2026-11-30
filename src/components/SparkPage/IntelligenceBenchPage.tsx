import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import { IntelligenceDialog } from "./IntelligenceDialog";
import { BENCH_SPARK_KEY } from "../bench/benchCatalog";

/**
 * Intelligence (MMLU-Pro / GPQA) as a 2.91 bench page, beside Quality.
 * The dialog already has the full UI; in page variant it drops the modal chrome.
 */
export function IntelligenceBenchPage() {
  const { t } = useTranslation("benchmarks");
  const sparkId = useMemo(() => {
    try {
      return sessionStorage.getItem(BENCH_SPARK_KEY) || "";
    } catch {
      return "";
    }
  }, []);

  // Port and model are optional: the dialog lets the operator pick them,
  // and start() reads them from the form / request body.
  const llmPort = 8888;
  const modelId = null;

  if (!sparkId) {
    return <p className="compare-note">{t("catalog.intelligence.needSpark")}</p>;
  }

  return (
    <IntelligenceDialog
      open
      variant="page"
      onClose={() => {
        window.dispatchEvent(new CustomEvent("sparkdash:navigate", { detail: { id: sparkId } }));
      }}
      sparkId={sparkId}
      llmPort={llmPort}
      modelId={modelId}
    />
  );
}
