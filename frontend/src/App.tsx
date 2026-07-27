import { useState } from "react";

import { BatchWorkspace } from "./components/BatchWorkspace";
import { SchemeResult } from "./components/SchemeResult";
import { UploadPanel } from "./components/UploadPanel";
import { processMarkingScheme } from "./lib/api";
import type { MarkingSchemeResponse } from "./types";

const moduleContent = {
  schemes: {
    eyebrow: "Marking-scheme intelligence",
    title: "Turn printed marking rules into structured examiner data.",
    description:
      "Test the first AI Examiner pipeline before student scripts enter the workflow. Every extracted question stays linked to its source paper.",
    pipeline: ["PDF pages", "Layout extraction", "Validated JSON", "SQLite"],
  },
  batches: {
    eyebrow: "Student script processing",
    title: "Queue each student exam as an independent grading job.",
    description:
      "Capture the class context once, validate every labelled student file, and follow complete-paper vision grading, review, report drafting, and live API cost.",
    pipeline: [
      "Student profiles",
      "Complete paper pages",
      "Terra \u2192 selective Sol",
      "Report JSON + cost",
    ],
  },
} as const;

type ActiveModule = keyof typeof moduleContent;

export function App() {
  const [activeModule, setActiveModule] = useState<ActiveModule>("schemes");
  const [isProcessing, setIsProcessing] = useState(false);
  const [result, setResult] = useState<MarkingSchemeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const content = moduleContent[activeModule];

  async function handleProcess(paperNumber: string, file: File) {
    setIsProcessing(true);
    setError(null);
    setResult(null);
    try {
      setResult(await processMarkingScheme(paperNumber, file));
    } catch (caughtError) {
      setError(caughtError instanceof Error ? caughtError.message : "Processing failed unexpectedly.");
    } finally {
      setIsProcessing(false);
    }
  }

  return (
    <div className="app-shell">
      <header className="site-header">
        <a className="brand" href="#top" aria-label="AI Examiner home">
          <span className="brand-mark" aria-hidden="true">AE</span>
          <span>
            <strong>AI Examiner</strong>
            <small>School assessment workspace</small>
          </span>
        </a>
        <span className="environment-badge"><i /> Local module test</span>
      </header>

      <main id="top">
        <nav className="module-tabs" aria-label="AI Examiner modules">
          <button
            type="button"
            className={activeModule === "schemes" ? "active" : ""}
            aria-pressed={activeModule === "schemes"}
            onClick={() => setActiveModule("schemes")}
          >
            <span>01</span>
            Marking schemes
          </button>
          <button
            type="button"
            className={activeModule === "batches" ? "active" : ""}
            aria-pressed={activeModule === "batches"}
            onClick={() => setActiveModule("batches")}
          >
            <span>02</span>
            Student grading
          </button>
        </nav>

        <section className="hero">
          <p className="eyebrow">{content.eyebrow}</p>
          <h1>{content.title}</h1>
          <p className="hero-copy">{content.description}</p>
          <ol className="pipeline" aria-label="Processing pipeline">
            {content.pipeline.map((step, index) => (
              <li key={step}>
                <span>{String(index + 1).padStart(2, "0")}</span>
                {step}
              </li>
            ))}
          </ol>
        </section>

        <section hidden={activeModule !== "schemes"} aria-label="Marking scheme module">
          <div className="workspace">
            <UploadPanel isProcessing={isProcessing} onSubmit={handleProcess} />

            {error && (
              <div className="error-panel" role="alert">
                <strong>Processing could not complete</strong>
                <p>{error}</p>
              </div>
            )}

            {result ? (
              <SchemeResult result={result} />
            ) : (
              <aside className="empty-state" aria-label="Waiting for a marking scheme">
                <span aria-hidden="true">{"{ }"}</span>
                <h2>Structured output will appear here</h2>
                <p>Question numbers, expected responses, criteria, and marks will be shown as JSON.</p>
              </aside>
            )}
          </div>
        </section>

        <section hidden={activeModule !== "batches"} aria-label="Student grading module">
          <BatchWorkspace />
        </section>
      </main>

      <footer>
        <span>AI Examiner · Source-of-truth modules 01–02</span>
        <span>Temporary local storage</span>
      </footer>
    </div>
  );
}
