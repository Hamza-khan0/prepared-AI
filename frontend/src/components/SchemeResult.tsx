import { useState } from "react";

import type { MarkingSchemeResponse } from "../types";

interface SchemeResultProps {
  result: MarkingSchemeResponse;
}

export function SchemeResult({ result }: SchemeResultProps) {
  const [copied, setCopied] = useState(false);
  const scheme = result.structured_scheme;
  const json = JSON.stringify(scheme, null, 2);

  async function copyJson() {
    await navigator.clipboard.writeText(json);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  }

  if (!scheme) {
    return (
      <section className="result-card" aria-live="polite">
        <h2>No structured result is available</h2>
      </section>
    );
  }

  const metadata = scheme.document_metadata ?? {};
  const identityLine = [metadata.board, metadata.qualification, metadata.subject, metadata.series]
    .filter(Boolean)
    .join(" · ");
  const markingRowCount = scheme.questions.reduce(
    (count, question) => count + question.criteria.length,
    0,
  );

  return (
    <section className="result-card" aria-labelledby="result-title">
      <div className="result-heading">
        <div>
          <span className={scheme.validation.is_valid ? "success-label" : "review-label"}>
            <span aria-hidden="true">{scheme.validation.is_valid ? "✓" : "!"}</span>
            {scheme.validation.is_valid ? "Validated and saved" : "Saved for review"}
          </span>
          <h2 id="result-title">{scheme.paper_number}</h2>
          <p>{identityLine || `Upload reference ${result.paper_number}`}</p>
          <small className="version-line">
            Version {result.version} · {result.page_count} page{result.page_count === 1 ? "" : "s"} processed
          </small>
        </div>
        <div className="score-block">
          <strong>{scheme.total_questions ?? scheme.questions.length}</strong>
          <span>questions found</span>
        </div>
      </div>

      <dl className="result-stats">
        <div>
          <dt>Detected total</dt>
          <dd>{scheme.maximum_marks !== null ? `${scheme.maximum_marks} marks` : "Review"}</dd>
        </div>
        <div>
          <dt>Structure</dt>
          <dd>{scheme.validation.is_valid ? "Valid" : "Needs review"}</dd>
        </div>
        <div>
          <dt>Question marks</dt>
          <dd>{scheme.validation.all_question_marks_detected ? "Complete" : "Incomplete"}</dd>
        </div>
      </dl>

      {scheme.validation.warnings.length > 0 && (
        <div className="warning-panel" role="status">
          <strong>Extraction checks</strong>
          <ul>
            {scheme.validation.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="question-section">
        <div className="section-heading">
          <div>
            <span>Recovered structure</span>
            <h3>Question marking schemes</h3>
          </div>
          <small>{markingRowCount} marking rows</small>
        </div>
        <div className="question-list">
          {scheme.questions.map((question) => (
            <details key={question.question_id} className="question-item">
              <summary>
                <span>Question {question.question_number}</span>
                <strong>{question.maximum_marks ?? "—"} marks</strong>
              </summary>
              <div className="criteria-list">
                {question.criteria.map((criterion) => (
                  <article key={criterion.criterion_id} className="criterion-row">
                    <div className="criterion-main">
                      <span>{criterion.question_reference || `Page ${criterion.source_page}`}</span>
                      <p>{criterion.description}</p>
                      {criterion.examiner_notes && (
                        <small>Examiner notes: {criterion.examiner_notes}</small>
                      )}
                    </div>
                    <strong>{criterion.marks ?? "—"}</strong>
                  </article>
                ))}
              </div>
            </details>
          ))}
        </div>
      </div>

      <div className="json-panel">
        <div className="json-toolbar">
          <div>
            <span className="dot dot-red" />
            <span className="dot dot-yellow" />
            <span className="dot dot-green" />
            <span className="json-filename">marking-scheme.json</span>
          </div>
          <button type="button" onClick={copyJson}>{copied ? "Copied" : "Copy JSON"}</button>
        </div>
        <pre tabIndex={0}><code>{json}</code></pre>
      </div>
    </section>
  );
}
