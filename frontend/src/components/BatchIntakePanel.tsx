import { useId, useState, type ChangeEvent, type FormEvent } from "react";

import { validateStudentUploads } from "../lib/studentFilename";
import type {
  MarkingSchemeResponse,
  StudentUploadPreview,
  TeacherBatchInput,
} from "../types";

interface BatchIntakePanelProps {
  schemes: MarkingSchemeResponse[];
  schemesLoading: boolean;
  schemesError: string | null;
  isSubmitting: boolean;
  onRefreshSchemes: () => void;
  onSubmit: (input: TeacherBatchInput, files: File[]) => Promise<void>;
}

const INITIAL_INPUT: TeacherBatchInput = {
  examBoard: "",
  gradeLevel: "",
  batchSize: 1,
  teacherName: "",
  classSection: "",
  markingSchemeId: "",
};

export function BatchIntakePanel({
  schemes,
  schemesLoading,
  schemesError,
  isSubmitting,
  onRefreshSchemes,
  onSubmit,
}: BatchIntakePanelProps) {
  const teacherNameId = useId();
  const examBoardId = useId();
  const gradeLevelId = useId();
  const classSectionId = useId();
  const batchSizeId = useId();
  const markingSchemeId = useId();
  const filesId = useId();
  const fileHelpId = useId();
  const [input, setInput] = useState<TeacherBatchInput>(INITIAL_INPUT);
  const [previews, setPreviews] = useState<StudentUploadPreview[]>([]);

  const countMatches = previews.length === input.batchSize;
  const filesAreValid = previews.length > 0 && previews.every((preview) => !preview.error);
  const fieldsAreComplete = [
    input.teacherName,
    input.examBoard,
    input.gradeLevel,
    input.classSection,
    input.markingSchemeId,
  ].every((value) => value.trim().length > 0);
  const canSubmit = countMatches && filesAreValid && fieldsAreComplete && !isSubmitting;

  function handleFiles(event: ChangeEvent<HTMLInputElement>) {
    setPreviews(validateStudentUploads(Array.from(event.target.files ?? [])));
  }

  function updateInput<Key extends keyof TeacherBatchInput>(
    key: Key,
    value: TeacherBatchInput[Key],
  ) {
    setInput((current) => ({ ...current, [key]: value }));
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canSubmit) return;
    await onSubmit(input, previews.map((preview) => preview.file));
  }

  return (
    <section className="upload-card batch-intake-card" aria-labelledby="batch-intake-title">
      <div className="card-heading">
        <span className="step-label">Module 02</span>
        <h2 id="batch-intake-title">Create a student grading batch</h2>
        <p>
          Add the class context, choose its marking scheme, then select exactly one labelled PDF
          per student. Student profiles are read from the filenames before anything is queued.
        </p>
      </div>

      <form onSubmit={handleSubmit}>
        <div className="intake-grid">
          <div className="field-group">
            <label htmlFor={teacherNameId}>Teacher name</label>
            <input
              id={teacherNameId}
              value={input.teacherName}
              onChange={(event) => updateInput("teacherName", event.target.value)}
              placeholder="e.g. Ayesha Rahman"
              autoComplete="name"
              disabled={isSubmitting}
              required
            />
          </div>

          <div className="field-group">
            <label htmlFor={classSectionId}>Class section</label>
            <input
              id={classSectionId}
              value={input.classSection}
              onChange={(event) => updateInput("classSection", event.target.value)}
              placeholder="e.g. 10-B"
              autoComplete="off"
              disabled={isSubmitting}
              required
            />
          </div>

          <div className="field-group">
            <label htmlFor={examBoardId}>Exam board</label>
            <input
              id={examBoardId}
              value={input.examBoard}
              onChange={(event) => updateInput("examBoard", event.target.value)}
              placeholder="e.g. Pearson Edexcel"
              autoComplete="off"
              disabled={isSubmitting}
              required
            />
          </div>

          <div className="field-group">
            <label htmlFor={gradeLevelId}>Grade level</label>
            <input
              id={gradeLevelId}
              value={input.gradeLevel}
              onChange={(event) => updateInput("gradeLevel", event.target.value)}
              placeholder="e.g. IGCSE Year 11"
              autoComplete="off"
              disabled={isSubmitting}
              required
            />
          </div>

          <div className="field-group">
            <label htmlFor={batchSizeId}>Batch size</label>
            <input
              id={batchSizeId}
              type="number"
              min={1}
              max={100}
              value={input.batchSize}
              onChange={(event) =>
                updateInput(
                  "batchSize",
                  Math.min(100, Math.max(1, Number(event.target.value) || 1)),
                )
              }
              disabled={isSubmitting}
              required
            />
            <span>Choose from 1 to 100 student scripts.</span>
          </div>

          <div className="field-group">
            <div className="label-row">
              <label htmlFor={markingSchemeId}>Marking scheme</label>
              <button
                className="text-button"
                type="button"
                onClick={onRefreshSchemes}
                disabled={schemesLoading || isSubmitting}
              >
                {schemesLoading ? "Loading…" : "Refresh"}
              </button>
            </div>
            <select
              id={markingSchemeId}
              value={input.markingSchemeId}
              onChange={(event) => updateInput("markingSchemeId", event.target.value)}
              disabled={schemesLoading || isSubmitting}
              required
            >
              <option value="">Select a stored scheme</option>
              {schemes.map((scheme) => (
                <option
                  key={scheme.id}
                  value={scheme.id}
                  disabled={scheme.status !== "ready" || !scheme.structured_scheme}
                >
                  {scheme.paper_number} · version {scheme.version}
                  {scheme.status !== "ready" || !scheme.structured_scheme
                    ? " · unavailable"
                    : ""}
                </option>
              ))}
            </select>
            {schemesError && <span className="field-error">{schemesError}</span>}
          </div>
        </div>

        <div className="field-group student-files-field">
          <div className="label-row">
            <label htmlFor={filesId}>Labelled student PDFs</label>
            <span className={countMatches ? "count-badge complete" : "count-badge"}>
              {previews.length} / {input.batchSize}
            </span>
          </div>
          <label
            className={`file-picker multi-file-picker ${previews.length ? "has-file" : ""}`}
            htmlFor={filesId}
          >
            <input
              id={filesId}
              name="files"
              type="file"
              accept="application/pdf,.pdf"
              multiple
              onChange={handleFiles}
              aria-describedby={fileHelpId}
              disabled={isSubmitting}
              required
            />
            <span className="file-mark" aria-hidden="true">PDF</span>
            <span className="file-copy">
              <strong>
                {previews.length
                  ? `${previews.length} student PDF${previews.length === 1 ? "" : "s"} selected`
                  : `Choose ${input.batchSize} labelled PDF${input.batchSize === 1 ? "" : "s"}`}
              </strong>
              <small id={fileHelpId}>Format: Student Name REGISTRATION.pdf</small>
            </span>
            <span className="browse-label">Browse</span>
          </label>

          {previews.length > 0 && !countMatches && (
            <p className="inline-error" role="alert">
              Select exactly {input.batchSize} PDF{input.batchSize === 1 ? "" : "s"} for this batch.
            </p>
          )}
        </div>

        {previews.length > 0 && (
          <div className="student-preview" aria-label="Parsed student profiles">
            <div className="student-preview-heading">
              <strong>Filename check</strong>
              <span>{previews.filter((preview) => !preview.error).length} ready</span>
            </div>
            <ol>
              {previews.map((preview) => (
                <li
                  key={`${preview.file.name}-${preview.file.lastModified}`}
                  className={preview.error ? "invalid" : ""}
                >
                  <span className="student-order" aria-hidden="true">
                    {preview.error ? "!" : "✓"}
                  </span>
                  <span className="student-identity">
                    <strong>{preview.studentName ?? preview.file.name}</strong>
                    <small>
                      {preview.error
                        ? preview.error
                        : `Registration ${preview.registrationNumber}`}
                    </small>
                  </span>
                  <span className="file-size">
                    {(preview.file.size / (1024 * 1024)).toFixed(2)} MB
                  </span>
                </li>
              ))}
            </ol>
          </div>
        )}

        <button className="primary-button" type="submit" disabled={!canSubmit}>
          {isSubmitting ? (
            <>
              <span className="spinner" aria-hidden="true" />
              Creating batch…
            </>
          ) : (
            `Queue ${input.batchSize} student${input.batchSize === 1 ? "" : "s"}`
          )}
        </button>
      </form>
    </section>
  );
}
