import { useId, useState, type FormEvent } from "react";

interface UploadPanelProps {
  isProcessing: boolean;
  onSubmit: (paperNumber: string, file: File) => Promise<void>;
}

export function UploadPanel({ isProcessing, onSubmit }: UploadPanelProps) {
  const paperNumberId = useId();
  const fileId = useId();
  const [paperNumber, setPaperNumber] = useState("");
  const [file, setFile] = useState<File | null>(null);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || !paperNumber.trim()) return;
    await onSubmit(paperNumber.trim(), file);
  }

  return (
    <section className="upload-card" aria-labelledby="upload-title">
      <div className="card-heading">
        <span className="step-label">Module 01</span>
        <h2 id="upload-title">Ingest a marking scheme</h2>
        <p>
          Upload a printed marking-scheme PDF. The backend preserves native tables when available,
          uses OCR only for scans, and stores validated JSON against the paper number.
        </p>
      </div>

      <form onSubmit={handleSubmit}>
        <div className="field-group">
          <label htmlFor={paperNumberId}>Paper number</label>
          <input
            id={paperNumberId}
            name="paperNumber"
            value={paperNumber}
            onChange={(event) => setPaperNumber(event.target.value)}
            placeholder="e.g. 4PH1/2PR"
            autoComplete="off"
            disabled={isProcessing}
            required
          />
          <span>Letters, numbers, dots, colons, slashes, dashes, and underscores.</span>
        </div>

        <div className="field-group">
          <label htmlFor={fileId}>Printed marking scheme</label>
          <label className={`file-picker ${file ? "has-file" : ""}`} htmlFor={fileId}>
            <input
              id={fileId}
              name="file"
              type="file"
              accept="application/pdf,.pdf"
              onChange={(event) => setFile(event.target.files?.[0] ?? null)}
              disabled={isProcessing}
              required
            />
            <span className="file-mark" aria-hidden="true">PDF</span>
            <span className="file-copy">
              <strong>{file ? file.name : "Choose a PDF file"}</strong>
              <small>
                {file
                  ? `${(file.size / (1024 * 1024)).toFixed(2)} MB selected`
                  : "Maximum configured size: 50 MB"}
              </small>
            </span>
            <span className="browse-label">Browse</span>
          </label>
        </div>

        <button
          className="primary-button"
          type="submit"
          disabled={isProcessing || !file || !paperNumber.trim()}
        >
          {isProcessing ? (
            <>
              <span className="spinner" aria-hidden="true" />
              Extracting paper structure…
            </>
          ) : (
            "Process marking scheme"
          )}
        </button>
      </form>

      {isProcessing && (
        <p className="processing-note" role="status">
          Digital PDFs use their embedded layout. Image-only scans load the configured OCR model and may take longer.
        </p>
      )}
    </section>
  );
}
