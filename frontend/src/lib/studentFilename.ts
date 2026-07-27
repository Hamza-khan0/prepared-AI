import type { StudentUploadPreview } from "../types";

const PDF_EXTENSION = /\.pdf$/i;
const LABELLED_FILENAME =
  /^(?<name>.+?)(?:\s+-\s+|\s+|_+)(?<registration>(?=[A-Za-z0-9-]*\d)[A-Za-z0-9][A-Za-z0-9-]{0,39})$/u;

function displayName(value: string): string {
  return value
    .replace(/_/g, " ")
    .replace(/\s+/g, " ")
    .replace(/^[ _-]+|[ _-]+$/g, "")
    .trim();
}

export function parseStudentPdf(file: File): StudentUploadPreview {
  if (!PDF_EXTENSION.test(file.name)) {
    return {
      file,
      studentName: null,
      registrationNumber: null,
      error: "Only PDF files are accepted.",
    };
  }

  if (file.size === 0) {
    return {
      file,
      studentName: null,
      registrationNumber: null,
      error: "The PDF is empty.",
    };
  }

  const stem = file.name.replace(PDF_EXTENSION, "").trim();
  const match = LABELLED_FILENAME.exec(stem);
  const studentName = displayName(match?.groups?.name ?? "");
  const registrationNumber = match?.groups?.registration?.trim().toUpperCase() ?? "";

  if (
    studentName.length < 2 ||
    !/\p{L}/u.test(studentName) ||
    !registrationNumber
  ) {
    return {
      file,
      studentName: null,
      registrationNumber: null,
      error: "Use “Student Name REGISTRATION.pdf”, for example “Aisha Student 10001.pdf”.",
    };
  }

  return {
    file,
    studentName,
    registrationNumber,
    error: null,
  };
}

export function validateStudentUploads(files: File[]): StudentUploadPreview[] {
  const previews = files.map(parseStudentPdf);
  const registrations = new Map<string, number>();

  for (const preview of previews) {
    if (!preview.registrationNumber) continue;
    const key = preview.registrationNumber.toLocaleUpperCase();
    registrations.set(key, (registrations.get(key) ?? 0) + 1);
  }

  return previews.map((preview) => {
    if (
      preview.registrationNumber &&
      (registrations.get(preview.registrationNumber.toLocaleUpperCase()) ?? 0) > 1
    ) {
      return {
        ...preview,
        error: `Registration ${preview.registrationNumber} appears more than once.`,
      };
    }
    return preview;
  });
}
