export interface ValidationResult {
  is_valid: boolean;
  question_numbers_unique: boolean;
  question_sequence_complete?: boolean;
  all_question_marks_detected: boolean;
  question_totals_sum?: number | null;
  warnings: string[];
}

export interface DocumentMetadata {
  document_type?: string | null;
  board?: string | null;
  qualification?: string | null;
  subject?: string | null;
  specification_code?: string | null;
  paper?: string | null;
  paper_code?: string | null;
  series?: string | null;
  question_paper_log_number?: string | null;
  publication_code?: string | null;
}

export interface MarkingCriterion {
  criterion_id: string;
  question_reference?: string | null;
  description: string;
  examiner_notes?: string | null;
  marks: number | null;
  marks_breakdown?: number[];
  accepted_alternatives: string[];
  evidence_type: string;
  source_page: number;
  requires_visual_reference?: boolean;
}

export interface MarkingQuestion {
  question_id: string;
  question_number: string;
  parent_question_id: string | null;
  question_prompt?: string | null;
  maximum_marks: number | null;
  expected_response: string | null;
  criteria: MarkingCriterion[];
}

export interface StructuredScheme {
  schema_version: string;
  paper_number: string;
  upload_reference?: string;
  document_metadata?: DocumentMetadata;
  total_questions?: number;
  maximum_marks: number | null;
  maximum_marks_source?: string | null;
  questions: MarkingQuestion[];
  raw_page_count: number;
  validation: ValidationResult;
}

export interface MarkingSchemeResponse {
  id: string;
  paper_id: string;
  paper_number: string;
  version: number;
  status: string;
  source_filename: string;
  page_count: number;
  error_message: string | null;
  created_at: string;
  updated_at: string;
  structured_scheme: StructuredScheme | null;
}

export interface TeacherBatchInput {
  examBoard: string;
  gradeLevel: string;
  batchSize: number;
  teacherName: string;
  classSection: string;
  markingSchemeId: string;
}

export interface StudentUploadPreview {
  file: File;
  studentName: string | null;
  registrationNumber: string | null;
  error: string | null;
}

export interface BatchStudent {
  id: string;
  submission_id: string;
  student_name: string;
  registration_number: string;
  source_filename: string;
  status: string;
  current_stage?: string | null;
  error_message?: string | null;
  report_requires_review?: boolean | null;
  report_model_id?: string | null;
  report_id?: string | null;
  report_status?: string | null;
  report_page_count?: number | null;
  report_file_size_bytes?: number | null;
  report_error_message?: string | null;
  report_download_url?: string | null;
  created_at?: string;
  updated_at?: string;
}

export interface ProviderBatchStatus {
  id: string;
  status: string;
  provider_batch_id?: string | null;
  prompt_version?: string | null;
  model_id?: string | null;
  run_number: number;
  error_code?: string | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
}

export interface BatchCostSummary {
  currency: "PKR";
  calculation_status:
    | "awaiting_submission"
    | "awaiting_provider_usage"
    | "live"
    | "final"
    | "usage_unavailable"
    | "configuration_error";
  is_estimate: boolean;
  usd_to_pkr: number | null;
  total_usd: number;
  total_pkr: number;
  input_tokens: number;
  cached_input_tokens: number;
  cache_write_tokens: number;
  output_tokens: number;
  total_tokens: number;
  models: Array<{
    model_id: string;
    input_tokens: number;
    cached_input_tokens: number;
    cache_write_tokens: number;
    output_tokens: number;
    total_tokens: number;
    cost_usd: number;
    cost_pkr: number;
  }>;
  unpriced_models: string[];
  pricing_basis: string;
}

export interface BatchResponse {
  id: string;
  status: string;
  teacher_name: string;
  exam_board: string;
  grade_level: string;
  class_section: string;
  batch_size: number;
  marking_scheme_id: string;
  prompt_version?: string | null;
  grading_policy?: {
    policy_version: string;
    prompt_version: string;
    primary_model: string;
    primary_reasoning_effort: string;
    review_model: string;
    review_reasoning_effort: string;
    image_detail: string;
    medium_confidence_count: number;
    maximum_quality_escalations: number;
  } | null;
  students: BatchStudent[];
  cost_summary: BatchCostSummary;
  provider_batches?: ProviderBatchStatus[];
  error_message?: string | null;
  created_at: string;
  updated_at: string;
}
