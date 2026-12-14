# Document suitability filter

Apply migrations/20261214_document_suitability.sql before enabling
DOUNO_DOCUMENT_SUITABILITY=1. The filter defaults to disabled for rollout.
Deploy both backend and frontend so ignored files have an explicit notice.

The review runs after acquisition/role loading and before taxonomy discovery.
It reviews all extracted document chunks (not only teaching chunks). One AI
request is made for documents whose serialized text is at most 60,000 characters.
Larger documents, empty extraction, low confidence, malformed output, invalid
citations and request failures continue through the existing pipeline.
This limit is a conservative bypass, not a document size rejection.

An insufficient decision requires confidence >=0.95 and exact excerpts from
at least two distinct chunks. This validates citation existence, not the model's
semantic judgement. Validate real PDFs before production enablement, including
speaker-dependent slides, substantive case studies, concise technical slides,
scans and mixed documents. No live model benchmark has been run for this change.

Ignored files remain stored. Their raw chunks are retained but chunk_role is set
to administrative to keep existing teaching retrieval from using them. Original
roles and assessment evidence are retained in documents.suitability_review.
Sibling documents continue independently; ignored files do not produce topics.
An all-ignored module has no topics and cannot enter study mode.
Existing ready files are not retroactively reviewed. Reprocessing ignored files
is not exposed; adding notes/a transcript is supported as a new document.
Turning off the flag stops future reviews but does not restore excluded documents.
Restoration requires a deliberate scoped restoration of saved original roles and
requeueing the document, before module study approval.

Log: DOCUMENT_SUITABILITY (project, document, decision, reason; no raw text).
