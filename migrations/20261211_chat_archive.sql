-- Apply before deploying the manual Ask / Oral Exam archive.
-- Additive only; no existing conversations are imported or changed.
BEGIN;
SET LOCAL lock_timeout = '5s';
CREATE TABLE IF NOT EXISTS public.chat_archives (
    id uuid PRIMARY KEY,
    project_id uuid NOT NULL REFERENCES public.projects(id) ON DELETE CASCADE,
    activity text NOT NULL CHECK (activity IN ('ask', 'oral_exam')),
    title text NOT NULL CHECK (length(title) BETWEEN 1 AND 200),
    subject text NOT NULL DEFAULT '',
    messages jsonb NOT NULL CHECK (jsonb_typeof(messages) = 'array'),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS chat_archives_project_updated_idx
    ON public.chat_archives(project_id, updated_at DESC, id);
ALTER TABLE public.chat_archives ENABLE ROW LEVEL SECURITY;
-- Access only through authenticated backend routes with project ownership checks.
REVOKE ALL ON public.chat_archives FROM anon, authenticated;
COMMIT;
