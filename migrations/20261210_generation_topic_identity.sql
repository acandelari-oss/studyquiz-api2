-- Apply BEFORE deploying the backend that writes topic_id.
-- Additive migration: existing material and topic labels are preserved.
-- Old rows remain NULL: titles alone cannot prove source identity (especially
-- Study Session flashcards, whose legacy labels were assigned by rotation).
BEGIN;
SET LOCAL lock_timeout = '5s';
ALTER TABLE public.quiz_questions
    ADD COLUMN IF NOT EXISTS topic_id uuid REFERENCES public.topics(id) ON DELETE SET NULL;
ALTER TABLE public.flashcards
    ADD COLUMN IF NOT EXISTS topic_id uuid REFERENCES public.topics(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS quizzes_generation_scope_idx
    ON public.quizzes(user_id, project_id, id);
CREATE INDEX IF NOT EXISTS quiz_questions_generation_topic_idx
    ON public.quiz_questions(quiz_id, topic_id);
CREATE INDEX IF NOT EXISTS quiz_questions_topic_identity_idx
    ON public.quiz_questions(topic_id) WHERE topic_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS flashcards_generation_scope_idx
    ON public.flashcards(user_id, project_id, topic_id);
CREATE INDEX IF NOT EXISTS flashcards_topic_identity_idx
    ON public.flashcards(topic_id) WHERE topic_id IS NOT NULL;
COMMIT;
