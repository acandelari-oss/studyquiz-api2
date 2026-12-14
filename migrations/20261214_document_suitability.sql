BEGIN;
ALTER TABLE public.documents ADD COLUMN IF NOT EXISTS suitability_review jsonb;
ALTER TABLE public.documents DROP CONSTRAINT IF EXISTS documents_taxonomy_status_check;
ALTER TABLE public.documents ADD CONSTRAINT documents_taxonomy_status_check
 CHECK (taxonomy_status IS NULL OR taxonomy_status IN ('queued','building','ready','failed','ignored'));
COMMIT;
