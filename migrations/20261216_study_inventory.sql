-- Foundation only. Does not enqueue jobs, call AI, or enable background generation.
-- Apply first on a disposable/local database. Backend-only tables (no client policies).
BEGIN;
SET LOCAL lock_timeout = '5s';
CREATE UNIQUE INDEX IF NOT EXISTS projects_inventory_owner_key ON public.projects(id, user_id);
CREATE UNIQUE INDEX IF NOT EXISTS topics_inventory_scope_key ON public.topics(id, project_id);
CREATE UNIQUE INDEX IF NOT EXISTS modules_inventory_scope_key ON public.study_modules(id, project_id);
CREATE UNIQUE INDEX IF NOT EXISTS chunks_inventory_scope_key ON public.chunks(id, project_id);
CREATE UNIQUE INDEX IF NOT EXISTS documents_inventory_scope_key ON public.documents(id, project_id);

CREATE TABLE IF NOT EXISTS public.study_material_preferences (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
 user_id uuid NOT NULL, project_id uuid NOT NULL,
 quiz_difficulty text NOT NULL CHECK (quiz_difficulty IN ('easy','medium','hard')),
 quiz_style text NOT NULL CHECK (quiz_style IN ('exam','reasoning','balanced')),
 quiz_language text NOT NULL CHECK (length(trim(quiz_language)) > 0),
 flashcard_language text NOT NULL CHECK (length(trim(flashcard_language)) > 0),
 revision bigint NOT NULL DEFAULT 1 CHECK (revision > 0),
 created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
 UNIQUE (user_id,project_id),
 FOREIGN KEY (project_id,user_id) REFERENCES public.projects(id,user_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS public.study_inventory_pools (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), user_id uuid NOT NULL, project_id uuid NOT NULL,
 activity text NOT NULL CHECK (activity IN ('quiz','flashcards')),
 language text NOT NULL CHECK (length(trim(language)) > 0), difficulty text, style text,
 compatibility_version integer NOT NULL DEFAULT 1 CHECK (compatibility_version > 0),
 auto_refill_enabled boolean NOT NULL DEFAULT false,
 target_count integer NOT NULL DEFAULT 100, low_watermark integer NOT NULL DEFAULT 30,
 readiness_notified_at timestamptz,
 created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
 CHECK (target_count > low_watermark AND low_watermark >= 0),
 CHECK ((activity='quiz' AND difficulty IS NOT NULL AND style IS NOT NULL
         AND difficulty IN ('easy','medium','hard') AND style IN ('exam','reasoning','balanced'))
     OR (activity='flashcards' AND difficulty IS NULL AND style IS NULL)),
 UNIQUE(id,project_id), UNIQUE(id,project_id,user_id,activity),
 FOREIGN KEY(project_id,user_id) REFERENCES public.projects(id,user_id) ON DELETE CASCADE
);
CREATE UNIQUE INDEX IF NOT EXISTS inventory_quiz_profile ON public.study_inventory_pools
 (user_id,project_id,language,difficulty,style,compatibility_version) WHERE activity='quiz';
CREATE UNIQUE INDEX IF NOT EXISTS inventory_flashcard_profile ON public.study_inventory_pools
 (user_id,project_id,language,compatibility_version) WHERE activity='flashcards';
CREATE UNIQUE INDEX IF NOT EXISTS inventory_active_profile ON public.study_inventory_pools
 (user_id,project_id,activity) WHERE auto_refill_enabled;
CREATE TABLE IF NOT EXISTS public.study_material_requests (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), user_id uuid NOT NULL, project_id uuid NOT NULL,
 activity text NOT NULL CHECK(activity IN ('quiz','flashcards')), pool_id uuid NOT NULL,
 idempotency_key text NOT NULL CHECK(length(idempotency_key) BETWEEN 1 AND 200), request_hash text NOT NULL,
 scope_snapshot jsonb NOT NULL CHECK(jsonb_typeof(scope_snapshot)='object'),
 requested_count integer NOT NULL CHECK(requested_count > 0),
 status text NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','running','completed','failed')),
 result_reference jsonb, error_code text, lease_until timestamptz,
 created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
 UNIQUE(user_id,project_id,activity,idempotency_key), UNIQUE(id,pool_id),
 FOREIGN KEY(pool_id,project_id,user_id,activity)
 REFERENCES public.study_inventory_pools(id,project_id,user_id,activity) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS public.study_generation_jobs (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), pool_id uuid NOT NULL REFERENCES public.study_inventory_pools(id) ON DELETE CASCADE,
 kind text NOT NULL CHECK(kind IN ('initial','refill','on_demand')), request_id uuid,
 priority integer NOT NULL DEFAULT 0,
 status text NOT NULL DEFAULT 'queued' CHECK(status IN ('queued','running','retry_wait','completed','failed','cancelled')),
 attempts integer NOT NULL DEFAULT 0 CHECK(attempts >= 0), run_after timestamptz NOT NULL DEFAULT now(),
 lease_owner text, lease_until timestamptz, fencing_token bigint NOT NULL DEFAULT 0,
 preferences_revision bigint NOT NULL CHECK(preferences_revision > 0),
 error_code text, usage_metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
 created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
 UNIQUE(id,pool_id),
 CHECK((kind='on_demand' AND request_id IS NOT NULL) OR (kind IN ('initial','refill') AND request_id IS NULL)),
 FOREIGN KEY(request_id,pool_id) REFERENCES public.study_material_requests(id,pool_id) ON DELETE CASCADE
);
CREATE UNIQUE INDEX IF NOT EXISTS inventory_one_refill ON public.study_generation_jobs(pool_id)
 WHERE kind IN ('initial','refill') AND status IN ('queued','running','retry_wait');
CREATE UNIQUE INDEX IF NOT EXISTS inventory_one_request_job ON public.study_generation_jobs(request_id)
 WHERE kind='on_demand' AND status IN ('queued','running','retry_wait');
CREATE INDEX IF NOT EXISTS inventory_job_claim ON public.study_generation_jobs(priority DESC,run_after,id)
 WHERE status IN ('queued','retry_wait');
CREATE TABLE IF NOT EXISTS public.study_inventory_items (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), pool_id uuid NOT NULL, project_id uuid NOT NULL,
 topic_id uuid NOT NULL, module_id uuid,
 state text NOT NULL DEFAULT 'available' CHECK(state IN ('available','reserved','consumed','invalidated')),
 actual_style text CHECK(actual_style IN ('exam','reasoning')),
 payload_schema_version integer NOT NULL DEFAULT 1 CHECK(payload_schema_version > 0),
 payload jsonb NOT NULL CHECK(jsonb_typeof(payload)='object'),
 content_fingerprint text NOT NULL CHECK(length(content_fingerprint)>0), source_revision text NOT NULL,
 generator_version text NOT NULL, validator_version text NOT NULL, job_id uuid,
 reservation_request_id uuid, reserved_until timestamptz,
 created_at timestamptz NOT NULL DEFAULT now(), consumed_at timestamptz, invalidation_reason text,
 UNIQUE(pool_id,content_fingerprint), UNIQUE(id,project_id), UNIQUE(id,pool_id),
 CHECK((state='reserved') = (reservation_request_id IS NOT NULL AND reserved_until IS NOT NULL)),
 CHECK(state='reserved' OR (reservation_request_id IS NULL AND reserved_until IS NULL)),
 CHECK((state='consumed') = (consumed_at IS NOT NULL)),
 FOREIGN KEY(pool_id,project_id) REFERENCES public.study_inventory_pools(id,project_id) ON DELETE CASCADE,
 FOREIGN KEY(topic_id,project_id) REFERENCES public.topics(id,project_id) ON DELETE CASCADE,
 FOREIGN KEY(module_id,project_id) REFERENCES public.study_modules(id,project_id) ON DELETE CASCADE,
 FOREIGN KEY(job_id,pool_id) REFERENCES public.study_generation_jobs(id,pool_id),
 FOREIGN KEY(reservation_request_id,pool_id) REFERENCES public.study_material_requests(id,pool_id)
);
CREATE INDEX IF NOT EXISTS inventory_item_pick ON public.study_inventory_items(pool_id,state,topic_id,actual_style,created_at);
CREATE INDEX IF NOT EXISTS inventory_reservation_expiry ON public.study_inventory_items(reserved_until) WHERE state='reserved';
CREATE TABLE IF NOT EXISTS public.study_inventory_item_sources (
 item_id uuid NOT NULL, project_id uuid NOT NULL, chunk_id bigint NOT NULL, document_id text NOT NULL,
 source_revision text NOT NULL, page integer, quote text, evidence_role text,
 PRIMARY KEY(item_id,chunk_id),
 FOREIGN KEY(item_id,project_id) REFERENCES public.study_inventory_items(id,project_id) ON DELETE CASCADE,
 FOREIGN KEY(chunk_id,project_id) REFERENCES public.chunks(id,project_id) ON DELETE CASCADE,
 FOREIGN KEY(document_id,project_id) REFERENCES public.documents(id,project_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS public.study_inventory_topic_progress (
 pool_id uuid NOT NULL, project_id uuid NOT NULL, topic_id uuid NOT NULL,
 produced_count bigint NOT NULL DEFAULT 0 CHECK(produced_count >= 0),
 pending_slots integer NOT NULL DEFAULT 0 CHECK(pending_slots >= 0), last_served_at timestamptz,
 tie_break_order bigint NOT NULL, consecutive_failures integer NOT NULL DEFAULT 0 CHECK(consecutive_failures >= 0), retry_after timestamptz,
 PRIMARY KEY(pool_id,topic_id),
 FOREIGN KEY(pool_id,project_id) REFERENCES public.study_inventory_pools(id,project_id) ON DELETE CASCADE,
 FOREIGN KEY(topic_id,project_id) REFERENCES public.topics(id,project_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS public.study_generation_job_slots (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), job_id uuid NOT NULL, pool_id uuid NOT NULL,
 project_id uuid NOT NULL, topic_id uuid NOT NULL, actual_style text CHECK(actual_style IN ('exam','reasoning')),
 state text NOT NULL DEFAULT 'pending' CHECK(state IN ('pending','running','completed','failed','cancelled')),
 item_id uuid UNIQUE, attempt_count integer NOT NULL DEFAULT 0 CHECK(attempt_count >= 0),
 FOREIGN KEY(job_id,pool_id) REFERENCES public.study_generation_jobs(id,pool_id) ON DELETE CASCADE,
 FOREIGN KEY(pool_id,project_id) REFERENCES public.study_inventory_pools(id,project_id) ON DELETE CASCADE,
 FOREIGN KEY(topic_id,project_id) REFERENCES public.topics(id,project_id) ON DELETE CASCADE,
 FOREIGN KEY(item_id,pool_id) REFERENCES public.study_inventory_items(id,pool_id)
);
CREATE TABLE IF NOT EXISTS public.study_material_notifications (
 id uuid PRIMARY KEY DEFAULT gen_random_uuid(), user_id uuid NOT NULL, project_id uuid NOT NULL,
 pool_id uuid NOT NULL, activity text NOT NULL, event_type text NOT NULL,
 event_key text NOT NULL UNIQUE, created_at timestamptz NOT NULL DEFAULT now(), read_at timestamptz,
 FOREIGN KEY(pool_id,project_id,user_id,activity)
 REFERENCES public.study_inventory_pools(id,project_id,user_id,activity) ON DELETE CASCADE
);
-- Prevent a flashcard from carrying a quiz style, or a single-style quiz pool
-- from receiving the other style. This also applies to planned job slots.
CREATE OR REPLACE FUNCTION public.check_inventory_style() RETURNS trigger LANGUAGE plpgsql
 SET search_path = pg_catalog, public AS $$
DECLARE p public.study_inventory_pools;
BEGIN
 SELECT * INTO STRICT p FROM public.study_inventory_pools WHERE id=NEW.pool_id;
 IF (p.activity='flashcards' AND NEW.actual_style IS NOT NULL)
 OR (p.activity='quiz' AND (NEW.actual_style IS NULL OR (p.style <> 'balanced' AND NEW.actual_style <> p.style))) THEN
 RAISE EXCEPTION 'Inventory style incompatible with pool' USING ERRCODE='23514';
 END IF;
 RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS inventory_item_style ON public.study_inventory_items;
CREATE TRIGGER inventory_item_style BEFORE INSERT OR UPDATE ON public.study_inventory_items
 FOR EACH ROW EXECUTE FUNCTION public.check_inventory_style();
DROP TRIGGER IF EXISTS inventory_slot_style ON public.study_generation_job_slots;
CREATE TRIGGER inventory_slot_style BEFORE INSERT OR UPDATE ON public.study_generation_job_slots
 FOR EACH ROW EXECUTE FUNCTION public.check_inventory_style();
-- Clearing a source invalidates unconsumed material, rather than silently losing evidence.
CREATE OR REPLACE FUNCTION public.invalidate_inventory_source() RETURNS trigger LANGUAGE plpgsql
 SET search_path = pg_catalog, public AS $$
BEGIN
 UPDATE public.study_inventory_items SET state='invalidated', reservation_request_id=NULL,
 reserved_until=NULL, invalidation_reason='source_removed_or_changed'
 WHERE id=OLD.item_id AND state IN ('available','reserved');
 IF TG_OP='UPDATE' THEN RETURN NEW; END IF;
 RETURN OLD;
END $$;
DROP TRIGGER IF EXISTS inventory_source_removed ON public.study_inventory_item_sources;
CREATE TRIGGER inventory_source_removed BEFORE DELETE OR UPDATE ON public.study_inventory_item_sources
 FOR EACH ROW EXECUTE FUNCTION public.invalidate_inventory_source();

-- Verify evidence belongs to the declared document, not only to the project.
CREATE OR REPLACE FUNCTION public.check_inventory_source() RETURNS trigger LANGUAGE plpgsql
 SET search_path = pg_catalog, public AS $$
BEGIN
 IF NOT EXISTS (SELECT 1 FROM public.chunks WHERE id=NEW.chunk_id
   AND project_id=NEW.project_id AND document_id=NEW.document_id) THEN
 RAISE EXCEPTION 'Inventory evidence document mismatch' USING ERRCODE='23514';
 END IF;
 RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS inventory_source_scope ON public.study_inventory_item_sources;
CREATE TRIGGER inventory_source_scope BEFORE INSERT OR UPDATE ON public.study_inventory_item_sources
 FOR EACH ROW EXECUTE FUNCTION public.check_inventory_source();
CREATE OR REPLACE FUNCTION public.invalidate_inventory_chunk() RETURNS trigger LANGUAGE plpgsql
 SET search_path = pg_catalog, public AS $$
BEGIN
 IF OLD.chunk_text IS DISTINCT FROM NEW.chunk_text OR OLD.document_id IS DISTINCT FROM NEW.document_id
 OR OLD.chunk_role IS DISTINCT FROM NEW.chunk_role OR OLD.project_id IS DISTINCT FROM NEW.project_id THEN
 UPDATE public.study_inventory_items SET state='invalidated', reservation_request_id=NULL,
 reserved_until=NULL, invalidation_reason='source_changed'
 WHERE state IN ('available','reserved') AND id IN
 (SELECT item_id FROM public.study_inventory_item_sources WHERE chunk_id=OLD.id);
 END IF;
 RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS inventory_chunk_changed ON public.chunks;
CREATE TRIGGER inventory_chunk_changed BEFORE UPDATE ON public.chunks
 FOR EACH ROW EXECUTE FUNCTION public.invalidate_inventory_chunk();

ALTER TABLE public.quiz_questions ADD COLUMN IF NOT EXISTS inventory_item_id uuid REFERENCES public.study_inventory_items(id) ON DELETE SET NULL;
ALTER TABLE public.flashcards ADD COLUMN IF NOT EXISTS inventory_item_id uuid REFERENCES public.study_inventory_items(id) ON DELETE SET NULL;
CREATE UNIQUE INDEX IF NOT EXISTS quiz_inventory_consumption ON public.quiz_questions(inventory_item_id) WHERE inventory_item_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS flashcard_inventory_consumption ON public.flashcards(inventory_item_id) WHERE inventory_item_id IS NOT NULL;

-- A single inventory item cannot be published across projects or activity types.
CREATE OR REPLACE FUNCTION public.check_inventory_publication() RETURNS trigger LANGUAGE plpgsql
 SET search_path = pg_catalog, public AS $$
DECLARE owner_project uuid; owner_user uuid; expected_activity text;
BEGIN
 IF NEW.inventory_item_id IS NULL THEN RETURN NEW; END IF;
 IF TG_TABLE_NAME='quiz_questions' THEN
   SELECT project_id,user_id INTO owner_project,owner_user FROM public.quizzes WHERE id=NEW.quiz_id;
   expected_activity := 'quiz';
 ELSE
   owner_project := NEW.project_id; owner_user := NEW.user_id; expected_activity := 'flashcards';
 END IF;
 IF NOT EXISTS(SELECT 1 FROM public.study_inventory_items i JOIN public.study_inventory_pools p ON p.id=i.pool_id
 WHERE i.id=NEW.inventory_item_id AND p.project_id=owner_project AND p.user_id=owner_user AND p.activity=expected_activity) THEN
 RAISE EXCEPTION 'Inventory publication scope mismatch' USING ERRCODE='23514';
 END IF;
 RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS inventory_quiz_publication ON public.quiz_questions;
CREATE TRIGGER inventory_quiz_publication BEFORE INSERT OR UPDATE OF inventory_item_id ON public.quiz_questions
 FOR EACH ROW EXECUTE FUNCTION public.check_inventory_publication();
DROP TRIGGER IF EXISTS inventory_flashcard_publication ON public.flashcards;
CREATE TRIGGER inventory_flashcard_publication BEFORE INSERT OR UPDATE OF inventory_item_id ON public.flashcards
 FOR EACH ROW EXECUTE FUNCTION public.check_inventory_publication();

DO $$ DECLARE t text; BEGIN
 FOREACH t IN ARRAY ARRAY['study_material_preferences','study_inventory_pools','study_material_requests',
 'study_generation_jobs','study_inventory_items','study_inventory_item_sources','study_inventory_topic_progress',
 'study_generation_job_slots','study_material_notifications'] LOOP
 EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY',t);
 EXECUTE format('REVOKE ALL ON public.%I FROM PUBLIC, anon, authenticated',t);
 END LOOP;
END $$;
COMMIT;
