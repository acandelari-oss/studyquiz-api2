from oral_evaluation import oral_prompt, normalize_oral_response
from ingestion_embeddings import embedding_batches, ordered_embeddings
from quiz_persistence import insert_quiz_questions
from topic_generation_coverage import load_generation_coverage, plan_topic_slots, missing_topic_groups, record_topic_round, reassign_failed_slots
from ingestion_text_safety import sanitize_acquired_text, safe_ingestion_row
from quiz_reasoning import (evaluate_reasoning_evidence, reasoning_evidence_instructions,
    evidence_catalog, resolve_evidence_references, reasoning_response_format, reference_evidence_instructions)
from category_identity import category_key
from taxonomy_document_state import (queue_document, refresh_taxonomy_status, replace_document_taxonomy, document_attempt_current)
import ai_cost_test as cost
from taxonomy_organization import (organize_categories, category_distribution,
                                   parse_organization_response, REVIEW_MARKER)
from taxonomy_coverage import (discovery_source_text, bounded_batches, request_json, validate_discovery_evidence, consolidate_candidates,
                               validate_candidate_coverage, discovery_budget,
                               remaining_discovery_seconds)

from taxonomy_assignment import (plan_assignments, source_snapshot, validate_evidence,
                                 publish_prepared_topic_links)

print("🚨 MAIN.PY LOADED 🚨")
import os
import uuid
import base64
import io
import math
import unicodedata
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Dict, List, Optional
import json
import requests
import random
from fastapi import FastAPI, Depends, HTTPException, Header, Request, BackgroundTasks, File, Form, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, Response
from starlette.background import BackgroundTask
from chat_stream import stream_chat
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy import JSON, bindparam
from sqlalchemy import text as sql_text
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from database_engine import create_database_engine
from quiz_options import shuffle_question_options, resolve_correct_answer
from openai import OpenAI
from dotenv import load_dotenv
from pypdf import PdfReader
import asyncio
import pytesseract
from pdf2image import convert_from_bytes
from PIL import Image
from urllib.parse import quote, unquote
from fastapi import HTTPException
from fastapi import Body
from language_registry import (
    get_enabled_language,
    get_enabled_languages,
)
from chunk_roles import (
    classify_chunk_role,
    ExerciseSectionFilter,
    chunk_document_block,
    require_exercise_role_support,
    is_assignment_eligible_chunk_role,
    log_chunk_role_counts,
    normalize_chunk_role,
)
from planner.context_builder import build_real_planner_context
from planner.planner_engine import PlannerEngine
from planner.planner_models import PlannerContext, PlannerPreferences
from planner.planner_repository import PlannerRepository, build_planning_parameters
from planner.planner_serializers import serialize_planner_domain
from planner.planner_state import PlannerState
from planner.planner_state_evaluator import (
    PlannerStateEvaluator,
    serialize_planner_state_evaluation,
)
from planner.coverage_state import (
    COVERAGE_STATUS_COMPLETE,
    COVERAGE_STATUS_INCOMPLETE,
    PROFESSOR_MODE_ADAPTIVE,
    PROFESSOR_MODE_COVERAGE,
    evaluate_coverage_state,
)
from planner.professor_knowledge import ProfessorKnowledgeBuilder
from planner.professor_voice import ProfessorVoiceService
from planner.survey_bootstrap import (
    apply_survey_bootstrap_bias,
    should_apply_survey_bootstrap,
)
from planner.student_preferences import MAX_STUDY_PRIORITY_CATEGORIES
from learning_intelligence_service import get_learning_intelligence
from learning_journal_service import get_learning_journal
from learning_preferences_service import get_learning_preferences
from learning_summary_service import get_learning_summary
from relationship_explanation_service import generate_relationship_explanation
from topic_relationship_service import (
    DEFAULT_MIN_SEMANTIC_SIMILARITY,
    DEFAULT_MIN_SHARED_CHUNKS,
    DEFAULT_TOP_K_PER_TOPIC,
    TopicRelationshipFilters,
    get_topic_relationship_graph,
)
from project_deletion_service import delete_project_owned_data
from document_extractors import (
    DocumentExtractionError,
    extract_uploaded_document,
)
from source_structure import (
    analyze_source_structure,
    format_source_structure_tree,
    source_structure_to_dict,
)
import time
import re
import traceback

MAX_RECOMMENDED_PAGES = 150
DEFAULT_MAX_VISIBLE_PLANNER_MODULES = 12
ADAPTIVE_STUDY_PLAN_MAX_MODULES = 6
MAX_VISIBLE_PLANNER_MODULES = int(
    os.getenv(
        "MAX_VISIBLE_PLANNER_MODULES",
        str(DEFAULT_MAX_VISIBLE_PLANNER_MODULES),
    )
)
MAX_WARNING_PAGES = 100
MAX_STRONG_WARNING_PAGES = 180

_UPLOAD_DIAGNOSTIC_SUMMARIES = {}


def _stream_safe_message(message: object) -> str:
    return quote(str(message or "Upload failed").replace("\n", " ").replace("\r", " "), safe="")


def _uploaded_document_ids(uploaded_documents: Optional[list]) -> List[str]:
    ids = []
    for uploaded_document in uploaded_documents or []:
        document_id = str(uploaded_document.get("document_id") or "").strip()
        if document_id:
            ids.append(document_id)
    return ids


def _cleanup_failed_uploaded_documents(
    db,
    project_id: str,
    uploaded_documents: Optional[list],
) -> int:
    document_ids = _uploaded_document_ids(uploaded_documents)
    if not document_ids:
        return 0

    cleaned = 0
    for document_id in document_ids:
        params = {
            "project_id": project_id,
            "document_id": document_id,
        }
        db.execute(
            text("""
                delete from topic_chunks
                where chunk_id in (
                    select id
                    from chunks
                    where project_id = :project_id
                      and document_id::text = :document_id
                )
            """),
            params,
        )
        db.execute(
            text("""
                delete from topic_chunks
                where topic_id in (
                    select id
                    from topics
                    where project_id = :project_id
                      and document_id::text = :document_id
                )
            """),
            params,
        )
        db.execute(
            text("""
                delete from topics
                where project_id = :project_id
                  and document_id::text = :document_id
            """),
            params,
        )
        db.execute(
            text("""
                delete from chunks
                where project_id = :project_id
                  and document_id::text = :document_id
            """),
            params,
        )
        result = db.execute(
            text("""
                delete from documents
                where project_id = :project_id
                  and id::text = :document_id
            """),
            params,
        )
        cleaned += result.rowcount or 0

    db.commit()
    print(
        "🧯 FAILED UPLOAD CLEANUP:",
        {
            "project_id": project_id,
            "document_ids": document_ids,
            "documents_removed": cleaned,
        },
    )
    return cleaned


def _remaining_module_document_count(db, project_id: str, module_id: str) -> int:
    return db.execute(
        text("""
            select count(*)
            from documents
            where project_id = :project_id
              and module_id = :module_id
        """),
        {
            "project_id": project_id,
            "module_id": module_id,
        },
    ).scalar() or 0


class UploadPipelineLogger:
    def __init__(self, pipeline: str, project_id: Optional[str] = None):
        self.pipeline = pipeline
        self.project_id = project_id
        self.total_start = time.perf_counter()
        self.current_phase = None
        self.current_phase_start = None
        self.phase_totals = {}
        self.latest_counters = {}

    def header(self):
        print("==========================")
        print(self.pipeline)
        print("==========================")
        if self.project_id:
            print("project_id:", self.project_id)

    def start(self, phase: str, **counters):
        self.current_phase = phase
        self.current_phase_start = time.perf_counter()
        print(f"[{phase}]")
        print("START")
        self._print_counters(counters)

    def end(self, phase: Optional[str] = None, **counters):
        phase_name = phase or self.current_phase or "UNKNOWN"
        elapsed = (
            time.perf_counter() - self.current_phase_start
            if self.current_phase_start is not None
            else 0
        )
        self.phase_totals[phase_name] = (
            self.phase_totals.get(phase_name, 0) + elapsed
        )
        self.latest_counters.update(counters)
        print(f"[{phase_name}]")
        self._print_counters(counters)
        print("END")
        print(f"Elapsed: {elapsed:.3f} sec")
        if phase is None or phase == self.current_phase:
            self.current_phase = None
            self.current_phase_start = None

    def fail(self, exc: BaseException, phase: Optional[str] = None):
        phase_name = phase or self.current_phase or "UNKNOWN"
        elapsed = (
            time.perf_counter() - self.current_phase_start
            if self.current_phase_start is not None
            else time.perf_counter() - self.total_start
        )
        print(f"[{phase_name}]")
        print("ERROR")
        print("Exception:", repr(exc))
        print(f"Elapsed until failure: {elapsed:.3f} sec")
        print("Traceback:")
        print(traceback.format_exc())

    def total(self, **counters):
        elapsed = time.perf_counter() - self.total_start
        self.latest_counters.update(counters)
        print("[FINAL COMPLETION]")
        self._print_counters(counters)
        print(f"Total pipeline time: {elapsed:.3f} sec")

    def snapshot(self, **counters):
        elapsed = time.perf_counter() - self.total_start
        phase_totals = dict(self.phase_totals)
        if self.current_phase is not None and self.current_phase_start is not None:
            phase_totals[self.current_phase] = phase_totals.get(self.current_phase, 0) + (
                time.perf_counter() - self.current_phase_start)
        merged_counters = {
            **self.latest_counters,
            **counters,
        }
        return {
            "project_id": self.project_id,
            "phase_totals": phase_totals,
            "counters": merged_counters,
            "total_elapsed": elapsed,
        }

    def failure_summary(self, exc: BaseException):
        phase_name = self.current_phase or "UNKNOWN"
        elapsed = (
            time.perf_counter() - self.current_phase_start
            if self.current_phase_start is not None
            else time.perf_counter() - self.total_start
        )
        print("==================================================")
        print("UPLOAD FAILED")
        print("==================================================")
        print("Current phase:", phase_name)
        print(f"Elapsed until failure: {elapsed:.3f} sec")
        print("Exception:", repr(exc))
        print("Traceback:")
        print(traceback.format_exc())
        self.print_summary(
            title="COMPLETED PHASE TIMING SUMMARY",
            snapshot=self.snapshot(),
        )

    @staticmethod
    def print_summary(title: str, snapshot: dict):
        counters = snapshot.get("counters", {})
        phase_totals = snapshot.get("phase_totals", {})

        def counter(*names, default=0):
            for name in names:
                if counters.get(name) is not None:
                    return counters.get(name)
            return default

        def elapsed(*names):
            return sum(phase_totals.get(name, 0) for name in names)

        def row(label, value):
            print(f"{label:.<30}{value}")

        print("==================================================")
        print(title)
        print("==================================================")
        print("Project ID:", snapshot.get("project_id") or "-")
        print("Filename:", counter("filename", "filenames", default="-"))
        print()
        taxonomy_chunks_loaded = counter("taxonomy_chunks_loaded", default=None)
        if taxonomy_chunks_loaded is not None:
            row("Taxonomy chunks loaded", taxonomy_chunks_loaded)
        else:
            row("Pages processed", counter("pages_processed", "chunks_processed"))
        row("OCR pages", counter("ocr_pages", default=0))
        print()
        if taxonomy_chunks_loaded is not None:
            row("Document chunks generated", counter("chunks_created", default=0))
        else:
            row("Chunks generated", counter("chunks_created", "chunks_processed"))
        row("Embeddings", counter("embeddings_created", default=0))
        print()
        row("Sections", counter("sections", default=0))
        row("Mini-groups", counter("mini_groups_created", default=0))
        print()
        row("Topics before consolidation", counter("initial_topics", "topics_generated"))
        row("Topics after consolidation", counter("final_topics", "topics_persisted"))
        print()
        row("Topic assignment matches", counter("matches_created", default=0))
        print("---------------------------------------")
        print()
        row("PDF loading", f"{elapsed('PDF LOADING'):.2f} s")
        row("OCR", f"{elapsed('OCR'):.2f} s")
        row("Chunk generation", f"{elapsed('CHUNK GENERATION'):.2f} s")
        row("Embeddings", f"{elapsed('EMBEDDING GENERATION'):.2f} s")
        row("Topic generation", f"{elapsed('TOPIC GENERATION'):.2f} s")
        row("Consolidation", f"{elapsed('TOPIC CONSOLIDATION'):.2f} s")
        row("Topic persistence", f"{elapsed('TOPIC PERSISTENCE'):.2f} s")
        assignment_elapsed = elapsed(
            'TOPIC ASSIGNMENT SETUP',
            'TOPIC ASSIGNMENT PHASE A',
            'TOPIC ASSIGNMENT RESCUE PHASE',
        )
        if assignment_elapsed == 0:
            assignment_elapsed = elapsed('TOPIC ASSIGNMENT')
        row("Topic assignment", f"{assignment_elapsed:.2f} s")
        print()
        print("---------------------------------------")
        print()
        row("TOTAL PIPELINE", f"{snapshot.get('total_elapsed', 0):.2f} s")
        print()
        print("==================================================")

    def _print_counters(self, counters):
        for key, value in counters.items():
            print(f"{key}: {value}")


def _upload_timer():
    return time.perf_counter()


def _upload_elapsed(start):
    return time.perf_counter() - start


def _merge_upload_diagnostic_snapshots(*snapshots):
    merged = {
        "project_id": None,
        "phase_totals": {},
        "counters": {},
        "total_elapsed": 0,
    }

    for snapshot in snapshots:
        if not snapshot:
            continue

        merged["project_id"] = (
            merged["project_id"]
            or snapshot.get("project_id")
        )
        merged["total_elapsed"] += snapshot.get("total_elapsed", 0)
        merged["counters"].update(snapshot.get("counters", {}))

        for phase, elapsed in snapshot.get("phase_totals", {}).items():
            merged["phase_totals"][phase] = (
                merged["phase_totals"].get(phase, 0) + elapsed
            )

    return merged


def _topic_generation_timeout_reached(deadline: float) -> bool:
    return time.monotonic() >= deadline


def _unique_sorted(values):
    return sorted({
        str(value).strip()
        for value in values
        if value is not None and str(value).strip()
    })


def _print_name_list(title, values):
    names = _unique_sorted(values)
    print(f"{title}:")
    if not names:
        print("- none")
        return

    for name in names:
        print(f"- {name}")


def _get_taxonomy_diagnostic_snapshot(
    db,
    project_id: str,
    document_id: Optional[str] = None,
    module_id: Optional[str] = None,
):
    document_filter = ""
    document_join = ""
    chunk_filter = ""
    params = {"project_id": project_id}

    if module_id:
        document_join = """
            JOIN documents d
              ON d.id = chunks.document_id
             AND d.project_id = chunks.project_id
        """
        chunk_filter = "AND d.module_id = :module_id"
        document_filter = "AND module_id = :module_id"
        params["module_id"] = module_id
    if document_id:
        chunk_filter += " AND chunks.document_id = :document_id"
        document_filter += " AND document_id = :document_id"
        params["document_id"] = document_id

    document_count_filter = ""
    if document_id:
        document_count_filter = "AND id = :document_id"
    elif module_id:
        document_count_filter = "AND module_id = :module_id"

    documents_count = db.execute(
        text(f"""
            SELECT count(*)
            FROM documents
            WHERE project_id = :project_id
            {document_count_filter}
        """),
        params
    ).scalar()

    chunks_count = db.execute(
        text(f"""
            SELECT count(*)
            FROM chunks
            {document_join}
            WHERE chunks.project_id = :project_id
            {chunk_filter}
        """),
        params
    ).scalar()

    taxonomy_rows = db.execute(
        text(f"""
            SELECT
                topic,
                category,
                source_section
            FROM topics
            WHERE project_id = :project_id
            {document_filter}
            ORDER BY category, topic
        """),
        params
    ).fetchall()

    topic_titles = _unique_sorted(row[0] for row in taxonomy_rows)
    categories = _unique_sorted(row[1] for row in taxonomy_rows)
    macro_categories = _unique_sorted(row[2] for row in taxonomy_rows)

    return {
        "project_id": project_id,
        "document_id": document_id,
        "module_id": module_id,
        "documents_count": documents_count,
        "chunks_count": chunks_count,
        "macro_categories": macro_categories,
        "categories": categories,
        "topic_titles": topic_titles,
    }


def _print_taxonomy_state_snapshot(title, snapshot):
    print("=====================================")
    print(title)
    print("=====================================")
    print("Project ID:", snapshot["project_id"])
    if snapshot.get("document_id"):
        print("Document ID:", snapshot["document_id"])
    if snapshot.get("module_id"):
        print("Module ID:", snapshot["module_id"])
    print("Documents:", snapshot["documents_count"])
    print("Chunks:", snapshot["chunks_count"])
    print("Existing macro-categories:", len(snapshot["macro_categories"]))
    print("Existing categories:", len(snapshot["categories"]))
    print("Existing topics:", len(snapshot["topic_titles"]))
    _print_name_list("Existing macro-category names", snapshot["macro_categories"])
    _print_name_list("Existing category names", snapshot["categories"])
    _print_name_list("Existing topic titles", snapshot["topic_titles"])
    print("=====================================")


def _print_taxonomy_evolution_summary(before_snapshot, after_snapshot):
    before_topics = set(before_snapshot["topic_titles"])
    after_topics = set(after_snapshot["topic_titles"])
    before_categories = set(before_snapshot["categories"])
    after_categories = set(after_snapshot["categories"])
    before_macro_categories = set(before_snapshot["macro_categories"])
    after_macro_categories = set(after_snapshot["macro_categories"])

    created_topics = sorted(after_topics - before_topics)
    preserved_topics = sorted(before_topics & after_topics)
    removed_topics = sorted(before_topics - after_topics)
    created_categories = sorted(after_categories - before_categories)
    preserved_categories = sorted(before_categories & after_categories)
    removed_categories = sorted(before_categories - after_categories)
    created_macro_categories = sorted(
        after_macro_categories - before_macro_categories
    )
    preserved_macro_categories = sorted(
        before_macro_categories & after_macro_categories
    )
    removed_macro_categories = sorted(
        before_macro_categories - after_macro_categories
    )

    _print_name_list("New macro-categories created", created_macro_categories)
    _print_name_list("New categories created", created_categories)
    _print_name_list("New topics created", created_topics)
    _print_name_list("Existing topics still present", preserved_topics)
    _print_name_list("Removed topics", removed_topics)
    print("Total macro-categories:", len(after_macro_categories))
    print("Total categories:", len(after_categories))
    print("Total topics:", len(after_topics))

    print("=====================================")
    print("TAXONOMY EVOLUTION")
    print("=====================================")
    print(
        f"Documents before.............{before_snapshot['documents_count']}"
    )
    print(
        f"Documents after..............{after_snapshot['documents_count']}"
    )
    print()
    print(f"Macro-categories before......{len(before_macro_categories)}")
    print(f"Macro-categories created.....{len(created_macro_categories)}")
    print(f"Macro-categories preserved...{len(preserved_macro_categories)}")
    print(f"Macro-categories removed.....{len(removed_macro_categories)}")
    print(f"Macro-categories after.......{len(after_macro_categories)}")
    print()
    print(f"Categories before............{len(before_categories)}")
    print(f"Categories created...........{len(created_categories)}")
    print(f"Categories preserved.........{len(preserved_categories)}")
    print(f"Categories removed...........{len(removed_categories)}")
    print(f"Categories after.............{len(after_categories)}")
    print()
    print(f"Topics before................{len(before_topics)}")
    print(f"Topics created...............{len(created_topics)}")
    print(f"Topics preserved.............{len(preserved_topics)}")
    print(f"Topics removed...............{len(removed_topics)}")
    print(f"Topics after.................{len(after_topics)}")
    print("=====================================")

TAXONOMY_PLANNER_REQUEST_TIMEOUT_SECONDS = 240
TAXONOMY_PLANNER_MAX_OUTPUT_TOKENS = 3000
TAXONOMY_PLANNER_MODEL = "gpt-4o-mini"
TAXONOMY_PUBLICATION_TIMEOUT_SECONDS = 120
MAX_ASSIGNMENT_MATCHES = 30000
HARD_ACCEPTED_DIAGNOSTIC_SAMPLE_SIZE = 10
PRIMARY_ASSIGNMENT_THRESHOLD = 0.54
MAX_TOPICS_PER_CHUNK = 3
TOPIC_RESCUE_THRESHOLD = 0.46
MIN_TAXONOMY_LANGUAGE_CONFIDENCE = 0.80

CATEGORY_CONSOLIDATION_VERSION = "v1.1"
CATEGORY_RECIPROCAL_NEIGHBORS = 2
CATEGORY_MERGE_SCORE_THRESHOLD = 0.78
CATEGORY_PAIR_CENTROID_THRESHOLD = 0.75
CATEGORY_PAIR_AFFINITY_THRESHOLD = 0.60
CATEGORY_MIN_COHESION = 0.80
CATEGORY_MAX_COHESION_LOSS = 0.06
CATEGORY_MAX_SEMANTIC_SPREAD = 0.58
CATEGORY_MAX_PROJECT_FRACTION = 0.25
CATEGORY_ABSOLUTE_TOPIC_LIMIT = 40
CATEGORY_LEXICAL_ALIAS_THRESHOLD = 0.60
CATEGORY_ALIAS_CENTROID_THRESHOLD = 0.82
CATEGORY_ALIAS_AFFINITY_THRESHOLD = 0.65
CATEGORY_QUALITY_ALIAS_LEXICAL_THRESHOLD = 0.40
CATEGORY_QUALITY_ALIAS_CENTROID_THRESHOLD = 0.72
CATEGORY_QUALITY_ALIAS_AFFINITY_THRESHOLD = 0.62
CATEGORY_QUALITY_ALIAS_MAX_SIZE_RATIO = 2.0
CATEGORY_QUALITY_BALANCED_ALIAS_MAX_SIZE_RATIO = 1.5
CATEGORY_QUALITY_ALIAS_MAX_TOPICS = 12
CATEGORY_QUALITY_ALIAS_MAX_COHESION_LOSS = 0.065

def normalize_string(s: str) -> str:
    if not s: return ""
    # Sostituisce \xa0 (non-breaking space) con spazio normale
    s = str(s).replace('\xa0', ' ')
    # Riduce spazi multipli a uno solo
    return re.sub(r'\s+', ' ', s).strip()


def calculate_topic_chunk_score(
    chunk_text,
    chunk_section,
    topic_name,
    topic_section,
    negative_inner_product,
):
    if negative_inner_product is None:
        return None

    chunk_text = (chunk_text or "").lower()
    chunk_section = (chunk_section or "").lower()
    topic_name = (topic_name or "").lower()
    topic_section = (topic_section or "").lower()

    similarity = -negative_inner_product
    same_section = chunk_section == topic_section
    keyword_overlap = sum(
        1
        for word in topic_name.split()
        if len(word) > 4 and word in chunk_text
    )
    section_bonus = 0.20 if same_section else 0

    return (
        similarity
        + section_bonus
        + (keyword_overlap * 0.05)
    )


def ensure_project_chunk_roles(
    db,
    project_id,
    document_id: Optional[str] = None,
    module_id: Optional[str] = None,
):
    document_filter = ""
    document_join = ""
    params = {"project_id": project_id}

    if module_id:
        document_join = """
            join documents d
              on d.id = chunks.document_id
             and d.project_id = chunks.project_id
        """
        document_filter = "and d.module_id = :module_id"
        params["module_id"] = module_id
    if document_id:
        document_filter += " and chunks.document_id = :document_id"
        params["document_id"] = document_id

    rows = db.execute(
        text(f"""
            select
                chunks.id,
                chunks.chunk_text,
                chunks.page,
                chunks.doc_title,
                chunks.chunk_role
            from chunks
            {document_join}
            where chunks.project_id = :project_id
            {document_filter}
            order by chunks.page, chunks.id
        """),
        params
    ).fetchall()

    updates = []
    roles = []

    for row in rows:
        role = normalize_chunk_role(
            row[4],
            row[1],
            page_number=row[2],
            doc_title=row[3],
        )
        roles.append(role)

        if row[4] != role:
            updates.append({
                "chunk_id": row[0],
                "chunk_role": role,
            })

    if updates:
        db.execute(
            text("""
                update chunks
                set chunk_role = :chunk_role
                where id = :chunk_id
            """),
            updates
        )

    log_chunk_role_counts(roles)
    return roles

class ActiveRecallRequest(BaseModel):
    topics: Optional[List[str]] = None
    index: int = 0
    language: str = "English"

print("✅ ActiveRecallRequest model loaded with topics")
print("🚨 MAIN.PY LOADED 🚨")



import os

if os.path.exists("/opt/homebrew/bin/tesseract"):
    pytesseract.pytesseract.tesseract_cmd = "/opt/homebrew/bin/tesseract"




# ======================
# LOAD ENV
# ======================

load_dotenv()

topic_index = 0

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_PROJECT_ID = os.getenv("OPENAI_PROJECT") or os.getenv("OPENAI_PROJECT_ID")
OPENAI_ORGANIZATION = os.getenv("OPENAI_ORG_ID") or os.getenv("OPENAI_ORGANIZATION")

if not DATABASE_URL:
    raise Exception("DATABASE_URL missing")

if not SUPABASE_URL or not SUPABASE_ANON_KEY:
    raise Exception("Supabase env missing")


# ======================
# APP INIT
# ======================

app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def _mask_secret(value):
    if not value:
        return None
    value = str(value)
    if len(value) < 14:
        return "<too short>"
    return f"{value[:8]}...{value[-6:]}"


print(
    "OPENAI CLIENT DIAGNOSTICS",
    {
        "pid": os.getpid(),
        "api_key": _mask_secret(OPENAI_API_KEY),
        "api_key_length": len(OPENAI_API_KEY or ""),
        "openai_project": OPENAI_PROJECT_ID or None,
        "openai_organization": OPENAI_ORGANIZATION or None,
        "env_file_loaded": ".env via load_dotenv()",
    }
)

client = OpenAI(api_key=OPENAI_API_KEY)
engine = create_database_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)

# ======================
# AUTH
# ======================

def verify_user(authorization: str = Header(None)):
    
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")

    print("Authenticated request received.")

    response = requests.get(
        f"{SUPABASE_URL}/auth/v1/user",
        headers={
            "Authorization": authorization,
            "apikey": SUPABASE_ANON_KEY
        }
    )

    if response.status_code != 200:
        raise HTTPException(status_code=401, detail="Invalid token")

    return response.json()


from chat_archive import archive_router
app.include_router(archive_router(SessionLocal, verify_user))


# ======================
# MODELS
# ======================

class ProjectCreate(BaseModel):
    name: str


class QuizAccuracyHistoryResponse(BaseModel):
    completed_at: str
    accuracy: float


class LearningSummaryResponse(BaseModel):
    total_sessions: int
    completed_sessions: int
    abandoned_sessions: int
    completion_rate: float
    total_study_seconds: int
    current_streak: int
    quiz_accuracy_history: List[QuizAccuracyHistoryResponse]
    favorite_activity: Optional[str]
    activities: Dict[str, int]


class LearningJournalEntryResponse(BaseModel):
    id: str
    project_id: str
    session_type: str
    started_at: Optional[str]
    completed_at: Optional[str]
    status: Optional[str]
    duration_seconds: Optional[int]


class LearningIntelligenceInsightResponse(BaseModel):
    type: str
    level: str
    title: str
    message: str


class LearningPreferencesResponse(BaseModel):
    total_sessions_observed: int
    completed_sessions_observed: int
    preferred_activity: Optional[str]
    typical_session_seconds: Optional[int]
    session_duration_profile: Optional[str]
    completion_rate_by_activity: Dict[str, Optional[float]]
    most_reliable_activity: Optional[str]


class QuizRequest(BaseModel):
    num_questions: int
    difficulty: str
    language: str

    question_style: str = "balanced"

    # 🔥 NUOVO SISTEMA
    topic_ids: Optional[List[str]] = []

    # 🔥 LEGACY TEMPORANEO
    topics: Optional[List[str]] = []

    # 🔥 LEGACY TEMPORANEO
    topic: Optional[str] = None

class IngestDocument(BaseModel):
    title: str
    file_bytes: str  # PDF base64


class IngestRequest(BaseModel):
    documents: List[IngestDocument]
    module_id: Optional[str] = None
    module_name: Optional[str] = None
    organization_mode: Optional[str] = None
    organization_blueprint: Optional[dict] = None
    organization_source_title: Optional[str] = None


class PlannerGenerationPreferences(BaseModel):
    studyDurationMinutes: int
    questionPaceSeconds: int
    sessionsPerWeek: Optional[int] = None
    questionStyle: str
    priorityCategories: Optional[List[str]] = None

class ProjectStudyPrioritiesRequest(BaseModel):
    priority_categories: Optional[List[str]] = None
    priorityCategories: Optional[List[str]] = None


class TopicCategoryUpdateRequest(BaseModel):
    category: Optional[str] = None
    topic: Optional[str] = None


class TopicCategoryRenameRequest(BaseModel):
    current_category: str
    new_category: str
    module_id: Optional[str] = None
    document_id: Optional[str] = None


class TopicMergeRequest(BaseModel):
    source_topic_id: str
    target_topic_id: str
    new_topic_name: str


class StudyModuleCreateRequest(BaseModel):
    name: str
    organization_mode: Optional[str] = None
    organization_blueprint: Optional[dict] = None
    organization_source_title: Optional[str] = None


class StudyModuleUpdateRequest(BaseModel):
    name: Optional[str] = None
    status: Optional[str] = None
    taxonomy_status: Optional[str] = None
    accepted_for_study: Optional[bool] = None
    organization_mode: Optional[str] = None
    organization_blueprint: Optional[dict] = None
    organization_source_title: Optional[str] = None


class StudyModuleResponse(BaseModel):
    id: str
    project_id: str
    name: str
    order_index: int
    created_at: Optional[str] = None
    status: str
    taxonomy_status: str
    accepted_for_study: bool
    accepted_at: Optional[str] = None
    organization_mode: Optional[str] = None
    organization_blueprint: Optional[dict] = None
    organization_source_title: Optional[str] = None


class StudyModuleListResponse(BaseModel):
    modules: List[StudyModuleResponse]


class PlannerGenerationConfiguration(BaseModel):
    survey: Optional[dict] = None
    preferences: PlannerGenerationPreferences
    study_language: Optional[str] = "English"


class PlannerProfessorActivityDebriefRequest(BaseModel):
    module_index: int
    activity_result: dict
    study_language: Optional[str] = None


class PlannerProfessorModuleDebriefRequest(BaseModel):
    module_index: int
    module_results: dict
    study_language: Optional[str] = None


class PlannerProfessorHomeworkRecommendationRequest(BaseModel):
    module_index: int
    module_results: dict
    study_language: Optional[str] = None


class PlannerProfessorModuleQuestionMessage(BaseModel):
    role: str
    content: str


class PlannerProfessorModuleQuestionRequest(BaseModel):
    module_index: int
    question: str
    module_results: dict
    conversation: Optional[List[PlannerProfessorModuleQuestionMessage]] = None
    study_language: Optional[str] = None


class PlannerProfessorStudyPlanDebriefRequest(BaseModel):
    study_plan_results: dict
    study_language: Optional[str] = None


class TopicRelationshipNodeResponse(BaseModel):
    id: str
    topic: Optional[str] = None
    category: Optional[str] = None
    source_section: Optional[str] = None
    associated_chunk_count: int
    document_count: int
    section_count: int
    total_associated_text_length: int


class TopicRelationshipEdgeResponse(BaseModel):
    topic_a_id: str
    topic_b_id: str
    topic_a: Optional[str] = None
    topic_b: Optional[str] = None
    category_a: Optional[str] = None
    category_b: Optional[str] = None
    semantic_similarity: Optional[float] = None
    shared_chunks: int
    chunks_a: int
    chunks_b: int
    chunk_jaccard: float
    shared_sections: int
    shared_documents: int


class TopicRelationshipGraphResponse(BaseModel):
    project_id: str
    node_count: int
    edge_count: int
    candidate_pairs_evaluated: int
    candidate_edge_count_before_top_k: int
    isolated_node_count: int
    filters: dict
    nodes: List[TopicRelationshipNodeResponse]
    edges: List[TopicRelationshipEdgeResponse]
    execution_time_ms: float


class TopicRelationshipExplanationRequest(BaseModel):
    topic_a_id: str
    topic_b_id: str
    study_language: Optional[str] = "English"


class TopicRelationshipExplanationTopicResponse(BaseModel):
    id: str
    topic: str
    category: Optional[str] = None
    description: Optional[str] = None


class TopicRelationshipExplanationEvidenceResponse(BaseModel):
    chunk_id: str
    document: Optional[str] = None
    page: Optional[int] = None
    section: Optional[str] = None
    topic: Optional[str] = None
    evidence_type: Optional[str] = None
    preview: str


class TopicRelationshipExplanationResponse(BaseModel):
    topic_a: TopicRelationshipExplanationTopicResponse
    topic_b: TopicRelationshipExplanationTopicResponse
    support_level: str
    relationship_form: str
    explanation: str
    why_connected: str
    study_relevance: str
    evidence_summary: str
    evidence: List[TopicRelationshipExplanationEvidenceResponse]


class PlannerModuleCompletionRequest(BaseModel):
    session_index: int
    session_results: dict
    professor_debrief: Optional[str] = ""
    homework_recommendation: Optional[str] = ""
    study_plan_debrief: Optional[str] = ""


# ======================
# HEALTH
# ======================

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/learning/summary", response_model=LearningSummaryResponse)
def learning_summary(
    project_id: Optional[str] = Query(None),
    user = Depends(verify_user),
):
    db = SessionLocal()
    try:
        return get_learning_summary(db, user["id"], project_id=project_id)
    finally:
        db.close()


@app.get("/learning/journal", response_model=List[LearningJournalEntryResponse])
def learning_journal(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    project_id: Optional[str] = Query(None),
    user = Depends(verify_user),
):
    db = SessionLocal()
    try:
        return get_learning_journal(
            db,
            user["id"],
            limit=limit,
            offset=offset,
            project_id=project_id,
        )
    finally:
        db.close()


@app.get("/learning/intelligence", response_model=List[LearningIntelligenceInsightResponse])
def learning_intelligence(
    project_id: Optional[str] = Query(None),
    user = Depends(verify_user),
):
    db = SessionLocal()
    try:
        return get_learning_intelligence(db, user["id"], project_id=project_id)
    finally:
        db.close()


@app.get("/learning/preferences", response_model=LearningPreferencesResponse)
def learning_preferences(
    project_id: Optional[str] = Query(None),
    user = Depends(verify_user),
):
    db = SessionLocal()
    try:
        return get_learning_preferences(db, user["id"], project_id=project_id)
    finally:
        db.close()


@app.get(
    "/projects/{project_id}/topic-relationships",
    response_model=TopicRelationshipGraphResponse,
)
def project_topic_relationships(
    project_id: str,
    min_semantic_similarity: float = Query(
        DEFAULT_MIN_SEMANTIC_SIMILARITY,
        ge=-1,
        le=1,
    ),
    min_shared_chunks: int = Query(
        DEFAULT_MIN_SHARED_CHUNKS,
        ge=0,
    ),
    top_k_per_topic: int = Query(
        DEFAULT_TOP_K_PER_TOPIC,
        ge=1,
        le=50,
    ),
    focus_topic_id: Optional[str] = Query(None),
    focus_topic: Optional[str] = Query(None),
    user = Depends(verify_user),
):
    db = SessionLocal()
    try:
        project = db.execute(
            text("""
                select id
                from projects
                where id = :project_id
                and user_id = :user_id
            """),
            {
                "project_id": project_id,
                "user_id": user["id"],
            },
        ).fetchone()

        if not project:
            raise HTTPException(status_code=404, detail="Project not found")

        return get_topic_relationship_graph(
            db,
            project_id,
            filters=TopicRelationshipFilters(
                min_semantic_similarity=min_semantic_similarity,
                min_shared_chunks=min_shared_chunks,
                top_k_per_topic=top_k_per_topic,
                focus_topic_id=focus_topic_id,
                focus_topic=focus_topic,
            ),
        )
    finally:
        db.close()


@app.post(
    "/projects/{project_id}/topic-relationships/explain",
    response_model=TopicRelationshipExplanationResponse,
)
def explain_project_topic_relationship(
    project_id: str,
    req: TopicRelationshipExplanationRequest,
    user = Depends(verify_user),
):
    db = SessionLocal()
    try:
        project = db.execute(
            text("""
                select id
                from projects
                where id = :project_id
                and user_id = :user_id
            """),
            {
                "project_id": project_id,
                "user_id": user["id"],
            },
        ).fetchone()

        if not project:
            raise HTTPException(status_code=404, detail="Project not found")

        return generate_relationship_explanation(
            db,
            client,
            project_id=project_id,
            topic_a_id=req.topic_a_id,
            topic_b_id=req.topic_b_id,
            study_language=req.study_language or "English",
        )
    finally:
        db.close()


@app.get("/planner/week")
def get_planner_week_without_project():
    raise HTTPException(
        status_code=400,
        detail="project_id is required for Study Planner.",
    )


@app.get("/projects/{project_id}/planner/week")
def get_project_planner_week(project_id: str):
    db = SessionLocal()
    try:
        context = build_real_planner_context(db, project_id=project_id)

        if not context.project:
            raise HTTPException(
                status_code=404,
                detail="Project not found for Study Planner.",
            )

        resolved_project_id = str(context.project["id"])
        repository = PlannerRepository(db)
        evaluation = PlannerStateEvaluator(
            db,
            repository=repository,
        ).evaluate(project_id=resolved_project_id)

        response = serialize_planner_state_evaluation(evaluation)

        if evaluation.state == PlannerState.ACTIVE_WEEK:
            response["week"] = serialize_planner_domain(evaluation.active_week)

        return response
    finally:
        db.close()


@app.post("/projects/{project_id}/planner/week/generate")
@cost.operation("planner")
def generate_project_planner_week(
    project_id: str,
    req: PlannerGenerationConfiguration,
):
    db = SessionLocal()
    try:
        context = build_real_planner_context(db, project_id=project_id)

        if not context.project:
            raise HTTPException(
                status_code=404,
                detail="Project not found for Study Planner.",
            )

        resolved_project_id = str(context.project["id"])
        repository = PlannerRepository(db)
        evaluation = PlannerStateEvaluator(
            db,
            repository=repository,
        ).evaluate(project_id=resolved_project_id)

        if evaluation.state == PlannerState.ACTIVE_WEEK:
            response = serialize_planner_state_evaluation(evaluation)
            response["week"] = serialize_planner_domain(evaluation.active_week)
            return response

        _validate_planner_generation_configuration(
            req=req,
            project_categories=set(context.categories),
            planner_state=evaluation.state,
        )

        analytics = context.analytics
        if should_apply_survey_bootstrap(
            survey=req.survey,
            is_first_study_plan=not _project_has_planner_week_history(
                db,
                resolved_project_id,
            ),
            has_objective_learning_evidence=_project_has_objective_learning_evidence(
                db,
                resolved_project_id,
            ),
        ):
            analytics = apply_survey_bootstrap_bias(
                analytics=context.analytics,
                survey=req.survey,
            )

        generation_context = PlannerContext(
            project=context.project,
            categories=context.categories,
            topics_by_category=context.topics_by_category,
            analytics=analytics,
            preferences=PlannerPreferences(
                question_pace_seconds=req.preferences.questionPaceSeconds,
                question_style=req.preferences.questionStyle,
                priority_categories=tuple(req.preferences.priorityCategories or ()),
            ),
            study_language=req.study_language or context.study_language,
            number_of_sessions=MAX_VISIBLE_PLANNER_MODULES,
            planning_budget_minutes=req.preferences.studyDurationMinutes,
            week_start_date=context.week_start_date,
            week_id=context.week_id,
        )
        week = PlannerEngine().generate_week(generation_context)
        coverage_lifecycle = _planner_coverage_lifecycle_from_week(
            db=db,
            project_id=resolved_project_id,
            week=week,
        )
        additional_modules_remain = _planner_additional_modules_remain(
            context=context,
            week=week,
        )
        week = replace(
            week,
            weekly_statistics=replace(
                week.weekly_statistics,
                metadata={
                    **dict(week.weekly_statistics.metadata or {}),
                    "max_visible_modules": MAX_VISIBLE_PLANNER_MODULES,
                    "additional_modules_remain": additional_modules_remain,
                    **coverage_lifecycle,
                },
            ),
        )
        planning_parameters = {
            **build_planning_parameters(generation_context),
            "plan_type": "study_plan",
            "onboarding_mode": (
                "self_assessment"
                if req.survey
                else "planner_configuration"
            ),
            "studyDurationMinutes": req.preferences.studyDurationMinutes,
            "questionPaceSeconds": req.preferences.questionPaceSeconds,
            "maxVisibleModules": MAX_VISIBLE_PLANNER_MODULES,
            "additionalModulesRemain": additional_modules_remain,
            **coverage_lifecycle,
            "questionStyle": req.preferences.questionStyle,
            "priorityCategories": list(req.preferences.priorityCategories or ()),
            "studyLanguage": req.study_language or context.study_language,
            "survey": req.survey,
        }
        week = repository.save_active_week(
            project_id=resolved_project_id,
            week=week,
            planning_parameters=planning_parameters,
        )

        response = serialize_planner_state_evaluation(
            PlannerStateEvaluator(
                db,
                repository=repository,
            ).evaluate(project_id=resolved_project_id)
        )
        response["week"] = serialize_planner_domain(week)
        response.update(coverage_lifecycle)
        response["next_plan_generated"] = False
        return response
    finally:
        db.close()


@app.post("/projects/{project_id}/planner/week/generate-next")
@cost.operation("planner")
def generate_next_project_planner_week(project_id: str):
    db = SessionLocal()
    try:
        context = build_real_planner_context(db, project_id=project_id)

        if not context.project:
            raise HTTPException(
                status_code=404,
                detail="Project not found for Study Planner.",
            )

        resolved_project_id = str(context.project["id"])
        repository = PlannerRepository(db)
        active_week = repository.load_active_week(project_id=resolved_project_id)

        if not active_week:
            raise HTTPException(
                status_code=400,
                detail="No active Study Plan found for this project.",
            )

        if active_week.plan_type != "study_plan":
            raise HTTPException(
                status_code=400,
                detail="Only completed Study Plans can create a new Study Plan.",
            )

        if not _planner_week_all_modules_completed(active_week):
            raise HTTPException(
                status_code=400,
                detail="Complete the current Study Plan before creating a new one.",
            )

        active_metadata = dict(
            getattr(active_week.weekly_statistics, "metadata", {}) or {}
        )
        if (
            active_metadata.get("professor_mode") == PROFESSOR_MODE_COVERAGE
            and active_metadata.get("coverage_complete") is False
        ):
            next_week = _generate_next_coverage_week(
                db=db,
                project_id=resolved_project_id,
                context=context,
                source_week=active_week,
            )
            response = serialize_planner_state_evaluation(
                PlannerStateEvaluator(
                    db,
                    repository=repository,
                ).evaluate(project_id=resolved_project_id)
            )
            response["week"] = serialize_planner_domain(next_week)
            response.update(
                {
                    "professor_mode": PROFESSOR_MODE_COVERAGE,
                    "coverage_status": _planner_public_coverage_status(
                        COVERAGE_STATUS_INCOMPLETE
                    ),
                    "coverage_complete": False,
                    "next_plan_generated": True,
                    "requires_new_plan": False,
                }
            )
            return response

        previous_parameters = repository.load_week_planning_parameters(active_week.id)
        study_duration_minutes = _planner_parameter_int(
            previous_parameters,
            "studyDurationMinutes",
            "planning_budget_minutes",
            context.planning_budget_minutes,
        )
        question_pace_seconds = _planner_parameter_int(
            previous_parameters,
            "questionPaceSeconds",
            "question_pace_seconds",
            context.preferences.question_pace_seconds,
        )
        question_style = (
            previous_parameters.get("questionStyle")
            or previous_parameters.get("question_style")
            or context.preferences.question_style
        )
        priority_categories = (
            previous_parameters.get("priorityCategories")
            or previous_parameters.get("priority_categories")
            or ()
        )
        study_language = (
            previous_parameters.get("studyLanguage")
            or previous_parameters.get("study_language")
            or active_week.study_language
            or context.study_language
        )

        generation_context = PlannerContext(
            project=context.project,
            categories=context.categories,
            topics_by_category=context.topics_by_category,
            analytics=context.analytics,
            preferences=PlannerPreferences(
                question_pace_seconds=question_pace_seconds,
                question_style=question_style,
                priority_categories=tuple(priority_categories or ()),
            ),
            study_language=study_language,
            number_of_sessions=ADAPTIVE_STUDY_PLAN_MAX_MODULES,
            planning_budget_minutes=study_duration_minutes,
            week_start_date=context.week_start_date,
            week_id=(
                f"{context.project['id']}-study-plan-"
                f"{uuid.uuid4()}"
            ),
        )
        week = PlannerEngine().generate_week(generation_context)
        additional_modules_remain = _planner_additional_modules_remain(
            context=context,
            week=week,
        )
        week = replace(
            week,
            weekly_statistics=replace(
                week.weekly_statistics,
                metadata={
                    **dict(week.weekly_statistics.metadata or {}),
                    "max_visible_modules": ADAPTIVE_STUDY_PLAN_MAX_MODULES,
                    "additional_modules_remain": additional_modules_remain,
                    "source_week_id": active_week.id,
                },
            ),
        )
        planning_parameters = {
            **build_planning_parameters(generation_context),
            "plan_type": "study_plan",
            "onboarding_mode": "adaptive_study_plan",
            "evidence_source": "quiz_flashcard_only",
            "sourceWeekId": active_week.id,
            "studyDurationMinutes": study_duration_minutes,
            "questionPaceSeconds": question_pace_seconds,
            "maxVisibleModules": ADAPTIVE_STUDY_PLAN_MAX_MODULES,
            "additionalModulesRemain": additional_modules_remain,
            "questionStyle": question_style,
            "priorityCategories": list(priority_categories or ()),
            "studyLanguage": study_language,
            "survey": None,
        }

        repository.complete_active_week(project_id=resolved_project_id)
        week = repository.save_active_week(
            project_id=resolved_project_id,
            week=week,
            planning_parameters=planning_parameters,
        )

        response = serialize_planner_state_evaluation(
            PlannerStateEvaluator(
                db,
                repository=repository,
            ).evaluate(project_id=resolved_project_id)
        )
        response["week"] = serialize_planner_domain(week)
        return response
    finally:
        db.close()


@app.post("/projects/{project_id}/planner/assessment/generate")
@cost.operation("planner")
def generate_project_planner_assessment(
    project_id: str,
    req: PlannerGenerationConfiguration,
):
    db = SessionLocal()
    try:
        context = build_real_planner_context(db, project_id=project_id)

        if not context.project:
            raise HTTPException(
                status_code=404,
                detail="Project not found for Study Planner.",
            )

        resolved_project_id = str(context.project["id"])
        repository = PlannerRepository(db)
        evaluation = PlannerStateEvaluator(
            db,
            repository=repository,
        ).evaluate(project_id=resolved_project_id)

        if evaluation.state == PlannerState.ACTIVE_WEEK:
            response = serialize_planner_state_evaluation(evaluation)
            response["week"] = serialize_planner_domain(evaluation.active_week)
            return response

        validation_req = req.model_copy(update={"survey": None})
        _validate_planner_generation_configuration(
            req=validation_req,
            project_categories=set(context.categories),
            planner_state=PlannerState.READY_FOR_FIRST_PLAN,
        )

        generation_context = PlannerContext(
            project=context.project,
            categories=context.categories,
            topics_by_category=context.topics_by_category,
            analytics=context.analytics,
            preferences=PlannerPreferences(
                question_pace_seconds=req.preferences.questionPaceSeconds,
                question_style=req.preferences.questionStyle,
                priority_categories=(),
            ),
            study_language=req.study_language or context.study_language,
            number_of_sessions=0,
            planning_budget_minutes=req.preferences.studyDurationMinutes,
            week_start_date=context.week_start_date,
            week_id=f"{context.project['id']}-assessment-{context.week_start_date.isoformat()}",
        )
        week = PlannerEngine().generate_assessment_week(generation_context)
        planning_parameters = {
            **build_planning_parameters(generation_context),
            "plan_type": "assessment",
            "onboarding_mode": "professor_assessment",
            "studyDurationMinutes": req.preferences.studyDurationMinutes,
            "questionPaceSeconds": req.preferences.questionPaceSeconds,
            "questionStyle": req.preferences.questionStyle,
            "studyLanguage": req.study_language or context.study_language,
            "survey": None,
        }
        week = repository.save_active_week(
            project_id=resolved_project_id,
            week=week,
            planning_parameters=planning_parameters,
        )

        response = serialize_planner_state_evaluation(
            PlannerStateEvaluator(
                db,
                repository=repository,
            ).evaluate(project_id=resolved_project_id)
        )
        response["week"] = serialize_planner_domain(week)
        return response
    finally:
        db.close()


@app.post("/projects/{project_id}/planner/assessment/complete")
def complete_project_planner_assessment(project_id: str):
    db = SessionLocal()
    try:
        context = build_real_planner_context(db, project_id=project_id)

        if not context.project:
            raise HTTPException(
                status_code=404,
                detail="Project not found for Study Planner.",
            )

        repository = PlannerRepository(db)
        active_week = repository.load_active_week(project_id=str(context.project["id"]))

        if not active_week:
            return serialize_planner_state_evaluation(
                PlannerStateEvaluator(
                    db,
                    repository=repository,
                ).evaluate(project_id=str(context.project["id"]))
            )

        if active_week.plan_type != "assessment":
            raise HTTPException(
                status_code=400,
                detail="Active Planner plan is not an assessment.",
            )

        repository.complete_active_week(project_id=str(context.project["id"]))
        return serialize_planner_state_evaluation(
            PlannerStateEvaluator(
                db,
                repository=repository,
            ).evaluate(project_id=str(context.project["id"]))
        )
    finally:
        db.close()


@app.post("/projects/{project_id}/planner/module/complete")
def complete_project_planner_module(
    project_id: str,
    req: PlannerModuleCompletionRequest,
):
    db = SessionLocal()
    try:
        context = build_real_planner_context(db, project_id=project_id)

        if not context.project:
            raise HTTPException(
                status_code=404,
                detail="Project not found for Study Planner.",
            )

        repository = PlannerRepository(db)
        week = repository.complete_daily_plan(
            project_id=str(context.project["id"]),
            session_index=req.session_index,
            session_results=req.session_results,
            professor_debrief=req.professor_debrief or "",
            homework_recommendation=req.homework_recommendation or "",
            study_plan_debrief=req.study_plan_debrief or "",
        )

        if not week:
            raise HTTPException(
                status_code=404,
                detail="No active Study Plan found for this project.",
            )

        lifecycle = _maybe_advance_coverage_after_module_completion(
            db=db,
            project_id=str(context.project["id"]),
            completed_week=week,
        )
        if lifecycle.get("week") is not None:
            week = lifecycle["week"]

        response = serialize_planner_state_evaluation(
            PlannerStateEvaluator(
                db,
                repository=repository,
            ).evaluate(project_id=str(context.project["id"]))
        )
        response["week"] = serialize_planner_domain(week)
        response.update(lifecycle["response_fields"])
        return response
    finally:
        db.close()


@app.post("/projects/{project_id}/planner/professor/activity-debrief")
@cost.operation("planner")
def generate_project_planner_activity_debrief(
    project_id: str,
    req: PlannerProfessorActivityDebriefRequest,
):
    db = SessionLocal()
    try:
        knowledge = _build_active_planner_professor_knowledge(
            db,
            project_id,
            study_language=req.study_language,
        )
        debrief = ProfessorVoiceService().generate_activity_debrief(
            knowledge,
            req.module_index,
            req.activity_result,
        )
        return {"debrief": debrief}
    finally:
        db.close()


@app.post("/projects/{project_id}/planner/professor/module-debrief")
@cost.operation("planner")
def generate_project_planner_module_debrief(
    project_id: str,
    req: PlannerProfessorModuleDebriefRequest,
):
    db = SessionLocal()
    try:
        knowledge = _build_active_planner_professor_knowledge(
            db,
            project_id,
            study_language=req.study_language,
        )
        debrief = ProfessorVoiceService().generate_module_debrief(
            knowledge,
            req.module_index,
            req.module_results,
        )
        return {"debrief": debrief}
    finally:
        db.close()


@app.post("/projects/{project_id}/planner/professor/homework-recommendation")
@cost.operation("planner")
def generate_project_planner_homework_recommendation(
    project_id: str,
    req: PlannerProfessorHomeworkRecommendationRequest,
):
    db = SessionLocal()
    try:
        knowledge = _build_active_planner_professor_knowledge(
            db,
            project_id,
            study_language=req.study_language,
        )
        homework = ProfessorVoiceService().generate_homework_recommendation(
            knowledge,
            req.module_index,
            req.module_results,
        )
        return {
            "homework_recommendation": {
                "text": homework,
                "rationale": "",
                "related_categories": [],
                "estimated_effort": 10,
            }
        }
    finally:
        db.close()


@app.post("/projects/{project_id}/planner/professor/module-question")
@cost.operation("planner")
def answer_project_planner_module_question(
    project_id: str,
    req: PlannerProfessorModuleQuestionRequest,
):
    db = SessionLocal()
    try:
        knowledge = _build_active_planner_professor_knowledge(
            db,
            project_id,
            study_language=req.study_language,
        )
        answer = ProfessorVoiceService().generate_module_question_answer(
            knowledge,
            req.module_index,
            req.module_results,
            req.question,
            [
                {
                    "role": message.role,
                    "content": message.content,
                }
                for message in (req.conversation or [])
            ],
        )
        return {"answer": answer}
    finally:
        db.close()


@app.post("/projects/{project_id}/planner/professor/study-plan-debrief")
@cost.operation("planner")
def generate_project_planner_study_plan_debrief(
    project_id: str,
    req: PlannerProfessorStudyPlanDebriefRequest,
):
    db = SessionLocal()
    try:
        knowledge = _build_active_planner_professor_knowledge(
            db,
            project_id,
            study_language=req.study_language,
        )
        debrief = ProfessorVoiceService().generate_study_plan_debrief(
            knowledge,
            req.study_plan_results,
        )
        return {"debrief": debrief}
    finally:
        db.close()


def _build_active_planner_professor_knowledge(
    db,
    project_id: str,
    study_language: Optional[str] = None,
):
    context = build_real_planner_context(db, project_id=project_id)

    if not context.project:
        raise HTTPException(
            status_code=404,
            detail="Project not found for Study Planner.",
        )

    resolved_project_id = str(context.project["id"])
    week = PlannerRepository(db).load_active_week(project_id=resolved_project_id)

    if not week:
        raise HTTPException(
            status_code=404,
            detail="No active Study Plan found for this project.",
        )

    metadata = dict(week.weekly_statistics.metadata or {})
    max_visible_modules = metadata.get("max_visible_modules")
    resolved_study_language = (
        study_language
        or week.study_language
        or _json_value(metadata, "study_language")
        or _json_value(metadata, "studyLanguage")
        or context.study_language
    )
    context = replace(context, study_language=resolved_study_language)
    week = replace(week, study_language=resolved_study_language)

    return ProfessorKnowledgeBuilder().build(
        context=context,
        week=week,
        max_visible_modules=(
            int(max_visible_modules)
            if isinstance(max_visible_modules, int)
            else None
        ),
        additional_modules_remain=metadata.get("additional_modules_remain"),
    )


def _json_value(value, key: str):
    if isinstance(value, dict):
        return value.get(key)
    return None


def _validate_planner_generation_configuration(
    req: PlannerGenerationConfiguration,
    project_categories: set,
    planner_state: PlannerState,
):
    if req.preferences.studyDurationMinutes not in {30, 45, 60}:
        raise HTTPException(
            status_code=400,
            detail="Invalid study duration.",
        )

    if req.preferences.questionPaceSeconds not in {30, 60, 90, 120}:
        raise HTTPException(
            status_code=400,
            detail="Invalid question pace.",
        )

    if req.preferences.questionStyle not in {"exam", "balanced", "reasoning"}:
        raise HTTPException(
            status_code=400,
            detail="Invalid quiz style.",
        )

    priority_categories = list(req.preferences.priorityCategories or [])
    unique_priority_categories = {
        str(category or "").strip()
        for category in priority_categories
        if str(category or "").strip()
    }

    if len(unique_priority_categories) > MAX_STUDY_PRIORITY_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail="Too many priority categories.",
        )

    invalid_priority_categories = unique_priority_categories - project_categories

    if invalid_priority_categories:
        raise HTTPException(
            status_code=400,
            detail="Invalid priority category.",
        )

    survey = req.survey or {}
    survey_categories = set(survey.keys())
    invalid_categories = survey_categories - project_categories

    if invalid_categories:
        raise HTTPException(
            status_code=400,
            detail="Invalid survey category.",
        )

    if planner_state == PlannerState.NEW_PROJECT:
        missing_categories = project_categories - survey_categories

        if missing_categories:
            raise HTTPException(
                status_code=400,
                detail="Survey is required for every project category.",
            )

    valid_survey_values = {"confident", "practice", "unsure"}

    if any(value not in valid_survey_values for value in survey.values()):
        raise HTTPException(
            status_code=400,
            detail="Invalid survey answer.",
        )


def _project_has_planner_week_history(db, project_id: str) -> bool:
    return bool(
        db.execute(
            text("""
                select 1
                from planner_weeks
                where project_id = :project_id
                limit 1
            """),
            {"project_id": project_id},
        ).fetchone()
    )


def _project_has_objective_learning_evidence(db, project_id: str) -> bool:
    quiz_evidence = db.execute(
        text("""
            select 1
            from quiz_answers qa
            join quiz_questions qq
                on qq.id = qa.question_id
            join quizzes q
                on q.id = qq.quiz_id
            where q.project_id = :project_id
            limit 1
        """),
        {"project_id": project_id},
    ).fetchone()

    if quiz_evidence:
        return True

    flashcard_evidence = db.execute(
        text("""
            select 1
            from flashcard_reviews
            where project_id = :project_id
            limit 1
        """),
        {"project_id": project_id},
    ).fetchone()

    return bool(flashcard_evidence)


def _planner_week_all_modules_completed(week) -> bool:
    return bool(week.daily_plans) and all(
        str(daily_plan.status.value if hasattr(daily_plan.status, "value") else daily_plan.status)
        == "COMPLETED"
        for daily_plan in week.daily_plans
    )


def _planner_parameter_int(
    planning_parameters: dict,
    public_key: str,
    internal_key: str,
    default_value: int,
) -> int:
    value = (
        planning_parameters.get(public_key)
        if planning_parameters.get(public_key) is not None
        else planning_parameters.get(internal_key)
    )

    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default_value)


def _planner_additional_modules_remain(context: PlannerContext, week) -> bool:
    """Return whether project topics remain outside the visible Study Plan."""

    all_topic_ids = {
        str(topic.id)
        for topics in context.topics_by_category.values()
        for topic in topics
        if getattr(topic, "id", None)
    }
    planned_topic_ids = {
        str(topic.id)
        for daily_plan in week.daily_plans
        for allocation in daily_plan.planned_allocations
        for topic in allocation.selected_topics
        if getattr(topic, "id", None)
    }

    return bool(all_topic_ids - planned_topic_ids)


def _planner_coverage_lifecycle_from_week(db, project_id: str, week) -> dict:
    metadata = dict(getattr(week.weekly_statistics, "metadata", {}) or {})
    professor_mode = _get_project_professor_mode(db, project_id)
    coverage_complete = bool(metadata.get("coverage_complete"))
    coverage_status = (
        COVERAGE_STATUS_COMPLETE
        if coverage_complete or professor_mode == PROFESSOR_MODE_ADAPTIVE
        else COVERAGE_STATUS_INCOMPLETE
    )

    return {
        "professor_mode": professor_mode,
        "coverage_status": _planner_public_coverage_status(coverage_status),
        "coverage_complete": coverage_status == COVERAGE_STATUS_COMPLETE,
        "requires_new_plan": False,
    }


def _survey_completed_categories_from_week(week) -> tuple:
    metadata = dict(getattr(week.weekly_statistics, "metadata", {}) or {})
    categories = list(metadata.get("coverage_accepted_categories") or [])

    if not categories:
        categories = [
            allocation.category
            for daily_plan in getattr(week, "daily_plans", ()) or ()
            for allocation in getattr(daily_plan, "planned_allocations", ()) or ()
            if getattr(allocation, "category", None)
        ]

    completed = []
    seen = set()
    for category in categories:
        identity = " ".join(str(category or "").strip().split()).casefold()
        if not identity or identity in seen:
            continue

        completed.append(category)
        seen.add(identity)

    return tuple(completed)


def _merge_survey_completed_categories(*category_groups) -> tuple:
    completed = []
    seen = set()

    for categories in category_groups:
        for category in categories or ():
            identity = " ".join(str(category or "").strip().split()).casefold()
            if not identity or identity in seen:
                continue

            completed.append(category)
            seen.add(identity)

    return tuple(completed)


def _maybe_advance_coverage_after_module_completion(
    db,
    project_id: str,
    completed_week,
) -> dict:
    response_fields = {
        "professor_mode": _get_project_professor_mode(db, project_id),
        "coverage_status": None,
        "coverage_complete": False,
        "next_plan_generated": False,
        "requires_new_plan": False,
    }

    metadata = dict(getattr(completed_week.weekly_statistics, "metadata", {}) or {})
    if metadata.get("professor_mode") != PROFESSOR_MODE_COVERAGE:
        response_fields.update(
            _planner_coverage_lifecycle_from_week(
                db=db,
                project_id=project_id,
                week=completed_week,
            )
        )
        return {"week": completed_week, "response_fields": response_fields}

    if not _planner_week_all_modules_completed(completed_week):
        response_fields.update(
            _planner_coverage_lifecycle_from_week(
                db=db,
                project_id=project_id,
                week=completed_week,
            )
        )
        return {"week": completed_week, "response_fields": response_fields}

    refreshed_context = build_real_planner_context(db, project_id=project_id)
    refreshed_context = replace(
        refreshed_context,
        completed_survey_categories=_merge_survey_completed_categories(
            refreshed_context.completed_survey_categories,
            _survey_completed_categories_from_week(completed_week),
        ),
    )
    coverage_state = evaluate_coverage_state(refreshed_context)

    if coverage_state.complete:
        _set_project_professor_mode(
            db=db,
            project_id=project_id,
            professor_mode=PROFESSOR_MODE_ADAPTIVE,
        )
        completed_week = _update_week_coverage_lifecycle_metadata(
            db=db,
            week=completed_week,
            metadata_updates={
                "professor_mode": PROFESSOR_MODE_ADAPTIVE,
                "coverage_status": COVERAGE_STATUS_COMPLETE,
                "coverage_complete": True,
                "coverage_covered_categories": list(
                    coverage_state.covered_categories
                ),
                "coverage_categories_requiring_coverage": [],
            },
        )
        response_fields.update(
            {
                "professor_mode": PROFESSOR_MODE_ADAPTIVE,
                "coverage_status": _planner_public_coverage_status(
                    COVERAGE_STATUS_COMPLETE
                ),
                "coverage_complete": True,
                "next_plan_generated": False,
                "requires_new_plan": False,
            }
        )
        return {"week": completed_week, "response_fields": response_fields}

    completed_week = _update_week_coverage_lifecycle_metadata(
        db=db,
        week=completed_week,
        metadata_updates={
            "professor_mode": PROFESSOR_MODE_COVERAGE,
            "coverage_status": COVERAGE_STATUS_INCOMPLETE,
            "coverage_complete": False,
            "coverage_covered_categories": list(coverage_state.covered_categories),
            "coverage_categories_requiring_coverage": list(
                coverage_state.categories_requiring_coverage
            ),
        },
    )
    response_fields.update(
        {
            "professor_mode": PROFESSOR_MODE_COVERAGE,
            "coverage_status": _planner_public_coverage_status(
                COVERAGE_STATUS_INCOMPLETE
            ),
            "coverage_complete": False,
            "next_plan_generated": False,
            "requires_new_plan": True,
        }
    )
    return {"week": completed_week, "response_fields": response_fields}


def _generate_next_coverage_week(
    db,
    project_id: str,
    context: PlannerContext,
    source_week,
):
    repository = PlannerRepository(db)
    previous_parameters = repository.load_week_planning_parameters(source_week.id)
    previous_metadata = dict(
        getattr(source_week.weekly_statistics, "metadata", {}) or {}
    )
    study_duration_minutes = _planner_parameter_int(
        previous_parameters,
        "studyDurationMinutes",
        "planning_budget_minutes",
        context.planning_budget_minutes,
    )
    question_pace_seconds = _planner_parameter_int(
        previous_parameters,
        "questionPaceSeconds",
        "question_pace_seconds",
        context.preferences.question_pace_seconds,
    )
    question_style = (
        previous_parameters.get("questionStyle")
        or previous_parameters.get("question_style")
        or context.preferences.question_style
    )
    priority_categories = (
        previous_parameters.get("priorityCategories")
        or previous_parameters.get("priority_categories")
        or ()
    )
    study_language = (
        previous_parameters.get("studyLanguage")
        or previous_parameters.get("study_language")
        or source_week.study_language
        or context.study_language
    )

    generation_context = PlannerContext(
        project=context.project,
        categories=context.categories,
        topics_by_category=context.topics_by_category,
        analytics=context.analytics,
        preferences=PlannerPreferences(
            question_pace_seconds=question_pace_seconds,
            question_style=question_style,
            priority_categories=tuple(priority_categories or ()),
        ),
        study_language=study_language,
        number_of_sessions=MAX_VISIBLE_PLANNER_MODULES,
        planning_budget_minutes=study_duration_minutes,
        week_start_date=context.week_start_date,
        week_id=f"{context.project['id']}-study-plan-{uuid.uuid4()}",
        coverage_continuation_categories=tuple(
            previous_metadata.get("coverage_continuation_order") or ()
        ),
        previously_scheduled_categories=context.previously_scheduled_categories,
        completed_survey_categories=_merge_survey_completed_categories(
            context.completed_survey_categories,
            _survey_completed_categories_from_week(source_week),
        ),
    )
    week = PlannerEngine().generate_week(generation_context)
    coverage_lifecycle = _planner_coverage_lifecycle_from_week(
        db=db,
        project_id=project_id,
        week=week,
    )
    additional_modules_remain = _planner_additional_modules_remain(
        context=context,
        week=week,
    )
    week = replace(
        week,
        weekly_statistics=replace(
            week.weekly_statistics,
            metadata={
                **dict(week.weekly_statistics.metadata or {}),
                "max_visible_modules": MAX_VISIBLE_PLANNER_MODULES,
                "additional_modules_remain": additional_modules_remain,
                "source_week_id": source_week.id,
                **coverage_lifecycle,
            },
        ),
    )
    planning_parameters = {
        **build_planning_parameters(generation_context),
        "plan_type": "study_plan",
        "onboarding_mode": "coverage_continuation",
        "evidence_source": "completed_survey_plans_only",
        "sourceWeekId": source_week.id,
        "studyDurationMinutes": study_duration_minutes,
        "questionPaceSeconds": question_pace_seconds,
        "maxVisibleModules": MAX_VISIBLE_PLANNER_MODULES,
        "additionalModulesRemain": additional_modules_remain,
        **coverage_lifecycle,
        "questionStyle": question_style,
        "priorityCategories": list(priority_categories or ()),
        "studyLanguage": study_language,
        "survey": None,
    }

    repository.complete_active_week(project_id=project_id)
    return repository.save_active_week(
        project_id=project_id,
        week=week,
        planning_parameters=planning_parameters,
    )


def _planner_public_coverage_status(status: str) -> str:
    if status == COVERAGE_STATUS_COMPLETE:
        return "complete"

    if status == COVERAGE_STATUS_INCOMPLETE:
        return "incomplete"

    return str(status or "")


def _get_project_professor_mode(db, project_id: str) -> str:
    row = db.execute(
        text("""
            select coalesce(professor_mode, 'coverage')
            from projects
            where id = :project_id
        """),
        {"project_id": project_id},
    ).fetchone()

    if not row:
        return PROFESSOR_MODE_COVERAGE

    return str(row[0] or PROFESSOR_MODE_COVERAGE)


def _set_project_professor_mode(db, project_id: str, professor_mode: str) -> None:
    db.execute(
        text("""
            update projects
            set professor_mode = :professor_mode
            where id = :project_id
        """),
        {
            "project_id": project_id,
            "professor_mode": professor_mode,
        },
    )
    db.commit()


def _update_week_coverage_lifecycle_metadata(
    db,
    week,
    metadata_updates: dict,
):
    statistics = serialize_planner_domain(week.weekly_statistics)
    statistics["metadata"] = {
        **(statistics.get("metadata", {}) or {}),
        **metadata_updates,
    }
    db.execute(
        text("""
            update planner_weeks
            set weekly_statistics = :weekly_statistics,
                updated_at = CURRENT_TIMESTAMP
            where id = :week_id
        """).bindparams(
            bindparam("weekly_statistics", type_=JSON),
        ),
        {
            "week_id": week.id,
            "weekly_statistics": statistics,
        },
    )
    db.commit()
    return PlannerRepository(db).load_week(week.id) or week


# ======================
# CREATE PROJECT
# ======================

@app.post("/projects")
def create_project(
    data: ProjectCreate,
    user = Depends(verify_user)
):

    user_id = user["id"]
    db = SessionLocal()

    project_id = str(uuid.uuid4())

    db.execute(
        text("""
            insert into projects (id, name, user_id, study_mode, professor_mode)
            values (:id, :name, :user_id, :study_mode, :professor_mode)
        """),
        {
            "id": project_id,
            "name": data.name,
            "user_id": user_id,
            "study_mode": "building",
            "professor_mode": PROFESSOR_MODE_COVERAGE,
        }
    )

    db.commit()
    db.close()

    return {
        "project_id": project_id,
        "name": data.name,
        "study_mode": "building",
        "professor_mode": PROFESSOR_MODE_COVERAGE,
        "study_priority_categories": [],
        "priorityCategories": [],
    }


# ======================
# LIST PROJECTS
# ======================

STUDY_MODULE_STATUSES = {
    "building",
    "taxonomy_ready",
    "pending_study",
    "accepted_for_study",
}
STUDY_MODULE_TAXONOMY_STATUSES = {
    "not_started",
    "building",
    "ready",
    "failed",
}
STUDY_MODULE_ORGANIZATION_MODES = {
    "infer",
    "manual",
    "syllabus",
}
STUDY_MODULE_ORGANIZATION_COLUMNS = {
    "organization_mode",
    "organization_blueprint",
    "organization_source_title",
}


def _table_column_available(db, table_name: str, column_name: str) -> bool:
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", table_name or ""):
        return False

    try:
        count = db.execute(
            text("""
                select count(*)
                from information_schema.columns
                where table_schema = 'public'
                  and table_name = :table_name
                  and column_name = :column_name
            """),
            {
                "table_name": table_name,
                "column_name": column_name,
            },
        ).scalar()
        if int(count or 0) > 0:
            return True
    except Exception:
        pass

    try:
        rows = db.execute(
            text(f"PRAGMA table_info({table_name})")
        ).fetchall()
        return any(row[1] == column_name for row in rows)
    except Exception:
        return False


def _normalize_study_module_organization(
    mode: Optional[str],
    blueprint: Optional[dict],
    source_title: Optional[str],
) -> dict:
    organization_mode = (mode or "infer").strip().lower()
    if organization_mode not in STUDY_MODULE_ORGANIZATION_MODES:
        raise HTTPException(status_code=400, detail="Invalid module organization mode")

    organization_source_title = (source_title or "").strip() or None
    organization_blueprint = blueprint if isinstance(blueprint, dict) else None

    if organization_mode == "manual":
        categories = (organization_blueprint or {}).get("categories")
        if not isinstance(categories, list) or len(categories) == 0:
            raise HTTPException(
                status_code=400,
                detail="Manual organization requires at least one category",
            )

        cleaned_categories = []
        for category in categories:
            if not isinstance(category, dict):
                continue
            name = str(category.get("name") or "").strip()
            description = str(category.get("description") or "").strip()
            if name:
                cleaned_categories.append({
                    "name": name,
                    "description": description,
                })

        if not cleaned_categories:
            raise HTTPException(
                status_code=400,
                detail="Manual organization requires at least one category",
            )

        organization_blueprint = {
            "version": 1,
            "categories": cleaned_categories,
        }

    elif organization_mode == "syllabus":
        syllabus_text = str((organization_blueprint or {}).get("syllabus_text") or "").strip()
        if not syllabus_text:
            raise HTTPException(
                status_code=400,
                detail="Syllabus organization requires index or syllabus text",
            )
        organization_blueprint = {
            "version": 1,
            "syllabus_text": syllabus_text,
        }

    else:
        organization_blueprint = None
        organization_source_title = None

    output_language = (blueprint or {}).get("output_language")
    if output_language is not None:
        if output_language not in {"English", "Italian"}:
            raise HTTPException(status_code=400, detail="Unsupported taxonomy output language")
        organization_blueprint = {**(organization_blueprint or {}), "output_language": output_language}

    return {
        "organization_mode": organization_mode,
        "organization_blueprint": organization_blueprint,
        "organization_source_title": organization_source_title,
    }


def _study_module_organization_columns_available(db) -> bool:
    try:
        count = db.execute(
            text("""
                select count(*)
                from information_schema.columns
                where table_schema = 'public'
                  and table_name = 'study_modules'
                  and column_name in (
                    'organization_mode',
                    'organization_blueprint',
                    'organization_source_title'
                  )
            """)
        ).scalar()
        return int(count or 0) == len(STUDY_MODULE_ORGANIZATION_COLUMNS)
    except Exception:
        return False


def _study_module_organization_select_columns(db) -> str:
    if _study_module_organization_columns_available(db):
        return """
                organization_mode,
                organization_blueprint,
                organization_source_title
        """

    return """
                null as organization_mode,
                null as organization_blueprint,
                null as organization_source_title
    """


def _update_study_module_organization_metadata(
    db,
    module_id: str,
    project_id: str,
    organization: dict,
) -> None:
    if not _study_module_organization_columns_available(db):
        return

    db.execute(
        text("""
            update study_modules
            set
                organization_mode = :organization_mode,
                organization_blueprint = CAST(:organization_blueprint AS jsonb),
                organization_source_title = :organization_source_title
            where id = :module_id
              and project_id = :project_id
        """),
        {
            "module_id": module_id,
            "project_id": project_id,
            "organization_mode": organization["organization_mode"],
            "organization_blueprint": json.dumps(organization["organization_blueprint"])
                if organization["organization_blueprint"] is not None
                else None,
            "organization_source_title": organization["organization_source_title"],
        },
    )


def _get_study_module_organization_metadata(
    db,
    module_id: Optional[str],
) -> dict:
    if not module_id or not _study_module_organization_columns_available(db):
        return {
            "organization_mode": "infer",
            "organization_blueprint": None,
            "organization_source_title": None,
        }

    row = db.execute(
        text("""
            select
                organization_mode,
                organization_blueprint,
                organization_source_title
            from study_modules
            where id = :module_id
        """),
        {"module_id": module_id},
    ).fetchone()

    if not row:
        return {
            "organization_mode": "infer",
            "organization_blueprint": None,
            "organization_source_title": None,
        }

    return {
        "organization_mode": row[0] or "infer",
        "organization_blueprint": row[1],
        "organization_source_title": row[2],
    }


def _extract_blueprint_categories(organization: Optional[dict]) -> List[dict]:
    if not organization:
        return []

    blueprint = organization.get("organization_blueprint")
    if not isinstance(blueprint, dict):
        return []

    mode = (organization.get("organization_mode") or "infer").strip().lower()
    categories: List[dict] = []
    seen = set()

    if mode == "manual":
        for category in blueprint.get("categories") or []:
            if not isinstance(category, dict):
                continue
            name = str(category.get("name") or "").strip()
            if not name:
                continue
            normalized_name = name.upper()
            if normalized_name in seen:
                continue
            seen.add(normalized_name)
            description = str(category.get("description") or "").strip()
            categories.append({
                "name": normalized_name,
                "description": re.sub(r"\s+", " ", description),
                "topic_anchors": _extract_manual_topic_anchors(description),
            })
        return categories

    return []


def _extract_manual_topic_anchors(description: str) -> List[str]:
    text_value = str(description or "").strip()
    if not text_value:
        return []

    # Manual organization descriptions often use semicolons as an intentional
    # mini-syllabus: "Category: anchor; anchor; anchor". Treat those entries as
    # preferred coverage anchors, not as casual prose.
    if ";" in text_value:
        raw_items = re.split(r";+", text_value)
    else:
        raw_items = re.split(r"\n+", text_value)

    anchors = []
    seen = set()
    for raw_item in raw_items:
        item = re.sub(r"\s+", " ", str(raw_item or "")).strip(" .•-*")
        if not item:
            continue
        if len(item) < 3 or len(item) > 120:
            continue
        normalized = item.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        anchors.append(item)
        if len(anchors) >= 24:
            break

    return anchors


def _extract_blueprint_category_names(organization: Optional[dict]) -> List[str]:
    return [
        category["name"]
        for category in _extract_blueprint_categories(organization)
    ]


def _manual_category_anchor_map(organization: Optional[dict]) -> dict:
    return {
        category["name"]: category.get("topic_anchors") or []
        for category in _extract_blueprint_categories(organization)
    }


def _taxonomy_anchor_tokens(text_value: str) -> set:
    stopwords = {
        "a", "an", "and", "as", "at", "by", "for", "in", "into", "of",
        "on", "or", "the", "to", "with", "vs", "versus", "and/or",
        "structure", "function", "physiology", "mechanism", "mechanisms",
        "regulation", "system", "systems",
    }
    tokens = {
        token
        for token in re.findall(
            r"[a-zA-ZÀ-ÖØ-öø-ÿ0-9]+",
            str(text_value or "").casefold(),
        )
        if len(token) >= 3 and token not in stopwords
    }
    return tokens


def _taxonomy_topic_stems(tokens: set) -> set:
    canonical_tokens = {
        "anatomical": "anatomy",
        "articulations": "articulation",
        "characteristics": "characteristic",
        "features": "feature",
        "ribs": "rib",
        "vertebrae": "vertebra",
    }
    stems = set()
    for token in tokens:
        canonical_token = canonical_tokens.get(token, token)
        stems.add(canonical_token)
        for suffix in (
            "zione",
            "zioni",
            "mente",
            "mento",
            "menti",
            "azione",
            "azioni",
            "ing",
            "ed",
            "s",
        ):
            if canonical_token.endswith(suffix) and len(canonical_token) > len(suffix) + 3:
                stems.add(canonical_token[:-len(suffix)])
                break
    return stems


def _taxonomy_normalized_phrase(text_value: str) -> str:
    text_value = unicodedata.normalize("NFKC", str(text_value or ""))
    text_value = re.sub(r"[^a-zA-ZÀ-ÖØ-öø-ÿ0-9]+", " ", text_value.casefold())
    return re.sub(r"\s+", " ", text_value).strip()


def _taxonomy_class_labels(text_value: str) -> set:
    normalized = _taxonomy_normalized_phrase(text_value)
    return set(re.findall(r"\bclass\s+(a|b|ab|c)\b", normalized))


def _manual_anchor_match_score(topic: dict, anchors: List[str]) -> float:
    if not anchors:
        return 0.0

    topic_text = " ".join(
        str(topic.get(field) or "")
        for field in ("title", "topic", "description")
    )
    normalized_topic_text = re.sub(r"\s+", " ", topic_text.casefold())
    topic_tokens = _taxonomy_anchor_tokens(topic_text)
    if not topic_tokens:
        return 0.0

    best_score = 0.0
    for anchor in anchors:
        anchor_text = str(anchor or "").strip()
        if not anchor_text:
            continue

        normalized_anchor = re.sub(r"\s+", " ", anchor_text.casefold())
        anchor_tokens = _taxonomy_anchor_tokens(anchor_text)
        if not anchor_tokens:
            continue

        overlap = topic_tokens & anchor_tokens
        coverage = len(overlap) / max(1, len(anchor_tokens))
        score = coverage

        if normalized_anchor and normalized_anchor in normalized_topic_text:
            score = max(score, 1.0)
        elif len(overlap) >= 2:
            score = max(score, coverage + 0.15)

        best_score = max(best_score, min(score, 1.0))

    return best_score


def _manual_category_name_match_score(topic: dict, category_name: str) -> float:
    topic_text = " ".join(
        str(topic.get(field) or "")
        for field in ("title", "topic", "description")
    )
    normalized_topic = _taxonomy_normalized_phrase(topic_text)
    normalized_category = _taxonomy_normalized_phrase(category_name)
    if not normalized_topic or not normalized_category:
        return 0.0

    topic_class_labels = _taxonomy_class_labels(topic_text)
    category_class_labels = _taxonomy_class_labels(category_name)
    if topic_class_labels or category_class_labels:
        if topic_class_labels & category_class_labels:
            return 0.82
        if topic_class_labels and category_class_labels:
            return 0.0

    category_tokens = _taxonomy_anchor_tokens(category_name)
    topic_tokens = _taxonomy_anchor_tokens(topic_text)
    if not category_tokens or not topic_tokens:
        return 0.0

    overlap = category_tokens & topic_tokens
    if not overlap:
        return 0.0

    category_coverage = len(overlap) / max(1, len(category_tokens))
    topic_coverage = len(overlap) / max(1, len(topic_tokens))
    score = max(category_coverage, min(0.8, topic_coverage + 0.1))

    if normalized_category in normalized_topic:
        score = max(score, 1.0)
    elif len(overlap) >= 2:
        score = max(score, category_coverage + 0.1)

    return min(score, 1.0)


def _manual_category_alias_score(candidate_name: str, allowed_name: str) -> float:
    candidate_phrase = _taxonomy_normalized_phrase(candidate_name)
    allowed_phrase = _taxonomy_normalized_phrase(allowed_name)
    if not candidate_phrase or not allowed_phrase:
        return 0.0
    if candidate_phrase == allowed_phrase:
        return 1.0
    if candidate_phrase in allowed_phrase or allowed_phrase in candidate_phrase:
        return 0.92

    candidate_class_labels = _taxonomy_class_labels(candidate_name)
    allowed_class_labels = _taxonomy_class_labels(allowed_name)
    if candidate_class_labels or allowed_class_labels:
        if candidate_class_labels and allowed_class_labels and not (
            candidate_class_labels & allowed_class_labels
        ):
            return 0.0

    candidate_tokens = _taxonomy_anchor_tokens(candidate_name)
    allowed_tokens = _taxonomy_anchor_tokens(allowed_name)
    if not candidate_tokens or not allowed_tokens:
        return 0.0

    overlap = candidate_tokens & allowed_tokens
    if not overlap:
        return 0.0

    candidate_coverage = len(overlap) / max(1, len(candidate_tokens))
    allowed_coverage = len(overlap) / max(1, len(allowed_tokens))
    sequence_score = SequenceMatcher(None, candidate_phrase, allowed_phrase).ratio()

    score = max(
        min(1.0, candidate_coverage * 0.75 + allowed_coverage * 0.25),
        sequence_score * 0.8,
    )
    if len(candidate_tokens) <= 2 and candidate_coverage >= 1.0:
        score = max(score, 0.82)
    return min(score, 1.0)


def _resolve_manual_category_name(category_name: str, allowed_categories: List[str]) -> str:
    normalized_name = str(category_name or "UNASSIGNED").strip().upper()
    if normalized_name == "UNASSIGNED":
        return "UNASSIGNED"
    if normalized_name in allowed_categories:
        return normalized_name

    scored = sorted(
        (
            (_manual_category_alias_score(normalized_name, allowed_name), allowed_name)
            for allowed_name in allowed_categories
        ),
        reverse=True,
    )
    if not scored:
        return "UNASSIGNED"

    best_score, best_name = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    if best_score >= 0.58 and (best_score - second_score >= 0.12 or best_score >= 0.86):
        return best_name
    return "UNASSIGNED"


def _topic_title_text(topic: dict) -> str:
    return str(topic.get("title") or topic.get("topic") or "").strip()


def _topic_description_text(topic: dict) -> str:
    return str(topic.get("description") or "").strip()


def _topics_have_conflicting_class_labels(topic_a: dict, topic_b: dict) -> bool:
    labels_a = _taxonomy_class_labels(_topic_title_text(topic_a))
    labels_b = _taxonomy_class_labels(_topic_title_text(topic_b))
    return bool(labels_a and labels_b and not (labels_a & labels_b))


def _topic_core_tokens(title: str) -> set:
    generic_topic_words = {
        "anatomy",
        "characteristic",
        "composition",
        "definition",
        "difference",
        "feature",
        "function",
        "functional",
        "general",
        "introduction",
        "overview",
        "structure",
        "structural",
        "type",
    }
    tokens = _taxonomy_topic_stems(_taxonomy_anchor_tokens(title))
    core_tokens = tokens - generic_topic_words
    return core_tokens or tokens


def _manual_duplicate_topic_similarity(topic_a: dict, topic_b: dict) -> float:
    if _topics_have_conflicting_class_labels(topic_a, topic_b):
        return 0.0

    title_a = _topic_title_text(topic_a)
    title_b = _topic_title_text(topic_b)
    phrase_a = _taxonomy_normalized_phrase(title_a)
    phrase_b = _taxonomy_normalized_phrase(title_b)
    if not phrase_a or not phrase_b:
        return 0.0
    if phrase_a == phrase_b:
        return 1.0
    if phrase_a in phrase_b or phrase_b in phrase_a:
        return 0.92

    tokens_a = _taxonomy_anchor_tokens(title_a)
    tokens_b = _taxonomy_anchor_tokens(title_b)
    if not tokens_a or not tokens_b:
        return SequenceMatcher(None, phrase_a, phrase_b).ratio()

    comparable_a = _taxonomy_topic_stems(tokens_a)
    comparable_b = _taxonomy_topic_stems(tokens_b)
    overlap = comparable_a & comparable_b
    if len(overlap) < 2:
        core_a = _topic_core_tokens(title_a)
        core_b = _topic_core_tokens(title_b)
        core_overlap = core_a & core_b
        if (
            len(core_overlap) == 1
            and min(len(core_a), len(core_b)) == 1
            and max(len(core_a), len(core_b)) <= 2
        ):
            return 0.68
        return 0.0

    containment = len(overlap) / max(1, min(len(comparable_a), len(comparable_b)))
    jaccard = len(overlap) / max(1, len(comparable_a | comparable_b))
    sequence_score = SequenceMatcher(None, phrase_a, phrase_b).ratio()
    score = max(jaccard, containment * 0.82, sequence_score * 0.78)

    core_a = _topic_core_tokens(title_a)
    core_b = _topic_core_tokens(title_b)
    core_overlap = core_a & core_b
    if core_overlap:
        core_containment = len(core_overlap) / max(1, min(len(core_a), len(core_b)))
        if core_a == core_b:
            score = max(score, 0.86)
        elif len(core_overlap) >= 2 and core_containment >= 0.67:
            score = max(score, 0.68)

    return score


def _merge_manual_duplicate_topic(primary: dict, duplicate: dict) -> dict:
    merged = dict(primary)
    if "candidate_ids" in primary or "candidate_ids" in duplicate:
        merged["candidate_ids"] = list(primary.get("candidate_ids", [])) + list(duplicate.get("candidate_ids", []))
    primary_description = _topic_description_text(primary)
    duplicate_description = _topic_description_text(duplicate)
    if duplicate_description:
        if not primary_description:
            merged["description"] = duplicate_description
        elif (
            duplicate_description.casefold() not in primary_description.casefold()
            and primary_description.casefold() not in duplicate_description.casefold()
        ):
            merged["description"] = f"{primary_description} {duplicate_description}"
    return merged


def _deduplicate_manual_category_topics(topics: List[dict]) -> List[dict]:
    deduplicated: List[dict] = []
    for topic in topics:
        if not isinstance(topic, dict):
            continue

        duplicate_index = None
        for index, existing_topic in enumerate(deduplicated):
            if _manual_duplicate_topic_similarity(existing_topic, topic) >= 0.62:
                duplicate_index = index
                break

        if duplicate_index is None:
            deduplicated.append(topic)
        else:
            deduplicated[duplicate_index] = _merge_manual_duplicate_topic(
                deduplicated[duplicate_index],
                topic,
            )

    return deduplicated


def _deduplicate_taxonomy_topics(final_data: dict) -> dict:
    cleaned_categories = []
    for category in final_data.get("categories", []) or []:
        if not isinstance(category, dict):
            continue
        cleaned_categories.append({
            **category,
            "topics": _deduplicate_manual_category_topics(
                category.get("topics") or []
            ),
        })

    return {
        **final_data,
        "categories": cleaned_categories,
    }


def _rescue_manual_unassigned_topics(
    grouped_topics: dict,
    organization: Optional[dict],
) -> None:
    unassigned_topics = list(grouped_topics.get("UNASSIGNED") or [])
    if not unassigned_topics:
        return

    anchor_map = _manual_category_anchor_map(organization)
    if not anchor_map:
        return

    rescued = []
    remaining = []

    for topic in unassigned_topics:
        best_category = None
        best_score = 0.0
        for category_name, anchors in anchor_map.items():
            score = max(
                _manual_anchor_match_score(topic, anchors),
                _manual_category_name_match_score(topic, category_name),
            )
            if score > best_score:
                best_category = category_name
                best_score = score

        if best_category and best_score >= 0.45:
            grouped_topics.setdefault(best_category, []).append(topic)
            rescued.append((topic, best_category, best_score))
        else:
            remaining.append(topic)

    grouped_topics["UNASSIGNED"] = remaining
    if rescued:
        print(
            "🧭 MODULE ORGANIZATION GUARD: rescued UNASSIGNED topics",
            [
                {
                    "topic": (
                        topic.get("title")
                        or topic.get("topic")
                        or ""
                    ),
                    "category": category_name,
                    "score": round(score, 3),
                }
                for topic, category_name, score in rescued
            ],
        )


def _uses_authoritative_student_organization(
    organization: Optional[dict],
) -> bool:
    mode = (organization or {}).get("organization_mode") or "infer"
    return (
        str(mode).strip().lower() == "manual"
        and bool(_extract_blueprint_categories(organization))
    )


def _syllabus_text(organization: Optional[dict]) -> str:
    if not organization:
        return ""

    if str(organization.get("organization_mode") or "").strip().lower() != "syllabus":
        return ""

    blueprint = organization.get("organization_blueprint")
    if not isinstance(blueprint, dict):
        return ""

    return str(blueprint.get("syllabus_text") or "").strip()


def _clean_syllabus_line(raw_line: str) -> str:
    line = str(raw_line or "").strip()
    line = re.sub(r"^#{1,6}\s+", "", line)
    line = re.sub(r"^[\-\*\u2022]\s+", "", line)
    return re.sub(r"\s+", " ", line).strip()


def _classify_syllabus_line(line: str) -> dict:
    upper_line = line.upper()

    if re.match(r"^(PARTE|PART)\s+", upper_line):
        return {"level": 1, "kind": "part"}

    if re.match(r"^(CAPITOLO|CHAPTER)\s+", upper_line):
        return {"level": 2, "kind": "chapter"}

    if re.match(
        r"^(SEZIONE|SECTION|UNIT[ÀA]?|MODULO|MODULE|LEZIONE|LESSON|LECTURE)\s+",
        upper_line,
    ):
        return {"level": 2, "kind": "section"}

    dotted_match = re.match(r"^(\d+(?:\.\d+)+)\s*[\).\-\–\—:]?\s+", line)
    if dotted_match:
        return {
            "level": 3 + dotted_match.group(1).count("."),
            "kind": "numbered_subsection",
        }

    integer_match = re.match(r"^(\d+)\s*[\).\-\–\—:]\s+", line)
    if not integer_match:
        integer_match = re.match(r"^(\d+)\s+(?=[^\d\s])", line)
    if integer_match:
        return {"level": 3, "kind": "numbered_item"}

    return {"level": 3, "kind": "heading"}


def _syllabus_display_title(line: str, kind: str) -> str:
    title = str(line or "").strip()

    if kind == "part":
        title = re.sub(
            r"^(PARTE|PART)\s+[^\-–—:]+[\-–—:]\s*",
            "",
            title,
            flags=re.IGNORECASE,
        ).strip()
    elif kind == "chapter":
        title = re.sub(
            r"^(CAPITOLO|CHAPTER)\s+[^\-–—:]+[\-–—:]\s*",
            "",
            title,
            flags=re.IGNORECASE,
        ).strip()
    elif kind == "section":
        title = re.sub(
            r"^(SEZIONE|SECTION|UNIT[ÀA]?|MODULO|MODULE|LEZIONE|LESSON|LECTURE)\s+[^\-–—:]+[\-–—:]\s*",
            "",
            title,
            flags=re.IGNORECASE,
        ).strip()
    elif kind in {"numbered_item", "numbered_subsection"}:
        title = re.sub(
            r"^\d+(?:\.\d+)*\s*[\).\-\–\—:]?\s+",
            "",
            title,
        ).strip()

    title = title.strip(" .")
    return re.sub(r"\s+", " ", title).strip() or line


def _is_structural_syllabus_label(title: str) -> bool:
    normalized = _taxonomy_normalized_phrase(title)
    if not normalized:
        return False
    return bool(re.match(
        r"^(capitolo|chapter|parte|part|sezione|section|unit[àa]?|modulo|module|lezione|lesson|lecture)(?:\s+[ivxlcdm0-9]+)?$",
        normalized,
    ))


def _parse_syllabus_outline(organization: Optional[dict]) -> List[dict]:
    text_value = _syllabus_text(organization)
    if not text_value:
        return []

    outline = []
    stack = []
    for raw_line in text_value.splitlines():
        # Ordinary contents entries carry a start page, not an explicit range.
        # Require a numbered heading or dotted leader to avoid consuming prose.
        contents = re.match(r'^\s*(.+?)\s+(\d+)\s*$', raw_line)
        page_start = None
        if contents and (re.match(r'^\s*(?:\d+(?:\.\d+)*\s|[A-Z]\s)', raw_line)
                         or re.search(r'(?:\.\s*){3,}', contents.group(1))):
            page_start = int(contents.group(2))
            raw_line = re.sub(r'(?:\.\s*){3,}$', '', contents.group(1)).rstrip()
        if re.fullmatch(r'\s*\d+\s*', raw_line):
            continue
        # Optional source anchor is metadata, not another category/topic. The
        # category's display title remains independent of the printed heading.
        anchor = re.match(r'^\s*(?:[-*•]\s*)?Source heading:\s*(.+?)\s*$', raw_line, re.I)
        if anchor:
            parent = next((item for item in reversed(stack) if item.get("page_range")), None)
            if parent is None or parent.get("source_heading"):
                raise ValueError("Source heading must identify one preceding index section")
            parent["source_heading"] = anchor.group(1).strip().strip('"“”')
            continue
        line = _clean_syllabus_line(raw_line)
        if not line or re.fullmatch(r"[-*_]{3,}", line):
            continue
        classification = _classify_syllabus_line(line)
        markdown = re.match(r"^\s*(#{1,6})\s+", raw_line)
        bullet = re.match(r"^(\s*)[-*•]\s+", raw_line)
        level = classification["level"]
        if markdown:
            level = len(markdown.group(1))
        elif outline:
            if classification["kind"] in {"numbered_item", "numbered_subsection"}:
                headings = [x for x in outline if x.get("markdown_heading")]
                if headings:
                    level = headings[-1]["level"] + 1 + (classification["level"] - 3)
            elif bullet:
                level = (stack[-1]["level"] + 1 if stack and stack[-1]["kind"] != "detail"
                         else stack[-1]["level"] if stack else 4)
                classification["kind"] = "detail"
        page_match = re.search(r"\s*\((?:pp?\.|pages?)\s*(\d+)\s*[-–—]\s*(\d+)\)\s*$", line, re.I)
        title_line = line[:page_match.start()] if page_match else line
        while stack and stack[-1]["level"] >= level:
            stack.pop()
        item = {
            "text": line,
            "display_title": _syllabus_display_title(title_line, classification["kind"]),
            "level": level, "kind": classification["kind"],
            "markdown_heading": bool(markdown),
            "parent_index": stack[-1]["index"] if stack else None,
            "index": len(outline),
            "page_range": [int(page_match.group(1)), int(page_match.group(2))] if page_match else None,
            "page_start": page_start,
        }
        outline.append(item)
        stack.append(item)
    # Keep single-page starts explicit: do not guess an end page or assign a
    # shared boundary page wholesale. Source mapping must verify the boundary.
    return outline


def _syllabus_likely_category_items(outline: List[dict]) -> List[dict]:
    explicit_categories = [
        item
        for item in outline
        if item["kind"] in {"chapter", "section"}
        and item.get("display_title")
        and not re.match(r'^(?:practice\s+exercises|exercises|esercizi|solutions\s+to)', item['display_title'], re.I)
        and not _is_structural_syllabus_label(item.get("display_title") or "")
    ]
    if explicit_categories:
        minimum_level = min(item["level"] for item in explicit_categories)
        return [item for item in explicit_categories if item["level"] == minimum_level]

    numbered_items = [
        item
        for item in outline
        if item["kind"] == "numbered_item"
        and item.get("display_title")
        and not _is_structural_syllabus_label(item.get("display_title") or "")
    ]
    parts = [item for item in outline if item["kind"] == "part"]

    # Many university syllabi use PART as a broad container and then place the
    # real course units at integer-numbered level: PART -> 1, 2, 3 -> details.
    # In that shape the numbered units are the best visible DOUNO categories,
    # while PART remains macro context.
    if parts and len(numbered_items) >= 3:
        return numbered_items

    # Plain lists remain supported, but nested bullets never become categories.
    candidates = [item for item in outline
                  if item["kind"] in {"heading", "numbered_item", "part"}
                  and not re.match(r"^(index|indice|syllabus)(?:\s|$)", item["display_title"], re.I)
                  and not _is_structural_syllabus_label(item["display_title"])]
    candidates = [item for item in candidates if not re.match(
        r'^(?:practice\s+exercises|exercises|esercizi|solutions\s+to)', item['display_title'], re.I)]
    if candidates:
        level = min(item["level"] for item in candidates)
        return [item for item in candidates if item["level"] == level]
    return []


def _build_syllabus_structure_instruction(
    organization: Optional[dict],
) -> str:
    outline = _parse_syllabus_outline(organization)
    if not outline:
        return ""

    rendered_lines = []
    for item in outline:
        indent = "  " * max(0, min(item["level"] - 1, 4))
        rendered_lines.append(
            (
                f"{indent}- [{item['kind']}, level {item['level']}] "
                f"{item['text']} "
                f"(display title: {item['display_title']})"
            )
        )

    rendered_outline = "\n".join(rendered_lines)
    likely_category_items = _syllabus_likely_category_items(outline)
    likely_category_titles = [
        item["display_title"]
        for item in likely_category_items
        if item.get("display_title")
    ]
    category_level_explanation = (
        "The index contains explicit chapter/section headings; those are the "
        "best category-level candidates."
        if likely_category_items
        and likely_category_items[0]["kind"] in {"chapter", "section"}
        else (
            "The index uses PART headings as broad containers and integer "
            "numbered items as the real course units. Use the numbered items "
            "as the visible category-level study blocks; keep PART headings "
            "only as macro context."
        )
        if likely_category_items and likely_category_items[0]["kind"] == "numbered_item"
        else "Use the selected top-level educational headings as fixed categories."
        if likely_category_items
        else "No clear category-level candidates were detected."
    )
    likely_category_text = (
        "\n".join(f"- {title}" for title in likely_category_titles)
        if likely_category_titles
        else "- No clear chapter/category headings detected."
    )

    return f"""
                STUDENT-PROVIDED INDEX / SYLLABUS:
                - The pasted text below is structural evidence, not a flat
                  category list.
                - Preserve its source order and hierarchy.
                - Do NOT turn every index line into a category.
                - Interpret likely hierarchy levels:
                  PARTE / PART = broad area or macro context, not normally the
                  visible category if it contains numbered course units.
                  CAPITOLO / CHAPTER = likely category-level teaching block.
                  Numbered items under a PART = likely category-level teaching
                  blocks when no CHAPTER / SECTION headings are present.
                  Numbered items under a CHAPTER / SECTION = likely topic-level
                  material.
                  Dotted numbering = likely subtopic/detail material.
                - If the index is too detailed, create a compact taxonomy by
                  grouping numbered items under the relevant chapter/category.
                - The selected category-level titles are fixed educational units.
                  Do not replace, combine, rename or promote their nested sections
                  into categories. Use nested items as scope for topic assignment.
                - Supplied page ranges are index references, not verified PDF
                  coordinates. Do not invent source ownership from them.
                - When a category comes from an index heading, preserve the
                  source title as written in the index.
                - You may remove structural prefixes such as "CAPITOLO PRIMO –"
                  or "SEZIONE 1 –", but do NOT paraphrase, shorten, or rename
                  the actual title.
                - Example: "CAPITOLO TERZO – Le operazioni di gestione: prime
                  riflessioni" should become "LE OPERAZIONI DI GESTIONE: PRIME
                  RIFLESSIONI", not just "OPERAZIONI DI GESTIONE".
                - For topic-level items, the index is a guide to the correct
                  source structure, not text to copy literally.
                - Convert long topic-level index headings into concise,
                  study-friendly topic titles while preserving their meaning and
                  source order.
                - Do not drift away from the index: a student should recognize
                  where each topic came from in the original outline.
                - Generic index labels such as "Premessa", "Introduzione",
                  "Conclusioni", or "Riepilogo" should usually become context
                  inside the nearest real topic, not standalone topics, unless
                  the uploaded material clearly teaches substantial content
                  under that heading.
                - If two adjacent index lines express the same learning unit,
                  merge them into one topic and preserve the extra detail in
                  the description.

                Category-level interpretation:
                {category_level_explanation}

                Likely category display titles from the index:
                {likely_category_text}

                Parsed syllabus outline:
                {rendered_outline}
            """


def _build_module_organization_instruction(
    organization: Optional[dict],
) -> str:
    mode = (organization or {}).get("organization_mode") or "infer"
    if str(mode).strip().lower() == "syllabus":
        return _build_syllabus_structure_instruction(organization)

    categories = _extract_blueprint_categories(organization)
    if not categories:
        return ""

    category_lines = []
    for category in categories:
        line = f"- {category['name']}"
        if category.get("description"):
            line += f": {category['description']}"
        anchors = category.get("topic_anchors") or []
        if anchors:
            line += (
                "\n  Preferred topic anchors: "
                + "; ".join(anchors)
            )
        category_lines.append(line)

    category_list = "\n".join(category_lines)

    return f"""
                STUDENT-PROVIDED MODULE ORGANIZATION:
                - Organization mode: {mode}.
                - Treat the following category list as the authoritative
                  organization for this Study Module.
                - Do NOT invent alternative category names when a generated
                  topic fits one of these categories.
                - Assign each generated topic to exactly one of these
                  categories whenever possible.
                - Use the category descriptions as semantic assignment hints.
                  A topic should be assigned by the intended meaning of the
                  category, not only by exact word matching.
                - When a category description contains a semicolon-separated
                  list, treat those items as the student's preferred topic
                  anchors for that category.
                - Prefer creating topics that match or consolidate those
                  anchors before inventing different topic titles.
                - Do not copy an anchor if the uploaded material provides no
                  meaningful evidence for it.
                - Create an additional topic outside the anchors only when the
                  uploaded material clearly contains substantial study content
                  that is not covered by the student's anchor list.
                - If a topic is meaningful but does not clearly fit any listed
                  category, place it in the category UNASSIGNED.
                - Keep topic titles and descriptions grounded in the uploaded
                  study material.

                ALLOWED CATEGORIES:
                {category_list}
                - UNASSIGNED
            """


def _build_student_taxonomy_granularity_instruction(
    organization: Optional[dict],
) -> str:
    if not _uses_authoritative_student_organization(organization):
        return ""

    anchor_map = _manual_category_anchor_map(organization)
    anchor_lines = []
    for category_name, anchors in anchor_map.items():
        if anchors:
            anchor_lines.append(
                f"- {category_name}: " + "; ".join(anchors)
            )
    anchor_text = (
        "\n".join(anchor_lines)
        if anchor_lines
        else "- No explicit preferred topic anchors were provided."
    )

    return f"""
                STUDENT TAXONOMY GRANULARITY:
                - The student-provided categories are broad study containers.
                  Do not fragment them into one topic per definition, paragraph,
                  heading, list item, legal article, example, or procedural step.
                - If preferred topic anchors are provided for a category, use
                  them as the first candidate topic set for that category.
                - Prefer matching, merging, or lightly normalizing those anchor
                  titles instead of generating a different topic map from
                  scratch.
                - Before finalizing a category, verify that its preferred
                  anchors with meaningful source evidence are represented by
                  either a matching topic title or a clearly broader topic
                  description.
                - Do not collapse a category to only two or three topics when
                  the student provided many distinct anchors and the uploaded
                  material contains enough evidence for them.
                - Treat anchors as coverage targets: source content related to
                  an anchor should be assigned to that anchor's topic whenever
                  the match is pedagogically reasonable.
                - If multiple anchors are tightly overlapping in the uploaded
                  material, merge them into one broader topic and mention both
                  anchors in the description.
                - If the uploaded material has major content not represented
                  by any anchor, create a new grounded topic rather than hiding
                  that material.
                - A Study Topic should be a meaningful learning unit that can
                  support multiple quiz questions, flashcards, and a focused
                  study session.
                - When several terms or definitions are explained together in
                  the same local passage, merge them into one broader topic and
                  mention the grouped concepts in the description.
                - Prefer fewer, stronger topics inside each student category.
                  As a guideline, compact modules should usually have about
                  3-8 substantial topics per category unless the source clearly
                  contains more independent teaching blocks.
                - Keep topics separate only when they represent distinct
                  learning objectives, different procedural phases, or clearly
                  independent source sections with enough material.
                - Use UNASSIGNED only for meaningful material that genuinely
                  does not fit any student-provided category.
                - In manual mode, UNASSIGNED is a last resort. If a topic
                  overlaps a category anchor, place it in that category rather
                  than UNASSIGNED.

                PREFERRED TOPIC ANCHORS BY CATEGORY:
                {anchor_text}
            """


def _build_student_taxonomy_category_first_instruction(
    organization: Optional[dict],
) -> str:
    if not _uses_authoritative_student_organization(organization):
        return ""

    return """
                STUDENT TAXONOMY STRATEGY:
                - Because the student supplied the module organization, the
                  allowed categories are the PRIMARY structure.
                - First decide which allowed student category the source
                  material belongs to.
                - Only after that, create compact Study Topics inside that
                  category.
                - Do not create a topic first and then loosely fit it into a
                  category. Category assignment comes first.
                - Do not let temporary source headings override the
                  student-provided category structure.
                - If the source contains many small headings or definitions
                  inside one student category, consolidate them into a smaller
                  number of broader topics.
                - The final taxonomy should feel like the student's category
                  list filled with meaningful study units, not like a
                  fragmented index of every sentence or heading in the file.
                - If the student provided preferred topic anchors inside a
                  category description, keep topic generation inside that
                  category aligned with those anchors whenever the uploaded
                  source supports them.
            """


def _build_taxonomy_planning_material(
    all_chunks: List[dict],
    max_chunks: int = 90,
    max_chars_per_chunk: int = 700,
) -> str:
    sampled_chunks = _sample_taxonomy_planning_chunks(
        all_chunks,
        max_chunks=max_chunks,
    )

    material_parts = []
    for chunk in sampled_chunks:
        text_sample = re.sub(
            r"\s+",
            " ",
            str(chunk.get("text") or "")
        ).strip()
        if len(text_sample) > max_chars_per_chunk:
            text_sample = text_sample[:max_chars_per_chunk].rstrip() + "..."

        material_parts.append(
            (
                f"SECTION: {chunk.get('section') or 'GENERAL'}\n"
                f"SOURCE: {chunk.get('document') or 'Document'}"
                f" | PAGE: {chunk.get('page') if chunk.get('page') is not None else 'n/a'}"
                f" | SOURCE_BLOCK: {chunk.get('chunk_id')}\n"
                f"{text_sample}"
            )
        )

    return "\n\n---\n\n".join(material_parts)


def _sample_taxonomy_planning_chunks(
    all_chunks: List[dict],
    max_chunks: int = 90,
) -> List[dict]:
    if not all_chunks:
        return []

    if len(all_chunks) <= max_chunks:
        return list(all_chunks)

    sampled_chunks = []
    step = max(1, math.floor(len(all_chunks) / max_chunks))
    for index in range(0, len(all_chunks), step):
        sampled_chunks.append(all_chunks[index])
        if len(sampled_chunks) >= max_chunks:
            break

    return sampled_chunks


def _normalize_taxonomy_planning_result(
    raw_plan: dict,
    organization: Optional[dict],
) -> dict:
    blueprint_categories = _extract_blueprint_category_names(organization)
    anchor_map = _manual_category_anchor_map(organization)
    allowed_categories = (
        set(blueprint_categories)
        if _uses_authoritative_student_organization(organization)
        else set()
    )
    categories = []
    seen = set()

    for category in raw_plan.get("categories") or []:
        if not isinstance(category, dict):
            continue

        name = str(category.get("name") or "").strip().upper()
        if not name:
            continue

        if allowed_categories and name not in allowed_categories:
            if name != "UNASSIGNED":
                continue

        if name in seen:
            continue

        seen.add(name)
        try:
            target_topic_count = int(category.get("target_topic_count") or 0)
        except Exception:
            target_topic_count = 0

        target_topic_count = max(1, min(target_topic_count or 5, 12))
        anchors = anchor_map.get(name) or []
        anchor_guidance = (
            " Preferred topic anchors: " + "; ".join(anchors)
            if anchors
            else ""
        )

        categories.append({
            "name": name,
            "role": re.sub(
                r"\s+",
                " ",
                (str(category.get("role") or "").strip() + anchor_guidance)
            )[:350],
            "source_focus": re.sub(
                r"\s+",
                " ",
                (str(category.get("source_focus") or "").strip() + anchor_guidance)
            )[:350],
            "topic_granularity": re.sub(
                r"\s+",
                " ",
                (
                    str(category.get("topic_granularity") or "").strip()
                    + anchor_guidance
                )
            )[:350],
            "target_topic_count": target_topic_count,
        })

    if allowed_categories:
        planned_names = {category["name"] for category in categories}
        for category_name in blueprint_categories:
            if category_name not in planned_names:
                categories.append({
                    "name": category_name,
                    "role": "Student-provided category.",
                    "source_focus": "Assign relevant source material by meaning.",
                    "topic_granularity": (
                        "Create a compact set of broad study topics, not one "
                        "topic per local heading or definition."
                        + (
                            " Preferred topic anchors: "
                            + "; ".join(anchor_map.get(category_name) or [])
                            if anchor_map.get(category_name)
                            else ""
                        )
                    ),
                    "target_topic_count": 5,
                })

    return {
        "strategy": re.sub(
            r"\s+",
            " ",
            str(raw_plan.get("strategy") or "").strip()
        )[:600],
        "categories": categories[:30],
        "merge_guidance": re.sub(
            r"\s+",
            " ",
            str(raw_plan.get("merge_guidance") or "").strip()
        )[:600],
    }


def _build_taxonomy_plan_instruction(plan: Optional[dict]) -> str:
    if not plan or not plan.get("categories"):
        return ""

    category_lines = []
    for category in plan["categories"]:
        target = category.get("target_topic_count")
        target_label = f" (target topics: about {target})" if target is not None else ""
        category_lines.append(
            (
                f"- {category['name']}{target_label}: "
                f"{category.get('role') or 'Study category.'} "
                f"Source focus: {category.get('source_focus') or 'Relevant source material.'} "
                f"Granularity: {category.get('topic_granularity') or 'Compact study topics.'}"
            )
        )

    categories_text = "\n".join(category_lines)
    strategy = plan.get("strategy") or (
        "Use source structure and student organization to create compact, "
        "recognizable study units."
    )
    merge_guidance = plan.get("merge_guidance") or (
        "Merge local headings, definitions, and examples when they belong to "
        "the same learning objective."
    )

    return f"""
                TAXONOMY PLANNING GUIDE:
                - Before generating topics, follow this module-level plan.
                - This plan is guidance for taxonomy shape and granularity; it
                  does not replace the source content.
                - Do not create categories or topic granularity that contradicts
                  this plan unless the source material clearly requires it.

                Overall strategy:
                {strategy}

                Planned categories and topic granularity:
                {categories_text}

                Merge guidance:
                {merge_guidance}
            """


def _generate_taxonomy_plan(
    client: OpenAI,
    all_chunks: List[dict],
    language_instruction: str,
    module_organization_instruction: str,
    student_taxonomy_category_first_instruction: str,
    student_taxonomy_granularity_instruction: str,
    organization: Optional[dict],
    diagnostics: Optional[dict] = None,
) -> Optional[dict]:
    # A supplied index is already a plan. Reuse the same parsed categories as
    # final assignment, without an AI rewrite or loss of small sections.
    if (organization or {}).get("organization_mode") == "syllabus":
        categories = _global_organization_categories(organization)
        if diagnostics is not None:
            diagnostics.update(planner_status="supplied_index", planner_ai_calls=0,
                               planner_category_count=len(categories))
        return {
            "strategy": "Preserve the supplied index titles and order. Cover every source area.",
            "categories": [{"name": c["name"], "role": c["description"],
                            "source_focus": "Use the supplied section scope; page ranges require verified source ownership.",
                            "topic_granularity": "Group related details without omitting distinct learning subjects.",
                            "target_topic_count": None} for c in categories],
            "merge_guidance": "Do not merge or rename index categories. Preserve all study material.",
        }
    planning_material = _build_taxonomy_planning_material(all_chunks)
    if not planning_material:
        if diagnostics is not None:
            diagnostics.update({
                "planner_status": "skipped",
                "planner_reason": "no_planning_material",
                "planner_sampled_chunks": 0,
                "planner_prompt_chars": 0,
            })
        return None

    organization_mode = (organization or {}).get("organization_mode") or "infer"
    sampled_chunks = _sample_taxonomy_planning_chunks(all_chunks)
    organization_blueprint = (
        (organization or {}).get("organization_blueprint")
        if isinstance((organization or {}).get("organization_blueprint"), dict)
        else {}
    )
    has_student_categories = bool(_extract_blueprint_category_names(organization))
    has_student_index = bool(
        str(organization_blueprint.get("syllabus_text") or "").strip()
    )

    student_mode_instruction = ""
    if _uses_authoritative_student_organization(organization):
        student_mode_instruction = """
        MANUAL STUDENT ORGANIZATION MODE:
        - The student-provided categories are authoritative.
        - Do not invent alternative categories.
        - Preserve the exact student category names; do not shorten,
          translate, rename, or paraphrase them.
        - Build a plan that fills each student category with a compact number
          of broad, useful study topics.
        - Merge local duplicate or overlapping source items into one useful
          study topic instead of creating repeated topics.
        - If source material does not fit any student category, reserve it for
          UNASSIGNED.
        """
    elif str(organization_mode).strip().lower() == "syllabus":
        student_mode_instruction = """
        SYLLABUS / INDEX MODE:
        - The pasted index is authoritative structural evidence, not a flat
          allowed-category list.
        - Infer a compact category plan from the index hierarchy and the
          uploaded material.
        - Usually, broad chapter-like headings become categories and numbered
          items become topics or topic details.
        - Do not create one category for every index line.
        - Do not preserve excessive index detail if it would fragment the study
          taxonomy.
        - For categories derived from chapter/section headings, preserve the
          source title from the index. Remove only structural prefixes such as
          "CAPITOLO PRIMO –"; do not paraphrase or shorten the actual heading.
        - For topic-level index lines, preserve the meaning and source order,
          but rewrite very long headings into concise study-friendly topic
          titles.
        - Generic lines such as "Premessa", "Introduzione", "Conclusioni", or
          "Riepilogo" should normally be absorbed into the nearest meaningful
          topic rather than becoming standalone topics.
        - The final plan should remain visibly derived from the index, but it
          should not look like a raw table of contents.
        """
    else:
        student_mode_instruction = """
        AUTOMATIC ORGANIZATION MODE:
        - Infer only the major category-level teaching blocks from the source.
        - Do not promote every heading, paragraph title, definition, article,
          numbered item, example, or local list into a category.
        - Smaller headings should usually become topics or details inside a
          broader category.
        - Prefer a compact category plan that a student can recognize and use.
        - Prefer fewer, stronger categories and topics over a fragmented map.
        - Treat examples, brief applications, local warnings, and one-off
          observations as topic details unless they are taught as independent
          study units with substantial source material.
        """

    prompt = f"""
    Act as a document-aware educational taxonomist.

    Your task is NOT to generate the final taxonomy yet.
    Your task is to create a compact TAXONOMY PLAN that will guide later topic
    generation.

    Read the source samples in order and decide:
    - the intended category-level organization;
    - which kind of material belongs in each category;
    - the approximate number of broad Study Topics each category should contain;
    - which local headings, definitions, lists, examples, or legal/article items
      should be merged instead of becoming standalone topics.

    IMPORTANT PRINCIPLE:
    Headings are evidence, not automatic taxonomy nodes.
    Depending on content, a heading may represent:
    - a category;
    - a topic;
    - a local detail inside a topic;
    - or only contextual text.

    {language_instruction}

    {module_organization_instruction}

    {student_taxonomy_category_first_instruction}

    {student_taxonomy_granularity_instruction}

    {student_mode_instruction}

    OUTPUT RULES:
    - Return ONLY valid JSON.
    - Keep the plan compact.
    - Do not list final topics.
    - Do not summarize the whole document.
    - Use category names in the requested taxonomy language.
    - Use UPPERCASE category names.
    - target_topic_count is a guideline, not a hard cap.
    - For compact documents, avoid plans that would produce dozens of topics
      unless the source clearly contains many independent study units.
    - The plan should explicitly encourage merging local examples, repeated
      phase names, small heading variants, and narrow details into broader
      study topics when they serve the same learning objective.

    JSON FORMAT:
    {{
      "strategy": "short overall strategy",
      "categories": [
        {{
          "name": "CATEGORY NAME",
          "role": "what this category should contain",
          "source_focus": "which source areas or concepts belong here",
          "topic_granularity": "how broad topics should be inside this category",
          "target_topic_count": 5
        }}
      ],
      "merge_guidance": "what kinds of small items should be merged"
    }}

    ORGANIZATION MODE:
    {organization_mode}

    SOURCE SAMPLES:
    {planning_material}
    """
    prompt_chars = len(prompt)
    planner_started = time.perf_counter()
    planner_diagnostics = {
        "planner_model": TAXONOMY_PLANNER_MODEL,
        "planner_timeout_seconds": TAXONOMY_PLANNER_REQUEST_TIMEOUT_SECONDS,
        "planner_max_output_tokens": TAXONOMY_PLANNER_MAX_OUTPUT_TOKENS,
        "planner_sampled_chunks": len(sampled_chunks),
        "planner_prompt_chars": prompt_chars,
        "planner_organization_mode": organization_mode,
        "planner_has_student_categories": has_student_categories,
        "planner_has_student_index": has_student_index,
    }
    if diagnostics is not None:
        diagnostics.update(planner_diagnostics)

    print(
        "🧭 TAXONOMY PLANNER REQUEST:",
        {
            "model": TAXONOMY_PLANNER_MODEL,
            "timeout_seconds": TAXONOMY_PLANNER_REQUEST_TIMEOUT_SECONDS,
            "max_output_tokens": TAXONOMY_PLANNER_MAX_OUTPUT_TOKENS,
            "sampled_chunks": len(sampled_chunks),
            "prompt_chars": prompt_chars,
            "organization_mode": organization_mode,
            "has_student_categories": has_student_categories,
            "has_student_index": has_student_index,
        },
    )

    try:
        response = cost.call(client.chat.completions.create, cost_feature="taxonomy", cost_suboperation="plan",
            model=TAXONOMY_PLANNER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            timeout=TAXONOMY_PLANNER_REQUEST_TIMEOUT_SECONDS,
            max_tokens=TAXONOMY_PLANNER_MAX_OUTPUT_TOKENS,
        )
        raw_plan = json.loads(
            response.choices[0].message.content.replace("```json", "").replace("```", "").strip()
        )
        normalized_plan = _normalize_taxonomy_planning_result(raw_plan, organization)
        target_topic_total = sum(
            int(category.get("target_topic_count") or 0)
            for category in normalized_plan.get("categories") or []
        )
        elapsed = time.perf_counter() - planner_started
        success_diagnostics = {
            "planner_status": "success",
            "planner_elapsed_seconds": round(elapsed, 3),
            "planner_category_count": len(normalized_plan.get("categories") or []),
            "planner_target_topic_total": target_topic_total,
        }
        if diagnostics is not None:
            diagnostics.update(success_diagnostics)
        print("🧭 TAXONOMY PLANNER SUCCESS:", success_diagnostics)
        return normalized_plan
    except Exception as exc:
        elapsed = time.perf_counter() - planner_started
        error_diagnostics = {
            "planner_status": "error",
            "planner_elapsed_seconds": round(elapsed, 3),
            "planner_error_type": exc.__class__.__name__,
            "planner_error_message": str(exc)[:300],
        }
        if diagnostics is not None:
            diagnostics.update(error_diagnostics)
        print("🧭 TAXONOMY PLANNER ERROR:", error_diagnostics)
        raise


def _apply_module_organization_category_guard(
    final_data: dict,
    organization: Optional[dict],
    *, deduplicate=True,
) -> dict:
    if not _uses_authoritative_student_organization(organization):
        return final_data

    allowed_category_names = _extract_blueprint_category_names(organization)
    if not allowed_category_names:
        return final_data

    guarded_categories = []
    grouped_topics = {}

    for category in final_data.get("categories", []) or []:
        category_name = str(category.get("name") or "UNASSIGNED").strip().upper()
        category_name = _resolve_manual_category_name(
            category_name,
            allowed_category_names,
        )

        grouped_topics.setdefault(category_name, []).extend(
            category.get("topics") or []
        )

    _rescue_manual_unassigned_topics(grouped_topics, organization)

    for category_name in allowed_category_names:
        topics = grouped_topics.pop(category_name, [])
        if topics:
            guarded_categories.append({
                "name": category_name,
                "topics": (_deduplicate_manual_category_topics(topics) if deduplicate else topics),
            })

    if grouped_topics.get("UNASSIGNED"):
        guarded_categories.append({
            "name": "UNASSIGNED",
            "topics": (_deduplicate_manual_category_topics(grouped_topics["UNASSIGNED"])
                       if deduplicate else grouped_topics["UNASSIGNED"]),
        })

    return {
        **final_data,
        "categories": guarded_categories,
    }


def _syllabus_structural_category_replacements(
    organization: Optional[dict],
) -> List[str]:
    outline = _parse_syllabus_outline(organization)
    replacements = []
    for index, item in enumerate(outline):
        display_title = item.get("display_title") or ""
        if not _is_structural_syllabus_label(display_title):
            continue

        for next_item in outline[index + 1:]:
            next_title = str(next_item.get("display_title") or "").strip()
            if not next_title:
                continue
            if _is_structural_syllabus_label(next_title):
                break
            if next_item.get("kind") in {
                "chapter",
                "section",
                "heading",
                "numbered_item",
            }:
                replacements.append(next_title.upper())
                break

    return replacements


def _apply_syllabus_category_guard(
    final_data: dict,
    organization: Optional[dict],
    *, deduplicate=True,
) -> dict:
    if str((organization or {}).get("organization_mode") or "").strip().lower() != "syllabus":
        return final_data

    replacements = _syllabus_structural_category_replacements(organization)
    if not replacements:
        return _deduplicate_taxonomy_topics(final_data) if deduplicate else final_data

    replacement_index = 0
    guarded_categories = []
    used_names = set()

    for category in final_data.get("categories", []) or []:
        if not isinstance(category, dict):
            continue

        category_name = str(category.get("name") or "").strip().upper()
        if _is_structural_syllabus_label(category_name) and replacement_index < len(replacements):
            category_name = replacements[replacement_index]
            replacement_index += 1

        if not category_name:
            continue

        if category_name in used_names:
            for existing_category in guarded_categories:
                if existing_category["name"] == category_name:
                    existing_category["topics"].extend(category.get("topics") or [])
                    break
            continue

        used_names.add(category_name)
        guarded_categories.append({
            **category,
            "name": category_name,
            "topics": category.get("topics") or [],
        })

    result = {**final_data, "categories": guarded_categories}
    return _deduplicate_taxonomy_topics(result) if deduplicate else result


def _serialize_study_module(row) -> dict:
    return {
        "id": str(row[0]),
        "project_id": str(row[1]),
        "name": row[2],
        "order_index": int(row[3]),
        "created_at": str(row[4]) if row[4] is not None else None,
        "status": row[5],
        "taxonomy_status": row[6],
        "accepted_for_study": bool(row[7]),
        "accepted_at": str(row[8]) if row[8] is not None else None,
        "organization_mode": row[9] if len(row) > 9 else None,
        "organization_blueprint": row[10] if len(row) > 10 else None,
        "organization_source_title": row[11] if len(row) > 11 else None,
    }


def _require_owned_project(db, project_id: str, user_id: str) -> None:
    project = db.execute(
        text("""
            select id
            from projects
            where id = :project_id
              and user_id = :user_id
        """),
        {
            "project_id": project_id,
            "user_id": user_id,
        },
    ).fetchone()

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")


def _fetch_owned_study_module(db, project_id: str, module_id: str, user_id: str):
    organization_columns = _study_module_organization_select_columns(db)
    row = db.execute(
        text(f"""
            select
                m.id,
                m.project_id,
                m.name,
                m.order_index,
                m.created_at,
                m.status,
                m.taxonomy_status,
                m.accepted_for_study,
                m.accepted_at,
                {organization_columns}
            from study_modules m
            join projects p on p.id = m.project_id
            where m.id = :module_id
              and m.project_id = :project_id
              and p.user_id = :user_id
        """),
        {
            "module_id": module_id,
            "project_id": project_id,
            "user_id": user_id,
        },
    ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Study module not found")

    return row


@app.get("/projects")
def list_projects(
    user = Depends(verify_user)
):

    user_id = user["id"]
    db = SessionLocal()

    rows = db.execute(
        text("""
            select
                id,
                name,
                coalesce(study_mode, 'building') as study_mode,
                coalesce(professor_mode, 'coverage') as professor_mode,
                coalesce(study_priority_categories, '[]'::jsonb) as study_priority_categories
            from projects
            where user_id = :user_id
            order by name
        """),
        {"user_id": user_id}
    ).fetchall()

    db.close()

    return {
        "projects": [
            {
                "id": r[0],
                "name": r[1],
                "study_mode": r[2],
                "professor_mode": r[3],
                "study_priority_categories": r[4],
                "priorityCategories": r[4],
            }
            for r in rows
        ]
    }


@app.get("/projects/{project_id}/modules", response_model=StudyModuleListResponse)
def list_study_modules(
    project_id: str,
    user = Depends(verify_user),
):
    user_id = user["id"]
    db = SessionLocal()

    try:
        _require_owned_project(db, project_id, user_id)
        organization_columns = _study_module_organization_select_columns(db)

        rows = db.execute(
            text(f"""
                select
                    id,
                    project_id,
                    name,
                    order_index,
                    created_at,
                    status,
                    taxonomy_status,
                    accepted_for_study,
                    accepted_at,
                    {organization_columns}
                from study_modules
                where project_id = :project_id
                order by order_index asc, created_at asc, id asc
            """),
            {"project_id": project_id},
        ).fetchall()

        return {"modules": [_serialize_study_module(row) for row in rows]}
    finally:
        db.close()


@app.post("/projects/{project_id}/modules", response_model=StudyModuleResponse)
def create_study_module(
    project_id: str,
    data: StudyModuleCreateRequest,
    user = Depends(verify_user),
):
    user_id = user["id"]
    module_name = (data.name or "").strip()

    if not module_name:
        raise HTTPException(status_code=400, detail="Module name is required")

    organization = _normalize_study_module_organization(
        data.organization_mode,
        data.organization_blueprint,
        data.organization_source_title,
    )

    db = SessionLocal()
    module_id = str(uuid.uuid4())

    try:
        _require_owned_project(db, project_id, user_id)

        order_index = db.execute(
            text("""
                select coalesce(max(order_index), 0) + 1
                from study_modules
                where project_id = :project_id
            """),
            {"project_id": project_id},
        ).scalar()

        db.execute(
            text("""
                insert into study_modules (
                    id,
                    project_id,
                    name,
                    order_index,
                    status,
                    taxonomy_status,
                    accepted_for_study
                )
                values (
                    :id,
                    :project_id,
                    :name,
                    :order_index,
                    'building',
                    'not_started',
                    false
                )
            """),
            {
                "id": module_id,
                "project_id": project_id,
                "name": module_name,
                "order_index": order_index,
            },
        )
        _update_study_module_organization_metadata(
            db,
            module_id,
            project_id,
            organization,
        )
        db.commit()

        row = _fetch_owned_study_module(db, project_id, module_id, user_id)
        return _serialize_study_module(row)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@app.get("/projects/{project_id}/modules/{module_id}", response_model=StudyModuleResponse)
def get_study_module(
    project_id: str,
    module_id: str,
    user = Depends(verify_user),
):
    user_id = user["id"]
    db = SessionLocal()

    try:
        row = _fetch_owned_study_module(db, project_id, module_id, user_id)
        return _serialize_study_module(row)
    finally:
        db.close()


@app.patch("/projects/{project_id}/modules/{module_id}", response_model=StudyModuleResponse)
def update_study_module(
    project_id: str,
    module_id: str,
    data: StudyModuleUpdateRequest,
    user = Depends(verify_user),
):
    user_id = user["id"]
    db = SessionLocal()

    try:
        _fetch_owned_study_module(db, project_id, module_id, user_id)
        _lock_taxonomy_scope(db, project_id, module_id)

        updates = {}
        if data.name is not None:
            module_name = data.name.strip()
            if not module_name:
                raise HTTPException(status_code=400, detail="Module name is required")
            updates["name"] = module_name

        if data.status is not None:
            if data.status not in STUDY_MODULE_STATUSES:
                raise HTTPException(status_code=400, detail="Invalid module status")
            updates["status"] = data.status

        if data.taxonomy_status is not None:
            if data.taxonomy_status not in STUDY_MODULE_TAXONOMY_STATUSES:
                raise HTTPException(status_code=400, detail="Invalid taxonomy status")
            updates["taxonomy_status"] = data.taxonomy_status

        if data.accepted_for_study is not None:
            updates["accepted_for_study"] = data.accepted_for_study

        organization_updates_requested = (
            data.organization_mode is not None
            or data.organization_blueprint is not None
            or data.organization_source_title is not None
        )

        if updates:
            set_clauses = []
            params = {
                "module_id": module_id,
                "project_id": project_id,
            }
            for key, value in updates.items():
                set_clauses.append(f"{key} = :{key}")
                params[key] = value

            if data.accepted_for_study is True:
                set_clauses.append("accepted_at = coalesce(accepted_at, CURRENT_TIMESTAMP)")
            elif data.accepted_for_study is False:
                set_clauses.append("accepted_at = null")

            db.execute(
                text(f"""
                    update study_modules
                    set {", ".join(set_clauses)}
                    where id = :module_id
                      and project_id = :project_id
                """),
                params,
            )
            db.commit()

        if organization_updates_requested:
            organization = _normalize_study_module_organization(
                data.organization_mode,
                data.organization_blueprint,
                data.organization_source_title,
            )
            _update_study_module_organization_metadata(
                db,
                module_id,
                project_id,
                organization,
            )
            db.commit()

        row = _fetch_owned_study_module(db, project_id, module_id, user_id)
        return _serialize_study_module(row)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@app.put("/projects/{project_id}/study_priorities")
def update_project_study_priorities(
    project_id: str,
    req: ProjectStudyPrioritiesRequest,
    user = Depends(verify_user),
):
    user_id = user["id"]
    db = SessionLocal()

    try:
        project = db.execute(
            text("""
                select id
                from projects
                where id = :project_id
                  and user_id = :user_id
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
            },
        ).fetchone()

        if not project:
            raise HTTPException(status_code=404, detail="Project not found.")

        raw_priority_categories = (
            req.priority_categories
            if req.priority_categories is not None
            else req.priorityCategories
        ) or []
        priority_categories = []
        seen = set()

        for value in raw_priority_categories:
            category = str(value or "").strip()
            if not category or category in seen:
                continue

            seen.add(category)
            priority_categories.append(category)

        if len(priority_categories) > MAX_STUDY_PRIORITY_CATEGORIES:
            raise HTTPException(
                status_code=400,
                detail="Too many priority categories.",
            )

        rows = db.execute(
            text("""
                select distinct t.category, t.module_id, t.document_id, d.title
                from topics t left join documents d on d.id=CAST(t.document_id AS text)
                where t.project_id = :project_id
                  and t.category is not null
            """),
            {"project_id": project_id},
        ).fetchall()
        project_categories = {category_key(*row) for row in rows if row[0]}
        invalid_categories = set(priority_categories) - project_categories

        if invalid_categories:
            raise HTTPException(
                status_code=400,
                detail="Invalid priority category.",
            )

        db.execute(
            text("""
                update projects
                set study_priority_categories = cast(:priority_categories as jsonb)
                where id = :project_id
                  and user_id = :user_id
            """),
            {
                "project_id": project_id,
                "user_id": user_id,
                "priority_categories": json.dumps(priority_categories),
            },
        )
        db.commit()

        print(
            "PROJECT STUDY PRIORITIES SAVED",
            {
                "project_id": project_id,
                "priority_categories": priority_categories,
            },
        )

        return {
            "project_id": project_id,
            "study_priority_categories": priority_categories,
            "priorityCategories": priority_categories,
        }
    finally:
        db.close()


@app.post("/projects/{project_id}/begin_study")
@app.post("/projects/{project_id}/modules/{module_id}/begin_study")
def begin_project_study(
    project_id: str,
    module_id: Optional[str] = None,
    user = Depends(verify_user)
):
    db = SessionLocal()
    try:
        _require_owned_project(db, project_id, user["id"])
        _lock_taxonomy_scope(db, project_id)
        if module_id is None:
            pending = db.execute(text("""
                select id from study_modules
                where project_id = :project_id and accepted_for_study = false
            """), {"project_id": project_id}).fetchall()
            if len(pending) > 1:
                raise HTTPException(status_code=400, detail="Choose one module to approve")
            if pending:
                module_id = str(pending[0][0])

        if module_id:
            module = db.execute(text("""
                select taxonomy_status, accepted_for_study from study_modules
                where id = :module_id and project_id = :project_id
            """), {"module_id": module_id, "project_id": project_id}).fetchone()
            if not module:
                raise HTTPException(status_code=404, detail="Study module not found")
            if not module[1] and module[0] != "ready":
                raise HTTPException(status_code=409, detail="Wait for this module's topic processing to finish before approving it")
            db.execute(text("""
                update study_modules
                set status = 'accepted_for_study', accepted_for_study = true,
                    accepted_at = coalesce(accepted_at, CURRENT_TIMESTAMP)
                where id = :module_id and project_id = :project_id
            """), {"module_id": module_id, "project_id": project_id})

        db.execute(text("""
            update projects set study_mode = 'learning',
                professor_mode = coalesce(professor_mode, 'coverage')
            where id = :project_id
        """), {"project_id": project_id})
        db.commit()
        return {"project_id": project_id, "module_id": module_id,
                "study_mode": "learning", "professor_mode": PROFESSOR_MODE_COVERAGE}
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# ======================
# DELETE PROJECT
# ======================

@app.delete("/projects/{project_id}")
def delete_project(
    project_id: str,
    user = Depends(verify_user)
):

    user_id = user["id"]
    db = SessionLocal()

    # verifica che il progetto appartenga all'utente
    project = db.execute(
        text("""
            select id
            from projects
            where id = :project_id
            and user_id = :user_id
        """),
        {
            "project_id": project_id,
            "user_id": user_id
        }
    ).fetchone()

    if not project:
        db.close()
        raise HTTPException(status_code=404, detail="Project not found")

    try:
        delete_project_owned_data(db, project_id)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    return {"status": "deleted"}
# ======================
# LIST DOCUMENTS
# ======================

@app.get("/projects/{project_id}/documents/{document_id}/source-review")
def get_document_source_review(project_id: str, document_id: str, user=Depends(verify_user)):
    from taxonomy_source_review import decode_review, snapshot_token, chapter_accepts_source
    db = SessionLocal()
    try:
        _require_owned_project(db, project_id, user["id"])
        if not _table_column_available(db, "documents", "source_review"):
            return {"items": [], "pending_count": 0, "unsupported_candidates": []}
        row = db.execute(text("SELECT module_id, source_review, taxonomy_status FROM documents WHERE id=:d AND project_id=:p"),
                         {"d":document_id, "p":project_id}).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        report = decode_review(row[1])
        if report is None:
            return {"items": [], "pending_count": 0, "unsupported_candidates": []}
        stale = snapshot_token(source_snapshot(db, project_id, row[0], document_id)) != report["source_token"]
        locked = row[2] != "ready"
        try:
            _lock_taxonomy_scope(db, project_id, row[0], document_id, require_editable=True)
        except ValueError:
            locked = True
        sources = {r[0]: r for r in db.execute(text(
            "SELECT id,page,chunk_text FROM chunks WHERE project_id=:p AND document_id=:d"),
            {"p":project_id, "d":document_id})}
        items = [{**e, "page": sources[e["chunk_id"]][1], "text": sources[e["chunk_id"]][2]}
                 for e in report["entries"] if e["status"] == "pending" and e["chunk_id"] in sources]
        topics = [{"id":str(r[0]), "title":r[1], "category":r[2]} for r in db.execute(text(
            "SELECT id,topic,category FROM topics WHERE project_id=:p AND document_id=:d ORDER BY category,topic"),
            {"p":project_id, "d":document_id})]
        owners = {e["chunk_id"]: e.get("chapter_id") for e in report["entries"]}
        linked_scopes = {}
        for tid, cid in db.execute(text("""SELECT tc.topic_id,tc.chunk_id FROM topic_chunks tc
                JOIN topics t ON t.id=tc.topic_id WHERE t.project_id=:p AND t.document_id=:d"""),
                {"p":project_id, "d":document_id}):
            linked_scopes.setdefault(str(tid), set()).add(owners.get(cid))
        for item in items:
            chapter = item.get("chapter_id")
            item["topic_ids"] = [t["id"] for t in topics if chapter_accepts_source(chapter, linked_scopes.get(t["id"]))]
        return {"items":items, "pending_count":sum(e["status"] == "pending" for e in report["entries"]),
                "revision":report["revision"], "locked":locked or stale, "stale":stale,
                "topics":topics, "unsupported_candidates":report.get("unsupported_candidates", [])}
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error))
    finally:
        db.rollback()
        db.close()


@app.patch("/projects/{project_id}/documents/{document_id}/source-review/{chunk_id}")
def update_document_source_review(project_id: str, document_id: str, chunk_id: int,
                                  payload: dict, user=Depends(verify_user)):
    from taxonomy_source_review import decode_review, resolve_source_review
    db = SessionLocal()
    try:
        _require_owned_project(db, project_id, user["id"])
        if not _table_column_available(db, "documents", "source_review"):
            raise HTTPException(status_code=409, detail="Source review is unavailable")
        row = db.execute(text("SELECT module_id FROM documents WHERE id=:d AND project_id=:p"),
                         {"d":document_id, "p":project_id}).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        module = row[0]
        _lock_taxonomy_scope(db, project_id, module, document_id, require_editable=True)
        row = db.execute(text("SELECT source_review,taxonomy_status FROM documents WHERE id=:d AND project_id=:p"),
                         {"d":document_id, "p":project_id}).fetchone()
        report = decode_review(row[0])
        if row[1] != "ready" or report is None:
            raise ValueError("Document is not ready for source review")
        result = resolve_source_review(db, project_id, document_id, report,
            source_snapshot(db, project_id, module, document_id), chunk_id,
            payload.get("revision"), payload.get("action"), payload.get("topic_id"), payload.get("note", ""))
        db.commit()
        return {"revision":result["revision"],
                "pending_count":sum(e["status"] == "pending" for e in result["entries"])}
    except ValueError as error:
        db.rollback()
        raise HTTPException(status_code=409, detail=str(error))
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@app.get("/projects/{project_id}/documents")
def list_documents(
    project_id: str,
    user = Depends(verify_user)
):

    user_id = user["id"]
    db = SessionLocal()

    project = db.execute(
        text("""
            select id from projects
            where id = :project_id
            and user_id = :user_id
        """),
        {
            "project_id": project_id,
            "user_id": user_id
        }
    ).fetchone()

    if not project:
        db.close()
        raise HTTPException(status_code=403, detail="Access denied")

    rows = db.execute(
        text("""
            select
                d.id,
                d.title,
                d.module_id,
                m.name as module_name,
                m.order_index as module_order_index,
                coalesce(m.accepted_for_study, false) as accepted_for_study,
                d.taxonomy_status,
                d.module_order_index
            from documents d
            left join study_modules m on m.id = d.module_id
            where d.project_id = :project_id
            order by
                coalesce(m.order_index, 2147483647) asc,
                coalesce(d.module_order_index, 2147483647) asc,
                d.title asc
        """),
        {"project_id": project_id}
    ).fetchall()

    db.close()

    return {
    "documents": [
        {
            "id": str(r[0]),
            "title": r[1],
            "module_id": str(r[2]) if r[2] else None,
            "module_name": r[3] or None,
            "module_order_index": r[4],
            "accepted_for_study": bool(r[5]),
            "taxonomy_status": r[6],
            "document_order_index": r[7],
        }
        for r in rows
    ]
}
# ======================
# OCR FALLBACK
# ======================

def ocr_pdf_page(pdf_bytes, page_index):

    print(
        f"🖼️ OCR START PAGE {page_index+1}"
    )

    try:

        images = convert_from_bytes(
            pdf_bytes,
            first_page=page_index + 1,
            last_page=page_index + 1
        )

        if not images:
            return ""

        img = images[0]

        text = pytesseract.image_to_string(img)

        return text.strip()

    except Exception as e:

        print("OCR ERROR:", e)

        return ""

# ======================
# TEXT CHUNKING
# ======================

def chunk_text(text, max_chars=1000, overlap=200):

    import re

    paragraphs = re.split(r'\n\s*\n', text)

    chunks = []
    current_chunk = ""

    for p in paragraphs:

        p = p.strip()

        if not p:
            continue

        if len(p) > max_chars:

            start = 0

            while start < len(p):
                end = start + max_chars
                sub = p[start:end]

                chunks.append(sub.strip())

                start += max_chars - overlap

            continue

        if len(current_chunk) + len(p) < max_chars:

            current_chunk += "\n\n" + p

        else:

            chunks.append(current_chunk.strip())

            overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
            current_chunk = overlap_text + "\n\n" + p

    if current_chunk:
        chunks.append(current_chunk.strip())
    print("📄 TOTAL CHUNKS:", len(chunks))
    return chunks

# ======================
# INGEST (WITH PAGE SUPPORT)
# ======================

@app.post("/projects/{project_id}/ingest")
@cost.operation("ingestion")
def ingest(
    project_id: str,
    data: IngestRequest,
    user = Depends(verify_user)
):

    user_id = user["id"]
    db = SessionLocal()

    project = db.execute(
        text("""
            select id from projects
            where id = :project_id
            and user_id = :user_id
        """),
        {
            "project_id": project_id,
            "user_id": user_id
        }
    ).fetchone()

    if not project:
        db.close()
        raise HTTPException(status_code=403, detail="Access denied")

    try:
        require_exercise_role_support(db)
        total_chunks_document = 0
        project_chunk_roles = []
        for doc in data.documents:

            pdf_bytes = base64.b64decode(doc.file_bytes)
            pdf_stream = io.BytesIO(pdf_bytes)

            reader = PdfReader(pdf_stream)
            exercise_filter = ExerciseSectionFilter()

            for page_index, page in enumerate(reader.pages):

                #if page_index > 30:
                #    print("PAGE LIMIT REACHED → STOP")
                #    break
                print(f"PAGE {page_index+1}")
                page_text = page.extract_text()

                if not page_text or not page_text.strip():

                    print(
                        f"⚠️ OCR REQUIRED PAGE {page_index+1}"
                    )

                    page_text = ocr_pdf_page(
                        pdf_bytes,
                        page_index
                    )

                    if not page_text:
                        continue

                classified_chunks, _ = chunk_document_block(
                    page_text, exercise_filter, lambda value: value, chunk_text)
                classified_chunks = [(value, role) for value, role in classified_chunks if len(value) > 100]
                chunks = [value for value, _ in classified_chunks]

                total_chunks_document += len(chunks)

                print("CHUNKS CREATED:", len(chunks))

                print(
                    f"📄 PAGE {page_index+1} -> {len(chunks)} CHUNKS"
                )

                for chunk_index, chunk in enumerate(chunks):
                    clean_topic = normalize_string(doc.title) if doc.title else "General"
                    chunk_role = classified_chunks[chunk_index][1] or classify_chunk_role(
                        chunk,
                        page_number=page_index + 1,
                        doc_title=doc.title,
                    )
                    project_chunk_roles.append(chunk_role)

                    emb = cost.call(client.embeddings.create, cost_feature="ingestion", cost_suboperation="legacy_embedding",
                        model="text-embedding-3-small",
                        input=chunk
                    )
                    print("EMBEDDING CHUNK...")
                    embedding = emb.data[0].embedding
                    embedding_str = "[" + ",".join(map(str, embedding)) + "]"

                    db.execute(
                        text("""
                            insert into chunks
                            (
                                project_id,
                                doc_title,
                                chunk_text,
                                embedding,
                                page,
                                chunk_role
                            )
                            values
                            (
                                :project_id,
                                :doc_title,
                                :chunk_text,
                                CAST(:embedding AS vector),
                                :page,
                                :chunk_role
                            )
                        """),
                        {
                            "project_id": project_id,
                            "doc_title": doc.title,
                            "chunk_text": chunk,
                            "embedding": embedding_str,
                            "page": page_index + 1,
                            "topic": clean_topic,
                            "chunk_role": chunk_role,
                        }
                    )
                    
                    
                
                if (page_index + 1) % 10 == 0:
                    db.commit()
                    print(
                        f"💾 PARTIAL COMMIT PAGE {page_index+1}"
                    )   
                         
        print("START DOCUMENT:", doc.title)

        print(
            "📚 DOCUMENT TOTAL CHUNKS:",
            total_chunks_document
        )
        log_chunk_role_counts(project_chunk_roles)
        db.commit()

    except Exception as e:
        db.rollback()
        db.close()
        raise HTTPException(status_code=500, detail=str(e))

    db.close()
    return {"status": "ok"}

def should_hide_topic(topic_title: str):

    t = topic_title.lower().strip()

    weak_patterns = [
        "deep muscles",
        "superficial muscles",
        "compartments of",
        "muscles of the posterior compartment",
        "muscles of the anterior compartment",
        "pronators and supinators",
        "muscle origins and insertions",
        "actions and innervation",
    ]

    return any(p in t for p in weak_patterns)

def rebalance_taxonomy(final_data):

    MIN_TOPICS_PER_CATEGORY = 2

    categories = final_data.get("categories", [])

    strong_categories = []
    weak_topics = []

    # separa categorie forti/deboli
    for cat in categories:

        topics = cat.get("topics", [])

        if len(topics) >= MIN_TOPICS_PER_CATEGORY:
            strong_categories.append(cat)
        else:
            weak_topics.extend(topics)

    # fallback
    if not strong_categories:
        return final_data

    # category più grande
    main_category = max(
        strong_categories,
        key=lambda c: len(c.get("topics", []))
    )

    # sposta topic deboli
    main_category["topics"].extend(weak_topics)

    return {
        "categories": strong_categories
    }


@dataclass(frozen=True)
class TaxonomyTopicLedgerEntry:
    ledger_id: str
    original_category: str
    topic: str
    description: str
    importance: object
    source_position: tuple
    embedding: tuple


def _taxonomy_dot(vector_a, vector_b):
    return sum(
        value_a * value_b
        for value_a, value_b in zip(vector_a, vector_b)
    )


def _taxonomy_unit_vector(vector):
    magnitude = math.sqrt(_taxonomy_dot(vector, vector))

    if magnitude <= 0:
        raise ValueError("Taxonomy consolidation received a zero embedding")

    return tuple(value / magnitude for value in vector)


def _taxonomy_centroid(vectors):
    if not vectors:
        raise ValueError("Cannot calculate a centroid without topic embeddings")

    dimensions = len(vectors[0])
    centroid = [
        sum(vector[index] for vector in vectors) / len(vectors)
        for index in range(dimensions)
    ]

    return _taxonomy_unit_vector(centroid)


def _taxonomy_vector_metrics(vectors):
    centroid = _taxonomy_centroid(vectors)
    cohesion = sum(
        _taxonomy_dot(vector, centroid)
        for vector in vectors
    ) / len(vectors)

    if len(vectors) < 2:
        minimum_pair_similarity = 1.0
    else:
        minimum_pair_similarity = min(
            _taxonomy_dot(vectors[left], vectors[right])
            for left in range(len(vectors))
            for right in range(left + 1, len(vectors))
        )

    return {
        "centroid": centroid,
        "cohesion": cohesion,
        "maximum_spread": 1.0 - minimum_pair_similarity,
    }


def _normalize_category_name(category_name):
    normalized = "".join(
        character
        for character in unicodedata.normalize(
            "NFKD",
            (category_name or "").lower()
        )
        if not unicodedata.combining(character)
    )
    normalized = re.sub(r"[^a-z0-9 ]+", " ", normalized)

    normalized_tokens = []
    suffixes = (
        "zioni",
        "zione",
        "iche",
        "ici",
        "ale",
        "ali",
        "ica",
        "ico",
        "i",
        "e",
        "s",
    )

    for token in normalized.split():
        normalized_token = token

        for suffix in suffixes:
            if (
                len(normalized_token) > len(suffix) + 3
                and normalized_token.endswith(suffix)
            ):
                normalized_token = normalized_token[:-len(suffix)]
                break

        normalized_tokens.append(normalized_token)

    return " ".join(normalized_tokens), set(normalized_tokens)


def _category_lexical_similarity(category_a, category_b):
    normalized_a, tokens_a = _normalize_category_name(category_a)
    normalized_b, tokens_b = _normalize_category_name(category_b)
    token_union = tokens_a | tokens_b
    token_jaccard = (
        len(tokens_a & tokens_b) / len(token_union)
        if token_union
        else 0.0
    )
    character_similarity = SequenceMatcher(
        None,
        normalized_a,
        normalized_b
    ).ratio()

    return (
        (0.60 * token_jaccard)
        + (0.40 * character_similarity)
    )


_CATEGORY_NAME_NOISE_TOKENS = {
    "a",
    "an",
    "and",
    "case",
    "cases",
    "casi",
    "dei",
    "del",
    "della",
    "delle",
    "dell",
    "di",
    "e",
    "example",
    "examples",
    "general",
    "generale",
    "in",
    "of",
    "overview",
    "panoramica",
    "the",
    "tipi",
    "tipologie",
    "type",
    "types",
}


def _category_core_tokens(category_name):
    _, normalized_tokens = _normalize_category_name(category_name)

    return {
        token
        for token in normalized_tokens
        if token not in _CATEGORY_NAME_NOISE_TOKENS
    }


def _category_name_quality(category_name):
    normalized_name, normalized_tokens = _normalize_category_name(
        category_name
    )
    core_tokens = _category_core_tokens(category_name)
    noise_count = len(normalized_tokens - core_tokens)
    token_count = len(normalized_tokens)
    generic_penalty = 1 if any(
        token in {
            "general",
            "generale",
            "overview",
            "panoramica",
            "case",
            "cases",
            "casi",
            "type",
            "types",
            "tipi",
            "tipologie",
        }
        for token in normalized_tokens
    ) else 0

    return (
        generic_penalty,
        noise_count,
        token_count,
        len(normalized_name),
        category_name,
    )


def _category_alias_token_match_count(tokens_a, tokens_b):
    matched_tokens_b = set()
    match_count = 0

    for token_a in sorted(tokens_a):
        best_token_b = None

        for token_b in sorted(tokens_b - matched_tokens_b):
            common_prefix_length = len(
                os.path.commonprefix((token_a, token_b))
            )

            if (
                token_a == token_b
                or common_prefix_length >= 5
            ):
                best_token_b = token_b
                break

        if best_token_b is not None:
            matched_tokens_b.add(best_token_b)
            match_count += 1

    return match_count


def _is_category_alias(metrics, profiles):
    category_a = metrics["category_a"]
    category_b = metrics["category_b"]
    profile_a = profiles[category_a]
    profile_b = profiles[category_b]
    topic_count_a = profile_a["topic_count"]
    topic_count_b = profile_b["topic_count"]
    combined_topic_count = topic_count_a + topic_count_b
    size_ratio = (
        max(topic_count_a, topic_count_b)
        / min(topic_count_a, topic_count_b)
    )
    core_tokens_a = _category_core_tokens(category_a)
    core_tokens_b = _category_core_tokens(category_b)
    exact_core_alias = (
        bool(core_tokens_a)
        and core_tokens_a == core_tokens_b
    )
    core_token_matches = _category_alias_token_match_count(
        core_tokens_a,
        core_tokens_b,
    )
    normalized_core_alias = (
        bool(core_tokens_a)
        and len(core_tokens_a) == len(core_tokens_b)
        and core_token_matches == len(core_tokens_a)
    )
    meaningful_containment = (
        bool(core_tokens_a)
        and bool(core_tokens_b)
        and core_tokens_a != core_tokens_b
        and (
            core_tokens_a < core_tokens_b
            or core_tokens_b < core_tokens_a
        )
    )

    strict_alias = (
        not meaningful_containment
        and core_token_matches >= 2
        and size_ratio
        <= CATEGORY_QUALITY_BALANCED_ALIAS_MAX_SIZE_RATIO
        and
        metrics["lexical_similarity"]
        >= CATEGORY_LEXICAL_ALIAS_THRESHOLD
        and metrics["centroid_similarity"]
        >= CATEGORY_ALIAS_CENTROID_THRESHOLD
        and metrics["cross_topic_affinity"]
        >= CATEGORY_ALIAS_AFFINITY_THRESHOLD
    )
    quality_alias = (
        not meaningful_containment
        and core_token_matches >= 2
        and size_ratio
        <= CATEGORY_QUALITY_BALANCED_ALIAS_MAX_SIZE_RATIO
        and combined_topic_count
        <= CATEGORY_QUALITY_ALIAS_MAX_TOPICS
        and metrics["lexical_similarity"]
        >= CATEGORY_QUALITY_ALIAS_LEXICAL_THRESHOLD
        and metrics["centroid_similarity"]
        >= CATEGORY_QUALITY_ALIAS_CENTROID_THRESHOLD
        and metrics["cross_topic_affinity"]
        >= CATEGORY_QUALITY_ALIAS_AFFINITY_THRESHOLD
    )
    core_alias = (
        (exact_core_alias or normalized_core_alias)
        and size_ratio <= CATEGORY_QUALITY_ALIAS_MAX_SIZE_RATIO
        and combined_topic_count
        <= CATEGORY_QUALITY_ALIAS_MAX_TOPICS
        and metrics["centroid_similarity"] >= 0.68
        and metrics["cross_topic_affinity"] >= 0.58
    )

    if strict_alias:
        return "strict_lexical_semantic_alias"

    if core_alias:
        return "normalized_name_alias"

    if quality_alias:
        return "balanced_lexical_semantic_alias"

    return None


def _category_cross_topic_affinity(vectors_a, vectors_b):
    forward_affinity = sum(
        max(
            _taxonomy_dot(vector_a, vector_b)
            for vector_b in vectors_b
        )
        for vector_a in vectors_a
    ) / len(vectors_a)

    reverse_affinity = sum(
        max(
            _taxonomy_dot(vector_b, vector_a)
            for vector_a in vectors_a
        )
        for vector_b in vectors_b
    ) / len(vectors_b)

    return 0.5 * (forward_affinity + reverse_affinity)


def build_immutable_taxonomy_ledger(final_data):
    import time as ledger_time
    started = ledger_time.monotonic()
    ledger_entries = []
    pending_embeddings = []
    embedding_calls = 0

    for category_index, category in enumerate(
        final_data.get("categories", [])
    ):
        original_category = (
            category.get("name") or "GENERAL"
        ).strip().upper()

        for topic_index, topic_object in enumerate(
            category.get("topics", [])
        ):
            topic_title = (
                topic_object.get("title")
                or topic_object.get("topic")
                or ""
            ).strip()

            if not topic_title:
                continue

            description = (
                topic_object.get("description") or ""
            ).strip()
            importance = topic_object.get("importance", 5)
            embedding_input = (
                f"{original_category} - "
                f"{topic_title}: "
                f"{description}"
            )
            embedding = topic_object.get("embedding")
            if embedding is None:
                pending_embeddings.append((len(ledger_entries), embedding_input))
            else:
                embedding = tuple(embedding)

            ledger_entries.append(
                dict(
                    ledger_id=f"T{len(ledger_entries) + 1:04d}",
                    original_category=original_category,
                    topic=topic_title,
                    description=description,
                    importance=importance,
                    source_position=(category_index, topic_index),
                    embedding=embedding,
                )
            )

    if not ledger_entries:
        raise ValueError("Cannot consolidate an empty taxonomy")

    # Bound request count and payload bytes without changing any input text.
    # Response indices, not provider response order, identify each embedding.
    offset = 0
    while offset < len(pending_embeddings):
        batch, byte_count = [], 0
        while offset < len(pending_embeddings) and len(batch) < 32:
            item = pending_embeddings[offset]
            size = len(item[1].encode("utf-8"))
            if batch and byte_count + size > 64000:
                break
            batch.append(item)
            byte_count += size
            offset += 1
        embedding_calls += 1
        response = cost.call(client.embeddings.create, cost_feature="taxonomy",
            cost_suboperation="topic_embedding", model="text-embedding-3-small",
            input=[body for _, body in batch])
        received = {}
        for item in response.data:
            index = item.index
            if type(index) is not int or not 0 <= index < len(batch) or index in received:
                raise ValueError("Invalid embedding batch response index")
            received[index] = tuple(item.embedding)
        if len(received) != len(batch):
            raise ValueError("Incomplete embedding batch response")
        for index, (position, _) in enumerate(batch):
            ledger_entries[position]["embedding"] = received[index]
    ledger_entries = [TaxonomyTopicLedgerEntry(**entry) for entry in ledger_entries]
    print("TAXONOMY LEDGER EMBEDDINGS:", {"topics": len(ledger_entries),
          "inputs": len(pending_embeddings), "calls": embedding_calls,
          "seconds": round(ledger_time.monotonic() - started, 3)})

    ledger_ids = [entry.ledger_id for entry in ledger_entries]

    if len(ledger_ids) != len(set(ledger_ids)):
        raise ValueError("Immutable topic ledger contains duplicate IDs")

    return tuple(ledger_entries)


def _build_category_profiles(topic_ledger):
    category_entries = {}

    for entry in topic_ledger:
        category_entries.setdefault(
            entry.original_category,
            []
        ).append(entry)

    profiles = {}

    for category_name, entries in category_entries.items():
        vectors = [
            _taxonomy_unit_vector(entry.embedding)
            for entry in entries
        ]
        metrics = _taxonomy_vector_metrics(vectors)
        profiles[category_name] = {
            "name": category_name,
            "entries": tuple(entries),
            "vectors": tuple(vectors),
            "topic_count": len(entries),
            **metrics,
        }

    return profiles


def _build_category_pair_metrics(profiles):
    category_names = sorted(profiles)
    pair_metrics = {}

    for left_index, category_a in enumerate(category_names):
        profile_a = profiles[category_a]

        for category_b in category_names[left_index + 1:]:
            profile_b = profiles[category_b]
            centroid_similarity = _taxonomy_dot(
                profile_a["centroid"],
                profile_b["centroid"]
            )
            cross_topic_affinity = _category_cross_topic_affinity(
                profile_a["vectors"],
                profile_b["vectors"]
            )
            lexical_similarity = _category_lexical_similarity(
                category_a,
                category_b
            )
            combined_vectors = (
                profile_a["vectors"]
                + profile_b["vectors"]
            )
            merged_metrics = _taxonomy_vector_metrics(
                combined_vectors
            )
            combined_topic_count = (
                profile_a["topic_count"]
                + profile_b["topic_count"]
            )
            weighted_source_cohesion = (
                (
                    profile_a["cohesion"]
                    * profile_a["topic_count"]
                )
                + (
                    profile_b["cohesion"]
                    * profile_b["topic_count"]
                )
            ) / combined_topic_count
            cohesion_loss = max(
                0.0,
                weighted_source_cohesion
                - merged_metrics["cohesion"]
            )
            cohesion_retention = max(
                0.0,
                min(
                    1.0,
                    1.0
                    - (
                        cohesion_loss
                        / CATEGORY_MAX_COHESION_LOSS
                    )
                )
            )
            merge_score = (
                (0.45 * centroid_similarity)
                + (0.30 * cross_topic_affinity)
                + (0.15 * lexical_similarity)
                + (0.10 * cohesion_retention)
            )

            pair_metrics[(category_a, category_b)] = {
                "category_a": category_a,
                "category_b": category_b,
                "centroid_similarity": centroid_similarity,
                "cross_topic_affinity": cross_topic_affinity,
                "lexical_similarity": lexical_similarity,
                "cohesion_retention": cohesion_retention,
                "cohesion_loss": cohesion_loss,
                "merged_cohesion": merged_metrics["cohesion"],
                "maximum_spread": merged_metrics["maximum_spread"],
                "merge_score": merge_score,
            }

    return pair_metrics


def _category_pair_key(category_a, category_b):
    return tuple(sorted((category_a, category_b)))


def _calculate_category_size_limit(profiles):
    total_topics = sum(
        profile["topic_count"]
        for profile in profiles.values()
    )
    largest_original_category = max(
        profile["topic_count"]
        for profile in profiles.values()
    )
    relative_limit = math.ceil(
        total_topics * CATEGORY_MAX_PROJECT_FRACTION
    )

    return min(
        max(largest_original_category, relative_limit),
        CATEGORY_ABSOLUTE_TOPIC_LIMIT
    )


def _choose_canonical_category_name(group, profiles):
    ordered_group = sorted(group)

    if len(ordered_group) == 1:
        return ordered_group[0]

    ranked_names = []

    for category_name in ordered_group:
        other_names = [
            other_name
            for other_name in ordered_group
            if other_name != category_name
        ]
        centrality = sum(
            _taxonomy_dot(
                profiles[category_name]["centroid"],
                profiles[other_name]["centroid"]
            )
            for other_name in other_names
        ) / len(other_names)
        ranked_names.append(
            (
                _category_name_quality(category_name),
                -centrality,
                -profiles[category_name]["topic_count"],
                category_name,
            )
        )

    return min(ranked_names)[3]


def consolidate_taxonomy_categories_v1(topic_ledger):
    profiles = _build_category_profiles(topic_ledger)
    category_names = sorted(profiles)

    if len(category_names) < 2:
        identity_mapping = {
            category_name: category_name
            for category_name in category_names
        }
        final_groups = [
            {
                "canonical_category": category_name,
                "source_categories": [category_name],
                "topic_count": profiles[category_name]["topic_count"],
            }
            for category_name in category_names
        ]
        diagnostics = build_taxonomy_quality_diagnostics(
            topic_ledger=topic_ledger,
            category_mapping=identity_mapping,
            final_groups=final_groups,
            accepted_merges=[],
        )

        return {
            "mapping": identity_mapping,
            "groups": final_groups,
            "accepted_merges": [],
            "rejected_merges": [],
            "category_size_limit": (
                profiles[category_names[0]]["topic_count"]
                if category_names
                else 0
            ),
            "diagnostics": diagnostics,
        }

    pair_metrics = _build_category_pair_metrics(profiles)
    neighbor_count = min(
        CATEGORY_RECIPROCAL_NEIGHBORS,
        len(category_names) - 1
    )
    nearest_neighbors = {}

    for category_name in category_names:
        ranked_neighbors = sorted(
            (
                (
                    -_taxonomy_dot(
                        profiles[category_name]["centroid"],
                        profiles[other_name]["centroid"]
                    ),
                    other_name,
                )
                for other_name in category_names
                if other_name != category_name
            )
        )
        nearest_neighbors[category_name] = {
            other_name
            for _, other_name in ranked_neighbors[:neighbor_count]
        }

    candidate_edges = []
    rejected_merges = []

    for pair_key, metrics in pair_metrics.items():
        category_a, category_b = pair_key
        reciprocal_neighbors = (
            category_b in nearest_neighbors[category_a]
            and category_a in nearest_neighbors[category_b]
        )
        alias_reason = _is_category_alias(
            metrics,
            profiles,
        )
        score_valid = (
            metrics["merge_score"]
            >= CATEGORY_MERGE_SCORE_THRESHOLD
        )

        if reciprocal_neighbors and (score_valid or alias_reason):
            candidate_edges.append({
                **metrics,
                "candidate_reason": (
                    alias_reason
                    or "merge_score_above_threshold"
                ),
            })
        elif reciprocal_neighbors:
            rejected_merges.append({
                **metrics,
                "reason": "merge_score_below_threshold",
            })

    candidate_edges.sort(
        key=lambda edge: (
            -edge["merge_score"],
            edge["category_a"],
            edge["category_b"],
        )
    )

    groups = {
        category_name: {category_name}
        for category_name in category_names
    }
    group_owner = {
        category_name: category_name
        for category_name in category_names
    }
    accepted_merges = []
    category_size_limit = _calculate_category_size_limit(
        profiles
    )

    for edge in candidate_edges:
        category_a = edge["category_a"]
        category_b = edge["category_b"]
        owner_a = group_owner[category_a]
        owner_b = group_owner[category_b]

        if owner_a == owner_b:
            continue

        proposed_group = groups[owner_a] | groups[owner_b]
        proposed_topic_count = sum(
            profiles[category_name]["topic_count"]
            for category_name in proposed_group
        )

        if proposed_topic_count > category_size_limit:
            rejected_merges.append({
                **edge,
                "reason": "category_size_limit",
                "proposed_topic_count": proposed_topic_count,
            })
            continue

        incompatible_pair = None

        for left_index, group_category_a in enumerate(
            sorted(proposed_group)
        ):
            for group_category_b in sorted(proposed_group)[
                left_index + 1:
            ]:
                group_pair_metrics = pair_metrics[
                    _category_pair_key(
                        group_category_a,
                        group_category_b
                    )
                ]
                group_pair_alias = _is_category_alias(
                    group_pair_metrics,
                    profiles,
                )

                if (
                    not group_pair_alias
                    and (
                        group_pair_metrics["centroid_similarity"]
                        < CATEGORY_PAIR_CENTROID_THRESHOLD
                        or group_pair_metrics["cross_topic_affinity"]
                        < CATEGORY_PAIR_AFFINITY_THRESHOLD
                    )
                ):
                    incompatible_pair = (
                        group_category_a,
                        group_category_b,
                    )
                    break

            if incompatible_pair:
                break

        if incompatible_pair:
            rejected_merges.append({
                **edge,
                "reason": "complete_group_pair_incompatible",
                "incompatible_pair": incompatible_pair,
            })
            continue

        proposed_vectors = tuple(
            vector
            for category_name in sorted(proposed_group)
            for vector in profiles[category_name]["vectors"]
        )
        proposed_metrics = _taxonomy_vector_metrics(
            proposed_vectors
        )
        weighted_source_cohesion = sum(
            (
                profiles[category_name]["cohesion"]
                * profiles[category_name]["topic_count"]
            )
            for category_name in proposed_group
        ) / proposed_topic_count
        proposed_cohesion_loss = max(
            0.0,
            weighted_source_cohesion
            - proposed_metrics["cohesion"]
        )

        if proposed_metrics["cohesion"] < CATEGORY_MIN_COHESION:
            rejected_merges.append({
                **edge,
                "reason": "merged_cohesion_below_minimum",
                "proposed_cohesion": proposed_metrics["cohesion"],
            })
            continue

        alias_candidate = (
            edge["candidate_reason"]
            != "merge_score_above_threshold"
        )
        maximum_cohesion_loss = (
            CATEGORY_QUALITY_ALIAS_MAX_COHESION_LOSS
            if alias_candidate
            else CATEGORY_MAX_COHESION_LOSS
        )

        if proposed_cohesion_loss > maximum_cohesion_loss:
            rejected_merges.append({
                **edge,
                "reason": "cohesion_loss_above_maximum",
                "proposed_cohesion_loss": proposed_cohesion_loss,
                "maximum_cohesion_loss": maximum_cohesion_loss,
            })
            continue

        if (
            proposed_metrics["maximum_spread"]
            > CATEGORY_MAX_SEMANTIC_SPREAD
        ):
            rejected_merges.append({
                **edge,
                "reason": "semantic_spread_above_maximum",
                "proposed_maximum_spread": (
                    proposed_metrics["maximum_spread"]
                ),
            })
            continue

        new_owner = min(proposed_group)
        del groups[owner_a]
        del groups[owner_b]
        groups[new_owner] = proposed_group

        for category_name in proposed_group:
            group_owner[category_name] = new_owner

        accepted_merges.append({
            **edge,
            "source_categories": sorted(proposed_group),
            "topic_count": proposed_topic_count,
            "merged_cohesion": proposed_metrics["cohesion"],
            "maximum_spread": proposed_metrics["maximum_spread"],
            "cohesion_loss": proposed_cohesion_loss,
            "rationale": (
                "Categories are reciprocal semantic neighbors and passed "
                f"the {edge['candidate_reason']} gate while preserving "
                "merged size, cohesion, semantic spread, and complete-group "
                "compatibility."
            ),
        })

    category_mapping = {}
    final_groups = []

    for group in sorted(
        groups.values(),
        key=lambda item: sorted(item)
    ):
        canonical_name = _choose_canonical_category_name(
            group,
            profiles
        )
        topic_count = sum(
            profiles[category_name]["topic_count"]
            for category_name in group
        )

        for category_name in group:
            category_mapping[category_name] = canonical_name

        final_groups.append({
            "canonical_category": canonical_name,
            "source_categories": sorted(group),
            "topic_count": topic_count,
        })

    validate_taxonomy_consolidation(
        topic_ledger=topic_ledger,
        category_mapping=category_mapping,
        final_groups=final_groups,
        category_size_limit=category_size_limit,
    )
    diagnostics = build_taxonomy_quality_diagnostics(
        topic_ledger=topic_ledger,
        category_mapping=category_mapping,
        final_groups=final_groups,
        accepted_merges=accepted_merges,
    )

    return {
        "mapping": category_mapping,
        "groups": final_groups,
        "accepted_merges": accepted_merges,
        "rejected_merges": rejected_merges,
        "category_size_limit": category_size_limit,
        "diagnostics": diagnostics,
    }


def build_taxonomy_quality_diagnostics(
    topic_ledger,
    category_mapping,
    final_groups,
    accepted_merges,
):
    before_counts = {}

    for entry in topic_ledger:
        before_counts[entry.original_category] = (
            before_counts.get(entry.original_category, 0) + 1
        )

    after_counts = {}

    for entry in topic_ledger:
        final_category = category_mapping[entry.original_category]
        after_counts[final_category] = (
            after_counts.get(final_category, 0) + 1
        )

    rationale_by_group = {}

    for merge in accepted_merges:
        group_key = tuple(merge["source_categories"])
        rationale_by_group[group_key] = merge["rationale"]

    category_changes = []

    for group in final_groups:
        source_categories = group["source_categories"]
        canonical_category = group["canonical_category"]

        if len(source_categories) <= 1:
            continue

        group_key = tuple(source_categories)
        renamed_categories = [
            category_name
            for category_name in source_categories
            if category_name != canonical_category
        ]
        category_changes.append({
            "source_categories": source_categories,
            "canonical_category": canonical_category,
            "renamed_categories": renamed_categories,
            "topic_count": group["topic_count"],
            "rationale": rationale_by_group.get(
                group_key,
                (
                    "Categories were connected through validated reciprocal "
                    "alias merges and passed complete-group integrity checks."
                ),
            ),
        })

    return {
        "categories_before_review": [
            {
                "category": category_name,
                "topic_count": before_counts[category_name],
            }
            for category_name in sorted(before_counts)
        ],
        "categories_after_review": [
            {
                "category": category_name,
                "topic_count": after_counts[category_name],
            }
            for category_name in sorted(after_counts)
        ],
        "category_count_before": len(before_counts),
        "category_count_after": len(after_counts),
        "topic_count_before": len(topic_ledger),
        "topic_count_after": sum(after_counts.values()),
        "categories_merged_or_renamed": category_changes,
    }


def validate_taxonomy_consolidation(
    topic_ledger,
    category_mapping,
    final_groups,
    category_size_limit,
):
    original_categories = {
        entry.original_category
        for entry in topic_ledger
    }

    if set(category_mapping) != original_categories:
        raise ValueError(
            "Category mapping does not cover every original category"
        )

    ledger_ids = [entry.ledger_id for entry in topic_ledger]

    if len(ledger_ids) != len(set(ledger_ids)):
        raise ValueError(
            "Topic integrity failed: duplicate ledger topic IDs"
        )

    mapped_topic_ids = []
    final_category_counts = {}

    for entry in topic_ledger:
        final_category = category_mapping.get(
            entry.original_category
        )

        if not final_category:
            raise ValueError(
                f"Topic {entry.ledger_id} has no final category"
            )

        mapped_topic_ids.append(entry.ledger_id)
        final_category_counts[final_category] = (
            final_category_counts.get(final_category, 0) + 1
        )

    if mapped_topic_ids != ledger_ids:
        raise ValueError(
            "Topic integrity failed: ledger ordering changed"
        )

    if len(mapped_topic_ids) != len(set(mapped_topic_ids)):
        raise ValueError(
            "Topic integrity failed: a topic was assigned more than once"
        )

    if sum(final_category_counts.values()) != len(topic_ledger):
        raise ValueError(
            "Topic integrity failed: topic count changed"
        )

    if any(
        topic_count <= 0
        for topic_count in final_category_counts.values()
    ):
        raise ValueError(
            "Taxonomy consolidation produced an empty category"
        )

    if any(
        topic_count > category_size_limit
        for topic_count in final_category_counts.values()
    ):
        raise ValueError(
            "Taxonomy consolidation exceeded the category size limit"
        )

    canonical_names = [
        group["canonical_category"]
        for group in final_groups
    ]

    if len(canonical_names) != len(set(canonical_names)):
        raise ValueError(
            "Taxonomy consolidation produced duplicate canonical names"
        )

    if len(final_category_counts) > len(original_categories):
        raise ValueError(
            "Taxonomy consolidation increased the category count"
        )

def sample_project_language_text(
    all_chunks,
    max_samples=24,
    max_chars_per_sample=700
):
    usable_chunks = [
        chunk
        for chunk in all_chunks
        if len((chunk.get("text") or "").strip()) >= 120
    ]

    if not usable_chunks:
        return ""

    sample_count = min(max_samples, len(usable_chunks))

    if sample_count == 1:
        selected_indexes = [0]
    else:
        selected_indexes = [
            round(i * (len(usable_chunks) - 1) / (sample_count - 1))
            for i in range(sample_count)
        ]

    selected_chunks = []
    seen_indexes = set()

    for index in selected_indexes:
        if index in seen_indexes:
            continue

        seen_indexes.add(index)
        chunk = usable_chunks[index]
        text_value = (chunk.get("text") or "").strip()

        selected_chunks.append(
            text_value[:max_chars_per_sample]
        )

    return "\n\n---\n\n".join(selected_chunks)


def detect_project_taxonomy_language(all_chunks):
    sample_text = sample_project_language_text(all_chunks)

    if not sample_text:
        raise ValueError("No suitable source text for language detection")

    enabled_languages = get_enabled_languages()
    enabled_language_list = [
        {
            "code": language["code"],
            "name": language["name"],
            "native_name": language["native_name"],
        }
        for language in enabled_languages
    ]

    detection_prompt = f"""
    Determine the dominant natural language of the explanatory prose in the
    supplied project excerpts.

    Select exactly one language from this enabled language registry:
    {json.dumps(enabled_language_list, ensure_ascii=False)}

    RULES:
    - Judge the language of the explanatory prose.
    - Ignore formulas, source code, citations, bibliography entries, proper
      names, acronyms, and isolated foreign technical terminology.
    - Do not infer language from the academic domain.
    - If no enabled language clearly dominates, return the closest candidate
      with a low confidence score rather than inventing another code.
    - Return ONLY valid JSON.

    JSON FORMAT:
    {{
      "language_code": "BCP47_CODE",
      "confidence": 0.0
    }}

    PROJECT EXCERPTS:
    {sample_text}
    """

    response = cost.call(client.chat.completions.create, cost_feature="taxonomy", cost_suboperation="language",
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You classify the dominant language of educational source "
                    "material."
                )
            },
            {"role": "user", "content": detection_prompt}
        ],
        temperature=0,
        response_format={"type": "json_object"}
    )

    detection_data = json.loads(
        response.choices[0].message.content
    )

    language = get_enabled_language(
        detection_data.get("language_code")
    )
    confidence = detection_data.get("confidence")

    if not language:
        raise ValueError(
            "Language detector returned an unsupported or disabled code"
        )

    if not isinstance(confidence, (int, float)):
        raise ValueError(
            "Language detector returned an invalid confidence score"
        )

    confidence = float(confidence)

    if confidence < 0 or confidence > 1:
        raise ValueError(
            "Language detector confidence must be between 0 and 1"
        )

    return {
        "language": language,
        "confidence": confidence
    }


def _compact_taxonomy_audit_input(audit_topics, instructions, *, independent_categories=False):
    """Keep every ID/title/category; spend bounded context on ambiguous titles only.

    Short titles (up to three words), normalized duplicates, and titles with
    at least 60% token-set overlap receive description prefixes. This is only
    an input-detail heuristic, never a category or merge decision.
    """
    import re
    import unicodedata

    words = [re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", t["topic"]).casefold())
             for t in audit_topics]
    tokens = [set(w) for w in words]
    ambiguous = {i for i, w in enumerate(words) if len(w) <= 3}
    for i in range(len(tokens)):
        for j in range(i + 1, len(tokens)):
            union = tokens[i] | tokens[j]
            if union and len(tokens[i] & tokens[j]) / len(union) >= .6:
                ambiguous.update((i, j))

    # Uniform deterministic backoff avoids dropping late topics or preferring
    # early ambiguous topics. Original descriptions remain outside the prompt.
    for excerpt_limit in (160, 80, 40, 0):
        payload = []
        for i, topic in enumerate(audit_topics):
            keys = ("audit_id", "topic") if independent_categories else ("audit_id", "current_category", "topic")
            item = {key: topic[key] for key in keys}
            if i in ambiguous and excerpt_limit and topic["description"]:
                description = " ".join(topic["description"].split())
                excerpt = description[:excerpt_limit]
                if len(description) > excerpt_limit:
                    excerpt = excerpt[:excerpt_limit - 1].rsplit(" ", 1)[0] + "…"
                item["description_excerpt"] = excerpt
            payload.append(item)
        prompt = instructions + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if len(prompt) <= 48000:
            return prompt, {
                "prompt_characters": len(prompt), "topic_count": len(payload),
                "ambiguous_title_count": len(ambiguous),
                "description_excerpt_count": sum("description_excerpt" in t for t in payload),
                "excerpt_character_limit": excerpt_limit,
            }
    raise ValueError("Optional taxonomy audit exceeds bounded context; skipped without changing topics")


def audit_taxonomy_reorganization(
    final_data, project_id: str, *, independent_categories=False, organization_mode=None
):
    """
    Audit-only taxonomy reorganization.

    This function never mutates final_data and its result is not used by
    persistence, embeddings, or topic-chunk assignment.
    """
    if independent_categories and organization_mode != "infer":
        raise ValueError("Independent category audit requires explicit infer organization mode")

    audit_topics = []
    current_category_counts = {}

    for category_index, category in enumerate(final_data.get("categories", [])):
        category_name = (
            category.get("name") or "GENERAL"
        ).strip().upper()

        for topic_index, topic_obj in enumerate(category.get("topics", [])):
            topic_title = (
                topic_obj.get("title")
                or topic_obj.get("topic")
                or ""
            ).strip()

            if not topic_title:
                continue

            current_category_counts[category_name] = (
                current_category_counts.get(category_name, 0) + 1
            )

            audit_topics.append({
                "audit_id": f"T{len(audit_topics) + 1:04d}",
                "current_category": category_name,
                "topic": topic_title,
                "description": (
                    topic_obj.get("description") or ""
                ).strip(),
                "importance": topic_obj.get("importance", 5),
                "source_position": {
                    "category_index": category_index,
                    "topic_index": topic_index
                }
            })

    current_stats = {
        "category_count": len(current_category_counts),
        "topic_count": len(audit_topics),
        "topics_per_category": current_category_counts
    }

    print("🔎 TAXONOMY AUDIT START:", project_id)
    print(
        "🔎 TAXONOMY AUDIT CURRENT STATS:",
        json.dumps(current_stats, sort_keys=True)
    )

    if not audit_topics:
        raise ValueError("Taxonomy audit received no topics")

    audit_instructions = f"""
    Act as a senior domain-agnostic educational taxonomy auditor.

    Organize all supplied topics together into broad, coherent educational
    areas based on their primary learning subject. The study topics are immutable.
    Evaluate the global organization, not just individual category names.
    Treat existing category assignments as provisional, not authoritative.

    ALLOWED:
    - Move an existing topic to another category.
    - Create categories and split existing categories through topic reassignment.
    - Merge categories through topic reassignment.
    - Rename categories.
    - Remove categories by reassigning all their topics.

    FORBIDDEN:
    - Do not modify topic titles.
    - Do not modify descriptions.
    - Do not modify importance.
    - Do not modify topic evidence or identifiers.
    - Do not delete topics.
    - Do not create topics.
    - Do not merge or split topics.

    CATEGORY QUALITY RULES:
    - Work across any academic domain, including medicine, law, engineering,
      humanities, economics, and multidisciplinary material.
    - Group topics by their primary learning subject, not merely shared terminology.
    - Avoid generic umbrella categories that mix unrelated subjects.
    - Avoid multiple narrow categories that fragment the same educational area.
    - Preserve meaningful disciplinary and conceptual boundaries.
    - Do not optimize for fewer or more categories or impose a fixed category count.
    - Use topic titles and available description excerpts as semantic evidence.
    - Description excerpts, when provided, are partial context for ambiguous
      titles. Missing excerpts do not mean that a topic has no description.
    - Do not invent distinctions unsupported by the supplied information.
    - Do not preserve an existing assignment merely because it already exists.
    - Where information is genuinely insufficient, avoid speculative reassignment.
    - Respect student-defined category and syllabus constraints when supplied.

    OUTPUT RULES:
    - Return ONLY valid JSON.
    - Return each audit_id exactly once.
    - Do not return topic titles or descriptions.
    - Category names must be concise, professional, and uppercase.
    - confidence_score must be a number from 0 to 1 representing confidence in
      the overall category organization.

    JSON FORMAT:
    {{
      "proposed_categories": [
        {{
          "name": "CANONICAL CATEGORY",
          "topic_ids": ["T0001", "T0002"]
        }}
      ],
      "confidence_score": 0.0
    }}

    IMMUTABLE TOPICS:
    """
    if independent_categories:
        audit_instructions = audit_instructions.replace(
            "Treat existing category assignments as provisional, not authoritative.",
            "Create the category structure independently from the supplied topic evidence.\n"
            "    Existing category assignments are intentionally not supplied."
        ).replace(
            "- Do not preserve an existing assignment merely because it already exists.",
            "- Assign every topic based on its primary learning subject and available evidence."
        )
    audit_prompt, input_compaction = _compact_taxonomy_audit_input(
        audit_topics, audit_instructions, independent_categories=independent_categories
    )

    response = cost.call(client.chat.completions.create, cost_feature="taxonomy", cost_suboperation="audit",
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You organize all supplied study topics into a coherent global "
                    "educational category structure without changing any study topic."
                )
            },
            {"role": "user", "content": audit_prompt}
        ],
        temperature=0.1,
        response_format={"type": "json_object"}
    )

    usage = getattr(response, "usage", None)
    response_diagnostics = {
        "finish_reason": getattr(response.choices[0], "finish_reason", None),
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
    }
    print("TAXONOMY AUDIT RESPONSE:", json.dumps(response_diagnostics, sort_keys=True))

    audit_data = json.loads(
        response.choices[0].message.content
    )

    proposed_categories = audit_data.get("proposed_categories")
    if not isinstance(proposed_categories, list) or not proposed_categories:
        raise ValueError("Taxonomy audit returned no proposed categories")

    expected_ids = {topic["audit_id"] for topic in audit_topics}
    assigned_ids = []
    proposed_category_counts = {}
    proposed_category_by_topic = {}

    for category in proposed_categories:
        proposed_name = str(category.get("name") or "").strip().upper()
        topic_ids = category.get("topic_ids")

        if not proposed_name:
            raise ValueError("Taxonomy audit returned an empty category name")

        if not isinstance(topic_ids, list) or not topic_ids:
            raise ValueError(
                f"Taxonomy audit category has no topics: {proposed_name}"
            )

        if proposed_name in proposed_category_counts:
            raise ValueError(
                f"Taxonomy audit returned duplicate category: {proposed_name}"
            )

        proposed_category_counts[proposed_name] = len(topic_ids)

        for audit_id in topic_ids:
            if not isinstance(audit_id, str):
                raise ValueError("Taxonomy audit returned a non-string topic ID")

            assigned_ids.append(audit_id)
            proposed_category_by_topic[audit_id] = proposed_name

    assigned_id_set = set(assigned_ids)

    if len(assigned_ids) != len(assigned_id_set):
        raise ValueError("Taxonomy audit assigned at least one topic more than once")

    missing_ids = expected_ids - assigned_id_set
    unknown_ids = assigned_id_set - expected_ids

    if missing_ids or unknown_ids:
        raise ValueError(
            "Taxonomy audit topic coverage mismatch: "
            f"missing={sorted(missing_ids)}, unknown={sorted(unknown_ids)}"
        )

    confidence_score = audit_data.get("confidence_score")
    if not isinstance(confidence_score, (int, float)):
        raise ValueError("Taxonomy audit returned an invalid confidence score")

    confidence_score = max(0.0, min(1.0, float(confidence_score)))

    source_to_targets = {}
    target_to_sources = {}

    for topic in audit_topics:
        source = topic["current_category"]
        target = proposed_category_by_topic[topic["audit_id"]]

        source_to_targets.setdefault(source, {})
        source_to_targets[source][target] = (
            source_to_targets[source].get(target, 0) + 1
        )

        target_to_sources.setdefault(target, set()).add(source)

    merged_categories = [
        {
            "proposed_category": target,
            "source_categories": sorted(sources),
            "source_category_count": len(sources),
            "topic_count": proposed_category_counts[target]
        }
        for target, sources in sorted(target_to_sources.items())
        if len(sources) > 1
    ]

    category_merge_map = {
        "source_to_proposed_categories": source_to_targets,
        "merged_categories": merged_categories
    }

    current_category_count = len(current_category_counts)
    proposed_category_count = len(proposed_category_counts)
    category_reduction = current_category_count - proposed_category_count
    category_reduction_pct = (
        round((category_reduction / current_category_count) * 100, 2)
        if current_category_count
        else 0.0
    )

    proposed_stats = {
        "category_count": proposed_category_count,
        "topic_count": len(assigned_ids),
        "topics_per_category": proposed_category_counts
    }

    estimated_reduction = {
        "current_category_count": current_category_count,
        "proposed_category_count": proposed_category_count,
        "category_reduction": category_reduction,
        "category_reduction_percent": category_reduction_pct
    }

    print(
        "🔎 TAXONOMY AUDIT PROPOSED STATS:",
        json.dumps(proposed_stats, sort_keys=True)
    )
    print(
        "🔎 TAXONOMY AUDIT CATEGORY MERGE MAP:",
        json.dumps(category_merge_map, sort_keys=True)
    )
    print(
        "🔎 TAXONOMY AUDIT ESTIMATED REDUCTION:",
        json.dumps(estimated_reduction, sort_keys=True)
    )
    print(
        "🔎 TAXONOMY AUDIT CONFIDENCE:",
        confidence_score
    )
    print(
        "✅ TAXONOMY AUDIT COMPLETE — "
        "NO TAXONOMY, EMBEDDING, DATABASE, OR ASSIGNMENT CHANGES APPLIED"
    )

    return {
        "current_statistics": current_stats,
        "proposed_statistics": proposed_stats,
        "category_merge_map": category_merge_map,
        "estimated_category_reduction": estimated_reduction,
        "confidence_score": confidence_score,
        "proposed_categories": [
            {"name": name, "topic_ids": [topic["audit_id"] for topic in audit_topics
                                        if proposed_category_by_topic[topic["audit_id"]] == name]}
            for name in proposed_category_counts
        ],
        "audit_topics": audit_topics,
        "input_compaction": input_compaction,
        "response_diagnostics": response_diagnostics,
    }

def _global_organization_categories(organization):
    """Reuse student blueprint / syllabus interpretation without AI rewriting."""
    mode = organization.get("organization_mode") or "infer"
    blueprint = organization.get("organization_blueprint") or {}
    if mode == "manual":
        return [{"name": c["name"], "description": c.get("description", "")}
                for c in blueprint.get("categories", [])]
    if mode == "syllabus":
        outline = _parse_syllabus_outline(organization)
        categories, seen = [], set()
        for item in _syllabus_likely_category_items(outline):
            name = item["display_title"]
            if name.casefold() in seen:
                raise ValueError("Syllabus contains ambiguous duplicate category titles")
            seen.add(name.casefold())
            descendants = []
            for child in outline[item["index"] + 1:]:
                if child["level"] <= item["level"]:
                    break
                descendants.append(child["text"])
            categories.append({"name": name,
                               "description": "\n".join([item["text"]] + descendants)})
        if not categories:
            raise ValueError("Syllabus has no reliably interpreted educational areas")
        return categories
    return []


def _preflight_syllabus(organization):
    """Validate fixed index context before discovery; never truncate the index.

    Final topic-dependent request sizing remains enforced by bounded_prompt.
    """
    if organization.get("organization_mode") != "syllabus":
        return None
    from taxonomy_organization import bounded_prompt, validate_categories, MAX_PROMPT, RULES
    categories = _global_organization_categories(organization)
    names = validate_categories(categories)
    if len(_build_syllabus_structure_instruction(organization)) > MAX_PROMPT:
        raise ValueError("Syllabus instructions exceed bounded context; shorten the index before processing")
    choices = [{**c, "name": names[i], "category_id": f"C{i:04d}"}
               for i, c in enumerate(categories)]
    bounded_prompt(RULES, [], {"categories": choices,
                               "constraints": organization.get("organization_blueprint") or {}})
    return categories


def _lock_taxonomy_scope(db, project_id, module_id=None, document_id=None, require_editable=False):
    """Short transaction lock shared by publication and Study Mode transitions."""
    # Topic rows return UUID objects, whereas documents.id is text.
    document_id = str(document_id) if document_id is not None else None
    bind = db.get_bind() if hasattr(db, "get_bind") else db.engine
    postgres = bind.dialect.name == "postgresql"
    # Serialize state changes without blocking foreign-key checks from study writes.
    suffix = " FOR NO KEY UPDATE" if postgres else ""
    if postgres:
        db.execute(text("SET LOCAL lock_timeout = '5s'"))
        db.execute(text("SET LOCAL statement_timeout = '60s'"))
    project = db.execute(text("select study_mode from projects where id = :project_id" + suffix),
                         {"project_id": project_id}).fetchone()
    if not project:
        raise ValueError("Taxonomy project no longer exists")
    params = {"project_id": project_id}
    clause = ""
    if module_id:
        clause = " and id = :module_id"
        params["module_id"] = module_id
    elif document_id:
        clause = " and id in (select module_id from documents where id = :document_id and project_id = :project_id)"
        params["document_id"] = document_id
    modules = db.execute(text("select id, accepted_for_study from study_modules where project_id = :project_id" + clause + " order by id" + suffix), params).fetchall()
    if module_id and not modules:
        raise ValueError("Taxonomy module no longer exists")
    if require_editable and (any(row[1] for row in modules) or (not modules and project[0] == "learning")):
        raise ValueError("Study Mode taxonomy is locked")
    if document_id:
        document = db.execute(text("select module_id from documents where id=:document_id and project_id=:project_id" + suffix),
            {"document_id": document_id, "project_id": project_id}).fetchone()
        if not document or str(document[0] or '') != str(module_id or ''):
            raise ValueError("Document ownership or module changed")


@cost.operation("taxonomy")
def process_topics_task(
    project_id: str,
    document_id: Optional[str] = None,
    document_title: Optional[str] = None,
    mark_project_completed: bool = True,
    module_id: Optional[str] = None,
    expected_run_id: Optional[str] = None,
):
    db = SessionLocal()
    run_id = None
    pipeline_log = UploadPipelineLogger(
        "UPLOAD TOPIC PROCESSING",
        project_id=project_id,
    )
    processing_started = False
    publication_committed = False
    discovered_ids = set()
    eligible_ids = set()
    all_candidate_topics = []
    accounted_candidates = 0
    source_review_enabled = os.getenv("DOUNO_SOURCE_REVIEW", "0") == "1"
    source_review_report = None
    try:
        _lock_taxonomy_scope(db, project_id, module_id, document_id, require_editable=True)
        if source_review_enabled and not _table_column_available(db, "documents", "source_review"):
            raise ValueError("DOUNO_SOURCE_REVIEW requires the document source review migration")
        if not document_id:
            raise ValueError("Document-scoped taxonomy requires document_id")
        document_state = db.execute(text("select taxonomy_status, taxonomy_run_id from documents where id=:document_id and project_id=:project_id"),
            {"document_id": document_id, "project_id": project_id}).fetchone()
        if expected_run_id is not None and str(document_state[1]) != str(expected_run_id):
            return False
        run_id = str(document_state[1] or uuid.uuid4())
        if document_state[0] in ('ready', 'building', 'failed', 'ignored'):
            return document_state[0] in ('ready', 'ignored')
        if document_state[0] is None and db.execute(text("select id from topics where project_id=:project_id and document_id=:document_id limit 1"),
                {"project_id": project_id, "document_id": document_id}).fetchone():
            return True
        db.execute(text("update documents set taxonomy_status='building', taxonomy_run_id=:run_id where id=:document_id and project_id=:project_id"),
                   {"document_id": document_id, "project_id": project_id, "run_id": run_id})
        processing_started = True
        pipeline_log.header()
        print("BACKGROUND TOPICS START:", project_id)
        if document_id:
            print("BACKGROUND TOPICS DOCUMENT SCOPE:", document_id)
        if module_id:
            print("BACKGROUND TOPICS MODULE SCOPE:", module_id)
        if document_title:
            print("BACKGROUND TOPICS DOCUMENT TITLE:", document_title)
        
       
        topic_phase_timer = time.time()
        topic_start_time = time.time()
        module_organization = _get_study_module_organization_metadata(
            db,
            module_id,
        )
        pipeline_log.start("SYLLABUS VALIDATION")
        syllabus_categories = _preflight_syllabus(module_organization)
        pipeline_log.end("SYLLABUS VALIDATION")
        taxonomy_before_generation = _get_taxonomy_diagnostic_snapshot(
            db,
            project_id,
            document_id=document_id,
            module_id=module_id,
        )
        _print_taxonomy_state_snapshot(
            "TAXONOMY STATE BEFORE GENERATION",
            taxonomy_before_generation,
        )
        # 1. Update status and preserve previously uploaded document taxonomies.
        pipeline_log.start(
            "DATABASE COMMIT",
            operation="set processing and preserve existing taxonomy",
        )
        _print_name_list(
            "Deleted macro-categories",
            [],
        )
        _print_name_list(
            "Deleted categories",
            [],
        )
        _print_name_list(
            "Deleted topics",
            [],
        )
        _print_name_list(
            "Preserved topics",
            taxonomy_before_generation["topic_titles"],
        )
        print("Updated topics:")
        print("- none")
        db.execute(text("update projects set topic_status = 'processing' where id = :project_id"), {"project_id": project_id})
        if module_id:
            db.execute(
                text("""
                    update study_modules
                    set status = 'building',
                        taxonomy_status = 'building'
                    where id = :module_id
                      and project_id = :project_id
                """),
                {
                    "module_id": module_id,
                    "project_id": project_id,
                }
            )
        ensure_project_chunk_roles(
            db,
            project_id,
            document_id=document_id,
            module_id=module_id,
        )
        db.commit()
        pipeline_log.end("DATABASE COMMIT")

        document_filter = ""
        document_join = ""
        topic_filter = ""
        topic_alias_filter = ""
        chunk_alias_filter = ""
        chunk_order_clause = "chunks.page asc nulls last, chunks.id asc"
        topic_scope_params = {"project_id": project_id}
        if module_id:
            document_join = """
                join documents d
                  on d.id = chunks.document_id
                 and d.project_id = chunks.project_id
            """
            document_filter = "and d.module_id = :module_id"
            topic_filter = "and module_id = :module_id"
            topic_alias_filter = "and t.module_id = :module_id"
            chunk_alias_filter = "and d.module_id = :module_id"
            chunk_order_clause = """
                    coalesce(d.module_order_index, 2147483647) asc,
                    chunks.page asc nulls last,
                    chunks.id asc
            """
            topic_scope_params["module_id"] = module_id
        if document_id:
            document_filter += " and chunks.document_id = :document_id"
            topic_filter += " and document_id = :document_id"
            topic_alias_filter += " and t.document_id = CAST(:document_id AS uuid)"
            chunk_alias_filter += " and c.document_id = CAST(:document_id AS text)"
            topic_scope_params["document_id"] = document_id

        # Fetch only the uploaded document chunks to analyze.
        pipeline_log.start(
            "CHUNK LOADING",
            traversal_batch_size=200,
        )
        from taxonomy_assignment import initial_source_read

        def load_initial_source(checkpoint):
            chunk_result = db.execute(
                text(f"""
                    select
                        chunks.chunk_text,
                        chunks.section,
                        chunks.chunk_role,
                        chunks.page,
                        chunks.id,
                        chunks.doc_title,
                        chunks.document_id,
                        to_jsonb(chunks)->'structural_provenance'
                    from chunks
                    {document_join}
                    where chunks.project_id = :project_id
                    {document_filter}
                    and chunks.chunk_role = 'teaching'
                    order by {chunk_order_clause}
                """),
                topic_scope_params,
                execution_options={"stream_results": True, "yield_per": 200},
            )
            rows = []
            while True:
                batch_rows = chunk_result.fetchmany(200)
                if not batch_rows:
                    break
                rows.extend(batch_rows)
            chunk_result.close()
            checkpoint("chunk_loading")

            all_chunks = [
                {
                    "text": r[0],
                    "section": r[1] or "GENERAL",
                    "chunk_role": r[2],
                    "page": r[3],
                    "chunk_id": r[4],
                    "document": r[5],
                    "document_id": r[6],
                    "structural_provenance": r[7],
                }
                for r in rows
                if r[0]
            ]
            chunk_eligibility_counts = db.execute(
                text(f"""
                    select
                        count(*) filter (
                            where chunks.chunk_role = 'teaching'
                        ) as eligible_chunks,
                        count(*) filter (
                            where chunks.chunk_role <> 'teaching'
                        ) as excluded_chunks
                    from chunks
                    {document_join}
                    where chunks.project_id = :project_id
                    {document_filter}
                """),
                topic_scope_params
            ).fetchone()
            checkpoint("eligibility_count")
            if cost.enabled():
                cost.metrics(scope_kind="module" if module_id else "document" if document_id else "project",
                             teaching_available=chunk_eligibility_counts[0],
                             selected_rows=len(rows), teaching_selected=len(all_chunks), selection_limit=None)
            print("📦 TOTAL CHUNKS:", len(all_chunks))
            print(
                "ELIGIBLE TEACHING CHUNKS:",
                chunk_eligibility_counts[0]
            )
            print("EXCLUDED CHUNKS:", chunk_eligibility_counts[1])
            print(
                "⏱️ CHUNKS LOADED:",
                round(time.time() - topic_phase_timer, 1),
                "seconds"
            )

            eligible_ids = {row[4] for row in rows}
            if len(eligible_ids) != chunk_eligibility_counts[0] or len(all_chunks) != len(eligible_ids):
                raise ValueError("Teaching input changed or contains empty chunks; discovery incomplete")
            discovery_snapshot = source_snapshot(db, project_id, module_id, document_id)
            checkpoint("source_snapshot")
            return rows, all_chunks, chunk_eligibility_counts, eligible_ids, discovery_snapshot

        (rows, all_chunks, chunk_eligibility_counts, eligible_ids,
         discovery_snapshot) = initial_source_read(db, load_initial_source)
        pipeline_log.end(
            "CHUNK LOADING",
            chunks_processed=len(all_chunks),
            taxonomy_chunks_loaded=len(all_chunks),
            eligible_chunks=chunk_eligibility_counts[0],
            excluded_chunks=chunk_eligibility_counts[1],
        )

        if os.getenv("DOUNO_DOCUMENT_SUITABILITY", "0") == "1":
            if not _table_column_available(db, "documents", "suitability_review"):
                raise ValueError("Document suitability requires migration 20261214_document_suitability.sql")
            from document_suitability import assess_document_suitability
            review_rows = db.execute(text("""select id, page, chunk_text from chunks
                where project_id=:p and document_id=:d order by page, id"""),
                {"p": project_id, "d": document_id}).fetchall()
            def request_suitability(prompt):
                response = cost.call(client.chat.completions.create, cost_feature="taxonomy",
                    cost_suboperation="document_suitability", model="gpt-4o-mini", temperature=0,
                    response_format={"type":"json_object"}, messages=[{"role":"user","content":prompt}])
                return json.loads(response.choices[0].message.content)
            review = assess_document_suitability([
                {"chunk_id":r[0], "page":r[1], "text":r[2] or ''} for r in review_rows], request_suitability)
            _lock_taxonomy_scope(db, project_id, module_id, document_id, require_editable=True)
            if not document_attempt_current(db, project_id, document_id, run_id):
                return False
            db.execute(text("""update documents set suitability_review=cast(:review as jsonb)
                where project_id=:p and id=:d"""),
                {"review":json.dumps(review), "p":project_id,"d":document_id})
            print("DOCUMENT_SUITABILITY", json.dumps({"project_id":project_id,"document_id":document_id,
                "decision":review['decision'],"reason":review['reason']}))
            if review['decision'] == 'insufficient':
                replace_document_taxonomy(db, project_id, document_id)
                # Preserve raw sources, but exclude this document from all teaching retrieval.
                db.execute(text("""update documents set suitability_review = suitability_review ||
                    jsonb_build_object('original_chunk_roles', (select jsonb_object_agg(id::text, chunk_role)
                    from chunks where project_id=:p and document_id=:d))
                    where project_id=:p and id=:d"""), {"p":project_id,"d":document_id})
                db.execute(text("""update chunks set chunk_role='administrative'
                    where project_id=:p and document_id=:d"""), {"p":project_id,"d":document_id})
                db.execute(text("""update documents set taxonomy_status='ignored'
                    where project_id=:p and id=:d"""), {"p":project_id,"d":document_id})
                refresh_taxonomy_status(db, project_id, module_id)
                db.commit()
                return True
            db.commit()

        taxonomy_language = None
        taxonomy_language_confidence = None
        language_enforcement_applied = False
        detected_language_code = None

        try:
            pipeline_log.start("TAXONOMY LANGUAGE DETECTION")
            selected_language = (module_organization.get("organization_blueprint") or {}).get("output_language")
            detection_result = ({"language": {"code": "it" if selected_language == "Italian" else "en",
                                               "name": selected_language}, "confidence": 1.0}
                                if selected_language else detect_project_taxonomy_language(all_chunks))

            detected_language = detection_result["language"]
            detected_language_code = detected_language["code"]
            taxonomy_language_confidence = detection_result["confidence"]

            if (
                taxonomy_language_confidence
                >= MIN_TAXONOMY_LANGUAGE_CONFIDENCE
            ):
                db.execute(
                    text("""
                        UPDATE projects
                        SET taxonomy_language = :taxonomy_language
                        WHERE id = :project_id
                    """),
                    {
                        "taxonomy_language": detected_language["code"],
                        "project_id": project_id
                    }
                )
                db.commit()

                taxonomy_language = detected_language
                language_enforcement_applied = True
                pipeline_log.end(
                    "TAXONOMY LANGUAGE DETECTION",
                    detected_language=detected_language_code,
                    confidence=taxonomy_language_confidence,
                    language_enforcement_applied=language_enforcement_applied,
                )
            else:
                print(
                    "⚠️ LANGUAGE DETECTION CONFIDENCE TOO LOW — "
                    "CONTINUING EXISTING PIPELINE UNCHANGED"
                )
                pipeline_log.end(
                    "TAXONOMY LANGUAGE DETECTION",
                    detected_language=detected_language_code,
                    confidence=taxonomy_language_confidence,
                    language_enforcement_applied=language_enforcement_applied,
                )

        except Exception as language_error:
            db.rollback()
            pipeline_log.fail(language_error, "TAXONOMY LANGUAGE DETECTION")
            print(
                "⚠️ LANGUAGE DETECTION FAILED — "
                "CONTINUING EXISTING PIPELINE UNCHANGED:",
                repr(language_error)
            )

        print(
            "DETECTED LANGUAGE:",
            detected_language_code
        )
        print(
            "DETECTION CONFIDENCE:",
            taxonomy_language_confidence
        )
        print(
            "TAXONOMY LANGUAGE:",
            taxonomy_language["code"] if taxonomy_language else None
        )
        print(
            "LANGUAGE ENFORCEMENT APPLIED:",
            language_enforcement_applied
        )

        language_instruction = """
                SOURCE-LANGUAGE PROCESSING:
                - Generate topic titles and descriptions in the language of their supporting source.
                - For mixed-language material preserve each supported learning objective's language.
                - Do not translate evidence, formulas, identifiers or student-defined categories.
                - Category organization must preserve explicit manual/syllabus constraints.
                - Translation into the selected output language happens after final organization.
            """

        module_organization_instruction = (
            _build_module_organization_instruction(
                module_organization
            )
        )
        student_taxonomy_granularity_instruction = (
            _build_student_taxonomy_granularity_instruction(
                module_organization
            )
        )
        student_taxonomy_category_first_instruction = (
            _build_student_taxonomy_category_first_instruction(
                module_organization
            )
        )

        db.commit()  # metadata reads complete before planning/discovery calls

        if module_organization_instruction:
            pipeline_log.start(
                "MODULE ORGANIZATION BLUEPRINT",
                mode=module_organization.get("organization_mode"),
                categories=len(
                    _extract_blueprint_category_names(
                        module_organization
                    )
                ),
            )
            pipeline_log.end(
                "MODULE ORGANIZATION BLUEPRINT",
                status="loaded",
            )

        taxonomy_plan = None
        taxonomy_plan_instruction = ""
        taxonomy_planner_diagnostics = {}
        try:
            organization_blueprint = (
                module_organization.get("organization_blueprint")
                if isinstance(module_organization.get("organization_blueprint"), dict)
                else {}
            )
            pipeline_log.start(
                "TAXONOMY PLANNING",
                model=TAXONOMY_PLANNER_MODEL,
                timeout_seconds=TAXONOMY_PLANNER_REQUEST_TIMEOUT_SECONDS,
                max_output_tokens=TAXONOMY_PLANNER_MAX_OUTPUT_TOKENS,
                organization_mode=module_organization.get("organization_mode"),
                has_student_categories=bool(
                    _extract_blueprint_category_names(module_organization)
                ),
                has_student_index=bool(
                    str(organization_blueprint.get("syllabus_text") or "").strip()
                ),
            )
            taxonomy_plan = _generate_taxonomy_plan(
                client,
                all_chunks,
                language_instruction,
                module_organization_instruction,
                student_taxonomy_category_first_instruction,
                student_taxonomy_granularity_instruction,
                module_organization,
                diagnostics=taxonomy_planner_diagnostics,
            )
            taxonomy_plan_instruction = _build_taxonomy_plan_instruction(
                taxonomy_plan
            )
            pipeline_log.end(
                "TAXONOMY PLANNING",
                status="ready" if taxonomy_plan_instruction else "skipped",
                categories=len((taxonomy_plan or {}).get("categories") or []),
                **taxonomy_planner_diagnostics,
            )
            if taxonomy_plan_instruction:
                print("🧭 TAXONOMY PLAN:")
                print(json.dumps(taxonomy_plan, ensure_ascii=False, indent=2))
        except Exception as planning_error:
            pipeline_log.fail(planning_error, "TAXONOMY PLANNING")
            print(
                "❌ TAXONOMY PLANNING FAILED:",
                repr(planning_error)
            )
            raise

        topic_phase_timer = time.time()
        topic_start_time = time.time()
        # Group chunks into batches of 20
        from collections import defaultdict

        from source_chunk_alignment import verified_chunk_chapters, verified_index_chapters
        chapter_structure, chapter_ownership = None, None
        if document_id and (module_organization.get("organization_mode") or "infer") in {"infer", "syllabus"}:
            chapter_structure = db.execute(text(
                "select to_jsonb(d)->'chapter_structure' from documents d "
                "where d.id=:d and d.project_id=:p"),
                {"d": str(document_id), "p": project_id}).scalar()
            if isinstance(chapter_structure, str):
                chapter_structure = json.loads(chapter_structure)
            chapter_chunks = [
                {"id": c["chunk_id"], "document_id": c["document_id"],
                 "chunk_text": c["text"], "structural_provenance": c["structural_provenance"]}
                for c in all_chunks]
            if module_organization.get("organization_mode") == "syllabus":
                chapter_structure, chapter_ownership, index_status = verified_index_chapters(
                    chapter_structure, chapter_chunks, document_id,
                    _syllabus_likely_category_items(_parse_syllabus_outline(module_organization)))
                print("INDEX CHAPTER SCOPE:", json.dumps({"document_id": str(document_id),
                      "status": index_status,
                      "chapters": sum(not c.get("system_review") for c in chapter_structure["chapters"]) if chapter_structure else 0,
                      "source_mapping": chapter_structure.get("index_mapping") if chapter_structure else None}))
            else:
                chapter_ownership = verified_chunk_chapters(chapter_structure, chapter_chunks, document_id)
            db.rollback()
        section_groups = defaultdict(list)

        for chunk in all_chunks:
            section_groups[(chunk["document_id"], chapter_ownership[chunk["chunk_id"]]
                            if chapter_ownership is not None else chunk["section"])].append(chunk)

        print("📚 TOTAL SECTIONS:", len(section_groups))
        print("📦 TOTAL CHUNKS:", len(all_chunks))
        
        seen_titles = set()
        all_candidate_topics = []
        def build_discovery_prompt(section_key, group):
            section_name = section_key[1]
            discovery_organization = module_organization_instruction
            discovery_plan = taxonomy_plan_instruction
            discovery_granularity = student_taxonomy_granularity_instruction
            discovery_category_rules = student_taxonomy_category_first_instruction
            if chapter_ownership is not None:
                section_name = next(c["title"] for c in chapter_structure["chapters"] if c["id"] == section_name)
                # Ownership is already verified. A module-wide index here can
                # be mistaken for material that every discovery batch must cover.
                discovery_organization = (
                    "VERIFIED SOURCE SCOPE: " + section_name + "\n"
                    "All supplied source blocks belong to this scope. Return topics only from "
                    "these blocks, under this exact category title. Category placement is "
                    "already determined; do not generate the rest of the document's outline. "
                    "A system review label is a placement marker, not a subject to teach."
                )
                discovery_granularity = ""
                discovery_plan = ""
                discovery_category_rules = ""
            group_text = "\n\n".join(discovery_source_text(chunk) for chunk in group)
            return f"""
                Act as a specialist in Instructional Design and Knowledge Organization.
                Analyze the provided module material and reconstruct the recognizable teaching structure already present in the source.
                
                SOURCE GROUNDING — APPLIES TO EVERY RULE BELOW:
                - This is one partial source batch, not the entire document.
                - CONTENT TO ANALYZE is the only evidence for creating topics and descriptions.
                - Category names, syllabus/index entries and planning guides are organizational
                  context only. They are not source content or a checklist to generate.
                - Create a topic only when the current source blocks substantively teach it.
                - Do not fill missing index sections, anticipate later pages, or expand a
                  passing mention into an independently taught subject using outside knowledge.
                - Do not meet module-wide topic targets within an individual batch.
                - Preserve all substantive teaching content in this batch, including content
                  absent from the index; do not invent content to match the index.

                GOAL:
                Build a Study Module taxonomy that preserves the source teaching sequence and structure as closely as possible.

                {language_instruction}

                {discovery_organization}

                {discovery_category_rules}

                {discovery_granularity}

                {discovery_plan}
                
                STRICT RULES:
                1. CATEGORY RULES:

                The provided DOCUMENT SECTION, source document names, pages/slides, and source-block order are important structural signals.

                Your task is to identify the educational Category that best reflects the source material's own organization.

                CATEGORY RULES:

                - Prefer explicit source headings, slide titles, page sections, lecture outline structure, and document sequence when they are recognizable.
                - Categories should represent recognizable teaching blocks from this module.
                - Categories should group multiple related study topics.
                - Categories should be stable across this upload module.
                - Categories may follow document headings when those headings clearly represent the teaching structure.
                - Categories should not represent individual lessons, examples, or subtopics.
                - Multiple source sections may belong to the same Category only when the source clearly treats them as one teaching block.
                - Do not collapse recognizable source units into a generic semantic category if doing so would make the uploaded material harder for a student to recognize.

                Good Categories:
                - Broad educational domains
                - Major areas of study
                - Conceptual learning groups

                Bad Categories:
                - Individual definitions
                - Single examples
                - Paragraph titles
                - Very narrow concepts with no source-structure role
                - Temporary document headings

                - Categories should preserve the educational structure of the source material before applying semantic consolidation.

                - Avoid creating categories unrelated to the document structure.

                - DO NOT invent unrelated or alternative high-level Categories.

                - Keep the hierarchy aligned with the actual structure of the source document.

                - Categories must preserve the educational organization and order already present in the material.

                - Use UPPERCASE for Category names.
                -Each topic must semantically belong to its parent category.

                -Topics and categories must describe the same conceptual domain.
                -Topics must remain narrow enough to represent a focused retrievable study unit.
                -Topics must also be broad enough to support meaningful study,
                  quiz generation, flashcards, and active recall.

                -Avoid placing unrelated concepts inside the same category.

                - Categories should describe a broad educational area, not a specific Study Topic.

                - ALWAYS USE UPPERCASE.
                
                2. TOPIC CREATION RULES:

                - Create ONLY pedagogically meaningful Study Topics.
                - A Study Topic must represent a coherent unit suitable for an actual study session.
                - A Topic title must not duplicate or trivially restate its parent Category name.
                - DO NOT create Topics for:
                - isolated terms
                - single definitions
                - individual list items
                - simple examples
                - local notes, warnings, or observations
                - minor phase labels that restate the same process
                - tiny subcomponents
                - concepts explained with minimal context
                unless they are universally recognized as major standalone concepts in the discipline.

                - Consolidate strongly related concepts only when they are taught together in the source or are redundant.
                - If two candidate topics describe the same learning objective
                  with different wording, merge them into one stronger topic.
                - If a candidate topic is mainly an example, use it in the
                  description of the broader topic instead of making it a
                  standalone topic.

                - Preserve recognizable source subtopics as separate Study Topics when they are meaningful study units.

                GOOD TOPIC CHARACTERISTICS:
                - Represents a coherent study unit
                - Covers a meaningful conceptual area
                - Supports multiple quiz questions
                - Supports multiple flashcards
                - Can reasonably correspond to a focused study session
                - Contains concepts that are commonly studied together
                - Reflects the actual educational structure of the source material

                BAD TOPIC CHARACTERISTICS:
                - Isolated keywords or vocabulary terms
                - Extremely narrow details with little standalone relevance
                - Topics containing only one trivial fact
                - Fragmented micro-topics that do not support meaningful study
                - Examples or local details promoted into standalone topics
                - Several topics that only rephrase the same process, phase, or
                  definition
                - Artificially broad topics combining unrelated concepts

                - A Topic should:
                - support a complete study session
                - contain multiple internal concepts
                - support multiple quiz questions
                - support multiple flashcards
                - represent meaningful educational scope

                - Prefer source-faithful Topics over aggressive semantic reorganization.

                - Topics may aggregate multiple related concepts internally, but not if that hides the module's recognizable teaching order.
                
                3. DESCRIPTION: Provide a dense, academic definition. If the Topic is a consolidation of multiple items, the description must briefly summarize all of them.
                
                4. IMPORTANCE: Rate 1-10 based on how fundamental the concept is to the subject.

                SOURCE EVIDENCE:
                - For every topic, return source_evidence with the supporting SOURCE_BLOCK
                  IDs and support="direct". Select references; do not copy or translate quotations.
                  The backend resolves the original source text from these IDs.
                - Copy chunk_id exactly from SOURCE_BLOCK, not PAGE or a batch-local number.
                - Cite substantive explanations, not merely a heading, outline entry or
                  a matching term. support="direct" asserts that this block teaches the topic,
                  not merely that the block exists. Never invent support to meet coverage.
                - Include supporting diagram labels and continuation text when their
                  meaning is clear in the supplied context; do not invent missing text.
                - Do not create standalone topics from syllabus lists or unreadable fragments.
                - Each cited block must actually support that topic. Do not cite every block
                  merely to achieve coverage. Unresolved material must not be disguised as evidence.

                FORMAT RULES:
                - Return ONLY valid JSON.
                - Ensure names are professional and academically accurate.

                JSON STRUCTURE:
                {{
                "categories": [
                    {{
                    "name": "CATEGORY NAME",
                    "topics": [
                        {{ 
                        "title": "Consolidated Topic Name", 
                        "description": "Comprehensive academic definition covering the grouped concepts", 
                        "importance": 8,
                        "source_evidence": [{{"chunk_id": "SOURCE_BLOCK ID", "support": "direct"}}]
                        }}
                    ]
                    }}
                ]
                }}

                DOCUMENT SECTION:
                {section_name}

                CONTENT TO ANALYZE:
                {group_text}
                """

        planned_batches = {key: list(bounded_batches(
            chunks, prompt_builder=lambda group, key=key: build_discovery_prompt(key, group)))
                           for key, chunks in section_groups.items()}
        total_mini_groups = sum(len(batches) for batches in planned_batches.values())
        discovery_budget_seconds = discovery_budget(total_mini_groups)
        discovery_deadline = time.monotonic() + discovery_budget_seconds
        discovery_batch_index = 0
        gpt_calls_performed = 0
        pipeline_log.start(
            "TOPIC GENERATION",
            sections=len(section_groups),
            budget_seconds=discovery_budget_seconds,
            mini_groups_created=total_mini_groups,
            chunks_processed=len(all_chunks),
        )

        for section_key, section_chunks in section_groups.items():
            _, section_name = section_key
            if chapter_ownership is not None:
                section_name = next(c["title"] for c in chapter_structure["chapters"] if c["id"] == section_name)
            print("📦 TOTAL MINI GROUPS:", total_mini_groups)

            print(
                f"📂 SECTION: {section_name}"
            )

            print(
                f"📦 CHUNKS IN SECTION: {len(section_chunks)}"
            )

            mini_groups = planned_batches[section_key]
            for mini_group in mini_groups:
                remaining_discovery_seconds(discovery_deadline)
                discovery_batch_index += 1


                prompt = build_discovery_prompt(section_key, mini_group)

                batch_ids = {chunk["chunk_id"] for chunk in mini_group}
                batch_started = time.monotonic()
                batch_calls_before = gpt_calls_performed
                try:
                    def create_candidates(request_prompt):
                        nonlocal gpt_calls_performed
                        request_timeout = min(240.0, remaining_discovery_seconds(discovery_deadline))
                        gpt_calls_performed += 1
                        return cost.call(client.with_options(max_retries=0).chat.completions.create,
                            cost_feature="taxonomy", cost_suboperation="candidates",
                            model="gpt-4o-mini", timeout=request_timeout,
                            messages=[{"role": "user", "content": request_prompt}],
                            response_format={"type": "json_object"})
                    data = request_json(create_candidates, prompt,
                        validate=lambda response: validate_discovery_evidence(response, mini_group),
                        deadline=discovery_deadline,
                        diagnostic_context={"batch": discovery_batch_index,
                            "total_batches": total_mini_groups, "chunks": len(mini_group),
                            "project_id": str(project_id),
                            "document_id": str(section_key[0])})

                    for cat in data.get("categories", []):
                        # KEEP ORIGINAL DOCUMENT CATEGORY
                        raw_category = (
                            cat.get("name") or "GENERAL"
                        ).strip().upper()

                        category_name = raw_category
                        
                        
                        
                        for t_obj in cat.get("topics", []):
                            topic_title = (t_obj.get("title") or "").strip()
                            description = (t_obj.get("description") or "").strip()

                            # Recuperiamo l'importanza se presente, altrimenti default a 5
                            importance = t_obj.get("importance", 5)

                            # 🔥 DISPLAY FILTER LOGIC

                            is_display_topic = True

                            #if should_hide_topic(topic_title):
                                #is_display_topic = False

                        

                            #if importance <= 4:
                                #is_display_topic = False

                            if not topic_title:
                                continue

                            # Manteniamo il titolo pulito senza regex aggressive che 
                            # possono rovinare acronimi medici o tecnici
                            topic_title = topic_title.strip()

                            key = topic_title.lower().strip()
                            # Keep repeated candidates until explicit evidence-preserving consolidation.
                            seen_titles.add(key)

                            print(f"➡️ TOPIC: {topic_title} [{category_name}]")
                            all_candidate_topics.append({
                                "category": section_name if chapter_ownership is not None else category_name,
                                "topic": topic_title,
                                "description": description,
                                "importance": importance,
                                "discovery_chunk_ids": sorted(batch_ids),
                                "source_evidence": t_obj.get("source_evidence", []),
                                "source_evidence_rejections": t_obj.get("source_evidence_rejections", []),
                                **({"chapter_id": section_key[1]} if chapter_ownership is not None else {})
    })

                           
                            

                    remaining_discovery_seconds(discovery_deadline)
                    discovered_ids.update(batch_ids)
                except Exception as e:
                    print("FAILED DISCOVERY CHUNKS:", sorted(batch_ids))
                    raise ValueError(f"Discovery failed for source chunks {sorted(batch_ids)}") from e
                finally:
                    print("DISCOVERY_BATCH", json.dumps({
                        "project_id": str(project_id), "batch": discovery_batch_index,
                        "total_batches": total_mini_groups, "chunks": len(batch_ids),
                        "attempts": gpt_calls_performed - batch_calls_before,
                        "elapsed_seconds": time.monotonic() - batch_started,
                        "completed": batch_ids.issubset(discovered_ids),
                    }, sort_keys=True))
        if discovered_ids != eligible_ids:
            raise ValueError(f"Incomplete discovery; missing chunks {sorted(eligible_ids - discovered_ids)}")
        print("DISCOVERY COVERAGE:", {"eligible": len(eligible_ids), "considered": len(discovered_ids),
                                     "failed_or_unprocessed": len(eligible_ids - discovered_ids)})
        print(
            "📚 TOTAL CANDIDATE TOPICS:",
            len(all_candidate_topics)
        )
        print(
            "⏱️ EXTRACTION COMPLETE:",
            round(time.time() - topic_phase_timer, 1),
            "seconds"
        )
        pipeline_log.end(
            "TOPIC GENERATION",
            mini_groups_created=total_mini_groups,
            gpt_calls_performed=gpt_calls_performed,
            topics_generated=len(all_candidate_topics),
        )

        from taxonomy_assignment import save_discovery_checkpoint
        save_discovery_checkpoint(all_candidate_topics, discovery_snapshot,
            module_organization, project_id, module_id, document_id, chapter_ownership)

        topic_phase_timer = time.time()
        print("🌍 STARTING GLOBAL TOPIC CONSOLIDATION")
        pipeline_log.start(
            "TOPIC CONSOLIDATION",
            initial_topics=len(all_candidate_topics),
        )

        print(
                "⏱️ BEFORE FINAL CONSOLIDATION:",
                round(time.time() - topic_start_time, 1),
                "seconds"
             )

        print(
            "📦 TOTAL CANDIDATE TOPICS:",
            len(all_candidate_topics)
        )
        # Apply student category boundaries before evidence planning. Do not let
        # lexical deduplication merge objectives before semantic review.
        candidate_data = {"categories": [{"name": c["category"], "topics": [{
            "title": c["topic"], "description": c["description"], "importance": c["importance"],
            "candidate_ids": [str(i)]}]} for i, c in enumerate(all_candidate_topics)]}
        if chapter_ownership is None:
            candidate_data = _apply_module_organization_category_guard(
                candidate_data, module_organization, deduplicate=False)
            candidate_data = _apply_syllabus_category_guard(
                candidate_data, module_organization, deduplicate=False)
        validate_candidate_coverage(candidate_data, [str(i) for i in range(len(all_candidate_topics))])
        for category in candidate_data["categories"]:
            for topic in category["topics"]:
                candidate = all_candidate_topics[int(topic["candidate_ids"][0])]
                candidate["category"] = category["name"].strip().upper()
        candidate_ledger = build_immutable_taxonomy_ledger({"categories": [
            {"name": c["category"], "topics": [{"title": c["topic"],
             "description": c["description"], "importance": c["importance"]}]}
            for c in all_candidate_topics]})
        for candidate, entry in zip(all_candidate_topics, candidate_ledger):
            candidate.update(assignment_id=str(uuid.uuid4()), embedding=entry.embedding,
                source_section=None if _uses_authoritative_student_organization(module_organization)
                else entry.original_category)
        candidate_links, planned_snapshot = plan_assignments(
            db, all_candidate_topics, project_id, calculate_topic_chunk_score,
            module_id=module_id, document_id=document_id, primary=PRIMARY_ASSIGNMENT_THRESHOLD,
            max_topics=MAX_TOPICS_PER_CHUNK, rescue=TOPIC_RESCUE_THRESHOLD,
            pair_budget=MAX_ASSIGNMENT_MATCHES,
            **({"chapter_ownership": chapter_ownership} if chapter_ownership is not None else {}))
        db.rollback()  # release planning reads BEFORE further AI requests
        if planned_snapshot != discovery_snapshot:
            raise ValueError("Source changed between discovery and assignment planning")
        for candidate in all_candidate_topics:
            candidate["evidence_ids"] = candidate_links[candidate["assignment_id"]]
        if source_review_enabled:
            from taxonomy_source_review import prepare_source_review, recover_source_links, RecoveryValidationError
            def request_source_recovery(prompt, timeout=30):
                response = cost.call(client.with_options(max_retries=0).chat.completions.create,
                    cost_feature="taxonomy", cost_suboperation="source_link_recovery",
                    model="gpt-4o-mini", timeout=timeout,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"})
                usage = getattr(response, "usage", None)
                print("SOURCE_RECOVERY_RESPONSE", json.dumps({
                    "finish_reason": getattr(response.choices[0], "finish_reason", None),
                    "input_tokens": getattr(usage, "prompt_tokens", None),
                    "output_tokens": getattr(usage, "completion_tokens", None),
                    "prompt_characters": len(prompt)}))
                if getattr(response.choices[0], "finish_reason", None) != "stop":
                    raise RecoveryValidationError("response_incomplete")
                try:
                    return parse_organization_response(response.choices[0].message.content)
                except (ValueError, TypeError):
                    raise RecoveryValidationError("response_parse_failed") from None
            all_candidate_topics, recovery_diagnostic = recover_source_links(
                all_candidate_topics, all_chunks, request_source_recovery, chapter_ownership,
                language_instruction=language_instruction, request_accepts_timeout=True)
            print("SOURCE_LINK_RECOVERY", json.dumps(recovery_diagnostic, sort_keys=True))
            repaired_candidates = [c for c in all_candidate_topics if c.get("recovery_repaired")]
            if repaired_candidates:
                repair_ledger = build_immutable_taxonomy_ledger({"categories": [
                    {"name": c["category"], "topics": [{"title": c["topic"],
                     "description": c["description"], "importance": c["importance"]}]}
                    for c in repaired_candidates]})
                if len(repair_ledger) != len(repaired_candidates):
                    raise ValueError("Recovery embedding ledger incomplete")
                for candidate, entry in zip(repaired_candidates, repair_ledger):
                    candidate["embedding"] = entry.embedding

            all_candidate_topics, source_review_report = prepare_source_review(
                all_candidate_topics, all_chunks, discovery_snapshot, chapter_ownership)
            source_review_report["recovery"] = recovery_diagnostic
            for entry in source_review_report["entries"]:
                if entry["status"] == "pending":
                    entry["reason"] = recovery_diagnostic["source_outcomes"].get(
                        entry["chunk_id"], "no_validated_topic_link")
            print("SOURCE_REVIEW_ACCOUNTING", json.dumps({
                "supported_candidates": len(all_candidate_topics),
                "unsupported_candidates": len(source_review_report["unsupported_candidates"]),
                "pending_chunks": sum(e["status"] == "pending" for e in source_review_report["entries"])}))
        elif chapter_ownership is not None:
            from taxonomy_assignment import validate_chapter_coverage
            validate_chapter_coverage(all_candidate_topics, all_chunks, chapter_ownership)
        total_candidate_topics = len(all_candidate_topics)
        def create_consolidation(request_prompt):
            return cost.call(client.with_options(max_retries=0).chat.completions.create,
                cost_feature="taxonomy", cost_suboperation="consolidation",
                model="gpt-4o-mini", timeout=240,
                messages=[{"role": "user", "content": request_prompt}],
                response_format={"type": "json_object"})
        final_data = consolidate_candidates(all_candidate_topics, create_consolidation,
            language_instruction, protected_categories=(str(module_organization.get("organization_mode") or "infer") != "infer"),
            source_text={c["chunk_id"]: c["text"] for c in all_chunks},
            log_context={"project_id": str(project_id), "module_id": str(module_id) if module_id else None})
        validate_evidence(final_data, all_candidate_topics, eligible_ids)
        published_topics = [t for category in final_data["categories"] for t in category["topics"]]
        prepared_links = {t["assignment_id"]: set(t["evidence_ids"]) for t in published_topics}
        validate_candidate_coverage(final_data, [str(i) for i in range(total_candidate_topics)])
        accounted_candidates = total_candidate_topics
        print("CANDIDATE COVERAGE:", {"generated": total_candidate_topics,
                                      "retained_or_merged": total_candidate_topics})
        final_topics = sum(
            1
            for cat in final_data.get("categories", [])
            for topic_object in cat.get("topics", [])
            if (
                topic_object.get("title")
                or topic_object.get("topic")
                or ""
            ).strip()
        )

        print(
            "📊 TOPICS AFTER CONSOLIDATION:",
            final_topics
        )
        pipeline_log.end(
            "TOPIC CONSOLIDATION",
            initial_topics=total_candidate_topics,
            final_topics=final_topics,
        )

        global_organization_enabled = (os.getenv("DOUNO_GLOBAL_CATEGORY_ORGANIZATION", "0") == "1"
                                       or chapter_structure is not None
                                       or module_organization.get("organization_mode") in {"manual", "syllabus"})
        if chapter_ownership is not None:
            from taxonomy_organization import organize_verified_chapters
            chapter_result = organize_verified_chapters(final_data, chapter_structure, chapter_ownership,
                chunks=chapter_chunks if (module_organization.get('organization_mode') or 'infer') == 'infer' else None)
            if chapter_result is None:
                raise ValueError("Chapter ownership changed during consolidation")
            final_data = chapter_result
            published_topics = [t for c in final_data["categories"] for t in c["topics"]]
            validate_evidence(final_data, all_candidate_topics, eligible_ids)
        def request_organization(prompt, stage):
            response = cost.call(
                client.with_options(max_retries=0).chat.completions.create,
                cost_feature="taxonomy", cost_suboperation=stage,
                model="gpt-4o-mini", timeout=240,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"})
            usage = getattr(response, "usage", None)
            print("CATEGORY ORGANIZATION RESPONSE:", json.dumps({
                "project_id": str(project_id),
                "module_id": str(module_id) if module_id else None,
                "stage": stage,
                "model": getattr(response, "model", "gpt-4o-mini"),
                "finish_reason": getattr(response.choices[0], "finish_reason", None),
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
                "prompt_characters": len(prompt),
            }, sort_keys=True))
            if getattr(response.choices[0], "finish_reason", "stop") != "stop":
                raise ValueError("Category organization response did not finish")
            return parse_organization_response(response.choices[0].message.content)
        selected_output_language = (module_organization.get("organization_blueprint") or {}).get("output_language")
        if chapter_ownership is not None:
            from taxonomy_organization import resolve_index_review
            final_data = resolve_index_review(final_data, request_organization, all_chunks, None)
            validate_evidence(final_data, all_candidate_topics, eligible_ids)
            published_topics = [t for c in final_data["categories"] for t in c["topics"]]
        if global_organization_enabled and chapter_ownership is None:
            mode = module_organization.get("organization_mode") or "infer"
            final_data = organize_categories(
                final_data, mode, (syllabus_categories if mode == "syllabus"
                                   else _global_organization_categories(module_organization)),
                request_organization,
                constraints=(module_organization.get("organization_blueprint") if mode != "infer" else None),
                document_context={"document_title": document_title or (all_chunks[0]["document"] if all_chunks else ""),
                                  "output_language": None, "require_hierarchy": True})
            validate_evidence(final_data, all_candidate_topics, eligible_ids)
            validate_candidate_coverage(final_data, [str(i) for i in range(total_candidate_topics)])
            published_topics = [t for c in final_data["categories"] for t in c["topics"]]
            print("CATEGORY ORGANIZATION REVIEW COUNTS:", json.dumps(category_distribution(final_data)))

        from taxonomy_organization import coalesce_identical_topics
        final_data = coalesce_identical_topics(final_data, all_candidate_topics)
        validate_evidence(final_data, all_candidate_topics, eligible_ids)
        published_topics = [t for c in final_data["categories"] for t in c["topics"]]
        prepared_links = {t["assignment_id"]: set(t["evidence_ids"]) for t in published_topics}
        print("EXACT_TOPIC_CLEANUP", json.dumps({"before": final_topics,
              "after": len(published_topics), "merged": final_topics - len(published_topics)}))
        final_topics = len(published_topics)

        # Upload-only language adapter: downstream APIs receive the same final
        # fields and identifiers, not aliases or a separate translated taxonomy.
        from taxonomy_organization import translate_final_taxonomy
        pipeline_log.start("TAXONOMY TRANSLATION", target_language=selected_output_language,
                           topics=final_topics)
        final_data = translate_final_taxonomy(
            final_data, selected_output_language, request_organization, skip_matching_prose=True,
            preserve_category_names=(module_organization.get("organization_mode") in {"manual", "syllabus"}))
        validate_evidence(final_data, all_candidate_topics, eligible_ids)
        published_topics = [t for c in final_data["categories"] for t in c["topics"]]
        pipeline_log.end("TAXONOMY TRANSLATION",
                         status="validated" if selected_output_language else "not_requested",
                         topics=len(published_topics))

        print("🧬 PRECOMPUTING IMMUTABLE TOPIC LEDGER")
        topic_ledger = build_immutable_taxonomy_ledger(
            final_data
        )

        cost.metrics(topics_generated=final_topics)
        if len(topic_ledger) != final_topics:
            raise Exception(
                "Immutable topic ledger count mismatch: "
                f"expected {final_topics}, got {len(topic_ledger)}"
            )

        print(
            "✅ IMMUTABLE TOPIC LEDGER READY:",
            len(topic_ledger),
            "topics"
        )

        try:
            if not global_organization_enabled:
                audit_taxonomy_reorganization(
                    final_data=final_data,
                    project_id=project_id
                )
        except Exception as audit_error:
            print(
                "❌ TAXONOMY AUDIT FAILED — "
                "CONTINUING EXISTING PIPELINE UNCHANGED:",
                repr(audit_error)
            )

        original_category_mapping = {
            entry.original_category: entry.original_category
            for entry in topic_ledger
        }
        category_mapping = original_category_mapping

        db.rollback()  # no pending writes; start a short publication transaction
        publication_started = time.monotonic()
        publication_previous = publication_started

        def publication_checkpoint(phase):
            nonlocal publication_previous
            now = time.monotonic()
            print("TAXONOMY PUBLICATION CHECKPOINT:", {
                "phase": phase, "seconds": round(now - publication_previous, 3),
                "elapsed": round(now - publication_started, 3),
                "remaining": round(TAXONOMY_PUBLICATION_TIMEOUT_SECONDS - (now - publication_started), 3)})
            publication_previous = now
            if now - publication_started > TAXONOMY_PUBLICATION_TIMEOUT_SECONDS:
                raise TimeoutError("Taxonomy publication deadline exceeded at " + phase)

        _lock_taxonomy_scope(db, project_id, module_id, document_id, require_editable=True)
        publication_checkpoint("scope_lock")
        if not document_attempt_current(db, project_id, document_id, run_id):
            raise ValueError("Document processing attempt was superseded")
        publication_checkpoint("attempt_check")
        current_ids = {row[0] for row in db.execute(text(f"""
            select chunks.id from chunks {document_join}
            where chunks.project_id = :project_id {document_filter}
              and chunks.chunk_role = 'teaching'
        """), topic_scope_params).fetchall()}
        publication_checkpoint("source_ids")
        if (current_ids != eligible_ids or
                source_snapshot(db, project_id, module_id, document_id) != planned_snapshot):
            raise ValueError("Source chunks changed during discovery; replacement not published")
        publication_checkpoint("source_snapshot")
        if global_organization_enabled and _get_study_module_organization_metadata(db, module_id) != module_organization:
            raise ValueError("Student organization changed; replacement not published")

        publication_checkpoint("organization_settings")

        pipeline_log.start(
            "TOPIC PERSISTENCE",
            operation="persist topics",
            topics_to_persist=len(topic_ledger),
        )
        publication_checkpoint("before_replacement")
        replace_document_taxonomy(db, project_id, document_id)

        publication_checkpoint("replacement")
        print("🧹 TOPICS + TOPIC_CHUNKS REPLACEMENT SCOPE:", document_id)
        validate_evidence(final_data, all_candidate_topics, current_ids)
        topic_insert_rows = []
        for ledger_entry, published_topic in zip(topic_ledger, published_topics):
            organized_category = final_data["categories"][ledger_entry.source_position[0]]
            category_name = (organized_category["name"] if global_organization_enabled
                             else category_mapping[ledger_entry.original_category])
            source_section = (
                None
                if _uses_authoritative_student_organization(
                    module_organization
                )
                else organized_category.get('macrocategory') or ledger_entry.original_category
            )
            if global_organization_enabled and organized_category.get("system_review"):
                source_section = REVIEW_MARKER
            embedding_str = "[" + ",".join(
                map(str, ledger_entry.embedding)
            ) + "]"

            topic_insert_rows.append(
                {
                    "id": published_topic["assignment_id"],
                    "project_id": project_id,
                    "document_id": document_id,
                    "module_id": module_id,
                    "category": category_name,
                    "topic": ledger_entry.topic,
                    "description": ledger_entry.description,
                    "embedding": embedding_str,
                    "is_display_topic": True,
                    "source_section": source_section,
                    "category_order_index": ledger_entry.source_position[0],
                    "topic_order_index": ledger_entry.source_position[1],
                }
            )

        publication_checkpoint("prepare_topic_rows")
        for offset in range(0, len(topic_insert_rows), 200):
            publication_checkpoint("before_topic_batch")
            db.execute(
                text("""
                    insert into topics
                    (
                        id,
                        project_id,
                        document_id,
                        module_id,
                        category,
                        topic,
                        description,
                        embedding,
                        is_display_topic,
                        source_section,
                        category_order_index,
                        topic_order_index
                    )
                    values
                    (
                        :id,
                        :project_id,
                        :document_id,
                        :module_id,
                        :category,
                        :topic,
                        :description,
                        CAST(:embedding AS vector),
                        :is_display_topic,
                        :source_section,
                        :category_order_index,
                        :topic_order_index
                    )
                """),
                topic_insert_rows[offset:offset + 200],
            )
            publication_checkpoint("topic_batch")

        print(
            "⏱️ TOPICS SAVED:",
            round(time.time() - topic_phase_timer, 1),
            "seconds"
        )
        pipeline_log.end(
            "TOPIC PERSISTENCE",
            topics_persisted=len(topic_ledger),
        )
        topic_phase_timer = time.time()
        print("🧠 STARTING TOPIC-CHUNK ASSIGNMENT")
        pipeline_log.start("TOPIC ASSIGNMENT")

        try:
            assign_topics_to_chunks(
                project_id,
                document_id=document_id,
                module_id=module_id,
                db_session=db,
                deadline=publication_started + TAXONOMY_PUBLICATION_TIMEOUT_SECONDS,
                prepared_links=prepared_links,
            )
            publication_checkpoint("topic_links")
            if source_review_report is not None:
                from taxonomy_source_review import persist_source_review
                persist_source_review(db, project_id, document_id, source_review_report)
                publication_checkpoint("source_review")
            assignment_matches = db.execute(
                text(f"""
                    SELECT count(*)
                    FROM topic_chunks tc
                    JOIN topics t ON t.id = tc.topic_id
                    WHERE t.project_id = :project_id
                    {topic_alias_filter}
                """),
                topic_scope_params
            ).scalar()
            print("✅ TOPIC-CHUNK ASSIGNMENT COMPLETED")
            print(
            "⏱️ ASSIGNMENT COMPLETE:",
            round(time.time() - topic_phase_timer, 1),
            "seconds"
        )
            db.execute(
                text(f"""
                    with ordered_chunks as (
                        select
                            c.id as chunk_id,
                            c.page,
                            row_number() over (
                                order by
                                    coalesce(d.module_order_index, 2147483647) asc,
                                    c.page asc nulls last,
                                    c.id asc
                            ) as source_block_index
                        from chunks c
                        left join documents d
                          on d.id = c.document_id
                         and d.project_id = c.project_id
                        where c.project_id = :project_id
                        {chunk_alias_filter}
                    ),
                    topic_sources as (
                        select
                            t.id as topic_id,
                            min(oc.page) as first_source_page,
                            min(oc.source_block_index) as first_source_block_index
                        from topics t
                        join topic_chunks tc on tc.topic_id = t.id
                        join ordered_chunks oc on oc.chunk_id = tc.chunk_id
                        where t.project_id = :project_id
                        {topic_alias_filter}
                        group by t.id
                    )
                    update topics t
                    set first_source_page = topic_sources.first_source_page,
                        first_source_block_index = topic_sources.first_source_block_index
                    from topic_sources
                    where t.id = topic_sources.topic_id
                """),
                topic_scope_params
            )
            pipeline_log.end(
                "TOPIC ASSIGNMENT",
                matches_created=assignment_matches,
            )
        except Exception as e:
            pipeline_log.fail(e, "TOPIC ASSIGNMENT")
            print("❌ TOPIC-CHUNK ASSIGNMENT FAILED:", e)
            raise

        output_valid = db.execute(
            text(f"""
                SELECT
                    EXISTS (
                        SELECT 1
                    FROM topics
                    WHERE project_id = :project_id
                        {topic_filter}
                    )
                    AND EXISTS (
                        SELECT 1
                        FROM topic_chunks tc
                        JOIN topics t ON t.id = tc.topic_id
                        WHERE t.project_id = :project_id
                        {topic_alias_filter}
                    )
            """),
            topic_scope_params
        ).scalar()

        if not output_valid:
            raise Exception("Topic processing completed without topics or topic-chunk assignments")

        
        # ======================
        # FINAL STATUS UPDATE
        # ======================

        

        if time.monotonic() - publication_started > TAXONOMY_PUBLICATION_TIMEOUT_SECONDS:
            raise TimeoutError("Taxonomy publication exceeded 120 seconds; rolled back")
        if document_id:
            db.execute(text("update documents set taxonomy_status='ready' where id=:document_id and project_id=:project_id"),
                       {"document_id": document_id, "project_id": project_id})
            refresh_taxonomy_status(db, project_id, module_id)
        if document_id or not mark_project_completed:
            db.commit()
            publication_committed = True
            pipeline_log.total(
                sections=len(section_groups),
                mini_groups_created=total_mini_groups,
                initial_topics=total_candidate_topics,
                final_topics=final_topics,
                topics_persisted=len(topic_ledger),
                matches_created=assignment_matches,
                topic_status="processing",
            )
            return True

        final_db = db

        pipeline_log.start(
            "DATABASE COMMIT",
            operation="set topic_status completed",
        )
        final_db.execute(
            text("""
                UPDATE projects
                SET topic_status = 'completed'
                WHERE id = :project_id
            """),
            {"project_id": project_id}
        )
        if module_id:
            final_db.execute(
                text("""
                    UPDATE study_modules
                    SET taxonomy_status = 'ready',
                        status = 'pending_study'
                    WHERE id = :module_id
                      AND project_id = :project_id
                """),
                {
                    "module_id": module_id,
                    "project_id": project_id,
                }
            )

        final_db.commit()
        publication_committed = True

        print("TAXONOMY PUBLICATION SECONDS:", round(time.monotonic() - publication_started, 3))
        taxonomy_after_generation = _get_taxonomy_diagnostic_snapshot(
            db,
            project_id,
            document_id=document_id,
            module_id=module_id,
        )
        _print_taxonomy_state_snapshot(
            "TAXONOMY STATE AFTER GENERATION",
            taxonomy_after_generation,
        )
        _print_taxonomy_evolution_summary(
            taxonomy_before_generation,
            taxonomy_after_generation,
        )

        check = final_db.execute(
            text("""
                SELECT topic_status
                FROM projects
                WHERE id = :project_id
            """),
            {"project_id": project_id}
        ).fetchone()

        print("✅ PROJECT TOPIC STATUS = COMPLETED")
        print("🔥 STATUS READBACK:", check[0])
        try:
            topic_count = final_db.execute(
                text("""
                    SELECT count(*)
                    FROM topics
                    WHERE project_id = :project_id
                """),
                {"project_id": project_id}
            ).scalar() or 0
            topic_chunk_count = final_db.execute(
                text("""
                    SELECT count(*)
                    FROM topic_chunks tc
                    JOIN topics t ON t.id = tc.topic_id
                    WHERE t.project_id = :project_id
                """),
                {"project_id": project_id}
            ).scalar() or 0
            print("==================================================")
            print("UPLOAD FLIGHT RECORDER — BACKGROUND COMPLETE")
            print("==================================================")
            print(f"Project ID: {project_id}")
            print(f"topic_status: {check[0]}")
            print(f"topics count: {topic_count}")
            print(f"topic_chunks count: {topic_chunk_count}")
            print(f"timestamp: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
            print("==================================================")
        except Exception as diagnostics_error:
            print("UPLOAD FLIGHT RECORDER — BACKGROUND COMPLETE diagnostics failed:", diagnostics_error)
        pipeline_log.end(
            "DATABASE COMMIT",
            topic_status=check[0],
        )
        pipeline_log.total(
            sections=len(section_groups),
            mini_groups_created=total_mini_groups,
            initial_topics=total_candidate_topics,
            final_topics=final_topics,
            topics_persisted=len(topic_ledger),
            matches_created=assignment_matches,
            topic_status=check[0],
        )
        topic_snapshot = pipeline_log.snapshot(
            sections=len(section_groups),
            mini_groups_created=total_mini_groups,
            initial_topics=total_candidate_topics,
            final_topics=final_topics,
            topics_persisted=len(topic_ledger),
            matches_created=assignment_matches,
            topic_status=check[0],
        )
        existing_summary = _UPLOAD_DIAGNOSTIC_SUMMARIES.get(project_id, {})
        combined_snapshot = _merge_upload_diagnostic_snapshots(
            existing_summary.get("upload"),
            topic_snapshot,
        )
        UploadPipelineLogger.print_summary(
            "UPLOAD PIPELINE SUMMARY",
            combined_snapshot,
        )
        _UPLOAD_DIAGNOSTIC_SUMMARIES.pop(project_id, None)

        final_db.close()
        return True
        

    except Exception as e:
        db.rollback()
        if publication_committed:
            print("Post-publication diagnostics failed:", e)
            return True
        if not processing_started:
            print("Taxonomy processing rejected:", e)
            return False
        print("DISCOVERY FAILURE COVERAGE:", {"eligible": len(eligible_ids), "considered": len(discovered_ids),
                                            "failed_or_unprocessed": sorted(eligible_ids - discovered_ids),
                                            "generated_candidates": len(all_candidate_topics),
                                            "retained_or_merged_candidates": accounted_candidates})
        pipeline_log.failure_summary(e)
        existing_summary = _UPLOAD_DIAGNOSTIC_SUMMARIES.get(project_id, {})
        combined_snapshot = _merge_upload_diagnostic_snapshots(
            existing_summary.get("upload"),
            pipeline_log.snapshot(),
        )
        UploadPipelineLogger.print_summary(
            "COMPLETED PHASE TIMING SUMMARY",
            combined_snapshot,
        )
        db.rollback()
        print("BACKGROUND TOPICS ERROR:", e)
        pipeline_log.start(
            "DATABASE COMMIT",
            operation="set topic_status error",
        )
        if not document_attempt_current(db, project_id, document_id, run_id):
            return False
        _lock_taxonomy_scope(db, project_id, module_id, document_id)
        if not document_attempt_current(db, project_id, document_id, run_id):
            return False
        db.execute(text("update documents set taxonomy_status='failed' where id=:document_id and project_id=:project_id and taxonomy_status='building'"),
                   {"document_id": document_id, "project_id": project_id})
        refresh_taxonomy_status(db, project_id, module_id)
        db.commit()
        pipeline_log.end("DATABASE COMMIT")
        return False
    finally:
        db.close()

@cost.operation("taxonomy_batch")
def process_uploaded_documents_topics_task(
    project_id: str,
    uploaded_documents: list,
    module_id: Optional[str] = None,
):
    outcomes = {}
    documents = {str(d["document_id"]): d for d in uploaded_documents}
    db = SessionLocal()
    try:
        _lock_taxonomy_scope(db, project_id, module_id, require_editable=True)
        attempts = {}
        for document_id in documents:
            queue_document(db, project_id, document_id, module_id)
            attempts[document_id] = db.execute(text("select taxonomy_run_id from documents where id=:id"), {"id": document_id}).scalar()
        refresh_taxonomy_status(db, project_id, module_id)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    for document_id, document in documents.items():
        # Each call owns its publication transaction; failure never rolls back a sibling.
        try:
            outcomes[document_id] = process_topics_task(
                project_id, document_id=document_id, document_title=document.get("title"),
                mark_project_completed=False, module_id=module_id, expected_run_id=attempts[document_id])
        except Exception as error:
            print("DOCUMENT TAXONOMY ERROR:", document_id, type(error).__name__)
            outcomes[document_id] = False
            db = SessionLocal()
            try:
                _lock_taxonomy_scope(db, project_id, module_id)
                if not document_attempt_current(db, project_id, document_id, attempts[document_id]):
                    continue
                db.execute(text("""update documents set taxonomy_status='failed'
                    where project_id=:project_id and id=:document_id
                    and taxonomy_status in ('queued','building')"""),
                    {"project_id": project_id, "document_id": document_id})
                refresh_taxonomy_status(db, project_id, module_id)
                db.commit()
            except Exception:
                db.rollback()
                raise  # Cannot safely coordinate further work if state persistence is unavailable.
            finally:
                db.close()
    print("DOCUMENT TAXONOMY OUTCOMES:", json.dumps(outcomes, sort_keys=True))
    return outcomes


def assign_topics_to_chunks(
    project_id: str,
    document_id: Optional[str] = None,
    module_id: Optional[str] = None,
    db_session=None,
    deadline=None,
    prepared_links=None,
):

    if prepared_links is not None:
        if db_session is None:
            raise ValueError("Prepared evidence requires the publication transaction")
        publish_prepared_topic_links(db_session, project_id, module_id, document_id, prepared_links, deadline)
        return

    owns_session = db_session is None
    db = SessionLocal() if owns_session else db_session
    def check_deadline():
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("Taxonomy assignment publication deadline exceeded")
    pipeline_log = UploadPipelineLogger(
        "UPLOAD TOPIC ASSIGNMENT",
        project_id=project_id,
    )

    def build_in_clause(prefix, values):
        placeholders = []
        params = {}

        for index, value in enumerate(values):
            key = f"{prefix}_{index}"
            placeholders.append(f":{key}")
            params[key] = value

        return ", ".join(placeholders), params

    def calculate_final_score(row):
        return calculate_topic_chunk_score(
            row[1],
            row[2],
            row[4],
            row[5],
            row[6],
        )

    topic_filter = ""
    topic_alias_filter = ""
    chunk_filter = ""
    chunk_alias_filter = ""
    chunk_join = ""
    chunk_table_join = ""
    scope_params = {"project_id": project_id}

    if module_id:
        topic_filter = "and module_id = :module_id"
        topic_alias_filter = "and t.module_id = :module_id"
        chunk_join = """
            join documents d
              on d.id = chunks.document_id
             and d.project_id = chunks.project_id
        """
        chunk_table_join = """
            join documents d
              on d.id = c.document_id
             and d.project_id = c.project_id
        """
        chunk_filter = "and d.module_id = :module_id"
        chunk_alias_filter = "and d.module_id = :module_id"
        scope_params["module_id"] = module_id
    if document_id:
        topic_filter += " and document_id = :document_id"
        topic_alias_filter += " and t.document_id = CAST(:document_id AS uuid)"
        chunk_filter += " and chunks.document_id = :document_id"
        chunk_alias_filter += " and c.document_id = CAST(:document_id AS text)"
        scope_params["document_id"] = document_id

    def get_coverage_stats():
        return db.execute(
            text(f"""
                select
                    (
                        select count(*)
                        from topic_chunks tc
                        join topics t on t.id = tc.topic_id
                        where t.project_id = :project_id
                        {topic_alias_filter}
                    ) as total_links,
                    (
                        select count(distinct tc.topic_id)
                        from topic_chunks tc
                        join topics t on t.id = tc.topic_id
                        where t.project_id = :project_id
                        {topic_alias_filter}
                    ) as covered_topics,
                    (
                        select count(distinct tc.chunk_id)
                        from topic_chunks tc
                        join topics t on t.id = tc.topic_id
                        where t.project_id = :project_id
                        {topic_alias_filter}
                    ) as covered_chunks,
                    (
                        select coalesce(max(topic_count), 0)
                        from (
                            select tc.chunk_id, count(*) as topic_count
                            from topic_chunks tc
                            join topics t on t.id = tc.topic_id
                            where t.project_id = :project_id
                            {topic_alias_filter}
                            group by tc.chunk_id
                        ) chunk_counts
                    ) as max_topics_per_chunk
            """),
            scope_params
        ).fetchone()

    try:

        pipeline_log.header()
        print("🔗 START TOPIC ASSIGNMENT")
        print("🧪 ENTER assign_topics_to_chunks")
        if document_id:
            print("🧪 ASSIGNMENT DOCUMENT SCOPE:", document_id)
        if module_id:
            print("🧪 ASSIGNMENT MODULE SCOPE:", module_id)

        pipeline_log.start(
            "DATABASE COMMIT",
            operation="ensure chunk roles",
        )
        project_chunk_roles = ensure_project_chunk_roles(
            db,
            project_id,
            document_id=document_id,
            module_id=module_id,
        )
        if owns_session:
            db.commit()
        pipeline_log.end("DATABASE COMMIT")

        pipeline_log.start("TOPIC ASSIGNMENT SETUP")
        topics_count = db.execute(
            text(f"""
                select count(*)
                from topics
                where project_id = :project_id
                {topic_filter}
            """),
            scope_params
        ).fetchone()[0]

        chunks_count = db.execute(
            text(f"""
                select count(*)
                from chunks
                {chunk_join}
                where chunks.project_id = :project_id
                {chunk_filter}
                and chunks.chunk_role = 'teaching'
            """),
            scope_params
        ).fetchone()[0]

        total_chunks_count = len(project_chunk_roles)
        print("ELIGIBLE TEACHING CHUNKS:", chunks_count)
        print(
            "EXCLUDED CHUNKS:",
            total_chunks_count - chunks_count
        )

        if topics_count <= 0 or chunks_count <= 0:
            raise Exception(
                f"Topic assignment requires topics and chunks "
                f"(topics={topics_count}, chunks={chunks_count})"
            )

        if topics_count > MAX_ASSIGNMENT_MATCHES:
            raise Exception(
                "Topic count exceeds the complete-ranking candidate budget "
                f"({topics_count} > {MAX_ASSIGNMENT_MATCHES})"
            )

        total_candidate_pairs = chunks_count * topics_count
        phase_a_batch_size = max(
            1,
            min(
                chunks_count,
                MAX_ASSIGNMENT_MATCHES // topics_count
            )
        )
        phase_a_total_batches = (
            chunks_count + phase_a_batch_size - 1
        ) // phase_a_batch_size

        print("📊 ASSIGNMENT CHUNKS:", chunks_count)
        print("📊 ASSIGNMENT TOPICS:", topics_count)
        print("🔢 TOTAL CANDIDATE PAIRS:", total_candidate_pairs)
        print("📦 CANDIDATE BUDGET PER BATCH:", MAX_ASSIGNMENT_MATCHES)
        print("📦 PHASE A CHUNK BATCH SIZE:", phase_a_batch_size)
        print("📦 PHASE A EXPECTED BATCHES:", phase_a_total_batches)
        pipeline_log.end(
            "TOPIC ASSIGNMENT SETUP",
            topics_count=topics_count,
            chunks_processed=chunks_count,
            excluded_chunks=total_chunks_count - chunks_count,
            total_candidate_pairs=total_candidate_pairs,
            phase_a_batch_size=phase_a_batch_size,
            phase_a_total_batches=phase_a_total_batches,
        )

        # Phase A is atomic with deletion so a failure preserves old links.
        pipeline_log.start(
            "TOPIC ASSIGNMENT PHASE A",
            batches=phase_a_total_batches,
            total_candidate_pairs=total_candidate_pairs,
        )
        db.execute(
            text(f"""
                delete from topic_chunks
                where topic_id in (
                    select id
                    from topics
                    where project_id = :project_id
                    {topic_filter}
                )
            """),
            scope_params
        )

        phase_a_links = 0
        phase_a_pairs_processed = 0
        last_chunk_id = 0

        for batch_number in range(1, phase_a_total_batches + 1):
            check_deadline()
            chunk_rows = db.execute(
                text(f"""
                    select chunks.id
                    from chunks
                    {chunk_join}
                    where chunks.project_id = :project_id
                    {chunk_filter}
                    and chunks.chunk_role = 'teaching'
                    and chunks.id > :last_chunk_id
                    order by chunks.id
                    limit :batch_size
                """),
                {
                    **scope_params,
                    "last_chunk_id": last_chunk_id,
                    "batch_size": phase_a_batch_size,
                }
            ).fetchall()

            chunk_ids = [row[0] for row in chunk_rows]
            if not chunk_ids:
                raise Exception(
                    f"Phase A batch {batch_number} returned no chunks"
                )

            chunk_clause, chunk_params = build_in_clause(
                "phase_a_chunk",
                chunk_ids
            )
            candidate_params = {
                **scope_params,
                **chunk_params,
            }
            matches = db.execute(
                text(f"""
                    select
                        c.id as chunk_id,
                        c.chunk_text,
                        c.section,
                        t.id as topic_id,
                        t.topic,
                        t.source_section,
                        c.embedding <#> t.embedding as negative_inner_product
                    from chunks c
                    {chunk_table_join}
                    join topics t on t.project_id = c.project_id
                    where c.project_id = :project_id
                    {chunk_alias_filter}
                    {topic_alias_filter}
                    and c.id in ({chunk_clause})
                    order by c.id, t.id
                """),
                candidate_params
            ).fetchall()

            expected_pairs = len(chunk_ids) * topics_count
            actual_pairs = len(matches)

            print(
                f"📦 PHASE A BATCH: {batch_number}/{phase_a_total_batches}"
            )
            print("📦 PHASE A BATCH CHUNKS:", len(chunk_ids))
            print("🔢 PHASE A EXPECTED PAIRS:", expected_pairs)
            print("🔢 PHASE A ACTUAL PAIRS:", actual_pairs)

            if actual_pairs != expected_pairs:
                raise Exception(
                    "Incomplete Phase A ranking: "
                    f"expected {expected_pairs} pairs, got {actual_pairs}"
                )

            candidates_by_chunk = {
                chunk_id: []
                for chunk_id in chunk_ids
            }

            for row in matches:
                final_score = calculate_final_score(row)
                if final_score is None:
                    continue

                candidates_by_chunk[row[0]].append(
                    {
                        "topic_id": row[3],
                        "chunk_id": row[0],
                        "score": final_score,
                    }
                )

            batch_assignments = []
            for chunk_id in chunk_ids:
                eligible = [
                    candidate
                    for candidate in candidates_by_chunk[chunk_id]
                    if candidate["score"] >= PRIMARY_ASSIGNMENT_THRESHOLD
                ]
                eligible.sort(
                    key=lambda candidate: (
                        -candidate["score"],
                        str(candidate["topic_id"]),
                    )
                )
                batch_assignments.extend(
                    {
                        "topic_id": candidate["topic_id"],
                        "chunk_id": candidate["chunk_id"],
                    }
                    for candidate in eligible[:MAX_TOPICS_PER_CHUNK]
                )

            if batch_assignments:
                db.execute(
                    text("""
                        insert into topic_chunks
                        (topic_id, chunk_id)
                        values
                        (:topic_id, :chunk_id)
                    """),
                    batch_assignments
                )

            batch_links = len(batch_assignments)
            phase_a_links += batch_links
            phase_a_pairs_processed += actual_pairs
            last_chunk_id = chunk_ids[-1]

            print("🔗 PHASE A BATCH LINKS:", batch_links)

        if phase_a_pairs_processed != total_candidate_pairs:
            raise Exception(
                "Incomplete Phase A candidate processing: "
                f"expected {total_candidate_pairs}, "
                f"processed {phase_a_pairs_processed}"
            )

        phase_a_max = db.execute(
            text(f"""
                select coalesce(max(topic_count), 0)
                from (
                    select tc.chunk_id, count(*) as topic_count
                    from topic_chunks tc
                    join topics t on t.id = tc.topic_id
                    where t.project_id = :project_id
                    {topic_alias_filter}
                    group by tc.chunk_id
                ) chunk_counts
            """),
            scope_params
        ).scalar()

        if phase_a_max > MAX_TOPICS_PER_CHUNK:
            raise Exception(
                "Phase A validation failed: "
                f"max topics per chunk is {phase_a_max}"
            )

        phase_a_stats = get_coverage_stats()
        phase_a_total_links = phase_a_stats[0]
        phase_a_covered_topics = phase_a_stats[1]
        phase_a_covered_chunks = phase_a_stats[2]

        if phase_a_total_links != phase_a_links:
            raise Exception(
                "Phase A link-count validation failed: "
                f"expected {phase_a_links}, found {phase_a_total_links}"
            )

        if owns_session:
            db.commit()
        print("✅ PHASE A COMPLETE" if not owns_session else "✅ PHASE A COMMIT COMPLETE")
        print("🔗 PHASE A LINKS CREATED:", phase_a_links)
        print(
            "📊 PHASE A TOPIC COVERAGE:",
            f"{phase_a_covered_topics}/{topics_count}"
        )
        print(
            "📊 PHASE A CHUNK COVERAGE:",
            f"{phase_a_covered_chunks}/{chunks_count}"
        )
        pipeline_log.end(
            "TOPIC ASSIGNMENT PHASE A",
            batches=phase_a_total_batches,
            pairs_processed=phase_a_pairs_processed,
            matches_created=phase_a_links,
            covered_topics=phase_a_covered_topics,
            covered_chunks=phase_a_covered_chunks,
        )

        rescue_links = 0
        lowest_rescue_score = None

        rescue_savepoint = db.begin_nested()
        try:
            pipeline_log.start("TOPIC ASSIGNMENT RESCUE PHASE")
            orphan_rows = db.execute(
                text(f"""
                    select t.id, t.topic
                    from topics t
                    where t.project_id = :project_id
                    {topic_alias_filter}
                    and not exists (
                        select 1
                        from topic_chunks tc
                        where tc.topic_id = t.id
                    )
                    order by t.id
                """),
                scope_params
            ).fetchall()

            orphan_count = len(orphan_rows)
            print("🛟 ORPHAN TOPICS DETECTED:", orphan_count)

            if orphan_count:
                if chunks_count > MAX_ASSIGNMENT_MATCHES:
                    raise Exception(
                        "Chunk count exceeds the complete-rescue candidate "
                        f"budget ({chunks_count} > {MAX_ASSIGNMENT_MATCHES})"
                    )

                phase_b_batch_size = max(
                    1,
                    min(
                        orphan_count,
                        MAX_ASSIGNMENT_MATCHES // chunks_count
                    )
                )
                phase_b_total_batches = (
                    orphan_count + phase_b_batch_size - 1
                ) // phase_b_batch_size

                print(
                    "📦 PHASE B TOPIC BATCH SIZE:",
                    phase_b_batch_size
                )
                print(
                    "📦 PHASE B EXPECTED BATCHES:",
                    phase_b_total_batches
                )

                phase_b_pairs_processed = 0

                for batch_index in range(phase_b_total_batches):
                    check_deadline()
                    start = batch_index * phase_b_batch_size
                    end = start + phase_b_batch_size
                    orphan_batch = orphan_rows[start:end]
                    orphan_ids = [row[0] for row in orphan_batch]

                    topic_clause, topic_params = build_in_clause(
                        "phase_b_topic",
                        orphan_ids
                    )
                    matches = db.execute(
                        text(f"""
                            select
                                c.id as chunk_id,
                                c.chunk_text,
                                c.section,
                                t.id as topic_id,
                                t.topic,
                                t.source_section,
                                c.embedding <#> t.embedding
                                    as negative_inner_product
                            from topics t
                            join chunks c on c.project_id = t.project_id
                            {chunk_table_join}
                            where t.project_id = :project_id
                            {topic_alias_filter}
                            {chunk_alias_filter}
                            and t.id in ({topic_clause})
                            and c.chunk_role = 'teaching'
                            order by t.id, c.id
                        """),
                        {
                            **scope_params,
                            **topic_params,
                        }
                    ).fetchall()

                    expected_pairs = len(orphan_ids) * chunks_count
                    actual_pairs = len(matches)
                    batch_number = batch_index + 1

                    print(
                        f"📦 PHASE B BATCH: "
                        f"{batch_number}/{phase_b_total_batches}"
                    )
                    print(
                        "📦 PHASE B BATCH TOPICS:",
                        len(orphan_ids)
                    )
                    print(
                        "🔢 PHASE B EXPECTED PAIRS:",
                        expected_pairs
                    )
                    print(
                        "🔢 PHASE B ACTUAL PAIRS:",
                        actual_pairs
                    )

                    if actual_pairs != expected_pairs:
                        raise Exception(
                            "Incomplete Phase B ranking: "
                            f"expected {expected_pairs} pairs, "
                            f"got {actual_pairs}"
                        )

                    best_by_topic = {}
                    for row in matches:
                        final_score = calculate_final_score(row)
                        if final_score is None:
                            continue

                        topic_id = row[3]
                        current_best = best_by_topic.get(topic_id)
                        candidate_key = (
                            final_score,
                            -int(row[0]),
                        )

                        if (
                            current_best is None
                            or candidate_key > current_best["key"]
                        ):
                            best_by_topic[topic_id] = {
                                "key": candidate_key,
                                "topic_id": topic_id,
                                "chunk_id": row[0],
                                "score": final_score,
                            }

                    rescue_assignments = []
                    batch_rescue_scores = []
                    for topic_id in orphan_ids:
                        best = best_by_topic.get(topic_id)
                        if (
                            best
                            and best["score"] >= TOPIC_RESCUE_THRESHOLD
                        ):
                            rescue_assignments.append(
                                {
                                    "topic_id": best["topic_id"],
                                    "chunk_id": best["chunk_id"],
                                }
                            )
                            batch_rescue_scores.append(best["score"])

                    if rescue_assignments:
                        db.execute(
                            text("""
                                insert into topic_chunks
                                (topic_id, chunk_id)
                                values
                                (:topic_id, :chunk_id)
                            """),
                            rescue_assignments
                        )

                    rescue_links += len(rescue_assignments)
                    phase_b_pairs_processed += actual_pairs

                    if batch_rescue_scores:
                        batch_lowest = min(batch_rescue_scores)
                        lowest_rescue_score = (
                            batch_lowest
                            if lowest_rescue_score is None
                            else min(lowest_rescue_score, batch_lowest)
                        )

                    print(
                        "🛟 PHASE B BATCH RESCUES:",
                        len(rescue_assignments)
                    )

                expected_phase_b_pairs = orphan_count * chunks_count
                if phase_b_pairs_processed != expected_phase_b_pairs:
                    raise Exception(
                        "Incomplete Phase B candidate processing: "
                        f"expected {expected_phase_b_pairs}, "
                        f"processed {phase_b_pairs_processed}"
                    )

                rescued_topic_count = db.execute(
                    text(f"""
                        select count(*)
                        from topics t
                        where t.project_id = :project_id
                        {topic_alias_filter}
                        and exists (
                            select 1
                            from topic_chunks tc
                            where tc.topic_id = t.id
                        )
                    """),
                    scope_params
                ).scalar() - phase_a_covered_topics

                if rescued_topic_count != rescue_links:
                    raise Exception(
                        "Phase B rescue-count validation failed: "
                        f"expected {rescue_links}, "
                        f"found {rescued_topic_count}"
                    )

                rescue_savepoint.commit()
                if owns_session:
                    db.commit()
                print("✅ PHASE B RESCUE COMPLETE" if not owns_session else "✅ PHASE B RESCUE COMMIT COMPLETE")
                pipeline_log.end(
                    "TOPIC ASSIGNMENT RESCUE PHASE",
                    orphan_topics=orphan_count,
                    batches=phase_b_total_batches,
                    pairs_processed=phase_b_pairs_processed,
                    matches_created=rescue_links,
                )

            else:
                rescue_savepoint.rollback()
                pipeline_log.end(
                    "TOPIC ASSIGNMENT RESCUE PHASE",
                    orphan_topics=orphan_count,
                    matches_created=0,
                )

        except Exception as rescue_error:
            pipeline_log.fail(rescue_error, "TOPIC ASSIGNMENT RESCUE PHASE")
            if rescue_savepoint.is_active:
                rescue_savepoint.rollback()
            check_deadline()
            rescue_links = 0
            lowest_rescue_score = None
            print("❌ TOPIC RESCUE FAILED:", rescue_error)
            print("✅ PHASE A RESULTS PRESERVED")

        check_deadline()
        final_stats = get_coverage_stats()
        final_links = final_stats[0]
        final_covered_topics = final_stats[1]
        final_covered_chunks = final_stats[2]
        final_max_topics_per_chunk = final_stats[3]
        final_orphans = topics_count - final_covered_topics
        topic_coverage = (
            (final_covered_topics / topics_count) * 100
        )
        chunk_coverage = (
            (final_covered_chunks / chunks_count) * 100
        )

        print("🛟 RESCUE LINKS CREATED:", rescue_links)
        print(
            "🛟 ORPHANS BELOW RESCUE THRESHOLD:",
            final_orphans
        )
        print(
            "🛟 LOWEST RESCUE SCORE USED:",
            (
                round(lowest_rescue_score, 4)
                if lowest_rescue_score is not None
                else "none"
            )
        )
        print("🔗 FINAL TOPIC-CHUNK LINKS:", final_links)
        print(
            "📊 FINAL TOPIC COVERAGE:",
            f"{final_covered_topics}/{topics_count} "
            f"({topic_coverage:.1f}%)"
        )
        print(
            "📊 FINAL CHUNK COVERAGE:",
            f"{final_covered_chunks}/{chunks_count} "
            f"({chunk_coverage:.1f}%)"
        )
        print("🛟 FINAL ORPHAN TOPICS:", final_orphans)
        print(
            "📊 FINAL MAX TOPICS PER CHUNK:",
            final_max_topics_per_chunk
        )
        pipeline_log.total(
            topics_count=topics_count,
            chunks_processed=chunks_count,
            total_candidate_pairs=total_candidate_pairs,
            matches_created=final_links,
            covered_topics=final_covered_topics,
            covered_chunks=final_covered_chunks,
            orphan_topics=final_orphans,
        )

    except Exception as e:

        pipeline_log.fail(e)
        db.rollback()
        print("❌ TOPIC ASSIGNMENT ERROR:", e)
        raise

    finally:
        if owns_session:
            db.close()

def detect_section_title(text: str, current_section="GENERAL"):



    if not text:
        return current_section

    lines = [
        l.strip()
        for l in text.split("\n")
        if l.strip()
    ]

    print()
    print("📑 FIRST LINES")
    for x in lines[:5]:
        print(">", x)
    print()

    strong_candidates = []

    for line in lines[:15]:

        clean = line.strip()

        upper_ratio = (
            sum(1 for c in clean if c.isupper())
            / max(len(clean), 1)
        )

        if (
            upper_ratio > 0.7
            and 2 <= len(clean.split()) <= 8
        ):
            strong_candidates.append(clean.upper())

        anatomical_keywords = [
            "upper limb",
            "lower limb",
            "shoulder",
            "arm",
            "forearm",
            "hand",
            "hip",
            "thigh",
            "leg",
            "foot",
            "pelvis"
        ]

        if any(
            kw in clean.lower()
            for kw in anatomical_keywords
        ):
            strong_candidates.append(clean.upper())

        

        if len(clean) < 5 or len(clean) > 120:
            continue

        

        

        if (
            any(k in clean.lower() for k in anatomical_keywords)
            and upper_ratio > 0.5
        ):

            if upper_ratio > 0.45:
                strong_candidates.append(clean)

    if strong_candidates:

        print("📚 CANDIDATES:", strong_candidates)

        return strong_candidates[0].upper()

    return current_section

@app.post("/projects/{project_id}/ingest_stream")
async def ingest_stream(
    project_id: str,
    data: IngestRequest,
    background_tasks: BackgroundTasks,
    user = Depends(verify_user)
):
    docs = data.documents
    requested_module_id = (data.module_id or "").strip() or None
    requested_module_name = (data.module_name or "").strip()
    organization = _normalize_study_module_organization(
        data.organization_mode,
        data.organization_blueprint,
        data.organization_source_title,
    )

    if not docs:
        raise HTTPException(status_code=400, detail="No documents provided")

    if not requested_module_id and not requested_module_name:
        raise HTTPException(status_code=400, detail="Module name is required")

    # StreamingResponse runs a synchronous iterator in its worker thread pool.
    # Extraction, database work and OpenAI calls must not block other requests.
    @cost.operation("ingestion")
    def generate():
        db = SessionLocal()
        pipeline_log = UploadPipelineLogger(
            "UPLOAD PIPELINE",
            project_id=project_id,
        )
        total_files = len(docs or [])
        total_file_size = 0
        total_pages_processed = 0
        total_ocr_pages = 0
        total_chunks_created = 0
        total_embedding_calls = 0
        total_chunk_chars = 0
        import tempfile
        from document_acquisition import acquire_document
        staged_chunks = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
        staged_documents = []
        previous_module_state = None
        previous_project_status = None
        preparation_started = False
        published = False
        source_document_ids = set()
        uploaded_documents = []
        module_id = requested_module_id
        module_name = requested_module_name

        try:
            pipeline_log.header()
            pipeline_log.start(
                "UPLOAD REQUEST RECEIVED",
                project_id=project_id,
                documents=total_files,
            )
            for doc in docs:
                try:
                    total_file_size += len(base64.b64decode(doc.file_bytes))
                except Exception:
                    pass
            pipeline_log.end(
                "UPLOAD REQUEST RECEIVED",
                total_file_size_bytes=total_file_size,
            )

            pipeline_log.start(
                "DATABASE COMMIT",
                operation="create study module and set topic_status processing",
            )
            _require_owned_project(db, project_id, user["id"])
            _lock_taxonomy_scope(db, project_id, requested_module_id)
            previous_project_status = db.execute(
                text("select topic_status from projects where id = :project_id"),
                {"project_id": project_id},
            ).scalar()
            if requested_module_id:
                existing_module = db.execute(
                    text("""
                        select id, name, order_index, accepted_for_study, status, taxonomy_status
                        from study_modules
                        where id = :module_id
                          and project_id = :project_id
                    """),
                    {
                        "module_id": requested_module_id,
                        "project_id": project_id,
                    }
                ).fetchone()
                if not existing_module:
                    raise HTTPException(status_code=404, detail="Study module not found")
                if bool(existing_module[3]):
                    raise HTTPException(
                        status_code=400,
                        detail="This Study Module is already in Study Mode and cannot receive new files",
                    )

                if len(existing_module) > 5:
                    previous_module_state = (existing_module[4], existing_module[5])
                module_id = str(existing_module[0])
                module_name = existing_module[1] or module_name
                module_order_index = existing_module[2]
                db.execute(
                    text("""
                        update study_modules
                        set status = 'building',
                            taxonomy_status = 'building'
                        where id = :module_id
                          and project_id = :project_id
                    """),
                    {
                        "module_id": module_id,
                        "project_id": project_id,
                    }
                )
            else:
                module_id = str(uuid.uuid4())
                module_order_index = db.execute(
                    text("""
                        select coalesce(max(order_index), 0) + 1
                        from study_modules
                        where project_id = :project_id
                    """),
                    {"project_id": project_id}
                ).scalar()
                db.execute(
                    text("""
                        insert into study_modules (
                            id,
                            project_id,
                            name,
                            order_index,
                            status,
                            taxonomy_status,
                            accepted_for_study
                        )
                        values (
                            :module_id,
                            :project_id,
                            :name,
                            :order_index,
                            'building',
                            'building',
                            false
                        )
                    """),
                    {
                        "module_id": module_id,
                        "project_id": project_id,
                        "name": module_name,
                        "order_index": module_order_index,
                    }
                )
                _update_study_module_organization_metadata(
                    db,
                    module_id,
                    project_id,
                    organization,
                )
            source_document_ids = {str(row[0]) for row in db.execute(text(
                "select id from documents where project_id = :project_id and module_id = :module_id"
            ), {"project_id": project_id, "module_id": module_id}).fetchall()}
            next_document_order_index = db.execute(
                text("""
                    select coalesce(max(module_order_index), 0) + 1
                    from documents
                    where project_id = :project_id
                      and module_id = :module_id
                """),
                {
                    "project_id": project_id,
                    "module_id": module_id,
                }
            ).scalar() or 1
            db.execute(
                text("""
                    update projects
                    set topic_status = 'processing'
                    where id = :project_id
                """),
                {"project_id": project_id}
            )
            db.commit()
            preparation_started = True
            pipeline_log.end("DATABASE COMMIT")

            yield f"Starting upload for module: {module_name}\n"
            
            yield f"UPLOAD_MODULE|{module_id}\n"
            import re

            def clean_text(text):
                if not text:
                    return ""

                text = text.replace("\x00", "")

                # separa parole attaccate tipo "TEAMBefore"
                text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)

                # separa numeri e lettere
                text = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', text)
                text = re.sub(r'(\d)([a-zA-Z])', r'\1 \2', text)

                # aggiunge spazio dopo punto
                text = re.sub(r'\.(\w)', r'. \1', text)

                # normalizza spazi
                text = re.sub(r'\s+', ' ', text)

                return text.strip()
            # ======================
            # SAVE CHUNKS
            # ======================
            require_exercise_role_support(db)
            project_chunk_roles = []
            chapter_columns_available = (
                _table_column_available(db, "documents", "chapter_structure")
                and _table_column_available(db, "chunks", "structural_provenance"))
            db.rollback()
            for document_index, doc in enumerate(docs):
                document_id = str(uuid.uuid4())
                document_text_parts = []
                document_start = _upload_timer()
                document_chunks_created = 0
                document_embedding_calls = 0
                document_ocr_pages = 0
                yield f"Processing document: {doc.title}\n"

                file_bytes = base64.b64decode(doc.file_bytes)
                pipeline_log.start(
                    "DOCUMENT EXTRACTION",
                    filename=doc.title,
                )
                extracted_document, acquisition_report = acquire_document(
                    file_bytes,
                    doc.title,
                )
                sanitize_acquired_text(extracted_document)
                acquisition_report["module_id"] = module_id
                acquisition_report["document_id"] = document_id
                yield "ACQUISITION_REPORT|" + json.dumps(acquisition_report) + "\n"
                if not acquisition_report["accepted"]:
                    raise ValueError("Document acquisition rejected: " + doc.title + ". " + acquisition_report.get("message", "See the acquisition report for affected content."))
                chapter_structure, aligned_provenance = None, []
                if chapter_columns_available:
                    from source_chunk_alignment import metadata_revision
                    import hashlib
                    chapter_structure = {"version": 1, "document_id": document_id,
                        "source_sha256": hashlib.sha256(file_bytes).hexdigest(),
                        "status": "unavailable", "reason": "unsupported_or_unverified_extraction",
                        "nodes": [], "chapters": []}
                    chapter_structure["revision"] = metadata_revision(chapter_structure)
                if chapter_columns_available and extracted_document.file_format == "pdf":
                    try:
                        from pdf_source_alignment import align_digital_pdf, chapter_metadata
                        aligned_pdf = align_digital_pdf(file_bytes, doc.title, document_id,
                            clean=clean_text, chunk=chunk_text, extracted_document=extracted_document)
                        chapter_structure, aligned_provenance = chapter_metadata(aligned_pdf)
                    except Exception as alignment_error:
                        # Alignment is optional: retain all unchanged chunks and use AI.
                        print("CHAPTER ALIGNMENT UNAVAILABLE:", type(alignment_error).__name__)
                document_ocr_pages = acquisition_report.get("ocr_units", 0)
                total_ocr_pages += document_ocr_pages
                source_structure_analysis = analyze_source_structure(
                    extracted_document
                )
                pipeline_log.start(
                    "SOURCE STRUCTURE DETECTION",
                    filename=doc.title,
                )
                print("==================================================")
                print("SOURCE STRUCTURE DETECTION")
                print("==================================================")
                print(f"filename: {doc.title}")
                print(format_source_structure_tree(source_structure_analysis))
                print("==================================================")
                pipeline_log.end(
                    "SOURCE STRUCTURE DETECTION",
                    **{
                        key: value
                        for key, value in source_structure_to_dict(
                            source_structure_analysis
                        ).items()
                        if key != "headings"
                    },
                )

                total_pages = extracted_document.pages_detected or 0
                total_blocks = len(extracted_document.blocks)
                if cost.enabled():
                    cost.metrics(document_index=document_index, document_format=extracted_document.file_format,
                                 source_pages=extracted_document.pages_detected if extracted_document.file_format == "pdf" else None,
                                 extracted_pages=len(extracted_document.blocks) if extracted_document.file_format == "pdf" else None)
                pipeline_log.end(
                    "DOCUMENT EXTRACTION",
                    filename=doc.title,
                    file_format=extracted_document.file_format,
                    file_size_bytes=extracted_document.file_size_bytes,
                    pages_detected=total_pages,
                    blocks_detected=total_blocks,
                )

                yield f"FILE_ANALYSIS|pages={total_pages}|blocks={total_blocks}\n"

                if total_pages and total_pages > MAX_WARNING_PAGES:
                    yield (
                        "LARGE_FILE_WARNING|"
                        f"pages={total_pages}|"
                        "message=Large academic file detected. "
                        "We can process it, but topic generation may take longer. "
                        "For best results, consider splitting very large files by chapter.\n"
                    )

                exercise_filter = ExerciseSectionFilter()
                current_section = (
                    clean_text(doc.title)
                    .upper()
                )
                for block_index, extracted_block in enumerate(extracted_document.blocks):
                    page_start = _upload_timer()
                    page_number = extracted_block.page or extracted_block.source_unit
                    block_number = extracted_block.block_index or (block_index + 1)
                    
                    if page_number is not None:
                        print(f"📄 PROCESSING PAGE {page_number}/{total_pages}")
                        yield f"Page {page_number}\n"
                    else:
                        print(f"📄 PROCESSING DOCUMENT BLOCK {block_number}/{total_blocks}")
                        yield f"Document block {block_number}\n"

                    pdf_extract_start = _upload_timer()
                    raw_page_text = extracted_block.raw_text
                    print(
                        "[DOCUMENT TEXT EXTRACTION]",
                        "page:",
                        page_number,
                        "block:",
                        block_number,
                        "text_chars:",
                        len(raw_page_text or ""),
                        "Elapsed:",
                        f"{_upload_elapsed(pdf_extract_start):.3f} sec",
                    )

                    current_section = (
                        extracted_block.section
                        or detect_section_title(
                            raw_page_text,
                            current_section
                        )
                    )

                    section_title = current_section
                    print(f"📚 DETECTED SECTION: {section_title}")

                    page_text = clean_text(extracted_block.text)

                    if not page_text or not page_text.strip():
                        continue

                    document_text_parts.append(page_text)

                    pipeline_log.start(
                        "CHUNK GENERATION",
                        page=page_number,
                        block=block_number,
                        filename=doc.title,
                        page_text_chars=len(page_text or ""),
                    )
                    classified_chunks, alignment_unchanged = chunk_document_block(
                        extracted_block.text, exercise_filter, clean_text, chunk_text)
                    chunks = [value for value, _ in classified_chunks]
                    chunk_chars = sum(len(c) for c in chunks)
                    total_chunk_chars += chunk_chars
                    total_chunks_created += len(chunks)
                    document_chunks_created += len(chunks)
                    average_chunk_size = (
                        round(chunk_chars / len(chunks), 1)
                        if chunks
                        else 0
                    )
                    pipeline_log.end(
                        "CHUNK GENERATION",
                        page=page_number,
                        block=block_number,
                        chunks_created=len(chunks),
                        average_chunk_size=average_chunk_size,
                    )

                    print(
                        f"📦 SOURCE BLOCK {block_number} -> {len(chunks)} CHUNKS"
                    )

                    yield f"{len(chunks)} chunks created\n"

                    for batch_start, embedding_inputs in embedding_batches(chunks):
                        yield f"Embedding chunks {batch_start + 1}-{batch_start + len(embedding_inputs)}/{len(chunks)}\n"
                        pipeline_log.start(
                            "EMBEDDING GENERATION", filename=doc.title,
                            page=page_number, block=block_number,
                            batch_size=len(embedding_inputs), batch="bounded-chunks",
                        )
                        response = cost.call(
                            client.embeddings.create, cost_feature="ingestion",
                            cost_suboperation="chunk_embedding",
                            model="text-embedding-3-small", input=embedding_inputs,
                        )
                        total_embedding_calls += 1
                        document_embedding_calls += 1
                        vectors = ordered_embeddings(response, len(embedding_inputs))
                        pipeline_log.end("EMBEDDING GENERATION",
                                         embeddings_created=len(embedding_inputs))
                        for offset, (chunk, embedding) in enumerate(zip(embedding_inputs, vectors)):
                            i = batch_start + offset
                            chunk_role = classified_chunks[i][1] or classify_chunk_role(
                                chunk,
                                page_number=page_number,
                                doc_title=doc.title,
                            )
                            project_chunk_roles.append(chunk_role)
                            if chunk_role != 'teaching' or len(chunk) <= 100:
                                code = ('exercise_exclusion' if chunk_role == 'exercise' else
                                        'classification_exclusion' if chunk_role != 'teaching' else 'short_text_activity_limit')
                                limitation = {"reason": code, "unit": page_number}
                                if limitation not in acquisition_report['limitations']:
                                    acquisition_report['limitations'].append(limitation)
                                acquisition_report['status'] = 'completed_with_warnings'

                            embedding_str = "[" + ",".join(map(str, embedding)) + "]"

                            staged_chunks.write(json.dumps({
                                "project_id": project_id, "document_id": document_id,
                                "doc_title": doc.title, "chunk_text": chunk,
                                "embedding": embedding_str, "page": page_number,
                                "topic": None, "section": section_title, "chunk_role": chunk_role,
                                **({"structural_provenance": json.dumps(aligned_provenance[block_index][i])
                                    if alignment_unchanged and block_index < len(aligned_provenance) and i < len(aligned_provenance[block_index])
                                    else None} if chapter_columns_available else {}),
                            }) + "\n")

                    total_pages_processed += 1
                    print(
                        "[PAGE PROCESSING]",
                        "END",
                        "page:",
                        page_number,
                        "block:",
                        block_number,
                        "chunks_created:",
                        len(chunks),
                        "Elapsed:",
                        f"{_upload_elapsed(page_start):.3f} sec",
                    )

                print(
                    "[DOCUMENT PROCESSING]",
                    "END",
                    "filename:",
                    doc.title,
                    "pages:",
                    total_pages,
                    "ocr_pages:",
                    document_ocr_pages,
                    "chunks_created:",
                    document_chunks_created,
                    "embedding_calls:",
                    document_embedding_calls,
                    "Elapsed:",
                        f"{_upload_elapsed(document_start):.3f} sec",
                )
                staged_documents.append({
                    "document_id": document_id, "project_id": project_id,
                    "module_id": module_id, "title": doc.title,
                    "text": "\n\n".join(document_text_parts),
                    **({"chapter_structure": json.dumps(chapter_structure) if chapter_structure else None}
                       if chapter_columns_available else {}),
                })
                yield "ACQUISITION_REPORT|" + json.dumps(acquisition_report) + "\n"
                if cost.enabled():
                    cost.metrics(document_index=document_index, chunks_generated=document_chunks_created)
                uploaded_documents.append({
                    "document_id": document_id,
                    "title": doc.title,
                    "module_id": module_id,
                })
            
            # All extraction, OCR and embeddings have finished. The same short
            # lock used by taxonomy publication and Study Mode closes the race.
            _lock_taxonomy_scope(db, project_id, module_id, require_editable=True)
            current_document_ids = {str(row[0]) for row in db.execute(text(
                "select id from documents where project_id = :project_id and module_id = :module_id"
            ), {"project_id": project_id, "module_id": module_id}).fetchall()}
            if current_document_ids != source_document_ids:
                raise ValueError("Module documents changed during acquisition. Please retry the upload.")
            publication_deadline = time.monotonic() + 120
            db.execute(text("""
                update study_modules set status = 'building', taxonomy_status = 'building'
                where id = :module_id and project_id = :project_id
            """), {"module_id": module_id, "project_id": project_id})
            db.execute(text("update projects set topic_status = 'processing' where id = :project_id"),
                       {"project_id": project_id})
            next_order = db.execute(text("""
                select coalesce(max(module_order_index), 0) + 1 from documents
                where project_id = :project_id and module_id = :module_id
            """), {"project_id": project_id, "module_id": module_id}).scalar() or 1
            for index, staged_document in enumerate(staged_documents):
                if time.monotonic() > publication_deadline:
                    raise TimeoutError("Document publication timed out")
                staged_document = safe_ingestion_row(staged_document, ("chapter_structure",))
                staged_document["module_order_index"] = next_order + index
                db.execute(text("""
                    insert into documents (id, project_id, module_id, module_order_index, title, text, taxonomy_status)
                    values (:document_id, :project_id, :module_id, :module_order_index, :title, :text, 'queued')
                """), staged_document)
                if chapter_columns_available:
                    db.execute(text("update documents set chapter_structure=CAST(:chapter_structure AS jsonb) "
                                    "where id=:document_id and project_id=:project_id"), staged_document)
            staged_chunks.seek(0)
            batch = []
            insert_chunk = text("""
                insert into chunks (project_id, document_id, doc_title, chunk_text,
                                    embedding, page, topic, section, chunk_role)
                values (:project_id, :document_id, :doc_title, :chunk_text,
                        CAST(:embedding AS vector), :page, :topic, :section, :chunk_role)
            """)
            if chapter_columns_available:
                insert_chunk = text("""
                    insert into chunks (project_id, document_id, doc_title, chunk_text,
                                        embedding, page, topic, section, chunk_role, structural_provenance)
                    values (:project_id, :document_id, :doc_title, :chunk_text,
                            CAST(:embedding AS vector), :page, :topic, :section, :chunk_role,
                            CAST(:structural_provenance AS jsonb))
                """)
            for line in staged_chunks:
                if time.monotonic() > publication_deadline:
                    raise TimeoutError("Document publication timed out; no new content was published")
                batch.append(safe_ingestion_row(json.loads(line), ("structural_provenance",)))
                if len(batch) >= 100:
                    db.execute(insert_chunk, batch)
                    batch = []
            if batch:
                db.execute(insert_chunk, batch)
            if time.monotonic() > publication_deadline:
                raise TimeoutError("Document publication timed out")
            db.commit()
            published = True

            log_chunk_role_counts(project_chunk_roles)

            pipeline_log.start(
                "TOPIC GENERATION",
                action="schedule background task",
                chunks_created=total_chunks_created,
            )
            background_tasks.add_task(
                cost.background(process_uploaded_documents_topics_task),
                project_id,
                uploaded_documents,
                module_id,
            )
            print("✅ BACKGROUND TOPICS TASK SCHEDULED:", project_id)
            pipeline_log.end("TOPIC GENERATION")

            pipeline_log.total(
                documents=total_files,
                filenames=", ".join(doc.title for doc in docs),
                total_file_size_bytes=total_file_size,
                pages_processed=total_pages_processed,
                ocr_pages=total_ocr_pages,
                chunks_created=total_chunks_created,
                average_chunk_size=(
                    round(total_chunk_chars / total_chunks_created, 1)
                    if total_chunks_created
                    else 0
                ),
                embeddings_created=total_chunks_created,
                embedding_calls=total_embedding_calls,
            )
            _UPLOAD_DIAGNOSTIC_SUMMARIES[project_id] = {
                "upload": pipeline_log.snapshot(
                    documents=total_files,
                    filenames=", ".join(doc.title for doc in docs),
                    total_file_size_bytes=total_file_size,
                    pages_processed=total_pages_processed,
                    ocr_pages=total_ocr_pages,
                    chunks_created=total_chunks_created,
                    average_chunk_size=(
                        round(total_chunk_chars / total_chunks_created, 1)
                        if total_chunks_created
                        else 0
                    ),
                    embeddings_created=total_chunks_created,
                    embedding_calls=total_embedding_calls,
                )
            }

            yield "Upload complete ✅\n"

        except Exception as e:
            cost.outcome("failed")
            error_message = getattr(e, "detail", None) or str(e)
            pipeline_log.failure_summary(e)
            print("UPLOAD EXCEPTION:", repr(e))
            db.rollback()
            if preparation_started and not published:
                try:
                    _lock_taxonomy_scope(db, project_id, module_id)
                    current_document_ids = {str(row[0]) for row in db.execute(text(
                        "select id from documents where project_id = :project_id and module_id = :module_id"
                    ), {"project_id": project_id, "module_id": module_id}).fetchall()}
                    # A concurrent upload owns its new status; never restore ours
                    # over it. An interrupted 'building' module can still retry.
                    if current_document_ids != source_document_ids:
                        db.rollback()
                    else:
                        # Restore prior readiness; never unlock an approved module.
                        db.execute(text("""
                            update study_modules set status = :status, taxonomy_status = :taxonomy
                            where id = :module_id and project_id = :project_id
                              and accepted_for_study = false and taxonomy_status = 'building'
                        """), {"module_id": module_id, "project_id": project_id,
                               "status": previous_module_state[0] if previous_module_state else 'building',
                               "taxonomy": previous_module_state[1] if previous_module_state else 'failed'})
                        db.execute(text("""update projects set topic_status = case when exists (
                            select 1 from study_modules where project_id = :project_id and taxonomy_status = 'building'
                        ) then 'processing' else :status end where id = :project_id"""),
                                   {"project_id": project_id, "status": previous_project_status or 'error'})
                        db.commit()
                except Exception as status_error:
                    db.rollback()
                    print("Upload status restoration failed:", repr(status_error))
            yield f"UPLOAD_FAILED|message={_stream_safe_message(error_message)}\n"
            yield f"Upload failed: {error_message}\n"
        finally:
            staged_chunks.close()
            db.close()

    return StreamingResponse(
        generate(),
        media_type="text/plain"
    )

def expand_topics_with_db(project_id, topics, db):
    if not topics:
        return []

    expanded = []

    try:
        rows = db.execute(
            text("""
                select topic
                from chunks
                where project_id = :project_id
                and topic is not null
                group by topic
                limit 50
            """),
            {
                "project_id": project_id
            }
        ).fetchall()

        all_topics = [normalize_string(row[0]) for row in rows]

        for t in topics:
            t_norm = normalize_string(t)

            matches = [
                topic for topic in all_topics
                if t_norm.lower().replace("actions", "action") == topic.lower()
            ]

            print(f"🔎 AUTO-MATCH for '{t}' (norm: '{t_norm}'):", matches)

            expanded.extend(matches)
    except Exception as e:
        print("❌ ERROR IN expand_topics_with_db:", e)
        return topics

    if not expanded:
        return topics

    return list(set(expanded))

# ======================
# LEARNING SCOPE
# ======================

def resolve_learning_scope(project_id: str, topic_ids=None, limit: int = 80, balance_topics=False):
    db = SessionLocal()

    try:
        topic_ids = topic_ids or []
        print("🚨 RESOLVE LEARNING SCOPE")
        print("🚨 TOPIC IDS:", topic_ids)
        print("🚨 LEN:", len(topic_ids))

        if topic_ids:
            print("🚨 ENTERING TOPIC BRANCH")
            scope_type = "single_topic" if len(topic_ids) == 1 else "multi_topic"

            rows = db.execute(
                text("""
                    SELECT
                        c.id,
                        c.chunk_text,
                        c.doc_title,
                        c.page,
                        t.topic,
                        t.id as topic_id,
                        c.chunk_role,
                        c.section,
                        t.source_section,
                        c.embedding <#> t.embedding
                            as negative_inner_product
                    FROM topic_chunks tc
                    JOIN chunks c
                        ON c.id = tc.chunk_id
                    JOIN topics t
                        ON t.id = tc.topic_id
                    WHERE t.project_id = :project_id
                    AND tc.topic_id IN :topic_ids
                    AND t.id IS NOT NULL
                    AND (t.module_id IS NULL OR EXISTS (
                        SELECT 1 FROM study_modules sm
                        WHERE sm.id = t.module_id AND sm.project_id = t.project_id
                        AND sm.accepted_for_study = true
                    ))
                    AND c.chunk_text IS NOT NULL
                    AND length(c.chunk_text) > 100
                """).bindparams(bindparam("topic_ids", expanding=True)),
                {
                    "project_id": project_id,
                    "topic_ids": tuple(topic_ids),
                }
            ).fetchall()

        else:
            print("🚨 ENTERING GLOBAL BRANCH")
            scope_type = "global"

            rows = db.execute(
                text("""
                    SELECT
                        c.id,
                        c.chunk_text,
                        c.doc_title,
                        c.page,
                        COALESCE(t.topic, 'General') as topic,
                        t.id as topic_id,
                        c.chunk_role,
                        c.section,
                        t.source_section,
                        c.embedding <#> t.embedding
                            as negative_inner_product
                    FROM chunks c
                    LEFT JOIN topic_chunks tc
                        ON tc.chunk_id = c.id
                    LEFT JOIN topics t
                        ON t.id = tc.topic_id
                    WHERE c.project_id = :project_id
                    AND t.id IS NOT NULL
                    AND (t.module_id IS NULL OR EXISTS (
                        SELECT 1 FROM study_modules sm
                        WHERE sm.id = t.module_id AND sm.project_id = t.project_id
                        AND sm.accepted_for_study = true
                    ))
                    AND c.chunk_text IS NOT NULL
                    AND length(c.chunk_text) > 100
                """),
                {
                    "project_id": project_id,
                }
            ).fetchall()

        eligible_candidates = []
        excluded_chunk_ids = set()
        for r in rows:
            chunk_role = normalize_chunk_role(
                r[6],
                r[1],
                page_number=r[3],
                doc_title=r[2],
            )

            if not is_assignment_eligible_chunk_role(chunk_role):
                excluded_chunk_ids.add(r[0])
                continue

            score = calculate_topic_chunk_score(
                r[1],
                r[7],
                r[4],
                r[8],
                r[9],
            )
            eligible_candidates.append({
                "chunk_id": str(r[0]),
                "chunk_text": r[1],
                "doc_title": r[2],
                "page": r[3],
                "topic": r[4],
                "topic_id": str(r[5]) if r[5] else None,
                "chunk_role": chunk_role,
                "_assignment_score": score,
            })

        print(
            "RETRIEVAL CANDIDATES BEFORE DEDUP:",
            len(eligible_candidates)
        )
        print(
            "ELIGIBLE TEACHING CHUNKS:",
            len({
                candidate["chunk_id"]
                for candidate in eligible_candidates
            })
        )
        print(
            "RETRIEVAL EXCLUDED NON-TEACHING CHUNKS:",
            len(excluded_chunk_ids)
        )
        print("EXCLUDED CHUNKS:", len(excluded_chunk_ids))

        best_by_chunk = {}
        for candidate in eligible_candidates:
            chunk_id = (candidate["chunk_id"], candidate["topic_id"]) if balance_topics else candidate["chunk_id"]
            current = best_by_chunk.get(chunk_id)
            candidate_key = (
                candidate["_assignment_score"]
                if candidate["_assignment_score"] is not None
                else float("-inf"),
                candidate["topic_id"] or "",
            )
            current_key = (
                current["_assignment_score"]
                if (
                    current
                    and current["_assignment_score"] is not None
                )
                else float("-inf"),
                current["topic_id"] or "" if current else "",
            )

            if current is None or candidate_key > current_key:
                best_by_chunk[chunk_id] = candidate

        chunks = list(best_by_chunk.values())
        print(
            "RETRIEVAL CANDIDATES AFTER DEDUP:",
            len(chunks)
        )

        if topic_ids:
            chunks.sort(
                key=lambda candidate: (
                    -(
                        candidate["_assignment_score"]
                        if candidate["_assignment_score"] is not None
                        else float("-inf")
                    ),
                    candidate["chunk_id"],
                )
            )
        else:
            random.shuffle(chunks)

        if balance_topics:
            # Keep source pools per topic: shared chunks must not erase a topic.
            from collections import defaultdict
            grouped = defaultdict(list)
            for chunk in sorted(chunks, key=lambda c: -(c.get('_assignment_score') or 0)):
                if len(grouped[chunk['topic_id']]) < 8:
                    grouped[chunk['topic_id']].append(chunk)
            chunks = [c for group in grouped.values() for c in group]
        else:
            chunks = chunks[:limit]
        for candidate in chunks:
            candidate.pop("_assignment_score", None)

        if topic_ids:
            print("🎯 TOPIC FILTER ACTIVE")

            for candidate in chunks[:20]:
                print()
                print("TOPIC:", candidate["topic"])
                print("PAGE:", candidate["page"])
                print((candidate["chunk_text"] or "")[:250])
                print("-" * 80)

        topic_map = {
            c["chunk_id"]: c["topic"]
            for c in chunks
            if c.get("topic")
        }

        topics = {}

        for c in chunks:
            if c["topic_id"]:
                topics[c["topic_id"]] = {
                    "id": c["topic_id"],
                    "topic": c["topic"]
                }

        return {
            "scope_type": scope_type,
            "topic_ids": topic_ids,
            "topics": list(topics.values()),
            "chunks": chunks,
            "topic_map": topic_map,
            "chunk_count": len(chunks)
        }

    finally:
        db.close()
# ======================
# GENERATE QUIZ
# ======================
LOW_QUALITY_PATTERNS = [
                "what is the primary",
                "what is the main",
                "what role",
                "what function",
                "which of the following",
                "which process is",
                "which pathway is",
            ]

HARD_QUIZ_SPEC = {
    "minimum_supported_propositions": 2,
    "minimum_stem_words": 14,
    "minimum_explanation_words": 16,
    "reasoning_modes": (
        "comparison between closely related concepts",
        "distinction between mechanisms with shared features",
        "identification of a subtle source-supported exception",
        "synthesis of facts from multiple supplied statements",
        (
            "analysis of an implication explicitly established by the "
            "supplied evidence"
        ),
    ),
    "forbidden_question_forms": (
        "simple definitions",
        "identification of one named fact",
        "direct mechanism lookup",
        "keyword matching",
        '"Which statement is true/false?"',
        '"Which mutation/mechanism/process causes X?"',
        "questions answerable from one isolated sentence",
    ),
    "forbidden_added_content": (
        "invented cases",
        "invented actors",
        "invented events",
        "invented processes",
        "invented consequences",
        "unstated premises",
    ),
    "direct_recall_openings": (
        "what is ",
        "what does ",
        "which statement is true",
        "which statement is false",
        "which of the following is true",
        "which of the following is false",
        "which mutation ",
        "which mechanism causes",
        "which mechanism is",
        "which process ",
        "which enzyme ",
        "which molecule ",
        "che cos'è ",
        "che cosa è ",
        "quale affermazione è vera",
        "quale affermazione è falsa",
        "quale affermazione è corretta",
        "quale affermazione non è corretta",
        "quale mutazione ",
        "quale meccanismo causa",
        "quale meccanismo è",
        "quale processo ",
        "quale enzima ",
        "quale molecola ",
    ),
    "relational_markers": (
        "although",
        "both ",
        "by combining",
        "compare",
        "compared to",
        "compared with",
        "comparison",
        "considering",
        "contrast",
        "contrasted",
        "contrasting",
        "distinct",
        "distinction",
        "difference",
        "different",
        "differ ",
        "differ from",
        "differentiate",
        "distinguish",
        "except",
        "exception",
        "given that",
        "however",
        "if both",
        "in contrast",
        "integrate",
        "integrating",
        "integration",
        "relate",
        "relation between",
        "relationship",
        "relationship between",
        "synthesize",
        "synthesizes",
        "synthesized",
        "synthesizing",
        "synthesis",
        "unless",
        "unlike",
        "whereas",
        "while",
        "a differenza",
        "combinando",
        "comparando",
        "confrontando",
        "considerando",
        "contrasto",
        "distinto",
        "distinzione",
        "differire",
        "differisce",
        "differiscono",
        "differenza",
        "distinguere",
        "eccezione",
        "eccetto",
        "entrambi",
        "integrare",
        "integrando",
        "integrazione",
        "mentre",
        "mettendo in relazione",
        "rapporto tra",
        "relazionare",
        "relazione tra",
        "rispetto a",
        "se entrambi",
        "sintetizzare",
        "sintetizza",
        "sintetizzando",
        "sintesi",
        "salvo che",
        "a meno che",
        "tuttavia",
    ),
    "explanation_connectors": (
        "because",
        "since",
        "therefore",
        "thus",
        "consequently",
        "hence",
        "thereby",
        "whereas",
        "while",
        "which means",
        "which explains",
        "as a result",
        "in contrast",
        "unlike",
        "poiché",
        "perché",
        "dato che",
        "dal momento che",
        "quindi",
        "pertanto",
        "dunque",
        "di conseguenza",
        "ne consegue",
        "in tal modo",
        "mentre",
        "ciò significa",
        "ciò spiega",
        "a differenza",
        "invece",
    ),
}


def render_hard_quiz_specification(spec=HARD_QUIZ_SPEC):
    reasoning_modes = "\n".join(
        f"- {mode}"
        for mode in spec["reasoning_modes"]
    )
    forbidden_question_forms = "\n".join(
        f"- {question_form}"
        for question_form in spec["forbidden_question_forms"]
    )
    forbidden_added_content = ", ".join(
        spec["forbidden_added_content"]
    )

    return f"""
HARD COGNITIVE-DIFFICULTY SPECIFICATION:

- Every question must require at least
  {spec["minimum_supported_propositions"]} explicitly supported propositions.
- The stem must contain at least {spec["minimum_stem_words"]} words.
- The explanation must contain at least
  {spec["minimum_explanation_words"]} words.
- The stem must explicitly express comparison, distinction, exception
  handling, synthesis, or another listed relational reasoning mode.
- Comparison and distinction are intermediate reasoning operations, not
  sufficient HARD outcomes by themselves. The student must use them to
  determine an explicitly supported implication, consequence, outcome,
  exception, applicable rule, or conclusion. If the question can be answered
  by independently recalling fact A and fact B, it is not HARD.
- The explanation must explicitly connect the supporting propositions and
  show the reasoning needed to reach the answer.
- Direct-recall openings are invalid unless the stem itself clearly expresses
  one of the allowed relational reasoning modes.
- Use explicit relational wording in the stem and an explicit logical
  connector in the explanation so compliance is unambiguous.

ALLOWED REASONING MODES:
{reasoning_modes}

HARD EXAMPLE:
- Given the supported differences between A and B, which implication follows
  when both are considered together?

FORBIDDEN QUESTION FORMS:
{forbidden_question_forms}

FORBIDDEN ADDED CONTENT:
{forbidden_added_content}.

Difficulty must come from reasoning over retrieved evidence. It must not come
from invented context or external knowledge.
"""


def render_hard_context_specification(spec=HARD_QUIZ_SPEC):
    reasoning_modes = ", ".join(spec["reasoning_modes"])

    return f"""
HARD CONTEXT REQUIREMENT:

Each context must place at least
{spec["minimum_supported_propositions"]} explicitly supported source
propositions into one of these reasoning relationships:
{reasoning_modes}.

Do not return a single definition, isolated mechanism, or standalone fact.
The context may remain conceptual and must not add invented content.
"""


def render_hard_exam_formats(spec=HARD_QUIZ_SPEC):
    minimum_propositions = spec["minimum_supported_propositions"]

    return f"""
- Considering {minimum_propositions} supported principles, which conclusion
  follows only when they are applied together?
- Which distinction between the supported mechanisms explains their different
  outcomes?
- Which source-supported exception changes the otherwise applicable rule?
- Which interpretation synthesizes the supplied propositions?
"""


def evaluate_hard_question_reasoning(
    question,
    spec=HARD_QUIZ_SPEC,
):
    question_text = normalize_string(
        question.get("question", "")
    ).lower()
    explanation_candidates = [
        normalize_string(question.get(field_name) or "").lower()
        for field_name in ("explanation", "explanation_long")
    ]
    stem_relational_reasoning = any(
        marker in question_text
        for marker in spec["relational_markers"]
    )
    direct_recall_opening = any(
        question_text.startswith(pattern)
        for pattern in spec["direct_recall_openings"]
    )
    explanation_evaluations = [
        {
            "text": explanation,
            "word_count": len(explanation.split()),
            "connector_present": any(
                connector in explanation
                for connector in spec["explanation_connectors"]
            ),
        }
        for explanation in explanation_candidates
        if explanation
    ]
    compliant_explanations = [
        evaluation
        for evaluation in explanation_evaluations
        if (
            evaluation["word_count"]
            >= spec["minimum_explanation_words"]
        )
    ]
    best_explanation = max(
        explanation_evaluations,
        key=lambda evaluation: (
            evaluation["word_count"],
            evaluation["connector_present"],
        ),
        default={
            "text": "",
            "word_count": 0,
            "connector_present": False,
        },
    )
    rejection_reasons = []

    if direct_recall_opening and not stem_relational_reasoning:
        rejection_reasons.append("direct_recall_opening")

    if (
        len(question_text.split())
        < spec["minimum_stem_words"]
    ):
        rejection_reasons.append("stem_too_short_for_hard_reasoning")

    if not compliant_explanations:
        rejection_reasons.append(
            "explanation_does_not_show_two_step_reasoning"
        )

    return {
        "valid": not rejection_reasons,
        "reasons": rejection_reasons,
        "relational_reasoning": stem_relational_reasoning,
        "explanation_word_count": best_explanation["word_count"],
        "explanation_connector_present": any(
            evaluation["connector_present"]
            for evaluation in explanation_evaluations
        ),
        "source_chunk_count": len(
            set(question.get("source_chunk_ids") or [])
        ),
    }


def build_hard_generation_metrics(
    requested_questions,
    generated_questions,
    rejected_questions,
    rejection_reasons,
):
    rejected_questions = min(
        max(rejected_questions, 0),
        generated_questions,
    )
    accepted_questions = max(
        generated_questions - rejected_questions,
        0,
    )
    rejection_reasons_breakdown = {}

    for reason in rejection_reasons:
        rejection_reasons_breakdown[reason] = (
            rejection_reasons_breakdown.get(reason, 0) + 1
        )

    acceptance_rate = (
        round(
            accepted_questions / generated_questions,
            4,
        )
        if generated_questions
        else 0.0
    )

    return {
        "requested_questions": requested_questions,
        "generated_questions": generated_questions,
        "accepted_questions": accepted_questions,
        "rejected_questions": rejected_questions,
        "acceptance_rate": acceptance_rate,
        "rejection_reasons_breakdown": dict(
            sorted(rejection_reasons_breakdown.items())
        ),
    }


def resolve_quiz_question_topic(
    question,
    chunk_topic_map,
    canonical_project_topics,
):
    source_chunk_ids = question.get("source_chunk_ids") or []
    if not isinstance(source_chunk_ids, list):
        source_chunk_ids = [source_chunk_ids]

    resolved_topics = []
    seen_chunk_ids = set()
    normalized_source_chunk_ids = []

    for source_chunk_id in source_chunk_ids:
        normalized_chunk_id = str(source_chunk_id).strip()
        if (
            not normalized_chunk_id
            or normalized_chunk_id in seen_chunk_ids
        ):
            continue

        seen_chunk_ids.add(normalized_chunk_id)
        normalized_source_chunk_ids.append(normalized_chunk_id)
        resolved_topic = chunk_topic_map.get(normalized_chunk_id)
        if resolved_topic:
            resolved_topics.append(resolved_topic)

    resolution = "unattributed"
    resolved_topic = None

    if resolved_topics:
        topic_counts = {}
        for topic in resolved_topics:
            topic_counts[topic] = topic_counts.get(topic, 0) + 1

        if len(topic_counts) == 1:
            resolved_topic = resolved_topics[0]
            resolution = "source_same_topic"
        else:
            majority_topic = next(
                (
                    topic
                    for topic, count in topic_counts.items()
                    if count > len(resolved_topics) / 2
                ),
                None,
            )

            if majority_topic:
                resolved_topic = majority_topic
                resolution = "source_majority_topic"
            else:
                resolved_topic = resolved_topics[0]
                resolution = "source_first_topic_tiebreak"
    else:
        model_topic = question.get("topic")
        if isinstance(model_topic, str):
            model_topic = model_topic.strip()
            if model_topic in canonical_project_topics:
                resolved_topic = model_topic
                resolution = "canonical_model_fallback"

    return {
        "topic": resolved_topic,
        "resolution": resolution,
        "source_chunk_ids": normalized_source_chunk_ids,
        "resolved_source_topics": resolved_topics,
    }


def build_hard_question_diagnostic_sample(
    question,
    outcome,
    question_type,
    rejection_reasons=None,
    topic_category_by_name=None,
):
    topic = question.get("topic")
    topic_text = str(topic).strip() if topic else None
    category = question.get("category")

    if not category and topic_text and topic_category_by_name:
        category = topic_category_by_name.get(
            normalize_string(topic_text).lower()
        )

    return {
        "outcome": outcome,
        "question_stem": str(
            question.get("question") or ""
        ).strip(),
        "rejection_reasons": list(rejection_reasons or []),
        "question_type": question_type,
        "topic": topic_text,
        "category": str(category).strip() if category else None,
    }


def persist_hard_generation_diagnostics(metrics, samples):
    diagnostics_db = SessionLocal()

    try:
        run_id = diagnostics_db.execute(
            text("""
                insert into hard_quiz_generation_runs (
                    project_id,
                    project_name,
                    quiz_id,
                    difficulty,
                    question_style,
                    requested_questions,
                    generated_questions,
                    accepted_questions,
                    rejected_questions,
                    acceptance_rate,
                    rejection_reasons_breakdown
                )
                values (
                    :project_id,
                    :project_name,
                    :quiz_id,
                    :difficulty,
                    :question_style,
                    :requested_questions,
                    :generated_questions,
                    :accepted_questions,
                    :rejected_questions,
                    :acceptance_rate,
                    CAST(:rejection_reasons_breakdown AS jsonb)
                )
                returning id
            """),
            {
                **metrics,
                "rejection_reasons_breakdown": json.dumps(
                    metrics["rejection_reasons_breakdown"]
                ),
            },
        ).scalar()

        if samples:
            diagnostics_db.execute(
                text("""
                    insert into hard_quiz_generation_samples (
                        run_id,
                        outcome,
                        question_stem,
                        rejection_reasons,
                        question_type,
                        topic,
                        category
                    )
                    values (
                        :run_id,
                        :outcome,
                        :question_stem,
                        CAST(:rejection_reasons AS jsonb),
                        :question_type,
                        :topic,
                        :category
                    )
                """),
                [
                    {
                        **sample,
                        "run_id": run_id,
                        "rejection_reasons": json.dumps(
                            sample["rejection_reasons"]
                        ),
                    }
                    for sample in samples
                ],
            )

        diagnostics_db.commit()
        print("HARD GENERATION DIAGNOSTICS STORED:", run_id)
        return str(run_id)

    except Exception as diagnostic_error:
        diagnostics_db.rollback()
        print(
            "HARD GENERATION DIAGNOSTICS STORAGE FAILED:",
            repr(diagnostic_error),
        )
        return None

    finally:
        diagnostics_db.close()


def validate_quiz_requested_count(requested_count, questions):
    accepted_count = len(questions)

    if accepted_count != requested_count:
        raise ValueError(
            "Quiz assembly incomplete: "
            f"requested {requested_count}, accepted {accepted_count}"
        )


@app.post("/projects/{project_id}/generate_quiz")
@cost.operation("quiz")
async def generate_quiz(
    

    
    project_id: str,
    req: QuizRequest,
    user = Depends(verify_user)
):
    if cost.enabled():
        cost.metrics(requested_count=req.num_questions, difficulty=req.difficulty, style=req.question_style)
    quiz_start = time.time()
    quiz_checkpoint = time.monotonic()
    quiz_monotonic_start = quiz_checkpoint

    def log_quiz_phase(phase):
        nonlocal quiz_checkpoint
        now = time.monotonic()
        print("QUIZ_PHASE_TIMING", json.dumps({
            "project_id": project_id, "phase": phase,
            "seconds": round(now - quiz_checkpoint, 3),
            "elapsed_seconds": round(now - quiz_monotonic_start, 3),
            "requested_questions": req.num_questions,
        }))
        quiz_checkpoint = now

    print("🚀 QUIZ START")
    # 🔥 PRINT 1 — INIZIO FUNZIONE
    print("🔥 ENTER generate_quiz")
    print("🔥 FULL REQUEST:", req.dict())
    print("🎨 QUESTION STYLE:", req.question_style)

    user_id = user["id"]
    db = SessionLocal()

    existing_questions = db.execute(
        text("""
            select question
            from quiz_questions q
            join quizzes z on q.quiz_id = z.id
            where z.project_id = :project_id
        """),
        {"project_id": project_id}
    ).fetchall()

    existing_texts = set(q[0].strip().lower() for q in existing_questions)

    project = db.execute(
        text("""
            select id, name from projects
            where id = :project_id
            and user_id = :user_id
        """),
        {
            "project_id": project_id,
            "user_id": user_id
        }
    ).fetchone()

    if not project:
        db.close()
        raise HTTPException(status_code=403, detail="Access denied")

    project_name = project[1]
    quiz_id = str(uuid.uuid4())

    # ======================
    # RETRIEVAL (UNA SOLA VOLTA)
    # ======================

    print(f"DEBUG: Avvio generazione quiz per progetto {project_id}")

    # 🔥 NUOVO SISTEMA
    topic_ids = req.topic_ids or []

    # 🔥 LEGACY
    legacy_topics = req.topics or []

    if not topic_ids and legacy_topics:

        topic_rows = db.execute(
            text("""
                select id
                from topics
                where project_id = :project_id
                and topic in :topics
            """).bindparams(bindparam("topics", expanding=True)),
            {
                "project_id": project_id,
                "topics": tuple(legacy_topics)
            }
        ).fetchall()

        topic_ids = [
            str(r[0])
            for r in topic_rows
        ]

        print(
            "🔄 CONVERTED LEGACY TOPICS TO IDS:",
            topic_ids
        )
    print("🚨 FINAL TOPIC IDS USED:", topic_ids)

    scope = resolve_learning_scope(
        project_id,
        topic_ids,
        limit=80, balance_topics=True
    )
    # Plan only from eligible sources within the requested selection.
    unavailable_topics = set(map(str, topic_ids)) - {str(t['id']) for t in scope['topics']}
    if unavailable_topics:
        print("GENERATION_SKIPPED_TOPICS", json.dumps({"project_id": str(project_id),
            "activity": "quiz", "topic_ids": sorted(unavailable_topics)}))
    if not scope['topics']:
        db.close()
        raise HTTPException(status_code=422, detail="Not enough usable study material in the selected categories. Select more categories or request fewer questions.")

    print("🧠 LEARNING SCOPE:", scope["scope_type"])
    print("📦 SCOPE CHUNKS:", scope["chunk_count"])
    print("🎯 SCOPE TOPICS:", scope["topics"][:3])

    print("📥 TOPIC IDS:", topic_ids)
    print("📥 LEGACY TOPICS:", legacy_topics)
    print("🔥 QUIZ REQUEST RECEIVED")
    print("topic_ids:", topic_ids)
    print("legacy_topics:", legacy_topics)
    print("num_questions:", req.num_questions)
    
    # 1. RETRIEVAL POTENZIATO (120 chunk)
    query_text = " ".join(req.topics) if req.topics else "General overview of the provided documents"
    emb_res = cost.call(client.embeddings.create, cost_feature="quiz", cost_suboperation="retrieval", model="text-embedding-3-small", input=query_text)
    query_embedding = emb_res.data[0].embedding

    rows = []

    rows = []

    # =====================================
    # NEW LEARNING GRAPH RETRIEVAL
    # =====================================

    # Reuse the validated per-topic source pools above.

    print("🧠 LEARNING SCOPE:", scope["scope_type"])

    retrieved_chunks = scope["chunks"]

    print("📦 RETRIEVED CHUNKS:", len(retrieved_chunks))
    from collections import Counter

    topic_counter = Counter(
        str(c.get("topic", "General"))
        for c in retrieved_chunks
    )

    print("📊 RETRIEVED TOPIC DISTRIBUTION:")
    print(topic_counter.most_common(20))
    for c in retrieved_chunks[:5]:

        print("📄 QUIZ CHUNK SAMPLE")
        print("TOPIC:", c["topic"])

        print(
            c["chunk_text"][:500]
        )

        print("=" * 80)

    topic_map = scope["topic_map"]


    for c in retrieved_chunks[:5]:
        print(
            f"📄 CHUNK DA TOPIC: {c['topic']} | TESTO: {c['chunk_text'][:100]}..."
        )

    chunk_topic_map = {
        c["chunk_id"]: " ".join(str(c["topic"]).split())
        for c in retrieved_chunks
        if c["topic"]
    }
    chunk_source_map = {
        str(c["chunk_id"]): {
            "source_document": c.get("doc_title"),
            "source_page": c.get("page"),
        }
        for c in retrieved_chunks
        if c.get("chunk_id")
    }

    def _missing_quiz_source_value(value):
        normalized = str(value or "").strip().lower()
        return (
            not normalized
            or normalized in {
                "exact file name",
                "file name",
                "source document",
                "page number",
                "source page",
                "...",
            }
        )

    def repair_quiz_question_source(question):
        if not _missing_quiz_source_value(question.get("source_document")):
            return

        source_chunk_ids = question.get("source_chunk_ids") or []
        if not isinstance(source_chunk_ids, list):
            source_chunk_ids = [source_chunk_ids]

        for source_chunk_id in source_chunk_ids:
            source = chunk_source_map.get(str(source_chunk_id).strip())
            if not source:
                continue

            if (
                _missing_quiz_source_value(question.get("source_document"))
                and source.get("source_document")
            ):
                question["source_document"] = source["source_document"]

            if (
                _missing_quiz_source_value(question.get("source_page"))
                and source.get("source_page") is not None
            ):
                question["source_page"] = source["source_page"]

            if not _missing_quiz_source_value(question.get("source_document")):
                print(
                    "✅ QUIZ SOURCE REPAIRED FROM CHUNK:",
                    source_chunk_id,
                    question.get("source_document"),
                    question.get("source_page"),
                )
                return

        if _missing_quiz_source_value(question.get("source_document")):
            print(
                "⚠️ QUIZ SOURCE STILL MISSING:",
                question.get("question", "")[:120],
                question.get("source_chunk_ids") or [],
            )

    print("🧠 CHUNK TOPIC MAP SAMPLE:")
    print(list(chunk_topic_map.items())[:5])

    if req.topics:
        active_topics = [normalize_string(t) for t in req.topics]
    else:
        active_topics = list(set(
            normalize_string(c["topic"])
            for c in retrieved_chunks
            if c["topic"]
        )) or ["General"]

    # 4. Fallback se non ci sono topic
    if not active_topics:
        active_topics = ["General"]

    print("🎯 ACTIVE TOPICS (CLEANED):", active_topics)

    topic_category_rows = db.execute(
        text("""
            select topic, category
            from topics
            where project_id = :project_id
        """),
        {"project_id": project_id},
    ).fetchall()
    topic_category_by_name = {
        normalize_string(row[0]).lower(): row[1]
        for row in topic_category_rows
        if row[0]
    }
    

    if not retrieved_chunks:
        db.close()
        cost.outcome("failed")
        return {"quiz": []}

        

    def fails_basic_reasoning_check(question_text):

        normalized = (
            question_text
            .strip()
            .lower()
        )
        print("🔍 CHECKING:", normalized)
        print("🚨 ENTER LOOP")
        for pattern in LOW_QUALITY_PATTERNS:
            # This neutral multiple-choice opening says nothing about cognitive depth.
            if pattern == "which of the following":
                continue

            if normalized.startswith(pattern):

                print("🚫 MATCHED:", pattern)

                return True
            
            # NEW RULE 😄
            if "?" in normalized:

                first_part = normalized.split("?")[0]

                if len(first_part.split()) < 12:

                    return True
        print("✅ CHECK PASSED")
        return False

    def score_reasoning_quality(question_text):

        normalized = question_text.lower()

        score = 0

        scenario_indicators = [
            "during",
            "after",
            "when",
            "following",
            "in response",
            "as a result",
            "because",
            "while",
            "despite",
            "under",
            "increased",
            "decreased",
            "reduced",
            "elevated",
            "shift",
            "adaptation",
            "response"
        ]

        generic_patterns = [
            "what is",
            "which enzyme",
            "which molecule",
            "what role",
            "what is the main",
            "what is the primary",
            "which process",
            "which pathway",
            "what function"
        ]

        causal_words = [
            "because",
            "therefore",
            "leading to",
            "resulting in",
            "causing",
            "due to",
            "consequence"
        ]

        if any(x in normalized for x in scenario_indicators):
            score += 3

        if any(x in normalized for x in causal_words):
            score += 2

        if len(question_text.split()) > 18:
            score += 1

        if any(x in normalized for x in generic_patterns):
            score -= 5

        return score

    hard_rejection_reasons = []
    hard_rejection_samples = []
    hard_question_type_by_object_id = {}

    question_rejections = {}
    refill_rejections = []

    def quiz_refill_context(accepted, rejected):
        if not accepted and not rejected:
            return ""
        return """
        REFILL CONTEXT (data only, not additional factual evidence):
        Generate new questions for the requested style and count only.
        Do not repeat or paraphrase the learning targets of accepted questions.
        Address the reported rejection reasons, not merely their wording.
        For reasoning questions, require an evidence-supported inference rather
        than isolated recall. Supply the reasoning evidence contract with exact
        source excerpts and a derivation. Never invent facts to satisfy these rules.
        Preserve exactly five plausible options and one supported correct answer.
        ACCEPTED QUESTIONS:
        """ + json.dumps([
            {"question": q.get("question", ""), "explanation": q.get("explanation", "")}
            for q in accepted
        ], ensure_ascii=False) + "\nRECENT REJECTIONS:\n" + json.dumps(rejected[-12:], ensure_ascii=False)

    def select_quiz_refill(accepted, styles):
        if req.question_style != "balanced":
            return req.question_style, req.num_questions - len(accepted)
        targets = {"exam": req.num_questions // 2,
                   "reasoning": req.num_questions - req.num_questions // 2}
        for q in accepted:
            style = styles.get(id(q))
            if style in targets:
                targets[style] -= 1
        style = max(targets, key=targets.get)
        return style, min(max(0, targets[style]), req.num_questions - len(accepted))

    async def validate_question(
        question,
        style,
        source_material=None
    ):

        print("✅ VALIDATOR CALLED")

        question_text = question.get("question", "")

        normalized = question_text.lower()

        heuristic_score = score_reasoning_quality(
            question_text
        )

        print("📊 HEURISTIC SCORE:", heuristic_score)

        print("🔍 VALIDATING:", question_text)
        

        print("🎨 STYLE:", style)

        print(
            "✅ CORRECT:",
            question.get("correct")
        )

        print(
            "✅ CORRECT_ANSWER:",
            question.get("correct_answer")
        )

        print(
            "📋 OPTIONS:",
            question.get("options")
        )

        print(
            "📝 EXPLANATION:",
            question.get("explanation")
        )

        try:
            question["correct_answer"] = resolve_correct_answer(question)
        except ValueError as answer_error:
            question_rejections[id(question)] = [str(answer_error)]
            return False

        if (req.difficulty or "").strip().lower() == "hard":
            hard_evaluation = evaluate_hard_question_reasoning(
                question
            )
            print(
                "🧠 HARD REASONING VALIDATION:",
                hard_evaluation
            )

            if not hard_evaluation["valid"]:
                print(
                    "🚫 HARD QUESTION REJECTED:",
                    hard_evaluation["reasons"]
                )
                hard_rejection_reasons.extend(
                    hard_evaluation["reasons"]
                )
                hard_rejection_samples.append(
                    build_hard_question_diagnostic_sample(
                        question=question,
                        outcome="rejected",
                        question_type=style,
                        rejection_reasons=hard_evaluation["reasons"],
                        topic_category_by_name=(
                            topic_category_by_name
                        ),
                    )
                )
                question_rejections[id(question)] = hard_evaluation["reasons"]
                return False

        if style != "exam":
            assessment = evaluate_reasoning_evidence(question, source_material or [])
            if not assessment["valid"]:
                question_rejections[id(question)] = assessment["reasons"]
                if (req.difficulty or "").strip().lower() == "hard":
                    hard_rejection_reasons.extend(assessment["reasons"])
                    hard_rejection_samples.append(build_hard_question_diagnostic_sample(
                        question=question, outcome="rejected", question_type=style,
                        rejection_reasons=assessment["reasons"],
                        topic_category_by_name=topic_category_by_name))
                return False
        print("✅ QUESTION ACCEPTED")
        return True

    def rewrite_question_opening(question_text):

        replacements = [
            ("What is the role of", "During a system response,"),
            ("What is the primary role of", "In the context of a changing system,"),
            ("What is the main role of", "During a regulatory process,"),
            ("What is the function of", "Within an adaptive process,"),
            ("What is the primary function of", "Within a dynamic system,"),
            ("What is the significance of", "In a situation where"),
            ("What is the primary consequence of", "A prolonged alteration results in"),
            ("What is the main consequence of", "A system disruption leads to"),
            ("What happens to", "During a changing condition,"),
            ("What occurs", "During this transition,"),

            ("What is", "In this situation,"),
            ("Which of the following", "Among the following scenarios,"),
            ("Which process", "During a changing situation,"),
            ("Which pathway", "Within this sequence of events,"),
            ("Which mechanism", "The explanation that BEST fits this situation"),
            ("Which component", "An important element in this context"),
            ("Which factor", "A key factor in this situation"),
            ("Which condition", "Under these circumstances"),
            ("Which statement", "The most accurate interpretation"),
            ("Which enzyme", "A required element in this process"),
            ("Which molecule", "An important component in this situation"),
            ("Which amino acid", "In this context,"),
            ("Which metabolic process", "During this system change,"),
        ]

        for old, new in replacements:

            if question_text.startswith(old):

                question_text = question_text.replace(old, new, 1)

                break

        return question_text

    def scenario_source_material(scenario, available):
        if not isinstance(scenario, dict):
            return []
        ids = scenario.get("source_chunk_ids")
        if not isinstance(ids, list) or not ids:
            return []
        by_id = {str(c["chunk_id"]): c for c in available}
        selected = []
        seen = set()
        for chunk_id in ids:
            if isinstance(chunk_id, bool) or not isinstance(chunk_id, (str, int)):
                return []
            key = str(chunk_id).strip()
            if key not in by_id:
                return []
            if key not in seen:
                selected.append(by_id[key])
                seen.add(key)
        return selected

    async def generate_reasoning_chain(
        scenario_text,
        reasoning_material,
        client
    ):

        reasoning_prompt = f"""
    Analyze the following proposed learning scenario against the retrieved
    evidence.

    SCENARIO:
    {scenario_text}

    The RETRIEVED MATERIAL is the authoritative factual source.
    The scenario is only a proposed restatement of that material.

    Use ONLY facts explicitly stated in the retrieved material.
    Do not use general knowledge to complete, enrich, or repair the scenario.
    If the scenario contains an actor, institution, object, event,
    relationship, process, condition, or consequence that is not supported
    by the retrieved material, exclude that detail from the reasoning
    blueprint.

    Extract an EVIDENCE-GROUNDED REASONING BLUEPRINT.

    

    Focus on:
    - what is explicitly established by the retrieved material
    - what comparison, distinction, or inference the material supports
    - what mechanism or rule the material explicitly describes
    - what incorrect interpretation a weak student might make
    - what consequence is explicitly supported by the material

    Focus on:
    - the condition
    - the supported mechanism or rule
    - the supported consequence
    - the key reasoning target

    A valid inference may connect multiple retrieved statements, but every
    premise and the resulting relationship must be present in the material.

    If the material is primarily definitional or conceptual, use comparison,
    classification, distinction, exception handling, or synthesis. Do not
    invent a fictional event to make it scenario-based.

    Preserve the source's distinctions between entities and their components.
    Shared properties or analogous structures do NOT imply identical components,
    mechanisms, or consequences. Do not transfer a property from one entity to
    another unless the supplied text explicitly supports that relationship.
    The required inference must apply or connect supported premises, not merely
    repeat a definition or label a recalled fact as an inference.
    If the evidence does not support such a task, return an empty JSON object.

    DO NOT generate a question yet.

    Return STRICT JSON:

    {{
        "observable_change": "supported evidence or condition",
        "hidden_cause": "supported rule, mechanism, or relationship",
        "required_inference": "...",
        "common_wrong_interpretation": "...",
        "downstream_effect": "explicitly supported consequence or empty string"
    }}

    SUPPORTING MATERIAL:
    {json.dumps(reasoning_material, indent=2)}
    """

        try:
            reasoning_start = time.time()
            response = await asyncio.to_thread(
                cost.bind_call(client.chat.completions.create, cost_feature="quiz", cost_suboperation="reasoning_chain"),
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": reasoning_prompt
                    }
                ],
                temperature=0.3
            )
            
            content = (
                response
                .choices[0]
                .message.content
                .replace("```json", "")
                .replace("```", "")
                .strip()
            )
            print(
                f"🧠 REASONING TIME: {time.time() - reasoning_start:.1f}s"
            )

            data = json.loads(content)

            if not isinstance(data, dict) or any(
                not isinstance(data.get(key), str) or not data[key].strip()
                or data[key].strip() == "..."
                for key in ("observable_change", "hidden_cause", "required_inference")
            ):
                return None
            print("🧠 REASONING CHAIN:", data)
            return data

        except Exception as e:

            cost.outcome("fallback")
            print("❌ REASONING CHAIN ERROR:", e)

            return None

    async def generate_scenarios(n, refill_context="", source_chunks=None):
        import random

        scenario_chunks = random.sample(
            source_chunks if source_chunks is not None else retrieved_chunks,
            min(30, len(source_chunks if source_chunks is not None else retrieved_chunks))
        )
        hard_context_instruction = ""

        if (req.difficulty or "").strip().lower() == "hard":
            hard_context_instruction = (
                render_hard_context_specification()
            )

        print(
            "🎲 SCENARIO CHUNKS:",
            len(scenario_chunks)
        )

        scenario_prompt = f"""
        The provided material is the authoritative factual source.

        Create {n} evidence-grounded learning contexts.

        Every factual element in each context MUST be explicitly supported
        by one or more provided chunks.

        You may use only:

        - concepts stated in the material
        - entities stated in the material
        - objects stated in the material
        - events or processes stated in the material
        - relationships stated in the material
        - consequences stated in the material

        Do NOT introduce a new actor, institution, object, event, process,
        condition, relationship, consequence, proper name, location,
        motivation, measurement, or causal link.

        Do NOT make assumptions from general knowledge, even when they seem
        plausible in the academic domain.

        Preserve the source's level of specificity. Do not turn a general
        rule or definition into a detailed fictional case.

        If the source explicitly describes a concrete situation, you may
        restate that situation without adding details.

        If the source is primarily definitional or conceptual, create a
        conceptual context based on:

        - comparison
        - distinction
        - classification
        - an explicitly stated exception
        - synthesis of two or more provided statements

        In that case, do not create a fictional narrative.

        Difficulty must come from reasoning over the supplied evidence, not
        from adding facts.

        {hard_context_instruction}

        Before returning each context, verify that every noun, event,
        relationship, and consequence can be traced to the provided chunks.
        If it cannot, remove it.

        LANGUAGE REQUIREMENT:

            Generate ALL content exclusively in {req.language}.

            This includes:
            - question text
            - answer options
            - explanations
            - feedback

            Do NOT use any other language.
            Do NOT mix languages.

        Return STRICT JSON:

        {{
        "scenarios": [
            {{
            "scenario": "...",
            "source_chunk_ids": ["..."],
            "evidence_facts": ["..."]
            }}
        ]
        }}

        MATERIAL:
        {json.dumps(scenario_chunks, indent=2)}
        
        """

        try:
            scenario_prompt += refill_context
            scenario_start = time.time()
            response = await asyncio.to_thread(
                cost.bind_call(client.chat.completions.create, cost_feature="quiz", cost_suboperation="scenarios"),
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": scenario_prompt
                    }
                ],
                temperature=0.7
            )

            content = response.choices[0].message.content.strip()
            print(
                f"🎲 SCENARIO TIME: {time.time() - scenario_start:.1f}s"
            )
            content = (
                content
                .replace("```json", "")
                .replace("```", "")
                .strip()
            )

            data = json.loads(content)

            scenarios = data.get("scenarios", [])
            if not isinstance(scenarios, list):
                return []
            valid_scenarios = []
            for scenario in scenarios:
                if scenario_source_material(scenario, scenario_chunks):
                    valid_scenarios.append(scenario)
                else:
                    refill_rejections.append({"style": "reasoning", "codes": ["invalid_scenario_sources"]})
                    print("QUIZ_GROUNDING_REJECTION", json.dumps({"project_id": project_id, "code": "invalid_scenario_sources"}))
            return valid_scenarios
            print(
                f"⏱ TOTAL QUIZ TIME: {time.time() - quiz_start:.1f}s"
            )
        except Exception as e:

            cost.outcome("fallback")
            print("⚠️ SCENARIO GENERATION ERROR:", e)
            

            return []

    async def generate_missing_explanation(question):
        """Generate only a missing explanation for an already accepted question."""

        def resolve_correct_answer_text():
            answer_key = (
                question.get("correct_answer")
                if question.get("correct_answer") is not None
                else question.get("correct", question.get("answer"))
            )
            options = question.get("options") or []

            try:
                if isinstance(answer_key, int):
                    return options[answer_key]

                if isinstance(answer_key, str):
                    answer_key = answer_key.strip()

                    if answer_key.isdigit():
                        return options[int(answer_key)]

                    if len(answer_key) == 1 and answer_key.upper() in "ABCDE":
                        return options[ord(answer_key.upper()) - ord("A")]

                    return answer_key
            except Exception:
                return str(answer_key or "")

            return str(answer_key or "")

        source_chunk_ids = {
            str(chunk_id)
            for chunk_id in question.get("source_chunk_ids", [])
        }
        explanation_chunks = [
            chunk
            for chunk in retrieved_chunks
            if str(chunk.get("chunk_id")) in source_chunk_ids
        ] or retrieved_chunks[:10]

        explanation_prompt = f"""
        Generate ONLY the missing explanation for an existing multiple-choice
        quiz question.

        Do NOT rewrite the question.
        Do NOT rewrite answer options.
        Do NOT change the correct answer.
        Do NOT add unsupported facts.

        Use the supporting material as the authoritative source.

        LANGUAGE REQUIREMENT:
        Write the explanation exclusively in {req.language}.

        Return STRICT JSON:

        {{
            "explanation": "..."
        }}

        QUESTION:
        {question.get("question", "")}

        OPTIONS:
        {json.dumps(question.get("options", []), ensure_ascii=False)}

        CORRECT ANSWER:
        {resolve_correct_answer_text()}

        SUPPORTING MATERIAL:
        {json.dumps(explanation_chunks, ensure_ascii=False, indent=2)}
        """

        for attempt in range(2):
            try:
                response = await asyncio.to_thread(
                    cost.bind_call(client.chat.completions.create, cost_feature="quiz", cost_suboperation="explanation_repair", cost_attempt=attempt + 1, cost_phase="repair"),
                    model="gpt-4o-mini",
                    messages=[
                        {
                            "role": "user",
                            "content": explanation_prompt,
                        }
                    ],
                    temperature=0.2,
                )

                content = (
                    response
                    .choices[0]
                    .message.content
                    .replace("```json", "")
                    .replace("```", "")
                    .strip()
                )

                data = json.loads(content)
                explanation = str(data.get("explanation", "")).strip()

                if explanation:
                    print(
                        "✅ GENERATED MISSING EXPLANATION "
                        f"ON ATTEMPT {attempt + 1}"
                    )
                    return explanation

            except Exception as explanation_error:
                print(
                    "⚠️ MISSING EXPLANATION GENERATION FAILED "
                    f"ATTEMPT {attempt + 1}:",
                    repr(explanation_error),
                )

        return ""

    generation_diagnostics = {
        "requested_question_count": req.num_questions,
        "initial_generated": 0,
        "initial_rejected": 0,
        "initial_accepted": 0,
        "refill_attempts": 0,
        "refill_generated": 0,
        "refill_rejected": 0,
        "refill_accepted": 0,
        "final_accepted": 0,
    }

    async def generate_batch(n, style, phase="initial", accepted_questions=(), rejection_feedback=(), source_chunks=None):
        batch_chunks = source_chunks if source_chunks is not None else retrieved_chunks
        batch_start = time.time()
        if n <= 0:
            return []
        refill_context = quiz_refill_context(accepted_questions, rejection_feedback)
        hard_question_contract = ""

        if (req.difficulty or "").strip().lower() == "hard":
            hard_question_contract = (
                render_hard_quiz_specification()
            )
            exam_preferred_formats = render_hard_exam_formats()
        else:
            exam_preferred_formats = """
                - Which conclusion follows from the supplied principles?
                - Which distinction best explains the difference?
                - Which exception applies under the stated source conditions?
                - Which statement is TRUE?
                - Which statement is FALSE?
            """

        print("📦 BATCH START")
        print("📦 BATCH PHASE:", phase)
        if style == "exam":
            scenarios = []
        else:
            scenarios = await generate_scenarios(n, refill_context, source_chunks=batch_chunks)

        print("📊 SCENARIOS GENERATED:", len(scenarios))
        print("🚀 GENERATE_BATCH START")
        print("STYLE:", style)
        print("N:", n)
        
        i = -1

        for i, s in enumerate(scenarios):
            print(
                f"📄 SCENARIO {i+1}:",
                s.get("scenario", "")[:120]
            )

        validated_questions = []

        if style == "exam":
            loop_items = [None]
        else:
            loop_items = scenarios[:n]

        all_validated_questions = []

        for i, scenario_obj in enumerate(loop_items):

            if style != "exam":

                print(
                    f"🎯 PROCESSING SCENARIO {i+1}/{len(scenarios)}"
                )
                print("🔢 N INSIDE LOOP:", n)

                scenario_text = scenario_obj.get(
                    "scenario",
                    ""
                )

                reasoning_material = scenario_source_material(scenario_obj, batch_chunks)
                if not reasoning_material:
                    refill_rejections.append({"style": style, "codes": ["invalid_scenario_sources"]})
                    continue
                print("QUIZ_REASONING_SOURCES", json.dumps({"project_id": project_id,
                    "phase": phase, "source_chunk_ids": [str(c["chunk_id"]) for c in reasoning_material]}))
                reasoning_chain = await generate_reasoning_chain(
                    scenario_text,
                    reasoning_material,
                    client
                )
                if reasoning_chain is None:
                    refill_rejections.append({"style": style, "codes": ["invalid_reasoning_blueprint"]})
                    print("QUIZ_GROUNDING_REJECTION", json.dumps({"project_id": project_id, "code": "invalid_reasoning_blueprint"}))
                    continue
            # 🎨 QUESTION STYLE

            if style == "exam":

                if (req.difficulty or "").strip().lower() == "hard":
                    style_instruction = """
                Follow the shared HARD COGNITIVE-DIFFICULTY SPECIFICATION.
                Keep the university-exam format concise and non-narrative.
                """
                else:
                    style_instruction = """
                Generate questions that resemble real university exams.

                DO NOT use:
                - Following...
                - During...
                - After...
                - A patient...
                - Scenario-based introductions

                DO NOT create narratives.

                DO NOT create stories.

                Questions should be concise.

                Questions should assess:

                - definitions
                - distinctions
                - rules and exceptions
                - mechanisms
                - direct applications

                The question stem should usually be one sentence.

                Exam style must look clearly different from reasoning style.
                """

            elif style == "reasoning":

                style_instruction = """
                Prioritize evidence-grounded reasoning.

                Use comparisons, distinctions, exceptions, mechanisms,
                relationships, and cause-effect links that are explicitly
                present in the retrieved material.

                Synthesize multiple retrieved statements when useful.

                Require logical inference.

                Require students to connect multiple concepts.

                Avoid pure recall questions whenever possible.

                If the material is definitional or conceptual, create a
                higher-order conceptual question. Do not invent a fictional
                scenario merely to make the question appear difficult.
                """

            

            

            if style == "exam":

                prompt = f"""
                The SUPPORTING MATERIAL is the authoritative factual source.

                Generate EXACTLY {n} university-style multiple choice questions.

                STRICT GROUNDING CONTRACT:

                - Every fact needed to understand or answer a question must
                  be explicitly supported by the supplied chunks.
                - Do not introduce new actors, institutions, objects, events,
                  processes, relationships, conditions, or consequences.
                - Do not use general knowledge to extend the source.
                - A plausible statement is not permitted unless the material
                  supports it.
                - Difficulty must come from comparison, distinction,
                  inference, mechanism analysis, exception handling, or
                  synthesis across supplied chunks.
                - If the material is definitional, ask a higher-order
                  conceptual question instead of inventing a scenario.

                {hard_question_contract}

                IMPORTANT:
                Each question MUST contain EXACTLY 5 answer options.

                Questions with 4 options are invalid.

                Return exactly 5 options for every question.

                Requirements:

                - concise question stems
                - no scenarios
                - no narratives
                - no patient stories
                - no "Following..."
                - no "During..."
                - no "After..."
                - no "When..."
                - no "If..."

                Questions should assess:
                - application of knowledge
                - interpretation of mechanisms
                - cause-effect relationships
                - distinctions and exceptions
                - synthesis across related concepts

                Use a mechanism, relationship, or consequence only when it is
                explicitly described in the material.

                Definitions and technical terms should only be tested when
                educationally relevant.

                Questions should resemble real university exams.

                Wrong answers must be plausible.

                Each question must focus on a different concept.

                Do not generate multiple questions
                about the same concept,
                the same rule,
                the same distinction,
                or the same mechanism.

                Max one question per major concept.

                


                Distractors should:

                - be conceptually related to the correct answer
                - appear realistic to a partially prepared student
                - reflect common misconceptions
                - avoid obviously incorrect answers

                Preferred question formats:

                {exam_preferred_formats}

                

                Difficulty: {req.difficulty}

                Difficulty Rules:

                EASY:
                - direct factual recall
                - definitions
                - terminology
                - single rules
                - single concept questions

                
                MEDIUM:
                MEDIUM:
                - At least 70% of questions must require application of knowledge.
                - No more than 25% of questions may be direct recall questions.
                - Avoid pure definition questions.
                - Require interpretation of mechanisms.
                - Require cause-effect reasoning.
                - If a question can be answered by recalling a single isolated fact, it should usually be classified as EASY.

                - Which statement is TRUE?
                - Which statement is FALSE?
                - Which conclusion follows from these statements?
                - Which distinction best explains...?
                - Which exception applies?

                HARD:
                - Follow the shared HARD COGNITIVE-DIFFICULTY SPECIFICATION
                  above.


                LANGUAGE REQUIREMENT:

                Generate ALL content exclusively in {req.language}.

                This includes:
                - question text
                - answer options
                - explanations
                - feedback

                Do NOT use any other language.
                Do NOT mix languages.

                Return STRICT JSON.

                Generate EXACTLY {n} questions.

                For each question, include "source_chunk_ids" containing the
                chunk IDs that support the stem and correct answer.

                Every question object MUST also include a non-empty
                "explanation" string in the same JSON response. This is the
                feedback shown AFTER the student answers, not an additional
                reasoning task for the student.
                Briefly explain why the correct option is correct, using only
                the supporting material and the requested language. For a
                direct knowledge question, a concise factual explanation is
                sufficient. Preserve the requested question style and difficulty;
                do not add a scenario or require extra inference just to provide
                this feedback. Keep any existing hard-difficulty explanation
                requirements when applicable.

                Before returning, verify that "correct" or "correct_answer"
                points to the option justified by the explanation.

                SUPPORTING MATERIAL:
                {json.dumps(batch_chunks[:10], indent=2)}
                """

            else:

                prompt = f"""
                The SUPPORTING MATERIAL is the authoritative factual source.
                The proposed scenario and reasoning blueprint are subordinate
                aids and may not add facts.

                STRICT GROUNDING CONTRACT:

                - Every entity, actor, institution, object, event, process,
                  condition, relationship, and consequence in the question
                  must be explicitly supported by the supporting material.
                - Do not use general knowledge to enrich the question.
                - Do not introduce plausible but unstated facts.
                - If any scenario detail is unsupported, omit that detail and
                  build the question directly from the supporting material.
                - Every premise needed for the correct answer must be
                  traceable to the supporting material.
                - Difficulty must come from comparison, distinction,
                  inference, mechanism analysis, exception handling, or
                  synthesis—not from invented context.
                - If the material is primarily definitional or conceptual,
                  generate a higher-order conceptual question without a
                  fictional scenario.

                {hard_question_contract}

                IMPORTANT:
                Each question MUST contain EXACTLY 5 answer options.

                Questions with 4 options are invalid.

                Return exactly 5 options for every question.

                QUESTION STYLE:

                {style_instruction}

                Question Diversity Rules:

                - Each question must test a DIFFERENT inference.
                - Each question must focus on a DIFFERENT supported
                  distinction, mechanism, consequence, exception,
                  or relationship.
                - Do NOT generate multiple questions that can be answered
                using the same reasoning process.
                - Do NOT paraphrase the same question multiple times.
                - If multiple questions are generated, they should explore
                  different aspects of the retrieved evidence.

                You may connect:
                - explicitly stated mechanisms or rules
                - explicitly stated consequences
                - explicitly stated relationships
                - comparisons and distinctions supported by the material
                - statements from multiple supplied chunks

                Do not infer a new factual premise. A conclusion is valid only
                when every premise and relationship required for it appears
                in the supporting material.

                PROPOSED SCENARIO CONTEXT:

                {scenario_text}


                DIAGNOSTIC REASONING BLUEPRINT:

                Supported Evidence or Condition:
                {reasoning_chain.get("observable_change", "")}

                Supported Rule, Mechanism, or Relationship:
                {reasoning_chain.get("hidden_cause", "")}

                Required Inference:
                {reasoning_chain.get("required_inference", "")}

                Common Wrong Interpretation:
                {reasoning_chain.get("common_wrong_interpretation", "")}

                Explicitly Supported Consequence:
                {reasoning_chain.get("downstream_effect", "")}

                IMPORTANT:

                First verify the proposed scenario against the supporting
                material. Retain only supported details.

                If the verified scenario is fully supported and educationally
                useful, it may be used as the question context.

                If the scenario contains unsupported detail, discard that
                detail. If removing it leaves no useful scenario, ask a
                conceptual reasoning question directly from the material.

                Do not force a narrative opening. A precise comparison,
                distinction, exception, or synthesis question is preferable
                to an embellished scenario.

                Check every claim in the blueprint against SUPPORTING MATERIAL.
                Similarity or analogy does not establish identical components,
                mechanisms, or outcomes. Discard unsupported blueprint claims.
                Construct the question from the verified premises only.
                Require the student to apply a relationship, compare supported
                distinctions, or derive a supported consequence. Adding context
                words to a direct-recall question does not make it reasoning.
                If no valid inference is supported, return {{"questions": []}}.
                Cite only chunk IDs present in this supporting material.

                The correct answer must follow from the supplied evidence.

                The wrong answers should reflect:
                - common misconceptions
                - superficial interpretations
                - incomplete causal reasoning
                or
                - confusion between related mechanisms.

                evidence
                → comparison or interpretation
                → supported rule or mechanism
                → answer

                NOT:

                source concept
                → invented scenario facts
                → answer

                The question MUST require reasoning about:
                - a comparison
                - a distinction
                - an explicitly stated consequence
                - a supported mechanism or rule
                - an exception
                - a dependency explicitly described by the source
                - synthesis across multiple supplied statements

                Questions solvable through direct factual recall alone
                are LOW QUALITY.

                Avoid:
                - glossary-style questions
                - isolated factual recall
                - single-step recognition questions
                - fictional details absent from the source
                - consequences supported only by general knowledge

                IMPORTANT:
                - Each question MUST focus on a DIFFERENT concept
                - Do NOT repeat the same rule or mechanism
                - Cover different parts of the material
                - Exactly ONE answer must be correct
                - Do NOT use "All of the above"
                - Incorrect options must still be plausible

                Difficulty: {req.difficulty}

                EASY:
                - basic understanding
                - direct supported mechanisms or rules
                - limited reasoning

                MEDIUM:
                - supported cause-effect reasoning
                - comparison or interaction of supplied concepts
                - moderate interpretation

                HARD:
                - Follow the shared HARD COGNITIVE-DIFFICULTY SPECIFICATION
                  above.

                LANGUAGE REQUIREMENT:

                Generate ALL content exclusively in {req.language}.

                This includes:
                - question text
                - answer options
                - explanations
                - feedback

                Do NOT use any other language.
                Do NOT mix languages.
                

                Return STRICT JSON.

                Generate EXACTLY 1 question.

                The questions array MUST contain EXACTLY 1 question object.

                Returning fewer than 1 question is INVALID.

                Before returning, verify that "correct" or "correct_answer"
                points to the option justified by the explanation.

                Example structure:

                {{
                "questions": [
                    {{
                        "question": "...",
                        "options": ["...", "...", "...", "...", "..."],
                        "correct": 0,
                        "topic": "...",
                        "explanation": "Short explanation",
                        "explanation_long": "2-3 sentences maximum",
                        "source_document": "Exact file name",
                        "source_page": "Page number or null when the source has no page metadata",
                        "source_chunk_ids": ["Supporting chunk ID"]
                    }},
                    {{
                        "question": "...",
                        "options": ["...", "...", "...", "...", "..."],
                        "correct": 1,
                        "topic": "...",
                        "explanation": "Short explanation",
                        "explanation_long": "2-3 sentences maximum",
                        "source_document": "Exact file name",
                        "source_page": "Page number or null when the source has no page metadata",
                        "source_chunk_ids": ["Supporting chunk ID"]
                    }},
                    {{
                        "question": "...",
                        "options": ["...", "...", "...", "...", "..."],
                        "correct": 2,
                        "topic": "...",
                        "explanation": "Short explanation",
                        "explanation_long": "2-3 sentences maximum",
                        "source_document": "Exact file name",
                        "source_page": "Page number or null when the source has no page metadata",
                        "source_chunk_ids": ["Supporting chunk ID"]
                    }}
                ]
            }}

            SUPPORTING MATERIAL ONLY:
            {json.dumps(reasoning_material, indent=2)}
            """
            # Ground reasoning in server-owned passages at every difficulty.
            # Hard keeps its model and cognitive requirements below/above.
            use_evidence_refs = style != "exam"
            catalog = evidence_catalog(reasoning_material) if use_evidence_refs else {}
            if use_evidence_refs:
                # Replace the legacy example (which omitted reasoning) entirely.
                prompt = prompt[:prompt.index("                Example structure:")] + reference_evidence_instructions(catalog)
            elif style != "exam":
                prompt += reasoning_evidence_instructions()
            prompt += refill_context
            if source_chunks is not None:
                prompt += "\nTARGET TOPIC: " + str(batch_chunks[0]['topic']) + "\nEvery question must assess this topic using the supplied sources."
            print("🎨 STYLE:", style)
            print("📝 PROMPT EXISTS:", "prompt" in locals())
            gpt_start = time.time()

            print("🤖 OPENAI START")
            response = await asyncio.to_thread(
                cost.bind_call(client.chat.completions.create, cost_feature="quiz", cost_suboperation="questions", cost_phase=phase, cost_attempt=generation_diagnostics["refill_attempts"] if phase == "refill" else 0),
                model="gpt-4o" if req.difficulty == "hard" else "gpt-4o-mini",
                messages=[{"role":"user","content":prompt}],
                temperature=0.7,
                **({"response_format": reasoning_response_format()} if use_evidence_refs else {})
            )
            if "response" not in locals():
                print("❌ RESPONSE NEVER CREATED CHECKPOINT 2879")
                return []
            content = response.choices[0].message.content.strip()
            print(
                f"🤖 OPENAI TIME: {time.time() - gpt_start:.1f}s"
            )
            print("RAW RESPONSE:", content[:500])
            #print(
             #   "📊 QUESTIONS FROM THIS SCENARIO:",
            #    len(normalized_questions)
            #)

            try:

                content = content.replace("```json","").replace("```","").strip()

                data = json.loads(content)

                questions = []

                if isinstance(data, list):

                    questions = data

                elif isinstance(data, dict):

                    if "questions" in data:

                        questions = data["questions"]
                        for q in questions:
                            print("🔥 BEFORE NORMALIZATION")
                        
                            print("🎨 STYLE:", style)
                            print(
                                "🔢 OPTIONS COUNT:",
                                len(q.get("options", []))
                            )

                    elif (
                        "question" in data
                        and "options" in data
                    ):

                        questions = [data]

                    # 🔥 GPT ha restituito:
                    # { "question": { ... } }

                    elif (
                        "question" in data
                        and isinstance(data["question"], dict)
                    ):

                        questions = [data["question"]]

                print("📊 GPT GENERATED:", len(questions))
                generated_key = (
                    "refill_generated"
                    if phase == "refill"
                    else "initial_generated"
                )
                generation_diagnostics[generated_key] += len(
                    questions
                )
                
                
                
                print("🚨 ABOUT TO ENTER VALIDATION LOOP")
                if isinstance(data, dict):
                    print("🔑 JSON KEYS:", data.keys())
                else:
                    print("🔑 JSON TYPE:", type(data))
                 
                
                validated_questions = []
                print(
                    f"📊 VALIDATION START: {len(questions)} QUESTIONS"
                )
                if style == "exam":

                    scenario_text = ""

                    reasoning_chain = {
                        "observable_change": "",
                        "hidden_cause": "",
                        "required_inference": "",
                        "common_wrong_interpretation": "",
                        "downstream_effect": ""
                    }

                    loop_items = range(n)

                else:

                    loop_items = scenarios[:n]
                print("🚨 LOOP START")
                
                for q in questions:
                    if use_evidence_refs:
                        q = resolve_evidence_references(q, catalog)

                    # Normalize GPT field variants
                    if "question" not in q and "stem" in q:
                        q["question"] = q["stem"]

                    if "question" not in q:
                        refill_rejections.append({"style": style, "codes": ["missing_question_field"]})
                        print("❌ QUESTION FIELD MISSING:", q)
                        if (
                            (req.difficulty or "").strip().lower()
                            == "hard"
                        ):
                            hard_rejection_reasons.append(
                                "missing_question_field"
                            )
                            hard_rejection_samples.append(
                                build_hard_question_diagnostic_sample(
                                    question=q,
                                    outcome="rejected",
                                    question_type=style,
                                    rejection_reasons=[
                                        "missing_question_field"
                                    ],
                                    topic_category_by_name=(
                                        topic_category_by_name
                                    ),
                                )
                            )
                        rejected_key = (
                            "refill_rejected"
                            if phase == "refill"
                            else "initial_rejected"
                        )
                        generation_diagnostics[rejected_key] += 1
                        continue

                    

                    if ((style != "exam" and not scenario_source_material(q, reasoning_material))
                            or (source_chunks is not None and not scenario_source_material(q, batch_chunks))):
                        refill_rejections.append({"style": style, "question": q["question"], "codes": ["invalid_question_sources"]})
                        generation_diagnostics["refill_rejected" if phase == "refill" else "initial_rejected"] += 1
                        print("QUIZ_REJECTION", json.dumps({"project_id": project_id, "phase": phase, "style": style, "codes": ["invalid_question_sources"]}))
                        continue
                    reasoning_score = score_reasoning_quality(
                        q["question"]
                    )

                    

                    print("🧠 REASONING SCORE:", reasoning_score)

                    
                    
                    is_valid = await validate_question(
                        q,
                        style,
                        reasoning_material if style != "exam" else None
                    )

                    if not is_valid:

                        reasons = question_rejections.pop(id(q), ["validation_failed"])
                        refill_rejections.append({"style": style, "question": q.get("question", ""), "codes": reasons})
                        print("QUIZ_REJECTION", json.dumps({"project_id": project_id, "phase": phase, "style": style, "codes": reasons,
                            "question": q.get("question", ""), "source_chunk_ids": q.get("source_chunk_ids", []),
                            "options": q.get("options"), "correct": q.get("correct_answer") if q.get("correct_answer") is not None else q.get("correct"),
                            "explanation": q.get("explanation"), "reasoning": q.get("reasoning")}, ensure_ascii=False))
                        print("❌ QUESTION REJECTED")
                        rejected_key = (
                            "refill_rejected"
                            if phase == "refill"
                            else "initial_rejected"
                        )
                        generation_diagnostics[rejected_key] += 1

                        continue

                    # Validation metadata stays internal; preserve the validated stem.
                    q.pop("reasoning", None)

                    hard_question_type_by_object_id[id(q)] = style

                    validated_questions.append(q)
                    print(
                        f"📊 AFTER VALIDATION: {len(validated_questions)}"
                    )                

                seen = set()
                unique_questions = []

                for q in validated_questions:

                    text_q = q.get("question","").strip().lower()

                    if text_q not in seen:
                        seen.add(text_q)
                        unique_questions.append(q)

                                    
                print(
                    f"📊 AFTER DEDUP: {len(unique_questions)}"
                )
                print("📋 UNIQUE QUESTIONS")

                for q_idx, q in enumerate(unique_questions):
                    print(
                        f"{i+1}.",
                        q.get("question", "")[:120]
                    )
                print(
                    f"📦 SCENARIO PRODUCED {len(unique_questions)} QUESTIONS"
                )
                all_validated_questions.extend(unique_questions)

                print(
                    f"✅ SCENARIO {i+1}/{len(loop_items)} COMPLETED | "
                    f"TOTAL COLLECTED: {len(all_validated_questions)}"
                )
           

            except Exception as e:

                print("QUIZ JSON ERROR:", e)
                print("RAW GPT OUTPUT:", content)
                print("📊 AFTER VALIDATION:", len(validated_questions))
                continue
                
        print("LAST SCENARIO INDEX:", i)    
        print("🏁 GENERATE_BATCH END") 
        print("TOTAL SCENARIOS:", len(loop_items))
        print(
            "TOTAL QUESTIONS RETURNED:",
            len(all_validated_questions)
        )

        for idx, q in enumerate(all_validated_questions):
            print(
                f"RETURN {idx+1}:",
                q.get("question", "")[:100]
            )
        return all_validated_questions  
    

    coverage = load_generation_coverage(db, user_id, project_id,
        [t['id'] for t in scope['topics']], 'quiz')

    coverage_plan = plan_topic_slots(scope['topics'], req.num_questions, coverage, req.question_style)
    if not coverage_plan:
        db.close()
        raise HTTPException(status_code=422, detail="Not enough usable study material in the selected categories. Select more categories or request fewer flashcards.")
    print("QUIZ_TOPIC_PLAN", json.dumps(coverage_plan))
    coverage_gate = asyncio.Semaphore(3)

    async def generate_topic_group(slots, phase="initial", accepted=()):
        target = slots[0]
        pool = [c for c in retrieved_chunks if c.get('topic_id') == target['topic_id']]
        async with coverage_gate:
            questions = await generate_batch(len(slots), target['style'], phase=phase,
                accepted_questions=accepted, rejection_feedback=tuple(refill_rejections), source_chunks=pool)
        assigned = []
        for question, slot in zip(questions, slots):
            question['topic'] = target['topic']
            question['topic_id'] = target['topic_id']
            question['_coverage_slot'] = slot['slot']
            assigned.append(question)
        return assigned

    all_questions = []
    coverage_batch_size = 4 if req.difficulty == 'hard' else 8
    initial_groups = missing_topic_groups(coverage_plan, [], coverage_batch_size)
    tasks = [generate_topic_group(group) for group in initial_groups]

    log_quiz_phase("source_and_prompt_preparation")
    results = await asyncio.gather(
        *tasks,
        return_exceptions=True,
    )
    log_quiz_phase("initial_generation")
    print(
        "📊 BEFORE DEDUP:",
        sum(
            len(batch or [])
            for batch in results
            if not isinstance(batch, Exception)
        )
    )
    for idx, batch in enumerate(results):

        print(
            f"📦 RESULT {idx}:",
            type(batch)
        )

        if isinstance(batch, Exception):
            print(
                f"❌ INITIAL BATCH {idx} FAILED:",
                repr(batch)
            )
            continue

        if batch is None:
            print(
                f"❌ RESULT {idx} RETURNED NONE"
            )
            continue

        all_questions.extend(batch)
        print(
            f"📊 AFTER APPEND: {len(all_questions)}"
        )
    

    # REMOVE DUPLICATES

    seen_questions = set()
    unique_questions = []

    for q in all_questions:

        text_q = q.get("question", "").strip().lower()

        key = " ".join(text_q.split()[:8])

        if key not in seen_questions:

            seen_questions.add(key)

            unique_questions.append(q)

    all_questions = unique_questions[:req.num_questions]
    generation_diagnostics["initial_accepted"] = len(
        all_questions
    )
    print("📊 AFTER DEDUP:", len(all_questions))
    print(
        "📊 ACCEPTED AFTER INITIAL GENERATION:",
        generation_diagnostics["initial_accepted"]
    )

    print("📋 UNIQUE QUESTIONS")

    
    topic_failures = {}
    record_topic_round(initial_groups, all_questions, topic_failures)

    # REFILL MISSING QUESTIONS 😄
    retry_count = 0
    max_retries = 10

    while (
        len(all_questions) < req.num_questions
        and retry_count < max_retries
    ):

        retry_count += 1
        generation_diagnostics["refill_attempts"] = retry_count
        cost.metrics(application_attempt=retry_count, phase="refill")

        missing = req.num_questions - len(all_questions)

        print("🔁 GENERO DOMANDE MANCANTI:", missing)

        changes = reassign_failed_slots(coverage_plan, all_questions, scope['topics'], coverage, topic_failures)
        if changes:
            print("QUIZ_TOPIC_REASSIGNMENT", json.dumps({"project_id": str(project_id), "changes": changes}))
        groups = [g for g in missing_topic_groups(coverage_plan, all_questions, coverage_batch_size)
                  if topic_failures.get((g[0]['topic_id'], g[0]['style']), 0) < 2]
        if not groups:
            print("QUIZ_REFILL_EXHAUSTED", json.dumps({"project_id": str(project_id), "accepted": len(all_questions)}))
            break
        print("QUIZ_REFILL_PLAN", json.dumps({"attempt": retry_count,
            "requested": sum(len(g) for g in groups), "accepted": len(all_questions),
            "topic_ids": [g[0]['topic_id'] for g in groups]}))
        refill_style = "planned"
        results = await asyncio.gather(*[
            generate_topic_group(group, "refill", tuple(all_questions)) for group in groups
        ], return_exceptions=True)
        extra_batch = []
        for result in results:
            if isinstance(result, Exception):
                print("QUIZ TOPIC REFILL FAILED:", type(result).__name__)
            else:
                extra_batch.extend(result)

        print(
            "🎲 REFILL STYLE:",
            refill_style
        )
        if not extra_batch:
            record_topic_round(groups, all_questions, topic_failures)
            print(
                "⚠️ ZERO-YIELD REFILL — "
                "CONTINUING WITH REMAINING RETRIES"
            )
            continue

        for q in extra_batch:

            text_q = q.get("question", "").strip().lower()
            key = " ".join(text_q.split()[:8])

            if key not in seen_questions:

                print(
                    "➕ ADDING:",
                    q.get("question", "")[:120]
                )

                seen_questions.add(key)
                all_questions.append(q)
                generation_diagnostics["refill_accepted"] += 1

            else:

                refill_rejections.append({"style": refill_style, "question": q.get("question", ""), "codes": ["duplicate_opening"]})
                print(
                    "🚫 DUPLICATE:",
                    q.get("question", "")[:120]
                )

            if len(all_questions) >= req.num_questions:
                break

        record_topic_round(groups, all_questions, topic_failures)

        print(
            "📦 EXTRA BATCH SIZE:",
            len(extra_batch)
        )

        print(
            f"📊 REFILL RESULT: {len(all_questions)}/{req.num_questions}"
        )
        print("\n🧠 FINAL QUESTIONS BEFORE SAVE")
        print("=" * 80)

        for q in all_questions:

            print("QUESTION:")
            print(q.get("question"))

            print("OPTIONS:")
            print(q.get("options"))

            print("CORRECT:")
            print(q.get("correct_answer"))

            print("EXPLANATION:")
            print(q.get("explanation"))

            print("-" * 80)
            print("\n🧠 FINAL QUESTIONS BEFORE SAVE")
            print("=" * 80)

            for q in all_questions:

                print("QUESTION:")
                print(q.get("question"))

                print("OPTIONS:")
                print(q.get("options"))

                print("CORRECT:")
                print(
                    q.get("correct_answer", q.get("correct"))
                )

                print("EXPLANATION:")
                print(q.get("explanation"))

                print("-" * 80)

    log_quiz_phase("validation_and_refill")
    generation_diagnostics["final_accepted"] = len(
        all_questions
    )
    generation_diagnostics["total_rejected"] = (
        generation_diagnostics["initial_rejected"]
        + generation_diagnostics["refill_rejected"]
    )

    canonical_project_topics = {
        row[0]
        for row in topic_category_rows
        if row[0]
    }
    all_questions.sort(key=lambda q: q["_coverage_slot"])
    for question in all_questions:
        attribution = resolve_quiz_question_topic(
            question,
            chunk_topic_map,
            canonical_project_topics,
        )
        question["topic"] = coverage_plan[question["_coverage_slot"]]["topic"]
        question["source_chunk_ids"] = attribution["source_chunk_ids"]
        repair_quiz_question_source(question)

        if len(set(attribution["resolved_source_topics"])) > 1:
            print(
                "MULTI-TOPIC QUIZ ATTRIBUTION:",
                json.dumps(
                    {
                        "source_chunk_ids": attribution[
                            "source_chunk_ids"
                        ],
                        "resolved_source_topics": attribution[
                            "resolved_source_topics"
                        ],
                        "selected_topic": attribution["topic"],
                        "resolution": attribution["resolution"],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            )
        elif attribution["topic"] is None:
            print(
                "UNRESOLVED QUIZ TOPIC ATTRIBUTION:",
                question.get("source_chunk_ids") or [],
            )

    print(
        "📊 QUIZ ASSEMBLY DIAGNOSTICS:",
        json.dumps(
            generation_diagnostics,
            sort_keys=True,
        )
    )

    if (req.difficulty or "").strip().lower() == "hard":
        hard_generation_metrics = build_hard_generation_metrics(
            requested_questions=req.num_questions,
            generated_questions=(
                generation_diagnostics["initial_generated"]
                + generation_diagnostics["refill_generated"]
            ),
            rejected_questions=(
                generation_diagnostics["initial_rejected"]
                + generation_diagnostics["refill_rejected"]
            ),
            rejection_reasons=hard_rejection_reasons,
        )
        hard_generation_metrics.update({
            "project_id": project_id,
            "project_name": project_name,
            "quiz_id": quiz_id,
            "difficulty": (
                req.difficulty or "hard"
            ).strip().lower(),
            "question_style": req.question_style or "balanced",
        })
        accepted_sample_count = min(
            HARD_ACCEPTED_DIAGNOSTIC_SAMPLE_SIZE,
            len(all_questions),
        )
        accepted_questions_sample = (
            random.SystemRandom().sample(
                all_questions,
                accepted_sample_count,
            )
            if accepted_sample_count
            else []
        )
        hard_accepted_samples = [
            build_hard_question_diagnostic_sample(
                question=question,
                outcome="accepted",
                question_type=hard_question_type_by_object_id.get(
                    id(question),
                    req.question_style or "balanced",
                ),
                topic_category_by_name=topic_category_by_name,
            )
            for question in accepted_questions_sample
        ]
        print(
            "HARD GENERATION METRICS:",
            json.dumps(
                hard_generation_metrics,
                sort_keys=True,
            ),
        )
        persist_hard_generation_diagnostics(
            hard_generation_metrics,
            hard_rejection_samples + hard_accepted_samples,
        )

    try:
        validate_quiz_requested_count(
            req.num_questions,
            all_questions,
        )
    except ValueError as incomplete_quiz_error:
        db.close()
        print(
            "❌ QUIZ REQUESTED-COUNT INVARIANT FAILED:",
            str(incomplete_quiz_error)
        )
        raise HTTPException(
            status_code=503,
            detail=(
                "Unable to generate the requested number of "
                "quality-approved questions. No partial quiz was saved."
            ),
        )

    db.close()
    log_quiz_phase("final_validation")
    db_save = SessionLocal()
    try:
        preparation_started = time.monotonic()
        # FINAL NORMALIZATION 😄

        for q in all_questions:

            # Defense in depth: fail atomically if a previously accepted key changed.
            q["correct_answer"] = resolve_correct_answer(q)
            # 🔥 EXPLANATION FALLBACK

            if not str(q.get("explanation") or "").strip():

                q["explanation"] = (
                    q.get("explanation_long")
                    or q.get("reasoning")
                    or q.get("rationale")
                    or ""
                )

            if not str(q.get("explanation") or "").strip():
                repair_started = time.monotonic()
                try:
                    q["explanation"] = await generate_missing_explanation(q)
                finally:
                    print("QUIZ_EXPLANATION_TIMING", json.dumps({
                        "project_id": project_id,
                        "seconds": round(time.monotonic() - repair_started, 3),
                    }))

            if not str(q.get("explanation") or "").strip():

                print("⚠️ MISSING EXPLANATION:")
                print(q.get("question"))
            
            print(
                "📝 EXPLANATION LENGTH:",
                len(q.get("explanation", ""))
            )

        for i, q in enumerate(all_questions):
            if not q.get("question"):
                raise ValueError(
                    "Accepted quiz question is missing question text"
                )

            if q.get("correct_answer") is None:
                raise ValueError(
                    "Accepted quiz question is missing correct_answer"
                )

            if not q.get("options"):
                raise ValueError(
                    "Accepted quiz question is missing answer options"
                )
            shuffle_question_options(q)

        print("QUIZ_SAVE_TIMING", json.dumps({"project_id": project_id, "quiz_id": str(quiz_id),
            "phase": "preparation_including_explanation_repair", "seconds": round(time.monotonic() - preparation_started, 3)}))
        insertion_started = time.monotonic()
        db_save.execute(
            text("""
                insert into quizzes (id, project_id, user_id, created_at, num_questions, difficulty,question_style)
                values (:id, :project_id, :user_id, now(), :num_questions, :difficulty, :question_style)
            """),
            {
                "id": quiz_id,
                "project_id": project_id,
                "user_id": user_id,
                "num_questions": req.num_questions,
                "difficulty": req.difficulty or "medium",
                "question_style": req.question_style or "balanced"
            }
        )

        question_ids = insert_quiz_questions(db_save, quiz_id, all_questions, req.num_questions)
        print("QUIZ_SAVE_TIMING", json.dumps({"project_id": project_id, "quiz_id": str(quiz_id),
            "phase": "quiz_and_question_inserts", "seconds": round(time.monotonic() - insertion_started, 3)}))
        verification_started = time.monotonic()
        persisted_question_count = db_save.execute(
            text("""
                select count(*)
                from quiz_questions
                where quiz_id = :quiz_id
            """),
            {"quiz_id": quiz_id}
        ).scalar()

        if persisted_question_count != req.num_questions:
            raise ValueError(
                "Quiz persistence verification failed: "
                f"requested {req.num_questions}, "
                f"found {persisted_question_count}"
            )

        print("QUIZ_SAVE_TIMING", json.dumps({"project_id": project_id, "quiz_id": str(quiz_id),
            "phase": "count_verification", "seconds": round(time.monotonic() - verification_started, 3)}))
        commit_started = time.monotonic()
        db_save.commit()
        for order, question in enumerate(all_questions):
            question["id"] = question_ids[order]
            question["quiz_id"] = str(quiz_id)
        print("QUIZ_SAVE_TIMING", json.dumps({"project_id": project_id, "quiz_id": str(quiz_id),
            "phase": "commit", "seconds": round(time.monotonic() - commit_started, 3)}))
        print("✅ COMMIT FATTO")
        print("💾 QUIZ STYLE SAVED:", req.question_style)
        log_quiz_phase("normalization_explanation_repair_and_persistence")
        

        

    except Exception as e:
        db_save.rollback()
        print("❌ ERRORE SALVATAGGIO QUIZ:", e)
        raise HTTPException(
            status_code=503,
            detail=(
                "Unable to persist the complete quiz. "
                "No partial quiz was saved."
            ),
        )

    finally:
        db_save.close()
    print(
        f"🚀 TOTAL QUIZ TIME: {time.time() - quiz_start:.1f}s"
    )
    print(
        f"📊 FINAL COUNT: {len(all_questions)}/{req.num_questions}"
    )
    if cost.enabled():
        cost.metrics(generated_count=len(all_questions), saved_count=len(all_questions))
    print("🚀 RETURNING QUIZ")
    print("QUIZ ID:", quiz_id)
    for question in all_questions:
        question.pop("_coverage_slot", None)
    print("QUESTIONS:", len(all_questions))
    return {
        "quiz_id": quiz_id,
        "questions": all_questions
    }

 # =========================================
# QUIZ STATS
# =========================================    
@app.get("/projects/{project_id}/quiz_stats")
def get_quiz_stats(project_id: str):

    db = SessionLocal()

    try:
        result = db.execute(text("""
            select 
                quiz_id,
                count(*) as attempts,
                max(score) as best_score,
                avg(score) as avg_score,
                (
                    select score 
                    from quiz_attempts qa2
                    where qa2.quiz_id = qa.quiz_id
                    order by created_at desc
                    limit 1
                ) as last_score
            from quiz_attempts qa
            where project_id = :project_id
            group by quiz_id
        """), {"project_id": project_id})

        rows = result.fetchall()

        return [
            {
                "quiz_id": r.quiz_id,
                "attempts": r.attempts,
                "best_score": r.best_score,
                "avg_score": r.avg_score,
                "last_score": r.last_score
            }
            for r in rows
        ]

    finally:
        db.close()




class AskRequest(BaseModel):
    stream: bool = False
    project_id: str
    question: str
    topics: Optional[List[str]] = []
    history: list = []
    expand_search: bool = False

from typing import Optional

#  # =========================================
# # QUIZ STREAM
# # =========================================

# @app.post("/projects/{project_id}/generate_quiz_stream")
# async def generate_quiz_stream(
#     project_id: str,
#     req: QuizRequest,
#     user = Depends(verify_user)
# ):
#     user_id = user["id"]
#     db = SessionLocal()
    
#     # 1. Create the Quiz ID and Database Record FIRST
#     quiz_id = str(uuid.uuid4())
#     try:
#         db.execute(
#             text("""
#                 insert into quizzes (id, project_id, user_id, title, created_at)
#                 values (:id, :project_id, :user_id, :title, now())
#             """),
#             {
#                 "id": quiz_id,
#                 "project_id": project_id,
#                 "user_id": user_id,
#                 "title": f"Quiz on {', '.join(req.topics) if req.topics else 'Study Material'}"
#             }
#         )
#         db.commit()
#     except Exception as e:
#         print(f"Database Error: {e}")
#         db.rollback()
#     finally:
#         db.close()

#     async def quiz_generator():
#         # 2. Yield the ID to the frontend first
#         yield f"ID:{quiz_id}\n"
    

#         db = SessionLocal()

#         remaining = req.num_questions
#         topics = req.topics if hasattr(req, "topics") else []
#         first_batch = True
#         seen_questions = set()

#         # RETRIEVAL UNA SOLA VOLTA
#         emb = client.embeddings.create(
#             model="text-embedding-3-small",
#             input=f"study material concepts {req.language} {req.difficulty}"
#         )

#         query_embedding = emb.data[0].embedding

#         rows = db.execute(
#             text("""
#                 (
#                     select chunk_text, doc_title, page
#                     from chunks
#                     where project_id = :project_id
#                     order by embedding <-> CAST(:embedding AS vector)
#                     limit 40
#                 )

#                 union

#                 (
#                     select chunk_text, doc_title, page
#                     from chunks
#                     where project_id = :project_id
#                     order by random()
#                     limit 40
#                 )
#             """),
#             {
#                 "project_id": project_id,
#                 "embedding": query_embedding
#             }
#         ).fetchall()

#         chunk_topic_map = {r[0]: r[4] for r in rows if r[4]}

#         random.shuffle(rows)

#         db.close()

#         material_blocks = []

#         for r in rows:

#             text_chunk = r[0].lower()
#             chunk_topic = r[3] if (len(r) > 3 and r[3]) else r[1]

#             if topics:
#                 if not any(topic.lower() in text_chunk for topic in topics):
#                     continue   # 🔥 SCARTA CHUNK NON RILEVANTI

#             material_blocks.append(
#                 f"### TOPIC: {chunk_topic}\nFILE: {r[1]} | PAGE: {r[2]}\nCONTENT:\n{r[0][:500]}"
#             )
#         if len(material_blocks) == 0:
#             print("⚠️ No topic match, fallback to full material")

#             for r in rows:
#                 material_blocks.append(
#                     f"FILE: {r[1]} | PAGE: {r[2]}\nCONTENT:\n{r[0][:500]}"
#                 )

#         context = "\n\n---\n\n".join(material_blocks)

#         # =========================================
#         # REASONING UNIT EXTRACTION
#         # =========================================

#         reasoning_material = []

#         async def extract_reasoning_units(block):

#             extraction_prompt = f"""
#         You MUST use ONLY the provided material.

#         Your task is NOT to summarize facts.

#         Your task is to extract:
#         - dynamic relationships
#         - causal chains
#         - state transitions
#         - system responses
#         - compensatory mechanisms
#         - interactions between concepts
#         - consequences of changes
#         - comparisons between conditions
#         - applied interpretations

#         Avoid isolated factual statements.

#         GOOD extraction example:
#         "When condition A increases, mechanism B becomes inhibited, causing consequence C."

#         BAD extraction example:
#         "Mechanism B inhibits C."

#         Focus on:
#         - what changes
#         - what triggers something
#         - what happens as a consequence
#         - how systems react
#         - why outcomes differ
#         - what compensates for a disruption

#         The extracted units should naturally support:
#         - scenario-based questions
#         - applied reasoning
#         - inference
#         - interpretation
#         - comparison questions

#         Return STRICT JSON:

#         {{
#         "units": [
#             {{
#             "scenario": "...",
#             "reasoning": "...",
#             "consequence": "..."
#             }}
#         ]
#         }}

#         MATERIAL:
#         {block}
#         """

#             try:

#                 response = await asyncio.to_thread(
#                     client.chat.completions.create,
#                     model="gpt-4o-mini",
#                     messages=[
#                         {
#                             "role": "user",
#                             "content": extraction_prompt
#                         }
#                     ],
#                     temperature=0.3
#                 )

#                 content = response.choices[0].message.content.strip()

#                 content = (
#                     content
#                     .replace("```json", "")
#                     .replace("```", "")
#                     .strip()
#                 )

#                 data = json.loads(content)

#                 return data.get("units", [])

#             except Exception as e:

#                 print("⚠️ REASONING EXTRACTION ERROR:", e)

#                 return []
        
#         # EXTRACT REASONING UNITS

#         for block in material_blocks[:25]:

#             units = await extract_reasoning_units(block)

#             reasoning_material.extend(units)

#         print("🧠 TOTAL REASONING UNITS:", len(reasoning_material))

#         # =========================================
#         # DEDUPLICATE REASONING UNITS
#         # =========================================

#         seen_units = set()
#         deduped_reasoning = []

#         for unit in reasoning_material:

#             key = json.dumps(unit, sort_keys=True)

#             if key not in seen_units:

#                 seen_units.add(key)
#                 deduped_reasoning.append(unit)

#         reasoning_material = deduped_reasoning

#         print("✅ DEDUPED REASONING UNITS:", len(reasoning_material))

#         # GENERAZIONE QUIZ
#         batch_size = 4 if req.difficulty == "hard" else 8
#         num_batches = (req.num_questions + batch_size - 1) // batch_size

        
            

       

#         def fails_basic_reasoning_check(question_text):

#             normalized = (
#                 question_text
#                 .strip()
#                 .lower()
#             )
#             print("🔍 CHECKING:", normalized)
#             for pattern in LOW_QUALITY_PATTERNS:

#                 if normalized.startswith(pattern):

#                     print("🚫 MATCHED:", pattern)

#                     return True
                
#                 # NEW RULE 😄
#                 if "?" in normalized:

#                     first_part = normalized.split("?")[0]

#                     if len(first_part.split()) < 12:

#                         return True

#             return False
        
#         def score_reasoning_quality(question_text):

#             normalized = question_text.lower()

#             score = 0

#             scenario_indicators = [
#                 "during",
#                 "after",
#                 "when",
#                 "following",
#                 "in response",
#                 "as a result",
#                 "because",
#                 "while",
#                 "despite",
#                 "under",
#                 "increased",
#                 "decreased",
#                 "reduced",
#                 "elevated",
#                 "shift",
#                 "adaptation",
#                 "response"
#             ]

#             generic_patterns = [
#                 "what is",
#                 "which enzyme",
#                 "which molecule",
#                 "what role",
#                 "what is the main",
#                 "what is the primary",
#                 "which process",
#                 "which pathway",
#                 "what function"
#             ]

#             causal_words = [
#                 "because",
#                 "therefore",
#                 "leading to",
#                 "resulting in",
#                 "causing",
#                 "due to",
#                 "consequence"
#             ]

#             if any(x in normalized for x in scenario_indicators):
#                 score += 3

#             if any(x in normalized for x in causal_words):
#                 score += 2

#             if len(question_text.split()) > 18:
#                 score += 1

#             if any(x in normalized for x in generic_patterns):
#                 score -= 5

#             return score

#         async def validate_question(question):

#             print("✅ VALIDATOR CALLED")

#             question_text = question.get("question", "")

#             normalized = question_text.lower()

#             heuristic_score = score_reasoning_quality(
#                 question_text
#             )

#             print("📊 HEURISTIC SCORE:", heuristic_score)

#             print("🔍 VALIDATING:", question_text)

#             scenario_indicators = [
#                 "during",
#                 "after",
#                 "when",
#                 "following",
#                 "in response",
#                 "as a result",
#                 "because",
#                 "while",
#                 "despite",
#                 "under",
#                 "a patient",
#                 "a system",
#                 "an observed",
#                 "increased",
#                 "decreased",
#                 "reduced",
#                 "elevated"
#             ]

#             if not any(x in normalized for x in scenario_indicators):

#                 print("🚫 NO SCENARIO STRUCTURE")

#                 return False

#             if heuristic_score <= -2:

#                 print("🚫 HEURISTIC REJECTION")

#                 return False

#             if fails_basic_reasoning_check(question_text):

#                 print("🚫 BASIC FILTER REJECTED")

#                 return False

#             return True

#         def rewrite_question_opening(question_text):

#             replacements = [
#                 ("What is the role of", "During a system response,"),
#                 ("What is the primary role of", "In the context of a changing system,"),
#                 ("What is the main role of", "During a regulatory process,"),
#                 ("What is the function of", "Within an adaptive process,"),
#                 ("What is the primary function of", "Within a dynamic system,"),
#                 ("What is the significance of", "In a situation where"),
#                 ("What is the primary consequence of", "A prolonged alteration results in"),
#                 ("What is the main consequence of", "A system disruption leads to"),
#                 ("What happens to", "During a changing condition,"),
#                 ("What occurs", "During this transition,"),

#                 ("What is", "In this situation,"),
#                 ("Which of the following", "Among the following scenarios,"),
#                 ("Which process", "During a changing situation,"),
#                 ("Which pathway", "Within this sequence of events,"),
#                 ("Which mechanism", "The explanation that BEST fits this situation"),
#                 ("Which component", "An important element in this context"),
#                 ("Which factor", "A key factor in this situation"),
#                 ("Which condition", "Under these circumstances"),
#                 ("Which statement", "The most accurate interpretation"),
#                 ("Which enzyme", "A required element in this process"),
#                 ("Which molecule", "An important component in this situation"),
#                 ("Which amino acid", "In this context,"),
#                 ("Which metabolic process", "During this system change,"),
#             ]

#             for old, new in replacements:

#                 if question_text.startswith(old):

#                     question_text = question_text.replace(old, new, 1)

#                     break

#             return question_text

#         async def generate_reasoning_chain(
#             scenario_text,
#             reasoning_material,
#             client
#         ):

#             reasoning_prompt = f"""
#         You MUST analyze the following biological/metabolic scenario.

#         SCENARIO:
#         {scenario_text}

#         Using ONLY the supporting material below,
#         extract the DIAGNOSTIC REASONING BLUEPRINT
#         behind the scenario.

#         Focus on:
#         - what is OBSERVED
#         - what must be INFERRED
#         - what hidden mechanism explains the situation
#         - what incorrect interpretation a weak student might make
#         - what downstream consequence follows logically

#         Focus on:
#         - the condition
#         - the hidden mechanism
#         - the downstream consequence
#         - the key reasoning target

#         DO NOT generate a question yet.

#         Return STRICT JSON:

#         {{
#             "observable_change": "...",
#             "hidden_cause": "...",
#             "required_inference": "...",
#             "common_wrong_interpretation": "...",
#             "downstream_effect": "..."
#         }}

#         SUPPORTING MATERIAL:
#         {json.dumps(reasoning_material[:40], indent=2)}
#         """

#             try:

#                 response = await asyncio.to_thread(
#                     client.chat.completions.create,
#                     model="gpt-4o-mini",
#                     messages=[
#                         {
#                             "role": "user",
#                             "content": reasoning_prompt
#                         }
#                     ],
#                     temperature=0.3
#                 )

#                 content = (
#                     response
#                     .choices[0]
#                     .message.content
#                     .replace("```json", "")
#                     .replace("```", "")
#                     .strip()
#                 )

#                 data = json.loads(content)

#                 print("🧠 REASONING CHAIN:", data)

#                 return data

#             except Exception as e:

#                 print("❌ REASONING CHAIN ERROR:", e)

#                 return {
#                     "observable_change": "...",
#                     "hidden_cause": "...",
#                     "required_inference": "...",
#                     "common_wrong_interpretation": "...",
#                     "downstream_effect": "..."
#                 }
        
#         async def generate_scenarios(n):

#             scenario_prompt = f"""
#         You MUST use ONLY the provided material.

#         Create {n} short applied learning scenarios.

#         The scenarios must:
#         - avoid directly naming the target concept when possible
#         - prefer contextual clues over explicit naming
#         - focus on interpretation instead of direct recall
#         - require understanding of interactions, causes, consequences, or comparisons
#         - NOT directly reveal the answer
#         - NOT ask questions yet
#         - NOT contain multiple choice options
#         - NOT behave like flashcards
#         - NOT define concepts directly
#         The scenario MUST describe a CONCRETE observable biological situation.

#         The scenario should describe:
#         - measurable changes
#         - pathway activation or inhibition
#         - metabolite accumulation or depletion
#         - transport increases or decreases
#         - hormonal shifts
#         - energy source transitions
#         - physiological adaptation
#         - downstream consequences

#         The scenario MUST include:
#         - a condition
#         - at least TWO changing variables
#         - at least ONE consequence or adaptation

#         The scenario should feel like a real metabolic or physiological event,
#         NOT an abstract conceptual description.

#         GOOD scenario:
#         "During prolonged fasting, liver malonyl-CoA levels decrease while mitochondrial fatty acid transport increases and ketone production rises."

#         GOOD scenario:
#         "During intense physical activity, lactate production increases in skeletal muscle while hepatic glucose regeneration becomes more active."

#         GOOD scenario:
#         "Reduced insulin signaling decreases glucose uptake in peripheral tissues while fatty acid utilization progressively increases."

#         GOOD scenario:
#         "A reduction in one metabolic intermediate relieves inhibition of fatty acid transport into mitochondria, increasing beta-oxidation."

#         BAD scenario:
#         "A compensatory response stabilizes the system."

#         BAD scenario:
#         "A pathway becomes activated."

#         BAD scenario:
#         "A process becomes less efficient."

#         BAD scenario:
#         "A regulatory mechanism changes."

#         Return STRICT JSON:

#         {{
#         "scenarios": [
#             {{
#             "scenario": "..."
#             }}
#         ]
#         }}

#         MATERIAL:
#         {json.dumps(retrieved_chunks[:40], indent=2)}
#         """

#             try:

#                 response = await asyncio.to_thread(
#                     client.chat.completions.create,
#                     model="gpt-4o-mini",
#                     messages=[
#                         {
#                             "role": "user",
#                             "content": scenario_prompt
#                         }
#                     ],
#                     temperature=0.7
#                 )

#                 content = response.choices[0].message.content.strip()

#                 content = (
#                     content
#                     .replace("```json", "")
#                     .replace("```", "")
#                     .strip()
#                 )

#                 data = json.loads(content)

#                 return data.get("scenarios", [])

#             except Exception as e:

#                 print("⚠️ SCENARIO GENERATION ERROR:", e)

#                 return []

#         async def generate_batch(n):
#             scenarios = await generate_scenarios(n)

#             reasoning_chain = await generate_reasoning_chain(
#                 scenario_text,
#                 reasoning_material,
#                 client
#             )

#             validated_questions = []

#             for scenario_obj in scenarios[:n]:

#                 scenario_text = scenario_obj.get("scenario", "")
#                 prompt = f"""
#                 You MUST use ONLY the material provided below.

#                 Use the provided material as the ONLY factual source.

#                 You may infer:
#                 - mechanisms
#                 - consequences
#                 - relationships
#                 - adaptations
#                 - compensations
#                 - downstream effects

#                 ONLY if they are logically supported by the material.

#                 PRIMARY SCENARIO CONTEXT:

#                 {scenario_text}
        

#                 DIAGNOSTIC REASONING BLUEPRINT:

#                 Observable Change:
#                 {reasoning_chain.get("observable_change", "")}

#                 Hidden Cause:
#                 {reasoning_chain.get("hidden_cause", "")}

#                 Required Inference:
#                 {reasoning_chain.get("required_inference", "")}

#                 Common Wrong Interpretation:
#                 {reasoning_chain.get("common_wrong_interpretation", "")}

#                 Downstream Effect:
#                 {reasoning_chain.get("downstream_effect", "")}

#                 IMPORTANT:

#                 The ENTIRE question MUST be built around this scenario.

#                 The scenario is the PRIMARY source for the question.

#                 The provided material is ONLY supporting context.

#                 If the scenario is removed,
#                 the question MUST become impossible to answer correctly.

#                 The question MUST directly depend on:
#                 - the observed changes
#                 - the described condition
#                 - the adaptation
#                 - the consequence
#                 - the comparison
                

#                 contained in the scenario.

#                 DO NOT generate generic textbook questions.

#                 DO NOT ask about isolated definitions,
#                 rules,
#                 pathways,
#                 or static facts
#                 unless they are REQUIRED to interpret the scenario itself.

#                 Transform the scenario into an applied reasoning question.

#                 The FIRST sentence of the question MUST describe:
#                 - a condition
#                 - a system change
#                 - a dysfunction
#                 - a compensation
#                 - an adaptation
#                 - a metabolic transition
#                 or
#                 - an observed consequence

#                 derived directly from the scenario.

#                 The scenario itself MUST become the question stem.

#                 ONLY AFTER describing the situation,
#                 ask the reasoning question.

#                 The question MUST NOT start with:
#                 - What
#                 - Which
#                 - During which
#                 - In which
#                 - How does

#                 The question MUST start with a concrete situation, for example:
#                 - During...
#                 - When...
#                 - After...
#                 - If...
#                 - Following...
#                 - A system...
#                 - An observed change...
#                 - A prolonged condition...

#                 If the question starts with What, Which, During which, In which, or How does, it is INVALID.

#                 The student should need to:
#                 The question MUST specifically test the REQUIRED INFERENCE
#                 from the diagnostic reasoning blueprint above.

#                 The correct answer should ONLY become obvious
#                 after interpreting the observable change correctly.

#                 The wrong answers should reflect:
#                 - common misconceptions
#                 - superficial interpretations
#                 - incomplete causal reasoning
#                 or
#                 - confusion between related mechanisms.

#                 situation
#                 → interpretation
#                 → mechanism
#                 → consequence
#                 → answer

#                 NOT:

#                 keyword
#                 → memorized fact
#                 → answer

#                 The question MUST require reasoning about:
#                 - a change
#                 - a consequence
#                 - a comparison
#                 - a system response
#                 - a failure
#                 - a dependency
#                 or
#                 - a downstream effect

#                 Questions solvable through direct factual recall alone
#                 are LOW QUALITY.

#                 Avoid:
#                 - direct definitions
#                 - glossary-style questions
#                 - isolated factual recall
#                 - textbook-style prompts
#                 - single-step recognition questions

#                 BAD:
#                 "What is the role of glucagon?"

#                 BAD:
#                 "Which pathway produces NADPH?"

#                 GOOD:
#                 "During prolonged fasting, glucose utilization decreases in peripheral tissues while fatty acid oxidation increases.

#                 Which downstream metabolic adaptation would MOST likely occur?"

#                 GOOD:
#                 "A compensatory metabolic response temporarily stabilizes energy production after a regulatory pathway becomes less effective.

#                 Which mechanism BEST explains the observed adaptation?"

#                 IMPORTANT:
#                 - Each question MUST focus on a DIFFERENT concept
#                 - Do NOT repeat mechanisms or pathways
#                 - Cover different parts of the material
#                 - Exactly ONE answer must be correct
#                 - Do NOT use "All of the above"
#                 - Incorrect options must still be plausible

#                 Difficulty: {req.difficulty}

#                 EASY:
#                 - basic understanding
#                 - direct mechanisms
#                 - limited reasoning

#                 MEDIUM:
#                 - cause-effect reasoning
#                 - interactions between processes
#                 - moderate interpretation

#                 HARD:
#                 - applied reasoning
#                 - hidden mechanisms
#                 - interpretation of consequences
#                 - at least TWO reasoning steps
#                 - scenario-driven reasoning

#                 Language: {req.language}

#                 Return STRICT JSON:

#                 {{
#                 "questions": [
#                     {{
#                     "question": "...",
#                     "options": ["...", "...", "...", "...", "..."],
#                     "correct": 0,
#                     "topic": "...",
#                     "explanation": "Short explanation",
#                     "explanation_long": "2-3 sentences maximum",
#                     "source_document": "Exact file name",
#                     "source_page": "Page number"
#                     }}
#                 ]
#                 }}

#                 SUPPORTING MATERIAL ONLY:
#                 {reasoning_material_text}
#                 """

#             response = await asyncio.to_thread(
#                 client.chat.completions.create,
#                 model="gpt-4o-mini",
#                 messages=[{"role":"user","content":prompt}],
#                 temperature=0.7
#             )

#             content = response.choices[0].message.content.strip()

#             print("RAW RESPONSE:", content[:500])
            

#             try:

#                 content = content.replace("```json","").replace("```","").strip()

#                 data = json.loads(content)

#                 questions = data.get("questions", [])
#                 print("🚨 QUESTIONS PARSED:", len(questions))
#                 print("🚨 ABOUT TO ENTER VALIDATION LOOP")
#                 for q in questions:

#                     if "correct" in q and "correct_answer" not in q:
#                         q["correct_answer"] = q["correct"]

#                     if "correct_answer" in q:
#                         q["correct_answer"] = int(q["correct_answer"])
                
#                 validated_questions = []
#                 print("🚨 LOOP START")
#                 for q in questions:
#                     reasoning_score = score_reasoning_quality(
#                         q["question"]
#                     )

#                     print("🧠 QUESTION:")
#                     print(q["question"])

#                     print("🧠 REASONING SCORE:", reasoning_score)

                    
                    
#                     is_valid = await validate_question(q)

#                     if not is_valid:

#                         print("❌ QUESTION REJECTED")

#                         continue

#                     q["question"] = rewrite_question_opening(
#                         q["question"]
#                     )

#                     validated_questions.append(q)

                

#                 seen = set()
#                 unique_questions = []

#                 for q in validated_questions:

#                     text_q = q.get("question","").strip().lower()

#                     if text_q not in seen:
#                         seen.add(text_q)
#                         unique_questions.append(q)

#                 for q in validated_questions:

#                     if "correct_answer" not in q:

#                         if "correct" in q:
#                             q["correct_answer"] = int(q["correct"])

#                         else:
#                             q["correct_answer"] = 0 

#                 return unique_questions

#             except Exception as e:

#                 print("QUIZ JSON ERROR:", e)
#                 print("RAW GPT OUTPUT:", content)

#                 return []


#         tasks = []

#         for i in range(num_batches):

#             n = min(batch_size, req.num_questions - i * batch_size)

#             tasks.append(generate_batch(n))


#         results = await asyncio.gather(*tasks)

#         questions = []

#         for batch in results:
#             questions.extend(batch)

#         # REMOVE GLOBAL DUPLICATES

#         # --- 1. FILTRO DUPLICATI E PULIZIA ---
#         seen_questions = set()
#         unique_questions = []

#         for q in questions:
#             text_q = q.get("question", "").strip().lower()
#             key = " ".join(text_q.split()[:8])
#             if key not in seen_questions:
#                 seen_questions.add(key)
#                 unique_questions.append(q)

#         # --- 2. GENERAZIONE DOMANDE MANCANTI ---
#         if len(unique_questions) < req.num_questions:
#             missing = req.num_questions - len(unique_questions)
#             extra = await generate_batch(missing)
#             for q in extra:
#                 text_q = q.get("question", "").strip().lower()
#                 key = " ".join(text_q.split()[:8])
#                 if key not in seen_questions:
#                     seen_questions.add(key)
#                     unique_questions.append(q)
#                 if len(unique_questions) >= req.num_questions:
#                     break

#         # --- 3. SALVATAGGIO NEL DB E INVIO STREAM ---
#         for i, q in enumerate(unique_questions[:req.num_questions]):

#             correct_val = q.get("correct", q.get("correct_answer", 0))
#             q["correct"] = int(correct_val)

#             # SHUFFLE OPTIONS TO AVOID POSITION BIAS

#             try:

#                 # REMOVE DUPLICATE OPTIONS

#                 q["options"] = list(dict.fromkeys(q["options"]))

#                 # INVALID OPTION COUNT

#                 if len(q["options"]) < 4:
#                     continue

#                 # INVALID CORRECT INDEX

#                 if q["correct"] >= len(q["options"]):
#                     continue

#                 correct_text = q["options"][q["correct"]]

#                 random.shuffle(q["options"])

#                 q["correct"] = q["options"].index(correct_text)

#             except Exception as e:

#                 print("⚠️ Shuffle error:", e)

#                 continue

#             topic_val = q.get("topic")

#             if not topic_val or topic_val == "...":
#                 topic_val = topics[0] if topics else "General"

#             q["topic"] = topic_val

#             db_save = SessionLocal()
#             try:
#                 db_save.execute(
#                     text("""
#                         insert into quiz_questions 
#                         (quiz_id, question_order, question, options, correct, explanation, explanation_long, source_document, source_page, topic)
#                         values 
#                         (:quiz_id, :order, :question, :options, :correct, :explanation, :explanation_long, :doc, :page, :topic)
#                     """),
#                     {
#                         "quiz_id": quiz_id,
#                         "order": i,
#                         "question": q.get("question"),
#                         "options": json.dumps(q.get("options")),
#                         "correct": q["correct"],
#                         "explanation": q.get("explanation"),
#                         "explanation_long": q.get("explanation_long"),
#                         "doc": q.get("source_document"),
#                         "page": q.get("source_page"),
#                         "topic": q["topic"]
#                     }
#                 )
#                 db_save.commit()
#             except Exception as e:
#                 print(f"❌ Errore salvataggio domanda {i}: {e}")
#                 db_save.rollback()
#             finally:
#                 db_save.close()

#             yield json.dumps(q) + "\n"

#     # <-- QUESTO RETURN CHIUDE IL quiz_generator (4 spazi di rientro)
#     # <-- QUESTO RETURN CHIUDE LA FUNZIONE PRINCIPALE (allineato a 'async def')
#     return StreamingResponse(quiz_generator(), media_type="text/event-stream")

    
@app.post("/projects/{project_id}/generate_flashcards")
@cost.operation("flashcards")
async def generate_flashcards(
    project_id: str,
    req: dict = Body(None),
    user = Depends(verify_user)
):
    gpt_text = "IA non ancora consultata" 
    db = SessionLocal()
    flashcards = [] # FONDAMENTALE: inizializza la lista qui
    
    try:
        req = req or {}
        num_cards = 10

        topics_list = []
        topic_ids = []

        if req and isinstance(req, dict):

            num_cards = req.get("num_cards", 10)

            topics_list = req.get("topics", [])
            topic_ids = req.get("topic_ids", [])

            if isinstance(topics_list, str):
                topics_list = [topics_list]

        print(f"🔥 START FLASHCARDS: Project {project_id} | Topics: {topics_list}")
        if type(num_cards) is not int or num_cards < 1:
            raise HTTPException(status_code=422, detail="Choose a positive number of flashcards.")

        # =====================================
        # NEW LEARNING GRAPH RETRIEVAL
        # =====================================
        retrieval_start = time.time()
        scope = resolve_learning_scope(
            project_id=project_id,
            topic_ids=req.get("topic_ids", []),
            limit=30, balance_topics=True
        )

        print("🧠 FLASHCARD LEARNING SCOPE:", scope["scope_type"])

        context_chunks = scope["chunks"]

        print("📦 FLASHCARD CHUNKS:", len(context_chunks))

        if not context_chunks:
            print("❌ NESSUN TESTO TROVATO NEL PROGETTO")
            raise HTTPException(status_code=422, detail="Not enough usable study material in the selected categories. Select more categories or request fewer flashcards.")

        unavailable_topics = set(map(str, topic_ids)) - {str(t['id']) for t in scope['topics']}
        if unavailable_topics:
            print("GENERATION_SKIPPED_TOPICS", json.dumps({"project_id": str(project_id),
                "activity": "flashcards", "topic_ids": sorted(unavailable_topics)}))

        coverage = load_generation_coverage(db, user['id'], project_id,
            [t['id'] for t in scope['topics']], 'flashcards')
        plan = plan_topic_slots(scope['topics'], num_cards, coverage)
        print("FLASHCARD_TOPIC_PLAN", json.dumps(plan))
        accepted = []
        seen = set()
        generated_count = 0
        # Bounded source context: at most four topics (32 chunks) per request.
        for attempt in range(3):
            groups = missing_topic_groups(plan, accepted)
            if not groups:
                break
            for offset in range(0, len(groups), 4):
                targets = {g[0]['topic_id']: g for g in groups[offset:offset + 4]}
                pool = [c for c in context_chunks if c['topic_id'] in targets]
                by_ref = {f'CH-{i}': c for i, c in enumerate(pool)}
                material = [{'chunk_id': ref, 'topic_id': c['topic_id'],
                             'topic': c['topic'], 'text': c['chunk_text']}
                            for ref, c in by_ref.items()]
                quotas = [{'topic_id': tid, 'count': len(slots)} for tid, slots in targets.items()]
                prompt = ("Generate academic flashcards using ONLY the supplied material. "
                    "Respect every topic quota. Cite the supporting chunk_id for each card. "
                    "Each card must test a different concept. Return JSON: "
                    '{"flashcards":[{"question":"...","answer":"...","chunk_id":"CH-0"}]}'
                    + "\nTOPIC QUOTAS: " + json.dumps(quotas)
                    + "\nALREADY ACCEPTED (do not repeat): " + json.dumps([c['question'] for c in accepted])
                    + "\nMATERIAL: " + json.dumps(material, ensure_ascii=False))
                response = await asyncio.to_thread(cost.bind_call(client.chat.completions.create,
                    cost_feature="flashcards", cost_suboperation="generation", cost_attempt=attempt + 1),
                    model="gpt-4o-mini", temperature=0.4,
                    messages=[{"role": "system", "content": "You are an academic tutor. Respond in JSON."},
                              {"role": "user", "content": prompt}], response_format={"type": "json_object"})
                gpt_text = response.choices[0].message.content
                raw_cards = json.loads(gpt_text).get('flashcards', [])
                generated_count += len(raw_cards)
                for card in raw_cards:
                    if not isinstance(card, dict):
                        continue
                    q = str(card.get('question') or '').strip()
                    answer = str(card.get('answer') or '').strip()
                    source = by_ref.get(str(card.get('chunk_id', '')))
                    key = ' '.join(q.lower().split())
                    if not q or not answer or key in seen or source is None:
                        continue
                    slots = targets[source['topic_id']]
                    if not slots:
                        continue
                    slot = slots.pop(0)
                    accepted.append(dict(question=q, answer=answer, topic=source['topic'],
                        topic_id=source['topic_id'], _coverage_slot=slot['slot']))
                    seen.add(key)
        if len(accepted) != num_cards:
            raise HTTPException(status_code=503, detail="Unable to cover the requested topics with enough flashcards. No partial deck was saved.")
        flashcards = sorted(accepted, key=lambda c: c['_coverage_slot'])
        for card in flashcards:
            card.pop('_coverage_slot', None)

        # 5. SALVATAGGIO NEL DATABASE
        for card in flashcards:
            # Usiamo text() per coerenza con il tuo stile
            result = db.execute(
                text("""
                    INSERT INTO flashcards (project_id, user_id, question, answer, topic, topic_id)
                    VALUES (:project_id, :user_id, :question, :answer, :topic, :topic_id)
                    RETURNING id
                """),
                {
                    "project_id": project_id,
                    "user_id": user["id"],
                    "question": card.get("question"),
                    "answer": card.get("answer"),
                    "topic": card.get("topic"),
                    "topic_id": card.get("topic_id")
                }
            )
            card["id"] = result.fetchone()[0]

        db.commit()
        if cost.enabled():
            cost.metrics(requested_count=num_cards, generated_count=generated_count, saved_count=len(flashcards))
        return {"flashcards": flashcards}

    except HTTPException:
        db.rollback()
        cost.outcome("failed")
        raise
    except Exception as e:
        if db: db.rollback()
        cost.outcome("failed")
        print(f"❌ ERRORE GENERAZIONE: {str(e)}")
        print(f"📝 RAW GPT OUTPUT: {gpt_text}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()
    
def search_project_chunks(
    project_id: str,
    query: str = None,
    topics: list[str] = None,
    k: int = 20
):

    db = SessionLocal()

    # ======================
    # BUILD QUERY INTELLIGENTE
    # ======================

    if query and topics:
        full_query = f"{query} {' '.join(topics)}"
    elif topics:
        full_query = " ".join(topics)
    else:
        full_query = query or "important study concepts"

    # DEBUG
    print("🔍 RETRIEVAL QUERY:", full_query)
    def normalize_topic(t):
        return " ".join(str(t).split()).strip()

    

    emb = cost.call(client.embeddings.create, cost_feature="ask", cost_suboperation="retrieval",
        model="text-embedding-3-small",
        input=full_query
    )

    query_embedding = emb.data[0].embedding

    # ======================
    # VECTOR SEARCH + RANDOM MIX
    # ======================

    if topics:
        rows = []

        for topic in topics:
            topic_norm = normalize_string(topic)
            topic_keyword = topic_norm.split()[0] if topic_norm else ""

            topic_rows = db.execute(
                text("""
                    select chunk_text, doc_title, page, topic
                    from chunks
                    where project_id = :project_id
                    and (chunk_role IS NULL OR chunk_role <> 'exercise')
                    and (
                        lower(topic) like :topic_keyword
                        OR lower(chunk_text) like :topic_keyword
                    )
                    order by embedding <-> CAST(:embedding AS vector)
                    limit :k_per_topic
                """),
                {
                    "project_id": project_id,
                    "topic_keyword": f"%{topic_keyword.lower()}%",
                    "embedding": query_embedding,
                    "k_per_topic": max(3, k // max(len(topics), 1))
                }
            ).fetchall()

            print(f"📚 SEARCH_PROJECT_CHUNKS topic '{topic}' (keyword '{topic_keyword}') -> {len(topic_rows)} rows")

            rows.extend(topic_rows)
            unique = {}
            for r in rows:
                unique[r[0]] = r  # r[0] = id

            rows = list(unique.values())
            rows = rows[:15]
    else:
        rows = db.execute(
            text("""
                select chunk_text, doc_title, page, topic
                from chunks
                where project_id = :project_id
                    and (chunk_role IS NULL OR chunk_role <> 'exercise')
                order by embedding <-> CAST(:embedding AS vector)
                limit :k
            """),
            {
                "project_id": project_id,
                "k": k,
                "embedding": query_embedding
            }
        ).fetchall()


    db.close()

    # ======================
    # COSTRUZIONE CHUNKS
    # ======================

    chunks = []

    def normalize(s):
        return " ".join(str(s).lower().split())

    chunks = []

    for r in rows:

        text_chunk = r[0]
        chunk_topic = r[3]

        if (
            not chunk_topic
            or str(chunk_topic).lower().endswith(".pdf")
        ):
            chunk_topic = (
                normalize_string(r[1])
                .replace(".pdf", "")
                .replace("_", " ")
            )



        chunks.append({
            "text": text_chunk,
            "document": r[1],
            "page": r[2],
            "topic": chunk_topic
        })

    print("📦 CHUNKS RETRIEVED:", len(chunks))


    return chunks[:k]
from sqlalchemy import text as sql_text

@app.get("/projects/{project_id}/topics")
async def get_topics(project_id: str):
    db = SessionLocal()
    try:
        source_section_column = (
            "t.source_section"
            if _table_column_available(db, "topics", "source_section")
            else "null"
        )
        organization_mode_column = (
            "m.organization_mode"
            if _study_module_organization_columns_available(db)
            else "null"
        )
        # We now select category, topic, description, and module/order metadata.
        # The extra fields are additive: existing consumers can ignore them, while
        # module-aware UI can preserve Project -> Module -> Category -> Topic scope.
        result = db.execute(
            sql_text(f"""
                SELECT
                    t.id,
                    t.category,
                    t.topic,
                    t.description,
                    {source_section_column} as source_section,
                    t.module_id,
                    m.name as module_name,
                    m.order_index as module_order_index,
                    {organization_mode_column} as organization_mode,
                    t.category_order_index,
                    t.topic_order_index,
                    m.accepted_for_study,
                    t.document_id, d.title, d.module_order_index, d.taxonomy_status
                FROM topics t
                LEFT JOIN documents d ON d.id = CAST(t.document_id AS text)
                LEFT JOIN study_modules m ON m.id = t.module_id
                WHERE t.project_id = :project_id
                AND t.topic IS NOT NULL
                AND t.is_display_topic = true
                ORDER BY
                    CASE WHEN t.module_id IS NULL THEN 1 ELSE 0 END ASC,
                    COALESCE(m.order_index, 2147483647) ASC,
                    COALESCE(d.module_order_index, 2147483647) ASC,
                    t.document_id ASC,
                    COALESCE(t.category_order_index, 2147483647) ASC,
                    COALESCE(t.topic_order_index, 2147483647) ASC,
                    t.category ASC,
                    t.topic ASC
            """),
            {"project_id": project_id}
        )
        rows = result.fetchall()

        review_targets = {}
        for row in rows:
            if row[4] == REVIEW_MARKER and row[5] not in review_targets:
                organization = _get_study_module_organization_metadata(db, row[5])
                review_targets[row[5]] = [
                    c["name"] for c in _global_organization_categories(organization)]

        # We format them into the structured object your UI needs
        def _hide_generated_macrocategory(mode: object) -> bool:
            return str(mode or "").strip().lower() in {"manual", "syllabus"}

        return {
            "topics": [
                {
                    "id": str(r[0]),
                    "category": r[1] or "General",
                    "category_key": category_key(r[1], r[5], r[12], r[13]),
                    "topic": r[2],
                    "description": r[3] or "",
                    "system_category": "to_organize" if r[4] == REVIEW_MARKER else None,
                    "review_categories": review_targets.get(r[5], []) if r[4] == REVIEW_MARKER else [],
                    "source_section": ""
                        if _hide_generated_macrocategory(r[8]) or r[4] == REVIEW_MARKER
                        else (r[4] or ""),
                    "macrocategory": ""
                        if _hide_generated_macrocategory(r[8]) or r[4] == REVIEW_MARKER
                        else (r[4] or ""),
                    "module_id": str(r[5]) if r[5] else None,
                    "document_id": str(r[12]) if r[12] else None,
                    "document_name": r[13],
                    "document_order_index": r[14],
                    "document_taxonomy_status": r[15],
                    "module_name": r[6] or None,
                    "module_order_index": r[7],
                    "organization_mode": r[8] or None,
                    "category_order_index": r[9],
                    "topic_order_index": r[10],
                    "accepted_for_study": bool(r[11]) if r[11] is not None else False,
                    "taxonomy_locked": bool(r[11]) if r[11] is not None else False,
                    "difficulty": "medium",
                    "accuracy": 50
                }
                for r in rows
            ]
        }
    finally:
        db.close()


@app.patch("/projects/{project_id}/topics/{topic_id}")
async def update_topic_category(
    project_id: str,
    topic_id: str,
    data: TopicCategoryUpdateRequest,
    user = Depends(verify_user),
):
    user_id = user["id"]
    category = (data.category or "").strip() if data.category is not None else None
    topic_name = (data.topic or "").strip() if data.topic is not None else None

    if category is None and topic_name is None:
        raise HTTPException(status_code=400, detail="Category or topic name is required")

    if data.category is not None and not category:
        raise HTTPException(status_code=400, detail="Category is required")

    if data.topic is not None and not topic_name:
        raise HTTPException(status_code=400, detail="Topic name is required")

    db = SessionLocal()
    try:
        _require_owned_project(db, project_id, user_id)

        topic_row = db.execute(
            text("""
                select
                    t.id,
                    t.module_id,
                    t.category,
                    coalesce(m.accepted_for_study, false) as accepted_for_study,
                    t.source_section,
                    t.document_id
                from topics t
                left join study_modules m on m.id = t.module_id
                where t.id = :topic_id
                  and t.project_id = :project_id
                  and t.is_display_topic = true
            """),
            {
                "topic_id": topic_id,
                "project_id": project_id,
            },
        ).fetchone()

        if not topic_row:
            raise HTTPException(status_code=404, detail="Topic not found")

        try:
            _lock_taxonomy_scope(db, project_id, topic_row[1], topic_row[5], require_editable=True)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error))

        if bool(topic_row[3]):
            raise HTTPException(
                status_code=409,
                detail="This taxonomy has already been approved for study",
            )

        if category is not None:
            review_target = topic_row[4] == REVIEW_MARKER
            review_categories = []
            if review_target:
                organization = _get_study_module_organization_metadata(db, topic_row[1])
                review_categories = [c["name"] for c in _global_organization_categories(organization)]
                if category not in review_categories:
                    raise HTTPException(status_code=400, detail="Choose an existing student category")
            target_category = db.execute(
                text("""
                    select category, source_section, category_order_index
                    from topics
                    where project_id = :project_id
                      and is_display_topic = true
                      and category = :category
                      and (document_id = :document_id or (document_id is null and :document_id is null))
                      and (
                        module_id = :module_id
                        or (module_id is null and :module_id is null)
                      )
                    limit 1
                """),
                {
                    "project_id": project_id,
                    "module_id": topic_row[1],
                    "document_id": topic_row[5],
                    "category": category,
                },
            ).fetchone()

            if not target_category and category not in review_categories:
                raise HTTPException(
                    status_code=400,
                    detail="Target category does not exist in this module",
                )

        update_fields = []
        update_params = {
            "topic_id": topic_id,
            "project_id": project_id,
        }

        if category is not None:
            update_fields.append("category = :category")
            update_params["category"] = category
            if topic_row[4] == REVIEW_MARKER:
                update_fields.extend(["source_section = NULL", "category_order_index = :category_order"])
                update_params["category_order"] = review_categories.index(category)
            elif target_category:
                update_fields.extend(["source_section = :target_parent", "category_order_index = :category_order"])
                update_params['target_parent'] = target_category[1]
                update_params['category_order'] = target_category[2]

        if topic_name is not None:
            update_fields.append("topic = :topic_name")
            update_params["topic_name"] = topic_name

        db.execute(
            text(f"""
                update topics
                set {", ".join(update_fields)}
                where id = :topic_id
                  and project_id = :project_id
            """),
            update_params,
        )
        db.commit()

        return {
            "id": topic_id,
            "category": category if category is not None else topic_row[2],
            "topic": topic_name,
        }
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@app.patch("/projects/{project_id}/topic-categories")
async def rename_topic_category(
    project_id: str,
    data: TopicCategoryRenameRequest,
    user = Depends(verify_user),
):
    user_id = user["id"]
    current_category = (data.current_category or "").strip()
    new_category = (data.new_category or "").strip()
    module_id = (data.module_id or "").strip() or None

    document_id = (data.document_id or "").strip() or None

    if not current_category or not new_category:
        raise HTTPException(status_code=400, detail="Category names are required")

    db = SessionLocal()
    try:
        _require_owned_project(db, project_id, user_id)
        _lock_taxonomy_scope(db, project_id, module_id, document_id, require_editable=True)

        if document_id is None and db.execute(text("""
            select id from topics where project_id=:project_id and category=:category
              and document_id is not null
              and (module_id=:module_id or (module_id is null and :module_id is null))
            limit 1
        """), {"project_id": project_id, "module_id": module_id, "category": current_category}).fetchone():
            raise HTTPException(status_code=409, detail="Document ID is required to rename this file category")

        category_rows = db.execute(
            text("""
                select
                    t.id,
                    coalesce(m.accepted_for_study, false) as accepted_for_study,
                    t.source_section
                from topics t
                left join study_modules m on m.id = t.module_id
                where t.project_id = :project_id
                  and t.is_display_topic = true
                  and (t.document_id = :document_id or (t.document_id is null and :document_id is null))
                  and t.category = :current_category
                  and (
                    t.module_id = :module_id
                    or (t.module_id is null and :module_id is null)
                  )
            """),
            {
                "project_id": project_id,
                "module_id": module_id,
                "document_id": document_id,
                "current_category": current_category,
            },
        ).fetchall()

        if not category_rows:
            raise HTTPException(status_code=404, detail="Category not found")

        if any(row[2] == REVIEW_MARKER for row in category_rows):
            raise HTTPException(status_code=409, detail="System review categories cannot be renamed; move their topics instead")

        if any(bool(row[1]) for row in category_rows):
            raise HTTPException(
                status_code=409,
                detail="This taxonomy has already been approved for study",
            )

        existing_target_category = db.execute(
            text("""
                select category
                from topics
                where project_id = :project_id
                  and (document_id = :document_id or (document_id is null and :document_id is null))
                  and is_display_topic = true
                  and category = :new_category
                  and category <> :current_category
                  and (
                    module_id = :module_id
                    or (module_id is null and :module_id is null)
                  )
                limit 1
            """),
            {
                "project_id": project_id,
                "module_id": module_id,
                "document_id": document_id,
                "current_category": current_category,
                "new_category": new_category,
            },
        ).fetchone()

        if existing_target_category:
            raise HTTPException(
                status_code=400,
                detail="A category with this name already exists in this module",
            )

        db.execute(
            text("""
                update topics
                set category = :new_category
                where project_id = :project_id
                  and (document_id = :document_id or (document_id is null and :document_id is null))
                  and category = :current_category
                  and (
                    module_id = :module_id
                    or (module_id is null and :module_id is null)
                  )
                  and is_display_topic = true
            """),
            {
                "project_id": project_id,
                "module_id": module_id,
                "document_id": document_id,
                "current_category": current_category,
                "new_category": new_category,
            },
        )
        db.commit()

        return {
            "category": new_category,
            "updated_topics": len(category_rows),
        }
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@app.post("/projects/{project_id}/topics/merge")
async def merge_topics(
    project_id: str,
    data: TopicMergeRequest,
    user = Depends(verify_user),
):
    user_id = user["id"]
    source_topic_id = (data.source_topic_id or "").strip()
    target_topic_id = (data.target_topic_id or "").strip()
    new_topic_name = (data.new_topic_name or "").strip()

    if not source_topic_id or not target_topic_id or not new_topic_name:
        raise HTTPException(status_code=400, detail="Source, target and topic name are required")

    if source_topic_id == target_topic_id:
        raise HTTPException(status_code=400, detail="Choose two different topics to merge")

    db = SessionLocal()
    try:
        _require_owned_project(db, project_id, user_id)

        topic_rows = db.execute(
            text("""
                select
                    t.id,
                    t.module_id,
                    t.category,
                    t.topic,
                    t.description,
                    coalesce(m.accepted_for_study, false) as accepted_for_study,
                    t.document_id
                from topics t
                left join study_modules m on m.id = t.module_id
                where t.project_id = :project_id
                  and t.is_display_topic = true
                  and t.id in (:source_topic_id, :target_topic_id)
            """),
            {
                "project_id": project_id,
                "source_topic_id": source_topic_id,
                "target_topic_id": target_topic_id,
            },
        ).fetchall()

        topics_by_id = {str(row[0]): row for row in topic_rows}
        source_topic = topics_by_id.get(source_topic_id)
        target_topic = topics_by_id.get(target_topic_id)

        if not source_topic or not target_topic:
            raise HTTPException(status_code=404, detail="Topic not found")

        _lock_taxonomy_scope(db, project_id, source_topic[1], source_topic[6], require_editable=True)
        if source_topic[6] != target_topic[6]:
            raise HTTPException(status_code=400, detail="Topics must belong to the same document")

        if bool(source_topic[5]) or bool(target_topic[5]):
            raise HTTPException(
                status_code=409,
                detail="This taxonomy has already been approved for study",
            )

        if source_topic[1] != target_topic[1] or source_topic[2] != target_topic[2]:
            raise HTTPException(
                status_code=400,
                detail="Topics can only be merged inside the same category and module",
            )

        descriptions = []
        for description in (target_topic[4], source_topic[4]):
            cleaned_description = str(description or "").strip()
            if cleaned_description and cleaned_description not in descriptions:
                descriptions.append(cleaned_description)
        merged_description = " ".join(descriptions)

        if _table_column_available(db, "topic_chunks", "topic_id"):
            db.execute(
                text("""
                    update topic_chunks
                    set topic_id = :target_topic_id
                    where topic_id = :source_topic_id
                """),
                {
                    "source_topic_id": source_topic_id,
                    "target_topic_id": target_topic_id,
                },
            )

            try:
                db.execute(
                    text("""
                        delete from topic_chunks
                        where id in (
                            select id
                            from (
                                select
                                    id,
                                    row_number() over (
                                        partition by topic_id, chunk_id
                                        order by id
                                    ) as duplicate_rank
                                from topic_chunks
                                where topic_id = :target_topic_id
                            ) ranked_topic_chunks
                            where duplicate_rank > 1
                        )
                    """),
                    {"target_topic_id": target_topic_id},
                )
            except Exception:
                pass

        db.execute(
            text("""
                update topics
                set
                    topic = :new_topic_name,
                    description = :merged_description
                where id = :target_topic_id
                  and project_id = :project_id
            """),
            {
                "target_topic_id": target_topic_id,
                "project_id": project_id,
                "new_topic_name": new_topic_name,
                "merged_description": merged_description,
            },
        )

        db.execute(
            text("""
                delete from topics
                where id = :source_topic_id
                  and project_id = :project_id
            """),
            {
                "source_topic_id": source_topic_id,
                "project_id": project_id,
            },
        )
        db.commit()

        return {
            "id": target_topic_id,
            "topic": new_topic_name,
            "category": target_topic[2],
            "merged_topic_id": source_topic_id,
        }
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@app.post("/projects/{project_id}/ask_suggestions")
@cost.operation("ask")
async def get_ask_suggestions(project_id: str, req: dict, user = Depends(verify_user)):
    selected_categories = [
        str(category or "").strip()
        for category in (req.get("categories") or [])
        if str(category or "").strip()
    ]
    language = str(req.get("language") or "English")

    db = SessionLocal()
    try:
        params = {"project_id": project_id}
        category_filter = ""

        if selected_categories:
            category_filter = "AND category IN :categories"
            params["categories"] = tuple(selected_categories)

        rows = db.execute(
            sql_text(f"""
                SELECT category, topic, description
                FROM topics
                WHERE project_id = :project_id
                AND topic IS NOT NULL
                AND is_display_topic = true
                {category_filter}
                ORDER BY category ASC, topic ASC
                LIMIT 80
            """),
            params
        ).fetchall()

        topic_context = [
            {
                "category": r[0] or "General",
                "topic": r[1],
                "description": r[2] or "",
            }
            for r in rows
        ]

        if not topic_context:
            return {"suggestions": []}

        prompt = f"""
        You are helping a student start a study chat in DOUNO.

        Generate 4 short, natural questions the student could ask.

        Rules:
        - Use only the categories and topics provided below.
        - Do not mention that you are using metadata.
        - Do not invent topics outside this list.
        - Keep questions concise and useful for studying.
        - Write all questions in this language: {language}.
        - Return STRICT JSON only.

        JSON shape:
        {{
          "suggestions": ["...", "...", "...", "..."]
        }}

        Available study material:
        {json.dumps(topic_context[:80], ensure_ascii=False)}
        """

        response = cost.call(client.chat.completions.create, cost_feature="ask", cost_suboperation="suggestions",
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Return only valid JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
        )

        raw = response.choices[0].message.content or "{}"
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {}

        suggestions = parsed.get("suggestions") or []
        suggestions = [
            str(suggestion).strip()
            for suggestion in suggestions
            if str(suggestion).strip()
        ][:4]

        return {"suggestions": suggestions}
    finally:
        db.close()

@app.get("/projects/{project_id}/topic_status")

def get_topic_status(
    project_id: str,
    user = Depends(verify_user),
    module_id: Optional[str] = None,
):
    from sqlalchemy.orm import sessionmaker

    FreshSession = sessionmaker(bind=engine)

    db = FreshSession()
    db.expire_all()
    print("🧠 TOPIC STATUS REQUEST FOR:", project_id)
    try:
        _require_owned_project(db, project_id, user["id"])
        if module_id:
            module = db.execute(text("""
                select taxonomy_status from study_modules
                where id = :module_id and project_id = :project_id
            """), {"module_id": module_id, "project_id": project_id}).fetchone()
            if not module:
                raise HTTPException(status_code=404, detail="Study module not found")
            return {"status": {"ready": "completed", "failed": "error"}.get(module[0], "processing"),
                    "last_processed_page": 0, "module_id": module_id}
        print("🔄 FORCING FRESH STATUS READ")
        row = db.execute(
            text("""
                select topic_status, last_processed_page
                from projects
                where id = :project_id
            """),
            {"project_id": project_id}
        ).fetchone()
        print("📦 RAW DB ROW:", row)
        if not row:
            raise HTTPException(status_code=404, detail="Project not found")

        print("🔥 RAW STATUS FROM DB:", row[0])
        print(
            "UPLOAD FLIGHT RECORDER — TOPIC STATUS",
            {
                "project_id": project_id,
                "returned_status": row[0] or "idle",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )

        return {
            "status": row[0] or "idle",
            "last_processed_page": row[1] or 0
        }

    finally:
        db.close()

      
       
        


@app.get("/projects/{project_id}/quizzes")
async def list_project_quizzes(
    project_id: str,
    user = Depends(verify_user)
):

    db = SessionLocal()

    rows = db.execute(
        text("""
            select id, created_at, num_questions, difficulty
            from quizzes
            where project_id = :project_id
            order by created_at desc
        """),
        {"project_id": project_id}
    ).fetchall()

    db.close()

    quizzes = []

    for r in rows:
        quizzes.append({
            "id": r[0],
            "created_at": str(r[1]),
            "num_questions": r[2],
            "difficulty": r[3]
        })

    return {"quizzes": quizzes}
@app.get("/projects/{project_id}/flashcards")
async def get_flashcards(project_id: str):

    db = SessionLocal()

    rows = db.execute(
        text("""
            select id, question, answer, topic
            from flashcards
            where project_id = :project_id
            order by random()
        """),
        {"project_id": project_id}
    ).fetchall()

    db.close()

    flashcards = []

    for r in rows:
        flashcards.append({
            "id": r[0],
            "question": r[1],
            "answer": r[2],
            "topic": r[3]
        })

    return {"flashcards": flashcards}
# ======================
# PROJECT SUMMARY
# ======================

@app.get("/projects/{project_id}/summary")
async def project_summary(project_id: str, user = Depends(verify_user)):
    user_id = user["id"]
    db = SessionLocal()
    try:
        # 1. Statistiche generali Quiz
        quiz_stats = db.execute(
            text("""
                SELECT 
                    COUNT(qa.id), 
                    AVG((qa.score::float / NULLIF(qa.total_questions, 0)) * 100)
                FROM quiz_attempts qa
                JOIN quizzes q ON qa.quiz_id = q.id
                WHERE qa.user_id = :u_id AND q.project_id = :p_id
                AND qa.total_questions > 0
            """),
            {"u_id": user_id, "p_id": project_id}
        ).fetchone()

        # 2. Storico Quiz (history_rows)
        history_rows = db.execute(
            text("""
                SELECT q.title, qa.score, qa.total_questions, qa.completed_at
                FROM quiz_attempts qa
                JOIN quizzes q ON qa.quiz_id = q.id
                WHERE qa.user_id = :u_id AND q.project_id = :p_id
                ORDER BY qa.completed_at DESC
            """),
            {"u_id": user_id, "p_id": project_id}
        ).fetchall()

        quiz_history = [
            {"title": r[0], "score": r[1], "total": r[2], "date": r[3].isoformat() if r[3] else None} 
            for r in history_rows
        ]

        # 3. Dettaglio Topic Ibrido (topic_rows)
        topic_rows = db.execute(
            text("""
                WITH CombinedScores AS (
                    SELECT 
                        qq.topic, 
                        (qa.score::float / NULLIF(qa.total_questions, 0)) * 100 as score
                    FROM quiz_questions qq
                    JOIN quizzes q ON qq.quiz_id = q.id
                    JOIN quiz_attempts qa ON qa.quiz_id = q.id
                    WHERE q.project_id = :p_id AND qa.user_id = :u_id
                    
                    UNION ALL
                    
                    SELECT 
                        f.topic,
                        CASE WHEN fr.is_correct THEN 100 ELSE 0 END as score
                    FROM flashcards f
                    JOIN flashcard_reviews fr ON f.id = fr.flashcard_id
                    WHERE f.project_id = :p_id AND f.user_id = :u_id
                )
                SELECT topic, AVG(score) FROM CombinedScores GROUP BY topic
            """),
            {"p_id": project_id, "u_id": user_id}
        ).fetchall()

        topics_detail = [
            {"topic": r[0] or "General", "score": round(float(r[1]), 1) if r[1] is not None else 0} 
            for r in topic_rows
        ]

        # Conteggio flashcard riviste per il box (opzionale)
        f_count = db.execute(
            text("SELECT COUNT(DISTINCT flashcard_id) FROM flashcard_reviews fr JOIN flashcards f ON fr.flashcard_id = f.id WHERE f.project_id = :p_id AND f.user_id = :u_id"),
            {"p_id": project_id, "u_id": user_id}
        ).scalar() or 0

        # IL RETURN DEVE CONTENERE TUTTE LE CHIAVI
        return {
            "quiz_attempts": int(quiz_stats[0]) if quiz_stats[0] else 0,
            "messaggio_segreto": "Sto leggendo questo file!",
            "avg_score": round(float(quiz_stats[1]), 1) if quiz_stats[1] else 0,
            "topics_count": len(topic_mastery),
            "flashcards_reviewed": f_count, # La variabile del conteggio flashcard
            "quiz_history": quiz_history_list,    # <--- FONDAMENTALE
            "topics_detail": topics_detail_list,  # <--- FONDAMENTALE
            "topic_mastery": topics_detail_list   # Per la compatibilità con ResultsView
        }

    except Exception as e:
        print(f"ERRORE CRITICO: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()

@app.get("/projects/{project_id}/flashcards_detailed_stats")
async def flashcards_detailed_stats(project_id: str, user = Depends(verify_user)):

    db = SessionLocal()

    # Cambiamo la query per raggruppare per topic
    # Nota: usiamo la tabella 'flashcards' per i nomi dei topic e 'flashcard_reviews' per i voti
    rows = db.execute(
        text("""
            SELECT 
                f.topic,
                COUNT(fr.id) as total,
                SUM(CASE WHEN fr.is_correct = false THEN 1 ELSE 0 END) as wrong,
                SUM(CASE WHEN fr.difficulty = 1 THEN 1 ELSE 0 END) as hard,
                SUM(CASE WHEN fr.difficulty = 2 THEN 1 ELSE 0 END) as good,
                SUM(CASE WHEN fr.difficulty = 3 THEN 1 ELSE 0 END) as easy
            FROM flashcards f
            LEFT JOIN flashcard_reviews fr ON f.id = fr.flashcard_id
            WHERE f.project_id = :project_id 
              AND f.user_id = :user_id
            GROUP BY f.topic
        """),
        {
            "project_id": project_id,
            "user_id": user["id"]
        }
    ).fetchall()

    db.close()

    # Trasformiamo i risultati in un dizionario mappato per topic
    stats_by_topic = {}
    for r in rows:
        topic_name = r[0] or "General"
        total = r[1] or 0
        
        # Se non ci sono review per questo topic, mettiamo tutto a zero
        if total == 0:
            stats_by_topic[topic_name] = {
                "total": 0, "wrong": 0, "hard": 0, "good": 0, "easy": 0, "accuracy": 0
            }
            continue

        wrong = r[2] or 0
        hard = r[3] or 0
        good = r[4] or 0
        easy = r[5] or 0
        
        stats_by_topic[topic_name] = {
            "total": total,
            "wrong": wrong,
            "hard": hard,
            "good": good, # Il tuo frontend usa 'good' per il colore blu
            "easy": easy,
            "accuracy": round(((good + easy) / total) * 100, 1)
        }

    return stats_by_topic

# ======================
# PROJECT RESULTS
# ======================
@app.get("/projects/{project_id}/flashcards_detailed_stats")
async def flashcards_detailed_stats(
    project_id: str,
    user = Depends(verify_user)
):
    db = SessionLocal() # Apre la connessione
    try:
        # La tua query SQL raggruppata per topic
        rows = db.execute(
            text("""
                select
                    topic,
                    sum(case when is_correct = false then 1 else 0 end) as wrong,
                    sum(case when difficulty = 1 then 1 else 0 end) as hard,
                    sum(case when difficulty = 2 then 1 else 0 end) as correct,
                    sum(case when difficulty = 3 then 1 else 0 end) as easy,
                    count(*) as total
                from flashcard_reviews
                where project_id = :project_id
                  and user_id = :user_id
                group by topic
            """),
            {"project_id": project_id, "user_id": user["id"]}
        ).fetchall()

        # Trasformazione dati
        stats_by_topic = {}
        for r in rows:
            topic_name = r[0] or "General"
            stats_by_topic[topic_name] = {
                "wrong": int(r[1] or 0),
                "hard": int(r[2] or 0),
                "good": int(r[3] or 0), # Manteniamo 'good' per coerenza frontend
                "easy": int(r[4] or 0),
                "total": int(r[5] or 0)
            }

        return stats_by_topic

    except Exception as e:
        print(f"❌ Error fetching detailed stats: {e}")
        # Opzionale: puoi sollevare un'eccezione HTTP qui
        raise HTTPException(status_code=500, detail="Internal Server Error")
    
    finally:
        db.close() # <--- SEMPRE QUI, garantisce che la connessione torni al pool


@app.get("/projects/{project_id}/results")
async def project_results(
    project_id: str,
    user = Depends(verify_user)
):

    user_id = user["id"]
    db = SessionLocal()

    # verifica progetto
    project = db.execute(
        text("""
            select id
            from projects
            where id = :project_id
            and user_id = :user_id
        """),
        {
            "project_id": project_id,
            "user_id": user_id
        }
    ).fetchone()

    if not project:
        db.close()
        raise HTTPException(status_code=403, detail="Access denied")

    # ======================
    # QUIZ HISTORY
    # ======================

    quiz_rows = db.execute(
        text("""
            select qa.created_at,
                   qa.score,
                   qa.total_questions,
                   q.difficulty
            from quiz_attempts qa
            join quizzes q on qa.quiz_id = q.id
            where q.project_id = :project_id
            and qa.user_id = :user_id
            order by qa.created_at desc
            limit 20
        """),
        {
            "project_id": project_id,
            "user_id": user_id
        }
    ).fetchall()

    quiz_history = []

    for r in quiz_rows:
        quiz_history.append({
            "date": str(r[0]),
            "score": r[1],
            "total": r[2],
            "difficulty": r[3]
        })

    # ======================
    # TOPIC ACCURACY
    # ======================
    attempt_rows = db.execute(
        text("""
            select answers
            from quiz_attempts
            where project_id = :project_id
            and user_id = :user_id
        """),
        {
            "project_id": project_id,
            "user_id": user_id
        }
    ).fetchall()

    topic_mastery_map = {}

    for row in attempt_rows:

        answers = row[0] or []

        for a in answers:

            topic = a.get("topic", "general")

            if topic not in topic_mastery_map:
                topic_mastery_map[topic] = {
                    "correct": 0,
                    "total": 0
                }

            topic_mastery_map[topic]["total"] += 1

            if a.get("is_correct"):
                topic_mastery_map[topic]["correct"] += 1

    topic_mastery = []

    for topic, stats in topic_mastery_map.items():

        accuracy = 0

        if stats["total"] > 0:
            accuracy = round(
                (stats["correct"] / stats["total"]) * 100,
                1
            )

        topic_mastery.append({
            "topic": topic,
            "correct": stats["correct"],
            "total": stats["total"],
            "accuracy": accuracy
        })

    # ======================
    # GLOBAL QUIZ METRICS
    # ======================

    total_correct = sum(
        t["correct"] for t in topic_mastery
    )

    total_questions = sum(
        t["total"] for t in topic_mastery
    )

    total_wrong = total_questions - total_correct

    average_accuracy = 0

    if total_questions > 0:
        average_accuracy = round(
            (total_correct / total_questions) * 100,
            1
        )


    # ======================
    # FLASHCARD METRICS
    # ======================

    flashcard_stats = db.execute(
        text("""
            SELECT
                COUNT(*) as total_reviews,
                SUM(
                    CASE
                        WHEN is_correct THEN 1
                        ELSE 0
                    END
                ) as correct_reviews
            FROM flashcard_reviews
            WHERE project_id = :project_id
            AND user_id = :user_id
        """),
        {
            "project_id": project_id,
            "user_id": user_id
        }
    ).fetchone()

    flashcard_reviews_count = int(flashcard_stats[0] or 0)
    flashcard_correct = int(flashcard_stats[1] or 0)

    flashcard_accuracy = 0

    if flashcard_reviews_count > 0:
        flashcard_accuracy = round(
            (flashcard_correct / flashcard_reviews_count) * 100,
            1
        )

    # ======================
    # DUE TODAY
    # ======================

    due_today = db.execute(
        text("""
            select count(*)
            from flashcards
            where project_id = :project_id
            and user_id = :user_id
            and next_review is not null
            and next_review <= now()
        """),
        {
            "project_id": project_id,
            "user_id": user_id
        }
    ).scalar()

    if due_today is None:
        due_today = 0

    # ======================
    # MOST FORGOTTEN TOPICS
    # ======================

    forgotten_rows = db.execute(
        text("""
            select
                topic,
                sum(
                    case
                        when is_correct then 1
                        else 0
                    end
                ) as correct,
                count(*) as total
            from flashcard_reviews
            where project_id = :project_id
            and user_id = :user_id
            and topic is not null
            group by topic
            having count(*) >= 2
        """),
        {
            "project_id": project_id,
            "user_id": user_id
        }
    ).fetchall()

    forgotten_topics = []

    for r in forgotten_rows:

        accuracy = 0

        if r[2] > 0:
            accuracy = round((r[1] / r[2]) * 100, 1)

        forgotten_topics.append({
            "topic": r[0],
            "accuracy": accuracy,
            "reviews": int(r[2])
        })

    forgotten_topics.sort(key=lambda x: x["accuracy"])

    # ======================
    # WEAK AREAS
    # ======================

    weak_areas = sorted(
        topic_mastery,
        key=lambda x: x["accuracy"]
    )[:3]

    db.close()


   
    # ======================
    # QUIZ ATTEMPTS
    # ======================

    quiz_attempts = db.execute(
        text("""
            select count(*)
            from quiz_attempts
            where project_id = :project_id
            and user_id = :user_id
        """),
        {
            "project_id": project_id,
            "user_id": user_id
        }
    ).scalar()

    # ======================
    # AVG SCORE
    # ======================

    avg_score = db.execute(
        text("""
            select avg(
                (score::float / total_questions) * 100
            )
            from quiz_attempts
            where user_id = :user_id
            and quiz_id in (
                select id from quizzes where project_id = :project_id
            )
        """),
        {
            "user_id": user_id,
            "project_id": project_id
        }
    ).scalar()

    if avg_score is None:
        avg_score = 0

    # ======================
    # FLASHCARDS REVIEWED
    # ======================

    flashcards_reviewed = db.execute(
        text("""
            select count(*)
            from flashcards
            where project_id = :project_id
            and last_review is not null
        """),
        {
            "project_id": project_id
        }
    ).scalar()

    # ======================
    # TOPICS COUNT
    # ======================

    topics_count = db.execute(
        text("""
            select count(distinct topic)
            from quiz_questions qq
            join quizzes q on qq.quiz_id = q.id
            where q.project_id = :project_id
        """),
        {
            "project_id": project_id
        }
    ).scalar()

    db.close()

    print("🔥 FINAL RESULTS RESPONSE:")
    print({
        "quiz_history": quiz_history,
        "topic_mastery": topic_mastery,
        "topics_detail": topic_mastery,
        "quiz_attempts": quiz_attempts or 0,
        "avg_score": round(avg_score, 1),
    })

    return {
        "quiz_history": quiz_history,
        "topic_mastery": topic_mastery,
        "topics_detail": topic_mastery,

        # QUIZ METRICS
        "quiz_attempts": quiz_attempts or 0,
        "total_correct": total_correct,
        "total_wrong": total_wrong,
        "average_accuracy": average_accuracy,

        # FLASHCARD METRICS
        "flashcard_reviews": flashcard_reviews_count,
        "flashcard_accuracy": flashcard_accuracy,

        # RETENTION INTELLIGENCE
        "due_today": due_today,
        "forgotten_topics": forgotten_topics[:3],

        # LEARNING METRICS
        "avg_score": round(avg_score, 1),
        "flashcards_reviewed": flashcards_reviewed or 0,
        "topics_count": topics_count or 0,

        # DIAGNOSTICS
        "weak_areas": weak_areas
    }
@app.get("/projects/{project_id}/flashcards_count")
async def flashcards_count(project_id: str):

    db = SessionLocal()

    row = db.execute(
        text("""
            select count(*)
            from flashcards
            where project_id = :project_id
            and next_review <= now()
        """),
        {"project_id": project_id}
    ).fetchone()

    db.close()

    return {"count": row[0]}
@app.get("/projects/{project_id}/study_flashcards")
async def study_flashcards(project_id: str, limit: int = 20):

    db = SessionLocal()

    rows = db.execute(
    text("""
        select id, question, answer
        from flashcards
        where project_id = :project_id
        order by id desc
        limit :limit
    """),
    {
        "project_id": project_id,
        "limit": limit
    }
    ).fetchall()

    db.close()

    cards = []

    for r in rows:
        cards.append({
            "id": r[0],
            "question": r[1],
            "answer": r[2]
        })

    return {"flashcards": cards}

@app.post("/review_flashcard")
async def review_flashcard(
    req: dict = Body(...),
    user = Depends(verify_user)
):

    db = SessionLocal()
    print("REVIEW_FLASHCARD req:", req)
    print("REVIEW_FLASHCARD flashcard_id:", req.get("flashcard_id"))
    print("REVIEW_FLASHCARD type:", type(req.get("flashcard_id")))
    try:

        difficulty = req.get("difficulty", 1)
        try:
            difficulty = int(difficulty)
        except:
            difficulty = 1
        flashcard_id = req.get("flashcard_id")
        if not flashcard_id:
            raise HTTPException(status_code=400, detail="flashcard_id missing")
        row = db.execute(
            text("""
                select next_review, last_review
                from flashcards
                where id = :flashcard_id
            """),
            {"flashcard_id": flashcard_id}
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Flashcard not found")
        is_correct = req.get("is_correct", False)

        from datetime import datetime, timedelta

        now = datetime.utcnow()

        # fallback
        current_interval_days = 1

        if row and row[0] and row[1]:
            delta = row[0] - row[1]
            current_interval_days = max(1, delta.days)

        # ======================
        # SPACED REPETITION LOGIC
        # ======================

        if not is_correct:
            new_interval_days = 1

        elif difficulty == 1:
            new_interval_days = max(1, current_interval_days // 2)

        elif difficulty == 2:
            new_interval_days = current_interval_days + 1

        elif difficulty == 3:
            new_interval_days = current_interval_days * 2

        else:
            new_interval_days = current_interval_days + 3

        next_review = now + timedelta(days=new_interval_days)

        db.execute(
            text("""
                update flashcards
                set
                    difficulty = :difficulty,
                    last_review = now(),
                    next_review = now() + (:days || ' days')::interval
                where id = :flashcard_id
            """),
            {
                "difficulty": difficulty,
                "flashcard_id": flashcard_id,
                "days": new_interval_days
            }
        )

        flashcard_row = db.execute(
            text("""
                select project_id, topic
                from flashcards
                where id = :flashcard_id
            """),
            {
                "flashcard_id": flashcard_id
            }
        ).fetchone()
        print("🔥 SAVING FLASHCARD REVIEW:", {
            "flashcard_id": flashcard_id,
            "project_id": flashcard_row[0],
            "user_id": user["id"],
            "topic": flashcard_row[1],
            "is_correct": is_correct
        })
        if flashcard_row:
            db.execute(
                text("""
                    insert into flashcard_reviews
                    (flashcard_id, project_id, user_id, is_correct, difficulty, elapsed_seconds, topic)
                    values
                    (:flashcard_id, :project_id, :user_id, :is_correct, :difficulty, :elapsed_seconds, :topic)
                """),
                {
                    "flashcard_id": flashcard_id,
                    "project_id": flashcard_row[0],
                    "user_id": user["id"],
                    "is_correct": is_correct,
                    "difficulty": difficulty,
                    "elapsed_seconds": req.get("elapsed_seconds", 0),
                    "topic": flashcard_row[1]
                }
            )

        db.commit()
    

        return {"status": "ok"}

    

    except HTTPException:
        raise

    except Exception as e:
        db.rollback()
        print("ERROR review_flashcard:", e)
        raise HTTPException(status_code=500, detail="Internal error")

    finally:
        db.close()
    

@app.get("/projects/{project_id}/flashcard_results")
async def flashcard_results(
    project_id: str,
    user = Depends(verify_user)
):
    db = SessionLocal()

    total_reviews = db.execute(
        text("""
            select count(*)
            from flashcard_reviews
            where project_id = :project_id
            and user_id = :user_id
        """),
        {"project_id": project_id, "user_id": user["id"]}
    ).scalar()

    correct_reviews = db.execute(
        text("""
            select count(*)
            from flashcard_reviews
            where project_id = :project_id
            and user_id = :user_id
            and is_correct = true
        """),
        {"project_id": project_id, "user_id": user["id"]}
    ).scalar()

    avg_time = db.execute(
        text("""
            select avg(elapsed_seconds)
            from flashcard_reviews
            where project_id = :project_id
            and user_id = :user_id
        """),
        {"project_id": project_id, "user_id": user["id"]}
    ).scalar()

    db.close()

    accuracy = 0
    if total_reviews and total_reviews > 0:
        accuracy = round((correct_reviews / total_reviews) * 100, 1)

    return {
        "total_reviews": total_reviews or 0,
        "correct_reviews": correct_reviews or 0,
        "accuracy": accuracy,
        "avg_time": round(avg_time or 0, 1)
    }

@app.get("/quizzes/{quiz_id}")
async def get_quiz(quiz_id: str):

    db = SessionLocal()

    rows = db.execute(
        text("""
            select id, quiz_id, question, options, correct_answer, correct,
                   explanation, explanation_long,
                   source_document, source_page, topic
            from quiz_questions
            where quiz_id = :quiz_id
            order by question_order
        """),
        {"quiz_id": quiz_id}
    ).fetchall()

    db.close()

    questions = []

    for r in rows:
        correct_answer = r[4] if r[4] is not None else r[5]
        questions.append({
            "id": str(r[0]),
            "quiz_id": str(r[1]),
            "question": r[2],
            "options": r[3] if isinstance(r[3], list) else json.loads(r[3]),
            "correct_answer": correct_answer,
            "correct": correct_answer,
            "explanation": r[6],
            "explanation_long": r[7],
            "source_document": r[8],
            "source_page": r[9],
            "topic": r[10],
        })

    return {"quiz_id": quiz_id, "questions": questions}

@app.post("/save_quiz_attempt")
async def save_quiz_attempt(req: dict, user = Depends(verify_user)):
    quiz_id = req.get("quiz_id")
    user_id = user["id"]  # <--- Recuperiamo l'ID dell'utente autenticato
    answers = req.get("answers", [])
    project_id = req.get("project_id")
    target_duration_seconds = req.get("target_duration_seconds")
    actual_duration_seconds = req.get("actual_duration_seconds")

    db = SessionLocal()
    try:
        # 1. Salva il tentativo (se non lo fa già Supabase, o per sicurezza)
        # Se hai già una riga in quiz_attempts, questo passaggio serve a legare il tutto
        
        for a in answers:
            db.execute(
                text("""
                    insert into quiz_answers (quiz_id, question_id, is_correct, topic, user_id)
                    values (:quiz_id, :question_id, :is_correct, :topic, :user_id)
                """),
                {
                    "quiz_id": quiz_id,
                    "question_id": a.get("question_id"),
                    "is_correct": a.get("is_correct", False),
                    "topic": (a.get("topic") or "General").strip().lower(),
                    "user_id": user_id  # <--- Passiamo lo user_id al DB
                }
            )
        _update_quiz_attempt_timing(
            db=db,
            quiz_id=quiz_id,
            user_id=user_id,
            project_id=project_id,
            target_duration_seconds=target_duration_seconds,
            actual_duration_seconds=actual_duration_seconds,
        )
        db.commit()
        print(f"✅ Salvate {len(answers)} risposte per l'utente {user_id}")
        return {"status": "saved"}
    except Exception as e:
        db.rollback()
        print(f"❌ Database Error: {e}")
        return {"status": "error", "detail": str(e)}
    finally:
        db.close()


def _update_quiz_attempt_timing(
    db,
    quiz_id,
    user_id,
    project_id,
    target_duration_seconds,
    actual_duration_seconds,
):
    if not quiz_id or not user_id:
        return

    try:
        target_duration_seconds = (
            int(target_duration_seconds)
            if target_duration_seconds is not None
            else None
        )
        actual_duration_seconds = (
            int(actual_duration_seconds)
            if actual_duration_seconds is not None
            else None
        )
    except (TypeError, ValueError):
        return

    if target_duration_seconds is None and actual_duration_seconds is None:
        return

    filters = ["quiz_id = :quiz_id", "user_id = :user_id"]
    params = {
        "quiz_id": quiz_id,
        "user_id": user_id,
        "target_duration_seconds": target_duration_seconds,
        "actual_duration_seconds": actual_duration_seconds,
    }

    if project_id:
        filters.append("project_id = :project_id")
        params["project_id"] = project_id

    db.execute(
        text(f"""
            update quiz_attempts
            set target_duration_seconds = coalesce(
                    :target_duration_seconds,
                    target_duration_seconds
                ),
                actual_duration_seconds = coalesce(
                    :actual_duration_seconds,
                    actual_duration_seconds
                )
            where {' and '.join(filters)}
        """),
        params,
    )

@app.get("/projects/{project_id}/stats")
async def get_quiz_stats(project_id: str, user = Depends(verify_user)):
    db = SessionLocal()
    try:
        # Questa query unisce Quiz e Flashcards calcolando i totali per ogni topic
        query = text("""
            SELECT 
                LOWER(TRIM(qa.topic)) as topic,
                COUNT(*) FILTER (WHERE qa.is_correct) as correct_count,
                COUNT(*) as total_count
            FROM quiz_answers qa
            WHERE qa.user_id = :u_id
            AND qa.topic IS NOT NULL
            AND LOWER(TRIM(qa.topic)) != 'general'
            GROUP BY LOWER(TRIM(qa.topic))

            UNION ALL

            SELECT 
                LOWER(TRIM(topic)) as topic,
                COUNT(*) FILTER (WHERE is_correct) as correct_count,
                COUNT(*) as total_count
            FROM flashcard_reviews
            WHERE project_id = :p_id
            AND user_id = :u_id
            AND topic IS NOT NULL
            AND LOWER(TRIM(topic)) != 'general'
            GROUP BY LOWER(TRIM(topic))
        """)
        
        result = db.execute(
            query,
            {"p_id": project_id, "u_id": user["id"]}
        ).fetchall()
        print("🔥 RAW STATS RESULT:", result)

        merged = {}

        for r in result:
            topic = (r[0] or "").strip().lower()

            if not topic:
                continue

            if topic not in merged:
                merged[topic] = {
                    "correct": 0,
                    "total": 0
                }

            merged[topic]["correct"] += int(r[1] or 0)
            merged[topic]["total"] += int(r[2] or 0)

        return merged
    finally:
        db.close()

@app.get("/projects/{project_id}/quiz_attempts_summary")
async def quiz_attempts_summary(project_id: str, user = Depends(verify_user)):
    # --- AGGIUNGI SOLO QUESTO CONTROLLO ---
    if not project_id or project_id == "" or project_id == "undefined":
        return {"data": {}}
    # ---------------------------------------

    db = SessionLocal()
    try:
        # Il resto del tuo codice rimane identico
        rows = db.execute(
            text("""
                select 
                    qa.quiz_id,
                    count(*) as attempts,
                    max(qa.score) as best_score,
                    (
                        select qa2.score
                        from quiz_attempts qa2
                        where qa2.quiz_id = qa.quiz_id
                        and qa2.user_id = :user_id
                        order by qa2.id desc
                        limit 1
                    ) as last_score
                from quiz_attempts qa
                join quizzes q on qa.quiz_id = q.id
                where q.project_id = :project_id
                and qa.user_id = :user_id
                group by qa.quiz_id
            """),
            {
                "project_id": project_id,
                "user_id": user["id"]
            }
        ).fetchall()

        result = {}
        for r in rows:
            result[str(r[0])] = {
                "attempts": r[1],
                "best_score": r[2],
                "last_score": r[3]
            }
        return {"data": result}
    except Exception as e:
        print(f"Errore stats: {e}")
        return {"data": {}} # Protezione extra: se c'è un errore, ritorna dati vuoti
    finally:
        db.close()

def _build_ask_search_query(question: str, history: Optional[list] = None) -> str:
    search_query = question

    # 🔥 STEP 1 — COSTRUISCI SEARCH QUERY CON HISTORY
    if history:
        last_user_messages = [
            m.get("content")
            for m in history
            if m.get("role") == "user"
        ][-2:]

        if last_user_messages:
            search_query = " ".join(last_user_messages)

    return search_query


def _extract_ask_sources(chunks: list) -> list:
    sources = []
    seen_sources = set()
    for c in chunks:
        document = c.get("document")
        page = c.get("page")
        if not document:
            continue

        source_key = (str(document), str(page) if page is not None else "")
        if source_key in seen_sources:
            continue

        seen_sources.add(source_key)
        source = {
            "document": str(document),
        }
        if page is not None:
            source["page"] = page
        sources.append(source)

    return sources


def _build_ask_context(chunks: list) -> str:
    context_blocks = []

    for c in chunks:
        page = c.get("page")
        source_label = (
            f"DOCUMENT: {c['document']} | PAGE: {page}"
            if page is not None
            else f"DOCUMENT: {c['document']}"
        )
        context_blocks.append(
            f"{source_label}\nCONTENT:\n{c['text'][:600]}"
        )

    return "\n\n---\n\n".join(context_blocks)


def _build_ask_history_text(history: Optional[list] = None) -> str:
    history_text = ""

    if history:
        for msg in history:
            role = msg.get("role")
            content = msg.get("content")

            if not content:
                continue

            if role == "user":
                history_text += f"Student: {content}\n"
            elif role == "assistant":
                history_text += f"Tutor: {content}\n"

    return history_text


def _build_ask_prompt(
    question: str,
    context: str,
    history_text: str,
    expand_search: bool = False,
    has_image: bool = False,
) -> str:
    image_instruction = ""
    if has_image:
        image_instruction = """
        Temporary attached image — visual tutoring rules:
        - The attached image is not the subject of the conversation by itself.
          It is part of the student's study material and temporary context for
          this Ask conversation.
        - Behave as if you are sitting next to the student looking at the same
          textbook page, slide, diagram, table, chart, handwritten note, or
          illustration.
        - If the student's question refers to something visible in the image,
          inspect the image first and start from what is actually visible before
          adding theory.
        - Do not simply describe the image. Teach the student how to read it:
          explain how the visible diagram, labels, arrows, colors, boxes,
          structures, positions, or relationships represent the underlying
          concept.
        - Naturally refer to visual elements when useful, for example: at the
          top, at the bottom, on the left, on the right, in the center, next to
          the label, the highlighted area, this arrow, this box, this color, or
          the connection between these elements.
        - Clearly distinguish what the image explicitly shows, what the image
          simplifies, and any additional theoretical information.
        - If the student asks whether the diagram is correct, simplified, or
          inaccurate, evaluate the diagram itself first. Only then add extra
          theoretical information if it helps explain the simplification.
        - The retrieved project documents remain the primary knowledge source.
          Use the image only as temporary visual context. Keep source citation
          behavior exactly as before.
        - Use a calm university tutor style. Guide attention with phrases such
          as "Notice that...", "Look at...", "You can see...", "This arrow
          indicates...", "This part represents...", or "This diagram
          simplifies..." when appropriate.
        - Never claim the image contains elements that are not actually visible.
          If something cannot be seen or read clearly, say so explicitly.
        - Do not treat the image as indexed project material.
        - Do not imply that the image has been saved, embedded, or added to the
          project taxonomy.
        """

    return f"""
    You are an expert study tutor helping a student understand material deeply.

    IMPORTANT:
    - This is an ongoing conversation.
    - The student may ask follow-up questions.
    - You MUST use previous conversation context to refine and expand your answers.
    - Do NOT restart explanations from scratch if the question is a follow-up.
    - Stay focused on the SAME concept unless the student changes topic.
    - If the Current question contains a quiz question under "Question:",
      identify the language of that quiz question and answer entirely in that
      same language. Do not infer the response language from UI labels or these
      prompt instructions.

    {image_instruction}

    Rules:
    - If relevant info exists, explain it clearly
    - If partial, expand logically using the context
    - Be precise and avoid generic answers
    - When needed, connect the answer to previous messages
    - Use clear paragraphs or bullet points

    Context:
    {context}

    Conversation so far:
    {history_text}

    Current question:
    {question}

    Answer as a tutor helping the student progressively understand the topic.
    """


@cost.operation("ask")
def answer_ask_question(
    project_id: str,
    question: str,
    topics: Optional[List[str]] = None,
    history: Optional[list] = None,
    expand_search: bool = False,
    image_data_url: Optional[str] = None,
    stream: bool = False,
) -> dict:
    print("HISTORY RECEIVED:", history or [])

    search_query = _build_ask_search_query(question, history or [])
    print("SEARCH QUERY:", search_query)

    # 🔥 STEP 2 — USA search_query (NON req.question)
    chunks = search_project_chunks(
        project_id=project_id,
        query=search_query,   # 👈 QUESTA È LA MODIFICA CHIAVE
        topics=topics or [],
        k=12
    )    
    print("CHUNKS FOUND:", len(chunks))
    if chunks:
        print("SAMPLE CHUNK:", chunks[0]["text"][:200])

    sources = _extract_ask_sources(chunks)
    context = _build_ask_context(chunks)
    print("CONTEXT LENGTH:", len(context))
    # 3️⃣ costruzione contesto
    history_text = _build_ask_history_text(history or [])
    prompt = _build_ask_prompt(
        question=question,
        context=context,
        history_text=history_text,
        expand_search=expand_search,
        has_image=bool(image_data_url),
    )

    user_content = prompt
    if image_data_url:
        user_content = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {
                    "url": image_data_url,
                    "detail": "auto",
                },
            },
        ]

    if stream:
        return stream_chat(lambda: cost.call(client.chat.completions.create, cost_feature="ask", cost_suboperation="answer",
            model="gpt-4o-mini", stream=True,
            messages=[{"role": "system", "content": "You are a helpful study tutor."},
                      {"role": "user", "content": user_content}]),
            metadata={"sources": sources, "used_global_knowledge": bool(expand_search),
                      "used_image": bool(image_data_url)})

    # 4️⃣ GPT
    response = cost.call(client.chat.completions.create, cost_feature="ask", cost_suboperation="answer",
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful study tutor."},
            {"role": "user", "content": user_content}
        ]
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": sources,
        "used_global_knowledge": bool(expand_search),
        "used_image": bool(image_data_url),
    }


@app.post("/ask")
async def ask_documents(req: AskRequest, user=Depends(verify_user)):
    db = SessionLocal()
    try:
        _require_owned_project(db, req.project_id, user["id"])
    finally:
        db.close()
    if req.stream:
        return await run_in_threadpool(answer_ask_question,
            project_id=req.project_id, question=req.question, topics=req.topics,
            history=req.history, expand_search=req.expand_search, stream=True)
    return answer_ask_question(
        project_id=req.project_id,
        question=req.question,
        topics=req.topics,
        history=req.history,
        expand_search=bool(getattr(req, 'expand_search', False)),
    )


@app.post("/ask_with_image")
async def ask_documents_with_image(
    project_id: str = Form(...),
    question: str = Form(...),
    topics: str = Form("[]"),
    history: str = Form("[]"),
    expand_search: bool = Form(False),
    stream: bool = Form(False),
    image: UploadFile = File(...),
    user = Depends(verify_user),
):
    db = SessionLocal()
    try:
        _require_owned_project(db, project_id, user["id"])
    finally:
        db.close()
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image")

    image_bytes = await image.read()
    if len(image_bytes) > 8 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image must be 8 MB or smaller")

    try:
        parsed_topics = json.loads(topics or "[]")
        if not isinstance(parsed_topics, list):
            parsed_topics = []
    except Exception:
        parsed_topics = []

    try:
        parsed_history = json.loads(history or "[]")
        if not isinstance(parsed_history, list):
            parsed_history = []
    except Exception:
        parsed_history = []

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    image_data_url = f"data:{image.content_type};base64,{encoded_image}"

    if stream is True:
        return await run_in_threadpool(answer_ask_question,
            project_id=project_id, question=question, topics=parsed_topics,
            history=parsed_history, expand_search=bool(expand_search),
            image_data_url=image_data_url, stream=True)
    return answer_ask_question(
        project_id=project_id,
        question=question,
        topics=parsed_topics,
        history=parsed_history,
        expand_search=bool(expand_search),
        image_data_url=image_data_url,
    )



print("🔥 MODEL FIELDS:", ActiveRecallRequest.__fields__.keys())


# main.py

# main.py

class ActiveRecallQuestionAudioRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4096)


@app.post("/projects/{project_id}/active_recall_question_audio")
@cost.operation("oral_practice")
def active_recall_question_audio(
    project_id: str, req: ActiveRecallQuestionAudioRequest, user=Depends(verify_user)
):
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be blank")
    db = SessionLocal()
    try:
        _require_owned_project(db, project_id, user["id"])
    finally:
        db.close()
    try:
        speech_context = cost.call(client.with_options(timeout=30, max_retries=0).audio.speech.with_streaming_response.create, cost_feature="oral_practice", cost_suboperation="tts",
            model="gpt-4o-mini-tts",
            voice="marin",
            input=req.question,
            instructions=(
                "Read the supplied text exactly, in its original language. "
                "Do not translate, rewrite, answer it, or add commentary. "
                "Use a clear, calm, neutral, natural university oral-exam tone "
                "at a normal pace, without theatrical delivery."
            ),
            response_format="mp3",
        )
        # Open upstream before sending headers so provider errors remain HTTP 502.
        speech = speech_context.__enter__()
        closed = False
        def close_speech():
            nonlocal closed
            if not closed:
                closed = True
                speech_context.__exit__(None, None, None)
        def audio_chunks():
            try:
                yield from speech.iter_bytes(chunk_size=4096)
            finally:
                close_speech()
        return StreamingResponse(audio_chunks(), media_type="audio/mpeg",
                                 background=BackgroundTask(close_speech),
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
    except Exception:
        raise HTTPException(status_code=502, detail="Question audio is temporarily unavailable") from None


@app.post("/projects/{project_id}/active_recall_question")
@cost.operation("oral_practice")
async def active_recall_question(project_id: str, req: ActiveRecallRequest, user = Depends(verify_user)):
    # 1. Normalizzazione stringhe (rimuoviamo ogni dubbio sugli spazi)
    def super_clean(s):
        return re.sub(r'\s+', ' ', str(s).replace('\xa0', ' ')).strip()

    topics = [super_clean(t) for t in (req.topics or []) if t]
    is_full_project = len(topics) == 0

    # 2. ROTAZIONE FORZATA
    # Usiamo l'indice del frontend per pescare il topic
    current_focus = (
        topics[req.index % len(topics)]
        if topics
        else "Full Project"
    )
    
    # Estraiamo la parola chiave (es. da "Block Actions" prendiamo "Block")
    # Questo serve per il matching nel DB se il nome intero è corrotto
    keyword = current_focus.split()[0] if current_focus else ""

    db = SessionLocal()
    
    # 🔥 PRENDI I TOPIC DAL FRONTEND
    topics = req.topics or []

    # 🔥 NORMALIZZA
    topics = [normalize_string(t) for t in topics if t]
    is_full_project = len(topics) == 0

    # 🔥 ROTAZIONE
    if topics:
        current_focus = topics[req.index % len(topics)]
    else:
        current_focus = "Full Project"

    # 🔥 KEYWORD SEMPLICE (prima parola)
    keyword = current_focus.split(" ")[0]

    print("🎯 CURRENT FOCUS:", current_focus)
    print("🔑 KEYWORD:", keyword)
 
    query_text = " ".join(req.topics) if req.topics else "general study content"

    emb = cost.call(client.embeddings.create, cost_feature="oral_practice", cost_suboperation="retrieval",
        model="text-embedding-3-small",
        input=query_text
    )

    query_embedding = emb.data[0].embedding

    active_recall_roles = ensure_project_chunk_roles(
        db,
        project_id,
    )
    db.commit()
    active_recall_teaching_count = sum(
        1
        for role in active_recall_roles
        if is_assignment_eligible_chunk_role(role)
    )
    print(
        "ELIGIBLE TEACHING CHUNKS:",
        active_recall_teaching_count
    )
    print(
        "EXCLUDED CHUNKS:",
        len(active_recall_roles) - active_recall_teaching_count
    )

    if is_full_project:
        rows = db.execute(
            text("""
                SELECT chunk_text, doc_title, page, topic, id
                FROM chunks
                WHERE project_id = :project_id
                AND chunk_role = 'teaching'
                AND chunk_text IS NOT NULL
                AND length(chunk_text) > 100
                ORDER BY embedding <-> CAST(:embedding AS vector)
                LIMIT 12
            """),
            {
                "project_id": project_id,
                "embedding": query_embedding
            }
        ).fetchall()
    else:
        rows = db.execute(
            text("""
                SELECT chunk_text, doc_title, page, topic, id
                FROM chunks
                WHERE project_id = :project_id
                AND chunk_role = 'teaching'
                AND (
                    topic ILIKE :full_focus             -- Esempio: %Block Actions%
                    OR topic ILIKE :keyword_focus       -- Esempio: %Block%
                    OR chunk_text ILIKE :keyword_focus  -- Cerca "Block" nel testo
                )
                ORDER BY embedding <-> CAST(:embedding AS vector)
                LIMIT 12
            """),
            {
                "project_id": project_id,
                "full_focus": f"%{current_focus}%",
                "keyword_focus": f"%{keyword}%",
                "embedding": query_embedding
            }
        ).fetchall()
    db.close()

    # ... (il resto del codice per generare la risposta con GPT)

    if not rows:
        return {"question": "No context found for this topic.", "concept": current_focus}

    # 5. Prepariamo il contesto per GPT
    random.shuffle(rows)
    selected_rows = rows[:5]
    
    context_blocks = []
    for r in selected_rows:
        source_label = (
            f"SOURCE: {r[1]} (Page {r[2]})"
            if r[2] is not None
            else f"SOURCE: {r[1]}"
        )
        block = f"{source_label} | TOPIC: {r[3]}\nCONTENT: {r[0]}"
        context_blocks.append(block)

    context = "\n\n---\n\n".join(context_blocks)

    # 6. Prompt ottimizzato per varietà e precisione
    prompt = f"""
    You are a professional tutor specializing in the Active Recall method.
    TARGET TOPIC: {current_focus}
    
    CONTEXT MATERIAL:
    {context}

    STRICT RULES:
    1. Focus ONLY on "{current_focus}".
    2. Generate an open-ended question that requires reasoning (e.g., "How does...", "Why...", "What is the relationship...").
    3. Avoid simple "What is X?" definitions.
    4. Use ONLY the provided context.
    5. The response MUST be a valid JSON object.
    6. The question MUST be written entirely in {req.language}.
    7. Do not switch language under any circumstance.

    JSON FORMAT:
    {{
    "question": "...",
    "concept": "{current_focus}",
    "difficulty": "medium",
    "source_document": "...",
    "source_page": "Page number or null when unavailable"
    }}
    """

    # 7. Chiamata a OpenAI con parametri di varietà (Temperature e Penalty)
    response = cost.call(client.chat.completions.create, cost_feature="oral_practice", cost_suboperation="question",
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You generate unique active recall questions. Never repeat the same question structure twice."},
            {"role": "user", "content": f"{prompt}\n\nSeed for variety: {time.time()}"}
        ],
        temperature=0.9,       # Aumenta la creatività
        presence_penalty=0.6,  # Evita di ripetere gli stessi concetti
        frequency_penalty=0.3, # Evita di usare le stesse parole
        response_format={ "type": "json_object" }
    )

    content = response.choices[0].message.content.strip()
    
    try:
        data = json.loads(content)
    except:
        # Fallback in caso di errore JSON
        data = {"question": f"Explain a key mechanism of {current_focus} based on the text.", "concept": current_focus}
    
    data["source_chunk_ids"] = [str(r[4]) for r in selected_rows]
    return data

from typing import Optional

class ActiveRecallEvaluateRequest(BaseModel):
    project_id: Optional[str] = None
    source_chunk_ids: list[str] = []
    language: str = "English"
    stream: bool = False
    question: str
    student_answer: str
    history: Optional[list[str]] = None

@app.post("/generate_recovery_flashcards")
@cost.operation("flashcards")
async def generate_recovery_flashcards(req: dict):
    data = req if isinstance(req, dict) else await req.json()

    topics = data.get("topics", [])

    project_id = data.get("project_id")

    print("🧠 RECOVERY TOPICS:", topics)

    db = SessionLocal()
    recovery_roles = ensure_project_chunk_roles(
        db,
        project_id,
    )
    db.commit()
    recovery_teaching_count = sum(
        1
        for role in recovery_roles
        if is_assignment_eligible_chunk_role(role)
    )
    print(
        "ELIGIBLE TEACHING CHUNKS:",
        recovery_teaching_count
    )
    print(
        "EXCLUDED CHUNKS:",
        len(recovery_roles) - recovery_teaching_count
    )

    # prendi chunk random ma piccoli (focus)
    if topics and len(topics) > 0:
        rows = db.execute(
            text("""
                select chunk_text
                from chunks
                where project_id = :project_id
                and chunk_role = 'teaching'
                and topic = :topic
                order by random()
                limit 5
            """),
            {
                "project_id": project_id,
                "topic": topics[0]
            }
        ).fetchall()

        # fallback se non trova chunk con quel topic
        if not rows:
            rows = db.execute(
                text("""
                    select chunk_text
                    from chunks
                    where project_id = :project_id
                    and chunk_role = 'teaching'
                    order by random()
                    limit 5
                """),
                {"project_id": project_id}
            ).fetchall()

    else:
        rows = db.execute(
            text("""
                select chunk_text
                from chunks
                where project_id = :project_id
                and chunk_role = 'teaching'
                order by random()
                limit 5
            """),
            {"project_id": project_id}
        ).fetchall()

    db.close()

    context = "\n\n".join([r[0][:300] for r in rows])

    prompt = f"""
Generate 3 recovery flashcards.

Rules:
- Focus on reinforcing misunderstood concepts
- Keep them simple and clear
- No duplicates
- Use ONLY provided material

Return JSON:

[
  {{
    "question": "...",
    "answer": "..."
  }}
]

Material:
{context}
"""

    response = cost.call(client.chat.completions.create, cost_feature="flashcards", cost_suboperation="recovery",
        model="gpt-4o-mini",
        temperature=0.5,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    content = response.choices[0].message.content
    content = content.replace("```json","").replace("```","").strip()

    try:
        return {"flashcards": json.loads(content)}
    except:
        return {"flashcards": []}

@app.get("/projects/{project_id}/flashcards_detailed_stats")
async def get_flashcards_detailed_stats(project_id: str, user = Depends(verify_user)):
    db = SessionLocal()
    try:
        # Recupera il conteggio delle flashcard raggruppate per topic e difficoltà
        rows = db.execute(
            text("""
                SELECT LOWER(TRIM(topic)), difficulty, COUNT(*) as count
                FROM flashcards
                WHERE project_id = :project_id
                GROUP BY topic, difficulty
            """),
            {"project_id": project_id}
        ).fetchall()

        stats = {}
        for row in rows:
            topic = row[0] or "General"
            diff = row[1] or "unseen" # Se non sono state ancora studiate
            count = row[2]

            if topic not in stats:
                stats[topic] = {"wrong": 0, "hard": 0, "good": 0, "easy": 0, "total": 0}
            
            # Mapping delle chiavi per il frontend
            if diff == "wrong": stats[topic]["wrong"] += count
            elif diff == "hard": stats[topic]["hard"] += count
            elif diff == "good": stats[topic]["good"] += count
            elif diff == "easy": stats[topic]["easy"] += count
            
            stats[topic]["total"] += count

        return stats
    finally:
        db.close()

@app.post("/active_recall_evaluate")
@cost.operation("oral_practice")
async def active_recall_evaluate(req: ActiveRecallEvaluateRequest, user = Depends(verify_user)):
    sources = []
    if req.project_id:
        db = SessionLocal()
        try:
            owner = db.execute(text("select id from projects where id = :pid and user_id = :uid"),
                {"pid": req.project_id, "uid": user['id']}).first()
            if not owner:
                raise HTTPException(status_code=404, detail="Project not found")
            if req.source_chunk_ids:
                rows = db.execute(text("""select chunk_text, doc_title, page from chunks
                    where project_id = :pid and cast(id as text) in :ids
                    and chunk_role = 'teaching'""").bindparams(bindparam('ids', expanding=True)),
                    {"pid": req.project_id, "ids": req.source_chunk_ids[:12]}).fetchall()
                sources = [{"text": r[0], "document": r[1], "page": r[2]} for r in rows]
        finally:
            db.close()
    prompt = oral_prompt(req.question, req.student_answer, req.history or [], sources, req.language)
    kwargs = dict(model="gpt-4o-mini", temperature=0.1, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": prompt}])
    if req.stream:
        return stream_chat(lambda: cost.call(client.chat.completions.create,
            cost_feature="oral_practice", cost_suboperation="evaluation", stream=True, **kwargs),
            structured=True, validate=normalize_oral_response)
    response = cost.call(client.chat.completions.create,
        cost_feature="oral_practice", cost_suboperation="evaluation", **kwargs)
    try:
        return normalize_oral_response(json.loads(response.choices[0].message.content))
    except (ValueError, TypeError):
        raise HTTPException(status_code=502, detail="Evaluation unavailable. Please try again.")

# ======================
# STUDY SESSION
# ======================

@app.get("/projects/{project_id}/study_session")
@cost.operation("study_session")
async def study_session(
    project_id: str,
    topics: str = None,
    user = Depends(verify_user)
):
    
    def normalize(t):
        return t.lower().replace(" ", "")

    topics_list = [t.strip() for t in topics.split(",")] if topics else []

    print("🎯 RAW TOPICS:", topics_list)

    print("🚨 RAW TOPICS STRING:", topics)

    topics_list = topics.split(",") if topics else []

    print("🎯 TOPICS LIST:", topics_list)

    # 🔥 fallback per compatibilità col codice esistente
    topic = topics_list[0] if topics_list else None

    # 🔥 NORMALIZZA
    topics_list = list(set(topics_list))

    print("🎯 CLEAN TOPICS:", topics_list)
   
    db = SessionLocal()

    # ======================
    # DETECT WEAK TOPICS
    # ======================

    weak_topic_rows = db.execute(
        text("""
            select 
                qq.topic,
                sum(case when qa.is_correct then 1 else 0 end) as correct,
                count(*) as total,
                sum(case when qa.is_correct then 1 else 0 end)::float / count(*) as accuracy
            from quiz_answers qa
            join quiz_questions qq on qa.question_id = qq.id
            join quizzes q on qq.quiz_id = q.id
            where q.project_id = :project_id
            group by qq.topic
            order by accuracy asc
            limit 5
        """),
        {"project_id": project_id}
    ).fetchall()
    print("🔥 WEAK DEBUG topic_rows:", weak_topic_rows)
    weak_topics = [r[0] for r in weak_topic_rows if r[0]]

    # ======================
    # GENERATE FLASHCARDS
    # ======================

    scope = resolve_learning_scope(
        project_id=project_id,
        # topic_ids=topic_ids,
        limit=30
    )

    context_chunks = scope["chunks"]

    # fallback globale
    if not context_chunks:

        print("⚠️ NO CHUNKS FOUND → GLOBAL FALLBACK")

        scope = resolve_learning_scope(
            project_id=project_id,
            topic_ids=[],
            limit=30
        )

        context_chunks = scope["chunks"]

    # 🔥 funzione per pulire topic
    def clean(t):
        return " ".join(t.split()) if t else t

    # 🔥 estrai topic dai chunk
    chunk_topics = list(dict.fromkeys([
        clean(c.get("topic")) for c in context_chunks if c.get("topic")
    ]))

    context_blocks = []

    for c in context_chunks:
        context_blocks.append(f"""
    TOPIC: {c.get("topic")}

    CONTENT:
    {c.get("text", "")[:400]}
    """)

    context_text = "\n\n---\n\n".join(context_blocks)
    weak_topics_text = ", ".join(weak_topics) if weak_topics else "important concepts"

    prompt = f"""
    You are a strict study tutor generating flashcards for a focused study session.

    FOCUS TOPIC:
    {", ".join(topics_list) if topics_list else "GENERAL"}

    CRITICAL RULE:
    - "You MUST generate flashcards ONLY about these topics: \"{", ".join(topics_list) if topics_list else "GENERAL"}\""
    Each flashcard MUST include the topic it comes from.
    The topic MUST be exactly one of the topics written in the material.
    - Even if other topics appear, IGNORE them
    - If a chunk is not related to this topic, DO NOT use it
    Generate EXACTLY 15 flashcards.
    Focus especially on these weak topics:
    {weak_topics_text}

    Rules:
    - Use ONLY the provided material
    - Do NOT use external knowledge
    - Do NOT invent information
    - Each flashcard must cover a DIFFERENT concept
    - Avoid similar or repeated questions
    - Prefer "why", "how", "what happens if"
    - Avoid simple definitions unless necessary

    Difficulty:
    - easy → direct recall
    - medium → explanation or relation
    - hard → reasoning or consequences

    Return ONLY JSON:

    [
    {{
        "question": "...",
        "answer": "..."
        "topic": "..."
    }}
    ]

    Material:
    {context_text}
    """

    response = cost.call(client.chat.completions.create, cost_feature="study_session", cost_suboperation="cards",
        model="gpt-4o-mini",
        temperature=0.7,
        messages=[
            {"role": "system", "content": "Generate study session flashcards."},
            {"role": "user", "content": prompt}
        ]
    )

    content = response.choices[0].message.content.strip()
    content = content.replace("```json", "").replace("```", "").strip()

    try:
        generated_cards = json.loads(content)

        if not isinstance(generated_cards, list):
            generated_cards = []

        seen = set()
        unique_cards = []

        for c in generated_cards:
            q = c.get("question", "").strip().lower()

            if q and q not in seen:
                seen.add(q)
                unique_cards.append(c)

        generated_cards = unique_cards[:15]

    except Exception as e:
        print("❌ STUDY SESSION FLASHCARDS JSON ERROR:", e)
        print("RAW GPT OUTPUT:", content)
        generated_cards = []
    
    if not isinstance(generated_cards, list):
        generated_cards = []

    flashcards = []

    for c in generated_cards:

        flashcard_id = str(uuid.uuid4())
        assigned_topic = chunk_topics[len(flashcards) % len(chunk_topics)] if chunk_topics else topic

        db.execute(
            text("""
                insert into flashcards
                (id, project_id, user_id, question, answer, topic)
                values
                (:id, :project_id, :user_id, :question, :answer, :topic)
            """),
            {
                "id": flashcard_id,
                "project_id": project_id,
                "user_id": user["id"],
                "question": c.get("question"),
                "answer": c.get("answer"),
                "topic": assigned_topic
            }
        )

        flashcards.append({
            "id": flashcard_id,
            "question": c.get("question"),
            "answer": c.get("answer"),
            "topic": assigned_topic
        })
        print("🧠 FINAL FLASHCARD TOPICS:", [f["topic"] for f in flashcards])
    db.commit()

    # ======================
    # ADAPTIVE QUIZ CONFIG
    # ======================

    avg_accuracy_row = db.execute(
        text("""
            select avg(
                case when qa.is_correct then 1 else 0 end
            )
            from quiz_answers qa
            join quiz_questions qq on qa.question_id = qq.id
            join quizzes q on qq.quiz_id = q.id
            where q.project_id = :project_id
        """),
        {"project_id": project_id}
    ).fetchone()

    avg_accuracy = avg_accuracy_row[0] if avg_accuracy_row and avg_accuracy_row[0] else 0.5

    if avg_accuracy < 0.5:
        quiz_questions = 15
    elif avg_accuracy < 0.8:
        quiz_questions = 20
    else:
        quiz_questions = 25

    db.close()

    return {
        "flashcards": flashcards,
        "recall_topics": weak_topics,
        "quiz": {
            "num_questions": quiz_questions,
            "difficulty": "medium",
            "focus_topics": weak_topics
        }
    }
@app.delete("/projects/{project_id}/documents/{doc_title}")
def delete_document(project_id: str, doc_title: str, user=Depends(verify_user)):
    """ID-first deletion, with unambiguous title compatibility for older clients."""
    db = SessionLocal()
    try:
        _require_owned_project(db, project_id, user["id"])
        rows = db.execute(text("select id, module_id from documents where project_id=:p and cast(id as text)=:value"),
                          {"p": project_id, "value": doc_title}).fetchall()
        if not rows:
            rows = db.execute(text("select id, module_id from documents where project_id=:p and title=:value"),
                              {"p": project_id, "value": doc_title}).fetchall()
        if not rows:
            raise HTTPException(404, "Document not found")
        if len(rows) != 1:
            raise HTTPException(409, "Use a document ID for repeated filenames")
        document_id, module_id = rows[0]
        _lock_taxonomy_scope(db, project_id, module_id, document_id, require_editable=True)
        params = {"p": project_id, "d": document_id}
        shared = db.execute(text("""select 1 from topic_chunks tc
            join chunks c on c.id=tc.chunk_id join topics t on t.id=tc.topic_id
            where c.project_id=:p and c.document_id=:d
              and (t.document_id is null or t.document_id<>:d) limit 1"""), params).fetchone()
        legacy = db.execute(text("""select 1 from documents d where d.id=:d
            and d.taxonomy_status is null and exists
            (select 1 from topics t where t.project_id=:p and t.document_id is null
              and (t.module_id=d.module_id or (t.module_id is null and d.module_id is null)))"""), params).fetchone()
        if shared or legacy:
            raise HTTPException(409, "Document supports a legacy or shared taxonomy and cannot be deleted safely")
        replace_document_taxonomy(db, project_id, document_id)
        db.execute(text("delete from chunks where project_id=:p and document_id=:d"), params)
        db.execute(text("delete from documents where project_id=:p and id=:d"), params)
        refresh_taxonomy_status(db, project_id, module_id)
        db.commit()
        return {"status": "deleted", "document_id": str(document_id)}
    except ValueError as error:
        db.rollback()
        raise HTTPException(409, str(error)) from error
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@app.post("/projects/{project_id}/documents/{document_id}/taxonomy/retry")
def retry_document_taxonomy(project_id: str, document_id: str, background_tasks: BackgroundTasks,
                            user=Depends(verify_user)):
    db = SessionLocal()
    try:
        _require_owned_project(db, project_id, user["id"])
        row = db.execute(text("select module_id, title from documents where project_id=:p and id=:d"),
                         {"p": project_id, "d": document_id}).fetchone()
        if not row:
            raise HTTPException(404, "Document not found")
        _lock_taxonomy_scope(db, project_id, row[0], document_id, require_editable=True)
        status = db.execute(text("select taxonomy_status from documents where id=:d"), {"d": document_id}).scalar()
        if status not in ('failed', 'queued', 'building'):
            raise HTTPException(409, "Only failed or interrupted document processing can be retried")
        if not db.execute(text("select id from chunks where project_id=:p and document_id=:d limit 1"),
                          {"p": project_id, "d": document_id}).fetchone():
            raise HTTPException(409, "Document has no acquired source chunks")
        run_id = str(uuid.uuid4())
        db.execute(text("update documents set taxonomy_status='queued', taxonomy_run_id=:run where id=:d"),
                   {"d": document_id, "run": run_id})
        refresh_taxonomy_status(db, project_id, row[0])
        db.commit()
        background_tasks.add_task(process_topics_task, project_id, document_id=document_id,
            document_title=row[1], module_id=row[0], mark_project_completed=False, expected_run_id=run_id)
        return {"document_id": document_id, "taxonomy_status": "queued"}
    except ValueError as error:
        db.rollback()
        raise HTTPException(409, str(error)) from error
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

# Category-only workflow: separate preview and explicitly approved application.
class CategoryOrganizationApplyRequest(BaseModel):
    preview_id: str
    approved: bool = False


@app.post('/projects/{project_id}/documents/{document_id}/category-organization/preview')
def preview_document_categories(project_id: str, document_id: str, user=Depends(verify_user)):
    from category_reorganization import preview
    db = SessionLocal()
    try:
        def request(prompt, stage):
            response = cost.call(client.with_options(max_retries=0).chat.completions.create,
                cost_feature='taxonomy', cost_suboperation=stage, model='gpt-4o-mini', timeout=240,
                messages=[{'role':'user','content':prompt}], response_format={'type':'json_object'})
            if response.choices[0].finish_reason != 'stop':
                raise ValueError('Category organization response did not finish')
            return parse_organization_response(response.choices[0].message.content)
        return preview(db, user['id'], project_id, document_id, _require_owned_project,
                       _lock_taxonomy_scope, _get_study_module_organization_metadata, request)
    except ValueError as error:
        raise HTTPException(409, str(error))
    finally:
        db.close()


@app.post('/projects/{project_id}/documents/{document_id}/category-organization/apply')
def apply_document_categories(project_id: str, document_id: str,
                              data: CategoryOrganizationApplyRequest, user=Depends(verify_user)):
    from category_reorganization import apply
    db = SessionLocal()
    try:
        return apply(db, user['id'], project_id, document_id, data.preview_id, data.approved,
                     _require_owned_project, _lock_taxonomy_scope, _get_study_module_organization_metadata)
    except ValueError as error:
        raise HTTPException(409, str(error))
    finally:
        db.close()
