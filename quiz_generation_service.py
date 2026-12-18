from generation_failures import raise_if_quota_exhausted
"""Quiz generation and final preparation, without publishing an activity.

Prompt/validation logic is extracted unchanged from the existing route. Runtime
collaborators are explicit; importing this module does not import main or open a DB.
The caller owns the read session and any subsequent persistence transaction.
"""
import asyncio
import json
import random
import time
from dataclasses import dataclass
from typing import Any
from fastapi import HTTPException
from sqlalchemy import text, bindparam
import ai_cost_test as cost
from topic_generation_coverage import (load_generation_coverage, plan_topic_slots,
    missing_topic_groups, record_topic_round, reassign_failed_slots)
from quiz_reasoning import (evaluate_reasoning_evidence, reasoning_evidence_instructions,
    evidence_catalog, resolve_evidence_references, reasoning_response_format, reference_evidence_instructions)
from quiz_options import resolve_correct_answer
from quiz_preparation import prepare_quiz_questions

@dataclass(frozen=True)
class QuizGenerationDependencies:
    client: Any
    resolve_learning_scope: Any
    normalize_string: Any
    LOW_QUALITY_PATTERNS: Any
    HARD_ACCEPTED_DIAGNOSTIC_SAMPLE_SIZE: Any
    evaluate_hard_question_reasoning: Any
    build_hard_generation_metrics: Any
    build_hard_question_diagnostic_sample: Any
    render_hard_context_specification: Any
    render_hard_exam_formats: Any
    render_hard_quiz_specification: Any
    resolve_quiz_question_topic: Any
    validate_quiz_requested_count: Any

@dataclass
class PreparedQuiz:
    generation_id: str
    questions: list
    diagnostics: Any = None
    started_at: float = 0.0
    preparation_started_at: float = 0.0

async def prepare_quiz(project_id, req, user, db, dependencies, generation_id, plan_override=None, excluded_questions=(), allow_reassignment=False, allow_partial=False):
    client = dependencies.client
    resolve_learning_scope = dependencies.resolve_learning_scope
    normalize_string = dependencies.normalize_string
    LOW_QUALITY_PATTERNS = dependencies.LOW_QUALITY_PATTERNS
    HARD_ACCEPTED_DIAGNOSTIC_SAMPLE_SIZE = dependencies.HARD_ACCEPTED_DIAGNOSTIC_SAMPLE_SIZE
    evaluate_hard_question_reasoning = dependencies.evaluate_hard_question_reasoning
    build_hard_generation_metrics = dependencies.build_hard_generation_metrics
    build_hard_question_diagnostic_sample = dependencies.build_hard_question_diagnostic_sample
    render_hard_context_specification = dependencies.render_hard_context_specification
    render_hard_exam_formats = dependencies.render_hard_exam_formats
    render_hard_quiz_specification = dependencies.render_hard_quiz_specification
    resolve_quiz_question_topic = dependencies.resolve_quiz_question_topic
    validate_quiz_requested_count = dependencies.validate_quiz_requested_count
    diagnostics = None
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
        raise HTTPException(status_code=403, detail="Access denied")

    project_name = project[1]
    quiz_id = generation_id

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
        cost.outcome("failed")
        raise HTTPException(status_code=422, detail="Not enough usable study material in the selected categories.")

        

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

            raise_if_quota_exhausted(e)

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
            raise_if_quota_exhausted(e)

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

                raise_if_quota_exhausted(explanation_error)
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

                    # Retain validated evidence for inventory; the HTTP presenter
                    # removes internal metadata from the student response.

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
           

                raise_if_quota_exhausted(e)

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

    coverage_plan = plan_override if plan_override is not None else plan_topic_slots(scope['topics'], req.num_questions, coverage, req.question_style)
    if not coverage_plan:
        raise HTTPException(status_code=422, detail="Not enough usable study material in the selected categories. Select more categories or request fewer flashcards.")
    print("QUIZ_TOPIC_PLAN", json.dumps(coverage_plan))
    coverage_gate = asyncio.Semaphore(3)
    quota_exhausted = asyncio.Event()

    async def generate_topic_group(slots, phase="initial", accepted=()):
        target = slots[0]
        pool = [c for c in retrieved_chunks if c.get('topic_id') == target['topic_id']]
        async with coverage_gate:
            if quota_exhausted.is_set():
                from generation_failures import ProviderQuotaExhausted
                raise ProviderQuotaExhausted()
            try:
                questions = await generate_batch(len(slots), target['style'], phase=phase,
                    accepted_questions=tuple(excluded_questions)+tuple(accepted), rejection_feedback=tuple(refill_rejections), source_chunks=pool)
            except Exception as error:
                from generation_failures import ProviderQuotaExhausted
                try:
                    raise_if_quota_exhausted(error)
                except ProviderQuotaExhausted:
                    quota_exhausted.set()
                    raise
                raise
        assigned = []
        for question, slot in zip(questions, slots):
            question['topic'] = target['topic']
            question['topic_id'] = target['topic_id']
            question['actual_style'] = target['style']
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
            raise_if_quota_exhausted(batch)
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

    seen_questions = {" ".join(q.get("question", "").strip().lower().split()[:8]) for q in excluded_questions}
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

        changes = [] if plan_override is not None and not allow_reassignment else reassign_failed_slots(coverage_plan, all_questions, scope['topics'], coverage, topic_failures)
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
                raise_if_quota_exhausted(result)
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
        diagnostics = (hard_generation_metrics, hard_rejection_samples + hard_accepted_samples)

    # Only inventory background batches may finish below their target.
    # Every returned question still passes the same final preparation.
    preparation_count = len(all_questions) if allow_partial and 0 < len(all_questions) <= req.num_questions else req.num_questions
    try:
        validate_quiz_requested_count(
            preparation_count,
            all_questions,
        )
    except ValueError as incomplete_quiz_error:
        print(
            "❌ QUIZ REQUESTED-COUNT INVARIANT FAILED:",
            str(incomplete_quiz_error)
        )
        failure = HTTPException(
            status_code=503,
            detail=(
                "Unable to generate the requested number of "
                "quality-approved questions. No partial quiz was saved."
            ),
        )
        failure.generation_diagnostics = diagnostics
        raise failure

    log_quiz_phase("final_validation")

    preparation_started = time.monotonic()
    async def repair_explanation(question):
        started = time.monotonic()
        try:
            return await generate_missing_explanation(question)
        finally:
            print("QUIZ_EXPLANATION_TIMING", json.dumps({"project_id": project_id,
                "seconds": round(time.monotonic() - started, 3)}))
    all_questions = await prepare_quiz_questions(all_questions, preparation_count, repair_explanation)
    print("QUIZ_SAVE_TIMING", json.dumps({"project_id": project_id, "quiz_id": str(quiz_id),
        "phase": "preparation_including_explanation_repair", "seconds": round(time.monotonic() - preparation_started, 3)}))
    return PreparedQuiz(quiz_id, all_questions, diagnostics, quiz_monotonic_start, preparation_started)
