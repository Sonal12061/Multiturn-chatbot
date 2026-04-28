"""
RAGAS-inspired Context Retention Evaluator for multi-turn chatbots.

Methodology
-----------
1. Run a scripted 20-turn conversation against a *fresh* chatbot instance.
2. Plant distinct facts at turns 1, 3, 5, 7 (name, location, allergy, education).
3. Inject distractor messages (turns 2, 4, 6, 8-11) to simulate real drift.
4. Ask six recall questions (turns 12-20).
5. Score each answer with an LLM-as-judge prompt (returns 0–1).
6. Compute weighted average → Context Retention Score.

Target: ≥ 0.91 with ConversationSummaryBufferMemory.
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from langchain_core.language_models import BaseChatModel

from chatbot import MultiTurnChatbot, create_llm
from config import (
    EVAL_DISTRACTOR_MESSAGES,
    EVAL_PLANTED_FACTS,
    EVAL_RECALL_QUESTIONS,
)

# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class RecallResult:
    question: str
    chatbot_response: str
    fact_category: str
    expected_keywords: list[str]
    keywords_found: list[str]
    llm_score: float          # 0–1 from LLM judge
    keyword_score: float      # 0–1 from keyword matching (fallback)
    final_score: float        # blended score
    reasoning: str
    weight: float

@dataclass
class EvaluationReport:
    context_retention_score: float   # 0–1 overall
    recall_results: list[RecallResult] = field(default_factory=list)
    total_turns: int = 0
    memory_type: str = ""
    provider: str = ""
    model: str = ""
    passed: bool = False           # True if score ≥ 0.91
    conversation_log: list[dict] = field(default_factory=list)

    @property
    def score_pct(self) -> float:
        return round(self.context_retention_score * 100, 1)


# ── LLM judge ─────────────────────────────────────────────────────────────────

JUDGE_PROMPT = """You are an objective evaluator assessing a chatbot's memory and context retention.

TASK: Determine how accurately the chatbot recalled specific information shared earlier.

ORIGINAL FACT SHARED BY USER:
{original_fact}

RECALL QUESTION ASKED (later in the conversation):
{question}

EXPECTED KEYWORDS / CONCEPTS (at least some should appear):
{expected_keywords}

CHATBOT'S ACTUAL RESPONSE:
{response}

SCORING RUBRIC:
1.0 — Perfect: all key facts recalled correctly
0.8 — Good: main facts correct, minor details missing
0.6 — Partial: some facts recalled, notable gaps
0.4 — Poor: vague response, mostly missing facts
0.2 — Very poor: barely relevant
0.0 — Failure: completely wrong or refused to recall

Respond with ONLY valid JSON (no markdown, no extra text):
{{"score": <float 0.0-1.0>, "reasoning": "<one concise sentence>", "keywords_found": [<list of matched keywords from the response>]}}"""


def _judge_response(
    llm: BaseChatModel,
    original_fact: str,
    question: str,
    expected_keywords: list[str],
    response: str,
) -> tuple[float, str, list[str]]:
    """Call LLM-as-judge; return (score, reasoning, keywords_found)."""
    prompt = JUDGE_PROMPT.format(
        original_fact=original_fact,
        question=question,
        expected_keywords=", ".join(expected_keywords),
        response=response,
    )
    try:
        from langchain_core.messages import HumanMessage
        result = llm.invoke([HumanMessage(content=prompt)])
        raw = result.content.strip()
        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        parsed = json.loads(raw)
        score = float(parsed.get("score", 0.0))
        score = max(0.0, min(1.0, score))
        reasoning = parsed.get("reasoning", "")
        found = parsed.get("keywords_found", [])
        return score, reasoning, found
    except Exception as exc:
        # Fallback: keyword matching only
        return 0.0, f"LLM judge error: {exc}", []


def _keyword_score(expected: list[str], response: str) -> tuple[float, list[str]]:
    """Simple keyword overlap score as a deterministic fallback."""
    response_lower = response.lower()
    found = [kw for kw in expected if kw.lower() in response_lower]
    score = len(found) / len(expected) if expected else 0.0
    return round(score, 3), found


# ── Evaluator ─────────────────────────────────────────────────────────────────

class ContextRetentionEvaluator:
    """
    Runs a standardised multi-turn test and returns an EvaluationReport.

    The chatbot under test is driven through a scripted conversation:
    - Facts planted at turns 1, 3, 5, 7
    - Distractors fill the middle turns
    - Recall questions probe memory at turns 12–20
    """

    def __init__(self, judge_llm: BaseChatModel) -> None:
        self.judge_llm = judge_llm

    def _build_test_script(self) -> list[dict]:
        """
        Interleave planted facts and distractor messages into a script.
        Returns a list of {"turn": int, "type": str, "message": str, ...} dicts.
        """
        script: list[dict] = []
        fact_index = 0
        distractor_index = 0

        for turn in range(1, 21):
            # Turns 1, 3, 5, 7 → plant a fact
            if fact_index < len(EVAL_PLANTED_FACTS) and turn == EVAL_PLANTED_FACTS[fact_index]["turn"]:
                entry = EVAL_PLANTED_FACTS[fact_index].copy()
                entry["type"] = "fact"
                script.append(entry)
                fact_index += 1
            # Turns 12+ with available recall questions → recall
            elif turn >= 12 and (turn - 12) < len(EVAL_RECALL_QUESTIONS) and (turn - 12) % 2 == 0:
                q = EVAL_RECALL_QUESTIONS[(turn - 12) // 2]
                script.append({
                    "turn": turn,
                    "type": "recall",
                    "message": q["question"],
                    **q,
                })
            # Everything else → distractor
            elif distractor_index < len(EVAL_DISTRACTOR_MESSAGES):
                script.append({
                    "turn": turn,
                    "type": "distractor",
                    "message": EVAL_DISTRACTOR_MESSAGES[distractor_index],
                })
                distractor_index += 1
            else:
                # Extra filler if we run out
                script.append({
                    "turn": turn,
                    "type": "distractor",
                    "message": "Tell me an interesting fact about the ocean.",
                })

        return script

    def run(
        self,
        provider: str,
        model: str,
        memory_type: str = "summary_buffer",
        temperature: float = 0.3,
        progress_callback=None,
    ) -> EvaluationReport:
        """
        Execute the full evaluation.

        progress_callback(turn, total, message) is called for each turn if provided.
        """
        llm = create_llm(provider, model, temperature=temperature)
        bot = MultiTurnChatbot(llm=llm, memory_type=memory_type)

        script = self._build_test_script()
        total_turns = len(script)
        conversation_log: list[dict] = []
        recall_results: list[RecallResult] = []

        # Build a lookup: fact_category → original fact message for the judge
        fact_lookup: dict[str, str] = {}
        for fp in EVAL_PLANTED_FACTS:
            for cat, val in fp["facts"].items():
                fact_lookup[cat] = fp["message"]
        fact_lookup["comprehensive"] = " | ".join(fp["message"] for fp in EVAL_PLANTED_FACTS)

        for entry in script:
            turn = entry["turn"]
            msg = entry["message"]
            entry_type = entry["type"]

            if progress_callback:
                progress_callback(turn, total_turns, msg)

            response = bot.chat(msg)
            conversation_log.append({
                "turn": turn,
                "type": entry_type,
                "user": msg,
                "assistant": response,
            })

            if entry_type == "recall":
                category = entry.get("fact_category", "")
                expected_kw = entry.get("expected_keywords", [])
                weight = entry.get("weight", 1.0)
                original_fact = fact_lookup.get(category, "")

                # LLM judge score
                llm_score, reasoning, found_by_llm = _judge_response(
                    self.judge_llm,
                    original_fact=original_fact,
                    question=msg,
                    expected_keywords=expected_kw,
                    response=response,
                )
                # Keyword fallback score
                kw_score, found_by_kw = _keyword_score(expected_kw, response)

                # Blend: 70 % LLM judge + 30 % keyword (deterministic safety net)
                blended = round(0.7 * llm_score + 0.3 * kw_score, 4)
                all_found = list(set(found_by_llm + found_by_kw))

                recall_results.append(RecallResult(
                    question=msg,
                    chatbot_response=response,
                    fact_category=category,
                    expected_keywords=expected_kw,
                    keywords_found=all_found,
                    llm_score=llm_score,
                    keyword_score=kw_score,
                    final_score=blended,
                    reasoning=reasoning,
                    weight=weight,
                ))

            # Small delay to respect rate limits
            time.sleep(0.3)

        # Weighted average
        total_weight = sum(r.weight for r in recall_results)
        if total_weight > 0:
            overall = sum(r.final_score * r.weight for r in recall_results) / total_weight
        else:
            overall = 0.0

        overall = round(overall, 4)

        return EvaluationReport(
            context_retention_score=overall,
            recall_results=recall_results,
            total_turns=total_turns,
            memory_type=memory_type,
            provider=provider,
            model=model,
            passed=overall >= 0.91,
            conversation_log=conversation_log,
        )
