from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from llm import LLMNotConfiguredError, ask_llm, has_api_key


@dataclass
class EvaluationReport:
    """Evaluation grading criteria score breakdown.

    - simplicity_score: 0.0 to 1.0 (readability, clarity, human-friendly formatting)
    - feature_score:
        * 1.0: all expected contents/features present
        * 0.8: minor detail or citation missing (-0.20)
        * 0.6: moderate feature/section missing (-0.40)
        * 0.2 or less: major components or answers missing (-0.80)
    - overall_score: composite score
    - missing_items: list of missing components
    - deductions: list of specific points dropped and reasons
    - feedback: concrete evaluation notes
    - best_iteration: the loop iteration that yielded the highest score
    """
    simplicity_score: float = 0.0
    feature_score: float = 0.0
    overall_score: float = 0.0
    missing_items: list[str] = field(default_factory=list)
    deductions: list[str] = field(default_factory=list)
    feedback: str = ""
    best_iteration: int = 1

    def passes(self, threshold: float = 0.9) -> bool:
        return self.overall_score >= threshold


@dataclass
class LoopIterationRecord:
    iteration: int
    draft_response: str
    evaluation: EvaluationReport
    planning_instructions: str = ""


# ============================================================================
# Response Sanitizer: Removes accidental raw JSON / Plotly / Code blocks
# ============================================================================

def sanitize_response_text(text: str) -> str:
    """Removes accidental raw Plotly/JSON code blocks, pseudo-Mermaid code,

    or raw code dictionaries from user-facing text.
    """
    if not text:
        return ""

    # 1. Remove markdown code fences with json containing "data": [ or "layout": or "type":
    text = re.sub(
        r"```(?:json)?\s*\{[\s\S]*?(?:\"data\":|\"layout\":|\"type\":)[\s\S]*?\}\s*```",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # 2. Remove bare JSON objects containing "data": [ ... ]
    text = re.sub(
        r"\{\s*\"data\":\s*\[[\s\S]*?\}\s*\}",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # 3. Remove trailing json block
    text = re.sub(
        r"\{\s*\"data\":[\s\S]*?\}\s*$",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # 4. Remove dangling chart intro headers or instructions when raw code followed them
    text = re.sub(
        r"(?:###|##|\*\*|📈)?\s*(?:Interactive Trend Chart|Visual Overview|30‑Day Price Trend \(Line Chart\)|Line Chart|Plotly Chart)[\s\S]*?(?:render the chart automatically\.\)?|automatically\.\)?|below:?)\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # 5. Remove broken pseudo-mermaid lines
    text = re.sub(
        r"(?:```(?:mermaid)?\s*)?line\s*\n\s*title[\s\S]*?(?:```|\n\n)",
        "",
        text,
        flags=re.IGNORECASE,
    )

    # 6. Normalize multiple newlines
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


# ============================================================================
# Few-Shot Examples for the Agentic Framework Architecture
# ============================================================================

FEW_SHOT_GENERATE_EXAMPLES = [
    {
        "role": "user",
        "content": (
            "Task: Market Summary\n"
            "Data: Nifty 50 over 1 month went from 24,100 to 24,800 (+2.9%). High: 24,950, Low: 23,900.\n"
            "Instructions: Provide a clean, readable summary with bullet points. Do NOT include raw JSON or chart code."
        ),
    },
    {
        "role": "assistant",
        "content": (
            "### 📈 Nifty 50 Monthly Performance Summary\n\n"
            "Over the past month, the Nifty 50 displayed positive bullish momentum, gaining **+2.90%**.\n\n"
            "**Key Market Highlights:**\n"
            "- **Starting Level:** 24,100.00\n"
            "- **Closing Level:** 24,800.00\n"
            "- **Month High:** 24,950.00\n"
            "- **Month Low:** 23,900.00\n"
            "- **Net Change:** +700.00 points (+2.90%)\n\n"
            "**Key Takeaways:**\n"
            "The index traded firmly above its monthly opening low, registering steady buying interest."
        ),
    },
    {
        "role": "user",
        "content": (
            "Task: Document RAG Answer\n"
            "Context: Source: Method_NIFTY_Equity_Indices.pdf - page 19\n"
            "Eligibility criteria: Stocks must have traded for at least 90% of trading days in the last 6 months.\n"
            "Question: What is the trading frequency requirement for Nifty 50?\n"
            "Instructions: Clear, readable answer with source citation."
        ),
    },
    {
        "role": "assistant",
        "content": (
            "### Nifty 50 Trading Frequency Criteria\n\n"
            "To be eligible for inclusion in the Nifty 50 index, a company's stock must satisfy the following condition:\n\n"
            "- **Requirement:** The stock must have traded for at least **90% of the trading days** during the preceding six-month period.\n\n"
            "**Source Reference:** `Method_NIFTY_Equity_Indices.pdf` (Page 19)."
        ),
    },
]

FEW_SHOT_EVALUATE_EXAMPLES = [
    {
        "role": "user",
        "content": (
            "Assess the following response:\n"
            "Response: 'Nifty 50 went up by 700 points to 24800.'\n"
            "Expected Features: Start value, end value, period change %, high, low, readable bullets.\n"
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "simplicity_score": 0.5,
            "feature_score": 0.2,
            "missing_items": [
                "Starting level missing",
                "Percentage change missing",
                "Period High and Low missing",
                "No structured bullet points or readability formatting"
            ],
            "deductions": [
                "Simplicity (-0.50 pts): Too brief, lacks markdown headings and structured bullet layout.",
                "Feature Content (-0.80 pts): Missing starting price, percentage change, and high/low extremes."
            ],
            "feedback": "Too brief. Missing start value, % change, period range, and formatting."
        }),
    },
    {
        "role": "user",
        "content": (
            "Assess the following response:\n"
            "Response: '### Nifty 50 Monthly Performance\n- Starting Level: 24,100\n- Closing Level: 24,800\n- High: 24,950 | Low: 23,900\n- Net Gain: +700 (+2.90%)\nThe market showed steady upward movement.'\n"
            "Expected Features: Start value, end value, period change %, high, low, readable bullets.\n"
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "simplicity_score": 1.0,
            "feature_score": 1.0,
            "missing_items": [],
            "deductions": ["Full score achieved (1.00 / 1.00) — No point deductions."],
            "feedback": "All required features are present, and the response is clean and easily readable."
        }),
    },
]

FEW_SHOT_PLANNING_EXAMPLES = [
    {
        "role": "user",
        "content": (
            "Evaluation Feedback:\n"
            "Missing items: ['Starting level missing', 'Percentage change missing', 'Period High and Low missing']\n"
            "Current Draft: 'Nifty 50 went up by 700 points to 24800.'\n"
            "Formulate instructions for the next generation pass."
        ),
    },
    {
        "role": "assistant",
        "content": (
            "1. Explicitly state the initial opening level and final closing level.\n"
            "2. Calculate and present the percentage gain/loss alongside points.\n"
            "3. Include the highest and lowest price points achieved during the period.\n"
            "4. Organize into readable bullet points under clear markdown headings."
        ),
    },
]


# ============================================================================
# Knowledge Point 1.1: Core Agents
# ============================================================================

def generate_agent(
    task: str,
    context: str,
    query: str,
    planning_instructions: str = "",
    model: str | None = None,
) -> str:
    """Generate Agent: Generates initial response or regenerates responses

    within the system loop based on planning instructions. Uses few-shot
    prompting.
    """
    system_prompt = (
        "You are the Generate Agent in an Agentic AI framework. Your job is to generate "
        "accurate, highly readable, well-structured, human-friendly responses using markdown "
        "headings and bullet points.\n"
        "CRITICAL REQUIREMENT: Do NOT output raw JSON objects, Plotly configurations ({'data': [...]}), "
        "Python scripts, or Mermaid code. Interactive charts are already rendered automatically by the UI. "
        "Provide ONLY written text, tables, and bullet points in clean GitHub-flavored markdown."
    )

    prompt = f"### Task: {task}\n\n"
    if context:
        prompt += f"### Context Data / Retrieved Passages:\n{context}\n\n"
    prompt += f"### User Query:\n{query}\n\n"

    if planning_instructions:
        prompt += (
            "### Additional Instructions from Planning Agent (Must Address These):\n"
            f"{planning_instructions}\n\n"
        )

    prompt += "Generate the best possible readable, complete answer now (Markdown prose only, NO JSON):"

    if not has_api_key():
        # Deterministic fallback when API key is not configured
        if context:
            return sanitize_response_text(
                f"**Summary / Answer:**\n\n{context}\n\n*(Reflex response generated without external API key)*"
            )
        return sanitize_response_text(f"Response for '{query}': Data available.")

    try:
        raw = ask_llm(
            prompt=prompt,
            system_prompt=system_prompt,
            few_shots=FEW_SHOT_GENERATE_EXAMPLES,
            model=model,
            temperature=0.2,
        )
        return sanitize_response_text(raw)
    except LLMNotConfiguredError:
        return sanitize_response_text(f"Context:\n{context}")


def evaluate_agent(
    task: str,
    draft_response: str,
    expected_features: list[str],
    query: str,
    model: str | None = None,
) -> EvaluationReport:
    """Evaluate Agent: Assesses the generated response against specific parameters,

    quantity, or characteristics to see what is missing.

    Grading Criteria:
    - Simplicity of the Response: scored out of 0 to 1 to ensure readable response.
    - Feature Content Criteria: scored between 0 to 1 based on specific missing components:
        * 1.0 if all contents are present
        * 0.8 if a minor item is missing (-0.20 pts)
        * 0.6 if a moderate item is missing (-0.40 pts)
        * 0.2 or less if major content is missing (-0.80 pts)
    - Deductions: Explains specifically where points were dropped.
    """
    system_prompt = (
        "You are the Evaluate Agent in an Agentic AI framework. Evaluate the generated draft response.\n"
        "Score 'simplicity_score' from 0.0 to 1.0 (readability, clean markdown, bullet points, absence of code/JSON clutter).\n"
        "Score 'feature_score' strictly as follows:\n"
        "- 1.0 if all expected contents/features are present.\n"
        "- 0.8 if something minor is missing (-0.20 pts).\n"
        "- 0.6 if a moderate component is missing (-0.40 pts).\n"
        "- 0.2 or less if most components are missing (-0.80 pts).\n"
        "Under 'deductions', list the exact points dropped and reasons (e.g., 'Simplicity (-0.10 pts): ...', 'Feature Content (-0.20 pts): ...').\n"
        "Return ONLY a valid JSON object with keys: simplicity_score, feature_score, missing_items, deductions, feedback."
    )

    prompt = (
        f"Task: {task}\n"
        f"User Query: {query}\n"
        f"Draft Response to Evaluate:\n'''{draft_response}'''\n\n"
        f"Expected Features List:\n" + "\n".join(f"- {f}" for f in expected_features) + "\n\n"
        "Provide your JSON evaluation:"
    )

    if not has_api_key():
        # Rule-based fallback evaluator
        simplicity = 0.9 if ("\n-" in draft_response or "\n*" in draft_response or "###" in draft_response) else 0.6
        missing = [f for f in expected_features if f.lower() not in draft_response.lower()]
        if not missing:
            feature_score = 1.0
        elif len(missing) == 1:
            feature_score = 0.8
        elif len(missing) == 2:
            feature_score = 0.6
        else:
            feature_score = 0.2
        overall = round((simplicity * 0.4) + (feature_score * 0.6), 2)

        deductions: list[str] = []
        if simplicity < 1.0:
            deductions.append(f"Simplicity (-{1.0 - simplicity:.2f} pts): Lacked comprehensive bullet structure or headings.")
        if feature_score < 1.0:
            deductions.append(f"Feature Content (-{1.0 - feature_score:.2f} pts): Missing expected feature(s) -> {', '.join(missing)}")
        if not deductions:
            deductions.append("Full score achieved (1.00 / 1.00) — No point deductions.")

        return EvaluationReport(
            simplicity_score=simplicity,
            feature_score=feature_score,
            overall_score=overall,
            missing_items=missing,
            deductions=deductions,
            feedback=f"Found {len(expected_features) - len(missing)}/{len(expected_features)} expected features.",
        )

    try:
        raw_output = ask_llm(
            prompt=prompt,
            system_prompt=system_prompt,
            few_shots=FEW_SHOT_EVALUATE_EXAMPLES,
            model=model,
            temperature=0.0,
        )
        # Parse JSON from output
        json_match = re.search(r"\{.*\}", raw_output, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            simplicity = min(1.0, max(0.0, float(data.get("simplicity_score", 0.7))))
            feat = min(1.0, max(0.0, float(data.get("feature_score", 0.6))))
            missing = list(data.get("missing_items", []))
            feedback = str(data.get("feedback", ""))
            deductions = list(data.get("deductions", []))

            # If LLM didn't populate deductions but points were lost, calculate automatically
            if not deductions:
                if simplicity < 1.0:
                    deductions.append(f"Simplicity (-{1.0 - simplicity:.2f} pts): Formatting or readability dropped points.")
                if feat < 1.0:
                    deductions.append(f"Feature Content (-{1.0 - feat:.2f} pts): Missing -> {', '.join(missing) if missing else 'Required items'}")
                if not deductions:
                    deductions.append("Full score achieved (1.00 / 1.00) — No point deductions.")

            overall = round((simplicity * 0.4) + (feat * 0.6), 2)
            return EvaluationReport(
                simplicity_score=simplicity,
                feature_score=feat,
                overall_score=overall,
                missing_items=missing,
                deductions=deductions,
                feedback=feedback,
            )
    except Exception:
        pass

    # Safe fallback if JSON parsing fails
    return EvaluationReport(
        simplicity_score=0.85,
        feature_score=0.80,
        overall_score=0.82,
        missing_items=[],
        deductions=["Simplicity (-0.15 pts): Readability default deduction.", "Feature Content (-0.20 pts): Default verification check."],
        feedback="Parsed evaluation default.",
    )


def planning_agent(
    task: str,
    draft_response: str,
    evaluation: EvaluationReport,
    query: str,
    model: str | None = None,
) -> str:
    """Planning Agent: Knows what to add to the existing prompt, pointing out missing items

    as additional instructions before generating the next response. Uses few-shot prompting.
    """
    if not evaluation.missing_items and evaluation.simplicity_score >= 0.85:
        return "Response is complete and readable. No additions required."

    system_prompt = (
        "You are the Planning Agent in an Agentic AI framework. Review the evaluation report "
        "and draft response. Formulate concrete, numbered instructions for the Generate Agent "
        "specifying exactly what must be added or revised. Ensure the response remains clean "
        "markdown prose without any code blocks."
    )

    prompt = (
        f"Task: {task}\n"
        f"User Query: {query}\n"
        f"Evaluation Feedback: {evaluation.feedback}\n"
        f"Missing Features: {evaluation.missing_items}\n"
        f"Simplicity Score: {evaluation.simplicity_score} / 1.0\n"
        f"Feature Score: {evaluation.feature_score} / 1.0\n"
        f"Points Dropped: {evaluation.deductions}\n"
        f"Current Draft:\n'''{draft_response}'''\n\n"
        "Generate actionable numbered instructions for the next generation pass:"
    )

    if not has_api_key():
        return "\n".join(f"- Please explicitly include: {item}" for item in evaluation.missing_items)

    try:
        return ask_llm(
            prompt=prompt,
            system_prompt=system_prompt,
            few_shots=FEW_SHOT_PLANNING_EXAMPLES,
            model=model,
            temperature=0.2,
        )
    except Exception:
        return "\n".join(f"- Please explicitly include: {item}" for item in evaluation.missing_items)


# ============================================================================
# Knowledge Point 1.2: Agent Classifications & API Call Loop
# ============================================================================

class GoalOrientedAgentLoop:
    """Goal Oriented Agent: Iterates a loop until an overall evaluation goal passes,

    such as when the evaluate score exceeds 0.9 (or max 3 iterations are reached).

    Optimization:
    - Strictly limits to at most 3 loops to save API calls and tokens.
    - If a previous loop (e.g. Loop 2) achieves a higher score than a later loop
      (e.g. Loop 3), it returns the best result from Loop 2.
    - If score >= target_score (0.90), it exits immediately.
    """

    def __init__(
        self,
        task_name: str,
        expected_features: list[str],
        target_score: float = 0.90,
        max_iterations: int = 3,
        model: str | None = None,
    ) -> None:
        self.task_name = task_name
        self.expected_features = expected_features
        self.target_score = target_score
        self.max_iterations = min(max_iterations, 3)  # Hard-limited to at most 3 loops
        self.model = model

    def run(
        self,
        query: str,
        context: str = "",
        on_step_callback: Callable[[LoopIterationRecord], None] | None = None,
    ) -> tuple[str, list[LoopIterationRecord], EvaluationReport]:
        """Runs the 3-function API call loop."""
        history: list[LoopIterationRecord] = []
        planning_instructions = ""
        current_response = ""
        last_eval = EvaluationReport()

        best_response = ""
        best_eval = EvaluationReport(overall_score=-1.0)
        best_iteration = 1

        for iteration in range(1, self.max_iterations + 1):
            # API Call 1: Generate Agent
            current_response = generate_agent(
                task=self.task_name,
                context=context,
                query=query,
                planning_instructions=planning_instructions,
                model=self.model,
            )

            # API Call 2: Evaluate Agent
            last_eval = evaluate_agent(
                task=self.task_name,
                draft_response=current_response,
                expected_features=self.expected_features,
                query=query,
                model=self.model,
            )

            record = LoopIterationRecord(
                iteration=iteration,
                draft_response=current_response,
                evaluation=last_eval,
                planning_instructions=planning_instructions,
            )
            history.append(record)

            if on_step_callback:
                on_step_callback(record)

            # Track the highest scoring iteration
            if last_eval.overall_score > best_eval.overall_score:
                best_response = current_response
                best_eval = last_eval
                best_iteration = iteration

            # Goal-oriented early exit: If target score (>= 0.90) is met, stop immediately to save API calls
            if last_eval.passes(self.target_score):
                break

            # If not reached and more loops remain (up to 3), API Call 3: Planning Agent
            if iteration < self.max_iterations:
                planning_instructions = planning_agent(
                    task=self.task_name,
                    draft_response=current_response,
                    evaluation=last_eval,
                    query=query,
                    model=self.model,
                )
                record.planning_instructions = planning_instructions

        # Return the best response across all iterations
        best_eval.best_iteration = best_iteration
        return best_response, history, best_eval


class ReflexAgent:
    """Reflex Agent: Executes via a reflex from a set of instructions without a goal,

    acting as a single call or single pass to generate output.
    """

    def __init__(self, task_name: str, model: str | None = None) -> None:
        self.task_name = task_name
        self.model = model

    def run(self, query: str, context: str = "") -> str:
        return generate_agent(
            task=self.task_name,
            context=context,
            query=query,
            planning_instructions="",
            model=self.model,
        )


class AdaptiveLearningAgent:
    """Adaptive Learning Agent: Conceptually prepares data views and adaptive

    learning adjustments across interactions (designated for future discussion).
    """

    def __init__(self) -> None:
        self.memory: list[dict[str, Any]] = []

    def record_feedback(self, query: str, score: float, notes: str) -> None:
        self.memory.append({"query": query, "score": score, "notes": notes})
