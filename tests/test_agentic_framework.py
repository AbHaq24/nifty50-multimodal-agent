from agents.framework import (
    EvaluationReport,
    GoalOrientedAgentLoop,
    LoopIterationRecord,
    ReflexAgent,
    evaluate_agent,
    generate_agent,
    planning_agent,
    sanitize_response_text,
)


def test_grading_criteria_scoring():
    # Test scoring with all features present
    report_full = evaluate_agent(
        task="Test Task",
        draft_response="### Nifty Summary\n- Start: 24,000\n- End: 24,500\n- Gain: +2.0%\n- High: 24,600\n- Low: 23,900",
        expected_features=["Start", "End", "High", "Low"],
        query="Summarize",
    )
    assert report_full.feature_score == 1.0
    assert report_full.simplicity_score >= 0.8
    assert len(report_full.deductions) > 0

    # Test scoring with missing items receives scaled deduction and shows where points dropped
    report_missing = evaluate_agent(
        task="Test Task",
        draft_response="Nifty was around 24,000.",
        expected_features=["Start", "End", "High", "Low", "Volume"],
        query="Summarize",
    )
    assert report_missing.feature_score <= 0.6
    assert len(report_missing.missing_items) > 0
    # Must explicitly state where points were dropped
    assert any("Feature Content" in d or "Simplicity" in d for d in report_missing.deductions)


def test_sanitize_response_text_removes_raw_json_chart():
    dirty_text = (
        "### Performance Summary\n"
        "- Index rose 2.5%\n\n"
        "📈 Interactive Trend Chart\n"
        "Below is an interactive Plotly line chart that visualises the trajectory.\n"
        "{\n"
        '  "data": [\n'
        '    {"type": "scatter", "x": ["2026-08-04"], "y": [24000]}\n'
        "  ],\n"
        '  "layout": {"title": "Test"}\n'
        "}\n\n"
        "Key takeaways conclude here."
    )
    cleaned = sanitize_response_text(dirty_text)
    assert '"data": [' not in cleaned
    assert '"scatter"' not in cleaned
    assert "Key takeaways conclude here." in cleaned


def test_planning_agent_generates_instructions():
    eval_rep = EvaluationReport(
        simplicity_score=0.6,
        feature_score=0.6,
        overall_score=0.6,
        missing_items=["High", "Low"],
        feedback="Missing high and low points.",
    )
    instructions = planning_agent(
        task="Summary",
        draft_response="Nifty traded at 24000.",
        evaluation=eval_rep,
        query="Give summary",
    )
    ins_lower = instructions.lower()
    assert "high" in ins_lower or "low" in ins_lower or "include" in ins_lower or "add" in ins_lower


def test_reflex_agent_single_pass():
    reflex = ReflexAgent(task_name="Quick Lookup")
    result = reflex.run(query="Nifty 50", context="Latest value: 24,000")
    assert "24,000" in result or "Nifty" in result


def test_goal_oriented_agent_loop_returns_best_result():
    loop = GoalOrientedAgentLoop(
        task_name="Goal Oriented Test",
        expected_features=["Start", "End"],
        target_score=0.95,
        max_iterations=3,
    )
    resp, history, eval_report = loop.run(
        query="Give status",
        context="Start: 24000, End: 24500",
    )
    assert len(history) <= 3
    assert eval_report.overall_score > 0.0
    assert hasattr(eval_report, "best_iteration")
    assert eval_report.best_iteration in (1, 2, 3)
