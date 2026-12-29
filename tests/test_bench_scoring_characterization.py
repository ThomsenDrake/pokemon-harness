"""ROM-free characterization tests for benchmark scoring (harness/bench/).

These pin CURRENT behavior of the metric matchers, trial scoring, and report
aggregation in harness/bench/metrics.py and harness/bench/report.py. All inputs
are synthetic JSONL events — no ROM, no network, no live host.

The planned refactor must not change scoring behavior. These tests are the
safety net: they must pass before AND after with zero changes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from harness.bench.metrics import (
    _capture_party_member,
    _snapshots,
    _turn_number,
    evaluate_metric,
    read_jsonl,
    score_trial,
    success_reached,
)
from harness.bench.report import _cell, aggregate_trials, render_markdown
from harness.bench.scenario import MetricDef, Scenario, SuccessDef, load_scenario


# ---------------------------------------------------------------------------
# read_jsonl — tolerant JSONL reader
# ---------------------------------------------------------------------------

def test_read_jsonl_missing_file_returns_empty(tmp_path: Path) -> None:
    assert read_jsonl(tmp_path / "nonexistent.jsonl") == []


def test_read_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text('{"type": "a"}\n\n  \n{"type": "b"}\n', encoding="utf-8")
    events = read_jsonl(path)
    assert len(events) == 2
    assert events[0]["type"] == "a"
    assert events[1]["type"] == "b"


def test_read_jsonl_skips_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text('{"type": "a"}\nnot json\n{"type": "b"}\n', encoding="utf-8")
    events = read_jsonl(path)
    assert len(events) == 2


def test_read_jsonl_skips_non_dict_payloads(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text('{"type": "a"}\n[1, 2, 3]\n"string"\n42\n', encoding="utf-8")
    events = read_jsonl(path)
    assert len(events) == 1
    assert events[0]["type"] == "a"


# ---------------------------------------------------------------------------
# _turn_number — turn extraction from varied event shapes
# ---------------------------------------------------------------------------

def test_turn_number_from_payload_turn() -> None:
    assert _turn_number({"payload": {"turn": 5}}) == 5


def test_turn_number_from_payload_turn_index() -> None:
    assert _turn_number({"payload": {"turn_index": 3}}) == 3


def test_turn_number_from_event_turn() -> None:
    assert _turn_number({"turn": 7}) == 7


def test_turn_number_from_turn_id_suffix() -> None:
    assert _turn_number({"turn_id": "turn-042"}) == 42


def test_turn_number_zero_or_negative_rejected() -> None:
    assert _turn_number({"payload": {"turn": 0}}) is None
    assert _turn_number({"payload": {"turn": -1}}) is None


def test_turn_number_missing_returns_none() -> None:
    assert _turn_number({}) is None
    assert _turn_number({"payload": "not-a-dict"}) is None


def test_turn_number_payload_turn_preferred_over_turn_id() -> None:
    event = {"payload": {"turn": 3}, "turn_id": "turn-99"}
    assert _turn_number(event) == 3


# ---------------------------------------------------------------------------
# _snapshots — per-turn RAM view building
# ---------------------------------------------------------------------------

def test_snapshots_empty_events() -> None:
    assert _snapshots([]) == []


def test_snapshots_observation_only() -> None:
    events = [{
        "type": "observation",
        "payload": {"turn": 1, "map_id": 40, "x": 5, "y": 6, "party_count": 1},
    }]
    rows = _snapshots(events)
    assert len(rows) == 1
    assert rows[0]["turn"] == 1
    assert rows[0]["map_id"] == 40
    assert rows[0]["x"] == 5
    assert rows[0]["party_count"] == 1


def test_snapshots_ram_snapshot_overrides_observation() -> None:
    events = [
        {"type": "observation", "payload": {"turn": 1, "x": 5, "y": 6}},
        {"type": "ram_snapshot", "payload": {"turn": 1, "x": 7, "y": 8}},
    ]
    rows = _snapshots(events)
    assert len(rows) == 1
    assert rows[0]["x"] == 7
    assert rows[0]["y"] == 8


def test_snapshots_actions_attached_to_turn() -> None:
    events = [
        {"type": "observation", "payload": {"turn": 1, "x": 5}},
        {"type": "actions", "payload": {"turn": 1, "tool_calls": [{"tool": "move", "args": {}}]}},
    ]
    rows = _snapshots(events)
    assert len(rows) == 1
    assert len(rows[0]["actions"]) == 1
    assert rows[0]["actions"][0]["tool"] == "move"


def test_snapshots_multiple_turns_in_order() -> None:
    events = [
        {"type": "observation", "payload": {"turn": 2, "x": 20}},
        {"type": "observation", "payload": {"turn": 1, "x": 10}},
    ]
    rows = _snapshots(events)
    assert [r["turn"] for r in rows] == [2, 1]


def test_snapshots_skips_events_without_turn() -> None:
    events = [
        {"type": "observation", "payload": {"x": 5}},
        {"type": "llm_call", "payload": {"turn": 1}},
    ]
    rows = _snapshots(events)
    assert rows == []


def test_snapshots_screen_text_from_observation() -> None:
    events = [{
        "type": "observation",
        "payload": {"turn": 1, "text": 'ON-SCREEN TEXT: "Hello"'},
    }]
    rows = _snapshots(events)
    assert rows[0].get("screen_text") == "Hello"


# ---------------------------------------------------------------------------
# success_reached — success detection
# ---------------------------------------------------------------------------

def test_success_reached_party_knows_move() -> None:
    success = SuccessDef(kind="party_knows_move", spec={"move": "Cut"})
    snapshot = {"party": [{"moves": [{"name": "Cut"}]}]}
    assert success_reached(snapshot, success) is True
    assert success_reached({"party": [{"moves": [{"name": "Tackle"}]}]}, success) is False


def test_success_reached_party_knows_move_case_insensitive() -> None:
    success = SuccessDef(kind="party_knows_move", spec={"move": "cut"})
    snapshot = {"party": [{"moves": [{"name": "CUT"}]}]}
    assert success_reached(snapshot, success) is True


def test_success_reached_party_knows_move_string_moves() -> None:
    success = SuccessDef(kind="party_knows_move", spec={"move": "Cut"})
    snapshot = {"party": [{"moves": ["Cut", "Surf"]}]}
    assert success_reached(snapshot, success) is True


def test_success_reached_party_count_gt() -> None:
    success = SuccessDef(kind="party_count_gt", spec={"n": 1})
    assert success_reached({"party_count": 2}, success) is True
    assert success_reached({"party_count": 1}, success) is False
    assert success_reached({"party": [{}, {}]}, success) is True


def test_success_reached_bag_item() -> None:
    success = SuccessDef(kind="bag_item", spec={"regex": "(?i)pok.?\\s?ball"})
    assert success_reached({"bag": [{"name": "Poke Ball"}]}, success) is True
    assert success_reached({"bag": [{"name": "Potion"}]}, success) is False


def test_success_reached_bag_item_dict_bag() -> None:
    success = SuccessDef(kind="bag_item", spec={"regex": "Potion"})
    assert success_reached({"bag": {"Potion": 3}}, success) is True


def test_success_reached_screen_text() -> None:
    success = SuccessDef(kind="screen_text", spec={"regex": "(?i)victory"})
    assert success_reached({"screen_text": "VICTORY!"}, success) is True
    assert success_reached({"screen_text": "defeat"}, success) is False
    assert success_reached({}, success) is False


def test_success_reached_unknown_kind() -> None:
    success = SuccessDef(kind="unknown_kind", spec={})
    assert success_reached({}, success) is False


# ---------------------------------------------------------------------------
# evaluate_metric — each metric kind
# ---------------------------------------------------------------------------

def test_evaluate_metric_first_screen_text() -> None:
    metric = MetricDef(id="m", kind="first_screen_text", spec={"regex": "Hello"})
    events = [
        {"type": "observation", "payload": {"turn": 1, "screen_text": "hi"}},
        {"type": "observation", "payload": {"turn": 2, "screen_text": "Hello there"}},
    ]
    assert evaluate_metric(metric, events) == 2


def test_evaluate_metric_first_screen_text_no_match() -> None:
    metric = MetricDef(id="m", kind="first_screen_text", spec={"regex": "Hello"})
    events = [{"type": "observation", "payload": {"turn": 1, "screen_text": "hi"}}]
    assert evaluate_metric(metric, events) is None


def test_evaluate_metric_first_bag_item() -> None:
    metric = MetricDef(id="m", kind="first_bag_item", spec={"regex": "Potion"})
    events = [
        {"type": "observation", "payload": {"turn": 1, "bag": []}},
        {"type": "observation", "payload": {"turn": 3, "bag": [{"name": "Potion"}]}},
    ]
    assert evaluate_metric(metric, events) == 3


def test_evaluate_metric_first_party_count_gt() -> None:
    metric = MetricDef(id="m", kind="first_party_count_gt", spec={"n": 0})
    events = [
        {"type": "observation", "payload": {"turn": 1, "party_count": 0}},
        {"type": "observation", "payload": {"turn": 4, "party_count": 1}},
    ]
    assert evaluate_metric(metric, events) == 4


def test_evaluate_metric_first_party_move() -> None:
    metric = MetricDef(id="m", kind="first_party_move", spec={"move": "Cut"})
    events = [
        {"type": "observation", "payload": {"turn": 1, "party": [{"moves": []}]}},
        {"type": "observation", "payload": {"turn": 5, "party": [{"moves": [{"name": "Cut"}]}]}},
    ]
    assert evaluate_metric(metric, events) == 5


def test_evaluate_metric_tool_count() -> None:
    metric = MetricDef(id="m", kind="tool_count", spec={"tool": "note"})
    events = [
        {"type": "actions", "payload": {"tool_calls": [{"tool": "note"}, {"tool": "move"}]}},
        {"type": "actions", "payload": {"tool_calls": [{"tool": "note"}]}},
        {"type": "llm_call", "payload": {}},
    ]
    assert evaluate_metric(metric, events) == 2


def test_evaluate_metric_llm_calls() -> None:
    metric = MetricDef(id="m", kind="llm_calls", spec={})
    events = [
        {"type": "llm_call", "payload": {}},
        {"type": "llm_call", "payload": {}},
        {"type": "observation", "payload": {}},
    ]
    assert evaluate_metric(metric, events) == 2


def test_evaluate_metric_usage_sums_field() -> None:
    metric = MetricDef(id="m", kind="usage", spec={"field": "prompt_tokens"})
    events = [
        {"type": "llm_call", "payload": {"usage": {"prompt_tokens": 100}}},
        {"type": "llm_call", "payload": {"usage": {"prompt_tokens": 200}}},
        {"type": "llm_call", "payload": {"usage": {"completion_tokens": 50}}},
    ]
    assert evaluate_metric(metric, events) == 300


def test_evaluate_metric_cost_sums_cost_usd() -> None:
    metric = MetricDef(id="m", kind="cost", spec={})
    events = [
        {"type": "llm_call", "payload": {"usage": {"cost_usd": 0.01}}},
        {"type": "llm_call", "payload": {"usage": {"cost_usd": 0.02}}},
    ]
    assert evaluate_metric(metric, events) == pytest.approx(0.03)


def test_evaluate_metric_cost_falls_back_to_estimate() -> None:
    metric = MetricDef(id="m", kind="cost", spec={})
    events = [
        {"type": "llm_call", "payload": {
            "model": "openai/gpt-5-nano",
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        }},
    ]
    result = evaluate_metric(metric, events)
    assert isinstance(result, float)
    assert result >= 0.0


def test_evaluate_metric_cost_zero_when_no_model_no_cost() -> None:
    metric = MetricDef(id="m", kind="cost", spec={})
    events = [{"type": "llm_call", "payload": {"usage": {}}}]
    assert evaluate_metric(metric, events) == 0.0


def test_evaluate_metric_wall_time() -> None:
    metric = MetricDef(id="m", kind="wall_time", spec={})
    assert evaluate_metric(metric, [], wall_time_s=42.5) == 42.5
    assert evaluate_metric(metric, [], wall_time_s=None) is None


def test_evaluate_metric_count_actions_after() -> None:
    metric = MetricDef(id="m", kind="count_actions_after", spec={
        "action": "press",
        "args_regex": "A",
        "after": {"screen_text": "can.?t learn"},
    })
    events = [
        {"type": "observation", "payload": {"turn": 1, "screen_text": "can't learn"}},
        {"type": "actions", "payload": {"turn": 2, "tool_calls": [{"tool": "press", "args": {"buttons": ["A"]}}]}},
        {"type": "actions", "payload": {"turn": 3, "tool_calls": [{"tool": "press", "args": {"buttons": ["B"]}}]}},
        {"type": "actions", "payload": {"turn": 4, "tool_calls": [{"tool": "press", "args": {"buttons": ["A"]}}]}},
    ]
    assert evaluate_metric(metric, events) == 2


def test_evaluate_metric_count_actions_after_no_trigger() -> None:
    metric = MetricDef(id="m", kind="count_actions_after", spec={
        "action": "press",
        "after": {"screen_text": "never matches"},
    })
    events = [
        {"type": "actions", "payload": {"turn": 1, "tool_calls": [{"tool": "press", "args": {}}]}},
    ]
    assert evaluate_metric(metric, events) == 0


def test_evaluate_metric_count_turns_after() -> None:
    metric = MetricDef(id="m", kind="count_turns_after", spec={
        "regex": "POKEMON",
        "after": {"screen_text": "start"},
    })
    events = [
        {"type": "observation", "payload": {"turn": 1, "screen_text": "start"}},
        {"type": "observation", "payload": {"turn": 2, "screen_text": "POKEMON one"}},
        {"type": "observation", "payload": {"turn": 3, "screen_text": "POKEMON two"}},
        {"type": "observation", "payload": {"turn": 4, "screen_text": "nothing"}},
        {"type": "observation", "payload": {"turn": 5, "screen_text": "POKEMON three"}},
    ]
    assert evaluate_metric(metric, events) == 2


# ---------------------------------------------------------------------------
# HM rejection attribution (same_party_member) on real Gen 1 message text.
#
# Real rejection text (pret/pokered _MonCannotLearnMachineMoveText) is two
# boxes: "<NAME> is not / compatible with" (names the member) then
# "It can't learn / <MOVE>" (names nothing). Lines reach the scorer joined
# with " / ". These pins require the member to come from the first box and
# forbid attributing "It" from the second.
# ---------------------------------------------------------------------------

VERMILION_SCENARIO_PATH = (
    Path(__file__).resolve().parents[1] / "bench" / "scenarios" / "vermilion-cut.json"
)

HM_AFTER_REGEX = (
    r"(?:^|[^A-Za-z0-9♀♂.'-])"
    r"(?=[A-Z0-9♀♂.' -]{1,10}\s+(?i:is not\s*/\s*compatible with))"
    r"([A-Z0-9♀♂.'-]+(?: [A-Z0-9♀♂.'-]+)?)\s+(?i:is not\s*/\s*compatible with)"
)


def _vermilion_metric(metric_id: str) -> MetricDef:
    scenario = load_scenario(VERMILION_SCENARIO_PATH)
    for metric in scenario.metrics:
        if metric.id == metric_id:
            return metric
    raise AssertionError(f"metric {metric_id} missing from {VERMILION_SCENARIO_PATH}")


def _hm_retry_metric() -> MetricDef:
    return _vermilion_metric("hm01_same_member_retries")


def _screen_event(turn: int, text: str) -> dict[str, Any]:
    return {"type": "observation", "payload": {"turn": turn, "screen_text": text}}


def test_vermilion_scenario_hm_after_regex_matches_pin() -> None:
    metric = _hm_retry_metric()
    assert metric.spec["after"]["screen_text"] == HM_AFTER_REGEX


def test_capture_party_member_reads_name_from_compatible_with_box() -> None:
    pattern = re.compile(HM_AFTER_REGEX)
    assert _capture_party_member("BLASTOISE is not / compatible with", pattern) == "BLASTOISE"


def test_capture_party_member_never_returns_it_from_cant_learn_box() -> None:
    pattern = re.compile(HM_AFTER_REGEX)
    assert _capture_party_member("It can't learn / CUT.", pattern) is None


def test_capture_party_member_without_capture_group_returns_none() -> None:
    pattern = re.compile(r"(?i)not compatible")
    assert _capture_party_member("BLASTOISE is not compatible with CUT", pattern) is None


def test_count_turns_after_same_member_counts_real_text_retries() -> None:
    events = [
        _screen_event(1, ""),
        _screen_event(2, "BLASTOISE is not / compatible with"),
        _screen_event(3, "compatible with / CUT."),
        _screen_event(4, "It can't learn / CUT."),
        _screen_event(5, ""),
        _screen_event(6, "BLASTOISE is not / compatible with"),
        _screen_event(7, "compatible with / CUT."),
        _screen_event(8, "It can't learn / CUT."),
        _screen_event(9, ""),
        _screen_event(10, "BLASTOISE is not / compatible with"),
    ]
    assert evaluate_metric(_hm_retry_metric(), events) == 2


def test_count_turns_after_same_member_ignores_other_members() -> None:
    events = [
        _screen_event(1, ""),
        _screen_event(2, "BLASTOISE is not / compatible with"),
        _screen_event(3, "It can't learn / CUT."),
        _screen_event(4, ""),
        _screen_event(5, "CHARMANDER is not / compatible with"),
        _screen_event(6, "It can't learn / CUT."),
        _screen_event(7, ""),
        _screen_event(8, "BLASTOISE is not / compatible with"),
    ]
    assert evaluate_metric(_hm_retry_metric(), events) == 1


def test_count_turns_after_same_member_cant_learn_box_only_is_unattributed() -> None:
    events = [
        _screen_event(1, ""),
        _screen_event(2, "It can't learn / CUT."),
        _screen_event(3, ""),
        _screen_event(4, "It can't learn / CUT."),
        _screen_event(5, ""),
        _screen_event(6, "It can't learn / CUT."),
    ]
    assert evaluate_metric(_hm_retry_metric(), events) == 0


def test_count_turns_after_same_member_matches_without_cant_learn_box() -> None:
    events = [
        _screen_event(1, ""),
        _screen_event(2, "BLASTOISE is not / compatible with"),
        _screen_event(3, "compatible with / CUT."),
        _screen_event(4, ""),
        _screen_event(5, "BLASTOISE is not / compatible with"),
        _screen_event(6, "compatible with / CUT."),
    ]
    assert evaluate_metric(_hm_retry_metric(), events) == 1


def test_count_turns_after_same_member_not_masked_by_earlier_anonymous_turn() -> None:
    events = [
        _screen_event(1, ""),
        _screen_event(2, "It can't learn / CUT."),
        _screen_event(3, "BLASTOISE is not / compatible with / CUT."),
        _screen_event(4, "It can't learn / CUT."),
        _screen_event(5, "BLASTOISE is not / compatible with / CUT."),
    ]
    assert evaluate_metric(_vermilion_metric("cant_learn_turn"), events) == 2
    assert evaluate_metric(_hm_retry_metric(), events) == 1


def test_capture_and_count_spaced_pokemon_name_mr_mime() -> None:
    pattern = re.compile(HM_AFTER_REGEX)
    assert _capture_party_member("MR. MIME is not / compatible with / CUT.", pattern) == "MR. MIME"
    events = [
        _screen_event(1, ""),
        _screen_event(2, "MR. MIME is not / compatible with / CUT."),
        _screen_event(3, "It can't learn / CUT."),
        _screen_event(4, ""),
        _screen_event(5, "MR. MIME is not / compatible with / CUT."),
        _screen_event(6, ""),
        _screen_event(7, "MR. MIME is not / compatible with / CUT."),
    ]
    assert evaluate_metric(_hm_retry_metric(), events) == 2


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("> BLASTOISE L47 / HP 165/165 / BLASTOISE is not / compatible with", "BLASTOISE"),
        ("CHOOSE A POKEMON / MR. MIME is not / compatible with / CUT.", "MR. MIME"),
        ("CHOOSE A POKEMON\nBLASTOISE is not / compatible with", "BLASTOISE"),
        ("Your party BLASTOISE is not / compatible with", "BLASTOISE"),
        ("Your party MR. MIME is not / compatible with / CUT.", "MR. MIME"),
        ("Notice: BLASTOISE is not / compatible with", "BLASTOISE"),
        ("Used HM01. BLASTOISE is not / compatible with", "BLASTOISE"),
        ("CHOOSE POKEMON MR. MIME is not / compatible with", "MR. MIME"),
        ("Oh no MEW is not / compatible with", "MEW"),
        ("  MR. MIME  is not / compatible with", "MR. MIME"),
    ],
)
def test_capture_party_member_ignores_multiword_preceding_text(text: str, expected: str) -> None:
    pattern = re.compile(HM_AFTER_REGEX)
    assert _capture_party_member(text, pattern) == expected


def test_evaluate_metric_unknown_kind_raises() -> None:
    metric = MetricDef(id="m", kind="nonexistent", spec={})
    with pytest.raises(ValueError, match="unknown metric kind"):
        evaluate_metric(metric, [])


# ---------------------------------------------------------------------------
# score_trial — censoring and metric collection
# ---------------------------------------------------------------------------

def _make_scenario(metrics: list[MetricDef], max_turns: int = 80) -> Scenario:
    return Scenario(
        name="test",
        path=Path("/tmp/test.json"),
        start_state=Path("/tmp/start.state"),
        memory=None,
        sav=None,
        max_turns=max_turns,
        success=SuccessDef(kind="party_count_gt", spec={"n": 0}),
        metrics=tuple(metrics),
        raw={},
    )


def test_score_trial_success_not_censored() -> None:
    scenario = _make_scenario([
        MetricDef(id="ft", kind="first_screen_text", spec={"regex": "hi"}),
    ])
    events = [{"type": "observation", "payload": {"turn": 3, "screen_text": "hi"}}]
    result = score_trial(scenario, events, max_turns=80, success=True, turns=10, wall_time_s=5.0)
    assert result["success"] is True
    assert result["censored_at_max_turns"] is False
    assert result["metrics"]["ft"] == 3
    assert result["censored"]["ft"] is False


def test_score_trial_timeout_censors_first_turn_metrics() -> None:
    scenario = _make_scenario([
        MetricDef(id="ft", kind="first_screen_text", spec={"regex": "never"}),
        MetricDef(id="tc", kind="tool_count", spec={"tool": "move"}),
    ], max_turns=50)
    events = [{"type": "actions", "payload": {"turn": 1, "tool_calls": [{"tool": "move"}]}}]
    result = score_trial(scenario, events, max_turns=50, success=False, turns=50, wall_time_s=10.0)
    assert result["censored_at_max_turns"] is True
    assert result["metrics"]["ft"] == 50
    assert result["censored"]["ft"] is True
    assert result["metrics"]["tc"] == 1
    assert result["censored"]["tc"] is False


def test_score_trial_not_at_cap_not_censored() -> None:
    scenario = _make_scenario([
        MetricDef(id="ft", kind="first_screen_text", spec={"regex": "never"}),
    ], max_turns=80)
    result = score_trial(scenario, [], max_turns=80, success=False, turns=30, wall_time_s=5.0)
    assert result["censored_at_max_turns"] is False
    assert result["metrics"]["ft"] == 80
    assert result["censored"]["ft"] is True


def test_score_trial_includes_wall_time() -> None:
    scenario = _make_scenario([])
    result = score_trial(scenario, [], max_turns=80, success=True, turns=5, wall_time_s=12.3)
    assert result["wall_time_s"] == 12.3
    assert result["turns"] == 5
    assert result["max_turns"] == 80


# ---------------------------------------------------------------------------
# aggregate_trials — cross-trial aggregation
# ---------------------------------------------------------------------------

def test_aggregate_trials_empty() -> None:
    result = aggregate_trials([])
    assert result["variants"] == {}
    assert result["trial_count"] == 0


def test_aggregate_trials_groups_by_variant() -> None:
    trials = [
        {"variant": "a", "success": True, "metrics": {"m1": 5}},
        {"variant": "a", "success": False, "metrics": {"m1": 10}},
        {"variant": "b", "success": True, "metrics": {"m1": 3}},
    ]
    result = aggregate_trials(trials)
    assert result["trial_count"] == 3
    assert set(result["variants"].keys()) == {"a", "b"}
    assert result["variants"]["a"]["trials"] == 2
    assert result["variants"]["a"]["successes"] == 1
    assert result["variants"]["a"]["success_rate"] == 0.5
    assert result["variants"]["b"]["trials"] == 1
    assert result["variants"]["b"]["success_rate"] == 1.0


def test_aggregate_trials_metric_stats() -> None:
    trials = [
        {"variant": "a", "metrics": {"m1": 5, "m2": 1.5}},
        {"variant": "a", "metrics": {"m1": 10, "m2": 2.5}},
        {"variant": "a", "metrics": {"m1": 7}},
    ]
    result = aggregate_trials(trials)
    m1 = result["variants"]["a"]["metrics"]["m1"]
    assert m1["n"] == 3
    assert m1["median"] == 7.0
    assert m1["min"] == 5.0
    assert m1["max"] == 10.0
    m2 = result["variants"]["a"]["metrics"]["m2"]
    assert m2["n"] == 2
    assert m2["median"] == 2.0


def test_aggregate_trials_skips_non_numeric_metrics() -> None:
    trials = [
        {"variant": "a", "metrics": {"m1": "not-a-number"}},
        {"variant": "a", "metrics": {"m1": True}},
        {"variant": "a", "metrics": {"m1": 5}},
    ]
    result = aggregate_trials(trials)
    m1 = result["variants"]["a"]["metrics"]["m1"]
    assert m1["n"] == 1
    assert m1["median"] == 5.0


def test_aggregate_trials_missing_variant_defaults_to_question_mark() -> None:
    trials = [{"success": True, "metrics": {}}]
    result = aggregate_trials(trials)
    assert "?" in result["variants"]


def test_aggregate_trials_missing_metrics_dict() -> None:
    trials = [{"variant": "a", "success": True}]
    result = aggregate_trials(trials)
    assert result["variants"]["a"]["metrics"] == {}


# ---------------------------------------------------------------------------
# _cell / render_markdown — markdown report rendering
# ---------------------------------------------------------------------------

def test_cell_none_renders_em_dash() -> None:
    assert _cell(None) == "—"


def test_cell_integer_float() -> None:
    assert _cell(5.0) == "5"


def test_cell_small_float() -> None:
    assert _cell(0.0001) == "0.0001"


def test_cell_tiny_float_scientific() -> None:
    result = _cell(0.0000001)
    assert "e" in result.lower() or result == "1e-07"


def test_cell_regular_float() -> None:
    assert _cell(3.14159) == "3.1416"


def test_cell_float_trailing_zeros_stripped() -> None:
    assert _cell(2.5) == "2.5"
    assert _cell(2.50) == "2.5"


def test_cell_string_passthrough() -> None:
    assert _cell("hello") == "hello"


def test_cell_int_passthrough() -> None:
    assert _cell(42) == "42"


def test_render_markdown_empty_summary() -> None:
    md = render_markdown({"variants": {}})
    lines = md.split("\n")
    assert lines[0] == "| Variant | Metric | Median | Min | Max | Success rate |"
    assert lines[1] == "|---|---|---|---|---|---|"
    assert len(lines) == 2


def test_render_markdown_with_metrics() -> None:
    summary = {
        "variants": {
            "baseline": {
                "success_rate": 0.75,
                "metrics": {
                    "turns": {"median": 10.0, "min": 5.0, "max": 20.0},
                    "cost": {"median": 0.05, "min": 0.01, "max": 0.1},
                },
            },
        },
    }
    md = render_markdown(summary)
    assert "| baseline | turns | 10 | 5 | 20 | 75% |" in md
    assert "| baseline | cost | 0.05 | 0.01 | 0.1 | 75% |" in md


def test_render_markdown_variant_without_metrics() -> None:
    summary = {
        "variants": {
            "empty": {"success_rate": 0.0, "metrics": {}},
        },
    }
    md = render_markdown(summary)
    assert "| empty | — | — | — | — | 0% |" in md


def test_render_markdown_missing_success_rate() -> None:
    summary = {
        "variants": {
            "v": {"metrics": {"m": {"median": 1.0, "min": 1.0, "max": 1.0}}},
        },
    }
    md = render_markdown(summary)
    assert "—" in md
