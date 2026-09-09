import json
import os
import sys
from pathlib import Path

import pytest

# Ensure mock mode before importing scaffold
os.environ["USE_MOCK_DATA"] = "true"

STARTER_DIR = Path(__file__).resolve().parent.parent / "starter"
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

from repurposetx import workflow as scaffold


def test_action_planning_agent_canonical_order():
    planner = scaffold.ActionPlanningAgent()
    plan = planner.create_plan("TMEM97", "non-alcoholic steatohepatitis")
    assert plan.objective
    assert [s["task_type"] for s in plan.steps] == [
        "data_mining",
        "enrichment",
        "scoring",
        "roadmap",
    ]


def test_routing_agent_varies_strategy():
    router = scaffold.RoutingAgent()
    halo = scaffold.DrugCandidate(
        chembl_id="CHEMBL53",
        name="Haloperidol",
        max_phase=4,
        pchembl_value=8.5,
        mechanism_of_action="Sigma receptor modulator",
    )
    pb28 = scaffold.DrugCandidate(
        chembl_id="CHEMBL404539",
        name="PB28",
        max_phase=0,
        pchembl_value=7.8,
        mechanism_of_action="",
    )
    r_halo = router.route_enrichment_strategy(halo, "TMEM97", "non-alcoholic steatohepatitis")
    r_pb28 = router.route_enrichment_strategy(pb28, "TMEM97", "non-alcoholic steatohepatitis")

    assert r_halo.inputs["literature_strategy"] == "target_focused"
    assert r_halo.inputs["safety_strategy"] == "comprehensive"
    assert r_pb28.inputs["literature_strategy"] == "disease_focused"
    assert r_pb28.inputs["safety_strategy"] == "faers_only"


def test_data_mining_agent_sequential_and_sorted():
    miner = scaffold.DataMiningAgent()
    candidates, target_id = miner.run("TMEM97", "non-alcoholic steatohepatitis")
    assert target_id == "CHEMBL_TARGET_MOCK"
    assert len(candidates) >= 5
    # Haloperidol should be deduplicated across ChEMBL & Open Targets
    halo = next(c for c in candidates if c.chembl_id == "CHEMBL53")
    assert halo.source == "both"
    assert halo.mechanism_of_action == "Sigma receptor modulator"
    # Verify descending sort by (pchembl_value, max_phase)
    keys = [(c.pchembl_value, c.max_phase) for c in candidates]
    assert keys == sorted(keys, reverse=True)


def test_literature_agent_prompt_chaining_and_strategies():
    lit = scaffold.LiteratureAgent()
    cand = scaffold.DrugCandidate(
        chembl_id="CHEMBL53",
        name="Haloperidol",
        synonyms=["Haldol"],
        max_phase=4,
    )
    enriched = lit.enrich(cand, "TMEM97", "non-alcoholic steatohepatitis", "broad_search")
    assert len(enriched.provenance.pubmed_queries_tried) <= scaffold.MAX_PUBMED_QUERIES_PER_CANDIDATE
    assert any("TMEM97" in q for q in enriched.provenance.pubmed_queries_tried)
    assert any("non-alcoholic steatohepatitis" in q for q in enriched.provenance.pubmed_queries_tried)
    assert len(enriched.pubmed_articles) == len(set(enriched.provenance.pubmed_pmids))
    assert enriched.literature_support_level == "moderate"
    assert enriched.literature_strength == 6
    assert enriched.literature_supporting_pmids == ["31234567"]


def test_literature_agent_unsearchable_name():
    lit = scaffold.LiteratureAgent()
    cand = scaffold.DrugCandidate(chembl_id="CHEMBL999999", name="CHEMBL999999")
    enriched = lit.enrich(cand, "TMEM97", "non-alcoholic steatohepatitis", "target_focused")
    assert enriched.literature_support_level == "none"
    assert enriched.literature_strength == 0
    assert "No searchable name" in enriched.literature_summary


def test_scoring_components_and_weighted_total():
    ev = scaffold.EvaluationAgent()
    c1 = scaffold.DrugCandidate(
        name="DrugA",
        pchembl_value=8.5,          # 10
        literature_strength=6,      # 6
        safety_flags=["BOXED_WARNING"],  # 3
        faers_event_count=100,
        max_phase=4,                # 10
        disease_relevance_score=0.5,  # 5
        is_enriched=True,
    )
    ev._score_candidates([c1])
    assert c1.scores == {
        "target_binding": 10.0,
        "literature_support": 6.0,
        "safety_profile": 3.0,
        "development_stage": 10.0,
        "disease_relevance": 5.0,
    }
    expected = 10 * 0.28 + 6 * 0.22 + 3 * 0.22 + 10 * 0.18 + 5 * 0.10
    assert pytest.approx(c1.total_score, rel=1e-6) == expected


def test_evaluator_optimizer_persistence_across_iterations(monkeypatch):
    ev = scaffold.EvaluationAgent()
    c1 = scaffold.DrugCandidate(
        name="DrugA",
        normalized_name="druga",
        pchembl_value=8.2,
        literature_strength=5,
        safety_flags=[],
        faers_event_count=10,
        max_phase=4,
        disease_relevance_score=0.0,
        is_enriched=True,
    )
    c2 = scaffold.DrugCandidate(
        name="DrugB",
        normalized_name="drugb",
        pchembl_value=7.5,
        literature_strength=8,
        safety_flags=[],
        faers_event_count=0,
        max_phase=2,
        disease_relevance_score=0.0,
        is_enriched=True,
    )

    critiques = iter([
        "DrugB has stronger literature support and should be boosted.",
        "Rankings are appropriate after adjustment.",
    ])

    def fake_call_llm(prompt, temperature=0):
        if "critique" in prompt.lower() and "rankings" in prompt.lower():
            return next(critiques)
        return "Solid rationale."

    def fake_call_llm_json(prompt, fallback=None):
        return [
            {
                "drug_name": "DrugB",
                "component": "literature_support",
                "adjustment": 5.0,  # Should be clamped to +2.0
                "reason": "Strong experimental support",
            }
        ]

    monkeypatch.setattr(ev, "_call_llm", fake_call_llm)
    monkeypatch.setattr(ev, "_call_llm_json", fake_call_llm_json)

    ranked, history = ev.score_and_rank([c1, c2], "TMEM97", "NASH", max_iterations=2)
    assert len(history) == 2
    assert history[0]["approved"] is False
    assert history[1]["approved"] is True
    assert len(history[0]["adjustments"]) == 1
    adj = history[0]["adjustments"][0]
    assert adj["adjustment"] == 2.0  # clamped
    assert adj["old_component_score"] == 8.0
    assert adj["new_component_score"] == 10.0  # persisted into iteration 2!
    drug_b = next(c for c in ranked if c.name == "DrugB")
    assert drug_b.scores["literature_support"] == 10.0


def test_end_to_end_mock_orchestration(tmp_path):
    orchestrator = scaffold.DrugRepurposingOrchestrator()
    result = orchestrator.run("TMEM97", "non-alcoholic steatohepatitis", max_candidates=5)

    assert len(result.candidates) == 5
    assert all(c.is_enriched for c in result.candidates)
    assert result.audit_log.candidates_enriched == 5
    assert result.audit_log.llm_calls > 0
    assert len(result.audit_log.routing_decisions) == 5
    assert len(result.audit_log.steps_executed) == 4
    assert len(result.ranking_history) >= 1
    assert "Validation Roadmap" in result.validation_roadmap

    scaffold.export_results(result, output_dir=str(tmp_path))
    csv_file = tmp_path / "candidates_tmem97_non_alcoholic_steatohepatitis.csv"
    json_file = tmp_path / "audit_tmem97_non_alcoholic_steatohepatitis.json"
    assert csv_file.exists()
    assert json_file.exists()
    audit_payload = json.loads(json_file.read_text())
    assert audit_payload["audit_log"]["candidates_enriched"] == 5
    assert len(audit_payload["ranking_history"]) >= 1


def test_sequential_workflow_logs_emitted(caplog):
    import logging
    miner = scaffold.DataMiningAgent()
    with caplog.at_level(logging.INFO, logger="DrugRepurposing"):
        miner.run("TMEM97", "non-alcoholic steatohepatitis")
    messages = "\n".join(r.message for r in caplog.records)
    assert "Step 1/3:" in messages
    assert "Step 2/3:" in messages
    assert "Step 3/3:" in messages


def test_literature_filters_short_uppercase_acronyms(monkeypatch):
    lit = scaffold.LiteratureAgent()
    cand = scaffold.DrugCandidate(
        chembl_id="CHEMBL4297605",
        name="ROLUPERIDONE",
        synonyms=["FMI", "MIN-101 FREE BASE", "Roluperidone"],
    )
    tried = []

    def fake_pubmed(q, max_results=3):
        tried.append(q)
        return []

    monkeypatch.setattr(scaffold, "query_pubmed", fake_pubmed)
    lit.enrich(cand, "TMEM97", "non-alcoholic steatohepatitis", "disease_focused")
    assert all('"FMI"' not in q for q in tried)
    assert any('"TMEM97"' in q for q in tried)  # fallback complementary query used within 3-query cap
    assert len(tried) <= scaffold.MAX_PUBMED_QUERIES_PER_CANDIDATE


def test_ranking_history_captures_pre_adjustment_snapshot(monkeypatch):
    ev = scaffold.EvaluationAgent()
    c1 = scaffold.DrugCandidate(
        name="DrugA",
        normalized_name="druga",
        pchembl_value=8.2,
        literature_strength=5,
        safety_flags=[],
        faers_event_count=10,
        max_phase=4,
        disease_relevance_score=0.0,
        is_enriched=True,
    )
    c2 = scaffold.DrugCandidate(
        name="DrugB",
        normalized_name="drugb",
        pchembl_value=7.5,
        literature_strength=5,
        safety_flags=[],
        faers_event_count=0,
        max_phase=2,
        disease_relevance_score=0.0,
        is_enriched=True,
    )
    critiques = iter(["Needs refinement.", "Rankings are appropriate."])
    monkeypatch.setattr(ev, "_call_llm", lambda prompt, temperature=0: next(critiques) if "critique" in prompt.lower() else "Rationale")
    monkeypatch.setattr(ev, "_call_llm_json", lambda prompt, fallback=None: [
        {"drug_name": "DrugB", "component": "literature_support", "adjustment": 2.0, "reason": "Boost"}
    ])

    _, history = ev.score_and_rank([c1, c2], "TMEM97", "NASH", max_iterations=2)
    assert len(history) == 2
    iter1_b = next(r for r in history[0]["rankings"] if r["name"] == "DrugB")
    iter2_b = next(r for r in history[1]["rankings"] if r["name"] == "DrugB")
    assert iter1_b["scores"]["literature_support"] == 5.0
    assert iter2_b["scores"]["literature_support"] == 7.0

