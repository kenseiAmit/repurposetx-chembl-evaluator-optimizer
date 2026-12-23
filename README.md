<div align="center">
  <img src="assets/hero-banner.svg" alt="RepurposeTx Banner" width="100%"/>
  <br/><br/>
  <a href="https://github.com/kenseiAmit/repurposetx-chembl-evaluator-optimizer/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/kenseiAmit/repurposetx-chembl-evaluator-optimizer/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI" alt="CI"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT"/></a>
  <a href="https://kenseiamit.github.io"><img src="https://img.shields.io/badge/Portfolio-kenseiamit.github.io-0EA5E9?style=for-the-badge" alt="Portfolio"/></a>
</div>

# RepurposeTx — 6-Agent ChEMBL + Open Targets Drug-Repositioning Engine

An end-to-end multi-agent drug repositioning pipeline implementing **Task Decomposition**, **Dynamic LLM Routing**, **Sequential ChEMBL + Open Targets Mining**, **2-Step PubMed Prompt Chaining**, and a **Bounded `[-2, +2]` Evaluator–Optimizer Refinement Loop**, verified live on **`TMEM97` in Non-Alcoholic Steatohepatitis (NASH)**.

<p align="center">
  <img src="assets/live-demo.svg" alt="RepurposeTx Live CLI Demo" width="100%"/>
</p>

## System Architecture

<p align="center">
  <img src="docs/images/architecture_blueprint.png" alt="RepurposeTx Architecture Blueprint" width="100%"/>
</p>

## Live Benchmark (`TMEM97` / `non-alcoholic steatohepatitis`)

- **15 unique ChEMBL compounds** mined and merged; top 5 enriched across PubMed and FAERS (`20` LLM calls).
- **Safety Critique Flip:** `PITOLISANT HYDROCHLORIDE` (`HIGH_SERIOUS_RATIO` FAERS flag) dropped from `5.70 -> 5.26` across 2 critique iterations while **`SIRAMESINE`** (`pChEMBL = 9.92`, Phase 2) rose `5.64 -> 5.86` to claim `#1`, followed by **`ROLUPERIDONE`** (`5.56`, Phase 3) and **`NEMONAPRIDE`** (`4.98`, Phase 2).

<p align="center">
  <img src="docs/images/evaluator_optimizer_iterations.png" alt="Evaluator-Optimizer Iterations" width="49%"/>
  <img src="docs/images/tmem97_candidate_scores.png" alt="TMEM97 Candidate Scores" width="49%"/>
</p>


### Additional Empirical Telemetry

![TMEM97 / NASH Candidate pChEMBL Affinity, Phase & FAERS Safety Gate](docs/images/chembl_potency_phase_safety_matrix.png)

## Quick Start & Offline Verification

```bash
pip install -r requirements-ci.txt
USE_MOCK_DATA=true PYTHONPATH=src pytest -q
USE_MOCK_DATA=true PYTHONPATH=src python -m repurposetx.cli
```
