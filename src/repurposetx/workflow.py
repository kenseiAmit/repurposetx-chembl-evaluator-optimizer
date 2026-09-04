"""
Drug Repositioning Agentic Workflow - Student Scaffold
=======================================================

CAPSTONE PROJECT: Build an agentic workflow for drug repurposing

You will implement a multi-agent system that:
1. Plans a drug repurposing investigation (ActionPlanningAgent)
2. Routes tasks to specialized agents (RoutingAgent)
3. Mines biomedical databases for candidate drugs (DataMiningAgent)
4. Enriches candidates with literature and safety data (LiteratureAgent, SafetyAgent)
5. Scores and ranks candidates using an evaluator-optimizer loop (EvaluationAgent)
6. Generates a validation roadmap (EvaluationAgent)

LEARNING OBJECTIVES DEMONSTRATED:
- Sequential workflows (DataMiningAgent)
- Prompt chaining (LiteratureAgent: search -> assess)
- LLM-based routing (RoutingAgent)
- Evaluator-optimizer pattern (EvaluationAgent)
- Multi-agent orchestration (DrugRepurposingOrchestrator)

ESTIMATED TIME: 6-7 hours

HOW TO RUN:
    # Mock mode (no API keys needed - use for development)
    USE_MOCK_DATA=true python scaffold.py

    # Live mode (requires API keys)
    OPENAI_API_KEY=your_key python scaffold.py

INSTRUCTIONS:
    Search for "TODO" comments - there are 10 tasks to complete.
    Each TODO includes hints and expected behavior.

    Focus on:
    - Writing effective prompts that produce structured JSON output
    - Implementing the workflow patterns (sequential, chaining, eval-optimizer)
    - Understanding how agents coordinate through the orchestrator
"""

import os
import json
import time
import logging
import requests
import re
import unicodedata
import pandas as pd
import sys
import hashlib
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

# Ensure ls_action_space is importable whether run from project/ or project/starter/
_HERE = Path(__file__).resolve().parent
for _candidate_root in (_HERE.parent.parent, _HERE.parent, _HERE):
    if (_candidate_root / "ls_action_space").is_dir() and str(_candidate_root) not in sys.path:
        sys.path.insert(0, str(_candidate_root))

# =============================================================================
# API QUERY FUNCTIONS TO OBTAIN DATA  (PROVIDED - DO NOT MODIFY)
# =============================================================================

import ls_action_space.action_space as _action_space_mod
from ls_action_space.action_space import (
    query_chembl,        # Query ChEMBL for compounds active against a gene target
    query_opentargets,   # Query Open Targets for known drugs for a gene target
    query_pubmed as _live_query_pubmed,  # Search PubMed and return article summaries for a term
    query_faers,         # Query FDA FAERS for adverse event counts/reactions for a drug name
    query_fda_labels,    # Query FDA drug labels for boxed warnings (and whether a label was found)
)

# =============================================================================
# CONFIGURATION (PROVIDED - DO NOT MODIFY)
# =============================================================================

if not load_dotenv(".env"):
    load_dotenv(_HERE.parent / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DrugRepurposing")
logger.setLevel(logging.INFO)
if not logging.getLogger().handlers and not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(_handler)

USE_MOCK_DATA = os.getenv("USE_MOCK_DATA", "false").lower() == "true"
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
FIXED_MOCK_ISO_TS = "2025-01-15T00:00:00"

CACHE_DIR = os.getenv("CACHE_DIR", "./cache")
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "true").lower() == "true"

# Scope control
MAX_CANDIDATES_TO_ENRICH = int(os.getenv("MAX_CANDIDATES_TO_ENRICH", "5"))
TOP_N_DISPLAY = int(os.getenv("TOP_N_DISPLAY", "3"))
MAX_PUBMED_QUERIES_PER_CANDIDATE = 3
MAX_PUBMED_ARTICLES_PER_CANDIDATE = 5
MAX_CHEMBL_ACTIVITIES = 200
MAX_CHEMBL_COMPOUNDS = 15

REQUIRED_TASK_TYPES = ["data_mining", "enrichment", "scoring", "roadmap"]

# Agent registry for routing
AGENT_REGISTRY = {
    "data_mining": "DataMiningAgent",
    "enrichment": "LiteratureAgent + SafetyAgent",
    "scoring": "EvaluationAgent",
    "roadmap": "EvaluationAgent",
}


# =============================================================================
# OPENAI CLIENT SETUP (PROVIDED - DO NOT MODIFY)
# =============================================================================

def init_openai_client():
    """Initialize OpenAI client."""
    if USE_MOCK_DATA:
        logger.info("Mock mode enabled - skipping OpenAI client initialization")
        return None

    # For production (Vocareum): use OPENAI_API_KEY with base_url
    # For local testing: use OPENAI_API_KEY without base_url
    udacity_key = os.getenv("OPENAI_API_KEY")
    local_key = os.getenv("OPENAI_API_KEY")

    if udacity_key:
        from openai import OpenAI
        return OpenAI(api_key=udacity_key, base_url="https://api.openai.com/v1")
    elif local_key:
        from openai import OpenAI
        return OpenAI(api_key=local_key)
    else:
