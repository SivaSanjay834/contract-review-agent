"""
Pytest fixtures: a fully OFFLINE, ISOLATED test environment.

* Environment variables are set BEFORE any `app` import, so the SQLite database,
  Chroma vector store and uploads all live in a temporary folder. Checkpoints and
  report files are redirected too. Your real data/ folder and .env API key are never
  touched or used.
* `FakeEmbedder`  - deterministic bag-of-words hashing embedder (no model download).
* `FakeChat`      - rule-based stand-in for the LLM that answers the real prompts with
                    schema-valid JSON copied from the real contract text. Modes let tests
                    simulate provider timeouts, number-dropping quotes and hallucinations.
* Session setup  - creates tables, indexes PB-CSA-001, seeds demo users/matters and
                    loads the index manifest exactly like scripts/init_db.py.

Run:  pytest            (from the project root, venv active)
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

# ----------------------------------------------------------------------
# 1. Isolated environment (must happen before importing `app`)
# ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TMP_ROOT = Path(tempfile.mkdtemp(prefix="cra-tests-"))

os.environ.update({
    "APP_ENV": "test",
    "LOG_LEVEL": "WARNING",
    "DATABASE_URL": f"sqlite:///{(TMP_ROOT / 'test.db').as_posix()}",
    "VECTOR_STORE_DIR": str(TMP_ROOT / "vector_store"),
    "UPLOAD_DIR": str(TMP_ROOT / "uploads"),
    "PLAYBOOK_DIR": str(PROJECT_ROOT / "data" / "playbooks"),
    "CONTRACTS_DIR": str(PROJECT_ROOT / "data" / "contracts"),
    "EMBEDDING_MODEL_NAME": "sentence-transformers/all-MiniLM-L6-v2",
    "CHROMA_COLLECTION": "test_playbooks",
    "RELEVANCE_THRESHOLD": "0.15",   # tuned for the hashing test embedder
    "CHUNK_SIZE": "700",
    "CHUNK_OVERLAP": "80",
    "TOP_K": "3",
    "LLM_PROVIDER": "groq",
    "LLM_MODEL": "test-model",
    "GROQ_API_KEY": "gsk_testkey_not_real_0000000000",
    "MAX_UPLOAD_MB": "1",
})
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from langchain_core.messages import AIMessage  # noqa: E402

import app.rag.embedder as embedder_module  # noqa: E402
import app.rag.indexer as indexer_module  # noqa: E402
import app.rag.retriever as retriever_module  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.llm.client import LLMClient, set_llm_client  # noqa: E402

CTR001_PATH = PROJECT_ROOT / "data" / "contracts" / "MTR-001" / "CTR-001_Nimbus_Veridian_MSA.pdf"
COUNSEL_RATIONALE = ("Reviewed every finding against PB-CSA-001 v1.2; escalations accepted for negotiation "
                     "and insufficient-evidence clauses assessed manually.")


# ----------------------------------------------------------------------
# 2. Stand-in embedder
# ----------------------------------------------------------------------
class FakeEmbedder(embedder_module.Embedder):
    """Deterministic 384-d hashed bag-of-words vectors (L2-normalised)."""

    fail = False

    def _load(self):  # noqa: ANN202
        return self

    @property
    def dimension(self) -> int:
        return 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise embedder_module.EmbeddingError("Simulated embedding model failure.")
        vectors = []
        for text in texts:
            v = [0.0] * 384
            for word in re.findall(r"[a-z]+", text.lower()):
                if len(word) > 3:
                    v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            vectors.append([x / norm for x in v])
        return vectors


FAKE_EMBEDDER = FakeEmbedder("sentence-transformers/all-MiniLM-L6-v2")
for module in (embedder_module, indexer_module, retriever_module):
    module.get_embedder = lambda: FAKE_EMBEDDER


# ----------------------------------------------------------------------
# 3. Stand-in LLM
# ----------------------------------------------------------------------
STATUS_BY_TYPE = {
    "Limitation of Liability": "ESCALATION",
    "Indemnification": "ESCALATION",
    "Renewal": "ESCALATION",
    "Termination": "ESCALATION",
    "Payment Terms": "ESCALATION",
    "Confidentiality": "ACCEPTABLE_FALLBACK",
    "Governing Law and Dispute Resolution": "COMPLIANT",
}
_UNTRUSTED_RE = re.compile(r"<untrusted_contract_text>\n(.*?)\n</untrusted_contract_text>", re.S)


class FakeChat:
    """
    Answers the real prompts with schema-valid JSON built from the prompt's own text.
    mode:
      "normal"        verbatim quotes
      "drop_numbers"  quotes two consecutive sub-clauses without their numbers (live gpt-oss pattern)
      "hallucinate"   invents a contract quote (must be caught by Validation)
      "fail"          raises `self.error` on every call (provider outage)
    """

    def __init__(self) -> None:
        self.mode = "normal"
        self.error: Exception | None = None
        self.prompts: list[str] = []
        self.calls = 0

    def invoke(self, messages):  # noqa: ANN001, ANN201
        self.calls += 1
        if self.mode == "fail":
            raise self.error or TimeoutError("timed out")
        system, user = messages[0].content, messages[1].content
        self.prompts.append(user)
        if "DECISION PROCEDURE" in system:
            payload = self._deviation(user)
        elif "Extract every obligation" in system:
            payload = self._obligations(user)
        else:
            payload = {"classifications": []}
        return AIMessage(content=json.dumps(payload),
                         usage_metadata={"input_tokens": len(user) // 4, "output_tokens": 120, "total_tokens": 0})

    def _deviation(self, user: str) -> dict:
        ctype = re.search(r"CLAUSE TYPE: (.+)", user).group(1).strip()
        text = _UNTRUSTED_RE.search(user).group(1)
        labels = re.findall(r'<evidence label="(E\d)"', user)
        evidence = re.search(r'<evidence label="E\d"[^>]*>\n(.*?)\n</evidence>', user, re.S).group(1)
        playbook_quote = re.search(r"Standard Position: ([^.]+\.)", evidence).group(1)
        lines = [ln for ln in text.split("\n") if ln.strip()]
        quote = lines[-1]
        if self.mode == "drop_numbers" and len(lines) >= 2:
            quote = "\n".join(re.sub(r"^\d+\.\d+ ", "", ln) for ln in lines[-2:])
        if self.mode == "hallucinate":
            quote = "The Supplier promises unlimited liability for everything forever."
        return {
            "status": STATUS_BY_TYPE.get(ctype, "DEVIATION"),
            "severity": "HIGH",
            "matched_position": "NONE",
            "summary": f"{ctype} clause departs from the approved playbook position.",
            "contract_quote": quote,
            "playbook_labels": labels[:1],
            "playbook_quote": playbook_quote,
            "rationale": f"Compared against {labels[0]}; the clause does not meet the standard position.",
        }

    def _obligations(self, user: str) -> dict:
        text = _UNTRUSTED_RE.search(user).group(1)
        obligations, term, term_quote = [], None, None
        for block in re.split(r"\n\n(?=\[)", text):
            head = re.match(r"\[([^\]]+)\]", block)
            if not head:
                continue
            number = head.group(1)
            for sentence in re.findall(r"\d+\.\d+ [^\n]*", block):
                if "12 months starting" in sentence:
                    term, term_quote = 12, sentence
                if " shall " not in sentence:
                    continue
                party = ("Supplier" if "Supplier shall" in sentence
                         else "Customer" if "Customer shall" in sentence else "Both parties")
                rel, recurrence, due_text = None, "ONE_OFF", None
                if m := re.search(r"within (\d+) days after the Effective Date", sentence):
                    rel = {"anchor": "EFFECTIVE_DATE", "amount": int(m.group(1)), "unit": "DAYS", "direction": "AFTER"}
                    due_text = m.group(0)
                if m := re.search(r"within (\d+) business days after the end of each calendar month", sentence):
                    rel = {"anchor": "EACH_MONTH_END", "amount": int(m.group(1)), "unit": "BUSINESS_DAYS",
                           "direction": "AFTER"}
                    recurrence, due_text = "MONTHLY", m.group(0)
                if "reasonable time" in sentence:
                    due_text = "within a reasonable time"
                if "maintain" in sentence or "keep confidential" in sentence:
                    recurrence = "ONGOING"
                obligations.append({
                    "clause_number": number, "description": sentence[4:120], "party": party,
                    "owner": "Not Evidenced", "contract_quote": sentence, "due_date": None,
                    "due_date_text": due_text, "relative_due": rel, "recurrence": recurrence,
                    "renewal_details": None, "notice_details": None,
                    "is_uncertain": False, "uncertainty_reason": None,
                })
            if "non-renewal at least 90 days" in block:
                sentence = re.search(r"2\.2 [^\n]*", block).group(0)
                obligations.append({
                    "clause_number": number,
                    "description": "Customer to serve non-renewal notice to avoid the 24-month auto-renewal",
                    "party": "Customer", "contract_quote": sentence,
                    "due_date_text": "at least 90 days before the end of the then-current term",
                    "relative_due": {"anchor": "INITIAL_TERM_END", "amount": 90, "unit": "DAYS", "direction": "BEFORE"},
                    "recurrence": "ANNUALLY", "renewal_details": "auto-renews for 24-month terms",
                    "notice_details": "written notice at least 90 days before term end",
                })
        return {"initial_term_months": term, "initial_term_quote": term_quote, "obligations": obligations}


FAKE_CHAT = FakeChat()


def install_llm(chat: FakeChat | None = None) -> None:
    set_llm_client(LLMClient(chat or FAKE_CHAT, provider="groq", model="test-model",
                             transient_retries=1, backoff_base=0.0))


# ----------------------------------------------------------------------
# 4. Session setup: schema, index, seed data, isolated runner
# ----------------------------------------------------------------------
def _load_init_db_module():
    spec = importlib.util.spec_from_file_location("init_db_script", PROJECT_ROOT / "scripts" / "init_db.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session", autouse=True)
def system():
    """Build the whole test system once per session."""
    from app.db.database import create_all_tables, session_scope
    from app.rag.indexer import index_directory
    from app.workflow import graph as graph_module
    from app.workflow.nodes import reporting as reporting_module
    from app.api import routes_runs as routes_runs_module

    settings = get_settings()
    settings.ensure_directories()

    # Redirect checkpoint and report output into the temp folder.
    graph_module.CHECKPOINT_DB = TMP_ROOT / "checkpoints.sqlite"
    reporting_module.REPORTS_DIR = TMP_ROOT / "reports"
    routes_runs_module.REPORTS_DIR = TMP_ROOT / "reports"

    create_all_tables(drop_first=True)
    reports = index_directory(reset=True)
    assert reports and reports[0].chunk_count == 8

    init_db = _load_init_db_module()
    with session_scope() as db:
        init_db.seed_users_and_matters(db)
        docs, rules, problems = init_db.load_knowledge_documents(db)
        assert docs == 1 and rules == 7 and not problems

    install_llm()
    runner = graph_module.WorkflowRunner(TMP_ROOT / "checkpoints.sqlite")
    graph_module._runner = runner
    yield {"runner": runner, "tmp": TMP_ROOT, "settings": settings}
    runner.close()
    graph_module._runner = None
    shutil.rmtree(TMP_ROOT, ignore_errors=True)


@pytest.fixture()
def fake_llm():
    """The shared FakeChat, reset to normal mode after each test."""
    FAKE_CHAT.mode, FAKE_CHAT.error = "normal", None
    FAKE_CHAT.prompts.clear()
    install_llm()
    yield FAKE_CHAT
    FAKE_CHAT.mode, FAKE_CHAT.error = "normal", None
    install_llm()


@pytest.fixture()
def runner(system):
    return system["runner"]


@pytest.fixture(scope="session")
def client(system):
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def paused_run(runner, fake_llm):
    """Factory: start CTR-001 in MTR-001 and return the paused RunResult."""
    def start(matter: str = "MTR-001", user: str = "reviewer.demo", path: Path = CTR001_PATH):
        return runner.start(matter, user, path)
    return start


@pytest.fixture()
def ctr001_text() -> str:
    from app.ingestion.pdf_parser import parse_pdf
    return parse_pdf(CTR001_PATH).full_text


def headers(user: str) -> dict[str, str]:
    return {"X-User": user}
