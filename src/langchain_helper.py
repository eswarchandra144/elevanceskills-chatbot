"""Backwards-compatible LangChain/KB helper extended with production KB pipeline and optional Gemini LLM."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from dotenv import load_dotenv

from src.kb_pipeline import KnowledgeBasePipeline, PipelineRunResult
from src.monitoring import utc_now
from src.security import ActorContext

load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PIPELINE_SINGLETON: Optional[KnowledgeBasePipeline] = None


def get_pipeline(project_root: str | Path | None = None) -> KnowledgeBasePipeline:
    """Return a shared KnowledgeBasePipeline instance for the project."""
    global _PIPELINE_SINGLETON
    if project_root is not None:
        return KnowledgeBasePipeline(project_root=project_root)
    if _PIPELINE_SINGLETON is None:
        _PIPELINE_SINGLETON = KnowledgeBasePipeline(project_root=_PROJECT_ROOT)
    return _PIPELINE_SINGLETON


def _optional_gemini_rewriter() -> Optional[Callable[[str, str], str]]:
    """Return a Gemini rewriter only when GOOGLE_API_KEY is explicitly configured."""
    api_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

        def _rewrite(question: str, context: str) -> str:
            prompt = (
                "Given the following verified context and question, answer using ONLY facts from the context. "
                "Do not invent any facts. If insufficient, reply \"I don't know.\"\n\n"
                f"CONTEXT:\n{context}\n\nQUESTION: {question}"
            )
            resp = client.models.generate_content(model=model_name, contents=prompt)
            return (resp.text or "").strip() or context

        return _rewrite
    except Exception:
        return None


def create_vector_db(
    *,
    actor: ActorContext = ActorContext(user_id="cli_admin", role="admin"),
    force_activate: bool = True,
) -> PipelineRunResult:
    """Build/update the versioned FAISS knowledge base from dataset/ (baseline compatible)."""
    pipeline = get_pipeline()
    return pipeline.run_update(
        source_dir=_PROJECT_ROOT / "dataset",
        actor=actor,
        now=utc_now(),
        force_activate=force_activate,
    )


def get_qa_chain(
    *,
    actor: ActorContext = ActorContext(user_id="guest", role="customer"),
    simulate_service_error: bool = False,
) -> Callable[[str], Dict[str, Any]]:
    """Return a callable QA chain compatible with the baseline chain(question) interface."""
    pipeline = get_pipeline()
    if pipeline.get_active_version_id() is None:
        create_vector_db(force_activate=True)
    rewriter = _optional_gemini_rewriter()

    def _run(query_or_payload: str | Dict[str, Any]) -> Dict[str, Any]:
        question = (
            query_or_payload.get("query", "")
            if isinstance(query_or_payload, dict)
            else str(query_or_payload)
        )
        return pipeline.answer_question(
            question,
            actor=actor,
            simulate_service_error=simulate_service_error,
            llm_rewriter=rewriter,
        )

    return _run


if __name__ == "__main__":
    result = create_vector_db()
    print("KB Update Result:", result.status, result.version_id)
    chain = get_qa_chain()
    print(chain("Do we have an EMI option?"))
