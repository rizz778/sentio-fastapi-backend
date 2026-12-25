"""
Consolidated Memory Service
===========================
Orchestrates single-pass long-term memory operations after each model turn:
1. Generates rolling clinical session summary.
2. Salience Gatekeeper extracts episodic memories (conflicts, breakthroughs, spikes).
3. Generates vector embeddings via Google GenAI (text-embedding-004).
4. Persists rolling summary to Redis cache and MongoDB.
5. Persists salient structured episodes to MongoDB Atlas Vector Index via MemoryClient.
"""

import asyncio
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from core.config import settings
from core.telemetry import telemetry
from prompts.memory_consolidation import build_memory_consolidation_prompt
from services.redis_service import redis_service
from clients.node.session import session_client
from clients.node.memory import memory_client

logger = logging.getLogger(__name__)


class MemoryService:
    """
    Manages session summaries and episodic memory extraction, embedding, and retrieval.
    """

    def __init__(self):
        self._client: Optional[genai.Client] = None

    def _get_client(self) -> Optional[genai.Client]:
        """Lazy initialization of the Google GenAI client with explicit API version."""
        if self._client is None:
            api_key = settings.GEMINI_API_KEY
            if not api_key:
                logger.warning("[MemoryService] GEMINI_API_KEY is not set.")
                return None
            api_version = getattr(settings, "GEMINI_API_VERSION", "v1beta") or "v1beta"
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(api_version=api_version),
            )
        return self._client

    # ── Vector Embeddings ───────────────────────────────────────────────────────

    def embed_text(self, text: str) -> List[float]:
        """
        Synchronously generates a 768-dimensional float embedding using Gemini embedding model.
        """
        if not text or not text.strip():
            return []

        client = self._get_client()
        if not client:
            return []

        target_model = getattr(settings, "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001") or "gemini-embedding-001"
        candidate_models = [target_model, "gemini-embedding-001", "models/gemini-embedding-001"]
        # Remove duplicates while preserving order
        candidate_models = list(dict.fromkeys(candidate_models))
        embed_start = time.perf_counter()

        for model_name in candidate_models:
            # 1. Try with output_dimensionality=768 for compact vector indexing
            try:
                response = client.models.embed_content(
                    model=model_name,
                    contents=text.strip(),
                    config=types.EmbedContentConfig(output_dimensionality=768),
                )
                if response.embeddings and len(response.embeddings) > 0:
                    values = response.embeddings[0].values
                    if values and isinstance(values, list):
                        telemetry.increment("embeddings_generated")
                        telemetry.record_latency(
                            "embedding_ms",
                            (time.perf_counter() - embed_start) * 1000.0,
                            extra={"model": model_name, "dims": len(values)},
                        )
                        logger.debug(f"[MemoryService] Generated {len(values)}-dim embedding with '{model_name}'")
                        return values
            except Exception as e:
                logger.debug(f"[MemoryService] Configured embedding attempt with '{model_name}' failed: {e}")

            # 2. Fallback without config
            try:
                response = client.models.embed_content(
                    model=model_name,
                    contents=text.strip(),
                )
                if response.embeddings and len(response.embeddings) > 0:
                    values = response.embeddings[0].values
                    if values and isinstance(values, list):
                        telemetry.increment("embeddings_generated")
                        telemetry.record_latency(
                            "embedding_ms",
                            (time.perf_counter() - embed_start) * 1000.0,
                            extra={"model": model_name, "dims": len(values)},
                        )
                        logger.debug(f"[MemoryService] Generated standard embedding with '{model_name}'")
                        return values
            except Exception as e:
                logger.warning(
                    f"[MemoryService] Embedding generation attempt with '{model_name}' failed: {e}"
                )

        telemetry.increment("embeddings_failed")
        telemetry.record_latency("embedding_ms", (time.perf_counter() - embed_start) * 1000.0, extra={"error": True})
        logger.error(f"[MemoryService] All embedding attempts failed for text ({len(text)} chars)")
        return []

    async def embed_text_async(self, text: str) -> List[float]:
        """Asynchronous wrapper for vector embedding generation."""
        return await asyncio.to_thread(self.embed_text, text)

    # ── Consolidated Memory Generation ──────────────────────────────────────────

    def generate_consolidation_sync(
        self,
        existing_summary: str,
        user_text: str,
        model_text: str,
        recent_context: Optional[List[Dict[str, Any]]] = None,
        candidate_episodes: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Executes single LLM call for rolling summary, episodic gatekeeper, and existing-episode updates.
        """
        client = self._get_client()
        if not client:
            return {"updatedSummary": existing_summary, "salientEpisode": None, "episodeUpdates": []}

        prompt = build_memory_consolidation_prompt(
            existing_summary=existing_summary,
            user_text=user_text,
            model_text=model_text,
            recent_context=recent_context,
            candidate_episodes=candidate_episodes,
        )
        start = time.perf_counter()

        try:
            response = client.models.generate_content(
                model=settings.GEMINI_TEXT_MODEL,
                contents=prompt,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            token_stats = telemetry.extract_usage_tokens(response)
            telemetry.record_latency("memory_consolidation_llm_ms", elapsed_ms)
            telemetry.record_tokens("memory_llm", **token_stats)

            raw_text = ""
            if (
                response.candidates
                and response.candidates[0].content
                and response.candidates[0].content.parts
            ):
                text_parts = [
                    p.text
                    for p in response.candidates[0].content.parts
                    if getattr(p, "text", None)
                ]
                raw_text = "".join(text_parts).strip()
            if not raw_text:
                raw_text = (getattr(response, "text", None) or "").strip()

            cleaned = re.sub(r"^```(?:json)?|```$", "", raw_text.strip(), flags=re.MULTILINE).strip()

            try:
                data = json.loads(cleaned)
                if isinstance(data, dict):
                    data.setdefault("episodeUpdates", [])
                    return data
            except Exception as json_err:
                logger.warning(
                    f"[MemoryService] JSON parsing failed ({json_err}). Extracting text fallback."
                )

            # Fallback if strict JSON parsing fails
            return {
                "updatedSummary": cleaned if len(cleaned) < 1000 else existing_summary,
                "salientEpisode": None,
                "episodeUpdates": [],
            }

        except Exception as e:
            telemetry.increment("memory_consolidation_errors")
            logger.error(f"[MemoryService] Memory consolidation call failed: {e}", exc_info=True)
            return {"updatedSummary": existing_summary, "salientEpisode": None, "episodeUpdates": []}

    async def _collect_candidate_episodes(
        self,
        session_id: str,
        user_id: Optional[str],
        auth_token: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Combines session-recalled episodes and open (unresolved/ongoing) episodes, deduplicated by ID."""
        recalled_task = asyncio.create_task(redis_service.get_recalled_episodes(session_id))
        open_task = (
            asyncio.create_task(
                memory_client.fetch_user_episodes(
                    user_id=user_id, status="open", limit=6, auth_token=auth_token
                )
            )
            if user_id
            else None
        )
        recalled = await recalled_task
        open_eps = await open_task if open_task else []

        by_id: Dict[str, Dict[str, Any]] = {}
        for ep in open_eps + recalled:
            ep_id = str(ep.get("_id") or ep.get("id") or "").strip()
            if ep_id:
                by_id[ep_id] = ep
        return list(by_id.values())[:10]

    async def _apply_episode_updates(
        self,
        updates: Any,
        *,
        user_id: Optional[str],
        session_id: str,
        candidate_episodes: List[Dict[str, Any]],
        auth_token: Optional[str],
    ) -> int:
        """Applies async episode status/coping/summary updates (with lookupQuery fallback and re-embedding)."""
        if not user_id or not isinstance(updates, list) or not updates:
            return 0

        candidate_ids = {
            str(ep.get("_id") or ep.get("id") or "").strip()
            for ep in candidate_episodes
            if ep.get("_id") or ep.get("id")
        }
        updated_count = 0

        for upd in updates[:3]:
            if not isinstance(upd, dict):
                continue
            target_id = str(upd.get("episodeId") or "").strip() or None
            if target_id and target_id not in candidate_ids:
                # Ignore unrecognized IDs unless lookupQuery can verify
                target_id = None

            if not target_id:
                lookup_query = (upd.get("lookupQuery") or "").strip()
                person = (upd.get("person") or "").strip() or None
                if not lookup_query:
                    continue
                matches = await self.query_episodes(
                    user_id=user_id,
                    query_text=lookup_query,
                    person=person,
                    limit=1,
                    auth_token=auth_token,
                    min_score=0.68,
                )
                if matches:
                    target_id = str(matches[0].get("_id") or "").strip() or None
            if not target_id:
                continue

            res_status = (upd.get("resolutionStatus") or "").strip() or None
            if res_status not in (None, "unresolved", "ongoing", "resolved"):
                res_status = None
            coping = upd.get("copingAttempted")
            if coping is not None:
                coping = str(coping).strip()

            new_summary = (upd.get("updatedEventSummary") or "").strip() or None
            new_embedding: Optional[List[float]] = None
            if new_summary:
                vec = await self.embed_text_async(new_summary)
                if vec:
                    new_embedding = vec

            patched = await memory_client.patch_episode(
                user_id=user_id,
                episode_id=target_id,
                resolution_status=res_status,
                coping_attempted=coping,
                event_summary=new_summary,
                embedding=new_embedding,
                auth_token=auth_token,
            )
            if patched:
                updated_count += 1
                telemetry.increment("episodes_updated")
                await redis_service.cache_recalled_episodes(session_id, [patched])
                logger.info(
                    f"[MemoryService] 🔄 Async-updated episode {target_id} -> status={patched.get('resolutionStatus')}"
                )

        return updated_count

    async def consolidate_memory_async(
        self,
        session_id: str,
        user_text: str,
        model_text: str,
        auth_token: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Consolidates long-term memory after a model response turn:
        1. Fetches current session summary, recent turns, and candidate (open + recalled) episodes.
        2. Executes single-pass consolidated LLM call in a background thread.
        3. Writes updated rolling summary to Redis and MongoDB.
        4. Applies async updates to existing episodes (including lookup + re-embedding if summary changed).
        5. If a new salient episode was detected, computes vector embedding and creates episode record.
        """
        total_start = time.perf_counter()
        try:
            # 1. Fetch existing summary (Redis -> Mongo fallback)
            existing_summary = await redis_service.get_session_summary(session_id)
            if not existing_summary:
                session_data = await session_client.fetch_session_data(
                    session_id=session_id, auth_token=auth_token, user_id=user_id
                )
                if session_data and isinstance(session_data, dict):
                    existing_summary = session_data.get("conversationSummary") or ""

            existing_summary = (existing_summary or "").strip()

            # 2. Fetch recent conversation messages + candidate existing episodes in parallel
            recent_context, candidate_episodes = await asyncio.gather(
                redis_service.get_recent_messages(session_id, count=6),
                self._collect_candidate_episodes(session_id, user_id, auth_token),
            )

            # 3. Call LLM for consolidated evaluation
            result = await asyncio.to_thread(
                self.generate_consolidation_sync,
                existing_summary,
                user_text,
                model_text,
                recent_context,
                candidate_episodes,
            )

            # 4. Handle updated rolling summary
            updated_summary = (result.get("updatedSummary") or "").strip()
            if updated_summary and updated_summary != existing_summary:
                await redis_service.set_session_summary(session_id, updated_summary)
                await session_client.patch_session_summary(
                    session_id=session_id,
                    summary=updated_summary,
                    auth_token=auth_token,
                    user_id=user_id,
                )
                telemetry.increment("summaries_updated")
                logger.info(
                    f"[MemoryService] Session summary updated for session {session_id} (~{len(updated_summary.split())} words)"
                )

            # 5. Apply async updates to existing episodes
            updates_applied = await self._apply_episode_updates(
                result.get("episodeUpdates"),
                user_id=user_id,
                session_id=session_id,
                candidate_episodes=candidate_episodes,
                auth_token=auth_token,
            )

            # 6. Handle new salient episodic memory
            salient_episode = result.get("salientEpisode")
            is_salient = False
            if (
                isinstance(salient_episode, dict)
                and salient_episode.get("isSalient")
                and user_id
            ):
                event_summary = (salient_episode.get("eventSummary") or "").strip()
                if event_summary:
                    is_salient = True
                    embedding = await self.embed_text_async(event_summary)
                    if embedding:
                        salient_episode["embedding"] = embedding

                    created_ep = await memory_client.create_episode(
                        user_id=user_id,
                        session_id=session_id,
                        episode_data=salient_episode,
                        auth_token=auth_token,
                    )
                    if created_ep:
                        telemetry.increment("episodes_extracted")
                        logger.info(
                            f"[MemoryService] 💾 Salient episode stored for user {user_id} ({salient_episode.get('eventType')}): '{event_summary[:50]}...'"
                        )
            if not is_salient:
                telemetry.increment("episodes_skipped")

            telemetry.record_latency(
                "memory_consolidation_total_ms",
                (time.perf_counter() - total_start) * 1000.0,
                session_id=session_id,
                extra={"salient": is_salient, "updated": updates_applied},
            )
            return result

        except Exception as e:
            telemetry.increment("memory_consolidation_errors")
            logger.error(
                f"[MemoryService] Error consolidating memory for session {session_id}: {e}",
                exc_info=True,
            )
            return {"updatedSummary": "", "salientEpisode": None, "episodeUpdates": []}

    # ── Retrieval Operations ────────────────────────────────────────────────────

    async def query_episodes(
        self,
        user_id: str,
        query_text: Optional[str] = None,
        limit: int = 3,
        auth_token: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        event_type: Optional[str] = None,
        person: Optional[str] = None,
        status: Optional[str] = None,
        min_score: float = 0.64,
    ) -> List[Dict[str, Any]]:
        """
        Embeds the model-supplied semantic query (when provided) and executes hybrid
        vector + metadata similarity search across user episodes. Supports pure
        metadata/date queries when query_text is omitted.
        """
        has_filters = any([start_date, end_date, event_type, person, status])
        if not user_id or (not query_text and not has_filters):
            return []

        query_vector: Optional[List[float]] = None
        if query_text and query_text.strip():
            query_vector = await self.embed_text_async(query_text.strip())
            if not query_vector and not has_filters:
                logger.warning("[MemoryService] Could not generate embedding for search query.")
                return []

        return await memory_client.search_episodes(
            user_id=user_id,
            query_vector=query_vector,
            limit=limit,
            auth_token=auth_token,
            start_date=start_date,
            end_date=end_date,
            event_type=event_type,
            person=person,
            status=status,
            min_score=min_score if query_vector else None,
        )

    async def recall_unresolved_episodes(
        self,
        user_id: str,
        limit: int = 5,
        auth_token: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetches unresolved episodic memories for proactive session-start recall.
        """
        if not user_id:
            return []
        return await memory_client.fetch_user_episodes(
            user_id=user_id,
            status="unresolved",
            limit=limit,
            auth_token=auth_token,
        )


memory_service = MemoryService()
