"""
Tool Definitions
================
Declarations and Gemini FunctionDeclaration schemas for client and agent tools.
Kept strictly separate from handler implementation logic and dispatching.
"""

from typing import Any, Dict, List

RECALL_PAST_MEMORIES_DEF: Dict[str, Any] = {
    "name": "recall_past_memories",
    "description": (
        "Search and retrieve the user's long-term episodic memories from MongoDB. "
        "Stored episode records have fields: "
        "eventSummary (1-2 sentence factual third-person English summary indexed by vector embedding, e.g. 'User had a heated confrontation with manager Marcus over deadlines'), "
        "eventType ('conflict' | 'milestone' | 'anxiety_spike' | 'breakthrough' | 'daily_stressor' | 'general'), "
        "dominantEmotions (e.g. ['anxious','angry','sad','fear','happy']), "
        "peopleMentioned (names or relationships like ['Marcus','manager'] or ['Priya']), "
        "copingAttempted, resolutionStatus ('unresolved' | 'ongoing' | 'resolved'), and UTC timestamp. "
        "Always resolve pronouns and Hinglish/conversational references using full conversation context before calling: "
        "put a concise third-person English semantic phrase in 'query' matching eventSummary style, and pass structured metadata filters "
        "(start_date, end_date, event_type, person, status) whenever time, person, category, or status is implied. "
        "Omit 'query' for pure timeframe/person/category/status browse questions (e.g. 'what happened last week?')."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {
                "type": "STRING",
                "description": (
                    "Rewritten concise factual third-person English phrase (<=25 words) matching stored eventSummary embeddings "
                    "(e.g. 'User had a heated conflict with manager Marcus over deadlines', 'User experienced panic attack on crowded train'). "
                    "Always resolve pronouns from conversation history and translate Hinglish to English. "
                    "Strip filler ('do you remember', 'tell me about') and relative time words ('last month', 'yesterday') — move dates into start_date/end_date. "
                    "Omit entirely for pure date, person, category, or status lookups."
                ),
            },
            "start_date": {
                "type": "STRING",
                "description": (
                    "Optional inclusive UTC start date (YYYY-MM-DD). Compute from [Current Date & Time] for relative ranges "
                    "(e.g. 'yesterday', 'last week', 'last month', 'earlier this week')."
                ),
            },
            "end_date": {
                "type": "STRING",
                "description": "Optional inclusive UTC end date (YYYY-MM-DD) paired with start_date.",
            },
            "event_type": {
                "type": "STRING",
                "enum": ["conflict", "milestone", "anxiety_spike", "breakthrough", "daily_stressor", "general"],
                "description": (
                    "Filter by stored episode category: 'conflict' (arguments/fights), 'milestone' (wins/streaks/achievements), "
                    "'anxiety_spike' (panic attacks/acute anxiety), 'breakthrough' (personal realizations), "
                    "'daily_stressor' (rent/exams/work/medical stressors), or 'general'."
                ),
            },
            "person": {
                "type": "STRING",
                "description": (
                    "Person name or relationship mentioned (e.g. 'Marcus', 'Priya', 'manager', 'landlord', 'parents'). "
                    "Matched case-insensitively against peopleMentioned and eventSummary."
                ),
            },
            "status": {
                "type": "STRING",
                "enum": ["unresolved", "ongoing", "resolved", "all"],
                "description": "Filter by resolutionStatus ('unresolved', 'ongoing', 'resolved', or 'all').",
            },
            "limit": {
                "type": "INTEGER",
                "description": "Maximum number of memories to retrieve (default: 3, max: 10).",
            },
        },
        "required": [],
    },
}

UPDATE_MEMORY_RESOLUTION_DEF: Dict[str, Any] = {
    "name": "update_memory_resolution",
    "description": (
        "Update the resolutionStatus and copingAttempted of an existing episodic memory when the user reports "
        "that an unresolved or ongoing struggle improved, was handled, or is resolved. "
        "Requires the exact episode_id from [Unresolved Past Life Events] or from a recall_past_memories response; "
        "if the episode_id is not already known, call recall_past_memories first."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "episode_id": {
                "type": "STRING",
                "description": "Exact MongoDB ID of the episodic memory (e.g. from '(id: ...)' or recall_past_memories).",
            },
            "resolution_status": {
                "type": "STRING",
                "enum": ["unresolved", "ongoing", "resolved"],
                "description": "Updated resolutionStatus of the memory.",
            },
            "coping_attempted": {
                "type": "STRING",
                "description": "Coping strategy or concrete action the user used to manage or resolve it.",
            },
        },
        "required": ["episode_id", "resolution_status"],
    },
}


def get_tool_declarations() -> List[Dict[str, Any]]:
    """Returns all available tool declarations for the Gemini Live agent."""
    return [
        RECALL_PAST_MEMORIES_DEF,
        UPDATE_MEMORY_RESOLUTION_DEF,
    ]
