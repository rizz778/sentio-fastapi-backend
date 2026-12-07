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
        "Search and retrieve the user's past episodic memories using semantic query and/or structured "
        "metadata filters (date range, event type, person mentioned, resolution status). "
        "Use concrete start_date/end_date for temporal questions like 'last month' or 'last week'. "
        "You may omit 'query' when doing a pure timeframe or person lookup."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {
                "type": "STRING",
                "description": (
                    "Descriptive semantic topic, situation, or feeling to recall "
                    "(e.g. 'heated argument with manager about deadlines', 'panic attack on train'). "
                    "Optional if filtering by date range, person, or event_type."
                ),
            },
            "start_date": {
                "type": "STRING",
                "description": "Optional inclusive start date filter in YYYY-MM-DD format (e.g. '2026-11-01').",
            },
            "end_date": {
                "type": "STRING",
                "description": "Optional inclusive end date filter in YYYY-MM-DD format (e.g. '2026-11-30').",
            },
            "event_type": {
                "type": "STRING",
                "enum": ["conflict", "milestone", "anxiety_spike", "breakthrough", "daily_stressor", "general"],
                "description": "Optional episodic category filter.",
            },
            "person": {
                "type": "STRING",
                "description": "Optional person name or relationship mentioned (e.g. 'Marcus', 'Priya', 'mom').",
            },
            "status": {
                "type": "STRING",
                "enum": ["unresolved", "ongoing", "resolved", "all"],
                "description": "Optional resolution status filter.",
            },
            "limit": {
                "type": "INTEGER",
                "description": "Number of relevant memories to retrieve (default: 3).",
            },
        },
        "required": [],
    },
}

UPDATE_MEMORY_RESOLUTION_DEF: Dict[str, Any] = {
    "name": "update_memory_resolution",
    "description": (
        "Update the status of an ongoing or unresolved past memory when the user reports "
        "that an issue was resolved, improved, or handled with a coping strategy."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "episode_id": {
                "type": "STRING",
                "description": "The unique ID of the episodic memory.",
            },
            "resolution_status": {
                "type": "STRING",
                "enum": ["unresolved", "ongoing", "resolved"],
                "description": "The new resolution status of the memory.",
            },
            "coping_attempted": {
                "type": "STRING",
                "description": "Any coping mechanism or action the user used to resolve or manage it.",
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
