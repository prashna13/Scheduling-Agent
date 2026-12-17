"""
Integration entrypoint for the Saathi Sneha Care Scheduling Sub-Agent (for a multi-agent orchestrator).

- `ask_agent(query, chat_history, session_id)`: guarded conversational entrypoint.
- `AGENT_READ_ONLY_TOOLS`: the only tools that should ever be bound to an autonomous LLM.
- `CORE_TOOLS`: all 4 tools. `write_booking_tool` additionally requires the coordinator password,
  so binding it to an LLM still cannot produce unsupervised writes.
"""
from langchain_agent import (
    AGENT_READ_ONLY_TOOLS,
    CORE_TOOLS,
    ask_agent,
    check_conflict_tool,
    fallback_answer_query,
    get_langchain_agent_executor,
    propose_slot_tool,
    read_availability_tool,
    reset_session,
    respond,
    write_booking_tool,
)

if __name__ == "__main__":
    print("Saathi Sneha Care Scheduling Agent initialized with 4 core tools.")
    print(ask_agent("Is Nurse Sunita Rao free on 2026-09-24?"))
