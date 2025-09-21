# frontend/streamlit_app.py
import os
import json
import time
import asyncio
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient

# ---------- Helpers

@dataclass
class ToolRefs:
    list_agents: Any
    create_thread: Any
    add_participant: Any
    send_message: Any
    wait_for_mentions: Any

def _find_tool(tools: List[Any], candidates: List[str]) -> Optional[Any]:
    """Find a tool whose name matches any candidate (fuzzy contains)."""
    names = [t.name for t in tools]
    for wanted in candidates:
        # Exact match first
        for t in tools:
            if t.name == wanted:
                return t
        # Fuzzy: allow hyphen/underscore differences and prefixes
        for t in tools:
            n = t.name.replace("-", "_")
            w = wanted.replace("-", "_")
            if w in n or n in w:
                return t
    return None

async def _load_coral_tools(coral_url: str) -> (MultiServerMCPClient, ToolRefs, List[Any]):
    """Connect to Coral via SSE and retrieve tool references."""
    client = MultiServerMCPClient(
        connections={
            "coral": {
                "transport": "sse",
                "url": coral_url,
                # You can add runtime headers if needed:
                # "headers": {"Authorization": "Bearer <token>"},
            }
        }
    )
    tools = await client.get_tools(server_name="coral")

    # Build refs robustly (covers coral_* and hyphen/underscore variants)
    list_agents = _find_tool(tools, ["list_agents", "list-agents", "coral_list_agents"])
    create_thread = _find_tool(tools, ["create_thread", "create-thread", "coral_create_thread"])
    add_participant = _find_tool(tools, ["add_participant", "add-participant", "coral_add_participant"])
    send_message = _find_tool(tools, ["send_message", "send-message", "coral_send_message"])
    wait_for_mentions = _find_tool(tools, ["wait_for_mentions", "wait-for-mentions", "coral_wait_for_mentions"])

    missing = []
    if not list_agents:      missing.append("list_agents")
    if not create_thread:    missing.append("create_thread")
    if not add_participant:  missing.append("add_participant")
    if not send_message:     missing.append("send_message")
    if not wait_for_mentions:missing.append("wait_for_mentions")
    if missing:
        raise RuntimeError(f"Could not find required Coral tools: {', '.join(missing)}")

    return client, ToolRefs(
        list_agents=list_agents,
        create_thread=create_thread,
        add_participant=add_participant,
        send_message=send_message,
        wait_for_mentions=wait_for_mentions
    ), tools

async def _list_agents(tool_list_agents) -> List[Dict[str, Any]]:
    """Call the list_agents tool and return records."""
    res = await tool_list_agents.ainvoke({})
    # Tool returns a JSON-ish structure already; normalize to list
    if isinstance(res, str):
        try:
            return json.loads(res)
        except Exception:
            return [{"raw": res}]
    return res

async def _create_thread_and_add(
    refs: ToolRefs,
    interface_id: str,
    founder_id: str,
    thread_name: str = "frontend_session",
) -> str:
    """Create thread and add interface + founder."""
    # Some servers accept participantIds when creating, others need add_participant separately.
    # We'll do both robustly.
    thread_id = None
    try:
        out = await refs.create_thread.ainvoke(
            {"threadName": thread_name, "participantIds": [interface_id, founder_id]}
        )
        # Try to pull threadId from response
        if isinstance(out, dict) and "threadId" in out:
            thread_id = out["threadId"]
        elif isinstance(out, str):
            try:
                maybe = json.loads(out)
                thread_id = maybe.get("threadId", None)
            except Exception:
                pass
    except Exception:
        pass  # fall through to manual add

    if not thread_id:
        # Minimal creation (no participants)
        out2 = await refs.create_thread.ainvoke({"threadName": thread_name})
        if isinstance(out2, dict) and "threadId" in out2:
            thread_id = out2["threadId"]
        elif isinstance(out2, str):
            try:
                maybe = json.loads(out2)
                thread_id = maybe.get("threadId", None)
            except Exception:
                pass
        if not thread_id:
            raise RuntimeError(f"Could not extract threadId from create_thread response: {out2}")

        # Add participants
        await refs.add_participant.ainvoke({"threadId": thread_id, "participantIds": [interface_id, founder_id]})

    return thread_id

async def _send_and_wait(
    refs: ToolRefs,
    thread_id: str,
    content: str,
    mentions: List[str],
    wait_timeout_ms: int = 60000,
    wait_attempts: int = 4,
) -> List[Dict[str, Any]]:
    """Send a message and then wait for replies (mentions)."""
    await refs.send_message.ainvoke({
        "threadId": thread_id,
        "content": content,
        "mentions": mentions
    })

    collected: List[Dict[str, Any]] = []
    for _ in range(wait_attempts):
        res = await refs.wait_for_mentions.ainvoke({
            "threadId": thread_id,
            "timeoutMs": wait_timeout_ms
        })
        # Tool usually returns a list of messages/mentions. Accept string/dict too.
        if not res:
            continue
        if isinstance(res, str):
            try:
                res = json.loads(res)
            except Exception:
                res = [{"raw": res}]
        elif isinstance(res, dict):
            res = [res]
        collected.extend(res)
        # Heuristic: break if we got something
        if collected:
            break
    return collected


# ---------- Streamlit UI

load_dotenv()

st.set_page_config(page_title="Coral Multi-Agent Demo (Streamlit)", page_icon="🪸", layout="wide")
st.title("🪸 Coral Multi-Agent Frontend")
st.caption("Talk to your **interface** + **founder** agents through Coral Server (via MCP/SSE).")

with st.sidebar:
    st.subheader("Connection")
    default_coral_url = os.getenv(
        "CORAL_CONNECTION_URL",
        "http://localhost:5555/sse/v1/app/priv/REPLACE_ME?agent=streamlit&agentDescription=Streamlit%20Frontend"
    )
    coral_url = st.text_input("Coral SSE URL", value=default_coral_url, help="Use the same connection string Coral Studio uses for agents.")
    discover_btn = st.button("Connect & Discover Agents", type="primary")
    st.markdown("---")
    st.subheader("Participants")
    placeholder_interface = st.empty()
    placeholder_founder = st.empty()
    st.markdown("---")
    st.subheader("Thread")
    thread_name = st.text_input("Thread name", value="frontend_session")
    mention_target = st.selectbox("Mention on send", ["interface", "founder", "both"], index=0)
    st.markdown("---")
    st.caption("Tip: Tool discovery & SSE connection handled by LangChain MCP Adapters. :contentReference[oaicite:1]{index=1}")

# Keep session objects
if "client" not in st.session_state:
    st.session_state.client = None
if "tool_refs" not in st.session_state:
    st.session_state.tool_refs = None
if "tool_list" not in st.session_state:
    st.session_state.tool_list = []
if "agents" not in st.session_state:
    st.session_state.agents = []
if "interface_id" not in st.session_state:
    st.session_state.interface_id = ""
if "founder_id" not in st.session_state:
    st.session_state.founder_id = ""
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "history" not in st.session_state:
    st.session_state.history = []  # [{"role": "user"|"agent", "content": "..."}]

def _agent_select_ui():
    agents = st.session_state.agents
    human_readables = []
    for a in agents:
        nid = a.get("id") or a.get("agentId") or a.get("name")
        nm = a.get("name") or a.get("agentId") or a.get("id")
        desc = a.get("description") or ""
        human_readables.append((nid, f"{nm} — {desc}"))
    # Best effort auto-pick by name
    default_interface = next((nid for (nid, label) in human_readables if "interface" in label.lower()), None)
    default_founder = next((nid for (nid, label) in human_readables if "founder" in label.lower()), None)

    with st.sidebar:
        st.write("Pick your agents (by **Agent ID**):")
        interface_id = st.selectbox(
            "Interface Agent",
            options=[i for i, _ in human_readables],
            format_func=lambda x: next(lbl for (nid, lbl) in human_readables if nid == x),
            index=max(0, [i for i, (nid, _) in enumerate(human_readables) if nid == default_interface] or [0])
        )
        founder_id = st.selectbox(
            "Founder Agent",
            options=[i for i, _ in human_readables],
            format_func=lambda x: next(lbl for (nid, lbl) in human_readables if nid == x),
            index=max(0, [i for i, (nid, _) in enumerate(human_readables) if nid == default_founder] or [0])
        )
    st.session_state.interface_id = interface_id
    st.session_state.founder_id = founder_id

# Connect + Discover
if discover_btn:
    with st.spinner("Connecting to Coral & discovering tools…"):
        try:
            client, refs, tools = asyncio.run(_load_coral_tools(coral_url))
            st.session_state.client = client
            st.session_state.tool_refs = refs
            st.session_state.tool_list = tools
            agents = asyncio.run(_list_agents(refs.list_agents))
            st.session_state.agents = agents if isinstance(agents, list) else []
            _agent_select_ui()
            st.success("Connected. Tools & agents discovered.")
        except Exception as e:
            st.error(f"Connection or discovery failed: {e}")

# Show a small tool dump for debugging
if st.session_state.tool_list:
    with st.expander("Discovered tools (debug)"):
        st.code("\n".join([t.name for t in st.session_state.tool_list]), language="text")

# Agent pick UI if not yet shown
if st.session_state.agents and not (st.session_state.interface_id and st.session_state.founder_id):
    _agent_select_ui()

# Create thread on demand
def ensure_thread():
    if not st.session_state.thread_id:
        refs = st.session_state.tool_refs
        thread_id = asyncio.run(
            _create_thread_and_add(refs, st.session_state.interface_id, st.session_state.founder_id, thread_name)
        )
        st.session_state.thread_id = thread_id

# Chat UI
st.subheader("Chat")
for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if msg := st.chat_input("Ask anything (startup idea, name, domain, GTM, leads…)"):
    if not st.session_state.client or not st.session_state.tool_refs:
        st.error("Connect first (sidebar → Connect & Discover Agents).")
    else:
        st.session_state.history.append({"role": "user", "content": msg})
        with st.chat_message("user"):
            st.markdown(msg)

        ensure_thread()
        refs = st.session_state.tool_refs
        target_ids = {
            "interface": [st.session_state.interface_id],
            "founder": [st.session_state.founder_id],
            "both": [st.session_state.interface_id, st.session_state.founder_id],
        }[mention_target]

        with st.spinner("Waiting for the agents…"):
            try:
                replies = asyncio.run(_send_and_wait(
                    refs,
                    st.session_state.thread_id,
                    msg,
                    mentions=target_ids,
                    wait_timeout_ms=60000,
                    wait_attempts=4
                ))
            except Exception as e:
                replies = [{"error": str(e)}]

        # Render replies
        for r in replies or []:
            text = ""
            if isinstance(r, dict):
                text = (
                    r.get("content")
                    or r.get("text")
                    or r.get("message")
                    or json.dumps(r, indent=2)
                )
            else:
                text = str(r)
            st.session_state.history.append({"role": "assistant", "content": text})
            with st.chat_message("assistant"):
                st.markdown(text)

st.caption("Built with Streamlit + MCP over SSE. Tools discovered dynamically, then we create a thread, add participants, send a message and wait for mentions.")
