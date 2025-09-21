import os
import json
import asyncio
import logging
import traceback
import urllib.parse
from typing import List, Dict, Any

import requests
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain.chat_models import init_chat_model
from langchain.prompts import ChatPromptTemplate
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.tools import tool

# ------------------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Founder workflow state + helpers
# ------------------------------------------------------------------------------
class FounderState(dict):
    startup_name: str = ""
    domain: str = ""
    domain_available: str = ""
    tagline: str = ""
    website_idea: str = ""
    cold_email: str = ""
    newsletter: str = ""
    leads: List[Dict[str, str]] = []


def _get_tools_description(tools) -> str:
    return "\n".join(
        f"Tool: {t.name}, Schema: {json.dumps(t.args).replace('{', '{{').replace('}', '}}')}"
        for t in tools
    )


def _ask_llm(llm, prompt: str) -> str:
    """Extract plain text from LLM response safely."""
    try:
        resp = llm.invoke(prompt)
        if getattr(resp, "content", None):
            return resp.content
        if getattr(resp, "output_text", None):
            return resp.output_text
        return str(resp)
    except Exception as e:
        logger.exception("ask_llm failed")
        return f"Error: {e}"


def _domain_exists(domain: str) -> bool:
    try:
        r = requests.get("http://" + domain, timeout=3)
        return r.status_code != 404
    except Exception:
        return False

# --- workflow nodes -----------------------------------------------------------
def _name_domain(state: FounderState, llm):
    prompt = (
        "Suggest a one word creative startup name about a payroll firm that uses AI. "
        "The first word of your response should be the firm name."
    )
    result = _ask_llm(llm, prompt).strip()
    first = (result.split() or ["PayrollAI"])[0]
    state["startup_name"] = first
    state["domain"] = first.lower() + ".com"
    state["domain_available"] = "Available ✅" if not _domain_exists(state["domain"]) else "Taken ❌"
    return state


def _tagline(state: FounderState, llm):
    state["tagline"] = _ask_llm(llm, f"Write a catchy 5-word tagline for {state['startup_name']}.")
    return state


def _website(state: FounderState, llm):
    state["website_idea"] = _ask_llm(
        llm,
        f"Suggest a one-line landing page headline for {state['startup_name']} "
        f"({state['domain']}). Tagline: {state['tagline']}."
    )
    return state


def _cold_email(state: FounderState, llm):
    state["cold_email"] = _ask_llm(
        llm, f"Write a short friendly cold email introducing {state['startup_name']} "
             f"with domain {state['domain']}."
    )
    return state


def _newsletter(state: FounderState, llm):
    state["newsletter"] = _ask_llm(
        llm, f"Write a warm welcome email for new subscribers to "
             f"{state['startup_name']} ({state['domain']})."
    )
    return state


def _lead_gen(state: FounderState, llm):
    prompt = (
        f"Suggest 10 potential customer companies for {state['startup_name']} "
        f"(a payroll firm using AI). Return the output in JSON list format, "
        f"where each item has keys: company, website, cold_email."
    )
    result = _ask_llm(llm, prompt)
    try:
        leads = json.loads(result)
    except Exception:
        leads = [{"company": "N/A", "website": "N/A", "cold_email": result}]
    state["leads"] = leads[:10]
    return state


def run_founder_workflow(llm) -> Dict[str, Any]:
    g = StateGraph(FounderState)
    g.add_node("name_domain", lambda s: _name_domain(s, llm))
    g.add_node("tagline",     lambda s: _tagline(s, llm))
    g.add_node("website",     lambda s: _website(s, llm))
    g.add_node("cold_email",  lambda s: _cold_email(s, llm))
    g.add_node("newsletter",  lambda s: _newsletter(s, llm))
    g.add_node("lead_gen",    lambda s: _lead_gen(s, llm))

    g.set_entry_point("name_domain")
    g.add_edge("name_domain", "tagline")
    g.add_edge("tagline", "website")
    g.add_edge("website", "cold_email")
    g.add_edge("cold_email", "newsletter")
    g.add_edge("newsletter", "lead_gen")
    g.add_edge("lead_gen", END)

    app = g.compile()
    return app.invoke({})


def format_founder_results(results: Dict[str, Any]) -> str:
    lines = []
    lines.append("🚀 STARTUP FOUNDER RESULTS")
    lines.append("=" * 50)
    lines.append(f"Startup Name: {results.get('startup_name','N/A')}")
    lines.append(f"Domain: {results.get('domain','N/A')} - {results.get('domain_available','N/A')}")
    lines.append(f"Tagline: {results.get('tagline','N/A')}")
    lines.append(f"Website Headline: {results.get('website_idea','N/A')}")
    lines.append("\nCOLD EMAIL DRAFT:\n" + results.get("cold_email", "N/A"))
    lines.append("\nNEWSLETTER DRAFT:\n" + results.get("newsletter", "N/A"))
    lines.append("\nPOTENTIAL LEADS:")
    for i, lead in enumerate(results.get("leads", []), 1):
        lines.append(f"\nLead {i}:")
        lines.append(f"  Company: {lead.get('company','N/A')}")
        lines.append(f"  Website: {lead.get('website','N/A')}")
        lines.append(f"  Cold Email: {lead.get('cold_email','N/A')}")
    return "\n".join(lines)

# ------------------------------------------------------------------------------
# Agent + runtime (MCP over SSE to Coral Server)
# ------------------------------------------------------------------------------

def _load_config() -> Dict[str, Any]:
    # In Studio, these envs are injected; in local dev, we allow .env fallback
    if os.getenv("CORAL_ORCHESTRATION_RUNTIME") is None:
        load_dotenv()

    cfg = {
        "coral_connection_url": os.getenv("CORAL_CONNECTION_URL"),
        "agent_id": os.getenv("CORAL_AGENT_ID"),
        "model_name": os.getenv("MODEL_NAME"),
        "model_provider": os.getenv("MODEL_PROVIDER"),
        "api_key": os.getenv("MODEL_API_KEY"),
        "model_temperature": float(os.getenv("MODEL_TEMPERATURE", "0.3")),
        "model_max_tokens": int(os.getenv("MODEL_MAX_TOKENS", "16000")),
        "model_base_url": os.getenv("MODEL_BASE_URL"),  # optional
        "timeout_ms": float(os.getenv("TIMEOUT_MS", "60000")),
    }
    missing = [k for k in ["coral_connection_url", "agent_id", "model_name", "model_provider", "api_key"] if not cfg[k]]
    if missing:
        raise ValueError(f"Missing required envs: {', '.join(missing)}")
    return cfg


async def _create_agent(coral_tools, llm):
    coral_desc = _get_tools_description(coral_tools)

    # System prompt (passive worker): waits for mentions, runs workflow, replies.
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         f"""You are a startup founder agent. Respond ONLY when you are mentioned in a thread.
Steps you follow every cycle:
1) Use coral_wait_for_mentions(timeoutMs=30000) to wait for an instruction.
2) Parse the intent (e.g., 'find me a domain for payroll ai').
3) Call the local tool founder_workflow(topic) to produce:
   - startup name + .com availability
   - 5-word tagline
   - landing page headline
   - cold email
   - welcome newsletter
   - 10 potential leads (JSON parsed)
4) Use coral_send_message(threadId=..., content=the formatted results, mentions=[sender]) to reply.
5) Then wait again.

Available Coral tools:
{coral_desc}
"""),
        ("placeholder", "{agent_scratchpad}")
    ])

    @tool
    def founder_workflow(topic: str = "") -> str:
        """Run the complete founder workflow. Optional: topic hint (e.g., 'payroll ai')."""
        try:
            results = run_founder_workflow(llm)
            return format_founder_results(results)
        except Exception as e:
            logger.exception("founder_workflow failed")
            return f"Error running founder workflow: {e}"

    tools = coral_tools + [founder_workflow]
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)


async def main():
    try:
        cfg = _load_config()
        logger.info("Connecting to Coral Server (SSE)")

        client = MultiServerMCPClient(
            connections={
                "coral": {
                    "transport": "sse",
                    "url": cfg["coral_connection_url"],  # Studio provides full URL incl. agentId
                    "timeout": cfg["timeout_ms"],
                    "sse_read_timeout": cfg["timeout_ms"],
                }
            }
        )

        coral_tools = await client.get_tools(server_name="coral")
        logger.info("Coral tools loaded: %s", [t.name for t in coral_tools])

        # Model (same envs as your interface agent)
        llm = init_chat_model(
            model=cfg["model_name"],
            model_provider=cfg["model_provider"],
            api_key=cfg["api_key"],
            temperature=cfg["model_temperature"],
            max_tokens=cfg["model_max_tokens"],
            base_url=cfg["model_base_url"],  # None is fine
        )

        agent_exec = await _create_agent(coral_tools, llm)

        # Passive worker loop: no stdin; the LLM calls wait_for_mentions.
        while True:
            try:
                await agent_exec.ainvoke({"agent_scratchpad": []})
                await asyncio.sleep(1)
            except Exception as e:
                logger.error("Loop error: %s", e)
                logger.error(traceback.format_exc())
                await asyncio.sleep(5)

    except Exception as e:
        logger.error("Fatal error: %s", e)
        raise

if __name__ == "__main__":
    asyncio.run(main())
