"""
Weather & News Agent - Streamlit application.

Tabs:
  Chat            - ask questions; see ReAct thought/action/observation trace + final answer
  Tool Inspector  - MCP tool schemas for both servers; last raw call args and response
  Evaluation      - run eval dataset; per-question scores + summary bar chart

LLM provider:
  OPENAI_API_KEY set  -> OpenAI (direct, works on Streamlit Cloud)
  DIAL_TOKEN set      -> EPAM DIAL proxy (requires VPN)
"""
import json
import os
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Weather & News Agent",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
button[data-baseweb="tab"] p {
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Env loading
# ---------------------------------------------------------------------------

def _load_env_once() -> None:
    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        try:
            from dotenv import load_dotenv
            load_dotenv(env_path, override=False)
        except ImportError:
            pass

_load_env_once()

# ---------------------------------------------------------------------------
# Secrets helper (Streamlit Cloud secrets OR env vars)
# ---------------------------------------------------------------------------

def _secret(key: str, default: str = "") -> str:
    try:
        val = st.secrets.get(key)
        if val:
            return str(val)
    except Exception:
        pass
    return os.environ.get(key, default)


def _inject_secrets() -> None:
    """Copy Streamlit secrets into os.environ so LLMClient can read them."""
    for key in (
        "OPENAI_API_KEY", "OPENAI_CHAT_MODEL",
        "DIAL_TOKEN", "DIAL_BASE_URL", "DIAL_CHAT_MODEL",
    ):
        val = _secret(key)
        if val and key not in os.environ:
            os.environ[key] = val

_inject_secrets()

# ---------------------------------------------------------------------------
# APP_PASSWORD gate (optional - protects against quota exhaustion)
# ---------------------------------------------------------------------------

APP_PASSWORD = _secret("APP_PASSWORD")

if APP_PASSWORD:
    if "app_authed" not in st.session_state:
        st.session_state["app_authed"] = False

    if not st.session_state["app_authed"]:
        st.title("Weather & News Agent")

        col_login, col_checklist = st.columns([3, 2])

        with col_login:
            _openai_key = _secret("OPENAI_API_KEY")
            if _openai_key:
                _provider_label = "OpenAI API"
                _chat_model = _secret("OPENAI_CHAT_MODEL", "gpt-4o-mini")
            else:
                _provider_label = "EPAM DIAL"
                _chat_model = _secret("DIAL_CHAT_MODEL", "gpt-4o")

            with st.container(border=True):
                st.markdown(f"**Provider:** {_provider_label}")
                st.markdown(f"**Generation / Judging:** `{_chat_model}`")

            pwd = st.text_input("Enter access password:", type="password")
            if st.button("Enter"):
                if pwd == APP_PASSWORD:
                    st.session_state["app_authed"] = True
                    st.rerun()
                else:
                    st.error("Incorrect password.")

        with col_checklist:
            with st.container(border=True):
                st.markdown("**Practical Task Requirements**")
                _check = "<span style='color:#2ca02c; font-weight:bold'>&#10003;</span>"
                _cross = "<span style='color:#999'>&#9744;</span>"
                st.markdown(
                    f"{_check} Weather & news agent using ReAct loop + MCP tool calls "
                    "(3 MCP servers: 2 stdio subprocess + 1 Streamable HTTP, 13 tools total)<br>"
                    f"{_check} Evaluation metrics defined and demonstrated "
                    "(Answer Relevancy LLM-as-judge + Tool Accuracy F1; 13-question dataset "
                    "with 5 weather + 5 news + 3 multi-tool questions)<br>"
                    f"{_check} LLM via EPAM DIAL API (with OpenAI fallback)<br>"
                    f"{_check} Ninja: Two MCP transport types in one hub "
                    "(stdio subprocess for local servers, Streamable HTTP for remote MeteoSwiss)<br>"
                    f"{_check} Ninja: Multi-tool evaluation questions "
                    "(3 questions requiring simultaneous weather + news tool calls)",
                    unsafe_allow_html=True,
                )

        st.stop()

# ---------------------------------------------------------------------------
# Cached singletons
# ---------------------------------------------------------------------------

@st.cache_resource
def get_client():
    from agent.dial_client import LLMClient
    return LLMClient()

@st.cache_resource
def get_hub():
    from agent.mcp_hub import MCPHub
    return MCPHub()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("Weather & News Agent")
    st.caption("ReAct agent + MCP servers")
    st.divider()

    try:
        client = get_client()
        provider_label = "OpenAI" if client.provider == "openai" else "EPAM DIAL"
        st.success(f"LLM: {provider_label} / {client.chat_model}")
    except EnvironmentError as exc:
        st.error(str(exc))
        st.stop()

    hub = get_hub()
    st.caption(f"{len(hub.tool_names())} MCP tools · 2 stdio · 1 HTTP")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_chat, tab_tools, tab_eval = st.tabs(["Chat", "Tool Inspector", "Evaluation"])


# ---------------------------------------------------------------------------
# Helper rendered inside chat messages
# ---------------------------------------------------------------------------

def _render_result(result) -> None:
    """Render ReAct trace + final answer inside a chat message."""
    tools_used = [s.tool_name for s in result.steps if s.kind == "action" and s.tool_name]
    tools_label = ("  |  " + "  ".join(f"`{t}`" for t in tools_used)) if tools_used else ""
    with st.expander(f"ReAct trace{tools_label}", expanded=False):
        for step in result.steps:
            if step.kind == "system":
                continue
            elif step.kind == "thought":
                st.markdown(f"**Thought:** {step.content}")
            elif step.kind == "action":
                st.markdown(f"**Action:** `{step.content}`")
            elif step.kind == "observation":
                st.markdown("**Observation:**")
                st.code(step.content, language="json")
            elif step.kind == "error":
                st.error(f"Error: {step.content}")

    answer_step = next((s for s in reversed(result.steps) if s.kind == "answer"), None)
    if answer_step:
        st.markdown(answer_step.content)


# ===========================================================================
# TAB 1 - Chat
# ===========================================================================

with tab_chat:
    # -----------------------------------------------------------------------
    # CSS: pin chat input to viewport bottom, reduce page padding
    # -----------------------------------------------------------------------
    st.markdown(
        """
<style>
.stMainBlockContainer {
    padding-bottom: 0 !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}
.st-key-chat-box,
.st-key-info-panel {
    height: 100% !important;
    min-height: 0 !important;
}
[data-testid="stChatInput"] {
    position: fixed !important;
    bottom: 0 !important;
    left: 21rem !important;
    right: 0 !important;
    z-index: 9999 !important;
    background: var(--background-color, #ffffff) !important;
    padding: 0.5rem 0 !important;
    border-top: 1px solid rgba(49, 51, 63, 0.10) !important;
    box-shadow: 0 -3px 10px rgba(0, 0, 0, 0.06) !important;
}
section.main .block-container {
    padding-bottom: 110px !important;
}
</style>
""",
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # JS: sync panel heights to viewport, auto-scroll chat, fix input position
    # -----------------------------------------------------------------------
    if "scroll_chat_to_bottom" not in st.session_state:
        st.session_state["scroll_chat_to_bottom"] = False

    st.html(
        """
<script>
(() => {
    window.__mcpShouldAutoScroll = __AUTO_SCROLL__;
    if (__AUTO_SCROLL__) {
        window.__mcpAutoScrollTimer = setTimeout(() => {
            window.__mcpShouldAutoScroll = false;
        }, 800);
    }

    if (window.__mcpPanelHeightSync) {
        if (__AUTO_SCROLL__) {
            window.__mcpShouldAutoScroll = true;
            clearTimeout(window.__mcpAutoScrollTimer);
            window.__mcpAutoScrollTimer = setTimeout(() => {
                window.__mcpShouldAutoScroll = false;
            }, 800);
        }
        window.__mcpPanelHeightSync();
        return;
    }

    const RESERVE_MARGIN = 12;
    const SERVICE_MESSAGE_GAP = 40;

    const SELECTORS = [
        { sel: '.st-key-chat-box',      reserve: 'chat' },
        { sel: '.st-key-info-panel',    reserve: 'chat' },
        { sel: '.st-key-eval-main',     reserve: 'page' },
        { sel: '.st-key-eval-info',     reserve: 'page' },
    ];

    const findWrapper = (sel) => {
        const block = document.querySelector(sel);
        if (!block) return null;
        return block.closest('[data-testid="stLayoutWrapper"]');
    };

    const clearSizing = (el) => {
        el.style.height = '';
        el.style.maxHeight = '';
        el.style.overflowY = '';
        el.style.overflowX = '';
        el.style.overscrollBehavior = '';
    };

    const applySizing = (el, reserve) => {
        const top = el.getBoundingClientRect().top;
        if (top <= 0) return;
        const available = Math.max(180, Math.floor(window.innerHeight - top - reserve));
        el.style.height = `${available}px`;
        el.style.maxHeight = `${available}px`;
        el.style.overflowY = 'auto';
        el.style.overflowX = 'hidden';
        el.style.overscrollBehavior = 'contain';
    };

    const syncPanelHeights = () => {
        const chatInput = document.querySelector('[data-testid="stChatInput"]');
        const chatBlock = document.querySelector('.st-key-chat-box');
        const chatWrapper = chatBlock
            ? chatBlock.closest('[data-testid="stLayoutWrapper"]')
            : null;

        if (chatInput && chatWrapper) {
            const rect = chatWrapper.getBoundingClientRect();
            chatInput.style.left   = `${Math.max(0, Math.round(rect.left))}px`;
            chatInput.style.right  = `${Math.max(0, Math.round(window.innerWidth - rect.right))}px`;
            chatInput.style.width  = `${Math.max(0, Math.round(rect.width))}px`;
        } else if (chatInput) {
            chatInput.style.left  = '21rem';
            chatInput.style.right = '0';
            chatInput.style.width = 'auto';
        }

        const chatReserve = chatInput
            ? Math.ceil(chatInput.getBoundingClientRect().height) + RESERVE_MARGIN + SERVICE_MESSAGE_GAP
            : 136;

        SELECTORS.forEach(({ sel }) => {
            const w = findWrapper(sel);
            if (w) clearSizing(w);
        });

        void document.body.offsetHeight;

        const pageReserve = RESERVE_MARGIN;

        SELECTORS.forEach(({ sel, reserve }) => {
            const w = findWrapper(sel);
            if (!w) return;
            const r = w.getBoundingClientRect();
            if (r.height === 0 || r.top <= 0) return;
            applySizing(w, reserve === 'chat' ? chatReserve : pageReserve);

            if (sel === '.st-key-chat-box') {
                w.style.boxSizing = 'border-box';
                w.style.border = '1px solid rgba(49, 51, 63, 0.20)';
                w.style.borderRadius = '0.5rem';
                if (window.__mcpShouldAutoScroll) {
                    w.scrollTop = w.scrollHeight;
                }
            }
        });
    };

    let raf = null;
    const schedule = () => {
        if (raf !== null) cancelAnimationFrame(raf);
        raf = requestAnimationFrame(() => { raf = null; syncPanelHeights(); });
    };

    window.__mcpPanelHeightSync = schedule;
    window.addEventListener('resize', schedule, { passive: true });
    const observer = new MutationObserver(schedule);
    observer.observe(document.body, { childList: true, subtree: true });

    schedule();
})();
</script>
""".replace("__AUTO_SCROLL__", "true" if st.session_state["scroll_chat_to_bottom"] else "false"),
        unsafe_allow_javascript=True,
    )

    if st.session_state["scroll_chat_to_bottom"]:
        st.session_state["scroll_chat_to_bottom"] = False

    # -----------------------------------------------------------------------
    # Layout: chat (left) + info panel (right)
    # -----------------------------------------------------------------------
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    col_main, col_info = st.columns([3, 2])

    with col_info:
        _check = "<span style='color:#2ca02c; font-weight:bold'>&#10003;</span>"
        with st.container(border=True, height="stretch", key="info-panel"):
            st.markdown("**Architecture**")
            st.markdown(
                "ReAct agent orchestrates 3 MCP servers over 2 transports:\n\n"
                "| Server | Transport | Tools | Data source |\n"
                "|--------|-----------|-------|-------------|\n"
                "| weather (ours) | `stdio` | 3 | Open-Meteo · global |\n"
                "| news (ours) | `stdio` | 4 | HackerNews Algolia |\n"
                "| MeteoSwiss | `HTTP` | 6 | Swiss nat'l service |"
            )
            st.divider()
            st.markdown("**Key implementation facts**")
            st.markdown(
                "- Tool schemas are injected into the LLM system prompt at **each request** - "
                "the model reads parameter names and descriptions to decide what to call\n"
                "- stdio servers are **spawned as subprocesses** on first tool call and kept alive "
                "for the session - no HTTP overhead per call\n"
                "- The agent has **no hardcoded tool logic** - it discovers all 13 tools dynamically "
                "via `list_tools()` at startup\n"
                "- MeteoSwiss is a **real public server**, not a mock - responses are live Swiss "
                "national weather service data\n"
                "- The ReAct loop **stops early** once `final_answer` appears - no fixed number of steps"
            )
            st.divider()
            st.markdown("**Try asking**")
            st.markdown(
                "- What's the weather in Tokyo?\n"
                "- Air quality in Dublin?\n"
                "- Forecast in Zurich?\n"
                "- Top HackerNews stories today\n"
                "- Search HN for MCP protocol\n"
                "- Weather in Geneva + AI news?"
            )

    with col_main:
        st.header("Ask about weather or news")
        chat_box = st.container(height="stretch", key="chat-box")
        with chat_box:
            st.markdown("<div style='height:0; overflow:hidden'></div>", unsafe_allow_html=True)
            for q, result in st.session_state.chat_history:
                with st.chat_message("user"):
                    st.write(q)
                with st.chat_message("assistant"):
                    _render_result(result)

    question = st.chat_input("Ask about weather or latest news...")

    if question:
        from agent.orchestrator import run as agent_run
        with st.spinner("Agent is thinking..."):
            result = agent_run(question, client, hub)
        st.session_state.chat_history.append((question, result))
        st.session_state["scroll_chat_to_bottom"] = True
        st.rerun()


# ===========================================================================
# TAB 2 - Tool Inspector
# ===========================================================================

with tab_tools:
    st.header("MCP Tool Schemas")

    col_tools, col_tinfo = st.columns([3, 2])

    with col_tinfo:
        with st.container(border=True):
            st.markdown("**How tool schemas work**")
            st.markdown(
                "On startup `MCPHub` connects to all 3 servers and calls `list_tools()`. "
                "Each tool returns a JSON Schema descriptor that is injected verbatim into "
                "the LLM system prompt - the model reads parameter names, types, and "
                "descriptions to decide which tool to call and with what arguments."
            )
            st.divider()
            st.markdown("**Routing**")
            st.markdown(
                "Each tool name is mapped to a `(server, transport)` pair in `_tool_routing`. "
                "When the agent emits `{\"action\": \"get_current_weather\", ...}`, "
                "`call_tool()` looks up the route and dispatches via stdio or HTTP accordingly."
            )
            st.divider()
            st.markdown("**Live tester**")
            st.markdown(
                "The form below bypasses the LLM entirely - you call the MCP tool "
                "directly and see the raw response from the server. "
                "Parameter types and descriptions are shown in the tool schemas above."
            )

    with col_tools:
        schemas = hub.list_tools()
        weather_servers = {"weather", "swiss"}
        news_servers = {"news"}
        weather_tools = [s for s in schemas if s["server"] in weather_servers]
        news_tools = [s for s in schemas if s["server"] in news_servers]

        tool_cols = st.columns(2)
        with tool_cols[0]:
            st.subheader("Weather servers")
            for schema in weather_tools:
                transport_badge = "[HTTP]" if schema["transport"] == "http" else "[stdio]"
                with st.expander(f"`{schema['name']}` {transport_badge} - {schema['server']}"):
                    st.markdown(f"**Description:** {schema['description']}")
                    st.json(schema["parameters"])

        with tool_cols[1]:
            st.subheader("News servers")
            for schema in news_tools:
                transport_badge = "[HTTP]" if schema["transport"] == "http" else "[stdio]"
                with st.expander(f"`{schema['name']}` {transport_badge} - {schema['server']}"):
                    st.markdown(f"**Description:** {schema['description']}")
                    st.json(schema["parameters"])

        st.divider()
        st.subheader("Live tool tester")
        st.caption("Call any MCP tool directly to inspect the raw response.")

        tool_choice = st.selectbox("Tool", [s["name"] for s in schemas])
        selected_schema = next(s for s in schemas if s["name"] == tool_choice)

        with st.form("tool_tester"):
            args: dict = {}
            props = selected_schema["parameters"].get("properties", {})
            required = selected_schema["parameters"].get("required", [])
            for param_name, param_schema in props.items():
                label = f"{param_name}{'*' if param_name in required else ''}"
                ptype = param_schema.get("type", "string")
                default = param_schema.get("default", "")
                if ptype == "integer":
                    args[param_name] = st.number_input(label, value=int(default) if default else 3, step=1)
                else:
                    args[param_name] = st.text_input(label, value=str(default) if default else "")

            submitted = st.form_submit_button("Call tool via MCP")

        if submitted:
            # Strip empty optional args
            args = {k: v for k, v in args.items() if v != "" or k in required}
            with st.spinner(f"Calling {tool_choice}..."):
                try:
                    result = hub.call_tool(tool_choice, args)
                    st.success("Response:")
                    if isinstance(result, (dict, list)):
                        st.json(result)
                    else:
                        st.code(str(result), language=None)
                except Exception as exc:
                    st.error(str(exc))


# ===========================================================================
# TAB 3 - Evaluation
# ===========================================================================

with tab_eval:
    st.header("Agent Evaluation")

    with st.container(key="eval-layout"):
        col_eval, col_einfo = st.columns([3, 2])

    with col_einfo:
        with st.container(border=True, height="stretch", key="eval-info"):
            st.markdown("**Scoring algorithm**")
            st.markdown(
                "Each question produces two independent metric scores "
                "combined into a final score:\n\n"
                "`Final = (Relevancy + Tool Accuracy) / 2`\n\n"
                "**1. Answer Relevancy** `0.0 - 1.0`  \n"
                "LLM-as-judge: a second model call receives the original question, "
                "the agent answer, and a fixed rubric. "
                "It returns a float with a one-sentence rationale. "
                "Rubric: 1.0 = complete answer with real data, 0.7 = mostly relevant, "
                "0.5 = partial, 0.3 = barely relevant, 0.0 = off-topic or refusal.\n\n"
                "**2. Tool Selection Accuracy** `0.0 - 1.0`  \n"
                "Deterministic F1 score - no LLM involved. "
                "Computed from `expected_tool` (dataset array) "
                "vs the tool names extracted from the ReAct trace.\n"
                "- `precision = |matched| / |used|` - penalizes unnecessary tool calls\n"
                "- `recall = |matched| / |expected|` - penalizes missing tool calls\n"
                "- `F1 = 2 * P * R / (P + R)`\n\n"
                "Single-tool questions: F1 is 1.0 if the right tool was called, "
                "0.0 otherwise. Multi-tool questions get partial credit for partial coverage."
            )
            st.divider()
            st.markdown("**Dataset**")
            st.markdown(
                "13 questions: 5 weather + 5 news + 3 multi-tool (weather + news). "
                "Each has `expected_tool` (array) and `expected_topic` (array). "
                "Edit `eval_questions.json` to add your own."
            )
            with st.expander("View dataset"):
                st.json(json.loads((Path(__file__).parent / "eval_questions.json").read_text()))
            st.divider()
            st.markdown("**Human review**")
            st.markdown(
                "Each result in Details provides everything needed to audit "
                "the evaluation independently:\n"
                "- agent answer and the full ReAct trace (tool calls + observations)\n"
                "- complete judge prompt, raw judge response, and parsed rationale\n"
                "- expected vs actually used tools for manual F1 verification\n\n"
                "No black boxes: every automated score can be cross-checked "
                "against the primary evidence."
            )
            st.divider()
            st.markdown("**System prompt**")
            if "eval_scores" in st.session_state:
                scores_for_prompt = st.session_state["eval_scores"]
                sys_step = next(
                    (s for score in scores_for_prompt for s in score.react_steps if s["kind"] == "system"),
                    None,
                )
                if sys_step:
                    with st.expander("View system prompt", expanded=False):
                        st.code(sys_step["content"], language="text")
            else:
                st.caption("Run evaluation to see the system prompt used.")

    with col_eval:
        eval_path = Path(__file__).parent / "eval_questions.json"
        questions = json.loads(eval_path.read_text())

        n_total = len(questions)
        n_multi = sum(1 for q in questions if isinstance(q["expected_tool"], list) and len(q["expected_tool"]) > 1)
        n_single = n_total - n_multi
        st.caption(f"Dataset: {n_total} questions ({n_single} single-tool, {n_multi} multi-tool)")

        if st.button("Run evaluation", type="primary"):
            from agent.orchestrator import run as agent_run
            from agent.evaluation import evaluate, summary

            scores = []
            progress = st.progress(0, text="Running...")

            for i, q in enumerate(questions):
                progress.progress((i + 1) / n_total, text=f"Evaluating {q['id']} ({i+1}/{n_total})...")
                result = agent_run(q["question"], client, hub)
                score = evaluate(q["id"], q["question"], q["expected_tool"], result, client)
                scores.append(score)

            progress.empty()
            st.session_state["eval_scores"] = scores

        with st.container(height="stretch", key="eval-main"):
            if "eval_scores" in st.session_state:
                from agent.evaluation import summary

                scores = st.session_state["eval_scores"]
                summ = summary(scores)

                # Summary metrics
                col1, col2, col3 = st.columns(3)
                col1.metric("Avg Answer Relevancy", f"{summ['avg_relevancy']:.2f}")
                col2.metric("Avg Tool Accuracy", f"{summ['avg_tool_accuracy']:.2f}")
                col3.metric("Avg Overall", f"{summ['avg_overall']:.2f}")

                # Bar chart
                st.subheader("Per-question scores")
                ids = [s.question_id for s in scores]
                fig = go.Figure(data=[
                    go.Bar(name="Answer Relevancy", x=ids, y=[s.relevancy for s in scores], marker_color="#4C78A8"),
                    go.Bar(name="Tool Accuracy", x=ids, y=[s.tool_accuracy for s in scores], marker_color="#72B7B2"),
                ])
                fig.update_layout(
                    barmode="group",
                    yaxis=dict(range=[0, 1.1], title="Score"),
                    xaxis_title="Question ID",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    margin=dict(l=40, r=40, t=40, b=40),
                    height=380,
                )
                st.plotly_chart(fig, use_container_width=True)

                # Detail table
                st.subheader("Details")
                for score in scores:
                    with st.expander(f"{score.question_id} - {score.question}"):
                        # Metrics row
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Relevancy", f"{score.relevancy:.2f}")
                        c2.metric("Tool Accuracy (F1)", f"{score.tool_accuracy:.2f}")
                        c3.metric("Average", f"{score.average:.2f}")

                        # Tool comparison
                        tc1, tc2 = st.columns(2)
                        tc1.markdown(f"**Expected tools:** `{'`, `'.join(score.expected_tool)}`")
                        tc2.markdown(f"**Used tools:** `{'`, `'.join(score.tools_used)}`" if score.tools_used else "**Used tools:** none")

                        # Judge rationale inline - most relevant info for human review
                        st.markdown(f"**Judge rationale:** {score.judge_reason}")

                        # Judge LLM reasoning flow (full prompt/response under the hood)
                        with st.expander("Judge LLM reasoning - prompt, raw response", expanded=False):
                            st.markdown("**Prompt sent to judge:**")
                            st.code(score.judge_prompt, language="text")
                            st.markdown("**Raw judge response:**")
                            st.code(score.judge_response, language="json")

                        # ReAct trace with final agent answer
                        with st.expander("ReAct trace - thoughts, tool calls, observations, final answer", expanded=False):
                            for step in score.react_steps:
                                kind = step["kind"]
                                if kind == "system":
                                    continue
                                elif kind == "thought":
                                    st.markdown(f"**Thought:** {step['content']}")
                                elif kind == "action":
                                    st.markdown(f"**Action:** `{step['tool_name']}`")
                                    st.code(step["content"], language="json")
                                elif kind == "observation":
                                    st.markdown("**Observation:**")
                                    st.code(step["content"], language="text")
                                elif kind == "answer":
                                    st.markdown("**Final answer:**")
                                    st.markdown(step["content"])
                                else:
                                    st.markdown(f"**{kind.capitalize()}:** {step['content']}")
