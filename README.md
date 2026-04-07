# Weather & News Agent

ReAct agent that answers questions about weather and news using real MCP tool calls. Demonstrates two MCP transport types - stdio subprocess servers and a remote Streamable HTTP server - with automated evaluation using LLM-as-judge and deterministic F1 scoring.

## Quick start

### Hosted version

The app is deployed on Streamlit Community Cloud. Open the link provided with the submission - no local setup needed.

### Local run

```bash
cp .env-template .env        # fill in OPENAI_API_KEY or DIAL_TOKEN
pip install -r requirements.txt
streamlit run app.py
```

No additional services to start. MCP servers launch as subprocesses automatically.

## User journey

### 1. Chat tab - ask questions

Type a question about weather or news in the input box at the bottom. The agent fetches real data via MCP tool calls and answers with specific values.

Example questions to try:

- "What is the current weather in Dublin?"
- "Give me a 3-day weather forecast for Tokyo."
- "What are the latest AI news stories on HackerNews?"
- "Should I go cycling in Berlin today, and are there any HackerNews articles about cycling?"
- "Is the air quality safe in Tokyo, and what is the tech community talking about?"

Each answer is accompanied by a collapsible ReAct trace showing every Thought, Action (tool call with arguments), and Observation (tool response) step.

### 2. Tool Inspector tab - explore MCP tools

Browse the full JSON schema for all 13 MCP tools registered in the hub. After any chat interaction, the last tool call arguments and raw response are shown for inspection.

Tools are organized by server:

- **Global Weather** (stdio) - `get_current_weather`, `get_weather_byDateTimeRange`, `get_air_quality`
- **HackerNews** (stdio) - `search_stories`, `get_stories`, `get_story_info`, `get_user_info`
- **MeteoSwiss** (HTTP) - `meteoswissLocalForecast`, `meteoswissCurrentWeather`, `meteoswissStations`, `meteoswissPollenData`, `search`, `fetch`

### 3. Evaluation tab - measure agent quality

Run the built-in evaluation dataset (13 questions: 5 weather, 5 news, 3 multi-tool). The app scores each answer on two metrics:

- **Answer Relevancy** `0.0-1.0` - LLM-as-judge with a fixed rubric
- **Tool Accuracy (F1)** `0.0-1.0` - deterministic comparison of expected vs used tools

Final score is the average of both. The Details section for each question shows:

- Judge rationale (inline)
- Full LLM judge reasoning - prompt and raw response (collapsed)
- Full ReAct trace with tool calls and observations (collapsed)

The scoring algorithm and system prompt used during evaluation are visible on the info panel.

## Architecture

```
user question
    -> system prompt (tool schemas + today's date)
    -> ReAct loop (max 6 steps):
         Thought -> Action (MCP tool call) -> Observation
         repeat until final_answer
    -> answer

MCP tool routing:
  tool name -> MCPHub -> [stdio subprocess | HTTP request] -> MCP server -> result
```

Two MCP transport types in one hub:

- **stdio**: `mcp_servers/weather/server.py` and `mcp_servers/news/server.py` run as FastMCP child processes. No external services or API keys required - weather via Open-Meteo, news via HackerNews Algolia.
- **Streamable HTTP**: MeteoSwiss public MCP server at `https://meteoswiss-mcp.ars.is/mcp`. Switzerland-only coverage. No API key required.

Evaluation metrics:

- **Answer Relevancy**: second LLM call with the question, agent answer, and a rubric. Returns a float with a one-sentence rationale.
- **Tool Accuracy F1**: `precision = matched / used`, `recall = matched / expected`, `F1 = 2*P*R / (P+R)`. No LLM involved.

## Configuration

Copy `.env-template` to `.env` and fill in credentials. Two LLM provider options:

**Option A - OpenAI API (recommended, works on Streamlit Cloud):**

```
OPENAI_API_KEY=sk-...
OPENAI_CHAT_MODEL=gpt-4o-mini   # optional, default: gpt-4o-mini
```

**Option B - EPAM DIAL proxy (requires EPAM VPN):**

```
DIAL_BASE_URL=https://ai-proxy.lab.epam.com
DIAL_TOKEN=your-dial-token-here
DIAL_CHAT_MODEL=gpt-4o
```

If both are set, OpenAI takes priority. MCP tool servers (weather, news) require no credentials - they call public APIs only.

For Streamlit Cloud deployment, add the same variables in Settings > Secrets (TOML format):

```toml
OPENAI_API_KEY = "sk-..."
OPENAI_CHAT_MODEL = "gpt-4o-mini"
```

## Deployment to Streamlit Community Cloud

To publish this app independently of the EPAM course repository:

1. Create a new public GitHub repository.
2. Copy all files from this folder (`module-3.4-agents-mcp/`) to the repository root.
3. Do not include `.env` (contains credentials). All other files including `.env-template` are safe to commit.
4. Push to GitHub.
5. Go to [share.streamlit.io](https://share.streamlit.io), connect the repository, set `app.py` as the entry point.
6. In Settings > Secrets, add `OPENAI_API_KEY` and optionally `OPENAI_CHAT_MODEL`.

The app will start automatically. MCP stdio servers launch as subprocesses inside the Streamlit Cloud container - no additional infrastructure needed.

## Project structure

```
.env-template          # credential template (safe to commit)
.env                   # real credentials (gitignored)
requirements.txt       # Python dependencies
app.py                 # Streamlit entry point - Chat, Tool Inspector, Evaluation tabs
eval_questions.json    # evaluation dataset - 13 questions with expected tools
agent/
  dial_client.py       # LLM client - OpenAI or EPAM DIAL, auto-detected from env
  mcp_hub.py           # MCP hub - stdio + HTTP transport, synchronous interface
  orchestrator.py      # ReAct loop - Thought / Action / Observation / Answer
  evaluation.py        # scoring - LLM-as-judge relevancy + F1 tool accuracy
mcp_servers/
  weather/server.py    # FastMCP stdio server - Open-Meteo weather API (3 tools)
  news/server.py       # FastMCP stdio server - HackerNews Algolia API (4 tools)
img/
  task-definition.png  # original task screenshot
```
