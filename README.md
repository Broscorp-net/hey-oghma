# D&D Voice Rules Assistant 

A voice-powered rules adjudicator designed to help Dungeon Masters resolve rules disputes quickly during live games. This project uses an ElevenLabs Conversational AI agent connected to a custom FastAPI backend that searches the web for D&D rules (via Firecrawl) and interprets them (via Azure OpenAI) to deliver a concise, spoken ruling.

## Architecture

1. **Frontend**: A static HTML page (`index.html`) embedding the ElevenLabs conversational widget.
2. **Agent**: ElevenLabs voice agent listens to the user and triggers the custom tool.
3. **Backend**: A FastAPI endpoint (`/api/rules-question`) that:
   - Takes the search query and conversational context from ElevenLabs agent.
   - Uses **Firecrawl** to search and scrape relevant D&D rules in Markdown format.
   - Truncates and formats the scraped data to fit token limits.
   - Passes the context and question to **Azure OpenAI** (GPT-4o) with a strict system prompt.
   - Returns a concise, unformatted string that ElevenLabs speaks back to the user.

## Prerequisites

- [uv](https://github.com/astral-sh/uv)
- Python 3.13
- Accounts & API Keys for:
  - [Firecrawl](https://firecrawl.dev/)
  - Azure OpenAI
  - [ElevenLabs](https://elevenlabs.io/)

## Installation

1. **Clone project**
   
2. **Install dependencies using uv:**
    ```bash
    uv add fastapi "uvicorn[standard]" openai firecrawl python-dotenv
    ```

3. **Configure Environment Variables**

4. **Update Frontend:**
    
    Open static/index.html and replace YOUR-ELEVENLABS-AGENT-ID-HERE in the <elevenlabs-convai> tag with your actual agent ID.