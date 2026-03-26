import os
import logging
import asyncio
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import AsyncAzureOpenAI
from firecrawl import FirecrawlApp

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

try:
    openai_client = AsyncAzureOpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-01"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
    )
    azure_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
except Exception as e:
    logger.warning(f"Failed to initialize Azure OpenAI client: {e}")
    openai_client = None

try:
    firecrawl_client = FirecrawlApp(api_key=os.getenv("FIRECRAWL_API_KEY"))
except Exception as e:
    logger.warning(f"Failed to initialize Firecrawl client: {e}")
    firecrawl_client = None

app = FastAPI(title="D&D Rules Assistant")

SYSTEM_PROMPT = """You are an expert Dungeons & Dragons rules adjudicator assisting a Dungeon Master during a live game.
Your goal is to provide fast, accurate, and concise rulings based on the provided reference material.

Instructions:
1. Cite your sources implicitly but naturally (e.g., 'According to the Player's Handbook...').
2. State the Rules As Written (RAW) clearly.
3. If the rules are ambiguous, briefly note it and suggest a common sense ruling.
4. Keep answers short and conversational, as they will be spoken aloud by a voice agent.
5. DO NOT use markdown formatting (no asterisks, hash marks, or bolding) as it ruins the text-to-speech output.
6. Do not invent rules. If the reference material does not contain the answer, rely on your general knowledge but state that you are doing so.
"""


class RulesQuestionRequest(BaseModel):
    question_and_context: str = Field(..., description="The user's question and any conversational context.")
    search_query: str = Field(..., description="The optimized search query to look up the rules.")


class RulesQuestionResponse(BaseModel):
    answer: str


@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "D&D Rules Assistant is running."}


async def search_rules(query: str) -> str:
    if not firecrawl_client:
        logger.error("Firecrawl client not initialized.")
        return ""

    try:
        results = await asyncio.wait_for(
            asyncio.to_thread(
                firecrawl_client.search,
                query=query,
                limit=5,
                scrape_options={"formats": ["markdown"]}
            ),
            timeout=12.0
        )

        items = []
        if hasattr(results, "web") and results.web:
            items = results.web
        elif isinstance(results, dict) and "data" in results:
            items = results["data"]

        if not items:
            logger.warning("No items found in Firecrawl response.")
            return ""

        assembled_text = ""
        total_chars = 0
        MAX_TOTAL_CHARS = 40000
        MAX_PAGE_CHARS = 4000

        for i, page in enumerate(items):
            if total_chars >= MAX_TOTAL_CHARS:
                break

            markdown_content = ""
            if hasattr(page, "markdown") and page.markdown:
                markdown_content = page.markdown
            elif hasattr(page, "description") and page.description:
                markdown_content = page.description
            elif isinstance(page, dict):
                markdown_content = page.get("markdown") or page.get("description", "")

            if not markdown_content:
                continue

            truncated_page = markdown_content[:MAX_PAGE_CHARS]
            chunk = f"--- Source {i + 1} ---\n{truncated_page}\n\n"

            if total_chars + len(chunk) > MAX_TOTAL_CHARS:
                remaining_space = MAX_TOTAL_CHARS - total_chars
                assembled_text += chunk[:remaining_space]
                break

            assembled_text += chunk
            total_chars += len(chunk)

        return assembled_text

    except asyncio.TimeoutError:
        logger.warning("Firecrawl search timed out after 8 seconds. Forcing fallback.")
        return ""
    except Exception as e:
        logger.error(f"Firecrawl search failed: {e}")
        return ""


async def ask_rules_llm(question: str, reference_material: str) -> str:
    if not openai_client:
        return "I'm sorry, my processing core is currently unavailable. Please check the server configuration."

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}\n\nReference Material:\n{reference_material}"}
    ]

    try:
        response = await openai_client.chat.completions.create(
            model=azure_deployment,
            messages=messages,
            temperature=0.3,
            max_tokens=1024
        )
        return response.choices[0].message.content or "I couldn't formulate an answer."
    except Exception as e:
        logger.error(f"Azure OpenAI completion failed: {e}")
        return "I'm having trouble connecting to my rulebooks right now. Please try asking again in a moment."


@app.post("/api/rules-question", response_model=RulesQuestionResponse)
async def handle_rules_question(request: RulesQuestionRequest):
    logger.info(f"Received question: {request.question_and_context}")
    logger.info(f"Search query: {request.search_query}")

    reference_material = await search_rules(request.search_query)

    if not reference_material:
        logger.warning("No reference material found or Firecrawl failed. Falling back to LLM general knowledge.")
        reference_material = "No external reference material available. Rely on your general knowledge and state that you are doing so."

    answer = await ask_rules_llm(request.question_and_context, reference_material)

    return RulesQuestionResponse(answer=answer)


if os.path.isdir("static"):
    app.mount("/", StaticFiles(directory="static", html=True), name="static")
else:
    logger.warning("The 'static' directory was not found. Static files will not be served.")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
