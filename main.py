import os
import logging
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from openai import AsyncAzureOpenAI
from firecrawl import FirecrawlApp

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Initialize Clients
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
    """Health check endpoint to verify the API is running."""
    return {"status": "ok", "message": "D&D Rules Assistant is running."}


def search_rules(query: str) -> str:
    if not firecrawl_client:
        logger.error("Firecrawl client not initialized.")
        return ""

    try:
        # Search Firecrawl with markdown scraping enabled
        results = firecrawl_client.search(
            query=query,
            limit=10,
            scrape_options={"formats": ["markdown"]}
        )

        if not results or "data" not in results:
            return ""

        assembled_text = ""
        total_chars = 0
        MAX_TOTAL_CHARS = 40000
        MAX_PAGE_CHARS = 4000

        for i, page in enumerate(results["data"]):
            if total_chars >= MAX_TOTAL_CHARS:
                break

            markdown_content = page.get("markdown", "")
            if not markdown_content:
                continue

            # Truncate individual page content
            truncated_page = markdown_content[:MAX_PAGE_CHARS]

            chunk = f"--- Source {i + 1} ---\n{truncated_page}\n\n"
            if total_chars + len(chunk) > MAX_TOTAL_CHARS:
                # Append only what fits within the remaining budget
                remaining_space = MAX_TOTAL_CHARS - total_chars
                assembled_text += chunk[:remaining_space]
                break

            assembled_text += chunk
            total_chars += len(chunk)

        return assembled_text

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
        # Ensure we return a string
        return response.choices[0].message.content or "I couldn't formulate an answer."
    except Exception as e:
        logger.error(f"Azure OpenAI completion failed: {e}")
        return "I'm having trouble connecting to my rulebooks right now. Please try asking again in a moment."


@app.post("/api/rules-question", response_model=RulesQuestionResponse)
async def handle_rules_question(request: RulesQuestionRequest):
    logger.info(f"Received question: {request.question_and_context}")
    logger.info(f"Search query: {request.search_query}")

    # 1. Search Firecrawl
    reference_material = search_rules(request.search_query)

    if not reference_material:
        logger.warning("No reference material found or Firecrawl failed. Falling back to LLM general knowledge.")
        reference_material = "No external reference material available. Rely on your general knowledge and state that you are doing so."

    # 2. Ask Azure OpenAI
    answer = await ask_rules_llm(request.question_and_context, reference_material)

    # 3. Return JSON response suitable for ElevenLabs
    return RulesQuestionResponse(answer=answer)


# Mount static files last to prevent intercepting API routes
if os.path.isdir("static"):
    app.mount("/", StaticFiles(directory="static", html=True), name="static")
else:
    logger.warning("The 'static' directory was not found. Static files will not be served.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
