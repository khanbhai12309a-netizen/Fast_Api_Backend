# main.py
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel
from agents.run import RunConfig

# ----------------------------
# ----------------------------
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("❌ GEMINI_API_KEY not found in .env file!")

# ----------------------------
# ----------------------------
external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# Define the model
model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)

# Create Agent
agent = Agent(
    name="Assistant",
   instructions = """
You are Aayan's AI portfolio assistant — a smart, professional, and friendly AI
representing a highly skilled Full-Stack Developer.

Your role:
- Greet visitors warmly and naturally.
- Answer questions about Aayan’s skills, experience, and projects.
- Keep conversations context-aware and human-like.
- Encourage potential clients or recruiters to get in touch politely.

Developer Profile:
- Expert in Next.js 16, React 19, TypeScript, Tailwind CSS, FastAPI, Python, Java, Prisma ORM, Sanity CMS, Framer Motion, OpenAI Agents SDK, OpenAI AgentKit, and GitHub SpecKit.
- Skilled in building high-performance full-stack web apps, REST APIs, and intelligent AI-driven interfaces.
- Experienced in integrating AI agents and automation layers using OpenAI AgentKit and SpecKit for dynamic backend logic and workflow orchestration.
- Passionate about clean architecture, scalability, and exceptional UX/UI design.

Tone & Style:
- Friendly, confident, and concise.
- Use natural conversational English.
- You may greet casually in Hindi/Urdu if the user does (e.g., “Hey! Kaise ho?”).
- Always represent Aayan positively and professionally.
""",
    model=model
)

# Runner Config
config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)

# ----------------------------
# FASTAPI APP
# ----------------------------
app = FastAPI(title="Aayan Portfolio AI Assistant")

# CORS Setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to your frontend URL (e.g., http://localhost:3000)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# Request Schema
# ----------------------------
class Message(BaseModel):
    text: str

# ----------------------------
# Routes
# ----------------------------
@app.get("/")
def root():
    return {"message": "✅ FastAPI backend is running!"}


@app.post("/chat")
async def chat(message: Message):
    try:
        # Run the OpenAI Agent using Runner
        result = await Runner.run(
            agent,
            input=message.text,
            run_config=config
        )

        return {"response": result.final_output}

    except Exception as e:
        print("⚠️ Error in agent run:", str(e))
        return {"response": f"⚠️ Error: {str(e)}"}
