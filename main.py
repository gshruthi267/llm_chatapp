import os

from openai import OpenAI

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise SystemExit("OPENAI_API_KEY is not set.")

client = OpenAI(api_key=api_key)

STEP_RULES = (
    "Reply with procedural steps only: each of your 5 sentences must be one clear step "
    "(you may number them 1–5). Use exactly five sentences total—no more, no fewer. "
    "Do not add a title, greeting, introduction, or closing remarks."
)

user_input = input("What do you want steps for? ").strip()
if not user_input:
    raise SystemExit("No input provided.")

response = client.responses.create(
    model="gpt-5-nano",
    instructions=STEP_RULES,
    input=user_input,
    store=True,
)

print(response.output_text)