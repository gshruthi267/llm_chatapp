import os

from openai import OpenAI

MODEL = "gpt-5-nano"

AGENT_RULES = (
    "You are a practical task agent. For each user message, reason briefly and return either: "
    "1) the next concrete action the user should take, or "
    "2) a final answer if the goal is complete. "
    "When the goal is complete, begin the response with FINAL:. "
    "Keep responses concise and operational."
)


def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set.")
    return OpenAI(api_key=api_key)


def run_agent() -> None:
    client = get_client()
    print("Task agent ready. Type your goal. Type 'exit' to quit.")

    conversation: list[dict[str, str]] = []

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            print("Please enter a goal or message.")
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Exiting.")
            return

        conversation.append({"role": "user", "content": user_input})
        response = client.responses.create(
            model=MODEL,
            instructions=AGENT_RULES,
            input=conversation,
            store=False,
        )
        agent_reply = response.output_text.strip()
        conversation.append({"role": "assistant", "content": agent_reply})
        print(f"Agent: {agent_reply}")


if __name__ == "__main__":
    run_agent()