import os
from typing import TypedDict

# Token tracking support is optional; use a local fallback when the package is unavailable.
try:
    from tokenlens import log_tokens, track_tokens  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    def track_tokens(response):
        return {"response": response}

    def log_tokens(token_data):
        print("\n===== TOKEN DATA =====")
        print(token_data)

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

load_dotenv()

# Disable LangSmith tracing unless the user explicitly enables it.
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

# State

class AgentState(TypedDict):
    question: str
    answer: str


# LLM

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    max_retries=1,
)


# Agent Function

def chatbot(state):

    question = state["question"]

    try:
        response = llm.invoke(question)

        usage = response.usage_metadata

        print("\n===== TOKEN USAGE =====")
        print(f"Input Tokens  : {usage['input_tokens']}")
        print(f"Output Tokens : {usage['output_tokens']}")
        print(f"Total Tokens  : {usage['total_tokens']}")
        print("======================\n")

        answer = response.content if hasattr(response, "content") else str(response)
    except Exception as exc:
        answer = (
            "I could not generate a response because the OpenAI/LangSmith API is unavailable "
            "or your quota/key is not valid. Please verify your API credentials and billing."
        )
        print(f"\n===== LLM ERROR =====\n{exc}")

    print("\n===== LLM RESPONSE =====")
    print(answer)

    return {
        "answer": answer
    }


# Build Graph

graph_builder = StateGraph(AgentState)

graph_builder.add_node(
    "chatbot",
    chatbot
)

graph_builder.set_entry_point(
    "chatbot"
)

graph_builder.add_edge(
    "chatbot",
    END
)

graph = graph_builder.compile()


# Local Testing

if __name__ == "__main__":

    result = graph.invoke(
        {
            "question":
            "What is Artificial Intelligence?"
        }
    )

    print("\n===== FINAL ANSWER =====")
    print(result["answer"])