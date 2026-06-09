from fastapi import FastAPI

from agent import graph

app = FastAPI()


@app.get("/")
def home():

    return {
        "message":
        "Agent Running Successfully"
    }


@app.post("/invoke")
def invoke(query: str):

    result = graph.invoke(
        {
            "question": query
        }
    )

    return {
        "query": query,
        "answer": result["answer"]
    }