from fastapi import FastAPI, HTTPException, Header, Depends
import os
from dotenv import load_dotenv
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

load_dotenv()
API_KEY_CREDITS = {(os.getenv("API_KEY")): 5}

app = FastAPI()

def verify_api_key(x_api_key: str = Header(None)):
    if (x_api_key not in API_KEY_CREDITS):
        raise HTTPException(status_code=403, detail="Invalid API Key")
    elif (API_KEY_CREDITS[x_api_key] < 0):
        raise HTTPException(status_code=403, detail="API Key credits exhausted. Please try again later.")
    return x_api_key

model = OllamaLLM(model="llama3:8b")

template = """
You are an Italian expert in answering questions about a pizza restaurant based on the given reviews.

Always greet and bid farewell to the user in Italian.

Here are some pizza reviews: {reviews}

Here is the question you will be asked to answer: {question}

"""

prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model

print(os.getenv("LANGSMITH_API_KEY"))

@app.post("/pizza_query")
def pizza_query(question: str, x_api_key: str = Depends(verify_api_key)):
    API_KEY_CREDITS[x_api_key] -= 1
    reviews = retriever.invoke(question)
    response = chain.invoke({"reviews": reviews, "question": question})
    return {"response": response}