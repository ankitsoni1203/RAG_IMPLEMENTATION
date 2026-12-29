from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=100
)

result = model.invoke("Hello, explain RAG in simple language")

print(result.content)