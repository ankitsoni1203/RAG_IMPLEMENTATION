from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

embeddings_model = GoogleGenerativeAIEmbeddings(
    model = 'models/gemini-embedding-001'
)

vector_store = Chroma(
    persist_directory='C:\project ai 28-12-2026\chroma-db',
    embedding_function=embeddings_model
)


retreiver = vector_store.as_retriever(
    search_type = 'mmr',
    search_kwargs ={
        "k":4 , 
        "fetch_k":10,
        "lambda_mult":0.5
    }
)


llm = ChatGroq(model='openai/gpt-oss-120b')



#prompt template 



prompt = ChatPromptTemplate.from_messages([

    (
"system",
            """You are a helpful AI assistant.
Use ONLY the provided context to answer the question.
If the answer is not present in the context,
say: "I could not find the answer in the document."
"""

    ),
    (
            "human",
            """Context:
{context}

Question:
{question}
"""
        )
]
)

print("rag system created ")
print("press 0 to exit")


while True:
    query = input("you : ")
    if query =="0":
        break

    docs= retreiver.invoke(query)
    context ="".join([doc.page_content for doc in docs])

    final_prompt = prompt.invoke({
        "context":context,
        "question" : query
    })

    response = llm.invoke(final_prompt)

    print(f"\n AI: {response.content}")
