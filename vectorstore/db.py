from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()


data = PyPDFLoader(r"C:\project ai 28-12-2026\document_loaders\deep-learning-material-dept-ece-ase-blr-1.pdf") 
docs = data.load()

docs = [doc for doc in docs if doc.page_content.strip()]
print("Total pages:", len(docs))


embeddings = GoogleGenerativeAIEmbeddings(
    model = "gemini-embedding-2"

)
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="chroma-db",
    collection_name="deep_learning"

)

result = vectorstore.similarity_search("data analysis",k=2)

for r in result:
    print(r)

