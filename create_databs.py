from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
load_dotenv()
data = PyPDFLoader(
r"C:\project ai 28-12-2026\document_loaders\Ankit_Soni_Acadia_AI_Analytics_Engineer_Intern_Resume.pdf"
  
)

docs = data.load()
docs = [doc for doc in docs if doc.page_content.strip()]


spiltter = RecursiveCharacterTextSplitter(
    chunk_size = 1000 , chunk_overlap = 200 
)

chunks = spiltter.split_documents(docs)


embedding_model = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2"
)

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db",
    collection_name="resume_collection"
)