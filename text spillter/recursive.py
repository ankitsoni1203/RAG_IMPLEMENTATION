from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

data = PyPDFLoader("C:\project ai 28-12-2026\document_loaders\Ankit_Soni_Acadia_AI_Analytics_Engineer_Intern_Resume.pdf")


docs = data.load()



spiltter = RecursiveCharacterTextSplitter(
    chunk_size = 100 , 
    chunk_overlap = 10 
)

chunks = spiltter.split_documents(docs)

print(chunks[0].page_content)
