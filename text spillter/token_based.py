from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter


data = PyPDFLoader("C:\project ai 28-12-2026\document_loaders\Ankit_Soni_Acadia_AI_Analytics_Engineer_Intern_Resume.pdf")


docs = data.load()



spiltter = TokenTextSplitter(
    chunk_size = 100 , 
    chunk_overlap = 10 
)

chunks = spiltter.split_documents(docs)

print(chunks.page_content)
3