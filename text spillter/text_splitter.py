from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter


splitter = CharacterTextSplitter(
    separator="",
    chunk_size =10 ,
    chunk_overlap =1,
    
)

data = PyPDFLoader("C:\project ai 28-12-2026\document_loaders\Ankit_Soni_Acadia_AI_Analytics_Engineer_Intern_Resume.pdf")

docs = data.load()


chunks = splitter.split_documents(docs)

for i in chunks :
    print(i.page_content)
    print()
    print()
    print()