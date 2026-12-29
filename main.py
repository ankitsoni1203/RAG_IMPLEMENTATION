
from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter


data = PyPDFLoader(
    r"C:\project ai 28-12-2026\document_loaders\deep-learning-material-dept-ece-ase-blr-1.pdf"
)
docs = data.load()
text = "\n".join([doc.page_content for doc in docs])

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap= 100
)

chunks = splitter.split_documents(docs)
 






template = ChatPromptTemplate.from_messages(
[("system" , "you are a ai that sumerizes the text "),
 ("human" , "{data}")

]



)
prompt = template.format(data=text) 
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=100
)


result =model.invoke((prompt))
print(result.content)