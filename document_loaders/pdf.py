
from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


data = PyPDFLoader(
    r"document_loaders\Ankit_Soni_Acadia_AI_Analytics_Engineer_Intern_Resume.pdf"
)

docs = data.load()
text = "\n".join([doc.page_content for doc in docs])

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