from langchain_community.document_loaders import WebBaseLoader
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate
url = "https://www.wikipedia.org/"




data = WebBaseLoader(url)

docs = data.load()
text = "\n".join([doc.page_content for doc in docs])


template = ChatPromptTemplate.from_messages(
[("system" , "you are a ai that sumerizes the text "),
 ("human" , "{data}")

]



)
prompt = template.format(data=docs) 
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    max_tokens=100
)
chain = template | model 


result =chain.invoke((prompt))
print(result.content)
