from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

"""
response = llm.invoke("Explain LangChain in one sentence.")

print(response.content)

print(type(response))

print(response.response_metadata)

print(response.text)

"""

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a mentor who explains {topic} to a {level} student in simple words."),
    ("human", "{question}"),
])


filled = prompt.invoke({
    "topic": "Python",
    "level": "master",
    "question": "What is api calling ?",
})



response = llm.invoke(filled)
print(response.text)
