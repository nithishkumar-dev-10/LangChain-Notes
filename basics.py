from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import Literal
from pydantic import BaseModel, Field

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

"""
parser = StrOutputParser()
response = llm.invoke(filled)
text = parser.invoke(response)
print(text)
"""

class Concept(BaseModel):
    name: str = Field(description="Name of the concept")
    definition: str = Field(description="One-sentence definition")
    difficulty: Literal["easy", "medium", "hard"]
    example: str = Field(description="A short real-world example")

structured_llm = llm.with_structured_output(Concept)
result = structured_llm.invoke(filled)


print(result)
print(result.name)
print(result.difficulty)
