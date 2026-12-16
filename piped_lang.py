from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a mentor who explains {topic} to a {level} student in simple words."),
    ("human", "{question}"),
])

#Here just chaining into strouputparser

text_chain = prompt | llm | StrOutputParser()

answer = text_chain.invoke({
    "topic": "Python",
    "level": "beginner",
    "question": "What is an API?",
})



#Here we are chaining into structured_output parsing 
class Concept(BaseModel):
    name: str = Field(description="Name of the concept")
    definition: str = Field(description="One-sentence definition")
    difficulty: Literal["easy", "medium", "hard"]
    example: str = Field(description="A short real-world example")

structured_chain = prompt | llm.with_structured_output(Concept)

result = structured_chain.invoke({
    "topic": "Python",
    "level": "beginner",
    "question": "What is an API?",
})
print(result)

