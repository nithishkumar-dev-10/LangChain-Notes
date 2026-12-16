from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

# defining the llm object
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


#defining the output schema 
class MentorReply(BaseModel):
    answer: str = Field(description="Clear, short answer to the question")
    key_points: list[str] = Field(description="2-4 key takeaways")
    difficulty: Literal["easy", "medium", "hard"]
    follow_up: str = Field(description="One follow-up question to test the learner")


#defining the propmt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a mentor teaching {topic} to a {level} student. "
               "Use the earlier conversation when it is relevant."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])


# 4. Convert the Pydantic result into a dict the memory wrapper can handle
def to_dict(result: MentorReply) -> dict:
    return {
        "output": result.model_dump_json(),  
        "data": result,                      
    }


#chaining the prompt with structred output
chain = prompt | llm.with_structured_output(MentorReply) | RunnableLambda(to_dict)

#creating a dict to store the prev messages
store: dict[str, InMemoryChatMessageHistory] = {}

#creating a function ,which returns the history,if no history it creates a new session 
def get_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


#it wraps our chain ,loads and save around 
chat_chain = RunnableWithMessageHistory(
    chain,
    get_history,
    input_messages_key="input",
    history_messages_key="history",
    output_messages_key="output",
)


# 
def ask(question: str, session_id: str = "nithu") -> MentorReply:
    out = chat_chain.invoke(
        {"topic": "LangChain", "level": "beginner", "input": question},
        config={"configurable": {"session_id": session_id}},
    )
    return out["data"]



session_id = "nithu" 

while True:
    change = input(f"Current session is '{session_id}'. Change session? (y/n): ").strip().lower()
    if change == "y":
        new_id = input("Enter new session ID: ").strip()
        if new_id:
            session_id = new_id
            print(f"Switched to session '{session_id}'.")

    inp = input("Enter your query : ").strip()
    if inp:
        r1 = ask(inp, session_id=session_id)
        print(r1.answer)

    c = input("Do you wanna chat more (y/n): ").strip().lower()
    if c != "y":
        break