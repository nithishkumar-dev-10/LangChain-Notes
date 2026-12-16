from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

response = llm.invoke("Explain LangChain in one sentence.")

print(response.content)

print(type(response))

print(response.response_metadata)

