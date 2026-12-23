from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain.tools import tool

from rich import print


# 1. Creating a tool 
@tool
def get_text_length(text : str) -> int:
    """Rerurns the number of character in a given text"""
    return len(text)


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.8
)


# 2. Tool binding 
llm_with_tool = llm.bind_tools([get_text_length])

result = llm.invoke("Return the number of character in the given text :'hello how are you'")
result2 = llm_with_tool.invoke("Return the number of character in the given text :'hello how are you'")

print(result)
print()
print()
print()
print()

print(result2)