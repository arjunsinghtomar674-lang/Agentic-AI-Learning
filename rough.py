from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage,ToolMessage

# create tool
@tool
def add_number(a:int,b:int)->int:
    """Add two number and return their sum"""
    return a+b

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.8,
    timeout=30,
    max_retries=2
)

llm_with_tools = llm.bind_tools([add_number])

result = llm_with_tools.invoke("add number 10 and 5")

print(result)

if result.tool_calls:

    tool_call = result.tool_calls[0]

    tool_name = tool_call["name"]

    tool_result = add_number.invoke(tool_call["args"])

    print("Tool Name:", tool_name)
    print("Execution Result:", tool_result)