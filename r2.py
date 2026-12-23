
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage,ToolMessage

# create tool
@tool
def add_numbers(a:int,b:int)->int:
    """Add two number and return their sum"""
    return a+b
# 2. Store tool
tools = {
    "add_numbers": add_numbers
}
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.8,
    timeout=30,
    max_retries=2
)

# 3. Create LLM


# 4. Bind tool
llm_with_tools = llm.bind_tools([add_numbers])

# 5. Take input
message = []
prompt = input("You: ")
message.append(HumanMessage(content=prompt))

# 6. Tool calling
result = llm_with_tools.invoke(message)
message.append(result)

# 7. Tool execution
if result.tool_calls:
    for tool_call in result.tool_calls:

        tool_name = tool_call["name"]

        tool_result = tools[tool_name].invoke(
            tool_call["args"]
        )

        print("Tool executed!")
        print("Tool result:", tool_result)

        message.append(
            ToolMessage(
                content=str(tool_result),
                tool_call_id=tool_call["id"]
            )
        )

# 8. Final response
result = llm_with_tools.invoke(message)
print("AI:", result.content)
