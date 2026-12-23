from dotenv import load_dotenv
load_dotenv()


import os 
import requests

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage,ToolMessage
from tavily import TavilyClient
from rich import print


## Now create tools

#Weather Tool
@tool
def get_weather(city : str) ->str:
    """Get Weather of the city"""

    api_key = os.getenv("OPENWEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={api_key}&units=metric"

    response = requests.get(url)
    data = response.json()

    if str(data.get("cod")) != "200":
        return f"Error: {data.get('message', 'Could not fetch weather')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"Weather in {city}: {desc} , {temp}°C"


#Tavily News Tool 

tavily_client = TavilyClient(api_key = os.getenv("TAVILY_API_KEY"))

@tool
def get_news(city : str)->str:
    """Get the latest news about the city"""

    response = tavily_client.search(
        query = f"latest news in {city}",
        search_depth = "basic",
        max_results = 5
    )

    results = response.get("results",[])

    if not results:
        return f"No news found for {city}"

    news_list = []

    for r in results:
        title = r.get("title","No title")
        url = r.get("url","")
        snippet = r.get("content","")

        news_list.append(
            f"- {title}\n  🔗 {url}\n  📝 {snippet[:100]}..."  # snippet means first 100 character 
        )


    return f"Latest news in {city}:\n\n + " + "\n\n".join(news_list)



# LLM Setup

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.8,
    timeout=30,
    max_retries=2
)

tools  = {
    "get_weather":get_weather,
    "get_news":get_news
}

llm_with_tool = llm.bind_tools([get_weather,get_news])


# Agent LOOP

message = []

print("Intelligent City System🚀")
print()


while True:
    user_input = input("You : ")
    if user_input.lower() == "exit":
        break
    message.append(HumanMessage(content = user_input))

    while True:
        result = llm_with_tool.invoke(message)

        message.append(result)

        if result.tool_calls:
            for tool_call in result.tool_calls:
                tool_name = tool_call['name']


                #Human_In The Loop 
                confirm = input(f"🎯Agent wants to call {tool_name} Approve (yes/no)")

                if confirm.lower() == "no":
                    print("tool call denied and I cannot get the  latest information")
                    break

                tool_result = tools[tool_name].invoke(tool_call)


                message.append(ToolMessage(
                    content = tool_result,
                    tool_call_id = tool_call['id']
                ))

            continue

        else:
            print("\n🤖 Final Answer")
            print()
            print(result.content)
            print()
            print("----------------------------------------------------------")
            break


# 1st problem = that the loop is repeating 
# 2nd probelm = misplacing like foget break , continue

# So we use the create agent to solve this and more type of problem