
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from dotenv import load_dotenv
import requests
import asyncio
import os

load_dotenv()

# -------------------
# 1. LLM
# -------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3
)

# -------------------
# 2. Tools
# -------------------

search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Perform basic arithmetic: add, sub, mul, div."""

    try:
        if operation == "add":
            result = first_num + second_num

        elif operation == "sub":
            result = first_num - second_num

        elif operation == "mul":
            result = first_num * second_num

        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num

        else:
            return {"error": f"Unsupported operation: {operation}"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result
        }

    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """Fetch the latest stock quote using Alpha Vantage."""

    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    if not api_key:
        return {"error": "Alpha Vantage API key is missing"}

    url = "https://www.alphavantage.co/query"

    params = {
        "function": "GLOBAL_QUOTE",
        "symbol": symbol,
        "apikey": api_key
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        return response.json()

    except requests.RequestException as e:
        return {"error": str(e)}


tools = [
    search_tool,
    get_stock_price,
    calculator
]

llm_with_tools = llm.bind_tools(tools)


# -------------------
# 3. Chat State
# -------------------

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


SYSTEM_PROMPT = """
You are a helpful AI assistant.

You can use the following tools:

1. Calculator: For mathematical calculations.
2. DuckDuckGo Search: For searching the internet.
3. Stock Price: For retrieving stock prices.

Use tools whenever necessary to answer the user's questions.

Always provide clear and accurate answers.
"""


# -------------------
# 4. Build Graph
# -------------------

async def build_graph():

    async def chat_node(state: ChatState):

        messages = [
            SystemMessage(content=SYSTEM_PROMPT)
        ] + state["messages"]

        response = await llm_with_tools.ainvoke(messages)

        return {"messages": [response]}

    async with AsyncSqliteSaver.from_conn_string(
        "chat_history.db"
    ) as checkpointer:

        graph = StateGraph(ChatState)

        graph.add_node("chat_node", chat_node)

        graph.add_node("tools", ToolNode(tools))

        graph.add_edge(START, "chat_node")

        graph.add_conditional_edges(
            "chat_node",
            tools_condition
        )

        graph.add_edge("tools", "chat_node")

        chatbot = graph.compile(
            checkpointer=checkpointer
        )

        return chatbot


# -------------------
# 5. Main Function
# -------------------

async def main():

    chatbot = await build_graph()

    config = {
        "configurable": {
            "thread_id": "user_1"
        }
    }

    result = await chatbot.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="What is the stock price of AAPL?"
                )
            ]
        },
        config=config
    )

    print("\nAI Response:")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
# -------------------
# 4. Build Graph
# -------------------

def build_graph(checkpointer):

    async def chat_node(state: ChatState):

        messages = [
            SystemMessage(content=SYSTEM_PROMPT)
        ] + state["messages"]

        response = await llm_with_tools.ainvoke(messages)

        return {"messages": [response]}

    graph = StateGraph(ChatState)

    graph.add_node("chat_node", chat_node)

    graph.add_node("tools", ToolNode(tools))

    graph.add_edge(START, "chat_node")

    graph.add_conditional_edges(
        "chat_node",
        tools_condition
    )

    graph.add_edge("tools", "chat_node")

    chatbot = graph.compile(
        checkpointer=checkpointer
    )

    return chatbot


# -------------------
# 5. Main Function
# -------------------

async def main():
    # Open the async SQLite connection inside the running event loop
    async with AsyncSqliteSaver.from_conn_string("checkpoints.db") as checkpointer:
        # Compile the graph with the active checkpointer
        chatbot = chatbot.compile(checkpointer=checkpointer)
        
        config = {"configurable": {"thread_id": "1"}}
        result = await chatbot.ainvoke(
            {"messages": [("user", "Hello")]},
            config=config
        )
        print(result)

if __name__ == "__main__":
    asyncio.run(main())

