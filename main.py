from dotenv import load_dotenv
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain import hub
import os

load_dotenv()

# 1. Define the search tool correctly
@tool
def search(query: str) -> str:
    """
    Searches the internet for information using the Tavily API.
    """
    from tavily import TavilyClient
    tavily = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY"))
    print(f"--- Calling Tavily Search for: {query} ---")
    return tavily.search(query=query)

# 2. Setup LLM and Prompt
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# pull a standard prompt template for tool-calling agents
prompt = hub.pull("hwchase17/openai-tools-agent")

# 3. Initialize the Agent and Executor
tools = [search]
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

def main():
    print("Agent is starting...")
    response = agent_executor.invoke({"input": "What is the current weather in Toronto?"})
    print("\nFinal Answer:")
    print(response["output"])

if __name__ == "__main__":
    main()
