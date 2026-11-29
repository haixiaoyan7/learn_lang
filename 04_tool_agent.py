"""
Lesson 4: Tool Calling Agent（ReAct 模式）
============================================
这是 LangGraph 最重要的模式！

流程：
  用户提问 → LLM 思考 → 需要工具吗？
    ├─ 是 → 调用工具 → 把结果反馈给 LLM → 再次思考（循环）
    └─ 否 → 直接回答 → END

我们会：
  1. 用 @tool 定义工具
  2. 手动搭建 Agent 图（理解原理）
  3. 然后展示 prebuilt 的快捷方式

由于没有真实 LLM，我们用模拟的方式来展示整个流程。
"""

import operator
import json
from typing import Annotated, TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import (
    HumanMessage, AIMessage, ToolMessage, BaseMessage
)
from langchain_core.tools import tool


# ============================================================
# 第 1 步：定义工具 —— 用 @tool 装饰器
# ============================================================

@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    weather_db = {
        "北京": "晴天，25°C",
        "上海": "多云，22°C",
        "深圳": "小雨，28°C",
        "纽约": "阴天，18°C",
    }
    return weather_db.get(city, f"未找到 {city} 的天气数据")


@tool
def calculate(expression: str) -> str:
    """计算数学表达式"""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"计算错误: {e}"


@tool
def search_info(query: str) -> str:
    """搜索信息"""
    return f"关于 '{query}' 的搜索结果：这是一个非常有趣的话题..."


tools = [get_weather, calculate, search_info]
tool_map = {t.name: t for t in tools}

print("已注册工具:")
for t in tools:
    print(f"  - {t.name}: {t.description}")


# ============================================================
# 第 2 步：定义 State
# ============================================================

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]


# ============================================================
# 第 3 步：模拟 LLM 的 tool_calls 行为
# ============================================================
# 真实场景中，LLM（如 GPT-4）会自动生成 tool_calls
# 这里我们模拟这个行为，让你看到完整流程

class SimulatedToolCallingLLM:
    """模拟支持 tool_calls 的 LLM"""

    def invoke(self, messages):
        last_msg = messages[-1]

        if isinstance(last_msg, HumanMessage):
            content = last_msg.content

            if "天气" in content or "weather" in content.lower():
                city = "北京"
                for c in ["北京", "上海", "深圳", "纽约"]:
                    if c in content:
                        city = c
                        break
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "call_001",
                        "name": "get_weather",
                        "args": {"city": city},
                    }]
                )

            if "计算" in content or "+" in content or "*" in content:
                import re
                expr_match = re.search(r'[\d\+\-\*\/\(\)\s\.]+', content)
                expr = expr_match.group().strip() if expr_match else "1+1"
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "id": "call_002",
                        "name": "calculate",
                        "args": {"expression": expr},
                    }]
                )

        if isinstance(last_msg, ToolMessage):
            tool_result = last_msg.content
            return AIMessage(content=f"根据查询结果：{tool_result}")

        return AIMessage(content="你好！我可以帮你查天气、做计算、搜索信息。请问需要什么帮助？")


llm = SimulatedToolCallingLLM()


# ============================================================
# 第 4 步：定义节点
# ============================================================

def agent_node(state: AgentState) -> dict:
    """Agent 节点：调用 LLM"""
    response = llm.invoke(state["messages"])
    print(f"  [agent] LLM 回复: content='{response.content[:50]}', tool_calls={len(response.tool_calls) if hasattr(response, 'tool_calls') and response.tool_calls else 0}")
    return {"messages": [response]}


def tool_node(state: AgentState) -> dict:
    """工具节点：执行 LLM 请求的工具调用"""
    last_msg = state["messages"][-1]
    results = []

    for call in last_msg.tool_calls:
        tool_fn = tool_map[call["name"]]
        result = tool_fn.invoke(call["args"])
        print(f"  [tool] 调用 {call['name']}({call['args']}) → {result}")
        results.append(ToolMessage(
            content=str(result),
            tool_call_id=call["id"],
        ))

    return {"messages": results}


# ============================================================
# 第 5 步：路由函数 —— 决定调工具还是结束
# ============================================================

def should_call_tools(state: AgentState) -> Literal["tools", "__end__"]:
    """检查 LLM 是否请求了 tool_calls"""
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    return "__end__"


# ============================================================
# 第 6 步：构建 Agent Graph
# ============================================================

graph_builder = StateGraph(AgentState)

graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", tool_node)

graph_builder.add_edge(START, "agent")

# 🔑 这就是 ReAct 的核心循环！
# agent → 有 tool_calls → tools → 回到 agent → 没有 tool_calls → END
graph_builder.add_conditional_edges("agent", should_call_tools)
graph_builder.add_edge("tools", "agent")  # 工具执行完，回到 agent

graph = graph_builder.compile()

"""
图的结构：

         ┌──────────────────────────────┐
         ↓                              │
START → [agent] → should_call_tools? ──→ [tools]
                         │
                         └──→ END (无 tool_calls)
"""


# ============================================================
# 第 7 步：运行！
# ============================================================

if __name__ == "__main__":
    test_queries = [
        "北京今天天气怎么样？",
        "帮我计算 123 + 456 * 2",
        "你好，介绍一下自己",
    ]

    for query in test_queries:
        print(f"\n{'='*50}")
        print(f"👤 用户: {query}")
        print(f"{'='*50}")

        result = graph.invoke({"messages": [HumanMessage(content=query)]})
        final_msg = result["messages"][-1]
        print(f"\n🤖 最终回答: {final_msg.content}")

        print(f"\n📝 完整消息流 ({len(result['messages'])} 条):")
        for i, msg in enumerate(result["messages"]):
            type_name = type(msg).__name__
            content = msg.content[:60] if msg.content else "(empty)"
            extra = ""
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                extra = f" [tool_calls: {[c['name'] for c in msg.tool_calls]}]"
            print(f"    {i+1}. {type_name}: {content}{extra}")
