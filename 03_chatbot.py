"""
Lesson 3: 接入 LLM — 构建 ChatBot
====================================
用 LangGraph 构建一个有记忆的聊天机器人。

核心新概念：
  1. 使用 Annotated + operator.add 来"追加"消息（而非覆盖）
  2. 用 LangChain 的 ChatModel 作为节点中的 LLM
  3. MemorySaver 实现多轮对话记忆

运行前请设置环境变量（三选一）：
  export OPENAI_API_KEY="sk-..."       # OpenAI
  或启动 ollama 并 pull 一个模型         # Ollama (免费本地)
"""

import operator
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage


# ============================================================
# 第 1 步：定义 State —— 消息列表
# ============================================================
# 🔑 关键：Annotated[list, operator.add] 意味着"追加"而非"覆盖"
# 每个节点返回新消息时，会 append 到列表末尾，而不是替换整个列表

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]


# ============================================================
# 第 2 步：创建 LLM 实例
# ============================================================

def get_llm():
    """尝试多种 LLM 后端，返回第一个可用的"""
    import os

    # 方式 1: OpenAI
    if os.environ.get("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        print("[LLM] 使用 OpenAI GPT-4o-mini")
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

    # 方式 2: Ollama (本地免费)
    try:
        from langchain_ollama import ChatOllama
        import httpx
        resp = httpx.get("http://localhost:11434/api/tags", timeout=2)
        if resp.status_code == 200:
            models = resp.json().get("models", [])
            if models:
                model_name = models[0]["name"]
                print(f"[LLM] 使用 Ollama: {model_name}")
                return ChatOllama(model=model_name)
    except Exception:
        pass

    # 方式 3: 模拟 LLM（用于演示，无需任何配置）
    print("[LLM] 未检测到 LLM 后端，使用模拟 LLM")
    return None


class FakeLLM:
    """模拟 LLM，用于在没有真实 LLM 时演示流程"""
    responses = [
        "你好！我是一个模拟的聊天机器人。虽然我不是真正的 AI，但我可以帮你理解 LangGraph 的工作流程！",
        "这是一个很好的问题！在真实场景中，这里会调用 GPT/Claude 等模型来生成回复。",
        "我注意到你已经发了好几条消息了。LangGraph 的 MemorySaver 让我能记住之前的对话！",
        "没问题，继续问吧！每条消息都会被追加到 State 的 messages 列表中。",
    ]
    call_count = 0

    def invoke(self, messages):
        resp = self.responses[self.call_count % len(self.responses)]
        self.call_count += 1
        return AIMessage(content=resp)


# ============================================================
# 第 3 步：定义节点
# ============================================================

llm = get_llm() or FakeLLM()


def chatbot_node(state: ChatState) -> dict:
    """聊天节点：把所有消息发给 LLM，获取回复"""
    response = llm.invoke(state["messages"])
    # 返回一个消息列表 → 因为 operator.add，会追加到 state["messages"]
    return {"messages": [response]}


# ============================================================
# 第 4 步：构建 Graph
# ============================================================

graph_builder = StateGraph(ChatState)
graph_builder.add_node("chatbot", chatbot_node)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# 🔑 关键：MemorySaver 让图有"记忆"
# 它会自动保存每次调用后的 State，下次调用同一个 thread_id 时恢复
memory = MemorySaver()
graph = graph_builder.compile(checkpointer=memory)


# ============================================================
# 第 5 步：运行多轮对话
# ============================================================

if __name__ == "__main__":
    print("=" * 50)
    print("LangGraph ChatBot（输入 'quit' 退出）")
    print("=" * 50)

    # thread_id 标识一个对话会话，同一个 thread_id 共享记忆
    config = {"configurable": {"thread_id": "demo-thread-1"}}

    test_messages = [
        "你好！请介绍一下你自己",
        "LangGraph 和 LangChain 有什么区别？",
        "你还记得我第一条消息说了什么吗？",
    ]

    for user_input in test_messages:
        print(f"\n👤 用户: {user_input}")
        result = graph.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,  # 传入 config 以启用记忆
        )
        ai_msg = result["messages"][-1]
        print(f"🤖 Bot: {ai_msg.content}")

    # 展示记忆功能：查看完整对话历史
    print(f"\n{'='*50}")
    print("完整对话历史（来自 MemorySaver）:")
    print(f"{'='*50}")
    final_state = graph.get_state(config)
    for msg in final_state.values["messages"]:
        role = "👤" if isinstance(msg, HumanMessage) else "🤖"
        print(f"  {role} {msg.content[:80]}...")
