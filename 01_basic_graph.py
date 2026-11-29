"""
Lesson 1: LangGraph 核心概念 — State + Node + Edge
====================================================
这个例子模拟一个"文本处理流水线"：
  输入文本 → 转小写 → 计算字数 → 输出结果

不需要任何 LLM，纯 Python 逻辑，帮你理解 LangGraph 的运行机制。
"""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# ============================================================
# 第 1 步：定义 State（状态）
# ============================================================
# State 就是一个 TypedDict，定义了在图中流转的数据结构。
# 每个 Node 都能读取和更新这个 State。

class TextState(TypedDict):
    raw_text: str          # 原始输入
    processed_text: str    # 处理后的文本
    word_count: int        # 字数统计
    summary: str           # 最终摘要


# ============================================================
# 第 2 步：定义 Node（节点函数）
# ============================================================
# 每个 Node 是一个普通 Python 函数：
#   - 接收当前 State
#   - 返回一个 dict，包含要更新的字段（会 merge 到 State 中）

def normalize(state: TextState) -> dict:
    """节点1：清洗文本 — 转小写、去除首尾空格"""
    text = state["raw_text"].strip().lower()
    print(f"  [normalize] '{state['raw_text']}' → '{text}'")
    return {"processed_text": text}


def count_words(state: TextState) -> dict:
    """节点2：统计字数"""
    words = state["processed_text"].split()
    count = len(words)
    print(f"  [count_words] 共 {count} 个单词")
    return {"word_count": count}


def generate_summary(state: TextState) -> dict:
    """节点3：生成摘要"""
    summary = f"文本共 {state['word_count']} 个单词，内容：'{state['processed_text'][:50]}...'"
    print(f"  [generate_summary] {summary}")
    return {"summary": summary}


# ============================================================
# 第 3 步：构建 Graph（图）
# ============================================================

# 3a. 用 State 类型初始化 StateGraph
graph_builder = StateGraph(TextState)

# 3b. 添加节点 —— add_node("名字", 函数)
graph_builder.add_node("normalize", normalize)
graph_builder.add_node("count_words", count_words)
graph_builder.add_node("generate_summary", generate_summary)

# 3c. 添加边 —— 定义执行顺序
#     START → normalize → count_words → generate_summary → END
graph_builder.add_edge(START, "normalize")
graph_builder.add_edge("normalize", "count_words")
graph_builder.add_edge("count_words", "generate_summary")
graph_builder.add_edge("generate_summary", END)

# 3d. 编译图 —— 生成可执行的 CompiledGraph
graph = graph_builder.compile()


# ============================================================
# 第 4 步：运行！
# ============================================================

if __name__ == "__main__":
    print("=" * 50)
    print("LangGraph Lesson 1: 基础图")
    print("=" * 50)

    input_state = {"raw_text": "  Hello World from LangGraph  "}

    print(f"\n输入: {input_state}\n")
    print("执行流程:")
    result = graph.invoke(input_state)
    print(f"\n最终结果:")
    print(f"  processed_text = '{result['processed_text']}'")
    print(f"  word_count     = {result['word_count']}")
    print(f"  summary        = '{result['summary']}'")

    # 再试一个
    print("\n" + "=" * 50)
    input2 = {"raw_text": "LangGraph is a Library for Building Stateful Multi-Actor Applications with LLMs"}
    print(f"\n输入: {input2}\n")
    print("执行流程:")
    result2 = graph.invoke(input2)
    print(f"\n最终结果:")
    print(f"  processed_text = '{result2['processed_text']}'")
    print(f"  word_count     = {result2['word_count']}")
    print(f"  summary        = '{result2['summary']}'")
