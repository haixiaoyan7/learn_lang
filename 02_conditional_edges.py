"""
Lesson 2: 条件边 — 分支与循环
================================
模拟一个"内容审核系统"：
  1. 接收文本
  2. 分析文本（打分）
  3. 根据分数走不同分支：
     - 高分 → 直接通过
     - 中分 → 人工审核
     - 低分 → 拒绝
  4. 最终输出结果

核心新概念：add_conditional_edges
"""

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END


# ============================================================
# 第 1 步：定义 State
# ============================================================

class ReviewState(TypedDict):
    content: str
    score: int           # 0-100 的质量评分
    decision: str        # "approved" / "needs_review" / "rejected"
    final_message: str


# ============================================================
# 第 2 步：定义 Node
# ============================================================

def analyze_content(state: ReviewState) -> dict:
    """分析内容，根据长度和关键词给出评分（模拟 AI 打分）"""
    text = state["content"]
    score = 50  # 基础分
    if len(text) > 20:
        score += 20
    if "good" in text.lower() or "great" in text.lower():
        score += 25
    if "spam" in text.lower() or "bad" in text.lower():
        score -= 40
    score = max(0, min(100, score))
    print(f"  [analyze] 评分: {score}")
    return {"score": score}


def approve(state: ReviewState) -> dict:
    """高分 → 自动通过"""
    msg = f"✅ 内容已自动通过（评分: {state['score']}）"
    print(f"  [approve] {msg}")
    return {"decision": "approved", "final_message": msg}


def manual_review(state: ReviewState) -> dict:
    """中分 → 人工审核"""
    msg = f"⚠️ 内容需要人工审核（评分: {state['score']}）"
    print(f"  [manual_review] {msg}")
    return {"decision": "needs_review", "final_message": msg}


def reject(state: ReviewState) -> dict:
    """低分 → 拒绝"""
    msg = f"❌ 内容已拒绝（评分: {state['score']}）"
    print(f"  [reject] {msg}")
    return {"decision": "rejected", "final_message": msg}


# ============================================================
# 第 3 步：定义路由函数
# ============================================================
# 路由函数读取 State，返回下一个节点的名字

def route_by_score(state: ReviewState) -> Literal["approve", "manual_review", "reject"]:
    """根据评分决定走哪个分支"""
    score = state["score"]
    if score >= 70:
        return "approve"
    elif score >= 40:
        return "manual_review"
    else:
        return "reject"


# ============================================================
# 第 4 步：构建 Graph
# ============================================================

graph_builder = StateGraph(ReviewState)

graph_builder.add_node("analyze", analyze_content)
graph_builder.add_node("approve", approve)
graph_builder.add_node("manual_review", manual_review)
graph_builder.add_node("reject", reject)

# 起点
graph_builder.add_edge(START, "analyze")

# 🔑 关键：条件边！
# add_conditional_edges(源节点, 路由函数)
# 路由函数的返回值就是目标节点的名字
graph_builder.add_conditional_edges("analyze", route_by_score)

# 三个分支都通向 END
graph_builder.add_edge("approve", END)
graph_builder.add_edge("manual_review", END)
graph_builder.add_edge("reject", END)

graph = graph_builder.compile()


# ============================================================
# 第 5 步：运行测试
# ============================================================

if __name__ == "__main__":
    test_cases = [
        "This is a great and wonderful piece of content that deserves approval",
        "A short post",
        "spam spam bad content",
    ]

    for i, text in enumerate(test_cases, 1):
        print(f"\n{'='*50}")
        print(f"测试 {i}: '{text}'")
        print(f"{'='*50}")
        result = graph.invoke({"content": text})
        print(f"  → {result['final_message']}")
