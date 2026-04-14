"""
ReAct引擎集成测试脚本

文件作用：
    测试ReAct推理引擎的完整流程。
    包括工具注册、LLM调用、工具执行、结果返回。

测试场景：
    1. 用户询问历史对话
    2. LLM决定调用search_history工具
    3. 工具执行并返回结果
    4. LLM基于结果生成回答
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent import (
    ToolRegistry,
    ToolExecutor,
    ReActEngine,
    ReActEngineBuilder,
    StepResult,
    SearchHistoryTool,
    SaveMemoryTool,
    GetCharacterInfoTool
)
from src.llm.client import LLMClient


class MockChatManager:
    """
    模拟ChatManager - 用于测试
    
    作用：提供工具所需的接口实现，无需真实数据库和向量库
    """
    
    def __init__(self):
        self.character_name = "测试助手"
        self._mock_history = [
            "用户: 我最近想学吉他\n助手: 学吉他是很好的选择！",
            "用户: 吉他大概多少钱\n助手: 入门吉他大概500-2000元",
            "用户: 有什么推荐的吉他品牌吗\n助手: 雅马哈、卡马都是不错的入门品牌"
        ]
    
    def get_relevant_history(self, query: str, top_k: int = 3, **kwargs) -> list:
        """模拟检索历史对话"""
        print(f"[Mock] 检索历史: query={query}, top_k={top_k}")
        
        results = []
        for h in self._mock_history:
            if query.lower() in h.lower():
                results.append(h)
        
        return results[:top_k] if results else self._mock_history[:top_k]
    
    def mark_important(self, round_num: int, tags: list, importance: int = 3) -> bool:
        """模拟标记重要记忆"""
        print(f"[Mock] 标记重要: round={round_num}, tags={tags}, importance={importance}")
        return True
    
    def get_memory_weight(self, importance: int) -> float:
        """获取记忆权重"""
        return 1.5
    
    def get_character_info(self, field: str) -> str:
        """获取角色信息"""
        info = {
            "name": self.character_name,
            "personality": "友好、乐于助人",
            "background": "我是一个AI助手"
        }
        return info.get(field)


def on_step_callback(step: StepResult):
    """
    步骤回调函数 - 打印每步执行情况
    
    Args:
        step: 步骤结果
    """
    print(f"\n{'='*50}")
    print(f"步骤 {step.step}:")
    if step.thought:
        print(f"  思考: {step.thought[:100]}...")
    if step.tool_name:
        print(f"  工具: {step.tool_name}")
        print(f"  参数: {step.tool_args}")
        print(f"  观察: {step.observation[:100] if step.observation else 'None'}...")
    if step.is_final:
        print(f"  最终回答: {step.final_answer}")
    print(f"{'='*50}")


def test_react_engine():
    """测试ReAct引擎"""
    print("\n" + "="*60)
    print("ReAct引擎集成测试")
    print("="*60)
    
    # 1. 创建模拟ChatManager
    chat_manager = MockChatManager()
    
    # 2. 创建工具注册中心并注册工具
    registry = ToolRegistry()
    registry.register(SearchHistoryTool(chat_manager))
    registry.register(SaveMemoryTool(chat_manager))
    registry.register(GetCharacterInfoTool(chat_manager))
    
    print(f"\n已注册工具: {registry.list_names()}")
    
    # 3. 创建工具执行器
    executor = ToolExecutor(registry)
    
    # 4. 创建LLM客户端
    try:
        llm_client = LLMClient()
        print("LLM客户端创建成功")
    except Exception as e:
        print(f"LLM客户端创建失败: {e}")
        print("跳过需要真实LLM的测试")
        return
    
    # 5. 获取工具定义
    tools = registry.to_openai_format()
    
    # 6. 创建ReAct引擎
    engine = ReActEngineBuilder() \
        .with_llm_client(llm_client) \
        .with_tool_executor(executor) \
        .with_tools(tools) \
        .with_max_steps(5) \
        .with_step_callback(on_step_callback) \
        .build()
    
    print("\nReAct引擎创建成功")
    
    # 7. 执行测试
    test_queries = [
        "我们之前聊过吉他吗？",
        "你叫什么名字？",
    ]
    
    for query in test_queries:
        print(f"\n\n{'#'*60}")
        print(f"测试查询: {query}")
        print(f"{'#'*60}")
        
        try:
            result = engine.run(query)
            print(f"\n最终回答: {result}")
        except Exception as e:
            print(f"执行失败: {e}")


def test_tool_executor_only():
    """仅测试工具执行器（不需要LLM）"""
    print("\n" + "="*60)
    print("工具执行器测试（无需LLM）")
    print("="*60)
    
    # 创建模拟ChatManager
    chat_manager = MockChatManager()
    
    # 创建工具注册中心
    registry = ToolRegistry()
    registry.register(SearchHistoryTool(chat_manager))
    registry.register(GetCharacterInfoTool(chat_manager))
    
    print(f"\n已注册工具: {registry.list_names()}")
    
    # 创建执行器
    executor = ToolExecutor(registry)
    
    # 测试检索工具
    print("\n--- 测试 search_history ---")
    result = executor.execute("search_history", {"query": "吉他", "top_k": 3})
    print(f"成功: {result.success}")
    print(f"数据: {result.data}")
    print(f"消息: {result.message}")
    
    # 测试查询工具
    print("\n--- 测试 get_character_info ---")
    result = executor.execute("get_character_info", {"field": "name"})
    print(f"成功: {result.success}")
    print(f"数据: {result.data}")
    print(f"消息: {result.message}")


if __name__ == "__main__":
    # 先测试工具执行器
    test_tool_executor_only()
    
    # 再测试完整ReAct引擎（需要LLM API）
    print("\n\n是否测试完整ReAct引擎？(需要LLM API)")
    print("输入 y 继续，其他键跳过")
    
    try:
        user_input = input().strip().lower()
        if user_input == 'y':
            test_react_engine()
    except EOFError:
        print("\n跳过完整测试")
