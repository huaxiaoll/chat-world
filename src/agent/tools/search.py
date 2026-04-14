"""
检索工具模块 - 历史对话检索工具

文件作用：
    提供历史对话检索能力，让Agent能够搜索过去的对话内容。
    依赖IRetrievalCapability接口，与ChatManager解耦。

使用场景：
    - 用户问"上次聊到吉他是什么时候"
    - 用户问"我们之前讨论过什么话题"
    - Agent需要查找相关历史信息

核心类：
    - SearchHistoryInput: 检索工具输入模型
    - SearchHistoryTool: 检索历史对话工具
"""

from typing import List
from pydantic import Field

from .base import Tool, ToolInput, ToolResult, ToolCategory
from ..interfaces import IRetrievalCapability


class SearchHistoryInput(ToolInput):
    """
    检索历史工具输入模型
    
    Attributes:
        query: 搜索关键词
        top_k: 返回结果数量
        method: 检索方式
    """
    query: str = Field(
        description="搜索关键词，用于检索相关历史对话"
    )
    top_k: int = Field(
        default=3,
        description="返回结果数量，默认3条"
    )
    method: str = Field(
        default="hybrid",
        description="检索方式: vector(向量检索), bm25(关键词检索), hybrid(混合检索，推荐)"
    )


class SearchHistoryTool(Tool):
    """
    检索历史对话工具 - 搜索相关历史消息
    
    作用：
        - 根据关键词检索历史对话
        - 支持多种检索方式
        - 返回最相关的历史消息
    
    使用示例：
        Input: {"query": "吉他", "top_k": 3}
        Output: {
            "success": true,
            "data": ["上次聊到吉他是在...", "关于吉他的价格...", "学吉他的建议..."]
        }
    
    依赖：
        - IRetrievalCapability: 检索能力接口
        - ChatManager: 实现检索能力
    """
    
    name = "search_history"
    description = "搜索历史对话记录，根据关键词查找相关的历史消息。当用户询问过去聊过的内容时使用此工具。"
    category = ToolCategory.SEARCH
    input_model = SearchHistoryInput
    timeout = 10
    
    def __init__(self, retrieval: IRetrievalCapability):
        """
        初始化检索工具
        
        Args:
            retrieval: 检索能力实现（如ChatManager）
        
        Variables:
            _retrieval: 检索能力实例
        """
        super().__init__()
        self._retrieval = retrieval
    
    def execute(self, input_data: SearchHistoryInput) -> ToolResult:
        """
        执行历史检索
        
        作用：调用检索能力获取相关历史消息
        
        Args:
            input_data: 验证后的输入参数
            
        Returns:
            检索结果
        """
        try:
            results = self._retrieval.get_relevant_history(
                query=input_data.query,
                top_k=input_data.top_k,
                method=input_data.method
            )
            
            if not results:
                return ToolResult(
                    success=True,
                    data=[],
                    message=f"未找到与 '{input_data.query}' 相关的历史对话"
                )
            
            return ToolResult(
                success=True,
                data=results,
                message=f"找到 {len(results)} 条相关历史对话"
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                message="历史检索失败"
            )


class SearchMemoryInput(ToolInput):
    """
    检索记忆工具输入模型 - 检索被标记为重要的记忆
    
    Attributes:
        query: 搜索关键词
        top_k: 返回结果数量
    """
    query: str = Field(
        description="搜索关键词，用于检索重要记忆"
    )
    top_k: int = Field(
        default=5,
        description="返回结果数量，默认5条"
    )


class SearchMemoryTool(Tool):
    """
    检索重要记忆工具 - 搜索被标记为重要的对话
    
    作用：
        - 只检索被用户标记为重要的记忆
        - 检索结果按重要性加权排序
    
    使用示例：
        Input: {"query": "吉他", "top_k": 5}
        Output: {
            "success": true,
            "data": ["重要：学吉他的计划...", "记住：吉他价格范围..."]
        }
    """
    
    name = "search_memory"
    description = "搜索用户标记为重要的记忆。当用户询问'你记得什么'或'我让你记住的事'时使用此工具。"
    category = ToolCategory.SEARCH
    input_model = SearchMemoryInput
    timeout = 10
    
    def __init__(self, retrieval: IRetrievalCapability):
        """
        初始化记忆检索工具
        
        Args:
            retrieval: 检索能力实现
        """
        super().__init__()
        self._retrieval = retrieval
    
    def execute(self, input_data: SearchMemoryInput) -> ToolResult:
        """
        执行记忆检索
        
        作用：检索重要记忆，结果按重要性加权
        
        Args:
            input_data: 验证后的输入参数
            
        Returns:
            检索结果
        """
        try:
            results = self._retrieval.get_relevant_history(
                query=input_data.query,
                top_k=input_data.top_k,
                method="hybrid"
            )
            
            if not results:
                return ToolResult(
                    success=True,
                    data=[],
                    message=f"未找到与 '{input_data.query}' 相关的重要记忆"
                )
            
            return ToolResult(
                success=True,
                data=results,
                message=f"找到 {len(results)} 条相关记忆"
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                message="记忆检索失败"
            )
