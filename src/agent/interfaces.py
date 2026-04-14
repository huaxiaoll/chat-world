"""
接口定义模块 - Protocol协议定义

文件作用：
    定义Agent工具系统所需的能力接口，实现依赖倒置原则。
    工具依赖接口而非具体实现，降低耦合度。

设计原则：
    - 高层模块不依赖低层模块，两者都依赖抽象
    - ChatManager实现接口，Tool依赖接口
    - 便于测试和扩展

接口列表：
    - IRetrievalCapability: 检索能力接口
    - IMemoryCapability: 记忆能力接口
    - ICharacterCapability: 角色信息接口
"""

from typing import Protocol, List, Dict, Any, Optional


class IRetrievalCapability(Protocol):
    """
    检索能力接口 - 定义历史对话检索能力
    
    作用：任何实现此接口的类都可以被SearchHistoryTool使用
    
    实现者：
        - ChatManager (chat/manager.py)
    
    使用者：
        - SearchHistoryTool (agent/tools/search.py)
    """
    
    def get_relevant_history(
        self,
        query: str,
        top_k: int = 3,
        method: str = "hybrid",
        enable_rerank: bool = None
    ) -> List[str]:
        """
        检索相关历史对话
        
        Args:
            query: 搜索关键词
            top_k: 返回结果数量
            method: 检索方式 (vector/bm25/hybrid)
            enable_rerank: 是否启用重排序
            
        Returns:
            相关历史消息列表
        """
        ...


class IMemoryCapability(Protocol):
    """
    记忆能力接口 - 定义记忆标记和管理能力
    
    作用：任何实现此接口的类都可以被SaveMemoryTool使用
    
    实现者：
        - ChatManager (chat/manager.py)
    
    使用者：
        - SaveMemoryTool (agent/tools/memory.py)
    """
    
    def mark_important(
        self,
        round_num: int,
        tags: List[str],
        importance: int = 3
    ) -> bool:
        """
        标记某轮对话为重要记忆
        
        Args:
            round_num: 对话轮次
            tags: 标签列表 (如 ["重要", "吉他"])
            importance: 重要性等级 1-5
            
        Returns:
            是否标记成功
        """
        ...
    
    def get_memory_weight(self, importance: int) -> float:
        """
        根据重要性计算检索权重
        
        Args:
            importance: 重要性等级 1-5
            
        Returns:
            检索分数权重 (固定1.5)
        """
        ...


class ICharacterCapability(Protocol):
    """
    角色信息接口 - 定义角色信息查询能力
    
    作用：任何实现此接口的类都可以被GetCharacterInfoTool使用
    
    实现者：
        - ChatManager (chat/manager.py)
    
    使用者：
        - GetCharacterInfoTool (agent/tools/query.py)
    """
    
    def get_character_info(self, field: str) -> Optional[str]:
        """
        获取角色信息
        
        Args:
            field: 字段名 (如 name, personality, background)
            
        Returns:
            字段值，不存在则返回None
        """
        ...
    
    @property
    def character_name(self) -> str:
        """获取角色名称"""
        ...


class IToolExecutorCapability(Protocol):
    """
    工具执行能力接口 - 定义工具执行环境
    
    作用：Agent执行器需要实现此接口以支持工具调用
    
    实现者：
        - ToolExecutor (agent/executor.py)
    
    使用者：
        - ReActEngine (agent/react/engine.py)
    """
    
    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行指定工具
        
        Args:
            tool_name: 工具名称
            args: 工具参数
            
        Returns:
            执行结果字典
        """
        ...
    
    def get_available_tools(self) -> List[Dict[str, Any]]:
        """
        获取可用工具列表
        
        Returns:
            工具描述列表 (OpenAI格式)
        """
        ...
