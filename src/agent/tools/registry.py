"""
工具注册中心模块 - 管理所有可用工具

文件作用：
    提供工具的注册、查找、列表功能。
    支持按类型分类管理工具。

设计模式：
    - 注册表模式：集中管理所有工具实例
    - 单例模式：全局唯一的注册中心

核心功能：
    - register(): 注册工具
    - get(): 获取工具
    - list_all(): 列出所有工具
    - list_by_category(): 按类型列出工具
    - to_openai_format(): 转换为OpenAI格式
"""

from typing import Dict, List, Optional
from .base import Tool, ToolCategory


class ToolRegistry:
    """
    工具注册中心 - 管理所有可用工具
    
    作用：
        - 集中存储和管理工具实例
        - 提供工具查找和列表功能
        - 生成LLM可识别的工具描述
    
    使用方式：
        registry = ToolRegistry()
        registry.register(SearchHistoryTool())
        tool = registry.get("search_history")
        tools = registry.to_openai_format()
    
    Attributes:
        _tools: 工具名称到工具实例的映射
        _categories: 工具分类到工具名称列表的映射
    """
    
    def __init__(self):
        """
        初始化工具注册中心
        
        Variables:
            _tools: 工具字典，key为工具名称，value为工具实例
            _categories: 分类字典，key为分类枚举，value为工具名称列表
        """
        self._tools: Dict[str, Tool] = {}
        self._categories: Dict[ToolCategory, List[str]] = {
            category: [] for category in ToolCategory
        }
    
    def register(self, tool: Tool) -> None:
        """
        注册工具到注册中心
        
        作用：将工具实例添加到注册中心，支持按名称和分类查找
        
        Args:
            tool: 工具实例
            
        Raises:
            ValueError: 工具名称已存在
        """
        if tool.name in self._tools:
            raise ValueError(f"工具名称已存在: {tool.name}")
        
        self._tools[tool.name] = tool
        self._categories[tool.category].append(tool.name)
    
    def unregister(self, name: str) -> bool:
        """
        注销工具
        
        作用：从注册中心移除工具
        
        Args:
            name: 工具名称
            
        Returns:
            是否注销成功
        """
        if name not in self._tools:
            return False
        
        tool = self._tools[name]
        self._categories[tool.category].remove(name)
        del self._tools[name]
        return True
    
    def get(self, name: str) -> Optional[Tool]:
        """
        根据名称获取工具
        
        Args:
            name: 工具名称
            
        Returns:
            工具实例，不存在则返回None
        """
        return self._tools.get(name)
    
    def has(self, name: str) -> bool:
        """
        检查工具是否存在
        
        Args:
            name: 工具名称
            
        Returns:
            是否存在
        """
        return name in self._tools
    
    def list_all(self) -> List[Tool]:
        """
        列出所有已注册的工具
        
        Returns:
            工具实例列表
        """
        return list(self._tools.values())
    
    def list_names(self) -> List[str]:
        """
        列出所有工具名称
        
        Returns:
            工具名称列表
        """
        return list(self._tools.keys())
    
    def list_by_category(self, category: ToolCategory) -> List[Tool]:
        """
        按分类列出工具
        
        Args:
            category: 工具分类
            
        Returns:
            该分类下的工具列表
        """
        names = self._categories.get(category, [])
        return [self._tools[name] for name in names if name in self._tools]
    
    def to_openai_format(self) -> List[Dict]:
        """
        转换为OpenAI Function Calling格式
        
        作用：生成LLM可识别的工具描述列表
        
        Returns:
            OpenAI工具定义列表
        """
        return [tool.to_openai_format() for tool in self._tools.values()]
    
    def get_tool_descriptions(self) -> str:
        """
        获取工具描述文本（用于提示词）
        
        作用：生成人类可读的工具描述，用于非Function Calling场景
        
        Returns:
            工具描述文本
        """
        lines = ["可用工具列表:"]
        for tool in self._tools.values():
            lines.append(f"\n## {tool.name}")
            lines.append(f"描述: {tool.description}")
            lines.append(f"分类: {tool.category.value}")
            
            schema = tool.input_model.model_json_schema()
            properties = schema.get('properties', {})
            if properties:
                lines.append("参数:")
                for prop_name, prop_info in properties.items():
                    prop_type = prop_info.get('type', 'any')
                    prop_desc = prop_info.get('description', '')
                    required = prop_name in schema.get('required', [])
                    req_mark = "(必填)" if required else "(可选)"
                    lines.append(f"  - {prop_name}: {prop_type} {req_mark} {prop_desc}")
        
        return "\n".join(lines)
    
    def count(self) -> int:
        """
        获取已注册工具数量
        
        Returns:
            工具数量
        """
        return len(self._tools)
    
    def count_by_category(self) -> Dict[ToolCategory, int]:
        """
        按分类统计工具数量
        
        Returns:
            分类到数量的映射
        """
        return {
            category: len(names)
            for category, names in self._categories.items()
        }
    
    def clear(self) -> None:
        """
        清空所有已注册的工具
        """
        self._tools.clear()
        for category in self._categories:
            self._categories[category] = []
    
    def __len__(self) -> int:
        return len(self._tools)
    
    def __contains__(self, name: str) -> bool:
        return name in self._tools
    
    def __repr__(self) -> str:
        return f"<ToolRegistry: {len(self._tools)} tools>"


class ToolRegistrySingleton:
    """
    工具注册中心单例 - 全局唯一的注册中心
    
    作用：提供全局访问点，确保所有模块使用同一个注册中心
    
    使用方式：
        registry = ToolRegistrySingleton.get_instance()
        registry.register(tool)
    """
    
    _instance: Optional[ToolRegistry] = None
    
    @classmethod
    def get_instance(cls) -> ToolRegistry:
        """
        获取单例实例
        
        Returns:
            全局唯一的ToolRegistry实例
        """
        if cls._instance is None:
            cls._instance = ToolRegistry()
        return cls._instance
    
    @classmethod
    def reset(cls) -> None:
        """
        重置单例（主要用于测试）
        """
        cls._instance = None
