"""
工具基类模块 - 定义工具系统的核心抽象

文件作用：
    定义工具的基类、输入输出模型和工具分类。
    所有具体工具都继承自Tool基类。

设计模式：
    - 模板方法模式：基类定义骨架，子类实现具体逻辑
    - 策略模式：不同工具有不同的执行策略

核心类：
    - ToolInput: 工具输入基类 (Pydantic Model)
    - ToolResult: 工具输出基类 (Pydantic Model)
    - Tool: 工具抽象基类
    - ToolCategory: 工具分类枚举
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, Any, Optional, Type, ClassVar
from pydantic import BaseModel, Field


class ToolCategory(Enum):
    """
    工具分类枚举 - 按功能类型分类工具
    
    作用：
        - 便于工具管理和查找
        - 支持按类别设置权限和超时
    """
    SEARCH = "search"      # 检索类：搜索历史、查找信息
    MEMORY = "memory"      # 记忆类：保存、标记、回忆
    QUERY = "query"        # 查询类：获取角色、系统信息
    ACTION = "action"      # 动作类：执行操作、调用API
    UTILITY = "utility"    # 工具类：格式转换、计算等


class ToolInput(BaseModel):
    """
    工具输入基类 - 所有工具输入的父类
    
    作用：
        - 定义输入参数的基本结构
        - 利用Pydantic自动验证参数类型
    
    使用方式：
        class SearchHistoryInput(ToolInput):
            query: str = Field(description="搜索关键词")
            top_k: int = Field(default=3, description="返回数量")
    """
    pass


class ToolResult(BaseModel):
    """
    工具输出基类 - 所有工具输出的父类
    
    作用：
        - 统一输出格式，便于后续处理
        - 包含执行状态和错误信息
    
    Attributes:
        success: 是否执行成功
        data: 返回数据
        error: 错误信息（失败时）
        message: 附加消息
    """
    success: bool = Field(default=True, description="是否执行成功")
    data: Any = Field(default=None, description="返回数据")
    error: Optional[str] = Field(default=None, description="错误信息")
    message: Optional[str] = Field(default=None, description="附加消息")
    
    class Config:
        arbitrary_types_allowed = True


class Tool(ABC):
    """
    工具抽象基类 - 所有工具的父类
    
    作用：
        - 定义工具的基本接口
        - 提供通用的工具方法
    
    设计原则：
        - 开闭原则：对扩展开放，对修改关闭
        - 单一职责：每个工具只做一件事
    
    子类必须实现：
        - name: 工具名称
        - description: 工具描述
        - category: 工具分类
        - input_model: 输入模型类
        - execute(): 执行方法
    
    Attributes:
        name: 工具唯一标识名称
        description: 工具功能描述（给LLM看）
        category: 工具分类
        input_model: 输入参数模型类
        timeout: 执行超时时间（秒）
    """
    
    name: ClassVar[str]
    description: ClassVar[str]
    category: ClassVar[ToolCategory]
    input_model: ClassVar[Type[ToolInput]]
    timeout: ClassVar[int] = 30
    
    def __init__(self):
        """初始化工具"""
        self._validate_class_attributes()
    
    def _validate_class_attributes(self):
        """
        验证类属性是否正确设置
        
        作用：确保子类正确实现了必要的类属性
        """
        required_attrs = ['name', 'description', 'category', 'input_model']
        for attr in required_attrs:
            if not hasattr(self.__class__, attr):
                raise NotImplementedError(
                    f"工具 {self.__class__.__name__} 必须定义类属性: {attr}"
                )
    
    @abstractmethod
    def execute(self, input_data: ToolInput) -> ToolResult:
        """
        执行工具 - 子类必须实现
        
        Args:
            input_data: 经过验证的输入参数
            
        Returns:
            执行结果
        """
        pass
    
    def validate_input(self, args: Dict[str, Any]) -> ToolInput:
        """
        验证并转换输入参数
        
        作用：
            - 将字典参数转换为Pydantic模型
            - 自动进行类型验证
        
        Args:
            args: 原始参数字典
            
        Returns:
            验证后的输入模型实例
            
        Raises:
            ValidationError: 参数验证失败
        """
        return self.input_model(**args)
    
    def to_openai_format(self) -> Dict[str, Any]:
        """
        转换为OpenAI Function Calling格式
        
        作用：生成LLM可识别的工具描述
        
        Returns:
            OpenAI工具定义字典
        """
        schema = self.input_model.model_json_schema()
        properties = schema.get('properties', {})
        required = schema.get('required', [])
        
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                }
            }
        }
    
    def run(self, args: Dict[str, Any]) -> ToolResult:
        """
        运行工具 - 包含验证和执行的完整流程
        
        作用：
            - 验证输入参数
            - 执行工具
            - 捕获异常并返回错误结果
        
        Args:
            args: 原始参数字典
            
        Returns:
            执行结果（成功或失败）
        """
        try:
            input_data = self.validate_input(args)
            return self.execute(input_data)
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                message=f"工具 {self.name} 执行失败"
            )
    
    def __repr__(self) -> str:
        return f"<Tool: {self.name} ({self.category.value})>"
