"""
查询工具模块 - 获取角色和系统信息

文件作用：
    提供角色信息查询能力，让Agent能够获取当前角色的属性。
    依赖ICharacterCapability接口，与ChatManager解耦。

使用场景：
    - 用户问"你是谁"
    - 用户问"你的性格是什么"
    - Agent需要了解角色背景

核心类：
    - GetCharacterInfoInput: 查询工具输入模型
    - GetCharacterInfoTool: 获取角色信息工具
    - GetSystemInfoTool: 获取系统信息工具
"""

from typing import Optional
from pydantic import Field

from .base import Tool, ToolInput, ToolResult, ToolCategory
from ..interfaces import ICharacterCapability


class GetCharacterInfoInput(ToolInput):
    """
    获取角色信息工具输入模型
    
    Attributes:
        field: 要查询的字段名
    """
    field: str = Field(
        description="要查询的角色字段，如 name(名称), personality(性格), background(背景), greeting(问候语)"
    )


class GetCharacterInfoTool(Tool):
    """
    获取角色信息工具 - 查询当前角色的属性
    
    作用：
        - 获取角色名称、性格、背景等信息
        - 帮助Agent了解当前扮演的角色
    
    使用示例：
        Input: {"field": "personality"}
        Output: {
            "success": true,
            "data": "温柔、善解人意、有点小傲娇",
            "message": "角色性格信息"
        }
    
    依赖：
        - ICharacterCapability: 角色信息接口
        - ChatManager: 实现角色信息能力
    
    可查询字段：
        - name: 角色名称
        - personality: 性格特点
        - background: 背景故事
        - greeting: 问候语
        - system_prompt: 系统提示词
    """
    
    name = "get_character_info"
    description = "获取当前角色的信息。当用户询问角色相关问题时使用此工具，如'你是谁'、'你的性格是什么'。"
    category = ToolCategory.QUERY
    input_model = GetCharacterInfoInput
    timeout = 5
    
    def __init__(self, character: ICharacterCapability):
        """
        初始化角色信息工具
        
        Args:
            character: 角色信息能力实现（如ChatManager）
        
        Variables:
            _character: 角色信息能力实例
        """
        super().__init__()
        self._character = character
    
    def execute(self, input_data: GetCharacterInfoInput) -> ToolResult:
        """
        执行角色信息查询
        
        作用：获取指定字段的角色信息
        
        Args:
            input_data: 验证后的输入参数
            
        Returns:
            角色信息
        """
        try:
            value = self._character.get_character_info(input_data.field)
            
            if value is None:
                return ToolResult(
                    success=False,
                    error=f"字段不存在: {input_data.field}",
                    message=f"角色没有 '{input_data.field}' 这个属性"
                )
            
            return ToolResult(
                success=True,
                data=value,
                message=f"角色 {input_data.field} 信息"
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                message="获取角色信息失败"
            )


class GetCharacterNameInput(ToolInput):
    """
    获取角色名称工具输入模型
    
    Attributes:
        无参数
    """
    pass


class GetCharacterNameTool(Tool):
    """
    获取角色名称工具 - 快速获取当前角色名称
    
    作用：
        - 获取当前扮演的角色名称
        - 比get_character_info更简洁
    
    使用示例：
        Input: {}
        Output: {"success": true, "data": "温凉"}
    """
    
    name = "get_character_name"
    description = "获取当前角色的名称。当需要知道角色名字时使用此工具。"
    category = ToolCategory.QUERY
    input_model = GetCharacterNameInput
    timeout = 5
    
    def __init__(self, character: ICharacterCapability):
        """
        初始化获取名称工具
        
        Args:
            character: 角色信息能力实现
        """
        super().__init__()
        self._character = character
    
    def execute(self, input_data: GetCharacterNameInput) -> ToolResult:
        """
        执行获取角色名称
        
        Args:
            input_data: 验证后的输入参数
            
        Returns:
            角色名称
        """
        try:
            name = self._character.character_name
            return ToolResult(
                success=True,
                data=name,
                message=f"当前角色: {name}"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                message="获取角色名称失败"
            )


class GetSessionInfoInput(ToolInput):
    """
    获取会话信息工具输入模型
    
    Attributes:
        无参数
    """
    pass


class GetSessionInfoTool(Tool):
    """
    获取会话信息工具 - 查询当前会话状态
    
    作用：
        - 获取当前会话的基本信息
        - 包括会话ID、消息数量、当前轮次等
    
    使用示例：
        Input: {}
        Output: {
            "success": true,
            "data": {
                "session_id": "sess_123",
                "message_count": 10,
                "current_round": 5
            }
        }
    """
    
    name = "get_session_info"
    description = "获取当前会话的信息，包括会话ID、消息数量等。"
    category = ToolCategory.QUERY
    input_model = GetSessionInfoInput
    timeout = 5
    
    def __init__(self, session_id: str, message_count_func):
        """
        初始化会话信息工具
        
        Args:
            session_id: 会话ID
            message_count_func: 获取消息数量的函数
        """
        super().__init__()
        self._session_id = session_id
        self._get_message_count = message_count_func
    
    def execute(self, input_data: GetSessionInfoInput) -> ToolResult:
        """
        执行获取会话信息
        
        Args:
            input_data: 验证后的输入参数
            
        Returns:
            会话信息
        """
        try:
            return ToolResult(
                success=True,
                data={
                    "session_id": self._session_id,
                    "message_count": self._get_message_count()
                },
                message="当前会话信息"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                message="获取会话信息失败"
            )
