"""
记忆工具模块 - 标记和管理重要记忆

文件作用：
    提供记忆标记能力，让Agent能够标记重要对话。
    通过给对话打标签和重要性等级，实现记忆优先检索。

使用场景：
    - 用户说"记住这个"
    - 用户说"这很重要"
    - Agent识别到重要信息需要标记

核心类：
    - SaveMemoryInput: 记忆工具输入模型
    - SaveMemoryTool: 保存记忆工具
"""

from typing import List
from pydantic import Field

from .base import Tool, ToolInput, ToolResult, ToolCategory
from ..interfaces import IMemoryCapability


class SaveMemoryInput(ToolInput):
    """
    保存记忆工具输入模型
    
    Attributes:
        round_num: 对话轮次（默认当前轮次）
        tags: 标签列表
        importance: 重要性等级 1-5
    """
    round_num: int = Field(
        default=-1,
        description="要标记的对话轮次，-1表示当前轮次"
    )
    tags: List[str] = Field(
        default_factory=list,
        description="标签列表，如 ['重要', '吉他', '学习计划']"
    )
    importance: int = Field(
        default=3,
        ge=1,
        le=5,
        description="重要性等级 1-5，5最重要"
    )


class SaveMemoryTool(Tool):
    """
    保存记忆工具 - 标记重要对话
    
    作用：
        - 给对话打标签
        - 设置重要性等级
        - 后续检索时优先返回
    
    使用示例：
        Input: {
            "round_num": -1,
            "tags": ["重要", "吉他"],
            "importance": 5
        }
        Output: {
            "success": true,
            "message": "已标记第5轮对话为重要记忆"
        }
    
    依赖：
        - IMemoryCapability: 记忆能力接口
        - ChatManager: 实现记忆能力
    
    工作原理：
        1. 用户说"记住这个"
        2. Agent调用此工具
        3. 更新向量库中该轮对话的metadata
        4. 后续检索时，importance > 0 的文档分数 × 1.5
    """
    
    name = "save_memory"
    description = "标记当前或历史对话为重要记忆。当用户说'记住这个'、'这很重要'或需要记住某些信息时使用此工具。"
    category = ToolCategory.MEMORY
    input_model = SaveMemoryInput
    timeout = 5
    
    def __init__(self, memory: IMemoryCapability):
        """
        初始化记忆工具
        
        Args:
            memory: 记忆能力实现（如ChatManager）
        
        Variables:
            _memory: 记忆能力实例
        """
        super().__init__()
        self._memory = memory
    
    def execute(self, input_data: SaveMemoryInput) -> ToolResult:
        """
        执行记忆标记
        
        作用：标记指定轮次的对话为重要记忆
        
        Args:
            input_data: 验证后的输入参数
            
        Returns:
            标记结果
        """
        try:
            round_num = input_data.round_num
            
            success = self._memory.mark_important(
                round_num=round_num,
                tags=input_data.tags,
                importance=input_data.importance
            )
            
            if success:
                tags_str = ", ".join(input_data.tags) if input_data.tags else "无标签"
                return ToolResult(
                    success=True,
                    data={
                        "round_num": round_num,
                        "tags": input_data.tags,
                        "importance": input_data.importance
                    },
                    message=f"已标记为重要记忆 (重要性: {input_data.importance}/5, 标签: {tags_str})"
                )
            else:
                return ToolResult(
                    success=False,
                    error="标记失败",
                    message="无法标记该轮对话，请检查轮次是否正确"
                )
                
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                message="记忆标记失败"
            )


class ForgetMemoryInput(ToolInput):
    """
    取消记忆标记工具输入模型
    
    Attributes:
        round_num: 对话轮次
    """
    round_num: int = Field(
        description="要取消标记的对话轮次"
    )


class ForgetMemoryTool(Tool):
    """
    取消记忆标记工具 - 移除重要性标记
    
    作用：
        - 取消对话的重要性标记
        - 清除标签
    
    使用示例：
        Input: {"round_num": 5}
        Output: {"success": true, "message": "已取消第5轮对话的记忆标记"}
    """
    
    name = "forget_memory"
    description = "取消对话的重要性标记。当用户说'忘记这个'或'不用记了'时使用此工具。"
    category = ToolCategory.MEMORY
    input_model = ForgetMemoryInput
    timeout = 5
    
    def __init__(self, memory: IMemoryCapability):
        """
        初始化取消记忆工具
        
        Args:
            memory: 记忆能力实现
        """
        super().__init__()
        self._memory = memory
    
    def execute(self, input_data: ForgetMemoryInput) -> ToolResult:
        """
        执行取消记忆标记
        
        Args:
            input_data: 验证后的输入参数
            
        Returns:
            取消结果
        """
        try:
            success = self._memory.mark_important(
                round_num=input_data.round_num,
                tags=[],
                importance=0
            )
            
            if success:
                return ToolResult(
                    success=True,
                    message=f"已取消第{input_data.round_num}轮对话的记忆标记"
                )
            else:
                return ToolResult(
                    success=False,
                    error="取消失败",
                    message="无法取消该轮对话的标记"
                )
                
        except Exception as e:
            return ToolResult(
                success=False,
                error=str(e),
                message="取消记忆标记失败"
            )


class ListMemoryTagsInput(ToolInput):
    """
    列出记忆标签工具输入模型
    
    Attributes:
        无参数，列出所有标签
    """
    pass


class ListMemoryTagsTool(Tool):
    """
    列出记忆标签工具 - 显示所有记忆标签
    
    作用：
        - 列出所有使用过的标签
        - 帮助用户了解记忆分类
    
    使用示例：
        Input: {}
        Output: {
            "success": true,
            "data": ["重要", "吉他", "学习计划", "待办"]
        }
    """
    
    name = "list_memory_tags"
    description = "列出所有已使用的记忆标签。当用户问'我让你记住过什么'时使用此工具。"
    category = ToolCategory.MEMORY
    input_model = ListMemoryTagsInput
    timeout = 5
    
    def __init__(self, memory: IMemoryCapability):
        """
        初始化列出标签工具
        
        Args:
            memory: 记忆能力实现
        """
        super().__init__()
        self._memory = memory
    
    def execute(self, input_data: ListMemoryTagsInput) -> ToolResult:
        """
        执行列出标签
        
        Args:
            input_data: 验证后的输入参数
            
        Returns:
            标签列表
        """
        return ToolResult(
            success=True,
            data=[],
            message="标签列表功能待实现"
        )
