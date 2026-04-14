"""
任务模型模块 - 定义任务和子任务的数据结构

文件作用：
    定义任务规划器所需的数据模型。
    包括任务状态、子任务、任务等。

核心类型：
    - TaskStatus: 任务状态枚举
    - SubTask: 子任务模型
    - Task: 任务模型
"""

from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
import uuid


class TaskStatus(Enum):
    """
    任务状态枚举 - 表示任务的生命周期
    
    状态流转：
        PENDING → PLANNING → EXECUTING → COMPLETED
                              ↓
                            FAILED
    """
    PENDING = "pending"        # 待处理
    PLANNING = "planning"      # 规划中
    EXECUTING = "executing"    # 执行中
    COMPLETED = "completed"    # 已完成
    FAILED = "failed"          # 失败


class SubTask(BaseModel):
    """
    子任务模型 - 任务分解后的最小执行单元
    
    作用：
        - 表示单个执行步骤
        - 记录执行状态和结果
        - 管理依赖关系
    
    Attributes:
        id: 子任务唯一标识
        description: 任务描述（会传给ReAct执行）
        dependencies: 依赖的子任务ID列表
        status: 执行状态
        result: 执行结果
    """
    id: str = Field(description="子任务ID")
    description: str = Field(description="任务描述")
    dependencies: List[str] = Field(default_factory=list, description="依赖的子任务ID")
    status: TaskStatus = Field(default=TaskStatus.PENDING, description="执行状态")
    result: Optional[str] = Field(default=None, description="执行结果")
    
    @classmethod
    def create(cls, description: str, dependencies: List[str] = None) -> "SubTask":
        """
        创建子任务
        
        Args:
            description: 任务描述
            dependencies: 依赖列表
            
        Returns:
            SubTask实例
        """
        return cls(
            id=f"subtask_{uuid.uuid4().hex[:8]}",
            description=description,
            dependencies=dependencies or [],
            status=TaskStatus.PENDING
        )


class Task(BaseModel):
    """
    任务模型 - 用户任务的完整表示
    
    作用：
        - 管理任务生命周期
        - 协调子任务执行
        - 汇总最终结果
    
    Attributes:
        id: 任务唯一标识
        user_input: 用户原始输入
        is_complex: 是否复杂任务
        subtasks: 子任务列表
        status: 整体状态
        final_result: 最终结果
    """
    id: str = Field(description="任务ID")
    user_input: str = Field(description="用户原始输入")
    is_complex: bool = Field(default=False, description="是否复杂任务")
    subtasks: List[SubTask] = Field(default_factory=list, description="子任务列表")
    status: TaskStatus = Field(default=TaskStatus.PENDING, description="整体状态")
    final_result: Optional[str] = Field(default=None, description="最终结果")
    
    @classmethod
    def create(cls, user_input: str) -> "Task":
        """
        创建任务
        
        Args:
            user_input: 用户输入
            
        Returns:
            Task实例
        """
        return cls(
            id=f"task_{uuid.uuid4().hex[:8]}",
            user_input=user_input,
            status=TaskStatus.PENDING
        )
    
    def get_executable_subtasks(self, completed_ids: set) -> List[SubTask]:
        """
        获取可执行的子任务（依赖已满足且未执行）
        
        Args:
            completed_ids: 已完成的子任务ID集合
            
        Returns:
            可执行的子任务列表
        """
        executable = []
        for subtask in self.subtasks:
            if subtask.status != TaskStatus.PENDING:
                continue
            if all(dep_id in completed_ids for dep_id in subtask.dependencies):
                executable.append(subtask)
        return executable
    
    def get_subtask_results(self) -> Dict[str, str]:
        """
        获取所有已完成子任务的结果
        
        Returns:
            子任务ID到结果的映射
        """
        return {
            st.id: st.result
            for st in self.subtasks
            if st.status == TaskStatus.COMPLETED and st.result
        }
