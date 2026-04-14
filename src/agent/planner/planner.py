"""
任务规划器模块 - 实现复杂任务的分解与执行

文件作用：
    协调ReAct引擎，处理复杂任务。
    通过LLM进行任务分类和计划生成。

设计原则：
    - LLM负责决策（分类、规划）
    - 代码负责流程控制
    - ReAct负责具体执行

核心功能：
    - classify_task: LLM分类任务复杂度
    - generate_plan: LLM生成执行计划
    - run: 执行任务（简单/复杂）
"""

import json
import logging
from typing import List, Dict, Any, Optional

from .task import Task, SubTask, TaskStatus
from .prompts import INTENT_CLASSIFY_PROMPT, PLAN_GENERATION_PROMPT

logger = logging.getLogger(__name__)


class TaskPlanner:
    """
    任务规划器 - 协调复杂任务的分解与执行
    
    作用：
        - 判断任务复杂度
        - 生成执行计划
        - 协调ReAct执行子任务
    
    Attributes:
        llm_client: LLM客户端
        react_engine: ReAct引擎实例
        tools: 可用工具列表
    """
    
    def __init__(
        self,
        llm_client,
        react_engine,
        tools: List[Dict[str, Any]]
    ):
        """
        初始化任务规划器
        
        Args:
            llm_client: LLM客户端实例
            react_engine: ReAct引擎实例
            tools: 工具定义列表
            
        Variables:
            tools_description: 工具描述文本
        """
        self.llm_client = llm_client
        self.react_engine = react_engine
        self.tools = tools
        self.tools_description = self._format_tools(tools)
    
    def _format_tools(self, tools: List[Dict[str, Any]]) -> str:
        """
        格式化工具描述
        
        Args:
            tools: 工具列表
            
        Returns:
            工具描述文本
        """
        lines = []
        for tool in tools:
            func = tool.get("function", {})
            name = func.get("name", "unknown")
            desc = func.get("description", "")
            lines.append(f"- {name}: {desc}")
        return "\n".join(lines)
    
    def run(self, user_input: str) -> str:
        """
        执行任务 - 统一入口
        
        作用：
            - 分类任务复杂度
            - 简单任务直接执行
            - 复杂任务分解后执行
        
        Args:
            user_input: 用户输入
            
        Returns:
            执行结果
        
        Variables:
            task: 任务对象
        """
        task = Task.create(user_input)
        
        logger.info(f"开始处理任务: {user_input[:50]}...")
        
        task.status = TaskStatus.PLANNING
        
        is_complex = self._classify_task(user_input)
        task.is_complex = is_complex
        
        if not is_complex:
            logger.info("判定为简单任务，直接执行")
            task.status = TaskStatus.EXECUTING
            result = self._execute_simple(user_input)
            task.status = TaskStatus.COMPLETED
            task.final_result = result
            return result
        
        logger.info("判定为复杂任务，开始规划")
        
        subtasks = self._generate_plan(user_input)
        task.subtasks = subtasks
        
        task.status = TaskStatus.EXECUTING
        result = self._execute_complex(task)
        
        task.status = TaskStatus.COMPLETED
        task.final_result = result
        
        return result
    
    def _classify_task(self, user_input: str) -> bool:
        """
        LLM分类任务复杂度
        
        Args:
            user_input: 用户输入
            
        Returns:
            True表示复杂任务，False表示简单任务
        """
        prompt = INTENT_CLASSIFY_PROMPT.format(user_input=user_input)
        
        response = self.llm_client.chat(
            messages=[{"role": "user", "content": prompt}],
            stream=False
        )
        
        result = response.strip().lower()
        logger.info(f"任务分类结果: {result}")
        
        return "complex" in result
    
    def _generate_plan(self, user_input: str) -> List[SubTask]:
        """
        LLM生成执行计划
        
        Args:
            user_input: 用户输入
            
        Returns:
            子任务列表
            
        Variables:
            prompt: 提示词
            response: LLM响应
            plan_data: 解析后的计划数据
        """
        prompt = PLAN_GENERATION_PROMPT.format(
            user_input=user_input,
            tools_description=self.tools_description
        )
        
        response = self.llm_client.chat(
            messages=[{"role": "user", "content": prompt}],
            stream=False
        )
        
        plan_data = self._parse_plan_response(response)
        
        subtasks = []
        subtask_ids = []
        
        for i, item in enumerate(plan_data.get("subtasks", [])):
            description = item.get("description", "")
            dep_indices = item.get("dependencies", [])
            
            dependencies = []
            for idx in dep_indices:
                if 0 < idx <= len(subtask_ids):
                    dependencies.append(subtask_ids[idx - 1])
            
            subtask = SubTask.create(description, dependencies)
            subtasks.append(subtask)
            subtask_ids.append(subtask.id)
        
        logger.info(f"生成计划: {len(subtasks)}个子任务")
        for st in subtasks:
            logger.info(f"  - {st.id}: {st.description[:30]}...")
        
        return subtasks
    
    def _parse_plan_response(self, response: str) -> Dict[str, Any]:
        """
        解析LLM的计划响应
        
        Args:
            response: LLM响应文本
            
        Returns:
            解析后的计划数据
        """
        try:
            json_start = response.find("{")
            json_end = response.rfind("}") + 1
            if json_start >= 0 and json_end > json_start:
                json_str = response[json_start:json_end]
                return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.error(f"解析计划失败: {e}")
        
        return {"subtasks": [{"description": response, "dependencies": []}]}
    
    def _execute_simple(self, user_input: str) -> str:
        """
        执行简单任务
        
        Args:
            user_input: 用户输入
            
        Returns:
            执行结果
        """
        return self.react_engine.run(user_input)
    
    def _execute_complex(self, task: Task) -> str:
        """
        执行复杂任务
        
        作用：
            - 按依赖顺序执行子任务
            - 注入前序结果到上下文
        
        Args:
            task: 任务对象
            
        Returns:
            最终结果
            
        Variables:
            completed_ids: 已完成的子任务ID集合
            results: 子任务结果映射
        """
        completed_ids = set()
        results = {}
        
        while True:
            executable = task.get_executable_subtasks(completed_ids)
            
            if not executable:
                break
            
            for subtask in executable:
                logger.info(f"执行子任务: {subtask.id}")
                
                subtask.status = TaskStatus.EXECUTING
                
                enhanced_input = self._build_subtask_input(subtask, results)
                
                try:
                    result = self.react_engine.run(enhanced_input)
                    subtask.result = result
                    subtask.status = TaskStatus.COMPLETED
                    completed_ids.add(subtask.id)
                    results[subtask.id] = result
                    logger.info(f"子任务完成: {subtask.id}")
                except Exception as e:
                    subtask.status = TaskStatus.FAILED
                    logger.error(f"子任务失败: {subtask.id}, 错误: {e}")
                    raise
        
        last_result = results.get(task.subtasks[-1].id, "") if task.subtasks else ""
        
        return last_result
    
    def _build_subtask_input(
        self,
        subtask: SubTask,
        results: Dict[str, str]
    ) -> str:
        """
        构建子任务输入（注入前序结果）
        
        Args:
            subtask: 子任务对象
            results: 已完成的子任务结果
            
        Returns:
            增强后的任务输入
        """
        if not subtask.dependencies:
            return subtask.description
        
        context_parts = ["以下是前置任务的结果："]
        
        for dep_id in subtask.dependencies:
            if dep_id in results:
                context_parts.append(f"\n【前置任务结果】\n{results[dep_id]}")
        
        context_parts.append(f"\n请基于以上信息完成：{subtask.description}")
        
        return "\n".join(context_parts)
