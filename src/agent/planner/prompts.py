"""
任务规划提示词模块 - 定义Planner所需的提示词模板

文件作用：
    提供任务分类、计划生成的提示词模板。
    所有决策由LLM完成，代码只负责流程控制。

核心提示词：
    - INTENT_CLASSIFY_PROMPT: 意图分类
    - PLAN_GENERATION_PROMPT: 计划生成
"""

INTENT_CLASSIFY_PROMPT = """你是一个任务分类器。判断用户输入是简单查询还是复杂任务。

定义：
- 简单查询：单个问题，一步即可回答，不需要多个动作
- 复杂任务：需要多个步骤、涉及多个动作、需要协调多个操作

用户输入：{user_input}

只输出一个词：simple 或 complex，不要输出其他内容。"""


PLAN_GENERATION_PROMPT = """你是一个任务规划器。将复杂任务分解为子任务。

可用工具：
{tools_description}

用户输入：{user_input}

要求：
1. 将任务分解为2-5个子任务
2. 每个子任务应该是一个明确的操作
3. 标注子任务之间的依赖关系（后面的任务依赖前面的任务结果）

输出JSON格式：
{{
    "subtasks": [
        {{
            "description": "任务描述",
            "dependencies": []
        }}
    ]
}}

注意：
- dependencies填写依赖的前置任务序号（如[1]表示依赖第1个任务）
- 只输出JSON，不要输出其他内容"""
