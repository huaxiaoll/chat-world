"""
重排序模块 - RAG检索精排组件

文件作用：
    本模块提供Cross-Encoder重排序能力，用于对检索结果进行二次精排：
    1. 接收粗排结果（Top 20-50候选）
    2. 使用Cross-Encoder对每个候选进行精确打分
    3. 返回精排后的Top K结果

重排序流程：
    粗排结果 → Cross-Encoder打分 → 按分数重排 → Top K结果

依赖：
    - sentence-transformers: Cross-Encoder模型加载和推理
"""

from .reranker import CrossEncoderReranker

__all__ = ["CrossEncoderReranker"]
