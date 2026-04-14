"""
重排序器模块 - Cross-Encoder精排实现

文件作用：
    本模块实现基于Cross-Encoder的重排序功能：
    1. 加载预训练的Cross-Encoder模型
    2. 对Query-Doc对进行精确相关性打分
    3. 支持批量处理提高效率

Cross-Encoder vs Bi-Encoder：
    - Bi-Encoder: Query和Doc分别编码，速度快但精度一般
    - Cross-Encoder: Query和Doc联合编码，速度慢但精度高

适用场景：
    - 对粗排结果（Top 20-50）进行精排
    - 最终返回Top 5-10高相关性结果
"""

from typing import List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class RerankResult:
    """
    重排序结果数据类 - 包含文档、原始分数和重排分数
    
    作用：封装单条重排序结果，返回给上层调用
    """
    document: any  # 文档对象（来自vector.store.Document）
    original_score: float  # 原始检索分数（来自向量/BM25/混合检索）
    rerank_score: float  # Cross-Encoder重排分数（更精确的相关性分数）


class CrossEncoderReranker:
    """
    Cross-Encoder重排序器 - 对检索结果进行精确相关性打分
    
    作用：RAG系统的精排组件，提升检索精确率
    
    工作流程：
        1. 接收粗排结果（SearchResult列表）
        2. 构建Query-Doc对
        3. Cross-Encoder批量打分
        4. 按重排分数排序返回
    
    推荐模型：
        - BAAI/bge-reranker-base: 中文首选，1.3GB
        - BAAI/bge-reranker-large: 高精度中文，2.7GB
        - cross-encoder/ms-marco-MiniLM-L-6-v2: 英文轻量，80MB
    """
    
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: Optional[str] = None,
        max_length: int = 512
    ):
        """
        初始化Cross-Encoder重排序器
        
        Args:
            model_name: 模型名称或路径
                - "BAAI/bge-reranker-base": 中文通用（推荐）
                - "BAAI/bge-reranker-large": 中文高精度
                - "cross-encoder/ms-marco-MiniLM-L-6-v2": 英文轻量
            device: 运行设备
                - None: 自动选择（优先GPU）
                - "cuda": 强制GPU
                - "cpu": 强制CPU
            max_length: 最大序列长度，超过会被截断
        
        Variables:
            model: Cross-Encoder模型实例
            _device: 实际使用的设备
        """
        self.model_name = model_name
        self.max_length = max_length
        self._device = device
        self.model = None
        
        # 延迟加载模型（首次使用时加载）
        self._model_loaded = False
    
    def _load_model(self):
        """
        延迟加载模型 - 首次调用时才加载，减少启动时间
        
        Variables:
            CrossEncoder: sentence-transformers的CrossEncoder类
        """
        if self._model_loaded:
            return
        
        try:
            import os
            os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
            
            from sentence_transformers import CrossEncoder
            
            print(f"[Reranker] 正在加载模型: {self.model_name}")
            print(f"[Reranker] 使用镜像: https://hf-mirror.com")
            self.model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
                device=self._device
            )
            self._device = self.model.device
            self._model_loaded = True
            print(f"[Reranker] 模型加载完成，设备: {self._device}")
            
        except ImportError:
            raise ImportError(
                "请安装 sentence-transformers: pip install sentence-transformers"
            )
        except Exception as e:
            raise RuntimeError(f"模型加载失败: {e}")
    
    def rerank(
        self,
        query: str,
        results: List[any],
        top_k: int = 5
    ) -> List[RerankResult]:
        """
        对检索结果进行重排序
        
        作用：使用Cross-Encoder对粗排结果进行精确打分和重排
        
        Args:
            query: 用户查询文本
            results: 粗排结果列表（SearchResult对象）
            top_k: 返回结果数量
            
        Returns:
            重排序后的结果列表，按rerank_score降序排列
        
        Variables:
            documents: 文档内容列表，用于构建Query-Doc对
            pairs: Query-Doc对列表，格式为[[query, doc_content], ...]
            scores: Cross-Encoder打分结果列表
            rerank_results: 重排序结果列表
        """
        # 确保模型已加载
        self._load_model()
        
        if not results:
            return []
        
        # 提取文档内容
        documents = [r.document.content for r in results]
        
        # 构建Query-Doc对
        pairs = [[query, doc] for doc in documents]
        
        # Cross-Encoder批量打分
        scores = self.model.predict(pairs)
        
        # 构建重排序结果
        rerank_results = []
        for i, result in enumerate(results):
            rerank_results.append(RerankResult(
                document=result.document,
                original_score=result.score,
                rerank_score=float(scores[i])
            ))
        
        # 按重排分数降序排序
        rerank_results.sort(key=lambda x: x.rerank_score, reverse=True)
        
        # 返回Top K
        return rerank_results[:top_k]
    
    def rerank_documents(
        self,
        query: str,
        documents: List[any],
        top_k: int = 5
    ) -> List[Tuple[any, float]]:
        """
        对文档列表进行重排序（简化接口）
        
        作用：直接对文档列表重排，不依赖SearchResult对象
        
        Args:
            query: 用户查询文本
            documents: 文档对象列表（需要有content属性）
            top_k: 返回结果数量
            
        Returns:
            (document, score) 元组列表，按分数降序排列
        
        Variables:
            contents: 文档内容列表
            pairs: Query-Doc对列表
            scores: 重排分数列表
            doc_scores: 文档-分数对列表
        """
        self._load_model()
        
        if not documents:
            return []
        
        # 提取文档内容
        contents = [doc.content for doc in documents]
        
        # 构建Query-Doc对并打分
        pairs = [[query, content] for content in contents]
        scores = self.model.predict(pairs)
        
        # 构建结果并排序
        doc_scores = list(zip(documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        return doc_scores[:top_k]
    
    def score_single(
        self,
        query: str,
        document: str
    ) -> float:
        """
        对单个Query-Doc对打分
        
        作用：计算单个文档与查询的相关性分数
        
        Args:
            query: 查询文本
            document: 文档文本
            
        Returns:
            相关性分数（通常范围-10到10，越高越相关）
        
        Variables:
            score: Cross-Encoder打分结果
        """
        self._load_model()
        
        score = self.model.predict([[query, document]])[0]
        return float(score)
    
    def is_available(self) -> bool:
        """
        检查重排序器是否可用
        
        Returns:
            是否成功加载模型
        """
        try:
            self._load_model()
            return self._model_loaded
        except Exception:
            return False
    
    def get_model_info(self) -> dict:
        """
        获取模型信息
        
        Returns:
            模型信息字典
        
        Variables:
            info: 模型信息字典
        """
        info = {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "device": str(self._device) if self._device else "auto",
            "loaded": self._model_loaded
        }
        
        if self._model_loaded and hasattr(self.model, 'max_seq_length'):
            info["max_seq_length"] = self.model.max_seq_length
        
        return info
