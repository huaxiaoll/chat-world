"""
向量存储模块 - RAG检索系统核心组件

文件作用：
    本模块提供完整的RAG检索能力，支持多种检索方式：
    1. 向量检索（语义匹配）：基于FAISS的密集向量检索
    2. BM25检索（关键词匹配）：基于rank-bm25的关键词检索
    3. 混合检索（融合召回）：结合向量和BM25，使用RRF算法融合结果
    4. 重排序检索（精排）：Cross-Encoder对粗排结果进行精确打分

检索流程：
    用户Query → 向量化 → 向量检索（语义） + BM25检索（关键词） → RRF融合 → Cross-Encoder重排 → Top_K结果

V2新增：
    - search_with_rerank(): 混合检索 + Cross-Encoder重排序

依赖：
    - faiss: 向量索引和检索
    - rank-bm25: BM25关键词检索算法
    - jieba: 中文分词
    - sentence-transformers: Cross-Encoder重排序（可选）
    - vector.embedding: 文本嵌入服务
"""

import os
import json
import pickle
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field, asdict
import numpy as np
import faiss

# 导入 BM25 算法库和中文分词库
from rank_bm25 import BM25Okapi
import jieba

from vector.embedding import EmbeddingService


@dataclass
class Document:
    """
    文档数据类 - 存储文档内容、元数据和向量
    
    作用：作为向量库和BM25索引的基本存储单元
    """
    id: str  # 文档唯一标识
    content: str  # 文档文本内容
    metadata: Dict[str, Any] = field(default_factory=dict)  # 元数据（如session_id, role等）
    embedding: Optional[List[float]] = None  # 文档的向量表示（用于向量检索）


@dataclass
class SearchResult:
    """
    搜索结果数据类 - 包含文档和相似度分数
    
    作用：封装单条检索结果，返回给上层调用
    """
    document: Document  # 匹配的文档
    score: float  # 相似度分数（不同检索方式分数范围不同）


class VectorStore:
    """
    向量存储类 - 基于FAISS的向量数据库，支持混合检索和重排序
    
    作用：RAG系统的核心检索组件，提供多种检索方式：
    - search(): 向量语义检索
    - search_bm25(): BM25关键词检索  
    - search_hybrid(): 混合检索（RRF融合）
    - search_with_rerank(): 混合检索 + Cross-Encoder重排序（V2）
    
    V2新增：
        - 支持Cross-Encoder重排序，提升检索精确率
        - 重排序器延迟加载，减少启动时间
    """
    
    def __init__(
        self,
        embedding_service: EmbeddingService,
        persist_dir: str = None,
        enable_rerank: bool = False,
        rerank_model: str = "BAAI/bge-reranker-base"
    ):
        """
        初始化向量存储
        
        Args:
            embedding_service: 嵌入服务，用于文本转向量
            persist_dir: 持久化目录，存储索引和文档数据
            enable_rerank: 是否启用重排序功能
            rerank_model: 重排序模型名称（仅在enable_rerank=True时生效）
        
        Variables:
            dimension: 向量维度，由嵌入服务决定
            index: FAISS向量索引，用于语义检索
            documents: 文档列表，存储原始内容
            id_to_idx: 文档ID到索引的映射，用于快速定位
            bm25: BM25索引对象，用于关键词检索
            tokenized_corpus: 分词后的文档语料库，用于BM25索引构建
            reranker: Cross-Encoder重排序器实例
        """
        # 嵌入服务引用，用于文本向量化
        self.embedding_service = embedding_service
        # 向量维度（由嵌入服务决定）
        self.dimension = embedding_service.get_dimension()
        # 持久化目录路径
        self.persist_dir = persist_dir or os.path.join(os.path.dirname(__file__), "..", "data", "vector_store")
        
        # FAISS向量索引（用于语义检索）
        self.index: Optional[faiss.IndexFlatIP] = None
        # 文档列表（存储原始内容）
        self.documents: List[Document] = []
        # 文档ID到索引的映射（用于快速定位）
        self.id_to_idx: Dict[str, int] = {}
        
        # BM25索引对象（用于关键词检索）
        self.bm25: Optional[BM25Okapi] = None
        # 分词后的文档语料库（用于BM25索引构建）
        self.tokenized_corpus: List[List[str]] = []
        
        # V2: 重排序器（延迟加载）
        self.enable_rerank = enable_rerank
        self.rerank_model = rerank_model
        self.reranker = None
        
        # 初始化FAISS索引
        self._init_index()
        # 从磁盘加载已有数据（如有）
        self._load_from_disk()
    
    def _init_index(self):
        """初始化FAISS索引（内积相似度 + L2归一化）"""
        self.index = faiss.IndexFlatIP(self.dimension)
    
    def _build_bm25_index(self):
        """
        构建BM25索引
        
        作用：将所有文档分词后建立BM25索引，支持关键词检索
        """
        if not self.documents:
            return
        
        # 对每个文档进行中文分词
        self.tokenized_corpus = [
            jieba.lcut(doc.content) for doc in self.documents
        ]
        # 建立BM25索引
        self.bm25 = BM25Okapi(self.tokenized_corpus)
    
    def add_documents(self, documents: List[Document]) -> None:
        """
        批量添加文档到向量存储
        
        作用：将新文档同时添加到向量索引和BM25索引
        
        Args:
            documents: 要添加的文档列表
        
        Variables:
            texts: 文档内容列表，用于批量向量化
            embeddings: 向量化后的嵌入向量列表
            new_idx: 新文档的索引值，确保唯一且连续
            new_tokenized: 新文档的分词结果列表
        """
        if not documents:
            return
        
        # 1. 文本向量化（用于向量检索）
        texts = [doc.content for doc in documents]
        embeddings = self.embedding_service.embed(texts)
       
        
        # 2. 添加到向量索引
        for i, doc in enumerate(documents):
            doc.embedding = embeddings[i]
            self.id_to_idx[doc.id] = len(self.documents)
            self.documents.append(doc)
        
        embeddings_array = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings_array)
        self.index.add(embeddings_array)
        
        # 3. 增量更新BM25索引
        new_tokenized = [jieba.lcut(doc.content) for doc in documents]
        self.tokenized_corpus.extend(new_tokenized)
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        
        # 4. 持久化
        self._save_to_disk()
    
    def add_document(self, document: Document) -> None:
        """
        添加单个文档到向量存储
        
        Args:
            document: 要添加的文档
        """
        self.add_documents([document])
    
    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """
        向量语义检索
        
        作用：根据查询文本的语义，检索最相似的文档
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            搜索结果列表，按相似度降序排列
        """
        if self.index.ntotal == 0:
            return []
        
        # 1. 将查询文本向量化
        query_embedding = self.embedding_service.embed_single(query)
        query_array = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_array)
        
        # 2. 向量相似度搜索
        scores, indices = self.index.search(query_array, min(top_k, self.index.ntotal))
        
        # 3. 封装结果
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.documents):
                results.append(SearchResult(
                    document=self.documents[idx],
                    score=float(score)
                ))
        
        return results
    
    def search_bm25(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """
        BM25关键词检索
        
        作用：根据查询文本的关键词，检索最相关的文档
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            搜索结果列表，按BM25分数降序排列
        """
        if not self.bm25 or not self.documents:
            return []
        
        # 1. 对查询进行中文分词
        tokenized_query = jieba.lcut(query)
        
        # 2. 计算每个文档的BM25分数
        scores = self.bm25.get_scores(tokenized_query)
        
        # 3. 获取Top_K索引（按分数降序）
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # 4. 封装结果
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 只返回正分数结果
                # 归一化BM25分数到0-1范围
                normalized_score = float(scores[idx]) / 10.0 if scores[idx] > 0 else 0.0
                results.append(SearchResult(
                    document=self.documents[idx],
                    score=min(normalized_score, 1.0)  # 最多1.0
                ))
        
        return results
    
    def search_hybrid(
        self, 
        query: str, 
        top_k: int = 5,
        rrf_k: int = 60,
        vector_weight: float = 0.5,
        bm25_weight: float = 0.5,
        enable_rerank: bool = None,
        candidate_count: int = None
    ) -> List[SearchResult]:
        """
        混合检索（RRF融合）+ 可选重排序
        
        作用：结合向量检索和BM25检索的优点，使用RRF算法融合结果
        优势：兼顾语义匹配和关键词匹配，提高召回率和精确率
        
        RRF公式：score(doc) = Σ weight * (1 / (k + rank))
        
        Args:
            query: 用户查询
            top_k: 返回结果数
            rrf_k: RRF算法参数（经验值60），值越大各路结果越平均
            vector_weight: 向量检索权重
            bm25_weight: BM25权重
            enable_rerank: 是否启用Cross-Encoder重排序
                - None: 使用初始化时的enable_rerank设置
                - True: 启用重排序（需初始化时enable_rerank=True）
                - False: 仅使用RRF融合，不重排序
            candidate_count: 粗排候选数量（仅重排序时生效）
                - None: 自动设置为 top_k * 5
        
        Returns:
            搜索结果列表（重排序后或RRF融合结果）
        
        Variables:
            use_rerank: 最终是否使用重排序
            vector_results: 向量检索结果列表
            vector_scores: 文档ID到向量分数的映射
            vector_ranks: 文档ID到向量排名的映射
            bm25_results: BM25检索结果列表
            bm25_scores: 文档ID到BM25分数的映射
            bm25_ranks: 文档ID到BM25排名的映射
            all_doc_ids: 所有候选文档ID集合
            rrf_scores: 文档ID到RRF分数的映射
            sorted_doc_ids: 按RRF分数排序的文档ID列表
            candidates: 粗排候选结果列表
            rerank_results: 重排序结果列表
            search_results: 最终返回的SearchResult列表
        """
        # 确定是否使用重排序
        use_rerank = enable_rerank if enable_rerank is not None else self.enable_rerank
        
        # 确定候选数量
        if candidate_count is None:
            candidate_count = top_k * 5
        
        # 1. 向量检索（获取更多候选）
        retrieval_count = candidate_count if use_rerank else top_k * 3
        vector_results = self.search(query, top_k=retrieval_count)
        vector_scores = {r.document.id: r.score for r in vector_results}
        vector_ranks = {r.document.id: i+1 for i, r in enumerate(vector_results)}
        
        # 2. BM25检索（获取更多候选）
        bm25_results = self.search_bm25(query, top_k=retrieval_count)
        bm25_scores = {r.document.id: r.score for r in bm25_results}
        bm25_ranks = {r.document.id: i+1 for i, r in enumerate(bm25_results)}
        
        # 3. RRF融合
        all_doc_ids = set(vector_scores.keys()) | set(bm25_scores.keys())
        
        rrf_scores = {}
        for doc_id in all_doc_ids:
            score = 0.0
            
            # 向量检索的RRF分数
            if doc_id in vector_ranks:
                score += vector_weight * (1.0 / (rrf_k + vector_ranks[doc_id]))
            
            # BM25的RRF分数
            if doc_id in bm25_ranks:
                score += bm25_weight * (1.0 / (rrf_k + bm25_ranks[doc_id]))
            
            rrf_scores[doc_id] = score
        
        # 4. 排序
        sorted_doc_ids = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        # 5. 根据是否重排序返回结果
        if use_rerank:
            # 重排序模式：获取候选集，然后精排
            self._load_reranker()
            
            # 构建候选结果列表
            candidates = []
            for doc_id, score in sorted_doc_ids[:candidate_count]:
                for doc in self.documents:
                    if doc.id == doc_id:
                        candidates.append(SearchResult(document=doc, score=score))
                        break
            
            if not candidates:
                return []
            
            # Cross-Encoder重排序
            rerank_results = self.reranker.rerank(query, candidates, top_k=top_k)
            
            # 转换为SearchResult格式返回
            search_results = []
            for r in rerank_results:
                search_results.append(SearchResult(
                    document=r.document,
                    score=r.rerank_score  # 使用重排分数
                ))
            
            return search_results
        else:
            # 非重排序模式：直接返回RRF融合结果
            results = []
            for doc_id, score in sorted_doc_ids[:top_k]:
                for doc in self.documents:
                    if doc.id == doc_id:
                        results.append(SearchResult(document=doc, score=score))
                        break
            
            return results
    
    def _load_reranker(self):
        """
        延迟加载重排序器 - 首次使用时才加载，减少启动时间
        
        作用：加载Cross-Encoder模型用于重排序
        """
        if self.reranker is not None:
            return
        
        if not self.enable_rerank:
            raise RuntimeError("重排序功能未启用，请在初始化时设置 enable_rerank=True")
        
        try:
            from reranker.reranker import CrossEncoderReranker
            
            print(f"[VectorStore] 正在加载重排序模型: {self.rerank_model}")
            self.reranker = CrossEncoderReranker(model_name=self.rerank_model)
            print(f"[VectorStore] 重排序模型加载完成")
            
        except ImportError as e:
            raise ImportError(
                f"重排序模块导入失败: {e}\n"
                "请确保 reranker 模块存在"
            )
        except Exception as e:
            raise RuntimeError(f"重排序模型加载失败: {e}")
    
    def search_with_rerank(
        self,
        query: str,
        top_k: int = 5,
        candidate_count: int = 20
    ) -> List[SearchResult]:
        """
        混合检索 + Cross-Encoder重排序（V2核心方法）
        
        作用：先进行混合检索获取候选集，再用Cross-Encoder精排
        优势：兼顾召回率和精确率，企业级RAG标准方案
        
        流程：
            1. 混合检索获取 candidate_count 个候选
            2. Cross-Encoder对每个候选打分
            3. 按重排分数排序返回 top_k 个结果
        
        Args:
            query: 用户查询
            top_k: 最终返回结果数
            candidate_count: 粗排候选数量（建议top_k的3-5倍）
            
        Returns:
            重排序后的搜索结果列表
        
        Variables:
            candidates: 粗排候选结果列表
            rerank_results: 重排序结果列表
            search_results: 最终返回的SearchResult列表
        """
        # 确保重排序器已加载
        self._load_reranker()
        
        # 1. 混合检索获取候选集
        candidates = self.search_hybrid(query, top_k=candidate_count)
        
        if not candidates:
            return []
        
        # 2. Cross-Encoder重排序
        rerank_results = self.reranker.rerank(query, candidates, top_k=top_k)
        
        # 3. 转换为SearchResult格式返回
        search_results = []
        for r in rerank_results:
            search_results.append(SearchResult(
                document=r.document,
                score=r.rerank_score  # 使用重排分数
            ))
        
        return search_results
    
    def delete_by_id(self, doc_id: str) -> bool:
        """
        根据ID删除文档
        
        Args:
            doc_id: 文档ID
            
        Returns:
            是否删除成功
        """
        if doc_id not in self.id_to_idx:
            return False
        
        idx = self.id_to_idx[doc_id]
        del self.documents[idx]
        
        # 重建索引
        self.id_to_idx = {}
        self._init_index()
        
        for i, doc in enumerate(self.documents):
            self.id_to_idx[doc.id] = i
            if doc.embedding:
                emb = np.array([doc.embedding], dtype=np.float32)
                faiss.normalize_L2(emb)
                self.index.add(emb)
        
        # 重建BM25索引
        self._build_bm25_index()
        
        self._save_to_disk()
        return True
    
    def delete_by_metadata(self, key: str, value: Any) -> int:
        """
        根据元数据删除文档
        
        Args:
            key: 元数据键名
            value: 元数据值
            
        Returns:
            删除的文档数量
        """
        ids_to_delete = [
            doc.id for doc in self.documents
            if doc.metadata.get(key) == value
        ]
        
        for doc_id in ids_to_delete:
            self.delete_by_id(doc_id)
        
        return len(ids_to_delete)
    
    def get_document_by_id(self, doc_id: str) -> Optional[Document]:
        """
        根据ID获取文档
        
        Args:
            doc_id: 文档ID
            
        Returns:
            文档对象，不存在则返回None
        """
        if doc_id in self.id_to_idx:
            return self.documents[self.id_to_idx[doc_id]]
        return None
    
    def update_document(self, doc: Document) -> bool:
        """
        更新文档 - 主要用于更新元数据
        
        作用：
            - 更新文档的元数据（如tags、importance）
            - 保持原有的向量索引不变
            - 持久化更新后的数据
        
        Args:
            doc: 更新后的文档对象
            
        Returns:
            是否更新成功
        """
        if doc.id not in self.id_to_idx:
            return False
        
        idx = self.id_to_idx[doc.id]
        old_doc = self.documents[idx]
        
        # 更新文档内容（保留原向量）
        self.documents[idx] = Document(
            id=doc.id,
            content=doc.content if doc.content else old_doc.content,
            metadata=doc.metadata,
            embedding=old_doc.embedding  # 保留原向量
        )
        
        # 持久化
        self._save_to_disk()
        return True
    
    def _save_to_disk(self) -> None:
        """
        将索引和文档数据持久化到磁盘
        
        保存内容：
        - index.faiss: FAISS向量索引
        - documents.json: 文档内容和元数据
        """
        os.makedirs(self.persist_dir, exist_ok=True)
        
        # 保存FAISS索引
        index_path = os.path.join(self.persist_dir, "index.faiss")
        faiss.write_index(self.index, index_path)
        
        # 保存文档数据
        docs_path = os.path.join(self.persist_dir, "documents.json")
        docs_data = [
            {
                "id": doc.id,
                "content": doc.content,
                "metadata": doc.metadata,
                "embedding": doc.embedding
            }
            for doc in self.documents
        ]
        with open(docs_path, "w", encoding="utf-8") as f:
            json.dump(docs_data, f, ensure_ascii=False, indent=2)
    
    def _load_from_disk(self) -> None:
        """
        从磁盘加载索引和文档数据
        
        加载内容：
        - index.faiss: FAISS向量索引
        - documents.json: 文档内容和元数据
        """
        index_path = os.path.join(self.persist_dir, "index.faiss")
        docs_path = os.path.join(self.persist_dir, "documents.json")
        
        if os.path.exists(index_path) and os.path.exists(docs_path):
            # 加载FAISS索引
            self.index = faiss.read_index(index_path)
            
            # 加载文档数据
            with open(docs_path, "r", encoding="utf-8") as f:
                docs_data = json.load(f)
            
            self.documents = []
            self.id_to_idx = {}
            
            for i, doc_data in enumerate(docs_data):
                doc = Document(
                    id=doc_data["id"],
                    content=doc_data["content"],
                    metadata=doc_data["metadata"],
                    embedding=doc_data.get("embedding")
                )
                self.documents.append(doc)
                self.id_to_idx[doc.id] = i
            
            # 加载后重建BM25索引
            self._build_bm25_index()
    
    def clear(self) -> None:
        """
        清空所有文档和索引
        
        作用：重置向量库，清除所有存储的数据
        """
        self._init_index()
        self.documents = []
        self.id_to_idx = {}
        self.bm25 = None
        self.tokenized_corpus = []
        self._save_to_disk()
    
    def __len__(self) -> int:
        """返回文档数量"""
        return len(self.documents)
