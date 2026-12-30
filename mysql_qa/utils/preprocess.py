# 该脚本用于: BM25 检索前的文本预处理 (jieba 分词 + 转小写).
# 关键点: 建索引(FAQ 问题) 和 查询(query) 必须使用同一套预处理, 否则词项对不上.

import re

import jieba

from base.logger import logger

# 计算"核心词覆盖率"时过滤的常见虚词/疑问词, 避免只靠"的/是/什么"这类词误判命中
_STOPWORDS = {
    "的", "是", "了", "吗", "呢", "啊", "吧", "呀", "和", "与", "及", "或",
    "在", "有", "就", "都", "也", "还", "要", "我", "你", "他", "她", "它",
    "这", "那", "个", "请问", "一下", "什么", "怎么", "如何", "为什么",
    "哪些", "哪个", "多少", "是否", "可以", "能", "需要", "时候", "用", "时",
}
# 纯标点/符号 token
_PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)


def preprocess_text(text: str) -> list[str]:
    """
    把文本转成 BM25 使用的 token 列表.
    :param text: 原始文本
    :return: 分词结果列表; 非法输入或分词失败返回空列表
    """
    if not isinstance(text, str):
        logger.error(f"文本预处理失败: 输入不是字符串, type={type(text)}")
        return []
    try:
        # 先转小写 -> 英文大小写归一; jieba.lcut -> 精确模式切词.
        tokens = jieba.lcut(text.lower())
        # 过滤空白 token (如换行、空格)
        return [token.strip() for token in tokens if token.strip()]
    except Exception as e:
        logger.error(f"文本预处理失败: {e}")
        return []


def content_tokens(text: str) -> list[str]:
    """提取带实际语义的 token (去停用词和纯标点), 仅用于计算核心词覆盖率."""
    if not isinstance(text, str):
        return []
    try:
        tokens = jieba.lcut(text.lower())
    except Exception as e:
        logger.error(f"核心词提取失败: {e}")
        return []
    return [
        token.strip()
        for token in tokens
        if token.strip() and token.strip() not in _STOPWORDS and not _PUNCT_RE.match(token.strip())
    ]


if __name__ == "__main__":
    print(preprocess_text("Python好学吗？"))
    print(content_tokens("AI学科的课程大纲是什么？"))
