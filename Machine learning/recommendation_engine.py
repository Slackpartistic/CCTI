"""
CTI Recommendation Engine (White-box Algorithm)
==============================================
Description:
    基于 TF-IDF 和余弦相似度 (Cosine Similarity) 的威胁情报推荐算法。
    它将企业画像与 CTI 实体映射到高维向量空间，通过计算空间距离和严重程度权重，
    输出个性化的威胁预警排名。

Dependencies:
    pip install scikit-learn numpy
"""

import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =============================================================================
# 配置区
# =============================================================================
CTI_DATA_FILE = "cti_ner_results_v2.json"

# 1. 定义我们的目标：企业画像 (Organization Profile)
# 假设这是一家位于南澳的金融机构
ORG_PROFILE = {
    "name": "Adelaide Financial Services",
    "industries": ["finance", "banking", "financial"],
    "technologies": [
        "Windows", "Active Directory", "Microsoft Office", 
        "Java", "MySQL", "Adobe Acrobat Reader", "Oracle"
    ]
}

# 2. 严重程度加权乘数 (Severity Multiplier)
SEVERITY_WEIGHTS = {
    "critical": 1.5,
    "high":     1.2,
    "medium":   1.0,
    "low":      0.8,
    "unknown":  0.5
}

# =============================================================================
# 核心算法：数据预处理
# =============================================================================

def build_profile_document(profile):
    """将企业画像转换为特征文档 (字符串)"""
    # 行业标签（重复几次以提高行业匹配的初始权重）
    industry_text = " ".join(profile["industries"]) * 2 
    tech_text = " ".join(profile["technologies"])
    return f"{industry_text} {tech_text}".lower()


def build_cti_document(entities):
    """将 CTI 的 JSON 实体转换为特征文档 (字符串)"""
    # 提取我们关心的维度进行比对
    techs = " ".join(entities.get("technologies", []))
    inds = " ".join(entities.get("industries", []))
    attacks = " ".join(entities.get("attack_techniques", []))
    
    # 组合成一段纯文本，供 TF-IDF 提取特征
    return f"{techs} {inds} {attacks}".lower()

# =============================================================================
# 主引擎
# =============================================================================

def run_recommendation_engine():
    print(f"\n{'='*60}")
    print(f" 🛡️ CTI 智能推荐引擎启动 (基于 VSM & TF-IDF)")
    print(f" 🎯 目标保护企业: {ORG_PROFILE['name']}")
    print(f"{'='*60}\n")

    # 1. 加载数据
    try:
        with open(CTI_DATA_FILE, "r", encoding="utf-8") as f:
            cti_events = json.load(f)
    except FileNotFoundError:
        print(f"❌ 找不到文件 {CTI_DATA_FILE}，请先运行第一层流水线。")
        return

    # 2. 构建语料库 (Corpus)
    # corpus 的第一个元素是“企业画像”，后面的元素是所有的“威胁情报”
    org_doc = build_profile_document(ORG_PROFILE)
    corpus = [org_doc]
    
    for event in cti_events:
        corpus.append(build_cti_document(event.get("entities", {})))

    # 3. TF-IDF 向量化 (将文本变成高维空间矩阵)
    print("🧠 正在进行 TF-IDF 矩阵计算与高维空间映射...")
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(corpus)

    # 4. 计算余弦相似度 (Cosine Similarity)
    # 计算第0个元素（企业画像）与后面所有元素（情报）的相似度
    org_vector = tfidf_matrix[0:1]
    cti_vectors = tfidf_matrix[1:]
    similarities = cosine_similarity(org_vector, cti_vectors).flatten()

    # 5. 打分与排序
    recommendations = []
    for i, event in enumerate(cti_events):
        base_sim = similarities[i]
        
        # 提取严重程度
        severity = event.get("entities", {}).get("severity", "unknown").lower()
        multiplier = SEVERITY_WEIGHTS.get(severity, 0.5)
        
        # 核心数学公式：最终风险得分 = 相似度 * 严重程度权重
        # 乘以 100 变成百分制，更直观
        final_score = base_sim * multiplier * 100 
        
        # 只保留有一定相关性的情报 (比如得分大于 1.0 的)
        if final_score > 1.0:
            recommendations.append({
                "score": final_score,
                "base_sim": base_sim,
                "multiplier": multiplier,
                "severity": severity,
                "event_id": event.get("event_id"),
                "title": event.get("title"),
                "summary": event.get("entities", {}).get("summary", "")
            })

    # 按得分从高到低排序
    recommendations = sorted(recommendations, key=lambda x: x["score"], reverse=True)

    # 6. 输出精准推荐报告
    print(f"\n📊 推荐计算完成！在 {len(cti_events)} 条情报中，为您精选出以下高相关威胁：\n")
    
    for idx, rec in enumerate(recommendations[:10]): # 只看前 10 名
        score = rec['score']
        # 颜色和格式打印
        if score > 20:
            level = "🚨 [高危预警]"
        elif score > 10:
            level = "⚠️ [中度相关]"
        else:
            level = "ℹ️ [潜在关注]"
            
        print(f"{level} 得分: {score:.2f} (相似度:{rec['base_sim']:.3f} x 权重:{rec['multiplier']})")
        print(f"   ➤ 事件 ID: {rec['event_id']}")
        print(f"   ➤ 标  题: {rec['title']}")
        print(f"   ➤ 摘  要: {rec['summary']}")
        print("-" * 60)

if __name__ == "__main__":
    run_recommendation_engine()