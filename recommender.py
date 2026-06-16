"""
================================================================================
 基于协同过滤的笑话推荐系统 —— 核心推荐引擎
 Item-Item Collaborative Filtering (余弦相似度)
================================================================================

算法流程:
  1. 读取 processed_ratings.csv → 长表数据
  2. pivot 成 joke-user 矩阵 (行=joke_id, 列=user_id, 值=rating)
  3. 缺失值填 0
  4. 用 cosine_similarity 计算 joke-joke 相似度矩阵
  5. recommend_jokes(): 加权相似度向量求和 → Top-K 推荐

可独立运行测试:  python recommender.py
也可被 streamlit_app.py 导入使用
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

# ==================== 路径配置 ====================
BASE_DIR = Path(__file__).resolve().parent
RATINGS_PATH = BASE_DIR / "processed_ratings.csv"
JOKES_PATH   = BASE_DIR / "Dataset4JokeSet.xlsx"


# ==================== 1. 数据加载 ====================

def load_ratings(path: str = None) -> pd.DataFrame:
    """
    读取评分 CSV 文件

    输入: processed_ratings.csv
    输出: DataFrame, 列 = [user_id, joke_id, rating]
    示例:
         user_id  joke_id  rating
      0        6        7   -4.45
      1       39        7  -10.00
    """
    if path is None:
        path = RATINGS_PATH
    return pd.read_csv(path)


def load_jokes(path: str = None) -> pd.DataFrame:
    """
    读取笑话 Excel 文件

    Dataset4JokeSet.xlsx 格式: 单列, 每行一条笑话文本
    joke_id = 行号 + 1 (即 joke_id 范围 1~158)

    输出: DataFrame, 列 = [joke_id, joke_text]
    """
    if path is None:
        path = JOKES_PATH
    raw = pd.read_excel(path, header=None)
    jokes_list = raw[0].tolist()
    return pd.DataFrame({
        "joke_id":   range(1, len(jokes_list) + 1),
        "joke_text": jokes_list,
    })


# ==================== 2. 构建 joke-user 评分矩阵 ====================

def build_joke_user_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """
    将长表评分数据 pivot 成 joke-user 矩阵

    原始格式 (长表):
        user_id | joke_id | rating
           6    |    7    | -4.45
          39    |    7    | -10.0
          ...

    转换后 (joke-user 矩阵):
                 user_6  user_39  user_88  ...
        joke_7    -4.45   -10.0    -5.76  ...
        joke_8     2.10     NaN     3.50  ...
        ...

    行 = joke_id (136 个有评分的笑话)
    列 = user_id  (7698 位用户)
    值 = rating   (NaN 表示该用户未评价该笑话)

    最后 fillna(0): 未评分视为 0 (中性态度)
    """
    matrix = ratings.pivot_table(
        index="joke_id",      # 每行一个笑话
        columns="user_id",    # 每列一个用户
        values="rating",      # 值为评分
    )
    # 缺失值填 0 —— 用户未评价 = 中性态度
    matrix = matrix.fillna(0)
    return matrix


# ==================== 3. 计算 Item-Item 余弦相似度矩阵 ====================

def compute_similarity(joke_user_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    计算 joke-joke 余弦相似度矩阵

    输入: joke-user 矩阵 (行=joke, 列=user, 值=rating)
          每一行 = 一个笑话在所有用户上的评分向量

    步骤:
      1. 用 sklearn.metrics.pairwise.cosine_similarity 直接计算
      2. 包装成 DataFrame, 行列均为 joke_id, 方便按 ID 索引

    输出: DataFrame (136 × 136)
          index = joke_id, columns = joke_id, 值 = 余弦相似度 [-1, 1]
    """
    # cosine_similarity(X) 计算 X 中每两行之间的余弦相似度
    # joke_user_matrix 每行是一个笑话, 所以结果是 joke-joke 相似度
    sim_array = cosine_similarity(joke_user_matrix)

    joke_ids = joke_user_matrix.index.tolist()
    sim_df = pd.DataFrame(sim_array, index=joke_ids, columns=joke_ids)

    return sim_df


# ==================== 4. 推荐函数 (核心) ====================

def recommend_jokes(
    user_ratings: dict,                # {joke_id: rating}  用户对 3 个笑话的评分
    similarity_matrix: pd.DataFrame,   # joke-joke 余弦相似度矩阵
    top_k: int = 5,
) -> list:
    """
    基于 Item-Item 协同过滤生成个性化推荐

    ===== 算法步骤 =====

    第 1 步: 对每个已评分笑话, 取出它的相似度向量
            rated_joke_id = 7, rating = +8.5
            → sim_vector = similarity_matrix.loc[7, :]
            → 这是一个 Series, 表示 joke_7 与所有其他笑话的相似度

    第 2 步: 按评分加权 (乘以 rating)
            weighted_vector = sim_vector × rating
            → rating 越大 (越喜欢), 该笑话的相似笑话得分越高
            → rating 越小 (越不喜欢), 该笑话的相似笑话得分越低 (甚至为负)

    第 3 步: 将所有已评分笑话的加权向量求和
            total_scores = Σ weighted_vector_i
            → 综合所有用户偏好, 形成一个 "总分向量"
            → 每个候选笑话得到一个聚合得分

    第 4 步: 排除用户已经评过的笑话 (避免推荐已看过的)
            total_scores[已评分列表] = -inf

    第 5 步: 排序取 Top-K
            → 按得分从高到低排列
            → 返回前 top_k 个 (joke_id, score)

    ===== 参数 =====
    user_ratings:       dict,  {joke_id: rating}
    similarity_matrix:  DataFrame, joke-joke 余弦相似度
    top_k:              int, 推荐数量

    ===== 返回值 =====
    [(joke_id, predicted_score), ...]  按预测分降序, 长度 = top_k

    ===== 示例 =====
    >>> user_ratings = {7: 8.5, 15: -5.0, 23: 3.2}
    >>> recs = recommend_jokes(user_ratings, sim_matrix, top_k=5)
    >>> for jid, score in recs:
    ...     print(f"joke_id={jid}, score={score:.2f}")
    """
    # ---- 第 1+2+3 步: 加权相似度向量求和 ----
    # 初始化全零得分向量 (索引 = 所有 joke_id)
    all_joke_ids = similarity_matrix.columns
    total_scores = pd.Series(0.0, index=all_joke_ids)

    for rated_id, rating in user_ratings.items():
        # 安全检查: 确保 rated_id 在相似度矩阵中
        if rated_id not in similarity_matrix.index:
            continue

        # 取出该笑话与所有笑话的相似度向量
        sim_vector = similarity_matrix.loc[rated_id]

        # 按评分加权后累加到 total_scores
        # rating > 0 → 相似笑话得分增加 (用户喜欢 → 推荐类似的)
        # rating < 0 → 相似笑话得分减少 (用户讨厌 → 避开类似的)
        total_scores = total_scores + sim_vector * rating

    # ---- 第 4 步: 排除已评分笑话 ----
    rated_ids = list(user_ratings.keys())
    total_scores[rated_ids] = -np.inf

    # ---- 第 5 步: 排序取 Top-K ----
    top_candidates = total_scores.sort_values(ascending=False).head(top_k)

    # 转为 [(joke_id, score), ...] 列表返回
    result = [(jid, round(score, 4)) for jid, score in top_candidates.items()]

    return result


# ==================== 5. 满意度计算 ====================

def calculate_satisfaction(recommendations: list) -> dict:
    """
    基于推荐结果的预测评分, 计算满意度指标

    输入: [(joke_id, predicted_score), ...]
    输出:
        {
            "avg_predicted_score": 平均预测分,
            "max_score":          最高预测分,
            "min_score":          最低预测分,
            "satisfaction_level": "高" / "中" / "低",
        }
    """
    if not recommendations:
        return {
            "avg_predicted_score": 0,
            "max_score": 0,
            "min_score": 0,
            "satisfaction_level": "无数据",
        }

    scores = [s for _, s in recommendations if s > -np.inf]

    if not scores:
        return {
            "avg_predicted_score": 0,
            "max_score": 0,
            "min_score": 0,
            "satisfaction_level": "无有效推荐",
        }

    avg_s = np.mean(scores)
    max_s = np.max(scores)
    min_s = np.min(scores)

    # 直接加权求和的分值范围较小 (0~30 典型), 以 2.0 为高满意度阈值
    if avg_s > 2.0:
        level = "高"
    elif avg_s > 0:
        level = "中"
    else:
        level = "低"

    return {
        "avg_predicted_score": round(avg_s, 2),
        "max_score":           round(max_s, 2),
        "min_score":           round(min_s, 2),
        "satisfaction_level":  level,
    }


# ==================== 6. 模块缓存 (Streamlit 跨会话复用) ====================

_jokes_df          = None   # 笑话 DataFrame
_joke_user_matrix  = None   # joke-user 评分矩阵
_similarity_matrix = None   # joke-joke 余弦相似度矩阵


def init_engine():
    """
    一键初始化推荐引擎:
      加载数据 → 构建矩阵 → 计算相似度
    所有结果缓存在模块全局变量中, 仅首次调用时计算
    """
    global _jokes_df, _joke_user_matrix, _similarity_matrix

    if _similarity_matrix is not None:
        return  # 已经初始化过

    print("[推荐引擎] 1/3 加载评分数据...")
    ratings_df = load_ratings()

    print("[推荐引擎] 2/3 加载笑话文本...")
    _jokes_df = load_jokes()

    print("[推荐引擎] 3/3 构建 joke-user 矩阵 + 计算余弦相似度...")
    _joke_user_matrix = build_joke_user_matrix(ratings_df)
    _similarity_matrix = compute_similarity(_joke_user_matrix)

    print(f"[推荐引擎] 初始化完成! "
          f"笑话数={_joke_user_matrix.shape[0]}, "
          f"用户数={_joke_user_matrix.shape[1]}")


def get_jokes_df() -> pd.DataFrame:
    """获取已加载的笑话 DataFrame"""
    if _jokes_df is None:
        init_engine()
    return _jokes_df


def get_similarity_matrix() -> pd.DataFrame:
    """获取已计算的 joke-joke 余弦相似度矩阵"""
    if _similarity_matrix is None:
        init_engine()
    return _similarity_matrix


def get_joke_user_matrix() -> pd.DataFrame:
    """获取 joke-user 评分矩阵"""
    if _joke_user_matrix is None:
        init_engine()
    return _joke_user_matrix


# ---- 兼容旧接口: get_recommendations 作为 recommend_jokes 的别名 ----
def get_recommendations(user_ratings, similarity_matrix, top_k=5):
    """recommend_jokes 的别名, 保持与 streamlit_app.py 的兼容"""
    return recommend_jokes(user_ratings, similarity_matrix, top_k)


# ==================== 7. 独立测试入口 ====================

if __name__ == "__main__":
    # ----- 初始化引擎 -----
    init_engine()

    # ----- 模拟用户评分 -----
    # 用户对 3 个笑话打分, 范围大致 -10 ~ +10
    test_ratings = {
        7:  8.5,   # 很喜欢 joke_7
        15: -5.0,  # 不喜欢 joke_15
        23:  3.2,  # 一般喜欢 joke_23
    }

    # ----- 获取推荐 -----
    sim_mat = get_similarity_matrix()
    recs = recommend_jokes(test_ratings, sim_mat, top_k=5)

    jokes = get_jokes_df()

    # ----- 打印结果 -----
    print("\n" + "=" * 70)
    print("【用户已评分的 3 个笑话】")
    for jid, r in test_ratings.items():
        row = jokes[jokes["joke_id"] == jid]
        text = row["joke_text"].values[0] if len(row) > 0 else "(未找到)"
        print(f"  joke_id={jid:>3} | 评分={r:+.1f} | {text[:80]}...")

    print("\n【Top-5 推荐结果】")
    for rank, (jid, score) in enumerate(recs, 1):
        row = jokes[jokes["joke_id"] == jid]
        text = row["joke_text"].values[0] if len(row) > 0 else "(未找到)"
        print(f"  #{rank}  joke_id={jid:>3} | 预测分={score:+.2f} | {text[:80]}...")

    # ----- 满意度 -----
    sat = calculate_satisfaction(recs)
    print(f"\n【满意度】 平均={sat['avg_predicted_score']:+.2f}, "
          f"最高={sat['max_score']:+.2f}, "
          f"最低={sat['min_score']:+.2f}, "
          f"等级={sat['satisfaction_level']}")
    print("=" * 70)
