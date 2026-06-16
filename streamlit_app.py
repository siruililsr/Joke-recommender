"""
================================================================================
 基于协同过滤的笑话推荐系统 —— Streamlit Web 应用
 Item-Item Collaborative Filtering (余弦相似度)
================================================================================

启动方式:
    streamlit run streamlit_app.py

依赖:
    pip install streamlit pandas numpy scikit-learn openpyxl
================================================================================
"""

import streamlit as st
import random
import pandas as pd
import numpy as np

# ==================== 导入推荐引擎 ====================
from recommender import (
    init_engine,
    recommend_jokes,
    get_jokes_df,
    get_similarity_matrix,
)

# ==================== 页面配置 ====================
st.set_page_config(
    page_title="笑话推荐系统 - Item-Item CF",
    page_icon="😂",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== 推荐引擎初始化 (缓存) ====================

@st.cache_resource(show_spinner="正在加载数据并计算相似度矩阵...")
def load_engine():
    """缓存相似度矩阵 —— 只计算一次, 所有会话复用"""
    init_engine()
    return True


# ==================== 会话状态初始化 ====================

def init_session_state():
    """初始化所有需要的 session_state 变量"""
    defaults = {
        # 第一阶段: 随机笑话 + 评分
        "selected_jokes":  None,        # [(joke_id, joke_text), ...]
        "user_ratings":    {},          # {joke_id: rating}

        # 第二阶段: 推荐结果
        "recommendations": None,        # [(joke_id, predicted_score), ...]
        "step2_done":      False,       # 是否已完成推荐

        # 第三阶段: 用户对推荐结果的反馈评分
        "rec_ratings":     {},          # {joke_id: rating}  对推荐笑话的评分
        "satisfaction_pct": None,       # float  归一化满意度 0~100%
        "step3_done":      False,       # 是否已完成满意度评估
    }
    for key, default in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default


init_session_state()

# ==================== 工具函数 ====================

def get_valid_joke_ids():
    """获取有评分数据的笑话 ID (已在相似度矩阵中的)"""
    sim_mat = get_similarity_matrix()
    return sorted(sim_mat.columns.tolist())


def random_pick_jokes(n: int = 3) -> list:
    """从有评分数据的笑话中随机选 n 个 → [(joke_id, joke_text), ...]"""
    jokes_df = get_jokes_df()
    valid_ids = get_valid_joke_ids()
    picked_ids = random.sample(valid_ids, min(n, len(valid_ids)))
    result = []
    for jid in picked_ids:
        row = jokes_df[jokes_df["joke_id"] == jid]
        if len(row) > 0:
            result.append((jid, row["joke_text"].values[0]))
    return result


def reset_app():
    """重置全部状态, 回到初始界面"""
    st.session_state.selected_jokes = None
    st.session_state.user_ratings = {}
    st.session_state.recommendations = None
    st.session_state.step2_done = False
    st.session_state.rec_ratings = {}
    st.session_state.satisfaction_pct = None
    st.session_state.step3_done = False


def normalize_rating(r: float) -> float:
    """
    将评分从 [-10, +10] 归一化到 [0, 100]

    公式: (r + 10) / 20 * 100
    示例:
      -10 →   0%  (极度讨厌)
        0 →  50%  (中性)
      +10 → 100%  (极度喜欢)
    """
    return (r + 10.0) / 20.0 * 100.0


# ==================== 侧边栏 ====================

def render_sidebar():
    """渲染侧边栏 —— 应用信息 + 使用说明 + 当前进度"""

    with st.sidebar:
        # ---- 应用标题 ----
        st.title("😂 笑话推荐")
        st.caption("Item-Item 协同过滤 · 余弦相似度")
        st.divider()

        # ---- 数据集信息 ----
        st.subheader("📦 数据集")
        valid_count = len(get_valid_joke_ids())
        st.markdown(f"""
        | 项目 | 数值 |
        |------|------|
        | 用户数 | **7,698** |
        | 笑话数 | **{valid_count}** |
        | 评分数 | **106,488** |
        | 评分范围 | -42 ~ +28 |
        """)

        st.divider()

        # ---- 算法说明 ----
        st.subheader("🧠 算法原理")
        st.markdown("""
        **Item-Item 协同过滤**

        1. 构建 joke-user 评分矩阵
        2. 计算 joke-joke 余弦相似度
        3. 用户评分后，加权相似度向量求和
        4. 生成 Top-5 个性化推荐
        """)

        st.divider()

        # ---- 当前进度 ----
        st.subheader("📍 当前进度")

        # Step 1 状态
        if st.session_state.selected_jokes is not None:
            st.success("① 笑话已抽取")
        else:
            st.info("① 等待抽取笑话")

        # Step 2 状态
        if st.session_state.step2_done:
            st.success("② 推荐已完成")
        elif st.session_state.selected_jokes is not None:
            st.info("② 请评分并生成推荐")
        else:
            st.caption("② 等待完成推荐")

        # Step 3 状态
        if st.session_state.step3_done:
            st.success("③ 满意度已计算")
        elif st.session_state.step2_done:
            st.info("③ 请对推荐结果评分")
        else:
            st.caption("③ 等待满意度评估")

        st.divider()

        # ---- 重置按钮 ----
        if st.button("🔄 重新开始", width="stretch", type="secondary"):
            reset_app()
            st.rerun()

        st.caption("---")
        st.caption("📘 课程实验项目 | 2026")


# ==================== 主界面渲染 ====================

# 先加载引擎 (cache_resource 保证只执行一次)
load_engine()

# 渲染侧边栏
render_sidebar()

# ==================== 页面标题 ====================

st.title("😂 基于协同过滤的笑话推荐系统")
st.markdown(
    "**算法**: Item-Item 协同过滤 · 余弦相似度 &nbsp;&nbsp;|&nbsp;&nbsp;"
    "**数据**: 7,698 用户 × 136 笑话 &nbsp;&nbsp;|&nbsp;&nbsp;"
    "**流程**: 看笑话 → 评分 → 得推荐 → 反馈评分 → 满意度"
)
st.divider()

# ==================== 第一阶段: 随机笑话 + 用户评分 ====================

st.header("📋 第一步：为 3 个随机笑话评分")

# --- 抽取按钮 ---
col_btns = st.columns([1, 5])
with col_btns[0]:
    if st.button("🎲 换一批", type="primary", width="stretch"):
        st.session_state.selected_jokes = random_pick_jokes(3)
        st.session_state.user_ratings = {}
        st.session_state.recommendations = None
        st.session_state.step2_done = False
        st.session_state.rec_ratings = {}
        st.session_state.satisfaction_pct = None
        st.session_state.step3_done = False
        st.rerun()

# 首次自动抽取
if st.session_state.selected_jokes is None:
    st.session_state.selected_jokes = random_pick_jokes(3)
    st.rerun()

# --- 评分区域 ---
st.caption("拖动滑块为每个笑话打分:  `-10` (非常讨厌) ↔ `0` (中性) ↔ `+10` (非常喜欢)")

jokes_data = st.session_state.selected_jokes
cols = st.columns(3)

for i, (jid, text) in enumerate(jokes_data):
    with cols[i]:
        with st.container(border=True):
            st.markdown(f"### 笑话 {i + 1}")
            st.caption(f"Joke ID: `{jid}`")

            # 笑话文本
            if len(text) > 280:
                st.markdown(f"> *{text[:280]}...*")
                with st.expander("📖 展开阅读全文"):
                    st.write(text)
            else:
                st.markdown(f"> *{text}*")

            st.divider()

            # 评分滑块
            rating = st.slider(
                "您的评分",
                min_value=-10.0,
                max_value=10.0,
                value=st.session_state.user_ratings.get(jid, 0.0),
                step=0.5,
                key=f"input_{jid}",
                help="-10=讨厌 | 0=无感 | +10=喜欢",
            )
            st.session_state.user_ratings[jid] = rating

# ==================== 第二阶段: 生成推荐 ====================

st.divider()
st.header("🚀 第二步：生成个性化推荐")

# 状态判断
all_rated = all(jid in st.session_state.user_ratings for jid, _ in jokes_data)

col_btn, col_msg = st.columns([1, 4])
with col_btn:
    recommend_clicked = st.button(
        "🎯 开始推荐",
        type="primary",
        disabled=not all_rated,
        width="stretch",
    )

with col_msg:
    if st.session_state.step2_done:
        st.success("✅ 推荐已完成！请向下滚动查看结果")
    elif not all_rated:
        st.warning("⚠️ 请先为上方 3 个笑话评分（拖动滑块即可）")
    else:
        st.info("👆 已完成评分，点击「开始推荐」获取个性化推荐")

# 执行推荐
if recommend_clicked and all_rated:
    with st.spinner("🧠 正在基于 Item-Item 协同过滤计算推荐..."):
        sim_mat = get_similarity_matrix()
        user_r = dict(st.session_state.user_ratings)
        recs = recommend_jokes(user_r, sim_mat, top_k=5)

        st.session_state.recommendations = recs
        st.session_state.step2_done = True
    st.rerun()

# ==================== 推荐结果展示 ====================

if st.session_state.step2_done and st.session_state.recommendations is not None:
    st.divider()
    st.header("🎉 个性化推荐结果")

    recs = st.session_state.recommendations
    jokes_df = get_jokes_df()

    st.subheader("🎁 为您推荐 5 个笑话")
    st.caption("按预测喜爱程度从高到低排列，得分越高 = 您越可能喜欢")

    # 5 列推荐卡片
    rec_cols = st.columns(len(recs))
    medals = ["🥇", "🥈", "🥉", "④", "⑤"]

    for idx, (jid, score) in enumerate(recs):
        with rec_cols[idx]:
            with st.container(border=True):
                st.markdown(f"### {medals[idx]}  #{idx + 1}")
                st.metric(label="预测得分", value=f"{score:+.2f}")

                row = jokes_df[jokes_df["joke_id"] == jid]
                if len(row) > 0:
                    text = row["joke_text"].values[0]
                    if len(text) > 200:
                        st.markdown(f"> {text[:200]}...")
                        with st.expander("📖 展开全文"):
                            st.write(text)
                    else:
                        st.markdown(f"> {text}")
                else:
                    st.warning(f"未找到 Joke #{jid}")

                st.caption(f"Joke ID: `{jid}`")

    # --- 推荐计算细节 (折叠) ---
    with st.expander("🔍 推荐计算细节"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**您的评分**")
            st.json({f"joke_{jid}": round(r, 1) for jid, r in st.session_state.user_ratings.items()})
        with c2:
            st.markdown("**推荐得分明细**")
            detail = pd.DataFrame(
                [(i + 1, jid, f"{score:+.4f}") for i, (jid, score) in enumerate(recs)],
                columns=["排名", "Joke ID", "预测得分"],
            )
            st.dataframe(detail, width="stretch", hide_index=True)

    st.divider()

    # ==================== 第三阶段: 对推荐结果评分 → 满意度 ====================

    st.header("⭐ 第三步：为推荐结果评分（反馈满意度）")
    st.caption("请阅读 5 个推荐笑话，给出您的真实评分。评分将归一化到 **0~100%** 计算满意度")

    rec_cols2 = st.columns(len(recs))

    for idx, (jid, score) in enumerate(recs):
        with rec_cols2[idx]:
            with st.container(border=True):
                st.markdown(f"**#{idx + 1}**  Joke `{jid}`")
                rec_rating = st.slider(
                    "反馈评分",
                    min_value=-10.0,
                    max_value=10.0,
                    value=st.session_state.rec_ratings.get(jid, 0.0),
                    step=0.5,
                    key=f"rec_{jid}",
                    help="-10=非常失望 | 0=一般 | +10=非常满意",
                )
                st.session_state.rec_ratings[jid] = rec_rating

    # 满意度提交按钮
    all_rec_rated = len(st.session_state.rec_ratings) >= len(recs)

    col_submit, col_hint = st.columns([1, 4])
    with col_submit:
        if st.button(
            "📊 提交满意度",
            type="primary",
            disabled=not all_rec_rated,
            width="stretch",
        ):
            # 收集反馈评分 → 归一化 → 计算满意度
            ratings_list = [st.session_state.rec_ratings[jid] for jid, _ in recs]

            # 每条评分归一化到 0~100%
            normalized = [normalize_rating(r) for r in ratings_list]

            # 总体满意度 = 5 条归一化评分的平均值
            st.session_state.satisfaction_pct = round(float(np.mean(normalized)), 1)
            st.session_state.step3_done = True
            st.rerun()

    with col_hint:
        if st.session_state.step3_done:
            st.success("✅ 满意度已计算！结果见下方")
        elif not all_rec_rated:
            st.warning("⚠️ 请为 5 个推荐笑话分别评分，再提交满意度")
        else:
            st.info("👆 已完成反馈评分，点击「提交满意度」查看结果")

    # ==================== 满意度结果展示 ====================

    if st.session_state.step3_done and st.session_state.satisfaction_pct is not None:
        st.divider()
        st.header("📊 推荐满意度评估")

        pct = st.session_state.satisfaction_pct

        # 满意度仪表盘
        m1, m2, m3 = st.columns([1, 2, 1])
        with m2:
            # 大号进度条
            st.metric(
                label="综合满意度",
                value=f"{pct:.1f} %",
                delta=None,
            )
            st.progress(pct / 100.0, text=f"{pct:.1f}%")

            # 等级判定
            if pct >= 75:
                st.success("😊 满意度等级: **优秀** — 推荐质量很高！")
            elif pct >= 50:
                st.info("😐 满意度等级: **良好** — 推荐基本符合预期")
            elif pct >= 25:
                st.warning("🙁 满意度等级: **一般** — 推荐有待改进")
            else:
                st.error("😞 满意度等级: **较差** — 推荐不太匹配您的口味")

        st.divider()

        # 逐条明细
        st.subheader("📋 逐条反馈明细")
        detail_cols = st.columns(len(recs))

        for idx, (jid, score) in enumerate(recs):
            raw = st.session_state.rec_ratings[jid]
            norm = normalize_rating(raw)
            with detail_cols[idx]:
                with st.container(border=True):
                    st.markdown(f"**#{idx + 1}** Joke `{jid}`")
                    st.metric("原始评分", f"{raw:+.1f}")
                    st.metric("归一化", f"{norm:.0f}%")

        # 技术细节
        with st.expander("🔍 满意度计算公式"):
            st.markdown("""
            **归一化公式** (每条推荐):
            $$
            \\text{满意度}_i = \\frac{\\text{评分}_i + 10}{20} \\times 100\\%
            $$

            **综合满意度** (5 条平均):
            $$
            \\text{综合满意度} = \\frac{1}{5} \\sum_{i=1}^{5} \\text{满意度}_i
            $$

            **评分映射表**:
            | 原始评分 | 归一化 |
            |----------|--------|
            | -10 | 0% |
            | -5 | 25% |
            | 0 | 50% |
            | +5 | 75% |
            | +10 | 100% |
            """)
