#!/usr/bin/env python
# coding: utf-8

# In[4]:


import streamlit as st
import joblib
import pandas as pd

# 页面配置
st.set_page_config(
    page_title="职业人群铬重金属暴露风险快速预测系统",
    page_icon="💛",
    layout="wide"
)

# 全局美化：页面加宽 + 字体放大 + 整体居中
st.markdown("""
<style>
    .block-container {
        max-width: 1000px;
        margin: 0 auto;
        padding: 2rem 3rem;
    }
    html, body, .stMarkdown p, .stSelectbox label, .stNumberInput label {
        font-size: 18px !important;
    }
    h1 {
        font-size: 30px !important;
        text-align: center !important;
    }
    h2, h3 {
        font-size: 24px !important;
        text-align: center !important;
    }
    div.stButton > button {
        width: 360px;
        height: 60px;
        font-size: 20px;
        border-radius: 12px;
        margin: 0 auto;
    }
</style>
""", unsafe_allow_html=True)

# 加载模型
@st.cache_resource
def load_model():
    return joblib.load("cr_chromium_model.pkl")

pkg = load_model()
model = pkg["lgbm_model"]
scaler = pkg["scaler"]
feature_list = pkg["feature_list"]

# 你要求的 8 个医学指标映射
code_map = {
    "3060199": "心电图",
    "4020400": "尿亚硝酸盐（NIT）",
    "4030100": "尿液颜色",
    "4070500": "空腹血糖指标",
    "4020300": "尿白细胞指标",
    "2030100": "心率",
    "4020900": "尿胆红素（BIL）",
    "4040900": "血清谷丙转氨酶（ALT）"
}

# 标题
st.title("💛 职业人群铬重金属暴露风险快速预测系统")
st.markdown("您好！欢迎使用健康评估系统，填写信息即可为您智能评估尿铬健康状况，给予参考建议。")
st.divider()

# 基础信息
st.subheader("👤 您的基础信息")

年龄 = st.number_input("请问您今年几岁了？", min_value=16, max_value=100, step=1)

产业大类 = st.selectbox(
    "请问您所属产业类别为？",
    options=[0, 1],
    format_func=lambda x: "制造业" if x == 0 else "服务业"
)

st.divider()
st.subheader("⏱️ 您的职业接害时长")

接害年 = st.number_input("请您填写从事该行业年限：", min_value=0, max_value=100, step=1)
接害月 = st.number_input("请您填写从业月数：", min_value=0, max_value=11, step=1)
接害时间 = 接害年 + 接害月 / 12

用人单位企业规模 = st.selectbox(
    "请问您所在企业规模属于？",
    options=[1,2,3,4],
    format_func=lambda x: {1:"大型企业",2:"中型企业",3:"小型企业",4:"微型企业"}[x]
)

其他工种_铬接触分类 = st.selectbox(
    "请问您的工作岗位是否有可能接触到铬元素？",
    ["否", "是"]
)
其他工种_铬接触分类 = 0 if 其他工种_铬接触分类 == "否" else 1

st.divider()
st.subheader("🩺 您的体检指标情况")

input_dict = {}
# 你指定的8个指标
for code in ["3060199","4020400","4030100","4070500","4020300","2030100","4020900","4040900"]:
    name = code_map[code]
    input_dict[code] = st.selectbox(
        f"您的{name}是否正常？",
        options=[0, 1],
        format_func=lambda x: "正常" if x == 0 else "异常"
    )

# 按模型特征自动匹配
def build_safe_features():
    all_features = {
        "年龄": 年龄,
        "产业大类": 产业大类,
        "接害时间": 接害时间,
        "用人单位企业规模": 用人单位企业规模,
        "其他工种_铬接触分类": 其他工种_铬接触分类,
        "3060199": input_dict["3060199"],
        "4020400": input_dict["4020400"],
        "4030100": input_dict["4030100"],
        "4070500": input_dict["4070500"],
        "4020300": input_dict["4020300"],
        "2030100": input_dict["2030100"],
        "4020900": input_dict["4020900"],
        "4040900": input_dict["4040900"],
    }
    return [all_features[feat] for feat in feature_list]

# 预测按钮
st.divider()
if st.button("💖 点击为您评估健康状况", type="primary"):
    feature_array = build_safe_features()
    df_input = pd.DataFrame([feature_array], columns=feature_list)
    x_scaled = scaler.transform(df_input)
    pred = model.predict(x_scaled)[0]
    prob = model.predict_proba(x_scaled)[0][1]

    st.subheader("📋 您的健康评估结果")
    st.divider()
    
    if pred == 1:
        st.error("💔 温馨提示：经系统评估，您的尿铬指标不正常")
        st.metric("您的健康异常风险占比", f"{prob*100:.1f}%")
        st.warning("""
        💕 贴心建议：
        1. 建议您近期前往正规医院或职业病防治机构做详细复查；
        2. 日常工作中请务必做好职业防护，保护好自身身体健康；
        3. 规律作息、清淡饮食，多关注自身身体变化。
        """)
    else:
        st.success("💖 恭喜您：经系统评估，您的尿铬指标正常，请安心～")
        st.metric("您的健康正常概率", f"{(1-prob)*100:.1f}%")
        st.info("""
        💕 贴心叮嘱：
        1. 目前您的铬接触健康风险较低，请继续保持良好的生活与工作习惯；
        2. 建议您坚持每年定期体检，时刻关注自身健康状态；
        3. 工作中依旧做好基础防护，防患于未然。
        """)

    st.divider()
    st.caption("💡 温馨声明：本系统仅为健康参考评估工具，不替代专业医师诊断，身体不适请及时就医～")


# In[ ]:




