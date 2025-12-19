import streamlit as st
import pickle
import pandas as pd
import os
import save_model  # 确保save_model.py在同目录，且包含train_and_save_model函数


def introduce_page():
    """当选择简介页面时，将呈现该函数的内容"""
    st.write("# 欢迎使用！")
    st.sidebar.success("单击👉 预测医疗费用")
    st.markdown("""
    # 医疗费用预测应用 💰
    这个应用利用机器学习模型来预测医疗费用，为保险公司的保险定价提供参考。
    
    # 背景介绍
    - 开发目标: 帮助保险公司合理定价保险产品, 控制风险。
    - 模型算法: 利用随机森林回归算法训练医疗费用预测模型。

    # 使用指南
    - 输入准确完整的被保险人信息, 可以得到更准确的费用预测。
    - 预测结果可以作为保险定价的重要参考, 但需审慎决策。
    - 有任何问题欢迎联系我们的技术支持。

    技术支持: email: support@example.com
    """)

def predict_page():
    """当选择预测费用页面时, 将呈现该函数的内容"""
    st.markdown(
        """
        ## 使用说明
        这个应用利用机器学习模型来预测医疗费用, 为保险公司的保险定价提供参考。
        - **输入信息**: 在下面输入被保险人的个人信息、疾病信息等。
        - **费用预测**: 应用会预测被保险人的未来医疗费用支出。
        """
    )

    # 运用表单和表单提交按钮
    with st.form('user_inputs'):
        age = st.number_input('年龄', min_value=0)
        sex = st.radio('性别', options=['男性', '女性'])
        bmi = st.number_input('BMI', min_value=0.0)
        children = st.number_input("子女数量: ", step=1, min_value=0)
        smoke = st.radio("是否吸烟", ("是", "否"))
        region = st.selectbox('区域', ('东南部', '西南部', '东北部', '西北部'))
        submitted = st.form_submit_button('预测费用')

        if submitted:
            format_data = [age, sex, bmi, children, smoke, region]

            # 初始化数据预处理格式中与性别相关的变量
            sex_female, sex_male = 0, 0
            # 根据用户输入的性别数据更改对应的值
            if sex == '女性':
                sex_female = 1
            elif sex == '男性':
                sex_male = 1

            smoke_yes, smoke_no = 0, 0
            # 根据用户输入的吸烟数据更改对应的值
            if smoke == '是':
                smoke_yes = 1
            elif smoke == '否':
                smoke_no = 1

            region_northeast, region_southeast, region_northwest, region_southwest = 0, 0, 0, 0
            # 根据用户输入的区域数据更改对应的值
            if region == '东北部':
                region_northeast = 1
            elif region == '东南部':
                region_southeast = 1
            elif region == '西北部':
                region_northwest = 1
            elif region == '西南部':
                region_southwest = 1

            # 重构特征数据（11列，匹配模型特征数）
            format_data = [
                age, bmi, children, sex_female, sex_male,
                smoke_no, smoke_yes,
                region_northeast, region_southeast, region_northwest, region_southwest
            ]

            # 检测模型文件是否存在，不存在则自动生成
            model_path = 'rfr_model.pkl'
            if not os.path.exists(model_path):
                st.info("未找到模型文件，正在自动生成...")
                # 调用save_model.py中的函数训练并保存模型
                save_model.train_and_save_model()  # 需确保save_model.py有这个函数
                st.success("模型生成成功！")

            # 加载模型（替换原有的open代码）
            with open(model_path, 'rb') as f:
                rfr_model = pickle.load(f)

            # 构建DataFrame并预测
            format_data_df = pd.DataFrame(data=[format_data], columns=rfr_model.feature_names_in_)
            # 使用模型对格式化后的数据format_data进行预测，返回预测的医疗费用
            predict_result = rfr_model.predict(format_data_df)[0]

            st.write('根据您输入的数据，预测该客户的医疗费用是：', round(predict_result, 2))

    st.write("技术支持:email:: support@example.com")

# 设置页面的标题、图标（必须放在所有st.xxx调用之前）
st.set_page_config(
    page_title="医疗费用预测",
    page_icon="💰",
)

# 在左侧添加侧边栏并设置单选按钮
nav = st.sidebar.radio("导航", ["简介", "预测医疗费用"])
# 根据选择的结果，展示不同的页面
if nav == "简介":
    introduce_page()
else:
    predict_page()
