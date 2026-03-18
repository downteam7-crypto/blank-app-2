import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import re

st.set_page_config(page_title="2D News Time-Series Analysis", layout="wide")
st.title("📈 2차원 뉴스 시계열 분석기 (Trend & Impact)")
st.markdown("""
> **핵심 컨셉:** 단어 의미 벡터는 **시민 합의(설문)**로 만들어져 **동결(FREEZE)** 되며,  
> LLM/모델은 그 의미 헌법 아래에서 시간의 흐름에 따른 논조 변화를 추적합니다.  
> **[추가 로직]** 분산(인식의 차이)이 큰 단어는 영향력이 축소되며, 기사 전체의 합의도가 낮을수록 좌표가 중립(0)으로 수축됩니다.
""")
st.divider()

# --------------------------
# 0) 동결 상태 및 패널티 관리
# --------------------------
if "frozen" not in st.session_state:
    st.session_state.frozen = True

with st.sidebar:
    st.header("1단계: 의미 헌법(단어 벡터)")

    if not st.session_state.frozen:
        st.info("현재: 편집 가능")
        if st.button("🔒 의미 헌법 동결(FREEZE)"):
            st.session_state.frozen = True
            st.rerun()
    else:
        st.success("현재: 동결됨")
        if st.button("🔓 동결 해제"):
            st.session_state.frozen = False
            st.rerun()
            
    st.divider()
    st.header("보정 파라미터")
    gamma = st.slider("신뢰도 패널티 계수 (Gamma)", 0.0, 1.0, 0.2, 0.05, 
                      help="값이 클수록 합의(표준편차)가 안 된 기사의 좌표를 0(중립)으로 강하게 수축시킵니다.")

# --------------------------
# 1) 시민 설문 기반 단어 DB
# --------------------------
default_words_stats = {
    "혁신": (8, 7, 1.2, 1.0, 120),
    "인수": (0, 9, 0.8, 0.7, 110),
    "해고": (-6, 8, 1.5, 1.2, 130),
    "기행": (-7, 5, 2.0, 1.5, 90),
    "트윗": (0, 2, 1.0, 0.8, 150),
    "독단": (-9, 6, 1.3, 1.1, 100),
    "수익": (7, 6, 1.0, 0.9, 140),
    "논란": (-5, 4, 3.5, 2.5, 120), # 논란의 분산을 고의로 높게 설정 (테스트용)
}

word_vectors_db = {}
for word, (mx, my, sx, sy, n) in default_words_stats.items():
    if not st.session_state.frozen:
        with st.sidebar.expander(f"단어 '{word}'", expanded=False):
            mx = st.slider(f"'{word}' X(가치)", -10.0, 10.0, float(mx), 0.1, key=f"mx_{word}")
            my = st.slider(f"'{word}' Y(파급)", 0.0, 10.0, float(my), 0.1, key=f"my_{word}")
            sx = st.slider(f"'{word}' X std", 0.0, 5.0, float(sx), 0.1, key=f"sx_{word}")
            sy = st.slider(f"'{word}' Y std", 0.0, 5.0, float(sy), 0.1, key=f"sy_{word}")
    word_vectors_db[word] = dict(mx=mx, my=my, sx=sx, sy=sy, n=n)

def normalize_korean(text: str) -> str:
    text = re.sub(r"[^\w\s가-힣]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --------------------------
# 2) 시계열 데이터 설정
# --------------------------
st.header("2단계: 시계열 기사 분석")

example_articles = [
    {"date": "2024-01-01", "content": "일론 머스크, 트위터 전격 인수... 새로운 혁신 예고"},
    {"date": "2024-01-15", "content": "인수 이후 들려오는 머스크의 잇따른 기행과 독단적 운영"},
    {"date": "2024-02-01", "content": "트위터, 대규모 해고 사태로 인한 내부 혼란 발생"},
    {"date": "2024-02-15", "content": "머스크, 단순 트윗 한 줄로 시장에 또 한 번 논란 야기"},
    {"date": "2024-03-01", "content": "비용 절감과 공격적인 유료화 전략으로 수익 구조 개선 중"},
    {"date": "2024-03-15", "content": "혁신적인 서비스 업데이트 발표하며 다시 한 번 반전 꾀해"}
]

# 분석 수행
analysis_results = []
eps = 1e-4  # 0으로 나누기 방지

for article in example_articles:
    norm_content = normalize_korean(article["content"])
    detected = []
    
    # 정밀도 가중치를 위한 리스트
    w_x_list, w_y_list = [], []
    x_vals, y_vals = [], []
    x_vars, y_vars = [], []

    for w, s in word_vectors_db.items():
        if w in norm_content:
            detected.append(w)
            base_weight = float(s["my"]) + 0.5
            
            # 1. 정밀도 가중치 산출 (분산이 클수록 가중치 하락)
            w_x = base_weight / ((float(s["sx"]) ** 2) + eps)
            w_y = base_weight / ((float(s["sy"]) ** 2) + eps)
            
            w_x_list.append(w_x)
            w_y_list.append(w_y)
            x_vals.append(float(s["mx"]))
            y_vals.append(float(s["my"]))
            x_vars.append(float(s["sx"]) ** 2)
            y_vars.append(float(s["sy"]) ** 2)

    if detected:
        sum_wx = sum(w_x_list)
        sum_wy = sum(w_y_list)
        
        # 가중 평균 좌표
        avg_x = sum(w * x for w, x in zip(w_x_list, x_vals)) / sum_wx
        avg_y = sum(w * y for w, y in zip(w_y_list, y_vals)) / sum_wy
        
        # 통합 표준편차
        avg_x_std = (sum(((w/sum_wx)**2) * v for w, v in zip(w_x_list, x_vars))) ** 0.5
        avg_y_std = (sum(((w/sum_wy)**2) * v for w, v in zip(w_y_list, y_vars))) ** 0.5
        
        # 2. 신뢰도 패널티 (Shrinkage): 표준편차가 크면 0으로 수축
        final_x = avg_x * np.exp(-gamma * avg_x_std)
        # Y(파급력)은 0(무관심)으로 수축
        final_y = avg_y * np.exp(-gamma * avg_y_std)
        
        analysis_results.append({
            "date": pd.to_datetime(article["date"]),
            "content": article["content"],
            "detected": ", ".join(detected),
            "raw_x": avg_x,
            "raw_y": avg_y,
            "x": final_x,
            "y": final_y,
            "x_std": avg_x_std,
            "y_std": avg_y_std
        })

df = pd.DataFrame(analysis_results)

# 화면 레이아웃
tab1, tab2, tab3 = st.tabs(["📊 시계열 분석 차트", "🎯 2D 트랙킹 매핑", "🧮 데이터 보정 내역"])

with tab1:
    st.subheader("시간에 따른 논조(X) 및 파급력(Y) 변화")
    fig_line = go.Figure()
    
    fig_line.add_trace(go.Scatter(
        x=df["date"], y=df["x"],
        mode='lines+markers', name='스탠스 (보정됨)',
        line=dict(color='royalblue', width=3),
        marker=dict(size=8),
        error_y=dict(type='data', array=df['x_std'], visible=True, color='rgba(65,105,225,0.4)')
    ))
    
    fig_line.add_trace(go.Scatter(
        x=df["date"], y=df["y"],
        mode='lines+markers', name='파급력 (보정됨)',
        line=dict(color='firebrick', width=3, dash='dot'),
        marker=dict(size=8),
        error_y=dict(type='data', array=df['y_std'], visible=True, color='rgba(178,34,34,0.4)')
    ))

    fig_line.update_layout(
        xaxis_title="날짜",
        yaxis=dict(range=[-11, 11], zeroline=True, zerolinewidth=1, zerolinecolor='gray'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=400,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    st.plotly_chart(fig_line, use_container_width=True, config={'displaylogo': False})

with tab2:
    st.subheader("2차원 좌표계 상의 논조 변화 궤적")
    fig_2d = go.Figure()

    fig_2d.add_annotation(x=5, y=9, text="긍정적 & 고관여", showarrow=False, font=dict(color="blue", size=15), opacity=0.2)
    fig_2d.add_annotation(x=-5, y=9, text="부정적 & 고관여", showarrow=False, font=dict(color="red", size=15), opacity=0.2)
    fig_2d.add_annotation(x=0, y=1, text="중립/저관여", showarrow=False, font=dict(color="gray", size=15), opacity=0.2)

    fig_2d.add_trace(go.Scatter(
        x=df["x"], y=df["y"],
        mode='lines',
        line=dict(color='rgba(0,0,0,0.2)', width=2),
        showlegend=False
    ))

    for i, row in df.iterrows():
        opacity = 0.3 + (i / len(df)) * 0.7
        fig_2d.add_trace(go.Scatter(
            x=[row["x"]], y=[row["y"]],
            mode='markers+text',
            text=[f"{row['date'].strftime('%m/%d')}"],
            textposition="top center",
            marker=dict(
                size=12 + (row["y"] * 2), 
                color='red', 
                opacity=opacity,
                line=dict(width=1, color='DarkSlateGrey')
            ),
            error_x=dict(type="data", array=[row["x_std"]], visible=True, color='rgba(255,0,0,0.2)'),
            error_y=dict(type="data", array=[row["y_std"]], visible=True, color='rgba(255,0,0,0.2)'),
            hoverinfo="text",
            hovertext=f"날짜: {row['date'].strftime('%Y-%m-%d')}<br>기사: {row['content'][:30]}...<br>감지: {row['detected']}<br>최종 X: {row['x']:.2f} (원래: {row['raw_x']:.2f})<br>최종 Y: {row['y']:.2f} (원래: {row['raw_y']:.2f})",
            showlegend=False
        ))

    fig_2d.update_layout(
        xaxis=dict(title="긍정(+) / 부정(-) 스탠스", range=[-11, 11], zeroline=True, zerolinewidth=2, zerolinecolor='black'),
        yaxis=dict(title="파급력 / 진폭", range=[0, 11], zeroline=True, zerolinewidth=2, zerolinecolor='black'),
        height=600,
        plot_bgcolor="whitesmoke"
    )
    st.plotly_chart(fig_2d, use_container_width=True, config={'displaylogo': False})

with tab3:
    st.subheader("패널티 보정 전/후 비교")
    st.dataframe(df[["date", "content", "detected", "raw_x", "x", "x_std", "raw_y", "y", "y_std"]].round(2), use_container_width=True)
