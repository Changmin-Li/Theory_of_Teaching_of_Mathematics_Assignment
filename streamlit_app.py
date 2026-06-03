import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib import font_manager as fm
import os
import glob
from collections import Counter
from scipy.spatial.distance import euclidean
import re
from textblob import TextBlob
from konlpy.tag import Okt
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# 페이지 설정
st.set_page_config(page_title="텍스트 데이터 분석", layout="wide", initial_sidebar_state="expanded")

# 한글 폰트 설정
def setup_korean_font():
    """한글 폰트 설정: fonts/ 폴더의 폰트를 우선 등록하여 사용합니다."""
    matplotlib.rcParams['axes.unicode_minus'] = False
    try:
        # 프로젝트 내 fonts 디렉터리에서 ttf/otf 폰트 파일 탐색
        font_dir = os.path.join(os.path.dirname(__file__), "fonts")
        font_files = []
        for pattern in ("*.ttf", "*.otf"):
            font_files.extend(glob.glob(os.path.join(font_dir, pattern)))

        if font_files:
            # 첫 번째 폰트를 등록하고 이름을 얻어 matplotlib에 설정
            font_path = font_files[0]
            fm.fontManager.addfont(font_path)
            font_prop = fm.FontProperties(fname=font_path)
            font_name = font_prop.get_name()
            matplotlib.rcParams['font.family'] = font_name
            matplotlib.rcParams['font.sans-serif'] = [font_name]
            plt.rcParams['font.family'] = font_name
            plt.rcParams['font.sans-serif'] = [font_name]
        else:
            # 대체 폰트
            matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
            plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    except Exception:
        matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
setup_korean_font()

# CSS 스타일
st.markdown("""
    <style>
    .metric-box {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
    }
    </style>
""", unsafe_allow_html=True)

# 제목
st.title("📚 인공지능 수학: 텍스트 데이터 분석")
st.markdown("---")

# 교육 목표 표시
with st.expander("📖 학습 목표", expanded=False):
    st.markdown("""
    1. 텍스트 데이터를 단어의 출현 정보로 표현하는 방법을 설명할 수 있다.
    2. 유클리드 유사도, 코사인 유사도, 자카드 유사도의 의미를 이해하고 텍스트 간 유사성을 비교할 수 있다.
    3. 감성 분석 결과를 해석하고 인공지능이 텍스트의 특성을 분석하는 원리를 설명할 수 있다.
    """)

# ============================================================================
# 1. 텍스트 입력 섹션
# ============================================================================
st.header("1️⃣ 텍스트 입력")

# 분석 옵션
col1, col2, col3 = st.columns(3)
with col1:
    num_texts = st.selectbox("비교할 문장의 개수:", [2, 3, 4, 5], key="num_texts")
with col2:
    remove_stopwords = st.checkbox("불용어 제거", value=False, help="'은', '는', '이' 등 의미가 적은 단어 제거")
with col3:
    # 예제 문장 생성
    if st.button("🎲 예제 불러오기"):
        st.session_state.load_example = True
    else:
        st.session_state.load_example = False

# 예제 문장 세트
example_sets = {
    "인공지능": [
        "인공지능은 미래 기술입니다",
        "인공지능은 현재의 핵심 기술입니다",
        "AI는 미래입니다",
        "머신러닝은 인공지능의 핵심입니다"
    ],
    "환경 문제": [
        "지구 온난화는 심각한 문제입니다",
        "기후 변화로 인해 생태계가 파괴됩니다",
        "환경 보호는 중요합니다",
        "탄소 배출을 줄여야 합니다"
    ],
    "영화 리뷰": [
        "이 영화는 정말 훌륭합니다",
        "최고의 작품이었어요",
        "너무 재미없는 영화입니다",
        "감동적이지 못했습니다"
    ]
}

# 예제 선택 UI
if st.session_state.get('load_example', False):
    example_category = st.selectbox("예제 주제:", list(example_sets.keys()))
    selected_examples = example_sets[example_category]
else:
    selected_examples = None

# 다중 문장 입력
texts = {}
if num_texts == 2:
    col1, col2 = st.columns(2)
    default_a = selected_examples[0] if selected_examples else "인공지능은 미래 기술입니다"
    default_b = selected_examples[1] if selected_examples else "인공지능은 현재의 핵심 기술입니다"
    
    with col1:
        texts['A'] = st.text_area("📝 문장 A를 입력하세요:", value=default_a, height=80)
    with col2:
        texts['B'] = st.text_area("📝 문장 B를 입력하세요:", value=default_b, height=80)
else:
    cols = st.columns(num_texts)
    labels = ['A', 'B', 'C', 'D', 'E']
    default_texts = selected_examples + ["" for _ in range(5 - len(selected_examples))] if selected_examples else [
        "인공지능은 미래 기술입니다",
        "인공지능은 현재의 핵심 기술입니다",
        "AI는 미래입니다",
        "머신러닝은 인공지능의 핵심입니다",
        "데이터 분석은 중요합니다"
    ]
    for i, col in enumerate(cols):
        with col:
            texts[labels[i]] = st.text_area(f"📝 문장 {labels[i]}:", 
                                            value=default_texts[i] if i < len(default_texts) else "", 
                                            height=80)

# 입력 검증
text_labels = list(texts.keys())
text_list = list(texts.values())

# 빈 입력 검사
if all(len(text.strip()) == 0 for text in text_list):
    st.error("⚠️ 문장을 입력해주세요!")
    st.stop()
elif any(len(text.strip()) == 0 for text in text_list):
    st.warning("⚠️ 일부 문장이 비어있습니다. 입력해주세요.")

# ============================================================================
# 2. 텍스트 전처리 함수
# ============================================================================

@st.cache_resource
def get_okt():
    """Okt 인스턴스 캐싱"""
    return Okt()

def preprocess_text(text, remove_stopwords=False):
    """텍스트 전처리 및 토큰화 (Okt 형태소 분석 기반 - 명사+형용사)"""
    # 불용어 목록
    stopwords = {
        '은', '는', '이', '가', '을', '를', '의', '에', '에서', '로', '로부터',
        '이다', '입니다', '하다', '했다', '된', '되다', '있다', '있습니다',
        '그', '그것', '저', '저것', '이것', '이러한', '그러한',
        '수', '것', '등', '들'
    }
    
    try:
        # 캐시된 Okt 인스턴스 사용
        okt = get_okt()
        # 품사(POS) 태깅: 명사(Noun) + 형용사(Adjective) 추출
        pos_tagged = okt.pos(text.lower())
        tokens = [word for word, pos in pos_tagged if pos in ["Noun", "Adjective"]]
        
        if remove_stopwords:
            tokens = [t for t in tokens if t not in stopwords and len(t) > 1]
        else:
            tokens = [t for t in tokens if len(t) > 1]
    except:
        # 오류 발생 시 기존 방식으로 폴백
        text = text.lower()
        text = re.sub(r'[^a-zA-Z0-9가-힣\s]', '', text)
        tokens = text.split()
        tokens = [t for t in tokens if len(t) > 0]
    
    return tokens

def get_word_frequency(tokens):
    """단어 빈도 계산"""
    return Counter(tokens)

def jaccard_similarity(set_a, set_b):
    """자카드 유사도 계산"""
    if len(set_a | set_b) == 0:
        return 0
    return len(set_a & set_b) / len(set_a | set_b)

def cosine_similarity(freq_a, freq_b, all_words):
    """코사인 유사도 계산 (벡터 기반)"""
    # 벡터 생성
    vec_a = np.array([freq_a.get(word, 0) for word in all_words], dtype=float)
    vec_b = np.array([freq_b.get(word, 0) for word in all_words], dtype=float)
    
    # 정규화
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    
    if norm_a == 0 or norm_b == 0:
        return 0
    
    # 코사인 유사도
    return np.dot(vec_a, vec_b) / (norm_a * norm_b)

def euclidean_similarity(freq_a, freq_b, all_words):
    """유클리드 유사도 계산"""
    # 벡터 생성
    vec_a = np.array([freq_a.get(word, 0) for word in all_words], dtype=float)
    vec_b = np.array([freq_b.get(word, 0) for word in all_words], dtype=float)
    
    # 유클리드 거리
    distance = euclidean(vec_a, vec_b)
    # 거리를 0-1 범위의 유사도로 변환
    similarity = 1 / (1 + distance)
    return similarity

def sentiment_analysis(text):
    """한국어 감성 분석 (개선 버전 - 부정문 처리 포함)"""
    # 한글 감정사전
    positive_words = {'좋다', '좋은', '훌륭하다', '훌륭한', '훌륭함', '멋진', '멋있다', '아름답다', 
                      '아름다운', '훌륭', '우수', '우수한', '완벽', '완벽한', '강하다', '강한',
                      '사랑', '사랑하다', '행복', '행복하다', '기쁜', '기쁨', '즐거운', '즐거움',
                      '성공', '성공적', '성공하다', '최고', '최고의', '최선', '최선의'}
    negative_words = {'싫다', '싫은', '나쁘다', '나쁜', '나쁨', '못생긴', '추악하다', '추악한',
                      '끔찍하다', '끔찍한', '끔찍함', '형편없다', '형편없는', '약하다', '약한',
                      '미워', '미워하다', '슬픈', '슬픔', '괴로운', '괴로움', '실패', '실패한',
                      '최악', '최악의', '부정', '부정적', '나빠', '나빴다', '못'}
    negation_words = {'안', '못', '아니', '없', '지않'}  # 부정 조사/동사
    
    try:
        # 캐시된 Okt 인스턴스 사용
        okt = get_okt()
        morphs = okt.morphs(text.lower())
        
        positive_count = 0
        negative_count = 0
        
        # 부정문 처리: "안 좋다", "못했다" 등 감지
        for i, word in enumerate(morphs):
            if word in positive_words:
                # 이전 단어가 부정사인지 확인
                if i > 0 and morphs[i-1] in negation_words:
                    negative_count += 1  # 부정문이므로 negative로
                else:
                    positive_count += 1
            elif word in negative_words:
                negative_count += 1
        
        # TextBlob 보조 분석 (영문)
        try:
            blob = TextBlob(text)
            textblob_polarity = blob.sentiment.polarity
        except:
            textblob_polarity = 0
        
        # 복합 점수 계산
        total_words = len(morphs)
        if total_words == 0:
            korean_polarity = textblob_polarity
        else:
            korean_polarity = (positive_count - negative_count) / total_words
        
        # 최종 극성도 (한글 분석 70%, TextBlob 30%)
        polarity = korean_polarity * 0.7 + textblob_polarity * 0.3
        polarity = max(-1, min(1, polarity))
        
        # 감정 분류
        if polarity > 0.15:
            sentiment = "긍정 😊"
        elif polarity < -0.15:
            sentiment = "부정 😞"
        else:
            sentiment = "중립 😐"
        
        # 주관도는 감정 단어의 비율로 계산
        emotion_words = positive_count + negative_count
        subjectivity = min(1.0, emotion_words / max(total_words, 1))
        
        return sentiment, polarity, subjectivity
    except:
        return "분석 불가", 0, 0

def interpret_similarity(sim_score, sim_type="코사인"):
    """유사도 점수 자동 해석"""
    if sim_type == "자카드":
        if sim_score > 0.7:
            return "매우 유사함 ✅ - 거의 모든 단어가 공통으로 포함됩니다"
        elif sim_score > 0.5:
            return "유사함 ⭕ - 상당한 공통 단어가 있습니다"
        elif sim_score > 0.3:
            return "보통 👌 - 일부 공통 단어가 있습니다"
        elif sim_score > 0.1:
            return "낮음 ⚠️ - 공통 단어가 많지 않습니다"
        else:
            return "매우 낮음 ❌ - 거의 공통 단어가 없습니다"
    
    elif sim_type == "코사인":
        if sim_score > 0.8:
            return "매우 유사함 ✅ - 거의 같은 의미와 단어 빈도입니다"
        elif sim_score > 0.6:
            return "유사함 ⭕ - 상당히 비슷한 내용입니다"
        elif sim_score > 0.4:
            return "보통 👌 - 일부 공통 주제가 있습니다"
        elif sim_score > 0.2:
            return "낮음 ⚠️ - 내용이 상이합니다"
        else:
            return "매우 낮음 ❌ - 거의 다른 내용입니다"
    
    elif sim_type == "유클리드":
        if sim_score > 0.75:
            return "매우 유사함 ✅ - 벡터 거리가 매우 가깝습니다"
        elif sim_score > 0.55:
            return "유사함 ⭕ - 벡터 거리가 가깝습니다"
        elif sim_score > 0.35:
            return "보통 👌 - 중간 정도의 거리입니다"
        elif sim_score > 0.15:
            return "낮음 ⚠️ - 벡터 거리가 멉니다"
        else:
            return "매우 낮음 ❌ - 벡터 거리가 매우 멉니다"

def visualize_vectors_2d(freq_a, freq_b, all_words, text_a, text_b):
    """2D 벡터 시각화 (PCA 기반)"""
    if len(all_words) < 2:
        return None
    
    vec_a = np.array([freq_a.get(word, 0) for word in all_words], dtype=float)
    vec_b = np.array([freq_b.get(word, 0) for word in all_words], dtype=float)
    
    # PCA를 사용하여 고차원 벡터를 2D로 투영
    vectors = np.array([vec_a, vec_b])
    
    # 고차원 데이터에 PCA 적용
    try:
        pca = PCA(n_components=2)
        vectors_2d = pca.fit_transform(vectors)
        vec_a_2d = vectors_2d[0]
        vec_b_2d = vectors_2d[1]
        
        # 설명된 분산 비율
        explained_var = pca.explained_variance_ratio_
        info_text = f"설명된 분산: PC1={explained_var[0]:.1%}, PC2={explained_var[1]:.1%}"
    except:
        # PCA 실패 시 폴백: 가장 큰 두 차원 선택
        max_indices = np.argsort(vec_a + vec_b)[-2:][::-1]
        vec_a_2d = np.array([vec_a[max_indices[0]], vec_a[max_indices[1]]])
        vec_b_2d = np.array([vec_b[max_indices[0]], vec_b[max_indices[1]]])
        info_text = "(PCA 사용 불가 - 큰 2개 차원 선택)"
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 벡터 그리기
    ax.arrow(0, 0, vec_a_2d[0], vec_a_2d[1], head_width=0.2, head_length=0.2, 
             fc='#FF6B6B', ec='#FF6B6B', linewidth=2.5, alpha=0.7, label='문장 A')
    ax.arrow(0, 0, vec_b_2d[0], vec_b_2d[1], head_width=0.2, head_length=0.2, 
             fc='#4ECDC4', ec='#4ECDC4', linewidth=2.5, alpha=0.7, label='문장 B')
    
    # 점 표시
    ax.plot(vec_a_2d[0], vec_a_2d[1], 'o', markersize=12, color='#FF6B6B', alpha=0.8)
    ax.plot(vec_b_2d[0], vec_b_2d[1], 'o', markersize=12, color='#4ECDC4', alpha=0.8)
    
    # 텍스트 라벨
    ax.text(vec_a_2d[0]*1.15, vec_a_2d[1]*1.15, 'A', fontsize=14, fontweight='bold', 
            color='#FF6B6B', ha='center', va='center')
    ax.text(vec_b_2d[0]*1.15, vec_b_2d[1]*1.15, 'B', fontsize=14, fontweight='bold', 
            color='#4ECDC4', ha='center', va='center')
    
    # 축 레이블
    ax.set_xlabel("제1 주성분 (PC1)", fontsize=11, fontweight='bold')
    ax.set_ylabel("제2 주성분 (PC2)", fontsize=11, fontweight='bold')
    ax.set_title(f"2D 벡터 공간 시각화\n{info_text}", fontsize=13, fontweight='bold', pad=15)
    
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.axhline(y=0, color='k', linewidth=0.5, alpha=0.3)
    ax.axvline(x=0, color='k', linewidth=0.5, alpha=0.3)
    ax.legend(fontsize=11, loc='upper right')
    
    # 축 범위 자동 조정
    max_val = max(np.abs(vec_a_2d).max(), np.abs(vec_b_2d).max()) * 1.3
    ax.set_xlim(-max_val, max_val)
    ax.set_ylim(-max_val, max_val)
    
    plt.tight_layout()
    return fig

def visualize_cosine_angle(freq_a, freq_b, all_words):
    """코사인 유사도 각도 시각화"""
    vec_a = np.array([freq_a.get(word, 0) for word in all_words], dtype=float)
    vec_b = np.array([freq_b.get(word, 0) for word in all_words], dtype=float)
    
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    
    if norm_a == 0 or norm_b == 0:
        return None
    
    cos_angle = np.dot(vec_a, vec_b) / (norm_a * norm_b)
    cos_angle = np.clip(cos_angle, -1, 1)
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 극좌표 설정
    ax = plt.subplot(111, projection='polar')
    
    # 벡터를 극좌표로 표현 (정규화된 단위 벡터)
    theta_a = np.arctan2(vec_a[1] if len(vec_a) > 1 else 0, vec_a[0])
    theta_b = np.arctan2(vec_b[1] if len(vec_b) > 1 else 0, vec_b[0])
    
    # 벡터 표현
    ax.plot([theta_a, theta_a], [0, 1], 'o-', linewidth=3, color='#FF6B6B', 
            label='벡터 A', markersize=10, alpha=0.8)
    ax.plot([theta_b, theta_b], [0, 1], 'o-', linewidth=3, color='#4ECDC4', 
            label='벡터 B', markersize=10, alpha=0.8)
    
    # 각도 호 그리기
    angles = np.linspace(theta_a, theta_b, 50)
    ax.plot(angles, np.ones_like(angles) * 0.3, 'k--', linewidth=2, alpha=0.5)
    
    # 각도 표시
    mid_angle = (theta_a + theta_b) / 2
    ax.text(mid_angle, 0.5, f"{angle_deg:.1f}°", fontsize=12, fontweight='bold',
            ha='center', va='center', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    ax.set_ylim(0, 1.2)
    ax.set_title(f"코사인 유사도 각도\n(cos θ = {cos_angle:.4f})", 
                fontsize=13, fontweight='bold', pad=20)
    ax.legend(fontsize=11, loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    plt.tight_layout()
    return fig

# ============================================================================
# 3. 단어 분석 섹션
# ============================================================================
st.header("2️⃣ 단어 분석")

# 모든 문장 전처리
all_tokens = {}
all_freqs = {}
all_sets = {}

for label, text in texts.items():
    all_tokens[label] = preprocess_text(text, remove_stopwords=remove_stopwords)
    all_freqs[label] = get_word_frequency(all_tokens[label])
    all_sets[label] = set(all_tokens[label])

# 전체 단어 집합
all_words = sorted(set().union(*all_sets.values()))

# 단어 분석 탭
if num_texts == 2:
    tab1, tab2, tab3 = st.tabs(["📋 토큰화 결과", "📊 단어 빈도", "🔍 단어 집합 비교"])
else:
    tab1, tab2, tab3 = st.tabs(["📋 토큰화 결과", "📊 단어 빈도", "🔍 종합 분석"])

with tab1:
    if num_texts == 2:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("문장 A의 토큰")
            st.write(f"**원문:** {texts['A']}")
            st.write(f"**토큰:** {all_tokens['A']}")
            st.write(f"**총 단어 수:** {len(all_tokens['A'])}")
            st.write(f"**고유 단어 수:** {len(all_sets['A'])}")
        with col2:
            st.subheader("문장 B의 토큰")
            st.write(f"**원문:** {texts['B']}")
            st.write(f"**토큰:** {all_tokens['B']}")
            st.write(f"**총 단어 수:** {len(all_tokens['B'])}")
            st.write(f"**고유 단어 수:** {len(all_sets['B'])}")
    else:
        cols = st.columns(num_texts)
        for i, (label, col) in enumerate(zip(text_labels, cols)):
            with col:
                st.subheader(f"문장 {label}의 토큰")
                st.write(f"**원문:** {texts[label]}")
                st.write(f"**토큰 수:** {len(all_tokens[label])}")
                st.write(f"**고유 단어:** {len(all_sets[label])}")
                st.write(f"**토큰:** {all_tokens[label][:5]}{'...' if len(all_tokens[label]) > 5 else ''}")

with tab2:
    if num_texts == 2:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("문장 A - 단어 빈도")
            if all_freqs['A']:
                df_a = pd.DataFrame(list(all_freqs['A'].items()), columns=['단어', '빈도'])
                df_a = df_a.sort_values('빈도', ascending=False)
                st.dataframe(df_a, use_container_width=True)
        with col2:
            st.subheader("문장 B - 단어 빈도")
            if all_freqs['B']:
                df_b = pd.DataFrame(list(all_freqs['B'].items()), columns=['단어', '빈도'])
                df_b = df_b.sort_values('빈도', ascending=False)
                st.dataframe(df_b, use_container_width=True)
    else:
        cols = st.columns(num_texts)
        for label, col in zip(text_labels, cols):
            with col:
                st.subheader(f"문장 {label} - 단어 빈도")
                if all_freqs[label]:
                    df = pd.DataFrame(list(all_freqs[label].items()), columns=['단어', '빈도'])
                    df = df.sort_values('빈도', ascending=False)
                    st.dataframe(df, use_container_width=True)

with tab3:
    if num_texts == 2:
        st.subheader("🔄 단어 집합 분석")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.write("**합집합 (∪)**")
            union = all_sets['A'] | all_sets['B']
            st.write(f"개수: {len(union)}")
            st.write(sorted(union))
        
        with col2:
            st.write("**교집합 (∩)**")
            intersection = all_sets['A'] & all_sets['B']
            st.write(f"개수: {len(intersection)}")
            st.write(sorted(intersection) if intersection else "공통 단어 없음")
        
        with col3:
            st.write("**차집합**")
            diff_a = all_sets['A'] - all_sets['B']
            st.write(f"A에만 있는 단어: {len(diff_a)}")
            st.write(sorted(diff_a) if diff_a else "없음")
    else:
        st.subheader("📊 다중 문장 통계")
        
        # 통계 테이블
        stats_data = []
        for label in text_labels:
            stats_data.append({
                '문장': label,
                '총 단어 수': len(all_tokens[label]),
                '고유 단어': len(all_sets[label]),
                '어휘 다양성': f"{len(all_sets[label])/max(1, len(all_tokens[label])):.2%}"
            })
        
        df_stats = pd.DataFrame(stats_data)
        st.dataframe(df_stats, use_container_width=True)
        
        # 공통 단어
        st.write("**모든 문장의 공통 단어:**")
        common_words = set.intersection(*all_sets.values())
        st.write(sorted(common_words) if common_words else "공통 단어 없음")

# ============================================================================
# 4. 유사도 분석 섹션
# ============================================================================
st.header("3️⃣ 유사도 분석")

if num_texts == 2:
    # 2개 문장: 상세 분석
    jaccard_sim = jaccard_similarity(all_sets['A'], all_sets['B'])
    cosine_sim = cosine_similarity(all_freqs['A'], all_freqs['B'], all_words)
    euclidean_sim = euclidean_similarity(all_freqs['A'], all_freqs['B'], all_words)
    
    # 메트릭 표시
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(label="자카드 유사도", value=f"{jaccard_sim:.4f}")
        st.caption(interpret_similarity(jaccard_sim, "자카드"))
    
    with col2:
        st.metric(label="코사인 유사도", value=f"{cosine_sim:.4f}")
        st.caption(interpret_similarity(cosine_sim, "코사인"))
    
    with col3:
        st.metric(label="유클리드 유사도", value=f"{euclidean_sim:.4f}")
        st.caption(interpret_similarity(euclidean_sim, "유클리드"))
    
    # 유사도 시각화
    st.subheader("📊 유사도 비교")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 막대 그래프
    similarities = [jaccard_sim, cosine_sim, euclidean_sim]
    labels = ['자카드', '코사인', '유클리드']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    ax1.bar(labels, similarities, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
    ax1.set_ylabel('유사도 점수', fontsize=12, fontweight='bold')
    ax1.set_ylim(0, 1)
    ax1.set_title('유사도 점수 비교', fontsize=13, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    for i, v in enumerate(similarities):
        ax1.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold', fontsize=11)
    
    # 레이더 차트
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    similarities_plot = similarities + [similarities[0]]
    angles_plot = angles + [angles[0]]
    
    ax2 = plt.subplot(122, projection='polar')
    ax2.plot(angles_plot, similarities_plot, 'o-', linewidth=2.5, color='#FF6B6B', markersize=8)
    ax2.fill(angles_plot, similarities_plot, alpha=0.25, color='#FF6B6B')
    ax2.set_xticks(angles)
    ax2.set_xticklabels(labels, fontsize=11)
    ax2.set_ylim(0, 1)
    ax2.set_title('유사도 종합 비교', fontsize=13, fontweight='bold', pad=20)
    ax2.grid(True)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("---")
    
    # 벡터 시각화
    st.subheader("🔍 벡터 표현 시각화")
    
    viz_tabs = st.tabs(["2D 벡터 공간", "코사인 각도 개념도", "벡터 데이터"])
    
    with viz_tabs[0]:
        fig_2d = visualize_vectors_2d(all_freqs['A'], all_freqs['B'], all_words, texts['A'], texts['B'])
        if fig_2d:
            st.pyplot(fig_2d)
        else:
            st.info("벡터 시각화를 위해서는 최소 2개 이상의 단어가 필요합니다.")
    
    with viz_tabs[1]:
        st.caption("⚠️ 참고: 이 그림은 코사인 유사도의 '각도 개념'을 이해하기 위한 2차원 예시입니다. 실제 텍스트 데이터는 수백 개 이상의 차원을 가지므로 실제 각도와 다를 수 있습니다.")
        fig_angle = visualize_cosine_angle(all_freqs['A'], all_freqs['B'], all_words)
        if fig_angle:
            st.pyplot(fig_angle)
        else:
            st.info("각도 시각화를 위해서는 최소 2개 이상의 단어가 필요합니다.")
    
    with viz_tabs[2]:
        st.write("**모든 단어:** " + ", ".join(all_words))
        vec_a = [all_freqs['A'].get(word, 0) for word in all_words]
        vec_b = [all_freqs['B'].get(word, 0) for word in all_words]
        
        df_vectors = pd.DataFrame({
            '단어': all_words,
            '문장 A': vec_a,
            '문장 B': vec_b
        })
        st.dataframe(df_vectors, use_container_width=True)

else:
    # 다중 문장: 유사도 매트릭스
    st.subheader("📊 유사도 매트릭스")
    
    sim_type = st.selectbox("유사도 유형:", ["코사인", "자카드", "유클리드"], key="sim_type_select")
    
    # 유사도 매트릭스 계산
    n = len(text_labels)
    similarity_matrix = np.zeros((n, n))
    
    for i, label_i in enumerate(text_labels):
        for j, label_j in enumerate(text_labels):
            if i == j:
                similarity_matrix[i][j] = 1.0
            elif i < j:
                if sim_type == "코사인":
                    sim = cosine_similarity(all_freqs[label_i], all_freqs[label_j], all_words)
                elif sim_type == "자카드":
                    sim = jaccard_similarity(all_sets[label_i], all_sets[label_j])
                else:  # 유클리드
                    sim = euclidean_similarity(all_freqs[label_i], all_freqs[label_j], all_words)
                similarity_matrix[i][j] = sim
                similarity_matrix[j][i] = sim
    
    # 매트릭스 시각화
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(similarity_matrix, cmap='YlOrRd', vmin=0, vmax=1, aspect='auto')
    
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(text_labels, fontsize=11, fontweight='bold')
    ax.set_yticklabels(text_labels, fontsize=11, fontweight='bold')
    ax.set_title(f"{sim_type} 유사도 매트릭스", fontsize=13, fontweight='bold', pad=15)
    
    # 값 표시
    for i in range(n):
        for j in range(n):
            text = ax.text(j, i, f'{similarity_matrix[i][j]:.3f}',
                          ha="center", va="center", color="black", fontweight='bold', fontsize=10)
    
    plt.colorbar(im, ax=ax, label='유사도')
    plt.tight_layout()
    st.pyplot(fig)
    
    # 매트릭스 테이블
    df_sim = pd.DataFrame(similarity_matrix, index=text_labels, columns=text_labels)
    st.dataframe(df_sim.style.background_gradient(cmap='YlOrRd', vmin=0, vmax=1), use_container_width=True)

# ============================================================================
# 5. 벡터 표현 섹션 (2개 문장일 때만)
# ============================================================================
if num_texts == 2:
    st.subheader("📐 벡터 표현 및 유사도 계산 과정")
    
    with st.expander("벡터 표현 세부정보 보기", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.write("**단어별 빈도 분석 (문장 A)**")
            freq_df_a = pd.DataFrame(list(all_freqs['A'].items()), columns=['단어', '빈도'])
            freq_df_a = freq_df_a.sort_values('빈도', ascending=False)
            st.dataframe(freq_df_a, use_container_width=True)
        with col2:
            st.write("**단어별 빈도 분석 (문장 B)**")
            freq_df_b = pd.DataFrame(list(all_freqs['B'].items()), columns=['단어', '빈도'])
            freq_df_b = freq_df_b.sort_values('빈도', ascending=False)
            st.dataframe(freq_df_b, use_container_width=True)

# ============================================================================
# 6. 감성 분석 섹션
# ============================================================================
st.header("4️⃣ 감성 분석")

if num_texts == 2:
    # 2개 문장 상세 분석
    sent_a, polar_a, subj_a = sentiment_analysis(texts['A'])
    sent_b, polar_b, subj_b = sentiment_analysis(texts['B'])
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("문장 A의 감성")
        st.write(f"**원문:** {texts['A']}")
        st.write(f"**감성:** {sent_a}")
        st.write(f"**극성도:** {polar_a:.3f} (범위: -1 ~ 1)")
        st.write(f"**주관도:** {subj_a:.3f} (범위: 0 ~ 1)")
        st.progress(max(0, min(1, (polar_a + 1) / 2)), text="극성도")
    
    with col2:
        st.subheader("문장 B의 감성")
        st.write(f"**원문:** {texts['B']}")
        st.write(f"**감성:** {sent_b}")
        st.write(f"**극성도:** {polar_b:.3f} (범위: -1 ~ 1)")
        st.write(f"**주관도:** {subj_b:.3f} (범위: 0 ~ 1)")
        st.progress(max(0, min(1, (polar_b + 1) / 2)), text="극성도")
    
    # 감성 비교 차트
    st.subheader("📊 감성 비교")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    # 극성도 비교
    polars = [polar_a, polar_b]
    labels = ['문장 A', '문장 B']
    colors_sent = ['#FF6B6B' if p < 0 else '#4ECDC4' for p in polars]
    
    bars = ax1.bar(labels, polars, color=colors_sent, alpha=0.7, edgecolor='black', linewidth=2)
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax1.set_ylabel('극성도', fontsize=12, fontweight='bold')
    ax1.set_ylim(-1, 1)
    ax1.set_title('극성도 비교', fontsize=13, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    for i, (bar, val) in enumerate(zip(bars, polars)):
        ax1.text(i, val + 0.05 if val >= 0 else val - 0.05, f'{val:.3f}', 
                ha='center', fontweight='bold', fontsize=11)
    
    # 주관도 비교
    subjs = [subj_a, subj_b]
    ax2.bar(labels, subjs, color=['#45B7D1', '#FFB6B9'], alpha=0.7, edgecolor='black', linewidth=2)
    ax2.set_ylabel('주관도', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.set_title('주관도 비교', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    for i, val in enumerate(subjs):
        ax2.text(i, val + 0.02, f'{val:.3f}', ha='center', fontweight='bold', fontsize=11)
    
    plt.tight_layout()
    st.pyplot(fig)

else:
    # 다중 문장 감성 분석
    sentiments_data = []
    for label in text_labels:
        sentiment, polarity, subjectivity = sentiment_analysis(texts[label])
        sentiments_data.append({
            '문장': label,
            '원문': texts[label][:50] + ('...' if len(texts[label]) > 50 else ''),
            '감성': sentiment,
            '극성도': f"{polarity:.3f}",
            '주관도': f"{subjectivity:.3f}"
        })
    
    df_sentiments = pd.DataFrame(sentiments_data)
    st.dataframe(df_sentiments, use_container_width=True)
    
    # 다중 감성 차트
    polarities = [float(row['극성도']) for row in sentiments_data]
    subjectivities = [float(row['주관도']) for row in sentiments_data]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    # 극성도 그래프
    colors_sent = ['#FF6B6B' if p < 0 else '#4ECDC4' for p in polarities]
    ax1.bar(text_labels, polarities, color=colors_sent, alpha=0.7, edgecolor='black', linewidth=2)
    ax1.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
    ax1.set_ylabel('극성도', fontsize=12, fontweight='bold')
    ax1.set_ylim(-1, 1)
    ax1.set_title('극성도 비교', fontsize=13, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    for i, val in enumerate(polarities):
        ax1.text(i, val + 0.05 if val >= 0 else val - 0.05, f'{val:.3f}', 
                ha='center', fontweight='bold', fontsize=10)
    
    # 주관도 그래프
    ax2.bar(text_labels, subjectivities, color='#45B7D1', alpha=0.7, edgecolor='black', linewidth=2)
    ax2.set_ylabel('주관도', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.set_title('주관도 비교', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    for i, val in enumerate(subjectivities):
        ax2.text(i, val + 0.02, f'{val:.3f}', ha='center', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    st.pyplot(fig)

# ============================================================================
# 7. 자기평가 체크리스트
# ============================================================================
st.header("✅ 학습 성취도 확인")

with st.expander("📋 자기평가 체크리스트", expanded=False):
    st.markdown("""
    수업을 통해 다음을 학습했는지 확인해보세요.
    
    ### 1. 단어 표현
    - ☐ 텍스트를 단어로 토큰화할 수 있다.
    - ☐ 단어의 빈도를 계산할 수 있다.
    - ☐ 단어를 벡터(숫자)로 표현할 수 있다.
    
    ### 2. 자카드 유사도
    - ☐ 자카드 유사도의 정의를 설명할 수 있다.
    - ☐ 자카드 유사도 = (공통 단어 수) / (전체 단어 수) 임을 알 수 있다.
    - ☐ 두 문장의 자카드 유사도를 계산할 수 있다.
    
    ### 3. 코사인 유사도
    - ☐ 코사인 유사도는 벡터의 각도로 계산함을 알 수 있다.
    - ☐ 각도가 작을수록 유사도가 높음을 이해할 수 있다.
    - ☐ 코사인 유사도가 단어 빈도를 반영함을 알 수 있다.
    
    ### 4. 유클리드 유사도
    - ☐ 유클리드 유사도는 벡터 사이의 거리로 계산함을 알 수 있다.
    - ☐ 거리가 작을수록 유사도가 높음을 이해할 수 있다.
    - ☐ 세 가지 유사도 방식의 차이를 설명할 수 있다.
    
    ### 5. 감성 분석
    - ☐ 감성 분석의 정의를 설명할 수 있다.
    - ☐ 극성도와 주관도의 의미를 알 수 있다.
    - ☐ 감성 분석의 한계를 이해할 수 있다.
    """)

# ============================================================================
# 8. 탐구 활동 가이드
# ============================================================================
st.header("🔬 탐구 활동 가이드")

st.markdown("""
### 다음 질문들에 대해 생각해보세요:

1. **어떤 문장이 가장 유사한가?**
   - 세 가지 유사도 지표 중 어느 것이 가장 높나요?
   - 왜 지표마다 유사도 값이 다를까요?

2. **같은 주제인데 유사도가 낮은 이유는 무엇인가?**
   - 공통 단어의 개수를 확인해보세요.
   - 동의어나 유사 표현이 있나요?

3. **감성 점수와 유사도는 어떤 관계가 있는가?**
   - 감성이 비슷한 문장의 유사도는 높을까요?
   - 감성과 의미는 별개인가요?

4. **단어 선택에 따라 분석 결과는 어떻게 달라지는가?**
   - 불용어(예: "이다", "입니다")를 제거하면 어떻게 될까요?
   - 단어의 순서는 유사도에 영향을 미칠까요?

5. **코사인 유사도의 각도가 의미하는 것은?**
   - 각도가 0°에 가까울수록 의미상 가깝다는 뜻입니다.
   - 벡터의 크기가 아닌 방향만 비교한다는 의미를 이해해 봅시다.
""")

# ============================================================================
# 9. 개념 정리 섹션
# ============================================================================
st.header("📚 개념 정리")

concept_tabs = st.tabs(["자카드 유사도", "코사인 유사도", "유클리드 유사도", "감성 분석", "벡터와 각도"])

with concept_tabs[0]:
    st.markdown("""
    ### 자카드 유사도 (Jaccard Similarity)
    
    **정의:** 두 집합의 교집합 원소 개수를 합집합 원소 개수로 나눈 값
    
    ---
    
    #### 📐 수학 공식
    
    $$J(A, B) = \\frac{|A \\cap B|}{|A \\cup B|}$$
    
    여기서:
    - $|A \\cap B|$ = 두 집합의 공통 원소 개수
    - $|A \\cup B|$ = 두 집합의 전체 원소 개수
    
    ---
    
    **범위:** 0 ~ 1 (1에 가까울수록 유사)
    
    **특징:**
    - 단어의 출현 빈도를 무시하고 순수 포함 여부만 고려
    - 집합 이론에 기반
    - 단어가 있는지 없는지만 판단
    
    **장점:** 직관적이고 이해하기 쉬움
    
    **단점:** 문장의 길이 차이를 반영하지 못함, 단어 빈도 미반영
    
    ---
    
    **예시:**
    ```
    문장 A: {인공, 지능, 미래, 기술}
    문장 B: {인공, 지능, 현재, 핵심, 기술}
    
    교집합: {인공, 지능, 기술} = 3개
    합집합: {인공, 지능, 미래, 기술, 현재, 핵심} = 6개
    
    자카드 유사도 = 3 ÷ 6 = 0.5
    ```
    """)

with concept_tabs[1]:
    st.markdown("""
    ### 코사인 유사도 (Cosine Similarity)
    
    **정의:** 두 벡터가 이루는 각도를 이용하여 유사성을 계산합니다.
    
    ---
    
    #### 📐 각도와 유사도의 관계
    
    | 각도 | 코사인값 | 유사도 | 의미 |
    |------|---------|--------|------|
    | 0° | cos(0°) = 1 | **1** | 완전히 유사 ✅ |
    | 45° | cos(45°) ≈ 0.71 | **0.71** | 상당히 유사 |
    | 90° | cos(90°) = 0 | **0** | 무관함 |
    | 135° | cos(135°) ≈ -0.71 | **-0.71** | 상당히 다름 |
    | 180° | cos(180°) = -1 | **-1** | 완전히 다름 ❌ |
    
    ---
    
    **범위:** -1 ~ 1 (1에 가까울수록 유사)
    
    **특징:**
    - 각도가 작을수록 (0°에 가까울수록) 유사도가 높음
    - 벡터의 **방향**만 비교 (크기는 무시)
    - 단어의 빈도를 반영
    
    **장점:** 
    - 단어의 빈도를 반영
    - 문장의 길이 차이에 영향을 적게 받음
    - 자연어 처리에서 가장 많이 사용됨
    - 직관적인 각도 개념
    
    **단점:** 공통 단어가 없으면 0이 됨
    
    ---
    
    ### 🎯 실생활 비유
    - 두 물체가 **같은 방향**을 가리킴 → 의견 같음 → 유사도 높음 ✨
    - 두 물체가 **서로 다른 방향**을 가리킴 → 의견 다름 → 유사도 낮음
    """)

with concept_tabs[2]:
    st.markdown("""
    ### 유클리드 유사도 (Euclidean Similarity)
    
    **정의:** 두 벡터 간의 거리를 이용한 유사도
    
    ---
    
    #### 📐 수학 공식
    
    **유클리드 거리:**
    
    $$d(A, B) = \\sqrt{\\sum_{i=1}^{n}(A_i - B_i)^2}$$
    
    **유클리드 유사도 (거리 → 유사도 변환):**
    
    $$\\text{Similarity} = \\frac{1}{1 + d(A, B)}$$
    
    여기서:
    - $A_i, B_i$ = 벡터의 각 성분
    - $n$ = 벡터의 차원(단어 개수)
    
    ---
    
    **범위:** 0 ~ 1 (1에 가까울수록 유사)
    
    **특징:**
    - 거리가 작을수록 유사
    - 벡터의 **크기와 방향** 모두 고려
    - 직관적인 거리 개념
    
    **장점:** 직관적이고 이해하기 쉬움
    
    **단점:** 
    - 문장의 길이에 크게 영향을 받음
    - 긴 문장이 항상 먼 거리로 계산됨
    - 정규화 필요
    
    ---
    
    **예시:**
    ```
    문장 A 벡터: [1, 1, 0]
    문장 B 벡터: [1, 0, 1]
    
    거리 = √((1-1)² + (1-0)² + (0-1)²)
         = √(0 + 1 + 1)
         = √2 ≈ 1.41
    
    유사도 = 1 ÷ (1 + 1.41) = 0.41
    ```
    """)

with concept_tabs[3]:
    st.markdown("""
    ### 감성 분석 (Sentiment Analysis)
    
    **정의:** 텍스트가 표현하는 감정(긍정/중립/부정)을 자동으로 분류
    
    **극성도 (Polarity):** 
    - -1 ~ -0.15: 부정적 감정 😞
    - -0.15 ~ 0.15: 중립 😐
    - 0.15 ~ 1: 긍정적 감정 😊
    
    **주관도 (Subjectivity):** 
    - 0에 가까움: 객관적 (사실 위주)
    - 1에 가까움: 주관적 (의견/감정 위주)
    
    **한국어 감성 분석 방식:**
    - 한글 감정사전 기반 분석 (70%)
    - TextBlob 영문 분석 보조 (30%)
    - 형태소 분석으로 정확도 향상
    
    **⚠️ 감성 분석의 한계:**
    - 문맥에 따라 결과가 달라질 수 있습니다.
    - 비꼬은 표현(\"정말 좋네...\" → 부정)은 오분류될 수 있습니다.
    - 감정사전에 없는 신조어는 감지 불가능합니다.
    - **분석 결과는 참고용이며, 정확한 해석은 사람의 판단이 필요합니다.**
    
    **활용:**
    - 영화/상품 리뷰 분석
    - 고객 의견 분석
    - 뉴스 감정 분석
    - SNS 여론 조사
    """)

with concept_tabs[4]:
    st.markdown("""
    ### 벡터와 각도의 직관적 이해
    
    **벡터란?**
    - 문장의 단어 정보를 숫자로 표현한 것
    - 각 단어의 출현 빈도가 벡터의 성분
    - 예: [인공지능, 기술, 미래] = [1, 1, 1]
    
    **각도의 의미**
    - 두 벡터가 가리키는 **방향**의 차이
    - 같은 방향 = 유사한 내용
    - 수직 = 무관한 내용
    - 반대방향 = 대립되는 내용
    
    **크기 vs 방향**
    | 항목 | 자카드 | 코사인 | 유클리드 |
    |------|--------|--------|----------|
    | **벡터 크기** | ✗ | ✗ | ○ |
    | **벡터 방향** | ✗ | ○ | ○ |
    | **단어 빈도** | ✗ | ○ | ○ |
    | **문장 길이 영향** | 중간 | 적음 | 큼 |
    
    **시각화 해석**
    - 2D 벡터 공간: 화살표의 각도와 길이 확인
    - 극좌표 그래프: 두 벡터 사이의 각도가 유사도 결정
    """)

st.markdown("---")
st.markdown("<p style='text-align: center; color: gray;'>인공지능 수학 교실 | 텍스트 데이터 분석 학습 도구 (v2.1)</p>", 
            unsafe_allow_html=True)

# ============================================================================
# 10. 감성 분석 한계 공지
# ============================================================================
if num_texts == 2:
    with st.expander("💡 감성 분석 결과 해석 시 주의사항", expanded=False):
        st.warning("""
        **감성 분석은 100% 정확하지 않습니다.**
        
        1️⃣ **비꼬은 표현 오류**
           - \"정말 좋네...\" → 실제는 부정이지만 긍정으로 인식할 수 있음
           - \"이것도 못해?\" → 부정 표현으로 인식 가능
        
        2️⃣ **문맥의 중요성**
           - \"사람들이 죽었다.\" (게임에서) → 부정으로 오분류 가능
           - \"놀라웠다\" → 긍정/부정 모두 가능
        
        3️⃣ **감정사전 한계**
           - 신조어(\"꿀잼\", \"존잘\")는 감지 불가능
           - 비표준 표현은 분석 어려움
        
        4️⃣ **복합 감정**
           - \"슬프지만 아름답다\" → 혼합된 감정 구분 불가
        
        ✅ **따라서 감성 분석 결과는 참고용이며, 정확한 해석은 사람의 판단이 필요합니다.**
        """)