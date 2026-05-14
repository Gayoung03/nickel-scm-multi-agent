import pandas as pd
import streamlit as st

# customs 모듈 직접 import (sys.path 조작 제거)
from agents.customs.data_loader import load_tariff_data
from agents.customs.chroma_builder import build_chroma, get_chroma_client, COLLECTION_NAME
from agents.customs.rag_engine import get_rag_engine


def page3():
    """3. 수입 통관 준비 – 금속류 관세/HS 조회 + AI 통관 Q&A"""

    # -----------------------------------------------------------
    # 1) 세션 상태 기본값
    # -----------------------------------------------------------
    if "p3_tariff_df" not in st.session_state:
        st.session_state.p3_tariff_df = pd.DataFrame()
    if "p3_db_ready" not in st.session_state:
        st.session_state.p3_db_ready = False
    if "p3_rag_engine" not in st.session_state:
        st.session_state.p3_rag_engine = None
    if "p3_last_result" not in st.session_state:
        st.session_state.p3_last_result = None
    if "p3_question" not in st.session_state:
        st.session_state.p3_question = ""

    # -----------------------------------------------------------
    # 2) 데이터 및 Chroma 초기화 함수
    # -----------------------------------------------------------

    @st.cache_data
    def initialize_data_p3():
        df = load_tariff_data()
        st.session_state.p3_tariff_df = df
        return df

    @st.cache_resource
    def initialize_chromadb_p3(force_rebuild: bool = False):
        client = get_chroma_client()
        existing = [c.name for c in client.list_collections()]
        if COLLECTION_NAME not in existing or force_rebuild:
            with st.spinner("📦 Chroma DB 구축 중입니다..."):
                try:
                    build_chroma(force_rebuild=True)
                except TypeError:
                    build_chroma()
            st.success("✅ Chroma DB 구축 완료!")
        st.session_state.p3_db_ready = True
        return True

    @st.cache_resource
    def initialize_rag_engine_p3(df):
        """df + collection → RAG 엔진 생성"""
        if not st.session_state.get("p3_db_ready", False):
            return None
        client = get_chroma_client()
        collection = client.get_collection(COLLECTION_NAME)
        engine = get_rag_engine(df, collection)
        st.session_state.p3_rag_engine = engine
        return engine

    # 실제 초기화 실행
    df = initialize_data_p3()
    if not df.empty:
        initialize_chromadb_p3()
        initialize_rag_engine_p3(df)

    # -----------------------------------------------------------
    # 3) 사이드바 – DB 새로고침
    # -----------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ 관리 메뉴")
        if st.button("데이터 / DB 새로고침"):
            st.info("🔄 ChromaDB 및 캐시를 재설정합니다...")
            try:
                client = get_chroma_client()
                try:
                    client.reset()
                except Exception:
                    pass
            except Exception:
                pass

            st.cache_data.clear()
            st.cache_resource.clear()

            for key in list(st.session_state.keys()):
                if key.startswith("p3_"):
                    del st.session_state[key]

            st.success("완료! 페이지를 새로고침합니다.")
            st.rerun()

    # -----------------------------------------------------------
    # 4) UI 탭 구성
    # -----------------------------------------------------------
    tab1, tab2 = st.tabs(["📑 관세율표 조회", "🤖 AI 통관 Q&A"])

    # -----------------------------------------------------------
    # TAB 1 – 관세율표 조회
    # -----------------------------------------------------------
    with tab1:
        st.header("📑 금속류 관세 · HS 코드 조회")

        if st.session_state.p3_tariff_df.empty:
            st.warning("데이터가 없습니다. data/clean_tariff_metals.csv 파일을 확인하세요.")
        else:
            df = st.session_state.p3_tariff_df.copy()

            col1, col2, col3 = st.columns([1, 1, 2])
            with col1:
                countries = ["전체"] + sorted(df["country"].dropna().unique().tolist())
                selected_country = st.selectbox("국가", countries, key="p3_selected_country")
            with col2:
                hs_code_query = st.text_input("HS CODE 검색", placeholder="예: 2601")
            with col3:
                product_query = st.text_input("품목명 검색(desc)", placeholder="예: iron / nickel")

            if selected_country != "전체":
                df = df[df["country"] == selected_country]
            if hs_code_query:
                df = df[df["hs_code"].astype(str).str.startswith(hs_code_query)]
            if product_query:
                for token in product_query.split():
                    df = df[df["desc"].str.contains(token, case=False, na=False)]

            st.subheader(f"📊 조회 결과: {len(df)}건")
            if not df.empty:
                st.dataframe(df[["country", "hs_code", "desc", "mfn_rate"]], use_container_width=True)
            else:
                st.info("조건에 맞는 결과가 없습니다.")

    # -----------------------------------------------------------
    # TAB 2 – AI 통관 Q&A
    # -----------------------------------------------------------
    with tab2:
        st.header("🤖 AI 통관 Q&A")
        st.markdown(
            """
            ### 🔍 이 Q&A는 무엇을 할 수 있나요?
            - **RAG 검색**: 각국 금속류 관세 데이터를 기반으로 최적의 정보를 찾아드립니다.
            - **Hybrid Search**: 키워드 + 벡터 검색을 결합하여 정확도를 높였습니다.
            - **ToolCall**
                - `TOOL_SEARCH_TARIFF`: 국가 + 품목 기반 MFN 관세 자동 조회
                - `TOOL_CALCULATE`: CIF + 세율 기반 관세 계산
            """
        )

        if st.session_state.p3_rag_engine is None:
            st.warning("RAG 엔진이 아직 준비되지 않았습니다.")
        else:
            st.info(
                """
                **👍 추천 질문 예시**
                - "일본에서 니켈(nickel) 수입 시 MFN 관세율은 몇 %인가요?"
                - "미국으로 철광석(iron ore)을 수출할 때 적용될 HS Code와 MFN 세율을 알려줘."
                - "과세가격이 30,000달러이고 MFN 세율이 8%일 때, 예상 관세액은?"
                - "HS Code 2604.00 품목은 뭐야?"
                """
            )

            col1, col2, col3 = st.columns(3)
            with col3:
                if st.button("💰 계산 toolcall"):
                    st.session_state.p3_question = "MFN 10%에 CIF 20000달러면 관세 얼마나 나와?"

            question = st.text_area(
                "질문 입력",
                value=st.session_state.get("p3_question", ""),
                height=90,
                placeholder="예: 일본에서 nickel 수입 시 MFN 세율은?",
            )

            if st.button("질문하기", type="primary"):
                if not question.strip():
                    st.warning("질문을 입력하세요.")
                else:
                    with st.spinner("AI 답변 생성 중…"):
                        result = st.session_state.p3_rag_engine.generate_answer(question)
                    st.session_state.p3_last_result = result

                    analysis = result.get("analysis", {})
                    mfn_rate = analysis.get('mfn_rate')
                    if mfn_rate is not None:
                        try:
                            mfn_rate_float = float(mfn_rate)
                            risk_level = "high" if mfn_rate_float > 8.0 else "medium" if mfn_rate_float > 3.0 else "low"
                            st.session_state["customs_risk"] = {
                                "mfn_rate": mfn_rate_float, "risk_level": risk_level,
                                "question": question, "answer": result.get("answer", "")
                            }
                        except (ValueError, TypeError):
                            pass

            result = st.session_state.get("p3_last_result")
            if result:
                st.markdown("---")
                st.subheader("🧠 에이전트 분석 결과")
                st.json(result.get("analysis", {}))
                st.subheader("💬 답변")
                st.markdown(result.get("answer", ""))
                st.subheader("📚 참고 데이터")
                sources = result.get("sources") or []
                if isinstance(sources, list) and sources:
                    st.dataframe(pd.DataFrame(sources))
                else:
                    st.info("참고 데이터 없음")


# -----------------------------------------------------------
# 🔹 p8_agent가 호출할 실행 전용 함수
# -----------------------------------------------------------
def _get_rag_engine_for_agent():
    """p8_agent 전용 RAG 엔진 초기화 함수 (UI 및 캐시 미사용)"""
    df = load_tariff_data()
    if df.empty:
        raise ValueError("관세 데이터를 로드하지 못했습니다.")

    client = get_chroma_client()
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME not in existing:
        print(f"ChromaDB 컬렉션({COLLECTION_NAME})이 없어 새로 구축합니다.")
        try:
            build_chroma(force_rebuild=True)
        except TypeError:
            build_chroma()

    collection = client.get_collection(COLLECTION_NAME)
    return get_rag_engine(df, collection)


def run_p3_customs(state: dict) -> dict:
    """p8_agent를 위한 통관/관세 리스크 분석 실행 함수"""
    try:
        origin_country = st.session_state.get('p3_selected_country', '중국')
        if origin_country == "전체":
            origin_country = '중국'

        rag_engine = _get_rag_engine_for_agent()
        if rag_engine is None:
            return {"error": "RAG 엔진을 초기화하지 못했습니다."}

        question = f"{origin_country}에서 니켈(nickel) 수입 시 MFN 관세율은 몇 %인가요?"
        result = rag_engine.generate_answer(question)

        analysis = result.get("analysis", {})
        mfn_rate = analysis.get('mfn_rate')
        risk_level = "low"

        if mfn_rate is not None:
            try:
                mfn_rate_float = float(mfn_rate)
                if mfn_rate_float > 8.0:
                    risk_level = "high"
                elif mfn_rate_float > 3.0:
                    risk_level = "medium"
            except (ValueError, TypeError):
                mfn_rate_float = 0.0
        else:
            mfn_rate_float = 0.0

        return {
            "mfn_rate": mfn_rate_float,
            "risk_level": risk_level,
            "answer": result.get("answer", "답변을 생성하지 못했습니다.")
        }
    except Exception as e:
        return {"error": f"p3 실행 중 예외 발생: {str(e)}"}
