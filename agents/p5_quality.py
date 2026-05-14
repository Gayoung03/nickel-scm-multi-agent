# agents/p5_quality.py
# quality_manager.py의 모든 로직을 통합한 품질 관리 에이전트
import os
import streamlit as st
import datetime
import pandas as pd
import altair as alt
from dotenv import load_dotenv
from openai import OpenAI
import json
from pypdf import PdfReader

# p7(재고 에이전트)의 재고 입고/초기화 함수 사용 (품질 합격 시 재고 반영)
from agents.p7_inventory import process_inbound, load_or_create_inventory_db

# --- 환경 설정 ---
try:
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    _project_root = os.path.abspath(os.path.join(_script_dir, os.pardir))
    load_dotenv(dotenv_path=os.path.join(_project_root, '.env'))
except Exception:
    _project_root = os.getcwd()

API_KEY = os.getenv("OPENAI_API_KEY")
_client = OpenAI(api_key=API_KEY) if API_KEY else None

# --- 품질 DB 상수 ---
DB_FILE = os.path.join(_project_root, 'data', 'quality_db.csv')
COLUMNS = [
    '날짜', '공급사명', 'Lot No', '수량',
    'coa_ni', 'coa_moisture', 'coa_fe', 'coa_s', 'coa_p',
    'actual_ni', 'actual_moisture', 'actual_fe', 'actual_s', 'actual_p',
    '판정', '비고'
]
SPECS = {
    'ni': {'label': '니켈'},
    'moisture': {'label': '수분'},
    'fe': {'label': '철'},
    's': {'label': '황'},
    'p': {'label': '인'}
}

# ===========================================================
# 품질 DB 함수 (구 quality_manager.py)
# ===========================================================

def load_or_create_db():
    """품질 데이터베이스 파일을 로드하거나 없으면 새로 생성합니다."""
    if not os.path.exists(DB_FILE):
        os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
        pd.DataFrame(columns=COLUMNS).to_csv(DB_FILE, index=False, encoding='utf-8-sig')
    return pd.read_csv(DB_FILE)


def extract_data_from_pdf(pdf_file):
    """pypdf로 PDF 텍스트를 추출하고, OpenAI API를 이용해 주요 정보를 JSON으로 파싱합니다."""
    if not _client:
        raise ConnectionError("OpenAI API 키가 설정되지 않았습니다.")
    response_content = ""
    try:
        reader = PdfReader(pdf_file)
        text = "".join(page.extract_text() or "" for page in reader.pages)
        if not text.strip():
            return None, "PDF에서 텍스트를 추출할 수 없습니다. (내용이 없거나 이미지 파일일 수 있습니다)"

        prompt = f"다음 텍스트에서 공급사(supplier), Lot 번호(lot_no), 총 중량(quantity), 니켈(ni), 수분(moisture), 철(fe), 황(s), 인(p) 값을 JSON으로 추출해줘.\n- 규칙: 숫자만 추출하고 단위(%)는 제거. 찾을 수 없으면 null.\n- 텍스트: {text[:4000]}\n- JSON 출력:"
        response = _client.chat.completions.create(
            model="gpt-3.5-turbo",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are a helpful assistant designed to output JSON."},
                {"role": "user", "content": prompt}
            ]
        )
        response_content = response.choices[0].message.content
        return json.loads(response_content), "추출 성공"
    except json.JSONDecodeError as je:
        return None, f"AI 모델이 유효한 JSON을 반환하지 않았습니다. 응답: {response_content}"
    except Exception as e:
        return None, f"PDF 처리 중 오류 발생: {e}"


def assess_and_save_quality(date, supplier, lot_no, quantity, coa_values, actual_values):
    """
    실측값(actual)과 COA 값을 비교하여 품질을 평가하고 결과를 CSV에 저장합니다.
    - 니켈(Ni): 실측 >= COA 이어야 합격
    - 그 외(수분, Fe, S, P): 실측 <= COA 이어야 합격
    """
    final_status = "합격"
    remarks = []
    component_labels = {key: spec['label'] for key, spec in SPECS.items()}

    ni_actual = actual_values.get('ni')
    ni_coa = coa_values.get('ni')
    if ni_actual is not None and ni_coa is not None:
        if ni_actual < ni_coa:
            final_status = "불합격"
            remarks.append(f"{component_labels.get('ni', '니켈')} 데이터 신뢰성 위반")

    for item in ['moisture', 'fe', 's', 'p']:
        actual = actual_values.get(item)
        coa = coa_values.get(item)
        if actual is not None and coa is not None:
            if actual > coa:
                final_status = "불합격"
                remarks.append(f"{component_labels.get(item, item)} 데이터 신뢰성 위반")

    final_remark = ", ".join(remarks) if remarks else "정상"
    new_record_data = {
        '날짜': [date.strftime('%Y-%m-%d')],
        '공급사명': [supplier],
        'Lot No': [lot_no],
        '수량': [quantity],
        **{f'coa_{k}': [v] for k, v in coa_values.items()},
        **{f'actual_{k}': [v] for k, v in actual_values.items()},
        '판정': [final_status],
        '비고': [final_remark]
    }
    df_new = pd.DataFrame(new_record_data, columns=COLUMNS)
    df_new.to_csv(DB_FILE, mode='a', header=False, index=False, encoding='utf-8-sig')
    return {'status': final_status, 'remark': final_remark, 'quantity': quantity}


def get_supplier_risk_and_stage(supplier):
    """공급사의 '연속' 불량 이력을 추적하여 SRM 단계와 조치를 반환합니다."""
    df = load_or_create_db()
    s_history = df[df['공급사명'] == supplier].sort_values(by='날짜', ascending=False)

    if s_history.empty or s_history.iloc[0]['판정'] == '합격':
        return {'stage': 0, 'status': '안전(Safe)', 'action': '정상 거래'}

    consecutive_failures = 0
    for _, row in s_history.iterrows():
        if row['판정'] == '불합격':
            consecutive_failures += 1
        else:
            break

    if consecutive_failures >= 3:
        return {'stage': 3, 'status': '비상(Critical)', 'action': 'New Business Hold (신규 수주 금지 및 거래 중단)'}
    elif consecutive_failures == 2:
        return {'stage': 2, 'status': '경고(Warning)', 'action': '현장 실사(Audit) 통보 및 페널티 부여'}
    elif consecutive_failures == 1:
        return {'stage': 1, 'status': '주의(Caution)', 'action': 'SCAR(시정조치요구서) 발송'}
    return {'stage': 0, 'status': '안전(Safe)', 'action': '정상 거래'}


def generate_action_email(supplier, lot_no, stage, details):
    """SRM 단계(Stage)에 따라 각기 다른 AI 메일/보고서를 생성합니다."""
    if not _client:
        return "OpenAI API 키가 설정되지 않았습니다."
    prompts = {
        1: {"recipient": f"{supplier} 담당자", "title": f"품질 불량 관련 시정조치요구서(SCAR) 발행 건 (Lot No: {lot_no})", "body": f"상세 내용:\n{details}\n\n상기 Lot에 대한 즉각적인 반품 조치 및 원인 분석 보고서(5-Why 등) 제출을 요청합니다."},
        2: {"recipient": f"{supplier} 품질팀장", "title": f"[긴급] 반복적인 품질 불량 발생 및 현장 실사 통보 건 (Lot No: {lot_no})", "body": f"상세 내용:\n{details}\n\n동일 유형의 품질 문제가 재발함에 따라, 귀사 공급망 관리 시스템에 대한 심각한 우려를 표합니다. 2주 내 당사 품질팀의 현장 실사가 있을 예정임을 공식 통보합니다."},
        3: {"recipient": "내부 경영진", "title": f"공급사 '{supplier}'에 대한 거래 중단(Stop Deal) 심의 안건", "body": f"상세 내용:\n{details}\n\n해당 공급사는 3회 연속 중대 품질 문제를 야기하여 공급망에 심각한 리스크를 초래하고 있습니다."}
    }
    if stage not in prompts:
        return "잘못된 단계입니다."
    info = prompts[stage]
    prompt = f"수신자: {info['recipient']}\n제목: {info['title']}\n\n위 정보를 바탕으로, 매우 전문적이고 상황에 맞는 공식적인 톤앤매너의 문서를 한국어로 작성해줘.\n\n{info['body']}"
    return _client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    ).choices[0].message.content


def get_unique_suppliers():
    return load_or_create_db()['공급사명'].unique().tolist()


def generate_inbound_approval_message(supplier, lot_no, assessment_result):
    """품질 검사 결과에 따라 입고 승인 메시지를 생성합니다."""
    if assessment_result['status'] == '합격':
        if not _client:
            return f"✅ [입고 승인] 공급처: {supplier} (LOT: {lot_no}) 품질 검사 합격."
        prompt = f"공급처 '{supplier}'의 LOT 번호 '{lot_no}'에 대한 품질 검사가 '합격'으로 최종 판정되었습니다. 물류 및 창고 담당자가 즉시 '입고(Inbound)' 처리를 진행하도록 명확하고 친절한 알림 메시지를 이모지를 사용하여 작성해주세요."
        try:
            response = _client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "system", "content": "You are a helpful assistant creating clear notifications for a warehouse management system."}, {"role": "user", "content": prompt}],
                temperature=0.5, max_tokens=200
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"⚠️ GPT 호출 중 오류: {e}\n✅ [입고 승인] 공급처: {supplier} (LOT: {lot_no}) 품질 검사 합격."
    else:
        return "⛔ [입고 보류] 품질 부적합 판정으로 입고 불가"


# ===========================================================
# Helper
# ===========================================================
def to_float(value):
    if value is None:
        return 0.0
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0


# ===========================================================
# 🔹 Streamlit 페이지 함수
# ===========================================================
def page5():
    """품질 관리 페이지를 렌더링합니다."""
    if 'pdf_data' not in st.session_state: st.session_state.pdf_data = None
    if 'inspection_result' not in st.session_state: st.session_state.inspection_result = None
    if 'srm_status' not in st.session_state: st.session_state.srm_status = None
    if 'history_df' not in st.session_state: st.session_state.history_df = None

    st.header("5. 품질 관리")

    tab_choice = st.radio(
        "작업 선택", ["📝 신규 품질 검사", "📊 이력 조회 및 분석"],
        horizontal=True, key="quality_tab_choice", label_visibility="collapsed"
    )

    if tab_choice == "📝 신규 품질 검사":
        st.subheader("1. 공급사 성적서(COA) 자동 분석")
        uploaded_file = st.file_uploader("PDF 형식의 성적서를 업로드하세요.", type="pdf", key="quality_uploader")
        if uploaded_file:
            with st.spinner("PDF를 읽고 AI가 데이터를 추출하는 중입니다..."):
                data, msg = extract_data_from_pdf(uploaded_file)
                if data:
                    st.session_state.pdf_data = data
                    st.success(f"데이터 추출 성공! (공급사: {data.get('supplier')}, Lot: {data.get('lot_no')})")
                    st.rerun()
                else:
                    st.error(f"추출 실패: {msg}")

        st.subheader("2. 품질 데이터 검증")
        pdf_data = st.session_state.get('pdf_data') or {}
        with st.form("inspection_form"):
            c1, c2, c3 = st.columns(3)
            supplier = c1.text_input("공급사명", value=pdf_data.get('supplier', ''))
            lot_no = c2.text_input("Lot No.", value=pdf_data.get('lot_no', ''))
            quantity = c3.number_input("입고 수량 (kg)", value=to_float(pdf_data.get('quantity')), format="%.2f")
            date = st.date_input("검사 날짜", datetime.date.today())
            st.divider()
            st.markdown("**품질 항목별 수치 입력 (COA vs 실측)**")

            items_to_display = ['ni', 'moisture', 'fe', 's', 'p']
            columns = st.columns(len(items_to_display))
            coa_values, actual_values = {}, {}
            for col, item in zip(columns, items_to_display):
                with col:
                    if item in SPECS:
                        st.info(f"{SPECS[item]['label']} ({item.upper()})")
                        coa_value = to_float(pdf_data.get(item))
                        coa_values[item] = col.number_input("COA", value=coa_value, key=f"coa_{item}", format="%.4f")
                        actual_values[item] = col.number_input("실측", value=coa_value, key=f"actual_{item}", format="%.4f")

            submitted = st.form_submit_button("검사 실행", type="primary", use_container_width=True)

        if submitted:
            if not supplier or not lot_no:
                st.warning("공급사명과 Lot No.를 입력해야 합니다.")
            else:
                with st.spinner("품질 기준 평가 및 SRM 분석 중..."):
                    result = assess_and_save_quality(date, supplier, lot_no, quantity, coa_values, actual_values)
                    st.session_state.inspection_result = result
                    st.session_state.last_inputs = {'date': date, 'supplier': supplier, 'lot_no': lot_no, 'quantity': quantity, 'remark': result.get('remark')}
                    srm_status = get_supplier_risk_and_stage(supplier)
                    st.session_state.srm_status = srm_status

                    st.session_state["quality_status"] = {
                        "inspection_result": "pass" if result['status'] == "합격" else "fail",
                        "risk_reason": result.get('remark', 'N/A'),
                        "lot_no": lot_no, "supplier": supplier,
                        "quantity": quantity, "date": date.strftime('%Y-%m-%d')
                    }
                    st.rerun()

        if 'inspection_result' in st.session_state and st.session_state.inspection_result:
            result = st.session_state.inspection_result
            srm = st.session_state.srm_status
            inputs = st.session_state.last_inputs

            st.subheader("3. 판정 결과 및 조치")
            if result['status'] == "합격":
                st.success(f"**판정: {result['status']}** ({inputs['remark']})")
                st.metric(label=f"'{inputs['supplier']}' SRM 등급", value=srm['status'])
                with st.spinner("재고 관리 시스템에 입고 기록 중..."):
                    inbound_msg = process_inbound(inputs['date'], inputs['supplier'], inputs['quantity'], inputs['lot_no'])
                    st.success(f"✅ {inbound_msg}: Lot No '{inputs['lot_no']}'({inputs['quantity']}kg)가 재고에 추가되었습니다.")
            else:
                st.error(f"**판정: {result['status']}** (사유: {inputs['remark']})")
                st.warning(f"**SRM 단계: {srm['stage']}단계 - {srm['status']}**")
                st.info(f"**권고 조치:** {srm['action']}")
                if srm.get('stage', 0) > 0:
                    with st.spinner("AI가 조치 이메일 초안을 생성 중입니다..."):
                        email_draft = generate_action_email(inputs['supplier'], inputs['lot_no'], srm['stage'], inputs['remark'])
                        with st.expander("✍️ AI 추천 이메일 초안 보기"):
                            st.text_area("이메일 내용", email_draft, height=300)
                            st.button("복사하기", key=f"copy_{inputs['lot_no']}")

            st.divider()
            st.subheader("🚚 물류팀 알림")
            inbound_message = generate_inbound_approval_message(inputs['supplier'], inputs['lot_no'], result)
            if "⛔" in inbound_message:
                st.warning(inbound_message)
            else:
                st.info(f"📦 AI 생성 입고 승인 메시지:\n{inbound_message}")
            del st.session_state.inspection_result, st.session_state.srm_status, st.session_state.last_inputs

    elif tab_choice == "📊 이력 조회 및 분석":
        st.subheader("검사 이력 조회 및 분석")
        with st.form("history_filter_form"):
            c1, c2 = st.columns([1, 1])
            today = datetime.date.today()
            start_date = c1.date_input("시작일", today - datetime.timedelta(days=30))
            end_date = c2.date_input("종료일", today)
            suppliers = ["전체"] + get_unique_suppliers()
            selected_supplier = st.selectbox("공급사 선택", suppliers)
            search_clicked = st.form_submit_button("조회하기", type="primary", use_container_width=True)

        if search_clicked:
            df = load_or_create_db()
            df['날짜'] = pd.to_datetime(df['날짜']).dt.date
            mask = (df['날짜'] >= start_date) & (df['날짜'] <= end_date)
            if selected_supplier != "전체":
                mask &= (df['공급사명'] == selected_supplier)
            filtered_df = df[mask]
            if filtered_df.empty:
                st.session_state.history_df = None
                st.warning("선택한 조건에 해당하는 데이터가 없습니다.")
            else:
                st.session_state.history_df = filtered_df

        if st.session_state.history_df is not None:
            filtered_df = st.session_state.history_df
            st.success(f"총 {len(filtered_df)}건의 검사 이력이 조회되었습니다.")
            pass_count = filtered_df[filtered_df['판정'] == '합격'].shape[0]
            fail_count = filtered_df[filtered_df['판정'] == '불합격'].shape[0]
            m1, m2 = st.columns(2)
            m1.metric("✅ 합격 건수", f"{pass_count} 건")
            m2.metric("❌ 불합격 건수", f"{fail_count} 건")

            display_cols = ['날짜', '공급사명', 'Lot No', '판정', '비고', '수량', 'actual_ni', 'actual_moisture', 'actual_fe', 'actual_s', 'actual_p']
            existing_display_cols = [col for col in display_cols if col in filtered_df.columns]
            df_display = filtered_df[existing_display_cols].copy()
            rename_map = {'공급사명': '공급사', 'Lot No': 'Lot', '비고': '사유', '수량': '수량(kg)', 'actual_ni': 'Ni(%)', 'actual_moisture': '수분(%)', 'actual_fe': 'Fe(%)', 'actual_s': 'S(%)', 'actual_p': 'P(%)'}
            df_display.rename(columns={k: v for k, v in rename_map.items() if k in df_display.columns}, inplace=True)
            event = st.dataframe(df_display, key="history_table", on_select="rerun", selection_mode="single-row", width='stretch')

            if event.selection.rows:
                selected_index = event.selection.rows[0]
                original_index = df_display.index[selected_index]
                selected_row = filtered_df.loc[original_index]
                with st.expander(f"🔍 상세 정보 (Lot: {selected_row['Lot No']})", expanded=True):
                    items = ['ni', 'moisture', 'fe', 's', 'p']
                    details_data = {
                        "품질 항목": [SPECS.get(item, {}).get('label', item.upper()) for item in items],
                        "COA 값": [selected_row.get(f'coa_{item}') for item in items],
                        "실측 값": [selected_row.get(f'actual_{item}') for item in items]
                    }
                    details_df = pd.DataFrame(details_data)
                    try:
                        details_df['차이 (실측-COA)'] = pd.to_numeric(details_df['실측 값'], errors='coerce') - pd.to_numeric(details_df['COA 값'], errors='coerce')
                    except (TypeError, ValueError):
                        details_df['차이 (실측-COA)'] = None
                    def highlight_diff(val):
                        if pd.isna(val): return ''
                        return f'color: {"red" if val > 0.0001 else "green" if val < -0.0001 else "gray"}'
                    st.dataframe(details_df.style.applymap(highlight_diff, subset=['차이 (실측-COA)']).format({'COA 값': '{:.4f}', '실측 값': '{:.4f}', '차이 (실측-COA)': '{:+.4f}'}), width='stretch')

            st.subheader("주요 항목 변화 추이")
            base = alt.Chart(filtered_df).encode(alt.X('날짜:T', axis=alt.Axis(title='날짜', format='%Y-%m-%d')))
            quality_base = base.transform_fold(['actual_ni', 'actual_moisture', 'actual_fe', 'actual_s', 'actual_p'], as_=['key', 'value'])
            quality_lines = quality_base.mark_line(opacity=0.5).encode(alt.Y('value:Q', title='품질 수치', scale=alt.Scale(zero=False)), color=alt.Color('key:N', title='품질 항목'))
            quality_points = quality_base.mark_point(size=80, filled=True, stroke='white', strokeWidth=1).encode(alt.Y('value:Q'), color=alt.Color('판정:N', title="판정 결과", scale=alt.Scale(domain=['합격', '불합격'], range=['#2ca02c', '#d62728'])))
            quantity_bars = base.mark_bar(size=10, opacity=0.3).encode(alt.Y('수량:Q', axis=alt.Axis(title='수량 (kg)', titleColor='#5276A7')))
            final_chart = alt.layer(quantity_bars, quality_lines, quality_points).resolve_scale(y='independent').interactive()
            st.altair_chart(final_chart, use_container_width=True)


# ===========================================================
# 🔹 p8_agent가 호출할 실행 전용 함수
# ===========================================================
def run_p5_quality(state: dict) -> dict:
    """p8_agent를 위한 공급사 품질 리스크 분석 실행 함수"""
    try:
        p1_plan = state.get('p1_plan', {})
        supplier = p1_plan.get('supplier', None)
        if not supplier:
            return {"status": "skipped", "error": "분석할 공급사 정보가 지정되지 않았습니다."}

        load_or_create_db()
        srm_status = get_supplier_risk_and_stage(supplier)

        return {
            "supplier": supplier,
            "status": srm_status.get('status'),
            "stage": srm_status.get('stage'),
            "action": srm_status.get('action')
        }
    except Exception as e:
        return {"error": f"p5 실행 중 예외 발생: {str(e)}"}


# --- 초기화 ---
load_or_create_db()
load_or_create_inventory_db()