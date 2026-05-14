# 🏭 AI 기반 니켈 원자재 통합 관리 시스템 (Capstone Project)

본 프로젝트는 제조업에서 핵심 원자재인 **니켈(Nickel)** 의 구매부터 통관, 재고, 품질 관리까지 전 과정을 AI(머신러닝 및 LLM)로 지원하는 **의사결정 지원 에이전트 시스템**입니다.

## 🌟 주요 기능 (8 Multi-Agents)

Streamlit을 기반으로 총 8개의 특화된 AI 에이전트가 유기적으로 작동합니다.

1. **기획 (Plan)**: 프로젝트 기본 설정 및 전반적인 가이드라인 제공
2. **구매 (Purchase)**: 
   - 머신러닝(Ridge Regression)을 활용한 **7일 후 니켈 가격 예측**
   - **SHAP**을 통한 가격 변동 원인 분석 (기술적 분석, 거시 경제 등)
   - **Naver OpenAPI** 연동을 통한 최신 뉴스 검색 및 AI 요약 인사이트 제공
3. **통관 (Customs)**: **ChromaDB + OpenAI RAG** 기술을 이용한 실시간 관세법 및 HS코드 질의응답
4. **물류 (Logistics)**: 운송 및 물류 최적화 가이드
5. **품질 (Quality)**: 니켈 입고 품질 검사 기록 관리 및 불량률 모니터링
6. **재무 (Finance)**: 구매 및 물류비용 관련 재무 리스크 분석
7. **재고 (Inventory)**: 리드타임 및 일일 사용량을 고려한 적정 안전 재고 시뮬레이션
8. **총괄 (Agent)**: 위 7개 에이전트의 데이터를 종합하여 최종 의사결정 리포트 생성

## 🛠️ 기술 스택

- **Frontend**: Streamlit, Plotly
- **AI & ML**: Scikit-learn (Ridge Regression), SHAP, OpenAI API (GPT-4o / GPT-3.5)
- **RAG & Vector DB**: ChromaDB, Langchain
- **Data Processing**: Pandas, Numpy
- **API 연동**: Naver Open API (뉴스 검색)
- **패키지 관리**: `uv`

## 📂 폴더 구조

```text
├── .env                 # API 키 (Git에 포함되지 않음)
├── .env.example         # API 키 템플릿
├── agents/              # 8개의 특화 에이전트 소스코드
├── data/                # 전처리된 CSV 데이터 및 운영 DB
├── db/                  # ChromaDB 벡터 데이터베이스
├── models/              # 학습된 머신러닝 모델 (pkl)
├── notebooks/           # 데이터 전처리 및 ML 학습용 주피터 노트북
├── app.py               # Streamlit 메인 실행 파일
└── pyproject.toml       # uv 의존성 관리 명세서
```

## 🚀 실행 방법

### 1. 환경 설정 및 API 키 입력
프로젝트 루트 경로에 `.env` 파일을 생성하고 발급받은 API 키를 입력합니다. (`.env.example` 파일 참고)

```env
# .env 파일 예시
NAVER_CLIENT_ID="발급받은_네이버_Client_ID"
NAVER_CLIENT_SECRET="발급받은_네이버_Client_Secret"
OPENAI_API_KEY="sk-..."
```

### 2. 패키지 설치 및 앱 실행
본 프로젝트는 속도가 매우 빠른 파이썬 패키지 매니저인 `uv`를 사용합니다.

```bash
# uv가 설치되어 있지 않다면 설치 (Mac/Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 가상환경 생성, 의존성 설치 및 앱 실행 (한 번에 동작)
uv run streamlit run app.py
```

브라우저에서 `http://localhost:8501` 에 접속하여 시스템을 이용하실 수 있습니다.
