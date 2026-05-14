# modules/chroma_builder.py

from chromadb import PersistentClient
from .data_loader import load_tariff_data
from .utils import get_project_root
import uuid
import streamlit as st

COLLECTION_NAME = "tariff_metals"


@st.cache_resource
def get_chroma_client() -> PersistentClient:
    """프로젝트 루트 하위 db/chroma 폴더에 PersistentClient 생성 (캐시)."""
    db_path = get_project_root() / "db" / "chroma"
    db_path.mkdir(parents=True, exist_ok=True)
    print("Creating ChromaDB PersistentClient...")
    return PersistentClient(path=str(db_path))


def _row_to_document(row) -> str:
    """각 행을 사람이 읽기 좋은 하나의 문장으로 변환 (임베딩용)."""
    return (
        f"Country: {row['country']} | HS: {row['hs_code']} | "
        f"Description: {row['desc']} | MFN rate: {row['mfn_rate']}"
    )


def build_chroma(force_rebuild: bool = False) -> bool:
    """clean_tariff_metals.csv를 기반으로 Chroma 컬렉션을 구축/재구축."""
    client = get_chroma_client()

    # 기존 컬렉션 삭제 옵션
    try:
        if force_rebuild:
            try:
                client.delete_collection(COLLECTION_NAME)
                print(f"🗑 기존 컬렉션 '{COLLECTION_NAME}' 삭제 완료.")
            except Exception:
                print("⚠ 기존 컬렉션이 없거나 삭제에 실패했습니다 (무시됨).")
    except Exception as e:
        print(f"⚠ 컬렉션 삭제 중 예외 발생 (무시): {e}")

    # 새 컬렉션 생성
    try:
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as e:
        print(f"❌ 컬렉션 생성/가져오기 실패: {e}")
        raise

    # 데이터 로딩
    df = load_tariff_data()
    if df.empty:
        print("❌ clean_tariff_metals.csv에서 로딩된 데이터가 없습니다.")
        return False

    documents = []
    metadatas = []
    ids = []

    for _, row in df.iterrows():
        doc = _row_to_document(row)
        documents.append(doc)
        metadatas.append(
            {
                "country": str(row.get("country", "")),
                "hs_code": str(row.get("hs_code", "")),
                "desc": str(row.get("desc", "")),
                "mfn_rate": str(row.get("mfn_rate", "")),
                "hs2": str(row.get("hs2", "")),
            }
        )
        ids.append(str(uuid.uuid4()))

    # 배치 insert
    batch_size = 1000
    total = len(documents)
    print(f"🔄 Chroma DB에 총 {total}개 문서 추가 시작...")

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        collection.add(
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            ids=ids[start:end],
        )
        print(f"📥 문서 {end} / {total} 추가 완료...")

    print("✅ Chroma DB 구축 완료!")
    return True
