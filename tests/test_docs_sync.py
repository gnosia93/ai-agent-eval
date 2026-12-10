"""문서의 코드 블록이 실제 파일과 같은지 검사합니다. 불일치 시 `python scripts/sync_docs.py`로 갱신하세요."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("sync_docs", Path(__file__).resolve().parent.parent / "scripts" / "sync_docs.py")
sync_docs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync_docs)


def test_doc_code_blocks_match_repository_files():
    assert sync_docs.find_mismatches() == []
