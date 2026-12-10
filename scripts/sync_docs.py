"""문서(topics/*.md) 속 코드 블록과 저장소의 실제 파일을 동기화/검사합니다.

    python scripts/sync_docs.py          # 실제 파일 내용으로 문서의 코드 블록을 갱신
    python scripts/sync_docs.py --check  # 불일치가 있으면 목록을 출력하고 종료 코드 1 (CI용)

문서에서 코드 블록은 "파일명(백틱)이 들어간 제목" 바로 다음의 첫 번째 코드 블록으로 찾습니다.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (문서, 제목에 들어간 파일 표기, 코드 블록 언어, 실제 파일 경로)
MAPPINGS = [
    ("topics/c1-building-langgraph-agent.md", "agent/mock_data.py", "python", "agent/mock_data.py"),
    ("topics/c1-building-langgraph-agent.md", "agent/tools.py", "python", "agent/tools.py"),
    ("topics/c1-building-langgraph-agent.md", "agent/graph.py", "python", "agent/graph.py"),
    ("topics/c2-agent-tragectory-eval-promptfoo-otel.md", "evals/promptfoo/provider.py", "python", "evals/promptfoo/provider.py"),
    ("topics/c2-agent-tragectory-eval-promptfoo-otel.md", "evals/promptfoo/promptfooconfig.yaml", "yaml", "evals/promptfoo/promptfooconfig.yaml"),
    ("topics/c3-agent-trajectory-eval-deepeval.md", "evals/deepeval/conftest.py", "python", "evals/deepeval/conftest.py"),
    ("topics/c3-agent-trajectory-eval-deepeval.md", "evals/deepeval/test_agent_eval.py", "python", "evals/deepeval/test_agent_eval.py"),
    ("topics/c4-cicd-eval-pipeline.md", ".github/workflows/agent-eval.yml", "yaml", ".github/workflows/agent-eval.yml"),
    ("topics/c5-handling-non-determinism-and-cost-latency.md", "assert_trace.py", "python", "evals/promptfoo/assert_trace.py"),
    ("topics/c6-evaluating-multi-turn-conversations-and-memory-state-persistence.md", "assert_multiturn_trace.py", "python", "evals/promptfoo/assert_multiturn_trace.py"),
    ("topics/c7-evaluating-guardrail-eval-and-security-red-teaming.md", "assert_security_trace.py", "python", "evals/promptfoo/assert_security_trace.py"),
    ("topics/c13-framework-free-converse-agent-testing.md", "agent/converse_agent.py", "python", "agent/converse_agent.py"),
    ("topics/c13-framework-free-converse-agent-testing.md", "tests/test_converse_agent.py", "python", "tests/test_converse_agent.py"),
    ("topics/c13-framework-free-converse-agent-testing.md", "evals/deepeval/test_converse_agent_eval.py", "python", "evals/deepeval/test_converse_agent_eval.py"),
    ("topics/c12-multi-agent-supervisor-eval.md", "agent/multi_agent.py", "python", "agent/multi_agent.py"),
    ("topics/c12-multi-agent-supervisor-eval.md", "tests/test_multi_agent.py", "python", "tests/test_multi_agent.py"),
    ("topics/c12-multi-agent-supervisor-eval.md", "evals/deepeval/test_multi_agent_eval.py", "python", "evals/deepeval/test_multi_agent_eval.py"),
    ("topics/c12-multi-agent-supervisor-eval.md", "evals/promptfoo/promptfooconfig.multi-agent.yaml", "yaml", "evals/promptfoo/promptfooconfig.multi-agent.yaml"),
]


def _locate(doc_text: str, key: str, lang: str):
    heading = re.search(r"^#.*`" + re.escape(key) + r"`.*$", doc_text, re.M)
    if not heading:
        raise LookupError(f"제목에서 `{key}`를 찾을 수 없음")
    block = re.compile(r"```" + lang + r"\n(.*?)```", re.S).search(doc_text, heading.end())
    if not block:
        raise LookupError(f"`{key}` 제목 뒤에 ```{lang} 코드 블록이 없음")
    return block.start(1), block.end(1)


def find_mismatches():
    mismatches = []
    for doc, key, lang, path in MAPPINGS:
        text = (ROOT / doc).read_text(encoding="utf-8")
        start, end = _locate(text, key, lang)
        if text[start:end] != (ROOT / path).read_text(encoding="utf-8"):
            mismatches.append(f"{doc} <-> {path}")
    return mismatches


def sync():
    for doc, key, lang, path in MAPPINGS:
        doc_path = ROOT / doc
        text = doc_path.read_text(encoding="utf-8")
        start, end = _locate(text, key, lang)
        new = text[:start] + (ROOT / path).read_text(encoding="utf-8") + text[end:]
        if new != text:
            doc_path.write_text(new, encoding="utf-8")
            print(f"updated {doc} from {path}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        bad = find_mismatches()
        for m in bad:
            print("MISMATCH:", m)
        sys.exit(1 if bad else 0)
    sync()
