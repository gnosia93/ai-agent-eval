"""오프라인 테스트용 가짜 LLM: 미리 정한 응답(도구 호출 포함)을 순서대로 반환합니다."""
from itertools import count
from typing import Any, List

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

_ids = count(1)


class ScriptedChatModel(GenericFakeChatModel):
    """bind_tools를 지원하는 GenericFakeChatModel. 받은 입력 메시지를 calls에 기록합니다."""

    calls: List[Any] = []

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, input, config=None, **kwargs):
        self.calls.append(input)
        return super().invoke(input, config, **kwargs)


def scripted(*responses: AIMessage) -> ScriptedChatModel:
    return ScriptedChatModel(messages=iter(responses), calls=[])


def tool_call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}"}])


def answer(text: str) -> AIMessage:
    return AIMessage(content=text)
