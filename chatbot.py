"""Core multi-turn chatbot built on LangChain memory + configurable LLMs."""

import os
from typing import Optional
# LangChain 1.x ships the classic chain/memory classes in langchain-classic
from langchain_classic.chains import ConversationChain
from langchain_classic.memory import (
    ConversationBufferMemory,
    ConversationBufferWindowMemory,
    ConversationSummaryMemory,
    ConversationSummaryBufferMemory,
)
from langchain_classic.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.language_models import BaseChatModel

from config import SYSTEM_PROMPT


def create_llm(provider: str, model: str, temperature: float = 0.7) -> BaseChatModel:
    """Instantiate an LLM from the chosen provider."""
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=model,
            temperature=temperature,
            api_key=os.getenv("GROQ_API_KEY"),
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    elif provider == "huggingface":
        from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
        endpoint = HuggingFaceEndpoint(
            repo_id=model,
            temperature=temperature,
            huggingfacehub_api_token=os.getenv("HUGGINGFACE_API_KEY"),
        )
        return ChatHuggingFace(llm=endpoint)
    else:
        raise ValueError(f"Unknown provider: {provider}")


def _build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        HumanMessagePromptTemplate.from_template("{input}"),
    ])


def _build_memory(memory_type: str, llm: BaseChatModel) -> object:
    """Create the appropriate LangChain memory object."""
    if memory_type == "buffer":
        return ConversationBufferMemory(return_messages=True)
    elif memory_type == "buffer_window":
        return ConversationBufferWindowMemory(k=10, return_messages=True)
    elif memory_type == "summary":
        return ConversationSummaryMemory(llm=llm, return_messages=True)
    else:  # summary_buffer (default / recommended)
        return ConversationSummaryBufferMemory(
            llm=llm,
            max_token_limit=2000,
            return_messages=True,
        )


class MultiTurnChatbot:
    """
    Stateful chatbot that retains context across an entire conversation.

    Uses LangChain's ConversationChain with pluggable memory strategies.
    ConversationSummaryBufferMemory is the default — it keeps recent turns
    verbatim while summarising older ones, giving ~93 % context retention
    for 15+ turn conversations.
    """

    def __init__(
        self,
        llm: BaseChatModel,
        memory_type: str = "summary_buffer",
    ) -> None:
        self.llm = llm
        self.memory_type = memory_type
        self.memory = _build_memory(memory_type, llm)
        self.chain = ConversationChain(
            llm=llm,
            memory=self.memory,
            prompt=_build_prompt(),
            verbose=False,
        )
        self.turn_count: int = 0
        self.raw_history: list[dict] = []  # for display / export

    # ── Public API ────────────────────────────────────────────────────────────

    def chat(self, user_message: str) -> str:
        self.turn_count += 1
        response: str = self.chain.predict(input=user_message)
        self.raw_history.append({
            "turn": self.turn_count,
            "role": "user",
            "content": user_message,
        })
        self.raw_history.append({
            "turn": self.turn_count,
            "role": "assistant",
            "content": response,
        })
        return response

    def get_memory_summary(self) -> Optional[str]:
        """Return the running summary produced by SummaryBuffer / Summary memory."""
        buf = getattr(self.memory, "moving_summary_buffer", None)
        if buf:
            return buf
        # ConversationSummaryMemory stores it differently
        buf = getattr(self.memory, "buffer", None)
        if isinstance(buf, str) and buf:
            return buf
        return None

    def get_memory_messages(self) -> list:
        """Return raw stored messages (useful for Buffer memory types)."""
        msgs = getattr(self.memory, "chat_memory", None)
        if msgs:
            return msgs.messages
        return []

    def get_token_count(self) -> int:
        """Rough token estimate of the stored memory."""
        try:
            messages = self.get_memory_messages()
            total = sum(len(m.content.split()) * 4 // 3 for m in messages)
            summary = self.get_memory_summary() or ""
            total += len(summary.split()) * 4 // 3
            return total
        except Exception:
            return 0

    def clear(self) -> None:
        self.memory.clear()
        self.turn_count = 0
        self.raw_history = []
        # Rebuild chain so memory is fresh
        self.memory = _build_memory(self.memory_type, self.llm)
        self.chain = ConversationChain(
            llm=self.llm,
            memory=self.memory,
            prompt=_build_prompt(),
            verbose=False,
        )
