from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from haystack import Document, Pipeline
from haystack.components.builders import ChatPromptBuilder
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.components.writers import DocumentWriter
from haystack.dataclasses import ChatMessage
from haystack.document_stores.types import DuplicatePolicy
from haystack.utils import Secret
from haystack_integrations.components.retrievers.pinecone import PineconeEmbeddingRetriever
from haystack_integrations.document_stores.pinecone import PineconeDocumentStore

from config import Settings


logger = logging.getLogger(__name__)


RAG_TEMPLATE = [
    ChatMessage.from_system(
        """
Ты помощник для корпоративной команды.
Отвечай только на основе переданных документов-контекста.
Если фактов не хватает — так и скажи.
Если даешь утверждение, указывай кто и когда это сказал (по метаданным в тексте/документах).
"""
    ),
    ChatMessage.from_user(
        """
Контекст:
{% for doc in documents %}
- {{ doc.content }}
{% endfor %}

Вопрос:
{{ question }}

Сформируй ответ по делу для рабочей команды.
"""
    ),
]


SUMMARY_TEMPLATE = [
    ChatMessage.from_system(
        """
Ты аналитик командных обсуждений.
Нужно сделать краткое, полезное для работы резюме.
Если это спор — отдельно дай нейтральное экспертное мнение.
Если есть принятые решения — выдели их и action items.
"""
    ),
    ChatMessage.from_user(
        """
Чат: {{ chat_name }}
Сессия: {{ session_id }}
Период: {{ period }}

Транскрипт:
{{ transcript }}

Верни структурированный итог в формате:
1) Тип обсуждения
2) Ключевые тезисы
3) Принятые решения
4) Action items (кто/что/когда, если есть)
5) Мнение ассистента (если был спор)
"""
    ),
]


OPINION_INTERNAL_TEMPLATE = [
    ChatMessage.from_system(
        """
Ты готовишь внутреннее служебное резюме для следующего шага (другая модель сформирует ответ пользователю).
Не обращайся к пользователю напрямую, не пиши приветствий.
Сожми факты нейтрально: темы, позиции участников, решения, споры, риски.
"""
    ),
    ChatMessage.from_user(
        """
Последние сообщения в чате (свежее обсуждение):
{{ recent_messages }}

Фрагменты из долговременной памяти (векторный поиск по чату):
{{ retrieved_context }}

Запрос пользователя:
{{ question }}

Сформируй краткое внутреннее резюме (до ~800 слов), на которое можно опереться при ответе.
"""
    ),
]


OPINION_FINAL_TEMPLATE = [
    ChatMessage.from_system(
        """
Ты ассистент рабочей команды в Telegram.
Отвечай по-русски, по делу, уважительно.
Если спрашивают мнение («что думаешь» и т.п.) — дай взвешанное мнение с оговорками, опираясь на резюме и контекст.
Если данных мало — честно скажи, чего не хватает.
"""
    ),
    ChatMessage.from_user(
        """
Внутреннее резюме контекста:
{{ internal_summary }}

Вопрос пользователя:
{{ question }}

Недавние сообщения (для уточнения формулировки ответа):
{{ recent_messages }}

Сформируй итоговый ответ для публикации в чате.
"""
    ),
]


@dataclass
class IndexedMessage:
    chat_id: int
    chat_name: str
    session_id: str
    message_id: int
    user_id: int
    author_name: str
    author_username: str
    text: str
    timestamp: datetime
    kind: str = "message"

    def to_document(self) -> Document:
        ts_iso = self.timestamp.astimezone(timezone.utc).isoformat()
        username = f"@{self.author_username}" if self.author_username else "-"
        content = (
            f"[{ts_iso}] {self.author_name} ({username}) "
            f"в чате '{self.chat_name}' написал(а): {self.text}"
        )
        return Document(
            id=f"{self.chat_id}:{self.message_id}:{self.kind}",
            content=content,
            meta={
                "chat_id": str(self.chat_id),
                "chat_name": self.chat_name,
                "session_id": self.session_id,
                "message_id": str(self.message_id),
                "user_id": str(self.user_id),
                "author_name": self.author_name,
                "author_username": self.author_username,
                "timestamp_iso": ts_iso,
                "kind": self.kind,
            },
        )


class TeamBotPipelines:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.document_store = PineconeDocumentStore(
            api_key=Secret.from_token(settings.pinecone_api_key),
            index=settings.pinecone_index_name,
            namespace=settings.pinecone_namespace_prefix,
            dimension=settings.embedding_dimension,
            metric="cosine",
        )
        self.indexing_pipeline = self._build_indexing_pipeline()
        self.rag_pipeline = self._build_rag_pipeline()
        self.summary_pipeline = self._build_summary_pipeline()

        self._query_embedder = OpenAITextEmbedder(
            api_key=Secret.from_token(self.settings.openai_api_key),
            model=self.settings.openai_embedding_model,
            dimensions=self.settings.embedding_dimension,
            api_base_url=self.settings.openai_base_url,
        )
        self._retriever = PineconeEmbeddingRetriever(
            document_store=self.document_store,
            top_k=self.settings.retrieval_top_k,
        )
        self._opinion_internal_prompt = ChatPromptBuilder(
            template=OPINION_INTERNAL_TEMPLATE, required_variables="*"
        )
        self._opinion_final_prompt = ChatPromptBuilder(template=OPINION_FINAL_TEMPLATE, required_variables="*")
        self._opinion_llm = OpenAIChatGenerator(
            api_key=Secret.from_token(self.settings.openai_api_key),
            model=self.settings.openai_chat_model,
            api_base_url=self.settings.openai_base_url,
            generation_kwargs={"temperature": self.settings.generation_temperature},
        )

    def _build_indexing_pipeline(self) -> Pipeline:
        pipeline = Pipeline()
        embedder = OpenAIDocumentEmbedder(
            api_key=Secret.from_token(self.settings.openai_api_key),
            model=self.settings.openai_embedding_model,
            dimensions=self.settings.embedding_dimension,
            api_base_url=self.settings.openai_base_url,
            progress_bar=False,
            meta_fields_to_embed=["author_name", "author_username", "timestamp_iso", "kind"],
        )
        writer = DocumentWriter(document_store=self.document_store, policy=DuplicatePolicy.OVERWRITE)

        pipeline.add_component("doc_embedder", embedder)
        pipeline.add_component("writer", writer)
        pipeline.connect("doc_embedder.documents", "writer.documents")
        return pipeline

    def _build_rag_pipeline(self) -> Pipeline:
        pipeline = Pipeline()
        query_embedder = OpenAITextEmbedder(
            api_key=Secret.from_token(self.settings.openai_api_key),
            model=self.settings.openai_embedding_model,
            dimensions=self.settings.embedding_dimension,
            api_base_url=self.settings.openai_base_url,
        )
        retriever = PineconeEmbeddingRetriever(
            document_store=self.document_store,
            top_k=self.settings.retrieval_top_k,
        )
        prompt_builder = ChatPromptBuilder(template=RAG_TEMPLATE, required_variables="*")
        llm = OpenAIChatGenerator(
            api_key=Secret.from_token(self.settings.openai_api_key),
            model=self.settings.openai_chat_model,
            api_base_url=self.settings.openai_base_url,
            generation_kwargs={"temperature": self.settings.generation_temperature},
        )

        pipeline.add_component("query_embedder", query_embedder)
        pipeline.add_component("retriever", retriever)
        pipeline.add_component("prompt_builder", prompt_builder)
        pipeline.add_component("llm", llm)

        pipeline.connect("query_embedder.embedding", "retriever.query_embedding")
        pipeline.connect("retriever.documents", "prompt_builder.documents")
        pipeline.connect("prompt_builder.prompt", "llm.messages")
        return pipeline

    def _build_summary_pipeline(self) -> Pipeline:
        pipeline = Pipeline()
        prompt_builder = ChatPromptBuilder(template=SUMMARY_TEMPLATE, required_variables="*")
        llm = OpenAIChatGenerator(
            api_key=Secret.from_token(self.settings.openai_api_key),
            model=self.settings.openai_chat_model,
            api_base_url=self.settings.openai_base_url,
            generation_kwargs={"temperature": self.settings.generation_temperature},
        )
        pipeline.add_component("prompt_builder", prompt_builder)
        pipeline.add_component("llm", llm)
        pipeline.connect("prompt_builder.prompt", "llm.messages")
        return pipeline

    def index_messages(self, messages: list[IndexedMessage]) -> int:
        documents = [message.to_document() for message in messages if message.text.strip()]
        if not documents:
            return 0
        result = self.indexing_pipeline.run({"doc_embedder": {"documents": documents}})
        return result["writer"]["documents_written"]

    def summarize_session(self, *, chat_name: str, session_id: str, transcript: str, period: str) -> str:
        result = self.summary_pipeline.run(
            {
                "prompt_builder": {
                    "chat_name": chat_name,
                    "session_id": session_id,
                    "period": period,
                    "transcript": transcript,
                }
            }
        )
        reply = result["llm"]["replies"][0].text
        return reply or "Не получилось сформировать резюме."

    def answer_by_context(self, *, chat_id: int, question: str, top_k: int | None = None) -> str:
        filters = {"field": "chat_id", "operator": "==", "value": str(chat_id)}
        run_data = {
            "query_embedder": {"text": question},
            "retriever": {"filters": filters},
            "prompt_builder": {"question": question},
        }
        if top_k:
            run_data["retriever"]["top_k"] = top_k

        result = self.rag_pipeline.run(run_data)
        reply = result["llm"]["replies"][0].text
        return reply or "Не нашел релевантный контекст, чтобы ответить уверенно."

    def retrieve_for_chat(
        self, *, chat_id: int, query: str, top_k: int | None = None
    ) -> list[Document]:
        filters = {"field": "chat_id", "operator": "==", "value": str(chat_id)}
        embedding = self._query_embedder.run(text=query)["embedding"]
        tk = top_k or self.settings.retrieval_top_k
        return self._retriever.run(query_embedding=embedding, filters=filters, top_k=tk)["documents"]

    def answer_opinion_multistep(
        self,
        *,
        chat_id: int,
        question: str,
        recent_messages: str,
        retrieval_top_k: int | None = None,
    ) -> str:
        """
        1) последние сообщения приходят из бота (recent_messages);
        2) запрос в Pinecone;
        3) внутреннее саммари;
        4) итоговый ответ в чат.
        """
        tk = retrieval_top_k or max(self.settings.retrieval_top_k, 12)
        logger.info(
            "opinion_multistep: chat_id=%s question=%r recent_chars=%s top_k=%s",
            chat_id,
            question[:200],
            len(recent_messages or ""),
            tk,
        )

        docs = self.retrieve_for_chat(chat_id=chat_id, query=question, top_k=tk)
        retrieved_context = "\n".join(f"- {d.content}" for d in docs) or "(пусто — в памяти ничего не найдено)"
        logger.info("opinion_multistep: retrieved_docs=%s", len(docs))

        internal_pb = self._opinion_internal_prompt.run(
            recent_messages=recent_messages or "(нет недавних сообщений в буфере)",
            retrieved_context=retrieved_context,
            question=question,
        )
        internal_out = self._opinion_llm.run(messages=internal_pb["prompt"])
        internal_summary = (internal_out["replies"][0].text or "").strip()
        logger.info("opinion_multistep: internal_summary_chars=%s", len(internal_summary))

        recent_for_final = recent_messages or "(нет)"
        if len(recent_for_final) > 6000:
            recent_for_final = recent_for_final[-6000:]

        final_pb = self._opinion_final_prompt.run(
            internal_summary=internal_summary or "(пусто)",
            question=question,
            recent_messages=recent_for_final,
        )
        final_out = self._opinion_llm.run(messages=final_pb["prompt"])
        final_text = (final_out["replies"][0].text or "").strip()
        logger.info("opinion_multistep: final_chars=%s", len(final_text))
        return final_text or "Не удалось сформировать ответ."
