import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from letta.agents.letta_agent_v2 import LettaAgentV2
from letta.schemas.agent import AgentState, AgentType
from letta.schemas.block import Block
from letta.schemas.embedding_config import EmbeddingConfig
from letta.schemas.letta_message_content import TextContent
from letta.schemas.llm_config import LLMConfig
from letta.schemas.memory import Memory
from letta.schemas.message import Message
from letta.schemas.user import User
from letta.settings import settings as core_settings
from letta.services.agent_manager import AgentManager


def _make_actor() -> User:
    return User(
        id=f"user-{uuid.uuid4()}",
        organization_id=f"org-{uuid.uuid4()}",
        name="test-user",
    )


def _make_agent_state(actor: User, memory: Memory) -> AgentState:
    return AgentState(
        id=f"agent-{uuid.uuid4()}",
        name="git-memory-test-agent",
        agent_type=AgentType.letta_v1_agent,
        llm_config=LLMConfig.default_config("gpt-4o-mini"),
        embedding_config=EmbeddingConfig.default_config(provider="openai"),
        tags=[],
        memory=memory,
        system="You are a helpful assistant.",
        tools=[],
        sources=[],
        blocks=[],
    )


@pytest.mark.asyncio
async def test_update_memory_if_changed_uses_persisted_block_id_for_existing_blocks():
    actor = _make_actor()
    persisted_block = Block(id=f"block-{uuid.uuid4()}", label="system/project_context", value="old value")
    transient_block = Block(id=f"block-{uuid.uuid4()}", label="system/project_context", value="new value")

    persisted_memory = Memory(agent_type=AgentType.letta_v1_agent, git_enabled=True, blocks=[persisted_block])
    transient_memory = Memory(agent_type=AgentType.letta_v1_agent, git_enabled=True, blocks=[transient_block])
    agent_state = _make_agent_state(actor=actor, memory=persisted_memory)
    message_id = f"message-{uuid.uuid4()}"
    agent_state.message_ids = [message_id]
    agent_state.sources = []
    agent_state.max_files_open = 5

    manager = AgentManager(block_manager=MagicMock())
    manager.get_agent_by_id_async = AsyncMock(return_value=agent_state)
    manager.message_manager.get_message_by_id_async = AsyncMock(
            return_value=Message(
                id=message_id,
                role="system",
                content=[TextContent(text="stale system prompt")],
                agent_id=agent_state.id,
        )
    )
    manager.block_manager.update_block_async = AsyncMock()
    manager.block_manager.get_all_blocks_by_ids_async = AsyncMock(return_value=[persisted_block])
    manager.rebuild_system_prompt_async = AsyncMock()

    await manager.update_memory_if_changed_async(agent_id=agent_state.id, new_memory=transient_memory, actor=actor)

    manager.block_manager.update_block_async.assert_awaited_once()
    assert manager.block_manager.update_block_async.await_args.kwargs["block_id"] == persisted_block.id


def test_letta_agent_v2_uses_git_enabled_block_manager_when_memfs_is_configured(monkeypatch):
    actor = _make_actor()
    memory = Memory(agent_type=AgentType.letta_v1_agent, git_enabled=True, blocks=[Block(label="system/human", value="hi")])
    agent_state = _make_agent_state(actor=actor, memory=memory)

    class DummyGitEnabledBlockManager:
        def __init__(self, memory_repo_manager=None):
            self.memory_repo_manager = memory_repo_manager

    with patch("letta.agents.letta_agent_v2.LLMClient.create", return_value=MagicMock()):
        monkeypatch.setattr(core_settings, "memfs_service_url", "local")
        with (
            patch("letta.services.block_manager_git.GitEnabledBlockManager", DummyGitEnabledBlockManager),
            patch("letta.services.memory_repo.MemfsClient", return_value=MagicMock(name="memfs_client")),
        ):
            agent = LettaAgentV2(agent_state=agent_state, actor=actor)

    assert isinstance(agent.block_manager, DummyGitEnabledBlockManager)
    assert agent.agent_manager.block_manager is agent.block_manager
