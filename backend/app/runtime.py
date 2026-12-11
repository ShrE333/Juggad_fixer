"""Process-wide singletons."""

from app.agent.brain import Agent
from app.channels.waha import notify
from app.store import get_store

agent = Agent(get_store(), notify)
