"""Process-wide singletons."""

from app.agent.brain import Agent
from app.channels.waha import notify, send_file
from app.store import get_store

agent = Agent(get_store(), notify, send_file)
