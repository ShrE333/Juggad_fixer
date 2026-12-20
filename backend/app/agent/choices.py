"""Tap-to-choose menus. The brain returns these instead of typing "1️⃣ ... 2️⃣ ..." into its messages.

The WhatsApp channel renders a Choice as a native poll (WAHA sendPoll; a tap arrives as a poll.vote event) and
falls back to numbered text when polls are off or fail. Whatever the user picks - a poll option, its number or
the words - reaches the brain as the option's `command`, which the brain already understands as typed text.
"""

from __future__ import annotations

from dataclasses import dataclass, field

NUMBERS = ["1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣", "9️⃣"]


@dataclass
class Option:
    label: str      # what the user sees, already in their language, short (poll options max ~100 chars)
    command: str    # what the brain receives when this option is chosen (e.g. "start", "video", "new", "fixed")


@dataclass
class Choice:
    question: str                               # poll title, e.g. "What next?" (localised)
    options: list[Option] = field(default_factory=list)

    def as_text(self) -> str:
        """Numbered-text fallback: the user can reply with the number or the words."""
        lines = [f"*{self.question}*"] + [f"{NUMBERS[i]} {o.label}" for i, o in enumerate(self.options[:9])]
        return "\n".join(lines)

    def command_for(self, answer: str) -> str | None:
        """Map a typed number ("2"), an emoji number or a poll option label back to its command."""
        a = (answer or "").strip().lower()
        for i, o in enumerate(self.options):
            if a in (str(i + 1), NUMBERS[i], o.label.strip().lower(), o.command.lower()):
                return o.command
        return None


Reply = str | Choice   # what the brain returns per outgoing message


# ------------------------------------------------------------------ the brain's standard menus (English; localised on send)
def verdict_choice(diy: bool) -> Choice:
    if diy:
        return Choice("What next?", [Option("Step-by-step here in chat", "start"), Option("Live video call", "video"),
                                     Option("New problem", "new")])
    return Choice("What next?", [Option("Live video call for a closer look", "video"), Option("New problem", "new")])


def step_choice() -> Choice:
    return Choice("Done with this step?", [Option("Done, next step", "next"), Option("Video call", "video"),
                                           Option("New problem", "new")])


def done_choice() -> Choice:
    return Choice("Did it work?", [Option("Yes, fixed 🎉", "fixed"), Option("Still broken", "still broken"),
                                   Option("New problem", "new")])


def to_dict(choice: Choice) -> dict:
    return {"question": choice.question, "options": [{"label": o.label, "command": o.command} for o in choice.options]}


def from_dict(d: dict | None) -> Choice | None:
    try:
        return Choice(d["question"], [Option(o["label"], o["command"]) for o in d["options"]]) if d else None
    except (KeyError, TypeError):
        return None


def as_plain(reply: Reply) -> str:
    """A reply as plain text (dev endpoints, logs, voice)."""
    return reply.as_text() if isinstance(reply, Choice) else reply
