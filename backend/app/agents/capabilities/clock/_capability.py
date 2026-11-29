"""Telling an agent what time it is."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import InstructionPart
from pydantic_ai.tools import AgentDepsT

# Date, time to the minute, offset and zone name, in an unambiguous order.
# ISO-8601 rather than prose because a model asked to compute "14 days from
# now" does noticeably better arithmetic on 2026-07-27 than on "27 July 2026".
# No seconds: each new value is one more line in the history (see `Clock`), and
# a line per request buys the model nothing it can act on.
_FORMAT = "%Y-%m-%d %H:%M %z (%Z)"

_ID = "clock"
"""Keys the instruction block, which `on_change='append'` needs to address it."""


@dataclass
class Clock(AbstractCapability[AgentDepsT]):
    """Puts the current time in the agent's instructions.

    This was a tool, and a tool is the wrong shape for it. The current time is
    not something an agent should have to *decide* to look up - it is context,
    and a model that has to choose to ask usually does not: it answers from
    whatever date its training left it with, confidently and wrongly. A tool
    call also spends a whole extra round trip retrieving one line the server
    already knew before the run started.

    So it goes in the instructions, resolved per request rather than once at
    build time. A conversation open for an hour would otherwise keep repeating
    the minute it started with, which is the same bug wearing a smaller hat.

    Resolved per request, but never rewritten in place. The line is an
    `on_change='append'` block: the instructions keep the value the run started
    with, and a later value is appended to the history. Rewriting it would
    change the instructions on every request, and everything a provider caches
    after them - the whole conversation - would be paid at the full input rate
    again each time (Anthropic charges a cache write above it). A run of thirty
    requests rewrote its history thirty times.

    Timezone is configuration because "today" is not a UTC question. For a team
    in Warsaw a run at 00:30 CEST is still the previous day in UTC, and an
    agent quietly reporting yesterday's date is wrong in a way nobody catches
    until it schedules something.
    """

    timezone: str = "UTC"
    """IANA zone the agent should think in, for example `Europe/Warsaw`."""

    id: str | None = _ID
    """Addresses the instruction block, so a new time is appended rather than rewritten."""

    _zone: ZoneInfo = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Resolved here rather than per request, so a bad zone fails while
        # somebody is looking at the Builder instead of mid-run in front of a
        # user. Configuration arrives from JSON, so the annotation guarantees
        # nothing on its own.
        try:
            self._zone = ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Unknown timezone: {self.timezone!r}") from exc

    def now(self) -> datetime:
        """The current time in the configured zone."""
        return datetime.now(UTC).astimezone(self._zone)

    def get_instructions(self) -> Callable[[RunContext[AgentDepsT]], InstructionPart]:
        """A callable, not a string - so each request gets the time it ran at."""
        return self._line

    def _line(self, _ctx: RunContext[AgentDepsT]) -> InstructionPart:
        return InstructionPart(
            f"The current date and time is {self.now().strftime(_FORMAT)}.",
            on_change="append",
        )
