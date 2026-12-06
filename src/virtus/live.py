"""Spoken conversations on a thread; see `Thread.live`.

Audio is 24 kHz, 16-bit, mono PCM. The caller owns the microphone and the speaker: frames come in through
`hear` or `converse`, and the `AudioDelta`s that come out are for it to play.
"""

import asyncio
from array import array
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass
from math import sqrt

from virtus.message import RATE, Audio, AudioDelta, Event, Image, UserMessage
from virtus.provider import Session

type Detector = Callable[[bytes], bool]
"""Whether a frame of PCM is speech."""


@dataclass(frozen=True)
class Interrupted:
    """The user spoke over the reply: stop playing it. `heard_ms` of it had been handed out by then."""

    heard_ms: int


class Live:
    """A spoken conversation on a thread.

    `hear` streams the user's speech and `turn` answers it: every turn is a user message carrying the audio
    heard since the last one, and any image shown, so it lands in the history and the journal like a typed
    message, and the middleware chain runs on it as on any step. `converse` drives both from a microphone.
    """

    def __init__(self, session: Session, run: Callable[[UserMessage], AsyncGenerator[Event, None]]) -> None:
        self._session = session
        self._run = run
        self._heard: list[bytes] = []
        self._shown: list[Image] = []

    async def hear(self, pcm: bytes) -> None:
        """Send a frame of the user's speech."""
        self._heard.append(pcm)
        await self._session.hear(pcm)

    async def show(self, image: Image) -> None:
        self._shown.append(image)
        await self._session.show(image)

    async def turn(self) -> AsyncGenerator[Event, None]:
        """End the user's turn and stream the reply: deltas, tool results and the assistant messages."""
        message = UserMessage("[audio]", tuple(self._shown), (Audio.pcm16(b"".join(self._heard)),))
        self._heard.clear()
        self._shown.clear()
        await self._session.commit()
        async with aclosing(self._run(message)) as run:
            async for event in run:
                yield event

    async def interrupt(self, heard_ms: int) -> None:
        """Stop the reply in progress; `heard_ms` is how much of it the user heard before talking over it."""
        await self._session.interrupt(heard_ms)

    async def converse(
        self,
        frames: AsyncIterator[bytes],
        *,
        speech: Detector | None = None,
        quiet_ms: int = 800,
        barge_in_ms: int = 300,
        lead_ms: int = 300,
    ) -> AsyncGenerator[Event | Interrupted, None]:
        """Talk hands free: a turn starts when `speech` is detected, ends after `quiet_ms` of silence, and
        speech lasting `barge_in_ms` during the reply interrupts it and opens the next turn.

        The `lead_ms` before the detector fires are sent too, so the first syllable is not clipped. Frames
        heard during the reply that are not speech are dropped: with open speakers that is the reply
        itself, which `Level` tells from the room only by volume; headphones avoid the problem. The
        conversation ends when the frames do; if reading them fails, it ends with that error.
        """
        talk = _HandsFree(self, speech or Level(), quiet_ms, barge_in_ms, lead_ms)
        pumping = asyncio.create_task(talk.pump(frames))
        try:
            while await talk.listen():
                async with aclosing(talk.reply()) as reply:
                    async for event in reply:
                        yield event
        finally:
            pumping.cancel()
            await asyncio.wait({pumping})
            if not pumping.cancelled() and (error := pumping.exception()):
                raise error


class _HandsFree:
    """One `converse` call: the frames not heard yet, whether they ran out, and the speech still going when
    a reply ended or that interrupted it, which opens the next turn."""

    def __init__(self, live: Live, detect: Detector, quiet_ms: int, barge_in_ms: int, lead_ms: int) -> None:
        self.live = live
        self.detect = detect
        self.quiet_ms = quiet_ms
        self.barge_in_ms = barge_in_ms
        self.lead_ms = lead_ms
        self.frames: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.ended = False
        self.opening: tuple[bytes, ...] = ()

    async def pump(self, frames: AsyncIterator[bytes]) -> None:
        try:
            async for pcm in frames:
                self.frames.put_nowait(pcm)
        finally:
            self.frames.put_nowait(None)

    async def next(self) -> bytes | None:
        """The next frame; `None` once they ran out."""
        if self.ended:
            return None
        pcm = await self.frames.get()
        self.ended = pcm is None
        return pcm

    async def listen(self) -> bool:
        """Hear one turn of speech; `False` when the frames ran out first."""
        recent: deque[bytes] = deque()
        speaking, quiet = bool(self.opening), 0
        for pcm in self.opening:
            await self.live.hear(pcm)
        self.opening = ()
        while quiet < self.quiet_ms:
            pcm = await self.next()
            if pcm is None:
                return False
            loud = self.detect(pcm)
            if speaking:
                await self.live.hear(pcm)
                quiet = 0 if loud else quiet + _ms(pcm)
            elif loud:
                speaking = True
                for frame in (*recent, pcm):
                    await self.live.hear(frame)
            else:
                recent.append(pcm)
                while sum(map(_ms, recent)) > self.lead_ms:
                    recent.popleft()
        return True

    async def reply(self) -> AsyncGenerator[Event | Interrupted, None]:
        """Stream the reply to the turn while watching the frames for speech.

        Once the reply is interrupted, or the frames run out, they are no longer read: what comes next is
        for `listen`.
        """
        reply = self.live.turn()
        heard, loud, interrupted = 0, 0, False
        next_event = asyncio.ensure_future(anext(reply))
        next_frame: asyncio.Future[bytes | None] | None = asyncio.ensure_future(self.next())
        try:
            while True:
                watched = (next_event,) if next_frame is None else (next_event, next_frame)
                await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
                if next_frame is not None and next_frame.done():
                    pcm = next_frame.result()
                    next_frame = None
                    if pcm is not None:
                        loud = loud + _ms(pcm) if self.detect(pcm) else 0
                        self.opening = (*self.opening, pcm) if loud else ()
                        if loud >= self.barge_in_ms:
                            interrupted = True
                            await self.live.interrupt(heard)
                            yield Interrupted(heard)
                        else:
                            next_frame = asyncio.ensure_future(self.next())
                if next_event.done():
                    try:
                        event = next_event.result()
                    except StopAsyncIteration:
                        return
                    if isinstance(event, AudioDelta):
                        heard += _ms(event.data)
                    if not (interrupted and isinstance(event, AudioDelta)):
                        yield event
                    next_event = asyncio.ensure_future(anext(reply))
        finally:
            pending = [task for task in (next_event, next_frame) if task is not None and not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.wait(pending)
            await reply.aclose()


class Level:
    """Speech is sound louder than the room. The first `calibration_ms` of frames calibrate: speech is
    `ratio` times the ambient level, and never less than `floor`. A `threshold` skips the calibration."""

    def __init__(
        self, threshold: float | None = None, floor: float = 300.0, ratio: float = 3.0, calibration_ms: int = 1000
    ) -> None:
        self.threshold = threshold
        self.floor = floor
        self.ratio = ratio
        self.calibration_ms = calibration_ms
        self._ambient: list[float] = []
        self._calibrated_ms = 0

    def __call__(self, pcm: bytes) -> bool:
        samples = array("h", pcm)
        level = sqrt(sum(s * s for s in samples) / len(samples)) if samples else 0.0
        if self.threshold is None:
            self._ambient.append(level)
            self._calibrated_ms += _ms(pcm)
            if self._calibrated_ms >= self.calibration_ms:
                self.threshold = max(self.ratio * sum(self._ambient) / len(self._ambient), self.floor)
            return False
        return level > self.threshold


def _ms(pcm: bytes) -> int:
    return len(pcm) * 1000 // (2 * RATE)
