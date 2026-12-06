import io
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter, ValidationError

type ImageType = Literal["image/jpeg", "image/png", "image/gif", "image/webp"]
type AudioType = Literal["audio/wav", "audio/mpeg", "audio/flac", "audio/ogg", "audio/aac"]
type FileType = Literal["application/pdf"]
type MediaType = ImageType | AudioType | FileType

RATE = 24_000
"""Samples per second of the 16-bit mono PCM speech streams in and out: `AudioDelta`, `Session`, `Live`."""


@dataclass(frozen=True)
class Image:
    data: bytes
    media_type: ImageType

    @classmethod
    def read(cls, path: str | Path) -> "Image":
        """Load an image file, taking the media type from its extension."""
        if (media_type := image_type(_extension(path))) is None:
            raise ValueError(f"{path}: unsupported image type")
        return cls(Path(path).read_bytes(), media_type)

    @staticmethod
    def found_in(value: object) -> tuple["Image", ...]:
        """The images a value carries: itself, or the items of a sequence (not a string) that are images."""
        return attached(Image, value)


@dataclass(frozen=True)
class Audio:
    data: bytes
    media_type: AudioType

    @classmethod
    def read(cls, path: str | Path) -> "Audio":
        """Load an audio file, taking the media type from its extension."""
        if (media_type := audio_type(_extension(path))) is None:
            raise ValueError(f"{path}: unsupported audio type")
        return cls(Path(path).read_bytes(), media_type)

    @classmethod
    def pcm16(cls, data: bytes, rate: int = RATE) -> "Audio":
        """Raw 16-bit mono PCM as a WAV clip, the form speech models stream in and out."""
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(rate)
            file.writeframes(data)
        return cls(buffer.getvalue(), "audio/wav")

    @staticmethod
    def found_in(value: object) -> tuple["Audio", ...]:
        """The audio clips a value carries: itself, or the items of a sequence (not a string) that are audio."""
        return attached(Audio, value)


@dataclass(frozen=True)
class File:
    """A file the model reads itself where the provider can; elsewhere it gets `text` instead."""

    data: bytes
    media_type: FileType = "application/pdf"
    name: str = "file.pdf"
    text: str | None = None
    """The file as text, for providers that take no files; without it, they refuse it."""

    @classmethod
    def read(cls, path: str | Path) -> "File":
        """Load a PDF file, named after it."""
        if (media_type := file_type(_extension(path))) is None:
            raise ValueError(f"{path}: unsupported file type")
        return cls(Path(path).read_bytes(), media_type, Path(path).name)

    @staticmethod
    def found_in(value: object) -> tuple["File", ...]:
        """The files a value carries: itself, or the items of a sequence (not a string) that are files."""
        return attached(File, value)


def image_type(media: str) -> ImageType | None:
    """`media` when it is an image type virtus takes, else `None`."""
    return _typed(_IMAGE, media)


def audio_type(media: str) -> AudioType | None:
    """`media` when it is an audio type virtus takes, else `None`."""
    return _typed(_AUDIO, media)


def file_type(media: str) -> FileType | None:
    """`media` when it is a file type virtus takes, else `None`."""
    return _typed(_FILE, media)


def transcribed(content: str, files: Sequence[File]) -> str:
    """`content` followed by the text of each file, for a model that cannot read the files themselves."""
    for file in files:
        if file.text is None:
            raise TypeError(f"{file.name}: this provider takes no files, and the file has no text")
    return "\n\n".join([content, *(f"[file {d.name}]\n{d.text}" for d in files)])


def attached[T](kind: type[T], value: object) -> tuple[T, ...]:
    if isinstance(value, kind):
        return (value,)
    if isinstance(value, Sequence) and not isinstance(value, str):
        return tuple(v for v in value if isinstance(v, kind))
    return ()


def placeholder(value: object) -> str | None:
    """How a media value reads in text: `[image]`, `[audio]` or `[file]`; `None` for anything else."""
    if Image.found_in(value):
        return "[image]"
    if Audio.found_in(value):
        return "[audio]"
    if File.found_in(value):
        return "[file]"
    return None


@dataclass(frozen=True)
class UserMessage:
    content: str
    images: tuple[Image, ...] = ()
    audio: tuple[Audio, ...] = ()
    files: tuple[File, ...] = ()


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str
    """Raw JSON, exactly as produced by the model; validated by the tool."""


@dataclass(frozen=True)
class Usage:
    """Tokens one provider call consumed: the prompt as `input`, the reply as `output`."""

    input: int = 0
    output: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.input + other.input, self.output + other.output)


@dataclass(frozen=True)
class AssistantMessage:
    content: str = ""
    """The text, or the transcript when the answer is spoken."""
    tool_calls: tuple[ToolCall, ...] = ()
    images: tuple[Image, ...] = ()
    audio: Audio | None = None
    usage: Usage | None = None
    """What the call that produced this message consumed, when the provider reports it."""


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool = False
    images: tuple[Image, ...] = ()
    audio: tuple[Audio, ...] = ()
    files: tuple[File, ...] = ()
    tools: tuple[str, ...] = ()
    """Deferred tools this result loads, by name; usable from the next step on. See `Request.deferred`."""


@dataclass(frozen=True)
class TextDelta:
    """A fragment of assistant text, streamed before its complete `AssistantMessage`."""

    content: str


@dataclass(frozen=True)
class AudioDelta:
    """A fragment of the spoken answer, streamed before the `AssistantMessage` carrying the whole clip."""

    data: bytes


@dataclass(frozen=True)
class ToolCallDelta:
    """A fragment of a tool call's arguments, streamed before the `AssistantMessage` carrying the whole call.

    The id and name are known from the first fragment, whose `arguments` may be empty.
    """

    id: str
    name: str
    arguments: str


type Delta = TextDelta | AudioDelta | ToolCallDelta
type Message = UserMessage | AssistantMessage | ToolResult
type Event = Delta | Message


_IMAGE = TypeAdapter(ImageType)
_AUDIO = TypeAdapter(AudioType)
_FILE = TypeAdapter(FileType)

_EXTENSIONS = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".aac": "audio/aac",
    ".pdf": "application/pdf",
}


def _extension(path: str | Path) -> str:
    """The media type a file's extension names, or an empty string."""
    return _EXTENSIONS.get(Path(path).suffix.lower(), "")


def _typed[T](adapter: TypeAdapter[T], media: str) -> T | None:
    try:
        return adapter.validate_python(media)
    except ValidationError:
        return None
