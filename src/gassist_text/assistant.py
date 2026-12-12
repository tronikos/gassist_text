"""Async bidirectional streaming client for the Google Assistant Embedded API."""

import asyncio
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
)
import contextlib
from dataclasses import dataclass
from enum import StrEnum
import math
import struct
from types import TracebackType
from typing import TypeAlias

import google.oauth2.credentials
import grpc.aio

from google.assistant.embedded.v1alpha2 import (
    embedded_assistant_pb2,
    embedded_assistant_pb2_grpc,
)

from . import assistant_helpers
from ._channel import (
    ASSISTANT_API_ENDPOINT,
    DEFAULT_GRPC_DEADLINE,
    _AsyncChannelBase,
)

PLAYING = embedded_assistant_pb2.ScreenOutConfig.PLAYING
MAX_AUDIO_IN_CHUNK_SIZE = 32000
_PCM16_SAMPLE_WIDTH = 2
_SILENCE_CHUNK_TARGET_SEC = 0.1
_MAX_WAV_HEADER_BYTES = 4096

_GRPC_WRITE_ERRORS = (
    grpc.aio.AioRpcError,
    grpc.aio.UsageError,
    asyncio.InvalidStateError,
)

_AssistCall: TypeAlias = grpc.aio.StreamStreamCall[
    embedded_assistant_pb2.AssistRequest,
    embedded_assistant_pb2.AssistResponse,
]


class AudioOutEncoding(StrEnum):
    """Supported audio encodings for Assistant audio responses."""

    LINEAR16 = "linear16"
    MP3 = "mp3"
    OPUS_IN_OGG = "opus_in_ogg"


class MicrophoneMode(StrEnum):
    """Microphone state requested by the Assistant after a turn."""

    UNSPECIFIED = "unspecified"
    CLOSE_MICROPHONE = "close_microphone"
    DIALOG_FOLLOW_ON = "dialog_follow_on"


@dataclass(frozen=True, slots=True)
class EndOfUtteranceEvent:
    """Server detected the end of the user's spoken utterance."""


@dataclass(frozen=True, slots=True)
class TranscriptEvent:
    """Interim or final speech recognition transcript for the user's audio."""

    text: str
    is_final: bool


@dataclass(frozen=True, slots=True)
class AudioOutEvent:
    """A chunk of Assistant response audio."""

    audio: bytes


@dataclass(frozen=True, slots=True)
class DialogStateEvent:
    """Dialog state returned by the Assistant for this turn."""

    text: str
    conversation_state: bytes | None
    microphone_mode: MicrophoneMode


@dataclass(frozen=True, slots=True)
class ScreenOutEvent:
    """HTML visual output returned by the Assistant when display is enabled."""

    html: bytes


AssistEvent: TypeAlias = (
    EndOfUtteranceEvent
    | TranscriptEvent
    | AudioOutEvent
    | DialogStateEvent
    | ScreenOutEvent
)

_AUDIO_OUT_ENCODING_TO_PROTO: dict[
    AudioOutEncoding, embedded_assistant_pb2.AudioOutConfig.Encoding.ValueType
] = {
    AudioOutEncoding.LINEAR16: embedded_assistant_pb2.AudioOutConfig.LINEAR16,
    AudioOutEncoding.MP3: embedded_assistant_pb2.AudioOutConfig.MP3,
    AudioOutEncoding.OPUS_IN_OGG: embedded_assistant_pb2.AudioOutConfig.OPUS_IN_OGG,
}

_PROTO_TO_MICROPHONE_MODE: dict[
    embedded_assistant_pb2.DialogStateOut.MicrophoneMode.ValueType, MicrophoneMode
] = {
    embedded_assistant_pb2.DialogStateOut.MICROPHONE_MODE_UNSPECIFIED: MicrophoneMode.UNSPECIFIED,
    embedded_assistant_pb2.DialogStateOut.CLOSE_MICROPHONE: MicrophoneMode.CLOSE_MICROPHONE,
    embedded_assistant_pb2.DialogStateOut.DIALOG_FOLLOW_ON: MicrophoneMode.DIALOG_FOLLOW_ON,
}


class _WavHeaderStripper:
    """Strip a leading RIFF/WAVE header from a LINEAR16 stream, if present.

    Google's Embedded Assistant API normally returns raw little-endian PCM for
    LINEAR16, in which case the first chunk passes straight through with zero
    buffering. If a RIFF/WAVE header is ever prepended, this strips everything
    through the ``data`` chunk header before yielding raw PCM bytes.
    """

    def __init__(self) -> None:
        self._done = False
        self._buf = bytearray()

    def process(self, data: bytes) -> bytes:
        """Strip any leading WAV header from ``data`` and return raw PCM bytes."""
        if self._done or not data:
            return data

        self._buf.extend(data)

        # Fast-path reject: raw PCM does not begin with "RIFF".
        prefix_len = min(len(self._buf), 4)
        if self._buf[:prefix_len] != b"RIFF"[:prefix_len]:
            return self._finish_passthrough()

        if len(self._buf) < 12:
            return b""

        if self._buf[8:12] != b"WAVE":
            return self._finish_passthrough()

        # Walk RIFF subchunks starting at offset 12 until we find "data".
        pos = 12
        while True:
            if pos > _MAX_WAV_HEADER_BYTES:
                return self._finish_passthrough()
            if len(self._buf) < pos + 8:
                return b""
            chunk_id = bytes(self._buf[pos : pos + 4])
            chunk_size: int = struct.unpack_from("<I", self._buf, pos + 4)[0]
            if chunk_id == b"data":
                pcm = bytes(self._buf[pos + 8 :])
                self._buf.clear()
                self._done = True
                return pcm
            if chunk_size > _MAX_WAV_HEADER_BYTES:
                return self._finish_passthrough()
            # RIFF chunks are padded to an even byte boundary.
            pos += 8 + chunk_size + (chunk_size % 2)

    def flush(self) -> bytes:
        """Flush any bytes buffered while waiting to identify a header."""
        if self._done or not self._buf:
            return b""
        return self._finish_passthrough()

    def _finish_passthrough(self) -> bytes:
        data = bytes(self._buf)
        self._buf.clear()
        self._done = True
        return data


async def _anext_chunk(iterator: AsyncIterator[bytes]) -> bytes:
    """Await the next bytes chunk from an async iterator."""
    return await anext(iterator)


class _AudioSender:
    """Manage request-side audio streaming, silence padding, and half-closing."""

    def __init__(
        self,
        call: _AssistCall,
        config_req: embedded_assistant_pb2.AssistRequest,
        *,
        sample_rate: int,
        chunk_size: int,
        trailing_silence_max_sec: float,
    ) -> None:
        self._call = call
        self._config_req = config_req
        self._sample_rate = sample_rate
        self._chunk_size = chunk_size
        self._trailing_silence_max_sec = trailing_silence_max_sec
        self.eou_event = asyncio.Event()
        self.error: BaseException | None = None
        self._done_writing_called = False
        self._cancelled_by_owner = False
        self._task: asyncio.Task[None] | None = None
        self._read_task: asyncio.Task[bytes] | None = None

    def start(self, stream: AsyncIterable[bytes]) -> None:
        """Start streaming config and audio chunks in a background task."""
        self._task = asyncio.create_task(self._run(stream))

    async def write_request(self, req: embedded_assistant_pb2.AssistRequest) -> bool:
        """Write one request frame, returning False if the stream already closed."""
        if self._call.done():
            return False
        assistant_helpers.log_assist_request_without_audio(req)
        try:
            await self._call.write(req)
        except _GRPC_WRITE_ERRORS:
            return False
        return True

    async def done_writing(self) -> None:
        """Half-close the request stream at most once."""
        if not self._done_writing_called:
            self._done_writing_called = True
            with contextlib.suppress(*_GRPC_WRITE_ERRORS):
                await self._call.done_writing()

    async def stop_on_eou(self) -> None:
        """Stop reading audio and wait for the writer to half-close cleanly.

        Never cancels the writer task itself because cancelling an in-flight
        grpc.aio ``call.write()`` or ``call.done_writing()`` cancels the entire
        RPC. Only any pending read from ``audio_in`` is cancelled; in-flight
        gRPC writes finish before half-closing.
        """
        if self.eou_event.is_set():
            return
        self.eou_event.set()
        if self._read_task is not None and not self._read_task.done():
            self._read_task.cancel()
        if self._task is not None:
            await asyncio.shield(self._task)
        await self.done_writing()

    async def cancel_and_wait(self) -> None:
        """Cancel the sender task if still running and await its cleanup."""
        self._cancelled_by_owner = True
        if self._read_task is not None and not self._read_task.done():
            self._read_task.cancel()
        if self._task is None:
            return
        if not self._task.done():
            self._task.cancel()
        current = asyncio.current_task()
        cancelling_before = current.cancelling() if current is not None else 0
        try:
            await self._task
        except asyncio.CancelledError:
            # Re-raise if our caller was cancelled while awaiting cleanup;
            # suppress only the CancelledError originating from self._task.
            if not self._task.cancelled() or (
                current is not None and current.cancelling() > cancelling_before
            ):
                raise

    async def _next_chunk(self, iterator: AsyncIterator[bytes]) -> bytes | None:
        """Read one chunk from ``iterator``, unblocking immediately on EOU."""
        if self.eou_event.is_set():
            return None
        read_task = asyncio.create_task(_anext_chunk(iterator))
        self._read_task = read_task
        try:
            return await read_task
        except StopAsyncIteration:
            return None
        except asyncio.CancelledError:
            if not read_task.done():
                read_task.cancel()
                with contextlib.suppress(BaseException):
                    await read_task
            current = asyncio.current_task()
            if (
                self.eou_event.is_set()
                and not self._cancelled_by_owner
                and (current is None or current.cancelling() == 0)
            ):
                return None
            raise
        finally:
            self._read_task = None

    async def _iter_rechunked(
        self, stream: AsyncIterable[bytes]
    ) -> AsyncGenerator[bytes, None]:
        """Buffer and split audio chunks into frames of at most ``chunk_size`` bytes."""
        iterator = aiter(stream)
        buf = bytearray()
        while not self.eou_event.is_set():
            chunk = await self._next_chunk(iterator)
            if chunk is None:
                break
            if not chunk:
                continue
            buf.extend(chunk)
            while len(buf) >= self._chunk_size:
                if self.eou_event.is_set():
                    return
                frame = bytes(buf[: self._chunk_size])
                del buf[: self._chunk_size]
                yield frame
        if buf and not self.eou_event.is_set():
            yield bytes(buf)

    async def _run(self, stream: AsyncIterable[bytes]) -> None:
        try:
            if not await self.write_request(self._config_req):
                return

            async with contextlib.aclosing(self._iter_rechunked(stream)) as frames:
                async for frame in frames:
                    if not await self.write_request(
                        embedded_assistant_pb2.AssistRequest(audio_in=frame)
                    ):
                        return

            if not self.eou_event.is_set() and self._trailing_silence_max_sec > 0:
                if not await self._pad_trailing_silence():
                    return

            await self.done_writing()
        except BaseException as exc:
            if self._cancelled_by_owner:
                if isinstance(exc, asyncio.CancelledError):
                    raise
                return
            self.error = exc
            self._call.cancel()

    async def _pad_trailing_silence(self) -> bool:
        """Stream zero-PCM silence chunks until EOU or ``trailing_silence_max_sec``.

        Half-closing before Google emits END_OF_UTTERANCE causes the server to
        hang until the RPC deadline. Padding with silence lets Google detect end
        of speech (or silence timeout) cleanly.
        """
        bytes_per_sec = self._sample_rate * _PCM16_SAMPLE_WIDTH
        sample_align = min(_PCM16_SAMPLE_WIDTH, self._chunk_size)
        target_chunk = max(
            sample_align,
            int(bytes_per_sec * _SILENCE_CHUNK_TARGET_SEC),
        )
        silence_chunk_size = min(target_chunk, self._chunk_size)
        silence_chunk_size -= silence_chunk_size % sample_align
        silence_chunk_size = max(sample_align, silence_chunk_size)

        max_bytes = int(bytes_per_sec * self._trailing_silence_max_sec)
        max_bytes -= max_bytes % sample_align
        sent_silence = 0

        while sent_silence < max_bytes and not self.eou_event.is_set():
            frame_size = min(silence_chunk_size, max_bytes - sent_silence)
            frame_size -= frame_size % sample_align
            if frame_size <= 0:
                break
            if not await self.write_request(
                embedded_assistant_pb2.AssistRequest(audio_in=b"\x00" * frame_size)
            ):
                return False
            sent_silence += frame_size
            interval = frame_size / bytes_per_sec
            try:
                await asyncio.wait_for(self.eou_event.wait(), timeout=interval)
                break
            except TimeoutError:
                pass
        return True


def _extract_response_events(
    resp: embedded_assistant_pb2.AssistResponse,
    *,
    audio_out_encoding: AudioOutEncoding | None,
    wav_stripper: _WavHeaderStripper | None,
    display: bool,
) -> list[AssistEvent]:
    """Convert non-EOU fields of one AssistResponse into typed events."""
    events: list[AssistEvent] = []

    if resp.speech_results:
        transcript = "".join(r.transcript for r in resp.speech_results)
        if transcript:
            is_final = all(r.stability >= 1.0 for r in resp.speech_results)
            events.append(TranscriptEvent(text=transcript, is_final=is_final))

    if audio_out_encoding is not None and resp.audio_out.audio_data:
        audio_data = resp.audio_out.audio_data
        if wav_stripper is not None:
            audio_data = wav_stripper.process(audio_data)
        if audio_data:
            events.append(AudioOutEvent(audio=audio_data))

    if display and resp.screen_out.data:
        events.append(ScreenOutEvent(html=resp.screen_out.data))

    if resp.HasField("dialog_state_out"):
        dso = resp.dialog_state_out
        events.append(
            DialogStateEvent(
                text=dso.supplemental_display_text,
                conversation_state=dso.conversation_state or None,
                microphone_mode=_PROTO_TO_MICROPHONE_MODE.get(
                    dso.microphone_mode, MicrophoneMode.UNSPECIFIED
                ),
            )
        )

    return events


class AssistantAsync(_AsyncChannelBase):
    """Async streaming client for the Google Assistant Embedded API.

    Unlike :class:`TextAssistantAsync`, instances hold no per-conversation
    state and are safe to share across concurrent :meth:`assist_stream` calls
    over a single multiplexed HTTP/2 gRPC channel.
    """

    def __init__(
        self,
        credentials: google.oauth2.credentials.Credentials | None = None,
        *,
        access_token_provider: Callable[[], Awaitable[str]] | None = None,
        device_model_id: str = "default",
        device_id: str = "default",
        deadline_sec: float = DEFAULT_GRPC_DEADLINE,
        api_endpoint: str = ASSISTANT_API_ENDPOINT,
    ) -> None:
        """Initialize the streaming Assistant client.

        Exactly one of ``credentials`` or ``access_token_provider`` must be
        provided. When ``access_token_provider`` is given, it is awaited at the
        start of each :meth:`assist_stream` call to obtain a fresh OAuth2 access
        token attached as per-RPC ``authorization`` metadata, allowing token
        rotation without recreating the underlying gRPC channel.
        """
        if (credentials is None) == (access_token_provider is None):
            raise ValueError(
                "Exactly one of credentials or access_token_provider must be provided"
            )
        super().__init__(credentials, api_endpoint)
        self._access_token_provider = access_token_provider
        self.device_model_id = device_model_id
        self.device_id = device_id
        self.deadline = deadline_sec

    async def __aenter__(self) -> "AssistantAsync":  # noqa: D105
        return self

    async def __aexit__(  # noqa: D105
        self,
        etype: type[BaseException] | None,
        e: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    def assist_stream(
        self,
        *,
        language_code: str = "en-US",
        text_query: str | None = None,
        audio_in: AsyncIterable[bytes] | None = None,
        audio_in_sample_rate: int = 16000,
        conversation_state: bytes | None = None,
        audio_out_encoding: AudioOutEncoding | None = None,
        audio_out_sample_rate: int = 16000,
        volume_percentage: int = 100,
        display: bool = False,
        trailing_silence_max_sec: float = 10.0,
        audio_in_chunk_size: int = 3200,
    ) -> AsyncGenerator[AssistEvent, None]:
        """Run one bidirectional streaming Assist turn and yield typed events."""
        if (text_query is None) == (audio_in is None):
            raise ValueError("Exactly one of text_query or audio_in must be provided")
        if not 1 <= audio_in_chunk_size <= MAX_AUDIO_IN_CHUNK_SIZE:
            raise ValueError(
                f"audio_in_chunk_size must be between 1 and {MAX_AUDIO_IN_CHUNK_SIZE}"
            )
        if not math.isfinite(trailing_silence_max_sec) or trailing_silence_max_sec < 0:
            raise ValueError(
                "trailing_silence_max_sec must be a finite non-negative number"
            )
        if audio_in is not None and audio_in_sample_rate <= 0:
            raise ValueError("audio_in_sample_rate must be positive")

        config = self._build_config(
            language_code=language_code,
            text_query=text_query,
            audio_in_sample_rate=audio_in_sample_rate,
            conversation_state=conversation_state,
            audio_out_encoding=audio_out_encoding,
            audio_out_sample_rate=audio_out_sample_rate,
            volume_percentage=volume_percentage,
            display=display,
        )
        return self._assist_stream(
            config=config,
            audio_in=audio_in,
            audio_in_sample_rate=audio_in_sample_rate,
            audio_out_encoding=audio_out_encoding,
            display=display,
            trailing_silence_max_sec=trailing_silence_max_sec,
            audio_in_chunk_size=audio_in_chunk_size,
        )

    def _build_config(
        self,
        *,
        language_code: str,
        text_query: str | None,
        audio_in_sample_rate: int,
        conversation_state: bytes | None,
        audio_out_encoding: AudioOutEncoding | None,
        audio_out_sample_rate: int,
        volume_percentage: int,
        display: bool,
    ) -> embedded_assistant_pb2.AssistConfig:
        """Build the initial AssistConfig protobuf message for a turn."""
        if audio_out_encoding is not None:
            audio_out_config = embedded_assistant_pb2.AudioOutConfig(
                encoding=_AUDIO_OUT_ENCODING_TO_PROTO[audio_out_encoding],
                sample_rate_hertz=audio_out_sample_rate,
                volume_percentage=volume_percentage,
            )
        else:
            # Google Assistant rejects requests without a valid audio_out_config
            # even when the caller does not want audio output.
            audio_out_config = embedded_assistant_pb2.AudioOutConfig(
                encoding=embedded_assistant_pb2.AudioOutConfig.MP3,
                sample_rate_hertz=24000,
                volume_percentage=volume_percentage,
            )

        dialog_state_in = embedded_assistant_pb2.DialogStateIn(
            language_code=language_code,
            conversation_state=conversation_state or b"",
            is_new_conversation=conversation_state is None,
        )
        device_config = embedded_assistant_pb2.DeviceConfig(
            device_id=self.device_id,
            device_model_id=self.device_model_id,
        )

        if text_query is not None:
            config = embedded_assistant_pb2.AssistConfig(
                audio_out_config=audio_out_config,
                dialog_state_in=dialog_state_in,
                device_config=device_config,
                text_query=text_query,
            )
        else:
            config = embedded_assistant_pb2.AssistConfig(
                audio_in_config=embedded_assistant_pb2.AudioInConfig(
                    encoding=embedded_assistant_pb2.AudioInConfig.LINEAR16,
                    sample_rate_hertz=audio_in_sample_rate,
                ),
                audio_out_config=audio_out_config,
                dialog_state_in=dialog_state_in,
                device_config=device_config,
            )

        if display:
            config.screen_out_config.screen_mode = PLAYING
        return config

    async def _assist_stream(
        self,
        *,
        config: embedded_assistant_pb2.AssistConfig,
        audio_in: AsyncIterable[bytes] | None,
        audio_in_sample_rate: int,
        audio_out_encoding: AudioOutEncoding | None,
        display: bool,
        trailing_silence_max_sec: float,
        audio_in_chunk_size: int,
    ) -> AsyncGenerator[AssistEvent, None]:
        """Execute the gRPC stream and yield AssistEvent messages."""
        metadata: tuple[tuple[str, str], ...] | None = None
        if self._access_token_provider is not None:
            token = await self._access_token_provider()
            metadata = (("authorization", f"Bearer {token}"),)

        stub = embedded_assistant_pb2_grpc.EmbeddedAssistantStub(
            await self._get_channel()
        )
        call = stub.Assist(None, timeout=self.deadline, metadata=metadata)
        config_req = embedded_assistant_pb2.AssistRequest(config=config)
        sender = _AudioSender(
            call,
            config_req,
            sample_rate=audio_in_sample_rate,
            chunk_size=audio_in_chunk_size,
            trailing_silence_max_sec=trailing_silence_max_sec,
        )
        wav_stripper = (
            _WavHeaderStripper()
            if audio_out_encoding is AudioOutEncoding.LINEAR16
            else None
        )

        try:
            if audio_in is not None:
                sender.start(audio_in)
            elif await sender.write_request(config_req):
                await sender.done_writing()

            async for resp in call:
                assistant_helpers.log_assist_response_without_audio(resp)

                if (
                    resp.event_type
                    == embedded_assistant_pb2.AssistResponse.END_OF_UTTERANCE
                ):
                    await sender.stop_on_eou()
                    if sender.error is not None:
                        raise sender.error
                    yield EndOfUtteranceEvent()

                for event in _extract_response_events(
                    resp,
                    audio_out_encoding=audio_out_encoding,
                    wav_stripper=wav_stripper,
                    display=display,
                ):
                    yield event

            if wav_stripper is not None:
                remaining_audio = wav_stripper.flush()
                if remaining_audio:
                    yield AudioOutEvent(audio=remaining_audio)

            sender_err = sender.error
            await sender.cancel_and_wait()
            if sender_err is not None:
                raise sender_err
        except grpc.aio.AioRpcError:
            sender_err = sender.error
            await sender.cancel_and_wait()
            if sender_err is not None:
                raise sender_err from None
            raise
        except asyncio.CancelledError:
            current = asyncio.current_task()
            outer_cancelled = current is not None and current.cancelling() > 0
            sender_err = sender.error
            await sender.cancel_and_wait()
            if not outer_cancelled and sender_err is not None:
                raise sender_err from None
            raise
        finally:
            call.cancel()
            await sender.cancel_and_wait()
