"""Shared gRPC channel management for async Google Assistant clients."""

import asyncio
import math

import google.auth.transport.grpc
import google.auth.transport.requests
import google.oauth2.credentials
import grpc
import grpc.aio

ASSISTANT_API_ENDPOINT = "embeddedassistant.googleapis.com"
DEFAULT_GRPC_DEADLINE = 60 * 3 + 5


def _create_channel_credentials(
    credentials: google.oauth2.credentials.Credentials,
) -> grpc.ChannelCredentials:
    """Create channel credentials that authorize each call with an OAuth2 token.

    This is the credentials half of
    :func:`google.auth.transport.grpc.secure_authorized_channel`, split out so
    that it can also be used with :mod:`grpc.aio`, for which google-auth does
    not provide a helper.
    """
    metadata_plugin = google.auth.transport.grpc.AuthMetadataPlugin(  # type: ignore[no-untyped-call]
        credentials, google.auth.transport.requests.Request()
    )
    return grpc.composite_channel_credentials(
        grpc.ssl_channel_credentials(),
        grpc.metadata_call_credentials(metadata_plugin),
    )


class _AsyncChannelBase:
    """Manage a lazily created, loop-bound authorized grpc.aio channel."""

    def __init__(
        self,
        credentials: google.oauth2.credentials.Credentials | None,
        api_endpoint: str = ASSISTANT_API_ENDPOINT,
    ) -> None:
        self._credentials = credentials
        self._api_endpoint = api_endpoint
        self._channel: grpc.aio.Channel | None = None
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    def _get_lock(self) -> asyncio.Lock:
        """Return a lock bound to the currently running event loop."""
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    async def _get_channel(self) -> grpc.aio.Channel:
        """Return the gRPC channel, creating it on first use.

        A grpc.aio channel is bound to the event loop that is running when it is
        created, so it is created lazily to bind to the loop that calls the
        service rather than the one, if any, that constructed this object.
        """
        async with self._get_lock():
            if self._channel is None:
                # Creating channel credentials reads the CA bundle from disk,
                # so keep it off the event loop. When OAuth2 credentials are
                # attached at the channel level, gRPC invokes the auth metadata
                # plugin on its own thread.
                if self._credentials is not None:
                    channel_credentials = await asyncio.to_thread(
                        _create_channel_credentials, self._credentials
                    )
                else:
                    channel_credentials = await asyncio.to_thread(
                        grpc.ssl_channel_credentials
                    )
                self._channel = grpc.aio.secure_channel(
                    self._api_endpoint, channel_credentials
                )
            return self._channel

    async def close(self, grace: float | None = None) -> None:
        """Close the underlying gRPC channel, if one was opened.

        When ``grace`` is ``None``, active RPCs are cancelled immediately.
        When ``grace`` is a non-negative number of seconds, active RPCs are
        given up to that duration to finish before being cancelled.
        """
        if grace is not None and (not math.isfinite(grace) or grace < 0):
            raise ValueError("grace must be a finite non-negative number")
        async with self._get_lock():
            channel = self._channel
            self._channel = None
            if channel is not None:
                await channel.close(grace)
