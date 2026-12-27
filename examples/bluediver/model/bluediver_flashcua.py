"""BlueDiver with FlashCUA as its pilot, and the application Reactor serves for it.

The client contract is BlueDiver's, unchanged: the same tracks, commands and
messages, so every BlueDiver client works with either pilot. FlashCUA was made
for a live screen and paces itself, so the application hands it each fresh
frame at once.
"""

from __future__ import annotations

from bluediver import BlueDiver
from bluediver_flashcua_model import FlashCUAModel


class BlueDiverFlashCUA(BlueDiver):
    """BlueDiver on FlashCUA. Screen and microphone in, chunks of mouse and keyboard actions out."""

    model_half = FlashCUAModel
    self_paced = True
