# What has run, and what has not

Every row says what was run and where. Most of the runs on Reactor were made with
earlier versions of this code. The current version of FlashCUA has been deployed
on one B200 and run once each through `bench/reaction` (31 hits, median
181 ms), `bench/browser` (30 targets, none missed, 189 ms on average), the public
Aim Trainer (212 ms on average) and `bench/screens` (9 of 9). The current
version of Holo4 has not run on a GPU. Both model packages pass `reactor validate`.

| Piece | State |
| --- | --- |
| Client contract, step gates, speech handling (`model/bluediver.py`) | Written; tested without a GPU |
| Conversation policy, tool-call parsing, utterance detection (`model/bluediver_model.py`) | Written; tested without a GPU |
| FlashCUA pilot (`model/bluediver_flashcua*.py`, `model/flashcua/`) | Run on one B200 on Reactor on 27 December 2026: the tests in the [README](README.md#how-fast-it-is), and tasks on public websites. The macOS app has opened a session with it, but no task result was checked |
| Browser window (`clients/python/browser.py`) | Run against the deployed model with Chrome on macOS |
| Switching models | Python client: short names run with FlashCUA. The macOS menu is tested, but not run on a real desktop |
| Holo4 engine wrapper for vLLM (`model/bluediver_backend.py`) | Run on one B200 on Reactor: the warm-up and a 30-click benchmark |
| Warm-up at load and memory lines (`model/bluediver_diagnostics.py`) | Run on Reactor |
| Stuck-step stacks | Tested without a GPU |
| The Holo4 image | Builds and starts on Reactor |
| One request per utterance to the speech service (the earlier listener, kept as the fallback) | Three recorded phrases, three times each, heard correctly from a deployment |
| Transcribing while the user speaks, over one connection (`LiveListener`, `LiveHearing`) | Run from a deployment with the pilot, two sessions. "Stop" ended a task 0.43 s after the word, against 1.5 s with one request per utterance; a spoken instruction started its task 1.16 s after the last word, against 1.40 s. It mishears more: 4 of 21 phrases had a wrong word, and one of them made the pilot tick the wrong item |
| Acting on the one-shot model's words while the live one listens (`listener.final`, the default) | Run from a deployment with the pilot: 24 of 24 tasks, a task starting 0.92 s after the last word and ending 0.59 s after "stop", against 1.48 s for both with one request per utterance; no word misheard in 21 phrases |
| Voice timings with Holo4 (`bench/voice`) | Run from a deployment with both listeners, 24 tasks each, twice |
| Python client and synthetic desktop | Run against the deployed model: one task to its end, and the benchmark |
| Check before a task is done, ignoring what moves by itself, spoken answer to every confirmation | Run on Reactor |
| Local desktop control (`LocalComputer`) | Written; **never run** |
| Reaction benchmark (`bench/reaction`) | Run against the deployed model |
| Timing on drawn applications, Holo4 (`bench/timing`) | Run against the deployed model: 644 ms from an instruction to the first action, 402 ms from something appearing to the click, 434 ms when the pilot was waiting |
| Ending a wait when the screen changes (both clients) | Python client run with the pilot: a notice appearing while it waited was clicked in a median of 434 ms, all 40 within 492 ms, against 1560 ms before. The macOS client's is tested only |
| Tasks in simulated applications, Holo4 (`bench/screens`) | v0.3.4: 36 of 36 on Reactor, three runs of twelve tasks. Earlier versions: 39 of 40; the failure ticked the wrong item |
| Doing nothing when the task cannot be done | v0.3.4: 30 of 30, three such tasks ten times each; 28 of 30 before a prompt rule and a check were added |
| Telling the pilot when several actions in a row changed nothing | In v0.3.4; no run took more than 4 steps to give up, against 21 and 26 before. Its own part in that was not measured apart |
| Filming a run of the simulated applications (`bench/screens/film.py`) | Run against the deployed model, twice |
| Pilot measurement (`bench/pilot`) | Written; request path dry-run against a local stub only |
| macOS app: the loop, confirmations, stop, the keyboard checks, the pause for speech (`clients/macos`) | Written; whole sessions run against a stand-in pilot and listener on a desktop in memory, by text and by recorded voice |
| macOS app: panel, screen capture, pointer and keyboard | [Tested on a Mac mini](clients/macos/README.md#what-has-run) with a click target, TextEdit and Safari. The Stop button interrupted an edit. |
| macOS app: giving permissions by dragging the icon | Done on a Mac mini with macOS 27.2: both permissions were accepted |
| macOS app: the growing prompt box, the new panel, moving the pointer without a pause, **Always Allow** | Tested, and the panel drawn to an image; not run on a real desktop |
| macOS app: Escape, control names, microphone, hidden applications and overlay | Not independently verified on a real desktop |
| OSWorld numbers | Not run |
