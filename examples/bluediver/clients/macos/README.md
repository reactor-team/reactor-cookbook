# BlueDiver for macOS

A small menu-bar app that lets the BlueDiver model drive this Mac. It shares
the main display and optionally the microphone. It runs each chunk with
the real pointer and keyboard, then reports the outcome. You say what to do, or type it in a
floating panel. A line of text over the screen says what it is doing and what
it heard, and a ring shows where it acts.

> **Early preview.** Earlier builds on a Mac mini followed typed
> instructions in TextEdit and Safari. The microphone was off.
> See [What has run](#what-has-run).

## You stay in charge

- **Use Stop in the panel** to interrupt a task. The menu also offers Stop.
  Escape is intended to work across applications, but a simulated Escape
  in TextEdit did not dismiss a pending confirmation. A physical Escape
  key has not been verified.
- **Your hand wins.** A click, a key or a scroll of yours cuts the chunk short,
  and the model waits until you have been still for a second. Moving the
  pointer does not interrupt it.
- **Your voice wins.** It stops acting the moment it hears you start to speak,
  and goes on only once it knows what you said.
- **It asks first** when the model flags a chunk, when a rule in
  [`shared/confirm_rules.json`](../../shared/confirm_rules.json) matches, and
  when the control under a click is really called send, delete, pay or the
  like. The name is read from macOS, not taken from the model, so a send
  button the model calls "blue arrow icon" is still caught where the
  application names its controls. You can answer aloud.
- **It can remember a yes.** **Always Allow** covers the same action in the same
  application from then on. Allowing Return in a chat app or a browser therefore
  lets it send or submit with Return there, unless the model flags it. Use **Just
  Once** if you want to be asked. For a chunk the model flagged, it covers only
  the same named control or shortcut in a window with the same title. Clicking
  send, delete, pay and the like, deleting shortcuts and destructive commands are
  asked about every time. **Forget Allowed Actions** in the menu clears the list.
- **It refuses keyboard input when macOS identifies a password field.**
  Apps can misreport the focused control. Keep sensitive windows closed.
- **It types only into a text field.** If the keyboard is on something else,
  nothing is typed and the model is told. If macOS cannot say where the
  keyboard is, you are asked.
- **Capture filters exclude known password managers.** A newly opened app
  may be missing from the shared screen if the filter fails to refresh. Add an application with
  `defaults write inc.reactor.bluediver hidden -array-add <bundle identifier>`.
- **A session ends by itself** after five minutes with no task, or when you
  end it. The screen and the microphone leave this Mac only while one is open,
  and the capture filter excludes the app’s own windows.

If focus changes during an approved keyboard sequence, BlueDiver interrupts
it. An integration that changes focus with a shortcut should send that
shortcut separately and wait for a fresh screen before typing.

Limits: an application that names none of its controls gets no help from the
name check, and many web pages are like that. Key names are sent by their
place on a US keyboard, so a shortcut can differ on another layout. Only the
main display is used. With the microphone button on, everything said near the microphone
during a session is taken as an instruction.

## Build and run

Use macOS 14 or later with Swift 6 or later. From `clients/macos` run

```sh
scripts/test.sh
BLUEDIVER_SIGN_IDENTITY=- scripts/build.sh
```

This creates a locally signed `build/BlueDiver.app`. Follow the
[build guide](../../BUILDING.md#first-task) to set the deployment name and
key, then launch through macOS. Quit any existing copy first.

```sh
swift scripts/run.swift
```

To make BlueDiver easy to find in System Settings, put it in Applications and
start that copy instead:

```sh
BLUEDIVER_SIGN_IDENTITY=- scripts/build.sh --install
swift scripts/run.swift --installed
```

For a repeatable test, add `--task "Click the red square"`. BlueDiver sends that
instruction once it is ready, asks for the same confirmations, and writes what the
panel says to the system log under `inc.reactor.bluediver`.

For a local runtime on this Mac, use `open build/BlueDiver.app --args --local`.
Running the executable directly can change which permissions macOS sees.

BlueDiver needs two permissions: control of the pointer and keyboard (called
Accessibility or Device Control and Data Access), and Screen & System Audio
Recording. While one is missing, launching BlueDiver opens System Settings on the
right list with a card beside it. **Allow…** in the panel does the same. Drag the BlueDiver icon from the card into the list.
The card then moves on to the second permission, and BlueDiver reopens by itself
when both are allowed. If macOS offers to reopen it, you can accept.

You can also use **Show in Finder** and add the running copy with **+**. Before
**Start** is enabled, the app checks that macOS can list the main display. This
check sends no screen data to Reactor.

The microphone is optional. Click its button in the panel before **Start**, and macOS
asks for access. It works only if the deployment has
[a speech key](../../README.md#talk-to-it). Without one there is no warning: nothing is
understood, and BlueDiver pauses for about three seconds whenever it hears a sound.

Without an Apple Development certificate the signature changes with every build, so
macOS asks for both permissions again. An entry from an older build looks
turned on but allows nothing. Dragging the icon replaces it.

**Ready to connect** means the Mac has the required permissions and local
settings. Check the deployment beside the status. Reactor verifies access
when you press **Start**. If the project or account is wrong, follow the
[account checks](../../DEPLOY.md#1-prepare-the-machine-and-account), quit
BlueDiver and launch it again from the configured terminal.

BlueDiver makes up to three connection attempts for temporary errors,
including HTTP 429. It waits two seconds, then four, or longer if Reactor
asks. If the requested wait exceeds 15 seconds, it stops. Use **Cancel**
to stop connecting. Your instruction stays in the field after cancellation
or failure. BlueDiver never automatically resends a desktop task.

During a task the panel names the input that interrupted it. It goes on
once you have not clicked, scrolled or typed for a second.
If the keyboard destination changed, BlueDiver skips the approved action.
Speech pauses are separate and last until transcription or timeout.

With more than one deployment in [`BLUEDIVER_MODELS`](../../BUILDING.md#switch-between-models),
a menu beside the status chooses the model. The choice is remembered. It
applies from the next instruction, and changing it ends an open session.

## Rehearse without permissions

`--rehearse` runs one task on a desktop in memory, through a real session. It
touches nothing:

```sh
swift run --disable-keychain BlueDiver --rehearse --stop-after 4 "Click the red square"
```

`--answer yes|no` answers every question, `--touch-after <seconds>` plays you
taking the mouse, and `--keyboard password|elsewhere|unknown` says where the
keyboard is when the model types. `--speak <file.wav>@<seconds>` plays a
recording into the microphone track, and `--answer-aloud <file.wav>` plays one
when a question is asked. Add `--hosted` for a deployed model.

## What has run

| Piece | State |
| --- | --- |
| The loop, confirmations, stop, the keyboard checks, the pause for speech (`Sources/BlueDiverKit`) | Tested without network or desktop access |
| The Reactor session, screen and microphone tracks (`ReactorSession.swift`) | Run against a local runtime with a stand-in pilot and listener: 10 clicks in 4 s, all on the square, none after stop |
| Asking, refusing a password field, refusing to type with no text field, the user's hand | Rehearsed the same way; the model was told each outcome |
| A spoken instruction, a spoken stop, a spoken yes, a spoken correction | Rehearsed the same way with recorded phrases: no action ran after the stop began to be spoken |
| Panel, screen capture and pointer | Verified with a typed instruction and a real click on a Mac mini |
| TextEdit | Typed and selected the requested phrase. Stop cancelled a pending Return and interrupted a separate edit after Select All. |
| Safari | Entered a supplied forecast URL and navigated after approval of Return. Read five hourly temperatures correctly but described snow as mixed rain and snow. |
| Control names, physical Escape, hidden applications and overlay | Not independently verified on a real desktop |
| Giving permissions by dragging the icon | Both accepted on a Mac mini with macOS 27.2 |
| The growing prompt box, the new panel, moving the pointer without a pause, **Always Allow** | Tested, and the panel drawn to an image; not run on a real desktop |
| The real microphone (`MacMicrophone.swift`) | Written; **never run** |
| A deployed model | The click target, TextEdit and Safari checks ran on Reactor. |

In the first TextEdit run, the model reported increasing the font size
twice, but TextEdit still showed 30 points. The panel also showed Stop
after completion. The client now interprets `cmd++` as Command-Shift-=,
updates task state before refreshing the panel, and gives the confirmation
panel keyboard focus for Escape. On the next live run,
Stop returned to Send after completion and clicking Stop interrupted a task.
Physical Escape remains unverified.

In that run with v0.3.9, TextEdit showed bold text, but the model appended
24 to 12 and reported success at 1,224 points. With an explicit instruction
to select the whole number first, it set 24 points. In Safari it chose the
wrong day at first. With the date and navigation steps specified, it read
the requested temperatures and precipitation correctly. The updated model
instructions for these cases have not been tested on the live desktop.

In separate simulated tests, the deployed v0.3.9 model increased a size
from 30 to 32 points and reported that the same edit failed in a read-only
document. It distinguished snow from light rain in two forecast tables
with different temperatures and the conditions in opposite order.

On the first red-square attempt the model identified the Music icon in the Dock, and
the test window received no click. A later local preview of the decoded
video showed the square partly offscreen after a display resize. We made the
test window follow the display size, checked the preview and described the
target by its heading. The window logged one click tagged by BlueDiver, one
point from the center. The model reported the green square and "Click received".
The first attempt had no preview, so we don't know what caused that miss.

## Layout

- `Sources/BlueDiverKit` — the loop and the rules, with no Reactor and no AppKit.
  Implement its `Computer` to drive something else.
- `Sources/BlueDiver` — the app: the session, this Mac, the panel, the overlay,
  the rehearsal.
