# Live sessions

How to ask your own question, and what the page and its server do during a session. To set
one up, follow [Use your camera](../README.md#use-your-camera) first.

The whole path is here: a picture streams to the model, the model keeps a rolling window of
recent frames, and structured answers come back to the page. We've tested the model package's
commands with a stand-in for the weights, and the page with a stand-in for the Reactor SDK.
All four demos have also got live answers from a B200 on Reactor Serve, in [one test session with a
synthetic camera](#what-the-test-session-did). We haven't timed video questions there, or tried a
physical camera.

## Ask your own question

Model package 0.7.0 answers questions about recent video. Both commands look back over
4 to 30 seconds, using up to 16 frames.

- `set_video_question` takes a question and two to eight answers, one per line. Read
  `video_decision`.
- `set_video_event` takes something to find. Read `video_event_result`.

```js
// What the model says it's answering, and this page's own connection
let current, me, failure;
reactor.on("message", ({ type, data }) => {
  if (type === "connection_info") {
    if (me !== data.connection_id) clearAnswer();
    me = data.connection_id;
  }
  if (type === "state_update") {
    const next = data.task === "video" ? data : undefined;
    // Another question, or video from another connection
    if (next?.revision !== current?.revision || next?.source_id !== current?.source_id) clearAnswer();
    current = next;
  }
  // Every client in the session gets every result, so check whose video it's about.
  if (type !== "video_decision" || me === undefined || data.source_id !== me) return;
  if (data.revision !== current?.revision || current.source_id !== me) return;
  show(current.question, data.choice, data.probability);
});
reactor.on("error", error => {
  if (error.operation === "sendCommand") failure = error;
});

// Once the status is "ready" and your camera is published
const reply = await reactor.sendCommand("set_video_question", {
  question: "Which way does the robot move?",
  options: "left to right\nright to left\nunclear",
  window_seconds: 8,
});
// With these codes the model said no, and its question hasn't changed.
// After any other failure, it may still have taken yours.
const refusals = ["no_active_session", "invalid_question", "invalid_options", "text_too_long"];
if (!reply) notify(refusals.includes(failure?.code) ? "refused" : "unconfirmed");
```

Subscribe before you send the command. The model broadcasts `state_update` whenever its
question changes, and every result carries the `revision` of the question it answers. Show a
result only if its revision matches the latest `state_update`, and show that question next to
it. Take the old answer down when `state_update` names another revision, task or `source_id`. A
refused or unconfirmed command isn't a reason to, because the model may still be answering the old
question.

Every client in a session gets every result, and two clients can be shown the same `revision`. So
compare each result's `source_id` with your own `connection_id`, which the model sends in
`connection_info` when you connect. A `source_id` names a connection, not a camera. If your page
changes what it sends, see [Change demos in one session](#change-demos-in-one-session).

If `sendCommand` returns `undefined`, check the `code` on the `error` event:

| What happened | What it means | What to do |
| --- | --- | --- |
| **Refused**: `no_active_session`, `text_too_long`, `invalid_question` or `invalid_options` (`invalid_event` for an event) | The model's question hasn't changed | Fix the request and send it again |
| **Unconfirmed**: any other code, such as a timeout or a lost connection | The model may or may not have taken it | Keep following `state_update`. If your question doesn't appear there, send the same request again |

Sending the same request again is safe. If the model already has it, the `revision` and the
window stay as they are, and the model broadcasts `state_update` again.

This short example assumes one command at a time. `src/video-query.ts` is the full version. It
also handles calls that never finish, video whose sender isn't known, and results for a question
the page was never told about.

The model works on one of these at a time. Sending a different question or event, or
changing the window's length, replaces the last request and starts an empty window. Wait
for the answer you need before you send the next one. The first results cover less video
while the window fills, and `duration_seconds` says how much.

- The model has to pick from your list. Give it an answer for "can't tell".
- For an event, consider `present_probability` along with the times. The model gives
  times even when nothing happened, and neither output is calibrated.
- A high probability doesn't mean the answer is right. The
  [model card](https://huggingface.co/sensenova/SenseNova-Decision-4B) says to
  measure accuracy and calibration on your own data.

The authors' model takes up to 255 answers per question. The limit of eight is this Reactor
package's own.

## Change demos in one session

Every demo sends what's on the page over one `camera` track, drawn on a canvas. Only the Camera
demo uses a real camera.

| Demo | What is sent | Commands |
| --- | --- | --- |
| Chase | A drawn ball and crosshair | `set_task` with `arena` |
| Checklist | A drawing | `set_task` with `packing`, then `set_checklist` |
| Cartons | An AI-generated photo | `set_task` with `inspection` |
| Camera | Your camera | Any of the video or checklist commands |

The model can't tell when the picture on a track changes, and frames of the last one can still be
on their way. So `src/live-task.ts` makes each change in this order:

1. Stop showing answers, and draw the new picture with a new turn tag: nine small squares at the
   bottom that hold a number.
2. Send `set_task` with `inspection`, or `arena` for Chase. This also drops the last video question
   and its window.
3. Wait for a `visual_decision` with that number in `frame_turn`. If it doesn't come back within
   6 seconds, stop there. Nothing more is sent, no answer shows, and the page offers **Try again**.
4. Take the tag off and send the demo's own command. Cartons keep the tag, because each answer
   is matched to its box by `frame_turn`. Chase changes the number about 15 times a second, so each
   answer is matched to the fifteenth of a second or so that its number was up.
5. For video, hold answers back until a whole window has gone by since the model took the question,
   to reduce the chance that old frames are still in it. For a checklist, wait a second.

So after a change, a video answer takes at least as long as its window: about 5 seconds with the
usual 4. Asking something else about the same picture skips the wait. If the camera stops moving, or
another client gives the model a new task, the page takes the answer down and stops sending until you
try again.

**What this does and doesn't guarantee.** The change is approximate:

- A tag that comes back shows that the model read one frame of the new picture. It doesn't show
  that every older frame has arrived. We found nothing in the SDK or the model package that
  promises frames arrive in order, so an old one could still turn up later.
- The wait reduces mixing between the old picture and the new one. It doesn't guarantee that they
  stay separate. An old frame, or a delayed answer based on one, can still arrive after the wait.
- Carton and Chase answers carry the number that was read from their frame. Video and checklist
  answers don't. The tag has no check digit, so the page can't tell if video compression changed a
  number into another valid one.
- **Numbers repeat.** There are 255 of them, and Chase uses them up in about 17 seconds. So it
  drops an answer that comes more than 1.5 seconds after its picture, one that isn't about a newer
  picture than the last, and one that comes sooner than the model could have finished. It also stops
  changing the number after 127 pictures without an answer. This is best effort, not a guarantee. An
  answer that comes about 17 seconds late, after answers about newer pictures, can still be taken for
  one about the picture that has its number now. We found nothing that promises messages stay in order
  or limits how late one can be. To rule it out, the model would have to send back a longer number.
- **Use one client per session.** Video results name their connection in `source_id`.
  `checklist_result` and `visual_decision` don't. If another client joins the session and sends
  video, its answers can show up as this page's in Checklist, Cartons and Chase. A tag doesn't help,
  because it shows that *a* picture had that number, not whose it was. The page's token opens one
  session, and the page gives it to nobody. We don't know of a token setting that limits a session to
  one connection.

If you need to be sure which picture an answer is about, use a new session for each one.

## What the page shows

`src/video-query.ts` keeps track of what the model is really answering, and `src/live-video.ts`
shows it:

- The page names the request the model has confirmed. If a command is refused, the old one stays.
  If a command fails some other way, the page says it doesn't know, and follows the model if it
  turns out to have taken it.
- If something else gives the model another task or question, the page drops its own, ignores any
  answers that come late, and offers **Try again**.
- If the connection drops, the page reconnects up to twice and sends the picture and the task
  again. While the page is hidden, it sends nothing.
- No recorded answer shows while a session is open, even before the first live one. If you go to
  **Camera** and haven't turned yours on, the session stays open and sends no picture.
- It shows a result only if its `revision` is the current request's and its `source_id` is this
  page's connection. Without a newer result, the answer comes down after 3 seconds plus a
  sixteenth of the window.
- `clock` says where the frame times come from. With `approximate`, frames are timed when the
  model reads them, so event times include network delay.
- Event times count from the first frame of the model's window, not from when you asked.

### How Chase is scored

The page knows where the ball is, because it draws it. It uses that to say whether each answer was
right, and never to turn the view. The rules follow the model's own prompt:

| The model says | The page shows | Right if |
| --- | --- | --- |
| `fire` | On target | The middle of the crosshair is on the ball. Only left and right count, and the ball never goes far enough up or down to matter |
| `wait` | Not in view | None of the ball is in the picture. If even its edge shows, the answer is wrong |
| `left`, `right` | Left, Right | The ball or its glow is in the picture, on that side of the middle |

Things move while a number is up, and nothing says which moment the model saw. So an answer is right if
it fitted at any point in that time, which favors the model a little. Near a boundary, two answers can be
right. Times on the page are from drawing a picture to getting its answer, to about a tenth of a second.
They include the wait for the next video frame.

### Pause

In a live Chase session, **Pause** holds the ball and the view, and the page says **Paused**. The
session stays open and its time runs on. The model still gets the picture and may go on answering, but
the page shows and counts nothing. Press **Play** or move the ball to go on. A catch isn't timed
across a pause.

In live Checklist and Cartons, Pause stops new things from happening by themselves. The picture is still
then, so its answers go on. Without a session, it holds the recording.

## What the test session did

On December 28, 2026, `pnpm smoke --record` went through every demo in one session, on one B200 with
model package 0.7.0. The camera was synthetic, and the boxes were the page's own four photos.

| Demo | What came back |
| --- | --- |
| Camera | Answers to a checklist, to two sample questions, and to an event that never happened, someone waving. This shows that they work live. We didn't score them |
| Checklist | The list matched the table after each of four changes, about 0.5 to 0.8 seconds later |
| Chase | 82 answers to 253 numbered pictures in 21 seconds, none wrong by [the page's own scoring](#how-chase-is-scored). The median was about 350 ms from picture to answer. Pause held for the two seconds we checked. [The page plays this run](recordings.md#chase) |
| Cartons | The expected answer all seven times for each of the four boxes: sealed, torn, sealed and tall, and open |

It then went back to Cartons, and the session closed. This is one session with drawn or fixed pictures, so
it isn't a study of accuracy or speed. The four boxes leave out the crushed one, which the model
[often got wrong](recordings.md#cartons) in an earlier run.

An earlier session got through the camera's checklist, the drawn one and Chase, with 81 answers and
none wrong by the same scoring. Mistakes in the test script made it skip the cartons and stop before the
video questions, so nothing was saved from it.

## How visitors take turns

One GPU serves one visitor at a time, so everyone else waits in line. The code is in
[`queue.ts`](../queue.ts). A single Cloudflare Durable Object keeps the line, so every visitor sees
the same one.

1. The visitor presses **Test it live** or **Join the line**, and the Worker gives
   the page a ticket.
2. The page connects to the line over a WebSocket and shows the visitor's place and a rough wait. The recorded
   demos go on meanwhile. If the connection drops, they have 60 seconds to come back to the same place.
3. When a GPU is free, the next visitor has 30 seconds to press **Start your turn**. If nobody was ahead of
   them, the turn starts by itself.
4. The Durable Object exchanges the API key for a token that allows one session with one model, and opens that
   session. The page gets both, and sends video straight to Reactor. The API key stays on the server.
5. The turn ends after 60 seconds, when the visitor stops, or 10 seconds after their page has gone. The
   Durable Object ends the session, and calls the next visitor once Reactor confirms that.

If Reactor doesn't confirm it, the GPU stays held until the session has ended by itself. That's 15 seconds
after the turn, because the token sets that limit too. If a session might have opened but the reply was lost,
the GPU is held until that session would have ended.

The line holds up to 50 people, and up to 5 from one network address. An address is stored only while its
visitor is in line. `LIVE_SEATS` and `DAILY_TURNS` in `wrangler.jsonc` set how many people have a turn at once
and how many turns there are in a day. Setting `LIVE_ENABLED` to `"false"` and redeploying ends every turn
and empties the line.

## Two ideas we haven't tested

The authors also describe a box head, which this deployment doesn't serve.
Neither idea below has been run on the model. Each has a test to pass first.

- **Follow this one.** Name an object in a busy scene and keep a crop on it.
  The box head always returns a box, so ask first whether the object is in view.
  Test it on 50 labeled frames, 15 of them without the object. Aim for 90% of
  boxes at IoU 0.5 or better, and at most one false find.
- **Screen test pilot.** Give it a goal and a picture of a TV app, and let it
  choose the next remote button. Test it on 48 labeled screens and require 95%
  correct before letting it press anything.
