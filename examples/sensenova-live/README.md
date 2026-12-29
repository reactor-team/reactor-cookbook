# SenseNova Decision 4B, live on Reactor Serve

**Ask a video a question, give it the possible answers, and get one back with a
score.** [SenseNova Decision 4B](https://huggingface.co/sensenova/SenseNova-Decision-4B)
is a 4B-parameter vision-language model that picks from answers you write, and can
estimate when something happened. This example is a web page that shows what it does,
and a small server that connects a camera to your own private deployment of it.

![An orange ball to the right of a white crosshair, with "Right" as the model's recorded answer](docs/preview.jpg)

*The page playing back a recorded run from a B200 on Reactor Serve.*

- **Four things to try.** Throw a ball and the model turns the view to follow it. Take things off
  a table and it updates a list. Send boxes down a belt and it sorts them. Or ask about your camera.
- **Runs without a GPU or a key.** Chase, Checklist and Cartons replay answers the model really gave.
- **Quick to update.** Our test switched a drawn table between a mug, a notebook, both and
  neither. Running on a B200, the model's first correct checklist arrived within 500 ms after
  98% of the changes, including network time. Later answers could still be wrong.
  [How it was measured](benchmark/README.md).
- **Live when you want it.** One session covers all four demos, and wrong answers show as they come.
- **Private.** Live sessions use a model you deploy to your own Reactor account.
- **Scoped access.** The API key stays on the server. Each visitor gets a token for
  one 60-second session, and waits in line if someone else is having a turn.

[Try it](#try-it-without-a-gpu) · [Use your camera](#use-your-camera) · [Hand it to your AI agent](#or-ask-your-ai-agent) · [Ask your own question](docs/live-camera.md#ask-your-own-question) · [Benchmark](benchmark/README.md) · [What has run](#what-has-run)

> [!NOTE]
> Live sessions are built in, and stay off until you
> [connect your own deployment](#use-your-camera). All four demos got live answers in one test session on
> a B200, with a synthetic camera. That shows they work together, not how accurate they are. A physical
> camera hasn't been tried. See [what has run](#what-has-run).

## Try it without a GPU

You need Node 24, pnpm 12, `zip` and `unzip`.

```sh
git clone https://github.com/reactor-team/reactor-cookbook.git
cd reactor-cookbook/examples/sensenova-live
pnpm install --frozen-lockfile
pnpm build
pnpm preview --ip 127.0.0.1 --port 8787
```

Open `http://localhost:8787`. If you downloaded the source from the page, unzip it and
start at `pnpm install`.

| Demo | What to try | Where the recorded answers come from |
| --- | --- | --- |
| Chase | Throw the ball. Live, the model's answers are the only thing that turns the view | One 21-second [run on a B200](docs/recordings.md#chase), on Reactor Serve |
| Checklist | Remove or add the mug or notebook and watch the list update | The [benchmark](benchmark/README.md), on Reactor Serve |
| Cartons | Send a box down the belt and see if the model can tell whether it's intact and closed | One run on a B200, on Reactor Serve. The page shows four of its six boxes and counts the answers for all six |
| Camera | Pick a sample question or write your own, look for an event, or check for up to three objects | None. It's always live, and off by default |

[Where the recordings come from](docs/recordings.md) has every question, clip and score,
and how to check them.

## Why Reactor Serve

[Reactor Serve](https://www.reactor.inc/product/serve) runs real-time models on GPUs in
your own private deployment. The camera streams in and decisions stream out over one live
connection, so there's no new request for each frame. The one-frame checklist checks the
newest frame up to four times a second, and never queues old ones. You write the model in
Python and deploy it with one command. When you aren't using it, scale it to zero.

## Use your camera

#### GPU time costs money while it is on. Step 5 turns it off.

> [!IMPORTANT]
> **Reactor Serve is in early access.**
> [Request access](https://www.reactor.inc/product/serve#access) or email
> [team@reactor.inc](mailto:team@reactor.inc). We already have hundreds of partners
> trialing it at scale.

Install and build the app first, as in [Try it without a GPU](#try-it-without-a-gpu). Run the
commands below from this folder.

**1. Deploy the model, with no GPU running.** It's in `models/sensenova-decision-4b` in
the [Reactor Cookbook](https://github.com/reactor-team/reactor-cookbook). Follow steps 1 to 4
of its README, then come back here. You need version 0.7.0 or newer, because 0.6.0 has only
the one-frame checklist.

**2. Start one GPU.** Go on when the status says `ready`.

```sh
export REACTOR_MODEL=your-org/sensenova-decision-4b
reactor scale production -p "$REACTOR_MODEL" --desired 1
reactor status production -p "$REACTOR_MODEL"
```

**3. Add your key.** Copy the example settings, then open `.dev.vars` and fill in your
model's `owner/name` and a Reactor API key for the same account. Git ignores that file.
`LIVE_ENABLED` is `"true"` in this file, which turns on live sessions for your computer only.

```sh
cp .dev.vars.example .dev.vars
```

**4. Start the page** and open `http://localhost:8787/?demo=chase`.

```sh
pnpm preview --ip 127.0.0.1 --port 8787
```

Press **Test it live**. What's on the page goes to the model, and its answer shows beside it. You
can change demos during a session. **Camera** asks before it turns yours on, and answers from a
rolling window of the last 4 to 30 seconds. Its **Checklist** looks for up to three objects instead.

After a change, the page waits before it shows an answer, for about 5 seconds with a video question.
Old frames or delayed answers can still appear after that.
Each turn lasts 60 seconds. If someone else is having one, the page shows your place in line.

**5. Turn the GPU off.** Stop the page with Ctrl+C first. The last command waits until the
GPU has stopped.

```sh
reactor scale production -p "$REACTOR_MODEL" --desired 0
reactor status production -p "$REACTOR_MODEL" --wait-for stopped
```

Browsers allow the camera only on `localhost` or a secure page. To use another device's camera,
such as your phone's, [put the page online](#put-it-online).

To change the questions, or use the commands in your own app, read
[the live camera guide](docs/live-camera.md).

### Or ask your AI agent

Paste this into a coding agent opened in a cookbook checkout:

> Read AGENTS.md, examples/sensenova-live/README.md and
> models/sensenova-decision-4b/README.md. Build the SenseNova example, run its checks and
> open the recorded demos. Then help me deploy the model to my own Reactor account with no
> GPU running. Ask before you start a paid GPU. I'll put my API key in .dev.vars myself, so
> never ask for it in chat. Turn off any GPU you started, even if something fails. Tell me
> what worked, what didn't, and the final GPU state.

## How it works

```
 browser                      server                         Reactor model (your GPU)
 ───────                      ──────────────────             ────────────────────────
 Start    ──── may I go? ───▶ a place in line
              ◀─ your turn ── API key → one session, and a token for it
 picture  ────────────── `camera` video track ─────────────▶ newest 16 frames or 1 frame
 question ────────────── `set_video_question` ─────────────▶ score each of your answers
 show it  ◀───────────── `video_decision` ────────────────── the best one, with its score
```

The server never sees the video, and the browser never sees the API key. The server is a
Cloudflare Worker, but any backend that can keep a secret can do the same job:
exchange the key for a token limited to one model and one session. The line is kept by a
[Durable Object](https://developers.cloudflare.com/durable-objects/), in [`queue.ts`](queue.ts).

## Put it online

This part is optional. You need a Cloudflare account.

1. Run `pnpm exec wrangler login`, then `pnpm run deploy`. The recorded demos go online
   with live sessions off. You can stop here.
2. Put your model's `owner/name` in `wrangler.jsonc`.
3. Store your Reactor API key.

   ```sh
   pnpm exec wrangler secret put REACTOR_API_KEY
   ```

4. Start one GPU, as in step 2 above. Set `LIVE_ENABLED` to `"true"` and run
   `pnpm run deploy` again.

The GPU costs money for as long as it's on, whether or not anyone is using it. When you finish, set
`LIVE_ENABLED` to `"false"`, redeploy, and turn the GPU off.

Visitors take turns of up to 60 seconds. Two settings in `wrangler.jsonc` change how many get one:

- `LIVE_SEATS` is how many people can have a turn at the same time. Set it to the number of GPUs you're running.
- `DAILY_TURNS` is the most turns in a day, over all visitors. It starts again at midnight UTC.

[How the line works](docs/live-camera.md#how-visitors-take-turns). It limits how many places one network
address can hold, but doesn't check for bots. If they fill the line, put a challenge such as Cloudflare
Turnstile in front of `/api/join`.

## Limits

- **It always picks one of your answers.** Include one for "can't tell".
- **It gives times for events that never happen.** Read `present_probability` first.
- **Scores aren't calibrated.** A high one doesn't mean that the answer is right. Test on
  your own footage before an app depends on it.
- **Changing pictures is approximate.** Old frames or delayed answers can
  [still appear after a switch](docs/live-camera.md#change-demos-in-one-session).
- **Chase borrows a task made for a game.** The model package's `arena` prompt describes an orange
  drone and a crosshair. The page draws a ball that fits it. It isn't a general tracker.
- **Chase's times and scores are approximate.** The page can't tell exactly which moment the model saw,
  so times are to about a tenth of a second, and an answer counts as correct if it
  [fitted at any point while its picture was up](docs/live-camera.md#how-chase-is-scored).
- **Use one client per session.** Checklist, Cartons and Chase answers don't say whose video they're
  about. If another client sends video, [the page can't tell them apart](docs/live-camera.md#change-demos-in-one-session).
- **Matching answers to pictures is best effort.** The numbers it relies on repeat, so a very late answer
  [could be matched to the wrong picture](docs/live-camera.md#change-demos-in-one-session).
- **Our recordings are small.** They cover one 21-second Chase run, four video questions, six cartons
  and four drawn scenes. They don't measure accuracy on real footage.

## What has run

| Part | State |
| --- | --- |
| The page and its recorded demos | Checked in a browser by `pnpm test` |
| The server | Its code is checked by `pnpm test`, with a stand-in for Reactor. On December 29, 2026, two visitors with synthetic cameras took turns on one B200 through the deployed site. Longer lines and several GPUs have only been tested with the stand-in |
| One-frame checks | Run on Reactor Serve: the packing check on a B200 and an RTX PRO 6000, and cartons on a B200. Chase has had two 21-second runs on a B200, with 81 and 82 answers. Each took about 350 ms from picture to answer at the median, and none was wrong by [the page's own scoring](docs/live-camera.md#how-chase-is-scored), which favors the model. The page plays the second run. Two short runs of one drawn scene don't measure accuracy |
| Questions and events about video | Pinned weights run offline on a Mac, and the model's commands are tested with a stand-in for the weights. On a B200, sample questions and one event that never happened got answers, from a synthetic camera. We didn't measure whether they were right, or how long they took |
| Live sessions on the page | All four demos, and changing between them, are tested with a stand-in for the Reactor SDK. On December 28, 2026, `pnpm smoke --record` [went through all four on a B200](docs/live-camera.md#what-the-test-session-did) in one session, with a synthetic camera, and closed it. An earlier session had stopped partway because of mistakes in the test script. A physical camera hasn't been tried |

## Check your changes

```sh
pnpm exec playwright install chromium
pnpm test    # the recordings, the Worker's code and the page, with stand-ins for Reactor
pnpm smoke   # the Worker in Cloudflare's local runtime
```

The next checks use your account. Set `REACTOR_MODEL` and `REACTOR_API_KEY` first.

- `pnpm smoke --live` opens one session on a deployment that's already running and goes through all
  four demos. It prints every different answer and how often it came, and says which were wrong. For
  Chase it counts the answers by where the ball was, and lists each wrong one. It fails if a demo gets
  no answer or if Pause doesn't hold, not if an answer is wrong.
- `pnpm smoke --record B200 0.7.0` does the same and [saves the Chase run](docs/recordings.md#chase),
  if everything worked and the session closed. The script can't check the GPU and version that you
  type, so compare them with your deployment first.

To try the ball and boxes on the weights without Reactor, see `scripts/model-probe.mjs`.

## Layout

- [`index.html`](index.html) and [`src/`](src) are the page. `src/chase.ts`, `src/checklist.ts` and
  `src/cartons.ts` draw the demos. `src/live.ts` runs a live session, `src/live-task.ts` moves it between demos, and `src/video-query.ts` keeps
  answers matched to questions.
- [`worker.ts`](worker.ts) is the server, and [`queue.ts`](queue.ts) keeps the line for live turns.
  `src/line.ts` is the page's side of it.
- [`public/`](public) holds the recordings.
- [`benchmark/`](benchmark/README.md) holds the timing study: report, captures and analysis.
- [`docs/`](docs) has the [recordings](docs/recordings.md) and
  [live camera](docs/live-camera.md) guides.
- [`scripts/`](scripts) builds and checks all of it. `pnpm build` also packs this folder
  into `dist/sensenova-cookbook.zip`, the page's download.

## Help

- **Found a bug, or have an idea?**
  [Open an issue](https://github.com/reactor-team/reactor-cookbook/issues).
- **Found a security problem?** Email [security@reactor.inc](mailto:security@reactor.inc)
  instead of opening an issue. Leave out keys and private video.
- **Want Serve access or more GPUs?**
  [Request access](https://www.reactor.inc/product/serve#access) or email
  [team@reactor.inc](mailto:team@reactor.inc).

## Sources

Facts about the model come from its
[model card](https://huggingface.co/sensenova/SenseNova-Decision-4B) and the
[authors' code](https://github.com/OpenSenseNova/SenseNova-Decision). We found no paper
linked from either. The scores under "Accuracy on video" are the
authors' own Video-187 results, and we haven't reproduced them: 84.14% on 145 closed-set
questions, and 69.05% of 42 events at a temporal IoU of 0.5 or more.

## License

The app, the benchmark and the robot clips are under [Apache 2.0](LICENSE). See the
[notice](NOTICE). The model weights are also Apache 2.0, from their authors.

**The font isn't.** The page is set in Aeonik, Reactor's typeface, as in the cookbook's
other examples. It's a commercial font, so use your own typeface if you reuse this app.
The site also serves [Host Grotesk](public/font-licenses/host-grotesk.txt) and
[IBM Plex Mono](public/font-licenses/ibm-plex-mono.txt), under the SIL Open Font
License 1.1.
