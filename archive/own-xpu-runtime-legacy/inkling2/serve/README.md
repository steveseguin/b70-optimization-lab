# Inkling-2-Mini LAN server

Inkling-2-Mini runs with our own engine, one copy per card (cards 0-5 by default; the model fits on one card). It
speaks the OpenAI API on port 8001. Not installed as a
service yet: start it by hand (below) or install `systemd/inkling-server.service`.

- API base URL: `http://<this machine>:8001/v1`. Any API key works.
- Browser chat: `http://<this machine>:8001/`
- Models:
  - `inkling-2-mini`: thinks at the chat template's default effort (0.9).
  - `inkling-2-mini-chat`: the lowest thinking effort ("none"; the model still writes a short thinking part).
- `"reasoning_effort"`: none, minimal, low, medium, high, xhigh, max, or a number 0-0.99.
- The thinking text arrives as `reasoning_content`; the answer as `content`. Tool calls, streaming, `stop`
  strings and `/v1/completions` work.
- Pictures: image parts in user (or tool) messages, as base64: OpenAI `{"type": "image_url", "image_url": {"url":
  "data:image/png;base64,..."}}`, Responses `input_image`, or Anthropic `{"type": "image", "source": {"type":
  "base64", ...}}` (web addresses are not fetched). The server decodes them (Pillow: RGB, alpha dropped), resizes a
  picture only if it would give more than 4,096 rows (the reference's rule: about 6.5 million pixels), and the
  engine encodes it on the card (Unsloth's `mmproj-BF16.gguf`, `INK_VISION` in `engine_env`): one row per 40 x 40
  pixel block (a 1024 x 768 photo is 520 rows of context). A card keeps a picture's rows while it is in use, so a
  follow-up question reads only the new text. Checked: the same answers as the reference (llama.cpp's image path in
  its high-precision mode, 100/100 greedy tokens on a test card) and as a server without state copies (8/8: card,
  follow-up, Anthropic format, photo, two pictures, a 4000 x 3000 photo, sampled, web address refused). The image
  encoder takes 1.07 GiB of card memory and is left out when the context tier leaves no room (515K): pictures are
  then refused with a message. The chat page takes pictures by paste, drop or its Picture button. Timings add `pictures_encoded` and `picture_s` (0.04 s for a 640 x 360 picture,
  3.3 s for the largest).
- Several conversations per card: `"seqs_per_card": 4` in config.json runs one engine per card holding 4
  conversations (each card then serves up to 4 requests at once; answers are the same as one at a time). They share
  one context size, `seq_ctx` (default the smallest of `ctx_tiers`; 8,192 for the wide engine), which does not grow;
  prompts are read in steps of `seq_ubatch` (896) tokens. Keep `seq_ubatch >= seqs_per_card`: the engine's shared
  decode steps have that same upper bound. Guessing, the drafter, saved prompts and /admin/save are off in this mode.
  A card holds 4 conversations of 16K in 18.6 GiB; 8 requests on 2 cards x 4 took 6.4 s against 13.5 s one by one.
  Default 1 (one conversation per card, with guessing and context growth up to 515K).
- Wide serving: `"seqs_per_card": 9` through `32` uses `"engine_multi_bin"` when set, else the executable
  `ink_run_multi` beside `"engine_bin"` (resolved relative to the server directory). More than 32 sequences, a
  non-integer width/context/ubatch, a missing or non-executable wide binary, or an effective `INK_UBATCH < seqs_per_card`
  (or `> 896` when tight SWA ring9 is active) stops startup with a configuration error; split-wide applies the 896 limit
  in every Ring9 mode. Widths through 8 always use the original `"engine_bin"`. Wide context defaults to 8,192.
  With no explicit `INK_UBATCH` or `seq_ubatch`, the server's admission check tries 896 tokens per prompt step
  and falls back to 512; at context sizes of 512 or less it starts with 512. In automatic mode the server leaves
  `INK_UBATCH` unset for the worker, which repeats admission using live free memory. An explicit batch is passed
  through and must pass startup admission. All ready decoding requests on a card join each shared step, up to
  the configured slot count.
  Auto Ring9 compares complete allocation ledgers (resident weights, full KV, SWA, retained convolution banks, staging,
  requested-T workspace and the transient repack allowance) using the effective standard ring and full-context SWA K/V
  when `INK_RING=0`, `INK_VT=0` or the ring does not fit the context. Tight Ring9 is a candidate only with valid active
  2,048-position ring geometry. Auto keeps standard with at least 4 GiB free and selects Ring9 only when that restores
  at least 2 GiB free; otherwise it stops with `no_fit` and signed byte headroom. Before weight upload, `ink_run_multi`
  repeats admission with live free memory, taking the limiting budget across both split cards. Explicit `INK_RING9=0`
  and `1` remain exact overrides; explicit Ring9 still requires valid incumbent geometry. JSON null `engine_env` values
  unset the corresponding worker variable instead of passing the literal string `None`.
- Split-wide Phase 1: `"cards": [[0, 1]]`, `"split": "24"`, and `"seqs_per_card": 9` through `32` use
  `ink_run_multi` on tail card 1, with applications 0-23 on card 0 and 24-47 on card 1. The server creates each
  logical slot once (not once per physical card), and `scripts/on-card.sh` holds both card locks. All inherited and
  `engine_env` `INK_SPLIT*` variables are cleared before the configured cut/group is applied. The actual stage devices,
  `seqs_per_card <= INK_UBATCH <= 896`, effective ring, default planar/decode layout, and required attention/cache
  switches are validated before weight upload. Drafting, speculation, vision, shared/saved caches and other split cuts
  or card orders are rejected or disabled for this mode. Exact `engine_env.INK_SPLIT_PIPE=1` opts this topology into
  two-cohort continuous decode (default `0`); the switch is reapplied after the topology scrub and startup must return
  `@@SPLIT_PIPE 1`, so an older worker cannot silently run serially. Cancellation is polled at cohort retirement; a
  deferred `G` followed by its `S` is removed and answered with `@@D ... stop`, and stopped rows leave the admission
  count before the 17-to-16 decision. New prompt/vision work, EOF or shutdown closes dispatch and drains accepted work
  before engine destruction. Explicit `Q` keeps the process attached to its reader until active requests receive the
  reader's terminal exit notification.
- Tensor parallelism (one conversation per card group): in `config.json`, set `"tp2": true` with
  `"cards": [[0, 1]]` (Win #46 or later), or `"tp4": true` with `"cards": [[0, 1, 2, 3]]` (Win #48 or
  later). Set `"seqs_per_card": 1`; do not set both modes or set `"split"`. Each ordered group is one worker,
  not independent data-parallel workers. The first card owns the log and the entry in `GET /health`; the
  launcher locks every card in its group. Groups must not share cards. A flat list like `[0, 1]` is not TP.
  Use the matching non-wide `ink_run` with `INK_SERVE=1`, server and launcher, and the default worker weight
  layouts. The server gets the card order from `config.json`, ignoring inherited or `engine_env` `INK_TP2`
  and `INK_TP4` settings. The worker must acknowledge the same ranks after `@@READY` (for example,
  `@@TP4 0 1 2 3`) before the server marks it ready. TP does not support pictures or saving prompt caches.
  Start with a single `ctx_tiers` entry checked against live free memory on all cards; longer contexts may
  need a smaller `INK_UBATCH`, as shown in the [quickstart](../QUICKSTART.md).
- The model split over cards (for contexts past one card's 530K, up to the trained 1,048,576): an entry of `"cards"`
  may be a list of cards, with `"split"` naming where each next card's part starts (`"cards": [[1, 2]], "split": "25"`:
  applications 0-24 on card 1, 25-47 on card 2; rows pass through host memory, never card to card). The engine holds
  every card's lock (`scripts/on-card.sh` with `INK_SPLIT`), keeps guessing, the drafter, saved prompts (the same files
  as one card's) and /admin/save; no pictures and one conversation per engine. Check (2026-11-26, both parts on card 4,
  16K, steps of 1,024): three greedy API requests (a 4,386-token document question, a follow-up that read 14 tokens,
  a new conversation) gave the same thinking and text as the one-card server. The owner authorized physical multi-card
  validation, including all six cards, on 2026-11-27. Two-card and four-card runs then passed the 1M needle; measured prompt/shared-writing results
  and the better cut (25) are in `../notes/2026-11-26-two-card-1m-plan.md`.
  Split engines take their own context sizes from `"split_ctx_tiers"` (e.g. `[131072, 300000, 600000, 1048576]`), so
  one config can mix them with one-card engines (`"cards": [[1, 2], 3, 4, 5]`): a conversation that one card cannot
  hold (with 4,096 tokens of answer) goes to an engine that can (its tokens are counted only when its bytes pass the
  smallest engine's context), and requests with pictures go to one-card engines. Check (card 4: a split engine at
  16K; card 5: one card at 8K): a 10,817-token document question and its follow-up went to card 4, short requests to
  the free card.
  `"INK_SHARD_SERVE": "1"` in `engine_env` (split engines; one-card engines ignore it): past 32,768 positions, after
  448 tokens of an answer, the cards also share the reading of each other's oldest cached text, so all of them work
  at every step instead of taking turns (the default-threshold suite, including copy growth to 55K: 11 of 11 exact). When there is room,
  each card keeps copies of the others' oldest text and nothing moves back for long reads or saves; two cards at 1M
  have no room, so there the text itself moves (and moves back before a long read or a save). Copying or moving
  took 0.2 s for 16,384 positions and 0.8 s for 98,304 (both engines on one card). Enabled in `config.json` after the
  physical-engine timings and a 10/10 exact two-card DSpark serving suite; one-card engines ignore it. Timing details are
  in the two-card note.
- Thinking budget: `"thinking_budget": N` (also `max_thinking_tokens`, `chat_template_kwargs.thinking_budget`, or
  Anthropic-style `"thinking": {"type": "enabled", "budget_tokens": N}`; default `"thinking_budget"` in `config.json`,
  none). After N thinking tokens the server ends the thinking part and starts the answer (it adds `<|end_message|>
  <|message_model|><|content_text|>`; the engine reads those 3 tokens and goes on), so a long or looping think cannot
  use up `max_tokens`. `timings.thinking_cut` says whether it cut. Below the budget the answer is the same as without
  one (checked; and a cut answer is the same on a second server).
- Sampling: `temperature`, `top_p`, `top_k`, `min_p`, `seed`. Unset ones take the model file's recommended values
  (`general.sampling.*`: temperature 1.0, top_p 1.0, top_k 0, min_p 0.0; `"sampling"` in `config.json` overrides).
  `temperature: 0` gives the most likely token at every step. The engine samples from the model's exact scores with a
  random number taken from (seed, position): the same conversation, settings and seed give the same answer every
  time, and guessing only makes it faster (checked: identical text with and without guessing). Without a `seed` each
  request draws one; `timings.sampling` returns it. Temperature 1.0 matters with this model: always taking the most
  likely token sometimes makes it think in circles until `max_tokens` (the model card warns about reasoning loops;
  in a 480K-token recall test 4 of 21 questions ended that way although the model had found the answers).

## One conversation per card

Each card's engine keeps the latest conversation it answered:
- A follow-up goes back to the card holding its conversation and only reads the new words, even after hundreds of
  thousands of tokens.
- A new conversation goes to a free card (an empty one first, then the one holding the shortest conversation, in
  8,192-token steps, the least recently used among those: a long document's card is not given to a short new chat
  while another card holds less). It is read from
  the start (about 1,000 tokens/s short, ~330 tokens/s past 500K), unless the library has a saved start for it.
- Five cards answer five conversations at the same time; a sixth waits for a card.
- The server remembers its recent answers in full (thinking included; `known_answers_max_chars`, 64 MB) and puts
  them back when a client sends the conversation again without the thinking, so a follow-up reads the same on any
  card. An answer depends only on its conversation, not on which card ran it or what else was asked meanwhile
  (checked: two cards at once, and one card switching between two conversations, gave the same thinking and
  answers as one conversation at a time).
- Each engine also keeps two copies of the state that later text overwrites (the windowed attention rings, short
  convolutions and drafter state, ~1.4 GiB each at the 64K size, ~0.3 GiB at 300K, none at 515K where the card is
  full): one at the start of the last request's last message and one at the start of the conversation's first
  message after the system messages. A regenerated answer, an edited last message, another question after the same
  document or a new conversation with the same system prompt (and tools and effort) continues from a copy in ~0.02 s
  and reads only what follows it (checked against an engine without copies: 13 of 13 answers identical; an
  8,719-token document's next question read 11 tokens in 0.07 s instead of 8.8 s). Requests go to the card whose
  conversation shares the longest start with them (`share_min_bytes`, `share_wait_bytes`). When the conversation's
  only message is the last one and it holds 1,024 tokens or more (a document and its question in one message), the
  first copy goes before the prompt's last token instead (the second already holds the message's start): a
  regenerated answer, or a follow-up after an answer cut at its length limit (the client sends back only the visible
  part, so the conversation differs from the card's), reads only the rest (3,127-token prompt: 1 token in 0.012 s
  and 18 in 0.12 s instead of 1.64 s).
- Host memory: about 1.3 GB per engine at any context size (five engines up: 7.6 GB of 15 GB still available).
- Checked under load: 8 clients x 3 turns on 5 cards (streaming and not, a stop string, the default thinking effort,
  a client that dropped its stream mid-answer and asked again): 12.1 s instead of 37.3 s one at a time, and all 24
  answers identical to a fresh one-card server answering each conversation alone.
- Tool calls (checked, streamed and not, same results): asked for the weather in two cities with two tools offered,
  the model called `get_weather` twice in one answer (`finish_reason` "tool_calls"), then answered from the results;
  the second request read only the tool results (387 of 456 tokens cached).

## The library: long documents read once

`POST /admin/prefill {"name": "mydoc", "messages": [{"role": "system", "content": "<the document>"}]}` reads the
messages and saves the result to `/mnt/fast-ai/inkling-cache/lib/mydoc.inkc`. Every later conversation that starts
with exactly those messages (same `reasoning_effort` / model name) then loads it in seconds and reads only what
follows. A 22K-token document: read 23 s, loaded 0.3-0.4 s. A 515K-token prompt: read 25.5 minutes, loaded 3.2 s
(17.2 GB at 5.4 GB/s).
- `POST /admin/save {"name": ..., "card": n}` saves the conversation a card holds right now (default: the card used
  last).
- `GET /admin/library` lists the saved prompts. Delete a file there to forget it.
- Saved prompts belong to this engine build's model file; one loads into any context size.

## Starting and stopping

- By hand: `/home/steve/dsv41-serve/venv/bin/python -I /home/steve/inkling-serve/server.py` (uses the DeepSeek
  server's Python environment: aiohttp + jinja2). The model loads in ~4 s.
- As a service: `sudo cp systemd/inkling-server.service /etc/systemd/system/ && sudo systemctl daemon-reload &&
  sudo systemctl enable --now inkling-server`.
- `GET /health` shows each card's state, context size and held conversation length. It does not report the
  worker's final batch or ring. For a wide-serving benchmark, record the worker binary's SHA-256 and the startup
  log lines `[ink] context … steps of … tokens` and `[multi] slots … ring …`. Compare old and new binaries
  first with the same explicit batch (for example, 512), ring policy, and workload; then measure explicit 896
  and automatic batch separately. For the high-concurrency 3K prompt replay, allow a longer warmup for diagnosis
  and record separately whether the original warmup deadline would have passed.
- The server runs on the cards in `config.json` (`cards`, default 1-5; fewer leaves cards free for other work),
  each through the lab's `on-card.sh`, which holds that card's lock: research jobs cannot use the card meanwhile,
  and the server does not start while the DeepSeek server holds the cards. The engines load one after another
  (~4 s each).
- Context size: `ctx_tiers` in `config.json` (default 65,536 / 131,072 / 300,000 / 515,000). The engine runs at the
  smallest size that holds the conversation plus its answer (`max_tokens`, default 32,768): smaller sizes read
  prompts in bigger steps (faster; 31K: ~970 vs ~816 tokens/s at the largest). A conversation that outgrows the size
  is saved, the engine restarts larger (~4 s) and loads it back, so only the new words are read; the answer is the
  same as without the change (checked). A new conversation of 8,192+ tokens that fits a smaller size restarts the
  engine smaller (`shrink_min_prompt`). 515,000 is the largest with the drafter (one card holds 530,000 without).

Files:
- `config.json`: engine settings, card, context, port.
- `server.py`: the API server (adapted from `/home/steve/dsv41-serve/server.py`).
- `bin/ink_run`: the engine (built from `b70-optimization-lab/experiments/own-xpu-runtime/inkling2`, `INK_SERVE=1`).
- `bin/tokhelper`: the tokenizer (llama.cpp Unsloth release b12588-mix, vocabulary only).
- `chat_template.jinja`: the model's template, taken from the GGUF.
- `logs/`: the logs (`engine-c<card>-*.log` per engine).
