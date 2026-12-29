# Native Windows build, installer and voice checks

29 December 2026 · AI-5090 · Intel Core Ultra 7 265K · 64 GiB installed · Windows 11 Pro 25H2 26200.7840 x64 · Intel Graphics Xe-LPG 8086:7d67, 64 CUs, driver 32.0.101.9261 · Intel oneAPI icx 2026.2.1 build 20261118

- models: opus=none kimi=none astra=none carbon=none codex=windows-integration+voice+serving+weights
- Workload — Qwen2.5 0.5B Instruct Q8_0, Silero VAD v6.3, Kokoro-82M v1.0 and Whisper-tiny.en
- playbook: no-change(Windows OS plumbing and integration measurements, no general kernel change)

## Build and install

The primary checkout started after the initial pull at `4eb4c04265`. An Intel x64 shell built the Windows worker with `arcane/scripts/build_windows.ps1 -XeLpg -StageRuntime -Jobs 4`. All four engine sources and the tokenizer built with warnings. The executable reported Xe-LPG SIMD. Its SHA-256 `08c7b5f6deb604c0257746945b8a0f167163b571c1f8b447afcc39a07b9d2a82` matched the spir64 provenance file with xe_lpg, gemma4uv, muse_glimmer and muse_vision enabled. The build staged seven Intel runtime DLLs. The hard-linked legacy name, tokenizer framing, command-line UTF-8 and a GGUF path with spaces, accents and Japanese text worked with only Windows and System32 on PATH.

The initial locally packaged 2.9.0 test installer had SHA-256 `5942c719c3290f2acf961b75c36ec623931c194c9c1df3f027d04bae0c6a5ff3`. The [installer test](../arcane/windows/installer/test.ps1) used its own 0.1.0 smoke package, test keys and directory. It exercised installation, binary startup and tokenization, reinstall, saved preferences, existing and edited PATH entries, uninstall, user-file preservation and offline release selection. The [ArcaneEngine registry entry](../arcane/windows/README.md) still pointed at the installed 0.1.0 Xe-LPG worker, SHA-256 `fe771ab2227ccd3646d6ef2acd06aa86c9221f2a8d6997b7f4c9dbe6c12bac38`. No update, tag or release was published. The local version number is for testing only.

## Windows serving

On Python 3.12.10, 264 selected Windows tests passed with 12 platform skips. WSL Ubuntu Python 3.12.3 passed 313 with eight platform skips. The Windows selection included 14 FFmpeg/ffprobe 9.1 staging tests. Two additional POSIX file-mode tests expect chmod 0600 and cannot establish NTFS access control. The Windows Studio test used process-local pairing and no token file.

- [#571](https://github.com/steveseguin/b70-optimization-lab/issues/571) already had a bounded writer on this revision. The 50,000-ID blocked prompt retired in 156 ms on a 150 ms budget. Partial progress retired in 171 ms. The fragmented 300 KB command completed normally. On eight fresh fake workers the median round trip was 59.24 µs bounded versus 43.21 µs synchronous. This measures pipe traffic only.
- [#344](https://github.com/steveseguin/b70-optimization-lab/issues/344) covered interrupted startup, fragmented replies, EOF, deadline recovery, X and Q. A WinSock wait that took 30 seconds now wakes on close via a socket pair. The isolated regression passed in 423 ms. A real gateway on loopback recovered after a client disconnected mid-stream and answered 63 to nine times seven twice in fresh processes. The worker advertised cancel=1. After one generated token, X returned reason=cancelled, R and tokenization succeeded, Q returned BYE, then EOF and process exit zero. Both uncancelled 32K worker runs yielded the same 32 generated IDs, SHA-256 `0f239d729aa3dcdfe11772284a77e91fc2b2c4fcb2ffd728c08ac104cc6db478` over comma-separated decimal IDs. A Windows B70 still requires physical verification.
- [#604](https://github.com/steveseguin/b70-optimization-lab/issues/604) remains a full-checkout limitation. The [repository auditor](../tools/audit_windows_long_paths.py) reported 6,682 paths at or above 260 characters in the standard runner root. All were in the archive, with a maximum length of 462 and 4,156 distinct Git objects. No current build path exceeded the limit. The dry-run manifest had zero collisions and a maximum proposed length of 180. The [existing migration plan](../docs/windows-long-path-archive-plan.md) is still awaiting review. A separate exact-string scan found that plan referencing old paths. This machine already had LongPathsEnabled=1 and repository-local core.longpaths=true. Git 2.51.0.windows.1 exported the single longest archive path to a temporary 496-character destination using checkout-index under both process-local core.longpaths settings. The exported object matched HEAD. The historical limit did not reproduce here. No persistent settings or historical files changed. Full checkout on a default Windows host remains unverified.

## Native voice

[Windows build](../arcane/voice/WINDOWS.md) · [Official weight preparation and live checks](../arcane/windows/voice/README.md) · [IKC demo](windows-xelpg-ikc-demo.md)

MSVC and Intel icx passed foundation, p2d, p2e and p2f with the required weights. All 126 cases passed on each build, respectively 42, 27, 29 and 28 per suite. GCC in WSL passed all four suites. The Windows application uses offset reads with per-operation events, WinSock2, CPU feature and OS register checks, and console shutdown. The MSVC executable `15efc8655119b61566f9a5c1a0bf3624e0671dab6d232909519bb5ff2f2f40e8` imported KERNEL32, ADVAPI32 and WS2_32. The unsigned CPU binary ran from a Unicode directory on a clean PATH. Direct icx initially linked 18 ZMM instructions from the static SVML library. Windows IntelLLVM now selects /fp:precise. MSVC, Intel clang-cl and the rebuilt icx executable showed zero ZMM instructions. Within each tested compiler the same phrase produced identical audio twice. MSVC and icx output differed by 4.36 RMS PCM16 units, with identical transcripts. No cross-compiler waveform equality is claimed.

The MSVC verification recorded a Kokoro real-time factor of 0.0796 and Whisper factors of 0.0307 and 0.0373. The first phrase matched exactly. The second read “river bank” as “riverbank” (15.38% strict word error, zero after allowing compound spelling). These are synthetic round trips, not an estimate of human speech accuracy.

## Local cohost and interruption

Two fresh Studio gateways used the MSVC voice binary, Qwen2.5 0.5B, one slot, lossless FP16 KV and a 32,768-token context. The member processes shut down through Ctrl+Break and the gateway's worker shutdown command. All audio was synthesized and processed in memory. No physical microphone, speakers or external site were used.

- A locally served copy of [Social Stream cohost at ba6cd5c](https://github.com/steveseguin/social_stream/blob/ba6cd5c49bd583855591d98a160ae9760dd6fab5/cohost.html) ran in headless Edge. Local request interception supplied the pinned files under the expected origin. Its custom OpenAI publisher connected and fetched chat completions. A separate same-page call received HTTP 200 and a 103,244-byte RIFF response. The original 0.65 temperature with a number-only system instruction returned 73 for nine times seven. Repeating the direct API prompt without that instruction and forcing greedy sampling in the test produced 63 twice, IDs 21 and 18, SHA-256 `22324b4608e62edff0cb6589970172dac0211de1e1d1099444f01edad4fe826d`. These settings changed together. The public site and the cohost's default sampling remain unchanged.
- The stdlib client used the exact socialstream.ninja origin, CORS and private-network preflight, token pairing, /v1/audio/speech, /v1/audio/transcriptions, the streaming transcription WebSocket and /v1/realtime. HTTP TTS ran at 0.1260 and 0.1289 real-time factor for 4.55 seconds of audio, SHA-256 `ca3a90be1de91e83d86b0d1d33ec9bd570ed272678499ad3a6af62868a379bf3`. HTTP STT ran at 0.0548 and 0.0511. Paced WS finals arrived 198 and 182 ms after the clip ended. The synthetic sentence matched on both routes.
- Manual cancellation took 0.51 ms in both runs. Injecting the next utterance triggered automatic cancellation in 6.74 and 6.81 ms. The client truncated the previous reply to 256 ms and transcribed “Wait a moment, I have a different question.” Both runs saw zero stale audio deltas after the cancellation acknowledgement. Packets already in flight before acknowledgement must still be dropped by the player. Replay was accelerated for this interruption check. These times measure local message handling and do not include acoustic onset or speaker buffering.
- Interruptions cut off generation at different lengths. The 24-token and 23-token overlapping prefixes matched exactly. These are cancellation checks, never full-response parity claims. Real room echo, speech recognition on live microphones and playback timing remain separate tests.

## Retest after the H1B and IKC1A pull

The Windows changes on `2afd494a60` (rebased as `16876d4127` on `8c06bbaacd`) rebuilt all four engine units and the tokenizer into `arcane/build/windows-h1b`. Static inspection found no changes to the voice sources in this pull. The Xe-LPG SIMD banner, matching spir64 provenance, seven DLLs, clean PATH, hard link and Unicode path checks passed again. The executable SHA-256 was `6c05f9149aaacd3a70bf537ff6114405594682bd5d6d6356a117cf5fb4141a16`. The final unsigned 2.9.0 installer at `arcane/build/installers/Arcane-Setup-x64-xe-lpg-2.9.0.exe` had SHA-256 `d840275eee36511f07aed1a669b6fdcf5a09b6ff631bab48047ef67440ea7740`. The isolated installer suite passed again with the same worker payload.

The expanded serving selection passed 295 Windows tests with 12 skips and 344 WSL tests with eight skips. These include 31 PARK tests on each platform. The separate mock child completed three PARK and UNPARK cycles and quit normally on both. Windows retired a fragmented stalled PARK reply in 172 ms. These fixtures check the server protocol only. The Xe-LPG engine does not advertise PARK.

Two fresh [Studio checks](../arcane/windows/check_gateway.py) repeated the 63 answer with identical IDs and EOS. Each then interrupted two longer generations. Both pairs matched over the common 38 and 37 generated IDs respectively. Each gateway and voice process exited zero and its Windows job had no active members. The PCM digest above repeated. In these runs HTTP TTS real-time factors were 0.1280 and 0.1310, STT 0.0522 and 0.0533. Paced final transcripts followed clip end by 202 and 187 ms. Manual cancellation took 1.07 and 0.67 ms. Speech-triggered cancellation took 4.26 and 6.27 ms, with the follow-up recognized both times and zero stale packets after acknowledgement. The interval from injected input end to first audio was much longer, 1.39–1.53 s with explicit turn completion and 2.22–2.26 s with automatic turn detection. These timings are for a synthetic local test, with accelerated input for the interruption turns.

## Final serving regression check

After the IKC1B sync, the [native Windows pipe job](https://github.com/steveseguin/b70-optimization-lab/actions/runs/52625274845) passed. The full WSL serving suite ran 1,065 tests in 78.629 s, with 1,056 passes and nine skips. The checkout used Ubuntu Python 3.12.3, the distribution's Pillow 10.2.0 and FFmpeg for the optional image and video fixtures. The Python server itself still uses the standard library.

Run from the repository root in WSL.

```bash
cd arcane/serve
PYTHONPATH="$(cd ../.. && pwd)" python3 -B -m unittest discover -v
```

The explicit import path matters. The [earlier Linux CI run](https://github.com/steveseguin/b70-optimization-lab/actions/runs/52621862087) failed to import `arcane` in `test_host_ram_cpu.py` during discovery from that directory. That failure reproduced without PYTHONPATH. The 21 host RAM tests passed in WSL from the root with `python3 -B -m unittest arcane.serve.test_host_ram_cpu`. On native Windows this separate Linux sysfs test module reported 22 assertion failures including subtests, most explicitly reporting an unsupported platform. The Windows Studio launch tests exercise physical RAM admission via GlobalMemoryStatusEx. The Linux host RAM probe, test and CI workflow were left unchanged.

[GPU measurements, Desktop and vision](windows-xelpg-muse-and-models.md)
