"""Curated B70 picks; measurements are read from retained receipts, never copied.

Called by build-model-pages.py. This is editorial source, not a second catalog.
A scoped observation cannot fill a package's withheld headline.
"""
from html import escape as esc
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB = 'https://github.com/steveseguin/b70-optimization-lab/blob/main/'
START = '<!-- BEGIN GENERATED FEATURED PICKS -->'
END = '<!-- END GENERATED FEATURED PICKS -->'
PROFILE_DIR = 'data/profiles/2026-10-10/'
# One plain line on what a pick is for, and its main limit. The evidence stays under "Test details".
PLAIN = {
    'qwen38-27b-autoround-int4-b70': (
        'Everyday chat and code, on one card or two.',
        'Only tested on our own machines, not on a fresh install.'),
    'qwen38-27b-fp8-vllm-tp1-b70': (
        'Longer documents on one card, with the official weights and full 16-bit KV.',
        'Measured with prompts up to 16K tokens. Its 32K setting has no speed test.'),
    'gemma4-26b-a4b-q8-b70-125tps-20260701': (
        'Fast replies for one person, on one card.',
        'An older record. Some of its exact software versions are missing.'),
    'qwen38-flash-next-fp8-tp4-mtp1-exactgdn-b70-47tps-20260913': (
        'A larger model for harder reasoning and agent work.',
        'An expert setup, with no installer yet.'),
    'laguna-s-2.1-int4-b70-125tps-20260731': (
        'Coding, if you have four cards.',
        'An older record, from 13 prompts on one server start.'),
    'qwen38-27b-fp8-vllm-tp2-asrock-b70': (
        'Many people chatting at once.',
        'Tested with short prompts, on one server start.'),
    'minimax-h3-pruned-bf16-tp2-b70-20261004': (
        'Separate video clips with sound.',
        'Hard to repeat for now: the public build and the baseline data are incomplete.'),
    'ltx25-continuation-stream-b70-145f-20261010': (
        'One video with sound that keeps going.',
        'Not proven to run around the clock, and the public build is incomplete.'),
    'sc117-iq3s-b70-research-draft-20261028': (
        'Very long prompts, up to a 262K context.',
        'A research setup for experts, with no installer.'),
    'minimax-m27-b70-89tps-20260520': (
        'A much bigger model, at 229B.',
        'An older record with a 2K context. The 32K setup is slower.'),
    'muse-glimmer-30b-q8-woq-b70-100tps-20260813': (
        'Muse Glimmer with 8-bit weights.',
        'Too big for one card. The speed comes from three prompts.'),
    'lfm25-24b-a2b-q8-b70': (
        'A 24B model that uses about 2B per token.',
        'Only tested on our own machines, not on a fresh install.'),
    'ornith-15-35b-a3b-q4km-b70': (
        'A 35B model that uses about 3B per token.',
        'Answers differed between fresh starts, so this speed isn’t certified.'),
    'nemotron-35-lightning-30b-a3b-b70': (
        'A 30B model that uses about 3B per token.',
        'Repeats differed, and it passed two of three answer checks.'),
    'deepseek-v4-research': (
        'A trimmed 180B DeepSeek V4, for research.',
        'The trimmed model isn’t the original, so its answers can differ.'),
    'qwen35-9b-w4a16-b70': (
        'Compact chat, with 4-bit weights.',
        'The speed comes from one check with a 300-token prompt.'),
    'qwen35-9b-fp8-b70': (
        'Compact chat, with 8-bit weights.',
        'The speed comes from one check with a 300-token prompt.'),
    'ornith-15-9b-q8-b70': (
        'A 9B chat model.',
        'Answers differed between fresh starts, and it passed two of three answer checks.'),
    'qwen35-4b-w4a16-b70': (
        'Lighter tasks.',
        'Answers changed when several people used it at once.'),
    'lfm25-26b-q8-b70': (
        'Very light tasks, at 2.6B.',
        'The October setup failed its quick answer check.'),
}
SC117_SERVICE = 'experiments/own-xpu-runtime/gsq-rco-iq3s/service-speed/d-mtp-fp8/suite/f32-suite-51f32b2655cc-ctx65536-split23.json'
SC117_TP_TWO = 'experiments/own-xpu-runtime/research/tp/target-head-split-2026-10-29/results/arm-two/suite.json'
SC117_TP_BEST = ['experiments/own-xpu-runtime/research/hc-kernels-2026-10-30/suite/results/suite/arm-tptsxqckhhc-r3-c65536/suite.json', 'experiments/own-xpu-runtime/research/hc-kernels-2026-10-30/suite/results/suite/arm-tptsxqckhhc-r4-c65536/suite.json']


def read(path):
    return json.loads((ROOT / path).read_text())


def measurement(path, keys, label='One person', scope='', digits=1, scale=250):
    value = read(path)
    for key in keys:
        value = value[key]
    if isinstance(value, list):
        # A fresh-server pair is shown as its center, never as the higher run.
        if len(value) != 2 or not all(isinstance(v, (int, float)) for v in value):
            raise ValueError(f'Expected a two-run pair: {path} {keys}')
        value = sum(value) / 2
    if not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f'Unmeasured featured value: {path} {keys}')
    return dict(value=value, evidence=path, label=label, scope=scope,
                digits=digits, scale=scale, unit='tok/s')


def package_pick(packages, package_id, name, status, why, *, research=False):
    p = packages[package_id]
    metric = p['library'].get('featured_metric')
    metrics = []
    if metric:
        metrics.append(dict(value=metric['value'], evidence=metric['evidence'],
                            label='One person', scope=metric['label'], digits=2,
                            scale=250, unit=metric['unit']))
    return dict(id=package_id, name=name, cards=p['hardware']['cards'],
                detail=f'models/{package_id}.html', guide=p['guide'],
                setup=p['library']['quantization'] + ' · ' + p['library']['runtime_label'],
                status=status, why=why, research=research, metrics=metrics,
                note='Expert recipe; clean-host certification pending.')


def use_profile(pick, label):
    path = PROFILE_DIR + label + '.json'
    profile = read(path)
    meta = read('tools/profiles-site-map.json')[label]
    # The package may include a second topology; use only this explicit profile.
    pick['cards'] = meta['cards']
    pick['metrics'] = [measurement(path, ['decode_1user', 'median_tps'],
                                   scope='October 10 speed check')]
    pick['metrics'].append(measurement(path, ['decode_nusers', 'aggregate_tps'],
                                      label=f"{profile['users']} people", digits=0,
                                      scope='combined, October 10', scale=1400))
    pre = profile['prefill']['2048']
    pick['metrics'].append(measurement(path, ['prefill', '2048', 'prompt_tps'],
                                      label='Reads a prompt', digits=0, scale=4200,
                                      scope=f"{pre['prompt_tokens']:,} input tokens / first-token wait"))
    pick['note'] = ('October 10 speed check: 300-token prompt, 256 output tokens; '
                    'reading speed is input tokens divided by time to first token. '
                    'Separate from package certification; clean-host replay pending.')
    return pick


def groups(catalog):
    pkgs = {p['id']: p for p in catalog['packages']}
    def pick(*args, **kwargs):
        return package_pick(pkgs, *args, **kwargs)
    ornith = pick('ornith-15-35b-a3b-q4km-b70', 'Ornith 1.5 35B-A3B Q4_K_M',
                  'Candidate · strict headline pending',
                  'The largest of these measured one-card models; about 3B parameters active per token. '
                  'The patch matched its control, but fresh servers did not reproduce complete answers.', research=True)
    ornith['metrics'] = [measurement(
        'experiments/ornith-15-b70/data/2026-08-23-ornith35b-shared-gate-residual-rms-summary.json',
        ['fresh_server', 'candidate_mean_of_run_medians_conventional_tok_s'],
        scope='two-server observation; not certified', digits=2)]
    nemotron = use_profile(pick('nemotron-35-lightning-30b-a3b-b70',
        'Nemotron 3.5 Lightning 30B-A3B', 'Candidate · strict headline pending',
        'A 30B model with about 3B parameters active per token. The October test had differing repeats '
        'and passed two of three answer checks. Quality work remains.', research=True),
        'nemotron-35-lightning-30b-a3b-nd9fee29e-16k-p4')
    int4 = use_profile(pick('qwen38-27b-autoround-int4-b70', 'Qwen3.8 27B AutoRound INT4',
        'Qualified package · one or two cards',
        'A dense 27B chat and coding option. The package has exact-output gates; this one-card '
        'October test also repeated identically alone and with four users.'),
        'qwen38-27b-int4-fixed-k-one-gpu-p4')
    # The package manifest records two cards, and its guide also measures one card
    # (R304 TP1) on the same 12-prompt suite. Show both qualified numbers; keep the
    # October one-card check only for the many-user and prompt-reading bars.
    int4_path = 'experiments/qwen38-27b-b70/data/2026-09-05-qwen38-int4-graph-capture-tp2-mtp4-r247-result.json'
    int4_record = pkgs['qwen38-27b-autoround-int4-b70']['library']['featured_metric']
    assert int4_record['evidence'] == int4_path
    int4['cards_label'] = '1–2 cards'
    int4['metrics'] = [
        measurement(int4_path, ['R304_tp1_depth4_v0290_rebase_full', 'rates'],
                    label='One person · 1 card', scope='qualified; two runs 81.17 / 81.16', digits=2),
        dict(value=int4_record['value'], evidence=int4_path, label='One person · 2 cards',
             scope='qualified package record; MTP depth 4', digits=2, scale=250, unit='tok/s'),
    ] + [dict(m, label=m['label'] + ' · 1 card') for m in int4['metrics'] if m['label'] != 'One person']
    int4['note'] = ('One-person bars: fixed 12-prompt suite, 512-token cap; every answer matched plain decoding. '
                    'The 4-people and prompt-reading bars come from a separate October 10 one-card check '
                    '(300-token prompt, 256 output tokens). Clean-host replay pending.')
    fp8 = use_profile(pick('qwen38-27b-fp8-vllm-tp1-b70', 'Qwen3.8 27B FP8',
        'Qualified lossless package · one-card speed check',
        'Choose this 27B setup for official FP8 weights and full 16-bit KV. Target-verified drafting '
        'passed the package’s exact-output checks. The tested profile serves one request at a time.'),
        'qwen38-27b-fp8-tp1-b70-recommended-p1')
    # A single-request-only profile has no meaningful many-user comparison.
    fp8['metrics'] = [m for m in fp8['metrics'] if m['label'] != '1 people']
    gemma = pick('gemma4-26b-a4b-q8-b70-125tps-20260701', 'Gemma 4 26B-A4B Q8',
        'Lab record · target-verified draft',
        'A 26B model with about 4B parameters active per token, using 8-bit weights. '
        'The cold-suite record passed its canaries. The separate shared-server test below '
        'uses no draft and can change answers when other users join.')
    gemma['note'] = 'Cold 12-prompt record, 512-token cap, MTP depth 3. Historical binary/draft pins and clean-host replay remain incomplete.'
    flash = pick('qwen38-flash-next-fp8-tp4-mtp1-exactgdn-b70-47tps-20260913',
        'Qwen3.8 Flash-Next 125B-A6B', 'Certified lossless result · four cards',
        'The large FP8 flagship, with about 6B parameters active per token. Accepted draft tokens '
        'are verified by the unchanged target. Exact-output and quality evidence are bound to the record.')
    flash['note'] = 'Cold realistic suite; one user, full BF16 KV. Certified result; expert lab replay, portable installer still incomplete.'
    shared = pick('qwen38-27b-fp8-vllm-tp2-asrock-b70', 'Qwen3.8 27B FP8 · shared chat',
        'Exact tested outputs · multi-user speed not certified',
        'For two cards and many people at once. The 64-user check matched the saved one-user answers '
        'on both passes. This is Qwen 27B, a separate model from Flash-Next.')
    shared_path = 'experiments/qwen38-27b-b70/data/2026-10-07-fp8-two-card-multi-user/summary.json'
    shared['metrics'] = [measurement(shared_path, ['strict', 'decode_tokens_s'], scope='single-user MTP5', digits=2),
        measurement(shared_path, ['multi_user', 'suites', 'short', 'passes', 4, 'tok_s_together'],
                    label='64 people, total', scope='short prompts, no draft', digits=0, scale=1400)]
    shared['note'] = '64-user passes: 875.31 and 875.05 tok/s, 128 output tokens per user, same server. No fresh-server speed certification; not long input for every user.'
    minimax = pick('minimax-m27-b70-89tps-20260520', 'MiniMax M2.7 · 229B INT4',
        'Historical quality-gated record · four cards',
        'A much larger mixture-of-experts model. Exact short-output checks, semantic tasks and '
        'arithmetic passed. The displayed speed is the historical short-context record.')
    minimax['note'] = 'Historical mean of four warm 512-input / 1,536-output runs at 2K context; not a cold-suite headline. The 32K recipe has a separate slower result.'
    laguna = pick('laguna-s-2.1-int4-b70-125tps-20260731', 'Laguna S 2.1 INT4',
        'Quality-checked lab record · four cards',
        'A coding model with a target-verified DFlash draft. The record keeps its exactness '
        'checks and test conditions in a replay packet.')
    laguna['note'] = '13 cold prompts on one server start; full BF16 KV. Historical lab replay; clean-host certification pending.'
    muse = pick('muse-glimmer-30b-q8-woq-b70-100tps-20260813', 'Muse Glimmer 30B Q8 WOQ',
        'Target-verified record · four cards measured',
        'The Q8 weights alone exceed one B70’s memory. This measured four-card setup uses '
        'a BF16 DFlash assistant; it is not a one-card recipe.')
    muse['note'] = 'Mean across two fresh three-prompt runs, 256 output tokens; not the full varied-suite median. Clean-host certification pending.'
    lfm24 = pick('lfm25-24b-a2b-q8-b70', 'LFM2.5 24B-A2B Q8',
        'Exact-output package · one card',
        'Liquid AI’s 24B mixture-of-experts model, with about 2B parameters active per token, in 8-bit form. '
        'Every answer matched llama.cpp’s plain SYCL path on both fresh servers.')
    lfm24['note'] = 'Median of two fresh servers, 12-prompt suite, 512-token cap; one user, F16 KV. Clean-host replay pending.'
    sc117 = pick('sc117-iq3s-b70-research-draft-20261028', 'SC117 Flash-Next IQ3_S · our own engine',
        'Research recipe · expert setup',
        'The lab’s own B70 engine running SC117’s IQ3_S quantization of Flash-Next, with 32-bit activations '
        'and attention cache. Three target cards plus a draft card hold a 262K context; outputs match '
        'CPU-checked reference answers.', research=True)
    sc117_pair = 'archive/own-xpu-runtime-legacy/research/pp4-review-2026-10-28/dedicated-depth2-gate/full12-r2-paired-summary.json'
    sc117_long = 'archive/own-xpu-runtime-legacy/research/pp4-review-2026-10-28/equal16-topology-screen/equal16-r1-evidence/summary.json'
    long_run = read(sc117_long)
    assert long_run['identity']['control_cuts'] == read(sc117_pair)['identity']['boundaries'] == [0, 17, 33, 48]
    prompt = long_run['identity']['prompt_tokens']
    sc117['metrics'] = [
        measurement(sc117_pair, ['depth3_full_decode_tps'], label='One person · 4 cards',
                    scope='12 prompts, 64K context; all-interval rate', digits=2),
        measurement(sc117_long, ['control', 'all511_tps'], label='After a long prompt',
                    scope=f'{prompt:,} input tokens, 262K context', digits=1),
        dict(value=prompt / long_run['control']['ttft_s'], evidence=sc117_long, label='Reads a prompt',
             scope=f'{prompt:,} input tokens / first-token wait', digits=0, scale=4200, unit='tok/s'),
    ]
    sc117['note'] = ('Lab observations, not certified records; no one-command launcher or clean-host installer yet. '
                     'The faster four-card split in the banner above (64K context) is a separate setup from this 262K layout.')
    deepseek = dict(id='deepseek-v4-research', name='DeepSeek V4 Flash · 180B research', cards=4,
        detail='models/deepseek-v4.html', guide='repro/deepseek-v4-flash-k160-b70-80tps-20260718/README.md',
        setup='Community-trimmed FP8 / FP4 experts · FP8 KV · vLLM XPU',
        status='Experimental, lossy checkpoint · not a lossless recommendation',
        why='A separate research option. Exact checks apply only to this trimmed target; they do not '
            'prove equality to the original model. It also uses compressed KV.', research=True,
        metrics=[], note='Historical 128-token test; not eligible for a current lossless headline. See the full record and provenance limits.')
    # Preserve the observed range, not a hand-picked high, for the research arm.
    run = next(r for r in read('families/deepseek-v4.json')['run_measurements']
               if r['id'] == 'deepseek-v4-k160-tp4-ep-dspark7-strict')
    deepseek['observation'] = (f"{min(run['metrics']['decode_tok_s']):.2f}–{max(run['metrics']['decode_tok_s']):.2f} tok/s "
                               '(historical research observations)', run['evidence'])
    video = pick('ltx25-continuation-stream-b70-145f-20261010', 'LTX 2.5 · continuing video stream',
        'Byte-exact compared chunks · sustained speed pending',
        'A stream of generated video on four cards, designed to keep continuing around the clock. '
        'Compared frames, latents and audio match the reference bytes. Seam and audio acceptance remain open.', research=True)
    path = 'repro/ltx25-continuation-stream-b70-145f-20261010/evidence/pacing-snapshot.json'
    run = next(r for r in read(path)['runs'] if r['packet'] == '135' and r['work_dir'].endswith('/s135-live01'))
    raw = run['raw_statistics']['median_s'] / run['new_video_seconds_per_continuation']
    early = run['statistics']['median_s']
    video['observation'] = (f'{raw:.3f} seconds elapsed per second of video', path)
    video['note'] = (f'Recorded delivery cadence: {run["raw_statistics"]["median_s"]} seconds per six new video seconds '
                     f'over {run["raw_statistics"]["n"]} periods, including pacing. Early unthrottled window: '
                     f'{early} seconds over {run["statistics"]["n"]} periods. Neither proves sustained 24/7 uptime. '
                     'Lab replay; public runtime rebuild incomplete.')
    small = []
    for pid, name, profile, status, why in [
        ('qwen35-9b-w4a16-b70','Qwen3.5 9B INT4','qwen35-9b-w4a16-b70-one-gpu-p8',
         'Qualified package · October speed check','A compact chat option. Repeats and concurrent answers matched in this check; package exactness gates are separate.'),
        ('qwen35-9b-fp8-b70','Qwen3.5 9B FP8','qwen35-9b-fp8-b70-one-gpu-p8',
         'Qualified package · October speed check','The compact model with FP8 weights. Repeats and concurrent answers matched in this check.'),
        ('ornith-15-9b-q8-b70','Ornith 1.5 9B Q8','ornith-15-9b-q8-b70-nd9fee29e-16k-p4',
         'Strict headline withheld','Complete answers differed across fresh servers. The October check also had differing repeats and passed two of three answer checks.'),
        ('qwen35-4b-w4a16-b70','Qwen3.5 4B INT4','qwen35-4b-w4a16-b70-one-gpu-p8',
         'Qualified package · October speed check','A small model for lighter tasks. Repeats matched in the October test; answers changed with concurrent users.'),
        ('lfm25-26b-q8-b70','LFM2.5 2.6B Q8','lfm25-26b-q8-b70-nd9fee29e-16k-p4',
         'Qualified package · separate October check','A 2.6B model. The strict package passed its gates; the October setup failed its quick answer check and concurrent answers differed.'),
    ]:
        small.append(use_profile(pick(pid, name, status, why), profile))
    h3 = pick('minimax-h3-pruned-bf16-tp2-b70-20261004',
        'MiniMax-H3 · video with audio on two cards',
        'Owner-approved Comfy-Org denoiser · exact scheduling',
        "Comfy-Org's published pruned BF16 denoiser (minimax_h3_fl2va_pruned_bf16.safetensors): all weights bit-exact with the official checkpoint except the AdaLN tables, which that release replaces with a fitted approximation (lab analysis: below the BF16 noise floor); the 2x result is an exact scheduling speedup against that denoiser's own reference (32 MATCH / 0 DIFFERS, 8 repeat passes).", research=True)
    h3_path = 'repro/minimax-h3-pruned-bf16-tp2-b70-20261004/featured-observation.json'
    h3_run = read(h3_path)
    assert h3_run['run_name'] == 'duet-20261004T042838Z'
    assert h3_run['wall_seconds'] == 3173 and h3_run['clips'] == 8
    h3['observation'] = (f"{h3_run['wall_seconds']/h3_run['clips']:.1f} seconds per clip (eight-clip batch average)", h3_path)
    h3['note'] = ('124 frames at 960×544 per clip; 24 fps is playback speed. '
                  '32 MATCH / 0 DIFFERS, 8 repeat passes against its own reference. '
                  'The 2× comparison uses an 800.8 s/clip ledger-recorded baseline, raw receipts not retained. '
                  'Measured on turin: two B70 cards, 15 GiB RAM. Baseline raw receipts, clean runtime build, independent full-suite repeat, portable path/stop qualification and public release evidence remain incomplete.')
    # One editorial role per featured setup; scores never clear quality gates.
    # Owner rule (B70 audience): one-card picks first, then multi-card flagships, then video.
    featured = [int4, fp8, gemma, flash, laguna, shared, h3, video]
    roles = ['Everyday assistant', 'Longer documents with official FP8 weights',
             'Fast single-user replies on one card', 'Larger model for demanding tasks',
             'Dedicated coding setup', 'Many people at once',
             'Independent video clips with audio on two cards', 'Continuing video with audio']
    for p, role in zip(featured, roles):
        p['role'] = role
    shared['lead_bars'] = 2
    int4['lead_bars'] = 2
    int4['why'] = ('Start here for everyday chat and code, on one card or two. A recent dense 27B model '
                   'from the widely used Qwen family, with an optimized INT4 recipe. '
                   'On both card counts every test answer matched plain decoding.')
    gemma['why'] = ('Our fast one-card pick among the larger, quality-gated packages: '
                   '26B total parameters, about 4B active, and 8-bit weights. '
                   'Its cold-suite record uses target-verified drafting; the table below uses a different, no-draft setup.')
    fp8['why'] = ('For longer documents on one card, with official FP8 weights and full 16-bit KV. '
                 'The package measures real inputs through 16K tokens; its configured 32K limit is not a measured 32K speed.')
    profile = next(p for p in pkgs[fp8['id']]['performance_profiles']
                   if p['id'] == 'decode-vs-context-recommended')
    point = next(p for p in profile['points'] if p['context_tokens'] == 16384)
    fp8['metrics'].append(dict(value=point['value'], evidence=profile['evidence'],
        label='After a long prompt', scope='16,384 input tokens; separate context test',
        digits=2, scale=250, unit='tok/s'))
    flash['why'] = ('For four-card owners who want a larger model for demanding reasoning and agent tasks. '
                    'The recent 125B-A6B Qwen has a certified lossless result here; '
                    'its capability standing comes from publisher evaluations, not our speed test.')
    return [('task-picks', 'Pick the job you want to do', featured),
            ('other-picks', 'Other models and research options',
             [sc117, minimax, muse, lfm24, ornith, nemotron, deepseek] + small[:3]),
            ('small-quick', 'Small and quick · under 9B', small[3:])]


def render_bar(m, scope=True):
    # The sources are linked once under "Test details"; no implied certification.
    width = 100 * m['value'] / m['scale']
    if width > 100:
        raise ValueError('Featured scale must include every measurement')
    return (f'<div class="pick-bar-row"><span class="pick-bar-label">{esc(m["label"])}</span>'
            f'<div class="pick-track" aria-hidden="true"><div class="pick-fill" style="width:{width:.2f}%"></div></div>'
            f'<span class="pick-val"><b>{m["value"]:,.{m["digits"]}f} {esc(m["unit"])}</b>'
            + (f'<small>{esc(m["scope"])}</small>' if scope else '') + '</span></div>')


def render_pick(pick, rank):
    """One line on the use, the speed and the main limit. Everything else is folded."""
    research = ' research' if pick['research'] else ''
    use, limit = PLAIN[pick['id']]
    shown = pick['metrics'][:pick.get('lead_bars', 1)]
    lead = [render_bar(m, scope=False) for m in shown]
    if pick.get('observation'):
        label, evidence = pick['observation']
        data = ' (JSON)' if evidence.endswith('.json') else ''
        lead.append(f'<p class="pick-note"><a href="{GITHUB}{esc(evidence)}">{esc(label)}{data}</a></p>')
    more = [render_bar(m) for m in pick['metrics'][len(shown):]]
    if more:
        more = [f'<div class="pick-bars">{"".join(more)}</div>']
    scopes = [f'{m["label"]}: {m["scope"]}' for m in shown if m['scope']]
    if scopes:
        more.append(f'<p class="pick-note">Speed shown above. {esc(". ".join(scopes))}.</p>')
    if not any(m['label'].startswith('Reads a prompt') for m in pick['metrics']) and pick['id'] not in {'ltx25-continuation-stream-b70-145f-20261010', 'minimax-h3-pruned-bf16-tp2-b70-20261004'}:
        more.append('<p class="pick-note">Prompt reading: not measured for this exact result.</p>')
    more.append(f'<p class="pick-note">{esc(pick["note"])}</p>')
    sources = list(dict.fromkeys(m['evidence'] for m in pick['metrics']))
    data_links = ''.join(f'<a href="{GITHUB}{esc(path)}">Raw data{f" {n}" if len(sources) > 1 else ""} (JSON)</a>'
                         for n, path in enumerate(sources, 1))
    return f'''      <li class="pick-row{research}" data-pick-id="{esc(pick['id'])}">
        <div class="pick-head"><span class="pick-rank">{rank}</span><div>
          <h3><a href="{esc(pick['detail'])}">{esc(pick['name'])}</a> <span class="card-chip">{esc(pick.get('cards_label') or str(pick['cards']) + (' cards' if pick['cards'] != 1 else ' card'))}</span><small>{esc(pick['setup'])}</small></h3>
          <p class="pick-why"><strong>For:</strong> {esc(use)}<br><strong>Limit:</strong> {esc(limit)}</p>
        </div></div>
        <div class="pick-bars">{''.join(lead)}</div>
        <div class="pick-links"><a class="button" href="{esc(pick['detail'])}">Setup page</a><a href="{GITHUB}{esc(pick['guide'])}">Guide on GitHub</a></div>
        <details class="pick-more"><summary>Test details</summary>
          <p class="pick-note"><strong>{esc(pick['status'])}.</strong> {esc(pick['why'])}</p>
          {''.join(more)}
          <p class="pick-data">{data_links}</p>
        </details>
      </li>'''


def host_ram_gib(catalog, package_id):
    """Host RAM floor from the package manifest, in GiB (no rounding up or down)."""
    package = next(p for p in catalog['packages'] if p['id'] == package_id)
    value = package['hardware']['host_ram_min_bytes'] / 2**30
    if value != int(value):
        raise ValueError(f'Host RAM floor is not a whole GiB: {package_id}')
    return int(value)


def render(catalog):
    fours = [read(path) for path in SC117_TP_BEST]
    two = read(SC117_TP_TWO)
    for arm in fours + [two]:
        assert arm['prompts'] == 12 and all(row['cached_tokens'] == 0 for row in arm['rows'])
        # Outputs must match the two-card control exactly (the trims build reproduces its state with flags off).
        assert [r['output_sha256'] for r in arm['rows']] == [r['output_sha256'] for r in two['rows']]
    rates = sorted(arm['median_decode_tok_s'] for arm in fours)
    rate = f"{rates[0]:.2f}–{rates[-1]:.2f}"
    base = f"{two['median_decode_tok_s']:.2f}"
    out = [START, '''<section id="featured">
  <div class="wrap">
    <h2 id="t-featured">What should I run?</h2>
    <p class="sub">On one B70, start with Qwen 27B INT4 for everyday work or Gemma 26B for fast replies. Two cards can share a Qwen chat or make video clips. Four cards open up Flash-Next, Laguna for code, and LTX for video. For six cards, see the <a href="#deepseek-v41-highlight">DeepSeek V4.1 long-prompt run</a>.</p>
    <p class="sub">Speeds are in tokens per second (tok/s), and a token is about three quarters of a word. The tests differ, so use <a href="#uniform">Same test, every model</a> to compare them. <a href="https://github.com/steveseguin/b70-optimization-lab/blob/main/notes/2026-10-10-neural-download-featured-ranking.md">How we chose these</a></p>''']
    for group_id, title, picks in groups(catalog):
        if group_id in ('small-quick', 'other-picks'):
            out.append(f'<details id="{group_id}"><summary>{esc(title)}</summary>')
        else:
            out.append(f'<h3 id="{group_id}">{esc(title)}</h3>')
        if group_id == 'other-picks':
            out.append(f'<p class="research-links native-result-link"><span class="status research">October 30 comparison</span><a href="own-runtime.html#current-sc117">SC117 Flash-Next IQ3_S on four B70s: {rate} tok/s</a><span>Each layer split exactly across two cards; two cards: {base} tok/s, identical outputs. Fresh servers, 12 cold prompts, 64K context. <a href="models/sc117-iq3s-b70-research-draft-20261028.html">Expert research recipe</a>; no installer yet.</span></p>')
        out.append('<ol class="pick-list">')
        out.extend(render_pick(p, n) for n, p in enumerate(picks, 1))
        out.append('</ol>')
        if group_id in ('small-quick', 'other-picks'):
            out.append('</details>')
    out.extend(['''    <p class="pick-scale">Bars use fixed scales: one person 250 tok/s; combined users 1,400 tok/s; prompt reading 4,200 tok/s. User counts and tests differ; every value's receipt is linked under Test details. Video has its own units and no token-speed bar.</p>
    <p class="research-links">Every recipe is also in the <a href="models/">model library</a>. MiniMax-H3 makes video with sound. It has <a href="https://github.com/steveseguin/b70-optimization-lab/blob/main/experiments/minimax-h3-b70/README.md">public lab notes</a>, and a package that uses Comfy-Org’s pruned weights, whose public build isn’t finished.</p>
  </div>
</section>''', END])
    return '\n'.join(out)


def update(catalog):
    path = ROOT / 'index.html'
    source = path.read_text()
    if START in source:
        begin, finish = source.index(START), source.index(END) + len(END)
    else:
        begin = source.index('<section id="featured">')
        finish = source.index('</section>', begin) + len('</section>')
    expected = source[:begin] + render(catalog) + source[finish:]
    if source != expected:
        path.write_text(expected)
