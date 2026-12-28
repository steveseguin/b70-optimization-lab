"""Validate packed EP6 evidence and publish a compact, read-only view for ML Bottleneck."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT.parent/'ideal-profiles'))
from feedback import read, require, review

# Preserve the order of the original experiments, independently of submission date.
WAVES = {
    'f72e2201115fce7e': 'Reference', '5505592143a60f83': '43', 'b095947ca93c26d7': '44',
    '17be744a3546749f': '46', '019876cb0ff6c168': '47', '8ef1576edb80539f': '48',
    '57c29c6a81083f53': '49',
}


def export():
    with tempfile.TemporaryDirectory() as tmp:
        reviewed = review(ROOT, Path(tmp)/'review', check=True)
    rows = []
    for key, pairs in reviewed['replays'].items():
        with (ROOT/'ep6'/key/'stages.csv').open(encoding='utf8', newline='') as stream:
            stages = list(csv.DictReader(stream))
        for pair in pairs:
            record = read(ROOT/(pair['record']+'.json'))
            work = record['workload']
            mode = work['mode']
            require(record['status'] == 'measured' and not record['profiled'] and len(record['runs']) >= 2,
                    'Expected repeated unprofiled runs')
            require(all(run['outputSha256'] == work['expectedSha256'] for run in record['runs']),
                    'Unexpected output digest')
            gaps = [s for s in stages if s['mode'] == mode]
            top = max(gaps, key=lambda s: float(s['gap_ms']))
            # Never combine instrumented intervals with unprofiled time. These
            # budgets replay observed routing/acceptance and are not forecasts.
            meta = {k: work[k] for k in ('build', 'model', 'revision', 'mode', 'context', 'inputTokens',
                                          'outputTokens', 'kv', 'quantization', 'draft', 'settingsSha256')}
            rows.append(dict(**meta, replay=key, label=WAVES.get(key, work['build']),
                             record=pair['record'], calculator=pair['calculator'], system=record['systemId'],
                             runs=len(record['runs']), firstMs=pair['first'], decodeMs=pair['decode'],
                             replayFirstMs=round(pair['modelFirst'], 4), replayDecodeMs=round(pair['modelDecode'], 4),
                             largestStageGap=dict(stage=top['name'], ms=float(top['gap_ms']))))
    order = list(WAVES)
    rows.sort(key=lambda r: (order.index(r['replay']) if r['replay'] in WAVES else len(order), r['mode']))
    return dict(schema='b70.ep6-replays.v1', timings='unprofiled', budgets='observed schedule', rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    target = ROOT/'ep6'/'catalog.json'
    data = json.dumps(export(), indent=2, sort_keys=True)+'\n'
    if args.check:
        require(target.read_text(encoding='utf8') == data, 'Run export_replays.py to update the EP6 catalog')
    else:
        target.write_bytes(data.encode())
