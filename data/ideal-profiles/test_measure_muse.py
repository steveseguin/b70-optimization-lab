"""Synthetic CPU-only replay tests. No model, GPU or system journal access."""
import json
from pathlib import Path
import tempfile
import unittest

import measure_muse as m


class Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.meta = dict(kind='measured', timing='unprofiled', flags=m.FLAGS, build='fake',
                         engineSha256='a'*64, session='mock', board=dict(m.BOARD, pci=m.PCI),
                         profiles={k: v['profileId'] for k,v in m.CASES.items()}, tokens=[7]*4096,
                         weights={k: v['sha256'] for k,v in m.INDEX['gguf'].items()}, startUnixNs=100)
        m.write(self.folder/'run.json', self.meta)
        m.write(self.folder/'complete.json', dict(session='mock', endUnixNs=900))
        self.ref = self.folder/'ref.json'
        self.probe = self.folder/'probe.json'
        m.write(self.ref, dict(schema='mlbottleneck.muse-reference.v1', source='trusted synthetic baseline',
                               profileId=self.meta['profiles'][m.PLAIN], promptSha256=m.digest([[7]*4096]),
                               expectedSha256=m.digest([[42]*128])))
        for i in range(6):
            self.logs(i)

    def logs(self, i, token=42, extra='', err='', dec=None):
        case = m.ORDER[i]
        settings = 'mtp=0'
        mode = '0'
        if case == m.SPEC:
            settings = 'dflash2=15, steps=10, accept=117/140 (83.57%)'
            mode += ' spec=dflash2(k=15)'
        stem = self.folder/f'{i}-{case}'
        stem.with_suffix('.stderr').write_text(
            '[b70_engine] Loaded test (arch=muse-glimmer, L=52, E=6656, FF=19968, H=32/2, HD=128, V=202048)'
            f' on card(s) 0 [{m.PCI}] (TP=1) | ctx=8192 slots=1 kv=f16 mode=lossless mtp={mode} | VRAM=24 GiB\n'+err)
        ms = dec if dec is not None else (1 if i < 2 else 10000)
        stem.with_suffix('.stdout').write_text(
            'PREFILL 4096 tok in 4096 ms (1000 tok/s)\n'
            f'DECODE 128 tok in {ms} ms (12.7 tok/s) [kv=f16, tp=1, slots=1, {settings}, mode=lossless]\n'
            +'TOKENS '+','.join(map(str,[42]*127+[token]))+'\n'+extra)

    def faults(self, **kwargs):
        data = dict(schema='mlbottleneck.muse-faults.v1', session='mock', pci=m.PCI,
                    logsSha256=m.summarize(self.folder)['logsSha256'], available=True, scope='all-six-runs',
                    probe='mock kernel journal', fromUnixNs=99, toUnixNs=901, faults=0)
        self.probe.write_text(json.dumps(dict(data, **kwargs)))
        return self.probe

    def test_verified(self):
        report = m.summarize(self.folder, self.ref, self.faults())
        plain = report['results'][m.PLAIN]
        self.assertEqual((plain['status'], plain['count'], plain['decodeTokS']), ('matched', 2, 12.7))
        self.assertEqual(report['results'][m.SPEC]['status'], 'unmatched')
        self.assertEqual(report['faultCheck']['evidenceSha256'], m.sha(self.probe))
        self.assertEqual(report['outputParity'], 'pass')
        self.logs(2, dec=1)
        self.assertEqual(m.summarize(self.folder, self.ref, self.faults())['results'][m.PLAIN]['status'], 'investigate')

    def test_missing_and_unavailable(self):
        for ref, faults, result in [(self.ref, None, 'unknown'), (None, {}, 'verified-zero'),
                                    (self.ref, dict(available=False, faults=None), 'unavailable')]:
            report = m.summarize(self.folder, ref, None if faults is None else self.faults(**faults))
            self.assertEqual(report['faultCheck']['result'], result)
            self.assertEqual(report['outputParity'], 'pass' if ref else 'unknown')
            self.assertEqual(report['results'][m.PLAIN]['status'], 'unmatched')
            self.assertEqual(len(report['samples']), 6)
            self.assertEqual(report['results'][m.PLAIN]['decodeTokS'], 12.7)

    def test_faults(self):
        for changes in [dict(faults=False), dict(scope='one'), dict(fromUnixNs=101), dict(toUnixNs=899),
                        dict(available=False), dict(logsSha256='b'*64), dict(session='other')]:
            with self.assertRaises(ValueError):
                m.summarize(self.folder, self.ref, self.faults(**changes))
        for count, err in [(1, ''), (0, 'GPU hang detected')]:
            self.logs(3, err=err)
            report = m.summarize(self.folder, self.ref, self.faults(faults=count))
            self.assertEqual(report['results'][m.PLAIN]['status'], 'failed')
            self.assertEqual(len(report['samples']), 6)
            self.assertEqual(report['failures'], ['Fault evidence'])

    def test_output_mismatch(self):
        self.logs(0, token=43)
        report = m.summarize(self.folder, self.ref, self.faults())
        self.assertFalse(report['repeatable'][m.PLAIN])
        self.assertFalse(report['plainParity'])
        self.assertEqual(report['outputParity'], 'fail')
        for i in range(6):
            self.logs(i, token=43)
        report = m.summarize(self.folder, self.ref, self.faults())
        self.assertTrue(all(report['repeatable'].values()) and report['plainParity'])
        self.assertEqual(report['outputParity'], 'fail')
        self.assertEqual(report['results'][m.PLAIN]['status'], 'failed')

    def test_invalid_log_or_reference(self):
        self.logs(5, extra='TOKENS 1,2\n')
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            m.summarize(self.folder)
        self.logs(5)
        self.ref.write_text(json.dumps(dict(m.read(self.ref), promptSha256='b'*64)))
        with self.assertRaisesRegex(ValueError, 'reference'):
            m.summarize(self.folder, self.ref)
        (self.folder/'5-muse.stdout').write_text('')
        with self.assertRaisesRegex(ValueError, 'Missing'):
            m.summarize(self.folder)


if __name__ == '__main__':
    unittest.main()
