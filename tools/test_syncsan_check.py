"""CPU regression for the complete shell runner. No NVIDIA or Python packages needed."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class Coverage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / 'tools').mkdir()
        shutil.copyfile(Path(__file__).with_name('syncsan_check.sh'), self.root / 'tools/syncsan_check.sh')
        self.stub('python', 'exit 0')
        self.stub('nvidia-smi', 'echo 9.0')
        self.stub('syncsan', '''
if [ "$1" = where ]; then echo "$0"; exit 0; fi
if [ "$1" != run ]; then exit 99; fi
echo '1 passed'
if [ "${SYNCSAN_ADVERSARIAL:-0}" = 1 ]; then exit 9; fi
printf '%s\\n' "$MESSAGE"
exit "$RC"
''')

    def stub(self, name, body):
        path = self.root / name
        path.write_text('#!/bin/sh\n' + body + '\n')
        path.chmod(0o700)

    def check_log(self, text, expected, rc=0, strict=0, adversarial=0):
        env = dict(PATH=f'{self.root}:{os.defpath}', PYTHON=str(self.root / 'python'),
                   MESSAGE=text, RC=str(rc), STRICT_COVERAGE=str(strict), ADVERSARIAL=str(adversarial))
        p = subprocess.run(['bash', 'tools/syncsan_check.sh'], cwd=self.root, env=env,
                           capture_output=True, text=True, timeout=10)
        self.assertEqual(p.returncode, expected, p.stdout + p.stderr)
        return p.stderr

    def test_uninstrumented(self):
        for line in ('', 'syncsan: no instrumented launches', 'syncsan: 0 instrumented launches,'):
            self.assertIn('ERROR', self.check_log(line, 2))

    def test_partial(self):
        for line in ('syncsan: 510 instrumented launches, 0 distinct racing instruction pairs (0 race records), 12100 accesses untracked (shadow full)',
                     'syncsan: 1 instrumented launches,\nsyncsan: WARNING 4 releases were not tracked',
                     'syncsan: 1 instrumented launches,\nsyncsan: 3 launches ran unchecked',
                     'syncsan: 1 instrumented launches,\nsyncsan: 4 memory checks placed, 2 instructions left unchecked for it (0 writes)'):
            self.assertIn('WARNING', self.check_log(line, 0))
            self.check_log(line, 2, strict=1)

    def test_success(self):
        self.check_log('syncsan: 1 instrumented launches, 0 distinct racing instruction pairs (0 race records), 0 accesses untracked (shadow full)', 0, strict=1)

    def test_preserve_first_failure(self):
        self.check_log('', 139, rc=139, adversarial=1)
        self.check_log('syncsan: 1 instrumented launches,', 1, rc=1, strict=1)
        self.check_log('syncsan: 1 instrumented launches,', 9, adversarial=1)


if __name__ == '__main__':
    unittest.main()
