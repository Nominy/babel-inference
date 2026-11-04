import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { loadTypeScriptMorphology } from '../src/morphology-resources';

const stage = process.env.BABEL_MORPHOLOGY_TS_STAGE;
const python = process.env.BABEL_MORPHOLOGY_PYTHON;
test('TS morphology equals frozen Python observable lookup for dictionary and productive unknown forms', {
  skip: !stage || !python || !existsSync(resolve(stage, 'resources/manifest.json'))
    ? 'Set BABEL_MORPHOLOGY_TS_STAGE and BABEL_MORPHOLOGY_PYTHON to a parity-accepted conversion' : false,
}, async () => {
  const root = resolve(stage!, 'resources');
  const morphology = await loadTypeScriptMorphology({
    manifestPath: 'manifest.json',
    loadFile: async path => new Uint8Array(readFileSync(resolve(root, path))),
  });
  const words = ['', 'все', 'еще', 'елки', 'берет', 'семен', 'четвертых', 'трехсотыми', 'полторы', 'пятого', 'января', 'года', '«МАЯ», ', 'неологизмовый', 'бутявками', 'квакозяброго', 'сверхъелочный', 'псевдокошками', 'ультрасиними', 'блаблакотов', 'кот-то', 'интернет-елка', 'человек-гора', 'по-западному', 'ß', 'İ', 'Σ', 'ς', 'ﬁ', '21', 'NaN', 'xii'];
  const script = `
import sys,json
sys.path.insert(0,sys.argv[1])
import ru_numerals as ru
outputs=[]
for word in json.load(sys.stdin):
    following=word.strip(' ,.?!:;"«»').casefold()
    outputs.append({'lemma':ru.lemma(word),'yoForms':list(ru.yo_forms(word)),
      'dateWord':bool(following) and any(p.normal_form in ru.DATE_WORDS for p in ru._MORPH.parse(following))})
print(json.dumps(outputs,ensure_ascii=False))
`;
  const result = spawnSync(python!, ['-c', script, resolve(stage!, 'frozen-source')], {
    input: JSON.stringify(words), encoding: 'utf8', timeout: 30_000,
    env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
  });
  assert.ifError(result.error);
  assert.equal(result.status, 0, result.stderr);
  const expected = JSON.parse(result.stdout);
  for (let i = 0; i < words.length; i += 1) assert.deepEqual(morphology.lookup(words[i]!), expected[i], words[i]);
});
