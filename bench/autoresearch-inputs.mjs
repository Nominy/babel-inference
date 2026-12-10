import { existsSync } from 'node:fs';

export const lfm3Fixture = new URL('./autoresearch-lfm3-fixtures.mjs', import.meta.url);
const env = process.env;

export function lfm3Inputs({ main = env.BABEL_LFM3_MAIN, assets = env.BABEL_LFM3_ASSETS, data = env.BABEL_LFM3_DATA } = {}) {
  return { main, assets, data };
}

export const zipInputs = { audio: env.BABEL_ZIP_SOURCE, reference: env.BABEL_ZIP_REFERENCE };

export function missingLfm3Inputs({ main, assets, data } = lfm3Inputs()) {
  return [
    [lfm3Fixture, 'bench/autoresearch-lfm3-fixtures.mjs'],
    [main, 'BABEL_LFM3_MAIN or --main'],
    [assets, 'BABEL_LFM3_ASSETS or --assets'],
    [data, 'BABEL_LFM3_DATA or --data'],
  ].filter(([file]) => !file || !existsSync(file)).map(([, label]) => label);
}

export function missingZipInputs() {
  return [
    [zipInputs.audio, 'BABEL_ZIP_SOURCE'],
    [zipInputs.reference, 'BABEL_ZIP_REFERENCE'],
  ].filter(([file]) => !file || !existsSync(file)).map(([, label]) => label);
}
