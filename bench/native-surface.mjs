import { createRequire } from 'node:module';
import { createHash } from 'node:crypto';
import { cp, mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const hash = value => createHash('sha256').update(value).digest('hex');

/** Isolated native Babel storage/editor surface; model endpoints are never emulated. */
export async function createAppliedNativeSurface(config) {
  const ROOT = path.resolve(config.workspace);
  const E2E = path.join(ROOT, 'shared/babel-extension-platform/packages/babel-extension-e2e');
  const labDir = path.resolve(config.labDir);
  await mkdir(labDir, { recursive: true });
  const work = config.persistentLab ? path.join(labDir, 'surface') : await mkdtemp(path.join(labDir, 'native-'));
  await mkdir(work, { recursive: true });
  const { materializeRecreationSnapshot } = await import(pathToFileURL(path.join(E2E, 'src/recreation-snapshot.mjs')).href);
  const { linkDependencies, publicKeys } = await import(pathToFileURL(path.join(E2E, 'src/build.mjs')).href);
  const { startScenarioServer } = await import(pathToFileURL(path.join(E2E, 'src/server.mjs')).href);
  const { assertIsolatedMutedBrowser, startNetworkFence } = await import(pathToFileURL(path.join(E2E, 'src/runner.mjs')).href);
  const requireE2e = createRequire(path.join(E2E, 'package.json'));
  const { chromium } = requireE2e('@playwright/test');
  const events = [];
  let api, vite, context, fence;
  let closed = false;
  async function close() {
    if (closed) return;
    closed = true;
    const failures = [];
    for (const operation of [() => context?.close(), () => vite?.close(), () => api?.close(), () => fence?.close()]) {
      try { await operation(); } catch (error) { failures.push(error); }
    }
    await writeFile(path.join(labDir, 'native-events.json'), JSON.stringify(events, null, 2) + '\n');
    if (!config.persistentLab) await rm(work, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
    if (failures.length) throw new AggregateError(failures, 'Native replay teardown failed');
  }
  try {
    // Recreate only this lab's disposable app tree. The persistent browser
    // profile (including verified model caches) must survive a resumed proof.
    if (config.persistentLab) await rm(path.join(work, 'app'), { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
    const app = await materializeRecreationSnapshot({ destinationDir: path.join(work, 'app') });
    await linkDependencies(path.join(E2E, 'fixtures/recreation/app/node_modules'), path.join(app.directory, 'node_modules'));
    const extensionDir = path.join(work, 'helper');
    await cp(config.helperDirectory, extensionDir, { recursive: true });
    const manifestPath = path.join(extensionDir, 'manifest.json');
    const installedManifestBytes = await readFile(manifestPath);
    const manifest = JSON.parse(installedManifestBytes);
    manifest.key ??= publicKeys.helper;
    const helperId = hash(Buffer.from(manifest.key, 'base64')).slice(0, 32)
      .replace(/[0-9a-f]/g, value => String.fromCharCode(97 + parseInt(value, 16)));
    for (const content of manifest.content_scripts ?? []) content.matches = ['http://127.0.0.1/*'];
    for (const resource of manifest.web_accessible_resources ?? []) if (resource.matches) resource.matches = ['http://127.0.0.1/*'];
    manifest.host_permissions = [...new Set([...(manifest.host_permissions ?? []), 'http://127.0.0.1/*'])];
    await writeFile(manifestPath, JSON.stringify(manifest, null, 2) + '\n');
    const artifact = { directory: extensionDir, id: helperId,
      options: manifest.options_page ?? manifest.options_ui?.page, manifest };
    let goldArtifact;
    if (config.goldDirectory) {
      const directory = path.join(work, 'gold');
      await cp(config.goldDirectory, directory, { recursive: true,
        filter: source => !['node_modules', '.git', 'src', 'tests', 'scripts'].includes(path.basename(source)) });
      const filename = path.join(directory, 'manifest.json');
      const original = await readFile(filename);
      const goldManifest = JSON.parse(original);
      if (!goldManifest.key) throw new Error('Genuine Gold build must retain its manifest key');
      for (const content of goldManifest.content_scripts ?? []) content.matches = ['http://127.0.0.1/*'];
      for (const resource of goldManifest.web_accessible_resources ?? []) if (resource.matches) resource.matches = ['http://127.0.0.1/*'];
      goldManifest.host_permissions = [...new Set([...(goldManifest.host_permissions ?? []), 'http://127.0.0.1/*'])];
      await writeFile(filename, JSON.stringify(goldManifest, null, 2) + '\n');
      goldArtifact = { directory, manifest: goldManifest,
        id: hash(Buffer.from(goldManifest.key, 'base64')).slice(0, 32).replace(/[0-9a-f]/g, value => String.fromCharCode(97 + parseInt(value, 16))),
        originalManifestSha256: hash(original), options: goldManifest.options_page ?? goldManifest.options_ui?.page };
    }
    // The scenario server supplies only native app/task persistence. All its model
    // boundaries are blocked below; no synthetic inference may enter benchmark output.
    api = await startScenarioServer({ port: 0, speechFixtures: config.speechFixtures });
    const requireApp = createRequire(path.join(E2E, 'fixtures/recreation/app/package.json'));
    const viteEntry = path.join(path.dirname(requireApp.resolve('vite/package.json')), 'dist/node/index.js');
    const { build, preview } = await import(pathToFileURL(viteEntry).href);
    const requireGold = createRequire(path.join(ROOT, 'drafting/gold-drafting-extension/package.json'));
    const { build: bundleObserver } = requireGold('esbuild');
    const observerSource = requireGold.resolve('@nominy/babel-babel-runtime');
    const observerBuild = await bundleObserver({ entryPoints: [observerSource], bundle: true, write: false,
      format: 'iife', globalName: 'AppliedNativeObserver', platform: 'browser', logLevel: 'warning' });
    const observerScript = observerBuild.outputFiles[0].text;
    const originalWorkingDirectory = process.cwd();
    const priorApi = process.env.BABEL_E2E_API_URL;
    process.env.BABEL_E2E_API_URL = api.url;
    try {
      process.chdir(app.directory);
      await build({ root: app.directory, mode: 'production', clearScreen: false, logLevel: 'warn',
        cacheDir: path.join(work, 'vite-cache') });
      const served = await preview({ root: app.directory, mode: 'production', logLevel: 'warn',
        preview: { host: '127.0.0.1', port: 0, strictPort: true, open: false } });
      vite = { httpServer: served.httpServer, close: () => new Promise((resolve, reject) => {
        served.httpServer.close(error => error ? reject(error) : resolve());
        served.httpServer.closeAllConnections();
      }) };
    } finally {
      process.chdir(originalWorkingDirectory);
      if (priorApi === undefined) delete process.env.BABEL_E2E_API_URL;
      else process.env.BABEL_E2E_API_URL = priorApi;
    }
    const baseURL = `http://127.0.0.1:${vite.httpServer.address().port}`;
    const origins = new Set([new URL(baseURL).origin, new URL(api.url).origin]);
    let modelSupplier = null;
    if (config.modelSupplier) {
      const supplied = new URL(config.modelSupplier.baseUrl);
      if (supplied.protocol !== 'http:' || supplied.hostname !== '127.0.0.1' || supplied.username || supplied.password ||
          supplied.search || supplied.hash || supplied.pathname.replace(/\/+$/, '') !== '/local-model' ||
          !Array.isArray(config.modelSupplier.files)) throw new Error('Only an explicit loopback static model supplier is permitted');
      const names = ['manifest.json', ...config.modelSupplier.files];
      if (names.some(name => typeof name !== 'string' || !name || /[\\%:?#\x00-\x1f]/.test(name) ||
          name.split('/').some(part => !part || part === '.' || part === '..'))) throw new Error('Invalid static model supplier file allowlist');
      modelSupplier = { baseUrl: supplied.href.replace(/\/+$/, ''), origin: supplied.origin,
        paths: new Set(names.map(name => `/local-model/${name}`)) };
    }
    fence = await startNetworkFence({ allowedOrigins: [baseURL, api.url, ...(modelSupplier ? [modelSupplier.origin] : [])], events });
    const profile = path.join(work, 'profile');
    await mkdir(profile, { recursive: true });
    context = await chromium.launchPersistentContext(profile, {
      // Default: hidden, muted replay surface. `headed` opens a visible, audible window for human inspection.
      channel: 'chromium', headless: !config.headed, executablePath: config.browserExecutable,
      ignoreDefaultArgs: ['--disable-extensions'],
      args: [`--disable-extensions-except=${[extensionDir, goldArtifact?.directory].filter(Boolean).join(',')}`,
        `--load-extension=${[extensionDir, goldArtifact?.directory].filter(Boolean).join(',')}`,
        ...(config.headed ? [] : ['--mute-audio']), '--enable-automation', '--remote-debugging-port=0',
        '--proxy-bypass-list=<-loopback>', '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
        '--force-webrtc-ip-handling-policy=disable_non_proxied_udp', '--disable-quic'],
      proxy: { server: fence.url }, serviceWorkers: 'allow',
      viewport: config.viewport ?? { width: 1600, height: 1000 },
      deviceScaleFactor: config.deviceScaleFactor ?? 1.1,
      locale: 'en-US', timezoneId: 'UTC', acceptDownloads: false
    });
    // The mute attestation guards automated replays; a headed inspection window is deliberately audible.
    if (!config.headed) await assertIsolatedMutedBrowser(context, profile);
    context.on('page', page => {
      page.on('pageerror', error => events.push({ type: 'page-error', message: error.message }));
      page.on('console', message => { if (message.type() === 'error') events.push({ type: 'console-error', message: message.text() }); });
    });
    await context.route('**/*', async route => {
      const request = route.request(), url = new URL(request.url());
      if (['chrome-extension:', 'data:', 'blob:', 'about:'].includes(url.protocol)) return route.continue();
      if (modelSupplier && url.origin === modelSupplier.origin && modelSupplier.paths.has(url.pathname) &&
          ['GET', 'HEAD', 'OPTIONS'].includes(request.method())) return route.continue();
      if (origins.has(url.origin) && !/^\/(?:v1|api\/(?:draft|broker|audio-enhancement)|__e2e__\/(?:control|reset))(?:\/|$)/.test(url.pathname)) return route.continue();
      events.push({ type: 'denied', method: request.method(), origin: url.origin, path: url.pathname });
      return route.abort('blockedbyclient');
    });
    async function options(name = 'helper') {
      const selected = name === 'gold' ? goldArtifact : name === 'helper' ? artifact : null;
      if (!selected?.options) throw new Error(`Unknown native replay extension: ${name}`);
      const page = await context.newPage();
      await page.goto(`chrome-extension://${selected.id}/${selected.options}`);
      await page.waitForFunction(id => globalThis.chrome?.runtime?.id === id, selected.id);
      return page;
    }
    async function setExtensionSettings(name, settings) {
      if (name !== 'helper') throw new Error('Only the actual Helper is installed on the native replay surface');
      const page = await options();
      try {
        return await page.evaluate(async settings => {
          const current = await chrome.storage.local.get('settings');
          const next = { ...(current.settings ?? {}), ...settings };
          await chrome.storage.local.set({ settings: next });
          return (await chrome.storage.local.get('settings')).settings;
        }, settings);
      } finally { await page.close(); }
    }
    const settingsPage = await options();
    try {
      await settingsPage.evaluate(async ({ settings, workflowDefaults, replacementRules }) => {
        await chrome.storage.local.set({ settings: { ...settings, zipEnhancer: { ...settings.zipEnhancer, autoGenerate: false } },
          ...(workflowDefaults ? { workflowDefaults } : {}),
          ...(replacementRules ? { babelHelperReplacementRules: replacementRules } : {}) });
      }, { settings: config.settings, workflowDefaults: config.workflowDefaults, replacementRules: config.replacementRules });
    } finally { await settingsPage.close(); }
    const page = await context.newPage();
    if (config.nativeLocalStorage) await page.addInitScript(storage => {
      for (const [key, value] of Object.entries(storage)) if (value !== null) localStorage.setItem(key, value);
    }, config.nativeLocalStorage);
    async function request(endpoint, body) {
      const response = await fetch(`${api.url}/__e2e__/${endpoint}`, body === undefined ? {} : {
        method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
      if (!response.ok) throw new Error(`Native scenario ${endpoint}: HTTP ${response.status}: ${await response.text()}`);
      return await response.json();
    }
    async function installNativeObserver() {
      await page.waitForFunction(() => typeof window.__BABEL_E2E__?.snapshot === 'function', null, { timeout: 60000 });
      await page.addScriptTag({ content: observerScript });
      await page.evaluate(() => {
        const original = window.__BABEL_E2E__;
        const rmsCache = new WeakMap();
        const snapshot = () => {
          const base = original.snapshot();
          const binding = window.AppliedNativeObserver.readBabelTranscriptBindings();
          const playback = window.AppliedNativeObserver.readBabelPlaybackBindings();
          if (!binding || !playback?.isCurrent()) return { ...base, ready: false };
          const tracks = playback.waveTracks.map(({ trackId, wave }) => {
            const buffer = wave.getDecodedData();
            let rms = buffer && rmsCache.get(buffer);
            if (buffer && rms === undefined) {
              let squared = 0;
              for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
                const samples = buffer.getChannelData(channel);
                for (let index = 0; index < samples.length; index++) squared += samples[index] * samples[index];
              }
              rms = Math.sqrt(squared / Math.max(1, buffer.length * buffer.numberOfChannels));
              rmsCache.set(buffer, rms);
            }
            const regionPlugin = wave.getActivePlugins().find(plugin => typeof plugin.getRegions === 'function');
            return { id: trackId, currentTime: wave.getCurrentTime(), duration: wave.getDuration(),
              decoded: Boolean(buffer), decodedSampleRate: buffer?.sampleRate ?? null,
              decodedLength: buffer?.length ?? null, decodedRms: rms ?? null,
              playing: wave.isPlaying(), volume: wave.getVolume(), playbackRate: wave.getPlaybackRate(),
              regions: (regionPlugin?.getRegions() ?? []).map(({ id, start, end }) => ({ id, start, end })) };
          });
          return JSON.parse(JSON.stringify({ ...base,
            ready: Boolean(binding.controller && binding.history),
            reviewActionId: binding.reviewActionId, readOnly: binding.readOnly,
            annotations: binding.annotations, saveState: binding.panel.saveState,
            linterErrors: binding.panel.linterErrors ?? base.linterErrors,
            lintWarnings: binding.panel.lintWarnings ?? base.lintWarnings,
            audio: { ready: tracks.length > 0 && tracks.every(track => track.duration > 0 && track.decoded), tracks } }));
        };
        // Only the local fixture's diagnostic observer changes. The actual
        // native controller, undo history, annotations and WaveSurfer stay owned.
        Object.defineProperty(window, '__BABEL_E2E__', { configurable: true, value: Object.freeze({ snapshot }) });
      });
    }
    const babel = { baseURL, apiURL: api.url, extensionIds: { helper: artifact.id, ...(goldArtifact ? { gold: goldArtifact.id } : {}) },
      state: () => request('state'), control: body => request('control', body),
      options,
      setExtensionSettings,
      async reset(scenario = 'baseline', overrides = {}) {
        const state = await request('reset', { scenario, overrides });
        const route = state.route ?? `${state.page.path}${state.page.search ?? ''}`;
        await page.goto(new URL(route, baseURL).href);
        await installNativeObserver();
        try {
          await page.waitForFunction(() => window.__BABEL_E2E__?.snapshot().ready, null, { timeout: 60000 });
        } catch (error) {
          const diagnostic = await page.evaluate(() => {
            const binding = window.AppliedNativeObserver?.readBabelTranscriptBindings();
            const playback = window.AppliedNativeObserver?.readBabelPlaybackBindings();
            return { snapshot: window.__BABEL_E2E__?.snapshot(), bindings: binding && {
              annotations: binding.annotations?.length, controller: Boolean(binding.controller),
              history: Boolean(binding.history), panelKeys: Object.keys(binding.panel), transcriptKeys: Object.keys(binding.transcript) },
              playback: playback && { current: playback.isCurrent(), waves: playback.waveTracks.length } };
          });
          await writeFile(path.join(labDir, 'native-startup-failure.json'), JSON.stringify(diagnostic, null, 2) + '\n');
          throw error;
        }
        return state;
      }
    };
    if (!config.skipInitialReset) await babel.reset();
    const debugPort = Number((await readFile(path.join(profile, 'DevToolsActivePort'), 'utf8')).split(/\r?\n/)[0]);
    const evidence = { schema: 'babel-applied-native-surface-v1', baseURL, apiURL: api.url,
      cdpURL: `http://127.0.0.1:${debugPort}`, extension: { id: artifact.id, version: manifest.version,
        installedManifestSha256: hash(installedManifestBytes) },
      ...(goldArtifact ? { gold: { id: goldArtifact.id, version: goldArtifact.manifest.version,
        installedManifestSha256: goldArtifact.originalManifestSha256,
        optionsURL: `chrome-extension://${goldArtifact.id}/${goldArtifact.options}` } } : {}),
      profile, persistentLab: Boolean(config.persistentLab),
      snapshotVersion: app.manifest.snapshotVersion, deviceScaleFactor: config.deviceScaleFactor ?? 1.1,
      observerSourceSha256: hash(await readFile(observerSource)), observerBundleSha256: hash(observerScript),
      fixtureInference: 'unused; all fixture AI/engine endpoints are denied',
      staticModelSupplier: modelSupplier ? { baseUrl: modelSupplier.baseUrl, allowedPaths: [...modelSupplier.paths],
        methods: ['GET', 'HEAD', 'OPTIONS'], inference: false } : null,
      overrides: ['localhost-only copied manifest activation', config.headed ? 'headed audible inspection window' : 'muted isolated profile', 'enhancement autoGenerate disabled for already-selected WAVs',
        'read-only fixture snapshot uses actual production transcript/playback bindings for Native and Split modes'] };
    await writeFile(path.join(labDir, 'native-surface.json'), JSON.stringify(evidence, null, 2) + '\n');
    return { page, babel, context, evidence, events, close };
  } catch (error) { await close(); throw error; }
}
