import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { runInNewContext } from 'node:vm';
import ts from 'typescript';
import { assertKernelSource, transformProgramManagerSource } from '../build/ort-kernel-transforms.mjs';
import { resolveOrtSource } from '../build/private-source.mjs';

type Data = { id: number; buffer: object };
type Binding = { binding: number; resource: { buffer: object; offset?: number; size?: number } };
type Group = { descriptor: { entries: Binding[]; layout: object; label: string } };
type Pipeline = { getBindGroupLayout(index: number): object };
type Artifact = { computePipeline: Pipeline; programInfo: { name: string } };
type CacheEntry = { entries: Binding[]; inputLength: number; outputLength: number; pipeline: Pipeline; bindGroup: Group };
type Cache = { kernels: Map<number, Map<Artifact, CacheEntry>>; entries: number; hits: number; created: number };
type Manager = {
  zipBindGroupCache?: Cache;
  enableZipBindGroupCache(): void;
  clearZipBindGroupCache(): void;
  run(artifact: Artifact, inputs: Data[], outputs: Data[], dispatch: number[], uniform?: unknown): void;
};
type Command = { kernelId: number; computePipeline: Pipeline; bindGroup: Group; dispatchGroup: number[] };
type ZipBackendInstance = {
  programManager: Manager;
  device: { createBuffer(): never };
  profileTasks: Set<Promise<void>>;
  initialize(env: object, adapter: object): Promise<void>;
  dispose(): void;
};

function cacheOf(manager: Manager): Cache {
  assert.ok(manager.zipBindGroupCache);
  return manager.zipBindGroupCache;
}

// Execute the transformed, pinned upstream class. Only the WebGPU boundary and
// unrelated shader compiler imports are test doubles; no cache algorithm is copied.
function loadClass<T>(source: string, imports: Record<string, unknown>, name: string): T {
  const code = ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS },
  }).outputText;
  const exports: Record<string, unknown> = {};
  runInNewContext(code, {
    exports,
    require: (specifier: string) => {
      if (specifier in imports) return imports[specifier];
      // Shader construction is outside these dispatch-only tests.
      if (specifier.endsWith('webgpu-fp32-accumulation.ts')) return {};
      throw new Error(`Unexpected dependency: ${specifier}`);
    },
  });
  // The source and exported class are pinned local modules, not untrusted data.
  const loaded = exports[name] as T;
  return loaded;
}
const upstream = await readFile(resolveOrtSource('jsep/webgpu/program-manager.ts'), 'utf8');
assertKernelSource('webgpu/program-manager.ts', upstream);
const ProgramManager = loadClass<new (backend: unknown) => Manager>(transformProgramManagerSource(upstream), {
  'onnxruntime-common': { TRACE_FUNC_BEGIN() {}, TRACE_FUNC_END() {} },
  '../log': {}, './ops/common': {},
}, 'ProgramManager');

function fixture(enabled = true) {
  const groups: Group[] = [];
  const events: unknown[][] = [];
  const pass = {
    setPipeline(pipeline: unknown) { events.push(['pipeline', pipeline]); },
    setBindGroup(index: number, group: unknown) { events.push(['group', index, group]); },
    dispatchWorkgroups(...size: number[]) { events.push(['dispatch', ...size]); },
  };
  const backend = {
    currentKernelId: 1 as number | null,
    currentSessionId: 7,
    sessionStatus: 'default',
    capturedCommandList: new Map([[7, [] as Command[]]]),
    pendingDispatchNumber: 0,
    maxDispatchNumber: 128,
    queryType: 'inside-passes',
    device: {
      createBindGroup(descriptor: Group['descriptor']) {
        const group = { descriptor };
        groups.push(group);
        return group;
      },
    },
    getComputePassEncoder() { events.push(['pass']); return pass; },
    writeTimestamp(index: number) { events.push(['timestamp', index]); },
    endComputePass() { events.push(['end']); },
    flush() { events.push(['flush']); this.pendingDispatchNumber = 0; },
  };
  const manager = new ProgramManager(backend);
  if (enabled) manager.enableZipBindGroupCache();
  function pipeline() {
    const layout = {};
    return { getBindGroupLayout(index: number) { events.push(['layout', index]); return layout; } };
  }
  function artifact() { return { computePipeline: pipeline(), programInfo: { name: 'cache-test' } }; }
  // Numeric allocation IDs deliberately collide. Only actual buffer identity is valid.
  function data() { return { id: 1, buffer: {} }; }
  const program = artifact();
  const a = data(), b = data(), c = data();
  function run(inputs = [a, b], outputs = [c], uniform?: unknown, buildArtifact = program) {
    manager.run(buildArtifact, inputs, outputs, [2, 3, 4], uniform);
    const group = events.filter(event => event[0] === 'group').at(-1)![2];
    // The test encoder receives the exact group produced by createBindGroup.
    return group as Group;
  }
  return { manager, backend, groups, events, pipeline, artifact, data, program, a, b, c, run };
}

test('uniform-free dispatch reuses a group without rebuilding entries or looking up layout', () => {
  const f = fixture();
  const first = f.run();
  const entry = cacheOf(f.manager).kernels.get(1)!.get(f.program);
  // Fresh GpuData wrappers and arrays, same actual GPUBuffer identities.
  assert.equal(f.run([{ ...f.a }, { ...f.b }], [{ ...f.c }]), first);
  assert.equal(cacheOf(f.manager).kernels.get(1)!.get(f.program), entry);
  assert.equal(f.groups.length, 1);
  assert.equal(f.events.filter(event => event[0] === 'layout').length, 1);
  assert.equal(cacheOf(f.manager).hits, 1);
  assert.equal(cacheOf(f.manager).created, 1);
  assert.deepEqual(Array.from(first.descriptor.entries, e => e.resource.buffer), [f.a.buffer, f.b.buffer, f.c.buffer]);
  assert.deepEqual(Array.from(first.descriptor.entries, e => e.binding), [0, 1, 2]);
  assert.equal(f.backend.pendingDispatchNumber, 2);
  assert.deepEqual(f.events.filter(event => event[0] === 'timestamp').map(event => event[1]), [0, 1, 2, 3]);
  assert.deepEqual(f.events.filter(event => event[0] === 'dispatch'), [['dispatch', 2, 3, 4], ['dispatch', 2, 3, 4]]);
});

test('every input/output identity, ordering, boundary and pipeline invalidates the last tuple', () => {
  const f = fixture();
  let last = f.run();
  function miss(inputs: Data[], outputs: Data[]) {
    const next = f.run(inputs, outputs);
    assert.notEqual(next, last);
    assert.equal(f.run(inputs, outputs), next);
    last = next;
    assert.equal(cacheOf(f.manager).entries, 1);
    assert.equal(cacheOf(f.manager).kernels.get(1)!.size, 1);
  }
  const replacement = f.data();
  miss([replacement, f.b], [f.c]);
  miss([f.a, f.b], [f.c]); // Returning to an older tuple must miss, not accumulate history.
  miss([f.a, replacement], [f.c]);
  miss([f.b, f.a], [f.c]);
  miss([f.a, f.b], [replacement]);
  miss([f.a, f.b], [f.c]);
  miss([f.a], [f.b, f.c]); // Identical flattened resources, different boundary.
  miss([f.a], [f.b]);
  miss([], [f.a, f.b]);
  f.program.computePipeline = f.pipeline();
  miss([], [f.a, f.b]);
  const saved = cacheOf(f.manager).kernels.get(1)!.get(f.program)!;
  assert.equal(saved.entries.length, 2);
  assert.equal(saved.inputLength, 0);
  assert.equal(saved.outputLength, 2);
});

test('kernel/artifact isolation and uniform fallback never cache uniform resources', () => {
  const f = fixture();
  const first = f.run();
  const other = { ...f.program }; // Even the same pipeline belongs to a distinct artifact slot.
  assert.notEqual(f.run([f.a, f.b], [f.c], undefined, other), first);
  f.backend.currentKernelId = 2;
  assert.notEqual(f.run(), first);
  f.backend.currentKernelId = 1;
  assert.equal(f.run(), first);
  const uniform = { buffer: {}, offset: 0, size: 16 };
  const withUniform = f.run([f.a, f.b], [f.c], uniform);
  assert.notEqual(f.run([f.a, f.b], [f.c], uniform), withUniform);
  uniform.offset = 16;
  assert.notEqual(f.run([f.a, f.b], [f.c], uniform), withUniform);
  assert.equal(withUniform.descriptor.entries.length, 4);
  assert.equal(withUniform.descriptor.entries[3].resource, uniform);
  assert.equal(f.run(), first);
  assert.equal(cacheOf(f.manager).entries, 3);
  assert.equal(cacheOf(f.manager).created, 6);
  f.backend.currentKernelId = null;
  assert.notEqual(f.run(), f.run());
  assert.equal(cacheOf(f.manager).entries, 3);
});

test('cache is opt-in and clearing releases all tuples and disables reuse', () => {
  const f = fixture(false);
  assert.notEqual(f.run(), f.run());
  assert.equal(f.manager.zipBindGroupCache, undefined);
  f.manager.enableZipBindGroupCache();
  assert.equal(f.run(), f.run());
  const cache = cacheOf(f.manager);
  f.manager.clearZipBindGroupCache();
  assert.equal(cache.kernels.size, 0);
  assert.equal(f.manager.zipBindGroupCache, undefined);
  assert.notEqual(f.run(), f.run());
});

test('dynamic kernel/artifact churn is bounded to 4096 last tuples', () => {
  const f = fixture();
  const first = f.run();
  for (let i = 1; i < 4096; i++) {
    f.backend.currentKernelId = i + 1;
    f.run([f.a], [f.c], undefined, f.artifact());
  }
  assert.equal(cacheOf(f.manager).entries, 4096);
  assert.equal(cacheOf(f.manager).kernels.size, 4096);
  f.backend.currentKernelId = 4097;
  f.run();
  assert.equal(cacheOf(f.manager).entries, 1);
  assert.equal(cacheOf(f.manager).kernels.size, 1);
  f.backend.currentKernelId = 1;
  assert.notEqual(f.run(), first);
  assert.equal(cacheOf(f.manager).entries, 2);
});

test('cache hits retain capture commands, real dispatches, timestamps and the 128-dispatch flush', () => {
  const f = fixture();
  f.backend.sessionStatus = 'capturing';
  const first = f.run();
  for (let i = 1; i < 128; i++) assert.equal(f.run(), first);
  const commands = f.backend.capturedCommandList.get(7)!;
  assert.equal(commands.length, 128);
  assert.notEqual(commands[0], commands[1]);
  for (const command of commands) {
    assert.equal(command.kernelId, 1);
    assert.equal(command.computePipeline, f.program.computePipeline);
    assert.equal(command.bindGroup, first);
    assert.deepEqual(Array.from(command.dispatchGroup), [2, 3, 4]);
  }
  assert.equal(f.groups.length, 1);
  assert.equal(cacheOf(f.manager).hits, 127);
  assert.equal(f.events.filter(event => event[0] === 'dispatch').length, 128);
  assert.deepEqual(f.events.filter(event => event[0] === 'timestamp').map(event => event[1]), Array.from({ length: 256 }, (_, i) => i));
  assert.deepEqual(f.events.slice(-3), [['timestamp', 255], ['end'], ['flush']]);
  assert.equal(f.backend.pendingDispatchNumber, 0);
  f.backend.queryType = 'at-passes';
  f.run();
  assert.deepEqual(f.events.slice(-2), [['timestamp', 1], ['end']]);
});

test('failed bind-group construction is not cached and the original failure propagates', () => {
  const f = fixture();
  const create = f.backend.device.createBindGroup;
  const failure = new Error('device validation failed');
  f.backend.device.createBindGroup = () => { throw failure; };
  assert.throws(() => f.run(), error => error === failure);
  assert.equal(cacheOf(f.manager).entries, 0);
  assert.equal(cacheOf(f.manager).created, 0);
  assert.equal(f.backend.pendingDispatchNumber, 0);
  f.backend.device.createBindGroup = create;
  assert.equal(f.run(), f.run());
});

test('direct Zip backend opts in and disposal clears cache only after profiles drain', async () => {
  const source = await readFile(new URL('../../babel-zipenhancer/src/zipenhancer-webgpu-backend.mjs', import.meta.url), 'utf8');
  let disposed = 0;
  class BaseBackend {
    async initialize() {}
    dispose() { disposed++; }
  }
  const ZipBackend = loadClass<new () => ZipBackendInstance>(source, {
    '@nominy/babel-ort-webgpu/private-source/jsep/backend-webgpu.ts': { WebGpuBackend: BaseBackend },
    '@nominy/babel-ort-webgpu/private-source/jsep/webgpu/op-resolve-rules.ts': { WEBGPU_OP_RESOLVE_RULES: new Map() },
    '@nominy/babel-ort-webgpu/private-source/wasm-common.ts': {},
    '@nominy/babel-ort-webgpu/private-source/jsep/webgpu/attribute-with-cache-key.ts': {},
  }, 'WebGpuBackend');
  const f = fixture(false);
  const backend = new ZipBackend();
  backend.programManager = f.manager;
  backend.device = { createBuffer() { throw new Error('No buffers needed in this lifecycle test'); } };
  await backend.initialize({}, {});
  assert.equal(f.run(), f.run());
  const cache = cacheOf(f.manager);
  const pending = Promise.resolve();
  backend.profileTasks.add(pending);
  assert.throws(() => backend.dispose(), /Drain WebGPU timestamp callbacks/);
  assert.equal(cache.kernels.size, 1);
  assert.equal(disposed, 0);
  backend.profileTasks.delete(pending);
  backend.dispose();
  assert.equal(cache.kernels.size, 0);
  assert.equal(f.manager.zipBindGroupCache, undefined);
  assert.equal(disposed, 1);
});
