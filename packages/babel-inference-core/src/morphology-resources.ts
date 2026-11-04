import { TypeScriptMorphology, type Morphology, type MorphologyTables } from './morphology-analyzer';

/** Explicit candidate resource identity; absence never triggers a hidden Python fallback. */
export async function loadTypeScriptMorphology(options: {
  manifestPath: string;
  loadFile(path: string): Promise<Uint8Array>;
}): Promise<Morphology> {
  const manifest = JSON.parse(new TextDecoder().decode(await options.loadFile(options.manifestPath))) as {
    schema?: string;
    files?: Array<{ path: string; bytes: number }>;
    parity?: { lookupExact?: boolean; parseOrderExact?: boolean; total?: number; productiveGeneratedInputs?: number };
  };
  if (manifest.schema !== 'babel-ts-morphology-v1' || !Array.isArray(manifest.files)) {
    throw new Error('Unaccepted TypeScript morphology resources');
  }
  const directory = options.manifestPath.slice(0, options.manifestPath.lastIndexOf('/') + 1);
  const resources = new Map<string, Uint8Array>();
  for (const file of manifest.files) {
    if (!/^(?:tables\.json|words\.dawg|p_t_given_w\.intdawg|prediction-suffixes-[0-9]+\.dawg|LICENSE-[a-z0-9-]+\.txt)$/.test(file.path)
      || !Number.isSafeInteger(file.bytes) || file.bytes <= 0
      || resources.has(file.path)) throw new Error('Invalid TypeScript morphology resource descriptor');
    const bytes = await options.loadFile(directory + file.path);
    if (bytes.byteLength !== file.bytes) throw new Error(`Morphology resource length mismatch: ${file.path}`);
    // Darts units use uint32 views; preserve zero-copy loading when already aligned.
    resources.set(file.path, bytes.byteOffset % 4 === 0 ? bytes : new Uint8Array(bytes));
  }
  const tables = resources.get('tables.json');
  if (!tables) throw new Error('Missing TypeScript morphology tables');
  return new TypeScriptMorphology(JSON.parse(new TextDecoder().decode(tables)) as MorphologyTables, resources);
}
