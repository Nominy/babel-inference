/** ORT 1.29 JSEP keeps FP16 storage but also accumulates GEMM/Conv in FP16.
 * Match native mixed precision: widen operands and reductions, round on output.
 * Applied to the pinned generated shaders before WebGPU compilation: the packed GEMM (MatMul, Conv2DMatMul), the
 * grouped convolutions, GemmShared and MatMulNaive.
 */
export function promoteFp16Accumulation(source: string): string {
  if (source.includes('mm_Asub') && /var acc\s*:\s*array<.*f16/.test(source)) {
    const vector = /mm_Asub\s*:\s*array<array<vec(\d)<f16>/.exec(source);
    const castA = vector ? `vec${vector[1]}<f32>` : 'f32';
    const castB = vector ? 'vec4<f32>' : 'f32';
    const castOutput = vector ? 'vec4<f16>' : 'f16';
    const computeOutput = vector ? 'vec4<f32>' : 'f32';
    source = source
      .replace(/(var acc\s*:\s*array<[^;]+);/, (_, declaration: string) => `${declaration.replaceAll('f16', 'f32')};`)
      .replace(/let (ACached\d*) = ([^;]+);/g, `let $1 = ${castA}($2);`)
      .replace(/let (BCached\d*) = ([^;]+);/g, `let $1 = ${castB}($2);`)
      .replace(/var BCached\s*:\s*array<f16,/g, 'var BCached: array<f32,')
      .replace(/(BCached\[inner\] = )([^;]+);/g, '$1f32($2);')
      .replace(/acc\[i\] = (BCached\d*) \* (ACached(?:\d*\[i\]|\.[xyzw])) \+ acc\[i\];/g, 'acc[i] = fma($1, vec4<f32>($2), acc[i]);')
      .replace(/acc\[innerRow\]\[innerCol\] = acc\[innerRow\]\[innerCol\] \+ ACached \* BCached\[innerCol\];/g,
        'acc[innerRow][innerCol] = fma(ACached, BCached[innerCol], acc[innerRow][innerCol]);');
    const start = source.indexOf('fn mm_write(');
    if (start < 0) throw new Error('Pinned FP16 GEMM shader has no output function');
    const brace = source.indexOf('{', start);
    let end = brace + 1, depth = 1;
    while (depth && end < source.length) { const c = source[end++]; if (c === '{') depth++; else if (c === '}') depth--; }
    let write = source.slice(start, end);
    write = write
      .replace(/(valueIn\s*:\s*)(?:f16|vec4<f16>)/, `$1${computeOutput}`)
      .replace(/value = value \+ ([^;]+);/g, `value = value + ${computeOutput}($1);`)
      .replace(/value \+= ([^;]+);/g, `value += ${computeOutput}($1);`)
      .replace(/((?:output|result)\[[^;]+?\]\s*=\s*)value;/g, `$1${castOutput}(value);`)
      .replace(/(setOutputAtCoords\([^;]+,\s*)value(\);)/g, `$1${castOutput}(value)$2`);
    write = write.replace(/(set_\w+\([^;]+,\s*)value(\);)/g, `$1${castOutput}(value)$2`);
    source = source.slice(0, start) + write + source.slice(end);
  }
  const accumulator = /var value:\s*(f16|vec\d<f16>)\s*=/.exec(source);
  const vectorAccumulator = /var values:\s*array<(f16|vec\d<f16>),/.exec(source);
  const storageType = accumulator?.[1] ?? vectorAccumulator?.[1];
  if (storageType && (source.includes('w_val') || source.includes('wVal'))) {
    const computeType = storageType.replace('f16', 'f32');
    source = source
      .replace(`var value: ${storageType} = ${storageType}(0)`, `var value: ${computeType} = ${computeType}(0)`)
      .replace(`var values: array<${storageType},`, `var values: array<${computeType},`)
      .replace(/value \+= xVal \* wVal;/g, `value += f32(xVal) * ${computeType}(wVal);`)
      .replace(/values\[i\] = fma\(([^;]+), w_val, values\[i\]\);/g, `values[i] = fma(${computeType}($1), ${computeType}(w_val), values[i]);`)
      .replace(/value \+= b\[output_channel\];/g, `value += ${computeType}(b[output_channel]);`)
      .replace(/(output\[[^;]+?\]\s*=\s*)value;/g, `$1${storageType}(value);`);
  }
  if (/var<workgroup> tile_a: array<array<f16, \d+>, \d+>;/.test(source) && source.includes(GEMM_A_ROWS) && source.includes(GEMM_B_ROWS)) {
    source = registerTiledGemmShared(source);
  } else if (/var<workgroup> tile_a: array<array<f16, \d+>, \d+>;/.test(source)) {
    // GemmShared, other layouts: f16 tiles stay in workgroup memory; the dot product, alpha and beta·C run in f32
    // (`value *= uniforms.alpha` multiplies by an f32 uniform, which an f16 accumulator cannot compile).
    source = required(source, 'var value = f16(0);', 'var value = f32(0);', 'Gemm accumulator');
    source = required(source, /value \+= (tile_a\[[^\]]+\]\[[^\]]+\]) \* (tile_b\[[^\]]+\]\[[^\]]+\]);/, 'value = fma(f32($1), f32($2), value);', 'Gemm product');
    source = source.replace(/value \+= f16\(uniforms\.beta\) \* ([^;]+);/, 'value += uniforms.beta * f32($1);');
    source = required(source, /(output\[m \* uniforms\.N \+ n\] = )value;/, '$1f16(value);', 'Gemm output');
  }
  const naive = /var values: array<(f16|vec\d<f16>), (\d+)>;/.exec(source);
  // MatMulNaive (MatMul and 1x1 Conv with N < 8 and K < 8): only an optional bias between accumulation and output.
  if (naive && source.includes('b_data0') && /var value = values\[i\];\s*(?:value \+= [^;]*bias\[[^;]*;)?\s*let cur_indices/.test(source)) {
    const [declaration, storageType, count] = naive, computeType = storageType.replace('f16', 'f32');
    source = source.replace(declaration, `var values: array<${computeType}, ${count}>;`);
    source = required(source, /values\[(\d+)\] = fma\((?:f16|vec\d<f16>)\((a_data(?:\[\d+\])?)\), (b_data\d+), values\[\1\]\);/g,
      `values[$1] = fma(${computeType}(f32($2)), ${computeType}($3), values[$1]);`, 'MatMulNaive product');
    source = source.replace(/value \+= (?:f16|vec\d<f16>)?\(?(bias\[[^;\]]*\])\)?;/, `value += ${computeType}($1);`);
    source = required(source, /(output\[[^;]+?\]\s*=\s*)value;/, `$1${storageType}(value);`, 'MatMulNaive output');
  }
  return source;
}

// GemmShared tile loads of A [M, K] and B [N, K] (transA = 0, transB = 1: the LFM3 audio connector).
const GEMM_A_ROWS = 'tile_a[local_id.y][local_id.x] = a[row * uniforms.K + col];';
const GEMM_B_ROWS = 'tile_b[local_id.y][local_id.x] = b[row * uniforms.K + col];';
const GEMM_SLICES = 2;

/** GemmShared for A [M, K] · B [N, K]ᵀ, rewritten with the same dispatch (one workgroup per 16x16 output tile):
 * 64·GEMM_SLICES invocations stage 32·GEMM_SLICES K columns of A and B as vec4<f16> rows (padded against bank
 * conflicts); each invocation accumulates 2x2 outputs over its K slice in f32 vec4 partial sums, slices add in
 * workgroup memory, and alpha, beta·C and the single f16 rounding happen on output. Measured 1.4-1.7x faster than
 * the scalar f32 GemmShared (and faster than its f16-accumulating original) on the connector shapes. */
function registerTiledGemmShared(source: string): string {
  const tileStart = source.indexOf('  var<workgroup> tile_a: array<array<f16, 16>, 16>;');
  const mainStart = source.indexOf('@compute @workgroup_size(16, 16, 1)');
  const bodyStart = source.indexOf('let tile_col_start = (workgroup_index % uniforms.num_tile_n) * 16;');
  if (tileStart < 0 || mainStart < tileStart || bodyStart < mainStart) throw new Error('Pinned FP16 shader changed: no GemmShared layout');
  const body = source.slice(bodyStart);
  if (!body.includes('output[m * uniforms.N + n] = value;')) throw new Error('Pinned FP16 shader changed: no Gemm output');
  const bias = /let cOffset = ([^;]+); value \+= f16\(uniforms\.beta\) \* c\[cOffset\];/.exec(body);
  if (!bias && /\bc\[/.test(body)) throw new Error('Pinned FP16 shader changed: no Gemm bias');
  const at = (matrix: string, row: string, k: string) => `${matrix}[${row} * uniforms.K + ${k}]`;
  const loader = (matrix: string, row: string, rows: string) => `  fn gemm_load_${matrix}(${row}: u32, k: u32) -> vec4<f16> {
    if (${row} < ${rows} && k + 3u < uniforms.K) {
      return vec4<f16>(${at(matrix, row, 'k')}, ${at(matrix, row, 'k + 1u')}, ${at(matrix, row, 'k + 2u')}, ${at(matrix, row, 'k + 3u')});
    }
    var v = vec4<f16>(0.0);
    if (${row} < ${rows}) {
      for (var j = 0u; j < 4u; j++) {
        if (k + j < uniforms.K) { v[j] = ${at(matrix, row, 'k + j')}; }
      }
    }
    return v;
  }`;
  return `${source.slice(0, tileStart)}
  var<workgroup> tile_a: array<array<vec4<f16>, ${8 * GEMM_SLICES + 1}>, 16>;
  var<workgroup> tile_b: array<array<vec4<f16>, ${8 * GEMM_SLICES + 1}>, 16>;
  var<workgroup> gemm_partial: array<vec4<f32>, ${(GEMM_SLICES - 1) * 64}>;
${loader('a', 'm', 'uniforms.M')}
${loader('b', 'n', 'uniforms.N')}
  fn gemm_store(m: u32, n: u32, sum: f32) {
    if (m < uniforms.M && n < uniforms.N) {
      var value = sum;
      ${/value \*= uniforms\.alpha;/.test(body) ? 'value *= uniforms.alpha;' : ''}
      ${bias ? `let cOffset = ${bias[1]}; value += uniforms.beta * f32(c[cOffset]);` : ''}
      output[m * uniforms.N + n] = f16(value);
    }
  }
  ${source.slice(mainStart, bodyStart).replace('@workgroup_size(16, 16, 1)', `@workgroup_size(${64 * GEMM_SLICES}, 1, 1)`)}let tile_col_start = (workgroup_index % uniforms.num_tile_n) * 16u;
    let tile_row_start = (workgroup_index / uniforms.num_tile_n) * 16u;
    let load_row = local_idx / ${4 * GEMM_SLICES}u;
    let load_slot = (local_idx % ${4 * GEMM_SLICES}u) * 2u;
    let k_slice = local_idx / 64u;
    let slice_lane = local_idx % 64u;
    let tx = slice_lane % 8u;
    let ty = slice_lane / 8u;
    var acc00 = vec4<f32>(0.0);
    var acc01 = vec4<f32>(0.0);
    var acc10 = vec4<f32>(0.0);
    var acc11 = vec4<f32>(0.0);
    for (var k_start = 0u; k_start < uniforms.K; k_start += ${32 * GEMM_SLICES}u) {
      let k = k_start + load_slot * 4u;
      tile_a[load_row][load_slot] = gemm_load_a(tile_row_start + load_row, k);
      tile_a[load_row][load_slot + 1u] = gemm_load_a(tile_row_start + load_row, k + 4u);
      tile_b[load_row][load_slot] = gemm_load_b(tile_col_start + load_row, k);
      tile_b[load_row][load_slot + 1u] = gemm_load_b(tile_col_start + load_row, k + 4u);
      workgroupBarrier();
      for (var kk = k_slice * 8u; kk < k_slice * 8u + 8u; kk++) {
        let a0 = vec4<f32>(tile_a[ty][kk]);
        let a1 = vec4<f32>(tile_a[ty + 8u][kk]);
        let b0 = vec4<f32>(tile_b[tx][kk]);
        let b1 = vec4<f32>(tile_b[tx + 8u][kk]);
        acc00 = fma(a0, b0, acc00);
        acc01 = fma(a0, b1, acc01);
        acc10 = fma(a1, b0, acc10);
        acc11 = fma(a1, b1, acc11);
      }
      workgroupBarrier();
    }
    let ones = vec4<f32>(1.0);
    var sums = vec4<f32>(dot(acc00, ones), dot(acc01, ones), dot(acc10, ones), dot(acc11, ones));
    if (k_slice > 0u) {
      gemm_partial[(k_slice - 1u) * 64u + slice_lane] = sums;
    }
    workgroupBarrier();
    if (k_slice == 0u) {
      for (var s = 0u; s < ${GEMM_SLICES - 1}u; s++) {
        sums += gemm_partial[s * 64u + slice_lane];
      }
      let m = tile_row_start + ty;
      let n = tile_col_start + tx;
      gemm_store(m, n, sums.x);
      gemm_store(m, n + 8u, sums.y);
      gemm_store(m + 8u, n, sums.z);
      gemm_store(m + 8u, n + 8u, sums.w);
    }
  }`;
}

function required(source: string, pattern: string | RegExp, replacement: string | ((match: string, ...groups: string[]) => string), what: string): string {
  const result = typeof replacement === 'string' ? source.replace(pattern, replacement) : source.replace(pattern, replacement);
  if (result === source) throw new Error(`Pinned FP16 shader changed: no ${what}`);
  return result;
}
