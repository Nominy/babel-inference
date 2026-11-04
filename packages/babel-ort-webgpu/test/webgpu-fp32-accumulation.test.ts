import test from 'node:test';
import assert from 'node:assert/strict';
import { promoteFp16Accumulation } from '../src/webgpu-fp32-accumulation';

test('vector GEMM widens products and bias while preserving FP16 buffers and one output conversion', () => {
  const shader = `
var<workgroup> mm_Asub: array<array<vec4<f16>, 8>, 32>;
var<workgroup> mm_Bsub: array<array<vec4<f16>, 8>, 32>;
fn mm_write(batch: i32, row: i32, colIn: i32, valueIn: vec4<f16>) {
  var value = valueIn;
  value = value + bias[colIn];
  set_resultByIndices(vec3<u32>(batch, row, colIn), value);
}
var acc: array<vec4<f16>, rowPerThread>;
let ACached = mm_Asub[tileRow + i][k];
let BCached0 = mm_Bsub[k * innerElementSize][tileCol];
acc[i] = BCached0 * ACached.x + acc[i];
mm_write(batch, globalRow + innerRow, globalCol, acc[innerRow]);`;
  const promoted = promoteFp16Accumulation(shader);
  assert.match(promoted, /mm_Asub: array<array<vec4<f16>/);
  assert.match(promoted, /var acc: array<vec4<f32>/);
  assert.match(promoted, /valueIn: vec4<f32>/);
  assert.match(promoted, /value = value \+ vec4<f32>\(bias\[colIn\]\)/);
  assert.match(promoted, /fma\(BCached0, vec4<f32>\(ACached.x\), acc\[i\]\)/);
  assert.match(promoted, /set_resultByIndices\(vec3<u32>\(batch, row, colIn\), vec4<f16>\(value\)\)/);
  assert.match(promoted, /globalCol, acc\[innerRow\]\)/);
});

test('scalar GEMM widens cached operands and preserves convolution output conversion', () => {
  const shader = `
var<workgroup> mm_Asub: array<array<f16, 32>, 32>;
fn mm_write(batch: i32, row: i32, colIn: i32, valueIn: f16) {
  var value = valueIn;
  value += getBiasByOutputCoords(coords);
  setOutputAtCoords(coords[0], coords[1], coords[2], coords[3], value);
}
var acc: array<array<f16, colPerThread>, rowPerThread>;
var BCached: array<f16, colPerThread>;
BCached[inner] = mm_Bsub[k][tileCol + inner];
let ACached = mm_Asub[tileRow + innerRow][k];
acc[innerRow][innerCol] = acc[innerRow][innerCol] + ACached * BCached[innerCol];`;
  const promoted = promoteFp16Accumulation(shader);
  assert.match(promoted, /var acc: array<array<f32/);
  assert.match(promoted, /BCached\[inner\] = f32\(mm_Bsub/);
  assert.match(promoted, /valueIn: f32/);
  assert.match(promoted, /value \+= f32\(getBiasByOutputCoords\(coords\)\)/);
  assert.match(promoted, /coords\[3\], f16\(value\)\)/);
});

test('other GemmShared layouts keep FP16 tiles but accumulate, scale and add C in FP32 with one output conversion', () => {
  const shader = `
  var<workgroup> tile_a: array<array<f16, 16>, 16>;
  var<workgroup> tile_b: array<array<f16, 16>, 16>;
    var value = f16(0);
        tile_a[local_id.y][local_id.x] = a[row * uniforms.K + col];
        tile_b[local_id.y][local_id.x] = f16(0);
      for (var k: u32 = 0u; k < 16; k++) {
        value += tile_a[local_id.y][k] * tile_b[k][local_id.x];
      }
    value *= uniforms.alpha;
    let cOffset = outputbroadcastedIndicesTocOffset(vec2(m, n)); value += f16(uniforms.beta) * c[cOffset];
    if (m < uniforms.M && n < uniforms.N) {
      output[m * uniforms.N + n] = value;
    }`;
  const promoted = promoteFp16Accumulation(shader);
  assert.match(promoted, /tile_a: array<array<f16, 16>, 16>;[\s\S]*tile_b: array<array<f16, 16>, 16>;/);
  assert.match(promoted, /tile_a\[local_id.y\]\[local_id.x\] = a\[row \* uniforms.K \+ col\];/);
  assert.match(promoted, /var value = f32\(0\);/);
  assert.match(promoted, /value = fma\(f32\(tile_a\[local_id.y\]\[k\]\), f32\(tile_b\[k\]\[local_id.x\]\), value\);/);
  assert.match(promoted, /value \*= uniforms.alpha;/);
  assert.match(promoted, /value \+= uniforms.beta \* f32\(c\[cOffset\]\);/);
  assert.match(promoted, /output\[m \* uniforms.N \+ n\] = f16\(value\);/);
});

const connectorGemm = `enable f16;
      struct Uniforms { num_tile_n:u32, M:u32, N:u32, K:u32, alpha:f32, beta:f32, c_shape:u32, c_strides:u32, output_shape:vec2<u32>, output_strides:vec2<u32> };
      @group(0) @binding(4) var<uniform> uniforms: Uniforms;
fn outputbroadcastedIndicesTocOffset(outputIndices: vec2<u32>) -> u32 {
             return uniforms.c_strides * (outputIndices[1] % uniforms.c_shape);
           }
  @group(0) @binding(0) var<storage, read> a: array<f16>;
@group(0) @binding(1) var<storage, read> b: array<f16>;
@group(0) @binding(2) var<storage, read> c: array<f16>;
@group(0) @binding(3) var<storage, read_write> output: array<f16>;
  var<workgroup> tile_a: array<array<f16, 16>, 16>;
  var<workgroup> tile_b: array<array<f16, 16>, 16>;
  @compute @workgroup_size(16, 16, 1)
  fn main(@builtin(global_invocation_id) global_id : vec3<u32>,
    @builtin(workgroup_id) workgroup_id : vec3<u32>,
    @builtin(local_invocation_index) local_idx : u32,
    @builtin(local_invocation_id) local_id : vec3<u32>) {
    let global_idx = global_id.x;
         let workgroup_index = workgroup_id.x;
    let tile_col_start = (workgroup_index % uniforms.num_tile_n) * 16;
    let tile_row_start = (workgroup_index / uniforms.num_tile_n) * 16;
    let num_tiles = (uniforms.K - 1) / 16 + 1;
    var k_start = 0u;
    var value = f16(0);
    for (var t: u32 = 0u; t < num_tiles; t++) {
      var col = k_start + local_id.x;
      var row = tile_row_start + local_id.y;
      if (col < uniforms.K && row < uniforms.M) {
        tile_a[local_id.y][local_id.x] = a[row * uniforms.K + col];
      } else {
        tile_a[local_id.y][local_id.x] = f16(0);
      }
      col = k_start + local_id.x;
      row = tile_col_start + local_id.y;
      if (col < uniforms.K && row < uniforms.N) {
        tile_b[local_id.y][local_id.x] = b[row * uniforms.K + col];
      } else {
        tile_b[local_id.y][local_id.x] = f16(0);
      }
      k_start = k_start + 16;
      workgroupBarrier();
      for (var k: u32 = 0u; k < 16; k++) {
        value += tile_a[local_id.y][k] * tile_b[local_id.x][k];
      }
      workgroupBarrier();
    }
    value *= uniforms.alpha;
    let m = tile_row_start + local_id.y;
    let n = tile_col_start + local_id.x;
    let cOffset = outputbroadcastedIndicesTocOffset(vec2(m, n)); value += f16(uniforms.beta) * c[cOffset];
    if (m < uniforms.M && n < uniforms.N) {
      output[m * uniforms.N + n] = value;
    }
  }`;

test('connector GemmShared (A [M,K], B [N,K]) is register-tiled with FP16 vec4 tiles, FP32 sums and one output rounding', () => {
  const promoted = promoteFp16Accumulation(connectorGemm);
  assert.match(promoted, /^enable f16;[\s\S]*@group\(0\) @binding\(3\) var<storage, read_write> output: array<f16>;/);
  assert.match(promoted, /var<workgroup> tile_a: array<array<vec4<f16>, 17>, 16>;/);
  assert.match(promoted, /var<workgroup> tile_b: array<array<vec4<f16>, 17>, 16>;/);
  assert.match(promoted, /@compute @workgroup_size\(128, 1, 1\)\s+fn main\(/);
  assert.match(promoted, /let workgroup_index = workgroup_id\.x;/);
  assert.match(promoted, /return vec4<f16>\(a\[m \* uniforms\.K \+ k\], a\[m \* uniforms\.K \+ k \+ 1u\], a\[m \* uniforms\.K \+ k \+ 2u\], a\[m \* uniforms\.K \+ k \+ 3u\]\);/);
  assert.match(promoted, /if \(k \+ j < uniforms\.K\) \{ v\[j\] = b\[n \* uniforms\.K \+ k \+ j\]; \}/);
  assert.match(promoted, /acc00 = fma\(a0, b0, acc00\);/);
  assert.match(promoted, /value \*= uniforms\.alpha;\s+let cOffset = outputbroadcastedIndicesTocOffset\(vec2\(m, n\)\); value \+= uniforms\.beta \* f32\(c\[cOffset\]\);\s+output\[m \* uniforms\.N \+ n\] = f16\(value\);/);
  assert.doesNotMatch(promoted, /var value = f16|var acc\d+ = vec4<f16>|tile_a\[local_id/);
  const unscaled = promoteFp16Accumulation(connectorGemm.replace('value *= uniforms.alpha;', ''));
  assert.doesNotMatch(unscaled, /uniforms\.alpha/);
  assert.throws(() => promoteFp16Accumulation(connectorGemm.replace('output[m * uniforms.N + n] = value;', 'output[n] = value;')), /Pinned FP16 shader changed/);
});

test('MatMulNaive accumulates its FP16 products in FP32, adds the bias and rounds once on output', () => {
  const shader = `
    var values: array<vec4<f16>, 2>;
    for (var k: u32 = 0u; k < uniforms.K; k = k + 2) {
      var a_data: vec2<f16>;
              let b_data0 = b[(b_offset + (k + 0) * uniforms.N + col) / 4];
              let b_data1 = b[(b_offset + (k + 1) * uniforms.N + col) / 4];a_data = a[(a_offset + (row + 0) * uniforms.K + k) / 2];
            values[0] = fma(vec4<f16>(a_data[0]), b_data0, values[0]);
            values[1] = fma(vec4<f16>(a_data[1]), b_data1, values[1]);
    }
    for (var i = 0u; i < 2u; i++) {
      var value = values[i];
      value += bias[col / 4];
      let cur_indices = vec3<u32>(batch, row + i, col);
      let offset = i2o_output(cur_indices);
      output[offset / 4]=value;;
    }`;
  const promoted = promoteFp16Accumulation(shader);
  assert.match(promoted, /var values: array<vec4<f32>, 2>;/);
  assert.match(promoted, /values\[0\] = fma\(vec4<f32>\(f32\(a_data\[0\]\)\), vec4<f32>\(b_data0\), values\[0\]\);/);
  assert.match(promoted, /values\[1\] = fma\(vec4<f32>\(f32\(a_data\[1\]\)\), vec4<f32>\(b_data1\), values\[1\]\);/);
  assert.match(promoted, /value \+= vec4<f32>\(bias\[col \/ 4\]\);/);
  assert.match(promoted, /output\[offset \/ 4\]=vec4<f16>\(value\);/);
  const activated = shader.replace('value += bias[col / 4];', 'value = max(value, vec4<f16>(0));');
  assert.equal(promoteFp16Accumulation(activated), activated, 'an unknown epilogue keeps the upstream kernel');
});

test('unrelated FP16 elementwise shaders and existing FP32 accumulators stay unchanged', () => {
  for (const source of ['var value: f16 = f16(0); output[0] = value;', 'var acc: array<vec4<f32>, 4>;']) {
    assert.equal(promoteFp16Accumulation(source), source);
  }
});
