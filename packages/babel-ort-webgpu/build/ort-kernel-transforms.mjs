import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';

export const kernelSourceHashes = Object.freeze({
  'webgpu/program-manager.ts': '194b4b5d5afc55402dc840c8db4570945e0fc0651f39cb2d1955208898d5e331',
  'webgpu/ops/binary-op.ts': 'd3d231328b8c9fbc1daab7c550d6468114cd85c83cad4f163c96e06943cf283f',
  'webgpu/ops/common.ts': '2eb7d63a1e932d30ef246d6e01c77503b9705d06fcbbdc6b8c27f3500412a84d',
  'backend-webgpu.ts': '4232f0cb7d18942f11b72f10376b88dbda636980c7abfd0c1da7a7df48fe0735',
  'webgpu/ops/3rd-party/matmul_packed_webgpu.ts': '78aa576c8cd162b38b30e76895453caca4870fbc2a404306ff625b2f869313f4',
  'webgpu/ops/conv-grouped.ts': '23c29bcf97313acbf010e30c85109fe8cd7d8a62fc752b153532c34eb81ef288',
  'webgpu/ops/matmulnbits.ts': '5e77c2d767e50f407df51b5497efff55475038ace7525d213889f870f69a25fa',
  'webgpu/ops/layer-norm.ts': 'd1e01b0afcd1f7e864395b4457e59ebe2d9910501eaf36828f28dc293ff3e057',
});
export function assertKernelSource(relative, bytes) {
  if (createHash('sha256').update(bytes).digest('hex') !== kernelSourceHashes[relative]) {
    throw new Error(`ORT 1.29 kernel source changed: ${relative}. Revalidate address, precision and profiling contracts before building.`);
  }
}
function replaceOnce(source, anchor, replacement) {
  if (source.split(anchor).length !== 2) throw new Error(`ORT kernel transform contract changed: ${anchor}`);
  return source.replace(anchor, replacement);
}
export function transformMatMulNBitsSource(source) {
  assertKernelSource('webgpu/ops/matmulnbits.ts', source);
  // `word` counts scalar u32 words, but B's packed storage can be vec4<u32>.
  // Its third index addresses vectors, not scalar words (scalar storage divides by one).
  return replaceOnce(source, '${b.type.indices}(col_index, block, word)',
    '${b.type.indices}(col_index, block, word / ${bComponents})');
}
export function transformLayerNormSource(source) {
  assertKernelSource('webgpu/ops/layer-norm.ts', source);
  // LayerNormalization (the RMS `simplified` path keeps the upstream kernel): one 64-invocation workgroup per row
  // instead of one invocation per row. E[x*x] - E[x]*E[x] can become negative even for a constant finite row, so the
  // statistics shift by the row's first value (anchor), average, then sum centered squares, each reduced in workgroup
  // memory. Epsilon, storage types, scale/bias and the auxiliary mean / inv-std outputs keep their upstream meaning.
  const rowShader = `
  const getRowShaderSource = (shaderHelper: ShaderHelper) => {
    const dataType = tensorTypeToWsglStorageType(inputs[0].dataType);
    const variables = [
      inputVariable('x', inputs[0].dataType, inputs[0].dims, components),
      inputVariable('scale', scale.dataType, scale.dims, components),
    ];
    if (bias) {
      variables.push(inputVariable('bias', bias.dataType, bias.dims, components));
    }
    variables.push(outputVariable('output', inputs[0].dataType, outputShape, components));
    if (hasMeanDataOutput) {
      variables.push(outputVariable('mean_data_output', DataType.float, meanInvStdDevDim));
    }
    if (hasInvStdOutput) {
      variables.push(outputVariable('inv_std_output', DataType.float, meanInvStdDevDim));
    }
    const uniforms: UniformsArrayType = [
      { name: 'norm_count', type: 'u32' },
      { name: 'norm_size', type: 'f32' },
      { name: 'norm_size_vectorized', type: 'u32' },
      { name: 'epsilon', type: 'f32' },
    ];
    const rowSum = (vector: string) => \`
    row_sums[local_idx] = \${sumVector(vector, components)};
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
      if (local_idx < stride) {
        row_sums[local_idx] += row_sums[local_idx + stride];
      }
      workgroupBarrier();
    }\`;
    return \`
  \${shaderHelper.registerUniforms(uniforms).declareVariables(...variables)}
  var<workgroup> row_sums: array<f32, 64>;
  \${shaderHelper.mainStart(64)}
    let row = workgroup_index;
    if (row >= uniforms.norm_count) {
      return;
    }
    let offset = row * uniforms.norm_size_vectorized;
    let first_value = \${castToF32(dataType, components, 'x[offset]')};
    let anchor = \${components === 1 ? 'first_value' : 'first_value.x'};
    var mean_delta_vector = \${fillVector('f32', components)};
    for (var h = local_idx; h < uniforms.norm_size_vectorized; h += 64u) {
      mean_delta_vector += \${castToF32(dataType, components, 'x[h + offset]')} - anchor;
    }
    \${rowSum('mean_delta_vector')}
    let mean_delta = row_sums[0] / uniforms.norm_size;
    workgroupBarrier();
    var variance_vector = \${fillVector('f32', components)};
    for (var h = local_idx; h < uniforms.norm_size_vectorized; h += 64u) {
      let centered_value = (\${castToF32(dataType, components, 'x[h + offset]')} - anchor) - mean_delta;
      variance_vector += centered_value * centered_value;
    }
    \${rowSum('variance_vector')}
    let inv_std_dev = inverseSqrt(row_sums[0] / uniforms.norm_size + uniforms.epsilon);
    for (var j = local_idx; j < uniforms.norm_size_vectorized; j += 64u) {
      let f32input = \${castToF32(dataType, components, 'x[j + offset]')};
      let f32scale = \${castToF32(dataType, components, 'scale[j]')};
      output[j + offset] = \${variables[0].type.value}(((f32input - anchor) - mean_delta) * inv_std_dev * f32scale
        \${bias ? \`+ \${castToF32(dataType, components, 'bias[j]')}\` : ''}
      );
    }
    if (local_idx == 0u) {
      \${hasMeanDataOutput ? 'mean_data_output[row] = anchor + mean_delta;' : ''}
      \${hasInvStdOutput ? 'inv_std_output[row] = inv_std_dev;' : ''}
    }
  }\`;
  };
  const outputs = [{ dims: outputShape, dataType: inputs[0].dataType }];`;
  source = replaceOnce(source, '\n  const outputs = [{ dims: outputShape, dataType: inputs[0].dataType }];', rowShader);
  source = replaceOnce(source, 'dispatchGroup: { x: Math.ceil(normCount / 64 /* workgroup size */) },',
    'dispatchGroup: { x: simplified ? Math.ceil(normCount / 64 /* workgroup size */) : normCount },');
  return replaceOnce(source, '      programUniforms,\n    }),\n    getShaderSource,\n  };',
    '      programUniforms,\n    }),\n    getShaderSource: simplified ? getShaderSource : getRowShaderSource,\n  };');
}
export function transformBinarySource(source, { profile = false, baseline = false } = {}) {
  const helper = fileURLToPath(new URL('../src/webgpu-binary-address.ts', import.meta.url));
  source = `import { specializeBinaryAssignment } from ${JSON.stringify(helper)};\n` + source;
  source = replaceOnce(source, '  additionalImplementation?: string,\n) => {', '  additionalImplementation?: string,\n  specializeAddresses = false,\n) => {');
  source = replaceOnce(source, '  return `\n        ${shaderHelper.registerUniform', `  if (specializeAddresses && doBroadcast) {\n    assignment = specializeBinaryAssignment(dimsA, dimsB, dimsOutput, vectorize, sharedDimensionDivisibleBy4, expressionScalar, expressionVector);\n  }\n\n  return \`\n        \${shaderHelper.registerUniform`);
  source = replaceOnce(source, '  return {\n    name,\n    shaderCache:', `  const specializeAddresses = ${!baseline} && ['Add', 'Sub', 'Mul', 'Div'].includes(name) && a.dataType === DataType.float && b.dataType === DataType.float && outputDataType === DataType.float;\n  return {\n    name,\n    shaderCache:`);
  source = replaceOnce(source, "inputDependencies: ['rank', 'rank'],", "inputDependencies: specializeAddresses ? ['dims', 'dims'] : ['rank', 'rank'],");
  source = replaceOnce(source, '        additionalImplementation,\n      ),', '        additionalImplementation,\n        specializeAddresses,\n      ),');
  if (profile) {
    source = replaceOnce(source, '): ProgramInfo => {', "): ProgramInfo & { getBaselineShaderSource?: ProgramInfo['getShaderSource'] } => {");
    source = replaceOnce(source, '    getRunData: () => ({', `    getBaselineShaderSource: (shaderHelper) => createBinaryOpProgramShader(shaderHelper, aDims, bDims, outputShape, vectorize, isBroadcast, sharedDimensionDivisibleBy4, funcCall, a.dataType, b.dataType, outputDataType, additionalImplementation, false),\n    getRunData: () => ({`);
  }
  return source;
}
export function transformProgramManagerSource(source, { profile = false } = {}) {
  const helper = fileURLToPath(new URL('../src/webgpu-fp32-accumulation.ts', import.meta.url));
  source = `import { promoteFp16Accumulation } from ${JSON.stringify(helper)};\n` + source;
  // Only the direct Zip backend opts in. Keep the normal dispatch path around this
  // immutable-resource cache, including capture, timestamps and submission limits.
  source = replaceOnce(source, '  attributesBound: boolean;', `  attributesBound: boolean;
  zipBindGroupCache?: {
    kernels: Map<number, Map<Artifact, {
      pipeline: GPUComputePipeline;
      inputLength: number;
      outputLength: number;
      entries: GPUBindGroupEntry[];
      bindGroup: GPUBindGroup;
    }>>;
    entries: number;
    hits: number;
    created: number;
  };

  enableZipBindGroupCache(): void {
    this.zipBindGroupCache = { kernels: new Map(), entries: 0, hits: 0, created: 0 };
  }

  clearZipBindGroupCache(): void {
    if (this.zipBindGroupCache) {
      this.zipBindGroupCache.kernels.clear();
      this.zipBindGroupCache.entries = 0;
    }
    this.zipBindGroupCache = undefined;
  }`);
  source = replaceOnce(source, '    const entries = [];', `    const cache = this.zipBindGroupCache;
    const kernelId = this.backend.currentKernelId;
    const cacheable = cache !== undefined && uniformBufferBinding === undefined && kernelId !== null;
    let kernelCache = cacheable ? cache.kernels.get(kernelId) : undefined;
    let cached = kernelCache?.get(buildArtifact);
    if (cached && (cached.pipeline !== buildArtifact.computePipeline ||
        cached.inputLength !== inputs.length || cached.outputLength !== outputs.length)) {
      cached = undefined;
    }
    if (cached) {
      for (let i = 0; i < inputs.length; i++) {
        if ((cached.entries[i].resource as GPUBufferBinding).buffer !== inputs[i].buffer) {
          cached = undefined;
          break;
        }
      }
    }
    if (cached) {
      for (let i = 0; i < outputs.length; i++) {
        if ((cached.entries[inputs.length + i].resource as GPUBufferBinding).buffer !== outputs[i].buffer) {
          cached = undefined;
          break;
        }
      }
    }
    let bindGroup: GPUBindGroup;
    if (cached) {
      bindGroup = cached.bindGroup;
      cache!.hits++;
    } else {
    const entries = [];`);
  source = replaceOnce(source, '    const bindGroup = device.createBindGroup({', '    bindGroup = device.createBindGroup({');
  source = replaceOnce(source, `      label: buildArtifact.programInfo.name,
    });`, `      label: buildArtifact.programInfo.name,
    });
    if (cache) cache.created++;
    if (cacheable) {
      // One last tuple per kernel/artifact, never a history of temporary buffers.
      // Bound dynamic artifact/kernel churn too; clearing affects reuse only.
      if (!kernelCache?.has(buildArtifact) && cache.entries >= 4096) {
        cache.kernels.clear();
        cache.entries = 0;
        kernelCache = undefined;
      }
      if (!kernelCache) {
        kernelCache = new Map();
        cache.kernels.set(kernelId, kernelCache);
      }
      if (!kernelCache.has(buildArtifact)) cache.entries++;
      kernelCache.set(buildArtifact, {
        pipeline: buildArtifact.computePipeline, inputLength: inputs.length,
        outputLength: outputs.length, entries, bindGroup,
      });
    }
    }`);
  source = replaceOnce(source, 'const userCode = programInfo.getShaderSource(shaderHelper);', 'const userCode = promoteFp16Accumulation(programInfo.getShaderSource(shaderHelper));');
  if (profile) {
    source = replaceOnce(source, '    const shaderModule = device.createShaderModule', `    const baselineHelper = createShaderHelper(normalizedDispatchGroupSize, this.backend.device.limits);\n    const baselineUserCode = (programInfo as ProgramInfo & { getBaselineShaderSource?: ProgramInfo['getShaderSource'] }).getBaselineShaderSource?.(baselineHelper);\n    const baselineCode = baselineUserCode === undefined ? code : \`\${enableDirectives.join('\\n')}\\n\${baselineHelper.additionalImplementations}\\n\${promoteFp16Accumulation(baselineUserCode)}\`;\n    const shaderModule = device.createShaderModule`);
    source = replaceOnce(source, 'return { programInfo, computePipeline, uniformVariablesInfo: shaderHelper.variablesInfo };', 'return { programInfo, computePipeline, uniformVariablesInfo: shaderHelper.variablesInfo, code, baselineCode } as Artifact;');
  }
  return source;
}
export function transformBackendUploadSource(source) {
  assertKernelSource('backend-webgpu.ts', source);
  // Submit queued consumers before an upload can overwrite a recycled GPU buffer.
  // Queue ordering is sufficient: no GPU completion wait or arithmetic change is needed.
  return replaceOnce(source, '  upload(gpuDataId: number, data: Uint8Array): void {',
    '  upload(gpuDataId: number, data: Uint8Array): void {\n    this.flush();');
}
export function transformBackendProfileSource(source) {
  source = replaceOnce(source, '    let uniformBufferBinding: GPUBindingResource | undefined;', '    let profilerPackedUniforms: ArrayBuffer | undefined;\n    let uniformBufferBinding: GPUBindingResource | undefined;');
  source = replaceOnce(source, '      const arrayBuffer = new ArrayBuffer(currentOffset);', '      const arrayBuffer = new ArrayBuffer(currentOffset);\n      profilerPackedUniforms = arrayBuffer;');
  source = replaceOnce(source, "    if (this.queryType !== 'none' || this.sessionStatus === 'capturing') {", `    const profilerConfigId = (globalThis as typeof globalThis & { __babelKernelProfiler?: { capture: (context: unknown) => number } }).__babelKernelProfiler?.capture({ backend: this, artifact, key, inputDatas, outputDatas, inputTensorViews, outputTensorViews, programUniforms, packedUniforms: profilerPackedUniforms, dispatchGroup: normalizedDispatchGroup, kernelId: this.currentKernelId });\n    if (this.queryType !== 'none' || this.sessionStatus === 'capturing') {`);
  source = replaceOnce(source, '        programName: artifact.programInfo.name,', '        profilerConfigId,\n        programName: artifact.programInfo.name,');
  source = replaceOnce(source, '      const pendingKernelInfo: PendingKernelInfo = {', '      const pendingKernelInfo: PendingKernelInfo & { profilerConfigId?: number } = {');
  source = replaceOnce(source, '              version: 1,', '              ...{ profilerConfigId: (pendingKernelInfo as PendingKernelInfo & { profilerConfigId?: number }).profilerConfigId },\n              version: 1,');
  return source;
}
