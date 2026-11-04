// Runtime-only entry: helpers never import this module. Keep ORT 1.30 distinct from ORT 1.29.
// Browser builds use the onnxruntime-web-use-extern-wasm condition to match the /identity inventory
// and copy the /assets loader/WASM pair to the URL prefix passed to createLfm3Decoder.
export * from 'onnxruntime-web-lfm3/webgpu';
