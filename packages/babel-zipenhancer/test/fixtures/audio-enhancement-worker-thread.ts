import { parentPort } from 'node:worker_threads';
import { createZipDspWorkerHandler } from '@nominy/babel-inference-core/enhancement-worker';
if (!parentPort) throw new Error('The DSP fixture requires a real worker thread.');
const port = parentPort;
const handle = createZipDspWorkerHandler((message, transfer) => port.postMessage(message, transfer), () => port.close());
port.on('message', handle);
