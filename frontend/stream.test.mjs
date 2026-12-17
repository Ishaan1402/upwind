import test from 'node:test';
import assert from 'node:assert/strict';
import { subscribe } from './src/services/stream.ts';

class Source extends EventTarget {
  close() { this.closed = true; }
  send(event, data) { this.dispatchEvent(new MessageEvent(event, {data})); }
}
test('early CLOSED, malformed or empty completion fails exactly once', () => {
  for (const reason of ['early', 'bad', '{}']) {
    const source = new Source();
    let errors = 0;
    subscribe(source, {onError: () => errors++});
    if (reason === 'early') {source.readyState = 2; source.onerror();}
    else source.send('complete', reason);
    assert.equal(errors,1);
    source.onerror();
    assert.equal(errors,1);
    assert.ok(source.closed);
  }
});
test('authoritative completion replaces partial text, ignores late events', () => {
  const source = new Source();
  let result = '';
  subscribe(source, {onToken: t=>result+=t, onComplete: d=>result=d.narrative, onError: assert.fail});
  source.send('llm_token','{"token":"partial"}');
  source.send('complete','{"narrative":"replacement"}');
  source.send('llm_token','{"token":"late"}');
  source.onerror();
  assert.equal(result,'replacement');
});
test('stalled stream times out and unmount cancels silently', async () => {
  const source = new Source();
  let errors = 0;
  const stop = subscribe(new Source(), {onError: assert.fail}, 5);
  stop();
  subscribe(source, {onError: () => errors++}, 5);
  await new Promise(resolve=>setTimeout(resolve,20));
  assert.equal(errors,1);
  assert.ok(source.closed);
});
